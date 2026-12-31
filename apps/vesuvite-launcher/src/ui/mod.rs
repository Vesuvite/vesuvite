pub mod art;
pub mod home;
pub mod onboarding;
pub mod prewarm;
pub mod report_view;
pub mod settings;

use egui::{
    Align, Align2, CornerRadius, CursorIcon, Frame, Id, Layout, Margin, Order, Pos2, Rect,
    RichText, Sense, Stroke, StrokeKind, UiBuilder, pos2, vec2,
};

use crate::model::{
    Action, AppModel, BannerKind, Choice, ConfirmKind, FolderVerdict, Screen, SettingsTab,
    StatusPill, Tone, UiLocal,
};
use crate::theme::{self, ButtonKind, color, size};

const TOAST_SECS: f32 = 3.4;

pub(crate) const RAIL_ITEMS: [(Screen, art::RailIcon, &str); 4] = [
    (Screen::Home, art::RailIcon::Home, "Home"),
    (Screen::Shaders, art::RailIcon::Shaders, "Shaders"),
    (Screen::Settings, art::RailIcon::Settings, "Settings"),
    (Screen::Report, art::RailIcon::Report, "Report Issue"),
];

fn setup_needed(model: &AppModel) -> bool {
    !model.title.as_ref().is_some_and(|t| t.can_continue())
}

fn effective_screen(model: &AppModel) -> Screen {
    match model.screen {
        Screen::Setup | Screen::Report => model.screen,
        _ if setup_needed(model) => Screen::Setup,
        other => other,
    }
}

pub(crate) fn column(ui: &mut egui::Ui, max_w: f32, add: impl FnOnce(&mut egui::Ui)) {
    let avail = ui.available_rect_before_wrap();
    let w = avail.width().min(max_w);
    let left = avail.left() + ((avail.width() - w) * 0.5).max(0.0);
    let col = Rect::from_min_size(pos2(left, avail.top()), vec2(w, avail.height()));
    let mut child = ui.new_child(
        UiBuilder::new()
            .id_salt("column")
            .max_rect(col)
            .layout(Layout::top_down(Align::Min)),
    );
    add(&mut child);
    let used = Rect::from_min_max(avail.min, pos2(avail.right(), child.min_rect().bottom()));
    ui.allocate_rect(used, Sense::hover());
}

pub fn show(ctx: &egui::Context, model: &AppModel, local: &mut UiLocal, out: &mut Vec<Action>) {
    let screen = effective_screen(model);
    let locked = setup_needed(model);

    rail(ctx, model, screen, locked, local, out);
    top_bar(ctx, model, screen, locked, out);

    egui::CentralPanel::default()
        .frame(
            Frame::new()
                .fill(color::OBSIDIAN_900)
                .inner_margin(Margin::same(size::PAGE_PAD as i8)),
        )
        .show(ctx, |ui| {
            if screen == Screen::Settings {
                settings::show(ui, model, local, out);
                return;
            }
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    if matches!(screen, Screen::Home | Screen::Setup) {
                        let width = if screen == Screen::Home {
                            size::GRID_W
                        } else {
                            size::FOCUS_COL_W
                        };
                        column(ui, width, |ui| banners(ui, model, out));
                    }
                    match screen {
                        Screen::Setup => onboarding::show(ui, model, local, out),
                        Screen::Home => home::show(ui, model, local, out),
                        Screen::Shaders => prewarm::show(ui, model, local, out),
                        Screen::Settings => unreachable!(),
                        Screen::Report => report_view::show(ui, model, local, out),
                    }
                });
        });

    toasts(ctx, model);
    confirm_modal(ctx, local, out);
}

pub fn breadcrumb(screen: Screen) -> &'static str {
    match screen {
        Screen::Setup => "Setup",
        Screen::Home => "Home",
        Screen::Shaders => "Shaders",
        Screen::Settings => "Settings",
        Screen::Report => "Report Issue",
    }
}

fn dev_status_text(pill: StatusPill) -> String {
    match pill {
        StatusPill::ShadersReady => "WARM".to_owned(),
        StatusPill::NoCatalog => "NO CATALOG".to_owned(),
        StatusPill::FirstTimeSetup => "COLD \u{00B7} PREWARM REQ".to_owned(),
        StatusPill::DriverUpdated => "DRIVER CHANGED".to_owned(),
        StatusPill::EngineUpdated => "ENGINE CHANGED".to_owned(),
        StatusPill::Compiling(Some(p)) => format!("COMPILING \u{00B7} {p}%"),
        StatusPill::Compiling(None) => "COMPILING".to_owned(),
        StatusPill::SetupIncomplete(p) => p.map_or_else(
            || "PARTIAL".to_owned(),
            |pct| format!("PARTIAL \u{00B7} {pct}%"),
        ),
    }
}

pub fn top_bar_texts(model: &AppModel) -> (String, Option<String>, Option<String>) {
    let dev = model.dev();
    let gpu = match &model.gpu {
        crate::model::Probe::Pending => "Checking GPU\u{2026}".to_owned(),
        crate::model::Probe::Failed(_) => "No compatible GPU".to_owned(),
        crate::model::Probe::Ready(report) if dev => format!(
            "{} \u{00B7} {} \u{00B7} {}",
            report.chosen.short_name(),
            report.chosen.vulkan_label(),
            report.chosen.wave_label()
        ),
        crate::model::Probe::Ready(report) => report.chosen.short_name(),
    };
    let status = model.status_pill().map(|pill| {
        if dev {
            dev_status_text(pill)
        } else {
            pill.label()
        }
    });
    let title_id = model
        .title
        .as_ref()
        .filter(|_| dev)
        .map(|t| format!("TITLE ID 0x{:08X}", t.title_id()));
    (gpu, status, title_id)
}

fn locale_tag(model: &AppModel) -> String {
    match model.settings.ready().map(|s| &s.language) {
        Some(Choice::Known(tag)) => tag.to_uppercase(),
        Some(Choice::Other(tag)) if model.dev() => tag.to_uppercase(),
        Some(Choice::Other(_)) => "CUSTOM".to_owned(),
        _ => "EN".to_owned(),
    }
}

pub fn banner_copy(kind: &BannerKind) -> (Tone, &str, &'static str, Option<&'static str>) {
    match kind {
        BannerKind::VesuviteMissing => (
            Tone::Error,
            "Vesuvite could not find its game runtime.",
            "Keep Vesuvite in the same folder as vesuvite.",
            None,
        ),
        BannerKind::ShaderReplaceMissing => (
            Tone::Error,
            "Shader files are missing next to the game runtime.",
            "Reinstall the package so its shader folder sits next to vesuvite.",
            None,
        ),
        BannerKind::GpuNotReady => (
            Tone::Error,
            "No compatible graphics driver found.",
            "Install a Vulkan 1.3 driver for your graphics card, then check again.",
            Some("Check Again"),
        ),
        BannerKind::GameCrashed => (
            Tone::Error,
            "The game closed unexpectedly.",
            "Create a redacted log bundle so developers can diagnose it.",
            Some("Create Redacted Log Bundle"),
        ),
        BannerKind::StartRefused(sentence) => (
            Tone::Error,
            sentence,
            "",
            Some("Create Redacted Log Bundle"),
        ),
        BannerKind::DriverChanged => (
            Tone::Warning,
            "Your graphics driver changed, so shaders need a quick one-time refresh for smooth gameplay.",
            "",
            Some("Prepare Shaders Now"),
        ),
        BannerKind::NoManifest => (
            Tone::Warning,
            "No title manifest was found next to the game executable.",
            "Vesuvite can still launch using default storage settings.",
            None,
        ),
    }
}

fn banner_rank(kind: &BannerKind) -> u8 {
    match kind {
        BannerKind::VesuviteMissing => 0,
        BannerKind::ShaderReplaceMissing => 1,
        BannerKind::StartRefused(_) => 2,
        BannerKind::GpuNotReady => 3,
        BannerKind::GameCrashed => 4,
        BannerKind::DriverChanged => 5,
        BannerKind::NoManifest => 6,
    }
}

fn banners(ui: &mut egui::Ui, model: &AppModel, out: &mut Vec<Action>) {
    let dev = model.dev();
    let mut shown: Vec<&BannerKind> = model
        .banners
        .iter()
        .filter(|k| !model.dismissed.contains(k))
        .collect();
    shown.sort_by_key(|k| banner_rank(k));
    if !dev {
        shown.truncate(1);
    }
    for kind in shown {
        let (tone, title, body, action) = banner_copy(kind);
        let action = match (kind, dev) {
            (BannerKind::VesuviteMissing, true) => Some("Advanced / Developer \u{2192}"),
            _ => action,
        };
        let clicked = theme::banner(ui, tone, title, body, action).is_some_and(|r| r.clicked());
        if clicked {
            match kind {
                BannerKind::VesuviteMissing => {
                    out.push(Action::Navigate(Screen::Settings));
                    out.push(Action::OpenSettingsTab(SettingsTab::Advanced));
                }
                BannerKind::GpuNotReady => out.push(Action::RecheckGpu),
                BannerKind::GameCrashed | BannerKind::StartRefused(_) => {
                    out.push(Action::DismissBanner(kind.clone()));
                    out.push(Action::Navigate(Screen::Report));
                }
                BannerKind::DriverChanged => out.push(Action::StartPrewarm),
                BannerKind::ShaderReplaceMissing | BannerKind::NoManifest => {}
            }
        }
        ui.add_space(12.0);
    }
}

fn rail_item(
    ui: &mut egui::Ui,
    panel_left: f32,
    rect: Rect,
    id: Id,
    label: &str,
    badge_tone: Option<Tone>,
    active: bool,
    enabled: bool,
    paint_icon: impl FnOnce(&egui::Painter, Rect, egui::Color32),
) -> bool {
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let response = ui.interact(rect, id, sense);
    let response = if enabled {
        response.on_hover_cursor(CursorIcon::PointingHand)
    } else {
        response.on_hover_cursor(CursorIcon::NotAllowed)
    };
    let hovered = enabled && response.hovered();
    let painter = ui.painter();
    let radius = CornerRadius::same(size::R_CONTROL);
    if active {
        painter.rect_filled(rect, radius, color::VES_TINT_12);
        painter.rect_filled(
            Rect::from_min_size(pos2(panel_left, rect.top() + 7.0), vec2(3.0, 24.0)),
            CornerRadius {
                nw: 0,
                ne: 2,
                sw: 0,
                se: 2,
            },
            color::VES_400,
        );
    } else if hovered {
        painter.rect_filled(rect, radius, color::OBSIDIAN_750);
    }
    let mut icon_tint = if active {
        color::VES_300
    } else if hovered {
        color::CALCITE_50
    } else {
        color::CALCITE_500
    };
    let mut text_tint = if active {
        color::VES_300
    } else if hovered {
        color::CALCITE_50
    } else {
        color::CALCITE_300
    };
    if !enabled {
        icon_tint = icon_tint.gamma_multiply(0.4);
        text_tint = text_tint.gamma_multiply(0.4);
    }
    let icon_rect = Rect::from_min_size(pos2(rect.left() + 6.0, rect.top() + 3.0), vec2(32.0, 32.0));
    paint_icon(painter, icon_rect, icon_tint);
    painter.text(
        pos2(rect.left() + 42.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        theme::sans(13.5),
        text_tint,
    );
    if let Some(tone) = badge_tone {
        let dot_color = theme::tone_colors(tone).2;
        painter.circle_filled(pos2(rect.right() - 12.0, rect.center().y), 3.5, dot_color);
    }
    if response.has_focus() {
        painter.rect_stroke(
            rect.expand(1.0),
            radius,
            Stroke::new(2.0_f32, color::VES_400),
            StrokeKind::Outside,
        );
    }
    enabled && response.clicked()
}

fn folder_change_enabled(model: &AppModel) -> bool {
    model.pending_settings_saves == 0 && model.pending_settings_reload.is_none()
}

fn rail(
    ctx: &egui::Context,
    model: &AppModel,
    screen: Screen,
    locked: bool,
    local: &mut UiLocal,
    out: &mut Vec<Action>,
) {
    egui::SidePanel::left("rail")
        .exact_width(size::RAIL_W)
        .resizable(false)
        .show_separator_line(false)
        .frame(Frame::new().fill(color::OBSIDIAN_850))
        .show(ctx, |ui| {
            let panel = ui.max_rect();
            ui.painter().vline(
                panel.right() - 0.5,
                panel.y_range(),
                Stroke::new(1.0_f32, color::OBSIDIAN_700),
            );

            let brand = Rect::from_min_size(
                panel.min + vec2(12.0, 10.0),
                vec2(panel.width() - 24.0, 36.0),
            );
            let brand_resp = ui
                .interact(brand, ui.id().with("brand"), Sense::click())
                .on_hover_text("Vesuvite Home")
                .on_hover_cursor(CursorIcon::PointingHand);
            art::prism(
                ui.painter(),
                pos2(brand.left() + 16.0, brand.center().y),
                24.0,
            );
            ui.painter().text(
                pos2(brand.left() + 36.0, brand.center().y),
                Align2::LEFT_CENTER,
                "Vesuvite",
                theme::display(16.0),
                color::CALCITE_50,
            );
            if brand_resp.clicked() && !locked {
                out.push(Action::Navigate(Screen::Home));
            }

            let row_w = panel.width() - 20.0;
            for (i, (target, icon, label)) in RAIL_ITEMS.iter().enumerate() {
                let slot = Rect::from_min_size(
                    panel.min + vec2(10.0, 64.0 + 44.0 * i as f32),
                    vec2(row_w, 38.0),
                );
                let enabled = !locked || *target == Screen::Report;
                let badge_tone = (*target == Screen::Shaders)
                    .then(|| model.status_pill())
                    .flatten()
                    .filter(|p| !matches!(p, StatusPill::ShadersReady | StatusPill::NoCatalog))
                    .map(StatusPill::tone);
                let clicked = rail_item(
                    ui,
                    panel.left(),
                    slot,
                    ui.id().with(("rail", i)),
                    label,
                    badge_tone,
                    screen == *target,
                    enabled,
                    |p, r, c| art::rail_icon(p, *icon, r, c),
                );
                if clicked {
                    out.push(Action::Navigate(*target));
                }
            }

            let divider_y = panel.top() + 64.0 + 44.0 * RAIL_ITEMS.len() as f32 + 6.0;
            ui.painter().hline(
                (panel.left() + 14.0)..=(panel.right() - 14.0),
                divider_y,
                Stroke::new(1.0_f32, color::OBSIDIAN_700),
            );
            let setup_slot = Rect::from_min_size(
                pos2(panel.left() + 10.0, divider_y + 12.0),
                vec2(row_w, 38.0),
            );
            let setup_clicked = rail_item(
                ui,
                panel.left(),
                setup_slot,
                ui.id().with("rail_setup"),
                "Game Folder",
                None,
                screen == Screen::Setup,
                folder_change_enabled(model),
                |p, r, c| art::rail_icon(p, art::RailIcon::Setup, r, c),
            );
            if setup_clicked {
                if model.game_running() {
                    local.confirm = Some(ConfirmKind::ChangeFolderWhileRunning);
                } else {
                    out.push(Action::Navigate(Screen::Setup));
                }
            }

            let activity = footer_activity(model);
            let dock_h = if activity.is_some() { 72.0 } else { 38.0 };
            let dock_top = panel.bottom() - dock_h;
            ui.painter().hline(
                (panel.left() + 14.0)..=(panel.right() - 14.0),
                dock_top,
                Stroke::new(1.0_f32, color::OBSIDIAN_700),
            );
            let dock_rect = Rect::from_min_max(
                pos2(panel.left() + 14.0, dock_top + 10.0),
                pos2(panel.right() - 14.0, panel.bottom() - 10.0),
            );
            let mut dock = ui.new_child(
                UiBuilder::new()
                    .id_salt("rail_dock")
                    .max_rect(dock_rect)
                    .layout(Layout::bottom_up(Align::Min)),
            );
            dock.label(
                RichText::new(format!("Vesuvite v{}", env!("CARGO_PKG_VERSION")))
                    .font(theme::sans(11.0))
                    .color(color::CALCITE_500),
            );
            if let Some(text) = activity {
                dock.add_space(4.0);
                dock.label(
                    RichText::new(text)
                        .font(theme::sans(11.5))
                        .color(color::CALCITE_300),
                );
            }
        });
}

fn chip(
    ui: &mut egui::Ui,
    text: &str,
    font: egui::FontId,
    fg: egui::Color32,
    id: Id,
    clickable: bool,
) -> egui::Response {
    let inner = Frame::new()
        .fill(color::OBSIDIAN_800)
        .stroke(Stroke::new(1.0_f32, color::OBSIDIAN_700))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.label(RichText::new(text).font(font).color(fg));
        });
    if clickable {
        ui.interact(inner.response.rect, id, Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand)
    } else {
        ui.interact(inner.response.rect, id, Sense::hover())
    }
}

fn gpu_tooltip(model: &AppModel) -> String {
    match &model.gpu {
        crate::model::Probe::Pending => "Detecting your graphics card\u{2026}".to_owned(),
        crate::model::Probe::Failed(_) => {
            "No compatible Vulkan 1.3 graphics driver detected.".to_owned()
        }
        crate::model::Probe::Ready(report) => {
            let gpu = &report.chosen;
            if model.dev() {
                let drv = if gpu.driver_info.is_empty() {
                    gpu.driver_version.as_str()
                } else {
                    gpu.driver_info.as_str()
                };
                format!(
                    "{} \u{00B7} {} \u{00B7} {} \u{00B7} {drv}",
                    gpu.name,
                    gpu.vulkan_label(),
                    gpu.wave_label()
                )
            } else {
                format!(
                    "Active graphics card: {} ({})",
                    gpu.name,
                    gpu.vulkan_label()
                )
            }
        }
    }
}

fn top_bar(
    ctx: &egui::Context,
    model: &AppModel,
    screen: Screen,
    locked: bool,
    out: &mut Vec<Action>,
) {
    let (gpu_text, status_text, title_id_text) = top_bar_texts(model);
    let dev = model.dev();
    egui::TopBottomPanel::top("topbar")
        .exact_height(size::TOPBAR_H)
        .show_separator_line(false)
        .frame(
            Frame::new()
                .fill(color::OBSIDIAN_850)
                .inner_margin(Margin::symmetric(24, 0)),
        )
        .show(ctx, |ui| {
            let bar = ui.max_rect();
            ui.painter().hline(
                bar.x_range().expand(24.0),
                bar.bottom() + 0.5,
                Stroke::new(1.0_f32, color::OBSIDIAN_700),
            );
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.label(
                    RichText::new(breadcrumb(screen))
                        .font(theme::display(14.0))
                        .color(color::CALCITE_50),
                );
                if let Some(text) = &title_id_text {
                    let tone = match model.title.as_ref().map(|t| &t.verdict) {
                        Some(FolderVerdict::Valid) => Tone::Warm,
                        Some(FolderVerdict::NoManifest) => Tone::Warning,
                        _ => Tone::Error,
                    };
                    theme::dev_pill(ui, tone, text);
                    theme::dev_pill(ui, Tone::Info, "DEV");
                }

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    let locale = chip(
                        ui,
                        &locale_tag(model),
                        theme::sans(11.0),
                        color::CALCITE_50,
                        ui.id().with("top_locale"),
                        !locked,
                    );
                    if !locked && locale.clicked() {
                        out.push(Action::Navigate(Screen::Settings));
                        out.push(Action::OpenSettingsTab(SettingsTab::Display));
                    }
                    if screen != Screen::Home
                        && let Some(text) = &status_text
                    {
                        let tone = model.status_pill().map_or(Tone::Neutral, StatusPill::tone);
                        let clicked = if dev {
                            let r = theme::dev_pill(ui, tone, text);
                            ui.interact(r.rect, ui.id().with("top_status"), Sense::click())
                                .on_hover_cursor(CursorIcon::PointingHand)
                                .clicked()
                        } else {
                            theme::pill(ui, tone, text)
                                .on_hover_text("Open Shader Setup")
                                .clicked()
                        };
                        if clicked {
                            out.push(Action::Navigate(Screen::Shaders));
                        }
                    }
                    let gpu_font = if dev {
                        theme::mono(11.0)
                    } else {
                        theme::sans(12.0)
                    };
                    let _ = chip(
                        ui,
                        &gpu_text,
                        gpu_font,
                        color::CALCITE_300,
                        ui.id().with("top_gpu"),
                        false,
                    )
                    .on_hover_text(gpu_tooltip(model));
                });
            });
        });
}

fn footer_activity(model: &AppModel) -> Option<String> {
    if model.game_running() {
        return Some(match model.title.as_ref() {
            Some(t) => format!("Playing {}", t.label()),
            None => "Playing".to_owned(),
        });
    }
    if let crate::model::PrewarmJob::Running { progress, .. } = &model.prewarm {
        return Some(match progress.percent() {
            Some(p) => format!("Shader setup running \u{00B7} {p}%"),
            None => "Shader setup running".to_owned(),
        });
    }
    if model.pending_launch.is_some() {
        return Some(if model.pending_settings_saves > 0 {
            "Saving settings before launch\u{2026}".to_owned()
        } else if crate::app::settings_busy(model) {
            "Loading settings before launch\u{2026}".to_owned()
        } else {
            crate::app::CHECKING_SHADERS.to_owned()
        });
    }
    None
}

fn toasts(ctx: &egui::Context, model: &AppModel) {
    let live: Vec<&crate::model::Toast> = model
        .toasts
        .iter()
        .filter(|(_, at)| at.elapsed().as_secs_f32() < TOAST_SECS)
        .map(|(toast, _)| toast)
        .collect();
    if live.is_empty() {
        return;
    }
    egui::Area::new(Id::new("vesuvite_toasts"))
        .order(Order::Tooltip)
        .anchor(Align2::RIGHT_TOP, vec2(-20.0, size::TOPBAR_H + 12.0))
        .interactable(false)
        .show(ctx, |ui| {
            ui.set_max_width(420.0);
            for toast in live {
                let border = theme::tone_colors(toast.tone).2;
                let shown = Frame::new()
                    .fill(color::OBSIDIAN_800)
                    .stroke(Stroke::new(1.0_f32, border))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(Margin::symmetric(14, 10))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(&toast.text)
                                .font(theme::sans(12.5))
                                .color(color::CALCITE_50),
                        );
                    });
                let rect = shown.response.rect;
                ui.painter().rect_filled(
                    Rect::from_min_size(rect.min, vec2(3.0, rect.height())),
                    CornerRadius {
                        nw: 4,
                        ne: 0,
                        sw: 4,
                        se: 0,
                    },
                    border,
                );
            }
        });
}

fn confirm_copy(kind: &ConfirmKind) -> (&'static str, &'static str, &'static str) {
    match kind {
        ConfirmKind::StopGame => (
            "Stop the game?",
            "Anything you have not saved in the game will be lost.",
            "Stop Game",
        ),
        ConfirmKind::RemoveOldStores => (
            "Remove old shader folders?",
            "This deletes stale shader folders left behind by earlier driver versions. Your current shaders are kept.",
            "Remove Folders",
        ),
        ConfirmKind::ChangeFolderWhileRunning => (
            "Change folder while the game is running?",
            "The game keeps running with the current folder. The new folder applies the next time you press Play.",
            "Change Folder",
        ),
        ConfirmKind::ResetAllSettings => (
            "Reset all settings to defaults?",
            "This resets all game and overlay settings back to defaults. Your game folder and shader cache are kept.",
            "Reset All",
        ),
    }
}

fn confirm_modal(ctx: &egui::Context, local: &mut UiLocal, out: &mut Vec<Action>) {
    let Some(kind) = local.confirm.clone() else {
        return;
    };
    let (title, body, ok_label) = confirm_copy(&kind);
    let frame = Frame::new()
        .fill(color::OBSIDIAN_800)
        .stroke(Stroke::new(1.0_f32, color::OBSIDIAN_700))
        .corner_radius(CornerRadius::same(size::R_CARD))
        .inner_margin(Margin::same(size::CARD_PAD));
    let response = egui::Modal::new(Id::new("vesuvite_confirm"))
        .backdrop_color(color::SCRIM_80)
        .frame(frame)
        .show(ctx, |ui| {
            ui.set_width(420.0);
            theme::heading(ui, 18.0, title);
            ui.add_space(4.0);
            theme::body(ui, body);
            ui.add_space(16.0);
            let mut decision = None;
            ui.horizontal(|ui| {
                if theme::button(
                    ui,
                    ButtonKind::Subtle,
                    "Cancel",
                    vec2(120.0, size::H_MD),
                    true,
                )
                .clicked()
                {
                    decision = Some(false);
                }
                if theme::button(
                    ui,
                    ButtonKind::Danger,
                    ok_label,
                    vec2(0.0, size::H_MD),
                    true,
                )
                .clicked()
                {
                    decision = Some(true);
                }
            });
            decision
        });
    match response.inner {
        Some(true) => {
            out.push(match kind {
                ConfirmKind::StopGame => Action::StopGame,
                ConfirmKind::RemoveOldStores => Action::RemoveOldStores,
                ConfirmKind::ChangeFolderWhileRunning => Action::Navigate(Screen::Setup),
                ConfirmKind::ResetAllSettings => Action::ResetAllSettings,
            });
            local.confirm = None;
        }
        Some(false) => local.confirm = None,
        None if response.should_close() => local.confirm = None,
        None => {}
    }
}

pub fn render_for_test(
    model: &AppModel,
    local: &mut UiLocal,
    size: egui::Vec2,
) -> (Vec<String>, Vec<Action>) {
    let ctx = egui::Context::default();
    theme::install(&ctx);
    let input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
        ..egui::RawInput::default()
    };
    let mut out = Vec::new();
    let _sizing_frame = ctx.run(input.clone(), |ctx| show(ctx, model, local, &mut out));
    out.clear();
    let output = ctx.run(input, |ctx| show(ctx, model, local, &mut out));
    (theme::collect_text(&output), out)
}

#[cfg(test)]
pub(crate) mod picture;

#[cfg(test)]
pub(crate) mod fixtures {
    use std::path::PathBuf;

    use crate::model::{
        AppModel, CacheModeCaps, CacheReadiness, CacheReport, DeviceKind, DriverKind, EnvProfile,
        FileFacts, FolderVerdict, GameState, GpuInfo, GpuReport, KNOWN_EXE, VesuvitePaths,
        LauncherState, PLACEHOLDER_TITLE, PlayerSettings, PrewarmJob, Probe, ProfilerState,
        Provenance, RecordCounts, ReportJob, Screen, StoreDirReport, StoreHeader, TitleFolder,
        TitleManifest,
    };

    #[allow(dead_code)]
    pub fn model_fixture() -> AppModel {
        let selected = PathBuf::from("/mnt/nvme/scarlett-title");
        let cache_dir = PathBuf::from("/var/tmp/vesuvite-cache");
        let data_dir = PathBuf::from("/var/tmp/vesuvite-data");
        let pipelines_dir = cache_dir.join("pipelines");
        let store_path = pipelines_dir
            .join("pipeline-binaries")
            .join("0123456789abcdef");

        let gpu = GpuInfo {
            name: "NVIDIA GeForce RTX 4090".to_owned(),
            vendor_id: 0x10DE,
            device_id: 0x2684,
            device_kind: DeviceKind::Discrete,
            driver: DriverKind::NvidiaProprietary,
            driver_name: "NVIDIA".to_owned(),
            driver_info: "580.95.05".to_owned(),
            driver_version: "580.95.5.0".to_owned(),
            api_version: (1, 4, 0),
            pipeline_cache_uuid_hex: "0123456789abcdef0123456789abcdef".to_owned(),
            device_uuid_hex: "fedcba9876543210fedcba9876543210".to_owned(),
            driver_uuid_hex: "00112233445566778899aabbccddeeff".to_owned(),
            subgroup_size: 32,
            vram_mb: 24576,
            score: 1850,
            pipeline_binary_capable: true,
            cache_mode_caps: CacheModeCaps {
                descbuf: true,
                gpl_lto: true,
                ..CacheModeCaps::default()
            },
            extensions: vec![
                ("VK_EXT_descriptor_buffer", true),
                ("VK_EXT_graphics_pipeline_library", true),
                ("VK_KHR_pipeline_binary", true),
                ("VK_KHR_maintenance5", true),
                ("VK_KHR_ray_query", true),
                ("VK_KHR_acceleration_structure", true),
                ("VK_EXT_mesh_shader", true),
                ("VK_NV_optical_flow", true),
                ("VK_NV_low_latency2", true),
            ],
        };

        let store = StoreDirReport {
            dir_name: "0123456789abcdef".to_owned(),
            path: store_path,
            header: Ok(StoreHeader {
                version: 3,
                flags: 0,
                fingerprint_hex: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                    .to_owned(),
                created_unix: 1_700_000_000,
            }),
            idx: Some(FileFacts {
                len: 4096,
                modified_unix: 1_700_000_100,
            }),
            dat: Some(FileFacts {
                len: 1_048_576,
                modified_unix: 1_700_000_100,
            }),
            records: RecordCounts {
                pipelines: 128,
                shared_blobs: 32,
                aliases: 4,
                epochs: 1,
                valid_records: 165,
                torn_tail_bytes: 0,
            },
            locked: Some(false),
            file_id: None,
        };

        AppModel {
            screen: Screen::Home,
            state: LauncherState {
                version: 1,
                title_folder: Some(selected.clone()),
                ..LauncherState::default()
            },
            paths: VesuvitePaths {
                vesuvite_exe: Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")),
                vesuvite_root: Some(PathBuf::from("/opt/vesuvite")),
                cache_dir,
                cache_from: Provenance::Default,
                data_dir,
                data_from: Provenance::Default,
            },
            env: EnvProfile::default(),
            inherited_vesuvite_env: Vec::new(),
            preflight: Vec::new(),
            title: Some(TitleFolder {
                selected: selected.clone(),
                title_dir: selected.clone(),
                exe: Some(selected.join(KNOWN_EXE)),
                manifest: Some(TitleManifest {
                    title_id: 0x1234_5678,
                    title_id_text: Some("12345678".to_owned()),
                    store_id: "9TEST0000001".to_owned(),
                    display_name: Some(PLACEHOLDER_TITLE.to_owned()),
                    executable: Some(KNOWN_EXE.to_owned()),
                    pls_mb: 256,
                }),
                verdict: FolderVerdict::Valid,
            }),
            gpu: Probe::Ready(GpuReport {
                chosen: gpu.clone(),
                all: vec![gpu],
                filter: None,
                filter_matched: false,
                loader_api: (1, 4, 0),
            }),
            cache: Probe::Ready(CacheReport {
                pipelines_dir,
                pipelines_from: Provenance::Default,
                catalog: Some(FileFacts {
                    len: 65536,
                    modified_unix: 1_700_000_050,
                }),
                stores: vec![store],
                active_store: Some(0),
                old_dirs: Vec::new(),
                driver_caches: Vec::new(),
                journal: crate::model::JournalSnapshot::default(),
                busy: false,
                locks_checked: true,
                total_bytes: 1_500_000_000,
                readiness: CacheReadiness::Ready,
                probe_gen: 0,
                engine: crate::model::EngineFingerprint::test_fixture(
                    "ui-fixture",
                    crate::model::ShaderReplaceFlavor::Standard,
                ),
                engine_selection_gen: 0,
            }),
            settings: Probe::Ready(PlayerSettings::default()),
            settings_gen: 0,
            cache_probe_gen: 0,
            engine_selection_gen: 0,
            pending_settings_saves: 0,
            submitted_settings: None,
            pending_settings_reload: None,
            uncertain_reload_rebase: None,
            settings_disk_uncertain: false,
            pending_launch: None,
            pending_prewarm_completion: None,
            prewarm: PrewarmJob::Idle,
            prewarm_log: Default::default(),
            game: GameState::Idle,
            start_refusal: None,
            report: ReportJob::Idle,
            redaction_preview: Vec::new(),
            profiler: ProfilerState::default(),
            banners: Vec::new(),
            toasts: Vec::new(),
            resolved_cli: Some(
                "vesuvite run /mnt/nvme/scarlett-title/game_scarlett_master.exe --execute".to_owned(),
            ),
            dismissed: Vec::new(),
        }
    }

    #[allow(dead_code)]
    pub fn model_with_readiness(readiness: CacheReadiness) -> AppModel {
        let mut model = model_fixture();
        if let Probe::Ready(report) = &mut model.cache {
            report.readiness = readiness;
        }
        model
    }

    #[allow(dead_code)]
    pub struct Harness {
        ctx: egui::Context,
        size: egui::Vec2,
        frame: u32,
    }

    #[allow(dead_code)]
    impl Harness {
        pub fn new() -> Self {
            let ctx = egui::Context::default();
            crate::theme::install(&ctx);
            Self {
                ctx,
                size: egui::vec2(1440.0, 1800.0),
                frame: 0,
            }
        }

        pub fn with_size(mut self, w: f32, h: f32) -> Self {
            self.size = egui::vec2(w, h);
            self
        }

        pub fn frame(
            &mut self,
            model: &AppModel,
            local: &mut crate::model::UiLocal,
            events: Vec<egui::Event>,
            out: &mut Vec<crate::model::Action>,
        ) -> egui::FullOutput {
            self.frame += 1;
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, self.size)),
                time: Some(f64::from(self.frame) / 60.0),
                events,
                ..egui::RawInput::default()
            };
            self.ctx
                .run(input, |ctx| super::show(ctx, model, local, out))
        }

        pub fn click_text(
            &mut self,
            model: &AppModel,
            local: &mut crate::model::UiLocal,
            needle: &str,
        ) -> Vec<crate::model::Action> {
            let mut out = Vec::new();
            self.frame(model, local, Vec::new(), &mut out);
            let first = self.frame(model, local, Vec::new(), &mut out);
            out.clear();
            let pos =
                find_text(&first, needle).unwrap_or_else(|| panic!("text {needle:?} not rendered"));
            let button = |pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            self.frame(model, local, vec![egui::Event::PointerMoved(pos)], &mut out);
            self.frame(model, local, vec![button(true)], &mut out);
            self.frame(model, local, vec![button(false)], &mut out);
            self.frame(model, local, Vec::new(), &mut out);
            out
        }
    }

    fn find_in(shape: &egui::Shape, needle: &str) -> Option<egui::Pos2> {
        match shape {
            egui::Shape::Text(text) if text.galley.text() == needle => {
                Some(text.pos + text.galley.rect.center().to_vec2())
            }
            egui::Shape::Vec(children) => children.iter().find_map(|c| find_in(c, needle)),
            _ => None,
        }
    }

    pub fn find_text(output: &egui::FullOutput, needle: &str) -> Option<egui::Pos2> {
        output.shapes.iter().find_map(|c| find_in(&c.shape, needle))
    }

    #[allow(dead_code)]
    fn find_text_rect_in(shape: &egui::Shape, needle: &str) -> Option<egui::Rect> {
        match shape {
            egui::Shape::Text(text) if text.galley.text().contains(needle) => {
                Some(text.visual_bounding_rect())
            }
            egui::Shape::Vec(children) => children.iter().find_map(|c| find_text_rect_in(c, needle)),
            _ => None,
        }
    }

    #[allow(dead_code)]
    pub fn find_text_clip(
        output: &egui::FullOutput,
        needle: &str,
    ) -> Option<(egui::Rect, egui::Rect)> {
        output.shapes.iter().find_map(|clipped| {
            find_text_rect_in(&clipped.shape, needle).map(|rect| (rect, clipped.clip_rect))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::{model_fixture, model_with_readiness};
    use super::*;
    use crate::model::{
        CacheReadiness, GameState, GpuInfo, GpuReport, PLAYER_BANLIST, PrewarmJob, Probe,
        SetupReason, TitleFolder,
    };

    const TRADEMARKS: [&str; 4] = ["Grand Theft", "Rockstar", "GTA", "Vice City"];

    fn texts(model: &AppModel) -> String {
        let mut local = UiLocal::default();
        render_for_test(model, &mut local, vec2(1440.0, 1800.0))
            .0
            .join("\n")
    }

    fn assert_clean(label: &str, text: &str) {
        for term in PLAYER_BANLIST.iter().chain(TRADEMARKS.iter()) {
            assert!(!text.contains(term), "{label}: banned {term:?} in\n{text}");
        }
    }

    fn folder(verdict: FolderVerdict, exe: bool) -> TitleFolder {
        let mut title = model_fixture().title.expect("fixture title");
        title.verdict = verdict;
        if !exe {
            title.exe = None;
        }
        title
    }

    #[test]
    fn background_prewarm_footer_shows_percent_without_eta() {
        let mut model = model_fixture();
        let mut phases = [crate::model::PhaseProgress::default(); 4];
        phases[0] = crate::model::PhaseProgress { done: 1, total: 100 };
        let progress = crate::model::PrewarmProgress {
            phases,
            scheduled: true,
            ..Default::default()
        };
        model.prewarm = PrewarmJob::Running {
            progress,
            started: std::time::Instant::now(),
            background: true,
        };
        let shown = texts(&model);
        assert!(shown.contains("Shader setup running \u{00B7} 1%"), "{shown}");
        for eta in ["left", "Estimating", "Almost done"] {
            assert!(!shown.contains(eta), "unexpected {eta:?} in\n{shown}");
        }
    }

    #[test]
    fn breadcrumb_names_match_design() {
        assert_eq!(breadcrumb(Screen::Setup), "Setup");
        assert_eq!(breadcrumb(Screen::Home), "Home");
        assert_eq!(breadcrumb(Screen::Shaders), "Shaders");
        assert_eq!(breadcrumb(Screen::Settings), "Settings");
        assert_eq!(breadcrumb(Screen::Report), "Report Issue");
    }

    #[test]
    fn rail_has_no_hud_preview() {
        let labels: Vec<&str> = RAIL_ITEMS.iter().map(|(_, _, tip)| *tip).collect();
        assert_eq!(labels, ["Home", "Shaders", "Settings", "Report Issue"]);
        assert!(!texts(&model_fixture()).contains("HUD Preview"));
    }

    #[test]
    fn top_bar_texts_player_and_dev() {
        let mut model = model_fixture();
        let (gpu, status, id) = top_bar_texts(&model);
        assert_eq!(gpu, "RTX 4090");
        assert_eq!(status.as_deref(), Some("Shaders Ready"));
        assert_eq!(id, None);

        model.state.developer_mode = true;
        let (gpu, status, id) = top_bar_texts(&model);
        assert_eq!(gpu, "RTX 4090 \u{00B7} Vulkan 1.4 \u{00B7} wave32");
        assert_eq!(status.as_deref(), Some("WARM"));
        assert_eq!(id.as_deref(), Some("TITLE ID 0x12345678"));

        model.gpu = Probe::Pending;
        model.cache = Probe::Pending;
        let (gpu, status, _) = top_bar_texts(&model);
        assert_eq!(gpu, "Checking GPU\u{2026}");
        assert_eq!(status, None);
    }

    #[test]
    fn dev_status_covers_every_pill() {
        assert_eq!(dev_status_text(StatusPill::ShadersReady), "WARM");
        assert_eq!(dev_status_text(StatusPill::NoCatalog), "NO CATALOG");
        assert_eq!(
            dev_status_text(StatusPill::FirstTimeSetup),
            "COLD \u{00B7} PREWARM REQ"
        );
        assert_eq!(dev_status_text(StatusPill::DriverUpdated), "DRIVER CHANGED");
        assert_eq!(
            dev_status_text(StatusPill::Compiling(Some(42))),
            "COMPILING \u{00B7} 42%"
        );
        assert_eq!(dev_status_text(StatusPill::Compiling(None)), "COMPILING");
    }

    #[test]
    fn banner_copy_matches_spec_table() {
        let (tone, title, _, action) = banner_copy(&BannerKind::GpuNotReady);
        assert_eq!(tone, Tone::Error);
        assert_eq!(title, "No compatible graphics driver found.");
        assert_eq!(action, Some("Check Again"));
        let (tone, _, body, action) = banner_copy(&BannerKind::DriverChanged);
        assert_eq!(tone, Tone::Warning);
        assert_eq!(body, "");
        assert_eq!(action, Some("Prepare Shaders Now"));
        assert_eq!(banner_copy(&BannerKind::NoManifest).3, None);
        assert_eq!(banner_copy(&BannerKind::VesuviteMissing).3, None);
    }

    #[test]
    fn player_mode_shows_a_single_banner_and_dev_shows_all() {
        let mut model = model_fixture();
        model.banners = vec![BannerKind::NoManifest, BannerKind::GpuNotReady];
        let player = texts(&model);
        assert!(player.contains("No compatible graphics driver found."));
        assert!(!player.contains("No title manifest was found"));

        model.state.developer_mode = true;
        let dev = texts(&model);
        assert!(dev.contains("No compatible graphics driver found."));
        assert!(dev.contains("No title manifest was found"));
    }

    #[test]
    fn dismissed_banners_are_hidden() {
        let mut model = model_fixture();
        model.banners = vec![BannerKind::GameCrashed];
        model.dismissed = vec![BannerKind::GameCrashed];
        assert!(!texts(&model).contains("The game closed unexpectedly."));
    }

    #[test]
    fn missing_title_forces_setup_screen() {
        let mut model = model_fixture();
        model.title = None;
        assert_eq!(effective_screen(&model), Screen::Setup);
        model.screen = Screen::Report;
        assert_eq!(effective_screen(&model), Screen::Report);
        model.screen = Screen::Settings;
        model.title = Some(folder(FolderVerdict::MissingExecutable, false));
        assert_eq!(effective_screen(&model), Screen::Setup);
        model.title = Some(folder(FolderVerdict::Valid, true));
        assert_eq!(effective_screen(&model), Screen::Settings);
    }

    #[test]
    fn toasts_render_until_they_expire() {
        let mut model = model_fixture();
        let fresh = std::time::Instant::now();
        let stale = fresh
            .checked_sub(std::time::Duration::from_secs(10))
            .unwrap_or(fresh);
        model.toasts = vec![
            (
                crate::model::Toast {
                    tone: Tone::Info,
                    text: "Copied CLI".to_owned(),
                },
                fresh,
            ),
            (
                crate::model::Toast {
                    tone: Tone::Info,
                    text: "Old news".to_owned(),
                },
                stale,
            ),
        ];
        let shown = texts(&model);
        assert!(shown.contains("Copied CLI"));
        assert!(!shown.contains("Old news"));
    }

    #[test]
    fn confirm_modal_emits_action_and_clears() {
        let mut model = model_fixture();
        model.game = GameState::Idle;
        let mut local = UiLocal {
            confirm: Some(ConfirmKind::RemoveOldStores),
            ..UiLocal::default()
        };
        let mut harness = fixtures::Harness::new();
        let out = harness.click_text(&model, &mut local, "Remove Folders");
        assert!(out.contains(&Action::RemoveOldStores), "{out:?}");
        assert_eq!(local.confirm, None);

        let mut local = UiLocal {
            confirm: Some(ConfirmKind::StopGame),
            ..UiLocal::default()
        };
        let mut harness = fixtures::Harness::new();
        let out = harness.click_text(&model, &mut local, "Cancel");
        assert!(out.is_empty(), "{out:?}");
        assert_eq!(local.confirm, None);
    }

    #[test]
    fn rail_click_navigates() {
        let model = model_fixture();
        let mut local = UiLocal::default();
        let mut harness = fixtures::Harness::new();
        let out = harness.click_text(&model, &mut local, "EN");
        assert!(
            out.contains(&Action::OpenSettingsTab(SettingsTab::Display)),
            "{out:?}"
        );
    }

    #[test]
    fn labeled_sidebar_and_single_language_chip() {
        assert_eq!(size::RAIL_W, 184.0);
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        let mut harness = fixtures::Harness::new().with_size(1100.0, 720.0);
        let mut out = Vec::new();
        harness.frame(&model, &mut local, Vec::new(), &mut out);
        let rendered = harness.frame(&model, &mut local, Vec::new(), &mut out);
        let all_texts = theme::collect_text(&rendered);

        for label in ["Vesuvite", "Home", "Shaders", "Settings", "Report Issue", "Game Folder"] {
            assert!(
                all_texts.iter().any(|t| t == label),
                "missing sidebar label {label:?} in {all_texts:?}"
            );
        }
        assert!(
            all_texts
                .iter()
                .any(|t| t == &format!("Vesuvite v{}", env!("CARGO_PKG_VERSION"))),
            "missing version dock caption in {all_texts:?}"
        );
        let en_count = all_texts.iter().filter(|t| t.as_str() == "EN").count();
        assert_eq!(en_count, 1, "language chip must appear once, got {en_count}");
        let en_pos = fixtures::find_text(&rendered, "EN").expect("language chip");
        assert!(en_pos.x > size::RAIL_W, "language chip must be in top bar, got {en_pos:?}");

        let out = harness.click_text(&model, &mut local, "Game Folder");
        assert!(out.contains(&Action::Navigate(Screen::Setup)), "{out:?}");

        model.pending_settings_saves = 1;
        let out = harness.click_text(&model, &mut local, "Game Folder");
        assert!(out.is_empty(), "Game Folder must be disabled while saving: {out:?}");

        model.pending_settings_saves = 0;
        model.pending_settings_reload = Some(crate::model::PendingReloadRebase {
            generation: 1,
            submitted_rev: 1,
            kind: crate::model::SubmittedSettingsKind::Save,
        });
        let out = harness.click_text(&model, &mut local, "Game Folder");
        assert!(out.is_empty(), "Game Folder must be disabled while reloading: {out:?}");

        model.pending_settings_reload = None;
        model.game = GameState::Running {
            pid: 9,
            started: std::time::Instant::now(),
            veprof: None,
        };
        let out = harness.click_text(&model, &mut local, "Game Folder");
        assert!(out.is_empty(), "{out:?}");
        assert_eq!(local.confirm, Some(ConfirmKind::ChangeFolderWhileRunning));
    }

    #[test]
    fn toasts_anchor_at_right_top_below_topbar() {
        let mut model = model_fixture();
        model.toasts.push((
            crate::model::Toast {
                tone: Tone::Info,
                text: "Saved settings".to_owned(),
            },
            std::time::Instant::now(),
        ));
        let mut local = UiLocal::default();
        let mut harness = fixtures::Harness::new().with_size(1100.0, 720.0);
        let mut out = Vec::new();
        harness.frame(&model, &mut local, Vec::new(), &mut out);
        let rendered = harness.frame(&model, &mut local, Vec::new(), &mut out);
        let (rect, _) = fixtures::find_text_clip(&rendered, "Saved settings").expect("toast text");
        assert!(rect.right() > 700.0, "toast should be on right: {rect:?}");
        assert!(
            rect.top() >= size::TOPBAR_H && rect.top() < size::TOPBAR_H + 80.0,
            "toast should be anchored below topbar: {rect:?}"
        );
    }

    #[test]
    fn top_bar_omits_readiness_pill_on_home_and_shows_on_other_screens() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        let mut harness = fixtures::Harness::new().with_size(1100.0, 720.0);
        let mut out = Vec::new();
        harness.frame(&model, &mut local, Vec::new(), &mut out);
        let home_out = harness.frame(&model, &mut local, Vec::new(), &mut out);
        let home_texts = theme::collect_text(&home_out);
        assert_eq!(
            home_texts.iter().filter(|t| t.as_str() == "Shaders Ready").count(),
            1,
            "Home should render exactly one readiness pill (inside hero)"
        );

        model.screen = Screen::Report;
        harness.frame(&model, &mut local, Vec::new(), &mut out);
        let report_out = harness.frame(&model, &mut local, Vec::new(), &mut out);
        let pill_pos = fixtures::find_text(&report_out, "Shaders Ready")
            .expect("non-Home screens should show top-bar readiness pill");
        assert!(pill_pos.y < size::TOPBAR_H, "pill must be in top bar: {pill_pos:?}");
    }

    #[test]
    fn reset_all_settings_modal_is_clean_and_emits_action() {
        let model = model_fixture();
        let mut local = UiLocal {
            confirm: Some(ConfirmKind::ResetAllSettings),
            ..UiLocal::default()
        };
        assert_clean("reset all modal", &texts(&model));
        let mut harness = fixtures::Harness::new();
        let out = harness.click_text(&model, &mut local, "Reset All");
        assert!(out.contains(&Action::ResetAllSettings), "{out:?}");
        assert_eq!(local.confirm, None);
    }

    #[test]
    fn custom_language_never_leaks_banned_raw_text_in_player_mode() {
        let mut model = model_fixture();
        if let Probe::Ready(settings) = &mut model.settings {
            settings.language = Choice::Other("VSV_SECRET".to_owned());
        }
        assert_clean("player custom language", &texts(&model));
    }

    #[test]
    fn gpu_chip_is_hover_only_without_pointing_hand() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        let mut harness = fixtures::Harness::new();
        let mut out = Vec::new();
        harness.frame(&model, &mut local, Vec::new(), &mut out);
        let rendered = harness.frame(&model, &mut local, Vec::new(), &mut out);
        let pos = fixtures::find_text(&rendered, "RTX 4090").expect("gpu chip text");
        let hovered = harness.frame(
            &model,
            &mut local,
            vec![egui::Event::PointerMoved(pos)],
            &mut out,
        );
        assert_ne!(
            hovered.platform_output.cursor_icon,
            CursorIcon::PointingHand
        );
        let clicked = harness.click_text(&model, &mut local, "RTX 4090");
        assert!(clicked.is_empty(), "{clicked:?}");

        let player_tip = gpu_tooltip(&model);
        assert!(player_tip.contains("NVIDIA GeForce RTX 4090"));
        assert!(player_tip.contains("Vulkan 1.4"));
        assert_clean("gpu tooltip player", &player_tip);

        model.state.developer_mode = true;
        let dev_tip = gpu_tooltip(&model);
        assert!(dev_tip.contains("wave32"));
        assert!(dev_tip.contains("580.95.05"));
    }

    #[test]
    fn player_mode_has_no_banned_text() {
        let verdicts = [
            FolderVerdict::Valid,
            FolderVerdict::NoManifest,
            FolderVerdict::InsideRepo {
                root: "/opt/vesuvite".into(),
            },
            FolderVerdict::MissingExecutable,
            FolderVerdict::Unreadable("denied".to_owned()),
        ];
        for verdict in verdicts {
            let mut model = model_fixture();
            model.screen = Screen::Setup;
            let has_exe = !matches!(verdict, FolderVerdict::MissingExecutable);
            model.title = Some(folder(verdict.clone(), has_exe));
            assert_clean(&format!("setup {verdict:?}"), &texts(&model));
        }

        let states = [
            ("ready", CacheReadiness::Ready),
            ("no catalog", CacheReadiness::NoCatalog),
            (
                "cold",
                CacheReadiness::NeedsSetup {
                    reason: SetupReason::NeverPrepared,
                },
            ),
            (
                "driver",
                CacheReadiness::DriverChanged {
                    was: Some("1".to_owned()),
                    now: "2".to_owned(),
                },
            ),
            ("busy", CacheReadiness::Busy),
        ];
        for (label, readiness) in states {
            let mut model = model_with_readiness(readiness);
            model.banners = vec![BannerKind::DriverChanged];
            assert_clean(&format!("home {label}"), &texts(&model));
        }

        let mut running = model_fixture();
        running.game = GameState::Running {
            pid: 42,
            started: std::time::Instant::now(),
            veprof: None,
        };
        assert_clean("home running", &texts(&running));

        let mut failed = model_fixture();
        failed.game =
            GameState::FailedToStart("spawn failed: VSV_VK_DEBUG --card-budget".to_owned());
        assert_clean("home failed", &texts(&failed));

        let mut prewarm = model_fixture();
        prewarm.prewarm = PrewarmJob::Running {
            progress: crate::model::PrewarmProgress::default(),
            started: std::time::Instant::now(),
            background: false,
        };
        assert_clean("home prewarm", &texts(&prewarm));
    }

    #[test]
    fn dev_mode_shows_resolved_cli() {
        let mut model = model_fixture();
        model.state.developer_mode = true;
        let shown = texts(&model);
        assert!(shown.contains("Resolved CLI"), "{shown}");
        assert!(shown.contains("vesuvite run /mnt/nvme/scarlett-title/game_scarlett_master.exe"));
        assert!(shown.contains("TITLE ID 0x12345678"));
        assert!(shown.contains("Launch + Record .veprof"));
    }

    #[test]
    fn render_never_panics_for_pending_and_failed_probes() {
        let probes: [fn(&mut AppModel); 4] = [
            |m| m.gpu = Probe::Pending,
            |m| m.gpu = Probe::Failed("no device".to_owned()),
            |m| m.cache = Probe::Pending,
            |m| {
                m.cache = Probe::Failed("io".to_owned());
                m.settings = Probe::Failed("io".to_owned());
            },
        ];
        for apply in probes {
            for screen in [Screen::Home, Screen::Setup] {
                for dev in [false, true] {
                    let mut model = model_fixture();
                    apply(&mut model);
                    model.screen = screen;
                    model.state.developer_mode = dev;
                    let _ = texts(&model);
                }
            }
        }
        let mut sub_minimum = model_fixture();
        if let Probe::Ready(report) = &mut sub_minimum.gpu {
            let mut weak: GpuInfo = report.chosen.clone();
            weak.api_version = (1, 1, 0);
            *report = GpuReport {
                chosen: weak.clone(),
                all: vec![weak],
                ..report.clone()
            };
        }
        sub_minimum.screen = Screen::Setup;
        let _ = texts(&sub_minimum);
    }
}
