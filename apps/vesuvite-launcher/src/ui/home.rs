use std::time::{Duration, Instant};

use egui::{
    Align, CornerRadius, CursorIcon, Label, Layout, Rect, RichText, Sense, Stroke, StrokeKind,
    UiBuilder, Vec2, pos2, vec2,
};

use crate::model::{
    Action, AppModel, CacheReadiness, Choice, ConfirmKind, ConsoleProfile, DisplayMode, DriverKind,
    FrameCap, GameState, HudMode, LoadingFpsCap, PLACEHOLDER_TITLE, PreflightIssue, PrewarmJob,
    Screen, SettingsTab, SetupReason, StatusPill, Tone, UiLocal, Upscaler, UpscalerMode,
    progress_pct,
};
use crate::theme::{self, ButtonKind, color, size};
use crate::ui::art;

const CARD_GAP: f32 = 16.0;
const MIN_CARD_W: f32 = 240.0;
const HERO_H: f32 = 280.0;
const CARD_H: f32 = 216.0;
const STOP_ARM_SECS: u64 = 3;

fn quick_patch_enabled(model: &AppModel) -> bool {
    model.pending_settings_saves == 0
        && model.pending_settings_reload.is_none()
        && !model.settings_disk_uncertain
}

fn folder_change_enabled(model: &AppModel) -> bool {
    model.pending_settings_saves == 0 && model.pending_settings_reload.is_none()
}

fn custom_value_label(model: &AppModel, raw: &str) -> String {
    if model.dev() {
        format!("Custom ({raw})")
    } else {
        "Custom value".to_owned()
    }
}

fn console(model: &AppModel) -> ConsoleProfile {
    match model.settings.ready().map(|s| &s.console) {
        Some(Choice::Known(c)) => *c,
        _ => ConsoleProfile::default(),
    }
}

fn hud_mode(model: &AppModel) -> HudMode {
    match model.settings.ready().map(|s| &s.hud) {
        Some(Choice::Known(m)) => *m,
        _ => HudMode::Off,
    }
}

fn needs_setup(model: &AppModel) -> bool {
    matches!(
        model.cache.ready().map(|c| &c.readiness),
        Some(CacheReadiness::NeedsSetup { .. } | CacheReadiness::DriverChanged { .. })
    )
}

fn title_label(model: &AppModel) -> String {
    model
        .title
        .as_ref()
        .map_or_else(|| PLACEHOLDER_TITLE.to_owned(), |t| t.label())
}

pub fn play_action(model: &AppModel) -> Option<Action> {
    let runtime_missing = model.paths.vesuvite_exe.is_none()
        || model.preflight.iter().any(|issue| {
            matches!(
                issue,
                PreflightIssue::VesuviteMissing { .. } | PreflightIssue::ShaderReplaceMissing { .. }
            )
        });
    let title_ok = model.title.as_ref().is_some_and(|t| t.can_continue());
    if runtime_missing || model.game_running() || model.prewarm_running() || !title_ok {
        return None;
    }
    if needs_setup(model) {
        Some(Action::StartPrewarm)
    } else {
        Some(Action::Play)
    }
}

pub fn launch_note(model: &AppModel) -> String {
    let profile = console(model).title();
    if let GameState::Running { started, .. } = &model.game {
        let secs = started.elapsed().as_secs();
        return format!(
            "Playing \u{00B7} started {:02}:{:02} ago",
            secs / 60,
            secs % 60
        );
    }
    if model.prewarm_running() {
        return "Shader setup is running \u{2014} Play unlocks when it finishes".to_owned();
    }
    match model.cache.ready().map(|c| &c.readiness) {
        Some(CacheReadiness::NeedsSetup {
            reason: SetupReason::Incomplete { progress },
        }) => match progress {
            Some((done, total)) if *total > 0 => {
                let pct = progress_pct(*done, *total).unwrap_or(0);
                format!("Shader setup paused at {pct}% \u{00B7} finish before playing")
            }
            _ => "Shader setup incomplete \u{00B7} finish before playing".to_owned(),
        },
        Some(CacheReadiness::NeedsSetup {
            reason: SetupReason::EngineUpdated,
        }) => "Update installed \u{00B7} quick shader refresh needed".to_owned(),
        Some(CacheReadiness::NeedsSetup { .. } | CacheReadiness::DriverChanged { .. }) => {
            format!("One-time shader setup needed \u{00B7} {profile} profile")
        }
        Some(CacheReadiness::NoCatalog) => {
            "Shaders will be prepared automatically after your first launch.".to_owned()
        }
        Some(CacheReadiness::Ready) => format!("Instant start \u{00B7} {profile} profile"),
        Some(CacheReadiness::Busy) => "Shaders are being prepared in the background.".to_owned(),
        None => format!("{profile} profile"),
    }
}

fn mode_name(mode: UpscalerMode) -> &'static str {
    match mode {
        UpscalerMode::Native => "Native",
        UpscalerMode::UltraQuality => "Ultra Quality",
        UpscalerMode::Quality => "Quality",
        UpscalerMode::Balanced => "Balanced",
        UpscalerMode::Performance => "Performance",
        UpscalerMode::UltraPerformance => "Ultra Performance",
    }
}

pub fn upscaling_summary(model: &AppModel) -> String {
    let Some(settings) = model.settings.ready() else {
        return "Game default".to_owned();
    };
    if let Choice::Other(raw) = &settings.upscaler {
        return custom_value_label(model, raw);
    }
    let mode = match &settings.upscaler_mode {
        Choice::Known(m) => Some(*m),
        Choice::Other(raw) => return custom_value_label(model, raw),
        Choice::Default => None,
    };
    if mode == Some(UpscalerMode::Native) {
        return "Native".to_owned();
    }
    let name = match &settings.upscaler {
        Choice::Known(Upscaler::Off) => return "Native".to_owned(),
        Choice::Known(Upscaler::Dlss) => "DLSS",
        Choice::Known(Upscaler::Fsr) => "FSR",
        Choice::Known(Upscaler::DittoSr) => "DittoSR",
        Choice::Default | Choice::Other(_) => return "Game default".to_owned(),
    };
    match mode {
        Some(m) => format!("{name} {}", mode_name(m)),
        None => name.to_owned(),
    }
}

fn frame_cap_summary(model: &AppModel) -> String {
    match model.settings.ready().map(|s| &s.frame_rate) {
        Some(Choice::Known(FrameCap::Zero)) => "Uncapped".to_owned(),
        Some(Choice::Known(FrameCap::Fps30)) => "30 FPS".to_owned(),
        Some(Choice::Known(FrameCap::Fps40)) => "40 FPS".to_owned(),
        Some(Choice::Known(FrameCap::Fps60)) => "60 FPS".to_owned(),
        Some(Choice::Other(raw)) => custom_value_label(model, raw),
        _ => "Game default".to_owned(),
    }
}

fn loading_cap_summary(model: &AppModel) -> String {
    match model.settings.ready().map(|s| &s.loading_fps_cap) {
        Some(Choice::Known(LoadingFpsCap::Off)) => "Off".to_owned(),
        Some(Choice::Known(LoadingFpsCap::Fps30)) => "30 FPS".to_owned(),
        Some(Choice::Known(LoadingFpsCap::Fps60)) => "60 FPS".to_owned(),
        Some(Choice::Known(LoadingFpsCap::Fps120)) => "120 FPS".to_owned(),
        Some(Choice::Other(raw)) => custom_value_label(model, raw),
        _ => "60 FPS".to_owned(),
    }
}

fn resolution_summary(model: &AppModel) -> String {
    match model.settings.ready().map(|s| &s.resolution) {
        Some(Choice::Known(res)) => res.clone(),
        Some(Choice::Other(raw)) => custom_value_label(model, raw),
        _ => "Game default".to_owned(),
    }
}

fn display_summary(model: &AppModel) -> String {
    match model.settings.ready().map(|s| &s.display_mode) {
        Some(Choice::Known(DisplayMode::Borderless)) => "Borderless".to_owned(),
        Some(Choice::Known(DisplayMode::Windowed)) => "Windowed".to_owned(),
        Some(Choice::Other(raw)) => custom_value_label(model, raw),
        _ => "Game default".to_owned(),
    }
}

fn upscaling_note(model: &AppModel) -> Option<&'static str> {
    let gpu = &model.gpu.ready()?.chosen;
    let dlss = matches!(
        model.settings.ready().map(|s| &s.upscaler),
        Some(Choice::Known(Upscaler::Dlss))
    );
    if dlss && !gpu.is_nvidia() {
        return Some("DLSS needs an NVIDIA graphics card.");
    }
    if gpu.driver == DriverKind::Lavapipe {
        return Some("Software rendering is active, so expect low frame rates.");
    }
    None
}

fn hero_pill(model: &AppModel) -> (Tone, String) {
    if model.game_running() {
        return (Tone::Warm, "Running".to_owned());
    }
    match model.status_pill() {
        Some(StatusPill::ShadersReady) => (Tone::Warm, "Shaders Ready".to_owned()),
        Some(StatusPill::NoCatalog) => (Tone::Neutral, "No Shader Catalog".to_owned()),
        Some(StatusPill::FirstTimeSetup) => {
            (Tone::Compiling, "First-Time Shader Setup Needed".to_owned())
        }
        Some(StatusPill::SetupIncomplete(Some(pct))) => (
            Tone::Warning,
            format!("Shader Setup Incomplete \u{00B7} {pct}%"),
        ),
        Some(StatusPill::SetupIncomplete(None)) => {
            (Tone::Warning, "Shader Setup Incomplete".to_owned())
        }
        Some(pill @ StatusPill::DriverUpdated) => (pill.tone(), pill.label()),
        Some(pill @ StatusPill::EngineUpdated) => (pill.tone(), pill.label()),
        Some(StatusPill::Compiling(_)) => (Tone::Compiling, "Shaders Compiling".to_owned()),
        None => (Tone::Neutral, "Checking shaders\u{2026}".to_owned()),
    }
}

pub fn show(ui: &mut egui::Ui, model: &AppModel, local: &mut UiLocal, out: &mut Vec<Action>) {
    super::column(ui, size::GRID_W, |ui| {
        errors(ui, model, out);
        hero(ui, model, local, out);
        ui.add_space(CARD_GAP);
        cards(ui, model, out);
        if model.dev() {
            ui.add_space(CARD_GAP);
            gate_card(ui, model);
            ui.add_space(CARD_GAP);
            resolved_cli_card(ui, model, out);
            ui.add_space(size::PAGE_PAD);
        }
    });
}

fn errors(ui: &mut egui::Ui, model: &AppModel, out: &mut Vec<Action>) {
    let dev = model.dev();
    if let GameState::FailedToStart(message) = &model.game {
        let body = if dev {
            message.as_str()
        } else {
            "Check that your game folder is still available, then try again."
        };
        let action = theme::banner(
            ui,
            Tone::Error,
            "The game could not start.",
            body,
            Some("Report Issue"),
        );
        if action.is_some_and(|r| r.clicked()) {
            out.push(Action::Navigate(Screen::Report));
        }
        ui.add_space(12.0);
    }
    if let PrewarmJob::Failed { error, exit, .. } = &model.prewarm {
        let body = if dev || exit.as_ref().is_some_and(crate::refusal::is_refusal) {
            error.as_str()
        } else {
            "You can try again from the Shaders page."
        };
        let action = theme::banner(
            ui,
            Tone::Error,
            "Shader setup did not finish.",
            body,
            Some("Open Shaders"),
        );
        if action.is_some_and(|r| r.clicked()) {
            out.push(Action::Navigate(Screen::Shaders));
        }
        ui.add_space(12.0);
    }
}

fn hero(ui: &mut egui::Ui, model: &AppModel, local: &mut UiLocal, out: &mut Vec<Action>) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), HERO_H), Sense::hover());
    let radius = CornerRadius::same(size::R_HERO);
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, radius, color::OBSIDIAN_850);
    art::hero_crystals(&painter, rect);
    painter.rect_stroke(
        rect,
        radius,
        Stroke::new(1.0_f32, color::OBSIDIAN_700),
        StrokeKind::Inside,
    );

    let content = Rect::from_min_max(
        rect.min + vec2(28.0, 22.0),
        pos2(rect.right() - 28.0, rect.bottom() - 20.0),
    );
    let mut child = ui.new_child(
        UiBuilder::new()
            .id_salt("hero_content")
            .max_rect(content)
            .layout(Layout::top_down(Align::Min)),
    );
    hero_content(&mut child, model, local, out);
}

fn hero_content(ui: &mut egui::Ui, model: &AppModel, local: &mut UiLocal, out: &mut Vec<Action>) {
    let (tone, pill_text) = hero_pill(model);
    ui.horizontal(|ui| {
        theme::heading(ui, 28.0, &title_label(model));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let resp = theme::pill(ui, tone, &pill_text)
                .on_hover_text("Open Shader Setup")
                .on_hover_cursor(CursorIcon::PointingHand);
            if resp.clicked() {
                out.push(Action::Navigate(Screen::Shaders));
            }
        });
    });

    let path = model.title.as_ref().map_or_else(
        || "No folder selected".to_owned(),
        |t| t.selected.display().to_string(),
    );
    let can_change_folder = folder_change_enabled(model);
    ui.horizontal(|ui| {
        let reserve = 140.0;
        let width = (ui.available_width() - reserve).max(80.0);
        ui.allocate_ui_with_layout(
            vec2(width, 20.0),
            Layout::left_to_right(Align::Center),
            |ui| {
                ui.add(
                    Label::new(
                        RichText::new(path)
                            .font(theme::mono(12.0))
                            .color(color::CALCITE_500),
                    )
                    .truncate(),
                );
            },
        );
        ui.label(RichText::new("\u{00B7}").color(color::CALCITE_700));
        if theme::button(
            ui,
            ButtonKind::Link,
            "Change folder",
            Vec2::ZERO,
            can_change_folder,
        )
        .clicked()
        {
            if model.game_running() {
                local.confirm = Some(ConfirmKind::ChangeFolderWhileRunning);
            } else {
                out.push(Action::Navigate(Screen::Setup));
            }
        }
    });

    ui.add_space(12.0);
    let mut current_console = console(model);
    let console_enabled = quick_patch_enabled(model);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        ui.label(
            RichText::new("Console Profile")
                .font(theme::sans(12.5))
                .color(color::CALCITE_300),
        );
        let options = [
            (ConsoleProfile::SeriesX, "Xbox Series X"),
            (ConsoleProfile::SeriesS, "Xbox Series S"),
        ];
        if theme::segmented(ui, &mut current_console, &options, console_enabled) {
            out.push(Action::SetConsole(current_console));
        }
        if let Some(Choice::Other(raw)) = model.settings.ready().map(|s| &s.console) {
            ui.label(
                RichText::new(custom_value_label(model, raw))
                    .font(theme::sans(11.5))
                    .color(color::CALCITE_500),
            );
        }
    });

    ui.add_space(16.0);
    let action = play_action(model);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 18.0;
        primary_cta(ui, model, action.as_ref(), out);
        ui.label(
            RichText::new(launch_note(model))
                .font(theme::sans(13.0))
                .color(color::CALCITE_300),
        );
    });

    ui.add_space(8.0);
    secondary_row(ui, model, local, action.as_ref(), out);
}

fn prewarm_cta_label(model: &AppModel) -> &'static str {
    match model.cache.ready().map(|c| &c.readiness) {
        Some(CacheReadiness::NeedsSetup {
            reason: SetupReason::Incomplete { .. },
        }) => "Finish Shader Setup",
        Some(CacheReadiness::NeedsSetup {
            reason: SetupReason::EngineUpdated,
        }) => "Refresh Shaders",
        _ => "Prepare Shaders",
    }
}

fn primary_cta(
    ui: &mut egui::Ui,
    model: &AppModel,
    action: Option<&Action>,
    out: &mut Vec<Action>,
) {
    if model.game_running() {
        theme::button(
            ui,
            ButtonKind::Secondary,
            "Playing\u{2026}",
            vec2(224.0, size::H_PLAY),
            false,
        );
        return;
    }
    match action {
        Some(Action::StartPrewarm) => {
            let clicked = theme::button(
                ui,
                ButtonKind::Primary,
                prewarm_cta_label(model),
                vec2(224.0, size::H_PLAY),
                true,
            )
            .clicked();
            if clicked {
                out.push(Action::StartPrewarm);
            }
        }
        Some(_) => {
            if theme::play_button(ui, true).clicked() {
                out.push(Action::Play);
            }
        }
        None => {
            theme::play_button(ui, false);
        }
    }
}

fn secondary_row(
    ui: &mut egui::Ui,
    model: &AppModel,
    local: &mut UiLocal,
    action: Option<&Action>,
    out: &mut Vec<Action>,
) {
    let small = vec2(0.0, size::H_SM);
    if model.game_running() {
        let now = Instant::now();
        if local.stop_armed_until.is_some_and(|t| now >= t) {
            local.stop_armed_until = None;
        }
        let armed = local.stop_armed_until.is_some();
        let label = if armed {
            "Press again to stop"
        } else {
            "Stop Game"
        };
        if theme::button(ui, ButtonKind::Subtle, label, small, true).clicked() {
            if armed {
                local.stop_armed_until = None;
                out.push(Action::StopGame);
            } else {
                local.stop_armed_until = Some(now + Duration::from_secs(STOP_ARM_SECS));
            }
        }
        return;
    }
    if model.prewarm_running()
        && theme::button(ui, ButtonKind::Link, "View progress", Vec2::ZERO, true).clicked()
    {
        out.push(Action::Navigate(Screen::Shaders));
    }
    if matches!(action, Some(Action::StartPrewarm))
        && theme::button(ui, ButtonKind::Ghost, "Launch Anyway", small, true).clicked()
    {
        out.push(Action::PlayAnyway);
    }
    if model.dev() {
        dev_actions(ui, model, action, out);
    }
}

fn dev_actions(
    ui: &mut egui::Ui,
    model: &AppModel,
    action: Option<&Action>,
    out: &mut Vec<Action>,
) {
    let prewarm_ok = !model.prewarm_running()
        && !model.game_running()
        && model.title.as_ref().is_some_and(|t| t.can_continue());
    ui.horizontal(|ui| {
        let record = vec2(0.0, size::H_MD);
        if theme::button(
            ui,
            ButtonKind::Secondary,
            "Launch + Record .veprof",
            record,
            action.is_some(),
        )
        .clicked()
        {
            out.push(Action::PlayRecording);
        }
        if theme::button(
            ui,
            ButtonKind::Subtle,
            "Prewarm Pipelines",
            record,
            prewarm_ok,
        )
        .clicked()
        {
            out.push(Action::StartPrewarm);
        }
    });
}

fn gate_card(ui: &mut egui::Ui, model: &AppModel) {
    let cache = model.cache.ready();
    let ready = matches!(
        cache.map(|c| &c.readiness),
        Some(CacheReadiness::Ready)
    );
    let tone = if ready { Tone::Warm } else { Tone::Warning };
    let store = cache.and_then(|c| c.active_store.and_then(|i| c.stores.get(i)));
    let store_format = if store.is_some() {
        "VSVPB2\\0 \u{00B7} v3"
    } else {
        "no v3 store"
    };
    let fingerprint = store.and_then(|s| s.header.as_ref().ok()).map_or_else(
        || "\u{2014}".to_owned(),
        |h| h.fingerprint_hex.chars().take(16).collect(),
    );
    let uuid = model.gpu.ready().map_or_else(
        || "\u{2014}".to_owned(),
        |r| r.chosen.pipeline_cache_uuid_hex.clone(),
    );
    let driver_caches = cache.map_or_else(
        || "\u{2014}".to_owned(),
        |c| {
            let mut suffixes: Vec<&str> = c
                .driver_caches
                .iter()
                .flat_map(|f| f.suffixes.iter().map(String::as_str))
                .collect();
            suffixes.sort_unstable();
            suffixes.dedup();
            format!("{} \u{00B7} {}", c.driver_caches.len(), suffixes.join(" "))
        },
    );
    let readiness = cache.map_or_else(|| "\u{2014}".to_owned(), |c| format!("{:?}", c.readiness));
    let binary_changed = cache.is_some_and(|c| {
        model
            .state
            .prewarm_stamp
            .as_ref()
            .and_then(|s| s.engine.as_ref())
            .is_some_and(|st| st.binary_changed_from(&c.engine))
    });

    theme::card(ui, Some(tone), false, |ui| {
        theme::eyebrow(ui, "CACHE READINESS GATE");
        ui.add_space(6.0);
        theme::kv_row(ui, "Store format", store_format, true);
        theme::kv_row(ui, "StoreFingerprint", &fingerprint, true);
        theme::kv_row(ui, "Pipeline cache UUID", &uuid, true);
        theme::kv_row(ui, "Driver caches", &driver_caches, true);
        theme::kv_row(ui, "Readiness", &readiness, true);
        if binary_changed {
            theme::kv_row(
                ui,
                "Engine binary",
                "Binary changed since last setup (shader refresh required)",
                false,
            );
        }
    });
}

fn card_slot(ui: &mut egui::Ui, width: f32, add: impl FnOnce(&mut egui::Ui)) {
    ui.allocate_ui_with_layout(vec2(width, CARD_H), Layout::top_down(Align::Min), |ui| {
        theme::card(ui, None, false, |ui| {
            let pad = f32::from(size::CARD_PAD) * 2.0 + 2.0;
            ui.set_min_size(vec2(width - pad, CARD_H - pad));
            ui.set_max_width(width - pad);
            add(ui);
        });
    });
}

fn cards(ui: &mut egui::Ui, model: &AppModel, out: &mut Vec<Action>) {
    let avail = ui.available_width();
    let cols = (((avail + CARD_GAP) / (MIN_CARD_W + CARD_GAP)).floor() as usize).clamp(1, 3);
    let width = (avail - CARD_GAP * (cols - 1) as f32) / cols as f32;
    let order = [0_usize, 1, 2];
    let rows: Vec<&[usize]> = order.chunks(cols).collect();
    for (row_idx, row) in rows.iter().enumerate() {
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = CARD_GAP;
            for &index in *row {
                card_slot(ui, width, |ui| match index {
                    0 => performance_display_card(ui, model, out),
                    1 => overlay_card(ui, model, out),
                    _ => quick_tools_card(ui, out),
                });
            }
        });
        if row_idx + 1 < rows.len() {
            ui.add_space(CARD_GAP);
        }
    }
}

fn summary_kv(ui: &mut egui::Ui, key: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(key)
                .font(theme::sans(11.5))
                .color(color::CALCITE_500),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.add(
                Label::new(
                    RichText::new(value)
                        .font(theme::sans(12.0))
                        .color(color::CALCITE_50),
                )
                .truncate(),
            );
        });
    });
}

fn performance_display_card(ui: &mut egui::Ui, model: &AppModel, out: &mut Vec<Action>) {
    theme::eyebrow(ui, "PERFORMANCE & DISPLAY");
    ui.add_space(6.0);
    summary_kv(ui, "Frame Cap", &frame_cap_summary(model));
    summary_kv(ui, "Loading Cap", &loading_cap_summary(model));
    summary_kv(ui, "Upscaling", &upscaling_summary(model));
    summary_kv(ui, "Resolution", &resolution_summary(model));
    summary_kv(ui, "Display", &display_summary(model));
    if let Some(note) = upscaling_note(model) {
        ui.add(
            Label::new(
                RichText::new(note)
                    .font(theme::sans(11.0))
                    .color(color::MAGMA_300),
            )
            .truncate(),
        );
    }
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        if theme::button(ui, ButtonKind::Link, "Performance \u{2192}", Vec2::ZERO, true).clicked() {
            out.push(Action::Navigate(Screen::Settings));
            out.push(Action::OpenSettingsTab(SettingsTab::Performance));
        }
        if theme::button(ui, ButtonKind::Link, "Display \u{2192}", Vec2::ZERO, true).clicked() {
            out.push(Action::Navigate(Screen::Settings));
            out.push(Action::OpenSettingsTab(SettingsTab::Display));
        }
    });
}

fn overlay_card(ui: &mut egui::Ui, model: &AppModel, out: &mut Vec<Action>) {
    theme::eyebrow(ui, "OVERLAY & HUD");
    ui.add_space(8.0);
    let mut overlay = hud_mode(model);
    let options = [
        (HudMode::Off, "Off"),
        (HudMode::Compact, "Compact"),
        (HudMode::Detailed, "Detailed"),
    ];
    if theme::segmented(ui, &mut overlay, &options, quick_patch_enabled(model)) {
        out.push(Action::SetHud(overlay));
    }
    if let Some(Choice::Other(raw)) = model.settings.ready().map(|s| &s.hud) {
        ui.add_space(4.0);
        ui.label(
            RichText::new(custom_value_label(model, raw))
                .font(theme::sans(11.5))
                .color(color::CALCITE_500),
        );
    }
    ui.add_space(10.0);
    let desc = match overlay {
        HudMode::Off => "No in-game performance overlay shown.",
        HudMode::Compact => "Compact FPS and frame-time counter.",
        HudMode::Detailed => "Detailed frame-time graph and GPU stats.",
    };
    ui.label(
        RichText::new(desc)
            .font(theme::sans(12.5))
            .color(color::CALCITE_300),
    );
    ui.add_space(10.0);
    if theme::button(ui, ButtonKind::Link, "Overlay \u{2192}", Vec2::ZERO, true).clicked() {
        out.push(Action::Navigate(Screen::Settings));
        out.push(Action::OpenSettingsTab(SettingsTab::Overlay));
    }
}

fn quick_row(
    ui: &mut egui::Ui,
    title: &str,
    paint_icon: impl FnOnce(&egui::Painter, egui::Pos2),
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 38.0), Sense::click());
    let response = response.on_hover_cursor(CursorIcon::PointingHand);
    let hovered = response.hovered();
    let painter = ui.painter();
    let radius = CornerRadius::same(size::R_CONTROL);
    painter.rect_filled(
        rect,
        radius,
        if hovered {
            color::OBSIDIAN_750
        } else {
            color::OBSIDIAN_850
        },
    );
    painter.rect_stroke(
        rect,
        radius,
        Stroke::new(
            1.0_f32,
            if hovered {
                color::CALCITE_700
            } else {
                color::OBSIDIAN_700
            },
        ),
        StrokeKind::Inside,
    );
    paint_icon(painter, pos2(rect.left() + 20.0, rect.center().y));
    let title_g = painter.layout_no_wrap(title.to_owned(), theme::sans(13.0), color::CALCITE_50);
    painter.galley(
        pos2(rect.left() + 38.0, rect.center().y - title_g.size().y * 0.5),
        title_g,
        color::CALCITE_50,
    );
    art::chevron_right(
        painter,
        pos2(rect.right() - 16.0, rect.center().y),
        10.0,
        color::CALCITE_300,
    );
    response
}

fn quick_tools_card(ui: &mut egui::Ui, out: &mut Vec<Action>) {
    theme::eyebrow(ui, "QUICK TOOLS");
    ui.add_space(8.0);
    let settings = quick_row(ui, "Settings", |p, c| {
        art::gear(p, c, 16.0, color::CALCITE_300);
    });
    if settings.clicked() {
        out.push(Action::Navigate(Screen::Settings));
    }
    ui.add_space(6.0);
    let report = quick_row(ui, "Report Issue", |p, c| {
        art::shield_check(
            p,
            Rect::from_center_size(c, Vec2::splat(16.0)),
            color::CALCITE_300,
        );
    });
    if report.clicked() {
        out.push(Action::Navigate(Screen::Report));
    }
    ui.add_space(6.0);
    let shaders = quick_row(ui, "Shaders", |p, c| {
        art::prism_mono(p, c, 16.0, color::CALCITE_300);
    });
    if shaders.clicked() {
        out.push(Action::Navigate(Screen::Shaders));
    }
}

fn resolved_cli_card(ui: &mut egui::Ui, model: &AppModel, out: &mut Vec<Action>) {
    theme::card(ui, None, false, |ui| {
        ui.horizontal(|ui| {
            theme::dev_pill(ui, Tone::Info, "Resolved CLI");
            let cli = model.resolved_cli.clone().unwrap_or_default();
            ui.label(
                RichText::new(if cli.is_empty() { "\u{2014}" } else { &cli })
                    .font(theme::mono(11.5))
                    .color(color::CALCITE_50),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let enabled = !cli.is_empty();
                if theme::button(
                    ui,
                    ButtonKind::Secondary,
                    "Copy CLI",
                    vec2(0.0, size::H_SM),
                    enabled,
                )
                .clicked()
                {
                    out.push(Action::Copy {
                        label: "CLI command".to_owned(),
                        text: cli.clone(),
                    });
                }
                let provenance = if model.inherited_vesuvite_env.is_empty() {
                    "CLI > ENV > INI > DEFAULT"
                } else {
                    "ENV OVERRIDES ACTIVE"
                };
                theme::dev_pill(ui, Tone::Neutral, provenance);
            });
        });
    });
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;

    use super::*;
    use crate::model::{ConsoleProfile, GpuInfo, PlayerSettings, PrewarmProgress, Probe};
    use crate::ui::fixtures::{Harness, model_fixture, model_with_readiness};
    use crate::ui::render_for_test;

    fn cold() -> AppModel {
        model_with_readiness(CacheReadiness::NeedsSetup {
            reason: SetupReason::NeverPrepared,
        })
    }

    fn shown(model: &AppModel) -> String {
        let mut local = UiLocal::default();
        render_for_test(model, &mut local, vec2(1440.0, 1800.0))
            .0
            .join("\n")
    }

    fn set_settings(model: &mut AppModel, edit: impl FnOnce(&mut PlayerSettings)) {
        if let Probe::Ready(settings) = &mut model.settings {
            edit(settings);
        }
    }

    fn running_game() -> GameState {
        GameState::Running {
            pid: 7,
            started: Instant::now(),
            veprof: None,
        }
    }

    fn running_prewarm() -> PrewarmJob {
        PrewarmJob::Running {
            progress: PrewarmProgress::default(),
            started: Instant::now(),
            background: false,
        }
    }

    #[test]
    fn play_action_matrix() {
        assert_eq!(play_action(&model_fixture()), Some(Action::Play));
        assert_eq!(play_action(&cold()), Some(Action::StartPrewarm));
        let driver = model_with_readiness(CacheReadiness::DriverChanged {
            was: None,
            now: "x".to_owned(),
        });
        assert_eq!(play_action(&driver), Some(Action::StartPrewarm));
        let no_catalog = model_with_readiness(CacheReadiness::NoCatalog);
        assert_eq!(play_action(&no_catalog), Some(Action::Play));

        let mut pending = model_fixture();
        pending.cache = Probe::Pending;
        assert_eq!(play_action(&pending), Some(Action::Play));
        pending.cache = Probe::Failed("io".to_owned());
        assert_eq!(play_action(&pending), Some(Action::Play));

        let mut no_vesuvite = model_fixture();
        no_vesuvite.paths.vesuvite_exe = None;
        assert_eq!(play_action(&no_vesuvite), None);

        let mut missing = model_fixture();
        missing.preflight = vec![PreflightIssue::ShaderReplaceMissing { looked: Vec::new() }];
        assert_eq!(play_action(&missing), None);

        let mut playing = model_fixture();
        playing.game = running_game();
        assert_eq!(play_action(&playing), None);

        let mut prewarm = model_fixture();
        prewarm.prewarm = running_prewarm();
        assert_eq!(play_action(&prewarm), None);

        let mut no_title = model_fixture();
        no_title.title = None;
        assert_eq!(play_action(&no_title), None);

        let mut no_exe = model_fixture();
        if let Some(t) = &mut no_exe.title {
            t.exe = None;
        }
        assert_eq!(play_action(&no_exe), None);
    }

    #[test]
    fn launch_note_variants() {
        assert_eq!(
            launch_note(&model_fixture()),
            "Instant start \u{00B7} Series X profile"
        );
        assert_eq!(
            launch_note(&cold()),
            "One-time shader setup needed \u{00B7} Series X profile"
        );
        assert_eq!(
            launch_note(&model_with_readiness(CacheReadiness::NoCatalog)),
            "Shaders will be prepared automatically after your first launch."
        );

        let mut series_s = model_fixture();
        set_settings(&mut series_s, |s| {
            s.console = Choice::Known(ConsoleProfile::SeriesS)
        });
        assert_eq!(
            launch_note(&series_s),
            "Instant start \u{00B7} Series S profile"
        );

        let mut playing = model_fixture();
        let started = Instant::now()
            .checked_sub(Duration::from_secs(75))
            .unwrap_or_else(Instant::now);
        playing.game = GameState::Running {
            pid: 1,
            started,
            veprof: None,
        };
        assert!(launch_note(&playing).starts_with("Playing \u{00B7} started 01:1"));
        assert!(launch_note(&playing).ends_with(" ago"));

        let mut prewarm = model_fixture();
        prewarm.prewarm = running_prewarm();
        assert_eq!(
            launch_note(&prewarm),
            "Shader setup is running \u{2014} Play unlocks when it finishes"
        );

        let mut no_gpu = model_fixture();
        no_gpu.gpu = Probe::Pending;
        assert_eq!(
            launch_note(&no_gpu),
            "Instant start \u{00B7} Series X profile"
        );
    }

    fn incomplete(progress: Option<(u64, u64)>) -> AppModel {
        model_with_readiness(CacheReadiness::NeedsSetup {
            reason: SetupReason::Incomplete { progress },
        })
    }

    #[test]
    fn hero_pill_setup_incomplete() {
        let (tone, text) = hero_pill(&incomplete(Some((42, 100))));
        assert_eq!(tone, Tone::Warning);
        assert_eq!(text, "Shader Setup Incomplete \u{00B7} 42%");
        let (tone, text) = hero_pill(&incomplete(None));
        assert_eq!(tone, Tone::Warning);
        assert_eq!(text, "Shader Setup Incomplete");
    }

    #[test]
    fn no_catalog_is_neutral_and_still_playable() {
        let model = model_with_readiness(CacheReadiness::NoCatalog);
        let (tone, text) = hero_pill(&model);
        assert_eq!(tone, Tone::Neutral);
        assert_eq!(text, "No Shader Catalog");
        assert_ne!(text, "Shaders Ready");
        assert_eq!(play_action(&model), Some(Action::Play));
    }

    #[test]
    fn launch_note_setup_incomplete() {
        assert_eq!(
            launch_note(&incomplete(Some((500, 1000)))),
            "Shader setup paused at 50% \u{00B7} finish before playing"
        );
        assert_eq!(
            launch_note(&incomplete(Some((2000, 1000)))),
            "Shader setup paused at 100% \u{00B7} finish before playing"
        );
        let expected = "Shader setup incomplete \u{00B7} finish before playing";
        assert_eq!(launch_note(&incomplete(None)), expected);
        assert_eq!(launch_note(&incomplete(Some((0, 0)))), expected);
    }

    #[test]
    fn incomplete_setup_cta_finishes_setup() {
        let model = incomplete(Some((500, 1000)));
        assert_eq!(play_action(&model), Some(Action::StartPrewarm));
        let text = shown(&model);
        assert!(text.contains("Finish Shader Setup"), "{text}");
        assert!(!text.contains("Prepare Shaders"), "{text}");
        let mut local = UiLocal::default();
        let out = Harness::new().click_text(&model, &mut local, "Finish Shader Setup");
        assert_eq!(out, vec![Action::StartPrewarm]);
        assert!(shown(&cold()).contains("Prepare Shaders"));
    }

    #[test]
    fn engine_updated_launch_note_and_cta() {
        let model = model_with_readiness(CacheReadiness::NeedsSetup {
            reason: SetupReason::EngineUpdated,
        });
        assert_eq!(
            launch_note(&model),
            "Update installed \u{00B7} quick shader refresh needed"
        );
        let text = shown(&model);
        assert!(text.contains("Refresh Shaders"), "{text}");
        assert!(!text.contains("Prepare Shaders"), "{text}");
        assert!(
            text.contains("Update Installed \u{2014} Shader Refresh Needed"),
            "{text}"
        );
        assert_eq!(play_action(&model), Some(Action::StartPrewarm));
    }

    #[test]
    fn upscaling_summary_variants() {
        let mut model = model_fixture();
        assert_eq!(upscaling_summary(&model), "Game default");
        set_settings(&mut model, |s| {
            s.upscaler = Choice::Known(Upscaler::Dlss);
            s.upscaler_mode = Choice::Known(UpscalerMode::Quality);
        });
        assert_eq!(upscaling_summary(&model), "DLSS Quality");
        set_settings(&mut model, |s| s.upscaler = Choice::Known(Upscaler::Fsr));
        set_settings(&mut model, |s| {
            s.upscaler_mode = Choice::Known(UpscalerMode::Balanced)
        });
        assert_eq!(upscaling_summary(&model), "FSR Balanced");
        set_settings(&mut model, |s| {
            s.upscaler_mode = Choice::Known(UpscalerMode::Native)
        });
        assert_eq!(upscaling_summary(&model), "Native");
        set_settings(&mut model, |s| s.upscaler = Choice::Known(Upscaler::Off));
        set_settings(&mut model, |s| s.upscaler_mode = Choice::Default);
        assert_eq!(upscaling_summary(&model), "Native");
        set_settings(&mut model, |s| s.upscaler = Choice::Known(Upscaler::Dlss));
        assert_eq!(upscaling_summary(&model), "DLSS");
        model.settings = Probe::Pending;
        assert_eq!(upscaling_summary(&model), "Game default");
    }

    #[test]
    fn home_renders_ready_state() {
        let text = shown(&model_fixture());
        for needle in [
            "Shaders Ready",
            "Local Scarlett Title",
            "/mnt/nvme/scarlett-title",
            "Change folder",
            "Play",
            "Instant start \u{00B7} Series X profile",
            "Xbox Series X",
            "Xbox Series S",
            "PERFORMANCE & DISPLAY",
            "Frame Cap",
            "Loading Cap",
            "Upscaling",
            "Resolution",
            "Display",
            "Performance \u{2192}",
            "Display \u{2192}",
            "OVERLAY & HUD",
            "Overlay \u{2192}",
            "QUICK TOOLS",
            "Settings",
            "Report Issue",
            "Shaders",
        ] {
            assert!(text.contains(needle), "missing {needle:?} in\n{text}");
        }
        assert!(!text.contains("Active GPU"));
        assert!(!text.contains("Launch + Record"));
        assert!(!text.contains("Launch Anyway"));
    }

    #[test]
    fn home_cold_offers_prepare_and_launch_anyway() {
        let text = shown(&cold());
        assert!(text.contains("First-Time Shader Setup Needed"));
        assert!(text.contains("Prepare Shaders"));
        assert!(text.contains("Launch Anyway"));

        let mut local = UiLocal::default();
        let out = Harness::new().click_text(&cold(), &mut local, "Prepare Shaders");
        assert_eq!(out, vec![Action::StartPrewarm]);
        let out = Harness::new().click_text(&cold(), &mut local, "Launch Anyway");
        assert_eq!(out, vec![Action::PlayAnyway]);
    }

    #[test]
    fn home_driver_changed_and_compiling_pills() {
        let driver = model_with_readiness(CacheReadiness::DriverChanged {
            was: None,
            now: "x".to_owned(),
        });
        assert!(shown(&driver).contains("Driver Updated \u{2014} Setup Needed"));
        let mut compiling = model_fixture();
        compiling.prewarm = running_prewarm();
        let text = shown(&compiling);
        assert!(text.contains("Shaders Compiling"));
        assert!(text.contains("View progress"));
    }

    #[test]
    fn home_clicks_emit_actions() {
        let model = model_fixture();
        let mut local = UiLocal::default();
        let cases: [(&str, Action); 9] = [
            ("Play", Action::Play),
            ("Shaders Ready", Action::Navigate(Screen::Shaders)),
            ("Xbox Series S", Action::SetConsole(ConsoleProfile::SeriesS)),
            (
                "Performance \u{2192}",
                Action::OpenSettingsTab(SettingsTab::Performance),
            ),
            (
                "Display \u{2192}",
                Action::OpenSettingsTab(SettingsTab::Display),
            ),
            (
                "Overlay \u{2192}",
                Action::OpenSettingsTab(SettingsTab::Overlay),
            ),
            ("Settings", Action::Navigate(Screen::Settings)),
            ("Report Issue", Action::Navigate(Screen::Report)),
            ("Change folder", Action::Navigate(Screen::Setup)),
        ];
        for (needle, expected) in cases {
            let out = Harness::new().click_text(&model, &mut local, needle);
            assert!(out.contains(&expected), "{needle}: {out:?}");
        }
    }

    #[test]
    fn home_running_state_has_two_press_stop() {
        let mut model = model_fixture();
        model.game = running_game();
        let text = shown(&model);
        assert!(text.contains("Playing\u{2026}"));
        assert!(text.contains("Running"));
        assert!(text.contains("Stop Game"));

        let mut local = UiLocal::default();
        let mut harness = Harness::new();
        let first = harness.click_text(&model, &mut local, "Stop Game");
        assert!(!first.contains(&Action::StopGame), "{first:?}");
        assert!(local.stop_armed_until.is_some());
        let second = harness.click_text(&model, &mut local, "Press again to stop");
        assert!(second.contains(&Action::StopGame), "{second:?}");
        assert!(local.stop_armed_until.is_none());
    }

    #[test]
    fn change_folder_while_running_asks_first() {
        let mut model = model_fixture();
        model.game = running_game();
        let mut local = UiLocal::default();
        let out = Harness::new().click_text(&model, &mut local, "Change folder");
        assert!(out.is_empty(), "{out:?}");
        assert_eq!(local.confirm, Some(ConfirmKind::ChangeFolderWhileRunning));
    }

    #[test]
    fn home_overlay_supports_all_three_modes() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();

        set_settings(&mut model, |s| s.hud = Choice::Known(HudMode::Off));
        let out = Harness::new().click_text(&model, &mut local, "Compact");
        assert_eq!(out, vec![Action::SetHud(HudMode::Compact)]);
        let out = Harness::new().click_text(&model, &mut local, "Detailed");
        assert_eq!(out, vec![Action::SetHud(HudMode::Detailed)]);

        set_settings(&mut model, |s| s.hud = Choice::Known(HudMode::Detailed));
        let text = shown(&model);
        assert!(!text.contains("(Detailed in Settings)"), "{text}");
        let out = Harness::new().click_text(&model, &mut local, "Compact");
        assert_eq!(out, vec![Action::SetHud(HudMode::Compact)]);
        let out = Harness::new().click_text(&model, &mut local, "Off");
        assert_eq!(out, vec![Action::SetHud(HudMode::Off)]);
        let out = Harness::new().click_text(&model, &mut local, "Detailed");
        assert!(out.is_empty(), "clicking active Detailed should be a no-op: {out:?}");

        set_settings(&mut model, |s| s.hud = Choice::Known(HudMode::Compact));
        let out = Harness::new().click_text(&model, &mut local, "Detailed");
        assert_eq!(out, vec![Action::SetHud(HudMode::Detailed)]);
        let out = Harness::new().click_text(&model, &mut local, "Off");
        assert_eq!(out, vec![Action::SetHud(HudMode::Off)]);
    }

    #[test]
    fn home_fits_without_scrolling_at_min_and_default_sizes() {
        let model = model_fixture();
        for (w, h) in [(1100.0_f32, 720.0_f32), (1440.0_f32, 900.0_f32)] {
            let ctx = egui::Context::default();
            theme::install(&ctx);
            let mut local = UiLocal::default();
            let mut actions = Vec::new();
            let avail_w = w - size::RAIL_W - size::PAGE_PAD * 2.0;
            let avail_h = h - size::TOPBAR_H - size::PAGE_PAD * 2.0;
            let mut used_h = 0.0_f32;
            for _ in 0..2 {
                let input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(w, h))),
                    ..egui::RawInput::default()
                };
                let _ = ctx.run(input, |ctx| {
                    egui::CentralPanel::default()
                        .frame(egui::Frame::NONE)
                        .show(ctx, |ui| {
                            let rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(avail_w, avail_h));
                            let mut child = ui.new_child(
                                UiBuilder::new()
                                    .max_rect(rect)
                                    .layout(Layout::top_down(Align::Min)),
                            );
                            show(&mut child, &model, &mut local, &mut actions);
                            used_h = child.min_rect().height();
                        });
                });
            }
            assert!(
                used_h <= avail_h,
                "{w}x{h}: Player Home height {used_h:.1} exceeds zero-scroll budget {avail_h:.1}"
            );
        }
    }

    #[test]
    fn home_disables_quick_patches_and_folder_change_when_busy_or_uncertain() {
        let mut local = UiLocal::default();

        let mut saving = model_fixture();
        saving.pending_settings_saves = 1;
        assert!(Harness::new().click_text(&saving, &mut local, "Xbox Series S").is_empty());
        assert!(Harness::new().click_text(&saving, &mut local, "Compact").is_empty());
        assert!(Harness::new().click_text(&saving, &mut local, "Change folder").is_empty());

        let mut reloading = model_fixture();
        reloading.pending_settings_reload = Some(crate::model::PendingReloadRebase {
            generation: 1,
            submitted_rev: 1,
            kind: crate::model::SubmittedSettingsKind::Save,
        });
        assert!(Harness::new().click_text(&reloading, &mut local, "Xbox Series S").is_empty());
        assert!(Harness::new().click_text(&reloading, &mut local, "Compact").is_empty());
        assert!(Harness::new().click_text(&reloading, &mut local, "Change folder").is_empty());

        let mut uncertain = model_fixture();
        uncertain.settings_disk_uncertain = true;
        assert!(Harness::new().click_text(&uncertain, &mut local, "Xbox Series S").is_empty());
        assert!(Harness::new().click_text(&uncertain, &mut local, "Compact").is_empty());
        let folder_out = Harness::new().click_text(&uncertain, &mut local, "Change folder");
        assert!(folder_out.contains(&Action::Navigate(Screen::Setup)), "{folder_out:?}");
    }

    #[test]
    fn home_custom_choice_values_are_player_safe() {
        let mut model = model_fixture();
        set_settings(&mut model, |s| {
            s.frame_rate = Choice::Other("VSV_SECRET".to_owned());
            s.resolution = Choice::Other("VSV_RES".to_owned());
        });
        let player = shown(&model);
        assert!(player.contains("Custom value"), "{player}");
        assert!(!player.contains("VSV_SECRET"), "{player}");
        assert!(!player.contains("VSV_RES"), "{player}");

        model.state.developer_mode = true;
        let dev = shown(&model);
        assert!(dev.contains("Custom (VSV_SECRET)"), "{dev}");
        assert!(dev.contains("Custom (VSV_RES)"), "{dev}");
    }

    #[test]
    fn error_banner_hides_internals_for_players() {
        let mut model = model_fixture();
        model.game = GameState::FailedToStart("exec failed: VSV_VK_DEBUG".to_owned());
        let player = shown(&model);
        assert!(player.contains("The game could not start."));
        assert!(!player.contains("VSV_VK_DEBUG"));
        model.state.developer_mode = true;
        assert!(shown(&model).contains("VSV_VK_DEBUG"));
    }

    #[test]
    fn dev_mode_adds_gate_and_recording_action() {
        let mut model = model_fixture();
        assert!(!shown(&model).contains("Cache Readiness Gate"));
        model.state.developer_mode = true;
        model
            .inherited_vesuvite_env
            .push(("VSV_VK_DEBUG".to_owned(), OsString::from("1")));
        let text = shown(&model);
        for needle in [
            "CACHE READINESS GATE",
            "StoreFingerprint",
            "0123456789abcdef",
            "Prewarm Pipelines",
            "Copy CLI",
            "ENV OVERRIDES ACTIVE",
        ] {
            assert!(text.contains(needle), "missing {needle:?} in\n{text}");
        }
        let mut local = UiLocal::default();
        let out = Harness::new().click_text(&model, &mut local, "Launch + Record .veprof");
        assert!(out.contains(&Action::PlayRecording), "{out:?}");
        let out = Harness::new().click_text(&model, &mut local, "Copy CLI");
        assert!(matches!(out.first(), Some(Action::Copy { .. })), "{out:?}");
    }

    #[test]
    fn player_home_has_no_banned_terms_in_any_state() {
        let mut states = vec![model_fixture(), cold()];
        let mut running = model_fixture();
        running.game = running_game();
        states.push(running);
        let mut amd = model_fixture();
        if let Probe::Ready(report) = &mut amd.gpu {
            let mut info: GpuInfo = report.chosen.clone();
            info.name = "AMD Radeon RX 7900 XTX".to_owned();
            info.vendor_id = 0x1002;
            info.driver = DriverKind::MesaRadv;
            info.subgroup_size = 64;
            report.chosen = info.clone();
            report.all = vec![info];
        }
        states.push(amd);
        for model in states {
            let text = shown(&model);
            for term in crate::model::PLAYER_BANLIST {
                assert!(!text.contains(term), "banned {term:?} in\n{text}");
            }
        }
    }

    #[test]
    fn expired_stop_arm_clears_and_never_requests_repaint_from_home() {
        let mut model = model_fixture();
        model.game = running_game();
        let mut local = UiLocal {
            stop_armed_until: Some(Instant::now() - Duration::from_secs(1)),
            ..UiLocal::default()
        };

        let ctx = egui::Context::default();
        theme::install(&ctx);
        let mut actions = Vec::new();
        for _ in 0..3 {
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    show(ui, &model, &mut local, &mut actions);
                });
            });
        }
        assert_eq!(local.stop_armed_until, None);
        for _ in 0..4 {
            let out = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    show(ui, &model, &mut local, &mut actions);
                });
            });
            let root = out
                .viewport_output
                .get(&egui::ViewportId::ROOT)
                .expect("root viewport output");
            assert_eq!(root.repaint_delay, Duration::MAX);
        }
    }

    #[test]
    fn engine_updated_shows_refresh_cta_and_dev_binary_changed_row() {
        let mut model = model_with_readiness(CacheReadiness::NeedsSetup {
            reason: SetupReason::EngineUpdated,
        });
        let stamped = crate::model::EngineFingerprint::test_fixture(
            "build-a",
            crate::model::ShaderReplaceFlavor::Standard,
        );
        let live = crate::model::EngineFingerprint::test_fixture(
            "build-b",
            crate::model::ShaderReplaceFlavor::Standard,
        );
        if let Probe::Ready(cache) = &mut model.cache {
            cache.engine = live;
        }
        model.state.prewarm_stamp = Some(crate::model::PrewarmStamp {
            pipeline_cache_uuid_hex: String::new(),
            driver_info: String::new(),
            env_fingerprint: String::new(),
            catalog_len: 100,
            catalog_modified_unix: 0,
            finished_unix: 0,
            pipelines_dir: "/x".into(),
            v3_store_dir: None,
            v3_store_identity: None,
            engine: Some(stamped),
            shader_gen: None,
            scope: None,
        });

        assert_eq!(play_action(&model), Some(Action::StartPrewarm));

        let player = shown(&model);
        assert!(player.contains("Refresh Shaders"), "{player}");
        assert!(
            player.contains("Update Installed \u{2014} Shader Refresh Needed"),
            "{player}"
        );
        for term in crate::model::PLAYER_BANLIST {
            assert!(!player.contains(term), "banned {term:?} in\n{player}");
        }

        model.state.developer_mode = true;
        let dev = shown(&model);
        assert!(dev.contains("Engine binary"), "{dev}");
        assert!(
            dev.contains("Binary changed since last setup (shader refresh required)"),
            "{dev}"
        );
    }
}
