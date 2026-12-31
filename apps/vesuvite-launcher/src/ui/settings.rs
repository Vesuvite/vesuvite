use std::ops::RangeInclusive;

use egui::{
    Align, Color32, CornerRadius, Frame, Id, Layout, Margin, Pos2, Rect, RichText, ScrollArea,
    Sense, Slider, Stroke, StrokeKind, TextEdit, Ui, Vec2,
};

use crate::cli;
use crate::model::{
    Action, AppModel, Choice, ConfirmKind, ConsoleProfile, DisplayMode, DriverCacheKind, FrameCap,
    HudMode, LaunchPrefs, LoadingFpsCap, PIPELINE_SCOPE_ENV_OVERRIDE_NOTE, PIPELINE_SCOPE_NOTE,
    PipelineScope, Probe, Provenance, Screen, SettingsDraft, SettingsTab, TimingBadge, Tone, UiLocal, Upscaler, UpscalerMode,
};
use crate::settings_io::{
    CONTROLS_MODES, DS_TRIGGERS_MODES, EXPOSURES, FRAME_CAPS, FRAME_GENERATIONS,
    FRAME_GENERATORS, GAMMAS, HUD_PLACEMENTS, HUD_SCALES, LANGUAGES, LOADING_FPS_CAPS,
    MOTION_BLUR_LIMITS, MOTION_BLUR_SCALES, PANEL_CORNERS, PANEL_OPACITIES, PANEL_SCALES,
    PROMPT_STYLES, REFLEX_MODES, RESOLUTIONS, SCALING_MODES, SWITCH_CHOICES, SYNC_INTERVALS,
    TAA_MODES, TEXTURE_DETAILS, UPSCALER_MODES, UPSCALER_SHARPENINGS, UPSCALERS,
};
use crate::theme::{self, ButtonKind, color, size};

const SIDEBAR_W: f32 = 220.0;
const FOOTER_H: f32 = 58.0;
const CARD_PRESETS: [u32; 5] = [4096, 6144, 8192, 10240, 12288];
const PREPARE_JOB_PRESETS: [u32; 6] = [2, 4, 6, 8, 12, 16];
const SERIES_S_FLOOR: u32 = 3977;
pub(crate) const PIPELINE_SCOPE_ENV_KEY: &str = "VSV_PRELOAD_PIPELINES";

pub(crate) fn pipeline_scope_options() -> [(PipelineScope, &'static str); 3] {
    PipelineScope::ALL.map(|scope| (scope, scope.label()))
}
const RUNNING_NOTICE: &str = "Game is currently running \u{2014} settings saved here apply on next launch; use F10 in-game for live changes.";
const ENGINE_BINARY_CHANGED: &str = "Binary changed since last setup (shader refresh required)";

const TABS: [(SettingsTab, &str); 5] = [
    (SettingsTab::Performance, "Performance & Pacing"),
    (SettingsTab::Display, "Display"),
    (SettingsTab::Controls, "Controls"),
    (SettingsTab::Overlay, "Overlay & HUD"),
    (SettingsTab::Advanced, "Diagnostics / Advanced"),
];

pub fn show(ui: &mut Ui, model: &AppModel, local: &mut UiLocal, out: &mut Vec<Action>) {
    ensure_draft(model, local);
    let mut draft = local.settings_draft.take();
    let mut discard = false;
    let avail = ui.available_size();
    ui.add_space(8.0);
    ui.horizontal_top(|ui| {
        ui.add_space(size::PAGE_PAD);
        ui.allocate_ui_with_layout(
            Vec2::new(SIDEBAR_W, (avail.y - 16.0).max(200.0)),
            Layout::top_down(Align::Min),
            |ui| sidebar(ui, model, local),
        );
        ui.add_space(size::PAGE_PAD);
        let width = (ui.available_width() - size::PAGE_PAD).max(320.0);
        ui.allocate_ui_with_layout(
            Vec2::new(width, (avail.y - 16.0).max(200.0)),
            Layout::top_down(Align::Min),
            |ui| pane(ui, model, local, draft.as_mut(), out, &mut discard),
        );
    });
    if !discard {
        local.settings_draft = draft;
    }
}

pub fn ensure_draft(model: &AppModel, local: &mut UiLocal) {
    if local.settings_draft.is_some() {
        return;
    }
    if let Probe::Ready(settings) = &model.settings {
        local.settings_draft = Some(SettingsDraft {
            loaded: settings.clone(),
            draft: settings.clone(),
            launch_loaded: model.state.launch.clone(),
            launch_draft: model.state.launch.clone(),
            draft_rev: 0,
        });
    }
}

pub fn effective_budget(prefs: Option<u32>, ini: Option<u32>) -> (Option<u32>, Provenance) {
    match (prefs, ini) {
        (Some(v), _) => (Some(v), Provenance::Cli),
        (None, Some(v)) => (Some(v), Provenance::Ini),
        (None, None) => (None, Provenance::Default),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetPreview {
    pub budget: u32,
    pub margin: u32,
    pub target: u32,
    pub shadow_cap: u32,
    pub floor: u32,
    pub alias_auto: bool,
}

pub fn budget_preview(card_budget_mb: u32) -> BudgetPreview {
    let b = card_budget_mb;
    let margin = ((f64::from(b) / 8.0).round() as u32).max(256);
    BudgetPreview {
        budget: b,
        margin,
        target: b.saturating_sub(margin),
        shadow_cap: (f64::from(b) * 0.8).round() as u32,
        floor: SERIES_S_FLOOR,
        alias_auto: b <= 10240,
    }
}

pub(crate) fn launch_prefs_action(model: &AppModel, launch: LaunchPrefs) -> Action {
    let loaded = model.settings.ready().cloned().unwrap_or_default();
    Action::SaveSettings(SettingsDraft {
        loaded: loaded.clone(),
        draft: loaded,
        launch_loaded: model.state.launch.clone(),
        launch_draft: launch,
        draft_rev: 0,
    })
}

fn writer_busy(model: &AppModel) -> bool {
    model.pending_settings_saves > 0
        || model.pending_settings_reload.is_some()
        || model.settings_disk_uncertain
}

fn folder_change_busy(model: &AppModel) -> bool {
    model.pending_settings_saves > 0 || model.pending_settings_reload.is_some()
}

fn bump_rev(draft: &mut SettingsDraft) {
    draft.draft_rev = draft.draft_rev.wrapping_add(1);
}

fn other_label(dev: bool, raw: &str) -> String {
    if dev {
        format!("Custom ({raw})")
    } else {
        "Custom value".to_owned()
    }
}

fn category_reset_label(tab: SettingsTab) -> &'static str {
    match tab {
        SettingsTab::Performance => "Reset Performance to Defaults",
        SettingsTab::Display => "Reset Display to Defaults",
        SettingsTab::Controls => "Reset Controls to Defaults",
        SettingsTab::Overlay => "Reset Overlay to Defaults",
        SettingsTab::Advanced => "Reset Advanced to Defaults",
    }
}

fn sidebar(ui: &mut Ui, model: &AppModel, local: &mut UiLocal) {
    let busy = writer_busy(model);
    Frame::new()
        .fill(color::OBSIDIAN_850)
        .stroke(Stroke::new(1.0_f32, color::OBSIDIAN_700))
        .corner_radius(CornerRadius::same(size::R_CARD))
        .inner_margin(Margin::same(14))
        .show(ui, |ui| {
            ui.set_width(SIDEBAR_W - 30.0);
            ui.label(
                RichText::new("SETTINGS")
                    .font(theme::sans(11.0))
                    .color(color::CALCITE_500)
                    .strong(),
            );
            ui.add_space(6.0);
            ui.spacing_mut().item_spacing.y = 6.0;
            for (tab, label) in TABS {
                let badge = match tab {
                    SettingsTab::Advanced if model.dev() => Some(("DEV", Tone::Info)),
                    _ => None,
                };
                if sidebar_tab(ui, local.settings_tab == tab, label, badge).clicked() {
                    local.settings_tab = tab;
                }
            }
            ui.add_space(16.0);
            divider(ui);
            if theme::button(
                ui,
                ButtonKind::DangerSubtle,
                "Reset All to Defaults",
                Vec2::new(ui.available_width(), size::H_SM),
                !busy,
            )
            .clicked()
            {
                local.confirm = Some(ConfirmKind::ResetAllSettings);
            }
        });
}

fn sidebar_tab(
    ui: &mut Ui,
    selected: bool,
    label: &str,
    badge: Option<(&str, Tone)>,
) -> egui::Response {
    let (rect, resp) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 40.0), Sense::click());
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    if ui.is_rect_visible(rect) {
        let radius = CornerRadius::same(size::R_CONTROL);
        let hovered = resp.hovered();
        let painter = ui.painter();
        let ink = if selected {
            color::VES_300
        } else if hovered {
            color::CALCITE_50
        } else {
            color::CALCITE_300
        };
        if selected {
            painter.rect_filled(rect, radius, color::VES_TINT_12);
            painter.rect_stroke(
                rect,
                radius,
                Stroke::new(1.0_f32, color::VES_BORDER_35),
                StrokeKind::Inside,
            );
            painter.rect_filled(
                Rect::from_min_size(
                    Pos2::new(rect.left(), rect.center().y - 11.0),
                    Vec2::new(3.0, 22.0),
                ),
                CornerRadius::same(1),
                color::VES_400,
            );
        } else if hovered {
            painter.rect_filled(rect, radius, color::OBSIDIAN_750);
        }
        let galley = painter.layout_no_wrap(label.to_owned(), theme::sans(13.0), ink);
        painter.galley(
            Pos2::new(rect.left() + 14.0, rect.center().y - galley.size().y * 0.5),
            galley,
            ink,
        );
        if let Some((text, tone)) = badge {
            let (fg, bg, border) = theme::tone_colors(tone);
            let g = painter.layout_no_wrap(text.to_owned(), theme::sans(9.5), fg);
            let badge_rect = Rect::from_center_size(
                Pos2::new(
                    rect.right() - 10.0 - (g.size().x + 12.0) * 0.5,
                    rect.center().y,
                ),
                Vec2::new(g.size().x + 12.0, 17.0),
            );
            painter.rect_filled(badge_rect, CornerRadius::same(4), bg);
            painter.rect_stroke(
                badge_rect,
                CornerRadius::same(4),
                Stroke::new(1.0_f32, border),
                StrokeKind::Inside,
            );
            painter.galley(badge_rect.center() - g.size() * 0.5, g, fg);
        }
    }
    resp
}

fn pane(
    ui: &mut Ui,
    model: &AppModel,
    local: &mut UiLocal,
    mut draft: Option<&mut SettingsDraft>,
    out: &mut Vec<Action>,
    discard: &mut bool,
) {
    let dirty = draft.as_ref().is_some_and(|d| d.dirty());
    let footer_h = if dirty { FOOTER_H } else { 0.0 };
    let body_h = (ui.available_height() - footer_h - 8.0).max(160.0);
    ScrollArea::vertical()
        .id_salt(("settings_pane", local.settings_tab as u8))
        .max_height(body_h)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            if model.settings_disk_uncertain {
                uncertain_banner(ui, model, out);
                ui.add_space(12.0);
            }
            if model.game_running() {
                running_banner(ui);
                ui.add_space(12.0);
            }
            match local.settings_tab {
                SettingsTab::Performance => {
                    performance_tab(ui, model, draft.as_deref_mut(), out);
                }
                SettingsTab::Display => {
                    display_tab(ui, model, draft.as_deref_mut(), out);
                }
                SettingsTab::Controls => {
                    controls_tab(ui, model, draft.as_deref_mut(), out);
                }
                SettingsTab::Overlay => {
                    overlay_tab(ui, model, draft.as_deref_mut(), out);
                }
                SettingsTab::Advanced => {
                    advanced_tab(ui, model, local, draft.as_deref_mut(), out);
                }
            }
            ui.add_space(16.0);
        });
    if let Some(d) = draft.as_deref().filter(|d| d.dirty()) {
        ui.add_space(8.0);
        footer(ui, model, d, out, discard);
    }
}

fn uncertain_banner(ui: &mut Ui, model: &AppModel, out: &mut Vec<Action>) {
    let (fg, bg, border) = theme::tone_colors(Tone::Error);
    let can_retry = model.pending_settings_reload.is_none();
    Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(size::R_CONTROL))
        .inner_margin(Margin::symmetric(16, 12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        RichText::new("Settings on disk need to be reloaded")
                            .font(theme::sans(13.0))
                            .color(fg)
                            .strong(),
                    );
                    ui.label(
                        RichText::new(
                            "A previous save did not complete cleanly. Reload settings before saving changes.",
                        )
                        .font(theme::sans(12.5))
                        .color(color::CALCITE_300),
                    );
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if theme::button(
                        ui,
                        ButtonKind::Secondary,
                        "Retry Reload",
                        Vec2::new(0.0, size::H_SM),
                        can_retry,
                    )
                    .clicked()
                    {
                        out.push(Action::RetryReloadSettings);
                    }
                });
            });
        });
}

fn running_banner(ui: &mut Ui) {
    let (fg, bg, border) = theme::tone_colors(Tone::Warning);
    Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(size::R_CONTROL))
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(RUNNING_NOTICE)
                    .font(theme::sans(12.5))
                    .color(fg),
            );
        });
}

fn footer(
    ui: &mut Ui,
    model: &AppModel,
    d: &SettingsDraft,
    out: &mut Vec<Action>,
    discard: &mut bool,
) {
    let busy = writer_busy(model);
    Frame::new()
        .fill(color::OBSIDIAN_850)
        .stroke(Stroke::new(1.0_f32, color::OBSIDIAN_700))
        .corner_radius(CornerRadius::same(size::R_CARD))
        .inner_margin(Margin::symmetric(16, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.set_min_height(FOOTER_H - 18.0);
            ui.horizontal(|ui| {
                let (dot, _) = ui.allocate_exact_size(Vec2::new(8.0, 8.0), Sense::hover());
                ui.painter()
                    .circle_filled(dot.center(), 4.0, color::MAGMA_400);
                let label = if busy {
                    "Saving settings\u{2026}"
                } else {
                    "Unsaved changes"
                };
                ui.label(
                    RichText::new(label)
                        .font(theme::sans(13.0))
                        .color(color::MAGMA_300),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if theme::button(
                        ui,
                        ButtonKind::Primary,
                        "Save Changes",
                        Vec2::new(142.0, size::H_SM),
                        !busy,
                    )
                    .clicked()
                    {
                        out.push(Action::SaveSettings(d.clone()));
                    }
                    if theme::button(
                        ui,
                        ButtonKind::Subtle,
                        "Discard",
                        Vec2::new(92.0, size::H_SM),
                        !busy,
                    )
                    .clicked()
                    {
                        *discard = true;
                    }
                });
            });
        });
}

fn page_head(
    ui: &mut Ui,
    title: &str,
    sub: &str,
    tab: SettingsTab,
    can_reset: bool,
    out: &mut Vec<Action>,
) {
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            theme::heading(ui, 24.0, title);
            ui.add_space(2.0);
            theme::body(ui, sub);
        });
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if theme::button(
                ui,
                ButtonKind::Ghost,
                category_reset_label(tab),
                Vec2::new(0.0, size::H_SM),
                can_reset,
            )
            .clicked()
            {
                out.push(Action::ResetSettingsCategory(tab));
            }
        });
    });
    ui.add_space(14.0);
}

fn eyebrow_dim(ui: &mut Ui, text: &str) {
    ui.label(
        RichText::new(text)
            .font(theme::sans(11.0))
            .color(color::CALCITE_300)
            .strong(),
    );
    ui.add_space(8.0);
}

fn setting_row(ui: &mut Ui, title: &str, desc: &str, controls: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.set_max_width((ui.available_width() * 0.56).max(200.0));
            ui.label(
                RichText::new(title)
                    .font(theme::sans(14.0))
                    .color(color::CALCITE_50)
                    .strong(),
            );
            if !desc.is_empty() {
                ui.label(
                    RichText::new(desc)
                        .font(theme::sans(12.0))
                        .color(color::CALCITE_500),
                );
            }
        });
        ui.with_layout(Layout::right_to_left(Align::Center), controls);
    });
}

fn setting_row_timed(
    ui: &mut Ui,
    title: &str,
    badge: TimingBadge,
    desc: &str,
    controls: impl FnOnce(&mut Ui),
) {
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.set_max_width((ui.available_width() * 0.54).max(200.0));
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(title)
                        .font(theme::sans(14.0))
                        .color(color::CALCITE_50)
                        .strong(),
                );
                theme::timing_pill(ui, badge);
            });
            if !desc.is_empty() {
                ui.label(
                    RichText::new(desc)
                        .font(theme::sans(12.0))
                        .color(color::CALCITE_500),
                );
            }
        });
        ui.with_layout(Layout::right_to_left(Align::Center), controls);
    });
}

fn divider(ui: &mut Ui) {
    ui.add_space(6.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
    ui.painter()
        .rect_filled(rect, CornerRadius::ZERO, color::LINE_08);
    ui.add_space(8.0);
}

fn loading(ui: &mut Ui, model: &AppModel) {
    let text = match &model.settings {
        Probe::Failed(_) => "Your settings could not be read. The game will use its defaults.",
        _ => "Loading your settings\u{2026}",
    };
    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        theme::body(ui, text);
        if model.dev()
            && let Probe::Failed(e) = &model.settings
        {
            ui.label(
                RichText::new(e)
                    .font(theme::mono(11.5))
                    .color(color::OXIDE_300),
            );
        }
    });
}

fn choice_text<T: PartialEq>(
    c: &Choice<T>,
    opts: &[(T, String)],
    default_label: &str,
    dev: bool,
) -> String {
    match c {
        Choice::Default => default_label.to_owned(),
        Choice::Known(v) => opts
            .iter()
            .find(|(o, _)| o == v)
            .map_or_else(|| default_label.to_owned(), |(_, l)| l.clone()),
        Choice::Other(raw) => other_label(dev, raw),
    }
}

fn choice_select<T: Copy + PartialEq>(
    ui: &mut Ui,
    id: &str,
    c: &mut Choice<T>,
    opts: &[(T, String)],
    default_label: &str,
    dev: bool,
    enabled: bool,
) -> bool {
    let current = choice_text(c, opts, default_label, dev);
    let mut labels: Vec<&str> = vec![default_label];
    labels.extend(opts.iter().map(|(_, l)| l.as_str()));
    let picked = ui
        .add_enabled_ui(enabled, |ui| theme::select(ui, id, &current, &labels))
        .inner;
    if !enabled {
        return false;
    }
    match picked {
        Some(0) => {
            *c = Choice::Default;
            true
        }
        Some(i) => {
            *c = Choice::Known(opts[i - 1].0);
            true
        }
        None => false,
    }
}

fn string_select(
    ui: &mut Ui,
    id: &str,
    c: &mut Choice<String>,
    values: &[&str],
    default_label: &str,
    dev: bool,
    enabled: bool,
) -> bool {
    let current = match c {
        Choice::Default => default_label.to_owned(),
        Choice::Known(v) => v.clone(),
        Choice::Other(raw) => other_label(dev, raw),
    };
    let mut labels: Vec<&str> = vec![default_label];
    labels.extend(values.iter().copied());
    let picked = ui
        .add_enabled_ui(enabled, |ui| theme::select(ui, id, &current, &labels))
        .inner;
    if !enabled {
        return false;
    }
    match picked {
        Some(0) => {
            *c = Choice::Default;
            true
        }
        Some(i) => {
            *c = Choice::Known(values[i - 1].to_owned());
            true
        }
        None => false,
    }
}

fn string_select_mapped(
    ui: &mut Ui,
    id: &str,
    c: &mut Choice<String>,
    values: &[&str],
    label_of: impl Fn(&str) -> String,
    default_label: &str,
    dev: bool,
    enabled: bool,
) -> bool {
    let rendered: Vec<String> = values.iter().map(|v| label_of(v)).collect();
    let current = match c {
        Choice::Default => default_label.to_owned(),
        Choice::Known(v) => label_of(v),
        Choice::Other(raw) => other_label(dev, raw),
    };
    let mut labels: Vec<&str> = vec![default_label];
    labels.extend(rendered.iter().map(String::as_str));
    let picked = ui
        .add_enabled_ui(enabled, |ui| theme::select(ui, id, &current, &labels))
        .inner;
    if !enabled {
        return false;
    }
    match picked {
        Some(0) => {
            *c = Choice::Default;
            true
        }
        Some(i) => {
            *c = Choice::Known(values[i - 1].to_owned());
            true
        }
        None => false,
    }
}

fn choice_segmented<T: Copy + PartialEq>(
    ui: &mut Ui,
    c: &mut Choice<T>,
    opts: &[(T, &'static str)],
    default_label: Option<&str>,
    dev: bool,
    enabled: bool,
) -> bool {
    if let Choice::Other(raw) = c {
        theme::pill(ui, Tone::Neutral, &other_label(dev, raw));
    }
    let with_default = default_label.is_some();
    let offset = usize::from(with_default);
    let mut idx = match c {
        Choice::Default if with_default => 0,
        Choice::Known(v) => opts
            .iter()
            .position(|(o, _)| o == v)
            .map_or(usize::MAX, |p| p + offset),
        _ => usize::MAX,
    };
    let mut items: Vec<(usize, &str)> = Vec::new();
    if let Some(def) = default_label {
        items.push((0, def));
    }
    items.extend(opts.iter().enumerate().map(|(i, (_, l))| (i + offset, *l)));
    if !theme::segmented(ui, &mut idx, &items, enabled) {
        return false;
    }
    *c = if with_default && idx == 0 {
        Choice::Default
    } else {
        Choice::Known(opts[idx - offset].0)
    };
    true
}

fn bool_segmented(ui: &mut Ui, c: &mut Choice<bool>, dev: bool, enabled: bool) -> bool {
    choice_segmented(
        ui,
        c,
        &[(false, "Off"), (true, "On")],
        Some("Default"),
        dev,
        enabled,
    )
}

fn switch_segmented(ui: &mut Ui, c: &mut Choice<String>, dev: bool, enabled: bool) -> bool {
    if let Choice::Other(raw) = c {
        theme::pill(ui, Tone::Neutral, &other_label(dev, raw));
    }
    let mut idx = match c {
        Choice::Default => 0,
        Choice::Known(v) if v == SWITCH_CHOICES[0] => 1,
        Choice::Known(v) if v == SWITCH_CHOICES[1] => 2,
        _ => usize::MAX,
    };
    let items = [(0, "Default"), (1, "Off"), (2, "On")];
    if !theme::segmented(ui, &mut idx, &items, enabled) {
        return false;
    }
    *c = match idx {
        0 => Choice::Default,
        1 => Choice::Known(SWITCH_CHOICES[0].to_owned()),
        2 => Choice::Known(SWITCH_CHOICES[1].to_owned()),
        _ => return false,
    };
    true
}

fn language_pill_text(c: &Choice<String>, dev: bool) -> String {
    match c {
        Choice::Default => "Auto (System)".to_owned(),
        Choice::Known(tag) => vesuvite_core::i18n::language_name(tag)
            .unwrap_or(tag)
            .to_owned(),
        Choice::Other(raw) => other_label(dev, raw),
    }
}

fn upscaler_label(u: Upscaler) -> &'static str {
    match u {
        Upscaler::Off => "Off",
        Upscaler::Dlss => "NVIDIA DLSS",
        Upscaler::Fsr => "AMD FSR",
        Upscaler::DittoSr => "DittoSR",
    }
}

fn upscaler_mode_label(m: UpscalerMode) -> String {
    UPSCALER_MODES
        .iter()
        .find(|(o, _)| *o == m)
        .map_or("", |(_, name)| name)
        .split(' ')
        .map(|w| {
            let mut chars = w.chars();
            chars.next().map_or_else(String::new, |c| {
                c.to_uppercase().collect::<String>() + chars.as_str()
            })
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn frame_cap_label(c: FrameCap) -> &'static str {
    match c {
        FrameCap::Zero => "Uncapped",
        FrameCap::Fps30 => "30",
        FrameCap::Fps40 => "40",
        FrameCap::Fps60 => "60",
    }
}

fn loading_fps_cap_label(c: LoadingFpsCap) -> &'static str {
    match c {
        LoadingFpsCap::Off => "Off",
        LoadingFpsCap::Fps30 => "30",
        LoadingFpsCap::Fps60 => "60",
        LoadingFpsCap::Fps120 => "120",
    }
}

fn title_case(s: &str) -> String {
    s.split([' ', '-'])
        .map(|w| {
            let mut chars = w.chars();
            chars.next().map_or_else(String::new, |c| {
                c.to_uppercase().collect::<String>() + chars.as_str()
            })
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn performance_tab(
    ui: &mut Ui,
    model: &AppModel,
    draft: Option<&mut SettingsDraft>,
    out: &mut Vec<Action>,
) {
    let busy = writer_busy(model);
    let dev = model.dev();
    let gpu_name = model.gpu.ready().map(|g| g.chosen.short_name());
    let sub = match &gpu_name {
        Some(name) => format!("Profile, frame pacing, upscaling, and latency for your {name}."),
        None => "Console profile, frame pacing, upscaling, and frame generation.".to_owned(),
    };
    page_head(
        ui,
        "Performance & Pacing",
        &sub,
        SettingsTab::Performance,
        !busy && draft.is_some(),
        out,
    );
    let Some(draft) = draft else {
        loading(ui, model);
        return;
    };
    let mut changed = false;

    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        eyebrow_dim(ui, "PROFILE & PACING");
        setting_row_timed(
            ui,
            "Console Profile",
            TimingBadge::NextLaunch,
            "Choose Xbox Series X for higher detail or Xbox Series S for lighter memory usage.",
            |ui| {
                if choice_segmented(
                    ui,
                    &mut draft.draft.console,
                    &[
                        (ConsoleProfile::SeriesX, "Xbox Series X"),
                        (ConsoleProfile::SeriesS, "Xbox Series S"),
                    ],
                    Some("Default"),
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Frame Rate Cap",
            TimingBadge::LiveInGame,
            "Limit gameplay FPS to stabilize pacing and reduce GPU heat.",
            |ui| {
                let opts: Vec<(FrameCap, &'static str)> = FRAME_CAPS
                    .iter()
                    .map(|&(c, _)| (c, frame_cap_label(c)))
                    .collect();
                if choice_segmented(
                    ui,
                    &mut draft.draft.frame_rate,
                    &opts,
                    Some("Default"),
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Loading / Menu FPS Cap",
            TimingBadge::LiveInGame,
            "Caps FPS during loading screens and light 2D menus when gameplay is uncapped.",
            |ui| {
                let opts: Vec<(LoadingFpsCap, &'static str)> = LOADING_FPS_CAPS
                    .iter()
                    .map(|&(c, _)| (c, loading_fps_cap_label(c)))
                    .collect();
                if choice_segmented(
                    ui,
                    &mut draft.draft.loading_fps_cap,
                    &opts,
                    Some("Default (60)"),
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "V-Sync / Sync Interval",
            TimingBadge::FrameReset,
            "Swapchain presentation interval (1 = native refresh, 2 = half refresh).",
            |ui| {
                if string_select(
                    ui,
                    "sync_interval",
                    &mut draft.draft.sync_interval,
                    SYNC_INTERVALS,
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
    });

    ui.add_space(16.0);
    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        eyebrow_dim(ui, "UPSCALING & DETAIL");
        setting_row_timed(
            ui,
            "Upscaler",
            TimingBadge::FrameReset,
            "Render internally at a lower resolution and reconstruct to output size.",
            |ui| {
                let opts: Vec<(Upscaler, String)> = UPSCALERS
                    .iter()
                    .map(|&(u, _)| (u, upscaler_label(u).to_owned()))
                    .collect();
                if choice_select(
                    ui,
                    "upscaler",
                    &mut draft.draft.upscaler,
                    &opts,
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Upscaler Quality",
            TimingBadge::FrameReset,
            "Higher quality renders at a larger internal resolution.",
            |ui| {
                let opts: Vec<(UpscalerMode, String)> = UPSCALER_MODES
                    .iter()
                    .map(|&(m, _)| (m, upscaler_mode_label(m)))
                    .collect();
                if choice_select(
                    ui,
                    "upscaler_mode",
                    &mut draft.draft.upscaler_mode,
                    &opts,
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Upscaler Sharpening",
            TimingBadge::LiveInGame,
            "Sharpening strength applied after upscaling.",
            |ui| {
                if string_select_mapped(
                    ui,
                    "upscaler_sharpening",
                    &mut draft.draft.upscaler_sharpening,
                    UPSCALER_SHARPENINGS,
                    |v| if v == "off" { "Off".to_owned() } else { v.to_owned() },
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Render Scale",
            TimingBadge::FrameReset,
            "Fixed internal render scale fraction.",
            |ui| {
                if string_select(
                    ui,
                    "scaling_mode",
                    &mut draft.draft.scaling_mode,
                    SCALING_MODES,
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Texture Detail",
            TimingBadge::LiveInGame,
            "Adjust texture mip detail to save video memory.",
            |ui| {
                if string_select_mapped(
                    ui,
                    "texture_detail",
                    &mut draft.draft.texture_detail,
                    TEXTURE_DETAILS,
                    title_case,
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Temporal Anti-Aliasing",
            TimingBadge::FrameReset,
            "Temporal smoothing level for edges and fine detail.",
            |ui| {
                if string_select_mapped(
                    ui,
                    "taa",
                    &mut draft.draft.taa,
                    TAA_MODES,
                    |v| match v {
                        "0" => "Off (0)".to_owned(),
                        "1" => "Low (1)".to_owned(),
                        "2" => "High (2)".to_owned(),
                        other => other.to_owned(),
                    },
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
    });

    ui.add_space(16.0);
    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        eyebrow_dim(ui, "FRAME GENERATION & LATENCY");
        setting_row_timed(
            ui,
            "Frame Generation",
            TimingBadge::LiveInGame,
            "DLSS adds a picture between every two of the game's: smoother to look at, no faster to react. Needs DLSS upscaling.",
            |ui| {
                if string_select_mapped(
                    ui,
                    "frame_generation",
                    &mut draft.draft.frame_generation,
                    FRAME_GENERATIONS,
                    |v| match v {
                        "off" => "Off".to_owned(),
                        "2x" => "2X".to_owned(),
                        more => format!("{} (limited to 2X when available)", more.to_uppercase()),
                    },
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Frame Generator",
            TimingBadge::LiveInGame,
            "Only NVIDIA DLSS can generate frames in this version of vesuvite.",
            |ui| {
                if string_select_mapped(
                    ui,
                    "frame_generator",
                    &mut draft.draft.frame_generator,
                    FRAME_GENERATORS,
                    |v| match v {
                        "dlss" => "NVIDIA DLSS".to_owned(),
                        "fsr" => "AMD FSR (generates nothing)".to_owned(),
                        "mvfg" => "MVFG (generates nothing)".to_owned(),
                        "ditto" => "Ditto (generates nothing)".to_owned(),
                        other => other.to_owned(),
                    },
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "NVIDIA Reflex",
            TimingBadge::LiveInGame,
            "Low-latency input pacing for NVIDIA GPUs.",
            |ui| {
                if string_select_mapped(
                    ui,
                    "reflex",
                    &mut draft.draft.reflex,
                    REFLEX_MODES,
                    title_case,
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
    });

    if changed {
        bump_rev(draft);
    }

    ui.add_space(16.0);
    gpu_capabilities_card(ui, model, out);
}

fn gpu_capabilities_card(ui: &mut Ui, model: &AppModel, out: &mut Vec<Action>) {
    theme::recessed(ui, |ui| {
        ui.set_width(ui.available_width());
        eyebrow_dim(ui, "GPU CAPABILITIES");
        match &model.gpu {
            Probe::Ready(report) => {
                let g = &report.chosen;
                ui.label(
                    RichText::new(&g.name)
                        .font(theme::sans(13.0))
                        .color(color::CALCITE_50)
                        .strong(),
                );
                ui.label(
                    RichText::new(format!(
                        "{} {} \u{00B7} {}",
                        g.driver_name,
                        g.driver_info,
                        g.vulkan_label()
                    ))
                    .font(theme::sans(12.0))
                    .color(color::CALCITE_500),
                );
            }
            Probe::Pending => theme::body(ui, "Checking your graphics card\u{2026}"),
            Probe::Failed(_) => {
                theme::body(ui, "Your graphics card could not be checked.");
                if theme::button(
                    ui,
                    ButtonKind::Subtle,
                    "Check Again",
                    Vec2::new(0.0, size::H_SM),
                    true,
                )
                .clicked()
                {
                    out.push(Action::RecheckGpu);
                }
            }
        }
    });
}

fn display_tab(
    ui: &mut Ui,
    model: &AppModel,
    draft: Option<&mut SettingsDraft>,
    out: &mut Vec<Action>,
) {
    let busy = writer_busy(model);
    let dev = model.dev();
    page_head(
        ui,
        "Display",
        "Window mode, resolution, picture tone, motion blur, and language.",
        SettingsTab::Display,
        !busy && draft.is_some(),
        out,
    );
    let Some(draft) = draft else {
        loading(ui, model);
        return;
    };
    let mut changed = false;

    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        eyebrow_dim(ui, "WINDOW & OUTPUT");
        setting_row_timed(
            ui,
            "Display Mode",
            TimingBadge::LiveInGame,
            "Windowed or Borderless Fullscreen for smooth Alt+Tab.",
            |ui| {
                let opts = [
                    (DisplayMode::Windowed, "Windowed".to_owned()),
                    (DisplayMode::Borderless, "Borderless Fullscreen".to_owned()),
                ];
                if choice_select(
                    ui,
                    "display_mode",
                    &mut draft.draft.display_mode,
                    &opts,
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Resolution",
            TimingBadge::NextLaunch,
            "Output size used by the game window.",
            |ui| {
                if string_select(
                    ui,
                    "resolution",
                    &mut draft.draft.resolution,
                    RESOLUTIONS,
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Stretch to Window",
            TimingBadge::NextLaunch,
            "Fill the window area even when aspect ratios differ.",
            |ui| {
                if bool_segmented(ui, &mut draft.draft.stretch, dev, !busy) {
                    changed = true;
                }
            },
        );
    });

    ui.add_space(16.0);
    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        eyebrow_dim(ui, "PICTURE & MOTION");
        setting_row_timed(
            ui,
            "Exposure (EV)",
            TimingBadge::LiveInGame,
            "Adjust scene brightness offset in exposure stops.",
            |ui| {
                if string_select(
                    ui,
                    "exposure",
                    &mut draft.draft.exposure,
                    EXPOSURES,
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Gamma",
            TimingBadge::LiveInGame,
            "Display gamma curve calibration step.",
            |ui| {
                if string_select(
                    ui,
                    "gamma",
                    &mut draft.draft.gamma,
                    GAMMAS,
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Motion Blur",
            TimingBadge::FrameReset,
            "Toggle camera and object motion blur.",
            |ui| {
                if switch_segmented(ui, &mut draft.draft.motion_blur, dev, !busy) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Motion Blur Limit",
            TimingBadge::LiveInGame,
            "Maximum pixel radius for motion blur sampling.",
            |ui| {
                if string_select(
                    ui,
                    "motion_blur_limit",
                    &mut draft.draft.motion_blur_limit,
                    MOTION_BLUR_LIMITS,
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Motion Blur Scale",
            TimingBadge::LiveInGame,
            "Strength multiplier applied to motion blur.",
            |ui| {
                if string_select(
                    ui,
                    "motion_blur_scale",
                    &mut draft.draft.motion_blur_scale,
                    MOTION_BLUR_SCALES,
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
    });

    ui.add_space(16.0);
    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        eyebrow_dim(ui, "LANGUAGE");
        let pill = language_pill_text(&draft.draft.language, dev);
        setting_row_timed(
            ui,
            "Language",
            TimingBadge::LiveInGame,
            "Changes the game's menus and overlay language.",
            |ui| {
                theme::pill(ui, Tone::Warm, &pill);
            },
        );
        ui.add_space(10.0);
        if language_grid(ui, &mut draft.draft.language, !busy) {
            changed = true;
        }
    });

    if changed {
        bump_rev(draft);
    }
}

fn language_grid(ui: &mut Ui, language: &mut Choice<String>, enabled: bool) -> bool {
    let mut changed = false;
    let gap = 8.0;
    let cols = 4usize;
    let tile_w = ((ui.available_width() - gap * (cols as f32 - 1.0)) / cols as f32).max(96.0);
    let mut entries: Vec<Option<&str>> = Vec::with_capacity(1 + LANGUAGES.len());
    entries.push(None);
    entries.extend(LANGUAGES.iter().copied().map(Some));

    for row in entries.chunks(cols) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for &entry in row {
                let selected = match (entry, &*language) {
                    (None, Choice::Default) => true,
                    (Some(tag), Choice::Known(cur)) => cur == tag,
                    _ => false,
                };
                let sense = if enabled { Sense::click() } else { Sense::hover() };
                let (rect, resp) = ui.allocate_exact_size(Vec2::new(tile_w, 46.0), sense);
                let resp = if enabled {
                    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
                } else {
                    resp.on_hover_cursor(egui::CursorIcon::NotAllowed)
                };
                let (code_text, name_text) = match entry {
                    None => ("auto".to_owned(), Some("Auto (System)")),
                    Some(tag) => {
                        let name = vesuvite_core::i18n::language_name(tag)
                            .filter(|n| ui.fonts_mut(|f| f.has_glyphs(&theme::sans(11.5), n)));
                        (tag.to_owned(), name)
                    }
                };
                let (bg, border, code_ink, name_ink) = if !enabled {
                    (
                        color::OBSIDIAN_850,
                        color::OBSIDIAN_700,
                        color::CALCITE_700,
                        color::CALCITE_500,
                    )
                } else if selected {
                    (
                        color::VES_900,
                        color::VES_500,
                        color::VES_300,
                        color::CALCITE_50,
                    )
                } else if resp.hovered() {
                    (
                        color::OBSIDIAN_750,
                        color::OBSIDIAN_700,
                        color::CALCITE_300,
                        color::CALCITE_50,
                    )
                } else {
                    (
                        color::OBSIDIAN_850,
                        color::OBSIDIAN_700,
                        color::CALCITE_300,
                        color::CALCITE_50,
                    )
                };
                let radius = CornerRadius::same(size::R_CONTROL);
                let painter = ui.painter();
                painter.rect_filled(rect, radius, bg);
                painter.rect_stroke(
                    rect,
                    radius,
                    Stroke::new(1.0_f32, border),
                    StrokeKind::Inside,
                );
                let code = painter.layout_no_wrap(code_text, theme::mono(11.0), code_ink);
                let mut y = rect.top() + 8.0;
                painter.galley(Pos2::new(rect.left() + 10.0, y), code.clone(), code_ink);
                y += code.size().y + 1.0;
                if let Some(name) = name_text {
                    let g = painter.layout_no_wrap(name.to_owned(), theme::sans(11.5), name_ink);
                    painter.galley(Pos2::new(rect.left() + 10.0, y), g, name_ink);
                }
                if enabled && resp.clicked() {
                    let next = match entry {
                        None => Choice::Default,
                        Some(tag) => Choice::Known(tag.to_owned()),
                    };
                    if *language != next {
                        *language = next;
                        changed = true;
                    }
                }
            }
        });
        ui.add_space(gap * 0.5);
    }
    changed
}

fn controls_tab(
    ui: &mut Ui,
    model: &AppModel,
    draft: Option<&mut SettingsDraft>,
    out: &mut Vec<Action>,
) {
    let busy = writer_busy(model);
    let dev = model.dev();
    page_head(
        ui,
        "Controls",
        "Input mode, button prompts, DualSense triggers, and camera defaults.",
        SettingsTab::Controls,
        !busy && draft.is_some(),
        out,
    );
    let Some(draft) = draft else {
        loading(ui, model);
        return;
    };
    let mut changed = false;

    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        eyebrow_dim(ui, "INPUT & CAMERA");
        setting_row_timed(
            ui,
            "Input Mode",
            TimingBadge::NextLaunch,
            "Select automatic switching, mouse and keyboard, or controller.",
            |ui| {
                if string_select_mapped(
                    ui,
                    "controls",
                    &mut draft.draft.controls,
                    CONTROLS_MODES,
                    |v| match v {
                        "auto" => "Auto".to_owned(),
                        "mnk" => "Mouse & Keyboard".to_owned(),
                        "pad" => "Controller".to_owned(),
                        other => other.to_owned(),
                    },
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Button Prompts",
            TimingBadge::NextLaunch,
            "Choose which glyph set appears for on-screen prompts.",
            |ui| {
                if string_select_mapped(
                    ui,
                    "prompts",
                    &mut draft.draft.prompts,
                    PROMPT_STYLES,
                    |v| match v {
                        "auto" => "Auto".to_owned(),
                        "xbox" => "Xbox".to_owned(),
                        "playstation" => "PlayStation".to_owned(),
                        "keys" => "Keyboard".to_owned(),
                        other => other.to_owned(),
                    },
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "DualSense Adaptive Triggers",
            TimingBadge::NextLaunch,
            "Configure adaptive trigger resistance on supported controllers.",
            |ui| {
                if string_select_mapped(
                    ui,
                    "ds_triggers",
                    &mut draft.draft.ds_triggers,
                    DS_TRIGGERS_MODES,
                    |v| match v {
                        "auto" => "Auto".to_owned(),
                        "1" => "On".to_owned(),
                        "0" => "Off".to_owned(),
                        other => other.to_owned(),
                    },
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "First-Person View",
            TimingBadge::LiveInGame,
            "Enable or disable first-person camera mode.",
            |ui| {
                if switch_segmented(ui, &mut draft.draft.first_person, dev, !busy) {
                    changed = true;
                }
            },
        );
    });

    if changed {
        bump_rev(draft);
    }

    ui.add_space(16.0);
    theme::recessed(ui, |ui| {
        ui.set_width(ui.available_width());
        eyebrow_dim(ui, "IN-GAME BINDINGS");
        ui.label(
            RichText::new("Mouse, Driving & Key Rebinds")
                .font(theme::sans(14.0))
                .color(color::CALCITE_50)
                .strong(),
        );
        ui.add_space(4.0);
        ui.label(
            RichText::new(
                "Mouse sensitivity, invert Y, wheel scroll, vehicle auto-center, keyboard driving, and key rebinds are stored in controls.ini and configured in-game via F10 \u{2192} Controls.",
            )
            .font(theme::sans(12.5))
            .color(color::CALCITE_300),
        );
    });
}

fn overlay_tab(
    ui: &mut Ui,
    model: &AppModel,
    draft: Option<&mut SettingsDraft>,
    out: &mut Vec<Action>,
) {
    let busy = writer_busy(model);
    let dev = model.dev();
    page_head(
        ui,
        "Overlay & HUD",
        "Performance overlay visibility, layout, and ultrawide HUD positioning.",
        SettingsTab::Overlay,
        !busy && draft.is_some(),
        out,
    );
    let Some(draft) = draft else {
        loading(ui, model);
        return;
    };
    let mut changed = false;

    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        eyebrow_dim(ui, "PERFORMANCE OVERLAY");
        setting_row_timed(
            ui,
            "Performance Overlay",
            TimingBadge::NextLaunch,
            "Show an FPS and frame-time readout in-game (toggle anytime with F9).",
            |ui| {
                if choice_segmented(
                    ui,
                    &mut draft.draft.hud,
                    &[
                        (HudMode::Off, "Off"),
                        (HudMode::Compact, "Compact"),
                        (HudMode::Detailed, "Detailed"),
                    ],
                    Some("Default"),
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "On-Screen Advisor",
            TimingBadge::NextLaunch,
            "Show helpful runtime notices when issues are detected.",
            |ui| {
                if bool_segmented(ui, &mut draft.draft.advisor, dev, !busy) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Overlay Corner",
            TimingBadge::LiveInGame,
            "Screen corner where the overlay panel anchors.",
            |ui| {
                if string_select_mapped(
                    ui,
                    "panel_corner",
                    &mut draft.draft.panel_corner,
                    PANEL_CORNERS,
                    title_case,
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Overlay Scale",
            TimingBadge::LiveInGame,
            "Scale factor for the in-game overlay and F10 dock.",
            |ui| {
                if string_select_mapped(
                    ui,
                    "panel_scale",
                    &mut draft.draft.panel_scale,
                    PANEL_SCALES,
                    |v| format!("{v}%"),
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Overlay Opacity",
            TimingBadge::LiveInGame,
            "Background opacity of the overlay panel.",
            |ui| {
                if string_select_mapped(
                    ui,
                    "panel_opacity",
                    &mut draft.draft.panel_opacity,
                    PANEL_OPACITIES,
                    |v| format!("{v}%"),
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Compact Detail",
            TimingBadge::LiveInGame,
            "Show extra metrics inside the compact performance overlay.",
            |ui| {
                if bool_segmented(ui, &mut draft.draft.panel_small_detail, dev, !busy) {
                    changed = true;
                }
            },
        );
    });

    ui.add_space(16.0);
    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        eyebrow_dim(ui, "ULTRAWIDE HUD");
        setting_row_timed(
            ui,
            "HUD Placement",
            TimingBadge::LiveInGame,
            "Keep HUD elements centered in 16:9 or push them to screen edges.",
            |ui| {
                if string_select_mapped(
                    ui,
                    "hud_placement",
                    &mut draft.draft.hud_placement,
                    HUD_PLACEMENTS,
                    title_case,
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "HUD Scale",
            TimingBadge::LiveInGame,
            "Resize the in-game HUD elements.",
            |ui| {
                if string_select(
                    ui,
                    "hud_scale",
                    &mut draft.draft.hud_scale,
                    HUD_SCALES,
                    "Default",
                    dev,
                    !busy,
                ) {
                    changed = true;
                }
            },
        );
    });

    if changed {
        bump_rev(draft);
    }
}

fn fmt_size(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= KIB * KIB * KIB {
        format!("{:.1} GB", b / (KIB * KIB * KIB))
    } else if b >= KIB * KIB {
        format!("{:.0} MB", b / (KIB * KIB))
    } else if b >= KIB {
        format!("{:.0} KB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn advanced_tab(
    ui: &mut Ui,
    model: &AppModel,
    local: &mut UiLocal,
    mut draft: Option<&mut SettingsDraft>,
    out: &mut Vec<Action>,
) {
    let busy = writer_busy(model);
    let dev = model.dev();
    page_head(
        ui,
        "Diagnostics / Advanced",
        "Engine cache options, folders, and developer diagnostics.",
        SettingsTab::Advanced,
        !busy && draft.is_some(),
        out,
    );

    if let Some(d) = draft.as_deref_mut() {
        let mut changed = false;
        theme::card(ui, None, false, |ui| {
            ui.set_width(ui.available_width());
            eyebrow_dim(ui, "ENGINE & CACHE");
            setting_row_timed(
                ui,
                "NVAPI CPU-Visible VRAM (CVV)",
                TimingBadge::NextLaunch,
                "Allow CPU-visible video memory uploads on supported NVIDIA GPUs.",
                |ui| {
                    if switch_segmented(ui, &mut d.draft.nvapi_cvv, dev, !busy) {
                        changed = true;
                    }
                },
            );
            divider(ui);
            setting_row_timed(
                ui,
                "Keep Graphics Pipelines Resident",
                TimingBadge::NextLaunch,
                "Retain compiled graphics pipelines in memory instead of evicting them.",
                |ui| {
                    if switch_segmented(ui, &mut d.draft.keep_graphics_pipelines, dev, !busy) {
                        changed = true;
                    }
                },
            );
            divider(ui);
            setting_row_timed(
                ui,
                "Pipeline Cache Override",
                TimingBadge::NextLaunch,
                "Optional custom folder for compiled pipeline caches (leave blank for default).",
                |ui| {
                    let has_val = d.draft.pipeline_cache_dir.is_some();
                    if has_val
                        && theme::button(
                            ui,
                            ButtonKind::Subtle,
                            "Clear",
                            Vec2::new(0.0, size::H_SM),
                            !busy,
                        )
                        .clicked()
                    {
                        d.draft.pipeline_cache_dir = None;
                        changed = true;
                    }
                    let mut buf = d.draft.pipeline_cache_dir.clone().unwrap_or_default();
                    let resp = ui.add_enabled(
                        !busy,
                        TextEdit::singleline(&mut buf)
                            .id(Id::new("pipeline_cache_dir_edit"))
                            .hint_text("Default (automatic)")
                            .font(theme::mono(12.0))
                            .desired_width(220.0),
                    );
                    if resp.changed() {
                        let next = if buf.trim().is_empty() {
                            None
                        } else {
                            Some(buf)
                        };
                        if d.draft.pipeline_cache_dir != next {
                            d.draft.pipeline_cache_dir = next;
                            changed = true;
                        }
                    } else if resp.lost_focus()
                        && let Some(cur) = d.draft.pipeline_cache_dir.as_deref()
                    {
                        let trimmed = cur.trim();
                        let next = (!trimmed.is_empty()).then(|| trimmed.to_owned());
                        if d.draft.pipeline_cache_dir != next {
                            d.draft.pipeline_cache_dir = next;
                            changed = true;
                        }
                    }
                },
            );
        });
        if changed {
            bump_rev(d);
        }
        if dev {
            ui.add_space(16.0);
            memory_budgets_card(ui, model, local, d, !busy);
            ui.add_space(16.0);
            dev_launch_options_card(ui, model, d, out, !busy);
        }
    } else {
        loading(ui, model);
    }

    ui.add_space(16.0);
    immediate_actions_card(ui, model, local, out);

    if dev {
        ui.add_space(16.0);
        dev_diagnostics_card(ui, model, out);
    }
}

fn immediate_actions_card(
    ui: &mut Ui,
    model: &AppModel,
    local: &mut UiLocal,
    out: &mut Vec<Action>,
) {
    let dev = model.dev();
    let folder_busy = folder_change_busy(model);
    let cache = model.cache.ready();
    let folder = model
        .title
        .as_ref()
        .map(|t| t.selected.display().to_string())
        .or_else(|| {
            model
                .state
                .title_folder
                .as_ref()
                .map(|p| p.display().to_string())
        })
        .unwrap_or_else(|| "No folder selected".to_owned());

    theme::recessed(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            eyebrow_dim(ui, "IMMEDIATE ACTIONS & ENVIRONMENT");
            theme::pill(ui, Tone::Info, "Applies immediately");
        });
        ui.label(
            RichText::new("Changes in this section take effect right away and are separate from Save / Discard.")
                .font(theme::sans(12.0))
                .color(color::CALCITE_500),
        );
        ui.add_space(10.0);

        setting_row(ui, "Game Folder", &folder, |ui| {
            if theme::button(
                ui,
                ButtonKind::Secondary,
                "Change Game Folder\u{2026}",
                Vec2::new(0.0, size::H_SM),
                !folder_busy,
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
        divider(ui);

        let cache_desc = match cache {
            Some(c) => format!(
                "{} ({})",
                c.pipelines_dir.display(),
                fmt_size(c.total_bytes)
            ),
            None => model.paths.cache_dir.display().to_string(),
        };
        setting_row(ui, "Cache Directory", &cache_desc, |ui| {
            if theme::button(
                ui,
                ButtonKind::Secondary,
                "Change Cache Folder\u{2026}",
                Vec2::new(0.0, size::H_SM),
                true,
            )
            .clicked()
            {
                out.push(Action::PickCacheDir);
            }
        });
        divider(ui);

        let old_count = cache.map_or(0, |c| c.old_dirs.len());
        let old_desc = if old_count == 0 {
            "No old shader cache folders found.".to_owned()
        } else {
            format!("{old_count} old shader cache folder(s) can be removed.")
        };
        setting_row(ui, "Remove Old Caches", &old_desc, |ui| {
            if theme::button(
                ui,
                ButtonKind::DangerSubtle,
                "Remove Old Caches",
                Vec2::new(0.0, size::H_SM),
                old_count > 0 && !model.prewarm_running(),
            )
            .clicked()
            {
                local.confirm = Some(ConfirmKind::RemoveOldStores);
            }
        });
        divider(ui);

        setting_row(
            ui,
            "Open Folders",
            "Inspect logs, saved settings, or compiled shader caches.",
            |ui| {
                let cache_target = cache
                    .map(|c| c.pipelines_dir.clone())
                    .unwrap_or_else(|| model.paths.cache_dir.clone());
                if theme::button(
                    ui,
                    ButtonKind::Subtle,
                    "Open Cache Folder",
                    Vec2::new(0.0, size::H_SM),
                    true,
                )
                .clicked()
                {
                    out.push(Action::OpenFolder(cache_target));
                }
                if theme::button(
                    ui,
                    ButtonKind::Subtle,
                    "Open Data Folder",
                    Vec2::new(0.0, size::H_SM),
                    true,
                )
                .clicked()
                {
                    out.push(Action::OpenFolder(model.paths.data_dir.clone()));
                }
                let logs = model.paths.logs_dir();
                if theme::button(
                    ui,
                    ButtonKind::Subtle,
                    "Open Logs Folder",
                    Vec2::new(0.0, size::H_SM),
                    logs.is_some(),
                )
                .clicked()
                    && let Some(dir) = logs
                {
                    out.push(Action::OpenFolder(dir));
                }
            },
        );
        divider(ui);

        setting_row(
            ui,
            "Developer Mode",
            "Unlock memory budgets, recording defaults, launch preview, and store diagnostics.",
            |ui| {
                let mut on = dev;
                if theme::toggle(ui, &mut on, true).changed() {
                    out.push(Action::SetDeveloperMode(on));
                }
                let (tone, text) = if dev {
                    (Tone::Info, "ON")
                } else {
                    (Tone::Neutral, "OFF")
                };
                theme::dev_pill(ui, tone, text);
            },
        );

        if dev {
            divider(ui);
            let exe = model
                .paths
                .vesuvite_exe
                .as_ref()
                .map_or_else(|| "(not found)".to_owned(), |p| p.display().to_string());
            setting_row(ui, "Runtime Override", &exe, |ui| {
                if model.state.vesuvite_override.is_some()
                    && theme::button(
                        ui,
                        ButtonKind::Subtle,
                        "Use automatic lookup",
                        Vec2::new(0.0, size::H_SM),
                        true,
                    )
                    .clicked()
                {
                    out.push(Action::SetVesuviteOverride(None));
                }
            });
        }
    });
}

struct BudgetSpec {
    id: &'static str,
    label: &'static str,
    flag: &'static str,
    ini_key: &'static str,
    range: RangeInclusive<u32>,
    presets: &'static [u32],
}

fn provenance_tone(p: &Provenance) -> Tone {
    match p {
        Provenance::Cli => Tone::Warm,
        Provenance::Env | Provenance::Launcher => Tone::Info,
        Provenance::Ini => Tone::Warning,
        Provenance::Default => Tone::Neutral,
    }
}

fn provenance_pill(ui: &mut Ui, p: &Provenance, flag: &str, ini_key: &str) {
    let text = match p {
        Provenance::Cli => format!("CLI: {flag}"),
        Provenance::Ini => format!("INI: {ini_key}"),
        other => other.label().to_owned(),
    };
    theme::dev_pill(ui, provenance_tone(p), &text);
}

fn parse_budget(text: &str) -> Result<u32, String> {
    let n: u32 = text
        .trim()
        .parse()
        .map_err(|_| "Enter a whole number of MiB.".to_owned())?;
    cli::validate_budget(n)
}

fn budget_control(
    ui: &mut Ui,
    spec: &BudgetSpec,
    prefs: &mut Option<u32>,
    ini_choice: &mut Choice<u32>,
    mut text: Option<&mut String>,
    enabled: bool,
) -> bool {
    let mut changed = false;
    let ini = match ini_choice {
        Choice::Known(v) => Some(*v),
        _ => None,
    };
    let (effective, provenance) = effective_budget(*prefs, ini);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(spec.label)
                .font(theme::sans(14.0))
                .color(color::CALCITE_50)
                .strong(),
        );
        theme::timing_pill(ui, TimingBadge::NextLaunch);
        provenance_pill(ui, &provenance, spec.flag, spec.ini_key);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let shown =
                effective.map_or_else(|| "Auto".to_owned(), |v| theme::fmt_mib(u64::from(v)));
            ui.label(
                RichText::new(shown)
                    .font(theme::mono(15.0))
                    .color(color::VES_300)
                    .strong(),
            );
        });
    });
    if !matches!(ini_choice, Choice::Default) {
        ui.horizontal(|ui| {
            let desc = match ini_choice {
                Choice::Known(v) => format!("INI {}: {} MiB", spec.ini_key, v),
                Choice::Other(raw) => format!("INI {}: {}", spec.ini_key, other_label(true, raw)),
                Choice::Default => String::new(),
            };
            ui.label(
                RichText::new(desc)
                    .font(theme::mono(11.5))
                    .color(color::MAGMA_300),
            );
            if theme::button(
                ui,
                ButtonKind::Ghost,
                "Clear INI",
                Vec2::new(0.0, 24.0),
                enabled,
            )
            .clicked()
            {
                *ini_choice = Choice::Default;
                changed = true;
            }
        });
    }
    let (lo, hi) = (*spec.range.start(), *spec.range.end());
    ui.horizontal(|ui| {
        let mut auto = prefs.is_none();
        if theme::toggle(ui, &mut auto, enabled).changed() {
            *prefs = if auto {
                None
            } else {
                Some(effective.unwrap_or(8192).clamp(lo, hi))
            };
            if let Some(t) = text.as_deref_mut() {
                t.clear();
            }
            changed = true;
        }
        ui.label(
            RichText::new("Auto")
                .font(theme::sans(12.5))
                .color(color::CALCITE_300),
        );
        if let Some(mut v) = *prefs {
            ui.spacing_mut().slider_width = 320.0;
            if ui
                .add_enabled(
                    enabled,
                    Slider::new(&mut v, spec.range.clone())
                        .step_by(256.0)
                        .show_value(false),
                )
                .changed()
            {
                *prefs = Some(v);
                if let Some(t) = text.as_deref_mut() {
                    *t = v.to_string();
                }
                changed = true;
            }
        }
    });
    if prefs.is_some() {
        ui.horizontal(|ui| {
            for &preset in spec.presets.iter().filter(|p| **p <= hi) {
                let kind = if *prefs == Some(preset) {
                    ButtonKind::Primary
                } else {
                    ButtonKind::Subtle
                };
                if theme::button(ui, kind, &preset.to_string(), Vec2::new(0.0, 26.0), enabled)
                    .clicked()
                {
                    if *prefs != Some(preset) {
                        *prefs = Some(preset);
                        changed = true;
                    }
                    if let Some(t) = text.as_deref_mut() {
                        *t = preset.to_string();
                    }
                }
            }
        });
    }
    if let Some(t) = text
        && typed_budget(ui, spec, prefs, t, enabled)
    {
        changed = true;
    }
    changed
}

fn typed_budget(
    ui: &mut Ui,
    spec: &BudgetSpec,
    prefs: &mut Option<u32>,
    text: &mut String,
    enabled: bool,
) -> bool {
    if prefs.is_none() {
        return false;
    }
    let mut changed = false;
    let id = Id::new(("budget_text", spec.id));
    if !ui.memory(|m| m.has_focus(id)) && text.parse::<u32>().ok() != *prefs {
        *text = prefs.map(|v| v.to_string()).unwrap_or_default();
    }
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Exact MiB")
                .font(theme::sans(12.0))
                .color(color::CALCITE_500),
        );
        let resp = ui.add_enabled(
            enabled,
            TextEdit::singleline(text)
                .id(id)
                .font(theme::mono(12.0))
                .desired_width(96.0),
        );
        let verdict = if text.trim().is_empty() {
            None
        } else {
            Some(parse_budget(text))
        };
        if enabled
            && resp.lost_focus()
            && let Some(Ok(v)) = &verdict
            && *prefs != Some(*v)
        {
            *prefs = Some(*v);
            changed = true;
        }
        if let Some(Err(e)) = &verdict {
            ui.label(
                RichText::new(e)
                    .font(theme::sans(12.0))
                    .color(color::OXIDE_300),
            );
        }
    });
    changed
}

fn zone(painter: &egui::Painter, bar: Rect, scale: f32, from: u32, to: u32, fill: Color32) {
    let x = |v: u32| bar.left() + bar.width() * (v as f32 / scale).clamp(0.0, 1.0);
    if x(to) > x(from) {
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(x(from), bar.top()),
                Pos2::new(x(to), bar.bottom()),
            ),
            CornerRadius::ZERO,
            fill,
        );
    }
}

fn tick(
    painter: &egui::Painter,
    bar: Rect,
    scale: f32,
    v: u32,
    ink: Color32,
    label: &str,
    above: bool,
) {
    let x = bar.left() + bar.width() * (v as f32 / scale).clamp(0.0, 1.0);
    let (y0, y1) = if above {
        (bar.top() - 6.0, bar.bottom())
    } else {
        (bar.top(), bar.bottom() + 6.0)
    };
    painter.line_segment(
        [Pos2::new(x, y0), Pos2::new(x, y1)],
        Stroke::new(2.0_f32, ink),
    );
    let g = painter.layout_no_wrap(label.to_owned(), theme::mono(9.5), ink);
    let gx = (x - g.size().x * 0.5).clamp(bar.left(), (bar.right() - g.size().x).max(bar.left()));
    let gy = if above {
        y0 - g.size().y - 1.0
    } else {
        y1 + 1.0
    };
    painter.galley(Pos2::new(gx, gy), g, ink);
}

fn visualizer(ui: &mut Ui, p: BudgetPreview) {
    let scale = 16384.0_f32.max(p.budget as f32);
    let (outer, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 76.0), Sense::hover());
    let bar = Rect::from_min_size(
        Pos2::new(outer.left() + 8.0, outer.top() + 20.0),
        Vec2::new(outer.width() - 16.0, 36.0),
    );
    let painter = ui.painter();
    painter.rect_filled(bar, CornerRadius::same(4), color::OBSIDIAN_950);
    zone(
        painter,
        bar,
        scale,
        0,
        p.floor,
        color::CALCITE_500.gamma_multiply(0.22),
    );
    zone(
        painter,
        bar,
        scale,
        p.floor,
        p.target,
        color::VES_500.gamma_multiply(0.28),
    );
    zone(
        painter,
        bar,
        scale,
        p.target.max(p.floor),
        p.budget,
        color::MAGMA_400.gamma_multiply(0.34),
    );
    tick(
        painter,
        bar,
        scale,
        p.floor,
        color::CALCITE_300,
        &format!("SERIES_S_FLOOR {}", p.floor),
        true,
    );
    tick(
        painter,
        bar,
        scale,
        p.target,
        color::MAGMA_300,
        &format!("TARGET {}", p.target),
        true,
    );
    tick(
        painter,
        bar,
        scale,
        p.shadow_cap,
        color::QUARTZ_300,
        &format!("80% SHADOW {}", p.shadow_cap),
        false,
    );
    tick(
        painter,
        bar,
        scale,
        p.budget,
        color::VES_300,
        &format!("BUDGET {}", p.budget),
        false,
    );
}

fn mini_stat(ui: &mut Ui, title: &str, value: &str, note: &str, ink: Color32) {
    Frame::new()
        .fill(color::OBSIDIAN_850)
        .stroke(Stroke::new(1.0_f32, color::OBSIDIAN_700))
        .corner_radius(CornerRadius::same(size::R_CONTROL))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            theme::eyebrow(ui, title);
            ui.label(
                RichText::new(value)
                    .font(theme::mono(14.0))
                    .color(ink)
                    .strong(),
            );
            ui.label(
                RichText::new(note)
                    .font(theme::sans(11.0))
                    .color(color::CALCITE_500),
            );
        });
}

fn memory_budgets_card(
    ui: &mut Ui,
    model: &AppModel,
    local: &mut UiLocal,
    draft: &mut SettingsDraft,
    enabled: bool,
) {
    let mut changed = false;
    let vram_max = model
        .gpu
        .ready()
        .map_or(4096, |g| {
            u32::try_from(g.chosen.vram_mb).unwrap_or(u32::MAX)
        })
        .max(4096);
    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        theme::eyebrow(ui, "Memory Budgets");
        theme::heading(ui, 16.0, "VRAM Budgets & Launch Estimate");
        ui.add_space(10.0);
        let card_spec = BudgetSpec {
            id: "card",
            label: "Card VRAM Budget",
            flag: "--card-budget",
            ini_key: "card_budget",
            range: 4096..=vram_max,
            presets: &CARD_PRESETS,
        };
        if budget_control(
            ui,
            &card_spec,
            &mut draft.launch_draft.card_budget_mb,
            &mut draft.draft.card_budget_ini,
            Some(&mut local.budget_text),
            enabled,
        ) {
            changed = true;
        }
        ui.add_space(10.0);
        let card_ini = match draft.draft.card_budget_ini {
            Choice::Known(v) => Some(v),
            _ => None,
        };
        let (effective, _) = effective_budget(draft.launch_draft.card_budget_mb, card_ini);
        ui.label(
            RichText::new("Preview (launcher estimate)")
                .font(theme::sans(11.0))
                .color(color::CALCITE_500)
                .strong(),
        );
        match effective {
            Some(b) => {
                let p = budget_preview(b);
                visualizer(ui, p);
                ui.columns(4, |cols| {
                    mini_stat(
                        &mut cols[0],
                        "Target",
                        &theme::fmt_mib(u64::from(p.target)),
                        &format!("Reserve {} MiB", p.margin),
                        color::MAGMA_300,
                    );
                    mini_stat(
                        &mut cols[1],
                        "80% Shadow Cap",
                        &theme::fmt_mib(u64::from(p.shadow_cap)),
                        "Shadow ceiling",
                        color::QUARTZ_300,
                    );
                    let floor_ink = if b <= 5120 {
                        color::OXIDE_300
                    } else {
                        color::CALCITE_50
                    };
                    mini_stat(
                        &mut cols[2],
                        "SERIES_S_FLOOR",
                        &theme::fmt_mib(u64::from(p.floor)),
                        "Series S memory floor",
                        floor_ink,
                    );
                    let (alias, note) = if p.alias_auto {
                        ("AUTO ON", "10 GiB or less")
                    } else {
                        ("AUTO OFF", "<= 10 GiB auto")
                    };
                    mini_stat(&mut cols[3], "Alias Share", alias, note, color::VES_300);
                });
            }
            None => theme::body(
                ui,
                "Auto: the game picks a budget for your graphics card. Pick a value to preview it.",
            ),
        }
        ui.add_space(16.0);
        let stream_spec = BudgetSpec {
            id: "stream",
            label: "Stream Budget",
            flag: "--stream-budget",
            ini_key: "stream_budget",
            range: 2000..=6000,
            presets: &[],
        };
        if budget_control(
            ui,
            &stream_spec,
            &mut draft.launch_draft.stream_budget_mb,
            &mut draft.draft.stream_budget_ini,
            None,
            enabled,
        ) {
            changed = true;
        }
        ui.add_space(8.0);
        ui.label(
            RichText::new(
                "Budgets are passed to the game as launch flags. The preview above is the launcher's estimate, not the engine's own numbers.",
            )
            .font(theme::sans(11.5))
            .color(color::CALCITE_500),
        );
    });
    if changed {
        bump_rev(draft);
    }
}

fn dev_launch_options_card(
    ui: &mut Ui,
    model: &AppModel,
    draft: &mut SettingsDraft,
    out: &mut Vec<Action>,
    enabled: bool,
) {
    let mut changed = false;
    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        eyebrow_dim(ui, "RECORDING, PROFILER & PREWARM OPTIONS");
        setting_row_timed(
            ui,
            "Launch + Record .veprof by Default",
            TimingBadge::NextLaunch,
            "Starts a timestamped vesuvite-<unix>.veprof capture on launch; you can also start or stop captures live in-game from F10 \u{2192} Performance \u{2192} Profiler.",
            |ui| {
                let mut on = draft.launch_draft.record_veprof;
                if theme::toggle(ui, &mut on, enabled).changed() {
                    draft.launch_draft.record_veprof = on;
                    changed = true;
                }
                theme::dev_pill(ui, Tone::Warm, "CLI: --veprof");
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "GPU & CPU Card Times",
            TimingBadge::NextLaunch,
            "Passes --card-times at launch (locks in-game GPU shader timings on) for per-shader GPU timings, queue-idle starvation, and CPU frame-wait breakdowns.",
            |ui| {
                let mut on = draft.launch_draft.card_times;
                if theme::toggle(ui, &mut on, enabled).changed() {
                    draft.launch_draft.card_times = on;
                    changed = true;
                }
                theme::dev_pill(ui, Tone::Warm, "CLI: --card-times");
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "CPU Sampling Profiler",
            TimingBadge::NextLaunch,
            "Linux only. Passes --cpu-profile at launch to sample which function each busy CPU thread runs (no callers, no waiting time). Samples are saved only into a .veprof capture, so record one too; view results with `vesuvite prof top-cpu <file.veprof>`.",
            |ui| {
                let mut on = draft.launch_draft.cpu_profile;
                if theme::toggle(ui, &mut on, enabled && cfg!(target_os = "linux")).changed() {
                    draft.launch_draft.cpu_profile = on;
                    changed = true;
                }
                theme::dev_pill(ui, Tone::Warm, "CLI: --cpu-profile");
            },
        );
        let output_dir = cli::captures_dir(&model.paths, &model.env, &draft.launch_draft)
            .display()
            .to_string();
        theme::kv_row(ui, ".veprof captures folder", &output_dir, true);
        if let Some(last) = &model.state.last_veprof {
            theme::kv_row(ui, "Last recording", &last.display().to_string(), true);
        }
        ui.horizontal(|ui| {
            let can_play =
                model.title.as_ref().is_some_and(|t| t.can_continue()) && !model.game_running();
            if theme::button(
                ui,
                ButtonKind::Secondary,
                "Launch + Record .veprof",
                Vec2::new(0.0, size::H_MD),
                can_play,
            )
            .clicked()
            {
                out.push(Action::PlayRecording);
            }
            if theme::button(
                ui,
                ButtonKind::Subtle,
                "Open Profiler \u{2192}",
                Vec2::new(0.0, size::H_MD),
                true,
            )
            .clicked()
            {
                out.push(Action::Navigate(Screen::Report));
            }
        });
        divider(ui);
        setting_row_timed(
            ui,
            "Runtime pipeline prewarm",
            TimingBadge::NextLaunch,
            "Choose how much of the recorded pipeline set is prewarmed.",
            |ui| {
                if theme::segmented(
                    ui,
                    &mut draft.launch_draft.pipeline_scope,
                    &pipeline_scope_options(),
                    enabled,
                ) {
                    changed = true;
                }
            },
        );
        if model.env.has_env_override(PIPELINE_SCOPE_ENV_KEY) {
            ui.label(
                RichText::new(PIPELINE_SCOPE_ENV_OVERRIDE_NOTE)
                    .font(theme::sans(11.5))
                    .color(color::MAGMA_300),
            );
        }
        ui.label(
            RichText::new(PIPELINE_SCOPE_NOTE)
                .font(theme::sans(11.5))
                .color(color::CALCITE_500),
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Conservative raster variants",
            TimingBadge::NextLaunch,
            "Adds --conservative-variants when shaders are prepared.",
            |ui| {
                let mut on = draft.launch_draft.conservative_variants;
                if theme::toggle(ui, &mut on, enabled).changed() {
                    draft.launch_draft.conservative_variants = on;
                    changed = true;
                }
            },
        );
        divider(ui);
        setting_row_timed(
            ui,
            "Prepare Worker Jobs",
            TimingBadge::NextLaunch,
            "Worker threads used during shader preparation (--jobs).",
            |ui| {
                let current = draft
                    .launch_draft
                    .prepare_jobs
                    .map_or_else(|| "Auto".to_owned(), |n| n.to_string());
                let preset_strings: Vec<String> =
                    PREPARE_JOB_PRESETS.iter().map(u32::to_string).collect();
                let mut labels: Vec<&str> = vec!["Auto"];
                labels.extend(preset_strings.iter().map(String::as_str));
                let picked = ui
                    .add_enabled_ui(enabled, |ui| {
                        theme::select(ui, "prepare_jobs", &current, &labels)
                    })
                    .inner;
                if enabled && let Some(idx) = picked {
                    let next = if idx == 0 {
                        None
                    } else {
                        Some(PREPARE_JOB_PRESETS[idx - 1])
                    };
                    if draft.launch_draft.prepare_jobs != next {
                        draft.launch_draft.prepare_jobs = next;
                        changed = true;
                    }
                }
            },
        );
    });
    if changed {
        bump_rev(draft);
    }
}

fn env_table(ui: &mut Ui, model: &AppModel, out: &mut Vec<Action>) {
    if model.env.vars.is_empty() {
        theme::body(ui, "No VSV_* environment overrides are active.");
        return;
    }
    for var in &model.env.vars {
        let (rect, resp) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), 26.0), Sense::click());
        let resp = resp
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text("Click to copy the override key");
        let painter = ui.painter();
        if resp.hovered() {
            painter.rect_filled(rect, CornerRadius::same(4), color::OBSIDIAN_750);
        }
        let key = painter.layout_no_wrap(var.key.clone(), theme::mono(11.5), color::CALCITE_50);
        painter.galley(
            Pos2::new(rect.left() + 8.0, rect.center().y - key.size().y * 0.5),
            key,
            color::CALCITE_50,
        );
        let value = var.value.to_string_lossy().into_owned();
        let shown: String = if value.chars().count() > 56 {
            value
                .chars()
                .take(55)
                .chain(std::iter::once('\u{2026}'))
                .collect()
        } else {
            value
        };
        let g = painter.layout_no_wrap(shown, theme::mono(11.5), color::CALCITE_300);
        painter.galley(
            Pos2::new(
                rect.left() + rect.width() * 0.38,
                rect.center().y - g.size().y * 0.5,
            ),
            g,
            color::CALCITE_300,
        );
        let (fg, bg, bd) = theme::tone_colors(provenance_tone(&var.provenance));
        let label =
            painter.layout_no_wrap(var.provenance.label().to_owned(), theme::mono(10.0), fg);
        let pill = Rect::from_center_size(
            Pos2::new(
                rect.right() - 12.0 - (label.size().x + 14.0) * 0.5,
                rect.center().y,
            ),
            Vec2::new(label.size().x + 14.0, 18.0),
        );
        painter.rect_filled(pill, CornerRadius::same(size::R_PILL_SHARP), bg);
        painter.rect_stroke(
            pill,
            CornerRadius::same(size::R_PILL_SHARP),
            Stroke::new(1.0_f32, bd),
            StrokeKind::Inside,
        );
        painter.galley(pill.center() - label.size() * 0.5, label, fg);
        if resp.clicked() {
            out.push(Action::Copy {
                label: "override key".to_owned(),
                text: var.key.clone(),
            });
        }
    }
}

fn store_rows(ui: &mut Ui, model: &AppModel) {
    let Some(cache) = model.cache.ready() else {
        theme::body(ui, "Cache details are not available yet.");
        return;
    };
    let store = cache.active_store.and_then(|i| cache.stores.get(i));
    match store {
        Some(s) => {
            let fingerprint = s
                .header
                .as_ref()
                .map_or_else(|p| format!("{p:?}"), |h| h.fingerprint_hex.clone());
            theme::kv_row(
                ui,
                "v3 Store / StoreFingerprint",
                &format!("VSVPB2\\0 \u{00B7} {fingerprint}"),
                true,
            );
            theme::kv_row(ui, "Store folder", &s.path.display().to_string(), true);
            let r = s.records;
            theme::kv_row(
                ui,
                "Records",
                &format!(
                    "{} pipelines \u{00B7} {} shared \u{00B7} {} aliases \u{00B7} {} epochs \u{00B7} {} valid",
                    r.pipelines, r.shared_blobs, r.aliases, r.epochs, r.valid_records
                ),
                true,
            );
            if r.torn_tail_bytes > 0 {
                theme::kv_row(
                    ui,
                    "Torn tail",
                    &format!("{} bytes", r.torn_tail_bytes),
                    true,
                );
            }
            let lock = match s.locked {
                Some(true) => "Locked (in use)",
                Some(false) => "Unlocked",
                None => "Unknown",
            };
            theme::kv_row(ui, "Lock state", lock, false);
        }
        None => theme::kv_row(ui, "v3 Store / StoreFingerprint", "No store yet", false),
    }
    let uuid = model
        .gpu
        .ready()
        .map(|g| g.chosen.pipeline_cache_uuid_hex.clone());
    if let Some(uuid) = uuid {
        theme::kv_row(ui, "Pipeline cache UUID", &uuid, true);
    }
    let drivers: Vec<String> = cache
        .driver_caches
        .iter()
        .filter(|f| f.kind == DriverCacheKind::PipelineCache)
        .map(|f| format!("{} {}", f.uuid_hex, f.suffixes.join(" ")))
        .collect();
    theme::kv_row(
        ui,
        "Driver cache UUID & suffixes",
        &if drivers.is_empty() {
            "(none)".to_owned()
        } else {
            drivers.join(" | ")
        },
        true,
    );
    if cache.journal.newest_gen.is_some() || !cache.journal.present_gens.is_empty() {
        let newest = cache.journal.newest_gen.as_deref().unwrap_or("(none)");
        theme::kv_row(
            ui,
            "Shader journal",
            &format!("{newest} ({} gen(s))", cache.journal.present_gens.len()),
            true,
        );
    }
    theme::kv_row(ui, ".old folders", &cache.old_dirs.len().to_string(), false);
    if let (Some(stamp), Some(cat)) = (&model.state.prewarm_stamp, cache.catalog)
        && cat.len > stamp.catalog_len
    {
        theme::kv_row(
            ui,
            "Catalog",
            &format!(
                "catalog grew +{} KB since last setup",
                (cat.len - stamp.catalog_len).div_ceil(1024)
            ),
            false,
        );
    }
    if let Some(stamped_engine) = model
        .state
        .prewarm_stamp
        .as_ref()
        .and_then(|s| s.engine.as_ref())
        && stamped_engine.binary_changed_from(&cache.engine)
    {
        theme::kv_row(ui, "Engine binary", ENGINE_BINARY_CHANGED, false);
    }
}

fn dev_diagnostics_card(ui: &mut Ui, model: &AppModel, out: &mut Vec<Action>) {
    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        theme::eyebrow(ui, "Developer Diagnostics");
        theme::heading(ui, 16.0, "Resolved CLI, Environment & Shader Store");
        ui.add_space(10.0);

        ui.horizontal(|ui| {
            theme::eyebrow(ui, "Resolved CLI");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let cli = model.resolved_cli.clone();
                if theme::button(
                    ui,
                    ButtonKind::Subtle,
                    "Copy CLI",
                    Vec2::new(0.0, size::H_SM),
                    cli.is_some(),
                )
                .clicked()
                    && let Some(text) = cli
                {
                    out.push(Action::Copy {
                        label: "Resolved CLI".to_owned(),
                        text,
                    });
                }
            });
        });
        theme::recessed(ui, |ui| {
            ui.set_width(ui.available_width());
            let text = model
                .resolved_cli
                .as_deref()
                .unwrap_or("(select a local title folder to preview the launch command)");
            ui.label(
                RichText::new(text)
                    .font(theme::mono(11.5))
                    .color(color::CALCITE_50),
            );
        });
        divider(ui);

        theme::eyebrow(ui, "VSV_* Environment");
        env_table(ui, model, out);
        divider(ui);
        store_rows(ui, model);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        EngineFingerprint, JournalSnapshot, LauncherState, PlayerSettings, PrewarmStamp,
        Provenance, ShaderReplaceFlavor,
    };
    use crate::ui::fixtures::model_fixture;
    use crate::ui::prewarm::test_support::{assert_no_banned, click, click_last, joined, render};

    const ALL_TABS: [SettingsTab; 5] = [
        SettingsTab::Performance,
        SettingsTab::Display,
        SettingsTab::Controls,
        SettingsTab::Overlay,
        SettingsTab::Advanced,
    ];

    const TRADEMARKS: [&str; 4] = ["Grand Theft", "Rockstar", "GTA", "Vice City"];

    fn dev_model() -> AppModel {
        let mut m = model_fixture();
        m.state = LauncherState {
            developer_mode: true,
            ..m.state.clone()
        };
        m
    }

    fn tab(t: SettingsTab) -> UiLocal {
        UiLocal {
            settings_tab: t,
            ..UiLocal::default()
        }
    }

    fn assert_no_trademarks(texts: &[String], ctx: &str) {
        let all = joined(texts);
        for tm in TRADEMARKS {
            assert!(!all.contains(tm), "{ctx}: trademark {tm:?} leaked in:\n{all}");
        }
    }

    #[test]
    fn ensure_draft_once_and_dirty_detection() {
        let m = model_fixture();
        let mut local = UiLocal::default();
        ensure_draft(&m, &mut local);
        let d = local.settings_draft.as_mut().unwrap();
        assert!(!d.dirty());
        d.draft.frame_rate = Choice::Known(FrameCap::Fps60);
        assert!(d.dirty());
        ensure_draft(&m, &mut local);
        assert!(local.settings_draft.as_ref().unwrap().dirty());

        let mut pending = model_fixture();
        pending.settings = Probe::Pending;
        let mut local = UiLocal::default();
        ensure_draft(&pending, &mut local);
        assert!(local.settings_draft.is_none());
    }

    #[test]
    fn effective_budget_precedence() {
        assert_eq!(
            effective_budget(Some(8192), Some(6144)),
            (Some(8192), Provenance::Cli)
        );
        assert_eq!(
            effective_budget(None, Some(6144)),
            (Some(6144), Provenance::Ini)
        );
        assert_eq!(effective_budget(None, None), (None, Provenance::Default));
    }

    #[test]
    fn budget_preview_formulas() {
        let p = budget_preview(12288);
        assert_eq!(
            p,
            BudgetPreview {
                budget: 12288,
                margin: 1536,
                target: 10752,
                shadow_cap: 9830,
                floor: 3977,
                alias_auto: false,
            }
        );
        let small = budget_preview(1024);
        assert_eq!((small.margin, small.target), (256, 768));
        assert!(budget_preview(10240).alias_auto);
        assert!(!budget_preview(10241).alias_auto);
    }

    #[test]
    fn upscaler_mode_labels_are_title_case() {
        assert_eq!(
            upscaler_mode_label(UpscalerMode::UltraQuality),
            "Ultra Quality"
        );
        assert_eq!(upscaler_mode_label(UpscalerMode::Native), "Native");
    }

    #[test]
    fn fmt_size_units() {
        assert_eq!(fmt_size(1_500_000_000), "1.4 GB");
        assert_eq!(fmt_size(5 * 1024 * 1024), "5 MB");
        assert_eq!(fmt_size(2048), "2 KB");
        assert_eq!(fmt_size(12), "12 B");
    }

    #[test]
    fn player_mode_all_tabs_zero_banned_or_trademarks_even_with_custom_vesuvite_secret() {
        let secret = "VSV_SECRET";
        let poisoned = PlayerSettings {
            console: Choice::Other(secret.to_owned()),
            frame_rate: Choice::Other(secret.to_owned()),
            loading_fps_cap: Choice::Other(secret.to_owned()),
            sync_interval: Choice::Other(secret.to_owned()),
            upscaler: Choice::Other(secret.to_owned()),
            display_mode: Choice::Other(secret.to_owned()),
            resolution: Choice::Other(secret.to_owned()),
            language: Choice::Other(secret.to_owned()),
            controls: Choice::Other(secret.to_owned()),
            hud: Choice::Other(secret.to_owned()),
            panel_corner: Choice::Other(secret.to_owned()),
            nvapi_cvv: Choice::Other(secret.to_owned()),
            keep_graphics_pipelines: Choice::Other(secret.to_owned()),
            ..PlayerSettings::default()
        };

        for t in ALL_TABS {
            let mut m = model_fixture();
            m.settings = Probe::Ready(poisoned.clone());
            let (texts, _) = render(&m, &mut tab(t), show);
            assert_no_banned(&texts, &format!("player settings {t:?}"));
            assert_no_trademarks(&texts, &format!("player settings {t:?}"));
            let all = joined(&texts);
            assert!(!all.contains(secret), "{t:?} leaked raw Choice::Other");
            assert!(
                all.contains("Custom value"),
                "{t:?} should render 'Custom value' in Player Mode"
            );
            assert!(!all.contains("Memory Budgets"), "{t:?} leaked dev content");
        }

        for t in ALL_TABS {
            let mut m = dev_model();
            m.settings = Probe::Ready(poisoned.clone());
            let (texts, _) = render(&m, &mut tab(t), show);
            let all = joined(&texts);
            assert!(
                all.contains("Custom (VSV_SECRET)"),
                "{t:?} should render 'Custom (VSV_SECRET)' in Dev Mode"
            );
        }
    }

    #[test]
    fn display_mode_copy_has_no_hdr_claim_and_language_has_auto_system() {
        let m = model_fixture();
        let mut local = tab(SettingsTab::Display);
        let (texts, _) = render(&m, &mut local, show);
        let all = joined(&texts);
        assert!(all.contains("Windowed or Borderless Fullscreen for smooth Alt+Tab."));
        assert!(!all.contains("HDR"), "Display Mode must not make false HDR claim");
        assert!(all.contains("Auto (System)"));
        assert!(all.contains("Deutsch"));

        let _ = click(&m, &mut local, show, "Deutsch");
        assert_eq!(
            local.settings_draft.as_ref().unwrap().draft.language,
            Choice::Known("de".to_owned())
        );
        assert!(local.settings_draft.as_ref().unwrap().draft_rev > 0);
        let rev_after_de = local.settings_draft.as_ref().unwrap().draft_rev;

        let _ = click(&m, &mut local, show, "Auto (System)");
        assert_eq!(
            local.settings_draft.as_ref().unwrap().draft.language,
            Choice::Default
        );
        assert!(local.settings_draft.as_ref().unwrap().draft_rev > rev_after_de);
    }

    #[test]
    fn overlay_tab_allows_default_performance_overlay() {
        let mut m = model_fixture();
        m.settings = Probe::Ready(PlayerSettings {
            hud: Choice::Known(HudMode::Detailed),
            ..PlayerSettings::default()
        });
        let mut local = tab(SettingsTab::Overlay);
        let (texts, _) = render(&m, &mut local, show);
        let all = joined(&texts);
        assert!(all.contains("Performance Overlay"));
        assert!(all.contains("Default"));
        assert!(all.contains("Compact"));
        assert!(all.contains("Detailed"));
        let _ = click(&m, &mut local, show, "Default");
        assert_eq!(
            local.settings_draft.as_ref().unwrap().draft.hud,
            Choice::Default
        );
        assert!(local.settings_draft.as_ref().unwrap().draft_rev > 0);
    }

    #[test]
    fn performance_tab_has_loading_fps_cap_next_to_frame_rate_and_unified_console_draft() {
        let m = model_fixture();
        let mut local = tab(SettingsTab::Performance);
        let (texts, _) = render(&m, &mut local, show);
        let all = joined(&texts);
        let frame_idx = all.find("Frame Rate Cap").expect("missing Frame Rate Cap");
        let loading_idx = all
            .find("Loading / Menu FPS Cap")
            .expect("missing Loading / Menu FPS Cap");
        let sync_idx = all
            .find("V-Sync / Sync Interval")
            .expect("missing V-Sync / Sync Interval");
        assert!(
            frame_idx < loading_idx && loading_idx < sync_idx,
            "Loading / Menu FPS Cap must appear immediately after Frame Rate Cap"
        );
        assert!(all.contains("Default (60)"));
        assert!(all.contains("Uncapped"));
        assert!(all.contains("Xbox Series X"));
        assert!(all.contains("Xbox Series S"));
        assert!(all.contains("Live in-game"));
        assert!(all.contains("Frame reset"));
        assert!(all.contains("Next launch"));

        let actions = click(&m, &mut local, show, "Xbox Series S");
        assert!(
            actions.is_empty(),
            "Settings Console Profile must mutate SettingsDraft instead of emitting SetConsole"
        );
        let d = local.settings_draft.as_ref().unwrap();
        assert_eq!(d.draft.console, Choice::Known(ConsoleProfile::SeriesS));
        assert_eq!(d.draft_rev, 1);
        assert!(d.dirty());
    }

    #[test]
    fn controls_tab_has_input_rows_and_in_game_bindings_note() {
        let m = model_fixture();
        let (texts, _) = render(&m, &mut tab(SettingsTab::Controls), show);
        let all = joined(&texts);
        for needle in [
            "Input Mode",
            "Button Prompts",
            "DualSense Adaptive Triggers",
            "First-Person View",
            "controls.ini",
            "F10 \u{2192} Controls",
        ] {
            assert!(all.contains(needle), "missing {needle:?}");
        }
    }

    #[test]
    fn scoped_reset_and_reset_all_emit_expected_actions() {
        let m = model_fixture();
        let mut local = tab(SettingsTab::Performance);
        let actions = click(&m, &mut local, show, "Reset Performance to Defaults");
        assert_eq!(
            actions,
            vec![Action::ResetSettingsCategory(SettingsTab::Performance)]
        );

        let mut local = tab(SettingsTab::Display);
        let _ = click(&m, &mut local, show, "Reset All to Defaults");
        assert_eq!(local.confirm, Some(ConfirmKind::ResetAllSettings));
    }

    #[test]
    fn dirty_draft_shows_footer_and_save_emits() {
        let m = model_fixture();
        let mut local = tab(SettingsTab::Performance);
        ensure_draft(&m, &mut local);
        local.settings_draft.as_mut().unwrap().draft.frame_rate = Choice::Known(FrameCap::Fps60);
        let (texts, _) = render(&m, &mut local, show);
        assert!(joined(&texts).contains("Unsaved changes"));
        let actions = click(&m, &mut local, show, "Save Changes");
        assert!(matches!(
            actions.as_slice(),
            [Action::SaveSettings(d)] if d.draft.frame_rate == Choice::Known(FrameCap::Fps60)
        ));
        let _ = click(&m, &mut local, show, "Discard");
        assert!(local.settings_draft.is_none());
    }

    #[test]
    fn game_running_shows_top_banner() {
        let mut m = model_fixture();
        m.game = crate::model::GameState::Running {
            pid: 1,
            started: std::time::Instant::now(),
            veprof: None,
        };
        let (texts, _) = render(&m, &mut tab(SettingsTab::Performance), show);
        assert!(joined(&texts).contains(RUNNING_NOTICE));
    }

    #[test]
    fn settings_disk_uncertain_shows_retry_reload_banner_and_disables_controls() {
        let mut m = model_fixture();
        m.settings_disk_uncertain = true;
        let mut local = tab(SettingsTab::Performance);
        ensure_draft(&m, &mut local);
        local.settings_draft.as_mut().unwrap().draft.frame_rate = Choice::Known(FrameCap::Fps60);
        let (texts, _) = render(&m, &mut local, show);
        let all = joined(&texts);
        assert!(all.contains("Retry Reload"));

        let actions = click(&m, &mut local, show, "Retry Reload");
        assert_eq!(actions, vec![Action::RetryReloadSettings]);

        let actions = click(&m, &mut local, show, "Save Changes");
        assert!(actions.is_empty(), "Save must be disabled when uncertain");

        let actions = click(&m, &mut local, show, "Reset Performance to Defaults");
        assert!(actions.is_empty(), "Reset Category must be disabled when uncertain");

        let _ = click(&m, &mut local, show, "Reset All to Defaults");
        assert!(local.confirm.is_none(), "Reset All must be disabled when uncertain");

        let _ = click(&m, &mut local, show, "Xbox Series S");
        assert_eq!(
            local.settings_draft.as_ref().unwrap().draft.console,
            Choice::Default
        );
        assert_eq!(local.settings_draft.as_ref().unwrap().draft_rev, 0);
    }

    #[test]
    fn dev_engine_binary_changed_row_renders_when_compat_matches_but_exe_differs() {
        let mut m = dev_model();
        let stamped = EngineFingerprint::test_fixture("build-a", ShaderReplaceFlavor::Standard);
        let live = EngineFingerprint::test_fixture("build-b", ShaderReplaceFlavor::Standard);
        assert!(!stamped.same_cache_compat(&live));
        assert!(!stamped.same_executable(&live));
        assert!(stamped.binary_changed_from(&live));
        if let Probe::Ready(cache) = &mut m.cache {
            cache.engine = live;
            cache.journal = JournalSnapshot {
                newest_gen: Some("0123456789abcdef0123456789abcdef".to_owned()),
                present_gens: vec!["0123456789abcdef0123456789abcdef".to_owned()],
            };
        }
        m.state.prewarm_stamp = Some(PrewarmStamp {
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
        let (texts, _) = render(&m, &mut tab(SettingsTab::Advanced), show);
        let all = joined(&texts);
        assert!(all.contains("Engine binary"));
        assert!(all.contains(ENGINE_BINARY_CHANGED));
        assert!(all.contains("Shader journal"));
    }

    #[test]
    fn dev_mode_reveals_budgets_cli_env_and_store() {
        let mut m = dev_model();
        m.env.set("VSV_VK_FOO", "1", Provenance::Env);
        m.state.launch.card_budget_mb = Some(12288);
        m.state.prewarm_stamp = Some(PrewarmStamp {
            pipeline_cache_uuid_hex: String::new(),
            driver_info: String::new(),
            env_fingerprint: String::new(),
            catalog_len: 100,
            catalog_modified_unix: 0,
            finished_unix: 0,
            pipelines_dir: "/x".into(),
            v3_store_dir: None,
            v3_store_identity: None,
            engine: Some(EngineFingerprint::test_fixture(
                "ui-fixture",
                ShaderReplaceFlavor::Standard,
            )),
            shader_gen: None,
            scope: None,
        });
        let mut local = tab(SettingsTab::Advanced);
        let (texts, _) = render(&m, &mut local, show);
        let all = joined(&texts);
        for needle in [
            "Card VRAM Budget",
            "CLI: --card-budget",
            "12,288 MiB",
            "Preview (launcher estimate)",
            "TARGET 10752",
            "Stream Budget",
            "Resolved CLI",
            "vesuvite run /mnt/nvme/scarlett-title/game_scarlett_master.exe --execute",
            "Copy CLI",
            "Launch + Record .veprof",
            "CLI: --card-times",
            "CLI: --cpu-profile",
            "vesuvite prof top-cpu",
            "Open Profiler",
            "Runtime pipeline prewarm",
            "Default",
            "Full corpus",
            "Bounded",
            PIPELINE_SCOPE_NOTE,
            "Conservative raster variants",
            "Prepare Worker Jobs",
            "VSV_VK_FOO",
            "ENV",
            "StoreFingerprint",
            "VSVPB2",
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "128 pipelines",
            "Unlocked",
            ".old folders",
            "Pipeline cache UUID",
            "catalog grew +",
        ] {
            assert!(all.contains(needle), "missing {needle:?} in:\n{all}");
        }
        assert!(!all.contains("Prepare has no corpus mode"));
        assert!(!all.contains(PIPELINE_SCOPE_ENV_OVERRIDE_NOTE));
        assert!(!all.contains(ENGINE_BINARY_CHANGED));
        assert!(!all.contains("VSV_CARD_BUDGET"));
        assert!(!all.contains("VSV_STREAM_BUDGET"));
        assert!(!all.contains("session.veprof"));
        let expected_captures = cli::captures_dir(&m.paths, &m.env, &m.state.launch)
            .display()
            .to_string();
        assert!(all.contains(".veprof captures folder"));
        assert!(all.contains(&expected_captures), "missing {expected_captures:?} in:\n{all}");
    }

    #[test]
    fn dev_actions_emit_and_bump_draft_rev() {
        let mut m = dev_model();
        m.env.set("VSV_VK_FOO", "1", Provenance::Env);
        let mut local = tab(SettingsTab::Advanced);
        assert_eq!(
            click(&m, &mut local, show, "Copy CLI"),
            vec![Action::Copy {
                label: "Resolved CLI".to_owned(),
                text: m.resolved_cli.clone().unwrap(),
            }]
        );
        assert_eq!(
            click(&m, &mut local, show, "Launch + Record .veprof"),
            vec![Action::PlayRecording]
        );
        assert_eq!(
            click(&m, &mut local, show, "Open Profiler"),
            vec![Action::Navigate(Screen::Report)]
        );
        assert_eq!(
            click(&m, &mut local, show, "VSV_VK_FOO"),
            vec![Action::Copy {
                label: "override key".to_owned(),
                text: "VSV_VK_FOO".to_owned(),
            }]
        );
        let _ = click(&m, &mut local, show, "Full corpus");
        let d = local.settings_draft.as_ref().unwrap();
        assert_eq!(d.launch_draft.pipeline_scope, PipelineScope::Full);
        assert!(d.dirty());
        assert!(d.draft_rev > 0);
    }

    fn scope_model(current: PipelineScope) -> AppModel {
        let mut m = dev_model();
        m.state.launch.pipeline_scope = current;
        m
    }

    fn scope_texts(texts: &[String]) -> Vec<String> {
        let mut shown: Vec<&str> = PipelineScope::ALL.iter().map(|s| s.label()).collect();
        shown.extend([PIPELINE_SCOPE_NOTE, PIPELINE_SCOPE_ENV_OVERRIDE_NOTE]);
        texts
            .iter()
            .filter(|t| shown.contains(&t.as_str()))
            .cloned()
            .collect()
    }

    #[test]
    fn pipeline_scope_buttons_emit_each_scope() {
        for target in PipelineScope::ALL {
            let current = if target == PipelineScope::Default {
                PipelineScope::Full
            } else {
                PipelineScope::Default
            };
            let m = scope_model(current);
            let mut local = tab(SettingsTab::Advanced);
            let _ = click_last(&m, &mut local, show, target.label());
            let d = local.settings_draft.as_ref().unwrap();
            assert_eq!(d.launch_draft.pipeline_scope, target, "click {}", target.label());
            assert_eq!(d.launch_loaded.pipeline_scope, current);
            assert!(d.dirty());
        }
    }

    #[test]
    fn pipeline_scope_selected_button_does_not_dirty_draft() {
        let m = scope_model(PipelineScope::Bounded);
        let mut local = tab(SettingsTab::Advanced);
        let _ = click_last(&m, &mut local, show, "Bounded");
        assert!(!local.settings_draft.as_ref().is_some_and(|d| d.dirty()));
    }

    #[test]
    fn pipeline_scope_note_renders_without_stale_corpus_text() {
        let m = scope_model(PipelineScope::Default);
        let (texts, _) = render(&m, &mut tab(SettingsTab::Advanced), show);
        let all = joined(&texts);
        assert!(all.contains(PIPELINE_SCOPE_NOTE), "missing note in:\n{all}");
        assert!(!all.contains("Prepare has no corpus mode"));
        for scope in PipelineScope::ALL {
            assert!(texts.iter().any(|t| t == scope.label()), "missing {}", scope.label());
        }
    }

    #[test]
    fn pipeline_scope_env_override_hint_requires_env_provenance() {
        let hint = |m: &AppModel| {
            let (texts, _) = render(m, &mut tab(SettingsTab::Advanced), show);
            texts.iter().any(|t| t == PIPELINE_SCOPE_ENV_OVERRIDE_NOTE)
        };
        let mut m = scope_model(PipelineScope::Default);
        assert!(!hint(&m));
        m.env.set(PIPELINE_SCOPE_ENV_KEY, "0", Provenance::Launcher);
        assert!(!hint(&m));
        m.env.set(PIPELINE_SCOPE_ENV_KEY, "0", Provenance::Env);
        assert!(hint(&m));
    }

    #[test]
    fn pipeline_scope_player_strings_pass_banlist_with_env_override() {
        let mut m = scope_model(PipelineScope::Full);
        m.env.set(PIPELINE_SCOPE_ENV_KEY, "0", Provenance::Env);
        let (texts, _) = render(&m, &mut tab(SettingsTab::Advanced), show);
        let shown = scope_texts(&texts);
        for needle in [PIPELINE_SCOPE_NOTE, PIPELINE_SCOPE_ENV_OVERRIDE_NOTE, "Full corpus", "Bounded"] {
            assert!(shown.iter().any(|t| t == needle), "missing {needle:?} in {shown:?}");
        }
        assert_no_banned(&shown, "settings pipeline scope");
        let subtitle = "Choose how much of the recorded pipeline set is prewarmed.";
        assert!(joined(&texts).contains(subtitle));
        assert_no_banned(&[subtitle.to_owned()], "settings pipeline scope subtitle");
    }

    #[test]
    fn immediate_actions_card_change_folder_and_open_folders() {
        let m = model_fixture();
        let mut local = tab(SettingsTab::Advanced);
        let (texts, _) = render(&m, &mut local, show);
        let all = joined(&texts);
        assert!(all.contains("IMMEDIATE ACTIONS & ENVIRONMENT"));
        assert!(all.contains("Applies immediately"));
        assert_eq!(
            click(&m, &mut local, show, "Change Game Folder"),
            vec![Action::Navigate(Screen::Setup)]
        );
        assert_eq!(
            click(&m, &mut local, show, "Change Cache Folder"),
            vec![Action::PickCacheDir]
        );

        let mut busy_m = model_fixture();
        busy_m.pending_settings_saves = 1;
        let actions = click(&busy_m, &mut tab(SettingsTab::Advanced), show, "Change Game Folder");
        assert!(actions.is_empty(), "Change Game Folder must be disabled while saving");
    }

    #[test]
    fn launch_prefs_action_keeps_graphics_unchanged() {
        let m = model_fixture();
        let prefs = LaunchPrefs {
            conservative_variants: true,
            ..LaunchPrefs::default()
        };
        let Action::SaveSettings(d) = launch_prefs_action(&m, prefs) else {
            panic!("expected SaveSettings");
        };
        assert_eq!(d.loaded, d.draft);
        assert!(d.dirty());
        assert!(d.launch_draft.conservative_variants);
    }

    #[test]
    fn pending_settings_probe_renders_without_panic() {
        let mut m = model_fixture();
        m.settings = Probe::Pending;
        for t in ALL_TABS {
            let _ = render(&m, &mut tab(t), show);
        }
        m.settings = Probe::Failed("denied".to_owned());
        for t in ALL_TABS {
            let (texts, _) = render(&m, &mut tab(t), show);
            assert_no_banned(&texts, "failed settings");
        }
    }
}
