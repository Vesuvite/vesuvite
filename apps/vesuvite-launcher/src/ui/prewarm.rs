use std::collections::VecDeque;
use std::time::Duration;

use egui::{Align, Frame, Layout, Margin, RichText, ScrollArea, Stroke, Vec2};

use crate::model::{
    Action, AppModel, CacheReadiness, CacheReport, ConfirmKind, LogLevel, LogLine, PhaseProgress,
    PrewarmJob, PrewarmPhase, PrewarmProgress, PrewarmSummary, Screen, SettingsTab, SetupReason,
    Tone, UiLocal,
};
use crate::theme::{self, ButtonKind, color, size};
use crate::ui::settings;

const TITLE_RUNNING: &str = "Preparing Shaders for Smooth Gameplay";
const TITLE_IDLE: &str = "Prepare Shaders for Smooth Gameplay";
const TITLE_DONE: &str = "Shaders Ready for Smooth Gameplay";
const TITLE_FAILED: &str = "Shader setup did not finish";
const SUBTITLE: &str =
    "One-time setup so your game runs without stutter. Future launches start instantly.";
const FOOTNOTE: &str = "You can keep using your PC while this finishes. Vesuvite will remember these shaders for future launches.";
const FAILED_BODY: &str =
    "Some shaders could not be prepared. You can still play; the game prepares them as needed.";
const INCOMPLETE_COPY: &str =
    "Your last shader setup was interrupted. Resume to finish the remaining shaders.";
const INCOMPLETE_RESTART_COPY: &str = "Your last shader setup was interrupted and its compiled shaders were not saved. Setup will start over.";
const INCOMPLETE_NO_COUNT_COPY: &str = "Setup was interrupted before it finished.";
const EMPTY_COPY: &str = "Shaders will be prepared automatically after your first launch.";
const DRIVER_COPY: &str =
    "Your graphics driver changed, so shaders need a quick one-time refresh for smooth gameplay.";
const ENGINE_COPY: &str =
    "Vesuvite was updated, so shaders need a quick refresh for smooth gameplay.";
const LOG_TAIL_LINES: usize = 200;

pub fn show(ui: &mut egui::Ui, model: &AppModel, local: &mut UiLocal, out: &mut Vec<Action>) {
    crate::ui::column(ui, size::SETUP_CARD_W, |ui| {
        setup_card(ui, model, out);
        ui.add_space(16.0);
        compiler_details(ui, model, local, out);
    });
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Readout {
    pub percent: Option<u8>,
    pub status: Option<&'static str>,
    pub phase: &'static str,
}

pub fn phase_subtitle(p: &PrewarmProgress) -> &'static str {
    if p.current == Some(PrewarmPhase::ResolveShaders) {
        return "Preparing shaders\u{2026}";
    }
    if !p.scheduled {
        return "Getting ready\u{2026}";
    }
    match p.current {
        None | Some(PrewarmPhase::Loading) => "Getting ready\u{2026}",
        Some(PrewarmPhase::ResolveShaders) => "Preparing shaders\u{2026}",
        Some(PrewarmPhase::Compute) => "Compiling compute shaders\u{2026}",
        Some(PrewarmPhase::PreRast | PrewarmPhase::Frag | PrewarmPhase::DrawnMonolithic) => {
            "Compiling graphics shaders\u{2026}"
        }
        Some(PrewarmPhase::Finishing) => "Saving shaders\u{2026}",
    }
}

fn finished_is_stale(model: &AppModel) -> bool {
    matches!(model.prewarm, PrewarmJob::Finished { .. })
        && model.cache.ready().is_some_and(|c| {
            matches!(
                c.readiness,
                CacheReadiness::NeedsSetup { .. } | CacheReadiness::DriverChanged { .. }
            )
        })
}

pub fn readout(model: &AppModel) -> Readout {
    match &model.prewarm {
        PrewarmJob::Idle => Readout {
            percent: None,
            status: None,
            phase: "",
        },
        PrewarmJob::Finished { .. } if finished_is_stale(model) => Readout {
            percent: None,
            status: None,
            phase: "",
        },
        PrewarmJob::Running { progress, .. } => Readout {
            percent: progress.percent(),
            status: None,
            phase: phase_subtitle(progress),
        },
        PrewarmJob::Paused { progress, .. } => Readout {
            percent: progress.percent(),
            status: Some("Paused"),
            phase: "Setup paused",
        },
        PrewarmJob::Finished { .. } => Readout {
            percent: Some(100),
            status: Some("Complete \u{2014} ready to play"),
            phase: "All shaders ready",
        },
        PrewarmJob::Failed { .. } => Readout {
            percent: None,
            status: Some("Stopped"),
            phase: "Setup did not finish",
        },
    }
}

pub const CANCEL_CHECKING_TOAST: &str =
    "Shader setup paused \u{2014} checking saved shader progress.";

pub fn cancel_toast(v3_store: bool) -> &'static str {
    if v3_store {
        "Shader setup paused \u{2014} already compiled shaders are saved."
    } else {
        "Shader setup stopped \u{2014} it will start over next time."
    }
}

pub fn fmt_elapsed(d: Duration) -> String {
    let secs = d.as_secs();
    let (h, m, s) = (secs / 3600, (secs % 3600) / 60, secs % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

fn progress_of(model: &AppModel) -> Option<&PrewarmProgress> {
    match &model.prewarm {
        PrewarmJob::Running { progress, .. } | PrewarmJob::Paused { progress, .. } => {
            Some(progress)
        }
        _ => None,
    }
}

fn summary_of(model: &AppModel) -> Option<&PrewarmSummary> {
    match &model.prewarm {
        PrewarmJob::Finished { summary } => Some(summary),
        PrewarmJob::Failed { summary, .. } => summary.as_ref(),
        _ => None,
    }
}

fn summary_totals(s: &PrewarmSummary, finished: bool) -> (u64, u64) {
    let groups = [&s.compute, &s.pre_rast, &s.frag, &s.drawn];
    let total: u64 = groups.iter().map(|g| g.total).sum();
    if finished && s.failed == 0 {
        return (total, total);
    }
    let succeeded: u64 = groups
        .iter()
        .map(|g| {
            g.compiled
                .saturating_add(g.aliased)
                .saturating_add(g.skipped)
                .min(g.total)
        })
        .sum();
    (succeeded.min(total.saturating_sub(s.failed)), total)
}

fn totals(model: &AppModel) -> (u64, u64) {
    if let Some(p) = progress_of(model) {
        return p.active_totals();
    }
    let finished = matches!(model.prewarm, PrewarmJob::Finished { .. });
    summary_of(model).map_or((0, 0), |s| summary_totals(s, finished))
}

fn cache_report(model: &AppModel) -> Option<&CacheReport> {
    model.cache.ready()
}

fn readiness(model: &AppModel) -> Option<&CacheReadiness> {
    cache_report(model).map(|c| &c.readiness)
}

fn can_start(model: &AppModel) -> bool {
    model.title.as_ref().is_some_and(|t| t.can_continue()) && !model.game_running()
}

fn action_button(
    ui: &mut egui::Ui,
    kind: ButtonKind,
    label: &str,
    width: f32,
    enabled: bool,
) -> bool {
    let height = if kind == ButtonKind::Primary {
        size::H_LG
    } else {
        size::H_MD
    };
    theme::button(ui, kind, label, Vec2::new(width, height), enabled).clicked()
}

fn setup_card(ui: &mut egui::Ui, model: &AppModel, out: &mut Vec<Action>) {
    let stale = finished_is_stale(model);
    let border = match &model.prewarm {
        PrewarmJob::Finished { .. } if !stale => Some(Tone::Warm),
        PrewarmJob::Failed { .. } => Some(Tone::Error),
        _ => None,
    };
    let inner = ui.available_width() - f32::from(size::CARD_PAD_LG) * 2.0 - 2.0;
    theme::card(ui, border, true, |ui| {
        ui.set_width(inner);
        match &model.prewarm {
            PrewarmJob::Idle => idle_card(ui, model, out),
            PrewarmJob::Running { progress, .. } => running_card(ui, model, progress, out),
            PrewarmJob::Paused { progress, v3_store } => {
                paused_card(ui, model, progress, *v3_store, out);
            }
            PrewarmJob::Finished { .. } if stale => idle_card(ui, model, out),
            PrewarmJob::Finished { .. } => finished_card(ui, model, out),
            PrewarmJob::Failed { exit, .. } => {
                let _ = exit;
                failed_card(ui, model, out);
            }
        }
    });
}

fn header(ui: &mut egui::Ui, tone: Tone, badge: &str, title: &str, subtitle: &str) {
    theme::dev_pill(ui, tone, badge);
    ui.add_space(14.0);
    theme::heading(ui, 28.0, title);
    if !subtitle.is_empty() {
        ui.add_space(4.0);
        theme::body(ui, subtitle);
    }
    ui.add_space(16.0);
}

fn readout_row(ui: &mut egui::Ui, model: &AppModel) {
    let readout = readout(model);
    ui.horizontal(|ui| {
        let big = readout
            .percent
            .map_or_else(|| "\u{2014}".to_owned(), |p| format!("{p}%"));
        ui.label(
            RichText::new(big)
                .font(theme::mono(28.0))
                .color(color::CALCITE_50)
                .strong(),
        );
        if let Some(status) = readout.status {
            ui.label(
                RichText::new(format!("\u{00B7} {status}"))
                    .font(theme::sans(15.0))
                    .color(color::VES_300),
            );
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(readout.phase)
                    .font(theme::sans(13.0))
                    .color(color::CALCITE_300),
            );
        });
    });
    ui.add_space(6.0);
}

fn idle_card(ui: &mut egui::Ui, model: &AppModel, out: &mut Vec<Action>) {
    match readiness(model) {
        Some(CacheReadiness::NoCatalog) => {
            header(ui, Tone::Info, "ONE-TIME SHADER SETUP", TITLE_IDLE, "");
            theme::body(ui, EMPTY_COPY);
            ui.add_space(24.0);
            if action_button(
                ui,
                ButtonKind::Primary,
                "Return to Home \u{2192}",
                220.0,
                true,
            ) {
                out.push(Action::Navigate(Screen::Home));
            }
        }
        Some(CacheReadiness::DriverChanged { .. }) => {
            header(ui, Tone::Warning, "DRIVER UPDATED", TITLE_IDLE, DRIVER_COPY);
            if action_button(
                ui,
                ButtonKind::Primary,
                "Prepare Shaders Now",
                240.0,
                can_start(model),
            ) {
                out.push(Action::StartPrewarm);
            }
        }
        Some(CacheReadiness::NeedsSetup {
            reason: SetupReason::EngineUpdated,
        }) => {
            header(
                ui,
                Tone::Warning,
                "UPDATE INSTALLED",
                TITLE_IDLE,
                ENGINE_COPY,
            );
            if action_button(
                ui,
                ButtonKind::Primary,
                "Refresh Shaders Now",
                240.0,
                can_start(model),
            ) {
                out.push(Action::StartPrewarm);
            }
        }
        Some(CacheReadiness::NeedsSetup {
            reason: SetupReason::Incomplete { progress },
        }) => {
            let resumable = v3_store_saved(model);
            let (copy, label) = if resumable {
                (INCOMPLETE_COPY, "Resume Setup")
            } else {
                (INCOMPLETE_RESTART_COPY, "Restart Setup")
            };
            header(ui, Tone::Warning, "SETUP PAUSED", TITLE_IDLE, copy);
            if resumable {
                theme::body(ui, &incomplete_progress_copy(*progress));
            }
            ui.add_space(24.0);
            ui.horizontal(|ui| {
                if action_button(
                    ui,
                    ButtonKind::Primary,
                    label,
                    240.0,
                    can_start(model),
                ) {
                    out.push(Action::StartPrewarm);
                }
                if action_button(
                    ui,
                    ButtonKind::Subtle,
                    "Return to Home \u{2192}",
                    180.0,
                    true,
                ) {
                    out.push(Action::Navigate(Screen::Home));
                }
            });
        }
        _ => {
            header(
                ui,
                Tone::Info,
                "ONE-TIME SHADER SETUP",
                TITLE_IDLE,
                SUBTITLE,
            );
            ui.horizontal(|ui| {
                if action_button(
                    ui,
                    ButtonKind::Primary,
                    "Start Shader Setup",
                    240.0,
                    can_start(model),
                ) {
                    out.push(Action::StartPrewarm);
                }
                if action_button(
                    ui,
                    ButtonKind::Subtle,
                    "Return to Home \u{2192}",
                    180.0,
                    true,
                ) {
                    out.push(Action::Navigate(Screen::Home));
                }
            });
        }
    }
}

pub(crate) fn v3_store_saved(model: &AppModel) -> bool {
    if crate::app::prefer_v3_mode(model) == Some(false) {
        return false;
    }
    let Some(report) = cache_report(model) else {
        return false;
    };
    let Some(cat) = report.catalog else {
        return false;
    };
    let gpu_uuid = model
        .gpu
        .ready()
        .map(|g| g.chosen.pipeline_cache_uuid_hex.as_str());
    let env_fp = model.env.fingerprint();
    let matching_attempt = model.state.prewarm_attempt.as_ref().filter(|a| {
        crate::cache_probe::attempt_matches(
            a,
            &report.pipelines_dir,
            &env_fp,
            cat.len,
            cat.modified_unix,
            gpu_uuid,
        )
    });
    let store = if let Some(attempt) = matching_attempt {
        let Some(attempt_dir) = attempt.v3_store_dir.as_deref() else {
            return false;
        };
        report
            .stores
            .iter()
            .find(|s| crate::cache_probe::store_matches_dir(s, attempt_dir))
    } else if model.state.prewarm_attempt.is_some() {
        return false;
    } else {
        report.active_store.and_then(|i| report.stores.get(i))
    };
    let Some(store) = store else {
        return false;
    };
    if store.header.is_err() || store.records.pipelines == 0 {
        return false;
    }
    let Some(idx) = store.idx else {
        return false;
    };
    if idx.modified_unix < cat.modified_unix {
        return false;
    }
    true
}

fn incomplete_progress_copy(progress: Option<(u64, u64)>) -> String {
    match progress {
        Some((done, total)) if total > 0 => {
            format!("{} / {total} shaders prepared", done.min(total))
        }
        _ => INCOMPLETE_NO_COUNT_COPY.to_owned(),
    }
}

fn split_counts(progress: &PrewarmProgress) -> ((u64, u64), (u64, u64)) {
    let c = progress.phases[0];
    let compute = (c.done.min(c.total), c.total);
    let (g_done, g_total) = progress.phases[1..].iter().fold((0u64, 0u64), |(d, t), p| {
        (d + p.done.min(p.total), t + p.total)
    });
    (compute, (g_done, g_total))
}

fn row_fraction(done: u64, total: u64) -> f32 {
    if total == 0 {
        0.0
    } else {
        done.min(total) as f32 / total as f32
    }
}

fn row_tone(done: u64, total: u64, active: bool, paused: bool) -> Tone {
    let finished = total > 0 && done >= total;
    let started = active || done > 0;
    if finished {
        Tone::Warm
    } else if paused && started {
        Tone::Warning
    } else if active {
        Tone::Compiling
    } else {
        Tone::Neutral
    }
}

fn row_status_with_fraction(done: u64, total: u64, frac: f32, active: bool) -> String {
    let done = done.min(total);
    if total == 0 {
        "0 / 0".to_owned()
    } else if done >= total {
        format!("{done} / {total} \u{00B7} Done")
    } else if !active && done == 0 {
        format!("0 / {total} \u{00B7} Queued")
    } else {
        let raw_pct = (frac * 100.0).floor().clamp(0.0, 100.0) as u8;
        let pct = if raw_pct == 0 && (frac > 0.0 || done > 0) {
            1
        } else {
            raw_pct
        };
        format!("{done} / {total} \u{00B7} {pct}%")
    }
}

#[cfg(test)]
fn row_status(done: u64, total: u64, active: bool) -> String {
    row_status_with_fraction(done, total, row_fraction(done, total), active)
}

fn step_tags(visible_rows: usize) -> Vec<Option<String>> {
    (1..=visible_rows)
        .map(|i| (visible_rows >= 2).then(|| format!("{i}/{visible_rows}")))
        .collect()
}

struct ProgressRow<'a> {
    step_tag: Option<&'a str>,
    label: &'a str,
    hint: &'a str,
    done: u64,
    total: u64,
    frac: f32,
    active: bool,
    paused: bool,
}

fn split_row(ui: &mut egui::Ui, row: ProgressRow<'_>) {
    let finished = row.total > 0 && row.done >= row.total;
    let tone = row_tone(row.done, row.total, row.active, row.paused);
    let label_color = if row.active || finished {
        color::CALCITE_50
    } else {
        color::CALCITE_300
    };
    let status = row_status_with_fraction(row.done, row.total, row.frac, row.active);
    let status_color = if finished {
        color::VES_300
    } else if row.active {
        color::CALCITE_50
    } else {
        color::CALCITE_500
    };
    ui.horizontal(|ui| {
        if let Some(step_tag) = row.step_tag {
            ui.label(
                RichText::new(step_tag)
                    .font(theme::mono(11.0))
                    .color(if row.active { color::VES_300 } else { color::CALCITE_500 }),
            );
        }
        ui.label(
            RichText::new(row.label)
                .font(theme::sans(13.0))
                .color(label_color)
                .strong(),
        );
        ui.label(
            RichText::new(row.hint)
                .font(theme::sans(11.5))
                .color(color::CALCITE_500),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(status)
                    .font(theme::mono(12.0))
                    .color(status_color),
            );
        });
    });
    ui.add_space(5.0);
    theme::progress_bar(ui, Some(row.frac), ui.available_width(), tone);
}

fn shows_split_rows(progress: &PrewarmProgress) -> bool {
    let ((_, c_total), (_, g_total)) = split_counts(progress);
    progress.scheduled && (c_total > 0 || g_total > 0)
}

fn progress_bars(ui: &mut egui::Ui, progress: &PrewarmProgress, paused: bool) {
    let fallback_tone = if paused { Tone::Warning } else { Tone::Compiling };
    if !shows_split_rows(progress) {
        if progress.resolve.total > 0 {
            let done = progress.resolve.done.min(progress.resolve.total);
            let total = progress.resolve.total;
            let frac = progress
                .resolve_fraction()
                .unwrap_or_else(|| row_fraction(done, total));
            let active = progress.current == Some(PrewarmPhase::ResolveShaders);
            split_row(
                ui,
                ProgressRow {
                    step_tag: None,
                    label: "Resolving shaders",
                    hint: "(translating game shaders)",
                    done,
                    total,
                    frac,
                    active,
                    paused,
                },
            );
            return;
        }
        theme::progress_bar(ui, progress.fraction(), ui.available_width(), fallback_tone);
        return;
    }
    let ((c_done, c_total), (g_done, g_total)) = split_counts(progress);
    let compute_active = progress.current == Some(PrewarmPhase::Compute);
    let graphics_active = matches!(
        progress.current,
        Some(PrewarmPhase::PreRast | PrewarmPhase::Frag | PrewarmPhase::DrawnMonolithic)
    );
    let mut tags = step_tags(usize::from(c_total > 0) + usize::from(g_total > 0)).into_iter();
    if c_total > 0 {
        let tag = tags.next().flatten();
        split_row(
            ui,
            ProgressRow {
                step_tag: tag.as_deref(),
                label: "Compute shaders",
                hint: "(lighting & world effects)",
                done: c_done,
                total: c_total,
                frac: row_fraction(c_done, c_total),
                active: compute_active,
                paused,
            },
        );
    }
    if c_total > 0 && g_total > 0 {
        ui.add_space(12.0);
    }
    if g_total > 0 {
        let tag = tags.next().flatten();
        split_row(
            ui,
            ProgressRow {
                step_tag: tag.as_deref(),
                label: "Graphics shaders",
                hint: "(surfaces & materials)",
                done: g_done,
                total: g_total,
                frac: row_fraction(g_done, g_total),
                active: graphics_active,
                paused,
            },
        );
    }
}

fn running_card(
    ui: &mut egui::Ui,
    model: &AppModel,
    progress: &PrewarmProgress,
    out: &mut Vec<Action>,
) {
    header(
        ui,
        Tone::Compiling,
        "ONE-TIME SHADER SETUP",
        TITLE_RUNNING,
        SUBTITLE,
    );
    readout_row(ui, model);
    progress_bars(ui, progress, false);
    ui.add_space(10.0);
    ui.label(
        RichText::new(format!("Elapsed {}", fmt_elapsed(progress.elapsed)))
            .font(theme::sans(12.0))
            .color(color::CALCITE_500),
    );
    ui.add_space(10.0);
    ui.label(
        RichText::new(FOOTNOTE)
            .font(theme::sans(12.0))
            .color(color::CALCITE_500),
    );
    ui.add_space(16.0);
    ui.horizontal(|ui| {
        if action_button(ui, ButtonKind::Secondary, "Run in Background", 196.0, true) {
            out.push(Action::PrewarmToBackground);
            out.push(Action::Navigate(Screen::Home));
        }
        if action_button(ui, ButtonKind::Subtle, "Cancel", 120.0, true) {
            out.push(Action::CancelPrewarm);
        }
    });
}

fn paused_card(
    ui: &mut egui::Ui,
    model: &AppModel,
    progress: &PrewarmProgress,
    v3_store: bool,
    out: &mut Vec<Action>,
) {
    header(ui, Tone::Warning, "SETUP PAUSED", TITLE_RUNNING, SUBTITLE);
    readout_row(ui, model);
    progress_bars(ui, progress, true);
    ui.add_space(10.0);
    let saved = v3_store && v3_store_saved(model);
    let (note, button_label) = if saved {
        ("Already compiled shaders are saved.", "Resume Setup")
    } else {
        (
            "Resuming starts over, because compiled shaders were not saved.",
            "Restart Setup",
        )
    };
    ui.label(
        RichText::new(note)
            .font(theme::sans(12.0))
            .color(color::CALCITE_500),
    );
    ui.add_space(16.0);
    ui.horizontal(|ui| {
        if action_button(
            ui,
            ButtonKind::Secondary,
            button_label,
            196.0,
            can_start(model),
        ) {
            out.push(Action::ResumePrewarm);
        }
        if action_button(
            ui,
            ButtonKind::Subtle,
            "Return to Home \u{2192}",
            180.0,
            true,
        ) {
            out.push(Action::Navigate(Screen::Home));
        }
    });
}

fn finished_card(ui: &mut egui::Ui, model: &AppModel, out: &mut Vec<Action>) {
    header(ui, Tone::Warm, "SHADERS READY", TITLE_DONE, SUBTITLE);
    readout_row(ui, model);
    theme::progress_bar(ui, Some(1.0), ui.available_width(), Tone::Warm);
    ui.add_space(24.0);
    if action_button(
        ui,
        ButtonKind::Primary,
        "Return to Home \u{2192}",
        220.0,
        true,
    ) {
        out.push(Action::Navigate(Screen::Home));
    }
}

fn failed_fraction(model: &AppModel) -> f32 {
    summary_of(model).map_or(0.0, |s| {
        let (done, total) = summary_totals(s, false);
        if total == 0 {
            0.0
        } else {
            done as f32 / total as f32
        }
    })
}

/// A refused start says why itself: the game would refuse to start for the same reason.
fn failed_body(model: &AppModel) -> &str {
    match &model.prewarm {
        PrewarmJob::Failed { error, exit: Some(exit), .. } if crate::refusal::is_refusal(exit) => error,
        _ => FAILED_BODY,
    }
}

fn failed_card(ui: &mut egui::Ui, model: &AppModel, out: &mut Vec<Action>) {
    header(ui, Tone::Error, "SETUP INTERRUPTED", TITLE_FAILED, "");
    theme::body(ui, failed_body(model));
    ui.add_space(16.0);
    theme::progress_bar(
        ui,
        Some(failed_fraction(model)),
        ui.available_width(),
        Tone::Error,
    );
    ui.add_space(20.0);
    ui.horizontal(|ui| {
        if action_button(
            ui,
            ButtonKind::Primary,
            "Try Again",
            180.0,
            can_start(model),
        ) {
            out.push(Action::StartPrewarm);
        }
        if action_button(
            ui,
            ButtonKind::Secondary,
            "Create Redacted Log Bundle",
            260.0,
            true,
        ) {
            out.push(Action::Navigate(Screen::Report));
        }
    });
}

fn level_color(level: LogLevel) -> egui::Color32 {
    match level {
        LogLevel::Error => color::OXIDE_300,
        LogLevel::Warn => color::MAGMA_300,
        LogLevel::Info => color::QUARTZ_300,
        LogLevel::Debug | LogLevel::Plain => color::CALCITE_300,
    }
}

fn log_tail(ui: &mut egui::Ui, lines: &VecDeque<LogLine>) {
    let start = lines.len().saturating_sub(LOG_TAIL_LINES);
    Frame::new()
        .fill(color::OBSIDIAN_950)
        .stroke(Stroke::new(1.0_f32, color::OBSIDIAN_700))
        .corner_radius(egui::CornerRadius::same(size::R_CONTROL))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ScrollArea::vertical()
                .max_height(112.0)
                .stick_to_bottom(true)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    if lines.is_empty() {
                        ui.label(
                            RichText::new("No compiler output yet.")
                                .font(theme::mono(11.0))
                                .color(color::CALCITE_500),
                        );
                    }
                    for line in lines.iter().skip(start) {
                        ui.label(
                            RichText::new(&line.text)
                                .font(theme::mono(11.0))
                                .color(level_color(line.level)),
                        );
                    }
                });
        });
}

fn compiler_details(
    ui: &mut egui::Ui,
    model: &AppModel,
    local: &mut UiLocal,
    out: &mut Vec<Action>,
) {
    let dev = model.dev();
    let (done, total) = totals(model);
    let summary = if total > 0 {
        format!("{done} / {total} shaders")
    } else {
        String::new()
    };
    if !dev {
        ui.horizontal_wrapped(|ui| {
            if !summary.is_empty() {
                ui.label(
                    RichText::new(&summary)
                        .font(theme::sans(12.0))
                        .color(color::CALCITE_300),
                );
                ui.label(
                    RichText::new("\u{00B7}")
                        .font(theme::sans(12.0))
                        .color(color::CALCITE_700),
                );
            }
            if ui
                .link("Enable Developer Mode in Settings \u{2192} Advanced for technical details.")
                .clicked()
            {
                out.push(Action::OpenSettingsTab(SettingsTab::Advanced));
            }
        });
        return;
    }
    let _ = theme::disclosure(
        ui,
        local.compiler_details_open,
        true,
        "Show shader compiler details",
        "Hide shader compiler details",
        &summary,
    );
    theme::recessed(ui, |ui| {
        ui.set_width(ui.available_width());
        if let PrewarmJob::Failed { error, exit, .. } = &model.prewarm {
            ui.label(
                RichText::new(error)
                    .font(theme::mono(11.5))
                    .color(color::OXIDE_300),
            );
            if let Some(exit) = exit {
                let text = match exit.code {
                    Some(code) => format!("Exit code {code}"),
                    None => "Stopped without an exit code".to_owned(),
                };
                ui.label(
                    RichText::new(text)
                        .font(theme::mono(11.5))
                        .color(color::CALCITE_300),
                );
            }
            ui.add_space(8.0);
        }
        log_tail(ui, &model.prewarm_log);
        ui.add_space(14.0);
        developer_details(ui, model, local, out);
    });
}

fn mini_bar(ui: &mut egui::Ui, fraction: f32, tone: Tone) {
    theme::progress_bar_sized(ui, Some(fraction), ui.available_width(), 6.0, tone);
}

fn phase_card(
    ui: &mut egui::Ui,
    phase: PrewarmPhase,
    p: PhaseProgress,
    bytes: PhaseProgress,
    current: Option<PrewarmPhase>,
) {
    let warm = p.total > 0 && p.done >= p.total;
    let active = current == Some(phase);
    let active_label = if phase == PrewarmPhase::ResolveShaders {
        "RESOLVING"
    } else {
        "COMPILING"
    };
    let (tone, status) = if warm {
        (Tone::Warm, "WARM")
    } else if active {
        (Tone::Compiling, active_label)
    } else {
        (Tone::Neutral, "QUEUED")
    };
    let (_, _, border) = theme::tone_colors(tone);
    Frame::new()
        .fill(color::OBSIDIAN_850)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(egui::CornerRadius::same(size::R_CONTROL))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(phase.dev_label())
                        .font(theme::sans(12.5))
                        .color(color::CALCITE_50)
                        .strong(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    theme::dev_pill(ui, tone, status);
                });
            });
            let fraction = p.weighted_fraction(bytes).unwrap_or(0.0);
            mini_bar(ui, fraction, tone);
            let raw_pct = (fraction * 100.0).floor().clamp(0.0, 100.0) as u32;
            let pct = if raw_pct == 0 && p.total > 0 && (fraction > 0.0 || p.done > 0) {
                1
            } else {
                raw_pct
            };
            ui.label(
                RichText::new(format!("{} / {} ({pct}%)", p.done.min(p.total), p.total))
                    .font(theme::mono(11.0))
                    .color(color::CALCITE_300),
            );
        });
}

fn dev_card(ui: &mut egui::Ui, title: &str, add: impl FnOnce(&mut egui::Ui)) {
    Frame::new()
        .fill(color::OBSIDIAN_850)
        .stroke(Stroke::new(1.0_f32, color::OBSIDIAN_700))
        .corner_radius(egui::CornerRadius::same(size::R_CONTROL))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            theme::eyebrow(ui, title);
            ui.add_space(4.0);
            add(ui);
        });
}

fn developer_details(
    ui: &mut egui::Ui,
    model: &AppModel,
    local: &mut UiLocal,
    out: &mut Vec<Action>,
) {
    let progress = progress_of(model);
    let resolve = progress.map(|p| p.resolve).unwrap_or_default();
    let resolve_bytes = progress.map(|p| p.resolve_bytes).unwrap_or_default();
    let phases = progress.map(|p| p.phases).unwrap_or_default();
    let phase_bytes = progress.map(|p| p.phase_bytes).unwrap_or_default();
    let drawn_bytes = progress.map_or(PhaseProgress::default(), |p| {
        if p.drawn_seal.total > 0 || (p.drawn_mono.total > 0 && p.drawn_mono.total < p.phases[3].total)
        {
            PhaseProgress::default()
        } else {
            p.phase_bytes[3]
        }
    });
    let current = progress.and_then(|p| p.current);
    phase_card(
        ui,
        PrewarmPhase::ResolveShaders,
        resolve,
        resolve_bytes,
        current,
    );
    ui.add_space(8.0);
    ui.columns(2, |cols| {
        phase_card(
            &mut cols[0],
            PrewarmPhase::COMPILE[0],
            phases[0],
            phase_bytes[0],
            current,
        );
        phase_card(
            &mut cols[1],
            PrewarmPhase::COMPILE[1],
            phases[1],
            phase_bytes[1],
            current,
        );
    });
    ui.add_space(8.0);
    ui.columns(2, |cols| {
        phase_card(
            &mut cols[0],
            PrewarmPhase::COMPILE[2],
            phases[2],
            phase_bytes[2],
            current,
        );
        phase_card(
            &mut cols[1],
            PrewarmPhase::COMPILE[3],
            phases[3],
            drawn_bytes,
            current,
        );
    });
    ui.add_space(8.0);

    let cache = cache_report(model);
    let store = cache.and_then(|c| c.active_store.and_then(|i| c.stores.get(i)));
    dev_card(ui, "v3 Binary Store", |ui| match store {
        Some(store) => {
            let lock = match store.locked {
                Some(true) => "LOCKED (in use)",
                Some(false) => "UNLOCKED",
                None => "UNKNOWN",
            };
            theme::kv_row(ui, "Lock", lock, false);
            theme::kv_row(ui, "Format", "VSVPB2\\0 \u{00B7} v3", true);
            match &store.header {
                Ok(h) => theme::kv_row(ui, "StoreFingerprint", &h.fingerprint_hex, true),
                Err(problem) => theme::kv_row(ui, "Header", &format!("{problem:?}"), true),
            }
            if let Some(c) = cache {
                theme::kv_row(
                    ui,
                    "Pipelines kept in",
                    &format!(
                        "{} (from {})",
                        c.pipelines_dir.display(),
                        c.pipelines_from.label()
                    ),
                    true,
                );
            }
        }
        None => theme::body(ui, "No saved shader store yet."),
    });
    ui.add_space(8.0);

    let gpu_uuid = model
        .gpu
        .ready()
        .map(|g| g.chosen.pipeline_cache_uuid_hex.as_str());
    dev_card(ui, "Driver Pipeline Cache", |ui| {
        let files: Vec<_> = cache
            .map(|c| {
                c.driver_caches
                    .iter()
                    .filter(|f| f.kind == crate::model::DriverCacheKind::PipelineCache)
                    .collect()
            })
            .unwrap_or_default();
        if files.is_empty() {
            theme::body(ui, "No driver pipeline cache files yet.");
        }
        for file in files {
            theme::kv_row(ui, "UUID", &file.uuid_hex, true);
            theme::kv_row(ui, "Suffixes", &file.suffixes.join(" "), true);
            if gpu_uuid.is_some_and(|u| u.eq_ignore_ascii_case(&file.uuid_hex)) {
                ui.horizontal(|ui| {
                    theme::dev_pill(ui, Tone::Warm, "ISOLATED");
                });
            }
        }
    });
    ui.add_space(8.0);

    let busy = model.prewarm_running();
    let can_save = model.pending_settings_saves == 0
        && model.pending_settings_reload.is_none()
        && !model.settings_disk_uncertain
        && model.settings.ready().is_some();
    let mut prefs = model.state.launch.clone();
    ui.horizontal(|ui| {
        let mut conservative = prefs.conservative_variants;
        if theme::toggle(ui, &mut conservative, can_save && !busy).changed() {
            prefs.conservative_variants = conservative;
            out.push(settings::launch_prefs_action(model, prefs.clone()));
        }
        ui.label(
            RichText::new("Conservative raster variants")
                .font(theme::sans(13.0))
                .color(color::CALCITE_50),
        );
    });
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Runtime pipeline prewarm")
                .font(theme::sans(13.0))
                .color(color::CALCITE_50),
        );
        if theme::segmented(
            ui,
            &mut prefs.pipeline_scope,
            &settings::pipeline_scope_options(),
            can_save,
        ) {
            out.push(settings::launch_prefs_action(model, prefs.clone()));
        }
    });
    if model.env.has_env_override(settings::PIPELINE_SCOPE_ENV_KEY) {
        ui.add_space(4.0);
        ui.label(
            RichText::new(crate::model::PIPELINE_SCOPE_ENV_OVERRIDE_NOTE)
                .font(theme::sans(11.5))
                .color(color::MAGMA_300),
        );
    }
    ui.add_space(4.0);
    ui.label(
        RichText::new(crate::model::PIPELINE_SCOPE_NOTE)
            .font(theme::sans(11.5))
            .color(color::CALCITE_500),
    );
    ui.add_space(10.0);
    ui.horizontal(|ui| {
        let dir = cache.map(|c| c.pipelines_dir.clone());
        if theme::button(
            ui,
            ButtonKind::Subtle,
            "Open Cache Folder",
            Vec2::new(0.0, size::H_SM),
            dir.is_some(),
        )
        .clicked()
            && let Some(dir) = dir
        {
            out.push(Action::OpenFolder(dir));
        }
        let has_old = cache.is_some_and(|c| !c.old_dirs.is_empty());
        if theme::button(
            ui,
            ButtonKind::DangerSubtle,
            "Remove stale .old folders",
            Vec2::new(0.0, size::H_SM),
            has_old && !busy,
        )
        .clicked()
        {
            local.confirm = Some(ConfirmKind::RemoveOldStores);
        }
    });
}

#[cfg(test)]
pub(crate) mod test_support {
    use egui::epaint::Shape;
    use egui::{Context, Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Vec2};

    use crate::model::{Action, AppModel, UiLocal};
    use crate::theme;

    pub type ShowFn = fn(&mut egui::Ui, &AppModel, &mut UiLocal, &mut Vec<Action>);

    fn raw(events: Vec<Event>) -> RawInput {
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 5000.0))),
            events,
            ..RawInput::default()
        }
    }

    pub fn frame(
        ctx: &Context,
        model: &AppModel,
        local: &mut UiLocal,
        f: ShowFn,
        events: Vec<Event>,
    ) -> (egui::FullOutput, Vec<Action>) {
        let mut out = Vec::new();
        let output = ctx.run(raw(events), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| f(ui, model, local, &mut out));
        });
        (output, out)
    }

    pub fn render(model: &AppModel, local: &mut UiLocal, f: ShowFn) -> (Vec<String>, Vec<Action>) {
        let ctx = Context::default();
        theme::install(&ctx);
        let _ = frame(&ctx, model, local, f, Vec::new());
        let (output, actions) = frame(&ctx, model, local, f, Vec::new());
        (theme::collect_text(&output), actions)
    }

    fn find_texts(shape: &Shape, needle: &str, exact: bool, found: &mut Vec<Pos2>) {
        match shape {
            Shape::Text(t)
                if (exact && t.galley.text() == needle)
                    || (!exact && t.galley.text().contains(needle)) =>
            {
                found.push(t.pos + t.galley.rect.center().to_vec2());
            }
            Shape::Vec(children) => {
                for child in children {
                    find_texts(child, needle, exact, found);
                }
            }
            _ => {}
        }
    }

    pub fn click(model: &AppModel, local: &mut UiLocal, f: ShowFn, label: &str) -> Vec<Action> {
        click_match(model, local, f, label, false)
    }

    pub fn click_last(model: &AppModel, local: &mut UiLocal, f: ShowFn, label: &str) -> Vec<Action> {
        click_match(model, local, f, label, true)
    }

    fn click_match(
        model: &AppModel,
        local: &mut UiLocal,
        f: ShowFn,
        label: &str,
        last: bool,
    ) -> Vec<Action> {
        let ctx = Context::default();
        theme::install(&ctx);
        let _ = frame(&ctx, model, local, f, Vec::new());
        let (output, _) = frame(&ctx, model, local, f, Vec::new());
        let locate = |exact: bool| {
            let mut found = Vec::new();
            for s in &output.shapes {
                find_texts(&s.shape, label, exact, &mut found);
            }
            if last { found.pop() } else { found.into_iter().next() }
        };
        let pos = locate(true)
            .or_else(|| locate(false))
            .unwrap_or_else(|| panic!("no text containing {label:?} rendered"));
        let button = |pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let mut actions = Vec::new();
        for events in [
            vec![Event::PointerMoved(pos)],
            vec![button(true)],
            vec![button(false)],
        ] {
            actions.extend(frame(&ctx, model, local, f, events).1);
        }
        actions
    }

    pub fn joined(texts: &[String]) -> String {
        texts.join("\n")
    }

    pub fn assert_no_banned(texts: &[String], what: &str) {
        let all = joined(texts);
        for banned in crate::model::PLAYER_BANLIST {
            assert!(
                !all.contains(banned),
                "{what}: banned text {banned:?} rendered in:\n{all}"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::test_support::{assert_no_banned, click, joined, render};
    use super::*;
    use crate::model::{
        DriverCacheFile, DriverCacheKind, ExitInfo, LauncherState, LogStream, OldStoreDir,
        PhaseCounts,
    };
    use crate::ui::fixtures::model_fixture;

    fn progress(done: u64, total: u64, scheduled: bool) -> PrewarmProgress {
        let mut p = PrewarmProgress {
            scheduled,
            elapsed: Duration::from_secs(81),
            current: Some(PrewarmPhase::Compute),
            ..PrewarmProgress::default()
        };
        p.phases[0] = PhaseProgress { done, total };
        p
    }

    fn running(p: PrewarmProgress) -> PrewarmJob {
        PrewarmJob::Running {
            progress: p,
            started: Instant::now(),
            background: false,
        }
    }

    fn finished() -> PrewarmJob {
        PrewarmJob::Finished {
            summary: PrewarmSummary {
                compute: PhaseCounts {
                    total: 10,
                    compiled: 10,
                    ..PhaseCounts::default()
                },
                ..PrewarmSummary::default()
            },
        }
    }

    fn failed() -> PrewarmJob {
        PrewarmJob::Failed {
            error: "worker exited".to_owned(),
            summary: None,
            exit: Some(ExitInfo {
                code: Some(3),
                success: false,
                killed_by_launcher: false,
            }),
        }
    }

    fn model_with(job: PrewarmJob) -> AppModel {
        let mut m = model_fixture();
        m.prewarm = job;
        m
    }

    #[test]
    fn readout_matrix() {
        let m = model_with(running(progress(0, 0, false)));
        assert_eq!(
            readout(&m),
            Readout {
                percent: None,
                status: None,
                phase: "Getting ready\u{2026}",
            }
        );
        let m = model_with(running(progress(78, 100, true)));
        assert_eq!(
            readout(&m),
            Readout {
                percent: Some(78),
                status: None,
                phase: "Compiling compute shaders\u{2026}",
            }
        );
        let m = model_with(finished());
        assert_eq!(
            readout(&m),
            Readout {
                percent: Some(100),
                status: Some("Complete \u{2014} ready to play"),
                phase: "All shaders ready",
            }
        );
        let m = model_with(PrewarmJob::Paused {
            progress: progress(25, 100, true),
            v3_store: true,
        });
        assert_eq!(
            readout(&m),
            Readout {
                percent: Some(25),
                status: Some("Paused"),
                phase: "Setup paused",
            }
        );
        let m = model_with(failed());
        assert_eq!(
            readout(&m),
            Readout {
                percent: None,
                status: Some("Stopped"),
                phase: "Setup did not finish",
            }
        );
        assert_eq!(readout(&model_with(PrewarmJob::Idle)).status, None);
    }

    #[test]
    fn cancel_toast_depends_on_v3() {
        assert_eq!(
            cancel_toast(true),
            "Shader setup paused \u{2014} already compiled shaders are saved."
        );
        assert_eq!(
            cancel_toast(false),
            "Shader setup stopped \u{2014} it will start over next time."
        );
    }

    #[test]
    fn fmt_elapsed_formats() {
        assert_eq!(fmt_elapsed(Duration::from_secs(102)), "1:42");
        assert_eq!(fmt_elapsed(Duration::from_secs(5)), "0:05");
        assert_eq!(fmt_elapsed(Duration::from_secs(3723)), "1:02:03");
    }

    #[test]
    fn player_mode_has_no_banned_text_in_any_state() {
        let jobs = [
            PrewarmJob::Idle,
            running(progress(0, 0, false)),
            running(progress(78, 100, true)),
            PrewarmJob::Paused {
                progress: progress(40, 100, true),
                v3_store: true,
            },
            PrewarmJob::Paused {
                progress: progress(40, 100, true),
                v3_store: false,
            },
            finished(),
            failed(),
        ];
        for job in jobs {
            let mut m = model_with(job);
            m.prewarm_log = VecDeque::from([LogLine {
                stream: LogStream::Stdout,
                level: LogLevel::Info,
                text: "[prepare-pipelines] compiling".to_owned(),
            }]);
            let mut local = UiLocal::default();
            let (texts, _) = render(&m, &mut local, show);
            assert_no_banned(&texts, "prewarm");
        }
    }

    #[test]
    fn idle_states_copy() {
        let mut m = model_fixture();
        if let Some(c) = m.cache.ready().cloned() {
            let mut c = c;
            c.readiness = CacheReadiness::NoCatalog;
            m.cache = crate::model::Probe::Ready(c);
        }
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        let all = joined(&texts);
        assert!(all.contains(EMPTY_COPY));
        assert!(all.contains("Return to Home \u{2192}"));
        assert!(!all.contains("Start Shader Setup"));

        let m = model_fixture();
        let actions = click(&m, &mut UiLocal::default(), show, "Start Shader Setup");
        assert_eq!(actions, vec![Action::StartPrewarm]);
    }

    #[test]
    fn running_shows_elapsed_and_buttons_emit() {
        let m = model_with(running(progress(78, 100, true)));
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        let all = joined(&texts);
        assert!(all.contains("78%"));
        assert!(all.contains("Elapsed 1:21"));
        assert!(all.contains("Compiling compute shaders"));
        assert!(!all.contains("Optimizing graphics shaders"));
        assert_eq!(
            click(&m, &mut UiLocal::default(), show, "Cancel"),
            vec![Action::CancelPrewarm]
        );
        assert_eq!(
            click(&m, &mut UiLocal::default(), show, "Run in Background"),
            vec![Action::PrewarmToBackground, Action::Navigate(Screen::Home)]
        );
    }

    #[test]
    fn paused_resume_and_v3_note() {
        let paused = |v3_store| {
            model_with(PrewarmJob::Paused {
                progress: progress(40, 100, true),
                v3_store,
            })
        };
        let (texts, _) = render(&paused(true), &mut UiLocal::default(), show);
        let all = joined(&texts);
        assert!(all.contains("SETUP PAUSED"));
        assert!(all.contains("40%"));
        assert!(all.contains("Already compiled shaders are saved."));
        let (texts, _) = render(&paused(false), &mut UiLocal::default(), show);
        let all_no_v3 = joined(&texts);
        assert!(!all_no_v3.contains("Already compiled shaders are saved."));
        assert!(all_no_v3.contains("Restart Setup"), "{all_no_v3}");
        assert!(!all_no_v3.contains("Resume Setup"), "{all_no_v3}");
        assert_eq!(
            click(&paused(true), &mut UiLocal::default(), show, "Resume Setup"),
            vec![Action::ResumePrewarm]
        );
        assert_eq!(
            click(&paused(false), &mut UiLocal::default(), show, "Restart Setup"),
            vec![Action::ResumePrewarm]
        );

        let mut empty_store = paused(true);
        if let crate::model::Probe::Ready(c) = &mut empty_store.cache {
            c.stores[0].records.pipelines = 0;
            c.stores[0].records.valid_records = 0;
        }
        let (texts, _) = render(&empty_store, &mut UiLocal::default(), show);
        let all_empty = joined(&texts);
        assert!(!all_empty.contains("Already compiled shaders are saved."));
        assert!(all_empty.contains("Restart Setup"), "{all_empty}");
    }

    #[test]
    fn finished_and_failed_actions() {
        let m = model_with(finished());
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        let all = joined(&texts);
        assert!(all.contains("SHADERS READY"));
        assert!(all.contains(TITLE_DONE));
        assert_eq!(
            click(&m, &mut UiLocal::default(), show, "Return to Home"),
            vec![Action::Navigate(Screen::Home)]
        );

        let m = model_with(failed());
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        let all = joined(&texts);
        assert!(all.contains(TITLE_FAILED));
        assert!(all.contains(FAILED_BODY));
        assert!(!all.contains("worker exited"));
        assert_eq!(
            click(&m, &mut UiLocal::default(), show, "Try Again"),
            vec![Action::StartPrewarm]
        );
        assert_eq!(
            click(
                &m,
                &mut UiLocal::default(),
                show,
                "Create Redacted Log Bundle"
            ),
            vec![Action::Navigate(Screen::Report)]
        );
    }

    #[test]
    fn opened_disclosure_shows_log_tail_and_error() {
        let mut m = model_with(failed());
        m.state.developer_mode = true;
        m.prewarm_log = (0..250)
            .map(|i| LogLine {
                stream: LogStream::Stderr,
                level: LogLevel::Plain,
                text: format!("line-{i}"),
            })
            .collect();
        let mut local = UiLocal {
            compiler_details_open: true,
            ..UiLocal::default()
        };
        let (texts, _) = render(&m, &mut local, show);
        let all = joined(&texts);
        assert!(all.contains("worker exited"));
        assert!(all.contains("Exit code 3"));
        assert!(all.contains("line-249"));
        assert!(!all.contains("line-49\n"));
        assert!(all.contains("Conservative raster variants"));
    }

    #[test]
    fn player_mode_hides_banlisted_compiler_output_and_dev_mode_reveals_it() {
        let mut m = model_with(PrewarmJob::Failed {
            error: "prepare-pipelines: fatal error in VSVPB2 v3 Binary Store".to_owned(),
            summary: None,
            exit: Some(ExitInfo {
                code: Some(2),
                success: false,
                killed_by_launcher: false,
            }),
        });
        m.prewarm_log = VecDeque::from([
            LogLine {
                stream: LogStream::Stdout,
                level: LogLevel::Info,
                text: "prepare-pipelines: scheduled 128 compute pipelines".to_owned(),
            },
            LogLine {
                stream: LogStream::Stderr,
                level: LogLevel::Warn,
                text: "VSV_PIPELINE_CACHE_DIR=/tmp/cache/pipelines".to_owned(),
            },
            LogLine {
                stream: LogStream::Stderr,
                level: LogLevel::Error,
                text: "StoreFingerprint=0123456789abcdef".to_owned(),
            },
        ]);

        for open in [false, true] {
            let mut local = UiLocal {
                compiler_details_open: open,
                ..UiLocal::default()
            };
            let (texts, _) = render(&m, &mut local, show);
            assert_no_banned(&texts, &format!("prewarm player open={open}"));
            let all = joined(&texts);
            assert!(!all.contains("Show shader compiler details"));
            assert!(all.contains(FAILED_BODY));
            assert!(all.contains("Settings \u{2192} Advanced"));
        }

        m.state.developer_mode = true;
        let (dev_texts, _) = render(&m, &mut UiLocal::default(), show);
        let dev_all = joined(&dev_texts);
        for needle in [
            "prepare-pipelines: scheduled 128 compute pipelines",
            "VSV_PIPELINE_CACHE_DIR=/tmp/cache/pipelines",
            "StoreFingerprint=0123456789abcdef",
            "prepare-pipelines: fatal error in VSVPB2 v3 Binary Store",
        ] {
            assert!(
                dev_all.contains(needle),
                "missing {needle:?} in:\n{dev_all}"
            );
        }
    }

    #[test]
    fn dev_mode_reveals_store_and_toggles() {
        let mut m = model_with(running(progress(30, 100, true)));
        m.state = LauncherState {
            developer_mode: true,
            ..m.state.clone()
        };
        let mut cache = m.cache.ready().cloned().unwrap();
        cache.old_dirs = vec![OldStoreDir {
            path: "/var/tmp/vesuvite-cache/pipelines/old.1".into(),
            base: "old".to_owned(),
            created_unix: None,
            seq: Some(1),
        }];
        cache.driver_caches = vec![DriverCacheFile {
            kind: DriverCacheKind::PipelineCache,
            uuid_hex: "0123456789abcdef0123456789abcdef".to_owned(),
            suffixes: vec!["-descbuf".to_owned(), "-pbin".to_owned()],
            facts: Default::default(),
            header_valid: true,
            warmed_build_hex: None,
        }];
        m.cache = crate::model::Probe::Ready(cache);
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        let all = joined(&texts);
        for needle in [
            "01 \u{00B7} Compute",
            "04 \u{00B7} Drawn-Monolithic",
            "COMPILING",
            "QUEUED",
            "v3 Binary Store",
            "StoreFingerprint",
            "Driver Pipeline Cache",
            "ISOLATED",
            "Conservative raster variants",
            "Default",
            "Full corpus",
            "Bounded",
            crate::model::PIPELINE_SCOPE_NOTE,
            "Open Cache Folder",
            "Remove stale .old folders",
        ] {
            assert!(all.contains(needle), "missing {needle:?} in:\n{all}");
        }
        assert!(!all.contains("Prepare has no corpus mode"));
        assert!(!all.contains(crate::model::PIPELINE_SCOPE_ENV_OVERRIDE_NOTE));
        let mut local = UiLocal::default();
        let actions = click(&m, &mut local, show, "Full corpus");
        assert!(matches!(
            actions.as_slice(),
            [Action::SaveSettings(d)] if d.launch_draft.pipeline_scope == crate::model::PipelineScope::Full && d.launch_loaded.pipeline_scope != crate::model::PipelineScope::Full
        ));
        let mut local = UiLocal::default();
        let mut idle = m.clone();
        idle.prewarm = PrewarmJob::Idle;
        let _ = click(&idle, &mut local, show, "Remove stale .old folders");
        assert_eq!(local.confirm, Some(ConfirmKind::RemoveOldStores));
    }

    fn scope_model(current: crate::model::PipelineScope) -> AppModel {
        let mut m = model_with(running(progress(30, 100, true)));
        m.state.developer_mode = true;
        m.state.launch.pipeline_scope = current;
        m
    }

    #[test]
    fn pipeline_scope_buttons_emit_each_scope() {
        use crate::model::PipelineScope;
        for target in PipelineScope::ALL {
            let current = if target == PipelineScope::Default {
                PipelineScope::Full
            } else {
                PipelineScope::Default
            };
            let m = scope_model(current);
            let actions = click(&m, &mut UiLocal::default(), show, target.label());
            assert!(
                matches!(
                    actions.as_slice(),
                    [Action::SaveSettings(d)]
                        if d.launch_draft.pipeline_scope == target
                            && d.launch_loaded.pipeline_scope == current
                ),
                "click {}: {actions:?}",
                target.label()
            );
        }
    }

    #[test]
    fn pipeline_scope_selected_button_emits_nothing() {
        let m = scope_model(crate::model::PipelineScope::Bounded);
        assert!(click(&m, &mut UiLocal::default(), show, "Bounded").is_empty());
    }

    #[test]
    fn pipeline_scope_env_override_hint_requires_env_provenance() {
        use crate::model::{PIPELINE_SCOPE_ENV_OVERRIDE_NOTE, PipelineScope, Provenance};
        let hint = |m: &AppModel| {
            let (texts, _) = render(m, &mut UiLocal::default(), show);
            texts.iter().any(|t| t == PIPELINE_SCOPE_ENV_OVERRIDE_NOTE)
        };
        let mut m = scope_model(PipelineScope::Default);
        assert!(!hint(&m));
        m.env.set(settings::PIPELINE_SCOPE_ENV_KEY, "0", Provenance::Launcher);
        assert!(!hint(&m));
        m.env.set(settings::PIPELINE_SCOPE_ENV_KEY, "0", Provenance::Env);
        assert!(hint(&m));
    }

    #[test]
    fn pipeline_scope_player_strings_pass_banlist_with_env_override() {
        use crate::model::{
            PIPELINE_SCOPE_ENV_OVERRIDE_NOTE, PIPELINE_SCOPE_NOTE, PipelineScope, Provenance,
        };
        let mut m = scope_model(PipelineScope::Full);
        m.env.set(settings::PIPELINE_SCOPE_ENV_KEY, "0", Provenance::Env);
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        let mut expected: Vec<&str> = PipelineScope::ALL.iter().map(|s| s.label()).collect();
        expected.extend([PIPELINE_SCOPE_NOTE, PIPELINE_SCOPE_ENV_OVERRIDE_NOTE]);
        let shown: Vec<String> = texts
            .iter()
            .filter(|t| expected.contains(&t.as_str()))
            .cloned()
            .collect();
        assert_eq!(shown.len(), expected.len(), "unexpected scope texts: {shown:?}");
        assert_no_banned(&shown, "prewarm pipeline scope");
    }

    #[test]
    fn running_splits_compute_and_graphics_progress_in_player_mode() {
        let mut p = PrewarmProgress {
            scheduled: true,
            elapsed: Duration::from_secs(45),
            current: Some(PrewarmPhase::Compute),
            ..PrewarmProgress::default()
        };
        p.phases[0] = PhaseProgress { done: 120, total: 2682 };
        p.phases[1] = PhaseProgress { done: 0, total: 5000 };
        p.phases[2] = PhaseProgress { done: 0, total: 5000 };
        p.phases[3] = PhaseProgress { done: 0, total: 1500 };

        let m = model_with(running(p.clone()));
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        assert_no_banned(&texts, "player split compute active");
        let all = joined(&texts);
        assert!(all.contains("Compute shaders"), "missing Compute shaders in:\n{all}");
        assert!(all.contains("120 / 2682"), "missing compute counts in:\n{all}");
        assert!(all.contains("Graphics shaders"), "missing Graphics shaders in:\n{all}");
        assert!(all.contains("0 / 11500 \u{00B7} Queued"), "missing queued graphics in:\n{all}");

        p.current = Some(PrewarmPhase::Frag);
        p.phases[0].done = 2682;
        p.phases[1].done = 5000;
        p.phases[2].done = 2500;
        let m2 = model_with(running(p));
        let (texts2, _) = render(&m2, &mut UiLocal::default(), show);
        assert_no_banned(&texts2, "player split graphics active");
        let all2 = joined(&texts2);
        assert!(all2.contains("2682 / 2682 \u{00B7} Done"), "missing compute done in:\n{all2}");
        assert!(all2.contains("7500 / 11500 \u{00B7} 65%"), "missing graphics counts in:\n{all2}");
    }

    fn split_progress(compute: (u64, u64), graphics: (u64, u64), current: PrewarmPhase) -> PrewarmProgress {
        let mut p = PrewarmProgress {
            scheduled: true,
            current: Some(current),
            ..PrewarmProgress::default()
        };
        p.phases[0] = PhaseProgress { done: compute.0, total: compute.1 };
        p.phases[1] = PhaseProgress { done: graphics.0, total: graphics.1 };
        p
    }

    fn has_text(texts: &[String], exact: &str) -> bool {
        texts.iter().any(|t| t == exact)
    }

    #[test]
    fn step_tags_number_only_when_multiple_rows_are_visible() {
        assert_eq!(step_tags(0), Vec::<Option<String>>::new());
        assert_eq!(step_tags(1), vec![None]);
        assert_eq!(
            step_tags(2),
            vec![Some("1/2".to_owned()), Some("2/2".to_owned())]
        );

        let graphics_only = model_with(running(split_progress((0, 0), (10, 100), PrewarmPhase::PreRast)));
        let (texts, _) = render(&graphics_only, &mut UiLocal::default(), show);
        assert!(!has_text(&texts, "1/1") && !has_text(&texts, "2/2") && !has_text(&texts, "1/2"));
        assert!(joined(&texts).contains("Graphics shaders"));

        let compute_only = model_with(running(split_progress((10, 100), (0, 0), PrewarmPhase::Compute)));
        let (texts, _) = render(&compute_only, &mut UiLocal::default(), show);
        assert!(!has_text(&texts, "1/1") && !has_text(&texts, "1/2"));

        let both = model_with(running(split_progress((10, 100), (0, 100), PrewarmPhase::Compute)));
        let (texts, _) = render(&both, &mut UiLocal::default(), show);
        assert!(has_text(&texts, "1/2") && has_text(&texts, "2/2"));
    }

    #[test]
    fn paused_styles_only_started_rows_and_keeps_untouched_rows_queued() {
        assert_eq!(row_tone(10, 100, true, true), Tone::Warning);
        assert_eq!(row_tone(10, 100, false, true), Tone::Warning);
        assert_eq!(row_tone(0, 100, false, true), Tone::Neutral);
        assert_eq!(row_tone(0, 100, true, true), Tone::Warning);
        assert_eq!(row_tone(0, 100, true, false), Tone::Compiling);
        assert_eq!(row_tone(0, 100, false, false), Tone::Neutral);
        assert_eq!(row_tone(100, 100, false, true), Tone::Warm);

        let m = model_with(PrewarmJob::Paused {
            progress: split_progress((40, 100), (0, 200), PrewarmPhase::Compute),
            v3_store: true,
        });
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        let all = joined(&texts);
        assert!(all.contains("40 / 100 \u{00B7} 40%"), "{all}");
        assert!(all.contains("0 / 200 \u{00B7} Queued"), "{all}");
    }

    #[test]
    fn incomplete_idle_card_offers_resume() {
        let with_reason = |progress| {
            let mut m = model_fixture();
            let mut c = m.cache.ready().cloned().expect("fixture cache report");
            c.readiness = CacheReadiness::NeedsSetup {
                reason: SetupReason::Incomplete { progress },
            };
            m.cache = crate::model::Probe::Ready(c);
            m
        };

        let m = with_reason(Some((30, 120)));
        assert!(v3_store_saved(&m));
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        assert_no_banned(&texts, "incomplete idle");
        let all = joined(&texts);
        assert!(all.contains("SETUP PAUSED"), "{all}");
        assert!(all.contains("30 / 120 shaders prepared"), "{all}");
        assert!(all.contains("Resume Setup"), "{all}");
        assert!(!all.contains("Start Shader Setup"), "{all}");
        assert_eq!(
            click(&m, &mut UiLocal::default(), show, "Resume Setup"),
            vec![Action::StartPrewarm]
        );

        for progress in [None, Some((0, 0))] {
            let (texts, _) = render(&with_reason(progress), &mut UiLocal::default(), show);
            let all = joined(&texts);
            assert!(all.contains("SETUP PAUSED") && all.contains("Resume Setup"), "{all}");
            assert!(all.contains(INCOMPLETE_NO_COUNT_COPY), "{all}");
            assert!(!all.contains("shaders prepared"), "{all}");
        }
    }

    #[test]
    fn incomplete_idle_card_without_saved_v3_store_offers_restart() {
        let mut m = model_fixture();
        let mut c = m.cache.ready().cloned().expect("fixture cache report");
        c.readiness = CacheReadiness::NeedsSetup {
            reason: SetupReason::Incomplete {
                progress: Some((30, 120)),
            },
        };
        c.active_store = None;
        m.cache = crate::model::Probe::Ready(c);
        assert!(!v3_store_saved(&m));

        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        assert_no_banned(&texts, "incomplete idle restart");
        let all = joined(&texts);
        assert!(all.contains("SETUP PAUSED"), "{all}");
        assert!(all.contains(INCOMPLETE_RESTART_COPY), "{all}");
        assert!(all.contains("Restart Setup"), "{all}");
        assert!(!all.contains("Resume Setup"), "{all}");
        assert!(!all.contains("shaders prepared"), "{all}");
        assert_eq!(
            click(&m, &mut UiLocal::default(), show, "Restart Setup"),
            vec![Action::StartPrewarm]
        );
    }

    #[test]
    fn incomplete_idle_card_with_v3_disabled_offers_restart_despite_leftover_store() {
        let mut m = model_fixture();
        let mut c = m.cache.ready().cloned().expect("fixture cache report");
        c.readiness = CacheReadiness::NeedsSetup {
            reason: SetupReason::Incomplete {
                progress: Some((30, 120)),
            },
        };
        m.cache = crate::model::Probe::Ready(c);
        assert!(v3_store_saved(&m));
        m.env.vars.push(crate::model::EnvVar {
            key: "VSV_VK_PIPELINE_BINARY".to_owned(),
            value: std::ffi::OsString::from("0"),
            provenance: crate::model::Provenance::Env,
        });
        assert!(!v3_store_saved(&m));

        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        let all = joined(&texts);
        assert!(all.contains("Restart Setup"), "{all}");
        assert!(!all.contains("Resume Setup"), "{all}");
    }

    #[test]
    fn incomplete_idle_card_rejects_empty_or_stale_v3_store() {
        let mut m = model_fixture();
        let mut c = m.cache.ready().cloned().expect("fixture cache report");
        c.readiness = CacheReadiness::NeedsSetup {
            reason: SetupReason::Incomplete {
                progress: Some((30, 120)),
            },
        };
        c.stores[0].records.pipelines = 0;
        c.stores[0].records.epochs = 1;
        c.stores[0].records.valid_records = 1;
        m.cache = crate::model::Probe::Ready(c.clone());
        assert!(!v3_store_saved(&m));
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        let all = joined(&texts);
        assert!(all.contains("Restart Setup"), "{all}");
        assert!(!all.contains("Resume Setup"), "{all}");

        c.stores[0].records.pipelines = 12;
        c.stores[0].records.valid_records = 13;
        let cat = c.catalog.expect("fixture catalog");
        let gpu_uuid = m
            .gpu
            .ready()
            .map(|g| g.chosen.pipeline_cache_uuid_hex.clone())
            .expect("fixture gpu");
        let env_fp = m.env.fingerprint();
        m.cache = crate::model::Probe::Ready(c.clone());
        m.state.prewarm_attempt = Some(crate::model::PrewarmAttempt {
            pipelines_dir: c.pipelines_dir.clone(),
            pipeline_cache_uuid_hex: gpu_uuid.clone(),
            env_fingerprint: env_fp.clone(),
            catalog_len: cat.len,
            catalog_modified_unix: cat.modified_unix,
            started_unix: c.stores[0].idx.unwrap().modified_unix,
            done: 30,
            total: 120,
            v3_store_dir: None,
            v3_store_identity: None,
            engine: None,
            scope: None,
        });
        assert!(!v3_store_saved(&m));

        m.state.prewarm_attempt.as_mut().unwrap().v3_store_dir =
            Some(c.pipelines_dir.join("pipeline-binaries/other-gpu-store"));
        assert!(!v3_store_saved(&m));

        m.state.prewarm_attempt.as_mut().unwrap().v3_store_dir = Some(c.stores[0].path.clone());
        m.state.prewarm_attempt.as_mut().unwrap().started_unix =
            c.stores[0].idx.unwrap().modified_unix + 10;
        assert!(v3_store_saved(&m));

        let mut old_idx = c.clone();
        old_idx.stores[0].idx.as_mut().unwrap().modified_unix = cat.modified_unix - 1;
        m.cache = crate::model::Probe::Ready(old_idx);
        assert!(!v3_store_saved(&m));
        m.cache = crate::model::Probe::Ready(c.clone());
        assert!(v3_store_saved(&m));

        m.state.prewarm_attempt.as_mut().unwrap().pipeline_cache_uuid_hex =
            "ffffffffffffffffffffffffffffffff".to_owned();
        assert!(!v3_store_saved(&m));
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        let all = joined(&texts);
        assert!(all.contains("Restart Setup"), "{all}");
        assert!(!all.contains("Resume Setup"), "{all}");
    }

    #[test]
    fn row_edge_cases_never_produce_nan_or_overflow() {
        assert_eq!(row_fraction(0, 0), 0.0);
        assert_eq!(row_fraction(5, 0), 0.0);
        assert_eq!(row_fraction(500, 100), 1.0);
        assert_eq!(row_status(0, 0, true), "0 / 0");
        assert_eq!(row_status(7, 0, false), "0 / 0");
        assert_eq!(row_status(1, 100, true), "1 / 100 \u{00B7} 1%");
        assert_eq!(row_status(50, 100, true), "50 / 100 \u{00B7} 50%");
        assert_eq!(row_status(100, 100, true), "100 / 100 \u{00B7} Done");
        assert_eq!(row_status(150, 100, true), "100 / 100 \u{00B7} Done");
        assert_eq!(row_status(0, 100, false), "0 / 100 \u{00B7} Queued");

        for (c, g) in [((0, 0), (0, 0)), ((1, 100), (0, 0)), ((50, 100), (1, 100)), ((100, 100), (100, 100))] {
            for job in [
                running(split_progress(c, g, PrewarmPhase::Compute)),
                PrewarmJob::Paused {
                    progress: split_progress(c, g, PrewarmPhase::PreRast),
                    v3_store: false,
                },
            ] {
                let m = model_with(job);
                let (texts, _) = render(&m, &mut UiLocal::default(), show);
                let all = joined(&texts);
                assert!(!all.contains("NaN") && !all.contains("inf"), "{all}");
            }
        }
    }

    #[test]
    fn no_eta_text_in_running_paused_finished() {
        let jobs = [
            ("running", running(progress(1, 100, true))),
            (
                "paused",
                PrewarmJob::Paused {
                    progress: progress(1, 100, true),
                    v3_store: true,
                },
            ),
            ("finished", finished()),
        ];
        for (label, job) in jobs {
            let m = model_with(job);
            let (texts, _) = render(&m, &mut UiLocal::default(), show);
            let all = joined(&texts);
            for banned in ["left", "Estimating", "Almost done"] {
                assert!(!all.contains(banned), "{label}: {banned:?} in:\n{all}");
            }
            match label {
                "finished" => assert!(all.contains("100%"), "{label}:\n{all}"),
                "running" => {
                    assert!(all.contains("1%"), "{label}:\n{all}");
                    assert!(all.contains("Elapsed 1:21"), "{label}:\n{all}");
                }
                _ => {
                    assert!(all.contains("1%"), "{label}:\n{all}");
                    assert!(all.contains("Paused"), "{label}:\n{all}");
                }
            }
        }
    }

    #[test]
    fn phase_subtitle_tracks_current_phase() {
        let with = |scheduled, current| PrewarmProgress {
            scheduled,
            current,
            ..PrewarmProgress::default()
        };
        assert_eq!(
            phase_subtitle(&with(true, Some(PrewarmPhase::Compute))),
            "Compiling compute shaders\u{2026}"
        );
        for graphics in [
            PrewarmPhase::PreRast,
            PrewarmPhase::Frag,
            PrewarmPhase::DrawnMonolithic,
        ] {
            assert_eq!(
                phase_subtitle(&with(true, Some(graphics))),
                "Compiling graphics shaders\u{2026}"
            );
        }
        assert_eq!(
            phase_subtitle(&with(true, Some(PrewarmPhase::Loading))),
            "Getting ready\u{2026}"
        );
        assert_eq!(phase_subtitle(&with(true, None)), "Getting ready\u{2026}");
        assert_eq!(
            phase_subtitle(&with(false, Some(PrewarmPhase::Compute))),
            "Getting ready\u{2026}"
        );
        assert_eq!(
            phase_subtitle(&with(true, Some(PrewarmPhase::Finishing))),
            "Saving shaders\u{2026}"
        );
        for scheduled in [false, true] {
            assert_eq!(
                phase_subtitle(&with(scheduled, Some(PrewarmPhase::ResolveShaders))),
                "Preparing shaders\u{2026}"
            );
        }
    }

    #[test]
    fn resolve_stage_bar_is_determinate_until_split_rows_appear() {
        let mut p = PrewarmProgress {
            current: Some(PrewarmPhase::ResolveShaders),
            ..PrewarmProgress::default()
        };
        assert!(!shows_split_rows(&p));
        assert_eq!(p.fraction(), None);
        p.resolve = PhaseProgress { done: 500, total: 1000 };
        assert!(!shows_split_rows(&p));
        assert_eq!(p.fraction(), Some(0.10));
        p.scheduled = true;
        p.phases[0].total = 10;
        assert!(shows_split_rows(&p));
    }

    #[test]
    fn resolve_stage_reads_as_a_real_percent_not_getting_ready() {
        let mut p = PrewarmProgress {
            current: Some(PrewarmPhase::ResolveShaders),
            ..PrewarmProgress::default()
        };
        p.resolve = PhaseProgress { done: 500, total: 1000 };
        let m = model_with(running(p));
        let r = readout(&m);
        assert_eq!(r.percent, Some(10));
        assert_eq!(r.phase, "Preparing shaders\u{2026}");
    }

    #[test]
    fn resolve_stage_renders_totals_row_and_dev_phase_card() {
        let mut p = PrewarmProgress {
            current: Some(PrewarmPhase::ResolveShaders),
            scheduled: false,
            resolve: PhaseProgress { done: 42, total: 1000 },
            resolve_bytes: PhaseProgress { done: 25_000, total: 100_000 },
            ..PrewarmProgress::default()
        };
        let mut m = model_with(running(p.clone()));
        assert_eq!(totals(&m), (42, 1000));
        assert_eq!(readout(&m).percent, Some(5));

        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        assert_no_banned(&texts, "resolve shaders player mode");
        let all = joined(&texts);
        for needle in [
            "Resolving shaders",
            "(translating game shaders)",
            "42 / 1000",
            "42 / 1000 shaders",
        ] {
            assert!(all.contains(needle), "missing {needle:?} in:\n{all}");
        }

        m.state.developer_mode = true;
        let (dev_texts, _) = render(&m, &mut UiLocal::default(), show);
        let dev_all = joined(&dev_texts);
        for needle in [
            "00 \u{00B7} Resolve shaders",
            "RESOLVING",
            "42 / 1000 (25%)",
        ] {
            assert!(dev_all.contains(needle), "missing {needle:?} in:\n{dev_all}");
        }

        p.resolve.done = 1000;
        p.resolve_bytes.done = 100_000;
        p.scheduled = true;
        p.current = Some(PrewarmPhase::Compute);
        p.phases[0] = PhaseProgress { done: 5, total: 50 };
        m.prewarm = running(p);
        let (warm_texts, _) = render(&m, &mut UiLocal::default(), show);
        let warm_all = joined(&warm_texts);
        for needle in [
            "00 \u{00B7} Resolve shaders",
            "WARM",
            "1000 / 1000 (100%)",
        ] {
            assert!(warm_all.contains(needle), "missing {needle:?} in:\n{warm_all}");
        }
    }

    #[test]
    fn split_rows_keep_step_counters() {
        let m = model_with(running(split_progress(
            (120, 2682),
            (0, 11500),
            PrewarmPhase::Compute,
        )));
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        let all = joined(&texts);
        for needle in ["1/2", "Compute shaders", "2/2", "Graphics shaders"] {
            assert!(all.contains(needle), "missing {needle:?} in:\n{all}");
        }
        assert!(all.contains("Compiling compute shaders"), "{all}");
    }

    #[test]
    fn engine_updated_idle_card_offers_refresh() {
        let mut m = model_fixture();
        let mut c = m.cache.ready().cloned().expect("fixture cache report");
        c.readiness = CacheReadiness::NeedsSetup {
            reason: SetupReason::EngineUpdated,
        };
        m.cache = crate::model::Probe::Ready(c);
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        assert_no_banned(&texts, "engine updated idle");
        let all = joined(&texts);
        assert!(all.contains("UPDATE INSTALLED"), "{all}");
        assert!(all.contains(ENGINE_COPY), "{all}");
        assert!(all.contains("Refresh Shaders Now"), "{all}");
        assert!(!all.contains("Start Shader Setup"), "{all}");
        assert_eq!(
            click(&m, &mut UiLocal::default(), show, "Refresh Shaders Now"),
            vec![Action::StartPrewarm]
        );
    }

    #[test]
    fn finished_job_with_engine_updated_readiness_shows_refresh_not_ready() {
        let mut m = model_with(finished());
        let mut c = m.cache.ready().cloned().expect("fixture cache report");
        c.readiness = CacheReadiness::NeedsSetup {
            reason: SetupReason::EngineUpdated,
        };
        m.cache = crate::model::Probe::Ready(c);
        assert!(finished_is_stale(&m));
        assert_ne!(readout(&m).phase, "All shaders ready");
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        let all = joined(&texts);
        assert!(!all.contains("All shaders ready"), "{all}");
        assert!(!all.contains("SHADERS READY"), "{all}");
        assert!(all.contains("UPDATE INSTALLED"), "{all}");
        assert!(all.contains("Refresh Shaders Now"), "{all}");
        assert_eq!(
            click(&m, &mut UiLocal::default(), show, "Refresh Shaders Now"),
            vec![Action::StartPrewarm]
        );
    }

    #[test]
    fn running_footer_fits_default_and_min_window() {
        use crate::ui::fixtures::{Harness, find_text_clip};

        let mut m = model_with(running(split_progress(
            (120, 2682),
            (0, 11500),
            PrewarmPhase::Compute,
        )));
        m.screen = Screen::Shaders;
        for (w, h) in [(1440.0_f32, 900.0_f32), (1100.0, 720.0)] {
            let mut harness = Harness::new().with_size(w, h);
            let mut local = UiLocal::default();
            let mut out = Vec::new();
            let mut output = harness.frame(&m, &mut local, Vec::new(), &mut out);
            for _ in 0..3 {
                output = harness.frame(&m, &mut local, Vec::new(), &mut out);
            }
            let (text, clip) = find_text_clip(&output, "Enable Developer Mode")
                .unwrap_or_else(|| panic!("{w}x{h}: footer line not rendered"));
            assert!(clip.contains_rect(text), "{w}x{h}: clipped {text:?} in {clip:?}");
            assert!(
                text.bottom() <= h - 26.0,
                "{w}x{h}: footer line {text:?} overlaps the status bar"
            );
        }
    }

    #[test]
    fn failed_summary_card_does_not_count_untranslated_jobs_as_prepared() {
        let mut summary = PrewarmSummary::default();
        summary.compute = crate::model::PhaseCounts {
            total: 10,
            compiled: 5,
            persisted: 5,
            aliased: 0,
            skipped: 0,
        };
        summary.failed = 1;
        assert_eq!(summary_totals(&summary, false), (5, 10));
        let m = model_with(PrewarmJob::Failed {
            error: "1 shader failed".to_owned(),
            summary: Some(summary),
            exit: None,
        });
        assert_eq!(totals(&m), (5, 10));
    }
}
