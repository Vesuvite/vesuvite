use egui::text::{LayoutJob, TextFormat};
use egui::{
    Align, Color32, CornerRadius, Frame, Id, Layout, Margin, Pos2, Rect, RichText, ScrollArea,
    Sense, Stroke, StrokeKind, Ui, Vec2,
};

use crate::model::{
    Action, AppModel, BundleOutcome, BundleSource, LoadedProfile, PRIVACY_FOOTER, PRIVACY_SUB,
    PRIVACY_TITLE, Probe, ProfWindow, RedactionHit, ReportForm, ReportJob, ReportOptions,
    SettingsTab, ShaderRankEntry, Toast, Tone, UiLocal,
};
use crate::shader_ms::ShaderMsBasis;
use crate::theme::{self, ButtonKind, color, size};
use crate::veprof;

const INTRO: &str = "Experiencing a crash, stutter, or visual glitch? Package your recent logs into one zip file to share with the community or developers.";
const PROFILER_LABEL: &str =
    "Developer Profiler (.veprof Top-20 Shaders, 14-Phase Prep Breakdown & Diff)";
const PROFILER_LOCKED_TOAST: &str =
    "Turn on Developer Mode in Settings \u{2192} Advanced to use the profiler.";
const CAPTURES_EMPTY_COPY: &str = "No recordings found yet. Start one in-game from F10 \u{2192} Performance \u{2192} Profiler, or choose a recording manually.";
const CAPTURES_PLAYER_ERROR: &str =
    "Could not check your recordings folder right now. Try refreshing or choose a recording manually.";
const CAPTURES_PLAYER_LOAD_ERROR: &str = "The selected recording could not be read.";
const CAPTURES_DEV_LINK: &str = "Turn on Developer Mode in Settings for full inspection \u{2192}";
const TOP_N: usize = 20;
const PREVIEW_LINES: usize = 8;
const QUEUES: [(usize, &str); 5] = [
    (0, "All"),
    (1, "direct"),
    (2, "compute"),
    (3, "copy"),
    (4, "layer"),
];

pub fn show(ui: &mut Ui, model: &AppModel, local: &mut UiLocal, out: &mut Vec<Action>) {
    crate::ui::column(ui, size::FOCUS_COL_W, |ui| {
        hero_card(ui, model, local, out);
        ui.add_space(16.0);
        captures_card(ui, model, local, out);
        ui.add_space(16.0);
        developer_section(ui, model, local, out);
    });
}

pub fn options_from_form(form: &ReportForm, model: &AppModel) -> ReportOptions {
    ReportOptions {
        include_logs: form.logs,
        include_settings: form.settings,
        include_veprof: form
            .veprof
            .then(|| model.state.last_veprof.clone())
            .flatten()
            .filter(|p| p.is_file()),
        include_prof_summary: form.prof_summary,
    }
}

pub fn can_create(form: &ReportForm, model: &AppModel) -> bool {
    options_from_form(form, model).anything() && !matches!(model.report, ReportJob::Building { .. })
}

pub fn success_toast(o: &BundleOutcome) -> String {
    let name = o.path.file_name().map_or_else(
        || o.path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    format!("Saved {name} \u{2014} look through it before you send it. No game files included.")
}

fn temp_flag(ui: &Ui, key: &str) -> bool {
    ui.data(|d| d.get_temp::<bool>(Id::new(key)))
        .unwrap_or(false)
}

fn set_temp_flag(ui: &Ui, key: &str, value: bool) {
    ui.data_mut(|d| d.insert_temp(Id::new(key), value));
}

fn small_text(ui: &mut Ui, text: &str, ink: Color32) {
    ui.label(RichText::new(text).font(theme::sans(12.0)).color(ink));
}

fn recording_file(model: &AppModel) -> Option<(std::path::PathBuf, u64)> {
    let path = model.state.last_veprof.clone()?;
    let len = std::fs::metadata(&path).ok().filter(|m| m.is_file())?.len();
    Some((path, len))
}

fn fmt_bytes(len: u64) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    let b = len as f64;
    if b >= MIB {
        format!("{:.1} MB", b / MIB)
    } else {
        format!("{:.0} KB", (b / 1024.0).max(1.0))
    }
}

fn hero_card(ui: &mut Ui, model: &AppModel, local: &mut UiLocal, out: &mut Vec<Action>) {
    theme::card(ui, None, true, |ui| {
        ui.set_width(ui.available_width());
        ui.label(
            RichText::new("DIAGNOSTICS & SUPPORT")
                .font(theme::sans(11.0))
                .color(color::VES_300)
                .strong(),
        );
        ui.add_space(6.0);
        theme::heading(ui, 28.0, "Share Bug / Performance Report");
        ui.add_space(4.0);
        theme::body(ui, INTRO);
        ui.add_space(16.0);
        privacy_banner(ui);
        ui.add_space(18.0);
        theme::eyebrow(ui, "WHAT GETS PACKAGED");
        ui.add_space(4.0);
        checklist(ui, model, local, out);
        ui.add_space(16.0);
        actions_row(ui, model, local, out);
        ui.add_space(10.0);
        small_text(ui, PRIVACY_FOOTER, color::CALCITE_500);
        ui.add_space(14.0);
        redaction_preview(ui, model, out);
        report_state(ui, model, local, out);
    });
}

fn privacy_banner(ui: &mut Ui) {
    Frame::new()
        .fill(color::VES_900)
        .stroke(Stroke::new(1.0_f32, color::VES_500))
        .corner_radius(CornerRadius::same(size::R_CONTROL))
        .inner_margin(Margin::symmetric(18, 14))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(PRIVACY_TITLE)
                    .font(theme::sans(14.0))
                    .color(color::CALCITE_50)
                    .strong(),
            );
            small_text(ui, PRIVACY_SUB, color::VES_300);
        });
}

fn checklist_row(
    ui: &mut Ui,
    checked: &mut bool,
    enabled: bool,
    label: &str,
    meta: &str,
    meta_ink: Color32,
) {
    Frame::new()
        .fill(color::OBSIDIAN_850)
        .stroke(Stroke::new(1.0_f32, color::OBSIDIAN_700))
        .corner_radius(CornerRadius::same(size::R_CONTROL))
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                let ink = if *checked {
                    color::CALCITE_50
                } else {
                    color::CALCITE_300
                };
                ui.add_enabled(
                    enabled,
                    egui::Checkbox::new(
                        checked,
                        RichText::new(label).font(theme::sans(14.0)).color(ink),
                    ),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(meta)
                            .font(theme::sans(12.0))
                            .color(meta_ink)
                            .strong(),
                    );
                });
            });
        });
}

fn included(on: bool) -> (&'static str, Color32) {
    if on {
        ("Included", color::VES_300)
    } else {
        ("Excluded", color::CALCITE_500)
    }
}

fn checklist(ui: &mut Ui, model: &AppModel, local: &mut UiLocal, out: &mut Vec<Action>) {
    let form = &mut local.report_form;
    let (meta, ink) = included(form.logs);
    checklist_row(
        ui,
        &mut form.logs,
        true,
        "Recent crash & runtime logs",
        meta,
        ink,
    );
    let (meta, ink) = included(form.settings);
    checklist_row(
        ui,
        &mut form.settings,
        true,
        "Graphics & controller settings",
        meta,
        ink,
    );
    let recording = recording_file(model);
    let has_recording = recording.is_some();
    if !has_recording {
        form.veprof = false;
    }
    let (meta, ink) = match &recording {
        Some((_, len)) if form.veprof => (
            format!("Included \u{00B7} {}", fmt_bytes(*len)),
            color::VES_300,
        ),
        Some((_, len)) => (
            format!("Optional \u{00B7} {}", fmt_bytes(*len)),
            color::CALCITE_500,
        ),
        None => ("No recording yet".to_owned(), color::CALCITE_500),
    };
    checklist_row(
        ui,
        &mut form.veprof,
        has_recording,
        "Optional performance recording (.veprof)",
        &meta,
        ink,
    );
    ui.horizontal(|ui| {
        if theme::button(
            ui,
            ButtonKind::Link,
            "Choose a recording\u{2026}",
            Vec2::ZERO,
            true,
        )
        .clicked()
        {
            out.push(Action::PickVeprof);
        }
        if let Some((path, _)) = &recording {
            let label = if model.dev() {
                capture_basename(path)
            } else {
                player_selected_capture_label(path, &local.captures.files)
            };
            small_text(ui, &label, color::CALCITE_500);
        }
    });
    if model.dev() && form.veprof {
        let mut summary = form.prof_summary;
        if ui
            .checkbox(
                &mut summary,
                RichText::new("Also attach the profiler summary")
                    .font(theme::sans(13.0))
                    .color(color::CALCITE_300),
            )
            .changed()
        {
            form.prof_summary = summary;
        }
    }
}

fn actions_row(ui: &mut Ui, model: &AppModel, local: &UiLocal, out: &mut Vec<Action>) {
    let enabled = can_create(&local.report_form, model);
    ui.horizontal(|ui| {
        if theme::button(
            ui,
            ButtonKind::Primary,
            "Create Redacted Log Bundle",
            Vec2::new(288.0, 48.0),
            enabled,
        )
        .clicked()
        {
            out.push(Action::CreateBundle(options_from_form(
                &local.report_form,
                model,
            )));
        }
        let logs = model.paths.logs_dir();
        if theme::button(
            ui,
            ButtonKind::Secondary,
            "Open Logs Folder",
            Vec2::new(184.0, 48.0),
            logs.is_some(),
        )
        .clicked()
            && let Some(dir) = logs
        {
            out.push(Action::OpenFolder(dir));
        }
        small_text(
            ui,
            "Creates vesuvite-logs-*.zip for you to check and share",
            color::CALCITE_500,
        );
    });
}

fn redaction_preview(ui: &mut Ui, model: &AppModel, out: &mut Vec<Action>) {
    let open = temp_flag(ui, "report_preview_open");
    let count = model.redaction_preview.len();
    let summary = if count > 0 {
        format!("{count} sample lines")
    } else {
        String::new()
    };
    if theme::disclosure(
        ui,
        open,
        false,
        "Preview what gets replaced",
        "Hide what gets replaced",
        &summary,
    ) {
        set_temp_flag(ui, "report_preview_open", !open);
    }
    if !open {
        return;
    }
    theme::recessed(ui, |ui| {
        ui.set_width(ui.available_width());
        if model.redaction_preview.is_empty() {
            small_text(
                ui,
                "Refresh to see sample lines from your own logs.",
                color::CALCITE_300,
            );
        }
        for hit in model.redaction_preview.iter().take(PREVIEW_LINES) {
            small_text(
                ui,
                &format!("{} \u{00B7} line {}", hit.entry, hit.line_no),
                color::CALCITE_500,
            );
            ui.label(highlighted_job(hit, false));
        }
        ui.add_space(6.0);
        if theme::button(
            ui,
            ButtonKind::Subtle,
            "Refresh preview",
            Vec2::new(0.0, size::H_SM),
            true,
        )
        .clicked()
        {
            out.push(Action::PreviewRedaction);
        }
    });
}

fn char_safe(text: &str, a: usize, b: usize) -> Option<(usize, usize)> {
    (a < b && b <= text.len() && text.is_char_boundary(a) && text.is_char_boundary(b))
        .then_some((a, b))
}

fn highlight_ranges(hit: &RedactionHit, raw: bool) -> Vec<(usize, usize)> {
    let mut ranges: Vec<(usize, usize)> = if raw {
        hit.spans
            .iter()
            .filter_map(|&(a, b)| char_safe(&hit.raw, a, b))
            .collect()
    } else {
        vesuvite_core::redact::TOKENS
            .iter()
            .flat_map(|m| hit.redacted.match_indices(m).map(|(i, s)| (i, i + s.len())))
            .collect()
    };
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for r in ranges {
        match merged.last_mut() {
            Some(last) if r.0 < last.1 => last.1 = last.1.max(r.1),
            _ => merged.push(r),
        }
    }
    merged
}

fn highlighted_job(hit: &RedactionHit, raw: bool) -> LayoutJob {
    let text = if raw { &hit.raw } else { &hit.redacted };
    let plain = TextFormat {
        font_id: theme::mono(10.8),
        color: color::CALCITE_300,
        ..TextFormat::default()
    };
    let (fg, bg) = if raw {
        (color::OXIDE_300, color::OXIDE_HIGHLIGHT_22)
    } else {
        (color::VES_300, color::VES_HIGHLIGHT_22)
    };
    let marked = TextFormat {
        color: fg,
        background: bg,
        ..plain.clone()
    };
    let mut job = LayoutJob::default();
    let mut at = 0;
    for (a, b) in highlight_ranges(hit, raw) {
        let a = a.min(text.len());
        let b = b.min(text.len());
        if !text.is_char_boundary(a) || !text.is_char_boundary(b) || a < at {
            continue;
        }
        job.append(&text[at..a], 0.0, plain.clone());
        job.append(&text[a..b], 0.0, marked.clone());
        at = b;
    }
    job.append(&text[at..], 0.0, plain);
    job
}

fn report_state(ui: &mut Ui, model: &AppModel, local: &UiLocal, out: &mut Vec<Action>) {
    match &model.report {
        ReportJob::Idle => {}
        ReportJob::Building { step } => {
            ui.add_space(14.0);
            ui.horizontal(|ui| {
                ui.spinner();
                small_text(ui, step, color::CALCITE_300);
            });
        }
        ReportJob::Done(outcome) => {
            ui.add_space(14.0);
            done_row(ui, model, outcome, out);
        }
        ReportJob::Failed(error) => {
            ui.add_space(14.0);
            failed_row(ui, model, local, error, out);
        }
    }
}

fn done_row(ui: &mut Ui, model: &AppModel, o: &BundleOutcome, out: &mut Vec<Action>) {
    Frame::new()
        .fill(color::VES_900)
        .stroke(Stroke::new(1.0_f32, color::VES_500))
        .corner_radius(CornerRadius::same(size::R_CONTROL))
        .inner_margin(Margin::symmetric(18, 14))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new("Report ready to check")
                    .font(theme::sans(14.0))
                    .color(color::CALCITE_50)
                    .strong(),
            );
            let name = o.path.file_name().map_or_else(
                || o.path.display().to_string(),
                |n| n.to_string_lossy().into_owned(),
            );
            ui.label(
                RichText::new(name)
                    .font(theme::mono(12.5))
                    .color(color::VES_300),
            );
            ui.horizontal(|ui| {
                if theme::button(
                    ui,
                    ButtonKind::Secondary,
                    "Show in Folder",
                    Vec2::new(0.0, size::H_SM),
                    true,
                )
                .clicked()
                    && let Some(dir) = o.path.parent()
                {
                    out.push(Action::OpenFolder(dir.to_path_buf()));
                }
                if theme::button(
                    ui,
                    ButtonKind::Subtle,
                    "Copy Path",
                    Vec2::new(0.0, size::H_SM),
                    true,
                )
                .clicked()
                {
                    out.push(Action::Copy {
                        label: "Report path".to_owned(),
                        text: o.path.display().to_string(),
                    });
                }
            });
            for (name, reason) in &o.excluded {
                small_text(
                    ui,
                    &format!("{name} was not included: {reason}"),
                    color::MAGMA_300,
                );
            }
            match &o.source {
                BundleSource::Direct if model.dev() => small_text(
                    ui,
                    "Source: launcher (direct redacted collector)",
                    color::CALCITE_500,
                ),
                BundleSource::Direct => small_text(ui, "Source: launcher", color::CALCITE_500),
                BundleSource::ZipLogs { .. } => {
                    small_text(ui, "Source: vesuvite zip-logs", color::CALCITE_500)
                }
                BundleSource::LauncherOnly { reason } if model.dev() => small_text(
                    ui,
                    &format!("Source: launcher (zip-logs unavailable: {reason})"),
                    color::CALCITE_500,
                ),
                BundleSource::LauncherOnly { .. } => {
                    small_text(ui, "Source: launcher", color::CALCITE_500)
                }
            }
            if model.dev() {
                small_text(
                    ui,
                    &format!("{} redactions applied", o.total_redactions),
                    color::CALCITE_500,
                );
            }
        });
}

fn failed_row(ui: &mut Ui, model: &AppModel, local: &UiLocal, error: &str, out: &mut Vec<Action>) {
    let retry = theme::banner(
        ui,
        Tone::Error,
        "The report could not be created",
        "Nothing was uploaded. Your logs were not changed.",
        Some("Try Again"),
    );
    if retry.is_some_and(|r| r.clicked()) {
        out.push(Action::CreateBundle(options_from_form(
            &local.report_form,
            model,
        )));
    }
    let dev = model.dev();
    let open = temp_flag(ui, "report_error_open");
    if theme::disclosure(
        ui,
        open,
        dev,
        "Technical details",
        "Hide technical details",
        "",
    ) && !dev
    {
        set_temp_flag(ui, "report_error_open", !open);
    }
    if open || dev {
        theme::recessed(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(error)
                    .font(theme::mono(11.5))
                    .color(color::OXIDE_300),
            );
        });
    }
}

fn capture_basename(path: &std::path::Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| "recording.veprof".to_owned())
}

fn is_player_safe_filename(name: &str) -> bool {
    if name.is_empty() || name.contains(['/', '\\']) || name.chars().any(char::is_control) {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    !crate::model::PLAYER_BANLIST
        .iter()
        .any(|banned| name.contains(banned) || lower.contains(&banned.to_ascii_lowercase()))
}

fn player_capture_label(index: usize, path: &std::path::Path) -> String {
    let name = capture_basename(path);
    if is_player_safe_filename(&name) {
        name
    } else {
        format!("Capture #{}", index + 1)
    }
}

fn player_selected_capture_label(
    path: &std::path::Path,
    list: &[std::path::PathBuf],
) -> String {
    let name = capture_basename(path);
    if is_player_safe_filename(&name) {
        return name;
    }
    list.iter().position(|p| p.as_path() == path).map_or_else(
        || "Selected capture".to_owned(),
        |index| format!("Capture #{}", index + 1),
    )
}

fn is_selected_capture(model: &AppModel, path: &std::path::Path) -> bool {
    model.state.last_veprof.as_deref() == Some(path)
        || matches!(&model.profiler.current, Some(Probe::Ready(p)) if p.file.as_path() == path)
}

fn captures_card(ui: &mut Ui, model: &AppModel, local: &UiLocal, out: &mut Vec<Action>) {
    let dev = model.dev();
    let captures = &local.captures;
    let load_pending = matches!(model.profiler.current, Some(Probe::Pending));
    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                theme::eyebrow(ui, "CAPTURES");
                theme::heading(ui, 18.0, "Recent Performance Recordings");
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if theme::button(
                    ui,
                    ButtonKind::Subtle,
                    "Refresh",
                    Vec2::new(0.0, size::H_SM),
                    !captures.loading,
                )
                .clicked()
                {
                    out.push(Action::RefreshCaptures);
                }
                if captures.loading {
                    small_text(ui, "Scanning\u{2026}", color::CALCITE_300);
                    ui.spinner();
                }
            });
        });
        ui.add_space(8.0);
        if let Some(err) = &captures.error {
            if dev {
                let _ = theme::banner(ui, Tone::Error, "Could not scan captures", err, None);
            } else {
                let _ = theme::banner(
                    ui,
                    Tone::Error,
                    "Could not list recordings",
                    CAPTURES_PLAYER_ERROR,
                    None,
                );
            }
            ui.add_space(8.0);
        }
        if captures.files.is_empty() {
            if captures.loading {
                theme::recessed(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.spinner();
                        small_text(ui, "Scanning for recordings\u{2026}", color::CALCITE_300);
                    });
                });
            } else if captures.error.is_none() {
                theme::recessed(ui, |ui| {
                    ui.set_width(ui.available_width());
                    theme::body(ui, CAPTURES_EMPTY_COPY);
                });
            }
        } else {
            ScrollArea::vertical()
                .id_salt("report_captures_list")
                .max_height(220.0)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let action_label = if dev { "Open" } else { "Select" };
                    for (index, path) in captures.files.iter().enumerate() {
                        let selected = is_selected_capture(model, path);
                        let label = if dev {
                            capture_basename(path)
                        } else {
                            player_capture_label(index, path)
                        };
                        ui.push_id(Id::new(path), |ui| {
                            capture_row(ui, path, &label, selected, action_label, !load_pending, out);
                        });
                        ui.add_space(6.0);
                    }
                });
        }
        if !dev {
            player_capture_summary(ui, model, &captures.files, out);
        }
    });
}

fn capture_row(
    ui: &mut Ui,
    path: &std::path::Path,
    label: &str,
    selected: bool,
    action_label: &str,
    enabled: bool,
    out: &mut Vec<Action>,
) {
    let border = if selected {
        color::VES_500
    } else {
        color::OBSIDIAN_700
    };
    Frame::new()
        .fill(color::OBSIDIAN_850)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(size::R_CONTROL))
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(label)
                        .font(theme::mono(12.5))
                        .color(color::CALCITE_50),
                );
                if selected {
                    theme::dev_pill(ui, Tone::Warm, "Selected");
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if theme::button(
                        ui,
                        ButtonKind::Secondary,
                        action_label,
                        Vec2::new(0.0, size::H_SM),
                        enabled,
                    )
                    .clicked()
                    {
                        out.push(Action::OpenCapture(path.to_path_buf()));
                    }
                });
            });
        });
}

fn player_capture_summary(
    ui: &mut Ui,
    model: &AppModel,
    captures: &[std::path::PathBuf],
    out: &mut Vec<Action>,
) {
    match &model.profiler.current {
        None => {}
        Some(Probe::Pending) => {
            ui.add_space(10.0);
            theme::recessed(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.spinner();
                    small_text(ui, "Reading the selected recording\u{2026}", color::CALCITE_300);
                });
            });
        }
        Some(Probe::Failed(_)) => {
            ui.add_space(10.0);
            let _ = theme::banner(
                ui,
                Tone::Error,
                CAPTURES_PLAYER_LOAD_ERROR,
                "Choose another recording or refresh the list.",
                None,
            );
        }
        Some(Probe::Ready(profile)) => {
            ui.add_space(10.0);
            let h = &profile.summary.header;
            let state = if h.truncated || !h.finished {
                ("Truncated (partial)", Tone::Warning)
            } else {
                ("Finished", Tone::Warm)
            };
            let frames = profile.summary.whole_3d.frame_count;
            let frame_text = if frames == 1 {
                "1 3D frame".to_owned()
            } else {
                format!("{frames} 3D frames")
            };
            theme::recessed(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(player_selected_capture_label(&profile.file, captures))
                            .font(theme::mono(12.5))
                            .color(color::CALCITE_50)
                            .strong(),
                    );
                    theme::dev_pill(ui, state.1, state.0);
                    small_text(ui, &frame_text, color::CALCITE_300);
                });
            });
        }
    }
    ui.add_space(8.0);
    if theme::button(ui, ButtonKind::Link, CAPTURES_DEV_LINK, Vec2::ZERO, true).clicked() {
        out.push(Action::OpenSettingsTab(SettingsTab::Advanced));
    }
}

fn developer_section(ui: &mut Ui, model: &AppModel, local: &mut UiLocal, out: &mut Vec<Action>) {
    let dev = model.dev();
    if theme::disclosure(
        ui,
        false,
        dev,
        PROFILER_LABEL,
        PROFILER_LABEL,
        "Developer Mode",
    ) && !dev
    {
        out.push(Action::Toast(Toast {
            tone: Tone::Info,
            text: PROFILER_LOCKED_TOAST.to_owned(),
        }));
    }
    if !dev {
        return;
    }
    ui.add_space(12.0);
    profiler_header(ui, model, local, out);
    ui.add_space(12.0);
    match &model.profiler.current {
        None => {
            theme::recessed(ui, |ui| {
                ui.set_width(ui.available_width());
                theme::body(
                    ui,
                    "Open a .veprof recording to see frame times, the 20 slowest shaders and the CPU preparation breakdown.",
                );
            });
        }
        Some(Probe::Pending) => theme::body(ui, "Reading the recording\u{2026}"),
        Some(Probe::Failed(e)) => {
            let _ = theme::banner(ui, Tone::Error, "The recording could not be read", e, None);
        }
        Some(Probe::Ready(profile)) => {
            let baseline = match (&model.profiler.baseline, local.profiler_diff) {
                (Some(Probe::Ready(b)), true) => Some(b),
                _ => None,
            };
            profile_view(ui, model, local, profile, baseline, out);
        }
    }
    ui.add_space(12.0);
    raw_redacted_preview(ui, model, local, out);
    ui.add_space(8.0);
    if theme::button(
        ui,
        ButtonKind::Link,
        "Advanced / Developer settings \u{2192}",
        Vec2::ZERO,
        true,
    )
    .clicked()
    {
        out.push(Action::OpenSettingsTab(SettingsTab::Advanced));
    }
}

fn profiler_header(ui: &mut Ui, model: &AppModel, local: &mut UiLocal, out: &mut Vec<Action>) {
    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            if let Some(Probe::Ready(p)) = &model.profiler.current {
                let name = p
                    .file
                    .file_name()
                    .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                ui.label(
                    RichText::new(name)
                        .font(theme::mono(13.0))
                        .color(color::CALCITE_50)
                        .strong(),
                );
                let h = &p.summary.header;
                if h.truncated || !h.finished {
                    theme::dev_pill(ui, Tone::Warning, "TRUNCATED (SALVAGED)");
                } else {
                    theme::dev_pill(ui, Tone::Warm, "FINISHED");
                }
            }
            if theme::button(
                ui,
                ButtonKind::Secondary,
                "Open .veprof\u{2026}",
                Vec2::new(0.0, size::H_SM),
                true,
            )
            .clicked()
            {
                out.push(Action::PickVeprof);
            }
        });
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            theme::segmented(
                ui,
                &mut local.profiler_window,
                &[
                    (ProfWindow::WholeRun, "whole_3d"),
                    (ProfWindow::SteadyTail, "steady_tail (25%)"),
                ],
                true,
            );
            let mut diff = local.profiler_diff;
            if theme::toggle(ui, &mut diff, true).changed() {
                local.profiler_diff = diff;
            }
            small_text(ui, "Compare baseline", color::CALCITE_300);
            if local.profiler_diff {
                if theme::button(
                    ui,
                    ButtonKind::Subtle,
                    "Pick baseline\u{2026}",
                    Vec2::new(0.0, size::H_SM),
                    true,
                )
                .clicked()
                {
                    out.push(Action::PickBaselineVeprof);
                }
                if model.profiler.baseline.is_some()
                    && theme::button(
                        ui,
                        ButtonKind::Ghost,
                        "Clear baseline",
                        Vec2::new(0.0, size::H_SM),
                        true,
                    )
                    .clicked()
                {
                    out.push(Action::ClearBaseline);
                }
            }
            let ready = matches!(model.profiler.current, Some(Probe::Ready(_)));
            if theme::button(
                ui,
                ButtonKind::Subtle,
                "Export Perfetto",
                Vec2::new(0.0, size::H_SM),
                ready,
            )
            .clicked()
            {
                out.push(Action::ExportPerfetto);
            }
        });
        match &model.profiler.last_export {
            Some(Ok(path)) => {
                small_text(ui, &format!("Exported {}", path.display()), color::VES_300)
            }
            Some(Err(e)) => small_text(ui, &format!("Export failed: {e}"), color::OXIDE_300),
            None => {}
        }
        if let Some(Probe::Failed(e)) = &model.profiler.baseline {
            small_text(
                ui,
                &format!("Baseline could not be read: {e}"),
                color::OXIDE_300,
            );
        }
    });
}

fn num(v: f64, prec: usize) -> String {
    if v.is_finite() {
        format!("{v:.prec$}")
    } else {
        "\u{2014}".to_owned()
    }
}

fn gb(mb: u64) -> String {
    format!("{:.2} GB", mb as f64 / 1024.0)
}

fn delta_pill(ui: &mut Ui, base: f64, cand: f64, higher_is_better: bool, unit_pct: bool) {
    if !base.is_finite() || !cand.is_finite() {
        return;
    }
    let (text, improved) = if unit_pct {
        let Some(pct) = veprof::delta_pct(base, cand) else {
            return;
        };
        (format!("{pct:+.1}%"), (pct >= 0.0) == higher_is_better)
    } else {
        let d = cand - base;
        (format!("{d:+.2} ms"), (d >= 0.0) == higher_is_better)
    };
    theme::dev_pill(ui, if improved { Tone::Warm } else { Tone::Warning }, &text);
}

fn kpi_card(
    ui: &mut Ui,
    title: &str,
    value: &str,
    sub: &str,
    ink: Color32,
    delta: impl FnOnce(&mut Ui),
) {
    Frame::new()
        .fill(color::OBSIDIAN_850)
        .stroke(Stroke::new(1.0_f32, color::OBSIDIAN_700))
        .corner_radius(CornerRadius::same(size::R_CONTROL))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            theme::eyebrow(ui, title);
            ui.label(
                RichText::new(value)
                    .font(theme::mono(18.0))
                    .color(ink)
                    .strong(),
            );
            small_text(ui, sub, color::CALCITE_500);
            delta(ui);
        });
}

fn profile_view(
    ui: &mut Ui,
    model: &AppModel,
    local: &mut UiLocal,
    p: &LoadedProfile,
    base: Option<&LoadedProfile>,
    out: &mut Vec<Action>,
) {
    let _ = (model, out);
    let w = local.profiler_window;
    let k = veprof::kpis(&p.summary, w);
    let g = veprof::group(&p.summary, w);
    let bk = base.map(|b| veprof::kpis(&b.summary, w));
    let bg = base.map(|b| veprof::group(&b.summary, w));

    let h = &p.summary.header;
    if let Some(note) = veprof::forensics_note(h) {
        small_text(ui, &note, color::MAGMA_300);
        ui.add_space(6.0);
    }
    theme::recessed(ui, |ui| {
        ui.set_width(ui.available_width());
        theme::kv_row(ui, "GPU", &h.gpu_name, false);
        theme::kv_row(
            ui,
            "Driver",
            &format!("{} \u{00B7} {}", h.driver_version, h.vulkan_version),
            false,
        );
        theme::kv_row(
            ui,
            "Build",
            &format!("{} \u{00B7} {}", h.git_commit, h.build_profile),
            true,
        );
    });
    ui.add_space(10.0);

    ui.columns(4, |c| {
        kpi_card(
            &mut c[0],
            "FPS (p50)",
            &format!("{} FPS", num(k.fps, 1)),
            &format!("{} ms p50", num(k.p50_ms, 2)),
            color::CALCITE_50,
            |ui| {
                if let Some(b) = &bk {
                    delta_pill(ui, b.fps, k.fps, true, true);
                }
            },
        );
        kpi_card(
            &mut c[1],
            "p50 / p95 / p99",
            &format!(
                "{} / {} / {} ms",
                num(k.p50_ms, 1),
                num(k.p95_ms, 1),
                num(k.p99_ms, 1)
            ),
            "Target < 16.67 ms",
            color::CALCITE_50,
            |ui| {
                if let Some(b) = &bk {
                    delta_pill(ui, b.p99_ms, k.p99_ms, false, false);
                }
            },
        );
        let slow_ink = if k.slow_frames == 0 {
            color::VES_300
        } else {
            color::MAGMA_300
        };
        kpi_card(
            &mut c[2],
            "Slow frames",
            &format!("{} frames", k.slow_frames),
            &format!("Longest {} ms", num(k.longest_ms, 1)),
            slow_ink,
            |_| {},
        );
        kpi_card(
            &mut c[3],
            "Peak VRAM",
            &gb(k.vram_peak_mb),
            &format!("{} RSS", gb(k.rss_peak_mb)),
            color::QUARTZ_300,
            |_| {},
        );
    });
    ui.add_space(8.0);
    ui.columns(4, |c| {
        kpi_card(
            &mut c[0],
            "1% low",
            &format!("{} FPS", num(g.low_1pct_fps, 1)),
            "Slowest 1% of frames",
            color::CALCITE_50,
            |ui| {
                if let Some(b) = &bg {
                    delta_pill(ui, b.low_1pct_fps, g.low_1pct_fps, true, true);
                }
            },
        );
        kpi_card(
            &mut c[1],
            "0.1% low",
            &format!("{} FPS", num(g.low_0_1pct_fps, 1)),
            "Slowest 0.1% of frames",
            color::CALCITE_50,
            |ui| {
                if let Some(b) = &bg {
                    delta_pill(ui, b.low_0_1pct_fps, g.low_0_1pct_fps, true, true);
                }
            },
        );
        kpi_card(
            &mut c[2],
            "Prep (mean)",
            &format!("{} ms", num(g.prep_ms_mean, 2)),
            &format!("p95 {} ms", num(g.prep_ms_p95, 2)),
            color::CALCITE_50,
            |ui| {
                if let Some(b) = &bg {
                    delta_pill(ui, b.prep_ms_mean, g.prep_ms_mean, false, false);
                }
            },
        );
        kpi_card(
            &mut c[3],
            "Draws / frame",
            &num(g.mean_draws, 0),
            &format!("{} dispatches", num(g.mean_dispatches, 0)),
            color::CALCITE_50,
            |_| {},
        );
    });
    ui.add_space(12.0);
    top_shaders(ui, local, p);
    ui.add_space(12.0);
    phase_breakdown(ui, local, g, bg);
    ui.add_space(12.0);
    slow_frames(ui, p);
}

fn queue_color(queue: &str) -> Color32 {
    match queue {
        "direct" => color::QUEUE_DIRECT,
        "compute" => color::QUEUE_COMPUTE,
        "copy" => color::QUEUE_COPY,
        "layer" => color::QUEUE_LAYER,
        _ => color::CALCITE_500,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SortKey {
    Rank,
    Avg,
    Pct,
    Invocations,
    Longest,
    Total,
}

const SORT_COLUMNS: [(SortKey, &str, f32); 8] = [
    (SortKey::Rank, "#", 0.0),
    (SortKey::Rank, "SHADER HASH", 0.05),
    (SortKey::Rank, "QUEUE", 0.27),
    (SortKey::Avg, "GPU MS/FRAME", 0.38),
    (SortKey::Pct, "% GPU", 0.62),
    (SortKey::Invocations, "INVOCATIONS", 0.72),
    (SortKey::Longest, "LONGEST", 0.85),
    (SortKey::Total, "TOTAL MS", 0.93),
];

fn sort_entries(entries: &mut [&ShaderRankEntry], key: SortKey, basis: ShaderMsBasis) {
    let f = |e: &ShaderRankEntry| match key {
        SortKey::Rank => -(e.rank as f64),
        SortKey::Avg => basis.ms(e),
        SortKey::Pct => e.pct_gpu_time,
        SortKey::Invocations => e.invocations as f64,
        SortKey::Longest => e.longest_ms,
        SortKey::Total => e.gpu_ms_total,
    };
    let f = |e: &ShaderRankEntry| {
        Some(f(e))
            .filter(|v| !v.is_nan())
            .unwrap_or(f64::NEG_INFINITY)
    };
    entries.sort_by(|a, b| f(b).total_cmp(&f(a)));
}

fn top_shaders(ui: &mut Ui, local: &mut UiLocal, p: &LoadedProfile) {
    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        theme::eyebrow(ui, "Top 20 shaders by GPU time");
        let mut idx = QUEUES
            .iter()
            .position(|(_, q)| Some(*q) == local.profiler_queue.as_deref())
            .unwrap_or(0);
        if theme::segmented(ui, &mut idx, &QUEUES, true) {
            local.profiler_queue = (idx > 0).then(|| QUEUES[idx].1.to_owned());
        }
        ui.add_space(8.0);
        let sort_id = Id::new("report_top_sort");
        let mut key = ui.data(|d| d.get_temp::<u8>(sort_id)).unwrap_or(0);
        let sort_key = SORT_COLUMNS
            .iter()
            .map(|c| c.0)
            .nth(usize::from(key).min(SORT_COLUMNS.len() - 1))
            .unwrap_or(SortKey::Rank);
        let basis = ShaderMsBasis::of(&p.top);
        let mut entries = veprof::filter_queue(&p.top, local.profiler_queue.as_deref());
        entries.truncate(TOP_N);
        sort_entries(&mut entries, sort_key, basis);
        let max_avg = entries
            .iter()
            .map(|e| basis.ms(e))
            .filter(|v| v.is_finite())
            .fold(0.0_f64, f64::max);

        let width = ui.available_width();
        let (head, _) = ui.allocate_exact_size(Vec2::new(width, 24.0), Sense::hover());
        ui.painter()
            .rect_filled(head, CornerRadius::same(4), color::OBSIDIAN_850);
        for (i, (col_key, title, frac)) in SORT_COLUMNS.iter().enumerate() {
            let title = if *col_key == SortKey::Avg {
                basis.column()
            } else {
                title
            };
            let x = head.left() + width * frac + 8.0;
            let w = (width * 0.1).max(40.0);
            let cell =
                Rect::from_min_size(Pos2::new(x - 4.0, head.top()), Vec2::new(w, head.height()));
            let resp = ui.interact(cell, Id::new(("report_top_head", i)), Sense::click());
            let active = *col_key == sort_key && (*col_key != SortKey::Rank || i < 2);
            let ink = if active {
                color::VES_300
            } else {
                color::CALCITE_500
            };
            let g = ui
                .painter()
                .layout_no_wrap(title.to_owned(), theme::sans(10.0), ink);
            ui.painter()
                .galley(Pos2::new(x, head.center().y - g.size().y * 0.5), g, ink);
            if resp.clicked() {
                key = SORT_COLUMNS
                    .iter()
                    .position(|c| c.0 == *col_key)
                    .unwrap_or(0) as u8;
                ui.data_mut(|d| d.insert_temp(sort_id, key));
            }
        }
        Frame::new()
            .fill(color::OBSIDIAN_950)
            .corner_radius(CornerRadius::same(4))
            .show(ui, |ui| {
                ScrollArea::vertical()
                    .max_height(224.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 0.0;
                        if entries.is_empty() {
                            theme::body(ui, "No shaders recorded for this queue.");
                        }
                        for (row, e) in entries.iter().enumerate() {
                            shader_row(ui, row, e, basis.ms(e), max_avg);
                        }
                    });
            });
    });
}

fn shader_row(ui: &mut Ui, row: usize, e: &ShaderRankEntry, ms: f64, max_avg: f64) {
    let width = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 22.0), Sense::hover());
    let painter = ui.painter();
    if resp.hovered() {
        painter.rect_filled(rect, CornerRadius::ZERO, color::OBSIDIAN_750);
    } else if row % 2 == 1 {
        painter.rect_filled(
            rect,
            CornerRadius::ZERO,
            color::OBSIDIAN_850.gamma_multiply(0.55),
        );
    }
    let put = |frac: f32, text: String, ink: Color32| {
        let g = painter.layout_no_wrap(text, theme::mono(11.0), ink);
        painter.galley(
            Pos2::new(
                rect.left() + width * frac + 8.0,
                rect.center().y - g.size().y * 0.5,
            ),
            g,
            ink,
        );
    };
    put(0.0, e.rank.to_string(), color::CALCITE_500);
    put(0.05, e.shader.clone(), color::CALCITE_50);
    let qc = queue_color(&e.queue);
    let qg = painter.layout_no_wrap(e.queue.clone(), theme::mono(10.0), qc);
    let qrect = Rect::from_min_size(
        Pos2::new(rect.left() + width * 0.27 + 4.0, rect.center().y - 8.0),
        Vec2::new(qg.size().x + 10.0, 16.0),
    );
    painter.rect_filled(
        qrect,
        CornerRadius::same(size::R_PILL_SHARP),
        qc.gamma_multiply(0.18),
    );
    painter.galley(qrect.center() - qg.size() * 0.5, qg, qc);
    let bar_w = width * 0.14;
    let frac = if max_avg > 0.0 && ms.is_finite() {
        (ms / max_avg) as f32
    } else {
        0.0
    };
    let bar_x = rect.left() + width * 0.38 + 8.0;
    painter.rect_filled(
        Rect::from_min_size(
            Pos2::new(bar_x, rect.center().y - 3.0),
            Vec2::new(bar_w, 6.0),
        ),
        CornerRadius::same(3),
        color::OBSIDIAN_800,
    );
    painter.rect_filled(
        Rect::from_min_size(
            Pos2::new(bar_x, rect.center().y - 3.0),
            Vec2::new((bar_w * frac).max(1.0), 6.0),
        ),
        CornerRadius::same(3),
        qc,
    );
    put(0.38 + 0.15, num(ms, 3), color::CALCITE_300);
    put(
        0.62,
        format!("{}%", num(e.pct_gpu_time, 1)),
        color::CALCITE_300,
    );
    put(0.72, e.invocations.to_string(), color::CALCITE_300);
    let slow = e.longest_ms > 1.3;
    put(
        0.85,
        num(e.longest_ms, 2),
        if slow {
            color::MAGMA_300
        } else {
            color::CALCITE_300
        },
    );
    put(0.93, num(e.gpu_ms_total, 1), color::CALCITE_300);
}

fn phase_breakdown(
    ui: &mut Ui,
    local: &mut UiLocal,
    g: &crate::model::FrameGroupStats,
    base: Option<&crate::model::FrameGroupStats>,
) {
    let segs = veprof::phase_segments(g);
    let base_segs = base.map(veprof::phase_segments);
    let total: f64 = segs.iter().map(|s| s.2).sum();
    let max = segs.iter().map(|s| s.2).fold(0.0_f64, f64::max);
    let mut hovered = None;
    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        theme::eyebrow(ui, "14-Phase PrepPhaseBreakdown");
        ui.horizontal(|ui| {
            theme::heading(ui, 16.0, "CPU Frame Preparation");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{} ms total", num(total, 2)))
                        .font(theme::mono(13.0))
                        .color(color::QUARTZ_300)
                        .strong(),
                );
            });
        });
        ui.add_space(8.0);
        let (bar, resp) = ui.allocate_exact_size(
            Vec2::new(ui.available_width(), size::PROGRESS_H),
            Sense::hover(),
        );
        let pointer = resp.hover_pos();
        let mut x = bar.left();
        for &(i, _, ms) in &segs {
            let w = if total > 0.0 {
                bar.width() * (ms / total) as f32
            } else {
                0.0
            };
            let seg = Rect::from_min_size(Pos2::new(x, bar.top()), Vec2::new(w, bar.height()));
            if pointer.is_some_and(|p| w > 0.0 && p.x >= seg.left() && p.x < seg.right()) {
                hovered = Some(i);
            }
            let dim = local.hovered_phase.is_some_and(|h| h != i);
            let c = color::PREP_PHASES[i];
            ui.painter().rect_filled(
                seg,
                CornerRadius::ZERO,
                if dim { c.gamma_multiply(0.32) } else { c },
            );
            x += w;
        }
        ui.painter().rect_stroke(
            bar,
            CornerRadius::same(3),
            Stroke::new(1.0_f32, color::OBSIDIAN_700),
            StrokeKind::Inside,
        );
        ui.add_space(10.0);
        ui.columns(2, |cols| {
            for (col, chunk) in cols.iter_mut().zip(segs.chunks(7)) {
                for &(i, name, ms) in chunk {
                    let (rect, resp) = col.allocate_exact_size(
                        Vec2::new(col.available_width(), 22.0),
                        Sense::hover(),
                    );
                    if resp.hovered() {
                        hovered = Some(i);
                    }
                    let active = local.hovered_phase == Some(i);
                    let dim = local.hovered_phase.is_some_and(|h| h != i);
                    let c = color::PREP_PHASES[i];
                    let c = if dim { c.gamma_multiply(0.32) } else { c };
                    let painter = col.painter();
                    if active {
                        painter.rect_filled(rect, CornerRadius::same(4), color::OBSIDIAN_750);
                    }
                    painter.rect_filled(
                        Rect::from_center_size(
                            Pos2::new(rect.left() + 8.0, rect.center().y),
                            Vec2::splat(7.0),
                        ),
                        CornerRadius::same(2),
                        c,
                    );
                    let ng = painter.layout_no_wrap(
                        name.to_owned(),
                        theme::mono(11.0),
                        color::CALCITE_300,
                    );
                    painter.galley(
                        Pos2::new(rect.left() + 20.0, rect.center().y - ng.size().y * 0.5),
                        ng,
                        color::CALCITE_300,
                    );
                    let bar_x = rect.left() + rect.width() * 0.34;
                    let bar_w = rect.width() * 0.32;
                    let frac = if max > 0.0 { (ms / max) as f32 } else { 0.0 };
                    painter.rect_filled(
                        Rect::from_min_size(
                            Pos2::new(bar_x, rect.center().y - 3.0),
                            Vec2::new(bar_w, 6.0),
                        ),
                        CornerRadius::same(3),
                        color::OBSIDIAN_950,
                    );
                    painter.rect_filled(
                        Rect::from_min_size(
                            Pos2::new(bar_x, rect.center().y - 3.0),
                            Vec2::new((bar_w * frac).max(1.0), 6.0),
                        ),
                        CornerRadius::same(3),
                        c,
                    );
                    let vg = painter.layout_no_wrap(
                        format!("{} ms", num(ms, 2)),
                        theme::mono(11.0),
                        color::CALCITE_50,
                    );
                    painter.galley(
                        Pos2::new(bar_x + bar_w + 8.0, rect.center().y - vg.size().y * 0.5),
                        vg,
                        color::CALCITE_50,
                    );
                    if let Some(bs) = &base_segs {
                        let d = ms - bs[i].2;
                        if d.abs() >= 0.005 {
                            let ink = if d < 0.0 {
                                color::VES_300
                            } else {
                                color::MAGMA_300
                            };
                            let dg =
                                painter.layout_no_wrap(format!("{d:+.2}"), theme::mono(10.0), ink);
                            painter.galley(
                                Pos2::new(
                                    rect.right() - dg.size().x - 4.0,
                                    rect.center().y - dg.size().y * 0.5,
                                ),
                                dg,
                                ink,
                            );
                        }
                    }
                }
            }
        });
    });
    local.hovered_phase = hovered;
}

fn slow_frames(ui: &mut Ui, p: &LoadedProfile) {
    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        theme::eyebrow(ui, "Slow-frame triggers");
        if p.summary.slow_frames.is_empty() {
            theme::body(ui, "No slow frames in this recording.");
        }
        for f in p.summary.slow_frames.iter().take(8) {
            theme::kv_row(
                ui,
                &format!("Frame {} \u{00B7} {}", f.frame_index, f.trigger_reason),
                &format!(
                    "{} ms \u{00B7} prep {} \u{00B7} sync {} \u{00B7} present {}",
                    num(f.frame_ms, 1),
                    num(f.trigger_prep_ms, 1),
                    num(f.trigger_sync_ms, 1),
                    num(f.trigger_present_wait_ms, 1)
                ),
                true,
            );
        }
    });
}

fn raw_redacted_preview(ui: &mut Ui, model: &AppModel, local: &mut UiLocal, out: &mut Vec<Action>) {
    theme::card(ui, None, false, |ui| {
        ui.set_width(ui.available_width());
        theme::eyebrow(ui, "Raw vs Redacted preview");
        ui.horizontal(|ui| {
            theme::segmented(
                ui,
                &mut local.redaction_raw,
                &[(true, "Raw"), (false, "Redacted")],
                true,
            );
            if theme::button(
                ui,
                ButtonKind::Subtle,
                "Refresh preview",
                Vec2::new(0.0, size::H_SM),
                true,
            )
            .clicked()
            {
                out.push(Action::PreviewRedaction);
            }
        });
        ui.add_space(6.0);
        Frame::new()
            .fill(color::OBSIDIAN_950)
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                if model.redaction_preview.is_empty() {
                    small_text(
                        ui,
                        "No sample lines yet. Press Refresh preview.",
                        color::CALCITE_500,
                    );
                }
                for hit in model.redaction_preview.iter().take(12) {
                    small_text(
                        ui,
                        &format!("{} \u{00B7} line {}", hit.entry, hit.line_no),
                        color::CALCITE_500,
                    );
                    ui.label(highlighted_job(hit, local.redaction_raw));
                }
            });
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        BundleEntryInfo, EntryCategory, FrameGroupStats, HeaderSummary, LauncherState,
        LoadedProfile, PLAYER_BANLIST, PREP_PHASE_NAMES, PrepPhaseStat, ProfilerState,
        SlowFrameSummary, SummaryReport, TopShadersReport,
    };
    use crate::ui::fixtures::model_fixture;
    use crate::ui::prewarm::test_support::{assert_no_banned, click, joined, render};

    fn form(logs: bool, settings: bool, veprof: bool) -> ReportForm {
        ReportForm {
            logs,
            settings,
            veprof,
            prof_summary: false,
        }
    }

    fn outcome() -> BundleOutcome {
        BundleOutcome {
            path: "/tmp/reports/vesuvite-logs-1700000000.zip".into(),
            source: BundleSource::ZipLogs {
                original: "/tmp/reports/vesuvite-logs-1700000000.zip".into(),
            },
            entries: vec![BundleEntryInfo {
                name: "logs/a.log".to_owned(),
                category: EntryCategory::Logs,
                bytes: 10,
                redactions: 2,
            }],
            excluded: vec![(
                "veprof/session.veprof".to_owned(),
                "contains a home-folder path".to_owned(),
            )],
            total_redactions: 2,
        }
    }

    fn profile() -> LoadedProfile {
        let group = FrameGroupStats {
            label: "steady_tail".to_owned(),
            fps: 118.4,
            frame_ms_p50: 8.45,
            frame_ms_p95: 10.14,
            frame_ms_p99: 12.85,
            frame_ms_max: 14.2,
            low_1pct_fps: 90.0,
            low_0_1pct_fps: 70.0,
            prep_ms_mean: 1.5,
            mean_draws: 1200.0,
            prep_phases: PREP_PHASE_NAMES
                .iter()
                .enumerate()
                .map(|(i, n)| PrepPhaseStat {
                    name: (*n).to_owned(),
                    mean_ms: 0.1 + i as f64 * 0.01,
                    p50_ms: 0.1,
                })
                .collect(),
            ..FrameGroupStats::default()
        };
        let entries = (0..25)
            .map(|i| ShaderRankEntry {
                rank: i + 1,
                shader: format!("0xDEAD{i:04X}"),
                queue: ["direct", "compute", "copy", "layer"][i % 4].to_owned(),
                gpu_ms_total: 100.0 - i as f64,
                avg_gpu_ms_per_frame: 2.0 - i as f64 * 0.05,
                pct_gpu_time: 10.0 - i as f64 * 0.2,
                invocations: 100 + i as u64,
                longest_ms: if i == 0 { 2.5 } else { 0.5 },
                ..ShaderRankEntry::default()
            })
            .collect();
        LoadedProfile {
            file: "/tmp/rec/session-test.veprof".into(),
            summary: SummaryReport {
                header: HeaderSummary {
                    gpu_name: "Test GPU".to_owned(),
                    finished: true,
                    ..HeaderSummary::default()
                },
                whole_3d: group.clone(),
                steady_tail: group,
                slow_frames: vec![SlowFrameSummary {
                    frame_index: 42,
                    frame_ms: 61.4,
                    trigger_reason: "prep".to_owned(),
                    ..SlowFrameSummary::default()
                }],
                ..SummaryReport::default()
            },
            top: TopShadersReport {
                entries,
                ..TopShadersReport::default()
            },
        }
    }

    fn dev_model() -> AppModel {
        let mut m = model_fixture();
        m.state = LauncherState {
            developer_mode: true,
            ..m.state.clone()
        };
        m
    }

    #[test]
    fn can_create_requires_any_and_not_building() {
        let mut m = model_fixture();
        assert!(can_create(&form(true, false, false), &m));
        assert!(!can_create(&form(false, false, false), &m));
        assert!(!can_create(&form(false, false, true), &m));
        m.report = ReportJob::Building {
            step: "Collecting logs\u{2026}".to_owned(),
        };
        assert!(!can_create(&form(true, true, false), &m));
    }

    #[test]
    fn options_from_form_attaches_existing_recording_only() {
        let dir = std::env::temp_dir().join(format!("vesuvite-report-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("a.veprof");
        std::fs::write(&file, b"x").unwrap();
        let mut m = model_fixture();
        m.state.last_veprof = Some(file.clone());
        let o = options_from_form(&form(true, true, true), &m);
        assert_eq!(o.include_veprof, Some(file.clone()));
        assert!(o.include_logs && o.include_settings);
        assert_eq!(
            options_from_form(&form(true, true, false), &m).include_veprof,
            None
        );
        m.state.last_veprof = Some(dir.join("missing.veprof"));
        assert_eq!(
            options_from_form(&form(true, true, true), &m).include_veprof,
            None
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn veprof_row_disabled_without_recording() {
        let m = model_fixture();
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        let all = joined(&texts);
        assert!(all.contains("No recording yet"));
        assert!(all.contains("Optional performance recording (.veprof)"));
        let mut local = UiLocal {
            report_form: form(true, true, true),
            ..UiLocal::default()
        };
        let _ = render(&m, &mut local, show);
        assert!(!local.report_form.veprof);
    }

    #[test]
    fn success_toast_copy() {
        assert_eq!(
            success_toast(&outcome()),
            "Saved vesuvite-logs-1700000000.zip \u{2014} look through it before you send it. No game files included."
        );
    }

    #[test]
    fn hero_copy_and_create_action() {
        let m = model_fixture();
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        let all = joined(&texts);
        for needle in [
            "Share Bug / Performance Report",
            vesuvite_core::redact::PROMISE,
            "Not looked for: e-mail and IP addresses",
            "Never includes game files, saves, or shader caches.",
            "WHAT GETS PACKAGED",
            "Recent crash & runtime logs",
            "Graphics & controller settings",
            "Create Redacted Log Bundle",
            "Open Logs Folder",
            "Creates vesuvite-logs-*.zip for you to check and share",
            "Saved on your PC. Nothing is uploaded until you choose to share the file.",
        ] {
            assert!(all.contains(needle), "missing {needle:?}");
        }
        let actions = click(
            &m,
            &mut UiLocal::default(),
            show,
            "Create Redacted Log Bundle",
        );
        assert_eq!(
            actions,
            vec![Action::CreateBundle(ReportOptions {
                include_logs: true,
                include_settings: true,
                include_veprof: None,
                include_prof_summary: false,
            })]
        );
        assert_eq!(
            click(&m, &mut UiLocal::default(), show, "Choose a recording"),
            vec![Action::PickVeprof]
        );
    }

    fn direct_outcome() -> BundleOutcome {
        BundleOutcome {
            source: BundleSource::Direct,
            ..outcome()
        }
    }

    #[test]
    fn player_mode_has_no_banned_text() {
        let states = [
            ReportJob::Idle,
            ReportJob::Building {
                step: "Collecting logs\u{2026}".to_owned(),
            },
            ReportJob::Done(outcome()),
            ReportJob::Done(direct_outcome()),
            ReportJob::Failed("zip-logs exited 1 with VSV_X --console".to_owned()),
        ];
        for job in states {
            let mut m = model_fixture();
            m.report = job;
            let (texts, _) = render(&m, &mut UiLocal::default(), show);
            assert_no_banned(&texts, "report");
            let all = joined(&texts);
            assert!(!all.contains("whole_3d") && !all.contains("PrepPhaseBreakdown"));
        }
        assert!(!PLAYER_BANLIST.is_empty());
    }

    #[test]
    fn done_state_renders_direct_source_for_player_and_dev() {
        let mut player = model_fixture();
        player.report = ReportJob::Done(direct_outcome());
        let (player_texts, _) = render(&player, &mut UiLocal::default(), show);
        assert_no_banned(&player_texts, "report-direct");
        let player_all = joined(&player_texts);
        assert!(player_all.contains("Source: launcher"));
        assert!(!player_all.contains("direct redacted collector"));

        let mut dev = dev_model();
        dev.report = ReportJob::Done(direct_outcome());
        let (dev_texts, _) = render(&dev, &mut UiLocal::default(), show);
        let dev_all = joined(&dev_texts);
        assert!(dev_all.contains("Source: launcher (direct redacted collector)"));
    }

    #[test]
    fn done_state_has_persistent_actions() {
        let mut m = model_fixture();
        m.report = ReportJob::Done(outcome());
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        let all = joined(&texts);
        assert!(all.contains("vesuvite-logs-1700000000.zip"));
        assert!(all.contains("Source: vesuvite zip-logs"));
        assert!(
            all.contains("veprof/session.veprof was not included: contains a home-folder path")
        );
        assert_eq!(
            click(&m, &mut UiLocal::default(), show, "Copy Path"),
            vec![Action::Copy {
                label: "Report path".to_owned(),
                text: "/tmp/reports/vesuvite-logs-1700000000.zip".to_owned(),
            }]
        );
        assert_eq!(
            click(&m, &mut UiLocal::default(), show, "Show in Folder"),
            vec![Action::OpenFolder("/tmp/reports".into())]
        );
    }

    #[test]
    fn failed_state_retries() {
        let mut m = model_fixture();
        m.report = ReportJob::Failed("boom".to_owned());
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        assert!(!joined(&texts).contains("boom"));
        let actions = click(&m, &mut UiLocal::default(), show, "Try Again");
        assert!(matches!(actions.as_slice(), [Action::CreateBundle(_)]));
        let mut dev = dev_model();
        dev.report = ReportJob::Failed("boom".to_owned());
        let (texts, _) = render(&dev, &mut UiLocal::default(), show);
        assert!(joined(&texts).contains("boom"));
    }

    #[test]
    fn redaction_preview_is_redacted_only_and_refreshable() {
        let mut m = model_fixture();
        m.redaction_preview = vec![RedactionHit {
            entry: "logs/a.log".to_owned(),
            line_no: 3,
            raw: "cache = /home/alex/.cache".to_owned(),
            redacted: "cache = /home/<user>/.cache".to_owned(),
            spans: vec![(13, 17)],
        }];
        set_open_and_check(&m);
    }

    fn set_open_and_check(m: &AppModel) {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let mut local = UiLocal::default();
        let actions = click(m, &mut local, show, "Preview what gets replaced");
        assert!(actions.is_empty());
        let (texts, _) = render(m, &mut local, show);
        assert!(!joined(&texts).contains("alex"));
    }

    #[test]
    fn highlight_ranges_follow_raw_spans_and_markers() {
        let hit = RedactionHit {
            entry: "e".to_owned(),
            line_no: 1,
            raw: "/home/alex/x".to_owned(),
            redacted: "/home/<user>/x".to_owned(),
            spans: vec![(6, 10), (8, 12), (99, 120)],
        };
        assert_eq!(highlight_ranges(&hit, true), vec![(6, 12)]);
        assert_eq!(highlight_ranges(&hit, false), vec![(6, 12)]);
    }

    #[test]
    fn locked_profiler_toasts_in_player_mode() {
        let m = model_fixture();
        let actions = click(&m, &mut UiLocal::default(), show, "Developer Profiler");
        assert!(matches!(
            actions.as_slice(),
            [Action::Toast(t)] if t.text == PROFILER_LOCKED_TOAST
        ));
    }

    #[test]
    fn dev_mode_reveals_profiler_with_14_phases_and_top_20() {
        let mut m = dev_model();
        m.profiler = ProfilerState {
            current: Some(Probe::Ready(profile())),
            baseline: Some(Probe::Ready(profile())),
            last_export: None,
        };
        let mut local = UiLocal {
            profiler_diff: true,
            ..UiLocal::default()
        };
        let (texts, _) = render(&m, &mut local, show);
        let all = joined(&texts);
        for needle in [
            "FINISHED",
            "FPS (p50)",
            "118.4 FPS",
            "p50 / p95 / p99",
            "1% low",
            "0.1% low",
            "Prep (mean)",
            "Draws / frame",
            "Test GPU",
            "14-Phase PrepPhaseBreakdown",
            "CPU Frame Preparation",
            "0xDEAD0000",
            "0xDEAD0013",
            "Frame 42",
            "Raw vs Redacted preview",
            "Compare baseline",
            "Export Perfetto",
            "Advanced / Developer settings",
        ] {
            assert!(all.contains(needle), "missing {needle:?}");
        }
        for name in PREP_PHASE_NAMES {
            assert!(all.contains(name), "missing phase {name}");
        }
        assert!(!all.contains("0xDEAD0014"), "only the top 20 rows render");
    }

    #[test]
    fn top_shaders_label_names_the_frame_basis_shown() {
        let mut m = dev_model();
        let mut p = profile();
        m.profiler.current = Some(Probe::Ready(p.clone()));
        let all = joined(&render(&m, &mut UiLocal::default(), show).0);
        assert!(all.contains("GPU MS/FRAME (ALL)") && all.contains("2.000"));
        assert!(!all.contains("GPU MS/3D FRAME"));

        p.top.frames_3d = 60;
        p.top.entries[0].ms_per_3d_frame = 7.125;
        m.profiler.current = Some(Probe::Ready(p.clone()));
        let all = joined(&render(&m, &mut UiLocal::default(), show).0);
        assert!(all.contains("GPU MS/3D FRAME") && all.contains("7.125"));
        assert!(!all.contains("GPU MS/FRAME (ALL)") && !all.contains("2.000"));
        assert!(!all.contains("APPROX"));

        p.top.approx = true;
        m.profiler.current = Some(Probe::Ready(p));
        let all = joined(&render(&m, &mut UiLocal::default(), show).0);
        assert!(all.contains("GPU MS/3D FRAME (APPROX)"));
    }

    #[test]
    fn forensics_capture_shows_frame_time_note() {
        const NOTE: &str = "not a clean performance measurement";
        let mut m = dev_model();
        for (capture_inputs, breadcrumbs) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            let mut p = profile();
            p.summary.header.capture_inputs = capture_inputs;
            p.summary.header.breadcrumbs = breadcrumbs;
            m.profiler.current = Some(Probe::Ready(p));
            let all = joined(&render(&m, &mut UiLocal::default(), show).0);
            assert_eq!(all.contains(NOTE), capture_inputs || breadcrumbs);
            assert_eq!(all.contains("shader inputs"), capture_inputs);
            assert_eq!(all.contains("GPU breadcrumbs"), breadcrumbs);
        }
    }

    #[test]
    fn unreadable_shader_times_sort_last() {
        let mut p = profile();
        p.top.entries.truncate(3);
        p.top.frames_3d = 60;
        p.top.entries[0].ms_per_3d_frame = f64::NAN;
        p.top.entries[1].ms_per_3d_frame = 1.0;
        p.top.entries[2].ms_per_3d_frame = 3.0;
        let mut entries: Vec<&ShaderRankEntry> = p.top.entries.iter().collect();
        sort_entries(&mut entries, SortKey::Avg, ShaderMsBasis::of(&p.top));
        assert_eq!(
            entries.iter().map(|e| e.rank).collect::<Vec<_>>(),
            [3, 2, 1]
        );
    }

    #[test]
    fn dev_profiler_actions_emit() {
        let mut m = dev_model();
        m.profiler.current = Some(Probe::Ready(profile()));
        for (label, expected) in [
            ("Open .veprof", Action::PickVeprof),
            ("Export Perfetto", Action::ExportPerfetto),
            ("Refresh preview", Action::PreviewRedaction),
            (
                "Advanced / Developer settings",
                Action::OpenSettingsTab(SettingsTab::Advanced),
            ),
        ] {
            assert_eq!(
                click(&m, &mut UiLocal::default(), show, label),
                vec![expected],
                "{label}"
            );
        }
        let mut local = UiLocal::default();
        let _ = click(&m, &mut local, show, "whole_3d");
        assert_eq!(local.profiler_window, ProfWindow::WholeRun);
        let mut local = UiLocal::default();
        let _ = click(&m, &mut local, show, "compute");
        assert_eq!(local.profiler_queue.as_deref(), Some("compute"));
    }

    #[test]
    fn dev_profiler_empty_pending_and_failed_states() {
        let mut m = dev_model();
        let (texts, _) = render(&m, &mut UiLocal::default(), show);
        assert!(joined(&texts).contains("Open a .veprof recording"));
        m.profiler.current = Some(Probe::Pending);
        assert!(
            joined(&render(&m, &mut UiLocal::default(), show).0).contains("Reading the recording")
        );
        m.profiler.current = Some(Probe::Failed("bad file".to_owned()));
        assert!(joined(&render(&m, &mut UiLocal::default(), show).0).contains("bad file"));
    }

    #[test]
    fn queue_filter_limits_rows() {
        let mut m = dev_model();
        m.profiler.current = Some(Probe::Ready(profile()));
        let mut local = UiLocal {
            profiler_queue: Some("copy".to_owned()),
            ..UiLocal::default()
        };
        let (texts, _) = render(&m, &mut local, show);
        let all = joined(&texts);
        assert!(all.contains("0xDEAD0002"));
        assert!(!all.contains("0xDEAD0001"));
    }

    #[test]
    fn veprof_recent_rows_open_without_picker() {
        let newest = std::path::PathBuf::from("/home/alex/secret/VSV_VEPROF/vesuvite-1700000002.veprof");
        let older = std::path::PathBuf::from("/home/alex/secret/VSV_VEPROF/vesuvite-1700000001.veprof");

        let player = model_fixture();
        let mut empty_local = UiLocal::default();
        let (texts, _) = render(&player, &mut empty_local, show);
        assert_no_banned(&texts, "captures-empty");
        assert!(joined(&texts).contains(CAPTURES_EMPTY_COPY));
        assert_eq!(
            click(&player, &mut empty_local, show, "Refresh"),
            vec![Action::RefreshCaptures]
        );

        let mut loading_local = UiLocal::default();
        loading_local.captures.loading = true;
        let (texts, _) = render(&player, &mut loading_local, show);
        assert_no_banned(&texts, "captures-loading");
        assert!(joined(&texts).contains("Scanning for recordings"));
        assert!(click(&player, &mut loading_local, show, "Refresh").is_empty());

        let mut error_local = UiLocal::default();
        error_local.captures.error =
            Some("permission denied at /home/alex/VSV_VEPROF --veprof".to_owned());
        let (texts, _) = render(&player, &mut error_local, show);
        assert_no_banned(&texts, "captures-error-player");
        let player_err = joined(&texts);
        assert!(player_err.contains(CAPTURES_PLAYER_ERROR));
        assert!(!player_err.contains("/home/alex"));
        assert!(!player_err.contains("permission denied"));

        let dev = dev_model();
        let (dev_texts, _) = render(&dev, &mut error_local, show);
        assert!(joined(&dev_texts).contains("permission denied"));

        let mut list_local = UiLocal::default();
        list_local.captures.files = vec![newest.clone(), older.clone()];

        let (texts, _) = render(&player, &mut list_local, show);
        assert_no_banned(&texts, "captures-list-player");
        let all = joined(&texts);
        let pos_newest = all
            .find("vesuvite-1700000002.veprof")
            .expect("newest player row");
        let pos_older = all
            .find("vesuvite-1700000001.veprof")
            .expect("older player row");
        assert!(pos_newest < pos_older, "rows must render newest-first");
        assert!(!all.contains("/home/alex"));
        assert!(!list_local.report_form.veprof);

        let (dev_list_texts, _) = render(&dev, &mut list_local, show);
        let dev_all = joined(&dev_list_texts);
        let dev_newest = dev_all
            .find("vesuvite-1700000002.veprof")
            .expect("newest dev row");
        let dev_older = dev_all
            .find("vesuvite-1700000001.veprof")
            .expect("older dev row");
        assert!(dev_newest < dev_older, "dev rows must render newest-first");

        let player_actions = click(&player, &mut list_local, show, "Select");
        assert_eq!(player_actions, vec![Action::OpenCapture(newest.clone())]);
        assert!(!player_actions.contains(&Action::PickVeprof));
        assert!(!list_local.report_form.veprof);
        assert_eq!(
            click(&player, &mut list_local, show, CAPTURES_DEV_LINK),
            vec![Action::OpenSettingsTab(SettingsTab::Advanced)]
        );

        let dev_actions = click(&dev, &mut list_local, show, "Open");
        assert_eq!(dev_actions, vec![Action::OpenCapture(newest.clone())]);
        assert!(!dev_actions.contains(&Action::PickVeprof));

        let mut loaded_player = model_fixture();
        loaded_player.state.last_veprof = Some(newest.clone());
        let mut p = profile();
        p.file = newest.clone();
        p.summary.whole_3d.frame_count = 120;
        p.summary.header.finished = true;
        p.summary.header.truncated = false;
        loaded_player.profiler.current = Some(Probe::Ready(p.clone()));
        let (texts, _) = render(&loaded_player, &mut list_local, show);
        assert_no_banned(&texts, "captures-ready-player");
        let all = joined(&texts);
        assert!(all.contains("vesuvite-1700000002.veprof"));
        assert!(all.contains("Finished"));
        assert!(all.contains("120 3D frames"));
        assert!(!all.contains("/home/alex"));
        assert!(!list_local.report_form.veprof);
        assert_eq!(
            click(&loaded_player, &mut list_local, show, "Select"),
            vec![Action::OpenCapture(newest.clone())]
        );

        p.summary.header.truncated = true;
        loaded_player.profiler.current = Some(Probe::Ready(p));
        let (texts, _) = render(&loaded_player, &mut list_local, show);
        assert_no_banned(&texts, "captures-truncated-player");
        assert!(joined(&texts).contains("Truncated (partial)"));

        loaded_player.profiler.current =
            Some(Probe::Failed("vesuvite prof --veprof /home/alex/bad".to_owned()));
        let (texts, _) = render(&loaded_player, &mut list_local, show);
        assert_no_banned(&texts, "captures-failed-load-player");
        let all = joined(&texts);
        assert!(all.contains(CAPTURES_PLAYER_LOAD_ERROR));
        assert!(!all.contains("/home/alex"));

        loaded_player.profiler.current = Some(Probe::Pending);
        assert!(click(&loaded_player, &mut list_local, show, "Select").is_empty());
        let mut pending_dev = dev_model();
        pending_dev.profiler.current = Some(Probe::Pending);
        assert!(click(&pending_dev, &mut list_local, show, "Open").is_empty());
    }

    #[test]
    fn player_mode_redacts_hostile_capture_basenames() {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-hostile-capture-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let hostile = dir.join("VSV_VK_STATS.veprof");
        let safe = dir.join("vesuvite-1700000009.veprof");
        std::fs::write(&hostile, b"veprof").unwrap();
        std::fs::write(&safe, b"veprof").unwrap();

        let mut player = model_fixture();
        player.state.last_veprof = Some(hostile.clone());
        let mut loaded = profile();
        loaded.file = hostile.clone();
        player.profiler.current = Some(Probe::Ready(loaded.clone()));

        let mut local = UiLocal::default();
        local.captures.files = vec![hostile.clone(), safe.clone()];

        let (texts, _) = render(&player, &mut local, show);
        assert_no_banned(&texts, "hostile-capture-player");
        let all = joined(&texts);
        assert!(!all.contains("VSV_VK_STATS"));
        assert!(all.contains("Capture #1"));
        assert!(all.contains("vesuvite-1700000009.veprof"));

        let actions = click(&player, &mut local, show, "Select");
        assert_eq!(actions, vec![Action::OpenCapture(hostile.clone())]);

        let mut unindexed_local = UiLocal::default();
        let (unindexed_texts, _) = render(&player, &mut unindexed_local, show);
        assert_no_banned(&unindexed_texts, "hostile-capture-unindexed-player");
        let unindexed_all = joined(&unindexed_texts);
        assert!(!unindexed_all.contains("VSV_VK_STATS"));
        assert!(unindexed_all.contains("Selected capture"));

        let mut dev = dev_model();
        dev.state.last_veprof = Some(hostile.clone());
        dev.profiler.current = Some(Probe::Ready(loaded));
        let (dev_texts, _) = render(&dev, &mut local, show);
        assert!(joined(&dev_texts).contains("VSV_VK_STATS.veprof"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
