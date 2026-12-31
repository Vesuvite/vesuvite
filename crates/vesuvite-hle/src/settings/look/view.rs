use std::path::Path;

use vesuvite_game::settings::When;
use vesuvite_gpu::dlss::Ready;

use super::super::{CaptureIssue, CapturePhase, CaptureStatus};
use super::*;

fn format_mm_ss(seconds: u64) -> String {
    format!("{:02}:{:02}", seconds / 60, seconds % 60)
}

fn sanitize_inline(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = false;
    for c in raw.chars() {
        if c == '\n' || c == '\r' || c == '\t' {
            if !out.is_empty() && !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else if !c.is_control() {
            let is_space = c == ' ';
            if is_space && (out.is_empty() || prev_space) {
                continue;
            }
            out.push(c);
            prev_space = is_space;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn capture_basename(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_string_lossy();
    let clean = sanitize_inline(&name);
    (!clean.is_empty()).then_some(clean)
}

fn format_capture_issue(issue: &CaptureIssue, path: Option<&Path>) -> String {
    let mut raw_msg = issue.message.clone();
    if let Some(p) = path
        && let Some(base) = capture_basename(p)
    {
        let full = p.to_string_lossy();
        if !full.is_empty() && full.as_ref() != base.as_str() {
            raw_msg = raw_msg.replace(full.as_ref(), &base);
        }
    }
    let stage = sanitize_inline(issue.stage);
    let msg = sanitize_inline(&raw_msg);
    match (stage.is_empty(), msg.is_empty()) {
        (false, false) => format!("{stage}: {msg}"),
        (false, true) => stage,
        (true, false) => msg,
        (true, true) => String::new(),
    }
}

fn capture_file_note(capture: &CaptureStatus) -> Option<String> {
    let base = capture.path.as_deref().and_then(capture_basename)?;
    match capture.phase {
        CapturePhase::Starting | CapturePhase::Recording | CapturePhase::Stopping => {
            Some(vesuvite_core::i18n::format("look.veprof.file", &[&base]))
        }
        CapturePhase::Idle if !capture.issue.as_ref().is_some_and(|i| i.fatal) => {
            Some(vesuvite_core::i18n::format("look.veprof.saved", &[&base]))
        }
        _ => None,
    }
}

fn heap_name(mb: Option<u32>) -> String {
    match mb {
        Some(mb) => format!("{mb} MiB"),
        None => format!("512 MiB ({})", t("look.heap.driver_default")),
    }
}

fn console_name(series_s: bool) -> &'static str {
    if series_s { "Xbox Series S" } else { "Xbox Series X" }
}

fn matches_template(note: &str, key: &str) -> bool {
    let tpl = t(key);
    let mut parts = tpl.split("{0}");
    let Some(first) = parts.next() else {
        return false;
    };
    let mut rest = note;
    if !first.is_empty() {
        let Some(after) = rest.strip_prefix(first) else {
            return false;
        };
        rest = after;
    }
    if let Some(tail) = parts.next() {
        let mid = tail.split('{').next().unwrap_or("");
        if !mid.is_empty() && !rest.contains(mid) {
            return false;
        }
    }
    true
}

fn classify_note(note: Option<&str>) -> NoteKind {
    let Some(note) = note else {
        return NoteKind::Info;
    };
    if note == t("look.restart.again")
        || note == t("look.restart.failed")
        || matches_template(note, "share.export_failed")
        || matches_template(note, "share.import_failed")
        || matches_template(note, "share.dialog_failed")
        || matches_template(note, "look.controls.save_failed")
        || matches_template(note, "look.menu.save_failed")
        || matches_template(note, "look.settings.save_failed")
        || note.starts_with("Applied live, but failed to save controls.ini")
    {
        NoteKind::Error
    } else if note == t("look.heap.refused")
        || note == t("look.start.fixed")
        || note == t("look.console.cli")
        || note == t("look.preset.performance.fixed")
        || note == t("look.preset.performance.no_backup")
        || note == t("look.display.next_start")
        || note == t("look.veprof.busy")
        || note == t("share.dialog_busy")
        || note == t("share.cancelled")
        || matches_template(note, "menu.note.fixed_by_env")
    {
        NoteKind::Warn
    } else if note == t("look.preset.performance.applied")
        || note == t("look.preset.performance.restored")
        || note == t("look.reset.done")
        || matches_template(note, "share.exported")
        || matches_template(note, "share.imported")
        || matches_template(note, "controls.saved.keyboard_driving")
    {
        NoteKind::Ok
    } else {
        NoteKind::Info
    }
}

pub(super) fn view(s: &State) -> View {
    let chinese = vesuvite_core::i18n::language().starts_with("zh");
    let tabs = tabs(s);
    let tab = s.menu.look.tab.min(tabs.len() - 1);
    let list = rows(&tabs[tab]);
    let at = s.menu.look.row.get(tab).copied().unwrap_or(0).min(list.len().saturating_sub(1));
    let style_words = [t("look.menu_style.new").to_owned(), t("look.menu_style.classic").to_owned()];
    let console_words = [console_name(false).to_owned(), console_name(true).to_owned()];
    let unavailable_capture;
    let capture = match s.menu.look.capture.as_deref() {
        Some(status) => status,
        None => {
            unavailable_capture = CaptureStatus::unavailable();
            &unavailable_capture
        }
    };
    let mut lines = Vec::new();
    let mut picked = 0;
    let mut n = 0;
    let mut pending_any = false;
    for section in &tabs[tab].sections {
        lines.push(Line::Heading(upper(t(section.title), chinese)));
        for item in &section.items {
            if n == at {
                picked = lines.len();
            }
            n += 1;
            lines.push(match *item {
                Item::Style => Line::Row {
                    label: t("look.menu_style.label").to_owned(),
                    value: style_words[usize::from(menu::classic(s))].clone(),
                    values: style_words.to_vec(),
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                    badge: Some(BadgeKind::Live),
                },
                Item::Export => Line::Row {
                    label: t("look.share.export.label").to_owned(),
                    value: t("look.share.export.value").to_owned(),
                    values: vec![t("look.share.export.value").to_owned()],
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                    badge: None,
                },
                Item::Import => Line::Row {
                    label: t("look.share.import.label").to_owned(),
                    value: t("look.share.import.value").to_owned(),
                    values: vec![t("look.share.import.value").to_owned()],
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                    badge: None,
                },
                Item::Restart => Line::Row {
                    label: t("look.restart.label").to_owned(),
                    value: t("look.restart.value").to_owned(),
                    values: vec![t("look.restart.value").to_owned()],
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                    badge: None,
                },
                Item::Veprof => {
                    let value = match capture.phase {
                        CapturePhase::Idle => t("look.veprof.start").to_owned(),
                        CapturePhase::Starting => t("look.veprof.starting").to_owned(),
                        CapturePhase::Recording => {
                            vesuvite_core::i18n::format("look.veprof.stop", &[&format_mm_ss(s.menu.look.capture_second)])
                        }
                        CapturePhase::Stopping => t("look.veprof.stopping").to_owned(),
                        CapturePhase::Unavailable | CapturePhase::Closed => t("look.veprof.unavailable").to_owned(),
                    };
                    let dim = capture.pending
                        || matches!(
                            capture.phase,
                            CapturePhase::Starting | CapturePhase::Stopping | CapturePhase::Closed | CapturePhase::Unavailable
                        );
                    Line::Row {
                        label: t("look.veprof.label").to_owned(),
                        values: vec![value.clone()],
                        value,
                        control: Control::Choice,
                        dim,
                        pending: false,
                        badge: None,
                    }
                }
                Item::CardTimes => {
                    let value = t(if capture.card_times { "menu.choice.on" } else { "menu.choice.off" }).to_owned();
                    let dim = capture.card_locked
                        || capture.pending
                        || matches!(capture.phase, CapturePhase::Closed | CapturePhase::Unavailable);
                    Line::Row {
                        label: t("look.veprof.card_times.label").to_owned(),
                        values: vec![value.clone()],
                        value,
                        control: Control::Choice,
                        dim,
                        pending: false,
                        badge: None,
                    }
                }
                Item::KeyboardDriving => {
                    let on = mouse::keyboard_driving_wanted();
                    let pending = on != crate::vehicle::keyboard_driving();
                    pending_any |= pending;
                    Line::Row {
                        label: t("controls.keyboard_driving.label").to_owned(),
                        value: t(if on { "menu.choice.on" } else { "menu.choice.off" }).to_owned(),
                        values: vec![t("menu.choice.off").to_owned(), t("menu.choice.on").to_owned()],
                        control: Control::Switch(on),
                        dim: false,
                        pending,
                        badge: Some(if pending { BadgeKind::PendingRestart } else { BadgeKind::NextStart }),
                    }
                }
                Item::Text => Line::Row {
                    label: t("look.text.label").to_owned(),
                    value: t(text_size(s).1).to_owned(),
                    values: TEXTS.iter().map(|x| t(x.1).to_owned()).collect(),
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                    badge: Some(BadgeKind::Live),
                },
                Item::Heap => {
                    let read = super::super::extra::heap();
                    let pending = super::super::extra::asked().is_some_and(|a| Some(Some(a)) != read);
                    pending_any |= pending;
                    let shown = super::super::extra::asked().map(Some).or(read);
                    Line::Row {
                        label: t("look.heap.label").to_owned(),
                        value: shown.map_or_else(|| t("look.heap.unknown").to_owned(), heap_name),
                        values: super::super::extra::HEAPS.iter().map(|&mb| heap_name(Some(mb))).collect(),
                        control: Control::Choice,
                        dim: read.is_none(),
                        pending,
                        badge: Some(if pending { BadgeKind::PendingRestart } else { BadgeKind::NextStart }),
                    }
                }
                Item::Start(i) => {
                    let o = &super::super::extra::STARTS[i];
                    let at = super::super::extra::effective(s, i);
                    let fixed = super::super::extra::fixed(i);
                    let pending = super::super::extra::pending_restart(s, i);
                    pending_any |= pending;
                    let values: Vec<String> = o.values.iter().map(|v| super::super::extra::name(v.1).to_owned()).collect();
                    let off_on = o.values.len() == 2 && o.values.iter().all(|v| v.1.starts_with("menu.choice.o"));
                    let badge = if fixed {
                        Some(BadgeKind::Env)
                    } else if pending {
                        Some(BadgeKind::PendingRestart)
                    } else if o.key == "graphics_preset" {
                        None
                    } else if super::super::extra::is_live(i) {
                        Some(BadgeKind::Live)
                    } else {
                        Some(BadgeKind::NextStart)
                    };
                    Line::Row {
                        label: t(&format!("look.start.{}.label", o.key)).to_owned(),
                        value: values[at].clone(),
                        control: if off_on { Control::Switch(o.values[at].0 == "1") } else { Control::Choice },
                        values,
                        dim: fixed,
                        pending,
                        badge,
                    }
                }
                Item::See => Line::Row {
                    label: t("look.see.label").to_owned(),
                    value: format!("{} %", menu::see(s)),
                    values: menu::SEES.iter().map(|v| format!("{v} %")).collect(),
                    control: Control::Choice,
                    dim: false,
                    pending: false,
                    badge: Some(BadgeKind::Live),
                },
                Item::Console => {
                    let chosen = menu::series_s(s);
                    let running = crate::console::current() == crate::console::Console::SeriesS;
                    let fixed = menu::console_fixed();
                    let pending = !fixed && chosen != running;
                    pending_any |= pending;
                    Line::Row {
                        label: t("look.console.label").to_owned(),
                        value: console_words[usize::from(chosen)].clone(),
                        values: console_words.to_vec(),
                        control: Control::Choice,
                        dim: fixed,
                        pending,
                        badge: Some(if fixed {
                            BadgeKind::Env
                        } else if pending {
                            BadgeKind::PendingRestart
                        } else {
                            BadgeKind::NextStart
                        }),
                    }
                }
                Item::Opt(o) => {
                    let opt = &s.opts[o];
                    let label = menu::setting_label(opt.def).to_owned();
                    match &opt.env {
                        Some((text, _)) => Line::Row {
                            label,
                            value: text.clone(),
                            values: vec![text.clone()],
                            control: Control::Choice,
                            dim: true,
                            pending: false,
                            badge: Some(BadgeKind::Env),
                        },
                        None => {
                            let values: Vec<String> = std::iter::once(opt.display_text(None))
                                .chain((0..opt.def.choices.len()).map(|i| opt.display_text(Some(i))))
                                .collect();
                            let when = opt.when(s.live);
                            let pending = opt.wanted != opt.running && matches!(when, When::Start(_));
                            pending_any |= pending;
                            let badge = Some(if pending {
                                BadgeKind::PendingRestart
                            } else {
                                match when {
                                    When::Now => BadgeKind::Live,
                                    When::Reset => BadgeKind::FrameReset,
                                    When::Start(_) => BadgeKind::NextStart,
                                }
                            });
                            let values: Vec<String> = values.into_iter().enumerate().map(|(j, v)| with_size(s, opt, j.checked_sub(1), v)).collect();
                            let value = with_size(s, opt, opt.wanted, opt.display_text(opt.wanted));
                            Line::Row { label, value, values, control: Control::Choice, dim: unused(s, opt), pending, badge }
                        }
                    }
                }
            });
        }
    }
    let (help_title, help_text, options, mut notes) = match list.get(at) {
        Some(Item::Style) => (
            t("look.menu_style.label").to_owned(),
            t("look.menu_style.about").to_owned(),
            vec![(style_words[0].clone(), !menu::classic(s)), (style_words[1].clone(), menu::classic(s))],
            Vec::new(),
        ),
        Some(Item::Export) => (
            t("look.share.export.label").to_owned(),
            vesuvite_core::i18n::format("look.share.export.about", &[&super::super::share::FILE_NAME]),
            Vec::new(),
            vec![t("look.share.effect").to_owned()],
        ),
        Some(Item::Import) => (
            t("look.share.import.label").to_owned(),
            t("look.share.import.about").to_owned(),
            Vec::new(),
            vec![t("look.share.effect").to_owned()],
        ),
        Some(Item::Restart) => (
            t("look.restart.label").to_owned(),
            t("look.restart.about").to_owned(),
            Vec::new(),
            Vec::new(),
        ),
        Some(Item::Veprof) => {
            let mut notes = Vec::new();
            if let Some(file_note) = capture_file_note(capture) {
                notes.push(file_note);
            }
            if capture.dropped > 0 {
                notes.push(vesuvite_core::i18n::format("look.veprof.dropped", &[&capture.dropped]));
            }
            (t("look.veprof.label").to_owned(), t("look.veprof.about").to_owned(), Vec::new(), notes)
        }
        Some(Item::CardTimes) => {
            let mut notes = Vec::new();
            if capture.card_locked {
                notes.push(t("look.veprof.card_times.locked").to_owned());
            }
            if let Some(file_note) = capture_file_note(capture) {
                notes.push(file_note);
            }
            if capture.dropped > 0 {
                notes.push(vesuvite_core::i18n::format("look.veprof.dropped", &[&capture.dropped]));
            }
            (
                t("look.veprof.card_times.label").to_owned(),
                t("look.veprof.card_times.about").to_owned(),
                Vec::new(),
                notes,
            )
        }
        Some(Item::KeyboardDriving) => (
            t("controls.keyboard_driving.label").to_owned(),
            t("controls.about.keyboard_driving").to_owned(),
            vec![
                (t("menu.choice.off").to_owned(), !mouse::keyboard_driving_wanted()),
                (t("menu.choice.on").to_owned(), mouse::keyboard_driving_wanted()),
            ],
            Vec::new(),
        ),
        Some(Item::Text) => (
            t("look.text.label").to_owned(),
            t("look.text.about").to_owned(),
            TEXTS.iter().map(|x| (t(x.1).to_owned(), x.0 == text_size(s).0)).collect(),
            Vec::new(),
        ),
        Some(Item::Heap) => {
            let read = super::super::extra::heap();
            let mut notes = vec![t("look.heap.admin").to_owned()];
            if read.is_none() {
                notes.push(t("look.heap.unknown").to_owned());
            }
            if let Some(a) = super::super::extra::asked() {
                notes.push(format!("\t{}", vesuvite_core::i18n::format("look.heap.asked", &[&heap_name(Some(a))])));
            }
            (
                t("look.heap.label").to_owned(),
                t("look.heap.about").to_owned(),
                super::super::extra::HEAPS.iter().map(|&mb| (heap_name(Some(mb)), read == Some(Some(mb)))).collect(),
                notes,
            )
        }
        Some(&Item::Start(i)) => {
            let o = &super::super::extra::STARTS[i];
            let at = super::super::extra::effective(s, i);
            let mut notes = if super::super::extra::is_live(i) {
                Vec::new()
            } else {
                vec![t("look.console.next").to_owned()]
            };
            if super::super::extra::fixed(i) {
                notes.push(vesuvite_core::i18n::format("look.start.fixed_by", &[&super::super::extra::fixed_by(i)]));
            }
            (
                t(&format!("look.start.{}.label", o.key)).to_owned(),
                t(&format!("look.start.{}.about", o.key)).to_owned(),
                o.values.iter().enumerate().map(|(j, v)| (super::super::extra::name(v.1).to_owned(), j == at)).collect(),
                notes,
            )
        }
        Some(Item::See) => (
            t("look.see.label").to_owned(),
            t("look.see.about").to_owned(),
            menu::SEES.iter().map(|&v| (format!("{v} %"), v == menu::see(s))).collect(),
            Vec::new(),
        ),
        Some(Item::Console) => {
            let chosen = menu::series_s(s);
            let running = crate::console::current() == crate::console::Console::SeriesS;
            let mut notes = vec![t("look.console.next").to_owned()];
            if menu::console_fixed() {
                notes.push(t("look.console.cli").to_owned());
            }
            notes.push(format!("\t{}", vesuvite_core::i18n::format("menu.status.this_run", &[&console_name(running)])));
            (
                t("look.console.label").to_owned(),
                t("look.console.about").to_owned(),
                vec![(console_words[0].clone(), !chosen), (console_words[1].clone(), chosen)],
                notes,
            )
        }
        Some(&Item::Opt(o)) => {
            let opt = &s.opts[o];
            // The default named for whose it is: the game's or the layer's.
            let layer = opt.def.target.layer_default().is_some();
            let short = vesuvite_core::i18n::text(if layer { "menu.value.default" } else { "menu.value.title" });
            let shown = opt.display_text(None);
            let whose = t(if layer { "look.default.layer_name" } else { "look.default.title_name" });
            // "Default (Vesuvite): DLSS ...", the value known after a colon.
            let detail = shown.strip_prefix(short).map(str::trim).and_then(|d| d.strip_prefix('(')).and_then(|d| d.strip_suffix(')'));
            let default_text = match detail {
                Some(d) if !d.is_empty() => format!("{whose}: {d}"),
                _ => whose.to_owned(),
            };
            let mut options = vec![(with_size(s, opt, None, default_text), opt.wanted.is_none())];
            options.extend((0..opt.def.choices.len()).map(|i| (with_size(s, opt, Some(i), opt.display_text(Some(i))), opt.wanted == Some(i))));
            let long_note = super::super::long_note(opt.def.target);
            let mut notes = Vec::new();
            if matches!(opt.def.key, "scaling_mode" | "upscaler_mode") {
                let (w, h) = output_size(s);
                notes.push(vesuvite_core::i18n::format("look.res.output", &[&format!("{w} × {h}")]));
                if unused(s, opt) {
                    notes.push(t(if opt.def.key == "scaling_mode" { "look.res.unused_upscaler" } else { "look.res.needs_upscaler" }).to_owned());
                }
            }
            match (&opt.env, opt.def.env) {
                (Some((text, _)), Some(var)) => notes.push(vesuvite_core::i18n::format("menu.effect.env", &[&var, text])),
                _ => {
                    let when = opt.when(s.live);
                    let soon = matches!(when, When::Now | When::Reset);
                    let running = if opt.wanted != opt.running && !soon {
                        vesuvite_core::i18n::format("menu.status.this_run", &[&opt.display_text(opt.running)])
                    } else {
                        menu::without_long_note(super::super::ours_status(opt.def.target), long_note.as_deref())
                    };
                    // A line after a tab: plain help under the pink note, in white.
                    notes.push(format!("{}\t{running}", super::super::file::when_localized(when)));
                }
            }
            if opt.env.is_none() {
                // What the first value, the default, is.
                let key = if opt.def.target.layer_default().is_some() { "look.default.layer" } else { "look.default.title" };
                notes.push(format!("	{}", t(key)));
            }
            if s.manager.is_none() && opt.def.target.in_block() {
                notes.push(t("menu.status.no_hooks").to_owned());
            }
            let help = long_note.unwrap_or_else(|| menu::setting_about(opt.def).to_owned());
            (menu::setting_label(opt.def).to_owned(), help, options, notes)
        }
        None => (String::new(), String::new(), Vec::new(), Vec::new()),
    };
    if let Some(&Item::Opt(o)) = list.get(at)
        && s.opts[o].def.page == Page::Untested
    {
        notes.insert(0, format!("\t{}", t("menu.page_about.untested")));
    }
    let menu_note = s.menu.note.as_deref().map(|note| (note, classify_note(Some(note))));
    let (foot_note, note_kind) = if let Some(issue) = capture.issue.as_ref().filter(|i| i.fatal) {
        (
            Some(vesuvite_core::i18n::format("look.veprof.error", &[&format_capture_issue(issue, capture.path.as_deref())])),
            NoteKind::Error,
        )
    } else if let Some((note, kind @ (NoteKind::Error | NoteKind::Warn))) = menu_note {
        (Some(note.to_owned()), kind)
    } else if tab == 0
        && let Some(issue) = capture.issue.as_ref()
    {
        (
            Some(vesuvite_core::i18n::format("look.veprof.warning", &[&format_capture_issue(issue, capture.path.as_deref())])),
            NoteKind::Warn,
        )
    } else if let Some((note, kind)) = menu_note {
        (Some(note.to_owned()), kind)
    } else if pending_any {
        (Some(t("look.pending_restart").to_owned()), NoteKind::Warn)
    } else {
        (None, NoteKind::Info)
    };
    let heights: Vec<(f32, bool)> = lines.iter().map(|l| (line_height(l), matches!(l, Line::Heading(_)))).collect();
    let raw_scroll = s.menu.look.scroll.get(tab).copied().unwrap_or(0);
    let scroll = if s.menu.look.manual_scroll {
        raw_scroll.min(max_scroll_for_heights(&heights))
    } else {
        keep_line_in_view(&heights, picked, raw_scroll)
    };
    let tab_keys = if s.menu.look.pad {
        ["LB".to_owned(), "RB".to_owned()]
    } else {
        ["Q".to_owned(), "E".to_owned()]
    };
    View {
        view_gen: s.menu.look.view_gen(),
        chinese,
        title: t("dock.title").to_owned(),
        tabs: tabs.iter().map(|t_| upper(t(t_.name), chinese)).collect(),
        tab,
        lines,
        picked,
        help_title: upper(&help_title, chinese),
        help_text,
        options,
        choosing: s.menu.look.choosing,
        notes,
        foot_note,
        pad: s.menu.look.pad,
        ask_reset: s.menu.look.ask_reset,
        see: menu::see(s),
        text: text_size(s).2,
        words: Words {
            buttons: [
                (upper(t("look.foot.reset_all"), chinese), 'Y'),
                (upper(t("look.foot.reset_default"), chinese), 'X'),
                (upper(t("look.foot.switch_tab"), chinese), 'T'),
                (upper(t("look.foot.select"), chinese), 'A'),
                (upper(t("look.foot.back"), chinese), 'B'),
            ],
            reset_title: upper(t("look.reset.title"), chinese),
            reset_text: t("look.reset.text").to_owned(),
            yes: upper(t("look.reset.yes"), chinese),
            no: upper(t("look.reset.no"), chinese),
        },
        hover: s.menu.look.hover,
        scroll,
        focus_visible: s.menu.look.focus_visible,
        note_kind,
        tab_keys,
        dropdown_scroll: s.menu.look.dropdown_scroll,
        reset_focus_yes: s.menu.look.reset_focus_yes,
    }
}

fn opt_of<'a>(s: &'a State, key: &str) -> Option<&'a super::super::Opt> {
    s.opts.iter().find(|o| o.def.key == key)
}

/// The value an option has in the file (the environment's first), if any.
fn value_of(opt: &super::super::Opt) -> Option<f64> {
    match &opt.env {
        Some((_, v)) => Some(*v),
        None => opt.wanted.map(|i| opt.def.choices[i].value),
    }
}

/// The output size chosen (at the next start), else the console's default.
fn output_size(s: &State) -> (u32, u32) {
    match opt_of(s, "resolution").and_then(value_of) {
        Some(v) => vesuvite_game::settings::size_of(v),
        None if crate::console::current() == crate::console::Console::SeriesS => (1920, 1080),
        None => (3840, 2160),
    }
}

/// What runs with the upscaler as the menu has it and the render size set to `scale`.
fn upscaler_as_set(s: &State, ready: &Ready, scale: Option<f32>) -> vesuvite_gpu::dlss::Choice {
    ready.choose(opt_of(s, "upscaler").and_then(value_of).map(|v| v as u32), scale)
}

/// Whether the option does nothing as the others stand.
fn unused(s: &State, opt: &super::super::Opt) -> bool {
    unused_with(s, opt, &Ready::now())
}

fn unused_with(s: &State, opt: &super::super::Opt, ready: &Ready) -> bool {
    let own = upscaler_as_set(s, ready, None).upscaler == vesuvite_gpu::dlss::OWN;
    match opt.def.key {
        "scaling_mode" => !own,
        "upscaler_mode" => own,
        _ => false,
    }
}

/// Appends the resolved render dimensions for scaling_mode and upscaler_mode labels (e.g. "2/3 · 1280 × 720").
fn with_size(s: &State, opt: &super::super::Opt, pick: Option<usize>, text: String) -> String {
    with_size_with(s, opt, pick, text, &Ready::now())
}

fn with_size_with(s: &State, opt: &super::super::Opt, pick: Option<usize>, text: String, ready: &Ready) -> String {
    let (w, h) = output_size(s);
    let size = match opt.def.key {
        "scaling_mode" => {
            let i = match pick {
                Some(i) => Some(i),
                None => opt.title.map(|v| v as usize),
            };
            i.and_then(|i| opt.def.choices.get(i)).and_then(|c| {
                let (a, b) = c.text.split_once('/')?;
                let (a, b): (f64, f64) = (a.parse().ok()?, b.parse().ok()?);
                Some(((w as f64 * a / b).round() as u32, (h as f64 * a / b).round() as u32))
            })
        }
        "upscaler_mode" => {
            let set = match &opt.env {
                Some((_, v)) => Some(*v as f32),
                None => pick.map(|i| opt.def.choices[i].value as f32),
            };
            let (w, h) = vesuvite_gpu::dlss::size_at(upscaler_as_set(s, ready, set).scale, w as i32, h as i32);
            Some((w as u32, h as u32))
        }
        _ => None,
    };
    match size {
        Some((a, b)) => format!("{text} · {a} × {b}"),
        None => text,
    }
}

#[cfg(test)]
mod upscaler_tests {
    use super::super::super::Opt;
    use super::*;

    const NVIDIA: Ready = Ready { dlss: true, fsr: true, ditto: false, nvidia: true, fsr_by_default: false };
    const NO_FILE: Ready = Ready { dlss: false, ..NVIDIA };
    const AMD: Ready = Ready { nvidia: false, ..NO_FILE };

    fn state(set: &[(&str, &str)]) -> State {
        let opts = vesuvite_game::settings::SETTINGS.iter().map(|def| {
            let wanted = set.iter().find(|(key, _)| *key == def.key).map(|(_, text)| def.choices.iter().position(|c| c.text == *text).expect("a choice"));
            Opt { def, wanted, running: wanted, queued: None, title: None, env: None }
        });
        State {
            path: Default::default(),
            file: super::super::super::file::File::parse(""),
            opts: opts.collect(),
            menu: menu::Menu::default(),
            manager: None,
            live: false,
            applied: false,
        }
    }

    /// The size painted beside the render size's default.
    fn painted(s: &State, ready: &Ready) -> String {
        with_size_with(s, opt_of(s, "upscaler_mode").unwrap(), None, "default".into(), ready)
    }

    #[test]
    fn the_size_painted_for_nothing_set_is_the_one_that_runs() {
        let at_4k = |upscaler: &[(&str, &str)]| state(&[&[("resolution", "3840x2160")], upscaler].concat());
        // Under DLSS as before; `vesuvite-gpu` holds the same sizes for what the title is given.
        for dlss in [at_4k(&[]), at_4k(&[("upscaler", "dlss")])] {
            assert_eq!(painted(&dlss, &NVIDIA), "default · 1920 × 1088");
        }
        for ready in [NVIDIA, NO_FILE, AMD] {
            assert_eq!(painted(&at_4k(&[("upscaler", "fsr")]), &ready), "default · 2560 × 1440");
        }
        let mode = |scale: f32| opt_of(&at_4k(&[]), "upscaler_mode").unwrap().scale_text(f64::from(scale));
        assert_eq!([0.5, 2.0 / 3.0].map(mode), [t("menu.choice.performance"), t("menu.choice.quality")]);
        assert_eq!(opt_of(&at_4k(&[]), "upscaler_mode").unwrap().display_text(None), format!("{} ({})", t("menu.value.default"), t("menu.choice.performance")));
        assert_eq!(painted(&at_4k(&[]), &Ready { fsr_by_default: true, ..NO_FILE }), "default · 2560 × 1440");
        let native = state(&[("resolution", "1920x1080")]);
        let mode = opt_of(&native, "upscaler_mode").unwrap();
        let first = mode.def.choices.iter().position(|c| c.text == "native");
        assert_eq!(with_size_with(&native, mode, first, "native".into(), &NVIDIA), "native · 1920 × 1072");
    }

    #[test]
    fn the_menu_claims_an_upscaler_only_where_one_runs() {
        let claims = |set: &[(&str, &str)], ready: &Ready| {
            let s = state(set);
            let [title, layer] = ["scaling_mode", "upscaler_mode"].map(|key| unused_with(&s, opt_of(&s, key).unwrap(), ready));
            assert_ne!(title, layer, "one of the two render sizes is used");
            title
        };
        assert!(claims(&[], &NVIDIA));
        assert!(!claims(&[], &AMD));
        assert!(!claims(&[], &NO_FILE));
        assert!(claims(&[], &Ready { fsr_by_default: true, ..NO_FILE }));
        assert!(!claims(&[], &Ready { fsr_by_default: true, ..AMD }));
        for ready in [NVIDIA, NO_FILE, AMD] {
            assert!(claims(&[("upscaler", "fsr")], &ready));
            assert!(!claims(&[("upscaler", "off")], &ready));
            assert!(!claims(&[("upscaler", "dittosr")], &ready));
        }
        assert!(!claims(&[("upscaler", "dlss")], &AMD));
    }
}
