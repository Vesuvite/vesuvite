//! F10 settings menu over the game, driven by pad, keyboard, or pointer (`crate::modules::gameinput`) and drawn via `vesuvite_gpu::overlay`.

use std::time::{Duration, Instant};

use vesuvite_game::settings::{Page, Target, When};
use vesuvite_gpu::overlay::{self, Band, Panel, Row, Span, Tone};

use crate::modules::gameinput::mouse;

use super::{Pick, QUEUED, State, file, save, share, state};

mod controls;
use controls::*;
#[allow(unused_imports)]
pub(super) use controls::set_keyboard_driving_checked;

/// The menu's actions, as bits of what is held.
pub const UP: u32 = 1;
pub const DOWN: u32 = 2;
pub const LEFT: u32 = 4;
pub const RIGHT: u32 = 8;
pub const CONFIRM: u32 = 0x10;
pub const BACK: u32 = 0x20;
pub const PREV_PAGE: u32 = 0x40;
pub const NEXT_PAGE: u32 = 0x80;
pub const TOGGLE: u32 = 0x100;
/// Not the menu's: F7 switches the `first_person` option, menu open or not.
pub const FIRST_PERSON: u32 = 0x200;
/// The row picked back to its default (X on a pad, Space).
pub const RESET: u32 = 0x400;
/// Every option of the tab back to its default, asked first (Y on a pad, F).
pub const RESET_ALL: u32 = 0x800;

/// Whether the last press came from a pad (the new look shows its buttons).
pub fn from_pad(pad: bool) {
    if let Some(s) = state().as_mut() {
        s.menu.look.pad = pad;
    }
}

const DIRECTIONS: u32 = UP | DOWN | LEFT | RIGHT;
/// A direction held repeats after this, then this often.
const REPEAT_AFTER: Duration = Duration::from_millis(350);
const REPEAT_EVERY: Duration = Duration::from_millis(90);

const COLUMNS: u16 = 76;
/// Options shown at once; the list scrolls past them.
const VISIBLE: usize = 14;
const LABEL_AT: u16 = 2;
const VALUE_AT: u16 = 34;
const WHEN_AT: u16 = 60;
/// Rows of the selected option's description.
const ABOUT_ROWS: usize = 2;
/// Rows of when its change takes effect.
const EFFECT_ROWS: usize = 2;

const PAGE_COUNT: usize = 3;
const TAB_PICTURE: usize = 0;
const TAB_CONTROLS: usize = 1;
const TAB_UNTESTED: usize = 2;

/// Look sensitivity multiplier presets offered in `F10 -> Controls`.
const SENS_STEPS: &[f32] = &[
    0.20, 0.35, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00, 4.00, 5.00,
];

/// Rows of the `Controls` tab: MnK options, rebindable actions, and Reset.
#[derive(Clone, Copy, Debug)]
enum ControlRow {
    Profile,
    Enabled,
    Sensitivity,
    InvertY,
    WheelInvert,
    VehicleAutoCenter,
    KeyboardDriving,
    Bind(usize),
    ResetDefaults,
}

fn control_rows() -> Vec<ControlRow> {
    let mut rows = vec![
        ControlRow::Profile,
        ControlRow::Enabled,
        ControlRow::Sensitivity,
        ControlRow::InvertY,
        ControlRow::WheelInvert,
        ControlRow::VehicleAutoCenter,
        ControlRow::KeyboardDriving,
    ];
    for i in 0..mouse::CONTROLS.len() {
        rows.push(ControlRow::Bind(i));
    }
    rows.push(ControlRow::ResetDefaults);
    rows
}

#[derive(Clone, Copy, Debug)]
struct Rebind {
    control_idx: usize,
    /// Wait for the Enter/A press that started rebinding to be released first.
    wait_release: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[allow(dead_code)]
pub(super) enum NoteKind {
    #[default]
    Info,
    Warn,
    Error,
    Ok,
}

#[derive(Default)]
pub(super) struct Menu {
    pub(super) open: bool,
    /// `dlssfg::status_key` as the menu was painted last.
    generation: vesuvite_gpu::dlssfg::StatusKey,
    page: usize,
    /// Per page: the option the cursor is on and the first one shown.
    cursor: [usize; PAGE_COUNT],
    top: [usize; PAGE_COUNT],
    /// While a value is being chosen: its index in the option's picks (0 is default on settings pages).
    edit: Option<usize>,
    /// While waiting for the user to press a key to rebind.
    rebind: Option<Rebind>,
    /// Ignore navigation keys until all keys are released after a rebind finishes.
    rebind_swallow: bool,
    /// Post-dialog release deadline during which menu and title ignore lingering keys from the file dialog.
    dialog_release: Option<Instant>,
    /// What was held at the last poll.
    held: u32,
    /// The direction repeating and when it repeats next.
    repeat: Option<(u32, Instant)>,
    /// Closed, and the title gets nothing until all is let go.
    swallow: bool,
    /// A line for the next panel (a confirmation or refused change).
    pub(super) note: Option<String>,
    /// Cached key-value entries from the menu's own file (`None` until first read).
    values: Option<std::collections::BTreeMap<String, String>>,
    /// Snapshot of `menu_style.ini` as loaded at session start (for pending-restart detection).
    pub(super) initial_menu: Option<std::collections::BTreeMap<String, String>>,
    /// Snapshot of `controls.ini` keys read by `extra.rs` at session start.
    #[allow(dead_code)]
    pub(super) initial_controls: Option<std::collections::BTreeMap<String, String>>,
    /// Last runtime-confirmed live display mode (`false` = windowed, `true` = borderless).
    #[allow(dead_code)]
    pub(super) last_applied_display_mode: Option<bool>,
    /// True when `display_mode` was persisted but live apply failed and differs from the live mode.
    #[allow(dead_code)]
    pub(super) display_mode_pending: bool,
    /// True when the last `keyboard_driving` save to `controls.ini` failed.
    pub(super) keyboard_driving_save_failed: bool,
    /// Where the cursor is in the new look.
    pub(super) look: super::look::Place,
}

impl Menu {
    pub(super) fn cached_value(&self, key: &str) -> Option<Option<&str>> {
        self.values.as_ref().map(|v| v.get(key).map(String::as_str))
    }
}

/// The menu's own file as it stands: read once, then as changed.
fn values(s: &State) -> std::collections::BTreeMap<String, String> {
    s.menu.values.clone().unwrap_or_else(|| super::menu_values(&s.path))
}

/// A value of the menu's own file.
pub(super) fn value(s: &State, key: &str) -> Option<String> {
    match &s.menu.values {
        Some(v) => v.get(key).cloned(),
        None => super::menu_values(&s.path).remove(key),
    }
}

/// A value of the menu's own file as captured at session start.
#[allow(dead_code)]
pub(super) fn initial_value(s: &State, key: &str) -> Option<String> {
    match &s.menu.initial_menu {
        Some(v) => v.get(key).cloned(),
        None => value(s, key),
    }
}

/// Applies all `edits` to a cloned map and writes `menu_style.ini` once before committing in-memory state.
pub(super) fn try_set_values(s: &mut State, edits: &[(&str, Option<&str>)]) -> std::io::Result<()> {
    let current = values(s);
    let mut next = current.clone();
    for &(key, to) in edits {
        match to {
            Some(to) => {
                next.insert(key.to_owned(), to.to_owned());
            }
            None => {
                next.remove(key);
            }
        }
    }
    let text: String = next.iter().map(|(k, x)| format!("{k} = {x}\n")).collect();
    save(&super::menu_path(&s.path), &text)?;
    if s.menu.initial_menu.is_none() {
        s.menu.initial_menu = Some(current);
    }
    s.menu.values = Some(next);
    Ok(())
}

/// Sets one key in `menu_style.ini` (`None` removes it), committing in-memory state only after the write succeeds.
pub(super) fn try_set_value(s: &mut State, key: &str, to: Option<&str>) -> std::io::Result<()> {
    try_set_values(s, &[(key, to)])
}

/// A value of the menu's own file set (`None`: taken out) and the file written.
pub(super) fn set_value(s: &mut State, key: &str, to: Option<&str>) {
    if let Err(e) = try_set_value(s, key, to) {
        vesuvite_core::say!("settings       menu: menu file not written ({e})");
    }
}

/// Whether the classic panel is shown (opt-in via `style = classic`; dock is the default).
pub(super) fn classic(s: &State) -> bool {
    value(s, "style").as_deref() == Some("classic")
}

/// The console chosen for the next start (true: Series S).
pub(super) fn series_s(s: &State) -> bool {
    match value(s, "console").as_deref() {
        Some("series-s") => true,
        Some("series-x") => false,
        _ => crate::console::current() == crate::console::Console::SeriesS,
    }
}

/// Whether the command line fixed the console.
pub(super) fn console_fixed() -> bool {
    super::CONSOLE_FROM_COMMAND_LINE.load(std::sync::atomic::Ordering::Relaxed)
}

/// The see-through choices of the new look's background, in percent.
pub(super) const SEES: [u8; 9] = [0, 10, 20, 30, 40, 50, 60, 70, 80];
/// Darner's: a fifth of the game shows through.
pub(super) const SEE_DEFAULT: u8 = 20;

/// How much of the game shows through the new look, in percent.
pub(super) fn see(s: &State) -> u8 {
    value(s, "see").and_then(|v| v.parse().ok()).filter(|v| SEES.contains(v)).unwrap_or(SEE_DEFAULT)
}

/// Persists the see-through percentage to `menu_style.ini` before committing in-memory state.
pub(super) fn try_set_see(s: &mut State, to: u8) -> std::io::Result<()> {
    let text = to.to_string();
    try_set_values(s, &[("see", Some(text.as_str()))])
}

/// Persists the toggled next-start console to `menu_style.ini` before committing in-memory state.
pub(super) fn try_switch_console(s: &mut State) -> std::io::Result<()> {
    let to = !series_s(s);
    let val = if to { "series-s" } else { "series-x" };
    try_set_values(s, &[("console", Some(val))])?;
    super::push_hud_labels(s);
    vesuvite_core::say!("settings       menu: console at the next start -> {}", if to { "Series S" } else { "Series X" });
    Ok(())
}

/// The other style, kept in its file.
pub(super) fn switch_style(s: &mut State) {
    let to = !classic(s);
    set_value(s, "style", Some(if to { "classic" } else { "new" }));
}

/// The options of a settings page (`TAB_PICTURE` or `TAB_UNTESTED`), by index.
fn on_page(s: &State, page: usize) -> Vec<usize> {
    let target = match page {
        TAB_PICTURE => Page::Picture,
        TAB_UNTESTED => Page::Untested,
        _ => return Vec::new(),
    };
    let mut list: Vec<usize> = (0..s.opts.len())
        .filter(|&i| s.opts[i].def.page == target)
        .collect();
    // First page ends with the menu's style plus settings export and import.
    if page == TAB_PICTURE {
        list.extend([STYLE_ROW, EXPORT_ROW, IMPORT_ROW]);
    }
    list
}

/// The menu's style as a row of the classic panel (not one of the options).
const STYLE_ROW: usize = usize::MAX;
/// The settings export and import, rows of the classic panel after the style.
const EXPORT_ROW: usize = usize::MAX - 1;
const IMPORT_ROW: usize = usize::MAX - 2;

/// Whether a row of a page is one of these and no option.
fn special(o: usize) -> bool {
    o >= IMPORT_ROW
}

/// Where `pick` stands in an option's picks: the default first.
pub(super) fn index(pick: Pick) -> usize {
    pick.map_or(0, |i| i + 1)
}

pub(super) fn pick(index: usize) -> Pick {
    index.checked_sub(1)
}

/// Whether the menu is shown (the map's mouse stays out of the way while it is).
pub fn is_open() -> bool {
    super::menu_open()
}

fn nearest_sens_idx(sens: f32) -> usize {
    SENS_STEPS
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            ((*a - sens).abs())
                .partial_cmp(&((*b - sens).abs()))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map_or(4, |(i, _)| i)
}

/// How long every key must be up after the import's file dialog closed.
const DIALOG_RELEASE: Duration = Duration::from_millis(300);

/// Advances the post-dialog key-release deadline, resetting it while any key remains down.
fn release_step(until: Instant, now: Instant, anything: bool) -> Option<Instant> {
    if anything {
        Some(now + DIALOG_RELEASE)
    } else if now >= until {
        None
    } else {
        Some(until)
    }
}

/// Legacy signature kept for callers/tests without raw key list.
#[allow(dead_code)]
pub fn input(held: u32, anything: bool) -> bool {
    input_with_keys(held, anything, &[])
}

/// Polls menu actions, pointer events, and repaint requests; returns true if the title should receive no input.
pub fn input_with_keys(held: u32, anything: bool, raw_vks: &[u8]) -> bool {
    let mut guard = state();
    let Some(s) = guard.as_mut() else {
        return false;
    };
    // Take the import dialog result from its background thread and hold input while it is open.
    if let Some(result) = share::take_picked() {
        let note = share::finish_pick(s, result);
        s.menu.note = Some(note);
        s.menu.held = held;
        s.menu.dialog_release = Some(Instant::now() + DIALOG_RELEASE);
        if s.menu.open {
            show(s);
        }
        return true;
    }
    if share::picking() {
        s.menu.held = held;
        return true;
    }
    if let Some(until) = s.menu.dialog_release {
        s.menu.dialog_release = release_step(until, Instant::now(), anything);
        // Whatever was down at the end counts as released: nothing fires from it.
        s.menu.held = if s.menu.dialog_release.is_some() { held } else { 0 };
        return true;
    }
    // While listening for a keybind press, capture the next keyboard key.
    if s.menu.open
        && let Some(mut rb) = s.menu.rebind
    {
        if rb.wait_release {
            let _ = mouse::take_rebind_mouse_vk();
            if (held & CONFIRM) == 0 && raw_vks.is_empty() {
                rb.wait_release = false;
                s.menu.rebind = Some(rb);
            }
            s.menu.held = held;
            return true;
        }
        // Prefer a mouse button or non-modifier key when multiple keys are held, while still allowing standalone modifiers.
        let is_modifier = |vk: u8| matches!(vk, 0x10..=0x12 | 0xA0..=0xA5);
        let key_vk = mouse::take_rebind_mouse_vk()
            .or_else(|| {
                raw_vks
                    .iter()
                    .copied()
                    .find(|&vk| vk != 0x79 && !is_modifier(vk))
            })
            .or_else(|| raw_vks.iter().copied().find(|&vk| vk != 0x79));
        if let Some(vk) = key_vk {
            s.menu.rebind = None;
            mouse::set_capturing_rebind(false);
            s.menu.rebind_swallow = true;
            s.menu.held = held;
            let meta = mouse::CONTROLS[rb.control_idx];
            if vk == 0x1B {
                s.menu.note = Some("Rebind cancelled.".to_owned());
            } else if vk == 0x2E {
                match mouse::clear_control(meta.key) {
                    Ok(path) => {
                        s.menu.note = Some(format!(
                            "Cleared {} (saved to {}).",
                            meta.label,
                            path.file_name().unwrap_or_default().to_string_lossy()
                        ));
                    }
                    Err(e) => {
                        s.menu.note = Some(format!("Cleared {} (save failed: {e}).", meta.label));
                    }
                }
            } else {
                match mouse::rebind_control(meta.key, vk) {
                    Ok((name, path)) => {
                        vesuvite_core::say!(
                            "controls       rebound {} -> {} (written to {})",
                            meta.key,
                            name,
                            path.display()
                        );
                        s.menu.note = Some(format!(
                            "Bound {} -> {name} (saved to {}).",
                            meta.label,
                            path.file_name().unwrap_or_default().to_string_lossy()
                        ));
                    }
                    Err(e) => {
                        s.menu.note = Some(format!(
                            "Bound {} live, but could not save controls.ini ({e}).",
                            meta.label
                        ));
                    }
                }
            }
            show(s);
        }
        return true;
    }

    if s.menu.open && s.menu.rebind_swallow {
        if !anything {
            s.menu.rebind_swallow = false;
            s.menu.held = 0;
        } else {
            s.menu.held = held;
        }
        return true;
    }

    let pressed = held & !s.menu.held;
    s.menu.held = held;
    if pressed & FIRST_PERSON != 0
        && let Some(o) = s.opts.iter().position(|o| o.def.target == Target::FirstPerson)
    {
        // Its choices are off, on.
        change(s, o, Some(usize::from(!crate::firstperson::on())));
        if s.menu.open {
            show(s);
        }
    }
    if pressed & TOGGLE != 0 {
        if s.menu.open {
            close(s);
        } else {
            s.menu.open = true;
            s.menu.look.focus_visible = true;
            super::set_menu_open(true);
            s.menu.swallow = false;
            overlay::pointer::clear();
            let _ = overlay::take_repaint(overlay::Layer::Menu);
            super::look::poll_capture(s);
            show(s);
        }
        return true;
    }
    if !s.menu.open {
        if s.menu.swallow && anything {
            return true;
        }
        s.menu.swallow = false;
        return false;
    }
    let now = Instant::now();
    let mut act = pressed;
    match s.menu.repeat {
        _ if pressed & DIRECTIONS != 0 => {
            let d = pressed & DIRECTIONS;
            s.menu.repeat = Some((d & d.wrapping_neg(), now + REPEAT_AFTER));
        }
        Some((d, _)) if held & d == 0 => s.menu.repeat = None,
        Some((d, at)) if now >= at => {
            act |= d;
            s.menu.repeat = Some((d, now + REPEAT_EVERY));
        }
        _ => {}
    }
    let mut need_show = false;
    let mut need_repaint = false;
    if act != 0 {
        s.menu.look.focus_visible = true;
        act_on(s, act);
        if s.menu.open {
            s.menu.look.bump_view_gen();
            need_show = true;
        }
    }
    if s.menu.open && overlay::take_repaint(overlay::Layer::Menu) {
        need_repaint = true;
    }
    if s.menu.open
        && let Some(e) = overlay::pointer::take()
        && !classic(s)
        && super::look::on_pointer(s, e)
        && s.menu.open
    {
        need_show = true;
    }
    if s.menu.open && super::look::poll_capture(s) {
        need_show = true;
    }
    // Its status changes at a present and not at a key.
    need_show |= s.menu.open && s.menu.generation != vesuvite_gpu::dlssfg::status_key();
    if s.menu.open {
        if need_show {
            show(s);
        } else if need_repaint {
            if classic(s) {
                show_classic(s);
            } else {
                super::look::repaint_for_output(s);
            }
        }
    }
    true
}

pub(super) fn close(s: &mut State) {
    s.menu.open = false;
    s.menu.look.reset_transient();
    super::set_menu_open(false);
    s.menu.edit = None;
    s.menu.rebind = None;
    s.menu.rebind_swallow = false;
    s.menu.dialog_release = None;
    mouse::set_capturing_rebind(false);
    s.menu.repeat = None;
    s.menu.note = None;
    s.menu.swallow = true;
    super::look::hide();
    overlay::pointer::clear();
}

fn keep_cursor_in_view(s: &mut State) {
    let page = s.menu.page;
    let at = s.menu.cursor[page];
    let top = &mut s.menu.top[page];
    if at < *top {
        *top = at;
    } else if at >= *top + VISIBLE {
        *top = at + 1 - VISIBLE;
    }
}

fn act_on(s: &mut State, act: u32) {
    if !classic(s) {
        super::look::act_on(s, act);
        return;
    }
    let page = s.menu.page;
    if page == TAB_CONTROLS {
        act_on_controls(s, act);
        return;
    }
    let list = on_page(s, page);
    let at = s.menu.cursor[page].min(list.len().saturating_sub(1));
    let Some(&o) = list.get(at) else { return };
    s.menu.note = None;
    if o == STYLE_ROW && act & CONFIRM != 0 {
        switch_style(s);
        return;
    }
    if o == EXPORT_ROW && act & CONFIRM != 0 {
        s.menu.note = Some(share::export(s));
        return;
    }
    if o == IMPORT_ROW && act & CONFIRM != 0 {
        s.menu.note = Some(share::start_import(s));
        return;
    }
    if let Some(e) = s.menu.edit.filter(|_| !special(o)) {
        let n = s.opts[o].def.choices.len() + 1;
        if act & (UP | LEFT) != 0 {
            s.menu.edit = Some((e + n - 1) % n);
        } else if act & (DOWN | RIGHT) != 0 {
            s.menu.edit = Some((e + 1) % n);
        } else if act & CONFIRM != 0 {
            s.menu.edit = None;
            change(s, o, pick(e));
        } else if act & BACK != 0 {
            s.menu.edit = None;
        }
        return;
    }
    if act & UP != 0 {
        s.menu.cursor[page] = (at + list.len() - 1) % list.len();
    } else if act & DOWN != 0 {
        s.menu.cursor[page] = (at + 1) % list.len();
    } else if act & (LEFT | PREV_PAGE) != 0 {
        s.menu.page = (page + PAGE_COUNT - 1) % PAGE_COUNT;
    } else if act & (RIGHT | NEXT_PAGE) != 0 {
        s.menu.page = (page + 1) % PAGE_COUNT;
    } else if act & CONFIRM != 0 && !special(o) {
        match s.opts[o].def.env.filter(|_| s.opts[o].env.is_some()) {
            Some(var) => {
                s.menu.note = Some(vesuvite_core::i18n::format("menu.note.fixed_by_env", &[&var]));
            }
            None => s.menu.edit = Some(index(s.opts[o].wanted)),
        }
    } else if act & BACK != 0 {
        close(s);
        return;
    }
    keep_cursor_in_view(s);
}

/// Changes keyboard driving from either menu style (read at title startup, so marked restart-required).
pub(super) fn set_keyboard_driving(s: &mut State, on: bool) {
    let _ = set_keyboard_driving_checked(s, on);
}

/// Persists option `o` to `settings.ini` before committing in-memory state or applying live changes.
pub(super) fn try_change(s: &mut State, o: usize, to: Pick) -> std::io::Result<()> {
    let opt = &s.opts[o];
    if opt.wanted == to {
        return Ok(());
    }
    let (was, def) = (opt.text(opt.wanted), opt.def);
    let text = to.map_or("default", |i| def.choices[i].text);
    let mut next_file = s.file.clone();
    next_file.set(def.key, text, def.page);
    save(&s.path, &next_file.text())?;
    s.file = next_file;
    let opt = &mut s.opts[o];
    opt.wanted = to;
    let when = match opt.when(s.live) {
        w @ (When::Now | When::Reset) if !def.target.in_block() => {
            opt.running = to;
            super::ours(def.target, to.map(|i| def.choices[i].value));
            if w == When::Now {
                "at once, by the layer"
            } else {
                "at the title's frame reset, which the layer asks for"
            }
            .to_owned()
        }
        w @ (When::Now | When::Reset) => {
            opt.queued = Some(to);
            QUEUED.store(true, std::sync::atomic::Ordering::Release);
            if w == When::Now {
                "at once"
            } else {
                "at once, by the title's frame reset"
            }
            .to_owned()
        }
        When::Start(why) => format!("at the next start ({why})"),
    };
    let now_text = opt.text(to);
    if matches!(def.target, Target::Upscaler | Target::UpscalerScale | Target::Language) {
        super::push_hud_labels(s);
    }
    vesuvite_core::say!(
        "settings       menu: {} {} -> {}, {when}; written to {}",
        def.key,
        was,
        now_text,
        s.path.display()
    );
    Ok(())
}

/// Updates option `o` to `to`, writes the settings file, and applies live or queues for the next start.
pub(super) fn change(s: &mut State, o: usize, to: Pick) {
    if let Err(e) = try_change(s, o, to) {
        let key = s.opts[o].def.key;
        vesuvite_core::say!("settings       menu: {key} not written to {} ({e})", s.path.display());
    }
}

/// Words / characters of `text` in lines of at most `width` display columns.
fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut lines = vec![String::new()];
    let mut col = 0usize;
    let mut is_first_word = true;
    for word in text.split_whitespace() {
        let word_w = vesuvite_core::i18n::display_width(word);
        let need_space = usize::from(!is_first_word && col > 0);
        if col > 0 && col + need_space + word_w <= width {
            let line = lines.last_mut().expect("one line at least");
            if need_space > 0 {
                line.push(' ');
                col += 1;
            }
            line.push_str(word);
            col += word_w;
        } else if word_w <= width {
            if col > 0 {
                lines.push(String::new());
            }
            let line = lines.last_mut().expect("one line at least");
            line.push_str(word);
            col = word_w;
        } else {
            // Long CJK run or unspaced token: break on char boundaries by display width.
            if col > 0 && need_space > 0 {
                let first_cw = word.chars().next().map_or(1, vesuvite_core::i18n::char_width);
                if col + 1 + first_cw <= width {
                    lines.last_mut().expect("one line at least").push(' ');
                    col += 1;
                } else {
                    lines.push(String::new());
                    col = 0;
                }
            }
            for ch in word.chars() {
                let cw = vesuvite_core::i18n::char_width(ch);
                if col > 0 && col + cw > width {
                    lines.push(String::new());
                    col = 0;
                }
                lines.last_mut().expect("one line at least").push(ch);
                col += cw;
            }
        }
        is_first_word = false;
    }
    lines
}

fn span(column: u16, text: impl Into<String>, tone: Tone) -> Span {
    Span {
        column,
        text: text.into(),
        tone,
    }
}

fn row(band: Band, spans: Vec<Span>) -> Row {
    Row { band, spans }
}

fn rule() -> Row {
    row(Band::Rule, Vec::new())
}

fn when_text(when: When) -> (&'static str, Tone) {
    match when {
        When::Now => (vesuvite_core::i18n::text("menu.when.now"), Tone::Now),
        When::Reset => (vesuvite_core::i18n::text("menu.when.reset"), Tone::Now),
        When::Start(_) => (vesuvite_core::i18n::text("menu.when.start"), Tone::Later),
    }
}

pub(super) fn setting_label(def: &vesuvite_game::settings::Setting) -> &str {
    let key = format!("setting.{}.label", def.key);
    vesuvite_core::i18n::lookup(&key).unwrap_or(def.label)
}

pub(super) fn setting_about(def: &vesuvite_game::settings::Setting) -> &str {
    let key = format!("setting.{}.about", def.key);
    vesuvite_core::i18n::lookup(&key).unwrap_or(def.about)
}

/// The status with [`super::long_note`], which stands in the help's place, taken off its front.
pub(super) fn without_long_note(status: String, note: Option<&str>) -> String {
    match note.and_then(|n| status.strip_prefix(n)) {
        Some(rest) => rest.trim_start().to_owned(),
        None => status,
    }
}

fn title_row(page: usize) -> Row {
    let mut title = vec![span(1, vesuvite_core::i18n::text("menu.title"), Tone::Heading)];
    let page_names = [
        vesuvite_core::i18n::text("menu.page.picture"),
        vesuvite_core::i18n::lookup("menu.page.controls").unwrap_or("Controls"),
        vesuvite_core::i18n::text("menu.page.untested"),
    ];
    let tabs_width: u16 = page_names
        .iter()
        .map(|name| vesuvite_core::i18n::display_width(name) as u16 + 4)
        .sum();
    let mut column = (COLUMNS - 2).saturating_sub(tabs_width);
    for (i, name) in page_names.iter().enumerate() {
        let tone = if i == page { Tone::Value } else { Tone::Dim };
        let text = if i == page {
            format!("[{name}]")
        } else {
            format!(" {name} ")
        };
        let width = vesuvite_core::i18n::display_width(&text) as u16 + 2;
        title.push(span(column, text, tone));
        column += width;
    }
    row(Band::Title, title)
}

/// Shows the active menu style from the next present on (Vesuvite dock by default, or classic panel).
fn show(s: &mut State) {
    s.menu.generation = vesuvite_gpu::dlssfg::status_key();
    if !classic(s) && super::look::show(s) {
        return;
    }
    show_classic(s);
}

/// The classic panel for the menu as it stands.
fn show_classic(s: &State) {
    super::look::cancel_dock();
    let page = s.menu.page;
    if page == TAB_CONTROLS {
        show_controls(s);
        return;
    }
    let list = on_page(s, page);
    let at = s.menu.cursor[page].min(list.len().saturating_sub(1));
    let top = s.menu.top[page];
    let mut rows = Vec::new();
    rows.push(title_row(page));
    let about_page = match page {
        TAB_PICTURE => vesuvite_core::i18n::text("menu.page_about.picture"),
        _ => vesuvite_core::i18n::text("menu.page_about.untested"),
    };
    rows.push(row(
        Band::Plain,
        vec![
            span(1, about_page, Tone::Dim),
            span(WHEN_AT + 6, format!("{}/{}", at + 1, list.len()), Tone::Dim),
        ],
    ));
    rows.push(rule());
    for slot in 0..VISIBLE {
        let Some(&o) = list.get(top + slot) else {
            rows.push(row(Band::Plain, Vec::new()));
            continue;
        };
        let selected = top + slot == at;
        if special(o) {
            let tone = if selected { Tone::Heading } else { Tone::Text };
            let (label, value, when) = match o {
                STYLE_ROW => ("look.menu_style.label", "look.menu_style.classic", "menu.when.now"),
                EXPORT_ROW => ("look.share.export.label", "look.share.export.value", "menu.when.now"),
                _ => ("look.share.import.label", "look.share.import.value", "menu.when.now"),
            };
            rows.push(row(
                if selected { Band::Selected } else { Band::Plain },
                vec![
                    span(LABEL_AT, vesuvite_core::i18n::text(label), tone),
                    span(VALUE_AT, vesuvite_core::i18n::text(value), Tone::Value),
                    span(WHEN_AT, vesuvite_core::i18n::text(when), Tone::Now),
                ],
            ));
            continue;
        }
        let opt = &s.opts[o];
        let label_tone = if selected { Tone::Heading } else { Tone::Text };
        let mut spans = vec![span(LABEL_AT, setting_label(opt.def), label_tone)];
        match (&opt.env, s.menu.edit.filter(|_| selected)) {
            (Some((text, _)), _) => {
                spans.push(span(VALUE_AT, text.clone(), Tone::Fixed));
                spans.push(span(
                    WHEN_AT,
                    vesuvite_core::i18n::text("menu.when.env"),
                    Tone::Fixed,
                ));
            }
            (None, Some(e)) => {
                spans.push(span(
                    VALUE_AT,
                    format!("< {} >", opt.display_text(pick(e))),
                    Tone::Value,
                ));
                let (w, t) = when_text(opt.when(s.live));
                spans.push(span(WHEN_AT, w, t));
            }
            (None, None) => {
                spans.push(span(VALUE_AT, opt.display_text(opt.wanted), Tone::Value));
                let (w, t) = when_text(opt.when(s.live));
                spans.push(span(WHEN_AT, w, t));
            }
        }
        // A value longer than its column: the when-column gives way to it.
        if spans.iter().any(|sp| sp.column == VALUE_AT && vesuvite_core::i18n::display_width(&sp.text) as u16 >= WHEN_AT - VALUE_AT) {
            spans.retain(|sp| sp.column != WHEN_AT);
        }
        rows.push(row(
            if selected {
                Band::Selected
            } else {
                Band::Plain
            },
            spans,
        ));
    }
    rows.push(rule());
    let special_row = list.get(at).copied().filter(|&o| special(o));
    let selected = list.get(at).filter(|&&o| !special(o)).map(|&o| &s.opts[o]);
    let mut about = match (selected, special_row) {
        (Some(o), _) => wrap(setting_about(o.def), (COLUMNS - 2) as usize),
        (None, Some(STYLE_ROW)) => wrap(vesuvite_core::i18n::text("look.menu_style.about"), (COLUMNS - 2) as usize),
        (None, Some(EXPORT_ROW)) => wrap(&vesuvite_core::i18n::format("look.share.export.about", &[&share::FILE_NAME]), (COLUMNS - 2) as usize),
        (None, Some(_)) => wrap(vesuvite_core::i18n::text("look.share.import.about"), (COLUMNS - 2) as usize),
        (None, None) => Vec::new(),
    };
    let long_note = selected.and_then(|o| super::long_note(o.def.target));
    let about_rows = if let Some(note) = &long_note {
        about = wrap(note, (COLUMNS - 2) as usize);
        ABOUT_ROWS + EFFECT_ROWS
    } else {
        ABOUT_ROWS
    };
    about.resize(about_rows, String::new());
    for line in about.into_iter().take(about_rows) {
        rows.push(row(Band::Plain, vec![span(1, line, Tone::Text)]));
    }
    let (effect, effect_tone, state_line) = match selected {
        Some(o) => match (&o.env, o.def.env) {
            (Some((text, _)), Some(var)) => (
                vesuvite_core::i18n::format("menu.effect.env", &[&var, text]),
                Tone::Fixed,
                String::new(),
            ),
            _ => {
                let when = o.when(s.live);
                let tone = if matches!(when, When::Now | When::Reset) {
                    Tone::Now
                } else {
                    Tone::Later
                };
                let running = if o.wanted != o.running && !matches!(when, When::Now | When::Reset) {
                    vesuvite_core::i18n::format("menu.status.this_run", &[&o.display_text(o.running)])
                } else {
                    without_long_note(super::ours_status(o.def.target), long_note.as_deref())
                };
                (file::when_localized(when), tone, running)
            }
        },
        None => (String::new(), Tone::Dim, String::new()),
    };
    let mut effect = wrap(&effect, (COLUMNS - 2) as usize);
    effect.resize(EFFECT_ROWS, String::new());
    let effect_rows = if long_note.is_some() { 0 } else { EFFECT_ROWS };
    for line in effect.into_iter().take(effect_rows) {
        rows.push(row(Band::Plain, vec![span(1, line, effect_tone)]));
    }
    let line = s.menu.note.clone().unwrap_or(state_line);
    rows.push(row(Band::Plain, vec![span(1, line, Tone::Later)]));
    if s.manager.is_none() && selected.is_some_and(|o| o.def.target.in_block()) {
        let last = rows.len() - 1;
        rows[last] = row(
            Band::Plain,
            vec![span(
                1,
                vesuvite_core::i18n::text("menu.status.no_hooks"),
                Tone::Fixed,
            )],
        );
    }
    rows.push(rule());
    let hints = if s.menu.edit.is_some() {
        vesuvite_core::i18n::text("menu.hints.edit")
    } else {
        vesuvite_core::i18n::text("menu.hints.browse")
    };
    rows.push(row(Band::Plain, vec![span(1, hints, Tone::Dim)]));
    overlay::show(Panel {
        columns: COLUMNS,
        rows,
    });
}

#[cfg(test)]
mod release_tests {
    use super::*;

    #[test]
    fn keys_still_down_after_the_dialog_keep_the_menu_waiting() {
        let t0 = Instant::now();
        let until = t0 + DIALOG_RELEASE;
        // Enter still down: the wait starts over from now.
        let later = t0 + DIALOG_RELEASE * 2;
        assert_eq!(release_step(until, later, true), Some(later + DIALOG_RELEASE));
        // Nothing down but the time is not up (focus may not be back yet).
        assert_eq!(release_step(until, t0 + Duration::from_millis(10), false), Some(until));
        // Up for the whole time: over.
        assert_eq!(release_step(until, until, false), None);
    }

    #[test]
    fn dock_is_default_and_classic_is_opt_in() {
        let dir = std::env::temp_dir().join(format!("vesuvite-menu-style-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let mut s = State {
            path: dir.join("settings.ini"),
            file: super::super::file::File::parse(""),
            opts: Vec::new(),
            menu: Menu::default(),
            manager: None,
            live: false,
            applied: false,
        };
        assert!(!classic(&s), "Vesuvite dock must be the default");
        switch_style(&mut s);
        assert!(classic(&s), "style = classic must opt into classic panel");
        switch_style(&mut s);
        assert!(!classic(&s), "switching back restores dock");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
