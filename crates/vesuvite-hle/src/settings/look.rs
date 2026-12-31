//! F10 settings dock layout, tab/section catalog, input handling, and view publishing (`super::menu` owns the options).

mod model;
mod paint;
mod view;

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, Once};

use vesuvite_game::settings::Page;
use vesuvite_gpu::overlay::Layer;
use vesuvite_gpu::overlay::pointer::PointerEvent;
use vesuvite_gpu::overlay::ui::geom::HitMap;
use vesuvite_gpu::overlay::ui::surface::{FramePool, OutputKey, output as overlay_output};

use crate::modules::gameinput::mouse;

use super::State;
use super::menu::{self, BACK, CONFIRM, DOWN, LEFT, NEXT_PAGE, PREV_PAGE, RESET, RESET_ALL, RIGHT, UP};
use model::*;
use view::*;

/// Where the cursor, viewport scroll, hover target, and focus ring stand in the dock.
pub(super) struct Place {
    tab: usize,
    view_gen: u64,
    /// Per tab: the row picked (an index into the tab's rows).
    row: Vec<usize>,
    /// Per tab: first visible line index in the dock list viewport.
    scroll: Vec<usize>,
    /// Last hovered hit region under the pointer.
    hover: Option<DockHit>,
    /// True after a wheel scroll until keyboard/pad navigation snaps the cursor back into view.
    manual_scroll: bool,
    /// Asking whether to reset the tab's options to their defaults.
    ask_reset: bool,
    /// Option cursor while a row's inline dropdown is open.
    pub(super) choosing: Option<usize>,
    pub(super) dropdown_scroll: usize,
    pub(super) reset_focus_yes: bool,
    /// The last input came from a pad: its buttons are shown at the foot.
    pub(super) pad: bool,
    /// Whether the keyboard/pad focus ring is drawn around the selected row.
    pub(super) focus_visible: bool,
    pub(super) capture: Option<std::sync::Arc<super::CaptureStatus>>,
    pub(super) capture_second: u64,
    #[cfg(test)]
    pub(super) test_capture_hooks: Option<super::CaptureHooks>,
}

impl Default for Place {
    fn default() -> Self {
        Self {
            tab: 0,
            view_gen: 0,
            row: Vec::new(),
            scroll: Vec::new(),
            hover: None,
            manual_scroll: false,
            ask_reset: false,
            choosing: None,
            dropdown_scroll: 0,
            reset_focus_yes: true,
            pad: false,
            focus_visible: true,
            capture: None,
            capture_second: 0,
            #[cfg(test)]
            test_capture_hooks: None,
        }
    }
}

impl Place {
    /// Monotonically advances the dock view generation so stale hit-maps are rejected until a fresh paint publishes.
    pub(super) fn bump_view_gen(&mut self) -> u64 {
        self.view_gen = self.view_gen.wrapping_add(1).max(1);
        self.view_gen
    }

    pub(super) fn view_gen(&self) -> u64 {
        self.view_gen
    }

    /// Clears transient open-menu UI state (dropdown, reset modal, hover) when closing the menu.
    pub(super) fn reset_transient(&mut self) {
        self.choosing = None;
        self.dropdown_scroll = 0;
        self.ask_reset = false;
        self.reset_focus_yes = true;
        self.hover = None;
        self.bump_view_gen();
    }
}

const HIT_HISTORY_CAP: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct PaintKey {
    view_gen: u64,
    output: OutputKey,
    perf_size: vesuvite_gpu::overlay::perf::Size,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct DisplayedCapture {
    view_gen: u64,
    tab: usize,
    revision: u64,
    session_id: u64,
}

struct DockSlot {
    pending: Option<(View, OutputKey, vesuvite_gpu::overlay::perf::Size, Option<(u64, u64)>)>,
    in_flight_key: Option<PaintKey>,
    last_painted_key: Option<PaintKey>,
    epoch: u64,
    open: bool,
}

struct PublishedHits {
    surface_gen: u64,
    view_gen: u64,
    tab: usize,
    capture: Option<(u64, u64)>,
    hits: HitMap<DockHit>,
}

struct HitHistory {
    entries: VecDeque<PublishedHits>,
}

impl HitHistory {
    const fn new() -> Self {
        Self { entries: VecDeque::new() }
    }

    fn push(&mut self, entry: PublishedHits) {
        while self.entries.len() >= HIT_HISTORY_CAP {
            self.entries.pop_front();
        }
        self.entries.push_back(entry);
    }

    fn find(&self, surface_gen: u64) -> Option<&PublishedHits> {
        self.entries.iter().rev().find(|e| e.surface_gen == surface_gen)
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

static DOCK: (Mutex<DockSlot>, Condvar) = (
    Mutex::new(DockSlot { pending: None, in_flight_key: None, last_painted_key: None, epoch: 0, open: false }),
    Condvar::new(),
);
static HITS: Mutex<HitHistory> = Mutex::new(HitHistory::new());
static WORKER: Once = Once::new();

/// A row of a tab: an option (an index into the state's) or the menu's style.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Item {
    Opt(usize),
    Style,
    Console,
    See,
    /// The size of the new look's text.
    Text,
    /// NVIDIA's shader heap.
    Heap,
    /// One of `super::extra::STARTS`.
    Start(usize),
    /// Writes every F10 setting to a shareable `.ini` (`super::share`).
    Export,
    /// Reads such a file, chosen in a dialog, and applies it.
    Import,
    /// Starts the game again (two presses).
    Restart,
    /// Keyboard driving (takes effect after a restart).
    KeyboardDriving,
    Veprof,
    CardTimes,
}

struct Section {
    title: &'static str,
    items: Vec<Item>,
}

struct Tab {
    name: &'static str,
    sections: Vec<Section>,
}

/// Tested options grouped by tab and section (`*` special items, `+` start options).
const LAYOUT: &[(&str, &[(&str, &[&str])])] = &[
    (
        "look.tab.performance",
        &[
            ("look.section.pacing", &["*console", "frame_rate", "loading_fps_cap", "sync_interval"]),
            ("look.section.profiler", &["*veprof", "*card_times", "+pipeline_inputs"]),
            ("look.section.upscaler", &["upscaler", "upscaler_mode", "upscaler_sharpening", "scaling_mode"]),
            ("look.section.generation", &["frame_generation", "frame_generator"]),
            ("look.section.latency", &["reflex"]),
            ("look.section.detail", &["texture_detail", "taa", "+graphics_preset"]),
        ],
    ),
    (
        "look.tab.display",
        &[
            ("look.section.output", &["+display_mode", "resolution", "+stretch"]),
            ("look.section.image", &["exposure", "gamma"]),
            ("look.section.blur", &["motion_blur", "motion_blur_limit", "motion_blur_scale"]),
            ("look.section.language", &["language"]),
        ],
    ),
    (
        "look.tab.controls",
        &[
            ("look.section.mouse", &["+sensitivity", "+invert_y", "+wheel_invert"]),
            ("look.section.camera", &["first_person", "+vehicle_auto_center"]),
            ("look.section.vehicle", &["*keyboard_driving"]),
            ("look.section.pad", &["+controls", "+prompts", "+ds_triggers"]),
        ],
    ),
    (
        "look.tab.hud",
        &[
            ("look.section.indicators", &["+advisor"]),
            ("look.section.panels", &["+panel_shown", "+perf_overlay", "+panel_corner", "+panel_scale", "+panel_opacity"]),
            ("look.section.panel_small", &["+panel_small_detail"]),
            ("look.section.ultrawide", &["hud_placement", "hud_scale"]),
            ("look.section.menu", &["*style", "*see", "*text"]),
        ],
    ),
    (
        "look.tab.advanced",
        &[
            ("look.section.memory", &["nvapi_cvv", "+stream_budget", "+card_budget", "*heap"]),
            ("look.section.actions", &["*export", "*import", "*restart"]),
        ],
    ),
];

const UNTESTED_SECTIONS: [&str; 4] = [
    "look.section.untested_quality",
    "look.section.untested_shadows",
    "look.section.untested_textures",
    "look.section.untested_water",
];

fn untested_tab(key: &str) -> usize {
    if key.contains("shadow") || key.starts_with("rt_") {
        1
    } else if key.starts_with("water") || key.starts_with("volumetrics") {
        3
    } else if key.starts_with("tex_")
        || key.contains("lod")
        || key.contains("texture")
        || key.contains("mip")
        || key.contains("cull")
        || key.contains("decoration")
    {
        2
    } else {
        0
    }
}

/// The tabs with the options there are, every option in one of them.
fn tabs(s: &State) -> Vec<Tab> {
    let find = |key: &str| s.opts.iter().position(|o| o.def.key == key);
    let mut placed = vec![false; s.opts.len()];
    let mut tabs: Vec<Tab> = LAYOUT
        .iter()
        .map(|(name, sections)| Tab {
            name,
            sections: sections
                .iter()
                .map(|(title, keys)| Section {
                    title,
                    items: keys
                        .iter()
                        .filter_map(|&k| {
                            if k == "*style" {
                                return Some(Item::Style);
                            }
                            if k == "*see" {
                                return Some(Item::See);
                            }
                            if k == "*text" {
                                return Some(Item::Text);
                            }
                            if k == "*heap" {
                                return Some(Item::Heap);
                            }
                            if k == "*restart" {
                                return Some(Item::Restart);
                            }
                            if k == "*export" {
                                return Some(Item::Export);
                            }
                            if k == "*import" {
                                return Some(Item::Import);
                            }
                            if k == "*keyboard_driving" {
                                return Some(Item::KeyboardDriving);
                            }
                            if k == "*veprof" {
                                return Some(Item::Veprof);
                            }
                            if k == "*card_times" {
                                return Some(Item::CardTimes);
                            }
                            if let Some(key) = k.strip_prefix('+') {
                                return super::extra::start(key).map(Item::Start);
                            }
                            if k == "*console" {
                                return Some(Item::Console);
                            }
                            let o = find(k).filter(|&o| s.opts[o].def.page == Page::Picture)?;
                            placed[o] = true;
                            Some(Item::Opt(o))
                        })
                        .collect(),
                })
                .collect(),
        })
        .collect();
    let other: Vec<Item> = (0..s.opts.len())
        .filter(|&o| !placed[o] && s.opts[o].def.page == Page::Picture)
        .map(Item::Opt)
        .collect();
    tabs[4].sections.push(Section { title: "look.section.other", items: other });
    let mut untested: Vec<Vec<Item>> = vec![Vec::new(); UNTESTED_SECTIONS.len()];
    for (o, opt) in s.opts.iter().enumerate() {
        if opt.def.page == Page::Untested {
            untested[untested_tab(opt.def.key)].push(Item::Opt(o));
        }
    }
    for (title, items) in UNTESTED_SECTIONS.iter().zip(untested) {
        tabs[4].sections.push(Section { title, items });
    }
    for t in &mut tabs {
        t.sections.retain(|s| !s.items.is_empty());
    }
    tabs.retain(|t| !t.sections.is_empty());
    tabs
}

fn rows(tab: &Tab) -> Vec<Item> {
    tab.sections.iter().flat_map(|s| s.items.iter().copied()).collect()
}

/// Converts a `View.lines` index into an item index within `rows(tab)`, returning `None` for headings or out-of-bounds.
fn line_to_item(tab: &Tab, line_idx: usize) -> Option<usize> {
    let mut line = 0usize;
    let mut item = 0usize;
    for section in &tab.sections {
        if line == line_idx {
            return None;
        }
        line += 1;
        let count = section.items.len();
        if line_idx < line + count {
            return Some(item + (line_idx - line));
        }
        line += count;
        item += count;
    }
    None
}

/// Converts an item index within `rows(tab)` into its `View.lines` index.
fn item_to_line(tab: &Tab, item_idx: usize) -> usize {
    let mut line = 0usize;
    let mut item = 0usize;
    for section in &tab.sections {
        line += 1;
        let count = section.items.len();
        if item_idx < item + count {
            return line + (item_idx - item);
        }
        line += count;
        item += count;
    }
    line.saturating_sub(1)
}

fn tab_heights(tab: &Tab) -> Vec<(f32, bool)> {
    let mut out = Vec::new();
    for section in &tab.sections {
        out.push((HEADING_H, true));
        for _ in &section.items {
            out.push((ROW_H, false));
        }
    }
    out
}

/// Smallest scroll offset from which the tail of `heights` fits inside `DOCK_LIST_H`.
pub(super) fn max_scroll_for_heights(heights: &[(f32, bool)]) -> usize {
    let mut y = 0.0f32;
    let mut start = heights.len();
    while start > 0 {
        let h = heights[start - 1].0;
        if start < heights.len() && y + h > DOCK_LIST_H + 0.5 {
            break;
        }
        y += h;
        start -= 1;
    }
    start
}

/// Adjusts `scroll` minimally so `picked` stays within the `DOCK_LIST_H` viewport.
pub(super) fn keep_line_in_view(heights: &[(f32, bool)], picked: usize, scroll: usize) -> usize {
    if heights.is_empty() {
        return 0;
    }
    let max_s = max_scroll_for_heights(heights);
    let mut s = scroll.min(max_s);
    if picked < s {
        let first = if picked > 0 && heights[picked - 1].1 { picked - 1 } else { picked };
        s = first;
    }
    while s < picked {
        let mut y = 0.0f32;
        let mut end = s;
        while end < heights.len() {
            let h = heights[end].0;
            if end > s && y + h > DOCK_LIST_H + 0.5 {
                break;
            }
            y += h;
            end += 1;
        }
        if picked < end {
            break;
        }
        s += 1;
    }
    s.min(max_s)
}

fn snap_scroll(s: &mut State, tabs: &[Tab]) {
    let n = tabs.len();
    if n == 0 {
        return;
    }
    s.menu.look.row.resize(n, 0);
    s.menu.look.scroll.resize(n, 0);
    let tab = s.menu.look.tab.min(n - 1);
    let count = rows(&tabs[tab]).len();
    let at = s.menu.look.row[tab].min(count.saturating_sub(1));
    let picked = item_to_line(&tabs[tab], at);
    let heights = tab_heights(&tabs[tab]);
    s.menu.look.scroll[tab] = keep_line_in_view(&heights, picked, s.menu.look.scroll[tab]);
    s.menu.look.manual_scroll = false;
}

#[cfg(test)]
thread_local! {
    static TEST_RESTART_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TEST_RESTART_RESULT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn trigger_restart() -> bool {
    #[cfg(test)]
    if let Some(res) = TEST_RESTART_RESULT.with(|r| r.get()) {
        TEST_RESTART_CALLS.with(|c| c.set(c.get() + 1));
        return res;
    }
    super::extra::restart()
}

fn t(key: &str) -> &str {
    vesuvite_core::i18n::text(key)
}

/// Returns `(count, current_index)` for selectable items, or `None` for non-selectable rows.
fn values_of(s: &State, item: &Item) -> Option<(usize, usize)> {
    match *item {
        Item::Opt(o) if s.opts[o].env.is_none() => Some((s.opts[o].def.choices.len() + 1, menu::index(s.opts[o].wanted))),
        Item::Style => Some((2, usize::from(menu::classic(s)))),
        Item::Text => Some((TEXTS.len(), TEXTS.iter().position(|t| t.0 == text_size(s).0).unwrap_or(0))),
        Item::Heap => {
            let now = super::extra::asked().or(super::extra::heap().flatten());
            Some((super::extra::HEAPS.len(), super::extra::HEAPS.iter().position(|&mb| Some(mb) == now).unwrap_or(0)))
        }
        Item::Start(i) if !super::extra::fixed(i) => Some((super::extra::STARTS[i].values.len(), super::extra::current(s, i))),
        Item::See => Some((menu::SEES.len(), menu::SEES.iter().position(|&v| v == menu::see(s)).unwrap_or(0))),
        Item::Console if !menu::console_fixed() => Some((2, usize::from(menu::series_s(s)))),
        Item::KeyboardDriving => Some((2, usize::from(mouse::keyboard_driving_wanted()))),
        _ => None,
    }
}

fn keep_dropdown_in_view(cur: usize, scroll: &mut usize, count: usize) {
    let max_s = count.saturating_sub(OPTIONS_SHOWN);
    let mut top = (*scroll).min(max_s);
    if cur < top {
        top = cur;
    } else if cur >= top + OPTIONS_SHOWN {
        top = cur + 1 - OPTIONS_SHOWN;
    }
    *scroll = top.min(max_s);
}

fn open_dropdown(s: &mut State, now: usize, count: usize) {
    let cur = now.min(count.saturating_sub(1));
    let mut scroll = 0usize;
    keep_dropdown_in_view(cur, &mut scroll, count);
    s.menu.look.choosing = Some(cur);
    s.menu.look.dropdown_scroll = scroll;
}

fn close_dropdown(s: &mut State) {
    s.menu.look.choosing = None;
    s.menu.look.dropdown_scroll = 0;
}

fn note_rank(kind: NoteKind) -> u8 {
    match kind {
        NoteKind::Error => 3,
        NoteKind::Warn => 2,
        NoteKind::Info => 1,
        NoteKind::Ok => 0,
    }
}

fn fold_note(best: &mut Option<(NoteKind, String)>, next: (NoteKind, String)) {
    if best.as_ref().is_none_or(|(k, _)| note_rank(next.0) > note_rank(*k)) {
        *best = Some(next);
    }
}

fn confirm_tab_reset(s: &mut State) {
    s.menu.look.ask_reset = false;
    s.menu.look.reset_focus_yes = true;
    let tabs = tabs(s);
    if tabs.is_empty() {
        return;
    }
    let tab = s.menu.look.tab.min(tabs.len() - 1);
    let list = rows(&tabs[tab]);
    let has_preset = list.iter().any(|item| matches!(*item, Item::Start(i) if super::extra::STARTS[i].key == "graphics_preset"));
    if has_preset
        && super::extra::performance_backup_available(s)
        && let Err(e) = super::extra::clear_performance_preset_backup(s)
    {
        s.menu.note = Some(vesuvite_core::i18n::format("look.menu.save_failed", &[&e]));
        return;
    }
    let mut best_note: Option<(NoteKind, String)> = None;
    // keyboard_driving rewrites controls.ini from the store's cached text, so it must flush before the other controls rows write the file.
    let (kd_rows, other_rows): (Vec<Item>, Vec<Item>) = list.iter().copied().partition(|item| matches!(item, Item::KeyboardDriving));
    for item in kd_rows.into_iter().chain(other_rows) {
        match item {
            Item::Opt(o) if s.opts[o].env.is_none() => {
                if let Err(e) = menu::try_change(s, o, None) {
                    fold_note(&mut best_note, (NoteKind::Error, vesuvite_core::i18n::format("look.settings.save_failed", &[&e])));
                }
            }
            Item::Start(i) if !super::extra::fixed(i) && super::extra::STARTS[i].key != "graphics_preset" => {
                if let Some(note) = super::extra::set(s, i, super::extra::default_index(i)) {
                    fold_note(&mut best_note, note);
                }
            }
            Item::See => {
                if let Err(e) = menu::try_set_see(s, menu::SEE_DEFAULT) {
                    fold_note(&mut best_note, (NoteKind::Error, vesuvite_core::i18n::format("look.menu.save_failed", &[&e])));
                }
            }
            Item::Text => {
                if let Err(e) = menu::try_set_value(s, "text", None) {
                    fold_note(&mut best_note, (NoteKind::Error, vesuvite_core::i18n::format("look.menu.save_failed", &[&e])));
                }
            }
            Item::KeyboardDriving => {
                if (mouse::keyboard_driving_wanted()
                    || s.menu.keyboard_driving_save_failed
                    || super::extra::persisted_keyboard_driving_is_true())
                    && let Err(msg) = menu::set_keyboard_driving_checked(s, false)
                {
                    fold_note(&mut best_note, (NoteKind::Error, msg));
                }
            }
            Item::Console if !menu::console_fixed() && menu::series_s(s) => {
                if let Err(e) = menu::try_switch_console(s) {
                    fold_note(&mut best_note, (NoteKind::Error, vesuvite_core::i18n::format("look.menu.save_failed", &[&e])));
                }
            }
            _ => {}
        }
    }
    s.menu.note = Some(best_note.map_or_else(|| t("look.reset.done").to_owned(), |(_, msg)| msg));
}

/// The row given its value `to`, an index as [`values_of`] counts.
fn set_to(s: &mut State, item: Item, to: usize) {
    match item {
        Item::Opt(o) => {
            if menu::index(s.opts[o].wanted) != to
                && let Err(e) = menu::try_change(s, o, menu::pick(to))
            {
                s.menu.note = Some(vesuvite_core::i18n::format("look.settings.save_failed", &[&e]));
            }
        }
        Item::Style => {
            if (to == 1) != menu::classic(s)
                && let Err(e) = menu::try_set_value(s, "style", Some(if to == 1 { "classic" } else { "new" }))
            {
                s.menu.note = Some(vesuvite_core::i18n::format("look.menu.save_failed", &[&e]));
            }
        }
        Item::Text => {
            if let Err(e) = menu::try_set_value(s, "text", (to != 0).then_some(TEXTS[to].0)) {
                s.menu.note = Some(vesuvite_core::i18n::format("look.menu.save_failed", &[&e]));
            }
        }
        Item::Heap => {
            let mb = super::extra::HEAPS[to];
            let now = super::extra::asked().or(super::extra::heap().flatten());
            if Some(mb) != now && !super::extra::set_heap(mb) {
                s.menu.note = Some(t("look.heap.refused").to_owned());
            }
        }
        Item::Start(i) => {
            if super::extra::STARTS[i].key == "graphics_preset" {
                if to == 0 {
                    super::extra::apply_performance_preset(s);
                } else {
                    super::extra::restore_performance_preset(s);
                }
            } else if super::extra::current(s, i) != to
                && let Some((_, msg)) = super::extra::set(s, i, to)
            {
                s.menu.note = Some(msg);
            }
        }
        Item::See => {
            if let Err(e) = menu::try_set_see(s, menu::SEES[to]) {
                s.menu.note = Some(vesuvite_core::i18n::format("look.menu.save_failed", &[&e]));
            }
        }
        Item::Console => {
            if (to == 1) != menu::series_s(s)
                && let Err(e) = menu::try_switch_console(s)
            {
                s.menu.note = Some(vesuvite_core::i18n::format("look.menu.save_failed", &[&e]));
            }
        }
        Item::KeyboardDriving => menu::set_keyboard_driving(s, to != 0),
        Item::Restart | Item::Export | Item::Import | Item::Veprof | Item::CardTimes => {}
    }
}

#[cfg_attr(not(test), allow(unused_variables))]
fn active_capture_hooks(s: &State) -> Option<super::CaptureHooks> {
    #[cfg(test)]
    if let Some(hooks) = s.menu.look.test_capture_hooks {
        return Some(hooks);
    }
    super::capture_hooks().copied()
}

fn capture_second(status: &super::CaptureStatus) -> u64 {
    if status.phase == super::CapturePhase::Recording {
        status.started.map_or(0, |t| t.elapsed().as_secs())
    } else {
        0
    }
}

fn refresh_capture_snapshot(s: &mut State) -> bool {
    let Some(hooks) = active_capture_hooks(s) else {
        let changed = s.menu.look.capture.is_some() || s.menu.look.capture_second != 0;
        s.menu.look.capture = None;
        s.menu.look.capture_second = 0;
        return changed;
    };
    let Some(next) = (hooks.status)() else {
        return false;
    };
    let next_sec = capture_second(&next);
    let changed = match s.menu.look.capture.as_ref() {
        Some(prev) => prev.revision != next.revision || s.menu.look.capture_second != next_sec,
        None => true,
    };
    if changed {
        s.menu.look.capture = Some(next);
        s.menu.look.capture_second = next_sec;
    }
    changed
}

pub(super) fn poll_capture(s: &mut State) -> bool {
    if !s.menu.open || menu::classic(s) || s.menu.look.tab != 0 {
        return false;
    }
    if refresh_capture_snapshot(s) {
        s.menu.look.bump_view_gen();
        true
    } else {
        false
    }
}

fn finish_capture_request(s: &mut State, req: super::CaptureRequest) {
    match req {
        super::CaptureRequest::Accepted => {
            refresh_capture_snapshot(s);
        }
        super::CaptureRequest::Busy | super::CaptureRequest::Stale => {
            refresh_capture_snapshot(s);
            s.menu.note = Some(t("look.veprof.busy").to_owned());
        }
        super::CaptureRequest::Closed | super::CaptureRequest::Unavailable => {
            refresh_capture_snapshot(s);
        }
    }
}

fn capture_identity(s: &State) -> Option<(u64, u64)> {
    s.menu.look.capture.as_deref().map(|c| (c.revision, c.session_id))
}

fn displayed_capture_state() -> Option<DisplayedCapture> {
    let displayed_gen = vesuvite_gpu::overlay::displayed_generation(Layer::Menu);
    if displayed_gen == 0 {
        return None;
    }
    let history = HITS.lock().unwrap_or_else(|err| err.into_inner());
    let published = history.find(displayed_gen)?;
    let (revision, session_id) = published.capture?;
    Some(DisplayedCapture { view_gen: published.view_gen, tab: published.tab, revision, session_id })
}

fn capture_matches_displayed(s: &State, pre_act_view_gen: u64, cached: &super::CaptureStatus) -> bool {
    displayed_capture_state().is_some_and(|shown| {
        shown.view_gen == pre_act_view_gen
            && shown.tab == s.menu.look.tab
            && shown.revision == cached.revision
            && shown.session_id == cached.session_id
    })
}

fn act_veprof(s: &mut State, pre_act_view_gen: u64) {
    let Some(hooks) = active_capture_hooks(s) else {
        return;
    };
    let Some(displayed) = s.menu.look.capture.clone() else {
        refresh_capture_snapshot(s);
        return;
    };
    if !capture_matches_displayed(s, pre_act_view_gen, &displayed) {
        refresh_capture_snapshot(s);
        s.menu.note = Some(t("look.veprof.busy").to_owned());
        return;
    }
    if let Some(live) = (hooks.status)()
        && (live.revision != displayed.revision || live.session_id != displayed.session_id)
    {
        s.menu.look.capture_second = capture_second(&live);
        s.menu.look.capture = Some(live);
        s.menu.note = Some(t("look.veprof.busy").to_owned());
        return;
    }
    if displayed.pending {
        return;
    }
    let req = match displayed.phase {
        super::CapturePhase::Idle => (hooks.start)(displayed.revision),
        super::CapturePhase::Recording => (hooks.stop)(displayed.revision, displayed.session_id),
        super::CapturePhase::Unavailable
        | super::CapturePhase::Starting
        | super::CapturePhase::Stopping
        | super::CapturePhase::Closed => return,
    };
    finish_capture_request(s, req);
}

fn act_card_times(s: &mut State, pre_act_view_gen: u64) {
    let Some(hooks) = active_capture_hooks(s) else {
        return;
    };
    let Some(displayed) = s.menu.look.capture.clone() else {
        refresh_capture_snapshot(s);
        return;
    };
    if !capture_matches_displayed(s, pre_act_view_gen, &displayed) {
        refresh_capture_snapshot(s);
        s.menu.note = Some(t("look.veprof.busy").to_owned());
        return;
    }
    if let Some(live) = (hooks.status)()
        && (live.revision != displayed.revision || live.session_id != displayed.session_id)
    {
        s.menu.look.capture_second = capture_second(&live);
        s.menu.look.capture = Some(live);
        s.menu.note = Some(t("look.veprof.busy").to_owned());
        return;
    }
    if displayed.pending
        || displayed.card_locked
        || !matches!(displayed.phase, super::CapturePhase::Idle | super::CapturePhase::Recording)
    {
        return;
    }
    let req = (hooks.set_card_times)(displayed.revision, !displayed.card_times);
    finish_capture_request(s, req);
}

/// The new look's share of a press: `act`, the actions pressed or repeating.
pub(super) fn act_on(s: &mut State, act: u32) {
    let pre_act_view_gen = s.menu.look.view_gen;
    if act != 0 {
        s.menu.look.bump_view_gen();
    }
    let tabs = tabs(s);
    let n = tabs.len();
    s.menu.look.row.resize(n, 0);
    s.menu.look.scroll.resize(n, 0);
    s.menu.look.tab = s.menu.look.tab.min(n - 1);
    let tab = s.menu.look.tab;
    let list = rows(&tabs[tab]);
    let at = s.menu.look.row[tab].min(list.len().saturating_sub(1));
    let armed = s.menu.note.as_deref() == Some(t("look.restart.again"));
    s.menu.note = None;
    if s.menu.look.ask_reset {
        if act & (LEFT | RIGHT) != 0 {
            s.menu.look.reset_focus_yes = !s.menu.look.reset_focus_yes;
        } else if act & CONFIRM != 0 {
            if s.menu.look.reset_focus_yes {
                confirm_tab_reset(s);
            } else {
                s.menu.look.ask_reset = false;
                s.menu.look.reset_focus_yes = true;
            }
        } else if act & BACK != 0 {
            s.menu.look.ask_reset = false;
            s.menu.look.reset_focus_yes = true;
        }
        return;
    }
    if let Some(k) = s.menu.look.choosing {
        let Some((count, _)) = list.get(at).and_then(|i| values_of(s, i)) else {
            close_dropdown(s);
            return;
        };
        if act & UP != 0 {
            let next = (k + count - 1) % count;
            s.menu.look.choosing = Some(next);
            keep_dropdown_in_view(next, &mut s.menu.look.dropdown_scroll, count);
        } else if act & DOWN != 0 {
            let next = (k + 1) % count;
            s.menu.look.choosing = Some(next);
            keep_dropdown_in_view(next, &mut s.menu.look.dropdown_scroll, count);
        } else if act & CONFIRM != 0 {
            close_dropdown(s);
            set_to(s, list[at], k);
        } else if act & BACK != 0 {
            close_dropdown(s);
        }
        return;
    }
    if act & UP != 0 {
        s.menu.look.row[tab] = (at + list.len() - 1) % list.len();
    } else if act & DOWN != 0 {
        s.menu.look.row[tab] = (at + 1) % list.len();
    } else if act & PREV_PAGE != 0 {
        s.menu.look.tab = (tab + n - 1) % n;
        if s.menu.look.tab == 0 {
            refresh_capture_snapshot(s);
        }
    } else if act & NEXT_PAGE != 0 {
        s.menu.look.tab = (tab + 1) % n;
        if s.menu.look.tab == 0 {
            refresh_capture_snapshot(s);
        }
    } else if act & RESET_ALL != 0 {
        s.menu.look.ask_reset = true;
        s.menu.look.reset_focus_yes = true;
    } else if act & CONFIRM != 0
        && let Some((count, now)) = list.get(at).and_then(|i| values_of(s, i))
        && count > 2
    {
        open_dropdown(s, now, count);
    } else if act & (LEFT | RIGHT | CONFIRM | RESET) != 0 {
        let back = act & LEFT != 0;
        match list.get(at) {
            Some(Item::Export) => {
                if act & CONFIRM != 0 {
                    s.menu.note = Some(super::share::export(s));
                }
            }
            Some(Item::Import) => {
                if act & CONFIRM != 0 {
                    s.menu.note = Some(super::share::start_import(s));
                }
            }
            Some(Item::Restart) => {
                if act & CONFIRM != 0 {
                    if !armed {
                        s.menu.note = Some(t("look.restart.again").to_owned());
                    } else if !trigger_restart() {
                        s.menu.note = Some(t("look.restart.failed").to_owned());
                    }
                }
            }
            Some(Item::Veprof) => {
                if act & CONFIRM != 0 {
                    act_veprof(s, pre_act_view_gen);
                }
            }
            Some(Item::CardTimes) => {
                if act & CONFIRM != 0 {
                    act_card_times(s, pre_act_view_gen);
                }
            }
            Some(Item::Style) => {
                if act & RESET == 0 || menu::classic(s) {
                    let next = if menu::classic(s) { "new" } else { "classic" };
                    if let Err(e) = menu::try_set_value(s, "style", Some(next)) {
                        s.menu.note = Some(vesuvite_core::i18n::format("look.menu.save_failed", &[&e]));
                    }
                }
            }
            Some(Item::Text) => {
                let now = TEXTS.iter().position(|t| t.0 == text_size(s).0).unwrap_or(0);
                let count = TEXTS.len();
                let to = if act & RESET != 0 { 0 } else if back { (now + count - 1) % count } else { (now + 1) % count };
                if let Err(e) = menu::try_set_value(s, "text", (to != 0).then_some(TEXTS[to].0)) {
                    s.menu.note = Some(vesuvite_core::i18n::format("look.menu.save_failed", &[&e]));
                }
            }
            Some(Item::Heap) => {
                if act & RESET == 0 {
                    let now = super::extra::asked().or(super::extra::heap().flatten());
                    let to = match now {
                        Some(1024) if !back => 2048,
                        Some(2048) if back => 1024,
                        Some(mb @ (1024 | 2048)) => mb,
                        _ => if back { 2048 } else { 1024 },
                    };
                    if Some(to) != now && !super::extra::set_heap(to) {
                        s.menu.note = Some(t("look.heap.refused").to_owned());
                    }
                }
            }
            Some(&Item::Start(i)) if super::extra::STARTS[i].key == "graphics_preset" => {
                if act & CONFIRM != 0 {
                    super::extra::toggle_performance_preset(s);
                } else if act & RIGHT != 0 {
                    super::extra::apply_performance_preset(s);
                } else if act & (RESET | LEFT) != 0 {
                    super::extra::restore_performance_preset(s);
                }
            }
            Some(&Item::Start(i)) if super::extra::fixed(i) => {
                s.menu.note = Some(t("look.start.fixed").to_owned());
            }
            Some(&Item::Start(i)) => {
                let count = super::extra::STARTS[i].values.len();
                let now = super::extra::current(s, i);
                let to = if act & RESET != 0 {
                    super::extra::default_index(i)
                } else if back {
                    (now + count - 1) % count
                } else {
                    (now + 1) % count
                };
                if let Some((_, msg)) = super::extra::set(s, i, to) {
                    s.menu.note = Some(msg);
                }
            }
            Some(Item::See) => {
                let now = menu::SEES.iter().position(|&v| v == menu::see(s)).unwrap_or(2);
                let count = menu::SEES.len();
                let to = if act & RESET != 0 {
                    menu::SEE_DEFAULT
                } else {
                    menu::SEES[if back { (now + count - 1) % count } else { (now + 1) % count }]
                };
                if let Err(e) = menu::try_set_see(s, to) {
                    s.menu.note = Some(vesuvite_core::i18n::format("look.menu.save_failed", &[&e]));
                }
            }
            Some(Item::Console) if menu::console_fixed() => {
                s.menu.note = Some(t("look.console.cli").to_owned());
            }
            Some(Item::Console) => {
                if (act & RESET == 0 || menu::series_s(s))
                    && let Err(e) = menu::try_switch_console(s)
                {
                    s.menu.note = Some(vesuvite_core::i18n::format("look.menu.save_failed", &[&e]));
                }
            }
            Some(Item::KeyboardDriving) => {
                let now = usize::from(mouse::keyboard_driving_wanted());
                let to = if act & RESET != 0 { 0 } else { 1 - now };
                if to != now {
                    menu::set_keyboard_driving(s, to != 0);
                }
            }
            Some(&Item::Opt(o)) => match s.opts[o].def.env.filter(|_| s.opts[o].env.is_some()) {
                Some(var) => s.menu.note = Some(vesuvite_core::i18n::format("menu.note.fixed_by_env", &[&var])),
                None if act & RESET != 0 => {
                    if let Err(e) = menu::try_change(s, o, None) {
                        s.menu.note = Some(vesuvite_core::i18n::format("look.settings.save_failed", &[&e]));
                    }
                }
                None => {
                    let count = s.opts[o].def.choices.len() + 1;
                    let now = menu::index(s.opts[o].wanted);
                    let next = if back { (now + count - 1) % count } else { (now + 1) % count };
                    if let Err(e) = menu::try_change(s, o, menu::pick(next)) {
                        s.menu.note = Some(vesuvite_core::i18n::format("look.settings.save_failed", &[&e]));
                    }
                }
            },
            None => {}
        }
    } else if act & BACK != 0 {
        menu::close(s);
        return;
    }
    snap_scroll(s, &tabs);
}

/// Applies a latched pointer event against the displayed dock hit-map; returns true if the dock should repaint.
pub(super) fn on_pointer(s: &mut State, e: PointerEvent) -> bool {
    let displayed_gen = vesuvite_gpu::overlay::displayed_generation(Layer::Menu);
    if displayed_gen == 0 {
        return false;
    }
    let (hover_hit, click_hit) = {
        let history = HITS.lock().unwrap_or_else(|err| err.into_inner());
        let Some(published) = history.find(displayed_gen) else {
            return false;
        };
        if published.view_gen != s.menu.look.view_gen || published.tab != s.menu.look.tab {
            return false;
        }
        let hover = published.hits.at(e.x, e.y);
        let click = if e.pressed { published.hits.at(e.press_x, e.press_y) } else { None };
        (hover, click)
    };
    on_pointer_hit(s, e, hover_hit, click_hit)
}

fn on_pointer_hit(s: &mut State, e: PointerEvent, hover_hit: Option<DockHit>, click_hit: Option<DockHit>) -> bool {
    let mut dirty = false;
    if s.menu.look.hover != hover_hit {
        s.menu.look.hover = hover_hit;
        dirty = true;
    }
    if e.wheel != 0.0
        && !s.menu.look.ask_reset
        && let Some(cur_choice) = s.menu.look.choosing
    {
        let tabs = tabs(s);
        if !tabs.is_empty() {
            let tab = s.menu.look.tab.min(tabs.len() - 1);
            let list = rows(&tabs[tab]);
            let at = s.menu.look.row.get(tab).copied().unwrap_or(0).min(list.len().saturating_sub(1));
            if let Some((count, _)) = list.get(at).and_then(|i| values_of(s, i)) {
                let max_s = count.saturating_sub(OPTIONS_SHOWN);
                let cur_scroll = s.menu.look.dropdown_scroll.min(max_s);
                let steps = e.wheel.abs().ceil().max(1.0) as isize;
                let delta = if e.wheel > 0.0 { -steps } else { steps };
                let next_scroll = (cur_scroll as isize + delta).clamp(0, max_s as isize) as usize;
                let vis_end = (next_scroll + OPTIONS_SHOWN).min(count);
                let next_choice = if vis_end > next_scroll {
                    cur_choice.clamp(next_scroll, vis_end - 1)
                } else {
                    0
                };
                if next_scroll != s.menu.look.dropdown_scroll || next_choice != cur_choice {
                    s.menu.look.dropdown_scroll = next_scroll;
                    s.menu.look.choosing = Some(next_choice);
                    s.menu.look.hover = None;
                    s.menu.look.bump_view_gen();
                    HITS.lock().unwrap_or_else(|err| err.into_inner()).clear();
                    return true;
                }
            }
        }
    }
    if e.wheel != 0.0 && !s.menu.look.ask_reset && s.menu.look.choosing.is_none() {
        let tabs = tabs(s);
        if !tabs.is_empty() {
            let n = tabs.len();
            s.menu.look.row.resize(n, 0);
            s.menu.look.scroll.resize(n, 0);
            let tab = s.menu.look.tab.min(n - 1);
            let heights = tab_heights(&tabs[tab]);
            let max_s = max_scroll_for_heights(&heights);
            let cur = if s.menu.look.manual_scroll {
                s.menu.look.scroll[tab].min(max_s)
            } else {
                let count = rows(&tabs[tab]).len();
                let at = s.menu.look.row[tab].min(count.saturating_sub(1));
                let picked = item_to_line(&tabs[tab], at);
                keep_line_in_view(&heights, picked, s.menu.look.scroll[tab])
            };
            let steps = (e.wheel.abs().ceil().max(1.0) as isize) * 3;
            let delta = if e.wheel > 0.0 { -steps } else { steps };
            let next = (cur as isize + delta).clamp(0, max_s as isize) as usize;
            s.menu.look.scroll[tab] = next;
            s.menu.look.manual_scroll = true;
            if s.menu.look.focus_visible {
                s.menu.look.focus_visible = false;
                dirty = true;
            }
            if next != cur {
                s.menu.look.bump_view_gen();
                dirty = true;
            }
        }
    }
    if !e.pressed {
        return dirty;
    }
    if s.menu.look.choosing.is_some() {
        if s.menu.look.focus_visible {
            s.menu.look.focus_visible = false;
        }
        if let Some(DockHit::Option(k)) = click_hit {
            let tabs = tabs(s);
            if !tabs.is_empty() {
                let tab = s.menu.look.tab.min(tabs.len() - 1);
                let list = rows(&tabs[tab]);
                let at = s.menu.look.row.get(tab).copied().unwrap_or(0).min(list.len().saturating_sub(1));
                if let Some(&item) = list.get(at)
                    && let Some((count, _)) = values_of(s, &item)
                    && usize::from(k) < count
                {
                    close_dropdown(s);
                    s.menu.note = None;
                    set_to(s, item, usize::from(k));
                    s.menu.look.bump_view_gen();
                    return true;
                }
            }
        }
        close_dropdown(s);
        s.menu.look.bump_view_gen();
        return true;
    }
    let Some(target) = click_hit else {
        return dirty;
    };
    if s.menu.look.focus_visible {
        s.menu.look.focus_visible = false;
        dirty = true;
    }
    if s.menu.look.ask_reset {
        match target {
            DockHit::ResetYes => {
                confirm_tab_reset(s);
                s.menu.look.bump_view_gen();
                return true;
            }
            DockHit::ResetNo => {
                s.menu.look.ask_reset = false;
                s.menu.look.reset_focus_yes = true;
                s.menu.look.bump_view_gen();
                return true;
            }
            DockHit::Close => {
                menu::close(s);
                return false;
            }
            _ => return dirty,
        }
    }
    match target {
        DockHit::Tab(i) => {
            let tabs = tabs(s);
            let idx = usize::from(i);
            if idx < tabs.len() {
                s.menu.look.row.resize(tabs.len(), 0);
                s.menu.look.scroll.resize(tabs.len(), 0);
                s.menu.look.tab = idx;
                if s.menu.look.tab == 0 {
                    refresh_capture_snapshot(s);
                }
                close_dropdown(s);
                s.menu.note = None;
                snap_scroll(s, &tabs);
                s.menu.look.bump_view_gen();
                return true;
            }
        }
        DockHit::PrevTab => {
            let tabs = tabs(s);
            if !tabs.is_empty() {
                let n = tabs.len();
                s.menu.look.row.resize(n, 0);
                s.menu.look.scroll.resize(n, 0);
                let tab = s.menu.look.tab.min(n - 1);
                s.menu.look.tab = (tab + n - 1) % n;
                if s.menu.look.tab == 0 {
                    refresh_capture_snapshot(s);
                }
                close_dropdown(s);
                s.menu.note = None;
                snap_scroll(s, &tabs);
                s.menu.look.bump_view_gen();
                return true;
            }
        }
        DockHit::NextTab => {
            let tabs = tabs(s);
            if !tabs.is_empty() {
                let n = tabs.len();
                s.menu.look.row.resize(n, 0);
                s.menu.look.scroll.resize(n, 0);
                let tab = s.menu.look.tab.min(n - 1);
                s.menu.look.tab = (tab + 1) % n;
                if s.menu.look.tab == 0 {
                    refresh_capture_snapshot(s);
                }
                close_dropdown(s);
                s.menu.note = None;
                snap_scroll(s, &tabs);
                s.menu.look.bump_view_gen();
                return true;
            }
        }
        DockHit::Row(line_idx) => {
            let tabs = tabs(s);
            if !tabs.is_empty() {
                let n = tabs.len();
                s.menu.look.row.resize(n, 0);
                s.menu.look.scroll.resize(n, 0);
                let tab = s.menu.look.tab.min(n - 1);
                if let Some(item_idx) = line_to_item(&tabs[tab], usize::from(line_idx)) {
                    if s.menu.look.row[tab] != item_idx {
                        s.menu.note = None;
                    }
                    s.menu.look.row[tab] = item_idx;
                    close_dropdown(s);
                    s.menu.look.bump_view_gen();
                    return true;
                }
            }
        }
        DockHit::OpenChoice(line_idx) => {
            let tabs = tabs(s);
            if !tabs.is_empty() {
                let n = tabs.len();
                s.menu.look.row.resize(n, 0);
                s.menu.look.scroll.resize(n, 0);
                let tab = s.menu.look.tab.min(n - 1);
                if let Some(item_idx) = line_to_item(&tabs[tab], usize::from(line_idx)) {
                    if s.menu.look.row[tab] != item_idx {
                        s.menu.note = None;
                    }
                    s.menu.look.row[tab] = item_idx;
                    let list = rows(&tabs[tab]);
                    if let Some((count, now)) = list.get(item_idx).and_then(|i| values_of(s, i))
                        && count > 2
                    {
                        open_dropdown(s, now, count);
                    } else {
                        close_dropdown(s);
                    }
                    s.menu.look.bump_view_gen();
                    return true;
                }
            }
        }
        DockHit::Prev(line_idx) => {
            let tabs = tabs(s);
            if !tabs.is_empty() {
                let n = tabs.len();
                s.menu.look.row.resize(n, 0);
                s.menu.look.scroll.resize(n, 0);
                let tab = s.menu.look.tab.min(n - 1);
                if let Some(item_idx) = line_to_item(&tabs[tab], usize::from(line_idx)) {
                    if s.menu.look.row[tab] != item_idx {
                        s.menu.note = None;
                    }
                    s.menu.look.row[tab] = item_idx;
                    close_dropdown(s);
                    act_on(s, LEFT);
                    return true;
                }
            }
        }
        DockHit::Next(line_idx) | DockHit::Toggle(line_idx) => {
            let tabs = tabs(s);
            if !tabs.is_empty() {
                let n = tabs.len();
                s.menu.look.row.resize(n, 0);
                s.menu.look.scroll.resize(n, 0);
                let tab = s.menu.look.tab.min(n - 1);
                if let Some(item_idx) = line_to_item(&tabs[tab], usize::from(line_idx)) {
                    if s.menu.look.row[tab] != item_idx {
                        s.menu.note = None;
                    }
                    s.menu.look.row[tab] = item_idx;
                    close_dropdown(s);
                    let list = rows(&tabs[tab]);
                    let action = match list.get(item_idx) {
                        Some(Item::Restart | Item::Export | Item::Import) => CONFIRM,
                        Some(Item::Veprof | Item::CardTimes) => if matches!(target, DockHit::Toggle(_)) { CONFIRM } else { 0 },
                        _ => RIGHT,
                    };
                    if action != 0 {
                        act_on(s, action);
                    } else {
                        s.menu.look.bump_view_gen();
                    }
                    return true;
                }
            }
        }
        DockHit::Close => {
            menu::close(s);
            return false;
        }
        DockHit::ResetTab => {
            close_dropdown(s);
            act_on(s, RESET_ALL);
            return true;
        }
        DockHit::Option(_) | DockHit::DropdownBackdrop | DockHit::ResetYes | DockHit::ResetNo => {}
    }
    dirty
}

fn upper(text: &str, chinese: bool) -> String {
    if chinese { text.to_owned() } else { text.to_uppercase() }
}

/// The sizes of the new look's text: kept value, message key, scale (as Darner's).
const TEXTS: [(&str, &str, f32); 4] =
    [("small", "look.text.small", 1.0), ("medium", "look.text.medium", 1.12), ("large", "look.text.large", 1.25), ("xlarge", "look.text.xlarge", 1.4)];

fn text_size(s: &State) -> (&'static str, &'static str, f32) {
    let kept = menu::value(s, "text");
    TEXTS.iter().copied().find(|t| Some(t.0) == kept.as_deref()).unwrap_or(TEXTS[0])
}

/// The text size kept in the menu's file, by its name (`small` when none).
pub(super) fn text_name(s: &State) -> &'static str {
    text_size(s).0
}

/// The names of the text sizes, the default first.
pub(super) fn text_names() -> Vec<&'static str> {
    TEXTS.iter().map(|t| t.0).collect()
}

fn ensure_worker() {
    WORKER.call_once(|| {
        let _ = std::thread::Builder::new().name("vesuvite-overlay-dock".into()).spawn(|| {
            let mut pool = FramePool::new();
            loop {
                let (v, out, perf_size, capture_meta, epoch) = {
                    let (lock, cv) = &DOCK;
                    let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while slot.pending.is_none() {
                        slot = cv.wait(slot).unwrap_or_else(|e| e.into_inner());
                    }
                    let (v, out, perf_size, capture_meta) = slot.pending.take().expect("pending view");
                    slot.in_flight_key = Some(PaintKey { view_gen: v.view_gen, output: out, perf_size });
                    (v, out, perf_size, capture_meta, slot.epoch)
                };
                let mut local_hits: HitMap<DockHit> = HitMap::new();
                paint::paint(&v, out, pool.begin(), &mut local_hits);
                let frame = pool.finish();
                let surface_gen = frame.generation;
                let key = PaintKey { view_gen: v.view_gen, output: out, perf_size };
                let (lock, _) = &DOCK;
                let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
                if slot.open && slot.epoch == epoch {
                    slot.in_flight_key = None;
                    slot.last_painted_key = Some(key);
                    vesuvite_gpu::overlay::present_surface(Layer::Menu, frame);
                    HITS.lock().unwrap_or_else(|e| e.into_inner()).push(PublishedHits {
                        surface_gen,
                        view_gen: v.view_gen,
                        tab: v.tab,
                        capture: capture_meta,
                        hits: local_hits,
                    });
                }
            }
        });
    });
}

/// Cancels any in-flight dock paint and clears the hit-map (used when switching to classic panel).
pub(super) fn cancel_dock() {
    let (lock, _) = &DOCK;
    let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
    slot.open = false;
    slot.epoch = slot.epoch.wrapping_add(1);
    slot.pending = None;
    slot.in_flight_key = None;
    slot.last_painted_key = None;
    HITS.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// Hides the Menu overlay layer, cancelling any in-flight dock paint and clearing its hit-map.
pub(super) fn hide() {
    let (lock, _) = &DOCK;
    let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
    slot.open = false;
    slot.epoch = slot.epoch.wrapping_add(1);
    slot.pending = None;
    slot.in_flight_key = None;
    slot.last_painted_key = None;
    HITS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    vesuvite_gpu::overlay::withdraw(Layer::Menu);
}

/// Queues a View snapshot for the background dock painter thread and returns true.
pub(super) fn show(s: &mut State) -> bool {
    if s.opts.is_empty() {
        return false;
    }
    s.menu.look.bump_view_gen();
    let v = view(s);
    let capture_meta = capture_identity(s);
    let out = overlay_output();
    let perf_size = vesuvite_gpu::overlay::perf::size();
    let key = PaintKey { view_gen: v.view_gen, output: out, perf_size };
    ensure_worker();
    let (lock, cv) = &DOCK;
    let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
    slot.open = true;
    slot.epoch = slot.epoch.wrapping_add(1);
    slot.pending = Some((v, out, perf_size, capture_meta));
    slot.in_flight_key = Some(key);
    cv.notify_one();
    true
}

fn key_already_covered(slot: &DockSlot, key: PaintKey) -> bool {
    match slot.in_flight_key {
        Some(active) => active == key,
        None => slot.last_painted_key == Some(key),
    }
}

/// Repaints the current dock View for a changed output without starving an in-flight or matching paint.
pub(super) fn repaint_for_output(s: &mut State) {
    if s.opts.is_empty() {
        return;
    }
    let out = overlay_output();
    let perf_size = vesuvite_gpu::overlay::perf::size();
    let key = PaintKey { view_gen: s.menu.look.view_gen, output: out, perf_size };
    {
        let (lock, _) = &DOCK;
        let slot = lock.lock().unwrap_or_else(|e| e.into_inner());
        if key_already_covered(&slot, key) {
            return;
        }
    }
    let v = view(s);
    let capture_meta = capture_identity(s);
    ensure_worker();
    let (lock, cv) = &DOCK;
    let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
    if key_already_covered(&slot, key) {
        return;
    }
    slot.open = true;
    slot.epoch = slot.epoch.wrapping_add(1);
    slot.pending = Some((v, out, perf_size, capture_meta));
    slot.in_flight_key = Some(key);
    cv.notify_one();
}

/// Rebuilds and repaints an open dock after state changed outside a key press (a no-op when closed or classic).
pub(super) fn refresh_if_open(s: &mut State) {
    if s.menu.open && !menu::classic(s) {
        s.menu.look.bump_view_gen();
        repaint_for_output(s);
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use vesuvite_game::settings::SETTINGS;
    use vesuvite_gpu::overlay::ui::geom::Rect;
    use vesuvite_gpu::overlay::ui::surface::Frame;

    use super::*;

    fn scratch_state(tag: &str) -> (State, PathBuf) {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("vesuvite-look-{tag}-{}-{id}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("settings.ini");
        let s = State {
            path,
            file: super::super::file::File::parse(&super::super::file::default_text()),
            opts: SETTINGS
                .iter()
                .map(|def| super::super::Opt { def, wanted: None, running: None, queued: None, title: None, env: None })
                .collect(),
            menu: super::super::menu::Menu::default(),
            manager: None,
            live: false,
            applied: false,
        };
        (s, dir)
    }

    static HITS_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn ptr_move(x: f32, y: f32) -> PointerEvent {
        PointerEvent { x, y, press_x: x, press_y: y, down: false, pressed: false, wheel: 0.0, moved: true }
    }

    fn ptr_click(x: f32, y: f32) -> PointerEvent {
        PointerEvent { x, y, press_x: x, press_y: y, down: true, pressed: true, wheel: 0.0, moved: false }
    }

    fn ptr_wheel(wheel: f32) -> PointerEvent {
        PointerEvent { x: 10.0, y: 10.0, press_x: 10.0, press_y: 10.0, down: false, pressed: false, wheel, moved: false }
    }

    fn paint_and_publish(v: &View, out: OutputKey, surface_gen: u64) -> HitMap<DockHit> {
        let mut frame = Frame::default();
        let mut local_hits = HitMap::new();
        paint::paint(v, out, &mut frame, &mut local_hits);
        let copy = local_hits.clone();
        HITS.lock().unwrap_or_else(|e| e.into_inner()).push(PublishedHits {
            surface_gen,
            view_gen: v.view_gen,
            tab: v.tab,
            capture: None,
            hits: local_hits,
        });
        copy
    }

    fn publish_displayed_capture(s: &State, surface_gen: u64) {
        HITS.lock().unwrap_or_else(|e| e.into_inner()).push(PublishedHits {
            surface_gen,
            view_gen: s.menu.look.view_gen(),
            tab: s.menu.look.tab,
            capture: capture_identity(s),
            hits: HitMap::new(),
        });
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, surface_gen);
    }

    fn hit_center(hits: &HitMap<DockHit>, mut pred: impl FnMut(DockHit) -> bool) -> (f32, f32) {
        let (r, _) = hits.items.iter().rev().find(|&&(_, h)| pred(h)).expect("expected hit region");
        (r.x + r.w * 0.5, r.y + r.h * 0.5)
    }

    #[test]
    fn untested_tabs() {
        assert_eq!(untested_tab("shadow_soft_shadows"), 1);
        assert_eq!(untested_tab("rt_local_shadows"), 1);
        assert_eq!(untested_tab("water_quality"), 3);
        assert_eq!(untested_tab("tex_lod_scale_hd"), 2);
        assert_eq!(untested_tab("lighting_quality"), 0);
    }

    #[test]
    fn controls_tab_includes_keyboard_driving_toggle() {
        let controls = LAYOUT.iter().find(|(tab, _)| *tab == "look.tab.controls").expect("controls tab");
        assert!(controls.1.iter().any(|(_, items)| items.contains(&"*keyboard_driving")));
    }

    #[test]
    fn hud_tab_drops_panel_color_and_keeps_supported_panel_options() {
        let hud = LAYOUT.iter().find(|(tab, _)| *tab == "look.tab.hud").expect("hud tab");
        let keys: Vec<&str> = hud.1.iter().flat_map(|(_, items)| items.iter().copied()).collect();
        assert!(!keys.contains(&"+panel_color"));
        assert!(!keys.contains(&"*panel_color"));
        for required in ["+panel_shown", "+panel_corner", "+panel_scale", "+panel_opacity", "+panel_small_detail"] {
            assert!(keys.contains(&required), "missing {required}");
        }
    }

    fn sample(ask_reset: bool) -> View {
        let row = |label: &str, control| Line::Row {
            label: label.into(),
            value: "b".into(),
            values: vec!["a".into(), "b".into()],
            control,
            dim: false,
            pending: true,
            badge: None,
        };
        View {
            chinese: false,
            title: "VESUVITE SETTINGS".into(),
            tabs: (0..7).map(|i| format!("TAB NUMBER {i}")).collect(),
            tab: 5,
            lines: vec![Line::Heading("H".into()), row("one", Control::Choice), row("two", Control::Switch(true))],
            picked: 1,
            help_title: "T".into(),
            help_text: "some help text that wraps".into(),
            options: vec![("a".into(), true), ("b".into(), false)],
            choosing: None,
            notes: vec!["note\tplain".into()],
            foot_note: Some("pending".into()),
            pad: false,
            ask_reset,
            see: 20,
            text: 1.0,
            words: Words {
                buttons: [('Y', "RESET ALL"), ('X', "RESET"), ('T', "TAB"), ('A', "SELECT"), ('B', "BACK")].map(|(k, w)| (w.to_owned(), k)),
                reset_title: "RESET?".into(),
                reset_text: "text".into(),
                yes: "YES".into(),
                no: "NO".into(),
            },
            ..Default::default()
        }
    }

    #[test]
    fn paints() {
        for ask in [false, true] {
            let (w, h, px) = paint::paint_rgba(&sample(ask), 1280, 720);
            assert_eq!(px.len(), (w * h) as usize);
            assert!(px.iter().any(|p| p[3] == 255));
        }
        // The background is see-through (see = 20 -> alpha 204).
        let (_, _, px) = paint::paint_rgba(&sample(false), 1280, 720);
        assert!(px.iter().any(|p| p[3] == 204));
        let mut frame = Frame::default();
        let mut hits = HitMap::new();
        let out = OutputKey { width: 1280, height: 720, squeeze: (4096, 4096) };
        paint::paint(&sample(false), out, &mut frame, &mut hits);
        assert!(!hits.is_empty());
    }

    /// A picture of the look in `VSV_MENU_SHOT` (a .ppm file), to compare with Darner's.
    #[test]
    #[ignore = "writes a picture; run with VSV_MENU_SHOT"]
    fn look_picture() {
        let Some(path) = std::env::var_os("VSV_MENU_SHOT") else { return };
        let (w, h, px) = paint::paint_rgba(&sample(false), 1920, 1080);
        let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
        for p in px {
            ppm.extend_from_slice(&p[..3]);
        }
        std::fs::write(path, ppm).unwrap();
    }

    #[test]
    fn pointer_action_table_covers_every_hit_kind() {
        let (mut s, dir) = scratch_state("ptr-table");
        s.menu.open = true;
        s.menu.look.tab = 1;
        assert!(s.menu.look.focus_visible);
        let tabs = tabs(&s);
        let tab1 = &tabs[1];
        let items1 = rows(tab1);
        let gamma_item = items1.iter().position(|it| matches!(it, Item::Opt(o) if s.opts[*o].def.key == "gamma")).expect("gamma item");
        let gamma_opt = match items1[gamma_item] {
            Item::Opt(o) => o,
            _ => unreachable!(),
        };
        let gamma_line = item_to_line(tab1, gamma_item) as u16;
        let tab3 = &tabs[3];
        let items3 = rows(tab3);
        let see_item = items3.iter().position(|it| matches!(it, Item::See)).expect("see item");
        let see_line = item_to_line(tab3, see_item) as u16;
        assert!(gamma_line as usize > gamma_item + 1, "gamma sits after at least two headings");
        assert_eq!(line_to_item(tab1, 0), None);
        assert_eq!(line_to_item(tab1, gamma_line as usize), Some(gamma_item));

        let mut hits: HitMap<DockHit> = HitMap::new();
        hits.push(Rect::new(10.0, 10.0, 50.0, 20.0), DockHit::Tab(3));
        hits.push(Rect::new(70.0, 10.0, 50.0, 20.0), DockHit::Tab(1));
        hits.push(Rect::new(10.0, 40.0, 100.0, 20.0), DockHit::Row(gamma_line));
        hits.push(Rect::new(120.0, 40.0, 20.0, 20.0), DockHit::Prev(gamma_line));
        hits.push(Rect::new(150.0, 40.0, 20.0, 20.0), DockHit::Next(gamma_line));
        hits.push(Rect::new(180.0, 40.0, 20.0, 20.0), DockHit::Toggle(see_line));
        hits.push(Rect::new(10.0, 80.0, 80.0, 20.0), DockHit::Option(2));
        hits.push(Rect::new(10.0, 110.0, 40.0, 20.0), DockHit::ResetTab);
        hits.push(Rect::new(60.0, 110.0, 40.0, 20.0), DockHit::ResetNo);
        hits.push(Rect::new(110.0, 110.0, 40.0, 20.0), DockHit::ResetYes);
        hits.push(Rect::new(200.0, 10.0, 28.0, 28.0), DockHit::Close);

        let h = hits.at(15.0, 45.0);
        assert!(on_pointer_hit(&mut s, ptr_move(15.0, 45.0), h, None));
        assert_eq!(s.menu.look.hover, Some(DockHit::Row(gamma_line)));
        assert!(!on_pointer_hit(&mut s, ptr_move(15.0, 45.0), h, None));

        let miss = hits.at(500.0, 500.0);
        assert!(on_pointer_hit(&mut s, ptr_click(500.0, 500.0), miss, miss));
        assert_eq!(s.menu.look.hover, None);
        assert!(!on_pointer_hit(&mut s, ptr_click(500.0, 500.0), miss, miss));
        assert!(s.menu.open);

        let t3 = hits.at(20.0, 15.0);
        assert!(on_pointer_hit(&mut s, ptr_click(20.0, 15.0), t3, t3));
        assert_eq!(s.menu.look.tab, 3);
        assert!(!s.menu.look.focus_visible);
        assert_eq!(menu::see(&s), 20);
        let tog_h = hits.at(185.0, 45.0);
        assert!(on_pointer_hit(&mut s, ptr_click(185.0, 45.0), tog_h, tog_h));
        assert_eq!(s.menu.look.row[3], see_item);
        assert_eq!(menu::see(&s), 30);

        let t1 = hits.at(80.0, 15.0);
        assert!(on_pointer_hit(&mut s, ptr_click(80.0, 15.0), t1, t1));
        assert_eq!(s.menu.look.tab, 1);

        let row_h = hits.at(20.0, 45.0);
        assert!(on_pointer_hit(&mut s, ptr_click(20.0, 45.0), row_h, row_h));
        assert_eq!(s.menu.look.row[1], gamma_item);
        assert_eq!(s.opts[gamma_opt].wanted, None);

        let next_h = hits.at(155.0, 45.0);
        assert!(on_pointer_hit(&mut s, ptr_click(155.0, 45.0), next_h, next_h));
        assert_eq!(s.opts[gamma_opt].wanted, Some(0));
        let prev_h = hits.at(125.0, 45.0);
        assert!(on_pointer_hit(&mut s, ptr_click(125.0, 45.0), prev_h, prev_h));
        assert_eq!(s.opts[gamma_opt].wanted, None);

        s.menu.look.row[1] = gamma_item;
        s.menu.look.choosing = Some(0);
        let opt_h = hits.at(20.0, 85.0);
        assert!(on_pointer_hit(&mut s, ptr_click(20.0, 85.0), opt_h, opt_h));
        assert_eq!(s.menu.look.choosing, None);
        assert_eq!(s.opts[gamma_opt].wanted, Some(1));

        let reset_h = hits.at(20.0, 115.0);
        let no_h = hits.at(70.0, 115.0);
        let yes_h = hits.at(120.0, 115.0);
        assert!(on_pointer_hit(&mut s, ptr_click(20.0, 115.0), reset_h, reset_h));
        assert!(s.menu.look.ask_reset);
        assert!(on_pointer_hit(&mut s, ptr_click(70.0, 115.0), no_h, no_h));
        assert!(!s.menu.look.ask_reset);
        assert_eq!(s.opts[gamma_opt].wanted, Some(1));
        assert!(on_pointer_hit(&mut s, ptr_click(20.0, 115.0), reset_h, reset_h));
        assert!(on_pointer_hit(&mut s, ptr_click(120.0, 115.0), yes_h, yes_h));
        assert!(!s.menu.look.ask_reset);
        assert_eq!(s.opts[gamma_opt].wanted, None);

        let close_h = hits.at(210.0, 20.0);
        assert!(!on_pointer_hit(&mut s, ptr_click(210.0, 20.0), close_h, close_h));
        assert!(!s.menu.open);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn restart_guard_requires_two_presses_via_keyboard_and_pointer() {
        let (mut s, dir) = scratch_state("restart-guard");
        s.menu.open = true;
        s.menu.look.tab = 4;
        TEST_RESTART_CALLS.with(|c| c.set(0));
        TEST_RESTART_RESULT.with(|r| r.set(Some(true)));

        let tabs = tabs(&s);
        let tab4 = &tabs[4];
        let items4 = rows(tab4);
        let restart_item = items4.iter().position(|it| matches!(it, Item::Restart)).expect("restart item");
        let restart_line = item_to_line(tab4, restart_item) as u16;
        let other_line = item_to_line(tab4, 0) as u16;

        s.menu.look.row = vec![0, 0, 0, 0, restart_item];
        act_on(&mut s, CONFIRM);
        assert_eq!(TEST_RESTART_CALLS.with(|c| c.get()), 0);
        assert_eq!(s.menu.note.as_deref(), Some(t("look.restart.again")));
        assert_eq!(view(&s).note_kind, NoteKind::Error);
        act_on(&mut s, CONFIRM);
        assert_eq!(TEST_RESTART_CALLS.with(|c| c.get()), 1);
        assert_eq!(s.menu.note, None);

        TEST_RESTART_RESULT.with(|r| r.set(Some(false)));
        act_on(&mut s, CONFIRM);
        act_on(&mut s, CONFIRM);
        assert_eq!(TEST_RESTART_CALLS.with(|c| c.get()), 2);
        assert_eq!(s.menu.note.as_deref(), Some(t("look.restart.failed")));
        assert_eq!(view(&s).note_kind, NoteKind::Error);

        TEST_RESTART_RESULT.with(|r| r.set(Some(true)));
        s.menu.note = None;
        s.menu.look.row[4] = 0;
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::Toggle(restart_line)), Some(DockHit::Toggle(restart_line))));
        assert_eq!(TEST_RESTART_CALLS.with(|c| c.get()), 2);
        assert_eq!(s.menu.note.as_deref(), Some(t("look.restart.again")));
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 20.0), Some(DockHit::Row(other_line)), Some(DockHit::Row(other_line))));
        assert_eq!(s.menu.note, None);
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::Toggle(restart_line)), Some(DockHit::Toggle(restart_line))));
        assert_eq!(TEST_RESTART_CALLS.with(|c| c.get()), 2);
        assert_eq!(s.menu.note.as_deref(), Some(t("look.restart.again")));
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::Toggle(restart_line)), Some(DockHit::Toggle(restart_line))));
        assert_eq!(TEST_RESTART_CALLS.with(|c| c.get()), 3);

        s.menu.note = None;
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::Next(restart_line)), Some(DockHit::Next(restart_line))));
        assert_eq!(TEST_RESTART_CALLS.with(|c| c.get()), 3);
        assert_eq!(s.menu.note.as_deref(), Some(t("look.restart.again")));
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::Next(restart_line)), Some(DockHit::Next(restart_line))));
        assert_eq!(TEST_RESTART_CALLS.with(|c| c.get()), 4);
        TEST_RESTART_RESULT.with(|r| r.set(None));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wheel_scroll_clamps_and_keyboard_nav_resnaps_cursor_into_view() {
        let (mut s, dir) = scratch_state("scroll");
        s.menu.open = true;
        let v0 = view(&s);
        let heights: Vec<(f32, bool)> = v0.lines.iter().map(|l| (line_height(l), matches!(l, Line::Heading(_)))).collect();
        let max_s = max_scroll_for_heights(&heights);
        assert!(max_s >= 4, "Display tab must overflow viewport (max_s={max_s})");
        assert_eq!(v0.scroll, 0);
        assert!(visible_lines(&v0.lines, v0.scroll).contains(&v0.picked));

        // Wheel down by 1 notch scrolls +3 lines without snapping back to cursor.
        assert!(on_pointer_hit(&mut s, ptr_wheel(-1.0), None, None));
        let v1 = view(&s);
        assert_eq!(v1.scroll, 3.min(max_s));
        assert!(s.menu.look.manual_scroll);

        // Large wheel down clamps at max_s where the final line is visible.
        assert!(on_pointer_hit(&mut s, ptr_wheel(-100.0), None, None));
        let v2 = view(&s);
        assert_eq!(v2.scroll, max_s);
        assert_eq!(visible_lines(&v2.lines, v2.scroll).end, v2.lines.len());
        assert!(!visible_lines(&v2.lines, v2.scroll).contains(&v2.picked));

        // Keyboard navigation snaps the cursor back into the visible range.
        act_on(&mut s, DOWN);
        let v3 = view(&s);
        assert!(!s.menu.look.manual_scroll);
        assert!(visible_lines(&v3.lines, v3.scroll).contains(&v3.picked));

        // Wheel up clamps at 0.
        assert!(on_pointer_hit(&mut s, ptr_wheel(100.0), None, None));
        assert_eq!(view(&s).scroll, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn view_populates_tab_keys_focus_visible_and_note_kind() {
        let (mut s, dir) = scratch_state("view-fields");
        s.menu.look.pad = false;
        let v = view(&s);
        assert_eq!(v.tab_keys, ["Q", "E"]);
        assert!(v.focus_visible);
        assert_eq!(v.note_kind, NoteKind::Info);

        s.menu.look.pad = true;
        s.menu.look.focus_visible = false;
        let v_pad = view(&s);
        assert_eq!(v_pad.tab_keys, ["LB", "RB"]);
        assert!(!v_pad.focus_visible);

        s.menu.note = Some(t("look.restart.again").to_owned());
        assert_eq!(view(&s).note_kind, NoteKind::Error);
        s.menu.note = Some(t("look.heap.refused").to_owned());
        assert_eq!(view(&s).note_kind, NoteKind::Warn);
        s.menu.note = Some(vesuvite_core::i18n::format("menu.note.fixed_by_env", &[&"VSV_GAMMA"]));
        assert_eq!(view(&s).note_kind, NoteKind::Warn);
        s.menu.note = Some(t("look.preset.performance.applied").to_owned());
        assert_eq!(view(&s).note_kind, NoteKind::Ok);
        s.menu.note = Some(vesuvite_core::i18n::format("share.exported", &[&5, &"file.ini"]));
        assert_eq!(view(&s).note_kind, NoteKind::Ok);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_hits_rejected_after_tab_switch_and_accepted_after_fresh_paint() {
        let _guard = HITS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        HITS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 0);
        let (mut s, dir) = scratch_state("stale-tab");
        s.menu.open = true;
        let out = OutputKey { width: 1280, height: 720, squeeze: (4096, 4096) };

        // Paint, publish, and display Tab 0.
        s.menu.look.bump_view_gen();
        let v0 = view(&s);
        assert_eq!(v0.tab, 0);
        let hits0 = paint_and_publish(&v0, out, 10);
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 10);
        let (t0_x, t0_y) = hit_center(&hits0, |h| matches!(h, DockHit::Next(_) | DockHit::Toggle(_)));

        // Switch to Tab 1 via keyboard; displayed surface still belongs to Tab 0's older view_gen.
        act_on(&mut s, NEXT_PAGE);
        assert_eq!(s.menu.look.tab, 1);
        assert!(s.menu.look.view_gen() > v0.view_gen);
        let tabs = tabs(&s);
        let items1 = rows(&tabs[1]);
        let res_item = items1.iter().position(|it| matches!(it, Item::Opt(o) if s.opts[*o].def.key == "resolution")).expect("resolution on tab 1");
        let res_opt = match items1[res_item] {
            Item::Opt(o) => o,
            _ => unreachable!(),
        };
        let res_before = s.opts[res_opt].wanted;
        let row1_before = s.menu.look.row[1];
        let wanted_before: Vec<_> = s.opts.iter().map(|o| o.wanted).collect();

        assert!(!on_pointer(&mut s, ptr_click(t0_x, t0_y)));
        assert_eq!(s.menu.look.tab, 1);
        assert_eq!(s.menu.look.row[1], row1_before);
        assert_eq!(s.opts.iter().map(|o| o.wanted).collect::<Vec<_>>(), wanted_before);

        let v1 = view(&s);
        assert_eq!(v1.tab, 1);
        assert_eq!(v1.view_gen, s.menu.look.view_gen());
        let hits1 = paint_and_publish(&v1, out, 11);
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 11);
        let res_line = item_to_line(&tabs[1], res_item) as u16;
        let (res_x, res_y) = hit_center(&hits1, |h| matches!(h, DockHit::Next(l) | DockHit::Toggle(l) if l == res_line));
        assert!(on_pointer(&mut s, ptr_click(res_x, res_y)));
        assert_ne!(s.opts[res_opt].wanted, res_before);

        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 0);
        HITS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn restart_guard_full_pipeline_uses_press_coords_when_cursor_moves() {
        let _guard = HITS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        HITS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 0);
        let (mut s, dir) = scratch_state("restart-pipeline");
        s.menu.open = true;
        TEST_RESTART_CALLS.with(|c| c.set(0));
        TEST_RESTART_RESULT.with(|r| r.set(Some(true)));
        let out = OutputKey { width: 1280, height: 720, squeeze: (4096, 4096) };

        let tabs = tabs(&s);
        s.menu.look.tab = 4;
        let items4 = rows(&tabs[4]);
        let restart_item = items4.iter().position(|it| matches!(it, Item::Restart)).expect("restart item");
        let restart_line = item_to_line(&tabs[4], restart_item) as u16;
        s.menu.look.row = vec![0, 0, 0, 0, restart_item];
        snap_scroll(&mut s, &tabs);
        s.menu.look.bump_view_gen();

        // Click 1: press on Restart control, then drag cursor onto a different row before take().
        let v1 = view(&s);
        let hits1 = paint_and_publish(&v1, out, 20);
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 20);
        let (rx, ry) = hit_center(&hits1, |h| h == DockHit::Toggle(restart_line));
        let (ox, oy) = hit_center(&hits1, |h| matches!(h, DockHit::Row(l) if l != restart_line));
        vesuvite_gpu::overlay::pointer::clear();
        vesuvite_gpu::overlay::pointer::feed_output(rx, ry, true, 0.0);
        vesuvite_gpu::overlay::pointer::feed_output(ox, oy, true, 0.0);
        let ev1 = vesuvite_gpu::overlay::pointer::take().expect("click 1 event");
        assert!(ev1.pressed);
        assert_eq!((ev1.press_x, ev1.press_y), (rx, ry));
        assert_eq!((ev1.x, ev1.y), (ox, oy));
        assert!(on_pointer(&mut s, ev1));
        assert_eq!(TEST_RESTART_CALLS.with(|c| c.get()), 0);
        assert_eq!(s.menu.note.as_deref(), Some(t("look.restart.again")));
        assert_eq!(view(&s).note_kind, NoteKind::Error);

        // Fresh paint and display after arming publishes updated view_gen; Click 2 triggers restart even if cursor moves afterward.
        let v2 = view(&s);
        assert!(v2.view_gen > v1.view_gen);
        let hits2 = paint_and_publish(&v2, out, 21);
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 21);
        let (rx2, ry2) = hit_center(&hits2, |h| h == DockHit::Toggle(restart_line));
        vesuvite_gpu::overlay::pointer::feed_output(rx2, ry2, false, 0.0);
        let _ = vesuvite_gpu::overlay::pointer::take();
        vesuvite_gpu::overlay::pointer::feed_output(rx2, ry2, true, 0.0);
        vesuvite_gpu::overlay::pointer::feed_output(ox, oy, true, 0.0);
        let ev2 = vesuvite_gpu::overlay::pointer::take().expect("click 2 event");
        assert!(on_pointer(&mut s, ev2));
        assert_eq!(TEST_RESTART_CALLS.with(|c| c.get()), 1);

        vesuvite_gpu::overlay::pointer::clear();
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 0);
        HITS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        TEST_RESTART_RESULT.with(|r| r.set(None));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn clicks_wait_for_compositor_displayed_generation() {
        let _guard = HITS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        HITS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 0);
        let (mut s, dir) = scratch_state("display-gen");
        s.menu.open = true;
        s.menu.look.bump_view_gen();
        let out1 = OutputKey { width: 1280, height: 720, squeeze: (4096, 4096) };
        let out2 = OutputKey { width: 1920, height: 1080, squeeze: (4096, 4096) };

        // Before the compositor displays any frame (generation 0), clicks must not resolve.
        let v1 = view(&s);
        let hits1 = paint_and_publish(&v1, out1, 101);
        let (t1_x1, t1_y1) = hit_center(&hits1, |h| h == DockHit::Tab(1));
        assert!(!on_pointer(&mut s, ptr_click(t1_x1, t1_y1)));
        assert_eq!(s.menu.look.tab, 0);

        // Display G1, then publish G2 at out2 without advancing displayed_generation; G2 coords must not resolve yet.
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 101);
        let hits2 = paint_and_publish(&v1, out2, 102);
        let (t1_x2, t1_y2) = hit_center(&hits2, |h| h == DockHit::Tab(1));
        assert!(hits1.at(t1_x2, t1_y2).is_none(), "out2 tab hit must lie outside out1 dock bounds");
        assert!(!on_pointer(&mut s, ptr_click(t1_x2, t1_y2)));
        assert_eq!(s.menu.look.tab, 0);

        // Once the compositor displays G2, clicks resolve against G2 and switch to Tab 1.
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 102);
        assert!(on_pointer(&mut s, ptr_click(t1_x2, t1_y2)));
        assert_eq!(s.menu.look.tab, 1);

        // Paint G3 for Tab 1 without advancing displayed_generation; Tab 1 control clicks stay blocked until G3 displays.
        let v3 = view(&s);
        assert_eq!(v3.tab, 1);
        let hits3 = paint_and_publish(&v3, out2, 103);
        let tabs = tabs(&s);
        let items1 = rows(&tabs[1]);
        let res_item = items1.iter().position(|it| matches!(it, Item::Opt(o) if s.opts[*o].def.key == "resolution")).expect("resolution");
        let res_opt = match items1[res_item] {
            Item::Opt(o) => o,
            _ => unreachable!(),
        };
        let res_before = s.opts[res_opt].wanted;
        let res_line = item_to_line(&tabs[1], res_item) as u16;
        let (res_x, res_y) = hit_center(&hits3, |h| matches!(h, DockHit::Next(l) | DockHit::Toggle(l) if l == res_line));
        assert!(!on_pointer(&mut s, ptr_click(res_x, res_y)));
        assert_eq!(s.opts[res_opt].wanted, res_before);

        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 103);
        assert!(on_pointer(&mut s, ptr_click(res_x, res_y)));
        assert_ne!(s.opts[res_opt].wanted, res_before);

        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 0);
        HITS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn repeated_repaint_for_same_output_does_not_starve_inflight_paint() {
        let _guard = HITS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (mut s, dir) = scratch_state("repaint-non-starve");
        s.menu.open = true;
        s.menu.look.bump_view_gen();
        let view_gen = s.menu.look.view_gen();
        let out = overlay_output();
        let perf_size = vesuvite_gpu::overlay::perf::size();
        let key = PaintKey { view_gen, output: out, perf_size };

        let epoch_before = {
            let (lock, _) = &DOCK;
            let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
            slot.open = true;
            slot.pending = None;
            slot.in_flight_key = Some(key);
            slot.last_painted_key = None;
            slot.epoch
        };

        // Repeated repaint requests for the active (view_gen, out) must never bump epoch or cancel the paint.
        for _ in 0..5 {
            repaint_for_output(&mut s);
        }
        {
            let (lock, _) = &DOCK;
            let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(slot.epoch, epoch_before);
            assert!(slot.pending.is_none());
            assert_eq!(slot.in_flight_key, Some(key));
            assert_eq!(s.menu.look.view_gen(), view_gen);
            slot.in_flight_key = None;
            slot.last_painted_key = Some(key);
        }

        // A trailing repaint request after the matching paint completes is also a no-op.
        repaint_for_output(&mut s);
        {
            let (lock, _) = &DOCK;
            let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(slot.epoch, epoch_before);
            assert!(slot.pending.is_none());
            assert_eq!(slot.last_painted_key, Some(key));
            slot.last_painted_key = Some(PaintKey {
                view_gen,
                output: OutputKey { width: out.width + 1, height: out.height, squeeze: out.squeeze },
                perf_size,
            });
        }

        // Once the output actually differs from last_painted_key, repaint_for_output bumps epoch without changing view_gen.
        repaint_for_output(&mut s);
        {
            let (lock, _) = &DOCK;
            let slot = lock.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(slot.epoch, epoch_before.wrapping_add(1));
            assert!(slot.in_flight_key == Some(key) || slot.last_painted_key == Some(key));
            assert_eq!(s.menu.look.view_gen(), view_gen);
        }

        hide();
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn refresh_if_open_repaints_an_open_dock_and_ignores_closed_or_classic() {
        let _guard = HITS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (mut s, dir) = scratch_state("refresh-if-open");
        let epoch = || DOCK.0.lock().unwrap_or_else(|e| e.into_inner()).epoch;
        s.menu.look.bump_view_gen();

        let gen_closed = s.menu.look.view_gen();
        let epoch_closed = epoch();
        refresh_if_open(&mut s);
        assert_eq!(s.menu.look.view_gen(), gen_closed);
        assert_eq!(epoch(), epoch_closed);

        s.menu.open = true;
        menu::try_set_value(&mut s, "style", Some("classic")).expect("classic style");
        refresh_if_open(&mut s);
        assert_eq!(s.menu.look.view_gen(), gen_closed);
        assert_eq!(epoch(), epoch_closed);

        menu::try_set_value(&mut s, "style", None).expect("new style");
        assert!(!menu::classic(&s));
        let out = overlay_output();
        let perf_size = vesuvite_gpu::overlay::perf::size();
        {
            let mut slot = DOCK.0.lock().unwrap_or_else(|e| e.into_inner());
            slot.open = true;
            slot.pending = None;
            slot.in_flight_key = None;
            slot.last_painted_key = Some(PaintKey { view_gen: gen_closed, output: out, perf_size });
        }
        let epoch_open = epoch();
        refresh_if_open(&mut s);
        let gen_open = s.menu.look.view_gen();
        assert_eq!(gen_open, gen_closed.wrapping_add(1).max(1));
        assert_eq!(epoch(), epoch_open.wrapping_add(1));
        let key = PaintKey { view_gen: gen_open, output: out, perf_size };
        {
            let slot = DOCK.0.lock().unwrap_or_else(|e| e.into_inner());
            assert!(slot.open);
            assert!(slot.in_flight_key == Some(key) || slot.last_painted_key == Some(key));
        }

        hide();
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn untested_notice_is_inside_the_painted_note_budget() {
        let (mut s, dir) = scratch_state("untested-notice-budget");
        let tabs = tabs(&s);
        s.menu.look.tab = 4;
        s.menu.look.row = vec![0, 0, 0, 0, 0];
        let items4 = rows(&tabs[4]);
        let untested_idx = items4
            .iter()
            .position(|it| matches!(*it, Item::Opt(o) if s.opts[o].def.page == Page::Untested && s.opts[o].env.is_none()))
            .expect("untested row without env");
        s.menu.look.row[4] = untested_idx;
        let v = view(&s);
        assert!(v.notes.len() > 2, "row must carry timing + default notes besides the untested one: {:?}", v.notes);
        let painted = paint::painted_notes(&v.notes);
        assert!(painted.iter().any(|(_, right)| *right == t("menu.page_about.untested")), "untested notice not painted: {painted:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn frame_generation_is_switched_in_the_menu_and_says_what_it_needs_in_the_helps_place() {
        let _alone = super::super::tests::STATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (mut s, dir) = scratch_state("fg-switch");
        let o = s.opts.iter().position(|o| o.def.key == "frame_generation").expect("option");
        s.opts[o].env = None;
        let tabs = tabs(&s);
        let (tab, row) = tabs
            .iter()
            .enumerate()
            .find_map(|(i, tab)| rows(tab).iter().position(|it| matches!(*it, Item::Opt(at) if at == o)).map(|r| (i, r)))
            .expect("row");
        s.menu.look.tab = tab;
        s.menu.look.row = vec![0; tabs.len()];
        s.menu.look.row[tab] = row;
        let about = menu::setting_about(s.opts[o].def).to_owned();
        assert_eq!((view(&s).help_text, s.opts[o].display_text(None).contains(t("menu.choice.off"))), (about.clone(), true), "off is the default");
        for (value, asked) in [("2x", 1.0), ("off", 0.0)] {
            let pick = s.opts[o].def.choices.iter().position(|c| c.text == value);
            menu::try_change(&mut s, o, pick).expect("saved");
            assert_eq!((s.opts[o].running, s.opts[o].written()), (pick, Some(asked)), "at once");
            assert!(std::fs::read_to_string(&s.path).expect("settings.ini").contains(&format!("frame_generation = {value}")));
            // No DLSS in this process.
            let want = if asked == 0.0 { about.clone() } else { t("status.fg_no_dlss").to_owned() };
            assert_eq!(view(&s).help_text, want, "{value}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn all_rows_placed_with_zero_duplicates_or_orphans() {
        let (mut s, dir) = scratch_state("catalog-inventory");
        let tabs = tabs(&s);
        let names: Vec<&str> = tabs.iter().map(|tab| tab.name).collect();
        assert_eq!(
            names,
            vec!["look.tab.performance", "look.tab.display", "look.tab.controls", "look.tab.hud", "look.tab.advanced"]
        );
        for tab in &tabs {
            assert!(tab.sections.iter().all(|sec| sec.title != "look.section.other"));
        }

        let mut opt_counts = vec![0usize; s.opts.len()];
        let mut start_counts = vec![0usize; super::super::extra::STARTS.len()];
        let mut specials: std::collections::BTreeMap<&'static str, usize> = std::collections::BTreeMap::new();
        for (tab_idx, tab) in tabs.iter().enumerate() {
            for sec in &tab.sections {
                for &item in &sec.items {
                    match item {
                        Item::Opt(o) => {
                            opt_counts[o] += 1;
                            if s.opts[o].def.page == Page::Untested {
                                assert_eq!(tab_idx, 4);
                                assert!(UNTESTED_SECTIONS.contains(&sec.title));
                            }
                        }
                        Item::Start(i) => start_counts[i] += 1,
                        Item::Console => *specials.entry("console").or_default() += 1,
                        Item::KeyboardDriving => *specials.entry("keyboard_driving").or_default() += 1,
                        Item::Style => *specials.entry("style").or_default() += 1,
                        Item::See => *specials.entry("see").or_default() += 1,
                        Item::Text => *specials.entry("text").or_default() += 1,
                        Item::Heap => *specials.entry("heap").or_default() += 1,
                        Item::Export => *specials.entry("export").or_default() += 1,
                        Item::Import => *specials.entry("import").or_default() += 1,
                        Item::Restart => *specials.entry("restart").or_default() += 1,
                        Item::Veprof => *specials.entry("veprof").or_default() += 1,
                        Item::CardTimes => *specials.entry("card_times").or_default() += 1,
                    }
                }
            }
        }

        let picture_count = s.opts.iter().filter(|o| o.def.page == Page::Picture).count();
        let untested_count = s.opts.iter().filter(|o| o.def.page == Page::Untested).count();
        assert_eq!(picture_count, 23);
        assert_eq!(untested_count, 81);
        for (o, &count) in opt_counts.iter().enumerate() {
            assert_eq!(count, 1, "option {} placed {count} times", s.opts[o].def.key);
        }
        let panel_color = super::super::extra::start("panel_color").expect("panel_color");
        assert_eq!(start_counts[panel_color], 0);
        let placed_starts = start_counts.iter().filter(|&&c| c == 1).count();
        // Both chose among parts of the removed D3D12 host: their values are kept, and nothing reads them.
        let without_effect = ["fg_backend", "mfg_unlocker"];
        assert_eq!(placed_starts, 20);
        for (i, &count) in start_counts.iter().enumerate() {
            if i != panel_color {
                let key = super::super::extra::STARTS[i].key;
                let want = usize::from(!without_effect.contains(&key));
                assert_eq!(count, want, "start {key} placed {count} times");
            }
        }
        assert_eq!(specials.len(), 11);
        assert!(specials.values().all(|&c| c == 1));

        s.menu.look.tab = 4;
        s.menu.look.row = vec![0, 0, 0, 0, 0];
        let v_mem = view(&s);
        assert!(!v_mem.notes.iter().any(|n| n.contains(t("menu.page_about.untested"))));
        let items4 = rows(&tabs[4]);
        let untested_idx = items4
            .iter()
            .position(|it| matches!(*it, Item::Opt(o) if s.opts[o].def.page == Page::Untested))
            .expect("untested row on tab 4");
        s.menu.look.row[4] = untested_idx;
        let v_untested = view(&s);
        assert!(v_untested.notes.iter().any(|n| n.contains(t("menu.page_about.untested"))));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preset_backup_clear_abort_and_retry_on_performance_tab_reset() {
        let (mut s, dir) = scratch_state("preset-backup-abort");
        let fr_opt = s.opts.iter().position(|o| o.def.key == "frame_rate").expect("frame_rate");
        let reflex_opt = s.opts.iter().position(|o| o.def.key == "reflex").expect("reflex");
        let up_mode_opt = s.opts.iter().position(|o| o.def.key == "upscaler_mode").expect("upscaler_mode");
        let tex_opt = s.opts.iter().position(|o| o.def.key == "texture_detail").expect("texture_detail");

        menu::try_change(&mut s, fr_opt, Some(1)).expect("set frame_rate");
        s.opts[reflex_opt].env = Some(("on".to_owned(), 1.0));
        super::super::extra::apply_performance_preset(&mut s);
        assert!(super::super::extra::performance_backup_available(&s));
        let up_before = s.opts[up_mode_opt].wanted;
        let tex_before = s.opts[tex_opt].wanted;
        assert!(up_before.is_some());
        assert!(tex_before.is_some());

        std::fs::create_dir_all(dir.join("menu_style.ini.new")).expect("block menu write");
        s.menu.look.tab = 0;
        confirm_tab_reset(&mut s);
        assert_eq!(view(&s).note_kind, NoteKind::Error);
        assert_ne!(s.menu.note.as_deref(), Some(t("look.reset.done")));
        assert!(super::super::extra::performance_backup_available(&s));
        assert_eq!(s.opts[fr_opt].wanted, Some(1));
        assert_eq!(s.opts[up_mode_opt].wanted, up_before);
        assert_eq!(s.opts[tex_opt].wanted, tex_before);
        assert!(s.opts[reflex_opt].env.is_some());

        std::fs::remove_dir(dir.join("menu_style.ini.new")).expect("unblock menu write");
        confirm_tab_reset(&mut s);
        assert!(!super::super::extra::performance_backup_available(&s));
        assert_eq!(s.opts[fr_opt].wanted, None);
        assert_eq!(s.opts[up_mode_opt].wanted, None);
        assert_eq!(s.opts[tex_opt].wanted, None);
        assert!(s.opts[reflex_opt].env.is_some());
        assert_eq!(s.menu.note.as_deref(), Some(t("look.reset.done")));
        assert_eq!(view(&s).note_kind, NoteKind::Ok);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn severity_precedence_error_beats_earlier_warn_during_tab_reset() {
        let (mut s, dir) = scratch_state("severity-precedence");
        let gamma_opt = s.opts.iter().position(|o| o.def.key == "gamma").expect("gamma");
        menu::try_change(&mut s, gamma_opt, Some(1)).expect("set gamma");

        let mut best: Option<(NoteKind, String)> = None;
        fold_note(&mut best, (NoteKind::Warn, t("look.display.next_start").to_owned()));
        fold_note(&mut best, (NoteKind::Info, "info".to_owned()));
        assert_eq!(best.as_ref().map(|(k, _)| *k), Some(NoteKind::Warn));
        fold_note(&mut best, (NoteKind::Error, "save err".to_owned()));
        assert_eq!(best, Some((NoteKind::Error, "save err".to_owned())));
        fold_note(&mut best, (NoteKind::Warn, "later warn".to_owned()));
        assert_eq!(best, Some((NoteKind::Error, "save err".to_owned())));

        std::fs::create_dir_all(dir.join("settings.ini.new")).expect("block settings write");
        s.menu.look.tab = 1;
        confirm_tab_reset(&mut s);
        assert_eq!(view(&s).note_kind, NoteKind::Error);
        assert_ne!(s.menu.note.as_deref(), Some(t("look.display.next_start")));
        assert_ne!(s.menu.note.as_deref(), Some(t("look.reset.done")));
        assert_eq!(s.opts[gamma_opt].wanted, Some(1));
        std::fs::remove_dir(dir.join("settings.ini.new")).expect("unblock settings write");
        let _ = std::fs::remove_dir_all(&dir);
    }

    const CONTROLS_CHILD_ENV: &str = "VSV_LOOK_CONTROLS_CHILD";

    // The controls store is process-global and path-fixed at first use, so the real-store body runs in a child process pointed at a temp file.
    #[test]
    fn controls_tab_keyboard_driving_write_failure_and_retry() {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!("vesuvite-look-controls-child-{}-{}", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let controls = dir.join("controls.ini");
        std::fs::write(&controls, "sensitivity = 2.00\r\ninvert_y = 1\r\nwheel_invert = 1\r\nvehicle_auto_center = 0\r\nkeyboard_driving = 1\r\n").expect("seed controls");

        let name = format!("{}::controls_tab_reset_child", module_path!().split_once("::").map_or("", |(_, rest)| rest));
        let mut cmd = std::process::Command::new(std::env::current_exe().expect("test exe"));
        cmd.args(["--exact", name.as_str(), "--ignored", "--test-threads=1"]).env(CONTROLS_CHILD_ENV, &controls).env("VSV_CONTROLS_INI", &controls);
        for var in [
            "VSV_MOUSE_SENS",
            "DARNER_MOUSE_SENS",
            "VSV_MOUSE_INVERT_Y",
            "DARNER_MOUSE_INVERT_Y",
            "VSV_WHEEL_SCROLL_INVERT",
            "DARNER_WHEEL_SCROLL_INVERT",
            "VSV_VEHICLE_AUTO_CENTER",
            "DARNER_VEHICLE_AUTO_CENTER",
            "VSV_KEYBOARD_DRIVING",
            "VSV_CONTROLS",
        ] {
            cmd.env_remove(var);
        }
        let out = cmd.output().expect("spawn child test");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && stdout.contains("1 passed"), "child failed ({}):\n{stdout}\n{stderr}", out.status);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "subprocess body of controls_tab_keyboard_driving_write_failure_and_retry"]
    fn controls_tab_reset_child() {
        let controls = PathBuf::from(std::env::var_os(CONTROLS_CHILD_ENV).expect("runs only as the parent test's subprocess"));
        assert_eq!(std::env::var_os("VSV_CONTROLS_INI").map(PathBuf::from).as_deref(), Some(controls.as_path()));
        assert_eq!(mouse::controls_path(), controls, "store must be bound to the isolated file before anything is written");
        assert!(mouse::keyboard_driving_wanted());

        let (mut s, dir) = scratch_state("controls-kd-retry");
        let blocker = controls.with_extension("ini.new");
        std::fs::create_dir_all(&blocker).expect("block controls atomic save");

        s.menu.look.tab = 2;
        confirm_tab_reset(&mut s);
        assert!(s.menu.keyboard_driving_save_failed);
        assert_eq!(view(&s).note_kind, NoteKind::Error);
        assert_ne!(s.menu.note.as_deref(), Some(t("look.reset.done")));

        std::fs::remove_dir(&blocker).expect("unblock controls atomic save");
        confirm_tab_reset(&mut s);
        assert!(!s.menu.keyboard_driving_save_failed);
        assert_eq!(s.menu.note.as_deref(), Some(t("look.reset.done")));
        assert_eq!(view(&s).note_kind, NoteKind::Ok);

        let disk = std::fs::read_to_string(&controls).expect("read isolated controls");
        let value = |key: &str| {
            disk.lines().rev().find_map(|l| {
                let (k, v) = l.split_once('=')?;
                k.trim().eq_ignore_ascii_case(key).then(|| v.trim().to_ascii_lowercase())
            })
        };
        assert!(matches!(value("keyboard_driving").as_deref(), Some("0" | "false")), "keyboard_driving not reset: {disk:?}");
        assert_eq!(value("sensitivity").and_then(|v| v.parse::<f32>().ok()), Some(1.0), "sensitivity not reset: {disk:?}");
        assert_eq!(value("invert_y").as_deref(), Some("0"), "invert_y not reset: {disk:?}");
        assert_eq!(value("wheel_invert").as_deref(), Some("0"), "wheel_invert not reset: {disk:?}");
        assert_eq!(value("vehicle_auto_center").as_deref(), Some("1"), "vehicle_auto_center not reset: {disk:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_before_commit_failure_and_retry_for_picture_and_menu_specials() {
        let (mut s, dir) = scratch_state("wbc-retry");
        let tabs = tabs(&s);
        let items0 = rows(&tabs[0]);
        let fr_item = items0.iter().position(|it| matches!(*it, Item::Opt(o) if s.opts[o].def.key == "frame_rate")).expect("frame_rate");
        let fr_opt = match items0[fr_item] {
            Item::Opt(o) => o,
            _ => unreachable!(),
        };

        s.menu.look.tab = 0;
        s.menu.look.row = vec![fr_item, 0, 0, 0, 0];
        std::fs::create_dir_all(dir.join("settings.ini.new")).expect("block settings");
        act_on(&mut s, RIGHT);
        assert_eq!(s.opts[fr_opt].wanted, None);
        assert_eq!(view(&s).note_kind, NoteKind::Error);
        std::fs::remove_dir(dir.join("settings.ini.new")).expect("unblock settings");

        act_on(&mut s, RIGHT);
        let modified = s.opts[fr_opt].wanted;
        assert!(modified.is_some());
        std::fs::create_dir_all(dir.join("settings.ini.new")).expect("block settings for reset");
        confirm_tab_reset(&mut s);
        assert_eq!(s.opts[fr_opt].wanted, modified);
        assert_eq!(view(&s).note_kind, NoteKind::Error);
        assert_ne!(s.menu.note.as_deref(), Some(t("look.reset.done")));
        std::fs::remove_dir(dir.join("settings.ini.new")).expect("unblock settings for retry");

        confirm_tab_reset(&mut s);
        assert_eq!(s.opts[fr_opt].wanted, None);
        assert_eq!(s.menu.note.as_deref(), Some(t("look.reset.done")));

        if !menu::console_fixed() {
            let console_item = items0.iter().position(|it| matches!(it, Item::Console)).expect("console");
            s.menu.look.tab = 0;
            s.menu.look.row[0] = console_item;
            if !menu::series_s(&s) {
                act_on(&mut s, RIGHT);
            }
            assert!(menu::series_s(&s));
            std::fs::create_dir_all(dir.join("menu_style.ini.new")).expect("block menu for console");
            act_on(&mut s, RIGHT);
            assert!(menu::series_s(&s));
            assert_eq!(view(&s).note_kind, NoteKind::Error);
            confirm_tab_reset(&mut s);
            assert!(menu::series_s(&s));
            assert_eq!(view(&s).note_kind, NoteKind::Error);
            assert_ne!(s.menu.note.as_deref(), Some(t("look.reset.done")));
            std::fs::remove_dir(dir.join("menu_style.ini.new")).expect("unblock menu for console");
            confirm_tab_reset(&mut s);
            assert!(!menu::series_s(&s));
            assert_eq!(s.menu.note.as_deref(), Some(t("look.reset.done")));
        }

        let items3 = rows(&tabs[3]);
        let see_item = items3.iter().position(|it| matches!(it, Item::See)).expect("see");
        let text_item = items3.iter().position(|it| matches!(it, Item::Text)).expect("text");
        s.menu.look.tab = 3;
        menu::try_set_see(&mut s, 40).expect("set see");
        menu::try_set_value(&mut s, "text", Some("large")).expect("set text");
        std::fs::create_dir_all(dir.join("menu_style.ini.new")).expect("block menu for hud");

        s.menu.look.row[3] = see_item;
        act_on(&mut s, RIGHT);
        assert_eq!(menu::see(&s), 40);
        assert_eq!(view(&s).note_kind, NoteKind::Error);

        s.menu.look.row[3] = text_item;
        act_on(&mut s, RIGHT);
        assert_eq!(text_name(&s), "large");
        assert_eq!(view(&s).note_kind, NoteKind::Error);

        confirm_tab_reset(&mut s);
        assert_eq!(menu::see(&s), 40);
        assert_eq!(text_name(&s), "large");
        assert_eq!(view(&s).note_kind, NoteKind::Error);
        assert_ne!(s.menu.note.as_deref(), Some(t("look.reset.done")));

        std::fs::remove_dir(dir.join("menu_style.ini.new")).expect("unblock menu for hud");
        confirm_tab_reset(&mut s);
        assert_eq!(menu::see(&s), menu::SEE_DEFAULT);
        assert_eq!(text_name(&s), "small");
        assert_eq!(s.menu.note.as_deref(), Some(t("look.reset.done")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dropdown_wheel_scroll_and_keyboard_nav_keep_choosing_visible() {
        let _guard = HITS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (mut s, dir) = scratch_state("dropdown-scroll");
        let tabs = tabs(&s);
        let items1 = rows(&tabs[1]);
        let gamma_item = items1.iter().position(|it| matches!(*it, Item::Opt(o) if s.opts[o].def.key == "gamma")).expect("gamma");
        let gamma_opt = match items1[gamma_item] {
            Item::Opt(o) => o,
            _ => unreachable!(),
        };
        let count = s.opts[gamma_opt].def.choices.len() + 1;
        assert!(count > OPTIONS_SHOWN);

        s.menu.look.tab = 1;
        s.menu.look.row = vec![0, gamma_item, 0, 0, 0];
        act_on(&mut s, CONFIRM);
        assert_eq!(s.menu.look.choosing, Some(0));
        assert_eq!(s.menu.look.dropdown_scroll, 0);

        assert!(on_pointer_hit(&mut s, ptr_wheel(-3.0), None, None));
        let scroll_after = s.menu.look.dropdown_scroll;
        assert!(scroll_after > 0);
        let cur = s.menu.look.choosing.expect("choosing stays open");
        assert!(cur >= scroll_after && cur < scroll_after + OPTIONS_SHOWN);
        assert_eq!(view(&s).dropdown_scroll, scroll_after);

        for _ in 0..count {
            act_on(&mut s, DOWN);
            let k = s.menu.look.choosing.expect("choosing");
            let ds = s.menu.look.dropdown_scroll;
            assert!(k >= ds && k < (ds + OPTIONS_SHOWN).min(count), "choosing={k} outside {ds}..{}", ds + OPTIONS_SHOWN);
        }

        s.menu.look.choosing = Some(0);
        s.menu.look.dropdown_scroll = 0;
        act_on(&mut s, UP);
        assert_eq!(s.menu.look.choosing, Some(count - 1));
        assert_eq!(s.menu.look.dropdown_scroll, count - OPTIONS_SHOWN);

        assert!(on_pointer_hit(&mut s, ptr_wheel(count as f32), None, None));
        assert_eq!(s.menu.look.dropdown_scroll, 0);
        let clamped = s.menu.look.choosing.expect("clamped");
        assert!(clamped < OPTIONS_SHOWN);

        act_on(&mut s, CONFIRM);
        assert_eq!(s.menu.look.choosing, None);
        assert_eq!(s.menu.look.dropdown_scroll, 0);
        assert_eq!(s.opts[gamma_opt].wanted, menu::pick(clamped));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn three_state_opt_stays_choice_control() {
        let (mut s, dir) = scratch_state("three-state-choice");
        let tabs = tabs(&s);
        let items2 = rows(&tabs[2]);
        let fp_item = items2.iter().position(|it| matches!(*it, Item::Opt(o) if s.opts[o].def.key == "first_person")).expect("first_person");
        let fp_opt = match items2[fp_item] {
            Item::Opt(o) => o,
            _ => unreachable!(),
        };
        let fp_line = item_to_line(&tabs[2], fp_item);
        let inv_item = items2
            .iter()
            .position(|it| matches!(*it, Item::Start(i) if super::super::extra::STARTS[i].key == "invert_y"))
            .expect("invert_y");
        let inv_line = item_to_line(&tabs[2], inv_item);
        let kd_item = items2.iter().position(|it| matches!(it, Item::KeyboardDriving)).expect("keyboard_driving");
        let kd_line = item_to_line(&tabs[2], kd_item);

        s.menu.look.tab = 2;
        for wanted in [None, Some(0), Some(1)] {
            s.opts[fp_opt].wanted = wanted;
            let v = view(&s);
            match &v.lines[fp_line] {
                Line::Row { control, badge, .. } => {
                    assert_eq!(*control, Control::Choice, "wanted={wanted:?} must stay Choice");
                    assert_eq!(*badge, Some(BadgeKind::Live));
                }
                Line::Heading(_) => panic!("expected row"),
            }
            assert!(matches!(v.lines[inv_line], Line::Row { control: Control::Switch(_), .. }));
            assert!(matches!(v.lines[kd_line], Line::Row { control: Control::Switch(_), .. }));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn modal_input_contract_dropdown_open_wheel_dismiss_and_direct_reset_clicks() {
        let _guard = HITS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (mut s, dir) = scratch_state("modal-contract");
        s.menu.open = true;
        let tabs = tabs(&s);

        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::NextTab), Some(DockHit::NextTab)));
        assert_eq!(s.menu.look.tab, 1);
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::PrevTab), Some(DockHit::PrevTab)));
        assert_eq!(s.menu.look.tab, 0);

        s.menu.look.tab = 1;
        let items1 = rows(&tabs[1]);
        let gamma_item = items1.iter().position(|it| matches!(*it, Item::Opt(o) if s.opts[o].def.key == "gamma")).expect("gamma");
        let gamma_opt = match items1[gamma_item] {
            Item::Opt(o) => o,
            _ => unreachable!(),
        };
        let gamma_line = item_to_line(&tabs[1], gamma_item) as u16;
        let last_choice = s.opts[gamma_opt].def.choices.len();
        menu::try_change(&mut s, gamma_opt, Some(last_choice - 1)).expect("set gamma to last");

        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::OpenChoice(gamma_line)), Some(DockHit::OpenChoice(gamma_line))));
        assert_eq!(s.menu.look.choosing, Some(last_choice));
        assert!(s.menu.look.dropdown_scroll > 0);
        assert!(last_choice >= s.menu.look.dropdown_scroll && last_choice < s.menu.look.dropdown_scroll + OPTIONS_SHOWN);

        let wheel_and_press = PointerEvent { x: 10.0, y: 10.0, press_x: 10.0, press_y: 10.0, down: true, pressed: true, wheel: 2.0, moved: false };
        assert!(on_pointer_hit(&mut s, wheel_and_press, Some(DockHit::Option(0)), Some(DockHit::Option(0))));
        assert!(s.menu.look.choosing.is_some());
        assert_eq!(s.opts[gamma_opt].wanted, Some(last_choice - 1));

        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::DropdownBackdrop), Some(DockHit::DropdownBackdrop)));
        assert_eq!(s.menu.look.choosing, None);
        assert_eq!(s.menu.look.dropdown_scroll, 0);
        assert!(s.menu.open);

        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::OpenChoice(gamma_line)), Some(DockHit::OpenChoice(gamma_line))));
        assert!(on_pointer_hit(&mut s, ptr_click(500.0, 500.0), None, None));
        assert_eq!(s.menu.look.choosing, None);
        assert_eq!(s.menu.look.dropdown_scroll, 0);
        assert!(s.menu.open);

        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::OpenChoice(gamma_line)), Some(DockHit::OpenChoice(gamma_line))));
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::Close), Some(DockHit::Close)));
        assert_eq!(s.menu.look.choosing, None);
        assert!(s.menu.open);

        act_on(&mut s, RESET_ALL);
        assert!(s.menu.look.ask_reset);
        assert!(s.menu.look.reset_focus_yes);
        assert!(view(&s).reset_focus_yes);
        act_on(&mut s, LEFT);
        assert!(!s.menu.look.reset_focus_yes);
        assert!(!view(&s).reset_focus_yes);
        act_on(&mut s, CONFIRM);
        assert!(!s.menu.look.ask_reset);
        assert_eq!(s.opts[gamma_opt].wanted, Some(last_choice - 1));

        act_on(&mut s, RESET_ALL);
        act_on(&mut s, RIGHT);
        assert!(!s.menu.look.reset_focus_yes);
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::ResetYes), Some(DockHit::ResetYes)));
        assert!(!s.menu.look.ask_reset);
        assert_eq!(s.opts[gamma_opt].wanted, None);

        menu::try_change(&mut s, gamma_opt, Some(1)).expect("re-set gamma");
        act_on(&mut s, RESET_ALL);
        assert!(s.menu.look.reset_focus_yes);
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::ResetNo), Some(DockHit::ResetNo)));
        assert!(!s.menu.look.ask_reset);
        assert_eq!(s.opts[gamma_opt].wanted, Some(1));

        let scale_i = super::super::extra::start("panel_scale").expect("panel_scale");
        if !super::super::extra::fixed(scale_i) {
            let items3 = rows(&tabs[3]);
            let scale_item = items3.iter().position(|it| matches!(*it, Item::Start(i) if i == scale_i)).expect("panel_scale row");
            s.menu.look.tab = 3;
            s.menu.look.row = vec![0, 0, 0, scale_item, 0];
            assert!(super::super::extra::set(&mut s, scale_i, 0).is_none());
            assert_eq!(super::super::extra::current(&s, scale_i), 0);
            act_on(&mut s, RESET);
            assert_eq!(super::super::extra::current(&s, scale_i), super::super::extra::default_index(scale_i));
            assert_eq!(super::super::extra::STARTS[scale_i].values[super::super::extra::current(&s, scale_i)].0, "100");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    struct FakeCapture {
        status: Option<std::sync::Arc<super::super::CaptureStatus>>,
        status_calls: usize,
        start_calls: Vec<u64>,
        stop_calls: Vec<(u64, u64)>,
        card_calls: Vec<(u64, bool)>,
        start_reply: super::super::CaptureRequest,
        stop_reply: super::super::CaptureRequest,
        card_reply: super::super::CaptureRequest,
        next_on_accept: Option<std::sync::Arc<super::super::CaptureStatus>>,
    }

    impl Default for FakeCapture {
        fn default() -> Self {
            Self {
                status: None,
                status_calls: 0,
                start_calls: Vec::new(),
                stop_calls: Vec::new(),
                card_calls: Vec::new(),
                start_reply: super::super::CaptureRequest::Accepted,
                stop_reply: super::super::CaptureRequest::Accepted,
                card_reply: super::super::CaptureRequest::Accepted,
                next_on_accept: None,
            }
        }
    }

    thread_local! {
        static FAKE_CAPTURE: std::cell::RefCell<FakeCapture> = std::cell::RefCell::new(FakeCapture::default());
    }

    fn fake_capture_status() -> Option<std::sync::Arc<super::super::CaptureStatus>> {
        FAKE_CAPTURE.with(|cell| {
            let mut fc = cell.borrow_mut();
            fc.status_calls += 1;
            fc.status.clone()
        })
    }

    fn fake_capture_start(rev: u64) -> super::super::CaptureRequest {
        FAKE_CAPTURE.with(|cell| {
            let mut fc = cell.borrow_mut();
            fc.start_calls.push(rev);
            let reply = fc.start_reply;
            if reply == super::super::CaptureRequest::Accepted
                && let Some(next) = fc.next_on_accept.take()
            {
                fc.status = Some(next);
            }
            reply
        })
    }

    fn fake_capture_stop(rev: u64, id: u64) -> super::super::CaptureRequest {
        FAKE_CAPTURE.with(|cell| {
            let mut fc = cell.borrow_mut();
            fc.stop_calls.push((rev, id));
            let reply = fc.stop_reply;
            if reply == super::super::CaptureRequest::Accepted
                && let Some(next) = fc.next_on_accept.take()
            {
                fc.status = Some(next);
            }
            reply
        })
    }

    fn fake_capture_set_card_times(rev: u64, on: bool) -> super::super::CaptureRequest {
        FAKE_CAPTURE.with(|cell| {
            let mut fc = cell.borrow_mut();
            fc.card_calls.push((rev, on));
            let reply = fc.card_reply;
            if reply == super::super::CaptureRequest::Accepted
                && let Some(next) = fc.next_on_accept.take()
            {
                fc.status = Some(next);
            }
            reply
        })
    }

    fn fake_capture_hooks() -> super::super::CaptureHooks {
        super::super::CaptureHooks {
            start: fake_capture_start,
            stop: fake_capture_stop,
            status: fake_capture_status,
            set_card_times: fake_capture_set_card_times,
        }
    }

    fn make_capture_status(
        revision: u64,
        phase: super::super::CapturePhase,
        session_id: u64,
        started: Option<std::time::Instant>,
        card_times: bool,
        card_locked: bool,
        pending: bool,
        issue: Option<super::super::CaptureIssue>,
    ) -> std::sync::Arc<super::super::CaptureStatus> {
        std::sync::Arc::new(super::super::CaptureStatus {
            revision,
            phase,
            session_id,
            started,
            path: None,
            card_times,
            card_locked,
            pending,
            issue,
            dropped: 0,
        })
    }

    #[test]
    fn veprof_actions_confirm_only_and_never_reset() {
        let _guard = HITS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        HITS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 0);
        FAKE_CAPTURE.with(|c| *c.borrow_mut() = FakeCapture::default());

        let (mut s, dir) = scratch_state("veprof-confirm-only");
        s.menu.open = true;
        s.menu.look.test_capture_hooks = Some(fake_capture_hooks());

        let perf_sections = LAYOUT[0].1;
        let pacing_pos = perf_sections.iter().position(|(k, _)| *k == "look.section.pacing").expect("pacing");
        let profiler_pos = perf_sections.iter().position(|(k, _)| *k == "look.section.profiler").expect("profiler");
        let upscaler_pos = perf_sections.iter().position(|(k, _)| *k == "look.section.upscaler").expect("upscaler");
        assert!(pacing_pos < profiler_pos && profiler_pos < upscaler_pos);
        assert_eq!(perf_sections[pacing_pos].1, &["*console", "frame_rate", "loading_fps_cap", "sync_interval"]);
        assert_eq!(perf_sections[profiler_pos].1, &["*veprof", "*card_times", "+pipeline_inputs"]);

        let tabs = tabs(&s);
        let tab0 = &tabs[0];
        let items0 = rows(tab0);
        let veprof_item = items0.iter().position(|it| matches!(it, Item::Veprof)).expect("veprof");
        let card_item = items0.iter().position(|it| matches!(it, Item::CardTimes)).expect("card_times");
        let veprof_line = item_to_line(tab0, veprof_item) as u16;
        let card_line = item_to_line(tab0, card_item) as u16;
        assert_eq!(values_of(&s, &Item::Veprof), None);
        assert_eq!(values_of(&s, &Item::CardTimes), None);

        FAKE_CAPTURE.with(|c| {
            c.borrow_mut().status = Some(make_capture_status(1, super::super::CapturePhase::Idle, 0, None, false, false, false, None));
        });
        assert!(poll_capture(&mut s));

        s.menu.look.tab = 0;
        s.menu.look.row = vec![veprof_item, 0, 0, 0, 0];
        for dir_act in [LEFT, RIGHT, RESET, LEFT | RIGHT] {
            act_on(&mut s, dir_act);
        }
        set_to(&mut s, Item::Veprof, 0);
        set_to(&mut s, Item::CardTimes, 1);
        assert!(s.menu.look.choosing.is_none());
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::Row(veprof_line)), Some(DockHit::Row(veprof_line))));
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::Prev(veprof_line)), Some(DockHit::Prev(veprof_line))));
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::Next(veprof_line)), Some(DockHit::Next(veprof_line))));
        confirm_tab_reset(&mut s);
        FAKE_CAPTURE.with(|c| {
            let fc = c.borrow();
            assert!(fc.start_calls.is_empty());
            assert!(fc.stop_calls.is_empty());
            assert!(fc.card_calls.is_empty());
        });

        s.menu.look.ask_reset = true;
        s.menu.look.reset_focus_yes = false;
        let _ = on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::Toggle(veprof_line)), Some(DockHit::Toggle(veprof_line)));
        assert!(s.menu.look.ask_reset);
        FAKE_CAPTURE.with(|c| assert!(c.borrow().start_calls.is_empty()));
        act_on(&mut s, CONFIRM);
        assert!(!s.menu.look.ask_reset);
        FAKE_CAPTURE.with(|c| assert!(c.borrow().start_calls.is_empty()));

        FAKE_CAPTURE.with(|c| {
            let mut fc = c.borrow_mut();
            fc.start_reply = super::super::CaptureRequest::Accepted;
            fc.next_on_accept = Some(make_capture_status(2, super::super::CapturePhase::Starting, 7, None, false, false, true, None));
        });
        let mut next_surface_gen = 200u64;
        let mut sync_displayed = |state: &State| {
            next_surface_gen += 1;
            publish_displayed_capture(state, next_surface_gen);
        };
        sync_displayed(&s);
        s.menu.look.pad = true;
        act_on(&mut s, CONFIRM);
        FAKE_CAPTURE.with(|c| assert_eq!(c.borrow().start_calls, vec![1]));
        assert_eq!(s.menu.look.capture.as_ref().map(|st| st.phase), Some(super::super::CapturePhase::Starting));

        sync_displayed(&s);
        act_on(&mut s, CONFIRM);
        sync_displayed(&s);
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::Toggle(veprof_line)), Some(DockHit::Toggle(veprof_line))));
        FAKE_CAPTURE.with(|c| assert_eq!(c.borrow().start_calls, vec![1]));

        FAKE_CAPTURE.with(|c| {
            let mut fc = c.borrow_mut();
            fc.status = Some(make_capture_status(3, super::super::CapturePhase::Recording, 7, Some(std::time::Instant::now()), false, false, false, None));
            fc.stop_reply = super::super::CaptureRequest::Accepted;
            fc.next_on_accept = Some(make_capture_status(4, super::super::CapturePhase::Stopping, 7, None, false, false, true, None));
        });
        assert!(poll_capture(&mut s));
        sync_displayed(&s);
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::Toggle(veprof_line)), Some(DockHit::Toggle(veprof_line))));
        FAKE_CAPTURE.with(|c| assert_eq!(c.borrow().stop_calls, vec![(3, 7)]));

        for reply in [super::super::CaptureRequest::Busy, super::super::CaptureRequest::Stale] {
            let rev = if reply == super::super::CaptureRequest::Busy { 5 } else { 6 };
            FAKE_CAPTURE.with(|c| {
                let mut fc = c.borrow_mut();
                fc.status = Some(make_capture_status(rev, super::super::CapturePhase::Idle, 0, None, false, false, false, None));
                fc.start_reply = reply;
            });
            assert!(poll_capture(&mut s));
            sync_displayed(&s);
            let before = FAKE_CAPTURE.with(|c| c.borrow().start_calls.len());
            act_on(&mut s, CONFIRM);
            FAKE_CAPTURE.with(|c| assert_eq!(c.borrow().start_calls.len(), before + 1));
            assert_eq!(s.menu.note.as_deref(), Some(t("look.veprof.busy")));
        }

        for phase in [super::super::CapturePhase::Closed, super::super::CapturePhase::Unavailable] {
            let rev = if phase == super::super::CapturePhase::Closed { 7 } else { 8 };
            FAKE_CAPTURE.with(|c| {
                c.borrow_mut().status = Some(make_capture_status(rev, phase, 0, None, false, false, false, None));
            });
            assert!(poll_capture(&mut s));
            sync_displayed(&s);
            let before = FAKE_CAPTURE.with(|c| c.borrow().start_calls.len());
            act_on(&mut s, CONFIRM);
            FAKE_CAPTURE.with(|c| assert_eq!(c.borrow().start_calls.len(), before));
        }

        FAKE_CAPTURE.with(|c| {
            let mut fc = c.borrow_mut();
            fc.status = Some(make_capture_status(
                9,
                super::super::CapturePhase::Idle,
                0,
                None,
                false,
                false,
                false,
                Some(super::super::CaptureIssue { stage: "write", message: "disk full".into(), fatal: true }),
            ));
            fc.start_reply = super::super::CaptureRequest::Accepted;
        });
        assert!(poll_capture(&mut s));
        sync_displayed(&s);
        let before = FAKE_CAPTURE.with(|c| c.borrow().start_calls.len());
        act_on(&mut s, CONFIRM);
        FAKE_CAPTURE.with(|c| assert_eq!(c.borrow().start_calls.len(), before + 1));

        s.menu.look.row[0] = card_item;
        for dir_act in [LEFT, RIGHT, RESET] {
            act_on(&mut s, dir_act);
        }
        FAKE_CAPTURE.with(|c| assert!(c.borrow().card_calls.is_empty()));

        FAKE_CAPTURE.with(|c| {
            let mut fc = c.borrow_mut();
            fc.card_reply = super::super::CaptureRequest::Accepted;
            fc.next_on_accept = Some(make_capture_status(10, super::super::CapturePhase::Idle, 0, None, true, false, false, None));
        });
        sync_displayed(&s);
        act_on(&mut s, CONFIRM);
        FAKE_CAPTURE.with(|c| assert_eq!(c.borrow().card_calls, vec![(9, true)]));
        assert_eq!(s.menu.look.capture.as_ref().map(|st| st.card_times), Some(true));

        FAKE_CAPTURE.with(|c| {
            let mut fc = c.borrow_mut();
            fc.next_on_accept = Some(make_capture_status(11, super::super::CapturePhase::Idle, 0, None, false, true, false, None));
        });
        sync_displayed(&s);
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::Toggle(card_line)), Some(DockHit::Toggle(card_line))));
        FAKE_CAPTURE.with(|c| assert_eq!(c.borrow().card_calls, vec![(9, true), (10, false)]));
        assert_eq!(s.menu.look.capture.as_ref().map(|st| st.card_locked), Some(true));

        sync_displayed(&s);
        act_on(&mut s, CONFIRM);
        sync_displayed(&s);
        assert!(on_pointer_hit(&mut s, ptr_click(10.0, 10.0), Some(DockHit::Toggle(card_line)), Some(DockHit::Toggle(card_line))));
        FAKE_CAPTURE.with(|c| assert_eq!(c.borrow().card_calls.len(), 2));

        FAKE_CAPTURE.with(|c| *c.borrow_mut() = FakeCapture::default());
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 0);
        HITS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn veprof_revision_refreshes_without_input_or_paint_starvation() {
        let _guard = HITS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        HITS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 0);
        FAKE_CAPTURE.with(|c| *c.borrow_mut() = FakeCapture::default());

        let (mut s, dir) = scratch_state("veprof-poll-refresh");
        s.menu.look.test_capture_hooks = Some(fake_capture_hooks());
        FAKE_CAPTURE.with(|c| {
            c.borrow_mut().status = Some(make_capture_status(1, super::super::CapturePhase::Idle, 0, None, false, false, false, None));
        });

        let gen0 = s.menu.look.view_gen();
        assert!(!poll_capture(&mut s));
        assert_eq!(FAKE_CAPTURE.with(|c| c.borrow().status_calls), 0);
        assert_eq!(s.menu.look.view_gen(), gen0);

        s.menu.open = true;
        menu::try_set_value(&mut s, "style", Some("classic")).expect("classic style");
        assert!(!poll_capture(&mut s));
        assert_eq!(FAKE_CAPTURE.with(|c| c.borrow().status_calls), 0);
        assert_eq!(s.menu.look.view_gen(), gen0);

        menu::try_set_value(&mut s, "style", None).expect("new style");
        s.menu.look.tab = 1;
        assert!(!poll_capture(&mut s));
        assert_eq!(FAKE_CAPTURE.with(|c| c.borrow().status_calls), 0);
        assert_eq!(s.menu.look.view_gen(), gen0);

        s.menu.look.tab = 0;
        assert!(poll_capture(&mut s));
        let gen1 = s.menu.look.view_gen();
        assert!(gen1 > gen0);
        assert_eq!(s.menu.look.capture.as_ref().map(|st| st.revision), Some(1));

        for _ in 0..5 {
            assert!(!poll_capture(&mut s));
        }
        assert_eq!(s.menu.look.view_gen(), gen1);

        let out = overlay_output();
        let perf_size = vesuvite_gpu::overlay::perf::size();
        let key = PaintKey { view_gen: gen1, output: out, perf_size };
        let epoch_before = {
            let mut slot = DOCK.0.lock().unwrap_or_else(|e| e.into_inner());
            slot.open = true;
            slot.pending = None;
            slot.in_flight_key = Some(key);
            slot.last_painted_key = None;
            slot.epoch
        };
        assert!(!poll_capture(&mut s));
        assert_eq!(DOCK.0.lock().unwrap_or_else(|e| e.into_inner()).epoch, epoch_before);

        FAKE_CAPTURE.with(|c| c.borrow_mut().status = None);
        assert!(!poll_capture(&mut s));
        assert_eq!(s.menu.look.capture.as_ref().map(|st| st.revision), Some(1));
        assert_eq!(s.menu.look.view_gen(), gen1);

        let started_1s = std::time::Instant::now() - std::time::Duration::from_secs(1);
        FAKE_CAPTURE.with(|c| {
            c.borrow_mut().status = Some(make_capture_status(2, super::super::CapturePhase::Recording, 9, Some(started_1s), false, false, false, None));
        });
        assert!(poll_capture(&mut s));
        let gen2 = s.menu.look.view_gen();
        assert!(gen2 > gen1);
        assert!(s.menu.look.capture_second >= 1);
        assert!(!poll_capture(&mut s));
        assert_eq!(s.menu.look.view_gen(), gen2);

        let started_5s = std::time::Instant::now() - std::time::Duration::from_secs(5);
        FAKE_CAPTURE.with(|c| {
            c.borrow_mut().status = Some(make_capture_status(2, super::super::CapturePhase::Recording, 9, Some(started_5s), false, false, false, None));
        });
        assert!(poll_capture(&mut s));
        let gen3 = s.menu.look.view_gen();
        assert!(gen3 > gen2);
        assert!(s.menu.look.capture_second >= 5);

        let tabs = tabs(&s);
        let tab0 = &tabs[0];
        let items0 = rows(tab0);
        let veprof_item = items0.iter().position(|it| matches!(it, Item::Veprof)).expect("veprof");
        let veprof_line = item_to_line(tab0, veprof_item) as u16;
        let mut stale_hits = HitMap::new();
        stale_hits.push(Rect::new(10.0, 10.0, 80.0, 24.0), DockHit::Toggle(veprof_line));
        HITS.lock().unwrap_or_else(|e| e.into_inner()).push(PublishedHits {
            surface_gen: 40,
            view_gen: gen3,
            tab: 0,
            capture: capture_identity(&s),
            hits: stale_hits.clone(),
        });
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 40);

        FAKE_CAPTURE.with(|c| {
            c.borrow_mut().status = Some(make_capture_status(3, super::super::CapturePhase::Idle, 0, None, false, false, false, None));
        });
        assert!(poll_capture(&mut s));
        let gen4 = s.menu.look.view_gen();
        assert!(gen4 > gen3);
        assert!(!on_pointer(&mut s, ptr_click(20.0, 20.0)));
        FAKE_CAPTURE.with(|c| {
            assert!(c.borrow().start_calls.is_empty());
            assert!(c.borrow().stop_calls.is_empty());
        });

        HITS.lock().unwrap_or_else(|e| e.into_inner()).push(PublishedHits {
            surface_gen: 41,
            view_gen: gen4,
            tab: 0,
            capture: capture_identity(&s),
            hits: stale_hits,
        });
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 41);
        FAKE_CAPTURE.with(|c| {
            c.borrow_mut().status = Some(make_capture_status(4, super::super::CapturePhase::Recording, 12, Some(std::time::Instant::now()), false, false, false, None));
        });
        assert!(on_pointer(&mut s, ptr_click(20.0, 20.0)));
        assert_eq!(s.menu.look.capture.as_ref().map(|st| st.revision), Some(4));
        assert_eq!(s.menu.note.as_deref(), Some(t("look.veprof.busy")));
        FAKE_CAPTURE.with(|c| {
            assert!(c.borrow().start_calls.is_empty());
            assert!(c.borrow().stop_calls.is_empty());
        });

        act_on(&mut s, NEXT_PAGE);
        assert_eq!(s.menu.look.tab, 1);
        FAKE_CAPTURE.with(|c| {
            c.borrow_mut().status = Some(make_capture_status(5, super::super::CapturePhase::Idle, 0, None, false, false, false, None));
        });
        act_on(&mut s, PREV_PAGE);
        assert_eq!(s.menu.look.tab, 0);
        assert_eq!(s.menu.look.capture.as_ref().map(|st| st.revision), Some(5));

        hide();
        FAKE_CAPTURE.with(|c| *c.borrow_mut() = FakeCapture::default());
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 0);
        HITS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn veprof_confirm_blocks_stop_until_recording_view_is_displayed() {
        let _guard = HITS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        HITS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 0);
        FAKE_CAPTURE.with(|c| *c.borrow_mut() = FakeCapture::default());

        let (mut s, dir) = scratch_state("veprof-displayed-confirm");
        s.menu.open = true;
        s.menu.look.test_capture_hooks = Some(fake_capture_hooks());

        let tabs = tabs(&s);
        let items0 = rows(&tabs[0]);
        let veprof_item = items0.iter().position(|it| matches!(it, Item::Veprof)).expect("veprof");
        let card_item = items0.iter().position(|it| matches!(it, Item::CardTimes)).expect("card_times");
        s.menu.look.tab = 0;
        s.menu.look.row = vec![veprof_item, 0, 0, 0, 0];

        FAKE_CAPTURE.with(|c| {
            let mut fc = c.borrow_mut();
            fc.status = Some(make_capture_status(1, super::super::CapturePhase::Idle, 0, None, false, false, false, None));
            fc.start_reply = super::super::CaptureRequest::Accepted;
            fc.next_on_accept = Some(make_capture_status(2, super::super::CapturePhase::Starting, 7, None, false, false, true, None));
        });
        assert!(poll_capture(&mut s));
        publish_displayed_capture(&s, 50);

        s.menu.look.pad = false;
        act_on(&mut s, CONFIRM);
        FAKE_CAPTURE.with(|c| assert_eq!(c.borrow().start_calls, vec![1]));

        FAKE_CAPTURE.with(|c| {
            let mut fc = c.borrow_mut();
            fc.status = Some(make_capture_status(3, super::super::CapturePhase::Recording, 7, Some(std::time::Instant::now()), false, false, false, None));
            fc.stop_reply = super::super::CaptureRequest::Accepted;
        });
        assert!(poll_capture(&mut s));
        assert_eq!(s.menu.look.capture.as_ref().map(|st| st.phase), Some(super::super::CapturePhase::Recording));

        for pad in [false, true] {
            s.menu.look.pad = pad;
            act_on(&mut s, CONFIRM);
            assert_eq!(s.menu.note.as_deref(), Some(t("look.veprof.busy")));
            FAKE_CAPTURE.with(|c| assert!(c.borrow().stop_calls.is_empty(), "pad={pad} must not stop before Recording displays"));
        }

        s.menu.look.row[0] = card_item;
        act_on(&mut s, CONFIRM);
        assert_eq!(s.menu.note.as_deref(), Some(t("look.veprof.busy")));
        FAKE_CAPTURE.with(|c| assert!(c.borrow().card_calls.is_empty()));

        s.menu.look.row[0] = veprof_item;
        publish_displayed_capture(&s, 51);
        s.menu.look.pad = true;
        act_on(&mut s, CONFIRM);
        FAKE_CAPTURE.with(|c| assert_eq!(c.borrow().stop_calls, vec![(3, 7)]));

        FAKE_CAPTURE.with(|c| *c.borrow_mut() = FakeCapture::default());
        vesuvite_gpu::overlay::mark_displayed(Layer::Menu, 0);
        HITS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn foot_note_priority_preserves_save_errors_and_busy_notes_over_nonfatal_capture_warning() {
        let (mut s, dir) = scratch_state("foot-note-priority");
        s.menu.open = true;
        s.menu.look.tab = 0;

        let nonfatal_issue = super::super::CaptureIssue { stage: "metadata", message: "missing gpu name".into(), fatal: false };
        let nonfatal_text = vesuvite_core::i18n::format("look.veprof.warning", &[&"metadata: missing gpu name"]);
        s.menu.look.capture = Some(make_capture_status(
            1,
            super::super::CapturePhase::Idle,
            0,
            None,
            false,
            false,
            false,
            Some(nonfatal_issue),
        ));

        let v_warn = view(&s);
        assert_eq!(v_warn.foot_note.as_deref(), Some(nonfatal_text.as_str()));
        assert_eq!(v_warn.note_kind, NoteKind::Warn);

        let save_err = vesuvite_core::i18n::format("look.menu.save_failed", &[&"permission denied"]);
        s.menu.note = Some(save_err.clone());
        let v_save_err = view(&s);
        assert_eq!(v_save_err.foot_note.as_deref(), Some(save_err.as_str()));
        assert_eq!(v_save_err.note_kind, NoteKind::Error);

        let busy = t("look.veprof.busy").to_owned();
        s.menu.note = Some(busy.clone());
        let v_busy = view(&s);
        assert_eq!(v_busy.foot_note.as_deref(), Some(busy.as_str()));
        assert_eq!(v_busy.note_kind, NoteKind::Warn);

        s.menu.note = None;
        s.menu.look.tab = 1;
        let v_other_tab = view(&s);
        assert_eq!(v_other_tab.foot_note, None);
        assert_eq!(v_other_tab.note_kind, NoteKind::Info);

        let ok_note = t("look.reset.done").to_owned();
        s.menu.note = Some(ok_note.clone());
        let v_other_tab_ok = view(&s);
        assert_eq!(v_other_tab_ok.foot_note.as_deref(), Some(ok_note.as_str()));
        assert_eq!(v_other_tab_ok.note_kind, NoteKind::Ok);

        let fatal_issue = super::super::CaptureIssue { stage: "write", message: "disk full".into(), fatal: true };
        let fatal_text = vesuvite_core::i18n::format("look.veprof.error", &[&"write: disk full"]);
        s.menu.look.capture = Some(make_capture_status(
            2,
            super::super::CapturePhase::Idle,
            0,
            None,
            false,
            false,
            false,
            Some(fatal_issue),
        ));
        s.menu.note = Some(save_err);
        s.menu.look.tab = 0;
        let v_fatal_tab0 = view(&s);
        assert_eq!(v_fatal_tab0.foot_note.as_deref(), Some(fatal_text.as_str()));
        assert_eq!(v_fatal_tab0.note_kind, NoteKind::Error);

        s.menu.look.tab = 1;
        let v_fatal_tab1 = view(&s);
        assert_eq!(v_fatal_tab1.foot_note.as_deref(), Some(fatal_text.as_str()));
        assert_eq!(v_fatal_tab1.note_kind, NoteKind::Error);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pipeline_inputs_ui_row_is_live_persists_and_honors_capture_hash_env_override() {
        let (mut s, dir) = scratch_state("pipeline-inputs-ui");
        let pi_i = super::super::extra::start("pipeline_inputs").expect("pipeline_inputs start");
        let tabs = tabs(&s);
        let tab0 = &tabs[0];
        let items0 = rows(tab0);
        let pi_item = items0
            .iter()
            .position(|it| matches!(*it, Item::Start(i) if i == pi_i))
            .expect("pipeline_inputs row on tab 0");
        let pi_line = item_to_line(tab0, pi_item);
        s.menu.look.tab = 0;
        s.menu.look.row = vec![pi_item, 0, 0, 0, 0];

        {
            let _env = super::super::CaptureHashEnvGuard::set(None);
            let v = view(&s);
            assert_eq!(v.help_title, upper(t("look.start.pipeline_inputs.label"), v.chinese));
            assert_eq!(v.help_text, t("look.start.pipeline_inputs.about"));
            assert!(!v.notes.iter().any(|n| n == t("look.console.next")));
            match &v.lines[pi_line] {
                Line::Row { control, dim, pending, badge, .. } => {
                    assert_eq!(*control, Control::Switch(false));
                    assert!(!*dim);
                    assert!(!*pending);
                    assert_eq!(*badge, Some(BadgeKind::Live));
                }
                other => panic!("expected Row, got {other:?}"),
            }

            set_to(&mut s, Item::Start(pi_i), 1);
            let v_on = view(&s);
            match &v_on.lines[pi_line] {
                Line::Row { control, dim, pending, badge, .. } => {
                    assert_eq!(*control, Control::Switch(true));
                    assert!(!*dim);
                    assert!(!*pending);
                    assert_eq!(*badge, Some(BadgeKind::Live));
                }
                other => panic!("expected Row, got {other:?}"),
            }
            let disk = std::fs::read_to_string(dir.join("menu_style.ini")).expect("menu_style.ini");
            assert!(disk.contains("pipeline_inputs = 1"), "{disk:?}");
        }

        {
            let _env = super::super::CaptureHashEnvGuard::set(Some(",,, ; \t "));
            let v = view(&s);
            match &v.lines[pi_line] {
                Line::Row { dim, badge, .. } => {
                    assert!(!*dim);
                    assert_eq!(*badge, Some(BadgeKind::Live));
                }
                other => panic!("expected Row, got {other:?}"),
            }
            assert!(v.notes.is_empty(), "separators-only env must not show fixed_by note: {:?}", v.notes);
        }

        {
            let _env = super::super::CaptureHashEnvGuard::set(Some("deadbeef, cafe0123"));
            let v = view(&s);
            match &v.lines[pi_line] {
                Line::Row { dim, badge, .. } => {
                    assert!(*dim);
                    assert_eq!(*badge, Some(BadgeKind::Env));
                }
                other => panic!("expected Row, got {other:?}"),
            }
            let fixed_note = vesuvite_core::i18n::format("look.start.fixed_by", &[&"VSV_CAPTURE_HASH"]);
            assert!(v.notes.iter().any(|n| n == &fixed_note), "missing fixed_by note: {:?}", v.notes);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pipeline_inputs_capture_hash_env_renders_effective_on_while_export_keeps_saved_off() {
        let (mut s, dir) = scratch_state("pipeline-inputs-env-effective-on");
        let pi_i = super::super::extra::start("pipeline_inputs").expect("pipeline_inputs start");
        let tabs = tabs(&s);
        let tab0 = &tabs[0];
        let items0 = rows(tab0);
        let pi_item = items0
            .iter()
            .position(|it| matches!(*it, Item::Start(i) if i == pi_i))
            .expect("pipeline_inputs row on tab 0");
        let pi_line = item_to_line(tab0, pi_item);
        s.menu.look.tab = 0;
        s.menu.look.row = vec![pi_item, 0, 0, 0, 0];

        assert_eq!(super::super::extra::current(&s, pi_i), 0);

        let _env = super::super::CaptureHashEnvGuard::set(Some("deadbeef, cafe0123"));
        let v = view(&s);
        match &v.lines[pi_line] {
            Line::Row { value, control, dim, pending, badge, .. } => {
                assert_eq!(value, t("menu.choice.on"));
                assert_eq!(*control, Control::Switch(true));
                assert!(*dim);
                assert!(!*pending);
                assert_eq!(*badge, Some(BadgeKind::Env));
            }
            other => panic!("expected Row, got {other:?}"),
        }
        assert_eq!(
            v.options,
            vec![
                (t("menu.choice.off").to_owned(), false),
                (t("menu.choice.on").to_owned(), true),
            ]
        );
        let fixed_note = vesuvite_core::i18n::format("look.start.fixed_by", &[&"VSV_CAPTURE_HASH"]);
        assert!(v.notes.iter().any(|n| n == &fixed_note), "missing fixed_by note: {:?}", v.notes);

        assert_eq!(super::super::extra::current(&s, pi_i), 0);
        let exported = super::super::share::render(&super::super::share::snapshot(&s));
        assert!(exported.contains("pipeline_inputs = 0\n"), "{exported}");
        assert!(!exported.contains("pipeline_inputs = 1\n"), "{exported}");

        {
            let _env = super::super::CaptureHashEnvGuard::set_pairs(vec![("VSV_CAPTURE_INPUTS".into(), "1".into())]);
            let v = view(&s);
            match &v.lines[pi_line] {
                Line::Row { control, dim, badge, .. } => {
                    assert_eq!(*control, Control::Switch(true));
                    assert!(*dim);
                    assert_eq!(*badge, Some(BadgeKind::Env));
                }
                other => panic!("expected Row, got {other:?}"),
            }
            let note = vesuvite_core::i18n::format("look.start.fixed_by", &[&"VSV_CAPTURE_INPUTS"]);
            assert!(v.notes.iter().any(|n| n == &note), "missing fixed_by note: {:?}", v.notes);
        }

        act_on(&mut s, CONFIRM);
        assert_eq!(s.menu.note.as_deref(), Some(t("look.start.fixed")));
        assert_eq!(super::super::extra::current(&s, pi_i), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
