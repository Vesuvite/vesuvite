//! The new look's rows for what the layer reads at its start from
//! elsewhere than the settings file: the start options kept in the menu's
//! own file (read by `vesuvite run` before the title starts, the environment
//! and the command line going first), the mouse and camera lines of
//! `controls.ini` (read by `crate::modules::gameinput`), and NVIDIA's
//! shader heap (read at the start, set by `vesuvite nv-profile` as
//! Administrator).

use std::path::PathBuf;
use std::sync::Mutex;

use super::State;
use super::menu;

/// Where a start option is kept.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Store {
    /// The menu's own file, by its key.
    Menu,
    /// `controls.ini`, by its key.
    Controls,
}

/// A row the layer takes at its next start.
pub(super) struct Start {
    pub(super) key: &'static str,
    pub(super) store: Store,
    /// Its values as kept and the message key of each one's name (or the
    /// name itself when it has no key); the first is the default.
    pub(super) values: &'static [(&'static str, &'static str)],
    /// The variable or option of the command line that goes first.
    pub(super) first: Option<&'static str>,
}

const OFF_ON: &[(&str, &str)] = &[("0", "menu.choice.off"), ("1", "menu.choice.on")];
const ON_OFF: &[(&str, &str)] = &[("1", "menu.choice.on"), ("0", "menu.choice.off")];

/// Every start option, by its key in `LAYOUT` (`+key`).
pub(super) const STARTS: &[Start] = &[
    Start {
        key: "vehicle_auto_center",
        store: Store::Controls,
        values: &[("1", "menu.choice.on"), ("auto", "menu.choice.auto"), ("0", "menu.choice.off")],
        first: Some("VSV_VEHICLE_AUTO_CENTER"),
    },
    Start {
        key: "sensitivity",
        store: Store::Controls,
        values: &[("1", "1"), ("0.25", "0.25"), ("0.5", "0.5"), ("0.75", "0.75"), ("1.25", "1.25"), ("1.5", "1.5"), ("2", "2"), ("3", "3")],
        first: Some("VSV_MOUSE_SENS"),
    },
    Start { key: "invert_y", store: Store::Controls, values: OFF_ON, first: Some("VSV_MOUSE_INVERT_Y") },
    Start { key: "wheel_invert", store: Store::Controls, values: OFF_ON, first: Some("VSV_WHEEL_SCROLL_INVERT") },
    Start {
        key: "controls",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("mnk", "look.controls.mnk"), ("pad", "look.controls.pad")],
        first: Some("VSV_CONTROLS"),
    },
    Start {
        key: "prompts",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("xbox", "Xbox"), ("playstation", "PlayStation"), ("keys", "look.prompts.keys")],
        first: Some("VSV_PROMPTS"),
    },
    Start {
        key: "ds_triggers",
        store: Store::Menu,
        values: &[("auto", "menu.choice.auto"), ("1", "menu.choice.on"), ("0", "menu.choice.off")],
        first: Some("VSV_DS_TRIGGERS"),
    },
    Start { key: "mfg_unlocker", store: Store::Menu, values: OFF_ON, first: Some("VSV_MFG_UNLOCKER") },
    Start {
        key: "fg_backend",
        store: Store::Menu,
        values: &[("ngx", "look.fg_backend.vesuvite"), ("streamline", "Streamline")],
        first: Some("VSV_FG_BACKEND"),
    },
    Start {
        key: "perf_overlay",
        store: Store::Menu,
        values: &[("0", "menu.choice.off"), ("mini", "look.perf.small"), ("1", "look.perf.medium")],
        first: Some("VSV_PERF_OVERLAY"),
    },
    Start { key: "advisor", store: Store::Menu, values: ON_OFF, first: Some("VSV_NO_ADVISOR") },
    Start {
        key: "panel_shown",
        store: Store::Menu,
        values: &[("0", "menu.choice.off"), ("mini", "look.perf.small"), ("1", "look.perf.medium")],
        first: None,
    },
    Start {
        key: "panel_scale",
        store: Store::Menu,
        values: &[("50", "50%"), ("60", "60%"), ("70", "70%"), ("80", "80%"), ("90", "90%"), ("100", "100%"), ("110", "110%"), ("120", "120%"), ("130", "130%"), ("140", "140%"), ("150", "150%")],
        first: Some("VSV_PANEL_SCALE"),
    },
    Start {
        key: "panel_corner",
        store: Store::Menu,
        values: &[
            ("top-left", "look.corner.top_left"),
            ("top-right", "look.corner.top_right"),
            ("bottom-left", "look.corner.bottom_left"),
            ("bottom-right", "look.corner.bottom_right"),
        ],
        first: Some("VSV_PANEL_CORNER"),
    },
    Start {
        key: "panel_opacity",
        store: Store::Menu,
        values: &[("50", "50%"), ("0", "0%"), ("25", "25%"), ("75", "75%"), ("100", "100%")],
        first: Some("VSV_PANEL_OPACITY"),
    },
    Start {
        key: "panel_color",
        store: Store::Menu,
        values: &[("black", "look.color.black"), ("plum", "look.color.plum"), ("graphite", "look.color.graphite"), ("navy", "look.color.navy"), ("petrol", "look.color.petrol"), ("forest", "look.color.forest"), ("wine", "look.color.wine"), ("violet", "look.color.violet"), ("brown", "look.color.brown"), ("midnight", "look.color.midnight")],
        first: Some("VSV_PANEL_COLOR"),
    },
    Start { key: "panel_small_detail", store: Store::Menu, values: ON_OFF, first: Some("VSV_PANEL_SMALL_DETAIL") },
    Start {
        key: "display_mode",
        store: Store::Menu,
        values: &[("windowed", "look.display.windowed"), ("borderless", "look.display.borderless")],
        first: Some("VSV_DISPLAY_MODE"),
    },
    Start { key: "stretch", store: Store::Menu, values: OFF_ON, first: Some("VSV_STRETCH") },
    Start {
        key: "stream_budget",
        store: Store::Menu,
        values: &[("", "menu.value.default"), ("2000", "2000 MB"), ("3000", "3000 MB"), ("4000", "4000 MB"), ("5000", "5000 MB"), ("6000", "6000 MB")],
        first: Some("--stream-budget"),
    },
    Start {
        key: "card_budget",
        store: Store::Menu,
        values: &[("", "menu.value.default"), ("4096", "4096 MB"), ("6144", "6144 MB"), ("8192", "8192 MB"), ("10240", "10240 MB"), ("12288", "12288 MB")],
        first: Some("--card-budget"),
    },
    Start {
        key: "graphics_preset",
        store: Store::Menu,
        values: &[
            ("performance", "menu.choice.performance"),
            ("restore", "look.preset.performance.restore"),
        ],
        first: None,
    },
    Start { key: "pipeline_inputs", store: Store::Menu, values: OFF_ON, first: Some("VSV_CAPTURE_HASH") },
];

pub(super) fn start(key: &str) -> Option<usize> {
    STARTS.iter().position(|s| s.key == key)
}

/// A value's name as shown.
pub(super) fn name(text: &'static str) -> &'static str {
    vesuvite_core::i18n::lookup(text).unwrap_or(text)
}

#[cfg(test)]
thread_local! {
    static TEST_SET_BORDERLESS_RESULT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_CONTROLS_PATH: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

fn set_borderless_hook(borderless: bool) -> bool {
    #[cfg(test)]
    if let Some(res) = TEST_SET_BORDERLESS_RESULT.with(|r| r.get()) {
        return res;
    }
    vesuvite_gpu::set_borderless(borderless)
}

fn controls_path() -> PathBuf {
    #[cfg(test)]
    if let Some(path) = TEST_CONTROLS_PATH.with(|p| p.borrow().clone()) {
        return path;
    }
    crate::modules::gameinput::mouse::controls_path()
}

fn is_controls_true(raw: &str) -> bool {
    let t = raw.trim();
    t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on")
}

fn controls_raw_key_in(text: &str, key: &str) -> Option<String> {
    let mut found = None;
    for line in text.trim_start_matches('\u{FEFF}').lines() {
        let t = line.split([';', '#']).next().unwrap_or("").trim();
        if t.is_empty() || t.starts_with('[') {
            continue;
        }
        if let Some((k, v)) = t.split_once('=') {
            let k = k.trim().trim_start_matches('\u{FEFF}');
            let v = v.trim();
            if k.eq_ignore_ascii_case(key) && !v.is_empty() {
                found = Some(v.to_owned());
            }
        }
    }
    found
}

fn controls_value_in(text: &str, key: &str) -> Option<String> {
    controls_raw_key_in(text, key).or_else(|| {
        (key == "sensitivity")
            .then(|| controls_raw_key_in(text, "mouse_sensitivity"))
            .flatten()
    })
}

fn controls_value(key: &str) -> Option<String> {
    let bytes = std::fs::read(controls_path()).ok()?;
    let text = crate::modules::gameinput::mouse::decode_controls(&bytes);
    controls_value_in(&text, key)
}

fn normalize_controls_value(o: &Start, raw: Option<&str>) -> String {
    let default = o.values[default_of(o)].0;
    let Some(k) = raw.map(str::trim).filter(|k| !k.is_empty()) else {
        return default.to_owned();
    };
    match o.key {
        "invert_y" | "wheel_invert" => if is_controls_true(k) { "1" } else { "0" }.to_owned(),
        "vehicle_auto_center" => crate::modules::gameinput::mouse::AutoCenterMode::parse(k)
            .map_or(default, crate::modules::gameinput::mouse::AutoCenterMode::ini_value)
            .to_owned(),
        "sensitivity" => match k.parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.01) {
            Some(parsed) => o
                .values
                .iter()
                .find(|(v, _)| v.parse::<f32>().is_ok_and(|n| (parsed - n).abs() < 1e-4))
                .map_or_else(|| format!("{parsed:.4}"), |(v, _)| (*v).to_owned()),
            None => default.to_owned(),
        },
        _ => o
            .values
            .iter()
            .find(|(v, _)| v.eq_ignore_ascii_case(k))
            .map_or(default, |(v, _)| *v)
            .to_owned(),
    }
}

pub(super) fn snapshot_controls() -> std::collections::BTreeMap<String, String> {
    let Ok(bytes) = std::fs::read(controls_path()) else {
        return std::collections::BTreeMap::new();
    };
    let text = crate::modules::gameinput::mouse::decode_controls(&bytes);
    let mut map = std::collections::BTreeMap::new();
    for o in STARTS.iter().filter(|o| o.store == Store::Controls) {
        if let Some(val) = controls_value_in(&text, o.key) {
            map.insert(o.key.to_owned(), normalize_controls_value(o, Some(&val)));
        }
    }
    map
}

pub(super) fn persisted_keyboard_driving_is_true() -> bool {
    controls_value("keyboard_driving").is_some_and(|v| is_controls_true(&v))
}

/// `key = to` in `controls.ini`, its other lines kept.
fn set_controls_value(key: &str, to: &str) -> std::io::Result<()> {
    set_controls_value_at(&controls_path(), key, to)
}

/// `key = to` in the `controls.ini` at `path`, decoded as the game reads it
/// (UTF-16 or a code page too). A file that is there but cannot be read is
/// left as it is: written from nothing, it would lose every other line.
fn set_controls_value_at(path: &std::path::Path, key: &str, to: &str) -> std::io::Result<()> {
    let text = match std::fs::read(path) {
        Ok(bytes) => crate::modules::gameinput::mouse::decode_controls(&bytes),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => {
            tracing::warn!(path = %path.display(), %e, "controls.ini not read, so not written");
            return Err(e);
        }
    };
    let mut found = false;
    let mut out: Vec<String> = text
        .trim_start_matches('\u{FEFF}')
        .lines()
        .map(|l| {
            let k = l.split([';', '#']).next().unwrap_or("").split_once('=').map(|(k, _)| k.trim().to_owned());
            if k.is_some_and(|k| k.eq_ignore_ascii_case(key)) {
                found = true;
                format!("{key} = {to}")
            } else {
                l.to_owned()
            }
        })
        .collect();
    if !found {
        out.push(format!("{key} = {to}"));
    }
    std::fs::write(path, out.join("\r\n") + "\r\n")
}

fn value_index(o: &Start, raw: Option<&str>) -> usize {
    if o.store == Store::Controls {
        let norm = normalize_controls_value(o, raw);
        return o.values.iter().position(|(v, _)| *v == norm).unwrap_or_else(|| default_of(o));
    }
    let Some(k) = raw.map(str::trim).filter(|k| !k.is_empty()) else {
        return default_of(o);
    };
    o.values.iter().position(|(v, _)| *v == k).unwrap_or_else(|| default_of(o))
}

/// The index of a start option's value as kept (its default when not kept).
pub(super) fn current(s: &State, i: usize) -> usize {
    if STARTS[i].key == "graphics_preset" {
        return usize::from(performance_preset_applied(s));
    }
    let o = &STARTS[i];
    if o.key == "panel_shown" {
        // (What shows now: F9 changes it too.)
        return vesuvite_gpu::overlay::perf::size() as usize;
    }
    let kept = match o.store {
        Store::Menu => menu::value(s, o.key),
        Store::Controls => controls_value(o.key),
    };
    value_index(o, kept.as_deref())
}

pub(super) fn effective(s: &State, i: usize) -> usize {
    if STARTS[i].key == "pipeline_inputs" && super::capture_hash_env_active() {
        return STARTS[i].values.iter().position(|(v, _)| *v == "1").unwrap_or(1);
    }
    current(s, i)
}

fn default_of(o: &Start) -> usize {
    if o.key == "panel_scale" { o.values.iter().position(|(v, _)| *v == "100").unwrap_or(0) } else { 0 }
}

pub(super) fn default_index(i: usize) -> usize {
    default_of(&STARTS[i])
}

pub(super) fn is_live(i: usize) -> bool {
    let key = STARTS[i].key;
    key == "display_mode" || key.starts_with("panel_") || key == "graphics_preset" || key == "pipeline_inputs"
}

pub(super) fn pending_restart(s: &State, i: usize) -> bool {
    if fixed(i) {
        return false;
    }
    let o = &STARTS[i];
    if o.key == "display_mode" {
        return s.menu.display_mode_pending;
    }
    if o.key.starts_with("panel_") || o.key == "graphics_preset" || o.key == "pipeline_inputs" {
        return false;
    }
    match o.store {
        Store::Menu => {
            let init_idx = value_index(o, menu::initial_value(s, o.key).as_deref());
            let cur_idx = value_index(o, menu::value(s, o.key).as_deref());
            cur_idx != init_idx
        }
        Store::Controls => {
            let Some(init_map) = s.menu.initial_controls.as_ref() else {
                return false;
            };
            let init_val = normalize_controls_value(o, init_map.get(o.key).map(String::as_str));
            let cur_val = normalize_controls_value(o, controls_value(o.key).as_deref());
            cur_val != init_val
        }
    }
}

fn persisted_is_borderless(s: &State) -> bool {
    menu::value(s, "display_mode").as_deref() == Some("borderless")
}

/// Whether what goes first (the environment, the command line) fixes the option.
pub(super) fn fixed(i: usize) -> bool {
    match STARTS[i].first {
        Some(first) if first.starts_with("--") => std::env::args().any(|a| a == first || a.starts_with(&format!("{first}="))),
        Some("VSV_CAPTURE_HASH") => super::capture_hash_env_active() && !SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).contains(&"VSV_CAPTURE_HASH"),
        Some(var) => std::env::var_os(var).is_some_and(|v| !v.is_empty()) && !SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).contains(&var),
        None => false,
    }
}

/// The name of what fixes the option, for the row's note.
pub(super) fn fixed_by(i: usize) -> &'static str {
    let o = &STARTS[i];
    if o.key == "pipeline_inputs" && let Some(var) = super::capture_inputs_env() {
        return var;
    }
    o.first.unwrap_or("")
}

/// The variables `vesuvite run` set from the menu's file (not fixed by the user).
static SET_BY_MENU: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// Notes that `var` was set from the menu's file at the start.
pub fn set_by_menu(var: &'static str) {
    SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).push(var);
}

/// Sets a start option to index `to`, returning a warning or error note on fallback or save failure.
pub(super) fn set(s: &mut State, i: usize, to: usize) -> Option<(super::menu::NoteKind, String)> {
    let o = &STARTS[i];
    let value = o.values[to].0;
    if o.key == "panel_shown" {
        vesuvite_gpu::overlay::perf::set_size(vesuvite_gpu::overlay::perf::Size::of(to as u32));
        vesuvite_core::say!("settings       menu: panel_shown -> {}", name(o.values[to].1));
        return None;
    }
    match o.store {
        Store::Menu => {
            let persisted = (to != default_of(o) && !value.is_empty()).then_some(value);
            if let Err(e) = menu::try_set_value(s, o.key, persisted) {
                vesuvite_core::say!("settings       menu: menu file not written ({e})");
                return Some((menu::NoteKind::Error, vesuvite_core::i18n::format("look.menu.save_failed", &[&e])));
            }
        }
        Store::Controls => {
            let before = s.menu.initial_controls.is_none().then(snapshot_controls);
            if let Err(e) = set_controls_value(o.key, value) {
                vesuvite_core::say!("settings       menu: controls.ini not written ({e})");
                return Some((menu::NoteKind::Error, vesuvite_core::i18n::format("look.controls.save_failed", &[&e])));
            }
            if let Some(snap) = before {
                s.menu.initial_controls = Some(snap);
            }
        }
    }
    if o.key.starts_with("panel_") {
        vesuvite_gpu::overlay::panels::set(o.key, value);
        vesuvite_core::say!("settings       menu: {} -> {}", o.key, name(o.values[to].1));
        return None;
    }
    if o.key == "display_mode" {
        let want_borderless = value == "borderless";
        let ok = set_borderless_hook(want_borderless);
        vesuvite_core::say!("settings       menu: display_mode -> {}{}", name(o.values[to].1), if ok { "" } else { " at the next start" });
        if ok {
            s.menu.last_applied_display_mode = Some(want_borderless);
            s.menu.display_mode_pending = false;
            return None;
        }
        s.menu.display_mode_pending = match s.menu.last_applied_display_mode {
            Some(known) => want_borderless != known,
            None => true,
        };
        return Some((menu::NoteKind::Warn, vesuvite_core::i18n::text("look.display.next_start").to_owned()));
    }
    if o.key == "pipeline_inputs" {
        vesuvite_core::say!("settings       menu: {} -> {}", o.key, name(o.values[to].1));
        return None;
    }
    vesuvite_core::say!("settings       menu: {} at the next start -> {}", o.key, name(o.values[to].1));
    None
}

/// Records a live Alt+Enter switch and persists `display_mode` unless fixed by env/CLI.
pub(super) fn alt_enter_switched(s: &mut State, borderless: bool) {
    s.menu.last_applied_display_mode = Some(borderless);
    let Some(i) = STARTS.iter().position(|o| o.key == "display_mode") else {
        return;
    };
    if fixed(i) {
        s.menu.display_mode_pending = false;
        return;
    }
    let o = &STARTS[i];
    let wanted = if borderless { "borderless" } else { "windowed" };
    let to = o.values.iter().position(|(v, _)| *v == wanted).unwrap_or(0);
    let val = if borderless { Some("borderless") } else { None };
    if menu::value(s, o.key).as_deref() == val {
        s.menu.display_mode_pending = false;
        return;
    }
    match menu::try_set_value(s, o.key, val) {
        Ok(()) => {
            s.menu.display_mode_pending = false;
            vesuvite_core::say!("settings       Alt+Enter: display_mode -> {} (kept for the next start)", name(o.values[to].1));
        }
        Err(e) => {
            vesuvite_core::say!("settings       Alt+Enter: menu file not written ({e})");
            s.menu.note = Some(vesuvite_core::i18n::format("look.menu.save_failed", &[&e]));
            s.menu.display_mode_pending = persisted_is_borderless(s) != borderless;
        }
    }
}

const PERFORMANCE_SETTINGS: &[(&str, &str)] = &[
    ("upscaler_mode", "ultra performance"),
    ("texture_detail", "2 levels down"),
];
const PERFORMANCE_BACKUP_MARKER: &str = "performance_preset_backup";
const PERFORMANCE_BACKUP_PENDING: &str = "pending";
const PERFORMANCE_BACKUP_APPLIED: &str = "1";

fn performance_backup_key(key: &str) -> String {
    format!("{PERFORMANCE_BACKUP_MARKER}_{key}")
}

pub(super) fn performance_backup_available(s: &State) -> bool {
    matches!(
        menu::value(s, PERFORMANCE_BACKUP_MARKER).as_deref(),
        Some(PERFORMANCE_BACKUP_APPLIED | PERFORMANCE_BACKUP_PENDING)
    )
}

fn performance_preset_applied(s: &State) -> bool {
    menu::value(s, PERFORMANCE_BACKUP_MARKER).as_deref() == Some(PERFORMANCE_BACKUP_APPLIED)
}

pub(super) fn clear_performance_preset_backup(s: &mut State) -> std::io::Result<()> {
    let keys: Vec<String> = PERFORMANCE_SETTINGS
        .iter()
        .map(|&(key, _)| performance_backup_key(key))
        .collect();
    let mut edits: Vec<(&str, Option<&str>)> = keys.iter().map(|k| (k.as_str(), None)).collect();
    edits.push((PERFORMANCE_BACKUP_MARKER, None));
    menu::try_set_values(s, &edits)
}

/// Applies the performance preset after writing a pending backup and committing it once all settings save.
pub(super) fn apply_performance_preset(s: &mut State) {
    let targets: Vec<(usize, &str, super::Pick)> = PERFORMANCE_SETTINGS
        .iter()
        .filter_map(|&(key, value)| {
            let index = s.opts.iter().position(|o| o.def.key == key)?;
            let opt = &s.opts[index];
            if opt.env.is_some() {
                return None;
            }
            Some((index, key, super::parse(opt.def, value)?))
        })
        .collect();

    if targets.is_empty() {
        s.menu.note = Some(vesuvite_core::i18n::text("look.preset.performance.fixed").to_owned());
        return;
    }

    let already_applied = performance_preset_applied(s);
    let missing_backups: Vec<(String, String)> = targets
        .iter()
        .filter_map(|&(index, key, _)| {
            let backup_key = performance_backup_key(key);
            if menu::value(s, &backup_key).is_some() {
                return None;
            }
            let opt = &s.opts[index];
            let previous = opt.wanted.map_or_else(
                || "default".to_owned(),
                |i| opt.def.choices[i].text.to_owned(),
            );
            Some((backup_key, previous))
        })
        .collect();
    let any_setting_differs = targets.iter().any(|&(index, _, value)| s.opts[index].wanted != value);
    let need_pending = !missing_backups.is_empty()
        || !performance_backup_available(s)
        || (already_applied && any_setting_differs);

    if need_pending {
        let mut edits: Vec<(&str, Option<&str>)> = missing_backups
            .iter()
            .map(|(k, v)| (k.as_str(), Some(v.as_str())))
            .collect();
        edits.push((PERFORMANCE_BACKUP_MARKER, Some(PERFORMANCE_BACKUP_PENDING)));
        if let Err(e) = menu::try_set_values(s, &edits) {
            vesuvite_core::say!("settings       menu: menu file not written ({e})");
            s.menu.note = Some(vesuvite_core::i18n::format("look.menu.save_failed", &[&e]));
            return;
        }
    }

    for (index, _, value) in targets {
        if let Err(e) = menu::try_change(s, index, value) {
            let key = s.opts[index].def.key;
            vesuvite_core::say!("settings       menu: {key} not written to {} ({e})", s.path.display());
            s.menu.note = Some(vesuvite_core::i18n::format("look.settings.save_failed", &[&e]));
            return;
        }
    }

    if !performance_preset_applied(s)
        && let Err(e) = menu::try_set_value(s, PERFORMANCE_BACKUP_MARKER, Some(PERFORMANCE_BACKUP_APPLIED))
    {
        vesuvite_core::say!("settings       menu: menu file not written ({e})");
        s.menu.note = Some(vesuvite_core::i18n::format("look.menu.save_failed", &[&e]));
        return;
    }
    s.menu.note = Some(vesuvite_core::i18n::text("look.preset.performance.applied").to_owned());
}

/// Restores backed-up preset values for non-env-fixed settings and preserves backup keys for env-fixed items.
pub(super) fn restore_performance_preset(s: &mut State) {
    if !performance_backup_available(s) {
        s.menu.note = Some(vesuvite_core::i18n::text("look.preset.performance.no_backup").to_owned());
        return;
    }

    let mut to_restore: Vec<(usize, String, super::Pick)> = Vec::new();
    let mut keys_to_remove: Vec<String> = Vec::new();
    let mut preserved_env_vars: Vec<&'static str> = Vec::new();
    let mut preserved_any = false;

    for &(key, _) in PERFORMANCE_SETTINGS {
        let backup_key = performance_backup_key(key);
        let Some(value) = menu::value(s, &backup_key) else {
            continue;
        };
        let Some(index) = s.opts.iter().position(|o| o.def.key == key) else {
            keys_to_remove.push(backup_key);
            continue;
        };
        let opt = &s.opts[index];
        if opt.env.is_some() {
            preserved_any = true;
            if let Some(var) = opt.def.env
                && !preserved_env_vars.contains(&var)
            {
                preserved_env_vars.push(var);
            }
            continue;
        }
        if let Some(pick) = super::parse(opt.def, &value) {
            to_restore.push((index, backup_key, pick));
        } else {
            keys_to_remove.push(backup_key);
        }
    }

    if to_restore.is_empty() && preserved_any {
        s.menu.note = Some(if preserved_env_vars.is_empty() {
            vesuvite_core::i18n::text("look.start.fixed").to_owned()
        } else {
            let vars = preserved_env_vars.join(", ");
            vesuvite_core::i18n::format("menu.note.fixed_by_env", &[&vars])
        });
        return;
    }

    let restored_any = !to_restore.is_empty();
    for (index, backup_key, value) in to_restore {
        if let Err(e) = menu::try_change(s, index, value) {
            let key = s.opts[index].def.key;
            vesuvite_core::say!("settings       menu: {key} not written to {} ({e})", s.path.display());
            s.menu.note = Some(vesuvite_core::i18n::format("look.settings.save_failed", &[&e]));
            return;
        }
        keys_to_remove.push(backup_key);
    }

    let mut edits: Vec<(&str, Option<&str>)> = keys_to_remove.iter().map(|k| (k.as_str(), None)).collect();
    if preserved_any {
        edits.push((PERFORMANCE_BACKUP_MARKER, Some(PERFORMANCE_BACKUP_APPLIED)));
    } else {
        edits.push((PERFORMANCE_BACKUP_MARKER, None));
    }
    if let Err(e) = menu::try_set_values(s, &edits) {
        vesuvite_core::say!("settings       menu: menu file not written ({e})");
        s.menu.note = Some(vesuvite_core::i18n::format("look.menu.save_failed", &[&e]));
        return;
    }
    s.menu.note = Some(
        vesuvite_core::i18n::text(if restored_any {
            "look.preset.performance.restored"
        } else {
            "look.preset.performance.no_backup"
        })
        .to_owned(),
    );
}

pub(super) fn toggle_performance_preset(s: &mut State) {
    if performance_preset_applied(s) {
        restore_performance_preset(s);
    } else {
        apply_performance_preset(s);
    }
}

// ---------------------------------------------------------------- restart

/// Starts vesuvite again with the same args minus the menu-set variables, then ends this run; false (title keeps running) if an end already won, the spawn failed, or a close overtook it.
pub(super) fn restart() -> bool {
    use crate::modules::lifecycle::{EndRequest, EndWhy, try_reserve_restart};
    let Some(mut reservation) = try_reserve_restart() else { return false };
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => {
            vesuvite_core::say!("settings       menu: restart not started ({e}), vesuvite's path is unknown");
            return false;
        }
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.args(std::env::args_os().skip(1));
    for var in SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        cmd.env_remove(var);
    }
    if let Err(e) = reservation.arm_command(&mut cmd) {
        vesuvite_core::say!("settings       menu: restart not started ({e}), the title keeps running");
        return false;
    }
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) => {
            vesuvite_core::say!("settings       menu: restart not started ({e}), the title keeps running");
            return false;
        }
    };
    let stdin = child.stdin.take();
    if reservation.commit(EndRequest { code: 0, reason: "settings restart", why: EndWhy::Restart }, stdin) {
        vesuvite_core::say!("settings       menu: restarting");
        return true;
    }
    let _ = child.kill();
    let _ = child.wait();
    false
}

// ------------------------------------------------------------ shader heap

/// NVIDIA's shader heap for vesuvite.exe as read at the start: none if it
/// could not be read (no NVIDIA driver), else the profile's size in MiB
/// (none: the driver's default, 512).
static HEAP: Mutex<Option<Option<u32>>> = Mutex::new(None);

/// The shader heap as `vesuvite run` read it at the start.
pub fn shader_heap_is(read: Option<Option<u32>>) {
    *HEAP.lock().unwrap_or_else(|e| e.into_inner()) = read;
}

pub(super) fn heap() -> Option<Option<u32>> {
    *HEAP.lock().unwrap_or_else(|e| e.into_inner())
}

/// The sizes `vesuvite nv-profile` sets.
pub(super) const HEAPS: [u32; 2] = [1024, 2048];

/// The heap's size asked of `vesuvite nv-profile` in this run, if any.
static ASKED: Mutex<Option<u32>> = Mutex::new(None);

pub(super) fn asked() -> Option<u32> {
    *ASKED.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(windows)]
#[link(name = "shell32")]
unsafe extern "system" {
    fn ShellExecuteW(
        hwnd: *mut std::ffi::c_void,
        verb: *const u16,
        file: *const u16,
        params: *const u16,
        dir: *const u16,
        show: i32,
    ) -> isize;
}

/// Runs `vesuvite nv-profile --mb <mb>` as Administrator (Windows asks first)
/// for vesuvite.exe and the title's executable. True if it was started.
#[cfg(windows)]
pub(super) fn set_heap(mb: u32) -> bool {
    let Ok(exe) = std::env::current_exe() else { return false };
    let mut params = format!("nv-profile --mb {mb}");
    // `vesuvite run <title exe> ...`: the title's executable by its name.
    if let Some(title) = std::env::args().nth(2).as_deref().and_then(|a| std::path::Path::new(a).file_name().map(|n| n.to_string_lossy().into_owned()))
        && title.to_ascii_lowercase().ends_with(".exe")
    {
        params.push_str(&format!(" --exe \"{title}\""));
    }
    let wide = |t: &str| t.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (verb, file, params) = (wide("runas"), wide(&exe.to_string_lossy()), wide(&params));
    // SAFETY: zero-ended strings that live through the call; no window.
    let r = unsafe { ShellExecuteW(std::ptr::null_mut(), verb.as_ptr(), file.as_ptr(), params.as_ptr(), std::ptr::null(), 0) };
    let started = r > 32;
    if started {
        *ASKED.lock().unwrap_or_else(|e| e.into_inner()) = Some(mb);
    }
    vesuvite_core::say!("settings       menu: shader heap {mb} MiB {}", if started { "asked as Administrator" } else { "not asked (refused)" });
    started
}

#[cfg(not(windows))]
pub(super) fn set_heap(_mb: u32) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A start option toggled in a UTF-16 controls.ini (PowerShell 5's `>`)
    /// changes its line and keeps the others, instead of writing a file of
    /// that one line.
    #[test]
    fn a_toggle_in_a_utf16_controls_ini_keeps_its_other_lines() {
        let dir = std::env::temp_dir().join(format!("vesuvite-extra-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let path = dir.join("controls.ini");
        let text = "jump = E\r\nkeyboard_driving = 0\r\nsensitivity = 2\r\n";
        let mut bytes = vec![0xFF, 0xFE];
        bytes.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
        std::fs::write(&path, bytes).expect("the file written");
        set_controls_value_at(&path, "keyboard_driving", "1").expect("written");
        let after = std::fs::read_to_string(&path).unwrap_or_default();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            after,
            "jump = E\r\nkeyboard_driving = 1\r\nsensitivity = 2\r\n"
        );
    }

    /// A missing controls.ini is made with the one line; one that is there
    /// but cannot be read (here a folder by that name) is not written over.
    #[test]
    fn a_controls_ini_that_cannot_be_read_is_not_written_over() {
        let dir = std::env::temp_dir().join(format!("vesuvite-extra-unread-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("folder.ini")).expect("a scratch folder");
        let missing = dir.join("missing.ini");
        set_controls_value_at(&missing, "keyboard_driving", "1").expect("made");
        let made = std::fs::read_to_string(&missing).unwrap_or_default();
        let refused = set_controls_value_at(&dir.join("folder.ini"), "keyboard_driving", "1");
        let still_a_folder = dir.join("folder.ini").is_dir();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(made, "keyboard_driving = 1\r\n");
        assert!(refused.is_err());
        assert!(still_a_folder);
    }

    #[test]
    fn performance_preset_only_uses_known_picture_settings() {
        for &(key, value) in PERFORMANCE_SETTINGS {
            let setting = vesuvite_game::settings::SETTINGS
                .iter()
                .find(|setting| setting.key == key)
                .unwrap();
            assert_eq!(
                setting.page,
                vesuvite_game::settings::Page::Picture,
                "{key} must remain a tested picture setting"
            );
            assert!(super::super::parse(setting, value).is_some(), "{key} must offer {value}");
        }
    }

    /// Alt+Enter keeps the mode it switched to in the menu's file, the way
    /// the menu's row does: borderless written, windowed (the default) taken
    /// out, and a switch to what is already kept writes nothing.
    #[test]
    fn alt_enter_keeps_the_display_mode_for_the_next_start() {
        if fixed(STARTS.iter().position(|o| o.key == "display_mode").expect("display_mode")) {
            return; // VSV_DISPLAY_MODE set where the tests run: the option is fixed
        }
        let dir = std::env::temp_dir().join(format!("vesuvite-extra-alt-enter-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let mut s = State {
            path: dir.join("settings.ini"),
            file: super::super::file::File::parse(""),
            opts: Vec::new(),
            menu: super::super::menu::Menu::default(),
            manager: None,
            live: false,
            applied: false,
        };
        let kept = |s: &State| menu::value(s, "display_mode");
        alt_enter_switched(&mut s, true);
        let after_on = kept(&s);
        let file_on = std::fs::read_to_string(dir.join("menu_style.ini")).unwrap_or_default();
        alt_enter_switched(&mut s, true);
        let after_again = kept(&s);
        alt_enter_switched(&mut s, false);
        let after_off = kept(&s);
        let file_off = std::fs::read_to_string(dir.join("menu_style.ini")).unwrap_or_default();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(after_on.as_deref(), Some("borderless"));
        assert!(file_on.contains("display_mode = borderless"), "{file_on:?}");
        assert_eq!(after_again.as_deref(), Some("borderless"));
        assert_eq!(after_off, None);
        assert!(!file_off.contains("display_mode"), "{file_off:?}");
        assert_eq!(s.menu.last_applied_display_mode, Some(false));
        assert!(!s.menu.display_mode_pending);
    }

    struct BorderlessHookGuard;

    impl BorderlessHookGuard {
        fn set(res: bool) -> Self {
            TEST_SET_BORDERLESS_RESULT.with(|r| r.set(Some(res)));
            Self
        }
    }

    impl Drop for BorderlessHookGuard {
        fn drop(&mut self) {
            TEST_SET_BORDERLESS_RESULT.with(|r| r.set(None));
        }
    }

    struct ControlsPathGuard;

    impl ControlsPathGuard {
        fn set(path: PathBuf) -> Self {
            TEST_CONTROLS_PATH.with(|p| *p.borrow_mut() = Some(path));
            Self
        }
    }

    impl Drop for ControlsPathGuard {
        fn drop(&mut self) {
            TEST_CONTROLS_PATH.with(|p| *p.borrow_mut() = None);
        }
    }

    fn test_state(dir: &std::path::Path, with_preset_opts: bool) -> State {
        let opts = if with_preset_opts {
            PERFORMANCE_SETTINGS
                .iter()
                .map(|&(key, _)| {
                    let def = vesuvite_game::settings::SETTINGS
                        .iter()
                        .find(|setting| setting.key == key)
                        .expect("preset setting");
                    super::super::Opt {
                        def,
                        wanted: None,
                        running: None,
                        queued: None,
                        title: None,
                        env: None,
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        State {
            path: dir.join("settings.ini"),
            file: super::super::file::File::parse(""),
            opts,
            menu: super::super::menu::Menu::default(),
            manager: None,
            live: false,
            applied: false,
        }
    }

    #[test]
    fn default_index_returns_100_for_panel_scale_and_zero_otherwise() {
        let scale_i = start("panel_scale").expect("panel_scale");
        assert_eq!(default_index(scale_i), 5);
        assert_eq!(STARTS[scale_i].values[default_index(scale_i)].0, "100");
        for (i, o) in STARTS.iter().enumerate() {
            if o.key != "panel_scale" {
                assert_eq!(default_index(i), 0, "{} should default to index 0", o.key);
            }
        }
    }

    #[test]
    fn controls_roundtrip_sensitivity_normalization_and_keyboard_driving_probe() {
        let dir = std::env::temp_dir().join(format!("vesuvite-extra-controls-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let controls = dir.join("controls.ini");
        std::fs::write(&controls, "sensitivity = 1.00\r\nkeyboard_driving = 0\r\n").expect("write controls");
        let _guard = ControlsPathGuard::set(controls.clone());

        let sens_i = start("sensitivity").expect("sensitivity");
        assert!(!is_live(sens_i));
        let mut s = test_state(&dir, false);
        assert_eq!(current(&s, sens_i), 0);
        assert!(!pending_restart(&s, sens_i));

        assert!(set(&mut s, sens_i, 0).is_none());
        assert_eq!(current(&s, sens_i), 0);
        assert!(!pending_restart(&s, sens_i));

        let idx_two = STARTS[sens_i].values.iter().position(|(v, _)| *v == "2").expect("2");
        assert!(set(&mut s, sens_i, idx_two).is_none());
        assert_eq!(current(&s, sens_i), idx_two);
        assert!(pending_restart(&s, sens_i));

        assert!(set(&mut s, sens_i, 0).is_none());
        assert!(!pending_restart(&s, sens_i));

        assert!(!persisted_keyboard_driving_is_true());
        for truthy in ["1", "true", "TRUE", "on", "ON"] {
            set_controls_value_at(&controls, "keyboard_driving", truthy).expect("write truthy");
            assert!(persisted_keyboard_driving_is_true(), "{truthy} should be truthy");
        }
        for falsy in ["0", "false", "off"] {
            set_controls_value_at(&controls, "keyboard_driving", falsy).expect("write falsy");
            assert!(!persisted_keyboard_driving_is_true(), "{falsy} should be falsy");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn normalized_pending_restart_treats_absent_and_explicit_default_equally() {
        let dir = std::env::temp_dir().join(format!("vesuvite-extra-norm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let stretch_i = start("stretch").expect("stretch");
        let scale_i = start("panel_scale").expect("panel_scale");
        let preset_i = start("graphics_preset").expect("graphics_preset");
        assert!(!is_live(stretch_i));
        assert!(is_live(scale_i));
        assert!(is_live(preset_i));

        let mut s = test_state(&dir, false);
        s.menu.initial_menu = Some(std::collections::BTreeMap::new());
        menu::try_set_value(&mut s, "stretch", Some("0")).expect("write explicit default");
        assert!(!pending_restart(&s, stretch_i));

        menu::try_set_value(&mut s, "stretch", Some("1")).expect("write non-default");
        assert!(pending_restart(&s, stretch_i));

        menu::try_set_value(&mut s, "stretch", None).expect("clear to default");
        assert!(!pending_restart(&s, stretch_i));

        assert!(set(&mut s, scale_i, 0).is_none());
        assert!(!pending_restart(&s, scale_i));
        assert!(!pending_restart(&s, preset_i));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn display_mode_startup_refusal_marks_pending_and_warns() {
        let dm_i = start("display_mode").expect("display_mode");
        if fixed(dm_i) {
            return;
        }
        assert!(is_live(dm_i));
        let dir = std::env::temp_dir().join(format!("vesuvite-extra-dm-refusal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let mut s = test_state(&dir, false);
        assert_eq!(s.menu.last_applied_display_mode, None);

        let _hook = BorderlessHookGuard::set(false);
        let note = set(&mut s, dm_i, 1);
        assert_eq!(
            note,
            Some((menu::NoteKind::Warn, vesuvite_core::i18n::text("look.display.next_start").to_owned()))
        );
        assert_eq!(s.menu.last_applied_display_mode, None);
        assert!(s.menu.display_mode_pending);
        assert!(pending_restart(&s, dm_i));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn display_mode_live_then_failed_revert_marks_pending() {
        let dm_i = start("display_mode").expect("display_mode");
        if fixed(dm_i) {
            return;
        }
        let dir = std::env::temp_dir().join(format!("vesuvite-extra-dm-revert-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let mut s = test_state(&dir, false);

        {
            let _hook = BorderlessHookGuard::set(true);
            assert!(set(&mut s, dm_i, 1).is_none());
        }
        assert_eq!(s.menu.last_applied_display_mode, Some(true));
        assert!(!pending_restart(&s, dm_i));

        {
            let _hook = BorderlessHookGuard::set(false);
            let note = set(&mut s, dm_i, 0);
            assert_eq!(
                note,
                Some((menu::NoteKind::Warn, vesuvite_core::i18n::text("look.display.next_start").to_owned()))
            );
        }
        assert_eq!(s.menu.last_applied_display_mode, Some(true));
        assert!(s.menu.display_mode_pending);
        assert!(pending_restart(&s, dm_i));
        assert_eq!(menu::value(&s, "display_mode"), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn alt_enter_write_failure_records_live_mode_sets_note_and_pending() {
        let dm_i = start("display_mode").expect("display_mode");
        if fixed(dm_i) {
            return;
        }
        let dir = std::env::temp_dir().join(format!("vesuvite-extra-alt-enter-fail-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        std::fs::create_dir_all(dir.join("menu_style.ini.new")).expect("blocking dir");
        let mut s = test_state(&dir, false);

        alt_enter_switched(&mut s, true);
        assert_eq!(s.menu.last_applied_display_mode, Some(true));
        assert!(s.menu.display_mode_pending);
        assert!(pending_restart(&s, dm_i));
        let prefix = vesuvite_core::i18n::format("look.menu.save_failed", &[&""]);
        assert!(
            s.menu.note.as_deref().is_some_and(|n| n.starts_with(prefix.trim_end())),
            "unexpected note: {:?}",
            s.menu.note
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn performance_preset_clear_apply_and_restore_handle_write_failures() {
        let dir = std::env::temp_dir().join(format!("vesuvite-extra-preset-fail-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let mut s = test_state(&dir, true);
        let applied_text = vesuvite_core::i18n::text("look.preset.performance.applied");
        let restored_text = vesuvite_core::i18n::text("look.preset.performance.restored");

        std::fs::create_dir_all(dir.join("menu_style.ini.new")).expect("block menu write");
        apply_performance_preset(&mut s);
        assert!(!performance_backup_available(&s));
        assert_ne!(s.menu.note.as_deref(), Some(applied_text));
        assert!(s.opts.iter().all(|o| o.wanted.is_none()));
        std::fs::remove_dir(dir.join("menu_style.ini.new")).expect("unblock menu write");

        std::fs::create_dir_all(dir.join("settings.ini.new")).expect("block settings write");
        apply_performance_preset(&mut s);
        assert!(performance_backup_available(&s));
        assert_ne!(s.menu.note.as_deref(), Some(applied_text));
        assert!(s.opts.iter().all(|o| o.wanted.is_none()));
        std::fs::remove_dir(dir.join("settings.ini.new")).expect("unblock settings write");

        apply_performance_preset(&mut s);
        assert_eq!(s.menu.note.as_deref(), Some(applied_text));
        assert!(performance_backup_available(&s));
        assert!(s.opts.iter().all(|o| o.wanted.is_some()));

        std::fs::create_dir_all(dir.join("settings.ini.new")).expect("block settings restore");
        restore_performance_preset(&mut s);
        assert_ne!(s.menu.note.as_deref(), Some(restored_text));
        assert!(performance_backup_available(&s));
        std::fs::remove_dir(dir.join("settings.ini.new")).expect("unblock settings restore");

        std::fs::create_dir_all(dir.join("menu_style.ini.new")).expect("block backup clear");
        restore_performance_preset(&mut s);
        assert_ne!(s.menu.note.as_deref(), Some(restored_text));
        assert!(performance_backup_available(&s));
        assert!(clear_performance_preset_backup(&mut s).is_err());
        assert!(performance_backup_available(&s));
        std::fs::remove_dir(dir.join("menu_style.ini.new")).expect("unblock backup clear");

        clear_performance_preset_backup(&mut s).expect("retry clear succeeds");
        assert!(!performance_backup_available(&s));
        for &(key, _) in PERFORMANCE_SETTINGS {
            assert_eq!(menu::value(&s, &performance_backup_key(key)), None);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn restore_performance_preset_skips_env_fixed_and_preserves_backup_key() {
        let dir = std::env::temp_dir().join(format!("vesuvite-extra-preset-env-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let mut s = test_state(&dir, true);
        let up_idx = s.opts.iter().position(|o| o.def.key == "upscaler_mode").expect("upscaler_mode");
        let tex_idx = s.opts.iter().position(|o| o.def.key == "texture_detail").expect("texture_detail");
        let quality = super::super::parse(s.opts[up_idx].def, "quality").expect("quality");
        let one_down = super::super::parse(s.opts[tex_idx].def, "1 level down").expect("1 level down");
        let two_down = super::super::parse(s.opts[tex_idx].def, "2 levels down").expect("2 levels down");
        menu::try_change(&mut s, up_idx, quality).expect("seed upscaler_mode");
        menu::try_change(&mut s, tex_idx, one_down).expect("seed texture_detail");

        apply_performance_preset(&mut s);
        assert!(performance_preset_applied(&s));
        assert_eq!(s.opts[tex_idx].wanted, two_down);

        s.opts[tex_idx].env = Some(("0".to_owned(), 0.0));
        restore_performance_preset(&mut s);

        assert_eq!(s.opts[up_idx].wanted, quality);
        assert_eq!(menu::value(&s, &performance_backup_key("upscaler_mode")), None);
        assert_eq!(s.opts[tex_idx].wanted, two_down);
        let settings_disk = std::fs::read_to_string(&s.path).expect("settings.ini written");
        assert!(settings_disk.contains("texture_detail = 2 levels down"), "{settings_disk:?}");
        assert_eq!(
            menu::value(&s, &performance_backup_key("texture_detail")).as_deref(),
            Some("1 level down")
        );
        assert!(performance_backup_available(&s));
        assert!(performance_preset_applied(&s));

        let restored_text = vesuvite_core::i18n::text("look.preset.performance.restored");
        restore_performance_preset(&mut s);
        assert_eq!(s.opts[tex_idx].wanted, two_down);
        assert_ne!(s.menu.note.as_deref(), Some(restored_text));
        assert_eq!(
            s.menu.note.as_deref(),
            Some(vesuvite_core::i18n::format("menu.note.fixed_by_env", &[&"VSV_TEXTURE_DETAIL"]).as_str())
        );
        assert_eq!(
            menu::value(&s, &performance_backup_key("texture_detail")).as_deref(),
            Some("1 level down")
        );
        assert!(performance_backup_available(&s));

        s.opts[tex_idx].env = None;
        restore_performance_preset(&mut s);
        assert_eq!(s.opts[tex_idx].wanted, one_down);
        assert_eq!(s.menu.note.as_deref(), Some(restored_text));
        assert_eq!(menu::value(&s, &performance_backup_key("texture_detail")), None);
        assert!(!performance_backup_available(&s));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_apply_retains_backup_and_confirm_retries_apply_not_restore() {
        let dir = std::env::temp_dir().join(format!("vesuvite-extra-preset-retry-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let mut s = test_state(&dir, true);
        let preset_i = start("graphics_preset").expect("graphics_preset");
        let up_idx = s.opts.iter().position(|o| o.def.key == "upscaler_mode").expect("upscaler_mode");
        let tex_idx = s.opts.iter().position(|o| o.def.key == "texture_detail").expect("texture_detail");
        let quality = super::super::parse(s.opts[up_idx].def, "quality").expect("quality");
        let ultra_perf = super::super::parse(s.opts[up_idx].def, "ultra performance").expect("ultra performance");
        let one_down = super::super::parse(s.opts[tex_idx].def, "1 level down").expect("1 level down");
        let two_down = super::super::parse(s.opts[tex_idx].def, "2 levels down").expect("2 levels down");
        let applied_text = vesuvite_core::i18n::text("look.preset.performance.applied");
        let restored_text = vesuvite_core::i18n::text("look.preset.performance.restored");

        menu::try_change(&mut s, up_idx, quality).expect("seed upscaler_mode");
        menu::try_change(&mut s, tex_idx, one_down).expect("seed texture_detail");

        std::fs::create_dir_all(dir.join("settings.ini.new")).expect("block settings write");
        toggle_performance_preset(&mut s);
        assert_ne!(s.menu.note.as_deref(), Some(applied_text));
        assert_eq!(s.opts[up_idx].wanted, quality);
        assert_eq!(s.opts[tex_idx].wanted, one_down);
        assert!(performance_backup_available(&s));
        assert!(!performance_preset_applied(&s));
        assert_eq!(current(&s, preset_i), 0);
        assert_eq!(menu::value(&s, &performance_backup_key("upscaler_mode")).as_deref(), Some("quality"));
        assert_eq!(menu::value(&s, &performance_backup_key("texture_detail")).as_deref(), Some("1 level down"));
        std::fs::remove_dir(dir.join("settings.ini.new")).expect("unblock settings write");

        toggle_performance_preset(&mut s);
        assert_eq!(s.menu.note.as_deref(), Some(applied_text));
        assert_eq!(s.opts[up_idx].wanted, ultra_perf);
        assert_eq!(s.opts[tex_idx].wanted, two_down);
        assert!(performance_preset_applied(&s));
        assert_eq!(current(&s, preset_i), 1);
        assert_eq!(menu::value(&s, &performance_backup_key("upscaler_mode")).as_deref(), Some("quality"));
        assert_eq!(menu::value(&s, &performance_backup_key("texture_detail")).as_deref(), Some("1 level down"));

        toggle_performance_preset(&mut s);
        assert_eq!(s.menu.note.as_deref(), Some(restored_text));
        assert_eq!(s.opts[up_idx].wanted, quality);
        assert_eq!(s.opts[tex_idx].wanted, one_down);
        assert!(!performance_backup_available(&s));
        assert_eq!(current(&s, preset_i), 0);

        menu::try_set_values(
            &mut s,
            &[
                (&performance_backup_key("upscaler_mode"), Some("quality")),
                (&performance_backup_key("texture_detail"), Some("1 level down")),
                (PERFORMANCE_BACKUP_MARKER, Some(PERFORMANCE_BACKUP_PENDING)),
            ],
        )
        .expect("seed pending mid-apply state");
        menu::try_change(&mut s, up_idx, ultra_perf).expect("simulate first setting saved");
        toggle_performance_preset(&mut s);
        assert_eq!(s.menu.note.as_deref(), Some(applied_text));
        assert_eq!(s.opts[up_idx].wanted, ultra_perf);
        assert_eq!(s.opts[tex_idx].wanted, two_down);
        assert_eq!(menu::value(&s, &performance_backup_key("upscaler_mode")).as_deref(), Some("quality"));
        assert_eq!(menu::value(&s, &performance_backup_key("texture_detail")).as_deref(), Some("1 level down"));
        toggle_performance_preset(&mut s);
        assert_eq!(s.opts[up_idx].wanted, quality);
        assert_eq!(s.opts[tex_idx].wanted, one_down);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn controls_snapshot_normalizes_invert_y_true_and_detects_pending_restart() {
        assert_eq!(controls_path(), crate::modules::gameinput::mouse::controls_path());
        let dir = std::env::temp_dir().join(format!("vesuvite-extra-invert-y-norm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let controls = dir.join("controls.ini");
        std::fs::write(
            &controls,
            "\u{FEFF}invert_y = true\r\nwheel_invert = on\r\nvehicle_auto_center = off\r\nmouse_sensitivity = 2.00\r\n",
        )
        .expect("write controls");
        let _guard = ControlsPathGuard::set(controls);

        let invert_i = start("invert_y").expect("invert_y");
        let wheel_i = start("wheel_invert").expect("wheel_invert");
        let auto_i = start("vehicle_auto_center").expect("vehicle_auto_center");
        let sens_i = start("sensitivity").expect("sensitivity");
        let idx_two = STARTS[sens_i].values.iter().position(|(v, _)| *v == "2").expect("2");

        let snap = snapshot_controls();
        assert_eq!(snap.get("invert_y").map(String::as_str), Some("1"));
        assert_eq!(snap.get("wheel_invert").map(String::as_str), Some("1"));
        assert_eq!(snap.get("vehicle_auto_center").map(String::as_str), Some("0"));
        assert_eq!(snap.get("sensitivity").map(String::as_str), Some("2"));

        let mut s = test_state(&dir, false);
        s.menu.initial_controls = Some(snap);
        assert_eq!(current(&s, invert_i), 1);
        assert_eq!(current(&s, wheel_i), 1);
        assert_eq!(current(&s, auto_i), 2);
        assert_eq!(current(&s, sens_i), idx_two);
        assert!(!pending_restart(&s, invert_i));
        assert!(!pending_restart(&s, wheel_i));
        assert!(!pending_restart(&s, auto_i));
        assert!(!pending_restart(&s, sens_i));

        assert!(set(&mut s, invert_i, 0).is_none());
        assert_eq!(current(&s, invert_i), 0);
        assert!(pending_restart(&s, invert_i));

        assert!(set(&mut s, invert_i, 1).is_none());
        assert_eq!(current(&s, invert_i), 1);
        assert!(!pending_restart(&s, invert_i));

        assert!(set(&mut s, wheel_i, 0).is_none());
        assert!(pending_restart(&s, wheel_i));
        assert!(set(&mut s, auto_i, 0).is_none());
        assert!(pending_restart(&s, auto_i));
        assert!(set(&mut s, sens_i, 0).is_none());
        assert!(pending_restart(&s, sens_i));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn alt_enter_removes_explicit_display_mode_windowed() {
        let dm_i = start("display_mode").expect("display_mode");
        if fixed(dm_i) {
            return;
        }
        let dir = std::env::temp_dir().join(format!("vesuvite-extra-alt-enter-windowed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let menu_file = dir.join("menu_style.ini");
        std::fs::write(&menu_file, "see = 40\ndisplay_mode = windowed\n").expect("seed menu_style.ini");
        let mut s = test_state(&dir, false);

        assert_eq!(menu::value(&s, "display_mode").as_deref(), Some("windowed"));
        alt_enter_switched(&mut s, false);

        assert_eq!(menu::value(&s, "display_mode"), None);
        let on_disk = std::fs::read_to_string(&menu_file).expect("read menu_style.ini");
        assert!(!on_disk.contains("display_mode"), "{on_disk:?}");
        assert!(on_disk.contains("see = 40"), "{on_disk:?}");
        assert_eq!(s.menu.last_applied_display_mode, Some(false));
        assert!(!s.menu.display_mode_pending);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn every_start_option_has_a_default_first_and_distinct_values() {
        for o in STARTS {
            let mut seen: Vec<&str> = Vec::new();
            for (v, _) in o.values {
                assert!(!seen.contains(v), "{}: {v} twice", o.key);
                seen.push(v);
            }
        }
    }
}
