//! Layer settings file beside saves, live injection into title settings blocks (`applying`/`asking`), and the F10 overlay menu (`input`).

mod extra;
mod file;
mod look;
mod menu;
mod share;

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use vesuvite_game::hooks::SettingsManager;
use vesuvite_game::settings::{BLOCK_SIZE, Kind, SETTINGS, Setting, Target, When, size, size_of};

pub use menu::{
    BACK, CONFIRM, DOWN, FIRST_PERSON, LEFT, NEXT_PAGE, PREV_PAGE, RESET, RESET_ALL, RIGHT, TOGGLE, UP, from_pad, input,
    input_with_keys, is_open,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CapturePhase {
    Unavailable,
    Idle,
    Starting,
    Recording,
    Stopping,
    Closed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CaptureRequest {
    Accepted,
    Busy,
    Stale,
    Closed,
    Unavailable,
}

#[derive(Clone, Debug)]
pub struct CaptureIssue {
    pub stage: &'static str,
    pub message: String,
    pub fatal: bool,
}

#[derive(Clone, Debug)]
pub struct CaptureStatus {
    pub revision: u64,
    pub phase: CapturePhase,
    pub session_id: u64,
    pub started: Option<Instant>,
    pub path: Option<PathBuf>,
    pub card_times: bool,
    pub card_locked: bool,
    pub pending: bool,
    pub issue: Option<CaptureIssue>,
    pub dropped: u64,
}

impl CaptureStatus {
    pub fn unavailable() -> Self {
        Self {
            revision: 0,
            phase: CapturePhase::Unavailable,
            session_id: 0,
            started: None,
            path: None,
            card_times: false,
            card_locked: false,
            pending: false,
            issue: None,
            dropped: 0,
        }
    }
}

#[derive(Clone, Copy)]
pub struct CaptureHooks {
    pub start: fn(u64) -> CaptureRequest,
    pub stop: fn(u64, u64) -> CaptureRequest,
    pub status: fn() -> Option<Arc<CaptureStatus>>,
    pub set_card_times: fn(u64, bool) -> CaptureRequest,
}

impl fmt::Debug for CaptureHooks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CaptureHooks").finish_non_exhaustive()
    }
}

static CAPTURE_HOOKS: OnceLock<CaptureHooks> = OnceLock::new();

pub fn install_capture_hooks(hooks: CaptureHooks) -> Result<(), CaptureHooks> {
    CAPTURE_HOOKS.set(hooks)
}

/// The live recorder's controls, as the menu and F10 use them.
pub fn capture_hooks() -> Option<&'static CaptureHooks> {
    CAPTURE_HOOKS.get()
}

/// An option's value: one of its choices, or `None` for the title's (or layer's) default.
type Pick = Option<usize>;

struct Opt {
    def: &'static Setting,
    /// The file's value.
    wanted: Pick,
    /// Value applied this run (fixed at startup for start-only options, or the latest live value).
    running: Pick,
    /// Live option change waiting for the settings manager's next update.
    queued: Option<Pick>,
    /// The title's own value captured from its settings block on the first apply.
    title: Option<f64>,
    /// Environment override text and parsed numeric value when fixed by an env var.
    env: Option<(String, f64)>,
}

impl Opt {
    /// The number this run writes, if any.
    fn written(&self) -> Option<f64> {
        self.env
            .as_ref()
            .map(|e| e.1)
            .or_else(|| self.running.map(|i| self.def.choices[i].value))
    }

    /// When a change takes effect in this run (layer-owned options bypass the title's settings manager).
    fn when(&self, live: bool) -> When {
        match self.def.when {
            _ if matches!(self.def.target, Target::HudPlacement | Target::HudScale)
                && vesuvite_gpu::hud_layout::virtual_hud() =>
            {
                if vesuvite_gpu::hud_layout::live() {
                    When::Reset
                } else {
                    When::Start("the experimental HUD frame reset is unavailable")
                }
            }
            When::Now | When::Reset if !live && self.def.target.in_block() => {
                When::Start("no hook of the condition of the settings manager's update")
            }
            When::Reset if matches!(self.def.target, Target::Upscaler | Target::UpscalerScale) && !vesuvite_gpu::dlss::live() => {
                When::Start("neither DLSS nor FSR is there, or no hook of the title's frame reset")
            }
            w => w,
        }
    }

    fn text(&self, pick: Pick) -> String {
        match pick {
            Some(i) => self.def.choices[i].text.to_owned(),
            None if let Some(ours) = self.def.target.layer_default() => format!("default ({ours})"),
            None => match self.title {
                Some(v) => format!("title ({})", self.number(v)),
                None => "title".to_owned(),
            },
        }
    }

    /// Display text for the F10 overlay menu (localised, unlike [`Self::text`]).
    fn display_text(&self, pick: Pick) -> String {
        match pick {
            Some(i) => display_choice(self.def.target, self.def.choices[i].text),
            None if let Some(ours) = self.def.target.layer_default() => {
                let default_word = vesuvite_core::i18n::text("menu.value.default");
                let ours_label = match self.def.target {
                    Target::Upscaler => vesuvite_core::i18n::text(vesuvite_gpu::dlss::default_key()).to_owned(),
                    Target::UpscalerScale => self.scale_text(vesuvite_gpu::dlss::default_scale()),
                    _ => display_choice(self.def.target, ours),
                };
                format!("{default_word} ({ours_label})")
            }
            None => {
                let title_word = vesuvite_core::i18n::text("menu.value.title");
                match self.title {
                    Some(v) => format!("{title_word} ({})", self.number(v)),
                    None => title_word.to_owned(),
                }
            }
        }
    }

    /// A render size's part of the output's by its name in the menu.
    fn scale_text(&self, scale: f64) -> String {
        display_choice(self.def.target, &self.number(scale))
    }

    /// A number as its choice's text if one has it.
    fn number(&self, v: f64) -> String {
        if let Some(c) = self.def.choices.iter().find(|c| (c.value - v).abs() < 1e-4) {
            return c.text.to_owned();
        }
        if let Target::OutputSize { .. } = self.def.target {
            let (w, h) = size_of(v);
            return format!("{w}x{h}");
        }
        let t = format!("{v:.3}");
        t.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

struct State {
    path: PathBuf,
    file: file::File,
    opts: Vec<Opt>,
    menu: menu::Menu,
    /// Hooked title settings manager and whether its update condition is hooked for live changes.
    manager: Option<&'static SettingsManager>,
    live: bool,
    /// The title's first apply was seen.
    applied: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Lock-free flag indicating a live settings change is waiting for the manager's update condition.
static QUEUED: AtomicBool = AtomicBool::new(false);
/// Whether the F10 settings menu overlay is currently open (lock-free read).
static MENU_OPEN: AtomicBool = AtomicBool::new(false);

pub(super) fn menu_open() -> bool {
    MENU_OPEN.load(Ordering::Relaxed)
}

pub(super) fn set_menu_open(open: bool) {
    MENU_OPEN.store(open, Ordering::Relaxed);
}

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn output_size_alias(text: &str) -> &str {
    let t = text.trim();
    if t.eq_ignore_ascii_case("4k") || t.eq_ignore_ascii_case("2160p") {
        "3840x2160"
    } else if t.eq_ignore_ascii_case("1440p") {
        "2560x1440"
    } else if t.eq_ignore_ascii_case("1080p") {
        "1920x1080"
    } else if t.eq_ignore_ascii_case("936p") {
        "1664x936"
    } else if t.eq_ignore_ascii_case("720p") {
        "1280x720"
    } else {
        t
    }
}

/// Parses a choice text or number for `s` (`Some(None)` for `default`, `None` if invalid).
fn parse(s: &Setting, value: &str) -> Option<Pick> {
    if value.eq_ignore_ascii_case("default") {
        return Some(None);
    }
    let lookup = if matches!(s.target, Target::OutputSize { .. }) {
        output_size_alias(value)
    } else {
        value
    };
    if let Some(i) = s
        .choices
        .iter()
        .position(|c| c.text.eq_ignore_ascii_case(lookup))
    {
        return Some(Some(i));
    }
    let n = value.parse::<f64>().ok()?;
    s.choices
        .iter()
        .position(|c| (c.value - n).abs() < 1e-4)
        .map(Some)
}

/// The environment's value for `s`, if a variable fixes it.
fn env(s: &Setting) -> Option<(String, f64)> {
    let var = s.env?;
    let text = if matches!(s.target, Target::OutputSize { .. }) {
        ["VSV_NATIVE_OUTPUT", "VSV_NATIVE_SIZE", var]
            .into_iter()
            .find_map(|name| std::env::var(name).ok())?
    } else {
        std::env::var(var).ok()?
    };
    match parse_env_value(s, &text) {
        Some(v) => Some((text.trim().to_owned(), v)),
        None => {
            tracing::warn!("settings: {var}={text} is not a value this option takes, not used");
            None
        }
    }
}

/// The number an environment variable's `text` fixes `s` to, if it is a value `s` takes.
fn parse_env_value(s: &Setting, text: &str) -> Option<f64> {
    match s.target {
        // Choice text or numeric render scale ratio.
        Target::UpscalerScale => {
            let t = text.trim();
            s.choices
                .iter()
                .find(|c| c.text.eq_ignore_ascii_case(t))
                .map(|c| c.value)
                .or_else(|| t.parse::<f64>().ok().filter(|v| (0.33..=1.0).contains(v)))
        }
        Target::Field { .. } => text
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|r| (0..=1000).contains(r))
            .map(f64::from),
        // Choice text or numeric id (`off`/`0` also leaves the upscaler unhooked).
        Target::Upscaler | Target::FrameGenerator => match text.trim() {
            "0" if s.target == Target::Upscaler => Some(0.0),
            "1" => Some(1.0),
            "2" => Some(2.0),
            "3" => Some(3.0),
            "4" if s.target == Target::FrameGenerator => Some(4.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        // A strength from 0 to 1, or off.
        Target::Sharpening => match text.trim() {
            t if t.eq_ignore_ascii_case("off") => Some(0.0),
            t => t.parse::<f64>().ok().filter(|v| (0.0..=1.0).contains(v)),
        },
        Target::Exposure => match text.trim() {
            t if t.eq_ignore_ascii_case("off") => Some(0.0),
            t => t.parse::<f64>().ok().filter(|v| (-2.0..=2.0).contains(v)),
        },
        // One of the option's own values, by its text.
        Target::HudPlacement | Target::HudScale | Target::Reflex => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(text.trim())).map(|c| c.value),
        // Choice text or frame-generation multiplier count (0 none, 1/2 -> 1, 3 -> 2, 4 -> 3, 5 -> 4, 6 -> 5).
        Target::FrameGeneration => match text.trim() {
            "0" => Some(0.0),
            "1" | "2" => Some(1.0),
            "3" => Some(2.0),
            "4" => Some(3.0),
            "5" => Some(4.0),
            "6" => Some(5.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        // One of the title's sizes, by its text (`2560x1440`) or shorthand (`1440p`).
        Target::OutputSize { .. } => {
            let key = output_size_alias(text);
            s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(key)).map(|c| c.value)
        }
        // Numeric level (0..=2, or 0..=1 for a switch) or choice text.
        Target::TextureDetail | Target::FirstPerson => match text.trim() {
            "0" => Some(0.0),
            "1" => Some(1.0),
            "2" if s.target == Target::TextureDetail => Some(2.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        Target::NvapiCvv => match text.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => Some(0.0),
            "1" | "on" | "true" | "yes" => Some(1.0),
            _ => None,
        },
        Target::Language => {
            let trimmed = text.trim();
            if trimmed.eq_ignore_ascii_case("auto") || trimmed.eq_ignore_ascii_case("system") {
                Some(-1.0)
            } else {
                vesuvite_core::i18n::language_tag(trimmed)
                    .and_then(|tag| s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(tag)))
                    .map(|c| c.value)
            }
        }
        Target::LoadingFpsCap => {
            let t = text.trim();
            if t.eq_ignore_ascii_case("off") || t == "0" {
                Some(0.0)
            } else {
                t.parse::<u32>()
                    .ok()
                    .filter(|r| (1..=1000).contains(r))
                    .map(f64::from)
            }
        }
    }
}

/// Applies a live layer-owned option value (`None` restores its default).
fn ours(target: Target, value: Option<f64>) {
    use vesuvite_gpu::reflex::{self, Mode};
    match target {
        Target::Reflex => reflex::set(match value {
            Some(0.0) => Mode::Off,
            Some(2.0) => Mode::Boost,
            _ => Mode::On,
        }),
        Target::FrameGeneration => vesuvite_gpu::dlssfg::ask(value.unwrap_or(0.0) as u32),
        Target::Upscaler => vesuvite_gpu::dlss::ask_upscaler(value.map(|v| v as u32)),
        Target::UpscalerScale => vesuvite_gpu::dlss::ask_scale(value),
        Target::Sharpening => vesuvite_gpu::sharpen::ask(value.unwrap_or(0.0)),
        Target::Exposure => vesuvite_gpu::planes::ask_exposure(value.unwrap_or(0.0)),
        Target::HudPlacement => vesuvite_gpu::hud_layout::ask_placement(value.unwrap_or(0.0)),
        Target::HudScale => vesuvite_gpu::hud_layout::ask_scale(value.unwrap_or(1.0)),
        Target::FrameGenerator => vesuvite_gpu::dlssfg::ask_generator(value.map(|v| v as u32)),
        Target::TextureDetail => vesuvite_gpu::cardmem::ask_texture_drop(value.unwrap_or(0.0) as u32),
        Target::NvapiCvv => vesuvite_gpu::nvapi::ask(value.is_some_and(|v| v >= 0.5)),
        Target::FirstPerson => crate::firstperson::set(value == Some(1.0)),
        Target::Language => {
            const LANG_TAGS: [&str; 10] =
                ["en", "de", "fr", "pl", "tr", "zh-CN", "zh-TW", "es", "pt-BR", "ru"];
            let tag = match value {
                Some(v) if v >= 0.0 => LANG_TAGS.get(v as usize).copied(),
                _ => None,
            };
            vesuvite_core::i18n::set_language(tag);
        }
        Target::LoadingFpsCap => vesuvite_gpu::frame::set_loading_fps_cap(
            value.map_or(vesuvite_gpu::frame::DEFAULT_LOADING_FPS_CAP, |v| v as u32),
        ),
        Target::Field { .. } | Target::OutputSize { .. } => {}
    }
}

fn display_choice(target: Target, text: &str) -> String {
    if target == Target::Language {
        return vesuvite_core::i18n::language_name(text).unwrap_or(text).to_owned();
    }
    let key = match text {
        "off" => Some("menu.choice.off"),
        "on" => Some("menu.choice.on"),
        "low" => Some("menu.choice.low"),
        "medium" => Some("menu.choice.medium"),
        "high" => Some("menu.choice.high"),
        "ultra" => Some("menu.choice.ultra"),
        "native" => Some("menu.choice.native"),
        "ultra quality" => Some("menu.choice.ultra_quality"),
        "quality" => Some("menu.choice.quality"),
        "balanced" => Some("menu.choice.balanced"),
        "performance" => Some("menu.choice.performance"),
        "ultra performance" => Some("menu.choice.ultra_performance"),
        "boost" => Some("menu.choice.boost"),
        "full" => Some("menu.choice.full"),
        "1 level down" => Some("menu.choice.1_level_down"),
        "2 levels down" => Some("menu.choice.2_levels_down"),
        "auto" => Some("menu.choice.auto"),
        _ => None,
    };
    key.map_or_else(|| text.to_owned(), |k| vesuvite_core::i18n::text(k).to_owned())
}

/// Said at the start while frame generation is asked for; whether it comes on is said at the first present. A value saved long ago counts, and the log names it.
fn generation_line(o: &Opt, path: &Path) -> Option<String> {
    o.written().filter(|each| *each > 0.0)?;
    Some(match (&o.env, o.def.env) {
        (Some((text, _)), Some(var)) => format!("frame generation: asked by the environment, {var}={text}"),
        _ => format!("frame generation: asked by the saved setting {} = {} in {}", o.def.key, o.text(o.running), path.display()),
    })
}

/// A sentence too long for the status line, which stands in the help's place: why the option is not followed as it is set.
fn long_note(target: Target) -> Option<String> {
    match target {
        Target::Upscaler => vesuvite_gpu::dlss::note(),
        Target::FrameGeneration | Target::FrameGenerator => vesuvite_gpu::dlssfg::note(),
        _ => None,
    }
}

/// Returns a status line for a layer-owned option, or an empty string when none applies.
fn ours_status(target: Target) -> String {
    match target {
        Target::Reflex => vesuvite_gpu::reflex::status(),
        Target::FrameGeneration => vesuvite_gpu::dlssfg::status(),
        Target::Upscaler => vesuvite_gpu::dlss::status(),
        Target::UpscalerScale => vesuvite_gpu::dlss::line(),
        Target::Sharpening => vesuvite_gpu::sharpen::status(),
        Target::Exposure => vesuvite_gpu::planes::exposure_status(),
        Target::HudPlacement | Target::HudScale => String::new(),
        Target::FrameGenerator => vesuvite_gpu::dlssfg::status(),
        Target::TextureDetail => vesuvite_gpu::cardmem::texture_drop_status(),
        Target::NvapiCvv => vesuvite_gpu::nvapi::status(),
        Target::LoadingFpsCap => match vesuvite_gpu::frame::loading_fps_cap() {
            0 => vesuvite_core::i18n::text("status.loading_cap_off").to_owned(),
            fps => vesuvite_core::i18n::format("status.loading_cap_set", &[&fps]),
        },
        Target::Language | Target::FirstPerson | Target::Field { .. } | Target::OutputSize { .. } => String::new(),
    }
}

pub use extra::{set_by_menu, shader_heap_is};

/// The menu's own file beside the settings file (`menu::menu_file`).
fn menu_path(settings: &Path) -> PathBuf {
    settings.with_file_name("menu_style.ini")
}

fn try_menu_values(settings: &Path) -> std::io::Result<std::collections::BTreeMap<String, String>> {
    let text = match std::fs::read_to_string(menu_path(settings)) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(std::collections::BTreeMap::new()),
        Err(e) => return Err(e),
    };
    Ok(text
        .lines()
        .filter_map(|l| {
            let (k, v) = l.split_once('=')?;
            Some((k.trim().to_owned(), v.trim().to_owned()))
        })
        .filter(|(k, v)| !k.is_empty() && !v.is_empty())
        .collect())
}

/// The menu's own file as key and value.
fn menu_values(settings: &Path) -> std::collections::BTreeMap<String, String> {
    try_menu_values(settings).unwrap_or_default()
}

/// A value of the menu's own file beside `settings`.
pub fn menu_value(settings: &Path, key: &str) -> Option<String> {
    menu_values(settings).remove(key)
}

/// Settings-file keys owned by the layer outside the F10 menu (read by `vesuvite run` via [`layer_value`]).
pub const LAYER_KEYS: &[&str] = &["pipeline_cache_dir", "keep_graphics_pipelines"];

/// Reads the last value of a layer-owned key ([`LAYER_KEYS`]) from `settings`, if present.
pub fn layer_value(settings: &Path, key: &str) -> Option<String> {
    let text = std::fs::read_to_string(settings).ok()?;
    layer_value_in(&text, key)
}

fn layer_value_in(text: &str, key: &str) -> Option<String> {
    let file = file::File::parse(text);
    let mut value = None;
    for e in file.entries() {
        if e.key == key {
            value = Some(e.value.to_owned());
        }
    }
    value
}

#[cfg(test)]
mod layer_tests;

/// Console chosen in the settings menu for the next start (`Some(true)` Series S, `Some(false)` Series X, `None` unset).
pub fn chosen_console(settings: &Path) -> Option<bool> {
    match menu_value(settings, "console")?.as_str() {
        "series-s" => Some(true),
        "series-x" => Some(false),
        _ => None,
    }
}

pub const CAPTURE_HASH_ENV: &str = "VSV_CAPTURE_HASH";
pub const MICRO_CAPTURE_HASH_ENV: &str = "VSV_MICRO_CAPTURE_HASH";
pub const CAPTURE_INPUTS_ENV: &str = "VSV_CAPTURE_INPUTS";

pub fn env_key_matches_mode(actual: &str, expected: &str, case_insensitive: bool) -> bool {
    if case_insensitive {
        actual.eq_ignore_ascii_case(expected)
    } else {
        actual == expected
    }
}

pub fn env_key_matches(actual: &str, expected: &str) -> bool {
    env_key_matches_mode(actual, expected, cfg!(windows))
}

#[cfg(test)]
thread_local! {
    static TEST_CAPTURE_HASH_ENV: std::cell::RefCell<Option<Vec<(std::ffi::OsString, std::ffi::OsString)>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) struct CaptureHashEnvGuard(Option<Vec<(std::ffi::OsString, std::ffi::OsString)>>);

#[cfg(test)]
impl CaptureHashEnvGuard {
    pub(super) fn set(val: Option<&str>) -> Self {
        let pairs = val
            .map(|v| vec![(std::ffi::OsString::from(CAPTURE_HASH_ENV), std::ffi::OsString::from(v))])
            .unwrap_or_default();
        Self::set_pairs(pairs)
    }

    pub(super) fn set_pairs(pairs: Vec<(std::ffi::OsString, std::ffi::OsString)>) -> Self {
        let prev = TEST_CAPTURE_HASH_ENV.with(|cell| cell.replace(Some(pairs)));
        Self(prev)
    }
}

#[cfg(test)]
impl Drop for CaptureHashEnvGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        TEST_CAPTURE_HASH_ENV.with(|cell| *cell.borrow_mut() = prev);
    }
}

pub fn parse_capture_hash_env(raw: &str) -> Vec<String> {
    let tokens: std::collections::BTreeSet<String> = raw
        .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_ascii_lowercase())
        .collect();
    tokens.into_iter().collect()
}

pub fn parse_capture_hashes(raw: Option<&str>) -> Vec<String> {
    raw.map(parse_capture_hash_env).unwrap_or_default()
}

/// Whether an opt-in switch read from the environment is on (`1`, `on`, `true`, `yes`).
pub fn env_switch_on(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// The first variable that asks every veprof capture for pipeline inputs, or `None` when the menu decides.
pub fn capture_inputs_env_in_mode<I, K, V>(pairs: I, case_insensitive: bool) -> Option<&'static str>
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<std::ffi::OsStr>,
    V: AsRef<std::ffi::OsStr>,
{
    const KEYS: [&str; 4] = [CAPTURE_HASH_ENV, MICRO_CAPTURE_HASH_ENV, CAPTURE_INPUTS_ENV, vesuvite_perf_format::CAPTURE_PAIRS_ENV];
    let mut asks = [false; KEYS.len()];
    for (k, v) in pairs {
        let Some(key) = k.as_ref().to_str() else { continue };
        let Some(at) = KEYS.iter().position(|known| env_key_matches_mode(key, known, case_insensitive)) else { continue };
        let raw = v.as_ref().to_str();
        asks[at] = match KEYS[at] {
            CAPTURE_INPUTS_ENV => env_switch_on(raw),
            vesuvite_perf_format::CAPTURE_PAIRS_ENV => raw.is_some_and(|v| !v.trim().is_empty()),
            _ => !parse_capture_hashes(raw).is_empty(),
        };
    }
    asks.iter().position(|&on| on).map(|at| KEYS[at])
}

pub fn capture_inputs_env() -> Option<&'static str> {
    #[cfg(test)]
    if let Some(overridden) = TEST_CAPTURE_HASH_ENV.with(|cell| cell.borrow().clone()) {
        return capture_inputs_env_in_mode(overridden, cfg!(windows));
    }
    capture_inputs_env_in_mode(std::env::vars_os(), cfg!(windows))
}

pub fn capture_hash_env_active_in_mode<I, K, V>(pairs: I, case_insensitive: bool) -> bool
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<std::ffi::OsStr>,
    V: AsRef<std::ffi::OsStr>,
{
    capture_inputs_env_in_mode(pairs, case_insensitive).is_some()
}

pub fn capture_hash_env_active() -> bool {
    capture_inputs_env().is_some()
}

pub fn read_pipeline_inputs_in_menu(settings: &Path) -> std::io::Result<bool> {
    Ok(try_menu_values(settings)?.get("pipeline_inputs").map(String::as_str) == Some("1"))
}

pub fn pipeline_inputs_in_menu(settings: &Path) -> bool {
    match read_pipeline_inputs_in_menu(settings) {
        Ok(enabled) => enabled,
        Err(e) => {
            tracing::warn!(
                path = %menu_path(settings).display(),
                %e,
                "settings: menu_style.ini not read for pipeline_inputs, defaulting to off"
            );
            false
        }
    }
}

pub fn pipeline_inputs_enabled() -> bool {
    pipeline_inputs_enabled_or(None)
}

pub fn pipeline_inputs_enabled_or(fallback_settings: Option<&Path>) -> bool {
    let guard = state();
    if let Some(s) = guard.as_ref() {
        if let Some(cached) = s.menu.cached_value("pipeline_inputs") {
            return cached == Some("1");
        }
        let path = s.path.clone();
        drop(guard);
        return pipeline_inputs_in_menu(&path);
    }
    drop(guard);
    fallback_settings.is_some_and(pipeline_inputs_in_menu)
}

static CONSOLE_FROM_COMMAND_LINE: AtomicBool = AtomicBool::new(false);

/// Records whether the command line fixed the console (overriding the menu's choice).
pub fn console_from_command_line(given: bool) {
    CONSOLE_FROM_COMMAND_LINE.store(given, Ordering::Relaxed);
}

/// Writes the file's text, through a new file put in its place.
fn save(path: &Path, text: &str) -> std::io::Result<()> {
    let new = path.with_extension("ini.new");
    std::fs::write(&new, text)?;
    std::fs::rename(&new, path)
}

/// Returns the explicitly requested output resolution from `VSV_RESOLUTION` or `settings.ini`, or `None` at default.
pub fn requested_resolution() -> Option<(u32, u32)> {
    let guard = state();
    let s = guard.as_ref()?;
    for o in &s.opts {
        if matches!(o.def.target, Target::OutputSize { .. }) {
            let val = o
                .env
                .as_ref()
                .map(|(_, v)| *v)
                .or_else(|| o.running.map(|i| o.def.choices[i].value));
            if let Some(v) = val {
                return Some(size_of(v));
            }
        }
    }
    None
}

/// Builds the console profile and upscaler labels for the Detailed F9 HUD header pill.
fn hud_labels(s: &State) -> vesuvite_gpu::overlay::hud::HudLabels {
    let profile = match crate::console::current() {
        crate::console::Console::SeriesS => "Series S",
        crate::console::Console::SeriesX => "Series X",
    }
    .to_owned();
    let upscaler = s
        .opts
        .iter()
        .find(|o| o.def.key == "upscaler")
        .map(|o| match &o.env {
            Some((text, _)) => text.clone(),
            None => o.display_text(o.wanted),
        })
        .unwrap_or_default();
    vesuvite_gpu::overlay::hud::HudLabels { profile, upscaler }
}

/// Pushes the active console profile and upscaler label into the Detailed F9 HUD header pill.
fn push_hud_labels(s: &State) {
    vesuvite_gpu::overlay::hud::set_labels(hud_labels(s));
}

/// Loads `settings.ini` at `path` (creating defaults if missing) and applies initial layer options before the title runs.
pub fn load(path: PathBuf) {
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let text = file::default_text();
            match save(&path, &text) {
                Ok(()) => vesuvite_core::say!(
                    "settings       {} written with its defaults",
                    path.display()
                ),
                Err(e) => tracing::warn!(
                    "settings: {} not written ({e}), the defaults are used",
                    path.display()
                ),
            }
            text
        }
        Err(e) => {
            tracing::warn!(
                "settings: {} not read ({e}), the defaults are used",
                path.display()
            );
            String::new()
        }
    };
    let file = file::File::parse(&text);
    let mut opts: Vec<Opt> = SETTINGS
        .iter()
        .map(|def| Opt {
            def,
            wanted: None,
            running: None,
            queued: None,
            title: None,
            env: env(def),
        })
        .collect();
    for line in file.strays() {
        tracing::warn!(
            "settings: {} line {line}: not a `key = value` line, ignored",
            path.display()
        );
    }
    for e in file.entries() {
        // Read by `vesuvite run` before the title starts.
        if LAYER_KEYS.contains(&e.key) {
            continue;
        }
        let Some(o) = opts.iter_mut().find(|o| o.def.key == e.key) else {
            tracing::warn!(
                "settings: {} line {}: unknown key `{}`, ignored",
                path.display(),
                e.line,
                e.key
            );
            continue;
        };
        match parse(o.def, e.value) {
            Some(pick) => o.wanted = pick,
            None => tracing::warn!(
                "settings: {} line {}: `{}` is not a value of {} ({}), ignored",
                path.display(),
                e.line,
                e.value,
                e.key,
                file::values(o.def)
            ),
        }
    }
    for o in &mut opts {
        o.running = o.wanted;
        if o.def.target != Target::Language || o.written().is_some() {
            ours(o.def.target, o.written());
        }
        if o.def.key == "frame_rate" {
            vesuvite_gpu::frame::set_uncapped(o.written() == Some(0.0));
        }
    }
    if let Some(line) = opts.iter().find(|o| o.def.target == Target::FrameGeneration).and_then(|o| generation_line(o, &path)) {
        tracing::info!("{line}");
    }
    let set: Vec<String> = opts
        .iter()
        .filter(|o| o.wanted.is_some())
        .map(|o| format!("{}={}", o.def.key, o.text(o.wanted)))
        .collect();
    let fixed: Vec<String> = opts
        .iter()
        .filter_map(|o| {
            o.env
                .as_ref()
                .map(|(t, _)| format!("{}={t} ({})", o.def.key, o.def.env.unwrap_or_default()))
        })
        .collect();
    vesuvite_core::say!(
        "settings       {}: {}{}",
        path.display(),
        if set.is_empty() {
            "every option at default (the title's own values)".to_owned()
        } else {
            format!(
                "{} of {} options set: {}",
                set.len(),
                opts.len(),
                set.join(", ")
            )
        },
        if fixed.is_empty() {
            String::new()
        } else {
            format!("; fixed by the environment: {}", fixed.join(", "))
        }
    );
    for o in opts.iter().filter(|o| matches!(o.def.target, Target::OutputSize { .. })) {
        if let Some(value) = o.written() {
            let (width, height) = size_of(value);
            vesuvite_gpu::set_present_size(width, height);
        }
        let given = match (&o.env, o.running) {
            (Some((_, v)), _) => format!("{} from {}", o.number(*v), o.def.env.unwrap_or_default()),
            (None, Some(i)) => format!("{} from {}", o.def.choices[i].text, path.display()),
            (None, None) => "the title's own, its saved setting".to_owned(),
        };
        vesuvite_core::say!("resolution     the title's output size this run: {given}");
    }
    let mut menu_state = menu::Menu::default();
    menu_state.initial_menu = Some(match try_menu_values(&path) {
        Ok(vals) => vals,
        Err(e) => {
            tracing::warn!(path = %menu_path(&path).display(), %e, "settings: menu_style.ini not read, using defaults");
            std::collections::BTreeMap::new()
        }
    });
    menu_state.initial_controls = Some(extra::snapshot_controls());
    let loaded = State {
        path,
        file,
        opts,
        menu: menu_state,
        manager: None,
        live: false,
        applied: false,
    };
    push_hud_labels(&loaded);
    *state() = Some(loaded);
    vesuvite_gpu::on_alt_enter(alt_enter_switched);
}

/// Alt+Enter switched the window, on the window's thread (`vesuvite_gpu::on_alt_enter`).
fn alt_enter_switched(borderless: bool) {
    if let Some(s) = state().as_mut() {
        extra::alt_enter_switched(s, borderless);
        look::refresh_if_open(s);
    }
}

/// Records the hooked title settings manager (`live` enables immediate updates; otherwise changes wait for next start).
pub fn hooked(manager: &'static SettingsManager, live: bool) {
    if let Some(s) = state().as_mut() {
        s.manager = Some(manager);
        s.live = live;
        push_hud_labels(s);
    }
    #[cfg(feature = "diagnostics")]
    if live {
        let _ = count::TABLE.set(manager);
        vesuvite_gpu::on_report(count::report);
    }
}

/// Diagnostics counters tracking manager update polls, queued changes, and commits.
#[cfg(feature = "diagnostics")]
mod count;

/// Reads a field from a `BLOCK_SIZE`-byte settings block (Safety: `block` must point to a valid settings block).
unsafe fn read(block: *const u8, at: usize, kind: Kind) -> f64 {
    // SAFETY: inside the block, by the caller and the table.
    unsafe {
        let p = block.add(at);
        match kind {
            Kind::Bool => f64::from(p.read()),
            Kind::U32 => f64::from(p.cast::<u32>().read_unaligned()),
            Kind::I32 => f64::from(p.cast::<i32>().read_unaligned()),
            Kind::F32 => f64::from(p.cast::<f32>().read_unaligned()),
        }
    }
}

/// Writes a field into a writable `BLOCK_SIZE`-byte settings block (Safety: `block` must be valid and writable).
unsafe fn write(block: *mut u8, at: usize, kind: Kind, v: f64) {
    // SAFETY: inside the block, by the caller and the table.
    unsafe {
        let p = block.add(at);
        match kind {
            Kind::Bool => p.write(u8::from(v != 0.0)),
            Kind::U32 => p.cast::<u32>().write_unaligned(v as u32),
            Kind::I32 => p.cast::<i32>().write_unaligned(v as i32),
            Kind::F32 => p.cast::<f32>().write_unaligned(v as f32),
        }
    }
}

/// Reads an option value from a settings block, or `None` for layer-owned options (Safety: as [`read`]).
unsafe fn get(block: *const u8, target: Target) -> Option<f64> {
    // SAFETY: the caller's block; the offsets lie inside it (the table).
    unsafe {
        match target {
            Target::Field { at, kind } => Some(read(block, at, kind)),
            Target::OutputSize { width_at, height_at } => Some(size(
                read(block, width_at, Kind::U32) as u32,
                read(block, height_at, Kind::U32) as u32,
            )),
            Target::UpscalerScale
            | Target::Reflex
            | Target::Upscaler
            | Target::Sharpening
            | Target::HudPlacement
            | Target::HudScale
            | Target::Exposure
            | Target::FrameGeneration
            | Target::FrameGenerator
            | Target::TextureDetail
            | Target::NvapiCvv
            | Target::FirstPerson
            | Target::Language
            | Target::LoadingFpsCap => None,
        }
    }
}

/// Writes an option value into a settings block; no-op for layer-owned options (Safety: as [`write`]).
unsafe fn put(block: *mut u8, target: Target, v: f64) {
    // SAFETY: the caller's block; the offsets lie inside it (the table).
    unsafe {
        match target {
            Target::Field { at, kind } => write(block, at, kind, v),
            Target::OutputSize { width_at, height_at } => {
                let (w, h) = size_of(v);
                write(block, width_at, Kind::U32, f64::from(w));
                write(block, height_at, Kind::U32, f64::from(h));
                // Sub-4K outputs enable the legacy 4K UI layout flag (+0x638) and size (+0x63C/+0x640) for HUD scaling (Issues #7, #14).
                if (w, h) != (3840, 2160) {
                    write(block, 0x638, Kind::Bool, 1.0);
                    let active = if vesuvite_gpu::hud_layout::virtual_hud() {
                        vesuvite_gpu::hud_layout::active_virtual_size()
                    } else {
                        None
                    };
                    let legacy = legacy_ui_size(active);
                    write(block, 0x63C, Kind::U32, f64::from(legacy.0));
                    write(block, 0x640, Kind::U32, f64::from(legacy.1));
                }
            }
            Target::UpscalerScale
            | Target::Reflex
            | Target::Upscaler
            | Target::Sharpening
            | Target::HudPlacement
            | Target::HudScale
            | Target::Exposure
            | Target::FrameGeneration
            | Target::FrameGenerator
            | Target::TextureDetail
            | Target::NvapiCvv
            | Target::FirstPerson
            | Target::Language
            | Target::LoadingFpsCap => {}
        }
    }
}

/// Hook at `frame_settings_mgr_apply`: captures title defaults and writes our overrides (Safety: `block` must be exclusively writable for `BLOCK_SIZE` bytes).
pub unsafe fn applying(block: *mut u8) {
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    let first = !s.applied;
    s.applied = true;
    let mut ours = Vec::new();
    for o in &mut s.opts {
        // SAFETY: the caller's block.
        let Some(was) = (unsafe { get(block, o.def.target) }) else {
            continue;
        };
        match o.written() {
            None => o.title = Some(was),
            Some(v) => {
                if first {
                    o.title = Some(was);
                }
                // SAFETY: as above, and writable (the caller).
                unsafe { put(block, o.def.target, v) };
                if first {
                    ours.push(format!(
                        "{} {} (the title's {})",
                        o.def.key,
                        o.number(v),
                        o.number(was)
                    ));
                }
                if o.def.env == Some("VSV_FRAME_RATE") && o.env.is_some() && was != v {
                    vesuvite_core::say!(
                        "frame rate     the title's settings held a cap of {was} frames a second: made {v} (VSV_FRAME_RATE)"
                    );
                }
            }
        }
        if o.def.key == "frame_rate" {
            vesuvite_gpu::frame::set_uncapped(o.written() == Some(0.0));
        }
    }
    if first {
        vesuvite_core::say!(
            "settings       the title's first settings apply: {}",
            if ours.is_empty() {
                "nothing of ours in it".to_owned()
            } else {
                format!("ours put in: {}", ours.join(", "))
            }
        );
    }
}

/// Hook at `frame_settings_mgr_update` in diagnostics builds (Safety: `manager` must be the title's settings manager).
#[cfg(feature = "diagnostics")]
pub unsafe fn updating(manager: usize) {
    // SAFETY: the caller's.
    unsafe { count::entered(manager) };
}

/// Hook at `frame_settings_mgr_needs_update`: submits queued live changes via the manager's set vtable slot when idle (Safety: `manager` must be the title's settings manager).
pub unsafe fn asking(manager: usize) {
    #[cfg(feature = "diagnostics")]
    count::asked();
    if !QUEUED.load(Ordering::Acquire) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    count::waiting();
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    let Some(m) = s.manager else { return };
    // SAFETY: the manager's flag bytes (the caller; offsets of the table).
    let busy = unsafe {
        ((manager + m.pending_flag_at) as *const u8).read() != 0
            || ((manager + m.restart_flag_at) as *const u8).read() != 0
    };
    if busy {
        #[cfg(feature = "diagnostics")]
        count::held();
        return;
    }
    // Aligned as the title's own blocks; a copy the title only reads.
    let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
    let block = copy.as_mut_ptr().cast::<u8>();
    // SAFETY: manager's current block is BLOCK_SIZE bytes and written only on this thread by apply.
    unsafe {
        std::ptr::copy_nonoverlapping((manager + m.current_at) as *const u8, block, BLOCK_SIZE)
    };
    let mut given = Vec::new();
    for o in &mut s.opts {
        let Some(pick) = o.queued.take() else {
            continue;
        };
        o.running = pick;
        if o.def.key == "frame_rate" {
            vesuvite_gpu::frame::set_uncapped(o.written() == Some(0.0));
        }
        if o.def.target.in_block()
            && let Some(v) = pick.map(|i| o.def.choices[i].value).or(o.title)
        {
            // SAFETY: our copy, BLOCK_SIZE bytes.
            unsafe { put(block, o.def.target, v) };
            given.push(format!("{}={}", o.def.key, o.number(v)));
        }
    }
    QUEUED.store(false, Ordering::Release);
    drop(guard);
    if given.is_empty() {
        return;
    }
    // SAFETY: manager vtable and set slot come from the hook table; set copies from our buffer into its pending block.
    let changed = unsafe {
        let vtable = *(manager as *const usize);
        let set: extern "win64" fn(usize, usize) -> u8 =
            std::mem::transmute(*((vtable + m.set_slot) as *const usize));
        set(manager, block as usize)
    };
    #[cfg(feature = "diagnostics")]
    count::given(changed & 1 != 0);
    vesuvite_core::say!(
        "settings       given at once to the title's settings manager ({}): {}{}",
        thread(),
        given.join(", "),
        if changed & 1 != 0 {
            ""
        } else {
            "; it took no change"
        }
    );
    drop(copy);
}

/// Resolves the legacy UI surface size (`+0x63C/+0x640`) for sub-4K outputs, defaulting to `(3840, 2160)` when no virtual HUD is active.
fn legacy_ui_size(active_virtual: Option<(u32, u32)>) -> (u32, u32) {
    active_virtual.unwrap_or((3840, 2160))
}

/// The calling thread, for the log.
fn thread() -> String {
    let id = crate::os::sys::current_tid();
    format!("thread {id}")
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod hud_label_tests {
    use super::*;

    #[test]
    fn hud_labels_reflect_profile_and_upscaler_choice() {
        let mut opts: Vec<Opt> = SETTINGS
            .iter()
            .map(|def| Opt { def, wanted: None, running: None, queued: None, title: None, env: None })
            .collect();
        let up_idx = opts.iter().position(|o| o.def.key == "upscaler").expect("upscaler setting");
        let dlss_choice = opts[up_idx].def.choices.iter().position(|c| c.text == "dlss").expect("dlss choice");
        opts[up_idx].wanted = Some(dlss_choice);
        let s = State {
            path: PathBuf::new(),
            file: file::File::parse(""),
            opts,
            menu: menu::Menu::default(),
            manager: None,
            live: false,
            applied: false,
        };
        let labels = hud_labels(&s);
        assert!(labels.profile == "Series X" || labels.profile == "Series S");
        assert_eq!(labels.upscaler, "dlss");
        push_hud_labels(&s);
    }

    #[test]
    fn capture_bridge_unavailable_and_local_hooks_contract() {
        let status = CaptureStatus::unavailable();
        assert_eq!(status.revision, 0);
        assert_eq!(status.phase, CapturePhase::Unavailable);
        assert_eq!(status.session_id, 0);
        assert!(status.started.is_none());
        assert!(status.path.is_none());
        assert!(!status.card_times);
        assert!(!status.card_locked);
        assert!(!status.pending);
        assert!(status.issue.is_none());
        assert_eq!(status.dropped, 0);

        assert!(capture_hooks().is_none());

        fn fake_start(_: u64) -> CaptureRequest {
            CaptureRequest::Accepted
        }
        fn fake_stop(_: u64, _: u64) -> CaptureRequest {
            CaptureRequest::Busy
        }
        fn fake_status() -> Option<Arc<CaptureStatus>> {
            Some(Arc::new(CaptureStatus::unavailable()))
        }
        fn fake_card_times(_: u64, _: bool) -> CaptureRequest {
            CaptureRequest::Stale
        }

        let hooks = CaptureHooks {
            start: fake_start,
            stop: fake_stop,
            status: fake_status,
            set_card_times: fake_card_times,
        };
        let slot: OnceLock<CaptureHooks> = OnceLock::new();
        assert!(slot.set(hooks).is_ok());
        let rejected = slot.set(hooks).unwrap_err();
        assert!(format!("{rejected:?}").contains("CaptureHooks"));
        let installed = slot.get().expect("local hooks installed");
        assert_eq!((installed.start)(1), CaptureRequest::Accepted);
        assert_eq!((installed.stop)(1, 2), CaptureRequest::Busy);
        assert_eq!(
            (installed.status)().expect("status").phase,
            CapturePhase::Unavailable
        );
        assert_eq!((installed.set_card_times)(1, true), CaptureRequest::Stale);
    }
}
