use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use crate::model::{
    BUDGET_MAX_MB, Choice, ConsoleProfile, DisplayMode, FrameCap, HudMode, LoadingFpsCap,
    PlayerSettings, TimingBadge, Upscaler, UpscalerMode,
};

const STAGING_ATTEMPTS: u32 = 64;

const CONSOLES: &[(ConsoleProfile, &str)] = &[
    (ConsoleProfile::SeriesX, "series-x"),
    (ConsoleProfile::SeriesS, "series-s"),
];

const HUD_MODES: &[(HudMode, &str)] = &[
    (HudMode::Off, "0"),
    (HudMode::Compact, "mini"),
    (HudMode::Detailed, "1"),
    (HudMode::Detailed, "medium"),
];

const DISPLAY_MODES: &[(DisplayMode, &str)] = &[
    (DisplayMode::Windowed, "windowed"),
    (DisplayMode::Borderless, "borderless"),
];

const BOOL_01: &[(bool, &str)] = &[(false, "0"), (true, "1")];

const LOADING_FPS_CAPS_DECODE: &[(LoadingFpsCap, &str)] = &[
    (LoadingFpsCap::Off, "off"),
    (LoadingFpsCap::Off, "0"),
    (LoadingFpsCap::Fps30, "30"),
    (LoadingFpsCap::Fps60, "60"),
    (LoadingFpsCap::Fps120, "120"),
];

struct Line {
    text: String,
    eol: &'static str,
}

pub struct IniDoc {
    bom: bool,
    eol: &'static str,
    lines: Vec<Line>,
}

impl IniDoc {
    pub fn parse(text: &str) -> IniDoc {
        let (bom, body) = match text.strip_prefix('\u{FEFF}') {
            Some(rest) => (true, rest),
            None => (false, text),
        };
        let lines: Vec<Line> = body
            .split_inclusive('\n')
            .map(|raw| match raw.strip_suffix("\r\n") {
                Some(t) => Line {
                    text: t.to_owned(),
                    eol: "\r\n",
                },
                None => match raw.strip_suffix('\n') {
                    Some(t) => Line {
                        text: t.to_owned(),
                        eol: "\n",
                    },
                    None => Line {
                        text: raw.to_owned(),
                        eol: "",
                    },
                },
            })
            .collect();
        let eol = lines
            .iter()
            .map(|l| l.eol)
            .find(|e| !e.is_empty())
            .unwrap_or("\n");
        IniDoc { bom, eol, lines }
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.lines
            .iter()
            .rev()
            .find_map(|l| entry(&l.text).filter(|(k, _)| *k == key).map(|(_, v)| v))
    }

    pub fn set(&mut self, key: &str, value: &str, section: &str) {
        let line = format!("{key} = {value}");
        if let Some(i) = self
            .lines
            .iter()
            .rposition(|l| entry(&l.text).is_some_and(|(k, _)| k == key))
        {
            self.lines[i].text = match inline_comment(&self.lines[i].text) {
                Some(comment) => format!("{line} {comment}"),
                None => line,
            };
            return;
        }
        let header = format!("[{section}]");
        match self.lines.iter().position(|l| l.text.trim() == header) {
            Some(start) => {
                let end = self.lines[start + 1..]
                    .iter()
                    .position(|l| l.text.trim().starts_with('['))
                    .map_or(self.lines.len(), |n| start + 1 + n);
                let after = (start + 1..end)
                    .rev()
                    .find(|&i| entry(&self.lines[i].text).is_some())
                    .unwrap_or(start);
                self.insert(after + 1, line);
            }
            None => {
                self.insert(self.lines.len(), String::new());
                self.insert(self.lines.len(), header);
                self.insert(self.lines.len(), line);
            }
        }
    }

    pub fn menu_set(&mut self, key: &str, value: &str) {
        let line = format!("{key} = {value}");
        match self.lines.iter().rposition(|l| menu_entry(&l.text, key)) {
            Some(i) => self.lines[i].text = line,
            None => self.insert(self.lines.len(), line),
        }
    }

    pub fn menu_remove(&mut self, key: &str) {
        self.lines.retain(|l| !menu_entry(&l.text, key));
    }

    pub fn text(&self) -> String {
        let mut text = String::new();
        if self.bom {
            text.push('\u{FEFF}');
        }
        for l in &self.lines {
            text.push_str(&l.text);
            text.push_str(l.eol);
        }
        text
    }

    fn insert(&mut self, at: usize, text: String) {
        if at == self.lines.len()
            && let Some(last) = self.lines.last_mut().filter(|l| l.eol.is_empty())
        {
            last.eol = self.eol;
        }
        self.lines.insert(
            at,
            Line {
                text,
                eol: self.eol,
            },
        );
    }
}

fn menu_entry(line: &str, key: &str) -> bool {
    line.split_once('=').is_some_and(|(k, _)| k.trim() == key)
}

fn entry(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    if t.is_empty() || t.starts_with([';', '#', '[']) {
        return None;
    }
    let (key, value) = t.split_once('=')?;
    let value = value.split([';', '#']).next().unwrap_or("");
    Some((key.trim(), value.trim()))
}

fn inline_comment(line: &str) -> Option<&str> {
    let (_, value) = line.split_once('=')?;
    let at = value.find([';', '#'])?;
    Some(value[at..].trim_end())
}

pub fn read_menu_style(text: &str) -> BTreeMap<String, String> {
    text.trim_start_matches('\u{FEFF}')
        .lines()
        .filter_map(|l| {
            let (k, v) = l.split_once('=')?;
            Some((k.trim().to_owned(), v.trim().to_owned()))
        })
        .filter(|(k, v)| !k.is_empty() && !v.is_empty())
        .collect()
}

pub fn section_of(key: &str) -> &'static str {
    match key {
        "pipeline_cache_dir" | "keep_graphics_pipelines" => "layer",
        _ => "picture",
    }
}

pub fn stage_atomic_write(path: &Path, text: &str) -> io::Result<PathBuf> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let (staged, mut file) = create_staging(path)?;
    let written = file
        .write_all(text.as_bytes())
        .and_then(|()| file.sync_all());
    drop(file);
    if let Err(err) = written {
        let _ = fs::remove_file(&staged);
        return Err(err);
    }
    Ok(staged)
}

pub fn commit_staged_write(staged: &Path, path: &Path) -> io::Result<()> {
    let result = fs::rename(staged, path);
    if result.is_err() {
        let _ = fs::remove_file(staged);
    }
    result
}

pub fn atomic_write(path: &Path, text: &str) -> io::Result<()> {
    let staged = stage_atomic_write(path, text)?;
    commit_staged_write(&staged, path)
}

fn create_staging(path: &Path) -> io::Result<(PathBuf, fs::File)> {
    static SEQ: AtomicU32 = AtomicU32::new(0);
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = path
        .file_name()
        .map_or_else(|| "ini".into(), |n| n.to_string_lossy().into_owned());
    for _ in 0..STAGING_ATTEMPTS {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let staged = parent.join(format!(".{name}.vesuvite-{}-{seq}.tmp", std::process::id()));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staged)
        {
            Ok(file) => return Ok((staged, file)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!("no free staging file beside {}", path.display()),
    ))
}

fn read_or_empty(path: &Path) -> io::Result<String> {
    match fs::read(path) {
        Ok(bytes) => Ok(String::from_utf8_lossy(&bytes).into_owned()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(String::new()),
        Err(e) => Err(e),
    }
}

fn choice_of<T: Copy>(raw: Option<&str>, table: &[(T, &str)]) -> Choice<T> {
    match raw.filter(|r| !r.is_empty() && !r.eq_ignore_ascii_case("default")) {
        None => Choice::Default,
        Some(r) => table
            .iter()
            .find(|(_, name)| name.eq_ignore_ascii_case(r))
            .map_or_else(|| Choice::Other(r.to_owned()), |(v, _)| Choice::Known(*v)),
    }
}

fn listed_choice(raw: Option<&str>, listed: &[&str]) -> Choice<String> {
    match raw.filter(|r| !r.is_empty() && !r.eq_ignore_ascii_case("default")) {
        None => Choice::Default,
        Some(r) => listed
            .iter()
            .find(|name| name.eq_ignore_ascii_case(r))
            .map_or_else(
                || Choice::Other(r.to_owned()),
                |n| Choice::Known((*n).to_owned()),
            ),
    }
}

fn budget_of(raw: Option<&str>) -> Choice<u32> {
    match raw.filter(|r| !r.is_empty() && !r.eq_ignore_ascii_case("default")) {
        None => Choice::Default,
        Some(r) => r
            .parse::<u32>()
            .ok()
            .filter(|n| (1..=BUDGET_MAX_MB).contains(n))
            .map_or_else(|| Choice::Other(r.to_owned()), Choice::Known),
    }
}

pub fn load(settings_ini: &Path, menu_style_ini: &Path) -> io::Result<PlayerSettings> {
    let doc = IniDoc::parse(&read_or_empty(settings_ini)?);
    let menu = read_menu_style(&read_or_empty(menu_style_ini)?);
    let menu_get = |key: &str| menu.get(key).map(String::as_str);
    Ok(PlayerSettings {
        console: choice_of(menu_get("console"), CONSOLES),
        frame_rate: choice_of(doc.get("frame_rate"), FRAME_CAPS),
        loading_fps_cap: choice_of(doc.get("loading_fps_cap"), LOADING_FPS_CAPS_DECODE),
        sync_interval: listed_choice(doc.get("sync_interval"), SYNC_INTERVALS),
        upscaler: choice_of(doc.get("upscaler"), UPSCALERS),
        upscaler_mode: choice_of(doc.get("upscaler_mode"), UPSCALER_MODES),
        upscaler_sharpening: listed_choice(doc.get("upscaler_sharpening"), UPSCALER_SHARPENINGS),
        scaling_mode: listed_choice(doc.get("scaling_mode"), SCALING_MODES),
        frame_generation: listed_choice(doc.get("frame_generation"), FRAME_GENERATIONS),
        frame_generator: listed_choice(doc.get("frame_generator"), FRAME_GENERATORS),
        fg_backend: listed_choice(menu_get("fg_backend"), FG_BACKENDS),
        mfg_unlocker: choice_of(menu_get("mfg_unlocker"), BOOL_01),
        reflex: listed_choice(doc.get("reflex"), REFLEX_MODES),
        texture_detail: listed_choice(doc.get("texture_detail"), TEXTURE_DETAILS),
        taa: listed_choice(doc.get("taa"), TAA_MODES),
        display_mode: choice_of(menu_get("display_mode"), DISPLAY_MODES),
        resolution: listed_choice(doc.get("resolution"), RESOLUTIONS),
        stretch: choice_of(menu_get("stretch"), BOOL_01),
        exposure: listed_choice(doc.get("exposure"), EXPOSURES),
        gamma: listed_choice(doc.get("gamma"), GAMMAS),
        motion_blur: listed_choice(doc.get("motion_blur"), SWITCH_CHOICES),
        motion_blur_limit: listed_choice(doc.get("motion_blur_limit"), MOTION_BLUR_LIMITS),
        motion_blur_scale: listed_choice(doc.get("motion_blur_scale"), MOTION_BLUR_SCALES),
        language: listed_choice(doc.get("language"), LANGUAGES),
        controls: listed_choice(menu_get("controls"), CONTROLS_MODES),
        prompts: listed_choice(menu_get("prompts"), PROMPT_STYLES),
        ds_triggers: listed_choice(menu_get("ds_triggers"), DS_TRIGGERS_MODES),
        first_person: listed_choice(doc.get("first_person"), SWITCH_CHOICES),
        hud: choice_of(menu_get("perf_overlay"), HUD_MODES),
        advisor: choice_of(menu_get("advisor"), BOOL_01),
        panel_corner: listed_choice(menu_get("panel_corner"), PANEL_CORNERS),
        panel_scale: listed_choice(menu_get("panel_scale"), PANEL_SCALES),
        panel_opacity: listed_choice(menu_get("panel_opacity"), PANEL_OPACITIES),
        panel_small_detail: choice_of(menu_get("panel_small_detail"), BOOL_01),
        hud_placement: listed_choice(doc.get("hud_placement"), HUD_PLACEMENTS),
        hud_scale: listed_choice(doc.get("hud_scale"), HUD_SCALES),
        nvapi_cvv: listed_choice(doc.get("nvapi_cvv"), SWITCH_CHOICES),
        keep_graphics_pipelines: listed_choice(doc.get("keep_graphics_pipelines"), SWITCH_CHOICES),
        pipeline_cache_dir: doc
            .get("pipeline_cache_dir")
            .filter(|v| !v.is_empty() && !v.eq_ignore_ascii_case("default"))
            .map(str::to_owned),
        card_budget_ini: budget_of(menu_get("card_budget")),
        stream_budget_ini: budget_of(menu_get("stream_budget")),
    })
}

type Change = Option<Option<String>>;

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn checked_text(key: &str, text: &str) -> io::Result<String> {
    if text.is_empty() || text != text.trim() || text.contains([';', '#', '\n', '\r']) {
        return Err(invalid(format!(
            "{key}: value {text:?} cannot be stored in an ini file"
        )));
    }
    Ok(text.to_owned())
}

fn choice_change<T: Copy + PartialEq>(
    key: &str,
    before: &Choice<T>,
    after: &Choice<T>,
    table: &[(T, &str)],
) -> io::Result<Change> {
    choice_change_with(key, before, after, |v| {
        table
            .iter()
            .find(|(t, _)| t == v)
            .map(|(_, s)| (*s).to_owned())
    })
}

fn choice_change_with<T: PartialEq>(
    key: &str,
    before: &Choice<T>,
    after: &Choice<T>,
    name: impl Fn(&T) -> Option<String>,
) -> io::Result<Change> {
    if before == after {
        return Ok(None);
    }
    Ok(Some(match after {
        Choice::Default => None,
        Choice::Known(v) => {
            Some(name(v).ok_or_else(|| invalid(format!("{key}: value has no ini spelling")))?)
        }
        Choice::Other(raw) => Some(checked_text(key, raw)?),
    }))
}

fn budget_change(key: &str, before: &Choice<u32>, after: &Choice<u32>) -> io::Result<Change> {
    if before == after {
        return Ok(None);
    }
    match after {
        Choice::Default => Ok(Some(None)),
        Choice::Known(n) if !(1..=BUDGET_MAX_MB).contains(n) => Err(invalid(format!(
            "{key}: {n} is outside 1..={BUDGET_MAX_MB}"
        ))),
        Choice::Known(n) => Ok(Some(Some(n.to_string()))),
        Choice::Other(raw) => Ok(Some(Some(checked_text(key, raw)?))),
    }
}

fn path_change(key: &str, before: Option<&str>, after: Option<&str>) -> io::Result<Change> {
    if before == after {
        return Ok(None);
    }
    after.map(|p| checked_text(key, p)).transpose().map(Some)
}

fn listed_name(value: &str, listed: &[&str]) -> Option<String> {
    listed
        .iter()
        .find(|n| **n == value)
        .map(|n| (*n).to_owned())
}

fn listed_change(
    key: &str,
    before: &Choice<String>,
    after: &Choice<String>,
    listed: &[&str],
) -> io::Result<Change> {
    choice_change_with(key, before, after, |v| listed_name(v, listed))
}

pub fn save(
    settings_ini: &Path,
    menu_style_ini: &Path,
    before: &PlayerSettings,
    after: &PlayerSettings,
) -> io::Result<usize> {
    let menu_changes = [
        (
            "console",
            choice_change("console", &before.console, &after.console, CONSOLES)?,
        ),
        (
            "fg_backend",
            listed_change("fg_backend", &before.fg_backend, &after.fg_backend, FG_BACKENDS)?,
        ),
        (
            "mfg_unlocker",
            choice_change(
                "mfg_unlocker",
                &before.mfg_unlocker,
                &after.mfg_unlocker,
                BOOL_01,
            )?,
        ),
        (
            "display_mode",
            choice_change(
                "display_mode",
                &before.display_mode,
                &after.display_mode,
                DISPLAY_MODES,
            )?,
        ),
        (
            "stretch",
            choice_change("stretch", &before.stretch, &after.stretch, BOOL_01)?,
        ),
        (
            "controls",
            listed_change("controls", &before.controls, &after.controls, CONTROLS_MODES)?,
        ),
        (
            "prompts",
            listed_change("prompts", &before.prompts, &after.prompts, PROMPT_STYLES)?,
        ),
        (
            "ds_triggers",
            listed_change(
                "ds_triggers",
                &before.ds_triggers,
                &after.ds_triggers,
                DS_TRIGGERS_MODES,
            )?,
        ),
        (
            "perf_overlay",
            choice_change("perf_overlay", &before.hud, &after.hud, HUD_MODES)?,
        ),
        (
            "advisor",
            choice_change("advisor", &before.advisor, &after.advisor, BOOL_01)?,
        ),
        (
            "panel_corner",
            listed_change(
                "panel_corner",
                &before.panel_corner,
                &after.panel_corner,
                PANEL_CORNERS,
            )?,
        ),
        (
            "panel_scale",
            listed_change(
                "panel_scale",
                &before.panel_scale,
                &after.panel_scale,
                PANEL_SCALES,
            )?,
        ),
        (
            "panel_opacity",
            listed_change(
                "panel_opacity",
                &before.panel_opacity,
                &after.panel_opacity,
                PANEL_OPACITIES,
            )?,
        ),
        (
            "panel_small_detail",
            choice_change(
                "panel_small_detail",
                &before.panel_small_detail,
                &after.panel_small_detail,
                BOOL_01,
            )?,
        ),
        (
            "card_budget",
            budget_change(
                "card_budget",
                &before.card_budget_ini,
                &after.card_budget_ini,
            )?,
        ),
        (
            "stream_budget",
            budget_change(
                "stream_budget",
                &before.stream_budget_ini,
                &after.stream_budget_ini,
            )?,
        ),
    ];
    let settings_changes = [
        (
            "language",
            listed_change("language", &before.language, &after.language, LANGUAGES)?,
        ),
        (
            "resolution",
            listed_change("resolution", &before.resolution, &after.resolution, RESOLUTIONS)?,
        ),
        (
            "frame_rate",
            choice_change(
                "frame_rate",
                &before.frame_rate,
                &after.frame_rate,
                FRAME_CAPS,
            )?,
        ),
        (
            "loading_fps_cap",
            choice_change(
                "loading_fps_cap",
                &before.loading_fps_cap,
                &after.loading_fps_cap,
                LOADING_FPS_CAPS,
            )?,
        ),
        (
            "sync_interval",
            listed_change(
                "sync_interval",
                &before.sync_interval,
                &after.sync_interval,
                SYNC_INTERVALS,
            )?,
        ),
        (
            "upscaler",
            choice_change("upscaler", &before.upscaler, &after.upscaler, UPSCALERS)?,
        ),
        (
            "upscaler_mode",
            choice_change(
                "upscaler_mode",
                &before.upscaler_mode,
                &after.upscaler_mode,
                UPSCALER_MODES,
            )?,
        ),
        (
            "upscaler_sharpening",
            listed_change(
                "upscaler_sharpening",
                &before.upscaler_sharpening,
                &after.upscaler_sharpening,
                UPSCALER_SHARPENINGS,
            )?,
        ),
        (
            "scaling_mode",
            listed_change(
                "scaling_mode",
                &before.scaling_mode,
                &after.scaling_mode,
                SCALING_MODES,
            )?,
        ),
        (
            "frame_generation",
            listed_change(
                "frame_generation",
                &before.frame_generation,
                &after.frame_generation,
                FRAME_GENERATIONS,
            )?,
        ),
        (
            "frame_generator",
            listed_change(
                "frame_generator",
                &before.frame_generator,
                &after.frame_generator,
                FRAME_GENERATORS,
            )?,
        ),
        (
            "reflex",
            listed_change("reflex", &before.reflex, &after.reflex, REFLEX_MODES)?,
        ),
        (
            "texture_detail",
            listed_change(
                "texture_detail",
                &before.texture_detail,
                &after.texture_detail,
                TEXTURE_DETAILS,
            )?,
        ),
        (
            "taa",
            listed_change("taa", &before.taa, &after.taa, TAA_MODES)?,
        ),
        (
            "exposure",
            listed_change("exposure", &before.exposure, &after.exposure, EXPOSURES)?,
        ),
        (
            "gamma",
            listed_change("gamma", &before.gamma, &after.gamma, GAMMAS)?,
        ),
        (
            "motion_blur",
            listed_change(
                "motion_blur",
                &before.motion_blur,
                &after.motion_blur,
                SWITCH_CHOICES,
            )?,
        ),
        (
            "motion_blur_limit",
            listed_change(
                "motion_blur_limit",
                &before.motion_blur_limit,
                &after.motion_blur_limit,
                MOTION_BLUR_LIMITS,
            )?,
        ),
        (
            "motion_blur_scale",
            listed_change(
                "motion_blur_scale",
                &before.motion_blur_scale,
                &after.motion_blur_scale,
                MOTION_BLUR_SCALES,
            )?,
        ),
        (
            "first_person",
            listed_change(
                "first_person",
                &before.first_person,
                &after.first_person,
                SWITCH_CHOICES,
            )?,
        ),
        (
            "hud_placement",
            listed_change(
                "hud_placement",
                &before.hud_placement,
                &after.hud_placement,
                HUD_PLACEMENTS,
            )?,
        ),
        (
            "hud_scale",
            listed_change("hud_scale", &before.hud_scale, &after.hud_scale, HUD_SCALES)?,
        ),
        (
            "nvapi_cvv",
            listed_change(
                "nvapi_cvv",
                &before.nvapi_cvv,
                &after.nvapi_cvv,
                SWITCH_CHOICES,
            )?,
        ),
        (
            "keep_graphics_pipelines",
            listed_change(
                "keep_graphics_pipelines",
                &before.keep_graphics_pipelines,
                &after.keep_graphics_pipelines,
                SWITCH_CHOICES,
            )?,
        ),
        (
            "pipeline_cache_dir",
            path_change(
                "pipeline_cache_dir",
                before.pipeline_cache_dir.as_deref(),
                after.pipeline_cache_dir.as_deref(),
            )?,
        ),
    ];

    let mut written = 0;
    let settings_changed: Vec<_> = settings_changes
        .iter()
        .filter_map(|(k, c)| c.as_ref().map(|c| (*k, c)))
        .collect();
    if !settings_changed.is_empty() {
        let mut doc = IniDoc::parse(&read_or_empty(settings_ini)?);
        for (key, value) in &settings_changed {
            doc.set(key, value.as_deref().unwrap_or("default"), section_of(key));
        }
        atomic_write(settings_ini, &doc.text())?;
        written += settings_changed.len();
    }

    let menu_changed: Vec<_> = menu_changes
        .iter()
        .filter_map(|(k, c)| c.as_ref().map(|c| (*k, c)))
        .collect();
    if !menu_changed.is_empty() {
        let mut doc = IniDoc::parse(&read_or_empty(menu_style_ini)?);
        for (key, value) in &menu_changed {
            match value {
                Some(v) => doc.menu_set(key, v),
                None => doc.menu_remove(key),
            }
        }
        atomic_write(menu_style_ini, &doc.text())?;
        written += menu_changed.len();
    }
    Ok(written)
}

pub const FRAME_CAPS: &[(FrameCap, &str)] = &[
    (FrameCap::Zero, "0"),
    (FrameCap::Fps30, "30"),
    (FrameCap::Fps40, "40"),
    (FrameCap::Fps60, "60"),
];

pub const LOADING_FPS_CAPS: &[(LoadingFpsCap, &str)] = &[
    (LoadingFpsCap::Off, "off"),
    (LoadingFpsCap::Fps30, "30"),
    (LoadingFpsCap::Fps60, "60"),
    (LoadingFpsCap::Fps120, "120"),
];

pub const SYNC_INTERVALS: &[&str] = &["1", "2", "3", "4"];

pub const UPSCALERS: &[(Upscaler, &str)] = &[
    (Upscaler::Off, "off"),
    (Upscaler::Dlss, "dlss"),
    (Upscaler::Fsr, "fsr"),
    (Upscaler::DittoSr, "dittosr"),
];

pub const UPSCALER_MODES: &[(UpscalerMode, &str)] = &[
    (UpscalerMode::Native, "native"),
    (UpscalerMode::UltraQuality, "ultra quality"),
    (UpscalerMode::Quality, "quality"),
    (UpscalerMode::Balanced, "balanced"),
    (UpscalerMode::Performance, "performance"),
    (UpscalerMode::UltraPerformance, "ultra performance"),
];

pub const UPSCALER_SHARPENINGS: &[&str] = &[
    "off", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1",
];

pub const SCALING_MODES: &[&str] = &[
    "1/1", "1/2", "2/3", "3/4", "4/5", "5/6", "7/8", "9/10", "11/12", "14/15", "29/30",
];

pub const FRAME_GENERATIONS: &[&str] = &["off", "2x", "3x", "4x", "5x", "6x"];

pub const FRAME_GENERATORS: &[&str] = &["dlss", "fsr", "mvfg", "ditto"];

pub const REFLEX_MODES: &[&str] = &["off", "on", "boost"];

pub const TEXTURE_DETAILS: &[&str] = &["full", "1 level down", "2 levels down"];

pub const TAA_MODES: &[&str] = &["0", "1", "2"];

pub const EXPOSURES: &[&str] = &[
    "-2.0", "-1.5", "-1.0", "-0.75", "-0.5", "-0.25", "0.0", "+0.25", "+0.5", "+0.75", "+1.0",
    "+1.5", "+2.0",
];

pub const GAMMAS: &[&str] = &[
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16",
    "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30",
];

pub const SWITCH_CHOICES: &[&str] = &["off", "on"];

pub const MOTION_BLUR_LIMITS: &[&str] = &["4", "8", "12", "16", "24", "32"];

pub const MOTION_BLUR_SCALES: &[&str] = &["0.25", "0.5", "0.75", "1", "1.5", "2"];

pub const HUD_PLACEMENTS: &[&str] = &["centered", "screen edges"];

pub const HUD_SCALES: &[&str] = &["50%", "75%", "100%", "125%", "150%"];

pub const FG_BACKENDS: &[&str] = &["ngx", "streamline"];

pub const CONTROLS_MODES: &[&str] = &["auto", "mnk", "pad"];

pub const PROMPT_STYLES: &[&str] = &["auto", "xbox", "playstation", "keys"];

pub const DS_TRIGGERS_MODES: &[&str] = &["auto", "1", "0"];

pub const PANEL_CORNERS: &[&str] = &["top-left", "top-right", "bottom-left", "bottom-right"];

pub const PANEL_SCALES: &[&str] = &[
    "50", "60", "70", "80", "90", "100", "110", "120", "130", "140", "150",
];

pub const PANEL_OPACITIES: &[&str] = &["0", "25", "50", "75", "100"];

pub const RESOLUTIONS: &[&str] = &[
    "3840x2160",
    "5120x1440",
    "3440x1440",
    "2560x1440",
    "1920x1080",
    "1664x936",
    "1280x720",
];

pub const LANGUAGES: &[&str] = &[
    "en", "de", "fr", "pl", "tr", "zh-CN", "zh-TW", "es", "pt-BR", "ru",
];

pub const PICTURE_TIMING_BADGES: &[(&str, TimingBadge)] = &[
    ("language", TimingBadge::LiveInGame),
    ("resolution", TimingBadge::NextLaunch),
    ("frame_rate", TimingBadge::LiveInGame),
    ("loading_fps_cap", TimingBadge::LiveInGame),
    ("upscaler", TimingBadge::FrameReset),
    ("upscaler_mode", TimingBadge::FrameReset),
    ("upscaler_sharpening", TimingBadge::LiveInGame),
    ("hud_placement", TimingBadge::LiveInGame),
    ("hud_scale", TimingBadge::LiveInGame),
    ("exposure", TimingBadge::LiveInGame),
    ("frame_generation", TimingBadge::LiveInGame),
    ("frame_generator", TimingBadge::LiveInGame),
    ("reflex", TimingBadge::LiveInGame),
    ("texture_detail", TimingBadge::LiveInGame),
    ("nvapi_cvv", TimingBadge::NextLaunch),
    ("first_person", TimingBadge::LiveInGame),
    ("scaling_mode", TimingBadge::FrameReset),
    ("taa", TimingBadge::FrameReset),
    ("motion_blur", TimingBadge::FrameReset),
    ("motion_blur_limit", TimingBadge::LiveInGame),
    ("motion_blur_scale", TimingBadge::LiveInGame),
    ("gamma", TimingBadge::LiveInGame),
    ("sync_interval", TimingBadge::FrameReset),
];

#[cfg(test)]
mod tests {
    use super::*;

    struct Temp(std::path::PathBuf);

    impl Temp {
        fn new(name: &str) -> Temp {
            let dir =
                std::env::temp_dir().join(format!("vesuvite-test-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Temp(dir)
        }

        fn settings(&self) -> std::path::PathBuf {
            self.0.join("1A2B3C4D").join("settings.ini")
        }

        fn menu(&self) -> std::path::PathBuf {
            self.0.join("1A2B3C4D").join("menu_style.ini")
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    const SAMPLE: &str = "; my settings\n\n[picture]\nresolution = 1920x1080 ; mine\nlanguage=de\nunknown_key = keep me # note\n\n[layer]\n# cache\npipeline_cache_dir = default\nkeep_graphics_pipelines = 1\n\n[custom]\nfoo =  bar baz  \n";

    #[test]
    fn get_last_line_wins_and_ignores_sections() {
        let doc = IniDoc::parse("[a]\nk = 1\n[b]\nk = 2 ; c\n; k = 9\n#k = 8\nother = x\n");
        assert_eq!(doc.get("k"), Some("2"));
        assert_eq!(doc.get("other"), Some("x"));
        assert_eq!(doc.get("missing"), None);
        assert_eq!(doc.get("[a]"), None);
    }

    #[test]
    fn set_replaces_last_keeps_inline_comment() {
        let mut doc = IniDoc::parse("k = 1\nk = 2 ; keep\nm = 3 # hash\n");
        doc.set("k", "9", "picture");
        doc.set("m", "4", "picture");
        assert_eq!(doc.text(), "k = 1\nk = 9 ; keep\nm = 4 # hash\n");
        assert_eq!(doc.get("k"), Some("9"));
    }

    #[test]
    fn set_appends_to_section_end_and_creates_section() {
        let mut doc = IniDoc::parse("[picture]\na = 1\n\n; tail\n[layer]\nb = 2\n");
        doc.set("c", "3", "picture");
        doc.set("d", "4", "layer");
        doc.set("e", "5", "extra");
        assert_eq!(
            doc.text(),
            "[picture]\na = 1\nc = 3\n\n; tail\n[layer]\nb = 2\nd = 4\n\n[extra]\ne = 5\n"
        );
        let mut empty = IniDoc::parse("[picture]\n[layer]\n");
        empty.set("x", "1", "picture");
        assert_eq!(empty.text(), "[picture]\nx = 1\n[layer]\n");
        let mut blank = IniDoc::parse("");
        blank.set("x", "1", "picture");
        assert_eq!(blank.text(), "\n[picture]\nx = 1\n");
    }

    #[test]
    fn bom_is_ignored_for_reads_and_kept_on_write() {
        let doc = IniDoc::parse("\u{FEFF}resolution = 1280x720\n");
        assert_eq!(doc.get("resolution"), Some("1280x720"));
        assert_eq!(doc.text(), "\u{FEFF}resolution = 1280x720\n");
        assert_eq!(
            read_menu_style("\u{FEFF}console = series-s")
                .get("console")
                .map(String::as_str),
            Some("series-s")
        );
    }

    #[test]
    fn untouched_file_round_trips_byte_identical() {
        assert_eq!(IniDoc::parse(SAMPLE).text(), SAMPLE);
        let odd = "  [x]  \n\tk\t=\tv ;c\n=\nnoequals\n\n\n";
        assert_eq!(IniDoc::parse(odd).text(), odd);
    }

    #[test]
    fn menu_style_read_skips_empty_and_last_wins() {
        let map = read_menu_style(
            "zeta = 1\nalpha = two words\nempty =\n = nokey\nnoequals\nalpha = last\n",
        );
        let pairs: Vec<_> = map.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        assert_eq!(pairs, [("alpha", "last"), ("zeta", "1")]);
    }

    #[test]
    fn menu_set_and_remove_keep_other_lines() {
        let mut doc = IniDoc::parse("# note\nconsole = a\nkeep = x ; y\nconsole = b\ngone = 1\n");
        doc.menu_set("console", "series-s");
        doc.menu_set("added", "2");
        doc.menu_remove("gone");
        assert_eq!(
            doc.text(),
            "# note\nconsole = a\nkeep = x ; y\nconsole = series-s\nadded = 2\n"
        );
        doc.menu_remove("console");
        assert_eq!(doc.text(), "# note\nkeep = x ; y\nadded = 2\n");
    }

    #[test]
    fn menu_style_save_preserves_comments_unknown_keys_bom_and_crlf() {
        let t = Temp::new("menukeep");
        fs::create_dir_all(t.menu().parent().unwrap()).unwrap();
        let original = "\u{FEFF}# my style\r\nstyle = new\r\n\r\nconsole = series-x\r\nfuture_key = 1 ; mine\r\n";
        fs::write(t.menu(), original).unwrap();
        let before = load(&t.settings(), &t.menu()).unwrap();
        let after = PlayerSettings {
            console: Choice::Known(ConsoleProfile::SeriesS),
            ..before.clone()
        };
        assert_eq!(save(&t.settings(), &t.menu(), &before, &after).unwrap(), 1);
        assert_eq!(
            fs::read_to_string(t.menu()).unwrap(),
            original.replace("series-x", "series-s")
        );
        let hud = PlayerSettings {
            hud: Choice::Known(HudMode::Compact),
            ..after.clone()
        };
        save(&t.settings(), &t.menu(), &after, &hud).unwrap();
        assert_eq!(
            fs::read_to_string(t.menu()).unwrap(),
            "\u{FEFF}# my style\r\nstyle = new\r\n\r\nconsole = series-s\r\nfuture_key = 1 ; mine\r\nperf_overlay = mini\r\n"
        );
    }

    #[test]
    fn settings_save_preserves_bom_and_crlf_on_unrelated_edit() {
        let t = Temp::new("settingskeep");
        fs::create_dir_all(t.settings().parent().unwrap()).unwrap();
        let original = "\u{FEFF}; mine\r\n[picture]\r\nresolution = 1920x1080 ; keep\r\nunknown = 1\r\n[layer]\r\nkeep_graphics_pipelines = 1\r\n";
        fs::write(t.settings(), original).unwrap();
        let before = load(&t.settings(), &t.menu()).unwrap();
        let after = PlayerSettings {
            upscaler: Choice::Known(Upscaler::Fsr),
            ..before.clone()
        };
        assert_eq!(save(&t.settings(), &t.menu(), &before, &after).unwrap(), 1);
        assert_eq!(
            fs::read_to_string(t.settings()).unwrap(),
            "\u{FEFF}; mine\r\n[picture]\r\nresolution = 1920x1080 ; keep\r\nunknown = 1\r\nupscaler = fsr\r\n[layer]\r\nkeep_graphics_pipelines = 1\r\n"
        );
    }

    #[test]
    fn mixed_line_endings_and_missing_final_newline_round_trip() {
        let text = "\u{FEFF}a = 1\r\nb = 2\nc = 3";
        assert_eq!(IniDoc::parse(text).text(), text);
        let mut doc = IniDoc::parse(text);
        doc.set("d", "4", "picture");
        assert_eq!(
            doc.text(),
            "\u{FEFF}a = 1\r\nb = 2\nc = 3\r\n\r\n[picture]\r\nd = 4\r\n"
        );
    }

    #[test]
    fn atomic_write_leaves_no_staging_file() {
        let t = Temp::new("atomic");
        let path = t.settings();
        atomic_write(&path, "one\n").unwrap();
        atomic_write(&path, "two\n").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "two\n");
        let names: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, ["settings.ini"]);
    }

    #[test]
    fn staging_names_are_exclusive_and_hidden() {
        let t = Temp::new("staging");
        let path = t.settings();
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let (a, _fa) = create_staging(&path).unwrap();
        let (b, _fb) = create_staging(&path).unwrap();
        assert_ne!(a, b);
        assert!(
            a.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(".settings.ini.vesuvite-")
        );
        assert_eq!(a.parent(), path.parent());
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_ignores_a_planted_ini_new_symlink() {
        let t = Temp::new("symlinkstage");
        let path = t.settings();
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let victim = t.0.join("victim.txt");
        fs::write(&victim, "precious").unwrap();
        let planted = path.with_extension("ini.new");
        std::os::unix::fs::symlink(&victim, &planted).unwrap();
        atomic_write(&path, "fresh\n").unwrap();
        assert_eq!(fs::read_to_string(&victim).unwrap(), "precious");
        assert_eq!(fs::read_to_string(&path).unwrap(), "fresh\n");
        assert!(
            fs::symlink_metadata(&planted)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    #[test]
    fn load_maps_known_default_and_other() {
        let t = Temp::new("load");
        fs::create_dir_all(t.settings().parent().unwrap()).unwrap();
        fs::write(
            t.settings(),
            "[picture]\nlanguage = ZH-cn\nresolution = 4000x3000\nframe_rate = 60\nupscaler = Default\nupscaler_mode = ultra quality\n[layer]\npipeline_cache_dir = D:\\cache dir ; mine\n",
        )
        .unwrap();
        fs::write(
            t.menu(),
            "console = series-s\nperf_overlay = medium\ndisplay_mode = Borderless\ncard_budget = 8192\nstream_budget = 4096\n",
        )
        .unwrap();
        let s = load(&t.settings(), &t.menu()).unwrap();
        assert_eq!(s.console, Choice::Known(ConsoleProfile::SeriesS));
        assert_eq!(s.hud, Choice::Known(HudMode::Detailed));
        assert_eq!(s.display_mode, Choice::Known(DisplayMode::Borderless));
        assert_eq!(s.card_budget_ini, Choice::Known(8192));
        assert_eq!(s.stream_budget_ini, Choice::Known(4096));
        assert_eq!(s.language, Choice::Known("zh-CN".to_owned()));
        assert_eq!(s.resolution, Choice::Other("4000x3000".to_owned()));
        assert_eq!(s.frame_rate, Choice::Known(FrameCap::Fps60));
        assert_eq!(s.upscaler, Choice::Default);
        assert_eq!(s.upscaler_mode, Choice::Known(UpscalerMode::UltraQuality));
        assert_eq!(s.pipeline_cache_dir.as_deref(), Some("D:\\cache dir"));
    }

    #[test]
    fn missing_files_load_as_defaults() {
        let t = Temp::new("missing");
        assert_eq!(
            load(&t.settings(), &t.menu()).unwrap(),
            PlayerSettings::default()
        );
    }

    #[test]
    fn save_writes_only_changed_keys() {
        let t = Temp::new("savechanged");
        let before = PlayerSettings::default();
        let after = PlayerSettings {
            console: Choice::Known(ConsoleProfile::SeriesS),
            hud: Choice::Known(HudMode::Compact),
            card_budget_ini: Choice::Known(6144),
            resolution: Choice::Known("2560x1440".to_owned()),
            upscaler: Choice::Known(Upscaler::Dlss),
            pipeline_cache_dir: Some("/mnt/fast/pso".to_owned()),
            ..PlayerSettings::default()
        };
        let n = save(&t.settings(), &t.menu(), &before, &after).unwrap();
        assert_eq!(n, 6);
        assert_eq!(
            fs::read_to_string(t.settings()).unwrap(),
            "\n[picture]\nresolution = 2560x1440\nupscaler = dlss\n\n[layer]\npipeline_cache_dir = /mnt/fast/pso\n"
        );
        assert_eq!(
            fs::read_to_string(t.menu()).unwrap(),
            "console = series-s\nperf_overlay = mini\ncard_budget = 6144\n"
        );
        assert_eq!(load(&t.settings(), &t.menu()).unwrap(), after);
        assert_eq!(save(&t.settings(), &t.menu(), &after, &after).unwrap(), 0);
    }

    #[test]
    fn save_never_rewrites_untouched_other_values() {
        let t = Temp::new("saveother");
        fs::create_dir_all(t.settings().parent().unwrap()).unwrap();
        fs::write(t.settings(), SAMPLE).unwrap();
        fs::write(t.menu(), "console = handheld\nstyle = new\n").unwrap();
        let before = load(&t.settings(), &t.menu()).unwrap();
        assert_eq!(before.console, Choice::Other("handheld".to_owned()));
        let mut after = before.clone();
        after.frame_rate = Choice::Known(FrameCap::Fps40);
        assert_eq!(save(&t.settings(), &t.menu(), &before, &after).unwrap(), 1);
        let text = fs::read_to_string(t.settings()).unwrap();
        assert_eq!(
            text,
            SAMPLE.replace("# note\n", "# note\nframe_rate = 40\n")
        );
        assert_eq!(
            fs::read_to_string(t.menu()).unwrap(),
            "console = handheld\nstyle = new\n"
        );
        let mut changed = load(&t.settings(), &t.menu()).unwrap();
        changed.language = Choice::Known("fr".to_owned());
        assert_eq!(save(&t.settings(), &t.menu(), &after, &changed).unwrap(), 1);
        let text = fs::read_to_string(t.settings()).unwrap();
        assert!(text.contains("unknown_key = keep me # note\n"));
        assert!(text.contains("resolution = 1920x1080 ; mine\n"));
        assert!(text.contains("language = fr\n"));
    }

    #[test]
    fn default_removes_menu_key_and_writes_default_in_ini() {
        let t = Temp::new("savedefault");
        fs::create_dir_all(t.settings().parent().unwrap()).unwrap();
        fs::write(t.settings(), "[picture]\nupscaler = fsr ; why\n").unwrap();
        fs::write(
            t.menu(),
            "console = series-s\ncard_budget = 4096\nstyle = new\n",
        )
        .unwrap();
        let before = load(&t.settings(), &t.menu()).unwrap();
        let after = PlayerSettings {
            upscaler: Choice::Default,
            console: Choice::Default,
            card_budget_ini: Choice::Default,
            ..before.clone()
        };
        assert_eq!(save(&t.settings(), &t.menu(), &before, &after).unwrap(), 3);
        assert_eq!(
            fs::read_to_string(t.settings()).unwrap(),
            "[picture]\nupscaler = default ; why\n"
        );
        assert_eq!(fs::read_to_string(t.menu()).unwrap(), "style = new\n");
    }

    #[test]
    fn budget_out_of_range_reads_as_other_and_resets_cleanly() {
        let t = Temp::new("budget");
        fs::create_dir_all(t.menu().parent().unwrap()).unwrap();
        for (raw, want) in [
            ("default", Choice::Default),
            ("0", Choice::Other("0".to_owned())),
            ("1", Choice::Known(1)),
            ("1048576", Choice::Known(1_048_576)),
            ("1048577", Choice::Other("1048577".to_owned())),
            ("-5", Choice::Other("-5".to_owned())),
            ("abc", Choice::Other("abc".to_owned())),
        ] {
            fs::write(
                t.menu(),
                format!("card_budget = {raw}\nstream_budget = {raw}\n"),
            )
            .unwrap();
            let s = load(&t.settings(), &t.menu()).unwrap();
            assert_eq!(s.card_budget_ini, want, "{raw}");
            assert_eq!(s.stream_budget_ini, want, "{raw}");
        }
        fs::write(
            t.menu(),
            "card_budget = bogus\nstream_budget = 0\nstyle = new\n",
        )
        .unwrap();
        let before = load(&t.settings(), &t.menu()).unwrap();
        assert_eq!(before.card_budget_ini, Choice::Other("bogus".to_owned()));
        assert_eq!(before.stream_budget_ini, Choice::Other("0".to_owned()));

        let mut untouched = before.clone();
        untouched.console = Choice::Known(ConsoleProfile::SeriesS);
        assert_eq!(
            save(&t.settings(), &t.menu(), &before, &untouched).unwrap(),
            1
        );
        let kept = fs::read_to_string(t.menu()).unwrap();
        assert!(kept.contains("card_budget = bogus\n"));
        assert!(kept.contains("stream_budget = 0\n"));

        let mut reset = untouched.clone();
        reset.card_budget_ini = Choice::Default;
        reset.stream_budget_ini = Choice::Default;
        assert_eq!(
            save(&t.settings(), &t.menu(), &untouched, &reset).unwrap(),
            2
        );
        let cleaned = fs::read_to_string(t.menu()).unwrap();
        assert!(!cleaned.contains("card_budget"));
        assert!(!cleaned.contains("stream_budget"));
        assert!(cleaned.contains("style = new\n"));

        let ok = PlayerSettings::default();
        let bad = PlayerSettings {
            card_budget_ini: Choice::Known(0),
            ..PlayerSettings::default()
        };
        let err = save(&t.settings(), &t.menu(), &ok, &bad).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn unsafe_values_are_rejected_before_any_write() {
        let t = Temp::new("reject");
        let before = PlayerSettings::default();
        for bad in ["/a;b", "/a#b", "/a\nb", " /a", ""] {
            let after = PlayerSettings {
                console: Choice::Known(ConsoleProfile::SeriesS),
                pipeline_cache_dir: Some(bad.to_owned()),
                ..PlayerSettings::default()
            };
            let err = save(&t.settings(), &t.menu(), &before, &after).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "{bad:?}");
        }
        assert!(!t.settings().exists());
        assert!(!t.menu().exists());
    }

    #[test]
    fn choice_tables_match_engine() {
        let engine = |key: &str| -> Vec<&'static str> {
            vesuvite_game::settings::SETTINGS
                .iter()
                .find(|s| s.key == key)
                .unwrap_or_else(|| panic!("engine has no {key}"))
                .choices
                .iter()
                .map(|c| c.text)
                .collect()
        };
        fn names<T>(table: &[(T, &'static str)]) -> Vec<&'static str> {
            table.iter().map(|(_, n)| *n).collect()
        }
        let expected_tables: Vec<(&str, Vec<&'static str>)> = vec![
            ("language", LANGUAGES.to_vec()),
            ("resolution", RESOLUTIONS.to_vec()),
            ("frame_rate", names(FRAME_CAPS)),
            ("loading_fps_cap", names(LOADING_FPS_CAPS)),
            ("upscaler", names(UPSCALERS)),
            ("upscaler_mode", names(UPSCALER_MODES)),
            ("upscaler_sharpening", UPSCALER_SHARPENINGS.to_vec()),
            ("hud_placement", HUD_PLACEMENTS.to_vec()),
            ("hud_scale", HUD_SCALES.to_vec()),
            ("exposure", EXPOSURES.to_vec()),
            ("frame_generation", FRAME_GENERATIONS.to_vec()),
            ("frame_generator", FRAME_GENERATORS.to_vec()),
            ("reflex", REFLEX_MODES.to_vec()),
            ("texture_detail", TEXTURE_DETAILS.to_vec()),
            ("nvapi_cvv", SWITCH_CHOICES.to_vec()),
            ("first_person", SWITCH_CHOICES.to_vec()),
            ("scaling_mode", SCALING_MODES.to_vec()),
            ("taa", TAA_MODES.to_vec()),
            ("motion_blur", SWITCH_CHOICES.to_vec()),
            ("motion_blur_limit", MOTION_BLUR_LIMITS.to_vec()),
            ("motion_blur_scale", MOTION_BLUR_SCALES.to_vec()),
            ("gamma", GAMMAS.to_vec()),
            ("sync_interval", SYNC_INTERVALS.to_vec()),
        ];
        let picture_keys: Vec<&'static str> = vesuvite_game::settings::SETTINGS
            .iter()
            .filter(|s| s.page == vesuvite_game::settings::Page::Picture)
            .map(|s| s.key)
            .collect();
        assert_eq!(picture_keys.len(), 23);
        let checked_keys: Vec<&str> = expected_tables.iter().map(|(k, _)| *k).collect();
        assert_eq!(checked_keys, picture_keys);
        for (key, launcher_choices) in expected_tables {
            assert_eq!(launcher_choices, engine(key), "choice mismatch for {key}");
        }
    }

    #[test]
    fn timing_badges_match_engine_when() {
        let picture: Vec<_> = vesuvite_game::settings::SETTINGS
            .iter()
            .filter(|s| s.page == vesuvite_game::settings::Page::Picture)
            .collect();
        assert_eq!(picture.len(), 23);
        assert_eq!(PICTURE_TIMING_BADGES.len(), picture.len());
        let mut seen = std::collections::BTreeSet::new();
        for &(key, _) in PICTURE_TIMING_BADGES {
            assert!(seen.insert(key), "duplicate timing badge key {key}");
        }
        for s in picture {
            let expected = match s.when {
                vesuvite_game::settings::When::Now => TimingBadge::LiveInGame,
                vesuvite_game::settings::When::Reset => TimingBadge::FrameReset,
                vesuvite_game::settings::When::Start(_) => TimingBadge::NextLaunch,
            };
            let actual = PICTURE_TIMING_BADGES
                .iter()
                .find(|(k, _)| *k == s.key)
                .map(|(_, b)| *b)
                .unwrap_or_else(|| panic!("missing timing badge for {}", s.key));
            assert_eq!(actual, expected, "timing badge mismatch for {}", s.key);
        }
        assert_eq!(
            PICTURE_TIMING_BADGES
                .iter()
                .find(|(k, _)| *k == "sync_interval")
                .map(|(_, b)| *b),
            Some(TimingBadge::FrameReset)
        );
        assert_eq!(
            PICTURE_TIMING_BADGES
                .iter()
                .find(|(k, _)| *k == "loading_fps_cap")
                .map(|(_, b)| *b),
            Some(TimingBadge::LiveInGame)
        );
    }

    #[test]
    fn loading_fps_cap_decodes_off_and_zero_preserves_untouched_zero_and_writes_off() {
        let t = Temp::new("loadingcap");
        fs::create_dir_all(t.settings().parent().unwrap()).unwrap();
        fs::write(t.settings(), "[picture]\nloading_fps_cap = 0\n").unwrap();
        let before = load(&t.settings(), &t.menu()).unwrap();
        assert_eq!(before.loading_fps_cap, Choice::Known(LoadingFpsCap::Off));

        let mut unrelated = before.clone();
        unrelated.frame_rate = Choice::Known(FrameCap::Fps60);
        assert_eq!(save(&t.settings(), &t.menu(), &before, &unrelated).unwrap(), 1);
        let text = fs::read_to_string(t.settings()).unwrap();
        assert!(text.contains("loading_fps_cap = 0\n"), "got {text:?}");

        let mut edited = unrelated.clone();
        edited.loading_fps_cap = Choice::Known(LoadingFpsCap::Fps120);
        assert_eq!(save(&t.settings(), &t.menu(), &unrelated, &edited).unwrap(), 1);
        assert_eq!(
            load(&t.settings(), &t.menu()).unwrap().loading_fps_cap,
            Choice::Known(LoadingFpsCap::Fps120)
        );

        let mut back_to_off = edited.clone();
        back_to_off.loading_fps_cap = Choice::Known(LoadingFpsCap::Off);
        assert_eq!(save(&t.settings(), &t.menu(), &edited, &back_to_off).unwrap(), 1);
        let final_text = fs::read_to_string(t.settings()).unwrap();
        assert!(final_text.contains("loading_fps_cap = off\n"), "got {final_text:?}");

        fs::write(t.settings(), "[picture]\nloading_fps_cap = OFF\n").unwrap();
        assert_eq!(
            load(&t.settings(), &t.menu()).unwrap().loading_fps_cap,
            Choice::Known(LoadingFpsCap::Off)
        );
        fs::write(t.settings(), "[picture]\nloading_fps_cap = 45\n").unwrap();
        assert_eq!(
            load(&t.settings(), &t.menu()).unwrap().loading_fps_cap,
            Choice::Other("45".to_owned())
        );
    }

    #[test]
    fn expanded_picture_layer_and_menu_settings_round_trip() {
        let t = Temp::new("expandedrt");
        let before = PlayerSettings::default();
        let after = PlayerSettings {
            console: Choice::Known(ConsoleProfile::SeriesS),
            frame_rate: Choice::Known(FrameCap::Fps60),
            loading_fps_cap: Choice::Known(LoadingFpsCap::Fps30),
            sync_interval: Choice::Known("2".to_owned()),
            upscaler: Choice::Known(Upscaler::Fsr),
            upscaler_mode: Choice::Known(UpscalerMode::Balanced),
            upscaler_sharpening: Choice::Known("0.4".to_owned()),
            scaling_mode: Choice::Known("3/4".to_owned()),
            frame_generation: Choice::Known("3x".to_owned()),
            frame_generator: Choice::Known("mvfg".to_owned()),
            fg_backend: Choice::Known("streamline".to_owned()),
            mfg_unlocker: Choice::Known(true),
            reflex: Choice::Known("boost".to_owned()),
            texture_detail: Choice::Known("1 level down".to_owned()),
            taa: Choice::Known("2".to_owned()),
            display_mode: Choice::Known(DisplayMode::Borderless),
            resolution: Choice::Known("2560x1440".to_owned()),
            stretch: Choice::Known(true),
            exposure: Choice::Known("+0.5".to_owned()),
            gamma: Choice::Known("18".to_owned()),
            motion_blur: Choice::Known("off".to_owned()),
            motion_blur_limit: Choice::Known("24".to_owned()),
            motion_blur_scale: Choice::Known("0.5".to_owned()),
            language: Choice::Known("tr".to_owned()),
            controls: Choice::Known("mnk".to_owned()),
            prompts: Choice::Known("playstation".to_owned()),
            ds_triggers: Choice::Known("0".to_owned()),
            first_person: Choice::Known("on".to_owned()),
            hud: Choice::Known(HudMode::Detailed),
            advisor: Choice::Known(false),
            panel_corner: Choice::Known("bottom-right".to_owned()),
            panel_scale: Choice::Known("120".to_owned()),
            panel_opacity: Choice::Known("75".to_owned()),
            panel_small_detail: Choice::Known(false),
            hud_placement: Choice::Known("screen edges".to_owned()),
            hud_scale: Choice::Known("125%".to_owned()),
            nvapi_cvv: Choice::Known("on".to_owned()),
            keep_graphics_pipelines: Choice::Known("on".to_owned()),
            pipeline_cache_dir: Some("/fast/pso".to_owned()),
            card_budget_ini: Choice::Known(8192),
            stream_budget_ini: Choice::Known(4096),
        };
        let written = save(&t.settings(), &t.menu(), &before, &after).unwrap();
        assert_eq!(written, 41);
        assert_eq!(load(&t.settings(), &t.menu()).unwrap(), after);
        assert_eq!(save(&t.settings(), &t.menu(), &after, &after).unwrap(), 0);

        let ini_text = fs::read_to_string(t.settings()).unwrap();
        assert!(ini_text.contains("[layer]\nkeep_graphics_pipelines = on\npipeline_cache_dir = /fast/pso\n"));
        let menu_text = fs::read_to_string(t.menu()).unwrap();
        assert!(menu_text.contains("mfg_unlocker = 1\n"));
        assert!(menu_text.contains("advisor = 0\n"));
        assert!(menu_text.contains("panel_small_detail = 0\n"));

        let cleared = save(&t.settings(), &t.menu(), &after, &before).unwrap();
        assert_eq!(cleared, 41);
        assert_eq!(load(&t.settings(), &t.menu()).unwrap(), PlayerSettings::default());
        assert_eq!(fs::read_to_string(t.menu()).unwrap(), "");
    }
}
