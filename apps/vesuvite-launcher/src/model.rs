use std::collections::VecDeque;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Deserializer, Serialize};

use crate::profile_report::{CardState, CpuCrowding, InputSummary, KindReport};

pub const APP_NAME: &str = "Vesuvite";
pub const PLACEHOLDER_TITLE: &str = "Local Scarlett Title";
pub const LEGAL_NOTE: &str =
    "Vesuvite does not include or distribute game files. Select your own local Scarlett folder.";
pub const PRIVACY_TITLE: &str = vesuvite_core::redact::PROMISE;
pub const PRIVACY_SUB: &str = "Not looked for: e-mail and IP addresses, serial numbers and names of other people. A name of yours that is very short or a common word stays in running text. Never includes game files, saves, or shader caches.";
pub const PRIVACY_FOOTER: &str =
    "Saved on your PC. Nothing is uploaded until you choose to share the file.";
pub const KNOWN_EXE: &str = "game_scarlett_master.exe";
pub const MANIFEST_FILE: &str = "MicrosoftGame.config";
pub const BUDGET_MAX_MB: u32 = 1_048_576;

pub const PLAYER_BANLIST: &[&str] = &[
    "VSVPB2",
    "StoreFingerprint",
    "WIPE_SAMPLE",
    "0x64",
    "0x60",
    "0x10DE",
    "0x1002",
    "TITLE ID",
    "Stream Page Pool",
    "Alias Pool",
    "Resolved CLI",
    "VSV_",
    "--console",
    "--card-budget",
    "--stream-budget",
    "--veprof",
    "--card-times",
    "--cpu-profile",
    "--conservative",
    "BoundedStartup",
    "FullCorpus",
    "Pre-Raster",
    "Drawn-Monolithic",
    "pipelineCacheUUID",
    "-descbuf",
    "-pbin",
    "-drv",
    "MAX_OLD_DIRS",
    "whole_3d",
    "steady_tail",
    "MicrosoftGame.config",
    "TitleId",
    "StoreId",
    "wave32",
    "wave64",
    ".vesuvite-root",
    "ensure_outside_repo",
    "PolicyError",
    "v3 cache",
    "v3 Binary Store",
    "prepare-pipelines",
];

pub const PREP_PHASE_NAMES: [&str; 14] = [
    "plan",
    "census",
    "begin",
    "ask",
    "refresh",
    "textures",
    "open_uses",
    "small_sends",
    "heap_feed",
    "copy_route",
    "side",
    "behind",
    "flight",
    "settle",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Screen {
    Setup,
    #[default]
    Home,
    Shaders,
    Settings,
    Report,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SettingsTab {
    #[default]
    Performance,
    Display,
    Controls,
    Overlay,
    Advanced,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Warm,
    Compiling,
    Warning,
    Error,
    Info,
    Neutral,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Provenance {
    Cli,
    Env,
    Ini,
    Launcher,
    Default,
}

impl Provenance {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Cli => "CLI",
            Self::Env => "ENV",
            Self::Ini => "INI",
            Self::Launcher => "LAUNCHER",
            Self::Default => "DEFAULT",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvVar {
    pub key: String,
    pub value: OsString,
    pub provenance: Provenance,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EnvProfile {
    pub vars: Vec<EnvVar>,
}

impl EnvProfile {
    pub fn get_var(&self, key: &str) -> Option<&EnvVar> {
        #[cfg(windows)]
        {
            self.vars.iter().find(|v| v.key.eq_ignore_ascii_case(key))
        }
        #[cfg(not(windows))]
        {
            self.vars.iter().find(|v| v.key == key)
        }
    }

    pub fn get(&self, key: &str) -> Option<&OsString> {
        self.get_var(key).map(|v| &v.value)
    }

    pub fn has_env_override(&self, key: &str) -> bool {
        self.get_var(key)
            .is_some_and(|v| v.provenance == Provenance::Env)
    }

    pub fn set(&mut self, key: &str, value: impl Into<OsString>, provenance: Provenance) {
        let value = value.into();
        #[cfg(windows)]
        let existing = self.vars.iter_mut().find(|v| v.key.eq_ignore_ascii_case(key));
        #[cfg(not(windows))]
        let existing = self.vars.iter_mut().find(|v| v.key == key);
        match existing {
            Some(v) => {
                v.value = value;
                v.provenance = provenance;
            }
            None => {
                self.vars.push(EnvVar {
                    key: key.to_owned(),
                    value,
                    provenance,
                });
                self.vars.sort_by(|a, b| a.key.cmp(&b.key));
            }
        }
    }

    pub fn remove(&mut self, key: &str) -> bool {
        let before = self.vars.len();
        #[cfg(windows)]
        self.vars.retain(|v| !v.key.eq_ignore_ascii_case(key));
        #[cfg(not(windows))]
        self.vars.retain(|v| v.key != key);
        self.vars.len() != before
    }

    pub fn apply(&self, cmd: &mut Command) {
        for v in &self.vars {
            cmd.env(&v.key, &v.value);
        }
    }

    pub fn fingerprint(&self) -> String {
        let mut h = blake3::Hasher::new();
        for v in self.vars.iter().filter(|v| is_cache_key_var(&v.key)) {
            h.update(v.key.as_bytes());
            h.update(b"=");
            h.update(v.value.to_string_lossy().as_bytes());
            h.update(b"\n");
        }
        h.finalize().to_hex()[..16].to_owned()
    }
}

pub fn is_cache_key_var(key: &str) -> bool {
    key.starts_with("VSV_VK_")
        || matches!(
            key,
            "VSV_CACHE_DIR"
                | "VSV_PIPELINE_CACHE_DIR"
                | "VSV_SHADER_REPLACE"
                | "VSV_KEEP_GRAPHICS_PIPELINES"
                | "VSV_LOOP_REPORT"
                | "VSV_SHADER_LOOP_LIMIT"
        )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VesuvitePaths {
    pub vesuvite_exe: Option<PathBuf>,
    pub vesuvite_root: Option<PathBuf>,
    pub cache_dir: PathBuf,
    pub cache_from: Provenance,
    pub data_dir: PathBuf,
    pub data_from: Provenance,
}

impl VesuvitePaths {
    pub fn logs_dir(&self) -> Option<PathBuf> {
        self.vesuvite_root.as_ref().map(|r| r.join("logs"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandSpec {
    pub program: PathBuf,
    pub args: Vec<OsString>,
    pub env: EnvProfile,
    pub cwd: Option<PathBuf>,
}

impl CommandSpec {
    pub fn to_command(&self) -> Command {
        let mut cmd = Command::new(&self.program);
        cmd.args(&self.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        self.env.apply(&mut cmd);
        cmd.env("NO_COLOR", "1");
        if let Some(dir) = &self.cwd {
            cmd.current_dir(dir);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        cmd
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TitleManifest {
    pub title_id: u32,
    pub title_id_text: Option<String>,
    pub store_id: String,
    pub display_name: Option<String>,
    pub executable: Option<String>,
    pub pls_mb: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FolderVerdict {
    Valid,
    NoManifest,
    InsideRepo { root: PathBuf },
    MissingExecutable,
    Unreadable(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TitleFolder {
    pub selected: PathBuf,
    pub title_dir: PathBuf,
    pub exe: Option<PathBuf>,
    pub manifest: Option<TitleManifest>,
    pub verdict: FolderVerdict,
}

impl TitleFolder {
    pub fn title_id(&self) -> u32 {
        self.manifest.as_ref().map_or(0, |m| m.title_id)
    }

    pub fn data_title_dir(&self, data_dir: &Path) -> PathBuf {
        data_dir.join(format!("{:08X}", self.title_id()))
    }

    pub fn settings_ini(&self, data_dir: &Path) -> PathBuf {
        self.data_title_dir(data_dir).join("settings.ini")
    }

    pub fn menu_style_ini(&self, data_dir: &Path) -> PathBuf {
        self.data_title_dir(data_dir).join("menu_style.ini")
    }

    pub fn can_continue(&self) -> bool {
        matches!(
            self.verdict,
            FolderVerdict::Valid | FolderVerdict::NoManifest
        ) && self.exe.is_some()
    }

    pub fn label(&self) -> String {
        self.manifest
            .as_ref()
            .and_then(|m| m.display_name.clone())
            .or_else(|| {
                self.exe
                    .as_ref()
                    .and_then(|e| e.file_stem())
                    .map(|s| s.to_string_lossy().into_owned())
            })
            .unwrap_or_else(|| PLACEHOLDER_TITLE.to_owned())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ConsoleProfile {
    #[default]
    SeriesX,
    SeriesS,
}

impl ConsoleProfile {
    pub fn ini(self) -> &'static str {
        match self {
            Self::SeriesX => "series-x",
            Self::SeriesS => "series-s",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::SeriesX => "Series X",
            Self::SeriesS => "Series S",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Choice<T> {
    #[default]
    Default,
    Known(T),
    Other(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudMode {
    Off,
    Compact,
    Detailed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplayMode {
    Windowed,
    Borderless,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameCap {
    Zero,
    Fps30,
    Fps40,
    Fps60,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadingFpsCap {
    Off,
    Fps30,
    Fps60,
    Fps120,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimingBadge {
    LiveInGame,
    FrameReset,
    NextLaunch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Upscaler {
    Off,
    Dlss,
    Fsr,
    DittoSr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpscalerMode {
    Native,
    UltraQuality,
    Quality,
    Balanced,
    Performance,
    UltraPerformance,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PlayerSettings {
    pub console: Choice<ConsoleProfile>,
    pub frame_rate: Choice<FrameCap>,
    pub loading_fps_cap: Choice<LoadingFpsCap>,
    pub sync_interval: Choice<String>,
    pub upscaler: Choice<Upscaler>,
    pub upscaler_mode: Choice<UpscalerMode>,
    pub upscaler_sharpening: Choice<String>,
    pub scaling_mode: Choice<String>,
    pub frame_generation: Choice<String>,
    pub frame_generator: Choice<String>,
    pub fg_backend: Choice<String>,
    pub mfg_unlocker: Choice<bool>,
    pub reflex: Choice<String>,
    pub texture_detail: Choice<String>,
    pub taa: Choice<String>,
    pub display_mode: Choice<DisplayMode>,
    pub resolution: Choice<String>,
    pub stretch: Choice<bool>,
    pub exposure: Choice<String>,
    pub gamma: Choice<String>,
    pub motion_blur: Choice<String>,
    pub motion_blur_limit: Choice<String>,
    pub motion_blur_scale: Choice<String>,
    pub language: Choice<String>,
    pub controls: Choice<String>,
    pub prompts: Choice<String>,
    pub ds_triggers: Choice<String>,
    pub first_person: Choice<String>,
    pub hud: Choice<HudMode>,
    pub advisor: Choice<bool>,
    pub panel_corner: Choice<String>,
    pub panel_scale: Choice<String>,
    pub panel_opacity: Choice<String>,
    pub panel_small_detail: Choice<bool>,
    pub hud_placement: Choice<String>,
    pub hud_scale: Choice<String>,
    pub nvapi_cvv: Choice<String>,
    pub keep_graphics_pipelines: Choice<String>,
    pub pipeline_cache_dir: Option<String>,
    pub card_budget_ini: Choice<u32>,
    pub stream_budget_ini: Choice<u32>,
}

impl PlayerSettings {
    pub fn reset_performance(&mut self) {
        self.console = Choice::Default;
        self.frame_rate = Choice::Default;
        self.loading_fps_cap = Choice::Default;
        self.sync_interval = Choice::Default;
        self.upscaler = Choice::Default;
        self.upscaler_mode = Choice::Default;
        self.upscaler_sharpening = Choice::Default;
        self.scaling_mode = Choice::Default;
        self.frame_generation = Choice::Default;
        self.frame_generator = Choice::Default;
        self.fg_backend = Choice::Default;
        self.mfg_unlocker = Choice::Default;
        self.reflex = Choice::Default;
        self.texture_detail = Choice::Default;
        self.taa = Choice::Default;
    }

    pub fn reset_display(&mut self) {
        self.display_mode = Choice::Default;
        self.resolution = Choice::Default;
        self.stretch = Choice::Default;
        self.exposure = Choice::Default;
        self.gamma = Choice::Default;
        self.motion_blur = Choice::Default;
        self.motion_blur_limit = Choice::Default;
        self.motion_blur_scale = Choice::Default;
        self.language = Choice::Default;
    }

    pub fn reset_controls(&mut self) {
        self.controls = Choice::Default;
        self.prompts = Choice::Default;
        self.ds_triggers = Choice::Default;
        self.first_person = Choice::Default;
    }

    pub fn reset_overlay(&mut self) {
        self.hud = Choice::Default;
        self.advisor = Choice::Default;
        self.panel_corner = Choice::Default;
        self.panel_scale = Choice::Default;
        self.panel_opacity = Choice::Default;
        self.panel_small_detail = Choice::Default;
        self.hud_placement = Choice::Default;
        self.hud_scale = Choice::Default;
    }

    pub fn reset_advanced(&mut self) {
        self.nvapi_cvv = Choice::Default;
        self.keep_graphics_pipelines = Choice::Default;
        self.pipeline_cache_dir = None;
        self.card_budget_ini = Choice::Default;
        self.stream_budget_ini = Choice::Default;
    }

    pub fn reset_category(&mut self, tab: SettingsTab) {
        match tab {
            SettingsTab::Performance => self.reset_performance(),
            SettingsTab::Display => self.reset_display(),
            SettingsTab::Controls => self.reset_controls(),
            SettingsTab::Overlay => self.reset_overlay(),
            SettingsTab::Advanced => self.reset_advanced(),
        }
    }
}

pub const PIPELINE_SCOPE_NOTE: &str = "Applies to both game launch and shader setup. Default uses full corpus on Linux/Wine; select Bounded to opt out to startup-only. On native Windows, full corpus is always used.";
pub const PIPELINE_SCOPE_ENV_OVERRIDE_NOTE: &str = "Overridden by environment";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineScope {
    #[default]
    Default,
    Full,
    Bounded,
}

fn parse_preload_asked(val: Option<&OsString>) -> bool {
    val.and_then(|v| v.to_str()).is_some_and(|s| {
        matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    })
}

fn parse_preload_override(val: Option<&OsString>) -> Option<bool> {
    match val?.to_str()?.trim_ascii().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

fn on_wine() -> bool {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        use std::sync::OnceLock;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetModuleHandleA(lp_module_name: *const u8) -> *mut c_void;
            fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *const c_void;
        }

        static WINE: OnceLock<bool> = OnceLock::new();
        *WINE.get_or_init(|| unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && !GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_null()
        })
    }
    #[cfg(not(windows))]
    {
        false
    }
}

impl PipelineScope {
    pub const ALL: [Self; 3] = [Self::Default, Self::Full, Self::Bounded];

    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Full => "Full corpus",
            Self::Bounded => "Bounded",
        }
    }

    pub fn effective(self, env: &EnvProfile, linux_or_wine: bool) -> Self {
        if parse_preload_asked(env.get("VSV_PRELOAD")) || !linux_or_wine {
            return Self::Full;
        }
        if env.has_env_override("VSV_PRELOAD_PIPELINES") {
            return Self::from_preload_pipelines(env);
        }
        match self {
            Self::Bounded => Self::Bounded,
            Self::Default | Self::Full => Self::Full,
        }
    }

    pub fn effective_from_launched_env(env: &EnvProfile, linux_or_wine: bool) -> Self {
        if parse_preload_asked(env.get("VSV_PRELOAD")) || !linux_or_wine {
            return Self::Full;
        }
        Self::from_preload_pipelines(env)
    }

    fn from_preload_pipelines(env: &EnvProfile) -> Self {
        if parse_preload_override(env.get("VSV_PRELOAD_PIPELINES")) == Some(false) {
            Self::Bounded
        } else {
            Self::Full
        }
    }

    pub fn is_linux_or_wine_host() -> bool {
        cfg!(target_os = "linux") || on_wine()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LaunchPrefs {
    pub card_budget_mb: Option<u32>,
    pub stream_budget_mb: Option<u32>,
    pub record_veprof: bool,
    #[serde(default)]
    pub card_times: bool,
    #[serde(default)]
    pub cpu_profile: bool,
    pub veprof_dir: Option<PathBuf>,
    #[serde(default)]
    pub pipeline_scope: PipelineScope,
    pub conservative_variants: bool,
    pub prepare_jobs: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoreIdentity {
    pub created_unix: u64,
    #[serde(default)]
    pub file_id: Option<(u64, u64)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ShaderReplaceFlavor {
    #[default]
    Unknown,
    Standard,
    Diagnostics,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct FileDigest {
    pub path_hash: String,
    pub len: u64,
    pub modified_unix_nanos: u64,
    #[serde(default)]
    pub change_tag: u64,
    #[serde(default)]
    pub shader_replace_flavor: ShaderReplaceFlavor,
    pub blake3_hex: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ShaderReplaceDigest {
    pub source: String,
    pub dirs_hash: String,
    pub files: u64,
    pub meta_hex: String,
    pub content_hex: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EngineFingerprint {
    pub vesuvite: Option<FileDigest>,
    pub shader_replace: ShaderReplaceDigest,
    pub digest: String,
}

impl EngineFingerprint {
    pub fn is_readable(&self) -> bool {
        let shader_replace_readable = match self.shader_replace.source.as_str() {
            "off" | "none" | "missing" => self.shader_replace.content_hex != "unreadable",
            "dirs" => {
                !self.shader_replace.content_hex.is_empty()
                    && self.shader_replace.content_hex != "unreadable"
            }
            _ => false,
        };
        self.vesuvite
            .as_ref()
            .is_some_and(|f| !f.blake3_hex.is_empty() && f.blake3_hex != "unreadable")
            && shader_replace_readable
            && !self.digest.is_empty()
    }

    pub fn canonical_v2_digest(&self) -> String {
        let vesuvite_token: std::borrow::Cow<'_, str> = match self.vesuvite.as_ref() {
            None => std::borrow::Cow::Borrowed("vesuvite:none"),
            Some(f) if f.blake3_hex == "unreadable" => {
                std::borrow::Cow::Borrowed("vesuvite:unreadable")
            }
            Some(f) => match f.shader_replace_flavor {
                ShaderReplaceFlavor::Standard => {
                    std::borrow::Cow::Owned(format!("flavor:standard:{}", f.blake3_hex))
                }
                ShaderReplaceFlavor::Diagnostics => {
                    std::borrow::Cow::Owned(format!("flavor:diagnostics:{}", f.blake3_hex))
                }
                ShaderReplaceFlavor::Unknown => {
                    std::borrow::Cow::Owned(format!("unknown:{}", f.blake3_hex))
                }
            },
        };
        let mut h = blake3::Hasher::new();
        h.update(b"vesuvite-engine-v2\0");
        h.update(vesuvite_token.as_bytes());
        h.update(b"\0");
        h.update(self.shader_replace.source.as_bytes());
        h.update(b"\0");
        h.update(self.shader_replace.content_hex.as_bytes());
        h.finalize().to_hex().to_string()
    }

    pub fn same_executable(&self, other: &Self) -> bool {
        if !self.is_readable() || !other.is_readable() {
            return false;
        }
        let (Some(a), Some(b)) = (&self.vesuvite, &other.vesuvite) else {
            return false;
        };
        a.blake3_hex == b.blake3_hex
            && a.shader_replace_flavor == b.shader_replace_flavor
            && self.shader_replace.source == other.shader_replace.source
            && self.shader_replace.content_hex == other.shader_replace.content_hex
    }

    pub fn same_cache_compat(&self, other: &Self) -> bool {
        self.same_executable(other)
    }

    pub fn binary_changed_from(&self, other: &Self) -> bool {
        self.is_readable()
            && other.is_readable()
            && match (&self.vesuvite, &other.vesuvite) {
                (Some(a), Some(b)) => a.blake3_hex != b.blake3_hex,
                _ => false,
            }
    }

    #[cfg(test)]
    pub fn test_fixture(tag: &str, flavor: ShaderReplaceFlavor) -> Self {
        let blake3_hex = blake3::hash(tag.as_bytes()).to_hex().to_string();
        let mut fp = Self {
            vesuvite: Some(FileDigest {
                path_hash: blake3::hash(b"test-vesuvite-path").to_hex().to_string(),
                len: 1024,
                modified_unix_nanos: 1,
                change_tag: 0,
                shader_replace_flavor: flavor,
                blake3_hex,
            }),
            shader_replace: ShaderReplaceDigest {
                source: "off".to_owned(),
                dirs_hash: String::new(),
                files: 0,
                meta_hex: String::new(),
                content_hex: String::new(),
            },
            digest: String::new(),
        };
        fp.digest = fp.canonical_v2_digest();
        fp
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct JournalSnapshot {
    pub newest_gen: Option<String>,
    pub present_gens: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ShaderGeneration {
    pub journal_gen: Option<String>,
    pub warmed_build_hex: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShaderReplaceSource {
    Off,
    Named(PathBuf),
    Defaults(Vec<PathBuf>),
    Auto,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineProbe {
    pub vesuvite_exe: Option<PathBuf>,
    pub shader_replace: ShaderReplaceSource,
    pub seed: Option<EngineFingerprint>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrewarmStamp {
    pub pipeline_cache_uuid_hex: String,
    pub driver_info: String,
    pub env_fingerprint: String,
    pub catalog_len: u64,
    pub catalog_modified_unix: u64,
    pub finished_unix: u64,
    pub pipelines_dir: PathBuf,
    #[serde(default)]
    pub v3_store_dir: Option<PathBuf>,
    #[serde(default)]
    pub v3_store_identity: Option<StoreIdentity>,
    #[serde(default)]
    pub engine: Option<EngineFingerprint>,
    #[serde(default)]
    pub shader_gen: Option<ShaderGeneration>,
    #[serde(default)]
    pub scope: Option<PipelineScope>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PrewarmAttempt {
    pub pipelines_dir: PathBuf,
    pub pipeline_cache_uuid_hex: String,
    pub env_fingerprint: String,
    pub catalog_len: u64,
    pub catalog_modified_unix: u64,
    pub started_unix: u64,
    pub done: u64,
    pub total: u64,
    #[serde(default)]
    pub v3_store_dir: Option<PathBuf>,
    #[serde(default)]
    pub v3_store_identity: Option<StoreIdentity>,
    #[serde(default)]
    pub engine: Option<EngineFingerprint>,
    #[serde(default)]
    pub scope: Option<PipelineScope>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct LauncherState {
    pub version: u32,
    pub title_folder: Option<PathBuf>,
    pub developer_mode: bool,
    pub vesuvite_override: Option<PathBuf>,
    pub cache_dir_override: Option<PathBuf>,
    pub data_dir_override: Option<PathBuf>,
    pub launch: LaunchPrefs,
    pub prewarm_stamp: Option<PrewarmStamp>,
    #[serde(default)]
    pub prewarm_attempt: Option<PrewarmAttempt>,
    #[serde(default)]
    pub prewarm_seq: u64,
    #[serde(default)]
    pub prewarm_run_id: u64,
    pub last_veprof: Option<PathBuf>,
    pub last_bundle: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Probe<T> {
    Pending,
    Ready(T),
    Failed(String),
}

impl<T> Probe<T> {
    pub fn ready(&self) -> Option<&T> {
        match self {
            Self::Ready(t) => Some(t),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriverKind {
    NvidiaProprietary,
    MesaRadv,
    AmdProprietary,
    AmdOpenSource,
    IntelMesa,
    Lavapipe,
    Other(i32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Discrete,
    Integrated,
    Virtual,
    Cpu,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheModeCaps {
    pub maint8: bool,
    pub descbuf: bool,
    pub eds3_depth_clip: bool,
    pub eds3_polygon_mode: bool,
    pub gpl_lto: bool,
    pub depth_bias_control: bool,
    pub depth_clamp_zero_one: bool,
    pub robust_buffer_access: bool,
    pub robust_buffer_access2: bool,
    pub robust_image_access2: bool,
    pub pipeline_robustness_ssbo2: bool,
    pub pipeline_robustness_ssbo2_descbuf: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuInfo {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_kind: DeviceKind,
    pub driver: DriverKind,
    pub driver_name: String,
    pub driver_info: String,
    pub driver_version: String,
    pub api_version: (u32, u32, u32),
    pub pipeline_cache_uuid_hex: String,
    pub device_uuid_hex: String,
    pub driver_uuid_hex: String,
    pub subgroup_size: u32,
    pub vram_mb: u64,
    pub score: u32,
    pub pipeline_binary_capable: bool,
    pub cache_mode_caps: CacheModeCaps,
    pub extensions: Vec<(&'static str, bool)>,
}

impl GpuInfo {
    pub fn is_nvidia(&self) -> bool {
        self.vendor_id == 0x10DE
    }

    pub fn is_amd(&self) -> bool {
        self.vendor_id == 0x1002
    }

    pub fn vulkan_label(&self) -> String {
        format!("Vulkan {}.{}", self.api_version.0, self.api_version.1)
    }

    pub fn wave_label(&self) -> String {
        format!("wave{}", self.subgroup_size)
    }

    pub fn meets_minimum(&self) -> bool {
        self.api_version >= (1, 3, 0)
    }

    pub fn supports_pipeline_binary(&self) -> bool {
        self.pipeline_binary_capable
    }

    pub fn short_name(&self) -> String {
        [
            "NVIDIA GeForce ",
            "NVIDIA ",
            "AMD Radeon ",
            "AMD ",
            "Intel(R) ",
        ]
        .iter()
        .find_map(|p| self.name.strip_prefix(p))
        .unwrap_or(&self.name)
        .split(" (")
        .next()
        .unwrap_or(&self.name)
        .trim()
        .to_owned()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuReport {
    pub chosen: GpuInfo,
    pub all: Vec<GpuInfo>,
    pub filter: Option<String>,
    pub filter_matched: bool,
    pub loader_api: (u32, u32, u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FileFacts {
    pub len: u64,
    pub modified_unix: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreHeader {
    pub version: u32,
    pub flags: u32,
    pub fingerprint_hex: String,
    pub created_unix: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeaderProblem {
    Missing,
    Short,
    BadMagic,
    BadVersion(u32),
    BadFlags(u32),
    DirNameMismatch,
    IdxDatDisagree,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RecordCounts {
    pub pipelines: u64,
    pub shared_blobs: u64,
    pub aliases: u64,
    pub epochs: u64,
    pub valid_records: u64,
    pub torn_tail_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreDirReport {
    pub dir_name: String,
    pub path: PathBuf,
    pub header: Result<StoreHeader, HeaderProblem>,
    pub idx: Option<FileFacts>,
    pub dat: Option<FileFacts>,
    pub records: RecordCounts,
    pub locked: Option<bool>,
    pub file_id: Option<(u64, u64)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OldStoreDir {
    pub path: PathBuf,
    pub base: String,
    pub created_unix: Option<u64>,
    pub seq: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriverCacheKind {
    PipelineCache,
    WarmedNames,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriverCacheFile {
    pub kind: DriverCacheKind,
    pub uuid_hex: String,
    pub suffixes: Vec<String>,
    pub facts: FileFacts,
    pub header_valid: bool,
    pub warmed_build_hex: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheProbeInput {
    pub pipelines_dir: PathBuf,
    pub shaders_dir: PathBuf,
    pub pipelines_from: Provenance,
    pub gpu_uuid_hex: Option<String>,
    pub env_fingerprint: String,
    pub stamp: Option<PrewarmStamp>,
    pub attempt: Option<PrewarmAttempt>,
    pub check_locks: bool,
    pub engine: Option<EngineProbe>,
    pub engine_selection_gen: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheReport {
    pub pipelines_dir: PathBuf,
    pub pipelines_from: Provenance,
    pub catalog: Option<FileFacts>,
    pub stores: Vec<StoreDirReport>,
    pub active_store: Option<usize>,
    pub old_dirs: Vec<OldStoreDir>,
    pub driver_caches: Vec<DriverCacheFile>,
    pub journal: JournalSnapshot,
    pub busy: bool,
    pub locks_checked: bool,
    pub total_bytes: u64,
    pub readiness: CacheReadiness,
    pub probe_gen: u64,
    pub engine: EngineFingerprint,
    pub engine_selection_gen: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheReadiness {
    NoCatalog,
    NeedsSetup { reason: SetupReason },
    DriverChanged { was: Option<String>, now: String },
    Ready,
    Busy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetupReason {
    NeverPrepared,
    EnvChanged,
    CacheMissing,
    EngineUpdated,
    Incomplete { progress: Option<(u64, u64)> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusPill {
    ShadersReady,
    NoCatalog,
    FirstTimeSetup,
    SetupIncomplete(Option<u8>),
    DriverUpdated,
    EngineUpdated,
    Compiling(Option<u8>),
}

impl StatusPill {
    pub fn label(self) -> String {
        match self {
            Self::ShadersReady => "Shaders Ready".into(),
            Self::NoCatalog => "No Shader Catalog".into(),
            Self::FirstTimeSetup => "First-Time Shader Setup".into(),
            Self::SetupIncomplete(_) => "Shader Setup Incomplete".into(),
            Self::DriverUpdated => "Driver Updated \u{2014} Setup Needed".into(),
            Self::EngineUpdated => "Update Installed \u{2014} Shader Refresh Needed".into(),
            Self::Compiling(None) => "Shaders Compiling".into(),
            Self::Compiling(Some(p)) => format!("Shaders Compiling \u{00B7} {p}%"),
        }
    }

    pub fn tone(self) -> Tone {
        match self {
            Self::ShadersReady => Tone::Warm,
            Self::NoCatalog => Tone::Neutral,
            Self::SetupIncomplete(_) | Self::DriverUpdated | Self::EngineUpdated => Tone::Warning,
            _ => Tone::Compiling,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrewarmPhase {
    Loading,
    ResolveShaders,
    Compute,
    PreRast,
    Frag,
    DrawnMonolithic,
    Finishing,
}

impl PrewarmPhase {
    pub const COMPILE: [PrewarmPhase; 4] = [
        Self::Compute,
        Self::PreRast,
        Self::Frag,
        Self::DrawnMonolithic,
    ];

    pub fn engine_name(self) -> Option<&'static str> {
        match self {
            Self::ResolveShaders => Some("resolve-shaders"),
            Self::Compute => Some("compute"),
            Self::PreRast => Some("pre-rast"),
            Self::Frag => Some("frag"),
            Self::DrawnMonolithic => Some("drawn-monolithic"),
            _ => None,
        }
    }

    pub fn dev_label(self) -> &'static str {
        match self {
            Self::Loading => "Loading catalog",
            Self::ResolveShaders => "00 \u{00B7} Resolve shaders",
            Self::Compute => "01 \u{00B7} Compute",
            Self::PreRast => "02 \u{00B7} Pre-Raster",
            Self::Frag => "03 \u{00B7} Fragment",
            Self::DrawnMonolithic => "04 \u{00B7} Drawn-Monolithic",
            Self::Finishing => "Finishing",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PhaseProgress {
    pub done: u64,
    pub total: u64,
}

impl PhaseProgress {
    pub fn fraction(self) -> Option<f32> {
        (self.total > 0).then(|| self.done.min(self.total) as f32 / self.total as f32)
    }

    pub fn weighted_fraction(self, bytes: PhaseProgress) -> Option<f32> {
        if bytes.total > 0 {
            bytes.fraction()
        } else {
            self.fraction()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct PrewarmProgress {
    pub resolve: PhaseProgress,
    pub resolve_bytes: PhaseProgress,
    pub phases: [PhaseProgress; 4],
    pub phase_bytes: [PhaseProgress; 4],
    pub drawn_mono: PhaseProgress,
    pub drawn_seal: PhaseProgress,
    pub drawn_seal_bytes: PhaseProgress,
    pub prepared: Option<u64>,
    pub current: Option<PrewarmPhase>,
    pub scheduled: bool,
    pub elapsed: Duration,
    pub v3_store_dir: Option<PathBuf>,
    pub v3_store_identity: Option<StoreIdentity>,
    pub pipelines_line: Option<(PathBuf, String)>,
    pub panicked_items: u64,
    pub realized_scope: Option<PipelineScope>,
}

impl PrewarmProgress {
    pub const PHASE_WEIGHTS: [u64; 4] = [18, 2, 2, 3];
    /// Fixed share of the bar for resolve-shaders, so compile totals arriving later never move the percent backwards.
    pub const RESOLVE_BAND: f32 = 0.20;

    pub fn resolve_fraction(&self) -> Option<f32> {
        self.resolve.weighted_fraction(self.resolve_bytes)
    }

    pub fn active_totals(&self) -> (u64, u64) {
        let compile = self.done_total();
        if self.resolve.total > 0
            && (!self.scheduled
                || (self.current == Some(PrewarmPhase::ResolveShaders) && compile.1 == 0))
        {
            (self.resolve.done.min(self.resolve.total), self.resolve.total)
        } else {
            compile
        }
    }

    /// Attempted items, which drive the bar; a failure summary never lowers it.
    pub fn done_total(&self) -> (u64, u64) {
        self.phases
            .iter()
            .fold((0, 0), |(d, t), p| (d + p.done.min(p.total), t + p.total))
    }

    /// Items that actually succeeded: the failure summary's exact count once it arrives, else the attempts.
    pub fn prepared_total(&self) -> (u64, u64) {
        let (done, total) = self.done_total();
        (self.prepared.map_or(done, |p| p.min(total)), total)
    }

    pub fn weighted_done_total(&self) -> (u64, u64) {
        let mut done = 0u64;
        let mut total = 0u64;
        for (phase, weight) in self.phases.iter().zip(Self::PHASE_WEIGHTS) {
            done = done.saturating_add(phase.done.min(phase.total).saturating_mul(weight));
            total = total.saturating_add(phase.total.saturating_mul(weight));
        }
        (done, total)
    }

    fn drawn_phase_fraction(&self, phase: PhaseProgress, mono_bytes: PhaseProgress) -> f64 {
        let mono_total = self.drawn_mono.total;
        let seal_total = self
            .drawn_seal
            .total
            .max(phase.total.saturating_sub(mono_total));
        if mono_total > 0 && seal_total > 0 {
            let denom = mono_total.saturating_add(seal_total);
            let mono_frac = if mono_bytes.total > 0 {
                mono_bytes.done.min(mono_bytes.total) as f64 / mono_bytes.total as f64
            } else {
                self.drawn_mono.done.min(mono_total) as f64 / mono_total as f64
            };
            let seal_frac = if self.drawn_seal_bytes.total > 0 {
                self.drawn_seal_bytes.done.min(self.drawn_seal_bytes.total) as f64
                    / self.drawn_seal_bytes.total as f64
            } else {
                self.drawn_seal.done.min(seal_total) as f64 / seal_total as f64
            };
            return (mono_total as f64 * mono_frac + seal_total as f64 * seal_frac) / denom as f64;
        }
        if self.drawn_seal.total > 0 {
            return if self.drawn_seal_bytes.total > 0 {
                self.drawn_seal_bytes.done.min(self.drawn_seal_bytes.total) as f64
                    / self.drawn_seal_bytes.total as f64
            } else {
                self.drawn_seal.done.min(self.drawn_seal.total) as f64 / self.drawn_seal.total as f64
            };
        }
        if mono_bytes.total > 0 {
            mono_bytes.done.min(mono_bytes.total) as f64 / mono_bytes.total as f64
        } else {
            phase.done.min(phase.total) as f64 / phase.total as f64
        }
    }

    fn byte_weighted_compile_fraction(&self) -> Option<f32> {
        let mut done = 0.0f64;
        let mut total = 0.0f64;
        for (idx, ((phase, bytes), weight)) in self
            .phases
            .iter()
            .zip(self.phase_bytes.iter())
            .zip(Self::PHASE_WEIGHTS)
            .enumerate()
        {
            if phase.total == 0 {
                continue;
            }
            let phase_weight = phase.total.saturating_mul(weight) as f64;
            let frac = if idx == 3 {
                self.drawn_phase_fraction(*phase, *bytes)
            } else if bytes.total > 0 {
                bytes.done.min(bytes.total) as f64 / bytes.total as f64
            } else {
                phase.done.min(phase.total) as f64 / phase.total as f64
            };
            done += phase_weight * frac;
            total += phase_weight;
        }
        (total > 0.0).then(|| (done / total) as f32)
    }

    pub fn fraction(&self) -> Option<f32> {
        let compile = if !self.scheduled {
            None
        } else if self.phase_bytes.iter().any(|b| b.total > 0)
            || self.drawn_seal_bytes.total > 0
            || (self.drawn_mono.total > 0 && self.drawn_seal.total > 0)
        {
            self.byte_weighted_compile_fraction()
        } else {
            let (d, t) = self.weighted_done_total();
            (t > 0).then(|| d as f32 / t as f32)
        };
        let Some(resolve) = self.resolve_fraction() else {
            return compile;
        };
        let compile = compile.unwrap_or(if self.scheduled { 1.0 } else { 0.0 });
        Some(Self::RESOLVE_BAND * resolve + (1.0 - Self::RESOLVE_BAND) * compile)
    }

    pub fn percent(&self) -> Option<u8> {
        self.fraction().map(|f| {
            let pct = (f * 100.0).floor().clamp(0.0, 100.0) as u8;
            if pct == 0 && (f > 0.0 || self.resolve.done > 0 || self.done_total().0 > 0) {
                1
            } else {
                pct
            }
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PhaseCounts {
    pub total: u64,
    pub compiled: u64,
    pub persisted: u64,
    pub aliased: u64,
    pub skipped: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PrewarmSummary {
    pub compute: PhaseCounts,
    pub pre_rast: PhaseCounts,
    pub frag: PhaseCounts,
    pub stage_libs: PhaseCounts,
    pub drawn: PhaseCounts,
    pub failed: u64,
    pub pipelines_dir: PathBuf,
    pub provenance: String,
    pub ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExitInfo {
    pub code: Option<i32>,
    pub success: bool,
    pub killed_by_launcher: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogStream {
    Stdout,
    Stderr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Error,
    Warn,
    Info,
    Debug,
    Plain,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogLine {
    pub stream: LogStream,
    pub level: LogLevel,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PrewarmJob {
    Idle,
    Running {
        progress: PrewarmProgress,
        started: Instant,
        background: bool,
    },
    Paused {
        progress: PrewarmProgress,
        v3_store: bool,
    },
    Finished {
        summary: PrewarmSummary,
    },
    Failed {
        error: String,
        summary: Option<PrewarmSummary>,
        exit: Option<ExitInfo>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum GameState {
    Idle,
    Running {
        pid: u32,
        started: Instant,
        veprof: Option<PathBuf>,
    },
    Exited {
        exit: ExitInfo,
        veprof: Option<PathBuf>,
    },
    FailedToStart(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreflightIssue {
    VesuviteMissing { looked: Vec<PathBuf> },
    ShaderReplaceMissing { looked: Vec<PathBuf> },
    CacheInsideRepo(PathBuf),
    DataInsideRepo(PathBuf),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReportOptions {
    pub include_logs: bool,
    pub include_settings: bool,
    pub include_veprof: Option<PathBuf>,
    pub include_prof_summary: bool,
}

impl ReportOptions {
    pub fn anything(&self) -> bool {
        self.include_logs || self.include_settings || self.include_veprof.is_some()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryCategory {
    Logs,
    Settings,
    Veprof,
    ProfSummary,
    Manifest,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BundleSource {
    Direct,
    ZipLogs { original: PathBuf },
    LauncherOnly { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleEntryInfo {
    pub name: String,
    pub category: EntryCategory,
    pub bytes: u64,
    pub redactions: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleOutcome {
    pub path: PathBuf,
    pub source: BundleSource,
    pub entries: Vec<BundleEntryInfo>,
    pub excluded: Vec<(String, String)>,
    pub total_redactions: usize,
}

pub use vesuvite_core::redact::RedactionHit;

#[derive(Debug, Clone, PartialEq)]
pub enum ReportJob {
    Idle,
    Building { step: String },
    Done(BundleOutcome),
    Failed(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProfWindow {
    WholeRun,
    #[default]
    SteadyTail,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoadedProfile {
    pub file: PathBuf,
    pub summary: SummaryReport,
    pub top: TopShadersReport,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ProfilerState {
    pub current: Option<Probe<LoadedProfile>>,
    pub baseline: Option<Probe<LoadedProfile>>,
    pub last_export: Option<Result<PathBuf, String>>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CaptureList {
    pub generation: u64,
    pub dir: PathBuf,
    pub files: Vec<PathBuf>,
    pub loading: bool,
    pub rescan: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BannerKind {
    VesuviteMissing,
    ShaderReplaceMissing,
    NoManifest,
    DriverChanged,
    GameCrashed,
    /// The sentence the game wrote.
    StartRefused(String),
    GpuNotReady,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Toast {
    pub tone: Tone,
    pub text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingLaunch {
    Play,
    PlayAnyway,
    PlayRecording,
    StartPrewarm,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingPrewarmCompletion {
    pub summary: PrewarmSummary,
    pub pipelines_dir: PathBuf,
    pub pipeline_cache_uuid_hex: String,
    pub driver_info: String,
    pub env_fingerprint: String,
    pub catalog_len: u64,
    pub catalog_modified_unix: u64,
    pub v3_store_dir: Option<PathBuf>,
    pub v3_store_identity: Option<StoreIdentity>,
    pub min_probe_gen: u64,
    pub engine: Option<EngineFingerprint>,
    pub engine_selection_gen: u64,
    pub scope: Option<PipelineScope>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AppModel {
    pub screen: Screen,
    pub state: LauncherState,
    pub paths: VesuvitePaths,
    pub env: EnvProfile,
    pub inherited_vesuvite_env: Vec<(String, OsString)>,
    pub preflight: Vec<PreflightIssue>,
    pub title: Option<TitleFolder>,
    pub gpu: Probe<GpuReport>,
    pub cache: Probe<CacheReport>,
    pub settings: Probe<PlayerSettings>,
    pub settings_gen: u64,
    pub cache_probe_gen: u64,
    pub engine_selection_gen: u64,
    pub pending_settings_saves: u64,
    pub submitted_settings: Option<SubmittedSettings>,
    pub pending_settings_reload: Option<PendingReloadRebase>,
    pub uncertain_reload_rebase: Option<PendingReloadRebase>,
    pub settings_disk_uncertain: bool,
    pub pending_launch: Option<PendingLaunch>,
    pub pending_prewarm_completion: Option<PendingPrewarmCompletion>,
    pub prewarm: PrewarmJob,
    pub prewarm_log: VecDeque<LogLine>,
    pub game: GameState,
    pub start_refusal: Option<String>,
    pub report: ReportJob,
    pub redaction_preview: Vec<RedactionHit>,
    pub profiler: ProfilerState,
    pub banners: Vec<BannerKind>,
    pub toasts: Vec<(Toast, Instant)>,
    pub resolved_cli: Option<String>,
    pub dismissed: Vec<BannerKind>,
}

pub fn progress_pct(done: u64, total: u64) -> Option<u8> {
    (total > 0).then(|| ((u128::from(done.min(total)) * 100) / u128::from(total)) as u8)
}

impl AppModel {
    pub fn dev(&self) -> bool {
        self.state.developer_mode
    }

    pub fn status_pill(&self) -> Option<StatusPill> {
        if let PrewarmJob::Running { progress, .. } = &self.prewarm {
            return Some(StatusPill::Compiling(progress.percent()));
        }
        let report = self.cache.ready()?;
        if report.engine_selection_gen != self.engine_selection_gen {
            return None;
        }
        match &report.readiness {
            CacheReadiness::Ready => Some(StatusPill::ShadersReady),
            CacheReadiness::NoCatalog => Some(StatusPill::NoCatalog),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::Incomplete { progress },
            } => Some(StatusPill::SetupIncomplete(
                progress.and_then(|(done, total)| progress_pct(done, total)),
            )),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EngineUpdated,
            } => Some(StatusPill::EngineUpdated),
            CacheReadiness::NeedsSetup { .. } => Some(StatusPill::FirstTimeSetup),
            CacheReadiness::DriverChanged { .. } => Some(StatusPill::DriverUpdated),
            CacheReadiness::Busy => Some(StatusPill::Compiling(None)),
        }
    }

    pub fn game_running(&self) -> bool {
        matches!(self.game, GameState::Running { .. })
    }

    pub fn prewarm_running(&self) -> bool {
        matches!(self.prewarm, PrewarmJob::Running { .. })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuickPatchField {
    Console,
    Hud,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmittedSettingsKind {
    Save,
    ResetAll,
    QuickPatch(QuickPatchField),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubmittedSettings {
    pub generation: u64,
    pub draft_rev: u64,
    pub kind: SubmittedSettingsKind,
    pub submitted_settings: PlayerSettings,
    pub submitted_launch: Option<LaunchPrefs>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingReloadRebase {
    pub generation: u64,
    pub submitted_rev: u64,
    pub kind: SubmittedSettingsKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingsDraft {
    pub loaded: PlayerSettings,
    pub draft: PlayerSettings,
    pub launch_loaded: LaunchPrefs,
    pub launch_draft: LaunchPrefs,
    pub draft_rev: u64,
}

impl SettingsDraft {
    pub fn dirty(&self) -> bool {
        self.loaded != self.draft || self.launch_loaded != self.launch_draft
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReportForm {
    pub logs: bool,
    pub settings: bool,
    pub veprof: bool,
    pub prof_summary: bool,
}

impl Default for ReportForm {
    fn default() -> Self {
        Self {
            logs: true,
            settings: true,
            veprof: false,
            prof_summary: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfirmKind {
    StopGame,
    RemoveOldStores,
    ChangeFolderWhileRunning,
    ResetAllSettings,
}

#[derive(Debug, Default)]
pub struct UiLocal {
    pub setup_details_open: bool,
    pub typed_folder: String,
    pub compiler_details_open: bool,
    pub settings_tab: SettingsTab,
    pub settings_draft: Option<SettingsDraft>,
    pub report_form: ReportForm,
    pub captures: CaptureList,
    pub profiler_open: bool,
    pub profiler_window: ProfWindow,
    pub profiler_queue: Option<String>,
    pub profiler_diff: bool,
    pub redaction_raw: bool,
    pub stop_armed_until: Option<Instant>,
    pub confirm: Option<ConfirmKind>,
    pub hovered_phase: Option<usize>,
    pub budget_text: String,
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    Navigate(Screen),
    OpenSettingsTab(SettingsTab),
    PickTitleFolder,
    UseTypedFolder(PathBuf),
    ContinueFromSetup,
    SetConsole(ConsoleProfile),
    SetHud(HudMode),
    Play,
    PlayAnyway,
    PlayRecording,
    StopGame,
    StartPrewarm,
    PausePrewarm,
    ResumePrewarm,
    CancelPrewarm,
    PrewarmToBackground,
    RefreshCache,
    RecheckGpu,
    SaveSettings(SettingsDraft),
    ResetSettingsCategory(SettingsTab),
    ResetAllSettings,
    RetryReloadSettings,
    SetDeveloperMode(bool),
    SetVesuviteOverride(Option<PathBuf>),
    PickCacheDir,
    RemoveOldStores,
    CreateBundle(ReportOptions),
    PreviewRedaction,
    RefreshCaptures,
    OpenCapture(PathBuf),
    PickVeprof,
    PickBaselineVeprof,
    ClearBaseline,
    ExportPerfetto,
    OpenFolder(PathBuf),
    Copy { label: String, text: String },
    DismissBanner(BannerKind),
    Toast(Toast),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PickPurpose {
    TitleFolder,
    CacheDir,
    Veprof,
    BaselineVeprof,
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum Event {
    Gpu(Result<GpuReport, String>),
    Cache(CacheReport),
    Picked(PickPurpose, Option<PathBuf>),
    SettingsLoaded {
        generation: u64,
        title_id: u32,
        result: Result<Box<PlayerSettings>, String>,
    },
    SettingsSaved {
        generation: u64,
        title_id: u32,
        result: Result<usize, String>,
        ini_changed: bool,
        launch_changed: bool,
    },
    PrewarmStarted {
        pid: u32,
    },
    PrewarmLine(LogLine),
    PrewarmProgress(PrewarmProgress),
    PrewarmExited {
        exit: ExitInfo,
        summary: Option<PrewarmSummary>,
    },
    GameStarted {
        pid: u32,
        veprof: Option<PathBuf>,
    },
    GameLine(LogLine),
    /// What the game wrote as it refused its start, ahead of its exit.
    StartRefused(String),
    GameExited {
        exit: ExitInfo,
    },
    LaunchAborted {
        for_prewarm: bool,
        reason: String,
    },
    ReportStep(String),
    ReportDone(Result<BundleOutcome, String>),
    RedactionPreview(Vec<RedactionHit>),
    CapturesScanned {
        generation: u64,
        dir: PathBuf,
        result: Result<Vec<PathBuf>, String>,
    },
    Profile {
        baseline: bool,
        result: Result<LoadedProfile, String>,
    },
    PerfettoExported(Result<PathBuf, String>),
}

pub trait EventSink: Send + Sync + 'static {
    fn send(&self, event: Event);
}

pub type Sink = Arc<dyn EventSink>;

impl EventSink for std::sync::Mutex<std::sync::mpsc::Sender<Event>> {
    fn send(&self, event: Event) {
        if let Ok(tx) = self.lock() {
            let _ = tx.send(event);
        }
    }
}

pub fn nullable_f64<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
    Ok(Option::<f64>::deserialize(d)?.unwrap_or(f64::NAN))
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HeaderSummary {
    pub git_commit: String,
    pub gpu_name: String,
    pub driver_version: String,
    pub vulkan_version: String,
    pub os: String,
    pub arch: String,
    pub card_budget_mb: u32,
    pub placed_arenas: bool,
    pub card_times: bool,
    pub display_mode: String,
    pub start_unix_ms: u64,
    pub build_profile: String,
    pub finished: bool,
    pub truncated: bool,
    pub dropped_messages: u64,
    pub stop_reason: String,
    pub salvaged_fields: usize,
    pub capture_inputs: bool,
    pub capture_inputs_filter: Vec<String>,
    pub breadcrumbs: bool,
    pub cpu_profile: bool,
    pub cpu_profile_hz: u32,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PrepPhaseStat {
    pub name: String,
    #[serde(deserialize_with = "nullable_f64")]
    pub mean_ms: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub p50_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FrameGroupStats {
    pub label: String,
    pub frame_count: usize,
    pub frame_start: u64,
    pub frame_end: u64,
    #[serde(deserialize_with = "nullable_f64")]
    pub fps: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub frame_ms_p50: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub frame_ms_p95: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub frame_ms_p99: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub frame_ms_max: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub low_1pct_fps: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub low_0_1pct_fps: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub prep_ms_p50: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub prep_ms_p95: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub prep_ms_mean: f64,
    pub prep_phases: Vec<PrepPhaseStat>,
    #[serde(deserialize_with = "nullable_f64")]
    pub submit_ms_p50: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub submit_ms_p95: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub sync_ms_p50: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub sync_ms_p95: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub reap_ms_p50: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub reap_ms_p95: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub present_wait_ms_p50: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub present_wait_ms_p95: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub mean_draws: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub mean_dispatches: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub mean_desc_writes: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub mean_exec_calls: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub mean_in_flight: f64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct VkMemSummary {
    pub streamed_mb: u64,
    pub textures_mb: u64,
    pub copies_mb: u64,
    pub fed_heap_mb: u64,
    pub ray_tracing_mb: u64,
    pub bind_mb: u64,
    pub upload_mb: u64,
    pub read_back_mb: u64,
    pub alias_pool_mb: u64,
    pub other_mb: u64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PlacedSummary {
    pub count: u64,
    pub mb: u64,
    pub made: u64,
    pub placed: u64,
    pub taken_out: u64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MemorySummary {
    pub sample_count: usize,
    pub vram_peak_mb: u64,
    #[serde(deserialize_with = "nullable_f64")]
    pub vram_median_mb: f64,
    pub vram_budget_mb: u64,
    pub rss_peak_mb: u64,
    #[serde(deserialize_with = "nullable_f64")]
    pub rss_median_mb: f64,
    pub pss_peak_mb: u64,
    #[serde(deserialize_with = "nullable_f64")]
    pub pss_median_mb: f64,
    pub anon_peak_mb: u64,
    #[serde(deserialize_with = "nullable_f64")]
    pub anon_median_mb: f64,
    pub anon_huge_peak_mb: u64,
    #[serde(deserialize_with = "nullable_f64")]
    pub anon_huge_median_mb: f64,
    pub title_va_peak_mb: u64,
    #[serde(deserialize_with = "nullable_f64")]
    pub title_va_median_mb: f64,
    pub vkmem: VkMemSummary,
    pub slabs: u64,
    pub slab_used_mb: u64,
    pub slab_spare_mb: u64,
    pub placed: PlacedSummary,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Set0Summary {
    pub holds: u64,
    pub wait_ns_max: u64,
    pub held_ns_max: u64,
    pub staged_batches: u64,
    pub staged_bytes: u64,
    pub upload_grows: u64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct LtoSummary {
    pub queued: u64,
    pub swapped: u64,
    pub failed: u64,
    pub dropped_full: u64,
    pub link_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct BarrierSiteSummary {
    pub site: String,
    pub calls: u64,
    pub ended_pass: u64,
    pub back_to_back: u64,
    pub img: u64,
    pub buf: u64,
    pub mem: u64,
    pub lay: u64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TransferSummary {
    pub small_sends_count: u64,
    pub small_sends_bytes: u64,
    pub readbacks_count: u64,
    pub readbacks_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SubsystemSummary {
    pub sample_count: usize,
    pub vk_set0_upload: Set0Summary,
    pub lto: LtoSummary,
    pub top_barrier_sites: Vec<BarrierSiteSummary>,
    pub transfers: TransferSummary,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SlowFrameSummary {
    pub frame_index: u64,
    #[serde(deserialize_with = "nullable_f64")]
    pub frame_ms: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub threshold_ms: f64,
    pub trigger_reason: String,
    #[serde(deserialize_with = "nullable_f64")]
    pub trigger_prep_ms: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub trigger_sync_ms: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub trigger_present_wait_ms: f64,
    pub trigger_desc_writes: u64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SummaryReport {
    pub header: HeaderSummary,
    pub crowding: Option<CpuCrowding>,
    pub card_state: Option<CardState>,
    pub whole_3d: FrameGroupStats,
    pub steady_tail: FrameGroupStats,
    pub memory: MemorySummary,
    pub subsystems: SubsystemSummary,
    pub slow_frames: Vec<SlowFrameSummary>,
    pub gpu: Option<TopShadersReport>,
    pub cpu: Option<TopCpuReport>,
    pub inputs: Option<InputSummary>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ShaderRankEntry {
    pub rank: usize,
    pub shader: String,
    pub queue: String,
    pub gpu_us_total: u64,
    #[serde(deserialize_with = "nullable_f64")]
    pub gpu_ms_total: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub avg_gpu_ms_per_frame: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub pct_gpu_time: f64,
    pub invocations: u64,
    pub longest_us: u64,
    #[serde(deserialize_with = "nullable_f64")]
    pub longest_ms: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub gpu_ms_3d_total: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub ms_per_3d_frame: f64,
    /// Of `invocations`, those that began with no barrier since the shader before them.
    pub overlapped: u64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TopShadersReport {
    pub blocks_matched: usize,
    pub total_frames: u64,
    pub total_gpu_us: u64,
    pub unique_shaders: usize,
    pub ranked_by: String,
    pub blocks_3d: usize,
    pub frames_3d: u64,
    #[serde(deserialize_with = "nullable_f64")]
    pub gpu_ms_3d_total: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub gpu_ms_per_3d_frame: f64,
    pub approx: bool,
    pub kinds: KindReport,
    pub entries: Vec<ShaderRankEntry>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CpuFunctionEntry {
    pub rank: usize,
    pub symbol: String,
    pub module: String,
    pub function_offset: u64,
    pub main_thread: String,
    pub other_threads: usize,
    pub samples: u64,
    #[serde(deserialize_with = "nullable_f64")]
    pub cpu_ms_total: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub cpu_ms_3d_total: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub ms_per_3d_frame: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub pct_samples: f64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CpuThreadEntry {
    pub rank: usize,
    pub thread: String,
    pub tids: usize,
    pub samples: u64,
    #[serde(deserialize_with = "nullable_f64")]
    pub cpu_ms_total: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub cpu_ms_3d_total: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub ms_per_3d_frame: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub pct_samples: f64,
    pub functions: Vec<CpuFunctionEntry>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TopCpuReport {
    pub profiler_enabled: bool,
    pub hz: u32,
    pub blocks_recorded: usize,
    pub blocks_matched: usize,
    pub total_frames: u64,
    pub total_samples: u64,
    #[serde(deserialize_with = "nullable_f64")]
    pub total_cpu_ms: f64,
    pub lost_samples: u64,
    pub threads_unavailable: u32,
    pub unique_functions: usize,
    pub ranked_by: String,
    pub blocks_3d: usize,
    pub frames_3d: u64,
    pub samples_3d: u64,
    #[serde(deserialize_with = "nullable_f64")]
    pub cpu_ms_3d_total: f64,
    #[serde(deserialize_with = "nullable_f64")]
    pub cpu_ms_per_3d_frame: f64,
    pub approx: bool,
    pub entries: Vec<CpuFunctionEntry>,
    pub threads: Vec<CpuThreadEntry>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_pct_never_overflows() {
        assert_eq!(progress_pct(u64::MAX, u64::MAX), Some(100));
        assert_eq!(progress_pct(u64::MAX / 2, u64::MAX), Some(49));
        assert_eq!(progress_pct((u64::MAX - 1) / 2, u64::MAX - 1), Some(50));
        assert_eq!(progress_pct(5, 0), None);
        assert_eq!(progress_pct(2000, 1000), Some(100));
    }

    #[test]
    fn no_catalog_pill_is_neutral_not_ready() {
        assert_eq!(StatusPill::NoCatalog.label(), "No Shader Catalog");
        assert_eq!(StatusPill::NoCatalog.tone(), Tone::Neutral);
    }

    #[test]
    fn legacy_stamp_json_without_engine_deserializes_to_none() {
        let stamp = PrewarmStamp {
            pipeline_cache_uuid_hex: "00".repeat(16),
            driver_info: "driver".to_owned(),
            env_fingerprint: "env".to_owned(),
            catalog_len: 1,
            catalog_modified_unix: 2,
            finished_unix: 3,
            pipelines_dir: PathBuf::from("pipelines"),
            v3_store_dir: None,
            v3_store_identity: None,
            engine: Some(EngineFingerprint::default()),
            shader_gen: None,
            scope: None,
        };
        let mut json = serde_json::to_value(&stamp).expect("serialize stamp");
        let object = json.as_object_mut().expect("stamp is an object");
        assert!(object.remove("engine").is_some());
        let legacy = serde_json::to_string(&json).expect("serialize legacy json");
        assert!(!legacy.contains("\"engine\""));
        let parsed: PrewarmStamp = serde_json::from_str(&legacy).expect("deserialize legacy stamp");
        assert!(parsed.engine.is_none());
    }

    #[test]
    fn legacy_stamp_and_attempt_json_without_scope_deserialize_to_none() {
        let stamp = PrewarmStamp {
            pipeline_cache_uuid_hex: "00".repeat(16),
            driver_info: "driver".to_owned(),
            env_fingerprint: "env".to_owned(),
            catalog_len: 1,
            catalog_modified_unix: 2,
            finished_unix: 3,
            pipelines_dir: PathBuf::from("pipelines"),
            v3_store_dir: None,
            v3_store_identity: None,
            engine: None,
            shader_gen: None,
            scope: Some(PipelineScope::Bounded),
        };
        let mut json = serde_json::to_value(&stamp).expect("serialize stamp");
        assert_eq!(json["scope"], "bounded");
        assert!(json.as_object_mut().unwrap().remove("scope").is_some());
        let parsed: PrewarmStamp = serde_json::from_value(json).expect("legacy stamp");
        assert_eq!(parsed.scope, None);

        let attempt = PrewarmAttempt {
            scope: Some(PipelineScope::Full),
            ..PrewarmAttempt::default()
        };
        let mut json = serde_json::to_value(&attempt).expect("serialize attempt");
        assert_eq!(json["scope"], "full");
        assert!(json.as_object_mut().unwrap().remove("scope").is_some());
        let parsed: PrewarmAttempt = serde_json::from_value(json).expect("legacy attempt");
        assert_eq!(parsed.scope, None);
    }

    fn scope_env(vars: &[(&str, &str, Provenance)]) -> EnvProfile {
        let mut env = EnvProfile::default();
        for (key, value, provenance) in vars {
            env.set(key, *value, provenance.clone());
        }
        env
    }

    #[test]
    fn pipeline_scope_effective_resolves_runtime_scope() {
        use PipelineScope::{Bounded, Default as Def, Full};
        let none = EnvProfile::default();
        assert_eq!(Def.effective(&none, true), Full);
        assert_eq!(Full.effective(&none, true), Full);
        assert_eq!(Bounded.effective(&none, true), Bounded);
        for scope in PipelineScope::ALL {
            assert_eq!(scope.effective(&none, false), Full);
        }

        let preload = scope_env(&[("VSV_PRELOAD", " On ", Provenance::Launcher)]);
        assert_eq!(Bounded.effective(&preload, true), Full);

        let off = scope_env(&[("VSV_PRELOAD_PIPELINES", "0", Provenance::Env)]);
        assert_eq!(Def.effective(&off, true), Bounded);
        assert_eq!(Full.effective(&off, true), Bounded);
        assert_eq!(Full.effective(&off, false), Full);

        let on = scope_env(&[("VSV_PRELOAD_PIPELINES", "yes", Provenance::Env)]);
        assert_eq!(Bounded.effective(&on, true), Full);
        let junk = scope_env(&[("VSV_PRELOAD_PIPELINES", "maybe", Provenance::Env)]);
        assert_eq!(Bounded.effective(&junk, true), Full);

        let launcher_off = scope_env(&[("VSV_PRELOAD_PIPELINES", "0", Provenance::Launcher)]);
        assert_eq!(Full.effective(&launcher_off, true), Full);
        assert_eq!(Bounded.effective(&launcher_off, true), Bounded);
    }

    #[test]
    fn pipeline_scope_effective_from_launched_env_ignores_provenance() {
        use PipelineScope::{Bounded, Full};
        let none = EnvProfile::default();
        assert_eq!(PipelineScope::effective_from_launched_env(&none, true), Full);
        let off = scope_env(&[("VSV_PRELOAD_PIPELINES", "off", Provenance::Launcher)]);
        assert_eq!(PipelineScope::effective_from_launched_env(&off, true), Bounded);
        assert_eq!(PipelineScope::effective_from_launched_env(&off, false), Full);
        let forced = scope_env(&[
            ("VSV_PRELOAD", "1", Provenance::Launcher),
            ("VSV_PRELOAD_PIPELINES", "0", Provenance::Launcher),
        ]);
        assert_eq!(PipelineScope::effective_from_launched_env(&forced, true), Full);
    }

    #[test]
    fn has_env_override_requires_env_provenance() {
        let env = scope_env(&[
            ("A_KEY", "1", Provenance::Env),
            ("B_KEY", "1", Provenance::Launcher),
        ]);
        assert!(env.has_env_override("A_KEY"));
        assert!(!env.has_env_override("B_KEY"));
        assert!(!env.has_env_override("C_KEY"));
        assert_eq!(env.get_var("B_KEY").map(|v| &v.provenance), Some(&Provenance::Launcher));
    }

    #[test]
    fn pipeline_scope_serde_is_snake_case_and_defaults() {
        for (scope, text) in [
            (PipelineScope::Default, "\"default\""),
            (PipelineScope::Full, "\"full\""),
            (PipelineScope::Bounded, "\"bounded\""),
        ] {
            assert_eq!(serde_json::to_string(&scope).unwrap(), text);
            assert_eq!(serde_json::from_str::<PipelineScope>(text).unwrap(), scope);
        }
        let prefs: LaunchPrefs = serde_json::from_str(
            r#"{"card_budget_mb":null,"stream_budget_mb":null,"record_veprof":false,"veprof_dir":null,"conservative_variants":false,"prepare_jobs":null}"#,
        )
        .unwrap();
        assert_eq!(prefs.pipeline_scope, PipelineScope::Default);
        assert!(!prefs.card_times && !prefs.cpu_profile);
    }

    #[test]
    fn pipeline_scope_player_strings_pass_banlist() {
        let labels = PipelineScope::ALL.iter().map(|s| s.label());
        let texts = labels.chain([PIPELINE_SCOPE_NOTE, PIPELINE_SCOPE_ENV_OVERRIDE_NOTE]);
        for text in texts {
            for term in PLAYER_BANLIST {
                assert!(!text.contains(term), "{text:?} contains banned {term:?}");
            }
        }
    }

    #[test]
    fn engine_updated_pill_label_and_tone() {
        let model = crate::ui::fixtures::model_with_readiness(CacheReadiness::NeedsSetup {
            reason: SetupReason::EngineUpdated,
        });
        let pill = model.status_pill();
        assert_eq!(pill, Some(StatusPill::EngineUpdated));
        let pill = pill.expect("engine pill");
        assert_eq!(pill.label(), "Update Installed \u{2014} Shader Refresh Needed");
        assert_eq!(pill.tone(), Tone::Warning);
    }

    #[test]
    fn engine_fingerprint_readability_and_fail_closed() {
        let empty = EngineFingerprint::default();
        assert!(!empty.is_readable());
        assert!(!empty.same_executable(&empty));
        assert!(!empty.same_cache_compat(&empty));

        let base = EngineFingerprint::test_fixture("build-a", ShaderReplaceFlavor::Standard);
        assert!(base.is_readable());
        assert!(base.same_executable(&base));
        assert!(base.same_cache_compat(&base));

        for valid_source in ["off", "none", "missing"] {
            let mut fp = base.clone();
            fp.shader_replace.source = valid_source.to_owned();
            fp.shader_replace.content_hex.clear();
            fp.digest = fp.canonical_v2_digest();
            assert!(fp.is_readable(), "source {valid_source} with empty content_hex must be readable");
        }

        let mut bad_off = base.clone();
        bad_off.shader_replace.content_hex = "unreadable".to_owned();
        assert!(!bad_off.is_readable());
        assert!(!bad_off.same_executable(&bad_off));
        assert!(!bad_off.same_cache_compat(&bad_off));

        let mut empty_source = base.clone();
        empty_source.shader_replace.source.clear();
        assert!(!empty_source.is_readable());

        let mut unknown_source = base.clone();
        unknown_source.shader_replace.source = "bogus".to_owned();
        assert!(!unknown_source.is_readable());

        let mut dirs_empty = base.clone();
        dirs_empty.shader_replace.source = "dirs".to_owned();
        dirs_empty.shader_replace.content_hex.clear();
        assert!(!dirs_empty.is_readable());

        let mut dirs_unreadable = dirs_empty.clone();
        dirs_unreadable.shader_replace.content_hex = "unreadable".to_owned();
        assert!(!dirs_unreadable.is_readable());

        let mut dirs_valid = dirs_empty;
        dirs_valid.shader_replace.content_hex = "ab".repeat(32);
        dirs_valid.digest = dirs_valid.canonical_v2_digest();
        assert!(dirs_valid.is_readable());

        let mut unreadable_vesuvite = base.clone();
        unreadable_vesuvite.vesuvite.as_mut().unwrap().blake3_hex = "unreadable".to_owned();
        assert!(!unreadable_vesuvite.is_readable());
        assert!(!unreadable_vesuvite.same_executable(&unreadable_vesuvite));
        assert!(!unreadable_vesuvite.same_cache_compat(&unreadable_vesuvite));
        assert!(!unreadable_vesuvite.binary_changed_from(&base));
        assert!(!base.binary_changed_from(&unreadable_vesuvite));
        assert!(!unreadable_vesuvite.binary_changed_from(&unreadable_vesuvite));

        let mut empty_vesuvite_hash = base.clone();
        empty_vesuvite_hash.vesuvite.as_mut().unwrap().blake3_hex.clear();
        assert!(!empty_vesuvite_hash.is_readable());
        assert!(!empty_vesuvite_hash.binary_changed_from(&base));

        let mut no_vesuvite = base.clone();
        no_vesuvite.vesuvite = None;
        assert!(!no_vesuvite.is_readable());
        assert!(!no_vesuvite.binary_changed_from(&base));

        let mut empty_digest = base;
        empty_digest.digest.clear();
        assert!(!empty_digest.is_readable());
        assert!(!empty_digest.binary_changed_from(&empty_digest));
    }

    #[test]
    fn engine_fingerprint_same_flavor_v2_compat_and_executable_split() {
        for flavor in [ShaderReplaceFlavor::Standard, ShaderReplaceFlavor::Diagnostics] {
            let a = EngineFingerprint::test_fixture("build-1", flavor);
            let b = EngineFingerprint::test_fixture("build-2", flavor);
            assert_ne!(a.canonical_v2_digest(), b.canonical_v2_digest());
            assert!(!a.same_cache_compat(&b));
            assert!(!a.same_executable(&b));
            assert!(a.binary_changed_from(&b));
            assert!(!a.binary_changed_from(&a));

            let mut legacy_v1 = a.clone();
            legacy_v1.digest = blake3::hash(b"legacy-v1-digest").to_hex().to_string();
            assert!(legacy_v1.same_cache_compat(&a));
            assert!(legacy_v1.same_executable(&a));
            assert!(!legacy_v1.binary_changed_from(&a));
            assert!(!legacy_v1.same_cache_compat(&b));
            assert!(!legacy_v1.same_executable(&b));
            assert!(legacy_v1.binary_changed_from(&b));
        }
    }

    #[test]
    fn engine_fingerprint_unknown_flavor_binds_strictly_to_blake3() {
        let a = EngineFingerprint::test_fixture("unknown-1", ShaderReplaceFlavor::Unknown);
        let b = EngineFingerprint::test_fixture("unknown-2", ShaderReplaceFlavor::Unknown);
        assert_ne!(a.canonical_v2_digest(), b.canonical_v2_digest());
        assert!(!a.same_cache_compat(&b));
        assert!(!a.same_executable(&b));
        assert!(a.same_cache_compat(&a));
        assert!(a.same_executable(&a));
    }

    #[test]
    fn engine_fingerprint_flavor_swap_and_shader_replace_change_v2_digest() {
        let std_fp = EngineFingerprint::test_fixture("same-bin", ShaderReplaceFlavor::Standard);
        let diag_fp = EngineFingerprint::test_fixture("same-bin", ShaderReplaceFlavor::Diagnostics);
        assert_ne!(std_fp.canonical_v2_digest(), diag_fp.canonical_v2_digest());
        assert!(!std_fp.same_cache_compat(&diag_fp));
        assert!(!std_fp.same_executable(&diag_fp));

        let mut dirs_a = std_fp.clone();
        dirs_a.shader_replace.source = "dirs".to_owned();
        dirs_a.shader_replace.content_hex = "11".repeat(32);
        dirs_a.digest = dirs_a.canonical_v2_digest();
        let mut dirs_b = dirs_a.clone();
        dirs_b.shader_replace.content_hex = "22".repeat(32);
        dirs_b.digest = dirs_b.canonical_v2_digest();

        assert!(!std_fp.same_cache_compat(&dirs_a));
        assert!(!dirs_a.same_cache_compat(&dirs_b));
        assert!(!dirs_a.same_executable(&dirs_b));
    }

    #[test]
    fn is_cache_key_var_covers_all_shader_switches() {
        let switches = [
            "VSV_LOOP_REPORT",
            "VSV_SHADER_LOOP_LIMIT",
        ];
        let base_fp = EnvProfile::default().fingerprint();
        for key in switches {
            assert!(is_cache_key_var(key), "{key} must be a cache-key var");
            let mut env = EnvProfile::default();
            env.set(key, "1", Provenance::Env);
            assert_ne!(env.fingerprint(), base_fp, "{key} must affect EnvProfile::fingerprint");
        }
        assert!(is_cache_key_var("VSV_VK_DESCBUF"));
        assert!(is_cache_key_var("VSV_CACHE_DIR"));
        assert!(is_cache_key_var("VSV_PIPELINE_CACHE_DIR"));
        assert!(is_cache_key_var("VSV_SHADER_REPLACE"));
        assert!(is_cache_key_var("VSV_KEEP_GRAPHICS_PIPELINES"));
        assert!(!is_cache_key_var("VSV_FRAME_RATE"));
        assert!(!is_cache_key_var("VSV_LOADING_FPS_CAP"));
    }

    #[test]
    fn player_settings_category_resets_partition_all_fields() {
        let mut s = PlayerSettings {
            console: Choice::Known(ConsoleProfile::SeriesS),
            frame_rate: Choice::Known(FrameCap::Fps60),
            loading_fps_cap: Choice::Known(LoadingFpsCap::Fps120),
            sync_interval: Choice::Known("2".to_owned()),
            upscaler: Choice::Known(Upscaler::Dlss),
            upscaler_mode: Choice::Known(UpscalerMode::Quality),
            upscaler_sharpening: Choice::Known("0.5".to_owned()),
            scaling_mode: Choice::Known("3/4".to_owned()),
            frame_generation: Choice::Known("2x".to_owned()),
            frame_generator: Choice::Known("dlss".to_owned()),
            fg_backend: Choice::Known("streamline".to_owned()),
            mfg_unlocker: Choice::Known(true),
            reflex: Choice::Known("boost".to_owned()),
            texture_detail: Choice::Known("1 level down".to_owned()),
            taa: Choice::Known("1".to_owned()),
            display_mode: Choice::Known(DisplayMode::Borderless),
            resolution: Choice::Known("2560x1440".to_owned()),
            stretch: Choice::Known(true),
            exposure: Choice::Known("+0.5".to_owned()),
            gamma: Choice::Known("15".to_owned()),
            motion_blur: Choice::Known("off".to_owned()),
            motion_blur_limit: Choice::Known("16".to_owned()),
            motion_blur_scale: Choice::Known("1".to_owned()),
            language: Choice::Known("de".to_owned()),
            controls: Choice::Known("mnk".to_owned()),
            prompts: Choice::Known("keys".to_owned()),
            ds_triggers: Choice::Known("0".to_owned()),
            first_person: Choice::Known("on".to_owned()),
            hud: Choice::Known(HudMode::Detailed),
            advisor: Choice::Known(false),
            panel_corner: Choice::Known("top-right".to_owned()),
            panel_scale: Choice::Known("110".to_owned()),
            panel_opacity: Choice::Known("75".to_owned()),
            panel_small_detail: Choice::Known(false),
            hud_placement: Choice::Known("screen edges".to_owned()),
            hud_scale: Choice::Known("125%".to_owned()),
            nvapi_cvv: Choice::Known("on".to_owned()),
            keep_graphics_pipelines: Choice::Known("on".to_owned()),
            pipeline_cache_dir: Some("/cache/pso".to_owned()),
            card_budget_ini: Choice::Known(8192),
            stream_budget_ini: Choice::Known(4096),
        };

        s.reset_category(SettingsTab::Performance);
        assert_eq!(s.console, Choice::Default);
        assert_eq!(s.loading_fps_cap, Choice::Default);
        assert_eq!(s.taa, Choice::Default);
        assert_eq!(s.display_mode, Choice::Known(DisplayMode::Borderless));
        assert_eq!(s.controls, Choice::Known("mnk".to_owned()));
        assert_eq!(s.hud, Choice::Known(HudMode::Detailed));
        assert_eq!(s.nvapi_cvv, Choice::Known("on".to_owned()));

        s.reset_category(SettingsTab::Display);
        assert_eq!(s.display_mode, Choice::Default);
        assert_eq!(s.language, Choice::Default);
        assert_eq!(s.controls, Choice::Known("mnk".to_owned()));

        s.reset_category(SettingsTab::Controls);
        assert_eq!(s.controls, Choice::Default);
        assert_eq!(s.first_person, Choice::Default);
        assert_eq!(s.hud, Choice::Known(HudMode::Detailed));

        s.reset_category(SettingsTab::Overlay);
        assert_eq!(s.hud, Choice::Default);
        assert_eq!(s.hud_scale, Choice::Default);
        assert_eq!(s.nvapi_cvv, Choice::Known("on".to_owned()));

        s.reset_category(SettingsTab::Advanced);
        assert_eq!(s, PlayerSettings::default());
    }

    #[test]
    fn shader_generation_serde_defaults_for_missing_fields() {
        let empty: ShaderGeneration = serde_json::from_str("{}").expect("deserialize empty");
        assert_eq!(empty, ShaderGeneration::default());
        let partial: ShaderGeneration =
            serde_json::from_str(r#"{"warmed_build_hex":"aa"}"#).expect("deserialize partial");
        assert_eq!(partial.journal_gen, None);
        assert_eq!(partial.warmed_build_hex.as_deref(), Some("aa"));
    }

    #[test]
    fn env_profile_remove_drops_only_matching_key() {
        let mut env = EnvProfile::default();
        env.set("VSV_PRELOAD_PIPELINES", "0", Provenance::Launcher);
        env.set("VSV_LOG", "info", Provenance::Launcher);
        assert!(env.remove("VSV_PRELOAD_PIPELINES"));
        assert!(!env.remove("VSV_PRELOAD_PIPELINES"));
        assert_eq!(env.get("VSV_PRELOAD_PIPELINES"), None);
        assert_eq!(env.get("VSV_LOG"), Some(&OsString::from("info")));
    }

    #[test]
    fn pipeline_scope_whitespace_parsing_matches_engine() {
        let mut preload_unicode = EnvProfile::default();
        preload_unicode.set("VSV_PRELOAD", "\u{00A0}1\u{00A0}", Provenance::Env);
        assert_eq!(
            PipelineScope::Bounded.effective(&preload_unicode, true),
            PipelineScope::Full
        );
        assert_eq!(
            PipelineScope::effective_from_launched_env(&preload_unicode, true),
            PipelineScope::Full
        );

        let mut pipelines_unicode = EnvProfile::default();
        pipelines_unicode.set(
            "VSV_PRELOAD_PIPELINES",
            "\u{00A0}0\u{00A0}",
            Provenance::Env,
        );
        assert_eq!(
            PipelineScope::Bounded.effective(&pipelines_unicode, true),
            PipelineScope::Full
        );
        assert_eq!(
            PipelineScope::effective_from_launched_env(&pipelines_unicode, true),
            PipelineScope::Full
        );
    }

    #[test]
    fn phase_and_prewarm_fraction_prefer_bytecode_weights_when_present() {
        let count_only = PhaseProgress { done: 28, total: 1000 };
        assert_eq!(count_only.weighted_fraction(PhaseProgress::default()), Some(0.028));
        assert_eq!(
            count_only.weighted_fraction(PhaseProgress { done: 50_000, total: 100_000 }),
            Some(0.5)
        );
        assert_eq!(PhaseProgress::default().weighted_fraction(PhaseProgress::default()), None);

        let mut p = PrewarmProgress {
            resolve: count_only,
            resolve_bytes: PhaseProgress { done: 50_000, total: 100_000 },
            ..PrewarmProgress::default()
        };
        assert_eq!(p.fraction(), Some(0.10));
        assert_eq!(p.percent(), Some(10));

        p.resolve.done = p.resolve.total;
        p.resolve_bytes.done = p.resolve_bytes.total;
        p.scheduled = true;
        p.phases[0] = PhaseProgress { done: 28, total: 1000 };
        p.phase_bytes[0] = PhaseProgress { done: 50_000, total: 100_000 };
        assert!((p.fraction().unwrap() - 0.60).abs() < 1e-5, "{:?}", p.fraction());
    }

    #[test]
    fn nonzero_resolve_progress_never_displays_zero_and_stays_monotonic_on_schedule() {
        let mut p = PrewarmProgress {
            current: Some(PrewarmPhase::ResolveShaders),
            resolve: PhaseProgress { done: 0, total: 1000 },
            resolve_bytes: PhaseProgress { done: 0, total: 100_000 },
            ..PrewarmProgress::default()
        };
        assert_eq!(p.percent(), Some(0));
        assert_eq!(p.active_totals(), (0, 1000));

        p.resolve.done = 1;
        p.resolve_bytes.done = 100;
        assert_eq!(p.percent(), Some(1));
        assert_eq!(p.active_totals(), (1, 1000));

        let mut last = p.percent().unwrap();
        for (done, bytes) in [(42, 25_000), (500, 50_000), (1000, 100_000)] {
            p.resolve.done = done;
            p.resolve_bytes.done = bytes;
            let pct = p.percent().unwrap();
            assert!(pct >= last, "resolve percent went backwards: {last} -> {pct}");
            last = pct;
        }
        assert_eq!(last, 20);

        p.scheduled = true;
        p.current = Some(PrewarmPhase::Compute);
        p.phases[0] = PhaseProgress { done: 0, total: 500 };
        let at_schedule = p.percent().unwrap();
        assert!(at_schedule >= last, "percent dropped on schedule: {last} -> {at_schedule}");
        assert_eq!(at_schedule, 20);
        assert_eq!(p.active_totals(), (0, 500));
    }

    #[test]
    fn drawn_phase_fraction_combines_monolithic_and_gpl_seal_without_pinning_at_100() {
        let mut p = PrewarmProgress {
            scheduled: true,
            phases: [
                PhaseProgress { done: 0, total: 0 },
                PhaseProgress { done: 0, total: 0 },
                PhaseProgress { done: 0, total: 0 },
                PhaseProgress { done: 10, total: 100 },
            ],
            phase_bytes: [
                PhaseProgress::default(),
                PhaseProgress::default(),
                PhaseProgress::default(),
                PhaseProgress { done: 50_000, total: 50_000 },
            ],
            drawn_mono: PhaseProgress { done: 10, total: 10 },
            ..PrewarmProgress::default()
        };
        assert!((p.fraction().unwrap() - 0.10).abs() < 1e-5, "{:?}", p.fraction());
        assert_eq!(p.percent(), Some(10));

        p.drawn_seal = PhaseProgress { done: 45, total: 90 };
        p.phases[3].done = 55;
        assert!((p.fraction().unwrap() - 0.55).abs() < 1e-5, "{:?}", p.fraction());
        assert_eq!(p.percent(), Some(55));

        p.drawn_seal_bytes = PhaseProgress { done: 72_000, total: 90_000 };
        assert!((p.fraction().unwrap() - 0.82).abs() < 1e-5, "{:?}", p.fraction());

        p.drawn_seal.done = 90;
        p.drawn_seal_bytes.done = 90_000;
        p.phases[3].done = 100;
        assert_eq!(p.percent(), Some(100));
    }
}
