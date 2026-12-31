use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use anyhow::Result;
use vesuvite_core::Config;
use vesuvite_core::config::{PipelinesFrom, cache_dir_at, pipelines_override};

#[cfg(test)]
std::thread_local! {
    static TITLE_INFO_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_title_info_reads() {
    TITLE_INFO_READS.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn title_info_reads() -> usize {
    TITLE_INFO_READS.with(|c| c.get())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TitleInfo {
    pub dir: PathBuf,
    pub title: vesuvite_hle::runtime::Title,
    pub manifest_present: bool,
}

const MANIFEST_NAME: &str = "MicrosoftGame.config";

fn find_manifest_path(dir: &Path) -> Option<PathBuf> {
    let exact = dir.join(MANIFEST_NAME);
    if exact.is_file() {
        return Some(exact);
    }
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            (name.eq_ignore_ascii_case(MANIFEST_NAME) && entry.path().is_file())
                .then(|| (name, entry.path()))
        })
        .min_by(|a, b| a.0.cmp(&b.0))
        .map(|(_, path)| path)
}

impl TitleInfo {
    pub(crate) fn read(dir: &Path) -> TitleInfo {
        Self::load(dir, find_manifest_path(dir))
    }

    fn load(dir: &Path, manifest_path: Option<PathBuf>) -> TitleInfo {
        #[cfg(test)]
        TITLE_INFO_READS.with(|c| c.set(c.get() + 1));
        match manifest_path.map(std::fs::read_to_string) {
            Some(Ok(manifest)) => TitleInfo {
                dir: dir.to_path_buf(),
                title: vesuvite_hle::runtime::Title::from_manifest(&manifest),
                manifest_present: true,
            },
            Some(Err(_)) | None => TitleInfo {
                dir: dir.to_path_buf(),
                title: vesuvite_hle::runtime::Title::from_manifest(""),
                manifest_present: false,
            },
        }
    }

    pub(crate) fn read_if_manifest(dir: &Path) -> Option<TitleInfo> {
        find_manifest_path(dir)
            .map(|path| Self::load(dir, Some(path)))
            .filter(|info| info.manifest_present)
    }

    pub(crate) fn settings_path(&self, cfg: &Config) -> PathBuf {
        cfg.data_dir.join(format!("{:08X}", self.title.id)).join("settings.ini")
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct StartupEnv {
    pub pipeline_cache_dir: Option<OsString>,
    pub keep_graphics_pipelines: Option<OsString>,
    /// A headless run writes into its private copy of the cache alone, whatever the settings name.
    pub headless: bool,
}

impl StartupEnv {
    pub(crate) fn from_process() -> Self {
        Self {
            pipeline_cache_dir: std::env::var_os("VSV_PIPELINE_CACHE_DIR"),
            keep_graphics_pipelines: std::env::var_os("VSV_KEEP_GRAPHICS_PIPELINES"),
            headless: crate::headless::is_on(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PipelinesProvenance {
    Env,
    Settings(PathBuf),
    Default,
}

impl PipelinesProvenance {
    pub(crate) fn label(&self) -> String {
        match self {
            Self::Env => "VSV_PIPELINE_CACHE_DIR".to_owned(),
            Self::Settings(path) => format!("pipeline_cache_dir in {}", path.display()),
            Self::Default => "default".to_owned(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VkStartup {
    pub shaders: PathBuf,
    pub pipelines: PathBuf,
    pub provenance: PipelinesProvenance,
    pub keep_graphics_pipelines: bool,
}

impl VkStartup {
    pub(crate) fn resolve(
        cfg: &Config,
        title: Option<&TitleInfo>,
        env: &StartupEnv,
    ) -> Result<VkStartup> {
        let shaders = cfg.cache_subdir("shaders")?;
        let settings = title
            .filter(|info| info.manifest_present)
            .map(|info| info.settings_path(cfg));
        let keep_setting = settings
            .as_deref()
            .and_then(|path| vesuvite_hle::settings::layer_value(path, "keep_graphics_pipelines"));
        let keep_graphics_pipelines = keep_graphics_pipelines(
            env.keep_graphics_pipelines.as_deref(),
            keep_setting.as_deref(),
        );

        let pipe_setting = settings
            .as_deref()
            .and_then(|path| vesuvite_hle::settings::layer_value(path, "pipeline_cache_dir"));
        let asked = pipelines_override(env.pipeline_cache_dir.as_deref(), pipe_setting.as_deref());
        if let (true, Some((dir, PipelinesFrom::Settings))) = (env.headless, &asked) {
            tracing::warn!(
                "headless: pipeline_cache_dir = {} in the settings is not used: this run has only the pipelines of the cache's own folder and compiles the rest itself",
                dir.display()
            );
        }
        if let Some((dir, from)) = asked.filter(|(_, from)| !env.headless || *from == PipelinesFrom::Env) {
            let provenance = match from {
                PipelinesFrom::Env => PipelinesProvenance::Env,
                PipelinesFrom::Settings => PipelinesProvenance::Settings(
                    settings.expect("settings provenance requires a title settings path"),
                ),
            };
            match cache_dir_at(&dir) {
                Ok(pipelines) => {
                    return Ok(VkStartup {
                        shaders,
                        pipelines,
                        provenance,
                        keep_graphics_pipelines,
                    });
                }
                Err(e) => tracing::warn!(
                    "pipeline cache: {} (from {}) cannot be used ({e:#}); the cache's pipelines folder is used",
                    dir.display(),
                    provenance.label()
                ),
            }
        }

        let pipelines = cfg.cache_subdir("pipelines")?;
        Ok(VkStartup {
            shaders,
            pipelines,
            provenance: PipelinesProvenance::Default,
            keep_graphics_pipelines,
        })
    }

    pub(crate) fn install(&self) -> Result<()> {
        vesuvite_gpu::pipeline::configure_graphics_pipeline_residency(self.keep_graphics_pipelines);
        vesuvite_gpu::pipeline::use_pipeline_cache(self.pipelines.clone());
        vesuvite_gpu::shader_cache::use_shader_cache(self.shaders.clone());
        vesuvite_gpu::shader_replace::open().map_err(anyhow::Error::msg)?;
        vesuvite_gpu::shader_replace::complete()?;
        Ok(())
    }

    pub(crate) fn describe(&self) -> String {
        format!(
            "pipelines      kept in {} (from {})",
            self.pipelines.display(),
            self.provenance.label()
        )
    }
}

pub(crate) fn keep_graphics_pipelines(env: Option<&OsStr>, setting: Option<&str>) -> bool {
    env.map_or(setting == Some("on"), |value| value == "1")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-vk-startup-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        dir
    }

    fn write_manifest(dir: &Path, title_id: &str, storage_mb: u64) {
        let xml = format!(
            "<Game><TitleId>{title_id}</TitleId><PersistentLocalStorage><SizeMB>{storage_mb}</SizeMB></PersistentLocalStorage></Game>"
        );
        std::fs::write(dir.join("MicrosoftGame.config"), xml).expect("write manifest");
    }

    fn write_settings(cfg: &Config, title_id: u32, body: &str) -> PathBuf {
        let path = cfg.data_dir.join(format!("{title_id:08X}")).join("settings.ini");
        std::fs::create_dir_all(path.parent().expect("settings parent")).expect("create settings dir");
        std::fs::write(&path, body).expect("write settings.ini");
        path
    }

    #[test]
    fn residency_is_opt_in_and_environment_overrides_the_settings_file() {
        assert!(!keep_graphics_pipelines(None, None));
        assert!(!keep_graphics_pipelines(None, Some("default")));
        assert!(!keep_graphics_pipelines(None, Some("off")));
        assert!(keep_graphics_pipelines(None, Some("on")));
        assert!(keep_graphics_pipelines(Some(OsStr::new("1")), Some("off")));
        assert!(!keep_graphics_pipelines(Some(OsStr::new("0")), Some("on")));
        assert!(!keep_graphics_pipelines(Some(OsStr::new("invalid")), Some("on")));
    }

    #[test]
    fn resolve_precedence_env_beats_settings_beats_default() {
        let root = scratch("precedence");
        let cfg = Config {
            game_dir: Some(root.join("game")),
            cache_dir: root.join("cache"),
            data_dir: root.join("data"),
        };
        let game_dir = root.join("game");
        std::fs::create_dir_all(&game_dir).expect("create game dir");
        write_manifest(&game_dir, "4B4E0864", 64);

        let info = TitleInfo::read(&game_dir);
        assert_eq!(info.title.id, 0x4B4E_0864);
        assert_eq!(info.title.storage_bytes, 64 << 20);

        let default_res = VkStartup::resolve(&cfg, Some(&info), &StartupEnv::default())
            .expect("default resolve");
        assert_eq!(default_res.shaders, cfg.cache_dir.join("shaders"));
        assert_eq!(default_res.pipelines, cfg.cache_dir.join("pipelines"));
        assert_eq!(default_res.provenance, PipelinesProvenance::Default);
        assert!(!default_res.keep_graphics_pipelines);

        let settings_pipelines = root.join("from-settings");
        let settings_path = write_settings(
            &cfg,
            info.title.id,
            &format!(
                "pipeline_cache_dir = {}\nkeep_graphics_pipelines = on\n",
                settings_pipelines.display()
            ),
        );
        let settings_res = VkStartup::resolve(&cfg, Some(&info), &StartupEnv::default())
            .expect("settings resolve");
        assert_eq!(settings_res.pipelines, std::path::absolute(&settings_pipelines).unwrap());
        assert_eq!(settings_res.provenance, PipelinesProvenance::Settings(settings_path.clone()));
        assert!(settings_res.keep_graphics_pipelines);

        let env_pipelines = root.join("from-env");
        let env = StartupEnv {
            pipeline_cache_dir: Some(env_pipelines.as_os_str().to_os_string()),
            keep_graphics_pipelines: Some(OsString::from("0")),
            headless: false,
        };
        let env_res = VkStartup::resolve(&cfg, Some(&info), &env).expect("env resolve");
        assert_eq!(env_res.pipelines, std::path::absolute(&env_pipelines).unwrap());
        assert_eq!(env_res.provenance, PipelinesProvenance::Env);
        assert!(!env_res.keep_graphics_pipelines);

        // The settings name the owner's own pipelines; the cache's folder is by then the private copy, or its `-dev`
        // sibling for a build that is no release.
        std::fs::remove_dir_all(&settings_pipelines).expect("remove the folder");
        let copy = Config { cache_dir: root.join("headless/cache-dev"), ..cfg.clone() };
        let headless = StartupEnv { headless: true, ..StartupEnv::default() };
        let headless_res = VkStartup::resolve(&copy, Some(&info), &headless).expect("headless resolve");
        assert_eq!(headless_res.pipelines, copy.cache_dir.join("pipelines"));
        assert_eq!(headless_res.provenance, PipelinesProvenance::Default);
        assert!(headless_res.keep_graphics_pipelines, "the other settings hold");
        assert!(!settings_pipelines.exists(), "the owner's folder is not touched");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_invalid_env_or_settings_dir_falls_back_to_default() {
        let root = scratch("invalid-paths");
        let cfg = Config {
            game_dir: None,
            cache_dir: root.join("cache"),
            data_dir: root.join("data"),
        };
        let blocker = root.join("not-a-dir");
        std::fs::write(&blocker, b"file").expect("write blocker file");
        let unusable = blocker.join("pipelines");

        let env = StartupEnv {
            pipeline_cache_dir: Some(unusable.as_os_str().to_os_string()),
            keep_graphics_pipelines: None,
            headless: false,
        };
        let from_bad_env = VkStartup::resolve(&cfg, None, &env).expect("fallback on bad env");
        assert_eq!(from_bad_env.pipelines, cfg.cache_dir.join("pipelines"));
        assert_eq!(from_bad_env.provenance, PipelinesProvenance::Default);

        let game_dir = root.join("game");
        std::fs::create_dir_all(&game_dir).expect("create game dir");
        write_manifest(&game_dir, "12345678", 16);
        let info = TitleInfo::read(&game_dir);
        write_settings(
            &cfg,
            info.title.id,
            &format!("pipeline_cache_dir = {}\n", unusable.display()),
        );
        let from_bad_settings = VkStartup::resolve(&cfg, Some(&info), &StartupEnv::default())
            .expect("fallback on bad settings");
        assert_eq!(from_bad_settings.pipelines, cfg.cache_dir.join("pipelines"));
        assert_eq!(from_bad_settings.provenance, PipelinesProvenance::Default);

        let _ = std::fs::remove_dir_all(&root);
    }

    fn write_named_manifest(dir: &Path, file_name: &str, title_id: &str) {
        let xml = format!("<Game><TitleId>{title_id}</TitleId></Game>");
        std::fs::write(dir.join(file_name), xml).expect("write named manifest");
    }

    #[cfg(unix)]
    #[test]
    fn manifest_lookup_accepts_capital_c_config() {
        let dir = scratch("manifest-capital-c");
        write_named_manifest(&dir, "MicrosoftGame.Config", "4B4E0864");

        assert_eq!(find_manifest_path(&dir), Some(dir.join("MicrosoftGame.Config")));
        let read = TitleInfo::read(&dir);
        assert!(read.manifest_present);
        assert_eq!(read.title.id, 0x4B4E_0864);
        let gated = TitleInfo::read_if_manifest(&dir).expect("manifest found");
        assert_eq!(gated, read);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn manifest_lookup_accepts_all_lowercase() {
        let dir = scratch("manifest-lowercase");
        write_named_manifest(&dir, "microsoftgame.config", "12345678");

        assert_eq!(find_manifest_path(&dir), Some(dir.join("microsoftgame.config")));
        let read = TitleInfo::read(&dir);
        assert!(read.manifest_present);
        assert_eq!(read.title.id, 0x1234_5678);
        let gated = TitleInfo::read_if_manifest(&dir).expect("manifest found");
        assert_eq!(gated, read);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn manifest_lookup_prefers_exact_name_over_other_casings() {
        let dir = scratch("manifest-exact-wins");
        write_named_manifest(&dir, "MicrosoftGame.config", "00000001");
        write_named_manifest(&dir, "MICROSOFTGAME.CONFIG", "00000002");

        assert_eq!(find_manifest_path(&dir), Some(dir.join("MicrosoftGame.config")));
        assert_eq!(TitleInfo::read(&dir).title.id, 1);
        assert_eq!(TitleInfo::read_if_manifest(&dir).expect("manifest").title.id, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn manifest_lookup_picks_lexicographically_smallest_non_exact_name() {
        let dir = scratch("manifest-smallest");
        write_named_manifest(&dir, "microsoftgame.config", "00000003");
        write_named_manifest(&dir, "MicrosoftGame.Config", "00000002");
        write_named_manifest(&dir, "MICROSOFTGAME.CONFIG", "00000001");

        assert_eq!(find_manifest_path(&dir), Some(dir.join("MICROSOFTGAME.CONFIG")));
        assert_eq!(TitleInfo::read(&dir).title.id, 1);
        assert_eq!(TitleInfo::read_if_manifest(&dir).expect("manifest").title.id, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_manifest_reads_as_absent_and_skips_the_read_counter_when_gated() {
        let dir = scratch("manifest-missing");

        assert_eq!(find_manifest_path(&dir), None);
        reset_title_info_reads();
        assert!(TitleInfo::read_if_manifest(&dir).is_none());
        assert_eq!(title_info_reads(), 0);
        let read = TitleInfo::read(&dir);
        assert!(!read.manifest_present);
        assert_eq!(read.dir, dir);
        assert_eq!(title_info_reads(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_lookup_ignores_directory_named_like_the_manifest() {
        let dir = scratch("manifest-dir-ignored");
        std::fs::create_dir(dir.join("MicrosoftGame.Config")).expect("create decoy dir");

        assert_eq!(find_manifest_path(&dir), None);
        assert!(TitleInfo::read_if_manifest(&dir).is_none());
        assert!(!TitleInfo::read(&dir).manifest_present);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exact_manifest_read_counts_once_per_call() {
        let dir = scratch("manifest-read-count");
        write_manifest(&dir, "4B4E0864", 8);

        reset_title_info_reads();
        assert!(TitleInfo::read_if_manifest(&dir).is_some());
        assert_eq!(title_info_reads(), 1);
        TitleInfo::read(&dir);
        assert_eq!(title_info_reads(), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn provenance_strings_and_describe_are_pinned() {
        let settings_path = PathBuf::from("/tmp/data/12345678/settings.ini");
        assert_eq!(PipelinesProvenance::Env.label(), "VSV_PIPELINE_CACHE_DIR");
        assert_eq!(
            PipelinesProvenance::Settings(settings_path.clone()).label(),
            format!("pipeline_cache_dir in {}", settings_path.display())
        );
        assert_eq!(PipelinesProvenance::Default.label(), "default");

        let startup = VkStartup {
            shaders: PathBuf::from("/tmp/cache/shaders"),
            pipelines: PathBuf::from("/tmp/custom-pipelines"),
            provenance: PipelinesProvenance::Settings(settings_path.clone()),
            keep_graphics_pipelines: false,
        };
        assert_eq!(
            startup.describe(),
            format!(
                "pipelines      kept in /tmp/custom-pipelines (from pipeline_cache_dir in {})",
                settings_path.display()
            )
        );
    }
}
