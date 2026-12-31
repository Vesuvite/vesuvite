use std::collections::BTreeMap;
use std::path::Path;

use ash::vk;
use serde::{Deserialize, Serialize};

use crate::gpu::{VENDOR_AMD, VENDOR_NVIDIA};

use super::{compute, graphics, manifest};

/// Host driver and loader switches; a disk-cache switch only moves or resizes a cache.
const HOST_ENV_PREFIXES: [&str; 8] = ["RADV_", "ACO_", "AMD_", "MESA_", "NIR_", "VK_", "__GL_", "__VK_"];
const TRANSLATOR_ENV: [&str; 2] = ["VSV_SPIRV_VAL_CLI", "VSV_V2_VERIFY_EACH_PASS"];

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GpuIdentity {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub driver_id: i32,
    pub driver_name: String,
    pub driver_info: String,
    pub pipeline_cache_uuid: [u8; vk::UUID_SIZE],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum StaleReason {
    NoKey,
    Binary,
    Gpus,
    Settings,
}

impl StaleReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoKey => "no run key",
            Self::Binary => "another test binary",
            Self::Gpus => "another GPU or driver",
            Self::Settings => "other replay settings",
        }
    }
}

/// What a verdict depends on besides the pipeline id, each part a BLAKE3 digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunKey {
    pub binary: String,
    pub gpus: String,
    pub settings: String,
}

fn digest(value: &impl Serialize) -> String {
    let bytes = serde_json::to_vec(value).expect("run key parts serialize to JSON");
    blake3::hash(&bytes).to_hex().to_string()
}

impl RunKey {
    pub fn new(binary: String, gpus: &[GpuIdentity], settings: &BTreeMap<String, String>) -> Self {
        Self {
            binary,
            gpus: digest(&gpus),
            settings: digest(settings),
        }
    }

    /// `shaders_sha256` names the loaded shader catalog: a record's id is only the hash of a shader looked up there.
    pub fn current(shaders_sha256: &str) -> Result<Self, String> {
        let gpus = replay_gpus()?;
        let settings = replay_settings(shaders_sha256)?;
        let key = Self::new(running_binary_digest()?, &gpus, &settings);
        eprintln!(
            "[playtest_replay] run key: binary={} gpus={gpus:?} settings={settings:?}",
            key.binary
        );
        Ok(key)
    }

    /// Why a record stored under `stored` is not a result of this run, or `None` when it is.
    pub fn stale_reason(&self, stored: Option<&RunKey>) -> Option<StaleReason> {
        let Some(stored) = stored else {
            return Some(StaleReason::NoKey);
        };
        if stored.binary != self.binary {
            Some(StaleReason::Binary)
        } else if stored.gpus != self.gpus {
            Some(StaleReason::Gpus)
        } else if stored.settings != self.settings {
            Some(StaleReason::Settings)
        } else {
            None
        }
    }
}

fn running_binary_digest() -> Result<String, String> {
    // Unlike the `current_exe` path, this opens the running image even after a rebuild replaced the file.
    const SELF_EXE: &str = "/proc/self/exe";
    let file = std::fs::File::open(SELF_EXE).map_err(|e| format!("open {SELF_EXE}: {e}"))?;
    let mut hasher = blake3::Hasher::new();
    hasher
        .update_reader(file)
        .map_err(|e| format!("hash {SELF_EXE}: {e}"))?;
    Ok(hasher.finalize().to_hex().to_string())
}

fn is_verdict_env(name: &str) -> bool {
    vesuvite_shader::SWITCHES.contains(&name)
        || TRANSLATOR_ENV.contains(&name)
        || (HOST_ENV_PREFIXES.iter().any(|p| name.starts_with(p)) && !name.contains("_CACHE"))
}

fn verdict_env(vars: impl IntoIterator<Item = (String, String)>) -> BTreeMap<String, String> {
    vars.into_iter().filter(|(name, _)| is_verdict_env(name)).collect()
}

fn replay_settings(shaders_sha256: &str) -> Result<BTreeMap<String, String>, String> {
    let mut settings = verdict_env(
        std::env::vars_os().map(|(k, v)| (k.to_string_lossy().into_owned(), v.to_string_lossy().into_owned())),
    );
    settings.insert("shader_catalog".into(), shaders_sha256.to_owned());
    settings.insert("compute_repeats".into(), compute::playtest_repeats().to_string());
    settings.insert("graphics_repeats".into(), graphics::env_repeats().to_string());
    settings.insert("graphics_seeds".into(), graphics::env_seeds().to_string());
    settings.insert("replacements".into(), replacements_digest(&manifest::replacement_dir())?);
    Ok(settings)
}

/// Content digest of the top-level files in the replacement directory: a replacement record's id names only the shader it replaces.
fn replacements_digest(dir: &Path) -> Result<String, String> {
    let err = |e: std::io::Error| format!("hash replacement directory {}: {e}", dir.display());
    let mut files = BTreeMap::new();
    for item in std::fs::read_dir(dir).map_err(err)? {
        let item = item.map_err(err)?;
        if item.file_type().map_err(err)?.is_file() {
            let bytes = std::fs::read(item.path()).map_err(err)?;
            files.insert(
                item.file_name().to_string_lossy().into_owned(),
                blake3::hash(&bytes).to_hex().to_string(),
            );
        }
    }
    Ok(digest(&files))
}

/// Every NVIDIA and AMD device the replay sessions choose from; equal vendors keep the enumeration order that choice follows.
fn replay_gpus() -> Result<Vec<GpuIdentity>, String> {
    let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("load Vulkan for the run key: {e}"))?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    let instance = unsafe { entry.create_instance(&info, None) }
        .map_err(|e| format!("create Vulkan instance for the run key: {e}"))?;
    let gpus = enumerate_gpus(&instance);
    unsafe { instance.destroy_instance(None) };
    let mut gpus = gpus?;
    gpus.sort_by_key(|g| g.vendor_id);
    if gpus.is_empty() {
        return Err("no NVIDIA or AMD Vulkan device to identify for the run key".into());
    }
    Ok(gpus)
}

fn enumerate_gpus(instance: &ash::Instance) -> Result<Vec<GpuIdentity>, String> {
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("enumerate Vulkan devices for the run key: {e}"))?;
    let mut gpus = Vec::new();
    for pd in devices {
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
        unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
        let props = p2.properties;
        if ![VENDOR_NVIDIA, VENDOR_AMD].contains(&props.vendor_id) {
            continue;
        }
        let text = |s: Result<&std::ffi::CStr, std::ffi::FromBytesUntilNulError>| {
            s.map(|s| s.to_string_lossy().into_owned())
                .map_err(|e| format!("Vulkan device identity string: {e}"))
        };
        gpus.push(GpuIdentity {
            name: text(props.device_name_as_c_str())?,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            driver_version: props.driver_version,
            driver_id: driver.driver_id.as_raw(),
            driver_name: text(driver.driver_name_as_c_str())?,
            driver_info: text(driver.driver_info_as_c_str())?,
            pipeline_cache_uuid: props.pipeline_cache_uuid,
        });
    }
    Ok(gpus)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu() -> GpuIdentity {
        GpuIdentity {
            name: "NVIDIA GeForce RTX 4090".into(),
            vendor_id: VENDOR_NVIDIA,
            device_id: 0x2684,
            driver_version: 1,
            driver_id: 4,
            driver_name: "NVIDIA".into(),
            driver_info: "620.85".into(),
            pipeline_cache_uuid: [7; vk::UUID_SIZE],
        }
    }

    fn settings(repeats: &str) -> BTreeMap<String, String> {
        [("compute_repeats".to_owned(), repeats.to_owned())].into()
    }

    #[test]
    fn stale_reason_names_the_part_that_changed() {
        let key = RunKey::new("a".into(), &[gpu()], &settings("8"));
        assert_eq!(key.stale_reason(Some(&key.clone())), None);
        assert_eq!(key.stale_reason(None), Some(StaleReason::NoKey));
        let rebuilt = RunKey::new("b".into(), &[gpu()], &settings("8"));
        assert_eq!(key.stale_reason(Some(&rebuilt)), Some(StaleReason::Binary));
        let reconfigured = RunKey::new("a".into(), &[gpu()], &settings("2"));
        assert_eq!(key.stale_reason(Some(&reconfigured)), Some(StaleReason::Settings));

        for changed in [
            GpuIdentity { name: "other".into(), ..gpu() },
            GpuIdentity { vendor_id: VENDOR_AMD, ..gpu() },
            GpuIdentity { device_id: 1, ..gpu() },
            GpuIdentity { driver_version: 2, ..gpu() },
            GpuIdentity { driver_info: "621.00".into(), ..gpu() },
            GpuIdentity { pipeline_cache_uuid: [8; vk::UUID_SIZE], ..gpu() },
        ] {
            let other = RunKey::new("a".into(), &[changed.clone()], &settings("8"));
            assert_eq!(key.stale_reason(Some(&other)), Some(StaleReason::Gpus), "{changed:?}");
        }
    }

    #[test]
    fn verdict_env_keeps_translation_and_driver_switches_only() {
        let kept = verdict_env(
            [
                "VSV_SHADER_LOOP_LIMIT",
                "VSV_LOOP_REPORT",
                "RADV_DEBUG",
                "VK_INSTANCE_LAYERS",
                "__GL_SHADER_DISK_CACHE_SIZE",
                "MESA_SHADER_CACHE_DIR",
                "VSV_PLAYTEST_PROGRESS",
                "HOME",
            ]
            .map(|name| (name.to_owned(), "1".to_owned())),
        );
        let names: Vec<&str> = kept.keys().map(String::as_str).collect();
        assert_eq!(names, ["VSV_LOOP_REPORT", "VSV_SHADER_LOOP_LIMIT", "RADV_DEBUG", "VK_INSTANCE_LAYERS"]);
    }

    #[test]
    fn replacements_digest_follows_file_contents() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("vesuvite_playtest_run_key_{}_{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("0000000000000001.compute.spv"), b"one").unwrap();
        let first = replacements_digest(&dir).unwrap();
        assert_eq!(replacements_digest(&dir).unwrap(), first);
        std::fs::write(dir.join("0000000000000001.compute.spv"), b"two").unwrap();
        let second = replacements_digest(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_ne!(second, first);
        assert!(replacements_digest(&dir).is_err(), "a missing directory must not look like an empty one");
    }
}
