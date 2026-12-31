//! The game's form, asked of the engine: its own device, its own maker of pipelines and shader objects, and what it says of both. Nothing of the form is written down here a second time, so it cannot go out of step.

use std::sync::Arc;
use std::sync::atomic::AtomicU32;

use vesuvite_gpu_abi::HostBackend as _;
use vesuvite_gpu_vk::VulkanBackend;
use vesuvite_gpu_vk::descriptors::DescriptorManager;
use vesuvite_gpu_vk::device::VkDevice;
use vesuvite_gpu_vk::instance::VkInstance;
use vesuvite_gpu_vk::memory::MemoryManager;
use vesuvite_gpu_vk::pipeline::PipelineManager;
use vesuvite_gpu_vk::resource::ResourceStore;
use vesuvite_gpu_vk::upscale::query_ngx_required_extensions;

use super::final_set::{FinalSet, InBuffer};
use super::*;

/// In a folder that holds driver binaries of the replay's own. A folder with anything else in it is somebody's, and is refused.
const MARKER: &str = "of-the-replay";

/// What the engine says of the form it chose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameForm {
    /// The final set 0 is a plain descriptor set; else it lies in a descriptor buffer.
    pub plain_set: bool,
    pub compute_objects: bool,
    /// Draws are linked from libraries.
    pub linked: bool,
    /// They are optimised again behind the link, in the background.
    pub optimised_later: bool,
    /// The device's robustBufferAccess, robustBufferAccess2 and robustImageAccess2.
    pub robust: [bool; 3],
    /// The name of the store the engine keeps such pipelines in: driver, card and every choice that changes their code.
    pub store: String,
    pub driver: String,
    /// The commit the replay and the engine in it were built from, where the build said it (`VSV_VEPROF_COMMIT`).
    pub commit: &'static str,
    /// Modules that are not the game's own: with the loop report or the check of picks.
    pub modules: &'static str,
    /// The engine's own switches (`VSV_VK_*`) that were set for this turn, by name and value; a game run by default has none.
    pub switches: Vec<String>,
}

impl GameForm {
    /// Two results with the same name were made in the same form.
    pub fn name(&self) -> String {
        let chosen = self.plain_set && self.compute_objects && self.linked && self.switches.is_empty();
        let whose = if chosen { "the game's form" } else { "NOT THE GAME'S BY DEFAULT: the engine's form" };
        let switches = if self.switches.is_empty() { String::new() } else { format!(" with {}", self.switches.join(" ")) };
        format!("{whose} {} of engine {}{}{switches}", self.store, self.commit, self.modules)
    }

    pub fn line(&self) -> String {
        let yes = |on, yes, no| if on { yes } else { no };
        let layout = vesuvite_gpu_abi::records_layout::RecordsLayout::ours(self.plain_set);
        let arrays: Vec<String> = layout.arrays.iter().map(|a| format!("{} {:?}", a.count, a.kind)).collect();
        format!(
            "FORM {} | final set: {}, {} | compute programs: {} | draws: {}{} | the device's robustBufferAccess, 2, robustImageAccess2: {:?} | driver {}",
            self.name(),
            yes(self.plain_set, "a plain set", "in a descriptor buffer"),
            arrays.join(", "),
            yes(self.compute_objects, "shader objects", "pipelines"),
            yes(self.linked, "linked from libraries", "built whole"),
            yes(self.optimised_later, " and optimised behind it", ""),
            self.robust,
            self.driver,
        )
    }
}

/// The engine's parts that a replay needs, in the order in which they go.
pub struct GameParts {
    pub(super) pipelines: Arc<PipelineManager>,
    _descriptors: Arc<DescriptorManager>,
    _resources: Arc<ResourceStore>,
    _memory: Arc<MemoryManager>,
    pub(super) objects: Option<ash::ext::shader_object::Device>,
    pub device: Arc<VkDevice>,
    pub driver_floats: vesuvite_gpu_abi::DriverFloats,
    form: GameForm,
    /// Programs the driver compiled, and those that came from the store.
    made: [AtomicU32; 2],
    final_set: std::sync::OnceLock<Result<Mutex<FinalSet>, String>>,
    in_buffer: std::sync::OnceLock<Result<InBuffer, String>>,
}

/// The engine's switches among `vars`, in order of their names.
fn switches(vars: impl Iterator<Item = (String, String)>) -> Vec<String> {
    let mut set: Vec<String> = vars.filter(|(name, _)| name.starts_with("VSV_VK_")).map(|(name, value)| format!("{name}={value}")).collect();
    set.sort();
    set
}

/// Makes `store` the replay's own folder, or refuses one that is not.
fn own_folder(store: &Path) -> Result<(), String> {
    let at = |e: std::io::Error| format!("{}: {e}", store.display());
    std::fs::create_dir_all(store).map_err(at)?;
    if store.join(MARKER).exists() {
        return Ok(());
    }
    if std::fs::read_dir(store).map_err(at)?.next().is_some() {
        return Err(format!("{} holds files that are not the replay's: driver binaries go into a folder of its own", store.display()));
    }
    std::fs::write(store.join(MARKER), "driver binaries of a replay in the game's form\n").map_err(at)
}

impl GameParts {
    /// As `VulkanBackend::new_for_title` opens them for records, without a window and without the title's memory.
    /// `modules` is said in the form's name, and empty where they are the game's own.
    pub fn open(store: &Path, modules: &'static str) -> Result<Self, String> {
        own_folder(store)?;
        engine_log::listen();
        let no = |what: &'static str| move |e: vesuvite_gpu_abi::BackendError| format!("the engine's {what}: {e:?}");
        let (plain_set, driver_floats) = {
            // Only the whole backend says these two; it chooses by the same function as the device below.
            let backend = VulkanBackend::new_compile_only_for_title().map_err(no("backend for pipelines alone"))?;
            (backend.plain_records(), backend.capabilities().driver_floats)
        };
        let (instance_exts, device_exts) = query_ngx_required_extensions();
        let instance = VkInstance::new(&instance_exts).map_err(no("instance"))?;
        let device = VkDevice::new_for(instance, &device_exts, true).map_err(no("device"))?;
        let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
        let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
        let descriptors = Arc::new(DescriptorManager::new_compile_only(Arc::clone(&device), Arc::clone(&resources)).map_err(no("descriptors"))?);
        let pipelines = Arc::new(PipelineManager::new(Arc::clone(&device), Arc::clone(&descriptors)).map_err(no("pipelines"))?);
        pipelines.pipeline_cache_set_dir(store);
        let identity = pipelines.binary_store_identity().ok_or("the engine opened no store for driver binaries, so nothing names its form")?;
        let compute_objects = device.makes_compute_objects();
        let form = GameForm {
            plain_set,
            compute_objects,
            linked: device.has_gpl,
            optimised_later: device.gpl_lto_live,
            robust: [device.has_robust_buffer_access, device.has_robust_buffer_access2, device.has_robust_image_access2],
            store: identity.store_root.file_name().map(|n| n.to_string_lossy().into_owned()).ok_or("the engine's store has no name")?,
            driver: device.instance.driver_version.clone(),
            commit: option_env!("VSV_VEPROF_COMMIT").unwrap_or("(commit not said by the build)"),
            modules,
            switches: switches(std::env::vars()),
        };
        let objects = compute_objects.then(|| ash::ext::shader_object::Device::new(&device.instance.instance, &device.raw));
        Ok(Self {
            pipelines,
            _descriptors: descriptors,
            _resources: resources,
            _memory: memory,
            objects,
            device,
            driver_floats,
            form,
            made: Default::default(),
            final_set: std::sync::OnceLock::new(),
            in_buffer: std::sync::OnceLock::new(),
        })
    }

    pub fn form(&self) -> &GameForm {
        &self.form
    }

    pub(super) fn count(&self, from_store: bool) {
        self.made[usize::from(from_store)].fetch_add(1, Ordering::Relaxed);
    }

    /// Where the code of everything made so far came from.
    pub fn origin(&self) -> String {
        let [compiled, stored] = [0, 1].map(|i| self.made[i].load(Ordering::Relaxed));
        format!("{compiled} programs compiled by the driver, {stored} from the replay's own store")
    }

    pub fn flush(&self) {
        let said = self.pipelines.pipeline_cache_flush_final();
        if let Err(e) = self.pipelines.sync_binary_store() {
            eprintln!("WARNING: the driver binaries of this run could not be kept ({said:?}): {e}");
        }
    }

    /// The layout of `dev`'s final set 0 where [`GameForm::plain_set`] is false; the first call makes it.
    pub(super) fn set_in_buffer(&self, dev: &TargetDevice) -> Result<&InBuffer, String> {
        self.in_buffer.get_or_init(|| InBuffer::new(dev)).as_ref().map_err(Clone::clone)
    }

    /// The plain final set 0 of `dev`, which holds these parts; the first call makes it.
    pub(super) fn final_set(&self, dev: &TargetDevice) -> Result<&Mutex<FinalSet>, String> {
        self.final_set.get_or_init(|| FinalSet::new(dev).map(Mutex::new)).as_ref().map_err(Clone::clone)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form() -> GameForm {
        GameForm {
            plain_set: true,
            compute_objects: true,
            linked: true,
            optimised_later: false,
            robust: [true, true, false],
            store: "36f3503791d9d6c4".into(),
            driver: "620.85.02".into(),
            commit: "a08e8b563",
            modules: "",
            switches: Vec::new(),
        }
    }

    #[test]
    fn a_form_says_all_the_engine_chose() {
        let line = form().line();
        for part in ["the game's form 36f3503791d9d6c4 of engine a08e8b563", "a plain set, 393216 SampledImages", "2048 Samplers", "6144 UniformWindows", "shader objects", "linked from libraries |", "[true, true, false]", "620.85.02"] {
            assert!(line.contains(part), "{part:?} in {line}");
        }
    }

    #[test]
    fn another_store_commit_or_kind_of_module_is_another_form() {
        let ours = form().name();
        for other in [GameForm { store: "ec53648530154474".into(), ..form() }, GameForm { commit: "b", ..form() }, GameForm { modules: ", with the loop report", ..form() }] {
            assert_ne!(other.name(), ours);
        }
    }

    #[test]
    fn an_engine_told_to_do_something_else_does_not_pass_for_the_game() {
        let vars = [("VSV_VK_FINAL_SET", "buffer"), ("HOME", "/h"), ("VSV_VK_COMPUTE_OBJECTS", "0")].map(|(n, v)| (n.to_owned(), v.to_owned()));
        let set = switches(vars.into_iter());
        assert_eq!(set, ["VSV_VK_COMPUTE_OBJECTS=0", "VSV_VK_FINAL_SET=buffer"]);
        assert!(form().name().starts_with("the game's form"));
        for other in [GameForm { switches: set, ..form() }, GameForm { plain_set: false, ..form() }, GameForm { compute_objects: false, ..form() }] {
            assert!(other.name().starts_with("NOT THE GAME'S"), "{}", other.name());
        }
    }

    #[test]
    fn only_an_empty_folder_or_one_of_the_replays_own_takes_binaries() {
        let root = std::env::temp_dir().join(format!("own-folder-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (new, others) = (root.join("new"), root.join("others"));
        assert_eq!(own_folder(&new), Ok(()));
        std::fs::write(new.join("binary"), "x").unwrap();
        assert_eq!(own_folder(&new), Ok(()), "a second turn finds its own");
        std::fs::create_dir_all(&others).unwrap();
        std::fs::write(others.join("pipelines.bin.dat"), "x").unwrap();
        assert!(own_folder(&others).unwrap_err().contains("not the replay's"));
        assert_eq!(std::fs::read_dir(&others).unwrap().count(), 1, "and nothing was written there");
        std::fs::remove_dir_all(&root).unwrap();
    }
}
