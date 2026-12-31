use vesuvite_gpu_abi::BackendError;
use vesuvite_gpu_abi::records_limits::NO_HEAP;

use super::*;

/// What a backend is made for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Use {
    /// The run of the title, whose programs read records: it makes the final set 0 for them.
    Title,
    /// Replays and tests: no title memory.
    Tool,
    /// Translation and preparation: no title memory and no descriptor storage.
    Compile {
        /// For the title's run, and not for a tool.
        for_title: bool,
    },
}

impl Use {
    /// Whether the title's run is what it is for, so that the card is asked for all its programs need.
    fn for_title(self) -> bool {
        matches!(self, Self::Title | Self::Compile { for_title: true })
    }

    /// The title's graphics heap, by `take`. Where the card cannot run records (`refusal`) that ends the start before anything else can fail and hide it; a preparation's process is asked for its answer later ([`VulkanBackend::records_refusal`]).
    fn graphics_heap<T>(self, refusal: Option<&str>, take: impl FnOnce() -> BackendResult<T>) -> Result<Option<T>, StartError> {
        match (self, refusal) {
            (Self::Title, Some(why)) => Err(StartError::NoRecords(why.into())),
            (Self::Title, None) => match take() {
                Ok(taken) => Ok(Some(taken)),
                // A wrong order of our own, and nothing a player can mend.
                Err(error @ BackendError::InvalidArgument(_)) => Err(error.into()),
                Err(error) => Err(StartError::NoRecords(format!("{NO_HEAP}: {error}"))),
            },
            _ => Ok(None),
        }
    }
}

/// Why there is no backend for the title's run.
#[derive(Debug)]
pub enum StartError {
    /// The card cannot run records, and why. Said before any other failure.
    NoRecords(String),
    /// This card shows no pictures in the window.
    NoWindow { card: String },
    Backend(BackendError),
}

impl From<BackendError> for StartError {
    fn from(error: BackendError) -> Self {
        Self::Backend(error)
    }
}

impl StartError {
    /// For a tool, which asks for no records. No `From` of [`BackendError`]: a second one leaves every `?` in a closure of this crate without its type.
    pub fn into_backend(self) -> BackendError {
        match self {
            Self::NoRecords(why) => BackendError::Unsupported(why),
            Self::NoWindow { card } => BackendError::Unsupported(format!("the card {card} cannot show pictures in this window")),
            Self::Backend(error) => error,
        }
    }
}

impl VulkanBackend {
    pub fn new(surface_desc: WindowSurfaceDesc) -> BackendResult<Self> {
        Self::create(surface_desc, Use::Tool).map_err(StartError::into_backend)
    }

    /// As [`Self::new`], for running the title: its graphics heap takes its card address before any other card memory.
    pub fn new_for_title(surface_desc: WindowSurfaceDesc) -> Result<Self, StartError> {
        Self::create(surface_desc, Use::Title)
    }

    /// The same instance, device and pipeline cache identity as [`Self::new`], headless and without set0 descriptor storage.
    pub fn new_compile_only() -> BackendResult<Self> {
        Self::create(WindowSurfaceDesc::Headless, Use::Compile { for_title: false }).map_err(StartError::into_backend)
    }

    /// As [`Self::new_compile_only`], for the pipelines of the title's run: with the forms it has, and by the same try of the card ([`Self::new_for_title`]). Where that cannot run records, [`Self::records_refusal`] says why.
    pub fn new_compile_only_for_title() -> BackendResult<Self> {
        Self::create(WindowSurfaceDesc::Headless, Use::Compile { for_title: true }).map_err(StartError::into_backend)
    }

    fn create(surface_desc: WindowSurfaceDesc, use_for: Use) -> Result<Self, StartError> {
        let (ngx_inst_exts, ngx_dev_exts) = query_ngx_required_extensions();
        let instance = VkInstance::new(&ngx_inst_exts)?;
        let device = VkDevice::new_for(instance, &ngx_dev_exts, use_for.for_title())?;
        let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
        // Ahead of all the title's memory. A tool's run is not asked for.
        let records_refusal = use_for.for_title().then(|| crate::descriptors::records_refusal(&device).or_else(|| memory.takes_title_addresses().err())).flatten();
        let graphics_heap = use_for.graphics_heap(records_refusal.as_deref(), || memory.take_graphics_heap())?;
        device.ask_driver_floats()?;
        // Start order: the title's graphics heap, these blocks, the rest of the backend, then list memory's first segment (`vesuvite`'s run), all before the title.
        if !matches!(use_for, Use::Compile { .. }) {
            // As if other programs held the card memory: the set lands in RAM and is refused, by the same way as there.
            let without = std::env::var_os("VSV_NO_FINAL_SET_BLOCK").is_some_and(|value| value == "1");
            if without {
                tracing::warn!(target: "vesuvite_gpu_vk::memory", "VSV_NO_FINAL_SET_BLOCK=1: no card memory is taken for the final set 0, so the run is refused at its start");
            }
            let set0 = if without { 0 } else { crate::descriptors::final_set_block(&device, vesuvite_gpu_abi::FINAL_VIEW_SLOTS)? };
            memory.take_mapped_blocks(set0)?;
        }
        let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
        if let Some(taken) = graphics_heap {
            memory.publish_graphics_heap(&resources, taken);
        }
        let descriptors = Arc::new(if matches!(use_for, Use::Compile { .. }) {
            DescriptorManager::new_compile_only(Arc::clone(&device), Arc::clone(&resources))?
        } else {
            DescriptorManager::new(Arc::clone(&device), Arc::clone(&resources))?
        });
        let pipelines = Arc::new(PipelineManager::new(
            Arc::clone(&device),
            Arc::clone(&descriptors),
        )?);
        let _ = device.live_va.set(Arc::downgrade(&resources));
        let _ = device.live_descriptors.set(Arc::downgrade(&descriptors));
        let shaders = Arc::new(InternalShaders::new(Arc::clone(&device))?);
        let rt = Arc::new(RtManager::new(
            Arc::clone(&device),
            Arc::clone(&resources),
            Arc::clone(&descriptors),
        ));
        let timing = Arc::new(TimingManager::new(Arc::clone(&device)));
        let prof = Arc::new(GpuProfiler::new(Arc::clone(&device)));
        let cmd = Arc::new(CmdManager::new(
            Arc::clone(&device),
            Arc::clone(&resources),
            Arc::clone(&descriptors),
            Arc::clone(&pipelines),
            Arc::clone(&rt),
            Arc::clone(&shaders),
            Arc::clone(&timing),
            Arc::clone(&prof),
        )?);
        let swapchain = Arc::new(SwapchainManager::new(
            Arc::clone(&device),
            Arc::clone(&resources),
            surface_desc,
        )?);
        let upscale = UpscaleManager::new(
            Arc::clone(&device),
            Arc::clone(&resources),
            Arc::clone(&swapchain),
            Arc::clone(&cmd),
        );
        crate::card_counts::register();
        Ok(Self {
            device,
            memory,
            resources,
            descriptors,
            pipelines,
            rt,
            shaders,
            timing,
            prof,
            cmd,
            swapchain,
            upscale,
            records_refusal,
            shutdown_lock: Mutex::new(()),
        })
    }

    /// Why the card cannot run the title's programs on records; `None` where it can, in the title's run, which has no backend then ([`StartError::NoRecords`]), and in a tool, which does not ask.
    pub fn records_refusal(&self) -> Option<&str> {
        self.records_refusal.as_deref()
    }

    #[cfg(test)]
    pub(crate) fn test_descriptors(&self) -> &DescriptorManager {
        &self.descriptors
    }

    #[cfg(test)]
    pub(crate) fn test_upscale(&self) -> &UpscaleManager {
        &self.upscale
    }

    #[cfg(test)]
    pub(crate) fn test_device(&self) -> &Arc<VkDevice> {
        &self.device
    }

    #[cfg(test)]
    pub(crate) fn test_stays(&self, slot: u32) -> bool {
        self.descriptors.test_stays(slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_card_without_records_is_said_before_a_failure_of_the_graphics_heap() {
        let fails = || -> BackendResult<()> { Err(BackendError::OutOfMemory("the heap".into())) };
        assert!(matches!(Use::Title.graphics_heap(Some("no address"), fails), Err(StartError::NoRecords(why)) if why == "no address"));
        assert!(matches!(Use::Title.graphics_heap(None, fails), Err(StartError::NoRecords(why)) if why == format!("{NO_HEAP}: out of memory: the heap")));
        let late = || -> BackendResult<()> { Err(BackendError::InvalidArgument("taken late".into())) };
        assert!(matches!(Use::Title.graphics_heap(None, late), Err(StartError::Backend(BackendError::InvalidArgument(_)))));
        assert!(matches!(Use::Title.graphics_heap(None, || Ok(7)), Ok(Some(7))));
        for other in [Use::Tool, Use::Compile { for_title: false }, Use::Compile { for_title: true }] {
            assert!(matches!(other.graphics_heap(Some("no address"), fails), Ok(None)), "only the title's run has one");
        }
    }
}
