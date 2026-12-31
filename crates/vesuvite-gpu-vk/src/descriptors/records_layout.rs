//! The pipeline layout of the title's pipelines, all of the records interface: the final set 0, static samplers, 256 bytes of push data. All sets of a layout lie in descriptor buffers or none (VUID-VkPipelineLayoutCreateInfo-pSetLayouts-08008), so beside a plain final set the samplers have plain sets too.
//!
//! What the layout is made of stands in [`RecordsLayout`], whose digest is in every name of a driver binary: nothing else may go in here.

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::interface::ShaderInterface;
use vesuvite_gpu_abi::records_limits::set_refusal;
use vesuvite_gpu_abi::records_layout::RecordsLayout;
use vesuvite_gpu_abi::{FINAL_VIEW_SLOTS, RECORDS_PUSH_SIZE, StageBindingSchema};

use super::final_set;
use super::layouts::build_empty_set_layout;
use super::*;

/// Descriptor buffers bound at once: the final set's alone.
pub(crate) const BUFFERS: u32 = 1;

static REFUSED: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.records", "refused").what("the records interface cannot run on this device, and there is no other");
static MIXED: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.records", "mixed").what("a pipeline with stages of two interfaces was refused");

static UNNAMED: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.records", "unnamed_refused").what("a pipeline was asked for that names no shader interface; nobody can bind it, so it was not made");

fn note(counter: &'static FaultCounter, detail: std::fmt::Arguments<'_>) {
    let count = counter.hit();
    if should_warn_pow2(count) {
        tracing::error!(target: "vesuvite_gpu_vk::descriptors", count, fault = counter.name(), "records interface: {detail}");
    }
}

/// What a device offers beside the final set.
#[derive(Clone, Copy, Debug)]
struct Offer {
    push_bytes: u32,
    buffers: u32,
    resource_buffers: u32,
    sampler_buffers: u32,
}

impl Offer {
    fn of(device: &VkDevice) -> Self {
        let inst = &device.instance;
        let mut buffers = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut buffers);
        unsafe { inst.instance.get_physical_device_properties2(inst.physical_device, &mut props) };
        let limits = props.properties.limits;
        Self {
            push_bytes: limits.max_push_constants_size,
            buffers: buffers.max_descriptor_buffer_bindings,
            resource_buffers: buffers.max_resource_descriptor_buffer_bindings,
            sampler_buffers: buffers.max_sampler_descriptor_buffer_bindings,
        }
    }

    /// The first thing that is less than the interface needs; a `plain` final set needs no descriptor buffer.
    fn short_of(&self, plain: bool) -> Option<String> {
        if self.push_bytes < RECORDS_PUSH_SIZE {
            return Some(format!("the device offers {} bytes of push data, the interface needs {RECORDS_PUSH_SIZE}", self.push_bytes));
        }
        if plain {
            return None;
        }
        let least = [
            ("bound descriptor buffers", self.buffers, BUFFERS),
            ("bound descriptor buffers with views", self.resource_buffers, BUFFERS),
            ("bound descriptor buffers with samplers", self.sampler_buffers, BUFFERS),
        ];
        let (what, has, needs) = least.into_iter().find(|&(_, has, needs)| has < needs)?;
        Some(format!("the device offers {has} {what}, the interface needs {needs}"))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    compute: bool,
    first: vk::DescriptorSetLayout,
    pixel: vk::DescriptorSetLayout,
}

/// The layouts made so far; set 0's once, or why the device cannot have it.
#[derive(Default)]
pub(super) struct RecordsLayouts {
    set0: OnceLock<Result<vk::DescriptorSetLayout, String>>,
    /// The empty layout beside a plain final set on a device whose own lies in a descriptor buffer.
    plain_empty: OnceLock<Result<vk::DescriptorSetLayout, BackendError>>,
    pipelines: RwLock<HashMap<Key, vk::PipelineLayout>>,
}

impl RecordsLayouts {
    /// SAFETY: nothing uses the layouts any more.
    pub(super) unsafe fn destroy(&self, raw: &ash::Device) {
        for (_, layout) in self.pipelines.write().unwrap_or_else(|e| e.into_inner()).drain() {
            unsafe { raw.destroy_pipeline_layout(layout, None) };
        }
        let made = [self.set0.get().and_then(|made| made.as_ref().ok()), self.plain_empty.get().and_then(|made| made.as_ref().ok())];
        for &layout in made.into_iter().flatten() {
            unsafe { raw.destroy_descriptor_set_layout(layout, None) };
        }
    }

    pub(super) fn plain_empty(&self, device: &VkDevice) -> BackendResult<vk::DescriptorSetLayout> {
        self.plain_empty.get_or_init(|| build_empty_set_layout(device, false)).clone()
    }
}

/// The flags of the pipeline layout itself.
fn own_flags(layout: &RecordsLayout, has_gpl: bool, compute: bool) -> vk::PipelineLayoutCreateFlags {
    vk::PipelineLayoutCreateFlags::from_raw(match (compute, has_gpl) {
        (true, _) => layout.compute_flags,
        (false, true) => layout.graphics_flags,
        (false, false) => 0,
    })
}

pub(super) fn push_range(layout: &RecordsLayout) -> vk::PushConstantRange {
    vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::from_raw(layout.stages)).size(layout.push_bytes)
}

/// Why `device` has no pipelines on records, for all that is known before the first: the start's try of the card asks it, in the game and in a preparation for it.
pub(crate) fn device_refusal(device: &VkDevice) -> Option<String> {
    match make_set0(device) {
        // SAFETY: a layout of this device's, which nothing else names.
        Ok(layout) => unsafe { device.raw.destroy_descriptor_set_layout(layout, None) },
        Err(why) => return Some(why),
    }
    // SAFETY: the instance's own device.
    let strict = unsafe { device.instance.instance.get_physical_device_properties(device.instance.physical_device) }.sparse_properties.residency_non_resident_strict;
    holes_refusal(device.has_sparse_buffer, strict == vk::TRUE).or_else(|| positions_refusal(device.caps.rt_position_fetch))
}

/// The title's alias pool is one sparse buffer at the title's address. A root view, and a view the title let go of, may lie where no title buffer has memory there: on the console, and with this promise of Vulkan's, such a read gives zeros.
fn holes_refusal(has_holes: bool, read_as_zero: bool) -> Option<String> {
    (has_holes && !read_as_zero).then(|| "the device does not promise zeros where a sparse buffer has no memory (residencyNonResidentStrict), and shaders on records may read there".into())
}

/// Without it the records forms of those programs are not taken, and their dispatches would be left out.
fn positions_refusal(fetched: bool) -> Option<String> {
    (!fetched).then(|| "the driver offers no VK_KHR_ray_tracing_position_fetch, and six ray programs on records read the hit triangle by it".into())
}

fn make_set0(device: &VkDevice) -> Result<vk::DescriptorSetLayout, String> {
    if let Some(short) = Offer::of(device).short_of(device.plain_final_set).or_else(|| final_set::short_of(device, FINAL_VIEW_SLOTS)) {
        return Err(short);
    }
    final_set::build_layout(device, FINAL_VIEW_SLOTS).map_err(|e| e.to_string())
}

impl DescriptorManager {
    /// [`HostBackend::check_records`](vesuvite_gpu_abi::HostBackend::check_records).
    pub fn check_records(&self, k_high: u32, slots: u32) -> BackendResult<()> {
        REFUSED.register();
        UNNAMED.register();
        self.records_set0(k_high, slots).map(|_| ()).map_err(|why| {
            note(&REFUSED, format_args!("refused: {why}"));
            BackendError::Unsupported(why)
        })
    }

    pub(super) fn records_set0(&self, k_high: u32, slots: u32) -> Result<vk::DescriptorSetLayout, String> {
        // Where only pipelines are made there is no set: the game makes it as the engine asks.
        let made = if self.is_compile_only() { Some(slots) } else { self.final_set.get().map(final_set::FinalSet::slots) };
        if let Some(why) = set_refusal(k_high, slots, made) {
            return Err(why);
        }
        self.records.set0.get_or_init(|| make_set0(&self.device)).clone()
    }

    /// The layout of a pipeline whose static samplers lie in the sets `first` and `pixel`; a null one belongs to the other library.
    pub(super) fn records_pipeline_layout(
        &self,
        k_high: u32,
        first: vk::DescriptorSetLayout,
        pixel: vk::DescriptorSetLayout,
        compute: bool,
    ) -> BackendResult<vk::PipelineLayout> {
        let set0 = self.records_set0(k_high, FINAL_VIEW_SLOTS).map_err(BackendError::Unsupported)?;
        let key = Key { compute, first, pixel };
        if let Some(&made) = self.records.pipelines.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return Ok(made);
        }
        let mut pipelines = self.records.pipelines.write().unwrap_or_else(|e| e.into_inner());
        if let Some(&made) = pipelines.get(&key) {
            return Ok(made);
        }
        let set_layouts = [set0, first, pixel];
        let layout = RecordsLayout::ours(self.device.plain_final_set);
        let push = [push_range(layout)];
        let info = vk::PipelineLayoutCreateInfo::default()
            .flags(own_flags(layout, self.device.has_gpl, compute))
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push);
        let made = unsafe { self.device.raw.create_pipeline_layout(&info, None) }.map_err(|e| vk_err("create records pipeline layout", e))?;
        pipelines.insert(key, made);
        Ok(made)
    }

    /// Where the card finds the final set 0 in its descriptor buffer; `None` of a plain set.
    pub fn final_set_binding(&self) -> Option<DescBufferBinding> {
        self.final_set.get().and_then(final_set::FinalSet::binding)
    }

    /// The final set 0 as a plain set.
    pub(crate) fn final_plain_set(&self) -> Option<vk::DescriptorSet> {
        self.final_set.get().and_then(final_set::FinalSet::plain_set)
    }
}

/// `k_high` of a pipeline on records; one that names no interface is refused.
pub(super) fn records_only(interface: Option<ShaderInterface>) -> BackendResult<u32> {
    match interface {
        Some(ShaderInterface::Records { k_high }) => Ok(k_high),
        None => {
            note(&UNNAMED, format_args!("a pipeline without a shader interface was refused"));
            Err(BackendError::Unsupported("a pipeline that names no shader interface: it is made of records".into()))
        }
    }
}

/// The interface of a whole pipeline.
pub(super) fn one_interface(first: &StageBindingSchema, pixel: &StageBindingSchema) -> BackendResult<Option<ShaderInterface>> {
    if first.interface == pixel.interface {
        return Ok(first.interface);
    }
    note(&MIXED, format_args!("a pipeline with {:?} and {:?} was refused", first.interface, pixel.interface));
    Err(BackendError::InvalidArgument(format!("stages of two interfaces: {:?} and {:?}", first.interface, pixel.interface)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The numbers in [`RecordsLayout`] are Vulkan's: what they say here is what the driver is asked for.
    #[test]
    fn the_layout_is_made_of_its_description() {
        let (bindings, flags) = final_set::layout_bindings(&RecordsLayout::OURS, true);
        use vk::DescriptorType as T;
        let kinds = [T::SAMPLED_IMAGE, T::STORAGE_IMAGE, T::STORAGE_BUFFER, T::UNIFORM_TEXEL_BUFFER, T::SAMPLER, T::ACCELERATION_STRUCTURE_KHR, T::STORAGE_TEXEL_BUFFER, T::UNIFORM_BUFFER];
        assert_eq!(bindings.map(|b| (b.descriptor_type, b.stage_flags, b.p_immutable_samplers.is_null())), kinds.map(|ty| (ty, vk::ShaderStageFlags::ALL, true)));
        assert!(flags.iter().all(|&flags| flags == vk::DescriptorBindingFlags::PARTIALLY_BOUND));
        assert_eq!(vk::DescriptorSetLayoutCreateFlags::from_raw(RecordsLayout::OURS.set_flags), vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT);
        let push = push_range(&RecordsLayout::OURS);
        assert_eq!((push.stage_flags, push.offset, push.size), (vk::ShaderStageFlags::ALL, 0, RECORDS_PUSH_SIZE));
        for (has_gpl, compute) in [(true, true), (true, false), (false, true), (false, false)] {
            // Libraries need it, and a compute pipeline must not have it (VUID-VkComputePipelineCreateInfo-layout-12396).
            let want = if has_gpl && !compute { vk::PipelineLayoutCreateFlags::INDEPENDENT_SETS_EXT } else { vk::PipelineLayoutCreateFlags::empty() };
            assert_eq!(own_flags(&RecordsLayout::OURS, has_gpl, compute), want, "libraries: {has_gpl}, compute: {compute}");
        }
        // A plain set has the same arrays, and may be written while lists run; its windows are written once, before the first list.
        use vk::DescriptorBindingFlags as F;
        let (plain, flags) = final_set::layout_bindings(&RecordsLayout::PLAIN, true);
        assert_eq!(plain.map(|b| (b.binding, b.descriptor_type, b.descriptor_count)), bindings.map(|b| (b.binding, b.descriptor_type, b.descriptor_count)));
        assert!(flags[..7].iter().all(|&flags| flags == F::PARTIALLY_BOUND | F::UPDATE_AFTER_BIND | F::UPDATE_UNUSED_WHILE_PENDING) && flags[7] == F::PARTIALLY_BOUND);
        assert_eq!(vk::DescriptorSetLayoutCreateFlags::from_raw(RecordsLayout::PLAIN.set_flags), vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL);
        // Without ray queries the array of structures is one descriptor nothing reads.
        let (without, _) = final_set::layout_bindings(&RecordsLayout::OURS, false);
        assert_eq!((without[5].descriptor_type, without[5].descriptor_count, bindings[5].descriptor_count), (T::STORAGE_BUFFER, 1, FINAL_VIEW_SLOTS));
    }

    const FULL: Offer = Offer { push_bytes: 256, buffers: 1, resource_buffers: 1, sampler_buffers: 1 };

    #[test]
    fn a_device_that_offers_too_little_is_refused_by_name() {
        assert_eq!(FULL.short_of(false), None);
        let no_buffers = Offer { push_bytes: 256, buffers: 0, resource_buffers: 0, sampler_buffers: 0 };
        assert_eq!(no_buffers.short_of(true), None, "a plain set needs none");
        assert!(Offer { push_bytes: 128, ..no_buffers }.short_of(true).is_some_and(|short| short.contains("push data")));
        for (offer, name) in [
            (Offer { push_bytes: 128, ..FULL }, "128 bytes of push data"),
            (Offer { buffers: 0, ..FULL }, "0 bound descriptor buffers,"),
            (Offer { resource_buffers: 0, ..FULL }, "with views"),
            (Offer { sampler_buffers: 0, ..FULL }, "with samplers"),
        ] {
            let short = offer.short_of(false).expect(name);
            assert!(short.contains(name), "{short}");
        }
    }

    #[test]
    fn a_device_whose_holes_hold_anything_is_refused_by_name() {
        assert_eq!([(true, true), (false, true), (false, false)].map(|(holes, zero)| holes_refusal(holes, zero)), [None, None, None]);
        assert!(holes_refusal(true, false).is_some_and(|why| why.contains("residencyNonResidentStrict")));
    }

    #[test]
    fn a_device_without_position_fetch_is_refused_by_name() {
        assert_eq!(positions_refusal(true), None);
        assert!(positions_refusal(false).is_some_and(|why| why.contains("VK_KHR_ray_tracing_position_fetch")));
    }

    #[test]
    fn a_pipeline_without_an_interface_is_refused_and_counted() {
        let before = UNNAMED.get();
        assert_eq!(records_only(Some(ShaderInterface::Records { k_high: 3 })), Ok(3));
        assert!(matches!(records_only(None), Err(BackendError::Unsupported(why)) if why.contains("names no shader interface")));
        assert!(UNNAMED.get() > before);
    }

    #[test]
    fn stages_of_two_interfaces_make_no_pipeline() {
        let [records, other] = [0, 0x2d5b].map(|k_high| Some(ShaderInterface::Records { k_high }));
        let schema = |interface| StageBindingSchema { interface, ..Default::default() };
        let before = MIXED.get();
        assert_eq!(one_interface(&schema(records), &schema(records)), Ok(records));
        assert_eq!(one_interface(&schema(None), &schema(None)), Ok(None));
        for (a, b) in [(records, None), (None, records), (records, other), (other, records)] {
            assert!(matches!(one_interface(&schema(a), &schema(b)), Err(BackendError::InvalidArgument(_))));
        }
        assert!(MIXED.get() >= before + 4);
    }
}
