//! The final set 0 of the game's form for one device, made of nothing but the engine's description of it (`RecordsLayout`), null everywhere but where the case at hand shows a view.
//!
//! The game's set also shows the title's graphics heap through uniform windows. A replay has no such heap, so they are null, and a program that names them is refused.

use vesuvite_gpu_abi::records_layout::{ArrayKind, BIND_WINDOWS, RecordsLayout};

use super::*;

/// As many nulls are written at once.
const ROW: u32 = 4096;
const NULL_BUFFER: vk::DescriptorBufferInfo = vk::DescriptorBufferInfo { buffer: vk::Buffer::null(), offset: 0, range: vk::WHOLE_SIZE };
const NULL_IMAGE: vk::DescriptorImageInfo = vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::GENERAL };

pub struct FinalSet {
    set: vk::DescriptorSet,
    /// Type and length of every array, by binding.
    arrays: Vec<(vk::DescriptorType, u32)>,
    fallback: vk::Sampler,
}

/// Bindings as Vulkan takes them; without ray queries the ray structures are one storage buffer, as in the engine.
fn bindings(layout: &RecordsLayout, ray_query: bool) -> Vec<(vk::DescriptorSetLayoutBinding<'static>, vk::DescriptorBindingFlags)> {
    let one = |array: &vesuvite_gpu_abi::records_layout::LayoutArray| {
        let (ty, count) = if array.kind == ArrayKind::Structures && !ray_query { (vk::DescriptorType::STORAGE_BUFFER, 1) } else { (vk::DescriptorType::from_raw(array.kind as i32), array.count) };
        let binding = vk::DescriptorSetLayoutBinding::default().binding(array.binding).descriptor_type(ty).descriptor_count(count).stage_flags(vk::ShaderStageFlags::from_raw(layout.stages));
        (binding, vk::DescriptorBindingFlags::from_raw(layout.flags_of(array.kind)))
    };
    layout.arrays.iter().map(one).collect()
}

/// Whether the module names the uniform windows on the title's graphics heap.
fn names_windows(words: &[u32]) -> bool {
    const OP_DECORATE: u32 = 71;
    const BINDING: u32 = 33;
    const DESCRIPTOR_SET: u32 = 34;
    let mut found: BTreeMap<u32, [Option<u32>; 2]> = BTreeMap::new();
    let mut at = 5;
    while at < words.len() {
        let (op, len) = (words[at] & 0xffff, (words[at] >> 16) as usize);
        if len == 0 {
            break;
        }
        if op == OP_DECORATE && len == 4 && at + 3 < words.len() && [BINDING, DESCRIPTOR_SET].contains(&words[at + 2]) {
            found.entry(words[at + 1]).or_default()[(words[at + 2] - BINDING) as usize] = Some(words[at + 3]);
        }
        at += len;
    }
    found.values().any(|&place| place == [Some(BIND_WINDOWS), Some(0)])
}

/// Refuses a program that reads what no replay has, in either form of the set.
pub(super) fn refuse_windows(plan: &ReplayPlan) -> Result<(), String> {
    match plan.stages.iter().find(|s| names_windows(&s.spirv_words)) {
        Some(stage) => Err(format!("{:?} {:016x} reads through the uniform windows on the title's graphics heap, which a replay does not have", stage.role, stage.shader_hash)),
        None => Ok(()),
    }
}

/// The set's layout, which goes with the device, and its bindings.
fn set_layout(dev: &TargetDevice, plain: bool) -> Result<(vk::DescriptorSetLayout, Vec<vk::DescriptorSetLayoutBinding<'static>>), String> {
    let game = dev.game.as_ref().ok_or("the final set belongs to the game's form")?;
    let layout = RecordsLayout::ours(plain);
    let (all, flags): (Vec<_>, Vec<_>) = bindings(layout, game.device.has_ray_query).into_iter().unzip();
    let mut flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
    let info = vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::from_raw(layout.set_flags)).bindings(&all).push_next(&mut flags);
    let made = unsafe { dev.device.create_descriptor_set_layout(&info, None) }.map_err(|e| format!("the final set's layout: {e:?}"))?;
    dev.defer_destroy(Box::new(move |d| unsafe { d.destroy_descriptor_set_layout(made, None) }));
    Ok((made, all))
}

/// The final set where the engine keeps it in a descriptor buffer: each case then writes a whole one ([`GameSet`](super::game_set::GameSet)).
pub struct InBuffer {
    pub(super) layout: vk::DescriptorSetLayout,
    pub(super) arrays: Vec<game_set::Array>,
}

impl InBuffer {
    pub(super) fn new(dev: &TargetDevice) -> Result<Self, String> {
        let (layout, all) = set_layout(dev, false)?;
        Ok(Self { layout, arrays: all.iter().map(|b| (b.binding, b.descriptor_type, b.descriptor_count)).collect() })
    }
}

impl FinalSet {
    /// The plain one.
    pub(super) fn new(dev: &TargetDevice) -> Result<Self, String> {
        let (set_layout, all) = set_layout(dev, true)?;
        let d = &dev.device;
        let sizes: Vec<_> = all.iter().map(|b| vk::DescriptorPoolSize { ty: b.descriptor_type, descriptor_count: b.descriptor_count }).collect();
        let info = vk::DescriptorPoolCreateInfo::default().flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND).max_sets(1).pool_sizes(&sizes);
        let pool = unsafe { d.create_descriptor_pool(&info, None) }.map_err(|e| format!("the final set's pool: {e:?}"))?;
        dev.defer_destroy(Box::new(move |d| unsafe { d.destroy_descriptor_pool(pool, None) }));
        let set = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout])) }.map_err(|e| format!("the final set: {e:?}"))?[0];
        // The engine's fallback in every sampler slot: linear, clamped.
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(f32::MAX);
        let fallback = unsafe { d.create_sampler(&info, None) }.map_err(|e| format!("the fallback sampler: {e:?}"))?;
        dev.defer_destroy(Box::new(move |d| unsafe { d.destroy_sampler(fallback, None) }));
        let this = Self { set, arrays: all.iter().map(|b| (b.descriptor_type, b.descriptor_count)).collect(), fallback };
        for (binding, &(_, count)) in (0u32..).zip(&this.arrays) {
            for first in (0..count).step_by(ROW as usize) {
                this.nulls(d, binding, first, ROW.min(count - first));
            }
        }
        Ok(this)
    }

    fn at(&self, binding: u32, slot: u32) -> vk::WriteDescriptorSet<'static> {
        vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(binding).dst_array_element(slot).descriptor_type(self.arrays[binding as usize].0)
    }

    fn nulls(&self, d: &ash::Device, binding: u32, first: u32, count: u32) {
        use vk::DescriptorType as T;
        let n = count as usize;
        let (images, buffers, texels, structures) = (vec![vk::DescriptorImageInfo { sampler: self.fallback, ..NULL_IMAGE }; n], vec![NULL_BUFFER; n], vec![vk::BufferView::null(); n], vec![vk::AccelerationStructureKHR::null(); n]);
        let mut accel = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&structures);
        let at = self.at(binding, first);
        let write = match at.descriptor_type {
            T::SAMPLED_IMAGE | T::STORAGE_IMAGE | T::SAMPLER => at.image_info(&images),
            T::STORAGE_BUFFER | T::UNIFORM_BUFFER => at.buffer_info(&buffers),
            T::UNIFORM_TEXEL_BUFFER | T::STORAGE_TEXEL_BUFFER => at.texel_buffer_view(&texels),
            _ => at.descriptor_count(count).push_next(&mut accel),
        };
        unsafe { d.update_descriptor_sets(&[write], &[]) };
    }
}

/// What a case shows, slot by slot from 0 on; null is null.
pub(super) struct Views<'a> {
    pub sampled: &'a [vk::DescriptorImageInfo],
    pub storage: &'a [vk::DescriptorImageInfo],
    pub buffers: &'a [vk::DescriptorBufferInfo],
    pub uniform_texels: &'a [vk::BufferView],
    pub storage_texels: &'a [vk::BufferView],
    pub samplers: &'a [(u32, vk::Sampler)],
}

/// One descriptor on its way into the set.
#[derive(Clone, Copy)]
enum Shown {
    Image(vk::DescriptorImageInfo),
    Buffer(vk::DescriptorBufferInfo),
    Texels(vk::BufferView),
}

impl Views<'_> {
    fn all(&self) -> Vec<(u32, u32, Shown)> {
        let images = |binding, of: &[vk::DescriptorImageInfo]| (0..).zip(of).filter(|(_, i)| i.image_view != vk::ImageView::null()).map(|(slot, &i)| (binding, slot, Shown::Image(i))).collect::<Vec<_>>();
        let texels = |binding, of: &[vk::BufferView]| (0..).zip(of).filter(|(_, v)| **v != vk::BufferView::null()).map(|(slot, &v)| (binding, slot, Shown::Texels(v))).collect::<Vec<_>>();
        let mut all = images(BIND_SAMPLED_IMAGE, self.sampled);
        all.extend(images(BIND_STORAGE_IMAGE, self.storage));
        all.extend((0..).zip(self.buffers).filter(|(_, b)| b.buffer != vk::Buffer::null()).map(|(slot, &b)| (BIND_STORAGE_BUFFER, slot, Shown::Buffer(b))));
        all.extend(texels(BIND_UNIFORM_TEXEL, self.uniform_texels));
        all.extend(texels(BIND_STORAGE_TEXEL, self.storage_texels));
        all.extend(self.samplers.iter().map(|&(slot, sampler)| (BIND_SAMPLER_HEAP, slot, Shown::Image(vk::DescriptorImageInfo { sampler, ..NULL_IMAGE }))));
        all
    }
}

/// A case that holds the set; its views stay until it is dropped, behind its last work.
pub(super) struct OnSet<'d> {
    held: MutexGuard<'d, FinalSet>,
    d: &'d ash::Device,
    written: Vec<(u32, u32)>,
}

impl<'d> OnSet<'d> {
    pub(super) fn new(dev: &'d TargetDevice, plan: &ReplayPlan, views: &Views<'_>) -> Result<Self, String> {
        let game = dev.game.as_ref().ok_or("the final set belongs to the game's form")?;
        refuse_windows(plan)?;
        let held = game.final_set(dev)?.lock().unwrap_or_else(|e| e.into_inner());
        let all = views.all();
        if let Some((binding, slot, _)) = all.iter().find(|(binding, slot, _)| *slot >= held.arrays[*binding as usize].1) {
            return Err(format!("slot {slot} of array {binding}, which has {}", held.arrays[*binding as usize].1));
        }
        let this = Self { d: &dev.device, written: all.iter().map(|w| (w.0, w.1)).collect(), held };
        for (binding, slot, shown) in all {
            let at = this.held.at(binding, slot);
            let write = match &shown {
                Shown::Image(info) => at.image_info(std::slice::from_ref(info)),
                Shown::Buffer(info) => at.buffer_info(std::slice::from_ref(info)),
                Shown::Texels(view) => at.texel_buffer_view(std::slice::from_ref(view)),
            };
            unsafe { this.d.update_descriptor_sets(&[write], &[]) };
        }
        Ok(this)
    }

    pub(super) fn set(&self) -> vk::DescriptorSet {
        self.held.set
    }
}

impl Drop for OnSet<'_> {
    /// The next case must find null where this one had a view.
    fn drop(&mut self) {
        for &(binding, slot) in &self.written {
            self.held.nulls(self.d, binding, slot, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_set_is_the_engines_description_of_it() {
        let all = bindings(&RecordsLayout::PLAIN, true);
        assert_eq!(all.iter().map(|(b, _)| b.binding).collect::<Vec<_>>(), (0..8).collect::<Vec<_>>());
        for ((b, flags), array) in all.iter().zip(&RecordsLayout::PLAIN.arrays) {
            assert_eq!((b.descriptor_type.as_raw(), b.descriptor_count), (array.kind as i32, array.count));
            assert_eq!(flags.contains(vk::DescriptorBindingFlags::UPDATE_AFTER_BIND), array.kind != ArrayKind::UniformWindows, "{:?}", array.kind);
        }
        let in_buffer = bindings(&RecordsLayout::OURS, true);
        assert!(in_buffer.iter().zip(&all).all(|(a, b)| (a.0.descriptor_type, a.0.descriptor_count) == (b.0.descriptor_type, b.0.descriptor_count)));
        assert!(in_buffer.iter().all(|(_, flags)| *flags == vk::DescriptorBindingFlags::PARTIALLY_BOUND), "a descriptor buffer takes no update after bind");
        let without = bindings(&RecordsLayout::PLAIN, false);
        assert_eq!((without[5].0.descriptor_type, without[5].0.descriptor_count), (vk::DescriptorType::STORAGE_BUFFER, 1));
    }

    #[test]
    fn only_set_0_has_windows() {
        let decorate = |id: u32, what: u32, value: u32| [4 << 16 | 71, id, what, value];
        let module = |set: u32, binding: u32| [[0; 5].as_slice(), &decorate(9, 34, set), &decorate(9, 33, binding)].concat();
        assert!(names_windows(&module(0, BIND_WINDOWS)));
        // The eighth static sampler of a stage has the same number in its own set.
        assert!(!names_windows(&module(1, BIND_WINDOWS)) && !names_windows(&module(0, 2)));
    }

    #[test]
    fn a_case_writes_its_views_and_nothing_else() {
        use ash::vk::Handle as _;
        let image = vk::DescriptorImageInfo { image_view: vk::ImageView::from_raw(7), ..NULL_IMAGE };
        let buffer = vk::DescriptorBufferInfo { buffer: vk::Buffer::from_raw(8), offset: 16, range: 32 };
        let views = Views {
            sampled: &[NULL_IMAGE, image],
            storage: &[NULL_IMAGE; 2],
            buffers: &[NULL_BUFFER, NULL_BUFFER, buffer],
            uniform_texels: &[vk::BufferView::from_raw(9)],
            storage_texels: &[vk::BufferView::null()],
            samplers: &[(5, vk::Sampler::from_raw(3))],
        };
        assert_eq!(views.all().iter().map(|w| (w.0, w.1)).collect::<Vec<_>>(), [(BIND_SAMPLED_IMAGE, 1), (BIND_STORAGE_BUFFER, 2), (BIND_UNIFORM_TEXEL, 0), (BIND_SAMPLER_HEAP, 5)]);
    }
}
