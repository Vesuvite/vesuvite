//! Set 0 as the game bound it until 25 December 2026, now the old form: every array at the game's length in one descriptor buffer in card memory, static samplers embedded in their layouts.
//!
//! The numbers are the engine's: `descriptors/layouts.rs` for the lists, `descriptors/final_set.rs` for the records, the counts as its log says them on an RTX 4090.
//! `machine_code` shows that the driver makes the same code of it; the two have to change together.

use super::*;

/// Said by everything this file and [`link`] make. The game's own form is [`game_form`]'s.
pub const OLD_FORM: &str = "OLD FORM, NOT THE GAME'S";

/// How a pipeline finds its descriptors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Binding {
    /// Plain descriptor sets with arrays as long as the case needs: the driver makes other code of it than in the game.
    #[default]
    Sets,
    /// In descriptor buffers, as the game bound until 25 December 2026; programs on lists still are.
    Game,
    /// Whatever the engine itself makes: the game's form of today.
    Engine,
}

impl Binding {
    /// Those of the old form.
    pub const ALL: [Self; 2] = [Self::Sets, Self::Game];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Sets => "OLD FORM, NOT THE GAME'S: plain sets of the case's size",
            Self::Game => "OLD FORM, NOT THE GAME'S: a descriptor buffer",
            Self::Engine => "the game's form",
        }
    }

    /// `VSV_VEPROF_BINDING` is `game` or `sets`; without it `default`. Anything but the game's way is said aloud.
    pub fn chosen(default: Self) -> Result<Self, String> {
        let chosen = match std::env::var("VSV_VEPROF_BINDING").as_deref() {
            Err(_) => default,
            Ok("game") => Self::Game,
            Ok("sets") => Self::Sets,
            Ok(other) => return Err(format!("VSV_VEPROF_BINDING is game or sets, got {other:?}")),
        };
        if chosen == Self::Sets {
            eprintln!("WARNING: {}: times and registers are not the game's", chosen.name());
        }
        Ok(chosen)
    }

    pub const fn pipeline_flags(self) -> vk::PipelineCreateFlags {
        match self {
            Self::Sets | Self::Engine => vk::PipelineCreateFlags::empty(),
            Self::Game => vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT,
        }
    }
}

/// The extension's functions and what the driver says of its descriptors.
pub struct DescriptorBuffers {
    pub ext: ash::ext::descriptor_buffer::Device,
    pub sizes: vk::PhysicalDeviceDescriptorBufferPropertiesEXT<'static>,
}

impl DescriptorBuffers {
    /// As the engine has them on its own device, with the sizes it chose.
    pub fn of_engine(caps: &vesuvite_gpu_vk::device::DescBufferCaps) -> Self {
        let s = &caps.sizes;
        let sizes = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default()
            .descriptor_buffer_offset_alignment(caps.offset_alignment)
            .sampler_descriptor_size(s.sampler)
            .sampled_image_descriptor_size(s.sampled_image)
            .storage_image_descriptor_size(s.storage_image)
            .uniform_texel_buffer_descriptor_size(s.uniform_texel)
            .storage_texel_buffer_descriptor_size(s.storage_texel)
            .storage_buffer_descriptor_size(s.storage_buffer)
            .uniform_buffer_descriptor_size(s.uniform_buffer)
            .acceleration_structure_descriptor_size(s.accel);
        Self { ext: caps.ext.clone(), sizes }
    }
}

/// An array of set 0: its binding, type and length.
pub type Array = (u32, vk::DescriptorType, u32);

const LISTS_VIEWS: u32 = 524_288;
const SAMPLERS: u32 = 2048;
const BIND_TLAS: u32 = 5;
/// The final set's uniform windows on the title's graphics heap. No translated module names them.
const BIND_WINDOWS: u32 = 7;
const WINDOWS: u32 = 6144;
/// No descriptor of any driver is longer.
const LONGEST: usize = 256;

/// The bindings of set 0 with their array lengths, for a program on records or on lists.
pub(super) fn bindings(records: bool) -> Vec<Array> {
    let views = if records { vesuvite_gpu_abi::FINAL_VIEW_SLOTS } else { LISTS_VIEWS };
    let mut all: Vec<_> = SET0_ARRAY_BINDINGS.iter().map(|&(binding, ty)| (binding, ty, views)).collect();
    all.extend([(BIND_SAMPLER_HEAP, vk::DescriptorType::SAMPLER, SAMPLERS), (BIND_TLAS, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, views)]);
    if records {
        all.push((BIND_WINDOWS, vk::DescriptorType::UNIFORM_BUFFER, WINDOWS));
    }
    all.sort_by_key(|b| b.0);
    all
}

fn on(dev: &TargetDevice) -> Result<&DescriptorBuffers, String> {
    dev.desc_buffer.as_ref().ok_or_else(|| format!("{}: no descriptor buffers here, so nothing can be bound as in the game", dev.label()))
}

/// The layouts of set 0, the first stages' static samplers and the pixel stage's.
pub(super) fn layouts(dev: &TargetDevice, records: bool, samplers: [&[vk::Sampler]; 2]) -> Result<[vk::DescriptorSetLayout; 3], String> {
    use vk::{DescriptorSetLayoutCreateFlags as F, ShaderStageFlags as S};
    on(dev)?;
    let make = |what: &str, info: &vk::DescriptorSetLayoutCreateInfo<'_>| unsafe { dev.device.create_descriptor_set_layout(info, None) }.map_err(|e| format!("{what} as in the game: {e:?}"));
    let all: Vec<_> = bindings(records)
        .into_iter()
        .map(|(binding, ty, count)| vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_type(ty).descriptor_count(count).stage_flags(S::ALL))
        .collect();
    let partly = vec![vk::DescriptorBindingFlags::PARTIALLY_BOUND; all.len()];
    let mut flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&partly);
    let set0 = make("set 0", &vk::DescriptorSetLayoutCreateInfo::default().flags(F::DESCRIPTOR_BUFFER_EXT).bindings(&all).push_next(&mut flags))?;
    let mut made = vec![set0];
    for (samplers, stages) in samplers.into_iter().zip([S::VERTEX | S::GEOMETRY | S::COMPUTE | S::MESH_EXT | S::TASK_EXT, S::FRAGMENT]) {
        let of: Vec<_> = (0u32..)
            .zip(samplers)
            .map(|(i, sampler)| vk::DescriptorSetLayoutBinding::default().binding(i).descriptor_type(vk::DescriptorType::SAMPLER).stage_flags(stages).immutable_samplers(std::slice::from_ref(sampler)))
            .collect();
        let embedded = if of.is_empty() { F::empty() } else { F::EMBEDDED_IMMUTABLE_SAMPLERS_EXT };
        match make("static samplers", &vk::DescriptorSetLayoutCreateInfo::default().flags(F::DESCRIPTOR_BUFFER_EXT | embedded).bindings(&of)) {
            Ok(layout) => made.push(layout),
            Err(e) => {
                made.into_iter().for_each(|l| unsafe { dev.device.destroy_descriptor_set_layout(l, None) });
                return Err(e);
            }
        }
    }
    Ok([made[0], made[1], made[2]])
}

/// What the case shows, slot by slot; every slot behind it is null.
pub(super) struct Shown<'a> {
    pub sampled: &'a [vk::DescriptorImageInfo],
    pub storage: &'a [vk::DescriptorImageInfo],
    /// Address and bytes, address 0 for null.
    pub buffers: Vec<(u64, u64)>,
    pub uniform_texels: Vec<Option<TexelRange>>,
    pub storage_texels: Vec<Option<TexelRange>>,
    pub samplers: Vec<(u32, vk::Sampler)>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct TexelRange {
    pub at: u64,
    pub len: u64,
    pub format: vk::Format,
}

fn memory(at: u64, len: u64, format: vk::Format) -> vk::DescriptorAddressInfoEXT<'static> {
    vk::DescriptorAddressInfoEXT::default().address(at).range(if at == 0 { vk::WHOLE_SIZE } else { len }).format(format)
}

fn size_of(sizes: &vk::PhysicalDeviceDescriptorBufferPropertiesEXT<'_>, ty: vk::DescriptorType) -> Result<usize, String> {
    use vk::DescriptorType as T;
    let size = match ty {
        T::SAMPLED_IMAGE => sizes.sampled_image_descriptor_size,
        T::STORAGE_IMAGE => sizes.storage_image_descriptor_size,
        T::STORAGE_BUFFER => sizes.storage_buffer_descriptor_size,
        T::UNIFORM_TEXEL_BUFFER => sizes.uniform_texel_buffer_descriptor_size,
        T::STORAGE_TEXEL_BUFFER => sizes.storage_texel_buffer_descriptor_size,
        T::UNIFORM_BUFFER => sizes.uniform_buffer_descriptor_size,
        T::SAMPLER => sizes.sampler_descriptor_size,
        T::ACCELERATION_STRUCTURE_KHR => sizes.acceleration_structure_descriptor_size,
        other => return Err(format!("set 0 has no {other:?}")),
    };
    if size == 0 || size > LONGEST { Err(format!("a {ty:?} descriptor of {size} bytes")) } else { Ok(size) }
}

/// Set 0 of one case on the card.
pub(super) struct GameSet {
    address: u64,
    /// Whether set 1 and set 2 hold samplers.
    samplers: [bool; 2],
}

impl GameSet {
    /// `layout` is made of `arrays`; `samplers`: whether set 1 and set 2 hold any.
    pub(super) fn new(scope: &mut Scope<'_>, layout: vk::DescriptorSetLayout, arrays: &[Array], samplers: [bool; 2], shown: &Shown<'_>) -> Result<Self, String> {
        let dev = scope.dev;
        let DescriptorBuffers { ext, sizes } = on(dev)?;
        let bytes = unsafe { ext.get_descriptor_set_layout_size(layout) };
        let usage = vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let others = scope.buffer_memory;
        scope.buffer_memory |= vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let made = scope.buffer(bytes, usage);
        scope.buffer_memory = others;
        let made = made?;
        if !made.va.is_multiple_of(sizes.descriptor_buffer_offset_alignment.max(1)) {
            return Err(format!("the descriptors lie at {:#x}, the card wants them on {}", made.va, sizes.descriptor_buffer_offset_alignment));
        }
        // The engine's fallback in every sampler slot: linear, clamped.
        let fallback = SamplerParams {
            mag: vk::Filter::LINEAR,
            min: vk::Filter::LINEAR,
            mip: vk::SamplerMipmapMode::LINEAR,
            address: [vk::SamplerAddressMode::CLAMP_TO_EDGE; 3],
            anisotropy: None,
            compare: None,
            reduction: vk::SamplerReductionMode::WEIGHTED_AVERAGE,
            border: vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            mip_lod_bias: 0.0,
            min_lod: 0.0,
            max_lod: f32::MAX,
        };
        let fallback = create_sampler(scope, &fallback)?;
        for &(binding, ty, count) in arrays {
            let size = size_of(sizes, ty)?;
            let encode = |data: vk::DescriptorDataEXT<'_>| {
                let mut out = [0u8; LONGEST];
                unsafe { ext.get_descriptor(&vk::DescriptorGetInfoEXT::default().ty(ty).data(data), &mut out[..size]) };
                out
            };
            use vk::DescriptorType as T;
            // As the engine's null views: no view in the general layout, address 0 with a format where one is wanted.
            let (no_image, nothing, no_texels) = (vk::DescriptorImageInfo::default().image_layout(vk::ImageLayout::GENERAL), memory(0, 0, vk::Format::UNDEFINED), memory(0, 0, vk::Format::R32_UINT));
            let null = match ty {
                T::SAMPLED_IMAGE => encode(vk::DescriptorDataEXT { p_sampled_image: &no_image }),
                T::STORAGE_IMAGE => encode(vk::DescriptorDataEXT { p_storage_image: &no_image }),
                T::STORAGE_BUFFER => encode(vk::DescriptorDataEXT { p_storage_buffer: &nothing }),
                T::UNIFORM_BUFFER => encode(vk::DescriptorDataEXT { p_uniform_buffer: &nothing }),
                T::UNIFORM_TEXEL_BUFFER => encode(vk::DescriptorDataEXT { p_uniform_texel_buffer: &no_texels }),
                T::STORAGE_TEXEL_BUFFER => encode(vk::DescriptorDataEXT { p_storage_texel_buffer: &no_texels }),
                T::SAMPLER => encode(vk::DescriptorDataEXT { p_sampler: &fallback }),
                _ => encode(vk::DescriptorDataEXT { acceleration_structure: 0 }),
            };
            let mut array = null[..size].repeat(count as usize);
            let mut put = |slot: usize, bytes: [u8; LONGEST]| -> Result<(), String> {
                let at = slot * size;
                array.get_mut(at..at + size).ok_or_else(|| format!("slot {slot} of {count} in {ty:?}"))?.copy_from_slice(&bytes[..size]);
                Ok(())
            };
            match ty {
                T::SAMPLED_IMAGE | T::STORAGE_IMAGE => {
                    let images = if ty == T::SAMPLED_IMAGE { shown.sampled } else { shown.storage };
                    for (slot, info) in images.iter().enumerate().filter(|(_, i)| i.image_view != vk::ImageView::null()) {
                        put(slot, encode(if ty == T::SAMPLED_IMAGE { vk::DescriptorDataEXT { p_sampled_image: info } } else { vk::DescriptorDataEXT { p_storage_image: info } }))?;
                    }
                }
                T::STORAGE_BUFFER => {
                    for (slot, &(at, len)) in shown.buffers.iter().enumerate().filter(|(_, b)| b.0 != 0) {
                        put(slot, encode(vk::DescriptorDataEXT { p_storage_buffer: &memory(at, len, vk::Format::UNDEFINED) }))?;
                    }
                }
                T::UNIFORM_TEXEL_BUFFER | T::STORAGE_TEXEL_BUFFER => {
                    let texels = if ty == T::UNIFORM_TEXEL_BUFFER { &shown.uniform_texels } else { &shown.storage_texels };
                    for (slot, t) in texels.iter().enumerate().filter_map(|(slot, t)| Some((slot, (*t)?))) {
                        let info = memory(t.at, t.len, t.format);
                        put(slot, encode(if ty == T::UNIFORM_TEXEL_BUFFER { vk::DescriptorDataEXT { p_uniform_texel_buffer: &info } } else { vk::DescriptorDataEXT { p_storage_texel_buffer: &info } }))?;
                    }
                }
                T::SAMPLER => {
                    for (slot, sampler) in &shown.samplers {
                        put(*slot as usize, encode(vk::DescriptorDataEXT { p_sampler: sampler }))?;
                    }
                }
                _ => {}
            }
            made.write(unsafe { ext.get_descriptor_set_layout_binding_offset(layout, binding) }, &array)?;
        }
        Ok(Self { address: made.va, samplers })
    }

    pub(super) fn record_bind(&self, dev: &TargetDevice, cmd: vk::CommandBuffer, bundle: &PipelineBundle<'_>) {
        let ext = &dev.desc_buffer.as_ref().expect("the set was made with it").ext;
        let usage = vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT;
        unsafe {
            ext.cmd_bind_descriptor_buffers(cmd, &[vk::DescriptorBufferBindingInfoEXT::default().address(self.address).usage(usage)]);
            ext.cmd_set_descriptor_buffer_offsets(cmd, bundle.bind_point, bundle.layout, 0, &[0], &[0]);
            for (set, _) in (1u32..).zip(self.samplers).filter(|(_, any)| *any) {
                ext.cmd_bind_descriptor_buffer_embedded_samplers(cmd, bundle.bind_point, bundle.layout, set);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_arrays_have_the_games_lengths() {
        let lists = bindings(false);
        assert_eq!(lists.iter().map(|b| b.0).collect::<Vec<_>>(), [0, 1, 2, 3, 4, 5, 6]);
        assert!(lists.iter().all(|b| b.2 == if b.0 == BIND_SAMPLER_HEAP { 2048 } else { 524_288 }));
        let records = bindings(true);
        assert_eq!(records.last(), Some(&(7, vk::DescriptorType::UNIFORM_BUFFER, 6144)));
        assert!(records[..7].iter().all(|b| b.2 == if b.0 == BIND_SAMPLER_HEAP { 2048 } else { vesuvite_gpu_abi::FINAL_VIEW_SLOTS }));
    }
}
