use std::collections::{BTreeMap, BTreeSet};

use ash::vk;
use vesuvite_shader::{
    RootType,
    emit::{self, StaticSampler},
    emit_spirv::{
        self as spv, HeapImageDims, RootDescKind, SpirvShader, TranslatedSpirv,
        types::{dec, dim, img_fmt, op},
    },
};

use super::gpu::{CorpusJob, CorpusReadback, JobImage, JobPtr, JobSampler, Set0Binding, Set0Desc};
use super::resources::{invalid, validate_resource_plan};
use super::types::*;

const GLOBALS: usize = 0;
const ROOT: usize = 1;
const USER: usize = 2;
const TABLES: usize = 3;
const SHIFTS: usize = 4;
const STRIDES: usize = 5;
const ZERO: usize = 6;
const SINK: usize = 7;
const DATA: usize = 8;
const SLOTS: usize = HEAP_NULL_SLOT as usize + 1;

pub(super) fn instructions(words: &[u32]) -> impl Iterator<Item = (u16, &[u32])> {
    let mut rest = words.get(5..).unwrap_or_default();
    std::iter::from_fn(move || {
        let first = *rest.first()?;
        let size = (first >> 16) as usize;
        let inst = rest.get(1..size)?;
        rest = &rest[size..];
        Some((first as u16, inst))
    })
}

pub(super) fn image_format(fmt: ImageFormat) -> vk::Format {
    use ImageFormat::*;
    match fmt {
        R32Uint => vk::Format::R32_UINT,
        R64Uint => vk::Format::R64_UINT,
        R32Sfloat => vk::Format::R32_SFLOAT,
        D32Sfloat => vk::Format::D32_SFLOAT,
        Rgba32Sfloat => vk::Format::R32G32B32A32_SFLOAT,
        Rgba16Sfloat => vk::Format::R16G16B16A16_SFLOAT,
        Rgba32Uint => vk::Format::R32G32B32A32_UINT,
    }
}

pub(super) fn image_shape(spec: &ImageSpec) -> (vk::ImageViewType, [u32; 3], u32) {
    use ImageShape::*;
    let view = match spec.shape {
        Dim1D => vk::ImageViewType::TYPE_1D,
        Dim2D => vk::ImageViewType::TYPE_2D,
        Dim3D => vk::ImageViewType::TYPE_3D,
        Cube => vk::ImageViewType::CUBE,
        Dim1DArray => vk::ImageViewType::TYPE_1D_ARRAY,
        Dim2DArray => vk::ImageViewType::TYPE_2D_ARRAY,
    };
    let (depth, layers) = if spec.shape == Dim3D {
        (spec.depth_or_layers, 1)
    } else {
        (1, spec.depth_or_layers)
    };
    (view, [spec.width, spec.height, depth], layers)
}

fn typed_format(code: u32) -> Result<vk::Format, Failure> {
    Ok(match code {
        11 => vk::Format::R16_UINT,
        13 => vk::Format::R16_SFLOAT,
        29 => vk::Format::R16G16_SFLOAT,
        69 => vk::Format::R16G16B16A16_UINT,
        62 => vk::Format::R32G32_UINT,
        63 => vk::Format::R32G32_SINT,
        64 => vk::Format::R32G32_SFLOAT,
        72 => vk::Format::R32G32B32_UINT,
        73 => vk::Format::R32G32B32_SINT,
        74 => vk::Format::R32G32B32_SFLOAT,
        20 => vk::Format::R32_UINT,
        21 => vk::Format::R32_SINT,
        22 => vk::Format::R32_SFLOAT,
        71 => vk::Format::R16G16B16A16_SFLOAT,
        75 => vk::Format::R32G32B32A32_UINT,
        76 => vk::Format::R32G32B32A32_SINT,
        77 => vk::Format::R32G32B32A32_SFLOAT,
        _ => return Err(invalid(format!("unknown typed buffer format {code}"))),
    })
}

fn validate_image(
    ty: &[u32],
    scalar: (u16, &[u32]),
    format: vk::Format,
    shape: Option<ImageShape>,
    storage: bool,
) -> Result<(), Failure> {
    use ImageShape::*;
    let expected = match format {
        vk::Format::R16_UINT => img_fmt::R16UI,
        vk::Format::R16G16B16A16_UINT => img_fmt::RGBA16UI,
        vk::Format::R16_SFLOAT => img_fmt::R16F,
        vk::Format::R16G16_SFLOAT => img_fmt::RG16F,
        vk::Format::R32G32_UINT => img_fmt::RG32UI,
        vk::Format::R32G32_SINT => img_fmt::RG32I,
        vk::Format::R32G32_SFLOAT => img_fmt::RG32F,
        vk::Format::R32G32B32_UINT | vk::Format::R32G32B32_SINT | vk::Format::R32G32B32_SFLOAT => {
            img_fmt::UNKNOWN
        }
        vk::Format::R32_UINT => img_fmt::R32UI,
        vk::Format::R32_SINT => img_fmt::R32I,
        vk::Format::R64_UINT => img_fmt::R64UI,
        vk::Format::R32_SFLOAT | vk::Format::D32_SFLOAT => img_fmt::R32F,
        vk::Format::R32G32B32A32_SFLOAT => img_fmt::RGBA32F,
        vk::Format::R16G16B16A16_SFLOAT => img_fmt::RGBA16F,
        vk::Format::R32G32B32A32_UINT => img_fmt::RGBA32UI,
        vk::Format::R32G32B32A32_SINT => img_fmt::RGBA32I,
        _ => return Err(invalid(format!("unrecognized Vulkan view {format:?}"))),
    };
    let numeric = match expected {
        img_fmt::UNKNOWN if format == vk::Format::R32G32B32_UINT => {
            matches!(scalar, (op::TYPE_INT, [_, 32, 0]))
        }
        img_fmt::UNKNOWN if format == vk::Format::R32G32B32_SINT => {
            matches!(scalar, (op::TYPE_INT, [_, 32, 1]))
        }
        img_fmt::R16UI
        | img_fmt::RGBA16UI
        | img_fmt::R32UI
        | img_fmt::RG32UI
        | img_fmt::RGBA32UI => matches!(scalar, (op::TYPE_INT, [_, 32, 0])),
        img_fmt::R64UI => matches!(scalar, (op::TYPE_INT, [_, 64, 0])),
        img_fmt::R32I | img_fmt::RG32I | img_fmt::RGBA32I => {
            matches!(scalar, (op::TYPE_INT, [_, 32, 1]))
        }
        _ => matches!(scalar, (op::TYPE_FLOAT, [_, 32])),
    };
    let (dimension, array) = match shape {
        None => (dim::BUFFER, 0),
        Some(Dim1D) => (dim::DIM_1D, 0),
        Some(Dim2D) => (dim::DIM_2D, 0),
        Some(Dim3D) => (dim::DIM_3D, 0),
        Some(Cube) => (dim::CUBE, 0),
        Some(Dim1DArray) => (dim::DIM_1D, 1),
        Some(Dim2DArray) => (dim::DIM_2D, 1),
    };
    if !numeric
        || ty[2] != dimension
        || ty[4] != array
        || ty[5] != 0
        || ty[6] != 1 + u32::from(storage)
        || ty[3] == 1 && format != vk::Format::D32_SFLOAT
        || ty[7] != img_fmt::UNKNOWN && ty[7] != expected
    {
        return Err(invalid(format!(
            "SPIR-V image {ty:?} / {scalar:?} incompatible with {format:?} {shape:?}"
        )));
    }
    Ok(())
}

fn validate_layout(
    shader: &SpirvShader,
    plan: &ResourcePlan,
    bindings: &BTreeMap<u32, Set0Binding>,
) -> Result<(), Failure> {
    let mut types = BTreeMap::new();
    let mut sets = BTreeMap::new();
    let mut locations = BTreeMap::new();
    let mut vars = BTreeMap::new();
    for (code, args) in instructions(&shader.spirv) {
        match code {
            op::DECORATE if args.len() == 3 && args[1] == dec::DESCRIPTOR_SET => {
                sets.insert(args[0], args[2]);
            }
            op::DECORATE if args.len() == 3 && args[1] == dec::BINDING => {
                locations.insert(args[0], args[2]);
            }
            op::VARIABLE => {
                vars.insert(args[1], args[0]);
            }
            op::TYPE_INT
            | op::TYPE_FLOAT
            | op::TYPE_IMAGE
            | op::TYPE_SAMPLER
            | op::TYPE_STRUCT
            | op::TYPE_POINTER
            | op::TYPE_ARRAY
            | op::TYPE_RUNTIME_ARRAY => {
                types.insert(args[0], (code, args));
            }
            _ => {}
        }
    }
    let lookup = |id: &u32| {
        types
            .get(id)
            .copied()
            .ok_or_else(|| invalid(format!("missing SPIR-V type {id}")))
    };
    let mut seen = BTreeSet::new();
    let mut samplers = BTreeSet::new();
    for (var, binding) in locations {
        let set = *sets
            .get(&var)
            .ok_or_else(|| invalid("binding without set"))?;
        let (op::TYPE_POINTER, [_, _, pointee]) = lookup(
            vars.get(&var)
                .ok_or_else(|| invalid("binding without variable"))?,
        )?
        else {
            return Err(invalid("descriptor is not a pointer"));
        };
        let mut ty = lookup(pointee)?;
        if set == spv::SET_SAMPLERS_STAGE0 {
            if ty.0 != op::TYPE_SAMPLER
                || binding as usize >= shader.samplers.len()
                || !samplers.insert(binding)
            {
                return Err(invalid("unexpected CS sampler binding"));
            }
            continue;
        }
        if set != spv::SET_BINDLESS || binding == spv::BIND_SAMPLER_HEAP {
            return Err(invalid(format!(
                "unexpected descriptor set {set} binding {binding}"
            )));
        }
        let b = bindings
            .get(&binding)
            .ok_or_else(|| invalid(format!("no plan for set 0 binding {binding}")))?;
        seen.insert(binding);
        if matches!(ty.0, op::TYPE_ARRAY | op::TYPE_RUNTIME_ARRAY) {
            ty = lookup(&ty.1[1])?;
        }
        if binding == spv::BIND_STORAGE_BUFFER && ty.0 == op::TYPE_STRUCT {
            continue;
        }
        if ty.0 != op::TYPE_IMAGE {
            return Err(invalid("expected image or texel descriptor"));
        }
        for desc in &b.slots {
            let (format, shape, storage) = match *desc {
                Set0Desc::Null => continue,
                Set0Desc::Image { image } => {
                    let spec = &plan.images[image];
                    (image_format(spec.format), Some(spec.shape), spec.storage)
                }
                Set0Desc::Texel { format, .. } => {
                    (format, None, binding == spv::BIND_STORAGE_TEXEL)
                }
                Set0Desc::Buffer { .. } => return Err(invalid("storage buffer declared as image")),
                Set0Desc::Accel => return Err(invalid("acceleration structure declared as image")),
                Set0Desc::MsImage { .. } => return Err(invalid("multisampled image unsupported in isa matrix")),
                Set0Desc::Sampler { .. } => return Err(invalid("sampler declared as image")),
            };
            validate_image(ty.1, lookup(&ty.1[1])?, format, shape, storage)?;
        }
    }
    if seen.len() != bindings.len() || samplers.len() != shader.samplers.len() {
        return Err(invalid("missing emitted descriptor or sampler binding"));
    }
    Ok(())
}

fn sampler(
    spec: &SamplerSpec,
    words: [u32; 4],
    emitted: StaticSampler,
) -> Result<JobSampler, Failure> {
    let mut s = StaticSampler::from_words(spec.words);
    if spec.compare {
        s.filter |= 0x80;
    }
    if spec.is_ps
        || words != spec.words
        || emitted != s
        || (s.filter & 0x14 == 0x14) != spec.linear_filter
        || (s.filter & 0x180 == 0x80) != spec.compare
        || s.filter & 0x40 != 0
        || spec.words[3] >> 30 == 3
    {
        return Err(invalid(format!(
            "unexpected CS sampler {spec:?}, emitted {words:x?} {emitted:?}"
        )));
    }
    let filter = |flag: u32| {
        if s.filter & flag != 0 {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        }
    };
    Ok(JobSampler {
        mag: filter(4),
        min: filter(16),
        mip: if s.filter & 1 != 0 {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        },
        address: s.address.map(|m| match m {
            1 => vk::SamplerAddressMode::REPEAT,
            2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
            3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
            5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
            _ => unreachable!(),
        }),
        compare: spec
            .compare
            .then(|| vk::CompareOp::from_raw((s.comparison - 1) as i32)),
        reduction: match s.filter >> 7 {
            2 => Some(vk::SamplerReductionMode::MIN),
            3 => Some(vk::SamplerReductionMode::MAX),
            _ => None,
        },
        border: match s.border {
            1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        },
        mip_lod_bias: s.mip_lod_bias,
        min_lod: s.min_lod,
        max_lod: s.max_lod,
        anisotropy: None,
    })
}

fn buffer_index(plan: &ResourcePlan, id: BufferId) -> Result<usize, Failure> {
    plan.buffers
        .iter()
        .position(|b| b.id == id)
        .map(|i| DATA + i)
        .ok_or_else(|| invalid(format!("missing {id:?}")))
}

fn put(bytes: &mut [u8], index: u32, value: u32) {
    let start = 4 * index as usize;
    bytes[start..start + 4].copy_from_slice(&value.to_le_bytes());
}

/// The tagged length header each v2 table root reads at the word before it.
pub(super) fn table_headers(
    plan: &ResourcePlan,
    _compiler: vesuvite_shader::CompilerProvenance,
) -> Result<Vec<(u32, u32)>, String> {
    let mut bases: Vec<u32> = plan
        .root_args
        .iter()
        .filter_map(|a| match a {
            RootArg::GuestTable { base_entry, .. } => Some(base_entry.0),
            _ => None,
        })
        .collect();
    bases.sort_unstable();
    bases.dedup();
    let mut out = Vec::new();
    for (i, &base) in bases.iter().enumerate() {
        let at = base.checked_sub(1).ok_or("a v2 table cannot start at word 0")?;
        let end = bases.get(i + 1).map_or(u32::MAX, |next| next - 1);
        if plan.table_bindings.iter().any(|b| b.entry.0 == at) {
            return Err(format!("table header at word {at} overlaps an entry"));
        }
        let len = plan
            .table_bindings
            .iter()
            .filter(|b| (base..end).contains(&b.entry.0))
            .map(|b| b.entry.0 - base + 1)
            .max()
            .unwrap_or(0);
        if len > vesuvite_shader::TABLE_HEADER_LEN_MASK {
            return Err(format!("table of {len} entries overflows its header"));
        }
        out.push((at, vesuvite_shader::TABLE_HEADER_TAG | len));
    }
    Ok(out)
}

fn heap(plan: &ResourcePlan, job: &mut CorpusJob<'_>, shader: &SpirvShader) -> Result<(), Failure> {
    for (at, header) in table_headers(plan, super::selector::selected_compiler()).map_err(invalid)? {
        put(&mut job.buffers[TABLES], at, header);
    }
    let mut bindings = BTreeMap::new();
    for entry in &plan.table_bindings {
        let slot = entry.slot.0;
        put(&mut job.buffers[TABLES], entry.entry.0, slot);
        let (binding, ty, desc, words) = match entry.target {
            HeapTarget::Buffer(id) => {
                let buf = buffer_index(plan, id)?;
                let spec = &plan.buffers[buf - DATA];
                let range = u64::from(spec.num_records) * u64::from(spec.stride.max(1));
                if range == 0 || range > spec.init_bytes.len() as u64 {
                    return Err(invalid(format!("invalid descriptor range for {id:?}")));
                }
                let words = [0, spec.stride.max(1)];
                match spec.usage {
                    BufferUsage::TypedReadOnly | BufferUsage::TypedReadWrite => {
                        let format = typed_format(spec.format)?;
                        let width = match spec.format {
                            11 | 13 => 2,
                            20..=29 => 4,
                            62..=71 => 8,
                            72..=74 => 12,
                            75..=77 => 16,
                            _ => unreachable!(),
                        };
                        if !range.is_multiple_of(width) {
                            return Err(invalid("partial texel in buffer view"));
                        }
                        let (n, ty) = if spec.usage == BufferUsage::TypedReadOnly {
                            (
                                spv::BIND_UNIFORM_TEXEL,
                                vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                            )
                        } else {
                            (
                                spv::BIND_STORAGE_TEXEL,
                                vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                            )
                        };
                        (
                            n,
                            ty,
                            Set0Desc::Texel {
                                buf,
                                offset: 0,
                                range,
                                format,
                            },
                            words,
                        )
                    }
                    _ => (
                        spv::BIND_STORAGE_BUFFER,
                        vk::DescriptorType::STORAGE_BUFFER,
                        Set0Desc::Buffer {
                            buf,
                            offset: 0,
                            range,
                        },
                        words,
                    ),
                }
            }
            HeapTarget::Image(id) => {
                let image = plan
                    .images
                    .iter()
                    .position(|i| i.id == id)
                    .ok_or_else(|| invalid("missing image"))?;
                let spec = &plan.images[image];
                let hw_type = super::descriptors::encode_tsharp(0, spec)?[3] >> 28;
                let words = HeapImageDims {
                    width: spec.width,
                    height: spec.height,
                    depth: spec.depth_or_layers,
                    base_level: 0,
                    last_level: spec.mips - 1,
                    hw_type,
                }
                .to_words()
                .map_err(invalid)?;
                let (n, ty) = if spec.storage {
                    (spv::BIND_STORAGE_IMAGE, vk::DescriptorType::STORAGE_IMAGE)
                } else {
                    (spv::BIND_SAMPLED_IMAGE, vk::DescriptorType::SAMPLED_IMAGE)
                };
                (n, ty, Set0Desc::Image { image }, words)
            }
        };
        put(&mut job.buffers[SHIFTS], slot, words[0]);
        put(&mut job.buffers[STRIDES], slot, words[1]);
        let b = bindings.entry(binding).or_insert_with(|| Set0Binding {
            binding,
            ty,
            slots: vec![Set0Desc::Null; SLOTS],
        });
        b.slots[slot as usize] = desc;
    }
    validate_layout(shader, plan, &bindings)?;
    job.set0 = bindings.into_values().collect();
    Ok(())
}
fn roots(
    plan: &ResourcePlan,
    job: &mut CorpusJob<'_>,
    shader: &SpirvShader,
) -> Result<(), Failure> {
    let arg = |slot: u8| {
        plan.root_args.iter().find(|a| {
            let (RootArg::Constants { slot: s, .. }
            | RootArg::BufferBda { slot: s, .. }
            | RootArg::GuestTable { slot: s, .. }) = a;
            s.0 == u32::from(slot)
        })
    };
    for (i, b) in shader.root_bindings.iter().enumerate() {
        let Some(RootArg::BufferBda { buffer, kind, .. }) = arg(b.slot) else {
            return Err(invalid(format!("missing root {b:?}")));
        };
        if !matches!(
            (b.kind, *kind),
            (RootDescKind::Srv, 0) | (RootDescKind::Cbv, 2) | (RootDescKind::Uav, 3)
        ) {
            return Err(invalid(format!("root kind mismatch {b:?} vs {kind}")));
        }
        let target = buffer_index(plan, *buffer)?;
        job.ptrs.push(JobPtr {
            buf: ROOT,
            at: spv::ROOT_OFF_DESCS as usize + 16 * i,
            target,
            offset: 0,
            size: Some(plan.buffers[target - DATA].init_bytes.len() as u32),
        });
    }
    let mut ptrs = BTreeSet::new();
    let mut constants = BTreeSet::new();
    let mut used = BTreeSet::new();
    for u in &shader.user_data {
        if !used.insert(u.index) {
            return Err(invalid("duplicate user data index"));
        }
        let value = match (u.root, arg(u.slot)) {
            (RootType::Constants, Some(RootArg::Constants { words, .. })) => *words
                .get(u.dword as usize)
                .ok_or_else(|| invalid("constant dword out of range"))?,
            (RootType::Table, Some(RootArg::GuestTable { base_entry, .. })) if u.dword == 0 => {
                base_entry.0 * 32
            }
            (RootType::Other(emit::USER_GROUP_BASE), _) if u.dword == 0 => 0,
            (RootType::Other(emit::USER_VIEW_BIAS), Some(RootArg::BufferBda { .. }))
                if u.dword == 0 =>
            {
                0
            }
            (RootType::Descriptor, Some(RootArg::BufferBda { buffer, .. })) if u.dword < 2 => {
                let first = u
                    .index
                    .checked_sub(u.dword)
                    .ok_or_else(|| invalid("invalid BDA index"))?;
                let target = buffer_index(plan, *buffer)?;
                ptrs.insert((first, target));
                continue;
            }
            (RootType::Other(k), Some(RootArg::GuestTable { base_entry, .. }))
                if k.wrapping_sub(emit::USER_VIEW_ADDRESS) < 2 && u.dword.is_multiple_of(8) =>
            {
                let first = u
                    .index
                    .checked_sub(k - emit::USER_VIEW_ADDRESS)
                    .ok_or_else(|| invalid("invalid view address index"))?;
                let Some(HeapTarget::Buffer(id)) = plan
                    .table_bindings
                    .iter()
                    .find(|e| e.entry.0 == base_entry.0 + u.dword / 8)
                    .map(|e| e.target)
                else {
                    return Err(invalid("unknown view address"));
                };
                ptrs.insert((first, buffer_index(plan, id)?));
                continue;
            }
            _ => return Err(invalid(format!("unresolved user data {u:?}"))),
        };
        constants.insert(u.index);
        put(&mut job.buffers[USER], u.index, value);
        if u.index < spv::INLINE_USER_DATA_CS {
            put(&mut job.push[spv::PC_OFF_CS_UD as usize..], u.index, value);
        }
    }
    let mut occupied = constants;
    for (first, target) in ptrs {
        for idx in [first, first + 1] {
            if !occupied.insert(idx) {
                return Err(invalid("overlapping BDA patches"));
            }
        }
        let at = first as usize * 4;
        if at + 8 > job.buffers[USER].len() || first + 1 == spv::INLINE_USER_DATA_CS {
            return Err(invalid("split user data BDA"));
        }
        job.ptrs.push(JobPtr {
            buf: USER,
            at,
            target,
            offset: 0,
            size: None,
        });
        if first < spv::INLINE_USER_DATA_CS {
            job.push_ptrs
                .push((spv::PC_OFF_CS_UD as usize + at, target, 0));
        }
    }
    Ok(())
}

fn guard(len: u32) -> impl Iterator<Item = u8> {
    0x5a5a_a5a5u32
        .to_le_bytes()
        .into_iter()
        .cycle()
        .take(len as usize)
}

pub(super) fn build_job<'a>(
    case: &Case,
    translated: &'a TranslatedSpirv,
) -> Result<CorpusJob<'a>, Failure> {
    validate_resource_plan(&case.resources)?;
    let plan = &case.resources;
    let shader = &translated.shader;
    if shader.stage != vesuvite_shader::HwStage::Cs {
        return Err(invalid("unsupported compute ABI"));
    }
    let entries = plan
        .table_bindings
        .iter()
        .map(|b| b.entry.0 as usize + 1)
        .max()
        .unwrap_or(1);
    let mut job = CorpusJob {
        spirv: shader.spirv_bytes(),
        required_subgroup_size: shader.required_subgroup_size,
        groups: case.launch.groups,
        push: [0; spv::PUSH_CONSTANTS_SIZE as usize],
        push_ptrs: vec![
            (spv::PC_OFF_GLOBALS_BDA as usize, GLOBALS, 0),
            (spv::PC_OFF_STAGE0_ROOT_BDA as usize, ROOT, 0),
        ],
        buffers: vec![
            vec![0; spv::GLOBAL_BUFFERS_SIZE as usize],
            vec![0; spv::ROOT_OFF_DESCS as usize + 16 * shader.root_bindings.len()],
            vec![0; 4 * shader.user_data_dwords().max(4) as usize],
            vec![0; 4 * entries],
            vec![0; 4 * SLOTS],
            vec![0; 4 * SLOTS],
            vec![0; 65536],
            vec![0; 65536],
        ],
        ptrs: vec![],
        set0: vec![],
        images: vec![],
        samplers: vec![],
        records: None,
    };
    for (at, target) in [
        (spv::GLOBAL_OFF_TABLES, TABLES),
        (spv::GLOBAL_OFF_SHIFTS, SHIFTS),
        (spv::GLOBAL_OFF_MEMORY, ZERO),
        (spv::GLOBAL_OFF_STRIDES, STRIDES),
        (spv::GLOBAL_OFF_RT_COUNTS, ZERO),
        (spv::GLOBAL_OFF_FAULTS, SINK),
        (spv::GLOBAL_OFF_POOL, ZERO),
        (spv::GLOBAL_OFF_ZERO_VA, ZERO),
        (spv::GLOBAL_OFF_SINK_VA, SINK),
    ] {
        job.ptrs.push(JobPtr {
            buf: GLOBALS,
            at: at as usize,
            target,
            offset: 0,
            size: (at < spv::GLOBAL_OFF_ZERO_VA).then_some(job.buffers[target].len() as u32),
        });
    }
    job.ptrs.push(JobPtr {
        buf: ROOT,
        at: spv::ROOT_OFF_USER_DATA as usize,
        target: USER,
        offset: 0,
        size: Some(job.buffers[USER].len() as u32),
    });
    for b in &plan.buffers {
        if b.init_bytes.is_empty() || b.init_bytes.len() > u32::MAX as usize {
            return Err(invalid("invalid buffer size"));
        }
        let mut bytes = b.init_bytes.clone();
        bytes.extend(guard(b.guard_tail_bytes));
        job.buffers.push(bytes);
    }
    roots(plan, &mut job, shader)?;
    for im in &plan.images {
        if im.format == ImageFormat::R64Uint {
            if !im.storage || plan.images.len() != 1 {
                return Err(invalid("R64 requires one storage image"));
            }
            continue;
        }
        let (view_type, extent, layers) = image_shape(im);
        job.images.push(JobImage {
            view_type,
            format: image_format(im.format),
            extent,
            layers,
            mips: im.mips,
            storage: im.storage,
            texels: im.canonical_texels.clone(),
        });
    }
    let explicit_fetch = matches!(
        case.key.name.as_str(),
        "image_gather4_l" | "image_gather4_l_o"
    ) && shader.samplers.is_empty();
    if (!explicit_fetch && plan.samplers.len() != shader.samplers.len())
        || shader.samplers.len() != shader.static_samplers.len()
    {
        return Err(invalid("sampler count mismatch"));
    }
    for (i, &words) in shader.samplers.iter().enumerate() {
        job.samplers.push(sampler(
            &plan.samplers[i],
            words,
            shader.static_samplers[i],
        )?);
    }
    heap(plan, &mut job, shader)?;
    Ok(job)
}

pub(super) fn readback(plan: &ResourcePlan, raw: CorpusReadback) -> Result<Readback, Failure> {
    let fail = |detail: String| Failure {
        phase: FailurePhase::Readback,
        ..invalid(detail)
    };
    let mut out = Readback::default();
    if raw.buffers.len() != DATA + plan.buffers.len() || raw.images.len() != plan.images.len() {
        return Err(fail("readback count mismatch".into()));
    }
    for (b, mut bytes) in plan.buffers.iter().zip(raw.buffers.into_iter().skip(DATA)) {
        let len = b.init_bytes.len();
        if bytes
            .get(len..)
            .is_none_or(|tail| !tail.iter().copied().eq(guard(b.guard_tail_bytes)))
        {
            return Err(fail(format!("short or corrupted guard for {:?}", b.id)));
        }
        bytes.truncate(len);
        let region = match b.usage {
            BufferUsage::OutputUav => RegionName::Output,
            _ if b.readback => RegionName::MutableBuffer(b.id),
            _ => continue,
        };
        if out.regions.insert(region, bytes).is_some() {
            return Err(fail(format!("duplicate readback {region:?}")));
        }
    }
    for (im, data) in plan.images.iter().zip(raw.images) {
        if im.readback {
            let bytes = data
                .filter(|v| v.len() == im.canonical_texels.len())
                .ok_or_else(|| fail(format!("missing or wrong size {:?}", im.id)))?;
            out.regions.insert(RegionName::MutableImage(im.id), bytes);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_width_texels_stay_unsigned_and_compare_is_instruction_specific() {
        assert_eq!(typed_format(11).unwrap(), vk::Format::R16_UINT);
        assert_eq!(typed_format(69).unwrap(), vk::Format::R16G16B16A16_UINT);
        let mut words = SAMPLER_POINT_POINT_CLAMP;
        words[0] |= 3 << 12;
        let spec = SamplerSpec {
            id: SamplerId(0),
            words,
            is_ps: false,
            linear_filter: false,
            compare: true,
        };
        let mut decoded = StaticSampler::from_words(words);
        assert!(sampler(&spec, words, decoded).is_err());
        decoded.filter |= 0x80;
        assert_eq!(
            sampler(&spec, words, decoded).unwrap().compare,
            Some(vk::CompareOp::LESS_OR_EQUAL)
        );
        assert!(sampler(&spec, SAMPLER_LINEAR_POINT_CLAMP, decoded).is_err());
    }

    #[test]
    fn comparison_depth_and_atomic_uint_have_distinct_formats_and_sizes() {
        for (fmt, expected, bytes) in [
            (ImageFormat::D32Sfloat, vk::Format::D32_SFLOAT, 4),
            (ImageFormat::R64Uint, vk::Format::R64_UINT, 8),
        ] {
            assert_eq!(image_format(fmt), expected);
            assert_eq!(crate::capture::image_format_texel_bytes(fmt), bytes);
        }
    }
}

#[cfg(test)]
mod table_header_tests {
    use super::*;
    use vesuvite_shader::CompilerProvenance::V2;
    use vesuvite_shader::{TABLE_HEADER_LEN_MASK, TABLE_HEADER_TAG, TABLE_HEADER_TAG_MASK};

    fn plan(bases: &[u32], entries: &[u32]) -> ResourcePlan {
        ResourcePlan {
            root_args: bases
                .iter()
                .enumerate()
                .map(|(i, &b)| RootArg::GuestTable { slot: RootSlot(i as u32), base_entry: HeapEntry(b) })
                .collect(),
            table_bindings: entries
                .iter()
                .map(|&e| HeapTableBinding {
                    entry: HeapEntry(e),
                    slot: HeapSlot(LIVE_HEAP_SLOT),
                    target: HeapTarget::Buffer(BufferId(0)),
                })
                .collect(),
            ..Default::default()
        }
    }

    /// The v2 reader: the root's word must follow a tagged header whose length covers `k`.
    fn v2_reads(tables: &[u32], root: u32, k: u32) -> Option<u32> {
        let at = (root >> 5) as usize;
        let header = *tables.get(at.checked_sub(1)?)?;
        (header & TABLE_HEADER_TAG_MASK == TABLE_HEADER_TAG && k < header & TABLE_HEADER_LEN_MASK)
            .then(|| tables.get(at + k as usize).copied())
            .flatten()
    }

    #[test]
    fn f372_v2_tables_carry_their_tagged_length() {
        let base = TABLE_ENTRY_BASE;
        let p = plan(&[base], &[base, base + 2]);
        let headers = table_headers(&p, V2).unwrap();
        assert_eq!(headers, vec![(base - 1, TABLE_HEADER_TAG | 3)]);
        let mut tables = vec![0; base as usize + 4];
        for (at, h) in headers {
            tables[at as usize] = h;
        }
        tables[(base + 2) as usize] = LIVE_HEAP_SLOT;
        assert_eq!(v2_reads(&tables, base * 32, 2), Some(LIVE_HEAP_SLOT));
        assert_eq!(v2_reads(&tables, base * 32, 3), None, "k == len");
        let mut untagged = vec![0; base as usize + 4];
        untagged[(base + 2) as usize] = LIVE_HEAP_SLOT;
        assert_eq!(v2_reads(&untagged, base * 32, 2), None, "an untagged table resolves to null under v2");

        let two = plan(&[base, base + 4], &[base, base + 1, base + 4]);
        assert_eq!(
            table_headers(&two, V2).unwrap(),
            vec![(base - 1, TABLE_HEADER_TAG | 2), (base + 3, TABLE_HEADER_TAG | 1)],
            "each table's length stops before the next table's header"
        );
        assert!(table_headers(&plan(&[base, base + 1], &[base]), V2).is_err(), "header over an entry");
        assert!(table_headers(&plan(&[0], &[]), V2).is_err(), "no word before a table at 0");
        assert_eq!(table_headers(&plan(&[base], &[]), V2), Ok(vec![(base - 1, TABLE_HEADER_TAG)]));
    }
}
