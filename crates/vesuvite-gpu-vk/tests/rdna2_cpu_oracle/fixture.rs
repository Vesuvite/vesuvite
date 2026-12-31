use crate::common::{HEAP, corpus_diff::*, gpu::records_host::bound::{Bound, BoundView, Shows}, gpu::*};
use ash::vk;
use vesuvite_shader::emit_spirv::SpirvShader;
use vesuvite_shader::{NativeProgram, ResourceType, RootType, TABLE_HEADER_LEN_MASK, TABLE_HEADER_TAG, UsedResource, VerifiedProvenance};
use std::collections::{BTreeMap, BTreeSet};

pub const REGION: usize = 4096;
pub const MESH_DISPATCH: u64 = 0x792a_f18f_4ca4_c474;
pub const VA: u64 = 0x1234_ffff_0000;
const TABLE: usize = 2048;
const SLOTS: usize = HEAP.view as usize + 1;
pub const ARENA: usize = 2;
const USER: usize = 6;
const ZERO: usize = 7;
const SINK: usize = 8;
const REPORT: usize = 9;
/// Of the loop reports, under the lists.
const LOOP_SLOT: u32 = 3;

#[derive(Clone)]
pub struct View {
    pub root: RootType,
    pub slot: u8,
    pub entry: usize,
    pub stride: u32,
    pub offset: usize,
    pub kind: ResourceType,
    pub dwords: u8,
    pub texel: Option<vk::Format>,
}

impl View {
    pub fn records(&self) -> u32 {
        REGION as u32 / self.stride.max(1)
    }

    pub fn byte_len(&self) -> u64 {
        u64::from(self.records() * self.stride.max(1))
    }

    pub fn bind_texel(&mut self, format: vk::Format, direct: bool) {
        self.texel = Some(format);
        // A dynamic texel lookup populates aliases even for unrelated raw views.
        if direct && self.stride == 0 {
            self.stride = JobImage::texel_bytes(format) as u32;
        }
    }
}

pub struct BaseParts {
    pub buffers: Vec<Vec<u8>>,
    pub push: [u8; 128],
    pub ptrs: Vec<JobPtr>,
}

#[derive(Clone)]
pub struct Fixture {
    pub tables: Vec<u8>,
    pub views: Vec<View>,
    pub arena: Vec<u8>,
    hash: u64,
}

pub fn base(k: usize) -> usize {
    TABLE * (2 * k + 1)
}

const fn table_header(len: u32) -> u32 {
    TABLE_HEADER_TAG | (len & TABLE_HEADER_LEN_MASK)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binding {
    Ready,
    RayTracing,
    SamplerHeap,
    Unsupported,
}

impl Fixture {
    pub fn binding(s: &SpirvShader) -> Binding {
        use vesuvite_shader::emit::{USER_GROUP_BASE, USER_VIEW_ADDRESS, sites::USER_RTAS};
        let bindings = reflect_bindings(&s.spirv);
        let rt = s.push_plan.is_some() && bindings.contains_key(&(0, 5));
        let sampler = bindings
            .get(&(0, 4))
            .is_some_and(|types| types.len() == 1 && types.contains(&VarTy::Sampler));
        let roots = s.user_data.iter().all(|u| match u.root {
            RootType::Other(k) => {
                k == USER_GROUP_BASE
                    || k.wrapping_sub(USER_VIEW_ADDRESS) <= 1
                    || rt && k == USER_RTAS
            }
            RootType::Table
            | RootType::Constants
            | RootType::ResourceHeap
            | RootType::SamplerHeap => true,
            _ => false,
        });
        if !roots
            || !bindings.keys().all(|&key| {
                matches!(key, (0, 0..=3 | 6) | (1, _))
                    || key == (0, 5) && rt
                    || key == (0, 4) && sampler
            })
        {
            Binding::Unsupported
        } else if rt {
            Binding::RayTracing
        } else if sampler {
            Binding::SamplerHeap
        } else {
            Binding::Ready
        }
    }

    pub fn new(p: &NativeProgram, hash: u64) -> Self {
        let tables: Vec<_> = p
            .layout
            .iter()
            .filter(|r| r.root == RootType::Table)
            .map(|r| r.slot)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut views = Vec::new();
        let mut seen = BTreeSet::new();
        for u in p
            .resources()
            .filter(|u| matches!(u.root, RootType::Table | RootType::Descriptor))
        {
            let entry = u.table_offset_dwords as usize / 8;
            if !seen.insert((u.root == RootType::Table, u.slot, entry)) {
                continue;
            }
            views.push(View {
                root: u.root,
                slot: u.slot,
                entry,
                stride: u.stride,
                offset: views.len() * REGION,
                kind: u.kind,
                dwords: u.dwords,
                texel: None,
            });
        }
        let seed = hash as u32 ^ (hash >> 32) as u32;
        let mut arena = vec![0; REGION * views.len().max(1)];
        let mut state = seed;
        for word in arena.chunks_exact_mut(4) {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let x = 1 + (state >> 28);
            let bits = if state & 1 == 0 {
                (x as f32 / 16.).to_bits()
            } else {
                0
            };
            word.copy_from_slice(&bits.to_le_bytes());
        }
        let mut fixture = Self {
            tables,
            views,
            arena,
            hash,
        };
        // These reverse scatters read count - 1 - lane, then use the low 23 bits as a destination.
        match hash {
            0x715d_a27a_0501_263f => fixture.reverse_scatter(0, 3),
            0x5ff1_c28e_b259_04c0 => fixture.reverse_scatter(11, 4),
            _ => {}
        }
        fixture
    }

    pub fn table_offset(&self, slot: u8, entry: usize) -> usize {
        self.views
            .iter()
            .find(|v| v.root == RootType::Table && v.slot == slot && v.entry == entry)
            .expect("missing fixture table entry")
            .offset
    }

    fn reverse_scatter(&mut self, count_word: usize, input_entry: usize) {
        let count = self.table_offset(1, 15) + 4 * count_word;
        self.arena[count..count + 4].copy_from_slice(&32u32.to_le_bytes());
        let start = self.table_offset(1, input_entry);
        for (i, word) in self.arena[start..start + 32 * 4]
            .chunks_exact_mut(4)
            .enumerate()
        {
            word.copy_from_slice(&(i as u32).to_le_bytes());
        }
    }

    pub fn constant(&self, slot: u8, dword: u32) -> u32 {
        // At +0x1bc s8 scales the record index for a four-dword store at +0x24c.
        if (self.hash, slot, dword) == (MESH_DISPATCH, 1, 3) {
            return 16;
        }
        let seed = self.hash as u32 ^ (self.hash >> 32) as u32;
        (seed ^ u32::from(slot) ^ dword) % 16 + 1
    }

    pub fn table(&self, slot: u8) -> usize {
        self.tables
            .iter()
            .position(|&s| s == slot)
            .expect("missing table")
    }

    pub fn root(&self, slot: u8) -> &View {
        self.views
            .iter()
            .find(|v| v.root == RootType::Descriptor && v.slot == slot)
            .expect("missing root descriptor")
    }

    fn live(&self, view: &View) -> usize {
        assert!(view.entry < TABLE);
        4 + TABLE * self.table(view.slot) + view.entry
    }

    /// `job` for a shader with a push plan, translated with `k_high`; that of a shader of the lists stays as it is.
    pub fn onto_records<'a>(&self, job: CorpusJob<'a>, shader: &SpirvShader, k_high: u32) -> Result<CorpusJob<'a>, String> {
        let Some(plan) = &shader.push_plan else { return Ok(job) };
        let roots = self.views.iter().filter(|v| v.root == RootType::Descriptor).map(|v| (v.slot, (ARENA, v.offset as u64)));
        let bound = Bound { views: self.on_records(), root_views: roots.collect(), constant: &|slot, dword| Some(self.constant(slot, dword)), quad_mask: None };
        job.onto_records(Some(plan), None, k_high, LOOP_SLOT, &bound)
    }

    /// What the views are to a shader on records.
    fn on_records(&self) -> Vec<BoundView> {
        let tables = self.views.iter().filter(|v| v.root == RootType::Table);
        let what = |v: &View| match v.dwords {
            8 => Shows::Image,
            _ => Shows::Memory { buf: ARENA, offset: v.offset as u64, bytes: v.byte_len(), kind: v.kind, stride: v.stride, title: VA + v.offset as u64 },
        };
        tables.map(|v| BoundView { table: v.slot, entry: v.entry as u32, slot: self.live(v) as u32, what: what(v) }).collect()
    }

    pub fn used_resources(&self) -> Vec<UsedResource> {
        self.views
            .iter()
            .map(|v| UsedResource {
                kind: v.kind,
                root: v.root,
                slot: v.slot,
                table_offset_dwords: (v.entry as u32) * 8,
                lower_bound: 0,
                stride: v.stride,
                dwords: v.dwords,
                user_data: 0,
            })
            .collect()
    }

    /// `k_high`: what a shader on records was translated with.
    pub fn job<'a>(&self, shader: &'a SpirvShader, layout: &SpirvShader, k_high: u32) -> (CorpusJob<'a>, Self) {
        let prov = crate::common::provenance_for(&layout.spirv);
        self.job_with_provenance(shader, layout, prov.as_ref(), k_high)
    }

    pub fn job_with_provenance<'a>(
        &self,
        shader: &'a SpirvShader,
        layout: &SpirvShader,
        layout_provenance: Option<&VerifiedProvenance>,
        k_high: u32,
    ) -> (CorpusJob<'a>, Self) {
        let mut bound = self.clone();
        let BaseParts { buffers, push, ptrs } = self.base_parts(shader).unwrap_or_else(|e| panic!("{e}"));
        let mut images = Vec::new();
        let mut set0 = Vec::new();
        let accesses = match layout_provenance {
            Some(prov) => {
                let resources = self.used_resources();
                set0_accesses_from_provenance(
                    prov,
                    &self.tables,
                    &resources,
                    &layout.spirv,
                    Layout::TABLES,
                )
                .unwrap_or_else(|e| panic!("V2 provenance: {e}"))
            }
            None => {
                let push_sym = |dword: u32| {
                    let Some(u) = layout.user_data.iter().find(|u| u.index + 4 == dword) else {
                        return Sym::Dynamic;
                    };
                    match u.root {
                        RootType::Table => {
                            let k = self.table(u.slot);
                            Sym::Table {
                                k,
                                base: base(k) as i64,
                                scale: 32,
                                off: Some(0),
                            }
                        }
                        RootType::Constants => Sym::Const(self.constant(u.slot, u.dword)),
                        _ => Sym::Dynamic,
                    }
                };
                set0_accesses(&layout.spirv, &push_sym, Layout::TABLES)
            }
        };
        let mut types = BTreeMap::new();
        let mut dynamic = BTreeSet::new();
        for a in accesses {
            for arm in a.arms {
                if let Arm::Table { k, entry } = arm {
                    types
                        .entry((a.binding, k, entry))
                        .or_insert_with(BTreeSet::new)
                        .insert(a.ty);
                } else if !matches!(arm, Arm::Direct(_)) {
                    dynamic.insert(a.binding);
                }
            }
        }
        for ((set, binding), tys) in reflect_bindings(&layout.spirv) {
            if set == 1 {
                continue;
            }
            assert_eq!(set, 0);
            let ty = match binding {
                0 => vk::DescriptorType::SAMPLED_IMAGE,
                1 => vk::DescriptorType::STORAGE_IMAGE,
                2 => vk::DescriptorType::STORAGE_BUFFER,
                3 => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                6 => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                _ => panic!("unsupported set 0 binding {binding}"),
            };
            let mut slots = vec![Set0Desc::Null; SLOTS];
            for view in bound.views.iter_mut().filter(|v| v.root == RootType::Table) {
                let offset = view.offset as u64;
                let range = view.byte_len();
                let slot = self.live(view);
                if binding == 2 {
                    slots[slot] = Set0Desc::Buffer { buf: ARENA, offset, range };
                    continue;
                }
                let known = types.get(&(binding, self.table(view.slot), view.entry as i64));
                if matches!(binding, 3 | 6) && known.is_none() && !dynamic.contains(&binding) {
                    continue;
                }
                let possible = known.unwrap_or(&tys);
                if possible.len() != 1 {
                    continue;
                }
                let Some(&VarTy::Image(t)) = possible.first() else {
                    continue;
                };
                if binding == 3 || binding == 6 {
                    let format = texel_format(t);
                    if (view.kind == ResourceType::Uav) == (binding == 6) {
                        let raw =
                            types.contains_key(&(2, self.table(view.slot), view.entry as i64));
                        view.bind_texel(format, known.is_some() && !raw);
                    }
                    slots[slot] = Set0Desc::Texel { buf: ARENA, offset, range, format };
                } else if view.dwords == 8 && (view.kind == ResourceType::Uav) == (binding == 1) {
                    slots[slot] = Set0Desc::Image { image: images.len() };
                    images.push(image(t, binding == 1, slot));
                }
            }
            if binding == 2 {
                slots[LOOP_SLOT as usize] = Set0Desc::Buffer {
                    buf: REPORT,
                    offset: 0,
                    range: buffers[REPORT].len() as u64,
                };
            }
            set0.push(Set0Binding { binding, ty, slots });
        }
        let samplers = layout
            .static_samplers
            .iter()
            .map(|s| JobSampler {
                mag: vk::Filter::NEAREST,
                min: vk::Filter::NEAREST,
                mip: vk::SamplerMipmapMode::NEAREST,
                address: [vk::SamplerAddressMode::CLAMP_TO_EDGE; 3],
                compare: ((s.filter >> 7) & 3 == 1).then_some(vk::CompareOp::LESS_OR_EQUAL),
                reduction: None,
                border: vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
                mip_lod_bias: 0.,
                min_lod: 0.,
                max_lod: 0.,
                anisotropy: None,
            })
            .collect();
        let job = CorpusJob {
            spirv: shader.spirv_bytes(),
            required_subgroup_size: shader.required_subgroup_size,
            groups: [1; 3],
            push,
            push_ptrs: vec![(0, 0, 0), (8, 1, 0)],
            buffers,
            ptrs,
            set0,
            images,
            samplers,
            records: None,
        };
        // Of the bound views: a typed one may have got its stride only here.
        let job = bound.onto_records(job, shader, k_high).unwrap_or_else(|e| panic!("{e}"));
        (job, bound)
    }

    /// The heap, user-data, push and pointer buffers of `shader`'s job, independent of its set 0 layout.
    pub fn base_parts(&self, shader: &SpirvShader) -> Result<BaseParts, String> {
        if self.tables.len() > 4 {
            return Err(format!("too many fixture tables: {}", self.tables.len()));
        }
        let mut heap = vec![1u32; base(self.tables.len()) + TABLE];
        heap[0] = TABLE_HEADER_TAG;
        for k in 0..self.tables.len() {
            heap[base(k) - 1] = table_header(TABLE as u32);
        }
        let mut strides = vec![0u32; SLOTS];
        for v in self.views.iter().filter(|v| v.root == RootType::Table) {
            if v.entry >= TABLE {
                return Err(format!("table entry {} exceeds limit", v.entry));
            }
            let slot = self.live(v);
            heap[base(self.table(v.slot)) + v.entry] = slot as u32;
            strides[slot] = v.stride.max(1);
        }
        let mut user = vec![0; shader.user_data_dwords().max(4) as usize * 4];
        let mut push = [0; 128];
        for u in &shader.user_data {
            let x = match u.root {
                RootType::Table => (base(self.table(u.slot)) * 32) as u32,
                RootType::Constants => self.constant(u.slot, u.dword),
                RootType::Other(k) if k.wrapping_sub(vesuvite_shader::emit::USER_VIEW_ADDRESS) <= 1 => {
                    let entry = u.dword as usize / 8;
                    let v = self
                        .views
                        .iter()
                        .find(|v| v.root == RootType::Table && v.slot == u.slot && v.entry == entry)
                        .ok_or_else(|| format!("missing guest view slot={} entry={entry}", u.slot))?;
                    let address = VA + v.offset as u64;
                    (address >> (32 * (k - vesuvite_shader::emit::USER_VIEW_ADDRESS))) as u32
                }
                RootType::Other(vesuvite_shader::emit::USER_GROUP_BASE)
                | RootType::ResourceHeap
                | RootType::SamplerHeap => 0,
                other => return Err(format!("unknown translated user data: {other:?}")),
            };
            let i = u.index as usize * 4;
            user[i..i + 4].copy_from_slice(&x.to_le_bytes());
            if i < 112 {
                push[16 + i..20 + i].copy_from_slice(&x.to_le_bytes());
            }
        }
        let bytes = |w: Vec<u32>| w.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        let buffers = vec![
            vec![0; 128],
            vec![0; 96 + 16 * shader.root_bindings.len()],
            self.arena.clone(),
            bytes(heap),
            vec![0; SLOTS * 4],
            bytes(strides),
            user,
            vec![0; 65536],
            vec![0; 65536],
            vec![0; vesuvite_shader::emit::LOOP_REPORT_ENTRIES as usize * 16],
        ];
        let mut ptrs = Vec::new();
        for (at, target) in [3, 4, ZERO, 5, ZERO, ZERO, ZERO, ZERO, SINK]
            .into_iter()
            .enumerate()
        {
            let offset = if at == 8 { 120 } else { at * 16 };
            ptrs.push(JobPtr {
                buf: 0,
                at: offset,
                target,
                offset: 0,
                size: (at < 7).then_some(buffers[target].len() as u32),
            });
        }
        ptrs.push(JobPtr {
            buf: 1,
            at: 80,
            target: USER,
            offset: 0,
            size: Some(buffers[USER].len() as u32),
        });
        for (i, binding) in shader.root_bindings.iter().enumerate() {
            ptrs.push(JobPtr {
                buf: 1,
                at: 96 + 16 * i,
                target: ARENA,
                offset: self.root(binding.slot).offset as u64,
                size: Some(REGION as u32),
            });
        }
        Ok(BaseParts { buffers, push, ptrs })
    }
}

pub fn texel_format(t: ImageTy) -> vk::Format {
    match (t.format, t.numeric) {
        (0, Numeric::Uint) => vk::Format::R32_UINT,
        (0, Numeric::Sint) => vk::Format::R32_SINT,
        (0, Numeric::Float) => vk::Format::R32_SFLOAT,
        _ => format(t),
    }
}

fn format(t: ImageTy) -> vk::Format {
    match (t.format, t.numeric) {
        (3, _) => vk::Format::R32_SFLOAT,
        (24, _) => vk::Format::R32_SINT,
        (33, _) => vk::Format::R32_UINT,
        (_, Numeric::Float) if t.depth == 1 => vk::Format::D32_SFLOAT,
        (_, Numeric::Float) => vk::Format::R32G32B32A32_SFLOAT,
        (_, Numeric::Uint) => vk::Format::R32G32B32A32_UINT,
        (_, Numeric::Sint) => vk::Format::R32G32B32A32_SINT,
    }
}

fn image(t: ImageTy, storage: bool, slot: usize) -> JobImage {
    use vk::ImageViewType as V;
    assert!(!t.ms);
    let (view_type, extent, layers) = match (t.dim, t.arrayed) {
        (0, false) => (V::TYPE_1D, [16, 1, 1], 1),
        (0, true) => (V::TYPE_1D_ARRAY, [16, 1, 1], 2),
        (1, false) => (V::TYPE_2D, [16, 16, 1], 1),
        (1, true) => (V::TYPE_2D_ARRAY, [16, 16, 1], 2),
        (2, false) => (V::TYPE_3D, [8, 8, 8], 1),
        (3, false) => (V::CUBE, [8, 8, 1], 6),
        (3, true) => (V::CUBE_ARRAY, [8, 8, 1], 12),
        _ => panic!("unsupported image {t:?}"),
    };
    let mut im = JobImage {
        view_type,
        format: format(t),
        extent,
        layers,
        mips: 1,
        storage,
        texels: vec![],
    };
    im.texels = (0..im.byte_len() as usize / 4)
        .flat_map(|i| {
            let n = ((slot + i) % 17) as u32;
            if t.numeric == Numeric::Float {
                (n as f32 / 16.).to_le_bytes()
            } else {
                n.to_le_bytes()
            }
        })
        .collect();
    im
}

pub fn execute(gpu: &mut Gpu, job: &CorpusJob<'_>, label: &str) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut rb = gpu
        .run_corpus(job)
        .unwrap_or_else(|e| panic!("{label}: {e}"));
    assert!(
        rb.buffers[REPORT].iter().all(|&b| b == 0),
        "{label}: loop cap hit"
    );
    assert_eq!(rb.buffers[ARENA].len(), job.buffers[ARENA].len());
    assert_eq!(rb.images.len(), job.images.len());
    let images = rb
        .images
        .into_iter()
        .zip(&job.images)
        .filter(|(_, im)| im.storage)
        .map(|(r, im)| {
            let bytes = r.expect("missing storage image readback");
            assert_eq!(bytes.len(), im.texels.len());
            bytes
        })
        .collect();
    (std::mem::take(&mut rb.buffers[ARENA]), images)
}

pub fn exact(label: &str, expected: &[u8], actual: &[u8]) {
    assert_eq!(expected.len(), actual.len(), "{label}");
    if let Some(i) = expected.iter().zip(actual).position(|(a, b)| a != b) {
        let at = i & !3;
        panic!(
            "{label} at byte {i:#x}: expected {:02x?}, got {:02x?}",
            &expected[at..at + 4],
            &actual[at..at + 4]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{asm, container::container, gpu, translate_with_provenance};

    #[test]
    fn job_heap_carries_the_f264_table_headers() {
        let cs = vesuvite_shader::emit_spirv::SubgroupPinStages::CS;
        let caps = gpu::SpirvExtCaps { maximal_reconvergence: true, pin32_stages: cs, pin64_stages: cs, ..Default::default() };
        let (shader, prov) = translate_with_provenance(&container(&[asm::sopp(asm::op::S_ENDPGM, 0)], 64, 0), 64, false, caps);
        let fixture = Fixture { tables: vec![0, 1, 2], views: Vec::new(), arena: vec![0; REGION], hash: 0 };
        let (job, _) = fixture.job_with_provenance(&shader, &shader, Some(&prov), caps.k_high);
        let heap: Vec<u32> = job.buffers[3].chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        assert_eq!(heap.len(), base(fixture.tables.len()) + TABLE);
        assert_eq!(heap[0], TABLE_HEADER_TAG, "word 0 is the reserved empty table");
        for k in 0..fixture.tables.len() {
            assert_eq!(heap[base(k) - 1], TABLE_HEADER_TAG | TABLE as u32, "table {k} header");
        }
        let tagged = heap.iter().filter(|&&w| w & vesuvite_shader::TABLE_HEADER_TAG_MASK == TABLE_HEADER_TAG).count();
        assert_eq!(tagged, 1 + fixture.tables.len(), "no other word carries the tag");
    }
}
