use super::*;

use vesuvite_gpu_abi::push_plan::Kind;
use vesuvite_gpu_abi::view_record::start_in_descriptor;
use vesuvite_gpu_abi::{BufferId, ImageId, PipelineId};
use vesuvite_shader::emit_spirv::types::op;
use vesuvite_shader::emit_spirv::{SpirvOptions, SpirvShader, validate_spirv};
use vesuvite_shader::native::{ComputeIo, StageIo};
use vesuvite_shader::{CompilerProvenance, Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};

use super::child::{ChildOutcome, run_set0_child, set0_child_active, set0_child_done};

mod program;
pub(super) use program::Program;

const CHILD: &str = "robust_ssbo_oob::v2_robust_ssbo_oob_child";

const OUT_SLOT: u32 = 16;
const SRV_MAIN_SLOT: u32 = 17;
const SRV_W5_SLOT: u32 = 18;
const SRV_W6_SLOT: u32 = 19;
const SRV_W7_SLOT: u32 = 20;
const SRV_W0_SLOT: u32 = 21;
const SRV_W1_SLOT: u32 = 22;
const SRV_W2_SLOT: u32 = 23;
const SRV_W3_SLOT: u32 = 24;
const UAV_MAIN_SLOT: u32 = 25;
const UAV_W6_SLOT: u32 = 26;
/// The table entries of each program, by index.
const SRV_SLOTS: [u32; 8] =
    [SRV_MAIN_SLOT, SRV_W5_SLOT, SRV_W6_SLOT, SRV_W7_SLOT, SRV_W0_SLOT, SRV_W1_SLOT, SRV_W2_SLOT, SRV_W3_SLOT];
const UAV_SLOTS: [u32; 2] = [UAV_MAIN_SLOT, UAV_W6_SLOT];

const IDX_SRV_MAIN: u32 = 0;
const IDX_SRV_W5: u32 = 1;
const IDX_SRV_W6: u32 = 2;
const IDX_SRV_W7: u32 = 3;
const IDX_SRV_W0: u32 = 4;
const IDX_SRV_W1: u32 = 5;
const IDX_SRV_W2: u32 = 6;
const IDX_SRV_W3: u32 = 7;

const IDX_UAV_MAIN: u32 = 0;
const IDX_UAV_W6: u32 = 1;

const OUT_W: u32 = 128;
const OUT_H: u32 = LANES;
pub(super) const OUT_SENTINEL: u32 = 0xA5A5_5A5A;
const LOAD_SENTINEL: u32 = 0xF00D_CAFE;
const TAIL_POISON: u32 = 0xDEAD_BEEF;
const SUB_DWORD_POISON: u32 = 0xCAFE_BABE;
const OOB_STORE_VAL: u32 = 0xBAD0_BEEF;
const OOB_ATOMIC_ADD_VAL: u32 = 0x1234_5678;
const OOB_ATOMIC_SWAP_VAL: u32 = 0xBAD0_CAFE;
pub(super) const LANES: u32 = 32;

const MAIN_WORDS: [u32; 4] = [0x1122_3344, 0x2233_4455, 0x3344_5566, 0x4455_6677];
const W5_WORD0: u32 = 0x5151_0005;
const W6_WORD0: u32 = 0x6161_0006;
const W7_WORD0: u32 = 0x7171_0007;
const UAV_MAIN_WORDS: [u32; 4] = [0xA000_0001, 0xA000_0002, 0xA000_0003, 0xA000_0004];
const UAV_W6_WORD0: u32 = 0xB000_0006;

const OUT_USER_DATA: u8 = 0;
const BUF_USER_DATA: u8 = 2;
/// Root slots of the two tables. Not 0 and 1: a table 0 beside a table 1 is taken for the title's persistent one, which is read in memory.
const OUT_TABLE: u8 = 1;
const BUF_TABLE: u8 = 2;
const SAVE_EXEC_SGPR: u8 = 6;
const SOFF_SGPR: u8 = 10;
const BUF_SGPR: u8 = 12;
const BUF2_SGPR: u8 = 16;
const OUT_SGPR: u8 = 28;
const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;
const VGPR_BASE: u32 = 256;

const OP_BUFFER_LOAD_DWORD: u32 = 0x0c;
const OP_BUFFER_LOAD_DWORDX2: u32 = 0x0d;
const OP_BUFFER_LOAD_DWORDX4: u32 = 0x0e;
const OP_BUFFER_LOAD_DWORDX3: u32 = 0x0f;
const OP_BUFFER_STORE_DWORD: u32 = 0x1c;
const OP_BUFFER_ATOMIC_SWAP: u32 = 0x30;
const OP_BUFFER_ATOMIC_ADD: u32 = 0x32;
const OP_IMAGE_STORE: u32 = 0x08;
const S_WAITCNT_ZERO: u32 = 0xBF8C_0000;
const S_ENDPGM: u32 = 0xBF81_0000;
const INLINE_ZERO: u32 = 128;

fn build_load_only_program() -> Program {
    let mut p = Program::new();

    // Case 1: in-bounds, pure OOB x1..x4, and partial-OOB vec2/vec3/vec4 on 4-dword SRV_MAIN.
    p.bind_buf(IDX_SRV_MAIN);
    p.load_buf("c1.inbounds.x4", 4, 0, 0, None);
    p.load_buf("c1.oob.x1", 1, 16, 0, None);
    p.load_buf("c1.oob.x2", 2, 16, 0, None);
    p.load_buf("c1.oob.x3", 3, 16, 0, None);
    p.load_buf("c1.oob.x4", 4, 16, 0, None);
    p.load_buf("c1.partial.m1.x4", 4, 12, 0, None);
    p.load_buf("c1.partial.m2.x4", 4, 8, 0, None);
    p.load_buf("c1.partial.m1.x3", 3, 12, 0, None);
    p.load_buf("c1.partial.m1.x2", 2, 12, 0, None);

    // Case 2: 1/2/3-byte partial tail (widths 5, 6, 7 backed by 8B with 0xDEADBEEF in bytes 4..8).
    for (tag, idx) in [("w5", IDX_SRV_W5), ("w6", IDX_SRV_W6), ("w7", IDX_SRV_W7)] {
        p.bind_buf(idx);
        p.load_buf(&format!("c2.{tag}.d0"), 1, 0, 0, None);
        p.load_buf(&format!("c2.{tag}.tail"), 1, 4, 0, None);
        p.load_buf(&format!("c2.{tag}.pair"), 2, 0, 0, None);
    }

    // Case 3: <4B (1B, 2B, 3B) and 0B views pre-filled with 0xCAFEBABE.
    for (tag, idx) in [("w0", IDX_SRV_W0), ("w1", IDX_SRV_W1), ("w2", IDX_SRV_W2), ("w3", IDX_SRV_W3)] {
        p.bind_buf(idx);
        p.load_buf(&format!("c3.{tag}.x1"), 1, 0, 0, None);
        p.load_buf(&format!("c3.{tag}.x4"), 4, 0, 0, None);
    }

    // Case 4: 32-bit address wrap and multiword base+k overflow on non-zero SRV_MAIN.
    p.bind_buf(IDX_SRV_MAIN);
    p.load_buf("c4.fffffff0.x4", 4, 0xFFFF_FFF0, 0, None);
    p.load_buf("c4.fffffff4.x4", 4, 0xFFFF_FFF4, 0, None);
    p.load_buf("c4.fffffffc.x4", 4, 0xFFFF_FFFC, 0, None);
    p.load_buf("c4.ffffffe0.x4", 4, 0xFFFF_FFE0, 0, None);
    p.load_buf("c4.ffffffdc.x4", 4, 0xFFFF_FFDC, 0, None);
    p.load_buf("c4.inst_carry.x4", 4, 0xFFFF_FFF8, 16, None);
    p.load_buf("c4.soff_carry.x4", 4, 0x0000_0010, 0, Some(0xFFFF_FFF0));

    p.finish()
}

fn build_uav_store_atomic_program() -> Program {
    let mut p = Program::new();
    // Load both UAV descriptors in uniform control flow before restricting execution to lane 0.
    p.bind_buf_reg(BUF_SGPR, IDX_UAV_MAIN);
    p.bind_buf_reg(BUF2_SGPR, IDX_UAV_W6);
    let lane0_skip = p.begin_lane0_only();

    // Case 5: OOB store then OOB load in the same invocation on UAV_MAIN and partial-tail UAV_W6.
    p.store_u32_reg(BUF_SGPR, OOB_STORE_VAL, 16, 0);
    p.load_buf_reg(BUF_SGPR, "c5.oob16", 1, 16, 0, None);
    p.store_u32_reg(BUF_SGPR, OOB_STORE_VAL, 0xFFFF_FFF0, 0);
    p.load_buf_reg(BUF_SGPR, "c5.oob_wrap", 1, 0xFFFF_FFF0, 0, None);
    p.store_u32_reg(BUF_SGPR, OOB_STORE_VAL, 0xFFFF_FFF8, 8);
    p.load_buf_reg(BUF_SGPR, "c5.carry_d0", 1, 0, 0, None);

    p.store_u32_reg(BUF2_SGPR, OOB_STORE_VAL, 4, 0);
    p.load_buf_reg(BUF2_SGPR, "c5.w6_tail", 1, 4, 0, None);
    p.load_buf_reg(BUF2_SGPR, "c5.w6_d0", 1, 0, 0, None);

    // Case 6: OOB atomics returning old value must return 0 and leave in-bounds dwords untouched.
    p.atomic_u32_reg(BUF_SGPR, "c6.add_oob", OP_BUFFER_ATOMIC_ADD, OOB_ATOMIC_ADD_VAL, 16, 0);
    p.atomic_u32_reg(BUF_SGPR, "c6.swap_oob", OP_BUFFER_ATOMIC_SWAP, OOB_ATOMIC_SWAP_VAL, 20, 0);
    p.atomic_u32_reg(BUF_SGPR, "c6.swap_carry", OP_BUFFER_ATOMIC_SWAP, OOB_ATOMIC_SWAP_VAL, 0xFFFF_FFF8, 8);
    p.load_buf_reg(BUF_SGPR, "c6.main_after", 4, 0, 0, None);

    p.atomic_u32_reg(BUF2_SGPR, "c6.w6_add_tail", OP_BUFFER_ATOMIC_ADD, 1, 4, 0);

    p.end_lane0_only(lane0_skip);
    p.finish()
}

fn words_to_bytes_le(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn osg1_dxbc() -> Vec<u8> {
    let mut osg1 = Vec::new();
    let names_off = 8u32 + 32;
    osg1.extend_from_slice(&1u32.to_le_bytes());
    osg1.extend_from_slice(&8u32.to_le_bytes());
    osg1.extend_from_slice(&0u32.to_le_bytes());
    osg1.extend_from_slice(&names_off.to_le_bytes());
    osg1.extend_from_slice(&0u32.to_le_bytes());
    osg1.extend_from_slice(&64u32.to_le_bytes());
    osg1.extend_from_slice(&3u32.to_le_bytes());
    osg1.extend_from_slice(&0u32.to_le_bytes());
    osg1.extend_from_slice(&[0x0Fu8, 0x0Fu8, 0, 0]);
    osg1.extend_from_slice(&0u32.to_le_bytes());
    osg1.extend_from_slice(b"SV_Target\0");

    let mut dxbc = Vec::new();
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]);
    dxbc.extend_from_slice(&1u32.to_le_bytes());
    let part_off = 36u32;
    let total = part_off + 8 + osg1.len() as u32;
    dxbc.extend_from_slice(&total.to_le_bytes());
    dxbc.extend_from_slice(&1u32.to_le_bytes());
    dxbc.extend_from_slice(&part_off.to_le_bytes());
    dxbc.extend_from_slice(b"OSG1");
    dxbc.extend_from_slice(&(osg1.len() as u32).to_le_bytes());
    dxbc.extend_from_slice(&osg1);
    dxbc
}

fn table_param(user_data: u8, slot: u8) -> RootParam {
    RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data, slot }
}

fn used_entry(kind: ResourceType, idx: u32, dwords: u8, user_data: u8, slot: u8) -> UsedResource {
    UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: idx * 8,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data,
        slot,
    }
}

fn native_program(prog: &Program, buf_kind: ResourceType, buf_count: u32) -> NativeProgram {
    let mut used = vec![used_entry(ResourceType::Uav, 0, 8, OUT_USER_DATA, OUT_TABLE)];
    for idx in 0..buf_count {
        used.push(used_entry(buf_kind, idx, 4, BUF_USER_DATA, BUF_TABLE));
    }
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![table_param(OUT_USER_DATA, OUT_TABLE), table_param(BUF_USER_DATA, BUF_TABLE)],
        used,
        io: StageIo::Cs(ComputeIo { threads: [LANES, 1, 1], rsrc2: 6 << 1 }),
        code: words_to_bytes_le(&prog.words),
    }
}

fn count_spirv_op(words: &[u32], opcode: u16) -> usize {
    let mut count = 0;
    let mut i = 5;
    while i < words.len() {
        let w = words[i];
        let len = (w >> 16) as usize;
        assert!(len >= 1 && i + len <= words.len(), "malformed SPIR-V word stream at {i}");
        if (w as u16) == opcode {
            count += 1;
        }
        i += len;
    }
    count
}

pub(super) fn translate_v2_d3(
    prog: &Program,
    buf_kind: ResourceType,
    buf_count: u32,
    host_wave: u32,
    base_opts: SpirvOptions,
    label: &str,
) -> SpirvShader {
    let native = native_program(prog, buf_kind, buf_count);
    let dxbc = osg1_dxbc();
    Container::parse(&dxbc).expect("parse osg1 container");
    let opts = SpirvOptions {
        compiler: CompilerProvenance::V2,
        host_wave: Some(crate::selector::host_width(host_wave)),
        robust_ssbo_loads: true,
        ..records::options(base_opts)
    };
    let selected = vesuvite_shader::translate_raw_selected_with(&dxbc, &native, &opts, vesuvite_shader::Validation::Required)
        .unwrap_or_else(|e| panic!("v2 refused {label}: {e}"));
    crate::selector::check_provenance(&selected, CompilerProvenance::V2).expect("v2 provenance");
    let identity = selected.translation_identity.as_ref().expect("v2 must emit translation identity");
    assert!(identity.options.robust_ssbo_loads, "{label}: translation identity must attest robust_ssbo_loads=true");
    let shader = selected.translated.shader;
    validate_spirv(&shader.spirv).unwrap_or_else(|e| panic!("validate_spirv rejected {label}: {e}"));
    validate_spirv_bytes(shader.spirv_bytes(), label);
    shader
}

/// Push data of a program: the image it writes to, then what its own table gives, each by entry and kind.
pub(super) fn table_words(shader: &SpirvShader, host_block: u64, buffers: &[(u16, Kind, u64)]) -> records::Push {
    let own = buffers.iter().map(|&(entry, kind, value)| (BUF_TABLE, entry, kind, value));
    let entries: Vec<_> = std::iter::once((OUT_TABLE, 0, Kind::Slot, u64::from(OUT_SLOT))).chain(own).collect();
    records::plan_words(&[shader], host_block, &[], &entries)
}

fn slot_words(slots: &[u32]) -> Vec<(u16, Kind, u64)> {
    slots.iter().zip(0..).map(|(&slot, entry)| (entry, Kind::Slot, u64::from(slot))).collect()
}

pub(super) fn mapped(backend: &VulkanBackend, b: BufferId) -> *mut u8 {
    backend.buffer_mapped_ptr(b).expect("buffer must be host-mapped")
}

pub(super) fn upload_buffer(backend: &VulkanBackend, bytes: u64) -> BufferId {
    backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, bytes, false, false)
        .expect("create upload buffer failed")
}

pub(super) fn create_card_buffer_with_words(backend: &VulkanBackend, logical_width: u64, words: &[u32], uav: bool) -> BufferId {
    let vk_size = (words.len() * 4) as u64;
    assert_eq!(vk_size, logical_width.max(1).next_multiple_of(4), "words must match Card vk_size");
    let dst = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Bind, logical_width, uav, false)
        .expect("create card buffer failed");
    let up = upload_buffer(backend, vk_size);
    unsafe {
        std::ptr::copy_nonoverlapping(words_to_bytes_le(words).as_ptr(), mapped(backend, up), vk_size as usize);
    }
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create upload cmd list failed");
    backend.cmd_copy_buffer_region(cmd, dst, 0, up, 0, vk_size);
    let access = if uav { BarrierAccess::UNORDERED_ACCESS.0 } else { BarrierAccess::SHADER_RESOURCE.0 };
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COMPUTE_SHADING.0],
            access: [BarrierAccess::COPY_DEST.0, access],
            buffer: dst,
            offset: 0,
            size: vk_size,
        }],
    );
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(up);
    dst
}

pub(super) struct OutTex {
    pub(super) id: ImageId,
    pub(super) fp: PlacedSubresourceFootprint,
    pub(super) bytes: u64,
}

fn create_out_tex(backend: &VulkanBackend) -> OutTex {
    let desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: u64::from(OUT_W),
        height: OUT_H,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R32_UINT,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let id = backend
        .create_image(MemoryPool::Textures, &desc, BarrierLayout::COMMON.0, &[], None)
        .expect("create_image failed");
    let mut fps = [PlacedSubresourceFootprint::default()];
    let bytes = backend.copyable_footprints(&desc, 0, 1, 0, &mut fps);
    OutTex { id, fp: fps[0], bytes }
}

fn texel_offset(tex: &OutTex, x: u32, y: u32) -> usize {
    tex.fp.offset as usize + y as usize * tex.fp.footprint.row_pitch as usize + x as usize * 4
}

pub(super) fn reset_out_tex(backend: &VulkanBackend, tex: &OutTex) {
    let up = upload_buffer(backend, tex.bytes);
    unsafe {
        std::ptr::write_bytes(mapped(backend, up), 0, tex.bytes as usize);
        for y in 0..OUT_H {
            for x in 0..OUT_W {
                mapped(backend, up).add(texel_offset(tex, x, y)).cast::<u32>().write_unaligned(OUT_SENTINEL);
            }
        }
    }
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create reset cmd list failed");
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::SubresourceIndex { image: tex.id, subresource: 0 },
        [0, 0, 0],
        &TextureCopyLocation::PlacedFootprint { buffer: up, footprint: tex.fp },
        None,
    );
    backend.cmd_barrier(
        cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COMPUTE_SHADING.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::UNORDERED_ACCESS.0],
            layout: [BarrierLayout::COPY_DEST.0, BarrierLayout::UNORDERED_ACCESS.0],
            image: tex.id,
            sub: [0, 1, 0, 1, 0, 1],
            discard: false,
        }],
        &[],
    );
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(up);
}

fn raw_srv_desc(byte_offset: u64) -> BufferSrvDesc {
    BufferSrvDesc {
        format: DxgiFormat::R32_TYPELESS,
        first_element: 0,
        num_elements: 0,
        structure_byte_stride: 0,
        flags: 1,
        byte_offset,
    }
}

fn raw_uav_desc() -> BufferUavDesc {
    BufferUavDesc {
        format: DxgiFormat::R32_TYPELESS,
        first_element: 0,
        num_elements: 0,
        structure_byte_stride: 0,
        counter_offset_in_bytes: 0,
        flags: 1,
        counter_buffer: None,
    }
}

pub(super) struct Fixture {
    pub(super) out: OutTex,
    buffers: Vec<BufferId>,
    uav_main: BufferId,
    uav_w6: BufferId,
}

impl Fixture {
    pub(super) fn destroy(self, backend: &VulkanBackend) {
        for b in self.buffers {
            backend.destroy_buffer(b);
        }
        backend.destroy_image(self.out.id);
    }
}

pub(super) fn setup(backend: &records::Records) -> Fixture {
    let out = create_out_tex(backend);
    reset_out_tex(backend, &out);

    let srv_main = create_card_buffer_with_words(backend, 16, &MAIN_WORDS, false);
    let srv_w5 = create_card_buffer_with_words(backend, 5, &[W5_WORD0, TAIL_POISON], false);
    let srv_w6 = create_card_buffer_with_words(backend, 6, &[W6_WORD0, TAIL_POISON], false);
    let srv_w7 = create_card_buffer_with_words(backend, 7, &[W7_WORD0, TAIL_POISON], false);
    let srv_w0 = create_card_buffer_with_words(backend, 16, &[SUB_DWORD_POISON; 4], false);
    let srv_w1 = create_card_buffer_with_words(backend, 1, &[SUB_DWORD_POISON], false);
    let srv_w2 = create_card_buffer_with_words(backend, 2, &[SUB_DWORD_POISON], false);
    let srv_w3 = create_card_buffer_with_words(backend, 3, &[SUB_DWORD_POISON], false);
    let uav_main = create_card_buffer_with_words(backend, 16, &UAV_MAIN_WORDS, true);
    let uav_w6 = create_card_buffer_with_words(backend, 6, &[UAV_W6_WORD0, TAIL_POISON], true);

    let buffers = vec![srv_main, srv_w5, srv_w6, srv_w7, srv_w0, srv_w1, srv_w2, srv_w3, uav_main, uav_w6];
    // A record's slot word is the bare slot only where the view starts on the descriptors' grid.
    assert!(buffers.iter().all(|&id| start_in_descriptor(backend.buffer_gpu_address(id)) == 0));
    backend.write_uav_image(
        backend.set(),
        OUT_SLOT,
        out.id,
        &ImageUavDesc {
            format: DxgiFormat::R32_UINT,
            dimension: 4,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            plane_slice: 0,
        },
    );
    backend.write_srv_buffer(backend.set(), SRV_MAIN_SLOT, srv_main, &raw_srv_desc(0));
    backend.write_srv_buffer(backend.set(), SRV_W5_SLOT, srv_w5, &raw_srv_desc(0));
    backend.write_srv_buffer(backend.set(), SRV_W6_SLOT, srv_w6, &raw_srv_desc(0));
    backend.write_srv_buffer(backend.set(), SRV_W7_SLOT, srv_w7, &raw_srv_desc(0));
    backend.write_srv_buffer(backend.set(), SRV_W0_SLOT, srv_w0, &raw_srv_desc(16));
    backend.write_srv_buffer(backend.set(), SRV_W1_SLOT, srv_w1, &raw_srv_desc(0));
    backend.write_srv_buffer(backend.set(), SRV_W2_SLOT, srv_w2, &raw_srv_desc(0));
    backend.write_srv_buffer(backend.set(), SRV_W3_SLOT, srv_w3, &raw_srv_desc(0));
    backend.write_uav_buffer(backend.set(), UAV_MAIN_SLOT, uav_main, &raw_uav_desc());
    backend.write_uav_buffer(backend.set(), UAV_W6_SLOT, uav_w6, &raw_uav_desc());

    Fixture { out, buffers, uav_main, uav_w6 }
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

pub(super) fn create_pso(backend: &VulkanBackend, shader: &SpirvShader, salt: u64) -> PipelineId {
    let hash = fnv(shader.spirv_bytes()) ^ salt;
    backend
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: ShaderBytecode::new(
                ShaderTarget::Spirv,
                ShaderStage::Compute,
                Arc::from(shader.spirv_bytes()),
                hash,
                shader.required_subgroup_size,
            ),
            schema: records::schema(),
            cache_key: hash,
        })
        .expect("create_compute_pipeline failed")
}

pub(super) fn dispatch_and_read(
    backend: &VulkanBackend,
    fx: &Fixture,
    pso: PipelineId,
    push: &records::Push,
    read_uavs: bool,
) -> (Vec<u8>, Vec<u32>, Vec<u32>) {
    let rb_out = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, fx.out.bytes, false, false)
        .expect("create out readback");
    let rb_uav_main = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, 16, false, false)
        .expect("create uav_main readback");
    let rb_uav_w6 = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, 8, false, false)
        .expect("create uav_w6 readback");
    unsafe {
        std::ptr::write_bytes(mapped(backend, rb_out), 0xAA, fx.out.bytes as usize);
        std::ptr::write_bytes(mapped(backend, rb_uav_main), 0xAA, 16);
        std::ptr::write_bytes(mapped(backend, rb_uav_w6), 0xAA, 8);
    }

    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create_cmd_list");
    records::bind_compute(backend, cmd, pso, push);
    backend.cmd_dispatch(cmd, 1, 1, 1);

    let buf_barriers = if read_uavs {
        vec![
            BufferBarrier {
                sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::COPY.0],
                access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::COPY_SOURCE.0],
                buffer: fx.uav_main,
                offset: 0,
                size: 16,
            },
            BufferBarrier {
                sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::COPY.0],
                access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::COPY_SOURCE.0],
                buffer: fx.uav_w6,
                offset: 0,
                size: 8,
            },
        ]
    } else {
        Vec::new()
    };
    backend.cmd_barrier(
        cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::COPY.0],
            access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::COPY_SOURCE.0],
            layout: [BarrierLayout::UNORDERED_ACCESS.0, BarrierLayout::COPY_SOURCE.0],
            image: fx.out.id,
            sub: [0, 1, 0, 1, 0, 1],
            discard: false,
        }],
        &buf_barriers,
    );
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::PlacedFootprint { buffer: rb_out, footprint: fx.out.fp },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex { image: fx.out.id, subresource: 0 },
        None,
    );
    if read_uavs {
        backend.cmd_copy_buffer_region(cmd, rb_uav_main, 0, fx.uav_main, 0, 16);
        backend.cmd_copy_buffer_region(cmd, rb_uav_w6, 0, fx.uav_w6, 0, 8);
    }
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    backend.destroy_cmd_list(cmd);

    let out_bytes = unsafe { std::slice::from_raw_parts(mapped(backend, rb_out), fx.out.bytes as usize).to_vec() };
    let read_words = |rb: BufferId, count: usize| unsafe {
        std::slice::from_raw_parts(mapped(backend, rb), count * 4)
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    let uav_main_words = read_words(rb_uav_main, 4);
    let uav_w6_words = read_words(rb_uav_w6, 2);
    for rb in [rb_out, rb_uav_main, rb_uav_w6] {
        backend.destroy_buffer(rb);
    }
    (out_bytes, uav_main_words, uav_w6_words)
}

pub(super) fn read_out_word(bytes: &[u8], tex: &OutTex, prog: &Program, label: &str, lane: u32) -> u32 {
    let col = prog.word(label) as u32;
    let off = texel_offset(tex, col, lane);
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn assert_vec_all_lanes(bytes: &[u8], tex: &OutTex, prog: &Program, mode: &str, prefix: &str, want: &[u32]) {
    for lane in 0..LANES {
        let got: Vec<u32> = (0..want.len())
            .map(|k| read_out_word(bytes, tex, prog, &format!("{prefix}.{k}"), lane))
            .collect();
        assert_eq!(got, want, "{mode}: {prefix} lane {lane} mismatch");
    }
}

fn assert_vec_lane0(bytes: &[u8], tex: &OutTex, prog: &Program, mode: &str, prefix: &str, want: &[u32]) {
    let got: Vec<u32> = (0..want.len())
        .map(|k| read_out_word(bytes, tex, prog, &format!("{prefix}.{k}"), 0))
        .collect();
    assert_eq!(got, want, "{mode}: {prefix} lane 0 mismatch");
}

pub(super) fn v2_device_spirv_options(backend: &VulkanBackend, wave: u32) -> SpirvOptions {
    use vesuvite_shader::emit_spirv::SubgroupPinStages;
    let caps = backend.capabilities();
    let vendor = if caps.is_amd {
        SubgroupPinStages::RADV_DEFAULT.0
    } else if caps.is_nvidia {
        SubgroupPinStages::ALL.0
    } else {
        0
    };
    let (pin32, pin64) = (vendor & caps.pin32_stages, vendor & caps.pin64_stages);
    let maximal = caps.shader_maximal_reconvergence;
    SpirvOptions {
        compiler: CompilerProvenance::V2,
        host_wave: Some(crate::selector::host_width(wave)),
        maximal_reconvergence: maximal,
        heap_image_dims: backend.keeps_heap_tables(),
        quad_control: maximal && caps.shader_quad_control,
        pinnable_subgroup_stages: Some(SubgroupPinStages(if wave == 32 { pin32 } else { pin64 })),
        pin32_stages: Some(SubgroupPinStages(pin32)),
        pin64_stages: Some(SubgroupPinStages(pin64)),
        subgroup_uniform_cf: caps.subgroup_uniform_cf,
        compute_derivative_group_quads: caps.compute_derivative_group_quads,
        compute_derivative_group_linear: caps.compute_derivative_group_linear,
        robust_ssbo_loads: caps.pipeline_robustness_ssbo2,
        compute: vesuvite_shader::ComputeLimits::device(caps.compute_full_subgroups, caps.max_compute_shared_memory_size),
        ..SpirvOptions::default()
    }
}

fn run_fixture(backend: &records::Records, mode: &str) {
    let host_wave = backend.capabilities().max_wave_size.max(32);
    let load_prog = build_load_only_program();
    let uav_prog = build_uav_store_atomic_program();
    let base_opts = v2_device_spirv_options(backend, host_wave);
    assert!(base_opts.robust_ssbo_loads, "{mode}: v2 options must enable robust_ssbo_loads");

    let load_shader =
        translate_v2_d3(&load_prog, ResourceType::Srv, SRV_SLOTS.len() as u32, host_wave, base_opts.clone(), "robust_ssbo_load_only");
    let uav_shader =
        translate_v2_d3(&uav_prog, ResourceType::Uav, UAV_SLOTS.len() as u32, host_wave, base_opts, "robust_ssbo_uav");
    assert_eq!(
        count_spirv_op(&load_shader.spirv, op::ARRAY_LENGTH),
        0,
        "{mode}: load-only D3 shader must emit zero OpArrayLength instructions"
    );
    assert!(load_shader.root_bindings.is_empty());
    assert!(uav_shader.root_bindings.is_empty());

    let fx = setup(backend);
    let load_pso = create_pso(backend, &load_shader, 0xD301);
    let uav_pso = create_pso(backend, &uav_shader, 0xD302);

    let push = table_words(&load_shader, backend.host_block(), &slot_words(&SRV_SLOTS));
    let (load_rb, _, _) = dispatch_and_read(backend, &fx, load_pso, &push, false);
    for lane in 0..LANES {
        for l in &load_prog.labels {
            assert_ne!(
                read_out_word(&load_rb, &fx.out, &load_prog, l, lane),
                OUT_SENTINEL,
                "{mode}: load word {l} lane {lane} unwritten"
            );
        }
    }

    assert_vec_all_lanes(&load_rb, &fx.out, &load_prog, mode, "c1.inbounds.x4", &MAIN_WORDS);
    assert_vec_all_lanes(&load_rb, &fx.out, &load_prog, mode, "c1.oob.x1", &[0]);
    assert_vec_all_lanes(&load_rb, &fx.out, &load_prog, mode, "c1.oob.x2", &[0, 0]);
    assert_vec_all_lanes(&load_rb, &fx.out, &load_prog, mode, "c1.oob.x3", &[0, 0, 0]);
    assert_vec_all_lanes(&load_rb, &fx.out, &load_prog, mode, "c1.oob.x4", &[0, 0, 0, 0]);
    assert_vec_all_lanes(&load_rb, &fx.out, &load_prog, mode, "c1.partial.m1.x4", &[MAIN_WORDS[3], 0, 0, 0]);
    assert_vec_all_lanes(&load_rb, &fx.out, &load_prog, mode, "c1.partial.m2.x4", &[MAIN_WORDS[2], MAIN_WORDS[3], 0, 0]);
    assert_vec_all_lanes(&load_rb, &fx.out, &load_prog, mode, "c1.partial.m1.x3", &[MAIN_WORDS[3], 0, 0]);
    assert_vec_all_lanes(&load_rb, &fx.out, &load_prog, mode, "c1.partial.m1.x2", &[MAIN_WORDS[3], 0]);

    for (tag, word0) in [("w5", W5_WORD0), ("w6", W6_WORD0), ("w7", W7_WORD0)] {
        assert_vec_all_lanes(&load_rb, &fx.out, &load_prog, mode, &format!("c2.{tag}.d0"), &[word0]);
        assert_vec_all_lanes(&load_rb, &fx.out, &load_prog, mode, &format!("c2.{tag}.tail"), &[0]);
        assert_vec_all_lanes(&load_rb, &fx.out, &load_prog, mode, &format!("c2.{tag}.pair"), &[word0, 0]);
    }

    for tag in ["w0", "w1", "w2", "w3"] {
        assert_vec_all_lanes(&load_rb, &fx.out, &load_prog, mode, &format!("c3.{tag}.x1"), &[0]);
        assert_vec_all_lanes(&load_rb, &fx.out, &load_prog, mode, &format!("c3.{tag}.x4"), &[0, 0, 0, 0]);
    }

    for tag in [
        "c4.fffffff0.x4",
        "c4.fffffff4.x4",
        "c4.fffffffc.x4",
        "c4.ffffffe0.x4",
        "c4.ffffffdc.x4",
        "c4.inst_carry.x4",
        "c4.soff_carry.x4",
    ] {
        assert_vec_all_lanes(&load_rb, &fx.out, &load_prog, mode, tag, &[0, 0, 0, 0]);
    }

    reset_out_tex(backend, &fx.out);
    let push = table_words(&uav_shader, backend.host_block(), &slot_words(&UAV_SLOTS));
    let (uav_rb, uav_main_words, uav_w6_words) = dispatch_and_read(backend, &fx, uav_pso, &push, true);
    for l in &uav_prog.labels {
        assert_ne!(read_out_word(&uav_rb, &fx.out, &uav_prog, l, 0), OUT_SENTINEL, "{mode}: uav word {l} lane 0 unwritten");
        for lane in 1..LANES {
            assert_eq!(
                read_out_word(&uav_rb, &fx.out, &uav_prog, l, lane),
                OUT_SENTINEL,
                "{mode}: inactive lane {lane} unexpectedly wrote uav word {l}"
            );
        }
    }

    assert_vec_lane0(&uav_rb, &fx.out, &uav_prog, mode, "c5.oob16", &[0]);
    assert_vec_lane0(&uav_rb, &fx.out, &uav_prog, mode, "c5.oob_wrap", &[0]);
    assert_vec_lane0(&uav_rb, &fx.out, &uav_prog, mode, "c5.carry_d0", &[UAV_MAIN_WORDS[0]]);
    assert_vec_lane0(&uav_rb, &fx.out, &uav_prog, mode, "c5.w6_tail", &[0]);
    assert_vec_lane0(&uav_rb, &fx.out, &uav_prog, mode, "c5.w6_d0", &[UAV_W6_WORD0]);

    assert_eq!(read_out_word(&uav_rb, &fx.out, &uav_prog, "c6.add_oob", 0), 0, "{mode}: OOB atomic_add must return 0");
    assert_eq!(read_out_word(&uav_rb, &fx.out, &uav_prog, "c6.swap_oob", 0), 0, "{mode}: OOB atomic_swap must return 0");
    assert_eq!(read_out_word(&uav_rb, &fx.out, &uav_prog, "c6.swap_carry", 0), 0, "{mode}: carry-wrap atomic_swap must return 0");
    assert_eq!(read_out_word(&uav_rb, &fx.out, &uav_prog, "c6.w6_add_tail", 0), 0, "{mode}: partial-tail atomic_add must return 0");
    assert_vec_lane0(&uav_rb, &fx.out, &uav_prog, mode, "c6.main_after", &UAV_MAIN_WORDS);

    assert_eq!(uav_main_words, UAV_MAIN_WORDS, "{mode}: UAV_MAIN corrupted by OOB store or atomic");
    assert_eq!(uav_w6_words, [UAV_W6_WORD0, TAIL_POISON], "{mode}: UAV_W6 or its backing tail was mutated by OOB store/atomic");

    backend.destroy_pipeline(load_pso);
    backend.destroy_pipeline(uav_pso);
    fx.destroy(backend);
}

#[test]
fn robust_ssbo_d3_shaders_translate_and_attest_op_array_length() {
    use vesuvite_shader::emit_spirv::SubgroupPinStages;
    let load_prog = build_load_only_program();
    let uav_prog = build_uav_store_atomic_program();
    for host_wave in [32, 64] {
        let pin = SubgroupPinStages::RADV_DEFAULT;
        let base_opts = SpirvOptions {
            maximal_reconvergence: true,
            pinnable_subgroup_stages: Some(pin),
            pin32_stages: Some(pin),
            pin64_stages: Some(if host_wave == 64 { pin } else { SubgroupPinStages::NONE }),
            ..SpirvOptions::default()
        };
        let load = translate_v2_d3(&load_prog, ResourceType::Srv, SRV_SLOTS.len() as u32, host_wave, base_opts.clone(), "load_only_unit");
        assert_eq!(load.workgroup_size, Some([LANES, 1, 1]), "wave{host_wave}: load workgroup size");
        assert!(
            matches!(load.required_subgroup_size, None | Some(32)),
            "wave{host_wave}: load shader subgroup size must be unpinned or 32, got {:?}",
            load.required_subgroup_size
        );
        assert_eq!(
            count_spirv_op(&load.spirv, op::ARRAY_LENGTH),
            0,
            "wave{host_wave}: load-only D3 shader must emit zero OpArrayLength instructions"
        );
        let uav = translate_v2_d3(&uav_prog, ResourceType::Uav, UAV_SLOTS.len() as u32, host_wave, base_opts, "uav_unit");
        assert_eq!(uav.workgroup_size, Some([LANES, 1, 1]), "wave{host_wave}: uav workgroup size");
        let want_uav_pin = if host_wave == 64 { Some(32) } else { None };
        assert_eq!(
            uav.required_subgroup_size, want_uav_pin,
            "wave{host_wave}: uav shader subgroup pin must match host width"
        );
        for (shader, slots) in [(&load, &SRV_SLOTS[..]), (&uav, &UAV_SLOTS[..])] {
            let plan = shader.push_plan.as_ref().expect("a plan under records");
            assert_eq!(plan.words.len(), 1 + slots.len(), "wave{host_wave}: every view is asked for its slot alone: {plan:?}");
            table_words(shader, 0x5_0000_0040, &slot_words(slots));
        }
    }
}

#[test]
fn v2_robust_ssbo_oob_classic_and_descbuf() {
    let classic = run_set0_child(
        CHILD,
        &[
            ("VSV_VK_DESC_BUFFER", "0"),
            ("VSV_VK_FINAL_SET", "plain"),
            ("VSV_VK_COMPUTE_OBJECTS", "0"),
            ("VSV_VK_ROBUST_ACCESS", "0"),
            ("VSV_VK_ROBUST_SSBO_LOADS", "1"),
        ],
        &[],
    );
    assert_eq!(classic, ChildOutcome::Ran, "classic D3 SSBO OOB child must run");
    let descbuf = run_set0_child(
        CHILD,
        &[
            ("VSV_VK_DESC_BUFFER", "1"),
            ("VSV_VK_FINAL_SET", "buffer"),
            ("VSV_VK_COMPUTE_OBJECTS", "0"),
            ("VSV_VK_ROBUST_ACCESS", "0"),
            ("VSV_VK_ROBUST_SSBO_LOADS", "1"),
        ],
        &[],
    );
    assert_eq!(descbuf, ChildOutcome::Ran, "descriptor-buffer D3 SSBO OOB child must run");
    println!("robust_ssbo_oob: classic={classic:?}, descbuf={descbuf:?}");
}

#[test]
#[ignore]
fn v2_robust_ssbo_oob_child() {
    if !set0_child_active(CHILD) {
        return;
    }
    let want_descbuf = std::env::var("VSV_VK_DESC_BUFFER").as_deref() == Ok("1");

    // Attest per-pipeline D3 SSBO RBA2 is active while device-wide robustBufferAccess/robustBufferAccess2 stay OFF.
    {
        let inst = VkInstance::new(&[]).expect("VkInstance::new failed");
        let dev = VkDevice::new(inst, &[]).expect("VkDevice::new failed");
        assert!(dev.caps.pipeline_robustness_ssbo2, "device must admit per-pipeline D3 SSBO RBA2");
        // A shader object has its robustness from the device alone, so the device must have both features exactly then.
        let objects = dev.makes_compute_objects();
        assert_eq!(objects, std::env::var("VSV_VK_COMPUTE_OBJECTS").as_deref() == Ok("1"), "the form of compute programs");
        assert_eq!(dev.has_robust_buffer_access, objects, "device-wide robustBufferAccess for D3 attestation");
        assert_eq!(dev.has_robust_buffer_access2, objects, "device-wide robustBufferAccess2 for D3 attestation");
    }

    let Some(backend) = records::own() else { return set0_child_done(ChildOutcome::Skipped("no final set 0".into())) };
    let caps = backend.capabilities();
    assert!(caps.pipeline_robustness_ssbo2, "backend must admit per-pipeline D3 SSBO RBA2");
    assert!(caps.null_descriptor, "backend must enable nullDescriptor for D3");
    assert_eq!(
        caps.supports_descriptor_buffer, want_descbuf,
        "effective descriptor backend must match VSV_VK_DESC_BUFFER (fail closed: no silent descbuf skip)"
    );

    run_fixture(&backend, if caps.supports_descriptor_buffer { "descbuf" } else { "classic" });
    set0_child_done(ChildOutcome::Ran);
}
