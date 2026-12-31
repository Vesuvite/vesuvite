use ash::vk;
use vesuvite_shader::{
    Container, FourCC, gfx10,
    native::{ExportPatch, StageIo},
};

use super::{
    asm::{op::*, *},
    container::{self, SigRow},
    container_abi::{apply_export_patches, parse as native_program, wrap_graphics_stage},
    descriptors::verify_static_sampler,
    gfx_expected::{analytical_expected_pixels, graphics_observations},
    manifest::manifest,
    modifiers::{build_representative, cell_key_for_inst},
    types::*,
};

pub(super) const SIDE: u32 = 16;
const COLOR: [u32; 4] = [32, 33, 34, 35];
const EXP_POS1: u32 = 13;
pub(super) const SAMPLER_POINT_POINT_CLAMP_MAX1: [u32; 4] =
    [0x0000_0092, 0x0010_0000, 0x0400_0000, 0];
pub(super) const SAMPLE_D_TEXEL: (u32, u32) = (2, 5);
pub(super) const SAMPLE_D_CL_TEXEL: (u32, u32) = (1, 2);
pub(super) const MED3_CASES: [([u32; 3], u32); 4] = [
    ([0x3c00, 0xc000, 0x4200], 0x3c00),
    ([0xc000, 0x3e00, 0x4200], 0x3e00),
    ([0xc000, 0x4200, 0x4000], 0x4000),
    ([0x4200, 0x3800, 0xbc00], 0x3800),
];
pub(super) const PKRTZ_INPUTS: [u32; 2] = [0x3f80_1800, 0xbf80_1800];

pub(super) fn expected_sampler_words(key: &CellKey) -> [u32; 4] {
    if key.name == "image_get_lod" {
        SAMPLER_POINT_POINT_CLAMP_MAX1
    } else {
        SAMPLER_POINT_POINT_CLAMP
    }
}

pub(super) fn mip_texel_base(mip: u32) -> u32 {
    match mip {
        0 => 0,
        1 => 256,
        2 => 320,
        _ => unreachable!(),
    }
}

pub(super) fn texel_value(mip: u32, layer: u32, x: u32, y: u32, ch: u32) -> f32 {
    let side = SIDE >> mip;
    let texel = mip_texel_base(mip) + y * side + x;
    (1 + 4 * (texel + 336 * layer) + ch) as f32 / 512.0
}

fn error(detail: impl ToString) -> Failure {
    Failure {
        phase: FailurePhase::Generate,
        case: None,
        target: None,
        detail: detail.to_string(),
        is_gpu_fault: false,
    }
}

pub(super) fn has(key: &CellKey, modifier: &str) -> bool {
    key.modifiers.iter().any(|m| m == modifier)
}

pub(super) fn dmask(key: &CellKey) -> u32 {
    key.modifiers
        .iter()
        .find_map(|m| u32::from_str_radix(m.strip_prefix("dmask")?, 16).ok())
        .expect("manifest image dmask")
}

fn launch() -> Launch {
    Launch {
        guest_wave: Wave::W64,
        threads: [64, 1, 1],
        groups: [1; 3],
        vgpr_count: 64,
        sgpr_count: 48,
        lds_bytes: 0,
        user_sgpr_count: 12,
        float_mode: RAW_FLOAT_MODE,
        dx10_clamp: RAW_DX10_CLAMP,
        ieee_mode: RAW_IEEE_MODE,
    }
}

fn geometry(a: &mut Asm) {
    a.push(vop2(V_AND_B32, 9, int(1), 0))
        .push(vop2(V_LSHRREV_B32, 10, int(1), 0))
        .push(vop1(V_CVT_F32_U32, 8, v(0)))
        .push(vop2(V_ADD_F32, 11, INLINE_FOUR_F, 8));
    for (uv, pos) in [(9, 4), (10, 5)] {
        a.push(vop1(V_CVT_F32_U32, uv, v(uv)))
            .push(vop2(V_MUL_F32, pos, INLINE_TWO_F, uv))
            .push(vop2(V_ADD_F32, pos, INLINE_NEG_ONE_F, pos));
    }
    a.push(vop1(V_MOV_B32, 6, int(0)))
        .push(vop1(V_MOV_B32, 7, INLINE_ONE_F));
}

fn first_stage(key: &CellKey, stage: HwStage) -> Result<(GraphicsStageSpec, VertexInput), Failure> {
    let mut vertex = VertexInput {
        vertex_count: 3,
        ..Default::default()
    };
    let mut a = Asm::new();
    let fetch = key.name == "s_swappc_b64";
    let mesh = stage == HwStage::Ms;
    if fetch {
        let f = frozen_vectors().fetch;
        vertex.bindings.push(f.binding);
        vertex.attributes.push(f.attribute);
        vertex.bytes = f
            .triangle
            .into_iter()
            .flatten()
            .flat_map(f32::to_le_bytes)
            .collect();
        a.push(f.tested[0]);
    } else {
        if mesh {
            a.s_mov_lit(M0, 0x1003)
                .push(s_sendmsg(GS_ALLOC_REQ))
                .push(sopp(S_BARRIER, 0))
                .push2(vop3(V3_MBCNT_LO, 0, neg(1), int(0), 0))
                .push2(vop3(V3_MBCNT_HI, 0, neg(1), v(0), 0))
                .push(vop1(V_MOV_B32, 1, v(0)))
                .push(vopc(V_CMP_LE_U32, int(3), 1))
                .push(vop2(V_SUBREV_NC_U32, 14, int(3), 1))
                .push(vop2(V_CNDMASK_B32, 0, v(1), 14));
        }
        geometry(&mut a);
        if mesh {
            a.push(vopc(V_CMP_LE_U32, int(3), 1))
                .push(vop1(V_MOV_B32, 15, INLINE_NEG_ONE_F))
                .push(vop2(V_CNDMASK_B32, 15, INLINE_ONE_F, 15))
                .push(vop2(V_MUL_F32, 4, v(15), 4))
                .push(vop2(V_MUL_F32, 5, v(15), 5));
        }
    }
    let pos = [4, 5, 6, 7];
    let split_pos = has(key, "pos") && !has(key, "done");
    a.push2(exp(EXP_POS0, pos, 15, !mesh && !split_pos, false));
    if split_pos {
        a.push2(exp(EXP_POS1, [7, 0, 0, 0], 1, true, false));
    }
    if mesh {
        // Primitive 1 covers the exterior so ignoring M0=0x1003 leaks non-clear pixels at (14,14).
        a.push(vopc(V_CMP_EQ_U32, int(1), 1))
            .v_mov_lit(12, 0x0020_0400)
            .v_mov_lit(14, 0x0050_1003)
            .push(vop2(V_CNDMASK_B32, 12, v(12), 14))
            .v_mov_lit(13, 0x51a7_0001)
            .push2(exp(EXP_PARAM1, [8, 9, 10, 11], 15, false, false))
            .push2(exp(EXP_PARAM0, [12, 13, 12, 13], 15, false, false))
            .push2(exp(EXP_PRIM, [12, 0, 0, 0], 1, true, false));
    } else if stage == HwStage::Vs
        || key.name.starts_with("v_interp_")
        || key.name.starts_with("v_cmpx_")
        || has(key, "null")
        || matches!(
            key.name.as_str(),
            "image_get_lod"
                | "image_sample_b"
                | "image_sample_d"
                | "image_sample_d_cl"
                | "v_med3_f16"
        )
    {
        a.push2(exp(
            EXP_PARAM0,
            if fetch { pos } else { [8, 9, 10, 11] },
            15,
            false,
            false,
        ));
    }
    let code = a.finish();
    let stage = if mesh { HwStage::Ms } else { HwStage::Vs };
    let container = if mesh {
        container::ms_container(&code, 64, 6, 2, 0, 2, true, true)
    } else {
        wrap_graphics_stage(
            stage,
            &code,
            &launch(),
            &ResourcePlan::default(),
            fetch.then_some(4),
            std::slice::from_ref(&vertex),
            &[],
        )?
    };
    Ok((
        GraphicsStageSpec {
            stage,
            code,
            container,
            target_pc: 0,
            expected_export_patches: vec![],
        },
        vertex,
    ))
}

fn flat(a: &mut Asm, dst: u32, attr: u32, ch: u32) {
    a.push(0xc802_0002 | (dst << 18) | (attr << 10) | (ch << 8));
}

fn interp(a: &mut Asm, dst: u32, ch: u32) {
    let base = 0xc800_0000 | (dst << 18) | (ch << 8);
    a.push(base).push(base | 0x10001);
}

fn pixel_index(a: &mut Asm, dst: u32, ch: u32) {
    interp(a, dst, ch);
    a.lit(vop2(V_MUL_F32, dst, LITERAL, dst), 16f32.to_bits())
        .push(vop1(V_CVT_U32_F32, dst, v(dst)));
}

fn compare(a: &mut Asm, key: &CellKey) {
    pixel_index(a, 12, 1);
    if key.name == "v_cmpx_eq_u64" {
        a.push(vop2(V_AND_B32, 13, int(1), 12))
            .v_mov_lit(14, 0x4321_abcd)
            .v_mov_lit(15, 0)
            .v_mov_lit(12, 0x4321_abcd)
            .push(vopc(0xf2, v(14), 12));
    } else {
        a.push(vop2(V_AND_B32, 13, int(3), 12))
            .push(vop1(V_CVT_F32_U32, 14, v(13)))
            .push(vop1(V_CVT_F16_F32, 14, v(14)));
        let op = match key.name.as_str() {
            "v_cmpx_eq_f16" => 0xda,
            "v_cmpx_ge_f16" => 0xde,
            "v_cmpx_lt_f16" => 0xd9,
            _ => unreachable!(),
        };
        let lhs = 0x3c00;
        if has(key, "lit") {
            a.lit(vopc(op, LITERAL, 14), lhs);
        } else {
            a.v_mov_lit(15, lhs).push(vopc(op, v(15), 14));
        }
    }
}

fn scalar(a: &mut Asm, not: bool) {
    a.s_mov_lit(16, 0x0123_4567).s_mov_lit(17, 0x89ab_cdef);
    if not {
        a.push(sop1(0x08, 18, 16))
            .push(vop1(V_MOV_B32, 32, 18))
            .push(vop1(V_MOV_B32, 33, 19));
    } else {
        let loop_head = a.label();
        a.s_mov_lit(18, 0x0123_4567)
            .s_mov_lit(19, 0x19ab_cdef)
            .push(sop1(S_MOV_B32, 21, int(0)))
            .push(sop1(S_MOV_B32, 22, int(0)));
        a.bind(loop_head);
        a.push(sopc(0x13, 16, 18))
            .push(sop2(0x0a, 20, int(1), int(0)))
            .push(sop2(S_LSHL_B32, 21, 21, int(1)))
            .push(sop2(S_OR_B32, 21, 21, 20))
            .lit(sop2(S_ADD_U32, 19, 19, LITERAL), 0x7000_0000)
            .push(sop2(S_ADD_U32, 22, 22, int(1)))
            .push(sopc(S_CMP_LT_U32, 22, int(3)))
            .branch(S_CBRANCH_SCC1, loop_head)
            .push(vop1(V_MOV_B32, 32, 21));
    }
}

fn descriptor(a: &mut Asm, target: HeapTarget) -> ResourcePlan {
    a.push(sop1(S_MOV_B32, 9, int(0)))
        .push2(smem(
            if matches!(target, HeapTarget::Image(_)) {
                3
            } else {
                2
            },
            24,
            8,
            0,
            NULL,
        ))
        .wait();
    ResourcePlan {
        root_args: vec![RootArg::GuestTable {
            slot: RootSlot(3),
            base_entry: HeapEntry(TABLE_ENTRY_BASE),
        }],
        table_bindings: vec![HeapTableBinding {
            entry: HeapEntry(TABLE_ENTRY_BASE),
            slot: HeapSlot(LIVE_HEAP_SLOT),
            target,
        }],
        ..Default::default()
    }
}

fn null_export(a: &mut Asm) -> ResourcePlan {
    let mut plan = descriptor(a, HeapTarget::Buffer(BufferId(0)));
    let bytes = SIDE * SIDE * 4;
    plan.buffers.push(BufferSpec {
        id: BufferId(0),
        name: "PS completion".into(),
        usage: BufferUsage::OutputUav,
        stride: 0,
        num_records: bytes,
        format: 20,
        oob_select: 3,
        init_bytes: vec![0; bytes as usize],
        guard_tail_bytes: 0,
        readback: true,
    });
    pixel_index(a, 12, 1);
    pixel_index(a, 13, 2);
    a.push(vop2(V_LSHLREV_B32, 13, int(4), 13))
        .push(vop2(V_OR_B32, 12, v(13), 12))
        .push(vop2(V_LSHLREV_B32, 12, int(2), 12))
        .v_mov_lit(14, COMPLETION_SENTINEL)
        .push2(mubuf(
            BUFFER_STORE_DWORD,
            14,
            12,
            24,
            int(0),
            0,
            true,
            false,
        ))
        .wait()
        .push2(exp(EXP_NULL, [0; 4], 0, true, true));
    plan
}

fn texture(shape: ImageShape, layers: u32) -> ImageSpec {
    let mut canonical_texels = Vec::new();
    for mip in 0..3 {
        let side = SIDE >> mip;
        for layer in 0..layers {
            for y in 0..side {
                for x in 0..side {
                    let texel: [f32; 4] =
                        std::array::from_fn(|ch| texel_value(mip, layer, x, y, ch as u32));
                    canonical_texels.extend(texel.into_iter().flat_map(f32::to_le_bytes));
                }
            }
        }
    }
    ImageSpec {
        id: ImageId(0),
        name: "PS mip/layer/channel".into(),
        shape,
        format: ImageFormat::Rgba32Sfloat,
        width: SIDE,
        height: SIDE,
        depth_or_layers: layers,
        mips: 3,
        storage: false,
        canonical_texels,
        readback: false,
    }
}

fn sample(a: &mut Asm, key: &CellKey) -> ResourcePlan {
    let (shape, dim, layers) = if has(key, "CUBE") {
        (ImageShape::Cube, 3, 6)
    } else if has(key, "2D_ARRAY") {
        (ImageShape::Dim2DArray, 5, 2)
    } else {
        (ImageShape::Dim2D, 1, 1)
    };
    let sampler_words = expected_sampler_words(key);
    let mut plan = descriptor(a, HeapTarget::Image(ImageId(0)));
    plan.images.push(texture(shape, layers));
    plan.samplers.push(SamplerSpec {
        id: SamplerId(0),
        words: sampler_words,
        is_ps: true,
        linear_filter: false,
        compare: false,
    });
    for (i, word) in sampler_words.into_iter().enumerate() {
        a.s_mov_lit(32 + i as u32, word);
    }
    let nsa = has(key, "nsa");
    let half = has(key, "a16");
    let reg = |i: u32| 8 + i * if nsa { 2 } else { 1 };
    let (opcode, mut count) = match key.name.as_str() {
        "image_get_lod" | "image_sample_b" => {
            let query = key.name == "image_get_lod";
            let first = u32::from(!query);
            if !query {
                a.v_mov_lit(reg(0), if half { 0x3c00 } else { 1f32.to_bits() });
            }
            for k in 0..2 {
                let dst = reg(first + k);
                interp(a, dst, 1 + k);
                if query {
                    a.push(vop2(V_MUL_F32, dst, INLINE_FOUR_F, dst));
                    if k == 0 {
                        a.lit(vop2(V_ADD_F32, dst, LITERAL, dst), 0.125f32.to_bits());
                    }
                }
            }
            if half {
                a.push(vop2(V_CVT_PKRTZ_F16_F32, reg(1), v(reg(1)), reg(2)));
            }
            (
                if query { 0x60 } else { 0x25 },
                first + if half { 1 } else { 2 },
            )
        }
        "image_sample_d" | "image_sample_d_cl" => {
            let clamp = key.name.ends_with("_cl");
            let u_norm = 5.5f32 / 16.0;
            let v_norm = 11.5f32 / 16.0;
            let (u_coord, v_coord) = if shape == ImageShape::Cube {
                (1.0 + u_norm, 1.0 + v_norm)
            } else {
                (u_norm, v_norm)
            };
            pixel_index(a, 24, 1);
            a.push(vop2(V_AND_B32, 24, int(3), 24));
            for i in 0..4 {
                a.push(vop1(V_MOV_B32, reg(i), int(0)));
            }
            let cases: [(u32, u32, f32); 4] = if clamp {
                [
                    (0, 0, 1.0 / 16.0),
                    (1, 3, 4.0 / 16.0),
                    (2, 0, 4.0 / 16.0),
                    (3, 2, 4.0 / 16.0),
                ]
            } else {
                [
                    (0, 0, 2.0 / 16.0),
                    (1, 3, 4.0 / 16.0),
                    (2, 1, 4.0 / 16.0),
                    (3, 2, 2.0 / 16.0),
                ]
            };
            for (sel, axis, slope) in cases {
                a.v_mov_lit(25, slope.to_bits())
                    .push(vopc(V_CMP_EQ_U32, int(sel), 24))
                    .push(vop2(V_CNDMASK_B32, reg(axis), v(reg(axis)), 25));
            }
            a.v_mov_lit(reg(4), u_coord.to_bits())
                .v_mov_lit(reg(5), v_coord.to_bits());
            (if clamp { 0x23 } else { 0x22 }, 6)
        }
        _ => unreachable!(),
    };
    if layers > 1 {
        a.v_mov_lit(reg(count), if layers == 6 { 4f32 } else { 1f32 }.to_bits());
        count += 1;
    }
    if opcode == 0x23 {
        a.v_mov_lit(reg(count), 1f32.to_bits());
        count += 1;
    }
    let extra = if nsa { (count - 1).div_ceil(4) } else { 0 };
    let emit_mimg = |a: &mut Asm, mask: u32, vdata: u32| {
        a.push2([
            0xf000_0000 | (opcode << 18) | (mask << 8) | (dim << 3) | (extra << 1),
            0x0106_0000
                | (vdata << 8)
                | reg(0)
                | (u32::from(half) << 30)
                | (u32::from(has(key, "d16")) << 31),
        ]);
        for word in 0..extra {
            let mut packed = 0;
            for b in 0..4 {
                let i = 1 + 4 * word + b;
                if i < count {
                    packed |= reg(i) << (8 * b);
                }
            }
            a.push(packed);
        }
    };
    emit_mimg(a, dmask(key), 32);
    if key.name == "image_get_lod" {
        emit_mimg(a, 2, 33);
    }
    a.wait();
    plan
}

fn mesh_pixel_signature(bytes: &[u8]) -> Result<Vec<u8>, Failure> {
    let c = Container::parse(bytes).map_err(error)?;
    let input = container::sig_part(&["PRIMDATA", "VERTDATA"].map(|name| SigRow {
        name,
        sys_val: 0,
        comp: 1,
        reg: u32::from(name == "VERTDATA"),
        mask: 15,
    }));
    Ok(container::dxbc_with_parts(&[
        (b"ISG1", &input),
        (
            b"OSG1",
            c.part(FourCC::OSG1)
                .ok_or_else(|| error("missing mesh PS signature"))?
                .data,
        ),
        (
            b"DXIL",
            c.part(FourCC::DXIL)
                .ok_or_else(|| error("missing mesh PS DXIL"))?
                .data,
        ),
    ]))
}

fn pixel_stage(
    key: &CellKey,
    stage: HwStage,
) -> Result<(GraphicsStageSpec, ResourcePlan), Failure> {
    let mut a = Asm::new();
    let mut plan = ResourcePlan::default();
    let mut patches = Vec::new();
    let mut export_color = true;
    for (reg, value) in COLOR.into_iter().zip([0.25f32, 0.5, 0.75, 1.]) {
        a.v_mov_lit(reg, value.to_bits());
    }
    if stage == HwStage::Ms {
        for (dst, row, ch) in [(32, 0, 0), (33, 0, 1), (34, 1, 0), (35, 1, 3)] {
            flat(&mut a, dst, row, ch);
        }
    } else if stage == HwStage::Vs {
        for ch in 0..4 {
            flat(&mut a, 32 + ch, 0, ch);
        }
    } else {
        match key.name.as_str() {
            "v_interp_mov_f32" => flat(&mut a, 32, 0, 3),
            "exp" if has(key, "compr") => {
                let done = has(key, "done");
                a.push(vop2(V_CVT_PKRTZ_F16_F32, 8, v(32), 33)).push(vop2(
                    V_CVT_PKRTZ_F16_F32,
                    9,
                    v(34),
                    35,
                ));
                let full = exp(EXP_MRT0, COLOR, 15, done, done);
                patches.push(ExportPatch {
                    mrt: 0,
                    offset: a.code.len() as u32,
                    code: full.to_vec(),
                });
                a.push2([full[0] | (1 << 10), 0x0908]);
                if !done {
                    a.push2(exp(EXP_NULL, [0; 4], 0, true, true));
                }
                export_color = false;
            }
            "exp" if has(key, "mrtz") => {
                let done = has(key, "done");
                if done {
                    a.push2(exp(EXP_MRT0, COLOR, 15, false, false));
                }
                a.push2(exp(8, [32, 0, 0, 0], 1, done, done));
                export_color = !done;
            }
            "exp" if has(key, "null") => {
                plan = null_export(&mut a);
                export_color = false;
            }
            "v_interp_p1_f32" | "v_interp_p2_f32" => interp(&mut a, 32, 0),
            "v_interp_p1ll_f16" | "v_interp_p2_f16" => {
                a.push2(vop3(0x342, 8, 0, v(0), 0))
                    .push2(vop3(0x35a, 8, 0, v(1), v(8)))
                    .lit(vop2(V_AND_B32, 32, LITERAL, 8), 0xffff);
            }
            "s_cmp_lg_u64" | "s_not_b64" => scalar(&mut a, key.name == "s_not_b64"),
            "v_cmpx_eq_f16" | "v_cmpx_ge_f16" | "v_cmpx_lt_f16" | "v_cmpx_eq_u64" => {
                compare(&mut a, key)
            }
            "v_cvt_pkrtz_f16_f32" => {
                a.v_mov_lit(8, PKRTZ_INPUTS[0])
                    .v_mov_lit(9, PKRTZ_INPUTS[1])
                    .push(vop2(V_CVT_PKRTZ_F16_F32, 32, v(8), 9));
            }
            "v_med3_f16" => {
                pixel_index(&mut a, 12, 1);
                a.push(vop2(V_AND_B32, 12, int(3), 12))
                    .v_mov_lit(8, MED3_CASES[0].0[0])
                    .v_mov_lit(9, MED3_CASES[0].0[1])
                    .v_mov_lit(10, MED3_CASES[0].0[2]);
                for (sel, (inputs, _)) in MED3_CASES.iter().enumerate().skip(1) {
                    a.push(vopc(V_CMP_EQ_U32, int(sel as u32), 12));
                    for (idx, &bits) in inputs.iter().enumerate() {
                        let dst = 8 + idx as u32;
                        a.v_mov_lit(13, bits)
                            .push(vop2(V_CNDMASK_B32, dst, v(dst), 13));
                    }
                }
                a.push2(vop3(0x357, 32, v(8), v(9), v(10)))
                    .lit(vop2(V_AND_B32, 32, LITERAL, 32), 0xffff);
            }
            "image_get_lod" | "image_sample_b" | "image_sample_d" | "image_sample_d_cl" => {
                plan = sample(&mut a, key)
            }
            _ => return Err(error(format!("unexpected PS key {key:?}"))),
        }
    }
    if export_color {
        a.push2(exp(EXP_MRT0, COLOR, 15, true, true));
    }
    let code = a.finish();
    let mut container =
        wrap_graphics_stage(HwStage::Ps, &code, &launch(), &plan, None, &[], &patches)?;
    if stage == HwStage::Ms {
        container = mesh_pixel_signature(&container)?;
    }
    Ok((
        GraphicsStageSpec {
            stage: HwStage::Ps,
            container,
            code,
            target_pc: 0,
            expected_export_patches: patches,
        },
        plan,
    ))
}

fn target_instruction(
    spec: &GraphicsStageSpec,
    key: &CellKey,
) -> Result<gfx10::Instruction, Failure> {
    let native = native_program(&spec.container)?;
    let raw: Vec<_> = spec
        .code
        .iter()
        .copied()
        .flat_map(u32::to_le_bytes)
        .collect();
    if native.code != raw {
        return Err(error("raw graphics code changed during wrapping"));
    }
    let mut matching = Vec::new();
    for inst in gfx10::decode(&native.code).map_err(error)? {
        if inst.name() == Some(key.name.as_str()) && cell_key_for_inst(&inst)? == *key {
            matching.push(inst);
        }
    }
    let [target]: [_; 1] = matching
        .try_into()
        .map_err(|v: Vec<_>| error(format!("{} raw instructions match {key:?}", v.len())))?;
    if has(key, "compr") {
        let done = has(key, "done");
        let full = exp(EXP_MRT0, COLOR, 15, done, done);
        let patch = ExportPatch {
            mrt: 0,
            offset: (target.offset / 4) as u32,
            code: full.to_vec(),
        };
        let StageIo::Ps { patches, .. } = &native.io else {
            return Err(error("compressed export outside PS"));
        };
        let mut expected = raw;
        expected[target.offset..target.offset + 8].copy_from_slice(
            &full
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        if patches != &spec.expected_export_patches
            || patches.as_slice() != [patch]
            || apply_export_patches(&native) != expected
        {
            return Err(error(
                "FSSM full-width patch disagrees with raw compressed MRT0 site",
            ));
        }
    }
    if key.encoding == CensusEncoding::Mimg {
        verify_static_sampler(&native, expected_sampler_words(key), true)?;
    }
    Ok(target)
}

fn graphics_case(id: CaseId, witness: &Witness) -> Result<GraphicsCase, Failure> {
    let entry = manifest()
        .by_id(id.cell)
        .ok_or_else(|| error("unknown graphics cell"))?;
    let Route::Graphics(stage) = entry.route else {
        return Err(error("expected graphics route"));
    };
    if entry.key != witness.key || id.guest != Wave::W64 || id.variant != VariantId::GraphicsStage {
        return Err(error(
            "graphics witness or execution id disagrees with ledger",
        ));
    }
    let key = &entry.key;
    let (first, vertex_input) = first_stage(key, stage)?;
    let (ps, resources) = pixel_stage(key, stage)?;
    let (mut tested, other) = if stage == HwStage::Ps {
        (ps, first)
    } else {
        (first, ps)
    };
    let inst = target_instruction(&tested, key)?;
    tested.target_pc = inst.offset;
    let representative = build_representative(witness, &inst.words);
    let mut case = GraphicsCase {
        id,
        key: key.clone(),
        tested,
        companion: CompanionShader::Container {
            stage: other.stage,
            container: other.container,
        },
        vertex_input,
        width: SIDE,
        height: SIDE,
        color_format: vk::Format::R32G32B32A32_UINT,
        clear_color: [0xdead_0001, 0xdead_0002, 0xdead_0003, 0xdead_0004],
        depth_attachment: has(key, "mrtz"),
        resources,
        observations: vec![],
        expected_pixels: vec![],
        representative,
        coverage_kind: if has(key, "compr") {
            "production_export_patch"
        } else {
            "graphics"
        }
        .into(),
    };
    case.expected_pixels = analytical_expected_pixels(&case);
    case.observations = graphics_observations(&case);
    Ok(case)
}

pub fn build_graphics_case(id: CaseId, witness: &Witness) -> Result<GraphicsCase, Failure> {
    graphics_case(id, witness).map_err(|mut e| {
        e.case = Some(id);
        e
    })
}

#[cfg(test)]
pub(super) fn fixtures() -> impl Iterator<Item = GraphicsCase> {
    manifest().entries().iter().filter_map(|entry| {
        let Route::Graphics(stage) = entry.route else {
            return None;
        };
        let id = CaseId {
            cell: entry.id,
            guest: Wave::W64,
            variant: VariantId::GraphicsStage,
        };
        let spec = if stage == HwStage::Ps {
            pixel_stage(&entry.key, stage).unwrap().0
        } else {
            first_stage(&entry.key, stage).unwrap().0
        };
        let inst = target_instruction(&spec, &entry.key).unwrap();
        let witness = Witness {
            key: entry.key.clone(),
            opcode: inst.opcode,
            words: inst.words,
            stage,
            wave: id.guest,
            hash: 0,
            offset: inst.offset,
        };
        Some(build_graphics_case(id, &witness).unwrap())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_shader::native;

    #[test]
    fn every_graphics_key_is_reachable_at_the_recorded_raw_pc() {
        let mut counts = [0; 3];
        let mut names = std::collections::BTreeSet::new();
        for case in fixtures() {
            let spec = &case.tested;
            let native = native_program(&spec.container).unwrap();
            let decoded = gfx10::decode(&native.code).unwrap();
            let inst = decoded.iter().find(|i| i.offset == spec.target_pc).unwrap();
            assert_eq!(cell_key_for_inst(inst).unwrap(), case.key);
            assert!(!case.observations.is_empty());
            names.insert(case.key.name.clone());
            counts[match spec.stage {
                HwStage::Vs => 0,
                HwStage::Ms => 1,
                HwStage::Ps => 2,
                _ => panic!(),
            }] += 1;
            if spec.stage == HwStage::Vs {
                let exports: Vec<_> = decoded
                    .iter()
                    .filter_map(|i| match i.fields(true) {
                        gfx10::Fields::Exp {
                            target,
                            done,
                            vm,
                            compr,
                            ..
                        } => Some((i.offset, target, done, vm, compr)),
                        _ => None,
                    })
                    .collect();
                assert!(
                    exports
                        .iter()
                        .filter(|&&(_, t, ..)| (32..=63).contains(&t))
                        .all(|&(_, _, done, ..)| !done)
                );
                let last_pos = exports
                    .iter()
                    .rev()
                    .find(|&&(_, t, ..)| (12..=16).contains(&t))
                    .unwrap();
                assert!(last_pos.2);
                if case.key.name == "exp" && case.key.modifiers == ["pos"] {
                    assert_eq!(
                        exports,
                        [
                            (spec.target_pc, EXP_POS0 as u8, false, false, false),
                            (spec.target_pc + 8, EXP_POS1 as u8, true, false, false),
                            (spec.target_pc + 16, EXP_PARAM0 as u8, false, false, false),
                        ]
                    );
                }
            }
            if spec.stage == HwStage::Ms {
                assert_eq!(
                    &spec.code[..4],
                    &[
                        sop1(S_MOV_B32, M0, LITERAL),
                        0x1003,
                        0xbf90_0009,
                        sopp(S_BARRIER, 0)
                    ]
                );
                assert!(spec.code.contains(&0x0020_0400));
                assert!(spec.code.contains(&0x0050_1003));
                let StageIo::Ms(ms) = &native.io else {
                    panic!();
                };
                assert_eq!((ms.max_vertices, ms.max_primitives), (6, 2));
            }
        }
        assert_eq!(counts, [4, 2, 40]);
        assert_eq!(names.len(), 20);
    }

    #[test]
    fn slot_nine_expands_only_the_original_compressed_site() {
        let mut count = 0;
        for case in fixtures().filter(|c| has(&c.key, "compr")) {
            let spec = case.tested;
            let native = native_program(&spec.container).unwrap();
            let at = spec.target_pc / 4;
            let done = has(&case.key, "done");
            let full = exp(0, COLOR, 15, done, done);
            assert_eq!(case.coverage_kind, "production_export_patch");
            assert_eq!(spec.code[at..at + 2], [full[0] | 0x400, 0x0908]);
            assert_eq!(
                spec.expected_export_patches,
                [ExportPatch {
                    mrt: 0,
                    offset: at as u32,
                    code: full.to_vec()
                }]
            );
            let mut code = spec.code;
            code[at..at + 2].copy_from_slice(&full);
            assert_eq!(
                apply_export_patches(&native),
                code.into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>()
            );
            count += 1;
        }
        assert_eq!(count, 2);
    }

    #[test]
    fn fetch_is_first_and_supplies_one_float4() {
        let case = fixtures().find(|c| c.key.name == "s_swappc_b64").unwrap();
        let spec = case.tested;
        assert_eq!((spec.target_pc, spec.code[0]), (0, 0xbe84_2104));
        let p = native_program(&spec.container).unwrap();
        assert!(p.layout.is_empty());
        let StageIo::Vs {
            fetch_sgpr, inputs, ..
        } = p.io
        else {
            panic!()
        };
        assert_eq!(fetch_sgpr, Some(4));
        assert_eq!(
            inputs,
            [native::VsInput {
                usage: native::Usage::Generic,
                row: 0,
                mask: 15,
                vgpr: 4
            }]
        );
        let c = Container::parse(&spec.container).unwrap();
        assert_eq!(
            c.part(FourCC::ISG1).unwrap().data,
            container::sig_part(&[SigRow {
                name: "TEXCOORD",
                sys_val: 0,
                comp: 3,
                reg: 0,
                mask: 15
            }])
        );
        assert_eq!(case.vertex_input.bytes.len(), 48);
        assert_eq!(case.vertex_input.bindings[0].stride, 16);
        assert_eq!(
            case.vertex_input.attributes[0].format,
            vk::Format::R32G32B32A32_SFLOAT
        );
    }

    #[test]
    fn sharpened_graphics_alu_and_image_fixtures_avoid_degenerate_inputs() {
        for mip in 0..3 {
            let side = SIDE >> mip;
            for layer in 0..6 {
                for y in 0..side {
                    for x in 0..side {
                        if x != y {
                            assert_ne!(
                                texel_value(mip, layer, x, y, 0),
                                texel_value(mip, layer, y, x, 0)
                            );
                        }
                    }
                }
            }
        }
        assert_ne!(SAMPLE_D_TEXEL.0, SAMPLE_D_TEXEL.1);
        assert_ne!(SAMPLE_D_CL_TEXEL.0, SAMPLE_D_CL_TEXEL.1);
        let lod_sampler =
            vesuvite_shader::emit::StaticSampler::from_words(SAMPLER_POINT_POINT_CLAMP_MAX1);
        assert_eq!((lod_sampler.min_lod, lod_sampler.max_lod), (0.0, 1.0));
        let pkrtz = fixtures()
            .find(|c| c.key.name == "v_cvt_pkrtz_f16_f32")
            .unwrap();
        assert!(pkrtz.tested.code.contains(&PKRTZ_INPUTS[0]));
        assert!(pkrtz.tested.code.contains(&PKRTZ_INPUTS[1]));
        let med3 = fixtures().find(|c| c.key.name == "v_med3_f16").unwrap();
        for (inputs, _) in MED3_CASES {
            for bits in inputs {
                assert!(med3.tested.code.contains(&bits));
            }
        }
        let cmp64 = fixtures().find(|c| c.key.name == "s_cmp_lg_u64").unwrap();
        assert!(cmp64.tested.code.contains(&sopc(S_CMP_LT_U32, 22, int(3))));
        for name in ["v_cmpx_ge_f16", "v_cmpx_lt_f16"] {
            for case in fixtures().filter(|c| c.key.name == name) {
                assert!(case.tested.code.contains(&vop2(V_AND_B32, 13, int(3), 12)));
                assert!(case.tested.code.contains(&0x3c00));
            }
        }
    }
}
