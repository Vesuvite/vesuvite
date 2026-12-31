//! A depth and a g-buffer vertex shader that write one position in different guest instructions must export the same bits on the host that may fuse.

use ash::vk;

use super::asm::op::*;
use super::asm::*;
use super::container::vs_container;
use super::gpu::{Gpu, GpuInfo, VENDOR_NVIDIA, host};
use super::gpu_gfx::{PixelJob, flat_frag_spv, ms_noop_frag_spv};
use super::oracle::{device_float_contract, spirv_val, translate_container_in_heap_with};

const V_MAC_F32: u32 = 0x1f;
const V3_MAD_F32: u32 = 0x141;
const BUFFER_LOAD_DWORDX4: u32 = 0x0e;

const VERTICES: usize = 4096;
const INPUT: usize = 4096;
/// Position, then the four rows of the matrix it is multiplied with.
const RECORD_FLOATS: usize = 20;
const RECORD: usize = 4 * RECORD_FLOATS;
const OUTPUT: usize = INPUT + RECORD * VERTICES;
const POS: u32 = 20;
const ROWS: [u32; 4] = [24, 28, 32, 36];
const CLIP: u32 = 40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    /// `v_mad` and `v_mac`, position only.
    Depth,
    /// `v_mul` first and `v_add` later, with the products read by a varying as well.
    GBuffer,
}

/// How the vertex position is stored: the three layouts the title's character shaders unpack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Floats,
    /// 24, 24 and 16 bits, scaled onto -3..3.
    Packed8,
    /// 10 bits each, scaled onto -3..3 in three steps.
    Packed4,
}

const BIAS: f32 = -3.0;
const SCALE_24: u32 = 0x34c0_0001;
const SCALE_16: u32 = 0x38c0_00c0;
const SCALE_10: u32 = 0x3a80_2008;
/// Unpacked integers as floats, then the products a g-buffer shader keeps in registers of their own.
const RAW: u32 = 64;
const SCALED: u32 = 68;

/// Leaves the position in `POS..POS + 3`.
fn unpack(a: &mut Asm, format: Format, pass: Pass) {
    match format {
        Format::Floats => return,
        Format::Packed8 => {
            for (c, shift) in [8, 8, 16].into_iter().enumerate() {
                a.push(vop2(V_LSHRREV_B32, RAW + c as u32, int(shift), POS + c as u32));
            }
        }
        Format::Packed4 => {
            for c in 0..3 {
                a.push2(vop3(V3_BFE_U32, RAW + c, v(POS), int(10 * c), int(10)));
            }
        }
    }
    let scales = [SCALE_24, SCALE_24, SCALE_16];
    let to_bias = |a: &mut Asm, c: u32, scale: u32, factor: u32| match pass {
        Pass::Depth => {
            a.v_mov_lit(POS + c, BIAS.to_bits());
            a.lit(vop2(V_MAC_F32, POS + c, LITERAL, factor), scale);
        }
        Pass::GBuffer => {
            a.lit(vop2(V_MUL_F32, SCALED + c, LITERAL, factor), scale);
            a.lit(vop2(V_ADD_F32, POS + c, LITERAL, SCALED + c), BIAS.to_bits());
        }
    };
    for c in 0..3 {
        a.push(vop1(V_CVT_F32_U32, RAW + c, v(RAW + c)));
        if format == Format::Packed4 {
            a.lit(vop2(V_MUL_F32, RAW + 8 + c, LITERAL, RAW + c), SCALE_10);
            a.lit(vop2(V_MAC_F32, RAW + 8 + c, LITERAL, RAW + c), SCALE_10);
            to_bias(a, c, 3f32.to_bits(), RAW + 8 + c);
        } else {
            to_bias(a, c, scales[c as usize], RAW + c);
        }
    }
}

fn code(pass: Pass, format: Format) -> Vec<u32> {
    let mut a = Asm::new();
    let view = 16;
    a.push(sop1(S_MOV_B32, view, 4));
    a.push(sop1(S_MOV_B32, view + 1, 5));
    a.s_mov_lit(view + 2, (OUTPUT + 16 * VERTICES) as u32);
    a.s_mov_lit(view + 3, VIEW_DWORD3_OOB3);
    a.push(vop2(V_LSHLREV_B32, 10, int(6), 0));
    a.push(vop2(V_LSHLREV_B32, 11, int(4), 0));
    a.push(vop2(V_ADD_NC_U32, 10, v(11), 10));
    a.lit(vop2(V_ADD_NC_U32, 10, LITERAL, 10), INPUT as u32);
    for (k, at) in std::iter::once(POS).chain(ROWS).enumerate() {
        a.push2(mubuf(BUFFER_LOAD_DWORDX4, at, 10, view, int(0), 16 * k as u32, true, false));
    }
    a.wait();
    unpack(&mut a, format, pass);
    let (x, y, z) = (POS, POS + 1, POS + 2);
    let at = |row: usize, c: u32| ROWS[row] + c;
    match pass {
        Pass::Depth => {
            for c in 0..4 {
                a.push2(vop3(V3_MAD_F32, CLIP + c, v(z), v(at(2, c)), v(at(3, c))));
                a.push(vop2(V_MAC_F32, CLIP + c, v(y), at(1, c)));
                a.push(vop2(V_MAC_F32, CLIP + c, v(x), at(0, c)));
            }
        }
        Pass::GBuffer => {
            for (n, (axis, row)) in [(z, 2), (y, 1), (x, 0)].into_iter().enumerate() {
                for c in 0..4 {
                    a.push(vop2(V_MUL_F32, 48 + 4 * n as u32 + c, v(at(row, c)), axis));
                }
            }
            for c in 0..4 {
                a.push(vop2(V_ADD_F32, CLIP + c, v(at(3, c)), 48 + c));
                a.push(vop2(V_ADD_F32, CLIP + c, v(52 + c), CLIP + c));
                a.push(vop2(V_ADD_F32, CLIP + c, v(56 + c), CLIP + c));
            }
        }
    }
    a.push2(vop3(V3_FMA_F32, CLIP + 3, v(CLIP), v(at(0, 0)), v(CLIP + 3)));
    a.lit(vop2(V_ADD_NC_U32, 11, LITERAL, 11), OUTPUT as u32);
    a.push2(mubuf(BUFFER_STORE_DWORDX4, CLIP, 11, view, int(0), 0, true, false));
    a.push2(exp(EXP_POS0, [CLIP, CLIP + 1, CLIP + 2, CLIP + 3], 0xf, true, false));
    if pass == Pass::GBuffer {
        let read_again = if format == Format::Floats { [48, 53, 58, 59] } else { [SCALED, SCALED + 1, SCALED + 2, 58] };
        a.push2(exp(EXP_PARAM0, read_again, 0xf, false, false));
    }
    a.finish()
}

/// xorshift32 floats in -4..4 with full mantissas; a packed position is any bits.
fn inputs(format: Format) -> Vec<u32> {
    let mut s = 0x9e37_79b9u32;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    };
    let float = |bits: u32| ((bits >> 8) as f32 / (1u32 << 21) as f32 - 4.0).to_bits();
    (0..VERTICES * RECORD_FLOATS).map(|i| if format != Format::Floats && i % RECORD_FLOATS < 4 { next() } else { float(next()) }).collect()
}

/// What RDNA2 exports: two roundings per `v_mad`, `v_mac` and `v_mul` + `v_add`, one for `v_fma`.
fn guest(record: &[u32], format: Format) -> [u32; 4] {
    let scale = f32::from_bits;
    let p: [f32; 3] = match format {
        Format::Floats => [0, 1, 2].map(|c| f32::from_bits(record[c])),
        Format::Packed8 => [(record[0] >> 8, SCALE_24), (record[1] >> 8, SCALE_24), (record[2] >> 16, SCALE_16)].map(|(raw, k)| scale(k) * raw as f32 + BIAS),
        Format::Packed4 => [0, 10, 20].map(|at| {
            let raw = (record[0] >> at & 0x3ff) as f32;
            3.0 * (scale(SCALE_10) * raw + scale(SCALE_10) * raw) + BIAS
        }),
    };
    let m = |row: usize, c: usize| f32::from_bits(record[4 + 4 * row + c]);
    let mut clip: [f32; 4] = std::array::from_fn(|c| ((p[2] * m(2, c) + m(3, c)) + p[1] * m(1, c)) + p[0] * m(0, c));
    clip[3] = clip[0].mul_add(m(0, 0), clip[3]);
    clip.map(f32::to_bits)
}

fn translated(name: &str, container: &[u8], info: &GpuInfo) -> vesuvite_shader::emit_spirv::SpirvShader {
    let s = translate_container_in_heap_with(name, container, info.host_wave(), None, info.spirv_caps(), device_float_contract(info)).unwrap();
    spirv_val(s.spirv_bytes()).unwrap();
    s
}

/// Draws both shaders over `format` vertices and lists every pass whose exported positions are not the guest's.
fn differing(gpu: &mut Gpu, format: Format) -> Vec<String> {
    let input = inputs(format);
    let mut memory = vec![0u8; INPUT];
    memory.extend(input.iter().flat_map(|w| w.to_le_bytes()));
    memory.resize(OUTPUT + 16 * VERTICES, 0xcd);
    let want: Vec<[u32; 4]> = input.chunks_exact(RECORD_FLOATS).map(|r| guest(r, format)).collect();
    let mut out = Vec::new();
    for pass in [Pass::Depth, Pass::GBuffer] {
        let shades = pass == Pass::GBuffer;
        let shader = translated("position_pair", &vs_container(&code(pass, format), shades), &gpu.info);
        let fs = if shades { flat_frag_spv(false) } else { ms_noop_frag_spv() };
        let job = PixelJob {
            vs_spirv: shader.spirv_bytes(),
            ps_spirv: &fs,
            ps_required_subgroup_size: None,
            width: 8,
            height: 8,
            user: [0; 4],
            memory: &memory,
            root_bindings: shader.root_bindings.len(),
            clear: [0; 4],
            plan: shader.push_plan.as_ref().map(|plan| (plan, gpu.info.k_high())),
        };
        let drawn = gpu.run_vertices(&job, VERTICES as u32, vk::PrimitiveTopology::LINE_LIST, shader.required_subgroup_size).unwrap();
        let word = |at: usize| u32::from_le_bytes(drawn.memory[at..at + 4].try_into().unwrap());
        let got: Vec<[u32; 4]> = (0..VERTICES).map(|i| std::array::from_fn(|c| word(OUTPUT + 16 * i + 4 * c))).collect();
        let wrong: Vec<usize> = (0..VERTICES).filter(|&i| got[i] != want[i]).collect();
        if let Some(&i) = wrong.first() {
            out.push(format!("{format:?} {pass:?}: {} of {VERTICES} vertices, first {i}: {:x?} not {:x?}", wrong.len(), got[i], want[i]));
        }
    }
    out
}

#[test]
#[ignore = "runs on the RTX 4090 only: hold the GPU lock"]
fn depth_and_g_buffer_vertex_shaders_export_the_guests_position_bits() {
    let mut gpu = host().gpus.iter().map(|g| g.lock().unwrap_or_else(|e| e.into_inner())).find(|g| g.info.vendor == VENDOR_NVIDIA).expect("an NVIDIA GPU");
    let wrong: Vec<String> = [Format::Floats, Format::Packed8, Format::Packed4].into_iter().flat_map(|f| differing(&mut gpu, f)).collect();
    assert!(wrong.is_empty(), "positions differ from the guest's:\n{}", wrong.join("\n"));
}
