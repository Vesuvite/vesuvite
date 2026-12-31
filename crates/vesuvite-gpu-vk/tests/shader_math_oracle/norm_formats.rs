//! Every normalized buffer format decodes every value of every channel to the correctly rounded quotient, on the host that may fuse or split.

use super::asm::op::*;
use super::asm::*;
use super::container::container;
use super::fuzz::mtbuf;
use super::gpu::{Dispatch, VENDOR_NVIDIA, host};
use super::kernels::UAV;
use super::oracle::{device_float_contract, spirv_val, translate_container_in_heap_with};
use vesuvite_shader::FloatContract;

const LANES: usize = 1024;
const ARRAY: usize = 4 * LANES;
const VIEW: u32 = 12;
const DATA: u32 = 32;
const LANE4: u32 = 14;
const ADDR: u32 = 15;

/// Unified format number of the UNORM form (SNORM follows it) and its channel widths from bit 0.
const FORMATS: [(u32, &[u32]); 7] = [
    (14, &[8, 8]),
    (23, &[16, 16]),
    (30, &[11, 11, 10]),
    (37, &[10, 11, 11]),
    (44, &[2, 10, 10, 10]),
    (50, &[10, 10, 10, 2]),
    (56, &[8, 8, 8, 8]),
];

/// `value` in every channel.
fn element(widths: &[u32], value: u32) -> u32 {
    widths.iter().fold((0, 0), |(w, at), &bits| (w | (value & ((1 << bits) - 1)) << at, at + bits)).0
}

fn quotient(value: u32, bits: u32, signed: bool) -> u32 {
    let q = if signed {
        f64::from(((value << (32 - bits)) as i32) >> (32 - bits)) / f64::from((1 << (bits - 1)) - 1)
    } else {
        f64::from(value & ((1 << bits) - 1)) / f64::from((1 << bits) - 1)
    };
    (q.max(-1.0) as f32).to_bits()
}

/// One input array per layout, then one output array per format, sign and channel.
fn kernel() -> (Vec<u32>, Vec<(usize, u32, bool)>) {
    let mut a = Asm::new();
    let mut slots = Vec::new();
    a.push(vop2(V_LSHLREV_B32, LANE4, int(2), 0));
    for (f, (format, widths)) in FORMATS.into_iter().enumerate() {
        a.lit(sop2(S_ADD_U32, VIEW, UAV, LITERAL), (f * ARRAY) as u32);
        a.push(sop2(S_ADDC_U32, VIEW + 1, UAV + 1, int(0)));
        a.lit(sop2(S_OR_B32, VIEW + 1, VIEW + 1, LITERAL), 4 << 16);
        a.s_mov_lit(VIEW + 2, LANES as u32);
        a.s_mov_lit(VIEW + 3, VIEW_DWORD3_OOB3);
        for signed in [false, true] {
            a.push2(mtbuf(format + u32::from(signed), widths.len() as u32, false)).wait();
            for (c, &bits) in widths.iter().enumerate() {
                let at = (FORMATS.len() + slots.len()) * ARRAY;
                a.lit(vop2(V_ADD_NC_U32, ADDR, LITERAL, LANE4), at as u32);
                a.push2(global(GLOBAL_STORE_DWORD, DATA + c as u32, ADDR, UAV, 0));
                slots.push((f, bits, signed));
            }
        }
    }
    (a.finish(), slots)
}

#[test]
#[ignore = "runs on the RTX 4090 only: hold the GPU lock"]
fn normalized_formats_decode_every_input_on_the_4090() {
    let mut gpu = host().gpus.iter().map(|g| g.lock().unwrap_or_else(|e| e.into_inner())).find(|g| g.info.vendor == VENDOR_NVIDIA).expect("an NVIDIA GPU");
    let (code, slots) = kernel();
    let bytes = container(&code, LANES as u32, 0);
    let own = device_float_contract(&gpu.info);
    assert_eq!(own, FloatContract::NvObservation);
    let mut wrong = Vec::new();
    for float in [own, FloatContract::Exact] {
        let shader = translate_container_in_heap_with("norm_formats", &bytes, gpu.info.host_wave(), None, gpu.info.spirv_caps(), float).unwrap();
        spirv_val(shader.spirv_bytes()).unwrap();
        for first in (0..1 << 16).step_by(LANES) {
            let mut words = Vec::with_capacity((FORMATS.len() + slots.len()) * LANES);
            for (_, widths) in FORMATS {
                words.extend((first..first + LANES as u32).map(|x| element(widths, x)));
            }
            words.resize((FORMATS.len() + slots.len()) * LANES, 0xcdcd_cdcd);
            let memory: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let job = Dispatch { spirv: shader.spirv_bytes(), required_subgroup_size: shader.required_subgroup_size, user: [0; 4], memory: &memory, root_bindings: shader.root_bindings.len(), plan: shader.push_plan.as_ref().map(|plan| (plan, gpu.info.k_high())) };
            let out = gpu.run(&job).unwrap();
            for (s, &(f, bits, signed)) in slots.iter().enumerate() {
                for (lane, got) in out[(FORMATS.len() + s) * ARRAY..][..ARRAY].chunks_exact(4).enumerate() {
                    let (got, value) = (u32::from_le_bytes(got.try_into().unwrap()), first + lane as u32);
                    let want = quotient(value, bits, signed);
                    if got != want {
                        wrong.push(format!("{float:?} format {} signed {signed} {bits} bits of {value:#x}: {got:#010x}, not {want:#010x}", FORMATS[f].0));
                    }
                }
            }
        }
    }
    eprintln!("norm formats: {} channels, 65536 values each, both float contracts, {} wrong", slots.len(), wrong.len());
    assert!(wrong.is_empty(), "{}", wrong[..wrong.len().min(20)].join("\n"));
}
