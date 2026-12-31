//! Lane-strided shared-memory stores in a loop, with and without lanes that meet: both Wave32 routes against a guest-ordered reference.
use super::*;

use crate::subgroups::{
    Asm, EXEC_LO, Expect, LITERAL, OP_WAITCNT, Path, STRIDE, V_LANE, V_VAL, VCC_LO, assert_decodes_to, assert_matches, cpu_w32_options, ds_head,
    imm, run_on_gpu, sop1, sop2, sopp, translate_at, val, vgpr, vop1, vop2, vopc,
};

const HASH_BASE: u64 = 0xA5C0_0000;
const V_INDEX: u32 = 20;
const V_AT: u32 = 21;
const V_BASE: u32 = 22;
const V_WORD: u32 = 23;
const V_READ: u32 = 26;
const S_SAVED: u32 = 40;
const OP_CBRANCH_EXECNZ: u32 = 9;
/// Log2 of the shared-memory bytes one guest wave uses.
const WAVE_SHIFT: u32 = 8;

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    /// `ds_write_*` opcode, its bytes, and the matching unsigned `ds_read_*` opcode.
    write: (u32, u32, u32),
    /// Byte address of index `i` is `i << shift`, mod 2^32.
    shift: u32,
    stride: u32,
    /// A lane goes on while its next index is below this.
    bound: u32,
    /// Lane `l` reads back indices `l ^ 33` and `l + ahead`, with no barrier in between.
    ahead: u32,
}

const B16: (u32, u32, u32) = (0x1f, 2, 0x3c);
const B32: (u32, u32, u32) = (0x0d, 4, 0x36);

const CASES: [Case; 7] = [
    Case { name: "halfwords_two_passes", write: B16, shift: 1, stride: 64, bound: 100, ahead: 36 },
    Case { name: "halfwords_every_dword_shared", write: B16, shift: 1, stride: 64, bound: 128, ahead: 64 },
    Case { name: "dwords_one_pass", write: B32, shift: 2, stride: 64, bound: 64, ahead: 0 },
    // Lanes meet from here on: the order loop must stay, and guest order decides each cell.
    Case { name: "overlapping_passes", write: B16, shift: 1, stride: 1, bound: 40, ahead: 0 },
    Case { name: "early_leavers_overlap", write: B16, shift: 1, stride: 32, bound: 90, ahead: 25 },
    Case { name: "elements_wider_than_the_step", write: B32, shift: 1, stride: 64, bound: 100, ahead: 30 },
    Case { name: "addresses_wrap", write: B32, shift: 28, stride: 64, bound: 1, ahead: 0 },
];

/// `do { lds[(i << shift) + wave] = val + i; i += stride; exec &= i < bound } while (exec)`, then two reads.
fn program(c: Case) -> (Vec<u32>, usize) {
    let mut a = Asm::new();
    a.push(vop1(1, V_INDEX, vgpr(V_LANE)));
    a.push(vop2(0x16, V_BASE, 0, imm(6)));
    a.push(vop2(0x1a, V_BASE, V_BASE, imm(WAVE_SHIFT)));
    a.push(sop1(4, S_SAVED, EXEC_LO));
    let head = a.code.len();
    a.push(vop2(0x1a, V_AT, V_INDEX, imm(c.shift)));
    a.push(vop2(0x25, V_AT, V_AT, vgpr(V_BASE)));
    a.push(vop2(0x25, V_WORD, V_INDEX, vgpr(V_VAL)));
    a.push(ds_head(c.write.0));
    a.push((V_WORD << 8) | V_AT);
    a.push(vop2(0x25, V_INDEX, V_INDEX, LITERAL));
    a.push(c.stride);
    a.push(vopc(0xc4, V_INDEX, LITERAL));
    a.push(c.bound);
    a.push(sop2(0x0f, EXEC_LO, VCC_LO, EXEC_LO));
    let back = head as i64 - (a.code.len() as i64 + 1);
    a.push(sopp(OP_CBRANCH_EXECNZ, back as u16 as u32));
    a.push(sop1(4, EXEC_LO, S_SAVED));
    a.push(sopp(OP_WAITCNT, 0xc07f));
    for flip in [true, false] {
        let (op, k) = if flip { (0x1d, 33) } else { (0x25, c.ahead) };
        a.push(vop2(op, V_AT, V_LANE, LITERAL));
        a.push(k);
        a.push(vop2(0x1a, V_AT, V_AT, imm(c.shift)));
        a.push(vop2(0x25, V_AT, V_AT, vgpr(V_BASE)));
        a.push(ds_head(c.write.2));
        a.push((V_READ << 24) | V_AT);
        a.push(sopp(OP_WAITCNT, 0xc07f));
        a.store(V_READ);
    }
    a.finish()
}

/// The guest's own order: every pass stores its active lanes from the lowest up, and accesses past the allocation do nothing.
fn expect(c: Case, threads: u32) -> Expect {
    const BYTES: usize = 512;
    let mut lds = vec![0u8; BYTES];
    let size = c.write.1 as usize;
    let place = |index: u32, wave: u32| (index << c.shift).wrapping_add(wave << WAVE_SHIFT) as usize;
    for wave in 0..threads / 64 {
        let mut lanes: Vec<(u32, u32)> = (0..64).map(|l| (l, l)).collect();
        while !lanes.is_empty() {
            for &(lane, index) in &lanes {
                let (at, word) = (place(index, wave), val(wave * 64 + lane).wrapping_add(index).to_le_bytes());
                if at + size <= BYTES {
                    // The emitter, like the hardware, takes an access at its own alignment.
                    let at = at & !(size - 1);
                    lds[at..at + size].copy_from_slice(&word[..size]);
                }
            }
            lanes = lanes.into_iter().map(|(l, i)| (l, i + c.stride)).filter(|&(_, i)| i < c.bound).collect();
        }
    }
    let read = |index: u32, wave: u32| {
        let at = place(index, wave);
        let mut word = [0u8; 4];
        if at + size <= BYTES {
            let at = at & !(size - 1);
            word[..size].copy_from_slice(&lds[at..at + size]);
        }
        Some(u32::from_le_bytes(word))
    };
    let mut x = Expect::default();
    x.slot("other_lane", threads, |t| read((t % 64) ^ 33, t / 64));
    x.slot("ahead", threads, |t| read(t % 64 + c.ahead, t / 64));
    x
}

#[test]
fn lane_strided_store_loops_decode_and_validate_on_both_wave32_routes() {
    let (code, _) = program(CASES[0]);
    assert_decodes_to(&code, &["ds_write_b16", "ds_read_u16", "v_cmp_gt_u32", "s_and_b64", "s_cbranch_execnz"]);
    for c in CASES {
        for path in [Path::Pairs, Path::Exchange] {
            for threads in [64, 128] {
                translate_at(&program(c).0, threads, true, path, 32, cpu_w32_options(), &format!("{} {path:?} threads {threads}", c.name));
            }
        }
    }
}

#[test]
fn vk_lane_strided_store_loops_match_guest_lane_order() {
    let Some(backend) = gated::wave32_backend() else { return };
    for (n, c) in CASES.into_iter().enumerate() {
        for (p, path) in [Path::Pairs, Path::Exchange].into_iter().enumerate() {
            for threads in [64, 128] {
                let label = format!("{} {path:?} threads {threads}", c.name);
                let shader = translate_at(&program(c).0, threads, true, path, 32, crate::device_spirv_options(backend, 32), &label);
                let want = expect(c, threads);
                let hash = HASH_BASE + ((n as u64) << 12) + ((p as u64) << 8) + u64::from(threads);
                assert_matches(&run_on_gpu(backend, &shader, hash, want.slots.len() * STRIDE), &want, &label);
            }
        }
    }
}
