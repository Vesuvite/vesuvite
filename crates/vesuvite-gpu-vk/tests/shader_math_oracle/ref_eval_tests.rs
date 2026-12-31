//! CPU self-tests of the reference evaluator's GFX10 semantics, each against a closed form written straight from the ISA.

use super::asm::{op::*, *};
use super::kernels::{self, K, Kernel, SENTINEL, Variant, val};
use super::oracle::{AtomicCheck, AtomicKind, FAKE_BASE, reference, slot, verify_atomic_linearizable};
use super::ref_eval::{Fault, Launch, f16_to_f64, f64_to_f16_rne, run};

fn build(k: K, threads: u32, lds: u32) -> Kernel {
    k.kernel("selftest", threads, lds, vec![Variant::plain()], vec![])
}

fn eval(k: &Kernel) -> Vec<u8> {
    reference(k, &k.variants[0])
}

fn per_lane(threads: u32, f: impl Fn(u32) -> u32) -> Vec<u32> {
    (0..threads).map(f).collect()
}

#[test]
fn ref_prologue_and_store_layout() {
    let mut k = K::new();
    k.store(8, "val");
    k.store(1, "lane");
    let k = build(k, 128, 0);
    let mem = eval(&k);
    assert_eq!(slot(&k, &mem, "val"), per_lane(128, val));
    assert_eq!(slot(&k, &mem, "lane"), per_lane(128, |t| t % 64));
}

#[test]
fn ref_mbcnt_bcnt_ff1_flbit_on_split_masks() {
    let m: u64 = 0x8421_0001_8000_8d01;
    let mut k = K::new();
    k.a.exec_split(m);
    k.a.push2(vop3(V3_MBCNT_LO, 44, EXEC_LO, int(0), 0));
    k.a.push2(vop3(V3_MBCNT_HI, 44, EXEC_HI, v(44), 0));
    k.store(44, "rank");
    k.a.push(sop1(S_BCNT1_I32_B64, 26, EXEC_LO));
    k.store_s(26, "count");
    k.a.push(sop1(S_FF1_I32_B64, 27, EXEC_LO));
    k.store_s(27, "first");
    k.a.push(sop1(S_FLBIT_I32_B64, 28, EXEC_LO));
    k.store_s(28, "lead");
    k.full_exec();
    let k = build(k, 64, 0);
    let mem = eval(&k);
    let on = |t: u32| m >> t & 1 == 1;
    let opt = |t: u32, x: u32| if on(t) { x } else { SENTINEL };
    assert_eq!(slot(&k, &mem, "rank"), per_lane(64, |t| opt(t, (m & ((1u64 << t) - 1)).count_ones())));
    assert_eq!(slot(&k, &mem, "count"), per_lane(64, |t| opt(t, m.count_ones())));
    assert_eq!(slot(&k, &mem, "first"), per_lane(64, |t| opt(t, m.trailing_zeros())));
    assert_eq!(slot(&k, &mem, "lead"), per_lane(64, |t| opt(t, m.leading_zeros())));
}

#[test]
fn ref_vopc_clears_inactive_lanes_and_cndmask_selects() {
    let mut k = K::new();
    k.a.exec_split(0x0000_ffff_0000_ffff);
    k.a.push(vopc(V_CMP_GT_U32, int(40), 1));
    k.full_exec();
    k.a.push(sop1(S_MOV_B32, 30, VCC_LO));
    k.a.push(sop1(S_MOV_B32, 31, VCC_HI));
    k.store_s(30, "vcc lo");
    k.store_s(31, "vcc hi");
    k.a.push(vop2(V_CNDMASK_B32, 50, int(7), 8));
    k.store(50, "cndmask");
    let k = build(k, 64, 0);
    let mem = eval(&k);
    let vcc: u64 = 0x0000_ffff_0000_ffff & ((1u64 << 40) - 1);
    assert_eq!(slot(&k, &mem, "vcc lo"), vec![vcc as u32; 64]);
    assert_eq!(slot(&k, &mem, "vcc hi"), vec![(vcc >> 32) as u32; 64]);
    assert_eq!(slot(&k, &mem, "cndmask"), per_lane(64, |t| if vcc >> t & 1 == 1 { val(t) } else { 7 }));
}

#[test]
fn ref_dpp_row_controls_bound_ctrl_and_masks() {
    let mut k = K::new();
    for (name, ctrl, bc, rows, banks) in kernels::DPPS {
        k.a.push(vop1(V_MOV_B32, 54, v(14)));
        k.a.push(vop1(V_MOV_B32, 54, 0xfa));
        k.a.push(dpp_word(9, ctrl, bc, rows, banks));
        k.store(54, name);
    }
    let k = build(k, 64, 0);
    let mem = eval(&k);
    let old = |t: u32| t * 4;
    let in_row = |t: u32, s: i64| -> Option<u32> { (s >= 0 && s / 16 == i64::from(t / 16)).then_some(s as u32) };
    let shr1 = per_lane(64, |t| in_row(t, i64::from(t) - 1).map_or(0, val));
    assert_eq!(slot(&k, &mem, "row_shr:1 bc"), shr1);
    assert_eq!(slot(&k, &mem, "row_shr:1 keep"), per_lane(64, |t| in_row(t, i64::from(t) - 1).map_or(old(t), val)));
    assert_eq!(slot(&k, &mem, "row_shl:3 bc"), per_lane(64, |t| in_row(t, i64::from(t) + 3).map_or(0, val)));
    assert_eq!(slot(&k, &mem, "row_ror:5"), per_lane(64, |t| val((t & !15) | ((t + 11) & 15))));
    assert_eq!(slot(&k, &mem, "row_mirror"), per_lane(64, |t| val((t & !15) | (15 - (t & 15)))));
    assert_eq!(slot(&k, &mem, "row_half_mirror"), per_lane(64, |t| val((t & !7) | (7 - (t & 7)))));
    assert_eq!(slot(&k, &mem, "row_share:7"), per_lane(64, |t| val((t & !15) | 7)));
    assert_eq!(slot(&k, &mem, "row_xmask:5"), per_lane(64, |t| val(t ^ 5)));
    assert_eq!(
        slot(&k, &mem, "quad_perm 2301 rows 0,2 banks 1,3"),
        per_lane(64, |t| if (t / 16) % 2 == 0 && (t / 4) % 2 == 1 { val(t ^ 2) } else { old(t) })
    );
    assert_eq!(slot(&k, &mem, "row_shr:4 rows 1,3"), per_lane(64, |t| if (t / 16) % 2 == 1 && t % 16 >= 4 { val(t - 4) } else { old(t) }));
}

#[test]
fn ref_swizzle_bpermute_and_permlane_lane_maps() {
    let k = kernels::cross_lane_full();
    let mem = reference(&k, &k.variants[0]);
    let t128 = |f: &dyn Fn(u32) -> u32| per_lane(128, |t| val((t & !63) | f(t % 64)));
    assert_eq!(slot(&k, &mem, "ds_swizzle quad 1032"), t128(&|l| l ^ 1));
    assert_eq!(slot(&k, &mem, "ds_swizzle butterfly 16"), t128(&|l| l ^ 16));
    assert_eq!(slot(&k, &mem, "ds_swizzle bcast lane 3 of 8"), t128(&|l| (l & !7) | 3));
    assert_eq!(slot(&k, &mem, "ds_swizzle reverse 32"), t128(&|l| (l & 32) | (31 - (l & 31))));
    assert_eq!(slot(&k, &mem, "ds_bpermute lane+37 (cross-half address)"), t128(&|l| (l & 32) | ((l + 37) & 31)));
    assert_eq!(slot(&k, &mem, "ds_bpermute tid*4 offset:8"), t128(&|l| (l & 32) | ((l + 2) & 31)));
    assert_eq!(slot(&k, &mem, "ds_bpermute 63-lane"), t128(&|l| (l & 32) | ((63 - l) & 31)));
    assert_eq!(slot(&k, &mem, "v_permlane16 row reverse"), t128(&|l| (l & !15) | (15 - (l & 15))));
    assert_eq!(slot(&k, &mem, "v_permlanex16 identity"), t128(&|l| l ^ 16));
    assert_eq!(slot(&k, &mem, "dpp8 reverse 8"), t128(&|l| (l & !7) | (7 - (l & 7))));
    assert_eq!(slot(&k, &mem, "v_readlane 50"), per_lane(128, |t| val((t & !63) | 50)));
    assert_eq!(slot(&k, &mem, "v_readlane s41=45"), per_lane(128, |t| val((t & !63) | 45)));
    assert_eq!(slot(&k, &mem, "v_writelane lane 40"), per_lane(128, |t| if t % 64 == 40 { val(t & !63) } else { t * 4 }));
}

#[test]
fn ref_divergent_lane_reads_follow_exec() {
    let k = kernels::cross_lane_divergent(&kernels::DIV_PARTS);
    let mem = reference(&k, &k.variants[0]);
    let m = kernels::QUAD_EXEC;
    let on = |t: u32| m >> (t % 64) & 1 == 1;
    let first = m.trailing_zeros();
    assert_eq!(slot(&k, &mem, "quad exec: v_readfirstlane"), per_lane(128, |t| if on(t) { val((t & !63) | first) } else { SENTINEL }));
    assert_eq!(slot(&k, &mem, "quad exec: v_readlane of inactive lane 0"), per_lane(128, |t| if on(t) { val(t & !63) } else { SENTINEL }));
    let bp = per_lane(128, |t| {
        let l = t % 64;
        let s = (l & 32) | ((l ^ 4) & 31);
        match (on(t), m >> s & 1 == 1) {
            (false, _) => SENTINEL,
            (true, true) => val((t & !63) | s),
            (true, false) => 0,
        }
    });
    assert_eq!(slot(&k, &mem, "quad exec: ds_bpermute lane^4 (inactive sources read 0)"), bp);
}

#[test]
fn ref_inclusive_and_exclusive_scans_match_closed_forms() {
    let k = kernels::wave_scans();
    let mem = reference(&k, &k.variants[0]);
    for (name, m) in kernels::SCAN_EXECS {
        let on = |t: u32| m >> (t % 64) & 1 == 1;
        let below = |t: u32, incl: bool| (t & !63..=t).filter(move |&s| on(s) && (incl || s != t));
        let incl = per_lane(128, |t| if on(t) { below(t, true).fold(0u32, |a, s| a.wrapping_add(val(s))) } else { SENTINEL });
        let excl = per_lane(128, |t| if on(t) { below(t, false).fold(0u32, |a, s| a.wrapping_add(val(s))) } else { SENTINEL });
        let wave = |t: u32| (t & !63..(t & !63) + 64).filter(move |&s| on(s));
        let max = per_lane(128, |t| if on(t) { wave(t).map(val).max().unwrap() } else { SENTINEL });
        let total = per_lane(128, |t| if on(t) { wave(t).fold(0u32, |a, s| a.wrapping_add(val(s))) } else { SENTINEL });
        assert_eq!(slot(&k, &mem, &format!("{name} Add inclusive")), incl, "{name}");
        assert_eq!(slot(&k, &mem, &format!("{name} Add exclusive")), excl, "{name}");
        assert_eq!(slot(&k, &mem, &format!("{name} Add wave total")), total, "{name}");
        assert_eq!(slot(&k, &mem, &format!("{name} Add butterfly reduction")), total, "{name}");
        assert_eq!(slot(&k, &mem, &format!("{name} MaxU butterfly reduction")), max, "{name}");
        let ballot = |t: u32| (t & !63..(t & !63) + 64).filter(|&s| on(s) && val(s) & 0x100 != 0).fold(0u64, |b, s| b | 1 << (s % 64));
        let rank = per_lane(128, |t| if on(t) { (ballot(t) & ((1u64 << (t % 64)) - 1)).count_ones() } else { SENTINEL });
        assert_eq!(slot(&k, &mem, &format!("{name} ballot prefix count")), rank, "{name}");
    }
}

#[test]
fn ref_unaligned_smem_drops_the_low_two_address_bits() {
    for root in [kernels::UAV, kernels::CBV] {
        let k = kernels::s3_unaligned_smem(root, &kernels::S3_FORMS);
        let mem = reference(&k, &k.variants[0]);
        let input = |w: usize| vec![kernels::input_word(w); 64];
        assert_eq!(slot(&k, &mem, "s_buffer_load_dword offset 4k+1"), input(17));
        assert_eq!(slot(&k, &mem, "s_buffer_load_dword offset 4k+2"), input(33));
        assert_eq!(slot(&k, &mem, "s_buffer_load_dword offset 4k+3"), input(50));
        assert_eq!(slot(&k, &mem, "s_buffer_load_dwordx2 offset 4k+3"), input(70));
        assert_eq!(slot(&k, &mem, "s_buffer_load_dwordx2 offset 4k+3 [1]"), input(71));
        assert_eq!(slot(&k, &mem, "s_buffer_load_dword soffset 4k+2"), input(107));
        assert_eq!(slot(&k, &mem, "s_buffer_load_dword offset 4k + soffset 4k+3"), input(123));
        let k = kernels::s3_unaligned_smem(root, &kernels::S3_ROOT_POINTER_FORMS);
        let mem = reference(&k, &k.variants[0]);
        assert_eq!(slot(&k, &mem, "s_load_dword offset 4k+1"), input(17));
        assert_eq!(slot(&k, &mem, "s_load_dwordx2 offset 4k+3"), input(70));
        assert_eq!(slot(&k, &mem, "s_load_dwordx2 offset 4k+3 [1]"), input(71));
        assert_eq!(slot(&k, &mem, "s_load_dword base+5 offset 4k"), input(91));
        assert_eq!(slot(&k, &mem, "s_load_dword soffset 4k+2"), input(107));
    }
}

fn input_at(base: usize) -> Vec<u32> {
    per_lane(128, |t| kernels::input_word(base + t as usize))
}

#[test]
fn ref_wrapping_displacements_resolve_in_64_bits() {
    let forms: Vec<_> = kernels::S1_FORMS.iter().chain(&kernels::S1_NEGATIVE_VIEW_FORMS).copied().collect();
    let k = kernels::s1_wrapping_offsets(&forms);
    let mem = reference(&k, &k.variants[0]);
    assert_eq!(slot(&k, &mem, "buffer: P=+0x40, soffset=0x100, inst=0x6c0"), input_at(512));
    let input = |base: usize| per_lane(128, |t| kernels::input_word(base + t as usize));
    assert_eq!(slot(&k, &mem, "global: P=-0x10000000, voff=+0x10000050, inst=-16"), input(16));
    assert_eq!(slot(&k, &mem, "global: P=+0x100, inst=-0x100"), input(0));
    assert_eq!(slot(&k, &mem, "global: P=-0x40, voff=+0x80, inst=-0x20"), input(8));
    assert_eq!(slot(&k, &mem, "buffer: P=-0x200, voff=+0x100, soffset=0x80, inst=0x100"), input(32));
    assert_eq!(slot(&k, &mem, "buffer: P=-0x80000000, voff=+0x80000000, soffset=0x20, inst=0x20"), input(16));
    assert_eq!(slot(&k, &mem, "buffer: P=+0x40"), input(16));
}

#[test]
fn ref_lds_barrier_exchange_and_atomics() {
    let k = kernels::lds_exchange_atomics();
    let mem = reference(&k, &k.variants[0]);
    assert_eq!(slot(&k, &mem, "ds_read tid^32 (other half)"), per_lane(128, |t| val(t ^ 32)));
    assert_eq!(slot(&k, &mem, "ds_read tid^64 (other wave)"), per_lane(128, |t| val(t ^ 64)));
    let sum = |c: u32| (0..128).filter(|t| t & 7 == c).fold(0u32, |a, t| a.wrapping_add(val(t)));
    assert_eq!(slot(&k, &mem, "ds_add_rtn 0 after barrier: tid&7 counter sum"), per_lane(128, |t| sum(t & 7)));
    assert_eq!(slot(&k, &mem, "ds_read odd-lane counter (offset:32)"), vec![64; 128]);
}

#[test]
fn ref_mask_data_phi_takes_the_isa_path() {
    let k = kernels::mask_data_phi(kernels::MaskJoin::Phi, kernels::mask_data_variants());
    for (v, joined, taken) in [(0usize, !0u32 << 11, 0x1111_0001u32), (1, 0, 0x2222_0002), (2, 0, 0x2222_0002), (3, 0, 0x2222_0002), (4, 0x8000_0000, 0x1111_0001)] {
        let mem = reference(&k, &k.variants[v]);
        assert_eq!(slot(&k, &mem, "s_cmp_lg_u32/scc0: joined s8"), vec![joined; 128], "{}", k.variants[v].name);
        assert_eq!(slot(&k, &mem, "s_cmp_lg_u32/scc0: taken path"), vec![taken; 128], "{}", k.variants[v].name);
        assert_eq!(slot(&k, &mem, "s_cmp_eq_u32/scc1: taken path"), vec![taken; 128], "{}", k.variants[v].name);
        assert_eq!(slot(&k, &mem, "s_cmp_eq_u32/scc1: s8 + 3 as data"), vec![joined.wrapping_add(3); 128], "{}", k.variants[v].name);
    }
}

#[test]
fn ref_counted_reduction_early_out_and_sums() {
    for from_memory in [false, true] {
        let k = kernels::counted_reduction(from_memory);
        for v in &k.variants {
            let mem = reference(&k, v);
            let n = if from_memory { v.patches[0].1 } else { v.user[0] };
            let words = k.memory(v);
            let w = |i: usize| u32::from_le_bytes(words[4 * i..4 * i + 4].try_into().unwrap());
            let lane_sum = |t: u32| (0..n as usize).fold(0u32, |a, i| a.wrapping_add(w(i * 128 + t as usize)));
            let lane_max = |t: u32| (0..n as usize).map(|i| w(i * 128 + t as usize)).max().unwrap_or(0);
            assert_eq!(slot(&k, &mem, "per-lane sum over 0..count"), per_lane(128, lane_sum), "{}", v.name);
            assert_eq!(slot(&k, &mem, "per-lane max over 0..count"), per_lane(128, lane_max), "{}", v.name);
            let wave_sum = |t: u32| (t & !63..(t & !63) + 64).fold(0u32, |a, s| a.wrapping_add(lane_sum(s)));
            let wave_max = |t: u32| (t & !63..(t & !63) + 64).map(lane_max).max().unwrap();
            assert_eq!(slot(&k, &mem, "wave sum"), per_lane(128, |t| if n == 0 { 0 } else { wave_sum(t) }), "{}", v.name);
            assert_eq!(slot(&k, &mem, "wave max"), per_lane(128, |t| if n == 0 { 0 } else { wave_max(t) }), "{}", v.name);
            assert_eq!(slot(&k, &mem, "iterations"), vec![n; 128], "{}", v.name);
        }
    }
}

#[test]
fn ref_dead_latch_loops_exit_as_the_isa_says() {
    let k = kernels::dead_latch_loops();
    let first = reference(&k, &k.variants[0]);
    assert_eq!(slot(&k, &first, "constant exit: acc after load"), per_lane(128, |t| kernels::input_word(t as usize)));
    assert_eq!(slot(&k, &first, "runtime exit on first trip: xor of loaded word"), per_lane(128, |t| val(t) ^ kernels::input_word(t as usize + 16)));
    assert_eq!(slot(&k, &first, "runtime exit on first trip: counter"), vec![4; 128]);
    assert_eq!(slot(&k, &first, "scan until nonzero: acc"), vec![0x55; 128]);
    let fourth = reference(&k, &k.variants[1]);
    assert_eq!(slot(&k, &fourth, "scan until nonzero: acc"), vec![0x1234_5678; 128]);
    assert_eq!(slot(&k, &fourth, "scan until nonzero: bytes walked"), vec![16; 128]);
}

#[test]
fn ref_fails_closed_on_unknown_and_unspecified_forms() {
    let launch = Launch { threads: 64, user_sgprs: vec![0, 0, 0, 0, FAKE_BASE as u32, (FAKE_BASE >> 32) as u32], lds_bytes: 0, base: FAKE_BASE };
    let mut mem = vec![0u8; 4096];
    let unknown = [sop1(0x7f, 0, 0), sopp(S_ENDPGM, 0)];
    assert!(matches!(run(&unknown, &launch, &mut mem), Err(Fault::Decode { .. })));
    let mut a = Asm::new();
    a.exec_split(0x5555_5555_5555_5555);
    a.push(vop1(V_MOV_B32, 3, 0xe9));
    a.push(1 | (0x24_9249 << 8));
    let gray = a.finish();
    assert!(matches!(run(&gray, &launch, &mut mem), Err(Fault::GrayZone { .. })));
    let spin = [sopp(S_BRANCH, 0xffff)];
    assert_eq!(run(&spin, &launch, &mut mem), Err(Fault::Hang));
    let mut a = Asm::new();
    a.push2(global(GLOBAL_STORE_DWORD, 0, 0, 4, -4));
    let oob = a.finish();
    assert!(matches!(run(&oob, &launch, &mut mem), Err(Fault::Memory { .. })));
}

const TID4: u32 = 14;

fn kernel_patched(k: K, threads: u32, lds: u32, patches: Vec<(usize, u32)>) -> Kernel {
    k.kernel("selftest", threads, lds, vec![Variant { name: "patched".into(), user: [0; 4], patches }], vec![])
}

fn try_eval(k: &Kernel) -> Result<Vec<u8>, Fault> {
    let v = &k.variants[0];
    let mut mem = k.memory(v);
    let mut user = v.user.to_vec();
    user.extend([FAKE_BASE as u32, (FAKE_BASE >> 32) as u32, FAKE_BASE as u32, (FAKE_BASE >> 32) as u32]);
    let launch = Launch { threads: k.threads, user_sgprs: user, lds_bytes: k.lds_bytes, base: FAKE_BASE };
    run(&k.code, &launch, &mut mem)?;
    Ok(mem)
}

fn uni(k: &Kernel, mem: &[u8], name: &str) -> u32 {
    let s = slot(k, mem, name);
    assert!(s.iter().all(|&x| x == s[0]), "{name}: lanes disagree: {s:x?}");
    s[0]
}

#[derive(Clone, Copy)]
enum Out {
    V(u32),
    S(u32),
}

struct Case {
    name: String,
    setup: Vec<(u32, u32)>,
    code: Vec<u32>,
    outs: Vec<Out>,
}

#[derive(Default)]
struct Suite {
    cases: Vec<Case>,
    want: Vec<Vec<u32>>,
}

impl Suite {
    fn add(&mut self, name: &str, setup: &[(u32, u32)], code: Vec<u32>, outs: &[Out], want: &[u32]) {
        assert_eq!(outs.len(), want.len(), "{name}");
        self.cases.push(Case { name: name.into(), setup: setup.to_vec(), code, outs: outs.to_vec() });
        self.want.push(want.to_vec());
    }

    fn run(&self) -> Vec<Vec<u32>> {
        let mut k = K::new();
        for (i, c) in self.cases.iter().enumerate() {
            for &(r, x) in &c.setup {
                k.a.v_mov_lit(r, x);
            }
            k.a.code.extend_from_slice(&c.code);
            for (j, o) in c.outs.iter().enumerate() {
                let n = format!("{i}.{j} {}", c.name);
                match *o {
                    Out::V(r) => k.store(r, n),
                    Out::S(s) => k.store_s(s, n),
                }
            }
        }
        let k = build(k, 64, 0);
        let mem = eval(&k);
        let names = |i: usize, c: &Case| (0..c.outs.len()).map(|j| format!("{i}.{j} {}", c.name)).collect::<Vec<_>>();
        self.cases.iter().enumerate().map(|(i, c)| names(i, c).iter().map(|n| uni(&k, &mem, n)).collect()).collect()
    }

    fn check(&self) {
        for (c, (got, want)) in self.cases.iter().zip(self.run().iter().zip(&self.want)) {
            assert!(got == want, "{}: got {got:x?}, want {want:x?}", c.name);
        }
    }
}

fn mask96() -> u128 {
    (1u128 << 96) - 1
}

fn chain_words(t: u32, salt: u32) -> [u32; 3] {
    const EDGES: [u32; 6] = [0, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_fffe, 0xffff_ffff];
    let pick = |n: u32| if n % 3 == 0 { EDGES[(n / 3 % 6) as usize] } else { val(n.wrapping_add(salt)) };
    [pick(t * 3), pick(t * 5 + 1), pick(t * 7 + 2)]
}

fn chain_inputs() -> Vec<([u32; 3], [u32; 3])> {
    let mut lanes: Vec<_> = (0..64).map(|t| (chain_words(t, 0), chain_words(t, 1000))).collect();
    lanes[0] = ([u32::MAX; 3], [1, 0, 0]);
    lanes[1] = ([0; 3], [1, 0, 0]);
    lanes[2] = ([0x1234_5678, 0x9abc_def0, 7], [0x1234_5678, 0x9abc_def0, 7]);
    lanes[3] = ([u32::MAX, u32::MAX, 0], [u32::MAX, 0, 0]);
    lanes
}

const LEGACY_VIEW: u32 = 0x0002_7fac;
const SRC_SOFF: u32 = 12;
const END_BYTES: u64 = 8;

fn view(k: &mut K, s: u32, base: u64, records: u32, d3: u32) {
    k.a.s_mov_lit(s, base as u32);
    k.a.s_mov_lit(s + 1, (base >> 32) as u32);
    k.a.s_mov_lit(s + 2, records);
    k.a.s_mov_lit(s + 3, d3);
}

fn buf_load(k: &mut K, name: &str, srsrc: u32, voff: u32, soff: u32, inst: u32, offen: bool) {
    k.a.v_mov_lit(61, voff);
    k.a.s_mov_lit(SRC_SOFF, soff);
    k.a.push2(mubuf_load(60, 61, srsrc, SRC_SOFF, inst, offen));
    k.a.wait();
    k.store(60, name);
}

struct LoadCheck {
    name: &'static str,
    want: u32,
}

fn mubuf_kernel(mem_len: u64) -> (Kernel, Vec<LoadCheck>) {
    let (v64, big, disp, end, leg, leg64, st, atom, umax, noglc) = (8, 16, 20, 24, 28, 32, 36, 40, 44, 48);
    let mut k = K::new();
    view(&mut k, v64, FAKE_BASE, 64, VIEW_DWORD3_OOB3);
    view(&mut k, big, FAKE_BASE, 0xffff_fff0, VIEW_DWORD3_OOB3);
    view(&mut k, disp, FAKE_BASE.wrapping_sub(16), 0x1000, VIEW_DWORD3_OOB3);
    view(&mut k, end, FAKE_BASE.wrapping_add(mem_len).wrapping_sub(END_BYTES), 0x1000, VIEW_DWORD3_OOB3);
    view(&mut k, leg, FAKE_BASE, u32::MAX, LEGACY_VIEW);
    view(&mut k, leg64, FAKE_BASE, 64, LEGACY_VIEW);
    view(&mut k, st, FAKE_BASE + 800, 16, VIEW_DWORD3_OOB3);
    view(&mut k, atom, FAKE_BASE + 1600, 4, VIEW_DWORD3_OOB3);
    view(&mut k, umax, FAKE_BASE + 1608, 4, VIEW_DWORD3_OOB3);
    view(&mut k, noglc, FAKE_BASE + 1612, 4, VIEW_DWORD3_OOB3);
    let mut checks = Vec::new();
    let mut ld = |k: &mut K, name: &'static str, srsrc: u32, voff: u32, soff: u32, inst: u32, offen: bool, want: u32| {
        buf_load(k, name, srsrc, voff, soff, inst, offen);
        checks.push(LoadCheck { name, want });
    };
    let w = kernels::input_word;
    ld(&mut k, "mode3 soffset=48 voff=12 in bounds", v64, 12, 48, 0, true, w(15));
    ld(&mut k, "mode3 soffset=48 voff=16 past the 64 byte view", v64, 16, 48, 0, true, 0);
    ld(&mut k, "mode3 voff=-4 inst=4 reaches 2^32", big, 0xffff_fffc, 0, 4, true, 0);
    ld(&mut k, "mode3 voff=-0x20 soffset=0x20 reaches 2^32", big, 0xffff_ffe0, 0x20, 0, true, 0);
    ld(&mut k, "mode3 last input word", big, 4092, 0, 0, true, w(1023));
    ld(&mut k, "mode3 base-16 off=16 first word", disp, 0, 0, 16, false, w(0));
    ld(&mut k, "mode3 base-16 off=20 second word", disp, 0, 0, 20, false, w(1));
    ld(&mut k, "mode3 last memory word", end, 0, 0, 4, false, SENTINEL);
    ld(&mut k, "legacy records=MAX voff=16", leg, 16, 0, 0, true, w(4));
    ld(&mut k, "legacy unaligned voff=2 loads bytes 2..6", leg, 2, 0, 0, true, (w(0) >> 16) | (w(1) << 16));
    ld(&mut k, "legacy records=64 voff=60", leg64, 60, 0, 0, true, w(15));
    ld(&mut k, "legacy records=64 voff=64", leg64, 64, 0, 0, true, 0);
    k.a.push(vop2(V_AND_B32, 61, int(3), 1));
    k.a.push(vop2(V_LSHLREV_B32, 61, int(2), 61));
    k.a.push2(mubuf(BUFFER_STORE_DWORD, 8, 61, st, int(0), 0, true, false));
    for r in 0..4 {
        ld(&mut k, ["store lane class 0", "store lane class 1", "store lane class 2", "store lane class 3"][r], big, 0, 0, 800 + 4 * r as u32, false, val(60 + r as u32));
    }
    k.a.v_mov_lit(62, 0xaaaa_5555);
    k.a.v_mov_lit(61, 16);
    k.a.push2(mubuf(BUFFER_STORE_DWORD, 62, 61, st, int(0), 0, true, false));
    k.a.v_mov_lit(61, 0xffff_fffc);
    k.a.push2(mubuf(BUFFER_STORE_DWORD, 62, 61, st, int(0), 0, true, false));
    ld(&mut k, "store past the view is dropped", big, 0, 0, 816, false, w(204));
    ld(&mut k, "store at voff=-4 is dropped", big, 0, 0, 796, false, w(199));
    k.a.v_mov_lit(62, 1);
    k.a.push2(mubuf(BUFFER_ATOMIC_ADD, 62, 0, atom, int(0), 0, false, true));
    k.store(62, "atomic add old values");
    ld(&mut k, "atomic add final", big, 0, 0, 1600, false, w(400).wrapping_add(64));
    k.a.v_mov_lit(62, 1);
    k.a.push2(mubuf(BUFFER_ATOMIC_ADD, 62, 0, atom, int(0), 4, false, true));
    k.store(62, "atomic add past the view returns zero");
    ld(&mut k, "atomic add past the view is dropped", big, 0, 0, 1604, false, w(401));
    k.a.push(vop1(V_MOV_B32, 63, v(8)));
    k.a.push2(mubuf(BUFFER_ATOMIC_UMAX, 63, 0, umax, int(0), 0, false, true));
    k.store(63, "atomic umax old values");
    ld(&mut k, "atomic umax final", big, 0, 0, 1608, false, (0..64).map(val).fold(w(402), u32::max));
    k.a.v_mov_lit(70, 0xdead_beef);
    k.a.push2(mubuf(BUFFER_ATOMIC_UMAX, 70, 0, noglc, int(0), 0, false, false));
    k.store(70, "atomic umax without glc keeps vdata");
    ld(&mut k, "atomic umax without glc final", big, 0, 0, 1612, false, w(403).max(0xdead_beef));
    (kernel_patched(k, 64, 0, Vec::new()), checks)
}

#[test]
fn ref_mubuf_oob_select3_and_legacy() {
    let slots = mubuf_kernel(0).0.slots.len();
    let mem_len = ((kernels::IN_WORDS + slots * kernels::STRIDE) * 4) as u64;
    let (k, checks) = mubuf_kernel(mem_len);
    let mem = eval(&k);
    for c in &checks {
        assert_eq!(uni(&k, &mem, c.name), c.want, "{}", c.name);
    }
    let w = kernels::input_word;
    let umax_olds = per_lane(64, |t| (0..t).map(val).fold(w(402), u32::max));
    assert_eq!(slot(&k, &mem, "atomic add old values"), per_lane(64, |t| w(400).wrapping_add(t)));
    assert_eq!(slot(&k, &mem, "atomic add past the view returns zero"), vec![0; 64]);
    assert_eq!(slot(&k, &mem, "atomic umax old values"), umax_olds);
    assert_eq!(slot(&k, &mem, "atomic umax without glc keeps vdata"), vec![0xdead_beef; 64]);

    let attempt = |setup: &dyn Fn(&mut K)| {
        let mut k = K::new();
        setup(&mut k);
        try_eval(&kernel_patched(k, 64, 0, Vec::new()))
    };
    let gray = |setup: &dyn Fn(&mut K)| matches!(attempt(setup), Err(Fault::GrayZone { .. }));
    let unmapped = |base: u64, voff: u32, inst: u32| {
        attempt(&|k: &mut K| {
            view(k, 16, base, 0xffff_fff0, VIEW_DWORD3_OOB3);
            buf_load(k, "x", 16, voff, 0, inst, true);
        })
    };
    assert!(matches!(unmapped(FAKE_BASE.wrapping_sub(16), 0, 8), Err(Fault::Memory { .. })), "in-range base-16 off=8 below the memory");
    assert!(matches!(unmapped(FAKE_BASE, 0x0100_0000, 0), Err(Fault::Memory { .. })), "in-range voff=16 MiB past the memory");
    assert!(unmapped(FAKE_BASE, 0, 0).is_ok(), "in-range mapped control must run");
    let load = |base: u64, records: u32, d3: u32, voff: u32, soff: u32, inst: u32| {
        gray(&|k: &mut K| {
            view(k, 16, base, records, d3);
            buf_load(k, "x", 16, voff, soff, inst, true);
        })
    };
    assert!(!load(FAKE_BASE, 0x1000, VIEW_DWORD3_OOB3, 4, 4, 4), "aligned control must run");
    assert!(load(FAKE_BASE, 0x1000, VIEW_DWORD3_OOB3, 2, 0, 0), "unaligned voffset");
    assert!(load(FAKE_BASE, 0x1000, VIEW_DWORD3_OOB3, 0, 2, 0), "unaligned soffset");
    assert!(load(FAKE_BASE, 0x1000, VIEW_DWORD3_OOB3, 0, 0, 2), "unaligned instruction offset");
    assert!(load(FAKE_BASE + 2, 0x1000, VIEW_DWORD3_OOB3, 0, 0, 0), "unaligned base");
    assert!(load(FAKE_BASE, 0x1002, VIEW_DWORD3_OOB3, 0, 0, 0), "unaligned num_records");
    assert!(load(FAKE_BASE, 0x1000, (VIEW_DWORD3_OOB3 & !(3 << 28)) | (1 << 28), 0, 0, 0), "OOB_SELECT=1");
    assert!(load(FAKE_BASE, 0x1000, 0, 0, 0, 0), "empty dword 3");
    assert!(
        gray(&|k: &mut K| {
            view(k, 16, FAKE_BASE, 0x1000, VIEW_DWORD3_OOB3);
            let mut ins = mubuf_load(60, 61, 16, SRC_SOFF, 0, false);
            ins[1] |= 1 << 23;
            k.a.push2(ins);
        }),
        "MUBUF TFE"
    );
}

const A: u32 = 60;
const B: u32 = 61;
const C: u32 = 62;
const D: u32 = 70;
const DST: &[Out] = &[Out::V(D)];
const VCC_OUT: &[Out] = &[Out::S(VCC_LO)];
const POISON: (u32, u32) = (D, 0xdead_beef);

fn f(x: f32) -> u32 {
    x.to_bits()
}

fn v3(op: u32, n: usize, abs: u32, ng: u32, opsel: u32, omod: u32, clamp: bool) -> Vec<u32> {
    let srcs = [v(A), v(B), v(C)];
    let s = |i: usize| if i < n { srcs[i] } else { 0 };
    vop3_mod(op, D, s(0), s(1), s(2), abs, ng, opsel, omod, clamp).to_vec()
}

fn is_nan32(x: u32) -> bool {
    x & 0x7f80_0000 == 0x7f80_0000 && x & 0x7f_ffff != 0
}

fn f16_parts(h: u16) -> (i128, i32) {
    let (field, frac) = (i32::from((h >> 10) & 0x1f), i128::from(h & 0x3ff));
    let (m, e) = if field == 0 { (frac, -24) } else { (1024 + frac, field - 25) };
    (if h >> 15 == 1 { -m } else { m }, e)
}

fn round_scaled_to_f16(s: i128, scale: i32) -> u16 {
    if s == 0 {
        return 0;
    }
    let mag = s.unsigned_abs();
    let e = 127 - mag.leading_zeros() as i32 + scale;
    let shift = (if e >= -14 { e - 10 } else { -24 }) - scale;
    assert!(shift > 0);
    let (q, r, half) = (mag >> shift, mag & ((1u128 << shift) - 1), 1u128 << (shift - 1));
    let q = q + u128::from(r > half || (r == half && q & 1 == 1));
    let bits = if e >= -14 { (((e + 15) as u128) << 10) + (q - 1024) } else { q };
    let bits = bits.min(0x7c00) as u16;
    bits | if s < 0 { 0x8000 } else { 0 }
}

fn exact_fma16(a: u16, b: u16, c: u16) -> u16 {
    let ((ma, ea), (mb, eb), (mc, ec)) = (f16_parts(a), f16_parts(b), f16_parts(c));
    round_scaled_to_f16(((ma * mb) << (ea + eb + 48)) + (mc << (ec + 48)), -48)
}

fn f16_via_f32_fma(a: u16, b: u16, c: u16) -> u16 {
    let g = |h: u16| f16_to_f64(h) as f32;
    f64_to_f16_rne(f64::from(g(a).mul_add(g(b), g(c))))
}

#[test]
fn ref_binary16_helpers_round_trip_and_ties() {
    for h in 0..=u16::MAX {
        let x = f16_to_f64(h);
        let back = f64_to_f16_rne(x);
        if x.is_nan() {
            assert!(back & 0x7c00 == 0x7c00 && back & 0x3ff != 0, "{h:#06x}");
        } else {
            assert_eq!(back, h, "{h:#06x}");
        }
    }
    for h in 0..0x7bffu16 {
        let mid = (f16_to_f64(h) + f16_to_f64(h + 1)) / 2.0;
        let even = if h % 2 == 0 { h } else { h + 1 };
        assert_eq!(f64_to_f16_rne(mid), even, "tie above {h:#06x}");
        assert_eq!(f64_to_f16_rne(-mid), even | 0x8000, "negative tie above {h:#06x}");
        assert_eq!(f64_to_f16_rne(f64::from_bits(mid.to_bits() + 1)), h + 1, "just above the tie {h:#06x}");
        assert_eq!(f64_to_f16_rne(f64::from_bits(mid.to_bits() - 1)), h, "just below the tie {h:#06x}");
    }
    assert_eq!(f64_to_f16_rne(65520.0), 0x7c00);
    assert_eq!(f64_to_f16_rne(65519.99), 0x7bff);
    assert_eq!(f64_to_f16_rne(-1e10), 0xfc00);
    assert_eq!(f64_to_f16_rne(0.0), 0);
    assert_eq!(f64_to_f16_rne(-0.0), 0x8000);
    assert_eq!(f64_to_f16_rne(1e-10), 0);
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..200_000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let v = f64::from_bits(((0x3e0 + x % 60) << 52) | ((x >> 8) & ((1 << 52) - 1)));
        let h = f64_to_f16_rne(v);
        if v >= 65520.0 {
            assert_eq!(h, 0x7c00);
            continue;
        }
        let dist = |c: u16| (v - f16_to_f64(c)).abs();
        assert!(h < 0x7c00);
        for n in [h.wrapping_sub(1), h + 1].into_iter().filter(|&n| n < 0x7c00) {
            assert!(dist(h) < dist(n) || (dist(h) == dist(n) && h % 2 == 0), "{v:e}: {h:#06x} vs {n:#06x}");
        }
    }
}

#[test]
fn ref_float_f32_f16_mods_and_double_rounding() {
    let mut s = Suite::default();
    s.add("add abs0", &[(A, f(-1.5)), (B, f(0.25))], v3(V3_ADD_F32, 2, 0b001, 0, 0, 0, false), DST, &[f(1.75)]);
    s.add("add neg1", &[(A, f(1.0)), (B, f(0.25))], v3(V3_ADD_F32, 2, 0, 0b010, 0, 0, false), DST, &[f(0.75)]);
    s.add("abs then neg on one source", &[(A, f(-2.0)), (B, f(0.0))], v3(V3_ADD_F32, 2, 0b001, 0b001, 0, 0, false), DST, &[f(-2.0)]);
    s.add("sub abs both", &[(A, f(-3.0)), (B, f(-1.0))], v3(V3_SUB_F32, 2, 0b011, 0, 0, 0, false), DST, &[f(2.0)]);
    s.add("subrev neg0", &[(A, f(5.0)), (B, f(3.0))], v3(V3_SUBREV_F32, 2, 0, 0b001, 0, 0, false), DST, &[f(8.0)]);
    for (omod, want) in [(1, 3.0), (2, 6.0), (3, 0.75)] {
        s.add(&format!("mul omod {omod}"), &[(A, f(1.5)), (B, f(1.0))], v3(V3_MUL_F32, 2, 0, 0, 0, omod, false), DST, &[f(want)]);
    }
    s.add("clamp above one", &[(A, f(1.0)), (B, f(0.5))], v3(V3_ADD_F32, 2, 0, 0, 0, 0, true), DST, &[f(1.0)]);
    s.add("clamp below zero", &[(A, f(-1.0)), (B, f(0.25))], v3(V3_ADD_F32, 2, 0, 0, 0, 0, true), DST, &[f(0.0)]);
    s.add("omod 2x before clamp", &[(A, f(0.75)), (B, f(1.0))], v3(V3_MUL_F32, 2, 0, 0, 0, 1, true), DST, &[f(1.0)]);
    s.add("omod 0.5x before clamp", &[(A, f(1.5)), (B, f(1.0))], v3(V3_MUL_F32, 2, 0, 0, 0, 3, true), DST, &[f(0.75)]);
    let e32: [(u32, f32); 6] = [(V_ADD_F32, 0.75), (V_SUB_F32, 0.25), (V_SUBREV_F32, -0.25), (V_MUL_F32, 0.125), (V_MIN_F32, 0.25), (V_MAX_F32, 0.5)];
    for (op, want) in e32 {
        s.add(&format!("e32 op {op:#x}"), &[(A, f(0.5)), (B, f(0.25))], vec![vop2(op, D, v(A), B)], DST, &[f(want)]);
    }
    s.add("inline constant 1.0", &[(B, f(0.25))], vec![vop2(V_ADD_F32, D, INLINE_ONE_F, B)], DST, &[f(1.25)]);
    s.add("inline constant 4.0", &[(B, f(0.25))], vec![vop2(V_MUL_F32, D, INLINE_FOUR_F, B)], DST, &[f(1.0)]);
    s.add("inline constant -0.5", &[(B, f(0.25))], vec![vop2(V_ADD_F32, D, INLINE_NEG_HALF, B)], DST, &[f(-0.25)]);
    s.add("min +0 -0", &[(A, 0), (B, 0x8000_0000)], v3(V3_MIN_F32, 2, 0, 0, 0, 0, false), DST, &[0x8000_0000]);
    s.add("min -0 +0", &[(A, 0x8000_0000), (B, 0)], v3(V3_MIN_F32, 2, 0, 0, 0, 0, false), DST, &[0x8000_0000]);
    s.add("max +0 -0", &[(A, 0), (B, 0x8000_0000)], v3(V3_MAX_F32, 2, 0, 0, 0, 0, false), DST, &[0]);
    s.add("max -0 +0", &[(A, 0x8000_0000), (B, 0)], v3(V3_MAX_F32, 2, 0, 0, 0, 0, false), DST, &[0]);
    s.add("min nan 3", &[(A, 0x7fc0_0000), (B, f(3.0))], v3(V3_MIN_F32, 2, 0, 0, 0, 0, false), DST, &[f(3.0)]);
    s.add("max 2 nan", &[(A, f(2.0)), (B, 0x7fc0_0000)], v3(V3_MAX_F32, 2, 0, 0, 0, 0, false), DST, &[f(2.0)]);
    let nan = 0x7fc0_0000;
    let med: [([u32; 3], u32, u32); 9] = [
        ([f(1.0), f(5.0), f(3.0)], 0, f(3.0)),
        ([f(7.0), f(1.0), f(3.0)], 0, f(3.0)),
        ([nan, f(5.0), f(3.0)], 0, f(3.0)),
        ([f(5.0), nan, f(3.0)], 0, f(3.0)),
        ([f(-1.0), f(-5.0), f(-3.0)], 0b111, f(3.0)),
        ([nan, f(5.0), nan], 0, f(5.0)),
        ([f(5.0), nan, nan], 0, f(5.0)),
        ([nan, nan, f(5.0)], 0, f(5.0)),
        ([nan, f(5.0), f(2.0)], 0, f(2.0)),
    ];
    for (i, (x, abs, want)) in med.into_iter().enumerate() {
        s.add(&format!("med3 case {i}"), &[(A, x[0]), (B, x[1]), (C, x[2])], v3(V3_MED3_F32, 3, abs, 0, 0, 0, false), DST, &[want]);
    }
    s.add("fma single rounding", &[(A, 0x3f80_0001), (B, 0x3f80_0001), (C, 0xbf80_0002)], v3(V3_FMA_F32, 3, 0, 0, 0, 0, false), DST, &[0x2880_0000]);
    s.add("fma 2*3+1", &[(A, f(2.0)), (B, f(3.0)), (C, f(1.0))], v3(V3_FMA_F32, 3, 0, 0, 0, 0, false), DST, &[f(7.0)]);
    s.add("min3", &[(A, f(3.0)), (B, f(1.0)), (C, f(2.0))], v3(V3_MIN3_F32, 3, 0, 0, 0, 0, false), DST, &[f(1.0)]);
    s.add("max3", &[(A, f(3.0)), (B, f(1.0)), (C, f(2.0))], v3(V3_MAX3_F32, 3, 0, 0, 0, 0, false), DST, &[f(3.0)]);
    s.add("min3 with nan", &[(A, f(3.0)), (B, nan), (C, f(2.0))], v3(V3_MIN3_F32, 3, 0, 0, 0, 0, false), DST, &[f(2.0)]);
    s.add("max3 with nan", &[(A, nan), (B, f(1.0)), (C, f(2.0))], v3(V3_MAX3_F32, 3, 0, 0, 0, 0, false), DST, &[f(2.0)]);
    let unary: [(u32, f32, f32); 8] = [(V_FRACT_F32, -1.25, 0.75), (V_TRUNC_F32, -1.5, -1.0), (V_CEIL_F32, -1.5, -1.0), (V_RNDNE_F32, 2.5, 2.0), (V_RNDNE_F32, 3.5, 4.0), (V_RNDNE_F32, -0.5, -0.0), (V_FLOOR_F32, -1.5, -2.0), (V_FRACT_F32, 2.0, 0.0)];
    for (i, (op, x, want)) in unary.into_iter().enumerate() {
        s.add(&format!("vop1 float {i}"), &[(A, f(x))], vec![vop1(op, D, v(A))], DST, &[f(want)]);
    }
    s.add("fract of a tiny negative stays below one", &[(A, f(-1e-10))], vec![vop1(V_FRACT_F32, D, v(A))], DST, &[0x3f7f_ffff]);
    let floor_neg = vop3_mod(0x180 + V_FLOOR_F32, D, v(A), 0, 0, 0, 1, 0, 2, false).to_vec();
    s.add("vop3 floor with neg and omod", &[(A, f(1.5))], floor_neg, DST, &[f(-8.0)]);
    s.add("cvt_f32_i32", &[(A, -5i32 as u32)], vec![vop1(V_CVT_F32_I32, D, v(A))], DST, &[f(-5.0)]);
    s.add("cvt_f32_u32", &[(A, 0x8000_0000)], vec![vop1(V_CVT_F32_U32, D, v(A))], DST, &[f(2147483648.0)]);
    s.add("cvt_f32_i32 inline -3", &[], vec![vop1(V_CVT_F32_I32, D, neg(3))], DST, &[f(-3.0)]);
    let to_int: [(u32, u32, u32); 8] = [(V_CVT_I32_F32, nan, 0), (V_CVT_I32_F32, f(3.0e9), 0x7fff_ffff), (V_CVT_I32_F32, f(-3.0e9), 0x8000_0000), (V_CVT_I32_F32, f(-2.7), -2i32 as u32), (V_CVT_U32_F32, f(-1.0), 0), (V_CVT_U32_F32, f(5.0e9), u32::MAX), (V_CVT_U32_F32, f(3.9), 3), (V_CVT_U32_F32, nan, 0)];
    for (i, (op, x, want)) in to_int.into_iter().enumerate() {
        s.add(&format!("cvt to int {i}"), &[(A, x)], vec![vop1(op, D, v(A))], DST, &[want]);
    }
    s.add("cvt_i32_f32 inline -2.0", &[], vec![vop1(V_CVT_I32_F32, D, INLINE_NEG_TWO_F)], DST, &[-2i32 as u32]);
    s.add("cvt_u32_f32 inline 4.0", &[], vec![vop1(V_CVT_U32_F32, D, INLINE_FOUR_F)], DST, &[4]);
    let cmp: [(u32, u32, u32, bool); 12] = [
        (V_CMP_LT_F32, f(1.0), f(2.0), true),
        (V_CMP_LT_F32, f(2.0), f(1.0), false),
        (V_CMP_LT_F32, nan, f(1.0), false),
        (V_CMP_EQ_F32, f(1.0), f(1.0), true),
        (V_CMP_EQ_F32, nan, nan, false),
        (V_CMP_LE_F32, f(1.0), f(1.0), true),
        (V_CMP_GT_F32, f(2.0), f(1.0), true),
        (V_CMP_GT_F32, f(2.0), nan, false),
        (V_CMP_O_F32, nan, f(1.0), false),
        (V_CMP_O_F32, f(1.0), f(2.0), true),
        (V_CMP_U_F32, f(1.0), nan, true),
        (V_CMP_U_F32, f(1.0), f(2.0), false),
    ];
    for (i, (op, x, y, want)) in cmp.into_iter().enumerate() {
        s.add(&format!("cmp f32 {i}"), &[(A, x), (B, y)], vec![vopc(op, v(A), B)], VCC_OUT, &[if want { u32::MAX } else { 0 }]);
    }
    let abs_lt = |abs| vop3_mod(V_CMP_LT_F32, VCC_LO, v(A), v(B), 0, abs, 0, 0, 0, false).to_vec();
    s.add("vop3 cmp lt without abs", &[(A, f(-3.0)), (B, f(2.0))], abs_lt(0), VCC_OUT, &[u32::MAX]);
    s.add("vop3 cmp lt with abs0", &[(A, f(-3.0)), (B, f(2.0))], abs_lt(1), VCC_OUT, &[0]);
    let class32: [(u32, u32); 10] = [(0x7f80_0001, 0), (0x7fc0_0000, 1), (0xff80_0000, 2), (0xbf80_0000, 3), (0x8000_0001, 4), (0x8000_0000, 5), (0, 6), (1, 7), (0x3f80_0000, 8), (0x7f80_0000, 9)];
    for (x, bit) in class32 {
        s.add(&format!("class f32 bit {bit} hit"), &[(A, x), (B, 1 << bit)], vec![vopc(V_CMP_CLASS_F32, v(A), B)], VCC_OUT, &[u32::MAX]);
        s.add(&format!("class f32 bit {bit} miss"), &[(A, x), (B, 0x3ff & !(1 << bit))], vec![vopc(V_CMP_CLASS_F32, v(A), B)], VCC_OUT, &[0]);
        let x16 = [0x7c01, 0x7e00, 0xfc00, 0xbc00, 0x8001, 0x8000, 0, 1, 0x3c00, 0x7c00][bit as usize];
        s.add(&format!("class f16 bit {bit} hit"), &[(A, 0xabcd_0000 | x16), (B, 1 << bit)], vec![vopc(V_CMP_CLASS_F16, v(A), B)], VCC_OUT, &[u32::MAX]);
        s.add(&format!("class f16 bit {bit} miss"), &[(A, 0xabcd_0000 | x16), (B, 0x3ff & !(1 << bit))], vec![vopc(V_CMP_CLASS_F16, v(A), B)], VCC_OUT, &[0]);
    }
    let class_mod = |op, abs, ng, opsel| vop3_mod(op, VCC_LO, v(A), v(B), 0, abs, ng, opsel, 0, false).to_vec();
    s.add("class f32 neg turns +0 into -0", &[(A, 0), (B, 1 << 5)], class_mod(V_CMP_CLASS_F32, 0, 1, 0), VCC_OUT, &[u32::MAX]);
    s.add("class f16 abs turns -1 into +norm", &[(A, 0xbc00), (B, 1 << 8)], class_mod(V_CMP_CLASS_F16, 1, 0, 0), VCC_OUT, &[u32::MAX]);
    s.add("class f16 opsel picks the high half", &[(A, 0x3c00_0000), (B, 1 << 8)], class_mod(V_CMP_CLASS_F16, 0, 0, 1), VCC_OUT, &[u32::MAX]);
    s.add("class f16 low half is +0", &[(A, 0x3c00_0000), (B, 1 << 8)], class_mod(V_CMP_CLASS_F16, 0, 0, 0), VCC_OUT, &[0]);
    s.check();

    let mut n = Suite::default();
    n.add("min nan nan", &[(A, nan), (B, nan)], v3(V3_MIN_F32, 2, 0, 0, 0, 0, false), DST, &[0]);
    n.add("med3 three nans", &[(A, nan), (B, nan), (C, nan)], v3(V3_MED3_F32, 3, 0, 0, 0, 0, false), DST, &[0]);
    n.add("clamp nan", &[(A, nan), (B, f(0.0))], v3(V3_ADD_F32, 2, 0, 0, 0, 0, true), DST, &[0]);
    n.add("fract inf", &[(A, f(f32::INFINITY))], vec![vop1(V_FRACT_F32, D, v(A))], DST, &[0]);
    let got = n.run();
    assert!(is_nan32(got[0][0]) && is_nan32(got[1][0]) && is_nan32(got[3][0]), "{got:x?}");
    assert_eq!(got[2][0], 0, "clamp maps nan to +0");

    let h = |lo: u16, hi: u16| u32::from(lo) | (u32::from(hi) << 16);
    let mut s = Suite::default();
    let dst_lo = |x: u16| 0xdead_0000 | u32::from(x);
    let dst_hi = |x: u16| (u32::from(x) << 16) | 0xbeef;
    let (one, two, half_) = (0x3c00u16, 0x4000u16, 0x3800u16);
    let ab = [(A, h(one, 0x1111)), (B, h(two, 0x2222)), POISON];
    s.add("f16 add lo/lo into lo", &ab, v3(V3_ADD_F16, 2, 0, 0, 0, 0, false), DST, &[dst_lo(0x4200)]);
    s.add("f16 add lo/lo into hi", &ab, v3(V3_ADD_F16, 2, 0, 0, 0b1000, 0, false), DST, &[dst_hi(0x4200)]);
    let hi_src = [(A, h(one, 0x4400)), (B, h(0, 0xc000)), POISON];
    s.add("f16 add hi/hi into lo", &hi_src, v3(V3_ADD_F16, 2, 0, 0, 0b0011, 0, false), DST, &[dst_lo(0x4000)]);
    s.add("f16 add hi/hi into hi", &hi_src, v3(V3_ADD_F16, 2, 0, 0, 0b1011, 0, false), DST, &[dst_hi(0x4000)]);
    s.add("f16 add hi/lo", &hi_src, v3(V3_ADD_F16, 2, 0, 0, 0b0001, 0, false), DST, &[dst_lo(0x4400)]);
    s.add("f16 add lo/hi", &hi_src, v3(V3_ADD_F16, 2, 0, 0, 0b0010, 0, false), DST, &[dst_lo(0xbc00)]);
    let two_one = [(A, h(two, 0x7777)), (B, h(one, 0x7777)), POISON];
    s.add("f16 sub", &two_one, v3(V3_SUB_F16, 2, 0, 0, 0, 0, false), DST, &[dst_lo(0x3c00)]);
    s.add("f16 subrev", &two_one, v3(V3_SUBREV_F16, 2, 0, 0, 0, 0, false), DST, &[dst_lo(0xbc00)]);
    for omod in 1..4 {
        s.add(&format!("f16 mul ignores omod {omod}"), &[(A, two as u32), (B, two as u32), POISON], v3(V3_MUL_F16, 2, 0, 0, 0, omod, false), DST, &[dst_lo(0x4400)]);
    }
    let one_m2 = [(A, one as u32), (B, 0xc000), POISON];
    s.add("f16 min", &one_m2, v3(V3_MIN_F16, 2, 0, 0, 0, 0, false), DST, &[dst_lo(0xc000)]);
    s.add("f16 max", &one_m2, v3(V3_MAX_F16, 2, 0, 0, 0, 0, false), DST, &[dst_lo(0x3c00)]);
    let zeros = [(A, 0), (B, 0x8000), POISON];
    s.add("f16 min +0 -0", &zeros, v3(V3_MIN_F16, 2, 0, 0, 0, 0, false), DST, &[dst_lo(0x8000)]);
    s.add("f16 max +0 -0", &zeros, v3(V3_MAX_F16, 2, 0, 0, 0, 0, false), DST, &[dst_lo(0)]);
    s.add("f16 add clamp high", &[(A, half_ as u32), (B, 0x3a00), POISON], v3(V3_ADD_F16, 2, 0, 0, 0, 0, true), DST, &[dst_lo(0x3c00)]);
    s.add("f16 add clamp low", &[(A, 0xb800), (B, 0x3400), POISON], v3(V3_ADD_F16, 2, 0, 0, 0, 0, true), DST, &[dst_lo(0)]);
    s.add("f16 add abs0", &[(A, 0xbc00), (B, half_ as u32), POISON], v3(V3_ADD_F16, 2, 1, 0, 0, 0, false), DST, &[dst_lo(0x3e00)]);
    s.add("f16 add neg1", &[(A, one as u32), (B, half_ as u32), POISON], v3(V3_ADD_F16, 2, 0, 2, 0, 0, false), DST, &[dst_lo(0x3800)]);
    s.add("f16 e32 add inline 1.0", &[(B, h(two, 0x2222)), POISON], vec![vop2(V_ADD_F16, D, INLINE_ONE_F, B)], DST, &[dst_lo(0x4200)]);
    s.add("f16 e32 add inline integer 5", &[(B, 0), POISON], vec![vop2(V_ADD_F16, D, int(5), B)], DST, &[dst_lo(5)]);
    let rtz_in = f(f32::from_bits(0x3f80_1001));
    s.add("cvt_f16_f32 rne into lo", &[(A, rtz_in), POISON], v3(V3_CVT_F16_F32, 1, 0, 0, 0, 0, false), DST, &[dst_lo(0x3c01)]);
    s.add("cvt_f16_f32 rne into hi", &[(A, rtz_in), POISON], v3(V3_CVT_F16_F32, 1, 0, 0, 0b1000, 0, false), DST, &[dst_hi(0x3c01)]);
    s.add("cvt_f16_f32 e32 preserves the high half", &[(A, rtz_in), POISON], vec![vop1(V_CVT_F16_F32, D, v(A))], DST, &[dst_lo(0x3c01)]);
    s.add("cvt_f32_f16 normal", &[(A, 0x3c01)], vec![vop1(V_CVT_F32_F16, D, v(A))], DST, &[0x3f80_2000]);
    s.add("cvt_f32_f16 subnormal", &[(A, 1)], vec![vop1(V_CVT_F32_F16, D, v(A))], DST, &[0x3380_0000]);
    s.add("cvt_f32_f16 opsel high", &[(A, 0x3c01_0000)], v3(V3_CVT_F32_F16, 1, 0, 0, 1, 0, false), DST, &[0x3f80_2000]);
    s.add("pkrtz truncates toward zero", &[(A, rtz_in), (B, rtz_in ^ 0x8000_0000)], vec![vop2(V_CVT_PKRTZ_F16_F32, D, v(A), B)], DST, &[0xbc00_3c00]);
    s.add("pkrtz saturates finite overflow", &[(A, f(70000.0)), (B, f(f32::NEG_INFINITY))], vec![vop2(V_CVT_PKRTZ_F16_F32, D, v(A), B)], DST, &[0xfc00_7bff]);
    let pk = [(A, 0x1234_5678), (B, 0x9abc_def0)];
    for (opsel, want) in [(0, 0xdef0_5678), (1, 0xdef0_1234), (2, 0x9abc_5678), (3, 0x9abc_1234)] {
        s.add(&format!("pack_b32_f16 opsel {opsel}"), &pk, v3(V3_PACK_B32_F16, 2, 0, 0, opsel, 0, false), DST, &[want]);
    }
    let fma_in: [(u16, u16, u16); 2] = [(0x3c01, 0x3bff, 0x0009), (0x3c06, 0x3bf7, 0x01af)];
    for (i, (a, b, c)) in fma_in.into_iter().enumerate() {
        let exact = exact_fma16(a, b, c);
        assert_ne!(f16_via_f32_fma(a, b, c), exact, "triple {i} must separate single from double rounding");
        let setup = [(A, h(a, 0xffff)), (B, h(b, 0xffff)), (C, h(c, 0xffff)), POISON];
        s.add(&format!("f16 fma exact triple {i}"), &setup, v3(V3_FMA_F16, 3, 0, 0, 0, 0, false), DST, &[dst_lo(exact)]);
        s.add(&format!("f16 fma exact triple {i} into hi"), &setup, v3(V3_FMA_F16, 3, 0, 0, 0b1000, 0, false), DST, &[dst_hi(exact)]);
        s.add(&format!("f16 fma exact triple {i} negated"), &setup, v3(V3_FMA_F16, 3, 0, 0b101, 0, 0, false), DST, &[dst_lo(exact_fma16(a ^ 0x8000, b, c ^ 0x8000))]);
    }
    assert_eq!(exact_fma16(0x3c01, 0x3bff, 0x0009), 0x3c01);
    assert_eq!(f16_via_f32_fma(0x3c01, 0x3bff, 0x0009), 0x3c00);
    assert_eq!(exact_fma16(0x3c06, 0x3bf7, 0x01af), 0x3c01);
    assert_eq!(f16_via_f32_fma(0x3c06, 0x3bf7, 0x01af), 0x3c02);
    s.check();

    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut triples = vec![(0x3c01u16, 0x3bffu16, 0x0009u16), (0x3c06, 0x3bf7, 0x01af)];
    while triples.len() < 16 * 64 {
        let mut pick = |lo: u64, hi: u64| {
            let r = rnd();
            ((r >> 15 & 1) << 15 | (lo + r % (hi - lo)) << 10 | (r >> 20 & 0x3ff)) as u16
        };
        triples.push((pick(4, 24), pick(4, 24), pick(0, 28)));
    }
    let variants: Vec<Variant> = triples
        .chunks(64)
        .enumerate()
        .map(|(i, chunk)| {
            let patches = chunk.iter().enumerate().flat_map(|(t, &(a, b, c))| [(512 + t, u32::from(a)), (576 + t, u32::from(b)), (640 + t, u32::from(c))]).collect();
            Variant { name: format!("random fma {i}"), user: [0; 4], patches }
        })
        .collect();
    let mut k = K::new();
    for (g, r) in [A, B, C].into_iter().enumerate() {
        k.a.lit(vop2(V_ADD_NC_U32, 63, LITERAL, TID4), 2048 + g as u32 * 256);
        k.a.push2(global(GLOBAL_LOAD_DWORD, r, 63, kernels::UAV, 0));
    }
    k.a.wait();
    k.a.v_mov_lit(D, 0);
    k.a.push2(vop3_mod(V3_FMA_F16, D, v(A), v(B), v(C), 0, 0, 0, 0, false));
    k.store(D, "fma f16");
    let k = k.kernel("selftest", 64, 0, variants, vec![]);
    for (i, v_) in k.variants.iter().enumerate() {
        let mem = reference(&k, v_);
        let got = slot(&k, &mem, "fma f16");
        for (t, &(a, b, c)) in triples[i * 64..(i + 1) * 64].iter().enumerate() {
            let want = exact_fma16(a, b, c);
            let ok = got[t] >> 16 == 0 && (got[t] as u16 == want || (want & 0x7fff == 0 && got[t] & 0x7fff == 0));
            assert!(ok, "fma_f16({a:#06x}, {b:#06x}, {c:#06x}) = {:#x}, exact {want:#06x}", got[t]);
        }
    }
}

fn smov(s: u32, x: u32) -> Vec<u32> {
    vec![sop1(S_MOV_B32, s, LITERAL), x]
}

fn smov64(s: u32, x: u64) -> Vec<u32> {
    [smov(s, x as u32), smov(s + 1, (x >> 32) as u32)].concat()
}

fn bit_reverse(x: u32) -> u32 {
    (0..32).fold(0, |acc, i| acc | ((x >> i & 1) << (31 - i)))
}

fn field_mask(off: u32, width: u32) -> u32 {
    (0..32).filter(|&b| b >= off && b < off + width).fold(0, |m, b| m | 1 << b)
}

fn field_unsigned(x: u32, off: u32, width: u32) -> u32 {
    ((u64::from(x) >> off) & ((1u64 << width.min(32)) - 1)) as u32
}

fn field_signed(x: u32, off: u32, width: u32) -> u32 {
    if width == 0 {
        return 0;
    }
    let width = width.min(32);
    let field = ((i64::from(x as i32) >> off) & ((1i64 << width) - 1)) << (64 - width);
    (field >> (64 - width)) as u32
}

#[test]
fn ref_bitfield_and_64bit_shifts() {
    let mut s = Suite::default();
    let xs = [0xdead_beefu32, 0x0000_0080, 0x7fff_ffff, 0x8000_0000, 0];
    let fields: [(u32, u32); 7] = [(4, 8), (0, 0), (28, 8), (0, 31), (31, 31), (24, 8), (16, 15)];
    for x in xs {
        for (off, w) in fields {
            let setup = [(A, x), (B, off | 0x40), (C, w | 0x20)];
            let u = field_unsigned(x, off, w);
            s.add(&format!("v_bfe_u32 {x:#x} off {off} w {w}"), &setup, vec_of(vop3(V3_BFE_U32, D, v(A), v(B), v(C))), DST, &[u]);
            let i = field_signed(x, off, w);
            s.add(&format!("v_bfe_i32 {x:#x} off {off} w {w}"), &setup, vec_of(vop3(V3_BFE_I32, D, v(A), v(B), v(C))), DST, &[i]);
        }
    }
    s.add("v_bfi_b32", &[(A, 0xff00_ff00), (B, 0x1234_5678), (C, 0xabcd_ef01)], vec_of(vop3(V3_BFI_B32, D, v(A), v(B), v(C))), DST, &[0x12cd_5601]);
    for (n, (width, off)) in [(5u32, 3u32), (0, 9), (32, 4), (31, 0), (16, 48), (31, 1)].into_iter().enumerate() {
        let want = field_mask(off & 31, width & 31);
        s.add(&format!("v_bfm_b32 case {n}"), &[(A, width), (B, off)], vec_of(vop3(V3_BFM_B32, D, v(A), v(B), 0)), DST, &[want]);
    }
    s.add("v_bfrev_b32", &[(A, 0x1234_5678)], vec![vop1(V_BFREV_B32, D, v(A))], DST, &[bit_reverse(0x1234_5678)]);
    s.add("v_not_b32", &[(A, 0x1234_5678)], vec![vop1(V_NOT_B32, D, v(A))], DST, &[0xedcb_a987]);
    s.add("v_bcnt_u32_b32", &[(A, 0xf0f0_f0f0), (B, 7)], vec_of(vop3(V3_BCNT_U32_B32, D, v(A), v(B), 0)), DST, &[23]);
    s.add("v_bcnt_u32_b32 wraps", &[(A, u32::MAX), (B, u32::MAX)], vec_of(vop3(V3_BCNT_U32_B32, D, v(A), v(B), 0)), DST, &[31]);
    let wide = (0x1122_3344u64 << 32) | 0x5566_7788;
    for sh in [0u32, 5, 8, 31, 32 + 3] {
        let want = (wide >> (sh & 31)) as u32;
        s.add(&format!("v_alignbit_b32 sh {sh}"), &[(A, 0x1122_3344), (B, 0x5566_7788), (C, sh)], vec_of(vop3(V3_ALIGNBIT_B32, D, v(A), v(B), v(C))), DST, &[want]);
    }
    for sh in [0u32, 1, 2, 3, 4 + 1] {
        let want = (wide >> (8 * (sh & 3))) as u32;
        s.add(&format!("v_alignbyte_b32 sh {sh}"), &[(A, 0x1122_3344), (B, 0x5566_7788), (C, sh)], vec_of(vop3(V3_ALIGNBYTE_B32, D, v(A), v(B), v(C))), DST, &[want]);
    }
    for (x, ffbh_u, ffbh_i, ffbl) in [(0u32, u32::MAX, u32::MAX, u32::MAX), (1, 31, 31, 0), (0xffff_ffff, 0, u32::MAX, 0), (0x8000_0000, 0, 1, 31), (0x7fff_ffff, 1, 1, 0), (0x0001_0000, 15, 15, 16), (0xffff_fffe, 0, 31, 1), (0x80, 24, 24, 7)] {
        s.add(&format!("v_ffbh_u32 {x:#x}"), &[(A, x)], vec![vop1(V_FFBH_U32, D, v(A))], DST, &[ffbh_u]);
        s.add(&format!("v_ffbh_i32 {x:#x}"), &[(A, x)], vec![vop1(V_FFBH_I32, D, v(A))], DST, &[ffbh_i]);
        s.add(&format!("v_ffbl_b32 {x:#x}"), &[(A, x)], vec![vop1(V_FFBL_B32, D, v(A))], DST, &[ffbl]);
    }
    let pair = [(A, 0xffff_ffff), (B, 1)];
    s.add("v_min_i32", &pair, vec![vop2(V_MIN_I32, D, v(A), B)], DST, &[0xffff_ffff]);
    s.add("v_max_i32", &pair, vec![vop2(V_MAX_I32, D, v(A), B)], DST, &[1]);
    s.add("v_min_u32", &pair, vec![vop2(V_MIN_U32, D, v(A), B)], DST, &[1]);
    s.add("v_min_i32 via vop3", &pair, vec_of(vop3(0x100 + V_MIN_I32, D, v(A), v(B), 0)), DST, &[0xffff_ffff]);
    s.add("v_or_b32", &[(A, 0xf0f0_0000), (B, 0x0000_ff0f)], vec![vop2(V_OR_B32, D, v(A), B)], DST, &[0xf0f0_ff0f]);
    for (sh, want) in [(0u32, 0x8000_0000u32), (1, 0xc000_0000), (31, 0xffff_ffff), (33, 0xc000_0000)] {
        s.add(&format!("v_ashrrev_i32 {sh}"), &[(A, sh), (B, 0x8000_0000)], vec![vop2(V_ASHRREV_I32, D, v(A), B)], DST, &[want]);
    }
    s.add("v_subrev_nc_u32", &[(A, 3), (B, 10)], vec![vop2(V_SUBREV_NC_U32, D, v(A), B)], DST, &[7]);
    s.add("v_subrev_nc_u32 wraps", &[(A, 10), (B, 3)], vec![vop2(V_SUBREV_NC_U32, D, v(A), B)], DST, &[0xffff_fff9]);
    let x64 = 0x8000_0001_dead_beefu64;
    let both = &[Out::V(D), Out::V(D + 1)];
    for sh in [0u32, 31, 32, 63, 64] {
        let setup = [(A, sh), (62, x64 as u32), (63, (x64 >> 32) as u32)];
        let words = |r: u64| [r as u32, (r >> 32) as u32];
        s.add(&format!("v_lshlrev_b64 {sh}"), &setup, vec_of(vop3(V3_LSHLREV_B64, D, v(A), v(62), 0)), both, &words(x64 << (sh & 63)));
        s.add(&format!("v_lshrrev_b64 {sh}"), &setup, vec_of(vop3(V3_LSHRREV_B64, D, v(A), v(62), 0)), both, &words(x64 >> (sh & 63)));
        s.add(&format!("v_ashrrev_i64 {sh}"), &setup, vec_of(vop3(V3_ASHRREV_I64, D, v(A), v(62), 0)), both, &words(((x64 as i64) >> (sh & 63)) as u64));
    }
    s.add("v_lshlrev_b64 with an inline shift and an sgpr pair", &[], [smov64(40, x64), vec_of(vop3(V3_LSHLREV_B64, D, int(4), 40, 0))].concat(), both, &[(x64 << 4) as u32, ((x64 << 4) >> 32) as u32]);
    let cmp: [(u32, u32, u32, bool); 6] = [(V_CMP_EQ_U32, 7, 7, true), (V_CMP_EQ_U32, 7, 8, false), (V_CMP_LE_U32, 7, 7, true), (V_CMP_LE_U32, 8, 7, false), (V_CMP_GE_U32, 7, 7, true), (V_CMP_GE_U32, 7, 8, false)];
    for (i, (op, a, b, want)) in cmp.into_iter().enumerate() {
        s.add(&format!("v_cmp u32 {i}"), &[(A, a), (B, b)], vec![vopc(op, v(A), B)], VCC_OUT, &[if want { u32::MAX } else { 0 }]);
    }
    let sbin: [(u32, u32, u32, bool); 8] = [(S_AND_B32, 0xf0f0_f0f0, 0x0ff0_0ff0, true), (S_OR_B32, 0xf0f0_0000, 0x0000_f0f0, true), (S_XOR_B32, 0xffff_0000, 0xffff_0000, true), (S_LSHL_B32, 0x8000_0001, 33, true), (S_LSHR_B32, 0x8000_0001, 33, true), (S_ASHR_I32, 0x8000_0000, 31, true), (S_ASHR_I32, 0x8000_0000, 33, true), (S_AND_B32, 0xf, 0xf0, false)];
    for (i, (op, a, b, _)) in sbin.into_iter().enumerate() {
        let want = match op {
            S_AND_B32 => a & b,
            S_OR_B32 => a | b,
            S_XOR_B32 => a ^ b,
            S_LSHL_B32 => a << (b & 31),
            S_LSHR_B32 => a >> (b & 31),
            _ => ((a as i32) >> (b & 31)) as u32,
        };
        let code = [smov(32, a), smov(34, b), vec![sop2(op, 30, 32, 34), sop2(0x0a, 36, int(1), int(0))]].concat();
        s.add(&format!("scalar binary {i}"), &[], code, &[Out::S(30), Out::S(36)], &[want, u32::from(want != 0)]);
    }
    let sbin64: [(u32, u64, u64); 4] = [(S_AND_B64, 0xf0f0_f0f0_0000_ffff, 0x0ff0_0ff0_0000_0f0f), (S_OR_B64, 0xf000_0000_0000_0000, 0x0000_0000_0000_000f), (S_XOR_B64, 0x1234_5678_9abc_def0, 0x1234_5678_9abc_def0), (S_ANDN2_B64, 0xffff_ffff_ffff_ffff, 0x00ff_ff00_0f0f_0f0f)];
    for (i, (op, a, b)) in sbin64.into_iter().enumerate() {
        let want = match op {
            S_AND_B64 => a & b,
            S_OR_B64 => a | b,
            S_XOR_B64 => a ^ b,
            _ => a & !b,
        };
        let code = [smov64(32, a), smov64(34, b), vec![sop2(op, 30, 32, 34), sop2(0x0a, 36, int(1), int(0))]].concat();
        s.add(&format!("scalar binary 64 {i}"), &[], code, &[Out::S(30), Out::S(31), Out::S(36)], &[want as u32, (want >> 32) as u32, u32::from(want != 0)]);
    }
    for (i, (x, off, w)) in [(0xdead_beefu32, 4u32, 8u32), (0xdead_beef, 4, 0), (0xdead_beef, 4, 40), (0xdead_beef, 31, 127), (0x80, 0, 8), (0x7f, 0, 8), (0xdead_beef, 28, 8)].into_iter().enumerate() {
        let ctl = off | (w << 16);
        let code = |op| [smov(32, x), smov(34, ctl), vec![sop2(op, 30, 32, 34), sop2(0x0a, 36, int(1), int(0))]].concat();
        let (u, si) = (field_unsigned(x, off, w), field_signed(x, off, w));
        s.add(&format!("s_bfe_u32 {i}"), &[], code(S_BFE_U32), &[Out::S(30), Out::S(36)], &[u, u32::from(u != 0)]);
        s.add(&format!("s_bfe_i32 {i}"), &[], code(S_BFE_I32), &[Out::S(30), Out::S(36)], &[si, u32::from(si != 0)]);
    }
    for (i, (width, off)) in [(5u32, 3u32), (0, 9), (32, 4), (31, 0), (31, 1), (16, 48)].into_iter().enumerate() {
        let code = [smov(32, width), smov(34, off), vec![sop2(S_BFM_B32, 30, 32, 34)]].concat();
        s.add(&format!("s_bfm_b32 {i}"), &[], code, &[Out::S(30)], &[field_mask(off & 31, width & 31)]);
    }
    for (i, x) in [0x0000_0100_0020_0001u64, 0, 0xffff_ffff_ffff_ffff, 0x8000_0000_0000_0008].into_iter().enumerate() {
        let want = (0..16).filter(|n| x >> (4 * n) & 0xf != 0).fold(0u64, |m, n| m | 0xf << (4 * n));
        let code = [smov64(32, x), vec![sop1(S_WQM_B64, 30, 32), sop2(0x0a, 36, int(1), int(0))]].concat();
        s.add(&format!("s_wqm_b64 {i}"), &[], code, &[Out::S(30), Out::S(31), Out::S(36)], &[want as u32, (want >> 32) as u32, u32::from(want != 0)]);
    }
    s.check();
}

fn vec_of(w: [u32; 2]) -> Vec<u32> {
    w.to_vec()
}

#[test]
fn ref_scalar_saveexec_and_cmpx_write_exec() {
    const PART: u64 = 0xf0f0_0ff0_ff00_0f0f;
    let mut k = K::new();
    let mask_of = |f: &dyn Fn(u32) -> bool| (0..64u32).filter(|&l| f(l)).fold(0u64, |m, l| m | 1 << l);
    let cmpx: [(u32, u32, fn(u32, u32) -> bool); 4] = [(V_CMPX_LT_U32, 10, |a, l| a < l), (V_CMPX_EQ_U32, 5, |a, l| a == l), (V_CMPX_GT_U32, 40, |a, l| a > l), (V_CMPX_GE_U32, 40, |a, l| a >= l)];
    let mut wants: Vec<(String, u32)> = Vec::new();
    for (i, (op, a, f)) in cmpx.into_iter().enumerate() {
        let m = mask_of(&|l| f(a, l));
        for vop3_form in [false, true] {
            let tag = format!("cmpx {i} vop3 {vop3_form}");
            k.full_exec();
            k.a.push(sop1(S_MOV_B64, VCC_LO, int(0)));
            k.a.s_mov_lit(40, 0x1234_5678);
            if vop3_form {
                k.a.push2(vop3(op, 40, int(a), v(1), 0));
            } else {
                k.a.push(vopc(op, int(a), 1));
            }
            k.a.push(sop1(S_MOV_B64, 32, EXEC_LO));
            k.a.push(sop1(S_MOV_B32, 34, VCC_LO));
            k.full_exec();
            for (s, name, want) in [(32, "exec lo", m as u32), (33, "exec hi", (m >> 32) as u32), (34, "vcc lo", 0), (40, "sdst", 0x1234_5678)] {
                k.store_s(s, format!("{tag} {name}"));
                wants.push((format!("{tag} {name}"), if name == "sdst" && !vop3_form { 0x1234_5678 } else { want }));
            }
        }
    }
    let live_cmp: [(u32, u32, fn(u32, u32) -> bool); 3] = [(V_CMP_EQ_U32, 5, |a, l| a == l), (V_CMP_LE_U32, 5, |a, l| a <= l), (V_CMP_GE_U32, 5, |a, l| a >= l)];
    for (i, (op, a, f)) in live_cmp.into_iter().enumerate() {
        k.a.exec_split(PART);
        k.a.push(vopc(op, int(a), 1));
        k.a.push(sop1(S_MOV_B64, 32, VCC_LO));
        k.full_exec();
        let m = mask_of(&|l| f(a, l)) & PART;
        k.store_s(32, format!("vopc {i} vcc lo"));
        k.store_s(33, format!("vopc {i} vcc hi"));
        wants.push((format!("vopc {i} vcc lo"), m as u32));
        wants.push((format!("vopc {i} vcc hi"), (m >> 32) as u32));
    }
    let saves: [(u64, u64); 2] = [(0x00ff_00ff_00ff_00ff, 0x0ff0_0ff0_0ff0_0ff0), (0x1234_5678_9abc_def0, 0x1234_5678_9abc_def0)];
    for (i, (old, src)) in saves.into_iter().enumerate() {
        k.a.exec_split(old);
        k.a.s_mov_lit(32, src as u32);
        k.a.s_mov_lit(33, (src >> 32) as u32);
        k.a.push(sop1(S_ANDN2_SAVEEXEC_B64, 30, 32));
        k.a.push(sop2(0x0a, 36, int(1), int(0)));
        k.a.push(sop1(S_MOV_B64, 34, EXEC_LO));
        k.full_exec();
        let new = src & !old;
        for (s, name, want) in [(30, "saved lo", old as u32), (31, "saved hi", (old >> 32) as u32), (34, "exec lo", new as u32), (35, "exec hi", (new >> 32) as u32), (36, "scc", u32::from(new != 0))] {
            k.store_s(s, format!("saveexec {i} {name}"));
            wants.push((format!("saveexec {i} {name}"), want));
        }
    }
    let k = build(k, 64, 0);
    let mem = eval(&k);
    for (name, want) in wants {
        assert_eq!(uni(&k, &mem, &name), want, "{name}");
    }
}

#[test]
fn ref_ds_atomics_and_oob() {
    let ops: [(u32, AtomicKind, &str); 10] = [
        (DS_SUB_RTN_U32, AtomicKind::Sub, "sub"),
        (DS_MIN_RTN_I32, AtomicKind::MinI, "min_i"),
        (DS_MAX_RTN_I32, AtomicKind::MaxI, "max_i"),
        (DS_MIN_RTN_U32, AtomicKind::MinU, "min_u"),
        (DS_MAX_RTN_U32, AtomicKind::MaxU, "max_u"),
        (DS_AND_RTN_B32, AtomicKind::And, "and"),
        (DS_OR_RTN_B32, AtomicKind::Or, "or"),
        (DS_XOR_RTN_B32, AtomicKind::Xor, "xor"),
        (DS_WRXCHG_RTN_B32, AtomicKind::WrXchg, "wrxchg"),
        (DS_CMPST_RTN_B32, AtomicKind::CmpSt, "cmpst"),
    ];
    let d0: Vec<u32> = (0..64).map(|t| val(t).rotate_left(t % 13)).collect();
    let mut d1: Vec<u32> = (0..64).map(|t| val(t + 1000)).collect();
    d1[0] = d0[5];
    let patches: Vec<(usize, u32)> = (0..64).flat_map(|t| [(600 + t, d0[t]), (700 + t, d1[t])]).collect();
    const MAGIC: u32 = 0x600d_cafe;
    let init_of = |kind: AtomicKind| if kind == AtomicKind::CmpSt { d0[0] } else { 0x9234_5678 };
    let mut k = K::new();
    for (opc, kind, name) in ops {
        k.a.v_mov_lit(61, 0);
        k.a.v_mov_lit(60, init_of(kind));
        k.a.push2(ds(DS_WRITE_B32, 0, 61, 60, 0));
        k.a.lit(vop2(V_ADD_NC_U32, 62, LITERAL, TID4), 2400);
        k.a.push2(global(GLOBAL_LOAD_DWORD, 63, 62, kernels::UAV, 0));
        k.a.lit(vop2(V_ADD_NC_U32, 62, LITERAL, TID4), 2800);
        k.a.push2(global(GLOBAL_LOAD_DWORD, 64, 62, kernels::UAV, 0));
        k.a.wait();
        k.a.push2(ds2(opc, 65, 61, 63, 64, 0));
        k.a.wait();
        k.a.push2(ds(DS_READ_B32, 66, 61, 0, 0));
        k.a.wait();
        k.store(65, format!("{name} old"));
        k.store(66, format!("{name} final"));
    }
    k.a.v_mov_lit(60, MAGIC);
    k.a.v_mov_lit(61, 1020);
    k.a.push2(ds(DS_WRITE_B32, 0, 61, 60, 0));
    k.a.wait();
    k.a.v_mov_lit(61, 1024);
    for (opc, _, name) in ops {
        k.a.v_mov_lit(65, 0xdead_beef);
        k.a.push2(ds2(opc, 65, 61, 63, 64, 0));
        k.a.wait();
        k.store(65, format!("{name} oob"));
    }
    k.a.v_mov_lit(61, 1020);
    k.a.push2(ds(DS_READ_B32, 66, 61, 0, 0));
    k.a.wait();
    k.store(66, "guard word");
    let k = kernel_patched(k, 64, kernels::LDS_BYTES, patches);
    let mem = eval(&k);
    for (_, kind, name) in ops {
        let step = |old: u32, a: u32, b: u32| match kind {
            AtomicKind::Sub => old.wrapping_sub(a),
            AtomicKind::MinI => (old as i32).min(a as i32) as u32,
            AtomicKind::MaxI => (old as i32).max(a as i32) as u32,
            AtomicKind::MinU => old.min(a),
            AtomicKind::MaxU => old.max(a),
            AtomicKind::And => old & a,
            AtomicKind::Or => old | a,
            AtomicKind::Xor => old ^ a,
            AtomicKind::WrXchg => a,
            AtomicKind::CmpSt => if old == a { b } else { old },
            AtomicKind::Add => old.wrapping_add(a),
        };
        let (mut cur, mut olds) = (init_of(kind), Vec::new());
        for t in 0..64 {
            olds.push(cur);
            cur = step(cur, d0[t], d1[t]);
        }
        assert_eq!(slot(&k, &mem, &format!("{name} old")), olds, "{name} old values");
        assert_eq!(uni(&k, &mem, &format!("{name} final")), cur, "{name} final value");
        assert_eq!(slot(&k, &mem, &format!("{name} oob")), vec![0; 64], "{name} out of range returns zero");
        let check = AtomicCheck { kind, init: init_of(kind), active_lanes: (0..64).collect(), args: d0.iter().copied().zip(d1.iter().copied()).collect(), final_slot: 0, prior_inactive: Vec::new() };
        assert_eq!(verify_atomic_linearizable(&check, &olds, cur), Ok(()), "{name} is linearizable");
        let mut forged = olds.clone();
        forged[7] ^= 1;
        assert!(verify_atomic_linearizable(&check, &forged, cur).is_err(), "{name} rejects a forged old value");
        assert!(verify_atomic_linearizable(&check, &olds, cur ^ 1).is_err(), "{name} rejects a forged final value");
    }
    assert_eq!(uni(&k, &mem, "guard word"), MAGIC, "an out-of-range lds atomic must not write");
    for (opc, _, name) in ops {
        let mut u = K::new();
        u.a.v_mov_lit(61, 1022);
        u.a.push2(ds2(opc, 65, 61, 63, 64, 0));
        u.a.wait();
        let got = try_eval(&kernel_patched(u, 64, kernels::LDS_BYTES, Vec::new()));
        assert!(matches!(got, Err(Fault::GrayZone { .. })), "{name} at unaligned 1022 must refuse: {:?}", got.err());
    }
    let cmpst_olds = slot(&k, &mem, "cmpst old");
    assert_eq!(cmpst_olds[1], d1[0], "lane 0 matched and stored data1");
    assert_eq!(cmpst_olds[6], d1[5], "lane 5 matched the value lane 0 stored");
    assert_eq!(cmpst_olds[2], d1[0], "a mismatch leaves the value in place");
}

fn word96(w: [u32; 3]) -> u128 {
    u128::from(w[0]) | (u128::from(w[1]) << 32) | (u128::from(w[2]) << 64)
}

#[test]
fn ref_carry_borrow_chains() {
    const EXEC_PART: u64 = 0xf0f0_0ff0_ff00_0f0f;
    let lanes = chain_inputs();
    let mut patches = Vec::new();
    for (t, (x, y)) in lanes.iter().enumerate() {
        for g in 0..3 {
            patches.push((512 + g * 64 + t, x[g]));
            patches.push((512 + (g + 3) * 64 + t, y[g]));
        }
    }
    let kinds: [(&str, u32, u32, u32, u32); 3] = [
        ("add", V_ADD_CO_CI_U32, V3_ADD_CO_U32, V3_ADD_CO_CI_U32, 0),
        ("sub", V_SUB_CO_CI_U32, V3_SUB_CO_U32, V3_SUB_CO_CI_U32, 1),
        ("subrev", V_SUBREV_CO_CI_U32, V3_SUBREV_CO_U32, V3_SUBREV_CO_CI_U32, 2),
    ];
    let mut k = K::new();
    for g in 0..6u32 {
        k.a.lit(vop2(V_ADD_NC_U32, 62, LITERAL, TID4), 2048 + g * 256);
        k.a.push2(global(GLOBAL_LOAD_DWORD, 40 + g, 62, kernels::UAV, 0));
    }
    k.a.wait();
    for (name, ci2, co3, ci3, _) in kinds {
        k.a.exec_split(EXEC_PART);
        k.a.push2(vop3b(co3, 70, VCC_LO, v(40), v(43), 0, false));
        k.a.push(sop1(S_MOV_B32, 36, VCC_LO));
        k.a.push(sop1(S_MOV_B32, 37, VCC_HI));
        k.a.push(vop2(ci2, 71, v(41), 44));
        k.a.push(sop1(S_MOV_B32, 38, VCC_LO));
        k.a.push(sop1(S_MOV_B32, 39, VCC_HI));
        k.a.push(vop2(ci2, 72, v(42), 45));
        k.a.push(sop1(S_MOV_B32, 40, VCC_LO));
        k.a.push(sop1(S_MOV_B32, 41, VCC_HI));
        for (i, r) in [70, 71, 72].into_iter().enumerate() {
            k.store(r, format!("{name} form A word {i}"));
        }
        k.a.push2(vop3b(co3, 73, 30, v(40), v(43), 0, false));
        k.a.push2(vop3b(ci3, 74, 32, v(41), v(44), 30, false));
        k.a.push2(vop3b(ci3, 75, 34, v(42), v(45), 32, false));
        for (i, r) in [73, 74, 75].into_iter().enumerate() {
            k.store(r, format!("{name} form B word {i}"));
        }
        k.full_exec();
        for (i, s) in [36, 38, 40].into_iter().enumerate() {
            k.store_s(s, format!("{name} form A carry {i} lo"));
            k.store_s(s + 1, format!("{name} form A carry {i} hi"));
        }
        for (i, s) in [30, 32, 34].into_iter().enumerate() {
            k.store_s(s, format!("{name} form B carry {i} lo"));
            k.store_s(s + 1, format!("{name} form B carry {i} hi"));
        }
    }
    let scalar: [([u32; 3], [u32; 3]); 4] = [([0; 3], [1, 0, 0]), ([5, 6, 7], [5, 6, 7]), ([0, 0, 1], [1, 0, 0]), ([0x8000_0000, 3, 9], [1, 0xffff_ffff, 2])];
    k.a.exec_split(EXEC_PART);
    for (n, (a, b)) in scalar.iter().enumerate() {
        for i in 0..3 {
            k.a.s_mov_lit(40 + i as u32, a[i]);
            k.a.s_mov_lit(44 + i as u32, b[i]);
        }
        k.a.push(sop2(S_SUB_U32, 50, 40, 44));
        k.a.push(sop2(S_SUBB_U32, 51, 41, 45));
        k.a.push(sop2(S_SUBB_U32, 52, 42, 46));
        k.a.push(sop2(0x0a, 53, int(1), int(0)));
        k.full_exec();
        for (i, s) in [50, 51, 52, 53].into_iter().enumerate() {
            k.store_s(s, format!("scalar chain {n} word {i}"));
        }
        k.a.exec_split(EXEC_PART);
    }
    k.full_exec();
    let k = kernel_patched(k, 64, 0, patches);
    let mem = eval(&k);
    let live = |t: u32| EXEC_PART >> t & 1 == 1;
    for (name, _, _, _, kind) in kinds {
        let result = |x: u128, y: u128| match kind {
            0 => x.wrapping_add(y) & mask96(),
            1 => x.wrapping_sub(y) & mask96(),
            _ => y.wrapping_sub(x) & mask96(),
        };
        let carry = |x: u128, y: u128, stage: u32| {
            let m = (1u128 << (32 * (stage + 1))) - 1;
            let (x, y) = (x & m, y & m);
            match kind {
                0 => (x + y) >> (32 * (stage + 1)) != 0,
                1 => x < y,
                _ => y < x,
            }
        };
        for form in ["A", "B"] {
            for stage in 0..3u32 {
                let want = per_lane(64, |t| {
                    let (x, y) = (word96(lanes[t as usize].0), word96(lanes[t as usize].1));
                    if live(t) { (result(x, y) >> (32 * stage)) as u32 } else { SENTINEL }
                });
                assert_eq!(slot(&k, &mem, &format!("{name} form {form} word {stage}")), want, "{name} {form} word {stage}");
                let bits = (0..64u32).filter(|&t| live(t) && carry(word96(lanes[t as usize].0), word96(lanes[t as usize].1), stage)).fold(0u64, |m, t| m | 1 << t);
                assert_eq!(slot(&k, &mem, &format!("{name} form {form} carry {stage} lo")), vec![bits as u32; 64], "{name} {form} carry {stage}");
                assert_eq!(slot(&k, &mem, &format!("{name} form {form} carry {stage} hi")), vec![(bits >> 32) as u32; 64], "{name} {form} carry {stage}");
            }
        }
    }
    for (n, (a, b)) in scalar.iter().enumerate() {
        let want = word96(*a).wrapping_sub(word96(*b)) & mask96();
        for i in 0..3 {
            assert_eq!(uni(&k, &mem, &format!("scalar chain {n} word {i}")), (want >> (32 * i)) as u32, "scalar chain {n} word {i}");
        }
        assert_eq!(uni(&k, &mem, &format!("scalar chain {n} word 3")), u32::from(word96(*a) < word96(*b)), "scalar chain {n} scc");
    }
}

#[test]
fn ref_partial_wave_initial_exec_and_guard() {
    for n in [1, 17, 31, 32, 33, 40, 63, 64, 65, 127, 128] {
        let mut k = K::new();
        k.a.push(sop1(S_BCNT1_I32_B64, 20, EXEC_LO));
        k.store_s(20, "population");
        let k = build(k, n, 0);
        let mem = eval(&k);
        assert_eq!(slot(&k, &mem, "population"), per_lane(n, |t| (n - (t / 64) * 64).min(64)));
        assert!(mem[kernels::OUT_BASE as usize + 4 * n as usize..].chunks_exact(4).all(|b| b == SENTINEL.to_le_bytes()));
    }
}

fn buffer_case(code: &[u32], descriptor: [u32; 4], data: &[u32]) -> Vec<u32> {
    try_buffer_case(code, descriptor, data).unwrap()
}

fn try_buffer_case(code: &[u32], descriptor: [u32; 4], data: &[u32]) -> Result<Vec<u32>, Fault> {
    let mut a = Asm::new();
    for (j, &x) in data.iter().enumerate() {
        a.v_mov_lit(32 + j as u32, x);
    }
    a.code.extend_from_slice(code);
    a.wait();
    for j in 0..4 {
        a.push2(global(GLOBAL_STORE_DWORD, 32 + j, 0, 4, 128 + j as i32 * 4));
    }
    let mut user = vec![0; 12];
    user[4] = FAKE_BASE as u32;
    user[5] = (FAKE_BASE >> 32) as u32;
    user.extend(descriptor);
    let mut mem: Vec<u8> = (0..96).map(kernels::input_word).flat_map(u32::to_le_bytes).collect();
    run(&a.finish(), &Launch { threads: 1, user_sgprs: user, lds_bytes: 0, base: FAKE_BASE }, &mut mem)?;
    Ok(mem.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect())
}

fn desc(stride: u32, records: u32, mode: u32) -> [u32; 4] {
    [FAKE_BASE as u32, (FAKE_BASE >> 32) as u32 | stride << 16, records, VIEW_DWORD3_OOB3 & !(3 << 28) | mode << 28]
}

#[test]
fn ref_indexed_oob_per_dword_and_byte() {
    for (mode, index, off, valid) in [(0, 1, 12, 1), (0, 1, 16, 0), (0, 2, 0, 0), (1, 1, 16, 4), (1, 2, 0, 0), (2, 2, 16, 4), (3, 2, 0, 2), (3, 1, 8, 0)] {
        let d = desc(16, if mode == 3 { 8 } else { 2 }, mode);
        let start = (index * 4 + off / 4) as usize;
        for (opc, count) in [(0x0c, 1), (0x0d, 2), (0x0e, 4)] {
            let mut a = Asm::new();
            a.v_mov_lit(1, index).v_mov_lit(2, off);
            for op in [opc, opc + 16] {
                let mut ins = mubuf(op, if op == opc { 36 } else { 32 }, 1, 12, int(0), 0, true, false);
                ins[0] |= 1 << 13;
                a.push2(ins).wait();
            }
            for j in 0..count {
                a.push(vop1(V_MOV_B32, 32 + j, v(36 + j)));
            }
            let mem = buffer_case(&a.code, d, &[100, 101, 102, 103]);
            for j in 0..count as usize {
                assert_eq!(mem[32 + j], if j < valid { kernels::input_word(start + j) } else { 0 });
            }
            for i in 0..32 {
                let written = (start..start + valid.min(count as usize)).contains(&i);
                assert_eq!(mem[i], if written { 100 + (i - start) as u32 } else { kernels::input_word(i) });
            }
        }
    }
    for off in [15, 16] {
        let mut a = Asm::new();
        a.push2(mubuf(0x18, 32, 0, 12, int(0), off, false, false));
        a.push2(mubuf(0x08, 32, 0, 12, int(0), off, false, false));
        let mem = buffer_case(&a.code, desc(16, 1, 0), &[0x1234_5678]);
        assert_eq!(mem[32], if off == 15 { 0x78 } else { 0 });
        assert_eq!(mem[3], if off == 15 { kernels::input_word(3) & 0x00ff_ffff | 0x7800_0000 } else { kernels::input_word(3) });
        assert_eq!(mem[4], kernels::input_word(4));
    }
}

#[test]
fn ref_atomic_glc_compare_and_oob() {
    let old = kernels::input_word(0);
    let x = 0xff00_a555;
    for (op, cmp, want) in [
        (0x30, 0, x), (0x31, old, x), (0x31, old + 1, old), (0x32, 0, old.wrapping_add(x)), (0x33, 0, old.wrapping_sub(x)),
        (0x35, 0, x), (0x36, 0, old), (0x37, 0, old), (0x38, 0, x), (0x39, 0, old & x), (0x3a, 0, old | x), (0x3b, 0, old ^ x),
    ] {
        for glc in [false, true] {
            for mode in 0..4 {
                for n in [0, 4] {
                    let ins = mubuf(op, 32, 0, 12, int(0), 0, false, glc);
                    let mem = buffer_case(&ins, desc(4, n, mode), &[x, cmp]);
                    assert_eq!(mem[0], if n == 0 { old } else { want }, "op={op:#x} mode={mode}");
                    assert_eq!(mem[1], kernels::input_word(1));
                    assert_eq!(mem[32], if !glc { x } else if n == 0 { 0 } else { old });
                    assert_eq!(mem[33], cmp);
                }
            }
        }
    }
}

#[test]
fn ref_mtbuf_pack_clamp_and_format_boundaries() {
    use super::fuzz::mtbuf;
    for (fmt, values, packed, loaded) in [
        (56, [-1., 0.5, f32::INFINITY, f32::NAN], [0x00ff_8000, 0], [0., 128. / 255., 1., 0.]),
        (57, [f32::NEG_INFINITY, -0.5, 0.5, 2.], [0x7f40_c081, 0], [-1., -64. / 127., 64. / 127., 1.]),
        (50, [0., 1., 0.5, 0.5], [0xa00f_fc00, 0], [0., 1., 512. / 1023., 2. / 3.]),
        (71, [-0., 1., f32::NEG_INFINITY, f32::NAN], [0x3c00_8000, 0x7e00_fc00], [-0., 1., f32::NEG_INFINITY, f32::NAN]),
    ] {
        let mut a = Asm::new();
        a.push2(mtbuf(fmt, 4, true)).wait().push2(mtbuf(fmt, 4, false));
        let mem = buffer_case(&a.code, desc(16, 1, 0), &values.map(f32::to_bits));
        assert_eq!(mem[0], packed[0]);
        assert_eq!(mem[1], if fmt == 71 { packed[1] } else { kernels::input_word(1) });
        assert_eq!(&mem[32..36], &loaded.map(f32::to_bits));
        let oob = buffer_case(&a.code, desc(16, 0, 0), &values.map(f32::to_bits));
        assert_eq!(oob[0], kernels::input_word(0));
        assert_eq!(&oob[32..36], &[0; 4]);
    }
    for fmt in [20, 21, 22, 62, 63, 64, 75, 76, 77] {
        let n = if fmt < 62 { 1 } else if fmt < 75 { 2 } else { 4 };
        let bits = [0x7fc0_aaaa, 0x8000_0000, 0x7f80_0000, 0xff80_0000];
        let mut a = Asm::new();
        a.push2(mtbuf(fmt, n, true)).wait().push2(mtbuf(fmt, 4, false));
        let mem = buffer_case(&a.code, desc(16, 1, 0), &bits);
        let mut want = [0; 4];
        want[..n as usize].copy_from_slice(&bits[..n as usize]);
        assert_eq!(&mem[32..36], &want);
        let oob = buffer_case(&a.code, desc(16, 0, 3), &bits);
        assert_eq!(&oob[32..36], &[0; 4]);
        assert_eq!(oob[0], kernels::input_word(0));
    }
    let mut d = desc(16, 0, 0);
    d[3] = (d[3] & !(7 << 9)) | (1 << 9);
    assert_eq!(&buffer_case(&mtbuf(22, 4, false), d, &[])[32..36], &[0; 4]);
    d[2] = 1;
    assert_eq!(&buffer_case(&mtbuf(22, 4, false), d, &[])[32..36], &[kernels::input_word(0), 0, 0, 0]);
    assert_eq!(buffer_case(&mtbuf(77, 4, false), d, &[])[35], kernels::input_word(3));
    assert_eq!(&buffer_case(&mtbuf(22, 4, false), [0; 4], &[])[32..36], &[0; 4]);
}

#[test]
fn ref_mtbuf_range_checks_the_complete_access() {
    use super::fuzz::mtbuf;
    let values = [10, 11, 12, 13];
    for (mode, records, offset, valid) in [
        (0, 1, 12, true), (0, 1, 16, false), (0, 0, 0, false),
        (1, 1, 16, true), (1, 0, 16, false), (2, 1, 16, true), (2, 0, 16, false),
        (3, 32, 16, true), (3, 16, 16, false),
    ] {
        let mut a = Asm::new();
        for store in [true, false] {
            let mut ins = mtbuf(75, 4, store);
            ins[0] |= offset;
            a.push2(ins).wait();
        }
        let mem = buffer_case(&a.code, desc(16, records, mode), &values);
        let start = offset as usize / 4;
        assert_eq!(&mem[32..36], if valid { &values } else { &[0; 4] });
        for i in 0..10 {
            let written = valid && (start..start + 4).contains(&i);
            assert_eq!(mem[i], if written { values[i - start] } else { kernels::input_word(i) });
        }
    }
    for (format, count, records) in [(62, 2, 4), (63, 2, 4), (64, 2, 4), (75, 4, 12), (76, 4, 12), (77, 4, 12), (71, 4, 4)] {
        for store in [true, false] {
            let result = try_buffer_case(&mtbuf(format, count, store), desc(16, records, 3), &values);
            assert!(matches!(result, Err(Fault::GrayZone { what, .. }) if what.contains("MTBUF mode-3")));
        }
    }
}

#[test]
fn ref_mtbuf_normalized_rounding_and_half_nan_payloads() {
    use super::fuzz::mtbuf;
    for (format, packed, want) in [
        (56, [0x00c0_fc7f, 0], [0x3efe_feff, 0x3f7c_fcfd, 0x3f40_c0c1, 0]),
        // Pin the evaluator's quiet form of 0x7c01 even though the GPU may preserve the signaling bit.
        (71, [0xffff_7fff, 0xfe00_7c01], [0x7fff_e000, 0xffff_e000, 0x7fc0_2000, 0xffc0_0000]),
    ] {
        let mut a = Asm::new();
        a.push2(mubuf(0x1d, 32, 0, 12, int(0), 0, false, false)).wait();
        a.push2(mtbuf(format, 4, false));
        let mem = buffer_case(&a.code, desc(16, 1, 0), &packed);
        assert_eq!(&mem[32..36], &want, "format={format}");
    }
}

#[test]
fn ref_loaded_views_select_per_lane_and_relocate_above_4g() {
    use super::fuzz::DescriptorSource::*;
    for source in [Vector, Table, ResourceHeap] {
        let k = super::fuzz::loaded_buffer(source);
        let mem = if source == Vector { eval(&k) } else { super::fuzz::table_reference(&k, source) };
        let want = per_lane(64, |t| match t % 4 {
            0 => kernels::input_word(128 + t as usize),
            1 if t < 32 => kernels::input_word(192 + t as usize),
            _ => 0,
        });
        assert_eq!(slot(&k, &mem, "loaded"), want);
    }
}

#[test]
fn ref_f16_nan_payloads_match_gfx1036_hardware_rules() {
    let cases: &[(&str, u32, u32, u32, u32, u32, u32, u32, u32, bool, u32)] = &[
        ("fma_0_inf_qnan", V3_FMA_F16, 0x0000, 0x7c00, 0x7e42, 0, 0, 0, 0, false, 0x1234_fe00),
        ("fma_0_inf_qnan_clamp", V3_FMA_F16, 0x0000, 0x7c00, 0x7e42, 0, 0, 0, 0, true, 0x1234_0000),
        ("fma_1_inf_qnan", V3_FMA_F16, 0x3c00, 0x7c00, 0x7e42, 0, 0, 0, 0, false, 0x1234_7e42),
        ("fma_qnan_inf_qnan", V3_FMA_F16, 0x7e11, 0x7c00, 0x7e42, 0, 0, 0, 0, false, 0x1234_7e11),
        ("fma_inf_neg_inf", V3_FMA_F16, 0x3c00, 0x7c00, 0xfc00, 0, 0, 0, 0, false, 0x1234_fe00),
        ("mul_0_inf", V3_MUL_F16, 0x0000, 0x7c00, 0, 0, 0, 0, 0, false, 0x1234_fe00),
        ("add_inf_neg_inf", V3_ADD_F16, 0x7c00, 0xfc00, 0, 0, 0, 0, 0, false, 0x1234_fe00),
        ("sub_rhs_qnan", V3_SUB_F16, 0x3c00, 0x7e42, 0, 0, 0, 0, 0, false, 0x1234_fe42),
        ("min_two_qnan", V3_MIN_F16, 0x7e11, 0x7e22, 0, 0, 0, 0, 0, false, 0x1234_7e11),
        ("max_two_qnan", V3_MAX_F16, 0xfeaa, 0x7e00, 0, 0, 0, 0, 0, false, 0x1234_feaa),
        ("max_two_snan", V3_MAX_F16, 0xfdff, 0xfe00, 0, 0, 0, 0, 1, false, 0x1234_fdff),
        ("min_two_snan_clamp", V3_MIN_F16, 0x7dff, 0x7c01, 0, 0, 0, 0, 0, true, 0x1234_0000),
        ("min_qnan_num", V3_MIN_F16, 0x7e55, 0x3c00, 0, 0, 0, 0, 0, false, 0x1234_3c00),
        ("cvt_f16_f32_neg", V3_CVT_F16_F32, 0x7fc1_2345, 0, 0, 0, 1, 0b1000, 0, false, 0xfe09_5678),
        ("cvt_f16_f32_omod", V3_CVT_F16_F32, 0x7fc1_2345, 0, 0, 0, 0, 0, 1, false, 0x1234_7e09),
        ("cvt_f16_f32_clamp", V3_CVT_F16_F32, 0x7fc1_2345, 0, 0, 0, 0, 0, 0, true, 0x1234_0000),
    ];
    let mut k = K::new();
    for &(name, op, a, b, c, absm, negm, opsel, omod, clamp, _) in cases {
        k.a.v_mov_lit(40, a).v_mov_lit(41, b).v_mov_lit(42, c).v_mov_lit(43, 0x1234_5678);
        k.a.push2(vop3_mod(op, 43, v(40), v(41), v(42), absm, negm, opsel, omod, clamp));
        k.store(43, name);
    }
    let k = build(k, 64, 0);
    let mem = eval(&k);
    for &(name, _, _, _, _, _, _, _, _, _, want) in cases {
        assert_eq!(slot(&k, &mem, name), vec![want; 64], "{name}");
    }
}
