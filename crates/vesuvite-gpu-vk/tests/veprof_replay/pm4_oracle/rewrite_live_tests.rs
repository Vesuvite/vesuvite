use vesuvite_shader::gfx10::{self, Encoding, Fields, Instruction, Operand};

use super::exec::*;
use super::program::rewritten_mad_program;
use super::rewrite::RewrittenLaunch;
use super::rewrite_tests::{FORMS, K, MAC, bytes, dwords, program};

/// Loads row `64 * group + thread` into v[1:4], sets s1, s2, s3, vcc_lo and scc, and copies v4 to v5.
const LOAD_ROW: [u32; 15] = [
    0xbe81_0380, // s_mov_b32 s1, 0
    0xf40c_0400, 0xfa00_0000, // s_load_dwordx8 s[16:23], s[0:1], null
    0xd746_0000, 0x0401_0c08, // v_lshl_add_u32 v0, s8, 6, v0
    0xbf8c_0000, // s_waitcnt 0
    0xe038_2000, 0x8004_0100, // buffer_load_dwordx4 v[1:4], v0, s[16:19], 0 idxen
    0x4a00_0004, // v_add_nc_u32 v0, s4, v0
    0xbe81_0305, // s_mov_b32 s1, s5
    0xbeea_0306, // s_mov_b32 vcc_lo, s6
    0xbf8c_0000, // s_waitcnt 0
    0x7e0a_0304, // v_mov_b32 v5, v4
    0xbf06_0000, // s_cmp_eq_u32 s0, s0
    0xbf80_0000, // s_nop 0
];
/// Stores v5 to element `s4 + row`.
const STORE_V5: [u32; 3] = [0xe070_2000, 0x8005_0500, 0xbf81_0000];

/// Alias and output modifier forms that [`FORMS`] lacks, as `llvm-mc` encodes them for gfx1010.
const MORE_SITES: [&[u32]; 7] = [
    &[0xd541_0005, 0x4c0e_0305], // v_mad_f32 v5, v5, -v1, v3 mul:2
    &[0xd541_0005, 0x140e_0501], // v_mad_f32 v5, v1, v2, v3 mul:4
    &[0xd541_0005, 0x1c0e_0501], // v_mad_f32 v5, v1, v2, v3 div:2
    &[0xd541_8005, 0x040e_0501], // v_mad_f32 v5, v1, v2, v3 clamp
    &[0xd541_0005, 0x0416_0505], // v_mad_f32 v5, v5, v2, v5
    &[0xd541_0005, 0x0416_0b01], // v_mad_f32 v5, v1, v5, v5
    &[0xd541_0005, 0x0406_0301], // v_mad_f32 v5, v1, v1, v1
];

const SPECIAL: [u32; 28] = [
    0, 0x8000_0000, // +-0
    1, 0x8000_0001, 0x007f_ffff, 0x807f_ffff, // denormals
    0x0080_0000, 0x8080_0000, 0x0080_0001, // the smallest normals
    0x2000_0000, 0x1fff_ffff, 0x9fff_ffff, 0x0d80_0000, // products at and below 2^-126
    0x2000_0400, 0x1fff_f800, // whose product is 2^-126 * (1 - 2^-26), which 24 bits round to 2^-126
    0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0x7f80_0001, // infinities and NaNs
    0x7f7f_ffff, 0xff7f_ffff, // the largest finite values
    0x3f80_0000, 0xbf80_0000, 0x3f7f_ffff, 0x3f80_0001, 0x4040_0000, // around one
    0x3380_0000, 0xb380_0000, // half an ULP of one
];

/// The values of s1, s2, s3 and vcc_lo in each part of a case.
const SCALARS: [[u32; 4]; 4] = [
    [0x3f8c_cccd, 0xbfc0_0001, 0x4049_0fdb, 0x3eaa_aaab],
    [0x0020_0000, 0x3f80_0001, 0xff7f_ffff, 0x7f7f_ffff],
    [0x7f80_0000, 0x0000_0000, 0x7fc0_0000, 0x8080_0000],
    [0x1fff_ffff, 0x2000_0001, 0x0080_0000, 0xff80_0000],
];

const RANDOM_ROWS: usize = 8192;

/// Rows of v1 to v4: every triple of [`SPECIAL`], then ordinary values, half of which cancel the rounded product.
fn rows() -> Vec<[u32; 4]> {
    let n = SPECIAL.len();
    let special = (0..n * n * n).map(|i| {
        let (a, b, c) = (i % n, i / n % n, i / n / n);
        [a, b, c, (a + b + c) % n].map(|k| SPECIAL[k])
    });
    let mut state = 0x9e37_79b9_u32;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        // Exponents 119 to 134, so that a sum keeps bits of both addends.
        state & 0x807f_ffff | (119 + (state >> 23 & 15)) << 23
    };
    let ordinary = (0..RANDOM_ROWS).map(move |i| {
        let [a, b, c, d] = std::array::from_fn(|_| random());
        let cancels = (-(f32::from_bits(a) * f32::from_bits(b))).to_bits();
        if i % 2 == 0 { [a, b, c, d] } else { [a, b, cancels, cancels] }
    });
    let mut rows: Vec<_> = special.chain(ordinary).collect();
    rows.resize(rows.len().next_multiple_of(64), [0; 4]);
    rows
}

/// Flushes a denormal to a zero of its sign.
fn flush(x: f32) -> f32 {
    if x.is_subnormal() { 0f32.copysign(x) } else { x }
}

/// `exact` rounded to 24 bits, nearest even, and a zero of its sign when that is below the smallest normal.
///
/// gfx1036 flushes 2^-126 * (1 - 2^-24) and keeps 2^-126 * (1 - 2^-26), which rounds up. No document says what RDNA 1.0's MAD does there.
fn round(exact: f64) -> f32 {
    let scaled = (exact * 2f64.powi(64)) as f32;
    if scaled.abs() < 2f32.powi(-62) { 0f32.copysign(scaled) } else { exact as f32 }
}

/// The result of a site: `rnd(rnd(a * b) + c)`, or `rnd(a * b + c)` when `fused`, with modifiers, in `FLOAT_MODE` 0xc0.
fn reference(site: &Instruction, v: &[u32; 6], s: &[u32; 4], fused: bool) -> u32 {
    let Fields::Valu(f) = site.fields(false) else { panic!("{site:x?}") };
    let mut src = f.src.clone();
    if src.len() == 2 {
        src.push(f.dst.unwrap());
    }
    let read = |i: usize| {
        let bits = match src[i] {
            Operand::Vector { reg, .. } => v[usize::from(reg)],
            Operand::Scalar { code: 106, .. } => s[3],
            Operand::Scalar { code: code @ 1..=3, .. } => s[usize::from(code) - 1],
            Operand::Literal(k) => k,
            Operand::Const(244) => 2f32.to_bits(),
            Operand::Const(247) => (-4f32).to_bits(),
            Operand::Const(253) => 1,
            other => panic!("{other:?}"),
        };
        let bits = if f.abs >> i & 1 != 0 { bits & 0x7fff_ffff } else { bits };
        flush(f32::from_bits(bits ^ u32::from(f.neg >> i & 1) << 31))
    };
    let (a, b, c) = (read(0), read(1), read(2));
    let sum = flush(if fused { a.mul_add(b, c) } else { round(f64::from(a) * f64::from(b)) + c });
    let scaled = match f.omod {
        0 => sum,
        // RDNA 1.0 ISA, 6.2.2: "Output modifiers are not IEEE compatible: -0 is flushed to +0"; gfx1036 does so before it scales.
        m => round((f64::from(sum) + 0.0) * [1.0, 2.0, 4.0, 0.5][usize::from(m)]),
    };
    match f.clamp {
        false => scaled,
        true if scaled.is_nan() => 0.0,
        true => scaled.max(0.0).min(1.0) + 0.0,
    }
    .to_bits()
}

/// Whether two results agree, any NaN with any other.
fn same(a: u32, b: u32) -> bool {
    a == b || f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan()
}

fn site(words: &[u32]) -> Instruction {
    gfx10::decode(&bytes(&[words, &[0xbf81_0000]].concat())).unwrap().swap_remove(0)
}

/// The rewritten launch of `body` between [`LOAD_ROW`] and [`STORE_V5`], checked before anything is submitted.
fn launch(body: &[u32], wave64: bool) -> RewrittenLaunch {
    // Eight user SGPRs and the group id in s8.
    let mut p = program(&[&LOAD_ROW, body, &STORE_V5].concat(), 6, 8 << 1 | 1 << 7, [64, 1, 1]);
    p.wave64 = wave64;
    let r = rewritten_mad_program(p).unwrap().expect("a site");
    let list = gfx10::decode(&r.launch.code).unwrap();
    assert!(list.iter().all(|i| !i.name().unwrap().starts_with("v_ma") || i.encoding == Encoding::Vop1), "{list:x?}");
    r
}

/// Runs `body` over `rows` with each of [`SCALARS`] and returns v5 for each part and row.
fn run(gpu: &mut NativeGpu, body: &[u32], wave64: bool, rows: &[[u32; 4]]) -> Vec<u32> {
    let l = launch(body, wave64);
    let count = rows.len() as u32;
    let vsharp = |stride: u32, records: u32| [0, stride << 16, records, 0xfac | 22 << 12 | 1 << 24];
    let reloc = |site, target, encoding| Reloc { site, target, byte_offset: 0, encoding };
    let mut relocs = vec![
        reloc(RelocSite::Table { index: 0, byte: 0 }, RelocTarget::Buffer(0), RelocEncoding::VSharpBase),
        reloc(RelocSite::Table { index: 0, byte: 16 }, RelocTarget::Buffer(1), RelocEncoding::VSharpBase),
    ];
    let mut parts = Vec::new();
    for (part, [s1, s2, s3, vcc]) in SCALARS.into_iter().enumerate() {
        let mut user_data = [0; 16];
        user_data[2..7].copy_from_slice(&[s2, s3, part as u32 * count, s1, vcc]);
        parts.push(NativePart { groups: [count / 64, 1, 1], user_data });
        relocs.push(reloc(RelocSite::UserSgpr { part, index: 0 }, RelocTarget::Table(0), RelocEncoding::Va32));
    }
    let results = SCALARS.len() * rows.len();
    let case = NativeCase {
        launch: &l.launch,
        buffers: vec![bytes(rows.as_flattened()), vec![0xcc; 4 * results]],
        tables: vec![bytes(&[vsharp(16, count), vsharp(4, results as u32)].concat())],
        relocs,
        parts,
    };
    let out = gpu.run(&case, &[1]).unwrap_or_else(|e| panic!("wave64={wave64} {body:x?}: {e}"));
    assert_eq!(gpu.bo_count(), Ok(0));
    dwords(&out[0])
}

/// The registers of each part and row, in the order of the results of [`run`].
fn registers(rows: &[[u32; 4]]) -> impl Iterator<Item = ([u32; 6], [u32; 4])> {
    SCALARS.into_iter().flat_map(move |s| rows.iter().map(move |&[a, b, c, d]| ([0, a, b, c, d, d], s)))
}

#[test]
#[ignore = "submits to the gfx1036 iGPU"]
fn live_rewritten_mad_forms_round_twice_and_flush() {
    let rows = rows();
    let mut gpu = NativeGpu::open().expect("the gfx1036 iGPU");
    assert_eq!(gpu.vm_fault_reporting(), &VmFaultReporting::Checked);
    let (mut checked, mut unlike_fused, mut wrong) = (0usize, 0usize, 0usize);
    for words in FORMS.iter().map(|f| f.0).chain(MORE_SITES) {
        let site = site(words);
        let expected: Vec<_> = registers(&rows).map(|(v, s)| [false, true].map(|fused| reference(&site, &v, &s, fused))).collect();
        let separating = expected.iter().filter(|[a, b]| !same(*a, *b)).count();
        for wave64 in [false, true] {
            let got = run(&mut gpu, words, wave64, &rows);
            assert_eq!(got.len(), expected.len());
            let bad: Vec<_> = got.iter().zip(&expected).zip(registers(&rows)).filter(|((g, [e, _]), _)| !same(**g, *e)).collect();
            for ((g, [e, f]), (v, s)) in bad.iter().take(2) {
                println!("{words:x?} wave64={wave64}: {g:#x}, expected {e:#x} (fused {f:#x}) of v {v:x?} s {s:x?}");
            }
            (checked, unlike_fused, wrong) = (checked + got.len(), unlike_fused + separating, wrong + bad.len());
        }
        println!("{} {words:x?}: {} results a wave size, {separating} unlike a fused one", site.text(false), expected.len());
        // A product with scc, a denormal, is always zero.
        assert_eq!(separating == 0, words[0] & 0x1ff == 0xfd, "{words:x?}");
    }
    let plain = site(FORMS[0].0);
    let separates = |row: &[u32; 4]| {
        let v = [0, row[0], row[1], row[2], row[3], row[3]];
        !same(reference(&plain, &v, &SCALARS[0], false), reference(&plain, &v, &SCALARS[0], true))
    };
    let (special, ordinary) = rows.split_at(SPECIAL.len().pow(3));
    let separating = [special, ordinary].map(|r| r.iter().filter(|r| separates(r)).count());
    println!("rows that tell v1 * v2 + v3 from a fused one: {} of {} special, {} of {} ordinary", separating[0], special.len(), separating[1], ordinary.len());
    assert!(separating.iter().all(|&n| n > 0));
    println!("{} rows, {checked} results, {unlike_fused} unlike a fused one, {wrong} wrong", rows.len());
    assert_eq!(wrong, 0);
}

/// Five rounds of `v5 += v1 * v2`, each even one followed by `v5 = v5 * v2 + 1.1`, in the lanes of `exec`; then `v5 = v5 * v2 + v3`.
const LOOP: [u32; 19] = [
    0xbefe_03ff, 0x5555_5555, // s_mov_b32 exec_lo, 0x55555555
    0xbeff_03ff, 0x3333_3333, // s_mov_b32 exec_hi, 0x33333333
    0xb009_0005, // s_movk_i32 s9, 5
    MAC,
    0xbf0d_8009, // s_bitcmp1_b32 s9, 0
    0xbf85_0002, // s_cbranch_scc1 +2, across the next site
    0x420a_0505, K, // v_madak_f32 v5, v5, v2, 1.1
    0x8109_c109, // s_add_i32 s9, s9, -1
    0xbf07_8009, // s_cmp_lg_u32 s9, 0
    0xbf85_fff8, // s_cbranch_scc1 -8, to the first site
    0xbefe_03c1, // s_mov_b32 exec_lo, -1
    0xbeff_03c1, // s_mov_b32 exec_hi, -1
    0xd541_0005, 0x040e_0505, // v_mad_f32 v5, v5, v2, v3
    0xbf80_0000, // s_nop 0
    0xbf80_0000, // s_nop 0
];

#[test]
#[ignore = "submits to the gfx1036 iGPU"]
fn live_rewritten_mad_loop_and_forward_branch_keep_their_paths() {
    let rows = rows();
    let [mac, madak, mad] = [&LOOP[5..6], &LOOP[8..10], &LOOP[15..17]].map(site);
    let expected = |fused: bool| -> Vec<u32> {
        let of = |(i, (mut v, s)): (usize, ([u32; 6], [u32; 4]))| {
            let lane = i % 64;
            [0x5555_5555_u64 | 0x5555_5555 << 32, 0x5555_5555 | 0x3333_3333 << 32].map(|exec| {
                let mut v5 = v[5];
                for round in (1..=5).rev().filter(|_| exec >> lane & 1 != 0) {
                    v5 = reference(&mac, &with(&v, v5), &s, fused);
                    if round % 2 == 0 {
                        v5 = reference(&madak, &with(&v, v5), &s, fused);
                    }
                }
                v[5] = v5;
                let out = reference(&mad, &v, &s, fused);
                v[5] = v[4];
                out
            })
        };
        registers(&rows).enumerate().flat_map(of).collect()
    };
    let (unfused, fused) = (expected(false), expected(true));
    let mut gpu = NativeGpu::open().expect("the gfx1036 iGPU");
    for wave64 in [false, true] {
        let pick = usize::from(wave64);
        let got = run(&mut gpu, &LOOP, wave64, &rows);
        let want = |all: &[u32]| all.iter().skip(pick).step_by(2).copied().collect::<Vec<_>>();
        let (want, other) = (want(&unfused), want(&fused));
        let wrong = got.iter().zip(&want).filter(|(g, w)| !same(**g, **w)).count();
        let separating = want.iter().zip(&other).filter(|(a, b)| !same(**a, **b)).count();
        println!("loop wave64={wave64}: {} results, {separating} unlike a fused one, {wrong} wrong", got.len());
        assert_eq!((got.len(), wrong), (want.len(), 0));
        assert!(separating > 0);
    }
}

fn with(v: &[u32; 6], v5: u32) -> [u32; 6] {
    [v[0], v[1], v[2], v[3], v[4], v5]
}

#[test]
fn programs_of_the_live_tests_are_whole() {
    for words in FORMS.iter().map(|f| f.0).chain(MORE_SITES).chain([&LOOP[..]]) {
        for wave64 in [false, true] {
            launch(words, wave64);
        }
    }
    let code = launch(&LOOP, false).launch.code;
    println!("{}", dwords(&code).iter().map(|w| format!("{w:#010x}")).collect::<Vec<_>>().join(" "));
}
