use super::super::super::contracts::EntryFp32Mode;
use super::super::super::ir::{MixDst, MixSel, MixSrc};
use super::fixture::{ctx, insts, mode, plan};
use super::*;

fn bodies(c: &mut Ctx) -> Vec<u32> {
    c.helpers.finish(&mut c.s).unwrap()
}

fn functions(words: &[u32]) -> usize {
    insts(words).iter().filter(|(o, _)| *o == op::FUNCTION).count()
}

#[test]
fn half_widening_preserves_binary16_values_and_stays_outlined() {
    use super::super::super::contracts::FloatContract;
    use std::collections::HashMap;
    assert!(
        !HelperKey::H2F.inlines_relaxed(),
        "H2F must stay outlined so NVVM cannot fold f32->f16->f32 roundtrips"
    );
    fn half_to_f32_ref(h: u16) -> u32 {
        let sign = u32::from(h & 0x8000) << 16;
        let exp = (h >> 10) & 0x1f;
        let mant = u32::from(h & 0x03ff);
        match exp {
            0 if mant == 0 => sign,
            0 => sign | ((mant as f32) * f32::from_bits((127 - 24) << 23)).to_bits(),
            0x1f => sign | 0x7f80_0000 | (mant << 13),
            _ => sign | ((u32::from(exp) + 112) << 23) | (mant << 13),
        }
    }
    let samples: &[u16] = &[
        0x0000, 0x8000, 0x0001, 0x03ff, 0x8001, 0x83ff, 0x0400, 0x3c00, 0xbc00, 0x7bff, 0xfbff,
        0x7c00, 0xfc00, 0x7c01, 0x7e00, 0x7fff, 0xfc01, 0xfe00, 0xffff,
    ];
    for float in [FloatContract::NvObservation, FloatContract::Exact] {
        let p = fixture::plan_float(EntryFp32Mode::Unconstrained, float, false);
        let mut c = ctx(&p);
        let (fid, _) = c.helper(HelperKey::H2F).unwrap();
        let enc = c.run().unwrap();
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3")
                .unwrap_or_else(|e| panic!("{float:?}: {e}"));
        }
        let mut consts: HashMap<u32, u32> = HashMap::new();
        for (o, a) in insts(&enc.words[5..]) {
            match o {
                op::CONSTANT => {
                    consts.insert(a[1], a[2]);
                }
                op::CONSTANT_NULL => {
                    consts.insert(a[1], 0);
                }
                _ => {}
            }
        }
        let body = body_of(&enc.words, fid);
        let param = body.iter().find(|(o, _)| *o == op::FUNCTION_PARAMETER).map(|(_, a)| a[1]).unwrap();
        let result = body.iter().find(|(o, _)| *o == op::RETURN_VALUE).map(|(_, a)| a[0]).unwrap();
        let eval = |word: u32| -> u32 {
            let mut env = consts.clone();
            env.insert(param, word);
            for (o, a) in &body {
                let r = match *o {
                    op::FUNCTION | op::FUNCTION_PARAMETER | op::LABEL | op::RETURN_VALUE | op::FUNCTION_END => continue,
                    op::BITCAST => env[&a[2]],
                    op::BITWISE_AND => env[&a[2]] & env[&a[3]],
                    op::BITWISE_OR => env[&a[2]] | env[&a[3]],
                    op::SHIFT_LEFT_LOGICAL => env[&a[2]] << env[&a[3]],
                    op::SHIFT_RIGHT_LOGICAL => env[&a[2]] >> env[&a[3]],
                    op::I_ADD => env[&a[2]].wrapping_add(env[&a[3]]),
                    op::I_EQUAL => u32::from(env[&a[2]] == env[&a[3]]),
                    op::SELECT => if env[&a[2]] != 0 { env[&a[3]] } else { env[&a[4]] },
                    op::CONVERT_U_TO_F => (env[&a[2]] as f32).to_bits(),
                    op::F_MUL => (f32::from_bits(env[&a[2]]) * f32::from_bits(env[&a[3]])).to_bits(),
                    other => panic!("{float:?}: unexpected opcode {other} in H2F"),
                };
                env.insert(a[1], r);
            }
            env[&result]
        };
        for &h in samples {
            let want = half_to_f32_ref(h);
            for hi in [0u32, 0xdead_0000] {
                let got = eval(hi | u32::from(h));
                assert_eq!(got, want, "{float:?}: H2F({:#010x}) -> {got:#010x}, want {want:#010x}", hi | u32::from(h));
            }
        }
    }
}

/// The integer long division this decode replaced: `a / (2^m - 1)` repeats the `m` bits of `a`, so 32 of them and a sticky bit round once.
fn long_division(a: u32, m: u32) -> u32 {
    if a == 0 {
        return 0;
    }
    let j = m - 1 - a.ilog2();
    let mut prefix = (a << j) << (32 - m);
    let mut span = m;
    while span < 32 {
        prefix |= prefix >> span;
        span *= 2;
    }
    ((prefix | 1) as f32).to_bits() - ((j + 32) << 23)
}

/// Every input of every normalized channel width, through the emitted body, whose three float operations no driver may split, fuse or reorder.
#[test]
fn normalized_channels_match_the_integer_division_for_every_input() {
    use super::super::super::contracts::FloatContract;
    use super::super::types::dec;
    use std::collections::HashMap;
    for float in [FloatContract::NvObservation, FloatContract::Exact] {
        for (m, signed) in [2, 8, 10, 11, 16].map(|m| (m, false)).into_iter().chain([7, 9, 10, 15].map(|m| (m, true))) {
            let den = ((1u32 << m) - 1) as u16;
            let p = fixture::plan_float(EntryFp32Mode::Unconstrained, float, false);
            let mut c = ctx(&p);
            let (fid, _) = c.helper(HelperKey::NormToF32 { den, signed }).unwrap();
            let words = c.run().unwrap().words;
            if crate::spirv_val::is_available_for("vulkan1.3") {
                crate::spirv_val::validate_words(&words, "vulkan1.3").unwrap_or_else(|e| panic!("{float:?} {den}: {e}"));
            }
            let module = insts(&words[5..]);
            let consts: HashMap<u32, u32> = module.iter().filter(|(o, _)| *o == op::CONSTANT).map(|(_, a)| (a[1], a[2])).collect();
            let exact: Vec<u32> = module.iter().filter(|(o, a)| *o == op::DECORATE && a[1] == dec::NO_CONTRACTION).map(|(_, a)| a[0]).collect();
            let body = body_of(&words, fid);
            let eval = |word: u32| {
                let mut env = consts.clone();
                for (o, a) in &body {
                    let x = |env: &HashMap<u32, u32>, i: usize| f32::from_bits(env[&a[i]]);
                    let r = match *o {
                        op::FUNCTION | op::LABEL | op::FUNCTION_END => continue,
                        op::FUNCTION_PARAMETER => word,
                        op::RETURN_VALUE => return env[&a[0]],
                        op::BITCAST => env[&a[2]],
                        op::CONVERT_U_TO_F => (env[&a[2]] as f32).to_bits(),
                        op::CONVERT_S_TO_F => (env[&a[2]] as i32 as f32).to_bits(),
                        op::F_MUL => (x(&env, 2) * x(&env, 3)).to_bits(),
                        op::EXT_INST if a[3] == glsl::FMA => x(&env, 4).mul_add(x(&env, 5), x(&env, 6)).to_bits(),
                        other => panic!("{float:?}: unexpected opcode {other}"),
                    };
                    if matches!(*o, op::F_MUL | op::EXT_INST) {
                        assert!(exact.contains(&a[1]), "{float:?} {den}: a rounding the driver may drop");
                        assert!(r << 1 == 0 || f32::from_bits(r).is_normal(), "{float:?} {den}: a flush could change {word:#x}");
                    }
                    env.insert(a[1], r);
                }
                unreachable!("no return");
            };
            for a in 0..=u32::from(den) {
                assert_eq!(eval(a), long_division(a, m), "{float:?}: {a}/{den}");
                if signed && a != 0 {
                    assert_eq!(eval(a.wrapping_neg()), long_division(a, m) | 0x8000_0000, "{float:?}: -{a}/{den}");
                }
            }
        }
    }
}

#[test]
fn helper_sites_share_one_interned_body() {
    let p = plan(EntryFp32Mode::Preserve);
    let mut sizes = Vec::new();
    for sites in [1usize, 2, 32] {
        let mut c = ctx(&p);
        let x = c.s.fc(1.5);
        for _ in 0..sites {
            c.call(HelperKey::Rcp32, &[x]).unwrap();
        }
        assert_eq!(c.helpers.count(), 1);
        let b = bodies(&mut c);
        sizes.push(b.len());
    }
    assert!(sizes.windows(2).all(|w| w[0] == w[1]), "{sizes:?}");
}

#[test]
fn nested_helpers_intern_once_across_keys() {
    let p = plan(EntryFp32Mode::Preserve);
    let mut c = ctx(&p);
    let m = mode(true, true);
    let site = FpSite::exact(&m);
    let sel = MixSel {
        src: [MixSrc::Lo16, MixSrc::F32, MixSrc::Hi16],
        dst: MixDst::Lo16,
        flush_half: false,
    };
    c.helper(HelperKey::FmaMix(sel, site)).unwrap();
    c.helper(HelperKey::Dot2(site, false)).unwrap();
    let n = c.helpers.count();
    c.helper(HelperKey::Dot2(site, false)).unwrap();
    assert_eq!(c.helpers.count(), n);
    let h2f = c.helpers.map.contains_key(&HelperKey::H2F);
    assert!(h2f, "f16 widening interned once and shared");
}

/// RADV `v_fma_mixlo_f16` (cell 1143) and `fuzz_float_f16` `v_fma_f16`: NIR folds inexact `s - (s - a)` to `a`, zeroing TwoSum's error, so every add and subtract of a round-to-odd chain is `NoContraction` (exact).
#[test]
fn round_to_odd_chains_are_exact() {
    let p = plan(EntryFp32Mode::Preserve);
    for odd32 in [false, true] {
        let mut c = ctx(&p);
        let x = c.s.fc(1.5);
        if odd32 {
            c.fma_odd32(x, x, x);
        } else {
            c.fma16_odd(x, x, x);
        }
        let sums: Vec<u32> = insts(&c.f.words)
            .into_iter()
            .filter(|(o, _)| matches!(*o, op::F_ADD | op::F_SUB))
            .map(|(_, a)| a[1])
            .collect();
        assert!(sums.len() >= 4, "odd32={odd32}: a TwoSum chain");
        for s in sums {
            assert!(c.f.no_contraction.contains(&s), "odd32={odd32}: %{s} may be reassociated");
        }
    }
}

#[test]
fn fused_and_mixed_bodies_round_in_f32_without_float64() {
    use super::super::types::cap;
    for fp32 in [EntryFp32Mode::Unconstrained, EntryFp32Mode::FlushToZero, EntryFp32Mode::Preserve] {
        let p = plan(fp32);
        let mut c = ctx(&p);
        let site = FpSite::exact(&mode(false, false));
        let x = c.uc(0x3fc0_0000);
        for dst in [MixDst::F32, MixDst::Lo16, MixDst::Hi16] {
            let mix = MixSel { src: [MixSrc::Lo16, MixSrc::F32, MixSrc::Hi16], dst, flush_half: false };
            c.call(HelperKey::FmaMix(mix, site), &[x, x, x]).unwrap();
        }
        let xf = c.s.fc(1.5);
        c.call(HelperKey::LegacyMad(site, true), &[xf, xf, xf]).unwrap();
        c.call(HelperKey::Dot2(site, false), &[x, x, x, x, x]).unwrap();
        c.call(HelperKey::Half(FpOp::Fma, site), &[x, x, x]).unwrap();
        assert!(!c.s.caps.contains(&cap::FLOAT64), "{fp32:?}: f32 and f16 bodies never widen to f64");
        let enc = c.run().unwrap();
        let f64_ty = insts(&enc.words[5..]).iter().any(|(o, a)| *o == op::TYPE_FLOAT && a[1] == 64);
        assert!(!f64_ty, "{fp32:?}: no OpTypeFloat 64");
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap_or_else(|e| panic!("{fp32:?}: {e}"));
    }
}

/// `(f32 ftz selects, f16 ftz selects)` in the bodies one mixed-precision helper builds.
fn input_flushes(key: impl Fn(FpSite) -> HelperKey, flush32: bool) -> (usize, usize) {
    let p = plan(EntryFp32Mode::Preserve);
    let mut c = ctx(&p);
    c.helper(key(FpSite::exact(&mode(flush32, false)))).unwrap();
    let (exp32, exp16) = (c.uc(0x7f80_0000), c.uc(0x7c00));
    let b = bodies(&mut c);
    let ands = |k: u32| {
        insts(&b)
            .iter()
            .filter(|(o, a)| *o == op::BITWISE_AND && a[2..].contains(&k))
            .count()
    };
    (ands(exp32), ands(exp16))
}

/// Extra `(f32, f16)` input-flush selects a `(flush32, flush16)` mode adds over the all-preserve body.
fn added_flushes(key: impl Fn(FpSite, bool) -> HelperKey, flush32: bool, flush16: bool) -> (usize, usize) {
    let base = input_flushes(|s| key(s, false), false);
    let site = input_flushes(|s| key(s, flush16), flush32);
    (site.0 - base.0, site.1 - base.1)
}

#[test]
fn console_entry_mixed_helpers_flush_f32_inputs_and_keep_f16_inputs() {
    let src = [MixSrc::Lo16, MixSrc::F32, MixSrc::Hi16];
    let mix = |site, flush_half| HelperKey::FmaMix(MixSel { src, dst: MixDst::F32, flush_half }, site);
    assert_eq!(added_flushes(mix, true, false), (1, 0), "0xC0 fma_mix: one f32 source flushed, f16 kept");
    assert_eq!(added_flushes(mix, false, true), (0, 2), "FP16 flush covers both half sources only");
    let dot = |site, flush_half| HelperKey::Dot2(site, flush_half);
    assert_eq!(added_flushes(dot, true, false), (1, 0), "0xC0 dot2: f32 accumulator flushed, f16 halves kept");
    assert_eq!(added_flushes(dot, false, true), (0, 4), "FP16 flush covers the four halves only");
}

#[test]
fn exact_sites_flush_by_guest_mode_not_host_mode() {
    let m = mode(true, true);
    let s = FpSite::exact(&m);
    assert!(s.flush_in && s.flush_out);
    let host = super::super::modes::Site { explicit_in: false, explicit_out: false };
    let of = FpSite::of(&m, host);
    assert!(!of.flush_out, "host-flushed site leaves the output to the host");
    assert!(of.flush_in, "flush_in feeds only bit-level bodies");
}

#[test]
fn bvh_and_dot2_helpers_validate() {
    for fp32 in [EntryFp32Mode::Preserve, EntryFp32Mode::FlushToZero] {
        let p = plan(fp32);
        let mut c = ctx(&p);
        c.helper(HelperKey::Bvh).unwrap();
        c.helper(HelperKey::Dot2(FpSite::exact(&mode(false, true)), true)).unwrap();
        assert!(c.s.physical);
        let enc = c.run().unwrap();
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3")
            .unwrap_or_else(|e| panic!("{fp32:?}: {e}"));
    }
}

#[test]
fn cube_bodies_use_no_host_float_op_and_validate() {
    for fp32 in [EntryFp32Mode::FlushToZero, EntryFp32Mode::Unconstrained, EntryFp32Mode::Preserve] {
        let p = plan(fp32);
        let mut c = ctx(&p);
        for flush in [false, true] {
            for fop in [FpOp::CubeId, FpOp::CubeSc, FpOp::CubeTc, FpOp::CubeMa] {
                let key = HelperKey::Cube(fop, flush);
                let (ret, params) = c.signature(key).unwrap();
                assert_eq!((ret, params), (c.s.u32(), vec![c.s.u32(); 3]), "{fop:?} maps bits to bits");
                let (fid, _) = c.helper(key).unwrap_or_else(|e| panic!("{fop:?}: {e:?}"));
                let all = insts(&c.helpers.bodies);
                let start = all.iter().position(|(o, a)| *o == op::FUNCTION && a[1] == fid).unwrap();
                let end = start + all[start..].iter().position(|(o, _)| *o == op::FUNCTION_END).unwrap();
                let body = &all[start..=end];
                let float = [op::F_MUL, op::F_ADD, op::F_NEGATE, op::EXT_INST, op::FUNCTION_CALL];
                assert!(
                    !body.iter().any(|(o, _)| float.contains(o)),
                    "{fop:?} flush={flush}: a host float op would flush subnormals or canonicalize NaNs"
                );
            }
        }
        let enc = c.run().unwrap();
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap_or_else(|e| panic!("{fp32:?}: {e}"));
        }
    }
}

#[test]
fn transcendental_and_class_bodies_validate() {
    for fp32 in [EntryFp32Mode::FlushToZero, EntryFp32Mode::Unconstrained] {
        let p = plan(fp32);
        let mut c = ctx(&p);
        for key in [HelperKey::Class32, HelperKey::Log2_32, HelperKey::Trig32 { cos: false }, HelperKey::Trig32 { cos: true }] {
            c.helper(key).unwrap();
        }
        let enc = c.run().unwrap();
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3")
            .unwrap_or_else(|e| panic!("{fp32:?}: {e}"));
    }
}

#[test]
fn bvh_body_reads_memory_only_inside_its_switch_arms() {
    let p = plan(EntryFp32Mode::Preserve);
    let mut c = ctx(&p);
    c.helper(HelperKey::Bvh).unwrap();
    let u4 = c.s.uvec(4);
    let b = bodies(&mut c);
    let is = insts(&b);
    let bvh = is
        .iter()
        .position(|(o, a)| *o == op::FUNCTION && a.len() == 4 && a[0] == u4)
        .unwrap();
    let body = &is[bvh..];
    let switch = body.iter().position(|(o, _)| *o == op::SWITCH).unwrap();
    let first_load = body.iter().position(|(o, _)| *o == op::LOAD).unwrap();
    assert!(first_load > switch);
    let (_, sw) = &body[switch];
    assert_eq!(&sw[2..sw.len()].chunks(2).map(|c| c[0]).collect::<Vec<_>>(), &[0, 1, 2, 3, 4, 5]);
}

/// The instructions of function `fid` in a module's words.
fn body_of(words: &[u32], fid: u32) -> Vec<(u16, Vec<u32>)> {
    let all = insts(&words[5..]);
    let start = all
        .iter()
        .position(|(o, a)| *o == op::FUNCTION && a[1] == fid)
        .expect("function emitted");
    let end = start + all[start..].iter().position(|(o, _)| *o == op::FUNCTION_END).unwrap();
    all[start..=end].to_vec()
}

/// F370: f32 helpers never declare f64, so a device without `shaderFloat64` takes the module.
#[test]
fn helpers_without_f64_math_declare_no_float64_capability() {
    use super::super::types::cap;
    let p = plan(EntryFp32Mode::Preserve);
    let mut c = ctx(&p);
    let float64 = |c: &Ctx| c.s.caps.contains(&cap::FLOAT64);
    assert!(!float64(&c), "a fresh entry declares no f64");
    c.helper(HelperKey::Rcp32).unwrap();
    c.helper(HelperKey::Ftz32).unwrap();
    assert!(!float64(&c), "f32 helpers only");
    assert_eq!(functions(&bodies(&mut c)), 2);
    for key in [HelperKey::F64ToF32, HelperKey::F64ToF32Odd] {
        let mut c = ctx(&p);
        c.helper(key).unwrap();
        assert!(float64(&c), "{key:?} takes or returns f64");
    }
}

#[test]
fn nv_observation_keeps_large_helpers_out_of_line() {
    use super::super::super::contracts::FloatContract;
    let site = FpSite::exact(&mode(true, true));
    let mix = MixSel { src: [MixSrc::Lo16; 3], dst: MixDst::F32, flush_half: false };
    for key in [
        HelperKey::Rcp32,
        HelperKey::Log2_32,
        HelperKey::Class32,
        HelperKey::Dot2(site, false),
        HelperKey::FmaMix(mix, site),
        HelperKey::F2H { rtz: false },
    ] {
        assert!(!key.inlines_relaxed(), "{key:?}");
    }
    let p = fixture::plan_float(EntryFp32Mode::Unconstrained, FloatContract::NvObservation, false);
    let mut c = ctx(&p);
    let x = c.s.fc(1.5);
    c.call(HelperKey::Rcp32, &[x]).unwrap();
    assert_eq!(insts(&c.f.words).iter().filter(|(o, _)| *o == op::FUNCTION_CALL).count(), 1);
}

#[test]
fn nv_observation_contracts_the_entry_body_but_never_helper_bodies() {
    use super::super::super::contracts::FloatContract;
    use super::super::types::dec;
    let decorated = |c: &Ctx| {
        let (a, mut i, mut ids) = (&c.s.annotations, 0, Vec::new());
        while i < a.len() {
            let n = ((a[i] >> 16) as usize).max(1);
            if a[i] as u16 == op::DECORATE && n >= 3 && a[i + 2] == dec::NO_CONTRACTION {
                ids.push(a[i + 1]);
            }
            i += n;
        }
        ids
    };
    let mut bvh = Vec::new();
    for float in [FloatContract::NvObservation, FloatContract::Exact] {
        let p = fixture::plan_float(EntryFp32Mode::Unconstrained, float, false);
        let mut c = ctx(&p);
        let (f, x, y) = (c.s.f32(), c.s.fc(1.5), c.s.fc(2.5));
        let mul = c.bin(op::F_MUL, f, x, y);
        c.bin(op::F_ADD, f, mul, x);
        let fma = c.g(glsl::FMA, f, &[x, y, x]);
        let exact = float == FloatContract::Exact;
        assert_eq!(c.f.no_contraction.contains(&mul), exact, "{float:?}: entry FMul + FAdd");
        assert_eq!(c.f.no_contraction.contains(&fma), exact, "{float:?}: entry GLSL.Fma");
        c.helper(HelperKey::Bvh).unwrap();
        let in_body = decorated(&c);
        let body = insts(&bodies(&mut c));
        let crosses = body.windows(3).filter(|w| w[0].0 == op::F_MUL && w[1].0 == op::F_MUL && w[2].0 == op::F_SUB).count();
        assert!(crosses >= 3, "{float:?}: the ray-triangle cross products, {crosses}");
        let protected = body
            .windows(3)
            .filter(|w| w[0].0 == op::F_MUL && w[1].0 == op::F_MUL && w[2].0 == op::F_SUB)
            .all(|w| in_body.contains(&w[0].1[1]) && in_body.contains(&w[1].1[1]));
        assert!(protected, "{float:?}: every cross-product multiply stays NoContraction");
        bvh.push(in_body.len());
    }
    assert_eq!(bvh[0], bvh[1], "the BVH body is decorated alike under both contracts");
}

#[test]
fn nv_observation_fma_mix_widens_halves_bitwise_to_prevent_nvvm_roundtrip_fold() {
    use super::super::super::contracts::FloatContract;
    use super::super::types::cap;
    use super::fixture::plan_float;
    for half in [true, false] {
        for flush_half in [false, true] {
            let p = plan_float(EntryFp32Mode::Unconstrained, FloatContract::NvObservation, half);
            let mut c = ctx(&p);
            let x = c.uc(0x3fc0_3c00);
            let sel = MixSel { src: [MixSrc::Lo16, MixSrc::F32, MixSrc::Hi16], dst: MixDst::F32, flush_half };
            c.call(HelperKey::FmaMix(sel, FpSite::exact(&mode(false, false))), &[x, x, x]).unwrap();
            let label = format!("half={half} flush_half={flush_half}");
            assert!(c.helpers.map_has(HelperKey::H2F), "{label}: widens halves via shared bitwise H2F");
            assert!(!c.s.caps.contains(&cap::FLOAT64), "{label}: no Float64");
            let enc = c.run().unwrap();
            let i = insts(&enc.words[5..]);
            assert!(!i.iter().any(|(o, _)| *o == op::F_CONVERT), "{label}: no f16->f32 OpFConvert");
            assert!(!i.iter().any(|(o, a)| *o == op::EXT_INST && a[3] == 62), "{label}: no UnpackHalf2x16");
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap_or_else(|e| panic!("{label}: {e}"));
        }
    }
}

#[test]
fn bvh_helper_switches_to_dont_inline_at_four_calls_and_packs_half_pairs_relaxed() {
    use super::super::super::contracts::FloatContract;
    for float in [FloatContract::Exact, FloatContract::NvObservation] {
        for call_count in [3u32, 4u32] {
            let p = fixture::plan_float(EntryFp32Mode::Preserve, float, false);
            let mut c = ctx(&p);
            let (u64t, f) = (c.s.ty(TypeKey::Int(64, false)), c.s.f32());
            let v3 = c.s.vec(f, 3);
            let (u64_0, u0, f1, v3_0) = (c.s.constant(u64t, &[0, 0]), c.uc(0), c.s.fc(1.0), c.s.null(v3));
            for _ in 0..call_count {
                c.call(HelperKey::Bvh, &[u64_0, u0, u64_0, f1, v3_0, v3_0, v3_0]).unwrap();
            }
            let (bvh_fid, _) = c.helper(HelperKey::Bvh).unwrap();
            let enc = c.run().unwrap();
            let bvh_body = body_of(&enc.words, bvh_fid);
            let want_ctrl = if call_count >= BVH_DONT_INLINE_CALLS { FUNCTION_CONTROL_DONT_INLINE } else { 0 };
            assert_eq!(bvh_body[0].1[2], want_ctrl, "{float:?} calls={call_count}");
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3")
                .unwrap_or_else(|e| panic!("{float:?} calls={call_count}: {e}"));
        }
    }
}

#[test]
fn nv_observation_native_half_f2h_rtz_is_bit_exact_on_rne_and_rtz_hosts() {
    use super::super::super::contracts::FloatContract;
    use super::super::types::cap;
    use std::collections::HashMap;
    const CAP_INT16: u32 = 22;
    #[derive(Clone, Debug)]
    enum Val {
        S(u32),
        V(Vec<u32>),
    }
    fn half_value(h: u16) -> f64 {
        let (e, m) = (u32::from(h >> 10 & 0x1f), f64::from(h & 0x3ff));
        let mag = if e == 0 { m * 2f64.powi(-24) } else { (1.0 + m / 1024.0) * 2f64.powi(e as i32 - 15) };
        if h & 0x8000 != 0 { -mag } else { mag }
    }
    fn trunc_half(x: f64) -> u16 {
        let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
        let a = x.abs();
        let (mut lo, mut hi) = (0u16, 0x7bff);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if half_value(mid) <= a { lo = mid } else { hi = mid - 1 }
        }
        sign | lo
    }
    fn oracle(bits: u32) -> u32 {
        let (x, sign) = (f32::from_bits(bits), bits >> 16 & 0x8000);
        if x.is_infinite() { sign | 0x7c00 } else { u32::from(trunc_half(f64::from(x))) }
    }
    fn host_fconvert_f16(bits: u32, rtz_host: bool, ftz32: bool) -> u32 {
        let bits = if ftz32 && bits & 0x7f80_0000 == 0 { bits & 0x8000_0000 } else { bits };
        let x = f32::from_bits(bits);
        if x.is_nan() {
            return 0x7fff;
        }
        if x.is_infinite() {
            return (bits >> 16 & 0x8000) | 0x7c00;
        }
        let t = trunc_half(f64::from(x));
        if rtz_host || half_value(t) == f64::from(x) {
            return u32::from(t);
        }
        let up = t + 1;
        let (dt, du) = ((f64::from(x) - half_value(t)).abs(), (half_value(up) - f64::from(x)).abs());
        u32::from(if du < dt || (du == dt && up & 1 == 0) { up } else { t })
    }
    let p = fixture::plan_float(EntryFp32Mode::Unconstrained, FloatContract::NvObservation, true);
    let mut c = ctx(&p);
    let (fid, _) = c.helper(HelperKey::F2H { rtz: true }).unwrap();
    let enc = c.run().unwrap();
    let all = insts(&enc.words[5..]);
    let caps: Vec<u32> = all.iter().filter(|(o, _)| *o == op::CAPABILITY).map(|(_, a)| a[0]).collect();
    assert!(!caps.contains(&cap::FLOAT64), "native half F2H rtz declares no Float64");
    assert!(!caps.contains(&CAP_INT16), "native half F2H rtz declares no Int16");
    assert!(caps.contains(&cap::FLOAT16), "native half F2H rtz declares Float16");
    crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    let mut floats: HashMap<u32, u32> = HashMap::new();
    let mut consts: HashMap<u32, Val> = HashMap::new();
    for (o, a) in &all {
        match *o {
            op::TYPE_FLOAT => {
                floats.insert(a[0], a[1]);
            }
            op::CONSTANT => {
                consts.insert(a[1], Val::S(a[2]));
            }
            op::CONSTANT_NULL => {
                consts.insert(a[1], Val::S(0));
            }
            _ => {}
        }
    }
    let body = body_of(&enc.words, fid);
    let param = body.iter().find(|(o, _)| *o == op::FUNCTION_PARAMETER).map(|(_, a)| a[1]).unwrap();
    let result = body.iter().find(|(o, _)| *o == op::RETURN_VALUE).map(|(_, a)| a[0]).unwrap();
    let eval = |bits: u32, rtz_host: bool, ftz32: bool| -> u32 {
        let mut env = consts.clone();
        env.insert(param, Val::S(bits));
        let s = |env: &HashMap<u32, Val>, id: u32| match env.get(&id) {
            Some(Val::S(v)) => *v,
            other => panic!("%{id} is not a scalar: {other:?}"),
        };
        let fl = |b: u32| {
            let b = if ftz32 && b & 0x7f80_0000 == 0 { b & 0x8000_0000 } else { b };
            f32::from_bits(b)
        };
        for (o, a) in &body {
            let r = match *o {
                op::FUNCTION | op::FUNCTION_PARAMETER | op::LABEL | op::RETURN_VALUE | op::FUNCTION_END => continue,
                op::BITCAST => match &env[&a[2]] {
                    Val::V(v) => Val::S((v[0] & 0xffff) | ((v[1] & 0xffff) << 16)),
                    Val::S(v) => Val::S(*v),
                },
                op::COMPOSITE_CONSTRUCT => Val::V(a[2..].iter().map(|&id| s(&env, id)).collect()),
                OP_BIT_FIELD_U_EXTRACT => {
                    let (base, off, count) = (s(&env, a[2]), s(&env, a[3]), s(&env, a[4]));
                    assert!(off + count <= 32, "BFE out of range: {off}+{count}");
                    let mask = if count == 32 { u32::MAX } else { (1u32 << count) - 1 };
                    Val::S((base >> off) & mask)
                }
                op::I_SUB => Val::S(s(&env, a[2]).wrapping_sub(s(&env, a[3]))),
                op::EXT_INST if a[3] == GLSL_S_CLAMP => {
                    let (v, lo, hi) = (s(&env, a[4]) as i32, s(&env, a[5]) as i32, s(&env, a[6]) as i32);
                    Val::S(v.clamp(lo, hi) as u32)
                }
                op::SHIFT_LEFT_LOGICAL => {
                    let sh = s(&env, a[3]);
                    assert!(sh < 32, "shift by {sh} is undefined in SPIR-V");
                    Val::S(s(&env, a[2]) << sh)
                }
                op::BITWISE_AND => Val::S(s(&env, a[2]) & s(&env, a[3])),
                op::EXT_INST if a[3] == GLSL_N_CLAMP => {
                    let (xv, lo, hi) = (fl(s(&env, a[4])), fl(s(&env, a[5])), fl(s(&env, a[6])));
                    let r = if xv.is_nan() { lo } else { xv.max(lo).min(hi) };
                    let rb = r.to_bits();
                    Val::S(if ftz32 && rb & 0x7f80_0000 == 0 { rb & 0x8000_0000 } else { rb })
                }
                op::I_EQUAL => Val::S(u32::from(s(&env, a[2]) == s(&env, a[3]))),
                op::SELECT => env[&if s(&env, a[2]) != 0 { a[3] } else { a[4] }].clone(),
                op::F_CONVERT => {
                    assert_eq!(floats[&a[0]], 16, "f2h_rtz_native emits only f32->f16 OpFConvert");
                    Val::S(host_fconvert_f16(s(&env, a[2]), rtz_host, ftz32))
                }
                other => panic!("unexpected opcode {other} in f2h_rtz_native"),
            };
            env.insert(a[1], r);
        }
        s(&env, result)
    };
    let edges: &[(u32, u32)] = &[
        (0x0000_0000, 0x0000),
        (0x8000_0000, 0x8000),
        (0x0000_0001, 0x0000),
        (0x8000_0001, 0x8000),
        (0x0040_0000, 0x0000),
        (0x007f_ffff, 0x0000),
        (0x807f_ffff, 0x8000),
        (0x2f80_0000, 0x0000),
        (0x3000_0000, 0x0000),
        (0x3280_0000, 0x0000),
        (0x3300_0000, 0x0000),
        (0x3340_0000, 0x0000),
        (0x3370_0000, 0x0000),
        (0x337f_ffff, 0x0000),
        (0xb300_0000, 0x8000),
        (0xb340_0000, 0x8000),
        (0xb37f_ffff, 0x8000),
        (0x3380_0000, 0x0001),
        (0x33c0_0000, 0x0001),
        (0x33ff_ffff, 0x0001),
        (0xb3c0_0000, 0x8001),
        (0xb3ff_ffff, 0x8001),
        (0x3800_0000, 0x0200),
        (0x387f_c000, 0x03ff),
        (0x387f_ffff, 0x03ff),
        (0xb87f_ffff, 0x83ff),
        (0x3880_0000, 0x0400),
        (0x3880_1fff, 0x0400),
        (0x3880_2000, 0x0401),
        (0x3f80_1000, 0x3c00),
        (0x3f80_1fff, 0x3c00),
        (0x3f80_3000, 0x3c01),
        (0xbf80_3000, 0xbc01),
        (0x4105_7000, 0x482b),
        (0x4106_7000, 0x4833),
        (0x4107_7000, 0x483b),
        (0x4108_7000, 0x4843),
        (0xc105_7000, 0xc82b),
        (0x477f_e000, 0x7bff),
        (0x477f_f000, 0x7bff),
        (0x477f_ffff, 0x7bff),
        (0xc77f_e000, 0xfbff),
        (0xc77f_f000, 0xfbff),
        (0xc77f_ffff, 0xfbff),
        (0x4780_0000, 0x7bff),
        (0xc780_0000, 0xfbff),
        (0x5015_02f9, 0x7bff),
        (0x7f7f_ffff, 0x7bff),
        (0xff7f_ffff, 0xfbff),
        (0x7f80_0000, 0x7c00),
        (0xff80_0000, 0xfc00),
    ];
    let nans: &[u32] = &[
        0x7f80_0001,
        0x7f80_2001,
        0x7fc0_0000,
        0x7fff_ffff,
        0xff80_0001,
        0xffc0_0000,
        0xffbf_ffff,
    ];
    let mut sweep: Vec<u32> = (0..=u32::MAX).step_by(0x4_0003).collect();
    for h in (0u32..0x7c00).step_by(13) {
        let b = (half_value(h as u16) as f32).to_bits();
        sweep.extend([b, b.wrapping_sub(1), b + 1, b + 0xfff, b + 0x1000, b + 0x1001]);
        sweep.extend([b | 0x8000_0000, (b + 0x1000) | 0x8000_0000]);
    }
    for rtz_host in [false, true] {
        for ftz32 in [false, true] {
            for &(bits, want) in edges {
                assert_eq!(oracle(bits), want, "oracle {bits:#010x}");
                assert_eq!(eval(bits, rtz_host, ftz32), want, "rtz={rtz_host} ftz32={ftz32} {bits:#010x}");
            }
            for &bits in nans {
                let got = eval(bits, rtz_host, ftz32);
                assert!(got <= 0xffff && got & 0x7fff > 0x7c00, "rtz={rtz_host} ftz32={ftz32} NaN {bits:#010x} -> {got:#06x}");
            }
            for &bits in &sweep {
                let got = eval(bits, rtz_host, ftz32);
                if f32::from_bits(bits).is_nan() {
                    assert!(got <= 0xffff && got & 0x7fff > 0x7c00, "rtz={rtz_host} ftz32={ftz32} NaN {bits:#010x} -> {got:#06x}");
                } else {
                    assert_eq!(got, oracle(bits), "rtz={rtz_host} ftz32={ftz32} {bits:#010x}");
                }
            }
        }
    }
}
