//! Float to integer conversions, by value, on a device whose compiler saturates and on one that promises nothing.
use super::super::super::helpers::fixture::plan_driver;
use super::*;
use vesuvite_gpu_abi::DriverFloats;

const CASTS: DriverFloats = DriverFloats { int_casts: true, half_rounding: false };

/// The console's conversion of the bits `b`, truncated, in integer arithmetic.
fn console(b: u32, signed: bool) -> u32 {
    let (e, below) = (b >> 23 & 255, b >> 31 != 0);
    let m = u64::from(b & 0x7f_ffff | 0x80_0000);
    if b & 0x7fff_ffff > 0x7f80_0000 || !signed && below {
        return 0;
    }
    let whole = if e < 127 { 0 } else { m << (e - 127).min(34) >> 23 };
    match (signed, below) {
        (false, _) => whole.min(u64::from(u32::MAX)) as u32,
        (true, false) => whole.min(0x7fff_ffff) as u32,
        (true, true) => (whole.min(0x8000_0000) as u32).wrapping_neg(),
    }
}

/// Bits of `id`. A conversion outside its range or of a NaN has a value only on a device that `saturates`.
fn value(d: &HashMap<u32, (u16, Vec<u32>)>, id: u32, saturates: bool) -> u32 {
    let (o, a) = &d[&id];
    let bits = |i: usize| value(d, a[i], saturates);
    let f = |i: usize| f32::from_bits(bits(i));
    match *o {
        op::CONSTANT => a[2],
        op::BITCAST => bits(2),
        op::F_NEGATE => bits(2) ^ 0x8000_0000,
        op::EXT_INST if a[3] == glsl::N_MAX => f(4).max(f(5)).to_bits(),
        op::EXT_INST if a[3] == glsl::N_MIN => f(4).min(f(5)).to_bits(),
        op::EXT_INST if a[3] == glsl::FLOOR => f(4).floor().to_bits(),
        op::SELECT => {
            let (co, c) = &d[&a[2]];
            let at = |i: usize| f32::from_bits(value(d, c[i], saturates));
            let yes = match *co {
                op::F_ORD_GREATER_THAN_EQUAL => at(2) >= at(3),
                op::IS_NAN => at(2).is_nan(),
                other => panic!("unexpected condition {other}"),
            };
            if yes { bits(3) } else { bits(4) }
        }
        op::CONVERT_F_TO_U | op::CONVERT_F_TO_S => {
            let (x, signed) = (f(2), *o == op::CONVERT_F_TO_S);
            let inside = if signed { (-2_147_483_648.0..2_147_483_648.0).contains(&x) } else { x > -1.0 && x < 4_294_967_296.0 };
            assert!(inside || saturates, "{x:e} is converted on a device that promises nothing for it");
            console(x.to_bits(), signed)
        }
        other => panic!("unexpected opcode {other}"),
    }
}

fn edges() -> impl Iterator<Item = u32> {
    let whole = [0u32, 1, 2, 3, 0x7f_ffff, 0x80_0000, 0x3f7f_ffff, 0x3f80_0000, 0x3fff_ffff, 0x4b7f_ffff, 0x4b80_0001, 0x4eff_ffff, 0x4f00_0000, 0x4f00_0001, 0x4f7f_ffff, 0x4f80_0000, 0x4f80_0001];
    let special = [0x7f7f_ffff, 0x7f80_0000, 0x7f80_0001, 0x7fbf_ffff, 0x7fc0_0000, 0x7fff_ffff];
    let every_exponent = (0..255).flat_map(|e| [0, 1, 0x40_0000, 0x55_5555, 0x7f_ffff].map(|m| e << 23 | m));
    whole.into_iter().chain(special).chain(every_exponent).flat_map(|b| [b, b | 0x8000_0000])
}

/// Bits the emitted conversion of a value the compiler does not know gives for `b`.
fn converted(facts: DriverFloats, signed: bool, round: IntRound, b: u32) -> u32 {
    let p = plan_driver(facts);
    let mut c = ctx(&p);
    let (t, k) = (c.s.f32(), c.s.fc(f32::from_bits(b ^ 0x8000_0000)));
    let k = if f32::from_bits(b).is_nan() { c.s.constant(t, &[b ^ 0x8000_0000]) } else { k };
    let x = c.o(op::F_NEGATE, t, &[k]);
    let r = c.cvt(CvtOp::ToInt { signed, round }, &[(x, Ty::F32)], mode(false, false), Ty::U32).unwrap();
    let mut words = c.s.globals.clone();
    words.extend(&c.f.words);
    value(&defs(&words), r, facts.int_casts)
}

#[test]
fn both_forms_give_the_consoles_integer_for_every_edge() {
    let mut seen = 0;
    for b in edges() {
        for signed in [false, true] {
            for (round, input) in [(IntRound::Trunc, b), (IntRound::Floor, f32::from_bits(b).floor().to_bits())] {
                let want = console(input, signed);
                for facts in [DriverFloats::NONE, CASTS] {
                    assert_eq!(converted(facts, signed, round, b), want, "{b:#010x} signed {signed} {round:?} {facts:?}");
                    seen += 1;
                }
            }
        }
    }
    assert!(seen > 10_000, "{seen} conversions");
}

#[test]
fn a_constant_never_meets_a_conversion_that_leaves_it_open() {
    for b in [0x7fc0_0000u32, 0x7f80_0000, 0xff80_0000, 0x4f80_0000, 0xcf80_0000, 0xbf80_0000] {
        for signed in [false, true] {
            let p = plan_driver(CASTS);
            let mut c = ctx(&p);
            let t = c.s.f32();
            let k = c.s.constant(t, &[b]);
            let r = c.cvt(CvtOp::ToInt { signed, round: IntRound::Trunc }, &[(k, Ty::F32)], mode(false, false), Ty::U32).unwrap();
            let mut words = c.s.globals.clone();
            words.extend(&c.f.words);
            assert_eq!(value(&defs(&words), r, false), console(b, signed), "{b:#010x} signed {signed}");
        }
    }
}
