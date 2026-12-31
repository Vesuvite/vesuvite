//! `post::half_unpack` on lowered modules: same value for every half, and the integer form wherever a NaN's payload can be read.
use super::super::half_unpack::{guard, rewrite};
use super::eval_tests::{base_build, eval_block, f16_to_f32_bits, fp_mode, run_lower, sink_f32};
use super::*;
use crate::v2::certify::EntryFp32Mode;
use crate::v2::contracts::FloatContract;
use crate::v2::ir::{
    Address, Args, CmpOp, CvtOp, DescKind, ExecMask, FpHelperKind, FpMode, FpOp, FxMap, HostOp, ImageDim, ImageOp, ImageShape, Input, IntOp, IntRound, Interp, LodMode,
    MemAccess, MemFlags, MemOp, MemSpace, MixDst, MixSel, MixSrc, Op, Precision, ResourceProvenance, SampleKind, Scalar, Ty, ValueId, Width,
};
use crate::v2::wave::build::{Build, export};

const CFG: FpLowerConfig =
    FpLowerConfig { entry_mode: EntryFp32Mode::FlushToZero, contract: FloatContract::NvObservation, native_half: true, radv_aco_exact: false, half_rounding: true };

fn helpers(host: &HostModule, want: FpHelperKind) -> usize {
    let placed = host.module.blocks.iter().flat_map(|b| &b.instructions);
    placed.filter(|v| matches!(&host.module.values[v.index()].op, Op::Host(HostOp::FpHelper { kind, .. }) if *kind == want)).count()
}

/// `x` rounded to a half and widened, then read by `read`; the input, the widened value and what `read` made.
fn round_trip(read: impl Fn(&mut Build, ValueId) -> ValueId) -> (HostModule, ValueId, ValueId) {
    let mut b = base_build();
    let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let h = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[x]), fp_mode(Precision::Half)));
    let f = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[h]), fp_mode(Precision::Single)));
    let r = read(&mut b, f);
    sink_f32(&mut b, r);
    let mut host = run_lower(b, CFG);
    rewrite(&mut host);
    host.verify().expect("the rewritten module verifies");
    (host, x, r)
}

fn half_more(b: &mut Build, f: ValueId) -> ValueId {
    b.value(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[f, f]), fp_mode(Precision::Single)))
}

#[test]
fn arithmetic_takes_the_cards_own_widening_and_every_half_keeps_its_value() {
    let (host, x, r) = round_trip(half_more);
    assert_eq!((helpers(&host, FpHelperKind::UnpackRounded), helpers(&host, FpHelperKind::HalfBitsToF32)), (1, 0));
    for h in (0..=u16::MAX).filter(|h| h & 0x7fff <= 0x7c00) {
        let f = f32::from_bits(f16_to_f32_bits(h));
        let inputs = FxMap::from_iter([(x, u64::from(f.to_bits()))]);
        assert_eq!(eval_block(&host, &inputs, r) as u32, (f * f).to_bits(), "{h:#06x}");
    }
}

#[test]
fn a_reader_of_the_bits_keeps_the_integer_form() {
    let stored = |_: &mut Build, f: ValueId| f;
    let packed = |b: &mut Build, f: ValueId| {
        let (u, k) = (b.value(0, Ty::U32, Op::Bitcast(f)), b.value(0, Ty::U32, Op::Bits(13)));
        let s = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[u, k])));
        b.value(0, Ty::F32, Op::Bitcast(s))
    };
    let through_max = |b: &mut Build, f: ValueId| {
        let y = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(1)));
        b.value(0, Ty::F32, Op::Fp(FpOp::Max, Args::new(&[f, y]), fp_mode(Precision::Single)))
    };
    let chosen = |b: &mut Build, f: ValueId| {
        let zero = b.value(0, Ty::F32, Op::Bits(0));
        let c = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), Args::new(&[f, zero]), fp_mode(Precision::Single)));
        b.value(0, Ty::F32, Op::Select { condition: c, yes: f, no: zero })
    };
    let one_of_two = |b: &mut Build, f: ValueId| {
        half_more(b, f);
        f
    };
    let cases: [(&str, &dyn Fn(&mut Build, ValueId) -> ValueId); 5] =
        [("stored", &stored), ("packed", &packed), ("max", &through_max), ("select", &chosen), ("arithmetic and store", &one_of_two)];
    for (name, read) in cases {
        let (host, ..) = round_trip(read);
        assert_eq!((helpers(&host, FpHelperKind::UnpackRounded), helpers(&host, FpHelperKind::HalfBitsToF32)), (0, 1), "{name}");
    }
}

#[test]
fn moves_that_end_in_arithmetic_do_not_show_the_payload() {
    let moved = |b: &mut Build, f: ValueId| {
        let zero = b.value(0, Ty::F32, Op::Bits(0));
        let c = b.value(0, Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), Args::new(&[f, zero]), fp_mode(Precision::Single)));
        let s = b.value(0, Ty::F32, Op::Select { condition: c, yes: zero, no: f });
        let u = b.value(0, Ty::U32, Op::Bitcast(s));
        let w = b.value(0, Ty::F32, Op::Bitcast(u));
        half_more(b, w)
    };
    let counted = |b: &mut Build, f: ValueId| {
        let n = b.value(0, Ty::U32, Op::Cvt(CvtOp::ToInt { signed: false, round: IntRound::Trunc }, Args::new(&[f]), fp_mode(Precision::Single)));
        b.value(0, Ty::F32, Op::Bitcast(n))
    };
    let (host, x, r) = round_trip(moved);
    assert_eq!(helpers(&host, FpHelperKind::UnpackRounded), 1);
    for (input, want) in [(1.0001f32, 1.0f32), (-3.0, 0.0), (65_536.0, f32::INFINITY), (6.0e-8, 3.552_713_7e-15)] {
        assert_eq!(eval_block(&host, &FxMap::from_iter([(x, u64::from(input.to_bits()))]), r) as u32, want.to_bits(), "{input}");
    }
    let (host, ..) = round_trip(counted);
    assert_eq!(helpers(&host, FpHelperKind::UnpackRounded), 1);
}

#[test]
fn a_mixed_multiply_add_widens_its_rounded_halves_the_same_way() {
    let mut b = base_build();
    let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let h = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[x]), fp_mode(Precision::Half)));
    let none = b.value(0, Ty::F16, Op::Bits(0));
    let pair = b.value(0, Ty::F16X2, Op::Compose(vec![h, none]));
    let word = b.value(0, Ty::U32, Op::Bitcast(pair));
    let (one, zero) = (b.value(0, Ty::F32, Op::Bits(u64::from(1.0f32.to_bits()))), b.value(0, Ty::F32, Op::Bits(0)));
    let sel = MixSel { src: [MixSrc::Lo16, MixSrc::F32, MixSrc::F32], dst: MixDst::F32, flush_half: false };
    let r = b.value(0, Ty::F32, Op::Fp(FpOp::FmaMix(sel), Args::new(&[word, one, zero]), fp_mode(Precision::Single)));
    sink_f32(&mut b, r);
    let mut host = run_lower(b, CFG);
    rewrite(&mut host);
    assert_eq!((helpers(&host, FpHelperKind::UnpackRounded), helpers(&host, FpHelperKind::HalfBitsToF32)), (1, 0));
    assert_eq!(eval_block(&host, &FxMap::from_iter([(x, u64::from(1.0001f32.to_bits()))]), r) as u32, 1.0f32.to_bits());
}

/// `r` is `x` rounded to the nearest half.
fn same_as_the_console(host: &HostModule, x: ValueId, r: ValueId) {
    for input in [1.0f32, 1.0001, -0.333_333, 65_519.0, 65_520.0, 6.0e-8, 2.9e-8, 1.0e-5] {
        let want = f16_to_f32_bits(super::half_bits::f2h_rne_const(input.to_bits()) as u16);
        assert_eq!(eval_block(host, &FxMap::from_iter([(x, u64::from(input.to_bits()))]), r) as u32, want, "{input}");
    }
}

#[test]
fn a_plain_widening_made_by_a_later_pass_is_replaced() {
    let (mut host, x, _) = round_trip(half_more);
    let wide = host.module.values.iter().position(|v| matches!(v.op, Op::Host(HostOp::FpHelper { kind: FpHelperKind::UnpackRounded, .. }))).unwrap();
    let Op::Host(HostOp::FpHelper { args, .. }) = &host.module.values[wide].op else { unreachable!() };
    let mode = FpMode { flush_input: false, flush_output: false, ..fp_mode(Precision::Single) };
    host.module.values[wide].op = Op::Cvt(CvtOp::Float, *args, mode);
    host.verify().unwrap();
    guard(&mut host, true);
    assert_eq!(helpers(&host, FpHelperKind::HalfBitsToF32), 1);
    host.verify().unwrap();
    same_as_the_console(&host, x, ValueId(wide as u32));
}

#[test]
fn a_rounded_half_reaches_a_sampler_widened_and_others_stay_as_they_are() {
    for (short, want) in [(true, FpHelperKind::UnpackRounded), (false, FpHelperKind::HalfBitsToF32)] {
        let mut b = base_build();
        let x = b.value(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
        let rounded = b.value(0, Ty::F16, Op::Cvt(CvtOp::Float, Args::new(&[x]), fp_mode(Precision::Half)));
        let word = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let pair = b.value(0, Ty::F16X2, Op::Bitcast(word));
        let read = b.value(0, Ty::F16, Op::Extract { value: pair, index: 1 });
        let index = b.value(0, Ty::U32, Op::Bits(5));
        let shape = ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false };
        let heap = ResourceProvenance::Heap { index, kind: crate::ResourceType::Srv };
        let image = b.value(0, Ty::Desc(DescKind::Image(shape)), Op::Descriptor(heap));
        let words = ResourceProvenance::ImmediateSampler([1 << 27, 0xc00 << 12, 1 << 26, 0]);
        let sampler = b.value(0, Ty::Desc(DescKind::Sampler), Op::Descriptor(words));
        let sample = b.effect(0, |after| {
            Op::Mem(Box::new(MemAccess {
                after,
                op: MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Lod, clamp: false }),
                space: MemSpace::Image,
                descriptor: Some(image),
                sampler: Some(sampler),
                address: Address::Image { coords: vec![rounded, read], offset: None, bias: None, compare: None, lod: Some(rounded), gradients: Vec::new() },
                data: Args::new(&[]),
                result: Some(Ty::V(Scalar::F32, 4)),
                format: None,
                dmask: 15,
                flags: MemFlags { a16: true, ..MemFlags::default() },
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: None,
            }))
        });
        let mut host = run_lower(b, CFG);
        guard(&mut host, short);
        host.verify().unwrap();
        let Op::Mem(a) = &host.module.values[sample.index()].op else { unreachable!() };
        let Address::Image { coords, lod, .. } = &a.address else { unreachable!() };
        assert_eq!((coords[1], *lod), (read, Some(coords[0])), "a half from memory keeps its place, and one widening serves both readers");
        assert_eq!(helpers(&host, want), 1);
        same_as_the_console(&host, x, coords[0]);
    }
}

#[test]
fn an_interpolation_parameter_of_two_vertices_counts_as_rounded() {
    let mut b = Build::ps(Width::W32);
    let read = |b: &mut Build, interp| b.value(0, Ty::F16, Op::Input(Input::Attribute { attr: 0, chan: 0, interp }));
    let all = [Interp::Param(0), Interp::Param(1), Interp::Flat].map(|interp| read(&mut b, interp));
    let wide = all.map(|h| b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[h]), fp_mode(Precision::Single))));
    for f in wide {
        let u = b.value(0, Ty::U32, Op::Bitcast(f));
        b.effect(0, |after| export(after, u));
    }
    let host = run_lower(b, CFG);
    assert_eq!(all.map(|h| comes_from_f32_narrow(&host, h)), [true, true, false]);
    assert_eq!(helpers(&host, FpHelperKind::HalfBitsToF32), 2);
}
