//! `post::half_unpack`: no half that was rounded from a float reaches the driver with a plain widening, which it would fold away together with the rounding.
//! Such a half is widened by integer arithmetic, or by the card itself behind a zero the driver cannot know, where no reader sees a NaN's payload; that rests on
//! [`DriverFloats::half_rounding`](crate::DriverFloats::half_rounding).
use super::fp_lower::comes_from_f32_narrow;
use super::{PostCtx, alloc_value, owner};
use crate::v2::cfg::Terminator;
use crate::v2::contracts::{FloatContract, Phase, V2Error};
use crate::v2::host::{HostModule, HostRemap};
use crate::v2::ir::{Address, Args, CvtOp, FpHelperKind, FpOp, FxMap, HostOp, ImageOp, MemOp, Module, Op, Ty, Value, ValueId};
use crate::v2::pass::PassSpec;

pub(in crate::v2) const SPEC: PassSpec = PassSpec::required("post::half_unpack", Phase::Wave);

pub(in crate::v2) fn run(host: &mut HostModule, ctx: &PostCtx<'_>) -> Result<HostRemap, V2Error> {
    let (old, blocks) = (host.module.values.len(), host.module.blocks.len());
    if let Some(o) = ctx.options.filter(|o| o.float == FloatContract::NvObservation) {
        guard(host, o.driver_floats.half_rounding);
        if o.driver_floats.half_rounding {
            rewrite(host);
        }
    }
    Ok(HostRemap::grown(old, host.module.values.len(), blocks, blocks))
}

/// Takes the plain widening from every rounded half: conversions made after `fp_lower`, and 16-bit coordinates, levels and depth references, which the emitter widens.
pub(super) fn guard(host: &mut HostModule, short: bool) {
    let is_half = |host: &HostModule, v: ValueId| host.module.values[v.index()].ty == Ty::F16;
    for i in 0..host.module.values.len() {
        let v = &host.module.values[i];
        if v.ty == Ty::F32
            && let Op::Cvt(CvtOp::Float, args, _) = &v.op
            && let &[half] = args.as_slice()
            && is_half(host, half)
            && comes_from_f32_narrow(host, half)
        {
            host.module.values[i].op = widening(FpHelperKind::HalfBitsToF32, half);
        }
    }
    // The card's conversion, as the emitter's: a sampler takes no notice of a NaN's payload.
    let kind = if short { FpHelperKind::UnpackRounded } else { FpHelperKind::HalfBitsToF32 };
    for block in 0..host.module.blocks.len() {
        let mut made: FxMap<ValueId, ValueId> = FxMap::default();
        let old = std::mem::take(&mut host.module.blocks[block].instructions);
        let mut placed = Vec::with_capacity(old.len());
        for id in old {
            let mut halves: Vec<ValueId> = float_operands(&host.module.values[id.index()].op).filter(|&v| is_half(host, v)).collect();
            halves.retain(|&v| made.contains_key(&v) || comes_from_f32_narrow(host, v));
            for &half in &halves {
                if !made.contains_key(&half) {
                    let value = Value { offset: host.module.values[id.index()].offset, ty: Ty::F32, op: widening(kind, half), guard: None };
                    let wide = alloc_value(host, value, owner(host, half));
                    placed.push(wide);
                    made.insert(half, wide);
                }
            }
            if !halves.is_empty()
                && let Op::Mem(a) = &mut host.module.values[id.index()].op
                && let Address::Image { coords, bias, compare, lod, gradients, .. } = &mut a.address
            {
                for v in coords.iter_mut().chain(bias).chain(compare).chain(lod).chain(gradients) {
                    *v = made.get(v).copied().unwrap_or(*v);
                }
            }
            placed.push(id);
        }
        host.module.blocks[block].instructions = placed;
    }
}

fn widening(kind: FpHelperKind, half: ValueId) -> Op {
    Op::Host(HostOp::FpHelper { kind, args: Args::new(&[half]) })
}

/// What a sample, gather or level query reads as floats.
fn float_operands(op: &Op) -> impl Iterator<Item = ValueId> {
    let address = match op {
        Op::Mem(a) if matches!(a.op, MemOp::Image(ImageOp::Sample { .. } | ImageOp::Gather4 { .. } | ImageOp::GetLod)) => Some(&a.address),
        _ => None,
    };
    address.into_iter().flat_map(|a| match a {
        Address::Image { coords, bias, compare, lod, gradients, .. } => {
            coords.iter().chain(bias).chain(compare).chain(lod).chain(gradients).copied().collect::<Vec<_>>()
        }
        _ => Vec::new(),
    })
}

fn widened(op: &Op) -> bool {
    matches!(op, Op::Host(HostOp::FpHelper { kind: FpHelperKind::HalfBitsToF32, .. }))
}

pub(super) fn rewrite(host: &mut HostModule) {
    if !host.module.values.iter().any(|v| widened(&v.op)) {
        return;
    }
    let seen = payload_seen(&host.module);
    for (value, seen) in host.module.values.iter_mut().zip(seen) {
        if !seen && let Op::Host(HostOp::FpHelper { kind: kind @ FpHelperKind::HalfBitsToF32, .. }) = &mut value.op {
            *kind = FpHelperKind::UnpackRounded;
        }
    }
}

/// What a reader does with the payload of a NaN operand.
enum Reader {
    /// The card makes its one NaN, or no float at all.
    Erases,
    Passes,
    Sees,
}

/// Tested on the card for every NaN: one result whatever the payload.
fn reader(op: &Op, operand: ValueId) -> Reader {
    match op {
        Op::Fp(
            FpOp::Add
            | FpOp::Sub
            | FpOp::Mul
            | FpOp::Fma
            | FpOp::Rcp
            | FpOp::Rsq
            | FpOp::Sqrt
            | FpOp::Exp2
            | FpOp::Log2
            | FpOp::Floor
            | FpOp::Ceil
            | FpOp::Trunc
            | FpOp::RoundEven
            | FpOp::Cmp(_),
            ..,
        )
        | Op::Cvt(CvtOp::ToInt { .. } | CvtOp::Float, ..)
        | Op::Host(HostOp::Clamp01 { dx10: true, .. }) => Reader::Erases,
        Op::Fp(FpOp::Min | FpOp::Max, ..) | Op::Phi(_) | Op::Bitcast(_) | Op::Host(HostOp::FpSignMod { .. } | HostOp::Ftz32 { .. }) => Reader::Passes,
        Op::Select { condition, .. } if *condition != operand => Reader::Passes,
        _ => Reader::Sees,
    }
}

/// Per value, whether something reads its payload through any chain of moves.
fn payload_seen(m: &Module) -> Vec<bool> {
    let mut seen = vec![false; m.values.len()];
    let mut work = Vec::new();
    let mut mark = |v: ValueId, work: &mut Vec<ValueId>| {
        if !std::mem::replace(&mut seen[v.index()], true) {
            work.push(v);
        }
    };
    for block in &m.blocks {
        for &id in &block.instructions {
            let v = &m.values[id.index()];
            let narrow = matches!(v.op, Op::Cvt(CvtOp::Float, ..)) && v.ty != Ty::F16;
            v.op.for_each_operand(|x| {
                if narrow || matches!(reader(&v.op, x), Reader::Sees) {
                    mark(x, &mut work);
                }
            });
        }
        if let Terminator::Switch { selector, .. } = &block.terminator {
            mark(*selector, &mut work);
        }
    }
    while let Some(id) = work.pop() {
        let op = &m.values[id.index()].op;
        op.for_each_operand(|x| {
            if matches!(reader(op, x), Reader::Passes) {
                mark(x, &mut work);
            }
        });
    }
    seen
}
