//! The data flow of an IR module as labelled nodes, for walks that compare two shaders.
use super::super::ir::{ExportTarget, FpMode, IoOp, Module, Op, Scale, Ty};
use std::fmt::Write as _;

/// One IR value: what it computes with every value and block id blanked, and what it reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IrNode {
    pub label: String,
    /// Absent when unknown, as in `ValueOrigin::guest`.
    pub guest: Option<u32>,
    /// Data operands in operand order. Effect order and the lane mask of an access are left out.
    pub operands: Vec<u32>,
}

/// Nodes by IR value id.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IrGraph {
    pub nodes: Vec<IrNode>,
    /// The values each export of position 0 writes, one entry per export with data, in block order.
    pub position_exports: Vec<Vec<u32>>,
}

/// `text` with the number in every `ValueId(n)` and `BlockId(n)` replaced.
fn blank_ids(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find("Id(") {
        let (head, tail) = rest.split_at(at + 3);
        out.push_str(head);
        let digits = tail.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 && (head.ends_with("ValueId(") || head.ends_with("BlockId(")) {
            out.push('_');
            rest = &tail[digits..];
        } else {
            rest = tail;
        }
    }
    out.push_str(rest);
    out
}

/// Data operands of `op`: no effect tokens except the one a `Loaded` projects, and no lane masks.
fn data_operands(m: &Module, op: &Op) -> Vec<u32> {
    let mut all: Vec<_> = op.operands().collect();
    let guarded = match op {
        Op::Mem(a) => Some(a.guard.is_some()),
        Op::Io(a) => Some(a.guard.is_some()),
        _ => None,
    };
    if let Some(guarded) = guarded {
        // `op_uses` lists the lanes last, before an optional guard.
        all.remove(all.len() - 1 - usize::from(guarded));
    }
    let keep_effects = matches!(op, Op::Loaded(_));
    all.retain(|v| keep_effects || m.values.get(v.index()).is_none_or(|x| x.ty != Ty::Effect));
    all.into_iter().map(|v| v.0).collect()
}

/// The fields of `mode` that are not off, all of them named.
fn unusual(mode: &FpMode) -> String {
    let FpMode { precision, rounding, nan, flush_input, flush_output, absolute, negate, negate_hi, scale, clamp, legacy, ieee, dx10_clamp } = *mode;
    let mut out = format!(" {precision:?} {rounding:?} {nan:?}");
    if scale != Scale::One {
        let _ = write!(out, " {scale:?}");
    }
    let flags = [("flush_input", flush_input), ("flush_output", flush_output), ("clamp", clamp), ("legacy", legacy), ("ieee", ieee), ("dx10_clamp", dx10_clamp)];
    for (name, _) in flags.into_iter().filter(|f| f.1) {
        let _ = write!(out, " {name}");
    }
    for (name, bits) in [("absolute", absolute), ("negate", negate), ("negate_hi", negate_hi)] {
        if bits != [false; 3] {
            let _ = write!(out, " {name}{:?}", bits.map(u8::from));
        }
    }
    out
}

fn label(ty: Ty, op: &Op) -> String {
    let mut out = format!("{ty:?} ");
    match op {
        Op::Int(o, _) => _ = write!(out, "Int({o:?})"),
        Op::Fp(o, _, mode) => _ = write!(out, "Fp({o:?}{})", unusual(mode)),
        Op::Cvt(o, _, mode) => _ = write!(out, "Cvt({o:?}{})", unusual(mode)),
        Op::Mask(o, _) => _ = write!(out, "Mask({o:?})"),
        Op::Lane(o, _) => _ = write!(out, "Lane({o:?})"),
        Op::Select { .. } => out.push_str("Select"),
        Op::Compose(_) => out.push_str("Compose"),
        Op::Bitcast(_) => out.push_str("Bitcast"),
        Op::Phi(arms) => _ = write!(out, "Phi({})", arms.len()),
        Op::Extract { index, .. } => _ = write!(out, "Extract({index})"),
        Op::Loaded(_) => out.push_str("Loaded"),
        op => out.push_str(&blank_ids(&format!("{op:?}"))),
    }
    out
}

impl IrGraph {
    pub(super) fn of(m: &Module) -> Self {
        let node = |v: &super::super::ir::Value| IrNode {
            label: label(v.ty, &v.op),
            guest: u32::try_from(v.offset).ok().filter(|&a| a != 0),
            operands: data_operands(m, &v.op),
        };
        let position = |v: &super::super::ir::ValueId| {
            let Op::Io(io) = &m.values[v.index()].op else { return None };
            match &io.op {
                IoOp::Export { target: ExportTarget::Pos(0), data, .. } if !data.is_empty() => Some(data.iter().map(|d| d.0).collect()),
                _ => None,
            }
        };
        Self {
            nodes: m.values.iter().map(node).collect(),
            position_exports: m.blocks.iter().flat_map(|b| &b.instructions).filter_map(position).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::blank_ids;

    #[test]
    fn only_value_and_block_ids_are_blanked() {
        let text = "Mem { after: EffectId(ValueId(12)), slot: SlotId(3), to: BlockId(4), k: 7 }";
        assert_eq!(blank_ids(text), "Mem { after: EffectId(ValueId(_)), slot: SlotId(3), to: BlockId(_), k: 7 }");
    }
}
