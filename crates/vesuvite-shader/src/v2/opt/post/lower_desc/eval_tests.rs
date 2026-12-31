//! What values of a lowered module come to in one lane.
use crate::v2::host::HostModule;
use crate::v2::ir::{BoolOp, CmpOp, EffectId, HostOp, IntOp, Op, PushKey, SysValue, ValueId};
use vesuvite_gpu_abi::push_plan::Kind;
use vesuvite_gpu_abi::view_record::{START_SHIFT, WORD_SHAPE, WORD_SLOT};

/// One lane, and the view it reads: where it starts in its descriptor, its stride, the descriptor's dwords.
#[derive(Clone, Copy, Default)]
pub(super) struct EvalEnv {
    pub(super) lid: u32,
    pub(super) wgid: u32,
    pub(super) shift: u32,
    pub(super) stride: u32,
    pub(super) len: u32,
}

pub(super) fn eval_u32(host: &HostModule, id: ValueId, env: EvalEnv) -> u32 {
    let v = &host.module.values[id.index()];
    match &v.op {
        Op::Bits(k) => *k as u32,
        Op::Sys(SysValue::LocalId(0)) => env.lid,
        Op::Sys(SysValue::WorkgroupId(0)) => env.wgid,
        Op::Bitcast(src) => eval_u32(host, *src, env),
        Op::Host(HostOp::PushWord { key: PushKey::Plan { kind: Kind::Slot, .. } }) => env.shift << START_SHIFT | 5,
        Op::Host(HostOp::TableWord { word, .. } | HostOp::HeapWord { word, .. }) => match usize::from(*word) {
            WORD_SLOT => env.shift << START_SHIFT | 5,
            WORD_SHAPE => env.stride,
            other => panic!("word {other} of a record"),
        },
        Op::Host(HostOp::BufferLen { .. }) => env.len,
        Op::Select { condition, yes, no } => {
            if eval_bool(host, *condition, env) {
                eval_u32(host, *yes, env)
            } else {
                eval_u32(host, *no, env)
            }
        }
        Op::Int(op, a) => {
            let s = a.as_slice();
            let x = eval_u32(host, s[0], env);
            let y = eval_u32(host, s[1], env);
            match op {
                IntOp::Add => x.wrapping_add(y),
                IntOp::Sub => x.wrapping_sub(y),
                IntOp::Mul => x.wrapping_mul(y),
                IntOp::MulHi { signed: false } => ((u64::from(x) * u64::from(y)) >> 32) as u32,
                IntOp::And => x & y,
                IntOp::Or => x | y,
                IntOp::Xor => x ^ y,
                IntOp::Lshr => x.wrapping_shr(y),
                IntOp::Shl => x.wrapping_shl(y),
                IntOp::Min { signed: false } => x.min(y),
                IntOp::Max { signed: false } => x.max(y),
                other => panic!("unexpected u32 IntOp {other:?}"),
            }
        }
        other => panic!("unexpected u32 op {other:?}"),
    }
}

pub(super) fn eval_bool(host: &HostModule, id: ValueId, env: EvalEnv) -> bool {
    let v = &host.module.values[id.index()];
    match &v.op {
        Op::Bits(k) => *k != 0,
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs, rhs: Some(r) }) => {
            eval_bool(host, *lhs, env) && eval_bool(host, *r, env)
        }
        Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs, rhs: Some(r) }) => {
            eval_bool(host, *lhs, env) || eval_bool(host, *r, env)
        }
        Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs, rhs: None }) => {
            !eval_bool(host, *lhs, env)
        }
        Op::Int(IntOp::Cmp { op, signed: false }, a) => {
            let x = eval_u32(host, a.as_slice()[0], env);
            let y = eval_u32(host, a.as_slice()[1], env);
            match op {
                CmpOp::Eq => x == y,
                CmpOp::Lg => x != y,
                CmpOp::Lt => x < y,
                CmpOp::Le => x <= y,
                CmpOp::Gt => x > y,
                CmpOp::Ge => x >= y,
                other => panic!("unexpected CmpOp {other:?}"),
            }
        }
        other => panic!("unexpected bool op {other:?}"),
    }
}

/// What keeps the value of the load `load`: false gives zero instead. `None` if nothing stands between the load and its readers.
pub(super) fn kept_if(host: &HostModule, load: ValueId) -> Option<ValueId> {
    let values = &host.module.values;
    let loaded = |v: ValueId| matches!(values[v.index()].op, Op::Loaded(EffectId(e)) if e == load);
    values.iter().find_map(|v| match v.op {
        Op::Select { condition, yes, no } if loaded(yes) && is_zero(host, no) => Some(condition),
        _ => None,
    })
}

/// The load `load` gives its value in the lane `inside` and zero in the lane `outside`.
pub(super) fn assert_kept_only_inside(host: &HostModule, load: ValueId, inside: EvalEnv, outside: EvalEnv) {
    let kept = kept_if(host, load).expect("a load that may read past its view gives zero there");
    assert!(eval_bool(host, kept, inside), "a load inside its view loses its value");
    assert!(!eval_bool(host, kept, outside), "a load past the end of its view keeps what it read");
}

fn is_zero(host: &HostModule, id: ValueId) -> bool {
    match &host.module.values[id.index()].op {
        Op::Bits(0) => true,
        Op::Compose(parts) => !parts.is_empty() && parts.iter().all(|&p| is_zero(host, p)),
        _ => false,
    }
}
