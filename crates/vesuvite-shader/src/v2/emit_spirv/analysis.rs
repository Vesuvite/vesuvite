//! G: entry liveness and extract-only composite analysis.
use super::super::cfg::Terminator;
use super::super::host::HostLivenessOpts;
use super::super::ir::{Op, Scalar, Ty, ValueId};
use super::super::schedule::{Action, predicate_parts};
use super::super::wave::dependence::LaneSet;
use super::Ctx;

fn exact_bitcast_ty(ty: Ty, native_half: bool) -> bool {
    match ty {
        Ty::S(Scalar::U32 | Scalar::F32 | Scalar::U64 | Scalar::F64) => true,
        Ty::S(Scalar::F16) => native_half,
        Ty::V(Scalar::U32 | Scalar::F32 | Scalar::U64 | Scalar::F64, 2..=4) => true,
        Ty::V(Scalar::F16, 2..=4) => native_half,
        _ => false,
    }
}

impl Ctx<'_> {
    /// Values the entry reads.
    pub(super) fn liveness(&mut self) {
        let m = self.m;
        let host = self.plan.host();
        self.live = host.entry_liveness(HostLivenessOpts::EMIT, Some(&self.value_block));

        let n = m.values.len();
        let mut extract_only = vec![false; n];
        for (i, v) in m.values.iter().enumerate() {
            if self.live[i]
                && matches!(v.ty, Ty::V(s, k) if s != Scalar::Bool && k >= 2)
                && matches!(v.op, Op::Loaded(_) | Op::Compose(_))
            {
                extract_only[i] = true;
            }
        }
        let clear = |flags: &mut [bool], id: ValueId| {
            if let Some(slot) = flags.get_mut(id.index()) {
                *slot = false;
            }
        };
        for (i, value) in m.values.iter().enumerate() {
            if !self.live[i] && value.ty != Ty::Effect {
                continue;
            }
            if let Op::Extract { value: src, index } = &value.op {
                let direct = matches!(
                    m.values[src.index()].ty,
                    Ty::V(s, k) if value.ty == Ty::S(s) && usize::from(*index) < usize::from(k)
                );
                if !direct {
                    clear(&mut extract_only, *src);
                }
                continue;
            }
            for u in value.op.operands() {
                clear(&mut extract_only, u);
            }
        }
        for block in &m.blocks {
            clear(&mut extract_only, block.exec.0);
            match &block.terminator {
                Terminator::If { condition, .. } => clear(&mut extract_only, *condition),
                Terminator::Switch { selector, .. } => clear(&mut extract_only, *selector),
                _ => {}
            }
        }
        for a in &host.lowered_serial_atomics {
            clear(&mut extract_only, a.broadcast_old);
        }
        let mut non_extract_loaded = vec![false; n];
        for (i, value) in m.values.iter().enumerate() {
            if self.live[i]
                && let Op::Loaded(effect) = &value.op
                && !extract_only[i]
            {
                non_extract_loaded[effect.0.index()] = true;
            }
        }
        for (i, value) in m.values.iter().enumerate() {
            if let Op::Mem(a) = &value.op
                && matches!(a.result, Some(Ty::V(s, k)) if s != Scalar::Bool && k >= 2)
                && !non_extract_loaded[i]
            {
                extract_only[i] = true;
            }
        }
        self.extract_only = extract_only;
        self.analyze_bitcasts();
    }

    fn analyze_bitcasts(&mut self) {
        let m = self.m;
        let host = self.plan.host();
        let n = m.values.len();
        let peelable = |id: ValueId| -> Option<ValueId> {
            let i = id.index();
            let v = m.values.get(i)?;
            if !self.live[i] || v.guard.is_some() || !exact_bitcast_ty(v.ty, self.native_half) {
                return None;
            }
            let Op::Bitcast(src) = v.op else { return None };
            let sv = m.values.get(src.index())?;
            if !self.live[src.index()]
                || self.value_block(src).is_none()
                || !exact_bitcast_ty(sv.ty, self.native_half)
                || v.ty.bits() != sv.ty.bits()
                || self.slice_of(id) != self.slice_of(src)
            {
                return None;
            }
            Some(src)
        };
        let mut bitcast_peel = vec![None; n];
        for i in 0..n {
            let id = ValueId(i as u32);
            let Some(first) = peelable(id) else { continue };
            let mut cur = first;
            for _ in 0..32 {
                let Some(next) = peelable(cur) else { break };
                if next == cur || next == id {
                    break;
                }
                cur = next;
            }
            if cur != first {
                bitcast_peel[i] = Some(cur);
            }
        }
        let mut bitcast_used = vec![false; n];
        let mark = |flags: &mut [bool], id: ValueId| {
            if let Some(slot) = flags.get_mut(id.index()) {
                *slot = true;
            }
        };
        for (i, value) in m.values.iter().enumerate() {
            if !self.live[i] && value.ty != Ty::Effect {
                continue;
            }
            if let Some(origin) = bitcast_peel[i] {
                mark(&mut bitcast_used, origin);
            } else {
                value.op.for_each_operand(|u| mark(&mut bitcast_used, u));
            }
            if let Some(g) = value.guard {
                mark(&mut bitcast_used, g.0);
            }
            if !host.lowering_meta.predicates_lowered && matches!(value.op, Op::Mem(_) | Op::Io(_)) {
                let (masks, guard) = predicate_parts(m, ValueId(i as u32));
                for mask in masks {
                    mark(&mut bitcast_used, mask);
                }
                if let Some(g) = guard {
                    mark(&mut bitcast_used, g);
                }
            }
        }
        for block in &m.blocks {
            mark(&mut bitcast_used, block.exec.0);
            for edge in block.terminator.edges() {
                mark(&mut bitcast_used, edge.exec.0);
            }
            match &block.terminator {
                Terminator::If { condition, .. } => mark(&mut bitcast_used, *condition),
                Terminator::Switch { selector, .. } => mark(&mut bitcast_used, *selector),
                _ => {}
            }
        }
        host.for_each_metadata_value(|v| mark(&mut bitcast_used, v));
        for (&lo, &hi) in &host.high_twin {
            mark(&mut bitcast_used, lo);
            mark(&mut bitcast_used, hi);
        }
        for (&k, r) in &self.plan.route().pinned.reads {
            mark(&mut bitcast_used, k);
            mark(&mut bitcast_used, r.source);
            if let LaneSet::First(v) | LaneSet::Bit(v) = r.lanes {
                mark(&mut bitcast_used, v);
            }
        }
        for &k in self.plan.route().pinned.constants.keys() {
            mark(&mut bitcast_used, k);
        }
        for &v in &self.plan.execution().barriers.0 {
            mark(&mut bitcast_used, v);
        }
        for sb in &self.plan.schedule().blocks {
            for &s in &sb.steps {
                if s.action != Action::Compute {
                    mark(&mut bitcast_used, s.value);
                }
            }
        }
        self.casts.bitcast_peel = bitcast_peel;
        self.casts.bitcast_used = bitcast_used;
    }
}
