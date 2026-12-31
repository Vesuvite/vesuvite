//! Reads of the wave's first lane that the lanes really need: the value goes round through shared memory, behind one group barrier.
use super::super::cfg::Dominance;
use super::super::ir::{
    Address, Args, BarrierScope, CmpOp, EffectId, ExecMask, FxSet, IntOp, IoAccess, IoOp, MaskOp, MemAccess, MemFlags, MemOp, MemSpace,
    Module, Op, SysValue, Ty, Value, ValueId,
};
use super::super::wave::barriers::Uniformity;
use super::output_counts::follow;

/// Shared memory every stage's device limit leaves a module.
const SHARED: u32 = 28 * 1024;

/// The reads of one block that travel together, and the place in it where they do.
struct Round {
    block: usize,
    at: usize,
    reads: Vec<(ValueId, ValueId)>,
}

struct Writer<'m> {
    m: &'m mut Module,
    offset: usize,
    new: Vec<ValueId>,
}

impl Writer<'_> {
    fn value(&mut self, ty: Ty, op: Op) -> ValueId {
        self.m.values.push(Value { offset: self.offset, ty, op, guard: None });
        let id = ValueId(self.m.values.len() as u32 - 1);
        self.new.push(id);
        id
    }

    fn word(&mut self, k: u64) -> ValueId {
        self.value(Ty::U32, Op::Bits(k))
    }

    fn int(&mut self, op: IntOp, a: ValueId, b: ValueId) -> ValueId {
        self.value(Ty::U32, Op::Int(op, Args::new(&[a, b])))
    }

    fn shared(&mut self, after: ValueId, op: MemOp, address: ValueId, data: &[ValueId], lanes: ValueId) -> ValueId {
        let access = MemAccess {
            after: EffectId(after),
            op,
            space: MemSpace::Lds,
            descriptor: None,
            sampler: None,
            address: Address::Lds { address, offsets: [0, 0] },
            data: Args::new(data),
            result: (op == MemOp::Load).then_some(Ty::U32),
            format: None,
            dmask: 0,
            flags: MemFlags::default(),
            lanes: ExecMask(lanes),
            guard: None,
            view: None,
        };
        self.value(Ty::Effect, Op::Mem(Box::new(access)))
    }
}

/// Whether `of` is made of one of `on` inside their block.
fn depends(m: &Module, of: ValueId, on: &FxSet<ValueId>, inside: &FxSet<ValueId>) -> bool {
    let (mut seen, mut work) = (FxSet::default(), vec![of]);
    while let Some(v) = work.pop() {
        if on.contains(&v) {
            return true;
        }
        if inside.contains(&v) && seen.insert(v) {
            let value = &m.values[v.index()];
            value.op.for_each_operand(|o| work.push(o));
        }
    }
    false
}

/// Sends each of `reads`, a read of the first of all lanes with the value it reads, through shared memory where every wave of the group comes by.
/// The wave's module means what it did.
pub(super) fn through_shared_memory(m: &mut Module, reads: &[(ValueId, ValueId)]) {
    let uniform = Uniformity::analyze(m);
    let dom = Dominance::forward(m);
    let mut rounds: Vec<Round> = Vec::new();
    for b in (0..m.blocks.len()).filter(|&b| uniform.block[b] && dom.reachable(b)) {
        let inside: FxSet<ValueId> = m.blocks[b].instructions.iter().copied().collect();
        let mut open: Option<Round> = None;
        let mut sent: FxSet<ValueId> = FxSet::default();
        for (i, &id) in m.blocks[b].instructions.iter().enumerate() {
            let Some(&(read, source)) = reads.iter().find(|r| r.0 == id) else {
                continue;
            };
            if m.values[read.index()].ty != Ty::U32 {
                continue;
            }
            // A round leaves at its last read, so nothing may ask an earlier one before that.
            let asked = open.as_ref().is_some_and(|r: &Round| m.blocks[b].instructions[r.at..=i].iter().any(|&v| v != read && depends(m, v, &sent, &inside) && !sent.contains(&v)));
            if asked || depends(m, source, &sent, &inside) {
                rounds.extend(open.take());
                sent.clear();
            }
            sent.insert(read);
            let round = open.get_or_insert(Round { block: b, at: i, reads: Vec::new() });
            round.at = i;
            round.reads.push((read, source));
        }
        rounds.extend(open);
    }
    let waves = m.workgroup_size.map_or(0, |d| d.iter().product::<u32>()).div_ceil(m.guest.lanes());
    let words: u32 = rounds.iter().map(|r| r.reads.len() as u32 * waves).sum();
    let base = m.lds_bytes.next_multiple_of(4);
    if words == 0 || base + words * 4 > SHARED {
        return;
    }
    m.lds_bytes = base + words * 4;
    let everyone = m.blocks[m.entry.0].exec.0;
    let mut next = base;
    // From the back, so that places in front stay where they are.
    for round in rounds.into_iter().rev() {
        let instructions = &m.blocks[round.block].instructions;
        let effect = |v: &&ValueId| m.values[v.index()].ty == Ty::Effect;
        let Some(before) = instructions[..round.at].iter().rev().find(effect).copied() else { continue };
        let after = instructions[round.at..].iter().find(effect).copied();
        let offset = m.values[round.reads[0].0.index()].offset;
        let mut w = Writer { m, offset, new: Vec::new() };
        let (zero, low, high) = (w.word(0), w.value(Ty::Mask, Op::Bits(0xffff_ffff)), w.value(Ty::Mask, Op::Bits(0xffff_ffff << 32)));
        let lane = w.value(Ty::U32, Op::Mask(MaskOp::Mbcnt { high: false }, Args::new(&[low, zero])));
        let lane = w.value(Ty::U32, Op::Mask(MaskOp::Mbcnt { high: true }, Args::new(&[high, lane])));
        let first = w.value(Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[lane, zero])));
        let first = w.value(Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[first])));
        let wave = w.value(Ty::U32, Op::Sys(SysValue::WaveInGroup));
        let four = w.word(4);
        let wave = w.int(IntOp::Mul, wave, four);
        let mut chain = before;
        let mut places = Vec::new();
        for &(_, source) in &round.reads {
            let base = w.word(u64::from(next));
            next += waves * 4;
            let place = w.int(IntOp::Add, base, wave);
            places.push(place);
            chain = w.shared(chain, MemOp::Store, place, &[source], first);
        }
        let barrier = IoAccess { after: EffectId(chain), op: IoOp::Barrier { scope: BarrierScope::Workgroup }, lanes: ExecMask(everyone), guard: None };
        chain = w.value(Ty::Effect, Op::Io(Box::new(barrier)));
        let mut got = Vec::new();
        for &place in &places {
            chain = w.shared(chain, MemOp::Load, place, &[], everyone);
            got.push(w.value(Ty::U32, Op::Loaded(EffectId(chain))));
        }
        let new = w.new;
        // The chain below, but not the new accesses themselves, comes after the last load.
        follow(m, round.block, before, chain, after);
        for (&(read, _), &got) in round.reads.iter().zip(&got) {
            m.replace_all_uses(read, got);
        }
        m.blocks[round.block].instructions.splice(round.at..round.at, new);
    }
}
