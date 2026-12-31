use super::tests::host_from;
use super::*;
use crate::HwStage;
use crate::v2::cfg::Edge;
use crate::v2::wave::build::*;

/// Loop fixtures whose counters start at 0 and step by 1, with one lane running them.
pub(super) struct Loops {
    pub(super) b: Build,
    pub(super) zero: ValueId,
    pub(super) one: ValueId,
}

#[derive(Clone, Copy)]
pub(super) struct TopTested {
    pub(super) head: usize,
    pub(super) test: usize,
    pub(super) cont: usize,
    pub(super) merge: usize,
    pub(super) i: ValueId,
}

impl Loops {
    pub(super) fn new(stage: HwStage, guest: Width) -> Self {
        let size = (stage == HwStage::Cs).then_some([guest.lanes(), 1, 1]);
        let mut b = Build::new(stage, guest, size);
        if stage == HwStage::Cs { b.m.lds_bytes = 4; }
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        Self { b, zero, one }
    }

    pub(super) fn k(&mut self, k: u32) -> ValueId {
        self.b.value(0, Ty::U32, Op::Bits(u64::from(k)))
    }

    pub(super) fn user(&mut self, n: u8) -> ValueId {
        self.b.value(0, Ty::U32, Op::Input(Input::UserSgpr(n)))
    }

    /// Whether user SGPR `n` is zero.
    pub(super) fn flag(&mut self, n: u8) -> ValueId {
        let word = self.user(n);
        self.b.value(0, Ty::BOOL, cmp_eq(word, self.zero))
    }

    pub(super) fn bool(&mut self, at: usize, op: Op) -> ValueId {
        self.b.value(at, Ty::BOOL, op)
    }

    pub(super) fn edge(to: usize) -> Edge {
        Edge { to: BlockId(to), exec: ExecMask(ValueId(0)) }
    }

    pub(super) fn end(&mut self, at: usize, term: fn(Edge) -> Terminator, to: usize) {
        self.b.m.blocks[at].terminator = term(Self::edge(to));
    }

    /// Close the counter `i` of `head`: 0 from `from`, `i + 1` from every one of `backs`.
    pub(super) fn count(&mut self, head: usize, i: ValueId, from: (usize, usize), backs: &[(usize, usize)]) {
        let next = self.b.value(head, Ty::U32, Op::Int(IntOp::Add, args(&[i, self.one])));
        let mut arms = vec![(edge_id(from.0, from.1), self.zero)];
        arms.extend(backs.iter().map(|&(b, s)| (edge_id(b, s), next)));
        self.b.set_phi(i, arms);
    }

    /// `for (i = 0; cond(i); i++)` entered from `from`; the merge is left open. `cond` gives the test and whether its true leaves.
    pub(super) fn top_tested(&mut self, from: usize, cond: impl FnOnce(&mut Self, usize, ValueId) -> (ValueId, bool)) -> TopTested {
        let [head, test, brk, cont, merge] = [(); 5].map(|_| self.b.block());
        self.b.jump(from, head);
        let i = self.b.phi(head, Ty::U32);
        self.b.jump(head, test);
        let (c, leave_yes) = cond(self, test, i);
        let (yes, no) = if leave_yes { (brk, cont) } else { (cont, brk) };
        self.b.branch(test, c, yes, no);
        self.end(brk, Terminator::Break, merge);
        self.end(cont, Terminator::Continue, head);
        self.count(head, i, (from, 0), &[(cont, 0)]);
        TopTested { head, test, cont, merge, i }
    }

    /// `for (i = 0; i < n; i++)`.
    pub(super) fn below(&mut self, from: usize, n: ValueId) -> TopTested {
        self.top_tested(from, |l, at, i| (l.bool(at, cmp_lt(i, n)), false))
    }

    /// Put `inner`, already entered from the outer test, between that test and the outer continuing block.
    pub(super) fn nest(&mut self, outer: TopTested, build: impl FnOnce(&mut Self, usize) -> usize) {
        let entry = self.b.block();
        let Terminator::If { yes, .. } = &mut self.b.m.blocks[outer.test].terminator else { panic!() };
        yes.to = BlockId(entry);
        let last = build(self, entry);
        self.b.jump(last, outer.cont);
    }

    /// `outer` around `inner`, whose every pass first returns from the shader when `leave`; both tests stay on true. Gives the return block.
    pub(super) fn nest_with_return(
        &mut self,
        outer: TopTested,
        inner: impl FnOnce(&mut Self, usize) -> TopTested,
        leave: impl FnOnce(&mut Self, usize) -> ValueId,
    ) -> usize {
        let (ret, gate) = (self.b.block(), self.b.block());
        self.nest(outer, |l, entry| {
            let inner = inner(l, entry);
            l.b.jump(inner.head, gate);
            let leave = leave(l, gate);
            l.b.branch(gate, leave, ret, inner.test);
            let at = BlockId;
            let exit = |t: &TopTested, next: usize| {
                let Terminator::If { no, .. } = l.b.m.blocks[t.test].terminator else { panic!() };
                StructuredNode::If { header: at(t.test), yes: Vec::new(), no: vec![StructuredNode::Break(no.to)], merge: at(next) }
            };
            let nested = StructuredNode::Loop {
                header: at(inner.head),
                body: vec![
                    StructuredNode::If { header: at(gate), yes: vec![StructuredNode::Return(at(ret))], no: Vec::new(), merge: at(inner.test) },
                    exit(&inner, inner.cont),
                    StructuredNode::Continue(at(inner.cont)),
                ],
                exit: Vec::new(),
                continuing: at(inner.cont),
                merge: at(inner.merge),
            };
            let body = vec![
                exit(&outer, entry),
                StructuredNode::Block(at(entry)),
                nested,
                StructuredNode::Block(at(inner.merge)),
                StructuredNode::Continue(at(outer.cont)),
            ];
            l.regions(outer.head, body, outer.cont, outer.merge);
            inner.merge
        });
        ret
    }

    /// The shader is one top-level loop, entered from block 0 and followed by its merge.
    pub(super) fn regions(&mut self, head: usize, body: Vec<StructuredNode>, cont: usize, merge: usize) {
        self.b.m.regions = vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Loop { header: BlockId(head), body, exit: Vec::new(), continuing: BlockId(cont), merge: BlockId(merge) },
            StructuredNode::Return(BlockId(merge)),
        ];
    }

    /// Thread the effect chain, store `out` in `last`, and verify.
    pub(super) fn done(mut self, last: usize, out: ValueId) -> HostModule {
        for k in 1..self.b.m.blocks.len() { self.b.effect_phi(k); }
        let zero = self.zero;
        if self.b.m.stage == HwStage::Cs { self.b.effect(last, |a| lds_store(a, zero, out)); } else { self.b.effect(last, |a| export(a, out)); }
        self.b.close_effect_phis();
        self.b.m.verify().unwrap_or_else(|e| panic!("{e:?}"));
        host_from(self.b.m)
    }
}

pub(super) fn loop_at(m: &Module, head: usize) -> (&[StructuredNode], BlockId, BlockId) {
    fn find(nodes: &[StructuredNode], head: BlockId) -> Option<(&[StructuredNode], BlockId, BlockId)> {
        nodes.iter().find_map(|n| match n {
            StructuredNode::Loop { header, body, continuing, merge, .. } if *header == head => Some((&body[..], *continuing, *merge)),
            StructuredNode::Loop { body, exit, .. } => find(body, head).or_else(|| find(exit, head)),
            StructuredNode::If { yes, no, .. } => find(yes, head).or_else(|| find(no, head)),
            _ => None,
        })
    }
    find(&m.regions, BlockId(head)).expect("loop region")
}

pub(super) fn proven(m: &Module, head: usize) -> Option<u32> {
    let (body, continuing, merge) = loop_at(m, head);
    let incoming = m.blocks.iter().enumerate().flat_map(|(from, b)| {
        b.terminator.edges().filter(|e| e.to.0 == head).map(move |_| BlockId(from))
    });
    proven_passes(m, &Dominance::forward(m), body, BlockId(head), continuing, merge, incoming)
}

/// Runs one lane of a fixture; how often each block ran, or `None` when it has not returned after `fuel` blocks.
pub(super) fn run_lane(m: &Module, user: &[u32], fuel: usize) -> Option<Vec<u32>> {
    let mut vals = vec![0u64; m.values.len()];
    let mut runs = vec![0u32; m.blocks.len()];
    let (mut at, mut via) = (m.entry, None);
    for _ in 0..fuel {
        runs[at.0] += 1;
        let blk = &m.blocks[at.0];
        let phis: Vec<(ValueId, u64)> = blk.instructions.iter().filter_map(|&id| match &m.values[id.index()].op {
            Op::Phi(arms) if m.values[id.index()].ty != Ty::Effect => {
                let (_, arg) = arms.iter().find(|(e, _)| Some(*e) == via).expect("arm of the taken edge");
                Some((id, vals[arg.index()]))
            }
            _ => None,
        }).collect();
        for (id, v) in phis { vals[id.index()] = v; }
        for &id in &blk.instructions {
            if let Some(v) = eval(m, &m.values[id.index()], &vals, user) { vals[id.index()] = v; }
        }
        let (successor, to) = match blk.terminator {
            Terminator::Jump(e) | Terminator::Break(e) | Terminator::Continue(e) => (0, e.to),
            Terminator::If { condition, yes, .. } if vals[condition.index()] != 0 => (0, yes.to),
            Terminator::If { no, .. } => (1, no.to),
            Terminator::Return => return Some(runs),
            Terminator::Switch { .. } => panic!("no fixture switches"),
        };
        via = Some(EdgeId { from: at, successor });
        at = to;
    }
    None
}

fn eval(m: &Module, val: &Value, vals: &[u64], user: &[u32]) -> Option<u64> {
    let v = |id: &ValueId| vals[id.index()];
    let word = val.ty == Ty::U32;
    let out = match &val.op {
        Op::Phi(_) => return None,
        _ if val.ty == Ty::Effect => return None,
        Op::EntryExec => 1,
        Op::Bits(b) => *b,
        Op::Input(Input::UserSgpr(n)) => u64::from(user[usize::from(*n)]),
        Op::Select { condition, yes, no } => if v(condition) != 0 { v(yes) } else { v(no) },
        Op::Bitcast(x) | Op::Extract { value: x, index: 0 } => v(x),
        Op::Int(op, a) => {
            let (x, y) = (v(&a.as_slice()[0]), a.as_slice().get(1).map_or(0, v));
            match op {
                IntOp::Add => x.wrapping_add(y),
                IntOp::And => x & y,
                IntOp::Cmp { op: CmpOp::Lt, signed: false } => u64::from(x < y),
                IntOp::Cmp { op: CmpOp::Ge, signed: false } => u64::from(x >= y),
                IntOp::Cmp { op: CmpOp::Eq, .. } => u64::from(x == y),
                IntOp::Cmp { op: CmpOp::Lg, .. } => u64::from(x != y),
                other => panic!("no fixture uses {other:?}"),
            }
        }
        Op::Mask(op, a) => {
            let (x, y) = (v(&a.as_slice()[0]), a.as_slice().get(1).map_or(0, v));
            match op {
                MaskOp::And => x & y,
                MaskOp::Or => x | y,
                MaskOp::AndN2 => x & !y,
                MaskOp::Ballot | MaskOp::ToBits | MaskOp::FromBits | MaskOp::Any | MaskOp::LaneBit => x,
                other => panic!("no fixture uses {other:?}"),
            }
        }
        Op::Host(HostOp::BoolLogic { op, lhs, rhs }) => match op {
            BoolOp::Not => u64::from(v(lhs) == 0),
            BoolOp::And => v(lhs) & v(rhs.as_ref()?),
            BoolOp::Or => v(lhs) | v(rhs.as_ref()?),
        },
        Op::Host(HostOp::SubgroupAny { exec: x } | HostOp::SubgroupAnyBool { pred: x } | HostOp::SubgroupBallot { pred: x } | HostOp::LaneBit { mask: x, .. }) => v(x),
        other => panic!("no fixture uses {other:?} in {:?}", m.stage),
    };
    Some(if word { out & 0xffff_ffff } else { out })
}
