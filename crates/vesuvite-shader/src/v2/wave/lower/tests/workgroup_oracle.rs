//! Runs a lowered Wave32 host's IR (split, lane pairs or native) for one whole workgroup, invocation by invocation, in an adversarial order.
use std::collections::BTreeMap;

use super::*;
use crate::v2::ir::{Address, AtomicOp, BoolOp, MemAccess, MemOp, Scalar, ShuffleKind};
use crate::v2::opt::fold::{compare, eval_int};

const HOST: usize = 32;
const STEPS: usize = 4_000_000;

/// A value as up to four dwords; a guest mask is this lane's own bit, or in lane pairs the wave's 64 bits.
type Words = [u32; 4];

#[derive(Clone)]
struct Lane {
    block: usize,
    at: usize,
    vals: Vec<Words>,
    done: bool,
}

/// The memory a run leaves behind.
pub(super) struct Ran {
    pub(super) lds: Vec<u32>,
    pub(super) global: BTreeMap<u64, u32>,
    /// Pairs of accesses of one LDS dword, at least one a write, by two lanes no barrier orders: not both atomic, or a load
    /// and a write of one subgroup. The other half's idle round may load atomically while this half stores.
    pub(super) races: usize,
}

/// One access of an LDS dword since the last workgroup barrier; `handed`: its lane's subgroup has crossed a barrier since.
struct Touch {
    lane: usize,
    write: bool,
    atomic: bool,
    handed: bool,
}

/// One store's effect on a dword, `(old & keep) | put`, not yet visible to other lanes.
struct Landing {
    dword: usize,
    keep: u32,
    put: u32,
}

struct Machine<'m> {
    m: &'m Module,
    host: &'m HostModule,
    lanes: Vec<Lane>,
    lds: Vec<u32>,
    global: BTreeMap<u64, u32>,
    vote: u32,
    per_wave_vote: bool,
    seed: u64,
    touched: BTreeMap<usize, Vec<Touch>>,
    races: usize,
    /// Per lane, the LDS stores a barrier must still order: until then they land at any time, in program order per dword only.
    pending: Vec<Vec<Landing>>,
}

/// Runs `host` over `lds` and `global`, in which every buffer view starts at 0; panics where a host may hang: a subgroup or workgroup op only some of its invocations reach.
pub(super) fn run_workgroup(host: &HostModule, seed: u64, lds: &[u32], global: &BTreeMap<u64, u32>) -> Ran {
    let m = &host.module;
    let size = host.physical.or(m.workgroup_size).expect("compute").into_iter().product::<u32>() as usize;
    let mut lds = lds.to_vec();
    lds.resize(m.lds_bytes as usize / 4, 0);
    let lane = Lane { block: m.entry.0, at: 0, vals: vec![[0; 4]; m.values.len()], done: false };
    let per_wave_vote = host.vote_per_wave();
    let mut run = Machine { m, host, lanes: vec![lane; size], lds, global: global.clone(), vote: 0, per_wave_vote, seed, touched: BTreeMap::new(), races: 0, pending: Vec::new() };
    run.pending.resize_with(size, Vec::new);
    for _ in 0..STEPS {
        if run.lanes.iter().all(|l| l.done) {
            run.land_all(0..size);
            return Ran { lds: run.lds, global: run.global, races: run.races };
        }
        if !run.step() {
            run.stuck();
        }
    }
    panic!("the workgroup did not finish in {STEPS} steps");
}

impl Machine<'_> {
    fn random(&mut self, n: usize) -> usize {
        self.seed = self.seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
        ((self.seed >> 33) as usize) % n
    }

    fn next_op(&self, i: usize) -> Option<&Op> {
        let l = &self.lanes[i];
        let id = self.m.blocks[l.block].instructions.get(l.at)?;
        Some(&self.m.values[id.index()].op)
    }

    /// The invocations that must arrive together at lane `i`'s next instruction; empty for one a lane runs alone.
    fn gang(&self, i: usize) -> std::ops::Range<usize> {
        let subgroup = i / HOST * HOST..i / HOST * HOST + HOST;
        match self.next_op(i) {
            Some(Op::Host(HostOp::WorkgroupBarrier { scope: HostScope::Subgroup, .. })) => subgroup,
            Some(Op::Host(HostOp::WorkgroupBarrier { .. })) | Some(Op::Io(_)) => 0..self.lanes.len(),
            Some(Op::Host(
                HostOp::SubgroupAny { .. }
                | HostOp::SubgroupAnyBool { .. }
                | HostOp::SubgroupBallot { .. }
                | HostOp::SubgroupBroadcast { .. }
                | HostOp::SubgroupBroadcastFirst { .. }
                | HostOp::SubgroupIAdd { .. }
                | HostOp::Shuffle { .. }
                | HostOp::PairRead { .. }
                | HostOp::Elect,
            )) => subgroup,
            _ => 0..0,
        }
    }

    /// Lands lane `i`'s first pending store to `dword`, if any.
    fn land(&mut self, i: usize, dword: usize) -> bool {
        let Some(k) = self.pending[i].iter().position(|l| l.dword == dword) else { return false };
        let l = self.pending[i].remove(k);
        self.lds[dword] = self.lds[dword] & l.keep | l.put;
        true
    }

    /// Lands one random pending store of a random one of `lanes`.
    fn land_one(&mut self, lanes: &[usize]) {
        let i = lanes[self.random(lanes.len())];
        if !self.pending[i].is_empty() {
            let k = self.random(self.pending[i].len());
            self.land(i, self.pending[i][k].dword);
        }
    }

    fn land_all(&mut self, lanes: std::ops::Range<usize>) {
        let mut left: Vec<usize> = lanes.collect();
        loop {
            left.retain(|&i| !self.pending[i].is_empty());
            if left.is_empty() {
                return;
            }
            self.land_one(&left);
        }
    }

    /// Runs one random invocation, or one gang whose every member arrived, for a while; `false` when none can move.
    fn step(&mut self) -> bool {
        if self.random(8) == 0 {
            let all: Vec<usize> = (0..self.lanes.len()).collect();
            self.land_one(&all);
        }
        let first = self.random(self.lanes.len());
        for k in 0..self.lanes.len() {
            let i = (first + k) % self.lanes.len();
            if self.lanes[i].done {
                continue;
            }
            let gang = self.gang(i);
            if gang.is_empty() {
                for _ in 0..1 + self.random(24) {
                    if self.lanes[i].done || !self.gang(i).is_empty() {
                        break;
                    }
                    self.advance(i);
                }
                return true;
            }
            let here = (self.lanes[i].block, self.lanes[i].at);
            if gang.clone().all(|j| !self.lanes[j].done && (self.lanes[j].block, self.lanes[j].at) == here) {
                self.collective(gang);
                return true;
            }
        }
        false
    }

    fn stuck(&self) -> ! {
        let waiting: Vec<_> = self.lanes.iter().map(|l| (!l.done).then_some((l.block, l.at))).collect();
        panic!("a barrier or subgroup op that only some of its invocations reach: {waiting:?}");
    }

    fn bits(&self, i: usize, v: ValueId) -> u64 {
        let w = self.lanes[i].vals[v.index()];
        u64::from(w[0]) | u64::from(w[1]) << 32
    }

    fn word(&self, i: usize, v: ValueId) -> u32 {
        self.lanes[i].vals[v.index()][0]
    }

    fn collective(&mut self, gang: std::ops::Range<usize>) {
        let l = &self.lanes[gang.start];
        let id = self.m.blocks[l.block].instructions[l.at];
        let word = |s: &Self, i: usize, v: ValueId| s.word(i, v);
        let out: Vec<Words> = match self.m.values[id.index()].op {
            Op::Host(HostOp::SubgroupAny { exec: p } | HostOp::SubgroupAnyBool { pred: p }) => {
                let any = gang.clone().any(|i| word(self, i, p) != 0);
                vec![[u32::from(any), 0, 0, 0]; HOST]
            }
            Op::Host(HostOp::SubgroupBallot { pred }) => {
                let ballot = gang.clone().fold(0, |b, i| b | u32::from(word(self, i, pred) != 0) << (i % HOST));
                vec![[ballot, 0, 0, 0]; HOST]
            }
            Op::Host(HostOp::SubgroupBroadcast { value, lane }) => {
                let from: Vec<u32> = gang.clone().map(|i| word(self, i, lane)).collect();
                assert!(from.iter().all(|&l| l == from[0]) && (from[0] as usize) < HOST, "a broadcast from lanes {from:?}");
                vec![self.lanes[gang.start + from[0] as usize].vals[value.index()]; HOST]
            }
            Op::Host(HostOp::SubgroupBroadcastFirst { value }) => vec![self.lanes[gang.start].vals[value.index()]; HOST],
            // One guest lane's value for the whole wave: the named lane's, else the first of `exec`, lane 0 when that is empty.
            Op::Host(HostOp::PairRead { lo, hi, lane, exec }) => {
                let first = exec.map_or(0, |e| (self.bits(gang.start, e).trailing_zeros() % 64) as usize);
                let from = lane.map_or(first, |l| word(self, gang.start, l) as usize % 64);
                vec![self.lanes[gang.start + from % HOST].vals[if from < HOST { lo } else { hi }.index()]; HOST]
            }
            Op::Host(HostOp::SubgroupIAdd { scan, value }) => {
                let terms: Vec<u32> = gang.clone().map(|i| word(self, i, value)).collect();
                let sum = |n: usize| terms[..n].iter().fold(0u32, |a, &b| a.wrapping_add(b));
                (0..HOST).map(|k| [sum(if scan { k } else { HOST }), 0, 0, 0]).collect()
            }
            Op::Host(HostOp::Shuffle { kind: ShuffleKind::Idx, value, lane }) => gang
                .clone()
                .map(|i| {
                    let from = word(self, i, lane) as usize;
                    assert!(from < HOST, "a shuffle from lane {from}");
                    self.lanes[gang.start + from].vals[value.index()]
                })
                .collect(),
            Op::Host(HostOp::WorkgroupBarrier { scope: HostScope::Subgroup, .. }) => {
                self.land_all(gang.clone());
                self.touched.values_mut().flatten().filter(|t| gang.contains(&t.lane)).for_each(|t| t.handed = true);
                vec![[0; 4]; HOST]
            }
            Op::Host(HostOp::WorkgroupBarrier { .. }) | Op::Io(_) => {
                self.land_all(gang.clone());
                self.touched.clear();
                vec![[0; 4]; gang.len()]
            }
            Op::Host(HostOp::Elect) => (0..HOST).map(|k| [u32::from(k == 0), 0, 0, 0]).collect(),
            _ => vec![[0; 4]; gang.len()],
        };
        for (i, w) in gang.zip(out) {
            self.lanes[i].vals[id.index()] = w;
            self.lanes[i].at += 1;
        }
    }

    fn advance(&mut self, i: usize) {
        let (block, at) = (self.lanes[i].block, self.lanes[i].at);
        let m = self.m;
        let insts = &m.blocks[block].instructions;
        let Some(&id) = insts.get(at) else {
            let to = match m.blocks[block].terminator {
                Terminator::Jump(e) | Terminator::Break(e) | Terminator::Continue(e) => e.to,
                Terminator::If { condition, yes, no } => if self.word(i, condition) != 0 { yes.to } else { no.to },
                Terminator::Return => {
                    self.lanes[i].done = true;
                    return;
                }
                Terminator::Switch { .. } => panic!("switch"),
            };
            let successor = m.blocks[block].terminator.edges().position(|e| e.to == to).expect("edge");
            let l = &mut self.lanes[i];
            let arms: Vec<(ValueId, Words)> = m.blocks[to.0]
                .instructions
                .iter()
                .filter_map(|&p| match &m.values[p.index()].op {
                    Op::Phi(arms) => {
                        let arm = arms.iter().find(|(e, _)| e.from.0 == block && e.successor == successor);
                        Some((p, l.vals[arm.expect("phi arm of the taken edge").1.index()]))
                    }
                    _ => None,
                })
                .collect();
            for (p, w) in arms {
                l.vals[p.index()] = w;
            }
            (l.block, l.at) = (to.0, 0);
            return;
        };
        let v = &m.values[id.index()];
        if !matches!(v.op, Op::Phi(_)) {
            let out = self.eval(i, id);
            self.lanes[i].vals[id.index()] = out;
        }
        self.lanes[i].at += 1;
    }

    fn eval(&mut self, i: usize, id: ValueId) -> Words {
        let m = self.m;
        let v = &m.values[id.index()];
        let one = |b: bool| [u32::from(b), 0, 0, 0];
        let wide = |x: u64| [x as u32, (x >> 32) as u32, 0, 0];
        let pairs = self.host.model == WaveModel::LanePairs;
        match &v.op {
            Op::EntryExec if pairs => wide(u64::MAX),
            Op::EntryExec => one(true),
            Op::Bits(k) if pairs => wide(*k),
            Op::Bits(k) if v.ty == Ty::Mask => one(k >> (i % 64) & 1 != 0),
            Op::Bits(k) => wide(*k),
            Op::Host(HostOp::LogicalIndex { half: 0 }) if self.host.model == WaveModel::LanePairs => [i as u32 / 32 * 64 + i as u32 % 32, 0, 0, 0],
            Op::Sys(SysValue::LocalId(0)) | Op::Host(HostOp::LogicalIndex { half: 0 }) => [i as u32, 0, 0, 0],
            Op::Host(HostOp::LogicalIndex { half: 1 }) => [i as u32 / 32 * 64 + i as u32 % 32 + 32, 0, 0, 0],
            Op::Sys(SysValue::LocalId(_)) => [0; 4],
            Op::Sys(SysValue::WaveInGroup) => [i as u32 / 64, 0, 0, 0],
            Op::Host(HostOp::GuestLaneId { half }) if pairs => [i as u32 % 32 + 32 * u32::from(*half), 0, 0, 0],
            Op::Host(HostOp::GuestLaneId { half: 0 }) => [i as u32 % 64, 0, 0, 0],
            Op::Host(HostOp::SubgroupLocalId) => [(i % HOST) as u32, 0, 0, 0],
            Op::Bitcast(x) => self.lanes[i].vals[x.index()],
            Op::Compose(parts) => {
                let mut words = parts.iter().flat_map(|&p| {
                    let bits = m.values[p.index()].ty.bits().filter(|b| b % 32 == 0).expect("whole dwords");
                    self.lanes[i].vals[p.index()].into_iter().take(bits as usize / 32)
                });
                std::array::from_fn(|_| words.next().unwrap_or(0))
            }
            Op::Extract { value, index } => {
                let (words, k) = (self.lanes[i].vals[value.index()], usize::from(*index));
                match m.values[value.index()].ty {
                    Ty::V(Scalar::U16, _) => [words[k / 2] >> (16 * (k % 2)) & 0xFFFF, 0, 0, 0],
                    _ => [words[k], 0, 0, 0],
                }
            }
            Op::Select { condition, yes, no } => {
                let pick = if self.word(i, *condition) != 0 { yes } else { no };
                self.lanes[i].vals[pick.index()]
            }
            Op::Int(IntOp::FindMsb { signed: false }, a) => {
                [self.word(i, a.as_slice()[0]).checked_ilog2().unwrap_or(u32::MAX), 0, 0, 0]
            }
            Op::Int(op @ (IntOp::Bfe { signed: true } | IntOp::PopCount | IntOp::FindLsb | IntOp::MulHi { signed: false }), a) => {
                let k: Vec<u32> = a.as_slice().iter().map(|&x| self.word(i, x)).collect();
                let word = match (op, &k[..]) {
                    (IntOp::PopCount, &[x]) => x.count_ones(),
                    (IntOp::MulHi { .. }, &[x, y]) => (u64::from(x) * u64::from(y) >> 32) as u32,
                    (IntOp::FindLsb, &[x]) => if x == 0 { u32::MAX } else { x.trailing_zeros() },
                    (_, &[x, at, n]) if n > 0 && at + n <= 32 => ((x << (32 - at - n)) as i32 >> (32 - n)) as u32,
                    _ => panic!("{op:?} of {k:?}"),
                };
                [word, 0, 0, 0]
            }
            Op::Int(op, a) => {
                let k: Vec<u64> = a.as_slice().iter().map(|&x| self.bits(i, x)).collect();
                let width = m.values[a.as_slice()[0].index()].ty.bits().expect("scalar");
                match *op {
                    IntOp::Cmp { op, signed } => one(compare(op, signed, width, k[0], k[1]).expect("ordered compare")),
                    op => wide(eval_int(op, &k, width).unwrap_or_else(|| panic!("{op:?}"))),
                }
            }
            // Lanes below this one, of all of them.
            Op::Mask(MaskOp::Mbcnt { high }, a) if m.values[a.as_slice()[0].index()].op == Op::Bits(u64::MAX) => {
                let lane = i as u32 % 64;
                let below = if *high { lane.saturating_sub(32) } else { lane.min(32) };
                [below + self.word(i, a.as_slice()[1]), 0, 0, 0]
            }
            Op::Mask(op, a) if pairs => {
                let b = |k: usize| self.bits(i, a.as_slice()[k]);
                wide(match op {
                    MaskOp::FromBits => b(0),
                    MaskOp::Not => !b(0),
                    MaskOp::And => b(0) & b(1),
                    MaskOp::Or => b(0) | b(1),
                    MaskOp::AndN2 => b(0) & !b(1),
                    other => panic!("{other:?}"),
                })
            }
            Op::Mask(op, a) => {
                let b = |k: usize| self.word(i, a.as_slice()[k]) != 0;
                one(match op {
                    MaskOp::LaneBit | MaskOp::Ballot => b(0),
                    MaskOp::Not => !b(0),
                    MaskOp::And => b(0) && b(1),
                    MaskOp::Or => b(0) || b(1),
                    MaskOp::AndN2 => b(0) && !b(1),
                    other => panic!("{other:?}"),
                })
            }
            Op::Host(HostOp::LaneBit { mask, half }) if pairs => one(self.bits(i, *mask) >> (i % 32 + 32 * usize::from(*half)) & 1 != 0),
            Op::Host(HostOp::LaneBit { mask, half: 0 }) => one(self.word(i, *mask) != 0),
            Op::Host(HostOp::BoolLogic { op, lhs, rhs }) => {
                let (a, b) = (self.word(i, *lhs) != 0, rhs.map(|r| self.word(i, r) != 0));
                one(match op {
                    BoolOp::Not => !a,
                    BoolOp::And => a && b.expect("rhs"),
                    BoolOp::Or => a || b.expect("rhs"),
                })
            }
            Op::Host(HostOp::BallotFindLsb { ballot }) => {
                let b = self.word(i, *ballot);
                assert_ne!(b, 0, "the first lane of an empty ballot");
                [b.trailing_zeros(), 0, 0, 0]
            }
            Op::Host(HostOp::BallotFindMsb { ballot }) => {
                let b = self.word(i, *ballot);
                assert_ne!(b, 0, "the last lane of an empty ballot");
                [31 - b.leading_zeros(), 0, 0, 0]
            }
            Op::Host(HostOp::VoteClear) => {
                self.vote = 0;
                [0; 4]
            }
            Op::Host(HostOp::VotePublish { take_yes, take_no, .. }) => {
                let shift = if self.per_wave_vote { i as u32 / 64 } else { 0 };
                let no = if self.per_wave_vote { 16 } else { 2 };
                let (yes, not) = (u32::from(self.word(i, *take_yes) != 0), u32::from(self.word(i, *take_no) != 0));
                self.vote |= (yes | not * no) << shift;
                [0; 4]
            }
            Op::Host(HostOp::VoteRead { .. }) => [self.vote, 0, 0, 0],
            Op::Loaded(e) => self.lanes[i].vals[e.0.index()],
            Op::Mem(a) => {
                let owner = self.host.half_origin.get(id.index()).map(|h| h.owner);
                // The loop over the addresses of a returning add makes one access for both halves of a round.
                let joint = a.space == MemSpace::Lds && matches!(a.op, MemOp::Atomic { op: AtomicOp::Add, returns: true });
                assert!(joint || !matches!(owner, Some(SliceOwner::Shared)), "lowering gives each half its own access");
                self.access(i, a, v.guard)
            }
            Op::EntryEffect | Op::Phi(_) | Op::Descriptor(_) => [0; 4],
            other => panic!("the oracle does not run {other:?}"),
        }
    }

    /// One access of one lane; a masked-out or out-of-bounds one does nothing and returns zero.
    fn access(&mut self, i: usize, a: &MemAccess, guard: Option<ExecMask>) -> Words {
        let on = |v: Option<ValueId>| v.is_none_or(|g| self.word(i, g) != 0);
        if !on(Some(a.lanes.0)) || !on(a.guard) || !on(guard.map(|g| g.0)) {
            return [0; 4];
        }
        let data: Vec<Words> = a.data.as_slice().iter().map(|d| self.lanes[i].vals[d.index()]).collect();
        let place = match a.address {
            Address::Lds { address, offsets } if a.op == MemOp::Store => {
                self.store(i, a, self.word(i, address), offsets, data[0]);
                return [0; 4];
            }
            Address::Lds { address, offsets: [offset, _] } => {
                let dword = (self.word(i, address).wrapping_add(u32::from(offset)) >> 2) as usize;
                if dword >= self.lds.len() {
                    return [0; 4];
                }
                Ok(dword)
            }
            Address::Pointer { address, offset, constant } => {
                let offset = offset.map_or(0, |o| u64::from(self.word(i, o)));
                Err(self.bits(i, address).wrapping_add(offset).wrapping_add_signed(i64::from(constant)) & !3)
            }
            Address::Offset { index: None, offset, soffset: None, constant } if a.space == MemSpace::Buffer => {
                let offset = offset.map_or(0, |o| u64::from(self.word(i, o)));
                Err(offset.checked_add_signed(i64::from(constant)).expect("a byte of the view") & !3)
            }
            ref other => panic!("{other:?}"),
        };
        if let Ok(dword) = place {
            self.touch(i, dword, a);
            while self.land(i, dword) {}
        }
        let cell = match place {
            Ok(dword) => &mut self.lds[dword],
            Err(byte) => self.global.entry(byte).or_insert(0),
        };
        let old = *cell;
        match a.op {
            MemOp::Load => assert_eq!(a.result.and_then(Ty::bits), Some(32), "one dword"),
            MemOp::Store => *cell = data[0][0],
            MemOp::Atomic { op: AtomicOp::Add, .. } => *cell = old.wrapping_add(data[0][0]),
            op => panic!("{op:?}"),
        }
        [old, 0, 0, 0]
    }

    fn touch(&mut self, i: usize, dword: usize, a: &MemAccess) {
        let now = Touch { lane: i, write: a.op != MemOp::Load, atomic: matches!(a.op, MemOp::Atomic { .. }), handed: false };
        let before = self.touched.entry(dword).or_default();
        let race = |t: &Touch| {
            let near = t.lane / HOST == i / HOST;
            let clash = !(t.atomic && now.atomic) || (near && t.write != now.write);
            t.lane != i && !(near && t.handed) && (t.write || now.write) && clash
        };
        self.races += before.iter().filter(|t| race(t)).count();
        before.push(now);
    }

    /// An LDS store of 16 or more bits: a `ds_write2` drops each element past the end on its own, any other shape as a whole.
    fn store(&mut self, i: usize, a: &MemAccess, base: u32, offsets: [u16; 2], data: Words) {
        let ty = self.m.values[a.data.as_slice()[0].index()].ty;
        let bits = ty.bits().expect("sized data") as usize;
        let elements = if matches!(ty, Ty::V(_, 2)) { 2 } else { 1 };
        let per = (bits / 32 / elements).max(1);
        for (e, words) in data.chunks(per).take(elements).enumerate() {
            let byte = base.wrapping_add(u32::from(offsets[e]));
            let first = (byte >> 2) as usize;
            if first + per > self.lds.len() {
                continue;
            }
            for (k, &put) in words.iter().enumerate() {
                let dword = first + k;
                self.touch(i, dword, a);
                if bits == 16 {
                    let shift = 8 * (byte & 2);
                    self.pending[i].push(Landing { dword, keep: !(0xFFFF << shift), put: 0 });
                    self.pending[i].push(Landing { dword, keep: u32::MAX, put: (put & 0xFFFF) << shift });
                } else {
                    self.pending[i].push(Landing { dword, keep: 0, put });
                }
            }
        }
    }
}

/// `Ty::V(Scalar::U32, 2)` from two dwords, as the `U64` address the pointer accesses take.
pub(super) fn pointer(b: &mut Build, at: u64) -> ValueId {
    let (lo, hi) = (b.value(0, Ty::U32, Op::Bits(at & 0xFFFF_FFFF)), b.value(0, Ty::U32, Op::Bits(at >> 32)));
    let pair = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![lo, hi]));
    b.value(0, Ty::U64, Op::Bitcast(pair))
}
