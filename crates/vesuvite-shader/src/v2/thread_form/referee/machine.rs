//! Runs a guest module for one group: a wave as 64 lanes on one path, or every thread on a path of its own.
use super::Oddity;
use super::arith;
use super::world::{Inputs, Memory, Places, mix};
use crate::v2::cfg::{BlockId, EdgeId, Terminator};
use crate::v2::ir::{
    DescriptorArm, FxMap, Input, IoOp, LaneOp, MaskOp, Module, Op, ResourceProvenance, SysValue, Ty, ValueId,
};
use std::hash::{Hash, Hasher};

pub(super) const WAVE: usize = 64;
/// Block visits of one wave before a run counts as not finished.
const VISITS: u32 = 20_000;
/// Lanes times instructions of one run.
const FUEL: u64 = 250_000_000;

pub(super) enum Fault {
    /// The referee cannot judge this module.
    Unknown(String),
    Unfinished,
}

pub(super) type Go<T> = Result<T, Fault>;

pub(super) fn tagged(x: impl Hash) -> u64 {
    let mut h = std::hash::DefaultHasher::new();
    x.hash(&mut h);
    h.finish()
}

/// Where each value lives in a runner, and what is fixed about it.
pub(super) struct Plan {
    word: Vec<u32>,
    words: u32,
    mask: Vec<u32>,
    masks: u32,
    pub tag: Vec<u64>,
    /// Memory another lane may see change.
    pub watched: Vec<bool>,
}

fn words_of(ty: Ty) -> u32 {
    match ty {
        Ty::Desc(_) => 2,
        t => t.bits().map_or(0, |b| b.div_ceil(32)),
    }
}

impl Plan {
    pub(super) fn new(m: &Module) -> Self {
        let mut p = Self { word: Vec::new(), words: 0, mask: Vec::new(), masks: 0, tag: Vec::new(), watched: Vec::new() };
        let written = m.values.iter().any(|v| match &v.op {
            Op::Mem(a) => super::access::outward(a) && v.op.traits().volatile,
            _ => false,
        });
        for v in &m.values {
            p.word.push(p.words);
            p.mask.push(p.masks);
            p.words += match &v.op {
                Op::Mem(a) => a.result.map_or(0, words_of),
                Op::Io(io) => io.op.result().map_or(0, words_of),
                _ => words_of(v.ty),
            };
            p.masks += u32::from(v.ty == Ty::Mask);
            p.tag.push(match &v.op {
                Op::Fp(op, _, mode) => tagged((1, op, mode, v.ty)),
                Op::Cvt(op, _, mode) => tagged((2, op, mode, v.ty)),
                Op::Int(op, _) => tagged((3, op, v.ty)),
                Op::Lane(op, _) => tagged((4, op)),
                Op::Descriptor(ResourceProvenance::Root { slot, kind }) => tagged((5, slot, format!("{kind:?}"))),
                Op::Descriptor(ResourceProvenance::Table { slot, kind, .. }) => tagged((6, slot, format!("{kind:?}"))),
                Op::Descriptor(ResourceProvenance::Heap { kind, .. }) => tagged((7, format!("{kind:?}"))),
                Op::Descriptor(ResourceProvenance::ImmediateSampler(w)) => tagged((8, w)),
                Op::DescWord { word, .. } => tagged((9, word)),
                Op::Input(i) => tagged((10, i)),
                Op::Sys(s) => tagged((11, s)),
                Op::Refused(_) | Op::DescriptorPhi(_) => tagged((12, v.offset)),
                Op::Mem(a) => tagged((13, a.op, a.space, a.format, a.dmask, a.result)),
                Op::Io(io) => match &io.op {
                    IoOp::Export { target, format, channels, done, valid_mask, .. } => tagged((14, target, format, channels, done, valid_mask)),
                    _ => 15,
                },
                _ => 0,
            });
            p.watched.push(match &v.op {
                Op::Mem(a) => super::access::shared(a) || written && super::access::outward(a),
                _ => false,
            });
        }
        p
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    Runs,
    /// Stands at the barrier with this guest offset, in this block and place.
    Waits(usize, usize),
    Done,
}

/// One wave of 64 lanes, or one thread.
pub(super) struct Runner {
    pub wave: u32,
    /// The lane of its wave that lane 0 of the runner is.
    pub first: u32,
    pub lanes: usize,
    words: Vec<u32>,
    masks: Vec<u64>,
    block: usize,
    at: usize,
    state: State,
    visits: u32,
    /// Accesses so far, by lane and guest offset.
    pub turns: Vec<FxMap<u32, u32>>,
    here: FxMap<usize, u32>,
}

impl Runner {
    pub(super) fn thread(&self, k: usize) -> u32 {
        self.wave * WAVE as u32 + self.first + k as u32
    }

    pub(super) fn word(&self, p: &Plan, v: ValueId, w: u32, k: usize) -> u32 {
        self.words[(p.word[v.index()] + w) as usize * self.lanes + k]
    }

    pub(super) fn put(&mut self, p: &Plan, v: ValueId, w: u32, k: usize, x: u32) {
        self.words[(p.word[v.index()] + w) as usize * self.lanes + k] = x;
    }

    /// The low 64 bits of `v`.
    pub(super) fn wide(&self, p: &Plan, m: &Module, v: ValueId, k: usize) -> u64 {
        let lo = u64::from(self.word(p, v, 0, k));
        if words_of(m.values[v.index()].ty) > 1 { lo | u64::from(self.word(p, v, 1, k)) << 32 } else { lo }
    }

    pub(super) fn put_wide(&mut self, p: &Plan, m: &Module, v: ValueId, k: usize, x: u64) {
        let ty = m.values[v.index()].ty;
        let x = ty.bits().map_or(x, |b| x & arith::low(b));
        self.put(p, v, 0, k, x as u32);
        if words_of(ty) > 1 {
            self.put(p, v, 1, k, (x >> 32) as u32);
        }
    }

    pub(super) fn mask(&self, p: &Plan, v: ValueId) -> u64 {
        self.masks[p.mask[v.index()] as usize]
    }

    pub(super) fn bit(&self, p: &Plan, v: ValueId, k: usize) -> bool {
        self.mask(p, v) >> (self.first as usize + k) & 1 != 0
    }

    pub(super) fn turn(&mut self, k: usize, offset: u32) -> u32 {
        let n = self.turns[k].entry(offset).or_insert(0);
        *n += 1;
        *n
    }
}

/// Something a lane did that others can see.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Deed {
    pub offset: u32,
    pub tag: u64,
    pub words: Box<[u32]>,
}

/// How the lanes of a wave answered a question about all of them.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Asked {
    pub some: bool,
    pub all: bool,
    pub none: bool,
}

/// What the wave's run leaves for the threads' run.
pub(super) struct Ran {
    pub deeds: Vec<Vec<Deed>>,
    /// The counts of each output allocation, by who asked for it.
    pub counts: Vec<(u32, [u32; 2])>,
    pub shared: Vec<u32>,
    pub device: FxMap<super::world::Place, u32>,
    pub visits: Vec<u32>,
    /// Which pass of the wave each access of a thread belongs to.
    pub passes: FxMap<(u32, u32, u32), u32>,
    /// Places the wave form itself leaves to chance.
    pub open: Places,
    /// Those of them two waves touch without a barrier; the others only lanes of one store.
    pub by_waves: Places,
    pub asked: FxMap<usize, Asked>,
    /// By branch, wave and visit, which sides its threads took: bit 0 for yes, bit 1 for no.
    pub sides: FxMap<(usize, u32, u32), u8>,
    pub oddities: Vec<Oddity>,
    /// Races met at places the wave form leaves to chance.
    pub excused: usize,
    /// Those of them between two instructions of one wave, whose order the referee cannot judge there.
    pub blind: usize,
}

/// What a threads' run is held against.
pub(super) struct Wave<'a> {
    pub ran: &'a Ran,
    pub module: &'a Module,
}

pub(super) struct Machine<'a> {
    pub m: &'a Module,
    pub plan: Plan,
    pub inputs: &'a Inputs,
    pub memory: Memory,
    pub size: u32,
    /// Places whose content the wave form leaves to chance.
    pub free: &'a Places,
    pub wave: Option<Wave<'a>>,
    /// Guest offsets with an access of shared memory in the wave form.
    pub own_shared: Vec<u32>,
    pub ran: Ran,
    pub seq: u32,
    chance: u64,
    fuel: u64,
}

impl<'a> Machine<'a> {
    pub(super) fn new(m: &'a Module, inputs: &'a Inputs, free: &'a Places, wave: Option<Wave<'a>>) -> Go<Self> {
        let size = m.workgroup_size.map_or(0, |d| d.iter().product::<u32>());
        if size == 0 || size > 4096 {
            return Err(Fault::Unknown(format!("group of {size} threads")));
        }
        let own_shared = wave.as_ref().map_or(Vec::new(), |w| {
            let mut at: Vec<u32> = w.module.values.iter().filter(|v| matches!(&v.op, Op::Mem(a) if super::access::shared(a))).map(|v| v.offset as u32).collect();
            at.sort_unstable();
            at
        });
        let chance = mix(inputs.seed, u64::from(wave.is_some()) + 77);
        let ran = Ran {
            deeds: vec![Vec::new(); size as usize],
            counts: Vec::new(),
            shared: Vec::new(),
            device: FxMap::default(),
            visits: vec![0; size.div_ceil(WAVE as u32) as usize],
            passes: FxMap::default(),
            open: Places::default(),
            by_waves: Places::default(),
            asked: FxMap::default(),
            sides: FxMap::default(),
            oddities: Vec::new(),
            excused: 0,
            blind: 0,
        };
        Ok(Self { m, plan: Plan::new(m), inputs, memory: Memory::new(inputs, m.lds_bytes), size, free, wave, own_shared, ran, seq: 0, chance, fuel: FUEL })
    }

    fn random(&mut self, n: usize) -> usize {
        self.chance = mix(self.chance, 1);
        (self.chance % n as u64) as usize
    }

    pub(super) fn solo(&self) -> bool {
        self.wave.is_some()
    }

    fn launched(&self, wave: u32) -> u64 {
        arith::low((self.size - wave * WAVE as u32).min(WAVE as u32))
    }

    pub(super) fn odd(&mut self, o: Oddity) {
        if self.ran.oddities.len() < 4096 && !self.ran.oddities.iter().rev().take(64).any(|x| x.same_kind(&o)) {
            self.ran.oddities.push(o);
        }
    }

    pub(super) fn run(mut self) -> Go<Ran> {
        let lanes = if self.solo() { 1 } else { WAVE };
        let count = if self.solo() { self.size as usize } else { self.ran.visits.len() };
        let mut runners: Vec<Runner> = (0..count)
            .map(|i| Runner {
                wave: if lanes == 1 { (i / WAVE) as u32 } else { i as u32 },
                first: if lanes == 1 { (i % WAVE) as u32 } else { 0 },
                lanes,
                words: vec![0; self.plan.words as usize * lanes],
                masks: vec![0; self.plan.masks as usize],
                block: self.m.entry.0,
                at: 0,
                state: State::Runs,
                visits: 0,
                turns: vec![FxMap::default(); lanes],
                here: FxMap::default(),
            })
            .collect();
        loop {
            let mut ready: Vec<usize> = (0..count).filter(|&i| runners[i].state == State::Runs).collect();
            while !ready.is_empty() {
                let i = self.random(ready.len());
                // Now and then a thread gets only a few instructions before another one goes on.
                let quantum = if self.solo() { [3, 20, 200, usize::MAX][self.random(4)] } else { usize::MAX };
                let r = &mut runners[ready[i]];
                self.go(r, quantum)?;
                if r.state != State::Runs {
                    ready.swap_remove(i);
                }
            }
            if runners.iter().all(|r| r.state == State::Done) {
                for r in &runners {
                    let v = &mut self.ran.visits[r.wave as usize];
                    *v = (*v).max(r.visits);
                }
                self.ran.shared = self.memory.shared;
                self.ran.device = self.memory.device;
                return Ok(self.ran);
            }
            if self.solo() {
                self.met(&runners);
            }
            self.memory.meet();
            for r in &mut runners {
                if let State::Waits(..) = r.state {
                    r.state = State::Runs;
                }
            }
        }
    }

    /// Threads may meet only at one barrier, and all of them.
    fn met(&mut self, runners: &[Runner]) {
        let Some(first) = runners.iter().find(|r| r.state != State::Done) else { return };
        if let (Some(other), State::Waits(b, i)) = (runners.iter().find(|r| r.state != first.state), first.state) {
            let offset = self.m.values[self.m.blocks[b].instructions[i].index()].offset;
            let (a, b) = (first.thread(0), other.thread(0));
            let how = if other.state == State::Done { "has left" } else { "waits elsewhere" };
            self.odd(Oddity { what: "barrier", offset, thread: a, detail: format!("thread {a} waits here, thread {b} {how}") });
        }
    }

    fn go(&mut self, r: &mut Runner, quantum: usize) -> Go<()> {
        let mut left = quantum;
        loop {
            let block = &self.m.blocks[r.block];
            while let Some(&id) = block.instructions.get(r.at) {
                if left == 0 {
                    return Ok(());
                }
                left -= 1;
                self.fuel = self.fuel.checked_sub(r.lanes as u64).ok_or(Fault::Unfinished)?;
                r.at += 1;
                if matches!(&self.m.values[id.index()].op, Op::Io(io) if matches!(io.op, IoOp::Barrier { .. })) {
                    r.state = State::Waits(r.block, r.at - 1);
                    return Ok(());
                }
                self.value(r, id)?;
            }
            let successor = match &block.terminator {
                Terminator::Return => {
                    r.state = State::Done;
                    return Ok(());
                }
                Terminator::If { condition, .. } => {
                    let yes = self.agreed(r, *condition)? & 1 != 0;
                    self.branched(r, yes);
                    usize::from(!yes)
                }
                Terminator::Switch { selector, cases, .. } => {
                    let x = self.agreed(r, *selector)? as u32;
                    cases.iter().position(|c| c.0 == x).map_or(0, |i| i + 1)
                }
                _ => 0,
            };
            let to = block.terminator.edges().nth(successor).expect("the edge exists").to.0;
            self.enter(r, EdgeId { from: BlockId(r.block), successor }, to)?;
            if r.state == State::Done {
                return Ok(());
            }
        }
    }

    /// The value a runner branches on: its lanes have to agree.
    fn agreed(&self, r: &Runner, v: ValueId) -> Go<u64> {
        let x = r.wide(&self.plan, self.m, v, 0);
        let n = if self.solo() { 1 } else { self.launched(r.wave).count_ones() as usize };
        match (1..n).find(|&k| r.wide(&self.plan, self.m, v, k) != x) {
            Some(k) => Err(Fault::Unknown(format!("the wave form branches on a value lanes 0 and {k} disagree on @{:#x}", self.m.values[v.index()].offset))),
            None => Ok(x),
        }
    }

    fn branched(&mut self, r: &mut Runner, yes: bool) {
        if self.solo() {
            let turn = r.here.entry(r.block).or_insert(0);
            *turn += 1;
            // Threads of one wave at the same visit of the same branch.
            let seen = self.ran.sides.entry((r.block, r.wave, *turn)).or_default();
            *seen |= if yes { 1 } else { 2 };
        }
    }

    fn enter(&mut self, r: &mut Runner, edge: EdgeId, to: usize) -> Go<()> {
        r.visits += 1;
        match &self.wave {
            None if r.visits > VISITS => return Err(Fault::Unfinished),
            Some(w) if r.visits > 2 * w.ran.visits[r.wave as usize] + 64 => {
                let thread = r.thread(0);
                let offset = self.m.blocks[to].instructions.first().map_or(0, |v| self.m.values[v.index()].offset);
                r.state = State::Done;
                self.odd(Oddity { what: "endless", offset, thread, detail: format!("thread {thread} is still running long after its wave ended") });
                return Ok(());
            }
            _ => {}
        }
        let mut words: Vec<(ValueId, u32, u32)> = Vec::new();
        let mut masks: Vec<(ValueId, u64)> = Vec::new();
        let list = &self.m.blocks[to].instructions;
        let phis = list.iter().take_while(|v| matches!(self.m.values[v.index()].op, Op::Phi(_) | Op::DescriptorPhi(_))).count();
        for &id in &list[..phis] {
            let v = &self.m.values[id.index()];
            let source = match &v.op {
                Op::Phi(arms) => arms.iter().find(|a| a.0 == edge).map(|a| a.1),
                Op::DescriptorPhi(arms) => match arms.iter().find(|a| a.0 == edge) {
                    Some((_, DescriptorArm::Bound(d))) => Some(*d),
                    _ => None,
                },
                _ => None,
            };
            if v.ty == Ty::Effect {
                continue;
            }
            match source {
                Some(s) if v.ty == Ty::Mask => masks.push((id, r.mask(&self.plan, s))),
                _ => {
                    for k in 0..r.lanes {
                        for w in 0..words_of(v.ty) {
                            // An arm nothing is known about names a resource of its own.
                            let x = source.map_or_else(|| mix(self.plan.tag[id.index()], u64::from(w)) as u32, |s| r.word(&self.plan, s, w, k));
                            words.push((id, w << 8 | k as u32, x));
                        }
                    }
                }
            }
        }
        for (id, at, x) in words {
            r.put(&self.plan, id, at >> 8, (at & 0xff) as usize, x);
        }
        for (id, x) in masks {
            r.masks[self.plan.mask[id.index()] as usize] = x;
        }
        (r.block, r.at) = (to, phis);
        Ok(())
    }

    fn system(&self, r: &Runner, s: SysValue, tag: u64, k: usize) -> u64 {
        let thread = r.thread(k);
        let [x, y, _] = self.m.workgroup_size.unwrap_or([1; 3]);
        match s {
            SysValue::LocalId(_) if thread >= self.size => u64::from(self.inputs.word(mix(tag, u64::from(thread)), tag)),
            SysValue::LocalId(0) => u64::from(thread % x),
            SysValue::LocalId(1) => u64::from(thread / x % y),
            SysValue::LocalId(_) => u64::from(thread / (x * y)),
            SysValue::WorkgroupId(_) => mix(self.inputs.seed, tag) % [1, 3, 50][(self.inputs.seed >> 9) as usize % 3],
            SysValue::WaveInGroup => u64::from(r.wave),
            SysValue::GroupInfo => u64::from(r.wave << 6 | self.size.div_ceil(WAVE as u32)),
            SysValue::Pc(_) => mix(1, tag) & 0xffff_ffff_fffc,
            _ => u64::from(self.inputs.word(mix(tag, u64::from(thread)), tag)),
        }
    }

    /// A hash of an operation nobody interprets, as a value of type `ty`.
    fn guess(&self, r: &mut Runner, id: ValueId, k: usize, h: u64) {
        let v = &self.m.values[id.index()];
        let class = mix(v.offset as u64, self.plan.tag[id.index()]);
        if v.ty == Ty::BOOL {
            return r.put(&self.plan, id, 0, k, u32::from(self.inputs.answer(h, class)));
        }
        let plain = v.ty.scalar().is_some_and(|s| s.is_float()) || matches!(v.ty, Ty::Desc(_));
        let bits = v.ty.bits().unwrap_or(64);
        for w in 0..words_of(v.ty) {
            let h = mix(h, u64::from(w));
            let x = if plain { mix(h, self.inputs.seed) as u32 } else { self.inputs.word(h, mix(class, u64::from(w))) };
            r.put(&self.plan, id, w, k, x & arith::low((bits - 32 * w).min(32)) as u32);
        }
    }

    pub(super) fn gather(&self, r: &Runner, h: u64, v: ValueId, k: usize) -> u64 {
        (0..words_of(self.m.values[v.index()].ty)).fold(h, |h, w| mix(h, u64::from(r.word(&self.plan, v, w, k))))
    }

    fn value(&mut self, r: &mut Runner, id: ValueId) -> Go<()> {
        let (m, tag) = (self.m, self.plan.tag[id.index()]);
        let v = &m.values[id.index()];
        if v.guard.is_some() {
            return Err(Fault::Unknown(format!("guarded value @{:#x}", v.offset)));
        }
        match &v.op {
            Op::Mem(a) => return self.access(r, id, a),
            Op::Io(io) => return self.outward(r, id, io),
            Op::EntryEffect => return Ok(()),
            _ if v.ty == Ty::Mask => {
                let x = self.lanes(r, id)?;
                r.masks[self.plan.mask[id.index()] as usize] = x;
                return Ok(());
            }
            Op::Mask(op, a) => return self.count(r, id, *op, a.as_slice()),
            Op::Lane(op, a) => return self.across(r, id, *op, a.as_slice()),
            _ => {}
        }
        for k in 0..r.lanes {
            match &v.op {
                Op::Bits(b) => {
                    for w in 0..words_of(v.ty) {
                        let x = b.checked_shr(32 * w).unwrap_or(0) as u32;
                        r.put(&self.plan, id, w, k, x);
                    }
                }
                Op::Select { condition, yes, no } => {
                    let from = if r.word(&self.plan, *condition, 0, k) & 1 != 0 { *yes } else { *no };
                    self.copy(r, id, from, k);
                }
                Op::Bitcast(x) => self.copy(r, id, *x, k),
                Op::Loaded(e) => self.copy(r, id, e.0, k),
                Op::Compose(parts) => {
                    let (mut out, mut at) = ([0u32; 33], 0);
                    for &p in parts {
                        let bits = m.values[p.index()].ty.bits().unwrap_or(0);
                        for w in 0..bits.div_ceil(32) {
                            let x = u64::from(r.word(&self.plan, p, w, k)) << (at % 32);
                            out[at as usize / 32] |= x as u32;
                            out[at as usize / 32 + 1] |= (x >> 32) as u32;
                            at += (bits - 32 * w).min(32);
                        }
                    }
                    (0..words_of(v.ty)).for_each(|w| r.put(&self.plan, id, w, k, out[w as usize]));
                }
                Op::Extract { value, index } => {
                    let bits = v.ty.bits().unwrap_or(32);
                    let at = u32::from(*index) * bits;
                    if bits >= 32 {
                        (0..bits / 32).for_each(|w| r.put(&self.plan, id, w, k, r.word(&self.plan, *value, at / 32 + w, k)));
                    } else {
                        r.put(&self.plan, id, 0, k, r.word(&self.plan, *value, at / 32, k) >> (at % 32) & arith::low(bits) as u32);
                    }
                }
                Op::Int(op, a) => {
                    let ty = m.values[a.as_slice()[0].index()].ty;
                    let args: Vec<u64> = a.as_slice().iter().map(|&x| r.wide(&self.plan, m, x, k)).collect();
                    match arith::int(*op, &args, ty.bits().unwrap_or(32)).filter(|_| matches!(ty, Ty::S(_))) {
                        Some(x) => r.put_wide(&self.plan, m, id, k, x),
                        None => {
                            let h = a.as_slice().iter().fold(tag, |h, &x| self.gather(r, h, x, k));
                            self.guess(r, id, k, h);
                        }
                    }
                }
                Op::Fp(_, a, _) | Op::Cvt(_, a, _) => {
                    let h = a.as_slice().iter().fold(tag, |h, &x| self.gather(r, h, x, k));
                    self.guess(r, id, k, h);
                }
                Op::Descriptor(ResourceProvenance::Table { index, .. } | ResourceProvenance::Heap { index, .. }) => {
                    let h = self.gather(r, tag, *index, k);
                    self.guess(r, id, k, h);
                }
                Op::Descriptor(_) | Op::Refused(_) => self.guess(r, id, k, tag),
                Op::DescWord { desc, .. } => {
                    let h = self.gather(r, tag, *desc, k);
                    self.guess(r, id, k, h);
                }
                Op::Input(Input::UserSgpr(_)) => self.guess(r, id, k, tag),
                Op::Input(_) => self.guess(r, id, k, mix(tag, u64::from(r.thread(k)))),
                Op::Sys(s) => {
                    let x = self.system(r, *s, tag, k);
                    r.put_wide(&self.plan, m, id, k, x);
                }
                op => return Err(Fault::Unknown(format!("operation {op:?} @{:#x}", v.offset))),
            }
        }
        Ok(())
    }

    fn copy(&self, r: &mut Runner, to: ValueId, from: ValueId, k: usize) {
        for w in 0..words_of(self.m.values[to.index()].ty) {
            let x = r.word(&self.plan, from, w, k);
            r.put(&self.plan, to, w, k, x);
        }
    }

    /// The mask in `id`. A thread's ballot has no bit but its own.
    fn lanes(&self, r: &Runner, id: ValueId) -> Go<u64> {
        let v = &self.m.values[id.index()];
        let mine = arith::low(r.lanes as u32) << r.first;
        let vote = |x: ValueId| (0..r.lanes).filter(|&k| r.word(&self.plan, x, 0, k) & 1 != 0).fold(0u64, |m, k| m | 1 << (r.first as usize + k));
        Ok(match &v.op {
            Op::EntryExec | Op::Mask(MaskOp::Launch, _) => self.launched(r.wave),
            Op::Bits(b) => *b,
            Op::Select { condition, yes, no } => {
                let (yes, no) = (r.mask(&self.plan, *yes), r.mask(&self.plan, *no));
                match vote(*condition) {
                    c if self.solo() => if c != 0 { yes } else { no },
                    c => yes & c | no & !c,
                }
            }
            Op::Mask(op, a) => {
                let at = |i: usize| r.mask(&self.plan, a.as_slice()[i]);
                match op {
                    MaskOp::And => at(0) & at(1),
                    MaskOp::Or => at(0) | at(1),
                    MaskOp::Xor => at(0) ^ at(1),
                    MaskOp::AndN2 => at(0) & !at(1),
                    MaskOp::OrN2 => at(0) | !at(1),
                    MaskOp::Not => !at(0),
                    MaskOp::Nand => !(at(0) & at(1)),
                    MaskOp::Nor => !(at(0) | at(1)),
                    MaskOp::Xnor => !(at(0) ^ at(1)),
                    MaskOp::Wqm => {
                        let q = (0..4).fold(0, |q, i| q | at(0) >> i) & 0x1111_1111_1111_1111;
                        q * 15
                    }
                    MaskOp::Ballot => vote(a.as_slice()[0]) & mine & self.launched(r.wave),
                    MaskOp::FromBits => {
                        let x = a.as_slice()[0];
                        if self.solo() {
                            r.wide(&self.plan, self.m, x, 0)
                        } else {
                            (0..WAVE).fold(0, |m, k| m | r.wide(&self.plan, self.m, x, k) & 1 << k)
                        }
                    }
                    MaskOp::Helpers => 0,
                    _ => return Err(Fault::Unknown(format!("mask operation {op:?} @{:#x}", v.offset))),
                }
            }
            op => return Err(Fault::Unknown(format!("mask from {op:?} @{:#x}", v.offset))),
        })
    }

    /// Numbers and answers made of a mask. A lone thread is a wave of one lane: it counts and finds only itself.
    fn count(&mut self, r: &mut Runner, id: ValueId, op: MaskOp, a: &[ValueId]) -> Go<()> {
        let v = &self.m.values[id.index()];
        let mask = r.mask(&self.plan, a[0]);
        if !self.solo() && !super::coverage::everyone(self.m, a[0]) && matches!(op, MaskOp::Any | MaskOp::Count | MaskOp::ToBits | MaskOp::FindLsb | MaskOp::Half { .. }) {
            let (all, there) = (self.launched(r.wave), mask & self.launched(r.wave));
            let asked = self.ran.asked.entry(v.offset).or_default();
            asked.none |= there == 0;
            asked.all |= there == all;
            asked.some |= there != 0 && there != all;
        }
        let alone = if r.lanes == 1 { mask & 1 << r.first } else { mask };
        for k in 0..r.lanes {
            let lane = r.first + k as u32;
            let x = match op {
                MaskOp::LaneBit => mask >> lane & 1,
                MaskOp::Any => u64::from(alone != 0),
                MaskOp::Count => u64::from(alone.count_ones()),
                MaskOp::FindLsb => match alone {
                    0 => u64::from(u32::MAX),
                    m => u64::from(m.trailing_zeros()),
                },
                MaskOp::ToBits => mask,
                MaskOp::Half { high: true } => mask >> 32,
                MaskOp::Half { high: false } => mask & 0xffff_ffff,
                MaskOp::Mbcnt { high } => {
                    let half = if high { 0xffff_ffff_0000_0000 } else { 0xffff_ffff };
                    let below = (mask & half & arith::low(lane)).count_ones();
                    u64::from(below) + r.wide(&self.plan, self.m, a[1], k)
                }
                _ => return Err(Fault::Unknown(format!("mask operation {op:?} @{:#x}", v.offset))),
            };
            r.put_wide(&self.plan, self.m, id, k, x);
        }
        Ok(())
    }

    /// Operations that read other lanes. A lone thread finds only itself.
    fn across(&mut self, r: &mut Runner, id: ValueId, op: LaneOp, a: &[ValueId]) -> Go<()> {
        let width = words_of(self.m.values[id.index()].ty);
        let pick = |l: u32| if r.lanes == 1 { 0 } else { l as usize % WAVE };
        let first = match r.mask(&self.plan, self.m.blocks[r.block].exec.0) {
            0 => 0,
            m => m.trailing_zeros(),
        };
        let lanes: Vec<Option<usize>> = (0..r.lanes)
            .map(|k| match op {
                LaneOp::ReadFirst => Some(pick(first)),
                LaneOp::Read => Some(pick(r.word(&self.plan, a[1], 0, k))),
                _ => None,
            })
            .collect();
        for w in 0..width {
            let source: Vec<u32> = (0..r.lanes).map(|k| r.word(&self.plan, a[0], w, k)).collect();
            for (k, from) in lanes.iter().enumerate() {
                let x = match (from, op) {
                    (Some(l), _) => source[*l],
                    (None, LaneOp::Write) if r.word(&self.plan, a[1], 0, k) % WAVE as u32 == r.first + k as u32 => source[k],
                    (None, LaneOp::Write) => r.word(&self.plan, a[2], w, k),
                    _ => {
                        let h = source.iter().fold(mix(self.plan.tag[id.index()], u64::from(r.first) + k as u64), |h, &x| mix(h, u64::from(x)));
                        let h = a[1..].iter().fold(h, |h, &x| self.gather(r, h, x, k));
                        mix(h, r.mask(&self.plan, self.m.blocks[r.block].exec.0)) as u32
                    }
                };
                r.put(&self.plan, id, w, k, x);
            }
        }
        Ok(())
    }
}
