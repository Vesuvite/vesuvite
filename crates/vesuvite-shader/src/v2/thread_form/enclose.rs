//! One branch around work a thread has no use for.
//!
//! The guest dropped the skip branches a wave seldom takes, so each access of a thread tests the same bit on its own. A stretch of a sequence
//! whose accesses all wait for one bit goes behind a branch on it. A thread without the bit then holds zero in what the stretch would have
//! computed, and `doubt` has to show that nothing it does reads such a value. What it does read moves in front of the branch, or the stretch
//! gets shorter.
mod ahead;
mod edit;
mod plan;

use super::super::cfg::Dominance;
use super::super::ir::{FxMap, FxSet, MaskOp, Module, Op, Ty, Value, ValueId};
use super::super::opt::{ones, sweep_dead};
use super::super::wave::barriers::Uniformity;
use super::bits::Twins;
use super::doubt::{self, If, Split, Users};
use super::known::Facts;
use super::region::Cfg;
use super::{Refusal, rewrite};
use edit::Edit;
pub(in crate::v2) use plan::Gain;
use plan::{Place, Region, Sequences, Stretch, What};

/// Modules tried for one shader before the search ends.
const TRIES: usize = 96;
/// Rounds in which one stretch may move more values in front of itself.
const ROUNDS: usize = 12;

/// Why a stretch, or a part of one, stays as it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) enum Kept {
    /// A thread without the bit reads the value, and it cannot be computed in front.
    Read(ValueId),
    /// Too little is left inside.
    Small,
    /// `ROUNDS` moves were not enough.
    Rounds,
}

/// One stretch the search looked at, by the guest offsets it lies between.
#[derive(Clone, Debug)]
pub(in crate::v2) struct Tried {
    pub from: usize,
    pub to: usize,
    pub bit: ValueId,
    pub gain: Gain,
    /// Values a thread that skips it holds otherwise than before, and those that moved in front, where it got its branch.
    pub done: Result<(usize, usize), Kept>,
}

/// What the search came to.
#[derive(Clone, Debug, Default)]
pub(in crate::v2) struct Report {
    pub tried: Vec<Tried>,
    /// It ran out of `TRIES`.
    pub cut_short: bool,
}

impl Report {
    pub(in crate::v2) fn lines(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .tried
            .iter()
            .map(|t| {
                let what = format!("@{:#x}..@{:#x} on v{}, {} accesses, {} operations", t.from, t.to, t.bit.0, t.gain.accesses, t.gain.arithmetic);
                match t.done {
                    Ok((wrong, moved)) => format!("branch {what}: {wrong} values zero when skipped, {moved} moved in front"),
                    Err(why) => format!("no branch {what}: {why:?}"),
                }
            })
            .collect();
        out.extend(self.cut_short.then(|| format!("search ended after {TRIES} modules")));
        out
    }
}

/// A thread module with everything the search asks about it.
struct Now<'a> {
    m: &'a Module,
    facts: &'a Facts,
    twins: &'a Twins,
    dom: Dominance,
    block_of: Vec<usize>,
    place: Vec<usize>,
    /// Values all threads of the group share, from before the first branch was added.
    shared: &'a [bool],
}

impl<'a> Now<'a> {
    fn new(m: &'a Module, facts: &'a Facts, twins: &'a Twins, shared: &'a [bool]) -> Self {
        let (mut block_of, mut place) = (vec![m.entry.0; m.values.len()], vec![0; m.values.len()]);
        for (b, block) in m.blocks.iter().enumerate() {
            for (i, id) in block.instructions.iter().enumerate() {
                (block_of[id.index()], place[id.index()]) = (b, i);
            }
        }
        Self { m, facts, twins, dom: Dominance::forward(m), block_of, place, shared }
    }

    /// `v` is computed wherever control gets to `p`.
    fn reaches(&self, v: ValueId, p: Place) -> bool {
        let b = self.block_of[v.index()];
        if b == p.block { self.place[v.index()] < p.at } else { self.dom.dominates(b, p.block) }
    }

    /// How many bits are set once `bit` is.
    fn strength(&self, bit: ValueId) -> usize {
        self.facts.assuming(self.m, self.block_of[bit.index()], bit, true).values().filter(|&&x| x).count()
    }
}

/// Gives a module `rewrite::reduce` left its two constants, and its twins.
fn own_twins(m: &mut Module) -> Twins {
    let mut constant = |k| {
        m.values.push(Value { offset: 0, ty: Ty::BOOL, op: Op::Bits(k), guard: None });
        ValueId(m.values.len() as u32 - 1)
    };
    let (yes, no) = (constant(1), constant(0));
    m.blocks[m.entry.0].instructions.splice(0..0, [yes, no]);
    twins_now(m, yes, no)
}

/// The twins of `m` as it stands: every mask still read is everyone or the ballot of one bit. A new branch puts phis in place of bits, so they hold for
/// one module only.
fn twins_now(m: &Module, yes: ValueId, no: ValueId) -> Twins {
    let mut of = FxMap::default();
    for (i, v) in m.values.iter().enumerate().filter(|(_, v)| v.ty == Ty::Mask && v.guard.is_none()) {
        let bit = match &v.op {
            Op::EntryExec | Op::Mask(MaskOp::Launch, _) => yes,
            Op::Bits(0) => no,
            Op::Bits(k) if *k == ones(m.guest) => yes,
            Op::Mask(MaskOp::Ballot, a) => a.as_slice()[0],
            _ => continue,
        };
        of.insert(ValueId(i as u32), bit);
    }
    Twins { of, yes, no }
}

/// A module with one more branch.
struct Made {
    m: Module,
    facts: Facts,
    twins: Twins,
    /// Values a skipping thread now holds otherwise.
    wrong: usize,
    moved: usize,
}

/// Shows that no thread without `bit` reads one of `seeds`; the values that began a refusal otherwise.
fn settled(m: &Module, facts: &Facts, twins: &Twins, bit: ValueId, seeds: &[ValueId]) -> Result<(), Vec<ValueId>> {
    if seeds.is_empty() {
        return Ok(());
    }
    let mut block_of = vec![m.entry.0; m.values.len()];
    for (b, block) in m.blocks.iter().enumerate() {
        block.instructions.iter().for_each(|id| block_of[id.index()] = b);
    }
    let cfg = Cfg { m, t: m, dom: Dominance::forward(m), post: Dominance::post(m), block_of };
    let users = Users::of(m, twins, &[]);
    let ask = |seeds: &[ValueId]| doubt::settle(&cfg, twins, facts, &users, &Split::default(), seeds, If { bit, val: false });
    let Err(Refusal { from, .. }) = ask(seeds) else { return Ok(()) };
    let mut found: Vec<ValueId> = seeds.iter().copied().filter(|&s| ask(&[s]).is_err()).collect();
    if found.is_empty() {
        found.extend(from.map(|f| f.0));
    }
    Err(found)
}

/// Puts `s` behind its bit, moving what every thread needs in front; the step in the way where that is not possible.
fn enclosed(now: &Now, all: &Sequences, s: &Stretch, tries: &mut usize) -> Result<Made, (Kept, Option<usize>)> {
    let steps = &all.steps[s.of];
    let (Some(from), Some(to)) = (steps[s.first].before, steps[s.last].after) else { return Err((Kept::Small, None)) };
    let region = Region::of(now, from, to);
    let mut needed: FxSet<ValueId> = FxSet::default();
    for _ in 0..ROUNDS {
        let ahead = ahead::Ahead::of(now, all, s, &region, &needed).map_err(|(v, step)| (Kept::Read(v), Some(step)))?;
        if !ahead.gain.pays() {
            return Err((Kept::Small, None));
        }
        *tries += 1;
        let edit = Edit { bit: s.bit, region: &region, ahead: &ahead.moved, escapes: &ahead.escapes };
        let (m, phis) = edit::enclose(now.m, &edit);
        let twins = twins_now(&m, now.twins.yes, now.twins.no);
        let facts = Facts::of(&m, &twins);
        let seeds: Vec<ValueId> = phis.iter().zip(&ahead.escapes).filter(|(_, e)| !e.exact).map(|(&p, _)| p).collect();
        match settled(&m, &facts, &twins, s.bit, &seeds) {
            Ok(()) => return Ok(Made { m, facts, twins, wrong: seeds.len(), moved: ahead.moved.len() }),
            Err(read) => {
                let before = needed.len();
                needed.extend(phis.iter().zip(&ahead.escapes).filter(|(p, _)| read.contains(p)).map(|(_, e)| e.value));
                if needed.len() == before {
                    return Err((Kept::Rounds, None));
                }
            }
        }
    }
    Err((Kept::Rounds, None))
}

/// The best stretch of the module that gets its branch.
fn next(now: &Now, given_up: &mut FxSet<(ValueId, usize, usize)>, tries: &mut usize, report: &mut Report) -> Option<Made> {
    let all = Sequences::of(now);
    let offset = |s: &Stretch, last: bool| {
        let step = &all.steps[s.of][if last { s.last } else { s.first }];
        match (&step.what, step.before) {
            (What::Value(v), _) => (v.index(), now.m.values[v.index()].offset),
            (What::Nested(b), _) => b.iter().flat_map(|&b| &now.m.blocks[b].instructions).next().map_or((0, 0), |v| (v.index(), now.m.values[v.index()].offset)),
        }
    };
    let mut work = all.stretches(now);
    work.reverse();
    while let Some(s) = work.pop() {
        let ((first, from), (last, to)) = (offset(&s, false), offset(&s, true));
        if given_up.contains(&(s.bit, first, last)) {
            continue;
        }
        if *tries >= TRIES {
            report.cut_short = true;
            return None;
        }
        let made = enclosed(now, &all, &s, tries);
        let done = made.as_ref().map(|x| (x.wrong, x.moved)).map_err(|e| e.0);
        report.tried.push(Tried { from, to, bit: s.bit, gain: s.gain, done });
        match made {
            Ok(made) => return Some(made),
            Err((_, step)) => {
                given_up.insert((s.bit, first, last));
                // Both sides of the step in the way, the better one first.
                let mut parts = Vec::new();
                if let Some(k) = step {
                    if k > s.first {
                        parts.extend(all.trimmed(now, s.of, s.first, k - 1, s.bit));
                    }
                    if k < s.last {
                        parts.extend(all.trimmed(now, s.of, k + 1, s.last, s.bit));
                    }
                }
                parts.sort_by_key(|p| (p.gain.accesses, p.gain.arithmetic));
                work.extend(parts);
            }
        }
    }
    None
}

/// `t`, a finished thread module, with every branch that pays and is proven; `None` where there is none.
fn search(t: &Module) -> (Option<Module>, Report) {
    let mut report = Report::default();
    let mut m = t.clone();
    if let Err(e) = sweep_dead(&mut m) {
        tracing::warn!(error = ?e, "a thread module could not be swept; it keeps its single tests");
        return (None, report);
    }
    let mut twins = own_twins(&mut m);
    let shared = Uniformity::analyze(&m).value;
    let mut facts = Facts::of(&m, &twins);
    let (mut given_up, mut tries, mut any) = (FxSet::default(), 0, false);
    while let Some(made) = next(&Now::new(&m, &facts, &twins, &shared), &mut given_up, &mut tries, &mut report) {
        (m, facts, twins, any) = (made.m, made.facts, made.twins, true);
    }
    if report.cut_short {
        tracing::warn!(tries, "a thread module has more stretches than the search tries; the rest keep their single tests");
    }
    if any {
        rewrite::reduce(&mut m, &facts, &twins);
    }
    (any.then_some(m), report)
}

/// `t` with its branches, if the result stands.
pub(in crate::v2) fn run(t: Module) -> (Module, Report) {
    let (made, report) = search(&t);
    let Some(m) = made else { return (t, report) };
    let mut missed = Vec::new();
    if let Err(e) = m.verify() {
        tracing::error!(error = ?e, "a thread module with skip branches is broken; it keeps its single tests");
        return (t, report);
    }
    super::group_wide(&m, &super::observed(&m), &mut missed);
    if !missed.is_empty() {
        tracing::warn!(?missed, "a skip branch makes a barrier or an allocation differ between threads; the module keeps its single tests");
        return (t, report);
    }
    (m, report)
}
