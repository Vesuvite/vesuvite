//! An independent judge of the thread form: runs the wave's module and the threads' for one group on the CPU, with hashes for floats and loads, and compares what every lane does.
mod access;
mod arith;
mod coverage;
mod machine;
mod world;

use crate::v2::ir::{FxMap, FxSet, Module, Op};
use machine::{Asked, Fault, Machine, Ran, Wave};
use world::{Inputs, Places};

/// Times the wave's run is repeated with the places found open so far.
const SETTLES: usize = 8;
/// Differences written out for one seed.
const TOLD: usize = 12;
/// Faults planted in one shader to see how much the runs notice.
const PLANTED: usize = 16;

/// One place where the threads do not do what their wave does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::v2) struct Oddity {
    pub what: &'static str,
    pub offset: usize,
    pub thread: u32,
    pub detail: String,
}

impl Oddity {
    fn same_kind(&self, other: &Self) -> bool {
        (self.what, self.offset, self.thread) == (other.what, other.offset, other.thread)
    }
}

/// What the runs of all seeds came to.
#[derive(Debug, Default)]
pub(in crate::v2) struct Report {
    pub seeds: usize,
    pub lanes: usize,
    pub effects: usize,
    /// Words of memory compared at the end.
    pub words: usize,
    /// Seeds one of whose runs hit the step limit; they prove nothing.
    pub unfinished: Vec<u64>,
    /// Guest offsets that ask all lanes something, and those of them asked while some lanes said yes and some no.
    pub votes: FxSet<usize>,
    pub mixed: FxSet<usize>,
    /// Every branch the wave takes on a question to its lanes, and every one the thread form added.
    pub branches: Vec<Branch>,
    /// Places whose content the wave form itself leaves to chance, and races of threads there.
    pub open: usize,
    /// Those of them only lanes of one store write.
    pub open_lanes: usize,
    /// Races at open places between two instructions of one wave: not judged.
    pub blind: usize,
    pub excused: usize,
    /// Pairs of accesses the threads leave without the order the wave form gives them.
    pub races: usize,
    /// By seed.
    pub differences: Vec<(u64, Oddity)>,
    pub count: usize,
}

/// How often the threads came to one branch a vote decides, and left each other there.
#[derive(Clone, Copy, Debug)]
pub(in crate::v2) struct Branch {
    pub offset: usize,
    block: usize,
    /// The thread form's own branch around work a thread has no use for.
    pub added: bool,
    /// Its condition can differ between threads of one wave at all.
    pub own: bool,
    /// Visits, counted once per wave.
    pub visits: usize,
    /// Those of them where threads of the wave took both sides.
    pub parted: usize,
}

impl Report {
    /// Branches that could part a wave and that no run parted: nothing is known about them.
    pub(in crate::v2) fn untried(&self) -> usize {
        self.branches.iter().filter(|b| b.own && b.parted == 0).count()
    }

    fn added(&self) -> usize {
        self.branches.iter().filter(|b| b.added).count()
    }

    pub(in crate::v2) fn clean(&self) -> bool {
        self.count == 0
    }
}

/// Everything the runs under one seed disagree in.
fn compare(s: &Module, wave: &Ran, threads: &Ran) -> Vec<Oddity> {
    let mut out = Vec::new();
    for (thread, (a, b)) in wave.deeds.iter().zip(&threads.deeds).enumerate() {
        let thread = thread as u32;
        let Some(i) = (0..a.len().max(b.len())).find(|&i| a.get(i) != b.get(i)) else { continue };
        let odd = |what, offset: u32, detail| Oddity { what, offset: offset as usize, thread, detail };
        out.push(match (a.get(i), b.get(i)) {
            (Some(x), Some(y)) if (x.offset, x.tag) == (y.offset, y.tag) => {
                let w = x.words.iter().zip(&y.words).position(|(x, y)| x != y).unwrap_or(0);
                let at = |d: &machine::Deed| d.words.get(w).copied().unwrap_or(0);
                odd("operand", x.offset, format!("effect {i}, word {w}: the wave's lane has {:#x}, the thread {:#x}", at(x), at(y)))
            }
            (Some(x), Some(y)) => odd("effect", x.offset, format!("effect {i}: the wave's lane does @{:#x}, the thread @{:#x}", x.offset, y.offset)),
            (Some(x), None) => odd("missing", x.offset, format!("effect {i}: the thread never does it, first word {:#x}", x.words.first().copied().unwrap_or(0))),
            (None, Some(y)) => odd("extra", y.offset, format!("effect {i}: only the thread does it, first word {:#x}", y.words.first().copied().unwrap_or(0))),
            (None, None) => continue,
        });
    }
    // The wave form may ask once for the whole group, the threads all have to.
    let counts = wave.counts.first().map(|c| c.1);
    let asks: FxMap<u32, Vec<[u32; 2]>> = threads.counts.iter().fold(FxMap::default(), |mut m: FxMap<u32, Vec<[u32; 2]>>, c| {
        m.entry(c.0).or_default().push(c.1);
        m
    });
    let offset = s.values.iter().find(|v| matches!(&v.op, Op::Io(io) if matches!(io.op, crate::v2::ir::IoOp::GsAllocReq { .. }))).map_or(0, |v| v.offset);
    for thread in 0..wave.deeds.len() as u32 {
        let got = asks.get(&thread).map_or(&[][..], |v| &v[..]);
        if got != counts.as_slice() {
            out.push(Oddity { what: "counts", offset, thread, detail: format!("the group asks for {counts:?}, the thread for {got:?}") });
            break;
        }
    }
    let shared = s.lds_bytes as usize / 4;
    for i in 0..shared {
        let place = world::Place { object: world::SHARED, at: i as u64 };
        if wave.shared[i] != threads.shared[i] && !wave.open.contains(&place) {
            out.push(Oddity { what: "shared memory", offset: 0, thread: 0, detail: format!("byte {:#x} ends as {:#x}, with threads {:#x}", i * 4, wave.shared[i], threads.shared[i]) });
            break;
        }
    }
    let mut places: Vec<_> = wave.device.keys().chain(threads.device.keys()).filter(|p| !wave.open.contains(p)).collect();
    places.sort_unstable();
    places.dedup();
    if let Some(p) = places.into_iter().find(|p| wave.device.get(p) != threads.device.get(p)) {
        let (a, b) = (wave.device.get(p), threads.device.get(p));
        out.push(Oddity { what: "memory", offset: 0, thread: 0, detail: format!("{p:x?} ends as {a:x?}, with threads {b:x?}") });
    }
    out.extend(threads.oddities.iter().cloned());
    out
}

/// The wave's run, repeated until the places it leaves to chance answer the same way whoever comes first.
fn wave_run(s: &Module, inputs: &Inputs) -> Result<(Ran, Places), Fault> {
    let (mut open, mut by_waves) = (Places::default(), Places::default());
    for _ in 0..SETTLES {
        let mut ran = Machine::new(s, inputs, &open, None)?.run()?;
        let before = open.len();
        by_waves.extend(ran.by_waves.iter().copied());
        open.extend(ran.open.iter().copied());
        if open.len() == before {
            (ran.open, ran.by_waves) = (open.clone(), by_waves);
            return Ok((ran, open));
        }
    }
    Err(Fault::Unfinished)
}

/// Runs `s`, a wave's module, against `t`, its thread form, under each of `seeds`; an error where the referee does not know an operation.
pub(in crate::v2) fn judge(s: &Module, t: &Module, seeds: impl Iterator<Item = u64>) -> Result<Report, String> {
    let own = coverage::own_branches(t);
    let branches = coverage::branches(s, t).into_iter().map(|(block, offset, added)| Branch { offset, block, added, own: own.contains(&block), visits: 0, parted: 0 }).collect();
    let mut report = Report { branches, ..Report::default() };
    for seed in seeds {
        let inputs = Inputs::new(s, seed);
        report.seeds += 1;
        let both = wave_run(s, &inputs).and_then(|(wave, open)| {
            let threads = Machine::new(t, &inputs, &open, Some(Wave { ran: &wave, module: s }))?.run()?;
            Ok((wave, threads))
        });
        let (wave, threads) = match both {
            Ok(x) => x,
            Err(Fault::Unfinished) => {
                report.unfinished.push(seed);
                continue;
            }
            Err(Fault::Unknown(why)) => return Err(why),
        };
        report.lanes += wave.deeds.len();
        report.effects += wave.deeds.iter().map(Vec::len).sum::<usize>();
        report.words += s.lds_bytes as usize / 4 + wave.device.len();
        for (&at, &Asked { some, .. }) in &wave.asked {
            report.votes.insert(at);
            if some {
                report.mixed.insert(at);
            }
        }
        for b in &mut report.branches {
            for (_, &sides) in threads.sides.iter().filter(|(k, _)| k.0 == b.block) {
                b.visits += 1;
                b.parted += usize::from(sides == 3);
            }
        }
        report.open += wave.open.len();
        report.open_lanes += wave.open.len() - wave.by_waves.len();
        report.blind += threads.blind;
        report.excused += threads.excused;
        report.races += threads.oddities.iter().filter(|o| matches!(o.what, "race of waves" | "last lane" | "order")).count();
        let found = compare(s, &wave, &threads);
        report.count += found.len();
        report.differences.extend(found.into_iter().take(TOLD).map(|o| (seed, o)));
    }
    Ok(report)
}

/// Lines for the inspector.
pub(in crate::v2) fn describe(s: &Module, t: &Module, seeds: u64) -> Vec<String> {
    let r = match judge(s, t, 1..=seeds) {
        Ok(r) => r,
        Err(why) => return vec![format!("cannot judge: {why}")],
    };
    let word = if !r.clean() {
        "DIFFERENT"
    } else if r.unfinished.len() == r.seeds {
        "not finished"
    } else if r.effects == 0 {
        "nothing compared"
    } else {
        "same"
    };
    let mut out = vec![format!(
        "{word}: seeds={} unfinished={} lanes={} effects={} words={} votes={} mixed={} vote_branches={} added_branches={} untried={} open={} open_by_lanes={} excused={} blind={} races={} differences={}",
        r.seeds, r.unfinished.len(), r.lanes, r.effects, r.words, r.votes.len(), r.mixed.len(), r.branches.len() - r.added(), r.added(), r.untried(), r.open, r.open_lanes, r.excused, r.blind, r.races, r.count,
    )];
    out.extend(r.branches.iter().map(|b| format!("{} branch @{:#x} b{}: {} visits, {} parted{}", if b.added { "added" } else { "vote" }, b.offset, b.block, b.visits, b.parted, if b.own { "" } else { ", cannot part" })));
    out.extend(r.differences.iter().map(|(seed, o)| format!("seed {seed} {} @{:#x} thread {}: {}", o.what, o.offset, o.thread, o.detail)));
    if r.clean() && r.unfinished.len() < r.seeds {
        let plants = coverage::planted(t, PLANTED);
        let missed: Vec<String> = plants.iter().filter(|(_, wrong)| judge(s, wrong, 1..=seeds).is_ok_and(|r| r.clean())).map(|(at, _)| format!("{at:#x}")).collect();
        out.push(format!("planted faults: {}, seen {}, not noticed at {}", plants.len(), plants.len() - missed.len(), missed.join(" ")));
    }
    out
}
