//! Whether each wide Wave64 route orders every shared-memory hazard of the local corpus, and what the older fence plans left out.
use super::*;
use crate::v2::contracts::{ComputeLimits, FloatContract, V2Options, WavePlan};
use crate::v2::driver::Observer;
use crate::v2::inspect::Checkpoint;
use crate::v2::wave::NativeLds;
use crate::v2::wave::barriers::{BarrierPlan, positions};
use crate::v2::wave::build::{caps, options};
use crate::v2::wave::dependence::{Mode, hazard_pairs_with, lds_atomics_commute};
use crate::v2::wave::exchange::{ExchangePlan, FenceReach, fence_sites};
use crate::v2::wave::route_choice::RouteChoice;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

type Pair = (ValueId, ValueId);

/// One Wave64 module: `None` where a route refuses it.
struct Row {
    route: WaveModel,
    /// Directed hazards one lane's own accesses do not settle, and of them those proven apart.
    hazards: usize,
    apart: usize,
    split: Option<Orders>,
    pairs: Option<Orders>,
    /// Hazards lane pairs left open in 2b0d96da4, and before any access could lose its order loop.
    open_11b: usize,
    open_before: usize,
    reason: String,
    reason_with_loops: String,
}

/// How a route settles the hazards not proven apart.
#[derive(Default)]
struct Orders {
    guest: usize,
    looped: usize,
    fenced: usize,
    open: usize,
    fences: usize,
}

fn production() -> V2Options {
    let mut target = caps(Width::W32, true);
    target.compute = ComputeLimits::stage_limits(true, 48 * 1024, 1024, 1024, true, 28 * 1024, 128, 128);
    target.zero_init_workgroup_memory = true;
    (target.compute_derivative_group_quads, target.compute_derivative_group_linear) = (true, true);
    V2Options { float: FloatContract::NvObservation, robust_ssbo_loads: true, ..options(target) }
}

/// Counts `hazards` by what orders them, `sites` being half-integer fence positions per block.
fn settle(m: &Module, elided: &[ValueId], hazards: &[Pair], looped: impl Fn(ValueId) -> bool, sites: &[(usize, usize)], fences: usize) -> Orders {
    let at = positions(m);
    let mut out = Orders { fences, ..Orders::default() };
    let left: Vec<Pair> = hazards.iter().copied().filter(|&(a, b)| !looped(a) && !looped(b)).collect();
    out.looped = hazards.len() - left.len();
    for pair in left {
        // `fence_sites` names a site exactly when some path of the pair crosses no fence.
        let crosses = |sites: &[(usize, usize)]| {
            let mut reach = FenceReach::with_guest_barriers(m, elided);
            sites.iter().for_each(|&(b, i)| reach.add_fence(b, i));
            fence_sites(m, &at, reach, vec![pair]).is_empty()
        };
        if crosses(&[]) {
            out.guest += 1;
        } else if crosses(sites) {
            out.fenced += 1;
        } else {
            out.open += 1;
        }
    }
    out
}

fn judge(m: &Module, o: &V2Options) -> Option<Row> {
    let dep = Dependence::analyze(m, Mode::Halves);
    if !compute(m.stage) || m.guest != Width::W64 || dep.independent() {
        return None;
    }
    let (u, barriers) = BarrierPlan::plan(m).ok()?;
    let at = positions(m);
    let lds = |v: ValueId| at[v.index()].is_some() && matches!(&m.values[v.index()].op, Op::Mem(a) if a.space == MemSpace::Lds);
    let shared: Vec<bool> = dep.varying.iter().map(|&v| !v).collect();
    let dims = m.workgroup_size?;
    let (mut addresses, mut paths) = (LaneAddresses::new(m, dims, &shared), LanePaths::new(m, dims).ok());
    let facts = VisitFacts::new(m);
    let mut all = Vec::new();
    let mut apart = 0;
    for (a, b) in hazard_pairs_with(m, &dep.observed, &dep.reach, Some(&dep.varying)) {
        if a == b || !lds(a) || !lds(b) {
            continue;
        }
        let commute = matches!((&m.values[a.index()].op, &m.values[b.index()].op), (Op::Mem(x), Op::Mem(y)) if lds_atomics_commute(m, x, y));
        if commute
            || addresses.as_mut().is_some_and(|x| lds_lanes_apart(m, a, b, x, &facts))
            || paths.as_mut().is_some_and(|x| x.keeps_apart(a, b, &facts))
        {
            apart += 2;
        } else {
            all.extend([(a, b), (b, a)]);
        }
    }
    let pairs = PairPlan::plan(m, &o.target, &dep).ok();
    let exchange = ExchangePlan::plan_with(m, &o.target, &u, &barriers, Some(&dep), o.float).ok();
    let before = |v: ValueId| at[v.index()].map(|(b, i)| (b, 2 * i));
    let after = |v: ValueId| at[v.index()].map(|(b, i)| (b, 2 * i + 2));
    let split = exchange.as_ref().map(|x| {
        let fences = x.sites.iter().filter(|s| s.exchange.uses_barrier()).filter_map(|s| before(s.value));
        let sites: Vec<_> = fences.chain(x.ordered_lds.iter().filter_map(|&v| after(v))).collect();
        settle(m, &barriers.elided, &all, |v| x.ordered_lds.contains(&v), &sites, sites.len())
    });
    let (mut open_11b, mut open_before) = (0, 0);
    let settled = pairs.as_ref().map(|p| {
        let after_loops: Vec<_> = p.ordered.iter().filter(|&&v| p.joint(v)).filter_map(|&v| after(v)).collect();
        let plan = |fences: &[ValueId], looped: &dyn Fn(ValueId) -> bool, loops: &[(usize, usize)]| {
            let sites: Vec<_> = fences.iter().filter_map(|&v| before(v)).chain(loops.iter().copied()).collect();
            settle(m, &barriers.elided, &all, looped, &sites, fences.len())
        };
        let plain = |v: ValueId| {
            lds(v)
                && matches!(&m.values[v.index()].op, Op::Mem(a) if a.op != MemOp::Load)
                && p.lane_proofs.iter().any(|q| q.refused.is_none() && q.guest_offset == m.values[v.index()].offset)
        };
        let joint = |v: ValueId| p.joint(v);
        let lost: Vec<Pair> = all.iter().copied().filter(|&(a, b)| (plain(a) || plain(b)) && !joint(a) && !joint(b)).collect();
        let old = fence_sites(m, &at, FenceReach::with_guest_barriers(m, &[]), lost);
        open_11b = plan(&old, &joint, &after_loops).open;
        let all_loops: Vec<_> = (0..m.values.len() as u32).map(ValueId).filter(|&v| joint(v) || plain(v)).filter_map(after).collect();
        open_before = plan(&[], &|v| joint(v) || plain(v), &all_loops).open;
        plan(&NativeLds::plan_pairs(m, &barriers, &dep, p).fences, &joint, &after_loops)
    });
    let reason = |x: &ExchangePlan| RouteChoice::of(m, x, o.float).map_or("?".into(), |c| format!("{:?}/{}/{:?}", c.reason, c.added.total, c.added.looped));
    let with_loops = exchange.as_ref().map(|x| {
        let mut x = x.clone();
        let offsets: Vec<usize> = x.lane_proofs.iter().filter(|q| q.refused.is_none()).map(|q| q.guest_offset).collect();
        let stores = (0..m.values.len() as u32).map(ValueId).filter(|&v| lds(v) && serial_store(m, v) && offsets.contains(&m.values[v.index()].offset));
        x.ordered_lds.extend(stores);
        reason(&x)
    });
    Some(Row {
        route: WaveModel::SplitExchange,
        hazards: all.len() + apart,
        apart,
        split,
        pairs: settled,
        open_11b,
        open_before,
        reason: exchange.as_ref().map_or("split refused".into(), reason),
        reason_with_loops: with_loops.unwrap_or("split refused".into()),
    })
}

struct Seen {
    options: V2Options,
    row: Option<Row>,
}

impl Observer for Seen {
    fn module(&mut self, at: Checkpoint, m: &Module) {
        if at == Checkpoint::Bind {
            self.row = judge(m, &self.options);
        }
    }

    fn planned(&mut self, plan: &WavePlan) {
        if let Some(r) = &mut self.row {
            r.route = plan.model();
        }
    }
}

/// Prints one row per wide-routed module, named by its digest as `corpus-gate inspect` takes it, and fails if a route leaves a hazard open that no proof settles.
#[test]
#[ignore = "translates every compute and mesh program of the corpus in TEST_CORPUS"]
fn no_wide_route_leaves_a_shared_memory_hazard_open() {
    let path = std::env::var("TEST_CORPUS").expect("TEST_CORPUS names a created-shaders.bin");
    let data = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut records = Vec::new();
    let mut off = 8;
    while off + 4 <= data.len() {
        let len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        records.push(&data[off + 4..off + 4 + len]);
        off += 4 + len;
    }
    let (next, rows) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
    let worker = || {
        while let Some(&rec) = records.get(next.fetch_add(1, Ordering::Relaxed)) {
            let name = format!("{:016x}", u64::from_le_bytes(rec[4..12].try_into().unwrap()));
            let container = crate::Container::parse(rec).unwrap_or_else(|e| panic!("{name}: {e}"));
            let Some(part) = container.part(crate::FourCC::DXIL) else { continue };
            for p in crate::native_programs(part.data).unwrap_or_else(|e| panic!("{name}: {e}")) {
                if !matches!(p.stage, HwStage::Cs | HwStage::Ms) || !p.wave64 {
                    continue;
                }
                let mut seen = Seen { options: production(), row: None };
                let done = crate::v2::driver::run(rec, &p, production(), &mut seen).map(drop);
                rows.lock().unwrap().push((name.clone(), p.stage, done.is_ok(), seen.row));
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..6 {
            std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(scope, worker).unwrap();
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    let show = |o: &Option<Orders>| {
        o.as_ref().map_or("refused".into(), |o| format!("{} {} {} {} {}", o.guest, o.looped, o.fenced, o.open, o.fences))
    };
    let (mut judged, mut open) = (0, Vec::new());
    for (name, stage, ok, row) in &rows {
        let Some(r) = row else { continue };
        judged += 1;
        println!(
            "ROW\t{name}\t{stage:?}\t{ok}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            r.route, r.hazards, r.apart, show(&r.split), show(&r.pairs), r.open_11b, r.open_before, r.reason, r.reason_with_loops
        );
        if [&r.split, &r.pairs].into_iter().flatten().any(|o| o.open != 0) {
            open.push(name.clone());
        }
    }
    println!("{} Wave64 programs, {judged} need a wide route, {} leave a hazard open", rows.len(), open.len());
    assert!(judged > 0, "the corpus holds wide-routed programs");
    assert!(open.is_empty(), "{open:?}");
}
