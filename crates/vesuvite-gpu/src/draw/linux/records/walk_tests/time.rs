//! What a walk costs, over the calls of one frame of the noon street. The test profile does not optimise this crate, so the timing needs [`BUILD`].

use std::hint::black_box;
use std::time::Instant;

use super::*;

/// Arguments for cargo.
const BUILD: &str = "--config 'profile.gpu-test.package.vesuvite-gpu.opt-level=2' --config 'profile.gpu-test.package.vesuvite-gpu-abi.opt-level=2'";
const CALLS: &str = "/opt/vesuvite-lab/parity-4090/records/slots/out";
/// Calls walked and timed together, about one of the title's lists.
const TOGETHER: usize = 49;
/// Records of the view heap the tables are filled from, and of the tables' own memory: both larger than the core's caches, as in the game.
const HEAP: usize = 1 << 18;
const PAGE: usize = 1 << 19;
/// Persistent tables there are, and records in each.
const VERSIONS: (usize, usize) = (124, 1024);

struct Pipe {
    plan: PushPlan,
    sizes: [usize; 4],
}

/// `P <records per table> <table:entry:end:constant> ..`, table 0 the persistent one. The file does not say which stage reads what: the first is filled up, then the pixel stage.
fn pipe(line: &str, compute: bool) -> Option<Pipe> {
    let mut parts = line.split(' ');
    let sizes: Vec<usize> = parts.next()?.split(',').map(|size| size.parse().unwrap()).collect();
    let roots = (0..4).filter(|&t| sizes[usize::from(t)] != 0).map(|t| (t, RootKind::Table));
    let roots = place_roots(roots.chain([(4, RootKind::View), (5, RootKind::Constants(2))])).unwrap();
    let persistent = (sizes[0] != 0).then_some(0);
    let seal = |side, wanted: &[Wanted]| StagePlan::seal(side, roots.clone(), wanted.to_vec(), persistent, 0).ok();
    let first = if compute { Side::Compute } else { Side::First };
    let (mut a, mut b) = (vec![], vec![]);
    for part in parts {
        let [slot, entry, end, constant] = part.split(':').map(|n| n.parse::<u32>().unwrap()).collect::<Vec<_>>()[..] else { panic!("{part}") };
        let what = match (slot, constant) {
            (0, 0) => continue,
            (0, _) => What::Check { end: end.max(1) },
            (_, 0) => What::Slot,
            _ => What::Constant { end: end.max(1) },
        };
        a.push(want(slot as u8, entry as u16, what));
        if seal(first, &a).is_none() {
            b.extend(a.pop());
        }
    }
    let pixel = if compute { b.is_empty().then_some(None)? } else { Some(seal(Side::Pixel, &b)?) };
    Some(Pipe { plan: PushPlan::join(seal(first, &a), pixel).unwrap(), sizes: sizes.try_into().unwrap() })
}

fn middle(mut of: Vec<f64>) -> f64 {
    of.sort_by(f64::total_cmp);
    of[of.len() / 2]
}

/// Median ns a call of `passes` over all calls. Transient tables are filled as the title does, right before, on the same thread.
fn passes(pipes: &[Option<Pipe>], calls: &[usize], checked: bool, passes: usize) -> f64 {
    let heap: Vec<Words> = (0..HEAP as u64)
        .map(|i| if i % 4 == 0 { memory(0x2100_0000 + 256 * i, 1 << 16, RAW_STRIDE) } else { numbered(i as u32) })
        .map(|record| with(record, WORD_SLOT, 3 + record[WORD_SIZE] % 100_000))
        .collect();
    let constants: Vec<usize> = (0..HEAP).step_by(4).collect();
    let versions: Vec<Words> = (0..VERSIONS.0 * VERSIONS.1).map(|i| heap[constants[i % constants.len()]]).collect();
    let mut page = vec![null(0); PAGE];
    let structures: Vec<AtomicU64> = (0..1 << 17).map(|_| AtomicU64::new(0)).collect();
    let roots: Vec<Root> = (0..4).map(|_| Root::Table(1)).chain([Root::View(60 * GIB, 0), Root::Constants(vec![1, 2])]).collect();
    let mut out = Walked::new();
    let (mut next, mut pick) = (0, 1usize);
    let mut one = || {
        let mut ns = 0;
        for some in calls.chunks(TOGETHER) {
            let mut filled = Vec::with_capacity(some.len());
            for &call in some {
                let pipe = pipes[call].as_ref().unwrap();
                let mut at = [(0, 0); 4];
                for (table, &size) in pipe.sizes.iter().enumerate().skip(1) {
                    if next + size > PAGE {
                        next = 0;
                    }
                    at[table] = (next, size);
                    next += size;
                }
                let stages = || pipe.plan.first.iter().chain(&pipe.plan.pixel);
                for (table, &(from, size)) in at.iter().enumerate().skip(1) {
                    for record in &mut page[from..from + size] {
                        pick = (pick * 5 + 77) % HEAP;
                        *record = heap[pick];
                    }
                    for word in stages().flat_map(|stage| &stage.words).filter(|word| usize::from(word.slot) == table && word.what.end().is_some()) {
                        page[from + usize::from(word.entry)] = heap[constants[pick % constants.len()]];
                    }
                }
                filled.push((pipe, at, call % VERSIONS.0 * VERSIONS.1));
            }
            let tables: Vec<[Table; 4]> = filled
                .iter()
                .map(|(pipe, at, version)| {
                    let mut tables = at.map(|(from, size)| if size == 0 { Table::ABSENT } else { Table::of_version(&page[from..from + size], 0x2100_0000).unwrap() });
                    if pipe.sizes[0] != 0 {
                        tables[0] = Table::of_version(&versions[*version..version + pipe.sizes[0]], 0x2b9e_0000).unwrap();
                    }
                    tables
                })
                .collect();
            let start = Instant::now();
            for ((pipe, ..), tables) in filled.iter().zip(&tables) {
                let bytes = TableBytes { tables, views: &[], structures: &structures, k_high: 0 };
                gather(black_box(&pipe.plan), black_box(&roots), &bytes, checked, &mut out).unwrap();
                black_box(&out);
            }
            ns += start.elapsed().as_nanos();
            assert_eq!((counts(&out)[..3].iter().sum::<u16>(), out.short.len()), (0, 0));
        }
        ns as f64 / calls.len() as f64
    };
    middle((0..passes).map(|_| one()).collect())
}

#[test]
#[ignore = "a timing: needs optimised code, see BUILD"]
fn ns_of_a_walk() {
    println!("only true if built with {BUILD}");
    for (name, compute) in [("seq-draw", false), ("seq-dispatch", true)] {
        let Ok(text) = std::fs::read_to_string(format!("{CALLS}/{name}.txt")) else {
            println!("{name}: no file, not timed");
            continue;
        };
        let pipes: Vec<_> = text.lines().filter_map(|line| line.strip_prefix("P ")).map(|line| pipe(line, compute)).collect();
        let all: Vec<usize> = text.lines().filter_map(|line| line.strip_prefix("D ")).map(|call| call.parse().unwrap()).collect();
        let calls: Vec<usize> = all.iter().copied().filter(|&call| pipes[call].is_some()).collect();
        let mean = |of: &dyn Fn(&StagePlan) -> usize| {
            let stages = calls.iter().flat_map(|&call| pipes[call].iter()).flat_map(|pipe| pipe.plan.first.iter().chain(&pipe.plan.pixel));
            stages.map(of).sum::<usize>() as f64 / calls.len() as f64
        };
        let checks = |stage: &StagePlan| stage.words.iter().filter(|word| word.what.kind() == Kind::Check).count();
        let load = || std::fs::read_to_string("/proc/loadavg").unwrap_or_default().split(' ').take(1).collect::<String>();
        let before = load();
        let (known, whole) = (passes(&pipes, &calls, true, 101), passes(&pipes, &calls, false, 101));
        println!(
            "{name}: {known:.1} ns a walk, {whole:.1} with the persistent table's checks | {} of {} calls fit their stages, {:.1} pushed entries and {:.1} checks a call | load {before} to {}",
            calls.len(), all.len(), mean(&|stage| stage.words.len() - checks(stage)), mean(&checks), load(),
        );
    }
}
