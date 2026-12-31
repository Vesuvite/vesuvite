//! How many ordered LDS accesses of the local corpus run plain, why the others keep their loops, and which returning adds still loop over their addresses.
use super::*;
use crate::v2::contracts::{ComputeLimits, FloatContract, V2Options, WavePlan};
use crate::v2::driver::Observer;
use crate::v2::host::AddressLoop;
use crate::v2::wave::build::{caps, options};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Digests of shaders whose stores of `i = lane + 64 k`, some transposed, all run plain on the route they take.
const PLAIN: [&str; 8] = [
    "8a2b5a8e0d4530c1", "cfd4143a7e689147", "e8a5a97f68ca532b", "d88e6ec85ca6e687", "a06b0eb0ca921475", "63984de139f5f2fa", "9d16ba78d065843d",
    "f6a73df815de876e",
];

#[derive(Default)]
struct Seen(Option<(WaveModel, Vec<LaneProof>, usize, Vec<AddressLoop>)>);

impl Observer for Seen {
    fn planned(&mut self, plan: &WavePlan) {
        let r = plan.route();
        let proofs = r.exchange.iter().flat_map(|x| &x.lane_proofs).chain(r.pairs.iter().flat_map(|p| &p.lane_proofs));
        self.0 = Some((plan.model(), proofs.copied().collect(), r.native_lds.fences.len(), plan.host().lowering_meta.address_loops.clone()));
    }
}

fn production(pair_lanes: bool) -> V2Options {
    let mut target = caps(Width::W32, true);
    target.compute = ComputeLimits::stage_limits(true, 48 * 1024, 1024, 1024, true, 28 * 1024, 128, 128);
    target.zero_init_workgroup_memory = true;
    (target.compute_derivative_group_quads, target.compute_derivative_group_linear) = (true, true);
    V2Options { float: FloatContract::NvObservation, robust_ssbo_loads: true, pair_lanes, ..options(target) }
}

/// Prints one `route title offset verdict` row per ordered access, then the counts; `pair_lanes` first asks for lane pairs.
#[test]
#[ignore = "translates every compute and mesh program of the corpus in TEST_CORPUS, twice"]
fn corpus_ordered_lds_accesses_by_verdict() {
    let path = std::env::var("TEST_CORPUS").expect("TEST_CORPUS names a created-shaders.bin");
    let data = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut records = Vec::new();
    let mut off = 8;
    while off + 4 <= data.len() {
        let len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        records.push(&data[off + 4..off + 4 + len]);
        off += 4 + len;
    }
    for pair_lanes in [false, true] {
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
                    let mut seen = Seen::default();
                    let done = crate::v2::driver::run(rec, &p, production(pair_lanes), &mut seen).map(drop);
                    rows.lock().unwrap().push((name.clone(), done.err().map(|e| format!("{e:?}")), seen.0));
                }
            }
        };
        std::thread::scope(|scope| {
            for _ in 0..8 {
                std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(scope, worker).unwrap();
            }
        });
        let mut rows = rows.into_inner().unwrap();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for (name, error, seen) in &rows {
            if let Some(e) = error {
                *counts.entry("translation refused".into()).or_default() += 1;
                println!("pairs={pair_lanes} {name} REFUSED {e}");
            }
            let Some((model, proofs, fences, loops)) = seen else { continue };
            for l in loops {
                *counts.entry(format!("{model:?} loop over addresses, {:?}", l.reason)).or_default() += 1;
                println!("pairs={pair_lanes} {name} {model:?} @{:#x} loop over addresses, {:?}", l.guest_offset, l.reason);
            }
            for p in proofs {
                let verdict = p.refused.map_or("plain".to_string(), |r| format!("{r:?}"));
                *counts.entry(format!("{model:?} {verdict}")).or_default() += 1;
                println!("pairs={pair_lanes} {name} {model:?} @{:#x} {verdict} fences {fences}", p.guest_offset);
            }
        }
        println!("pairs={pair_lanes}: {} Wave64 compute and mesh programs, {counts:?}", rows.len());
        assert!(!rows.is_empty(), "the corpus holds Wave64 programs");
        for want in PLAIN.into_iter().filter(|_| !pair_lanes) {
            let (_, _, seen) = rows.iter().find(|r| r.0 == want).unwrap_or_else(|| panic!("the corpus lacks {want}"));
            let (_, proofs, ..) = seen.as_ref().unwrap_or_else(|| panic!("{want} has no plan"));
            assert!(!proofs.is_empty() && proofs.iter().all(|p| p.refused.is_none()), "{want}: {proofs:?}");
        }
    }
}
