//! The shared-memory cost of the private exchange words over every compute and mesh program of the local corpus.
use super::*;
use crate::v2::contracts::{FloatContract, V2Options, WavePlan};
use crate::v2::driver::Observer;
use crate::v2::ir::{HostOp, ScratchStoreKind};
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

const NO_ROOM: &str = "exchange scratch exceeds shared memory";

#[derive(Default)]
struct Seen {
    split: Option<String>,
    no_room: bool,
}

impl Observer for Seen {
    fn planned(&mut self, plan: &WavePlan) {
        self.no_room = plan.route().refused_first.is_some_and(|r| r.obligation == NO_ROOM);
        let Some(x) = plan.route().exchange.as_ref() else { return };
        let mut kinds = [0u32; 4];
        for v in &plan.host().module.values {
            if let Op::Host(HostOp::ScratchStore { kind, .. }) = v.op {
                let k = match kind {
                    ScratchStoreKind::MaskWords { .. } => 0,
                    ScratchStoreKind::LaneScalar { .. } => 1,
                    ScratchStoreKind::FirstLane { .. } => 2,
                    ScratchStoreKind::Lanes { .. } => 3,
                };
                kinds[k] += 1;
            }
        }
        let [mask, scalar, first, lanes] = kinds;
        let mut row = String::new();
        let _ = write!(
            row,
            "wg={}\tguest_lds={}\tslots={}\tscratch={}\tvotes={}\tordered_lds={}\tmask={mask}\tscalar={scalar}\tfirst={first}\tlanes={lanes}",
            x.geometry.workgroup_invocations,
            x.base,
            x.per_wave * x.geometry.guest_waves(),
            x.bytes,
            x.rendezvous.len() + x.rendezvous_loops.len(),
            x.ordered_lds.len(),
        );
        self.split = Some(row);
    }
}

/// Production limits of the RTX 4090: 48 KiB of compute and 28 KiB of mesh shared memory.
fn production() -> V2Options {
    let mut target = stage_target(1024, 1024, 48 * 1024, true, 28 * 1024, 128, 128);
    target.zero_init_workgroup_memory = true;
    (target.compute_derivative_group_quads, target.compute_derivative_group_linear) = (true, true);
    V2Options { float: FloatContract::NvObservation, robust_ssbo_loads: true, ..options(target) }
}

/// Prints one row per split program, named by its digest as `corpus-gate inspect` takes it, and fails if the exchange, private words included, ran out of shared memory for any.
#[test]
#[ignore = "translates every compute and mesh program of the local created-shaders.bin corpus"]
fn corpus_private_words_never_exhaust_shared_memory() {
    let path = std::env::var("TEST_CORPUS")
        .unwrap_or_else(|_| format!("{}/.cache/vesuvite/cache/pipelines/created-shaders.bin", std::env::var("HOME").expect("HOME or TEST_CORPUS names the corpus")));
    let data = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut records = Vec::new();
    let mut off = 8;
    while off + 4 <= data.len() {
        let len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        records.push(&data[off + 4..off + 4 + len]);
        off += 4 + len;
    }
    let (next, out) = (AtomicUsize::new(0), Mutex::new((Vec::<String>::new(), Vec::<String>::new(), 0usize)));
    let worker = || {
        while let Some(&rec) = records.get(next.fetch_add(1, Ordering::Relaxed)) {
            let name = format!("{:016x}", u64::from_le_bytes(rec[4..12].try_into().unwrap()));
            let container = crate::Container::parse(rec).unwrap_or_else(|e| panic!("{name}: {e}"));
            let Some(part) = container.part(crate::FourCC::DXIL) else { continue };
            for p in crate::native_programs(part.data).unwrap_or_else(|e| panic!("{name}: {e}")) {
                if !matches!(p.stage, HwStage::Cs | HwStage::Ms) {
                    continue;
                }
                let mut seen = Seen::default();
                let result = crate::v2::driver::run(rec, &p, production(), &mut seen).map(drop);
                let mut out = out.lock().unwrap();
                out.2 += 1;
                let stage = p.stage;
                match (result, seen.split) {
                    (Err(V2Error::Refused(r)), _) => {
                        out.1.push(format!("REFUSED\t{name}\t{stage:?}\t{}", r.obligation));
                        seen.no_room |= r.obligation == NO_ROOM;
                    }
                    (Err(e), _) => out.1.push(format!("REFUSED\t{name}\t{stage:?}\t{e:?}")),
                    (Ok(()), Some(row)) => out.0.push(format!("SPLIT\t{name}\t{stage:?}\t{row}")),
                    (Ok(()), None) => {}
                }
                if seen.no_room {
                    out.1.push(format!("NO_ROOM\t{name}\t{stage:?}"));
                }
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..8 {
            std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(scope, worker).unwrap();
        }
    });
    let (mut split, mut other, programs) = out.into_inner().unwrap();
    split.sort();
    other.sort();
    split.iter().chain(&other).for_each(|r| println!("{r}"));
    println!("{programs} compute and mesh programs, {} split, {} refusal rows", split.len(), other.len());
    assert!(!split.is_empty(), "the corpus holds split programs");
    assert!(!other.iter().any(|r| r.starts_with("NO_ROOM")), "private words must not change a route");
}
