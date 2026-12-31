//! That no program of the local corpus bounds a possible NaN by 1 and then by 0; `tests` shows that such a clamp is found.
use super::*;
use crate::HwStage;
use crate::v2::contracts::{ComputeLimits, V2Options};
use crate::v2::driver::Observer;
use crate::v2::ir::Width;
use crate::v2::wave::build::{caps, options};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The addresses of one program's open clamps.
#[derive(Default)]
struct Seen(Vec<usize>);

impl Observer for Seen {
    fn lowered(&mut self, host: &HostModule) {
        self.0 = open_clamps(&host.module).iter().map(|c| host.module.values[c.last.index()].offset).collect();
    }
}

fn production() -> V2Options {
    let mut target = caps(Width::W32, true);
    target.compute = ComputeLimits::stage_limits(true, 48 * 1024, 1024, 1024, true, 28 * 1024, 128, 128);
    target.zero_init_workgroup_memory = true;
    (target.compute_derivative_group_quads, target.compute_derivative_group_linear) = (true, true);
    V2Options { float: FloatContract::NvObservation, robust_ssbo_loads: true, ..options(target) }
}

#[test]
#[ignore = "translates every program of the corpus in TEST_CORPUS"]
fn no_program_holds_a_clamp_that_loses_a_nan() {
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
                if !matches!(p.stage, HwStage::Cs | HwStage::Ms | HwStage::Vs | HwStage::Ps) {
                    continue;
                }
                let mut seen = Seen::default();
                let done = crate::v2::driver::run(rec, &p, production(), &mut seen).map(drop);
                rows.lock().unwrap().push((name.clone(), p.stage, done.is_ok(), seen));
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..3 {
            std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(scope, worker).unwrap();
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    for stage in [HwStage::Cs, HwStage::Ms, HwStage::Vs, HwStage::Ps] {
        let of = rows.iter().filter(|r| r.1 == stage);
        println!("{stage:?}: {} programs, {} translated", of.clone().count(), of.filter(|r| r.2).count());
    }
    assert!(rows.iter().any(|r| r.2), "the corpus translates");
    let open: Vec<_> = rows.iter().filter(|r| !r.3.0.is_empty()).map(|r| (&r.0, r.1, &r.3.0)).collect();
    assert!(open.is_empty(), "{open:x?}");
}
