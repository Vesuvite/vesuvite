//! Forms of one draw timed in turn as rows of draws in one pass, every pass said with its window. The comparison is made outside (`rows.py`), within each pass, because the card's pace changes between passes.

use super::super::executor::bench_run::{L2Flusher, hold_ahead};
use super::super::executor::rows::{Row, bench_rows};
use super::super::executor::work_done::Counted;
use super::in_turn::{HELD_AHEAD_MIB, PASS_AHEAD_MIB};
use super::*;

const SCHEDULE: BenchSchedule = BenchSchedule { warmup: 3, iters: 12, cold_l2: false, ahead_mib: 0 };

/// Also times the first form of each interface a second time as `<name>_again`: what the same module differs from itself is what this timing cannot tell.
pub fn time(dev: &TargetDevice, flusher: &mut L2Flusher<'_>, forms: &[(&str, &ReplayPlan)], depth: Option<&[u8]>, rows: &[Row]) -> Result<(), String> {
    let &(_, plan) = forms.first().ok_or("no form to time")?;
    if !draws_linked(dev, plan)? || dev.mesh_shader_queries {
        return Err("rows are timed as the game draws: linked from libraries, and no mesh queries on the device".into());
    }
    let _held = hold_ahead(dev, HELD_AHEAD_MIB)?;
    let twice: Vec<(String, &ReplayPlan)> = [false, true].into_iter().filter_map(|records| forms.iter().find(|(_, p)| p.records.is_some() == records)).map(|&(name, p)| (format!("{name}_again"), p)).collect();
    let forms: Vec<(&str, &ReplayPlan)> = forms.iter().copied().chain(twice.iter().map(|(name, p)| (name.as_str(), *p))).collect();
    let bundles = forms.iter().map(|(_, plan)| build_bench_pipeline(dev, plan, false)).collect::<Result<Vec<_>, _>>()?;
    let at = |t: std::time::SystemTime| t.duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
    for pass in 0..TIMED_PASSES {
        let schedule = BenchSchedule { ahead_mib: PASS_AHEAD_MIB * pass as u64, ..SCHEDULE };
        // Another form begins each pass, and every other pass runs them backwards: no form always follows the same one.
        let mut order: Vec<usize> = (0..forms.len()).map(|i| (i + pass) % forms.len()).collect();
        if pass % 2 == 1 {
            order.reverse();
        }
        for form in order {
            let (name, plan) = forms[form];
            let from = std::time::SystemTime::now();
            let timed = bench_rows(dev, flusher, plan, &bundles[form], depth, rows, schedule).map_err(|e| format!("{name}: {e}"))?;
            let to = std::time::SystemTime::now();
            for (row, seen) in rows.iter().zip(timed) {
                let us: Vec<f64> = seen.spans.iter().map(|s| s.as_secs_f64() * 1e6).collect();
                println!(
                    "ROW {pass} | {} | {name} | {} draws | {} | {} {}, {} pixels | from {:.3} to {:.3} | us {us:.3?} | {}",
                    plan.case_id,
                    row.draws,
                    if row.hidden { "hidden" } else { "as recorded" },
                    seen.invocations.first_stage,
                    if seen.invocations.counted == Counted::Invocations { "triangles into clipping" } else { seen.invocations.counted.name() },
                    seen.invocations.pixel.map_or("no count of".into(), |n| n.to_string()),
                    at(from),
                    at(to),
                    dev.form_name(),
                );
            }
        }
    }
    Ok(())
}
