//! What the pick check costs a draw: both interfaces and the check with its report buffer in PC and in card memory, over an open depth target and behind one that hides everything.

use std::fmt::Write as _;
use std::time::{Duration, Instant};

use super::super::executor::ReportMemory;
use super::super::executor::bench_run::{BenchSchedule, BenchTimings, L2Flusher, bench_plan_reporting, build_bench_pipeline, hiding_depth};
use super::super::types::{ReplayPlan, StageRole};
use super::super::vk_device::TargetDevice;
use super::Forms;

const SCHEDULE: BenchSchedule = BenchSchedule { warmup: 5, iters: 25, cold_l2: false, ahead_mib: 0 };
/// Every column in one order, then in the other: a card that warms up favours none.
const PASSES: usize = 4;

struct Column<'a> {
    name: &'static str,
    plan: &'a ReplayPlan,
    report: ReportMemory,
}

/// `EarlyFragmentTests` in the pixel stage: with it the depth test comes first whatever the program writes.
fn tests_early(plan: &ReplayPlan) -> Option<bool> {
    let pixel = plan.stages.iter().find(|s| s.role == StageRole::Pixel)?;
    let mut at = 5;
    while let Some(&word) = pixel.spirv_words.get(at) {
        // OpExecutionMode %entry EarlyFragmentTests
        if word == 3 << 16 | 16 && pixel.spirv_words.get(at + 2) == Some(&9) {
            return Some(true);
        }
        at += (word >> 16).max(1) as usize;
    }
    Some(false)
}

/// Smallest, quartiles and largest in microseconds.
pub(super) fn spread(spans: &[Duration]) -> [f64; 5] {
    let mut us: Vec<f64> = spans.iter().map(|s| s.as_secs_f64() * 1e6).collect();
    us.sort_unstable_by(f64::total_cmp);
    [0, us.len() / 4, us.len() / 2, us.len() * 3 / 4, us.len() - 1].map(|i| us[i])
}

/// `plain` has the records form without the check, `checked` the same case with it.
pub fn table(dev: &TargetDevice, flusher: &mut L2Flusher<'_>, plain: &Forms, checked: &Forms, started: Instant, seconds: u64) -> Result<String, String> {
    let columns = [
        Column { name: "lists", plan: &plain.lists, report: ReportMemory::Pc },
        Column { name: "records", plan: &plain.records, report: ReportMemory::Pc },
        Column { name: "records, check, report in PC memory", plan: &checked.records, report: ReportMemory::Pc },
        Column { name: "records, check, report in card memory", plan: &checked.records, report: ReportMemory::Card },
    ];
    let hidden = hiding_depth(&plain.lists)?;
    let depths = [("as recorded", plain.depth.as_deref()), ("hidden", Some(hidden.as_slice()))];
    let bundles = columns.iter().map(|c| build_bench_pipeline(dev, c.plan, false)).collect::<Result<Vec<_>, _>>()?;
    let cells: Vec<(usize, usize)> = (0..depths.len()).flat_map(|d| (0..columns.len()).map(move |c| (d, c))).collect();
    let mut seen: Vec<(Vec<Duration>, Option<BenchTimings>)> = cells.iter().map(|_| (Vec::new(), None)).collect();
    let mut passes = 0;
    for pass in 0..PASSES {
        if pass >= 2 && pass % 2 == 0 && started.elapsed() > Duration::from_secs(seconds) {
            break;
        }
        let mut order: Vec<usize> = (0..cells.len()).collect();
        if pass % 2 == 1 {
            order.reverse();
        }
        for i in order {
            let (d, c) = cells[i];
            let column = &columns[c];
            let timed = bench_plan_reporting(flusher, column.plan, &bundles[c], depths[d].1, SCHEDULE, column.report).map_err(|e| format!("{}, {}: {e}", column.name, depths[d].0))?;
            if !timed.loop_report_zero || !timed.faults_zero {
                return Err(format!("{}, {}: loop caps or faults", column.name, depths[d].0));
            }
            if let Some(past) = timed.picks.iter().find(|p| p.times != 0) {
                return Err(format!("{}, {}: a pick behind the pool: {past:?}", column.name, depths[d].0));
            }
            seen[i].0.extend(&timed.warm);
            seen[i].1 = Some(timed);
        }
        passes = pass + 1;
    }
    let mut out = format!("us of one draw, {passes} passes of {} each\n", SCHEDULE.iters);
    out += "depth | form | early test declared | pixel invocations | median | quartiles | least and most | programs the check saw\n";
    for (&(d, c), (spans, last)) in cells.iter().zip(&seen) {
        let last = last.as_ref().ok_or("a cell was not timed")?;
        let [least, q1, median, q3, most] = spread(spans);
        let programs: Vec<String> = last.picks.iter().map(|p| format!("{:016x}", p.program)).collect();
        let early = tests_early(columns[c].plan).map_or("no pixel stage", |e| if e { "yes" } else { "no" });
        let _ = writeln!(
            out,
            "{} | {} | {early} | {} | {median:.2} | {q1:.2} to {q3:.2} | {least:.2} to {most:.2} | {}",
            depths[d].0,
            columns[c].name,
            last.invocations.pixel.map_or("-".into(), |n| n.to_string()),
            programs.join(" "),
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_spread_is_in_order_and_in_microseconds() {
        let spans: Vec<Duration> = [9, 1, 5, 3, 7].map(Duration::from_micros).to_vec();
        assert_eq!(spread(&spans), [1.0, 3.0, 5.0, 7.0, 9.0]);
        assert_eq!(spread(&spans[..1]), [9.0; 5]);
    }
}
