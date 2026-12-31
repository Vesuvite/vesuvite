//! A draw issued several times in one render pass: what one more of it costs behind others like it, as most draws of a frame run, with its pixels and with all of them hidden.
//!
//! One draw alone is mostly the way into the pass and out of it, whatever its mesh program does.

use super::attachments::ALL;
use super::bench_run::{BenchSchedule, L2Flusher, StageInvocations, Written, count_invocations, hiding_depth};
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    /// How often the work is issued in the pass.
    pub draws: u32,
    /// Behind a depth target nothing passes, so that the mesh stage and the rasterizer are left.
    pub hidden: bool,
}

/// `<draws>` or `<draws>h` for hidden, separated by commas.
pub fn parse(said: &str) -> Result<Vec<Row>, String> {
    let one = |part: &str| {
        let (number, hidden) = part.strip_suffix('h').map_or((part, false), |n| (n, true));
        number.parse().ok().filter(|&draws| draws > 0).map(|draws| Row { draws, hidden })
    };
    said.split(',').map(|part| one(part).ok_or_else(|| format!("{part:?} is not a number of draws above 0, or one with h behind it"))).collect()
}

#[derive(Clone, Debug)]
pub struct RowTimes {
    pub spans: Vec<Duration>,
    pub invocations: StageInvocations,
}

/// The time of the render pass for each of `rows`, one run of each in turn, on one prepared copy of `plan`. The L2 holds what restoring the outputs and the run before left.
pub fn bench_rows(dev: &TargetDevice, flusher: &mut L2Flusher<'_>, plan: &ReplayPlan, bundle: &PipelineBundle<'_>, depth: Option<&[u8]>, rows: &[Row], schedule: BenchSchedule) -> Result<Vec<RowTimes>, String> {
    if plan.stage_combo == StageCombo::Compute {
        return Err("only draws can be issued several times in one pass".into());
    }
    if schedule.cold_l2 {
        return Err("rows of draws are not timed behind an emptied L2".into());
    }
    let mut scope = Scope::device_local(dev);
    if dev.binding() != Binding::Sets {
        scope.image_rule = ImageRule::Backend;
    }
    scope.take_ahead(schedule.ahead_mib)?;
    let d = scope.d();
    let mut run = PlanRun::prepare(&mut scope, plan, bundle)?;
    let open = Written::new(&mut scope, &run, depth)?;
    let hidden = if rows.iter().any(|r| r.hidden) { Some(Written::new(&mut scope, &run, Some(&hiding_depth(plan)?))?) } else { None };
    let from = |row: Row| if row.hidden { hidden.as_ref().expect("made where a row is hidden") } else { &open };
    let fence = scope.fence()?;
    let timer = GpuTimer::new(&mut scope).ok_or("the device cannot time its work")?;
    scope.submit(fence, |cmd| {
        run.record_upload(cmd);
        Ok(())
    })?;
    let mut out = Vec::with_capacity(rows.len());
    for &row in rows {
        run.times = row.draws;
        out.push(RowTimes { spans: Vec::with_capacity(schedule.iters), invocations: count_invocations(&mut scope, fence, &run, from(row))? });
    }
    flusher.spin_up()?;
    for i in 0..schedule.warmup + schedule.iters {
        for at in (0..rows.len()).map(|k| (k + i) % rows.len()) {
            run.times = rows[at].draws;
            scope.submit(fence, |cmd| {
                from(rows[at]).record_restore(cmd, &run);
                run.record_bind(cmd);
                unsafe {
                    d.cmd_reset_query_pool(cmd, timer.pool, 0, 2);
                    d.cmd_write_timestamp2(cmd, ALL, timer.pool, 0);
                }
                run.record_work(cmd)?;
                unsafe { d.cmd_write_timestamp2(cmd, ALL, timer.pool, 1) };
                Ok(())
            })?;
            let span = timer.read(d).ok_or("a timestamp pair is unreadable")?;
            if i >= schedule.warmup {
                out[at].spans.push(span);
            }
        }
    }
    for (what, buffer, bytes) in [("loop caps", &run.loop_report, REPLAY_LOOP_REPORT_BYTES), ("faults", &run.faults, REPLAY_FAULTS_BYTES)] {
        if buffer.read(0, bytes)?.iter().any(|&b| b != 0) {
            return Err(format!("the shader reported {what}"));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_name_their_draws_and_whether_they_are_hidden() {
        let row = |draws, hidden| Row { draws, hidden };
        assert_eq!(parse("1,33,33h").unwrap(), [row(1, false), row(33, false), row(33, true)]);
        for wrong in ["", "0", "h", "-1", "33H", "1,", "1 ,2"] {
            assert!(parse(wrong).is_err(), "{wrong:?}");
        }
    }
}
