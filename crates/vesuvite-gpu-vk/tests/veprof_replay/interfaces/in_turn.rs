//! Forms of one piece of work timed pass by pass in turn, each pass said with its window.
//!
//! Where images lie changes how well they share the L2, so memory is held ahead of all, every pass puts them elsewhere, and the first form
//! is timed a second time as `<name>_again`: a difference between forms counts only where it is larger than the one between those two.

use super::super::executor::bench_run::{L2Flusher, hold_ahead};
use super::*;

/// As the lesson on image placement asks: 64 MiB or more ahead of the first image.
pub const HELD_AHEAD_MIB: u64 = 128;
/// What every pass takes more than the one before it.
pub const PASS_AHEAD_MIB: u64 = 6;

/// The median ms of every form with the L2 as it is, in the order given.
pub fn time(dev: &TargetDevice, flusher: &mut L2Flusher<'_>, forms: &[(&str, &ReplayPlan)], depth: Option<&[u8]>) -> Result<Vec<f64>, String> {
    let _held = hold_ahead(dev, HELD_AHEAD_MIB)?;
    let again = forms.first().map(|(name, plan)| (format!("{name}_again"), *plan)).ok_or("no form to time")?;
    let asked = forms.len();
    let forms: Vec<(&str, &ReplayPlan)> = forms.iter().copied().chain([(again.0.as_str(), again.1)]).collect();
    let bundles = forms.iter().map(|(_, plan)| build_bench_pipeline(dev, plan, false)).collect::<Result<Vec<_>, _>>()?;
    // By L2 as it is or emptied, then by form.
    let mut spans = [(); 2].map(|()| vec![Vec::<Duration>::new(); forms.len()]);
    let mut medians = [(); 2].map(|()| vec![Vec::<f64>::new(); forms.len()]);
    let ms = |spans: &[Duration]| pick_cost::spread(spans).map(|us| us / 1e3);
    let list = |of: &[Duration]| of.iter().map(|d| d.as_secs_f64() * 1e3).collect::<Vec<_>>();
    for pass in 0..TIMED_PASSES {
        let schedule = BenchSchedule { ahead_mib: PASS_AHEAD_MIB * pass as u64, ..TIMED };
        // Another form begins each pass.
        for form in (0..forms.len()).map(|i| (i + pass) % forms.len()) {
            let (name, plan) = forms[form];
            let timed = bench_plan(flusher, plan, &bundles[form], depth, schedule)?;
            if !timed.loop_report_zero || !timed.faults_zero {
                return Err(format!("{name}: the shader reported loop caps or faults"));
            }
            let at = |t: std::time::SystemTime| t.duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
            let analysis = timed.window.analysis.map_or("no such thread".into(), |d| format!("{:.3}", d.as_secs_f64() * 1e3));
            let cold = timed.cold_l2.ok_or("no runs with an emptied L2")?;
            println!(
                "PASS {pass} | {} | {name} | from {:.3} to {:.3} | driver's analysis thread ran ms {analysis} | ms as it is {:.4?} | emptied {:.4?} | {}",
                plan.case_id,
                at(timed.window.from),
                at(timed.window.to),
                list(&timed.warm),
                list(&cold),
                dev.form_name(),
            );
            for (l2, of) in [timed.warm, cold].into_iter().enumerate() {
                medians[l2][form].push(ms(&of)[2]);
                spans[l2][form].extend(of);
            }
        }
    }
    let linked = match forms.first() {
        Some((_, plan)) if draws_linked(dev, plan)? && dev.mesh_shader_queries => ", linked, BUT WITH MESH QUERIES: NOT THE GAME'S TIMES",
        Some((_, plan)) if draws_linked(dev, plan)? => ", linked from libraries",
        Some((_, plan)) if plan.stage_combo != StageCombo::Compute => ", BUILT WHOLE: NOT THE GAME'S TIMES",
        _ => "",
    };
    for (l2, l2_name) in ["L2 as it is", "L2 emptied"].into_iter().enumerate() {
        for (form, (name, plan)) in forms.iter().enumerate() {
            let [least, q1, median, q3, most] = ms(&spans[l2][form]);
            println!(
                "TIMES {} | {}{linked} | {l2_name} | {name} | ms median {median:.4} | quartiles {q1:.4} to {q3:.4} | least and most {least:.4} to {most:.4} | passes in order, the forms in turn {:.4?}",
                plan.case_id,
                dev.form_name(),
                medians[l2][form]
            );
        }
    }
    Ok(spans[0].iter().take(asked).map(|s| ms(s)[2]).collect())
}
