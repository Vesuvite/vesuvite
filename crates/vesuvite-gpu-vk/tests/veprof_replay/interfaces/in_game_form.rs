//! Records against records, all in the game's form: a program against modules in its place, their outputs and then their times.

use super::super::executor::bench_run::L2Flusher;
use super::super::executor::work_done::Counted;
use super::super::executor::{Start, run_plan_from};
use super::given::{Given, Timed};
use super::*;

/// The name of the title's own module in every line.
const TITLES: &str = "title_records";
/// The module that [`ENV_OWN`] puts in the program's place.
const OURS: &str = "our_records";

/// `title` is the program as the title has it, `ours` the same case with our replacement in its place.
#[derive(Clone, Copy)]
pub struct Program<'a> {
    pub title: &'a Forms,
    pub ours: Option<&'a Forms>,
    pub given: &'a [Given],
}

impl Program<'_> {
    /// Every module that stands against the title's.
    fn others(&self) -> Result<Vec<(String, ReplayPlan)>, String> {
        given::only_records(self.given)?;
        let mut all: Vec<_> = self.ours.iter().map(|ours| (OURS.to_owned(), ours.records.clone())).collect();
        if self.ours.is_some_and(|ours| !ours.records.loops_watched()) {
            println!("LOOPS NOT WATCHED in {OURS}: where its outputs are called equal below, a loop cut off alike in both would not show");
        }
        all.extend(given::plans(self.given, self.title)?);
        Ok(all)
    }
}

/// Every program that [`run`] needs into the store; nothing is submitted. Each line says the names under which the store keeps it.
pub fn compile(dev: &TargetDevice, program: Program<'_>) -> Result<(), String> {
    let mut all = vec![(TITLES.to_owned(), program.title.records.clone())];
    all.extend(program.others()?);
    for (name, plan) in all {
        let alone = writers::alone(program.title, &name, &plan).unwrap_or_else(|why| {
            println!("  {name}: no module with one writer ({why})");
            Vec::new()
        });
        build_as_bound(dev, &plan)?;
        println!("MADE {name} | {} | {} | {}", plan.case_id, given::hashes(&plan), dev.form_name());
        for plan in &alone {
            build_as_bound(dev, plan)?;
        }
    }
    Ok(())
}

/// Two runs of the program's records: whether they repeat, and that they did something. It compares them with nothing else, so it proves no program right.
pub fn repeats(runs: &[RunOutput; 2]) -> Verdict {
    if let Some(why) = runs.iter().find_map(verdict::complaint) {
        return Verdict::Failed { why };
    }
    if let Some(why) = verdict::empty(&runs[0]) {
        return Verdict::Empty { why };
    }
    let how = difference(&runs[0].outputs, &runs[1].outputs).map_or("two runs are equal".into(), |d| format!("two runs differ from each other: {} bytes of {}", d.bytes, d.output));
    Verdict::Ran { why: format!("records alone, compared with nothing: {how}") }
}

/// What a module's outputs say against the title's. Where the title's own run did nothing, two equal outputs are no equal ones.
fn said(nothing: &Option<String>, other: Option<&verdict::Difference>) -> String {
    match (nothing, other) {
        (_, Some(d)) => format!("DIFFERS from the title's records: {d:?}"),
        (Some(why), None) => format!("NOTHING DRAWN OR WRITTEN, NOTHING COMPARED: {why}"),
        (None, None) => "equal to the title's records".into(),
    }
}

/// The title's program twice, then every other module against it, `guard` asked behind each and the outputs into `folder`. Where `timed`, the title's and the equal ones in turn; one that differs only if it was named.
pub fn run(dev: &TargetDevice, flusher: &mut L2Flusher<'_>, program: Program<'_>, folder: Option<&Path>, timed: Option<Timed<'_>>, guard: &dyn Fn(&str)) -> Result<(), String> {
    let (title, form) = (program.title, dev.form_name());
    println!("{}", dev.game.as_ref().ok_or("this belongs to the game's form")?.form().line());
    if title.records.graphics_state.is_some() {
        println!("  {NOT_RECORDED}");
    }
    let ran = |name: &str, plan: &ReplayPlan| -> Result<RunOutput, String> {
        let bundle = build_as_bound(dev, plan)?;
        let out = run_plan_from(dev, plan, &bundle, Start { depth: title.depth.as_deref(), count: true, ..Start::default() })?;
        for (i, o) in out.outputs.iter().enumerate().take(folder.map_or(0, |_| usize::MAX)) {
            let to = folder.expect("a folder was named").join(format!("{name}.whole.{i}.bin"));
            std::fs::write(&to, &o.bytes).map_err(|e| format!("{}: {e}", to.display()))?;
        }
        verdict::complaint(&out).map_or(Ok(out), |why| Err(format!("{name}: {why}")))
    };
    let own = [ran(TITLES, &title.records)?, ran(TITLES, &title.records)?];
    guard(TITLES);
    let counted = Counted::on(dev, &title.records).name();
    let done = |out: &RunOutput| format!("{} of {} bytes written, {:?} {counted}", out.written_bytes, out.total_output_bytes, out.shaded);
    let nothing = verdict::empty(&own[0]);
    let apart = difference(&own[0].outputs, &own[1].outputs);
    // Where the title's module differs from itself, one writer at a time settles it, if a rule for that is known.
    let alone = |name: &str, plan: &ReplayPlan| writers::alone(title, name, plan)?.iter().map(|p| ran(&format!("{name}_one_writer"), p)).collect::<Result<Vec<_>, String>>();
    let own_alone = if apart.is_some() { alone(TITLES, &title.records)? } else { Vec::new() };
    println!("GIVEN {TITLES} | {} | {} | {} | {form}", given::hashes(&title.records), done(&own[0]), match &apart {
        _ if nothing.is_some() => said(&nothing, None),
        None => "repeats".to_owned(),
        Some(d) if own_alone.is_empty() => format!("DIFFERS FROM ITSELF, and no rule for one writer is known: nothing below is settled by an equal or an unequal output: {d:?}"),
        Some(d) => format!("differs from itself ({} bytes of {}), judged in {} modules with one writer", d.bytes, d.output, own_alone.len()),
    });
    let others = program.others()?;
    let mut to_time = vec![(TITLES, &title.records)];
    for (name, plan) in &others {
        let out = ran(name, plan)?;
        let other = if own_alone.is_empty() {
            difference(&own[0].outputs, &out.outputs)
        } else {
            own_alone.iter().zip(alone(name, plan)?).find_map(|(a, b)| difference(&a.outputs, &b.outputs))
        };
        guard(name);
        let named = timed.is_some_and(|t| t.differing.contains(name));
        if other.is_none() || named {
            to_time.push((name.as_str(), plan));
        }
        if other.is_some() && timed.is_some() {
            println!("{} {name}: its outputs differ | {form}", if named { "TIMED ALL THE SAME" } else { "NOT TIMED" });
        }
        println!("GIVEN {name} | {} | {} | {} | {form}", given::hashes(plan), done(&out), said(&nothing, other.as_ref()));
    }
    let Some(Timed { rows, .. }) = timed else { return Ok(()) };
    let depth = title.depth.as_deref();
    if rows.is_empty() { in_turn::time(dev, flusher, &to_time, depth).map(drop) } else { in_rows::time(dev, flusher, &to_time, depth, rows) }
}

#[cfg(test)]
mod tests {
    use super::super::super::diff::{OutputClass, TypedOutput};
    use super::*;

    fn out(bytes: &[u8], shaded: Option<u64>, changed: bool) -> RunOutput {
        let output = TypedOutput { key: "o".into(), class: OutputClass::Buffer, format: vk::Format::UNDEFINED, aspect: vk::ImageAspectFlags::empty(), bytes: bytes.to_vec() };
        RunOutput {
            output_blake3: String::new(),
            total_output_bytes: bytes.len() as u64,
            changed_from_baseline: changed,
            loop_report_zero: true,
            faults_zero: true,
            outputs: vec![output],
            gpu_time: None,
            shaded,
            clipped: None,
            untouched: Vec::new(),
            written_bytes: 0,
            picks: Vec::new(),
        }
    }

    #[test]
    fn a_draw_that_covers_nothing_is_never_called_equal() {
        let covered = |samples, changed| verdict::empty(&out(&[0], Some(samples), changed));
        for nothing in [covered(0, false), covered(0, true), covered(9, false)] {
            let line = said(&nothing, None);
            assert!(line.starts_with("NOTHING DRAWN") && !line.contains("equal"), "{line}");
        }
        assert!(said(&covered(9, true), None).starts_with("equal"));
        let d = verdict::Difference { output: "o".into(), first_byte: 0, bytes: 1, of: 4 };
        assert!(said(&covered(0, false), Some(&d)).starts_with("DIFFERS"));
    }

    #[test]
    fn records_alone_prove_nothing_whatever_they_say() {
        let one = out(&[1, 2], Some(4), true);
        for (runs, says) in [([one.clone(), one.clone()], "are equal"), ([one.clone(), out(&[1, 3], Some(4), true)], "1 bytes of o")] {
            let verdict = repeats(&runs);
            assert!(matches!(&verdict, Verdict::Ran { why } if why.contains(says)), "{verdict:?}");
            assert!(!verdict.proves() && !verdict.is_fault());
        }
        assert!(matches!(repeats(&[out(&[0], Some(0), false), out(&[0], Some(0), false)]), Verdict::Empty { .. }));
        assert!(matches!(repeats(&[one.clone(), RunOutput { faults_zero: false, ..one }]), Verdict::Failed { .. }));
    }
}
