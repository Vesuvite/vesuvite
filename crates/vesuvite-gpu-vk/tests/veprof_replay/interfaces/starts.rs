//! A case with its views moved off the 16 bytes a descriptor starts on, the same bytes behind the start: whatever the start, the answer is the lists' with every view on 16.

use ash::vk;

use super::super::abi::ViewStarts;
use super::super::executor::{RunOutput, Start, run_plan_from};
use super::super::records::starts::Starts;
use super::super::types::ReplayPlan;
use super::super::vk_device::TargetDevice;
use super::verdict::{Verdict, difference};
use super::{Forms, build};

const MOVES: [(&str, ViewStarts); 6] = [
    ("as in the game", ViewStarts::OfTheTitle),
    ("typed views by 2", ViewStarts::Moved { by: 2, typed: true }),
    ("typed views by 4", ViewStarts::Moved { by: 4, typed: true }),
    ("typed views by 8", ViewStarts::Moved { by: 8, typed: true }),
    ("other views by 4", ViewStarts::Moved { by: 4, typed: false }),
    ("other views by 8", ViewStarts::Moved { by: 8, typed: false }),
];

/// Every row is said at once too: a turn that ends on time keeps what it has.
fn say(out: &mut String, line: String) {
    println!("{line}");
    out.push_str(&line);
    out.push('\n');
}

/// `forms` makes the case with the views where they are told to begin.
pub fn table(dev: &TargetDevice, forms: impl Fn(ViewStarts) -> Result<Forms, Verdict>) -> Result<String, String> {
    let forms = |starts| forms(starts).map_err(|v| format!("{v:?}"));
    let run = |what: &str, plan: &ReplayPlan, depth: Option<&[u8]>| -> Result<RunOutput, String> {
        let bundle = build(dev, plan, vk::PipelineCreateFlags::empty())?;
        let start = Start { depth, count: true, ..Start::default() };
        let ran = run_plan_from(dev, plan, &bundle, start).map_err(|e| format!("{what}: {e}"))?;
        if !ran.loop_report_zero || !ran.faults_zero {
            return Err(format!("{what}: loop caps or faults"));
        }
        Ok(ran)
    };
    let still = forms(ViewStarts::OfTheCapture)?;
    let depth = still.depth.as_deref();
    let (answer, records) = (run("lists", &still.lists, depth)?, run("records", &still.records, depth)?);
    let said = |ran: &RunOutput| match difference(&answer.outputs, &ran.outputs) {
        None => "equal".to_owned(),
        Some(_) => {
            let each: Vec<String> = answer.outputs.iter().zip(&ran.outputs).filter(|(a, b)| a.bytes != b.bytes).map(|(a, b)| format!("{} {}", a.bytes.iter().zip(&b.bytes).filter(|(a, b)| a != b).count(), a.key)).collect();
            format!("DIFFERS, bytes: {}; invocations {:?} not {:?}, triangles into and out of clipping {:?} not {:?}", each.join(", "), ran.shaded, answer.shaded, ran.clipped, answer.clipped)
        }
    };
    let note = |starts: &Starts| starts.note().unwrap_or_else(|| "no view off 16".into());
    let mut out = format!("the answer: lists, unmoved: {:?} invocations of the last stage, {} bytes written\n", answer.shaded, answer.written_bytes);
    let still_starts = Starts::of(&still.lists);
    say(&mut out, format!("unmoved | records: {} | {}", said(&records), note(&still_starts)));
    // Zeros in place of a view can become an unbounded offset of a root view.
    let may_null = still.records.records.as_ref().is_some_and(|r| !r.has_root_views);
    // Where the game itself has a typed view off 16, that is the case; the moves are for those without one.
    let titles = !Starts::of(&forms(ViewStarts::OfTheTitle)?.lists).typed.is_empty();
    for (name, starts) in MOVES.into_iter().take(if titles { 1 } else { MOVES.len() }) {
        let moved = forms(starts)?;
        let seen = Starts::of(&moved.lists);
        if !seen.any() || seen == still_starts {
            say(&mut out, format!("{name} | no view moves"));
            continue;
        }
        let (lists, records) = (run(name, &moved.lists, depth)?, run(name, &moved.records, depth)?);
        // A view nobody reads would pass wherever it began.
        let read = if may_null {
            let without = run(name, &seen.without(&moved.lists), depth)?;
            difference(&lists.outputs, &without.outputs).map_or("the work shows no use of them".into(), |d| format!("null, they change {} bytes of {}", d.bytes, d.output))
        } else {
            "whether the work reads them was not asked: it has root views".into()
        };
        say(&mut out, format!("{name} | lists: {} | records: {} | all of them {read} | {}", said(&lists), said(&records), note(&seen)));
        if seen.typed.is_empty() {
            continue;
        }
        // The typed ones alone: whether the picture hangs on them at all.
        let read = if may_null {
            let without = run(name, &seen.without_typed(&moved.lists), depth)?;
            difference(&lists.outputs, &without.outputs).map_or("the work shows no use of the typed ones".into(), |d| format!("the typed ones null, they change {} bytes of {}", d.bytes, d.output))
        } else {
            "whether the work reads the typed ones was not asked: it has root views".to_owned()
        };
        say(&mut out, format!("{name}, typed views alone | {read}"));
    }
    Ok(out)
}
