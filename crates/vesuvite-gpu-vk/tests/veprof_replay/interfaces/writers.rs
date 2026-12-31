//! A case whose own program lets pixels race for a texel: both forms in modules where one pixel of each block may write there (`one_writer`), so the outputs repeat and can be compared.

use super::super::one_writer::{Race, module, race_of};
use super::super::translate::SPIRV_VAL_ENV;
use super::verdict::{Difference, Verdict, complaint, difference};
use super::*;

/// The rule for one writer, where the records form can be made by it too. One of our replacements writes its test another way: that is said, and its outputs are told one by one instead, which proves nothing by itself.
pub fn race(forms: &Forms) -> Option<&'static Race> {
    let race = race_of(&forms.lists.case_id.0)?;
    let words = |plan: &ReplayPlan| plan.stages.first().map(|s| module(&s.spirv_words, race, 0).map(drop));
    match (words(&forms.lists), words(&forms.records)) {
        (Some(Ok(())), Some(Err(why))) => {
            println!("  NO RULE for one writer in this records module ({why}): judged without it");
            None
        }
        _ => Some(race),
    }
}

/// Lists and records with the writer at `place` alone. Only the store is gated, so the reads by address are those of the forms.
pub(super) fn plans(forms: &Forms, race: &Race, place: u32) -> Result<[ReplayPlan; 2], String> {
    Ok([with_writer("lists", &forms.lists, race, place)?, with_writer("records", &forms.records, race, place)?])
}

/// `plan` with each writer of the program's race alone; empty where no such race is known.
pub fn alone(forms: &Forms, what: &str, plan: &ReplayPlan) -> Result<Vec<ReplayPlan>, String> {
    let Some(race) = race(forms) else { return Ok(Vec::new()) };
    (0..race.block * race.block).map(|place| with_writer(what, plan, race, place)).collect()
}

fn with_writer(what: &str, plan: &ReplayPlan, race: &Race, place: u32) -> Result<ReplayPlan, String> {
    let mut plan = plan.clone();
    let stage = plan.stages.first_mut().ok_or("a plan without stages")?;
    stage.spirv_words = module(&stage.spirv_words, race, place).map_err(|e| format!("{what} with one writer: {e}"))?;
    vesuvite_shader::spirv_val::validate_words(&stage.spirv_words, SPIRV_VAL_ENV).map_err(|e| format!("{what} with one writer: {e}"))?;
    Ok(plan)
}

/// Every module with one writer into the cache, or without a card only made and validated.
pub fn compile(dev: Option<&TargetDevice>, forms: &Forms) -> Result<u32, String> {
    let Some(race) = race(forms) else { return Ok(0) };
    for place in 0..race.block * race.block {
        for plan in &plans(forms, race, place)? {
            dev.map(|dev| build(dev, plan, vk::PipelineCreateFlags::empty())).transpose()?;
        }
    }
    Ok(race.block * race.block)
}

/// What the runs with the writer at `place` say against the case; `Ok` where the lists repeat and the records agree with them.
pub fn judge_place(own: &Difference, place: u32, lists: &[RunOutput; 2], records: &[RunOutput; 2]) -> Result<(), Verdict> {
    if let Some(why) = lists.iter().chain(records).find_map(complaint) {
        return Err(Verdict::Failed { why: format!("writer {place}: {why}") });
    }
    if let Some(d) = difference(&lists[0].outputs, &lists[1].outputs) {
        return Err(Verdict::Unsettled { lists: own.clone(), why: format!("with writer {place} alone they still do, at {} byte {}", d.output, d.first_byte) });
    }
    records.iter().find_map(|r| difference(&lists[0].outputs, &r.outputs)).map_or(Ok(()), |what| Err(Verdict::Differs { what, groups_alone: false }))
}

/// The verdict of a race whose lists differ from themselves by `own`.
pub fn judge(forms: &Forms, race: &Race, own: Difference, run: impl Fn(&str, &ReplayPlan) -> Result<[RunOutput; 2], String>) -> Result<Verdict, String> {
    let writers = race.block * race.block;
    let mut wrote = false;
    for place in 0..writers {
        let [lists, records] = plans(forms, race, place)?;
        let (lists, records) = (run("lists, one writer", &lists)?, run("records, one writer", &records)?);
        let left: Vec<&str> = race.outputs.iter().copied().filter(|o| lists[0].untouched.iter().any(|u| u == o)).collect();
        println!("  writer {place} of {writers}: lists wrote {} bytes, left alone of the outputs in question: {left:?}", lists[0].written_bytes);
        wrote |= left.is_empty();
        if let Err(verdict) = judge_place(&own, place, &lists, &records) {
            return Ok(verdict);
        }
    }
    Ok(if wrote {
        Verdict::Race { lists: own, writers: Some(writers) }
    } else {
        Verdict::Unsettled { lists: own, why: "no single writer wrote every output in question, so nothing is proven of them".into() }
    })
}
