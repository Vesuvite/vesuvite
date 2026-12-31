//! The replay without lists: every case planned from its records modules alone must be the case the lists' plan gives, so that nothing is lost with them. It needs no card.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use crate::Coverage;

use super::super::bench::{TARGET, excluded};
use super::super::records::plan::RecordsForm;
use super::super::types::{AdmittedSample, CaseId, ReplayPlan, StageRole};
use super::verdict::Verdict;
use super::{Forms, Turn, no_work};

/// What became of a case in one of the two ways to plan it.
#[derive(Clone, Copy)]
pub enum Fate<'p> {
    Planned(&'p ReplayPlan),
    /// It is not replayed, for a reason that is said.
    Left(&'p str),
    /// It was admitted and has no plan.
    Broken(&'p str),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    Alike,
    /// Left out by both for this reason.
    Left(String),
    Fault(String),
}

/// The reason without what the way it was found out in puts before it.
fn bare(why: &str) -> &str {
    let why = why.split_once("records: ").map_or(why, |(_, why)| why);
    why.strip_prefix("refused: ").unwrap_or(why)
}

pub fn outcome(beside_lists: Fate<'_>, alone: Fate<'_>) -> Outcome {
    let say = |fate: Fate<'_>| match fate {
        Fate::Planned(_) => "is planned".to_owned(),
        Fate::Left(why) => format!("is left out: {why}"),
        Fate::Broken(why) => format!("HAS NO PLAN: {why}"),
    };
    match (beside_lists, alone) {
        (Fate::Planned(a), Fate::Planned(b)) => difference(a, b).map_or(Outcome::Alike, |why| Outcome::Fault(format!("planned otherwise without lists: {why}"))),
        // An admission puts its key before the translator's reason.
        (Fate::Left(a), Fate::Left(b)) if !bare(a).is_empty() && !bare(b).is_empty() && (bare(a).ends_with(bare(b)) || bare(b).ends_with(bare(a))) => Outcome::Left(bare(a).to_owned()),
        (a, b) => Outcome::Fault(format!("beside lists it {}; without lists it {}", say(a), say(b))),
    }
}

/// Every case either way admits, planned both ways; the proof ends green only if each is planned alike, or left out by both for one reason.
pub struct Alone {
    cov: Coverage,
    /// Cases not asked about, as the file of results has them already.
    asked_before: usize,
    outcomes: RefCell<BTreeMap<CaseId, Outcome>>,
    ids: BTreeSet<CaseId>,
}

impl Alone {
    /// The cases that `lists` does not admit are judged here, the others by [`Self::note`].
    pub fn of(cov: Coverage, lists: &Coverage, asked_before: usize) -> Self {
        let [without, with] = [&cov, lists].map(|cov| excluded(cov).into_iter().collect::<BTreeMap<_, _>>());
        let admitted = |cov: &Coverage| cov.admitted_by_id().into_keys().cloned().collect::<BTreeSet<_>>();
        let ids: BTreeSet<CaseId> = [admitted(&cov), admitted(lists)].into_iter().flatten().chain(without.keys().chain(with.keys()).cloned()).collect();
        println!("ALONE {} admitted by records modules alone, {} beside lists, {} asked about", cov.plan.admitted.len(), lists.plan.admitted.len(), ids.len());
        let this = Self { cov, asked_before, outcomes: RefCell::default(), ids };
        for (id, why) in &with {
            let outcome = match without.get(id) {
                Some(own) => outcome(Fate::Left(why), Fate::Left(own)),
                None => Outcome::Fault(format!("beside lists it is left out: {why}; without lists it is admitted")),
            };
            this.keep(id, outcome);
        }
        this
    }

    fn keep(&self, id: &CaseId, outcome: Outcome) {
        if let Outcome::Fault(why) = &outcome {
            println!("ALONE OTHER {id}: {why}");
        }
        self.outcomes.borrow_mut().insert(id.clone(), outcome);
    }

    /// Holds a case the lists admit against `beside_lists`, its two forms made of the lists' plan.
    pub fn note(&self, turn: &Turn<'_>, sample: &AdmittedSample, beside_lists: &Result<Forms, Verdict>) -> String {
        let id = &sample.candidate.case_id;
        let beside = match beside_lists {
            Ok(forms) => Fate::Planned(&forms.records),
            Err(Verdict::NotRun { why } | Verdict::Empty { why }) => Fate::Left(why),
            Err(Verdict::Failed { why }) => Fate::Broken(why),
            Err(_) => Fate::Broken("a verdict no planning gives"),
        };
        let own = match self.cov.admitted_by_id().get(id) {
            None => Err(excluded(&self.cov).into_iter().find(|(of, _)| of == id).map_or_else(|| "no reason said".to_owned(), |(_, why)| why)),
            Some(own) => Ok(turn.held_off(&own.candidate).map_or_else(|| self.cov.replay_plan(own, TARGET, &turn.validated, &turn.strings, &turn.admission.profiles), Err)),
        };
        let empty = own.as_ref().ok().and_then(|plan| plan.as_ref().ok()).and_then(no_work).map(|why| format!("kept off the card: {why}"));
        let own = match (&own, &empty) {
            (_, Some(why)) | (Err(why), _) => Fate::Left(why),
            (Ok(Ok(plan)), None) => Fate::Planned(plan),
            // A case with no records form says so in these words, and is held off in the others.
            (Ok(Err(why)), None) if why.contains("records: ") || why.starts_with(super::HELD) => Fate::Left(why),
            (Ok(Err(why)), None) => Fate::Broken(why),
        };
        let outcome = outcome(beside, own);
        let said = match &outcome {
            Outcome::Alike => "planned alike without lists".to_owned(),
            Outcome::Left(why) => format!("left out without lists too: {why}"),
            Outcome::Fault(why) => format!("NOT ALIKE WITHOUT LISTS: {why}"),
        };
        self.keep(id, outcome);
        said
    }

    pub fn verdict(&self) -> Result<String, String> {
        verdict(&self.ids, &self.outcomes.borrow(), self.asked_before)
    }
}

/// `Err` where something keeps the outcomes from proving that nothing is lost with the lists.
pub fn verdict(ids: &BTreeSet<CaseId>, outcomes: &BTreeMap<CaseId, Outcome>, asked_before: usize) -> Result<String, String> {
    let (mut alike, mut left, mut faults) = (0, BTreeMap::<&str, usize>::new(), Vec::new());
    for (id, outcome) in outcomes {
        match outcome {
            Outcome::Alike => alike += 1,
            Outcome::Left(why) => *left.entry(why).or_default() += 1,
            Outcome::Fault(why) => faults.push(format!("{id}: {why}")),
        }
    }
    faults.extend(ids.iter().filter(|id| !outcomes.contains_key(*id)).map(|id| format!("{id}: never judged")));
    if asked_before != 0 {
        faults.push(format!("{asked_before} cases stand in the file of results already and were not asked about: a new file asks about all"));
    }
    let text = format!("without lists: of {} cases {alike} planned alike, {} left out by both for one reason {left:?}, {} faults", ids.len(), left.values().sum::<usize>(), faults.len());
    if faults.is_empty() { Ok(text) } else { Err(format!("{text}: {faults:#?}")) }
}

/// Two plans of one case under the records interface, `beside_lists` made of the lists' plan: the first thing in which they differ.
pub fn difference(beside_lists: &ReplayPlan, alone: &ReplayPlan) -> Option<String> {
    let (a, b) = (beside_lists, alone);
    let named = |what: &str, same: bool| (!same).then(|| what.to_owned());
    let modules = |p: &ReplayPlan| -> Vec<(StageRole, Vec<u32>)> { p.stages.iter().map(|s| (s.role, s.spirv_words.clone())).collect() };
    let buffers = || {
        let at = a.buffers.iter().zip(&b.buffers).position(|(x, y)| (&x.bytes, x.writable, x.usage_flags, x.title_gpu_va) != (&y.bytes, y.writable, y.usage_flags, y.title_gpu_va));
        match at {
            Some(at) => Some(format!("buffer {at}: {} and {}", a.buffers[at].key, b.buffers[at].key)),
            None => named(&format!("{} buffers and {}", a.buffers.len(), b.buffers.len()), a.buffers.len() == b.buffers.len()),
        }
    };
    let form = || match (&a.records, &b.records) {
        (Some(x), Some(y)) => of_forms(x, y),
        _ => Some("a plan without a records form".into()),
    };
    named("the modules", modules(a) == modules(b))
        .or_else(buffers)
        .or_else(form)
        .or_else(|| named(&format!("the slots: {:?} and {:?}", a.set0_slots, b.set0_slots), a.set0_slots == b.set0_slots))
        .or_else(|| named("the textures", a.textures == b.textures))
        .or_else(|| named("the image views", a.image_views == b.image_views))
        .or_else(|| named("the samplers", (&a.heap_samplers, &a.static_samplers_stage0, &a.static_samplers_ps) == (&b.heap_samplers, &b.static_samplers_stage0, &b.static_samplers_ps)))
        .or_else(|| named(&format!("the work: {:?} and {:?}", a.dispatch, b.dispatch), a.dispatch == b.dispatch))
        .or_else(|| named("the vertex or index buffers", (&a.vertex_buffers, &a.vertex_buffer_offsets, a.index_buffer, a.index_buffer_offset) == (&b.vertex_buffers, &b.vertex_buffer_offsets, b.index_buffer, b.index_buffer_offset)))
        .or_else(|| named("the attachments", (&a.color_attachments, &a.depth_attachment) == (&b.color_attachments, &b.depth_attachment)))
        .or_else(|| named("the graphics state", a.graphics_state == b.graphics_state && a.viewport_extent == b.viewport_extent))
        .or_else(|| named("the outputs", a.observable_outputs == b.observable_outputs))
        .or_else(|| named("the generated stage or the waves", (&a.rect_list_gs_words, &a.stage_waves) == (&b.rect_list_gs_words, &b.stage_waves)))
}

fn of_forms(a: &RecordsForm, b: &RecordsForm) -> Option<String> {
    let words = a.push.keys().chain(b.push.keys()).find(|at| a.push.get(at) != b.push.get(at));
    if let Some(at) = words {
        return Some(format!("push word {at}: {:?} and {:?}", a.push.get(at), b.push.get(at)));
    }
    let table = a.tables.keys().chain(b.tables.keys()).find(|slot| a.tables.get(slot) != b.tables.get(slot));
    if let Some(slot) = table {
        return Some(format!("table {slot}: {:?} and {:?}", a.tables.get(slot), b.tables.get(slot)));
    }
    (a != b).then(|| "the picks, the ranges or the plans".to_owned())
}

#[cfg(test)]
mod tests {
    use super::super::super::records::hand_made::every_kind;
    use super::super::super::records::plan::Word;
    use super::*;

    #[test]
    fn each_part_of_a_case_that_differs_is_named() {
        let one = every_kind().records();
        assert_eq!(difference(&one, &one), None);
        let with = |change: &dyn Fn(&mut ReplayPlan)| {
            let mut other = one.clone();
            change(&mut other);
            difference(&one, &other).expect("a difference")
        };
        assert!(with(&|p| p.buffers[0].bytes[3] ^= 1).starts_with("buffer 0"));
        assert!(with(&|p| p.stages[0].spirv_words[9] ^= 1).contains("modules"));
        assert!(with(&|p| drop(p.records.as_mut().unwrap().push.insert(9, Word::Plain(78)))).starts_with("push word 9"));
        assert!(with(&|p| drop(p.records.as_mut().unwrap().tables.get_mut(&0).unwrap().pop())).starts_with("table 0"));
        assert!(with(&|p| drop(p.records.as_mut().unwrap().picks.clear())).contains("picks"));
        assert!(with(&|p| p.set0_slots[0].storage_buf_len += 1).starts_with("the slots"));
    }
    #[test]
    fn only_a_case_planned_alike_or_left_out_by_both_for_one_reason_is_no_fault() {
        let one = every_kind().records();
        let mut other = one.clone();
        other.buffers[0].bytes[3] ^= 1;
        let fault = |a: Fate<'_>, b: Fate<'_>, says: &str| {
            let Outcome::Fault(why) = outcome(a, b) else { panic!("no fault, where it should say {says}") };
            assert!(why.contains(says), "{why}");
        };
        assert_eq!(outcome(Fate::Planned(&one), Fate::Planned(&one)), Outcome::Alike);
        assert_eq!(outcome(Fate::Left("records: refused: no plan"), Fate::Left("a:cs.1 on RTX: records: no plan")), Outcome::Left("no plan".into()));
        assert_eq!(outcome(Fate::Left("records: refused: far"), Fate::Left("unsupported: far")), Outcome::Left("far".into()));
        fault(Fate::Planned(&one), Fate::Planned(&other), "buffer 0");
        fault(Fate::Planned(&one), Fate::Left("a missing view"), "without lists it is left out: a missing view");
        fault(Fate::Left("a missing view"), Fate::Planned(&one), "beside lists it is left out: a missing view");
        fault(Fate::Left("a missing view"), Fate::Left("a ray structure"), "without lists it is left out: a ray structure");
        fault(Fate::Broken("x"), Fate::Broken("x"), "HAS NO PLAN");
        fault(Fate::Left(""), Fate::Left("a ray structure"), "a ray structure");
    }

    #[test]
    fn the_proof_goes_over_every_case_or_is_none() {
        let id = |n: &str| CaseId(n.into());
        let ids = BTreeSet::from([id("a"), id("b")]);
        let of = |b: Outcome| BTreeMap::from([(id("a"), Outcome::Alike), (id("b"), b)]);
        let said = verdict(&ids, &of(Outcome::Left("far".into())), 0).expect("a proof");
        assert!(said.contains("of 2 cases 1 planned alike, 1 left out by both for one reason {\"far\": 1}, 0 faults"), "{said}");
        assert!(verdict(&ids, &of(Outcome::Fault("why".into())), 0).unwrap_err().contains("b: why"));
        assert!(verdict(&ids, &BTreeMap::from([(id("a"), Outcome::Alike)]), 0).unwrap_err().contains("b: never judged"));
        assert!(verdict(&ids, &of(Outcome::Alike), 3).unwrap_err().contains("3 cases stand in the file"));
    }
}
