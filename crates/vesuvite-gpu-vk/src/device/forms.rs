//! The two forms that belong together on an NVIDIA card in the title's run: the final set 0 as a plain descriptor set ([`super::final_form`]), and compute programs as shader objects ([`super::compute_form`]). Decided once, when the device is made.
//!
//! Nothing set: both, where the card is NVIDIA's and meets every need; elsewhere neither. Whoever sets one of the two switches decides for himself, and a word that cannot be met ends the start.

use vesuvite_core::faults::{FaultCounter, FaultKind};

use super::compute_form::{self, ObjectFacts, objects_wanted};
use super::final_form::{PlainSetFacts, plain_wanted};

static NOT_MET: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.object", "default_not_met")
    .what("an NVIDIA card that cannot have compute programs as shader objects over a plain final set: pipelines and descriptor buffers instead, which is slower; the log names the need");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Forms {
    pub plain_final_set: bool,
    pub compute_objects: bool,
}

/// `set`: the words of the two switches, that of the final set first.
pub(super) fn chosen(for_title: bool, set: [Option<&str>; 2], plain: &PlainSetFacts, objects: &ObjectFacts) -> Result<Forms, String> {
    NOT_MET.register();
    if set.iter().all(|word| word.is_none_or(|word| word.trim().is_empty())) {
        return Ok(by_default(for_title, plain, objects));
    }
    let compute_objects = objects_wanted(objects).map_err(|why| format!("{}=1 cannot be met: {why}", compute_form::SWITCH))?;
    Ok(Forms { plain_final_set: plain_wanted(set[0], plain)?, compute_objects })
}

fn by_default(for_title: bool, plain: &PlainSetFacts, objects: &ObjectFacts) -> Forms {
    let neither = Forms { plain_final_set: false, compute_objects: false };
    if !for_title || !objects.nvidia {
        return neither;
    }
    let short = plain.missing().or_else(|| objects_wanted(&ObjectFacts { asked: true, all_in_buffers: false, ..*objects }).err());
    let Some(why) = short else { return Forms { plain_final_set: true, compute_objects: true } };
    NOT_MET.hit();
    tracing::error!("vk.object: COMPUTE PROGRAMS ARE PIPELINES on this NVIDIA card, which costs card time in every frame: {why}. A newer driver may have it");
    eprintln!("vesuvite: slower than it could be: {why}. A newer NVIDIA driver may help.");
    neither
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{compute_form::tests::ALL as OBJECTS, final_form::tests::ALL as PLAIN};

    const BOTH: Forms = Forms { plain_final_set: true, compute_objects: true };
    const NEITHER: Forms = Forms { plain_final_set: false, compute_objects: false };

    /// As the device states them where nobody set a switch: not asked for, and the lists' sets in descriptor buffers.
    fn unset() -> ObjectFacts {
        ObjectFacts { asked: false, all_in_buffers: true, ..OBJECTS }
    }

    #[test]
    fn the_titles_run_on_an_nvidia_card_has_both_forms_and_nobody_else_has() {
        for unasked in [[None, None], [Some(""), None], [None, Some(" ")]] {
            assert_eq!(chosen(true, unasked, &PLAIN, &unset()), Ok(BOTH));
            assert_eq!(chosen(false, unasked, &PLAIN, &unset()), Ok(NEITHER), "a tool");
            assert_eq!(chosen(true, unasked, &PLAIN, &ObjectFacts { nvidia: false, ..unset() }), Ok(NEITHER));
        }
    }

    #[test]
    fn a_need_that_is_not_met_takes_both_away_and_is_counted() {
        for (plain, objects) in [(PlainSetFacts { null_descriptor: false, ..PLAIN }, unset()), (PLAIN, ObjectFacts { extension: false, ..unset() }), (PLAIN, ObjectFacts { robust_after_bind: false, ..unset() })] {
            let before = NOT_MET.get();
            assert_eq!(chosen(true, [None, None], &plain, &objects), Ok(NEITHER));
            assert!(NOT_MET.get() > before);
        }
    }

    #[test]
    fn a_switch_that_is_set_decides_and_a_word_that_cannot_be_met_ends_the_start() {
        let asked = |on| ObjectFacts { asked: on, ..OBJECTS };
        assert_eq!(chosen(true, [Some("buffer"), None], &PLAIN, &unset()), Ok(NEITHER));
        assert_eq!(chosen(true, [Some("plain"), None], &PLAIN, &asked(false)), Ok(Forms { plain_final_set: true, compute_objects: false }));
        assert_eq!(chosen(true, [None, Some("0")], &PLAIN, &unset()), Ok(NEITHER));
        assert_eq!(chosen(false, [Some("plain"), Some("1")], &PLAIN, &asked(true)), Ok(BOTH));
        assert!(chosen(true, [None, Some("1")], &PLAIN, &ObjectFacts { all_in_buffers: true, ..asked(true) }).is_err());
        assert!(chosen(true, [Some("plain"), None], &PlainSetFacts { null_descriptor: false, ..PLAIN }, &asked(false)).is_err());
    }
}
