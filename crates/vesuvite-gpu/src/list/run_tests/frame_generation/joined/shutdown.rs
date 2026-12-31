//! The end of the host: the owner of the lists, the pictures and the feature is let go there, once the card is through.

use super::*;

fn ours(title: &Title) -> Vec<String> {
    title.queue.submits(&[title.list(SIZE, |_| ()).0]);
    title.log.stage.take();
    title.queue.presents(title.shown);
    let (did, calls, said) = title.did();
    assert_eq!(did, PAIR);
    let list = said[said.iter().position(|s| s == "generate").expect("generated") - 1].replace("submit", "list");
    vec!["feature 1".into(), format!("{:?}", calls[0].backbuffer), format!("{:?}", calls[0].output), list]
}

#[test]
fn the_host_lets_the_owner_go_at_its_end_and_nothing_is_generated_behind_it() {
    let Some(title) = Title::set_up("shutdown::the_host_lets_the_owner_go_at_its_end_and_nothing_is_generated_behind_it", true, &[]) else { return };
    title.going();
    let ours = ours(&title);
    crate::host::quiesce_for_shutdown();
    assert_eq!(generated_each(), 0);
    let gone = title.log.stage.gone();
    for thing in &ours {
        assert_eq!(gone.iter().filter(|gone| *gone == thing).count(), 1, "{thing} in {gone:?}");
    }
    title.queue.presents(title.shown);
    assert!(title.log.stage.calls().is_empty() && generated_each() == 0, "not switched on again");
}

#[test]
fn at_the_end_of_the_host_nothing_goes_that_the_card_still_has() {
    let Some(title) = Title::set_up("shutdown::at_the_end_of_the_host_nothing_goes_that_the_card_still_has", true, &[]) else { return };
    title.going();
    title.log.stage.through(Some(title.log.stage.submits()));
    let ours = ours(&title);
    crate::host::quiesce_for_shutdown();
    let gone = title.log.stage.gone();
    assert!(!ours.iter().any(|thing| gone.contains(thing)), "{ours:?} in {gone:?}");
}
