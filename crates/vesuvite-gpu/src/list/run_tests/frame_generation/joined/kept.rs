//! A list the card has, or may have, keeps what it uses, whatever becomes of the host.

use super::*;

/// All that the generating list sent last uses, by the names the backend destroys them under; and that list.
fn uses(call: &vesuvite_gpu_abi::FrameGenEvalDesc, said: &[String]) -> Vec<String> {
    let generated = said.iter().position(|s| s == "generate").map(|i| said[i - 1].clone());
    let mut all: Vec<String> = [call.backbuffer, call.output, call.depth, call.motion_vectors, call.hudless.expect("a copy")].map(|image| format!("{image:?}")).to_vec();
    all.push("feature 1".to_owned());
    all.extend(generated.map(|submit| submit.replace("submit", "list")));
    all
}

/// The first frame the generator sees, which makes the feature in the same list.
fn first_seen(title: &Title) {
    let target = crate::resource::host_resource(title.shown).expect("made");
    let lays = |host: &crate::host::HostList| crate::hudless::before_interface(crate::backend::backend().unwrap(), host, &[(target, vesuvite_gpu_abi::RtvDesc::default())], Ok(()));
    assert_eq!(title.frame(), ALONE);
    title.queue.submits(&[title.list(SIZE, lays).0]);
    title.log.stage.take();
}

fn gone(title: &Title, uses: &[String]) -> Vec<String> {
    title.log.stage.gone().into_iter().filter(|gone| uses.contains(gone)).collect()
}

#[test]
fn a_list_the_driver_took_keeps_what_it_uses_when_the_host_ends_behind_it() {
    let Some(title) = Title::set_up("kept::a_list_the_driver_took_keeps_what_it_uses_when_the_host_ends_behind_it", true, &[]) else { return };
    first_seen(&title);
    title.log.stage.through(Some(title.log.stage.submits()));
    // Between the driver's yes and the host's note of it.
    title.log.stage.stops_at("submit", || crate::host::host().unwrap().fails_for_test());
    title.queue.presents(title.shown);
    let (_, calls, said) = title.did();
    let uses = uses(&calls[0], &said);
    assert_eq!(uses.len(), 7, "{said:?}");
    assert_eq!((counts().made, counts().features, refused("failed")), (0, 0, 1));
    for _ in 0..3 {
        lands();
        crate::dlssfg::given_up_for_test("the test says so");
        title.queue.presents(title.shown);
        title.did();
    }
    assert_eq!(generated_each(), 0);
    assert_eq!(gone(&title, &uses), [""; 0], "the card has not finished the list");
    title.log.stage.through(None);
    (0..2_000).take_while(|_| gone(&title, &uses).len() < 6).for_each(|_| {
        lands();
        std::thread::sleep(std::time::Duration::from_millis(1));
    });
    let gone = gone(&title, &uses);
    for used in uses.iter().filter(|used| gone.contains(used)) {
        assert_eq!(gone.iter().filter(|gone| *gone == used).count(), 1, "{used} in {gone:?}");
    }
    // The title's frame is gone from the list's side only: the title still has it.
    assert!([&uses[0], &uses[1], &uses[5], &uses[6]].iter().all(|ours| gone.contains(ours)), "{gone:?} of {uses:?}");
}

#[test]
fn what_a_lost_device_may_have_is_never_freed() {
    let Some(title) = Title::set_up("kept::what_a_lost_device_may_have_is_never_freed", true, &[]) else { return };
    first_seen(&title);
    until_reaped();
    title.log.stage.goes_wrong(Wrong { lost: true, ..Wrong::default() });
    title.queue.presents(title.shown);
    let (_, calls, said) = title.did();
    let uses = uses(&calls[0], &said);
    assert_eq!(crate::dlssfg::kept_for_test(), 2);
    let fences = title.log.stage.gone().iter().filter(|gone| gone.starts_with("fence")).count();
    crate::dlssfg::given_up_for_test("the test says so");
    title.queue.presents(title.shown);
    for _ in 0..50 {
        lands();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(gone(&title, &uses), [""; 0]);
    // The owner is off, and all that was sent before is through.
    assert_eq!(title.log.stage.gone().iter().filter(|gone| gone.starts_with("fence")).count(), fences, "what the lost list signals");
}
