//! The check of late packets (`VSV_PACKET_CHECK=1`): lists held to their submission and run last first, what they record, and each lookup by address that finds another answer than its call's.

use super::*;
use crate::list::settle_submitted;
use crate::packets::check::at::What;
use crate::packets::check::late::{Late, last_line, no_difference, one_difference};
use crate::resource::{evict_placed, object_at, target_at, test_texture_made_at, texture_at};

/// The backend, in a child of the test `name` that checks late packets.
fn checked(name: &str) -> Option<Log> {
    isolated_with(&format!("check::{name}"), |child| {
        child.env("VSV_PACKET_CHECK", "1");
    })
}

const TARGET: u32 = 1;
const UNORDERED: u32 = 4;

fn words(flags: u32) -> [u32; 14] {
    let mut desc = [0u32; 14];
    (desc[0], desc[2], desc[4], desc[6]) = (3, 0x1_0000, 64, 64);
    (desc[7], desc[8], desc[9], desc[12]) = (1 | 1 << 16, RGBA8, 1, flags);
    desc
}

/// 64 KiB of title memory.
fn memory() -> &'static mut [u8] {
    #[derive(Clone)]
    #[repr(align(65536))]
    struct Page([u8; 0x1_0000]);
    &mut leaked(Page([0; 0x1_0000])).0
}

#[test]
fn every_method_records_the_same_from_a_held_list() {
    let Some(log) = checked("every_method_records_the_same_from_a_held_list") else { return };
    crate::rootsize::hooked();
    let title = Title::new();
    let mut steps = state_steps(title);
    steps.extend(work_steps(title));
    for step in &steps {
        same(log, step.name, &[step]);
    }
    let said = same(log, "all calls in one list", &steps.iter().collect::<Vec<_>>());
    println!("methods compared: {}, commands of the list with all: {}", steps.len(), said.commands.iter().map(Vec::len).sum::<usize>());
    no_difference();
    let (line, _) = last_line();
    println!("{line}");
    assert!(["binds=0,", "draws=0,", "targets=0,"].iter().all(|none| !line.contains(none)), "{line}");
}

fn held_until_sent_and_run_last_first(log: Log) {
    let lists: Vec<TitleList> = (0..12).map(|_| TitleList::new()).collect();
    let cmds: Vec<CmdListHandle> = lists.iter().map(|list| list.work().lock().host_list().expect("a host list").unnamed()).collect();
    for (k, list) in lists.iter().enumerate() {
        state::stencil_ref(list.0, k as u32);
        list.close_only();
    }
    std::thread::sleep(std::time::Duration::from_millis(30));
    for (list, cmd) in lists.iter().zip(&cmds) {
        assert_eq!((list.work().stage(), log.take(*cmd)), (Stage::Closed, Vec::new()), "held");
    }
    settle_submitted(&lists.iter().map(|list| list.0).collect::<Vec<_>>());
    let began: Vec<u64> = lists.iter().map(|list| list.work().lock().tally.last_run().expect("it ran").began).collect();
    for (k, (list, cmd)) in lists.iter().zip(&cmds).enumerate() {
        assert_eq!((list.work().stage(), log.take(*cmd)), (Stage::Done, vec![format!("set_stencil_ref ({k},)"), "close ()".to_owned()]));
    }
    if !crate::workers::on() {
        assert!(began.is_sorted_by(|a, b| a > b), "the last list first: {began:?}");
    }
    let (line, compared) = last_line();
    assert!(line.contains("packets=[at_submission=24,before_it=0,") && line.contains("submissions=1,of_several_lists=1,"), "{line}");
    assert!(!compared, "a stencil reference is nothing the check knows: {line}");
}

#[test]
fn closed_lists_are_held_until_sent_and_run_last_first() {
    let log = isolated_with("check::closed_lists_are_held_until_sent_and_run_last_first", |child| {
        // The order is the one of a single thread.
        child.env("VSV_PACKET_CHECK", "1").env("VSV_LIST_WORKERS", "0");
    });
    if let Some(log) = log {
        assert_eq!(crate::workers::count(), 0);
        held_until_sent_and_run_last_first(log);
    }
}

#[test]
fn closed_lists_are_held_from_the_workers_too() {
    let name = "check::closed_lists_are_held_from_the_workers_too";
    let log = isolated_with(name, |child| {
        child.env("VSV_PACKET_CHECK", "1").env("VSV_LIST_WORKERS", "3");
    });
    if let Some(log) = log {
        assert_eq!(crate::workers::count(), 3);
        held_until_sent_and_run_last_first(log);
    }
}

#[test]
fn unset_no_list_keeps_a_sheet_and_nothing_is_counted() {
    let name = "check::unset_no_list_keeps_a_sheet_and_nothing_is_counted";
    let log = isolated_with(name, |child| {
        child.env_remove("VSV_PACKET_CHECK");
    });
    let Some(_log) = log else { return };
    let list = TitleList::new();
    state::compute_table(list.0, 0, 0x5000);
    state::dispatch(list.0, 1, 1, 1);
    list.close_only();
    settle(list.0);
    assert!(!crate::packets::check::on() && list.work().sheet.is_none());
    let (line, compared) = last_line();
    assert!(!compared && line.contains("binds=0,draws=0,") && line.contains("submissions=0,"), "{line}");
}

/// A list whose target view names `texture`, held; its run.
fn a_target(texture: This) -> TitleList {
    let list = TitleList::new();
    let slots = leaked(Slots::colors(texture, texture));
    let handle = slots.at(0);
    state::targets(list.0, 1, &raw const handle, 0, std::ptr::null());
    list.close_only();
    list
}

#[test]
fn a_target_that_stands_is_the_one_of_the_call() {
    let Some(_log) = checked("a_target_that_stands_is_the_one_of_the_call") else { return };
    let target = texture(RGBA8, TARGET);
    assert!(crate::resource::host_resource(target).is_some());
    settle(a_target(target).0);
    no_difference();
}

#[test]
fn a_target_that_ended_since_the_call_is_told() {
    let Some(_log) = checked("a_target_that_ended_since_the_call_is_told") else { return };
    let target = texture(RGBA8, TARGET);
    assert!(crate::resource::host_resource(target).is_some());
    let list = a_target(target);
    let sheet = list.work().sheet.clone().expect("a sheet");
    crate::resource::test_ends(target);
    // Only the comparison: the run itself would read the texture that is gone.
    let _running = crate::packets::check::running(&sheet, 5, true);
    let views = [TargetRef::rtv(leaked(Slots::colors(target, target)).at(0))];
    crate::packets::check::began(&crate::packets::Packet::Targets { targets: Some(&views), depth: None }, 0);
    one_difference("target", &["recording 5, packet 1 (Targets)", "ImageId", "at the run no texture stands"]);
    std::mem::forget(list);
}

#[test]
fn a_target_made_at_an_address_since_the_call_is_told() {
    let Some(_log) = checked("a_target_made_at_an_address_since_the_call_is_told") else { return };
    let at = memory().as_ptr() as u64;
    let first = test_texture_made_at(at, &words(UNORDERED), false);
    let late = Late::call();
    assert_eq!(late.run(|| target_at(at)), Some(first));
    no_difference();
    let second = test_texture_made_at(at, &words(UNORDERED), false);
    assert_eq!(late.run(|| target_at(at)), Some(second));
    one_difference("target_at_address", &[&format!("at the call {:#x}", first as usize), &format!("at the run {:#x}", second as usize), &format!("address {at:#x}")]);
}

#[test]
fn an_object_that_ended_since_the_call_is_told() {
    let Some(_log) = checked("an_object_that_ended_since_the_call_is_told") else { return };
    let at = memory().as_ptr() as u64;
    let object = test_texture_made_at(at, &words(0), true);
    let late = Late::call();
    assert!(late.run(|| object_at(at)).is_some());
    no_difference();
    crate::resource::test_ends(object);
    assert!(late.run(|| object_at(at)).is_none());
    one_difference("object_at_address", &[&format!("at the call {:#x}", object as usize), "at the run nothing"]);
}

#[test]
fn a_placed_texture_made_again_since_the_call_is_told() {
    let Some(_log) = checked("a_placed_texture_made_again_since_the_call_is_told") else { return };
    let at = memory().as_ptr() as u64;
    // Nothing had looked there: the lookup makes it, which is no difference.
    let early = Late::call();
    let first = early.run(|| texture_at(at, &words(0))).expect("a texture").this();
    drop(early);
    let late = Late::call();
    assert_eq!(late.run(|| texture_at(at, &words(0))).expect("the same").this(), first);
    no_difference();
    assert!(last_line().0.contains("placed_texture_first_looked_for=1,"));
    assert_eq!(evict_placed(at, at + 1), 1);
    let second = late.run(|| texture_at(at, &words(0))).expect("another");
    assert_ne!(second.this(), first);
    one_difference("placed_texture_at_address", &[&format!("at the call {:#x}", first as usize), &format!("at the run {:#x}", second.this() as usize)]);
}

#[test]
fn a_target_that_a_run_makes_is_told_as_that() {
    let Some(_log) = checked("a_target_that_a_run_makes_is_told_as_that") else { return };
    let at = memory().as_ptr() as u64;
    let late = Late::call();
    // A placed view with unordered access, as a table's slot is made in a list's run.
    let step = Runs::begin();
    let made = late.run(|| texture_at(at, &words(UNORDERED))).expect("a texture").this();
    drop(step);
    assert_eq!(late.run(|| target_at(at)), Some(made));
    one_difference("target_made_by_a_packet", &["at the call nothing", &format!("at the run {:#x}", made as usize)]);
}

#[test]
fn constants_copied_once_are_held_against_the_call_and_the_submission() {
    let Some(_log) = checked("constants_copied_once_are_held_against_the_call_and_the_submission") else { return };
    let constants = memory();
    let at = constants.as_ptr() as u64;
    let late = Late::call();
    late.run(|| crate::packets::check::constants_copied(at, 256));
    late.sheet.submitted();
    no_difference();
    assert!(last_line().0.contains("constants_of_no_bind=1,"));
    late.run(|| crate::packets::check::constants_copied(at, 256));
    constants[255] = 1;
    late.sheet.submitted();
    one_difference("constants_copy_to_submission", &["hash of the 256 bytes", &format!("address {at:#x}")]);
    crate::packets::check::constants_copied(at, 256);
    assert!(last_line().0.contains("constants_copied_outside_a_run=1"));
}

/// Constants of `size` bytes of which byte `changed` is written between the bind and their copy.
fn constants_written_late(size: u32, changed: usize) {
    let constants = memory();
    let at = constants.as_ptr() as u64;
    let table = memory().as_ptr() as u64;
    assert!(crate::descriptor::test_write(table, crate::descriptor::View::Constant(at, size)));
    // One slot, one constant buffer view (the count at byte 15).
    let layout = std::ptr::from_ref(leaked([0u32, 0, 1, 1 << 24, 0, 0, 0, 0])) as u64;
    let late = Late::call();
    let bind = || late.sheet.table(true, 0, table, &TableNote::Fill(crate::tablefill::Filled::by(layout)));
    let run = || {
        late.run(|| {
            crate::packets::check::began(&crate::packets::Packet::Table { compute: true, slot: 0, handle: table, note: TableNote::Nothing, writes: None }, 0);
            crate::packets::check::constants_copied(at, size as usize);
        });
    };
    bind();
    run();
    no_difference();
    assert!(last_line().0.contains("constants_copied=1,constants=1,"), "{}", last_line().0);
    bind();
    constants[changed] = 1;
    run();
    one_difference("constants_call_to_copy", &["(Table)", &format!("hash of the {size} bytes"), &format!("address {at:#x}")]);
}

#[test]
fn constants_written_between_the_bind_and_their_copy_are_told() {
    if checked("constants_written_between_the_bind_and_their_copy_are_told").is_some() {
        constants_written_late(256, 3);
    }
}

#[test]
fn the_last_byte_of_64_kib_of_constants_is_held_against_the_call() {
    if checked("the_last_byte_of_64_kib_of_constants_is_held_against_the_call").is_some() {
        constants_written_late(0x1_0000, 0xFFFF);
    }
}

#[test]
fn packets_run_before_the_submission_are_counted_by_what_ran_them() {
    let Some(_log) = checked("packets_run_before_the_submission_are_counted_by_what_ran_them") else { return };
    let list = TitleList::new();
    for k in 0..5 {
        state::stencil_ref(list.0, k);
    }
    crate::list::settle_all(Cause::Rays);
    list.close_only();
    settle(list.0);
    let line = last_line().0;
    assert!(line.contains("packets=[at_submission=1,before_it=5,by=[close=0,upscaler=0,rays=5,target=0,object=0,read_back=0]]"), "only the Close was left: {line}");
}

#[test]
fn a_change_with_no_list_behind_it_keeps_nothing() {
    let Some(_log) = checked("a_change_with_no_list_behind_it_keeps_nothing") else { return };
    let table = &crate::packets::check::at::TARGETS;
    let found: What = [0x77, 0];
    for at in 0..5_000u64 {
        table.changed(0x9000 + at, Some(found));
    }
    let late = Late::call();
    late.run(|| table.looked(0x9000, Some(found)));
    no_difference();
    // Past what is kept, the old answers go and are said to be gone.
    for at in 0..2_000u64 {
        table.changed(0x9000 + at, None);
    }
    late.run(|| table.looked(0x9000, None));
    let line = last_line().0;
    assert!(line.contains("differences=0 ") && line.contains("old_answers_let_go=1,"), "{line}");
}
