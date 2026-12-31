use vesuvite_gpu_abi::{DrawCall, DrawRecord, IndirectClampParams};

use super::*;
use crate::card_counts::of_this_thread;

/// The rig; without one the test says so past the harness, which shows nothing of a test that passes.
fn asked() -> Option<Rig> {
    use std::io::Write as _;
    let rig = Rig::new();
    if rig.is_none() {
        let _ = writeln!(std::io::stderr(), "NOT ASKED {}: no card to count on", std::thread::current().name().unwrap_or("test"));
    }
    rig
}

/// What `run` counted: the title's draws and dispatches, then ours.
fn counts(run: impl FnOnce()) -> [u64; 4] {
    let before = of_this_thread();
    run();
    let now = of_this_thread();
    std::array::from_fn(|at| now[at] - before[at])
}

#[test]
fn the_titles_work_counts_once_it_is_recorded_and_ours_apart() {
    let Some(rig) = asked() else { return };
    let (b, cmd) = (&rig.backend, rig.cmd);
    let words = rig.words(0, 0xE1);
    let gone = CmdListHandle::from_parts(u32::MAX, u32::MAX);
    let (args, sig) = one_group(b);
    let of = |call| DrawRecord { call, ..DrawRecord::default() };
    let draw = DrawCall::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 };

    b.cmd_set_pipeline(cmd, rig.draw);
    b.cmd_set_pipeline(cmd, rig.dispatch);
    let refused = counts(|| {
        assert!(!b.cmd_draw_instanced(cmd, 3, 1, 0, 0), "a draw without words");
        assert!(!b.cmd_record_draw(cmd, &of(draw)));
        b.cmd_dispatch(cmd, 1, 1, 1);
        b.cmd_dispatch(gone, 1, 1, 1);
        assert!(!b.cmd_execute_indirect_checked(cmd, sig, 1, args, 0, None));
        assert!(!b.cmd_execute_indirect_checked(cmd, sig, 0, args, 0, None));
        assert!(b.cmd_record_draw(cmd, &DrawRecord::default()), "a record without a call");
    });
    assert_eq!(refused[..2], [0, 0], "refused: {refused:?}");

    rig.bind_words(false, &words);
    assert_eq!(counts(|| rig.draw(0)), [1, 0, 0, 0]);
    assert_eq!(counts(|| assert!(b.cmd_record_draw(cmd, &of(draw)))), [1, 0, 0, 0]);
    rig.bind_words(true, &words);
    assert_eq!(counts(|| b.cmd_dispatch(cmd, 1, 1, 1)), [0, 1, 0, 0]);
    assert_eq!(counts(|| assert!(b.cmd_execute_indirect_checked(cmd, sig, 1, args, 0, None))), [0, 1, 0, 1], "the clamp ahead of it is ours");
    assert_eq!(counts(|| b.cmd_execute_indirect_direct(cmd, sig, 1, args, 0, None))[..2], [0, 1], "the one that may fall back to the other");
    let (one, _) = one_group(b);
    let counted = counts(|| assert!(b.cmd_execute_indirect_direct_checked(cmd, sig, 1, args, 0, Some((one, 0)))));
    assert_eq!(counted, [0, 1, 0, 1], "with a count buffer it goes through the other, and counts once");
    b.destroy_command_signature(sig);
    assert_eq!(counts(|| assert!(!b.cmd_execute_indirect_checked(cmd, sig, 1, args, 0, None))), [0; 4], "its signature is gone");
    rig.run(1);
}

#[test]
fn a_pass_of_ours_counts_only_what_it_records() {
    let Some(rig) = asked() else { return };
    let (b, cmd) = (&rig.backend, rig.cmd);
    let (from, to) = depths(&rig);
    assert_eq!(counts(|| our_draw(&rig, from, to)), [0, 0, 1, 0], "a copy that is a draw");
    let missing = ImageId::from_parts(u32::MAX, u32::MAX);
    let present = |list, src| b.cmd_present_plane(list, rig.target, [SIDE; 2], DxgiFormat::R8G8B8A8_UNORM, src, DxgiFormat::R8G8B8A8_UNORM, false, 1.0, 200.0, 0);
    let shown = image(b, DxgiFormat::R8G8B8A8_UNORM, 1);
    assert_eq!(counts(|| present(cmd, shown)), [0, 0, 1, 0]);

    let (args, _) = one_group(b);
    let at = b.buffer_gpu_address(args);
    let clamp = |records| b.cmd_clamp_indirect(cmd, &IndirectClampParams { kind: 2, stride: 12, records, args_offset: 0, has_count: 0, count_offset: 0 }, at, 0, at + 64, at + 128);
    assert_eq!(counts(|| clamp(1)), [0, 0, 0, 1]);
    assert_eq!(counts(|| clamp(0)), [0; 4], "nothing to clamp");
    rig.run(0);

    let list = b.create_cmd_list(QueueKind::Graphics, true).expect("list");
    assert_eq!(counts(|| present(list, missing)), [0; 4], "its image is gone");
    assert_eq!(counts(|| present(CmdListHandle::from_parts(u32::MAX, u32::MAX), shown)), [0; 4], "its list is gone");
    b.destroy_cmd_list(list);
}
