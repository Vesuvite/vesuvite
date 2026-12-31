use std::collections::BTreeMap;

use super::*;

const CMD: u64 = 0x7f00;
const LIVE_BOTTOM: u32 = 3_321_343;

struct Ring(BTreeMap<u32, Marker>);

impl Ring {
    fn new(markers: &[(u32, u64, &str)]) -> Self {
        Self(markers.iter().map(|&(id, cmd, label)| (id, Marker { id, cmd, label: label.into() })).collect())
    }

    fn judge(&self, bottom: Option<u32>, top: Option<u32>) -> Verdict {
        self.judge_all(&[Window { queue: "graphics", bottom, top, busy: false }], 0)
    }

    fn judge_all(&self, windows: &[Window], host: u32) -> Verdict {
        let last = self.0.keys().next_back().copied().unwrap_or(0);
        judge(windows, host, last, &|id| self.0.get(&id).cloned())
    }
}

/// The live Xid 109 sequence: the hung dispatch is the one recorded at the BOTTOM marker.
fn live() -> Ring {
    Ring::new(&[
        (LIVE_BOTTOM - 4, CMD, "cmd_begin(Graphics)"),
        (LIVE_BOTTOM - 3, CMD, "cs:11111111 8x8x1"),
        (LIVE_BOTTOM - 2, CMD, "dispatch"),
        (LIVE_BOTTOM - 1, CMD, "cs:0a5ecfee 160x90x1"),
        (LIVE_BOTTOM, CMD, "dispatch"),
        (LIVE_BOTTOM + 1, CMD, "cs:5cf00dc3 160x90x1"),
        (LIVE_BOTTOM + 2, CMD, "dispatch"),
        (LIVE_BOTTOM + 3, CMD, "cmd_end(Graphics)"),
    ])
}

fn shaders(v: &Verdict) -> Vec<Option<&str>> {
    v.candidates.iter().map(|c| c.shader.as_deref()).collect()
}

#[test]
fn the_bottom_marker_names_the_hung_dispatch_and_a_top_label_was_never_dispatched() {
    let v = live().judge(Some(LIVE_BOTTOM), Some(LIVE_BOTTOM + 1));
    assert!(v.certain(), "{v}");
    assert_eq!(shaders(&v), [Some("cs:0a5ecfee 160x90x1")]);
    let line = v.to_string();
    assert!(line.starts_with("SUSPECT graphics:3321343 `dispatch` of cs:0a5ecfee"), "{line}");
    assert!(line.contains("not started: 3321344 `cs:5cf00dc3"), "{line}");
}

#[test]
fn a_top_marker_on_an_operation_makes_it_a_second_candidate() {
    let v = live().judge(Some(LIVE_BOTTOM), Some(LIVE_BOTTOM + 2));
    assert!(!v.certain());
    assert_eq!(shaders(&v), [Some("cs:0a5ecfee 160x90x1"), Some("cs:5cf00dc3 160x90x1")]);
    assert!(v.to_string().starts_with("AMBIGUOUS"), "{v}");
    assert!(v.not_started.is_empty());
}

#[test]
fn markers_of_a_parallel_list_are_not_candidates() {
    let mut ring = live();
    for (id, label) in [(LIVE_BOTTOM + 10, "dispatch"), (LIVE_BOTTOM - 10, "cmd_begin(Graphics)")] {
        ring.0.insert(id, Marker { id, cmd: 0xbeef, label: label.into() });
    }
    let spread = Ring::new(&[
        (1, CMD, "cmd_begin(Graphics)"),
        (2, 0xbeef, "cmd_begin(Graphics)"),
        (3, CMD, "cs:aaaa 1x1x1"),
        (4, 0xbeef, "cs:bbbb 1x1x1"),
        (5, CMD, "dispatch"),
        (6, 0xbeef, "dispatch"),
        (7, CMD, "cs:cccc 1x1x1"),
    ]);
    let v = spread.judge(Some(5), Some(7));
    assert!(v.certain(), "{v}");
    assert_eq!(shaders(&v), [Some("cs:aaaa 1x1x1")]);
    assert!(ring.judge(Some(LIVE_BOTTOM), Some(LIVE_BOTTOM + 1)).certain());
}

#[test]
fn an_operation_without_its_own_label_does_not_borrow_an_older_one() {
    let ring = Ring::new(&[(1, CMD, "cmd_begin(Compute)"), (2, CMD, "cs:aaaa 1x1x1"), (3, CMD, "dispatch"), (4, CMD, "dispatch"), (5, CMD, "cs:bbbb 1x1x1")]);
    let v = ring.judge(Some(4), Some(5));
    assert_eq!(shaders(&v), [None]);
    assert!(v.to_string().contains("<no shader label>"), "{v}");
}

#[test]
fn indirect_and_render_pass_operations_are_named_with_a_doubt() {
    for (op, why) in [("execute_indirect", "clamps its arguments"), ("indirect_direct", "several dispatches"), ("draw_indexed", "render pass"), ("dispatch_mesh", "render pass")] {
        let ring = Ring::new(&[(1, CMD, "cmd_begin(Graphics)"), (2, CMD, "x:aaaa"), (3, CMD, op), (4, CMD, "x:bbbb")]);
        let v = ring.judge(Some(3), Some(4));
        assert!(!v.certain(), "{op}");
        assert_eq!(shaders(&v), [Some("x:aaaa")], "{op}");
        assert!(v.to_string().contains(why), "{op}: {v}");
    }
}

#[test]
fn a_bottom_marker_that_is_no_operation_admits_unmarked_work() {
    let v = live().judge(Some(LIVE_BOTTOM - 1), Some(LIVE_BOTTOM));
    assert!(!v.certain());
    assert_eq!(shaders(&v), [Some("cs:0a5ecfee 160x90x1")]);
    assert!(v.to_string().contains("work without a marker"), "{v}");
    let list_body = live().judge(Some(LIVE_BOTTOM - 4), Some(LIVE_BOTTOM - 4));
    assert!(list_body.candidates.is_empty() && list_body.to_string().starts_with("UNKNOWN"), "{list_body}");
}

#[test]
fn missing_and_overwritten_markers_are_reported() {
    let no_bottom = live().judge(None, Some(LIVE_BOTTOM + 1));
    assert!(!no_bottom.certain() && no_bottom.candidates.len() == 2, "{no_bottom}");
    assert!(no_bottom.to_string().contains("no BOTTOM marker"), "{no_bottom}");
    let wrapped = live().judge(Some(7), Some(LIVE_BOTTOM + 1));
    assert!(!wrapped.certain() && wrapped.to_string().contains("BOTTOM marker 7 is no longer in the ring"), "{wrapped}");
    let nothing = live().judge(None, None);
    assert!(nothing.candidates.is_empty() && nothing.to_string().contains("no queue checkpoints"), "{nothing}");
}

#[test]
fn bottom_and_top_in_different_lists_list_both_sides() {
    let ring = Ring::new(&[
        (1, 1, "cmd_begin(Graphics)"),
        (2, 1, "cs:aaaa 1x1x1"),
        (3, 1, "dispatch"),
        (4, 1, "cmd_end(Graphics)"),
        (5, 2, "cmd_begin(Graphics)"),
        (6, 2, "cs:bbbb 1x1x1"),
        (7, 2, "dispatch"),
        (8, 1, "cmd_begin(Graphics)"),
        (9, 1, "dispatch"),
    ]);
    let v = ring.judge(Some(3), Some(7));
    assert!(!v.certain());
    assert_eq!(shaders(&v), [Some("cs:aaaa 1x1x1"), Some("cs:bbbb 1x1x1")]);
    assert!(v.to_string().contains("different command lists"), "{v}");
    let next_recording = ring.judge(Some(3), Some(9));
    assert!(next_recording.to_string().contains("different command lists"), "{next_recording}");
}

#[test]
fn an_idle_queue_adds_nothing_beside_a_hung_one() {
    let mut ring = live();
    ring.0.insert(9, Marker { id: 9, cmd: 0xc0, label: "cmd_end(Compute)".into() });
    let idle = Window { queue: "compute", bottom: Some(9), top: Some(9), busy: false };
    let hung = Window { queue: "graphics", bottom: Some(LIVE_BOTTOM), top: Some(LIVE_BOTTOM + 1), busy: false };
    let v = ring.judge_all(&[idle, hung], 0);
    assert!(v.certain(), "{v}");
    let unread = ring.judge_all(&[Window { queue: "copy", busy: true, ..Window::default() }, hung], 0);
    assert!(!unread.certain() && unread.to_string().contains("copy queue was busy"), "{unread}");
}

#[test]
fn a_host_marker_alone_never_names_one_culprit() {
    let v = live().judge_all(&[Window { queue: "graphics", bottom: None, top: None, busy: false }], LIVE_BOTTOM);
    assert!(!v.certain());
    assert_eq!(shaders(&v), [Some("cs:11111111 8x8x1"), Some("cs:0a5ecfee 160x90x1"), Some("cs:5cf00dc3 160x90x1")]);
}
