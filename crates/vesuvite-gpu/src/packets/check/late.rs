//! For tests of the lookups that a late packet makes: a packet of a list that is held while the title changes what it finds. Only for a test alone in its process, with [`super::ENV`] set.

use std::sync::Arc;

use super::{Sheet, began, on, running, told};
use crate::list::asof;
use crate::packets::Packet;
use crate::packets::kinds::Epoch;
use crate::test_child::WaitingList;

/// `test` in a child process that checks late packets; false in the parent.
pub(crate) fn checking(test: &str) -> bool {
    let child = crate::test_child::run_in_isolated_child_with("VSV_TEST_PACKET_CHECK", test, |child| {
        child.env(super::ENV, "1");
    });
    assert!(!child || on());
    child
}

/// A packet at its call.
pub(crate) struct Late {
    /// Holds a packet, so that what changes is kept.
    _held: Option<WaitingList>,
    pub(crate) sheet: Arc<Sheet>,
    recording: u64,
    number: u64,
}

impl Late {
    pub(crate) fn call() -> Self {
        let held = WaitingList::new();
        Self { _held: Some(held), sheet: Sheet::of(7).expect("late packets are checked"), recording: 21, number: asof::number() }
    }

    /// As [`Self::call`], but no list lives for it, which the title's calls never are: what ends since is kept for nobody.
    pub(crate) fn call_of_no_list() -> Self {
        Self { _held: None, sheet: Sheet::of(7).expect("late packets are checked"), recording: 21, number: asof::number() }
    }

    /// One of the title's own list `list`.
    pub(crate) fn of(list: &WaitingList) -> Self {
        let (sheet, recording) = crate::list::sheet_of(list.this()).expect("late packets are checked");
        Self { _held: None, sheet, recording, number: asof::number() }
    }

    /// Its run, with `f` in place of what a packet looks up.
    pub(crate) fn run<R>(&self, f: impl FnOnce() -> R) -> R {
        let _running = running(&self.sheet, self.recording, true);
        began(&Packet::Epoch(&Epoch { number: self.number }), self.number);
        f()
    }
}

/// The report's lines, and whether anything at all was compared.
fn last_lines() -> (Vec<String>, bool) {
    let (lines, blind) = told::lines();
    (lines, !blind.contains(&"at all"))
}

/// What the report says nothing was compared of.
pub(crate) fn blind() -> Vec<&'static str> {
    told::lines().1
}

/// The report tells of no difference.
#[track_caller]
pub(crate) fn no_difference() {
    let (lines, compared) = last_lines();
    assert!(compared && lines.len() == 1 && lines[0].contains("differences=0 "), "{lines:#?}");
}

/// The report tells of one difference alone, of the kind `kind`, with each of `words` in its line.
#[track_caller]
pub(crate) fn one_difference(kind: &str, words: &[&str]) {
    let (lines, _) = told::lines();
    assert_eq!(lines.len(), 2, "{lines:#?}");
    assert!(lines[0].starts_with(&format!("packet_check: {kind}: 1 (")) && lines[1].contains("differences=1 "), "{lines:#?}");
    for word in words {
        assert!(lines[0].contains(word), "{word:?} in {}", lines[0]);
    }
    println!("{}", lines[0]);
}

/// The report's last line, where nothing was compared or something says how much.
pub(crate) fn last_line() -> (String, bool) {
    let (mut lines, compared) = last_lines();
    (lines.pop().expect("a last line"), compared)
}
