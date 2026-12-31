//! What wrote a place of the fed heap lately, for the probe at a picture (`crate::texprobe`, `VSV_TEXTURE_PROBE=1`): the title's announcements and how each went up, the copies a submission took, and the writes the title's lists declare on the card. Where the card's bytes are others than title memory's, the last of these says why.

use std::collections::VecDeque;

use super::*;
use super::direct::Copied;

/// Turns kept, the one under way among them.
const TURNS: usize = 5;
/// Bytes of an announcement kept from this size on.
const KEPT: usize = 4 << 10;
/// Events said of one place.
const SAID: usize = 14;

/// How a range came to the card's memory.
#[derive(Debug)]
enum How {
    /// Written straight there.
    Straight(Event),
    /// Queued as a copy, for this reason.
    Queued(Event, Copied),
    /// A copy of it was taken by this submission.
    Taken(u64),
    /// A list may write it on the card: for which program, and from where that was declared.
    List(String, &'static std::panic::Location<'static>),
    /// A program was given it as a root view to write.
    Root(String),
}

struct Entry {
    from: usize,
    to: usize,
    how: How,
    /// The last list begun, the submissions begun and finished.
    list: u64,
    begun: u64,
    finished: u64,
    /// Title memory's bytes then.
    bytes: Option<Vec<u8>>,
}

thread_local! {
    /// The program whose tables this thread binds.
    static PROGRAM: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// This thread binds for the program `name` names from now on.
pub(crate) fn program(name: impl FnOnce() -> String) {
    if crate::texprobe::on() {
        PROGRAM.set(name());
    }
}

/// What [`block`] said, by program, whether it writes, and the power of two its bytes reach: some blocks have another size each frame.
static BLOCKS: Mutex<std::collections::BTreeSet<(String, bool, u32)>> = Mutex::new(std::collections::BTreeSet::new());
const BLOCKS_SAID: usize = 256;

/// The bound program has a view of all of the heap to write: said once for each.
fn whole(from: usize, to: usize, by: &std::panic::Location<'_>) {
    let program = PROGRAM.with_borrow(String::clone);
    let mut said = BLOCKS.lock().unwrap_or_else(PoisonError::into_inner);
    if said.len() < BLOCKS_SAID && said.insert((program.clone(), true, (to - from).ilog2())) {
        tracing::info!(program, at = format_args!("{from:#x}"), len = to - from, %by, "heap probe: a program may write anywhere in the heap, through one view of it (said once for each program)");
    }
}

/// A program was given a view of `[from, to)`: one of the larger blocks of a frame heap is said, once for each program and power of two.
fn block(from: usize, to: usize, writes: bool) {
    if !(64 << 10..16 << 20).contains(&(to - from)) || !LANES.direct.is_filled(from, to) {
        return;
    }
    let program = PROGRAM.with_borrow(String::clone);
    if writes {
        let mut written = WRITTEN.lock().unwrap_or_else(PoisonError::into_inner);
        if written.len() == BLOCKS_SAID {
            written.pop_front();
        }
        written.push_back((from, to - from));
    }
    let mut said = BLOCKS.lock().unwrap_or_else(PoisonError::into_inner);
    if said.len() < BLOCKS_SAID && said.insert((program.clone(), writes, (to - from).ilog2())) {
        tracing::info!(program, at = format_args!("{from:#x}"), len = to - from, writes, "heap probe: a program has a view of a large block of a frame heap (said once for each program and power of two)");
    }
}

/// The last blocks a program was given to write: where they begin, and their bytes.
static WRITTEN: Mutex<VecDeque<(usize, usize)>> = Mutex::new(VecDeque::new());

/// The program `name` names was given `address` as a root view: said once if one of [`WRITTEN`] begins there.
pub(super) fn root_reads(address: usize, name: impl FnOnce() -> String) {
    if !crate::texprobe::on() {
        return;
    }
    let block = WRITTEN.lock().unwrap_or_else(PoisonError::into_inner).iter().rev().find(|b| b.0 == address).copied();
    let Some((_, len)) = block else { return };
    let program = name();
    let mut said = BLOCKS.lock().unwrap_or_else(PoisonError::into_inner);
    if said.len() < BLOCKS_SAID && said.insert((program.clone(), false, len.ilog2())) {
        tracing::info!(program, at = format_args!("{address:#x}"), len, "heap probe: a program has a root view of a block another wrote (said once for each program and power of two)");
    }
}

/// A list reads `[from, to)` through a view.
pub(crate) fn list_reads(from: u64, len: u64) {
    if crate::texprobe::on() && holds(from, len) {
        block(from as usize, (from + len) as usize, false);
    }
}

static TURNED: Mutex<VecDeque<Vec<Entry>>> = Mutex::new(VecDeque::new());

fn note(from: usize, to: usize, how: How, keep: bool) {
    let bytes = (keep && to - from >= KEPT).then(|| {
        let mut bytes = vec![0; to - from];
        crate::host::read_title(from as *const u8, &mut bytes).then_some(bytes)
    });
    let entry = Entry { from, to, how, list: crate::reclaim::HOST.ticket([0; 3]).recording(), begun: crate::host::started(), finished: crate::host::finished(), bytes: bytes.flatten() };
    let mut turned = TURNED.lock().unwrap_or_else(PoisonError::into_inner);
    if turned.is_empty() {
        turned.push_back(Vec::new());
    }
    if let Some(now) = turned.back_mut() {
        now.push(entry);
    }
}

/// `[from, to)` was announced as `event`: written straight, or queued for the reason given.
pub(super) fn announced(from: usize, to: usize, event: Event, queued: Option<Copied>) {
    if crate::texprobe::on() {
        note(from, to, queued.map_or(How::Straight(event), |why| How::Queued(event, why)), true);
    }
}

/// Submission `number` took a copy into `[from, to)`.
pub(super) fn taken(from: usize, to: usize, number: u64) {
    if crate::texprobe::on() {
        note(from, to, How::Taken(number), false);
    }
}

/// A list may write `[from, to)`, declared at `by`.
pub(super) fn list_writes(from: usize, to: usize, by: &'static std::panic::Location<'static>) {
    if crate::texprobe::on() {
        note(from, to, How::List(PROGRAM.with_borrow(String::clone), by), false);
        if to - from > 64 << 20 {
            whole(from, to, by);
        } else {
            block(from, to, true);
        }
    }
}

/// The program `name` names was given `address` as a root view to write.
pub(super) fn root_writes(address: usize, name: impl FnOnce() -> String) {
    if crate::texprobe::on() && LANES.range().is_some_and(|(start, end)| (start..end).contains(&address)) {
        note(address, address + 1, How::Root(name()), false);
    }
}

pub(super) fn turned() {
    if crate::texprobe::on() {
        let mut turned = TURNED.lock().unwrap_or_else(PoisonError::into_inner);
        turned.push_back(Vec::new());
        while turned.len() > TURNS {
            turned.pop_front();
        }
    }
}

/// What came to `[from, to)`, whose bytes are `went` in title memory and `card` on the card, the latest first; a declared write of the whole heap says nothing of the place and is counted alone.
pub(crate) fn of(from: usize, to: usize, went: &[u8], card: &[u8]) -> Vec<String> {
    let turned = TURNED.lock().unwrap_or_else(PoisonError::into_inner);
    let mut whole = 0;
    let mut out = Vec::new();
    let mut entries = 0;
    for (ago, turn) in turned.iter().rev().enumerate() {
        // Root views are a place and no size: those from a little before it on.
        let meets = |e: &&Entry| match e.how {
            How::Root(_) => from <= e.from && e.from < to,
            _ => e.from < to && from < e.to,
        };
        for e in turn.iter().rev().filter(meets) {
            if matches!(e.how, How::List(..)) && e.to - e.from > 64 << 20 {
                whole += 1;
                continue;
            }
            entries += 1;
            if out.len() >= SAID {
                continue;
            }
            let alike = e.bytes.as_ref().map(|bytes| {
                let (a, b) = (from.max(e.from), to.min(e.to));
                let then = &bytes[a - e.from..b - e.from];
                let same = |other: &[u8]| then.iter().zip(&other[a - from..b - from]).filter(|(x, y)| x == y).count();
                format!(" its bytes then: {} of {} as title memory now, {} as the card", same(went), b - a, same(card))
            });
            out.push(format!(
                "{ago} turns ago {:#x}..{:#x} {:?} list={} begun={} finished={}{}",
                e.from,
                e.to,
                e.how,
                e.list,
                e.begun,
                e.finished,
                alike.unwrap_or_default()
            ));
        }
    }
    out.push(format!("({entries} in all, and {whole} declared writes of the whole heap; now begun={} finished={})", crate::host::started(), crate::host::finished()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_came_to_a_place_is_told_latest_first_with_whose_bytes_they_were() {
        let bytes = |b: u8| Some(vec![b; 16]);
        let entry = |from, to, how, bytes| Entry { from, to, how, list: 1, begun: 2, finished: 3, bytes };
        let here = std::panic::Location::caller();
        let old = vec![entry(100, 116, How::Straight(Event::WriteBack), bytes(7)), entry(0, 128 << 20, How::List("w".into(), here), None)];
        let new = vec![entry(100, 116, How::Queued(Event::Flip, Copied::Behind), bytes(1)), entry(300, 301, How::Root("p".into()), None), entry(108, 109, How::Root("q".into()), None)];
        *TURNED.lock().unwrap() = VecDeque::from([old, new]);
        let said = of(104, 112, &[1; 8], &[7; 8]);
        *TURNED.lock().unwrap() = VecDeque::new();
        assert_eq!(said.len(), 4, "{said:#?}");
        assert!(said[0].starts_with("0 turns ago 0x6c..0x6d Root(\"q\")"), "{said:#?}");
        assert!(said[1].contains("Queued(Flip, Behind)") && said[1].contains("8 of 8 as title memory now, 0 as the card"), "{said:#?}");
        assert!(said[2].starts_with("1 turns ago") && said[2].contains("Straight(WriteBack)") && said[2].contains("0 of 8 as title memory now, 8 as the card"), "{said:#?}");
        assert!(said[3].starts_with("(3 in all, and 1 declared"), "{said:#?}");
    }
}
