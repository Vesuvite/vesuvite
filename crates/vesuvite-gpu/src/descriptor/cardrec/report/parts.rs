//! What the parts of a view call cost, whether its view was written shortly before, whether a context changes threads, and what the parts of the submit thread's two points cost.

use std::cell::{Cell, RefCell};
use std::fmt::Write as _;
use std::time::Instant;

use super::{Counts, LOCAL, N, add};

/// One view call of a context in as many is timed by its parts, and one in as many is looked for among the thread's last ones.
const PARTS_TOGETHER: u32 = 64;
/// How many views back a thread looks.
const LAST: usize = 256;

struct Recent {
    keys: RefCell<[u64; LAST]>,
    n: Cell<u32>,
}

thread_local! {
    static RECENT: Recent = const { Recent { keys: RefCell::new([0; LAST]), n: Cell::new(0) } };
}

/// Notes the key of a view a context gets, and looks for one in [`PARTS_TOGETHER`] among the thread's last [`LAST`]: at any place, the same one too.
pub(in super::super) fn written(key: u64, constants: bool) {
    // A thread that ends notes nothing more.
    let _ = RECENT.try_with(|recent| {
        let n = recent.n.replace(recent.n.get().wrapping_add(1));
        let keys = &mut *recent.keys.borrow_mut();
        if n % PARTS_TOGETHER == 0 {
            let (looked, seen) = if constants { (N::ConstantsLooked, N::ConstantsSeen) } else { (N::BuffersLooked, N::BuffersSeen) };
            add(looked, 1);
            add(seen, keys.contains(&key).into());
        }
        keys[n as usize % LAST] = key;
    });
}

/// Whether the parts of this view call are timed.
#[derive(Clone, Copy)]
pub(in super::super) struct Parts(bool);

impl Parts {
    pub(in super::super) const NONE: Self = Self(false);

    /// For a view call of a context after its `census::call`. Never one that is timed whole: those are the calls whose count [`super::TOGETHER`] divides.
    pub(in super::super) fn due() -> Self {
        const { assert!(super::TOGETHER.is_multiple_of(PARTS_TOGETHER)) };
        let due = Self(LOCAL.try_with(|local| local.calls.get() % PARTS_TOGETHER == PARTS_TOGETHER / 2).unwrap_or(false));
        if due.0 {
            add(N::PartsTimed, 1);
            // What a look at the clock adds to each part.
            due.time(N::ClockNanos, || ());
        }
        due
    }

    #[inline]
    pub(in super::super) fn time<R>(self, part: N, work: impl FnOnce() -> R) -> R {
        if self.0 { timed(part, work) } else { work() }
    }
}

/// Runs a part of the submit thread's work, or of a view call that is timed.
pub(in super::super) fn timed<R>(part: N, work: impl FnOnce() -> R) -> R {
    let started = Instant::now();
    let done = work();
    add(part, started.elapsed().as_nanos() as u64);
    done
}

pub(super) fn line(c: &Counts, frames: u64) -> String {
    let n = |what: N| c[what as usize];
    let each = |what: N| n(what) as f64 / n(N::PartsTimed).max(1) as f64;
    let mut out = format!(
        "parts_ns[place={:.0} record={:.0} let_go={:.0}, each with clock={:.0}, of {} timed]; key_among_last_{LAST}[constants={} of {} buffers={} of {}]; context_thread_changes={:.1}; points_parts_us[",
        each(N::PlaceNanos),
        each(N::RecordNanos),
        each(N::LetGoNanos),
        each(N::ClockNanos),
        n(N::PartsTimed),
        n(N::ConstantsSeen),
        n(N::ConstantsLooked),
        n(N::BuffersSeen),
        n(N::BuffersLooked),
        n(N::ThreadChanges) as f64 / frames as f64,
    );
    let parts = [("moved", N::MovedNanos), ("keys", N::KeysNanos), ("leaving", N::LeavingNanos), ("free", N::FreeNanos), ("check", N::CheckNanos), ("send", N::SendNanos)];
    for (i, (name, part)) in parts.into_iter().enumerate() {
        let _ = write!(out, "{}{name}={:.1}", if i == 0 { "" } else { " " }, n(part) as f64 / frames as f64 / 1000.0);
    }
    out.push_str(" a frame]");
    out
}

#[cfg(test)]
mod tests {
    use super::super::{COUNTS, Local, totals};
    use super::*;

    /// What this thread and those that ended counted of `what` while `work` ran on a thread of its own.
    fn counted(what: [N; 2], work: impl FnOnce() + Send) -> [u64; 2] {
        std::thread::scope(|scope| {
            let counts = scope.spawn(|| {
                LOCAL.with(Local::flush);
                work();
                what.map(|what| LOCAL.with(|local| local.counts[what as usize].get()))
            });
            counts.join().unwrap()
        })
    }

    #[test]
    fn a_view_is_found_again_as_long_as_it_is_among_the_last_ones() {
        let buffers = [N::BuffersLooked, N::BuffersSeen];
        let looks = 3 * LAST as u64 / u64::from(PARTS_TOGETHER);
        assert_eq!(counted(buffers, || (0..3 * LAST as u64).for_each(|n| written(1 + n, false))), [looks, 0], "each another");
        // Every key comes back after 200 others, from the 201st call on.
        let again = (0..3 * LAST as u64).step_by(PARTS_TOGETHER as usize).filter(|n| *n >= 200).count() as u64;
        assert_eq!(counted(buffers, || (0..3 * LAST as u64).for_each(|n| written(1 + n % 200, false))), [looks, again]);
        assert_eq!(counted(buffers, || (0..3 * LAST as u64).for_each(|n| written(1 + n % 300, false))), [looks, 0], "too long ago");
        assert_eq!(counted([N::ConstantsLooked, N::ConstantsSeen], || (0..128).for_each(|_| written(7, true))), [2, 1]);
    }

    #[test]
    fn parts_are_timed_once_in_64_calls_and_never_in_one_that_is_timed_whole() {
        let timed = counted([N::PartsTimed, N::PlaceNanos], || {
            for _ in 0..512 {
                let whole = super::super::due();
                let parts = Parts::due();
                assert!(!(whole && parts.0));
                parts.time(N::Behind, || ());
            }
        });
        assert_eq!(timed, [8, 0]);
    }

    #[test]
    fn the_line_gives_the_parts_of_a_view_and_of_the_points() {
        let mut c = [0; COUNTS];
        (c[N::PartsTimed as usize], c[N::PlaceNanos as usize], c[N::ClockNanos as usize]) = (10, 450, 200);
        (c[N::BuffersLooked as usize], c[N::BuffersSeen as usize], c[N::ThreadChanges as usize]) = (30, 4, 25);
        c[N::CheckNanos as usize] = 1_200_000;
        assert_eq!(
            line(&c, 10),
            "parts_ns[place=45 record=0 let_go=0, each with clock=20, of 10 timed]; key_among_last_256[constants=0 of 0 buffers=4 of 30]; context_thread_changes=2.5; points_parts_us[moved=0.0 keys=0.0 leaving=0.0 free=0.0 check=120.0 send=0.0 a frame]"
        );
        assert_eq!(totals().len(), COUNTS);
    }
}
