use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The view kind of a descriptor write, in the order of the `desc_writes` line.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub(crate) enum WriteKind {
    EventSrvImage,
    SrvImage,
    UavImage,
    SrvBuffer,
    UavBuffer,
    RawSrvBuffer,
    RawUavBuffer,
    Cbv,
    NullSrv,
    NullUav,
    NullSlot,
    Sampler,
}

impl WriteKind {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::EventSrvImage => "event_srv_image",
            Self::SrvImage => "srv_image",
            Self::UavImage => "uav_image",
            Self::SrvBuffer => "srv_buffer",
            Self::UavBuffer => "uav_buffer",
            Self::RawSrvBuffer => "raw_srv_buffer",
            Self::RawUavBuffer => "raw_uav_buffer",
            Self::Cbv => "cbv",
            Self::NullSrv => "null_srv",
            Self::NullUav => "null_uav",
            Self::NullSlot => "null_slot",
            Self::Sampler => "sampler",
        }
    }
}

const KINDS: usize = WriteKind::Sampler as usize + 1;
const FLUSH_EVERY: u32 = 64;

/// The writes of every thread since the last `desc_writes` line.
static WRITES: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

/// This thread's counts not yet added to [`WRITES`]: added every [`FLUSH_EVERY`], and the rest when the thread ends.
struct Local {
    counts: [Cell<u32>; KINDS],
}

impl Local {
    const fn new() -> Self {
        Self { counts: [const { Cell::new(0) }; KINDS] }
    }

    fn drain_into(&self, sink: &[AtomicU64; KINDS]) {
        for (count, total) in self.counts.iter().zip(sink) {
            total.fetch_add(u64::from(count.replace(0)), Relaxed);
        }
    }
}

impl Drop for Local {
    fn drop(&mut self) {
        self.drain_into(sink());
    }
}

thread_local! {
    static LOCAL: Local = const { Local::new() };
}

#[cfg(test)]
thread_local! {
    static REDIRECT: Cell<Option<&'static [AtomicU64; KINDS]>> = const { Cell::new(None) };
}

fn sink() -> &'static [AtomicU64; KINDS] {
    #[cfg(test)]
    if let Some(redirected) = REDIRECT.with(Cell::get) {
        return redirected;
    }
    &WRITES
}

/// Adds one to a thread's count and, on every [`FLUSH_EVERY`]th, moves the whole count to `total`.
fn bump(count: &Cell<u32>, total: &AtomicU64) {
    let n = count.get() + 1;
    if n == FLUSH_EVERY {
        count.set(0);
        total.fetch_add(u64::from(n), Relaxed);
    } else {
        count.set(n);
    }
}

fn note(i: usize) {
    if LOCAL.try_with(|local| bump(&local.counts[i], &sink()[i])).is_err() {
        sink()[i].fetch_add(1, Relaxed);
    }
}

pub(crate) fn note_kind(kind: WriteKind) {
    note(kind as usize);
}

/// Adds this thread's uncounted writes to the totals; the frame line calls it for its own thread.
pub(crate) fn flush_thread_local() {
    let _ = LOCAL.try_with(|local| local.drain_into(sink()));
}

/// Reads and zeroes every counter of `totals`.
fn take(totals: &[AtomicU64; KINDS]) -> [u64; KINDS] {
    std::array::from_fn(|i| totals[i].swap(0, Relaxed))
}

/// The kinds of descriptor writes, per frame; `None` when nothing was written.
fn format_sources(counts: &[u64; KINDS], frames: f64) -> Option<String> {
    if frames <= 0.0 || counts.iter().all(|&c| c == 0) {
        return None;
    }
    let per_frame = |c: u64| c as f64 / frames;
    let kinds = [
        WriteKind::EventSrvImage,
        WriteKind::SrvImage,
        WriteKind::UavImage,
        WriteKind::SrvBuffer,
        WriteKind::UavBuffer,
        WriteKind::RawSrvBuffer,
        WriteKind::RawUavBuffer,
        WriteKind::Cbv,
        WriteKind::NullSrv,
        WriteKind::NullUav,
        WriteKind::NullSlot,
        WriteKind::Sampler,
    ]
    .map(|k| format!("{}={:.1}", k.name(), per_frame(counts[k as usize])))
    .join(" ");
    Some(format!("desc_writes: per frame {kinds}"))
}

/// For the frame line: the descriptor writes per frame by kind.
pub(crate) fn sources_line(frames: f64) {
    flush_thread_local();
    let counts = take(sink());
    if let Some(line) = format_sources(&counts, frames) {
        tracing::info!("{line}");
    }
}

#[cfg(test)]
pub(crate) use tests::capture_this_thread;

#[cfg(test)]
mod tests {
    use super::*;

    /// This thread's counts alone while it lives, so side-by-side tests never see each other's writes; its drop flushes into it and restores the sink before it.
    #[must_use]
    pub(crate) struct Captured {
        totals: &'static [AtomicU64; KINDS],
        prev: Option<&'static [AtomicU64; KINDS]>,
        _this_thread: std::marker::PhantomData<*const ()>,
    }

    impl Captured {
        pub(crate) fn kind(&self, kind: WriteKind) -> u64 {
            flush_thread_local();
            self.totals[kind as usize].load(Relaxed)
        }
    }

    impl Drop for Captured {
        fn drop(&mut self) {
            let _ = LOCAL.try_with(|local| local.drain_into(self.totals));
            REDIRECT.with(|r| r.set(self.prev));
        }
    }

    fn fresh_totals() -> &'static [AtomicU64; KINDS] {
        Box::leak(Box::new([const { AtomicU64::new(0) }; KINDS]))
    }

    pub(crate) fn capture_this_thread() -> Captured {
        flush_thread_local();
        let totals = fresh_totals();
        let prev = REDIRECT.with(|r| r.replace(Some(totals)));
        Captured { totals, prev, _this_thread: std::marker::PhantomData }
    }

    #[test]
    fn a_nested_capture_restores_the_outer_sink() {
        let outer = capture_this_thread();
        note_kind(WriteKind::Cbv);
        {
            let inner = capture_this_thread();
            assert_eq!(outer.totals[WriteKind::Cbv as usize].load(Relaxed), 1, "the outer's residue went to it first");
            note_kind(WriteKind::Cbv);
            note_kind(WriteKind::Cbv);
            assert_eq!(inner.totals[WriteKind::Cbv as usize].load(Relaxed), 0, "still on the thread");
            drop(inner);
        }
        assert_eq!(outer.totals[WriteKind::Cbv as usize].load(Relaxed), 1, "the inner's residue never reaches the outer");
        note_kind(WriteKind::Cbv);
        assert_eq!(outer.kind(WriteKind::Cbv), 2, "a write after the inner guard dropped reaches the outer");
    }

    #[test]
    fn a_dropped_capture_flushes_into_itself() {
        let outer = capture_this_thread();
        let inner = capture_this_thread();
        let totals = inner.totals;
        note_kind(WriteKind::Sampler);
        drop(inner);
        assert_eq!(totals[WriteKind::Sampler as usize].load(Relaxed), 1);
        assert_eq!(outer.kind(WriteKind::Sampler), 0);
    }

    #[test]
    fn thread_local_counts_flush_every_64() {
        let (count, total) = (Cell::new(0), AtomicU64::new(0));
        for _ in 0..63 {
            bump(&count, &total);
        }
        assert_eq!((count.get(), total.load(Relaxed)), (63, 0), "63 stay on the thread");
        bump(&count, &total);
        assert_eq!((count.get(), total.load(Relaxed)), (0, 64), "the 64th moves all 64");
        for _ in 0..66 {
            bump(&count, &total);
        }
        assert_eq!((count.get(), total.load(Relaxed)), (2, 128));
    }

    #[test]
    fn a_thread_flushes_its_residue_when_it_ends() {
        let totals = fresh_totals();
        std::thread::spawn(move || {
            REDIRECT.with(|r| r.set(Some(totals)));
            for _ in 0..10 {
                note_kind(WriteKind::UavImage);
            }
            assert_eq!(totals[WriteKind::UavImage as usize].load(Relaxed), 0, "10 are below the batch");
        })
        .join()
        .unwrap();
        assert_eq!(totals[WriteKind::UavImage as usize].load(Relaxed), 10);
        assert_eq!(totals.iter().map(|t| t.load(Relaxed)).sum::<u64>(), 10);
    }

    #[test]
    fn flush_thread_local_adds_this_threads_residue() {
        let seen = capture_this_thread();
        for _ in 0..70 {
            note_kind(WriteKind::Cbv);
        }
        assert_eq!(seen.totals[WriteKind::Cbv as usize].load(Relaxed), 64, "only the full batch so far");
        assert_eq!(seen.kind(WriteKind::Cbv), 70);
        flush_thread_local();
        assert_eq!(seen.kind(WriteKind::Cbv), 70, "nothing is counted twice");
    }

    #[test]
    fn sources_line_reads_and_resets_every_counter() {
        let totals = fresh_totals();
        for (i, total) in totals.iter().enumerate() {
            total.store(i as u64 + 1, Relaxed);
        }
        let counts = take(totals);
        assert_eq!(counts, std::array::from_fn(|i| i as u64 + 1), "every counter is read");
        assert!(totals.iter().all(|t| t.load(Relaxed) == 0), "and every counter is reset");

        let line = format_sources(&counts, 2.0).expect("writes were counted");
        assert_eq!(
            line,
            "desc_writes: per frame event_srv_image=0.5 \
             srv_image=1.0 uav_image=1.5 srv_buffer=2.0 uav_buffer=2.5 raw_srv_buffer=3.0 raw_uav_buffer=3.5 cbv=4.0 \
             null_srv=4.5 null_uav=5.0 null_slot=5.5 sampler=6.0"
        );
        assert_eq!(format_sources(&[0; KINDS], 2.0), None, "a quiet window logs nothing");
        assert_eq!(format_sources(&counts, 0.0), None);

        let seen = capture_this_thread();
        note_kind(WriteKind::Sampler);
        sources_line(1.0);
        assert!(seen.totals.iter().all(|t| t.load(Relaxed) == 0), "the line flushed this thread and reset all");
    }
}
