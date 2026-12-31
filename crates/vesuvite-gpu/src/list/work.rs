//! What a title list's recording owns, apart from the list the title holds: its host lists and draw state, shared with whoever runs the list's packets.
//!
//! Lock order: the recording ([`Work::lock`]), then the packets' stream. A thread holds one recording at a time; only a submission in place takes those of its lists together ([`borrow`]).

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError, Weak};
use std::time::{Duration, Instant};

use super::asof;
use super::count::{self, Tally};
use super::run::run;
use super::timeline::{self, Closed};
use super::waiting::{Job, PART, Waiting, calls};
use super::{List, Part, This, ValueWait, job, taking};
use crate::host::{HostList, RecordFault};
use crate::packets::kinds::{Epoch, Fixed, Phase};
use crate::packets::check::{self, Sheet};
use crate::packets::{Packets, Stream, Taken};

mod still;
pub(crate) use still::while_none_records;

#[cfg(test)]
#[path = "work_tests.rs"]
pub(super) mod tests;

/// The host side of one title list: what its methods record into. Its host list and state are thousands of bytes each and go from hand to hand at every submission, so they are held by pointer.
pub(crate) struct Recording {
    /// The host list the calls record into (decision 0007); none without a host GPU.
    pub(super) host: Option<Box<HostList>>,
    /// The draw state the title set.
    pub(super) state: Box<crate::draw::State>,
    /// The parts of the recording before `host`, in order, each closed: the list is cut at its waits for memory values ([`super::cut`]).
    pub(super) earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands at them before it runs `host`.
    pub(super) gate: Vec<ValueWait>,
    /// Whether what the first submission since the last reset took did work besides the title's pipeline syncs ([`HostList::untouched`]).
    pub(super) worked: bool,
    /// What the title said it records, as far as its packets have run ([`Phase`]).
    pub(super) phase: Option<&'static str>,
    /// The number the packet being run was recorded at ([`asof`]): the first packet of every recording gives it.
    pub(super) epoch: u64,
    pub(super) tally: Tally,
}

impl Recording {
    pub(super) fn new(host: Option<HostList>, state: crate::draw::State) -> Self {
        Self { host: host.map(Box::new), state: Box::new(state), earlier: Vec::new(), gate: Vec::new(), worked: false, phase: None, epoch: 0, tally: Tally::default() }
    }

    /// The host list the calls record into, if there is a host GPU.
    pub(super) fn host_list(&self) -> Option<&HostList> {
        self.host.as_deref()
    }

    /// The serial its host list is live under in `reclaim::HOST`; 0 if none is.
    fn live_serial(&self) -> u64 {
        self.host.as_deref().map_or(0, HostList::live_serial)
    }

    /// [`Self::host_list`] for a call about to record: live before the caller looks up what it names.
    pub(super) fn recording_list(&self) -> Option<&HostList> {
        let host = self.host.as_deref()?;
        let _ = host.recording();
        Some(host)
    }

    /// The host lists in the order they run: the earlier parts, then the current one.
    pub(super) fn hosts(&self) -> impl Iterator<Item = &HostList> {
        self.earlier.iter().map(|part| &*part.host).chain(self.host.as_deref())
    }

    /// Whether a wait for a memory value was recorded: then a submission gives the list to its queue part by part ([`super::detach_parts`]).
    pub(super) fn waits(&self) -> bool {
        !self.gate.is_empty() || self.earlier.iter().any(|part| !part.waits.is_empty())
    }
}

/// How far a recording is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Stage {
    /// The title may record more.
    Open,
    /// Closed; nobody has taken its packets.
    Closed,
    /// Closed; a thread runs its packets.
    Claimed,
    /// Closed, and everything it recorded is in its host lists.
    Done,
    /// A run of its packets broke off or never came ([`Work::failed`]): its host lists are poisoned, and nothing of it runs any more.
    Failed,
}

/// The number of the last recording begun by any list.
static RECORDINGS: AtomicU64 = AtomicU64::new(0);

/// How long [`Work::failed`] sleeps between two looks at a recording that another thread holds.
const LOOK_AGAIN: Duration = Duration::from_millis(1);

/// How many lists hold packets that have not run.
static HOLDING: AtomicUsize = AtomicUsize::new(0);

/// The number of the last recording that began: its first packet came, or its reset gave it a pipeline. Raised with [`UNDER_WAY`] locked.
static BEGUN: AtomicU64 = AtomicU64::new(0);

/// The numbers by [`BEGUN`] of the recordings that are not over: open, or closed with packets that have not run. Their state keeps pointers to the title's objects and follows them at a later draw.
static UNDER_WAY: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());

fn under_way() -> MutexGuard<'static, BTreeSet<u64>> {
    UNDER_WAY.lock().unwrap_or_else(|e| e.into_inner())
}

/// Every title list alive, by the number of its first recording.
static LISTS: Mutex<BTreeMap<u64, Weak<Work>>> = Mutex::new(BTreeMap::new());

fn lists() -> MutexGuard<'static, BTreeMap<u64, Weak<Work>>> {
    LISTS.lock().unwrap_or_else(|e| e.into_inner())
}

thread_local! {
    /// The list whose recording this thread holds.
    static HELD: Cell<*const Work> = const { Cell::new(std::ptr::null()) };
}

/// A title list's recording and how far it is, for every thread that may run or wait for it.
pub(crate) struct Work {
    /// Its key in [`LISTS`].
    id: u64,
    stage: AtomicU8,
    /// The recording's number: new at creation and at each reset.
    serial: AtomicU64,
    /// The recording's serial in `reclaim::HOST`, for the title's calls, which do not lock the recording.
    live: AtomicU64,
    stream: Mutex<Waiting>,
    /// Packets were appended that have not run: they are in `stream`, or a thread runs them. Changed only with `stream` locked.
    holds: AtomicBool,
    /// The calls appended, and those of them whose packets have run or were dropped, of all its recordings. Changed only with `stream` locked.
    appended: AtomicU64,
    ran: AtomicU64,
    /// The recording's entry in [`UNDER_WAY`]; 0 if it is over or has not begun.
    begun: AtomicU64,
    rec: Mutex<Recording>,
    /// The threads that wait for `rec` or have it, without a job's.
    wanted: AtomicUsize,
    pub(super) closed_at: Closed,
    /// What its calls found, for the check of late packets.
    pub(super) sheet: Option<Arc<Sheet>>,
}

impl Work {
    /// An open recording, in [`LISTS`] as long as it lives.
    pub(super) fn new(rec: Recording) -> Arc<Self> {
        let id = RECORDINGS.fetch_add(1, Ordering::Relaxed) + 1;
        let begins = rec.state.current_pipeline() != 0;
        let work = Arc::new(Self {
            id,
            stage: AtomicU8::new(Stage::Open as u8),
            serial: AtomicU64::new(id),
            live: AtomicU64::new(rec.live_serial()),
            stream: Mutex::default(),
            holds: AtomicBool::new(false),
            appended: AtomicU64::new(0),
            ran: AtomicU64::new(0),
            begun: AtomicU64::new(0),
            rec: Mutex::new(rec),
            wanted: AtomicUsize::new(0),
            closed_at: Closed::default(),
            sheet: Sheet::of(id),
        });
        lists().insert(id, Arc::downgrade(&work));
        if begins {
            work.begins();
        }
        work
    }

    /// The recording has something of the title's from now on.
    #[inline]
    fn begins(&self) {
        if self.begun.load(Ordering::Relaxed) == 0 {
            let mut under_way = under_way();
            let number = BEGUN.fetch_add(1, Ordering::SeqCst) + 1;
            self.begun.store(number, Ordering::SeqCst);
            under_way.insert(number);
        }
    }

    /// No packet of the recording follows a pointer any more.
    fn over(&self) {
        let number = self.begun.swap(0, Ordering::SeqCst);
        if number != 0 {
            under_way().remove(&number);
        }
    }

    pub(crate) fn stage(&self) -> Stage {
        match self.stage.load(Ordering::Acquire) {
            0 => Stage::Open,
            1 => Stage::Closed,
            2 => Stage::Claimed,
            3 => Stage::Done,
            _ => Stage::Failed,
        }
    }

    fn set_stage(&self, stage: Stage) {
        self.stage.store(stage as u8, Ordering::Release);
        self.is_over_at(stage);
    }

    fn step(&self, from: Stage, to: Stage) -> bool {
        let stepped = self.stage.compare_exchange(from as u8, to as u8, Ordering::AcqRel, Ordering::Acquire).is_ok();
        if stepped {
            self.is_over_at(to);
        }
        stepped
    }

    fn is_over_at(&self, stage: Stage) {
        if matches!(stage, Stage::Done | Stage::Failed) {
            self.over();
        }
    }

    pub(crate) fn serial(&self) -> u64 {
        self.serial.load(Ordering::Acquire)
    }

    /// Whether packets of it have not run.
    pub(crate) fn holds(&self) -> bool {
        self.holds.load(Ordering::SeqCst)
    }

    fn stream(&self) -> MutexGuard<'_, Waiting> {
        self.stream.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Appends what `write` puts into the stream, one packet of a call of the title's, behind the name of what the thread records and the number of the last change ([`asof`]) if those are others than before. Whether a worker is to go after the title now ([`job::follow`]).
    #[inline]
    pub(super) fn append(&self, write: impl FnOnce(&mut Stream)) -> bool {
        let phase = crate::cardzones::title_phase();
        let mut waiting = self.stream();
        let waiting = &mut *waiting;
        self.begins();
        if !waiting.named {
            waiting.named = true;
            // In the title's call: by the time the packets run it may render the next frame.
            crate::areas::list_names(self.live.load(Ordering::Acquire));
        }
        if waiting.phase.map(str::as_ptr) != phase.map(str::as_ptr) {
            waiting.phase = phase;
            waiting.stream.push(Phase { name: phase });
        }
        let number = asof::number();
        if waiting.epoch != Some(number) {
            waiting.epoch = Some(number);
            waiting.stream.push(Epoch { number });
        }
        write(&mut waiting.stream);
        self.appended.store(self.appended.load(Ordering::Relaxed) + 1, Ordering::Release);
        self.set_holds(true);
        waiting.appended(|| self.wanted.load(Ordering::SeqCst) > 0)
    }

    /// What waits, for the thread that holds the recording and has run all it took before. None once nothing waits, which ends the turn of a job (`on_worker`) of an open list; and none for a thread that has run `enough`.
    fn take(&self, on_worker: bool, enough: bool) -> Option<Taken> {
        let mut waiting = self.stream();
        self.ran.store(waiting.taken, Ordering::SeqCst);
        if waiting.stream.is_empty() {
            self.set_holds(false);
            if self.stage() == Stage::Open {
                if on_worker {
                    waiting.job = Job::None;
                }
            } else {
                self.step(Stage::Closed, Stage::Claimed);
                self.step(Stage::Claimed, Stage::Done);
            }
            return None;
        }
        if enough {
            return None;
        }
        count::taken(waiting.stream.words() - std::mem::take(&mut waiting.again));
        waiting.fresh = 0;
        waiting.taken = self.appended.load(Ordering::Relaxed);
        Some(waiting.stream.take())
    }

    /// Ends the turn of a job on open recording `serial`: `left`, what it has not run, waits again, for the next job, the title's own calls or the Close. An error if the list is open no more: its Close counted on this job for the rest.
    ///
    /// What waits counts for the next job, which an append hands over once no thread wants or has the recording. So jobs do not chase each other: one ends early only for a thread that asked after its hand-over, and none follows it before that thread is through, which makes at most one more job for each call that asks.
    fn let_go(&self, serial: u64, left: Taken) -> Result<(), Taken> {
        let back = calls(&left);
        let mut waiting = self.stream();
        if self.serial() != serial {
            return Ok(());
        }
        if self.stage() != Stage::Open {
            return Err(left);
        }
        if !left.is_empty() {
            waiting.taken = self.ran.load(Ordering::Relaxed);
            waiting.again += left.words();
            waiting.stream.put_back(left);
        }
        (waiting.fresh, waiting.job) = (waiting.fresh + back, Job::None);
        Ok(())
    }

    /// No worker takes a job of this recording.
    pub(super) fn unfollowed(&self) {
        self.stream().job = Job::Refused;
    }

    /// Drops the packets that nobody took, or that a run left. From now on `job` is about.
    fn forget(&self, job: Job) {
        let mut waiting = self.stream();
        let appended = self.appended.load(Ordering::Relaxed);
        let gone = std::mem::replace(&mut *waiting, Waiting { job, taken: appended, ..Waiting::default() });
        self.ran.store(appended, Ordering::SeqCst);
        if let Some(sheet) = &self.sheet {
            sheet.clear();
        }
        self.set_holds(false);
        drop(waiting);
        drop(gone);
    }

    /// With `stream` locked.
    fn set_holds(&self, now: bool) {
        if self.holds.load(Ordering::Relaxed) == now {
            return;
        }
        self.holds.store(now, Ordering::SeqCst);
        if now {
            HOLDING.fetch_add(1, Ordering::SeqCst);
        } else {
            // What came after the end of a closed recording has run too.
            self.is_over_at(self.stage());
            HOLDING.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// The recording, for this thread alone; it waits for a thread that runs the packets, and ends the process where it would wait for itself.
    pub(super) fn lock(&self) -> Locked<'_> {
        if !HELD.get().is_null() {
            stop("a recording was asked for by a thread that holds one");
        }
        let (rec, asking) = self.enter();
        self.held(rec, Some(asking))
    }

    /// `rec`, waited for where a thread has it; a job that runs the packets of an open list sees that and lets go. The recording goes free before the asking ends.
    fn enter(&self) -> (MutexGuard<'_, Recording>, Asking<'_>) {
        self.wanted.fetch_add(1, Ordering::SeqCst);
        let asking = Asking(&self.wanted);
        (self.rec.lock().unwrap_or_else(|e| e.into_inner()), asking)
    }

    /// The recording for a job of `serial`; none where the list is open and another thread has the recording or waits for it: that one runs what the title needs now.
    fn lock_for_job(&self, serial: u64) -> Option<Locked<'_>> {
        if self.wanted.load(Ordering::SeqCst) == 0
            && let Some(rec) = self.free()
        {
            return Some(self.held(rec, None));
        }
        self.let_go(serial, Taken::default()).is_err().then(|| self.lock())
    }

    fn held<'a>(&'a self, rec: MutexGuard<'a, Recording>, asking: Option<Asking<'a>>) -> Locked<'a> {
        HELD.set(self);
        Locked { rec, _asking: asking }
    }

    /// The recording if no thread holds it.
    fn free(&self) -> Option<MutexGuard<'_, Recording>> {
        match self.rec.try_lock() {
            Ok(rec) => Some(rec),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// The title closed the list. Whether packets wait and no job is about that will run them: then the caller hands one over.
    pub(super) fn closed(&self) -> bool {
        self.closed_at.now();
        let mut waiting = self.stream();
        let holds = self.holds();
        self.step(Stage::Open, if holds { Stage::Closed } else { Stage::Done });
        std::mem::replace(&mut waiting.job, Job::About) != Job::About && holds
    }

    /// The recording was opened anew on `rec`'s host list, which is live.
    pub(super) fn opened(&self, rec: &Recording) {
        self.live.store(rec.live_serial(), Ordering::Release);
        // One given at the reset is set with no packet.
        if rec.state.current_pipeline() != 0 {
            self.begins();
        }
    }

    /// The recording for the title's reset: open, with a number of its own, and without the packets that nobody ran.
    pub(super) fn restart(&self) -> Locked<'_> {
        let rec = self.lock();
        self.forget(Job::None);
        self.over();
        self.closed_at.reset();
        self.serial.store(RECORDINGS.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Release);
        self.set_stage(Stage::Open);
        rec
    }

    /// The title let go of the list: what it recorded goes now, on this thread, even if another still holds the `Work`.
    pub(super) fn abandon(&self) {
        let gone = {
            let mut rec = self.lock();
            self.forget(Job::Refused);
            self.set_stage(Stage::Done);
            let rec = &mut *rec;
            (rec.host.take(), std::mem::take(&mut rec.state), std::mem::take(&mut rec.earlier), std::mem::take(&mut rec.gate))
        };
        drop(gone);
    }

    /// Runs with `run` what waits, or waits for the thread that does; whether this thread ran any. Of a closed list all there is; of an open one only what waits when this thread gets the recording, whatever its title appends meanwhile, but a job (`on_worker`) goes after the title to where it is, and lets go as soon as another thread wants the recording. Only for recording `serial`: a list reset before its turn came has nothing of it left, and whoever runs its next recording is not waited for. Should `run` panic, the recording has failed before any other thread gets at it.
    fn settle_with(&self, serial: u64, on_worker: bool, mut run: impl FnMut(&mut Recording, Packets<'_>)) -> bool {
        // A job of an open list with nothing to run still has to say that it ends.
        let idle = if on_worker { matches!(self.stage(), Stage::Done) } else { !matches!(self.stage(), Stage::Closed | Stage::Claimed) };
        if self.serial() != serial || idle && !self.holds() {
            return false;
        }
        let Some(rec) = (if on_worker { self.lock_for_job(serial) } else { Some(self.lock()) }) else { return false };
        let mut running = Running { work: self, rec, runs: false };
        if self.serial() != serial {
            return false;
        }
        if self.stage() == Stage::Failed {
            self.forget(Job::Refused);
            return false;
        }
        // The Close of a list open now hands the rest to a job or runs it itself.
        let once = !on_worker && self.stage() == Stage::Open;
        let mut ran = false;
        while let Some(mut taken) = self.take(on_worker, once && ran) {
            while !taken.is_empty() {
                let mut most = usize::MAX;
                if on_worker && self.stage() == Stage::Open {
                    most = PART;
                    if self.wanted.load(Ordering::SeqCst) > 0 {
                        match self.let_go(serial, taken) {
                            Ok(()) => {
                                timeline::let_go();
                                return ran;
                            }
                            Err(left) => taken = left,
                        }
                    }
                }
                self.step(Stage::Closed, Stage::Claimed);
                running.runs = true;
                run(&mut running.rec, taken.part(most));
                running.runs = false;
                ran = true;
                if most == usize::MAX {
                    break;
                }
            }
        }
        ran
    }

    /// Gives recording `serial` up, whose packets a thread left half run or that no thread will run: its submission is refused, and nobody runs the rest. Nothing if it is all run, or the list was reset, or is open: its Close has the rest run. A thread that holds the recording is waited for until `until`; then it is left to its submission, which runs what waits.
    pub(crate) fn failed(&self, serial: u64, why: &str, until: Instant) {
        {
            let mut waiting = self.stream();
            if self.serial() == serial && self.stage() == Stage::Open {
                waiting.job = Job::Refused;
                return;
            }
        }
        if !HELD.get().is_null() {
            tracing::error!(why, list = self.id, recording = serial, "command lists: a recording that nobody ran is left to its submission; this thread holds another");
            return;
        }
        let mut rec = loop {
            if self.serial() != serial {
                return;
            }
            if let Some(rec) = self.free() {
                break self.held(rec, None);
            }
            if Instant::now() >= until {
                tracing::error!(why, list = self.id, recording = serial, "command lists: a recording that nobody ran is left to its submission; another thread held it for too long");
                return;
            }
            std::thread::sleep(LOOK_AGAIN);
        };
        if self.serial() == serial && (self.stage() != Stage::Done || self.holds()) {
            self.give_up(&mut rec, why);
        }
    }

    /// Recording `serial` for a log line, with how far it has run; it waits for nobody.
    pub(super) fn named(&self, serial: u64) -> String {
        let id = self.id;
        let Some(rec) = self.free() else { return format!("list {id}, recording {serial}, held by another thread") };
        if self.serial() != serial {
            return format!("list {id}, recording {serial}, reset since");
        }
        let (packets, last) = rec.tally.reached();
        format!("list {id}, recording {serial}, {packets} packets begun, the last {last:?}")
    }

    fn give_up(&self, rec: &mut Recording, why: &str) {
        if self.stage() != Stage::Failed {
            for host in rec.hosts() {
                host.fail(RecordFault::PacketsLost);
            }
            self.set_stage(Stage::Failed);
            count::failed();
            let (packets, last) = rec.tally.reached();
            tracing::error!(why, list = self.id, recording = self.serial(), packets, ?last, "command lists: a recording is given up; its submission is refused");
        }
        self.forget(Job::Refused);
    }
}

/// A recording whose packets this thread runs.
struct Running<'a> {
    work: &'a Work,
    rec: Locked<'a>,
    /// Packets are out of the stream and have not all run.
    runs: bool,
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        if self.runs {
            self.work.give_up(&mut self.rec, "a packet's run panicked");
        }
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        lists().remove(&self.id);
        self.over();
    }
}

/// A thread, not a job's, that waits for a recording or has it ([`Work::enter`]).
struct Asking<'a>(&'a AtomicUsize);

impl Drop for Asking<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A recording held by this thread.
pub(super) struct Locked<'a> {
    rec: MutexGuard<'a, Recording>,
    // Behind `rec`, which goes first.
    _asking: Option<Asking<'a>>,
}

impl std::ops::Deref for Locked<'_> {
    type Target = Recording;
    fn deref(&self) -> &Recording {
        &self.rec
    }
}

impl std::ops::DerefMut for Locked<'_> {
    fn deref_mut(&mut self) -> &mut Recording {
        &mut self.rec
    }
}

impl Drop for Locked<'_> {
    fn drop(&mut self) {
        HELD.set(std::ptr::null());
    }
}

/// A fault of ours that would hang the title or lose its work: said, then the process ends.
fn stop(why: &str) -> ! {
    tracing::error!(why, "stopping: a fault of ours in the command lists");
    eprintln!("vesuvite: command lists: {why}; stopping");
    #[cfg(target_os = "linux")]
    vesuvite_win32_linux::end_process_and_park(vesuvite_win32_linux::ProcessEnd {
        code: 1,
        reason: "a fault in the command lists",
        suspend_title: false,
        detach_images: false,
    });
    #[cfg(not(target_os = "linux"))]
    std::process::abort()
}

/// One of our lists, by the title's pointer to it.
pub(super) fn list_of<'a>(this: This) -> Option<&'a List> {
    // SAFETY: the title passes one of our lists, or null, and holds a reference to it for the call; its fields change only through locks and atomics.
    unsafe { this.cast::<List>().as_ref() }
}

/// The recording of the title's list `this`; none for a null list.
pub(super) fn locked<'a>(this: This) -> Option<Locked<'a>> {
    Some(list_of(this)?.work.lock())
}

/// Appends what `write` puts into the stream of the title's list `this`.
#[inline]
pub(super) fn append(this: This, write: impl FnOnce(&mut Stream)) {
    if let Some(list) = list_of(this)
        && list.work.append(write)
    {
        job::follow(&list.work);
    }
}

/// The sheet of the title's list `this` and its recording's number; none where late packets are not checked, or for a list not ours.
pub(crate) fn sheet_of(this: This) -> Option<(Arc<Sheet>, u64)> {
    let work = &list_of(this).filter(|_| super::is_ours(this))?.work;
    Some((work.sheet.clone()?, work.serial()))
}

/// A number that parts the packets appended before now, all of which their lists hold, from those after ([`asof::number`]). Only for the check of late packets, with no recording and no lock of ours held.
pub(crate) fn numbered_apart() -> u64 {
    let number = asof::apart();
    let alive: Vec<Arc<Work>> = lists().values().filter_map(Weak::upgrade).collect();
    // One that is being appended took the number before.
    alive.iter().for_each(|work| drop(work.stream()));
    number
}

/// `note` with the sheet of the title's list `this`, ahead of the packet it is for; only where late packets are checked.
#[inline]
pub(super) fn checked(this: This, note: impl FnOnce(&Sheet)) {
    if check::on()
        && let Some(sheet) = list_of(this).and_then(|list| list.work.sheet.as_deref())
    {
        note(sheet);
    }
}

/// The serial the title's list `this` is live under in `reclaim::HOST`: from its making and each reset on, in all its parts. 0 if it holds nothing back.
pub(super) fn live_of(this: This) -> u64 {
    list_of(this).map_or(0, |list| list.work.live.load(Ordering::Acquire))
}

/// [`append`] of a packet with a fixed payload.
#[inline]
pub(super) fn push<T: Fixed>(this: This, packet: T) {
    append(this, |stream| stream.push(packet));
}

/// [`settle_as`] for a call of the title's.
#[cfg(test)]
pub(super) fn settle_work(work: &Work, serial: u64, run: impl FnMut(&mut Recording, Packets<'_>)) -> bool {
    settle_as(work, serial, false, run)
}

/// [`Work::settle_with`]; a list whose recording this thread holds has nothing before the caller left to run.
pub(super) fn settle_as(work: &Work, serial: u64, on_worker: bool, run: impl FnMut(&mut Recording, Packets<'_>)) -> bool {
    let held = HELD.get();
    if std::ptr::eq(held, work) {
        return false;
    }
    if !held.is_null() {
        stop("a thread that runs one list's packets asked for another list's");
    }
    work.settle_with(serial, on_worker, run)
}

/// Everything recorded so far into the title's list `this` is in its host lists on return, for `cause`: run here, or waited for where another thread runs it.
pub(crate) fn settle_for(this: This, cause: Cause) {
    if let Some(list) = list_of(this) {
        settle_counted(&list.work, list.work.serial(), cause);
    }
}

/// [`settle_as`] of what the title recorded; whether this thread ran any.
pub(super) fn settle_counted(work: &Work, serial: u64, cause: Cause) -> bool {
    let ran = settle_as(work, serial, cause == Cause::Worker, |rec, packets| {
        let _checked = work.sheet.as_ref().map(|sheet| check::running(sheet, serial, matches!(cause, Cause::Submission | Cause::Worker)));
        run(rec, packets, cause);
        if let Some(run) = rec.tally.last_run() {
            work.closed_at.ran(run);
        }
    });
    if ran {
        count::ran_for(cause);
    }
    ran
}

/// Why packets run: the list's own Close or submission, its turn as a job of the workers, a call that needs the recording at once, or a change that all lists must be ahead of ([`settle_all`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cause {
    Close,
    Worker,
    Submission,
    Upscaler,
    Rays,
    Target,
    Object,
    ReadBack,
}

impl Cause {
    pub(crate) const ALL: [Self; 8] = [Self::Close, Self::Worker, Self::Submission, Self::Upscaler, Self::Rays, Self::Target, Self::Object, Self::ReadBack];
    pub(crate) const COUNT: usize = Self::ALL.len();

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Close => "close",
            Self::Worker => "worker",
            Self::Submission => "submission",
            Self::Upscaler => "upscaler",
            Self::Rays => "rays",
            Self::Target => "target",
            Self::Object => "object",
            Self::ReadBack => "read_back",
        }
    }
}

/// The [`settle_all`] calls of one cause.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Settled {
    pub(crate) calls: u64,
    /// Of `calls`, those that found lists with waiting packets.
    pub(crate) found: u64,
    /// The time `found` took the title's threads.
    pub(crate) ns: u64,
    pub(crate) longest_ns: u64,
}

/// [`Settled`] by [`Cause`], its fields in order.
static SETTLED: [[AtomicU64; 4]; Cause::COUNT] = [const { [const { AtomicU64::new(0) }; 4] }; Cause::COUNT];

/// The [`settle_all`] calls since the last call, by [`Cause`].
pub(crate) fn take_settled() -> [Settled; Cause::COUNT] {
    SETTLED.each_ref().map(|counts| {
        let [calls, found, ns, longest_ns] = counts.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
        Settled { calls, found, ns, longest_ns }
    })
}

/// Whether a list holds packets, without a look at any.
#[inline]
pub(crate) fn any_waiting() -> bool {
    HOLDING.load(Ordering::SeqCst) != 0
}

/// A moment for [`over_since`].
pub(super) fn now() -> u64 {
    BEGUN.load(Ordering::SeqCst)
}

/// Whether every recording that had begun at `moment` is over: closed with all its packets run, reset, given up or released. Not only the packets of then: an open one uses what they set again at its next draw. Once true it stays so. No list is looked at.
pub(super) fn over_since(moment: u64) -> bool {
    under_way().first().is_none_or(|&oldest| oldest > moment)
}

/// How many recordings are not over, and how many of them had begun at `moment`.
pub(super) fn under_way_at(moment: u64) -> [usize; 2] {
    let under_way = under_way();
    [under_way.len(), under_way.range(..=moment).count()]
}

/// The title's `object` ends though recordings that had begun at `moment` are open, with their packets of then run: what they set of it counts as not set. How many had it set. The caller holds no recording and no lock.
pub(super) fn let_go_of(object: usize, moment: u64) -> usize {
    let alive: Vec<Arc<Work>> = lists().values().filter_map(Weak::upgrade).collect();
    let begun = alive.iter().filter(|work| (1..=moment).contains(&work.begun.load(Ordering::SeqCst)));
    begun.filter(|work| work.lock().state.let_go_of(object)).count()
}

/// The list whose recording this thread holds, the recording, and its serial in `reclaim::HOST`; none for a thread that holds none.
pub(crate) fn run_here() -> Option<(u64, u64, u64)> {
    // SAFETY: a recording is held through a borrow of its `Work`, by this thread.
    let work = unsafe { HELD.get().as_ref() }?;
    Some((work.id, work.serial(), work.live.load(Ordering::Acquire)))
}

/// The number by [`now`] of the recording this thread holds, once it has begun.
pub(crate) fn begun_here() -> Option<u64> {
    // SAFETY: a recording is held through a borrow of its `Work`, by this thread.
    let work = unsafe { HELD.get().as_ref() }?;
    Some(work.begun.load(Ordering::SeqCst)).filter(|&number| number != 0)
}

/// Whether this thread holds a recording, as one that runs packets does.
pub(super) fn holds_recording() -> bool {
    !HELD.get().is_null()
}

/// A recording that holds packets, and the calls its list had appended when it was looked at.
struct Holding {
    serial: u64,
    appended: u64,
    work: Arc<Work>,
}

/// The lists that hold packets now, oldest recording first.
fn holding() -> Vec<Holding> {
    if !any_waiting() {
        return Vec::new();
    }
    let alive: Vec<Arc<Work>> = lists().values().filter_map(Weak::upgrade).collect();
    // Counted before the look: calls appended after it are not meant.
    let counted = alive.into_iter().map(|work| Holding { serial: work.serial(), appended: work.appended.load(Ordering::SeqCst), work });
    let mut holding: Vec<_> = counted.filter(|list| list.work.holds()).collect();
    holding.sort_by_key(|list| list.serial);
    holding
}

/// [`settle_for`] of every list that holds packets: only from the title's own calls, with no lock of ours and no recording held.
pub(crate) fn settle_all(cause: Cause) {
    settle_each(cause, |work, serial| {
        settle_counted(work, serial, cause);
    });
}

fn settle_each(cause: Cause, mut settle: impl FnMut(&Work, u64)) {
    if !HELD.get().is_null() {
        stop("a thread that runs one list's packets asked for all lists'");
    }
    let [calls, found, ns, longest_ns] = &SETTLED[cause as usize];
    calls.fetch_add(1, Ordering::Relaxed);
    let holding = holding();
    if holding.is_empty() {
        return;
    }
    let started = Instant::now();
    for list in holding {
        settle(&list.work, list.serial);
    }
    let took = started.elapsed().as_nanos() as u64;
    found.fetch_add(1, Ordering::Relaxed);
    ns.fetch_add(took, Ordering::Relaxed);
    longest_ns.fetch_max(took, Ordering::Relaxed);
}

/// A recording that held packets when asked, and the calls its list had appended by then.
struct PendingList {
    serial: u64,
    appended: u64,
    work: Weak<Work>,
}

impl PendingList {
    fn done(&self) -> bool {
        self.work.upgrade().is_none_or(|work| work.serial() != self.serial || work.ran.load(Ordering::SeqCst) >= self.appended || !work.holds())
    }
}

/// Recordings that held packets when asked ([`pending`]).
pub(crate) struct PendingLists(Vec<PendingList>);

impl PendingLists {
    /// The recordings' numbers, oldest first.
    pub(crate) fn serials(&self) -> impl Iterator<Item = u64> {
        self.0.iter().map(|list| list.serial)
    }

    #[cfg(test)]
    pub(super) fn only(mut self, serial: u64) -> Self {
        self.0.retain(|list| list.serial == serial);
        self
    }

    /// Whether the packets that each held then have run or were dropped, whatever came after them; once true it stays so.
    pub(crate) fn done(&self) -> bool {
        self.0.iter().all(PendingList::done)
    }
}

/// The recordings that hold packets now, or none.
pub(crate) fn pending() -> Option<PendingLists> {
    let holding = holding();
    let list = |list: &Holding| PendingList { serial: list.serial, appended: list.appended, work: Arc::downgrade(&list.work) };
    (!holding.is_empty()).then(|| PendingLists(holding.iter().map(list).collect()))
}

/// The recordings of the lists a submission runs in place, held until it has.
pub(crate) struct Borrowed<'a> {
    recs: Vec<(*const Work, MutexGuard<'a, Recording>, Asking<'a>)>,
    /// Each naming of a list, as its place in `recs`.
    named: Vec<usize>,
}

/// The recordings of `lists` for a submission that runs them in place, marked as [`super::detach`] marks what it takes; a list named twice is held once.
pub(crate) fn borrow<'a>(lists: &[This]) -> Borrowed<'a> {
    if !HELD.get().is_null() {
        stop("lists were submitted by a thread that holds a recording");
    }
    let named: Vec<&List> = lists.iter().filter_map(|&this| list_of(this)).collect();
    // In one order for every thread.
    let mut works: Vec<&Arc<Work>> = named.iter().map(|list| &list.work).collect();
    works.sort_by_key(|work| work.id);
    works.dedup_by_key(|work| work.id);
    let recs: Vec<_> = works
        .into_iter()
        .map(|work| {
            let (rec, asking) = work.enter();
            (Arc::as_ptr(work), rec, asking)
        })
        .collect();
    HELD.set(recs.first().map_or(std::ptr::null(), |(work, ..)| *work));
    let mut borrowed = Borrowed { recs, named: Vec::with_capacity(named.len()) };
    for list in named {
        let Some(at) = borrowed.recs.iter().position(|(work, ..)| *work == Arc::as_ptr(&list.work)) else { continue };
        borrowed.named.push(at);
        let Recording { host, earlier, worked, .. } = &mut *borrowed.recs[at].1;
        if let Some(first) = earlier.first().map(|part| &*part.host).or(host.as_deref()) {
            taking(list, worked, first);
        }
    }
    borrowed
}

impl Borrowed<'_> {
    /// The host lists in the order they run, those of a list named twice at both places.
    pub(crate) fn hosts(&self) -> Vec<&HostList> {
        self.named.iter().flat_map(|&at| self.recs[at].1.hosts()).collect()
    }

    /// The submission has run: each list gives its descriptor tables' slots back ([`crate::draw::State::tables_done`]). A list cut at waits keeps them: its state goes with its last part.
    pub(crate) fn tables_done(mut self) {
        for (_, rec, _) in &mut self.recs {
            if !rec.waits() {
                rec.state.tables_done();
            }
        }
    }
}

impl Drop for Borrowed<'_> {
    fn drop(&mut self) {
        HELD.set(std::ptr::null());
    }
}
