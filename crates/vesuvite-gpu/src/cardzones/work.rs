//! Splits a list's stretches by what is recorded, and names them.
//!
//! The backend tells [`OnList`] of each command right ahead of recording it (`vesuvite_gpu_abi::CardWorkWatch`), behind the barriers it had deferred until then, so the stamp that opens a barrier's stretch stands ahead of the real barrier command and the one that closes it behind it.

use super::*;
use vesuvite_gpu_abi::{CardWork, QueryPoolHandle, WorkImage};
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
use vesuvite_perf_format::card_rows as rows;

/// A stretch from its timestamp to the next one.
pub(super) struct Mark {
    pub(super) scope: Option<&'static str>,
    /// The stretch's name; with `work`, the shader it follows (empty before the first).
    pub(super) name: Cow<'static, str>,
    pub(super) work: Option<CardWork>,
    /// A shader's stretch with no barrier since the shader before it.
    pub(super) overlapped: bool,
}

impl Mark {
    pub(super) fn named(scope: Option<&'static str>, name: Cow<'static, str>) -> Self {
        Self { scope, name, work: None, overlapped: false }
    }

    pub(super) fn label(&self) -> Cow<'_, str> {
        self.work.map_or(Cow::Borrowed(self.name.as_ref()), |work| Cow::Owned(self.work_label(work)))
    }

    pub(super) fn into_label(&self) -> Cow<'static, str> {
        self.work.map_or_else(|| self.name.clone(), |work| Cow::Owned(self.work_label(work)))
    }

    fn work_label(&self, work: CardWork) -> String {
        let mut label = work_name(work);
        if !self.name.is_empty() {
            label.push_str(rows::AFTER);
            label.push_str(&self.name);
        }
        label
    }
}

/// `work` without the shader it follows. A buffer copy's size is the power of two it fits in, to keep the names few.
pub(crate) fn work_name(work: CardWork) -> String {
    let of = |prefix: &str, what: &str, i: WorkImage| format!("{prefix}{what} {}x{} {}", i.width, i.height, i.format);
    match work {
        CardWork::Draw => "draws".to_owned(),
        CardWork::Dispatch => "dispatches".to_owned(),
        CardWork::Barrier(b) => {
            let mut name = match (b.layouts, b.image) {
                (0, _) => format!("{}{}", rows::BARRIER, rows::MEMORY),
                (_, None) => format!("{}{}", rows::BARRIER, rows::LAYOUT),
                (_, Some(i)) => of(rows::BARRIER, rows::LAYOUT, i),
            };
            if b.layouts > 1 {
                name.push_str(" and more");
            }
            if b.all_commands {
                name.push_str(rows::ALL_COMMANDS);
            }
            name
        }
        CardWork::ClearColor(i) => of(rows::CLEAR, "colour", i),
        CardWork::ClearDepth(i) => of(rows::CLEAR, "depth", i),
        CardWork::CopyBuffer { bytes } => format!("{}buffer up to {}", rows::COPY, size_name(bytes)),
        CardWork::CopyImage(i) => of(rows::COPY, "image", i),
        CardWork::BufferToImage(i) => of(rows::COPY, "buffer to image", i),
        CardWork::ImageToBuffer(i) => of(rows::COPY, "image to buffer", i),
        CardWork::Resolve(i) => of(rows::COPY, "resolve", i),
        CardWork::AccelBuild { top_level: true } => format!("{}top-level build", rows::ACCEL),
        CardWork::AccelBuild { top_level: false } => format!("{}bottom-level build", rows::ACCEL),
        CardWork::AccelCopy => format!("{}copy", rows::ACCEL),
        CardWork::AccelQuery => format!("{}size query", rows::ACCEL),
        CardWork::QueryResolve => format!("{}resolve", rows::QUERY),
        CardWork::Layer(name) => format!("{}{name}", rows::LAYER),
    }
}

fn size_name(bytes: u64) -> String {
    match bytes.checked_next_power_of_two().unwrap_or(1 << 63) {
        b if b < 1 << 10 => format!("{b} bytes"),
        b if b < 1 << 20 => format!("{} KiB", b >> 10),
        b => format!("{} MiB", b >> 20),
    }
}

struct Program {
    key: u64,
    scope: Option<&'static str>,
    name: Cow<'static, str>,
}

/// What a watched list has bound and what ran on it.
#[derive(Default)]
pub(super) struct Programs {
    /// The list, for what is said of its timestamps.
    list: u64,
    /// What the draws and dispatches from here on are: the bound pipeline, or the layer's section they stand in.
    bound: Option<Program>,
    /// The last shader or section that ran; empty before the first.
    ran: Cow<'static, str>,
    /// A barrier was recorded since `ran`.
    fenced: bool,
}

/// A barrier always opens a stretch of its own: the count of its rows is the count of barrier commands. Even, as no other key is.
const BARRIER_KEY: u64 = 2;
const LIST_FULL_KEY: u64 = 4;

/// Attaches `list`'s zones to the backend before they have a mark; the first is the first command's.
#[cold]
pub(super) fn watch(list: &HostList) {
    let Some(backend) = crate::backend::backend() else {
        return;
    };
    watch_with(list, |cmd, zones| backend.cmd_watch_work(cmd, zones));
}

pub(super) fn watch_with(list: &HostList, attach: impl FnOnce(vesuvite_gpu_abi::CmdListHandle, Arc<dyn vesuvite_gpu_abi::CardWorkWatch>) -> bool) {
    let zones: &Arc<OnList> = &list.zones;
    let cmd = list.unnamed();
    if !attach(cmd, Arc::clone(zones) as Arc<dyn vesuvite_gpu_abi::CardWorkWatch>) {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| tracing::warn!("card time zones: a list's work is not reported; its shader rows also hold its barriers, clears and copies"));
        return;
    }
    zones.watched_as(cmd.raw());
}

impl OnList {
    pub(super) fn watched(&self) -> bool {
        self.watched.load(Ordering::Relaxed)
    }

    fn programs(&self) -> std::sync::MutexGuard<'_, Programs> {
        self.programs.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The backend tells of the work of `list` from here on.
    pub(super) fn watched_as(&self, list: u64) {
        *self.programs() = Programs { list, ..Programs::default() };
        self.key.store(0, Ordering::Relaxed);
        self.watched.store(true, Ordering::Relaxed);
    }

    pub(super) fn unwatch(&self) {
        if self.watched() && self.watched.swap(false, Ordering::Relaxed) {
            *self.programs() = Programs::default();
        }
    }

    /// The pipeline or section of the commands from here on; its stretch opens at its first command.
    pub(super) fn bind(&self, key: u64, scope: Option<&'static str>, name: impl FnOnce() -> Cow<'static, str>) {
        let mut p = self.programs();
        if p.bound.as_ref().is_none_or(|b| b.key != key) {
            p.bound = Some(Program { key, scope, name: name() });
        }
    }

    /// The mark that `work` opens and its key; `None` while it only goes on with the stretch that is open.
    fn opens(&self, work: CardWork) -> Option<(u64, Mark)> {
        let open = self.key.load(Ordering::Relaxed);
        let mut guard = self.programs();
        let p = &mut *guard;
        if matches!(work, CardWork::Barrier(_)) {
            p.fenced = true;
            return Some((BARRIER_KEY, Mark { scope: SCOPE.get(), name: p.ran.clone(), work: Some(work), overlapped: false }));
        }
        let section = p.bound.as_ref().is_some_and(|b| b.name.starts_with(rows::LAYER));
        if !section && !matches!(work, CardWork::Draw | CardWork::Dispatch) {
            let key = BuildHasherDefault::<DefaultHasher>::default().hash_one(work) | 1;
            return (key != open).then(|| (key, Mark { scope: SCOPE.get(), name: p.ran.clone(), work: Some(work), overlapped: false }));
        }
        let (key, scope, name) = match &p.bound {
            Some(b) => (b.key, b.scope, b.name.clone()),
            None => (1, SCOPE.get(), Cow::Borrowed(if work == CardWork::Draw { "draws" } else { "dispatches" })),
        };
        if key == open {
            return None;
        }
        let overlapped = !section && !p.fenced && !p.ran.is_empty();
        p.ran = name.clone();
        p.fenced = false;
        Some((key, Mark { scope, name, work: None, overlapped }))
    }
}

impl vesuvite_gpu_abi::CardWorkWatch for OnList {
    fn begins(&self, work: CardWork) -> Option<(QueryPoolHandle, u32)> {
        let at = self.begins_stretch(work);
        self.order_work(work);
        at
    }

    fn asked(&self, ask: vesuvite_gpu_abi::BarrierAsk) {
        crate::frameorder::asked(&self.order, ask);
    }

    fn copies(&self, to: vesuvite_gpu_abi::CopyEnd, from: vesuvite_gpu_abi::CopyEnd) {
        if crate::frameorder::on() {
            self.order.add(crate::frameorder::Entry::Copies(to, from));
        }
    }

    fn ends(&self) -> Option<(QueryPoolHandle, u32)> {
        let mut at = None;
        close_with(self, |pool, index| at = Some((pool, index)));
        at
    }
}

impl OnList {
    /// The timestamp that opens `work`'s stretch, if it opens one.
    fn begins_stretch(&self, work: CardWork) -> Option<(QueryPoolHandle, u32)> {
        let mode = mode_snapshot();
        let (mut key, mut mark) = self.opens(work)?;
        let last = {
            let m = self.marks();
            let capacity = m.stamps.as_ref().map_or(0, |s| s.capacity().saturating_sub(2) as usize);
            (m.on && !m.suppressed && m.marks.len() + 1 == capacity).then_some(m.capture_id)
        };
        if let Some(capture) = last {
            (key, mark) = (LIST_FULL_KEY, Mark::named(None, Cow::Borrowed(rows::LIST_FULL)));
            if !LIST_FULL_WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!("card time zones: a list ran out of timestamps; the rest of it is one row, {:?}", rows::LIST_FULL);
            }
            if capture != 0 {
                emit_capture_warning_once(capture, WARN_LIST_FULL, "GPU shader timings: a command list ran out of timestamps");
            }
        }
        let list = self.programs().list;
        let mut at = None;
        admit(self, key, mark, list_capacity(mode), mode, list, |pool, index| at = Some((pool, index)));
        at
    }
}

/// Counts of the marks landed since the last report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Tally {
    pub(super) barriers: u64,
    pub(super) all_commands: u64,
    pub(super) layouts: u64,
    pub(super) overlapped: u64,
}

pub(super) static TALLY: Mutex<Tally> = Mutex::new(Tally { barriers: 0, all_commands: 0, layouts: 0, overlapped: 0 });

impl Tally {
    pub(super) fn add(&mut self, mark: &Mark) {
        if let Some(CardWork::Barrier(b)) = mark.work {
            self.barriers += 1;
            self.all_commands += u64::from(b.all_commands);
            self.layouts += u64::from(b.layouts > 0);
        }
        self.overlapped += u64::from(mark.overlapped);
    }

    pub(super) fn line(&self, frames: f64) -> Option<String> {
        let per = |n: u64| n as f64 / frames;
        (*self != Self::default()).then(|| {
            format!(
                "the card's barriers (VSV_CARD_TIMES), per frame over {frames:.0} frames: {:.1} barrier commands, {:.1} of them with \
                 ALL_COMMANDS on a side, {:.1} that change an image layout; {:.1} shader stretches began with no barrier since the \
                 shader before, so the two ran together and the time between them is not split exactly",
                per(self.barriers),
                per(self.all_commands),
                per(self.layouts),
                per(self.overlapped),
            )
        })
    }
}
