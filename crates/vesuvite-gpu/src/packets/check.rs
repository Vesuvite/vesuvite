//! The check of late packets (`VSV_PACKET_CHECK=1`): does a list that runs late find what its calls would have found?
//!
//! It makes every list as late as it can be: a closed list is held until its submission, whose lists run in reverse order. Beside the packets of a list goes a [`Sheet`]: what its table binds and targets name at the call, which the run is held against at every draw that reads them. Tables looked up by title address keep their old answers ([`at`]), and each lookup of a run is held against the answer of its packet's call. Nothing of this changes what a list records. [`told`] keeps the differences and counts what was compared and what was not.

pub(crate) mod at;
#[cfg(test)]
pub(crate) mod late;
pub(crate) mod put;
mod records;
pub(crate) mod slots;
mod tables;
mod told;
pub(crate) mod views;

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use vesuvite_gpu_abi::ImageId;

use super::{Kind as PacketKind, Packet};
use crate::descriptor::TargetRef;
use crate::descriptor::cardrec::TableNote;
use crate::list::Cause;
use crate::object::This;
use crate::tablefill::{self, Described};
use tables::Bound;
use views::{Use, Viewed, Views};
pub(crate) use told::{N, Skipped, report};
use told::{Case, Kind, add, differs, skip};

const ENV: &str = "VSV_PACKET_CHECK";

static ON: LazyLock<bool> = LazyLock::new(|| {
    let asked = std::env::var_os(ENV);
    let on = asked.as_deref().is_some_and(|value| value == "1");
    if on {
        tracing::warn!("packet_check: {ENV}=1: every closed list is held until its submission and the lists of one submission run in reverse order; what each finds is held against what its calls found. Slow, for checking only");
    } else if let Some(value) = asked.filter(|value| !value.is_empty() && value != "0") {
        tracing::error!(?value, "packet_check: {ENV} is neither 0 nor 1; nothing is checked");
    }
    on
});

/// Whether late packets are checked.
#[inline]
pub(crate) fn on() -> bool {
    *ON
}

/// A hash of `bytes`.
pub(crate) fn sum(bytes: &[u8]) -> u64 {
    let hash = blake3::hash(bytes);
    let (first, _) = hash.as_bytes().split_first_chunk().expect("32 bytes");
    u64::from_le_bytes(*first)
}

/// The `len` bytes of title memory at `at`; none if a page of them cannot be read.
fn bytes(at: u64, len: usize) -> Option<Vec<u8>> {
    let mut bytes = vec![0; len];
    crate::host::read_into(at as *const u8, &mut bytes).then_some(bytes)
}

fn locked<T>(of: &Mutex<T>) -> MutexGuard<'_, T> {
    of.lock().unwrap_or_else(|e| e.into_inner())
}

/// What reads a bound table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Reader {
    /// The bind of a pipeline of records, or its shaders on the card.
    Records,
}

/// What a call found that its packet does not say.
enum Call {
    Table(Box<Bound>),
    Targets(Vec<Target>),
    Views(Use, Views),
    /// Too much was kept already.
    Unkept,
}

/// A target view at its call.
struct Target {
    handle: u64,
    resource: usize,
    /// Of a texture that stood: its host image, if it had one.
    stood: Option<Option<ImageId>>,
}

impl Target {
    fn of(target: &TargetRef) -> Option<Self> {
        let resource = target.resource()?;
        Some(Self { handle: target.handle, resource: resource as usize, stood: crate::resource::standing_image(resource) })
    }
}

/// The title's side of a [`Sheet`].
#[derive(Default)]
struct Calls {
    /// One for each packet that has one, in their order.
    waiting: VecDeque<Call>,
    /// What describes the table bound at each slot, as `draw::State::set_table` keeps it.
    described: HashMap<(bool, u32), (u64, Described)>,
}

/// The run's side of a [`Sheet`].
#[derive(Default)]
struct Ran {
    recording: u64,
    packet: u64,
    kind: Option<PacketKind>,
    epoch: u64,
    bound: HashMap<(bool, u32), Bound>,
    /// What the last bind of each kind resolved the entries of its tables to.
    resolved: HashMap<(Reader, bool, u32), Resolved>,
    /// The memory that root, vertex and index views and copies name.
    views: HashMap<(Use, u64), Viewed>,
    /// Lookups by address already told of, by [`Kind`].
    told: HashSet<(Kind, u64)>,
    /// Constants copied once, with where: held against title memory at the submission.
    copied: Vec<Copied>,
    /// New top levels found, to be judged once the list is sent.
    unsent: Vec<put::Found>,
}

struct Copied {
    address: u64,
    len: usize,
    sum: u64,
    place: String,
}

/// What one list's calls found, beside its packets.
pub(crate) struct Sheet {
    list: u64,
    calls: Mutex<Calls>,
    ran: Mutex<Ran>,
    /// The recording's.
    sent: Mutex<put::Sent>,
}

impl Sheet {
    /// The sheet of list `list`; none unless late packets are checked.
    pub(crate) fn of(list: u64) -> Option<Arc<Self>> {
        on().then(|| Arc::new(Self { list, calls: Mutex::default(), ran: Mutex::default(), sent: Mutex::default() }))
    }

    /// The list's packets were dropped, or it begins a new recording.
    pub(crate) fn clear(&self) {
        let calls = std::mem::take(&mut *locked(&self.calls));
        let ran = std::mem::take(&mut *locked(&self.ran));
        *locked(&self.sent) = put::Sent::default();
        skip(Skipped::NeverSent, ran.unsent.len() as u64);
        drop((calls, ran));
    }

    fn sent(&self) -> put::Sent {
        locked(&self.sent).clone()
    }

    /// The title binds the table at `handle`, ahead of the packet.
    pub(crate) fn table(&self, compute: bool, slot: u32, handle: u64, note: &TableNote) {
        add(N::Binds, 1);
        let described = self.described(compute, slot, handle, note);
        let call = Bound::at_call(handle, described, note).map_or(Call::Unkept, |bound| Call::Table(Box::new(bound)));
        locked(&self.calls).waiting.push_back(call);
    }

    fn described(&self, compute: bool, slot: u32, handle: u64, note: &TableNote) -> Described {
        let mut calls = locked(&self.calls);
        let at = calls.described.entry((compute, slot)).or_default();
        match note {
            &TableNote::Fill(filled) => *at = (handle, Described::Transient(filled.layout)),
            TableNote::Version(_) | TableNote::Nothing if at.0 != handle || at.1 == Described::None => *at = (handle, tablefill::unfilled(handle)),
            TableNote::Version(_) | TableNote::Nothing => {}
        }
        at.1
    }

    /// The title names target views, ahead of the packet.
    pub(crate) fn targets<'a>(&self, targets: impl IntoIterator<Item = &'a TargetRef>) {
        let targets = targets.into_iter().filter_map(Target::of).collect();
        locked(&self.calls).waiting.push_back(Call::Targets(targets));
    }

    /// The title names memory by address and length for `by`, ahead of the packet.
    pub(crate) fn views(&self, by: Use, views: impl IntoIterator<Item = (u64, u64)>) {
        let call = Views::at_call(by, views.into_iter()).map_or(Call::Unkept, |named| Call::Views(by, named));
        locked(&self.calls).waiting.push_back(call);
    }

    /// The lists of a submission have run: the new top levels this one found are judged, and the constants it copied once are held against title memory.
    pub(crate) fn submitted(&self) {
        let copied = {
            let mut ran = locked(&self.ran);
            for found in std::mem::take(&mut ran.unsent) {
                let unsent = found.tell(&mut ran);
                ran.unsent.extend(unsent);
            }
            std::mem::take(&mut ran.copied)
        };
        for Copied { address, len, sum: then, place } in copied {
            let Some(now) = bytes(address, len).map(|bytes| sum(&bytes)) else {
                skip(Skipped::Unreadable, 1);
                continue;
            };
            add(N::ConstantsAtSubmission, 1);
            if now != then {
                differs(Kind::ConstantsAfter, || Case { place, field: format!("hash of the {len} bytes of a constant view copied once, the run now being the submission"), call: hex(then), run: hex(now), address });
            }
        }
    }

    fn place(&self, ran: &Ran) -> String {
        let kind = ran.kind.map_or_else(|| "none".to_owned(), |kind| format!("{kind:?}"));
        format!("list {}, recording {}, packet {} ({kind})", self.list, ran.recording, ran.packet)
    }
}

fn hex(value: u64) -> String {
    format!("{value:#x}")
}

thread_local! {
    /// The sheet of the list whose packets this thread runs.
    static RUN: RefCell<Option<Arc<Sheet>>> = const { RefCell::new(None) };
}

/// This thread runs a checked list's packets while this lives.
pub(crate) struct Running(());

impl Drop for Running {
    fn drop(&mut self) {
        RUN.take();
    }
}

/// This thread begins to run packets of recording `recording` of the list with `sheet`.
pub(crate) fn running(sheet: &Arc<Sheet>, recording: u64, _at_submission: bool) -> Running {
    locked(&sheet.ran).recording = recording;
    RUN.set(Some(sheet.clone()));
    Running(())
}

/// The title submits the lists with `sheets` at once, in this order.
pub(crate) fn submission(sheets: &[&Arc<Sheet>]) {
    static NUMBER: AtomicU64 = AtomicU64::new(0);
    let number = NUMBER.fetch_add(1, Ordering::Relaxed) + 1;
    for (place, sheet) in sheets.iter().enumerate() {
        // One sent again with no reset does not run again.
        let _ = sheet.sent().set((number, place));
    }
    add(N::Submissions, 1);
    add(N::SubmissionsReversed, u64::from(sheets.len() > 1));
}

/// This thread has run `packets` of the title's for `cause`.
pub(crate) fn ran(cause: Cause, packets: u64) {
    told::ran(cause, packets);
}

/// `f` for the list this thread runs, if it runs one.
fn in_run<R>(f: impl FnOnce(&Sheet, &mut Ran) -> R) -> Option<R> {
    let sheet = RUN.with_borrow(Option::clone)?;
    let mut ran = locked(&sheet.ran);
    Some(f(&sheet, &mut ran))
}

/// `packet`, recorded at the change `epoch` ([`crate::list::asof`]), is about to run.
pub(crate) fn began(packet: &Packet<'_>, epoch: u64) {
    in_run(|sheet, ran| {
        ran.packet += 1;
        ran.kind = Some(packet.kind());
        ran.epoch = epoch;
        let named: Vec<&TargetRef> = match packet {
            Packet::Table { compute, slot, handle, .. } => {
                bound(sheet, ran, (*compute, *slot), *handle);
                return;
            }
            Packet::RootView(_) | Packet::IndexBuffer(_) | Packet::VertexBuffers { .. } | Packet::CopyBuffer(_) | Packet::CopyMemory(_) => {
                viewed(sheet, ran);
                return;
            }
            Packet::Constants { values, .. } => {
                skip(Skipped::RootConstants, values.map_or(0, |values| values.len() as u64));
                return;
            }
            Packet::Targets { targets, depth } => targets.unwrap_or(&[]).iter().chain(*depth).collect(),
            Packet::ClearColor { target, .. } | Packet::ClearDepth { target, .. } => vec![*target],
            _ => return,
        };
        targeted(sheet, ran, &named);
    });
}

fn bound(sheet: &Sheet, ran: &mut Ran, at: (bool, u32), handle: u64) {
    ran.bound.remove(&at);
    match locked(&sheet.calls).waiting.pop_front() {
        Some(Call::Table(bound)) if bound.handle == handle => {
            ran.bound.insert(at, *bound);
        }
        Some(Call::Unkept) => skip(Skipped::Unkept, 1),
        _ => out_of_step(sheet, ran, handle),
    }
}

fn viewed(sheet: &Sheet, ran: &mut Ran) {
    let call = locked(&sheet.calls).waiting.pop_front();
    match call {
        Some(Call::Views(by, named)) => ran.named(by, named),
        Some(Call::Unkept) => skip(Skipped::Unkept, 1),
        _ => out_of_step(sheet, ran, 0),
    }
}

fn targeted(sheet: &Sheet, ran: &mut Ran, named: &[&TargetRef]) {
    let now: Vec<Target> = named.iter().filter_map(|target| Target::of(target)).collect();
    let then = match locked(&sheet.calls).waiting.pop_front() {
        Some(Call::Targets(then)) if then.len() == now.len() => then,
        _ => return out_of_step(sheet, ran, 0),
    };
    for (then, now) in then.iter().zip(&now) {
        let said = |target: &Target| match target.stood {
            None => format!("no texture stands at {:#x}", target.resource),
            Some(None) => format!("texture {:#x} without a host image", target.resource),
            Some(Some(image)) => format!("texture {:#x}, {image:?}", target.resource),
        };
        let same = match (then.stood, now.stood) {
            (Some(None), Some(_)) => {
                skip(Skipped::TargetWithoutImage, 1);
                true
            }
            (then, now) => then == now,
        };
        add(N::Targets, 1);
        if !same || then.resource != now.resource {
            differs(Kind::Target, || Case { place: sheet.place(ran), field: "the texture of a target view".into(), call: said(then), run: said(now), address: then.handle });
        }
    }
}

/// The check itself is at fault: a packet has no call kept, or another's.
fn out_of_step(sheet: &Sheet, ran: &Ran, address: u64) {
    differs(Kind::OutOfStep, || Case { place: sheet.place(ran), field: "the check's own notes".into(), call: "none for this packet".into(), run: "a packet that has one".into(), address });
}

/// The packet has run with the draw state `state`: if it drew or dispatched, the tables it read are held against their binds.
pub(crate) fn ended(kind: PacketKind, state: &crate::draw::State) {
    if !matches!(
        kind,
        PacketKind::Draw | PacketKind::DrawIndexed | PacketKind::Dispatch | PacketKind::DispatchMesh | PacketKind::DispatchMeshIndirect | PacketKind::ExecuteIndirect
    ) {
        return;
    }
    in_run(|sheet, ran| {
        add(N::Draws, 1);
        let Some((compute, read)) = state.tables_read() else {
            skip(Skipped::NoPipeline, 1);
            return;
        };
        reads(sheet, ran, compute, &read);
    });
}

/// [`ended`] of a dispatch that read `read` as records, for a test with a pipeline that is no object of the title's.
#[cfg(test)]
pub(crate) fn dispatched_of_records(read: &[crate::draw::ReadTable]) {
    in_run(|sheet, ran| {
        add(N::Draws, 1);
        reads(sheet, ran, true, read);
    });
}

/// A draw or dispatch read the tables `read` as records.
fn reads(sheet: &Sheet, ran: &mut Ran, compute: bool, read: &[crate::draw::ReadTable]) {
    add(N::RecordsDraws, 1);
    let place = sheet.place(ran);
    for table in read {
        match ran.bound.get_mut(&(compute, table.slot)) {
            Some(bound) if bound.handle == table.handle => {
                if let Some(told) = bound.compare_for_records(table.version.as_deref(), &table.entries, &place) {
                    bound.compare_resolved(Reader::Records, ran.resolved.get(&(Reader::Records, compute, table.slot)), &told, &place);
                }
            }
            _ => skip(Skipped::NoBind, 1),
        }
    }
}

/// What a bind resolved the entries of one table to.
pub(crate) struct Resolved {
    handle: u64,
    /// Every entry is there, not only those the program names.
    every: bool,
    entries: Vec<(u32, Option<slots::Backing>)>,
}

/// The tables of a compute (`compute`) or graphics pipeline are resolved anew for `reader`. The two keep their answers apart: a bind of either may hold while the other's comes between.
pub(crate) fn binds(reader: Reader, compute: bool) {
    if on() {
        in_run(|_, ran| ran.resolved.retain(|at, _| (at.0, at.1) != (reader, compute)));
    }
}

/// Gives each entry that a draw of records names (its root slot, the title's table there, its place in that) the hand-out number its slot had at the title's bind of the table; what no bind of the list says stays as it is.
pub(crate) fn handed<'a>(compute: bool, entries: impl Iterator<Item = ((u8, u64, u16), &'a mut u32)>) {
    in_run(|_, ran| {
        for ((slot, handle, entry), number) in entries {
            if let Some(bound) = ran.bound.get(&(compute, slot.into())).filter(|bound| bound.handle == handle) {
                *number = bound.handed(entry.into());
            }
        }
    });
}

/// For `reader`, a stage's table at root slot `at` (compute, slot), the title's at `handle`, has its `entries` resolved; those of all stages of one bind add up.
pub(crate) fn resolved(reader: Reader, at: (bool, u32), handle: u64, every: bool, entries: impl Iterator<Item = (u32, Option<slots::Backing>)>) {
    let entries: Vec<_> = entries.collect();
    in_run(|_, ran| {
        let all = ran.resolved.entry((reader, at.0, at.1)).or_insert_with(|| Resolved { handle, every: false, entries: Vec::new() });
        all.every |= every;
        for entry in entries {
            if !all.entries.contains(&entry) {
                all.entries.push(entry);
            }
        }
    });
}

/// A slot's constant view of `len` bytes at `address` was made as a copy that nothing fills again.
pub(crate) fn constants_copied(address: u64, len: usize) {
    if !on() {
        return;
    }
    let Some(now) = bytes(address, len) else {
        skip(Skipped::Unreadable, 1);
        return;
    };
    let ran = in_run(|sheet, ran| {
        add(N::ConstantsCopied, 1);
        let place = sheet.place(ran);
        let run = sum(&now);
        match ran.bound.values().find_map(|bound| bound.constants(address, len)) {
            Some(call) if call == run => add(N::Constants, 1),
            Some(call) => {
                add(N::Constants, 1);
                differs(Kind::Constants, || Case { place: place.clone(), field: format!("hash of the {len} bytes of a constant view copied once"), call: hex(call), run: hex(run), address });
            }
            None => skip(Skipped::ConstantsUnbound, 1),
        }
        ran.copied.push(Copied { address, len, sum: run, place });
    });
    if ran.is_none() {
        skip(Skipped::ConstantsOutside, 1);
    }
}

/// Texture `resource` is about to be filled from title memory at `address`, for an event of the title's there.
pub(crate) fn fed(resource: This, address: u64) {
    if on() && crate::list::releases::holds(resource as usize) {
        differs(Kind::FedReleased, || Case { place: "an event of the title's".into(), field: format!("texture {:#x}, released and kept for older lists", resource as usize), call: "its own bytes".into(), run: "the bytes of what the title has there now".into(), address });
    }
}

