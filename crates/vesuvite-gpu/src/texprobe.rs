//! `VSV_TEXTURE_PROBE=1`: at a scene's `shot`, every view slot that names a texture, against our books and the card's own bytes.
//!
//! The title picks a material's textures by slot numbers it wrote into the material's table, so a slot that is null, or a texture that was never filled, draws black and leaves no other trace. At the picture ([`at_shot`]) every slot of the title's view heap whose record names a streamed, loaded or placed texture is judged ([`verdict`]): whether the slot shows that texture, whether its copy was sent, and whether the card's bytes are there (the smallest level whole, of the textures a draw's material named also each larger one, [`readback`]) and are the title's. The title's bytes are gone once a texture is loaded, so with the switch on the smallest level of each is kept as it comes (`crate::texevents::Sample`).
//!
//! One line per slot goes into `<picture>.textures.tsv` beside the picture; the log gets the counts and the wrong slots that a draw named in the last frames ([`bound`], from the title's bind of each material).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use crate::descriptor::View;
use crate::descriptor::probe::{Shown, SlotSeen};
use crate::texevents::{Hosted, Label};

mod binds;
mod blocks;
mod heap;
pub mod readback;
mod verdict;

use binds::Named;
use verdict::{Facts, Shows, Verdict, verdict};

/// A slot counts as named by a draw if one named it in this many frames before the picture's.
const RECENT: u64 = 4;
/// Wrong slots said in the log; the file has them all.
const SAID: usize = 60;

static BINDS: LazyLock<binds::Binds> = LazyLock::new(binds::Binds::default);
static BLOCKS: LazyLock<blocks::Blocks> = LazyLock::new(blocks::Blocks::default);

/// Whether `VSV_TEXTURE_PROBE=1` is set.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VSV_TEXTURE_PROBE").is_some_and(|v| v == "1");
        if on {
            tracing::info!("texture probe: on (VSV_TEXTURE_PROBE=1); each scene `shot` gets a list of its textures beside the picture");
        }
        on
    })
}

/// A draw binds `material` (of `shader`): its texture-index table at `table` names `slots`, numbered from the record at `base`.
pub fn bound(material: usize, shader: usize, table: usize, base: u64, slots: &[u32]) {
    BINDS.bound(crate::frame::current(), [material, shader, table], base, slots);
}

/// A draw binds constant block `which` of `material` (`None`: its texture-index table), `bytes` at title address `at`.
pub fn bound_block(material: usize, which: Option<u16>, at: usize, bytes: &[u8]) {
    BLOCKS.bound(crate::frame::current(), material, which, at, bytes);
}

/// Copies title memory at `at` into `out`; false where it cannot be read.
pub fn read_title(at: usize, out: &mut [u8]) -> bool {
    crate::host::read_title(at as *const u8, out)
}

/// What the title's books say of the view slots given (their handles), a line each: the front end's.
pub type TitleBooks = fn(&[u64]) -> BTreeMap<u64, String>;

static TITLE_BOOKS: OnceLock<TitleBooks> = OnceLock::new();

/// The front end can read the title's books of its mip textures.
pub fn title_books(ask: TitleBooks) {
    let _ = TITLE_BOOKS.set(ask);
}

/// One slot, judged.
struct Row {
    seen: SlotSeen,
    named: Option<Named>,
    verdict: Verdict,
    /// The columns after the verdict, tab-separated ([`COLUMNS`]).
    text: String,
    /// What it groups by: the title's file, or the kind of texture.
    group: String,
}

const COLUMNS: &str = "verdict\tslot\tbound_frames_ago\tbinds\tmaterial\tshader\tentry\tcontent\tkind\thandle_or_address\tsize\tview_first\tasked_first\tshown_first\tlevels\tchanges_open\treads_open\twaiting\tslot_shows\timage\tsent_with\tcopies\tcopy_frame\tcopy_bytes\tsource_zero\tcard_zero_levels\tcard_read_levels\tsmallest_vs_title\ttitle_memory_now";

/// A texture to judge: what the registry has, and its image to read.
struct Subject {
    seen: SlotSeen,
    named: Option<Named>,
    known: Option<crate::texevents::Known>,
    /// The place of its image among those read back.
    ask: Option<usize>,
    shown: Shown,
    /// The title freed the slot, and its pool does not have it back yet.
    held_back: bool,
}

/// The picture at `picture` was taken: once the card is done with what was sent, judges the slots, writes the list beside it, says what is wrong.
pub(crate) fn at_shot(host: &crate::host::Host, picture: &Path) {
    let named = BINDS.recent(crate::frame::current(), RECENT);
    host.wait_idle();
    judge(host.backend(), &named, picture);
    say_blocks(host.backend());
    heap::say(host.backend(), picture);
}

/// [`at_shot`] for the slots draws `named`, the card's work finished.
fn judge(backend: &dyn vesuvite_gpu_abi::HostBackend, named: &BTreeMap<u64, Named>, picture: &Path) {
    let began = std::time::Instant::now();
    let frame = crate::frame::current();
    let finished = crate::host::finished();
    let seen = crate::descriptor::probe::slots(|handle, view| match view {
        Some(view) => crate::texevents::takes(view) && address(view) != Some(0) || named.contains_key(&handle),
        None => named.contains_key(&handle),
    });
    let unplaced: Vec<(u64, u32)> = seen
        .iter()
        .filter_map(|s| match s.view.as_ref()? {
            view @ View::Placed(_, _, desc) if crate::texevents::unplaced(view) => Some((s.handle, desc[5])),
            _ => None,
        })
        .collect();
    let (subjects, asks) = subjects(seen, named, finished);
    let read = readback::read(backend, &asks);
    let mut rows: Vec<Row> = subjects.into_iter().map(|s| row(s, &read, frame)).collect();
    say_unplaced(&unplaced, TITLE_BOOKS.get().copied());
    rows.sort_by_key(|r| (r.named.is_none(), !r.verdict.wrong(), r.verdict, r.seen.index));
    let list = picture.with_extension("textures.tsv");
    if let Err(e) = std::fs::write(&list, table(&rows)) {
        tracing::error!(error = %e, path = %list.display(), "texture probe: the list was not written");
    }
    say(&rows, &list, frame, began.elapsed());
}

fn address(view: &View) -> Option<u64> {
    match view {
        View::Placed(_, _, desc) => Some(u64::from(desc[10]) | u64::from(desc[11]) << 32),
        _ => None,
    }
}

fn subjects(seen: Vec<SlotSeen>, named: &BTreeMap<u64, Named>, finished: u64) -> (Vec<Subject>, Vec<readback::Ask>) {
    let mut asks: Vec<readback::Ask> = Vec::new();
    let mut asked: BTreeMap<usize, usize> = BTreeMap::new();
    let mut out = Vec::with_capacity(seen.len());
    let held_back = crate::slotfree::held_back();
    for seen in seen {
        let named = named.get(&seen.handle).copied();
        let known = seen.view.as_ref().and_then(crate::texevents::known);
        let ask = known.as_ref().and_then(|k| {
            let sent = k.hosted.sent_with();
            let image = *k.hosted.made()?;
            // A copy of a submission still being sent is not on the card's queue yet.
            if sent == 0 || sent > finished {
                return None;
            }
            let at = *asked.entry(Arc::as_ptr(&k.hosted) as usize).or_insert_with(|| {
                asks.push(readback::Ask { image, desc: *k.hosted.desc(), all_levels: false });
                asks.len() - 1
            });
            asks[at].all_levels |= named.is_some();
            Some(at)
        });
        let shown = seen.shown();
        out.push(Subject { shown, held_back: held_back.contains(&seen.handle), seen, named, known, ask });
    }
    (out, asks)
}

fn shows(shown: Shown, hosted: Option<&Arc<Hosted>>) -> Shows {
    match shown {
        Shown::NoRecords => Shows::NoRecords,
        Shown::Null => Shows::Null,
        Shown::Image(image) if hosted.and_then(|h| h.made()) == Some(&image) => Shows::Named,
        Shown::Image(_) | Shown::Other => Shows::Other,
    }
}

fn row(s: Subject, read: &[Option<readback::Read>], frame: u64) -> Row {
    let Some(view) = s.seen.view.clone() else {
        let why = match s.seen.tag {
            0 if s.held_back => "a freed slot held back from the title's pool".to_owned(),
            0 => "a slot with no record".to_owned(),
            tag => format!("a slot whose record is gone (its tag is {tag:#x})"),
        };
        return Row { text: why.clone(), group: why, verdict: Verdict::NamesNothing, seen: s.seen, named: s.named };
    };
    if !crate::texevents::takes(&view) {
        return other_view(s, &view);
    }
    let at = address(&view).unwrap_or(0);
    let handle = crate::mips::handle_seen(at);
    let hosted = s.known.as_ref().map(|k| k.hosted.clone());
    let book = hosted.as_ref().map(|h| h.book());
    let card = s.ask.and_then(|i| read[i].as_ref());
    let sample = book.and_then(|b| b.sample());
    let last = s.known.as_ref().map(|k| k.mips.saturating_sub(1));
    let compared = match (card, &sample) {
        (Some(card), Some(sample)) if Some(sample.level) == last && !card.smallest.is_empty() => {
            Some((sample.rows == card.smallest, crate::texevents::losses::all_zero(&sample.rows)))
        }
        _ => None,
    };
    let host_levels = hosted.as_ref().map_or(1, |h| u32::from(h.desc().mip_levels).max(1));
    let shows = shows(s.shown, hosted.as_ref());
    let facts = Facts {
        shows,
        known: hosted.is_some(),
        made: hosted.as_ref().and_then(|h| h.image_made()),
        sent: hosted.as_ref().is_some_and(|h| h.sent_with() != 0),
        source_zero: book.and_then(|b| b.source_zero()),
        card: card.map(|c| (c.zero_levels, c.read_levels)),
        smallest: 1 << (host_levels - 1).min(31),
        compared,
    };
    let label = book.and_then(|b| b.label()).or_else(|| {
        let h = handle.as_ref()?;
        Some(match h.content {
            _ if h.kind == "loaded" => Label::Loaded { texture: h.texinfo },
            Some(c) => Label::Mip { texinfo: h.texinfo, path: c.path, index: c.index },
            None => Label::Mip { texinfo: h.texinfo, path: 0, index: 0 },
        })
    });
    let content = label.map_or_else(|| "?".to_owned(), |l| l.to_string());
    let group = match label {
        Some(Label::Mip { path, .. }) => format!("file {path:08x}"),
        Some(Label::Loaded { .. }) => "loaded".to_owned(),
        Some(Label::Placed { .. }) => "placed".to_owned(),
        None => "released".to_owned(),
    };
    let View::Placed(_, resource, desc) = &view else { unreachable!("the registry takes placed views only") };
    let or = |v: Option<String>| v.unwrap_or_else(|| "-".to_owned());
    let (copies, copy_frame, copy_bytes) = book.map_or((0, 0, 0), |b| b.copies());
    let title_now = match (card, crate::texevents::title_smallest(&view)) {
        (Some(card), Some(now)) => if now == card.smallest { "same" } else { "differs" }.to_owned(),
        _ => "-".to_owned(),
    };
    let text = [
        content,
        handle.as_ref().map_or("placed", |h| h.kind).to_owned(),
        format!("{at:#x}"),
        crate::texevents::losses::brief(resource),
        crate::resource::first_mip(desc).to_string(),
        or(handle.map(|h| h.asked.to_string())),
        or(handle.and_then(|h| h.shown).or(s.known.as_ref().map(|k| k.held)).map(|l| l.to_string())),
        or(s.known.as_ref().map(|k| format!("{}..{}", k.base, k.mips))),
        handle.map_or(0, |h| h.changes).to_string(),
        handle.map_or(0, |h| h.open).to_string(),
        s.known.as_ref().map_or(0, |k| k.waiting).to_string(),
        format!("{shows:?}").to_lowercase(),
        match facts.made {
            Some(true) => "made",
            Some(false) => "refused",
            None => "-",
        }
        .to_owned(),
        hosted.as_ref().map_or(0, |h| h.sent_with()).to_string(),
        copies.to_string(),
        if copies == 0 { "-".to_owned() } else { format!("{} ago", frame.saturating_sub(copy_frame)) },
        copy_bytes.to_string(),
        facts.source_zero.map_or("nothing came", |z| if z { "all zero" } else { "no" }).to_owned(),
        or(card.map(|c| format!("{:b}", c.zero_levels))),
        or(card.map(|c| format!("{:b}", c.read_levels))),
        match facts.compared {
            Some((true, _)) => "same",
            Some((false, true)) => "differs, the title's is zero",
            Some((false, false)) => "differs",
            None => "-",
        }
        .to_owned(),
        title_now,
    ]
    .join("\t");
    Row { verdict: verdict(&facts), text, group, seen: s.seen, named: s.named }
}

/// A slot a material names whose record is no streamed texture's: a texture object's, or a view of another kind.
fn other_view(s: Subject, view: &View) -> Row {
    let texture = match view {
        View::Shader(0, _) => Some("a null view of the title's"),
        View::Shader(..) | View::Placed(false, ..) if !view.is_buffer() => Some("a texture object's view"),
        _ => None,
    };
    let (verdict, group) = match (texture, s.shown) {
        (None, _) => (Verdict::NamesNothing, "a view that is no texture's"),
        (Some(what), Shown::Null | Shown::NoRecords) if !matches!(view, View::Shader(0, _)) => (Verdict::SlotNull, what),
        (Some(what), _) => (Verdict::Ok, what),
    };
    Row { verdict, text: format!("{group}\t{view:x?}"), group: group.to_owned(), seen: s.seen, named: s.named }
}

impl Row {
    fn line(&self, now: u64) -> String {
        let bound = self.named.map_or_else(
            || "-\t0\t-\t-\t-".to_owned(),
            |n| format!("{}\t{}\t{:#x}\t{:#x}\t{}", now.saturating_sub(n.frame), n.times, n.material, n.shader, n.entry),
        );
        format!("{}\t{}\t{bound}\t{}", self.verdict.name(), self.seen.index, self.text)
    }
}

fn table(rows: &[Row]) -> String {
    let now = crate::frame::current();
    let mut out = String::with_capacity(rows.len() * 256);
    let _ = writeln!(out, "{COLUMNS}");
    for r in rows {
        let _ = writeln!(out, "{}", r.line(now));
    }
    out
}

/// `counts` as `name n` pairs, most first.
fn counted<K: Ord + std::fmt::Display>(keys: impl Iterator<Item = K>, most: usize) -> String {
    let mut counts: BTreeMap<K, u64> = BTreeMap::new();
    keys.for_each(|k| *counts.entry(k).or_default() += 1);
    let mut counts: Vec<(K, u64)> = counts.into_iter().collect();
    counts.sort_by_key(|c| std::cmp::Reverse(c.1));
    let rest = counts.len().saturating_sub(most);
    let mut out = counts.iter().take(most).map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", ");
    if rest > 0 {
        let _ = write!(out, ", {rest} more");
    }
    if out.is_empty() { "none".to_owned() } else { out }
}

fn say(rows: &[Row], list: &Path, frame: u64, took: std::time::Duration) {
    let bound = || rows.iter().filter(|r| r.named.is_some());
    tracing::info!(
        "texture probe: frame {frame}, {} slots looked at in {} ms, {} of them named by a material a draw bound in the last {RECENT} frames; bound: {}; not bound: {}; list: {}",
        rows.len(),
        took.as_millis(),
        bound().count(),
        counted(bound().map(|r| r.verdict.name()), 20),
        counted(rows.iter().filter(|r| r.named.is_none()).map(|r| r.verdict.name()), 20),
        list.display(),
    );
    let wrong = || bound().filter(|r| r.verdict.wrong());
    if wrong().next().is_none() {
        tracing::info!("texture probe: no wrong texture among those a draw named; a black surface then has another cause (constants, or a slot number in data the probe does not see)");
        return;
    }
    tracing::warn!("texture probe: {} bound slots are wrong, by group: {}", wrong().count(), counted(wrong().map(|r| r.group.as_str()), 12));
    for r in wrong().take(SAID) {
        tracing::warn!("texture probe: {}", r.line(frame).replace('\t', " | "));
    }
}

/// The slots drawn materials name whose record names no memory, with the levels each view asks for: what the title's books say of the texture.
fn say_unplaced(slots: &[(u64, u32)], books: Option<TitleBooks>) {
    if slots.is_empty() {
        return;
    }
    let Some(books) = books else {
        tracing::warn!("texture probe: {} bound slots name no memory, and the title's books cannot be read here", slots.len());
        return;
    };
    let said = books(&slots.iter().map(|s| s.0).collect::<Vec<_>>());
    for (slot, levels) in slots.iter().take(SAID) {
        let what = said.get(slot).map_or("no mip slot's texture has this view", String::as_str);
        tracing::warn!("texture probe: bound slot {slot:#x} names no memory, its view asks for {levels} levels (15: as the texture was made, never written again since); the title's books: {what}");
    }
}

static CARD_WRONG: vesuvite_core::FaultCounter = vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Fault, "gpu.heapfeed", "material_bytes_wrong")
    .what("blocks and tables of drawn materials whose bytes on the card are not title memory's, frames after the title last wrote them (VSV_TEXTURE_PROBE=1)");

/// The blocks the card had other bytes of than title memory, to be looked at again.
static OPEN: Mutex<Vec<blocks::Open>> = Mutex::new(Vec::new());

fn open() -> std::sync::MutexGuard<'static, Vec<blocks::Open>> {
    OPEN.lock().unwrap_or_else(|e| e.into_inner())
}

/// The bound materials' blocks and tables on the card, against title memory now and the bytes at the bind: counts, and those that are not the bind's.
fn say_blocks(backend: &dyn vesuvite_gpu_abi::HostBackend) {
    let now = crate::frame::current();
    let blocks = BLOCKS.recent(now, RECENT);
    let Some(heap) = crate::heapfeed::card_buffer() else {
        tracing::warn!("texture probe: the title's graphics heap has no copy on the card; the materials' constants are not compared");
        return;
    };
    let ranges: Vec<(usize, usize)> = blocks.iter().map(|(at, b)| (*at, b.bytes.len())).collect();
    let readings = blocks::read(backend, heap, &ranges);
    let cards: Vec<blocks::Card> = blocks.iter().zip(&readings).map(|((_, b), r)| blocks::judge(&b.bytes, r.as_ref())).collect();
    let count = |want: blocks::Card| cards.iter().filter(|c| **c == want).count();
    tracing::info!(
        "texture probe: material constants and tables bound in the last {RECENT} frames, on the card: {} looked at, {} as at the bind, {} reused since (the card has title memory's new bytes: harmless), {} not title memory's (looked at again in {} frames), {} not read",
        cards.len(),
        count(blocks::Card::Same),
        count(blocks::Card::Reused),
        count(blocks::Card::Open),
        blocks::AGAIN,
        count(blocks::Card::Unread),
    );
    for ((at, b), _) in blocks.iter().zip(&cards).filter(|(_, c)| **c == blocks::Card::Reused).take(SAID) {
        tracing::info!("texture probe: reused since: {}", b.name(*at));
    }
    let opened = blocks.into_iter().zip(readings).zip(cards).filter(|(_, c)| *c == blocks::Card::Open);
    open().extend(opened.filter_map(|(((at, b), r), _)| Some(blocks::Open::new(at, b, now, r?))));
}

/// A present: looks again at the blocks that are due ([`blocks::Open`]). With nothing open, a load and a lock.
pub(crate) fn frame(host: &crate::host::Host) {
    if !on() {
        return;
    }
    let now = crate::frame::current();
    let mut due: Vec<blocks::Open> = open().extract_if(.., |o| o.due <= now).collect();
    if due.is_empty() {
        return;
    }
    let Some(heap) = crate::heapfeed::card_buffer() else { return };
    host.wait_idle();
    let ranges: Vec<(usize, usize)> = due.iter().map(|o| (o.at, o.block.bytes.len())).collect();
    let readings = blocks::read(host.backend(), heap, &ranges);
    let after: Vec<blocks::After> = due.iter_mut().zip(readings).map(|(o, r)| o.look(now, r)).collect();
    let count = |want: fn(&blocks::After) -> bool| after.iter().filter(|a| want(a)).count();
    let faults = count(|a| matches!(a, blocks::After::Fault(_)));
    tracing::info!(
        "texture probe: material blocks that were not title memory's, looked at again in frame {now}: {} arrived (harmless), {faults} WRONG, {} written again by the title and looked at once more, {} left untold",
        count(|a| *a == blocks::After::Arrived),
        count(|a| *a == blocks::After::Again),
        count(|a| *a == blocks::After::Untold),
    );
    if faults != 0 {
        CARD_WRONG.add(faults as u64);
    }
    for what in after.iter().filter_map(|a| if let blocks::After::Fault(what) = a { Some(what) } else { None }).take(SAID) {
        tracing::error!("texture probe: FAULT: the card's copy of the graphics heap is wrong: {what}");
    }
    open().extend(due.into_iter().zip(after).filter(|(_, a)| *a == blocks::After::Again).map(|(o, _)| o));
}

/// What the title's books say of the textures behind the view slots `slots`; nothing without the probe (it walks all the title's owners).
pub(crate) fn title_says(slots: &[u64]) -> BTreeMap<u64, String> {
    match TITLE_BOOKS.get() {
        Some(books) if on() && !slots.is_empty() => books(slots),
        _ => BTreeMap::new(),
    }
}

/// [`at_shot`] on a backend whose fences never pass.
#[cfg(test)]
pub(crate) fn at_shot_with_no_wait(host: &crate::host::Host, picture: &Path) {
    judge(host.backend(), &BINDS.recent(crate::frame::current(), RECENT), picture);
}

#[cfg(test)]
mod tests;
