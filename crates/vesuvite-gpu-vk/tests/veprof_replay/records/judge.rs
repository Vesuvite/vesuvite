//! Holds what the game wrote for a draw (its push words, the records of its picks) against what the title bound, value by value. A difference fails the draw: the replay lays a bind of its own, so without this a wrong word of the game's would be replayed right.
//!
//! | The recording says | Held against |
//! |---|---|
//! | a card address | the title's address of the view; one in a copy of the layer's has another by right |
//! | a slot number | nothing by itself: numbers are given out by the run. The view it names, against every other place that names it |
//! | start, bytes, stride, count | the captured view |
//! | root constants, tables, the stages' ends | the title's root parameters and the game's push plans |
//! | what the card finds in a table (`tables`) | the captured views, and the push words taken from the same entries |
//!
//! What the recording cannot attest is counted by kind and stands in the same line as what was compared.

use std::collections::{BTreeMap, BTreeSet};

use vesuvite_gpu_abi::address_map::WINDOWS;
use vesuvite_gpu_abi::graphics_heap::{CARD, HELD, ROOM, TitleRange};
use vesuvite_gpu_abi::interface::INTERFACE_REVISION;
use vesuvite_gpu_abi::push_plan::{HOST_BLOCK_AT, Kind, PUSH_WORDS, PlanWord, QUAD_MASK_AT, ROOTS_AT, RootKind, RootWord, Side, StagePlan, What, head_is_card_address};
use vesuvite_gpu_abi::view_record::{ADDRESS_END, Content, FIRST_VIEW_SLOT, Misread, NULL_SLOT, NULL_TABLE, SLOT_MASK, START_SHIFT, UNMADE_SLOT, VIEW_BYTES, WORD_SIZE, ZEROS, start_in_descriptor, unpack};
use vesuvite_gpu_abi::{CONSTANT_STRIDE, FINAL_VIEW_SLOTS};
use vesuvite_perf_format::content_hash;
use vesuvite_perf_format::v1::{self, BindingSourceKind, ResourceKind, RootParameterKind};

use crate::gpu::records_host::form::Title;

use super::super::abi::DXGI_R32_TYPELESS;
use super::super::admit::{known_heap_places, role_proto};
use super::super::types::ReplayPlan;
use super::plan::{NoForm, Place, RecordsSet, View, is_table, side_of, with_the_titles_side};

mod tables;

use tables::Found;

/// Card memory of the layer's own behind the zeros: tables it keeps in place of the title's, constants with zeros behind them.
const LAYERS_ROOMS: TitleRange = TitleRange { at: ZEROS.end(), len: CARD.end() - ZEROS.end() };
/// Nothing is mapped below, and a view there is a null one.
const NULL_PAGE: u64 = 64 << 10;
/// An address this near the title's own is one of the same memory, and wrong.
const NEAR: u64 = 1 << 20;
/// The top two bits of a record's key, where it names the view whole: constants by 47 bits of address, placed memory by 40.
const KEY_KIND: u32 = 62;
const KEY_CONSTANT: u64 = 1;

type Counts = BTreeMap<&'static str, usize>;

/// What is counted together: a number of words says nothing beside one of modules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Part {
    Words,
    Records,
    /// Numbers that more than one place names, or only one.
    Slots,
    Modules,
}

impl Part {
    const ALL: [(Self, &'static str); 4] = [(Self::Words, "words"), (Self::Records, "records"), (Self::Slots, "slot numbers"), (Self::Modules, "modules")];
}

/// How often a kind was counted, by its part.
type Tally = BTreeMap<Part, Counts>;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Judged {
    /// For every stage, whether the replay's module is the one the game ran.
    pub modules: Vec<String>,
    pub compared: Tally,
    /// What the recording cannot attest.
    pub open: Tally,
    /// The places of it, where they have one, each with its kind.
    pub open_at: BTreeSet<(String, &'static str)>,
    /// Those of them that lead to memory whose bytes no recording holds, by name.
    pub unread: Vec<String>,
    pub wrong: Vec<String>,
    /// The recording was made before a recorder wrote down the tables a bind named.
    pub without_tables: bool,
}

/// What the line of such a draw says.
const WITHOUT_TABLES: &str = " (an OLDER recording: it does not hold the tables the push words name, so nothing in them was compared)";

/// The begin of the line of a draw whose recording was held against the title's side.
pub const JUDGED: &str = "the engine's records and push words";
/// What stands above such lines: they are a verdict of their own, beside the one on the outputs.
pub const ARE_THEY_RIGHT: &str = "ARE THE ENGINE'S RECORDS RIGHT: what the game wrote against what the title bound";
/// What stands above the verdicts on the outputs.
pub const DO_THEY_FIT: &str = "DO OUR SHADERS FIT: outputs of the replay's own runs on the recorded inputs, with records the replay lays itself. The recording holds no picture behind the draw, so nothing here says what the game's draw gave";

/// The verdicts on the engine's records, one line a case, of each case's name and what was said of it; empty where no recording holds any.
/// A draw is right only where nothing of it was left uncompared.
pub fn verdicts<'s>(said: impl Iterator<Item = (&'s str, &'s str)>) -> String {
    let (mut right, mut partly, mut wrong, mut lines) = (0, 0, 0, String::new());
    for (case, said) in said {
        let Some(at) = said.find(JUDGED) else { continue };
        let (count, name) = if said.ends_with(ALL_COMPARED) {
            (&mut right, "right")
        } else if said.contains(NONE_WRONG) {
            (&mut partly, "not all comparable")
        } else {
            (&mut wrong, "WRONG")
        };
        *count += 1;
        lines += &format!("  {name} {case}: {}\n", &said[at..]);
    }
    if right + partly + wrong == 0 { String::new() } else { format!("{ARE_THEY_RIGHT}: {right} draws right in every part, {partly} with nothing wrong but parts that are not comparable, {wrong} wrong\n{lines}") }
}

const NONE_WRONG: &str = "; WRONG none";
const ALL_COMPARED: &str = "; WRONG none, ALL COMPARED";

impl Judged {
    pub fn line(&self) -> String {
        let list = |of: &Counts| of.iter().map(|(kind, n)| format!("{n} {kind}")).collect::<Vec<_>>().join(", ");
        let compared = if self.wrong.is_empty() { "right" } else { "compared" };
        let parts = Part::ALL.iter().filter_map(|(part, name)| {
            let counts = [(&self.compared, compared), (&self.open, "not comparable")].map(|(of, what)| of.get(part).map(|of| format!("{} {what} [{}]", of.values().sum::<usize>(), list(of))));
            let said: Vec<String> = counts.into_iter().flatten().collect();
            (!said.is_empty()).then(|| format!("{name}: {}", said.join(", ")))
        });
        let parts = parts.collect::<Vec<_>>().join("; ");
        let wrong = match (self.wrong.is_empty(), self.open.is_empty()) {
            (true, true) => ALL_COMPARED.to_owned(),
            (true, false) => format!("{NONE_WRONG}, NOT ALL COMPARABLE"),
            _ => format!("; WRONG {}: {}", self.wrong.len(), self.wrong.join("; ")),
        };
        let unread = if self.unread.is_empty() { String::new() } else { format!(" ({})", self.unread.join("; ")) };
        let older = if self.without_tables { WITHOUT_TABLES } else { "" };
        format!("{JUDGED}: {parts}{unread}{older}{wrong}")
    }

    /// How often `kind` was counted in any part of `of`.
    #[cfg(test)]
    fn times(of: &Tally, kind: &str) -> usize {
        of.values().filter_map(|of| of.get(kind)).sum()
    }

    /// The line; `Err` where the game wrote something else than the title bound.
    pub fn verdict(&self) -> Result<String, String> {
        if self.wrong.is_empty() { Ok(self.line()) } else { Err(self.line()) }
    }
}

/// The view a slot was named for, as far as the recording tells views apart. A title address of 0 is not known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shown {
    Memory { title: u64, bytes: u64 },
    Image { title: u64 },
}

impl Shown {
    fn may_be(self, other: Self) -> bool {
        let alike = |a: u64, b: u64| a == 0 || b == 0 || a == b;
        match (self, other) {
            (Self::Memory { title: a, bytes: x }, Self::Memory { title: b, bytes: y }) => alike(a, b) && x == y,
            (Self::Image { title: a }, Self::Image { title: b }) => alike(a, b),
            _ => false,
        }
    }
}

/// Said of every module of a turn that watches the loops.
const WATCHED: &str = "not compared: translated with the loop report";

/// A slot that several places name, of which this one or all others lack the view's address or its format, or have another format.
const NAMED_BLINDLY: &str = "slots named again by a place without the view's address and equal format";

fn title_of(shown: Shown) -> u64 {
    let (Shown::Memory { title, .. } | Shown::Image { title }) = shown;
    title
}

/// A place that names a slot.
struct Seen {
    by: String,
    /// The table entry it is of.
    entry: Option<(u8, u32)>,
    /// The view's title address and format as the place knows them, an untyped format as 0.
    says: (u64, Option<u32>),
    /// What another place attests of it, by the kind it is counted under.
    known: Option<&'static str>,
}

struct Named {
    shown: Shown,
    typed: bool,
    /// In the order they were met; never empty.
    seen: Vec<Seen>,
}

/// Places whose address and format another place knows too, and says alike.
const BY_VIEW: &str = "slots by the view they name";
/// A push word and the record of the very entry it is taken from.
const BY_RECORD: &str = "slots by the table's own record";

struct Judge<'a> {
    records: &'a v1::RecordsBindSnapshot,
    sample: &'a v1::PipelineInputSample,
    lists: &'a ReplayPlan,
    title: &'a dyn Title,
    /// What a card address of title memory has over the title's.
    k: u64,
    /// What is counted now.
    part: Part,
    watching: bool,
    out: Judged,
    slots: BTreeMap<u32, Named>,
    /// The slot of each image's number.
    numbers: BTreeMap<u32, (u32, u32)>,
    /// Two stages that take the same of one entry read one record.
    entries: BTreeMap<(u8, u16, Kind), (u64, String)>,
    /// The game's push plans.
    plans: Vec<StagePlan>,
    /// Which words of a table's record the replay's modules load, a bit each: the recording holds the game's by hash alone.
    reads: BTreeMap<(u8, u32), u8>,
}

impl<'a> Judge<'a> {
    fn new(records: &'a v1::RecordsBindSnapshot, sample: &'a v1::PipelineInputSample, lists: &'a ReplayPlan, title: &'a dyn Title, watching: bool) -> Self {
        let k = u64::from(records.k_high) << 32;
        Self { records, sample, lists, title, k, part: Part::Modules, watching, out: Judged::default(), slots: BTreeMap::new(), numbers: BTreeMap::new(), entries: BTreeMap::new(), plans: Vec::new(), reads: BTreeMap::new() }
    }
}

/// Holds the recording of `sample` against `lists`, the case as the title bound it. `set`: the modules the replay runs, if they are of records.
pub fn judge(sample: &v1::PipelineInputSample, lists: &ReplayPlan, set: Option<&RecordsSet>) -> Option<Judged> {
    judge_run(sample, lists, set, super::switches::watching())
}

/// `watching`: the replay's modules have the loop report on top, so none can be the game's.
fn judge_run(sample: &v1::PipelineInputSample, lists: &ReplayPlan, set: Option<&RecordsSet>, watching: bool) -> Option<Judged> {
    let records = sample.records.as_ref()?;
    let judged = with_the_titles_side(lists, |title| {
        let mut judge = Judge::new(records, sample, lists, title, watching);
        judge.all(set);
        Ok(judge.out)
    });
    Some(judged.unwrap_or_else(|why| Judged { wrong: vec![format!("nothing could be compared: {why}")], ..Judged::default() }))
}

impl Judge<'_> {
    fn open(&mut self, kind: &'static str, times: usize) {
        if times != 0 {
            *self.out.open.entry(self.part).or_default().entry(kind).or_default() += times;
        }
    }

    fn open_at(&mut self, place: &str, kind: &'static str) {
        self.open(kind, 1);
        self.out.open_at.insert((place.to_owned(), kind));
    }

    fn compared(&mut self, kind: &'static str, times: usize) {
        if times != 0 {
            *self.out.compared.entry(self.part).or_default().entry(kind).or_default() += times;
        }
    }

    fn wrong(&mut self, place: &str, games: impl std::fmt::Display, ours: impl std::fmt::Display) {
        self.out.wrong.push(format!("{place}: the game has {games}, the title's side {ours}"));
    }

    fn equal(&mut self, kind: &'static str, place: &str, games: u64, ours: u64) {
        self.compared(kind, 1);
        if games != ours {
            self.wrong(place, format_args!("{games:#x}"), format_args!("{ours:#x}"));
        }
    }

    fn sent(&self, at: u8) -> u64 {
        self.records.push[usize::from(at)].into()
    }

    fn sent_address(&self, at: u8) -> u64 {
        self.sent(at + 1) << 32 | self.sent(at)
    }

    fn all(&mut self, set: Option<&RecordsSet>) {
        if self.records.revision != INTERFACE_REVISION {
            return self.wrong("the recording", format_args!("revision {} of the interface", self.records.revision), format_args!("{INTERFACE_REVISION}, so its words cannot be read"));
        }
        if self.records.push.len() != usize::from(PUSH_WORDS) {
            return self.wrong("the push data", format_args!("{} words", self.records.push.len()), PUSH_WORDS);
        }
        let plans = self.plans(set);
        let Some(roots) = plans.first().map(|plan| plan.roots.clone()) else { return };
        self.plans.clone_from(&plans);
        self.out.without_tables = self.records.tables.is_empty() && roots.iter().any(|root| root.kind == RootKind::Table);
        self.part = Part::Words;
        self.head();
        self.ends(&plans, &roots);
        for root in &roots {
            self.root(root);
        }
        for plan in &plans {
            for word in &plan.words {
                self.word(plan.side, word);
            }
        }
        self.part = Part::Records;
        self.reads_of(set);
        self.tables();
        self.in_memory(&plans);
        self.picks();
        self.part = Part::Slots;
        self.slots_as_a_whole();
    }

    /// The push plans of the game's modules. Of a module the replay runs too, the plan must be the replay's.
    fn plans(&mut self, set: Option<&RecordsSet>) -> Vec<StagePlan> {
        let mut plans = Vec::new();
        for role in self.lists.stages.iter().map(|s| s.role) {
            let place = format!("the push plan of {role:?}");
            let Some(module) = self.records.modules.iter().find(|m| m.stage == role_proto(role) as i32) else {
                self.wrong(&place, "none: the recording names no module of the stage", "one");
                continue;
            };
            if module.push_plan_sha256[..] != content_hash(&module.push_plan)[..] {
                self.wrong(&place, "bytes of another hash than it says", "one plan");
            }
            let plan = StagePlan::decode(&module.push_plan).filter(|plan| side_of(role) == Some(plan.side));
            let Some(plan) = plan else {
                self.wrong(&place, "bytes that are no plan of this stage", "a plan");
                continue;
            };
            match set.and_then(|set| set.stages.iter().find(|s| s.role == role)) {
                None => self.open("modules (this replay's are of the lists)", 1),
                Some(_) if self.watching => {
                    self.out.modules.push(format!("module {role:?}: {WATCHED}"));
                    self.open(WATCHED, 1);
                }
                Some(ours) => {
                    let bytes: Vec<u8> = ours.spirv_words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    let same = module.module_sha256[..] == content_hash(&bytes)[..];
                    let what = match (same, module.replaced) {
                        (true, _) => "the game's",
                        (false, true) => "the title's own; the game ran one of our replacements",
                        (false, false) => "ANOTHER than the game ran: the line SWITCHES says which of the compiler's switches differs; where none does, another compiler made it, or an option no recording holds",
                    };
                    self.out.modules.push(format!("module {role:?}: {what}"));
                    if !same {
                        self.open("modules", 1);
                    } else {
                        self.compared("push plans", 1);
                        if plan != ours.plan {
                            self.wrong(&place, format_args!("{plan:?}"), format_args!("{:?}", ours.plan));
                        }
                    }
                }
            }
            plans.push(plan);
        }
        if let [first, pixel] = &plans[..]
            && first.roots != pixel.roots
        {
            self.wrong("the root parameters", format_args!("{:?} in the first stage", first.roots), format_args!("{:?} in the other", pixel.roots));
        }
        plans
    }

    fn head(&mut self) {
        if !head_is_card_address(&self.records.push) {
            let host = self.sent_address(HOST_BLOCK_AT);
            self.wrong("words 0 and 1", format_args!("{host:#x}"), "the card address of the host's block");
        }
        self.open("address of the host's block", 1);
        self.equal("host words", "word 3", self.sent(3), 0);
        match self.title.quad_mask() {
            Ok(Some(_)) => self.equal("host words", "word 2, the quad mask", self.sent(QUAD_MASK_AT), self.sample.quad_bits.into()),
            Ok(None) => self.open("quad mask no stage reads", 1),
            Err(why) => self.wrong("word 2, the quad mask", format_args!("{:#x}", self.sent(QUAD_MASK_AT)), why),
        }
    }

    fn ends(&mut self, plans: &[StagePlan], roots: &[RootWord]) {
        let (mut first, mut pixel) = (roots.last().map_or(ROOTS_AT, |r| r.at + r.kind.words()), PUSH_WORDS);
        for plan in plans {
            for word in plan.words.iter().filter(|w| w.what.kind().words() != 0) {
                match plan.side {
                    Side::Pixel => pixel = pixel.min(word.at),
                    Side::First | Side::Compute => first = first.max(word.at + word.what.kind().words()),
                }
            }
        }
        self.equal("stages' ends", "the first stage's end", self.records.first_end.into(), first.into());
        self.equal("stages' ends", "the pixel stage's begin", self.records.pixel_start.into(), pixel.into());
    }

    fn root(&mut self, root: &RootWord) {
        let RootWord { slot, kind, at } = *root;
        let place = format!("word {at} (root parameter {slot}, {kind:?})");
        let Some(set) = self.records.roots.iter().find(|r| r.slot == u32::from(slot)) else {
            return self.wrong(&place, "nothing recorded of the parameter", "one");
        };
        let unset = set.kind == RootParameterKind::Unset as i32;
        let expected = match kind {
            RootKind::Table => RootParameterKind::Table,
            RootKind::View => RootParameterKind::View,
            RootKind::Constants(_) => RootParameterKind::Constants,
        };
        if !unset && set.kind != expected as i32 {
            return self.wrong(&place, format_args!("a parameter of kind {}", set.kind), format_args!("{expected:?}"));
        }
        let title = if unset { 0 } else { set.title_address };
        match kind {
            RootKind::Table => self.table(slot, &place, self.sent(at), title),
            RootKind::View if title < NULL_PAGE => self.equal("root views", &place, self.sent_address(at), ZEROS.at + self.k),
            RootKind::View => {
                self.address("root views", &place, self.sent_address(at), title);
                match self.title.root_view(slot) {
                    Ok(Some(Place::Buffer { idx, at })) if self.lists.buffers[idx].title_gpu_va != 0 => {
                        self.equal("root views the replay binds", &format!("{place}, as captured"), title, self.lists.buffers[idx].title_gpu_va + at);
                    }
                    Ok(_) => self.open_at(&place, "root views no captured memory is of"),
                    Err(why) => self.wrong(&place, format_args!("{title:#x}"), why),
                }
            }
            RootKind::Constants(words) => {
                if !unset && set.constants.len() != usize::from(words) {
                    return self.wrong(&place, format_args!("{} constants recorded", set.constants.len()), words);
                }
                for dword in 0..words {
                    let value = set.constants.get(usize::from(dword)).filter(|_| !unset).copied().unwrap_or(0);
                    self.equal("root constants", &format!("word {} (constant {dword} of root parameter {slot})", at + dword), self.sent(at + dword), value.into());
                }
            }
        }
    }

    /// The layer keeps the persistent tables, which lie in the title's view pool, in rooms of its own and binds those. Any other table is the title's, or named as the bind's own.
    fn table(&mut self, slot: u8, place: &str, games: u64, title: u64) {
        if !self.records.tables.is_empty() {
            return self.named_table(slot, place, games, title);
        }
        let own = self.records.own_tables.contains(&u32::from(slot));
        let in_a_room = LAYERS_ROOMS.holds(games, VIEW_BYTES) && games.is_multiple_of(VIEW_BYTES);
        if title == 0 && !own {
            self.equal("tables", place, games, NULL_TABLE.at);
        } else if own && games != title && games.is_multiple_of(VIEW_BYTES) && games >= NULL_PAGE || in_a_room && HELD.holds(title, 1) {
            // What counts is the records there, and the recording has none of them.
            self.open_at(place, "tables in a room of the layer's");
            self.out.unread.push(format!("{place} is a copy at {games:#x} of the title's table at {title:#x}, whose records the recording does not hold"));
        } else {
            self.equal("tables", place, games, title);
        }
    }

    /// Whether `games` may be a copy of the title memory at `title`: the graphics heap has none, and none lies among the title's own addresses or next to the memory itself.
    fn may_be_a_copy(&self, games: u64, title: u64) -> bool {
        let titles = |at: u64| at < NULL_PAGE || ROOM.holds(at, 1) || WINDOWS.iter().any(|(_, window)| window.holds(at, 1));
        !ROOM.holds(title, 1) && games.abs_diff(title + self.k) >= NEAR && !titles(games) && !titles(games.wrapping_sub(self.k)) && (self.k != 0 || games < ADDRESS_END)
    }

    /// Whether `games` may be the layer's copy of constants at `title` that are shorter than the shader reads.
    fn is_padded(&self, games: u64, title: u64) -> bool {
        LAYERS_ROOMS.holds(games, 1) || games != title + self.k && self.may_be_a_copy(games, 0)
    }

    fn address(&mut self, kind: &'static str, place: &str, games: u64, title: u64) {
        if title == 0 {
            self.open_at(place, "addresses of memory whose title address is not recorded");
        } else if games != title + self.k && self.may_be_a_copy(games, title) {
            self.open_at(place, "addresses in a copy of the layer's");
        } else {
            self.equal(kind, place, games, title + self.k);
        }
    }

    /// What the title has at `entry` of table `slot`, or at a place of the view heap, by its binding.
    fn bound(&self, slot: Option<u8>, entry: u32) -> Option<&v1::BoundResourceInput> {
        self.sample.bindings.iter().find(|b| {
            let source = BindingSourceKind::try_from(b.source).unwrap_or(BindingSourceKind::Unspecified);
            let here = match slot {
                Some(slot) => is_table(source) && b.root_slot == u32::from(slot),
                None => source == BindingSourceKind::ResourceHeap && b.resource_kind != ResourceKind::Sampler as i32,
            };
            here && b.table_slot_offset == entry
        })
    }

    /// A slot word: its start, and that no other view goes by its number.
    fn slot(&mut self, place: &str, entry: Option<(u8, u32)>, word: u64, view: View, bound: Option<(u64, u32)>) {
        let (number, start) = (word as u32 & SLOT_MASK, word >> START_SHIFT);
        let (title, format) = bound.unwrap_or_default();
        let shown = match view {
            View::Null => return self.equal("slots", place, word, 0),
            View::Memory { title, bytes, .. } => Shown::Memory { title, bytes },
            View::Image { .. } => Shown::Image { title },
        };
        if !(FIRST_VIEW_SLOT..FINAL_VIEW_SLOTS).contains(&number) {
            return self.wrong(place, format_args!("slot {number}, which no view gets"), format_args!("{shown:x?}"));
        }
        match shown {
            Shown::Image { .. } => self.equal("starts", &format!("{place}, start"), start, 0),
            Shown::Memory { title: 0, .. } => self.open_at(place, "starts of memory whose title address is not recorded"),
            Shown::Memory { title, .. } if start != u64::from(start_in_descriptor(title)) && !ROOM.holds(title, 1) && start < 16 => self.open_at(place, "starts in a copy of the layer's"),
            Shown::Memory { title, .. } => self.equal("starts", &format!("{place}, start"), start, start_in_descriptor(title).into()),
        }
        let typed = matches!(view, View::Memory { .. }) && !matches!(format, 0 | DXGI_R32_TYPELESS);
        // Of memory 0 stands for no format, of an image for one nobody recorded.
        let format = bound.map(|(_, format)| if format == DXGI_R32_TYPELESS { 0 } else { format }).filter(|&format| format != 0 || matches!(shown, Shown::Memory { .. }));
        let says = (title_of(shown), format);
        let mut seen = Seen { by: place.to_owned(), entry, says, known: None };
        let Some(named) = self.slots.get_mut(&number) else {
            self.slots.insert(number, Named { shown, typed, seen: vec![seen] });
            return;
        };
        named.typed |= typed;
        if !named.shown.may_be(shown) {
            let other = format!("{shown:x?}, and {} names the same slot for {:x?}", named.seen[0].by, named.shown);
            named.seen.push(seen);
            return self.wrong(place, format_args!("slot {number:#x}"), other);
        }
        if says.0 != 0 && says.1.is_some() {
            for other in named.seen.iter_mut().filter(|other| other.says == says) {
                other.known.get_or_insert(BY_VIEW);
                seen.known = Some(BY_VIEW);
            }
        }
        named.seen.push(seen);
    }

    /// The push word of `entry` and its record name slot `number` alike, whatever else is known of the view.
    fn slot_attested(&mut self, number: u32, entry: (u8, u32)) {
        for seen in self.slots.get_mut(&number).into_iter().flat_map(|named| &mut named.seen).filter(|seen| seen.entry == Some(entry)) {
            seen.known.get_or_insert(BY_RECORD);
        }
    }

    fn slots_as_a_whole(&mut self) {
        let slots = std::mem::take(&mut self.slots);
        for (number, named) in &slots {
            for seen in &named.seen {
                match seen.known {
                    Some(kind) => self.compared(kind, 1),
                    None if named.seen.len() == 1 => self.open_at(&seen.by, "slot numbers no second place names"),
                    None => self.open_at(&seen.by, NAMED_BLINDLY),
                }
            }
            let by = &named.seen[0].by;
            // A typed view has two slots, the even one its own.
            if named.typed && number % 2 != 0 {
                self.wrong(by, format_args!("the odd slot {number:#x}"), "a typed view, whose slot is even");
            }
            if let Some(next) = slots.get(&(number + 1)).filter(|_| named.typed) {
                self.wrong(&next.seen[0].by, format_args!("slot {:#x}", number + 1), format_args!("a view of its own, and the slot belongs to the typed view of {by}"));
            }
        }
    }

    fn word(&mut self, side: Side, word: &PlanWord) {
        let PlanWord { slot, entry, what, at } = *word;
        let place = match what {
            What::Check { .. } => format!("{side:?}, entry {entry} of table {slot}, {what:?}"),
            _ => format!("word {at} ({side:?}, entry {entry} of table {slot}, {what:?})"),
        };
        let view = match self.title.entry(side, slot, entry.into()) {
            Ok(view) => view,
            Err(NoForm::NotCaptured { .. }) => return self.open_at(&place, "words of entries the recording says nothing of"),
            Err(why) => return self.wrong(&place, "a word", why),
        };
        let mut said = None;
        match (what, view) {
            (What::Slot, _) => {
                let bound = self.bound(Some(slot), entry.into()).map(|b| (b.title_gpu_va, b.dxgi_format));
                self.slot(&place, Some((slot, entry.into())), self.sent(at), view, bound);
                said = Some(self.sent(at));
            }
            (What::Constant { end }, View::Memory { title, bytes, .. }) => {
                let games = self.sent_address(at);
                if bytes >= u64::from(end) {
                    self.compared("ends of constants", 1);
                    self.address("addresses of constants", &place, games, title);
                    said = Some(games);
                } else if self.is_padded(games, title) {
                    self.open_at(&place, tables::PADDED);
                } else {
                    self.wrong(&place, format_args!("{games:#x}"), format_args!("{bytes} bytes at {title:#x}, of which the shader reads {end}: a copy with zeros behind"));
                }
            }
            (What::Constant { .. }, View::Null | View::Image { .. }) => self.equal("addresses of constants", &place, self.sent_address(at), ZEROS.at + self.k),
            (What::Records, View::Memory { bytes, stride, .. }) => self.equal("counts", &place, self.sent(at), bytes / u64::from(stride.max(1))),
            (What::Records, View::Null | View::Image { .. }) => self.equal("counts", &place, self.sent(at), 0),
            (What::TitleAddress, View::Memory { title: 0, .. }) => self.open_at(&place, "addresses of memory whose title address is not recorded"),
            (What::TitleAddress, View::Memory { title, .. }) => self.equal("title addresses", &place, self.sent_address(at), title),
            (What::CardAddress, View::Memory { title, .. }) => self.address("card addresses", &place, self.sent_address(at), title),
            (What::TitleAddress | What::CardAddress, View::Null | View::Image { .. }) => self.equal("card addresses", &place, self.sent_address(at), 0),
            (What::Check { end }, View::Memory { bytes, .. }) => {
                self.compared("ends of constants", 1);
                if bytes < u64::from(end) && !self.has_a_table_of_its_own(slot) {
                    self.wrong(&place, "the title's table", format_args!("a view of {bytes} bytes there, so a table of the bind's own"));
                }
            }
            (What::Check { .. }, View::Null | View::Image { .. }) => self.open_at(&place, "ends of constants the title left empty"),
        }
        let Some(said) = said else { return };
        match self.entries.get(&(slot, entry, what.kind())) {
            Some((before, by)) => {
                let (before, by) = (*before, by.clone());
                self.equal("words two stages share", &format!("{place}, as {by}"), said, before);
            }
            None => drop(self.entries.insert((slot, entry, what.kind()), (said, place))),
        }
    }

    /// What is captured of tables the shaders read in memory, and stands in no record of the recording.
    fn in_memory(&mut self, plans: &[StagePlan]) {
        let read = |slot: u8| plans.iter().any(|p| p.persistent == Some(slot) || p.words.iter().any(|w| w.slot == slot && w.what.kind() == Kind::Check));
        let entries: BTreeSet<(u8, u32)> = self.lists.guest.views.keys().filter(|p| is_table(p.source) && read(p.root_slot)).map(|p| (p.root_slot, p.offset)).collect();
        self.not_recorded_in_tables(&entries);
        self.open("samplers", self.lists.guest.samplers.len());
        self.open(tables::STRIDE_UNKNOWN, self.lists.guest.strides_not_recorded.len());
    }

    fn picks(&mut self) {
        let views = self.title.picks();
        for picked in &self.records.picked {
            let at = picked.place;
            let place = format!("place {at} of the view heap");
            let Ok(words) = <[u32; 8]>::try_from(picked.words.as_slice()) else {
                self.wrong(&place, format_args!("{} words", picked.words.len()), 8);
                continue;
            };
            let named_empty = self.records.nulls.iter().any(|n| (n.source, n.entry) == (BindingSourceKind::ResourceHeap as i32, at));
            // The title has a view there, and the draw found null: its record may say so by slot 0.
            let found_null = self.sample.null_heap_slots.contains(&at);
            let view = match views.get(&at) {
                Some(View::Memory { .. } | View::Image { .. }) if found_null => {
                    self.wrong(&place, "a view captured", "null, by name: the draw found no view there");
                    continue;
                }
                Some(View::Null) | None if named_empty || found_null => View::Null,
                Some(view) => *view,
                None => {
                    self.wrong(&place, format_args!("{:x?}", unpack(words)), "nothing: the recording neither holds the view nor names the place empty");
                    continue;
                }
            };
            let bound = self.bound(None, at).map(|b| (b.title_gpu_va, b.dxgi_format));
            self.record(&place, words, view, bound, Found::Picked { null: found_null });
        }
        let held: BTreeSet<u32> = self.records.picked.iter().map(|p| p.place).collect();
        self.open("views of the heap without their record", views.keys().filter(|at| !held.contains(at)).count());
        self.open("places the draw found null without their record", self.sample.null_heap_slots.iter().filter(|at| !held.contains(at)).count());
        // Counted by the probe, whatever became of them since.
        let touched = self.sample.touched_heap_slots.unwrap_or(0) as usize;
        self.open("places the draw touched without their record", touched.saturating_sub(held.len()));
        self.open("places the draw touched of which the recording says nothing", touched.saturating_sub(known_heap_places(self.sample).len()));
    }

    fn record(&mut self, place: &str, words: [u32; 8], view: View, bound: Option<(u64, u32)>, found: Found) {
        let slot_word = u64::from(words[vesuvite_gpu_abi::view_record::WORD_SLOT]);
        let kinds = found.kinds();
        self.compared(kinds.kind, 1);
        match (unpack(words), view) {
            // The recording says of an empty place that it is one, not which view's key it has.
            (Ok((Content::Null, _)), View::Null) => self.open_at(place, "keys"),
            // A shader reads the slot and any other word of a place without looking for the tag, so an empty place is zeros throughout.
            (Err(Misread::NoTag), View::Null) if words == [0; 8] => {}
            // An image nobody could show: its slot is the null one.
            (Ok((Content::Numbered { slot: NULL_SLOT, .. }, _)), View::Null) if found.null() => {}
            (_, View::Null) if !found.is_read() => self.open_at(place, tables::LEFTOVERS),
            (Err(Misread::NoTag), View::Null) => self.wrong(place, format_args!("{words:x?} without a tag"), "an empty place, all of whose words are 0"),
            (Ok((Content::Numbered { number, slot }, key)), View::Image { .. }) => {
                self.record_slot(place, slot_word, view, bound, found);
                match self.numbers.insert(number, (slot, key as u32)) {
                    Some(before) if before != (slot, key as u32) => self.wrong(place, format_args!("image {number} at slot {slot:#x}"), format_args!("the image of that number, which stands at slot {:#x} elsewhere", before.0)),
                    _ => self.open_at(place, "numbers of images"),
                }
                match bound {
                    // Such a key holds the title's address, or the place of a handle, in its low 40 bits.
                    Some((title, _)) if key >> (KEY_KIND + 1) == 1 && title != 0 => self.equal("keys", &format!("{place}, key"), key & low(40), title & low(40)),
                    _ => self.open_at(place, "keys"),
                }
            }
            (Ok((Content::Memory { slot: NULL_SLOT, size, stride, .. }, _)), View::Memory { bytes, stride: ours, .. }) if found.may_lack_a_place() => {
                self.open_at(place, tables::PLACELESS);
                self.record_stride(place, stride, ours, found);
                if found.reads(1 << WORD_SIZE) {
                    self.equal(kinds.bytes, &format!("{place}, bytes"), size, bytes);
                }
            }
            (Ok((Content::Memory { address, size, stride, slot }, key)), View::Memory { title, bytes, stride: ours, .. }) => {
                self.record_address(place, address, title, bytes, found);
                self.equal(kinds.bytes, &format!("{place}, bytes"), size, bytes);
                self.record_stride(place, stride, ours, found);
                if slot == UNMADE_SLOT && stride == CONSTANT_STRIDE && found.may_lack_a_slot() {
                    self.open_at(place, "slots nobody made for constants");
                } else {
                    self.record_slot(place, slot_word, view, bound, found);
                }
                if key >> KEY_KIND == KEY_CONSTANT && title != 0 {
                    self.equal("keys", &format!("{place}, key"), key & low(47), title);
                } else {
                    self.open_at(place, "keys");
                }
            }
            (record, view) => self.wrong(place, format_args!("{record:x?}"), format_args!("{view:x?}")),
        }
    }
}

const fn low(bits: u32) -> u64 {
    (1 << bits) - 1
}

#[cfg(test)]
#[path = "judge_tests.rs"]
mod tests;
