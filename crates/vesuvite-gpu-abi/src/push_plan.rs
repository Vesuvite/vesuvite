//! The push plan: which word of the 256 bytes of push data holds what, for one stage. The compiler makes it, the host fills it in.
//!
//! | Words | What |
//! |---|---|
//! | 0-3 | host block address, quad mask, 0 |
//! | from [`ROOTS_AT`] | the root words, in signature order |
//! | after them, upwards | plan words of the first stage |
//! | up to the last | plan words of the pixel stage |
//!
//! A stage's places follow from the stage and its root signature alone, never from its partner.

use std::collections::{BTreeMap, BTreeSet};

pub const PUSH_WORDS: u8 = 64;
pub const HOST_BLOCK_AT: u8 = 0;
/// Push data begins with a card address under both interfaces, and its bits from here up are 0. Shaders use them as a zero no compiler knows; the host checks each head it pushes ([`head_is_card_address`]).
pub const CARD_ADDRESS_BITS: u32 = 56;

/// Whether push data beginning with `words` has the zero bits shaders rely on.
pub fn head_is_card_address(words: &[u32]) -> bool {
    words.get(1).is_some_and(|upper| upper >> (CARD_ADDRESS_BITS - 32) == 0)
}
pub const QUAD_MASK_AT: u8 = 2;
pub const ROOTS_AT: u8 = 4;
/// Root words and the first stage's words end at or below this word, the pixel stage's begin at or above it. Compute has all of them.
pub const STAGE_SPLIT: u8 = 32;
/// Constants reach no further than this many bytes into their view.
pub const CONSTANT_END: u32 = 1 << 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Side {
    /// Vertex or mesh.
    First = 1,
    Pixel = 2,
    Compute = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RootKind {
    /// The low half of a table's address: 1 word.
    Table,
    /// A card address: 2 words.
    View,
    /// This many words, as the title set them.
    Constants(u8),
}

impl RootKind {
    pub const fn words(self) -> u8 {
        match self {
            Self::Table => 1,
            Self::View => 2,
            Self::Constants(words) => words,
        }
    }
}

/// A root parameter and its first word.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RootWord {
    pub slot: u8,
    pub kind: RootKind,
    pub at: u8,
}

impl RootWord {
    /// The place of the parameter's word `dword`, if it has as many.
    pub fn word(&self, dword: u32) -> Option<u8> {
        u8::try_from(dword).ok().filter(|&dword| dword < self.kind.words()).map(|dword| self.at + dword)
    }
}

/// [`What`] without its numbers: with slot and entry it names a word. The numbers are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Kind {
    Slot = 1,
    Constant = 2,
    Records = 3,
    TitleAddress = 4,
    CardAddress = 5,
    Check = 6,
}

impl Kind {
    pub const fn words(self) -> u8 {
        match self {
            Self::Slot | Self::Records => 1,
            Self::Constant | Self::TitleAddress | Self::CardAddress => 2,
            Self::Check => 0,
        }
    }
}

/// What the host takes from a table entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum What {
    /// The record's slot word.
    Slot,
    /// The card address of constants, of which the shader reads bytes below `end`.
    Constant { end: u32 },
    /// Number of records.
    Records,
    /// The title's address of the view.
    TitleAddress,
    /// Of a ray structure: its instance table.
    CardAddress,
    /// No word: constants the shader reads through a table in memory, below `end`.
    Check { end: u32 },
}

impl What {
    pub const fn kind(self) -> Kind {
        match self {
            Self::Slot => Kind::Slot,
            Self::Constant { .. } => Kind::Constant,
            Self::Records => Kind::Records,
            Self::TitleAddress => Kind::TitleAddress,
            Self::CardAddress => Kind::CardAddress,
            Self::Check { .. } => Kind::Check,
        }
    }

    pub const fn end(self) -> Option<u32> {
        match self {
            Self::Constant { end } | Self::Check { end } => Some(end),
            Self::Slot | Self::Records | Self::TitleAddress | Self::CardAddress => None,
        }
    }
}

/// What a shader asks of a literal table entry. One entry may be asked for several times.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Wanted {
    pub slot: u8,
    pub entry: u16,
    pub what: What,
}

/// A [`Wanted`] and its first word; `at` is 0 where it has none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PlanWord {
    pub slot: u8,
    pub entry: u16,
    pub what: What,
    pub at: u8,
}

type Key = (u8, u16, Kind);

impl PlanWord {
    const fn key(&self) -> Key {
        (self.slot, self.entry, self.what.kind())
    }
}

/// Zeros behind each piece of mesh memory on the card, in bytes. A read through a root view that ends within them meets memory, whatever the title's data
/// says; one that can end farther may leave everything the card has.
pub const ROOT_VIEW_TAIL: u64 = 36 << 20;

/// The plan of one stage. [`StagePlan::seal`] and [`StagePlan::decode`] return none that breaks a rule of [`StagePlan::check`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StagePlan {
    pub side: Side,
    /// Every root parameter with words, read or not.
    pub roots: Vec<RootWord>,
    pub words: Vec<PlanWord>,
    /// The root slot of the persistent table, if the stage reads it: in memory, record by record.
    pub persistent: Option<u8>,
    /// Entries of transient tables read in memory because their words did not fit.
    pub left_in_memory: u16,
    /// Reads through root views that can end more than [`ROOT_VIEW_TAIL`] behind the view's start. No other read by address is without a bound: constants
    /// end where the plan says, entries of tables are literal, and a pick is held inside the view heap before its record is read.
    pub far_root_reads: u16,
}

/// The rule a plan breaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanFault {
    /// Root parameters out of order, or one twice.
    RootOrder { slot: u8 },
    /// A root parameter that is not where the ones before it end.
    RootPlace { slot: u8, at: u8 },
    NoConstants { slot: u8 },
    /// A root parameter that ends past the push data.
    RootsTooLong { slot: u8 },
    /// Root words that end at `roots_end` and `words` plan words are more than the stage has.
    TooManyWords { side: Side, roots_end: usize, words: usize },
    /// Entries out of order, or one twice.
    WordOrder { slot: u8, entry: u16 },
    WordPlace { slot: u8, entry: u16, at: u8 },
    /// Constants that end at 0 or past [`CONSTANT_END`].
    End { slot: u8, entry: u16, end: u32 },
    /// An entry, or the persistent table, of a root parameter that is no table.
    NoTable { slot: u8 },
    /// A table with pushed words that is also read in memory.
    HalfInMemory { slot: u8 },
}

/// Why two stages make no pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinFault {
    NoStage,
    /// A stage in the other's place, or a pixel stage beside compute.
    WrongSide(Side),
    Plan(Side, PlanFault),
    /// The stages list different root parameters.
    Roots,
    /// The stages read different persistent tables.
    Persistent,
}

/// The places of `params`, the root parameters with words, in any order.
pub fn place_roots(params: impl IntoIterator<Item = (u8, RootKind)>) -> Result<Vec<RootWord>, PlanFault> {
    let mut params: Vec<_> = params.into_iter().collect();
    params.sort_by_key(|&(slot, _)| slot);
    let mut at = usize::from(ROOTS_AT);
    let mut roots = Vec::with_capacity(params.len());
    for (slot, kind) in params {
        let first = u8::try_from(at).map_err(|_| PlanFault::RootsTooLong { slot })?;
        roots.push(RootWord { slot, kind, at: first });
        at += usize::from(kind.words());
    }
    check_roots(&roots)?;
    Ok(roots)
}

/// The tables whose entries stay in memory so that the rest of `wanted` fits: whole tables, the highest root slot first. Asked before anything is emitted.
pub fn tables_left_in_memory(side: Side, roots: &[RootWord], wanted: &[Wanted]) -> Result<Vec<u8>, PlanFault> {
    let roots_end = check_roots(roots)?;
    let mut tables: BTreeMap<u8, usize> = BTreeMap::new();
    for (slot, _, kind) in merge(wanted.iter().copied()).into_keys().filter(|(_, _, kind)| kind.words() != 0) {
        *tables.entry(slot).or_default() += usize::from(kind.words());
    }
    let mut left = Vec::new();
    loop {
        match first_word(side, roots_end, tables.values().sum()) {
            Ok(_) => return Ok(left),
            Err(fault) => left.push(tables.pop_last().ok_or(fault)?.0),
        }
    }
}

/// One of each key, with the largest end asked for.
fn merge(wanted: impl IntoIterator<Item = Wanted>) -> BTreeMap<Key, What> {
    let mut merged: BTreeMap<Key, What> = BTreeMap::new();
    for Wanted { slot, entry, what } in wanted {
        let kept = merged.entry((slot, entry, what.kind())).or_insert(what);
        if what.end() > kept.end() {
            *kept = what;
        }
    }
    merged
}

/// Proves the order and places of `roots` and returns the word after them.
fn check_roots(roots: &[RootWord]) -> Result<usize, PlanFault> {
    let mut end = usize::from(ROOTS_AT);
    let mut before = None;
    for &RootWord { slot, kind, at } in roots {
        if before.is_some_and(|before| before >= slot) {
            return Err(PlanFault::RootOrder { slot });
        }
        if kind == RootKind::Constants(0) {
            return Err(PlanFault::NoConstants { slot });
        }
        if usize::from(at) != end {
            return Err(PlanFault::RootPlace { slot, at });
        }
        end += usize::from(kind.words());
        if end > usize::from(PUSH_WORDS) {
            return Err(PlanFault::RootsTooLong { slot });
        }
        before = Some(slot);
    }
    Ok(end)
}

/// The first of `words` plan words, if they and the root words fit.
fn first_word(side: Side, roots_end: usize, words: usize) -> Result<usize, PlanFault> {
    let (split, all) = (usize::from(STAGE_SPLIT), usize::from(PUSH_WORDS));
    let fits = match side {
        Side::First => roots_end + words <= split,
        Side::Pixel => roots_end <= split && words <= all - split,
        Side::Compute => roots_end + words <= all,
    };
    if !fits {
        return Err(PlanFault::TooManyWords { side, roots_end, words });
    }
    Ok(if side == Side::Pixel { all - words } else { roots_end })
}

fn count(words: &[PlanWord]) -> usize {
    words.iter().map(|word| usize::from(word.what.kind().words())).sum()
}

/// Where each word of a plan lies, the first at `first`; 0 for one without a word.
fn places(words: &[PlanWord], first: usize) -> impl Iterator<Item = usize> {
    words.iter().scan(first, |next, word| {
        let len = usize::from(word.what.kind().words());
        let at = if len == 0 { 0 } else { *next };
        *next += len;
        Some(at)
    })
}

impl StagePlan {
    /// The plan of `wanted`. `left_in_memory` counts the entries of [`tables_left_in_memory`], of which `wanted` holds only checks.
    pub fn seal(side: Side, roots: Vec<RootWord>, wanted: Vec<Wanted>, persistent: Option<u8>, left_in_memory: u16) -> Result<Self, PlanFault> {
        let mut words: Vec<PlanWord> =
            merge(wanted).into_iter().map(|((slot, entry, _), what)| PlanWord { slot, entry, what, at: 0 }).collect();
        let first = first_word(side, check_roots(&roots)?, count(&words))?;
        let at: Vec<usize> = places(&words, first).collect();
        for (word, at) in words.iter_mut().zip(at) {
            word.at = at as u8;
        }
        let plan = Self { side, roots, words, persistent, left_in_memory, far_root_reads: 0 };
        plan.check()?;
        Ok(plan)
    }

    /// Proves every rule: order, places, the stage's limit, ends, and that each table is pushed or read in memory, not both.
    pub fn check(&self) -> Result<(), PlanFault> {
        let first = first_word(self.side, check_roots(&self.roots)?, count(&self.words))?;
        let tables: BTreeSet<u8> = self.roots.iter().filter(|root| root.kind == RootKind::Table).map(|root| root.slot).collect();
        let mut in_memory: BTreeSet<u8> = BTreeSet::new();
        if let Some(slot) = self.persistent {
            if !tables.contains(&slot) {
                return Err(PlanFault::NoTable { slot });
            }
            in_memory.insert(slot);
        }
        in_memory.extend(self.words.iter().filter(|word| word.what.kind() == Kind::Check).map(|word| word.slot));
        let mut before = None;
        for (word, place) in self.words.iter().zip(places(&self.words, first)) {
            let PlanWord { slot, entry, what, at } = *word;
            if before.is_some_and(|before| before >= word.key()) {
                return Err(PlanFault::WordOrder { slot, entry });
            }
            before = Some(word.key());
            if !tables.contains(&slot) {
                return Err(PlanFault::NoTable { slot });
            }
            if let Some(end) = what.end().filter(|end| !(1..=CONSTANT_END).contains(end)) {
                return Err(PlanFault::End { slot, entry, end });
            }
            if what.kind() != Kind::Check && in_memory.contains(&slot) {
                return Err(PlanFault::HalfInMemory { slot });
            }
            if usize::from(at) != place {
                return Err(PlanFault::WordPlace { slot, entry, at });
            }
        }
        Ok(())
    }

    /// The first word of what `kind` says of an entry; `None` if the plan has no such word.
    pub fn place(&self, slot: u8, entry: u16, kind: Kind) -> Option<u8> {
        let found = self.words.binary_search_by_key(&(slot, entry, kind), PlanWord::key).ok()?;
        (kind.words() != 0).then_some(self.words[found].at)
    }

    /// The root parameter `slot`.
    pub fn root(&self, slot: u8) -> Option<&RootWord> {
        self.roots.binary_search_by_key(&slot, |root| root.slot).ok().map(|found| &self.roots[found])
    }

    /// Appends the plan as bytes. The key of what holds them must carry [`crate::interface::INTERFACE_REVISION`].
    pub fn encode(&self, out: &mut Vec<u8>) {
        out.extend([self.side as u8, u8::from(self.persistent.is_some()), self.persistent.unwrap_or(0)]);
        out.extend(self.left_in_memory.to_le_bytes());
        out.extend(self.far_root_reads.to_le_bytes());
        out.extend((self.roots.len() as u32).to_le_bytes());
        out.extend((self.words.len() as u32).to_le_bytes());
        for &RootWord { slot, kind, at } in &self.roots {
            let code = match kind {
                RootKind::Table => 1,
                RootKind::View => 2,
                RootKind::Constants(_) => 3,
            };
            out.extend([slot, code, kind.words(), at]);
        }
        for &PlanWord { slot, entry, what, at } in &self.words {
            out.extend([slot, what.kind() as u8, at]);
            out.extend(entry.to_le_bytes());
            out.extend(what.end().unwrap_or(0).to_le_bytes());
        }
    }

    /// The plan [`StagePlan::encode`] wrote, checked; `None` for any other bytes.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut rest = bytes;
        let [side, reads, persistent] = take(&mut rest)?;
        let left_in_memory = u16::from_le_bytes(take(&mut rest)?);
        let far_root_reads = u16::from_le_bytes(take(&mut rest)?);
        let roots = u32::from_le_bytes(take(&mut rest)?) as usize;
        let words = u32::from_le_bytes(take(&mut rest)?) as usize;
        if rest.len() != roots.checked_mul(ROOT_BYTES)?.checked_add(words.checked_mul(WORD_BYTES)?)? {
            return None;
        }
        let plan = Self {
            side: match side {
                1 => Side::First,
                2 => Side::Pixel,
                3 => Side::Compute,
                _ => return None,
            },
            persistent: match (reads, persistent) {
                (0, 0) => None,
                (1, slot) => Some(slot),
                _ => return None,
            },
            left_in_memory,
            far_root_reads,
            roots: (0..roots).map(|_| decode_root(take(&mut rest)?)).collect::<Option<_>>()?,
            words: (0..words).map(|_| decode_word(take(&mut rest)?)).collect::<Option<_>>()?,
        };
        plan.check().ok()?;
        Some(plan)
    }
}

const ROOT_BYTES: usize = 4;
const WORD_BYTES: usize = 9;

fn take<const N: usize>(rest: &mut &[u8]) -> Option<[u8; N]> {
    let (&head, tail) = rest.split_first_chunk()?;
    *rest = tail;
    Some(head)
}

fn decode_root([slot, kind, words, at]: [u8; ROOT_BYTES]) -> Option<RootWord> {
    let kind = match (kind, words) {
        (1, 1) => RootKind::Table,
        (2, 2) => RootKind::View,
        (3, words) => RootKind::Constants(words),
        _ => return None,
    };
    Some(RootWord { slot, kind, at })
}

fn decode_word(bytes: [u8; WORD_BYTES]) -> Option<PlanWord> {
    let [slot, kind, at, entry @ .., e0, e1, e2, e3] = bytes;
    let what = match (kind, u32::from_le_bytes([e0, e1, e2, e3])) {
        (1, 0) => What::Slot,
        (2, end) => What::Constant { end },
        (3, 0) => What::Records,
        (4, 0) => What::TitleAddress,
        (5, 0) => What::CardAddress,
        (6, end) => What::Check { end },
        _ => return None,
    };
    Some(PlanWord { slot, entry: u16::from_le_bytes(entry), what, at })
}

/// The plans of a pipeline's stages. Compute stands in `first`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PushPlan {
    pub first: Option<StagePlan>,
    pub pixel: Option<StagePlan>,
}

impl PushPlan {
    /// The stages as they are, if they fit one push range. A fault is a bug of the compiler or of a cache, never repaired.
    pub fn join(first: Option<StagePlan>, pixel: Option<StagePlan>) -> Result<Self, JoinFault> {
        if first.is_none() && pixel.is_none() {
            return Err(JoinFault::NoStage);
        }
        for plan in first.iter().chain(&pixel) {
            plan.check().map_err(|fault| JoinFault::Plan(plan.side, fault))?;
        }
        if let Some(first) = first.as_ref().filter(|first| first.side == Side::Pixel || pixel.is_some() && first.side != Side::First) {
            return Err(JoinFault::WrongSide(first.side));
        }
        if let Some(pixel) = pixel.as_ref().filter(|pixel| pixel.side != Side::Pixel) {
            return Err(JoinFault::WrongSide(pixel.side));
        }
        if let (Some(first), Some(pixel)) = (&first, &pixel) {
            if first.roots != pixel.roots {
                return Err(JoinFault::Roots);
            }
            if first.persistent.zip(pixel.persistent).is_some_and(|(a, b)| a != b) {
                return Err(JoinFault::Persistent);
            }
        }
        Ok(Self { first, pixel })
    }
}

#[cfg(test)]
#[path = "push_plan_tests.rs"]
mod tests;
