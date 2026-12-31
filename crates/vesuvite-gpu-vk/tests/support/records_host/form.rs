//! What each record and each word of push data says for one case, by its stages' push plans.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use vesuvite_gpu_abi::interface::VIEW_HEAP_PLACES;
use vesuvite_gpu_abi::push_plan::{CONSTANT_END, JoinFault, PUSH_WORDS, PlanWord, PushPlan, QUAD_MASK_AT, ROOTS_AT, RootKind, RootWord, Side, StagePlan, What};

use super::addresses;

/// Card memory whose address is known only once the case is on the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Zeros,
    /// Byte `at` of the case's buffer `idx`.
    Buffer { idx: usize, at: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    Null,
    Memory { place: Place, title: u64, bytes: u64, stride: u32, slot: u32 },
    Image { slot: u32 },
}

/// What one word of push data says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Word {
    Plain(u32),
    /// The slot word of the view's record.
    Slot(View),
    Low(Place),
    High(Place),
    /// The address of the root parameter's table.
    Table(u8),
}

/// A case's records and push data, with every address still a [`Place`].
#[derive(Clone, Debug, PartialEq)]
pub struct RecordsForm {
    pub push: BTreeMap<u8, Word>,
    pub first: Range<u8>,
    pub pixel: Range<u8>,
    /// Every table by root slot, entry by entry.
    pub tables: BTreeMap<u8, Vec<View>>,
    /// The view heap's places the case has something at.
    pub picks: BTreeMap<u32, View>,
    /// Buffers read through a root view, whose reads nothing bounds: zeros follow their last byte.
    pub open_ended: BTreeSet<usize>,
    /// The stages' push plans.
    pub plans: PushPlan,
    /// What the modules were translated with; only a card of the same takes them.
    pub k_high: u32,
    /// Whether a stage can read through a root view: its offsets may come from anything the shader reads, and nothing bounds them.
    pub has_root_views: bool,
    /// Constants whose view ends before the shader's last read, given a copy with zeros behind it.
    pub padded: usize,
}

impl RecordsForm {
    pub fn plan(&self, side: Side) -> Option<&StagePlan> {
        self.plans.first.iter().chain(&self.plans.pixel).find(|p| p.side == side)
    }
}

/// Why a case has no records form.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NoForm {
    #[error("stages: {0}")]
    Stages(String),
    #[error("the stages' plans do not join: {0:?}")]
    Join(JoinFault),
    #[error("{side:?} wants entry {entry} of table {slot}, of which the case says nothing")]
    NotCaptured { side: Side, slot: u8, entry: u32 },
    #[error("the case holds two different views at entry {entry} of table {slot}, which one table in memory cannot show")]
    TwoViews { slot: u8, entry: u32 },
    #[error("the stages captured different values of root parameter {slot}")]
    TwoRoots { slot: u8 },
    #[error("root parameter {slot} is a {kind:?} in the plan, and the case has {found}")]
    RootKind { slot: u8, kind: RootKind, found: &'static str },
    #[error("entry {entry} of table {slot} is asked for its title address, which the case lacks")]
    NoTitleAddress { slot: u8, entry: u16 },
    #[error("entry {entry} of table {slot} needs a padded copy, and the work writes the buffer it shows")]
    ShortOfWritten { slot: u8, entry: u16 },
    #[error("place {0} lies outside the view heap")]
    OutsideHeap(u32),
    #[error("{stage} reads push word {word}, of which neither plan nor case says anything")]
    UnknownWord { stage: String, word: u32 },
    #[error("address: {0}")]
    Address(String),
    #[error("{0}")]
    Title(String),
}

/// The bytes a record of constants says for a view of `bytes`, as the game cuts it (`constant_bytes`, vesuvite-gpu/src/descriptor/host/linux/buffer_views.rs): at most 64 KiB, and whole 16 bytes.
pub fn constant_bytes(bytes: u64) -> u64 {
    bytes.min(CONSTANT_END.into()).next_multiple_of(16)
}

pub type No<T> = Result<T, NoForm>;

/// What the title bound for a case, by the title's own places.
pub trait Title {
    /// What a stage finds at an entry of a table. Constants have a stride of [`vesuvite_gpu_abi::CONSTANT_STRIDE`] and whole 16 bytes.
    fn entry(&self, side: Side, slot: u8, entry: u32) -> No<View>;
    /// The table at root `slot` as one stretch of memory. `read`: some stage reads it there, so one entry can show one view only.
    fn table(&self, slot: u8, read: bool) -> No<Vec<View>>;
    /// The view heap's places that hold something.
    fn picks(&self) -> BTreeMap<u32, View>;
    /// The first byte of a root view. `None`: not known, which only a stage that reads its words minds.
    fn root_view(&self, slot: u8) -> No<Option<Place>>;
    /// Root constants by their number in a parameter of `words`, as many as are known; one may be said twice, with one value.
    fn constants(&self, slot: u8, words: u8) -> No<Vec<(u32, u32)>>;
    fn quad_mask(&self) -> No<Option<u32>>;
    /// The case's buffers so far: those [`fill`] adds are numbered from here on.
    fn buffers(&self) -> usize;
    /// `bytes` of a buffer from byte `at`, fewer where it ends; `None` where the work writes them, as a copy would then show old ones.
    fn unwritten(&self, idx: usize, at: u64, bytes: u64) -> Option<Vec<u8>>;
}

/// A buffer the form needs beside the case's: a view's bytes, then zeros to the shader's last read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Padded {
    pub slot: u8,
    pub entry: u16,
    pub bytes: Vec<u8>,
}

struct Maker<'a> {
    title: &'a dyn Title,
    form: RecordsForm,
    added: Vec<Padded>,
}

impl Maker<'_> {
    fn put(&mut self, at: u8, word: Word) {
        self.form.push.insert(at, word);
    }

    fn put_address(&mut self, at: u8, place: Place) {
        self.put(at, Word::Low(place));
        self.put(at + 1, Word::High(place));
    }

    fn put_u64(&mut self, at: u8, value: u64) {
        self.put(at, Word::Plain(value as u32));
        self.put(at + 1, Word::Plain((value >> 32) as u32));
    }

    /// The view's bytes, then zeros to `end`: what the console reads past a view with a size.
    fn padded(&mut self, word: &PlanWord, idx: usize, from: u64, bytes: u64, end: u32) -> No<Place> {
        let (slot, entry) = (word.slot, word.entry);
        let mut copy = self.title.unwritten(idx, from, bytes).ok_or(NoForm::ShortOfWritten { slot, entry })?;
        copy.resize(end.next_multiple_of(16) as usize, 0);
        self.form.padded += 1;
        self.added.push(Padded { slot, entry, bytes: copy });
        Ok(Place::Buffer { idx: self.title.buffers() + self.added.len() - 1, at: 0 })
    }

    /// Where the shader finds constants up to `end`, whatever the view is.
    fn constants(&mut self, word: &PlanWord, view: View, end: u32) -> No<Place> {
        match view {
            View::Null | View::Image { .. } => Ok(Place::Zeros),
            View::Memory { place, bytes, .. } if bytes >= u64::from(end) => Ok(place),
            View::Memory { place: Place::Buffer { idx, at }, bytes, .. } => self.padded(word, idx, at, bytes, end),
            View::Memory { place: Place::Zeros, .. } => Err(NoForm::Title("a view of the zeros".into())),
        }
    }

    fn plan_word(&mut self, word: &PlanWord, view: View) -> No<()> {
        let PlanWord { slot, entry, what, at } = *word;
        match what {
            What::Slot => self.put(at, Word::Slot(view)),
            What::Constant { end } => {
                let place = self.constants(word, view, end)?;
                self.put_address(at, place);
            }
            What::Records => {
                let records = match view {
                    View::Memory { bytes, stride, .. } => bytes / u64::from(stride.max(1)),
                    View::Null | View::Image { .. } => 0,
                };
                self.put(at, Word::Plain(records as u32));
            }
            What::TitleAddress => match view {
                View::Memory { title: 0, .. } => return Err(NoForm::NoTitleAddress { slot, entry }),
                View::Memory { title, .. } => self.put_u64(at, title),
                View::Null | View::Image { .. } => self.put_u64(at, 0),
            },
            What::CardAddress => match view {
                View::Memory { place, .. } => self.put_address(at, place),
                View::Null | View::Image { .. } => self.put_u64(at, 0),
            },
            // The table is this case's own, so the padded view stands in it.
            What::Check { end } => {
                let now = self.form.tables.get(&slot).and_then(|t| t.get(usize::from(entry))).copied();
                if let View::Memory { title, stride, slot: shown, .. } = view
                    && !matches!(now, Some(View::Memory { bytes, .. }) if bytes >= u64::from(end))
                {
                    let place = self.constants(word, view, end)?;
                    let table = self.form.tables.get_mut(&slot).expect("every table of the plan was made");
                    let Some(stands) = table.get_mut(usize::from(entry)) else {
                        return Err(NoForm::Title(format!("entry {entry} of table {slot} is not in the table")));
                    };
                    *stands = View::Memory { place, title, bytes: u64::from(end.next_multiple_of(16)), stride, slot: shown };
                }
            }
        }
        Ok(())
    }

    fn root(&mut self, root: &RootWord) -> No<()> {
        let RootWord { slot, kind, at } = *root;
        match kind {
            RootKind::Table => self.put(at, Word::Table(slot)),
            RootKind::View => {
                let Some(place) = self.title.root_view(slot)? else { return Ok(()) };
                if let Place::Buffer { idx, .. } = place {
                    self.form.open_ended.insert(idx);
                }
                self.put_address(at, place);
            }
            RootKind::Constants(words) => {
                for (dword, value) in self.title.constants(slot, words)? {
                    if dword >= u32::from(words) {
                        return Err(NoForm::RootKind { slot, kind, found: "more constants" });
                    }
                    let value = Word::Plain(value);
                    if self.form.push.insert(at + dword as u8, value).is_some_and(|before| before != value) {
                        return Err(NoForm::TwoRoots { slot });
                    }
                }
            }
        }
        Ok(())
    }
}

/// The push words and tables of what `title` bound, under the plans of one pipeline's stages, whose modules were translated with `k_high`; compute stands in `first`. The buffers returned go behind the case's own, in this order.
pub fn fill(first: Option<StagePlan>, pixel: Option<StagePlan>, k_high: u32, title: &dyn Title) -> No<(RecordsForm, Vec<Padded>)> {
    let plans = PushPlan::join(first, pixel).map_err(NoForm::Join)?;
    let stages: Vec<StagePlan> = plans.first.iter().chain(&plans.pixel).cloned().collect();
    let roots = &stages[0].roots;
    let picks = title.picks();
    if let Some((&outside, _)) = picks.range(VIEW_HEAP_PLACES..).next() {
        return Err(NoForm::OutsideHeap(outside));
    }
    let has_root_views = roots.iter().any(|r| r.kind == RootKind::View);
    let mut form = RecordsForm { push: BTreeMap::new(), first: 0..ROOTS_AT, pixel: 0..0, tables: BTreeMap::new(), picks, open_ended: BTreeSet::new(), plans, k_high, has_root_views, padded: 0 };
    for root in roots.iter().filter(|r| r.kind == RootKind::Table) {
        let read = |p: &StagePlan| p.persistent == Some(root.slot) || p.words.iter().any(|w| w.slot == root.slot && w.what.kind().words() == 0);
        form.tables.insert(root.slot, title.table(root.slot, stages.iter().any(read))?);
    }
    let mut maker = Maker { title, form, added: Vec::new() };
    if let Some(mask) = title.quad_mask()? {
        maker.put(QUAD_MASK_AT, Word::Plain(mask));
    }
    for root in roots {
        maker.root(root)?;
    }
    let mut ends = (roots_end(roots), PUSH_WORDS);
    for stage in &stages {
        for word in &stage.words {
            let view = title.entry(stage.side, word.slot, u32::from(word.entry))?;
            maker.plan_word(word, view)?;
            let len = word.what.kind().words();
            match stage.side {
                _ if len == 0 => {}
                Side::Pixel => ends.1 = ends.1.min(word.at),
                Side::First | Side::Compute => ends.0 = ends.0.max(word.at + len),
            }
        }
    }
    let Maker { mut form, added, .. } = maker;
    (form.first, form.pixel) = (0..ends.0, ends.1..PUSH_WORDS);
    if form.pixel.is_empty() {
        form.pixel = 0..0;
    }
    Ok((form, added))
}

fn roots_end(roots: &[RootWord]) -> u8 {
    roots.last().map_or(ROOTS_AT, |r| r.at + r.kind.words())
}

/// Whether a module reads only what the form gives it: the host's words, the roots' and its own, and every address starts from one of them. `side`: `None` for a generated stage, which has no plan. No module goes to the card unasked: a wild address there is a fault of the whole driver.
pub fn check_reads(name: &str, spirv: &[u32], side: Option<Side>, form: &RecordsForm) -> No<()> {
    let plan = match side {
        None => None,
        Some(side) => Some(form.plan(side).ok_or_else(|| NoForm::Stages(format!("{name} is of {side:?}, of which the form has no plan")))?),
    };
    if let Some(plan) = plan {
        addresses::check(spirv, plan).map_err(|e| NoForm::Address(format!("{name}: {e}")))?;
    }
    let read = addresses::push_words_read(spirv).map_err(|e| NoForm::Stages(format!("{name}: {e}")))?;
    let roots_end = plan.map_or(ROOTS_AT, |p| roots_end(&p.roots));
    let own = |word: u8| plan.is_some_and(|p| p.words.iter().any(|w| (w.at..w.at + w.what.kind().words()).contains(&word)));
    let known = |word: u32| match u8::try_from(word) {
        Ok(word @ 0..ROOTS_AT) => word != QUAD_MASK_AT || form.push.contains_key(&word),
        Ok(word) => form.push.contains_key(&word) && (word < roots_end || own(word)),
        Err(_) => false,
    };
    match read.into_iter().find(|&word| !known(word)) {
        Some(word) => Err(NoForm::UnknownWord { stage: name.to_owned(), word }),
        None => Ok(()),
    }
}
