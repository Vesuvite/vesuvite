//! What a bind needs of a pipeline beyond its push plan: which table entries its shaders read in memory, and what its programs may store to. Worked out from the pipeline alone, at its first bind, and kept in it ([`super::OfPipeline`]).

use vesuvite_gpu_abi::interface::ShaderInterface;
use vesuvite_gpu_abi::push_plan::{Kind, PushPlan, RootKind, StagePlan, What};
use vesuvite_shader::emit::UserData;
use vesuvite_shader::{ResourceType, RootType, UsedResource};

use super::of_pipeline::{At, Few};
use super::report;
use super::super::{dynamic_heap_access, heap_refresh_mode, stage_heap_buffer_needs};
use crate::pipeline::host::{HostPipeline, Stage};
use crate::tablefill::{CBV, Described, Filled, Layout, SRV, UAV};

/// Root slots a bind has room for. A root signature holds 60 words of push data at most, and the title's have 13 parameters.
pub(super) const MOST_ROOTS: usize = 32;

/// An entry a shader reads in a table in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct InMemory {
    pub(super) slot: u8,
    pub(super) entry: u16,
    pub(super) pixel: bool,
}

/// A place in push data for the title's own address of a view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TitleWord {
    pub(super) slot: u8,
    pub(super) entry: u16,
    pub(super) at: u8,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Facts {
    /// Upper word of a card address whose lower word is a title address.
    pub(super) k_high: u32,
    /// By root slot, one past the highest entry of the table that the plan or a shader names.
    pub(super) lens: Few<u16, 8>,
    /// Every table entry the plan or a shader reads, in order: root slot and entry.
    pub(super) read: Vec<(u8, u16)>,
    /// The root slots of tables, and the push word that names each.
    pub(super) table_words: Few<(u8, u8), 8>,
    /// The root slots of root views.
    pub(super) views: Few<u8, 8>,
    /// In order of their root slots.
    pub(super) in_memory: Vec<InMemory>,
    pub(super) title_words: Vec<TitleWord>,
    /// The programs pick buffers of the view heap by index; whether they may store to them.
    pub(super) picks: Option<bool>,
    /// A program of ours picks ray structures of the view heap by index.
    pub(super) picks_structures: bool,
    /// Stores to memory and to images, by first stage and pixel stage.
    pub(super) stores: [bool; 2],
    pub(super) stores_images: [bool; 2],
    /// A root slot is past [`MOST_ROOTS`].
    pub(super) too_many_roots: bool,
}

/// The facts of `p`, whose layout has `plan`.
pub(super) fn of<'a>(p: &'a HostPipeline, plan: &PushPlan) -> &'a Facts {
    p.of_binds.facts.get_or_init(|| make(p, plan))
}

/// Binds take `facts` for `p`, which has had none.
#[cfg(test)]
pub(super) fn known_for_test(p: &HostPipeline, facts: Facts) {
    p.of_binds.facts.set(facts).expect("no bind of it before");
}

pub(super) fn make(p: &HostPipeline, plan: &PushPlan) -> Facts {
    let (mut table_words, mut views, mut lens) = (Vec::new(), Vec::new(), Vec::new());
    let mut facts = Facts::default();
    if let Some(ShaderInterface::Records { k_high }) = p.stages.first().and_then(|stage| stage.shader.interface()) {
        facts.k_high = k_high;
    }
    let stages: Vec<&StagePlan> = plan.first.iter().chain(&plan.pixel).collect();
    for root in stages.iter().take(1).flat_map(|stage| &stage.roots) {
        facts.too_many_roots |= usize::from(root.slot) >= MOST_ROOTS;
        match root.kind {
            RootKind::Table => table_words.push((root.slot, root.at)),
            RootKind::View => views.push(root.slot),
            RootKind::Constants(_) => {}
        }
    }
    for word in stages.iter().flat_map(|stage| &stage.words) {
        facts.names(&mut lens, word.slot, word.entry);
        if word.what == What::TitleAddress {
            facts.title_words.push(TitleWord { slot: word.slot, entry: word.entry, at: word.at });
        }
    }
    for stage in &p.stages {
        let pixel = stage.spv.is_pixel;
        let own = if pixel { &plan.pixel } else { &plan.first };
        let Some(own) = own else { continue };
        let translated = stage.translated();
        facts.stores[usize::from(pixel)] = translated.stores;
        facts.stores_images[usize::from(pixel)] = translated.stores_images;
        if let Some(stores) = picks(stage) {
            facts.picks = Some(facts.picks.unwrap_or(false) | stores);
        }
        facts.picks_structures |= stage.heap_structures;
        for (slot, entry) in read_in_memory(stage, own) {
            facts.names(&mut lens, slot, entry);
            facts.in_memory.push(InMemory { slot, entry, pixel });
        }
    }
    facts.read.sort_unstable();
    facts.read.dedup();
    facts.in_memory.sort_unstable_by_key(|at| (at.slot, at.entry, at.pixel));
    facts.in_memory.dedup();
    (facts.table_words, facts.views, facts.lens) = (table_words.into(), views.into(), lens.into());
    facts
}

/// The entries of the table at root slot `slot` that `facts` has a pipeline read.
fn read_of(facts: &Facts, slot: u8) -> impl Iterator<Item = u16> {
    facts.read.iter().filter(move |read| read.0 == slot).map(|read| read.1)
}

/// Those of [`read_of`] that `layout`, the table's, does not name.
pub(super) fn unnamed(facts: &Facts, slot: u8, layout: &Layout) -> Vec<u16> {
    let named: Vec<u32> = [SRV, UAV, CBV].into_iter().flat_map(|class| layout.run(class)).collect();
    read_of(facts, slot).filter(|&entry| !named.contains(&entry.into())).collect()
}

/// How the layout of a bound table meets what the programs read of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Names {
    /// It names every entry they read.
    All,
    /// All but these, which no fill wrote.
    AllBut(Vec<u16>),
    /// Nothing describes the table: its fill was bound before, and the title does not say it again. Or the layout of the fill is gone, a fault: what the table holds is right, and only a leftover could not be told from it.
    NotDescribed,
}

/// Whether the layout of the table at root slot `slot` names all that `p` reads of it. A "yes" is worked out once for each layout. `says`: of a filled table, what its layout said then ([`Filled`]).
pub(super) fn names(p: &HostPipeline, facts: &Facts, slot: u8, described: Described, says: u32) -> Names {
    let whole = &p.of_binds.whole;
    if described == Described::None {
        return Names::NotDescribed;
    }
    // A persistent table without a layout has no entries to hold against it.
    let Some(at) = At::of(slot, described, says) else { return Names::All };
    if whole.has(at) {
        return Names::All;
    }
    let unnamed = match described {
        Described::Transient(layout) => match (Filled { layout, says }).layout_then() {
            Some(copied) => unnamed(facts, slot, &copied.layout()),
            None => {
                report::fault(report::F::LayoutGone, &p.name, &format_args!("root slot {slot}, the layout at {layout:#x}"));
                return Names::NotDescribed;
            }
        },
        // Made once for the run.
        _ => Layout::of(described).map_or_else(Vec::new, |layout| unnamed(facts, slot, &layout)),
    };
    if !unnamed.is_empty() {
        return Names::AllBut(unnamed);
    }
    if !whole.note(at) {
        report::add(report::N::WholeForgotten, 1);
    }
    Names::All
}

impl Facts {
    fn names(&mut self, lens: &mut Vec<u16>, slot: u8, entry: u16) {
        let slot = usize::from(slot);
        if lens.len() <= slot {
            lens.resize(slot + 1, 0);
        }
        lens[slot] = lens[slot].max(entry.saturating_add(1));
        self.read.push((slot as u8, entry));
    }
}

/// The view entries of `stage` whose tables its plan does not push: the persistent table's, and those of tables left in memory.
fn read_in_memory(stage: &Stage, own: &StagePlan) -> Vec<(u8, u16)> {
    let pushed = |slot: u8| own.words.iter().any(|word| word.slot == slot && word.what.kind() != Kind::Check);
    let in_memory = |slot: u8| own.persistent == Some(slot) || !pushed(slot) && (own.left_in_memory > 0 || own.words.iter().any(|word| word.slot == slot));
    // Constants it checks lie in memory, whether the title's own list names them or not.
    let mut entries: Vec<(u8, u16)> = own.words.iter().filter(|word| word.what.kind() == Kind::Check).map(|word| (word.slot, word.entry)).collect();
    for table in stage.plan.tables.iter().filter(|table| in_memory(table.slot)) {
        let used = table.used.iter().filter(|used| used.kind != ResourceType::Sampler).map(|used| used.table_offset_dwords / 8);
        entries.extend(used.chain(table.halves.iter().copied()).filter_map(|entry| Some((table.slot, u16::try_from(entry).ok()?))));
    }
    entries
}

/// Whether `stage` picks buffers of the view heap by index, and may store to them. Without the title's record of its picks: if it is given the heap at all.
fn picks(stage: &Stage) -> Option<bool> {
    let t = stage.translated();
    picks_of(&t.used, &stage.spv.user_data, t.stores, t.replaced)
}

fn picks_of(used: &[UsedResource], user_data: &[UserData], stores: bool, replaced: bool) -> Option<bool> {
    let known = dynamic_heap_access(used).is_some_and(|access| access.known);
    if known && !replaced {
        // As if its tables were lists: the plan names every table entry it reads.
        let (reads, writes) = stage_heap_buffer_needs(heap_refresh_mode(), &[], used, true, stores, replaced);
        return reads.then_some(writes);
    }
    let heap = |used: &UsedResource| used.root == RootType::ResourceHeap && used.kind != ResourceType::Sampler;
    let given = used.iter().any(heap) || user_data.iter().any(|word| word.root == RootType::ResourceHeap);
    given.then_some(stores)
}

#[cfg(test)]
#[path = "facts_tests.rs"]
mod tests;
