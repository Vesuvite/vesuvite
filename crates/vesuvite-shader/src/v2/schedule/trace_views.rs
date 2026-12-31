use super::trace::EmissionTrace;
use super::trace_effects::written_pointer;
use super::trace_tables::Kind;
use super::{Action, EmittedLayout, Memories, Step, access_extent};
use crate::v2::contracts::WaveModel;
use crate::v2::host::{HostModule, MemEmitPlan, SliceOwner, constant_rows};
use crate::v2::ir::{Address, FxMap, FxSet, MemAccess, Op, ValueId};

const STORAGE_BUFFER: u32 = 12;
const DIM_BUFFER: u32 = 5;

/// A scheduled raw load of a set-0 buffer: the `OpLoad`s its plan emits, all through one slot and one kind of view.
#[derive(Clone, Copy)]
struct BufferLoad {
    step: usize,
    slot: u32,
    relaxed: bool,
    words: u32,
}

/// The `OpLoad`s a raw set-0 buffer load emits: a wide one per vector, else one per dword some reader wants.
fn planned_loads(a: &MemAccess, plan: MemEmitPlan, paired: bool) -> u32 {
    let (bytes, sub) = access_extent(a, None);
    let n = bytes.div_ceil(4);
    if paired || sub.is_some() {
        return n;
    }
    let wide = u32::from(plan.wide_width);
    match plan.live_word_mask {
        mask if mask != 0 && n > 1 => (0..n.min(32)).filter(|k| mask >> k & 1 == 1).count() as u32,
        _ if wide >= 2 && plan.uses_rba2() && n % wide == 0 => n / wide,
        _ => n,
    }
}

/// Module-level facts of the set-0 views, kept when some must show one invocation's writes to another.
#[derive(Default)]
pub(super) struct ViewCoherence {
    /// The kinds of memory whose writable views must.
    asked: Memories,
    set0: FxSet<u32>,
    coherent: FxSet<u32>,
    read_only: FxSet<u32>,
    aliased: FxSet<u32>,
    /// Storage image types, and whether each is a texel buffer.
    storage_images: FxMap<u32, bool>,
    /// `OpTypeArray` and `OpTypeRuntimeArray` element types.
    elements: FxMap<u32, u32>,
    /// Every set-0 storage buffer variable, and whether it is relaxed: writable-typed, but no barrier makes it visible.
    buffers: FxMap<u32, bool>,
    /// A `Coherent` buffer view that is not `Aliased`, which a relaxed view of the same memory needs it to be.
    unaliased: bool,
    /// Each pointer into a set-0 buffer view: the slot id it indexes with, and whether the view is relaxed.
    pointers: FxMap<u32, (u32, bool)>,
    /// Some plan admits a relaxed view, so every buffer load is matched against `loads`.
    planned: bool,
    /// The buffer loads still to be emitted, last first.
    loads: Vec<BufferLoad>,
}

impl ViewCoherence {
    /// `None` when a planned load's slot has no emitted id.
    pub(super) fn new(host: &HostModule, layout: &EmittedLayout, steps: &[Step], asked: Memories) -> Option<Self> {
        // Without a `Coherent` buffer view no load has a dearer one to avoid.
        let planned = asked.holds(Memories::BUFFERS) && host.mem_meta.mem_plan.values().any(|p| p.relaxed_view.is_some());
        let mut views = Self { asked, planned, ..Self::default() };
        if !views.planned {
            return Some(views);
        }
        let ids: FxMap<ValueId, u32> = layout.values.iter().map(|&(_, v, id)| (v, id)).collect();
        for (step, s) in steps.iter().enumerate().rev().filter(|(_, s)| s.action == Action::Load) {
            let Op::Mem(a) = &host.module.values[s.value.index()].op else { continue };
            let Address::BufferSlot { slot, .. } = a.address else { continue };
            let plan = *host.mem_meta.mem_plan.get(&s.value)?;
            let paired = host.model == WaveModel::LanePairs
                && matches!(host.origin_of(s.value).map(|o| o.owner), Some(SliceOwner::Slice(_)));
            let words = match constant_rows(&host.module, a, plan).filter(|_| !paired) {
                Some(rows) => rows.len() as u32,
                None => planned_loads(a, plan, paired),
            };
            views.loads.push(BufferLoad { step, slot: *ids.get(&slot)?, relaxed: plan.relaxed_view.is_some(), words });
        }
        Some(views)
    }

    pub(super) fn all_loaded(&self) -> bool {
        self.loads.is_empty()
    }

    fn names_relaxed(&self, id: u32) -> bool {
        self.buffers.get(&id) == Some(&true) || self.pointers.get(&id).is_some_and(|p| p.1)
    }
}

impl EmissionTrace<'_> {
    /// Every set-0 storage buffer, storage image or storage texel buffer of a kind `asked` for that is not `NonWritable` is
    /// `Coherent`, or a storage buffer `relaxed_access` holds to its relaxed loads;
    /// then every such buffer view is `Aliased`.
    pub(super) fn view_coherence(&mut self, op: u16, args: &[u32]) -> bool {
        let pointee = match (op, args) {
            (59, [ty, ..]) => self.kind(*ty),
            _ => None,
        };
        let Some(views) = self.views.as_mut() else {
            return true;
        };
        match (op, args) {
            (71, &[var, 34, 0]) => drop(views.set0.insert(var)),
            (71, &[var, 20]) => drop(views.aliased.insert(var)),
            (71, &[var, 23]) => drop(views.coherent.insert(var)),
            (71, &[var, 24]) => drop(views.read_only.insert(var)),
            (25, &[id, _, dim, _, _, _, 2, ..]) => drop(views.storage_images.insert(id, dim == DIM_BUFFER)),
            (28 | 29, &[id, element, ..]) => drop(views.elements.insert(id, element)),
            (59, &[_, var, class, ..]) if views.set0.contains(&var) => {
                let Some(Kind::Pointer { pointee, .. }) = pointee else {
                    return false;
                };
                let view = views.elements.get(&pointee).copied().unwrap_or(pointee);
                let buffer = class == STORAGE_BUFFER;
                let image = views.storage_images.get(&view).copied();
                let writable = !views.read_only.contains(&var) && (buffer || image.is_some());
                let kind = if buffer || image == Some(true) { Memories::BUFFERS } else { Memories::IMAGES };
                let relaxed = writable && views.asked.holds(kind) && !views.coherent.contains(&var);
                if buffer {
                    views.buffers.insert(var, relaxed);
                    views.unaliased |= writable && !views.aliased.contains(&var);
                }
                return !relaxed || (buffer && views.planned);
            }
            (54, _) => return !views.unaliased || !views.buffers.values().any(|&relaxed| relaxed),
            _ => {}
        }
        true
    }

    /// In a module that plans relaxed loads, the entry's buffer loads are exactly the scheduled ones, in order: each through
    /// its own access's slot, at its step, and through a relaxed view iff its plan is relaxed. A relaxed view is otherwise only
    /// measured, and no pointer to buffer memory comes from anything but an access chain into its variable.
    pub(super) fn relaxed_access(&mut self, op: u16, args: &[u32], is_entry: bool) -> bool {
        let Some(views) = self.views.as_ref().filter(|v| v.planned) else {
            return true;
        };
        match (op, args) {
            (65, &[_, id, base, slot, ..]) => {
                if views.pointers.contains_key(&base) {
                    return false;
                }
                let Some(&relaxed) = views.buffers.get(&base) else { return true };
                let Some((_, root, _)) = self.value(slot) else { return false };
                let views = self.views.as_mut().expect("checked views");
                is_entry && views.pointers.insert(id, (root, relaxed)).is_none()
            }
            (61, &[_, _, pointer, ..]) => {
                if views.buffers.contains_key(&pointer) {
                    return false;
                }
                let Some(&(slot, relaxed)) = views.pointers.get(&pointer) else { return true };
                let Some(&want) = views.loads.last() else { return false };
                let own_slot = self.value(want.slot).is_some_and(|v| v.1 == slot);
                if !is_entry || want.relaxed != relaxed || !own_slot || !self.at_step(want.step) {
                    return false;
                }
                let views = self.views.as_mut().expect("checked views");
                match want.words {
                    1 => drop(views.loads.pop()),
                    n => views.loads.last_mut().expect("a pending load").words = n - 1,
                }
                true
            }
            (68, &[_, _, pointer, _]) => !views.buffers.contains_key(&pointer),
            (63 | 64, &[to, from, ..]) => !views.names_relaxed(to) && !views.names_relaxed(from),
            (227, &[_, _, pointer, ..]) => !views.names_relaxed(pointer),
            (57, [_, _, _, passed @ ..]) => !passed.iter().any(|&p| views.names_relaxed(p)),
            (254, &[value]) => !views.names_relaxed(value),
            _ if written_pointer(op, args).is_some_and(|p| views.names_relaxed(p)) => false,
            (_, &[ty, id, ..]) if self.value(id).is_some_and(|v| v.0 == ty) => {
                !matches!(self.kind(ty), Some(Kind::Pointer { storage: STORAGE_BUFFER, .. }))
            }
            _ => true,
        }
    }

    /// The instruction being traced can belong to step `at`: the open diamond's step, or one the window has not passed.
    fn at_step(&self, at: usize) -> bool {
        match &self.open {
            Some(d) => d.step == at,
            None => (self.cursor..self.next_barrier[self.cursor]).contains(&at),
        }
    }
}
