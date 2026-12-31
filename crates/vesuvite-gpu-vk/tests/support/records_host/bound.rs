//! What the oracles' fixtures bind, as the title of a case: tables of views into buffers and images, root views and root constants.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use ash::vk;
use vesuvite_gpu_abi::CONSTANT_STRIDE;
use vesuvite_gpu_abi::push_plan::{RootKind, Side, StagePlan};
use vesuvite_shader::emit::UserData;
use vesuvite_shader::emit_spirv::{RootBinding, RootDescKind, SpirvShader};
use vesuvite_shader::{ResourceType, RootType, UsedResource};

use super::form::{No, Place, RecordsForm, Title, View, constant_bytes, fill};

/// A view at an entry of a table. `slot` is its set-0 slot under the lists; on records it has every second one ([`on_records`]).
#[derive(Clone, Copy, Debug)]
pub struct BoundView {
    pub table: u8,
    pub entry: u32,
    pub slot: u32,
    pub what: Shows,
}

#[derive(Clone, Copy, Debug)]
pub enum Shows {
    Image,
    Memory { buf: usize, offset: u64, bytes: u64, kind: ResourceType, stride: u32, title: u64 },
}

/// The slot on records of a view with `slot` under the lists; the one behind it shows the same as unsigned halves.
pub const fn on_records(slot: u32) -> u32 {
    2 * slot
}

/// The format of a typed view's second slot: the same bytes as unsigned 16-bit integers, for a program that moves halves. An unsigned view is its own twin.
pub const fn unsigned_twin(format: vk::Format) -> vk::Format {
    use vk::Format as F;
    match format {
        F::R16G16B16A16_SFLOAT | F::R16G16B16A16_SINT => F::R16G16B16A16_UINT,
        F::R16G16_SFLOAT | F::R16G16_SINT => F::R16G16_UINT,
        F::R16_SFLOAT | F::R16_SINT => F::R16_UINT,
        other => other,
    }
}

pub struct Bound<'a> {
    pub views: Vec<BoundView>,
    /// Buffer and byte by root slot.
    pub root_views: BTreeMap<u8, (usize, u64)>,
    /// The value of a root constant, by root slot and dword; `None` for one the fixture never set, which no program may then read.
    pub constant: &'a dyn Fn(u8, u32) -> Option<u32>,
    pub quad_mask: Option<u32>,
}

/// A fixture's views over the bytes of its buffers.
struct Over<'a> {
    bound: &'a Bound<'a>,
    buffers: &'a [Vec<u8>],
}

impl Bound<'_> {
    /// The form of a job with `buffers`, and the buffers that go behind them; compute stands in `first`.
    pub fn fill(&self, first: Option<&StagePlan>, pixel: Option<&StagePlan>, k_high: u32, buffers: &[Vec<u8>]) -> No<(RecordsForm, Vec<Vec<u8>>)> {
        let (form, padded) = fill(first.cloned(), pixel.cloned(), k_high, &Over { bound: self, buffers })?;
        Ok((form, padded.into_iter().map(|p| p.bytes).collect()))
    }

    fn shown(&self, of: &BoundView) -> View {
        let slot = on_records(of.slot);
        match of.what {
            Shows::Image => View::Image { slot },
            Shows::Memory { buf, offset, bytes, kind, stride, title } => {
                let (stride, bytes) = if kind == ResourceType::Cbv { (CONSTANT_STRIDE, constant_bytes(bytes)) } else { (stride.max(1), bytes) };
                View::Memory { place: Place::Buffer { idx: buf, at: offset }, title, bytes, stride, slot }
            }
        }
    }
}

impl Title for Over<'_> {
    /// An entry the fixture binds nothing at is null, as on lists.
    fn entry(&self, _: Side, slot: u8, entry: u32) -> No<View> {
        Ok(self.bound.views.iter().find(|v| (v.table, v.entry) == (slot, entry)).map_or(View::Null, |v| self.bound.shown(v)))
    }

    fn table(&self, slot: u8, _: bool) -> No<Vec<View>> {
        let mut table = Vec::new();
        for v in self.bound.views.iter().filter(|v| v.table == slot) {
            let entry = v.entry as usize;
            if table.len() <= entry {
                table.resize(entry + 1, View::Null);
            }
            table[entry] = self.bound.shown(v);
        }
        Ok(table)
    }

    fn picks(&self) -> BTreeMap<u32, View> {
        BTreeMap::new()
    }

    fn root_view(&self, slot: u8) -> No<Option<Place>> {
        Ok(self.bound.root_views.get(&slot).map(|&(idx, at)| Place::Buffer { idx, at }))
    }

    fn constants(&self, slot: u8, words: u8) -> No<Vec<(u32, u32)>> {
        Ok((0..u32::from(words)).filter_map(|dword| Some((dword, (self.bound.constant)(slot, dword)?))).collect())
    }

    fn quad_mask(&self) -> No<Option<u32>> {
        Ok(self.bound.quad_mask)
    }

    fn buffers(&self) -> usize {
        self.buffers.len()
    }

    /// A fixture gives each view bytes of its own, so only those of a writable one are written.
    fn unwritten(&self, idx: usize, at: u64, bytes: u64) -> Option<Vec<u8>> {
        let is = |v: &&BoundView| matches!(v.what, Shows::Memory { buf, offset, kind, .. } if (buf, offset) == (idx, at) && kind != ResourceType::Uav);
        self.bound.views.iter().find(is)?;
        let end = |to: u64| (to as usize).min(self.buffers[idx].len());
        Some(self.buffers[idx][end(at)..end(at + bytes)].to_vec())
    }
}

/// The title's words a shader asks for: its user data under the lists, tables and constants of its plan on records.
pub fn title_words(s: &SpirvShader) -> Cow<'_, [UserData]> {
    let Some(plan) = &s.push_plan else { return Cow::Borrowed(&s.user_data) };
    let read = |slot: u8| plan.persistent == Some(slot) || plan.words.iter().any(|w| w.slot == slot);
    let of = |root: RootType, slot: u8, words: u8| (0..u32::from(words)).map(move |dword| UserData { index: 0, slot, root, dword });
    let words = plan.roots.iter().flat_map(|r| match r.kind {
        RootKind::Table if read(r.slot) => of(RootType::Table, r.slot, 1),
        RootKind::Constants(words) => of(RootType::Constants, r.slot, words),
        RootKind::Table | RootKind::View => of(RootType::Table, r.slot, 0),
    });
    Cow::Owned(words.collect())
}

/// The root views a shader has, by kind and slot. A plan names no kind, so on records it is the console program's.
pub fn root_bindings(s: &SpirvShader, resources: &[UsedResource]) -> Vec<RootBinding> {
    let Some(plan) = &s.push_plan else { return s.root_bindings.clone() };
    root_kinds(plan, resources).into_iter().map(|(slot, kind)| RootBinding { kind, slot }).collect()
}

fn root_kinds(plan: &StagePlan, resources: &[UsedResource]) -> BTreeSet<(u8, RootDescKind)> {
    let views = plan.roots.iter().filter(|r| r.kind == RootKind::View);
    let kinds = views.flat_map(|r| resources.iter().filter(move |u| u.root == RootType::Descriptor && u.slot == r.slot));
    kinds
        .filter_map(|u| match u.kind {
            ResourceType::Cbv => Some((u.slot, RootDescKind::Cbv)),
            ResourceType::Srv => Some((u.slot, RootDescKind::Srv)),
            ResourceType::Uav => Some((u.slot, RootDescKind::Uav)),
            _ => None,
        })
        .collect()
}
