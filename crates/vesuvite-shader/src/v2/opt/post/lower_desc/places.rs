//! Where the values this pass makes go: into the entry block, before a guest value or after it. Blocks change only in [`Places::materialize`].

use super::owner_of;
use crate::v2::host::{DescFlags, HostModule, SliceOwner};
use crate::v2::ir::{FxMap, FxSet, HostOp, Op, Ty, Value, ValueId};
use crate::v2::opt::post::alloc_value;

type HostKey = (HostOp, SliceOwner, DescFlags);

/// A value made once for several blocks: beside its first reader until a second block asks for it.
#[derive(Clone, Copy)]
enum Across {
    Local { block: usize, anchor: ValueId, id: ValueId },
    Entry(ValueId),
}

#[derive(Default)]
pub(super) struct Places {
    entry: Vec<ValueId>,
    entry_carriers: FxSet<ValueId>,
    before: FxMap<ValueId, Vec<ValueId>>,
    after: FxMap<ValueId, Vec<ValueId>>,
    phis: FxMap<usize, Vec<ValueId>>,
    entry_u32: FxMap<u32, ValueId>,
    entry_zeros: FxMap<Ty, ValueId>,
    block: usize,
    in_block: FxMap<HostKey, ValueId>,
    consts: FxMap<u32, ValueId>,
    across: FxMap<HostKey, Across>,
}

impl Places {
    /// Readers of `block` follow: values made for the readers of another block are no longer in reach.
    pub(super) fn start_block(&mut self, block: usize) {
        self.block = block;
        self.in_block.clear();
        self.consts.clear();
    }

    pub(super) fn block(&self) -> usize {
        self.block
    }

    pub(super) fn is_entry_carrier(&self, id: ValueId) -> bool {
        self.entry_carriers.contains(&id)
    }

    pub(super) fn put_before(&mut self, anchor: ValueId, id: ValueId) {
        self.before.entry(anchor).or_default().push(id);
    }

    pub(super) fn put_after(&mut self, anchor: ValueId, id: ValueId) {
        self.after.entry(anchor).or_default().push(id);
    }

    pub(super) fn put_phi(&mut self, block: usize, id: ValueId) {
        self.phis.entry(block).or_default().push(id);
    }

    /// Moves values made before `anchor` into the entry block.
    pub(super) fn promote(&mut self, anchor: ValueId, ids: &[ValueId]) {
        if let Some(list) = self.before.get_mut(&anchor) {
            list.retain(|id| !ids.contains(id));
            if list.is_empty() {
                self.before.remove(&anchor);
            }
        }
        self.entry.extend_from_slice(ids);
    }

    #[cfg(test)]
    pub(super) fn made_before(&self, anchor: ValueId) -> &[ValueId] {
        self.before.get(&anchor).map_or(&[], Vec::as_slice)
    }

    #[cfg(test)]
    pub(super) fn made_at_entry(&self) -> &[ValueId] {
        &self.entry
    }

    #[cfg(test)]
    pub(super) fn with_entry_carrier(carrier: ValueId) -> Self {
        Self { entry_carriers: [carrier].into_iter().collect(), ..Self::default() }
    }

    /// Puts every value into its block: `block_phis` behind the block's own phis, the entry's behind its first effects.
    pub(super) fn materialize(mut self, host: &mut HostModule, block_phis: &[Vec<ValueId>]) {
        let entry = host.module.entry.0;
        for (bi, phis) in block_phis.iter().enumerate() {
            let instructions = &host.module.blocks[bi].instructions;
            let own_phis = self.phis.remove(&bi).unwrap_or_default();
            let unchanged = phis.is_empty()
                && own_phis.is_empty()
                && (bi != entry || self.entry.is_empty())
                && !instructions.iter().any(|id| self.before.contains_key(id) || self.after.contains_key(id));
            if unchanged {
                continue;
            }
            let orig = std::mem::take(&mut host.module.blocks[bi].instructions);
            let mut out = Vec::with_capacity(orig.len() + phis.len() + self.entry.len());
            let mut idx = 0;
            while idx < orig.len()
                && matches!(host.module.values[orig[idx].index()].op, Op::Phi(_) | Op::DescriptorPhi(_))
            {
                out.push(orig[idx]);
                idx += 1;
            }
            out.extend_from_slice(phis);
            out.extend(own_phis);
            if bi == entry {
                while idx < orig.len()
                    && matches!(host.module.values[orig[idx].index()].op, Op::EntryExec | Op::EntryEffect)
                {
                    out.push(orig[idx]);
                    idx += 1;
                }
                out.extend_from_slice(&self.entry);
            }
            for id in orig[idx..].iter().copied() {
                out.extend(self.before.remove(&id).into_iter().flatten());
                out.push(id);
                out.extend(self.after.remove(&id).into_iter().flatten());
            }
            host.module.blocks[bi].instructions = out;
        }
    }
}

/// Makes values for one guest value, the `anchor`: a descriptor, or what reads one.
pub(super) struct LeafCx<'a> {
    pub(super) host: &'a mut HostModule,
    pub(super) places: &'a mut Places,
    pub(super) anchor: ValueId,
    offset: usize,
}

impl<'a> LeafCx<'a> {
    pub(super) fn at(host: &'a mut HostModule, places: &'a mut Places, anchor: ValueId) -> Self {
        let offset = host.module.values[anchor.index()].offset;
        Self { host, places, anchor, offset }
    }

    /// Where the anchor stands in the program.
    pub(super) const fn offset(&self) -> usize {
        self.offset
    }

    pub(super) fn flags(&self, id: ValueId) -> DescFlags {
        self.host.mem_meta.desc_flags[id.index()]
    }

    pub(super) fn add_flags(&mut self, id: ValueId, flags: DescFlags) {
        self.host.mem_meta.desc_flags[id.index()].insert(flags);
    }

    /// A new value before the anchor.
    pub(super) fn before(&mut self, ty: Ty, op: Op, owner: SliceOwner) -> ValueId {
        let id = alloc_value(self.host, Value { offset: self.offset, ty, op, guard: None }, owner);
        self.places.put_before(self.anchor, id);
        id
    }

    /// A new value in the entry block, for the anchor and whoever else reads it.
    pub(super) fn at_entry(&mut self, ty: Ty, op: Op) -> ValueId {
        self.entry_value(self.offset, ty, op)
    }

    /// [`Self::at_entry`] for a descriptor's carrier: what is made from it alone is also made once for all blocks.
    pub(super) fn entry_carrier(&mut self, ty: Ty, op: Op) -> ValueId {
        let id = self.at_entry(ty, op);
        self.places.entry_carriers.insert(id);
        id
    }

    /// A new value like `like`, its type and owner, which the caller puts in its place.
    pub(super) fn unplaced(&mut self, like: ValueId, op: Op) -> ValueId {
        let (ty, owner) = (self.host.module.values[like.index()].ty, owner_of(self.host, like));
        alloc_value(self.host, Value { offset: self.offset, ty, op, guard: None }, owner)
    }

    fn entry_value(&mut self, offset: usize, ty: Ty, op: Op) -> ValueId {
        let id = alloc_value(self.host, Value { offset, ty, op, guard: None }, SliceOwner::Shared);
        self.places.entry.push(id);
        id
    }

    pub(super) fn entry_u32(&mut self, val: u32) -> ValueId {
        if let Some(&existing) = self.places.entry_u32.get(&val) {
            return existing;
        }
        let id = self.entry_value(0, Ty::U32, Op::Bits(u64::from(val)));
        self.places.entry_u32.insert(val, id);
        id
    }

    pub(super) fn entry_zero(&mut self, ty: Ty) -> ValueId {
        if let Some(&existing) = self.places.entry_zeros.get(&ty) {
            return existing;
        }
        let op = match ty {
            Ty::V(s, n) if n >= 2 => Op::Compose(vec![self.entry_zero(Ty::S(s)); usize::from(n)]),
            _ => Op::Bits(0),
        };
        let id = self.entry_value(0, ty, op);
        self.places.entry_zeros.insert(ty, id);
        id
    }

    pub(super) fn const_u32(&mut self, val: u32) -> ValueId {
        if let Some(&existing) = self.places.consts.get(&val) {
            return existing;
        }
        let id = self.before(Ty::U32, Op::Bits(u64::from(val)), SliceOwner::Shared);
        self.places.consts.insert(val, id);
        id
    }

    /// `op` once for the readers of this block, or for all blocks if it hangs on an entry carrier alone.
    pub(super) fn cached(&mut self, ty: Ty, op: HostOp, owner: SliceOwner, flags: DescFlags) -> ValueId {
        let key = (op, owner, flags);
        if owner == SliceOwner::Shared && promotable_carrier(op).is_some_and(|c| self.places.is_entry_carrier(c)) {
            let block = self.places.block;
            return match self.places.across.get(&key).copied() {
                Some(Across::Entry(id)) => id,
                Some(Across::Local { block: made_in, id, .. }) if made_in == block => id,
                Some(Across::Local { anchor, id, .. }) => {
                    self.places.promote(anchor, &[id]);
                    self.places.across.insert(key, Across::Entry(id));
                    id
                }
                None => {
                    let id = self.before(ty, Op::Host(op), owner);
                    self.places.across.insert(key, Across::Local { block, anchor: self.anchor, id });
                    id
                }
            };
        }
        if let Some(&existing) = self.places.in_block.get(&key) {
            return existing;
        }
        let id = self.before(ty, Op::Host(op), owner);
        self.places.in_block.insert(key, id);
        id
    }

    /// Length in words of the storage descriptor `slot`, which shows `desc`.
    pub(super) fn buffer_len(&mut self, desc: ValueId, slot: ValueId) -> ValueId {
        let ro = self.host.mem_meta.read_only_buffers || self.flags(desc).contains(DescFlags::IMMUTABLE_CBV);
        let owner = owner_of(self.host, slot);
        self.cached(Ty::U32, HostOp::BufferLen { slot, ro }, owner, DescFlags::NONE)
    }
}

fn promotable_carrier(op: HostOp) -> Option<ValueId> {
    match op {
        HostOp::BufferLen { slot, .. }
        | HostOp::BindHandle { slot, .. } => Some(slot),
        // Carriers themselves, not made from one; a pick also hangs on its index.
        HostOp::PushWord { .. } | HostOp::TableWord { .. } | HostOp::HeapWord { .. } | HostOp::HostBlockAddress { .. } => None,
        _ => None,
    }
}
