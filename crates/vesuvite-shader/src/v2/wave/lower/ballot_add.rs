use crate::v2::cfg::{Block, BlockId, Edge, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::host::{AddressLoop, AddressLoopReason, HalfOrigin, HostModule, SliceOwner};
use crate::v2::ir::{
    Address, Args, BoolOp, CmpOp, EffectId, ExecMask, HostOp, IntOp, MemAccess, Op, Scalar, ShuffleKind, Ty, ValueId,
};
use crate::v2::opt::post::lower_desc::u32_range;
use super::cfg_split::{BlockRemapTracker, note_host_block_split};
use super::exchange_sites::LoweringConsts;
use super::lane_pairs::{host_const_locked, insert_host_val_locked, push_host_val_locked};
use super::region_edits::replace_pre_with_if_in_regions;
use super::serial_stores::Handoff;

/// Ballots one half may spend on the bits of its address and of its added value.
const MAX_BALLOTS: u32 = 16;

/// A returning LDS add that serves all addresses of its wave at once.
pub(super) struct BallotAdd {
    pub(super) rmw: ValueId,
    pub(super) access: MemAccess,
    pub(super) address: [ValueId; 2],
    pub(super) offsets: [u16; 2],
    pub(super) added: [ValueId; 2],
    pub(super) active: [ValueId; 2],
    pub(super) loaded: [Option<ValueId>; 2],
    pub(super) keys: Keys,
}

/// What tells two in-range lanes' dwords apart, and what each lane adds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Keys {
    /// The key is the lane's address itself, else its dword's index.
    by_address: bool,
    bits: u32,
    added: Added,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Added {
    One,
    Uniform,
    /// The bits any lane's value may set.
    Varying(u32),
}

fn possible_ones(host: &HostModule, halves: [ValueId; 2]) -> u32 {
    halves.into_iter().fold(0, |ones, v| ones | u32_range(host, v).possible_ones)
}

/// The bits that decide which lanes meet, or why the access keeps its loop over addresses.
pub(super) fn plan_keys(host: &HostModule, address: [ValueId; 2], added: [ValueId; 2], words: u32) -> Result<Keys, AddressLoopReason> {
    // In range, a dword's index has no bit past the allocation's.
    let index = u32::MAX.checked_shr(words.saturating_sub(1).leading_zeros()).unwrap_or(0);
    let ones = possible_ones(host, address);
    // Equal low bits make the address as good a key as the dword, whatever the constant offset adds.
    let by_address = ones & 3 == 0 && ones.count_ones() <= index.count_ones();
    let bits = if by_address { ones } else { index };
    let added = match &host.module.values[added[0].index()].op {
        Op::Bits(1) => Added::One,
        _ if host.origin_of(added[0]).is_some_and(|o| o.owner == SliceOwner::Shared) => Added::Uniform,
        _ => Added::Varying(possible_ones(host, added)),
    };
    let values = if let Added::Varying(ones) = added { ones.count_ones() } else { 0 };
    if bits.count_ones() + values > MAX_BALLOTS {
        return Err(AddressLoopReason::Ballots { address: bits.count_ones(), added: values });
    }
    Ok(Keys { by_address, bits, added })
}

/// Records that the add at `rmw` keeps its loop over addresses.
pub(super) fn note_address_loop(host: &mut HostModule, rmw: ValueId, reason: AddressLoopReason) {
    let guest_offset = host.module.values[rmw.index()].offset;
    tracing::debug!(guest_offset, ?reason, "returning LDS add keeps its loop over addresses");
    host.lowering_meta.address_loops.push(AddressLoop { guest_offset, reason });
}

const OWNERS: [SliceOwner; 2] = [SliceOwner::Slice(0), SliceOwner::Slice(1)];

/// Appends pure values to one block; `owner` is the half whose lanes compute them.
struct Put<'a, 'h> {
    host: &'h mut HostModule,
    consts: &'a mut LoweringConsts,
    block: BlockId,
    offset: usize,
    owner: SliceOwner,
}

/// What every lane of the subgroup knows about one half: the lanes that add, and for each bit of a key or an added value the lanes that set it.
struct Known {
    live: ValueId,
    lanes: ValueId,
    keys: Vec<(u32, ValueId)>,
    added: Vec<(u32, ValueId)>,
}

fn set_bits(ones: u32) -> impl Iterator<Item = u32> {
    (0..u32::BITS).filter(move |b| ones >> b & 1 != 0)
}

impl Put<'_, '_> {
    fn put(&mut self, ty: Ty, op: Op, owner: SliceOwner) -> ValueId {
        push_host_val_locked(self.host, self.block, self.offset, ty, op, owner)
    }

    fn int(&mut self, op: IntOp, args: &[ValueId]) -> ValueId {
        self.put(Ty::U32, Op::Int(op, Args::new(args)), self.owner)
    }

    fn test(&mut self, op: CmpOp, a: ValueId, b: ValueId) -> ValueId {
        self.put(Ty::BOOL, Op::Int(IntOp::Cmp { op, signed: false }, Args::new(&[a, b])), self.owner)
    }

    fn both(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.put(Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: a, rhs: Some(b) }), self.owner)
    }

    fn constant(&mut self, k: u32) -> ValueId {
        host_const_locked(self.host, self.consts, Ty::U32, u64::from(k))
    }

    /// The subgroup's lanes where `pred` holds.
    fn ballot(&mut self, pred: ValueId) -> ValueId {
        let all = self.put(Ty::V(Scalar::U32, 4), Op::Host(HostOp::SubgroupBallot { pred }), SliceOwner::Shared);
        self.put(Ty::U32, Op::Extract { value: all, index: 0 }, SliceOwner::Shared)
    }

    fn bit_ballots(&mut self, value: ValueId, ones: u32) -> Vec<(u32, ValueId)> {
        let zero = self.constant(0);
        set_bits(ones)
            .map(|bit| {
                let mask = self.constant(1 << bit);
                let own = self.int(IntOp::And, &[value, mask]);
                let set = self.test(CmpOp::Lt, zero, own);
                (bit, self.ballot(set))
            })
            .collect()
    }

    /// This half's dword index of `address`.
    fn dword(&mut self, address: ValueId, offset: u16) -> ValueId {
        let byte = match offset {
            0 => address,
            o => {
                let o = self.constant(u32::from(o));
                self.int(IntOp::Add, &[address, o])
            }
        };
        let two = self.constant(2);
        self.int(IntOp::Lshr, &[byte, two])
    }

    /// For each half, its adding lanes whose key equals this lane's `key` in every bit.
    fn equal_lanes(&mut self, key: ValueId, bits: u32, known: &[Known; 2]) -> [ValueId; 2] {
        let one = self.constant(1);
        let mine: Vec<ValueId> = set_bits(bits)
            .map(|bit| {
                let at = self.constant(bit);
                self.int(IntOp::Bfe { signed: true }, &[key, at, one])
            })
            .collect();
        [0, 1].map(|half: usize| {
            let k = &known[half];
            let mut differ = None;
            for (&own, &(_, theirs)) in mine.iter().zip(&k.keys) {
                let other = self.int(IntOp::Xor, &[own, theirs]);
                differ = Some(differ.map_or(other, |d| self.int(IntOp::Or, &[d, other])));
            }
            differ.map_or(k.lanes, |d| self.int(IntOp::AndN2, &[k.lanes, d]))
        })
    }

    /// What the lanes of `parts`, each a mask over one half, add together; `value` is this lane's own added value.
    fn sum(&mut self, parts: &[(usize, ValueId)], known: &[Known; 2], value: ValueId, added: Added) -> ValueId {
        let mut terms = Vec::new();
        for &(half, lanes) in parts {
            if !matches!(added, Added::Varying(_)) {
                terms.push(self.int(IntOp::PopCount, &[lanes]));
            }
            for &(bit, theirs) in &known[half].added {
                let set = self.int(IntOp::And, &[lanes, theirs]);
                let n = self.int(IntOp::PopCount, &[set]);
                let at = self.constant(bit);
                terms.push(self.int(IntOp::Shl, &[n, at]));
            }
        }
        let sum = terms.into_iter().reduce(|a, b| self.int(IntOp::Add, &[a, b])).unwrap_or_else(|| self.constant(0));
        if added == Added::Uniform { self.int(IntOp::Mul, &[sum, value]) } else { sum }
    }
}

/// One half's lanes against all lanes of the wave that add at their dword.
struct Sorted {
    live: ValueId,
    /// This lane is its dword's first of the wave.
    first: ValueId,
    /// What the lanes before it add, and what all add; the latter holds for a first lane only.
    before: ValueId,
    total: ValueId,
    /// The invocation that holds the dword's first lane, and for the high half whether that lane is of the low half.
    first_at: ValueId,
    first_is_low: Option<ValueId>,
}

fn known_half(p: &mut Put<'_, '_>, add: &BallotAdd, k: usize, words: u32) -> (Known, ValueId) {
    p.owner = OWNERS[k];
    let dword = p.dword(add.address[k], add.offsets[0]);
    let words = p.constant(words);
    let in_range = p.test(CmpOp::Lt, dword, words);
    let live = p.both(add.active[k], in_range);
    let lanes = p.ballot(live);
    let key = if add.keys.by_address { add.address[k] } else { dword };
    let keys = p.bit_ballots(key, add.keys.bits);
    let added = if let Added::Varying(ones) = add.keys.added { p.bit_ballots(add.added[k], ones) } else { Vec::new() };
    (Known { live, lanes, keys, added }, key)
}

fn sort_half(p: &mut Put<'_, '_>, add: &BallotAdd, k: usize, known: &[Known; 2], key: ValueId, below: ValueId) -> Sorted {
    p.owner = OWNERS[k];
    let zero = p.constant(0);
    let [low, high] = p.equal_lanes(key, add.keys.bits, known);
    let live = known[k].live;
    let (earlier, others) = if k == 0 {
        (vec![(0, p.int(IntOp::And, &[low, below]))], vec![(0, low), (1, high)])
    } else {
        (vec![(0, low), (1, p.int(IntOp::And, &[high, below]))], vec![(1, high)])
    };
    let before = p.sum(&earlier, known, add.added[k], add.keys.added);
    let total = p.sum(&others, known, add.added[k], add.keys.added);
    let any = earlier.iter().map(|e| e.1).reduce(|a, b| p.int(IntOp::Or, &[a, b])).expect("one or two masks");
    let none = p.test(CmpOp::Eq, any, zero);
    let first = p.both(live, none);
    // Both halves of an invocation read these values, whichever half's lane asks.
    p.owner = SliceOwner::Shared;
    let (served_by, first_is_low) = if k == 0 {
        (low, None)
    } else {
        let is_low = p.test(CmpOp::Lt, zero, low);
        (p.put(Ty::U32, Op::Select { condition: is_low, yes: low, no: high }, SliceOwner::Shared), Some(is_low))
    };
    let lsb = p.int(IntOp::FindLsb, &[served_by]);
    let last = p.constant(p.host.width.lanes() - 1);
    // A lane that is off may meet no lane; it reads some invocation and drops the value.
    let first_at = p.int(IntOp::And, &[lsb, last]);
    Sorted { live, first, before, total, first_at, first_is_low }
}

/// Serves the wave with one atomic per dword its lanes meet at, by the first of them, low half first, as one console instruction does:
/// no other wave adds between two of its lanes. Splits `pre` from `merge`; returns each half's atomic and results.
#[allow(clippy::too_many_arguments)]
pub(super) fn lower_ballot_add(
    host: &mut HostModule,
    consts: &mut LoweringConsts,
    entry_exec: ValueId,
    pre: BlockId,
    merge: BlockId,
    handoff: Handoff,
    add: BallotAdd,
    blocks: Option<&mut BlockRemapTracker>,
) -> Result<([ValueId; 2], [ValueId; 2]), V2Error> {
    let words = host.module.lds_bytes / 4;
    let offset = host.module.values[add.rmw.index()].offset;
    let exec = host.module.blocks[pre.0].exec;
    let zero = host_const_locked(host, consts, Ty::U32, 0);
    let sorted = {
        let p = &mut Put { host: &mut *host, consts, block: pre, offset, owner: SliceOwner::Shared };
        let [(low, low_key), (high, high_key)] = [0, 1].map(|k| known_half(p, &add, k, words));
        let known = [low, high];
        p.owner = SliceOwner::Shared;
        let one = p.constant(1);
        let me = p.put(Ty::U32, Op::Host(HostOp::SubgroupLocalId), SliceOwner::Shared);
        let bit = p.int(IntOp::Shl, &[one, me]);
        let below = p.int(IntOp::Sub, &[bit, one]);
        let of_low = sort_half(p, &add, 0, &known, low_key, below);
        let of_high = sort_half(p, &add, 1, &known, high_key, below);
        [of_low, of_high]
    };

    let edge = |to| Edge { to, exec };
    let low = BlockId(host.module.blocks.len());
    let (mid, high) = (BlockId(low.0 + 1), BlockId(low.0 + 2));
    host.module.blocks.push(Block::new(exec, Vec::new(), Terminator::Jump(edge(mid))));
    host.module.blocks.push(Block::new(exec, Vec::new(), Terminator::If { condition: sorted[1].first, yes: edge(high), no: edge(merge) }));
    host.module.blocks.push(Block::new(exec, Vec::new(), Terminator::Jump(edge(merge))));
    host.module.blocks[pre.0].terminator = Terminator::If { condition: sorted[0].first, yes: edge(low), no: edge(mid) };

    let mut atomics = [add.rmw; 2];
    let mut olds = [zero; 2];
    let mut entered = handoff.entry;
    for (k, (from, body, join)) in [(pre, low, mid), (mid, high, merge)].into_iter().enumerate() {
        let taken = push_host_val_locked(host, body, offset, Ty::Effect, Op::Phi(vec![(EdgeId { from, successor: 0 }, entered)]), SliceOwner::Shared);
        let access = MemAccess {
            after: EffectId(taken),
            address: Address::Lds { address: add.address[k], offsets: add.offsets },
            data: Args::new(&[sorted[k].total]),
            lanes: ExecMask(entry_exec),
            guard: None,
            ..add.access.clone()
        };
        if k == 0 {
            host.module.values[add.rmw.index()].op = Op::Mem(Box::new(access));
            host.module.values[add.rmw.index()].guard = None;
            host.module.blocks[body.0].instructions.push(add.rmw);
            // Each atomic is checked as an access of the half whose lane makes it.
            host.half_origin[add.rmw.index()] = HalfOrigin { guest: None, owner: OWNERS[0] };
        } else {
            atomics[1] = push_host_val_locked(host, body, offset, Ty::Effect, Op::Mem(Box::new(access)), OWNERS[1]);
        }
        let old = push_host_val_locked(host, body, offset, Ty::U32, Op::Loaded(EffectId(atomics[k])), OWNERS[k]);
        let arms = |taken: ValueId, skipped: ValueId| Op::Phi(vec![(EdgeId { from: body, successor: 0 }, taken), (EdgeId { from, successor: 1 }, skipped)]);
        entered = {
            let effect = insert_host_val_locked(host, join, 0, offset, Ty::Effect, arms(atomics[k], entered), SliceOwner::Shared);
            olds[k] = insert_host_val_locked(host, join, 1, offset, Ty::U32, arms(old, zero), SliceOwner::Shared);
            effect
        };
    }
    handoff.close(&mut host.module, merge, entered);

    let mut at = 3;
    let mut results = [zero; 2];
    for k in 0..2 {
        let mut place = |host: &mut HostModule, op: Op, owner: SliceOwner| {
            let id = insert_host_val_locked(host, merge, at, offset, Ty::U32, op, owner);
            at += 1;
            id
        };
        let s = &sorted[k];
        let read = |value: ValueId| Op::Host(HostOp::Shuffle { kind: ShuffleKind::Idx, value, lane: s.first_at });
        let mut old = place(host, read(olds[k]), SliceOwner::Shared);
        if let Some(condition) = s.first_is_low {
            let of_low = place(host, read(olds[0]), SliceOwner::Shared);
            old = place(host, Op::Select { condition, yes: of_low, no: old }, SliceOwner::Shared);
        }
        let own = place(host, Op::Int(IntOp::Add, Args::new(&[old, s.before])), OWNERS[k]);
        let kept = Op::Select { condition: s.live, yes: own, no: zero };
        results[k] = match add.loaded[k] {
            None => place(host, kept, OWNERS[k]),
            Some(id) => {
                host.module.values[id.index()].op = kept;
                host.module.values[id.index()].guard = None;
                host.module.blocks[merge.0].instructions.insert(at, id);
                at += 1;
                id
            }
        };
    }

    for (header, body, join) in [(pre, low, mid), (mid, high, merge)] {
        let node = StructuredNode::If { header, yes: vec![StructuredNode::Block(body)], no: Vec::new(), merge: join };
        if !replace_pre_with_if_in_regions(&mut host.module.regions, header, node, join) {
            return Err(refuse(Phase::Wave, "coalesced add block missing from structured regions"));
        }
    }
    note_host_block_split(host, pre, &[merge, low, mid, high], merge, blocks);
    Ok((atomics, results))
}

