use super::consumers::Lowering;
use super::leaves::{Carrier, SlotOf};
use super::places::{LeafCx, Places};
use super::range::{const_u32, u32_range};
use super::record_leaves::RecordLeaves;
use super::{owner_of, pair_if_twins, refuse_at};
use crate::v2::contracts::{D3_OOB_SENTINEL_DWORD, V2Error, WaveModel};
use crate::v2::host::{DescFlags, DescRepr, HostModule, SliceOwner, fixed_byte, unshifted_load};
use crate::v2::ir::{
    Address, Args, BoolOp, CmpOp, FxMap, HostOp, IntOp, MemOp, MemSpace, Op, Ty, Value, ValueId,
};
use crate::v2::opt::post::alloc_value;
use crate::v2::schedule::access_extent;
use vesuvite_gpu_abi::view_record::NULL_SLOT;

mod root_bound;

const D3_OOB_SENTINEL_BYTE: u32 = D3_OOB_SENTINEL_DWORD << 2;
const D3_MAX_IN_RANGE_BYTE: u32 = D3_OOB_SENTINEL_BYTE | 3;

/// What raw accesses share.
#[derive(Default)]
pub(super) struct RawState {
    /// The values each load gives.
    loaded_of: FxMap<ValueId, Vec<ValueId>>,
    /// What takes the place of a value whose load reads zeros out of bounds.
    pub(super) loaded_replacements: FxMap<ValueId, ValueId>,
    /// By slot and length, the slot that is safe to read.
    safe_slots: FxMap<(ValueId, ValueId), ValueId>,
}

impl RawState {
    pub(super) fn new(loaded_of: FxMap<ValueId, Vec<ValueId>>) -> Self {
        Self { loaded_of, ..Self::default() }
    }

    pub(super) fn start_block(&mut self) {
        self.safe_slots.clear();
    }

    pub(super) fn emitter<'a>(
        &'a mut self,
        host: &'a mut HostModule,
        places: &'a mut Places,
        leaves: &'a mut RecordLeaves,
        anchor: ValueId,
        paired: bool,
    ) -> RawEmit<'a> {
        RawEmit { cx: LeafCx::at(host, places, anchor), leaves, safe_slots: &mut self.safe_slots, paired }
    }
}

#[derive(Clone, Copy)]
struct BranchlessSlotLoad {
    read_only: bool,
}

pub(super) struct RawEmit<'a> {
    cx: LeafCx<'a>,
    leaves: &'a mut RecordLeaves,
    safe_slots: &'a mut FxMap<(ValueId, ValueId), ValueId>,
    paired: bool,
}

impl RawEmit<'_> {
    fn emit(&mut self, ty: Ty, op: Op, owner: SliceOwner) -> ValueId {
        self.cx.before(ty, op, owner)
    }

    fn const_u32(&mut self, val: u32) -> ValueId {
        self.cx.const_u32(val)
    }

    fn const_u32_owned(&mut self, val: u32, owner: SliceOwner) -> ValueId {
        if owner == SliceOwner::Shared {
            self.const_u32(val)
        } else {
            self.emit(Ty::U32, Op::Bits(u64::from(val)), owner)
        }
    }

    fn const_bool(&mut self, val: bool, owner: SliceOwner) -> ValueId {
        self.emit(Ty::BOOL, Op::Bits(u64::from(val)), owner)
    }

    fn is_shared_or_unpaired(&self, v: ValueId) -> bool {
        !self.paired || owner_of(self.cx.host, v) == SliceOwner::Shared
    }

    fn is_shared_zero(&self, v: ValueId) -> bool {
        self.is_shared_or_unpaired(v) && const_u32(self.cx.host, v) == Some(0)
    }

    fn is_const_false(&self, v: ValueId) -> bool {
        let Some(val) = self.cx.host.module.values.get(v.index()) else {
            return false;
        };
        val.ty == Ty::BOOL && val.guard.is_none() && val.op == Op::Bits(0)
    }

    fn add_const_parts(&self, v: ValueId, owner: SliceOwner) -> Option<(ValueId, u32)> {
        let val = self.cx.host.module.values.get(v.index())?;
        if val.ty != Ty::U32 || val.guard.is_some() {
            return None;
        }
        let Op::Int(IntOp::Add, args) = &val.op else { return None };
        let &[a, b] = args.as_slice() else { return None };
        let (base, k) = match (const_u32(self.cx.host, a), const_u32(self.cx.host, b)) {
            (None, Some(k)) if k > 0 => (a, k),
            (Some(k), None) if k > 0 => (b, k),
            _ => return None,
        };
        if self.paired {
            let bo = owner_of(self.cx.host, base);
            if bo != SliceOwner::Shared && bo != owner {
                return None;
            }
        }
        Some((base, k))
    }

    fn int2(&mut self, op: IntOp, ty: Ty, a: ValueId, b: ValueId, owner: SliceOwner) -> ValueId {
        self.emit(ty, Op::Int(op, Args::new(&[a, b])), owner)
    }

    fn cmp(&mut self, op: CmpOp, a: ValueId, b: ValueId, owner: SliceOwner) -> ValueId {
        self.int2(IntOp::Cmp { op, signed: false }, Ty::BOOL, a, b, owner)
    }

    fn bool_and(&mut self, lhs: ValueId, rhs: ValueId, owner: SliceOwner) -> ValueId {
        self.emit(
            Ty::BOOL,
            Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs, rhs: Some(rhs) }),
            owner,
        )
    }

    fn fold_and<const N: usize>(
        &mut self,
        conds: [Option<ValueId>; N],
        owner: SliceOwner,
    ) -> Option<ValueId> {
        let mut acc: Option<ValueId> = None;
        for cond in conds.into_iter().flatten() {
            acc = Some(match acc {
                None => cond,
                Some(prev) => self.bool_and(prev, cond, owner),
            });
        }
        acc
    }

    fn safe_ro_slot(&mut self, slot: ValueId, len: ValueId, zero: ValueId, null: ValueId) -> ValueId {
        if let Some(&existing) = self.safe_slots.get(&(slot, len)) {
            return existing;
        }
        let slot_owner = owner_of(self.cx.host, slot);
        let empty = self.cmp(CmpOp::Eq, len, zero, slot_owner);
        let safe = self.emit(
            Ty::U32,
            Op::Select { condition: empty, yes: null, no: slot },
            slot_owner,
        );
        self.safe_slots.insert((slot, len), safe);
        safe
    }

    pub(super) fn byte_offset(
        &mut self,
        offset: Option<ValueId>,
        soffset: Option<ValueId>,
        constant: i32,
        owner: SliceOwner,
    ) -> (ValueId, Option<ValueId>) {
        let offset = offset.filter(|&v| !self.is_shared_zero(v));
        let soffset = soffset.filter(|&v| !self.is_shared_zero(v));
        let mut fits: Option<ValueId> = None;
        let acc = match (offset, soffset) {
            (None, None) => None,
            (Some(a), None) | (None, Some(a)) => Some(a),
            (Some(a), Some(x)) => {
                if let (Some(ca), Some(cx)) = (const_u32(self.cx.host, a), const_u32(self.cx.host, x)) {
                    let sum64 = u64::from(ca) + u64::from(cx);
                    if sum64 > u64::from(u32::MAX) {
                        fits = Some(self.const_bool(false, owner));
                    }
                    Some(self.const_u32_owned(sum64 as u32, owner))
                } else {
                    let r_a = u32_range(self.cx.host, a);
                    let r_x = u32_range(self.cx.host, x);
                    let sum = self.int2(IntOp::Add, Ty::U32, a, x, owner);
                    if u64::from(r_a.hi) + u64::from(r_x.hi) > u64::from(u32::MAX) {
                        fits = Some(self.cmp(CmpOp::Ge, sum, x, owner));
                    }
                    Some(sum)
                }
            }
        };
        let byte = match acc {
            None => {
                if constant < 0 {
                    fits = Some(self.const_bool(false, owner));
                }
                self.const_u32_owned(constant as u32, owner)
            }
            Some(a) if constant == 0 => a,
            Some(a) => {
                if let Some(ca) = const_u32(self.cx.host, a) {
                    let exact = i64::from(ca) + i64::from(constant);
                    if !(0..=i64::from(u32::MAX)).contains(&exact) {
                        fits = Some(self.const_bool(false, owner));
                    }
                    self.const_u32_owned(exact as u32, owner)
                } else if constant > 0
                    && let Some((base, k)) = self.add_const_parts(a, owner)
                    && u64::from(u32_range(self.cx.host, base).hi) + u64::from(k) + u64::from(constant as u32)
                        <= u64::from(u32::MAX)
                {
                    let total = self.const_u32(k + constant as u32);
                    self.int2(IntOp::Add, Ty::U32, base, total, owner)
                } else {
                    let r_a = u32_range(self.cx.host, a);
                    let k = self.const_u32(constant as u32);
                    let sum = self.int2(IntOp::Add, Ty::U32, a, k, owner);
                    let check_op = if constant > 0 {
                        (u64::from(r_a.hi) + u64::from(constant as u32) > u64::from(u32::MAX))
                            .then_some(CmpOp::Ge)
                    } else {
                        (r_a.lo < constant.unsigned_abs()).then_some(CmpOp::Le)
                    };
                    if let Some(cmp_op) = check_op {
                        let ok = self.cmp(cmp_op, sum, a, owner);
                        fits = Some(match fits {
                            None => ok,
                            Some(prev) => self.bool_and(prev, ok, owner),
                        });
                    }
                    sum
                }
            }
        };
        (byte, fits)
    }

    fn emit_raw_slot_chain(&mut self, inp: SlotInputs) -> Result<SlotOutputs, V2Error> {
        let idx_const = inp.index.and_then(|idx| {
            self.is_shared_or_unpaired(idx).then(|| const_u32(self.cx.host, idx)).flatten()
        });
        let effective_index = match (inp.index, idx_const) {
            (Some(_), Some(0)) => None,
            (idx, _) => idx,
        };
        let zero_byte = inp.offset.is_none_or(|v| self.is_shared_zero(v))
            && inp.soffset.is_none_or(|v| self.is_shared_zero(v))
            && inp.constant == 0;
        let (mut byte, carried) = if effective_index.is_some() && zero_byte {
            (ValueId(0), None)
        } else {
            self.byte_offset(inp.offset, inp.soffset, inp.constant, inp.owner)
        };

        let mut stride_meta = None;
        let indexed_ok = if let Some(idx) = effective_index {
            let stride = self.leaves.stride(&mut self.cx, inp.view)?;
            stride_meta = Some(stride);
            let byte_is_zero = zero_byte || self.is_shared_zero(byte);
            if idx_const == Some(1) {
                if byte_is_zero {
                    byte = stride;
                    None
                } else {
                    let sum = self.int2(IntOp::Add, Ty::U32, stride, byte, inp.owner);
                    let no_carry = self.cmp(CmpOp::Ge, sum, stride, inp.owner);
                    byte = sum;
                    Some(no_carry)
                }
            } else {
                let prod_lo = self.int2(IntOp::Mul, Ty::U32, idx, stride, inp.owner);
                let prod_hi =
                    self.int2(IntOp::MulHi { signed: false }, Ty::U32, idx, stride, inp.owner);
                let zero = self.const_u32(0);
                let fits = self.cmp(CmpOp::Eq, prod_hi, zero, inp.owner);
                if byte_is_zero {
                    byte = prod_lo;
                    Some(fits)
                } else {
                    let sum = self.int2(IntOp::Add, Ty::U32, prod_lo, byte, inp.owner);
                    let no_carry = self.cmp(CmpOp::Ge, sum, prod_lo, inp.owner);
                    byte = sum;
                    Some(self.bool_and(fits, no_carry, inp.owner))
                }
            }
        } else {
            None
        };

        let shift_meta = self.leaves.start(&mut self.cx, inp.view, inp.shift_zero);
        let shifted_ok = if let Some(shift) = shift_meta {
            if self.is_shared_zero(byte) {
                byte = shift;
                None
            } else {
                let byte_hi = u32_range(self.cx.host, byte).hi;
                let shift_hi = u32_range(self.cx.host, shift).hi;
                let byte_shifted = self.int2(IntOp::Add, Ty::U32, byte, shift, inp.owner);
                byte = byte_shifted;
                if u64::from(byte_hi) + u64::from(shift_hi) > u64::from(u32::MAX) {
                    Some(self.cmp(CmpOp::Ge, byte_shifted, shift, inp.owner))
                } else {
                    None
                }
            }
        } else {
            None
        };

        let in_view = self.fold_and([carried, indexed_ok, shifted_ok], inp.owner);

        Ok(if inp.uses_rba2 {
            let mut new_guard = inp.guard;
            let final_byte = if let Some(iv) = in_view
                && self.is_shared_or_unpaired(iv)
                && self.is_const_false(iv)
            {
                self.const_u32_owned(D3_OOB_SENTINEL_BYTE, inp.owner)
            } else {
                let byte_range = u32_range(self.cx.host, byte);
                if byte_range.lo >= D3_OOB_SENTINEL_BYTE {
                    self.const_u32_owned(D3_OOB_SENTINEL_BYTE, inp.owner)
                } else {
                    let clamped_byte = if byte_range.hi <= D3_MAX_IN_RANGE_BYTE {
                        byte
                    } else {
                        let sb = self.const_u32(D3_OOB_SENTINEL_BYTE);
                        self.int2(IntOp::Min { signed: false }, Ty::U32, byte, sb, inp.owner)
                    };
                    match (in_view, new_guard) {
                        (Some(iv), Some(g)) if inp.branchless_d3 => {
                            new_guard = Some(self.bool_and(g, iv, inp.owner));
                            clamped_byte
                        }
                        (Some(iv), _) => {
                            let sb = self.const_u32(D3_OOB_SENTINEL_BYTE);
                            self.emit(
                                Ty::U32,
                                Op::Select { condition: iv, yes: clamped_byte, no: sb },
                                inp.owner,
                            )
                        }
                        (None, _) => clamped_byte,
                    }
                }
            };
            SlotOutputs {
                slot: inp.slot,
                byte: final_byte,
                guard: new_guard,
                load_ok: None,
                shift_meta,
                stride_meta,
                buf_len: None,
            }
        } else {
            let len = self.cx.buffer_len(inp.desc, inp.slot);
            let two = self.const_u32(2);
            let dword = self.int2(IntOp::Lshr, Ty::U32, byte, two, inp.owner);
            let in_bounds = match inp.op {
                MemOp::Atomic { .. } => {
                    let checked_val = inp.bytes.div_ceil(4);
                    let dword_hi = u32_range(self.cx.host, dword).hi;
                    let checked = self.const_u32(checked_val);
                    let last = self.int2(IntOp::Add, Ty::U32, dword, checked, inp.owner);
                    let fits_len = self.cmp(CmpOp::Le, last, len, inp.owner);
                    if u64::from(dword_hi) + u64::from(checked_val) > u64::from(u32::MAX) {
                        let no_wrap = self.cmp(CmpOp::Ge, last, dword, inp.owner);
                        self.bool_and(no_wrap, fits_len, inp.owner)
                    } else {
                        fits_len
                    }
                }
                _ => self.cmp(CmpOp::Lt, dword, len, inp.owner),
            };
            let bounds_ok = match in_view {
                Some(iv) => self.bool_and(iv, in_bounds, inp.owner),
                None => in_bounds,
            };
            if let Some(bl) = inp.branchless {
                let zero = self.const_u32(0);
                let null = self.const_u32(NULL_SLOT);
                let safe_slot = if bl.read_only {
                    let s = self.safe_ro_slot(inp.slot, len, zero, null);
                    let flags = self.cx.flags(inp.slot);
                    self.cx.add_flags(s, flags);
                    s
                } else {
                    self.emit(
                        Ty::U32,
                        Op::Select { condition: bounds_ok, yes: inp.slot, no: null },
                        inp.owner,
                    )
                };
                let safe_byte = self.emit(
                    Ty::U32,
                    Op::Select { condition: bounds_ok, yes: byte, no: zero },
                    inp.owner,
                );
                SlotOutputs {
                    slot: safe_slot,
                    byte: safe_byte,
                    guard: inp.guard,
                    load_ok: Some(bounds_ok),
                    shift_meta,
                    stride_meta,
                    buf_len: Some(len),
                }
            } else {
                let new_guard = match inp.guard {
                    Some(g) => self.bool_and(g, bounds_ok, inp.owner),
                    None => bounds_ok,
                };
                SlotOutputs {
                    slot: inp.slot,
                    byte,
                    guard: Some(new_guard),
                    load_ok: None,
                    shift_meta,
                    stride_meta,
                    buf_len: Some(len),
                }
            }
        })
    }

    /// The byte an access names, with no look at whether the sum wraps.
    fn unchecked_byte(&mut self, inp: &BdaInputs) -> ValueId {
        let parts: Vec<ValueId> = [inp.offset, inp.soffset].into_iter().flatten().filter(|&v| !self.is_shared_zero(v)).collect();
        let mut byte = None;
        for part in parts {
            byte = Some(match byte {
                None => part,
                Some(sum) => self.int2(IntOp::Add, Ty::U32, sum, part, inp.owner),
            });
        }
        match byte {
            None => self.const_u32_owned(inp.constant as u32, inp.owner),
            Some(byte) if inp.constant == 0 => byte,
            Some(byte) => {
                let constant = self.const_u32(inp.constant as u32);
                self.int2(IntOp::Add, Ty::U32, byte, constant, inp.owner)
            }
        }
    }

    fn emit_raw_bda_chain(&mut self, inp: BdaInputs) -> BdaOutputs {
        // Like the console's own view of it: 2^32 - 1 records, and no lane that reads leaves the memory behind it.
        let byte = self.root_byte(&inp);
        BdaOutputs { base: inp.view.word, byte, guard: inp.guard.filter(|&g| !below_by_constants(self.cx.host, g)) }
    }
}

/// `v` says that one constant is below another, as the title's check of a fixed offset against a root view's 2^32 - 1 records does.
fn below_by_constants(host: &HostModule, v: ValueId) -> bool {
    let value = |v: ValueId| Some(&host.module.values[v.index()]).filter(|v| v.guard.is_none()).map(|v| &v.op);
    let constant = |v: ValueId| match value(v)? {
        Op::Bits(k) => Some(*k),
        Op::Compose(halves) if host.module.values[v.index()].ty == Ty::U64 => match halves[..] {
            [low, high] => Some(u64::from(const_u32(host, low)?) | u64::from(const_u32(host, high)?) << 32),
            _ => None,
        },
        _ => None,
    };
    match value(v) {
        Some(Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, args)) => match *args.as_slice() {
            [a, b] => constant(a).zip(constant(b)).is_some_and(|(a, b)| a < b),
            _ => false,
        },
        _ => false,
    }
}

struct SlotInputs {
    desc: ValueId,
    view: Carrier,
    slot: ValueId,
    index: Option<ValueId>,
    offset: Option<ValueId>,
    soffset: Option<ValueId>,
    constant: i32,
    guard: Option<ValueId>,
    op: MemOp,
    bytes: u32,
    shift_zero: bool,
    uses_rba2: bool,
    branchless_d3: bool,
    branchless: Option<BranchlessSlotLoad>,
    owner: SliceOwner,
}

#[derive(Clone, Copy)]
struct SlotOutputs {
    slot: ValueId,
    byte: ValueId,
    guard: Option<ValueId>,
    load_ok: Option<ValueId>,
    shift_meta: Option<ValueId>,
    stride_meta: Option<ValueId>,
    buf_len: Option<ValueId>,
}

struct BdaInputs {
    view: Carrier,
    offset: Option<ValueId>,
    soffset: Option<ValueId>,
    /// The other half's `offset` and `soffset`, if it reads too: what is made for one half is made for both.
    twin: [Option<ValueId>; 2],
    constant: i32,
    guard: Option<ValueId>,
    bytes: u32,
    owner: SliceOwner,
}

struct BdaOutputs {
    base: ValueId,
    byte: ValueId,
    guard: Option<ValueId>,
}

fn resolve_pair_owner<const N: usize>(
    host: &HostModule,
    desc: ValueId,
    carrier_lo: ValueId,
    carrier_hi: ValueId,
    operands: [Option<ValueId>; N],
) -> Result<(SliceOwner, Option<[Option<ValueId>; N]>), V2Error> {
    if host.half_origin.is_empty() {
        return Ok((SliceOwner::Shared, None));
    }
    if host.lowering_meta.single_owner_values {
        let owner = [Some(desc), Some(carrier_lo)]
            .into_iter()
            .chain(operands)
            .flatten()
            .map(|u| owner_of(host, u))
            .find(|&o| o != SliceOwner::Shared)
            .unwrap_or(SliceOwner::Shared);
        return Ok((owner, None));
    }
    let any_slice0 = owner_of(host, desc) == SliceOwner::Slice(0)
        || owner_of(host, carrier_lo) == SliceOwner::Slice(0)
        || operands.iter().flatten().any(|&u| owner_of(host, u) == SliceOwner::Slice(0));
    if !any_slice0 {
        return Ok((owner_of(host, desc), None));
    }
    let mut can_pair = owner_of(host, carrier_hi) != SliceOwner::Slice(0);
    let mut high_operands = [None; N];
    for (high, low) in high_operands.iter_mut().zip(operands) {
        if let Some(low) = low {
            let resolved = host.try_high_of(low)?;
            can_pair &= owner_of(host, low) != SliceOwner::Slice(0)
                || owner_of(host, resolved) != SliceOwner::Slice(0);
            *high = Some(resolved);
        }
    }
    Ok((SliceOwner::Slice(0), can_pair.then_some(high_operands)))
}

/// A load planned by address: from the view's own memory, whoever its predicate leaves out.
pub(super) fn lower_constants(host: &mut HostModule, id: ValueId, low: &mut Lowering<'_>) -> Result<(), V2Error> {
    let lost = refuse_at(host.module.values[id.index()].offset, "load by address of what is not constants at a fixed offset");
    let Op::Mem(a) = &host.module.values[id.index()].op else { return Err(lost) };
    let (Some(desc), Some(byte)) = (a.descriptor, fixed_byte(&host.module, a)) else { return Err(lost) };
    let Ok(constant) = i32::try_from(byte) else { return Err(lost) };
    let address = low.leaves.constants(&mut LeafCx::at(host, low.places, id), desc)?;
    if let Op::Mem(a) = &mut host.module.values[id.index()].op {
        a.descriptor = None;
        a.address = Address::Pointer { address, offset: None, constant };
    }
    Ok(())
}

pub(super) fn lower_raw_buffer_mem(
    host: &mut HostModule,
    id: ValueId,
    desc: ValueId,
    view: Carrier,
    low: &mut Lowering<'_>,
) -> Result<(), V2Error> {
    let repr = host.mem_meta.desc_repr[desc.index()];
    let (op, addr_index, addr_offset, addr_soffset, addr_const, guard, bytes, shift_zero) = {
        let Op::Mem(a) = &host.module.values[id.index()].op else { return Ok(()) };
        if !matches!(a.op, MemOp::Load | MemOp::Store | MemOp::Atomic { .. })
            || !matches!(a.space, MemSpace::Buffer | MemSpace::Scalar)
            || a.format.is_some()
        {
            return Ok(());
        }
        let Address::Offset { index, offset, soffset, constant } = a.address else { return Ok(()) };
        let data_ty = a.data.as_slice().first().map(|&v| host.module.values[v.index()].ty);
        let (bytes, _) = access_extent(a, data_ty);
        (a.op, index, offset, soffset, constant, a.guard, bytes, unshifted_load(&host.module, a))
    };

    let d_hi = low.carriers.high.get(&desc).copied();
    let view_hi = d_hi.and_then(|dh| low.carriers.of[dh.index()]).unwrap_or(view);

    match repr {
        Some(DescRepr::Slot) => {
            let (op_owner, hi_operands) = resolve_pair_owner(
                host,
                desc,
                view.word,
                view_hi.word,
                [addr_index, addr_offset, addr_soffset, guard],
            )?;
            let emit_hi = hi_operands.is_some();
            let desc_hi = emit_hi.then(|| host.try_high_of(desc)).transpose()?;
            let mut cx = LeafCx::at(host, low.places, id);
            let slot = low.leaves.slot(&mut cx, view, SlotOf::View);
            let slot_hi = if view_hi == view { slot } else { low.leaves.slot(&mut cx, view_hi, SlotOf::View) };
            let orig_flags = cx.flags(desc);
            cx.add_flags(slot, orig_flags);
            if let Some(dh) = d_hi {
                let hi_flags = cx.flags(dh);
                cx.add_flags(slot_hi, hi_flags);
            }
            let uses_rba2 = host.mem_meta.mem_plan.get(&id).is_some_and(|p| p.uses_rba2());
            let branchless_d3 = host.mem_meta.mem_plan.get(&id).is_some_and(|p| p.branchless_d3)
                && !emit_hi
                && (host.model != WaveModel::LanePairs
                    || !matches!(host.origin_of(id).map(|o| o.owner), Some(SliceOwner::Slice(_))));
            // Same-slot byte-0 OOB redirect (`safe_ro_slot`) is only race-free when the entire
            // module has zero buffer/flat/typed-buffer writes (`host.mem_meta.read_only_buffers`).
            // Otherwise a UAV write can alias an SRV/CBV backing buffer (F533) and race with an
            // OOB read redirected to byte 0 of `inp.slot`.
            let same_slot_ro = host.mem_meta.read_only_buffers;
            let uniform_slot = orig_flags.contains(DescFlags::UNIFORM_SLOT)
                || (emit_hi
                    && d_hi.is_some_and(|dh| {
                        host.mem_meta.desc_flags[dh.index()].contains(DescFlags::UNIFORM_SLOT)
                    }));
            let branchless = (!uses_rba2 && op == MemOp::Load && (same_slot_ro || !uniform_slot))
                .then_some(BranchlessSlotLoad { read_only: same_slot_ro });
            let (lo, hi) = {
                let mut emitter = low.raw.emitter(host, low.places, low.leaves, id, emit_hi);
                let lo = emitter.emit_raw_slot_chain(SlotInputs {
                    desc,
                    view,
                    slot,
                    index: addr_index,
                    offset: addr_offset,
                    soffset: addr_soffset,
                    constant: addr_const,
                    guard,
                    op,
                    bytes,
                    shift_zero,
                    uses_rba2,
                    branchless_d3,
                    branchless,
                    owner: op_owner,
                })?;
                let hi = hi_operands.zip(desc_hi)
                    .map(|([idx_hi, off_hi, soff_hi, guard_hi], desc_hi)| {
                        emitter.emit_raw_slot_chain(SlotInputs {
                            desc: desc_hi,
                            view: view_hi,
                            slot: slot_hi,
                            index: idx_hi,
                            offset: off_hi,
                            soffset: soff_hi,
                            constant: addr_const,
                            guard: guard_hi,
                            op,
                            bytes,
                            shift_zero,
                            uses_rba2,
                            branchless_d3: false,
                            branchless,
                            owner: SliceOwner::Slice(1),
                        })
                    })
                    .transpose()?;
                (lo, hi)
            };
            if let Some(hi) = hi {
                pair_if_twins(host, lo.slot, hi.slot);
                pair_if_twins(host, lo.byte, hi.byte);
                if let (Some(lg), Some(hg)) = (lo.guard, hi.guard) {
                    pair_if_twins(host, lg, hg);
                }
                if let (Some(lok), Some(hok)) = (lo.load_ok, hi.load_ok) {
                    pair_if_twins(host, lok, hok);
                }
                if let (Some(ls), Some(hs)) = (lo.shift_meta, hi.shift_meta) {
                    pair_if_twins(host, ls, hs);
                }
                if let (Some(ls), Some(hs)) = (lo.stride_meta, hi.stride_meta) {
                    pair_if_twins(host, ls, hs);
                }
                if let (Some(ll), Some(hl)) = (lo.buf_len, hi.buf_len) {
                    pair_if_twins(host, ll, hl);
                }
            }
            if let Op::Mem(a) = &mut host.module.values[id.index()].op {
                a.descriptor = None;
                a.address = Address::BufferSlot { slot: lo.slot, byte: lo.byte };
                a.guard = lo.guard;
            }
            if let Some(lo_ok) = lo.load_ok
                && let Some(loaded_ids) = low.raw.loaded_of.get(&id)
            {
                let hi_ok = hi.as_ref().and_then(|h| h.load_ok);
                let mut created_lo: Vec<(ValueId, ValueId)> = Vec::new();
                for &lv in loaded_ids {
                    let (lv_offset, lv_ty) = {
                        let v = &host.module.values[lv.index()];
                        (v.offset, v.ty)
                    };
                    let lv_owner = owner_of(host, lv);
                    let ok = if lv_owner == SliceOwner::Slice(1) {
                        hi_ok.unwrap_or(lo_ok)
                    } else {
                        lo_ok
                    };
                    let masked_owner = if lv_owner != SliceOwner::Shared {
                        lv_owner
                    } else {
                        owner_of(host, ok)
                    };
                    let zero = LeafCx::at(host, low.places, lv).entry_zero(lv_ty);
                    let masked = alloc_value(
                        host,
                        Value {
                            offset: lv_offset,
                            ty: lv_ty,
                            op: Op::Select { condition: ok, yes: lv, no: zero },
                            guard: None,
                        },
                        masked_owner,
                    );
                    low.places.put_after(lv, masked);
                    low.raw.loaded_replacements.insert(lv, masked);
                    if lv_owner == SliceOwner::Slice(0) {
                        created_lo.push((lv, masked));
                    }
                }
                for (lv, masked_lo) in created_lo {
                    if let Some(&lv_hi) = low.carriers.high.get(&lv)
                        && let Some(&masked_hi) = low.raw.loaded_replacements.get(&lv_hi)
                    {
                        pair_if_twins(host, masked_lo, masked_hi);
                    }
                }
            }
        }
        Some(DescRepr::Bda) => {
            if addr_index.is_some() {
                return Ok(());
            }
            let (op_owner, hi_operands) = resolve_pair_owner(
                host,
                desc,
                view.word,
                view_hi.word,
                [addr_offset, addr_soffset, guard],
            )?;
            let (lo, hi) = {
                let mut emitter = low.raw.emitter(host, low.places, low.leaves, id, hi_operands.is_some());
                let lo = emitter.emit_raw_bda_chain(BdaInputs {
                    view,
                    offset: addr_offset,
                    soffset: addr_soffset,
                    twin: hi_operands.map_or([None; 2], |[offset, soffset, _]| [offset, soffset]),
                    constant: addr_const,
                    guard,
                    bytes,
                    owner: op_owner,
                });
                let hi = hi_operands.map(|[off_hi, soff_hi, guard_hi]| {
                    emitter.emit_raw_bda_chain(BdaInputs {
                        view: view_hi,
                        offset: off_hi,
                        soffset: soff_hi,
                        twin: [addr_offset, addr_soffset],
                        constant: addr_const,
                        guard: guard_hi,
                        bytes,
                        owner: SliceOwner::Slice(1),
                    })
                });
                (lo, hi)
            };
            let zero_offset = const_u32(host, lo.byte) == Some(0)
                && hi.as_ref().is_none_or(|h| const_u32(host, h.byte) == Some(0));
            if let Some(hi) = hi {
                pair_if_twins(host, lo.base, hi.base);
                if !zero_offset {
                    pair_if_twins(host, lo.byte, hi.byte);
                }
                if let (Some(lo), Some(hi)) = (lo.guard, hi.guard) {
                    pair_if_twins(host, lo, hi);
                }
            }
            if let Op::Mem(a) = &mut host.module.values[id.index()].op {
                a.descriptor = None;
                a.address = Address::Pointer {
                    address: lo.base,
                    offset: (!zero_offset).then_some(lo.byte),
                    constant: 0,
                };
                a.guard = lo.guard;
            }
        }
        None => {}
    }
    Ok(())
}
