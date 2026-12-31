use super::*;

/// Nodes an unlaunched-lane evaluation may visit.
pub(super) const UNLAUNCHED_NODES: usize = 512;
/// Maximum mutual recursion depth of [`Unlaunched::value`] and [`Unlaunched::high_at`].
pub(super) const UNLAUNCHED_DEPTH: usize = 128;

/// Threads in a compute workgroup.
pub(super) fn group_threads(m: &Module) -> Option<u32> {
    m.workgroup_size.and_then(|d| d.into_iter().try_fold(1u32, u32::checked_mul)).filter(|&n| n > 0)
}

/// The first guest lane `r` from which a wave never launches lanes `r..`: 32 for a graphics Wave64 half, `n % lanes` for a compute group of `n` threads.
pub(in crate::v2) fn unlaunched_from(m: &Module) -> Option<u32> {
    if !compute(m.stage) {
        return (m.guest == Width::W64).then_some(32);
    }
    let r = group_threads(m)? % m.guest.lanes();
    (r != 0).then_some(r)
}

/// A compute group whose last wave is partial while earlier waves launch every lane: an unlaunched-lane read differs by wave.
pub(in crate::v2) fn later_waves_launch(m: &Module) -> bool {
    compute(m.stage) && group_threads(m).is_some_and(|n| n > m.guest.lanes() && n % m.guest.lanes() != 0)
}

/// The host runs the group as whole host subgroups, so every guest lane position exists in every one.
pub(in crate::v2) fn hosted_whole(m: &Module, model: WaveModel) -> bool {
    let Some(n) = group_threads(m) else { return false };
    match model {
        WaveModel::LanePairs => true,
        WaveModel::IndependentHalves | WaveModel::SplitExchange => n % 32 == 0,
        WaveModel::WidthIndependent => n % 64 == 0,
        WaveModel::Native(_) => whole_waves(m),
        // No operation of a thread module reads another lane, so nothing may rely on one.
        WaveModel::LowHalfLaunched | WaveModel::Threads => false,
    }
}

/// A native or low-half route whose host may run no invocation for a guest lane a lane read names: any pixel wave, or a partial compute wave.
pub(in crate::v2) fn host_may_lack(m: &Module, model: WaveModel) -> bool {
    match model {
        WaveModel::LowHalfLaunched => true,
        WaveModel::Native(_) => m.stage == HwStage::Ps || (compute(m.stage) && !hosted_whole(m, model)),
        WaveModel::WidthIndependent
        | WaveModel::IndependentHalves
        | WaveModel::LanePairs
        | WaveModel::SplitExchange
        | WaveModel::Threads => false,
    }
}

/// `ReadLane(x, k)` of a constant lane `k >= r` ([`unlaunched_from`]): a lane no host invocation of that wave holds, and `k`.
fn reads_unlaunched_lane(m: &Module, id: ValueId) -> Option<(ValueId, u32)> {
    let r = unlaunched_from(m)?;
    let Some(Op::Lane(LaneOp::Read, a)) = m.values.get(id.index()).map(|v| &v.op) else {
        return None;
    };
    let &[source, index] = a.as_slice() else { return None };
    let k = (bits_of(m, index)? & u64::from(m.guest.lanes() - 1)) as u32;
    (k >= r).then_some((source, k))
}

/// The never-launched lanes `w..` whose common constant is lane `k`'s: from `k`'s aligned 32-lane group when no lane of it launched, so exchanges inside 32-lane groups stay closed.
fn unlaunched_window(m: &Module, k: u32) -> Option<u32> {
    let r = unlaunched_from(m)?;
    (k >= r && k < m.guest.lanes()).then_some(if k & !31 >= r { k & !31 } else { r })
}

/// The constant `x` holds in never-launched lane `lane` ([`unlaunched_window`]); `None` if a lane of that window may hold another value.
pub(in crate::v2) fn unlaunched_lane_const(m: &Module, x: ValueId, lane: u32) -> Option<u64> {
    Unlaunched::from_lane(m, unlaunched_window(m, lane)?)?.value(x)
}

/// `ReadLane(x, k)` of a never-launched lane `k >= r`, as the constant whole-wave code left there.
pub(in crate::v2) fn unlaunched_read(m: &Module, id: ValueId) -> Option<u64> {
    reads_unlaunched_lane(m, id).and_then(|(source, k)| unlaunched_lane_const(m, source, k))
}

/// Every never-launched-lane read as the constant it returns; refuses one whose lane holds a value no host invocation computes, unless it is a [`lane_read_reduction`] the emitter lowers as a `Reduce`.
pub(in crate::v2) fn unlaunched_reads(m: &Module) -> Result<FxMap<ValueId, u64>, V2Error> {
    let mut out = FxMap::default();
    let mut block_of_val: Option<Vec<u32>> = None;
    let mut proofs: FxMap<(IntOp, ValueId), ReductionProof<'_>> = FxMap::default();
    for id in (0..m.values.len()).map(|i| ValueId(i as u32)) {
        let Some((source, lane)) = reads_unlaunched_lane(m, id) else { continue };
        let vb = block_of_val.get_or_insert_with(|| value_blocks(m));
        if lane_read_reduction_with(m, id, vb, &mut proofs).is_some() {
            continue;
        }
        match unlaunched_lane_const(m, source, lane) {
            Some(k) => {
                out.insert(id, k);
            }
            // Any value refines an unspecified lane; 0 keeps the read off a lane the host lacks.
            None if unlaunched_unspecified(m, source) => {
                out.insert(id, 0);
            }
            None => {
                return Err(refuse(Phase::Wave, "read of a never-launched lane whose value no host lane computes"));
            }
        }
    }
    Ok(out)
}

/// The constant `x` holds in every never-launched lane `r..` ([`unlaunched_from`]), which only whole-wave code writes.
pub(in crate::v2) fn unlaunched(m: &Module, x: ValueId) -> Option<u64> {
    Unlaunched::new(m)?.value(x)
}

/// The constant `x` holds in every lane the host never launched: lanes `r..` of a partial compute wave, or any lane of a graphics wave, which launches an arbitrary subset.
pub(in crate::v2) fn never_launched(m: &Module, x: ValueId) -> Option<u64> {
    if compute(m.stage) {
        unlaunched(m, x)
    } else {
        Unlaunched::scattered(m).value(x)
    }
}

/// `x` in never-launched lanes `r..` is, through selects they decide, a per-lane input nothing writes there: unspecified, so any value refines it.
pub(in crate::v2) fn unlaunched_unspecified(m: &Module, x: ValueId) -> bool {
    let Some(mut u) = Unlaunched::new(m) else { return false };
    let mut x = x;
    for _ in 0..PIN_DEPTH {
        let Some(v) = m.values.get(x.index()).filter(|v| v.guard.is_none()) else {
            return false;
        };
        x = match &v.op {
            Op::Sys(SysValue::WorkgroupId(_) | SysValue::GroupInfo | SysValue::Pc(_) | SysValue::WaveInGroup) => return false,
            Op::Sys(_) | Op::Input(Input::Attribute { .. }) => return true,
            Op::Select { condition, yes, no } => match u.value(*condition) {
                Some(c) => if c != 0 { *yes } else { *no },
                None => return false,
            },
            _ => return false,
        };
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum MemoKey {
    Value(ValueId),
    High(ValueId, u32),
}

/// A phi skipped its open arm `arm` assuming the arm settles to `want`; `arm` must prove it when it closes.
struct Owed {
    arm: MemoKey,
    want: u64,
}

struct Unlaunched<'a> {
    m: &'a Module,
    /// The first never-launched lane.
    from: u32,
    /// Any lane `from..` may be launched or not, so no exchange stays among never-launched lanes.
    scattered: bool,
    memo: FxMap<ValueId, Option<u64>>,
    high_memo: FxMap<(ValueId, u32), Option<bool>>,
    open: Vec<MemoKey>,
    owed: Vec<Owed>,
    /// Memo entries in insertion order: a broken recurrence poisons every entry made under its assumption.
    log: Vec<MemoKey>,
    /// An open phi's first resolved arm, which its back edges may read before the phi closes.
    assumed: FxMap<MemoKey, u64>,
}

impl<'a> Unlaunched<'a> {
    fn new(m: &'a Module) -> Option<Self> {
        Self::from_lane(m, unlaunched_from(m)?)
    }

    /// Lanes `from..` only, every one of them never launched.
    fn from_lane(m: &'a Module, from: u32) -> Option<Self> {
        if from < unlaunched_from(m)? || from >= m.guest.lanes() {
            return None;
        }
        Some(Self::over(m, from, false))
    }

    /// Every lane of a graphics wave, whose never-launched lanes are an arbitrary subset.
    fn scattered(m: &'a Module) -> Self {
        Self::over(m, 0, true)
    }

    fn over(m: &'a Module, from: u32, scattered: bool) -> Self {
        Self {
            m,
            from,
            scattered,
            memo: FxMap::default(),
            high_memo: FxMap::default(),
            open: Vec::new(),
            owed: Vec::new(),
            log: Vec::new(),
            assumed: FxMap::default(),
        }
    }

    fn at_limit(&self) -> bool {
        self.open.len() >= UNLAUNCHED_DEPTH || self.memo.len() + self.high_memo.len() >= UNLAUNCHED_NODES
    }

    /// Lanes `from..` of mask bits `k`, when they agree.
    fn high_bits(&self, k: u64) -> Option<bool> {
        let field = !0u64 >> (64 - (self.m.guest.lanes() - self.from)) << self.from;
        match k & field {
            0 => Some(false),
            f if f == field => Some(true),
            _ => None,
        }
    }

    /// Lanes `from..` read only lanes `from..` through an exchange inside aligned groups of `group` lanes.
    fn closed(&self, group: u32) -> bool {
        !self.scattered && self.from % group == 0
    }

    /// Close `key` with result `k`: `k` must equal every value a phi assumed for it, or everything since `mark` was built on a false recurrence.
    fn settle(&mut self, key: MemoKey, k: Option<u64>, mark: usize) -> Option<u64> {
        let mut kept = true;
        self.owed.retain(|o| {
            if o.arm != key {
                return true;
            }
            kept &= k == Some(o.want);
            false
        });
        if kept {
            return k;
        }
        for y in self.log.drain(mark..) {
            match y {
                MemoKey::Value(id) => {
                    self.memo.insert(id, None);
                }
                MemoKey::High(id, base) => {
                    self.high_memo.insert((id, base), None);
                }
            }
        }
        None
    }

    /// Record that a phi skipped open arm `arm`, assuming it equals the phi's other arms.
    fn owe(&mut self, skipped: &[MemoKey], want: Option<u64>) -> Option<u64> {
        let want = want?;
        self.owed.extend(skipped.iter().map(|&arm| Owed { arm, want }));
        Some(want)
    }

    fn width(&self, x: ValueId) -> Option<u32> {
        match self.m.values.get(x.index())?.ty {
            Ty::S(crate::v2::ir::Scalar::Bool) => Some(1),
            ty => ty.bits().filter(|&b| b <= 64),
        }
    }

    fn value(&mut self, x: ValueId) -> Option<u64> {
        if let Some(&k) = self.memo.get(&x) {
            return k;
        }
        let key = MemoKey::Value(x);
        if self.open.contains(&key) {
            let want = *self.assumed.get(&key)?;
            self.owed.push(Owed { arm: key, want });
            return Some(want);
        }
        if self.at_limit() {
            return None;
        }
        let mark = self.log.len();
        self.open.push(key);
        let k = self.eval(x);
        self.open.pop();
        self.assumed.remove(&key);
        let k = self.settle(key, k, mark);
        self.memo.insert(x, k);
        self.log.push(key);
        k
    }

    fn eval(&mut self, x: ValueId) -> Option<u64> {
        let m = self.m;
        let v = m.values.get(x.index())?;
        if v.guard.is_some() {
            return None;
        }
        let width = self.width(x)?;
        if let Some(mask) = lane_bit_mask_of(&v.op) {
            return self.high(mask).map(u64::from);
        }
        match &v.op {
            Op::Bits(c) => Some(*c),
            Op::Select { condition, yes, no } => {
                let c = self.value(*condition)?;
                self.value(if c != 0 { *yes } else { *no })
            }
            Op::Bitcast(y) if self.width(*y) == Some(width) => self.value(*y),
            Op::Int(op, a) => {
                let k = a.as_slice().iter().map(|&y| self.value(y)).collect::<Option<Vec<_>>>()?;
                int_value(m, *op, a.as_slice(), &k, width)
            }
            // Sums and products of +0.0 are +0.0 under every rounding, flush, abs, scale and clamp (whole-wave reductions of unlaunched lanes).
            Op::Fp(FpOp::Add | FpOp::Mul | FpOp::Fma | FpOp::Mad, a, mode)
                if !mode.negate.contains(&true) && !mode.negate_hi.contains(&true) =>
            {
                let ks = a.as_slice().iter().map(|&y| self.value(y)).collect::<Option<Vec<_>>>()?;
                ks.iter().all(|&k| k == 0).then_some(0)
            }
            Op::Host(host) => eval_host_const(host, |y| self.value(y)),
            Op::Lane(LaneOp::Bpermute, a) => match *a.as_slice() {
                [addr, src] if self.closed(8) && row_local_address(m, addr) => self.value(src),
                _ => None,
            },
            Op::Lane(LaneOp::Swizzle(pattern), a) => {
                self.closed(swizzle_group(*pattern)).then(|| self.value(*a.as_slice().first()?)).flatten()
            }
            Op::Lane(
                LaneOp::Dpp {
                    ctrl,
                    row_mask,
                    bank_mask,
                    bound_ctrl,
                    fetch_inactive,
                },
                a,
            ) => {
                let &[src, old] = a.as_slice() else { return None };
                if !self.closed(dpp_group(*ctrl)) {
                    return None;
                }
                let s = self.value(src)?;
                let valid = dpp_valid(*ctrl);
                let unread = !(valid && *fetch_inactive);
                let keeps_old = *row_mask != 15 || *bank_mask != 15 || (unread && !*bound_ctrl);
                let same_old = !keeps_old || self.value(old) == Some(s);
                (same_old && !(unread && *bound_ctrl && s != 0)).then_some(s)
            }
            Op::Lane(LaneOp::Permlane16 { cross, fetch_inactive, bound_ctrl }, a) => {
                if !self.closed(if *cross { 32 } else { 16 }) {
                    return None;
                }
                let s = self.value(*a.as_slice().first()?)?;
                (*fetch_inactive || (*bound_ctrl && s == 0)).then_some(s)
            }
            // An arm still open is a back edge through this phi: assume it repeats the other arms, and make it prove so when it closes.
            Op::Phi(arms) => {
                let (mut only, mut skipped) = (None, Vec::new());
                for &(_, a) in arms {
                    let arm_key = MemoKey::Value(a);
                    if self.open.contains(&arm_key) {
                        skipped.push(arm_key);
                        continue;
                    }
                    let k = self.value(a)?;
                    if only.is_some_and(|o| o != k) {
                        return None;
                    }
                    only = Some(k);
                    self.assumed.insert(MemoKey::Value(x), k);
                }
                self.owe(&skipped, only)
            }
            _ => None,
        }
    }

    /// Whether lanes `from..` are set in mask `x`, when they agree.
    fn high(&mut self, x: ValueId) -> Option<bool> {
        self.high_at(x, 0)
    }

    /// [`Self::high`] of mask or lane word `x` whose bit `i` is lane `i + base`: 0, or 32 for the high word of a Wave64 mask.
    fn high_at(&mut self, x: ValueId, base: u32) -> Option<bool> {
        if base != 0 && self.from < base {
            return None;
        }
        if let Some(&k) = self.high_memo.get(&(x, base)) {
            return k;
        }
        let key = MemoKey::High(x, base);
        if self.open.contains(&key) {
            let want = *self.assumed.get(&key)?;
            self.owed.push(Owed { arm: key, want });
            return Some(want != 0);
        }
        if self.at_limit() {
            return None;
        }
        let mark = self.log.len();
        self.open.push(key);
        let k = self.eval_high_at(x, base);
        self.open.pop();
        self.assumed.remove(&key);
        let k = self.settle(key, k.map(u64::from), mark).map(|k| k != 0);
        self.high_memo.insert((x, base), k);
        self.log.push(key);
        k
    }

    fn eval_high_at(&mut self, x: ValueId, base: u32) -> Option<bool> {
        let m = self.m;
        let v = m.values.get(x.index())?;
        // A side that fixes `f` alone (false under And, true under Or) decides it.
        let both = |s: &mut Self, a: &[ValueId], f: fn(bool, bool) -> bool| -> Option<bool> {
            let (&lhs, &rhs) = (a.first()?, a.get(1)?);
            let p = s.high_at(lhs, base);
            if let Some(p) = p
                && f(p, false) == f(p, true)
            {
                return Some(f(p, false));
            }
            let q = s.high_at(rhs, base);
            match (p, q) {
                (Some(p), Some(q)) => Some(f(p, q)),
                (None, Some(q)) if f(false, q) == f(true, q) => Some(f(false, q)),
                _ => None,
            }
        };
        let word = if base == 0 { m.guest.lanes() } else { 32 };
        match &v.op {
            Op::Bits(k) => self.high_bits(k << base),
            // A scattered never-launched lane may share a quad the guest launched: its helper or WQM bit may be set.
            Op::Mask(MaskOp::Helpers | MaskOp::Wqm, _) if self.scattered => None,
            Op::EntryExec | Op::Mask(MaskOp::Launch | MaskOp::Helpers, _) => (base == 0).then_some(false),
            Op::Mask(MaskOp::Half { high: true }, a) if base == 32 && m.guest == Width::W64 => self.high_at(*a.as_slice().first()?, 0),
            Op::Mask(_, _) if base != 0 => None,
            Op::Mask(op, a) => {
                let a = a.as_slice();
                match op {
                    MaskOp::Wqm => self.high(*a.first()?),
                    // A WWM compare writes a scattered never-launched lane's bit from that lane's unknown inputs.
                    MaskOp::Ballot if self.scattered => None,
                    MaskOp::Ballot => self.value(*a.first()?).map(|c| c != 0),
                    MaskOp::And => both(self, a, |p, q| p && q),
                    MaskOp::Or => both(self, a, |p, q| p || q),
                    MaskOp::Xor => both(self, a, |p, q| p != q),
                    MaskOp::AndN2 => both(self, a, |p, q| p && !q),
                    MaskOp::OrN2 => both(self, a, |p, q| p || !q),
                    MaskOp::Not => self.high(*a.first()?).map(|p| !p),
                    MaskOp::FromBits | MaskOp::ToBits => self.high(*a.first()?),
                    _ => None,
                }
            }
            Op::Select { condition, yes, no } => match self.value(*condition) {
                Some(c) => self.high_at(if c != 0 { *yes } else { *no }, base),
                None => {
                    let p = self.high_at(*yes, base)?;
                    (self.high_at(*no, base) == Some(p)).then_some(p)
                }
            },
            Op::Bitcast(y) if self.width(*y) == self.width(x) => self.high_at(*y, base),
            // Lanes `from..` of a 64-bit word lie in its high half.
            Op::Compose(words) if base == 0 && self.width(x) == Some(64) => match *words.as_slice() {
                [_, hi] => self.high_at(hi, 32),
                _ => None,
            },
            // Bit `i` of a 64-bit word's high half is its lane `i + 32`.
            Op::Extract { value, index: 1 } if base == 32 && self.width(*value) == Some(64) => self.high_at(*value, 0),
            // Bitwise ops of lane words act on each lane's bit alone.
            Op::Int(op, a) if self.width(x) == Some(word) => {
                let a = a.as_slice();
                match op {
                    IntOp::And => both(self, a, |p, q| p && q),
                    IntOp::Or => both(self, a, |p, q| p || q),
                    IntOp::Xor => both(self, a, |p, q| p != q),
                    IntOp::AndN2 => both(self, a, |p, q| p && !q),
                    IntOp::OrN2 => both(self, a, |p, q| p || !q),
                    IntOp::Not => self.high_at(*a.first()?, base).map(|p| !p),
                    _ => self.value(x).and_then(|k| self.high_bits(k << base)),
                }
            }
            Op::Phi(arms) => {
                let (mut only, mut skipped) = (None, Vec::new());
                for &(_, a) in arms {
                    let arm_key = MemoKey::High(a, base);
                    if self.open.contains(&arm_key) {
                        skipped.push(arm_key);
                        continue;
                    }
                    let k = self.high_at(a, base)?;
                    if only.is_some_and(|o| o != k) {
                        return None;
                    }
                    only = Some(k);
                    self.assumed.insert(MemoKey::High(x, base), u64::from(k));
                }
                self.owe(&skipped, only.map(u64::from)).map(|k| k != 0)
            }
            _ => None,
        }
    }
}

/// What the launched lanes of a fetch-inactive exchange read from source lanes the host never launched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) enum UnlaunchedSource {
    /// No launched lane reads one.
    Unread,
    /// Every such lane they read holds this constant.
    Const(u64),
}

/// Exchange `v` of `src`: lanes `r..` of a partial compute wave, evaluated per lane, or a source 0 in every unlaunched lane ([`zero_where_unlaunched`]).
pub(in crate::v2) fn unlaunched_source(m: &Module, v: ValueId, src: ValueId) -> Option<UnlaunchedSource> {
    let per_lane = || {
        let r = unlaunched_from(m).filter(|_| compute(m.stage))? as usize;
        let Some(Op::Lane(op, a)) = m.values.get(v.index()).filter(|v| v.guard.is_none()).map(|v| &v.op) else {
            return None;
        };
        let mut e = NeverLaunched { m, from: r, memo: FxMap::default() };
        let (s, from) = lane_sources(m, op, a.as_slice(), |y| e.known(y))?;
        if s != src {
            return None;
        }
        let read: Vec<usize> = from[..r]
            .iter()
            .filter_map(|&f| match f {
                LaneSrc::Lane(f) if f as usize >= r => Some(f as usize),
                _ => None,
            })
            .collect();
        if read.is_empty() {
            return Some(UnlaunchedSource::Unread);
        }
        let k = e.at(src, NEVER_LAUNCHED_DEPTH);
        let first = k[read[0]]?;
        read.iter().all(|&f| k[f] == Some(first)).then_some(UnlaunchedSource::Const(first))
    };
    per_lane().or_else(|| zero_where_unlaunched(m, src).then_some(UnlaunchedSource::Const(0)))
}

/// Operand depth of one per-lane never-launched evaluation.
const NEVER_LAUNCHED_DEPTH: u32 = PIN_DEPTH * 4;

/// Per-lane constants of a partial compute wave's values in its never-launched lanes `from..`, which only whole-wave code writes.
struct NeverLaunched<'a> {
    m: &'a Module,
    from: usize,
    memo: FxMap<ValueId, Box<LaneConsts>>,
}

impl NeverLaunched<'_> {
    /// `x` in every guest lane, when each one is a known constant (an exchange's selectors).
    fn known(&mut self, x: ValueId) -> Option<[u64; WAVE]> {
        let k = self.at(x, NEVER_LAUNCHED_DEPTH);
        let n = self.m.guest.lanes() as usize;
        k[..n].iter().all(Option::is_some).then(|| std::array::from_fn(|i| k[i].unwrap_or(0)))
    }

    fn at(&mut self, x: ValueId, depth: u32) -> LaneConsts {
        if let Some(k) = self.memo.get(&x) {
            return **k;
        }
        let k = match depth.checked_sub(1) {
            Some(d) if self.memo.len() < UNLAUNCHED_NODES => self.eval(x, d),
            _ => [None; WAVE],
        };
        self.memo.insert(x, Box::new(k));
        k
    }

    fn eval(&mut self, x: ValueId, d: u32) -> LaneConsts {
        let m = self.m;
        let (n, from) = (m.guest.lanes() as usize, self.from);
        let per = |f: &dyn Fn(usize) -> Option<u64>| -> LaneConsts { std::array::from_fn(|i| if i < n { f(i) } else { None }) };
        let Some(v) = m.values.get(x.index()).filter(|v| v.guard.is_none()) else {
            return [None; WAVE];
        };
        if own_lane(m, x) {
            return per(&|i| Some(i as u64));
        }
        // The entry EXEC and launch mask hold exactly the launched lanes; a launched mask holds no other.
        if let Some(mask) = lane_bit_mask_of(&v.op) {
            let entry = matches!(m.values.get(mask.index()).map(|v| &v.op), Some(Op::EntryExec | Op::Mask(MaskOp::Launch, _)));
            let launched = launched_mask(m, mask);
            return per(&|i| if i >= from { launched.then_some(0) } else { entry.then_some(1) });
        }
        match &v.op {
            Op::Bits(c) => per(&|_| Some(*c)),
            Op::Select { condition, yes, no } => {
                let (c, y, z) = (self.at(*condition, d), self.at(*yes, d), self.at(*no, d));
                per(&|i| match c[i] {
                    Some(c) => if c != 0 { y[i] } else { z[i] },
                    None => y[i].filter(|_| y[i] == z[i]),
                })
            }
            Op::Bitcast(y) if m.values.get(y.index()).and_then(|y| y.ty.bits()) == v.ty.bits() => self.at(*y, d),
            Op::Int(op, a) => {
                let Some(width) = v.ty.bits().filter(|&b| b <= 64) else { return [None; WAVE] };
                let ks: Vec<LaneConsts> = a.as_slice().iter().map(|&y| self.at(y, d)).collect();
                per(&|i| {
                    let k = ks.iter().map(|k| k[i]).collect::<Option<Vec<_>>>()?;
                    int_value(m, *op, a.as_slice(), &k, width)
                })
            }
            Op::Fp(FpOp::Min | FpOp::Max, a, mode) if a.as_slice().len() == 2 => {
                let (p, q) = (self.at(a.as_slice()[0], d), self.at(a.as_slice()[1], d));
                per(&|i| p[i].filter(|&k| p[i] == q[i] && fp_idempotent(*mode, k)))
            }
            Op::Host(host) => {
                if !host_const_evaluable(host) {
                    return [None; WAVE];
                }
                let mut ops: Vec<(ValueId, LaneConsts)> = Vec::new();
                v.op.for_each_operand(|y| {
                    if !ops.iter().any(|&(id, _)| id == y) {
                        ops.push((y, self.at(y, d)));
                    }
                });
                per(&|i| eval_host_const(host, |y| ops.iter().find(|&&(id, _)| id == y).and_then(|(_, k)| k[i])))
            }
            Op::Lane(op, a) if writes_every_lane(op) => {
                let Some((src, lanes)) = lane_sources(m, op, a.as_slice(), |y| self.known(y)) else {
                    return [None; WAVE];
                };
                let s = self.at(src, d);
                per(&|i| match lanes[i] {
                    LaneSrc::Lane(f) => s[f as usize],
                    LaneSrc::Zero => Some(0),
                })
            }
            _ => [None; WAVE],
        }
    }
}

/// `Min`/`Max` of f32 `k` with itself is `k`: no source modifier, clamp or scale, not a NaN (quieted), and no denormal a flush would zero.
fn fp_idempotent(mode: FpMode, k: u64) -> bool {
    let (exp, mant) = ((k >> 23) & 0xff, k & 0x7f_ffff);
    let plain = !mode.absolute.contains(&true) && !mode.negate.contains(&true) && !mode.negate_hi.contains(&true) && !mode.clamp;
    mode.precision == Precision::Single
        && mode.scale == Scale::One
        && plain
        && k >> 32 == 0
        && !(exp == 0xff && mant != 0)
        && (exp != 0 || mant == 0 || !(mode.flush_input || mode.flush_output))
}

fn is_zero_preserving_fp_helper(kind: crate::v2::ir::FpHelperKind) -> bool {
    use crate::v2::ir::{FpHelperKind, HalfHelperOp};
    matches!(
        kind,
        FpHelperKind::LegacyMul(_)
            | FpHelperKind::LegacyMad { .. }
            | FpHelperKind::Half {
                op: HalfHelperOp::Add | HalfHelperOp::Mul | HalfHelperOp::Fma | HalfHelperOp::Mad,
                ..
            }
            | FpHelperKind::H2F
            | FpHelperKind::HalfBitsToF32
            | FpHelperKind::UnpackRounded
            | FpHelperKind::NormToF32 { .. }
            | FpHelperKind::F2H { .. }
    )
}

fn host_const_evaluable(host: &HostOp) -> bool {
    match host {
        HostOp::BoolLogic { .. }
        | HostOp::Ftz32 { .. }
        | HostOp::FpSignMod { .. }
        | HostOp::Clamp01 { .. }
        | HostOp::Dot2Helper { .. } => true,
        HostOp::FpHelper { kind, .. } => is_zero_preserving_fp_helper(*kind),
        _ => false,
    }
}

fn eval_host_const(host: &HostOp, mut val: impl FnMut(ValueId) -> Option<u64>) -> Option<u64> {
    use crate::v2::ir::BoolOp;
    match host {
        HostOp::BoolLogic { op, lhs, rhs } => match op {
            BoolOp::Not => val(*lhs).map(|a| u64::from(a == 0)),
            BoolOp::And => {
                let a = val(*lhs);
                if a == Some(0) {
                    return Some(0);
                }
                let b = rhs.and_then(val);
                if b == Some(0) {
                    return Some(0);
                }
                Some(u64::from(a? != 0 && b? != 0))
            }
            BoolOp::Or => {
                let a = val(*lhs);
                if a.is_some_and(|x| x != 0) {
                    return Some(1);
                }
                let b = rhs.and_then(val);
                if b.is_some_and(|x| x != 0) {
                    return Some(1);
                }
                Some(u64::from(a? != 0 || b? != 0))
            }
        },
        HostOp::Ftz32 { value, pos_zero, .. } => {
            let w = val(*value)? as u32;
            let z = if *pos_zero { 0 } else { w & 0x8000_0000 };
            Some(u64::from(if w & 0x7f80_0000 == 0 { z } else { w }))
        }
        HostOp::FpSignMod { value, abs, neg } => {
            let mut w = val(*value)? as u32;
            if *abs {
                w &= 0x7fff_ffff;
            }
            if *neg {
                w ^= 0x8000_0000;
            }
            Some(u64::from(w))
        }
        HostOp::Clamp01 { value, .. } => (val(*value)? == 0).then_some(0),
        HostOp::FpHelper { kind, args } if is_zero_preserving_fp_helper(*kind) => {
            args.as_slice().iter().all(|&y| val(y) == Some(0)).then_some(0)
        }
        HostOp::Dot2Helper { a, b, acc, .. } => {
            (val(*a) == Some(0) && val(*b) == Some(0) && val(*acc) == Some(0)).then_some(0)
        }
        _ => None,
    }
}

