//! G: SPIR-V id allocation, flat value ids and function bodies.
use super::super::births::Mark;
use super::super::ir::{FxMap, ValueId};
use super::super::schedule::Lanes;
use super::types::{Spv, dec, glsl, inst, op};

/// SPIR-V result ids of SSA values, indexed by `ValueId`; `0` means unset and ids are minted on first reference.
#[derive(Default)]
pub(super) struct ValueIds {
    ids: Vec<u32>,
    defined: Vec<bool>,
    order: Vec<(ValueId, u32)>,
    /// Forward placeholder id -> reads of it while its value was undefined.
    pending: FxMap<u32, u32>,
}

impl ValueIds {
    pub fn new(len: usize) -> Self {
        Self {
            ids: vec![0; len],
            defined: vec![false; len],
            order: Vec::with_capacity(len),
            pending: FxMap::default(),
        }
    }

    fn ensure(&mut self, i: usize) {
        if i >= self.ids.len() {
            self.ids.resize(i + 1, 0);
            self.defined.resize(i + 1, false);
        }
    }

    pub fn get(&mut self, spv: &mut Spv, v: ValueId) -> u32 {
        let i = v.index();
        self.ensure(i);
        let existing = self.ids[i];
        if existing != 0 {
            if !self.pending.is_empty()
                && let Some(n) = self.pending.get_mut(&existing)
            {
                *n += 1;
            }
            return existing;
        }
        let id = spv.id();
        self.ids[i] = id;
        if !self.defined[i] {
            self.pending.insert(id, 1);
        }
        id
    }

    /// Reads of forward placeholder `id` before its value was defined (0 once defined or for any other id).
    pub fn forward_reads(&self, id: u32) -> usize {
        self.pending.get(&id).map_or(0, |&n| n as usize)
    }

    /// Point `v` at `id` in place of the forward placeholder it reserved; [`Self::define`] follows.
    pub fn rebind(&mut self, v: ValueId, id: u32) {
        let i = v.index();
        self.ensure(i);
        let old = std::mem::replace(&mut self.ids[i], id);
        if old != 0 {
            self.pending.remove(&old);
        }
    }

    /// Bind an already emitted id (a transparent copy or bitcast) to a value.
    pub fn alias(&mut self, v: ValueId, id: u32) -> bool {
        let i = v.index();
        self.ensure(i);
        let old = self.ids[i];
        if old != 0 {
            old == id
        } else {
            self.ids[i] = id;
            true
        }
    }

    pub fn lookup(&self, v: ValueId) -> Option<u32> {
        self.ids.get(v.index()).copied().filter(|&id| id != 0)
    }

    pub fn define(&mut self, v: ValueId, id: u32) {
        let i = v.index();
        self.ensure(i);
        if !self.pending.is_empty() {
            let old = self.ids[i];
            if old != 0 {
                self.pending.remove(&old);
            }
        }
        if !std::mem::replace(&mut self.defined[i], true) {
            self.order.push((v, id));
        }
    }

    pub fn is_defined(&self, v: ValueId) -> bool {
        self.defined.get(v.index()).copied().unwrap_or(false)
    }

    /// Referenced but never defined: a value read on a path G did not emit.
    pub fn undefined(&self) -> Option<ValueId> {
        self.ids
            .iter()
            .enumerate()
            .find(|&(i, &id)| id != 0 && !self.defined[i])
            .map(|(i, _)| ValueId(i as u32))
    }

    pub fn layout(&self) -> Vec<(Lanes, ValueId, u32)> {
        self.order.iter().map(|&(v, id)| (Lanes::Native, v, id)).collect()
    }
}

/// One function's instruction stream plus its contraction bookkeeping.
#[derive(Default)]
pub(super) struct Body {
    pub words: Vec<u32>,
    /// `OpFMul` results, and negations of them, indexed by result id (`0` = unset).
    muls: Vec<u32>,
    pub no_contraction: Vec<u32>,
    /// Bit per id recorded by [`Self::mark_no_contraction`] since the last flush.
    no_contraction_set: Vec<u64>,
    /// The host may contract this body's multiplies and `GLSL.Fma`s (the `NvObservation` entry body); explicit pushes to `no_contraction` still hold.
    pub contract_freely: bool,
    /// The multiplies, adds and subtracts being emitted, of any width, keep their own rounding and `GLSL.Fma`s stay fused.
    pub own_rounding: bool,
    pub label: u32,
    /// Active slice tag (`0` = Shared, `1` = Slice(0), `2` = Slice(1)).
    pub slice: u8,
    /// Forward placeholder id -> indices in `words` of the `OpPhi` value operands naming it.
    phi_vals: FxMap<u32, Vec<usize>>,
    /// Word index each [`Mark`] starts at, only while a source map is recorded.
    pub marks: Option<Vec<(u32, Mark)>>,
}

impl Body {
    pub fn with_capacity(words: usize) -> Self {
        Self {
            words: Vec::with_capacity(words),
            ..Self::default()
        }
    }

    pub fn mark(&mut self, mark: Mark) {
        if let Some(marks) = &mut self.marks {
            marks.push((self.words.len() as u32, mark));
        }
    }

    fn mul_of(&self, id: u32) -> u32 {
        self.muls.get(id as usize).copied().unwrap_or(0)
    }

    fn set_mul(&mut self, id: u32, mul: u32) {
        let i = id as usize;
        if self.muls.len() <= i {
            self.muls.resize(i + 1, 0);
        }
        self.muls[i] = mul;
    }

    pub fn op(&mut self, spv: &mut Spv, opcode: u16, ty: u32, args: &[u32]) -> u32 {
        let id = spv.id();
        self.words.extend_from_slice(&[((args.len() as u32 + 3) << 16) | u32::from(opcode), ty, id]);
        self.words.extend_from_slice(args);
        if self.own_rounding && matches!(opcode, op::F_MUL | op::F_ADD | op::F_SUB) {
            self.mark_no_contraction(id);
        }
        if self.contracts_freely(spv, ty) {
            return id;
        }
        match opcode {
            op::F_MUL => self.set_mul(id, id),
            op::F_NEGATE => {
                let m = self.mul_of(args[0]);
                if m != 0 {
                    self.set_mul(id, m);
                }
            }
            op::F_ADD | op::F_SUB => {
                for &a in &args[..2] {
                    self.pin_mul(a);
                }
            }
            _ => {}
        }
        id
    }
    /// `words[word_idx]` is an `OpPhi` value operand naming forward placeholder `id`.
    pub fn record_phi_val_patch(&mut self, word_idx: usize, id: u32) {
        self.phi_vals.entry(id).or_default().push(word_idx);
    }
    /// `OpPhi` value operands still naming placeholder `id`.
    pub fn phi_val_refs(&self, id: u32) -> usize {
        self.phi_vals.get(&id).map_or(0, Vec::len)
    }
    /// Rewrite every `OpPhi` operand naming `placeholder` to `replacement`; a still-pending `replacement` inherits them.
    pub fn patch_phi_val(&mut self, placeholder: u32, replacement: u32) -> bool {
        let Some(at) = self.phi_vals.remove(&placeholder) else { return false };
        for &i in &at {
            self.words[i] = replacement;
        }
        if let Some(later) = self.phi_vals.get_mut(&replacement) {
            later.extend(at);
        }
        true
    }
    /// An instruction without a result id.
    pub fn raw(&mut self, opcode: u16, args: &[u32]) {
        if opcode == op::LABEL {
            return self.label(args[0]);
        }
        inst(&mut self.words, opcode, args);
    }
    pub fn label(&mut self, id: u32) {
        inst(&mut self.words, op::LABEL, &[id]);
        self.label = id;
    }
    pub fn ext(&mut self, spv: &mut Spv, ty: u32, f: u32, args: &[u32]) -> u32 {
        let set = spv.glsl();
        let id = if args.len() <= 4 {
            let mut a = [set, f, 0, 0, 0, 0];
            a[2..2 + args.len()].copy_from_slice(args);
            self.op(spv, op::EXT_INST, ty, &a[..2 + args.len()])
        } else {
            let mut a = vec![set, f];
            a.extend_from_slice(args);
            self.op(spv, op::EXT_INST, ty, &a)
        };
        if f == glsl::FMA && (self.own_rounding || !self.contracts_freely(spv, ty)) {
            self.mark_no_contraction(id);
        }
        id
    }
    /// Decorate the multiply behind `id`, if any, so the host cannot fuse it into its user.
    pub fn pin_mul(&mut self, id: u32) {
        let m = self.mul_of(id);
        if m != 0 {
            self.mark_no_contraction(m);
        }
    }
    /// Record `id` for `NoContraction` once per flush, in O(1).
    pub fn mark_no_contraction(&mut self, id: u32) {
        let (word, bit) = ((id as usize) >> 6, 1u64 << (id & 63));
        if word >= self.no_contraction_set.len() {
            self.no_contraction_set.resize(word + 1, 0);
        }
        if self.no_contraction_set[word] & bit == 0 {
            self.no_contraction_set[word] |= bit;
            self.no_contraction.push(id);
        }
    }
    /// Free contraction covers scalar f32 only; f16 and f64 keep single rounding.
    fn contracts_freely(&self, spv: &Spv, ty: u32) -> bool {
        self.contract_freely && ty != 0 && ty == spv.f32_id()
    }
    /// Decorate every multiply that feeds an add, once per module.
    pub fn flush_contraction(&mut self, spv: &mut Spv) {
        for id in self.no_contraction.drain(..) {
            spv.decorate(id, dec::NO_CONTRACTION, &[]);
        }
        self.no_contraction_set.clear();
    }
}

#[cfg(test)]
mod tests;
