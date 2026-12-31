use crate::descriptor::{descriptor_uses_compatible, is_view_heap_binding, views_compatible};
use crate::parity::{
    AccessKind, BorrowedModule, DescriptorUse, GateId, Issue, MaterializedKind,
    OriginClass, ViewMap, ViewTuple,
};
use crate::spirv::{extra_op, result_type_and_id};
#[cfg(test)]
use vesuvite_shader::emit_spirv::types::dec;
use vesuvite_shader::emit_spirv::types::{BIND_SAMPLER_HEAP, SET_BINDLESS, glsl_op, op, storage};
use vesuvite_gpu_abi::FINAL_VIEW_SLOTS;
use vesuvite_gpu_abi::view_record::{FIRST_VIEW_SLOT, NULL_SLOT};
use records::Pushed;
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};

mod records;

const MAX_SYM_VALUES: usize = 64;
const MAX_EVAL_DEPTH: u32 = 64;
const MAX_ORIGIN_DEPTH: u32 = 48;
const MAX_EVAL_STEPS: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PairVerdict {
    Disjoint,
    DefiniteConflict,
    UnprovenAlias,
    DistinctTableCrossType,
}

fn title_table_entry(origin: OriginClass) -> Option<(u8, u32)> {
    match origin {
        OriginClass::TableFixed { slot, entry } => Some((slot, entry)),
        _ => None,
    }
}

pub(crate) fn classify_origin_pair(
    a: OriginClass,
    b: OriginClass,
) -> PairVerdict {
    use MaterializedKind::HalfView;
    use OriginClass::{Const, DynamicOrUnknown, Materialized, Sentinel, TableFixed};
    match (a, b) {
        (Sentinel, _) | (_, Sentinel) => PairVerdict::Disjoint,
        (Const { slot: c1 }, Const { slot: c2 }) => {
            if c1 == c2 {
                PairVerdict::DefiniteConflict
            } else {
                PairVerdict::Disjoint
            }
        }
        (
            Materialized { base_slot: s1, base_entry: e1, mat_kind: HalfView },
            Materialized { base_slot: s2, base_entry: e2, mat_kind: HalfView },
        ) => {
            if s1 == s2 && e1 == e2 {
                PairVerdict::DefiniteConflict
            } else {
                PairVerdict::Disjoint
            }
        }
        (Materialized { mat_kind: HalfView, .. }, TableFixed { .. }) | (TableFixed { .. }, Materialized { mat_kind: HalfView, .. }) => {
            PairVerdict::Disjoint
        }
        (TableFixed { slot: s1, entry: e1 }, TableFixed { slot: s2, entry: e2 }) => {
            if s1 == s2 && e1 == e2 {
                PairVerdict::DefiniteConflict
            } else {
                PairVerdict::DistinctTableCrossType
            }
        }
        (Const { slot: c }, TableFixed { .. } | Materialized { .. }) | (TableFixed { .. } | Materialized { .. }, Const { slot: c }) => {
            // The slots below are the interface's own: no view gets one.
            if c < FIRST_VIEW_SLOT {
                PairVerdict::Disjoint
            } else {
                PairVerdict::UnprovenAlias
            }
        }
        (DynamicOrUnknown, Const { .. })
        | (Const { .. }, DynamicOrUnknown)
        | (DynamicOrUnknown, Materialized { .. })
        | (Materialized { .. }, DynamicOrUnknown)
        | (DynamicOrUnknown, TableFixed { .. })
        | (TableFixed { .. }, DynamicOrUnknown)
        | (DynamicOrUnknown, DynamicOrUnknown) => PairVerdict::UnprovenAlias,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Sym {
    Const(u32),
    Dynamic,
    Invalid,
}

impl Sym {
    fn apply(opcode: u16, x: Self, y: Self) -> Self {
        use Sym::{Const, Dynamic, Invalid};
        match (opcode, x, y) {
            (_, Invalid, _) | (_, _, Invalid) => Invalid,
            (op::SHIFT_RIGHT_LOGICAL | op::SHIFT_LEFT_LOGICAL, _, Const(c)) if c >= 32 => Invalid,
            (_, Const(a), Const(b)) => Const(match opcode {
                op::I_ADD => a.wrapping_add(b),
                op::I_SUB => a.wrapping_sub(b),
                op::I_MUL => a.wrapping_mul(b),
                op::SHIFT_RIGHT_LOGICAL => a >> b,
                op::SHIFT_LEFT_LOGICAL => a << b,
                op::BITWISE_OR => a | b,
                op::BITWISE_AND => a & b,
                _ => return Dynamic,
            }),
            _ => Dynamic,
        }
    }
}

struct ProvenanceCtx<'a> {
    m: &'a BorrowedModule<'a>,
    pc_var: Option<u32>,
    pc_block_ty: Option<u32>,
    pushed: Pushed,
    local_stores: HashMap<u32, Vec<u32>>,
    escaped_locals: HashSet<u32>,
    definite_init_loads: HashSet<u32>,
    sym_memo: RefCell<HashMap<u32, BTreeSet<Sym>>>,
    ub_memo: RefCell<HashMap<u32, Option<u32>>>,
    origin_memo: RefCell<HashMap<u32, BTreeSet<OriginClass>>>,
}

fn mark_escaped_ids(ids: &[u32], local_vars: &HashSet<u32>, escaped_locals: &mut HashSet<u32>) {
    for &id in ids {
        if local_vars.contains(&id) {
            escaped_locals.insert(id);
        }
    }
}

fn scan_inst_local_escapes(
    inst: crate::spirv::Inst<'_>,
    local_vars: &HashSet<u32>,
    local_stores: &mut HashMap<u32, Vec<u32>>,
    escaped_locals: &mut HashSet<u32>,
) {
    match inst.opcode {
        op::LOAD | extra_op::LIFETIME_START | extra_op::LIFETIME_STOP => {}
        op::STORE => {
            if inst.operands.len() >= 2 {
                let ptr = inst.operands[0];
                let val = inst.operands[1];
                if local_vars.contains(&ptr) {
                    local_stores.entry(ptr).or_default().push(val);
                }
                if local_vars.contains(&val) {
                    escaped_locals.insert(val);
                }
            }
        }
        op::VARIABLE => {
            if let Some(&init) = inst.operands.get(3)
                && local_vars.contains(&init)
            {
                escaped_locals.insert(init);
            }
        }
        op::FUNCTION
        | op::FUNCTION_PARAMETER
        | op::FUNCTION_END
        | op::LABEL
        | op::NOP
        | op::LINE
        | extra_op::NO_LINE
        | op::LOOP_MERGE
        | op::SELECTION_MERGE
        | op::BRANCH
        | op::RETURN
        | op::KILL
        | op::UNREACHABLE
        | extra_op::TERMINATE_INVOCATION
        | op::CONSTANT
        | op::CONSTANT_TRUE
        | op::CONSTANT_FALSE
        | op::CONSTANT_NULL
        | op::CONSTANT_COMPOSITE
        | extra_op::SPEC_CONSTANT_TRUE
        | extra_op::SPEC_CONSTANT_FALSE
        | extra_op::SPEC_CONSTANT
        | extra_op::SPEC_CONSTANT_COMPOSITE
        | extra_op::SPEC_CONSTANT_OP => {}
        op::COPY_MEMORY => {
            mark_escaped_ids(&inst.operands[..inst.operands.len().min(2)], local_vars, escaped_locals);
        }
        op::COPY_MEMORY_SIZED => {
            mark_escaped_ids(&inst.operands[..inst.operands.len().min(3)], local_vars, escaped_locals);
        }
        op::BRANCH_CONDITIONAL | op::SWITCH => {
            mark_escaped_ids(&inst.operands[..inst.operands.len().min(1)], local_vars, escaped_locals);
        }
        op::PHI if inst.operands.len() >= 4 => {
            for &[val, _] in inst.operands[2..].as_chunks::<2>().0 {
                if local_vars.contains(&val) {
                    escaped_locals.insert(val);
                }
            }
        }
        op::EXT_INST if inst.operands.len() >= 4 => {
            mark_escaped_ids(&inst.operands[4..], local_vars, escaped_locals);
        }
        op::COMPOSITE_EXTRACT if inst.operands.len() >= 3 => {
            mark_escaped_ids(&inst.operands[2..3], local_vars, escaped_locals);
        }
        op::COMPOSITE_INSERT | op::VECTOR_SHUFFLE if inst.operands.len() >= 4 => {
            mark_escaped_ids(&inst.operands[2..4], local_vars, escaped_locals);
        }
        op::IMAGE_WRITE => {
            mark_escaped_ids(&inst.operands[..inst.operands.len().min(3)], local_vars, escaped_locals);
        }
        op::IMAGE_SAMPLE_IMPLICIT_LOD..=op::IMAGE_READ | 305..=315 | 320 => {
            let end = inst.operands.len().min(4);
            if end > 2 {
                mark_escaped_ids(&inst.operands[2..end], local_vars, escaped_locals);
            }
        }
        op::GROUP_NON_UNIFORM_I_ADD..=op::GROUP_NON_UNIFORM_LOGICAL_XOR if inst.operands.len() >= 5 => {
            mark_escaped_ids(&inst.operands[2..3], local_vars, escaped_locals);
            mark_escaped_ids(&inst.operands[4..], local_vars, escaped_locals);
        }
        _ => {
            let (res_ty, res_id) = result_type_and_id(inst.opcode, inst.operands);
            let start = match (res_ty, res_id) {
                (Some(_), Some(_)) => 2,
                (None, Some(_)) => 1,
                _ => 0,
            };
            if start < inst.operands.len() {
                mark_escaped_ids(&inst.operands[start..], local_vars, escaped_locals);
            }
        }
    }
}

fn compute_definite_init_loads(
    index: &crate::spirv::ModuleIndex<'_>,
    func: &crate::spirv::SpvFunction,
    local_vars: &HashSet<u32>,
    init_vars: &HashSet<u32>,
    escaped_locals: &HashSet<u32>,
    out_loads: &mut HashSet<u32>,
) {
    struct Block<'a> {
        label: u32,
        insts: Vec<crate::spirv::Inst<'a>>,
        succs: Vec<u32>,
        defined_here: HashSet<u32>,
    }
    let mut blocks: Vec<Block<'_>> = Vec::new();
    let mut label_to_idx: HashMap<u32, usize> = HashMap::new();
    let mut cur_label: Option<u32> = None;
    let mut cur_insts: Vec<crate::spirv::Inst<'_>> = Vec::new();
    for &inst in index.function_instructions(func) {
        if inst.opcode == op::LABEL {
            if let Some(lbl) = cur_label.take() {
                let idx = blocks.len();
                label_to_idx.insert(lbl, idx);
                blocks.push(Block {
                    label: lbl,
                    insts: std::mem::take(&mut cur_insts),
                    succs: Vec::new(),
                    defined_here: HashSet::new(),
                });
            }
            cur_label = inst.operands.first().copied();
        } else if inst.opcode == op::FUNCTION_END {
            break;
        } else if cur_label.is_some() {
            cur_insts.push(inst);
        }
    }
    if let Some(lbl) = cur_label {
        let idx = blocks.len();
        label_to_idx.insert(lbl, idx);
        blocks.push(Block { label: lbl, insts: cur_insts, succs: Vec::new(), defined_here: HashSet::new() });
    }
    if blocks.is_empty() {
        return;
    }

    for b in &mut blocks {
        for &inst in &b.insts {
            if inst.opcode == op::STORE && inst.operands.len() >= 2 {
                let ptr = inst.operands[0];
                if local_vars.contains(&ptr) && !escaped_locals.contains(&ptr) {
                    b.defined_here.insert(ptr);
                }
            }
        }
        let Some(&term) = b.insts.last() else {
            return;
        };
        match term.opcode {
            op::BRANCH if !term.operands.is_empty() => {
                b.succs.push(term.operands[0]);
            }
            op::BRANCH_CONDITIONAL if term.operands.len() >= 3 => {
                b.succs.push(term.operands[1]);
                b.succs.push(term.operands[2]);
            }
            op::SWITCH if term.operands.len() >= 2 => {
                let Some(sel_ty) = index.value_type(term.operands[0]) else {
                    return;
                };
                let lit_words = match index.int_type(sel_ty) {
                    Some((32, _)) => 1usize,
                    Some((64, _)) => 2usize,
                    _ => return,
                };
                let tail = &term.operands[2..];
                if tail.len() % (lit_words + 1) != 0 {
                    return;
                }
                b.succs.push(term.operands[1]);
                for chunk in tail.chunks_exact(lit_words + 1) {
                    b.succs.push(chunk[lit_words]);
                }
            }
            op::RETURN | op::RETURN_VALUE | op::KILL | op::UNREACHABLE => {}
            _ => return,
        }
    }

    let n = blocks.len();
    let mut reachable = vec![false; n];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(bi) = stack.pop() {
        for &succ_lbl in &blocks[bi].succs {
            if let Some(&si) = label_to_idx.get(&succ_lbl)
                && !reachable[si]
            {
                reachable[si] = true;
                stack.push(si);
            }
        }
    }

    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for bi in 0..n {
        if !reachable[bi] {
            continue;
        }
        for &succ_lbl in &blocks[bi].succs {
            if let Some(&si) = label_to_idx.get(&succ_lbl) {
                preds[si].push(bi);
            }
        }
    }

    let all_non_escaped: HashSet<u32> =
        local_vars.iter().copied().filter(|v| !escaped_locals.contains(v)).collect();
    let entry_init: HashSet<u32> =
        init_vars.iter().copied().filter(|v| !escaped_locals.contains(v)).collect();

    let mut in_sets: Vec<HashSet<u32>> = vec![all_non_escaped.clone(); n];
    let mut out_sets: Vec<HashSet<u32>> = vec![all_non_escaped.clone(); n];
    in_sets[0] = entry_init.clone();
    out_sets[0] = entry_init.union(&blocks[0].defined_here).copied().collect();

    let mut changed = true;
    let mut iters = 0usize;
    while changed && iters < n.saturating_mul(4).max(8) {
        changed = false;
        iters += 1;
        for bi in 0..n {
            if !reachable[bi] {
                continue;
            }
            let new_in = if bi == 0 {
                if preds[0].is_empty() {
                    entry_init.clone()
                } else {
                    let mut acc = entry_init.clone();
                    for &p in &preds[0] {
                        acc.retain(|v| out_sets[p].contains(v));
                    }
                    acc
                }
            } else {
                let mut acc = all_non_escaped.clone();
                for &p in &preds[bi] {
                    acc.retain(|v| out_sets[p].contains(v));
                }
                acc
            };
            let new_out: HashSet<u32> = new_in.union(&blocks[bi].defined_here).copied().collect();
            if new_in != in_sets[bi] || new_out != out_sets[bi] {
                in_sets[bi] = new_in;
                out_sets[bi] = new_out;
                changed = true;
            }
        }
    }
    if changed {
        return;
    }

    for bi in 0..n {
        if !reachable[bi] {
            continue;
        }
        let mut defined = in_sets[bi].clone();
        for &inst in &blocks[bi].insts {
            if inst.opcode == op::STORE && inst.operands.len() >= 2 {
                let ptr = inst.operands[0];
                if local_vars.contains(&ptr) && !escaped_locals.contains(&ptr) {
                    defined.insert(ptr);
                }
            } else if inst.opcode == op::LOAD && inst.operands.len() >= 3 {
                let res = inst.operands[1];
                let ptr = inst.operands[2];
                if local_vars.contains(&ptr) && defined.contains(&ptr) {
                    out_loads.insert(res);
                }
            }
        }
    }
    let _ = blocks[0].label;
}

impl<'a> ProvenanceCtx<'a> {
    fn strip_copies(&self, mut id: u32) -> u32 {
        for _ in 0..16 {
            let Some(inst) = self.m.index.def_inst(id) else {
                break;
            };
            if matches!(inst.opcode, op::COPY_OBJECT | op::BITCAST) && inst.operands.len() >= 3 {
                id = inst.operands[2];
            } else {
                break;
            }
        }
        id
    }

    fn new(m: &'a BorrowedModule<'a>) -> Self {
        let mut pc_var = None;
        let mut pc_block_ty = None;
        for var in m.index.global_variables() {
            if var.storage_class == storage::PUSH_CONSTANT {
                pc_var = Some(var.id);
                pc_block_ty = m.index.pointer_type(var.result_type).map(|(_, pt)| pt);
                break;
            }
        }
        let mut local_vars: HashSet<u32> = HashSet::new();
        let mut init_vars: HashSet<u32> = HashSet::new();
        let mut local_stores: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut escaped_locals: HashSet<u32> = HashSet::new();
        for var in &m.index.variables {
            if matches!(var.storage_class, storage::FUNCTION | storage::PRIVATE) {
                local_vars.insert(var.id);
                if let Some(init) = var.initializer {
                    init_vars.insert(var.id);
                    local_stores.entry(var.id).or_default().push(init);
                }
            }
        }
        for var in m.index.global_variables() {
            if let Some(init) = var.initializer
                && local_vars.contains(&init)
            {
                escaped_locals.insert(init);
            }
        }

        let reachable = m.index.reachable_functions();
        for func in &m.index.functions {
            if !reachable.contains(&func.id) {
                continue;
            }
            for &inst in m.index.function_instructions(func) {
                scan_inst_local_escapes(inst, &local_vars, &mut local_stores, &mut escaped_locals);
            }
        }

        let mut definite_init_loads: HashSet<u32> = HashSet::new();
        for func in &m.index.functions {
            if !reachable.contains(&func.id) {
                continue;
            }
            compute_definite_init_loads(
                m.index,
                func,
                &local_vars,
                &init_vars,
                &escaped_locals,
                &mut definite_init_loads,
            );
        }

        Self {
            m,
            pc_var,
            pc_block_ty,
            pushed: Pushed::of(m.shader),
            local_stores,
            escaped_locals,
            definite_init_loads,
            sym_memo: RefCell::new(HashMap::new()),
            ub_memo: RefCell::new(HashMap::new()),
            origin_memo: RefCell::new(HashMap::new()),
        }
    }

    fn int_width(&self, id: u32) -> Option<u32> {
        let ty = self.m.index.value_type(id)?;
        self.m.index.int_type(ty).map(|(w, _)| w)
    }

    fn pc_ptr_indices(&self, mut ptr: u32) -> Option<Vec<u32>> {
        let pc_var = self.pc_var?;
        let mut segments: Vec<Vec<u32>> = Vec::new();
        for _ in 0..16 {
            if ptr == pc_var {
                segments.reverse();
                return Some(segments.into_iter().flatten().collect());
            }
            let inst = self.m.index.def_inst(ptr)?;
            match inst.opcode {
                op::COPY_OBJECT if inst.operands.len() >= 3 => {
                    ptr = inst.operands[2];
                }
                op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN if inst.operands.len() >= 4 => {
                    let idxs: Option<Vec<u32>> =
                        inst.operands[3..].iter().map(|&c| self.m.index.const_u32(c)).collect();
                    segments.push(idxs?);
                    ptr = inst.operands[2];
                }
                _ => return None,
            }
        }
        None
    }

    fn pc_byte(&self, load_id: u32) -> Option<u32> {
        let inst = self.m.index.def_inst(self.strip_copies(load_id))?;
        if inst.opcode != op::LOAD || inst.operands.len() < 3 {
            return None;
        }
        let indices = self.pc_ptr_indices(inst.operands[2])?;
        let block_ty = self.pc_block_ty?;
        if self.m.index.member_offset(block_ty, 0).is_none() {
            return match indices.as_slice() {
                [0, dword] => dword.checked_mul(4),
                _ => None,
            };
        }
        self.m.index.bytes_to(block_ty, &indices)
    }

    fn pc_word(&self, load_id: u32) -> Option<u32> {
        let clean = self.strip_copies(load_id);
        let byte = self.pc_byte(clean)?;
        (byte % 4 == 0 && self.int_width(clean) != Some(64)).then_some(byte / 4)
    }

    fn eval_sym(
        &self,
        id: u32,
        depth: u32,
        visiting: &mut HashSet<u32>,
        steps: &mut usize,
        exact: &mut bool,
    ) -> BTreeSet<Sym> {
        let cap = |set: BTreeSet<Sym>| -> BTreeSet<Sym> {
            if set.len() <= MAX_SYM_VALUES {
                set
            } else if set.contains(&Sym::Invalid) {
                BTreeSet::from([Sym::Invalid])
            } else {
                BTreeSet::from([Sym::Dynamic])
            }
        };
        if let Some(cached) = self.sym_memo.borrow().get(&id) {
            return cached.clone();
        }
        if depth >= MAX_EVAL_DEPTH || *steps >= MAX_EVAL_STEPS {
            *exact = false;
            return BTreeSet::from([Sym::Invalid]);
        }
        *steps += 1;
        if let Some(c) = self.m.index.const_u32(id) {
            return BTreeSet::from([Sym::Const(c)]);
        }
        if !visiting.insert(id) {
            *exact = false;
            return BTreeSet::from([Sym::Invalid]);
        }
        let mut sub_exact = true;
        let res = if let Some(inst) = self.m.index.def_inst(id) {
            match inst.opcode {
                _ if let Some(src) = inst.forwarded_value() => {
                    self.eval_sym(src, depth + 1, visiting, steps, &mut sub_exact)
                }
                op::LOAD if inst.operands.len() >= 3 => {
                    let ptr = inst.operands[2];
                    if let Some(vals) = self.local_stores.get(&ptr)
                        && !vals.is_empty()
                    {
                        let mut out = BTreeSet::new();
                        if self.escaped_locals.contains(&ptr) || !self.definite_init_loads.contains(&id) {
                            out.insert(Sym::Dynamic);
                        }
                        for &v in vals {
                            out.extend(self.eval_sym(v, depth + 1, visiting, steps, &mut sub_exact));
                        }
                        if out.is_empty() { BTreeSet::from([Sym::Dynamic]) } else { cap(out) }
                    } else {
                        BTreeSet::from([Sym::Dynamic])
                    }
                }
                op::SELECT if inst.operands.len() >= 5 => {
                    let mut out = self.eval_sym(inst.operands[3], depth + 1, visiting, steps, &mut sub_exact);
                    out.extend(self.eval_sym(inst.operands[4], depth + 1, visiting, steps, &mut sub_exact));
                    if out.is_empty() { BTreeSet::from([Sym::Dynamic]) } else { cap(out) }
                }
                op::PHI if inst.operands.len() >= 4 => {
                    let mut out = BTreeSet::new();
                    for pair in inst.operands[2..].chunks_exact(2) {
                        out.extend(self.eval_sym(pair[0], depth + 1, visiting, steps, &mut sub_exact));
                    }
                    if out.is_empty() { BTreeSet::from([Sym::Dynamic]) } else { cap(out) }
                }
                op::EXT_INST
                    if inst.operands.len() >= 6
                        && self.m.index.is_glsl_ext_import(inst.operands[2])
                        && matches!(inst.operands[3], glsl_op::U_MIN | glsl_op::U_MAX) =>
                {
                    let xs = self.eval_sym(inst.operands[4], depth + 1, visiting, steps, &mut sub_exact);
                    let ys = self.eval_sym(inst.operands[5], depth + 1, visiting, steps, &mut sub_exact);
                    let is_min = inst.operands[3] == glsl_op::U_MIN;
                    let mut out = BTreeSet::new();
                    for &x in &xs {
                        for &y in &ys {
                            out.insert(match (x, y) {
                                (Sym::Const(a), Sym::Const(b)) => {
                                    Sym::Const(if is_min { a.min(b) } else { a.max(b) })
                                }
                                (Sym::Const(_) | Sym::Dynamic, Sym::Const(_) | Sym::Dynamic) => {
                                    Sym::Dynamic
                                }
                                _ => Sym::Invalid,
                            });
                        }
                    }
                    if out.is_empty() { BTreeSet::from([Sym::Dynamic]) } else { cap(out) }
                }
                op::I_ADD
                | op::I_SUB
                | op::I_MUL
                | op::SHIFT_LEFT_LOGICAL
                | op::SHIFT_RIGHT_LOGICAL
                | op::BITWISE_OR
                | op::BITWISE_AND
                    if inst.operands.len() >= 4 =>
                {
                    let xs = self.eval_sym(inst.operands[2], depth + 1, visiting, steps, &mut sub_exact);
                    let ys = self.eval_sym(inst.operands[3], depth + 1, visiting, steps, &mut sub_exact);
                    let mut out = BTreeSet::new();
                    for &x in &xs {
                        for &y in &ys {
                            out.insert(Sym::apply(inst.opcode, x, y));
                        }
                    }
                    if out.is_empty() { BTreeSet::from([Sym::Dynamic]) } else { cap(out) }
                }
                _ => BTreeSet::from([Sym::Dynamic]),
            }
        } else {
            BTreeSet::from([Sym::Dynamic])
        };
        visiting.remove(&id);
        if sub_exact {
            self.sym_memo.borrow_mut().insert(id, res.clone());
        } else {
            *exact = false;
        }
        res
    }

    fn direct_upper_bound(
        &self,
        id: u32,
        depth: u32,
        visiting: &mut HashSet<u32>,
        steps: &mut usize,
        exact: &mut bool,
    ) -> Option<u32> {
        if let Some(&cached) = self.ub_memo.borrow().get(&id) {
            return cached;
        }
        if depth >= 32 || *steps >= MAX_EVAL_STEPS {
            *exact = false;
            return None;
        }
        *steps += 1;
        if let Some(c) = self.m.index.const_u32(id) {
            return Some(c);
        }
        if !visiting.insert(id) {
            *exact = false;
            return None;
        }
        let mut sub_exact = true;
        let res = match self.m.index.def_inst(id) {
            Some(inst) => match inst.opcode {
                _ if let Some(src) = inst.forwarded_value() => {
                    self.direct_upper_bound(src, depth + 1, visiting, steps, &mut sub_exact)
                }
                op::EXT_INST
                    if inst.operands.len() >= 6
                        && self.m.index.is_glsl_ext_import(inst.operands[2])
                        && inst.operands[3] == glsl_op::U_MIN =>
                {
                    let a = self.direct_upper_bound(inst.operands[4], depth + 1, visiting, steps, &mut sub_exact);
                    let b = self.direct_upper_bound(inst.operands[5], depth + 1, visiting, steps, &mut sub_exact);
                    match (a, b) {
                        (Some(x), Some(y)) => Some(x.min(y)),
                        (x, y) => x.or(y),
                    }
                }
                op::EXT_INST
                    if inst.operands.len() >= 6
                        && self.m.index.is_glsl_ext_import(inst.operands[2])
                        && inst.operands[3] == glsl_op::U_MAX =>
                {
                    let a = self.direct_upper_bound(inst.operands[4], depth + 1, visiting, steps, &mut sub_exact);
                    let b = self.direct_upper_bound(inst.operands[5], depth + 1, visiting, steps, &mut sub_exact);
                    a.zip(b).map(|(x, y)| x.max(y))
                }
                op::EXT_INST
                    if inst.operands.len() >= 7
                        && self.m.index.is_glsl_ext_import(inst.operands[2])
                        && inst.operands[3] == glsl_op::U_CLAMP =>
                {
                    self.direct_upper_bound(inst.operands[6], depth + 1, visiting, steps, &mut sub_exact)
                }
                op::SELECT if inst.operands.len() >= 5 => {
                    let a = self.direct_upper_bound(inst.operands[3], depth + 1, visiting, steps, &mut sub_exact);
                    let b = self.direct_upper_bound(inst.operands[4], depth + 1, visiting, steps, &mut sub_exact);
                    a.zip(b).map(|(x, y)| x.max(y))
                }
                op::PHI if inst.operands.len() >= 4 => {
                    let mut best = Some(0u32);
                    for pair in inst.operands[2..].chunks_exact(2) {
                        if let Some(b) =
                            self.direct_upper_bound(pair[0], depth + 1, visiting, steps, &mut sub_exact)
                        {
                            best = best.map(|acc| acc.max(b));
                        } else {
                            best = None;
                            break;
                        }
                    }
                    best
                }
                _ => None,
            },
            None => None,
        };
        visiting.remove(&id);
        if sub_exact {
            self.ub_memo.borrow_mut().insert(id, res);
        } else {
            *exact = false;
        }
        res
    }

    /// Null in every array of set 0, and so is its twin.
    fn is_null_slot(slot: u32) -> bool {
        const { assert!(NULL_SLOT == 0) };
        slot <= NULL_SLOT + 1
    }

    fn classify_const(slot: u32) -> OriginClass {
        if Self::is_null_slot(slot) { OriginClass::Sentinel } else { OriginClass::Const { slot } }
    }

    fn collect_origins(
        &self,
        id: u32,
        depth: u32,
        visiting: &mut HashSet<u32>,
        steps: &mut usize,
        exact: &mut bool,
    ) -> BTreeSet<OriginClass> {
        if let Some(cached) = self.origin_memo.borrow().get(&id) {
            return cached.clone();
        }
        if depth >= MAX_ORIGIN_DEPTH || *steps >= MAX_EVAL_STEPS {
            *exact = false;
            return BTreeSet::from([OriginClass::DynamicOrUnknown]);
        }
        *steps += 1;
        if let Some(c) = self.m.index.const_u32(id) {
            return BTreeSet::from([Self::classify_const(c)]);
        }
        if !visiting.insert(id) {
            *exact = false;
            return BTreeSet::from([OriginClass::DynamicOrUnknown]);
        }
        let mut sub_exact = true;
        let mut out = BTreeSet::new();
        if let Some(arms) = self.slot_origins(id) {
            out = arms;
        } else if let Some(inst) = self.m.index.def_inst(id) {
            match inst.opcode {
                _ if let Some(src) = inst.forwarded_value() => {
                    out.extend(self.collect_origins(
                        src,
                        depth + 1,
                        visiting,
                        steps,
                        &mut sub_exact,
                    ));
                }
                op::EXT_INST
                    if inst.operands.len() >= 6
                        && self.m.index.is_glsl_ext_import(inst.operands[2])
                        && inst.operands[3] == glsl_op::U_MIN =>
                {
                    let a = inst.operands[4];
                    let b = inst.operands[5];
                    if let (Some(ca), Some(cb)) =
                        (self.m.index.const_u32(a), self.m.index.const_u32(b))
                    {
                        out.insert(Self::classify_const(ca.min(cb)));
                    } else {
                        let mut ub_vis = HashSet::new();
                        let mut ub_steps = 0usize;
                        let mut ub_exact = true;
                        match self.direct_upper_bound(id, 0, &mut ub_vis, &mut ub_steps, &mut ub_exact) {
                            Some(ub) if Self::is_null_slot(ub) => {
                                out.insert(OriginClass::Sentinel);
                            }
                            Some(0) => {
                                out.insert(Self::classify_const(0));
                            }
                            _ => {
                                out.extend(self.collect_origins(
                                    a,
                                    depth + 1,
                                    visiting,
                                    steps,
                                    &mut sub_exact,
                                ));
                                out.extend(self.collect_origins(
                                    b,
                                    depth + 1,
                                    visiting,
                                    steps,
                                    &mut sub_exact,
                                ));
                            }
                        }
                    }
                }
                op::EXT_INST
                    if inst.operands.len() >= 6
                        && self.m.index.is_glsl_ext_import(inst.operands[2])
                        && inst.operands[3] == glsl_op::U_MAX =>
                {
                    let a = inst.operands[4];
                    let b = inst.operands[5];
                    if let (Some(ca), Some(cb)) =
                        (self.m.index.const_u32(a), self.m.index.const_u32(b))
                    {
                        out.insert(Self::classify_const(ca.max(cb)));
                    } else {
                        out.extend(self.collect_origins(
                            a,
                            depth + 1,
                            visiting,
                            steps,
                            &mut sub_exact,
                        ));
                        out.extend(self.collect_origins(
                            b,
                            depth + 1,
                            visiting,
                            steps,
                            &mut sub_exact,
                        ));
                    }
                }
                op::EXT_INST
                    if inst.operands.len() >= 7
                        && self.m.index.is_glsl_ext_import(inst.operands[2])
                        && inst.operands[3] == glsl_op::U_CLAMP =>
                {
                    let x = inst.operands[4];
                    let lo = inst.operands[5];
                    let hi = inst.operands[6];
                    if let (Some(cx), Some(clo), Some(chi)) = (
                        self.m.index.const_u32(x),
                        self.m.index.const_u32(lo),
                        self.m.index.const_u32(hi),
                    ) {
                        out.insert(Self::classify_const(cx.clamp(clo, chi)));
                    } else {
                        let mut ub_vis = HashSet::new();
                        let mut ub_steps = 0usize;
                        let mut ub_exact = true;
                        if let Some(ub) =
                            self.direct_upper_bound(id, 0, &mut ub_vis, &mut ub_steps, &mut ub_exact)
                            && Self::is_null_slot(ub)
                        {
                            out.insert(OriginClass::Sentinel);
                        } else {
                            out.extend(self.collect_origins(
                                x,
                                depth + 1,
                                visiting,
                                steps,
                                &mut sub_exact,
                            ));
                            out.extend(self.collect_origins(
                                lo,
                                depth + 1,
                                visiting,
                                steps,
                                &mut sub_exact,
                            ));
                            out.extend(self.collect_origins(
                                hi,
                                depth + 1,
                                visiting,
                                steps,
                                &mut sub_exact,
                            ));
                        }
                    }
                }
                op::SELECT if inst.operands.len() >= 5 => {
                    out.extend(self.collect_origins(
                        inst.operands[3],
                        depth + 1,
                        visiting,
                        steps,
                        &mut sub_exact,
                    ));
                    out.extend(self.collect_origins(
                        inst.operands[4],
                        depth + 1,
                        visiting,
                        steps,
                        &mut sub_exact,
                    ));
                }
                op::PHI if inst.operands.len() >= 4 => {
                    for pair in inst.operands[2..].chunks_exact(2) {
                        out.extend(self.collect_origins(
                            pair[0],
                            depth + 1,
                            visiting,
                            steps,
                            &mut sub_exact,
                        ));
                    }
                    if out.is_empty() {
                        out.insert(OriginClass::DynamicOrUnknown);
                    }
                }
                op::LOAD if inst.operands.len() >= 3 => {
                    let ptr = inst.operands[2];
                    if self.escaped_locals.contains(&ptr) || !self.definite_init_loads.contains(&id) {
                        out.insert(OriginClass::DynamicOrUnknown);
                    }
                    if let Some(vals) = self.local_stores.get(&ptr)
                        && !vals.is_empty()
                    {
                        for &v in vals {
                            out.extend(self.collect_origins(
                                v,
                                depth + 1,
                                visiting,
                                steps,
                                &mut sub_exact,
                            ));
                        }
                        if out.is_empty() {
                            out.insert(OriginClass::DynamicOrUnknown);
                        }
                    } else {
                        out.insert(OriginClass::DynamicOrUnknown);
                    }
                }
                op::I_ADD
                | op::I_SUB
                | op::I_MUL
                | op::SHIFT_LEFT_LOGICAL
                | op::SHIFT_RIGHT_LOGICAL
                | op::BITWISE_OR
                | op::BITWISE_AND => {
                    let mut sym_vis = HashSet::new();
                    let mut sym_steps = 0usize;
                    let mut sym_exact = true;
                    let syms = self.eval_sym(id, 0, &mut sym_vis, &mut sym_steps, &mut sym_exact);
                    if !sym_exact || syms.is_empty() || !syms.iter().all(|s| matches!(s, Sym::Const(_))) {
                        sub_exact = false;
                        out.insert(OriginClass::DynamicOrUnknown);
                    }
                    for s in syms {
                        if let Sym::Const(c) = s {
                            out.insert(Self::classify_const(c));
                        }
                    }
                }
                _ => {
                    out.insert(OriginClass::DynamicOrUnknown);
                }
            }
        } else {
            out.insert(OriginClass::DynamicOrUnknown);
        }
        visiting.remove(&id);
        if sub_exact {
            self.origin_memo.borrow_mut().insert(id, out.clone());
        } else {
            *exact = false;
        }
        out
    }

    fn trace_use(&self, u: &DescriptorUse) -> BTreeSet<OriginClass> {
        let mut out = BTreeSet::new();
        match u.index_id {
            Some(idx_id) => {
                let mut visiting = HashSet::new();
                let mut steps = 0usize;
                let mut exact = true;
                out = self.collect_origins(
                    idx_id,
                    0,
                    &mut visiting,
                    &mut steps,
                    &mut exact,
                );
                if !exact || out.is_empty() {
                    out.insert(OriginClass::DynamicOrUnknown);
                }
            }
            None => {
                out.insert(Self::classify_const(0));
            }
        }
        out
    }
}

fn summarize_origin(arms: &BTreeSet<OriginClass>) -> OriginClass {
    let non_sentinel: Vec<OriginClass> =
        arms.iter().copied().filter(|&o| o != OriginClass::Sentinel).collect();
    if non_sentinel.is_empty() {
        return OriginClass::Sentinel;
    }
    if non_sentinel.len() == 1 {
        return non_sentinel[0];
    }
    OriginClass::DynamicOrUnknown
}

fn effective_view(u: &DescriptorUse) -> Option<(u32, ViewTuple)> {
    let v = u.view?;
    let eff = if u.is_depth_compare { ViewTuple { depth: 1, ..v } } else { v };
    Some((u.binding, eff))
}

fn is_homogeneous(uses: &[DescriptorUse], heap_indices: &[usize]) -> bool {
    let mut unique: Vec<(u32, ViewTuple)> = Vec::new();
    for &idx in heap_indices {
        let Some(pair) = effective_view(&uses[idx]) else {
            return false;
        };
        if !unique.contains(&pair) {
            unique.push(pair);
        }
    }
    for (i, &(ba, va)) in unique.iter().enumerate() {
        for &(bb, vb) in &unique[i..] {
            if !views_compatible(&va, &vb, ba, bb) {
                return false;
            }
        }
    }
    true
}

type IssueDedupKey = (&'static str, u32, Option<ViewTuple>, OriginClass, u32, Option<ViewTuple>, OriginClass);

fn canonical_issue_key(
    code: &'static str,
    u1: &DescriptorUse,
    o1: OriginClass,
    u2: &DescriptorUse,
    o2: OriginClass,
) -> IssueDedupKey {
    let left = (u1.binding, u1.view, o1);
    let right = (u2.binding, u2.view, o2);
    if left <= right {
        (code, left.0, left.1, left.2, right.0, right.1, right.2)
    } else {
        (code, right.0, right.1, right.2, left.0, left.1, left.2)
    }
}

/// Slots behind the end of the arrays among what `u` may name: no set has them, whatever the reader's type.
fn slots_outside_the_set<'a>(m: &'a BorrowedModule<'_>, u: &'a DescriptorUse, arms: &'a BTreeSet<OriginClass>) -> impl Iterator<Item = Issue> + 'a {
    arms.iter().filter_map(move |&arm| {
        let OriginClass::Const { slot } = arm else { return None };
        let why = format!("slot {slot} of binding {} (word {}): the set has {FINAL_VIEW_SLOTS}", u.binding, u.inst_offset);
        (slot >= FINAL_VIEW_SLOTS).then(|| Issue::for_module(GateId::G1Descriptors, "slot_outside_the_set", m.key, Some(m.stage), why))
    })
}

/// Whether `u` asks an image of the set for its extents.
pub(crate) fn asks_extents(u: &DescriptorUse) -> bool {
    u.access_kind == AccessKind::Query
        && u.set == SET_BINDLESS
        && is_view_heap_binding(u.binding)
        && matches!(u.opcode, op::IMAGE_QUERY_SIZE_LOD | op::IMAGE_QUERY_SIZE | op::IMAGE_QUERY_LEVELS | op::IMAGE_QUERY_SAMPLES)
}

/// How many uses ask a view of the program itself, found by its record, for its extents.
pub(crate) fn record_size_queries(m: &BorrowedModule<'_>, view_map: &ViewMap) -> u32 {
    let asked: Vec<u32> = view_map.uses.iter().filter(|u| asks_extents(u)).filter_map(|u| u.index_id).collect();
    if asked.is_empty() {
        return 0;
    }
    let ctx = ProvenanceCtx::new(m);
    asked.into_iter().filter(|&slot| ctx.is_of_a_record(slot)).count() as u32
}

pub fn analyze_aliasing(m: &BorrowedModule<'_>, view_map: &mut ViewMap) -> (Vec<Issue>, u64) {
    let of_the_set: Vec<usize> = (0..view_map.uses.len())
        .filter(|&i| view_map.uses[i].set == SET_BINDLESS && view_map.uses[i].binding != BIND_SAMPLER_HEAP)
        .collect();
    if of_the_set.is_empty() {
        return (Vec::new(), 0);
    }
    let ctx = ProvenanceCtx::new(m);
    let mut issues = Vec::new();
    let (mut heap_indices, mut arms_per_use) = (Vec::new(), Vec::new());
    for idx in of_the_set {
        let arms = ctx.trace_use(&view_map.uses[idx]);
        issues.extend(slots_outside_the_set(m, &view_map.uses[idx], &arms));
        if is_view_heap_binding(view_map.uses[idx].binding) {
            view_map.uses[idx].origin = summarize_origin(&arms);
            heap_indices.push(idx);
            arms_per_use.push(arms);
        }
    }
    if is_homogeneous(&view_map.uses, &heap_indices) {
        return (issues, 0);
    }

    let mut emitted_keys: HashSet<IssueDedupKey> = HashSet::new();
    let mut distinct_table_pairs: BTreeSet<((u8, u32), (u8, u32))> = BTreeSet::new();

    for i_pos in 0..heap_indices.len() {
        for j_pos in (i_pos + 1)..heap_indices.len() {
            let ua = &view_map.uses[heap_indices[i_pos]];
            let ub = &view_map.uses[heap_indices[j_pos]];
            if descriptor_uses_compatible(ua, ub) {
                continue;
            }
            for &arm_a in &arms_per_use[i_pos] {
                for &arm_b in &arms_per_use[j_pos] {
                    match classify_origin_pair(arm_a, arm_b) {
                        PairVerdict::Disjoint => {}
                        PairVerdict::DefiniteConflict => {
                            let dkey = canonical_issue_key("descriptor_conflict", ua, arm_a, ub, arm_b);
                            if emitted_keys.insert(dkey) {
                                issues.push(Issue::for_module(
                                    GateId::G1Descriptors,
                                    "descriptor_conflict",
                                    m.key,
                                    Some(m.stage),
                                    format!(
                                        "incompatible views on same descriptor slot: binding {} {:?} ({arm_a:?}, word {}) vs binding {} {:?} ({arm_b:?}, word {})",
                                        ua.binding, ua.view, ua.inst_offset, ub.binding, ub.view, ub.inst_offset
                                    ),
                                ));
                            }
                        }
                        PairVerdict::UnprovenAlias => {
                            let dkey = canonical_issue_key("unproven_alias", ua, arm_a, ub, arm_b);
                            if emitted_keys.insert(dkey) {
                                issues.push(Issue::for_module(
                                    GateId::G1Descriptors,
                                    "unproven_alias",
                                    m.key,
                                    Some(m.stage),
                                    format!(
                                        "unproven alias between incompatible views: binding {} {:?} ({arm_a:?}, word {}) vs binding {} {:?} ({arm_b:?}, word {})",
                                        ua.binding, ua.view, ua.inst_offset, ub.binding, ub.view, ub.inst_offset
                                    ),
                                ));
                            }
                        }
                        PairVerdict::DistinctTableCrossType => {
                            if let (Some((s1, e1)), Some((s2, e2))) =
                                (title_table_entry(arm_a), title_table_entry(arm_b))
                            {
                                let p = if (s1, e1) <= (s2, e2) {
                                    ((s1, e1), (s2, e2))
                                } else {
                                    ((s2, e2), (s1, e1))
                                };
                                distinct_table_pairs.insert(p);
                            }
                        }
                    }
                }
            }
        }
    }

    (issues, distinct_table_pairs.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::inspect_module;
    use crate::parity::{FeatureProfile, ModuleKey, ShaderId, SubgroupOps};
    use crate::spirv::{MAGIC, MAX_VERSION, ModuleIndex};
    use vesuvite_shader::HwStage;
    use vesuvite_shader::emit_spirv::{
        SpirvCapabilities, SpirvShader,
        types::{
            BIND_SAMPLED_IMAGE, BIND_STORAGE_IMAGE, BIND_STORAGE_TEXEL, BIND_UNIFORM_TEXEL,
            cap, dim, exec_mode, exec_model, img_fmt, mem_op,
        },
    };

    fn inst(opcode: u16, operands: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(1 + operands.len());
        out.push((((1 + operands.len()) as u32) << 16) | u32::from(opcode));
        out.extend_from_slice(operands);
        out
    }

    fn encode_str(s: &str) -> Vec<u32> {
        let bytes = s.as_bytes();
        let mut words = vec![0u32; (bytes.len() + 1).div_ceil(4)];
        for (i, &b) in bytes.iter().enumerate() {
            words[i / 4] |= u32::from(b) << ((i % 4) * 8);
        }
        words
    }

    fn module_with(bound: u32, insts: &[Vec<u32>]) -> Vec<u32> {
        let mut w = vec![MAGIC, MAX_VERSION, 0, bound, 0];
        for i in insts {
            w.extend_from_slice(i);
        }
        w
    }

    fn test_profile() -> FeatureProfile {
        FeatureProfile {
            id: "linux-w64-v1".into(),
            kind: "static_offline_profile".into(),
            host_wave: 64,
            target_spirv_env: "vulkan1.3".into(),
            geometry_shader: true,
            tessellation_point_size: false,
            geometry_point_size: false,
            shader_int64: true,
            shader_int16: true,
            shader_int8: true,
            shader_float16: true,
            shader_float64: false,
            shader_image_gather_extended: true,
            shader_storage_image_multisample: true,
            shader_uniform_buffer_array_dynamic_indexing: false,
            shader_sampled_image_array_dynamic_indexing: true,
            shader_storage_buffer_array_dynamic_indexing: true,
            shader_storage_image_array_dynamic_indexing: true,
            shader_clip_distance: true,
            shader_cull_distance: true,
            image_cube_array: true,
            sample_rate_shading: true,
            shader_resource_min_lod: true,
            shader_storage_image_extended_formats: true,
            interpolation_function: true,
            storage_buffer_16bit: true,
            uniform_and_storage_buffer_16bit: true,
            storage_buffer_8bit: true,
            uniform_and_storage_buffer_8bit: true,
            multi_viewport: true,
            shader_output_layer: true,
            shader_output_viewport_index: true,
            shader_draw_parameters: true,
            shader_signed_zero_inf_nan_preserve_float32: true,
            shader_rounding_mode_rte_float32: true,
            shader_buffer_int64_atomics: true,
            shader_shared_int64_atomics: true,
            shader_image_int64_atomics: true,
            storage_image_read_without_format: true,
            storage_image_write_without_format: true,
            subgroup_stages: vec![HwStage::Vs, HwStage::Ps, HwStage::Ms, HwStage::Cs],
            subgroup_ops: SubgroupOps {
                basic: true,
                vote: true,
                arithmetic: true,
                ballot: true,
                shuffle: true,
                shuffle_relative: true,
                quad: true,
                clustered: true,
            },
            subgroup_size_control: true,
            compute_full_subgroups: true,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            max_compute_workgroup_subgroups: 32,
            required_subgroup_size_stages: vec![HwStage::Ps, HwStage::Ms, HwStage::Cs],
            descriptor_indexing: true,
            runtime_descriptor_array: true,
            shader_uniform_texel_buffer_array_dynamic_indexing: true,
            shader_storage_texel_buffer_array_dynamic_indexing: true,
            shader_uniform_buffer_array_non_uniform_indexing: false,
            shader_sampled_image_array_non_uniform_indexing: true,
            shader_storage_buffer_array_non_uniform_indexing: true,
            shader_storage_image_array_non_uniform_indexing: true,
            shader_uniform_texel_buffer_array_non_uniform_indexing: true,
            shader_storage_texel_buffer_array_non_uniform_indexing: true,
            vulkan_memory_model: true,
            vulkan_memory_model_device_scope: true,
            buffer_device_address: true,
            maintenance4: true,
            ray_query: true,
            mesh_shader: true,
            fragment_shader_barycentric: true,
            fragment_shader_pixel_interlock: true,
            fragment_shader_sample_interlock: false,
            shader_demote_to_helper_invocation: true,
            shader_stencil_export: false,
            shader_maximal_reconvergence: true,
            shader_quad_control: true,
            shader_subgroup_uniform_control_flow: false,
            compute_derivative_group_quads: true,
            compute_derivative_group_linear: true,
        }
    }

    fn empty_shader(stage: HwStage) -> SpirvShader {
        SpirvShader {
            stage,
            spirv: Vec::new(),
            entry_point: "main",
            workgroup_size: Some([64, 1, 1]),
            required_subgroup_size: None,
            mesh_info: None,
            capabilities: SpirvCapabilities::default(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_bindings: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0, 0],
            constant_reads: Vec::new(),
            input_semantics: Vec::new(),
            output_semantics: Vec::new(),
            prim_output_semantics: Vec::new(),
            push_plan: None,
        }
    }

    fn run_inspect_with_profile(
        words: &[u32],
        shader: &SpirvShader,
        profile: &FeatureProfile,
    ) -> crate::parity::DescriptorInspectResult {
        let options = profile.spirv_options();
        let index = ModuleIndex::build(words).expect("valid module");
        let bm = BorrowedModule {
            key: ModuleKey {
                id: ShaderId { title_be: 0x1111_2222_3333_4444, digest_le: 0x5555_6666_7777_8888 },
                wave: 64,
            },
            stage: shader.stage,
            profile,
            options: &options,
            shader,
            index: &index,
            is_replacement: false,
        };
        inspect_module(&bm)
    }

    fn run_inspect(words: &[u32], shader: &SpirvShader) -> crate::parity::DescriptorInspectResult {
        let profile = test_profile();
        run_inspect_with_profile(words, shader, &profile)
    }

    #[test]
    fn pair_table_is_exhaustive_symmetric_and_matches_spec() {
        let s = OriginClass::Sentinel;
        let c_low = OriginClass::Const { slot: 10 };
        let c_low2 = OriginClass::Const { slot: 20 };
        let c_own = OriginClass::Const { slot: FIRST_VIEW_SLOT - 1 };
        let m1 = OriginClass::Materialized {
            base_slot: 0,
            base_entry: 1,
            mat_kind: MaterializedKind::HalfView,
        };
        let m2 = OriginClass::Materialized {
            base_slot: 0,
            base_entry: 2,
            mat_kind: MaterializedKind::HalfView,
        };
        let t1 = OriginClass::TableFixed { slot: 0, entry: 1 };
        let t2 = OriginClass::TableFixed { slot: 0, entry: 2 };
        let dyn_u = OriginClass::DynamicOrUnknown;

        let all = [s, c_low, c_low2, c_own, m1, m2, t1, t2, dyn_u];
        for &a in &all {
            for &b in &all {
                assert_eq!(
                    classify_origin_pair(a, b),
                    classify_origin_pair(b, a),
                    "asymmetric pair ({a:?}, {b:?})"
                );
            }
        }

        for &x in &all {
            assert_eq!(classify_origin_pair(s, x), PairVerdict::Disjoint);
        }
        assert_eq!(classify_origin_pair(c_low, c_low), PairVerdict::DefiniteConflict);
        assert_eq!(classify_origin_pair(c_low, c_low2), PairVerdict::Disjoint);
        assert_eq!(classify_origin_pair(m1, m1), PairVerdict::DefiniteConflict);
        assert_eq!(classify_origin_pair(m1, m2), PairVerdict::Disjoint);
        assert_eq!(classify_origin_pair(m1, t1), PairVerdict::Disjoint);
        assert_eq!(classify_origin_pair(m1, c_low), PairVerdict::UnprovenAlias);
        assert_eq!(classify_origin_pair(m1, c_own), PairVerdict::Disjoint);
        assert_eq!(classify_origin_pair(t1, t1), PairVerdict::DefiniteConflict);
        assert_eq!(classify_origin_pair(t1, t2), PairVerdict::DistinctTableCrossType);
        assert_eq!(classify_origin_pair(c_low, t1), PairVerdict::UnprovenAlias);
        assert_eq!(classify_origin_pair(c_own, t1), PairVerdict::Disjoint);
        for &x in &[c_low, c_own, m1, t1, dyn_u] {
            assert_eq!(classify_origin_pair(dyn_u, x), PairVerdict::UnprovenAlias);
        }
    }

    fn two_const_fetch_module(
        ty1: (u32, u32, u32, u32, u32, u32, u32),
        bind1: u32,
        slot1: u32,
        ty2: (u32, u32, u32, u32, u32, u32, u32),
        bind2: u32,
        slot2: u32,
    ) -> Vec<u32> {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(encode_str("main"));
        let op1 = if bind1 == BIND_STORAGE_IMAGE || bind1 == BIND_STORAGE_TEXEL {
            op::IMAGE_READ
        } else {
            op::IMAGE_FETCH
        };
        let op2 = if bind2 == BIND_STORAGE_IMAGE || bind2 == BIND_STORAGE_TEXEL {
            op::IMAGE_READ
        } else {
            op::IMAGE_FETCH
        };
        module_with(
            80,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::EXECUTION_MODE, &[10, exec_mode::LOCAL_SIZE, 64, 1, 1]),
                inst(op::DECORATE, &[30, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[30, dec::BINDING, bind1]),
                inst(op::DECORATE, &[31, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[31, dec::BINDING, bind2]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_FLOAT, &[3, 32]),
                inst(op::TYPE_INT, &[4, 32, 0]),
                inst(op::TYPE_INT, &[5, 32, 1]),
                inst(op::TYPE_INT, &[6, 64, 0]),
                inst(op::TYPE_VECTOR, &[7, 3, 4]),
                inst(op::TYPE_VECTOR, &[8, 4, 2]),
                inst(op::TYPE_IMAGE, &[20, ty1.0, ty1.1, ty1.2, ty1.3, ty1.4, ty1.5, ty1.6]),
                inst(op::TYPE_RUNTIME_ARRAY, &[21, 20]),
                inst(op::TYPE_POINTER, &[22, storage::UNIFORM_CONSTANT, 21]),
                inst(op::TYPE_POINTER, &[23, storage::UNIFORM_CONSTANT, 20]),
                inst(op::TYPE_IMAGE, &[24, ty2.0, ty2.1, ty2.2, ty2.3, ty2.4, ty2.5, ty2.6]),
                inst(op::TYPE_RUNTIME_ARRAY, &[25, 24]),
                inst(op::TYPE_POINTER, &[26, storage::UNIFORM_CONSTANT, 25]),
                inst(op::TYPE_POINTER, &[27, storage::UNIFORM_CONSTANT, 24]),
                inst(op::CONSTANT, &[4, 40, slot1]),
                inst(op::CONSTANT, &[4, 41, slot2]),
                inst(op::CONSTANT_NULL, &[8, 42]),
                inst(op::VARIABLE, &[22, 30, storage::UNIFORM_CONSTANT]),
                inst(op::VARIABLE, &[26, 31, storage::UNIFORM_CONSTANT]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[50]),
                inst(op::ACCESS_CHAIN, &[23, 51, 30, 40]),
                inst(op::LOAD, &[20, 52, 51]),
                inst(op1, &[7, 53, 52, 42]),
                inst(op::ACCESS_CHAIN, &[27, 54, 31, 41]),
                inst(op::LOAD, &[24, 55, 54]),
                inst(op2, &[7, 56, 55, 42]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        )
    }

    #[test]
    fn same_slot_conflicts_catch_float_uint_sint_u64_dim_array_ms_format_and_depth() {
        let shader = empty_shader(HwStage::Cs);

        let w_fu = two_const_fetch_module(
            (3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN),
            BIND_SAMPLED_IMAGE,
            7,
            (4, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN),
            BIND_SAMPLED_IMAGE,
            7,
        );
        let r_fu = run_inspect(&w_fu, &shader);
        assert!(r_fu.issues.iter().any(|i| i.code == "descriptor_conflict"));

        let w_us = two_const_fetch_module(
            (4, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN),
            BIND_SAMPLED_IMAGE,
            7,
            (5, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN),
            BIND_SAMPLED_IMAGE,
            7,
        );
        assert!(run_inspect(&w_us, &shader).issues.iter().any(|i| i.code == "descriptor_conflict"));

        let w_u64 = two_const_fetch_module(
            (4, dim::DIM_2D, 0, 0, 0, 2, img_fmt::R32UI),
            BIND_STORAGE_IMAGE,
            7,
            (6, dim::DIM_2D, 0, 0, 0, 2, img_fmt::R64UI),
            BIND_STORAGE_IMAGE,
            7,
        );
        assert!(run_inspect(&w_u64, &shader).issues.iter().any(|i| i.code == "descriptor_conflict"));

        let w_dim = two_const_fetch_module(
            (3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN),
            BIND_SAMPLED_IMAGE,
            7,
            (3, dim::DIM_3D, 0, 0, 0, 1, img_fmt::UNKNOWN),
            BIND_SAMPLED_IMAGE,
            7,
        );
        assert!(run_inspect(&w_dim, &shader).issues.iter().any(|i| i.code == "descriptor_conflict"));

        let w_arr = two_const_fetch_module(
            (3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN),
            BIND_SAMPLED_IMAGE,
            7,
            (3, dim::DIM_2D, 0, 1, 0, 1, img_fmt::UNKNOWN),
            BIND_SAMPLED_IMAGE,
            7,
        );
        assert!(run_inspect(&w_arr, &shader).issues.iter().any(|i| i.code == "descriptor_conflict"));

        let w_ms = two_const_fetch_module(
            (3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN),
            BIND_SAMPLED_IMAGE,
            7,
            (3, dim::DIM_2D, 0, 0, 1, 1, img_fmt::UNKNOWN),
            BIND_SAMPLED_IMAGE,
            7,
        );
        assert!(run_inspect(&w_ms, &shader).issues.iter().any(|i| i.code == "descriptor_conflict"));

        let w_fmt = two_const_fetch_module(
            (3, dim::DIM_2D, 0, 0, 0, 2, img_fmt::R32F),
            BIND_STORAGE_IMAGE,
            7,
            (3, dim::DIM_2D, 0, 0, 0, 2, img_fmt::RGBA32F),
            BIND_STORAGE_IMAGE,
            7,
        );
        assert!(run_inspect(&w_fmt, &shader).issues.iter().any(|i| i.code == "descriptor_conflict"));

        let w_depth = two_const_fetch_module(
            (3, dim::DIM_2D, 1, 0, 0, 1, img_fmt::UNKNOWN),
            BIND_SAMPLED_IMAGE,
            7,
            (3, dim::DIM_2D, 0, 0, 0, 2, img_fmt::UNKNOWN),
            BIND_STORAGE_IMAGE,
            7,
        );
        assert!(run_inspect(&w_depth, &shader).issues.iter().any(|i| i.code == "descriptor_conflict"));

        let w_disjoint = two_const_fetch_module(
            (3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN),
            BIND_SAMPLED_IMAGE,
            7,
            (4, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN),
            BIND_SAMPLED_IMAGE,
            8,
        );
        let r_disjoint = run_inspect(&w_disjoint, &shader);
        assert!(r_disjoint.issues.is_empty(), "disjoint constants must pass: {:?}", r_disjoint.issues);
    }

    #[test]
    fn homogeneous_dynamic_bindless_passes_and_heterogeneous_dynamic_fails() {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(encode_str("main"));
        let make = |second_scalar: u32| {
            module_with(
                80,
                &[
                    inst(op::CAPABILITY, &[cap::SHADER]),
                    inst(op::MEMORY_MODEL, &[0, 1]),
                    inst(op::ENTRY_POINT, &ep),
                    inst(op::DECORATE, &[30, dec::DESCRIPTOR_SET, 0]),
                    inst(op::DECORATE, &[30, dec::BINDING, BIND_SAMPLED_IMAGE]),
                    inst(op::DECORATE, &[31, dec::DESCRIPTOR_SET, 0]),
                    inst(op::DECORATE, &[31, dec::BINDING, BIND_SAMPLED_IMAGE]),
                    inst(op::DECORATE, &[32, dec::BUILTIN, 28]),
                    inst(op::TYPE_VOID, &[1]),
                    inst(op::TYPE_FUNCTION, &[2, 1]),
                    inst(op::TYPE_FLOAT, &[3, 32]),
                    inst(op::TYPE_INT, &[4, 32, 0]),
                    inst(op::TYPE_VECTOR, &[5, 3, 4]),
                    inst(op::TYPE_VECTOR, &[6, 4, 2]),
                    inst(op::TYPE_VECTOR, &[7, 4, 3]),
                    inst(op::TYPE_POINTER, &[8, storage::INPUT, 7]),
                    inst(op::TYPE_IMAGE, &[20, 3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                    inst(op::TYPE_RUNTIME_ARRAY, &[21, 20]),
                    inst(op::TYPE_POINTER, &[22, storage::UNIFORM_CONSTANT, 21]),
                    inst(op::TYPE_POINTER, &[23, storage::UNIFORM_CONSTANT, 20]),
                    inst(op::TYPE_IMAGE, &[24, second_scalar, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                    inst(op::TYPE_RUNTIME_ARRAY, &[25, 24]),
                    inst(op::TYPE_POINTER, &[26, storage::UNIFORM_CONSTANT, 25]),
                    inst(op::TYPE_POINTER, &[27, storage::UNIFORM_CONSTANT, 24]),
                    inst(op::CONSTANT_NULL, &[6, 40]),
                    inst(op::VARIABLE, &[22, 30, storage::UNIFORM_CONSTANT]),
                    inst(op::VARIABLE, &[26, 31, storage::UNIFORM_CONSTANT]),
                    inst(op::VARIABLE, &[8, 32, storage::INPUT]),
                    inst(op::FUNCTION, &[1, 10, 0, 2]),
                    inst(op::LABEL, &[50]),
                    inst(op::LOAD, &[7, 51, 32]),
                    inst(op::COMPOSITE_EXTRACT, &[4, 52, 51, 0]),
                    inst(op::ACCESS_CHAIN, &[23, 53, 30, 52]),
                    inst(op::LOAD, &[20, 54, 53]),
                    inst(op::IMAGE_FETCH, &[5, 55, 54, 40]),
                    inst(op::ACCESS_CHAIN, &[27, 56, 31, 52]),
                    inst(op::LOAD, &[24, 57, 56]),
                    inst(op::IMAGE_FETCH, &[5, 58, 57, 40]),
                    inst(op::RETURN, &[]),
                    inst(op::FUNCTION_END, &[]),
                ],
            )
        };
        let shader = empty_shader(HwStage::Cs);
        let pass = run_inspect(&make(3), &shader);
        assert!(pass.issues.is_empty(), "homogeneous dynamic bindless must pass");
        let fail = run_inspect(&make(4), &shader);
        assert!(fail.issues.iter().any(|i| i.code == "unproven_alias"));
    }

    #[test]
    fn select_and_umin_preserve_unknown_arms_and_only_the_null_slot_is_exempt() {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(encode_str("main"));
        let words = module_with(
            90,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::EXT_INST_IMPORT, &[&[1], encode_str("GLSL.std.450").as_slice()].concat()),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::DECORATE, &[30, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[30, dec::BINDING, BIND_SAMPLED_IMAGE]),
                inst(op::DECORATE, &[31, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[31, dec::BINDING, BIND_SAMPLED_IMAGE]),
                inst(op::DECORATE, &[32, dec::BUILTIN, 28]),
                inst(op::TYPE_VOID, &[2]),
                inst(op::TYPE_FUNCTION, &[3, 2]),
                inst(op::TYPE_FLOAT, &[4, 32]),
                inst(op::TYPE_INT, &[5, 32, 0]),
                inst(op::TYPE_BOOL, &[6]),
                inst(op::TYPE_VECTOR, &[7, 4, 4]),
                inst(op::TYPE_VECTOR, &[8, 5, 2]),
                inst(op::TYPE_VECTOR, &[9, 5, 3]),
                inst(op::TYPE_POINTER, &[11, storage::INPUT, 9]),
                inst(op::TYPE_IMAGE, &[20, 4, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[21, 20]),
                inst(op::TYPE_POINTER, &[22, storage::UNIFORM_CONSTANT, 21]),
                inst(op::TYPE_POINTER, &[23, storage::UNIFORM_CONSTANT, 20]),
                inst(op::TYPE_IMAGE, &[24, 5, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[25, 24]),
                inst(op::TYPE_POINTER, &[26, storage::UNIFORM_CONSTANT, 25]),
                inst(op::TYPE_POINTER, &[27, storage::UNIFORM_CONSTANT, 24]),
                inst(op::CONSTANT, &[5, 40, 10]),
                inst(op::CONSTANT, &[5, 41, 20]),
                inst(op::CONSTANT, &[5, 42, 524_287]),
                inst(op::CONSTANT_TRUE, &[6, 43]),
                inst(op::CONSTANT_NULL, &[8, 44]),
                inst(op::VARIABLE, &[22, 30, storage::UNIFORM_CONSTANT]),
                inst(op::VARIABLE, &[26, 31, storage::UNIFORM_CONSTANT]),
                inst(op::VARIABLE, &[11, 32, storage::INPUT]),
                inst(op::FUNCTION, &[2, 10, 0, 3]),
                inst(op::LABEL, &[50]),
                inst(op::LOAD, &[9, 51, 32]),
                inst(op::COMPOSITE_EXTRACT, &[5, 52, 51, 0]),
                inst(op::SELECT, &[5, 53, 43, 40, 52]),
                inst(op::EXT_INST, &[5, 54, 1, glsl_op::U_MIN, 53, 42]),
                inst(op::ACCESS_CHAIN, &[23, 55, 30, 54]),
                inst(op::LOAD, &[20, 56, 55]),
                inst(op::IMAGE_FETCH, &[7, 57, 56, 44]),
                inst(op::ACCESS_CHAIN, &[27, 58, 31, 41]),
                inst(op::LOAD, &[24, 59, 58]),
                inst(op::IMAGE_FETCH, &[7, 60, 59, 44]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let shader = empty_shader(HwStage::Cs);
        let res = run_inspect(&words, &shader);
        assert!(res.issues.iter().any(|i| i.code == "unproven_alias"));

        let typed_twice = |slot| {
            two_const_fetch_module(
                (3, dim::DIM_2D, 0, 0, 0, 2, img_fmt::R32F),
                BIND_STORAGE_IMAGE,
                slot,
                (4, dim::DIM_2D, 0, 0, 0, 2, img_fmt::R32UI),
                BIND_STORAGE_IMAGE,
                slot,
            )
        };
        let codes = |slot| run_inspect(&typed_twice(slot), &shader).issues.into_iter().map(|i| i.code).collect::<Vec<_>>();
        assert_eq!(codes(NULL_SLOT), [""; 0], "null in every array");
        assert_eq!(codes(FIRST_VIEW_SLOT), ["descriptor_conflict"]);
        assert_eq!(codes(389_118), ["descriptor_conflict"], "the lists' null is a view like any other");
        assert_eq!(codes(524_287), ["slot_outside_the_set", "slot_outside_the_set", "descriptor_conflict"], "the lists' other null");
        assert_eq!(codes(FINAL_VIEW_SLOTS), ["slot_outside_the_set", "slot_outside_the_set", "descriptor_conflict"]);
    }

    #[test]
    fn dref_op_on_depth0_float_conflicts_with_storage_and_passes_with_sampled() {
        let mut ep = vec![exec_model::FRAGMENT, 10];
        ep.extend(encode_str("main"));
        let build = |second_is_storage: bool| {
            let bind2 = if second_is_storage { BIND_STORAGE_IMAGE } else { BIND_SAMPLED_IMAGE };
            let role2 = if second_is_storage { 2 } else { 1 };
            let op2 = if second_is_storage { op::IMAGE_READ } else { op::IMAGE_FETCH };
            module_with(
                80,
                &[
                    inst(op::CAPABILITY, &[cap::SHADER]),
                    inst(op::MEMORY_MODEL, &[0, 1]),
                    inst(op::ENTRY_POINT, &ep),
                    inst(op::DECORATE, &[30, dec::DESCRIPTOR_SET, 0]),
                    inst(op::DECORATE, &[30, dec::BINDING, BIND_SAMPLED_IMAGE]),
                    inst(op::DECORATE, &[31, dec::DESCRIPTOR_SET, 0]),
                    inst(op::DECORATE, &[31, dec::BINDING, bind2]),
                    inst(op::DECORATE, &[32, dec::DESCRIPTOR_SET, vesuvite_shader::emit_spirv::types::SET_SAMPLERS_PS]),
                    inst(op::DECORATE, &[32, dec::BINDING, 0]),
                    inst(op::TYPE_VOID, &[1]),
                    inst(op::TYPE_FUNCTION, &[2, 1]),
                    inst(op::TYPE_FLOAT, &[3, 32]),
                    inst(op::TYPE_INT, &[4, 32, 0]),
                    inst(op::TYPE_VECTOR, &[5, 3, 4]),
                    inst(op::TYPE_VECTOR, &[6, 3, 2]),
                    inst(op::TYPE_VECTOR, &[7, 4, 2]),
                    inst(op::TYPE_IMAGE, &[20, 3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                    inst(op::TYPE_RUNTIME_ARRAY, &[21, 20]),
                    inst(op::TYPE_POINTER, &[22, storage::UNIFORM_CONSTANT, 21]),
                    inst(op::TYPE_POINTER, &[23, storage::UNIFORM_CONSTANT, 20]),
                    inst(op::TYPE_IMAGE, &[24, 3, dim::DIM_2D, 0, 0, 0, role2, img_fmt::UNKNOWN]),
                    inst(op::TYPE_RUNTIME_ARRAY, &[25, 24]),
                    inst(op::TYPE_POINTER, &[26, storage::UNIFORM_CONSTANT, 25]),
                    inst(op::TYPE_POINTER, &[27, storage::UNIFORM_CONSTANT, 24]),
                    inst(op::TYPE_SAMPLER, &[28]),
                    inst(op::TYPE_POINTER, &[29, storage::UNIFORM_CONSTANT, 28]),
                    inst(op::TYPE_SAMPLED_IMAGE, &[35, 20]),
                    inst(op::CONSTANT, &[4, 40, 7]),
                    inst(op::CONSTANT_NULL, &[6, 41]),
                    inst(op::CONSTANT_NULL, &[3, 42]),
                    inst(op::CONSTANT_NULL, &[7, 43]),
                    inst(op::VARIABLE, &[22, 30, storage::UNIFORM_CONSTANT]),
                    inst(op::VARIABLE, &[26, 31, storage::UNIFORM_CONSTANT]),
                    inst(op::VARIABLE, &[29, 32, storage::UNIFORM_CONSTANT]),
                    inst(op::FUNCTION, &[1, 10, 0, 2]),
                    inst(op::LABEL, &[50]),
                    inst(op::ACCESS_CHAIN, &[23, 51, 30, 40]),
                    inst(op::LOAD, &[20, 52, 51]),
                    inst(op::LOAD, &[28, 53, 32]),
                    inst(op::SAMPLED_IMAGE, &[35, 54, 52, 53]),
                    inst(op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD, &[3, 55, 54, 41, 42, 2, 42]),
                    inst(op::ACCESS_CHAIN, &[27, 56, 31, 40]),
                    inst(op::LOAD, &[24, 57, 56]),
                    inst(op2, &[5, 58, 57, 43]),
                    inst(op::RETURN, &[]),
                    inst(op::FUNCTION_END, &[]),
                ],
            )
        };
        let shader = empty_shader(HwStage::Ps);
        assert!(run_inspect(&build(false), &shader).issues.is_empty());
        assert!(run_inspect(&build(true), &shader).issues.iter().any(|i| i.code == "descriptor_conflict"));
    }

    #[test]
    fn sampled_unknown_and_storage_r32f_on_same_slot_are_compatible() {
        let shader = empty_shader(HwStage::Cs);
        let w = two_const_fetch_module(
            (3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN),
            BIND_SAMPLED_IMAGE,
            9,
            (3, dim::DIM_2D, 0, 0, 0, 2, img_fmt::R32F),
            BIND_STORAGE_IMAGE,
            9,
        );
        let res = run_inspect(&w, &shader);
        assert!(res.issues.is_empty(), "sampled UNKNOWN + storage R32F must pass: {:?}", res.issues);
    }

    #[test]
    fn loop_carried_phi_fails_closed_against_incompatible_const_slot() {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(encode_str("main"));
        let words = module_with(
            90,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::DECORATE, &[30, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[30, dec::BINDING, BIND_SAMPLED_IMAGE]),
                inst(op::DECORATE, &[31, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[31, dec::BINDING, BIND_SAMPLED_IMAGE]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_FLOAT, &[3, 32]),
                inst(op::TYPE_INT, &[4, 32, 0]),
                inst(op::TYPE_BOOL, &[5]),
                inst(op::TYPE_VECTOR, &[6, 3, 4]),
                inst(op::TYPE_VECTOR, &[7, 4, 2]),
                inst(op::TYPE_IMAGE, &[20, 3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[21, 20]),
                inst(op::TYPE_POINTER, &[22, storage::UNIFORM_CONSTANT, 21]),
                inst(op::TYPE_POINTER, &[23, storage::UNIFORM_CONSTANT, 20]),
                inst(op::TYPE_IMAGE, &[24, 4, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[25, 24]),
                inst(op::TYPE_POINTER, &[26, storage::UNIFORM_CONSTANT, 25]),
                inst(op::TYPE_POINTER, &[27, storage::UNIFORM_CONSTANT, 24]),
                inst(op::CONSTANT, &[4, 40, 1]),
                inst(op::CONSTANT, &[4, 41, 3]),
                inst(op::CONSTANT, &[4, 42, 10]),
                inst(op::CONSTANT_NULL, &[7, 43]),
                inst(op::VARIABLE, &[22, 30, storage::UNIFORM_CONSTANT]),
                inst(op::VARIABLE, &[26, 31, storage::UNIFORM_CONSTANT]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[50]),
                inst(op::BRANCH, &[51]),
                inst(op::LABEL, &[51]),
                inst(op::PHI, &[4, 52, 40, 50, 56, 51]),
                inst(op::ACCESS_CHAIN, &[23, 53, 30, 52]),
                inst(op::LOAD, &[20, 54, 53]),
                inst(op::IMAGE_FETCH, &[6, 55, 54, 43]),
                inst(op::I_ADD, &[4, 56, 52, 40]),
                inst(op::U_LESS_THAN, &[5, 57, 56, 42]),
                inst(op::LOOP_MERGE, &[58, 51, 0]),
                inst(op::BRANCH_CONDITIONAL, &[57, 51, 58]),
                inst(op::LABEL, &[58]),
                inst(op::ACCESS_CHAIN, &[27, 59, 31, 41]),
                inst(op::LOAD, &[24, 60, 59]),
                inst(op::IMAGE_FETCH, &[6, 61, 60, 43]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let shader = empty_shader(HwStage::Cs);
        let res = run_inspect(&words, &shader);
        assert!(
            res.issues.iter().any(|i| i.code == "unproven_alias"),
            "loop-carried phi must fail closed as unproven_alias, got: {:?}",
            res.issues
        );
    }

    #[test]
    fn local_variable_initializer_and_escaped_local_fail_closed() {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(encode_str("main"));
        let w_init = module_with(
            90,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::DECORATE, &[30, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[30, dec::BINDING, BIND_SAMPLED_IMAGE]),
                inst(op::DECORATE, &[31, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[31, dec::BINDING, BIND_SAMPLED_IMAGE]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_FLOAT, &[3, 32]),
                inst(op::TYPE_INT, &[4, 32, 0]),
                inst(op::TYPE_VECTOR, &[6, 3, 4]),
                inst(op::TYPE_VECTOR, &[7, 4, 2]),
                inst(op::TYPE_POINTER, &[8, storage::FUNCTION, 4]),
                inst(op::TYPE_IMAGE, &[20, 3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[21, 20]),
                inst(op::TYPE_POINTER, &[22, storage::UNIFORM_CONSTANT, 21]),
                inst(op::TYPE_POINTER, &[23, storage::UNIFORM_CONSTANT, 20]),
                inst(op::TYPE_IMAGE, &[24, 4, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[25, 24]),
                inst(op::TYPE_POINTER, &[26, storage::UNIFORM_CONSTANT, 25]),
                inst(op::TYPE_POINTER, &[27, storage::UNIFORM_CONSTANT, 24]),
                inst(op::CONSTANT, &[4, 40, 1]),
                inst(op::CONSTANT, &[4, 41, 3]),
                inst(op::CONSTANT_NULL, &[7, 42]),
                inst(op::VARIABLE, &[22, 30, storage::UNIFORM_CONSTANT]),
                inst(op::VARIABLE, &[26, 31, storage::UNIFORM_CONSTANT]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[50]),
                inst(op::VARIABLE, &[8, 51, storage::FUNCTION, 41]),
                inst(op::STORE, &[51, 40]),
                inst(op::LOAD, &[4, 52, 51]),
                inst(op::ACCESS_CHAIN, &[23, 53, 30, 52]),
                inst(op::LOAD, &[20, 54, 53]),
                inst(op::IMAGE_FETCH, &[6, 55, 54, 42]),
                inst(op::ACCESS_CHAIN, &[27, 56, 31, 41]),
                inst(op::LOAD, &[24, 57, 56]),
                inst(op::IMAGE_FETCH, &[6, 58, 57, 42]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let shader = empty_shader(HwStage::Cs);
        let r_init = run_inspect(&w_init, &shader);
        assert!(
            r_init.issues.iter().any(|i| matches!(i.code.as_str(), "descriptor_conflict" | "unproven_alias")),
            "OpVariable initializer 3 must be included alongside OpStore 1, got: {:?}",
            r_init.issues
        );

        let w_call_escape = module_with(
            90,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::DECORATE, &[30, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[30, dec::BINDING, BIND_SAMPLED_IMAGE]),
                inst(op::DECORATE, &[31, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[31, dec::BINDING, BIND_SAMPLED_IMAGE]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_FLOAT, &[3, 32]),
                inst(op::TYPE_INT, &[4, 32, 0]),
                inst(op::TYPE_VECTOR, &[6, 3, 4]),
                inst(op::TYPE_VECTOR, &[7, 4, 2]),
                inst(op::TYPE_POINTER, &[8, storage::FUNCTION, 4]),
                inst(op::TYPE_FUNCTION, &[9, 1, 8]),
                inst(op::TYPE_IMAGE, &[20, 3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[21, 20]),
                inst(op::TYPE_POINTER, &[22, storage::UNIFORM_CONSTANT, 21]),
                inst(op::TYPE_POINTER, &[23, storage::UNIFORM_CONSTANT, 20]),
                inst(op::TYPE_IMAGE, &[24, 4, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[25, 24]),
                inst(op::TYPE_POINTER, &[26, storage::UNIFORM_CONSTANT, 25]),
                inst(op::TYPE_POINTER, &[27, storage::UNIFORM_CONSTANT, 24]),
                inst(op::CONSTANT, &[4, 40, 1]),
                inst(op::CONSTANT, &[4, 41, 3]),
                inst(op::CONSTANT_NULL, &[7, 42]),
                inst(op::VARIABLE, &[22, 30, storage::UNIFORM_CONSTANT]),
                inst(op::VARIABLE, &[26, 31, storage::UNIFORM_CONSTANT]),
                inst(op::FUNCTION, &[1, 60, 0, 9]),
                inst(op::FUNCTION_PARAMETER, &[8, 61]),
                inst(op::LABEL, &[62]),
                inst(op::STORE, &[61, 41]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[50]),
                inst(op::VARIABLE, &[8, 51, storage::FUNCTION]),
                inst(op::STORE, &[51, 40]),
                inst(op::FUNCTION_CALL, &[1, 63, 60, 51]),
                inst(op::LOAD, &[4, 52, 51]),
                inst(op::ACCESS_CHAIN, &[23, 53, 30, 52]),
                inst(op::LOAD, &[20, 54, 53]),
                inst(op::IMAGE_FETCH, &[6, 55, 54, 42]),
                inst(op::ACCESS_CHAIN, &[27, 56, 31, 41]),
                inst(op::LOAD, &[24, 57, 56]),
                inst(op::IMAGE_FETCH, &[6, 58, 57, 42]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let r_call = run_inspect(&w_call_escape, &shader);
        assert!(
            r_call.issues.iter().any(|i| i.code == "unproven_alias"),
            "helper-escaped local must produce DynamicOrUnknown / unproven_alias, got: {:?}",
            r_call.issues
        );
        assert_eq!(r_call.view_map.uses[0].origin, OriginClass::DynamicOrUnknown);

        let w_ac_escape = module_with(
            90,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::DECORATE, &[30, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[30, dec::BINDING, BIND_SAMPLED_IMAGE]),
                inst(op::DECORATE, &[31, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[31, dec::BINDING, BIND_SAMPLED_IMAGE]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_FLOAT, &[3, 32]),
                inst(op::TYPE_INT, &[4, 32, 0]),
                inst(op::TYPE_VECTOR, &[6, 3, 4]),
                inst(op::TYPE_VECTOR, &[7, 4, 2]),
                inst(op::TYPE_POINTER, &[8, storage::FUNCTION, 4]),
                inst(op::TYPE_IMAGE, &[20, 3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[21, 20]),
                inst(op::TYPE_POINTER, &[22, storage::UNIFORM_CONSTANT, 21]),
                inst(op::TYPE_POINTER, &[23, storage::UNIFORM_CONSTANT, 20]),
                inst(op::TYPE_IMAGE, &[24, 4, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[25, 24]),
                inst(op::TYPE_POINTER, &[26, storage::UNIFORM_CONSTANT, 25]),
                inst(op::TYPE_POINTER, &[27, storage::UNIFORM_CONSTANT, 24]),
                inst(op::CONSTANT, &[4, 40, 1]),
                inst(op::CONSTANT, &[4, 41, 3]),
                inst(op::CONSTANT_NULL, &[7, 42]),
                inst(op::VARIABLE, &[22, 30, storage::UNIFORM_CONSTANT]),
                inst(op::VARIABLE, &[26, 31, storage::UNIFORM_CONSTANT]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[50]),
                inst(op::VARIABLE, &[8, 51, storage::FUNCTION]),
                inst(op::STORE, &[51, 40]),
                inst(op::ACCESS_CHAIN, &[8, 59, 51]),
                inst(op::STORE, &[59, 41]),
                inst(op::LOAD, &[4, 52, 51]),
                inst(op::ACCESS_CHAIN, &[23, 53, 30, 52]),
                inst(op::LOAD, &[20, 54, 53]),
                inst(op::IMAGE_FETCH, &[6, 55, 54, 42]),
                inst(op::ACCESS_CHAIN, &[27, 56, 31, 41]),
                inst(op::LOAD, &[24, 57, 56]),
                inst(op::IMAGE_FETCH, &[6, 58, 57, 42]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let r_ac = run_inspect(&w_ac_escape, &shader);
        assert!(
            r_ac.issues.iter().any(|i| i.code == "unproven_alias"),
            "AccessChain-escaped local must produce DynamicOrUnknown / unproven_alias, got: {:?}",
            r_ac.issues
        );
        assert_eq!(r_ac.view_map.uses[0].origin, OriginClass::DynamicOrUnknown);
    }

    #[test]
    fn conditional_store_to_uninitialized_local_fails_closed_while_both_branch_store_proves_disjoint() {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(encode_str("main"));
        let build_branch_mod = |store_on_false_branch: bool| -> Vec<u32> {
            let mut body = vec![
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::CAPABILITY, &[cap::RUNTIME_DESCRIPTOR_ARRAY]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::DECORATE, &[30, dec::DESCRIPTOR_SET, SET_BINDLESS]),
                inst(op::DECORATE, &[30, dec::BINDING, BIND_SAMPLED_IMAGE]),
                inst(op::DECORATE, &[31, dec::DESCRIPTOR_SET, SET_BINDLESS]),
                inst(op::DECORATE, &[31, dec::BINDING, BIND_SAMPLED_IMAGE]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_FLOAT, &[3, 32]),
                inst(op::TYPE_INT, &[4, 32, 0]),
                inst(op::TYPE_BOOL, &[5]),
                inst(op::TYPE_VECTOR, &[6, 3, 4]),
                inst(op::TYPE_VECTOR, &[7, 4, 4]),
                inst(op::TYPE_VECTOR, &[8, 4, 2]),
                inst(op::TYPE_IMAGE, &[20, 3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[21, 20]),
                inst(op::TYPE_POINTER, &[22, storage::UNIFORM_CONSTANT, 21]),
                inst(op::TYPE_POINTER, &[23, storage::UNIFORM_CONSTANT, 20]),
                inst(op::TYPE_IMAGE, &[24, 4, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[25, 24]),
                inst(op::TYPE_POINTER, &[26, storage::UNIFORM_CONSTANT, 25]),
                inst(op::TYPE_POINTER, &[27, storage::UNIFORM_CONSTANT, 24]),
                inst(op::TYPE_POINTER, &[28, storage::FUNCTION, 4]),
                inst(op::VARIABLE, &[22, 30, storage::UNIFORM_CONSTANT]),
                inst(op::VARIABLE, &[26, 31, storage::UNIFORM_CONSTANT]),
                inst(op::CONSTANT, &[4, 40, 1]),
                inst(op::CONSTANT, &[4, 41, 3]),
                inst(op::CONSTANT_TRUE, &[5, 42]),
                inst(op::CONSTANT_NULL, &[8, 43]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[50]),
                inst(op::VARIABLE, &[28, 51, storage::FUNCTION]),
                inst(op::BRANCH_CONDITIONAL, &[42, 52, 53]),
                inst(op::LABEL, &[52]),
                inst(op::STORE, &[51, 40]),
                inst(op::BRANCH, &[54]),
                inst(op::LABEL, &[53]),
            ];
            if store_on_false_branch {
                body.push(inst(op::STORE, &[51, 40]));
            }
            body.extend([
                inst(op::BRANCH, &[54]),
                inst(op::LABEL, &[54]),
                inst(op::LOAD, &[4, 55, 51]),
                inst(op::ACCESS_CHAIN, &[23, 60, 30, 55]),
                inst(op::LOAD, &[20, 61, 60]),
                inst(op::IMAGE_FETCH, &[6, 62, 61, 43]),
                inst(op::ACCESS_CHAIN, &[27, 63, 31, 41]),
                inst(op::LOAD, &[24, 64, 63]),
                inst(op::IMAGE_FETCH, &[7, 65, 64, 43]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ]);
            module_with(80, &body)
        };

        let shader = empty_shader(HwStage::Cs);
        let one_branch = run_inspect(&build_branch_mod(false), &shader);
        assert!(
            one_branch.issues.iter().any(|i| i.code == "unproven_alias"),
            "store on only one branch of uninitialized local must fail closed: {:?}",
            one_branch.issues
        );
        let both_branches = run_inspect(&build_branch_mod(true), &shader);
        assert!(
            both_branches.issues.is_empty(),
            "store of slot 1 on every reaching branch must prove disjoint from slot 3: {:?}",
            both_branches.issues
        );
    }

    mod records;
}
