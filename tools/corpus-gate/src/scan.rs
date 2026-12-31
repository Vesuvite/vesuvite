use crate::spirv::ModuleIndex;
use std::collections::{HashMap, HashSet};

const MAGIC: u32 = 0x0723_0203;

const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_NULL: u16 = 46;
const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_FUNCTION_END: u16 = 56;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VARIABLE: u16 = 59;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_COPY_MEMORY: u16 = 63;
const OP_COPY_MEMORY_SIZED: u16 = 64;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const OP_PTR_ACCESS_CHAIN: u16 = 67;
const OP_IN_BOUNDS_PTR_ACCESS_CHAIN: u16 = 70;
const OP_IMAGE_WRITE: u16 = 99;
const OP_CONVERT_U_TO_PTR: u16 = 120;
const OP_BITCAST: u16 = 124;
const OP_COPY_OBJECT: u16 = 83;
const OP_SELECT: u16 = 169;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_ATOMIC_LOAD: u16 = 227;
const OP_ATOMIC_XOR: u16 = 242;
const OP_PHI: u16 = 245;
const OP_LOOP_MERGE: u16 = 246;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_ATOMIC_FLAG_TEST_AND_SET: u16 = 318;
const OP_ATOMIC_FLAG_CLEAR: u16 = 319;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_FIRST: u16 = 349;
const OP_GROUP_NON_UNIFORM_LAST: u16 = 364;
const OP_ATOMIC_FMIN_EXT: u16 = 5614;
const OP_ATOMIC_FMAX_EXT: u16 = 5615;
const OP_ATOMIC_FADD_EXT: u16 = 6035;

const SC_STORAGE_BUFFER: u32 = 12;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

const GROUP_REDUCE: u32 = 0;
const GROUP_INCLUSIVE_SCAN: u32 = 1;
const GROUP_EXCLUSIVE_SCAN: u32 = 2;
const GROUP_CLUSTERED_REDUCE: u32 = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZeroExec {
    pub const_branch: u32,
    pub const_ballot: u32,
    pub zero_shift: u32,
    pub dead_latch: u32,
    pub const_select: u32,
}

impl ZeroExec {
    pub fn total(&self) -> u32 {
        self.const_branch + self.const_ballot + self.zero_shift + self.dead_latch + self.const_select
    }

    pub const DEAD_LATCH: usize = 3;

    pub const NAMES: [&'static str; 5] = ["const_branch", "const_ballot", "zero_shift", "dead_latch", "const_select"];

    pub fn parts(&self) -> [u32; 5] {
        [self.const_branch, self.const_ballot, self.zero_shift, self.dead_latch, self.const_select]
    }

    pub fn from_parts(p: [u32; 5]) -> ZeroExec {
        ZeroExec { const_branch: p[0], const_ballot: p[1], zero_shift: p[2], dead_latch: p[3], const_select: p[4] }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub exclusive_scan: u32,
    pub inclusive_scan: u32,
    pub reduce: u32,
    pub storage_stores: u32,
    pub image_writes: u32,
    pub atomics: u32,
    pub barriers: u32,
    pub zero_exec: ZeroExec,
    pub unresolved_stores: u32,
}

fn is_atomic(op: u16) -> bool {
    matches!(
        op,
        OP_ATOMIC_LOAD..=OP_ATOMIC_XOR
            | OP_ATOMIC_FLAG_TEST_AND_SET
            | OP_ATOMIC_FLAG_CLEAR
            | OP_ATOMIC_FMIN_EXT
            | OP_ATOMIC_FMAX_EXT
            | OP_ATOMIC_FADD_EXT
    )
}

fn produces_pointer(op: u16) -> bool {
    matches!(
        op,
        OP_VARIABLE
            | OP_FUNCTION_PARAMETER
            | OP_FUNCTION_CALL
            | OP_IMAGE_TEXEL_POINTER
            | OP_LOAD
            | OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
            | OP_PTR_ACCESS_CHAIN
            | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
            | OP_CONVERT_U_TO_PTR
            | OP_BITCAST
            | OP_COPY_OBJECT
            | OP_SELECT
            | OP_PHI
    )
}

fn record_switch_targets(
    word_offset: usize,
    w: &[u32],
    index: Option<&ModuleIndex<'_>>,
    targets: &mut HashSet<u32>,
) -> Result<(), String> {
    let Some(idx) = index else {
        if w.len() >= 2 {
            targets.extend(&w[1..]);
        }
        return Ok(());
    };
    if w.len() < 2 {
        return Err(format!("word {word_offset}: malformed OpSwitch with {} operands (need >= 2)", w.len()));
    }
    let selector = w[0];
    let ty = idx
        .value_type(selector)
        .ok_or_else(|| format!("word {word_offset}: OpSwitch selector %{selector} has unresolved result type"))?;
    let lit_words = match idx.int_type(ty) {
        Some((32, _)) => 1usize,
        Some((64, _)) => 2usize,
        Some((width, _)) => {
            return Err(format!(
                "word {word_offset}: OpSwitch selector %{selector} has unsupported integer width {width}"
            ));
        }
        None => {
            return Err(format!("word {word_offset}: OpSwitch selector %{selector} type %{ty} is not OpTypeInt"));
        }
    };
    let stride = lit_words + 1;
    let cases = &w[2..];
    if cases.len() % stride != 0 {
        return Err(format!(
            "word {word_offset}: malformed OpSwitch with {} case words for {}-word selector literals",
            cases.len(),
            lit_words
        ));
    }
    targets.insert(w[1]);
    for pair in cases.chunks_exact(stride) {
        targets.insert(pair[lit_words]);
    }
    Ok(())
}

struct ScanState {
    counts: Counts,
    ptr_types: HashMap<u32, u32>,
    ptr_class: HashMap<u32, u32>,
    bool_types: HashSet<u32>,
    int32_types: HashSet<u32>,
    false_ids: HashSet<u32>,
    zero_ids: HashSet<u32>,
    continues: Vec<u32>,
    targets: HashSet<u32>,
}

impl ScanState {
    fn new() -> Self {
        Self {
            counts: Counts::default(),
            ptr_types: HashMap::new(),
            ptr_class: HashMap::new(),
            bool_types: HashSet::new(),
            int32_types: HashSet::new(),
            false_ids: HashSet::new(),
            zero_ids: HashSet::new(),
            continues: Vec::new(),
            targets: HashSet::new(),
        }
    }

    fn step(
        &mut self,
        word_offset: usize,
        op: u16,
        w: &[u32],
        index: Option<&ModuleIndex<'_>>,
    ) -> Result<(), String> {
        match op {
            OP_TYPE_BOOL if !w.is_empty() => {
                self.bool_types.insert(w[0]);
            }
            OP_TYPE_INT if w.len() >= 3 && w[1] == 32 => {
                self.int32_types.insert(w[0]);
            }
            OP_TYPE_POINTER if w.len() >= 2 => {
                self.ptr_types.insert(w[0], w[1]);
            }
            OP_CONSTANT_FALSE if w.len() >= 2 => {
                self.false_ids.insert(w[1]);
            }
            OP_CONSTANT if w.len() >= 3 && self.int32_types.contains(&w[0]) && w[2] == 0 => {
                self.zero_ids.insert(w[1]);
            }
            OP_CONSTANT_NULL if w.len() >= 2 => {
                if self.bool_types.contains(&w[0]) {
                    self.false_ids.insert(w[1]);
                } else if self.int32_types.contains(&w[0]) {
                    self.zero_ids.insert(w[1]);
                }
            }
            OP_STORE | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED if !w.is_empty() => {
                match self.ptr_class.get(&w[0]) {
                    Some(&SC_STORAGE_BUFFER | &SC_PHYSICAL_STORAGE_BUFFER) => self.counts.storage_stores += 1,
                    Some(_) => {}
                    None => self.counts.unresolved_stores += 1,
                }
            }
            OP_IMAGE_WRITE => self.counts.image_writes += 1,
            OP_CONTROL_BARRIER => self.counts.barriers += 1,
            OP_SELECT if w.len() >= 3 && self.false_ids.contains(&w[2]) => self.counts.zero_exec.const_select += 1,
            OP_SHIFT_RIGHT_LOGICAL if w.len() >= 3 && self.zero_ids.contains(&w[2]) => {
                self.counts.zero_exec.zero_shift += 1;
            }
            OP_GROUP_NON_UNIFORM_BALLOT if w.len() >= 4 && self.false_ids.contains(&w[3]) => {
                self.counts.zero_exec.const_ballot += 1;
            }
            OP_BRANCH if !w.is_empty() => {
                self.targets.insert(w[0]);
            }
            OP_BRANCH_CONDITIONAL if w.len() >= 3 => {
                if self.false_ids.contains(&w[0]) {
                    self.counts.zero_exec.const_branch += 1;
                }
                self.targets.insert(w[1]);
                self.targets.insert(w[2]);
            }
            OP_SWITCH => record_switch_targets(word_offset, w, index, &mut self.targets)?,
            OP_LOOP_MERGE if w.len() >= 2 => self.continues.push(w[1]),
            OP_FUNCTION_END => {
                self.counts.zero_exec.dead_latch +=
                    self.continues.iter().filter(|b| !self.targets.contains(b)).count() as u32;
                self.continues.clear();
                self.targets.clear();
            }
            _ => {}
        }
        if is_atomic(op) {
            self.counts.atomics += 1;
        }
        if (OP_GROUP_NON_UNIFORM_FIRST..=OP_GROUP_NON_UNIFORM_LAST).contains(&op)
            || op == OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
        {
            match w.get(3).copied() {
                Some(GROUP_EXCLUSIVE_SCAN) => self.counts.exclusive_scan += 1,
                Some(GROUP_INCLUSIVE_SCAN) => self.counts.inclusive_scan += 1,
                Some(GROUP_REDUCE | GROUP_CLUSTERED_REDUCE) => self.counts.reduce += 1,
                _ => {}
            }
        }
        if produces_pointer(op)
            && w.len() >= 2
            && let Some(&class) = self.ptr_types.get(&w[0])
        {
            self.ptr_class.insert(w[1], class);
        }
        Ok(())
    }
}

pub fn scan_legacy(words: &[u32]) -> Result<Counts, String> {
    scan(words)
}

pub fn scan(words: &[u32]) -> Result<Counts, String> {
    if words.len() < 5 {
        return Err(format!("SPIR-V stream too short: {} words", words.len()));
    }
    if words[0] != MAGIC {
        return Err(format!("invalid SPIR-V magic {:#010x}", words[0]));
    }
    let mut state = ScanState::new();
    let mut pos = 5;
    while pos < words.len() {
        let word_offset = pos;
        let header = words[pos];
        let wc = (header >> 16) as usize;
        let op = (header & 0xFFFF) as u16;
        if wc == 0 {
            return Err(format!("word {pos}: instruction word count is 0"));
        }
        if pos + wc > words.len() {
            return Err(format!("word {pos}: opcode {op} claims {wc} words past the stream end"));
        }
        let w = &words[pos + 1..pos + wc];
        pos += wc;
        state.step(word_offset, op, w, None)?;
    }
    Ok(state.counts)
}

pub fn scan_parity(words: &[u32], index: &ModuleIndex<'_>) -> Result<Counts, String> {
    let insts = crate::spirv::walk(words).map_err(|e| e.to_string())?;
    let mut state = ScanState::new();
    for inst in insts.iter() {
        state.step(inst.word_offset, inst.opcode, inst.operands, Some(index))?;
    }
    Ok(state.counts)
}

#[cfg(test)]
pub mod build {
    pub const MAGIC: u32 = 0x0723_0203;

    pub fn inst(op: u16, operands: &[u32]) -> Vec<u32> {
        let mut v = vec![(((operands.len() + 1) as u32) << 16) | u32::from(op)];
        v.extend_from_slice(operands);
        v
    }

    pub fn module(insts: &[Vec<u32>]) -> Vec<u32> {
        let mut w = vec![MAGIC, 0x0001_0600, 0, 200, 0];
        for i in insts {
            w.extend_from_slice(i);
        }
        w
    }
}

#[cfg(test)]
mod tests {
    use super::build::{inst, module};
    use super::*;

    const T_BOOL: u32 = 2;
    const T_U32: u32 = 3;
    const T_PTR_SSBO: u32 = 4;
    const T_PTR_FUNC: u32 = 5;
    const T_PTR_PHYS: u32 = 6;
    const V_SSBO: u32 = 10;
    const V_LOCAL: u32 = 11;
    const C_FALSE: u32 = 20;
    const C_ZERO: u32 = 21;
    const C_ONE: u32 = 22;
    const C_SCOPE: u32 = 23;

    fn header() -> Vec<Vec<u32>> {
        vec![
            inst(OP_TYPE_BOOL, &[T_BOOL]),
            inst(OP_TYPE_INT, &[T_U32, 32, 0]),
            inst(OP_TYPE_POINTER, &[T_PTR_SSBO, SC_STORAGE_BUFFER, T_U32]),
            inst(OP_TYPE_POINTER, &[T_PTR_FUNC, 7, T_U32]),
            inst(OP_TYPE_POINTER, &[T_PTR_PHYS, SC_PHYSICAL_STORAGE_BUFFER, T_U32]),
            inst(OP_CONSTANT_FALSE, &[T_BOOL, C_FALSE]),
            inst(OP_CONSTANT, &[T_U32, C_ZERO, 0]),
            inst(OP_CONSTANT, &[T_U32, C_ONE, 1]),
            inst(OP_CONSTANT, &[T_U32, C_SCOPE, 3]),
            inst(OP_VARIABLE, &[T_PTR_SSBO, V_SSBO, SC_STORAGE_BUFFER]),
            inst(OP_VARIABLE, &[T_PTR_FUNC, V_LOCAL, 7]),
        ]
    }

    fn scan_with(body: Vec<Vec<u32>>) -> Counts {
        let mut insts = header();
        insts.extend(body);
        scan(&module(&insts)).expect("scan")
    }

    #[test]
    fn rejects_bad_streams() {
        assert!(scan(&[MAGIC, 0, 0]).is_err());
        assert!(scan(&[1, 0, 0, 0, 0]).is_err());
        assert!(scan(&[MAGIC, 0, 0, 10, 0, 0]).is_err());
        assert!(scan(&[MAGIC, 0, 0, 10, 0, 5 << 16 | 62, 1]).is_err());
    }

    #[test]
    fn group_operations_split_by_kind() {
        let group = |op: u16, kind: u32| inst(op, &[T_U32, 100, C_SCOPE, kind, C_ONE]);
        let c = scan_with(vec![
            group(349, GROUP_EXCLUSIVE_SCAN),
            group(350, GROUP_EXCLUSIVE_SCAN),
            group(359, GROUP_EXCLUSIVE_SCAN),
            group(349, GROUP_INCLUSIVE_SCAN),
            group(349, GROUP_REDUCE),
            group(357, GROUP_REDUCE),
            group(349, GROUP_CLUSTERED_REDUCE),
            group(349, 99),
            inst(OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT, &[T_U32, 101, C_SCOPE, GROUP_EXCLUSIVE_SCAN, C_ONE]),
        ]);
        assert_eq!((c.exclusive_scan, c.inclusive_scan, c.reduce), (4, 1, 3));
    }

    #[test]
    fn stores_split_by_storage_class() {
        let c = scan_with(vec![
            inst(OP_STORE, &[V_SSBO, C_ONE]),
            inst(OP_STORE, &[V_LOCAL, C_ONE]),
            inst(OP_ACCESS_CHAIN, &[T_PTR_SSBO, 30, V_SSBO, C_ZERO]),
            inst(OP_STORE, &[30, C_ONE]),
            inst(OP_CONVERT_U_TO_PTR, &[T_PTR_PHYS, 31, C_ONE]),
            inst(OP_STORE, &[31, C_ONE, 2, 4]),
            inst(OP_BITCAST, &[T_PTR_FUNC, 32, 31]),
            inst(OP_STORE, &[32, C_ONE]),
            inst(OP_COPY_MEMORY, &[V_SSBO, V_LOCAL]),
            inst(OP_STORE, &[99, C_ONE]),
        ]);
        assert_eq!(c.storage_stores, 4);
        assert_eq!(c.unresolved_stores, 1);
    }

    #[test]
    fn function_stores_alone_do_not_count() {
        let c = scan_with(vec![inst(OP_STORE, &[V_LOCAL, C_ONE]), inst(OP_STORE, &[V_LOCAL, C_ZERO])]);
        assert_eq!((c.storage_stores, c.unresolved_stores), (0, 0));
    }

    #[test]
    fn image_writes_and_barriers() {
        let c = scan_with(vec![
            inst(OP_IMAGE_WRITE, &[50, 51, 52]),
            inst(OP_IMAGE_WRITE, &[50, 51, 52]),
            inst(OP_CONTROL_BARRIER, &[C_SCOPE, C_SCOPE, C_ONE]),
        ]);
        assert_eq!((c.image_writes, c.barriers), (2, 1));
    }

    #[test]
    fn every_atomic_opcode_counts() {
        let mut ops: Vec<u16> = (227..=242).collect();
        ops.extend([318, 319, 5614, 5615, 6035]);
        let body: Vec<Vec<u32>> = ops.iter().map(|&o| inst(o, &[T_U32, 60, V_SSBO, C_SCOPE, C_ONE, C_ONE])).collect();
        assert_eq!(scan_with(body).atomics, ops.len() as u32);
        let neighbours = vec![inst(226, &[T_U32, 60, 1]), inst(243, &[T_U32, 60, 1]), inst(OP_CONTROL_BARRIER, &[1, 1, 1])];
        assert_eq!(scan_with(neighbours).atomics, 0);
    }

    #[test]
    fn zero_exec_constant_branch_select_ballot_and_shift() {
        let c = scan_with(vec![
            inst(OP_BRANCH_CONDITIONAL, &[C_FALSE, 70, 71]),
            inst(OP_SELECT, &[T_U32, 80, C_FALSE, C_ONE, C_ZERO]),
            inst(OP_GROUP_NON_UNIFORM_BALLOT, &[T_U32, 81, C_SCOPE, C_FALSE]),
            inst(OP_SHIFT_RIGHT_LOGICAL, &[T_U32, 82, C_ZERO, C_ONE]),
        ]);
        assert_eq!(c.zero_exec, ZeroExec { const_branch: 1, const_ballot: 1, zero_shift: 1, dead_latch: 0, const_select: 1 });
        assert_eq!(c.zero_exec.total(), 4);
    }

    #[test]
    fn live_masks_are_not_zero_exec() {
        let c = scan_with(vec![
            inst(OP_BRANCH_CONDITIONAL, &[40, 70, 71]),
            inst(OP_SELECT, &[T_U32, 80, 40, C_ONE, C_ZERO]),
            inst(OP_GROUP_NON_UNIFORM_BALLOT, &[T_U32, 81, C_SCOPE, 40]),
            inst(OP_SHIFT_RIGHT_LOGICAL, &[T_U32, 82, C_ONE, C_ZERO]),
        ]);
        assert_eq!(c.zero_exec, ZeroExec::default());
    }

    #[test]
    fn null_constants_count_as_zero_and_false() {
        let c = scan_with(vec![
            inst(OP_CONSTANT_NULL, &[T_BOOL, 90]),
            inst(OP_CONSTANT_NULL, &[T_U32, 91]),
            inst(OP_BRANCH_CONDITIONAL, &[90, 70, 71]),
            inst(OP_SHIFT_RIGHT_LOGICAL, &[T_U32, 82, 91, C_ONE]),
        ]);
        assert_eq!((c.zero_exec.const_branch, c.zero_exec.zero_shift), (1, 1));
    }

    fn loop_function(branch_to_continue: bool) -> Vec<Vec<u32>> {
        let mut f = vec![
            inst(OP_LOOP_MERGE, &[72, 73, 0]),
            inst(OP_BRANCH, &[74]),
            inst(OP_BRANCH, &[72]),
        ];
        if branch_to_continue {
            f.push(inst(OP_BRANCH_CONDITIONAL, &[40, 73, 72]));
        }
        f.push(inst(OP_FUNCTION_END, &[]));
        f
    }

    #[test]
    fn dead_latch_is_a_continue_target_nothing_branches_to() {
        assert_eq!(scan_with(loop_function(false)).zero_exec.dead_latch, 1);
        assert_eq!(scan_with(loop_function(true)).zero_exec.dead_latch, 0);
    }

    #[test]
    fn dead_latch_state_resets_per_function() {
        let mut body = loop_function(true);
        body.extend(loop_function(false));
        body.extend(loop_function(true));
        assert_eq!(scan_with(body).zero_exec.dead_latch, 1);
    }

    #[test]
    fn switch_targets_keep_a_latch_alive() {
        let body = vec![
            inst(OP_LOOP_MERGE, &[72, 73, 0]),
            inst(OP_SWITCH, &[C_ONE, 72, 0, 73]),
            inst(OP_FUNCTION_END, &[]),
        ];
        assert_eq!(scan_with(body).zero_exec.dead_latch, 0);
    }

    const OP_TYPE_VOID: u16 = 19;
    const OP_TYPE_FUNCTION: u16 = 33;
    const OP_FUNCTION: u16 = 54;
    const OP_LABEL: u16 = 248;

    const T_VOID: u32 = 1;
    const T_FN: u32 = 7;
    const T_U64: u32 = 8;
    const T_U16: u32 = 9;
    const C_U64_ONE: u32 = 24;
    const C_U16_ONE: u32 = 25;
    const FN_MAIN: u32 = 30;

    fn indexed_switch_module(switch_operands: &[u32]) -> Vec<u32> {
        let mut insts = header();
        insts.extend([
            inst(OP_TYPE_VOID, &[T_VOID]),
            inst(OP_TYPE_FUNCTION, &[T_FN, T_VOID]),
            inst(OP_TYPE_INT, &[T_U64, 64, 0]),
            inst(OP_TYPE_INT, &[T_U16, 16, 0]),
            inst(OP_CONSTANT, &[T_U64, C_U64_ONE, 1, 0]),
            inst(OP_CONSTANT, &[T_U16, C_U16_ONE, 1]),
            inst(OP_FUNCTION, &[T_VOID, FN_MAIN, 0, T_FN]),
            inst(OP_LABEL, &[70]),
            inst(OP_LOOP_MERGE, &[72, 73, 0]),
            inst(OP_SWITCH, switch_operands),
            inst(OP_LABEL, &[75]),
            inst(OP_BRANCH, &[72]),
            inst(OP_LABEL, &[73]),
            inst(OP_BRANCH, &[70]),
            inst(OP_LABEL, &[72]),
            inst(OP_FUNCTION_END, &[]),
        ]);
        module(&insts)
    }

    #[test]
    fn switch_32bit_case_literal_matching_continue_id_differs_between_legacy_and_parity() {
        let words = indexed_switch_module(&[C_ONE, 72, 73, 75]);
        let index = ModuleIndex::build(&words).expect("index");
        assert_eq!(scan(&words).expect("legacy").zero_exec.dead_latch, 0);
        assert_eq!(scan_legacy(&words).expect("legacy alias").zero_exec.dead_latch, 0);
        assert_eq!(scan_parity(&words, &index).expect("parity").zero_exec.dead_latch, 1);

        let alive_words = indexed_switch_module(&[C_ONE, 72, 99, 73]);
        let alive_index = ModuleIndex::build(&alive_words).expect("index");
        assert_eq!(scan_parity(&alive_words, &alive_index).expect("parity").zero_exec.dead_latch, 0);
    }

    #[test]
    fn switch_64bit_case_literal_low_and_high_words_do_not_mask_dead_latch() {
        let words = indexed_switch_module(&[C_U64_ONE, 72, 73, 0, 75, 0, 73, 75]);
        let index = ModuleIndex::build(&words).expect("index");
        assert_eq!(scan(&words).expect("legacy").zero_exec.dead_latch, 0);
        assert_eq!(scan_parity(&words, &index).expect("parity").zero_exec.dead_latch, 1);

        let alive_words = indexed_switch_module(&[C_U64_ONE, 72, 1, 0, 73]);
        let alive_index = ModuleIndex::build(&alive_words).expect("index");
        assert_eq!(scan_parity(&alive_words, &alive_index).expect("parity").zero_exec.dead_latch, 0);
    }

    #[test]
    fn switch_parity_fails_closed_on_malformed_or_bad_selector() {
        let truncated_header = indexed_switch_module(&[C_ONE]);
        let idx = ModuleIndex::build(&truncated_header).expect("index");
        assert!(scan_parity(&truncated_header, &idx).is_err());

        let odd_32 = indexed_switch_module(&[C_ONE, 72, 1]);
        let idx = ModuleIndex::build(&odd_32).expect("index");
        assert!(scan_parity(&odd_32, &idx).is_err());

        let odd_64 = indexed_switch_module(&[C_U64_ONE, 72, 1, 0]);
        let idx = ModuleIndex::build(&odd_64).expect("index");
        assert!(scan_parity(&odd_64, &idx).is_err());

        let bad_width = indexed_switch_module(&[C_U16_ONE, 72, 1, 75]);
        let idx = ModuleIndex::build(&bad_width).expect("index");
        assert!(scan_parity(&bad_width, &idx).is_err());

        let non_int = indexed_switch_module(&[C_FALSE, 72, 1, 75]);
        let idx = ModuleIndex::build(&non_int).expect("index");
        assert!(scan_parity(&non_int, &idx).is_err());

        let unresolved = indexed_switch_module(&[199, 72, 1, 75]);
        let idx = ModuleIndex::build(&unresolved).expect("index");
        assert!(scan_parity(&unresolved, &idx).is_err());
    }
}
