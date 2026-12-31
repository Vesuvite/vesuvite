//! G: emission self-checks before `WavePlan::emit` validation.
use super::types::{cap, dec, op, storage};
use super::{Ctx, R, no};
use super::super::ir::FxSet;

const MAGIC: u32 = 0x0723_0203;
const VERSION: u32 = 0x0001_0600;
const ADDRESSING_PHYSICAL: u32 = 5348;
const MEMORY_GLSL450: u32 = 1;

/// Word index of an instruction's result id, `None` when it defines nothing.
pub(in crate::v2) fn result_slot(opcode: u16) -> Option<usize> {
    match opcode {
        0 | 2..=6 | 8 | 10 | 14..=17 | 39 | 56 | 62 | 63 | 71 | 72 | 74 | 75 | 99 | 218..=221
        | 224 | 225 | 228 | 246 | 247 | 249..=255 | 317 | 331 | 332 | 4416 | 5294 | 5295
        | 5364 | 5365 | 5380 | 5632 | 5633 => None,
        7 | 11 | 19..=38 | 73 | 248 | 322 | 327 | 4472 | 5341 => Some(1),
        _ => Some(2),
    }
}

fn literal_len(words: &[u32]) -> Option<usize> {
    let mut len = 0usize;
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return Some(len);
            }
            len += 1;
        }
    }
    None
}

fn literal_eq(words: &[u32], expected: &[u8]) -> bool {
    let mut idx = 0usize;
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return idx == expected.len();
            }
            if expected.get(idx) != Some(&b) {
                return false;
            }
            idx += 1;
        }
    }
    false
}

struct ScanState {
    int64_tys: Vec<u32>,
    int64_vals: IdBits,
    formatless_storage_img_tys: Vec<u32>,
    formatless_storage_img_vals: IdBits,
    block_structs: IdBits,
    descriptor_tys: IdBits,
    runtime_desc_array_tys: IdBits,
    runtime_desc_array_ptr_tys: IdBits,
}

impl ScanState {
    fn new(bound: u32) -> Self {
        Self {
            int64_tys: Vec::new(),
            int64_vals: IdBits::new(bound),
            formatless_storage_img_tys: Vec::new(),
            formatless_storage_img_vals: IdBits::new(bound),
            block_structs: IdBits::new(bound),
            descriptor_tys: IdBits::new(bound),
            runtime_desc_array_tys: IdBits::new(bound),
            runtime_desc_array_ptr_tys: IdBits::new(bound),
        }
    }

    fn observe(&mut self, i: &[u32], opcode: u16, bound: u32) {
        let at = |k: usize| i.get(k).copied().unwrap_or(u32::MAX);
        if result_slot(opcode) == Some(2) && i.len() >= 3 {
            let (ty, id) = (i[1], i[2]);
            if !self.int64_tys.is_empty() && self.int64_tys.contains(&ty) {
                self.int64_vals.insert(id);
            }
            if !self.formatless_storage_img_tys.is_empty()
                && self.formatless_storage_img_tys.contains(&ty)
            {
                self.formatless_storage_img_vals.insert(id);
            }
        }
        match opcode {
            op::DECORATE if i.len() >= 3 && i[2] == dec::BLOCK && i[1] < bound => {
                self.block_structs.insert(i[1]);
            }
            op::TYPE_INT if i.len() == 4 && i[2] == 64 => {
                self.int64_tys.push(i[1]);
            }
            op::TYPE_IMAGE if i.len() >= 9 => {
                self.descriptor_tys.insert(i[1]);
                if i[7] == 2 && i[8] == 0 {
                    self.formatless_storage_img_tys.push(i[1]);
                }
            }
            op::TYPE_SAMPLER | op::TYPE_SAMPLED_IMAGE if i.len() >= 2 => {
                self.descriptor_tys.insert(i[1]);
            }
            op::TYPE_STRUCT if i.len() >= 2 && self.block_structs.contains(i[1]) => {
                self.descriptor_tys.insert(i[1]);
            }
            op::TYPE_RUNTIME_ARRAY if i.len() == 3 && self.descriptor_tys.contains(at(2)) => {
                self.runtime_desc_array_tys.insert(i[1]);
            }
            op::TYPE_POINTER if i.len() == 4 && self.runtime_desc_array_tys.contains(at(3)) => {
                self.runtime_desc_array_ptr_tys.insert(i[1]);
            }
            _ => {}
        }
    }
}

/// Capabilities and extensions the module's own instructions require.
#[derive(Default)]
struct Needs {
    caps: FxSet<u32>,
    exts: FxSet<&'static str>,
}

impl Needs {
    fn note(&mut self, i: &[u32], st: &ScanState) {
        let at = |k: usize| i.get(k).copied().unwrap_or(u32::MAX);
        match i[0] as u16 {
            op::TYPE_INT => self.caps.extend(match at(2) {
                8 => Some(39),
                16 => Some(22),
                64 => Some(cap::INT64),
                _ => None,
            }),
            op::TYPE_FLOAT => self.caps.extend(match at(2) {
                16 => Some(cap::FLOAT16),
                64 => Some(cap::FLOAT64),
                _ => None,
            }),
            op::TYPE_IMAGE => {
                let (dim, ms, sampled) = (at(3), at(6), at(7));
                let need = match (dim, sampled) {
                    (0, 2) => Some(cap::IMAGE_1D),
                    (0, _) => Some(cap::SAMPLED_1D),
                    (5, 2) => Some(cap::IMAGE_BUFFER),
                    (5, _) => Some(cap::SAMPLED_BUFFER),
                    _ => None,
                };
                self.caps.extend(need);
                if ms == 1 && sampled == 2 {
                    self.caps.insert(cap::STORAGE_IMAGE_MULTISAMPLE);
                }
            }
            op::TYPE_POINTER if at(2) == storage::PHYSICAL_STORAGE_BUFFER => {
                self.caps.insert(cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES);
            }
            op::VARIABLE if st.runtime_desc_array_ptr_tys.contains(at(1)) => {
                self.caps.insert(cap::RUNTIME_DESCRIPTOR_ARRAY);
            }
            op::DECORATE if at(2) == dec::NON_UNIFORM => {
                self.caps.insert(cap::SHADER_NON_UNIFORM);
            }
            op::IMAGE_READ if st.formatless_storage_img_vals.contains(at(3)) => {
                self.caps.insert(cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT);
            }
            op::IMAGE_WRITE if st.formatless_storage_img_vals.contains(at(1)) => {
                self.caps.insert(cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
            }
            103..=107 => {
                self.caps.insert(cap::IMAGE_QUERY);
            }
            210..=215 => {
                self.caps.insert(51);
            }
            op::DEMOTE_TO_HELPER_INVOCATION | 5381 => {
                self.caps.insert(cap::DEMOTE_TO_HELPER_INVOCATION);
            }
            227 | 229..=242 if !st.int64_tys.is_empty() && st.int64_tys.contains(&at(1)) => {
                self.caps.insert(cap::INT64_ATOMICS);
            }
            op::ATOMIC_STORE if st.int64_vals.contains(at(4)) => {
                self.caps.insert(cap::INT64_ATOMICS);
            }
            op::ATOMIC_F_ADD_EXT => {
                self.caps.insert(cap::ATOMIC_FLOAT32_ADD_EXT);
                self.exts.insert("SPV_EXT_shader_atomic_float_add");
            }
            op::ATOMIC_F_MIN_EXT | op::ATOMIC_F_MAX_EXT => {
                self.caps.insert(cap::ATOMIC_FLOAT32_MIN_MAX_EXT);
                self.exts.insert("SPV_EXT_shader_atomic_float_min_max");
            }
            333 => {
                self.caps.insert(cap::GROUP_NON_UNIFORM);
            }
            334..=336 => {
                self.caps.insert(62);
            }
            337..=344 => {
                self.caps.insert(cap::GROUP_NON_UNIFORM_BALLOT);
            }
            345 | 346 => {
                self.caps.insert(cap::GROUP_NON_UNIFORM_SHUFFLE);
            }
            347 | 348 => {
                self.caps.insert(66);
            }
            349..=364 => {
                self.caps.insert(if at(4) == 3 { 67 } else { 63 });
            }
            365 | 366 => {
                self.caps.insert(cap::GROUP_NON_UNIFORM_QUAD);
            }
            op::EXECUTION_MODE => match at(2) {
                4459 => {
                    self.caps.insert(cap::DENORM_PRESERVE);
                }
                4460 => {
                    self.caps.insert(cap::DENORM_FLUSH_TO_ZERO);
                }
                4461 => {
                    self.caps.insert(4466);
                }
                4462 => {
                    self.caps.insert(4467);
                }
                4421 => {
                    self.exts.insert("SPV_KHR_subgroup_uniform_control_flow");
                }
                5088 => {
                    self.caps.insert(cap::QUAD_CONTROL_KHR);
                    self.exts.insert("SPV_KHR_quad_control");
                }
                6023 => {
                    self.exts.insert("SPV_KHR_maximal_reconvergence");
                }
                _ => {}
            },
            _ => {}
        }
    }
}

/// Dense set of result ids below the module's id bound.
struct IdBits(Vec<u64>);

impl IdBits {
    fn new(bound: u32) -> Self {
        Self(vec![0; (bound as usize).div_ceil(64)])
    }

    /// Marks `id` (which must be below the bound); false when it was already set.
    fn insert(&mut self, id: u32) -> bool {
        let (word, bit) = ((id >> 6) as usize, 1u64 << (id & 63));
        let slot = &mut self.0[word];
        let fresh = *slot & bit == 0;
        *slot |= bit;
        fresh
    }

    fn contains(&self, id: u32) -> bool {
        self.0.get((id >> 6) as usize).is_some_and(|w| w & (1u64 << (id & 63)) != 0)
    }
}

/// Declared capabilities plus those they implicitly declare.
fn implied(declared: &FxSet<u32>) -> FxSet<u32> {
    let mut all = declared.clone();
    for &c in declared {
        let extra: &[u32] = match c {
            62..=68 => &[cap::GROUP_NON_UNIFORM],
            cap::INT64_ATOMICS => &[cap::INT64],
            cap::IMAGE_1D => &[cap::SAMPLED_1D],
            cap::IMAGE_BUFFER => &[cap::SAMPLED_BUFFER],
            5306..=5312 => &[cap::SHADER_NON_UNIFORM],
            _ => &[],
        };
        all.extend(extra);
    }
    all
}

/// Structural self-check of the assembled module.
pub(super) fn check(words: &[u32], c: &Ctx) -> R<()> {
    if words.len() < 5 || words[0] != MAGIC || words[1] != VERSION || words[4] != 0 {
        return Err(no("SPIR-V header"));
    }
    let bound = words[3];
    if bound != c.s.bound() {
        return Err(no("SPIR-V id bound"));
    }
    let mut defs = IdBits::new(bound);
    let mut state = ScanState::new(bound);
    let mut functions: Vec<u32> = Vec::new();
    let mut globals: Vec<u32> = Vec::with_capacity(c.s.variables.len());
    let mut declared: FxSet<u32> = FxSet::default();
    let mut ext_slices: Vec<&[u32]> = Vec::with_capacity(c.s.exts.len());
    let mut needs = Needs::default();
    let mut decorated = Vec::with_capacity(c.s.annotations.len() / 3);
    let mut modes = Vec::new();
    let mut entry: Option<(u32, Vec<u32>)> = None;
    let mut addressing = None;
    let mut in_function = false;
    let mut rest = &words[5..];
    while let Some(&w) = rest.first() {
        let n = (w >> 16) as usize;
        if n == 0 || n > rest.len() {
            return Err(no("SPIR-V instruction length"));
        }
        let (i, r) = rest.split_at(n);
        rest = r;
        let opcode = w as u16;
        if let Some(k) = result_slot(opcode) {
            let id = *i.get(k).ok_or_else(|| no("SPIR-V result operand"))?;
            if id == 0 || id >= bound || !defs.insert(id) {
                return Err(no("SPIR-V result id out of bound or redefined"));
            }
        }
        state.observe(i, opcode, bound);
        needs.note(i, &state);
        match opcode {
            op::CAPABILITY if n == 2 => {
                declared.insert(i[1]);
            }
            op::EXTENSION => {
                literal_len(&i[1..]).ok_or_else(|| no("extension name"))?;
                ext_slices.push(&i[1..]);
            }
            op::MEMORY_MODEL if n == 3 => {
                if addressing.replace(i[1]).is_some() || i[2] != MEMORY_GLSL450 {
                    return Err(no("memory model"));
                }
            }
            op::ENTRY_POINT if n >= 4 => {
                let name_len = literal_len(&i[3..]).ok_or_else(|| no("entry point name"))?;
                let ep_name = super::super::ENTRY_POINTS[0].as_bytes();
                if name_len != ep_name.len() || !literal_eq(&i[3..], ep_name) || entry.is_some() {
                    return Err(no("entry point"));
                }
                let iface = i[3 + name_len / 4 + 1..].to_vec();
                entry = Some((i[2], iface));
            }
            op::EXECUTION_MODE if n >= 3 => modes.push(i[1]),
            op::DECORATE | op::MEMBER_DECORATE if n >= 3 => decorated.push(i[1]),
            op::FUNCTION => {
                if in_function {
                    return Err(no("nested function"));
                }
                in_function = true;
                functions.push(i[2]);
            }
            op::FUNCTION_END => {
                if !in_function {
                    return Err(no("function end outside a function"));
                }
                in_function = false;
            }
            op::VARIABLE if n >= 4 => {
                let function_scope = i[3] == storage::FUNCTION;
                if function_scope != in_function {
                    return Err(no("variable storage class does not match its scope"));
                }
                if !function_scope {
                    globals.push(i[2]);
                }
            }
            _ => {}
        }
    }
    if in_function {
        return Err(no("unterminated function"));
    }
    let (entry_id, mut iface) = entry.ok_or_else(|| no("entry point missing"))?;
    if !functions.contains(&entry_id) || modes.iter().any(|&m| m != entry_id) {
        return Err(no("entry point or execution mode target"));
    }
    if iface.len() != globals.len() {
        return Err(no("entry interface does not list exactly the module variables"));
    }
    iface.sort_unstable();
    globals.sort_unstable();
    if iface != globals {
        return Err(no("entry interface does not list exactly the module variables"));
    }
    if decorated.iter().any(|&t| !defs.contains(t)) {
        return Err(no("decoration of an id that is never defined"));
    }
    let physical = needs.caps.contains(&cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    if addressing != Some(if physical { ADDRESSING_PHYSICAL } else { 0 }) {
        return Err(no("addressing model"));
    }
    let have = implied(&declared);
    if !needs.caps.is_subset(&have) {
        return Err(no("capability required by an instruction is not declared"));
    }
    if needs
        .exts
        .iter()
        .any(|e| !ext_slices.iter().any(|w| literal_eq(w, e.as_bytes())))
    {
        return Err(no("extension required by an instruction is not declared"));
    }
    Ok(())
}

/// `Reflection.capabilities` bits (the `SpirvCapabilities` layout) of declared SPIR-V capabilities.
pub(super) fn capability_bits(caps: &FxSet<u32>) -> u64 {
    caps.iter()
        .map(|&c| match c {
            10 => 1 << 0,
            11 => 1 << 1,
            12 => 1 << 2,
            5016 => 1 << 3,
            9 => 1 << 4,
            22 => 1 << 5,
            39 => 1 << 6,
            61..=66 | 68 => 1 << 7,
            4472 => 1 << 8,
            5283 => 1 << 9,
            5284 => 1 << 10,
            5378 => 1 << 11,
            5013 => 1 << 12,
            35 => 1 << 13,
            4427 => 1 << 14,
            32 => 1 << 15,
            33 => 1 << 16,
            5379 => 1 << 17,
            2 => 1 << 18,
            42 => 1 << 19,
            51 => 1 << 20,
            _ => 0,
        })
        .fold(0, |a, b| a | b)
}
