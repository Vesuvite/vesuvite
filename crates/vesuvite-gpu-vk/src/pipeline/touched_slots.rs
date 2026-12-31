use std::collections::{HashMap, HashSet};

use super::touched_places::{Places, find};

pub const PROBE_BITSET_BYTES: usize = 65_536;
pub const PROBE_MAX_SLOT: u32 = (PROBE_BITSET_BYTES as u32 * 8) - 1;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

const OP_SOURCE_CONTINUED: u16 = 2;
const OP_SOURCE: u16 = 3;
const OP_SOURCE_EXTENSION: u16 = 4;
const OP_NAME: u16 = 5;
const OP_MEMBER_NAME: u16 = 6;
const OP_STRING: u16 = 7;
const OP_EXTENSION: u16 = 10;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_DECORATION_GROUP: u16 = 73;
const OP_GROUP_DECORATE: u16 = 74;
const OP_GROUP_MEMBER_DECORATE: u16 = 75;
const OP_UCONVERT: u16 = 113;
const OP_SCONVERT: u16 = 114;
const OP_CONVERT_U_TO_PTR: u16 = 120;
const OP_BITCAST: u16 = 124;
const OP_IADD: u16 = 128;
const OP_SELECT: u16 = 169;
const OP_UGREATER_THAN: u16 = 172;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_AND: u16 = 199;
const OP_IEQUAL: u16 = 170;
const OP_ATOMIC_LOAD: u16 = 227;
const OP_ATOMIC_OR: u16 = 241;
const OP_PHI: u16 = 245;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_FUNCTION_END: u16 = 56;
const OP_MODULE_PROCESSED: u16 = 330;
const OP_EXECUTION_MODE_ID: u16 = 331;
const OP_DECORATE_ID: u16 = 332;
const OP_DECORATE_STRING: u16 = 5632;
const OP_MEMBER_DECORATE_STRING: u16 = 5633;

const ADDR_MODEL_LOGICAL: u32 = 0;
const ADDR_MODEL_PHYSICAL_STORAGE_BUFFER64: u32 = 5348;
const MEMORY_MODEL_VULKAN: u32 = 3;

const CAP_INT64: u32 = 11;
const CAP_VULKAN_MEMORY_MODEL_DEVICE_SCOPE: u32 = 5346;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;

const STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

const DEC_BLOCK: u32 = 2;
const DEC_OFFSET: u32 = 35;

const SCOPE_DEVICE: u32 = 1;
const SEMANTICS_RELAXED: u32 = 0;

const EXT_PHYSICAL_STORAGE_BUFFER: &str = "SPV_KHR_physical_storage_buffer";
const EXT_VULKAN_MEMORY_MODEL: &str = "SPV_KHR_vulkan_memory_model";

#[derive(Debug, Clone)]
pub struct InstrumentResult {
    pub words: Vec<u32>,
    pub instrumented_sites: usize,
    pub static_slots: Vec<u32>,
    pub needs_vulkan_memory_model_device_scope: bool,
}

#[derive(Clone, Copy)]
struct InstSpan {
    start: usize,
    len: usize,
    opcode: u16,
}

#[derive(Clone, Copy)]
struct IntTypeInfo {
    width: u32,
    signed: bool,
}

#[derive(Clone, Copy)]
struct ProbeSite {
    inst_idx: usize,
    idx_id: u32,
    idx_type: IntTypeInfo,
}

struct IdAlloc {
    next: u32,
}

impl IdAlloc {
    fn alloc(&mut self) -> Result<u32, String> {
        let id = self.next;
        self.next = self
            .next
            .checked_add(1)
            .ok_or_else(|| "SPIR-V ID bound overflow".to_string())?;
        Ok(id)
    }
}

struct ProbeIds {
    ty_bool: u32,
    ty_u32: u32,
    ty_i32: Option<u32>,
    ty_u64: u32,
    emit_bool: bool,
    emit_u32: bool,
    emit_i32: bool,
    emit_u64: bool,
    ty_struct: u32,
    ty_ptr_struct: u32,
    ty_ptr_u32: u32,
    c_0: u32,
    c_1: u32,
    c_5: u32,
    c_31: u32,
    c_max_slot: u32,
    c_scope_device: u32,
    c_sem_relaxed: u32,
    c_2_u64: u32,
    c_max_slot_u64: Option<u32>,
    c_probe_va_u64: u32,
}

#[inline]
fn push_inst(out: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    out.push((((1 + operands.len()) as u32) << 16) | u32::from(opcode));
    out.extend_from_slice(operands);
}

fn is_annotation_opcode(op: u16) -> bool {
    matches!(
        op,
        OP_DECORATE
            | OP_MEMBER_DECORATE
            | OP_DECORATION_GROUP
            | OP_GROUP_DECORATE
            | OP_GROUP_MEMBER_DECORATE
            | OP_DECORATE_ID
            | OP_DECORATE_STRING
            | OP_MEMBER_DECORATE_STRING
    )
}

fn is_pre_annotation_header_opcode(op: u16) -> bool {
    matches!(
        op,
        OP_ENTRY_POINT
            | OP_EXECUTION_MODE
            | OP_EXECUTION_MODE_ID
            | OP_SOURCE_CONTINUED
            | OP_SOURCE
            | OP_SOURCE_EXTENSION
            | OP_NAME
            | OP_MEMBER_NAME
            | OP_STRING
            | OP_MODULE_PROCESSED
    )
}

fn decode_spv_string(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn emit_extension(out: &mut Vec<u32>, name: &str) {
    let bytes = name.as_bytes();
    let str_words = (bytes.len() + 1).div_ceil(4);
    out.push((((1 + str_words) as u32) << 16) | u32::from(OP_EXTENSION));
    for chunk_idx in 0..str_words {
        let base = chunk_idx * 4;
        let b = [
            bytes.get(base).copied().unwrap_or(0),
            bytes.get(base + 1).copied().unwrap_or(0),
            bytes.get(base + 2).copied().unwrap_or(0),
            bytes.get(base + 3).copied().unwrap_or(0),
        ];
        out.push(u32::from_le_bytes(b));
    }
}

fn parse_spans(words: &[u32]) -> Result<Vec<InstSpan>, String> {
    if words.len() < 5 {
        return Err(format!("SPIR-V binary too short: {} words (need >= 5)", words.len()));
    }
    if words[0] != SPIRV_MAGIC {
        return Err(format!("invalid SPIR-V magic {:#010x} (expected {SPIRV_MAGIC:#010x})", words[0]));
    }
    if words[3] == 0 {
        return Err("SPIR-V header ID bound must be non-zero".into());
    }
    let mut insts = Vec::with_capacity(words.len() / 3);
    let mut pos = 5;
    while pos < words.len() {
        let head = words[pos];
        let wc = (head >> 16) as usize;
        let opcode = (head & 0xFFFF) as u16;
        if wc == 0 {
            return Err(format!("SPIR-V instruction at word {pos} has word count 0"));
        }
        if pos.checked_add(wc).is_none_or(|end| end > words.len()) {
            return Err(format!("SPIR-V instruction at word {pos} claims {wc} words beyond {}", words.len()));
        }
        insts.push(InstSpan { start: pos, len: wc, opcode });
        pos += wc;
    }
    Ok(insts)
}

fn emit_probe_types_and_consts(out: &mut Vec<u32>, ids: &ProbeIds, probe_va: u64, max_slot: u32) {
    if ids.emit_bool {
        push_inst(out, OP_TYPE_BOOL, &[ids.ty_bool]);
    }
    if ids.emit_u32 {
        push_inst(out, OP_TYPE_INT, &[ids.ty_u32, 32, 0]);
    }
    if let Some(ty_i32) = ids.ty_i32.filter(|_| ids.emit_i32) {
        push_inst(out, OP_TYPE_INT, &[ty_i32, 32, 1]);
    }
    if ids.emit_u64 {
        push_inst(out, OP_TYPE_INT, &[ids.ty_u64, 64, 0]);
    }
    push_inst(out, OP_TYPE_STRUCT, &[ids.ty_struct, ids.ty_u32]);
    push_inst(out, OP_TYPE_POINTER, &[ids.ty_ptr_struct, STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER, ids.ty_struct]);
    push_inst(out, OP_TYPE_POINTER, &[ids.ty_ptr_u32, STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER, ids.ty_u32]);
    for (id, val) in [
        (ids.c_0, 0u32),
        (ids.c_1, 1),
        (ids.c_5, 5),
        (ids.c_31, 31),
        (ids.c_max_slot, max_slot),
        (ids.c_scope_device, SCOPE_DEVICE),
        (ids.c_sem_relaxed, SEMANTICS_RELAXED),
    ] {
        push_inst(out, OP_CONSTANT, &[ids.ty_u32, id, val]);
    }
    push_inst(out, OP_CONSTANT, &[ids.ty_u64, ids.c_2_u64, 2, 0]);
    if let Some(c_max_slot_u64) = ids.c_max_slot_u64 {
        push_inst(out, OP_CONSTANT, &[ids.ty_u64, c_max_slot_u64, max_slot, 0]);
    }
    push_inst(out, OP_CONSTANT, &[ids.ty_u64, ids.c_probe_va_u64, probe_va as u32, (probe_va >> 32) as u32]);
}

fn emit_site_probe(
    out: &mut Vec<u32>,
    alloc: &mut IdAlloc,
    ids: &ProbeIds,
    site: ProbeSite,
) -> Result<u32, String> {
    let clamped = match (site.idx_type.width, site.idx_type.signed) {
        (64, signed) => {
            let c_max_slot_u64 = ids
                .c_max_slot_u64
                .ok_or_else(|| "missing u64 max_slot constant".to_string())?;
            let idx_u64 = if signed {
                let id = alloc.alloc()?;
                push_inst(out, OP_BITCAST, &[ids.ty_u64, id, site.idx_id]);
                id
            } else {
                site.idx_id
            };
            let oob = alloc.alloc()?;
            let clamped_64 = alloc.alloc()?;
            let clamped_32 = alloc.alloc()?;
            push_inst(out, OP_UGREATER_THAN, &[ids.ty_bool, oob, idx_u64, c_max_slot_u64]);
            push_inst(out, OP_SELECT, &[ids.ty_u64, clamped_64, oob, c_max_slot_u64, idx_u64]);
            push_inst(out, OP_UCONVERT, &[ids.ty_u32, clamped_32, clamped_64]);
            clamped_32
        }
        (32, signed) => {
            let idx_u32 = if signed {
                let id = alloc.alloc()?;
                push_inst(out, OP_BITCAST, &[ids.ty_u32, id, site.idx_id]);
                id
            } else {
                site.idx_id
            };
            let oob = alloc.alloc()?;
            let clamped_32 = alloc.alloc()?;
            push_inst(out, OP_UGREATER_THAN, &[ids.ty_bool, oob, idx_u32, ids.c_max_slot]);
            push_inst(out, OP_SELECT, &[ids.ty_u32, clamped_32, oob, ids.c_max_slot, idx_u32]);
            clamped_32
        }
        (w, signed) if w > 0 && w < 32 => {
            let idx_u32 = if signed {
                let ty_i32 = ids
                    .ty_i32
                    .ok_or_else(|| "missing i32 type for signed narrow index".to_string())?;
                let widened = alloc.alloc()?;
                let as_u32 = alloc.alloc()?;
                push_inst(out, OP_SCONVERT, &[ty_i32, widened, site.idx_id]);
                push_inst(out, OP_BITCAST, &[ids.ty_u32, as_u32, widened]);
                as_u32
            } else {
                let id = alloc.alloc()?;
                push_inst(out, OP_UCONVERT, &[ids.ty_u32, id, site.idx_id]);
                id
            };
            let oob = alloc.alloc()?;
            let clamped_32 = alloc.alloc()?;
            push_inst(out, OP_UGREATER_THAN, &[ids.ty_bool, oob, idx_u32, ids.c_max_slot]);
            push_inst(out, OP_SELECT, &[ids.ty_u32, clamped_32, oob, ids.c_max_slot, idx_u32]);
            clamped_32
        }
        (w, _) => return Err(format!("dynamic index has unsupported {w}-bit integer type")),
    };

    let word_idx = alloc.alloc()?;
    let bit_idx = alloc.alloc()?;
    let bit_mask = alloc.alloc()?;
    let word_u64 = alloc.alloc()?;
    let byte_off = alloc.alloc()?;
    let addr = alloc.alloc()?;
    let blk_ptr = alloc.alloc()?;
    let elem_ptr = alloc.alloc()?;
    let loaded = alloc.alloc()?;
    let masked = alloc.alloc()?;
    let need_set = alloc.alloc()?;
    let set_lbl = alloc.alloc()?;
    let old_val = alloc.alloc()?;
    let merge_lbl = alloc.alloc()?;

    push_inst(out, OP_SHIFT_RIGHT_LOGICAL, &[ids.ty_u32, word_idx, clamped, ids.c_5]);
    push_inst(out, OP_BITWISE_AND, &[ids.ty_u32, bit_idx, clamped, ids.c_31]);
    push_inst(out, OP_SHIFT_LEFT_LOGICAL, &[ids.ty_u32, bit_mask, ids.c_1, bit_idx]);
    push_inst(out, OP_UCONVERT, &[ids.ty_u64, word_u64, word_idx]);
    push_inst(out, OP_SHIFT_LEFT_LOGICAL, &[ids.ty_u64, byte_off, word_u64, ids.c_2_u64]);
    push_inst(out, OP_IADD, &[ids.ty_u64, addr, ids.c_probe_va_u64, byte_off]);
    push_inst(out, OP_CONVERT_U_TO_PTR, &[ids.ty_ptr_struct, blk_ptr, addr]);
    push_inst(out, OP_ACCESS_CHAIN, &[ids.ty_ptr_u32, elem_ptr, blk_ptr, ids.c_0]);
    // Relaxed atomic load reads coherent L2 state so SMs skip OpAtomicOr once any lane sets the bit.
    push_inst(out, OP_ATOMIC_LOAD, &[ids.ty_u32, loaded, elem_ptr, ids.c_scope_device, ids.c_sem_relaxed]);
    push_inst(out, OP_BITWISE_AND, &[ids.ty_u32, masked, loaded, bit_mask]);
    push_inst(out, OP_IEQUAL, &[ids.ty_bool, need_set, masked, ids.c_0]);
    push_inst(out, OP_SELECTION_MERGE, &[merge_lbl, 0]);
    push_inst(out, OP_BRANCH_CONDITIONAL, &[need_set, set_lbl, merge_lbl]);
    push_inst(out, OP_LABEL, &[set_lbl]);
    push_inst(out, OP_ATOMIC_OR, &[ids.ty_u32, old_val, elem_ptr, ids.c_scope_device, ids.c_sem_relaxed, bit_mask]);
    push_inst(out, OP_BRANCH, &[merge_lbl]);
    push_inst(out, OP_LABEL, &[merge_lbl]);
    Ok(merge_lbl)
}

fn find_loop_header_hoist(
    insts: &[InstSpan],
    label_idx: usize,
    next_site_inst_idx: usize,
) -> Option<(usize, usize)> {
    let mut has_site = false;
    let mut lm_idx = None;
    let mut after_phis = None;
    for (j, span) in insts.iter().enumerate().skip(label_idx + 1) {
        if matches!(span.opcode, OP_LABEL | OP_FUNCTION_END) {
            break;
        }
        if after_phis.is_none() && span.opcode != OP_PHI {
            after_phis = Some(j);
        }
        if j == next_site_inst_idx {
            has_site = true;
        }
        if span.opcode == OP_LOOP_MERGE {
            lm_idx = Some(j);
        }
    }
    if has_site
        && let (Some(lm), Some(at)) = (lm_idx, after_phis)
    {
        return Some((at, lm));
    }
    None
}

fn rewrite_self_branch_to_continue(inst: &mut [u32], opcode: u16, orig_lbl: u32, cont_lbl: u32) -> bool {
    match opcode {
        OP_BRANCH if inst.len() == 2 && inst[1] == orig_lbl => {
            inst[1] = cont_lbl;
            true
        }
        OP_BRANCH_CONDITIONAL if inst.len() >= 4 => {
            let mut changed = false;
            if inst[2] == orig_lbl {
                inst[2] = cont_lbl;
                changed = true;
            }
            if inst[3] == orig_lbl {
                inst[3] = cont_lbl;
                changed = true;
            }
            changed
        }
        _ => false,
    }
}

/// `words`, a module on records, with a mark for each place of the title's view heap it reads, in the bits at `probe_va`. A place outside the heap sets the last bit, which stands for no place.
pub fn instrument(words: &[u32], probe_va: u64, max_slot: u32) -> Result<InstrumentResult, String> {
    mark(words, probe_va, max_slot, find(words)?)
}

/// `words` with a mark behind the making of each of the picked `places`.
pub(super) fn mark(words: &[u32], probe_va: u64, max_slot: u32, places: Places) -> Result<InstrumentResult, String> {
    if probe_va == 0 || probe_va % 4 != 0 {
        return Err(format!("probe_va must be non-zero and 4-byte aligned (got {probe_va:#x})"));
    }
    let max_byte_off = u64::from(max_slot >> 5) << 2;
    if probe_va.checked_add(max_byte_off).and_then(|end| end.checked_add(4)).is_none() {
        return Err("probe_va + bitset range overflows u64".into());
    }

    let insts = parse_spans(words)?;
    let cap_end = insts.iter().position(|s| s.opcode != OP_CAPABILITY).unwrap_or(insts.len());
    let ext_end = insts[cap_end..]
        .iter()
        .position(|s| s.opcode != OP_EXTENSION)
        .map_or(insts.len(), |off| cap_end + off);
    let mem_model_idx = insts
        .iter()
        .position(|s| s.opcode == OP_MEMORY_MODEL)
        .ok_or_else(|| "missing OpMemoryModel instruction".to_string())?;
    let mm_span = insts[mem_model_idx];
    if mm_span.len != 3 {
        return Err(format!("malformed OpMemoryModel with {} words", mm_span.len));
    }
    let addr_model = words[mm_span.start + 1];
    let mem_model = words[mm_span.start + 2];
    let first_func_idx = insts.iter().position(|s| s.opcode == OP_FUNCTION).unwrap_or(insts.len());
    if ext_end > mem_model_idx || mem_model_idx >= first_func_idx {
        return Err("malformed SPIR-V logical section layout".into());
    }

    let last_ann = (mem_model_idx + 1..first_func_idx)
        .rev()
        .find(|&i| is_annotation_opcode(insts[i].opcode));
    let ann_insert_idx = match last_ann {
        Some(idx) => idx + 1,
        None => (mem_model_idx + 1..first_func_idx)
            .find(|&i| !is_pre_annotation_header_opcode(insts[i].opcode))
            .unwrap_or(first_func_idx),
    };

    let mut capabilities = HashSet::new();
    for span in &insts[..cap_end] {
        if span.len == 2 {
            capabilities.insert(words[span.start + 1]);
        }
    }
    let mut extensions = HashSet::new();
    for span in &insts[cap_end..ext_end] {
        if span.len >= 2 {
            extensions.insert(decode_spv_string(&words[span.start + 1..span.start + span.len]));
        }
    }

    let (mut existing_bool, mut existing_u32, mut existing_i32, mut existing_u64) =
        (None, None, None, None);
    let mut int_types: HashMap<u32, IntTypeInfo> = HashMap::new();
    let mut val_int_type: HashMap<u32, IntTypeInfo> = HashMap::new();

    for span in &insts[ann_insert_idx..first_func_idx] {
        let inst = &words[span.start..span.start + span.len];
        match span.opcode {
            OP_TYPE_BOOL if inst.len() == 2 => existing_bool = Some(inst[1]),
            OP_TYPE_INT if inst.len() == 4 => {
                let info = IntTypeInfo { width: inst[2], signed: inst[3] != 0 };
                int_types.insert(inst[1], info);
                match (inst[2], inst[3]) {
                    (32, 0) => existing_u32 = Some(inst[1]),
                    (32, s) if s != 0 => existing_i32 = Some(inst[1]),
                    (64, 0) => existing_u64 = Some(inst[1]),
                    _ => {}
                }
            }
            _ => {}
        }
        if inst.len() >= 3
            && let Some(&info) = int_types.get(&inst[1])
        {
            val_int_type.insert(inst[2], info);
        }
    }

    for span in &insts[first_func_idx..] {
        let inst = &words[span.start..span.start + span.len];
        if span.opcode != OP_FUNCTION
            && inst.len() >= 3
            && let Some(&info) = int_types.get(&inst[1])
        {
            val_int_type.insert(inst[2], info);
        }
    }

    let static_slots = places.literal;
    let mut sites = Vec::with_capacity(places.picked.len());
    for (behind, place) in places.picked {
        let inst_idx = insts.binary_search_by_key(&behind, |span| span.start).map_err(|_| format!("nothing stands behind place %{place}"))?;
        let idx_type = val_int_type.get(&place).copied().ok_or_else(|| format!("place %{place} is no integer"))?;
        sites.push(ProbeSite { inst_idx, idx_id: place, idx_type });
    }

    if sites.is_empty() {
        return Ok(InstrumentResult {
            words: words.to_vec(),
            instrumented_sites: 0,
            static_slots,
            needs_vulkan_memory_model_device_scope: false,
        });
    }
    if addr_model != ADDR_MODEL_LOGICAL && addr_model != ADDR_MODEL_PHYSICAL_STORAGE_BUFFER64 {
        return Err(format!("unsupported SPIR-V addressing model {addr_model}"));
    }

    let mut alloc = IdAlloc { next: words[3] };
    let (ty_bool, emit_bool) = match existing_bool { Some(id) => (id, false), None => (alloc.alloc()?, true) };
    let (ty_u32, emit_u32) = match existing_u32 { Some(id) => (id, false), None => (alloc.alloc()?, true) };
    let need_i32 = sites.iter().any(|s| s.idx_type.width < 32 && s.idx_type.signed);
    let (ty_i32, emit_i32) = if need_i32 {
        match existing_i32 {
            Some(id) => (Some(id), false),
            None => (Some(alloc.alloc()?), true),
        }
    } else {
        (existing_i32, false)
    };
    let (ty_u64, emit_u64) = match existing_u64 { Some(id) => (id, false), None => (alloc.alloc()?, true) };
    let c_max_slot_u64 = if sites.iter().any(|s| s.idx_type.width == 64) {
        Some(alloc.alloc()?)
    } else {
        None
    };
    let ids = ProbeIds {
        ty_bool, ty_u32, ty_i32, ty_u64, emit_bool, emit_u32, emit_i32, emit_u64,
        ty_struct: alloc.alloc()?,
        ty_ptr_struct: alloc.alloc()?,
        ty_ptr_u32: alloc.alloc()?,
        c_0: alloc.alloc()?,
        c_1: alloc.alloc()?,
        c_5: alloc.alloc()?,
        c_31: alloc.alloc()?,
        c_max_slot: alloc.alloc()?,
        c_scope_device: alloc.alloc()?,
        c_sem_relaxed: alloc.alloc()?,
        c_2_u64: alloc.alloc()?,
        c_max_slot_u64,
        c_probe_va_u64: alloc.alloc()?,
    };

    let version = words[1];
    let need_int64 = !capabilities.contains(&CAP_INT64);
    let need_psba = !capabilities.contains(&CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    // Vulkan memory model requires VulkanMemoryModelDeviceScope for Device-scope atomics.
    let need_vmm_dev_scope = mem_model == MEMORY_MODEL_VULKAN
        && !capabilities.contains(&CAP_VULKAN_MEMORY_MODEL_DEVICE_SCOPE);
    let need_psb_ext = version < SPIRV_VERSION_1_5 && !extensions.contains(EXT_PHYSICAL_STORAGE_BUFFER);
    let need_vmm_ext = version < SPIRV_VERSION_1_5
        && mem_model == MEMORY_MODEL_VULKAN
        && !extensions.contains(EXT_VULKAN_MEMORY_MODEL);

    let mut out = Vec::with_capacity(words.len() + 96 + sites.len() * 64);
    out.extend_from_slice(&words[..5]);

    let mut site_cursor = 0usize;
    let mut cur_orig_label: Option<u32> = None;
    let mut hoist_lm: Option<(usize, usize)> = None;
    let mut skip_lm_idx: Option<usize> = None;
    let mut single_block_cont: Option<(u32, u32)> = None;
    let mut block_exit: HashMap<u32, u32> = HashMap::new();
    let mut self_phi_exit: HashMap<u32, u32> = HashMap::new();
    let mut phi_positions: Vec<(usize, Option<u32>)> = Vec::new();
    for (i, span) in insts.iter().enumerate() {
        if i == cap_end {
            if need_int64 { push_inst(&mut out, OP_CAPABILITY, &[CAP_INT64]); }
            if need_psba { push_inst(&mut out, OP_CAPABILITY, &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]); }
            if need_vmm_dev_scope { push_inst(&mut out, OP_CAPABILITY, &[CAP_VULKAN_MEMORY_MODEL_DEVICE_SCOPE]); }
        }
        if i == ext_end {
            if need_psb_ext { emit_extension(&mut out, EXT_PHYSICAL_STORAGE_BUFFER); }
            if need_vmm_ext { emit_extension(&mut out, EXT_VULKAN_MEMORY_MODEL); }
        }
        if i == ann_insert_idx {
            push_inst(&mut out, OP_DECORATE, &[ids.ty_struct, DEC_BLOCK]);
            push_inst(&mut out, OP_MEMBER_DECORATE, &[ids.ty_struct, 0, DEC_OFFSET, 0]);
        }
        if i == first_func_idx {
            emit_probe_types_and_consts(&mut out, &ids, probe_va, max_slot);
        }
        if i == mem_model_idx {
            push_inst(&mut out, OP_MEMORY_MODEL, &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER64, mem_model]);
            continue;
        }
        if i >= first_func_idx && matches!(span.opcode, OP_LABEL | OP_FUNCTION_END) {
            single_block_cont = None;
            hoist_lm = None;
            skip_lm_idx = None;
        }
        if i >= first_func_idx
            && let Some((hoist_at, lm_idx)) = hoist_lm
            && i == hoist_at
        {
            let orig_lbl = cur_orig_label
                .ok_or_else(|| format!("loop header hoist at word {} missing enclosing OpLabel", span.start))?;
            let lm_span = insts[lm_idx];
            let lm_out_pos = out.len();
            out.extend_from_slice(&words[lm_span.start..lm_span.start + lm_span.len]);
            if lm_span.len >= 3 && words[lm_span.start + 2] == orig_lbl {
                let cont_lbl = alloc.alloc()?;
                // Keep probe OpSelectionMerge inside the loop construct by placing the back-edge in its own continue block.
                out[lm_out_pos + 2] = cont_lbl;
                self_phi_exit.insert(orig_lbl, cont_lbl);
                single_block_cont = Some((orig_lbl, cont_lbl));
            }
            let body_lbl = alloc.alloc()?;
            push_inst(&mut out, OP_BRANCH, &[body_lbl]);
            push_inst(&mut out, OP_LABEL, &[body_lbl]);
            block_exit.insert(orig_lbl, body_lbl);
            skip_lm_idx = Some(lm_idx);
            hoist_lm = None;
        }
        if site_cursor < sites.len() && sites[site_cursor].inst_idx == i {
            let orig_lbl = cur_orig_label
                .ok_or_else(|| format!("probe site at word {} has no enclosing OpLabel", span.start))?;
            let merge_lbl = emit_site_probe(&mut out, &mut alloc, &ids, sites[site_cursor])?;
            block_exit.insert(orig_lbl, merge_lbl);
            site_cursor += 1;
        }
        // Behind a site of its own: a place may be made right ahead of a loop's merge.
        if skip_lm_idx == Some(i) {
            skip_lm_idx = None;
            continue;
        }
        if i >= first_func_idx && span.opcode == OP_PHI {
            phi_positions.push((out.len(), cur_orig_label));
        }
        let inst_out_pos = out.len();
        out.extend_from_slice(&words[span.start..span.start + span.len]);
        if i >= first_func_idx
            && let Some((orig_lbl, cont_lbl)) = single_block_cont
            && rewrite_self_branch_to_continue(&mut out[inst_out_pos..], span.opcode, orig_lbl, cont_lbl)
        {
            push_inst(&mut out, OP_LABEL, &[cont_lbl]);
            push_inst(&mut out, OP_BRANCH, &[orig_lbl]);
            single_block_cont = None;
        }
        if i >= first_func_idx && span.opcode == OP_LABEL && span.len == 2 {
            cur_orig_label = Some(words[span.start + 1]);
            if let Some(site) = sites.get(site_cursor) {
                hoist_lm = find_loop_header_hoist(&insts, i, site.inst_idx);
            }
        }
    }
    for (pos, phi_block) in phi_positions {
        let wc = (out[pos] >> 16) as usize;
        let end = pos + wc;
        let mut idx = pos + 4;
        while idx < end {
            let incoming = out[idx];
            if phi_block == Some(incoming)
                && let Some(&cont_lbl) = self_phi_exit.get(&incoming)
            {
                out[idx] = cont_lbl;
            } else if let Some(&new_blk) = block_exit.get(&incoming) {
                out[idx] = new_blk;
            }
            idx += 2;
        }
    }

    out[3] = alloc.next;
    Ok(InstrumentResult {
        words: out,
        instrumented_sites: sites.len(),
        static_slots,
        needs_vulkan_memory_model_device_scope: mem_model == MEMORY_MODEL_VULKAN,
    })
}
