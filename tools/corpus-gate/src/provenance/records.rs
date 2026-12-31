//! Which view a slot of set 0 stands for: the push plan names the table entry of a pushed slot word, and a record in memory lies at its table's root word.
use super::ProvenanceCtx;
use crate::parity::{MaterializedKind, OriginClass};
use vesuvite_gpu_abi::interface::host_block;
use vesuvite_gpu_abi::push_plan::{HOST_BLOCK_AT, Kind, RootKind, StagePlan};
use vesuvite_gpu_abi::view_record::{NULL_SLOT, SLOT_MASK, VIEW_BYTES, WORD_SLOT};
use vesuvite_shader::emit_spirv::SpirvShader;
use vesuvite_shader::emit_spirv::types::op;
use std::collections::{BTreeSet, HashMap, HashSet};

const MAX_WORDS: usize = 256;
/// Dwords of an entry, as a module names the entries it reads by halves.
const ENTRY_DWORDS: u32 = VIEW_BYTES as u32 / 4;
const SLOT_BYTE: u64 = 4 * WORD_SLOT as u64;

/// What the words of push data hold, by word.
pub(super) struct Pushed {
    slots: HashMap<u32, (u8, u32)>,
    tables: HashMap<u32, u8>,
    /// The entries with a twin: typed buffers read by halves. Behind any other view lies a slot of somebody else.
    halves: HashSet<(u8, u32)>,
}

impl Pushed {
    pub(super) fn of(shader: &SpirvShader) -> Self {
        let plan: Option<&StagePlan> = shader.push_plan.as_ref();
        let words = plan.iter().flat_map(|plan| &plan.words).filter(|word| word.what.kind() == Kind::Slot);
        let roots = plan.iter().flat_map(|plan| &plan.roots).filter(|root| root.kind == RootKind::Table);
        Self {
            slots: words.map(|word| (word.at.into(), (word.slot, word.entry.into()))).collect(),
            tables: roots.map(|root| (root.at.into(), root.slot)).collect(),
            halves: shader.half_views.iter().map(|&(slot, dword)| (slot, dword / ENTRY_DWORDS)).collect(),
        }
    }
}

impl ProvenanceCtx<'_> {
    /// Operand `n` of `id` behind its type and result, if `id` is an `opcode`.
    fn operand(&self, id: u32, opcode: u16, n: usize) -> Option<u32> {
        let inst = self.m.index.def_inst(id)?;
        (inst.opcode == opcode).then(|| inst.operands.get(2 + n).copied()).flatten()
    }

    /// The operand of the binary `opcode` beside a constant that `constant` takes, and what that made of it.
    fn beside_constant<T>(&self, id: u32, opcode: u16, constant: impl Fn(u32) -> Option<T>) -> Option<(u32, T)> {
        let (a, b) = (self.operand(id, opcode, 0)?, self.operand(id, opcode, 1)?);
        constant(b).map(|c| (a, c)).or_else(|| constant(a).map(|c| (b, c)))
    }

    /// The record word the slot `id` is cut from, and whether it is the slot of the view's twin.
    fn slot_cut(&self, id: u32) -> Option<(u32, bool)> {
        let is = |want: u32| move |c: u32| (self.m.index.const_u32(c) == Some(want)).then_some(());
        let own = |id: u32| self.beside_constant(id, op::BITWISE_AND, is(SLOT_MASK)).map(|(word, ())| word);
        own(id).map(|word| (word, false)).or_else(|| {
            let (slot, ()) = self.beside_constant(id, op::I_ADD, is(1))?;
            Some((own(self.strip_copies(slot))?, true))
        })
    }

    /// Where the load `id` of a `width` bits wide number reads: an address, and the constant bytes past it.
    fn read_at(&self, id: u32, width: u32) -> Option<(u32, u64)> {
        if self.int_width(id) != Some(width) {
            return None;
        }
        let mut ptr = self.strip_copies(self.operand(id, op::LOAD, 0)?);
        let mut past = 0u64;
        while let Some(inst) = self.m.index.def_inst(ptr).filter(|i| matches!(i.opcode, op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN)) {
            let parts: Vec<u32> = inst.operands[3..].iter().map(|&at| self.m.index.const_u32(at)).collect::<Option<_>>()?;
            let (_, pointee) = self.m.index.value_pointer_info(inst.operands[2])?;
            past = past.checked_add(self.m.index.bytes_to(pointee, &parts)?.into())?;
            ptr = self.strip_copies(inst.operands[2]);
        }
        let mut address = self.strip_copies(self.operand(ptr, op::CONVERT_U_TO_PTR, 0)?);
        while let Some((rest, bytes)) = self.beside_constant(address, op::I_ADD, |c| self.m.index.const_u64(c)) {
            past = past.checked_add(bytes)?;
            address = self.strip_copies(rest);
        }
        Some((address, past))
    }

    /// The table entry whose slot word the load `id` reads in memory: past the table's root word alone, by a constant.
    fn entry_in_memory(&self, id: u32) -> Option<(u8, u32)> {
        let (address, past) = self.read_at(id, 32)?;
        let root = self.pc_word(self.operand(address, op::U_CONVERT, 0)?)?;
        let table = *self.pushed.tables.get(&root)?;
        // The compiler refuses entries past 16 bits, so a module that reads one is none of its own.
        let entry = u16::try_from(past / VIEW_BYTES).ok()?;
        (past % VIEW_BYTES == SLOT_BYTE).then_some((table, entry.into()))
    }

    /// Whether `id` is the address of the view heap, out of the host block.
    fn is_view_heap(&self, id: u32) -> bool {
        let Some((block, past)) = self.read_at(id, 64) else { return false };
        let halves = self.m.index.def_inst(block).filter(|i| i.opcode == op::COMPOSITE_CONSTRUCT && i.operands.len() == 4);
        let host = u32::from(HOST_BLOCK_AT);
        past == u64::from(host_block::VIEW_HEAP)
            && halves.is_some_and(|i| self.pc_word(i.operands[2]) == Some(host) && self.pc_word(i.operands[3]) == Some(host + 1))
    }

    /// Whether the load `id` reads the slot word of a record of the view heap, at any place.
    fn is_picked(&self, id: u32) -> bool {
        let Some((address, past)) = self.read_at(id, 32) else { return false };
        let whole_records = |bytes: u32| {
            let count = self.operand(self.strip_copies(bytes), op::U_CONVERT, 0);
            count.and_then(|n| self.operand(self.strip_copies(n), op::SHIFT_LEFT_LOGICAL, 1)).and_then(|by| self.m.index.const_u32(by)) == Some(VIEW_BYTES.trailing_zeros())
        };
        let picked = match (self.operand(address, op::I_ADD, 0), self.operand(address, op::I_ADD, 1)) {
            (Some(a), Some(b)) => self.is_view_heap(a) && whole_records(b) || self.is_view_heap(b) && whole_records(a),
            _ => self.is_view_heap(address),
        };
        picked && past % VIEW_BYTES == SLOT_BYTE
    }

    /// Whose slot `id` is, if it is cut from a record word: every arm of the joins that word comes through.
    pub(super) fn slot_origins(&self, id: u32) -> Option<BTreeSet<OriginClass>> {
        let (word, twin) = self.slot_cut(id)?;
        let (mut out, mut seen, mut work) = (BTreeSet::new(), HashSet::new(), vec![word]);
        while let Some(word) = work.pop() {
            if !seen.insert(word) {
                continue;
            }
            if seen.len() > MAX_WORDS {
                out.insert(OriginClass::DynamicOrUnknown);
                break;
            }
            if let Some(word) = self.m.index.const_u32(word) {
                out.insert(match word & SLOT_MASK {
                    // Null in every array of set 0, and so is its twin.
                    NULL_SLOT => OriginClass::Sentinel,
                    slot => OriginClass::Const { slot: slot + u32::from(twin) },
                });
                continue;
            }
            let Some(inst) = self.m.index.def_inst(word) else {
                out.insert(OriginClass::DynamicOrUnknown);
                continue;
            };
            if let Some(from) = inst.forwarded_value() {
                work.push(from);
                continue;
            }
            match inst.opcode {
                op::PHI => work.extend(inst.operands[2..].chunks_exact(2).map(|arm| arm[0])),
                op::SELECT => work.extend(&inst.operands[3..5]),
                _ => {
                    let entry = self.pc_word(word).and_then(|at| self.pushed.slots.get(&at).copied()).or_else(|| self.entry_in_memory(word));
                    out.insert(match entry {
                        None => OriginClass::DynamicOrUnknown,
                        Some((slot, entry)) if !twin => OriginClass::TableFixed { slot, entry },
                        Some(entry) if !self.pushed.halves.contains(&entry) => OriginClass::DynamicOrUnknown,
                        Some((base_slot, base_entry)) => OriginClass::Materialized { base_slot, base_entry, mat_kind: MaterializedKind::HalfView },
                    });
                }
            }
        }
        Some(out)
    }

    /// Whether `id` is a slot out of a record: pushed by the plan, or the slot word of a record in a table or the view heap.
    pub(super) fn is_of_a_record(&self, id: u32) -> bool {
        let mut id = id;
        while let Some(from) = self.m.index.def_inst(id).and_then(|inst| inst.forwarded_value()) {
            id = from;
        }
        let Some((word, _)) = self.slot_cut(id) else { return false };
        let (mut seen, mut work) = (HashSet::new(), vec![word]);
        while let Some(word) = work.pop() {
            if !seen.insert(word) || seen.len() > MAX_WORDS {
                continue;
            }
            let Some(inst) = self.m.index.def_inst(word) else { continue };
            if let Some(from) = inst.forwarded_value() {
                work.push(from);
                continue;
            }
            match inst.opcode {
                op::PHI => work.extend(inst.operands[2..].chunks_exact(2).map(|arm| arm[0])),
                op::SELECT => work.extend(&inst.operands[3..5]),
                op::LOAD => {
                    let pushed = self.pc_word(word).is_some_and(|at| self.pushed.slots.contains_key(&at));
                    if pushed || self.entry_in_memory(word).is_some() || self.is_picked(word) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }
}
