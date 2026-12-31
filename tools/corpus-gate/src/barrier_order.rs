//! Accesses to device memory that meet across a group barrier in the final module, against the form of that barrier and the marks of
//! their views.
//!
//! Works on SPIR-V words and searches from every barrier afresh, so that it sees what the compiler's own `schedule::device_order`
//! misses. Which barriers owe the console's order at all is not in the words: the caller names them.
use crate::spirv::{Inst, ModuleIndex, SpvType};
use vesuvite_shader::emit_spirv::types::{dec, op, storage};
use std::collections::{HashMap, HashSet};

pub mod census;
#[cfg(test)]
mod tests;

const COPY_MEMORY: [u16; 2] = [63, 64];
const IMAGE_SPARSE_READ: u16 = 320;
const ATOMIC_FLAGS: [u16; 2] = [318, ATOMIC_FLAG_CLEAR];
const FLOAT_ATOMICS: [u16; 3] = [5614, 5615, 6035];
const IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const IMAGE: u16 = 100;
const ATOMIC_FLAG_CLEAR: u16 = 319;
const DIM_BUFFER: u32 = 5;

const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;
const ACQUIRE_RELEASE: u32 = 0x8;

/// Two views of one kind may share memory whatever they are bound to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Memory {
    Buffers,
    Images,
}

impl Memory {
    /// The storage class semantics a barrier needs to order it.
    const fn semantics(self) -> u32 {
        match self {
            Self::Buffers => ACQUIRE_RELEASE | 0x40,
            Self::Images => ACQUIRE_RELEASE | 0x800,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Access {
    word: u32,
    memory: Memory,
    reads: bool,
    writes: bool,
    /// An atomic: other groups may learn of any earlier write by it.
    atomic: bool,
    /// The descriptor array it goes through; none for a card address.
    variable: Option<u32>,
}

impl Access {
    fn meets(&self, other: &Self) -> bool {
        (self.writes || other.writes) && (self.memory == other.memory || self.atomic || other.atomic)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Fault {
    /// The barrier does not order the two accesses.
    Unordered,
    /// It orders them, but a view of the write or of the read behind it is not `Coherent`.
    Unseen,
    /// Bindings that may share memory are written through variables a driver may take for separate ones.
    TakenApart,
}

/// One pair of accesses that is not kept as the console keeps it; words are offsets into the module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Found {
    pub fault: Fault,
    pub barrier: u32,
    pub before: u32,
    pub after: u32,
}

/// The barriers looked at, by form, and what is wrong with them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BarrierScan {
    pub shared: usize,
    pub group: usize,
    pub device: usize,
    /// Set-0 views that can write and are `Coherent`.
    pub coherent: usize,
    /// Loads left out because the caller says nothing writes what they read.
    pub excused: usize,
    pub faults: Vec<Found>,
}

#[derive(Default)]
struct Block {
    /// Accesses and the named barriers, in order: a barrier as its index.
    steps: Vec<Step>,
    next: Vec<u32>,
}

enum Step {
    Access(Access),
    Barrier(usize),
}

struct Barrier {
    word: u32,
    scope: u32,
    semantics: u32,
}

/// Checks the barriers at the words `owes` names, given that nothing writes what the loads at the words `constant` names read.
pub fn scan(words: &[u32], owes: impl Fn(u32) -> bool, constant: impl Fn(u32) -> bool) -> Result<BarrierScan, String> {
    let excused = std::cell::Cell::new(0);
    let constant = |word: u32| constant(word) && {
        excused.set(excused.get() + 1);
        true
    };
    let index = ModuleIndex::build(words).map_err(|e| format!("barrier order: {e}"))?;
    let entry = index.entry_points.first().ok_or("barrier order: no entry point")?.func_id;
    let reader = Reader { index: &index, constant: &constant };
    let mut barriers = Vec::new();
    let mut blocks: HashMap<u32, Block> = HashMap::new();
    let mut first = 0;
    let mut label = 0;
    let body = index.function(entry).ok_or("barrier order: no entry function")?;
    for inst in index.function_instructions(body) {
        let w = inst.operands;
        let word = inst.word_offset as u32;
        match inst.opcode {
            op::LABEL => {
                label = w[0];
                first = if first == 0 { label } else { first };
                blocks.insert(label, Block::default());
                continue;
            }
            _ if label == 0 => continue,
            _ => {}
        }
        let block = blocks.get_mut(&label).ok_or("barrier order: code outside a block")?;
        match inst.opcode {
            op::BRANCH => block.next = vec![w[0]],
            op::BRANCH_CONDITIONAL => block.next = w[1..3].to_vec(),
            op::SWITCH => block.next = std::iter::once(w[1]).chain(w[3..].iter().step_by(2).copied()).collect(),
            op::CONTROL_BARRIER if owes(word) => {
                let known = |id: u32| index.const_u32(id).ok_or("barrier order: a barrier with an unknown scope");
                if known(w[0])? != SCOPE_WORKGROUP {
                    return Err(format!("barrier order: the barrier at word {word} does not hold the group"));
                }
                block.steps.push(Step::Barrier(barriers.len()));
                barriers.push(Barrier { word, scope: known(w[1])?, semantics: known(w[2])? });
            }
            op::FUNCTION_CALL => {
                for access in reader.of_function(w[2], &mut HashSet::new())? {
                    block.steps.push(Step::Access(Access { word, ..access }));
                }
            }
            _ => block.steps.extend(reader.access(inst)?.map(Step::Access)),
        }
    }
    let mut back: HashMap<u32, Vec<u32>> = HashMap::new();
    for (&from, block) in &blocks {
        for &to in &block.next {
            back.entry(to).or_default().push(from);
        }
    }
    let marks = |d: u32| -> HashSet<u32> { index.variables.iter().map(|v| v.id).filter(|&id| index.has_decoration(id, d)).collect() };
    let (coherent, aliased) = (marks(dec::COHERENT), marks(dec::ALIASED));
    let mut found = BarrierScan { coherent: coherent.len(), ..BarrierScan::default() };
    for (&label, block) in &blocks {
        for (k, step) in block.steps.iter().enumerate() {
            let Step::Barrier(b) = *step else { continue };
            let barrier = &barriers[b];
            let orders_device = barrier.semantics & 0x840 != 0;
            match (orders_device, barrier.scope) {
                (false, _) => found.shared += 1,
                (true, SCOPE_DEVICE) => found.device += 1,
                (true, _) => found.group += 1,
            }
            let next = |b: u32| blocks.get(&b).map_or(&[][..], |b| &b.next);
            let last = |b: u32| back.get(&b).map_or(&[][..], |b| b);
            let after = around(&blocks, label, &block.steps[k + 1..], next);
            let before = around(&blocks, label, &block.steps[..k], last);
            for x in &before {
                for y in after.iter().filter(|y| x.meets(y)) {
                    if let Some(fault) = fault(barrier, x, y, &coherent, &aliased) {
                        found.faults.push(Found { fault, barrier: barrier.word, before: x.word, after: y.word });
                    }
                }
            }
        }
    }
    found.excused = excused.get();
    found.faults.sort_unstable();
    found.faults.dedup();
    Ok(found)
}

/// The accesses among `own` and in every block `next` leads to from `label`, which may be `label` again.
fn around<'b>(blocks: &HashMap<u32, Block>, label: u32, own: &[Step], next: impl Fn(u32) -> &'b [u32]) -> Vec<Access> {
    let accesses = |steps: &[Step]| steps.iter().filter_map(|s| if let Step::Access(a) = s { Some(*a) } else { None }).collect::<Vec<_>>();
    let mut out = accesses(own);
    let mut seen = HashSet::new();
    let mut work = next(label).to_vec();
    while let Some(b) = work.pop() {
        if seen.insert(b) {
            out.extend(blocks.get(&b).map_or_else(Vec::new, |b| accesses(&b.steps)));
            work.extend(next(b));
        }
    }
    out
}

fn fault(barrier: &Barrier, x: &Access, y: &Access, coherent: &HashSet<u32>, aliased: &HashSet<u32>) -> Option<Fault> {
    let holds = |a: &Access| barrier.semantics & a.memory.semantics() == a.memory.semantics();
    let far_enough = barrier.scope == SCOPE_DEVICE || (barrier.scope == SCOPE_WORKGROUP && !x.writes);
    if !holds(x) || !holds(y) || !far_enough {
        return Some(Fault::Unordered);
    }
    let marked = |set: &HashSet<u32>, a: &Access| a.variable.is_none_or(|v| set.contains(&v));
    // An atomic that only tells of the other access, in memory of another kind, needs no mark of its own.
    let seen = |a: &Access| marked(coherent, a) || (a.atomic && x.memory != y.memory);
    if x.writes && y.reads && !(seen(x) && seen(y)) {
        return Some(Fault::Unseen);
    }
    let shared = |a: &Access| marked(coherent, a) || marked(aliased, a);
    (!shared(x) || !shared(y)).then_some(Fault::TakenApart)
}

struct Reader<'a, F> {
    index: &'a ModuleIndex<'a>,
    constant: &'a F,
}

impl<F: Fn(u32) -> bool> Reader<'_, F> {
    /// Everything a called function may touch.
    fn of_function(&self, id: u32, seen: &mut HashSet<u32>) -> Result<Vec<Access>, String> {
        let mut out = Vec::new();
        if !seen.insert(id) {
            return Ok(out);
        }
        let body = self.index.function(id).ok_or("barrier order: a call to no function")?;
        for inst in self.index.function_instructions(body) {
            if inst.opcode == op::FUNCTION_CALL {
                out.extend(self.of_function(inst.operands[2], seen)?);
            }
            out.extend(self.access(inst)?);
        }
        Ok(out)
    }

    fn access(&self, inst: &Inst) -> Result<Option<Access>, String> {
        let w = inst.operands;
        let word = inst.word_offset as u32;
        let handle_of = |pointer: u32| self.index.value_pointer_info(pointer).is_some_and(|(class, _)| class == storage::UNIFORM_CONSTANT);
        if inst.opcode == op::LOAD && handle_of(w[2]) {
            return Ok(None);
        }
        let atomic = matches!(inst.opcode, 227..=242) || ATOMIC_FLAGS.contains(&inst.opcode) || FLOAT_ATOMICS.contains(&inst.opcode);
        let returns = !matches!(inst.opcode, op::ATOMIC_STORE | ATOMIC_FLAG_CLEAR);
        let (handle, reads, writes) = match inst.opcode {
            op::LOAD => (w[2], true, false),
            op::STORE => (w[0], false, true),
            op::IMAGE_READ | op::IMAGE_FETCH | IMAGE_SPARSE_READ => (w[2], true, false),
            op::IMAGE_WRITE => (w[0], false, true),
            _ if atomic => (w[if returns { 2 } else { 0 }], true, true),
            o if COPY_MEMORY.contains(&o) => return Err(format!("barrier order: a memory copy at word {word}")),
            _ => return Ok(None),
        };
        let Some((memory, variable, writable)) = self.memory(handle)? else { return Ok(None) };
        let fixed = reads && !writes && (!writable || (self.constant)(word));
        Ok((!fixed).then_some(Access { word, memory, reads, writes, atomic, variable }))
    }

    /// The device memory a pointer or image value names, the variable it goes through, and whether that view can write; `None` for
    /// memory no other group sees, for handles, and for pictures bound for sampling, which nothing writes meanwhile.
    fn memory(&self, id: u32) -> Result<Option<(Memory, Option<u32>, bool)>, String> {
        let mut at = id;
        for _ in 0..32 {
            if let Some(&v) = self.index.var_by_id.get(&at) {
                let v = &self.index.variables[v];
                return Ok(match v.storage_class {
                    storage::STORAGE_BUFFER => Some((Memory::Buffers, Some(v.id), !self.index.has_decoration(v.id, dec::NON_WRITABLE))),
                    storage::UNIFORM_CONSTANT => self.image(v.result_type, v.id),
                    _ => None,
                });
            }
            let Some(inst) = self.index.def_inst(at) else { return Err(format!("barrier order: %{id} has no known origin")) };
            at = match inst.opcode {
                op::ACCESS_CHAIN | op::COPY_OBJECT | op::IMAGE_TEXEL_POINTER | IN_BOUNDS_ACCESS_CHAIN | IMAGE => inst.operands[2],
                op::LOAD if self.is_image(at) => inst.operands[2],
                op::CONVERT_U_TO_PTR | op::BITCAST | op::FUNCTION_PARAMETER | op::SELECT | op::PHI => {
                    let Some((class, _)) = self.index.value_pointer_info(at) else { return Err(format!("barrier order: %{at} is no pointer")) };
                    return Ok(match class {
                        storage::PHYSICAL_STORAGE_BUFFER => Some((Memory::Buffers, None, true)),
                        storage::STORAGE_BUFFER => return Err(format!("barrier order: %{at} picks a buffer pointer")),
                        _ => None,
                    });
                }
                other => return Err(format!("barrier order: %{at} comes from opcode {other}")),
            };
        }
        Err(format!("barrier order: %{id} is named through too many steps"))
    }

    fn is_image(&self, id: u32) -> bool {
        self.index.value_type(id).and_then(|t| self.index.type_of(t)).is_some_and(|t| matches!(t, SpvType::Image(_)))
    }

    /// The picture or texel buffer behind a descriptor variable of pointer type `ty`.
    fn image(&self, ty: u32, variable: u32) -> Option<(Memory, Option<u32>, bool)> {
        let mut at = self.index.pointer_type(ty)?.1;
        loop {
            match self.index.type_of(at)? {
                SpvType::Array { elem, .. } | SpvType::RuntimeArray { elem } => at = *elem,
                SpvType::Image(image) => {
                    let (texels, writable) = (image.dim == DIM_BUFFER, image.sampled == 2);
                    let memory = if texels { Memory::Buffers } else { Memory::Images };
                    // A texel buffer bound for reading may share memory with a written buffer; a picture may not.
                    return (texels || writable).then_some((memory, writable.then_some(variable), true));
                }
                _ => return None,
            }
        }
    }
}
