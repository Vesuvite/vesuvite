//! Which places of the title's view heap a module on records reads, for the probe that notes them ([`super::touched_slots`]).
//!
//! A pick reads the record at `heap + 32 * place` first: an image or a typed buffer by the slot in it, constants and raw buffers by the address, with no descriptor at all. So the probe marks the place.
//!
//! The compiler guards every pick: a place past the heap becomes [`NULL_PLACE`]. That guard is how a pick is known ([`pick`]), here and in the replay of captures. A read of the heap behind anything else has no place that can be named, and the module is refused: one that is probed by half would pass for whole.

use std::collections::{HashMap, HashSet};

use vesuvite_gpu_abi::interface::{NULL_PLACE, VIEW_HEAP_PLACES, host_block};
use vesuvite_gpu_abi::push_plan::HOST_BLOCK_AT;
use vesuvite_gpu_abi::view_record::VIEW_BYTES;

mod op {
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_POINTER: u16 = 32;
    pub const CONSTANT: u16 = 43;
    pub const CONSTANT_NULL: u16 = 46;
    pub const FUNCTION_CALL: u16 = 57;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
    pub const VECTOR_SHUFFLE: u16 = 79;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const COPY_OBJECT: u16 = 83;
    pub const U_CONVERT: u16 = 113;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const BITCAST: u16 = 124;
    pub const I_ADD: u16 = 128;
    pub const I_MUL: u16 = 132;
    pub const I_ADD_CARRY: u16 = 149;
    pub const SELECT: u16 = 169;
    pub const U_LESS_THAN: u16 = 176;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_AND: u16 = 199;
    pub const PHI: u16 = 245;
    pub const ATOMIC_LOAD: u16 = 227;
    pub const ATOMIC_XOR: u16 = 242;
    pub const RETURN_VALUE: u16 = 254;
    pub const GROUP_NON_UNIFORM_ELECT: u16 = 333;
    pub const GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
    /// Comparisons and tests, whose answer is a truth value.
    pub const TESTS: [std::ops::RangeInclusive<u16>; 2] = [154..=168, 170..=191];
}

const PUSH_CONSTANT: u32 = 9;
const PHYSICAL_STORAGE_BUFFER: u32 = 5349;

/// The place, a number of 32 bits, that `bytes` (64 bits) is 32 times of, if it is a pick behind the compiler's guard. `def`: opcode and operands behind the id of what makes a value.
pub fn pick<'w>(def: impl Fn(u32) -> Option<(u16, &'w [u32])>, bytes: u32) -> Option<u32> {
    let literal = |id: u32| match def(id)? {
        (op::CONSTANT, &[value]) => Some(value),
        (op::CONSTANT_NULL, _) => Some(0),
        _ => None,
    };
    let (op::U_CONVERT, &[bytes]) = def(bytes)? else { return None };
    let record = |id: u32| literal(id).map(u64::from) == Some(VIEW_BYTES);
    let place = match def(bytes)? {
        (op::SHIFT_LEFT_LOGICAL, &[place, by]) if literal(by) == Some(VIEW_BYTES.trailing_zeros()) => place,
        (op::I_MUL, &[a, b]) if record(a) => b,
        (op::I_MUL, &[a, b]) if record(b) => a,
        _ => return None,
    };
    let (op::SELECT, &[inside, yes, no]) = def(place)? else { return None };
    let guarded = matches!(def(inside)?, (op::U_LESS_THAN, &[x, end]) if x == yes && literal(end) == Some(VIEW_HEAP_PLACES));
    (guarded && literal(no) == Some(NULL_PLACE)).then_some(place)
}

/// The places a module reads.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Places {
    /// Those it names itself, in order.
    pub(super) literal: Vec<u32>,
    /// Values that are a place of the heap or [`NULL_PLACE`], each with the word of the module where the instruction behind it begins; in that order.
    pub(super) picked: Vec<(usize, u32)>,
}

struct Module<'w> {
    /// Result id: opcode and operands behind the id.
    defs: HashMap<u32, (u16, &'w [u32])>,
    /// Result id: the word its instruction ends before.
    ends: HashMap<u32, usize>,
    type_of: HashMap<u32, u32>,
    /// Pointer type: storage class.
    pointers: HashMap<u32, u32>,
    /// The integer types of 32 bits.
    words32: HashSet<u32>,
    /// Value: who is made of it, but for what [`Module::leaves`] names.
    users: HashMap<u32, Vec<u32>>,
    /// Values that a call, a store or another lane takes where nobody follows them.
    leaves: HashSet<u32>,
    /// What an instruction takes that nobody here knows, and its opcode.
    foreign: HashMap<u32, u16>,
    /// The upper half of the host block's address, as it is loaded.
    uppers: HashSet<u32>,
}

/// What an address the host gave goes into.
struct Followed {
    /// Every value it is part of, itself first.
    parts: HashSet<u32>,
    /// The pointers made of those, in order.
    pointers: Vec<u32>,
}

/// An address put together of one that was loaded and what is added to it.
#[derive(Clone, Debug, Default)]
struct Sum {
    literal: u64,
    values: Vec<u32>,
}

impl<'w> Module<'w> {
    fn parse(words: &'w [u32]) -> Result<Self, String> {
        let mut m = Self { defs: HashMap::new(), ends: HashMap::new(), type_of: HashMap::new(), pointers: HashMap::new(), words32: HashSet::new(), users: HashMap::new(), leaves: HashSet::new(), foreign: HashMap::new(), uppers: HashSet::new() };
        let mut at = 5;
        while at < words.len() {
            let (len, opcode) = ((words[at] >> 16) as usize, words[at] as u16);
            let operands = words.get(at + 1..at + len).filter(|_| len != 0).ok_or_else(|| format!("broken instruction at word {at}"))?;
            at += len;
            match (opcode, operands) {
                (op::TYPE_POINTER, &[id, class, _]) => {
                    m.pointers.insert(id, class);
                }
                (op::TYPE_INT, &[id, 32, _]) => {
                    m.words32.insert(id);
                }
                (op::STORE, &[_, value, ..]) => {
                    m.leaves.insert(value);
                }
                (op::FUNCTION_CALL, &[_, _, _, ref given @ ..]) => m.leaves.extend(given),
                (op::RETURN_VALUE, given) => m.leaves.extend(given),
                (op::ATOMIC_LOAD..=op::ATOMIC_XOR | op::GROUP_NON_UNIFORM_ELECT..=op::GROUP_NON_UNIFORM_QUAD_SWAP, &[_, _, _, ref given @ ..]) => m.leaves.extend(given),
                (op::CONSTANT | op::CONSTANT_NULL | op::VARIABLE | op::LOAD | op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | 79..=83 | 109..=214 | op::PHI, &[ty, id, ref rest @ ..]) => {
                    m.defs.insert(id, (opcode, rest));
                    m.ends.insert(id, at);
                    m.type_of.insert(id, ty);
                    for &of in Self::made_of(opcode, rest) {
                        m.users.entry(of).or_default().push(id);
                    }
                }
                _ => m.foreign.extend(Self::taken_by(opcode, operands).iter().map(|&id| (id, opcode))),
            }
        }
        Ok(m)
    }

    /// What an instruction that is not followed may take as a value: everything behind its opcode, literals too, where its form is not known here. Names, decorations, types, constants, labels and barriers take none.
    fn taken_by(opcode: u16, operands: &[u32]) -> &[u32] {
        match opcode {
            // An extended one: its type, its result, its set and its number come first.
            12 => operands.get(4..).unwrap_or_default(),
            0..=56 | 71..=75 | 224 | 225 | 246..=249 | 252..=255 | 332 | 5632 | 5633 => &[],
            // A conditional branch and a switch: what they ask.
            250 | 251 => &operands[..operands.len().min(1)],
            _ => operands,
        }
    }

    /// The operands that go into a value, or lead a pointer to where it shows; of a phi its blocks too, which are no values.
    fn made_of(opcode: u16, operands: &[u32]) -> &[u32] {
        match opcode {
            op::CONSTANT | op::VARIABLE => &[],
            op::LOAD | op::COMPOSITE_EXTRACT => &operands[..operands.len().min(1)],
            op::SELECT => operands.get(1..).unwrap_or_default(),
            op::VECTOR_SHUFFLE => &operands[..operands.len().min(2)],
            _ => operands,
        }
    }

    fn def(&self, id: u32) -> Option<(u16, &'w [u32])> {
        self.defs.get(&id).copied()
    }

    fn class(&self, id: u32) -> Option<u32> {
        self.pointers.get(self.type_of.get(&id)?).copied()
    }

    fn literal(&self, id: u32) -> Option<u64> {
        match self.def(id)? {
            (op::CONSTANT, &[low]) => Some(low.into()),
            (op::CONSTANT, &[low, high]) => Some(u64::from(high) << 32 | u64::from(low)),
            (op::CONSTANT_NULL, _) => Some(0),
            (op::U_CONVERT, &[from]) => self.literal(from),
            // The HLSL compiler writes every shift of 64 bits so.
            (op::BITWISE_AND, &[a, b]) => Some(self.literal(a)? & self.literal(b)?),
            _ => None,
        }
    }

    /// Whether `id` is what is left of `value`, the upper half of the host block's address, shifted right by 16 bits at least: too short a number to be half of an address. The compiler makes a 0 of it that no driver can know, to keep a loop where it stands (the cure for mesh values NVIDIA's compiler loses). No other part of an address is let off.
    fn is_a_rest(&self, value: u32, id: u32) -> bool {
        self.uppers.contains(&value) && self.type_of.get(&id).is_some_and(|ty| self.words32.contains(ty)) && matches!(self.def(id), Some((op::SHIFT_RIGHT_LOGICAL, &[_, by])) if self.literal(by).is_some_and(|by| by >= 16))
    }

    /// Follows the address that `seeds` are, or are the halves of, to every pointer into memory made of it. `Err` where it goes where nobody can follow.
    fn follow(&self, seeds: &[u32]) -> Result<Followed, String> {
        let mut open = seeds.to_vec();
        let mut out = Followed { parts: seeds.iter().copied().collect(), pointers: Vec::new() };
        while let Some(value) = open.pop() {
            if let Some(opcode) = self.foreign.get(&value) {
                return Err(format!("%{value}, part of an address the host gave, goes into opcode {opcode}, which nobody follows"));
            }
            if self.leaves.contains(&value) {
                return Err(format!("%{value}, part of an address the host gave, is stored, returned or handed on"));
            }
            for &user in self.users.get(&value).into_iter().flatten() {
                let (opcode, _) = self.defs[&user];
                match opcode {
                    op::SHIFT_RIGHT_LOGICAL if self.is_a_rest(value, user) => {}
                    op::CONVERT_U_TO_PTR | op::BITCAST if self.class(user) == Some(PHYSICAL_STORAGE_BUFFER) => out.pointers.push(user),
                    op::VECTOR_SHUFFLE | op::COMPOSITE_CONSTRUCT | op::COMPOSITE_EXTRACT | op::COPY_OBJECT | op::U_CONVERT | op::BITCAST | op::I_ADD | op::I_ADD_CARRY | op::SELECT | op::SHIFT_RIGHT_LOGICAL | op::SHIFT_LEFT_LOGICAL
                    | op::BITWISE_OR | op::BITWISE_AND | op::PHI => {
                        if out.parts.insert(user) {
                            open.push(user);
                        }
                    }
                    _ if op::TESTS.iter().any(|tests| tests.contains(&opcode)) => {}
                    _ => return Err(format!("%{value}, part of an address the host gave, goes into opcode {opcode} as %{user}")),
                }
            }
        }
        out.pointers.sort_unstable();
        out.pointers.dedup();
        Ok(out)
    }

    /// Everything that reads through `pointer`, and the pointers it leads on to: only steps into the one value at it are known.
    fn loads(&self, pointer: u32) -> Result<Vec<u32>, String> {
        let mut out = Vec::new();
        let mut open = vec![pointer];
        while let Some(pointer) = open.pop() {
            if let Some(opcode) = self.foreign.get(&pointer) {
                return Err(format!("pointer %{pointer} goes into opcode {opcode}, which nobody follows"));
            }
            for &user in self.users.get(&pointer).into_iter().flatten() {
                match self.defs[&user] {
                    (op::LOAD, _) => out.push(user),
                    (op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, &[base, ref steps @ ..]) if base == pointer && steps.iter().all(|&step| self.literal(step) == Some(0)) => open.push(user),
                    (op::COPY_OBJECT, _) => open.push(user),
                    (opcode, _) => return Err(format!("pointer %{pointer} goes into opcode {opcode} as %{user}")),
                }
            }
        }
        Ok(out)
    }

    /// The parts of the address `id`: a loaded one, which `of` follows, and what is added to it. `None` where it may come more than one way, or by a step that is not known.
    fn sum(&self, mut id: u32, of: &Followed) -> Option<Sum> {
        let mut sum = Sum::default();
        // A chain of definitions without a phi has no way back.
        loop {
            match self.def(id)? {
                (op::LOAD, _) => return Some(sum),
                (op::BITCAST | op::U_CONVERT | op::COPY_OBJECT, &[from]) => id = from,
                (op::COMPOSITE_CONSTRUCT, &[low, high]) => return (self.is_load(low) && (self.is_load(high) || self.literal(high) == Some(0))).then_some(sum),
                (op::BITWISE_OR, &[a, b]) => {
                    let half = |id: u32| match self.def(id) {
                        Some((op::U_CONVERT, &[word])) => self.is_load(word),
                        Some((op::SHIFT_LEFT_LOGICAL, &[wide, by])) => self.literal(by) == Some(32) && matches!(self.def(wide), Some((op::U_CONVERT, &[word])) if self.is_load(word)),
                        _ => false,
                    };
                    return (half(a) && half(b)).then_some(sum);
                }
                (op::I_ADD, &[a, b]) => {
                    let (base, added) = match [a, b].map(|id| of.parts.contains(&id)) {
                        [true, false] => (a, b),
                        [false, true] => (b, a),
                        _ => return None,
                    };
                    match self.literal(added) {
                        Some(bytes) => sum.literal = sum.literal.checked_add(bytes)?,
                        None => sum.values.push(added),
                    }
                    id = base;
                }
                _ => return None,
            }
        }
    }

    fn is_load(&self, id: u32) -> bool {
        matches!(self.def(id), Some((op::LOAD, _)))
    }

    /// The words at which the host block's address lies in push data, as they are loaded; and which of them are its upper half.
    fn block_words(&self) -> Result<(Vec<u32>, HashSet<u32>), String> {
        let (mut words, mut uppers) = (Vec::new(), HashSet::new());
        for (&id, &(opcode, operands)) in &self.defs {
            let (op::LOAD, &[pointer, ..]) = (opcode, operands) else { continue };
            if self.class(pointer) != Some(PUSH_CONSTANT) {
                continue;
            }
            let word = match self.def(pointer) {
                Some((op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, &[_, _, word])) => self.literal(word),
                _ => None,
            };
            let Some(word) = word else { return Err(format!("%{id} reads push data at a word it computes")) };
            if (u64::from(HOST_BLOCK_AT)..u64::from(HOST_BLOCK_AT) + 2).contains(&word) {
                words.push(id);
                if word != u64::from(HOST_BLOCK_AT) {
                    uppers.insert(id);
                }
            }
        }
        Ok((words, uppers))
    }
}

/// The places of the view heap that the module `words` reads; `Err` if it reads the heap at one that cannot be named.
pub(super) fn find(words: &[u32]) -> Result<Places, String> {
    let mut m = Module::parse(words)?;
    let (seeds, uppers) = m.block_words()?;
    m.uppers = uppers;
    let block = m.follow(&seeds)?;
    let mut heap = Vec::new();
    for &pointer in &block.pointers {
        let (_, operands) = m.defs[&pointer];
        let at = m.sum(operands[0], &block).filter(|sum| sum.values.is_empty()).ok_or_else(|| format!("pointer %{pointer} reads the host block at a byte it computes"))?.literal;
        if (u64::from(host_block::VIEW_HEAP)..u64::from(host_block::VIEW_HEAP) + 8).contains(&at) {
            heap.extend(m.loads(pointer)?);
        }
    }
    let heap = m.follow(&heap)?;
    let mut places = Places::default();
    for &pointer in &heap.pointers {
        let (_, operands) = m.defs[&pointer];
        let unnamed = || format!("pointer %{pointer} reads the view heap at a place that cannot be named");
        let sum = m.sum(operands[0], &heap).ok_or_else(unnamed)?;
        m.loads(pointer)?;
        match sum.values[..] {
            [] => places.literal.push(u32::try_from(sum.literal / VIEW_BYTES).map_err(|_| unnamed())?),
            [picked] if sum.literal < VIEW_BYTES => {
                let place = pick(|id| m.def(id), picked).ok_or_else(unnamed)?;
                places.picked.push((m.ends[&place], place));
            }
            _ => return Err(unnamed()),
        }
    }
    // The guard has no other use: one that no read was found behind is a read this did not see.
    for (&id, &(opcode, operands)) in &m.defs {
        let guards = opcode == op::SELECT && operands.get(2).is_some_and(|&no| m.literal(no) == Some(NULL_PLACE.into()));
        if guards && places.picked.iter().all(|&(_, place)| place != id) {
            return Err(format!("%{id} is a guarded place, and no read of the view heap was found behind it"));
        }
    }
    places.literal.sort_unstable();
    places.literal.dedup();
    places.picked.sort_unstable();
    places.picked.dedup();
    Ok(places)
}

/// Whether the module `words`, on records, reads the title's view heap; `Err` as [`find`].
pub(crate) fn reads_view_heap(words: &[u32]) -> Result<bool, String> {
    find(words).map(|places| !places.literal.is_empty() || !places.picked.is_empty())
}

#[cfg(test)]
#[path = "touched_places_tests.rs"]
mod tests;
