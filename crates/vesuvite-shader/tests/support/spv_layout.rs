//! Where a translated test program stores: push data and the output's record are laid by the push plan, and the address of every store is worked out from them.
use super::{INPUT_SLOT, INPUTS, SpvModule, TABLE_SLOT, input_root, spv_operands};
use vesuvite_gpu_abi::push_plan::{HOST_BLOCK_AT, Kind, QUAD_MASK_AT, StagePlan};
use vesuvite_gpu_abi::view_record::{START_SHIFT, TAG, TAG_BYTE, VIEW_BYTES, VIEW_WORDS, WORD_SHAPE, WORD_SLOT, WORD_TAG};
use vesuvite_shader::emit_spirv::types::{BIND_STORAGE_BUFFER, SET_BINDLESS, dec, op, storage};
use std::collections::{BTreeMap, HashMap, HashSet};

/// The output's record: a view in the middle of a storage descriptor, of records of three dwords.
const SLOT: u32 = 0x123;
const START: u32 = 4;
const STRIDE: u32 = 12;
const TABLE: u32 = 0x2000_0000;
const HOST_BLOCK: u64 = 0x1_4000_0000;

/// `constant` and so many times each of `parts`, values nobody lays: the inputs, and what a program works out of them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Sum {
    constant: u64,
    parts: BTreeMap<u32, u64>,
}

impl Sum {
    fn of(constant: u64) -> Self {
        Self { constant, parts: BTreeMap::new() }
    }

    fn literal(&self) -> Option<u64> {
        self.parts.is_empty().then_some(self.constant)
    }

    fn times(&self, by: u64) -> Self {
        Self { constant: self.constant.wrapping_mul(by), parts: self.parts.iter().map(|(&id, &n)| (id, n.wrapping_mul(by))).collect() }
    }

    fn plus(mut self, other: &Self) -> Self {
        self.constant = self.constant.wrapping_add(other.constant);
        for (&id, &n) in &other.parts {
            *self.parts.entry(id).or_default() += n;
        }
        self
    }

    /// Whole `by`s of it, if that is what it is made of.
    fn over(&self, by: u64) -> Option<Self> {
        let whole = |n: &u64| n.is_multiple_of(by);
        (whole(&self.constant) && self.parts.values().all(whole))
            .then(|| Self { constant: self.constant / by, parts: self.parts.iter().map(|(&id, &n)| (id, n / by)).collect() })
    }
}

struct Laid<'a> {
    /// Opcode and operands behind the result.
    defs: HashMap<u32, (u16, &'a [u32])>,
    storage: HashMap<u32, u32>,
    push: HashMap<u32, u32>,
    record: [u32; VIEW_WORDS],
    known: HashMap<u32, Sum>,
}

const FOLLOWED: [u16; 16] = [
    op::CONSTANT,
    op::ACCESS_CHAIN,
    op::LOAD,
    op::CONVERT_U_TO_PTR,
    op::COPY_OBJECT,
    op::BITCAST,
    op::U_CONVERT,
    op::COMPOSITE_CONSTRUCT,
    op::I_ADD,
    op::I_MUL,
    op::SHIFT_LEFT_LOGICAL,
    op::SHIFT_RIGHT_LOGICAL,
    op::BITWISE_AND,
    op::BITWISE_OR,
    op::SELECT,
    op::PHI,
];

impl<'a> Laid<'a> {
    fn new(words: &'a [u32], plan: &StagePlan) -> Result<Self, String> {
        let output = plan.place(TABLE_SLOT, 0, Kind::Slot).ok_or("the plan pushes no slot of the output")?;
        let table = plan.root(TABLE_SLOT).ok_or("the plan has no table")?.at;
        let slot_word = SLOT | START << START_SHIFT;
        // Word k of a root or a plan word nobody asked for keeps a number of its own, which names no slot of the output.
        let mut push: HashMap<u32, u32> = HashMap::new();
        for root in &plan.roots {
            push.extend((root.at..root.at + root.kind.words()).map(|at| (at.into(), 0x7000_0000 | u32::from(at))));
        }
        for word in plan.words.iter().filter(|w| w.what.kind().words() != 0) {
            push.extend((word.at..word.at + word.what.kind().words()).map(|at| (at.into(), 0x7000_0000 | u32::from(at))));
        }
        push.insert(output.into(), slot_word);
        push.insert(table.into(), TABLE);
        push.insert(HOST_BLOCK_AT.into(), HOST_BLOCK as u32);
        push.insert(u32::from(HOST_BLOCK_AT) + 1, (HOST_BLOCK >> 32) as u32);
        push.insert(QUAD_MASK_AT.into(), 0);
        let mut record = [0; VIEW_WORDS];
        (record[WORD_SHAPE], record[WORD_SLOT], record[WORD_TAG]) = (STRIDE | TAG_BYTE, slot_word, TAG);

        let defs = FOLLOWED.iter().flat_map(|&opcode| spv_operands(words, opcode).map(move |w| (w[1], (opcode, &w[2..])))).collect();
        let storage = spv_operands(words, op::VARIABLE).map(|w| (w[1], w[2])).collect();
        Ok(Self { defs, storage, push, record, known: HashMap::new() })
    }

    /// The word of push data the pointer `ptr` shows; an error for one the plan does not name.
    fn pushed(&mut self, ptr: u32) -> Result<Option<u32>, String> {
        let Some(&(op::ACCESS_CHAIN, chain)) = self.defs.get(&ptr) else { return Ok(None) };
        if self.storage.get(&chain[0]) != Some(&storage::PUSH_CONSTANT) {
            return Ok(None);
        }
        let at = chain.get(2).and_then(|&index| self.value(index).ok()?.literal()).ok_or_else(|| format!("%{ptr}: a word of push data nobody can name"))?;
        let at = u32::try_from(at).map_err(|_| "a far word of push data")?;
        if self.push.contains_key(&at) { Ok(Some(at)) } else { Err(format!("push word {at} is not in the plan")) }
    }

    /// A word of the output's record, read at an address.
    fn in_record(&mut self, ptr: u32) -> Result<Option<u32>, String> {
        let mut at = ptr;
        while let Some(&(op::ACCESS_CHAIN, chain)) = self.defs.get(&at) {
            for &index in &chain[1..] {
                if self.value(index)?.literal() != Some(0) {
                    return Ok(None);
                }
            }
            at = chain[0];
        }
        let Some(&(op::CONVERT_U_TO_PTR, address)) = self.defs.get(&at) else { return Ok(None) };
        let byte = self.value(address[0])?.literal().and_then(|a| a.checked_sub(TABLE.into()));
        Ok(byte.filter(|&byte| byte < VIEW_BYTES && byte.is_multiple_of(4)).map(|byte| self.record[byte as usize / 4]))
    }

    /// The value `id`; one that is not followed is a part of its own.
    fn value(&mut self, id: u32) -> Result<Sum, String> {
        if let Some(known) = self.known.get(&id) {
            return Ok(known.clone());
        }
        let itself = Sum { constant: 0, parts: BTreeMap::from([(id, 1)]) };
        // A loop's value comes back to itself.
        self.known.insert(id, itself.clone());
        let Some(&(opcode, w)) = self.defs.get(&id) else { return Ok(itself) };
        let made = match opcode {
            op::CONSTANT => Some(Sum::of(w.iter().rev().fold(0, |n, &half| n << 32 | u64::from(half)))),
            op::COPY_OBJECT | op::BITCAST | op::U_CONVERT => Some(self.value(w[0])?),
            op::COMPOSITE_CONSTRUCT if w.len() == 2 => match (self.value(w[0])?.literal(), self.value(w[1])?.literal()) {
                (Some(low), Some(high)) if low >> 32 == 0 && high >> 32 == 0 => Some(Sum::of(high << 32 | low)),
                _ => None,
            },
            op::LOAD => match self.pushed(w[0])? {
                Some(at) => self.input(at).or_else(|| Some(Sum::of(self.push[&at].into()))),
                None => self.in_record(w[0])?.map(|word| Sum::of(word.into())),
            },
            op::SELECT | op::PHI => {
                let arms: Vec<u32> = if opcode == op::SELECT { w[1..3].to_vec() } else { w.chunks_exact(2).map(|arm| arm[0]).collect() };
                let first = self.value(arms[0])?;
                let mut same = true;
                for &arm in &arms[1..] {
                    same &= self.value(arm)? == first;
                }
                same.then_some(first)
            }
            op::I_ADD | op::I_MUL | op::SHIFT_LEFT_LOGICAL | op::SHIFT_RIGHT_LOGICAL | op::BITWISE_AND | op::BITWISE_OR => {
                let (a, b) = (self.value(w[0])?, self.value(w[1])?);
                match (opcode, a.literal(), b.literal()) {
                    (op::I_ADD, ..) => Some(a.plus(&b)),
                    (op::I_MUL, _, Some(by)) => Some(a.times(by)),
                    (op::I_MUL, Some(by), _) => Some(b.times(by)),
                    (op::SHIFT_LEFT_LOGICAL, _, Some(by)) if by < 32 => Some(a.times(1 << by)),
                    (op::SHIFT_RIGHT_LOGICAL, Some(a), Some(by)) if by < 64 => Some(Sum::of(a >> by)),
                    (op::SHIFT_RIGHT_LOGICAL, _, Some(by)) if by < 32 => a.over(1 << by),
                    (op::BITWISE_AND, Some(a), Some(b)) => Some(Sum::of(a & b)),
                    (op::BITWISE_AND, _, Some(0xFFFF_FFFC)) => a.over(4).map(|_| a),
                    (op::BITWISE_AND, Some(0xFFFF_FFFC), _) => b.over(4).map(|_| b),
                    (op::BITWISE_OR, Some(a), Some(b)) => Some(Sum::of(a | b)),
                    _ => None,
                }
            }
            _ => None,
        };
        let made = made.unwrap_or(itself);
        self.known.insert(id, made.clone());
        Ok(made)
    }

    /// Input `k` is a part by a name of its own, whichever load reads it.
    fn input(&self, at: u32) -> Option<Sum> {
        let input = (0..u32::from(INPUTS)).find(|&k| input_root().word(k).map(u32::from) == Some(at))?;
        Some(Sum { constant: 0, parts: BTreeMap::from([(input_part(input), 1)]) })
    }
}

/// No id of a module.
fn input_part(k: u32) -> u32 {
    u32::MAX - k
}

/// Lays push data, the host block's address and entry 0 of the table as the output, by `plan`. An error is: a read of a word of push data the plan does not name; a
/// store to any other memory of the card, by binding, slot or byte; and a result that is not what the store into the output writes. The output is indexed by the
/// first input, or by what a program put in its place.
pub(crate) fn check_layout(words: &[u32], plan: &StagePlan) -> Result<(), String> {
    if plan.root(INPUT_SLOT) != Some(&input_root()) {
        return Err(format!("the plan has its inputs at {:?}", plan.root(INPUT_SLOT)));
    }
    let mut laid = Laid::new(words, plan)?;
    for load in spv_operands(words, op::LOAD) {
        laid.pushed(load[2])?;
    }
    let decorated = |id: u32, decoration: u32| spv_operands(words, op::DECORATE).find(|w| w[0] == id && w[1] == decoration).and_then(|w| w.get(2).copied());
    let mut written = HashSet::new();
    for store in spv_operands(words, op::STORE) {
        let ptr = store[0];
        let (base, path) = match laid.defs.get(&ptr) {
            Some(&(op::ACCESS_CHAIN, chain)) => (chain[0], &chain[1..]),
            _ => (ptr, &[][..]),
        };
        if matches!(laid.storage.get(&base), Some(&(storage::FUNCTION | storage::PRIVATE | storage::WORKGROUP))) {
            continue;
        }
        if laid.storage.get(&base) != Some(&storage::STORAGE_BUFFER) {
            return Err(format!("the store through %{ptr} is not into a storage buffer"));
        }
        let view = (decorated(base, dec::DESCRIPTOR_SET), decorated(base, dec::BINDING));
        if view != (Some(SET_BINDLESS), Some(BIND_STORAGE_BUFFER)) {
            return Err(format!("the store through %{ptr} is into set and binding {view:?}"));
        }
        let &[slot, member, dword] = path else { return Err(format!("the store through %{ptr} has the path {path:?}")) };
        let slot = laid.value(slot)?;
        if slot != Sum::of(SLOT.into()) || laid.value(member)? != Sum::of(0) {
            return Err(format!("the store through %{ptr} is into slot {slot:?}, not the planned output's"));
        }
        let dword = laid.value(dword)?;
        let index = match dword.parts.iter().collect::<Vec<_>>()[..] {
            [(&index, &by)] if by == u64::from(STRIDE / 4) && dword.constant == u64::from(START / 4) => Some(index),
            _ => None,
        };
        let another_input = |index: u32| (1..INPUTS.into()).any(|k| index == input_part(k));
        if index.is_none_or(another_input) {
            return Err(format!("the store through %{ptr} is at dword {dword:?}, not in the first input's record"));
        }
        written.insert(store[1]);
    }
    let result = SpvModule::parse(words)?.store_value()?;
    if written.contains(&result) { Ok(()) } else { Err(format!("%{result} is not what the output gets")) }
}
