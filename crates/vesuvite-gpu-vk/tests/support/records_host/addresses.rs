//! Where a module's raw addresses come from. On the card a wild one is a fault of the whole machine's driver, so a module goes there only if every pointer starts from push data or from a record.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use vesuvite_gpu_abi::interface::{NULL_PLACE, VIEW_HEAP_PLACES};
use vesuvite_gpu_abi::view_record::VIEW_BYTES;
use vesuvite_gpu_abi::push_plan::{HOST_BLOCK_AT, Kind, RootKind, StagePlan};
use vesuvite_gpu_vk::pipeline::touched_places;
use vesuvite_shader::emit_spirv::types::{SPIRV_MAGIC, builtin, dec, op, storage};

use super::memory::OPEN_END_BYTES;

/// What an address leads to. What is read there may be an address again only where the host wrote it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Shows {
    /// The title's bytes behind a root view: a read has no bound.
    RootView,
    /// The title's other bytes: constants, which the host gave as many bytes as the shader reads.
    Data,
    /// Records of a table or of the view heap.
    Records,
    /// The host block, which names the view heap.
    HostBlock,
}

/// What the two words of push data from `word` lead to, or the one word below 4 GiB.
fn pushed(plan: &StagePlan, word: u32) -> Option<Shows> {
    let is = |at: u8| word == u32::from(at);
    if is(HOST_BLOCK_AT) || is(HOST_BLOCK_AT + 1) {
        return Some(Shows::HostBlock);
    }
    if let Some(root) = plan.roots.iter().find(|r| is(r.at) || r.kind == RootKind::View && is(r.at + 1)) {
        return match root.kind {
            RootKind::Table => Some(Shows::Records),
            RootKind::View => Some(Shows::RootView),
            RootKind::Constants(_) => None,
        };
    }
    let own = |kind| matches!(kind, Kind::Constant | Kind::CardAddress);
    plan.words.iter().any(|w| own(w.what.kind()) && (is(w.at) || is(w.at + 1))).then_some(Shows::Data)
}

struct Module<'w> {
    plan: &'w StagePlan,
    /// Result id: opcode and operands behind the id.
    defs: HashMap<u32, (u16, &'w [u32])>,
    /// Pointer type: storage class.
    pointers: HashMap<u32, u32>,
    type_of: HashMap<u32, u32>,
    /// Integer types of 32 bits.
    words: HashSet<u32>,
    /// Vector types: how many components.
    vectors: HashMap<u32, u32>,
    /// Variable: the built-in it is.
    built_ins: HashMap<u32, u32>,
    /// Variable: what is stored in it.
    stored: HashMap<u32, Vec<u32>>,
    /// What branches and switches ask.
    conditions: Vec<u32>,
    /// The place every pick is taken to have, while an address is followed.
    pick: Option<u32>,
}

/// Opcodes that begin with two ids and make no value.
fn makes_nothing(opcode: u16) -> bool {
    matches!(opcode, op::STORE | op::RETURN_VALUE | op::DECORATE | op::MEMBER_DECORATE | op::ENTRY_POINT | op::EXECUTION_MODE)
}

impl<'w> Module<'w> {
    fn parse(words: &'w [u32], plan: &'w StagePlan) -> Result<Self, String> {
        if words.len() < 5 || words[0] != SPIRV_MAGIC {
            return Err("no SPIR-V".into());
        }
        let mut m = Self {
            plan,
            defs: HashMap::new(),
            pointers: HashMap::new(),
            type_of: HashMap::new(),
            words: HashSet::new(),
            vectors: HashMap::new(),
            built_ins: HashMap::new(),
            stored: HashMap::new(),
            conditions: Vec::new(),
            pick: None,
        };
        let mut at = 5;
        while at < words.len() {
            let (len, opcode) = ((words[at] >> 16) as usize, words[at] as u16);
            let o = words.get(at + 1..at + len).filter(|_| len != 0).ok_or_else(|| format!("broken instruction at word {at}"))?;
            match (opcode, o) {
                (op::TYPE_POINTER, &[id, class, _]) => {
                    m.pointers.insert(id, class);
                }
                (op::TYPE_INT, &[id, 32, _]) => {
                    m.words.insert(id);
                }
                (op::TYPE_VECTOR, &[id, _, count]) => {
                    m.vectors.insert(id, count);
                }
                (op::DECORATE, &[target, dec::BUILTIN, built_in]) => {
                    m.built_ins.insert(target, built_in);
                }
                (op::STORE, &[pointer, value, ..]) => m.stored.entry(m.variable(pointer)).or_default().push(value),
                (op::BRANCH_CONDITIONAL | op::SWITCH, &[asked, ..]) => m.conditions.push(asked),
                // The other types, names and strings: none of them is a value.
                (1..=14 | 19..=39, _) => {}
                (_, &[ty, id, ref rest @ ..]) if !makes_nothing(opcode) => {
                    m.defs.entry(id).or_insert((opcode, rest));
                    m.type_of.entry(id).or_insert(ty);
                }
                _ => {}
            }
            at += len;
        }
        Ok(m)
    }

    fn class(&self, id: u32) -> Option<u32> {
        self.pointers.get(self.type_of.get(&id)?).copied()
    }

    fn literal(&self, id: u32) -> Option<u32> {
        match self.defs.get(&id) {
            Some(&(op::CONSTANT, &[value])) => Some(value),
            Some(&(op::CONSTANT_NULL, _)) => Some(0),
            _ => None,
        }
    }

    fn is_word_mask(&self, id: u32) -> bool {
        matches!(self.defs.get(&id), Some(&(op::CONSTANT, &[low, u32::MAX])) if low == !3)
    }

    /// What the address `id` leads to: the least of all ways it may come. A value met again while it is asked about adds no way of its own.
    fn address(&self, id: u32, asked: &mut HashSet<u32>) -> Result<Shows, String> {
        if !asked.insert(id) {
            return Ok(Shows::HostBlock);
        }
        let (opcode, o) = *self.defs.get(&id).ok_or_else(|| format!("%{id} is made by nothing"))?;
        // Both halves have to be ones of an address.
        if let Some((low, high)) = self.halves(id) {
            return self.least([low, high], asked);
        }
        match (opcode, o) {
            (op::LOAD, &[pointer, ..]) => self.loaded(pointer),
            (op::I_ADD | op::I_ADD_CARRY | op::BITWISE_OR, &[a, b]) => {
                // Asked apart: what was met on the way to a refusal is no answer.
                let mut tried = asked.clone();
                match self.address(a, &mut tried) {
                    Ok(shows) => {
                        *asked = tried;
                        Ok(shows)
                    }
                    Err(_) => self.address(b, asked),
                }
            }
            (op::BITCAST | op::U_CONVERT | op::COPY_OBJECT | op::SHIFT_LEFT_LOGICAL | op::COMPOSITE_EXTRACT, &[from, ..]) => self.address(from, asked),
            // Rounded down to its word, as a load of a byte or a half does; any other mask could lead anywhere.
            (op::BITWISE_AND, &[a, b]) if self.is_word_mask(b) => self.address(a, asked),
            (op::BITWISE_AND, &[a, b]) if self.is_word_mask(a) => self.address(b, asked),
            // Low and high half; the high half of an address below 4 GiB is a literal 0.
            (op::COMPOSITE_CONSTRUCT, &[low, high]) => self.least([low, high].into_iter().filter(|&half| half == low || self.literal(half) != Some(0)), asked),
            (op::SELECT, &[_, yes, no]) => self.least([yes, no], asked),
            (op::PHI, pairs) => self.least(pairs.iter().step_by(2).copied(), asked),
            _ => Err(format!("%{id} is made by opcode {opcode}")),
        }
    }

    fn least(&self, values: impl IntoIterator<Item = u32>, asked: &mut HashSet<u32>) -> Result<Shows, String> {
        values.into_iter().try_fold(Shows::HostBlock, |least, value| Ok(least.min(self.address(value, asked)?)))
    }

    fn loaded(&self, pointer: u32) -> Result<Shows, String> {
        match self.class(pointer) {
            Some(storage::PUSH_CONSTANT) => match self.defs.get(&pointer) {
                Some(&(op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, &[_, _, word])) => {
                    let word = self.literal(word).ok_or_else(|| format!("%{pointer} chooses push data by a computed index"))?;
                    pushed(self.plan, word).ok_or_else(|| format!("push word {word} is no address"))
                }
                _ => Err(format!("%{pointer} is no word of push data")),
            },
            Some(storage::PHYSICAL_STORAGE_BUFFER) => match self.pointer(pointer)? {
                Shows::HostBlock => Ok(Shows::Records),
                Shows::Records => Ok(Shows::Data),
                Shows::Data | Shows::RootView => Err(format!("%{pointer} shows the title's data")),
            },
            class => Err(format!("%{pointer} lies in storage class {class:?}")),
        }
    }

    /// What a raw pointer leads to.
    fn pointer(&self, id: u32) -> Result<Shows, String> {
        let (opcode, o) = *self.defs.get(&id).ok_or_else(|| format!("%{id} is made by nothing"))?;
        match (opcode, o) {
            (op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | op::COPY_OBJECT, &[base, ..]) => self.pointer(base),
            (op::CONVERT_U_TO_PTR | op::BITCAST, &[address]) => self.address(address, &mut HashSet::new()),
            _ => Err(format!("%{id} is a pointer made by opcode {opcode}")),
        }
    }
}

/// How many raw pointers the module makes, each from push data, the host block or a record; else the first that is not.
pub fn check(words: &[u32], plan: &StagePlan) -> Result<usize, String> {
    let m = Module::parse(words, plan)?;
    let mut raw: Vec<u32> = m.defs.keys().copied().filter(|&id| m.class(id) == Some(storage::PHYSICAL_STORAGE_BUFFER)).collect();
    raw.sort_unstable();
    for &id in &raw {
        m.pointer(id).map_err(|e| format!("pointer %{id} is not from push data or a record: {e}"))?;
    }
    Ok(raw.len())
}

/// What is added to an address on one way it may come: literal bytes, and the values that are none.
#[derive(Clone, Debug, Default)]
struct Offset {
    literal: u64,
    values: Vec<u32>,
}

/// What a module's literal places are read from: a word of push data, and bytes at a card address where there are any.
pub trait Known {
    fn push(&self, word: u32) -> Option<u32>;
    fn dword(&self, at: u64) -> Option<u32>;
}

/// The reads by address whose place is not known from the module and the push plan alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Computed {
    /// Their pointers.
    pub reads: Vec<u32>,
    /// Why one lane alone cannot know such a place, or whether such a read runs.
    pub unknown: Option<String>,
}

impl Module<'_> {
    /// The variable a pointer leads into.
    fn variable(&self, mut pointer: u32) -> u32 {
        while let Some(&(op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, &[base, ..])) = self.defs.get(&pointer) {
            pointer = base;
        }
        pointer
    }

    fn literal64(&self, id: u32) -> Option<u64> {
        match *self.defs.get(&id)? {
            (op::CONSTANT, &[low, high]) => Some(u64::from(low) | u64::from(high) << 32),
            (op::U_CONVERT, &[from]) => self.literal(from).map(u64::from),
            // The HLSL compiler writes every shift of 64 bits so.
            (op::BITWISE_AND, &[a, b]) if [a, b].iter().all(|x| matches!(self.defs.get(x), Some(&(op::CONSTANT, _)))) => Some(self.literal64(a)? & self.literal64(b)?),
            _ => self.literal(id).map(u64::from),
        }
    }

    /// The low and the high half of an address put together as `low | high << 32`.
    fn halves(&self, id: u32) -> Option<(u32, u32)> {
        let widened = |id: u32| match *self.defs.get(&id)? {
            (op::U_CONVERT, &[word]) => self.type_of.get(&word).is_some_and(|ty| self.words.contains(ty)).then_some(word),
            _ => None,
        };
        let raised = |id: u32| match *self.defs.get(&id)? {
            (op::SHIFT_LEFT_LOGICAL, &[word, by]) if self.literal64(by) == Some(32) => widened(word),
            _ => None,
        };
        let Some(&(op::BITWISE_OR, &[a, b])) = self.defs.get(&id) else { return None };
        widened(a).zip(raised(b)).or_else(|| widened(b).zip(raised(a)))
    }

    /// Every way the address `id` may come, with what each adds. `asked` ends a value that walks on in a loop, whose steps then count as a value.
    fn offsets(&self, id: u32, so_far: Offset, asked: &[u32], out: &mut Vec<Offset>) {
        let step = |mut so_far: Offset, by: u32| {
            match self.literal64(by) {
                Some(bytes) => so_far.literal = so_far.literal.saturating_add(bytes),
                None => so_far.values.push(by),
            }
            so_far
        };
        if asked.contains(&id) {
            out.push(Offset { values: [so_far.values, vec![id]].concat(), ..so_far });
            return;
        }
        let asked = [asked, &[id]].concat();
        match self.defs.get(&id) {
            Some(&(op::I_ADD, &[a, b])) => match self.address(a, &mut HashSet::new()) {
                Ok(_) => self.offsets(a, step(so_far, b), &asked, out),
                Err(_) => self.offsets(b, step(so_far, a), &asked, out),
            },
            Some(&(op::BITWISE_AND, &[a, b])) => self.offsets(if self.is_word_mask(b) { a } else { b }, so_far, &asked, out),
            Some(&(op::COPY_OBJECT, &[from])) => self.offsets(from, so_far, &asked, out),
            Some(&(op::SELECT, &[_, yes, no])) => {
                self.offsets(yes, so_far.clone(), &asked, out);
                self.offsets(no, so_far, &asked, out);
            }
            Some(&(op::PHI, pairs)) => pairs.iter().step_by(2).for_each(|&value| self.offsets(value, so_far.clone(), &asked, out)),
            _ if self.is_base(id) => out.push(so_far),
            // Whatever is not known to be an address as the host gave it counts as computed.
            _ => out.push(Offset { values: [so_far.values, vec![id]].concat(), ..so_far }),
        }
    }

    /// Whether `id` is an address as it was loaded: whole, or put together of loaded halves.
    fn is_base(&self, id: u32) -> bool {
        let loaded = |half: u32| matches!(self.defs.get(&half), Some(&(op::LOAD, _)));
        if let Some((low, high)) = self.halves(id) {
            return loaded(low) && loaded(high);
        }
        match self.defs.get(&id) {
            Some(&(op::LOAD, _)) => true,
            Some(&(op::BITCAST | op::U_CONVERT, &[from])) => self.is_base(from),
            Some(&(op::COMPOSITE_CONSTRUCT, &[low, high])) => loaded(low) && (loaded(high) || self.literal(high) == Some(0)),
            _ => false,
        }
    }

    /// The number `id`, where push data, records and literals alone make it. `Err`: a step reads where there is no memory.
    fn number(&self, id: u32, known: &dyn Known) -> Result<Option<u64>, String> {
        let Some(&(opcode, o)) = self.defs.get(&id) else { return Ok(None) };
        if let Some(place) = self.pick.filter(|_| self.is_clamped_pick(id)) {
            return Ok(Some(u64::from(place) * VIEW_BYTES));
        }
        let of = |id| self.number(id, known);
        if let Some((low, high)) = self.halves(id) {
            return Ok(of(low)?.zip(of(high)?).map(|(low, high)| low | high << 32));
        }
        Ok(match (opcode, o) {
            (op::CONSTANT | op::CONSTANT_NULL, _) => self.literal64(id),
            (op::LOAD, &[pointer, ..]) => match self.class(pointer) {
                Some(storage::PUSH_CONSTANT) => match self.defs.get(&pointer) {
                    Some(&(op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, &[_, _, word])) => self.literal(word).and_then(|word| known.push(word)).map(u64::from),
                    _ => None,
                },
                Some(storage::PHYSICAL_STORAGE_BUFFER) => match self.pointed(pointer, known)? {
                    Some(at) => Some(known.dword(at).map(u64::from).ok_or_else(|| format!("%{id} reads an address at {at:#x}, where the replay has no memory"))?),
                    None => None,
                },
                _ => None,
            },
            (op::BITCAST | op::U_CONVERT | op::COPY_OBJECT, &[from]) => of(from)?,
            (op::COMPOSITE_CONSTRUCT, &[low, high]) => of(low)?.zip(of(high)?).map(|(low, high)| low | high << 32),
            (op::I_ADD, &[a, b]) => {
                let word = self.type_of.get(&id).is_some_and(|ty| self.words.contains(ty));
                of(a)?.zip(of(b)?).map(|(a, b)| a.wrapping_add(b) & if word { u64::from(u32::MAX) } else { u64::MAX })
            }
            // The sum of two halves, or its carry.
            (op::COMPOSITE_EXTRACT, &[from, part @ (0 | 1)]) => match self.defs.get(&from) {
                Some(&(op::I_ADD_CARRY, &[a, b])) => of(a)?.zip(of(b)?).map(|(a, b)| (a + b) >> (32 * part) & u64::from(u32::MAX)),
                Some(&(op::COMPOSITE_CONSTRUCT, halves)) => of(halves[part as usize])?,
                _ => None,
            },
            (op::BITWISE_AND, &[a, b]) => of(a)?.zip(of(b)?).map(|(a, b)| a & b),
            _ => None,
        })
    }

    /// Where a raw pointer leads, if it is known. A step into what it shows must be the first one, as in a block of one value.
    fn pointed(&self, pointer: u32, known: &dyn Known) -> Result<Option<u64>, String> {
        match self.defs.get(&pointer) {
            Some(&(op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, &[base, ref steps @ ..])) if steps.iter().all(|&step| self.literal(step) == Some(0)) => self.pointed(base, known),
            Some(&(op::COPY_OBJECT, &[from])) => self.pointed(from, known),
            Some(&(op::CONVERT_U_TO_PTR | op::BITCAST, &[address])) => self.number(address, known),
            _ => Ok(None),
        }
    }

    /// Whether `id` is the place of a pick, in bytes, behind the check that sends every place outside the heap to the null record.
    fn is_clamped_pick(&self, id: u32) -> bool {
        touched_places::pick(|id| self.defs.get(&id).copied(), id).is_some()
    }

    /// Everything `from` is made of. An operand that is a number and no id only makes it more.
    fn made_of(&self, from: impl IntoIterator<Item = u32>) -> HashSet<u32> {
        let mut found = HashSet::new();
        let mut open: Vec<u32> = from.into_iter().collect();
        while let Some(id) = open.pop() {
            if !self.defs.contains_key(&id) || !found.insert(id) {
                continue;
            }
            let (opcode, o) = self.defs[&id];
            open.extend(o);
            if opcode == op::LOAD {
                open.extend(self.stored.get(&self.variable(o[0])).into_iter().flatten());
            }
        }
        found
    }

    /// Why one lane alone does not know the value `id`, itself and not what it is made of. `writes`: the work writes memory that it may read again.
    fn not_known(&self, id: u32, writes: bool) -> Option<&'static str> {
        let (opcode, o) = self.defs[&id];
        match opcode {
            op::IMAGE_SAMPLE_IMPLICIT_LOD..=op::IMAGE_READ | op::IMAGE_QUERY_FORMAT..=op::IMAGE_QUERY_SAMPLES => Some("an image"),
            op::DPDX..=op::FWIDTH_COARSE => Some("a derivative"),
            op::ATOMIC_LOAD..=op::ATOMIC_XOR | op::ATOMIC_F_MIN_EXT | op::ATOMIC_F_MAX_EXT | op::ATOMIC_F_ADD_EXT => Some("an atomic"),
            op::FUNCTION_CALL | op::FUNCTION_PARAMETER => Some("a function of the module"),
            op::GROUP_NON_UNIFORM_ELECT..=op::GROUP_NON_UNIFORM_QUAD_SWAP => {
                let alike = self.made_of(o.iter().copied()).iter().all(|&of| !self.differs_by_lane(of));
                let of_a_value = matches!(opcode, op::GROUP_NON_UNIFORM_BROADCAST | op::GROUP_NON_UNIFORM_BROADCAST_FIRST | op::GROUP_NON_UNIFORM_ALL..=op::GROUP_NON_UNIFORM_ALL_EQUAL);
                (!(alike && of_a_value)).then_some("another lane")
            }
            op::LOAD => match self.class(o[0]) {
                Some(storage::WORKGROUP) => Some("shared memory"),
                Some(storage::STORAGE_BUFFER | storage::PHYSICAL_STORAGE_BUFFER) if writes => Some("memory the work may have written"),
                Some(storage::INPUT) if !self.built_ins.contains_key(&self.variable(o[0])) => Some("an input from the stage before"),
                _ => None,
            },
            _ => None,
        }
    }

    fn differs_by_lane(&self, id: u32) -> bool {
        const ALIKE: [u32; 7] =
            [builtin::WORKGROUP_ID, builtin::NUM_WORKGROUPS, builtin::DRAW_INDEX, builtin::SUBGROUP_SIZE, builtin::SUBGROUP_ID, builtin::NUM_SUBGROUPS, builtin::BASE_VERTEX];
        let input = matches!(self.defs[&id], (op::LOAD, &[pointer, ..]) if self.class(pointer) == Some(storage::INPUT) && !self.built_ins.get(&self.variable(pointer)).is_some_and(|b| ALIKE.contains(b)));
        input || !matches!(self.defs[&id].0, op::GROUP_NON_UNIFORM_ELECT..=op::GROUP_NON_UNIFORM_QUAD_SWAP) && self.not_known(id, true).is_some()
    }
}

/// Every raw pointer of the module, with the places where push data, records and literals alone lead it, none if they do not; a pick with the ends of what it can be, the heap's first and last place and the null record. Read whatever branch the call takes, since such loads go to the entry. `Err`: one of the steps to it reads outside memory.
pub fn literal_places(words: &[u32], plan: &StagePlan, known: &dyn Known) -> Result<Vec<(u32, Vec<u64>)>, String> {
    let mut m = Module::parse(words, plan)?;
    let mut places = Vec::new();
    let mut pointers: Vec<u32> = m.defs.iter().filter(|(_, d)| matches!(d.0, op::CONVERT_U_TO_PTR | op::BITCAST)).map(|(&id, _)| id).collect();
    pointers.retain(|&id| m.class(id) == Some(storage::PHYSICAL_STORAGE_BUFFER));
    pointers.sort_unstable();
    for id in pointers {
        m.pick = None;
        let mut at: Vec<u64> = m.pointed(id, known)?.into_iter().collect();
        if at.is_empty() {
            for place in [0, VIEW_HEAP_PLACES - 1, NULL_PLACE] {
                m.pick = Some(place);
                at.extend(m.pointed(id, known)?);
            }
        }
        places.push((id, at));
    }
    Ok(places)
}

/// What a module loads of the records of tables, through the addresses push data has of them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TableReads {
    /// By root slot and entry, a bit for each of the 8 words of the record.
    pub words: BTreeMap<(u8, u32), u8>,
    /// Pointers of loads from a table at a place that is not literal.
    pub computed: Vec<u32>,
}

/// Each table at an address of its own, everything else unknown.
struct Marked<'p>(&'p StagePlan);

const MARK_SHIFT: u32 = 24;

impl Known for Marked<'_> {
    fn push(&self, word: u32) -> Option<u32> {
        self.0.roots.iter().find(|r| r.kind == RootKind::Table && u32::from(r.at) == word).map(|r| (u32::from(r.slot) + 1) << MARK_SHIFT)
    }

    // An address out of a record leads to no table: below every mark.
    fn dword(&self, _: u64) -> Option<u32> {
        Some(0)
    }
}

impl Module<'_> {
    /// Whether the address or pointer `id` is a table's from push data, with anything added.
    fn is_of_a_table(&self, id: u32, asked: &mut HashSet<u32>) -> bool {
        if !asked.insert(id) {
            return false;
        }
        let Some(&(opcode, o)) = self.defs.get(&id) else { return false };
        if let Some((low, _)) = self.halves(id) {
            return self.is_of_a_table(low, asked);
        }
        match (opcode, o) {
            (op::LOAD, &[pointer, ..]) if self.class(pointer) == Some(storage::PUSH_CONSTANT) => match self.defs.get(&pointer) {
                Some(&(op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, &[_, _, word])) => self.literal(word).is_some_and(|word| Marked(self.plan).push(word).is_some()),
                _ => false,
            },
            (op::I_ADD | op::I_ADD_CARRY | op::BITWISE_OR | op::BITWISE_AND, &[a, b]) => self.is_of_a_table(a, asked) || self.is_of_a_table(b, asked),
            (op::SELECT, &[_, yes, no]) => self.is_of_a_table(yes, asked) || self.is_of_a_table(no, asked),
            (op::PHI, pairs) => pairs.iter().step_by(2).any(|&value| self.is_of_a_table(value, asked)),
            (op::BITCAST | op::U_CONVERT | op::COPY_OBJECT | op::CONVERT_U_TO_PTR | op::COMPOSITE_EXTRACT | op::COMPOSITE_CONSTRUCT | op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, &[from, ..]) => self.is_of_a_table(from, asked),
            _ => false,
        }
    }
}

/// Which words of which tables' records the module loads.
pub fn table_reads(words: &[u32], plan: &StagePlan) -> Result<TableReads, String> {
    let m = Module::parse(words, plan)?;
    let known = Marked(plan);
    let mut out = TableReads::default();
    for (&id, &(opcode, o)) in &m.defs {
        let (op::LOAD, &[pointer, ..]) = (opcode, o) else { continue };
        if m.class(pointer) != Some(storage::PHYSICAL_STORAGE_BUFFER) {
            continue;
        }
        let Some(at) = m.pointed(pointer, &known)? else {
            if m.is_of_a_table(pointer, &mut HashSet::new()) {
                out.computed.push(pointer);
            }
            continue;
        };
        let low = at as u32;
        let Some(slot) = (low >> MARK_SHIFT).checked_sub(1).and_then(|slot| u8::try_from(slot).ok()) else { continue };
        let first = (low & ((1 << MARK_SHIFT) - 1)) / 4;
        // A type that is neither a word nor a vector of them counts as half a record.
        let count = m.type_of.get(&id).map_or(4, |ty| if m.words.contains(ty) { 1 } else { m.vectors.get(ty).copied().unwrap_or(4) });
        for word in first..first + count {
            *out.words.entry((slot, word / 8)).or_default() |= 1 << (word % 8);
        }
    }
    out.computed.sort_unstable();
    Ok(out)
}

/// `words` has passed [`check`].
pub fn computed(words: &[u32], plan: &StagePlan, writes: bool) -> Result<Computed, String> {
    let m = Module::parse(words, plan)?;
    let mut places: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (&id, &(opcode, o)) in &m.defs {
        let (op::CONVERT_U_TO_PTR | op::BITCAST, &[address]) = (opcode, o) else { continue };
        if m.class(id) != Some(storage::PHYSICAL_STORAGE_BUFFER) {
            continue;
        }
        let shows = m.address(address, &mut HashSet::new())?;
        let mut ways = Vec::new();
        m.offsets(address, Offset::default(), &[], &mut ways);
        for Offset { literal, values } in ways {
            let known = match shows {
                // The plan's `end`, a table's 1,024 entries and the block's 128 bytes bound what is literal.
                Shows::Data | Shows::HostBlock => values.is_empty(),
                Shows::Records => values.iter().all(|&value| m.is_clamped_pick(value)),
                Shows::RootView => values.is_empty() && literal < OPEN_END_BYTES / 2,
            };
            if !known {
                places.entry(id).or_default().extend(values);
            }
        }
    }
    let unknown = (!places.is_empty())
        .then(|| {
            let of_places = m.made_of(places.values().flatten().copied());
            let of_branches = m.made_of(m.conditions.iter().copied());
            let find = |of: &HashSet<u32>, what: &str| of.iter().filter_map(|&id| m.not_known(id, writes)).min().map(|why| format!("{what} may depend on {why}"));
            find(&of_places, "a place").or_else(|| find(&of_branches, "a branch"))
        })
        .flatten();
    Ok(Computed { reads: places.into_keys().collect(), unknown })
}

/// The words of push data a module loads; an error where one is chosen by a computed index.
pub fn push_words_read(words: &[u32]) -> Result<BTreeSet<u32>, String> {
    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return Err("no SPIR-V".into());
    }
    let (mut literals, mut block, mut read) = (HashMap::new(), None, BTreeSet::new());
    let mut at = 5;
    while at < words.len() {
        let (len, opcode) = ((words[at] >> 16) as usize, words[at] as u16);
        let o = words.get(at + 1..at + len).filter(|_| len != 0).ok_or_else(|| format!("broken instruction at word {at}"))?;
        match (opcode, o) {
            (op::CONSTANT, &[_, id, value]) => {
                literals.insert(id, value);
            }
            (op::VARIABLE, &[_, id, storage::PUSH_CONSTANT, ..]) => block = Some(id),
            (op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, &[_, id, base, ref to @ ..]) if Some(base) == block => match *to {
                [member, word] if literals.get(&member) == Some(&0) && literals.contains_key(&word) => {
                    read.insert(literals[&word]);
                }
                _ => return Err(format!("%{id} chooses push data by a computed index")),
            },
            _ => {}
        }
        at += len;
    }
    Ok(read)
}
