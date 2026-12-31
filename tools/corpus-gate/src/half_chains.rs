//! Floats rounded to a half and widened again in the final module, where a driver may take the pair for nothing and keep 24 bits (NVIDIA's does, also through pack and unpack).
//!
//! Works on SPIR-V words alone, so that it sees what the compiler's own recogniser (`fp_lower::fp16_64::comes_from_f32_narrow`) misses. Every 16-bit half of a value is followed by its place.
use crate::spirv::{ModuleIndex, SpvType};
use std::collections::{HashMap, HashSet};

pub mod census;

mod op {
    pub const EXT_INST: u16 = 12;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_PARAMETER: u16 = 55;
    pub const FUNCTION_END: u16 = 56;
    pub const FUNCTION_CALL: u16 = 57;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
    pub const PTR_ACCESS_CHAIN: u16 = 67;
    pub const VECTOR_EXTRACT_DYNAMIC: u16 = 77;
    pub const VECTOR_SHUFFLE: u16 = 79;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const COMPOSITE_INSERT: u16 = 82;
    pub const COPY_OBJECT: u16 = 83;
    pub const U_CONVERT: u16 = 113;
    pub const S_CONVERT: u16 = 114;
    pub const F_CONVERT: u16 = 115;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const BITCAST: u16 = 124;
    pub const F_NEGATE: u16 = 127;
    pub const SELECT: u16 = 169;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const BIT_FIELD_INSERT: u16 = 201;
    pub const BIT_FIELD_S_EXTRACT: u16 = 202;
    pub const BIT_FIELD_U_EXTRACT: u16 = 203;
    pub const PHI: u16 = 245;
    pub const RETURN_VALUE: u16 = 254;
    pub const GROUP_BROADCAST: u16 = 337;
    pub const GROUP_BROADCAST_FIRST: u16 = 338;
    pub const GROUP_SHUFFLE: u16 = 345;
    pub const GROUP_SHUFFLE_XOR: u16 = 346;
    pub const GROUP_QUAD_BROADCAST: u16 = 365;
    pub const GROUP_QUAD_SWAP: u16 = 366;
}

mod glsl {
    pub const F_ABS: u32 = 4;
    pub const F_MIN: u32 = 37;
    pub const F_MAX: u32 = 40;
    pub const F_CLAMP: u32 = 43;
    pub const PACK_HALF_2X16: u32 = 58;
    pub const UNPACK_HALF_2X16: u32 = 62;
    pub const N_MIN: u32 = 79;
    pub const N_MAX: u32 = 80;
    pub const N_CLAMP: u32 = 81;
}

mod storage {
    pub const WORKGROUP: u32 = 4;
    pub const PRIVATE: u32 = 6;
    pub const FUNCTION: u32 = 7;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const STORAGE_BUFFER: u32 = 12;
    pub const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
}

/// What lies between the rounding and the widening, the least a driver has to see through first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Through {
    /// Moves alone: vectors, selects, phis, packing, calls, the shader's own variables.
    Moves,
    /// A minimum, maximum or clamp of halves as well.
    Limits,
    /// Another lane's value as well.
    Lanes,
    /// The same place of shared memory or a buffer as well, named by the same ids: what a driver may forward.
    Place,
    /// Any place of the same shared variable, buffer or card address: an upper bound that no driver can follow.
    Memory,
}

impl Through {
    pub const ALL: [Self; 5] = [Self::Moves, Self::Limits, Self::Lanes, Self::Place, Self::Memory];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Moves => "moves",
            Self::Limits => "limits",
            Self::Lanes => "lanes",
            Self::Place => "place",
            Self::Memory => "memory",
        }
    }
}

/// One widening that some rounding reaches; both are result ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Chain {
    pub through: Through,
    pub rounded: u32,
    pub widened: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HalfScan {
    /// Conversions of a float to a half.
    pub roundings: usize,
    /// Conversions of a half to a float by the card.
    pub widenings: usize,
    /// Halves an unknown zero was OR-ed into.
    pub guards: usize,
    pub chains: Vec<Chain>,
}

/// Bit `i`: the half at bits `16 i` of the value holds a rounded float.
type Halves = u16;

/// Names of memory; those that are no result id lie above every one.
#[derive(Clone, Copy, Debug)]
struct Place {
    class: u32,
    /// The variable, or one name for all card addresses.
    whole: u32,
    /// The variable or address with its indices.
    exact: u32,
}

struct Flow<'a> {
    index: &'a ModuleIndex<'a>,
    halves: HashMap<u32, (Halves, u32)>,
    /// Of each function its parameters, and of each instruction its function.
    parameters: HashMap<u32, Vec<u32>>,
    function_of: Vec<u32>,
    users: HashMap<u32, Vec<usize>>,
    /// What each pointer that is loaded or stored through names, and the loads of each such name.
    places: HashMap<u32, Place>,
    loads: HashMap<u32, Vec<usize>>,
    calls: HashMap<u32, Vec<usize>>,
}

pub fn scan(words: &[u32]) -> Result<HalfScan, String> {
    let index = ModuleIndex::build(words).map_err(|e| format!("half chains: {e}"))?;
    Ok(Flow::new(&index).run())
}

/// An error that names the chains a driver may see through: every kind but [`Through::Memory`].
pub fn refuse_unguarded(words: &[u32]) -> Result<(), String> {
    let open: Vec<_> = scan(words)?.chains.into_iter().filter(|c| c.through != Through::Memory).collect();
    match open.first() {
        None => Ok(()),
        Some(c) => Err(format!("{} rounded halves are widened without a guard, the first %{} -> %{}", open.len(), c.rounded, c.widened)),
    }
}

impl<'a> Flow<'a> {
    fn new(index: &'a ModuleIndex<'a>) -> Self {
        let mut flow = Self {
            index,
            halves: HashMap::new(),
            parameters: HashMap::new(),
            function_of: Vec::with_capacity(index.instructions.len()),
            users: HashMap::new(),
            places: HashMap::new(),
            loads: HashMap::new(),
            calls: HashMap::new(),
        };
        let mut names: HashMap<Vec<u32>, u32> = HashMap::new();
        let mut function = 0;
        for (at, inst) in index.instructions.iter().enumerate() {
            let w = inst.operands;
            match inst.opcode {
                op::FUNCTION => function = w[1],
                op::FUNCTION_PARAMETER => flow.parameters.entry(function).or_default().push(w[1]),
                op::FUNCTION_CALL => flow.calls.entry(w[2]).or_default().push(at),
                op::LOAD | op::STORE => {
                    let pointer = if inst.opcode == op::LOAD { w[2] } else { w[0] };
                    if let Some((class, path)) = flow.path(pointer) {
                        let mut name = |path: &[u32]| {
                            let next = u32::MAX - names.len() as u32;
                            *names.entry(path.to_vec()).or_insert(next)
                        };
                        let place = Place { class, whole: name(&path[..1]), exact: name(&path) };
                        flow.places.insert(pointer, place);
                        if inst.opcode == op::LOAD {
                            flow.loads.entry(place.whole).or_default().push(at);
                            if place.exact != place.whole {
                                flow.loads.entry(place.exact).or_default().push(at);
                            }
                        }
                    }
                }
                _ => {}
            }
            flow.function_of.push(function);
            if inst.opcode == op::FUNCTION_END {
                function = 0;
            }
            for &id in w {
                if index.defs.contains_key(&id) {
                    flow.users.entry(id).or_default().push(at);
                }
            }
        }
        flow
    }

    /// The storage class of a pointer and its path: the variable (0 for a card address), then the address and every index, innermost first.
    fn path(&self, mut pointer: u32) -> Option<(u32, Vec<u32>)> {
        let mut steps = Vec::new();
        for _ in 0..16 {
            if let Some(&at) = self.index.var_by_id.get(&pointer) {
                steps.insert(0, pointer);
                return Some((self.index.variables[at].storage_class, steps));
            }
            let inst = self.index.def_inst(pointer)?;
            match inst.opcode {
                op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | op::PTR_ACCESS_CHAIN => {
                    steps.extend(&inst.operands[3..]);
                    pointer = inst.operands[2];
                }
                op::COPY_OBJECT => pointer = inst.operands[2],
                op::CONVERT_U_TO_PTR => {
                    steps.splice(0..0, [0, inst.operands[2]]);
                    return Some((storage::PHYSICAL_STORAGE_BUFFER, steps));
                }
                _ => return None,
            }
        }
        None
    }

    /// Width of a type's component in bits and the number of components, for numbers and vectors of them.
    fn shape(&self, type_id: u32) -> Option<(u32, u32)> {
        match self.index.type_of(type_id)? {
            SpvType::Int { width, .. } | SpvType::Float { width } => Some((*width, 1)),
            SpvType::Vector { elem, count } => Some((self.shape(*elem)?.0, *count)),
            _ => None,
        }
    }

    fn shape_of(&self, id: u32) -> Option<(u32, u32)> {
        self.shape(self.index.value_type(id)?)
    }

    fn full(&self, type_id: u32) -> Halves {
        self.shape(type_id).map_or(0, |(width, count)| ((1u32 << (width.div_ceil(16) * count).min(16)) - 1) as Halves)
    }

    fn is_float(&self, type_id: u32) -> bool {
        match self.index.type_of(type_id) {
            Some(SpvType::Float { .. }) => true,
            Some(SpvType::Vector { elem, .. }) => self.is_float(*elem),
            _ => false,
        }
    }

    /// The compiler's guard: the top byte of the second pushed word, the upper half of a card address, which is zero and which no driver can know. Any other word may hold bits there.
    fn unknown_zero(&self, id: u32) -> bool {
        let Some(shift) = self.index.def_inst(id).filter(|i| i.opcode == op::SHIFT_RIGHT_LOGICAL) else { return false };
        let address = |id: u32| {
            let load = self.index.def_inst(id).filter(|i| i.opcode == op::LOAD)?;
            let (class, path) = self.path(load.operands[2])?;
            Some(class == storage::PUSH_CONSTANT && path.len() > 1 && self.index.const_u32(*path.last()?) == Some(1))
        };
        self.index.const_u32(shift.operands[3]) == Some(24) && address(shift.operands[2]) == Some(true)
    }

    fn glsl_op(&self, w: &[u32]) -> Option<u32> {
        self.index.is_glsl_ext_import(w[2]).then_some(w[3])
    }

    fn of(&self, id: u32) -> (Halves, u32) {
        self.halves.get(&id).copied().unwrap_or((0, 0))
    }

    /// Halves of the result of instruction `at` and a rounding they come from.
    fn step(&self, at: usize, allowed: Through) -> (Halves, u32) {
        let inst = &self.index.instructions[at];
        let w = inst.operands;
        let union = |ids: &[u32]| {
            ids.iter().map(|&id| self.of(id)).fold((0, 0), |(m, r), (n, s)| (m | n, if r == 0 { s } else { r }))
        };
        let keep = |(m, r): (Halves, u32), f: &dyn Fn(Halves) -> Halves| {
            let m = f(m) & self.full(w[0]);
            (m, if m == 0 { 0 } else { r })
        };
        let same = |m: Halves| m;
        let known = |id: u32| self.index.const_u32(id);
        match inst.opcode {
            op::F_CONVERT => match (self.shape_of(w[2]), self.shape(w[0])) {
                (Some((from, _)), Some((16, _))) if from > 16 => (self.full(w[0]), w[1]),
                _ => (0, 0),
            },
            op::EXT_INST => match self.glsl_op(w) {
                Some(glsl::PACK_HALF_2X16) => (3, w[1]),
                Some(glsl::F_ABS) => keep(self.of(w[4]), &same),
                Some(glsl::F_MIN | glsl::F_MAX | glsl::F_CLAMP | glsl::N_MIN | glsl::N_MAX | glsl::N_CLAMP)
                    if allowed >= Through::Limits && self.shape(w[0]).is_some_and(|(width, _)| width == 16) =>
                {
                    keep(union(&w[4..]), &same)
                }
                _ => (0, 0),
            },
            op::BITCAST | op::COPY_OBJECT | op::F_NEGATE => keep(self.of(w[2]), &same),
            op::SELECT => keep(union(&w[3..5]), &same),
            op::PHI => keep(union(&w[2..].iter().step_by(2).copied().collect::<Vec<_>>()), &same),
            op::BITWISE_OR | op::BITWISE_XOR | op::BITWISE_AND => {
                if inst.opcode == op::BITWISE_OR && w[2..4].iter().any(|&id| self.unknown_zero(id)) {
                    return (0, 0);
                }
                let mask = w[2..4].iter().find_map(|&id| known(id)).filter(|_| inst.opcode == op::BITWISE_AND);
                keep(union(&w[2..4]), &|m| match mask {
                    // A mask that takes bits of a half leaves another number; the sign alone does not count.
                    Some(k) => (0..2).filter(|h| (k >> (16 * h) & 0x7fff) == 0x7fff).fold(0, |n, h| n | m & 1 << h),
                    None => m,
                })
            }
            op::SHIFT_LEFT_LOGICAL | op::SHIFT_RIGHT_LOGICAL | op::SHIFT_RIGHT_ARITHMETIC => {
                let left = inst.opcode == op::SHIFT_LEFT_LOGICAL;
                let halves = |n: u32, m: Halves| if left { m << (n / 16) } else { m >> (n / 16) };
                match known(w[3]) {
                    Some(n) if n % 16 == 0 && n < 32 => keep(self.of(w[2]), &|m| halves(n, m)),
                    Some(_) => (0, 0),
                    None => keep(self.of(w[2]), &|m| if m == 0 { 0 } else { Halves::MAX }),
                }
            }
            op::BIT_FIELD_U_EXTRACT | op::BIT_FIELD_S_EXTRACT => match (known(w[3]), known(w[4])) {
                (Some(from), Some(count)) if from % 16 == 0 && from < 32 && count >= 15 => keep(self.of(w[2]), &|m| m >> (from / 16) & 1),
                (Some(_), Some(_)) => (0, 0),
                _ => keep(self.of(w[2]), &|m| if m == 0 { 0 } else { Halves::MAX }),
            },
            op::BIT_FIELD_INSERT => match (known(w[4]), known(w[5])) {
                (Some(to), Some(16)) if to == 0 || to == 16 => {
                    let ((base, r), (part, s)) = (self.of(w[2]), self.of(w[3]));
                    let m = base & !(1 << (to / 16)) | (part & 1) << (to / 16);
                    (m, if m == 0 { 0 } else if r != 0 { r } else { s })
                }
                _ => keep(union(&w[2..4]), &same),
            },
            op::U_CONVERT | op::S_CONVERT => match (self.shape_of(w[2]), self.shape(w[0])) {
                (Some((from, 1)), Some((_, 1))) if from >= 16 => keep(self.of(w[2]), &same),
                (Some((from, n)), Some((to, _))) if from >= 16 && to >= 16 => {
                    let (a, b) = (from / 16, to / 16);
                    keep(self.of(w[2]), &|m| (0..n).filter(|c| m >> (c * a) & 1 != 0).fold(0, |x, c| x | 1 << (c * b)))
                }
                _ => (0, 0),
            },
            op::COMPOSITE_CONSTRUCT => {
                let (mut m, mut r, mut at) = (0u32, 0, 0);
                for &part in &w[2..] {
                    let Some((width, count)) = self.shape_of(part) else { return (0, 0) };
                    let (n, s) = self.of(part);
                    m |= u32::from(n) << at;
                    r = if r == 0 { s } else { r };
                    at += width.div_ceil(16) * count;
                    if at > 16 {
                        return (0, 0);
                    }
                }
                keep((m as Halves, r), &same)
            }
            op::COMPOSITE_EXTRACT => match (self.shape(w[0]), &w[3..]) {
                (Some((width, _)), [element]) => {
                    let each = width.div_ceil(16);
                    keep(self.of(w[2]), &|m| u32::from(m).checked_shr(element * each).unwrap_or(0) as Halves)
                }
                _ => (0, 0),
            },
            op::VECTOR_EXTRACT_DYNAMIC => keep(self.of(w[2]), &|m| if m == 0 { 0 } else { Halves::MAX }),
            op::COMPOSITE_INSERT => match (self.shape(w[0]), &w[4..]) {
                (Some((width, _)), [element]) => {
                    let (each, (part, s), (base, r)) = (width.div_ceil(16), self.of(w[2]), self.of(w[3]));
                    let place = ((1u32 << each) - 1) << (element * each);
                    let m = (u32::from(base) & !place | u32::from(part) << (element * each)) as Halves;
                    (m, if m == 0 { 0 } else if r != 0 { r } else { s })
                }
                _ => (0, 0),
            },
            op::VECTOR_SHUFFLE => match (self.shape_of(w[2]), self.shape(w[0])) {
                (Some((_, first)), Some((width, _))) => {
                    let each = width.div_ceil(16);
                    let (mut m, mut r) = (0u32, 0);
                    for (to, &from) in w[4..].iter().enumerate().filter(|(_, from)| **from != u32::MAX) {
                        let (id, c) = if from < first { (w[2], from) } else { (w[3], from - first) };
                        let (n, s) = self.of(id);
                        let part = u32::from(n) >> (c * each) & ((1 << each) - 1);
                        if part != 0 {
                            m |= part << (to as u32 * each);
                            r = s;
                        }
                    }
                    (m as Halves, r)
                }
                _ => (0, 0),
            },
            op::GROUP_BROADCAST | op::GROUP_BROADCAST_FIRST | op::GROUP_SHUFFLE | op::GROUP_SHUFFLE_XOR | op::GROUP_QUAD_BROADCAST | op::GROUP_QUAD_SWAP
                if allowed >= Through::Lanes =>
            {
                keep(self.of(w[3]), &same)
            }
            op::LOAD => self.places.get(&w[2]).map_or((0, 0), |p| keep(union(&[p.exact, p.whole]), &|m| if m == 0 { 0 } else { Halves::MAX })),
            op::FUNCTION_CALL => keep(self.of(w[2]), &same),
            _ => (0, 0),
        }
    }

    /// Adds `halves` of `id` and queues what depends on it.
    fn raise(&mut self, id: u32, (m, r): (Halves, u32), work: &mut Vec<usize>, readers: &[usize]) {
        let slot = self.halves.entry(id).or_insert((0, 0));
        if m & !slot.0 != 0 {
            *slot = (slot.0 | m, if slot.1 == 0 { r } else { slot.1 });
            work.extend(self.users.get(&id).into_iter().flatten());
            work.extend(readers);
        }
    }

    fn settle(&mut self, allowed: Through) {
        let mut work: Vec<usize> = (0..self.index.instructions.len()).collect();
        while let Some(at) = work.pop() {
            let inst = self.index.instructions[at].clone();
            let w = inst.operands;
            match inst.opcode {
                op::STORE => {
                    let from = self.of(w[1]);
                    let Some(&place) = self.places.get(&w[0]).filter(|_| from.0 != 0) else { continue };
                    let shared = matches!(place.class, storage::WORKGROUP | storage::STORAGE_BUFFER | storage::PHYSICAL_STORAGE_BUFFER);
                    let own = matches!(place.class, storage::PRIVATE | storage::FUNCTION);
                    let name = match allowed {
                        _ if own => place.whole,
                        Through::Place if shared => place.exact,
                        Through::Memory if shared => place.whole,
                        _ => continue,
                    };
                    let loads = self.loads.get(&name).cloned().unwrap_or_default();
                    self.raise(name, (Halves::MAX, from.1), &mut work, &loads);
                }
                op::RETURN_VALUE => {
                    let (function, from) = (self.function_of[at], self.of(w[0]));
                    let calls = self.calls.get(&function).cloned().unwrap_or_default();
                    self.raise(function, from, &mut work, &calls);
                }
                op::FUNCTION_CALL => {
                    let parameters = self.parameters.get(&w[2]).cloned().unwrap_or_default();
                    for (parameter, &given) in parameters.into_iter().zip(&w[3..]) {
                        let from = self.of(given);
                        self.raise(parameter, from, &mut work, &[]);
                    }
                    let from = self.step(at, allowed);
                    self.raise(w[1], from, &mut work, &[]);
                }
                _ => {
                    let from = if self.function_of[at] == 0 { (0, 0) } else { self.step(at, allowed) };
                    if from.0 != 0 {
                        self.raise(w[1], from, &mut work, &[]);
                    }
                }
            }
        }
    }

    /// Components of an unpacked pair that anything reads.
    fn read_components(&self, pair: u32) -> Halves {
        self.users.get(&pair).into_iter().flatten().fold(0, |m, &at| {
            let inst = &self.index.instructions[at];
            match (inst.opcode, inst.operands) {
                (op::COMPOSITE_EXTRACT, [_, _, _, element]) => m | 1 << element,
                (_, [_, own, ..]) if *own == pair => m,
                _ => 3,
            }
        })
    }

    fn widenings(&self) -> Vec<(u32, u32, Halves)> {
        let of = |inst: &crate::spirv::Inst<'_>| {
            let w = inst.operands;
            match inst.opcode {
                op::F_CONVERT => match (self.shape_of(w[2]), self.shape(w[0])) {
                    (Some((16, _)), Some((to, _))) if to > 16 => Some((w[1], w[2], Halves::MAX)),
                    _ => None,
                },
                op::EXT_INST if self.glsl_op(w) == Some(glsl::UNPACK_HALF_2X16) => Some((w[1], w[4], self.read_components(w[1]))),
                _ => None,
            }
        };
        self.index.instructions.iter().filter_map(of).collect()
    }

    fn run(mut self) -> HalfScan {
        let widenings = self.widenings();
        let mut out = HalfScan { widenings: widenings.len(), ..HalfScan::default() };
        for inst in &self.index.instructions {
            let w = inst.operands;
            out.roundings += usize::from(match inst.opcode {
                op::F_CONVERT => self.is_float(w[0]) && self.shape(w[0]).is_some_and(|(width, _)| width == 16),
                op::EXT_INST => self.glsl_op(w) == Some(glsl::PACK_HALF_2X16),
                _ => false,
            });
            out.guards += usize::from(inst.opcode == op::BITWISE_OR && w[2..4].iter().any(|&id| self.unknown_zero(id)));
        }
        let mut found = HashSet::new();
        for through in Through::ALL {
            if out.roundings == 0 || widenings.is_empty() {
                break;
            }
            self.settle(through);
            for &(widened, half, read) in &widenings {
                let (m, rounded) = self.of(half);
                if m & read != 0 && found.insert(widened) {
                    out.chains.push(Chain { through, rounded, widened });
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests;
