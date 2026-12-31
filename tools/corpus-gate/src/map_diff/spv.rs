//! The data flow behind the position output of a SPIR-V module.
use super::Role;
use super::walk::{Graph, Node, Place};
use crate::spirv::{Inst, result_type_and_id, walk};
use vesuvite_shader::v2::source_map::{SourceMap, opcode_name};
use std::collections::HashMap;
use std::fmt::Write as _;

const EXT_INST: u16 = 12;
const TYPE_FIRST: u16 = 19;
const TYPE_LAST: u16 = 38;
const CONSTANT_TRUE: u16 = 41;
const CONSTANT_NULL: u16 = 46;
const FUNCTION: u16 = 54;
const FUNCTION_PARAMETER: u16 = 55;
const FUNCTION_END: u16 = 56;
const FUNCTION_CALL: u16 = 57;
const VARIABLE: u16 = 59;
const LOAD: u16 = 61;
const STORE: u16 = 62;
const ACCESS_CHAIN: u16 = 65;
const IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const COMPOSITE_CONSTRUCT: u16 = 80;
const DECORATE: u16 = 71;
const MEMBER_DECORATE: u16 = 72;
const SELECT: u16 = 169;
const PHI: u16 = 245;
const LABEL: u16 = 248;
const BUILTIN: u32 = 11;
const POSITION: u32 = 0;
const STORAGE_FUNCTION: u32 = 7;

/// Which operands after the result id are ids; the others are literals and go into the label.
fn is_id(opcode: u16, i: usize) -> bool {
    match opcode {
        // OpCompositeExtract, OpArrayLength: one id, then literals.
        81 | 68 => i == 0,
        // OpVectorShuffle, OpCompositeInsert: two ids, then literals.
        79 | 82 => i < 2,
        // OpExtInst: the set is named by its instruction number.
        EXT_INST => i >= 2,
        // OpLoad: memory operands.
        LOAD => i == 0,
        // Image reads and samples: the operand mask.
        87 | 88 | 91 | 92 | 95 | 98 => i != 2,
        89 | 90 | 93 | 94 | 96 | 97 => i != 3,
        // Group operation of a subgroup reduction.
        342 | 349..=364 => i != 1,
        FUNCTION_CALL => i != 0,
        VARIABLE => i != 0,
        FUNCTION => false,
        _ => true,
    }
}

fn commutes(inst: &Inst<'_>) -> bool {
    match inst.opcode {
        128 | 129 | 132 | 133 | 148 | 164..=167 | 170 | 171 | 180..=183 | 197..=199 => true,
        // GLSL Fma, whose product commutes.
        EXT_INST => inst.operands.get(3) == Some(&50),
        _ => false,
    }
}

fn role(opcode: u16) -> Role {
    match opcode {
        // Bitcast, CopyObject.
        124 | 83 => Role::Wire,
        SELECT => Role::Choice,
        // Conversions, float arithmetic, dot products; a load is one of a `Function` variable or ends the slice below.
        PHI | EXT_INST | FUNCTION_CALL | 109..=112 | 115 | 116 | 127 | 129 | 131 | 133 | 136 | 140 | 141 | 142 | 148 => Role::Step,
        _ => Role::Input,
    }
}

struct Module<'m> {
    insts: Vec<Inst<'m>>,
    /// Instruction defining each id.
    def: HashMap<u32, usize>,
    /// Decorations of each id as text, sorted.
    decorations: HashMap<u32, Vec<String>>,
    built_in: HashMap<u32, u32>,
    /// Values stored through each `Function` variable.
    stored: HashMap<u32, Vec<u32>>,
    places: HashMap<u32, Place>,
}

fn decoration_name(d: u32) -> String {
    let known = [
        (0, "RelaxedPrecision"),
        (2, "Block"),
        (6, "ArrayStride"),
        (11, "BuiltIn"),
        (13, "NoPerspective"),
        (14, "Flat"),
        (18, "Invariant"),
        (19, "Restrict"),
        (20, "Aliased"),
        (21, "Volatile"),
        (23, "Coherent"),
        (24, "NonWritable"),
        (25, "NonReadable"),
        (30, "Location"),
        (31, "Component"),
        (33, "Binding"),
        (34, "DescriptorSet"),
        (35, "Offset"),
        (40, "FPFastMathMode"),
        (42, "NoContraction"),
        (5271, "PerPrimitive"),
        (5300, "NonUniform"),
        (5355, "RestrictPointer"),
        (5356, "AliasedPointer"),
    ];
    known.iter().find(|k| k.0 == d).map_or_else(|| format!("Decoration{d}"), |k| k.1.to_string())
}

impl<'m> Module<'m> {
    fn new(words: &'m [u32]) -> Result<Self, String> {
        let insts: Vec<Inst<'m>> = walk(words).map_err(|e| e.to_string())?.iter().collect();
        let mut m = Self {
            insts,
            def: HashMap::new(),
            decorations: HashMap::new(),
            built_in: HashMap::new(),
            stored: HashMap::new(),
            places: HashMap::new(),
        };
        let (mut readers, mut block): (HashMap<u32, u32>, u32) = (HashMap::new(), 0);
        for inst in &m.insts {
            if inst.opcode == LABEL {
                block = inst.operands[0];
            }
            let (ty, result) = result_type_and_id(inst.opcode, inst.operands);
            if let (Some(_), Some(id)) = (ty, result) {
                m.places.insert(id, Place { uses: 0, block });
                for (i, &o) in inst.operands[2..].iter().enumerate() {
                    if is_id(inst.opcode, i) {
                        *readers.entry(o).or_default() += 1;
                    }
                }
            } else if inst.opcode == STORE {
                *readers.entry(inst.operands[1]).or_default() += 1;
            }
        }
        for (id, n) in readers {
            if let Some(p) = m.places.get_mut(&id) {
                p.uses = n;
            }
        }
        for (i, inst) in m.insts.iter().enumerate() {
            if let (_, Some(id)) = result_type_and_id(inst.opcode, inst.operands) {
                m.def.insert(id, i);
            }
            let (target, member, rest) = match (inst.opcode, inst.operands) {
                (DECORATE, [t, rest @ ..]) => (*t, None, rest),
                (MEMBER_DECORATE, [t, member, rest @ ..]) => (*t, Some(*member), rest),
                _ => continue,
            };
            let [d, args @ ..] = rest else { continue };
            if (*d, member) == (BUILTIN, None) {
                m.built_in.insert(target, args.first().copied().unwrap_or(u32::MAX));
            }
            let args: Vec<String> = args.iter().map(u32::to_string).collect();
            let at = member.map_or(String::new(), |x| format!("[{x}]"));
            let text = format!("{}{at}{}", decoration_name(*d), if args.is_empty() { String::new() } else { format!("={}", args.join(",")) });
            m.decorations.entry(target).or_default().push(text);
        }
        for d in m.decorations.values_mut() {
            d.sort_unstable();
        }
        for inst in &m.insts {
            if let (STORE, [pointer, value, ..]) = (inst.opcode, inst.operands) {
                let base = m.base(*pointer);
                if m.inst(base).is_some_and(|v| v.opcode == VARIABLE && v.operands[2] == STORAGE_FUNCTION) {
                    m.stored.entry(base).or_default().push(*value);
                }
            }
        }
        Ok(m)
    }

    fn inst(&self, id: u32) -> Option<&Inst<'m>> {
        self.def.get(&id).map(|&i| &self.insts[i])
    }

    /// The variable (or other pointer) an access chain starts from.
    fn base(&self, mut pointer: u32) -> u32 {
        while let Some(i) = self.inst(pointer).filter(|i| matches!(i.opcode, ACCESS_CHAIN | IN_BOUNDS_ACCESS_CHAIN)) {
            pointer = i.operands[2];
        }
        pointer
    }

    fn decorated(&self, id: u32) -> String {
        self.decorations.get(&id).map_or(String::new(), |d| format!(" {{{}}}", d.join(" ")))
    }

    /// A type spelled out, without ids. Pointer types may recur, so nesting is bounded.
    fn ty(&self, id: u32, depth: u32) -> String {
        let Some(inst) = self.inst(id) else { return "?".into() };
        let args = &inst.operands[1..];
        let of = |t: u32| if depth == 0 { "..".into() } else { self.ty(t, depth - 1) };
        match (inst.opcode, args) {
            (19, _) => "void".into(),
            (20, _) => "bool".into(),
            (21, [w, s]) => format!("{}{w}", if *s == 0 { 'u' } else { 'i' }),
            (22, [w, ..]) => format!("f{w}"),
            (23, [t, n]) => format!("{}x{n}", of(*t)),
            (28, [t, n]) => format!("[{}; {}]{}", of(*t), self.constant(*n, depth), self.decorated(id)),
            (29, [t]) => format!("[{}]{}", of(*t), self.decorated(id)),
            (30, members) => format!("{{{}}}{}", members.iter().map(|&t| of(t)).collect::<Vec<_>>().join(","), self.decorated(id)),
            (32, [class, t]) => format!("ptr{class} {}", of(*t)),
            (op, args) => format!("{}{args:?}", opcode_name(op).unwrap_or("type")),
        }
    }

    fn constant(&self, id: u32, depth: u32) -> String {
        let Some(inst) = self.inst(id) else { return "?".into() };
        let ty = self.ty(inst.operands[0], depth);
        match (inst.opcode, &inst.operands[2..]) {
            (41, _) => "true".into(),
            (42, _) => "false".into(),
            (43, [w]) if ty == "f32" => format!("f32 {:?}", f32::from_bits(*w)),
            (43, words) => format!("{ty} {}", words.iter().map(|w| format!("{w:#x}")).collect::<Vec<_>>().join(":")),
            (44, parts) => format!("{ty} ({})", parts.iter().map(|&p| self.constant(p, depth)).collect::<Vec<_>>().join(", ")),
            _ => format!("{ty} null"),
        }
    }

    /// The id whose value `id` is, past bitcasts and copies.
    fn through(&self, mut id: u32) -> u32 {
        while let Some(i) = self.inst(id).filter(|i| role(i.opcode) == Role::Wire) {
            id = i.operands[2];
        }
        id
    }

    /// Whether `inst` loads a `Function` variable, whose stores the slice follows.
    fn local_load(&self, inst: &Inst<'_>) -> bool {
        inst.opcode == LOAD && self.stored.contains_key(&self.base(inst.operands[2]))
    }

    /// The body of helper function `id` with its ids numbered from its own start.
    fn helper(&self, id: u32) -> String {
        let Some(&start) = self.def.get(&id) else { return "?".into() };
        let end = self.insts[start..].iter().position(|i| i.opcode == FUNCTION_END).map_or(self.insts.len(), |n| start + n);
        let body = &self.insts[start..end];
        let mut local: HashMap<u32, usize> = HashMap::new();
        for i in body {
            if let (_, Some(r)) = result_type_and_id(i.opcode, i.operands) {
                let n = local.len();
                local.entry(r).or_insert(n);
            }
        }
        let mut text = String::new();
        for i in body {
            let _ = write!(text, "{}", i.opcode);
            for &o in i.operands {
                let _ = match (local.get(&o), self.inst(o)) {
                    (Some(n), _) => write!(text, " %{n}"),
                    (None, Some(d)) if (CONSTANT_TRUE..=CONSTANT_NULL).contains(&d.opcode) => write!(text, " {}", self.constant(o, 4)),
                    (None, Some(d)) if (TYPE_FIRST..=TYPE_LAST).contains(&d.opcode) => write!(text, " {}", self.ty(o, 4)),
                    _ => write!(text, " {o}"),
                };
            }
            text.push(';');
        }
        let hash = text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
        format!("helper:{:08x}", hash >> 32)
    }

    /// Label and id operands of the instruction defining `id`.
    fn describe(&self, id: u32, inst: &Inst<'_>) -> (String, Vec<u32>) {
        if (CONSTANT_TRUE..=CONSTANT_NULL).contains(&inst.opcode) {
            return (format!("const {}", self.constant(id, 4)), Vec::new());
        }
        let (ty, _) = result_type_and_id(inst.opcode, inst.operands);
        let Some(ty) = ty else { return (opcode_name(inst.opcode).unwrap_or("?").to_string(), Vec::new()) };
        let name = opcode_name(inst.opcode).map_or_else(|| format!("op{}", inst.opcode), str::to_string);
        let mut label = format!("{name} {}", self.ty(ty, 4));
        let mut ids = Vec::new();
        let args = &inst.operands[2..];
        match inst.opcode {
            FUNCTION_PARAMETER => {}
            FUNCTION_CALL => _ = write!(label, " {}", self.helper(args[0])),
            EXT_INST => _ = write!(label, " glsl#{}", args[1]),
            _ => {}
        }
        for (i, &a) in args.iter().enumerate() {
            match inst.opcode {
                PHI if i % 2 == 1 => {}
                EXT_INST if i < 2 => {}
                FUNCTION_CALL if i == 0 => {}
                op if is_id(op, i) => ids.push(a),
                _ => _ = write!(label, " {a}"),
            }
        }
        if inst.opcode == PHI {
            let _ = write!(label, " arms={}", ids.len());
        }
        if inst.opcode == VARIABLE && args[0] == STORAGE_FUNCTION {
            ids.extend(self.stored.get(&id).into_iter().flatten());
        }
        label.push_str(&self.decorated(id));
        (label, ids)
    }
}

/// A module's position slice; `ids[n]` is the SPIR-V id of node `n`.
pub struct Slice {
    pub graph: Graph,
    pub ids: Vec<u32>,
    /// Decorations of the position variables.
    pub outputs: Vec<String>,
}

pub fn position_slice(words: &[u32], map: &SourceMap) -> Result<Slice, String> {
    let m = Module::new(words)?;
    let mut s = Slice { graph: Graph::default(), ids: Vec::new(), outputs: Vec::new() };
    let mut node_of: HashMap<u32, usize> = HashMap::new();
    let mut work = Vec::new();
    let mut node = |s: &mut Slice, work: &mut Vec<usize>, id: u32| {
        *node_of.entry(id).or_insert_with(|| {
            s.ids.push(id);
            s.graph.nodes.push(Node::default());
            work.push(s.ids.len() - 1);
            s.ids.len() - 1
        })
    };
    for inst in &m.insts {
        if let (STORE, [pointer, value, ..]) = (inst.opcode, inst.operands) {
            let base = m.base(*pointer);
            if m.built_in.get(&base) != Some(&POSITION) {
                continue;
            }
            let output = m.describe(base, m.inst(base).ok_or("position variable")?).0;
            if !s.outputs.contains(&output) {
                s.outputs.push(output);
            }
            // A whole vector is compared component by component.
            let parts = match m.inst(*value) {
                Some(v) if v.opcode == COMPOSITE_CONSTRUCT && v.operands.len() == 6 => v.operands[2..].to_vec(),
                _ => vec![*value],
            };
            for part in parts {
                let root = node(&mut s, &mut work, m.through(part));
                s.graph.roots.push(root);
            }
        }
    }
    while let Some(n) = work.pop() {
        let id = s.ids[n];
        let inst = m.inst(id).ok_or_else(|| format!("%{id} has no definition"))?;
        let (label, ids) = m.describe(id, inst);
        let ids = match role(inst.opcode) {
            Role::Step => ids,
            Role::Choice => ids[1..].to_vec(),
            _ if inst.opcode == VARIABLE || m.local_load(inst) => ids,
            Role::Wire | Role::Input => Vec::new(),
        };
        let operands = ids.into_iter().map(|i| node(&mut s, &mut work, m.through(i))).collect();
        let guest = map.guest_of_word(inst.word_offset as u32).to_vec();
        s.graph.nodes[n] = Node { label, guest, operands, commutes: commutes(inst), place: m.places.get(&id).copied() };
    }
    Ok(s)
}
