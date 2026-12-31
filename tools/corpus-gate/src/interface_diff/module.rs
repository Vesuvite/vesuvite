//! A module as the evaluator needs it: types, constants, variables and the reachable code, everything in it known.
use super::value::Value;
use crate::spirv::{ModuleIndex, SpvConst, SpvType, extra_op};
use vesuvite_shader::emit_spirv::types::{builtin, dec, exec_mode, glsl_op, op, storage};
use std::collections::BTreeMap;

/// Something in a module the evaluator does not model, or a state it cannot go on from. Never a pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NotFollowed {
    pub what: String,
    /// The result id or type it is about, 0 if there is none.
    pub id: u32,
}

impl std::fmt::Display for NotFollowed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (%{})", self.what, self.id)
    }
}

pub(super) fn stop<T>(what: impl Into<String>, id: u32) -> Result<T, NotFollowed> {
    Err(NotFollowed { what: what.into(), id })
}

/// What a scalar's bits mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Num {
    Bool,
    Int(u32),
    Float(u32),
}

impl Num {
    pub const fn bits(self) -> u32 {
        match self {
            Self::Bool => 1,
            Self::Int(bits) | Self::Float(bits) => bits,
        }
    }

    pub const fn mask(self) -> u64 {
        match self.bits() {
            64 => u64::MAX,
            bits => (1 << bits) - 1,
        }
    }
}

/// A scalar or vector type: its number and, for a vector, how many.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub num: Num,
    pub count: Option<u32>,
}

/// The type an image instruction reads through, as its `OpTypeImage` says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageType {
    pub texel: Num,
    pub signed: bool,
    pub dim: u32,
    pub arrayed: bool,
    pub multisampled: bool,
    pub sampled: u32,
    pub format: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Type {
    Void,
    Number(Shape),
    Image(ImageType),
    Sampler,
    SampledImage,
    Array { of: u32, len: u32, stride: Option<u32> },
    RuntimeArray { of: u32, stride: Option<u32> },
    /// Fields with their offsets, where the struct has a layout.
    Struct { fields: Vec<(u32, Option<u32>)> },
    Pointer { class: u32, to: u32 },
    Function,
}

/// An output or input by what the next stage or the hardware knows it by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Name {
    BuiltIn(u32),
    Location { location: u32, component: u32 },
    /// A block, whose members carry the names.
    Block(u32),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Inst {
    pub op: u16,
    start: u32,
    len: u32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Function {
    /// The first instruction after `OpFunction`.
    pub start: u32,
}

/// How a module asks for denormals to be treated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FloatModes {
    pub flush32: bool,
}

#[derive(Debug)]
pub struct Module {
    words: Vec<u32>,
    pub(super) insts: Vec<Inst>,
    pub(super) entry: u32,
    pub model: u32,
    pub local_size: Option<[u32; 3]>,
    pub modes: FloatModes,
    pub(super) types: BTreeMap<u32, Type>,
    /// By id: the shape of a value's type.
    shapes: Vec<Option<Shape>>,
    pub(super) value_types: Vec<u32>,
    pub(super) constants: Vec<Value>,
    pub(super) functions: BTreeMap<u32, Function>,
    /// By id: the instruction of a label.
    pub(super) labels: Vec<u32>,
    marked: Vec<bool>,
    pub(super) variables: BTreeMap<u32, Variable>,
    member_names: BTreeMap<(u32, u32), Name>,
    pub(super) glsl: Option<u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct Variable {
    pub class: u32,
    pub of: u32,
    pub set: Option<u32>,
    pub binding: Option<u32>,
    pub name: Option<Name>,
    /// The constant it starts with.
    pub initial: Option<u32>,
}

impl Module {
    pub(super) fn operands(&self, at: usize) -> &[u32] {
        let Inst { start, len, .. } = self.insts[at];
        &self.words[start as usize..(start + len) as usize]
    }

    pub(super) fn ty(&self, id: u32) -> Result<&Type, NotFollowed> {
        self.types.get(&id).ok_or_else(|| NotFollowed { what: "an unknown type".to_string(), id })
    }

    /// The shape of the type `id`.
    pub(super) fn shape(&self, id: u32) -> Result<Shape, NotFollowed> {
        match self.shapes.get(id as usize).copied().flatten() {
            Some(shape) => Ok(shape),
            None => stop("a value that is no number or vector", id),
        }
    }

    /// The number the value `id` is made of.
    pub(super) fn num_of(&self, id: u32) -> Result<Num, NotFollowed> {
        Ok(self.shape(self.value_types[id as usize])?.num)
    }

    /// Whether `id` carries `NonUniform`.
    pub fn non_uniform(&self, id: u32) -> bool {
        self.marked[id as usize]
    }

    pub fn variables(&self) -> impl Iterator<Item = (u32, &Variable)> {
        self.variables.iter().map(|(&id, v)| (id, v))
    }

    /// The names of the members of the block `of`.
    pub(super) fn member_name(&self, block: u32, member: u32) -> Option<Name> {
        self.member_names.get(&(block, member)).copied()
    }

    /// Every instruction that can reach the outside, by its place in the module, whether a run gets there or not.
    pub fn accesses(&self) -> impl Iterator<Item = (u32, u16)> {
        self.insts.iter().enumerate().filter_map(|(at, inst)| {
            let through_pointer = |operand: usize| {
                let pointer = self.operands(at)[operand];
                matches!(
                    self.types.get(&self.value_types[pointer as usize]),
                    Some(Type::Pointer { class: storage::STORAGE_BUFFER | storage::UNIFORM | storage::PHYSICAL_STORAGE_BUFFER | storage::IMAGE, .. })
                )
            };
            let outside = match inst.op {
                op::LOAD => through_pointer(2),
                op::STORE | op::ATOMIC_STORE => through_pointer(0),
                op::ARRAY_LENGTH | op::IMAGE_WRITE => true,
                o if op::is_atomic(o) => through_pointer(2),
                o => (op::IMAGE_SAMPLE_IMPLICIT_LOD..=op::IMAGE_QUERY_SAMPLES).contains(&o) && o != op::IMAGE,
            };
            outside.then_some((at as u32, inst.op))
        })
    }
}

/// Decorations that are read here or say nothing about the values one lane computes.
const KNOWN_DECORATIONS: &[u32] = &[
    dec::BLOCK,
    dec::ARRAY_STRIDE,
    dec::BUILTIN,
    dec::NO_PERSPECTIVE,
    dec::FLAT,
    dec::CENTROID,
    dec::SAMPLE,
    dec::INVARIANT,
    dec::RESTRICT,
    dec::ALIASED,
    dec::VOLATILE,
    dec::COHERENT,
    dec::NON_WRITABLE,
    dec::NON_READABLE,
    dec::LOCATION,
    dec::COMPONENT,
    dec::INDEX,
    dec::BINDING,
    dec::DESCRIPTOR_SET,
    dec::OFFSET,
    dec::NO_CONTRACTION,
    dec::PER_PRIMITIVE_EXT,
    dec::PER_VERTEX_KHR,
    dec::NON_UNIFORM,
    dec::RESTRICT_POINTER,
    dec::ALIASED_POINTER,
];

const DERIVATIVE_GROUP_QUADS: u32 = 5289;
const DERIVATIVE_GROUP_LINEAR: u32 = 5290;
const DENORM_PRESERVE: u32 = 4459;
const DENORM_FLUSH_TO_ZERO: u32 = 4460;
const ROUNDING_MODE_RTE: u32 = 4462;

const KNOWN_MODES: &[u32] = &[
    exec_mode::ORIGIN_UPPER_LEFT,
    exec_mode::EARLY_FRAGMENT_TESTS,
    exec_mode::DEPTH_REPLACING,
    exec_mode::DEPTH_GREATER,
    exec_mode::DEPTH_LESS,
    exec_mode::LOCAL_SIZE,
    exec_mode::OUTPUT_VERTICES,
    exec_mode::SUBGROUP_UNIFORM_CONTROL_FLOW_KHR,
    exec_mode::SIGNED_ZERO_INF_NAN_PRESERVE,
    exec_mode::STENCIL_REF_REPLACING_EXT,
    exec_mode::QUAD_DERIVATIVES_KHR,
    exec_mode::OUTPUT_LINES_EXT,
    exec_mode::OUTPUT_PRIMITIVES_EXT,
    exec_mode::OUTPUT_TRIANGLES_EXT,
    exec_mode::PIXEL_INTERLOCK_ORDERED_EXT,
    exec_mode::MAXIMALLY_RECONVERGES_KHR,
    DERIVATIVE_GROUP_QUADS,
    DERIVATIVE_GROUP_LINEAR,
    DENORM_PRESERVE,
    DENORM_FLUSH_TO_ZERO,
    ROUNDING_MODE_RTE,
];

fn known_ext(number: u32) -> bool {
    use glsl_op::*;
    matches!(
        number,
        ROUND_EVEN
            | TRUNC
            | F_ABS
            | S_ABS
            | F_SIGN
            | S_SIGN
            | FLOOR
            | CEIL
            | FRACT
            | SIN
            | COS
            | POW
            | EXP2
            | LOG2
            | SQRT
            | INVERSE_SQRT
            | F_MIN
            | U_MIN
            | S_MIN
            | F_MAX
            | U_MAX
            | S_MAX
            | F_CLAMP
            | U_CLAMP
            | S_CLAMP
            | FMA
            | FREXP_STRUCT
            | LDEXP
            | PACK_HALF2X16
            | UNPACK_HALF2X16
            | FIND_I_LSB
            | FIND_S_MSB
            | FIND_U_MSB
            | INTERPOLATE_AT_CENTROID
            | INTERPOLATE_AT_SAMPLE
            | INTERPOLATE_AT_OFFSET
            | N_MIN
            | N_MAX
            | N_CLAMP
    )
}

/// The instructions [`super::eval`] follows. One outside this list anywhere in reachable code refuses the module.
pub(super) fn known_op(code: u16) -> bool {
    use op::*;
    matches!(
        code,
        NOP | LINE
            | extra_op::NO_LINE
            | FUNCTION
            | FUNCTION_PARAMETER
            | FUNCTION_END
            | FUNCTION_CALL
            | VARIABLE
            | IMAGE_TEXEL_POINTER
            | LOAD
            | STORE
            | ACCESS_CHAIN
            | IN_BOUNDS_ACCESS_CHAIN
            | ARRAY_LENGTH
            | VECTOR_EXTRACT_DYNAMIC
            | VECTOR_SHUFFLE
            | COMPOSITE_CONSTRUCT
            | COMPOSITE_EXTRACT
            | COMPOSITE_INSERT
            | COPY_OBJECT
            | SAMPLED_IMAGE
            | IMAGE_SAMPLE_IMPLICIT_LOD..=IMAGE_SAMPLE_DREF_EXPLICIT_LOD
            | IMAGE_FETCH..=IMAGE_WRITE
            | IMAGE_QUERY_SIZE_LOD..=IMAGE_QUERY_SAMPLES
            | CONVERT_F_TO_U..=F_CONVERT
            | CONVERT_PTR_TO_U
            | CONVERT_U_TO_PTR
            | BITCAST
            | S_NEGATE..=U_DIV
            | F_DIV
            | U_MOD
            | I_ADD_CARRY..=S_MUL_EXTENDED
            | ANY..=IS_INF
            | LOGICAL_EQUAL..=F_UNORD_GREATER_THAN_EQUAL
            | SHIFT_RIGHT_LOGICAL..=BIT_COUNT
            | CONTROL_BARRIER
            | MEMORY_BARRIER
            | ATOMIC_LOAD..=ATOMIC_COMPARE_EXCHANGE
            | ATOMIC_I_INCREMENT..=ATOMIC_XOR
            | ATOMIC_F_MIN_EXT
            | ATOMIC_F_MAX_EXT
            | ATOMIC_F_ADD_EXT
            | PHI..=SWITCH
            | KILL..=UNREACHABLE
            | GROUP_NON_UNIFORM_ELECT..=GROUP_NON_UNIFORM_SHUFFLE_XOR
            | GROUP_NON_UNIFORM_I_ADD..=GROUP_NON_UNIFORM_QUAD_SWAP
            | SET_MESH_OUTPUTS_EXT
            | BEGIN_INVOCATION_INTERLOCK_EXT
            | END_INVOCATION_INTERLOCK_EXT
            | DEMOTE_TO_HELPER_INVOCATION
            | IS_HELPER_INVOCATION_EXT
            | EXT_INST
    )
}

fn number(index: &ModuleIndex<'_>, id: u32) -> Option<Num> {
    Some(match *index.types.get(&id)? {
        SpvType::Bool => Num::Bool,
        SpvType::Int { width, .. } => Num::Int(width),
        SpvType::Float { width } => Num::Float(width),
        _ => return None,
    })
}

fn convert_type(index: &ModuleIndex<'_>, id: u32, ty: &SpvType) -> Result<Type, NotFollowed> {
    if let Some(num) = number(index, id) {
        if !matches!(num, Num::Bool | Num::Int(8 | 16 | 32 | 64) | Num::Float(16 | 32 | 64)) {
            return stop(format!("a number of {} bits", num.bits()), id);
        }
        return Ok(Type::Number(Shape { num, count: None }));
    }
    let stride = index.decoration_literal(id, dec::ARRAY_STRIDE);
    Ok(match ty {
        SpvType::Void => Type::Void,
        SpvType::Vector { elem, count } if (2..=4).contains(count) => match number(index, *elem) {
            Some(num) => Type::Number(Shape { num, count: Some(*count) }),
            None => return stop("a vector of no numbers", id),
        },
        SpvType::Image(image) => {
            let Some(texel) = number(index, image.sampled_type) else { return stop("an image of no numbers", id) };
            let signed = index.int_type(image.sampled_type).is_some_and(|(_, signed)| signed);
            let &crate::spirv::SpvImageType { dim, arrayed, multisampled, sampled, format, .. } = image;
            Type::Image(ImageType { texel, signed, dim, arrayed, multisampled, sampled, format })
        }
        SpvType::Sampler => Type::Sampler,
        SpvType::SampledImage { .. } => Type::SampledImage,
        SpvType::Array { elem, len_const } => match index.const_u32(*len_const) {
            Some(len) => Type::Array { of: *elem, len, stride },
            None => return stop("an array without a literal length", id),
        },
        SpvType::RuntimeArray { elem } => Type::RuntimeArray { of: *elem, stride },
        SpvType::Struct { fields } => Type::Struct {
            fields: fields.iter().zip(0..).map(|(&f, i)| (f, index.member_offset(id, i))).collect(),
        },
        SpvType::Pointer { storage_class, pointee } => Type::Pointer { class: *storage_class, to: *pointee },
        SpvType::Function { .. } => Type::Function,
        other => return stop(format!("the type {other:?}"), id),
    })
}

fn constant(index: &ModuleIndex<'_>, types: &BTreeMap<u32, Type>, id: u32, depth: u32) -> Result<Value, NotFollowed> {
    if depth > 8 {
        return stop("a constant nested too deep", id);
    }
    match index.constants.get(&id) {
        Some(SpvConst::Bool(b)) => Ok(Value::Bits(u64::from(*b))),
        Some(SpvConst::Int { width, bits, .. } | SpvConst::Float { width, bits }) => Ok(Value::Bits(bits & Num::Int(*width).mask())),
        Some(SpvConst::Null { type_id }) => zero(types, *type_id, depth),
        Some(SpvConst::Composite { type_id, constituents }) => {
            let parts: Vec<Value> = constituents.iter().map(|&c| constant(index, types, c, depth + 1)).collect::<Result<_, _>>()?;
            match types.get(type_id) {
                Some(Type::Number(_)) => Value::vector_of(&parts).map_or_else(|| stop("a vector constant of no numbers", id), Ok),
                _ => Ok(Value::Many(parts)),
            }
        }
        other => stop(format!("the constant {other:?}"), id),
    }
}

/// All zeros of a type.
pub(super) fn zero(types: &BTreeMap<u32, Type>, id: u32, depth: u32) -> Result<Value, NotFollowed> {
    if depth > 8 {
        return stop("a type nested too deep", id);
    }
    Ok(match types.get(&id) {
        Some(Type::Number(Shape { count: None, .. })) => Value::Bits(0),
        Some(Type::Number(Shape { count: Some(n), .. })) => Value::Vector(*n as u8, [0; 4]),
        Some(Type::Array { of, len, .. }) => Value::Many(vec![zero(types, *of, depth + 1)?; *len as usize]),
        Some(Type::Struct { fields }) => {
            Value::Many(fields.iter().map(|&(f, _)| zero(types, f, depth + 1)).collect::<Result<_, _>>()?)
        }
        other => return stop(format!("a zero of the type {other:?}"), id),
    })
}

fn name_of(literal: impl Fn(u32) -> Option<u32>) -> Option<Name> {
    literal(dec::BUILTIN).map(Name::BuiltIn).or_else(|| {
        literal(dec::LOCATION).map(|location| Name::Location { location, component: literal(dec::COMPONENT).unwrap_or(0) })
    })
}

fn variable(index: &ModuleIndex<'_>, types: &BTreeMap<u32, Type>, v: &crate::spirv::SpvVariable) -> Result<Variable, NotFollowed> {
    let Some(&Type::Pointer { class, to: of }) = types.get(&v.result_type) else {
        return stop("a variable that is no pointer", v.id);
    };
    let name = match class {
        storage::INPUT | storage::OUTPUT => Some(
            name_of(|d| index.decoration_literal(v.id, d)).unwrap_or(Name::Block(v.id)),
        ),
        storage::UNIFORM_CONSTANT
        | storage::UNIFORM
        | storage::STORAGE_BUFFER
        | storage::WORKGROUP
        | storage::PRIVATE
        | storage::FUNCTION
        | storage::PUSH_CONSTANT => None,
        other => return stop(format!("a variable of storage class {other}"), v.id),
    };
    Ok(Variable { class, of, set: index.descriptor_set(v.id), binding: index.binding(v.id), name, initial: v.initializer })
}

pub fn parse(words: &[u32]) -> Result<Module, NotFollowed> {
    let index = ModuleIndex::build(words).map_err(|e| NotFollowed { what: format!("a malformed module: {e}"), id: 0 })?;
    let bound = index.header.bound as usize;
    let [entry] = &index.entry_points[..] else { return stop("more or less than one entry point", 0) };
    for (&id, list) in &index.decorations {
        if let Some(d) = list.iter().find(|d| !KNOWN_DECORATIONS.contains(&d.decoration)) {
            return stop(format!("the decoration {}", d.decoration), id);
        }
    }
    let mut member_names = BTreeMap::new();
    for (&(block, member), list) in &index.member_decorations {
        if let Some(d) = list.iter().find(|d| !KNOWN_DECORATIONS.contains(&d.decoration)) {
            return stop(format!("the member decoration {}", d.decoration), block);
        }
        let literal = |wanted| list.iter().find(|d| d.decoration == wanted).and_then(|d| d.literals.first().copied());
        if let Some(name) = name_of(literal) {
            member_names.insert((block, member), name);
        }
    }

    let (mut modes, mut local_size) = (FloatModes::default(), None);
    for mode in index.execution_modes_for(entry.func_id) {
        match (mode.mode, &mode.operands[..]) {
            (exec_mode::LOCAL_SIZE, &[x, y, z]) => local_size = Some([x, y, z]),
            (DENORM_FLUSH_TO_ZERO, &[32]) => modes.flush32 = true,
            (DENORM_FLUSH_TO_ZERO, _) => return stop("denormals of another width than 32 flushed", entry.func_id),
            (known, _) if KNOWN_MODES.contains(&known) && !mode.is_id_form => {}
            (other, _) => return stop(format!("the execution mode {other}"), entry.func_id),
        }
    }

    let mut types = BTreeMap::new();
    for (&id, ty) in &index.types {
        types.insert(id, convert_type(&index, id, ty)?);
    }
    let mut shapes = vec![None; bound];
    for (&id, ty) in &types {
        if let Type::Number(shape) = ty {
            shapes[id as usize] = Some(*shape);
        }
    }
    let mut value_types = vec![0; bound];
    for (&id, def) in &index.defs {
        value_types[id as usize] = def.result_type.unwrap_or(0);
    }
    let mut constants = vec![Value::Unset; bound];
    for &id in index.constants.keys() {
        constants[id as usize] = constant(&index, &types, id, 0)?;
    }
    let mut marked = vec![false; bound];
    for (&id, list) in &index.decorations {
        marked[id as usize] = list.iter().any(|d| d.decoration == dec::NON_UNIFORM);
    }

    let mut glsl = None;
    for (&id, name) in &index.ext_inst_imports {
        if name != "GLSL.std.450" {
            return stop(format!("the instruction set {name:?}"), id);
        }
        glsl = Some(id);
    }

    let reachable = index.reachable_functions();
    let (mut insts, mut functions, mut labels) = (Vec::new(), BTreeMap::new(), vec![u32::MAX; bound]);
    for function in index.functions.iter().filter(|f| reachable.contains(&f.id)) {
        for inst in index.function_instructions(function) {
            let id = crate::spirv::result_type_and_id(inst.opcode, inst.operands).1.unwrap_or(0);
            if !known_op(inst.opcode) {
                return stop(format!("the instruction {}", inst.opcode), id);
            }
            if inst.opcode == op::EXT_INST && !known_ext(inst.operands[3]) {
                return stop(format!("the extended instruction {}", inst.operands[3]), id);
            }
            if inst.opcode == op::LABEL {
                labels[inst.operands[0] as usize] = insts.len() as u32;
            }
            insts.push(Inst { op: inst.opcode, start: inst.word_offset as u32 + 1, len: inst.operands.len() as u32 });
            if inst.opcode == op::FUNCTION {
                functions.insert(function.id, Function { start: insts.len() as u32 });
            }
        }
    }
    let variables = index.variables.iter().map(|v| Ok((v.id, variable(&index, &types, v)?))).collect::<Result<_, _>>()?;
    Ok(Module {
        words: words.to_vec(),
        insts,
        entry: entry.func_id,
        model: entry.exec_model,
        local_size,
        modes,
        types,
        shapes,
        value_types,
        constants,
        functions,
        labels,
        marked,
        variables,
        member_names,
        glsl,
    })
}

/// The masks of a subgroup of which only `lane` is known.
pub(super) fn lane_mask(built_in: u32, lane: u32) -> Option<u64> {
    let eq = 1u64 << (lane & 63);
    Some(match built_in {
        builtin::SUBGROUP_EQ_MASK => eq,
        builtin::SUBGROUP_LT_MASK => eq - 1,
        builtin::SUBGROUP_LE_MASK => eq | (eq - 1),
        builtin::SUBGROUP_GE_MASK => !(eq - 1),
        builtin::SUBGROUP_GT_MASK => !(eq | (eq - 1)),
        _ => return None,
    })
}
