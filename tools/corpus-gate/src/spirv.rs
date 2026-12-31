use vesuvite_shader::emit_spirv::types::{dec, op, storage};
use std::collections::{HashMap, HashSet};
use std::fmt;

pub const MAGIC: u32 = 0x0723_0203;
pub const MIN_VERSION: u32 = 0x0001_0000;
pub const MAX_VERSION: u32 = 0x0001_0600;

pub mod extra_op {
    pub const TYPE_OPAQUE: u16 = 31;
    pub const TYPE_FORWARD_POINTER: u16 = 39;
    pub const SPEC_CONSTANT_TRUE: u16 = 48;
    pub const SPEC_CONSTANT_FALSE: u16 = 49;
    pub const SPEC_CONSTANT: u16 = 50;
    pub const SPEC_CONSTANT_COMPOSITE: u16 = 51;
    pub const SPEC_CONSTANT_OP: u16 = 52;
    pub const PTR_ACCESS_CHAIN: u16 = 67;
    pub const IN_BOUNDS_PTR_ACCESS_CHAIN: u16 = 70;
    pub const EMIT_STREAM_VERTEX: u16 = 220;
    pub const END_STREAM_PRIMITIVE: u16 = 221;
    pub const LIFETIME_START: u16 = 256;
    pub const LIFETIME_STOP: u16 = 257;
    pub const NO_LINE: u16 = 317;
    pub const TYPE_PIPE_STORAGE: u16 = 322;
    pub const TYPE_NAMED_BARRIER: u16 = 327;
    pub const MODULE_PROCESSED: u16 = 330;
    pub const EXECUTION_MODE_ID: u16 = 331;
    pub const DECORATE_ID: u16 = 332;
    pub const TERMINATE_INVOCATION: u16 = 4416;
    pub const TRACE_RAY_KHR: u16 = 4445;
    pub const EXECUTE_CALLABLE_KHR: u16 = 4446;
    pub const IGNORE_INTERSECTION_KHR: u16 = 4448;
    pub const TERMINATE_RAY_KHR: u16 = 4449;
    pub const TYPE_COOPERATIVE_MATRIX_KHR: u16 = 4456;
    pub const EMIT_MESH_TASKS_EXT: u16 = 5294;
    pub const WRITE_PACKED_PRIMITIVE_INDICES_4X8_NV: u16 = 5299;
    pub const ASSUME_TRUE_KHR: u16 = 5630;
    pub const DECORATE_STRING: u16 = 5632;
    pub const MEMBER_DECORATE_STRING: u16 = 5633;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpvError {
    TooShort { len: usize },
    BadMagic(u32),
    BadVersion(u32),
    ZeroBound,
    NonZeroSchema(u32),
    ZeroWordCount { word_offset: usize },
    TruncatedInstruction { word_offset: usize, opcode: u16, word_count: usize, remaining: usize },
    InvalidId { word_offset: usize, id: u32, bound: u32 },
    DuplicateId { word_offset: usize, id: u32 },
    UnterminatedString { word_offset: usize, opcode: u16 },
    InvalidStringPadding { word_offset: usize, opcode: u16 },
    InvalidUtf8 { word_offset: usize, opcode: u16 },
    TrailingStringWords { word_offset: usize, opcode: u16 },
    MalformedInstruction { word_offset: usize, opcode: u16, detail: &'static str },
    ConflictingDecoration { target: u32, decoration: u32, first: u32, second: u32 },
    TypeCycle { type_id: u32 },
    UnclosedFunction { func_id: u32, word_offset: usize },
    UnexpectedFunctionEnd { word_offset: usize },
    NestedFunction { func_id: u32, word_offset: usize },
}

impl fmt::Display for SpvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort { len } => write!(f, "SPIR-V stream too short: {len} words (need >= 5)"),
            Self::BadMagic(m) => write!(f, "invalid SPIR-V magic {m:#010x}"),
            Self::BadVersion(v) => write!(f, "invalid SPIR-V version {v:#010x}"),
            Self::ZeroBound => write!(f, "SPIR-V ID bound must be non-zero"),
            Self::NonZeroSchema(s) => write!(f, "SPIR-V schema must be 0, got {s}"),
            Self::ZeroWordCount { word_offset } => write!(f, "word {word_offset}: instruction word count is 0"),
            Self::TruncatedInstruction { word_offset, opcode, word_count, remaining } => write!(
                f,
                "word {word_offset}: opcode {opcode} claims {word_count} words with only {remaining} remaining"
            ),
            Self::InvalidId { word_offset, id, bound } => {
                write!(f, "word {word_offset}: ID {id} outside 1..{bound}")
            }
            Self::DuplicateId { word_offset, id } => write!(f, "word {word_offset}: duplicate result ID {id}"),
            Self::UnterminatedString { word_offset, opcode } => {
                write!(f, "word {word_offset}: opcode {opcode} has unterminated literal string")
            }
            Self::InvalidStringPadding { word_offset, opcode } => {
                write!(f, "word {word_offset}: opcode {opcode} has non-zero NUL padding in literal string")
            }
            Self::InvalidUtf8 { word_offset, opcode } => {
                write!(f, "word {word_offset}: opcode {opcode} has invalid UTF-8 literal string")
            }
            Self::TrailingStringWords { word_offset, opcode } => {
                write!(f, "word {word_offset}: opcode {opcode} has trailing words after literal string")
            }
            Self::MalformedInstruction { word_offset, opcode, detail } => {
                write!(f, "word {word_offset}: malformed opcode {opcode}: {detail}")
            }
            Self::ConflictingDecoration { target, decoration, first, second } => write!(
                f,
                "target %{target} has conflicting decoration {decoration}: {first} vs {second}"
            ),
            Self::TypeCycle { type_id } => write!(f, "type cycle involving %{type_id}"),
            Self::UnclosedFunction { func_id, word_offset } => {
                write!(f, "word {word_offset}: function %{func_id} missing OpFunctionEnd")
            }
            Self::UnexpectedFunctionEnd { word_offset } => {
                write!(f, "word {word_offset}: OpFunctionEnd outside OpFunction")
            }
            Self::NestedFunction { func_id, word_offset } => {
                write!(f, "word {word_offset}: nested OpFunction %{func_id} before OpFunctionEnd")
            }
        }
    }
}

impl std::error::Error for SpvError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpvHeader {
    pub version: u32,
    pub generator: u32,
    pub bound: u32,
    pub schema: u32,
}

impl SpvHeader {
    pub const fn version_major_minor(self) -> (u8, u8) {
        (((self.version >> 16) & 0xFF) as u8, ((self.version >> 8) & 0xFF) as u8)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inst<'a> {
    pub word_offset: usize,
    pub opcode: u16,
    pub operands: &'a [u32],
}

impl Inst<'_> {
    pub fn copied_or_broadcast_value(&self) -> Option<u32> {
        match (self.opcode, self.operands) {
            (op::COPY_OBJECT, [_, _, value, ..])
            | (op::GROUP_NON_UNIFORM_QUAD_BROADCAST, [_, _, _, value, _, ..]) => Some(*value),
            _ => None,
        }
    }

    pub fn forwarded_value(&self) -> Option<u32> {
        match (self.opcode, self.operands) {
            (op::BITCAST, [_, _, value, ..]) => Some(*value),
            _ => self.copied_or_broadcast_value(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Instructions<'a> {
    header: SpvHeader,
    words: &'a [u32],
    inst_count: usize,
}

impl<'a> Instructions<'a> {
    pub const fn header(&self) -> SpvHeader {
        self.header
    }

    pub const fn words(&self) -> &'a [u32] {
        self.words
    }

    pub const fn len(&self) -> usize {
        self.inst_count
    }

    pub const fn is_empty(&self) -> bool {
        self.inst_count == 0
    }

    pub const fn iter(&self) -> InstIter<'a> {
        InstIter { words: self.words, pos: 5 }
    }
}

impl<'a> IntoIterator for Instructions<'a> {
    type Item = Inst<'a>;
    type IntoIter = InstIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &Instructions<'a> {
    type Item = Inst<'a>;
    type IntoIter = InstIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[derive(Debug, Clone)]
pub struct InstIter<'a> {
    words: &'a [u32],
    pos: usize,
}

impl<'a> Iterator for InstIter<'a> {
    type Item = Inst<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.words.len() {
            return None;
        }
        let word_offset = self.pos;
        let head = self.words[word_offset];
        let wc = (head >> 16) as usize;
        let opcode = (head & 0xFFFF) as u16;
        let operands = &self.words[word_offset + 1..word_offset + wc];
        self.pos += wc;
        Some(Inst { word_offset, opcode, operands })
    }
}

pub fn decode_string(words: &[u32], word_offset: usize, opcode: u16) -> Result<(String, usize), SpvError> {
    if words.is_empty() {
        return Err(SpvError::UnterminatedString { word_offset, opcode });
    }
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for (idx, &word) in words.iter().enumerate() {
        let raw = word.to_le_bytes();
        if let Some(nul) = raw.iter().position(|&b| b == 0) {
            if raw[nul + 1..].iter().any(|&b| b != 0) {
                return Err(SpvError::InvalidStringPadding { word_offset, opcode });
            }
            bytes.extend_from_slice(&raw[..nul]);
            let text = String::from_utf8(bytes).map_err(|_| SpvError::InvalidUtf8 { word_offset, opcode })?;
            return Ok((text, idx + 1));
        }
        bytes.extend_from_slice(&raw);
    }
    Err(SpvError::UnterminatedString { word_offset, opcode })
}

fn decode_exact_string(words: &[u32], word_offset: usize, opcode: u16) -> Result<String, SpvError> {
    let (text, consumed) = decode_string(words, word_offset, opcode)?;
    if consumed != words.len() {
        return Err(SpvError::TrailingStringWords { word_offset, opcode });
    }
    Ok(text)
}

fn validate_inst_strings(inst: Inst<'_>) -> Result<(), SpvError> {
    match inst.opcode {
        op::EXTENSION | op::SOURCE_EXTENSION | op::SOURCE_CONTINUED | extra_op::MODULE_PROCESSED => {
            decode_exact_string(inst.operands, inst.word_offset, inst.opcode)?;
        }
        op::EXT_INST_IMPORT | op::NAME | op::STRING | extra_op::TYPE_OPAQUE => {
            if inst.operands.len() < 2 {
                return Err(SpvError::MalformedInstruction {
                    word_offset: inst.word_offset,
                    opcode: inst.opcode,
                    detail: "missing target or literal string",
                });
            }
            decode_exact_string(&inst.operands[1..], inst.word_offset, inst.opcode)?;
        }
        op::MEMBER_NAME => {
            if inst.operands.len() < 3 {
                return Err(SpvError::MalformedInstruction {
                    word_offset: inst.word_offset,
                    opcode: inst.opcode,
                    detail: "missing type, member, or literal string",
                });
            }
            decode_exact_string(&inst.operands[2..], inst.word_offset, inst.opcode)?;
        }
        op::ENTRY_POINT => {
            if inst.operands.len() < 3 {
                return Err(SpvError::MalformedInstruction {
                    word_offset: inst.word_offset,
                    opcode: inst.opcode,
                    detail: "missing execution model, entry point ID, or name",
                });
            }
            decode_string(&inst.operands[2..], inst.word_offset, inst.opcode)?;
        }
        op::SOURCE => {
            if inst.operands.len() < 2 {
                return Err(SpvError::MalformedInstruction {
                    word_offset: inst.word_offset,
                    opcode: inst.opcode,
                    detail: "missing source language or version",
                });
            }
            if inst.operands.len() >= 4 {
                decode_exact_string(&inst.operands[3..], inst.word_offset, inst.opcode)?;
            }
        }
        extra_op::DECORATE_STRING => {
            if inst.operands.len() < 3 {
                return Err(SpvError::MalformedInstruction {
                    word_offset: inst.word_offset,
                    opcode: inst.opcode,
                    detail: "missing target, decoration, or literal string",
                });
            }
            decode_string(&inst.operands[2..], inst.word_offset, inst.opcode)?;
        }
        extra_op::MEMBER_DECORATE_STRING => {
            if inst.operands.len() < 4 {
                return Err(SpvError::MalformedInstruction {
                    word_offset: inst.word_offset,
                    opcode: inst.opcode,
                    detail: "missing struct, member, decoration, or literal string",
                });
            }
            decode_string(&inst.operands[3..], inst.word_offset, inst.opcode)?;
        }
        _ => {}
    }
    Ok(())
}

pub fn walk(words: &[u32]) -> Result<Instructions<'_>, SpvError> {
    if words.len() < 5 {
        return Err(SpvError::TooShort { len: words.len() });
    }
    if words[0] != MAGIC {
        return Err(SpvError::BadMagic(words[0]));
    }
    let version = words[1];
    if !(MIN_VERSION..=MAX_VERSION).contains(&version) || (version & 0xFF00_00FF) != 0 {
        return Err(SpvError::BadVersion(version));
    }
    let bound = words[3];
    if bound == 0 {
        return Err(SpvError::ZeroBound);
    }
    if words[4] != 0 {
        return Err(SpvError::NonZeroSchema(words[4]));
    }
    let header = SpvHeader { version, generator: words[2], bound, schema: words[4] };
    let mut pos = 5usize;
    let mut inst_count = 0usize;
    while pos < words.len() {
        let head = words[pos];
        let wc = (head >> 16) as usize;
        let opcode = (head & 0xFFFF) as u16;
        if wc == 0 {
            return Err(SpvError::ZeroWordCount { word_offset: pos });
        }
        if wc > words.len() - pos {
            return Err(SpvError::TruncatedInstruction {
                word_offset: pos,
                opcode,
                word_count: wc,
                remaining: words.len() - pos,
            });
        }
        let inst = Inst { word_offset: pos, opcode, operands: &words[pos + 1..pos + wc] };
        validate_inst_strings(inst)?;
        pos += wc;
        inst_count += 1;
    }
    Ok(Instructions { header, words, inst_count })
}

pub fn result_type_and_id(opcode: u16, operands: &[u32]) -> (Option<u32>, Option<u32>) {
    match opcode {
        op::NOP
        | op::SOURCE_CONTINUED
        | op::SOURCE
        | op::SOURCE_EXTENSION
        | op::NAME
        | op::MEMBER_NAME
        | op::LINE
        | extra_op::NO_LINE
        | extra_op::MODULE_PROCESSED
        | op::EXTENSION
        | op::MEMORY_MODEL
        | op::ENTRY_POINT
        | op::EXECUTION_MODE
        | extra_op::EXECUTION_MODE_ID
        | op::CAPABILITY
        | extra_op::TYPE_FORWARD_POINTER
        | op::FUNCTION_END
        | op::STORE
        | op::COPY_MEMORY
        | op::COPY_MEMORY_SIZED
        | op::DECORATE
        | op::MEMBER_DECORATE
        | op::GROUP_DECORATE
        | op::GROUP_MEMBER_DECORATE
        | extra_op::DECORATE_ID
        | extra_op::DECORATE_STRING
        | extra_op::MEMBER_DECORATE_STRING
        | op::IMAGE_WRITE
        | op::EMIT_VERTEX
        | op::END_PRIMITIVE
        | extra_op::EMIT_STREAM_VERTEX
        | extra_op::END_STREAM_PRIMITIVE
        | op::CONTROL_BARRIER
        | op::MEMORY_BARRIER
        | op::ATOMIC_STORE
        | op::ATOMIC_FLAG_CLEAR
        | op::LOOP_MERGE
        | op::SELECTION_MERGE
        | op::BRANCH
        | op::BRANCH_CONDITIONAL
        | op::SWITCH
        | op::KILL
        | op::RETURN
        | op::RETURN_VALUE
        | op::UNREACHABLE
        | extra_op::LIFETIME_START
        | extra_op::LIFETIME_STOP
        | op::RAY_QUERY_INITIALIZE_KHR
        | op::RAY_QUERY_TERMINATE_KHR
        | op::RAY_QUERY_GENERATE_INTERSECTION_KHR
        | op::RAY_QUERY_CONFIRM_INTERSECTION_KHR
        | op::SET_MESH_OUTPUTS_EXT
        | extra_op::EMIT_MESH_TASKS_EXT
        | extra_op::WRITE_PACKED_PRIMITIVE_INDICES_4X8_NV
        | op::BEGIN_INVOCATION_INTERLOCK_EXT
        | op::END_INVOCATION_INTERLOCK_EXT
        | op::DEMOTE_TO_HELPER_INVOCATION
        | extra_op::TERMINATE_INVOCATION
        | extra_op::TRACE_RAY_KHR
        | extra_op::EXECUTE_CALLABLE_KHR
        | extra_op::IGNORE_INTERSECTION_KHR
        | extra_op::TERMINATE_RAY_KHR
        | extra_op::ASSUME_TRUE_KHR => (None, None),
        op::STRING
        | op::EXT_INST_IMPORT
        | op::DECORATION_GROUP
        | op::LABEL
        | 19..=38
        | extra_op::TYPE_PIPE_STORAGE
        | extra_op::TYPE_NAMED_BARRIER
        | extra_op::TYPE_COOPERATIVE_MATRIX_KHR
        | op::TYPE_RAY_QUERY_KHR
        | op::TYPE_ACCELERATION_STRUCTURE_KHR => (None, operands.first().copied()),
        _ => (operands.first().copied(), operands.get(1).copied()),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CapabilityDecl {
    pub inst_idx: usize,
    pub capability: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtensionDecl {
    pub inst_idx: usize,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryPoint {
    pub inst_idx: usize,
    pub exec_model: u32,
    pub func_id: u32,
    pub name: String,
    pub interfaces: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionModeDecl {
    pub inst_idx: usize,
    pub target: u32,
    pub mode: u32,
    pub is_id_form: bool,
    pub operands: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decoration {
    pub inst_idx: usize,
    pub decoration: u32,
    pub literals: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpvScalar {
    Float(u32),
    Uint(u32),
    Sint(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpvImageType {
    pub sampled_type: u32,
    pub dim: u32,
    pub depth: u32,
    pub arrayed: bool,
    pub multisampled: bool,
    pub sampled: u32,
    pub format: u32,
    pub access_qualifier: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpvType {
    Void,
    Bool,
    Int { width: u32, signed: bool },
    Float { width: u32 },
    Vector { elem: u32, count: u32 },
    Matrix { col_ty: u32, cols: u32 },
    Image(SpvImageType),
    Sampler,
    SampledImage { image_ty: u32 },
    Array { elem: u32, len_const: u32 },
    RuntimeArray { elem: u32 },
    Struct { fields: Vec<u32> },
    Pointer { storage_class: u32, pointee: u32 },
    Function { ret: u32, params: Vec<u32> },
    AccelerationStructure,
    RayQuery,
    Opaque { name: String },
    Other { opcode: u16 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpvConst {
    Bool(bool),
    Int { width: u32, signed: bool, bits: u64 },
    Float { width: u32, bits: u64 },
    Null { type_id: u32 },
    Composite { type_id: u32, constituents: Vec<u32> },
    Spec { opcode: u16, type_id: u32 },
    Raw { type_id: u32, words: Vec<u32> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpvVariable {
    pub inst_idx: usize,
    pub id: u32,
    pub result_type: u32,
    pub storage_class: u32,
    pub initializer: Option<u32>,
    pub is_global: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpvFunction {
    pub id: u32,
    pub result_type: u32,
    pub func_control: u32,
    pub func_type: u32,
    pub start_inst: usize,
    pub end_inst: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpvDef {
    pub inst_idx: usize,
    pub opcode: u16,
    pub result_type: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnwrappedDescriptorType {
    pub storage_class: Option<u32>,
    pub is_array: bool,
    pub is_runtime_array: bool,
    pub array_lengths: Vec<Option<u32>>,
    pub leaf_type_id: u32,
}

#[derive(Debug, Clone)]
pub struct ModuleIndex<'a> {
    pub header: SpvHeader,
    words: &'a [u32],
    pub instructions: Vec<Inst<'a>>,
    pub capabilities: Vec<CapabilityDecl>,
    pub extensions: Vec<ExtensionDecl>,
    pub ext_inst_imports: HashMap<u32, String>,
    pub memory_model: Option<(u32, u32)>,
    pub entry_points: Vec<EntryPoint>,
    pub execution_modes: Vec<ExecutionModeDecl>,
    pub decorations: HashMap<u32, Vec<Decoration>>,
    pub member_decorations: HashMap<(u32, u32), Vec<Decoration>>,
    pub bindings: HashMap<u32, u32>,
    pub descriptor_sets: HashMap<u32, u32>,
    pub forward_pointers: HashMap<u32, u32>,
    pub types: HashMap<u32, SpvType>,
    pub constants: HashMap<u32, SpvConst>,
    pub variables: Vec<SpvVariable>,
    pub var_by_id: HashMap<u32, usize>,
    pub functions: Vec<SpvFunction>,
    pub func_by_id: HashMap<u32, usize>,
    pub defs: HashMap<u32, SpvDef>,
}

type GroupDecorate = (u32, Vec<u32>);
type GroupMemberDecorate = (u32, Vec<(u32, u32)>);
type BindingIndex = (HashMap<u32, u32>, HashMap<u32, u32>);

struct PendingConst {
    word_offset: usize,
    type_id: u32,
    result_id: u32,
    literal_words: Vec<u32>,
}

struct OpenFunction {
    id: u32,
    result_type: u32,
    func_control: u32,
    func_type: u32,
    start_inst: usize,
    word_offset: usize,
}

impl<'a> ModuleIndex<'a> {
    pub fn build(words: &'a [u32]) -> Result<Self, SpvError> {
        let insts = walk(words)?;
        Self::from_instructions(insts)
    }

    pub fn from_instructions(insts: Instructions<'a>) -> Result<Self, SpvError> {
        let header = insts.header();
        let mut instructions = Vec::with_capacity(insts.len());
        let mut capabilities = Vec::new();
        let mut extensions = Vec::new();
        let mut ext_inst_imports = HashMap::new();
        let mut memory_model = None;
        let mut entry_points = Vec::new();
        let mut execution_modes = Vec::new();
        let mut decorations: HashMap<u32, Vec<Decoration>> = HashMap::new();
        let mut member_decorations: HashMap<(u32, u32), Vec<Decoration>> = HashMap::new();
        let mut group_decorates: Vec<GroupDecorate> = Vec::new();
        let mut group_member_decorates: Vec<GroupMemberDecorate> = Vec::new();
        let mut forward_pointers = HashMap::new();
        let mut types = HashMap::new();
        let mut constants = HashMap::new();
        let mut pending_consts = Vec::new();
        let mut variables = Vec::new();
        let mut var_by_id = HashMap::new();
        let mut functions = Vec::new();
        let mut func_by_id = HashMap::new();
        let mut defs = HashMap::new();
        let mut open_func: Option<OpenFunction> = None;

        for (inst_idx, inst) in insts.iter().enumerate() {
            instructions.push(inst);
            let (res_ty, res_id) = result_type_and_id(inst.opcode, inst.operands);
            if let Some(id) = res_id {
                if id == 0 || id >= header.bound {
                    return Err(SpvError::InvalidId {
                        word_offset: inst.word_offset,
                        id,
                        bound: header.bound,
                    });
                }
                if defs.insert(id, SpvDef { inst_idx, opcode: inst.opcode, result_type: res_ty }).is_some() {
                    return Err(SpvError::DuplicateId { word_offset: inst.word_offset, id });
                }
            }

            match inst.opcode {
                op::CAPABILITY => {
                    if inst.operands.len() != 1 {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpCapability requires exactly 1 operand",
                        });
                    }
                    capabilities.push(CapabilityDecl { inst_idx, capability: inst.operands[0] });
                }
                op::EXTENSION => {
                    let name = decode_exact_string(inst.operands, inst.word_offset, inst.opcode)?;
                    extensions.push(ExtensionDecl { inst_idx, name });
                }
                op::EXT_INST_IMPORT => {
                    let name = decode_exact_string(&inst.operands[1..], inst.word_offset, inst.opcode)?;
                    ext_inst_imports.insert(inst.operands[0], name);
                }
                op::MEMORY_MODEL => {
                    if inst.operands.len() != 2 {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpMemoryModel requires exactly 2 operands",
                        });
                    }
                    memory_model = Some((inst.operands[0], inst.operands[1]));
                }
                op::ENTRY_POINT => {
                    let (name, consumed) = decode_string(&inst.operands[2..], inst.word_offset, inst.opcode)?;
                    let interfaces = inst.operands[2 + consumed..].to_vec();
                    entry_points.push(EntryPoint {
                        inst_idx,
                        exec_model: inst.operands[0],
                        func_id: inst.operands[1],
                        name,
                        interfaces,
                    });
                }
                op::EXECUTION_MODE | extra_op::EXECUTION_MODE_ID => {
                    if inst.operands.len() < 2 {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpExecutionMode requires at least 2 operands",
                        });
                    }
                    execution_modes.push(ExecutionModeDecl {
                        inst_idx,
                        target: inst.operands[0],
                        mode: inst.operands[1],
                        is_id_form: inst.opcode == extra_op::EXECUTION_MODE_ID,
                        operands: inst.operands[2..].to_vec(),
                    });
                }
                op::DECORATE | extra_op::DECORATE_ID => {
                    if inst.operands.len() < 2 {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpDecorate requires at least 2 operands",
                        });
                    }
                    decorations.entry(inst.operands[0]).or_default().push(Decoration {
                        inst_idx,
                        decoration: inst.operands[1],
                        literals: inst.operands[2..].to_vec(),
                    });
                }
                op::MEMBER_DECORATE => {
                    if inst.operands.len() < 3 {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpMemberDecorate requires at least 3 operands",
                        });
                    }
                    member_decorations.entry((inst.operands[0], inst.operands[1])).or_default().push(Decoration {
                        inst_idx,
                        decoration: inst.operands[2],
                        literals: inst.operands[3..].to_vec(),
                    });
                }
                op::GROUP_DECORATE => {
                    if inst.operands.is_empty() {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpGroupDecorate requires a decoration group ID",
                        });
                    }
                    group_decorates.push((inst.operands[0], inst.operands[1..].to_vec()));
                }
                op::GROUP_MEMBER_DECORATE => {
                    let (chunks, rem) = inst.operands.get(1..).unwrap_or(&[]).as_chunks::<2>();
                    if inst.operands.is_empty() || !rem.is_empty() {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpGroupMemberDecorate requires group ID plus (struct, member) pairs",
                        });
                    }
                    let pairs: Vec<(u32, u32)> = chunks.iter().map(|&[s, m]| (s, m)).collect();
                    group_member_decorates.push((inst.operands[0], pairs));
                }
                extra_op::TYPE_FORWARD_POINTER => {
                    if inst.operands.len() != 2 {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpTypeForwardPointer requires 2 operands",
                        });
                    }
                    forward_pointers.insert(inst.operands[0], inst.operands[1]);
                }
                op::TYPE_VOID => {
                    require_exact(inst, 1, "OpTypeVoid requires 1 operand")?;
                    types.insert(inst.operands[0], SpvType::Void);
                }
                op::TYPE_BOOL => {
                    require_exact(inst, 1, "OpTypeBool requires 1 operand")?;
                    types.insert(inst.operands[0], SpvType::Bool);
                }
                op::TYPE_INT => {
                    require_exact(inst, 3, "OpTypeInt requires 3 operands")?;
                    let width = inst.operands[1];
                    let signedness = inst.operands[2];
                    if width == 0 || signedness > 1 {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpTypeInt width must be > 0 and signedness 0 or 1",
                        });
                    }
                    types.insert(inst.operands[0], SpvType::Int { width, signed: signedness == 1 });
                }
                op::TYPE_FLOAT => {
                    if inst.operands.len() < 2 || inst.operands.len() > 3 || inst.operands[1] == 0 {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpTypeFloat requires 2..=3 operands and width > 0",
                        });
                    }
                    types.insert(inst.operands[0], SpvType::Float { width: inst.operands[1] });
                }
                op::TYPE_VECTOR => {
                    require_exact(inst, 3, "OpTypeVector requires 3 operands")?;
                    types.insert(
                        inst.operands[0],
                        SpvType::Vector { elem: inst.operands[1], count: inst.operands[2] },
                    );
                }
                op::TYPE_MATRIX => {
                    require_exact(inst, 3, "OpTypeMatrix requires 3 operands")?;
                    types.insert(
                        inst.operands[0],
                        SpvType::Matrix { col_ty: inst.operands[1], cols: inst.operands[2] },
                    );
                }
                op::TYPE_IMAGE => {
                    if inst.operands.len() < 8 || inst.operands.len() > 9 {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpTypeImage requires 8 or 9 operands",
                        });
                    }
                    types.insert(
                        inst.operands[0],
                        SpvType::Image(SpvImageType {
                            sampled_type: inst.operands[1],
                            dim: inst.operands[2],
                            depth: inst.operands[3],
                            arrayed: inst.operands[4] != 0,
                            multisampled: inst.operands[5] != 0,
                            sampled: inst.operands[6],
                            format: inst.operands[7],
                            access_qualifier: inst.operands.get(8).copied(),
                        }),
                    );
                }
                op::TYPE_SAMPLER => {
                    require_exact(inst, 1, "OpTypeSampler requires 1 operand")?;
                    types.insert(inst.operands[0], SpvType::Sampler);
                }
                op::TYPE_SAMPLED_IMAGE => {
                    require_exact(inst, 2, "OpTypeSampledImage requires 2 operands")?;
                    types.insert(inst.operands[0], SpvType::SampledImage { image_ty: inst.operands[1] });
                }
                op::TYPE_ARRAY => {
                    require_exact(inst, 3, "OpTypeArray requires 3 operands")?;
                    types.insert(
                        inst.operands[0],
                        SpvType::Array { elem: inst.operands[1], len_const: inst.operands[2] },
                    );
                }
                op::TYPE_RUNTIME_ARRAY => {
                    require_exact(inst, 2, "OpTypeRuntimeArray requires 2 operands")?;
                    types.insert(inst.operands[0], SpvType::RuntimeArray { elem: inst.operands[1] });
                }
                op::TYPE_STRUCT => {
                    if inst.operands.is_empty() {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpTypeStruct requires a result ID",
                        });
                    }
                    types.insert(inst.operands[0], SpvType::Struct { fields: inst.operands[1..].to_vec() });
                }
                extra_op::TYPE_OPAQUE => {
                    let name = decode_exact_string(&inst.operands[1..], inst.word_offset, inst.opcode)?;
                    types.insert(inst.operands[0], SpvType::Opaque { name });
                }
                op::TYPE_POINTER => {
                    require_exact(inst, 3, "OpTypePointer requires 3 operands")?;
                    types.insert(
                        inst.operands[0],
                        SpvType::Pointer { storage_class: inst.operands[1], pointee: inst.operands[2] },
                    );
                }
                op::TYPE_FUNCTION => {
                    if inst.operands.len() < 2 {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpTypeFunction requires result ID and return type",
                        });
                    }
                    types.insert(
                        inst.operands[0],
                        SpvType::Function { ret: inst.operands[1], params: inst.operands[2..].to_vec() },
                    );
                }
                op::TYPE_ACCELERATION_STRUCTURE_KHR => {
                    require_exact(inst, 1, "OpTypeAccelerationStructureKHR requires 1 operand")?;
                    types.insert(inst.operands[0], SpvType::AccelerationStructure);
                }
                op::TYPE_RAY_QUERY_KHR => {
                    require_exact(inst, 1, "OpTypeRayQueryKHR requires 1 operand")?;
                    types.insert(inst.operands[0], SpvType::RayQuery);
                }
                34..=38
                | extra_op::TYPE_PIPE_STORAGE
                | extra_op::TYPE_NAMED_BARRIER
                | extra_op::TYPE_COOPERATIVE_MATRIX_KHR => {
                    if inst.operands.is_empty() {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "type instruction requires result ID",
                        });
                    }
                    types.insert(inst.operands[0], SpvType::Other { opcode: inst.opcode });
                }
                op::CONSTANT_TRUE => {
                    require_exact(inst, 2, "OpConstantTrue requires 2 operands")?;
                    constants.insert(inst.operands[1], SpvConst::Bool(true));
                }
                op::CONSTANT_FALSE => {
                    require_exact(inst, 2, "OpConstantFalse requires 2 operands")?;
                    constants.insert(inst.operands[1], SpvConst::Bool(false));
                }
                op::CONSTANT => {
                    if inst.operands.len() < 3 {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpConstant requires result type, result ID, and literal words",
                        });
                    }
                    pending_consts.push(PendingConst {
                        word_offset: inst.word_offset,
                        type_id: inst.operands[0],
                        result_id: inst.operands[1],
                        literal_words: inst.operands[2..].to_vec(),
                    });
                }
                op::CONSTANT_COMPOSITE => {
                    if inst.operands.len() < 2 {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpConstantComposite requires result type and result ID",
                        });
                    }
                    constants.insert(
                        inst.operands[1],
                        SpvConst::Composite {
                            type_id: inst.operands[0],
                            constituents: inst.operands[2..].to_vec(),
                        },
                    );
                }
                op::CONSTANT_NULL => {
                    require_exact(inst, 2, "OpConstantNull requires 2 operands")?;
                    constants.insert(inst.operands[1], SpvConst::Null { type_id: inst.operands[0] });
                }
                extra_op::SPEC_CONSTANT_TRUE
                | extra_op::SPEC_CONSTANT_FALSE
                | extra_op::SPEC_CONSTANT
                | extra_op::SPEC_CONSTANT_COMPOSITE
                | extra_op::SPEC_CONSTANT_OP => {
                    if inst.operands.len() < 2 {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "specialization constant requires result type and result ID",
                        });
                    }
                    constants.insert(
                        inst.operands[1],
                        SpvConst::Spec { opcode: inst.opcode, type_id: inst.operands[0] },
                    );
                }
                op::VARIABLE => {
                    if inst.operands.len() < 3 || inst.operands.len() > 4 {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpVariable requires 3 or 4 operands",
                        });
                    }
                    let var = SpvVariable {
                        inst_idx,
                        id: inst.operands[1],
                        result_type: inst.operands[0],
                        storage_class: inst.operands[2],
                        initializer: inst.operands.get(3).copied(),
                        is_global: open_func.is_none() && inst.operands[2] != storage::FUNCTION,
                    };
                    let idx = variables.len();
                    variables.push(var);
                    var_by_id.insert(var.id, idx);
                }
                op::FUNCTION => {
                    if inst.operands.len() != 4 {
                        return Err(SpvError::MalformedInstruction {
                            word_offset: inst.word_offset,
                            opcode: inst.opcode,
                            detail: "OpFunction requires 4 operands",
                        });
                    }
                    if open_func.is_some() {
                        return Err(SpvError::NestedFunction {
                            func_id: inst.operands[1],
                            word_offset: inst.word_offset,
                        });
                    }
                    open_func = Some(OpenFunction {
                        id: inst.operands[1],
                        result_type: inst.operands[0],
                        func_control: inst.operands[2],
                        func_type: inst.operands[3],
                        start_inst: inst_idx,
                        word_offset: inst.word_offset,
                    });
                }
                op::FUNCTION_END => {
                    require_exact(inst, 0, "OpFunctionEnd takes no operands")?;
                    let Some(of) = open_func.take() else {
                        return Err(SpvError::UnexpectedFunctionEnd { word_offset: inst.word_offset });
                    };
                    let idx = functions.len();
                    func_by_id.insert(of.id, idx);
                    functions.push(SpvFunction {
                        id: of.id,
                        result_type: of.result_type,
                        func_control: of.func_control,
                        func_type: of.func_type,
                        start_inst: of.start_inst,
                        end_inst: inst_idx,
                    });
                }
                _ => {}
            }
        }

        if let Some(of) = open_func {
            return Err(SpvError::UnclosedFunction { func_id: of.id, word_offset: of.word_offset });
        }

        expand_group_decorations(
            &mut decorations,
            &mut member_decorations,
            &group_decorates,
            &group_member_decorates,
        );
        let (bindings, descriptor_sets) = index_binding_decorations(&decorations, &instructions)?;
        resolve_pending_constants(&types, pending_consts, &mut constants)?;
        detect_type_cycles(&types, &forward_pointers)?;

        Ok(Self {
            header,
            words: insts.words(),
            instructions,
            capabilities,
            extensions,
            ext_inst_imports,
            memory_model,
            entry_points,
            execution_modes,
            decorations,
            member_decorations,
            bindings,
            descriptor_sets,
            forward_pointers,
            types,
            constants,
            variables,
            var_by_id,
            functions,
            func_by_id,
            defs,
        })
    }

    pub const fn words(&self) -> &'a [u32] {
        self.words
    }

    pub fn def(&self, id: u32) -> Option<SpvDef> {
        self.defs.get(&id).copied()
    }

    pub fn def_inst(&self, id: u32) -> Option<Inst<'a>> {
        self.defs.get(&id).map(|d| self.instructions[d.inst_idx])
    }

    pub fn value_type(&self, id: u32) -> Option<u32> {
        self.defs.get(&id).and_then(|d| d.result_type)
    }

    pub fn type_of(&self, type_id: u32) -> Option<&SpvType> {
        self.types.get(&type_id)
    }

    pub fn int_type(&self, type_id: u32) -> Option<(u32, bool)> {
        match self.types.get(&type_id) {
            Some(SpvType::Int { width, signed }) => Some((*width, *signed)),
            _ => None,
        }
    }

    pub fn float_type(&self, type_id: u32) -> Option<u32> {
        match self.types.get(&type_id) {
            Some(SpvType::Float { width }) => Some(*width),
            _ => None,
        }
    }

    pub fn scalar_type(&self, type_id: u32) -> Option<SpvScalar> {
        match self.types.get(&type_id) {
            Some(SpvType::Float { width }) => Some(SpvScalar::Float(*width)),
            Some(SpvType::Int { width, signed: false }) => Some(SpvScalar::Uint(*width)),
            Some(SpvType::Int { width, signed: true }) => Some(SpvScalar::Sint(*width)),
            _ => None,
        }
    }

    pub fn pointer_type(&self, type_id: u32) -> Option<(u32, u32)> {
        match self.types.get(&type_id) {
            Some(SpvType::Pointer { storage_class, pointee }) => Some((*storage_class, *pointee)),
            _ => None,
        }
    }

    pub fn value_pointer_info(&self, val_id: u32) -> Option<(u32, u32)> {
        let ty = self.value_type(val_id)?;
        self.pointer_type(ty)
    }

    pub fn unwrap_descriptor_type(&self, type_id: u32) -> Result<UnwrappedDescriptorType, SpvError> {
        let mut cur = type_id;
        let mut visited = HashSet::new();
        let mut storage_class = None;
        let mut is_array = false;
        let mut is_runtime_array = false;
        let mut array_lengths = Vec::new();
        loop {
            if !visited.insert(cur) {
                return Err(SpvError::TypeCycle { type_id: cur });
            }
            match self.types.get(&cur) {
                Some(SpvType::Pointer { storage_class: sc, pointee }) => {
                    if storage_class.is_none() {
                        storage_class = Some(*sc);
                    }
                    cur = *pointee;
                }
                Some(SpvType::Array { elem, len_const }) => {
                    is_array = true;
                    array_lengths.push(self.const_u32(*len_const));
                    cur = *elem;
                }
                Some(SpvType::RuntimeArray { elem }) => {
                    is_array = true;
                    is_runtime_array = true;
                    array_lengths.push(None);
                    cur = *elem;
                }
                _ => {
                    return Ok(UnwrappedDescriptorType {
                        storage_class,
                        is_array,
                        is_runtime_array,
                        array_lengths,
                        leaf_type_id: cur,
                    });
                }
            }
        }
    }

    pub fn const_u32(&self, id: u32) -> Option<u32> {
        match self.constants.get(&id)? {
            SpvConst::Int { width: 32, bits, .. } => Some(*bits as u32),
            SpvConst::Null { type_id } => {
                matches!(self.types.get(type_id), Some(SpvType::Int { width: 32, .. })).then_some(0)
            }
            _ => None,
        }
    }

    pub fn const_u64(&self, id: u32) -> Option<u64> {
        match self.constants.get(&id)? {
            SpvConst::Int { width, bits, .. } if *width <= 64 => Some(*bits),
            SpvConst::Null { type_id } => {
                matches!(self.types.get(type_id), Some(SpvType::Int { width, .. }) if *width <= 64).then_some(0)
            }
            _ => None,
        }
    }

    pub fn const_bool(&self, id: u32) -> Option<bool> {
        match self.constants.get(&id)? {
            SpvConst::Bool(b) => Some(*b),
            SpvConst::Null { type_id } => matches!(self.types.get(type_id), Some(SpvType::Bool)).then_some(false),
            _ => None,
        }
    }

    pub fn is_spec_constant(&self, id: u32) -> bool {
        matches!(self.constants.get(&id), Some(SpvConst::Spec { .. }))
    }

    pub fn binding(&self, id: u32) -> Option<u32> {
        self.bindings.get(&id).copied()
    }

    pub fn descriptor_set(&self, id: u32) -> Option<u32> {
        self.descriptor_sets.get(&id).copied()
    }

    pub fn has_decoration(&self, id: u32, decoration: u32) -> bool {
        self.decorations.get(&id).is_some_and(|list| list.iter().any(|d| d.decoration == decoration))
    }

    pub fn decoration_literal(&self, id: u32, decoration: u32) -> Option<u32> {
        self.decorations
            .get(&id)?
            .iter()
            .find(|d| d.decoration == decoration)
            .and_then(|d| d.literals.first().copied())
    }

    /// Bytes from the start of a `ty` to its part at `indices`, by the offsets and strides the module declares.
    pub fn bytes_to(&self, mut ty: u32, indices: &[u32]) -> Option<u32> {
        let mut byte = 0u32;
        for &idx in indices {
            let step = match self.type_of(ty)? {
                SpvType::Struct { fields } => {
                    let off = self.member_offset(ty, idx)?;
                    ty = *fields.get(idx as usize)?;
                    off
                }
                SpvType::Array { elem, .. } | SpvType::RuntimeArray { elem } => {
                    let stride = self
                        .decoration_literal(ty, dec::ARRAY_STRIDE)?;
                    ty = *elem;
                    stride.checked_mul(idx)?
                }
                SpvType::Vector { elem, .. } => {
                    let elem_bytes = match self.type_of(*elem)? {
                        SpvType::Int { width, .. } | SpvType::Float { width } => width / 8,
                        _ => return None,
                    };
                    ty = *elem;
                    elem_bytes.checked_mul(idx)?
                }
                _ => return None,
            };
            byte = byte.checked_add(step)?;
        }
        Some(byte)
    }

    pub fn member_offset(&self, struct_ty: u32, member: u32) -> Option<u32> {
        self.member_decorations
            .get(&(struct_ty, member))?
            .iter()
            .find(|d| d.decoration == dec::OFFSET)
            .and_then(|d| d.literals.first().copied())
    }

    pub fn entry_point(&self, func_id: u32) -> Option<&EntryPoint> {
        self.entry_points.iter().find(|ep| ep.func_id == func_id)
    }

    pub fn execution_modes_for(&self, func_id: u32) -> impl Iterator<Item = &ExecutionModeDecl> {
        self.execution_modes.iter().filter(move |em| em.target == func_id)
    }

    pub fn global_variables(&self) -> impl Iterator<Item = &SpvVariable> {
        self.variables.iter().filter(|v| v.is_global)
    }

    pub fn variable(&self, id: u32) -> Option<&SpvVariable> {
        self.var_by_id.get(&id).map(|&idx| &self.variables[idx])
    }

    pub fn function(&self, id: u32) -> Option<&SpvFunction> {
        self.func_by_id.get(&id).map(|&idx| &self.functions[idx])
    }

    pub fn function_instructions(&self, func: &SpvFunction) -> &[Inst<'a>] {
        &self.instructions[func.start_inst..=func.end_inst]
    }

    pub fn reachable_functions(&self) -> HashSet<u32> {
        let mut visited = HashSet::new();
        let mut stack: Vec<u32> = self.entry_points.iter().map(|ep| ep.func_id).collect();
        while let Some(func_id) = stack.pop() {
            if !visited.insert(func_id) {
                continue;
            }
            let Some(func) = self.function(func_id) else {
                continue;
            };
            for inst in self.function_instructions(func) {
                if inst.opcode == op::FUNCTION_CALL && inst.operands.len() >= 3 {
                    let callee = inst.operands[2];
                    if !visited.contains(&callee) {
                        stack.push(callee);
                    }
                }
            }
        }
        visited
    }

    pub fn is_glsl_ext_import(&self, id: u32) -> bool {
        self.ext_inst_imports.get(&id).is_some_and(|name| name == "GLSL.std.450")
    }
}

fn require_exact(inst: Inst<'_>, count: usize, detail: &'static str) -> Result<(), SpvError> {
    if inst.operands.len() != count {
        return Err(SpvError::MalformedInstruction { word_offset: inst.word_offset, opcode: inst.opcode, detail });
    }
    Ok(())
}

fn expand_group_decorations(
    decorations: &mut HashMap<u32, Vec<Decoration>>,
    member_decorations: &mut HashMap<(u32, u32), Vec<Decoration>>,
    group_decorates: &[GroupDecorate],
    group_member_decorates: &[GroupMemberDecorate],
) {
    for (group_id, targets) in group_decorates {
        let Some(group_decs) = decorations.get(group_id).cloned() else {
            continue;
        };
        for &target in targets {
            decorations.entry(target).or_default().extend(group_decs.iter().cloned());
        }
    }
    for (group_id, pairs) in group_member_decorates {
        let Some(group_decs) = decorations.get(group_id).cloned() else {
            continue;
        };
        for &(struct_ty, member) in pairs {
            member_decorations.entry((struct_ty, member)).or_default().extend(group_decs.iter().cloned());
        }
    }
}

fn index_binding_decorations(
    decorations: &HashMap<u32, Vec<Decoration>>,
    instructions: &[Inst<'_>],
) -> Result<BindingIndex, SpvError> {
    let mut bindings = HashMap::new();
    let mut descriptor_sets = HashMap::new();
    for (&target, decs) in decorations {
        for d in decs {
            if d.decoration == dec::BINDING {
                if d.literals.len() != 1 {
                    return Err(SpvError::MalformedInstruction {
                        word_offset: instructions[d.inst_idx].word_offset,
                        opcode: op::DECORATE,
                        detail: "Binding decoration requires exactly 1 literal operand",
                    });
                }
                let val = d.literals[0];
                if let Some(&prev) = bindings.get(&target)
                    && prev != val
                {
                    return Err(SpvError::ConflictingDecoration {
                        target,
                        decoration: dec::BINDING,
                        first: prev,
                        second: val,
                    });
                }
                bindings.insert(target, val);
            } else if d.decoration == dec::DESCRIPTOR_SET {
                if d.literals.len() != 1 {
                    return Err(SpvError::MalformedInstruction {
                        word_offset: instructions[d.inst_idx].word_offset,
                        opcode: op::DECORATE,
                        detail: "DescriptorSet decoration requires exactly 1 literal operand",
                    });
                }
                let val = d.literals[0];
                if let Some(&prev) = descriptor_sets.get(&target)
                    && prev != val
                {
                    return Err(SpvError::ConflictingDecoration {
                        target,
                        decoration: dec::DESCRIPTOR_SET,
                        first: prev,
                        second: val,
                    });
                }
                descriptor_sets.insert(target, val);
            }
        }
    }
    Ok((bindings, descriptor_sets))
}

fn resolve_pending_constants(
    types: &HashMap<u32, SpvType>,
    pending: Vec<PendingConst>,
    constants: &mut HashMap<u32, SpvConst>,
) -> Result<(), SpvError> {
    for pc in pending {
        let value = match types.get(&pc.type_id) {
            Some(SpvType::Int { width, signed }) if *width <= 64 => {
                let bits = decode_scalar_literal(&pc.literal_words, *width, pc.word_offset)?;
                SpvConst::Int { width: *width, signed: *signed, bits }
            }
            Some(SpvType::Float { width }) if *width <= 64 => {
                let bits = decode_scalar_literal(&pc.literal_words, *width, pc.word_offset)?;
                SpvConst::Float { width: *width, bits }
            }
            _ => SpvConst::Raw { type_id: pc.type_id, words: pc.literal_words },
        };
        constants.insert(pc.result_id, value);
    }
    Ok(())
}

fn decode_scalar_literal(words: &[u32], width: u32, word_offset: usize) -> Result<u64, SpvError> {
    let need = usize::from(width > 32) + 1;
    if words.len() != need {
        return Err(SpvError::MalformedInstruction {
            word_offset,
            opcode: op::CONSTANT,
            detail: "OpConstant literal word count disagrees with scalar bit width",
        });
    }
    if need == 1 {
        Ok(u64::from(words[0]))
    } else {
        Ok(u64::from(words[0]) | (u64::from(words[1]) << 32))
    }
}

fn detect_type_cycles(
    types: &HashMap<u32, SpvType>,
    forward_pointers: &HashMap<u32, u32>,
) -> Result<(), SpvError> {
    let mut color: HashMap<u32, u8> = HashMap::with_capacity(types.len());
    let mut ids: Vec<u32> = types.keys().copied().collect();
    ids.sort_unstable();
    for root in ids {
        if color.get(&root).copied().unwrap_or(0) != 0 {
            continue;
        }
        let mut stack: Vec<(u32, bool)> = vec![(root, false)];
        while let Some((node, leaving)) = stack.pop() {
            if leaving {
                color.insert(node, 2);
                continue;
            }
            match color.get(&node).copied().unwrap_or(0) {
                2 => continue,
                1 => return Err(SpvError::TypeCycle { type_id: node }),
                _ => {}
            }
            color.insert(node, 1);
            stack.push((node, true));
            let Some(ty) = types.get(&node) else {
                continue;
            };
            let next_ids: Vec<u32> = match ty {
                SpvType::Vector { elem, .. }
                | SpvType::Array { elem, .. }
                | SpvType::RuntimeArray { elem } => vec![*elem],
                SpvType::Matrix { col_ty, .. } => vec![*col_ty],
                SpvType::SampledImage { image_ty } => vec![*image_ty],
                SpvType::Struct { fields } => fields.clone(),
                SpvType::Pointer { pointee, .. } => {
                    // Forward-declared physical storage buffer struct pointers may legally form self-referential BDA graphs.
                    if forward_pointers.contains_key(&node)
                        && matches!(types.get(pointee), Some(SpvType::Struct { .. }))
                    {
                        Vec::new()
                    } else {
                        vec![*pointee]
                    }
                }
                _ => Vec::new(),
            };
            for child in next_ids {
                match color.get(&child).copied().unwrap_or(0) {
                    1 => return Err(SpvError::TypeCycle { type_id: child }),
                    0 => stack.push((child, false)),
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_shader::emit_spirv::types::{cap, dim, exec_mode, exec_model, img_fmt};

    fn inst(opcode: u16, operands: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(1 + operands.len());
        out.push((((1 + operands.len()) as u32) << 16) | u32::from(opcode));
        out.extend_from_slice(operands);
        out
    }

    fn encode_str(s: &str) -> Vec<u32> {
        let bytes = s.as_bytes();
        let mut words = vec![0u32; (bytes.len() + 1).div_ceil(4)];
        for (i, &b) in bytes.iter().enumerate() {
            words[i / 4] |= u32::from(b) << ((i % 4) * 8);
        }
        words
    }

    fn module_with(bound: u32, insts: &[Vec<u32>]) -> Vec<u32> {
        let mut w = vec![MAGIC, MAX_VERSION, 0, bound, 0];
        for i in insts {
            w.extend_from_slice(i);
        }
        w
    }

    fn minimal_compute_module() -> Vec<u32> {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(encode_str("main"));
        module_with(
            32,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::EXTENSION, &encode_str("SPV_KHR_maximal_reconvergence")),
                inst(op::EXT_INST_IMPORT, &[&[1], encode_str("GLSL.std.450").as_slice()].concat()),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::EXECUTION_MODE, &[10, exec_mode::LOCAL_SIZE, 64, 1, 1]),
                inst(op::DECORATE, &[20, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[20, dec::BINDING, 0]),
                inst(op::TYPE_VOID, &[2]),
                inst(op::TYPE_FUNCTION, &[3, 2]),
                inst(op::TYPE_FLOAT, &[4, 32]),
                inst(op::TYPE_INT, &[5, 32, 0]),
                inst(op::TYPE_INT, &[6, 64, 1]),
                inst(op::TYPE_IMAGE, &[7, 4, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[8, 7]),
                inst(op::TYPE_POINTER, &[9, storage::UNIFORM_CONSTANT, 8]),
                inst(op::CONSTANT, &[5, 11, 42]),
                inst(op::CONSTANT, &[6, 12, 0x89ab_cdef, 0x0123_4567]),
                inst(op::VARIABLE, &[9, 20, storage::UNIFORM_CONSTANT]),
                inst(op::FUNCTION, &[2, 10, 0, 3]),
                inst(op::LABEL, &[13]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        )
    }

    #[test]
    fn walks_and_indexes_valid_module() {
        let words = minimal_compute_module();
        let walked = walk(&words).expect("walk");
        assert_eq!(walked.header().version_major_minor(), (1, 6));
        assert_eq!(walked.len(), 23);

        let idx = ModuleIndex::build(&words).expect("index");
        assert_eq!(idx.capabilities.len(), 1);
        assert_eq!(idx.extensions.len(), 1);
        assert_eq!(idx.extensions[0].name, "SPV_KHR_maximal_reconvergence");
        assert!(idx.is_glsl_ext_import(1));
        assert_eq!(idx.entry_points.len(), 1);
        assert_eq!(idx.entry_points[0].name, "main");
        assert_eq!(idx.execution_modes_for(10).count(), 1);
        assert_eq!(idx.descriptor_set(20), Some(0));
        assert_eq!(idx.binding(20), Some(0));
        assert_eq!(idx.const_u32(11), Some(42));
        assert_eq!(idx.const_u64(12), Some(0x0123_4567_89ab_cdef));
        assert_eq!(idx.int_type(5), Some((32, false)));
        assert_eq!(idx.int_type(6), Some((64, true)));
        assert_eq!(idx.float_type(4), Some(32));
        assert_eq!(idx.scalar_type(4), Some(SpvScalar::Float(32)));
        let unwrapped = idx.unwrap_descriptor_type(9).expect("unwrap");
        assert_eq!(unwrapped.storage_class, Some(storage::UNIFORM_CONSTANT));
        assert!(unwrapped.is_array && unwrapped.is_runtime_array);
        assert_eq!(unwrapped.leaf_type_id, 7);
        assert!(matches!(idx.type_of(7), Some(SpvType::Image(_))));
        assert!(idx.reachable_functions().contains(&10));
    }

    #[test]
    fn rejects_malformed_headers() {
        assert_eq!(walk(&[MAGIC, MAX_VERSION, 0, 1]).unwrap_err(), SpvError::TooShort { len: 4 });
        assert_eq!(walk(&[0xDEAD_BEEF, MAX_VERSION, 0, 1, 0]).unwrap_err(), SpvError::BadMagic(0xDEAD_BEEF));
        assert_eq!(walk(&[MAGIC, 0, 0, 1, 0]).unwrap_err(), SpvError::BadVersion(0));
        assert_eq!(walk(&[MAGIC, 0x0001_0601, 0, 1, 0]).unwrap_err(), SpvError::BadVersion(0x0001_0601));
        assert_eq!(walk(&[MAGIC, 0x0002_0000, 0, 1, 0]).unwrap_err(), SpvError::BadVersion(0x0002_0000));
        assert_eq!(walk(&[MAGIC, MAX_VERSION, 0, 0, 0]).unwrap_err(), SpvError::ZeroBound);
        assert_eq!(walk(&[MAGIC, MAX_VERSION, 0, 1, 1]).unwrap_err(), SpvError::NonZeroSchema(1));
    }

    #[test]
    fn rejects_zero_word_count_and_truncated_instructions() {
        assert_eq!(
            walk(&[MAGIC, MAX_VERSION, 0, 5, 0, 0]).unwrap_err(),
            SpvError::ZeroWordCount { word_offset: 5 }
        );
        assert_eq!(
            walk(&[MAGIC, MAX_VERSION, 0, 5, 0, (4 << 16) | u32::from(op::CAPABILITY), 1]).unwrap_err(),
            SpvError::TruncatedInstruction {
                word_offset: 5,
                opcode: op::CAPABILITY,
                word_count: 4,
                remaining: 2,
            }
        );
    }

    #[test]
    fn rejects_truncated_unterminated_bad_padding_and_non_utf8_strings() {
        let unterminated = module_with(5, &[inst(op::EXTENSION, &[u32::from_le_bytes(*b"SPV_")])]);
        assert_eq!(
            walk(&unterminated).unwrap_err(),
            SpvError::UnterminatedString { word_offset: 5, opcode: op::EXTENSION }
        );

        let bad_pad = module_with(5, &[inst(op::EXTENSION, &[u32::from_le_bytes([b'a', 0, b'x', 0])])]);
        assert_eq!(
            walk(&bad_pad).unwrap_err(),
            SpvError::InvalidStringPadding { word_offset: 5, opcode: op::EXTENSION }
        );

        let bad_utf8 = module_with(5, &[inst(op::EXTENSION, &[u32::from_le_bytes([0xFF, 0xFE, 0, 0])])]);
        assert_eq!(
            walk(&bad_utf8).unwrap_err(),
            SpvError::InvalidUtf8 { word_offset: 5, opcode: op::EXTENSION }
        );

        let trailing = module_with(5, &[inst(op::EXTENSION, &[u32::from_le_bytes([b'a', 0, 0, 0]), 0])]);
        assert_eq!(
            walk(&trailing).unwrap_err(),
            SpvError::TrailingStringWords { word_offset: 5, opcode: op::EXTENSION }
        );
    }

    #[test]
    fn rejects_out_of_bound_and_duplicate_result_ids() {
        let oob = module_with(5, &[inst(op::TYPE_VOID, &[5])]);
        assert_eq!(
            ModuleIndex::build(&oob).unwrap_err(),
            SpvError::InvalidId { word_offset: 5, id: 5, bound: 5 }
        );
        let zero = module_with(5, &[inst(op::TYPE_VOID, &[0])]);
        assert_eq!(
            ModuleIndex::build(&zero).unwrap_err(),
            SpvError::InvalidId { word_offset: 5, id: 0, bound: 5 }
        );
        let dup = module_with(5, &[inst(op::TYPE_VOID, &[1]), inst(op::TYPE_BOOL, &[1])]);
        assert_eq!(
            ModuleIndex::build(&dup).unwrap_err(),
            SpvError::DuplicateId { word_offset: 7, id: 1 }
        );
    }

    #[test]
    fn rejects_type_cycles_and_conflicting_decorations() {
        let self_ptr = module_with(5, &[inst(op::TYPE_POINTER, &[1, storage::STORAGE_BUFFER, 1])]);
        assert_eq!(ModuleIndex::build(&self_ptr).unwrap_err(), SpvError::TypeCycle { type_id: 1 });

        let two_cycle = module_with(
            5,
            &[
                inst(op::TYPE_POINTER, &[1, storage::UNIFORM_CONSTANT, 2]),
                inst(op::TYPE_RUNTIME_ARRAY, &[2, 1]),
            ],
        );
        assert!(matches!(ModuleIndex::build(&two_cycle), Err(SpvError::TypeCycle { .. })));

        let struct_cycle = module_with(
            5,
            &[
                inst(op::TYPE_STRUCT, &[1, 2]),
                inst(op::TYPE_ARRAY, &[2, 1, 3]),
            ],
        );
        assert!(matches!(ModuleIndex::build(&struct_cycle), Err(SpvError::TypeCycle { .. })));

        let conflict = module_with(
            5,
            &[
                inst(op::DECORATE, &[1, dec::BINDING, 0]),
                inst(op::DECORATE, &[1, dec::BINDING, 1]),
            ],
        );
        assert_eq!(
            ModuleIndex::build(&conflict).unwrap_err(),
            SpvError::ConflictingDecoration { target: 1, decoration: dec::BINDING, first: 0, second: 1 }
        );
    }

    #[test]
    fn allows_forward_declared_bda_struct_pointer_without_looping() {
        let words = module_with(
            10,
            &[
                inst(extra_op::TYPE_FORWARD_POINTER, &[2, storage::PHYSICAL_STORAGE_BUFFER]),
                inst(op::TYPE_STRUCT, &[1, 2]),
                inst(op::TYPE_POINTER, &[2, storage::PHYSICAL_STORAGE_BUFFER, 1]),
            ],
        );
        let idx = ModuleIndex::build(&words).expect("valid BDA forward pointer");
        let u = idx.unwrap_descriptor_type(2).expect("unwrap");
        assert_eq!(u.storage_class, Some(storage::PHYSICAL_STORAGE_BUFFER));
        assert_eq!(u.leaf_type_id, 1);
    }

    #[test]
    fn handles_spec_constants_group_decorations_and_unclosed_functions() {
        let words = module_with(
            20,
            &[
                inst(op::DECORATION_GROUP, &[1]),
                inst(op::DECORATE, &[1, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[1, dec::BINDING, 3]),
                inst(op::GROUP_DECORATE, &[1, 5]),
                inst(op::TYPE_INT, &[2, 32, 0]),
                inst(extra_op::SPEC_CONSTANT, &[2, 3, 64]),
                inst(op::CONSTANT_NULL, &[2, 4]),
            ],
        );
        let idx = ModuleIndex::build(&words).expect("index");
        assert_eq!(idx.descriptor_set(5), Some(0));
        assert_eq!(idx.binding(5), Some(3));
        assert!(idx.is_spec_constant(3));
        assert_eq!(idx.const_u32(3), None);
        assert_eq!(idx.const_u32(4), Some(0));

        let unclosed = module_with(
            10,
            &[
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::FUNCTION, &[1, 3, 0, 2]),
            ],
        );
        assert!(matches!(ModuleIndex::build(&unclosed), Err(SpvError::UnclosedFunction { func_id: 3, .. })));

        let stray_end = module_with(5, &[inst(op::FUNCTION_END, &[])]);
        assert_eq!(
            ModuleIndex::build(&stray_end).unwrap_err(),
            SpvError::UnexpectedFunctionEnd { word_offset: 5 }
        );
    }

    #[test]
    fn reachable_functions_is_cycle_safe() {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(encode_str("main"));
        let words = module_with(
            25,
            &[
                inst(op::ENTRY_POINT, &ep),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[11]),
                inst(op::FUNCTION_CALL, &[1, 12, 15]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
                inst(op::FUNCTION, &[1, 15, 0, 2]),
                inst(op::LABEL, &[16]),
                inst(op::FUNCTION_CALL, &[1, 17, 10]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
                inst(op::FUNCTION, &[1, 20, 0, 2]),
                inst(op::LABEL, &[21]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let idx = ModuleIndex::build(&words).expect("index");
        let reach = idx.reachable_functions();
        assert!(reach.contains(&10));
        assert!(reach.contains(&15));
        assert!(!reach.contains(&20));
    }
}
