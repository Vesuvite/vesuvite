use std::collections::{BTreeSet, HashMap};

use super::types::{SPIRV_MAGIC, SpirvCapabilities, SpvId, op};

/// Logical-layout sections of a SPIR-V module, in emission order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Section {
    Capabilities,
    MemoryModel,
    EntryPoints,
    ExecModes,
    Decorations,
    TypesGlobals,
    FunctionBody,
}

const SECTIONS: usize = Section::FunctionBody as usize + 1;

/// SPIR-V literal string: NUL-terminated UTF-8 packed little-endian into words.
pub(crate) fn encode_str(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let mut words = vec![0u32; (bytes.len() + 1).div_ceil(4)];
    for (i, &b) in bytes.iter().enumerate() {
        words[i / 4] |= u32::from(b) << ((i % 4) * 8);
    }
    words
}

/// A raw SPIR-V word emitter with interned types and constants.
pub(crate) struct SpvModule {
    bound: SpvId,
    sections: [Vec<u32>; SECTIONS],
    caps: BTreeSet<u32>,
    interned: HashMap<(u16, Vec<u32>), SpvId>,
    interface: Vec<SpvId>,
}

impl SpvModule {
    pub(crate) fn new() -> Self {
        Self {
            bound: 1,
            sections: Default::default(),
            caps: BTreeSet::new(),
            interned: HashMap::new(),
            interface: Vec::new(),
        }
    }

    pub(crate) fn next_id(&mut self) -> SpvId {
        let id = self.bound;
        self.bound += 1;
        id
    }

    pub(crate) fn inst(&mut self, section: Section, opcode: u16, operands: &[u32]) {
        let out = &mut self.sections[section as usize];
        out.push(((1 + operands.len() as u32) << 16) | u32::from(opcode));
        out.extend_from_slice(operands);
    }

    /// Emit `opcode %ty %id operands` into the function body and return `%id`.
    pub(crate) fn op(&mut self, opcode: u16, ty: SpvId, operands: &[u32]) -> SpvId {
        let id = self.next_id();
        self.inst(Section::FunctionBody, opcode, &[&[ty, id][..], operands].concat());
        id
    }

    pub(crate) fn capability(&mut self, cap: u32) {
        if self.caps.insert(cap) {
            self.inst(Section::Capabilities, op::CAPABILITY, &[cap]);
        }
    }

    pub(crate) fn capabilities(&self) -> SpirvCapabilities {
        let mut flags = SpirvCapabilities::default();
        for &c in &self.caps {
            flags.record_cap(c);
        }
        flags
    }

    /// Intern a type `opcode %id operands`, deduplicated by opcode and operands.
    pub(crate) fn ty(&mut self, opcode: u16, operands: &[u32]) -> SpvId {
        if let Some(&id) = self.interned.get(&(opcode, operands.to_vec())) {
            return id;
        }
        let id = self.next_id();
        self.inst(Section::TypesGlobals, opcode, &[&[id][..], operands].concat());
        self.interned.insert((opcode, operands.to_vec()), id);
        id
    }

    /// Intern `OpConstant %ty %id words`.
    pub(crate) fn constant(&mut self, ty: SpvId, words: &[u32]) -> SpvId {
        let key = (op::CONSTANT, [&[ty][..], words].concat());
        if let Some(&id) = self.interned.get(&key) {
            return id;
        }
        let id = self.next_id();
        self.inst(Section::TypesGlobals, op::CONSTANT, &[&[ty, id][..], words].concat());
        self.interned.insert(key, id);
        id
    }

    pub(crate) fn const_u32(&mut self, v: u32) -> SpvId {
        let u32_ty = self.ty(op::TYPE_INT, &[32, 0]);
        self.constant(u32_ty, &[v])
    }

    /// A module-scope `OpVariable`, listed in every entry point's interface.
    pub(crate) fn global_var(&mut self, ptr_ty: SpvId, storage: u32) -> SpvId {
        let id = self.next_id();
        self.inst(Section::TypesGlobals, op::VARIABLE, &[ptr_ty, id, storage]);
        self.interface.push(id);
        id
    }

    pub(crate) fn decorate(&mut self, target: SpvId, decoration: u32, operands: &[u32]) {
        self.inst(Section::Decorations, op::DECORATE, &[&[target, decoration][..], operands].concat());
    }

    pub(crate) fn exec_mode(&mut self, entry: SpvId, mode: u32, operands: &[u32]) {
        self.inst(Section::ExecModes, op::EXECUTION_MODE, &[&[entry, mode][..], operands].concat());
    }

    /// Open a `void()` function and return its id; close it with `end_function`.
    pub(crate) fn begin_void_function(&mut self) -> SpvId {
        let void_ty = self.ty(op::TYPE_VOID, &[]);
        let fn_ty = self.ty(op::TYPE_FUNCTION, &[void_ty]);
        let id = self.next_id();
        self.inst(Section::FunctionBody, op::FUNCTION, &[void_ty, id, 0, fn_ty]);
        id
    }

    pub(crate) fn end_function(&mut self) {
        self.inst(Section::FunctionBody, op::FUNCTION_END, &[]);
    }

    pub(crate) fn finish(mut self, version: u32, generator: u32, entry: (u32, SpvId, &str)) -> Vec<u32> {
        let (model, func, name) = entry;
        let interface = std::mem::take(&mut self.interface);
        self.inst(
            Section::EntryPoints,
            op::ENTRY_POINT,
            &[&[model, func][..], &encode_str(name), &interface].concat(),
        );
        let mut out = vec![SPIRV_MAGIC, version, generator, self.bound, 0];
        for section in &self.sections {
            out.extend_from_slice(section);
        }
        out
    }
}
