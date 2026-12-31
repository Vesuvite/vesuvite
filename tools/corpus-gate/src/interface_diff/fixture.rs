//! Hand-made modules and a world of plain bytes.
use super::module::{Module, Name, NotFollowed, Num, parse};
use super::world::{Access, At, Atomic, Image, Input, Place, View, World};
use super::{Outcome, Steps, run};
use vesuvite_shader::emit_spirv::types::{dec, exec_mode, exec_model, op, storage};
use std::collections::BTreeMap;

const BUFFERS: u32 = 2;
pub const TEXELS: u32 = 1;

/// Writes a module section by section; ids are given out in order.
pub struct Asm {
    next: u32,
    head: Vec<u32>,
    names: Vec<u32>,
    types: Vec<u32>,
    code: Vec<u32>,
    known: BTreeMap<(u16, Vec<u32>), u32>,
    model: u32,
    /// What the arrays of descriptors are made of.
    elements: BTreeMap<u32, u32>,
    interface: Vec<u32>,
    main: u32,
    glsl: u32,
}

fn put(to: &mut Vec<u32>, code: u16, operands: &[u32]) {
    to.push((operands.len() as u32 + 1) << 16 | u32::from(code));
    to.extend(operands);
}

impl Asm {
    pub fn new(model: u32) -> Self {
        let (main, glsl) = (1, 2);
        let mut asm = Self {
            next: 3,
            head: Vec::new(),
            names: Vec::new(),
            types: Vec::new(),
            code: Vec::new(),
            known: BTreeMap::new(),
            model,
            elements: BTreeMap::new(),
            interface: Vec::new(),
            main,
            glsl,
        };
        if matches!(model, exec_model::GL_COMPUTE | exec_model::MESH_EXT) {
            asm.mode(exec_mode::LOCAL_SIZE, &[8, 4, 1]);
        }
        asm
    }

    pub fn id(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }

    pub fn mode(&mut self, mode: u32, operands: &[u32]) {
        let all = [&[self.main, mode], operands].concat();
        put(&mut self.head, op::EXECUTION_MODE, &all);
    }

    pub fn decorate(&mut self, id: u32, decoration: u32, literals: &[u32]) {
        put(&mut self.names, op::DECORATE, &[&[id, decoration], literals].concat());
    }

    pub fn decorate_member(&mut self, id: u32, member: u32, decoration: u32, literals: &[u32]) {
        put(&mut self.names, op::MEMBER_DECORATE, &[&[id, member, decoration], literals].concat());
    }

    /// A type, the same id for the same operands.
    pub fn ty(&mut self, code: u16, operands: &[u32]) -> u32 {
        if let Some(&id) = self.known.get(&(code, operands.to_vec())) {
            return id;
        }
        let id = self.id();
        put(&mut self.types, code, &[&[id], operands].concat());
        self.known.insert((code, operands.to_vec()), id);
        id
    }

    /// A module-level instruction whose operands hold the result id.
    pub fn declare(&mut self, code: u16, operands: &[u32]) {
        put(&mut self.types, code, operands);
    }

    pub fn uint(&mut self) -> u32 {
        self.ty(op::TYPE_INT, &[32, 0])
    }

    pub fn float(&mut self) -> u32 {
        self.ty(op::TYPE_FLOAT, &[32])
    }

    pub fn bool(&mut self) -> u32 {
        self.ty(op::TYPE_BOOL, &[])
    }

    pub fn vector(&mut self, of: u32, count: u32) -> u32 {
        self.ty(op::TYPE_VECTOR, &[of, count])
    }

    pub fn pointer(&mut self, class: u32, to: u32) -> u32 {
        self.ty(op::TYPE_POINTER, &[class, to])
    }

    pub fn constant(&mut self, ty: u32, words: &[u32]) -> u32 {
        let operands = [&[ty], words].concat();
        if let Some(&id) = self.known.get(&(op::CONSTANT, operands.clone())) {
            return id;
        }
        let id = self.id();
        put(&mut self.types, op::CONSTANT, &[&[ty, id], words].concat());
        self.known.insert((op::CONSTANT, operands), id);
        id
    }

    pub fn u(&mut self, x: u32) -> u32 {
        let ty = self.uint();
        self.constant(ty, &[x])
    }

    pub fn f(&mut self, x: f32) -> u32 {
        let ty = self.float();
        self.constant(ty, &[x.to_bits()])
    }

    pub fn variable(&mut self, class: u32, of: u32) -> u32 {
        let ty = self.pointer(class, of);
        let id = self.id();
        put(&mut self.types, op::VARIABLE, &[ty, id, class]);
        self.interface.push(id);
        id
    }

    pub fn initial(&mut self, class: u32, of: u32, constant: u32) -> u32 {
        let ty = self.pointer(class, of);
        let id = self.id();
        put(&mut self.types, op::VARIABLE, &[ty, id, class, constant]);
        id
    }

    /// A variable the hardware or a neighbouring stage fills or reads.
    pub fn named(&mut self, class: u32, of: u32, decoration: u32, literal: u32) -> u32 {
        let id = self.variable(class, of);
        self.decorate(id, decoration, &[literal]);
        id
    }

    pub fn descriptors(&mut self, class: u32, of: u32, binding: u32) -> u32 {
        let array = self.ty(op::TYPE_RUNTIME_ARRAY, &[of]);
        let id = self.variable(class, array);
        self.elements.insert(id, of);
        self.decorate(id, dec::DESCRIPTOR_SET, &[0]);
        self.decorate(id, dec::BINDING, &[binding]);
        id
    }

    pub fn element(&self, descriptors: u32) -> u32 {
        self.elements[&descriptors]
    }

    /// The array of all storage buffers, each a block of `of`.
    pub fn buffers(&mut self, of: u32, stride: u32) -> u32 {
        let words = self.id();
        put(&mut self.types, op::TYPE_RUNTIME_ARRAY, &[words, of]);
        self.decorate(words, dec::ARRAY_STRIDE, &[stride]);
        let block = self.id();
        put(&mut self.types, op::TYPE_STRUCT, &[block, words]);
        self.decorate(block, dec::BLOCK, &[]);
        self.decorate_member(block, 0, dec::OFFSET, &[0]);
        self.descriptors(storage::STORAGE_BUFFER, block, BUFFERS)
    }

    /// An instruction with a result.
    pub fn op(&mut self, code: u16, ty: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        put(&mut self.code, code, &[&[ty, id], operands].concat());
        id
    }

    pub fn ext(&mut self, number: u32, ty: u32, operands: &[u32]) -> u32 {
        let glsl = self.glsl;
        self.op(op::EXT_INST, ty, &[&[glsl, number], operands].concat())
    }

    /// An instruction without one.
    pub fn go(&mut self, code: u16, operands: &[u32]) {
        put(&mut self.code, code, operands);
    }

    pub fn begin(&mut self, function: u32, returns: u32, parameters: &[u32]) -> Vec<u32> {
        let ty = self.ty(op::TYPE_FUNCTION, &[&[returns], parameters].concat());
        self.go(op::FUNCTION, &[returns, function, 0, ty]);
        parameters.iter().map(|&p| self.op(op::FUNCTION_PARAMETER, p, &[])).collect()
    }

    pub fn main(&mut self) {
        let (void, main) = (self.ty(op::TYPE_VOID, &[]), self.main);
        self.begin(main, void, &[]);
        let block = self.id();
        self.go(op::LABEL, &[block]);
    }

    pub fn end(&mut self) {
        self.go(op::RETURN, &[]);
        self.go(op::FUNCTION_END, &[]);
    }

    pub fn load(&mut self, class: u32, ty: u32, base: u32, path: &[u32]) -> u32 {
        let at = self.chain(class, ty, base, path);
        self.op(op::LOAD, ty, &[at])
    }

    pub fn chain(&mut self, class: u32, ty: u32, base: u32, path: &[u32]) -> u32 {
        if path.is_empty() {
            return base;
        }
        let pointer = self.pointer(class, ty);
        self.op(op::ACCESS_CHAIN, pointer, &[&[base], path].concat())
    }

    pub fn store(&mut self, class: u32, ty: u32, base: u32, path: &[u32], value: u32) {
        let at = self.chain(class, ty, base, path);
        self.go(op::STORE, &[at, value]);
    }

    /// Stores the dword `value` as number `index` of buffer 0.
    pub fn answer(&mut self, buffers: u32, index: u32, value: u32) {
        let (uint, zero, index) = (self.uint(), self.u(0), self.u(index));
        self.store(storage::STORAGE_BUFFER, uint, buffers, &[zero, zero, index], value);
    }

    pub fn words(&self) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, self.next, 0];
        put(&mut w, op::CAPABILITY, &[1]);
        let name = |s: &[u8; 12]| s.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<_>>();
        let mut import = vec![self.glsl];
        import.extend(name(b"GLSL.std.450"));
        import.push(0);
        put(&mut w, op::EXT_INST_IMPORT, &import);
        put(&mut w, op::MEMORY_MODEL, &[5348, 3]);
        let mut entry = vec![self.model, self.main, u32::from_le_bytes(*b"main"), 0];
        entry.extend(&self.interface);
        put(&mut w, op::ENTRY_POINT, &entry);
        for section in [&self.head, &self.names, &self.types, &self.code] {
            w.extend(section);
        }
        w
    }

    pub fn module(&self) -> Result<Module, NotFollowed> {
        parse(&self.words())
    }

    /// Runs one lane; the world shows what it did.
    pub fn run(&self, world: &mut Bytes, input: &Input) -> Result<Outcome, NotFollowed> {
        run(&self.module()?, world, input, Steps(100_000))
    }
}

pub fn buffer(slot: u32) -> View {
    View { set: 0, binding: BUFFERS, slot }
}

/// Buffers and memory of given bytes, 0 past the end; everything asked for is noted.
#[derive(Default)]
pub struct Bytes {
    pub buffers: BTreeMap<View, Vec<u8>>,
    pub memory: BTreeMap<u64, u8>,
    pub push: Vec<u32>,
    pub texel: [u64; 4],
    pub seen: Vec<Seen>,
    pub exports: Vec<(Name, Vec<u32>, u64)>,
    pub discards: u32,
    pub mesh: Option<(u32, u32)>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Seen {
    Load(Place, usize, bool),
    Store(Place, Vec<u8>, bool),
    Atomic(Place, Atomic, bool),
    Size(View, bool),
    Image(u16, Image, bool),
    ImageAtomic(Image, Atomic, bool),
}

impl Bytes {
    pub fn with(buffers: &[&[u32]]) -> Self {
        let buffers = (0..).zip(buffers).map(|(slot, words)| (buffer(slot), words.iter().flat_map(|w| w.to_le_bytes()).collect()));
        Self { buffers: buffers.collect(), ..Self::default() }
    }

    pub fn words(&self, slot: u32) -> Vec<u32> {
        self.buffers[&buffer(slot)].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    fn byte(&mut self, at: Place, by: u64) -> Option<&mut u8> {
        match at {
            Place::View { view, byte } => self.buffers.get_mut(&view)?.get_mut((byte + by) as usize),
            Place::Address(at) => self.memory.get_mut(&(at + by)),
        }
    }

    fn read(&mut self, at: Place, out: &mut [u8]) {
        for (i, to) in (0..).zip(out) {
            *to = self.byte(at, i).map_or(0, |b| *b);
        }
    }

    fn write(&mut self, at: Place, bytes: &[u8]) {
        for (i, &byte) in (0..).zip(bytes) {
            if let Some(to) = self.byte(at, i) {
                *to = byte;
            }
        }
    }
}

impl World for Bytes {
    fn push(&mut self, byte: u32) -> u32 {
        self.push.get(byte as usize / 4).copied().unwrap_or(0)
    }

    /// The location, the component and the way in as one decimal number, 1000 more at the centroid and so on.
    fn input(&mut self, name: Name, path: &[u32], num: Num, at: At) -> u64 {
        let Name::Location { location, component } = name else { panic!("{name:?} asked of the world") };
        let place = path.iter().fold(location * 10 + component, |n, &i| n * 10 + i);
        let place = place + match at {
            At::Itself => 0,
            At::Centroid => 1000,
            At::Sample(s) => 2000 + s as u32,
            At::Offset(..) => 3000,
        };
        if matches!(num, Num::Float(32)) { u64::from((place as f32).to_bits()) } else { u64::from(place) }
    }

    fn load(&mut self, access: &Access, at: Place, out: &mut [u8]) {
        self.seen.push(Seen::Load(at, out.len(), access.non_uniform));
        self.read(at, out);
    }

    fn store(&mut self, access: &Access, at: Place, bytes: &[u8]) {
        self.seen.push(Seen::Store(at, bytes.to_vec(), access.non_uniform));
        self.write(at, bytes);
    }

    fn atomic(&mut self, access: &Access, at: Place, atomic: &Atomic) -> u64 {
        self.seen.push(Seen::Atomic(at, *atomic, access.non_uniform));
        let mut old = [0; 8];
        let size = atomic.num.bits() as usize / 8;
        self.read(at, &mut old[..size]);
        let old = u64::from_le_bytes(old);
        self.write(at, &atomic.apply(old).to_le_bytes()[..size]);
        old
    }

    fn size(&mut self, access: &Access, view: View) -> u64 {
        self.seen.push(Seen::Size(view, access.non_uniform));
        self.buffers.get(&view).map_or(0, |b| b.len() as u64)
    }

    fn image(&mut self, access: &Access, image: &Image, _: Num) -> [u64; 4] {
        self.seen.push(Seen::Image(access.op, image.clone(), access.non_uniform));
        self.texel
    }

    fn image_atomic(&mut self, access: &Access, image: &Image, atomic: &Atomic) -> u64 {
        self.seen.push(Seen::ImageAtomic(image.clone(), *atomic, access.non_uniform));
        self.texel[0]
    }

    fn export(&mut self, name: Name, path: &[u32], _: Num, value: u64) {
        self.exports.push((name, path.to_vec(), value));
    }

    fn mesh_outputs(&mut self, vertices: u32, primitives: u32) {
        self.mesh = Some((vertices, primitives));
    }

    fn discard(&mut self) {
        self.discards += 1;
    }
}
