//! G: SPIR-V enumerants, the module sections and interned types and constants.
mod consts;
pub(super) use consts::*;

use super::super::ir::{FxMap, FxSet};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum TypeKey {
    Void,
    Bool,
    Int(u32, bool),
    Float(u32),
    Vector(u32, u32),
    Array(u32, u32, Option<u32>),
    RuntimeArray(u32, Option<u32>),
    /// Member types, a `Block` struct with explicit offsets when the flag is set.
    Struct(Vec<u32>, bool),
    RoBlock(Vec<u32>),
    Pointer(u32, u32),
    Function(u32, Vec<u32>),
    Image {
        sampled: u32,
        dim: u32,
        arrayed: bool,
        ms: bool,
        storage: bool,
        depth: bool,
    },
    SampledImage(u32),
    Sampler,
}

/// Word count and opcode of an instruction with `operands` words after the opcode.
fn head(out: &mut Vec<u32>, op: u16, operands: usize) {
    out.push(((operands as u32 + 1) << 16) | u32::from(op));
}

/// Mint the id of a new `OpConstant ty words`.
fn emit_constant(next: &mut u32, globals: &mut Vec<u32>, ty: u32, words: &[u32]) -> u32 {
    let id = *next;
    *next += 1;
    head(globals, op::CONSTANT, 2 + words.len());
    globals.extend_from_slice(&[ty, id]);
    globals.extend_from_slice(words);
    id
}

/// Inline cache for small `u32` constants `0..64`.
struct SmallU32([u32; 64]);

impl Default for SmallU32 {
    fn default() -> Self {
        Self([0; 64])
    }
}

/// Module sections shared by every function and the interners that fill them.
#[derive(Default)]
pub(super) struct Spv {
    next: u32,
    pub caps: FxSet<u32>,
    pub exts: FxSet<&'static str>,
    glsl: Option<u32>,
    pub annotations: Vec<u32>,
    pub globals: Vec<u32>,
    types: FxMap<TypeKey, u32>,
    type_of: FxMap<u32, TypeKey>,
    /// Primitive type ids, 0 until first interned (ids start at 1).
    t_void: u32,
    t_bool: u32,
    t_u32: u32,
    t_i32: u32,
    t_u64: u32,
    t_f16: u32,
    t_f32: u32,
    t_f64: u32,
    vec_types: FxMap<(u32, u32), u32>,
    ptr_types: FxMap<(u32, u32), u32>,
    /// `OpConstantFalse` and `OpConstantTrue`, 0 until first interned.
    bool_consts: [u32; 2],
    small_u32: SmallU32,
    u32_consts: FxMap<u32, u32>,
    /// Value of each `u32` constant id, for array lengths.
    u32_const_val: FxMap<u32, u32>,
    i32_consts: FxMap<u32, u32>,
    f16_consts: FxMap<u32, u32>,
    f32_consts: FxMap<u32, u32>,
    u64_consts: FxMap<u64, u32>,
    f64_consts: FxMap<u64, u32>,
    /// One-word constants of any other type.
    consts1: FxMap<(u32, u32), u32>,
    /// Constants of any other type and width, per type.
    consts: FxMap<u32, FxMap<Box<[u32]>, u32>>,
    composites: FxMap<u32, FxMap<Box<[u32]>, u32>>,
    nulls: FxMap<u32, u32>,
    zero_consts: Vec<u64>,
    /// Global variables, listed in the entry interface.
    pub variables: Vec<u32>,
    pub physical: bool,
}

impl Spv {
    pub fn new() -> Self {
        let mut s = Self {
            next: 1,
            annotations: Vec::with_capacity(64),
            globals: Vec::with_capacity(256),
            ..Self::default()
        };
        s.caps.insert(cap::SHADER);
        s
    }
    pub fn id(&mut self) -> u32 {
        let id = self.next;
        self.next += 1;
        id
    }
    pub fn bound(&self) -> u32 {
        self.next
    }
    pub fn cap(&mut self, c: u32) {
        self.caps.insert(c);
    }
    pub fn ext(&mut self, name: &'static str) {
        self.exts.insert(name);
    }
    pub fn glsl(&mut self) -> u32 {
        if let Some(id) = self.glsl {
            return id;
        }
        let id = self.id();
        self.glsl = Some(id);
        id
    }
    pub fn glsl_import(&self) -> Option<u32> {
        self.glsl
    }
    pub fn decorate(&mut self, target: u32, decoration: u32, args: &[u32]) {
        let a = &mut self.annotations;
        head(a, op::DECORATE, 2 + args.len());
        a.extend_from_slice(&[target, decoration]);
        a.extend_from_slice(args);
    }
    pub fn member_decorate(&mut self, target: u32, member: u32, decoration: u32, args: &[u32]) {
        let a = &mut self.annotations;
        head(a, op::MEMBER_DECORATE, 3 + args.len());
        a.extend_from_slice(&[target, member, decoration]);
        a.extend_from_slice(args);
    }

    /// The id of an already interned type, through the primitive caches where `key` has one.
    fn cached(&self, key: &TypeKey) -> Option<u32> {
        let id = match key {
            TypeKey::Void => self.t_void,
            TypeKey::Bool => self.t_bool,
            TypeKey::Int(32, false) => self.t_u32,
            TypeKey::Int(32, true) => self.t_i32,
            TypeKey::Int(64, false) => self.t_u64,
            TypeKey::Float(16) => self.t_f16,
            TypeKey::Float(32) => self.t_f32,
            TypeKey::Float(64) => self.t_f64,
            TypeKey::Vector(e, n) => return self.vec_types.get(&(*e, *n)).copied(),
            TypeKey::Pointer(sc, p) => return self.ptr_types.get(&(*sc, *p)).copied(),
            _ => return self.types.get(key).copied(),
        };
        (id != 0).then_some(id)
    }

    pub fn ty(&mut self, key: TypeKey) -> u32 {
        if let Some(id) = self.cached(&key) {
            return id;
        }
        let id = self.id();
        let g = &mut self.globals;
        match &key {
            TypeKey::Void => {
                inst(g, op::TYPE_VOID, &[id]);
                self.t_void = id;
            }
            TypeKey::Bool => {
                inst(g, op::TYPE_BOOL, &[id]);
                self.t_bool = id;
            }
            TypeKey::Int(w, s) => {
                inst(g, op::TYPE_INT, &[id, *w, u32::from(*s)]);
                match (w, s) {
                    (32, false) => self.t_u32 = id,
                    (32, true) => self.t_i32 = id,
                    (64, false) => self.t_u64 = id,
                    _ => {}
                }
                if *w == 64 {
                    self.caps.insert(cap::INT64);
                }
            }
            TypeKey::Float(w) => {
                inst(g, op::TYPE_FLOAT, &[id, *w]);
                match w {
                    16 => {
                        self.t_f16 = id;
                        self.caps.insert(cap::FLOAT16);
                    }
                    32 => self.t_f32 = id,
                    64 => {
                        self.t_f64 = id;
                        self.caps.insert(cap::FLOAT64);
                    }
                    _ => {}
                }
            }
            TypeKey::Vector(e, n) => {
                inst(g, op::TYPE_VECTOR, &[id, *e, *n]);
                self.vec_types.insert((*e, *n), id);
            }
            TypeKey::Array(e, len, _) => inst(g, op::TYPE_ARRAY, &[id, *e, *len]),
            TypeKey::RuntimeArray(e, _) => inst(g, op::TYPE_RUNTIME_ARRAY, &[id, *e]),
            TypeKey::Struct(members, _) | TypeKey::RoBlock(members) => {
                head(g, op::TYPE_STRUCT, 1 + members.len());
                g.push(id);
                g.extend_from_slice(members);
            }
            TypeKey::Pointer(sc, p) => {
                inst(g, op::TYPE_POINTER, &[id, *sc, *p]);
                self.ptr_types.insert((*sc, *p), id);
                if *sc == storage::PHYSICAL_STORAGE_BUFFER {
                    self.physical = true;
                    self.caps.insert(cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES);
                }
            }
            TypeKey::Function(ret, params) => {
                head(g, op::TYPE_FUNCTION, 2 + params.len());
                g.extend_from_slice(&[id, *ret]);
                g.extend_from_slice(params);
            }
            TypeKey::Image {
                sampled,
                dim,
                arrayed,
                ms,
                storage,
                depth,
            } => inst(
                g,
                op::TYPE_IMAGE,
                &[
                    id,
                    *sampled,
                    *dim,
                    u32::from(*depth),
                    u32::from(*arrayed),
                    u32::from(*ms),
                    if *storage { 2 } else { 1 },
                    0,
                ],
            ),
            TypeKey::SampledImage(i) => inst(g, op::TYPE_SAMPLED_IMAGE, &[id, *i]),
            TypeKey::Sampler => inst(g, op::TYPE_SAMPLER, &[id]),
        }
        match &key {
            TypeKey::Array(_, _, Some(stride)) | TypeKey::RuntimeArray(_, Some(stride)) => {
                self.decorate(id, dec::ARRAY_STRIDE, &[*stride]);
            }
            TypeKey::Struct(members, true) => {
                self.decorate(id, dec::BLOCK, &[]);
                let mut offset = 0;
                for (i, &m) in members.iter().enumerate() {
                    self.member_decorate(id, i as u32, dec::OFFSET, &[offset]);
                    offset += self.size_of(m);
                }
            }
            TypeKey::RoBlock(members) => {
                self.decorate(id, dec::BLOCK, &[]);
                let mut offset = 0;
                for (i, &m) in members.iter().enumerate() {
                    self.member_decorate(id, i as u32, dec::OFFSET, &[offset]);
                    self.member_decorate(id, i as u32, dec::NON_WRITABLE, &[]);
                    offset += self.size_of(m);
                }
            }
            _ => {}
        }
        let dedicated = matches!(
            key,
            TypeKey::Void
                | TypeKey::Bool
                | TypeKey::Int(32, _)
                | TypeKey::Int(64, false)
                | TypeKey::Float(16 | 32 | 64)
                | TypeKey::Vector(..)
                | TypeKey::Pointer(..)
        );
        if dedicated {
            self.type_of.insert(id, key);
        } else {
            self.type_of.insert(id, key.clone());
            self.types.insert(key, id);
        }
        id
    }

    /// Byte size of a block member type; runtime arrays count as zero.
    fn size_of(&self, ty: u32) -> u32 {
        match self.type_of.get(&ty) {
            Some(TypeKey::Int(w, _) | TypeKey::Float(w)) => w / 8,
            Some(TypeKey::Vector(e, n)) => self.size_of(*e) * n,
            Some(TypeKey::Array(e, len, _)) => {
                self.size_of(*e) * self.u32_const_val.get(len).copied().unwrap_or(0)
            }
            _ => 0,
        }
    }

    pub fn key(&self, ty: u32) -> Option<&TypeKey> {
        self.type_of.get(&ty)
    }

    pub fn f32_id(&self) -> u32 {
        self.t_f32
    }

    pub fn is_word32(&self, ty: u32) -> bool {
        ty != 0 && (ty == self.t_u32 || ty == self.t_i32 || ty == self.t_f32)
    }

    pub fn void(&mut self) -> u32 {
        if self.t_void != 0 { self.t_void } else { self.ty(TypeKey::Void) }
    }
    pub fn bool(&mut self) -> u32 {
        if self.t_bool != 0 { self.t_bool } else { self.ty(TypeKey::Bool) }
    }
    pub fn u32(&mut self) -> u32 {
        if self.t_u32 != 0 { self.t_u32 } else { self.ty(TypeKey::Int(32, false)) }
    }
    pub fn i32(&mut self) -> u32 {
        if self.t_i32 != 0 { self.t_i32 } else { self.ty(TypeKey::Int(32, true)) }
    }
    pub fn u64(&mut self) -> u32 {
        if self.t_u64 != 0 { self.t_u64 } else { self.ty(TypeKey::Int(64, false)) }
    }
    pub fn f16(&mut self) -> u32 {
        if self.t_f16 != 0 { self.t_f16 } else { self.ty(TypeKey::Float(16)) }
    }
    pub fn f32(&mut self) -> u32 {
        if self.t_f32 != 0 { self.t_f32 } else { self.ty(TypeKey::Float(32)) }
    }
    pub fn f64(&mut self) -> u32 {
        if self.t_f64 != 0 { self.t_f64 } else { self.ty(TypeKey::Float(64)) }
    }
    pub fn vec(&mut self, elem: u32, n: u32) -> u32 {
        match self.vec_types.get(&(elem, n)) {
            Some(&id) => id,
            None => self.ty(TypeKey::Vector(elem, n)),
        }
    }
    pub fn f32x2(&mut self) -> u32 {
        let f = self.f32();
        self.vec(f, 2)
    }

    pub fn uvec(&mut self, n: u32) -> u32 {
        let u = self.u32();
        self.vec(u, n)
    }
    pub fn ptr(&mut self, storage: u32, pointee: u32) -> u32 {
        match self.ptr_types.get(&(storage, pointee)) {
            Some(&id) => id,
            None => self.ty(TypeKey::Pointer(storage, pointee)),
        }
    }

    /// One scalar or composite constant of `ty` with literal words; primitive scalar types share the typed interners.
    pub fn constant(&mut self, ty: u32, words: &[u32]) -> u32 {
        let all_zero = words.iter().all(|&w| w == 0);
        let (next, g) = (&mut self.next, &mut self.globals);
        let id = match *words {
            [w] if ty == self.t_u32 => {
                if let Some(slot) = self.small_u32.0.get_mut(w as usize) {
                    if *slot != 0 {
                        return *slot;
                    }
                    let id = emit_constant(next, g, ty, words);
                    *slot = id;
                    self.u32_const_val.insert(id, w);
                    id
                } else {
                    match self.u32_consts.get(&w) {
                        Some(&id) => return id,
                        None => {
                            let id = emit_constant(next, g, ty, words);
                            self.u32_consts.insert(w, id);
                            self.u32_const_val.insert(id, w);
                            id
                        }
                    }
                }
            }
            [w] if ty == self.t_bool && w <= 1 => return self.bc(w == 1),
            [w] => {
                if ty == self.t_i32 {
                    *self.i32_consts.entry(w).or_insert_with(|| emit_constant(next, g, ty, words))
                } else if ty == self.t_f32 {
                    *self.f32_consts.entry(w).or_insert_with(|| emit_constant(next, g, ty, words))
                } else if ty == self.t_f16 {
                    *self.f16_consts.entry(w).or_insert_with(|| emit_constant(next, g, ty, words))
                } else {
                    *self.consts1.entry((ty, w)).or_insert_with(|| emit_constant(next, g, ty, words))
                }
            }
            [lo, hi] if ty == self.t_u64 || ty == self.t_f64 => {
                let map = if ty == self.t_u64 { &mut self.u64_consts } else { &mut self.f64_consts };
                let bits = u64::from(lo) | (u64::from(hi) << 32);
                *map.entry(bits).or_insert_with(|| emit_constant(next, g, ty, words))
            }
            _ => {
                let map = self.consts.entry(ty).or_default();
                if let Some(&id) = map.get(words) {
                    return id;
                }
                let id = emit_constant(next, g, ty, words);
                map.insert(words.into(), id);
                id
            }
        };
        if all_zero {
            self.mark_zero(id);
        }
        id
    }
    pub fn uc(&mut self, v: u32) -> u32 {
        if let Some(&id) = self.small_u32.0.get(v as usize) {
            if id != 0 {
                return id;
            }
        } else if let Some(&id) = self.u32_consts.get(&v) {
            return id;
        }
        let t = self.u32();
        self.constant(t, &[v])
    }
    pub fn ic(&mut self, v: i32) -> u32 {
        if let Some(&id) = self.i32_consts.get(&(v as u32)) {
            return id;
        }
        let t = self.i32();
        self.constant(t, &[v as u32])
    }
    pub fn fc(&mut self, v: f32) -> u32 {
        if let Some(&id) = self.f32_consts.get(&v.to_bits()) {
            return id;
        }
        let t = self.f32();
        self.constant(t, &[v.to_bits()])
    }
    pub fn dc(&mut self, v: f64) -> u32 {
        let b = v.to_bits();
        if let Some(&id) = self.f64_consts.get(&b) {
            return id;
        }
        let t = self.f64();
        self.constant(t, &[b as u32, (b >> 32) as u32])
    }
    pub fn bc(&mut self, v: bool) -> u32 {
        let slot = usize::from(v);
        if self.bool_consts[slot] != 0 {
            return self.bool_consts[slot];
        }
        let t = self.bool();
        let id = self.id();
        let op = if v {
            op::CONSTANT_TRUE
        } else {
            op::CONSTANT_FALSE
        };
        inst(&mut self.globals, op, &[t, id]);
        self.bool_consts[slot] = id;
        if !v {
            self.mark_zero(id);
        }
        id
    }
    pub fn composite(&mut self, ty: u32, parts: &[u32]) -> u32 {
        if let Some(&id) = self.composites.get(&ty).and_then(|m| m.get(parts)) {
            return id;
        }
        let id = self.id();
        let g = &mut self.globals;
        head(g, op::CONSTANT_COMPOSITE, 2 + parts.len());
        g.extend_from_slice(&[ty, id]);
        g.extend_from_slice(parts);
        self.composites.entry(ty).or_default().insert(parts.into(), id);
        if parts.iter().all(|&p| self.is_zero(p)) {
            self.mark_zero(id);
        }
        id
    }
    pub fn null(&mut self, ty: u32) -> u32 {
        if let Some(&id) = self.nulls.get(&ty) {
            return id;
        }
        let id = self.id();
        inst(&mut self.globals, op::CONSTANT_NULL, &[ty, id]);
        self.nulls.insert(ty, id);
        self.mark_zero(id);
        id
    }
    fn mark_zero(&mut self, id: u32) {
        let (word, bit) = ((id as usize) >> 6, 1u64 << (id & 63));
        if word >= self.zero_consts.len() {
            self.zero_consts.resize(word + 1, 0);
        }
        self.zero_consts[word] |= bit;
    }
    pub fn is_zero(&self, id: u32) -> bool {
        self.zero_consts
            .get((id as usize) >> 6)
            .is_some_and(|w| w & (1u64 << (id & 63)) != 0)
    }
    pub(super) fn bool_const(&self, id: u32) -> Option<bool> {
        if id != 0 && self.bool_consts[0] == id {
            Some(false)
        } else if id != 0 && self.bool_consts[1] == id {
            Some(true)
        } else {
            None
        }
    }
    #[cfg(test)]
    pub(super) fn is_u32_const(&self, id: u32) -> bool {
        self.u32_const_val.contains_key(&id)
    }

    /// A module-scope variable, listed in the entry interface.
    pub fn global(&mut self, storage: u32, pointee: u32) -> u32 {
        let p = self.ptr(storage, pointee);
        let id = self.id();
        inst(&mut self.globals, op::VARIABLE, &[p, id, storage]);
        self.variables.push(id);
        id
    }

    /// A module-scope variable initialized with `OpConstantNull`, listed in the entry interface.
    pub fn global_null(&mut self, storage: u32, pointee: u32) -> u32 {
        let p = self.ptr(storage, pointee);
        let null = self.null(pointee);
        let id = self.id();
        inst(&mut self.globals, op::VARIABLE, &[p, id, storage, null]);
        self.variables.push(id);
        id
    }
}

#[cfg(test)]
mod tests;
