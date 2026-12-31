//! Pointers, loads, stores and atomics; inputs and outputs.
use super::eval::Lane;
use super::module::{Name, NotFollowed, Num, Shape, Type, Variable, lane_mask, stop};
use super::value::{Path, Pointer, PointerPlace, Value};
use super::world::{Access, At, Atomic, Place, View, World};
use vesuvite_shader::emit_spirv::types::{builtin, glsl_op, op, storage};

impl PointerPlace {
    pub(super) const fn address(at: u64) -> Self {
        Self::Outside(Place::Address(at))
    }

    pub(super) const fn as_address(&self) -> Option<u64> {
        match self {
            Self::Outside(Place::Address(at)) => Some(*at),
            _ => None,
        }
    }
}

fn number_at(bytes: &[u8]) -> u64 {
    bytes.iter().rev().fold(0, |x, &b| x << 8 | u64::from(b))
}

impl<W: World + ?Sized> Lane<'_, W> {
    /// The type a pointer type points to.
    pub(super) fn pointee(&self, pointer: u32) -> Result<u32, NotFollowed> {
        match self.m.ty(pointer)? {
            Type::Pointer { to, .. } => Ok(*to),
            other => stop(format!("a pointer that is {other:?}"), pointer),
        }
    }

    pub(super) fn variable_pointer(&self, id: u32, v: &Variable) -> Result<Pointer, NotFollowed> {
        let descriptor = || match (v.set, v.binding) {
            (Some(set), Some(binding)) => Ok(View { set, binding, slot: 0 }),
            _ => stop("a descriptor without set and binding", id),
        };
        let array = matches!(self.m.ty(v.of)?, Type::Array { .. } | Type::RuntimeArray { .. });
        let place = match v.class {
            storage::PUSH_CONSTANT => PointerPlace::Push(0),
            storage::UNIFORM_CONSTANT => PointerPlace::Descriptor { view: descriptor()?, picked: !array },
            storage::STORAGE_BUFFER | storage::UNIFORM if array => PointerPlace::Descriptor { view: descriptor()?, picked: false },
            storage::STORAGE_BUFFER | storage::UNIFORM => PointerPlace::Outside(Place::View { view: descriptor()?, byte: 0 }),
            _ => PointerPlace::Local { variable: id, path: Path::default() },
        };
        Ok(Pointer { place, to: v.of })
    }

    fn pointer(&self, id: u32) -> Result<Pointer, NotFollowed> {
        match self.value(id)? {
            Value::Pointer(p) => Ok(p.clone()),
            other => stop(format!("a pointer that is {other:?}"), id),
        }
    }

    /// The part `index` of a type and how many bytes in it lies, where the type has a layout.
    fn part(&self, ty: u32, index: u64) -> Result<(Option<u32>, Option<u64>), NotFollowed> {
        Ok(match self.m.ty(ty)? {
            Type::Struct { fields } => match fields.get(index as usize) {
                Some(&(field, offset)) => (Some(field), offset.map(u64::from)),
                None => return stop("a field a struct does not have", ty),
            },
            &Type::Array { of, stride, .. } | &Type::RuntimeArray { of, stride } => {
                (Some(of), stride.map(|s| u64::from(s).wrapping_mul(index)))
            }
            Type::Number(Shape { num, count: Some(_) }) => (None, Some(u64::from(num.bits() / 8) * index)),
            other => return stop(format!("an index into {other:?}"), ty),
        })
    }

    pub(super) fn access_chain(&self, a: &[u32]) -> Result<Value, NotFollowed> {
        let (class, last) = match *self.m.ty(a[0])? {
            Type::Pointer { class, to } => (class, to),
            _ => return stop("an access chain that gives no pointer", a[1]),
        };
        let mut p = self.pointer(a[2])?;
        for (k, &id) in a[3..].iter().enumerate() {
            let index = self.scalar(id)?;
            let (to, offset) = self.part(p.to, index)?;
            let offset = || offset.map_or_else(|| stop("a place in memory without a layout", p.to), Ok);
            p.place = match p.place {
                PointerPlace::Local { variable, mut path } => {
                    if !path.push(index.min(u64::from(u32::MAX)) as u32) {
                        return stop("a variable nested too deep", variable);
                    }
                    PointerPlace::Local { variable, path }
                }
                PointerPlace::Descriptor { view, picked: false } => {
                    let view = View { slot: index as u32, ..view };
                    if class == storage::UNIFORM_CONSTANT {
                        PointerPlace::Descriptor { view, picked: true }
                    } else {
                        PointerPlace::Outside(Place::View { view, byte: 0 })
                    }
                }
                PointerPlace::Outside(Place::View { view, byte }) => {
                    PointerPlace::Outside(Place::View { view, byte: byte.wrapping_add(offset()?) })
                }
                PointerPlace::Outside(Place::Address(at)) => PointerPlace::address(at.wrapping_add(offset()?)),
                PointerPlace::Push(byte) => PointerPlace::Push(byte.wrapping_add(offset()? as u32)),
                PointerPlace::Descriptor { picked: true, .. } | PointerPlace::Texel(_) => {
                    return stop("an access chain into a descriptor", a[1]);
                }
            };
            p.to = match to {
                Some(to) => to,
                None if k + 4 == a.len() => last,
                None => return stop("an access chain past a number", a[1]),
            };
        }
        Ok(Value::Pointer(p))
    }

    pub(super) fn array_length(&mut self, at: usize, a: &[u32]) -> Result<Value, NotFollowed> {
        let p = self.pointer(a[2])?;
        let PointerPlace::Outside(Place::View { view, byte }) = p.place else {
            return stop("the length of something that is no buffer", a[1]);
        };
        let (array, offset) = self.part(p.to, u64::from(a[3]))?;
        let (Some(array), Some(offset)) = (array, offset) else { return stop("the length of an array without a layout", a[1]) };
        let &Type::RuntimeArray { stride: Some(stride), .. } = self.m.ty(array)? else {
            return stop("the length of an array of fixed length", a[1]);
        };
        let access = Access { inst: at as u32, id: a[1], op: op::ARRAY_LENGTH, non_uniform: self.m.non_uniform(a[2]) };
        Ok(Value::Bits(self.world.size(&access, view).saturating_sub(byte + offset) / u64::from(stride.max(1))))
    }

    /// The bytes a number or vector takes in memory.
    fn bytes_of(&self, ty: u32) -> Result<(Shape, usize), NotFollowed> {
        let shape = self.m.shape(ty)?;
        if shape.num == Num::Bool {
            return stop("a bool in memory", ty);
        }
        Ok((shape, shape.num.bits() as usize / 8))
    }

    fn load_outside(&mut self, access: &Access, place: &PointerPlace, ty: u32, depth: u32) -> Result<Value, NotFollowed> {
        let moved = |by: u64| match *place {
            PointerPlace::Push(at) => PointerPlace::Push(at.wrapping_add(by as u32)),
            PointerPlace::Outside(Place::Address(at)) => PointerPlace::address(at.wrapping_add(by)),
            PointerPlace::Outside(Place::View { view, byte }) => PointerPlace::Outside(Place::View { view, byte: byte + by }),
            ref other => other.clone(),
        };
        let count = match self.m.ty(ty)? {
            Type::Struct { fields } => fields.len(),
            Type::Array { len, .. } => *len as usize,
            _ => {
                let (shape, size) = self.bytes_of(ty)?;
                let mut bytes = [0; 32];
                let bytes = &mut bytes[..size * shape.count.unwrap_or(1) as usize];
                match *place {
                    PointerPlace::Outside(at) => self.world.load(access, at, bytes),
                    PointerPlace::Push(at) => {
                        for (byte, to) in (at..).zip(bytes.iter_mut()) {
                            *to = self.world.push(byte & !3).to_le_bytes()[(byte & 3) as usize];
                        }
                    }
                    ref other => return stop(format!("a load from {other:?}"), access.id),
                }
                let mut v = [0; 4];
                for (to, from) in v.iter_mut().zip(bytes.chunks_exact(size)) {
                    *to = number_at(from);
                }
                return Ok(shape.count.map_or(Value::Bits(v[0]), |n| Value::Vector(n as u8, v)));
            }
        };
        if depth > 8 {
            return stop("a type nested too deep", ty);
        }
        let parts = (0..count).map(|i| {
            let (Some(part), Some(offset)) = self.part(ty, i as u64)? else { return stop("memory without a layout", ty) };
            self.load_outside(access, &moved(offset), part, depth + 1)
        });
        Ok(Value::Many(parts.collect::<Result<_, _>>()?))
    }

    pub(super) fn load_instruction(&mut self, at: usize, a: &[u32]) -> Result<Value, NotFollowed> {
        let (ty, id, from) = (a[0], a[1], a[2]);
        let p = self.pointer(from)?;
        match &p.place {
            PointerPlace::Local { variable, path } => match self.m.variables[variable].class {
                storage::INPUT => self.input_value(*variable, path, ty, At::Itself),
                _ => self.load_local(*variable, path, ty),
            },
            PointerPlace::Descriptor { view, picked: true } => {
                let handle = self.handle(*view, ty, id);
                match self.m.ty(ty)? {
                    Type::Image(_) => Ok(Value::Image(handle)),
                    Type::Sampler => Ok(Value::Sampler(handle)),
                    other => stop(format!("a descriptor of the type {other:?}"), id),
                }
            }
            PointerPlace::Outside(_) | PointerPlace::Push(_) => {
                let access = Access { inst: at as u32, id, op: op::LOAD, non_uniform: self.m.non_uniform(from) };
                self.load_outside(&access, &p.place, ty, 0)
            }
            other => stop(format!("a load from {other:?}"), id),
        }
    }

    /// A stored value as the type it is read as: nothing written is 0, and parts of a vector become one.
    fn settle(&self, value: &Value, ty: u32) -> Result<Value, NotFollowed> {
        Ok(match (value, self.m.ty(ty)?) {
            (Value::Unset, _) => self.zero(ty)?,
            (Value::Many(parts), Type::Number(_)) => match Value::vector_of(parts) {
                Some(v) => v,
                None => return stop("a vector of no numbers", ty),
            },
            (Value::Many(parts), &Type::Array { of, .. }) => {
                Value::Many(parts.iter().map(|p| self.settle(p, of)).collect::<Result<_, _>>()?)
            }
            (Value::Many(parts), Type::Struct { fields }) => {
                Value::Many(parts.iter().zip(fields).map(|(p, &(f, _))| self.settle(p, f)).collect::<Result<_, _>>()?)
            }
            (value, _) => value.clone(),
        })
    }

    fn load_local(&mut self, variable: u32, path: &Path, ty: u32) -> Result<Value, NotFollowed> {
        let mut value = self.stored.get(&variable).unwrap_or(&Value::Unset);
        let mut at = self.m.variables[&variable].of;
        for &i in path.as_slice() {
            if i >= self.length(at)? {
                self.outcome.out_of_range += 1;
                return self.zero(ty);
            }
            at = self.part(at, u64::from(i))?.0.unwrap_or(ty);
            value = match value {
                Value::Many(parts) => &parts[i as usize],
                Value::Vector(_, v) => return Ok(Value::Bits(v[i as usize])),
                _ => &Value::Unset,
            };
        }
        self.settle(value, ty)
    }

    /// How many parts a type of a variable has.
    fn length(&self, ty: u32) -> Result<u32, NotFollowed> {
        match self.m.ty(ty)? {
            Type::Struct { fields } => Ok(fields.len() as u32),
            Type::Array { len, .. } => Ok(*len),
            Type::Number(Shape { count: Some(n), .. }) => Ok(*n),
            other => stop(format!("an index into {other:?}"), ty),
        }
    }

    fn store_local(&mut self, variable: u32, path: &Path, value: Value) -> Result<(), NotFollowed> {
        let mut ty = self.m.variables[&variable].of;
        // The lengths on the way, before the variable is touched.
        let mut lengths = Vec::with_capacity(path.as_slice().len());
        for &i in path.as_slice() {
            let length = self.length(ty)?;
            if i >= length {
                self.outcome.out_of_range += 1;
                return Ok(());
            }
            lengths.push(length as usize);
            ty = self.part(ty, u64::from(i))?.0.unwrap_or(ty);
        }
        let mut place = self.stored.entry(variable).or_insert(Value::Unset);
        for (&i, length) in path.as_slice().iter().zip(lengths) {
            if let Value::Vector(n, v) = place {
                *place = Value::Many(v[..usize::from(*n)].iter().map(|&x| Value::Bits(x)).collect());
            } else if *place == Value::Unset {
                *place = Value::Many(vec![Value::Unset; length]);
            }
            let Value::Many(parts) = place else { return stop("a store into a number", variable) };
            place = &mut parts[i as usize];
        }
        *place = value;
        Ok(())
    }

    fn store_outside(&mut self, access: &Access, at: Place, value: &Value, ty: u32) -> Result<(), NotFollowed> {
        let (shape, size) = self.bytes_of(ty)?;
        let mut room = [0];
        let Some(numbers) = value.numbers(&mut room) else { return stop("a store of no number", ty) };
        if numbers.len() != shape.count.unwrap_or(1) as usize {
            return stop("a store of another type than its place", ty);
        }
        let bytes: Vec<u8> = numbers.iter().flat_map(|x| x.to_le_bytes().into_iter().take(size)).collect();
        self.world.store(access, at, &bytes);
        Ok(())
    }

    /// `OpStore` and `OpAtomicStore`.
    pub(super) fn store_instruction(&mut self, at: usize, code: u16, a: &[u32]) -> Result<(), NotFollowed> {
        let p = self.pointer(a[0])?;
        let access = Access { inst: at as u32, id: 0, op: code, non_uniform: self.m.non_uniform(a[0]) };
        if code == op::ATOMIC_STORE {
            return self.atomic(&access, &p, self.scalar(a[3])?, 0).map(|_| ());
        }
        let value = self.value(a[1])?.clone();
        match p.place {
            PointerPlace::Local { variable, path } => self.store_local(variable, &path, value),
            PointerPlace::Outside(_) if self.helper => Ok(()),
            PointerPlace::Outside(place) => self.store_outside(&access, place, &value, p.to),
            other => stop(format!("a store to {other:?}"), a[0]),
        }
    }

    pub(super) fn atomic_instruction(&mut self, at: usize, code: u16, a: &[u32]) -> Result<Value, NotFollowed> {
        let p = self.pointer(a[2])?;
        let access = Access { inst: at as u32, id: a[1], op: code, non_uniform: self.m.non_uniform(a[2]) };
        let (value, compare) = match code {
            op::ATOMIC_LOAD | op::ATOMIC_I_INCREMENT | op::ATOMIC_I_DECREMENT => (0, 0),
            op::ATOMIC_COMPARE_EXCHANGE => (self.scalar(a[6])?, self.scalar(a[7])?),
            _ => (self.scalar(a[5])?, 0),
        };
        self.atomic(&access, &p, value, compare).map(Value::Bits)
    }

    fn atomic(&mut self, access: &Access, p: &Pointer, value: u64, compare: u64) -> Result<u64, NotFollowed> {
        let num = self.m.shape(p.to)?.num;
        let atomic = Atomic { op: access.op, num, value, compare };
        let old = match &p.place {
            PointerPlace::Local { variable, path } => {
                let Value::Bits(old) = self.load_local(*variable, path, p.to)? else { return stop("an atomic on no number", access.id) };
                if access.op != op::ATOMIC_LOAD {
                    self.store_local(*variable, path, Value::Bits(atomic.apply(old)))?;
                }
                old
            }
            _ if self.helper => 0,
            PointerPlace::Outside(place) => self.world.atomic(access, *place, &atomic),
            PointerPlace::Texel(texel) => self.world.image_atomic(access, texel, &atomic),
            other => return stop(format!("an atomic on {other:?}"), access.id),
        };
        Ok(old & num.mask())
    }

    /// Reads the input `variable`, `path` into it, as the type `ty`.
    fn input_value(&mut self, variable: u32, path: &Path, ty: u32, at: At) -> Result<Value, NotFollowed> {
        let Some(name) = self.m.variables[&variable].name else { return stop("an input without a name", variable) };
        if let &Type::Array { of, len, .. } = self.m.ty(ty)? {
            let parts = (0..len).map(|i| {
                let mut path = *path;
                if path.push(i) { self.input_value(variable, &path, of, at) } else { stop("an input nested too deep", variable) }
            });
            return Ok(Value::Many(parts.collect::<Result<_, _>>()?));
        }
        let Shape { num, count } = self.m.shape(ty)?;
        let mut v = [0; 4];
        for (part, to) in (0..count.unwrap_or(1)).zip(&mut v) {
            let mut path = *path;
            if count.is_some() && !path.push(part) {
                return stop("an input nested too deep", variable);
            }
            *to = num.mask() & match name {
                Name::BuiltIn(b) => u64::from(self.built_in(b, variable, path.as_slice())?),
                Name::Location { .. } => self.world.input(name, path.as_slice(), num, at),
                Name::Block(_) => return stop("a block of inputs", variable),
            };
        }
        Ok(count.map_or(Value::Bits(v[0]), |n| Value::Vector(n as u8, v)))
    }

    fn built_in(&self, b: u32, variable: u32, path: &[u32]) -> Result<u32, NotFollowed> {
        let part = match path {
            [] => 0,
            &[part @ 0..4] => part as usize,
            _ => return stop(format!("a part of the built-in {b}"), variable),
        };
        if let Some(value) = self.input.built_ins.get(&b) {
            return Ok(value[part]);
        }
        let size = self.input.built_ins.get(&builtin::SUBGROUP_SIZE).map_or(32, |v| v[0]);
        match (b, lane_mask(b, self.input.lane)) {
            (builtin::SUBGROUP_LOCAL_INVOCATION_ID, _) => Ok(self.input.lane),
            (_, Some(mask)) if part < 2 => {
                let lanes = if size >= 64 { u64::MAX } else { (1 << size) - 1 };
                Ok((mask & lanes) .checked_shr(32 * part as u32).unwrap_or(0) as u32)
            }
            (_, Some(_)) => Ok(0),
            _ => stop(format!("no value for the built-in {b}"), variable),
        }
    }

    pub(super) fn interpolate(&mut self, a: &[u32]) -> Result<Value, NotFollowed> {
        let Pointer { place: PointerPlace::Local { variable, path }, .. } = self.pointer(a[4])? else {
            return stop("an interpolation of no input", a[1]);
        };
        let at = match a[3] {
            glsl_op::INTERPOLATE_AT_CENTROID => At::Centroid,
            glsl_op::INTERPOLATE_AT_SAMPLE => At::Sample(self.scalar(a[5])?),
            _ => match self.numbers(a[5])?[..] {
                [x, y] => At::Offset(x, y),
                _ => return stop("an interpolation at no point", a[1]),
            },
        };
        self.input_value(variable, &path, a[0], at)
    }

    /// Hands out every number the lane wrote to an output, as it stands at the end.
    pub(super) fn export_outputs(&mut self) -> Result<(), NotFollowed> {
        for (id, variable) in self.m.variables() {
            if variable.class == storage::OUTPUT
                && let (Some(name), Some(value)) = (variable.name, self.stored.remove(&id))
            {
                self.export(name, &value, variable.of, Path::default(), id)?;
            }
        }
        Ok(())
    }

    fn export(&mut self, name: Name, value: &Value, ty: u32, path: Path, id: u32) -> Result<(), NotFollowed> {
        let deeper = |i: usize| {
            let mut path = path;
            if path.push(i as u32) { Ok(path) } else { stop("an output nested too deep", id) }
        };
        match (value, self.m.ty(ty)?) {
            (Value::Unset, _) => Ok(()),
            (&Value::Bits(x), &Type::Number(Shape { num, .. })) => {
                self.world.export(name, path.as_slice(), num, x);
                Ok(())
            }
            (Value::Vector(n, v), &Type::Number(Shape { num, .. })) => {
                for (i, &x) in v[..usize::from(*n)].iter().enumerate() {
                    self.world.export(name, deeper(i)?.as_slice(), num, x);
                }
                Ok(())
            }
            (Value::Many(parts), Type::Number(_)) => {
                parts.iter().enumerate().try_for_each(|(i, part)| self.export(name, part, ty, deeper(i)?, id))
            }
            (Value::Many(parts), &Type::Array { of, .. }) => {
                parts.iter().enumerate().try_for_each(|(i, part)| self.export(name, part, of, deeper(i)?, id))
            }
            (Value::Many(parts), Type::Struct { fields }) => {
                for (i, (part, &(field, _))) in (0..).zip(parts.iter().zip(fields)) {
                    let Some(name) = self.m.member_name(ty, i) else { return stop("an output field without a name", ty) };
                    self.export(name, part, field, path, id)?;
                }
                Ok(())
            }
            (value, _) => stop(format!("an output that is {value:?}"), id),
        }
    }
}
