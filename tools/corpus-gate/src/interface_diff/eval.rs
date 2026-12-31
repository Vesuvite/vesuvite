//! One lane, instruction by instruction.
use super::arith;
use super::group;
use super::module::{Module, NotFollowed, Num, Shape, Type, stop, zero};
use super::value::{Handle, Pointer, PointerPlace, Value};
use super::world::{Input, World};
use vesuvite_shader::emit_spirv::types::{glsl_op, op};
use std::collections::BTreeMap;

/// How many instructions one lane may run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Steps(pub u64);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    pub steps: u64,
    /// The lane became a helper or was killed.
    pub discarded: bool,
    /// Indices past the end of an array of the lane or its group; such a load gives 0 and such a store is dropped.
    pub out_of_range: u32,
}

pub(super) struct Lane<'a, W: World + ?Sized> {
    pub m: &'a Module,
    pub world: &'a mut W,
    pub input: &'a Input,
    values: Vec<Value>,
    /// What variables of the lane and its group hold.
    pub(super) stored: BTreeMap<u32, Value>,
    pub helper: bool,
    killed: bool,
    pub outcome: Outcome,
    limit: u64,
}

/// Runs `m` for one lane over `world`.
pub fn run(m: &Module, world: &mut dyn World, input: &Input, limit: Steps) -> Result<Outcome, NotFollowed> {
    let mut lane = Lane {
        m,
        world,
        input,
        values: m.constants.clone(),
        stored: BTreeMap::new(),
        helper: false,
        killed: false,
        outcome: Outcome::default(),
        limit: limit.0,
    };
    for (id, variable) in m.variables() {
        let pointer = lane.variable_pointer(id, variable)?;
        lane.values[id as usize] = Value::Pointer(pointer);
        lane.start_variable(id);
    }
    lane.call(m.entry, &[], 0)?;
    lane.export_outputs()?;
    Ok(lane.outcome)
}

impl<W: World + ?Sized> Lane<'_, W> {
    pub(super) fn value(&self, id: u32) -> Result<&Value, NotFollowed> {
        match self.values.get(id as usize) {
            Some(Value::Unset) | None => stop("a value used before it is made", id),
            Some(value) => Ok(value),
        }
    }

    /// The numbers of a scalar or vector and how many there are.
    fn parts(&self, id: u32) -> Result<([u64; 4], usize), NotFollowed> {
        match self.value(id)? {
            Value::Bits(b) => Ok(([*b, 0, 0, 0], 1)),
            Value::Vector(n, v) => Ok((*v, usize::from(*n))),
            other => stop(format!("a number that is {other:?}"), id),
        }
    }

    pub(super) fn numbers(&self, id: u32) -> Result<Vec<u64>, NotFollowed> {
        self.parts(id).map(|(v, n)| v[..n].to_vec())
    }

    pub(super) fn scalar(&self, id: u32) -> Result<u64, NotFollowed> {
        match self.value(id)? {
            Value::Bits(b) => Ok(*b),
            other => stop(format!("a scalar that is {other:?}"), id),
        }
    }

    fn jump(&self, label: u32) -> Result<usize, NotFollowed> {
        match self.m.labels[label as usize] {
            u32::MAX => stop("a branch to no block", label),
            at => Ok(at as usize),
        }
    }

    fn call(&mut self, function: u32, arguments: &[Value], depth: u32) -> Result<Option<Value>, NotFollowed> {
        let m = self.m;
        if depth > 64 {
            return stop("calls nested too deep", function);
        }
        let Some(start) = m.functions.get(&function) else { return stop("a call of no function", function) };
        let mut at = start.start as usize;
        let mut arguments = arguments.iter();
        while m.insts[at].op == op::FUNCTION_PARAMETER {
            let id = m.operands(at)[1];
            self.values[id as usize] = match arguments.next() {
                Some(v) => v.clone(),
                None => return stop("a call without its argument", id),
            };
            at += 1;
        }
        let (mut block, mut from) = (0, 0);
        loop {
            self.outcome.steps += 1;
            if self.outcome.steps > self.limit {
                return stop("more steps than the limit", function);
            }
            let (code, a) = (m.insts[at].op, m.operands(at));
            at += 1;
            match code {
                op::LABEL => {
                    block = a[0];
                    at = self.phis(at, from)?;
                }
                op::SELECTION_MERGE | op::LOOP_MERGE | op::NOP | op::LINE | crate::spirv::extra_op::NO_LINE => {}
                op::BRANCH => (from, at) = (block, self.jump(a[0])?),
                op::BRANCH_CONDITIONAL => {
                    let to = if self.scalar(a[0])? != 0 { a[1] } else { a[2] };
                    (from, at) = (block, self.jump(to)?);
                }
                op::SWITCH => (from, at) = (block, self.jump(self.switch(a)?)?),
                op::RETURN => return Ok(None),
                op::RETURN_VALUE => return self.value(a[0]).map(|v| Some(v.clone())),
                op::KILL => {
                    self.become_helper();
                    self.killed = true;
                    return Ok(None);
                }
                op::UNREACHABLE => return stop("OpUnreachable was reached", function),
                op::FUNCTION_CALL => {
                    let arguments = a[3..].iter().map(|&id| self.value(id).cloned()).collect::<Result<Vec<_>, _>>()?;
                    let result = self.call(a[2], &arguments, depth + 1)?;
                    if self.killed {
                        return Ok(None);
                    }
                    self.values[a[1] as usize] = result.unwrap_or(Value::Unset);
                }
                op::VARIABLE => self.start_variable(a[1]),
                op::STORE | op::ATOMIC_STORE => self.store_instruction(at - 1, code, a)?,
                op::IMAGE_WRITE => {
                    self.image_instruction(at - 1, code, a)?;
                }
                op::CONTROL_BARRIER | op::MEMORY_BARRIER | op::BEGIN_INVOCATION_INTERLOCK_EXT | op::END_INVOCATION_INTERLOCK_EXT => {}
                op::DEMOTE_TO_HELPER_INVOCATION => self.become_helper(),
                op::SET_MESH_OUTPUTS_EXT => {
                    let (vertices, primitives) = (self.scalar(a[0])?, self.scalar(a[1])?);
                    self.world.mesh_outputs(vertices as u32, primitives as u32);
                }
                _ => {
                    let value = self.compute(at - 1, code, a)?;
                    self.values[a[1] as usize] = value;
                }
            }
        }
    }

    /// Puts a variable's first value there, or nothing.
    fn start_variable(&mut self, id: u32) {
        match self.m.variables[&id].initial {
            Some(constant) => self.stored.insert(id, self.m.constants[constant as usize].clone()),
            None => self.stored.remove(&id),
        };
    }

    fn become_helper(&mut self) {
        if !self.helper {
            self.helper = true;
            self.outcome.discarded = true;
            self.world.discard();
        }
    }

    /// The phis at the head of a block, all read before one is written.
    fn phis(&mut self, first: usize, from: u32) -> Result<usize, NotFollowed> {
        let m = self.m;
        let count = m.insts[first..].iter().take_while(|i| i.op == op::PHI).count();
        let read = |lane: &Self, at: usize| {
            let a = m.operands(at);
            match a[2..].chunks_exact(2).find(|arm| arm[1] == from) {
                Some(arm) => lane.value(arm[0]).cloned(),
                None => stop("a phi without the block it was reached from", a[1]),
            }
        };
        if count == 1 {
            self.values[m.operands(first)[1] as usize] = read(self, first)?;
        } else if count > 1 {
            let values = (first..first + count).map(|at| read(self, at)).collect::<Result<Vec<_>, _>>()?;
            for (at, value) in (first..).zip(values) {
                self.values[m.operands(at)[1] as usize] = value;
            }
        }
        self.outcome.steps += count as u64;
        Ok(first + count)
    }

    fn switch(&self, a: &[u32]) -> Result<u32, NotFollowed> {
        let selector = self.scalar(a[0])?;
        let words = if self.m.num_of(a[0])?.bits() > 32 { 2 } else { 1 };
        let hit = a[2..].chunks_exact(words + 1).find(|arm| {
            let literal = u64::from(arm[0]) | if words == 2 { u64::from(arm[1]) << 32 } else { 0 };
            literal == selector
        });
        Ok(hit.map_or(a[1], |arm| arm[words]))
    }

    /// Applies `f` to the operands' numbers, place by place.
    fn each<const N: usize>(&self, ids: [u32; N], shape: Shape, f: impl Fn([u64; N]) -> Option<u64>, code: u16) -> Result<Value, NotFollowed> {
        let mut operands = [[0; 4]; N];
        let count = shape.count.unwrap_or(1) as usize;
        for (to, id) in operands.iter_mut().zip(ids) {
            let (v, n) = self.parts(id)?;
            if n != count {
                return stop(format!("instruction {code} on {n} numbers instead of {count}"), id);
            }
            *to = v;
        }
        let mut out = [0; 4];
        for (i, to) in out.iter_mut().enumerate().take(count) {
            match f(std::array::from_fn(|k| operands[k][i])) {
                Some(x) => *to = x,
                None => return stop(format!("instruction {code} on numbers of this kind"), ids[0]),
            }
        }
        Ok(shape.count.map_or(Value::Bits(out[0]), |n| Value::Vector(n as u8, out)))
    }

    fn compute(&mut self, at: usize, code: u16, a: &[u32]) -> Result<Value, NotFollowed> {
        let m = self.m;
        let flush = m.modes.flush32;
        match code {
            op::LOAD => self.load_instruction(at, a),
            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN => self.access_chain(a),
            op::ARRAY_LENGTH => self.array_length(at, a),
            op::IMAGE_TEXEL_POINTER => self.texel_pointer(a),
            op::SAMPLED_IMAGE => match (self.value(a[2])?, self.value(a[3])?) {
                (&Value::Image(image), &Value::Sampler(sampler)) => Ok(Value::SampledImage { image, sampler }),
                other => stop(format!("a sampled image of {other:?}"), a[1]),
            },
            c if op::is_atomic(c) => self.atomic_instruction(at, code, a),
            c if (op::IMAGE_SAMPLE_IMPLICIT_LOD..=op::IMAGE_QUERY_SAMPLES).contains(&c) => self.image_instruction(at, code, a),
            c if (op::GROUP_NON_UNIFORM_ELECT..=op::GROUP_NON_UNIFORM_QUAD_SWAP).contains(&c) => self.group_instruction(code, a),
            op::IS_HELPER_INVOCATION_EXT => Ok(Value::Bits(u64::from(self.helper))),
            op::CONVERT_U_TO_PTR => {
                Ok(Value::Pointer(Pointer { place: PointerPlace::address(self.scalar(a[2])?), to: self.pointee(a[0])? }))
            }
            op::CONVERT_PTR_TO_U => match self.value(a[2])? {
                Value::Pointer(p) => p.place.as_address().map_or_else(|| stop("the address of no memory", a[1]), |x| Ok(Value::Bits(x))),
                other => stop(format!("the address of {other:?}"), a[1]),
            },
            op::COPY_OBJECT => self.value(a[2]).cloned(),
            op::BITCAST => self.bitcast(a),
            op::SELECT => {
                if let Value::Bits(which) = *self.value(a[2])? {
                    return self.value(if which != 0 { a[3] } else { a[4] }).cloned();
                }
                self.each([a[2], a[3], a[4]], m.shape(a[0])?, |[c, x, y]| Some(if c != 0 { x } else { y }), code)
            }
            op::VECTOR_EXTRACT_DYNAMIC => {
                let ((v, n), i) = (self.parts(a[2])?, self.scalar(a[3])?);
                Ok(Value::Bits(v[..n].get(i as usize).copied().unwrap_or(0)))
            }
            op::VECTOR_SHUFFLE => {
                let all = [self.numbers(a[2])?, self.numbers(a[3])?].concat();
                let picked: Vec<u64> = a[4..].iter().map(|&i| all.get(i as usize).copied().unwrap_or(0)).collect();
                if picked.len() > 4 { stop("a vector of more than four", a[1]) } else { Ok(Value::vector(&picked)) }
            }
            op::COMPOSITE_CONSTRUCT => {
                let parts = a[2..].iter().map(|&id| self.value(id).cloned()).collect::<Result<Vec<_>, _>>()?;
                match m.ty(a[0])? {
                    Type::Number(_) => Value::vector_of(&parts).map_or_else(|| stop("a vector of no numbers", a[1]), Ok),
                    _ => Ok(Value::Many(parts)),
                }
            }
            op::COMPOSITE_EXTRACT => {
                let mut value = self.value(a[2])?;
                for (k, &i) in a[3..].iter().enumerate() {
                    value = match value {
                        Value::Many(parts) if (i as usize) < parts.len() => &parts[i as usize],
                        Value::Vector(n, v) if i < u32::from(*n) && k + 4 == a.len() => return Ok(Value::Bits(v[i as usize])),
                        _ => return stop("a part a value does not have", a[1]),
                    };
                }
                Ok(value.clone())
            }
            op::COMPOSITE_INSERT => {
                let (part, mut whole) = (self.value(a[2])?.clone(), self.value(a[3])?.clone());
                if insert(&mut whole, &a[4..], part) { Ok(whole) } else { stop("a part a value does not have", a[1]) }
            }
            op::ANY | op::ALL => {
                let (v, n) = self.parts(a[2])?;
                let yes = if code == op::ANY { v[..n].iter().any(|&x| x != 0) } else { v[..n].iter().all(|&x| x != 0) };
                Ok(Value::Bits(u64::from(yes)))
            }
            op::I_ADD_CARRY | op::I_SUB_BORROW | op::U_MUL_EXTENDED | op::S_MUL_EXTENDED => {
                let bits = m.num_of(a[2])?.bits();
                let shape = m.shape(m.value_types[a[2] as usize])?;
                let half = |i: usize| self.each([a[2], a[3]], shape, |[x, y]| arith::pair(code, bits, x, y).map(|p| p[i]), code);
                Ok(Value::Many(vec![half(0)?, half(1)?]))
            }
            op::BIT_FIELD_INSERT => {
                let ((at, count), shape) = ((self.scalar(a[4])?, self.scalar(a[5])?), m.shape(a[0])?);
                self.each([a[2], a[3]], shape, |[base, x]| Some(arith::bits_insert(base, x, at, count, shape.num.bits())), code)
            }
            op::BIT_FIELD_S_EXTRACT | op::BIT_FIELD_U_EXTRACT => {
                let ((at, count), shape) = ((self.scalar(a[3])?, self.scalar(a[4])?), m.shape(a[0])?);
                let signed = code == op::BIT_FIELD_S_EXTRACT;
                self.each([a[2]], shape, |[base]| Some(arith::bits_extract(base, at, count, signed, shape.num.bits())), code)
            }
            op::EXT_INST => self.extended_instruction(a),
            _ if a.len() == 3 => {
                let (shape, from) = (m.shape(a[0])?, m.num_of(a[2])?);
                self.each([a[2]], shape, |[x]| arith::unary(code, from, shape.num, x, flush), code)
            }
            _ if a.len() == 4 => {
                let (shape, from) = (m.shape(a[0])?, m.num_of(a[2])?);
                self.each([a[2], a[3]], shape, |[x, y]| arith::binary(code, from, shape.num, x, y, flush), code)
            }
            _ => stop(format!("the instruction {code} with {} operands", a.len()), a.get(1).copied().unwrap_or(0)),
        }
    }

    /// The same bits, from the lowest on, cut into the numbers of the result.
    fn bitcast(&self, a: &[u32]) -> Result<Value, NotFollowed> {
        let to_pointer = matches!(self.m.ty(a[0])?, Type::Pointer { .. });
        let from = self.value(a[2])?;
        let (mut wide, mut at) = (0u128, 0);
        if let Value::Pointer(p) = from {
            let Some(address) = p.place.as_address() else { return stop("the bits of a pointer that is no address", a[1]) };
            wide = u128::from(address);
        } else {
            let ((v, n), bits) = (self.parts(a[2])?, self.m.num_of(a[2])?.bits());
            if n as u32 * bits > 128 {
                return stop("a cast of more than 128 bits", a[1]);
            }
            for &x in &v[..n] {
                wide |= u128::from(x) << at;
                at += bits;
            }
        }
        if to_pointer {
            return Ok(Value::Pointer(Pointer { place: PointerPlace::address(wide as u64), to: self.pointee(a[0])? }));
        }
        let Shape { num, count } = self.m.shape(a[0])?;
        let part = |i: u32| (wide >> (i * num.bits())) as u64 & num.mask();
        Ok(match count {
            None => Value::Bits(part(0)),
            Some(n) if n * num.bits() > 128 => return stop("a cast of more than 128 bits", a[1]),
            Some(n) => Value::vector(&(0..n).map(part).collect::<Vec<_>>()),
        })
    }

    fn extended_instruction(&mut self, a: &[u32]) -> Result<Value, NotFollowed> {
        let (m, id, number) = (self.m, a[1], a[3]);
        if m.glsl != Some(a[2]) {
            return stop("an instruction set that was not imported", id);
        }
        let flush = m.modes.flush32;
        match number {
            glsl_op::INTERPOLATE_AT_CENTROID | glsl_op::INTERPOLATE_AT_SAMPLE | glsl_op::INTERPOLATE_AT_OFFSET => {
                return self.interpolate(a);
            }
            glsl_op::PACK_HALF2X16 => {
                let (v, _) = self.parts(a[4])?;
                let half = |x: u64| arith::unary(op::F_CONVERT, Num::Float(32), Num::Float(16), x, flush).unwrap_or(0);
                return Ok(Value::Bits(half(v[0]) | half(v[1]) << 16));
            }
            glsl_op::UNPACK_HALF2X16 => {
                let x = self.scalar(a[4])?;
                let wide = |x: u64| arith::unary(op::F_CONVERT, Num::Float(16), Num::Float(32), x & 0xffff, flush).unwrap_or(0);
                return Ok(Value::vector(&[wide(x), wide(x >> 16)]));
            }
            glsl_op::FREXP_STRUCT => {
                let shape = m.shape(m.value_types[a[4] as usize])?;
                let bits = shape.num.bits();
                let split = |x: u64| super::float::frexp(super::float::to_f64(x, bits));
                let part = self.each([a[4]], shape, |[x]| Some(super::float::from_f64(split(x).0, bits)), op::EXT_INST)?;
                let exponent = self.each([a[4]], shape, |[x]| Some(split(x).1 as u32 as u64), op::EXT_INST)?;
                return Ok(Value::Many(vec![part, exponent]));
            }
            _ => {}
        }
        let (shape, num) = (m.shape(a[0])?, m.num_of(a[4])?);
        let done = match a[4..] {
            [x] => self.each([x], shape, |x| arith::extended(number, num, &x, flush), op::EXT_INST),
            [x, y] => self.each([x, y], shape, |x| arith::extended(number, num, &x, flush), op::EXT_INST),
            [x, y, z] => self.each([x, y, z], shape, |x| arith::extended(number, num, &x, flush), op::EXT_INST),
            _ => return stop(format!("the extended instruction {number} with {} operands", a.len() - 4), id),
        };
        done.map_err(|e| NotFollowed { what: format!("{} (extended {number})", e.what), id })
    }

    fn group_instruction(&self, code: u16, a: &[u32]) -> Result<Value, NotFollowed> {
        let (m, lane) = (self.m, self.input.lane);
        let ballot = |id: u32| self.parts(id).map(|(v, _)| v);
        let odd = || stop(format!("the group instruction {code} in this form"), a[1]);
        match code {
            op::GROUP_NON_UNIFORM_ELECT | op::GROUP_NON_UNIFORM_ALL_EQUAL => Ok(Value::Bits(1)),
            op::GROUP_NON_UNIFORM_ALL
            | op::GROUP_NON_UNIFORM_ANY
            | op::GROUP_NON_UNIFORM_BROADCAST
            | op::GROUP_NON_UNIFORM_BROADCAST_FIRST
            | op::GROUP_NON_UNIFORM_SHUFFLE
            | op::GROUP_NON_UNIFORM_SHUFFLE_XOR
            | op::GROUP_NON_UNIFORM_QUAD_BROADCAST
            | op::GROUP_NON_UNIFORM_QUAD_SWAP => self.value(a[3]).cloned(),
            op::GROUP_NON_UNIFORM_BALLOT => Ok(Value::Vector(4, group::ballot(lane, self.scalar(a[3])? != 0))),
            op::GROUP_NON_UNIFORM_INVERSE_BALLOT => Ok(Value::Bits(group::ballot_bit(&ballot(a[3])?, u64::from(lane)))),
            op::GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT => Ok(Value::Bits(group::ballot_bit(&ballot(a[3])?, self.scalar(a[4])?))),
            op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT => {
                group::bit_count(a[3], &ballot(a[4])?, lane).map_or_else(odd, |n| Ok(Value::Bits(n)))
            }
            op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB | op::GROUP_NON_UNIFORM_BALLOT_FIND_MSB => {
                Ok(Value::Bits(group::find(&ballot(a[3])?, code == op::GROUP_NON_UNIFORM_BALLOT_FIND_MSB)))
            }
            op::GROUP_NON_UNIFORM_I_ADD..=op::GROUP_NON_UNIFORM_LOGICAL_XOR => {
                let shape = m.shape(a[0])?;
                self.each([a[4]], shape, |[x]| group::reduce(code, a[3], shape.num, x), code)
            }
            _ => odd(),
        }
    }

    pub(super) fn zero(&self, ty: u32) -> Result<Value, NotFollowed> {
        zero(&self.m.types, ty, 0)
    }

    pub(super) fn handle(&self, view: super::world::View, ty: u32, id: u32) -> Handle {
        Handle { view, ty, non_uniform: self.m.non_uniform(id) }
    }
}

fn insert(whole: &mut Value, path: &[u32], part: Value) -> bool {
    match (path.split_first(), whole) {
        (None, whole) => {
            *whole = part;
            true
        }
        (Some((&i, rest)), Value::Many(parts)) => parts.get_mut(i as usize).is_some_and(|p| insert(p, rest, part)),
        (Some((&i, [])), Value::Vector(n, v)) if i < u32::from(*n) => {
            let Value::Bits(x) = part else { return false };
            v[i as usize] = x;
            true
        }
        _ => false,
    }
}
