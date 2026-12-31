//! What a module does to the outside, and where its values come from.
use super::module::{ImageType, Name, Num};
use vesuvite_shader::emit_spirv::types::op;
use std::collections::BTreeMap;

/// One descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct View {
    pub set: u32,
    pub binding: u32,
    pub slot: u32,
}

/// A byte in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Place {
    View { view: View, byte: u64 },
    Address(u64),
}

/// The instruction that reaches out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access {
    /// Its place in the module, as [`super::Module::accesses`] counts.
    pub inst: u32,
    /// Its result, 0 for a store.
    pub id: u32,
    pub op: u16,
    /// Whether the pointer or image it goes through carries `NonUniform`.
    pub non_uniform: bool,
}

/// An operation on one image. All numbers are bits of the operand's own type.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub view: View,
    pub ty: ImageType,
    /// `NonUniform` on the loaded image.
    pub marked: bool,
    /// The sampler, and `NonUniform` on it as loaded.
    pub sampler: Option<(View, bool)>,
    pub coordinates: Vec<u64>,
    pub coordinate_type: Option<Num>,
    pub reference: Option<u64>,
    pub component: Option<u64>,
    pub texel: Vec<u64>,
    /// The image operands in the order of their bits.
    pub operands: Vec<(u32, Vec<u64>)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Atomic {
    pub op: u16,
    pub num: Num,
    pub value: u64,
    /// What a compare exchange waits for.
    pub compare: u64,
}

impl Atomic {
    /// What stands in memory after it, if `old` stood there.
    pub fn apply(&self, old: u64) -> u64 {
        let (v, bits) = (self.value, self.num.bits());
        let signed = |x: u64| super::arith::sign_extend(x, bits);
        let float = |x: u64| super::float::to_f64(x, bits);
        let pick = |new: bool| if new { v } else { old };
        let new = match self.op {
            op::ATOMIC_LOAD => old,
            op::ATOMIC_STORE | op::ATOMIC_EXCHANGE => v,
            op::ATOMIC_COMPARE_EXCHANGE => pick(old == self.compare),
            op::ATOMIC_I_INCREMENT => old.wrapping_add(1),
            op::ATOMIC_I_DECREMENT => old.wrapping_sub(1),
            op::ATOMIC_I_ADD => old.wrapping_add(v),
            op::ATOMIC_I_SUB => old.wrapping_sub(v),
            op::ATOMIC_S_MIN => pick(signed(v) < signed(old)),
            op::ATOMIC_U_MIN => pick(v < old),
            op::ATOMIC_S_MAX => pick(signed(v) > signed(old)),
            op::ATOMIC_U_MAX => pick(v > old),
            op::ATOMIC_AND => old & v,
            op::ATOMIC_OR => old | v,
            op::ATOMIC_XOR => old ^ v,
            op::ATOMIC_F_MIN_EXT => super::float::min(old, v, bits),
            op::ATOMIC_F_MAX_EXT => super::float::max(old, v, bits),
            op::ATOMIC_F_ADD_EXT => super::float::from_f64(float(old) + float(v), bits),
            other => unreachable!("instruction {other} is no atomic"),
        };
        new & self.num.mask()
    }
}

/// What the hardware hands the lane.
#[derive(Clone, Debug, Default)]
pub struct Input {
    /// The lane's place in its subgroup.
    pub lane: u32,
    pub built_ins: BTreeMap<u32, [u32; 4]>,
}

/// Where an input is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum At {
    Itself,
    Centroid,
    Sample(u64),
    Offset(u64, u64),
}

/// The state a lane runs over. An answer has as many bits as were asked for.
pub trait World {
    /// The dword of the push data at `byte`.
    fn push(&mut self, byte: u32) -> u32;
    /// An input that is not of the hardware: one number of it, `path` leading to it.
    fn input(&mut self, name: Name, path: &[u32], num: Num, at: At) -> u64;
    /// Fills `out`; past the end of a view the answer is 0.
    fn load(&mut self, access: &Access, at: Place, out: &mut [u8]);
    fn store(&mut self, access: &Access, at: Place, bytes: &[u8]);
    /// What stood there before.
    fn atomic(&mut self, access: &Access, at: Place, atomic: &Atomic) -> u64;
    /// The size of a view in bytes.
    fn size(&mut self, access: &Access, view: View) -> u64;
    /// A sample, fetch, read, write (whose answer is dropped) or query; `num` is what the answer is made of.
    fn image(&mut self, access: &Access, image: &Image, num: Num) -> [u64; 4];
    fn image_atomic(&mut self, access: &Access, image: &Image, atomic: &Atomic) -> u64;
    /// One number of an output as it stands when the lane ends, in the order of the variables.
    fn export(&mut self, name: Name, path: &[u32], num: Num, value: u64);
    fn mesh_outputs(&mut self, vertices: u32, primitives: u32);
    /// The lane becomes a helper: its stores and atomics are not asked for any more.
    fn discard(&mut self);
}
