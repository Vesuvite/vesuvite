//! What an id holds while a module runs.
use super::world::{Image, Place, View};

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// Never written; reads as 0.
    Unset,
    /// A scalar's bits, the unused ones 0; a bool is 0 or 1.
    Bits(u64),
    Vector(u8, [u64; 4]),
    /// An array, a struct or the pair an extended multiplication gives.
    Many(Vec<Value>),
    Pointer(Pointer),
    Image(Handle),
    Sampler(Handle),
    SampledImage { image: Handle, sampler: Handle },
}

/// A descriptor as loaded: which one, and whether the loaded value carries `NonUniform`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handle {
    pub view: View,
    pub non_uniform: bool,
    /// The type it was loaded as.
    pub ty: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pointer {
    pub place: PointerPlace,
    /// The type it points to.
    pub to: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PointerPlace {
    /// A variable of the lane or its group, and the way into it.
    Local { variable: u32, path: Path },
    Outside(Place),
    /// A descriptor of set and binding, or the array of them before an index picked one.
    Descriptor { view: View, picked: bool },
    Push(u32),
    Texel(Box<Image>),
}

/// Up to six indices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Path {
    len: u8,
    index: [u32; Self::MOST],
}

impl Path {
    const MOST: usize = 6;

    pub fn push(&mut self, index: u32) -> bool {
        let Some(slot) = self.index.get_mut(usize::from(self.len)) else { return false };
        *slot = index;
        self.len += 1;
        true
    }

    pub fn as_slice(&self) -> &[u32] {
        &self.index[..usize::from(self.len)]
    }
}

impl Value {
    pub fn vector(parts: &[u64]) -> Self {
        let mut v = [0; 4];
        v[..parts.len()].copy_from_slice(parts);
        Self::Vector(parts.len() as u8, v)
    }

    pub fn vector_of(parts: &[Value]) -> Option<Self> {
        let mut flat = Vec::with_capacity(4);
        for part in parts {
            flat.extend_from_slice(part.numbers(&mut [0])?);
        }
        (2..=4).contains(&flat.len()).then(|| Self::vector(&flat))
    }

    /// The numbers of a scalar or vector; `room` backs a scalar.
    pub fn numbers<'v>(&'v self, room: &'v mut [u64; 1]) -> Option<&'v [u64]> {
        match self {
            Self::Unset => Some(&[0]),
            Self::Bits(b) => {
                room[0] = *b;
                Some(&room[..])
            }
            Self::Vector(n, v) => Some(&v[..usize::from(*n)]),
            _ => None,
        }
    }
}
