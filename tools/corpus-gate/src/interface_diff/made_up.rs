//! A world without a title behind it: every value is made of the seed and the place it is asked at, so two runs of one
//! seed see the same one, and a load sees what the lane stored before.
use super::module::{Module, Name, Num};
use super::world::{Access, At, Atomic, Image, Input, Place, View, World};
use vesuvite_shader::emit_spirv::types::{builtin, exec_model, op};
use std::collections::{BTreeMap, BTreeSet};
use std::hash::{DefaultHasher, Hash, Hasher};

const GROUPS: u32 = 64;
const LANES: u32 = 32;

#[derive(Clone, Debug, Default)]
pub struct MadeUp {
    seed: u64,
    stored: BTreeMap<Place, u8>,
    texels: BTreeMap<(View, Vec<u64>), u64>,
    /// The instructions that reached out.
    pub ran: BTreeSet<u32>,
    pub exports: u64,
}

impl MadeUp {
    pub fn new(seed: u64) -> Self {
        Self { seed, ..Self::default() }
    }

    fn roll(&self, key: impl Hash) -> u64 {
        let mut hasher = DefaultHasher::new();
        (self.seed, key).hash(&mut hasher);
        hasher.finish()
    }

    /// Small floats, small numbers and, in every other world, arbitrary bits, which run loops to their cap.
    fn dword(&self, key: impl Hash) -> u32 {
        let roll = self.roll(key);
        let (kind, bits) = (roll & 15, (roll >> 32) as u32);
        let calm = self.seed & 1 == 1;
        match kind {
            0..8 => ((bits >> 8) as f32 * 2f32.powi(-21)).to_bits(),
            8..12 => bits & if calm { 7 } else { 63 },
            _ if calm => bits & 1,
            _ => bits,
        }
    }

    fn number(&self, key: impl Hash, num: Num) -> u64 {
        match num {
            Num::Bool => self.roll(key) & 1,
            Num::Float(32) | Num::Int(_) => {
                let low = u64::from(self.dword(&key));
                if num.bits() == 64 { low | u64::from(self.dword((&key, 1))) << 32 } else { low & num.mask() }
            }
            Num::Float(bits) => super::float::from_f64(f64::from(f32::from_bits(self.dword(key))), bits),
        }
    }

    fn byte(&self, at: Place) -> u8 {
        if let Some(&byte) = self.stored.get(&at) {
            return byte;
        }
        let (dword, byte) = match at {
            Place::View { view, byte } => (Place::View { view, byte: byte & !3 }, byte & 3),
            Place::Address(at) => (Place::Address(at & !3), at & 3),
        };
        self.dword(dword).to_le_bytes()[byte as usize]
    }

    /// What the hardware could hand one lane of `m`.
    pub fn input(&self, m: &Module) -> Input {
        let any = |key: u32, below: u32| (self.roll(("input", key)) % u64::from(below.max(1))) as u32;
        let float = |key: u32| (any(key, 1 << 20) as f32 * 2f32.powi(-20)).to_bits();
        let mut built_ins = BTreeMap::from([(builtin::SUBGROUP_SIZE, [LANES; 4])]);
        let mut lane = any(0, LANES);
        if let Some(size) = m.local_size {
            let local = [0, 1, 2].map(|i| any(1 + i, size[i as usize]));
            let group = [0, 1, 2].map(|i| any(4 + i, GROUPS));
            let index = local[0] + size[0] * (local[1] + size[1] * local[2]);
            let global = [0, 1, 2].map(|i| group[i] * size[i] + local[i]);
            lane = index % LANES;
            let wide = |[x, y, z]: [u32; 3]| [x, y, z, 0];
            built_ins.extend([
                (builtin::NUM_WORKGROUPS, wide([GROUPS; 3])),
                (builtin::WORKGROUP_ID, wide(group)),
                (builtin::LOCAL_INVOCATION_ID, wide(local)),
                (builtin::GLOBAL_INVOCATION_ID, wide(global)),
                (builtin::LOCAL_INVOCATION_INDEX, [index; 4]),
                (builtin::SUBGROUP_ID, [index / LANES; 4]),
                (builtin::NUM_SUBGROUPS, [size.iter().product::<u32>().div_ceil(LANES); 4]),
            ]);
        }
        match m.model {
            exec_model::VERTEX => built_ins.extend([
                (builtin::VERTEX_INDEX, [any(10, 4096); 4]),
                (builtin::INSTANCE_INDEX, [any(11, 64); 4]),
                (builtin::BASE_VERTEX, [any(12, 64); 4]),
                (builtin::BASE_INSTANCE, [any(13, 64); 4]),
                (builtin::DRAW_INDEX, [any(14, 64); 4]),
            ]),
            exec_model::FRAGMENT => {
                let (x, y) = (any(20, 2560) as f32 + 0.5, any(21, 1440) as f32 + 0.5);
                let (i, j) = (f32::from_bits(float(22)), f32::from_bits(float(23)));
                let bary = [(1.0 - i) * (1.0 - j), i, (1.0 - i) * j, 0.0].map(f32::to_bits);
                built_ins.extend([
                    (builtin::FRAG_COORD, [x.to_bits(), y.to_bits(), float(24), 1f32.to_bits()]),
                    (builtin::FRONT_FACING, [any(25, 2); 4]),
                    (builtin::SAMPLE_ID, [0; 4]),
                    (builtin::SAMPLE_POSITION, [0.5f32.to_bits(); 4]),
                    (builtin::SAMPLE_MASK, [1, 0, 0, 0]),
                    (builtin::PRIMITIVE_ID, [any(26, 4096); 4]),
                    (builtin::LAYER, [any(27, 6); 4]),
                    (builtin::VIEWPORT_INDEX, [0; 4]),
                    (builtin::HELPER_INVOCATION, [0; 4]),
                    (builtin::BARY_COORD_KHR, bary),
                    (builtin::BARY_COORD_NO_PERSP_KHR, bary),
                ]);
            }
            exec_model::MESH_EXT => {
                built_ins.insert(builtin::DRAW_INDEX, [any(14, 64); 4]);
            }
            _ => {}
        }
        Input { lane, built_ins }
    }
}

impl World for MadeUp {
    fn push(&mut self, byte: u32) -> u32 {
        self.dword(("push", byte))
    }

    fn input(&mut self, name: Name, path: &[u32], num: Num, at: At) -> u64 {
        let point = match at {
            At::Itself => (0, 0, 0),
            At::Centroid => (1, 0, 0),
            At::Sample(s) => (2, s, 0),
            At::Offset(x, y) => (3, x, y),
        };
        self.number(("input", name, path, point), num)
    }

    fn load(&mut self, access: &Access, at: Place, out: &mut [u8]) {
        self.ran.insert(access.inst);
        for (i, to) in (0..).zip(out) {
            *to = self.byte(match at {
                Place::View { view, byte } => Place::View { view, byte: byte + i },
                Place::Address(at) => Place::Address(at.wrapping_add(i)),
            });
        }
    }

    fn store(&mut self, access: &Access, at: Place, bytes: &[u8]) {
        self.ran.insert(access.inst);
        for (i, &byte) in (0..).zip(bytes) {
            self.stored.insert(
                match at {
                    Place::View { view, byte } => Place::View { view, byte: byte + i },
                    Place::Address(at) => Place::Address(at.wrapping_add(i)),
                },
                byte,
            );
        }
    }

    fn atomic(&mut self, access: &Access, at: Place, atomic: &Atomic) -> u64 {
        let mut old = [0; 8];
        let size = atomic.num.bits() as usize / 8;
        self.load(access, at, &mut old[..size]);
        let old = u64::from_le_bytes(old);
        self.store(access, at, &atomic.apply(old).to_le_bytes()[..size]);
        old
    }

    fn size(&mut self, access: &Access, view: View) -> u64 {
        self.ran.insert(access.inst);
        match self.roll(("size", view)) {
            r if r & 7 == 0 => 0,
            r => (r >> 32 & 0xffff) + 4,
        }
    }

    fn image(&mut self, access: &Access, image: &Image, num: Num) -> [u64; 4] {
        self.ran.insert(access.inst);
        let key = (access.op, image.view, &image.coordinates, image.reference, image.component, &image.operands);
        [0, 1, 2, 3].map(|part: u32| match access.op {
            op::IMAGE_QUERY_LEVELS => 1 + self.roll(("levels", image.view)) % 12,
            op::IMAGE_QUERY_SAMPLES => 1,
            op::IMAGE_QUERY_SIZE | op::IMAGE_QUERY_SIZE_LOD => 1 + self.roll(("extent", image.view, part)) % 2048,
            _ => self.number((&key, part), num),
        })
    }

    fn image_atomic(&mut self, access: &Access, image: &Image, atomic: &Atomic) -> u64 {
        self.ran.insert(access.inst);
        let key = (image.view, image.coordinates.clone());
        let old = self.texels.get(&key).copied().unwrap_or_else(|| self.number(("texel", &key), atomic.num));
        self.texels.insert(key, atomic.apply(old));
        old
    }

    fn export(&mut self, _: Name, _: &[u32], _: Num, _: u64) {
        self.exports += 1;
    }

    fn mesh_outputs(&mut self, _: u32, _: u32) {}

    fn discard(&mut self) {}
}
