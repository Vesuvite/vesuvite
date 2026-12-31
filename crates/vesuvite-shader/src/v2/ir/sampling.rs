use super::{DescriptorArm, HandleKey, HostOp, ImageDim, ImageShape, Module, Op, ResourceProvenance, Scalar, Ty, ValueId};

const SAMPLER_LOD_ONE: f32 = 256.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MipFilter {
    None,
    Point,
    Linear,
}

/// The `SQ_IMG_SAMP_WORD` fields that pick a mip level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerLod {
    pub mip: MipFilter,
    pub min: f32,
    pub max: f32,
    pub bias: f32,
}

impl SamplerLod {
    pub fn of(words: [u32; 4]) -> Self {
        let bits = |word: u32, at: u32, n: u32| word >> at & ((1 << n) - 1);
        let lod = |v: u32| v as f32 / SAMPLER_LOD_ONE;
        let mip = match bits(words[2], 26, 2) {
            0 => MipFilter::None,
            2 => MipFilter::Linear,
            _ => MipFilter::Point,
        };
        let (min, max) = match mip {
            MipFilter::None => (0.0, 0.0),
            _ => (lod(bits(words[1], 0, 12)), lod(bits(words[1], 12, 12))),
        };
        Self { mip, min, max, bias: ((bits(words[2], 0, 14) << 18) as i32 >> 18) as f32 / SAMPLER_LOD_ONE }
    }
}

/// Whether the hardware rounds this sampler's texel coordinates to 1/256: `TRUNC_COORD` clear, normalized, XY mag and min point.
pub fn rounds_point_coords(words: [u32; 4]) -> bool {
    const FORCE_UNNORMALIZED: u32 = 1 << 15;
    const TRUNC_COORD: u32 = 1 << 27;
    const XY_FILTERS: u32 = 0xf << 20;
    words[0] & (TRUNC_COORD | FORCE_UNNORMALIZED) == 0 && words[2] & XY_FILTERS == 0
}

impl ImageShape {
    /// Components of `HostOp::ImageExtent` that are texel extents rather than the layer count.
    pub const fn extents(self) -> u8 {
        match self.dim {
            ImageDim::D1 => 1,
            ImageDim::D2 | ImageDim::Cube => 2,
            ImageDim::D3 => 3,
        }
    }

    pub const fn extent_ty(self) -> Ty {
        match self.extents() + self.arrayed as u8 {
            1 => Ty::U32,
            n => Ty::V(Scalar::U32, n),
        }
    }
}

impl Module {
    /// The shape of sampled, single-sample image handle `v`: what `ImageExtent` and `ImageLevels` may query.
    pub(in crate::v2) fn sampled_mip_image(&self, v: ValueId) -> Option<ImageShape> {
        match self.values.get(v.index())?.op {
            Op::Host(HostOp::BindHandle {
                key: HandleKey::Image { dim, arrayed, msaa: false, storage: false, .. },
                ..
            }) => Some(ImageShape { dim, arrayed, msaa: false }),
            _ => None,
        }
    }

    /// The one immediate S# that sampler `v` resolves to through selects and descriptor phis.
    pub(in crate::v2) fn immediate_sampler_words(&self, v: ValueId) -> Option<[u32; 4]> {
        let mut words = None;
        let mut seen = vec![v];
        let mut work = vec![v];
        while let Some(d) = work.pop() {
            match &self.values[d.index()].op {
                Op::Descriptor(ResourceProvenance::ImmediateSampler(w)) => {
                    if words.replace(*w).is_some_and(|old| old != *w) {
                        return None;
                    }
                }
                Op::DescriptorPhi(arms) => {
                    for (_, a) in arms {
                        match a {
                            DescriptorArm::Bound(b) if !seen.contains(b) => {
                                seen.push(*b);
                                work.push(*b);
                            }
                            DescriptorArm::Bound(_) | DescriptorArm::Dead(_) => {}
                            DescriptorArm::Pending(_) => return None,
                        }
                    }
                }
                Op::Select { yes, no, .. } => {
                    for b in [*yes, *no] {
                        if !seen.contains(&b) {
                            seen.push(b);
                            work.push(b);
                        }
                    }
                }
                _ => return None,
            }
        }
        words
    }
}
