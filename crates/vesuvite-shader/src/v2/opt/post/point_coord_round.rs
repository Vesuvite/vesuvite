//! Point samples through a `TRUNC_COORD = 0` literal S#: RDNA2 rounds `u * W` to 1/256 texel, host point samplers truncate it.
//! Moving `u` up by half such a step makes the host's `floor(u' * W)` the hardware's `floor(round(u * W * 256) / 256)`.
//! Not covered: heap samplers (S# unknown here), and cube views, whose sites are logged (9 of 3,961 in a 4,000-shader corpus sample).
#[cfg(test)]
mod tests;

use super::{PostCtx, alloc_value, owner};
use crate::v2::contracts::{Phase, V2Error, refuse_in_pass};
use crate::v2::host::{HostLivenessOpts, HostModule, HostRemap, SliceOwner};
use crate::v2::ir::{
    Address, Args, CvtOp, FpHelperKind, FpMode, FpOp, FxMap, HostOp, ImageDim, ImageOp, ImageShape, IntOp, IntRound, LodMode,
    MemAccess, MemOp, MipFilter, NanPolicy, Op, Precision, Rounding, SamplerLod, Scale, Ty, Value, ValueId,
    rounds_point_coords,
};
use crate::v2::pass::PassSpec;

pub(in crate::v2) const SPEC: PassSpec = PassSpec::required("post::point_coord_round", Phase::Wave);

/// Half of the 1/256 texel the hardware rounds to.
const HALF_STEP: f32 = 1.0 / 512.0;

/// `fp_lower` already ran, so the pass emits only canonical float ops.
const F32_MODE: FpMode = FpMode {
    precision: Precision::Single,
    rounding: Rounding::NearestEven,
    nan: NanPolicy::PreservePayload,
    flush_input: false,
    flush_output: false,
    absolute: [false; 3],
    negate: [false; 3],
    negate_hi: [false; 3],
    scale: Scale::One,
    clamp: false,
    legacy: false,
    ieee: true,
    dx10_clamp: true,
};

/// The view level whose extents scale the shift; a finer one than the hardware reads only shifts less, never too far.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Level {
    /// Clamped to the view's last level.
    Fixed(u32),
    /// The mip an explicit `lod` selects, within `[min, max]` and the view.
    Of { lod: ValueId, nearest: bool, bias: u32, min: u32, max: u32 },
}

struct Site {
    id: ValueId,
    image: ValueId,
    shape: ImageShape,
    level: Level,
}

enum Verdict {
    Untouched,
    Rewrite(Site),
    Unsupported(&'static str),
}

pub(in crate::v2) fn run(host: &mut HostModule, ctx: &PostCtx<'_>) -> Result<HostRemap, V2Error> {
    if !host.lowering_meta.desc_lowered || !host.lowering_meta.fp.canonicalized {
        return Err(refuse_in_pass(Phase::Wave, SPEC.name, "point coordinate rounding needs lowered descriptors and floats"));
    }
    let old_values = host.module.values.len();
    let blocks = host.module.blocks.len();
    let native_half = ctx.options.is_some_and(|o| o.target.profile.native_half());
    let mut live: Option<Vec<bool>> = None;
    for bi in 0..blocks {
        let mut sites = Vec::new();
        for (at, &id) in host.module.blocks[bi].instructions.iter().enumerate() {
            match classify(host, id) {
                Verdict::Untouched => {}
                Verdict::Rewrite(site) => sites.push((at, site)),
                Verdict::Unsupported(reason) => {
                    let live = live.get_or_insert_with(|| host.entry_liveness(HostLivenessOpts::LOWER_DESC, None));
                    if live[id.index()] {
                        let offset = host.module.values[id.index()].offset;
                        tracing::warn!(stage = ?host.module.stage, offset, reason, "point sample keeps host coordinate truncation");
                    }
                }
            }
        }
        if !sites.is_empty() {
            rewrite_block(host, bi, sites, native_half);
        }
    }
    Ok(HostRemap::grown(old_values, host.module.values.len(), blocks, blocks))
}

fn classify(host: &HostModule, id: ValueId) -> Verdict {
    let m = &host.module;
    let Op::Mem(a) = &m.values[id.index()].op else { return Verdict::Untouched };
    // Mesa clears TRUNC_COORD for GFX10 gathers, so hardware and host already agree on `Gather4`.
    let MemOp::Image(ImageOp::Sample { lod: mode, clamp, .. }) = a.op else { return Verdict::Untouched };
    let Some(words) = a.sampler.and_then(|s| m.immediate_sampler_words(s)) else { return Verdict::Untouched };
    if a.flags.unorm || !rounds_point_coords(words) {
        return Verdict::Untouched;
    }
    let Some(image) = a.descriptor else { return Verdict::Unsupported("sample without a descriptor") };
    let Some(shape) = m.sampled_mip_image(image) else {
        return Verdict::Unsupported("descriptor is not a sampled image handle");
    };
    // A shifted `(s, t)` can cross the face edge, and the host then samples the neighbouring face.
    if shape.dim == ImageDim::Cube {
        return Verdict::Unsupported("cube face coordinates");
    }
    let Address::Image { coords, lod, .. } = &a.address else {
        return Verdict::Unsupported("sample without image coordinates");
    };
    if coords.len() != usize::from(shape.extents()) + usize::from(shape.arrayed) {
        return Verdict::Unsupported("coordinate count");
    }
    let scalar = |v: ValueId| matches!(m.values[v.index()].ty, Ty::F32 | Ty::U32 | Ty::F16);
    if !coords.iter().chain(lod).all(|&v| scalar(v)) {
        return Verdict::Unsupported("coordinate type");
    }
    Verdict::Rewrite(Site { id, image, shape, level: level_of(host, a, mode, clamp, SamplerLod::of(words)) })
}

fn level_of(host: &HostModule, a: &MemAccess, mode: LodMode, clamp: bool, s: SamplerLod) -> Level {
    let nearest = s.mip != MipFilter::Linear;
    // A linear mip filter reads two levels: scale by the finer one.
    let pick = |lod: f32| if nearest { (lod + 0.5) as u32 } else { lod as u32 };
    if s.mip == MipFilter::None {
        return Level::Fixed(0);
    }
    let fixed = |lod: f32| Level::Fixed(pick((lod + s.bias).max(s.min).min(s.max)));
    let lod = match &a.address {
        Address::Image { lod: Some(l), .. } => Some(*l),
        _ => None,
    };
    match (mode, lod) {
        (LodMode::Zero, _) if !clamp => fixed(0.0),
        (LodMode::Lod, Some(l)) if !clamp => match const_f32(host, l) {
            Some(k) => fixed(k),
            None => Level::Of { lod: l, nearest, bias: s.bias.to_bits(), min: pick(s.min), max: pick(s.max) },
        },
        // The level is unknown until the derivatives are: `MIN_LOD` bounds it from below.
        _ => Level::Fixed(pick(s.min)),
    }
}

fn const_f32(host: &HostModule, mut v: ValueId) -> Option<f32> {
    for _ in 0..4 {
        match host.module.values[v.index()].op {
            Op::Bits(k) if host.module.values[v.index()].ty != Ty::F16 => return Some(f32::from_bits(k as u32)),
            Op::Bitcast(src) if host.module.values[v.index()].ty == Ty::F32 => v = src,
            _ => return None,
        }
    }
    None
}

fn rewrite_block(host: &mut HostModule, block: usize, sites: Vec<(usize, Site)>, native_half: bool) {
    let old = std::mem::take(&mut host.module.blocks[block].instructions);
    let mut cx = Rewriter {
        host,
        native_half,
        out: Vec::with_capacity(old.len() + 8 * sites.len()),
        consts: FxMap::default(),
        last_levels: FxMap::default(),
        shifts: FxMap::default(),
        coords: FxMap::default(),
        offset: 0,
    };
    let mut from = 0;
    for (at, site) in sites {
        cx.out.extend_from_slice(&old[from..at]);
        cx.rewrite(&site);
        from = at;
    }
    cx.out.extend_from_slice(&old[from..]);
    let out = cx.out;
    host.module.blocks[block].instructions = out;
}

/// Emits one block's shifts; equal `(image, level)` queries and equal shifted coordinates are shared.
struct Rewriter<'a> {
    host: &'a mut HostModule,
    native_half: bool,
    out: Vec<ValueId>,
    consts: FxMap<(Ty, u32), ValueId>,
    last_levels: FxMap<ValueId, ValueId>,
    shifts: FxMap<(ValueId, Level), Vec<ValueId>>,
    coords: FxMap<(ValueId, ValueId, SliceOwner), ValueId>,
    offset: usize,
}

impl Rewriter<'_> {
    fn emit(&mut self, ty: Ty, op: Op, own: SliceOwner) -> ValueId {
        let id = alloc_value(self.host, Value { offset: self.offset, ty, op, guard: None }, own);
        self.out.push(id);
        id
    }

    fn constant(&mut self, ty: Ty, bits: u32) -> ValueId {
        if let Some(&id) = self.consts.get(&(ty, bits)) {
            return id;
        }
        let id = self.emit(ty, Op::Bits(u64::from(bits)), SliceOwner::Shared);
        self.consts.insert((ty, bits), id);
        id
    }

    fn uint(&mut self, op: IntOp, a: ValueId, b: ValueId, own: SliceOwner) -> ValueId {
        self.emit(Ty::U32, Op::Int(op, Args::new(&[a, b])), own)
    }

    fn fp(&mut self, op: FpOp, args: &[ValueId], own: SliceOwner) -> ValueId {
        self.emit(Ty::F32, Op::Fp(op, Args::new(args), F32_MODE), own)
    }

    fn as_f32(&mut self, v: ValueId) -> ValueId {
        let own = owner(self.host, v);
        let op = match self.host.module.values[v.index()].ty {
            Ty::F32 => return v,
            Ty::F16 if self.native_half => Op::Cvt(CvtOp::Float, Args::new(&[v]), F32_MODE),
            Ty::F16 => Op::Host(HostOp::FpHelper { kind: FpHelperKind::HalfBitsToF32, args: Args::new(&[v]) }),
            _ => Op::Bitcast(v),
        };
        self.emit(Ty::F32, op, own)
    }

    /// `max(levels, 1) - 1`: a null view has no levels.
    fn last_level(&mut self, image: ValueId) -> ValueId {
        if let Some(&id) = self.last_levels.get(&image) {
            return id;
        }
        let own = owner(self.host, image);
        let one = self.constant(Ty::U32, 1);
        let levels = self.emit(Ty::U32, Op::Host(HostOp::ImageLevels { image }), own);
        let some = self.uint(IntOp::Max { signed: false }, levels, one, own);
        let id = self.uint(IntOp::Sub, some, one, own);
        self.last_levels.insert(image, id);
        id
    }

    fn level(&mut self, image: ValueId, level: Level) -> ValueId {
        let umin = IntOp::Min { signed: false };
        match level {
            Level::Fixed(0) => self.constant(Ty::U32, 0),
            Level::Fixed(k) => {
                let last = self.last_level(image);
                let k = self.constant(Ty::U32, k);
                self.uint(umin, last, k, owner(self.host, image))
            }
            Level::Of { lod, nearest, bias, min, max } => {
                let own = join(owner(self.host, image), owner(self.host, lod));
                let mut x = self.as_f32(lod);
                for add in [f32::from_bits(bias), if nearest { 0.5 } else { 0.0 }] {
                    if add != 0.0 {
                        let k = self.constant(Ty::F32, add.to_bits());
                        x = self.fp(FpOp::Add, &[x, k], own);
                    }
                }
                // Saturating: a negative or NaN LOD reads level 0.
                let to_int = CvtOp::ToInt { signed: false, round: IntRound::Trunc };
                let mut l = self.emit(Ty::U32, Op::Cvt(to_int, Args::new(&[x]), F32_MODE), own);
                if min != 0 {
                    let k = self.constant(Ty::U32, min);
                    l = self.uint(IntOp::Max { signed: false }, l, k, own);
                }
                let k = self.constant(Ty::U32, max);
                l = self.uint(umin, l, k, own);
                let last = self.last_level(image);
                self.uint(umin, l, last, own)
            }
        }
    }

    /// Per spatial axis, `HALF_STEP / max(extent, 1)`.
    fn shifts(&mut self, site: &Site) -> Vec<ValueId> {
        let key = (site.image, site.level);
        if let Some(s) = self.shifts.get(&key) {
            return s.clone();
        }
        let level = self.level(site.image, site.level);
        let own = join(owner(self.host, site.image), owner(self.host, level));
        let ty = site.shape.extent_ty();
        let size = self.emit(ty, Op::Host(HostOp::ImageExtent { image: site.image, level }), own);
        let one = self.constant(Ty::U32, 1);
        let half = self.constant(Ty::F32, HALF_STEP.to_bits());
        let mut out = Vec::with_capacity(usize::from(site.shape.extents()));
        for index in 0..site.shape.extents() {
            let extent = match ty {
                Ty::U32 => size,
                _ => self.emit(Ty::U32, Op::Extract { value: size, index }, own),
            };
            let extent = self.uint(IntOp::Max { signed: false }, extent, one, own);
            let from = CvtOp::FromInt { signed: false };
            let extent = self.emit(Ty::F32, Op::Cvt(from, Args::new(&[extent]), F32_MODE), own);
            let texel = self.fp(FpOp::Rcp, &[extent], own);
            out.push(self.fp(FpOp::Mul, &[texel, half], own));
        }
        self.shifts.insert(key, out.clone());
        out
    }

    fn rewrite(&mut self, site: &Site) {
        self.offset = self.host.module.values[site.id.index()].offset;
        let own = owner(self.host, site.id);
        let shifts = self.shifts(site);
        // Zipping against the spatial shifts leaves an array layer as it is.
        for (axis, &shift) in shifts.iter().enumerate() {
            let Op::Mem(a) = &self.host.module.values[site.id.index()].op else { unreachable!("classified as a sample") };
            let Address::Image { coords, .. } = &a.address else { unreachable!("classified as an image address") };
            let u = coords[axis];
            let moved = match self.coords.get(&(u, shift, own)) {
                Some(&v) => v,
                None => {
                    let x = self.as_f32(u);
                    let v = self.fp(FpOp::Add, &[x, shift], own);
                    self.coords.insert((u, shift, own), v);
                    v
                }
            };
            if let Op::Mem(a) = &mut self.host.module.values[site.id.index()].op
                && let Address::Image { coords, .. } = &mut a.address
            {
                coords[axis] = moved;
            }
        }
    }
}

fn join(a: SliceOwner, b: SliceOwner) -> SliceOwner {
    if a == SliceOwner::Shared { b } else { a }
}
