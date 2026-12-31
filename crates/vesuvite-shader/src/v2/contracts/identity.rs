use super::super::ir::{ValueId, Width};
use super::{
    BarrierTrace, CompilerProvenance, ComputeLimits, Convergence, EmittedLayout, EntryFp32Mode,
    DepthPlan, Execution, FloatContract, HEADER_SCHEMA, LoopPolicy, POLICY_REVISION, PassValues, Phase, Remap,
    SpirvEmitter, SpirvProfile, TargetCaps, TargetEnv,
    V2Error, V2Options, VerifiedProvenance, WaveModel, WavePlan, refuse,
};
use crate::HwStage;
use vesuvite_gpu_abi::{driver_floats::DriverFloats, interface, pick_report};
use vesuvite_gpu_abi::push_plan::StagePlan;

#[derive(Debug)]
pub struct Semantic {
    pub name: String,
    pub index: u32,
    pub kind: u8,
    pub comp: u8,
    pub row: u32,
    pub col: u8,
    pub cols: u8,
    pub location: u32,
    pub component: u8,
    pub per_primitive: bool,
    pub var_id: u32,
}

#[derive(Debug)]
pub struct Sampler {
    pub filter: u32,
    pub address: [u32; 3],
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison: u32,
    pub border: u32,
    pub min_lod: f32,
    pub max_lod: f32,
}

#[derive(Debug, Default)]
pub struct Reflection {
    pub workgroup_size: Option<[u32; 3]>,
    pub required_subgroup_size: Option<u32>,
    pub mesh: Option<(u32, u32, u8)>,
    pub capabilities: u64,
    pub samplers: Vec<[u32; 4]>,
    pub static_samplers: Vec<Sampler>,
    pub half_views: Vec<(u8, u32)>,
    pub half_accesses: u32,
    pub lds_meetings: [u32; 2],
    pub constant_reads: Vec<(u8, u32, u32, u32)>,
    pub inputs: Vec<Semantic>,
    pub outputs: Vec<Semantic>,
    pub primitive_outputs: Vec<Semantic>,
    /// Whether killed pixel lanes stay live for quad ops; `None` outside PS.
    pub ps_quads: Option<bool>,
    pub helper_lanes: bool,
    /// What the host pushes for this stage; set in every sealed module.
    pub push_plan: Option<StagePlan>,
}

/// A translator-inserted loop iteration cap at a guest offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LoopCap {
    pub offset: u32,
    pub limit: u32,
}

#[derive(Debug)]
pub struct Encoded {
    pub paired_effects: Vec<super::super::schedule::EffectBinding>,
    pub stage: HwStage,
    pub words: Vec<u32>,
    pub entry_point: &'static str,
    pub wave: WaveModel,
    pub reflection: Reflection,
    /// One entry per emitted cap guard, at its loop's guest offset; counted loops and `limit == 0` emit none.
    pub loop_caps: Vec<LoopCap>,
    /// What `opt::post::pass_values` had to leave to the driver: guest offset and reason. For the gate; no word depends on it.
    pub uniform_left: Vec<(usize, &'static str)>,
    pub layout: EmittedLayout,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TranslationIdentity {
    pub compiler: CompilerProvenance,
    pub entry_point: &'static str,
    pub options: V2Options,
    pub execution: Execution,
}

/// The host half of a cache identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HostKey {
    pub device_uuid: [u8; 16],
    pub pipeline_cache_uuid: [u8; 16],
    pub vendor_id: u32,
    pub driver_id: u32,
    pub driver_version: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CacheIdentity {
    pub translation: TranslationIdentity,
    pub device_uuid: [u8; 16],
    pub pipeline_cache_uuid: [u8; 16],
    pub vendor_id: u32,
    pub driver_id: u32,
    pub driver_version: u32,
    pub policy_revision: u32,
    pub build_digest: [u8; 32],
    pub input_digest: [u8; 32],
}

#[derive(Debug)]
pub struct Translation<T> {
    identity: TranslationIdentity,
    loop_caps: Vec<LoopCap>,
    uniform_left: Vec<(usize, &'static str)>,
    verified_provenance: VerifiedProvenance,
    payload: T,
}

pub type V2Output = Translation<Encoded>;

impl<T> Translation<T> {
    pub fn identity(&self) -> &TranslationIdentity {
        &self.identity
    }
    pub fn view(&self) -> &T {
        &self.payload
    }
    /// The float contract this translation was emitted under.
    pub fn float_contract(&self) -> FloatContract {
        self.identity.options.float
    }
    /// Whether set-0 SSBO loads were emitted for a `robustBufferAccess2` host (D3).
    pub fn robust_ssbo_loads(&self) -> bool {
        self.identity.options.robust_ssbo_loads
    }
    /// Exact emitted loop-cap provenance, one entry per cap guard in the module.
    pub fn loop_caps(&self) -> &[LoopCap] {
        &self.loop_caps
    }
    /// Mesh values left to NVIDIA's compiler, which may lose them: guest offset and reason.
    pub fn uniform_left(&self) -> &[(usize, &'static str)] {
        &self.uniform_left
    }
    pub fn verified_provenance(&self) -> &VerifiedProvenance {
        &self.verified_provenance
    }
    pub(crate) fn project<U>(self, f: impl FnOnce(T) -> U) -> Translation<U> {
        Translation {
            identity: self.identity,
            loop_caps: self.loop_caps,
            uniform_left: self.uniform_left,
            verified_provenance: self.verified_provenance,
            payload: f(self.payload),
        }
    }
    pub(crate) fn into_parts_with_provenance(
        self,
    ) -> (TranslationIdentity, Vec<LoopCap>, Vec<(usize, &'static str)>, VerifiedProvenance, T) {
        (self.identity, self.loop_caps, self.uniform_left, self.verified_provenance, self.payload)
    }
    pub fn cache_identity(
        &self,
        host: HostKey,
        build_digest: [u8; 32],
        input_digest: [u8; 32],
    ) -> CacheIdentity {
        CacheIdentity {
            translation: self.identity.clone(),
            device_uuid: host.device_uuid,
            pipeline_cache_uuid: host.pipeline_cache_uuid,
            vendor_id: host.vendor_id,
            driver_id: host.driver_id,
            driver_version: host.driver_version,
            policy_revision: POLICY_REVISION,
            build_digest,
            input_digest,
        }
    }
}

/// Whether `WavePlan::emit_with` runs spirv-val on the module it mints; the module is identical either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Validation {
    /// Run spirv-val; an unavailable validator refuses.
    Required,
    /// Mint without spirv-val, which never needs a validator.
    Skip,
}

impl Validation {
    /// The production choice: `Required` under test or the `diagnostics` feature, else per `VSV_VALIDATE_SPIRV`.
    pub fn production() -> Self {
        if cfg!(any(test, feature = "diagnostics")) {
            return Self::Required;
        }
        Self::from_switch(std::env::var_os("VSV_VALIDATE_SPIRV").as_deref())
    }

    pub(in crate::v2) fn from_switch(value: Option<&std::ffi::OsStr>) -> Self {
        if value.is_some_and(|v| v == "1") { Self::Required } else { Self::Skip }
    }

    /// Admits a module this policy serves, as `emit_with` does a fresh one: `Required` refuses a rejected module and a missing validator.
    pub fn admit(self, words: &[u32], target_env: TargetEnv) -> Result<(), String> {
        match self {
            Self::Skip => Ok(()),
            Self::Required => run_spirv_val(words, target_env).unwrap_or_else(|| Err("spirv validator unavailable".to_owned())),
        }
    }
}

/// `None` when no validator is available for `target_env`.
fn run_spirv_val(words: &[u32], target_env: TargetEnv) -> Option<Result<(), String>> {
    crate::spirv_val::is_available_for(target_env.as_str()).then(|| crate::spirv_val::validate_words(words, target_env.as_str()))
}

impl WavePlan {
    /// A V2 translation, spirv-val included: encode, check, validate, then mint identity.
    pub fn emit(&self, emitter: &impl SpirvEmitter) -> Result<V2Output, V2Error> {
        self.emit_with(emitter, Validation::Required)
    }

    /// The only constructor of a V2 translation: encode, check, validate when `Required`, then mint identity.
    pub fn emit_with(&self, emitter: &impl SpirvEmitter, validation: Validation) -> Result<V2Output, V2Error> {
        match validation {
            Validation::Required => self.emit_validated(emitter, run_spirv_val),
            Validation::Skip => {
                let payload = emitter.encode(self)?;
                self.check_emission(&payload)?;
                Ok(self.mint(payload))
            }
        }
    }

    /// `validate` returns `None` when no validator is available for the target, which refuses.
    pub(in crate::v2) fn emit_validated(
        &self,
        emitter: &impl SpirvEmitter,
        validate: impl FnOnce(&[u32], TargetEnv) -> Option<Result<(), String>>,
    ) -> Result<V2Output, V2Error> {
        let payload = emitter.encode(self)?;
        self.check_emission(&payload)?;
        match validate(&payload.words, self.options().target.target_env) {
            None => return Err(refuse(Phase::Validate, "spirv validator unavailable")),
            Some(Err(_message)) => {
                #[cfg(feature = "diagnostics")]
                return Err(V2Error::Validation(_message));
                #[cfg(not(feature = "diagnostics"))]
                return Err(refuse(Phase::Validate, "spirv-val rejected module"));
            }
            Some(Ok(())) => {}
        }
        Ok(self.mint(payload))
    }

    fn mint(&self, payload: Encoded) -> V2Output {
        let loop_caps = payload.loop_caps.clone();
        let uniform_left = payload.uniform_left.clone();
        let verified_provenance = self.verified_provenance_for(&payload);
        Translation {
            identity: TranslationIdentity {
                compiler: CompilerProvenance::V2,
                entry_point: payload.entry_point,
                options: self.options(),
                execution: self.execution().clone(),
            },
            loop_caps,
            uniform_left,
            verified_provenance,
            payload,
        }
    }
}

const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn width_byte(w: Width) -> u8 {
    w.lanes() as u8
}

fn width_of(b: u8) -> Option<Width> {
    Width::from_lanes(u32::from(b))
}

fn model_byte(m: WaveModel) -> u8 {
    match m {
        WaveModel::Native(w) => width_byte(w),
        WaveModel::WidthIndependent => 1,
        WaveModel::IndependentHalves => 2,
        WaveModel::LanePairs => 3,
        WaveModel::SplitExchange => 4,
        WaveModel::LowHalfLaunched => 5,
        WaveModel::Threads => 6,
    }
}

fn model_of(b: u8) -> Option<WaveModel> {
    Some(match b {
        1 => WaveModel::WidthIndependent,
        2 => WaveModel::IndependentHalves,
        3 => WaveModel::LanePairs,
        4 => WaveModel::SplitExchange,
        5 => WaveModel::LowHalfLaunched,
        6 => WaveModel::Threads,
        b => WaveModel::Native(width_of(b)?),
    })
}

fn convergence_byte(c: Convergence) -> u8 {
    match c {
        Convergence::Independent => 0,
        Convergence::Maximal => 1,
        Convergence::SubgroupUniform => 2,
    }
}

fn convergence_of(b: u8) -> Option<Convergence> {
    Some(match b {
        0 => Convergence::Independent,
        1 => Convergence::Maximal,
        2 => Convergence::SubgroupUniform,
        _ => return None,
    })
}

fn fp32_byte(m: EntryFp32Mode) -> u8 {
    match m {
        EntryFp32Mode::Unconstrained => 0,
        EntryFp32Mode::FlushToZero => 1,
        EntryFp32Mode::Preserve => 2,
    }
}

fn fp32_of(b: u8) -> Option<EntryFp32Mode> {
    Some(match b {
        0 => EntryFp32Mode::Unconstrained,
        1 => EntryFp32Mode::FlushToZero,
        2 => EntryFp32Mode::Preserve,
        _ => return None,
    })
}

struct Reader<'a>(&'a [u8]);

/// Before what the records interface has of a header.
const RECORDS: u8 = 1;

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }
    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take(N)?.try_into().ok()
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn flag(&mut self) -> Option<bool> {
        match self.u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.array()?))
    }
    /// The digest of the interface's numbers is only skipped here: `decode_prefix` compares it with the rest of the header.
    fn interface(&mut self) -> Option<(u32, bool)> {
        if self.u8()? != RECORDS {
            return None;
        }
        let k_high = self.u32()?;
        self.array::<32>()?;
        let check_picks = self.flag()?;
        if check_picks {
            self.array::<32>()?;
        }
        Some((k_high, check_picks))
    }
    fn dims(&mut self) -> Option<Option<[u32; 3]>> {
        Some(if self.flag()? {
            Some([self.u32()?, self.u32()?, self.u32()?])
        } else {
            None
        })
    }
}

impl CacheIdentity {
    /// Shared, versioned prefix for shader records, alias keys and build digests.
    pub fn header(&self) -> Vec<u8> {
        self.header_of(&interface::compiled_numbers())
    }

    /// [`Self::header`] of a compiler whose interface has these `numbers`.
    pub(in crate::v2) fn header_of(&self, numbers: &[u32]) -> Vec<u8> {
        let mut out = b"SSA2".to_vec();
        out.push(HEADER_SCHEMA);
        let identity = &self.translation;
        out.extend((identity.entry_point.len() as u64).to_le_bytes());
        out.extend(identity.entry_point.as_bytes());
        let o = identity.options;
        let t = o.target;
        let e = &identity.execution;
        out.extend([
            identity.compiler.tag(),
            t.profile.bits(),
            t.target_env.tag(),
            width_byte(t.default_width),
            t.subgroup_uniform_cf as u8,
            t.compute_derivative_group_quads as u8,
            t.compute_derivative_group_linear as u8,
            o.disable_opt as u8,
            o.quad_mask as u8,
            o.pair_lanes as u8,
            o.dual_src_blend as u8,
            o.float.tag(),
            o.robust_ssbo_loads as u8,
            t.zero_init_workgroup_memory as u8,
            t.host_isa_rdna2_aco as u8,
            t.float_controls_32_only as u8,
            t.shared_layout as u8,
            o.driver_floats.bits(),
            u8::from(o.pass_values == PassValues::Joined),
            e.stage as u8,
            width_byte(e.guest),
            width_byte(e.effective),
            e.pinned.map_or(0, width_byte),
            model_byte(e.model),
            convergence_byte(e.convergence),
            e.maximal as u8,
            e.quad_derivatives as u8,
            fp32_byte(e.fp32_mode),
            e.depth.tag(),
        ]);
        out.extend(t.pin32_stages.to_le_bytes());
        out.extend(t.pin64_stages.to_le_bytes());
        out.push(t.compute.full_subgroups as u8);
        out.extend(t.compute.shared_bytes.to_le_bytes());
        out.extend(t.compute.max_compute_wg_x.to_le_bytes());
        out.extend(t.compute.max_compute_invocations.to_le_bytes());
        out.push(t.compute.mesh_full_subgroups as u8);
        out.extend(t.compute.mesh_shared_bytes.to_le_bytes());
        out.extend(t.compute.max_mesh_wg_x.to_le_bytes());
        out.extend(t.compute.max_mesh_invocations.to_le_bytes());
        out.extend(o.loops.limit.to_le_bytes());
        out.push(o.loops.report_slot.is_some() as u8);
        out.extend(o.loops.report_slot.unwrap_or(0).to_le_bytes());
        out.push(RECORDS);
        out.extend(o.k_high.to_le_bytes());
        out.extend(interface::digest(numbers));
        out.push(o.check_picks as u8);
        if o.check_picks {
            out.extend(interface::digest(&pick_report::NUMBERS));
        }
        for dims in [e.logical, e.physical] {
            out.push(dims.is_some() as u8);
            for d in dims.into_iter().flatten() {
                out.extend(d.to_le_bytes());
            }
        }
        match e.remap {
            Remap::Identity => out.push(0),
            Remap::IndependentHalves => out.push(1),
            Remap::PairBy32 => out.push(2),
            Remap::SplitScratch { bytes } => {
                out.push(3);
                out.extend(bytes.to_le_bytes());
            }
        }
        out.extend((e.barriers.0.len() as u64).to_le_bytes());
        for id in &e.barriers.0 {
            out.extend(id.0.to_le_bytes());
        }
        out.extend(self.device_uuid);
        out.extend(self.pipeline_cache_uuid);
        out.extend(self.vendor_id.to_le_bytes());
        out.extend(self.driver_id.to_le_bytes());
        out.extend(self.driver_version.to_le_bytes());
        out.extend(self.policy_revision.to_le_bytes());
        out.extend(self.build_digest);
        out.extend(self.input_digest);
        out
    }

    /// Exact inverse of `header()`: the whole input must be one header.
    pub fn decode(header: &[u8]) -> Option<Self> {
        match Self::decode_prefix(header)? {
            (identity, used) if used == header.len() => Some(identity),
            _ => None,
        }
    }

    /// Decode the header that starts `record`, returning it and its length in bytes.
    pub fn decode_prefix(record: &[u8]) -> Option<(Self, usize)> {
        let mut r = Reader(record);
        if r.take(4)? != b"SSA2" || r.u8()? != HEADER_SCHEMA {
            return None;
        }
        let len = usize::try_from(r.u64()?).ok()?;
        let name = r.take(len)?;
        let entry_point = *super::super::ENTRY_POINTS.iter().find(|e| e.as_bytes() == name)?;
        let compiler = CompilerProvenance::from_tag(r.u8()?)?;
        let profile = SpirvProfile::from_bits(r.u8()?)?;
        let target_env = TargetEnv::from_tag(r.u8()?)?;
        let default_width = width_of(r.u8()?)?;
        let subgroup_uniform_cf = r.flag()?;
        let compute_derivative_group_quads = r.flag()?;
        let compute_derivative_group_linear = r.flag()?;
        let disable_opt = r.flag()?;
        let quad_mask = r.flag()?;
        let pair_lanes = r.flag()?;
        let dual_src_blend = r.flag()?;
        let float = FloatContract::from_tag(r.u8()?)?;
        let robust_ssbo_loads = r.flag()?;
        let zero_init_workgroup_memory = r.flag()?;
        let host_isa_rdna2_aco = r.flag()?;
        let float_controls_32_only = r.flag()?;
        let shared_layout = r.flag()?;
        let driver_floats = DriverFloats::from_bits(r.u8()?)?;
        let pass_values = if r.flag()? { PassValues::Joined } else { PassValues::PerLane };
        let stage = *STAGES.get(usize::from(r.u8()?))?;
        let guest = width_of(r.u8()?)?;
        let effective = width_of(r.u8()?)?;
        let pinned = match r.u8()? {
            0 => None,
            b => Some(width_of(b)?),
        };
        let model = model_of(r.u8()?)?;
        let convergence = convergence_of(r.u8()?)?;
        let maximal = r.flag()?;
        let quad_derivatives = r.flag()?;
        let fp32_mode = fp32_of(r.u8()?)?;
        let depth = DepthPlan::from_tag(r.u8()?)?;
        let pin32_stages = r.u32()?;
        let pin64_stages = r.u32()?;
        let compute = ComputeLimits {
            full_subgroups: r.flag()?,
            shared_bytes: r.u32()?,
            max_compute_wg_x: r.u32()?,
            max_compute_invocations: r.u32()?,
            mesh_full_subgroups: r.flag()?,
            mesh_shared_bytes: r.u32()?,
            max_mesh_wg_x: r.u32()?,
            max_mesh_invocations: r.u32()?,
        };
        let loop_limit = r.u32()?;
        let report_slot = match (r.flag()?, r.u32()?) {
            (false, 0) => None,
            (true, slot) => Some(slot),
            (false, _) => return None,
        };
        let (k_high, check_picks) = r.interface()?;
        let logical = r.dims()?;
        let physical = r.dims()?;
        let remap = match r.u8()? {
            0 => Remap::Identity,
            1 => Remap::IndependentHalves,
            2 => Remap::PairBy32,
            3 => Remap::SplitScratch { bytes: r.u32()? },
            _ => return None,
        };
        let count = usize::try_from(r.u64()?).ok()?;
        if count > r.0.len() / 4 {
            return None;
        }
        let mut barriers = Vec::with_capacity(count);
        for _ in 0..count {
            barriers.push(ValueId(r.u32()?));
        }
        let identity = Self {
            translation: TranslationIdentity {
                compiler,
                entry_point,
                options: V2Options {
                    target: TargetCaps {
                        default_width,
                        pin32_stages,
                        pin64_stages,
                        profile,
                        subgroup_uniform_cf,
                        compute_derivative_group_quads,
                        compute_derivative_group_linear,
                        target_env,
                        compute,
                        zero_init_workgroup_memory,
                        host_isa_rdna2_aco,
                        float_controls_32_only,
                        shared_layout,
                    },
                    disable_opt,
                    quad_mask,
                    pair_lanes,
                    dual_src_blend,
                    loops: LoopPolicy {
                        limit: loop_limit,
                        report_slot,
                    },
                    float,
                    driver_floats,
                    robust_ssbo_loads,
                    k_high,
                    check_picks,
                    pass_values,
                },
                execution: Execution {
                    stage,
                    guest,
                    effective,
                    pinned,
                    model,
                    logical,
                    physical,
                    remap,
                    barriers: BarrierTrace(barriers),
                    convergence,
                    maximal,
                    quad_derivatives,
                    fp32_mode,
                    depth,
                },
            },
            device_uuid: r.array()?,
            pipeline_cache_uuid: r.array()?,
            vendor_id: r.u32()?,
            driver_id: r.u32()?,
            driver_version: r.u32()?,
            policy_revision: r.u32()?,
            build_digest: r.array()?,
            input_digest: r.array()?,
        };
        let used = record.len() - r.0.len();
        (identity.header() == record[..used]).then_some((identity, used))
    }

    pub fn reopen<'a>(&self, record: &'a [u8]) -> Option<&'a [u8]> {
        record.strip_prefix(self.header().as_slice())
    }
}
