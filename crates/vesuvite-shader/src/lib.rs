//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.

// Two arms for one case, as a merge can leave them: the first one wins in silence.
#![deny(unreachable_patterns)]

pub mod bvh;
pub mod console_abi;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub mod emit_spirv;
pub mod faults;
pub mod gfx10;
pub mod native;
pub mod native_meta;
pub mod spirv_val;
pub mod v2;

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use native::{
    ComputeIo, ExportPatch, HwStage, MeshIo, NativeProgram, PsInput, ResourceType, RootParam,
    RootType, StageIo, Usage, UsedResource, VsInput, VsOutput, native_programs,
};
pub use vesuvite_gpu_abi::interface::ShaderInterface;
pub use native_meta::FssmDynamicHeapAccess;
pub use v2::contracts::{
    AccessProvenance, AccessTexel, CacheIdentity, CompilerProvenance, ComputeLimits,
    D3_OOB_SENTINEL_DWORD, D3_WINDOW_WORDS, DbShaderControl, DepthMode, DepthPlan, DepthUndeclared, DriverFloats, FloatContract, HEADER_SCHEMA, HostKey, LoopCap,
    LoopCapGuard, POLICY_REVISION, ProvenanceArm, SpirvProfile as V2Profile, TABLE_EMPTY_ROOT,
    TABLE_HEADER_LEN_MASK, TABLE_HEADER_TAG, TABLE_HEADER_TAG_MASK, TABLE_LEN_MASK, TargetEnv,
    Translation, TranslationIdentity, Validation, VerifiedProvenance,
};
pub use v2::pass::{PassEvent, PassKind, PassTiming};
pub use v2::root_params;

/// Fingerprint of the toolchain that built this crate (`build.rs`: rustc, target, profile, opt-level, debug).
pub const TOOLCHAIN: &str = env!("VSV_SHADER_TOOLCHAIN");

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}

include!(concat!(env!("OUT_DIR"), "/sources.rs"));

/// The text of every file that decides what the translator emits, by which translations kept on disk tell whether this translator made them (`vesuvite-gpu` `shader_cache`): a rebuild that changed no such file keeps them (the fork larp-amd, 4436f8f1).
///
/// `build/covered.rs` lists the crates of this workspace they come from. A file counts unless every `mod` declaration leading to it needs `cfg(test)`, so an edit to a test file keeps the cache.
pub fn sources() -> impl ExactSizeIterator<Item = &'static str> {
    SOURCES.iter().map(|&(_, text)| text)
}

/// BLAKE3 of `sources`, each with its name (`<crate>/src/<path>`).
#[doc(hidden)]
pub fn digest_of<'a>(sources: impl ExactSizeIterator<Item = (&'a str, &'a str)>) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(b"vesuvite-shader-sources/1");
    hash.update(&(sources.len() as u64).to_le_bytes());
    for part in sources.flat_map(|(name, text)| [name, text]) {
        hash.update(&(part.len() as u64).to_le_bytes());
        hash.update(part.as_bytes());
    }
    *hash.finalize().as_bytes()
}

/// [`digest_of`] this translator's own files.
pub fn source_digest() -> &'static [u8; 32] {
    static DIGEST: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    DIGEST.get_or_init(|| digest_of(SOURCES.iter().copied()))
}

/// The switches the translation of a shader reads (`VSV_...`): part of
/// what a kept translation was made with.
pub const SWITCHES: &[&str] = &["VSV_LOOP_REPORT", "VSV_SHADER_LOOP_LIMIT"];

/// The public `IoSemantic.kind` of a D3D signature system value (`D3D_NAME_*`); `None` where v1 refuses it.
pub const fn public_io_kind(d3d: u32) -> Option<u8> {
    Some(match d3d {
        0 => 0,
        1 => 3,
        2 => 6,
        3 => 7,
        4 => 4,
        5 => 5,
        6 => 1,
        7 => 10,
        8 => 2,
        9 => 13,
        10 => 12,
        64 => 16,
        65 => 17,
        66 => 14,
        67 => 19,
        68 => 18,
        69 => 20,
        70 => 15,
        23 => 28,
        25 => 30,
        _ => return None,
    })
}

/// The public `IoSemantic.comp` (5 u32, 4 i32, 9 f32) of a D3D component type under public `kind`.
pub const fn public_io_comp(kind: u8, d3d: u32) -> Option<u8> {
    match (kind, d3d) {
        (13, _) => Some(5),
        (_, 1 | 4) => Some(5),
        (_, 2 | 5) => Some(4),
        (_, 3 | 6) => Some(9),
        _ => None,
    }
}

impl From<v2::contracts::Semantic> for emit_spirv::IoSemantic {
    fn from(s: v2::contracts::Semantic) -> Self {
        let kind = public_io_kind(s.kind.into()).unwrap_or(u8::MAX);
        Self {
            name: s.name,
            index: s.index,
            kind,
            comp: public_io_comp(kind, s.comp.into()).unwrap_or(0),
            row: s.row,
            col: s.col,
            cols: s.cols,
            location: s.location,
            component: s.component,
            per_primitive: s.per_primitive,
            var_id: s.var_id,
        }
    }
}

/// Project a validated v2 output onto the public translation shape; the only V2 → public conversion.
pub fn project_v2(
    output: v2::contracts::V2Output,
) -> v2::contracts::Translation<emit_spirv::TranslatedSpirv> {
    use emit_spirv::{
        FormBase, IoSemantic, LocalWaves, PsQuads, SpirvCapabilities,
        SpirvForm, SpirvMeshInfo, SpirvShader, Substitution,
    };
    use v2::contracts::WaveModel;
    output.project(|output| {
        let r = output.reflection;
        // A thread module is a plain single-invocation program: none of the subgroup forms.
        let (local, lane_pairs, wave_wide) = match output.wave {
            WaveModel::IndependentHalves => (LocalWaves::Proven, false, false),
            WaveModel::LanePairs => (LocalWaves::Off, true, false),
            WaveModel::SplitExchange => (LocalWaves::Off, false, true),
            WaveModel::Native(_) | WaveModel::WidthIndependent | WaveModel::LowHalfLaunched | WaveModel::Threads => {
                (LocalWaves::Off, false, false)
            }
        };
        emit_spirv::TranslatedSpirv {
            shader: SpirvShader {
                stage: output.stage,
                spirv: output.words,
                entry_point: output.entry_point,
                workgroup_size: r.workgroup_size,
                required_subgroup_size: r.required_subgroup_size,
                samplers: r.samplers,
                half_views: r.half_views,
                half_accesses: r.half_accesses,
                lds_meetings: r.lds_meetings,
                constant_reads: r.constant_reads,
                mesh_info: r
                    .mesh
                    .map(|(max_vertices, max_primitives, topology)| SpirvMeshInfo {
                        max_vertices,
                        max_primitives,
                        topology,
                    }),
                capabilities: SpirvCapabilities(r.capabilities),
                user_data: Vec::new(),
                static_samplers: r
                    .static_samplers
                    .into_iter()
                    .map(|s| emit::StaticSampler {
                        filter: s.filter,
                        address: s.address,
                        mip_lod_bias: s.mip_lod_bias,
                        max_anisotropy: s.max_anisotropy,
                        comparison: s.comparison,
                        border: s.border,
                        min_lod: s.min_lod,
                        max_lod: s.max_lod,
                    })
                    .collect(),
                root_bindings: Vec::new(),
                input_semantics: r.inputs.into_iter().map(IoSemantic::from).collect(),
                output_semantics: r.outputs.into_iter().map(IoSemantic::from).collect(),
                prim_output_semantics: r.primitive_outputs.into_iter().map(IoSemantic::from).collect(),
                push_plan: r.push_plan,
            },
            form: SpirvForm {
                base: FormBase::Plain,
                local,
                lane_pairs,
                wave_wide,
                console_branches: false,
                stall_guard_off: false,
            },
            ps_quads: match output.stage {
                HwStage::Ps => PsQuads::Live,
                _ => PsQuads::NotPixel,
            },
            substitution: Substitution::None,
        }
    })
}
/// Length-delimited blake3 over the translator's identity inputs; never a header, UUID, alias or key.
pub fn build_digest(compiler: CompilerProvenance, extra: &[&[u8]]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    let mut field = |bytes: &[u8]| {
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    };
    field(b"vesuvite-v2-build/2");
    field(&[compiler.tag()]);
    field(source_digest());
    field(TOOLCHAIN.as_bytes());
    field(env!("CARGO_PKG_VERSION").as_bytes());
    field(&[
        u8::from(cfg!(feature = "diagnostics")),
        u8::from(cfg!(debug_assertions)),
    ]);
    field(&POLICY_REVISION.to_le_bytes());
    field(&[HEADER_SCHEMA]);
    field(&(SWITCHES.len() as u64).to_le_bytes());
    for name in SWITCHES {
        field(name.as_bytes());
    }
    field(&(extra.len() as u64).to_le_bytes());
    for part in extra {
        field(part);
    }
    *hash.finalize().as_bytes()
}

/// A translation with the compiler that made it; `translation_identity` is `Some` exactly for V2.
#[derive(Debug)]
pub struct Selected {
    pub compiler: CompilerProvenance,
    pub translated: emit_spirv::TranslatedSpirv,
    pub translation_identity: Option<TranslationIdentity>,
    /// Emitted loop caps: authoritative for V2 (empty under policy 1); v1 records none.
    pub loop_caps: Vec<LoopCap>,
    /// Mesh values and conditions left to NVIDIA's compiler, which may lose them (`v2::opt::post::pass_values`): guest offset and reason.
    pub uniform_left: Vec<(usize, &'static str)>,
}

#[derive(Debug)]
pub enum SelectFailure {
    Input(ShaderError),
    Refused {
        phase: v2::contracts::Phase,
        offset: Option<usize>,
        obligation: &'static str,
    },
    /// `Debug` of `v2::ir::Invalid`.
    Invalid(String),
    Options(&'static str),
    #[cfg(feature = "diagnostics")]
    Validation(String),
}

/// A failure of the selected compiler; the other compiler never ran.
#[derive(Debug)]
pub struct SelectError {
    pub compiler: CompilerProvenance,
    pub error: SelectFailure,
}

impl std::fmt::Display for SelectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?} compiler: ", self.compiler)?;
        match &self.error {
            SelectFailure::Input(e) => write!(f, "{e}"),
            SelectFailure::Refused {
                phase,
                offset: Some(offset),
                obligation,
            } => write!(f, "refused in {phase:?} at {offset:#x}: {obligation}"),
            SelectFailure::Refused {
                phase, obligation, ..
            } => write!(f, "refused in {phase:?}: {obligation}"),
            SelectFailure::Invalid(e) => write!(f, "invalid IR: {e}"),
            SelectFailure::Options(e) => write!(f, "options: {e}"),
            #[cfg(feature = "diagnostics")]
            SelectFailure::Validation(e) => write!(f, "spirv-val: {e}"),
        }
    }
}

impl std::error::Error for SelectError {}

impl From<v2::contracts::V2Error> for SelectFailure {
    fn from(err: v2::contracts::V2Error) -> Self {
        use v2::contracts::V2Error;
        match err {
            V2Error::Input(e) => Self::Input(e),
            V2Error::Invalid(e) => Self::Invalid(format!("{e:?}")),
            V2Error::PassInvalid {
                phase,
                pass,
                round,
                error,
            } => Self::Invalid(format!("{phase:?}::{pass}[r{round}]: {error:?}")),
            V2Error::Refused(r) => Self::Refused {
                phase: r.phase,
                offset: r.offset,
                obligation: r.obligation,
            },
            #[cfg(feature = "diagnostics")]
            V2Error::Validation(e) => Self::Validation(e),
        }
    }
}

/// What a caller hears that asks for no interface.
pub(crate) const NO_INTERFACE: &str = "no shader interface is named: ask for `ShaderInterface::Records` and push by the shader's plan";

/// The only `SpirvOptions` to `V2Options` mapping.
pub fn v2_options(o: &emit_spirv::SpirvOptions) -> Result<v2::contracts::V2Options, SelectFailure> {
    use vesuvite_gpu_abi::view_record::LOOP_REPORT_SLOT;
    use v2::contracts::{SpirvProfile, TargetCaps, V2Options};
    use v2::ir::Width;
    let default_width = o
        .host_wave
        .ok_or(SelectFailure::Options("host width unset"))?;
    let pinnable = o.pinnable_subgroup_stages.map_or(0, |s| s.0);
    let at = |pins: Option<emit_spirv::SubgroupPinStages>, width: Width| {
        pins.map_or(if width == default_width { pinnable } else { 0 }, |s| s.0)
    };
    let (pin32_stages, pin64_stages) = (at(o.pin32_stages, Width::W32), at(o.pin64_stages, Width::W64));
    let Some(ShaderInterface::Records { k_high }) = o.interface else {
        return Err(SelectFailure::Options(NO_INTERFACE));
    };
    Ok(V2Options {
        target: TargetCaps {
            default_width,
            pin32_stages,
            pin64_stages,
            profile: SpirvProfile::new(
                o.maximal_reconvergence,
                o.heap_image_dims,
                o.quad_control,
                o.native_half,
                o.ftz32,
                o.preserve32,
            ),
            subgroup_uniform_cf: o.subgroup_uniform_cf,
            compute_derivative_group_quads: o.compute_derivative_group_quads,
            compute_derivative_group_linear: o.compute_derivative_group_linear,
            target_env: TargetEnv::Vulkan13,
            compute: o.compute,
            zero_init_workgroup_memory: o.zero_init_workgroup_memory,
            host_isa_rdna2_aco: o.host_isa_rdna2_aco,
            float_controls_32_only: o.float_controls_32_only,
            shared_layout: false,
        },
        disable_opt: o.disable_opt,
        quad_mask: o.quad_mask,
        pair_lanes: o.pair_lanes,
        dual_src_blend: o.dual_src_blend,
        loops: v2::contracts::LoopPolicy {
            limit: emit::loop_limit(),
            report_slot: emit::loop_report().then_some(LOOP_REPORT_SLOT),
        },
        float: o.float_contract,
        driver_floats: o.driver_floats,
        robust_ssbo_loads: o.robust_ssbo_loads,
        k_high,
        check_picks: o.check_picks,
        pass_values: o.pass_values,
    })
}

/// v2's container program selection: the first vertex, pixel, compute or mesh program.
fn v2_program(c: &Container) -> Result<NativeProgram, ShaderError> {
    let dxil = c
        .part(FourCC::DXIL)
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    native_programs(dxil.data)?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            )
        })
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, pixel, compute or mesh program",
        })
}

/// The hash v2's loop reports name `container` by ([`console_abi::hash`]), 0 for a container that does not parse.
fn report_hash(container: &[u8]) -> u64 {
    Container::parse(container).map_or(0, |c| console_abi::hash(&c))
}

fn selected_v2(
    container: &[u8],
    native: &NativeProgram,
    opts: &emit_spirv::SpirvOptions,
    validation: Validation,
) -> Result<(Selected, VerifiedProvenance), SelectFailure> {
    let options = v2_options(opts)?;
    let (identity, loop_caps, uniform_left, provenance, translated) = project_v2(v2::translate_with(
        container,
        native,
        options,
        report_hash(container),
        validation,
    )?)
    .into_parts_with_provenance();
    Ok((
        Selected {
            compiler: CompilerProvenance::V2,
            translated,
            translation_identity: Some(identity),
            loop_caps,
            uniform_left,
        },
        provenance,
    ))
}

/// The outer console-ABI container rules ([`console_abi::apply`]), on the container path only, keyed on typed `host_wave`.
fn apply_v2_container_console_abi(native: &mut NativeProgram, host_wave: v2::ir::Width) {
    console_abi::apply(native, host_wave);
}

/// `translate_selected_with` under `Validation::production()`.
pub fn translate_selected(
    container: &[u8],
    opts: &emit_spirv::SpirvOptions,
) -> Result<Selected, SelectError> {
    translate_selected_with(container, opts, Validation::production())
}

/// Translate through v2; a failure is returned as is, never retried.
pub fn translate_selected_with(
    container: &[u8],
    opts: &emit_spirv::SpirvOptions,
    validation: Validation,
) -> Result<Selected, SelectError> {
    translate_selected_with_provenance(container, opts, validation).map(|(selected, _)| selected)
}

/// Translate through v2 and return compiler-verified provenance alongside the selected translation.
pub fn translate_selected_with_provenance(
    container: &[u8],
    opts: &emit_spirv::SpirvOptions,
    validation: Validation,
) -> Result<(Selected, VerifiedProvenance), SelectError> {
    let compiler = opts.compiler;
    let result = Container::parse(container)
        .and_then(|c| v2_program(&c))
        .map_err(SelectFailure::Input)
        .and_then(|mut native| {
            let host_wave = opts
                .host_wave
                .ok_or(SelectFailure::Options("host width unset"))?;
            apply_v2_container_console_abi(&mut native, host_wave);
            selected_v2(container, &native, opts, validation)
        });
    result.map_err(|error| SelectError { compiler, error })
}

/// `translate_raw_selected_with` under `Validation::production()`.
pub fn translate_raw_selected(
    container: &[u8],
    native: &NativeProgram,
    opts: &emit_spirv::SpirvOptions,
) -> Result<Selected, SelectError> {
    translate_raw_selected_with(container, native, opts, Validation::production())
}

/// Translate exactly `native` (its unpatched code) through v2.
pub fn translate_raw_selected_with(
    container: &[u8],
    native: &NativeProgram,
    opts: &emit_spirv::SpirvOptions,
    validation: Validation,
) -> Result<Selected, SelectError> {
    translate_raw_selected_with_provenance(container, native, opts, validation)
        .map(|(selected, _)| selected)
}

/// Translate exactly `native` (its unpatched code) through v2 and return compiler-verified provenance.
pub fn translate_raw_selected_with_provenance(
    container: &[u8],
    native: &NativeProgram,
    opts: &emit_spirv::SpirvOptions,
    validation: Validation,
) -> Result<(Selected, VerifiedProvenance), SelectError> {
    let compiler = opts.compiler;
    let result = selected_v2(container, native, opts, validation);
    result.map_err(|error| SelectError { compiler, error })
}

/// Translate exactly as [`translate_selected`] does, returning the module with the origin of every instruction in it.
pub fn v2_source_map(
    container: &[u8],
    opts: &emit_spirv::SpirvOptions,
) -> Result<v2::source_map::MappedModule, SelectFailure> {
    let (native, options) = v2_inputs(container, opts)?;
    Ok(v2::source_map::translate_mapped(container, &native, options, report_hash(container))?)
}

/// The words of the program's wave route, for comparison with the thread form [`translate_selected`] may give it.
pub fn v2_wave_form(container: &[u8], opts: &emit_spirv::SpirvOptions) -> Result<Vec<u32>, SelectFailure> {
    let (native, options) = v2_inputs(container, opts)?;
    Ok(v2::inspect::wave_form(container, &native, options)?.view().words.to_vec())
}

/// Inspect a container through v2 with the exact same outer console-ABI rules as `translate_selected`.
pub fn v2_inspect_selected(
    container: &[u8],
    opts: &emit_spirv::SpirvOptions,
    req: &v2::inspect::InspectRequest,
) -> Result<v2::inspect::InspectReport, SelectFailure> {
    let (native, options) = v2_inputs(container, opts)?;
    Ok(v2::inspect::inspect(container, &native, options, req))
}

/// The program and options `translate_selected` hands to v2 for `container`.
fn v2_inputs(
    container: &[u8],
    opts: &emit_spirv::SpirvOptions,
) -> Result<(NativeProgram, v2::contracts::V2Options), SelectFailure> {
    let mut native = Container::parse(container)
        .and_then(|c| v2_program(&c))
        .map_err(SelectFailure::Input)?;
    let host_wave = opts
        .host_wave
        .ok_or(SelectFailure::Options("host width unset"))?;
    apply_v2_container_console_abi(&mut native, host_wave);
    Ok((native, v2_options(opts)?))
}

#[cfg(test)]
#[path = "adapter_v2_tests.rs"]
mod adapter_v2;

#[cfg(test)]
mod corpus_records_tests;
