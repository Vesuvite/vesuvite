//! What the host takes from a translation beside the words, field by field.
//!
//! No `..` in any pattern here: a new field stops the build. A field that only another shader interface
//! fills is written when it is set, so that today's lists stay valid.
use vesuvite_shader::emit::{StaticSampler, UserData};
use vesuvite_shader::emit_spirv::{
    FormBase, IoSemantic, LocalWaves, PsQuads, RootBinding, RootDescKind, SpirvForm, SpirvMeshInfo,
    SpirvShader, Substitution, TranslatedSpirv,
};
use vesuvite_shader::v2::contracts::{BarrierTrace, Convergence, DepthMode, DepthUndeclared, EntryFp32Mode, Execution, Remap, WaveModel};
use vesuvite_shader::v2::ir::Width;
use vesuvite_shader::{HwStage, LoopCap, RootType, Selected, TranslationIdentity};

struct Fields(blake3::Hasher);

impl Fields {
    fn new() -> Self {
        Self(blake3::Hasher::new())
    }

    fn put(&mut self, name: &str, value: &impl Bytes) {
        let mut bytes = Vec::new();
        value.write(&mut bytes);
        for part in [name.as_bytes(), &bytes] {
            self.0.update(&(part.len() as u64).to_le_bytes());
            self.0.update(part);
        }
    }

    fn finish(&self) -> String {
        self.0.finalize().to_hex().to_string()
    }
}

/// An encoding in which two different values of one type never give the same bytes.
trait Bytes {
    fn write(&self, out: &mut Vec<u8>);
}

macro_rules! numbers {
    ($($t:ty),*) => {$(impl Bytes for $t {
        fn write(&self, out: &mut Vec<u8>) {
            out.extend(self.to_le_bytes());
        }
    })*};
}
numbers!(u8, u32, u64);

macro_rules! tuples {
    ($(($($t:ident $i:tt),*)),*) => {$(impl<$($t: Bytes),*> Bytes for ($($t,)*) {
        fn write(&self, out: &mut Vec<u8>) {
            $(self.$i.write(out);)*
        }
    })*};
}
tuples!((A 0, B 1), (A 0, B 1, C 2, D 3));

impl Bytes for bool {
    fn write(&self, out: &mut Vec<u8>) {
        out.push(u8::from(*self));
    }
}

impl Bytes for f32 {
    fn write(&self, out: &mut Vec<u8>) {
        self.to_bits().write(out);
    }
}

impl Bytes for str {
    fn write(&self, out: &mut Vec<u8>) {
        (self.len() as u64).write(out);
        out.extend(self.as_bytes());
    }
}

impl<T: Bytes + ?Sized> Bytes for &T {
    fn write(&self, out: &mut Vec<u8>) {
        (**self).write(out);
    }
}

impl<T: Bytes> Bytes for Option<T> {
    fn write(&self, out: &mut Vec<u8>) {
        self.is_some().write(out);
        if let Some(value) = self {
            value.write(out);
        }
    }
}

impl<T: Bytes> Bytes for Vec<T> {
    fn write(&self, out: &mut Vec<u8>) {
        (self.len() as u64).write(out);
        for value in self {
            value.write(out);
        }
    }
}

impl<T: Bytes, const N: usize> Bytes for [T; N] {
    fn write(&self, out: &mut Vec<u8>) {
        for value in self {
            value.write(out);
        }
    }
}

macro_rules! names {
    ($($t:ident { $($v:ident),* })*) => {$(impl Bytes for $t {
        fn write(&self, out: &mut Vec<u8>) {
            let name = match self { $(Self::$v => stringify!($v),)* };
            name.write(out);
        }
    })*};
}
names! {
    HwStage { Ls, Hs, Es, Gs, Vs, Ps, Ms, Cs }
    RootDescKind { Cbv, Srv, Uav }
    FormBase { Plain, WithoutEarlyOuts, WithoutSkips, WithoutSkipsDeep, Widened, UnifiedEarlyOuts }
    LocalWaves { Off, Proven }
    Width { W32, W64 }
    Convergence { Independent, Maximal, SubgroupUniform }
    EntryFp32Mode { Unconstrained, FlushToZero, Preserve }
    DepthMode { Late, Early, Less, Greater }
    DepthUndeclared { QuadMask, MaskExport, PostDepthCoverage, ReservedConservative, HiddenPixelsRun }
}

impl Bytes for RootType {
    fn write(&self, out: &mut Vec<u8>) {
        let (name, code) = match *self {
            Self::Constants => ("constants", 0),
            Self::Descriptor => ("descriptor", 0),
            Self::Table => ("table", 0),
            Self::ImmediateSampler => ("immediate sampler", 0),
            Self::ResourceHeap => ("resource heap", 0),
            Self::SamplerHeap => ("sampler heap", 0),
            Self::Other(code) => ("other", code),
        };
        (name, code).write(out);
    }
}

impl Bytes for WaveModel {
    fn write(&self, out: &mut Vec<u8>) {
        let (name, width) = match *self {
            Self::WidthIndependent => ("width independent", None),
            Self::Native(width) => ("native", Some(width)),
            Self::IndependentHalves => ("independent halves", None),
            Self::LanePairs => ("lane pairs", None),
            Self::SplitExchange => ("split exchange", None),
            Self::LowHalfLaunched => ("low half launched", None),
            Self::Threads => ("threads", None),
        };
        (name, width).write(out);
    }
}

impl Bytes for Remap {
    fn write(&self, out: &mut Vec<u8>) {
        let (name, scratch) = match *self {
            Self::Identity => ("identity", None),
            Self::IndependentHalves => ("independent halves", None),
            Self::PairBy32 => ("pair by 32", None),
            Self::SplitScratch { bytes } => ("split scratch", Some(bytes)),
        };
        (name, scratch).write(out);
    }
}

impl Bytes for PsQuads {
    fn write(&self, out: &mut Vec<u8>) {
        let (name, why) = match self {
            Self::NotPixel => ("not pixel", None),
            Self::Live => ("live", None),
            Self::FellBack(e) => ("fell back", Some(e.to_string())),
        };
        (name, why.as_deref()).write(out);
    }
}

impl Bytes for Substitution {
    fn write(&self, out: &mut Vec<u8>) {
        let (name, why) = match self {
            Self::None => ("none", None),
            Self::Used => ("used", None),
            Self::Failed(e) => ("failed", Some(e.to_string())),
        };
        (name, why.as_deref()).write(out);
    }
}

macro_rules! structs {
    ($($t:ident { $($f:ident),* $(,)? })*) => {$(impl Bytes for $t {
        fn write(&self, out: &mut Vec<u8>) {
            let Self { $($f),* } = self;
            $($f.write(out);)*
        }
    })*};
}
structs! {
    UserData { index, slot, root, dword }
    StaticSampler { filter, address, mip_lod_bias, max_anisotropy, comparison, border, min_lod, max_lod }
    RootBinding { kind, slot }
    SpirvMeshInfo { max_vertices, max_primitives, topology }
    IoSemantic { name, index, kind, comp, row, col, cols, location, component, per_primitive, var_id }
    SpirvForm { base, local, lane_pairs, wave_wide, console_branches, stall_guard_off }
    LoopCap { offset, limit }
}

impl Bytes for String {
    fn write(&self, out: &mut Vec<u8>) {
        self.as_str().write(out);
    }
}

fn shader_fields(f: &mut Fields, shader: &SpirvShader) {
    let SpirvShader {
        stage,
        spirv: _,
        entry_point,
        workgroup_size,
        required_subgroup_size,
        mesh_info,
        capabilities,
        user_data,
        samplers,
        static_samplers,
        root_bindings,
        half_views,
        half_accesses,
        lds_meetings,
        constant_reads,
        input_semantics,
        output_semantics,
        prim_output_semantics,
        push_plan,
    } = shader;
    f.put("stage", stage);
    f.put("entry_point", entry_point);
    f.put("workgroup_size", workgroup_size);
    f.put("required_subgroup_size", required_subgroup_size);
    f.put("mesh_info", mesh_info);
    f.put("capabilities", &capabilities.0);
    f.put("user_data", user_data);
    f.put("samplers", samplers);
    f.put("static_samplers", static_samplers);
    f.put("root_bindings", root_bindings);
    f.put("half_views", half_views);
    f.put("half_accesses", half_accesses);
    f.put("lds_meetings", lds_meetings);
    f.put("constant_reads", constant_reads);
    f.put("input_semantics", input_semantics);
    f.put("output_semantics", output_semantics);
    f.put("prim_output_semantics", prim_output_semantics);
    if let Some(plan) = push_plan {
        let mut bytes = Vec::new();
        plan.encode(&mut bytes);
        f.put("push_plan", &bytes);
    }
}

fn execution_fields(f: &mut Fields, execution: &Execution) {
    let Execution {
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
    } = execution;
    f.put("execution.stage", stage);
    f.put("execution.guest", guest);
    f.put("execution.effective", effective);
    f.put("execution.pinned", pinned);
    f.put("execution.model", model);
    f.put("execution.logical", logical);
    f.put("execution.physical", physical);
    f.put("execution.remap", remap);
    // Their values are numbers inside the compiler; only how many there are reaches the host.
    f.put("execution.barriers", &(barriers.len() as u64));
    f.put("execution.convergence", convergence);
    f.put("execution.maximal", maximal);
    f.put("execution.quad_derivatives", quad_derivatives);
    f.put("execution.fp32_mode", fp32_mode);
    f.put("execution.depth", &(depth.mode(), depth.undeclared()));
}

/// The digest of a generated stage: the shader alone.
pub fn of_shader(shader: &SpirvShader) -> String {
    let mut f = Fields::new();
    shader_fields(&mut f, shader);
    f.finish()
}

/// The digest of everything a translation hands out but its words and the echo of its options.
pub fn of_selected(selected: &Selected) -> String {
    let Selected { compiler: _, translated, translation_identity, loop_caps, uniform_left: _ } = selected;
    let TranslatedSpirv { shader, form, ps_quads, substitution } = translated;
    let mut f = Fields::new();
    shader_fields(&mut f, shader);
    f.put("form", form);
    f.put("ps_quads", ps_quads);
    f.put("substitution", substitution);
    f.put("loop_caps", loop_caps);
    if let Some(TranslationIdentity { compiler: _, entry_point, options: _, execution }) = translation_identity {
        f.put("identity.entry_point", entry_point);
        execution_fields(&mut f, execution);
    }
    f.finish()
}
