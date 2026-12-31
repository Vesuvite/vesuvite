//! Runs one kernel through `vesuvite_shader` on every hardware GPU and holds the result to the reference evaluator and to the other GPUs.

use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use vesuvite_shader::emit_spirv::{SpirvOptions, SpirvShader, SubgroupPinStages, TranslatedSpirv};
use vesuvite_shader::v2::ir::Width;
use vesuvite_shader::{CompilerProvenance, FloatContract, LoopCap, NativeProgram, SelectError, Selected, TranslationIdentity, VerifiedProvenance};

use super::container::container;
pub use super::gpu::selected_compiler;
pub use selector::{FloatCompare, NV_CANONICAL_NAN16, NV_CANONICAL_NAN32, VENDOR_NVIDIA as SELECTOR_VENDOR_NVIDIA, attest_float_contract, contract_for, float_contract, run_float_contract, strict_float_env};

// The one float-contract predicate shared with the gfx1036 and vk_smoke binaries; the rest of its surface is unused here.
#[allow(dead_code)]
#[path = "../gfx1036_isa_matrix/selector.rs"]
mod selector;
use super::gpu::{Dispatch, GpuInfo, SpirvExtCaps, host};
use super::kernels::{IN_WORDS, Kernel, Variant};
use super::ref_eval::{Launch, MNEMONICS, run};

pub const FAKE_BASE: u64 = 0x0000_7ff0_ffff_ff00;
const SHOWN: usize = 12;

static HOST_WAVE: Mutex<()> = Mutex::new(());

/// What a translation's fixture heap has: `view` is its null slot, `title` the title null slot. The compiler reads neither.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HeapLimits {
    pub view: u32,
    pub title: u32,
}

static INSTALLED: Mutex<HeapLimits> = Mutex::new(HeapLimits { view: 0, title: 0 });

impl HeapLimits {
    pub fn current() -> Self {
        *INSTALLED.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn install(self) {
        *INSTALLED.lock().unwrap_or_else(|e| e.into_inner()) = self;
    }
}

struct HeapLimitsGuard(HeapLimits);

impl Drop for HeapLimitsGuard {
    fn drop(&mut self) {
        self.0.install();
    }
}

/// The compute caps every real oracle GPU (RTX, RADV) offers, for translations that open no Vulkan device.
pub fn cpu_compute_caps() -> SpirvExtCaps {
    let cs = SubgroupPinStages::CS;
    SpirvExtCaps { maximal_reconvergence: true, quad_control: true, compute_derivative_group_linear: true, pin32_stages: cs, pin64_stages: cs, ..Default::default() }
}

pub fn translate(k: &Kernel, wave: u32) -> Result<SpirvShader, String> {
    translate_container_in_heap(k.name, &container(&k.code, k.threads, k.lds_bytes), wave, None, cpu_compute_caps())
}

pub fn translate_container(name: &str, container_bytes: &[u8], wave: u32) -> Result<SpirvShader, String> {
    translate_container_in_heap(name, container_bytes, wave, None, SpirvExtCaps::default())
}

/// Translates under `heap` view limits, which hold only while this call owns the translator lock; no device is named, so it requests `Exact`, the one contract every oracle GPU satisfies.
pub fn translate_container_in_heap(name: &str, container_bytes: &[u8], wave: u32, heap: Option<HeapLimits>, caps: SpirvExtCaps) -> Result<SpirvShader, String> {
    translate_container_in_heap_with(name, container_bytes, wave, heap, caps, FloatContract::Exact)
}

pub fn translate_container_in_heap_with_provenance(
    name: &str,
    container_bytes: &[u8],
    wave: u32,
    heap: Option<HeapLimits>,
    caps: SpirvExtCaps,
) -> Result<(SpirvShader, VerifiedProvenance), String> {
    translate_container_in_heap_with_provenance_and(name, container_bytes, wave, heap, caps, FloatContract::Exact)
}

/// Like `translate_container_in_heap` for a run on a known device: `float` is the contract `run_float_contract` chose for it.
pub fn translate_container_in_heap_with(name: &str, container_bytes: &[u8], wave: u32, heap: Option<HeapLimits>, caps: SpirvExtCaps, float: FloatContract) -> Result<SpirvShader, String> {
    translate_container_in_heap_with_provenance_and(name, container_bytes, wave, heap, caps, float).map(|(s, _)| s)
}

pub fn translate_container_in_heap_with_provenance_and(
    name: &str,
    container_bytes: &[u8],
    wave: u32,
    heap: Option<HeapLimits>,
    caps: SpirvExtCaps,
    float: FloatContract,
) -> Result<(SpirvShader, VerifiedProvenance), String> {
    with_translator(wave, heap, || {
        let opts = SpirvOptions { host_wave: Width::from_lanes(wave), float_contract: float, ..caps.options() };
        let r = translate_selected_with_provenance_already_locked(container_bytes, &opts).map(|(p, prov)| {
            assert_console_v2(p.compiler, name);
            (p.value.shader, prov)
        });
        if let Some(dir) = std::env::var_os("VSV_ORACLE_DUMP") {
            // The container replays through `corpus-gate inspect --blob`, refused or not.
            let write = |file: String, bytes: &[u8]| {
                let path = std::path::Path::new(&dir).join(file);
                std::fs::write(&path, bytes).unwrap_or_else(|e| panic!("VSV_ORACLE_DUMP: write {}: {e}", path.display()));
            };
            write(format!("{name}.wave{wave}.dxbc"), container_bytes);
            if let Ok((s, _)) = &r {
                write(format!("{name}.wave{wave}.spv"), s.spirv_bytes());
            }
        }
        r.map_err(|e| select_error_string(&e))
    })
}

/// A translation with the compiler that made it; `loop_caps` is always `Some` now that V2 is the only compiler.
#[derive(Clone, Debug)]
pub struct Provenanced<T> {
    pub value: T,
    pub compiler: CompilerProvenance,
    pub loop_caps: Option<Vec<LoopCap>>,
    pub translation_identity: Option<TranslationIdentity>,
}

/// Where one side of a comparison came from; a reference result never counts as v2 coverage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Origin {
    Console(CompilerProvenance),
    Dxc,
    CpuInterpreter,
    RawSilicon,
    FrozenGolden,
    HardwareTarget,
}

pub fn select_error_string(e: &SelectError) -> String {
    e.to_string()
}

/// A console translation that did not come from v2 is a harness bug.
pub fn assert_console_v2(p: CompilerProvenance, label: &str) {
    assert_eq!(p, CompilerProvenance::V2, "{label}: the translation came from {p:?}, not v2");
}

fn provenanced(s: Selected) -> Provenanced<TranslatedSpirv> {
    Provenanced { value: s.translated, compiler: s.compiler, loop_caps: Some(s.loop_caps), translation_identity: s.translation_identity }
}

/// The wave `with_translator` installed on this thread; panics when the lock is not held.
fn locked_wave(entry: &str) -> u32 {
    HELD.with(Cell::get).unwrap_or_else(|| panic!("{entry} needs the translator lock; call it inside `with_translator` or use the `_in` entry"))
}

/// Forces the selected compiler, fills `host_wave` from the installed wave, and refuses an explicit wave that contradicts it.
pub(crate) fn locked_options(opts: &SpirvOptions, installed_wave: u32) -> SpirvOptions {
    let installed = Width::from_lanes(installed_wave);
    assert!(
        opts.host_wave.is_none() || opts.host_wave == installed,
        "opts.host_wave {:?} contradicts the installed host wave {installed_wave}",
        opts.host_wave
    );
    SpirvOptions { compiler: selected_compiler(), host_wave: installed, ..*opts }
}

/// A translation answering a different float contract than `requested` is a harness bug, never a result.
fn attested(s: Selected, requested: FloatContract) -> Selected {
    selector::attest_float_contract(&s, requested).unwrap_or_else(|e| panic!("float contract attestation: {e}"));
    s
}

pub(crate) fn select_locked_with_provenance(bytes: &[u8], opts: &SpirvOptions, wave: u32) -> Result<(Provenanced<TranslatedSpirv>, VerifiedProvenance), SelectError> {
    let opts = locked_options(opts, wave);
    vesuvite_shader::translate_selected_with_provenance(bytes, &opts, vesuvite_shader::Validation::Required)
        .map(|(s, prov)| (provenanced(attested(s, opts.float_contract)), prov))
}

pub(crate) fn select_locked(bytes: &[u8], opts: &SpirvOptions, wave: u32) -> Result<Provenanced<TranslatedSpirv>, SelectError> {
    select_locked_with_provenance(bytes, opts, wave).map(|(p, _)| p)
}

pub(crate) fn select_raw_locked(container: &[u8], native: &NativeProgram, opts: &SpirvOptions, wave: u32) -> Result<Provenanced<TranslatedSpirv>, SelectError> {
    let opts = locked_options(opts, wave);
    vesuvite_shader::translate_raw_selected_with(container, native, &opts, vesuvite_shader::Validation::Required).map(|s| provenanced(attested(s, opts.float_contract)))
}

/// The caller must already be inside `with_translator`; takes no lock, and panics outside it.
pub fn translate_selected_already_locked(bytes: &[u8], opts: &SpirvOptions) -> Result<Provenanced<TranslatedSpirv>, SelectError> {
    select_locked(bytes, opts, locked_wave("translate_selected_already_locked"))
}

pub fn translate_selected_with_provenance_already_locked(bytes: &[u8], opts: &SpirvOptions) -> Result<(Provenanced<TranslatedSpirv>, VerifiedProvenance), SelectError> {
    select_locked_with_provenance(bytes, opts, locked_wave("translate_selected_with_provenance_already_locked"))
}

/// The caller must already be inside `with_translator`; takes no lock, and panics outside it.
pub fn translate_raw_selected_already_locked(container: &[u8], native: &NativeProgram, opts: &SpirvOptions) -> Result<Provenanced<TranslatedSpirv>, SelectError> {
    select_raw_locked(container, native, opts, locked_wave("translate_raw_selected_already_locked"))
}

/// Takes the translator lock; panics instead of deadlocking when this thread already holds it.
pub fn translate_selected_in(wave: u32, heap: Option<HeapLimits>, bytes: &[u8], opts: &SpirvOptions) -> Result<Provenanced<TranslatedSpirv>, SelectError> {
    with_translator(wave, heap, || translate_selected_already_locked(bytes, opts))
}

#[allow(dead_code)]
pub fn translate_selected_with_provenance_in(wave: u32, heap: Option<HeapLimits>, bytes: &[u8], opts: &SpirvOptions) -> Result<(Provenanced<TranslatedSpirv>, VerifiedProvenance), SelectError> {
    with_translator(wave, heap, || translate_selected_with_provenance_already_locked(bytes, opts))
}

/// Takes the translator lock; panics instead of deadlocking when this thread already holds it.
pub fn translate_raw_selected_in(wave: u32, heap: Option<HeapLimits>, container: &[u8], native: &NativeProgram, opts: &SpirvOptions) -> Result<Provenanced<TranslatedSpirv>, SelectError> {
    with_translator(wave, heap, || translate_raw_selected_already_locked(container, native, opts))
}

/// Proof that some thread is inside `with_translator`; `Send + Sync`, so worker threads of the lock holder can translate. It goes stale when the lock is released.
#[derive(Clone, Copy, Debug)]
pub struct LockedToken {
    wave: u32,
    epoch: u64,
}

/// Panics when the calling thread is not inside `with_translator`.
pub fn locked_token() -> LockedToken {
    let wave = locked_wave("locked_token");
    LockedToken { wave, epoch: LOCK_EPOCH.load(Ordering::SeqCst) }
}

impl LockedToken {
    pub(crate) fn checked_wave(self) -> u32 {
        assert!(self.epoch != 0 && LOCK_EPOCH.load(Ordering::SeqCst) == self.epoch, "LockedToken outlived the `with_translator` call that issued it");
        self.wave
    }
}

/// Like `translate_selected_already_locked` for a thread that did not take the lock itself.
pub fn translate_selected_with(token: LockedToken, bytes: &[u8], opts: &SpirvOptions) -> Result<Provenanced<TranslatedSpirv>, SelectError> {
    select_locked(bytes, opts, token.checked_wave())
}

pub fn translate_selected_with_provenance_with(token: LockedToken, bytes: &[u8], opts: &SpirvOptions) -> Result<(Provenanced<TranslatedSpirv>, VerifiedProvenance), SelectError> {
    select_locked_with_provenance(bytes, opts, token.checked_wave())
}

/// Like `translate_raw_selected_already_locked` for a thread that did not take the lock itself.
pub fn translate_raw_selected_with(token: LockedToken, container: &[u8], native: &NativeProgram, opts: &SpirvOptions) -> Result<Provenanced<TranslatedSpirv>, SelectError> {
    select_raw_locked(container, native, opts, token.checked_wave())
}

/// Nonzero id of the current `with_translator` call, 0 while the lock is free.
static LOCK_EPOCH: AtomicU64 = AtomicU64::new(0);
static NEXT_EPOCH: AtomicU64 = AtomicU64::new(1);

struct EpochGuard;

impl EpochGuard {
    fn enter() -> Self {
        LOCK_EPOCH.store(NEXT_EPOCH.fetch_add(1, Ordering::SeqCst), Ordering::SeqCst);
        EpochGuard
    }
}

impl Drop for EpochGuard {
    fn drop(&mut self) {
        LOCK_EPOCH.store(0, Ordering::SeqCst);
    }
}

thread_local! {
    static HELD: Cell<Option<u32>> = const { Cell::new(None) };
}

struct HeldGuard;

impl HeldGuard {
    fn enter(wave: u32) -> Self {
        HELD.with(|h| assert!(h.replace(Some(wave)).is_none(), "with_translator re-entered on a thread that already holds the non-reentrant translator lock (use the `_already_locked` entries inside it)"));
        HeldGuard
    }
}

impl Drop for HeldGuard {
    fn drop(&mut self) {
        HELD.with(|h| h.set(None));
    }
}

/// Runs `f` holding the translator lock with the host wave recorded for the `_locked` entries and, when given, the heap limits installed until the lock is released.
pub fn with_translator<R>(wave: u32, heap: Option<HeapLimits>, f: impl FnOnce() -> R) -> R {
    let _flag = HeldGuard::enter(wave);
    let _held = HOST_WAVE.lock().unwrap_or_else(|e| e.into_inner());
    let _epoch = EpochGuard::enter();
    let _heap = heap.map(|limits| {
        let prior = HeapLimitsGuard(HeapLimits::current());
        limits.install();
        prior
    });
    f()
}

pub fn spirv_val(bytes: &[u8]) -> Result<(), String> {
    let required = std::env::var("VSV_ORACLE_REQUIRE_DUAL_GPU").is_ok_and(|v| v == "1");
    if required || vesuvite_shader::spirv_val::is_available_for("vulkan1.3") {
        spirv_val_strict(bytes)
    } else {
        Ok(())
    }
}

pub fn spirv_val_strict(bytes: &[u8]) -> Result<(), String> {
    vesuvite_shader::spirv_val::validate(bytes, "vulkan1.3")
}

pub fn count_spv_op(bytes: &[u8], opcode: u16) -> usize {
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let (mut at, mut n) = (5, 0);
    while let Some(&w) = words.get(at) {
        let len = (w >> 16) as usize;
        if len == 0 {
            break;
        }
        n += usize::from(w & 0xffff == u32::from(opcode));
        at += len;
    }
    n
}

pub fn assert_decodes(k: &Kernel) {
    let bytes: Vec<u8> = k.code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let decoded = vesuvite_shader::gfx10::decode(&bytes).unwrap_or_else(|e| panic!("{}: vesuvite_shader cannot decode the kernel: {e:?}", k.name));
    for want in &k.must_decode {
        assert!(decoded.iter().any(|i| i.name() == Some(*want)), "{}: the kernel does not encode {want}", k.name);
    }
    for i in &decoded {
        let name = i.name().unwrap_or("<undecoded>");
        assert!(MNEMONICS.contains(&name), "{}: vesuvite_shader decodes `{name}`, which the reference evaluator does not implement", k.name);
    }
}

pub fn reference(k: &Kernel, v: &Variant) -> Vec<u8> {
    let mut mem = k.memory(v);
    let mut user = v.user.to_vec();
    user.extend([FAKE_BASE as u32, (FAKE_BASE >> 32) as u32, FAKE_BASE as u32, (FAKE_BASE >> 32) as u32]);
    let launch = Launch { threads: k.threads, user_sgprs: user, lds_bytes: k.lds_bytes, base: FAKE_BASE };
    run(&k.code, &launch, &mut mem).unwrap_or_else(|f| panic!("{} [{}]: the reference evaluator refused the kernel: {f:?}", k.name, v.name));
    mem
}

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

pub fn diff(k: &Kernel, got: &[u8], want: &[u8]) -> Vec<String> {
    let (g, w) = (words(got), words(want));
    let bad: Vec<usize> = (0..w.len()).filter(|&i| g[i] != w[i]).collect();
    let mut out: Vec<String> = bad
        .iter()
        .take(SHOWN)
        .map(|&i| format!("    {}: got {:#010x}, want {:#010x}", k.describe_word(i), g[i], w[i]))
        .collect();
    if bad.len() > SHOWN {
        out.push(format!("    ... {} words differ in all", bad.len()));
    }
    out
}

pub struct GpuRun {
    pub info: GpuInfo,
    pub shader: Result<SpirvShader, String>,
    pub outputs: Vec<Result<Vec<u8>, String>>,
}

/// Which float contract `run_everywhere` translates each device under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunContract {
    /// Bit-exact word checks hold every GPU to the reference evaluator, which models only `Exact`.
    Exact,
    /// Policy checks: each device gets `device_float_contract`, and `policy_verdict` relaxes its rows to match.
    PerDevice,
}

/// The contract production would request on this device (selected compiler and `VSV_STRICT_FLOAT` applied).
pub fn device_float_contract(info: &GpuInfo) -> FloatContract {
    run_float_contract(info.vendor, info.host_wave())
}

/// How `policy_verdict` holds a `RunContract::PerDevice` run on this device.
pub fn device_float_compare(info: &GpuInfo) -> FloatCompare {
    FloatCompare::for_run(info.vendor, device_float_contract(info))
}

pub fn run_everywhere(k: &Kernel, contract: RunContract) -> Vec<GpuRun> {
    let host = host();
    let caps = host.spirv_caps();
    let bytes = container(&k.code, k.threads, k.lds_bytes);
    let mut runs = Vec::new();
    for g in &host.gpus {
        let mut gpu = g.lock().unwrap_or_else(|e| e.into_inner());
        let info = gpu.info.clone();
        let float = match contract {
            RunContract::Exact => FloatContract::Exact,
            RunContract::PerDevice => device_float_contract(&info),
        };
        let shader = translate_container_in_heap_with(k.name, &bytes, info.host_wave(), None, SpirvExtCaps { k_high: info.k_high(), ..caps }, float).and_then(|s| spirv_val(s.spirv_bytes()).map(|()| s).map_err(|e| format!("spirv-val: {e}")));
        let outputs = match &shader {
            Ok(s) => k
                .variants
                .iter()
                .map(|v| {
                    let memory = k.memory(v);
                    let job = Dispatch {
                        spirv: s.spirv_bytes(),
                        required_subgroup_size: s.required_subgroup_size,
                        user: v.user,
                        memory: &memory,
                        root_bindings: s.root_bindings.len(),
                        plan: s.push_plan.as_ref().map(|plan| (plan, info.k_high())),
                    };
                    gpu.run(&job).map_err(|e| e.to_string())
                })
                .collect(),
            Err(_) => Vec::new(),
        };
        runs.push(GpuRun { info, shader, outputs });
    }
    runs
}

pub fn report(k: &Kernel, runs: &[GpuRun]) {
    for r in runs {
        let shape = match &r.shader {
            Ok(s) => format!("required_subgroup={:?} workgroup={:?} lds_meetings={:?}", s.required_subgroup_size, s.workgroup_size, s.lds_meetings),
            Err(e) => format!("translation failed: {e}"),
        };
        eprintln!("oracle {}: ran on {} ({shape})", k.name, r.info.label());
    }
}

pub fn assert_dual_gpu_if_required(infos: &[&GpuInfo], context: &str) {
    if std::env::var("VSV_ORACLE_REQUIRE_DUAL_GPU").is_ok_and(|v| v == "1") {
        assert!(
            infos.iter().any(|i| i.vendor == crate::gpu::VENDOR_NVIDIA && i.host_wave() == 32),
            "VSV_ORACLE_REQUIRE_DUAL_GPU=1 ({context}): no wave32 NVIDIA GPU ran"
        );
        assert!(
            infos.iter().any(|i| i.vendor == crate::gpu::VENDOR_AMD && i.host_wave() == 64),
            "VSV_ORACLE_REQUIRE_DUAL_GPU=1 ({context}): no wave64 AMD GPU ran"
        );
    }
}

pub fn check(k: &Kernel) {
    check_with_refusals(k, &[]);
}

pub fn check_with_refusals(k: &Kernel, refusals: &[(u32, &str)]) {
    assert_decodes(k);
    let refs: Vec<Vec<u8>> = k.variants.iter().map(|v| reference(k, v)).collect();
    let runs = run_everywhere(k, RunContract::Exact);
    report(k, &runs);
    assert!(!runs.is_empty(), "{}: no hardware Vulkan GPU ran the kernel ({:?})", k.name, host().skipped);
    let ran_infos: Vec<&GpuInfo> = runs.iter().map(|r| &r.info).collect();
    assert_dual_gpu_if_required(&ran_infos, k.name);
    let mut failures = Vec::new();
    for r in &runs {
        let refusal = refusals.iter().find(|(wave, _)| *wave == r.info.host_wave()).map(|(_, why)| *why);
        let shader = match (&r.shader, refusal) {
            (Err(e), Some(why)) if e.contains(why) => continue,
            (Ok(_), Some(why)) => {
                failures.push(format!("{} on {}: vesuvite_shader was expected to refuse it ({why}) and now translates it; check it bit-exact instead", k.name, r.info.label()));
                continue;
            }
            (Ok(s), None) => s,
            (Err(e), _) => {
                failures.push(format!("{} on {}: {e}", k.name, r.info.label()));
                continue;
            }
        };
        if shader.required_subgroup_size.is_some_and(|s| s != r.info.host_wave()) {
            failures.push(format!("{} on {}: translated for subgroup {:?}", k.name, r.info.label(), shader.required_subgroup_size));
        }
        for (v, (out, want)) in k.variants.iter().zip(r.outputs.iter().zip(&refs)) {
            match out {
                Err(e) => failures.push(format!("{} [{}] on {}: dispatch failed: {e}", k.name, v.name, r.info.label())),
                Ok(got) => {
                    let d = diff(k, got, want);
                    if !d.is_empty() {
                        failures.push(format!("{} [{}] on {} diverges from the GFX10 reference:\n{}", k.name, v.name, r.info.label(), d.join("\n")));
                    }
                }
            }
        }
    }
    for (i, a) in runs.iter().enumerate() {
        for b in &runs[i + 1..] {
            for (v, (x, y)) in k.variants.iter().zip(a.outputs.iter().zip(&b.outputs)) {
                if let (Ok(x), Ok(y)) = (x, y)
                    && x != y
                {
                    failures.push(format!(
                        "{} [{}]: {} and {} disagree:\n{}",
                        k.name,
                        v.name,
                        a.info.label(),
                        b.info.label(),
                        diff(k, x, y).join("\n")
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} failed:\n{}", k.name, failures.join("\n"));
}

pub fn slot(k: &Kernel, mem: &[u8], name: &str) -> Vec<u32> {
    let i = k.slots.iter().position(|s| s == name).unwrap_or_else(|| panic!("{}: no slot `{name}`", k.name));
    let w = words(mem);
    let at = IN_WORDS + i * super::kernels::STRIDE;
    w[at..at + k.threads as usize].to_vec()
}

#[derive(Clone, Debug)]
pub struct Float32Expect {
    pub allowed_bits: Vec<u32>,
    pub allow_nan: bool,
}

impl Float32Expect {
    pub fn exact(bits: u32) -> Self {
        Float32Expect { allowed_bits: vec![bits], allow_nan: false }
    }

    pub fn matches(&self, got: u32) -> bool {
        let nan = (got & 0x7f80_0000) == 0x7f80_0000 && (got & 0x007f_ffff) != 0;
        if nan && self.allow_nan {
            return true;
        }
        self.allowed_bits.contains(&got)
    }

    /// Same legal set under every policy: W5A `NvObservation` (f1240b37, `v2_alu_eval.rs:3186`) keeps exact f32 denormals, so the unflushed subnormal in `allowed_bits` stays legal.
    pub fn matches_under(&self, _cmp: FloatCompare, got: u32) -> bool {
        self.matches(got)
    }
}

#[derive(Clone, Debug)]
pub struct HalfExpect {
    pub allowed_bits: Vec<u16>,
    /// An f16 ALU result, whose NaN payload NV may canonicalize under `NvObservation`; untouched halves keep their bits (F441).
    pub alu_result: bool,
}

impl HalfExpect {
    pub fn exact(bits: u16) -> Self {
        HalfExpect { allowed_bits: vec![bits], alu_result: false }
    }

    pub fn matches(&self, got: u16) -> bool {
        self.allowed_bits.contains(&got)
    }

    pub fn matches_under(&self, cmp: FloatCompare, got: u16) -> bool {
        self.matches(got) || (self.alu_result && self.allowed_bits.iter().any(|&e| cmp.accepts_nan16(e, got)))
    }
}

#[derive(Clone, Debug)]
pub struct Float16Expect {
    pub hi_dst: bool,
    pub prior_untouched: u16,
    pub written: HalfExpect,
}

impl Float16Expect {
    pub fn matches(&self, got: u32) -> bool {
        self.matches_under(FloatCompare::Strict, got)
    }

    /// The untouched half stays bit-exact under every policy; only the written half may relax.
    pub fn matches_under(&self, cmp: FloatCompare, got: u32) -> bool {
        let (written, untouched) = if self.hi_dst { ((got >> 16) as u16, got as u16) } else { (got as u16, (got >> 16) as u16) };
        untouched == self.prior_untouched && self.written.matches_under(cmp, written)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicKind {
    Add,
    Sub,
    WrXchg,
    CmpSt,
    Or,
    And,
    Xor,
    MinU,
    MaxU,
    MinI,
    MaxI,
}

#[derive(Clone, Debug)]
pub struct AtomicCheck {
    pub kind: AtomicKind,
    pub init: u32,
    pub active_lanes: Vec<usize>,
    pub args: Vec<(u32, u32)>,
    pub final_slot: usize,
    pub prior_inactive: Vec<(usize, u32)>,
}

#[derive(Clone, Debug)]
pub enum SlotPolicy {
    Exact,
    Float32(Vec<Float32Expect>),
    Float16(Vec<Float16Expect>),
    Atomic(AtomicCheck),
}

fn atomic_step(kind: AtomicKind, old: u32, (d0, d1): (u32, u32)) -> u32 {
    match kind {
        AtomicKind::Add => old.wrapping_add(d0),
        AtomicKind::Sub => old.wrapping_sub(d0),
        AtomicKind::WrXchg => d0,
        AtomicKind::CmpSt => if old == d0 { d1 } else { old },
        AtomicKind::Or => old | d0,
        AtomicKind::And => old & d0,
        AtomicKind::Xor => old ^ d0,
        AtomicKind::MinU => old.min(d0),
        AtomicKind::MaxU => old.max(d0),
        AtomicKind::MinI => (old as i32).min(d0 as i32) as u32,
        AtomicKind::MaxI => (old as i32).max(d0 as i32) as u32,
    }
}

pub(crate) fn commutative_final(check: &AtomicCheck) -> Option<u32> {
    match check.kind {
        AtomicKind::WrXchg | AtomicKind::CmpSt => None,
        kind => Some(check.args.iter().fold(check.init, |acc, &args| atomic_step(kind, acc, args))),
    }
}

pub fn verify_atomic_linearizable(check: &AtomicCheck, olds_by_lane: &[u32], final_val: u32) -> Result<(), String> {
    let lane = |l: usize| olds_by_lane.get(l).copied().ok_or_else(|| format!("lane {l} is outside the {} lanes read", olds_by_lane.len()));
    for &(l, expected) in &check.prior_inactive {
        let got = lane(l)?;
        if got != expected {
            return Err(format!("inactive lane {l} holds {got:#010x}, want its prior {expected:#010x}"));
        }
    }
    let olds = check.active_lanes.iter().map(|&l| lane(l)).collect::<Result<Vec<u32>, String>>()?;
    if olds.len() != check.args.len() {
        return Err(format!("{} active lanes but {} atomic operand pairs", olds.len(), check.args.len()));
    }
    if olds.is_empty() {
        return if final_val == check.init { Ok(()) } else { Err(format!("no lane ran the atomic yet the slot holds {final_val:#010x}, want {:#010x}", check.init)) };
    }
    let nexts: Vec<u32> = olds.iter().zip(&check.args).map(|(&old, &args)| atomic_step(check.kind, old, args)).collect();
    if let Some(want) = commutative_final(check)
        && final_val != want
    {
        return Err(format!("{:?}: final value {final_val:#010x}, the operands fold to {want:#010x}", check.kind));
    }
    let mut have = vec![check.init];
    have.extend_from_slice(&nexts);
    have.sort_unstable();
    let mut want = olds.clone();
    want.push(final_val);
    want.sort_unstable();
    if have != want {
        return Err(format!("{:?}: the returned old values {olds:x?} cannot be chained from {:#x} to {final_val:#x}: stored {have:x?}, observed {want:x?}", check.kind, check.init));
    }
    let mut edges: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
    for (&from, &to) in olds.iter().zip(&nexts) {
        edges.entry(from).or_default().push(to);
    }
    let mut seen = std::collections::HashSet::from([check.init]);
    let mut stack = vec![check.init];
    while let Some(at) = stack.pop() {
        for &to in edges.get(&at).into_iter().flatten() {
            if seen.insert(to) {
                stack.push(to);
            }
        }
    }
    match olds.iter().chain(&nexts).chain([&final_val]).find(|x| !seen.contains(*x)) {
        Some(x) => Err(format!("{:?}: value {x:#010x} is not reachable from the initial {:#010x} along the returned old values", check.kind, check.init)),
        None => Ok(()),
    }
}

fn slot_words(mem: &[u8], s: usize, count: usize) -> Vec<u32> {
    let at = IN_WORDS + s * super::kernels::STRIDE;
    words(mem)[at..at + count].to_vec()
}

pub(crate) fn policy_failure(k: &Kernel, s: usize, policy: &SlotPolicy, cmp: FloatCompare, mem: &[u8]) -> Option<String> {
    let threads = k.threads as usize;
    let got = slot_words(mem, s, threads);
    let bad_lanes = |ok: &dyn Fn(usize, u32) -> bool| -> Vec<String> {
        let bad: Vec<usize> = (0..threads).filter(|&t| !ok(t, got[t])).collect();
        let mut lines: Vec<String> = bad.iter().take(SHOWN).map(|&t| format!("    tid {t}: got {:#010x}", got[t])).collect();
        if bad.len() > SHOWN {
            lines.push(format!("    ... {} lanes out of policy in all", bad.len()));
        }
        lines
    };
    let lines = match policy {
        SlotPolicy::Exact => return None,
        SlotPolicy::Float32(exps) => {
            assert_eq!(exps.len(), threads, "{}: slot {s} needs one Float32Expect per thread", k.name);
            bad_lanes(&|t, g| exps[t].matches_under(cmp, g))
        }
        SlotPolicy::Float16(exps) => {
            assert_eq!(exps.len(), threads, "{}: slot {s} needs one Float16Expect per thread", k.name);
            bad_lanes(&|t, g| exps[t].matches_under(cmp, g))
        }
        SlotPolicy::Atomic(chk) => {
            let final_val = slot_words(mem, chk.final_slot, 1)[0];
            return verify_atomic_linearizable(chk, &got, final_val).err().map(|e| format!("    {e}"));
        }
    };
    (!lines.is_empty()).then(|| lines.join("\n"))
}

fn exact_slot_diff(s: usize, a: &[u8], b: &[u8]) -> Option<String> {
    let (x, y) = (slot_words(a, s, super::kernels::STRIDE), slot_words(b, s, super::kernels::STRIDE));
    let bad: Vec<usize> = (0..x.len()).filter(|&i| x[i] != y[i]).collect();
    let mut lines: Vec<String> = bad.iter().take(SHOWN).map(|&i| format!("    tid {i}: got {:#010x}, want {:#010x}", x[i], y[i])).collect();
    if bad.len() > SHOWN {
        lines.push(format!("    ... {} words differ in all", bad.len()));
    }
    (!bad.is_empty()).then(|| lines.join("\n"))
}

fn changed_input_word(mem: &[u8], initial: &[u8]) -> Option<(usize, u32, u32)> {
    let (got, want) = (words(mem), words(initial));
    (0..IN_WORDS).find(|&i| got[i] != want[i]).map(|i| (i, got[i], want[i]))
}

pub(crate) struct PolicyVerdict<'a> {
    pub(crate) failures: Vec<String>,
    pub(crate) read_back: Vec<&'a GpuInfo>,
}

/// `runs` come from `run_everywhere(_, RunContract::PerDevice)`: float rows on each run are held under `device_float_compare`, the reference under `Strict`.
pub(crate) fn policy_verdict<'a>(k: &Kernel, policies_per_variant: &[Vec<SlotPolicy>], refs: &[Vec<u8>], runs: &'a [GpuRun]) -> PolicyVerdict<'a> {
    let mut failures = Vec::new();
    let mut complete: Vec<(&GpuRun, Vec<&[u8]>)> = Vec::new();
    for r in runs {
        let shader = match &r.shader {
            Ok(s) => s,
            Err(e) => {
                failures.push(format!("{} on {}: {e}", k.name, r.info.label()));
                continue;
            }
        };
        if r.outputs.len() != k.variants.len() {
            failures.push(format!("{} on {}: {} readbacks for {} variants", k.name, r.info.label(), r.outputs.len(), k.variants.len()));
        }
        let mut got_all = Vec::new();
        for (v, out) in k.variants.iter().zip(&r.outputs) {
            match out {
                Ok(got) => got_all.push(got.as_slice()),
                Err(e) => failures.push(format!("{} [{}] on {}: dispatch failed: {e}", k.name, v.name, r.info.label())),
            }
        }
        if shader.required_subgroup_size.is_some_and(|s| s != r.info.host_wave()) {
            failures.push(format!("{} on {}: translated for subgroup {:?}", k.name, r.info.label(), shader.required_subgroup_size));
        }
        if got_all.len() == k.variants.len() {
            complete.push((r, got_all));
        }
    }
    for (vi, v) in k.variants.iter().enumerate() {
        let initial = k.memory(v);
        if let Some((i, got, want)) = changed_input_word(&refs[vi], &initial) {
            failures.push(format!("{} [{}]: the reference evaluator changed input word {i}: got {got:#010x}, want {want:#010x}", k.name, v.name));
        }
        for (s, policy) in policies_per_variant[vi].iter().enumerate() {
            if let Some(why) = policy_failure(k, s, policy, FloatCompare::Strict, &refs[vi]) {
                failures.push(format!("{} [{}] slot `{}`: the reference evaluator is outside the policy:\n{why}", k.name, v.name, k.slots[s]));
            }
        }
        for (r, got_all) in &complete {
            let got = got_all[vi];
            if let Some((i, got, want)) = changed_input_word(got, &initial) {
                failures.push(format!("{} [{}] on {}: input word {i} changed: got {got:#010x}, want {want:#010x}", k.name, v.name, r.info.label()));
            }
            for (s, policy) in policies_per_variant[vi].iter().enumerate() {
                let why = match policy {
                    SlotPolicy::Exact => exact_slot_diff(s, got, &refs[vi]),
                    _ => policy_failure(k, s, policy, device_float_compare(&r.info), got),
                };
                if let Some(why) = why {
                    failures.push(format!("{} [{}] on {} slot `{}` violates its policy:\n{why}", k.name, v.name, r.info.label(), k.slots[s]));
                }
            }
        }
        for (i, (a, xs)) in complete.iter().enumerate() {
            for (b, ys) in &complete[i + 1..] {
                for (s, policy) in policies_per_variant[vi].iter().enumerate() {
                    if matches!(policy, SlotPolicy::Exact)
                        && let Some(why) = exact_slot_diff(s, xs[vi], ys[vi])
                    {
                        failures.push(format!("{} [{}] slot `{}`: {} and {} disagree:\n{why}", k.name, v.name, k.slots[s], a.info.label(), b.info.label()));
                    }
                }
            }
        }
    }
    PolicyVerdict { failures, read_back: complete.iter().map(|(r, _)| &r.info).collect() }
}

pub fn check_with_policy(k: &Kernel, policies_per_variant: &[Vec<SlotPolicy>]) {
    assert_decodes(k);
    assert_eq!(policies_per_variant.len(), k.variants.len(), "{}: one policy list per variant", k.name);
    for (v, policies) in k.variants.iter().zip(policies_per_variant) {
        assert_eq!(policies.len(), k.slots.len(), "{} [{}]: one policy per output slot", k.name, v.name);
    }
    let refs: Vec<Vec<u8>> = k.variants.iter().map(|v| reference(k, v)).collect();
    let runs = run_everywhere(k, RunContract::PerDevice);
    report(k, &runs);
    assert!(!runs.is_empty(), "{}: no hardware Vulkan GPU ran the kernel ({:?})", k.name, host().skipped);
    let verdict = policy_verdict(k, policies_per_variant, &refs, &runs);
    assert!(verdict.failures.is_empty(), "{} failed:\n{}", k.name, verdict.failures.join("\n"));
    assert_dual_gpu_if_required(&verdict.read_back, k.name);
}
