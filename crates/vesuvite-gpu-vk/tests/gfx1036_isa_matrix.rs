#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

#[allow(dead_code)]
#[path = "shader_math_oracle/asm.rs"]
mod asm;
#[allow(dead_code)]
#[path = "shader_math_oracle/container.rs"]
mod container;
#[allow(dead_code)]
#[path = "shader_math_oracle/gpu.rs"]
mod gpu;
#[allow(dead_code)]
#[path = "shader_math_oracle/gpu_gfx.rs"]
mod gpu_gfx;

#[path = "gfx1036_isa_matrix/manifest.rs"]
mod manifest;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/types.rs"]
mod types;
#[cfg(test)]
#[path = "gfx1036_isa_matrix/types_tests.rs"]
mod types_tests;

#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/accounting.rs"]
mod accounting;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/buffer.rs"]
mod buffer;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/capture.rs"]
mod capture;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/compare.rs"]
mod compare;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/container_abi.rs"]
mod container_abi;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/control.rs"]
mod control;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/corpus_cells.rs"]
mod corpus_cells;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/descriptors.rs"]
mod descriptors;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/dpp_sdwa.rs"]
mod dpp_sdwa;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/drm_bo.rs"]
mod drm_bo;
#[cfg(test)]
#[path = "gfx1036_isa_matrix/drm_bo_tests.rs"]
mod drm_bo_tests;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/drm_ffi.rs"]
mod drm_ffi;
#[cfg(test)]
#[path = "gfx1036_isa_matrix/drm_ffi_tests.rs"]
mod drm_ffi_tests;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/ds.rs"]
mod ds;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/gfx_draw.rs"]
mod gfx_draw;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/gfx_expected.rs"]
mod gfx_expected;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/gfx_opcodes.rs"]
mod gfx_opcodes;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/gfx_resources.rs"]
mod gfx_resources;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/image_inputs.rs"]
mod image_inputs;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/inputs.rs"]
mod inputs;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/kernel_gen.rs"]
mod kernel_gen;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/linear_image.rs"]
mod linear_image;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/mimg.rs"]
mod mimg;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/modifiers.rs"]
mod modifiers;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/pm4.rs"]
mod pm4;
#[cfg(test)]
#[path = "gfx1036_isa_matrix/pm4_tests.rs"]
mod pm4_tests;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/pm4_runner.rs"]
mod pm4_runner;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/report.rs"]
mod report;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/resources.rs"]
mod resources;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/salu.rs"]
mod salu;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/selector.rs"]
mod selector;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/smem.rs"]
mod smem;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/supplemental.rs"]
mod supplemental;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/valu.rs"]
mod valu;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/vk_bindings.rs"]
mod vk_bindings;
#[allow(dead_code)]
#[path = "gfx1036_isa_matrix/vk_runner.rs"]
mod vk_runner;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Instant;

use accounting::{Ledger, TARGETS, TargetCounts, collect_all_enabled};
use compare::{CompareResult, MismatchRecord};
use types::{
    Case, CaseId, CellKey, Census, CensusEncoding, ComputeRunner, Exclusion, ExecutionKey, Failure,
    FailurePhase, GraphicsCase, HwStage, ManifestEntry, Outcome, PrecisionRule, Readback,
    RegionName, Route, StagePinStatus, Target, VariantId, Wave, Witness,
};
use vk_runner::{FpEnvReport, VkComputeRunner, VkComputeSet};

const DEFAULT_REPORT_DIR: &str = "/opt/vesuvite-lab/gfx1036-isa-matrix/";
const GFX_TARGETS: [Target; 3] = [Target::Radv64, Target::Radv32, Target::Rtx4090_32];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ComputeRoute {
    DppSdwa,
    Valu,
    Salu,
    Control,
    Buffer,
    Smem,
    Ds,
    Mimg,
}

fn is_dpp_or_sdwa(key: &CellKey) -> bool {
    key.modifiers
        .iter()
        .any(|m| m == "sdwa" || m == "dpp8" || m.starts_with("dpp16:"))
}

impl ComputeRoute {
    fn for_key(key: &CellKey) -> Option<Self> {
        use CensusEncoding::*;
        match key.encoding {
            Vop1 | Vop2 | Vopc if is_dpp_or_sdwa(key) => Some(Self::DppSdwa),
            Vop1 | Vop2 | Vopc | Vop3 | Vop3p => Some(Self::Valu),
            Sop1 | Sop2 | Sopc | Sopk => Some(Self::Salu),
            Sopp => Some(Self::Control),
            Mubuf | Mtbuf | Flat => Some(Self::Buffer),
            Smem => Some(Self::Smem),
            Ds => Some(Self::Ds),
            Mimg => Some(Self::Mimg),
            Exp | Vintrp => None,
        }
    }

    fn is_memory_or_image(self) -> bool {
        matches!(self, Self::Buffer | Self::Smem | Self::Ds | Self::Mimg)
    }
}

fn build_compute_case(id: CaseId, witness: &Witness) -> Result<Case, Failure> {
    match ComputeRoute::for_key(&witness.key) {
        Some(ComputeRoute::DppSdwa) => dpp_sdwa::emit_dpp_sdwa_case(id, witness),
        Some(ComputeRoute::Valu) => valu::emit_valu_case(id, witness),
        Some(ComputeRoute::Salu) => salu::emit_salu_case(id, witness),
        Some(ComputeRoute::Control) => control::emit_control_case(id, witness),
        Some(ComputeRoute::Buffer) => buffer::emit_buffer_case(id, witness),
        Some(ComputeRoute::Smem) => smem::emit_smem_case(id, witness),
        Some(ComputeRoute::Ds) => ds::emit_ds_case(id, witness),
        Some(ComputeRoute::Mimg) => mimg::emit_mimg_case(id, witness),
        None => Err(Failure {
            phase: FailurePhase::Generate,
            target: None,
            case: Some(id),
            detail: format!("unroutable compute encoding {:?}", witness.key),
            is_gpu_fault: false,
        }),
    }
}

fn load_verified_corpus() -> Census {
    let m = manifest::manifest();
    let census = corpus_cells::extract_default_corpus().expect("extract default corpus");
    corpus_cells::verify_corpus_against_manifest(&census, m)
        .expect("verify corpus against manifest");
    census
}

fn compute_vk_targets(entry: &ManifestEntry, guest: Wave) -> Vec<Target> {
    let mut targets = Vec::with_capacity(3);
    if guest == Wave::W64 || manifest::guest32_on_radv64(entry) {
        targets.push(Target::Radv64);
    }
    targets.push(Target::Radv32);
    targets.push(Target::Rtx4090_32);
    targets
}

fn vk_runner_ref(vk: &VkComputeSet, target: Target) -> &VkComputeRunner {
    match target {
        Target::Radv64 => &vk.radv64,
        Target::Radv32 => &vk.radv32,
        Target::Rtx4090_32 => &vk.rtx4090_32,
        Target::RawGfx1036 => unreachable!("RawGfx1036 is not a Vulkan target"),
    }
}

fn vk_runner_mut(vk: &mut VkComputeSet, target: Target) -> &mut VkComputeRunner {
    match target {
        Target::Radv64 => &mut vk.radv64,
        Target::Radv32 => &mut vk.radv32,
        Target::Rtx4090_32 => &mut vk.rtx4090_32,
        Target::RawGfx1036 => unreachable!("RawGfx1036 is not a Vulkan target"),
    }
}

fn reap_graphics_target(vk: &VkComputeSet, target: Target) {
    let runner = vk_runner_ref(vk, target);
    let _ = gfx_resources::reap_pending_locked(runner.gpu);
}

fn reap_all_graphics(vk: &VkComputeSet) {
    for target in GFX_TARGETS {
        reap_graphics_target(vk, target);
    }
}

fn run_vk_graphics(
    vk: &VkComputeSet,
    target: Target,
    case: &GraphicsCase,
) -> Result<Readback, Failure> {
    let runner = vk_runner_ref(vk, target);
    let mut gpu = runner.gpu.lock().map_err(|_| Failure {
        phase: FailurePhase::Submit,
        target: Some(target),
        case: Some(case.id),
        detail: "GPU mutex poisoned".into(),
        is_gpu_fault: true,
    })?;
    gfx_draw::run_graphics_case(&mut gpu, case, target)
}

fn expected_graphics_readback(case: &GraphicsCase) -> Readback {
    let pixels = (case.width * case.height) as usize;
    let is_null = case.key.modifiers.iter().any(|m| m == "null");
    let mut regions = BTreeMap::new();
    regions.insert(RegionName::ColorTarget, vec![0u8; pixels * 16]);
    if case.depth_attachment {
        regions.insert(RegionName::DepthTarget, vec![0u8; pixels * 4]);
    }
    if is_null {
        regions.insert(RegionName::Output, vec![0u8; pixels * 4]);
    }
    for pixel in &case.expected_pixels {
        let lane = (pixel.y * case.width + pixel.x) as usize;
        if let Some(color_buf) = regions.get_mut(&RegionName::ColorTarget) {
            for (ch, &val) in pixel.color.iter().enumerate() {
                if (pixel.channel_mask >> ch) & 1 != 0 {
                    let at = lane * 16 + ch * 4;
                    color_buf[at..at + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
        }
        if let Some(depth) = pixel.depth_bits
            && let Some(depth_buf) = regions.get_mut(&RegionName::DepthTarget)
        {
            let at = lane * 4;
            depth_buf[at..at + 4].copy_from_slice(&depth.to_le_bytes());
        }
        if is_null && let Some(out_buf) = regions.get_mut(&RegionName::Output) {
            let val = if pixel.x + pixel.y + 1 < case.width {
                types::COMPLETION_SENTINEL
            } else {
                0
            };
            let at = lane * 4;
            out_buf[at..at + 4].copy_from_slice(&val.to_le_bytes());
        }
    }
    Readback {
        regions,
        stage_pins: BTreeMap::new(),
        compiler: None,
    }
}

fn target_policies(vk: &VkComputeSet) -> BTreeMap<Target, selector::FloatCompare> {
    BTreeMap::from([
        (Target::Radv64, vk.radv64.float_compare()),
        (Target::Radv32, vk.radv32.float_compare()),
        (Target::Rtx4090_32, vk.rtx4090_32.float_compare()),
    ])
}

fn policy_of(policies: &BTreeMap<Target, selector::FloatCompare>, target: Target) -> selector::FloatCompare {
    policies.get(&target).copied().unwrap_or(selector::FloatCompare::Strict)
}

fn verify_graphics_against_oracle(
    case: &GraphicsCase,
    actual: &Readback,
    policy: selector::FloatCompare,
) -> CompareResult {
    let analytical_errors = gfx_expected::verify_graphics_readback(case, actual);
    let expected_rb = expected_graphics_readback(case);
    let mut cmp = compare::compare_observations_with(
        policy,
        &case.key,
        &case.observations,
        &expected_rb,
        None,
        actual,
    );
    if !analytical_errors.is_empty() && cmp.mismatches.is_empty() {
        for err in analytical_errors {
            cmp.mismatches.push(MismatchRecord {
                field: "graphics_verify".into(),
                lane: 0,
                component: 0,
                ref_bits: None,
                actual_bits: None,
                ulp_delta: None,
                rule: PrecisionRule::ExactBits,
                reason: err,
            });
        }
    }
    cmp
}

fn check_graphics_cross_target(
    case: &GraphicsCase,
    readbacks: &BTreeMap<Target, Readback>,
    per_target_cmp: &mut BTreeMap<Target, CompareResult>,
    policies: &BTreeMap<Target, selector::FloatCompare>,
) -> Vec<String> {
    let mut notes = Vec::new();
    for (a, b) in [
        (Target::Radv64, Target::Radv32),
        (Target::Radv64, Target::Rtx4090_32),
        (Target::Radv32, Target::Rtx4090_32),
    ] {
        let (Some(rb_a), Some(rb_b)) = (readbacks.get(&a), readbacks.get(&b)) else {
            continue;
        };
        let cross = compare::compare_observations_with(
            policy_of(policies, b),
            &case.key,
            &case.observations,
            rb_a,
            None,
            rb_b,
        );
        if cross.mismatches.is_empty() {
            continue;
        }
        notes.push(format!(
            "cell {} ({:?}) cross-target {a:?} != {b:?}: {} mismatches (first: {:?})",
            case.id.cell.0,
            case.key,
            cross.mismatches.len(),
            cross.mismatches[0],
        ));
        let a_clean = per_target_cmp
            .get(&a)
            .is_some_and(|c| c.mismatches.is_empty());
        let b_clean = per_target_cmp
            .get(&b)
            .is_some_and(|c| c.mismatches.is_empty());
        if a_clean && b_clean {
            if let Some(target_cmp) = per_target_cmp.get_mut(&b) {
                for mut m in cross.mismatches {
                    m.reason = format!("cross-target {a:?} vs {b:?}: {}", m.reason);
                    target_cmp.mismatches.push(m);
                }
            }
        }
    }
    notes
}

fn outcome_for_failure(err: &Failure) -> Outcome {
    if err.is_gpu_fault {
        return Outcome::GpuFault(err.to_string());
    }
    match err.phase {
        FailurePhase::Translate | FailurePhase::SpirvVal => {
            Outcome::TranslationRefused(err.to_string())
        }
        FailurePhase::Readback => Outcome::DispatchedReadbackFailed(err.to_string()),
        FailurePhase::FpEnv => Outcome::FpEnvironmentMismatch(err.to_string()),
        FailurePhase::Compare => Outcome::Mismatch(err.to_string()),
        _ => Outcome::Unhandled(err.to_string()),
    }
}

fn record_target_failure(ledger: &mut Ledger, key: ExecutionKey, err: &Failure) {
    ledger
        .record_outcome(key, outcome_for_failure(err))
        .expect("record target failure outcome");
    if err.is_gpu_fault {
        ledger.mark_target_faulted(key.target, &err.detail);
    }
}

fn verify_radv_pci_bdf(raw: &drm_bo::DeviceIdentity, vk: &VkComputeSet) -> Result<(), Failure> {
    for (target, meta) in [
        (Target::Radv64, &vk.radv64.meta),
        (Target::Radv32, &vk.radv32.meta),
    ] {
        if meta.pci_bdf.as_deref() != Some(raw.pci_bdf.as_str()) {
            return Err(Failure {
                phase: FailurePhase::Preflight,
                target: Some(target),
                case: None,
                detail: format!(
                    "{target:?} PCI BDF {:?} does not match raw gfx1036 PCI BDF {:?}",
                    meta.pci_bdf, raw.pci_bdf
                ),
                is_gpu_fault: false,
            });
        }
    }
    Ok(())
}

fn record_compute_comparison(
    ledger: &mut Ledger,
    fp_env: &FpEnvReport,
    key: ExecutionKey,
    cmp: &CompareResult,
) -> bool {
    if let Some(fp_reason) = fp_env.target_error(key.target) {
        ledger
            .record_fp_diagnostic_comparison(key, &fp_reason, cmp)
            .expect("record FP diagnostic comparison");
        return true;
    }
    let failed = !cmp.mismatches.is_empty();
    ledger
        .record_comparison(key, cmp)
        .expect("record compute comparison");
    failed
}

fn compare_against_peers(
    case: &Case,
    target: Target,
    rb: &Readback,
    peers: &[(Target, &Readback)],
    policies: &BTreeMap<Target, selector::FloatCompare>,
    denorm_alt: Option<&Readback>,
) -> CompareResult {
    let mut combined = CompareResult::default();
    let target_policy = policy_of(policies, target);
    for &(peer, peer_rb) in peers {
        let peer_policy = policy_of(policies, peer);
        let cmp = match (target_policy, peer_policy) {
            (selector::FloatCompare::NvObservation, _) => {
                compare::compare_readbacks_with(target_policy, case, peer_rb, denorm_alt, rb)
            }
            (selector::FloatCompare::Strict, selector::FloatCompare::NvObservation) => {
                compare::compare_readbacks_with(peer_policy, case, rb, denorm_alt, peer_rb)
            }
            _ => compare::compare_readbacks(case, peer_rb, rb),
        };
        combined.tolerated_nonzero_ulps += cmp.tolerated_nonzero_ulps;
        combined.max_tolerated_ulp = combined.max_tolerated_ulp.max(cmp.max_tolerated_ulp);
        if !cmp.mismatches.is_empty() {
            for mut m in cmp.mismatches {
                m.reason = format!("cross-target {target:?} vs {peer:?}: {}", m.reason);
                combined.mismatches.push(m);
            }
            break;
        }
    }
    combined
}

fn record_unsupported_isa_cross_target(
    ledger: &mut Ledger,
    fp_env: &FpEnvReport,
    case: &Case,
    readbacks: &BTreeMap<Target, Readback>,
    policies: &BTreeMap<Target, selector::FloatCompare>,
    denorm_alt: Option<&Readback>,
) -> bool {
    let mut any_failed = false;
    for (&target, rb) in readbacks {
        let key = ExecutionKey {
            cell: case.id.cell,
            guest: case.id.guest,
            variant: case.id.variant,
            target,
        };
        let all_peers: Vec<(Target, &Readback)> = readbacks
            .iter()
            .filter(|&(&peer, _)| peer != target)
            .map(|(&peer, peer_rb)| (peer, peer_rb))
            .collect();
        if let Some(fp_reason) = fp_env.target_error(target) {
            if all_peers.is_empty() {
                ledger
                    .record_outcome(
                        key,
                        Outcome::FpEnvironmentMismatch(format!("fp_env_mismatch: {fp_reason}")),
                    )
                    .expect("record FP diagnostic outcome");
            } else {
                let cmp = compare_against_peers(case, target, rb, &all_peers, policies, denorm_alt);
                ledger
                    .record_fp_diagnostic_comparison(key, &fp_reason, &cmp)
                    .expect("record FP diagnostic comparison");
            }
            any_failed = true;
            continue;
        }
        if all_peers.is_empty() {
            ledger
                .record_outcome(key, Outcome::Executed)
                .expect("record uncompared Vulkan execution");
            any_failed = true;
            continue;
        }
        let admitted_peers: Vec<(Target, &Readback)> = all_peers
            .iter()
            .copied()
            .filter(|&(peer, _)| fp_env.target_error(peer).is_none())
            .collect();
        if admitted_peers.is_empty() {
            let cmp = compare_against_peers(case, target, rb, &all_peers, policies, denorm_alt);
            let peer_reasons: Vec<String> = all_peers
                .iter()
                .map(|&(peer, _)| {
                    let err = fp_env
                        .target_error(peer)
                        .unwrap_or_else(|| "unprobed".to_owned());
                    format!("{peer:?}: {err}")
                })
                .collect();
            let reason = format!(
                "no FP-admitted peer reference ({})",
                peer_reasons.join("; ")
            );
            ledger
                .record_fp_diagnostic_comparison(key, &reason, &cmp)
                .expect("record uncertified peer diagnostic comparison");
            any_failed = true;
            continue;
        }
        let cmp = compare_against_peers(case, target, rb, &admitted_peers, policies, denorm_alt);
        if !cmp.mismatches.is_empty() {
            any_failed = true;
        }
        ledger
            .record_comparison(key, &cmp)
            .expect("record compute comparison");
    }
    any_failed
}

fn report_out_dir() -> PathBuf {
    std::env::var_os("VSV_ISA_MATRIX_OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_REPORT_DIR))
}

fn print_fp_env_report(fp: &FpEnvReport) {
    let mut probe_names = BTreeSet::new();
    for probes in fp.bits.values() {
        for name in probes.keys() {
            probe_names.insert(name.as_str());
        }
    }
    println!(
        "fp_environment (passed={}, float_mode={:#04x}, dx10_clamp={}, ieee_mode={}):",
        fp.passed,
        types::RAW_FLOAT_MODE,
        types::RAW_DX10_CLAMP,
        types::RAW_IEEE_MODE,
    );
    for name in probe_names {
        let mut cells = Vec::with_capacity(TARGETS.len());
        for target in TARGETS {
            let summary = fp.bits.get(&target).and_then(|m| m.get(name)).map_or_else(
                || "-".to_owned(),
                |lanes| {
                    let first = lanes.first().copied().unwrap_or(0);
                    let uniform = lanes.iter().all(|&v| v == first);
                    if uniform {
                        format!("{first:#018x}")
                    } else {
                        format!("{first:#018x} (varies/{})", lanes.len())
                    }
                },
            );
            cells.push(format!("{target:?}={summary}"));
        }
        println!("  {name:<30} {}", cells.join("  "));
    }
    for (target, controls) in &fp.spirv {
        println!(
            "  spirv {target:?}: exec_modes={:?} caps={} decs={:?}",
            controls.execution_modes,
            controls.capabilities.len(),
            controls.decorations,
        );
    }
    for (target, status) in &fp.per_target_status {
        match status {
            Ok(()) => println!("  status {target:?}: OK"),
            Err(err) => println!("  status {target:?}: FAIL ({err})"),
        }
    }
}

fn print_target_table(counts: &BTreeMap<Target, TargetCounts>, targets: &[Target]) {
    println!(
        "{:<12} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>8}",
        "Target",
        "expected",
        "executed",
        "compared",
        "raw_unsup",
        "skipped",
        "failed",
        "tol_ulps",
        "max_ulp"
    );
    for &target in targets {
        let c = counts.get(&target).cloned().unwrap_or_default();
        println!(
            "{:<12} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>8}",
            format!("{target:?}"),
            c.expected,
            c.executed,
            c.compared,
            c.raw_unsupported,
            c.skipped,
            c.failed,
            c.tolerated_nonzero_ulps,
            c.max_tolerated_ulp,
        );
    }
}

fn print_stage_pins(pins: &BTreeMap<(Target, HwStage), StagePinStatus>) {
    println!("stage_pins:");
    for ((target, stage), pin) in pins {
        println!(
            "  {target:?}.{stage:?}: requested={:?} supported={} applied={:?} note={}",
            pin.requested, pin.supported, pin.applied, pin.note,
        );
    }
}

fn finalize_and_write_report(ledger: &Ledger, data: &report::ReportData) {
    let counts = ledger.target_counts();
    print_target_table(&counts, &TARGETS);
    print_stage_pins(&data.stage_pins);
    report::write_reports(ledger, data).expect("write atomic matrix reports");
    println!("reports written to {}", report_out_dir().display());
}

#[test]
fn route_table_covers_every_manifest_entry_partition() {
    let m = manifest::manifest();
    let mut alu_control = 0usize;
    let mut mem_lds_image = 0usize;
    let mut graphics = 0usize;
    let mut graphics_names = BTreeSet::new();
    let mut excluded_header_vnop = 0usize;
    let mut excluded_bvh = 0usize;
    let mut dpp_sdwa_count = 0usize;

    for entry in m.entries() {
        match entry.route {
            Route::Compute => {
                let route = ComputeRoute::for_key(&entry.key)
                    .unwrap_or_else(|| panic!("unrouted compute entry {:?}", entry.key));
                if route == ComputeRoute::DppSdwa {
                    dpp_sdwa_count += 1;
                }
                if route.is_memory_or_image() {
                    mem_lds_image += 1;
                } else {
                    alu_control += 1;
                }
            }
            Route::Graphics(stage) => {
                assert!(matches!(stage, HwStage::Vs | HwStage::Ms | HwStage::Ps));
                graphics += 1;
                graphics_names.insert(entry.key.name.as_str());
            }
            Route::Excluded(Exclusion::HeaderVnop) => excluded_header_vnop += 1,
            Route::Excluded(Exclusion::Bvh) => excluded_bvh += 1,
        }
    }

    assert_eq!(alu_control, 821);
    assert_eq!(mem_lds_image, 394);
    assert_eq!(alu_control + mem_lds_image, 1_215);
    assert!(dpp_sdwa_count > 0);
    assert_eq!(graphics, 46);
    assert_eq!(graphics_names.len(), 20);
    assert_eq!(excluded_header_vnop, 8);
    assert_eq!(excluded_bvh, 2);
    assert_eq!(excluded_header_vnop + excluded_bvh, 10);
    assert_eq!(
        alu_control + mem_lds_image + graphics + excluded_header_vnop + excluded_bvh,
        1_271
    );

    let dummy_id = CaseId {
        cell: types::CellId(0),
        guest: Wave::W64,
        variant: VariantId::Baseline,
    };
    for encoding in [CensusEncoding::Exp, CensusEncoding::Vintrp] {
        let witness = Witness {
            key: CellKey {
                encoding,
                name: "non_compute".into(),
                modifiers: Vec::new(),
            },
            opcode: 0,
            words: Vec::new(),
            stage: HwStage::Ps,
            wave: Wave::W64,
            hash: 0,
            offset: 0,
        };
        let err = build_compute_case(dummy_id, &witness)
            .expect_err("non-compute encoding must fail compute routing");
        assert_eq!(err.phase, FailurePhase::Generate);
        assert_eq!(err.case, Some(dummy_id));
    }

    for case in gfx_opcodes::fixtures() {
        let rb = expected_graphics_readback(&case);
        assert!(
            verify_graphics_against_oracle(&case, &rb, selector::FloatCompare::Strict)
                .mismatches
                .is_empty()
        );
        let readbacks = BTreeMap::from([
            (Target::Radv64, rb.clone()),
            (Target::Radv32, rb.clone()),
            (Target::Rtx4090_32, rb),
        ]);
        let mut per_target = BTreeMap::from([
            (Target::Radv64, CompareResult::default()),
            (Target::Radv32, CompareResult::default()),
            (Target::Rtx4090_32, CompareResult::default()),
        ]);
        assert!(
            check_graphics_cross_target(&case, &readbacks, &mut per_target, &BTreeMap::new())
                .is_empty()
        );
    }

    let removed_count = m
        .entries()
        .iter()
        .filter(|e| {
            e.route == Route::Compute && types::raw_isa_unsupported_on_gfx1036(&e.key).is_some()
        })
        .count();
    assert_eq!(removed_count, 24);

    let readback_err = Failure {
        phase: FailurePhase::Readback,
        target: Some(Target::RawGfx1036),
        case: Some(dummy_id),
        detail: "corrupted guard".into(),
        is_gpu_fault: false,
    };
    assert!(matches!(
        outcome_for_failure(&readback_err),
        Outcome::DispatchedReadbackFailed(_)
    ));

    let mut ledger = Ledger::new(m);
    let sample_key = ExecutionKey {
        cell: types::CellId(0),
        guest: Wave::W64,
        variant: VariantId::Baseline,
        target: Target::Rtx4090_32,
    };
    let mut fp_env = FpEnvReport::default();
    fp_env
        .per_target_status
        .insert(Target::Rtx4090_32, Err("subnormal mismatch".into()));
    assert!(record_compute_comparison(
        &mut ledger,
        &fp_env,
        sample_key,
        &CompareResult::default()
    ));
    assert!(matches!(
        ledger.rows().get(&sample_key),
        Some(Outcome::FpEnvironmentMismatch(_))
    ));
}

#[test]
fn unsupported_isa_requires_fp_admitted_peer_for_pass() {
    let m = manifest::manifest();
    let entry = m
        .entries()
        .iter()
        .find(|e| e.key.encoding == CensusEncoding::Vop2 && e.key.name == "v_mac_f32")
        .expect("manifest must contain VOP2 v_mac_f32");
    let make_case = |guest: Wave| Case {
        id: CaseId {
            cell: entry.id,
            guest,
            variant: VariantId::Baseline,
        },
        key: entry.key.clone(),
        code: Vec::new(),
        container: Vec::new(),
        target_pc: 0,
        launch: types::Launch {
            guest_wave: guest,
            threads: [guest.lanes(), 1, 1],
            groups: [1, 1, 1],
            vgpr_count: 16,
            sgpr_count: 16,
            lds_bytes: 0,
            user_sgpr_count: 8,
            float_mode: types::RAW_FLOAT_MODE,
            dx10_clamp: types::RAW_DX10_CLAMP,
            ieee_mode: types::RAW_IEEE_MODE,
        },
        resources: types::ResourcePlan::default(),
        observations: vec![types::Observation {
            id: "v.dst".into(),
            region: RegionName::Output,
            lane: 0,
            component: 0,
            byte_offset: capture::vgpr_slot_offset(0),
            kind: types::ValueKind::Bits32,
            precision: PrecisionRule::ExactBits,
            mask: u64::from(u32::MAX),
        }],
        representative: types::Representative {
            witness_hash: 0,
            witness_pc: 0,
            opcode: 0x1f,
            sources: Vec::new(),
            destinations: Vec::new(),
            modifier_values: BTreeMap::new(),
            generated_words_digest: [0; 32],
        },
        coverage_kind: "synthetic".into(),
    };
    let make_rb = |case: &Case, val: u32| {
        let mut out = capture::init_output_buffer(u32::from(capture::TOTAL_LANES));
        let tag = u32::from(case.id.cell.0);
        let active = case.launch.threads[0].min(u32::from(capture::TOTAL_LANES));
        for lane in 0..active {
            let mut put = |off: u32, word: u32| {
                let at = capture::lane_record_offset(lane as u16, off) as usize;
                out[at..at + 4].copy_from_slice(&word.to_le_bytes());
            };
            put(types::CASE_TAG_OFFSET, tag);
            put(types::LOCAL_ID_OFFSET, lane);
            put(types::COMPLETION_OFFSET, types::COMPLETION_SENTINEL);
            put(types::POISON_OFFSET, types::POISON_SENTINEL);
            put(capture::vgpr_slot_offset(0), val);
        }
        Readback {
            regions: BTreeMap::from([(RegionName::Output, out)]),
            stage_pins: BTreeMap::new(),
            compiler: None,
        }
    };

    let w32_case = make_case(Wave::W32);
    let equal_two_peer = BTreeMap::from([
        (Target::Radv32, make_rb(&w32_case, 0x3f80_0000)),
        (Target::Rtx4090_32, make_rb(&w32_case, 0x3f80_0000)),
    ]);

    let mut ledger = Ledger::new(m);
    let mut fp_rtx_failed = FpEnvReport::default();
    fp_rtx_failed
        .per_target_status
        .insert(Target::Radv32, Ok(()));
    fp_rtx_failed
        .per_target_status
        .insert(Target::Rtx4090_32, Err("f32 subnormal FTZ".into()));
    assert!(record_unsupported_isa_cross_target(
        &mut ledger,
        &fp_rtx_failed,
        &w32_case,
        &equal_two_peer,
        &BTreeMap::new(),
        None,
    ));
    let k_radv32 = ExecutionKey {
        cell: entry.id,
        guest: Wave::W32,
        variant: VariantId::Baseline,
        target: Target::Radv32,
    };
    let k_rtx = ExecutionKey {
        cell: entry.id,
        guest: Wave::W32,
        variant: VariantId::Baseline,
        target: Target::Rtx4090_32,
    };
    assert!(matches!(
        ledger.rows().get(&k_radv32),
        Some(Outcome::FpEnvironmentMismatch(msg)) if msg.contains("no FP-admitted peer")
    ));
    assert!(matches!(
        ledger.rows().get(&k_rtx),
        Some(Outcome::FpEnvironmentMismatch(_))
    ));
    let counts = ledger.target_counts();
    assert_eq!(counts[&Target::Radv32].executed, 1);
    assert_eq!(counts[&Target::Radv32].compared, 0);
    assert_eq!(
        counts[&Target::Radv32].failed,
        counts[&Target::Radv32].expected
    );
    assert_eq!(counts[&Target::Rtx4090_32].executed, 1);
    assert_eq!(counts[&Target::Rtx4090_32].compared, 0);
    assert_eq!(
        counts[&Target::Rtx4090_32].failed,
        counts[&Target::Rtx4090_32].expected
    );

    let mut ledger_unprobed = Ledger::new(m);
    let mut fp_rtx_unprobed = FpEnvReport::default();
    fp_rtx_unprobed
        .per_target_status
        .insert(Target::Radv32, Ok(()));
    assert!(record_unsupported_isa_cross_target(
        &mut ledger_unprobed,
        &fp_rtx_unprobed,
        &w32_case,
        &equal_two_peer,
        &BTreeMap::new(),
        None,
    ));
    assert!(matches!(
        ledger_unprobed.rows().get(&k_radv32),
        Some(Outcome::FpEnvironmentMismatch(msg)) if msg.contains("no FP-admitted peer")
    ));
    assert_eq!(ledger_unprobed.target_counts()[&Target::Radv32].compared, 0);

    let mut ledger_both_ok = Ledger::new(m);
    let mut fp_both_ok = FpEnvReport::default();
    fp_both_ok.per_target_status.insert(Target::Radv32, Ok(()));
    fp_both_ok
        .per_target_status
        .insert(Target::Rtx4090_32, Ok(()));
    assert!(!record_unsupported_isa_cross_target(
        &mut ledger_both_ok,
        &fp_both_ok,
        &w32_case,
        &equal_two_peer,
        &BTreeMap::new(),
        None,
    ));
    assert_eq!(
        ledger_both_ok.rows().get(&k_radv32),
        Some(&Outcome::Compared)
    );
    assert_eq!(ledger_both_ok.rows().get(&k_rtx), Some(&Outcome::Compared));

    let w64_case = make_case(Wave::W64);
    let three_peer = BTreeMap::from([
        (Target::Radv64, make_rb(&w64_case, 0x3f80_0000)),
        (Target::Radv32, make_rb(&w64_case, 0x3f80_0000)),
        (Target::Rtx4090_32, make_rb(&w64_case, 0x4000_0000)),
    ]);
    let mut ledger_three = Ledger::new(m);
    let mut fp_radv_ok = FpEnvReport::default();
    fp_radv_ok.per_target_status.insert(Target::Radv64, Ok(()));
    fp_radv_ok.per_target_status.insert(Target::Radv32, Ok(()));
    fp_radv_ok
        .per_target_status
        .insert(Target::Rtx4090_32, Err("rtx fp diff".into()));
    assert!(record_unsupported_isa_cross_target(
        &mut ledger_three,
        &fp_radv_ok,
        &w64_case,
        &three_peer,
        &BTreeMap::new(),
        None,
    ));
    let k64_radv64 = ExecutionKey {
        cell: entry.id,
        guest: Wave::W64,
        variant: VariantId::Baseline,
        target: Target::Radv64,
    };
    let k64_radv32 = ExecutionKey {
        cell: entry.id,
        guest: Wave::W64,
        variant: VariantId::Baseline,
        target: Target::Radv32,
    };
    let k64_rtx = ExecutionKey {
        cell: entry.id,
        guest: Wave::W64,
        variant: VariantId::Baseline,
        target: Target::Rtx4090_32,
    };
    assert_eq!(
        ledger_three.rows().get(&k64_radv64),
        Some(&Outcome::Compared)
    );
    assert_eq!(
        ledger_three.rows().get(&k64_radv32),
        Some(&Outcome::Compared)
    );
    assert!(matches!(
        ledger_three.rows().get(&k64_rtx),
        Some(Outcome::FpEnvironmentMismatch(_))
    ));
    assert_eq!(ledger_three.mismatches(k64_rtx).len(), 1);
}

#[test]
#[ignore]
fn corpus_manifest() {
    let census = load_verified_corpus();
    assert_eq!(census.programs, corpus_cells::EXPECTED_PROGRAMS);
    assert_eq!(census.instructions, corpus_cells::EXPECTED_INSTRUCTIONS);
    assert_eq!(census.witnesses.len(), corpus_cells::EXPECTED_CELLS);
    assert_eq!(census.prefetch_count, corpus_cells::EXPECTED_PREFETCH_COUNT);
    assert_eq!(
        census.prefetch_at_0x18,
        corpus_cells::EXPECTED_PREFETCH_AT_0X18
    );
    assert_eq!(
        census.prefetch_at_0x1c,
        corpus_cells::EXPECTED_PREFETCH_AT_0X1C
    );
    println!(
        "corpus_manifest verified: programs={} instructions={} cells={} prefetches={} (0x18={}, 0x1c={})",
        census.programs,
        census.instructions,
        census.witnesses.len(),
        census.prefetch_count,
        census.prefetch_at_0x18,
        census.prefetch_at_0x1c,
    );
}

#[test]
#[ignore]
fn generated_cases() {
    let m = manifest::manifest();
    let census = load_verified_corpus();
    let mut alu_control_cells = 0usize;
    let mut mem_lds_image_cells = 0usize;
    let mut compute_cases = 0usize;
    let mut graphics_cases = 0usize;
    let mut graphics_names = BTreeSet::new();
    let mut excluded_cells = 0usize;
    let mut errors = Vec::new();

    for entry in m.entries() {
        match entry.route {
            Route::Compute => {
                match ComputeRoute::for_key(&entry.key) {
                    Some(route) if route.is_memory_or_image() => mem_lds_image_cells += 1,
                    Some(_) => alu_control_cells += 1,
                    None => {
                        errors.push(format!(
                            "unrouted compute cell {}: {:?}",
                            entry.id.0, entry.key
                        ));
                        continue;
                    }
                }
                let witness = &census.witnesses[&entry.key];
                for guest in [Wave::W64, Wave::W32] {
                    for variant in [VariantId::Baseline, VariantId::Directed] {
                        let id = CaseId {
                            cell: entry.id,
                            guest,
                            variant,
                        };
                        match build_compute_case(id, witness) {
                            Ok(case) => {
                                if case.id != id
                                    || case.key != entry.key
                                    || case.observations.is_empty()
                                {
                                    errors.push(format!(
                                        "invalid compute case metadata for cell {} {:?} {:?}",
                                        entry.id.0, guest, variant
                                    ));
                                } else {
                                    compute_cases += 1;
                                }
                            }
                            Err(err) => {
                                errors.push(format!(
                                    "cell {} ({:?}) {:?} {:?}: {err}",
                                    entry.id.0, entry.key, guest, variant
                                ));
                            }
                        }
                    }
                }
            }
            Route::Graphics(_) => {
                graphics_names.insert(entry.key.name.as_str());
                let witness = &census.witnesses[&entry.key];
                let id = CaseId {
                    cell: entry.id,
                    guest: Wave::W64,
                    variant: VariantId::GraphicsStage,
                };
                match gfx_opcodes::build_graphics_case(id, witness) {
                    Ok(case) => {
                        if case.id != id
                            || case.key != entry.key
                            || case.expected_pixels.is_empty()
                            || case.observations.is_empty()
                        {
                            errors.push(format!(
                                "invalid graphics case metadata for cell {} {:?}",
                                entry.id.0, entry.key
                            ));
                        } else {
                            graphics_cases += 1;
                        }
                    }
                    Err(err) => {
                        errors.push(format!(
                            "graphics cell {} ({:?}): {err}",
                            entry.id.0, entry.key
                        ));
                    }
                }
            }
            Route::Excluded(_) => {
                excluded_cells += 1;
            }
        }
    }

    println!(
        "generated_cases: compute={} (alu_control={} + mem_lds_image={}) -> {} cases; graphics={} ({} names); excluded={}; errors={}",
        alu_control_cells + mem_lds_image_cells,
        alu_control_cells,
        mem_lds_image_cells,
        compute_cases,
        graphics_cases,
        graphics_names.len(),
        excluded_cells,
        errors.len(),
    );
    assert!(
        errors.is_empty(),
        "{} generation errors (first 10): {:#?}",
        errors.len(),
        &errors[..errors.len().min(10)]
    );
    assert_eq!(alu_control_cells, 821);
    assert_eq!(mem_lds_image_cells, 394);
    assert_eq!(alu_control_cells + mem_lds_image_cells, 1_215);
    assert_eq!(compute_cases, 4_860);
    assert_eq!(graphics_cases, 46);
    assert_eq!(graphics_names.len(), 20);
    assert_eq!(excluded_cells, 10);
}

#[test]
#[ignore]
fn raw_self_test() {
    let mut raw = pm4_runner::RawGfx1036Runner::open().expect("open raw GFX1036 runner");
    let report = raw.run_self_tests().expect("run raw GFX1036 self-tests");
    println!("raw_self_test report:\n{report:#?}");
    assert!(
        report.all_passed(),
        "raw GFX1036 self-test did not pass all probes: {report:#?}"
    );
}

#[test]
#[ignore]
fn fp_environment() {
    let mut raw = pm4_runner::RawGfx1036Runner::open().expect("open raw GFX1036 runner");
    let preflight = raw.run_self_tests().expect("run raw GFX1036 self-tests");
    assert!(
        preflight.all_passed(),
        "raw GFX1036 preflight failed: {preflight:#?}"
    );
    let mut vk = vk_runner::open_all().expect("open Vulkan compute runners");
    verify_radv_pci_bdf(raw.identity(), &vk).expect("RADV and raw gfx1036 PCI BDF mismatch");
    let result = vk_runner::run_fp_environment_probes(&mut raw, &mut vk);
    print_fp_env_report(&vk.fp_env_report);
    let report = result.expect("FP environment probes failed");
    assert!(report.passed, "FP environment report marked not passed");
}

#[test]
#[ignore]
fn graphics_matrix() {
    let m = manifest::manifest();
    let census = load_verified_corpus();
    let vk = vk_runner::open_all().expect("open Vulkan runners");
    let _gfx_reap_guard = gfx_resources::ReapOnDrop::new(|| reap_all_graphics(&vk));
    let collect_all = collect_all_enabled();

    let expected_graphics_cells = m
        .entries()
        .iter()
        .filter(|e| matches!(e.route, Route::Graphics(_)))
        .count();
    let mut counts: BTreeMap<Target, TargetCounts> = GFX_TARGETS
        .into_iter()
        .map(|t| {
            (
                t,
                TargetCounts {
                    expected: expected_graphics_cells,
                    ..Default::default()
                },
            )
        })
        .collect();
    let mut stage_pins: BTreeMap<(Target, HwStage), StagePinStatus> = BTreeMap::new();
    let mut faulted: BTreeMap<Target, String> = BTreeMap::new();
    let mut failures: Vec<String> = Vec::new();
    let mut graphics_entries = 0usize;

    'cells: for entry in m.entries() {
        if !matches!(entry.route, Route::Graphics(_)) {
            continue;
        }
        graphics_entries += 1;
        let witness = &census.witnesses[&entry.key];
        let id = CaseId {
            cell: entry.id,
            guest: Wave::W64,
            variant: VariantId::GraphicsStage,
        };
        let case = match gfx_opcodes::build_graphics_case(id, witness) {
            Ok(case) => case,
            Err(err) => {
                for &target in &GFX_TARGETS {
                    counts.get_mut(&target).unwrap().failed += 1;
                }
                failures.push(format!(
                    "cell {} ({:?}) generate: {err}",
                    entry.id.0, entry.key
                ));
                if !collect_all {
                    break 'cells;
                }
                continue;
            }
        };

        let mut readbacks: BTreeMap<Target, Readback> = BTreeMap::new();
        let mut cell_failed = false;
        for &target in &GFX_TARGETS {
            let c = counts.get_mut(&target).unwrap();
            let step = gfx_resources::step_graphics_target(
                faulted.contains_key(&target),
                || reap_graphics_target(&vk, target),
                || run_vk_graphics(&vk, target, &case),
            );
            let Some(run_result) = step else {
                let reason = &faulted[&target];
                c.skipped += 1;
                c.failed += 1;
                cell_failed = true;
                failures.push(format!(
                    "cell {} ({:?}) {target:?}: blocked by prior fault ({reason})",
                    entry.id.0, entry.key
                ));
                continue;
            };
            match run_result {
                Ok(rb) => {
                    for (&stage, pin) in &rb.stage_pins {
                        if let Some(prev) = stage_pins.get(&(target, stage)) {
                            if (prev.requested, prev.supported, prev.applied)
                                != (pin.requested, pin.supported, pin.applied)
                            {
                                cell_failed = true;
                                failures.push(format!(
                                    "cell {} ({:?}) inconsistent stage pin {target:?}.{stage:?}: {prev:?} vs {pin:?}",
                                    entry.id.0, entry.key
                                ));
                            }
                        } else {
                            stage_pins.insert((target, stage), pin.clone());
                        }
                    }
                    readbacks.insert(target, rb);
                }
                Err(err) => {
                    c.failed += 1;
                    cell_failed = true;
                    if err.is_gpu_fault {
                        faulted.insert(target, err.detail.clone());
                    }
                    failures.push(format!(
                        "cell {} ({:?}) {target:?}: {err}",
                        entry.id.0, entry.key
                    ));
                    if !collect_all {
                        break;
                    }
                }
            }
        }

        let policies = target_policies(&vk);
        let mut per_target_cmp: BTreeMap<Target, CompareResult> = BTreeMap::new();
        for (&target, rb) in &readbacks {
            per_target_cmp.insert(
                target,
                verify_graphics_against_oracle(&case, rb, policy_of(&policies, target)),
            );
        }
        let cross_notes =
            check_graphics_cross_target(&case, &readbacks, &mut per_target_cmp, &policies);
        if !cross_notes.is_empty() {
            cell_failed = true;
            failures.extend(cross_notes);
        }

        for (&target, cmp) in &per_target_cmp {
            let c = counts.get_mut(&target).unwrap();
            c.executed += 1;
            c.compared += 1;
            if !cmp.mismatches.is_empty() {
                c.failed += 1;
                cell_failed = true;
                failures.push(format!(
                    "cell {} ({:?}) {target:?}: {} mismatches (first: {:?})",
                    entry.id.0,
                    entry.key,
                    cmp.mismatches.len(),
                    cmp.mismatches[0],
                ));
            }
        }
        if cell_failed && !collect_all {
            break 'cells;
        }
    }

    println!("graphics_matrix: cells={graphics_entries} (collect_all={collect_all})");
    print_target_table(&counts, &GFX_TARGETS);
    print_stage_pins(&stage_pins);
    if !failures.is_empty() {
        eprintln!(
            "graphics_matrix encountered {} failures:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }
    assert!(
        failures.is_empty(),
        "graphics_matrix failed with {} errors",
        failures.len()
    );
    assert_eq!(graphics_entries, 46);
    for &target in &GFX_TARGETS {
        let c = &counts[&target];
        assert_eq!(
            (c.expected, c.executed, c.compared, c.skipped, c.failed),
            (46, 46, 46, 0, 0),
            "unexpected graphics counts for {target:?}: {c:?}"
        );
    }
}

#[test]
#[ignore]
fn full_matrix() {
    let m = manifest::manifest();
    let census = load_verified_corpus();
    let collect_all = collect_all_enabled();
    let mut ledger = Ledger::new(m);
    let mut report_data =
        report::ReportData::new(&corpus_cells::default_corpus_path()).expect("init report data");

    let mut raw = match pm4_runner::RawGfx1036Runner::open() {
        Ok(raw) => raw,
        Err(err) => {
            report_data.failure = Some(err.clone());
            finalize_and_write_report(&ledger, &report_data);
            panic!("failed to open raw GFX1036 runner: {err}");
        }
    };
    report_data.raw_device = Some(raw.identity().clone());

    match raw.run_self_tests() {
        Ok(preflight) if preflight.all_passed() => {
            eprintln!("[full_matrix] raw GFX1036 preflight passed");
        }
        Ok(preflight) => {
            let err = Failure {
                phase: FailurePhase::Preflight,
                target: Some(Target::RawGfx1036),
                case: None,
                detail: format!("raw preflight incomplete: {preflight:?}"),
                is_gpu_fault: false,
            };
            report_data.failure = Some(err.clone());
            finalize_and_write_report(&ledger, &report_data);
            panic!("{err}");
        }
        Err(err) => {
            if err.is_gpu_fault {
                ledger.mark_target_faulted(Target::RawGfx1036, &err.detail);
            }
            report_data.failure = Some(err.clone());
            finalize_and_write_report(&ledger, &report_data);
            panic!("raw GFX1036 preflight failed: {err}");
        }
    }

    let mut vk = match vk_runner::open_all() {
        Ok(vk) => vk,
        Err(err) => {
            report_data.failure = Some(err.clone());
            finalize_and_write_report(&ledger, &report_data);
            panic!("failed to open Vulkan runners: {err}");
        }
    };
    report_data.record_devices(raw.identity(), &vk);
    if let Err(err) = verify_radv_pci_bdf(raw.identity(), &vk) {
        report_data.failure = Some(err.clone());
        finalize_and_write_report(&ledger, &report_data);
        panic!("RADV/raw PCI BDF preflight failed: {err}");
    }

    let fp_env_error = match vk_runner::run_fp_environment_probes(&mut raw, &mut vk) {
        Ok(fp) => {
            report_data.fp_env_report = fp;
            print_fp_env_report(&report_data.fp_env_report);
            None
        }
        Err(err) => {
            report_data.fp_env_report = vk.fp_env_report.clone();
            print_fp_env_report(&report_data.fp_env_report);
            for (&target, reason) in &report_data.fp_env_report.faulted_targets {
                ledger.mark_target_faulted(target, reason);
            }
            if err.is_gpu_fault
                && let Some(target) = err.target
            {
                ledger.mark_target_faulted(target, &err.detail);
            }
            report_data.failure = Some(err.clone());
            if !collect_all {
                finalize_and_write_report(&ledger, &report_data);
                panic!("FP environment probes failed: {err}");
            }
            eprintln!("[full_matrix] FP environment failed ({err}); continuing census");
            Some(err)
        }
    };

    let started = Instant::now();
    let mut aborted = false;
    let mut compute_cells_done = 0usize;
    let mut compute_cases_done = 0usize;
    eprintln!(
        "[full_matrix] starting 1215 compute cells (4860 cases) + 46 graphics cells (collect_all={collect_all})"
    );

    'compute: for entry in m.entries() {
        if entry.route != Route::Compute {
            continue;
        }
        let witness = &census.witnesses[&entry.key];
        for guest in [Wave::W64, Wave::W32] {
            let vk_targets = compute_vk_targets(entry, guest);
            for variant in [VariantId::Baseline, VariantId::Directed] {
                let id = CaseId {
                    cell: entry.id,
                    guest,
                    variant,
                };
                let case = match build_compute_case(id, witness) {
                    Ok(case) => case,
                    Err(err) => {
                        let raw_key = ExecutionKey {
                            cell: entry.id,
                            guest,
                            variant,
                            target: Target::RawGfx1036,
                        };
                        if ledger.target_fault(Target::RawGfx1036).is_none() {
                            ledger
                                .record_outcome(raw_key, Outcome::Unhandled(err.to_string()))
                                .expect("record raw generation failure");
                        }
                        for &target in &vk_targets {
                            if ledger.target_fault(target).is_some() {
                                continue;
                            }
                            let key = ExecutionKey {
                                cell: entry.id,
                                guest,
                                variant,
                                target,
                            };
                            ledger
                                .record_outcome(key, Outcome::Unhandled(err.to_string()))
                                .expect("record Vulkan generation failure");
                        }
                        if !collect_all {
                            aborted = true;
                            break 'compute;
                        }
                        compute_cases_done += 1;
                        continue;
                    }
                };
                report_data.cases.insert(
                    case.id,
                    (case.coverage_kind.clone(), case.representative.clone()),
                );

                let raw_key = ExecutionKey {
                    cell: entry.id,
                    guest,
                    variant,
                    target: Target::RawGfx1036,
                };
                let mut case_failed = false;
                if let Some(raw_unsupported_reason) =
                    types::raw_isa_unsupported_on_gfx1036(&entry.key)
                {
                    if ledger.target_fault(Target::RawGfx1036).is_none() {
                        ledger
                            .record_outcome(
                                raw_key,
                                Outcome::RawIsaUnsupported(raw_unsupported_reason.to_owned()),
                            )
                            .expect("record raw ISA unsupported outcome");
                    }
                    let mut valid_readbacks = BTreeMap::new();
                    for &target in &vk_targets {
                        let key = ExecutionKey {
                            cell: entry.id,
                            guest,
                            variant,
                            target,
                        };
                        if ledger.target_fault(target).is_some() {
                            case_failed = true;
                            continue;
                        }
                        match vk_runner_mut(&mut vk, target).run(&case) {
                            Ok(vk_rb) => {
                                if let Err(pin_err) = report_data.record_pins(target, &vk_rb) {
                                    report_data.failure.get_or_insert(pin_err);
                                    case_failed = true;
                                }
                                let frame_errors = compare::verify_capture_frame(&case, &vk_rb);
                                if !frame_errors.is_empty() {
                                    let detail = format!(
                                        "capture frame verification failed ({} errors, first: {})",
                                        frame_errors.len(),
                                        frame_errors[0].reason
                                    );
                                    ledger
                                        .record_readback_failure(key, detail, frame_errors)
                                        .expect("record Vulkan capture frame failure");
                                    case_failed = true;
                                } else {
                                    valid_readbacks.insert(target, vk_rb);
                                }
                            }
                            Err(err) => {
                                record_target_failure(&mut ledger, key, &err);
                                case_failed = true;
                            }
                        }
                        if case_failed && !collect_all {
                            break;
                        }
                    }
                    let policies = target_policies(&vk);
                    let need_alt = compare::relaxed_input_f32_alu(&case.key)
                        && vk_targets.iter().any(|&t| {
                            policy_of(&policies, t) == selector::FloatCompare::NvObservation
                        });
                    let strict_peer = vk_targets
                        .iter()
                        .copied()
                        .find(|&t| {
                            policy_of(&policies, t) == selector::FloatCompare::Strict
                                && valid_readbacks.contains_key(&t)
                        });
                    let denorm_alt = need_alt
                        .then(|| {
                            strict_peer.and_then(|peer| {
                                compare::denorm_preserved_vk_case(&case)
                                    .ok()
                                    .and_then(|alt| vk_runner_mut(&mut vk, peer).run(&alt).ok())
                            })
                        })
                        .flatten();
                    if record_unsupported_isa_cross_target(
                        &mut ledger,
                        &report_data.fp_env_report,
                        &case,
                        &valid_readbacks,
                        &policies,
                        denorm_alt.as_ref(),
                    ) {
                        case_failed = true;
                    }
                } else {
                    let raw_result: Result<Readback, String> = if let Some(reason) =
                        ledger.target_fault(Target::RawGfx1036)
                    {
                        Err(format!("prior RawGfx1036 fault: {reason}"))
                    } else {
                        match raw.run(&case) {
                            Ok(rb) => {
                                let frame_errors = compare::verify_capture_frame(&case, &rb);
                                if !frame_errors.is_empty() {
                                    let detail = format!(
                                        "capture frame verification failed ({} errors, first: {})",
                                        frame_errors.len(),
                                        frame_errors[0].reason
                                    );
                                    ledger
                                        .record_readback_failure(
                                            raw_key,
                                            detail.clone(),
                                            frame_errors,
                                        )
                                        .expect("record raw capture frame failure");
                                    Err(detail)
                                } else {
                                    ledger
                                        .record_outcome(raw_key, Outcome::Executed)
                                        .expect("record raw execution outcome");
                                    Ok(rb)
                                }
                            }
                            Err(err) => {
                                record_target_failure(&mut ledger, raw_key, &err);
                                Err(err.to_string())
                            }
                        }
                    };

                    case_failed = raw_result.is_err();
                    match &raw_result {
                        Err(reason) => {
                            for &target in &vk_targets {
                                if ledger.target_fault(target).is_some() {
                                    continue;
                                }
                                let key = ExecutionKey {
                                    cell: entry.id,
                                    guest,
                                    variant,
                                    target,
                                };
                                ledger
                                    .record_outcome(
                                        key,
                                        Outcome::UnexpectedSkip(format!(
                                            "missing RawGfx1036 reference: {reason}"
                                        )),
                                    )
                                    .expect("record missing raw skip");
                            }
                        }
                        Ok(raw_rb) => {
                            let need_alt = compare::relaxed_input_f32_alu(&case.key)
                                && vk_targets.iter().any(|&t| {
                                    vk_runner_ref(&vk, t).float_compare()
                                        == selector::FloatCompare::NvObservation
                                });
                            let denorm_alt = need_alt
                                .then(|| raw.run(&compare::denorm_preserved_case(&case)).ok())
                                .flatten();
                            for &target in &vk_targets {
                                let key = ExecutionKey {
                                    cell: entry.id,
                                    guest,
                                    variant,
                                    target,
                                };
                                if ledger.target_fault(target).is_some() {
                                    case_failed = true;
                                    continue;
                                }
                                let policy = vk_runner_ref(&vk, target).float_compare();
                                match vk_runner_mut(&mut vk, target).run(&case) {
                                    Ok(vk_rb) => {
                                        if let Err(pin_err) =
                                            report_data.record_pins(target, &vk_rb)
                                        {
                                            report_data.failure.get_or_insert(pin_err);
                                            case_failed = true;
                                        }
                                        let frame_errors =
                                            compare::verify_capture_frame(&case, &vk_rb);
                                        if !frame_errors.is_empty() {
                                            let detail = format!(
                                                "capture frame verification failed ({} errors, first: {})",
                                                frame_errors.len(),
                                                frame_errors[0].reason
                                            );
                                            ledger
                                                .record_readback_failure(key, detail, frame_errors)
                                                .expect("record Vulkan capture frame failure");
                                            case_failed = true;
                                        } else {
                                            let cmp = compare::compare_readbacks_with(
                                                policy,
                                                &case,
                                                raw_rb,
                                                denorm_alt.as_ref(),
                                                &vk_rb,
                                            );
                                            if record_compute_comparison(
                                                &mut ledger,
                                                &report_data.fp_env_report,
                                                key,
                                                &cmp,
                                            ) {
                                                case_failed = true;
                                            }
                                        }
                                    }
                                    Err(err) => {
                                        record_target_failure(&mut ledger, key, &err);
                                        case_failed = true;
                                    }
                                }
                                if case_failed && !collect_all {
                                    aborted = true;
                                    break 'compute;
                                }
                            }
                        }
                    }
                }
                compute_cases_done += 1;
                if case_failed && !collect_all {
                    aborted = true;
                    break 'compute;
                }
            }
        }
        compute_cells_done += 1;
        if compute_cells_done % 100 == 0 || compute_cells_done == 1_215 {
            let total_failed: usize = ledger.target_counts().values().map(|c| c.failed).sum();
            eprintln!(
                "[full_matrix] compute {compute_cells_done}/1215 cells ({compute_cases_done}/4860 cases) elapsed={:.1}s failed_rows={total_failed}",
                started.elapsed().as_secs_f64(),
            );
        }
    }

    if !aborted {
        let _gfx_reap_guard = gfx_resources::ReapOnDrop::new(|| reap_all_graphics(&vk));
        eprintln!("[full_matrix] starting 46 graphics cells");
        'graphics: for entry in m.entries() {
            if !matches!(entry.route, Route::Graphics(_)) {
                continue;
            }
            let witness = &census.witnesses[&entry.key];
            let id = CaseId {
                cell: entry.id,
                guest: Wave::W64,
                variant: VariantId::GraphicsStage,
            };
            let case = match gfx_opcodes::build_graphics_case(id, witness) {
                Ok(case) => case,
                Err(err) => {
                    for &target in &GFX_TARGETS {
                        if ledger.target_fault(target).is_some() {
                            continue;
                        }
                        let key = ExecutionKey {
                            cell: entry.id,
                            guest: Wave::W64,
                            variant: VariantId::GraphicsStage,
                            target,
                        };
                        ledger
                            .record_outcome(key, Outcome::Unhandled(err.to_string()))
                            .expect("record graphics generation failure");
                    }
                    if !collect_all {
                        break 'graphics;
                    }
                    continue;
                }
            };
            report_data.cases.insert(
                case.id,
                (case.coverage_kind.clone(), case.representative.clone()),
            );

            let mut readbacks: BTreeMap<Target, Readback> = BTreeMap::new();
            let mut cell_failed = false;
            for &target in &GFX_TARGETS {
                let key = ExecutionKey {
                    cell: entry.id,
                    guest: Wave::W64,
                    variant: VariantId::GraphicsStage,
                    target,
                };
                let Some(run_result) = gfx_resources::step_graphics_target(
                    ledger.target_fault(target).is_some(),
                    || reap_graphics_target(&vk, target),
                    || run_vk_graphics(&vk, target, &case),
                ) else {
                    cell_failed = true;
                    continue;
                };
                match run_result {
                    Ok(rb) => {
                        if let Err(pin_err) = report_data.record_pins(target, &rb) {
                            report_data.failure.get_or_insert(pin_err);
                            cell_failed = true;
                        }
                        readbacks.insert(target, rb);
                    }
                    Err(err) => {
                        record_target_failure(&mut ledger, key, &err);
                        cell_failed = true;
                        if !collect_all {
                            break;
                        }
                    }
                }
            }

            let policies = target_policies(&vk);
            let mut per_target_cmp: BTreeMap<Target, CompareResult> = BTreeMap::new();
            for (&target, rb) in &readbacks {
                per_target_cmp.insert(
                    target,
                    verify_graphics_against_oracle(&case, rb, policy_of(&policies, target)),
                );
            }
            let _ = check_graphics_cross_target(&case, &readbacks, &mut per_target_cmp, &policies);
            for (&target, cmp) in &per_target_cmp {
                let key = ExecutionKey {
                    cell: entry.id,
                    guest: Wave::W64,
                    variant: VariantId::GraphicsStage,
                    target,
                };
                if !cmp.mismatches.is_empty() {
                    cell_failed = true;
                }
                ledger
                    .record_comparison(key, cmp)
                    .expect("record graphics comparison");
            }
            if cell_failed && !collect_all {
                break 'graphics;
            }
        }
        eprintln!(
            "[full_matrix] finished graphics phase elapsed={:.1}s",
            started.elapsed().as_secs_f64()
        );
    }

    finalize_and_write_report(&ledger, &report_data);

    let finish_result = ledger.finish();
    assert!(
        fp_env_error.is_none()
            && report_data.fp_env_report.passed
            && report_data.failure.is_none()
            && finish_result.is_ok(),
        "full_matrix failed: ledger={finish_result:?}, fp_env_error={fp_env_error:?}, fp_passed={}, failure={:?}",
        report_data.fp_env_report.passed,
        report_data.failure,
    );
}

fn run_supplemental_cell(
    raw: &mut pm4_runner::RawGfx1036Runner,
    vk: &mut VkComputeSet,
    ledger: &mut supplemental::SupplementalLedger,
    faulted: &mut BTreeMap<Target, String>,
    index: usize,
    cell: &supplemental::SupplementalCell,
) {
    use supplemental::RowOutcome;
    let key = cell.key();
    let mut record = |target, outcome| {
        ledger
            .record(&key, target, outcome)
            .expect("record supplemental row");
    };
    let case = match cell.build_case(index) {
        Ok(case) => case,
        Err(err) => {
            for &target in std::iter::once(&Target::RawGfx1036).chain(cell.targets()) {
                record(target, RowOutcome::Failed(format!("generate: {err}")));
            }
            return;
        }
    };
    let note_fault = |faulted: &mut BTreeMap<Target, String>, target: Target, err: &Failure| {
        if err.is_gpu_fault {
            faulted.insert(target, err.detail.clone());
        }
    };
    let reference = match faulted.get(&Target::RawGfx1036) {
        Some(reason) => Err(format!("prior RawGfx1036 fault: {reason}")),
        None => match raw.run(&case) {
            Ok(rb) => match compare::verify_capture_frame(&case, &rb).first() {
                Some(first) => Err(format!("raw capture frame: {}", first.reason)),
                None => Ok(rb),
            },
            Err(err) => {
                note_fault(faulted, Target::RawGfx1036, &err);
                Err(err.to_string())
            }
        },
    };
    match &reference {
        Ok(_) => record(Target::RawGfx1036, RowOutcome::Executed),
        Err(reason) => record(Target::RawGfx1036, RowOutcome::Failed(reason.clone())),
    }
    let need_alt = reference.is_ok()
        && compare::relaxed_input_f32_alu(&case.key)
        && cell.targets().iter().any(|&t| {
            vk_runner_ref(vk, t).float_compare() == selector::FloatCompare::NvObservation
        });
    let denorm_alt = need_alt
        .then(|| raw.run(&compare::denorm_preserved_case(&case)).ok())
        .flatten();
    for &target in cell.targets() {
        let prior = faulted.get(&target).cloned();
        let policy = vk_runner_ref(vk, target).float_compare();
        let outcome = match (&reference, prior) {
            (Err(reason), _) => RowOutcome::Failed(format!("missing raw reference: {reason}")),
            (_, Some(reason)) => RowOutcome::Failed(format!("prior {target:?} fault: {reason}")),
            (Ok(raw_rb), None) => match vk_runner_mut(vk, target).run(&case) {
                Err(err) => {
                    note_fault(faulted, target, &err);
                    RowOutcome::Failed(err.to_string())
                }
                Ok(rb) if rb.compiler != Some(selector::selected_compiler()) => {
                    RowOutcome::Failed(format!("readback compiler {:?}", rb.compiler))
                }
                Ok(rb) => match compare::verify_capture_frame(&case, &rb).first() {
                    Some(first) => RowOutcome::Failed(format!("capture frame: {}", first.reason)),
                    None => match compare::compare_readbacks_with(
                        policy,
                        &case,
                        raw_rb,
                        denorm_alt.as_ref(),
                        &rb,
                    )
                    .mismatches
                    .len()
                    {
                        0 => RowOutcome::Compared,
                        n => RowOutcome::Mismatched(n),
                    },
                },
            },
        };
        record(target, outcome);
    }
}

#[test]
#[ignore]
fn supplemental_f228_f246_f255_matrix() {
    let cells = supplemental::cells();
    let mut ledger = supplemental::SupplementalLedger::new(&cells).expect("supplemental ledger");
    let mut raw = pm4_runner::RawGfx1036Runner::open().expect("open raw GFX1036 runner");
    let preflight = raw.run_self_tests().expect("run raw GFX1036 self-tests");
    assert!(preflight.all_passed(), "raw GFX1036 preflight failed: {preflight:#?}");
    let mut vk = vk_runner::open_all().expect("open Vulkan compute runners");
    verify_radv_pci_bdf(raw.identity(), &vk).expect("RADV and raw gfx1036 PCI BDF mismatch");
    let fp = vk_runner::run_fp_environment_probes(&mut raw, &mut vk);
    print_fp_env_report(&vk.fp_env_report);
    fp.expect("FP environment probes failed; supplemental comparisons would be uncertified");

    let mut faulted = BTreeMap::new();
    for (index, cell) in cells.iter().enumerate() {
        run_supplemental_cell(&mut raw, &mut vk, &mut ledger, &mut faulted, index, cell);
    }

    let compiler = selector::compiler_name(selector::selected_compiler());
    let counts = ledger.counts();
    println!("supplemental F228/F246/F255 (compiler={compiler}): opcode encoding modifiers width seed inputs -> expected executed compared mismatched");
    for (key, c) in &counts {
        println!(
            "  {:#05x} {:?} {} {:?} {:#06x} {:x?} -> {} {} {} {}",
            key.opcode,
            key.encoding,
            key.modifiers.join(","),
            key.width,
            key.seed,
            key.input_bits,
            c.expected,
            c.executed,
            c.compared,
            c.mismatched
        );
    }
    let totals = ledger.totals();
    println!("supplemental totals (compiler={compiler}): {totals:?}, faulted targets {faulted:?}");
    let problems = ledger.problems();
    assert!(
        problems.is_empty(),
        "{} supplemental rows are not clean (first 20): {:#?}",
        problems.len(),
        &problems[..problems.len().min(20)]
    );
}

#[test]
fn frozen_manifest_file_is_unchanged_f275() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/gfx1036_isa_matrix/manifest.tsv");
    let bytes = std::fs::read(&path).expect("read frozen manifest.tsv");
    assert_eq!(bytes, manifest::MANIFEST_BYTES);
    let output = std::process::Command::new("sha256sum")
        .arg("--")
        .arg(&path)
        .output()
        .expect("sha256sum is required to verify the frozen manifest");
    assert!(output.status.success());
    let digest = String::from_utf8(output.stdout).unwrap();
    let digest = digest.split_whitespace().next().unwrap();
    assert_eq!(
        digest,
        "22850696d059956933b9a251177bee9d4feab773a93c53369fc0914ec6cffd65"
    );
    assert_eq!(digest, manifest::MANIFEST_SHA256);
}

#[test]
fn f228_f246_f255_cells_are_disjoint_from_the_frozen_manifest() {
    let m = manifest::manifest();
    let cells = supplemental::cells();
    let mut keys = BTreeSet::new();
    for cell in &cells {
        assert!(
            m.by_key(&cell.cell_key()).is_none(),
            "supplemental cell {:?} collides with frozen manifest row {:?}",
            cell.key(),
            cell.cell_key()
        );
        assert!(keys.insert(cell.key()), "duplicate supplemental key {:?}", cell.key());
    }
    let census: BTreeSet<_> = cells
        .iter()
        .map(|c| (c.finding, c.op, c.omod, c.clamp, c.width))
        .collect();
    use supplemental::{Finding, Omod, Op};
    for omod in Omod::ALL {
        for width in [Wave::W32, Wave::W64] {
            assert!(census.contains(&(Finding::F228, Op::CvtF32F64, omod, false, width)));
            for op in [Op::MadLegacyF32, Op::MacLegacyF32] {
                assert!(census.contains(&(Finding::F246, op, omod, false, width)));
                assert!(census.contains(&(Finding::F255, op, omod, false, width)));
                assert!(census.contains(&(Finding::F255, op, omod, true, width)));
            }
        }
    }
    assert_eq!(cells.len(), 252);
}

#[test]
fn f228_f246_f255_cells_generate_decoded_cases() {
    let cells = supplemental::cells();
    let mut tags = BTreeSet::new();
    for (index, cell) in cells.iter().enumerate() {
        let case = cell
            .build_case(index)
            .unwrap_or_else(|e| panic!("{:?}: {e}", cell.key()));
        assert_eq!(case.key, cell.cell_key());
        assert_eq!(case.code[case.target_pc / 4..][..2], cell.words());
        assert_eq!(case.launch.guest_wave, cell.width);
        assert!(case.observations.iter().any(|o| o.id == "dst"
            && o.precision == PrecisionRule::ExactBits
            && o.kind == types::ValueKind::Float32));
        let tag = case.resources.root_args.iter().find_map(|arg| match arg {
            types::RootArg::Constants { slot: types::RootSlot(0), words } => words.first().copied(),
            _ => None,
        });
        assert!(tags.insert(tag.unwrap()));
        for lane in (0..64).step_by(4) {
            assert_eq!(cell.lane_inputs(lane), cell.inputs);
        }
        assert!((1..64).filter(|l| l % 4 != 0).all(|lane| {
            cell.lane_inputs(lane)
                .iter()
                .zip(cell.inputs)
                .all(|(&got, want)| got & !0x7 == want & !0x7)
        }));
    }
}

#[test]
fn f228_f246_f255_ledger_counts_rows_per_key_and_target() {
    use supplemental::{KeyCounts, RowOutcome, SupplementalLedger};
    let cells = supplemental::cells();
    let w64 = cells.iter().find(|c| c.width == Wave::W64).unwrap();
    let w32 = cells.iter().find(|c| c.width == Wave::W32).unwrap();
    let mut ledger = SupplementalLedger::new(&[*w64, *w32]).unwrap();
    assert!(SupplementalLedger::new(&[*w64, *w64]).is_err());
    assert_eq!(ledger.problems().len(), 4 + 3);
    let (k64, k32) = (w64.key(), w32.key());
    assert!(ledger.record(&k64, Target::RawGfx1036, RowOutcome::Compared).is_err());
    assert!(ledger.record(&k64, Target::Radv32, RowOutcome::Executed).is_err());
    assert!(ledger.record(&k32, Target::Radv64, RowOutcome::Compared).is_err());
    ledger.record(&k64, Target::RawGfx1036, RowOutcome::Executed).unwrap();
    assert!(ledger.record(&k64, Target::RawGfx1036, RowOutcome::Executed).is_err());
    ledger.record(&k64, Target::Radv64, RowOutcome::Compared).unwrap();
    ledger.record(&k64, Target::Radv32, RowOutcome::Mismatched(3)).unwrap();
    ledger.record(&k64, Target::Rtx4090_32, RowOutcome::Failed("x".into())).unwrap();
    ledger.record(&k32, Target::RawGfx1036, RowOutcome::Executed).unwrap();
    ledger.record(&k32, Target::Radv32, RowOutcome::Compared).unwrap();
    ledger.record(&k32, Target::Rtx4090_32, RowOutcome::Compared).unwrap();
    let counts = ledger.counts();
    let kc = |expected, executed, compared, mismatched| KeyCounts { expected, executed, compared, mismatched };
    assert_eq!(counts[&k64], kc(4, 3, 2, 1));
    assert_eq!(counts[&k32], kc(3, 3, 2, 0));
    assert_eq!(ledger.totals(), kc(7, 6, 4, 1));
    assert_eq!(ledger.problems().len(), 2);
}

#[test]
fn selector_rejects_provenance_skew() {
    use vesuvite_shader::CompilerProvenance::V2;
    let bytes = container::container(&[0xbf81_0000], 64, 0);
    let translated = vesuvite_shader::translate_selected(
        &bytes,
        &selector::options(vesuvite_shader::emit_spirv::SpirvOptions::default(), 32),
    )
    .unwrap();
    assert_eq!(selector::check_provenance(&translated, V2), Ok(()));
    let forged = vesuvite_shader::Selected { translation_identity: None, ..translated };
    assert!(
        selector::check_provenance(&forged, V2)
            .unwrap_err()
            .contains("identity")
    );
    for (wave, width) in [(32, vesuvite_shader::v2::ir::Width::W32), (64, vesuvite_shader::v2::ir::Width::W64)] {
        let opts = selector::options(
            vesuvite_shader::emit_spirv::SpirvOptions { heap_image_dims: true, ..Default::default() },
            wave,
        );
        assert_eq!((opts.compiler, opts.host_wave), (selector::selected_compiler(), Some(width)));
        assert!(opts.heap_image_dims);
    }
}
