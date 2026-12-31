//! X1 fault counters for the pipeline-binary store and SPIR-V module creation.

use std::fmt::Display;

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::parity::{
    IncompleteReason, ParityGate, ParityLease, ParitySink, Validator, global_leases,
};

pub(crate) static PBIN_RESTORE_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.pbin", "restore_failed")
        .what("pipeline-binary restore failed; compiled from SPIR-V instead");
pub(crate) static PBIN_REPACKED: FaultCounter =
    FaultCounter::new(FaultKind::Count, "vk.pbin", "repacked")
        .what("pipelines restored from binaries repacked without their dictionary");
pub(crate) static PBIN_REPACK_REFUSED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.pbin", "repack_refused")
        .what("repacked pipeline binaries were refused; the driver got them as stored, with their dictionary");
pub(crate) static PBIN_CORRUPT: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.pbin", "corrupt")
        .what("stored pipeline binary was corrupt or unreadable");
pub(crate) static PBIN_FALLBACK: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.pbin", "fallback")
        .what("pipeline-binary path abandoned for the legacy compile path");
pub(crate) static PBIN_PERSIST_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.pbin", "persist_failed")
        .what("pipeline binary could not be written to the store");
pub(crate) static SPIRV_MODULE_REJECTED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.spirv", "module_rejected")
        .what("SPIR-V module rejected before or by vkCreateShaderModule");

pub(crate) fn restore_failed(op: &str, err: &dyn Display) -> u64 {
    let nth = PBIN_RESTORE_FAILED.hit();
    if should_warn_pow2(nth) {
        tracing::warn!(
            op,
            nth,
            "vk.pbin: {op} restore failed, compiling from SPIR-V: {err} (said at each count that doubles)"
        );
    }
    nth
}

pub(crate) fn repack_refused(op: &str, why: &dyn Display) -> u64 {
    let nth = PBIN_REPACK_REFUSED.hit();
    if should_warn_pow2(nth) {
        tracing::warn!(op, nth, "vk.pbin: {op}: repacked binaries refused, handed over as stored: {why} (said at each count that doubles)");
    }
    nth
}

pub(crate) fn module_rejected(err: &dyn Display) -> u64 {
    let nth = SPIRV_MODULE_REJECTED.hit();
    if should_warn_pow2(nth) {
        tracing::warn!(
            nth,
            "vk.spirv: shader module rejected: {err} (said at each count that doubles)"
        );
    }
    nth
}

struct VkParityCounterTriple {
    witness: FaultCounter,
    fault: FaultCounter,
    incomplete: FaultCounter,
}

impl VkParityCounterTriple {
    const fn new(subsystem: &'static str) -> Self {
        Self {
            witness: FaultCounter::new(FaultKind::Count, subsystem, "witness")
                .what("vk parity validator clean observation count"),
            fault: FaultCounter::new(FaultKind::Invariant, subsystem, "fault")
                .what("vk parity validator invariant fault count"),
            incomplete: FaultCounter::new(FaultKind::Count, subsystem, "incomplete")
                .what("vk parity validator incomplete observation count"),
        }
    }

    fn register(&'static self) {
        self.witness.register();
        self.fault.register();
        self.incomplete.register();
    }
}

static VK_PARITY_VIEW: VkParityCounterTriple =
    VkParityCounterTriple::new(Validator::View.subsystem());
static VK_PARITY_HEAP: VkParityCounterTriple =
    VkParityCounterTriple::new(Validator::Heap.subsystem());
static VK_PARITY_LINKAGE: VkParityCounterTriple =
    VkParityCounterTriple::new(Validator::Linkage.subsystem());
static VK_PARITY_PSO: VkParityCounterTriple =
    VkParityCounterTriple::new(Validator::Pso.subsystem());
static VK_PARITY_SAMPLER: VkParityCounterTriple =
    VkParityCounterTriple::new(Validator::Sampler.subsystem());
static VK_PARITY_WAR: VkParityCounterTriple =
    VkParityCounterTriple::new(Validator::War.subsystem());

static VK_PARITY_GATE: ParityGate = ParityGate::new();

pub(crate) fn register_vk_parity_counters() {
    VK_PARITY_VIEW.register();
    VK_PARITY_HEAP.register();
    VK_PARITY_LINKAGE.register();
    VK_PARITY_PSO.register();
    VK_PARITY_SAMPLER.register();
    VK_PARITY_WAR.register();
}

fn vk_counter_triple(v: Validator) -> Option<&'static VkParityCounterTriple> {
    match v {
        Validator::View => Some(&VK_PARITY_VIEW),
        Validator::Heap => Some(&VK_PARITY_HEAP),
        Validator::Linkage => Some(&VK_PARITY_LINKAGE),
        Validator::Pso => Some(&VK_PARITY_PSO),
        Validator::Sampler => Some(&VK_PARITY_SAMPLER),
        Validator::War => Some(&VK_PARITY_WAR),
        Validator::Replacement | Validator::Indirect | Validator::Tlas => None,
    }
}

struct VkParitySink;

static VK_PARITY_SINK: VkParitySink = VkParitySink;

impl ParitySink for VkParitySink {
    fn record_witness(&self, v: Validator) {
        match vk_counter_triple(v) {
            Some(triple) => {
                triple.witness.hit();
            }
            None => {
                vesuvite_core::invariant_failed!(
                    "parity.vk",
                    "unexpected_validator",
                    "validator={} witness routed to vk parity sink",
                    v.key()
                );
            }
        }
    }

    fn record_fault(&self, v: Validator, code: &'static str, detail: &str) {
        match vk_counter_triple(v) {
            Some(triple) => {
                vesuvite_core::faults::invariant_failed(&triple.fault, format_args!("{code}: {detail}"));
            }
            None => {
                vesuvite_core::invariant_failed!(
                    "parity.vk",
                    "unexpected_validator",
                    "validator={} fault code={code} routed to vk parity sink: {detail}",
                    v.key()
                );
            }
        }
    }

    fn record_incomplete(&self, v: Validator, reason: IncompleteReason, detail: &str) {
        match vk_counter_triple(v) {
            Some(triple) => {
                let nth = triple.incomplete.hit();
                if should_warn_pow2(nth) {
                    tracing::warn!(
                        subsystem = v.subsystem(),
                        validator = v.key(),
                        reason = reason.as_str(),
                        nth,
                        "parity incomplete: {detail} (said at each count that doubles)"
                    );
                }
            }
            None => {
                vesuvite_core::invariant_failed!(
                    "parity.vk",
                    "unexpected_validator",
                    "validator={} incomplete reason={} routed to vk parity sink: {detail}",
                    v.key(),
                    reason.as_str()
                );
            }
        }
    }
}

impl super::PipelineManager {
    #[inline]
    pub(crate) fn parity_enabled() -> bool {
        VK_PARITY_GATE.is_enabled_with_init(register_vk_parity_counters)
    }

    pub(crate) fn parity_register_counters() {
        if Self::parity_enabled() {
            register_vk_parity_counters();
        }
    }

    #[allow(dead_code)]
    pub(crate) fn parity_sink() -> &'static dyn ParitySink {
        &VK_PARITY_SINK
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn parity_try_lease() -> Option<ParityLease<'static>> {
        if !Self::parity_enabled() {
            return None;
        }
        global_leases().try_acquire()
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn parity_run<F: FnOnce()>(f: F) {
        VK_PARITY_GATE.run_if_enabled(register_vk_parity_counters, f);
    }
}

#[cfg(test)]
mod tests {
    use std::process::Command;
    use std::sync::{Arc, Barrier};
    use std::thread;

    use vesuvite_core::faults::FaultKind;
    use vesuvite_gpu_abi::parity::{IncompleteReason, Validator};

    use super::super::PipelineManager;

    const CHILD_ENV: &str = "VSV_VK_PARITY_REG_TEST_CHILD";
    const TEST_NAME: &str =
        "pipeline::faults::tests::parity_registration_publishes_all_counters_before_visible";

    const VK_VALIDATORS: [Validator; 6] = [
        Validator::View,
        Validator::Heap,
        Validator::Linkage,
        Validator::Pso,
        Validator::Sampler,
        Validator::War,
    ];

    fn assert_all_vk_counters_registered() {
        let rows = vesuvite_core::faults::snapshot();
        for validator in VK_VALIDATORS {
            let sub = validator.subsystem();
            for (name, kind) in [
                ("witness", FaultKind::Count),
                ("fault", FaultKind::Invariant),
                ("incomplete", FaultKind::Count),
            ] {
                assert!(
                    rows.iter()
                        .any(|r| r.subsystem == sub && r.name == name && r.kind == kind),
                    "missing registered counter {sub}.{name} ({kind:?}) after gate became visible"
                );
            }
        }
    }

    fn run_child(mode: &str, parity_env: Option<&str>) {
        let mut cmd = Command::new(std::env::current_exe().expect("current_exe"));
        cmd.args(["--exact", TEST_NAME, "--nocapture", "--test-threads=1"])
            .env(CHILD_ENV, mode);
        match parity_env {
            Some(val) => {
                cmd.env(vesuvite_gpu_abi::parity::PARITY_ENV_VAR, val);
            }
            None => {
                cmd.env_remove(vesuvite_gpu_abi::parity::PARITY_ENV_VAR);
            }
        }
        let out = cmd.output().expect("spawn vk parity registration child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "child mode={mode} failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert!(
            stdout.contains("1 passed"),
            "child mode={mode} did not run expected test:\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }

    #[test]
    fn parity_registration_publishes_all_counters_before_visible() {
        match std::env::var(CHILD_ENV).as_deref() {
            Ok("on") => {
                let threads = 8usize;
                let start = Arc::new(Barrier::new(threads));
                thread::scope(|s| {
                    for _ in 0..threads {
                        let start = Arc::clone(&start);
                        s.spawn(move || {
                            start.wait();
                            assert!(PipelineManager::parity_enabled());
                            assert_all_vk_counters_registered();
                        });
                    }
                });
                let mut ran = false;
                PipelineManager::parity_run(|| ran = true);
                assert!(ran);
                let lease = PipelineManager::parity_try_lease()
                    .expect("enabled vk parity must acquire lease");
                drop(lease);
                let sink = PipelineManager::parity_sink();
                sink.record_witness(Validator::View);
                sink.record_fault(Validator::Pso, "hash_mismatch", "synthetic test fault");
                sink.record_incomplete(
                    Validator::Sampler,
                    IncompleteReason::UnsupportedPath,
                    "synthetic incomplete",
                );
                let rows = vesuvite_core::faults::snapshot();
                assert!(rows.iter().any(|r| r.subsystem == "parity.view" && r.name == "witness" && r.count == 1));
                assert!(rows.iter().any(|r| r.subsystem == "parity.pso" && r.name == "fault" && r.count == 1));
                assert!(rows.iter().any(|r| r.subsystem == "parity.sampler" && r.name == "incomplete" && r.count == 1));
            }
            Ok("off") => {
                let threads = 8usize;
                let start = Arc::new(Barrier::new(threads));
                thread::scope(|s| {
                    for _ in 0..threads {
                        let start = Arc::clone(&start);
                        s.spawn(move || {
                            start.wait();
                            assert!(!PipelineManager::parity_enabled());
                        });
                    }
                });
                PipelineManager::parity_run(|| panic!("closure must never evaluate when parity is off"));
                assert!(PipelineManager::parity_try_lease().is_none());
                PipelineManager::parity_register_counters();
                let rows = vesuvite_core::faults::snapshot();
                assert!(
                    rows.iter().all(|r| !r.subsystem.starts_with("parity.")),
                    "disabled parity must register zero parity.* counters"
                );
            }
            _ => {
                run_child("on", Some("1"));
                run_child("off", None);
            }
        }
    }
}
