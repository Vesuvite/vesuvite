#[allow(unused_imports)]
use super::*;

pub(crate) static LINUX_DRIVER_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static LINUX_PBIN_RESTORE_NS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn pipeline(
    name: &str,
    kind: &str,
    create: impl FnOnce() -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PipelineId>,
) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PipelineId> {
    pipeline_with_restore_check(name, kind, create, || {
        crate::backend::backend().is_some_and(|b| b.last_pipeline_from_binary())
    })
}

pub(super) fn pipeline_with_restore_check(
    name: &str,
    kind: &str,
    create: impl FnOnce() -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PipelineId>,
    restored_from_binary: impl FnOnce() -> bool,
) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PipelineId> {
    pipeline_with_counters(
        name,
        kind,
        create,
        restored_from_binary,
        &LINUX_DRIVER_NS,
        &LINUX_PBIN_RESTORE_NS,
    )
}

pub(super) fn pipeline_with_counters(
    name: &str,
    kind: &str,
    create: impl FnOnce() -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PipelineId>,
    restored_from_binary: impl FnOnce() -> bool,
    driver_compile_ns: &AtomicU64,
    pbin_restore_ns: &AtomicU64,
) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PipelineId> {
    if WARMING.get().0 && linux_on_disk(name) {
        WARMING.set((true, true));
        PASSED_OVER.fetch_add(1, Relaxed);
        return Err(vesuvite_gpu_abi::BackendError::Other("passed over".into()));
    }
    let kind = KINDS.iter().position(|&k| k == kind).unwrap_or(KINDS.len() - 1);
    let began = Instant::now();
    let t0 = Instant::now();
    let (pso, driver_ns) = {
        let _call = call("make", name);
        let created = create();
        let driver_ns = t0.elapsed().as_nanos() as u64;
        match created {
            Ok(pso) => (pso, driver_ns),
            Err(e) => {
                if super::vk_cache::linux_probing() && e.is_compile_required() {
                    WARMING.set((WARMING.get().0, true));
                }
                return Err(e);
            }
        }
    };
    if super::vk_cache::linux_probing() {
        return Ok(pso);
    }
    let from_blob = restored_from_binary();
    let elapsed = began.elapsed();
    if elapsed.as_secs() >= 5 {
        tracing::info!(ms = elapsed.as_millis() as u64, shader = %label_now(), "pipeline blobs: slow compile");
    }
    if from_blob {
        pbin_restore_ns.fetch_add(driver_ns, Relaxed);
        COUNTS.with_blob[kind].add(elapsed);
        LOADED.fetch_add(1, Relaxed);
    } else {
        driver_compile_ns.fetch_add(driver_ns, Relaxed);
        COUNTS.without[kind].add(elapsed);
        MADE.fetch_add(1, Relaxed);
    }
    note_in_play(from_blob, elapsed);
    save_soon();
    crate::host::trail(|| {
        format!("pipeline blobs: made {} in {:.1} ms", label_now(), elapsed.as_secs_f64() * 1e3)
    });
    Ok(pso)
}
