use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::time::Instant;

use ash::vk;
use vesuvite_gpu_abi::{BackendError, BackendResult};

use super::{
    CapturedBinary, ContentKey, MAX_BINARIES_PER_ENTRY, MAX_BINARY_BYTES, PipelineBinaryStore,
    StoredKind, nvdict,
};
use crate::device::VkDevice;
use crate::device::pipeline_binary::{
    CAPTURE_DATA_BIT_KHR, PipelineBinaryCreateInfoKHR, PipelineBinaryDataInfoKHR,
    PipelineBinaryDataKHR, PipelineBinaryFns, PipelineBinaryHandlesInfoKHR, PipelineBinaryInfoKHR,
    PipelineBinaryKHR, PipelineBinaryKeyKHR, PipelineBinaryKeysAndDataKHR,
    ReleaseCapturedPipelineDataInfoKHR, STYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
    STYPE_PIPELINE_BINARY_DATA_INFO_KHR, STYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
    STYPE_PIPELINE_BINARY_INFO_KHR, STYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR, describe_result,
};
use crate::pipeline::{
    ComputeCompileGuard, PipelineManager, acquire_compute_compile_slot, acquire_gfx_compile_slot,
    probe_active, vk_err,
};

// Legacy flag bits map 1:1 onto flags2; with the struct chained the legacy flags member is ignored.
pub(in crate::pipeline) fn capture_flags2(
    legacy: vk::PipelineCreateFlags,
) -> vk::PipelineCreateFlags2KHR {
    let base = legacy & !vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
    vk::PipelineCreateFlags2KHR::from_raw(u64::from(base.as_raw()) | CAPTURE_DATA_BIT_KHR)
}

pub(in crate::pipeline) fn strip_probe_fail(
    flags: vk::PipelineCreateFlags,
    binaries_on: bool,
) -> vk::PipelineCreateFlags {
    if binaries_on {
        flags & !vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
    } else {
        flags
    }
}

struct BinaryHandleGuard<'a> {
    device: vk::Device,
    fns: &'a PipelineBinaryFns,
    handles: Vec<PipelineBinaryKHR>,
}

impl Drop for BinaryHandleGuard<'_> {
    fn drop(&mut self) {
        for &handle in &self.handles {
            if handle != PipelineBinaryKHR::NULL {
                let destroy = self.fns.destroy_pipeline_binary;
                unsafe { destroy(self.device, handle, std::ptr::null()) };
            }
        }
    }
}

struct CapturedDataGuard<'a> {
    device: vk::Device,
    fns: &'a PipelineBinaryFns,
    pipeline: vk::Pipeline,
}

impl Drop for CapturedDataGuard<'_> {
    fn drop(&mut self) {
        let info = ReleaseCapturedPipelineDataInfoKHR {
            s_type: STYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR,
            p_next: std::ptr::null(),
            pipeline: self.pipeline,
        };
        let res = unsafe {
            (self.fns.release_captured_pipeline_data)(self.device, &info, std::ptr::null())
        };
        if res != vk::Result::SUCCESS {
            tracing::debug!(result = %describe_result(res), "captured data release failed");
        }
    }
}

trait StoredInfo: Copy {
    fn create_flags(&self) -> vk::PipelineCreateFlags;
    fn set_create_flags(&mut self, flags: vk::PipelineCreateFlags);
    fn next_ptr(&self) -> *const c_void;
    fn set_next_ptr(&mut self, next: *const c_void);
    unsafe fn create_one(
        &self,
        raw: &ash::Device,
        cache: vk::PipelineCache,
    ) -> Result<vk::Pipeline, vk::Result>;
}

fn first_pipeline(
    res: Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)>,
) -> Result<vk::Pipeline, vk::Result> {
    match res {
        Ok(pipes) => pipes
            .first()
            .copied()
            .filter(|p| *p != vk::Pipeline::null())
            .ok_or(vk::Result::ERROR_UNKNOWN),
        Err((_, e)) => Err(e),
    }
}

impl StoredInfo for vk::GraphicsPipelineCreateInfo<'_> {
    fn create_flags(&self) -> vk::PipelineCreateFlags {
        self.flags
    }

    fn set_create_flags(&mut self, flags: vk::PipelineCreateFlags) {
        self.flags = flags;
    }

    fn next_ptr(&self) -> *const c_void {
        self.p_next
    }

    fn set_next_ptr(&mut self, next: *const c_void) {
        self.p_next = next;
    }

    unsafe fn create_one(
        &self,
        raw: &ash::Device,
        cache: vk::PipelineCache,
    ) -> Result<vk::Pipeline, vk::Result> {
        first_pipeline(unsafe {
            raw.create_graphics_pipelines(cache, std::slice::from_ref(self), None)
        })
    }
}

impl StoredInfo for vk::ComputePipelineCreateInfo<'_> {
    fn create_flags(&self) -> vk::PipelineCreateFlags {
        self.flags
    }

    fn set_create_flags(&mut self, flags: vk::PipelineCreateFlags) {
        self.flags = flags;
    }

    fn next_ptr(&self) -> *const c_void {
        self.p_next
    }

    fn set_next_ptr(&mut self, next: *const c_void) {
        self.p_next = next;
    }

    unsafe fn create_one(
        &self,
        raw: &ash::Device,
        cache: vk::PipelineCache,
    ) -> Result<vk::Pipeline, vk::Result> {
        first_pipeline(unsafe {
            raw.create_compute_pipelines(cache, std::slice::from_ref(self), None)
        })
    }
}

pub(super) struct PreparedBinaryImport {
    pub(super) keys: Vec<PipelineBinaryKeyKHR>,
    pub(super) data: Vec<PipelineBinaryDataKHR>,
}

impl PreparedBinaryImport {
    pub(super) fn from_binaries(binaries: &[CapturedBinary]) -> Self {
        let keys: Vec<PipelineBinaryKeyKHR> = binaries.iter().map(CapturedBinary::vk_key).collect();
        let data: Vec<PipelineBinaryDataKHR> = binaries
            .iter()
            .map(|b| PipelineBinaryDataKHR {
                data_size: b.data.len(),
                p_data: b.data.as_ptr().cast(),
            })
            .collect();
        Self { keys, data }
    }

    pub(super) fn keys_and_data(&self) -> PipelineBinaryKeysAndDataKHR {
        PipelineBinaryKeysAndDataKHR {
            binary_count: self.keys.len() as u32,
            p_pipeline_binary_keys: self.keys.as_ptr(),
            p_pipeline_binary_data: self.data.as_ptr(),
        }
    }

    pub(super) fn create_info(
        &self,
        keys_and_data: &PipelineBinaryKeysAndDataKHR,
    ) -> PipelineBinaryCreateInfoKHR {
        PipelineBinaryCreateInfoKHR {
            s_type: STYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
            p_next: std::ptr::null(),
            p_keys_and_data_info: keys_and_data,
            pipeline: vk::Pipeline::null(),
            p_pipeline_create_info: std::ptr::null(),
        }
    }
}

pub(super) fn build_pipeline_binary_info(
    handles: &[PipelineBinaryKHR],
    p_next: *const c_void,
) -> PipelineBinaryInfoKHR {
    PipelineBinaryInfoKHR {
        s_type: STYPE_PIPELINE_BINARY_INFO_KHR,
        p_next,
        binary_count: handles.len() as u32,
        p_pipeline_binaries: handles.as_ptr(),
    }
}

unsafe fn import_binaries<'a>(
    device: vk::Device,
    fns: &'a PipelineBinaryFns,
    binaries: &[CapturedBinary],
) -> Result<BinaryHandleGuard<'a>, vk::Result> {
    let prepared = PreparedBinaryImport::from_binaries(binaries);
    let keys_and_data = prepared.keys_and_data();
    let info = prepared.create_info(&keys_and_data);
    let mut guard = BinaryHandleGuard {
        device,
        fns,
        handles: vec![PipelineBinaryKHR::NULL; binaries.len()],
    };
    let mut handles_info = PipelineBinaryHandlesInfoKHR {
        s_type: STYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
        p_next: std::ptr::null_mut(),
        pipeline_binary_count: binaries.len() as u32,
        p_pipeline_binaries: guard.handles.as_mut_ptr(),
    };
    let res = unsafe {
        (fns.create_pipeline_binaries)(device, &info, std::ptr::null(), &mut handles_info)
    };
    if res != vk::Result::SUCCESS {
        return Err(res);
    }
    if handles_info.pipeline_binary_count as usize != binaries.len()
        || guard.handles.contains(&PipelineBinaryKHR::NULL)
    {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    Ok(guard)
}

unsafe fn create_from_binaries<I: StoredInfo>(
    raw: &ash::Device,
    fns: &PipelineBinaryFns,
    base: &I,
    binaries: &[CapturedBinary],
) -> Result<vk::Pipeline, vk::Result> {
    let handles = unsafe { import_binaries(raw.handle(), fns, binaries) }?;
    let binary_info = build_pipeline_binary_info(&handles.handles, base.next_ptr());
    let mut info = *base;
    info.set_next_ptr(std::ptr::from_ref(&binary_info).cast());
    let res = unsafe { info.create_one(raw, vk::PipelineCache::null()) };
    drop(handles);
    res
}

unsafe fn restore_from_entry<I: StoredInfo>(
    device: &VkDevice,
    fns: &PipelineBinaryFns,
    store: &PipelineBinaryStore,
    req: StoredRequest<'_>,
    base: &I,
    binaries: &[CapturedBinary],
) -> Result<vk::Pipeline, vk::Result> {
    let strip = nvdict::strip_on_restore(
        device.instance.is_nvidia_proprietary,
        device.instance.validation_enabled,
    );
    let stripped = if strip {
        nvdict::transcode_for_restore(binaries, store.dict_cache()).unwrap_or_else(|why| {
            crate::pipeline::faults::repack_refused(req.op, &why);
            None
        })
    } else {
        None
    };
    if let Some(stripped) = stripped {
        match unsafe { create_from_binaries(&device.raw, fns, base, &stripped) } {
            Ok(pipeline) => {
                crate::pipeline::faults::PBIN_REPACKED.hit();
                return Ok(pipeline);
            }
            Err(e) => {
                crate::pipeline::faults::repack_refused(req.op, &describe_result(e));
            }
        }
    }
    unsafe { create_from_binaries(&device.raw, fns, base, binaries) }
}

unsafe fn read_binary(
    device: vk::Device,
    fns: &PipelineBinaryFns,
    binary: PipelineBinaryKHR,
) -> Result<CapturedBinary, String> {
    if binary == PipelineBinaryKHR::NULL {
        return Err("null pipeline binary handle".to_owned());
    }
    let info = PipelineBinaryDataInfoKHR {
        s_type: STYPE_PIPELINE_BINARY_DATA_INFO_KHR,
        p_next: std::ptr::null(),
        pipeline_binary: binary,
    };
    let mut key = PipelineBinaryKeyKHR::default();
    let mut size = 0usize;
    let res = unsafe {
        (fns.get_pipeline_binary_data)(device, &info, &mut key, &mut size, std::ptr::null_mut())
    };
    if res != vk::Result::SUCCESS {
        return Err(format!("binary size query: {}", describe_result(res)));
    }
    if size == 0 || size as u64 > MAX_BINARY_BYTES {
        return Err(format!("unsupported binary size {size}"));
    }
    let mut data = vec![0u8; size];
    let res = unsafe {
        (fns.get_pipeline_binary_data)(device, &info, &mut key, &mut size, data.as_mut_ptr().cast())
    };
    if res != vk::Result::SUCCESS {
        return Err(format!("binary data read: {}", describe_result(res)));
    }
    data.truncate(size);
    let captured = CapturedBinary {
        key_size: key.key_size,
        key: key.key,
        data,
    };
    if !captured.is_storable() {
        return Err(format!(
            "invalid captured binary (key_size={}, data_len={})",
            captured.key_size,
            captured.data.len()
        ));
    }
    Ok(captured)
}

unsafe fn capture_binaries(
    device: vk::Device,
    fns: &PipelineBinaryFns,
    pipeline: vk::Pipeline,
) -> Result<Vec<CapturedBinary>, String> {
    let info = PipelineBinaryCreateInfoKHR {
        s_type: STYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
        p_next: std::ptr::null(),
        p_keys_and_data_info: std::ptr::null(),
        pipeline,
        p_pipeline_create_info: std::ptr::null(),
    };
    let mut handles_info = PipelineBinaryHandlesInfoKHR {
        s_type: STYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
        p_next: std::ptr::null_mut(),
        pipeline_binary_count: 0,
        p_pipeline_binaries: std::ptr::null_mut(),
    };
    let res = unsafe {
        (fns.create_pipeline_binaries)(device, &info, std::ptr::null(), &mut handles_info)
    };
    if res != vk::Result::SUCCESS {
        return Err(format!("binary count query: {}", describe_result(res)));
    }
    let count = handles_info.pipeline_binary_count as usize;
    if !(1..=MAX_BINARIES_PER_ENTRY).contains(&count) {
        return Err(format!("unsupported binary count {count}"));
    }
    let mut guard = BinaryHandleGuard {
        device,
        fns,
        handles: vec![PipelineBinaryKHR::NULL; count],
    };
    handles_info.p_pipeline_binaries = guard.handles.as_mut_ptr();
    let res = unsafe {
        (fns.create_pipeline_binaries)(device, &info, std::ptr::null(), &mut handles_info)
    };
    if res != vk::Result::SUCCESS {
        return Err(format!("binary capture: {}", describe_result(res)));
    }
    if handles_info.pipeline_binary_count as usize != count {
        return Err(format!(
            "captured binary count mismatch: expected {count}, got {}",
            handles_info.pipeline_binary_count
        ));
    }
    let mut out = Vec::with_capacity(count);
    for &binary in &guard.handles {
        out.push(unsafe { read_binary(device, fns, binary) }?);
    }
    drop(guard);
    Ok(out)
}

#[derive(Clone, Copy)]
pub(in crate::pipeline) struct StoredRequest<'a> {
    pub kind: StoredKind,
    pub op: &'static str,
    pub probing: bool,
    pub restore_only: bool,
    pub acquire_slot: Option<fn() -> ComputeCompileGuard>,
    pub restore_us: Option<&'a AtomicU64>,
}

fn should_skip_compile(req: &StoredRequest<'_>) -> bool {
    req.probing || req.restore_only
}

fn compile_required_err(op: &'static str) -> BackendError {
    vk_err(op, vk::Result::PIPELINE_COMPILE_REQUIRED)
}

fn timed_compile(
    key: ContentKey,
    req: StoredRequest<'_>,
    create: impl FnOnce() -> Result<vk::Pipeline, vk::Result>,
) -> BackendResult<vk::Pipeline> {
    let started = Instant::now();
    let slot = req.acquire_slot.map(|acquire| acquire());
    let acquired = Instant::now();
    let result = create();
    let compile_us = acquired.elapsed().as_micros() as u64;
    drop(slot);
    let wait_us = (acquired - started).as_micros() as u64;
    let error = result.as_ref().err();
    tracing::debug!(
        op = req.op, kind = ?req.kind,
        key = %crate::device::pipeline_binary::hex_lower(key.as_bytes()),
        wait_us, compile_us, ?error,
        "Vulkan pipeline creation"
    );
    result.map_err(|e| vk_err(req.op, e))
}

fn create_stored_inner<I: StoredInfo, L>(
    device: &VkDevice,
    store: Option<&PipelineBinaryStore>,
    key: ContentKey,
    req: StoredRequest<'_>,
    info: &I,
    skip_restore: bool,
    legacy_cache: impl FnOnce() -> (L, vk::PipelineCache),
) -> BackendResult<(vk::Pipeline, bool)> {
    let Some(pb) = device.pipeline_binary.as_ref() else {
        if req.restore_only {
            return Err(compile_required_err(req.op));
        }
        return timed_compile(key, req, || {
            let (_lease, cache) = legacy_cache();
            unsafe { info.create_one(&device.raw, cache) }
        }).map(|p| (p, false));
    };
    let mut base = *info;
    base.set_create_flags(
        base.create_flags() & !vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
    );
    let Some(store) = store else {
        if should_skip_compile(&req) {
            return Err(compile_required_err(req.op));
        }
        return timed_compile(key, req, || unsafe {
            base.create_one(&device.raw, vk::PipelineCache::null())
        }).map(|p| (p, false));
    };
    let handle = device.raw.handle();
    if !skip_restore {
        let restore_began = Instant::now();
        if let Some(entry) = store.get(&key) {
            match unsafe { restore_from_entry(device, &pb.fns, store, req, &base, &entry.binaries) } {
                Ok(pipeline) => {
                    if let Some(acc) = req.restore_us {
                        crate::pipeline::restore_log::note(
                            req.kind,
                            acc,
                            restore_began.elapsed().as_micros() as u64,
                        );
                    }
                    store.note_hit();
                    return Ok((pipeline, true));
                }
                Err(e) => {
                    crate::pipeline::faults::restore_failed(req.op, &describe_result(e));
                    store.note_fallback();
                    tracing::debug!(
                        op = req.op,
                        kind = ?req.kind,
                        result = %describe_result(e),
                        "pipeline binary load failed; recompiling"
                    );
                }
            }
        }
    }
    if should_skip_compile(&req) {
        return Err(compile_required_err(req.op));
    }
    let mut flags2 =
        vk::PipelineCreateFlags2CreateInfoKHR::default().flags(capture_flags2(base.create_flags()));
    flags2.p_next = base.next_ptr();
    let mut capture_info = base;
    capture_info.set_next_ptr(std::ptr::from_ref(&flags2).cast());
    let pipeline = timed_compile(key, req, || unsafe {
        capture_info.create_one(&device.raw, vk::PipelineCache::null())
    })?;
    let captured = {
        let _release = CapturedDataGuard {
            device: handle,
            fns: &pb.fns,
            pipeline,
        };
        unsafe { capture_binaries(handle, &pb.fns, pipeline) }
    };
    match captured {
        Ok(binaries) => {
            if let Err(e) = store.put(&key, req.kind, &binaries, &[]) {
                crate::pipeline::faults::PBIN_PERSIST_FAILED.hit();
                tracing::warn!(op = req.op, error = %e, "failed to persist pipeline binary entry");
            }
        }
        Err(why) => {
            tracing::debug!(
                op = req.op,
                kind = ?req.kind,
                why = %why,
                "pipeline binary capture failed"
            );
        }
    }
    Ok((pipeline, false))
}

#[allow(dead_code)]
pub(in crate::pipeline) fn create_graphics_stored<L>(
    device: &VkDevice,
    store: Option<&PipelineBinaryStore>,
    key: ContentKey,
    req: StoredRequest<'_>,
    info: &vk::GraphicsPipelineCreateInfo<'_>,
    legacy_cache: impl FnOnce() -> (L, vk::PipelineCache),
) -> BackendResult<(vk::Pipeline, bool)> {
    create_stored_inner(device, store, key, req, info, false, legacy_cache)
}

pub(in crate::pipeline) fn create_graphics_stored_with_skip<L>(
    device: &VkDevice,
    store: Option<&PipelineBinaryStore>,
    key: ContentKey,
    req: StoredRequest<'_>,
    info: &vk::GraphicsPipelineCreateInfo<'_>,
    skip_restore: bool,
    legacy_cache: impl FnOnce() -> (L, vk::PipelineCache),
) -> BackendResult<(vk::Pipeline, bool)> {
    create_stored_inner(device, store, key, req, info, skip_restore, legacy_cache)
}

#[allow(dead_code)]
pub(in crate::pipeline) fn create_compute_stored<L>(
    device: &VkDevice,
    store: Option<&PipelineBinaryStore>,
    key: ContentKey,
    req: StoredRequest<'_>,
    info: &vk::ComputePipelineCreateInfo<'_>,
    legacy_cache: impl FnOnce() -> (L, vk::PipelineCache),
) -> BackendResult<(vk::Pipeline, bool)> {
    create_stored_inner(device, store, key, req, info, false, legacy_cache)
}

impl PipelineManager {
    pub(in crate::pipeline) fn store_contains(&self, key: &ContentKey) -> bool {
        self.device.pipeline_binary.is_some()
            && self.binary_store.get().is_some_and(|store| store.contains(key))
    }

    fn restore_us_counter(&self, kind: StoredKind) -> Option<&AtomicU64> {
        match kind {
            StoredKind::Compute | StoredKind::ComputeObject => Some(&self.stats.restore_compute_us),
            StoredKind::Monolithic => Some(&self.stats.restore_mono_us),
            StoredKind::PreRastLib => Some(&self.stats.restore_pre_rast_us),
            StoredKind::FragLib => Some(&self.stats.restore_frag_us),
            StoredKind::LtoLink => None,
        }
    }

    pub(in crate::pipeline) fn restore_graphics_binary(
        &self,
        key: ContentKey,
        kind: StoredKind,
        op: &'static str,
        info: &vk::GraphicsPipelineCreateInfo<'_>,
    ) -> BackendResult<vk::Pipeline> {
        let req = StoredRequest {
            kind,
            op,
            probing: probe_active(),
            restore_only: true,
            acquire_slot: None,
            restore_us: self.restore_us_counter(kind),
        };
        create_stored_inner(&self.device, self.binary_store.get(), key, req, info, false, || {
            self.current_cache()
        })
        .map(|(p, _)| p)
    }

    pub(in crate::pipeline) fn create_graphics_binary_after_restore(
        &self,
        key: ContentKey,
        kind: StoredKind,
        op: &'static str,
        info: &vk::GraphicsPipelineCreateInfo<'_>,
        skip_restore: bool,
    ) -> BackendResult<(vk::Pipeline, bool)> {
        let req = StoredRequest {
            kind,
            op,
            probing: probe_active(),
            restore_only: false,
            acquire_slot: Some(acquire_gfx_compile_slot),
            restore_us: self.restore_us_counter(kind),
        };
        create_stored_inner(
            &self.device,
            self.binary_store.get(),
            key,
            req,
            info,
            skip_restore,
            || self.current_cache(),
        )
    }

    #[allow(dead_code)]
    pub(in crate::pipeline) fn create_graphics_binary(
        &self,
        key: ContentKey,
        kind: StoredKind,
        op: &'static str,
        info: &vk::GraphicsPipelineCreateInfo<'_>,
    ) -> BackendResult<(vk::Pipeline, bool)> {
        self.create_graphics_binary_after_restore(key, kind, op, info, false)
    }

    pub(in crate::pipeline) fn restore_compute_binary(
        &self,
        key: ContentKey,
        op: &'static str,
        info: &vk::ComputePipelineCreateInfo<'_>,
    ) -> BackendResult<vk::Pipeline> {
        let req = StoredRequest {
            kind: StoredKind::Compute,
            op,
            probing: probe_active(),
            restore_only: true,
            acquire_slot: None,
            restore_us: Some(&self.stats.restore_compute_us),
        };
        create_stored_inner(&self.device, self.binary_store.get(), key, req, info, false, || {
            self.current_cache()
        })
        .map(|(p, _)| p)
    }

    pub(in crate::pipeline) fn create_compute_binary_after_restore(
        &self,
        key: ContentKey,
        op: &'static str,
        info: &vk::ComputePipelineCreateInfo<'_>,
        skip_restore: bool,
    ) -> BackendResult<(vk::Pipeline, bool)> {
        let req = StoredRequest {
            kind: StoredKind::Compute,
            op,
            probing: probe_active(),
            restore_only: false,
            acquire_slot: Some(acquire_compute_compile_slot),
            restore_us: Some(&self.stats.restore_compute_us),
        };
        create_stored_inner(
            &self.device,
            self.binary_store.get(),
            key,
            req,
            info,
            skip_restore,
            || self.current_cache(),
        )
    }

    #[allow(dead_code)]
    pub(in crate::pipeline) fn create_compute_binary(
        &self,
        key: ContentKey,
        op: &'static str,
        info: &vk::ComputePipelineCreateInfo<'_>,
    ) -> BackendResult<(vk::Pipeline, bool)> {
        self.create_compute_binary_after_restore(key, op, info, false)
    }

    pub(in crate::pipeline) fn helper_lib_flags(
        &self,
        flags: vk::PipelineCreateFlags,
    ) -> vk::PipelineCreateFlags {
        strip_probe_fail(flags, self.device.pipeline_binary.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::binary_store::{AliasKey, StoreFingerprint};

    #[test]
    fn restore_only_flag_and_sidecar_roundtrip() {
        let acc = AtomicU64::new(0);
        let req_restore = StoredRequest {
            kind: StoredKind::Monolithic,
            op: "restore monolithic graphics pipeline",
            probing: false,
            restore_only: true,
            acquire_slot: None,
            restore_us: Some(&acc),
        };
        assert!(should_skip_compile(&req_restore));
        assert!(compile_required_err(req_restore.op).is_compile_required());

        let req_normal = StoredRequest { restore_only: false, ..req_restore };
        assert!(!should_skip_compile(&req_normal));

        let req_probe = StoredRequest { probing: true, ..req_normal };
        assert!(should_skip_compile(&req_probe));

        let dir = std::env::temp_dir().join(format!(
            "vesuvite-vk-pbin-vktest-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let fp = StoreFingerprint([0x5a; 32]);
        let store = PipelineBinaryStore::open(&dir, fp).expect("open store");
        let key = ContentKey([0x31; 32]);
        let missing = ContentKey([0x32; 32]);
        assert!(!store.contains(&key));
        assert!(!store.contains(&missing));

        let bin = CapturedBinary {
            key_size: 16,
            key: [0x7c; crate::device::pipeline_binary::MAX_PIPELINE_BINARY_KEY_SIZE_KHR],
            data: b"mono-binary-payload".to_vec(),
        };
        store
            .put(&key, StoredKind::Monolithic, std::slice::from_ref(&bin), b"entry-sidecar")
            .expect("put");
        assert!(store.contains(&key));
        let got = store.get(&key).expect("get");
        assert_eq!(got.binaries, vec![bin]);
        assert_eq!(got.sidecar, b"entry-sidecar");

        let alias = AliasKey([0x88; 32]);
        store
            .put_alias(&alias, &[key], b"alias-sidecar-bytes")
            .expect("put_alias");
        let rec = store.alias(&alias).expect("alias");
        assert_eq!(rec.content, vec![key]);
        assert_eq!(rec.sidecar, b"alias-sidecar-bytes");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn binary_restore_and_capture_preserve_pipeline_robustness_pnext() {
        let mut robust = crate::pipeline::helpers::ssbo_pipeline_robustness_info();
        let robust_ptr: *const c_void = std::ptr::from_ref(&robust).cast();
        let gfx_base = vk::GraphicsPipelineCreateInfo::default().push_next(&mut robust);
        let handles = [PipelineBinaryKHR(7)];
        let binary_info = build_pipeline_binary_info(&handles, gfx_base.next_ptr());
        assert_eq!(binary_info.p_next, robust_ptr);

        let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default()
            .flags(capture_flags2(gfx_base.create_flags()));
        flags2.p_next = gfx_base.next_ptr();
        assert_eq!(flags2.p_next, robust_ptr);

        let mut cs_robust = crate::pipeline::helpers::ssbo_pipeline_robustness_info();
        let cs_robust_ptr: *const c_void = std::ptr::from_ref(&cs_robust).cast();
        let cs_base = vk::ComputePipelineCreateInfo::default().push_next(&mut cs_robust);
        let cs_binary_info = build_pipeline_binary_info(&handles, cs_base.next_ptr());
        assert_eq!(cs_binary_info.p_next, cs_robust_ptr);
    }
}

#[cfg(test)]
#[path = "vk_card_tests.rs"]
mod card_tests;
