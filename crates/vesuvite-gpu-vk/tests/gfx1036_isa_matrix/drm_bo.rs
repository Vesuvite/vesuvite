use std::ffi::c_void;
use std::fs::{self, OpenOptions};
use std::os::fd::{IntoRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Mutex;

use super::drm_ffi::*;
use super::types::*;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceIdentity {
    pub render_node: PathBuf,
    pub pci_bdf: String,
    pub driver_major: u32,
    pub driver_minor: u32,
    pub device_id: u32,
    pub family: u32,
    pub external_rev: u32,
    pub ring: u32,
    pub ib_start_alignment: u32,
    pub ib_size_alignment: u32,
    pub num_se: u32,
    pub num_sa_per_se: u32,
    pub cu_bitmap: [[u32; 4]; 4],
}

fn discovery_error(e: impl std::fmt::Display) -> Failure {
    raw_failure(FailurePhase::Preflight, e.to_string())
}

fn read(path: &Path) -> Result<String, Failure> {
    fs::read_to_string(path).map_err(|e| discovery_error(format!("{}: {e}", path.display())))
}

fn kfd_property(properties: &str, key: &str) -> Option<u32> {
    properties.lines().find_map(|line| {
        let mut fields = line.split_whitespace();
        if fields.next()? == key {
            fields.next()?.parse().ok()
        } else {
            None
        }
    })
}

pub fn discover_gfx1036_node() -> Result<(PathBuf, String), Failure> {
    let mut minors = Vec::new();
    for node in fs::read_dir("/sys/class/kfd/kfd/topology/nodes").map_err(discovery_error)? {
        let properties = read(&node.map_err(discovery_error)?.path().join("properties"))?;
        if kfd_property(&properties, "gfx_target_version") == Some(100306) {
            minors.push(
                kfd_property(&properties, "drm_render_minor")
                    .ok_or_else(|| discovery_error("gfx1036 KFD node missing render minor"))?,
            );
        }
    }
    let mut matches = Vec::new();
    for node in fs::read_dir("/dev/dri").map_err(discovery_error)? {
        let node = node.map_err(discovery_error)?;
        let name = node.file_name();
        let Some(minor) = name
            .to_str()
            .and_then(|s| s.strip_prefix("renderD"))
            .and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };
        if !minors.contains(&minor) {
            continue;
        }
        let device = Path::new("/sys/class/drm").join(name).join("device");
        if read(&device.join("vendor"))?.trim() != "0x1002"
            || read(&device.join("device"))?.trim() != "0x164e"
        {
            continue;
        }
        let pci = device.canonicalize().map_err(discovery_error)?;
        let bdf = pci
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| discovery_error("missing PCI BDF"))?;
        if minors.iter().filter(|&&m| m == minor).count() != 1 {
            return Err(discovery_error(format!(
                "ambiguous KFD render minor {minor}"
            )));
        }
        matches.push((node.path(), bdf.to_owned()));
    }
    if matches.len() != 1 {
        return Err(discovery_error(format!(
            "expected one gfx1036 render node, found {matches:?}"
        )));
    }
    Ok(matches.remove(0))
}

macro_rules! call {
    ($api:expr, $phase:ident, $name:ident($($arg:expr),* $(,)?)) => {{
        let ret = unsafe { ($api.$name)($($arg),*) };
        drm_result(FailurePhase::$phase, stringify!($name), ret)
    }};
}

macro_rules! release {
    ($api:expr, $name:ident($($arg:expr),* $(,)?)) => {
        if let Err(e) = call!($api, Submit, $name($($arg),*)) {
            eprintln!("{e}");
        }
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoId(pub(super) usize);

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BoKind {
    Code,
    Ib,
    Data,
    GuestTable,
}

#[derive(Default)]
pub(super) struct MappedBo {
    pub(super) handle: AmdgpuBoHandle,
    pub(super) cpu: *mut c_void,
    pub(super) range: AmdgpuVaHandle,
    pub(super) va: u64,
    pub(super) size: u64,
    pub(super) kms: u32,
    pub(super) mapped: bool,
}

impl MappedBo {
    fn destroy(mut self, device: AmdgpuDeviceHandle, api: &DrmSymbols) -> Result<(), Failure> {
        if self.mapped {
            if let Err(mut err) = call!(
                api,
                Submit,
                amdgpu_bo_va_op_raw(
                    device,
                    self.handle,
                    0,
                    self.size,
                    self.va,
                    0,
                    AMDGPU_VA_OP_UNMAP
                )
            ) {
                err.is_gpu_fault = true;
                return Err(err);
            }
            self.mapped = false;
        }
        let mut first_err: Option<Failure> = None;
        if !self.range.is_null() {
            if let Err(e) = call!(api, Submit, amdgpu_va_range_free(self.range)) {
                first_err.get_or_insert(e);
            } else {
                self.range = ptr::null_mut();
            }
        }
        if !self.cpu.is_null() {
            if let Err(e) = call!(api, Submit, amdgpu_bo_cpu_unmap(self.handle)) {
                first_err.get_or_insert(e);
            } else {
                self.cpu = ptr::null_mut();
            }
        }
        if !self.handle.is_null() {
            if let Err(e) = call!(api, Submit, amdgpu_bo_free(self.handle)) {
                first_err.get_or_insert(e);
            } else {
                self.handle = ptr::null_mut();
            }
        }
        match first_err {
            None => Ok(()),
            Some(mut err) => {
                err.is_gpu_fault = true;
                Err(err)
            }
        }
    }
}

pub(super) struct BoList {
    pub(super) handle: u32,
    pub(super) _entries: Vec<DrmAmdgpuBoListEntry>,
}

pub struct Session {
    api: Box<dyn DrmApi>,
    fd: RawFd,
    pub(super) device: AmdgpuDeviceHandle,
    pub(super) context: AmdgpuContextHandle,
    pub(super) alignment: u64,
    pub(super) bos: Vec<MappedBo>,
    pub(super) list: Option<BoList>,
    ib: DrmAmdgpuCsChunkIb,
    chunk: DrmAmdgpuCsChunk,
}

fn submit_error(detail: impl Into<String>) -> Failure {
    raw_failure(FailurePhase::Submit, detail)
}

impl Session {
    pub(super) fn new(api: Box<dyn DrmApi>, fd: RawFd) -> Self {
        Self {
            api,
            fd,
            device: ptr::null_mut(),
            context: ptr::null_mut(),
            alignment: 0,
            bos: Vec::new(),
            list: None,
            ib: DrmAmdgpuCsChunkIb::default(),
            chunk: DrmAmdgpuCsChunk::default(),
        }
    }

    pub fn open() -> Result<(DeviceIdentity, SessionState), Failure> {
        let (render_node, pci_bdf) = discover_gfx1036_node()?;
        let api = Box::new(LiveDrmApi::load()?);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&render_node)
            .map_err(discovery_error)?;
        let mut session = Box::new(Self::new(api, file.into_raw_fd()));
        let api = session.api.symbols();
        let (mut driver_major, mut driver_minor) = (0, 0);
        call!(
            api,
            Preflight,
            amdgpu_device_initialize2(
                session.fd,
                // Its own GPUVM, so a fault query never reports another session of this process.
                false,
                &mut driver_major,
                &mut driver_minor,
                &mut session.device
            )
        )?;
        let mut dev = DrmAmdgpuInfoDevice::default();
        call!(
            api,
            Preflight,
            amdgpu_query_info(
                session.device,
                AMDGPU_INFO_DEV_INFO,
                size_of_val(&dev) as u32,
                ptr::from_mut(&mut dev).cast()
            )
        )?;
        if dev.device_id() != 0x164e || dev.family() != AMDGPU_FAMILY_GC_10_3_6 {
            return Err(discovery_error(format!(
                "unexpected device {:#x}, family {}",
                dev.device_id(),
                dev.family()
            )));
        }
        let mut ip = DrmAmdgpuInfoHwIp::default();
        call!(
            api,
            Preflight,
            amdgpu_query_hw_ip_info(session.device, AMDGPU_HW_IP_COMPUTE, 0, &mut ip)
        )?;
        if ip.available_rings == 0 {
            return Err(discovery_error("no compute rings"));
        }
        for n in [
            dev.virtual_address_alignment(),
            dev.gart_page_size(),
            ip.ib_start_alignment,
            ip.ib_size_alignment,
        ] {
            if !n.is_power_of_two() {
                return Err(discovery_error(format!("invalid DRM alignment {n}")));
            }
        }
        session.alignment = u64::from(
            dev.virtual_address_alignment()
                .max(dev.gart_page_size())
                .max(ip.ib_start_alignment)
                .max(256),
        );
        call!(
            api,
            Preflight,
            amdgpu_cs_ctx_create(session.device, &mut session.context)
        )?;
        let identity = DeviceIdentity {
            render_node,
            pci_bdf,
            driver_major,
            driver_minor,
            device_id: dev.device_id(),
            family: dev.family(),
            external_rev: dev.external_rev(),
            ring: ip.available_rings.trailing_zeros(),
            ib_start_alignment: ip.ib_start_alignment,
            ib_size_alignment: ip.ib_size_alignment,
            num_se: dev.num_shader_engines(),
            num_sa_per_se: dev.num_shader_arrays_per_engine(),
            cu_bitmap: dev.cu_bitmap(),
        };
        Ok((identity, SessionState::Ready(session)))
    }

    pub fn allocate(&mut self, bytes: usize, kind: BoKind) -> Result<BoId, Failure> {
        let size = (bytes as u64)
            .checked_next_multiple_of(self.alignment)
            .filter(|&s| s > 0 && s <= isize::MAX as u64)
            .ok_or_else(|| submit_error(format!("invalid BO size {bytes}")))?;
        let mut req = AmdgpuBoAllocRequest {
            alloc_size: size,
            phys_alignment: self.alignment,
            preferred_heap: AMDGPU_GEM_DOMAIN_GTT,
            _pad: 0,
            flags: AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED,
        };
        let api = self.api.symbols();
        let id = BoId(self.bos.len());
        self.bos.push(MappedBo {
            size,
            ..Default::default()
        });
        let bo = &mut self.bos[id.0];
        call!(
            api,
            Submit,
            amdgpu_bo_alloc(self.device, &mut req, &mut bo.handle)
        )?;
        call!(api, Submit, amdgpu_bo_cpu_map(bo.handle, &mut bo.cpu))?;
        if bo.cpu.is_null() {
            return Err(submit_error("libdrm returned a null CPU mapping"));
        }
        let flags = if kind == BoKind::GuestTable {
            AMDGPU_VA_RANGE_32_BIT
        } else {
            0
        };
        call!(
            api,
            Submit,
            amdgpu_va_range_alloc(
                self.device,
                AMDGPU_GPU_VA_RANGE_GENERAL,
                size,
                self.alignment,
                0,
                &mut bo.va,
                &mut bo.range,
                flags
            )
        )?;
        let limit = if kind == BoKind::GuestTable {
            1u64 << 32
        } else {
            1u64 << 48
        };
        if bo.va == 0
            || bo.va % self.alignment != 0
            || bo.va.checked_add(size).is_none_or(|end| end > limit)
        {
            return Err(submit_error(format!(
                "invalid VA {:#x} size {size} limit {limit:#x}",
                bo.va
            )));
        }
        // GFX10.3 CPF requires EXECUTABLE on PM4 indirect buffers in addition to shader code.
        let permissions = AMDGPU_VM_PAGE_READABLE
            | match kind {
                BoKind::Code | BoKind::Ib => AMDGPU_VM_PAGE_EXECUTABLE,
                BoKind::GuestTable => 0,
                BoKind::Data => AMDGPU_VM_PAGE_WRITABLE,
            };
        call!(
            api,
            Submit,
            amdgpu_bo_va_op_raw(
                self.device,
                bo.handle,
                0,
                size,
                bo.va,
                permissions,
                AMDGPU_VA_OP_MAP
            )
        )?;
        bo.mapped = true;
        call!(
            api,
            Submit,
            amdgpu_bo_export(bo.handle, AMDGPU_BO_HANDLE_TYPE_KMS, &mut bo.kms)
        )?;
        unsafe { ptr::write_bytes(bo.cpu.cast::<u8>(), 0, size as usize) };
        Ok(id)
    }

    /// The kernel's record of this session's last GPUVM fault; zero while it had none.
    pub fn gpuvm_fault(&self) -> Result<DrmAmdgpuInfoGpuvmFault, Failure> {
        let mut fault = DrmAmdgpuInfoGpuvmFault::default();
        call!(
            self.api.symbols(),
            Readback,
            amdgpu_query_info(
                self.device,
                AMDGPU_INFO_GPUVM_FAULT,
                size_of_val(&fault) as u32,
                ptr::from_mut(&mut fault).cast()
            )
        )?;
        Ok(fault)
    }

    pub fn va(&self, id: BoId) -> u64 {
        self.bos[id.0].va
    }

    /// The allocated bytes of a BO, its requested size rounded up.
    pub fn size(&self, id: BoId) -> usize {
        self.bos[id.0].size as usize
    }

    pub fn write(&mut self, id: BoId, offset: usize, bytes: &[u8]) -> Result<(), Failure> {
        let bo = &self.bos[id.0];
        if offset
            .checked_add(bytes.len())
            .is_none_or(|end| end > bo.size as usize)
        {
            return Err(submit_error("BO write out of range"));
        }
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), bo.cpu.cast::<u8>().add(offset), bytes.len())
        };
        Ok(())
    }

    pub fn read(&self, id: BoId, bytes: usize) -> Result<Vec<u8>, Failure> {
        let bo = &self.bos[id.0];
        if bytes > bo.size as usize {
            return Err(raw_failure(FailurePhase::Readback, "BO read out of range"));
        }
        Ok(unsafe { std::slice::from_raw_parts(bo.cpu.cast::<u8>(), bytes) }.to_vec())
    }

    fn destroy_list(&mut self) -> Result<(), Failure> {
        if let Some(list) = &self.list {
            call!(
                self.api.symbols(),
                Submit,
                amdgpu_bo_list_destroy_raw(self.device, list.handle)
            )
            .map_err(|mut err| {
                err.is_gpu_fault = true;
                err
            })?;
            self.list = None;
        }
        Ok(())
    }

    pub fn truncate(&mut self, keep: usize) -> Result<(), Failure> {
        self.destroy_list()?;
        while self.bos.len() > keep {
            let bo = self.bos.pop().unwrap();
            bo.destroy(self.device, self.api.symbols())?;
        }
        Ok(())
    }

    pub fn bo_count(&self) -> usize {
        self.bos.len()
    }

    pub(super) fn prepare(&mut self, ids: &[BoId], ib: BoId, bytes: u32, ring: u32) -> Result<(), Failure> {
        self.destroy_list()?;
        let mut entries = ids
            .iter()
            .map(|id| {
                let bo = self
                    .bos
                    .get(id.0)
                    .filter(|bo| bo.mapped)
                    .ok_or_else(|| submit_error("unknown BO in residency list"))?;
                Ok(DrmAmdgpuBoListEntry {
                    bo_handle: bo.kms,
                    bo_priority: 0,
                })
            })
            .collect::<Result<Vec<_>, Failure>>()?;
        let count =
            u32::try_from(entries.len()).map_err(|_| submit_error("too many resident BOs"))?;
        let mut handle = 0;
        call!(
            self.api.symbols(),
            Submit,
            amdgpu_bo_list_create_raw(self.device, count, entries.as_mut_ptr(), &mut handle)
        )?;
        self.list = Some(BoList {
            handle,
            _entries: entries,
        });
        self.ib = DrmAmdgpuCsChunkIb {
            flags: AMDGPU_IB_FLAG_EMIT_MEM_SYNC,
            va_start: self.va(ib),
            ib_bytes: bytes,
            ip_type: AMDGPU_HW_IP_COMPUTE,
            ring,
            ..Default::default()
        };
        Ok(())
    }
    #[cfg(test)]
    pub(super) fn push_fake_mapped_bo_for_test(&mut self) {
        self.bos.push(MappedBo {
            handle: ptr::dangling_mut(),
            cpu: ptr::dangling_mut(),
            range: ptr::dangling_mut(),
            va: 0x3000 + (self.bos.len() as u64) * 0x1000,
            size: 4096,
            kms: 1,
            mapped: true,
        });
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Err(e) = self.truncate(0) {
            eprintln!("{e}");
            return;
        }
        let api = self.api.symbols();
        if !self.context.is_null() {
            release!(api, amdgpu_cs_ctx_free(self.context));
        }
        if !self.device.is_null() {
            release!(api, amdgpu_device_deinitialize(self.device));
        }
        self.api.close(self.fd);
    }
}

#[derive(Debug)]
pub(super) struct QuarantineRecord {
    pub(super) address: usize,
    pub(super) reason: String,
}

pub(super) static QUARANTINE: Mutex<Vec<QuarantineRecord>> = Mutex::new(Vec::new());

/// What the kernel sets on the signalled fence of a job it killed: guilty, cancelled, or lost to another job's reset.
const FENCE_ERRORS: [i32; 3] = [libc::ETIME, libc::ECANCELED, libc::ENODATA];

fn killed(failure: Failure) -> Failure {
    Failure {
        is_gpu_fault: true,
        ..failure
    }
}

pub enum SessionState {
    Ready(Box<Session>),
    Quarantined(String),
}

impl SessionState {
    pub fn ready(&mut self) -> Result<&mut Session, Failure> {
        match self {
            Self::Ready(session) => Ok(session),
            Self::Quarantined(reason) => Err(Failure {
                is_gpu_fault: true,
                ..submit_error(format!("quarantined: {reason}"))
            }),
        }
    }

    pub(super) fn quarantine_ready(&mut self, reason: String) {
        let SessionState::Ready(leaked) =
            std::mem::replace(self, SessionState::Quarantined(reason.clone()))
        else {
            return;
        };
        let address = ptr::from_mut(Box::leak(leaked)) as usize;
        QUARANTINE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(QuarantineRecord { address, reason });
    }

    pub fn truncate(&mut self, keep: usize) -> Result<(), Failure> {
        let SessionState::Ready(session) = self else {
            return Ok(());
        };
        if let Err(mut err) = session.truncate(keep) {
            err.is_gpu_fault = true;
            self.quarantine_ready(err.to_string());
            return Err(err);
        }
        Ok(())
    }

    /// Submits, and quarantines the session unless the job ended cleanly.
    pub fn submit(&mut self, ids: &[BoId], ib: BoId, bytes: u32, ring: u32) -> Result<(), Failure> {
        match self.submit_until_signalled(ids, ib, bytes, ring)? {
            None => Ok(()),
            Some(killed) => {
                self.quarantine_ready(killed.to_string());
                Err(killed)
            }
        }
    }

    /// Submits and waits for the fence to signal, which leaves the GPU done with every BO. Returns how the kernel says it
    /// killed the job, if it does: a kill it has yet to record when the fence signals goes unreported here.
    pub fn submit_until_signalled(
        &mut self,
        ids: &[BoId],
        ib: BoId,
        bytes: u32,
        ring: u32,
    ) -> Result<Option<Failure>, Failure> {
        if let Err(err) = self.ready()?.prepare(ids, ib, bytes, ring) {
            if err.is_gpu_fault {
                self.quarantine_ready(err.to_string());
            }
            return Err(err);
        }
        let mut guard = InFlightGuard::arm(self);
        match guard.submit_and_wait() {
            Ok(killed) => {
                guard.disarm();
                Ok(killed)
            }
            Err(mut failure) => {
                failure.is_gpu_fault = true;
                *guard.state = Self::Quarantined(failure.to_string());
                Err(failure)
            }
        }
    }
}

pub(super) struct InFlightGuard<'a> {
    state: &'a mut SessionState,
    session: Option<Box<Session>>,
}

impl<'a> InFlightGuard<'a> {
    pub(super) fn arm(state: &'a mut SessionState) -> Self {
        let pending = SessionState::Quarantined("unwind during submission".to_owned());
        let SessionState::Ready(session) = std::mem::replace(state, pending) else {
            unreachable!()
        };
        Self {
            state,
            session: Some(session),
        }
    }

    fn submit_and_wait(&mut self) -> Result<Option<Failure>, Failure> {
        let session = self.session.as_deref_mut().unwrap();
        let api = session.api.symbols();
        session.chunk = DrmAmdgpuCsChunk {
            chunk_id: AMDGPU_CS_CHUNK_ID_IB,
            length_dw: (size_of_val(&session.ib) / 4) as u32,
            chunk_data: ptr::from_mut(&mut session.ib) as u64,
        };
        let mut fence = AmdgpuCsFence {
            context: session.context,
            ip_type: AMDGPU_HW_IP_COMPUTE,
            ip_instance: 0,
            ring: session.ib.ring,
            _pad: 0,
            fence: 0,
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        call!(
            api,
            Submit,
            amdgpu_cs_submit_raw2(
                session.device,
                session.context,
                session.list.as_ref().unwrap().handle,
                1,
                &mut session.chunk,
                &mut fence.fence
            )
        )?;
        let mut expired = 0;
        let ret = unsafe {
            (api.amdgpu_cs_query_fence_status)(&mut fence, 5_000_000_000, 0, &mut expired)
        };
        let status = drm_result(FailurePhase::Wait, "amdgpu_cs_query_fence_status", ret);
        if FENCE_ERRORS.contains(&-ret) {
            return Ok(status.err().map(killed));
        }
        status?;
        if expired == 0 {
            return Err(raw_failure(
                FailurePhase::Wait,
                format!("compute fence {} timed out after 5s", fence.fence),
            ));
        }
        let mut flags = u64::MAX;
        call!(
            api,
            Wait,
            amdgpu_cs_query_reset_state2(session.context, &mut flags)
        )?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        Ok((flags != 0).then(|| {
            killed(raw_failure(
                FailurePhase::Wait,
                format!("compute reset flags {flags:#x}"),
            ))
        }))
    }

    fn disarm(mut self) {
        *self.state = SessionState::Ready(self.session.take().unwrap());
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if let Some(session) = self.session.take() {
            let address = ptr::from_mut(Box::leak(session)) as usize;
            let SessionState::Quarantined(reason) = self.state else {
                unreachable!()
            };
            QUARANTINE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(QuarantineRecord {
                    address,
                    reason: reason.clone(),
                });
        }
    }
}
