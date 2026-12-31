//! Runs captured compute code on the `gfx1036` iGPU through a bare PM4 compute IB.

use std::fmt;

use super::drm_bo::{BoId, BoKind, DeviceIdentity, Session, SessionState};
use super::pm4::{ComputeState, append_compute_barrier, append_dispatch, append_write_data, pad_ib};
use super::program::{NativeLaunch, USER_SGPRS};
use super::types::{Failure, FailurePhase, Wave};

/// The dword behind every buffer's payload, up to the end of its allocation.
const GUARD: [u8; 4] = [0xa5, 0xa5, 0x5a, 0x5a];
const GUARD_BYTES: usize = 256;
/// `s_code_end` past the program, so instruction prefetch never leaves its allocation.
const CODE_END: [u8; 4] = 0xbf9f_0000_u32.to_le_bytes();
const CODE_END_DWORDS: usize = 128;
/// What the command processor writes once every wave of the IB ended.
const COMPLETE: u32 = 0xc001_cafe;
/// The first DRM minor version whose kernel reports GPUVM faults.
const VM_FAULT_DRM_MINOR: u32 = 55;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocSite {
    Table { index: usize, byte: usize },
    Buffer { index: usize, byte: usize },
    UserSgpr { part: usize, index: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocTarget {
    Buffer(usize),
    /// Read-only to the program and below 4 GiB.
    Table(usize),
}

/// How an address is written at its site. Bits of the site that hold no address bit are kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocEncoding {
    /// Two dwords, all 64 bits.
    Va64,
    /// One dword; the target must be a [`RelocTarget::Table`].
    Va32,
    /// The 48-bit base of a `V#` in words 0-1; bits 16-31 of word 1 (stride, swizzle) stay.
    VSharpBase,
    /// `va >> 8` of a `T#`: word 0 and bits 0-7 of word 1; the address must be a multiple of `alignment`, at least 256.
    TSharpBase { alignment: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reloc {
    pub site: RelocSite,
    pub target: RelocTarget,
    pub byte_offset: u64,
    pub encoding: RelocEncoding,
}

/// One `DISPATCH_DIRECT`. A part sees every write of the parts before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativePart {
    pub groups: [u32; 3],
    pub user_data: [u32; USER_SGPRS as usize],
}

#[derive(Debug, Clone)]
pub struct NativeCase<'a> {
    pub launch: &'a NativeLaunch,
    /// Memory the program may read and write, with a guard behind each.
    pub buffers: Vec<Vec<u8>>,
    /// Read-only memory below 4 GiB: descriptor heaps, tables and spilled user data.
    pub tables: Vec<Vec<u8>>,
    pub relocs: Vec<Reloc>,
    pub parts: Vec<NativePart>,
}

/// Why a case has no native result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeFailure {
    /// The case contradicts itself; nothing was submitted.
    Invalid(String),
    /// The GPU accessed an unmapped page or wrote a read-only one. The faulting wave stalls until the kernel's compute
    /// timeout (2 s) resets the ring, so the case took that long and left partial outputs.
    VmFault { addr: u64, status: u32 },
    /// A fault the kernel reported only after the run that caused it had returned its bytes, which are worthless.
    LateVmFault { addr: u64, status: u32 },
    /// The program wrote past the end of a buffer.
    GuardOverwritten { buffer: usize, byte: usize },
    /// The program did not finish, whether the fence stayed unsignalled or the kernel killed the job and signalled it.
    Hang(String),
    /// An earlier failure left the session unusable.
    Quarantined(String),
    /// The driver refused an allocation or a mapping, and nothing was submitted.
    Device(String),
}

impl NativeFailure {
    /// Whether the iGPU misbehaved or may have, after which nothing more may be submitted: other processes share it.
    pub const fn ends_the_run(&self) -> bool {
        matches!(self, Self::VmFault { .. } | Self::LateVmFault { .. } | Self::Hang(_) | Self::Quarantined(_))
    }
}

impl fmt::Display for NativeFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(d) => write!(f, "invalid case: {d}"),
            Self::VmFault { addr, status } => write!(f, "GPUVM fault at {addr:#x}, status {status:#x}"),
            Self::LateVmFault { addr, status } => write!(f, "GPUVM fault at {addr:#x}, status {status:#x}, reported after the faulting run had returned"),
            Self::GuardOverwritten { buffer, byte } => write!(f, "buffer {buffer} written past its end, at byte {byte:#x}"),
            Self::Hang(d) => write!(f, "hang: {d}"),
            Self::Quarantined(d) => write!(f, "session quarantined: {d}"),
            Self::Device(d) => write!(f, "device: {d}"),
        }
    }
}

impl From<Failure> for NativeFailure {
    fn from(e: Failure) -> Self {
        match (e.is_gpu_fault, e.phase) {
            (true, FailurePhase::Wait) => Self::Hang(e.detail),
            (true, _) => Self::Quarantined(e.detail),
            (false, _) => Self::Device(e.detail),
        }
    }
}

/// Whether a wrong guest address can be told from a zero in memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VmFaultReporting {
    /// Every run compares the kernel's last GPUVM fault of this session.
    Checked,
    /// The kernel does not report faults, so a bad address shows as a [`NativeFailure::Hang`] at best.
    Unavailable(String),
}

/// One session on the iGPU, the only device this module submits to.
pub struct NativeGpu {
    pub(super) identity: DeviceIdentity,
    pub(super) state: SessionState,
    pub(super) vm_faults: VmFaultReporting,
}

/// The allocations of one case.
struct Uploaded {
    buffers: Vec<BoId>,
    tables: Vec<BoId>,
    code: BoId,
}

impl NativeGpu {
    pub fn open() -> Result<Self, String> {
        let (identity, state) = Session::open().map_err(|e| e.to_string())?;
        let mut gpu = Self { identity, state, vm_faults: VmFaultReporting::Checked };
        let (major, minor) = (gpu.identity.driver_major, gpu.identity.driver_minor);
        if (major, minor) < (3, VM_FAULT_DRM_MINOR) {
            gpu.vm_faults = VmFaultReporting::Unavailable(format!("amdgpu DRM {major}.{minor} predates AMDGPU_INFO_GPUVM_FAULT"));
        } else if let Err(e) = gpu.last_fault() {
            gpu.vm_faults = VmFaultReporting::Unavailable(e.to_string());
        }
        if let VmFaultReporting::Unavailable(why) = &gpu.vm_faults {
            eprintln!("pm4 oracle: GPUVM faults are NOT checked: {why}");
        }
        Ok(gpu)
    }

    pub fn vm_fault_reporting(&self) -> &VmFaultReporting {
        &self.vm_faults
    }

    pub fn identity(&self) -> &DeviceIdentity {
        &self.identity
    }

    /// The buffer objects this session holds; every run leaves it as it found it.
    pub fn bo_count(&mut self) -> Result<usize, NativeFailure> {
        Ok(self.state.ready()?.bo_count())
    }

    /// Runs `case` and returns the bytes of each buffer in `readback`.
    pub fn run(&mut self, case: &NativeCase<'_>, readback: &[usize]) -> Result<Vec<Vec<u8>>, NativeFailure> {
        let keep = self.bo_count()?;
        validate(case, readback)?;
        self.check_late_fault()?;
        let result = self.execute(case, readback);
        let teardown = self.state.truncate(keep).map_err(NativeFailure::from);
        if let Err(fault @ NativeFailure::VmFault { .. }) = &result {
            self.reopen(&fault.to_string());
        }
        match (result, teardown) {
            (Err(e), Err(_)) if e.ends_the_run() => Err(e),
            (_, Err(e)) => Err(e),
            (result, Ok(())) => result,
        }
    }

    /// Reports a fault that surfaced after the run that caused it had returned.
    pub fn check_late_fault(&mut self) -> Result<(), NativeFailure> {
        let fault = self.last_fault();
        if let Some(NativeFailure::VmFault { addr, status }) = self.after_submission(fault)? {
            let late = NativeFailure::LateVmFault { addr, status };
            self.reopen(&late.to_string());
            return Err(late);
        }
        Ok(())
    }

    fn last_fault(&mut self) -> Result<Option<NativeFailure>, NativeFailure> {
        if self.vm_faults != VmFaultReporting::Checked {
            return Ok(None);
        }
        let fault = self.state.ready()?.gpuvm_fault()?;
        Ok((fault.addr != 0 || fault.status != 0).then_some(NativeFailure::VmFault { addr: fault.addr, status: fault.status }))
    }

    /// Quarantines the session for every failure that leaves open what a submitted job did to the GPU. What stays usable
    /// is a session whose job ended, whose fault the kernel named, or whose guard shows a write inside its own buffers.
    fn after_submission<T>(&mut self, result: Result<T, NativeFailure>) -> Result<T, NativeFailure> {
        use NativeFailure::{Device, GuardOverwritten, Hang, Invalid, LateVmFault, Quarantined, VmFault};
        match result {
            Ok(_) | Err(GuardOverwritten { .. } | VmFault { .. } | LateVmFault { .. }) => result,
            Err(e @ (Hang(_) | Quarantined(_))) => {
                self.state.quarantine_ready(e.to_string());
                Err(e)
            }
            Err(e @ (Device(_) | Invalid(_))) => {
                let why = format!("unknown state after a submission: {e}");
                self.state.quarantine_ready(why.clone());
                Err(Quarantined(why))
            }
        }
    }

    /// Replaces the session: the kernel never clears a recorded fault, so a repeat of it would go unseen.
    fn reopen(&mut self, why: &str) {
        self.state = SessionState::Quarantined(format!("reopening after {why}"));
        match Session::open() {
            Ok((identity, state)) => (self.identity, self.state) = (identity, state),
            Err(e) => self.state = SessionState::Quarantined(format!("cannot reopen after {why}: {e}")),
        }
    }

    fn execute(&mut self, case: &NativeCase<'_>, readback: &[usize]) -> Result<Vec<Vec<u8>>, NativeFailure> {
        let session = self.state.ready()?;
        let (bos, parts) = upload(session, case)?;
        let launch = case.launch;
        let state = ComputeState {
            code_va: session.va(bos.code),
            wave: if launch.wave64 { Wave::W64 } else { Wave::W32 },
            threads: launch.threads,
            rsrc1: launch.rsrc1,
            rsrc2: launch.rsrc2,
        };
        let mut words = Vec::new();
        for (i, part) in parts.iter().enumerate() {
            if i > 0 {
                append_compute_barrier(&mut words)?;
            }
            append_dispatch(&mut words, &self.identity, &state, part.groups, &part.user_data)?;
        }
        let marker = session.allocate(4, BoKind::Data)?;
        append_compute_barrier(&mut words)?;
        append_write_data(&mut words, session.va(marker), COMPLETE)?;
        pad_ib(&mut words, self.identity.ib_size_alignment)?;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let length = u32::try_from(bytes.len()).map_err(|_| NativeFailure::Invalid("oversized IB".into()))?;
        let ib = session.allocate(bytes.len(), BoKind::Ib)?;
        session.write(ib, 0, &bytes)?;
        let resident: Vec<BoId> = bos.buffers.iter().chain(&bos.tables).copied().chain([bos.code, marker, ib]).collect();
        let killed = self.state.submit_until_signalled(&resident, ib, length, self.identity.ring)?;
        let outcome = self.finish(case, readback, &bos, marker, killed.map(|e| e.detail));
        self.after_submission(outcome)
    }

    /// Judges a job whose fence signalled and reads its buffers.
    fn finish(
        &mut self,
        case: &NativeCase<'_>,
        readback: &[usize],
        bos: &Uploaded,
        marker: BoId,
        killed: Option<String>,
    ) -> Result<Vec<Vec<u8>>, NativeFailure> {
        match self.last_fault() {
            Ok(None) => {}
            Ok(Some(fault)) => return Err(fault),
            Err(e) => return Err(NativeFailure::Quarantined(format!("{e}, after {}", killed.as_deref().unwrap_or("a signalled fence")))),
        }
        let session = self.state.ready()?;
        let unfinished = session.read(marker, 4)? != COMPLETE.to_le_bytes();
        if let Some(why) = killed.or(unfinished.then(|| "the fence signalled before the last wave ended".into())) {
            return Err(NativeFailure::Hang(why));
        }
        let mut out = vec![Vec::new(); readback.len()];
        for (i, (&bo, payload)) in bos.buffers.iter().zip(&case.buffers).enumerate() {
            let mut all = session.read(bo, session.size(bo))?;
            if let Some(byte) = overwritten(&all[payload.len()..]) {
                return Err(NativeFailure::GuardOverwritten { buffer: i, byte: payload.len() + byte });
            }
            all.truncate(payload.len());
            for (slot, _) in out.iter_mut().zip(readback).filter(|(_, wanted)| **wanted == i) {
                slot.clone_from(&all);
            }
        }
        Ok(out)
    }
}

/// The first byte of a guard that no longer holds its pattern.
pub(super) fn overwritten(guard: &[u8]) -> Option<usize> {
    guard.iter().zip(GUARD.iter().cycle()).position(|(a, b)| a != b)
}

fn guard(len: usize) -> Vec<u8> {
    GUARD.iter().copied().cycle().take(len).collect()
}

fn upload(session: &mut Session, case: &NativeCase<'_>) -> Result<(Uploaded, Vec<NativePart>), NativeFailure> {
    let mut code = case.launch.code.clone();
    code.extend(CODE_END.repeat(CODE_END_DWORDS));
    let code_bo = session.allocate(code.len(), BoKind::Code)?;
    session.write(code_bo, 0, &code)?;
    let buffers = case
        .buffers
        .iter()
        .map(|b| session.allocate(b.len() + GUARD_BYTES, BoKind::Data))
        .collect::<Result<Vec<_>, _>>()?;
    let tables =
        case.tables.iter().map(|t| session.allocate(t.len().max(1), BoKind::GuestTable)).collect::<Result<Vec<_>, _>>()?;
    let vas = |bos: &[BoId]| bos.iter().map(|&b| session.va(b)).collect::<Vec<_>>();
    let mut memory = Relocated { buffers: case.buffers.clone(), tables: case.tables.clone(), parts: case.parts.clone() };
    memory.apply(&case.relocs, &vas(&buffers), &vas(&tables))?;
    for (&bo, bytes) in buffers.iter().zip(&memory.buffers) {
        session.write(bo, 0, bytes)?;
        session.write(bo, bytes.len(), &guard(session.size(bo) - bytes.len()))?;
    }
    for (&bo, bytes) in tables.iter().zip(&memory.tables) {
        session.write(bo, 0, bytes)?;
    }
    Ok((Uploaded { buffers, tables, code: code_bo }, memory.parts))
}

fn validate(case: &NativeCase<'_>, readback: &[usize]) -> Result<(), NativeFailure> {
    let invalid = |why: String| Err(NativeFailure::Invalid(why));
    if case.parts.is_empty() {
        return invalid("no dispatch".into());
    }
    if let Some(p) = case.parts.iter().find(|p| p.groups.contains(&0)) {
        return invalid(format!("an empty dispatch {:?}", p.groups));
    }
    match readback.iter().find(|&&i| i >= case.buffers.len()) {
        Some(i) => invalid(format!("readback of buffer {i} of {}", case.buffers.len())),
        None => Ok(()),
    }
}

/// The memory and user data of a case with its allocations' addresses filled in.
pub(super) struct Relocated {
    pub buffers: Vec<Vec<u8>>,
    pub tables: Vec<Vec<u8>>,
    pub parts: Vec<NativePart>,
}

impl Relocated {
    pub fn apply(&mut self, relocs: &[Reloc], buffer_vas: &[u64], table_vas: &[u64]) -> Result<(), NativeFailure> {
        for r in relocs {
            self.one(r, buffer_vas, table_vas).map_err(|why| NativeFailure::Invalid(format!("{r:?}: {why}")))?;
        }
        Ok(())
    }

    fn one(&mut self, r: &Reloc, buffer_vas: &[u64], table_vas: &[u64]) -> Result<(), String> {
        let (base, len) = match r.target {
            RelocTarget::Buffer(i) => buffer_vas.get(i).copied().zip(self.buffers.get(i).map(Vec::len)),
            RelocTarget::Table(i) => table_vas.get(i).copied().zip(self.tables.get(i).map(Vec::len)),
        }
        .ok_or("no such target")?;
        if r.byte_offset > len as u64 {
            return Err(format!("points past the {len} bytes of its target"));
        }
        if r.encoding == RelocEncoding::Va32 && !matches!(r.target, RelocTarget::Table(_)) {
            return Err("a 32-bit address needs a table target".into());
        }
        let va = base + r.byte_offset;
        let words = if r.encoding == RelocEncoding::Va32 { 1 } else { 2 };
        match r.site {
            RelocSite::Table { index, byte } => patch_bytes(&mut self.tables, index, byte, words, va, r.encoding),
            RelocSite::Buffer { index, byte } => patch_bytes(&mut self.buffers, index, byte, words, va, r.encoding),
            RelocSite::UserSgpr { part, index } => {
                let user = &mut self.parts.get_mut(part).ok_or("no such part")?.user_data;
                patch(user.get_mut(index..index + words).ok_or("past the user SGPRs")?, va, r.encoding)
            }
        }
    }
}

fn patch_bytes(
    memory: &mut [Vec<u8>],
    index: usize,
    byte: usize,
    words: usize,
    va: u64,
    encoding: RelocEncoding,
) -> Result<(), String> {
    let end = byte.checked_add(4 * words).ok_or("site out of range")?;
    let site = memory.get_mut(index).ok_or("no such site")?.get_mut(byte..end).ok_or("site past its allocation")?;
    let mut dwords = [0; 2];
    let (site, _) = site.as_chunks_mut::<4>();
    for (d, s) in dwords.iter_mut().zip(&*site) {
        *d = u32::from_le_bytes(*s);
    }
    patch(&mut dwords[..words], va, encoding)?;
    for (s, d) in site.iter_mut().zip(dwords) {
        *s = d.to_le_bytes();
    }
    Ok(())
}

/// Writes `va` into its one or two dwords.
fn patch(words: &mut [u32], va: u64, encoding: RelocEncoding) -> Result<(), String> {
    let (value, address_bits) = match encoding {
        RelocEncoding::Va64 => (va, u64::MAX),
        RelocEncoding::Va32 if va >> 32 != 0 => return Err(format!("{va:#x} is not a 32-bit address")),
        RelocEncoding::Va32 => (va, u64::from(u32::MAX)),
        RelocEncoding::VSharpBase if va >> 48 != 0 => return Err(format!("{va:#x} is not a 48-bit address")),
        RelocEncoding::VSharpBase => (va, (1 << 48) - 1),
        RelocEncoding::TSharpBase { alignment } if alignment < 256 || !va.is_multiple_of(alignment) || va >> 48 != 0 => {
            return Err(format!("{va:#x} is not a {alignment}-byte aligned 48-bit address"));
        }
        RelocEncoding::TSharpBase { .. } => (va >> 8, (1 << 40) - 1),
    };
    for (i, word) in words.iter_mut().enumerate() {
        let shift = 32 * i;
        *word = *word & !((address_bits >> shift) as u32) | (value >> shift) as u32;
    }
    Ok(())
}
