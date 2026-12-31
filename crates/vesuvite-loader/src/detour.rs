//! Detours: our code in place of a title function, which stays callable.
//!
//! ```text
//! function:  jmp relay              ; E9 rel32, over its first instructions
//! relay:     jmp [rip+0]; <hook>    ; FF 25 00000000, imm64
//! original:  <the instructions the jump displaced>
//!            jmp [rip+0]; <function + their length>
//! ```
//!
//! The relay and the copy lie in a page of ours within reach of a 32-bit
//! jump of the function (as the TLS thunks do, `crate::tls`); the hook may
//! lie anywhere. Calling `original` runs the function as it was: no
//! register is touched on either way, and from the end of the displaced
//! instructions on the function's frame and unwind data are its own (a
//! stack walk from inside it passes through the hook's frame to the
//! title's caller). The copy itself has no unwind data: a walk of a thread
//! caught in those few instructions reads it as a leaf.
//!
//! shortcut: there is no instruction decoder here. The caller names the
//! displaced bytes (whole instructions, five bytes or more, from the
//! disassembly of the one build the hook is for), and they are compared
//! with the image before anything is written, so another build is refused
//! and not broken. A moved instruction needs one thing changed, a
//! RIP-relative displacement, and the caller says where those lie.
//! Relative branches and calls cannot be displaced, nor can instructions
//! another branch of the function jumps to.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use vesuvite_core::{FaultCounter, FaultKind, should_warn_pow2};

#[cfg(windows)]
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{
    PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect,
};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// The protection a code write found, to put back once it is done.
#[cfg(windows)]
#[derive(Clone, Debug)]
struct SavedProtect {
    old: u32,
}

/// The protection a code write found on each page it spans, to put back once it is done.
#[cfg(target_os = "linux")]
#[derive(Clone, Debug)]
struct SavedProtect {
    pages: Vec<(usize, libc::c_int)>,
}

impl SavedProtect {
    /// Read and execute over `[addr, addr + len)`: what a page of ours holds between writes.
    fn rx(addr: usize, len: usize) -> Self {
        #[cfg(windows)]
        {
            let _ = (addr, len);
            Self {
                old: PAGE_EXECUTE_READ,
            }
        }
        #[cfg(target_os = "linux")]
        {
            let prot = libc::PROT_READ | libc::PROT_EXEC;
            let pages = page_span(addr, len).map(|page| (page, prot)).collect();
            Self { pages }
        }
    }
}

/// The start of every page overlapping `[addr, addr + len)`.
#[cfg(target_os = "linux")]
fn page_span(addr: usize, len: usize) -> impl Iterator<Item = usize> {
    let start = addr & !(PAGE - 1);
    let end = (addr + len).next_multiple_of(PAGE);
    (start..end).step_by(PAGE)
}

/// The protection `maps` (the text of `/proc/self/maps`) gives each page overlapping `[addr, addr + len)`, or `None` if one is not mapped.
#[cfg(target_os = "linux")]
fn page_protections(maps: &str, addr: usize, len: usize) -> Option<Vec<(usize, libc::c_int)>> {
    let regions: Vec<(usize, usize, libc::c_int)> = maps
        .lines()
        .filter_map(|line| {
            let mut fields = line.split_ascii_whitespace();
            let (start, end) = fields.next()?.split_once('-')?;
            let start = usize::from_str_radix(start, 16).ok()?;
            let end = usize::from_str_radix(end, 16).ok()?;
            let perms = fields.next()?.as_bytes();
            let bit = |at: usize, ch: u8, prot: libc::c_int| {
                if perms.get(at) == Some(&ch) { prot } else { 0 }
            };
            let prot = bit(0, b'r', libc::PROT_READ)
                | bit(1, b'w', libc::PROT_WRITE)
                | bit(2, b'x', libc::PROT_EXEC);
            Some((start, end, prot))
        })
        .collect();
    page_span(addr, len)
        .map(|page| {
            regions
                .iter()
                .find(|&&(start, end, _)| start <= page && page < end)
                .map(|&(_, _, prot)| (page, prot))
        })
        .collect()
}

/// Makes `[addr, addr + len)` readable, writable and executable, whatever it was.
unsafe fn set_rwx(addr: usize, len: usize) -> Result<u32, DetourError> {
    #[cfg(windows)]
    {
        let mut old = 0u32;
        if unsafe { VirtualProtect(addr as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
            return Err(DetourError::Protect(addr));
        }
        Ok(old)
    }
    #[cfg(target_os = "linux")]
    {
        let page = addr & !(PAGE - 1);
        let span = (addr + len).next_multiple_of(PAGE) - page;
        if unsafe {
            libc::mprotect(
                page as *mut libc::c_void,
                span,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            )
        } != 0
        {
            return Err(DetourError::Protect(addr));
        }
        Ok(0)
    }
}

fn alloc_near_page(target: usize) -> Result<*mut u8, DetourError> {
    #[cfg(windows)]
    {
        crate::tls::near(target, 0).map_err(|_| DetourError::NoRoom(target))
    }
    #[cfg(target_os = "linux")]
    {
        crate::linux::mmap::near_block(target, 0, PAGE).map_err(|_| DetourError::NoRoom(target))
    }
}

/// Why [`make_rwx`] failed, and whether it left a page it had changed still writable.
struct RwxFailure {
    cause: DetourError,
    stuck: bool,
}

impl From<DetourError> for RwxFailure {
    fn from(cause: DetourError) -> Self {
        Self {
            cause,
            stuck: false,
        }
    }
}

/// Puts each page back to its protection and returns how many could not be.
#[cfg(target_os = "linux")]
fn restore_pages(pages: &[(usize, libc::c_int)]) -> usize {
    pages
        .iter()
        .map(|&(page, prot)| {
            usize::from(unsafe { libc::mprotect(page as *mut libc::c_void, PAGE, prot) } != 0)
        })
        .sum()
}

/// Makes `[addr, addr + len)` writable and returns the protection it had, for [`finish_code_write`] to put back; on failure no page is left changed unless `stuck`.
unsafe fn make_rwx(addr: usize, len: usize) -> Result<SavedProtect, RwxFailure> {
    #[cfg(windows)]
    let saved = SavedProtect {
        old: unsafe { set_rwx(addr, len) }?,
    };
    #[cfg(target_os = "linux")]
    let saved = {
        let maps =
            std::fs::read_to_string("/proc/self/maps").map_err(|_| DetourError::Protect(addr))?;
        let pages = page_protections(&maps, addr, len).ok_or(DetourError::Protect(addr))?;
        // One page at a time: a span over several mappings can fail after changing the first.
        let rwx = libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC;
        let refused = pages.iter().position(|&(page, _)| {
            let rc = unsafe { libc::mprotect(page as *mut libc::c_void, PAGE, rwx) };
            rc != 0
        });
        if let Some(i) = refused {
            let stuck = restore_pages(&pages[..i]) > 0;
            if stuck {
                note_reprotect_failed(addr);
            }
            return Err(RwxFailure {
                cause: DetourError::Protect(addr),
                stuck,
            });
        }
        SavedProtect { pages }
    };
    Ok(saved)
}

fn note_reprotect_failed(addr: usize) {
    let nth = REPROTECT_FAILED.hit();
    if should_warn_pow2(nth) {
        tracing::warn!(
            addr = format_args!("{addr:#x}"),
            nth,
            "loader.patch: code left writable or its instruction cache unflushed after a write"
        );
    }
}

unsafe fn finish_code_write(
    addr: usize,
    len: usize,
    flush_addr: usize,
    flush_len: usize,
    restore: &SavedProtect,
) -> Result<(), PatchError> {
    #[cfg(windows)]
    let restored = unsafe {
        let mut old = 0u32;
        let restored = VirtualProtect(addr as *const _, len, restore.old, &mut old) != 0;
        let flushed =
            FlushInstructionCache(GetCurrentProcess(), flush_addr as *const _, flush_len) != 0;
        restored && flushed
    };
    #[cfg(target_os = "linux")]
    let restored = {
        let _ = (len, flush_addr, flush_len);
        restore_pages(&restore.pages) == 0
    };
    if restored {
        return Ok(());
    }
    note_reprotect_failed(addr);
    Err(PatchError::Reprotect(addr))
}

static REPROTECT_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "loader.patch", "reprotect_failed")
        .what("code page reprotect failures");
static ROLLED_BACK: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "loader.patch", "rolled_back")
        .what("atomic patch_all rollbacks");

/// `jmp [rip+0]`, followed by the address.
const JUMP: [u8; 6] = [0xFF, 0x25, 0, 0, 0, 0];
const JUMP_LEN: usize = JUMP.len() + 8;
/// The most bytes a detour displaces: a five-byte jump can end inside an
/// instruction of up to fifteen.
const MAX_DISPLACED: usize = 19;
/// One detour's room in a page: the relay, the copy and the jump back.
const SLOT: usize = (JUMP_LEN + MAX_DISPLACED + JUMP_LEN).next_multiple_of(16);
const PAGE: usize = 0x1000;
/// How far from a function a page of an earlier detour may lie to serve it
/// too. A new page lies within 1 GiB (`crate::tls::near`), and a 32-bit
/// displacement reaches 2 GiB: the rest is for what the displaced
/// instructions address, elsewhere in the function's image.
const REACH: usize = 0x6000_0000;

/// Our pages and how much of each is used.
static PAGES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// The first rollback that left title code partly patched; it outlives the batch so startup can refuse to run the title.
static ROLLBACK_FAILURE: OnceLock<String> = OnceLock::new();

/// Why a [`patch_all`] rollback left title code partly patched, if one ever did in this process.
pub fn rollback_failure() -> Option<&'static str> {
    ROLLBACK_FAILURE.get().map(String::as_str)
}

#[derive(Debug, thiserror::Error)]
pub enum DetourError {
    #[error(
        "a detour displaces 5 to {MAX_DISPLACED} bytes and a patch as many as it replaces, not {0}"
    )]
    Length(usize),
    #[error("a displacement at {0} is not inside the displaced bytes")]
    Displacement(usize),
    #[error("the code at {0:#x} is not the code the hook was written for")]
    OtherCode(usize),
    #[error("no free page near {0:#x}")]
    NoRoom(usize),
    #[error("{0:#x} is out of reach of a 32-bit displacement")]
    Reach(usize),
    #[error("the code at {0:#x} cannot be made writable")]
    Protect(usize),
}

/// Why a [`patch_all`] op failed: a [`DetourError`], or a failure only a batch or its commit can have.
#[derive(Debug, thiserror::Error)]
pub enum PatchError {
    #[error(transparent)]
    Detour(#[from] DetourError),
    #[error("the bytes at {0:#x} overlap another op's in the same batch or wrap the address space")]
    Overlap(usize),
    #[error(
        "the code at {0:#x} could not be made read-only again or its instruction cache flushed after the write"
    )]
    Reprotect(usize),
    #[error("rollback after `{cause}` left {failed_restores} site(s) not fully restored")]
    RollbackFailed {
        cause: Box<PatchError>,
        failed_restores: usize,
    },
}

/// The single-op functions' error for their one-op batch's failure.
fn narrow(error: PatchError) -> DetourError {
    match error {
        PatchError::Detour(error) => error,
        PatchError::Reprotect(at) => DetourError::Protect(at),
        PatchError::Overlap(at) => DetourError::OtherCode(at),
        PatchError::RollbackFailed { cause, .. } => narrow(*cause),
    }
}

/// One write of title code in a [`patch_all`] batch; each variant has the arguments and contract of the function of the same name.
#[derive(Clone, Copy, Debug)]
pub enum PatchOp<'a> {
    Patch {
        target: usize,
        old: &'a [u8],
        new: &'a [u8],
    },
    Detour {
        target: usize,
        displaced: &'a [u8],
        rip_relative: &'a [usize],
        hook: usize,
        original: &'a AtomicUsize,
    },
    Replace {
        target: usize,
        entry: &'a [u8],
        hook: usize,
    },
    CallSite {
        target: usize,
        old: &'a [u8; 5],
        hook: usize,
    },
    CallStub {
        target: usize,
        old: &'a [u8],
        stub: &'a [u8],
    },
}

/// Why a [`patch_all`] batch failed at op `index`: it wrote nothing, unless `error` is [`PatchError::RollbackFailed`].
#[derive(Debug, thiserror::Error)]
#[error("op {index}: {error}")]
pub struct PatchFailure {
    pub index: usize,
    pub error: PatchError,
}

impl<'a> PatchOp<'a> {
    /// Where the op writes and the title bytes it expects there.
    fn site(&self) -> (usize, &'a [u8]) {
        match *self {
            Self::Patch { target, old, .. } => (target, old),
            Self::Detour {
                target, displaced, ..
            } => (target, displaced),
            Self::Replace { target, entry, .. } => (target, entry),
            Self::CallSite { target, old, .. } => (target, old.as_slice()),
            Self::CallStub { target, old, .. } => (target, old),
        }
    }

    unsafe fn validate(&self) -> Result<(), PatchError> {
        let (target, bytes) = self.site();
        let len = bytes.len();
        let displaced = |len: usize| {
            if (5..=MAX_DISPLACED).contains(&len) {
                Ok(())
            } else {
                Err(DetourError::Length(len))
            }
        };
        match *self {
            Self::Patch { old, new, .. } => {
                if old.is_empty() || new.len() != old.len() {
                    return Err(DetourError::Length(new.len()).into());
                }
            }
            Self::Detour { rip_relative, .. } => {
                displaced(len)?;
                let outside = |&&at: &&usize| at.checked_add(4).is_none_or(|end| end > len);
                if let Some(&at) = rip_relative.iter().find(outside) {
                    return Err(DetourError::Displacement(at).into());
                }
            }
            Self::Replace { .. } => displaced(len)?,
            Self::CallSite { old, .. } => {
                if old[0] != 0xE8 {
                    return Err(DetourError::OtherCode(target).into());
                }
            }
            Self::CallStub { stub, .. } => {
                displaced(len)?;
                if stub.len() > SLOT {
                    return Err(DetourError::Length(stub.len()).into());
                }
            }
        }
        if target.checked_add(len).is_none() {
            return Err(PatchError::Overlap(target));
        }
        // SAFETY: mapped code, by contract.
        if unsafe { std::slice::from_raw_parts(target as *const u8, len) } != bytes {
            return Err(DetourError::OtherCode(target).into());
        }
        Ok(())
    }

    /// Writes the op's relay, copy or stub into a tentative slot of ours and returns the bytes for its title site.
    unsafe fn stage(&self, slots: &mut Slots<'_>) -> Result<Staged<'a>, PatchError> {
        let (target, old) = self.site();
        let len = old.len();
        let (new, slot) = match *self {
            Self::Patch { new, .. } => (new.to_vec(), None),
            Self::Detour {
                displaced,
                rip_relative,
                hook,
                ..
            } => {
                let relay = slots.take(target)?;
                let copy = relay + JUMP_LEN;
                let mut code = Vec::with_capacity(SLOT);
                code.extend_from_slice(&jump_to(hook));
                code.extend_from_slice(displaced);
                for &at in rip_relative {
                    // The operand is where it was; the instruction is not.
                    let field = JUMP_LEN + at;
                    let old =
                        i32::from_le_bytes(code[field..field + 4].try_into().expect("four bytes"));
                    let aimed = (target + at + 4).wrapping_add_signed(old as isize);
                    let new = i32::try_from(aimed as i128 - (copy + at + 4) as i128)
                        .map_err(|_| DetourError::Reach(aimed))?;
                    code[field..field + 4].copy_from_slice(&new.to_le_bytes());
                }
                code.extend_from_slice(&jump_to(target + len));
                let jump = rel32(target, relay).ok_or(DetourError::Reach(relay))?;
                unsafe { emit(relay, &code) }?;
                (branch(0xE9, jump, len, 0xCC), Some(relay))
            }
            Self::Replace { hook, .. } => {
                let (jump, relay) = unsafe { aim(slots, target, hook) }?;
                (branch(0xE9, jump, len, 0xCC), relay)
            }
            Self::CallSite { hook, .. } => {
                let (call, relay) = unsafe { aim(slots, target, hook) }?;
                (branch(0xE8, call, len, 0x90), relay)
            }
            Self::CallStub { stub, .. } => {
                let at = slots.take(target)?;
                let call = rel32(target, at).ok_or(DetourError::Reach(at))?;
                unsafe { emit(at, stub) }?;
                (branch(0xE8, call, len, 0x90), Some(at))
            }
        };
        Ok(Staged {
            target,
            old,
            new,
            slot,
        })
    }
}

/// An op ready to commit: the bytes for its title site and the slot of ours it took, if any.
struct Staged<'a> {
    target: usize,
    old: &'a [u8],
    new: Vec<u8>,
    slot: Option<usize>,
}

/// Slots handed out during staging, against a cursor per page that only [`Slots::commit`] writes back.
struct Slots<'g> {
    pages: &'g mut Vec<(usize, usize)>,
    used: Vec<usize>,
}

impl<'g> Slots<'g> {
    fn new(pages: &'g mut Vec<(usize, usize)>) -> Self {
        let used = pages.iter().map(|&(_, used)| used).collect();
        Self { pages, used }
    }

    fn take(&mut self, target: usize) -> Result<usize, DetourError> {
        let serves =
            |i: &usize| self.pages[*i].0.abs_diff(target) <= REACH && self.used[*i] + SLOT <= PAGE;
        let index = match (0..self.pages.len()).find(serves) {
            Some(index) => index,
            None => {
                let page = alloc_near_page(target)? as usize;
                self.pages.push((page, 0));
                self.used.push(0);
                self.pages.len() - 1
            }
        };
        let at = self.pages[index].0 + self.used[index];
        self.used[index] += SLOT;
        Ok(at)
    }

    fn commit(self) {
        for (page, used) in self.pages.iter_mut().zip(self.used) {
            page.1 = used;
        }
    }
}

/// `jmp [rip+0]; <to>`.
fn jump_to(to: usize) -> [u8; JUMP_LEN] {
    let mut code = [0u8; JUMP_LEN];
    code[..JUMP.len()].copy_from_slice(&JUMP);
    code[JUMP.len()..].copy_from_slice(&(to as u64).to_le_bytes());
    code
}

/// The 32-bit displacement of a five-byte jump or call at `from` to `to`, if it reaches.
fn rel32(from: usize, to: usize) -> Option<i32> {
    i32::try_from(to as i128 - (from as i128 + 5)).ok()
}

/// `opcode rel32` followed by `fill` up to `len` bytes.
fn branch(opcode: u8, rel: i32, len: usize, fill: u8) -> Vec<u8> {
    let mut bytes = vec![fill; len];
    bytes[0] = opcode;
    bytes[1..5].copy_from_slice(&rel.to_le_bytes());
    bytes
}

/// The displacement from `target` to `hook`: to the hook itself where in reach, else to a relay staged in a slot near `target`.
unsafe fn aim(
    slots: &mut Slots<'_>,
    target: usize,
    hook: usize,
) -> Result<(i32, Option<usize>), PatchError> {
    if let Some(rel) = rel32(target, hook) {
        return Ok((rel, None));
    }
    let relay = slots.take(target)?;
    let rel = rel32(target, relay).ok_or(DetourError::Reach(relay))?;
    unsafe { emit(relay, &jump_to(hook)) }?;
    Ok((rel, Some(relay)))
}

/// Writes `code` at `at`, in a page of ours.
unsafe fn emit(at: usize, code: &[u8]) -> Result<(), PatchError> {
    let page = at & !(PAGE - 1);
    unsafe {
        set_rwx(page, PAGE)?;
        std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
        finish_code_write(page, PAGE, at, code.len(), &SavedProtect::rx(page, PAGE))
    }
}

/// Puts a staged op's `old` bytes back under the protection `restore`; returns whether the bytes are back and whether every step succeeded.
unsafe fn roll_back(staged: &Staged<'_>, restore: &SavedProtect) -> (bool, bool) {
    let (target, len) = (staged.target, staged.old.len());
    if unsafe { set_rwx(target, len) }.is_err() {
        tracing::error!(
            target = format_args!("{target:#x}"),
            "loader.patch: rollback could not make the code writable, it keeps the patched bytes"
        );
        return (false, false);
    }
    unsafe {
        std::ptr::copy_nonoverlapping(staged.old.as_ptr(), target as *mut u8, len);
        (
            true,
            finish_code_write(target, len, target, len, restore).is_ok(),
        )
    }
}

/// What the failed op of a commit left at its own site.
enum Failed {
    /// Nothing changed.
    Untouched,
    /// No bytes written, but a page it made writable could not be put back.
    Stuck,
    /// Its bytes went in under this protection.
    Written(SavedProtect),
}

/// Undoes a commit that failed at op `index` with `cause`: puts back the sites written so far (`protections` holds each committed op's protection, `failed` what op `index` left) and then the `previous` `original` of each detour whose site holds its old bytes again.
unsafe fn abandon(
    ops: &[PatchOp<'_>],
    staged: &[Staged<'_>],
    protections: &[SavedProtect],
    previous: &[Option<usize>],
    index: usize,
    cause: PatchError,
    failed: Failed,
) -> PatchFailure {
    let nth = ROLLED_BACK.hit();
    if should_warn_pow2(nth) {
        tracing::warn!(index, nth, error = %cause, "loader.patch: batch rolled back");
    }
    let mut patched = vec![false; ops.len()];
    let mut failed_restores = usize::from(matches!(failed, Failed::Stuck));
    let undo = match &failed {
        Failed::Written(protection) => Some((index, protection)),
        Failed::Untouched | Failed::Stuck => None,
    };
    for (at, protection) in undo.into_iter().chain(protections.iter().enumerate().rev()) {
        let (back, clean) = unsafe { roll_back(&staged[at], protection) };
        patched[at] = !back;
        failed_restores += usize::from(!clean);
    }
    for ((op, previous), patched) in ops.iter().zip(previous).zip(patched) {
        if let (PatchOp::Detour { original, .. }, Some(previous), false) = (op, previous, patched) {
            original.store(*previous, Ordering::Release);
        }
    }
    if failed_restores == 0 {
        return PatchFailure {
            index,
            error: cause,
        };
    }
    let reason = format!(
        "op {index} at {:#x}: {failed_restores} site(s) not restored after `{cause}`",
        staged[index].target
    );
    let _ = ROLLBACK_FAILURE.set(reason.clone());
    vesuvite_core::invariant_failed!("loader.patch", "rollback_failed", "{reason}");
    PatchFailure {
        index,
        error: PatchError::RollbackFailed {
            cause: Box::new(cause),
            failed_restores,
        },
    }
}

/// Finds the later op of the first two whose `[target, target + len)` overlap.
fn disjoint(ops: &[PatchOp<'_>]) -> Result<(), PatchFailure> {
    let mut spans: Vec<(usize, usize, usize)> = ops
        .iter()
        .enumerate()
        .map(|(index, op)| {
            let (target, bytes) = op.site();
            (target, target + bytes.len(), index)
        })
        .collect();
    spans.sort_unstable();
    let mut furthest: Option<(usize, usize)> = None;
    for &(start, end, index) in &spans {
        if let Some((far, by)) = furthest
            && start < far
        {
            let index = index.max(by);
            let error = PatchError::Overlap(ops[index].site().0);
            return Err(PatchFailure { index, error });
        }
        if furthest.is_none_or(|(far, _)| end > far) {
            furthest = Some((end, index));
        }
    }
    Ok(())
}

#[doc = "Applies every op or none: all are checked and staged before the first title byte is written, and a failed write rolls back the ops before it and every detour's `original`; a rollback that could not finish is [`PatchError::RollbackFailed`].\n\n# Safety\nEach op meets the contract of its single-op function ([`patch`], [`detour`], [`replace`], [`call_site`], [`call_stub`])."]
pub unsafe fn patch_all(ops: &[PatchOp<'_>]) -> Result<(), PatchFailure> {
    let fail = |index: usize| move |error: PatchError| PatchFailure { index, error };
    let mut pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
    for (index, op) in ops.iter().enumerate() {
        unsafe { op.validate() }.map_err(fail(index))?;
    }
    disjoint(ops)?;
    let mut slots = Slots::new(&mut pages);
    let mut staged = Vec::with_capacity(ops.len());
    for (index, op) in ops.iter().enumerate() {
        staged.push(unsafe { op.stage(&mut slots) }.map_err(fail(index))?);
    }
    slots.commit();
    let previous: Vec<Option<usize>> = ops
        .iter()
        .zip(&staged)
        .map(|(op, staged)| match (op, staged.slot) {
            (PatchOp::Detour { original, .. }, Some(relay)) => {
                Some(original.swap(relay + JUMP_LEN, Ordering::AcqRel))
            }
            _ => None,
        })
        .collect();
    let mut protections = Vec::with_capacity(staged.len());
    for (index, s) in staged.iter().enumerate() {
        let len = s.new.len();
        let (cause, failed) = match unsafe { make_rwx(s.target, len) } {
            Err(RwxFailure { cause, stuck }) => {
                let failed = if stuck {
                    Failed::Stuck
                } else {
                    Failed::Untouched
                };
                (cause.into(), failed)
            }
            Ok(before) => {
                // SAFETY: made writable above; no thread runs these bytes, by contract.
                unsafe { std::ptr::copy_nonoverlapping(s.new.as_ptr(), s.target as *mut u8, len) };
                match unsafe { finish_code_write(s.target, len, s.target, len, &before) } {
                    Ok(()) => {
                        protections.push(before);
                        continue;
                    }
                    Err(error) => (error, Failed::Written(before)),
                }
            }
        };
        let failure =
            unsafe { abandon(ops, &staged, &protections, &previous, index, cause, failed) };
        return Err(failure);
    }
    for (op, s) in ops.iter().zip(&staged) {
        tracing::trace!(
            target = format_args!("{:#x}", s.target),
            slot = ?s.slot,
            op = ?op,
            "patch: placed"
        );
    }
    Ok(())
}

/// Puts `hook` in place of the function at `target`, whose first bytes are
/// `displaced`, and stores in `original` what to call for the function as
/// it was (same signature), before the first call can reach the hook.
/// `rip_relative` holds the offsets in `displaced` of the 32-bit
/// displacements of RIP-relative operands. On an error the function is as
/// it was.
///
/// # Safety
/// `target` is the start of a function in mapped code whose first
/// `displaced.len()` bytes are whole instructions that no branch targets and
/// that hold no relative branch; `hook` has the function's signature and
/// lives as long as the process; no thread is executing those bytes (the
/// write over them is not atomic: detours go in before the title runs).
pub unsafe fn detour(
    target: usize,
    displaced: &[u8],
    rip_relative: &[usize],
    hook: usize,
    original: &AtomicUsize,
) -> Result<(), DetourError> {
    let op = PatchOp::Detour {
        target,
        displaced,
        rip_relative,
        hook,
        original,
    };
    // SAFETY: as this function's contract.
    unsafe { patch_all(&[op]) }.map_err(|f| narrow(f.error))
}

/// Puts `hook` in place of the function at `target` for good: the
/// function's entry jumps to the hook (directly, or through a relay in a
/// page of ours when the hook is out of a 32-bit jump's reach) and nothing
/// that can run the function as it was is kept. `entry` names the
/// function's first bytes, compared with the image before anything is
/// written, so another build is refused and not broken. On an error the
/// function is as it was.
///
/// The bytes the jump covers are never run again, so unlike [`detour`]'s
/// they may hold a relative call or branch, or a RIP-relative operand. What
/// is still required: `entry` is whole instructions of five bytes or more
/// (the jump's five, with traps over the rest of the last), no thread is
/// inside them while they are written, and the function is at least as long
/// as the jump.
///
/// # Safety
/// `target` is the start of a function in mapped code, at least five bytes
/// long, whose first bytes are `entry`; `hook` has the function's signature
/// and does all the function did that its callers rely on, and lives as long
/// as the process; no thread is executing those bytes (replacements go in
/// before the title runs).
pub unsafe fn replace(target: usize, entry: &[u8], hook: usize) -> Result<(), DetourError> {
    let op = PatchOp::Replace {
        target,
        entry,
        hook,
    };
    // SAFETY: as this function's contract.
    unsafe { patch_all(&[op]) }.map_err(|f| narrow(f.error))
}

/// Makes the call at `target` (the five bytes `old`: `E8` and a 32-bit
/// displacement) call `hook` in place of the function it named; the
/// arguments and the return are the instruction's own, so `hook` has the
/// signature of the function it stands in for at this one site. On an error
/// the code is as it was.
///
/// # Safety
/// `target` is a direct call in mapped code whose bytes are `old`; `hook`
/// may be called there and lives as long as the process; no thread is
/// executing those bytes (they go in before the title runs).
pub unsafe fn call_site(target: usize, old: &[u8; 5], hook: usize) -> Result<(), DetourError> {
    let op = PatchOp::CallSite { target, old, hook };
    // SAFETY: as this function's contract.
    unsafe { patch_all(&[op]) }.map_err(|f| narrow(f.error))
}

/// `len` zeroed, writable bytes of ours that a 32-bit displacement in code
/// near `target` reaches, for a table of the title's moved out of its
/// image ([`patch`] then aims the instructions that address it). Never
/// freed.
pub fn near_data(target: usize, len: usize) -> Result<usize, DetourError> {
    #[cfg(windows)]
    let block = crate::tls::near_block(target, 0, len);
    #[cfg(target_os = "linux")]
    let block = crate::linux::mmap::near_block(target, 0, len);
    block
        .map(|p| p as usize)
        .map_err(|_| DetourError::NoRoom(target))
}

/// Writes `new` over the bytes `old` of title code at `target` (whole
/// instructions of the same length). On an error the code is as it was.
///
/// # Safety
/// `target` is mapped code whose bytes `old` are whole instructions, and
/// `new` is code that may stand there; no thread is executing those bytes
/// (patches go in before the title runs).
pub unsafe fn patch(target: usize, old: &[u8], new: &[u8]) -> Result<(), DetourError> {
    let op = PatchOp::Patch { target, old, new };
    // SAFETY: as this function's contract.
    unsafe { patch_all(&[op]) }.map_err(|f| narrow(f.error))
}

/// Puts `stub` (position-independent code that ends in `ret` and leaves
/// every register the title's code at `target` still needs) in a page of
/// ours near `target` and writes a call to it over the instructions `old`
/// there (whole instructions, five bytes or more; what is left of them
/// becomes no-ops). The stub does what `old` did, and more. On an error the
/// code is as it was.
///
/// # Safety
/// `target` is mapped code whose bytes `old` are whole instructions that no
/// branch enters but at their first; `stub` may run in their place; no
/// thread is executing those bytes (stubs go in before the title runs).
pub unsafe fn call_stub(target: usize, old: &[u8], stub: &[u8]) -> Result<(), DetourError> {
    let op = PatchOp::CallStub { target, old, stub };
    // SAFETY: as this function's contract.
    unsafe { patch_all(&[op]) }.map_err(|f| narrow(f.error))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `mov [rsp+8], rbx` @0, `mov rax, [rip+0x10]` @5, 4 nops @12, `call +0x100` @16, 7-byte nop @21, `ret` and traps @28.
    const CODE: [u8; 32] = [
        0x48, 0x89, 0x5C, 0x24, 0x08, 0x48, 0x8B, 0x05, 0x10, 0x00, 0x00, 0x00, 0x90, 0x90, 0x90,
        0x90, 0xE8, 0x00, 0x01, 0x00, 0x00, 0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00, 0xC3, 0xCC,
        0xCC, 0xCC,
    ];

    /// A leaked page of ours holding [`CODE`] at its start and traps after it.
    fn code_page() -> usize {
        #[cfg(target_os = "linux")]
        let page = unsafe {
            let prot = libc::PROT_READ | libc::PROT_WRITE;
            let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
            let p = libc::mmap(std::ptr::null_mut(), PAGE, prot, flags, -1, 0);
            assert_ne!(p, libc::MAP_FAILED, "test page");
            p as usize
        };
        #[cfg(windows)]
        let page = unsafe {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
            };
            let p = VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            assert!(!p.is_null(), "test page");
            p as usize
        };
        let bytes = unsafe { std::slice::from_raw_parts_mut(page as *mut u8, PAGE) };
        bytes.fill(0xCC);
        bytes[..CODE.len()].copy_from_slice(&CODE);
        page
    }

    fn read(at: usize, len: usize) -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(at as *const u8, len) }.to_vec()
    }

    fn rel_at(at: usize) -> usize {
        let rel = i32::from_le_bytes(read(at + 1, 4).try_into().unwrap());
        (at + 5).wrapping_add_signed(rel as isize)
    }

    fn untouched(page: usize) {
        assert_eq!(read(page, CODE.len()), CODE);
    }

    #[test]
    fn all_or_nothing_when_second_site_mismatches() {
        let page = code_page();
        let original = AtomicUsize::new(0);
        let ops = [
            PatchOp::Detour {
                target: page,
                displaced: &CODE[..5],
                rip_relative: &[],
                hook: page + 0x800,
                original: &original,
            },
            PatchOp::Patch {
                target: page + 12,
                old: &[0x90, 0x90, 0x90, 0x91],
                new: &[0xCC; 4],
            },
        ];
        let failure = unsafe { patch_all(&ops) }.unwrap_err();
        assert_eq!(failure.index, 1);
        assert!(
            matches!(failure.error, PatchError::Detour(DetourError::OtherCode(at)) if at == page + 12)
        );
        assert_eq!(original.load(Ordering::Acquire), 0);
        untouched(page);
    }

    #[test]
    fn overlapping_ops_are_refused() {
        let page = code_page();
        let patch = |at: usize, len: usize| PatchOp::Patch {
            target: page + at,
            old: &CODE[at..at + len],
            new: &[0x90; 5][..len],
        };
        let failure = unsafe { patch_all(&[patch(0, 5), patch(3, 4)]) }.unwrap_err();
        assert_eq!(failure.index, 1);
        assert!(matches!(failure.error, PatchError::Overlap(at) if at == page + 3));
        let failure = unsafe { patch_all(&[patch(3, 4), patch(0, 5)]) }.unwrap_err();
        assert_eq!(failure.index, 1);
        assert!(matches!(failure.error, PatchError::Overlap(at) if at == page));
        let wraps = PatchOp::Patch {
            target: usize::MAX - 1,
            old: &[0x90; 4],
            new: &[0xCC; 4],
        };
        let failure = unsafe { patch_all(&[patch(0, 5), wraps]) }.unwrap_err();
        assert_eq!(failure.index, 1);
        assert!(matches!(failure.error, PatchError::Overlap(at) if at == usize::MAX - 1));
        untouched(page);
    }

    #[test]
    fn detour_original_is_stored_before_jump_written() {
        let page = code_page();
        let (target, hook) = (page + 5, page + 0x800);
        let original = AtomicUsize::new(0);
        let op = PatchOp::Detour {
            target,
            displaced: &CODE[5..12],
            rip_relative: &[3],
            hook,
            original: &original,
        };
        unsafe { patch_all(&[op]) }.unwrap();
        let copy = original.load(Ordering::Acquire);
        assert_ne!(copy, 0);
        assert_eq!(read(copy, 3), CODE[5..8]);
        let disp = i32::from_le_bytes(read(copy + 3, 4).try_into().unwrap());
        assert_eq!(
            (copy + 7).wrapping_add_signed(disp as isize),
            target + 7 + 0x10
        );
        assert_eq!(read(copy + 7, JUMP_LEN), jump_to(target + 7));
        let entry = read(target, 7);
        assert_eq!(entry[0], 0xE9);
        assert_eq!(entry[5..], [0xCC, 0xCC]);
        let relay = rel_at(target);
        assert_eq!(read(relay, JUMP_LEN), jump_to(hook));
        assert_eq!(relay + JUMP_LEN, copy);
        assert_eq!(read(page, 5), CODE[..5]);
        assert_eq!(read(page + 12, 20), CODE[12..]);
    }

    #[test]
    fn single_op_wrappers_behave_as_before() {
        let page = code_page();
        unsafe {
            patch(page + 12, &[0x90; 4], &[0xCC; 4]).unwrap();
            assert_eq!(read(page + 12, 4), [0xCC; 4]);
            assert!(matches!(
                patch(page, &CODE[..5], &[0x90; 4]),
                Err(DetourError::Length(4))
            ));

            replace(page, &CODE[..5], page + 0x800).unwrap();
            assert_eq!(read(page, 1), [0xE9]);
            assert_eq!(rel_at(page), page + 0x800);

            let far = (page + 21) ^ (1 << 44);
            replace(page + 21, &CODE[21..28], far).unwrap();
            assert_eq!(read(page + 26, 2), [0xCC, 0xCC]);
            assert_eq!(read(rel_at(page + 21), JUMP_LEN), jump_to(far));

            let old: &[u8; 5] = CODE[16..21].try_into().unwrap();
            assert!(matches!(
                call_site(page + 16, &[0x90; 5], page + 0x900),
                Err(DetourError::OtherCode(_))
            ));
            call_site(page + 16, old, page + 0x900).unwrap();
            assert_eq!(read(page + 16, 1), [0xE8]);
            assert_eq!(rel_at(page + 16), page + 0x900);
            assert!(matches!(
                call_site(page + 16, old, page + 0x900),
                Err(DetourError::OtherCode(_))
            ));
        }
        let page = code_page();
        unsafe {
            call_stub(page + 21, &CODE[21..28], &[0xC3]).unwrap();
            assert_eq!(read(page + 21, 1), [0xE8]);
            assert_eq!(read(page + 26, 2), [0x90, 0x90]);
            assert_eq!(read(rel_at(page + 21), 1), [0xC3]);
            assert!(matches!(
                call_stub(page, &CODE[..5], &[0xC3; SLOT + 1]),
                Err(DetourError::Length(n)) if n == SLOT + 1
            ));
        }
        assert_eq!(read(page, 21), CODE[..21]);
    }

    #[test]
    fn rip_relative_out_of_range_is_refused_in_validate() {
        let page = code_page();
        let original = AtomicUsize::new(0);
        let detour_with = |rip_relative| PatchOp::Detour {
            target: page + 5,
            displaced: &CODE[5..12],
            rip_relative,
            hook: page + 0x800,
            original: &original,
        };
        let fine = PatchOp::Patch {
            target: page,
            old: &CODE[..5],
            new: &[0x90; 5],
        };
        for (rip_relative, at) in [(&[4][..], 4), (&[3, usize::MAX][..], usize::MAX)] {
            let failure = unsafe { patch_all(&[fine, detour_with(rip_relative)]) }.unwrap_err();
            assert_eq!(failure.index, 1);
            assert!(
                matches!(failure.error, PatchError::Detour(DetourError::Displacement(a)) if a == at)
            );
        }
        assert_eq!(original.load(Ordering::Acquire), 0);
        untouched(page);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn commit_failure_rolls_back_earlier_ops() {
        let page = code_page();
        let ro = read_only_file_page("ro", None);
        let before = ROLLED_BACK.get();
        let original = AtomicUsize::new(0x1234);
        let ops = [
            PatchOp::Detour {
                target: page,
                displaced: &CODE[..5],
                rip_relative: &[],
                hook: page + 0x800,
                original: &original,
            },
            PatchOp::Patch {
                target: page + 12,
                old: &CODE[12..16],
                new: &[0xCC; 4],
            },
            PatchOp::Patch {
                target: ro,
                old: &[0x90; 4],
                new: &[0xCC; 4],
            },
        ];
        let failure = unsafe { patch_all(&ops) }.unwrap_err();
        unsafe { libc::munmap(ro as *mut libc::c_void, PAGE) };
        assert_eq!(failure.index, 2);
        assert!(
            matches!(failure.error, PatchError::Detour(DetourError::Protect(at)) if at == ro),
            "a clean rollback reports the cause, not RollbackFailed: {:?}",
            failure.error
        );
        assert!(ROLLED_BACK.get() > before);
        assert_eq!(original.load(Ordering::Acquire), 0x1234);
        untouched(page);
    }

    #[cfg(target_os = "linux")]
    fn perms_of(addr: usize) -> String {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        maps.lines()
            .find_map(|line| {
                let mut fields = line.split_ascii_whitespace();
                let (start, end) = fields.next()?.split_once('-')?;
                let start = usize::from_str_radix(start, 16).ok()?;
                let end = usize::from_str_radix(end, 16).ok()?;
                (start <= addr && addr < end).then(|| fields.next().unwrap().to_owned())
            })
            .expect("mapped")
    }

    /// A page of nops shared from a file opened read-only, so it can never be made writable; at `at` if given.
    #[cfg(target_os = "linux")]
    fn read_only_file_page(tag: &str, at: Option<usize>) -> usize {
        use std::os::fd::AsRawFd;
        let path = std::env::temp_dir().join(format!("vesuvite-detour-{tag}-{}", std::process::id()));
        std::fs::write(&path, [0x90u8; PAGE]).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let (hint, fixed) = match at {
            Some(at) => (at as *mut libc::c_void, libc::MAP_FIXED),
            None => (std::ptr::null_mut(), 0),
        };
        let ro = unsafe {
            let p = libc::mmap(
                hint,
                PAGE,
                libc::PROT_READ,
                libc::MAP_SHARED | fixed,
                file.as_raw_fd(),
                0,
            );
            assert_ne!(p, libc::MAP_FAILED, "read-only file mapping");
            p as usize
        };
        let _ = std::fs::remove_file(&path);
        ro
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cross_mapping_mprotect_failure_restores_first_page_protection() {
        let base = unsafe {
            let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
            let none = libc::PROT_NONE;
            let p = libc::mmap(std::ptr::null_mut(), 2 * PAGE, none, flags, -1, 0);
            assert_ne!(p, libc::MAP_FAILED, "two-page reservation");
            let prot = libc::PROT_READ | libc::PROT_WRITE;
            let rw = libc::mmap(p, PAGE, prot, flags | libc::MAP_FIXED, -1, 0);
            assert_eq!(rw, p, "read-write first page");
            p as usize
        };
        unsafe { std::slice::from_raw_parts_mut(base as *mut u8, PAGE) }.fill(0x90);
        let ro = read_only_file_page("cross", Some(base + PAGE));
        assert_eq!(ro, base + PAGE);
        let target = base + PAGE - 2;
        let op = PatchOp::Patch {
            target,
            old: &[0x90; 4],
            new: &[0xCC; 4],
        };
        let failure = unsafe { patch_all(&[op]) }.unwrap_err();
        let (bytes, rw_perms, ro_perms) = (read(base, PAGE), perms_of(base), perms_of(ro));
        unsafe { libc::munmap(base as *mut libc::c_void, 2 * PAGE) };
        assert_eq!(failure.index, 0);
        assert!(
            matches!(failure.error, PatchError::Detour(DetourError::Protect(at)) if at == target),
            "{:?}",
            failure.error
        );
        assert!(bytes.iter().all(|&b| b == 0x90), "first page untouched");
        assert_eq!(rw_perms, "rw-p", "first page put back, not left rwx");
        assert_eq!(ro_perms, "r--s");
        assert!(rollback_failure().is_none());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn write_and_rollback_keep_a_read_write_page_read_write() {
        let page = code_page();
        assert_eq!(perms_of(page), "rw-p");
        let ok = PatchOp::Patch {
            target: page + 12,
            old: &CODE[12..16],
            new: &[0xCC; 4],
        };
        unsafe { patch_all(&[ok]) }.unwrap();
        assert_eq!(read(page + 12, 4), [0xCC; 4]);
        assert_eq!(
            perms_of(page),
            "rw-p",
            "a write keeps the page's own protection"
        );

        let ro = read_only_file_page("rw-rollback", None);
        let ops = [
            PatchOp::Patch {
                target: page,
                old: &CODE[..5],
                new: &[0x90; 5],
            },
            PatchOp::Patch {
                target: ro,
                old: &[0x90; 4],
                new: &[0xCC; 4],
            },
        ];
        let failure = unsafe { patch_all(&ops) }.unwrap_err();
        let ro_perms = perms_of(ro);
        unsafe { libc::munmap(ro as *mut libc::c_void, PAGE) };
        assert_eq!(failure.index, 1);
        assert!(
            matches!(failure.error, PatchError::Detour(DetourError::Protect(at)) if at == ro),
            "{:?}",
            failure.error
        );
        assert_eq!(read(page, 5), CODE[..5]);
        assert_eq!(
            perms_of(page),
            "rw-p",
            "a rollback keeps the page's own protection"
        );
        assert_eq!(ro_perms, "r--s");
        assert!(rollback_failure().is_none());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn page_protections_reads_each_page_and_refuses_unmapped() {
        let maps = "1000-3000 rw-p 00000000 00:00 0\n3000-4000 r-xp 00000000 00:00 0 /x\n";
        let rw = libc::PROT_READ | libc::PROT_WRITE;
        let rx = libc::PROT_READ | libc::PROT_EXEC;
        assert_eq!(
            page_protections(maps, 0x2ff0, 0x20),
            Some(vec![(0x2000, rw), (0x3000, rx)])
        );
        assert_eq!(page_protections(maps, 0x1000, 1), Some(vec![(0x1000, rw)]));
        assert_eq!(page_protections(maps, 0x3ff0, 0x20), None);
        assert_eq!(page_protections(maps, 0x500, 4), None);
    }

    #[test]
    fn detour_error_keeps_its_six_variants() {
        let name = |e: &DetourError| match e {
            DetourError::Length(_) => "Length",
            DetourError::Displacement(_) => "Displacement",
            DetourError::OtherCode(_) => "OtherCode",
            DetourError::NoRoom(_) => "NoRoom",
            DetourError::Reach(_) => "Reach",
            DetourError::Protect(_) => "Protect",
        };
        let all = [
            DetourError::Length(0),
            DetourError::Displacement(0),
            DetourError::OtherCode(0),
            DetourError::NoRoom(0),
            DetourError::Reach(0),
            DetourError::Protect(0),
        ];
        let names: Vec<_> = all.iter().map(name).collect();
        assert_eq!(
            names,
            [
                "Length",
                "Displacement",
                "OtherCode",
                "NoRoom",
                "Reach",
                "Protect"
            ]
        );
    }

    #[test]
    fn single_op_errors_narrow_to_detour_error() {
        assert!(matches!(
            narrow(PatchError::Detour(DetourError::Reach(7))),
            DetourError::Reach(7)
        ));
        assert!(matches!(
            narrow(PatchError::Reprotect(8)),
            DetourError::Protect(8)
        ));
        assert!(matches!(
            narrow(PatchError::Overlap(9)),
            DetourError::OtherCode(9)
        ));
        let failed = PatchError::RollbackFailed {
            cause: Box::new(PatchError::Reprotect(10)),
            failed_restores: 1,
        };
        assert!(matches!(narrow(failed), DetourError::Protect(10)));
    }
}
