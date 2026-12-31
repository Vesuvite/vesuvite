//! Stubs for imports nobody implements yet.
//!
//! Each unresolved import gets 32 bytes of generated code:
//!
//! ```text
//! mov rcx, <&'static ImportSite>   ; 48 B9 imm64
//! mov rax, <unimplemented_import>  ; 48 B8 imm64
//! jmp rax                          ; FF E0
//! ```
//!
//! The jump keeps the title's return address on the stack, so the handler
//! returns straight to the caller. Bring-up then shows exactly which API to
//! implement next, rather than failing at load time.

use std::sync::atomic::AtomicU64;
#[cfg(windows)]
use std::sync::atomic::Ordering;

#[cfg(windows)]
use anyhow::{Result, bail};
#[cfg(windows)]
use windows_sys::Win32::System::Diagnostics::Debug::{
    DebugBreak, FlushInstructionCache, IsDebuggerPresent,
};
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
    VirtualFree, VirtualProtect,
};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// What an unimplemented import does when called.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnimplementedPolicy {
    /// Log, break into an attached debugger, then abort. The default:
    /// silently continuing usually crashes later and further from the cause.
    #[default]
    Trap,
    /// Log once per import and return 0. Useful to push through bring-up.
    ReturnZero,
}

/// Identifies one unresolved import. Leaked: lives as long as the process.
#[derive(Debug)]
pub struct ImportSite {
    pub dll: String,
    pub symbol: String,
    pub policy: UnimplementedPolicy,
    pub calls: AtomicU64,
}

#[cfg(windows)]
extern "win64" fn unimplemented_import(site: *const ImportSite) -> u64 {
    let site = unsafe { &*site };
    let previous = site.calls.fetch_add(1, Ordering::Relaxed);
    match site.policy {
        UnimplementedPolicy::ReturnZero => {
            if previous == 0 {
                tracing::warn!(dll = %site.dll, symbol = %site.symbol, "unimplemented import: called, returning 0");
            }
            0
        }
        UnimplementedPolicy::Trap => {
            tracing::error!(dll = %site.dll, symbol = %site.symbol, "unimplemented import: called");
            // Into the crash log too: `abort` ends the process without
            // running the handlers that write it.
            let (dll, symbol) = (&site.dll, &site.symbol);
            let text = format!("vesuvite: unimplemented import {dll}!{symbol} called");
            crate::log_crash(&text);
            // SAFETY: plain Win32 calls without preconditions.
            unsafe {
                if IsDebuggerPresent() != 0 {
                    DebugBreak();
                }
            }
            std::process::abort();
        }
    }
}

#[cfg(windows)]
const THUNK_SIZE: usize = 32;

/// Executable memory holding one stub per unresolved import.
#[cfg(windows)]
pub(crate) struct ThunkBlock {
    base: *mut u8,
    len: usize,
    used: usize,
    sites: Vec<*mut ImportSite>,
}

#[cfg(windows)]
pub struct SealedStubs {
    base: *mut u8,
    len: usize,
    sites: Vec<*mut ImportSite>,
}

#[cfg(windows)]
unsafe impl Send for SealedStubs {}

#[cfg(windows)]
unsafe impl Sync for SealedStubs {}

#[cfg(windows)]
impl SealedStubs {
    pub fn base(&self) -> usize {
        self.base as usize
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn site_count(&self) -> usize {
        self.sites.len()
    }

    pub fn commit(mut self) {
        let _ = std::mem::take(&mut self.sites);
        std::mem::forget(self);
    }
}

#[cfg(windows)]
impl Drop for SealedStubs {
    fn drop(&mut self) {
        if !self.base.is_null() {
            unsafe { VirtualFree(self.base as _, 0, MEM_RELEASE) };
        }
        for site in self.sites.drain(..) {
            unsafe { drop(Box::from_raw(site)) };
        }
    }
}

#[cfg(windows)]
impl ThunkBlock {
    /// Reserves room for `count` stubs (writable until [`Self::seal`]).
    pub(crate) fn new(count: usize) -> Result<Self> {
        let len = (count.max(1) * THUNK_SIZE).next_multiple_of(4096);
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        } as *mut u8;
        if base.is_null() {
            bail!(
                "VirtualAlloc for import stubs failed: {}",
                std::io::Error::last_os_error()
            );
        }
        Ok(ThunkBlock {
            base,
            len,
            used: 0,
            sites: Vec::with_capacity(count),
        })
    }

    /// Emits a stub for `site` and returns its address.
    pub(crate) fn emit(&mut self, site: ImportSite) -> Result<usize> {
        if self.used + THUNK_SIZE > self.len {
            bail!("import stub block is full");
        }
        let raw = Box::into_raw(Box::new(site));
        let mut code = [0xCC_u8; THUNK_SIZE];
        code[0..2].copy_from_slice(&[0x48, 0xB9]);
        code[2..10].copy_from_slice(&(raw as u64).to_le_bytes());
        code[10..12].copy_from_slice(&[0x48, 0xB8]);
        let handler = unimplemented_import as extern "win64" fn(*const ImportSite) -> u64;
        code[12..20].copy_from_slice(&(handler as *const () as u64).to_le_bytes());
        code[20..22].copy_from_slice(&[0xFF, 0xE0]);
        let at = unsafe {
            let at = self.base.add(self.used);
            std::ptr::copy_nonoverlapping(code.as_ptr(), at, THUNK_SIZE);
            at
        };
        self.sites.push(raw);
        self.used += THUNK_SIZE;
        Ok(at as usize)
    }

    /// Seals the block as read+execute; caller owns teardown until commit.
    pub(crate) fn seal(mut self) -> Result<SealedStubs> {
        let mut old = 0;
        let ok = unsafe { VirtualProtect(self.base as _, self.len, PAGE_EXECUTE_READ, &mut old) };
        if ok == 0 {
            bail!(
                "VirtualProtect for import stubs failed: {}",
                std::io::Error::last_os_error()
            );
        }
        unsafe { FlushInstructionCache(GetCurrentProcess(), self.base as _, self.len) };
        let base = std::mem::replace(&mut self.base, std::ptr::null_mut());
        let len = std::mem::replace(&mut self.len, 0);
        let sites = std::mem::take(&mut self.sites);
        Ok(SealedStubs { base, len, sites })
    }
}

#[cfg(windows)]
impl Drop for ThunkBlock {
    fn drop(&mut self) {
        if !self.base.is_null() {
            unsafe { VirtualFree(self.base as _, 0, MEM_RELEASE) };
        }
        for site in self.sites.drain(..) {
            unsafe { drop(Box::from_raw(site)) };
        }
    }
}
