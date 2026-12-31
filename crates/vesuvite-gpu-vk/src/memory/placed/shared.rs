//! Shared RAM, for drivers that map no memory at a chosen address (`VK_EXT_map_memory_placed`), as all on Windows: ordinary pages at the title's own address, imported for the card (`VK_EXT_external_memory_host`), under a buffer that asks for that same address. Both sides use the same bytes.
//!
//! The pages belong to the memory object: `VkDevice::allocate_over` keeps them until `vkFreeMemory` has returned, whoever frees it and when. Only then are they given back, and only then may their range be used again; its addresses stay reserved throughout.

use super::*;
use crate::memory::import::{HOST_POINTER, importable_or_why, shared_memory_type, validate_import_range};

static NOT_GIVEN_BACK: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.shared_ram", "not_given_back").what("ranges of shared RAM whose pages the system did not take back; their addresses are not used again");

/// The ranges that have pages, of every device: addresses exist once in a process.
static TAKEN: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

fn taken<R>(f: impl FnOnce(&mut Vec<(usize, usize)>) -> R) -> R {
    f(&mut TAKEN.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Pages of RAM at chosen addresses, given back when dropped.
pub(super) struct Pages {
    at: usize,
    len: usize,
}

impl Pages {
    /// Puts pages, all zero, into `[at, at + len)`, a range the caller reserved. A range whose last pages are not gone yet is an error.
    pub(super) fn commit(at: usize, len: usize) -> BackendResult<Self> {
        let free = taken(|all| {
            let free = all.iter().all(|&(start, size)| at + len <= start || start + size <= at);
            if free {
                all.push((at, len));
            }
            free
        });
        if !free {
            return Err(BackendError::Unsupported(format!("shared RAM: {at:#x} + {len:#x} still has the pages of memory that is not freed")));
        }
        if let Err(error) = os::commit(at, len) {
            forget(at);
            return Err(BackendError::OutOfMemory(format!("shared RAM: the system gives no pages at {at:#x} + {len:#x}: {error}")));
        }
        Ok(Self { at, len })
    }
}

fn forget(at: usize) {
    taken(|all| all.retain(|&(start, _)| start != at));
}

impl Drop for Pages {
    fn drop(&mut self) {
        match os::decommit(self.at, self.len) {
            Ok(()) => forget(self.at),
            Err(error) => {
                let failed = NOT_GIVEN_BACK.hit();
                tracing::error!(at = format_args!("{:#x}", self.at), len = self.len, %error, failed, "shared RAM: the system did not take the pages back; their addresses are not used again (counted)");
            }
        }
    }
}

#[cfg(unix)]
mod os {
    use std::io::{Error, Result};

    fn protect(at: usize, len: usize, access: libc::c_int) -> Result<()> {
        // SAFETY: a range of the caller's own, which nothing uses.
        if unsafe { libc::mprotect(at as *mut _, len, access) } == 0 { Ok(()) } else { Err(Error::last_os_error()) }
    }

    pub(super) fn commit(at: usize, len: usize) -> Result<()> {
        protect(at, len, libc::PROT_READ | libc::PROT_WRITE).inspect_err(|_| {
            // It may have opened a part.
            if let Err(error) = protect(at, len, libc::PROT_NONE) {
                tracing::error!(at = format_args!("{at:#x}"), len, %error, "shared RAM: a range that got no pages could not be closed again");
            }
        })
    }

    pub(super) fn decommit(at: usize, len: usize) -> Result<()> {
        // SAFETY: as above.
        if unsafe { libc::madvise(at as *mut _, len, libc::MADV_DONTNEED) } != 0 {
            return Err(Error::last_os_error());
        }
        protect(at, len, libc::PROT_NONE)
    }
}

#[cfg(windows)]
mod os {
    use std::io::{Error, Result};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_DECOMMIT, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    /// All of it or nothing.
    pub(super) fn commit(at: usize, len: usize) -> Result<()> {
        // SAFETY: a reserved range of the caller's own.
        if unsafe { VirtualAlloc(at as *const _, len, MEM_COMMIT, PAGE_READWRITE) }.is_null() { Err(Error::last_os_error()) } else { Ok(()) }
    }

    pub(super) fn decommit(at: usize, len: usize) -> Result<()> {
        // SAFETY: as above, and nothing uses it.
        if unsafe { VirtualFree(at as *mut _, len, MEM_DECOMMIT) } != 0 { Ok(()) } else { Err(Error::last_os_error()) }
    }
}

/// What `op` for RAM at `at` failed with: a refused address, or as [`vk_err`] has it.
fn at_err(error: vk::Result, op: &str, at: *mut u8) -> BackendError {
    match error {
        vk::Result::ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS => BackendError::AddressRefused(format!("{op} at {at:p}: {error:?}")),
        _ => vk_err(error, op),
    }
}

impl MemoryManager {
    /// `create_fixed` where the driver maps nothing at a chosen address.
    pub(super) fn create_shared(&self, resources: &ResourceStore, at: *mut u8, len: u64, kind: MemoryKind, pool: MemoryPool) -> BackendResult<ImportedRange> {
        if kind != MemoryKind::Shared {
            return Err(BackendError::Unsupported("fixed memory: the driver maps no card memory at a chosen address (VK_EXT_map_memory_placed and what it needs); only RAM can be shared there".into()));
        }
        let user = format!("shared RAM of pool {pool:?}");
        let made = self.shared_parts(at, len, |info, pages| self.device.allocate_over(info, Some(&user), Box::new(pages)));
        let FixedParts { buffer, memory, card: gpu_va, .. } = made.inspect_err(|error| {
            let failed = NOT_AT_ADDRESS.hit();
            if should_warn_pow2(failed) {
                tracing::error!(at = format_args!("{at:p}"), len, %error, failed, "shared RAM: not made (counted; said at each count that doubles)");
            }
        })?;
        self.record_alloc(kind, pool, len);
        self.note_import(len);
        let token = AllocToken { memory, offset: 0, size: len, mapped: None, slab_id: None, dedicated: false, pool, kind };
        let id = resources.register_buffer_over(buffer, Some(token), pool, gpu_va, Some(at), len);
        books(|b| b.note(key(resources, id), Rec { memory, at: at as usize, len, mapped: Mapped::Imported }));
        Ok(ImportedRange { buffer: id, gpu_va, len })
    }

    /// Whether RAM at `[at, at + len)`, a reserved range on 64 KiB that nothing uses, can be shared with the card at that address; the error says why not. All of it goes at once, and it is noted nowhere as a user of card memory.
    pub fn takes_shared_ram(&self, at: *mut u8, len: u64) -> Result<(), String> {
        arena_range_ok(at as usize, len, 0).map_err(|e| e.to_string())?;
        let made = self.shared_parts(at, len, |info, pages| self.device.allocate_over(info, None, Box::new(pages)));
        let parts = made.map_err(|e| e.to_string())?;
        self.end_shared(parts.buffer, parts.memory);
        Ok(())
    }

    /// Lets go what nobody has seen: the buffer, the memory, and with it its pages.
    fn end_shared(&self, buffer: vk::Buffer, memory: vk::DeviceMemory) {
        // SAFETY: both just made, and in no table yet.
        unsafe {
            self.device.raw.destroy_buffer(buffer, None);
            self.device.free_memory(memory);
        }
    }

    /// Pages at `at`, imported, and a buffer over them that lies there on the card too; its memory, which has the pages from then on, from `allocate`. An error leaves nothing behind.
    fn shared_parts(&self, at: *mut u8, len: u64, allocate: impl FnOnce(&vk::MemoryAllocateInfo<'_>, Pages) -> Result<vk::DeviceMemory, vk::Result>) -> BackendResult<FixedParts> {
        let dev = &self.device;
        let raw = &dev.raw;
        if dev.ext_external_memory_host.is_none() {
            return Err(BackendError::Unsupported("shared RAM: the driver takes no RAM of ours (no VK_EXT_external_memory_host)".into()));
        }
        validate_import_range(at, len, dev.min_imported_host_pointer_alignment)?;
        // Without the feature the driver may still put it there: where it lies is compared below.
        let asked = dev.has_capture_replay.then_some(at as u64);
        importable_or_why(dev, wish_flags(asked), arena_buffer_usage(dev))?;
        let buffer = title_buffer_over(dev, len, asked, HOST_POINTER).map_err(|e| at_err(e, "vkCreateBuffer(shared RAM)", at))?;
        let made = (|| {
            let req = unsafe { raw.get_buffer_memory_requirements(buffer) };
            let align = req.alignment.max(1);
            if req.size > len || !(at as u64).is_multiple_of(align) {
                return Err(BackendError::Unsupported(format!("shared RAM: the buffer wants {} bytes on {align} for {len} at {at:p}", req.size)));
            }
            let pages = Pages::commit(at as usize, len as usize)?;
            let memory_type = shared_memory_type(&self.mem_props, self.host_pointer_types(at)?, req.memory_type_bits)?;
            let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(HOST_POINTER).host_pointer(at.cast());
            let mut flags = vk::MemoryAllocateFlags::DEVICE_ADDRESS;
            // The flag alone: Vulkan allows no address on imported memory (VUIDs 03332, 03333).
            if asked.is_some() {
                flags |= vk::MemoryAllocateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY;
            }
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(flags);
            let info = vk::MemoryAllocateInfo::default().allocation_size(len).memory_type_index(memory_type).push_next(&mut import).push_next(&mut flags);
            let memory = allocate(&info, pages).map_err(|e| at_err(e, "vkAllocateMemory(shared RAM)", at))?;
            Ok((memory, memory_type))
        })();
        let (memory, memory_type) = made.inspect_err(|_| unsafe { raw.destroy_buffer(buffer, None) })?;
        if let Err(e) = unsafe { raw.bind_buffer_memory(buffer, memory, 0) } {
            self.end_shared(buffer, memory);
            return Err(at_err(e, "vkBindBufferMemory(shared RAM)", at));
        }
        let card = unsafe { raw.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        if card != at as u64 {
            self.end_shared(buffer, memory);
            return Err(BackendError::AddressRefused(format!("shared RAM: the driver puts the buffer for {at:p} at {card:#x} on the card{}", if asked.is_some() { "" } else { ", and takes no wish for an address (no bufferDeviceAddressCaptureReplay)" })));
        }
        Ok(FixedParts { buffer, memory, memory_type, kind: MemoryKind::Shared, card })
    }
}

#[cfg(test)]
#[path = "shared_tests.rs"]
mod tests;
