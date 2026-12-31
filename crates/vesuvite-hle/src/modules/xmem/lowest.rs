//! The lowest free place for a request of the title's with no address, as Linux gives it. Windows would choose any between the bounds, on a PC with high entropy anywhere up to 1 TiB, and shaders reach 128 GiB.

use super::*;

/// Places start on this at least.
const GRANULE: usize = 64 << 10;
/// How far the next try goes where the system says free and refuses: Wine does not know what the Linux driver mapped.
const STEP: usize = 2 << 20;
const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;

/// The lowest `[at, at + size)` on `alignment` in `[from, last]` that `query` says is free.
fn free_place(mut from: usize, last: usize, size: usize, alignment: usize, query: impl Fn(usize) -> Option<RegionInfo>) -> Option<usize> {
    loop {
        let region = query(from).filter(|region| region.region_size != 0)?;
        let end = region.base_address.checked_add(region.region_size)?;
        let at = from.max(region.base_address).checked_next_multiple_of(alignment)?;
        if at.checked_add(size - 1)? > last {
            return None;
        }
        if region.state == MEM_FREE && at + size <= end {
            return Some(at);
        }
        from = end;
    }
}

/// `ask` at the lowest place in `[from, last]` it gets; null, with the last error set, if there is none or for another reason than the place.
pub(super) fn take(from: usize, last: usize, size: usize, alignment: usize, ask: impl Fn(usize) -> *mut c_void) -> *mut c_void {
    let size_taken = size.max(1).next_multiple_of(GRANULE);
    let mut next = from;
    while let Some(at) = free_place(next, last, size_taken, alignment.max(GRANULE), query_region) {
        let got = ask(at);
        if !got.is_null() || crate::os::sys::get_last_error() != ERROR_INVALID_ADDRESS {
            return got;
        }
        // Taken by another thread meanwhile, or by something the system does not tell of.
        next = (at + 1).next_multiple_of(STEP);
    }
    crate::os::sys::set_last_error(ERROR_NOT_ENOUGH_MEMORY);
    std::ptr::null_mut()
}

#[cfg(test)]
#[path = "lowest_tests.rs"]
mod tests;
