//! Keeps the game process out of transparent huge pages.
//!
//! mimalloc and `libnvidia-glcore` both mark memory `MADV_HUGEPAGE`; under `defrag=madvise` a fault there compacts memory inside the faulting thread.

use std::io;

/// Disables huge pages for this process and the ones it starts, memory already advised included.
pub(crate) fn disable() -> io::Result<()> {
    let on: libc::c_ulong = 1;
    let zero: libc::c_ulong = 0;
    // SAFETY: takes no pointers; it sets a flag of this process's address space.
    if unsafe { libc::prctl(libc::PR_SET_THP_DISABLE, on, zero, zero, zero) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Says once at startup how [`disable`] went.
pub(crate) fn report(result: &io::Result<()>) {
    match result {
        Ok(()) => tracing::info!("huge pages: off for this process, so no thread compacts memory at a page fault"),
        Err(err) => tracing::warn!(
            %err,
            "huge pages: could not be turned off for this process; page faults may stall on memory compaction"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HUGE: usize = 2 << 20;

    fn disabled() -> libc::c_int {
        let zero: libc::c_ulong = 0;
        // SAFETY: reads a flag of this process.
        unsafe { libc::prctl(libc::PR_GET_THP_DISABLE, zero, zero, zero, zero) }
    }

    /// `(advised MADV_HUGEPAGE, the kernel may back it with huge pages, KiB backed by them)` of the mapping that holds `at`.
    fn huge_state(at: usize) -> (bool, bool, u64) {
        let text = std::fs::read_to_string("/proc/self/smaps").unwrap();
        let (mut inside, mut eligible, mut huge_kb) = (false, None, None);
        for line in text.lines() {
            if line.starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit()) {
                let (lo, hi) = line.split_whitespace().next().unwrap().split_once('-').unwrap();
                inside = usize::from_str_radix(lo, 16).unwrap() <= at && at < usize::from_str_radix(hi, 16).unwrap();
            } else if inside {
                if let Some(v) = line.strip_prefix("THPeligible:") {
                    eligible = Some(v.trim() != "0");
                } else if let Some(v) = line.strip_prefix("AnonHugePages:") {
                    huge_kb = Some(v.trim().trim_end_matches(" kB").parse().unwrap());
                } else if let Some(flags) = line.strip_prefix("VmFlags:") {
                    return (flags.split_whitespace().any(|f| f == "hg"), eligible.unwrap(), huge_kb.unwrap());
                }
            }
        }
        panic!("no mapping holds {at:#x}");
    }

    /// Memory advised as the NVIDIA driver advises its own, and a block of the binary's real allocator, both written to.
    fn advised_and_allocated() -> ((bool, bool, u64), (bool, bool, u64)) {
        let len = 8 * HUGE;
        // SAFETY: a mapping of our own, written only inside its bounds and unmapped once.
        let advised = unsafe {
            let base = libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert_ne!(base, libc::MAP_FAILED);
            assert_eq!(libc::madvise(base, len, libc::MADV_HUGEPAGE), 0);
            base.cast::<u8>().write_bytes(1, len);
            let state = huge_state(base as usize);
            libc::munmap(base, len);
            state
        };
        let block = std::hint::black_box(vec![1u8; len]);
        (advised, huge_state(block.as_ptr() as usize + len / 2))
    }

    #[test]
    fn after_disable_neither_advised_memory_nor_the_allocator_gets_huge_pages() {
        let system = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled").unwrap_or_default();
        let possible = !system.is_empty() && !system.contains("[never]") && disabled() == 0;
        if possible {
            let (advised, allocated) = advised_and_allocated();
            assert!(advised.0 && advised.1, "control: advised memory may get huge pages: {advised:?}");
            #[cfg(feature = "mimalloc")]
            assert!(allocated.0 && allocated.1, "control: mimalloc advises its memory: {allocated:?}");
            eprintln!("before: advised={advised:?} allocated={allocated:?}");
        } else {
            eprintln!("huge pages are already off here; the control was not exercised");
        }
        disable().expect("PR_SET_THP_DISABLE");
        assert_eq!(disabled(), 1);
        let (advised, allocated) = advised_and_allocated();
        eprintln!("after: advised={advised:?} allocated={allocated:?}");
        assert_eq!((advised.1, advised.2), (false, 0));
        assert!(!allocated.1, "the allocator's memory may still get huge pages: {allocated:?}");
    }
}
