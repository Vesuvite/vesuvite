//! The addresses of the title's graphics heap (`vesuvite_gpu::graphics_heap::ROOM`), a placeholder made before the driver is loaded. The one request the heap is made with (title 0x141e8649a: no address, the five parts' sizes together, `MEM_RESERVE | MEM_RESERVE_PLACEHOLDER`, XMem flags 7, `PAGE_NOACCESS`; 185 MiB) gets its front part, cut off with no moment in which the addresses are free. The title cuts the five parts itself and asks for each again with XMem flags 0x27. The rest stays reserved for the run: the card's buffer has memory there.

use super::*;
use vesuvite_gpu::graphics_heap::{ASKED, ROOM, TitleRange};

const BLOCK: u64 = 64 << 10;
/// XMem flags of the heap's parts.
const GRAPHICS_HEAP: u64 = 0x27;
/// `MEM_PRESERVE_PLACEHOLDER`, with `MEM_RELEASE`: cuts a placeholder in two.
const CUT: u32 = 2;

/// The range while it is reserved and not yet asked for.
static KEPT: Mutex<Option<TitleRange>> = Mutex::new(None);

/// Reserves the heap's addresses. An error if something lies there: the title's tables work nowhere else.
pub fn reserve_graphics_heap() -> Result<(), String> {
    keep(&KEPT, ROOM, "graphics heap")
}

/// Reserves `range` for the title's `what`.
pub(super) fn keep(kept: &Mutex<Option<TitleRange>>, range: TitleRange, what: &str) -> Result<(), String> {
    let at = reserve(range);
    if at as u64 != range.at {
        let error = std::io::Error::last_os_error();
        if at != 0 {
            guest_free(at, 0, MEM_RELEASE);
        }
        log_low4g_map();
        return Err(format!(
            "the title's {what} needs addresses {:#x}..{:#x}, and something in this process lies there ({error})",
            range.at,
            range.end()
        ));
    }
    *kept.lock().unwrap_or_else(|e| e.into_inner()) = Some(range);
    Ok(())
}

pub(super) fn reserve(range: TitleRange) -> usize {
    let (at, len) = (range.at as usize, range.len as usize);
    #[cfg(windows)]
    return unsafe { VirtualAlloc2(GetCurrentProcess(), at as *const c_void, len, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0) } as usize;
    #[cfg(target_os = "linux")]
    vesuvite_win32_linux::kernel_mem::virtual_alloc2(at, len, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, 0, 0, 0, PAGE_NOACCESS)
}

/// The placeholder for the title's request of `size` bytes with no address, if it is the heap's: `None` for any other request, or with no range kept (no title runs). `kind` and `flags` as the title passed them.
pub(super) fn heap_request(size: usize, kind: u32, flags: u64) -> Option<Result<usize, String>> {
    let placeholder = kind & MEM_RESERVE_PLACEHOLDER != 0 || kind & PAGES_64K == PAGES_64K;
    if !placeholder || kind & MEM_COMMIT != 0 || flags & ADDRESS_32BIT == 0 {
        return None;
    }
    give(&KEPT, ASKED, size, BLOCK, "graphics heap")
}

/// The front of the range kept, for a request of at least `least` bytes (a smaller one leaves the range alone), with `behind` bytes or more left behind it.
pub(super) fn give(kept: &Mutex<Option<TitleRange>>, least: u64, size: usize, behind: u64, what: &str) -> Option<Result<usize, String>> {
    if (size as u64) < least {
        return None;
    }
    let range = kept.lock().unwrap_or_else(|e| e.into_inner()).take()?;
    let len = (size as u64).checked_next_multiple_of(BLOCK).filter(|&len| len.checked_add(behind).is_some_and(|all| all <= range.len));
    Some(match len {
        None => Err(format!("the title asks for {size} bytes for its {what}, and {} are kept for it at {:#x}, {behind} of them behind it", range.len, range.at)),
        Some(len) if len < range.len && !guest_free(range.at as usize, len as usize, MEM_RELEASE | CUT) => {
            Err(format!("the title's {what} could not be cut from the addresses kept at {:#x}: {}", range.at, std::io::Error::last_os_error()))
        }
        Some(_) => Ok(range.at as usize),
    })
}

/// Why a part of the heap the title asks for at `base` cannot be: the heap's range is still kept, so its request was not recognised and the heap lies elsewhere.
pub(super) fn part_elsewhere(base: usize, size: usize, flags: u64) -> Option<String> {
    let kept = (*KEPT.lock().unwrap_or_else(|e| e.into_inner())).filter(|_| flags == GRAPHICS_HEAP)?;
    Some(format!("the title's graphics heap has a part at {base:#x}+{size:#x}, and its addresses are kept at {:#x}: its request was not recognised", kept.at))
}

/// Says a request of the title's that could be the heap's, or in its way: below 4 GiB, or of 64 MiB and more, until the heap's range is given.
pub(super) fn say_request(base: usize, size: usize, kind: u32, flags: u64, protect: u32, (lowest, highest): (usize, usize), result: usize) {
    let waiting = || KEPT.lock().unwrap_or_else(|e| e.into_inner()).is_some() || result as u64 == ROOM.at;
    if (flags & ADDRESS_32BIT != 0 || size >= 64 * MIB) && waiting() {
        tracing::info!(
            base = format_args!("{base:#x}"),
            size = format_args!("{size:#x}"),
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            protect = format_args!("{protect:#x}"),
            lowest = format_args!("{lowest:#x}"),
            highest = format_args!("{highest:#x}"),
            result = format_args!("{result:#x}"),
            "XMemVirtualAlloc before the graphics heap is placed"
        );
    }
}

/// Memory of the title's cannot lie where it must: said, then the process ends.
pub fn no_place(why: &str) -> ! {
    use crate::modules::lifecycle::{EndRequest, EndWhy, end_process_and_park};
    tracing::error!(why, "no place for the title's memory; stopping");
    eprintln!("vesuvite: {why}; stopping");
    end_process_and_park(EndRequest { code: 1, reason: "no place for the title's memory", why: EndWhy::Terminate })
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    /// Low addresses no other test asks for by address.
    const TEST: TitleRange = TitleRange { at: 0x7000_0000, len: 4 << 20 };

    #[test]
    fn the_heaps_request_gets_the_kept_addresses_and_one_that_does_not_fit_is_an_error() {
        const LEAST: u64 = 2 << 20;
        let kept = Mutex::new(None);
        assert!(give(&kept, LEAST, 3 << 20, BLOCK, "test heap").is_none(), "nothing kept: the host places it");

        keep(&kept, TEST, "test heap").expect("the test's range is free");
        assert!(keep(&Mutex::new(None), TEST, "test heap").unwrap_err().contains("0x70000000..0x70400000"), "taken twice");
        assert!(give(&kept, LEAST, LEAST as usize - 1, BLOCK, "test heap").is_none(), "too small to be the heap's");

        assert_eq!(give(&kept, LEAST, (3 << 20) + 1, BLOCK, "test heap"), Some(Ok(0x7000_0000)), "the range is still there after it");
        let region = |at: u64| query_region(at as usize).expect("asked");
        let (front, tail) = (region(TEST.at), region(TEST.at + 0x31_0000));
        assert_eq!((front.allocation_base as u64, front.region_size), (TEST.at, 0x31_0000), "whole 64 KiB blocks");
        assert_eq!((tail.allocation_base as u64, tail.region_size as u64), (TEST.at + 0x31_0000, TEST.len - 0x31_0000), "the rest stays reserved");
        assert_eq!((front.state, tail.state), (MEM_RESERVE, MEM_RESERVE));
        assert!(give(&kept, LEAST, 3 << 20, BLOCK, "test heap").is_none(), "given once");
        for at in [TEST.at, TEST.at + 0x31_0000] {
            assert!(guest_free(at as usize, 0, MEM_RELEASE));
        }

        keep(&kept, TEST, "test heap").expect("free again");
        let error = give(&kept, LEAST, TEST.len as usize, BLOCK, "test heap").unwrap().unwrap_err();
        assert!(error.contains("4194304 bytes") && error.contains("65536 of them behind it"), "{error}");
        assert!(guest_free(TEST.at as usize, 0, MEM_RELEASE));
    }

    /// The title's own arguments (0x141e86440): one placeholder, cut and asked for again part by part.
    #[test]
    fn the_title_gets_its_heap_at_the_kept_address_and_cuts_it_itself() {
        reserve_graphics_heap().expect("the heap's addresses are free");
        assert_eq!(part_elsewhere(0x2c01_0000, 11 << 20, 0x23), None, "no part of the heap");
        assert!(part_elsewhere(0x2c01_0000, 11 << 20, 0x27).unwrap().contains("not recognised"));
        // As `XMemAllocDefault` asks, and a small placeholder.
        let small = XMemVirtualAlloc(std::ptr::null_mut(), 1 << 20, 0x4_2000, 7, 1);
        assert!(!small.is_null() && !(ROOM.at..ROOM.end()).contains(&(small as u64)), "another 32-bit placeholder: {small:p}");
        let size = 185 << 20;
        let at = XMemVirtualAlloc(std::ptr::null_mut(), size, 0x4_2000, 7, 1);
        assert_eq!(at as u64, ROOM.at);
        let fed = vesuvite_gpu::graphics_heap::FED;
        let part = fed.at as *mut c_void;
        assert_eq!(title_virtual_free(part, fed.len as usize, 0x8002), 1, "cut, kept as a placeholder");
        assert_eq!(XMemVirtualAlloc(part, fed.len as usize, 0x2040_6000, 0x27, 0x1404), part);
        assert_eq!(part_elsewhere(part as usize, 11 << 20, 0x27), None, "the range is given");
        let tail = (ROOM.at + size as u64) as *mut c_void;
        for piece in [at, part, small, tail] {
            assert_eq!(title_virtual_free(piece, 0, MEM_RELEASE), 1);
        }
    }

    /// The heap made with arguments the range does not know, then its first part: the process ends at the part, before the title has a heap to draw with.
    #[test]
    fn a_heap_that_missed_its_range_ends_the_process_at_its_first_part() {
        const CHILD: &str = "VSV_TEST_HEAP_MISSED";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new("timeout")
                .args(["-k", "5", "60"])
                .arg(std::env::current_exe().unwrap())
                .args(["--exact", "modules::xmem::graphics_range::tests::a_heap_that_missed_its_range_ends_the_process_at_its_first_part", "--nocapture"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            assert_eq!(out.status.code(), Some(1), "{said}");
            assert!(said.contains("was not recognised; stopping") && said.contains("kept at 0x20010000"), "{said}");
            assert!(!said.contains("the part was given"), "{said}");
            return;
        }
        reserve_graphics_heap().expect("the heap's addresses are free");
        let at = XMemVirtualAlloc(std::ptr::null_mut(), 185 << 20, MEM_RESERVE, 7, 1);
        assert!(!at.is_null() && at as u64 != ROOM.at, "not recognised: {at:p}");
        XMemVirtualAlloc(at, 11 << 20, 0x2040_6000, 0x27, 0x1004);
        println!("the part was given");
    }

    #[test]
    fn only_a_placeholder_below_4_gib_is_the_heaps_request() {
        assert!(heap_request(185 << 20, 0x2040_2000, 0x23).is_none(), "the alias pool's arguments");
        assert!(heap_request(185 << 20, MEM_RESERVE | MEM_COMMIT, 7).is_none(), "a 32-bit block of the system allocator");
    }
}
