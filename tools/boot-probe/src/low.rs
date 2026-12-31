//! Way L of BOOT-AMD-WINDOWS.md: RADV takes every card address from `amdgpu_va_range_alloc` of libdrm. This program exports a function of that name, so the driver calls it. Every call goes on to libdrm unchanged but the one that this thread makes for a buffer of the title's right now.

use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `AMDGPU_VA_RANGE_32_BIT`: below 4 GiB.
const BELOW_4_GIB: u64 = 1;
/// `AMDGPU_VA_RANGE_HIGH`: the upper half.
const UPPER_HALF: u64 = 2;

type RangeAlloc = unsafe extern "C" fn(*mut c_void, u32, u64, u64, u64, *mut u64, *mut *mut c_void, u64) -> c_int;

/// What the driver asks of libdrm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Call {
    size: u64,
    align: u64,
    required: u64,
    flags: u64,
}

/// What came of the call that was changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Taken {
    /// libdrm's answer, 0 for yes.
    pub error: c_int,
    pub at: u64,
    /// The alignment the driver wanted, where the address does not have it.
    pub lowered: Option<u64>,
}

#[derive(Clone, Copy)]
enum Wish {
    Open { at: u64, bytes: u64 },
    Taken(Taken),
}

thread_local! {
    static WISH: Cell<Option<Wish>> = const { Cell::new(None) };
}
static CALLS: AtomicU64 = AtomicU64::new(0);
static LOST: AtomicU64 = AtomicU64::new(0);

/// Calls of the driver so far.
pub fn calls() -> u64 {
    CALLS.load(Relaxed)
}

/// Calls that failed because libdrm's own function was not found.
pub fn lost() -> u64 {
    LOST.load(Relaxed)
}

/// Runs `allocate`; the first range of `bytes` or more it asks for lies at `at` exactly, or is refused. `None` if it asked for none.
pub fn at<T>(at: u64, bytes: u64, allocate: impl FnOnce() -> T) -> (T, Option<Taken>) {
    WISH.set(Some(Wish::Open { at, bytes }));
    let made = allocate();
    let taken = match WISH.take() {
        Some(Wish::Taken(taken)) => Some(taken),
        _ => None,
    };
    (made, taken)
}

/// The call for a range at `at`: libdrm refuses an address that is off the alignment, and RADV asks for 2 MiB.
fn low(call: Call, at: u64) -> Call {
    let own = 1 << at.trailing_zeros();
    let half = if at + call.size <= 1 << 32 { BELOW_4_GIB } else { 0 };
    Call { align: call.align.min(own), required: at, flags: call.flags & !(UPPER_HALF | BELOW_4_GIB) | half, ..call }
}

/// Hands `call` on by `ask`, changed if it is the one this thread wishes for; `ask` gives the error and the address.
fn answer(call: Call, ask: impl FnOnce(Call) -> (c_int, u64)) -> c_int {
    let ours = match WISH.get() {
        Some(Wish::Open { at, bytes }) if call.size >= bytes && call.flags & BELOW_4_GIB == 0 => Some(low(call, at)),
        _ => None,
    };
    let sent = ours.unwrap_or(call);
    let (error, at) = ask(sent);
    if ours.is_some() {
        WISH.set(Some(Wish::Taken(Taken { error, at, lowered: (sent.align < call.align).then_some(call.align) })));
    }
    error
}

/// libdrm's function, and how it was found.
fn real() -> Option<&'static (RangeAlloc, &'static str)> {
    static REAL: OnceLock<Option<(RangeAlloc, &str)>> = OnceLock::new();
    const NAME: *const std::ffi::c_char = c"amdgpu_va_range_alloc".as_ptr();
    REAL.get_or_init(|| unsafe {
        let mut found = (libc::dlsym(libc::RTLD_NEXT, NAME), "RTLD_NEXT");
        if found.0.is_null() {
            // The Vulkan loader opens drivers for themselves alone: what they bring along is not behind us in the search.
            let library = libc::dlopen(c"libdrm_amdgpu.so.1".as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD);
            if !library.is_null() {
                found = (libc::dlsym(library, NAME), "the libdrm_amdgpu.so.1 already loaded, not RTLD_NEXT");
            }
        }
        let ours = amdgpu_va_range_alloc as RangeAlloc as *mut c_void;
        // SAFETY: libdrm's header gives the function this form since it exists.
        (!found.0.is_null() && found.0 != ours).then(|| (std::mem::transmute::<*mut c_void, RangeAlloc>(found.0), found.1))
    })
    .as_ref()
}

pub fn found_by() -> &'static str {
    real().map_or("NOT FOUND", |&(_, how)| how)
}

/// Keeps the linker from leaving the function out: nothing here calls it.
#[used]
static KEPT: RangeAlloc = amdgpu_va_range_alloc;

/// # Safety
/// As libdrm's function of this name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn amdgpu_va_range_alloc(device: *mut c_void, kind: u32, size: u64, align: u64, required: u64, at: *mut u64, handle: *mut *mut c_void, flags: u64) -> c_int {
    CALLS.fetch_add(1, Relaxed);
    let Some(&(real, _)) = real() else {
        LOST.fetch_add(1, Relaxed);
        return -libc::ENOSYS;
    };
    answer(Call { size, align, required, flags }, |c| {
        // SAFETY: the driver's own arguments, but for the address and what goes with it.
        let error = unsafe { real(device, kind, c.size, c.align, c.required, at, handle, c.flags) };
        (error, if error == 0 { unsafe { *at } } else { 0 })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ranges::{GIB, MIB, RANGES};

    /// As RADV asks: 2 MiB on 2 MiB, anywhere in the upper half.
    const RADV: Call = Call { size: 2 * MIB, align: 2 * MIB, required: 0, flags: UPPER_HALF };

    #[test]
    fn a_wish_changes_the_address_the_half_and_an_alignment_that_does_not_fit() {
        assert_eq!(low(RADV, 0x2001_0000), Call { size: 2 * MIB, align: 0x1_0000, required: 0x2001_0000, flags: BELOW_4_GIB });
        assert_eq!(low(RADV, 88 * GIB), Call { size: 2 * MIB, align: 2 * MIB, required: 88 * GIB, flags: 0 });
        assert_eq!(low(Call { flags: UPPER_HALF | 4, ..RADV }, 88 * GIB).flags, 4, "other flags stay");
    }

    #[test]
    fn nothing_was_asked_is_told_from_a_yes() {
        assert_eq!(at(88 * GIB, 2 * MIB, || 7), (7, None));
        assert!(WISH.get().is_none());
    }

    #[test]
    fn one_call_of_this_thread_is_changed_and_no_other() {
        let sent = |call: Call| {
            let mut sent = None;
            answer(call, |c| { sent = Some(c); (0, c.required) });
            sent.unwrap()
        };
        assert_eq!(sent(RADV), RADV, "nobody wishes");
        let small = Call { size: 4096, ..RADV };
        let (_, taken) = at(0x2001_0000, 2 * MIB, || {
            assert_eq!(sent(small), small, "too small to be ours");
            let below = Call { flags: UPPER_HALF | BELOW_4_GIB, ..RADV };
            assert_eq!(sent(below), below, "the driver must have its 32-bit memory");
            assert_eq!(std::thread::spawn(move || answer(RADV, |c| (i32::from(c == RADV), 0))).join().unwrap(), 1, "another thread");
            assert_eq!(sent(RADV).required, 0x2001_0000);
            assert_eq!(sent(RADV), RADV, "the second of the same size");
        });
        assert_eq!(taken, Some(Taken { error: 0, at: 0x2001_0000, lowered: Some(2 * MIB) }));
        assert_eq!(sent(RADV), RADV, "afterwards");
        assert_eq!(at(88 * GIB, 2 * MIB, || answer(RADV, |_| (-22, 0))), (-22, Some(Taken { error: -22, at: 0, lowered: None })));
    }

    /// libdrm's own book of addresses, which needs no card: it takes the changed calls, refuses the unchanged address, and has the range again when it was freed.
    #[test]
    #[ignore = "needs libdrm_amdgpu.so.1 of 2.4.12x or newer; no card"]
    fn libdrm_gives_the_titles_addresses_for_the_changed_calls() {
        type Init = unsafe extern "C" fn(*mut c_void, u64, u64, u64, u64, u32);
        let library = unsafe { libc::dlopen(c"libdrm_amdgpu.so.1".as_ptr(), libc::RTLD_NOW) };
        assert!(!library.is_null());
        let find = |name: &std::ffi::CStr| {
            let found = unsafe { libc::dlsym(library, name.as_ptr()) };
            assert!(!found.is_null(), "{name:?}");
            found
        };
        unsafe {
            let new: unsafe extern "C" fn() -> *mut c_void = std::mem::transmute(find(c"amdgpu_va_manager_alloc"));
            let init: Init = std::mem::transmute(find(c"amdgpu_va_manager_init"));
            let alloc: RangeAlloc = std::mem::transmute(find(c"amdgpu_va_range_alloc2"));
            let free: unsafe extern "C" fn(*mut c_void) -> c_int = std::mem::transmute(find(c"amdgpu_va_range_free"));
            let book = new();
            // The two halves as the kernel states them for RDNA 2.
            init(book, 0x20_0000, 0x8000_0000_0000, 0xffff_8000_0000_0000, 0xffff_ffff_ffff_0000, 4096);
            let ask = |c: Call| {
                let (mut at, mut handle) = (0, std::ptr::null_mut());
                (alloc(book, 0, c.size, c.align, c.required, &mut at, &mut handle, c.flags), at, handle)
            };
            let own = ask(RADV);
            assert!(own.0 == 0 && own.1 >> 47 == 0x1ffff, "{own:x?}");
            for range in RANGES {
                assert_ne!(ask(Call { required: range.at, ..RADV }).0, 0, "with the flag for the upper half");
                for _ in 0..2 {
                    let first = ask(low(RADV, range.at));
                    assert_eq!((first.0, first.1), (0, range.at), "{}", range.name);
                    assert_ne!(ask(low(RADV, range.at)).0, 0, "taken");
                    assert_eq!(free(first.2), 0);
                }
            }
        }
    }
}
