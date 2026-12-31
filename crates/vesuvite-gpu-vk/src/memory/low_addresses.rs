//! Way L: RADV takes every card address from libdrm's `amdgpu_va_range_alloc`. This program exports a function of that name, so the driver calls it here. A call goes on to libdrm unchanged unless its thread has a wish for just that allocation.
#![cfg_attr(not(test), expect(dead_code, reason = "the counts and the lowered alignment are for the start's line of slice A2b"))]

use std::cell::Cell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::address_class::LOW_END;

/// `AMDGPU_VA_RANGE_32_BIT`: the lowest 4 GiB of a half.
const IN_32_BITS: u64 = 1;
/// `AMDGPU_VA_RANGE_HIGH`: the upper half.
const UPPER_HALF: u64 = 2;
/// `AMDGPU_VA_RANGE_REPLAYABLE`: libdrm searches from the top.
const FROM_THE_TOP: u64 = 4;

/// `amdgpu_gpu_va_range_general`: the one sort of range that memory lies in.
const GENERAL: u32 = 0;

/// How much more than the memory's size the driver may ask for: it rounds up to a page. A larger call is for something else.
const ROUNDING: u64 = 64 << 10;

type Alloc =
    unsafe extern "C" fn(*mut c_void, u32, u64, u64, u64, *mut u64, *mut *mut c_void, u64) -> c_int;
type Free = unsafe extern "C" fn(*mut c_void) -> c_int;

/// Where the next memory of this thread shall lie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wish {
    /// Exactly here.
    At(u64),
    /// The whole range below 64 GiB.
    Below64GiB,
}

/// What came of the call that was changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Taken {
    /// What the driver was told, 0 for yes.
    pub error: c_int,
    /// Where libdrm put the range, also if that was refused; 0 if libdrm said no.
    pub at: u64,
    /// The alignment the driver wanted, where the wished address does not have it.
    pub lowered: Option<u64>,
}

/// What the driver asked of us while a wish stood that it did not take up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NotTaken {
    /// Its calls on this thread.
    pub calls: u32,
    /// The size of the last one: `RADV_DEBUG=vm` adds a gap to every memory's.
    pub size: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Calls of all drivers of the process; 0 means that none asks us.
    pub calls: u64,
    /// Calls that failed because libdrm's own functions were not found.
    pub lost: u64,
    /// Ranges given back because they did not lie as wished.
    pub refused: u64,
}

static CALLS: AtomicU64 = AtomicU64::new(0);
static LOST: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn counts() -> Counts {
    Counts {
        calls: CALLS.load(Relaxed),
        lost: LOST.load(Relaxed),
        refused: REFUSED.load(Relaxed),
    }
}

#[derive(Clone, Copy)]
enum State {
    Open {
        wish: Wish,
        bytes: u64,
        seen: NotTaken,
    },
    /// The one call it was made for is on its way to libdrm: no other gets it.
    Claimed,
    /// What came of it, and what libdrm said to a range given back.
    Taken(Taken, c_int),
}

thread_local! {
    static STATE: Cell<Option<State>> = const { Cell::new(None) };
}

/// Runs `allocate`, which makes one memory of `bytes` and nothing else. The first general range of that size it asks for is placed by `wish` or refused; an error if it asked for none.
pub(crate) fn wishing<T>(
    wish: Wish,
    bytes: u64,
    allocate: impl FnOnce() -> T,
) -> (T, Result<Taken, NotTaken>) {
    struct Ends;
    impl Drop for Ends {
        fn drop(&mut self) {
            STATE.set(None);
        }
    }
    assert!(
        STATE.get().is_none(),
        "a wish for an address inside another"
    );
    let _ends = Ends;
    let seen = NotTaken::default();
    STATE.set(Some(State::Open { wish, bytes, seen }));
    let made = allocate();
    let answer = match STATE.get() {
        Some(State::Taken(taken, freed)) => {
            if taken.error != 0 && taken.at != 0 {
                tracing::error!(
                    ?wish,
                    lies = format_args!("{:#x}", taken.at),
                    bytes,
                    freed,
                    "libdrm gave a card address that was not wished for: given back, the allocation failed"
                );
            }
            Ok(taken)
        }
        Some(State::Open { seen, .. }) => Err(seen),
        Some(State::Claimed) | None => Err(seen),
    };
    say_lost();
    (made, answer)
}

/// Says calls that failed for want of libdrm's own functions, once for each new count: not said where they come, inside the driver.
pub(crate) fn say_lost() {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let lost = LOST.load(Relaxed);
    if SAID.fetch_max(lost, Relaxed) < lost {
        tracing::error!(
            lost,
            "the graphics driver asked for card addresses, but libdrm_amdgpu's own functions were not found: those allocations failed"
        );
    }
}

/// What the driver asks of libdrm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Call {
    size: u64,
    align: u64,
    required: u64,
    flags: u64,
}

impl Wish {
    fn change(self, call: Call) -> Call {
        match self {
            Wish::At(at) => {
                // libdrm refuses an address off the alignment, and RADV asks for 2 MiB.
                let align = if at == 0 {
                    call.align
                } else {
                    call.align.min(1 << at.trailing_zeros())
                };
                let half = if ends_by(at, call.size, 1 << 32) {
                    IN_32_BITS
                } else {
                    0
                };
                Call {
                    align,
                    required: at,
                    flags: call.flags & !UPPER_HALF | half,
                    ..call
                }
            }
            Wish::Below64GiB => Call {
                required: 0,
                flags: call.flags & !(UPPER_HALF | FROM_THE_TOP),
                ..call
            },
        }
    }

    fn met(self, at: u64, size: u64) -> bool {
        match self {
            Wish::At(wished) => at == wished,
            Wish::Below64GiB => ends_by(at, size, LOW_END),
        }
    }
}

fn ends_by(at: u64, size: u64, end: u64) -> bool {
    at.checked_add(size).is_some_and(|e| e <= end)
}

/// Takes the wish of this thread, if `call` is the allocation it was made for.
fn claim(kind: u32, call: Call) -> Option<Wish> {
    let Some(State::Open { wish, bytes, seen }) = STATE.get() else {
        return None;
    };
    let more = call.size.checked_sub(bytes);
    let ours = kind == GENERAL
        && call.flags & IN_32_BITS == 0
        && more.is_some_and(|more| more < ROUNDING);
    STATE.set(Some(if ours {
        State::Claimed
    } else {
        let seen = NotTaken {
            calls: seen.calls + 1,
            size: call.size,
        };
        State::Open { wish, bytes, seen }
    }));
    ours.then_some(wish)
}

/// libdrm's own functions.
#[derive(Clone, Copy)]
struct Libdrm {
    alloc: Alloc,
    free: Free,
}

impl Libdrm {
    /// # Safety
    /// As [`amdgpu_va_range_alloc`].
    unsafe fn answer(
        self,
        device: *mut c_void,
        kind: u32,
        call: Call,
        at: *mut u64,
        handle: *mut *mut c_void,
    ) -> c_int {
        let ask = |c: Call| {
            // SAFETY: the driver's own arguments, but for the address and what goes with it.
            unsafe {
                (self.alloc)(
                    device, kind, c.size, c.align, c.required, at, handle, c.flags,
                )
            }
        };
        let Some(wish) = claim(kind, call) else {
            return ask(call);
        };
        let sent = wish.change(call);
        let mut error = ask(sent);
        let mut freed = 0;
        // SAFETY: libdrm said yes, so it has written both.
        let lies = if error == 0 { unsafe { *at } } else { 0 };
        if error == 0 && !wish.met(lies, call.size) {
            REFUSED.fetch_add(1, Relaxed);
            // SAFETY: the range libdrm has just given, which the driver never sees.
            freed = unsafe { (self.free)(*handle) };
            unsafe {
                *at = 0;
                *handle = std::ptr::null_mut();
            }
            error = -libc::ENOMEM;
        }
        let taken = Taken {
            error,
            at: lies,
            lowered: (sent.align < call.align).then_some(call.align),
        };
        STATE.set(Some(State::Taken(taken, freed)));
        error
    }

    fn look_up(library: &CStr) -> Option<Self> {
        let find = |name: *const c_char| {
            // SAFETY: both strings end in 0; the library stays loaded, since its handle is never closed.
            unsafe {
                let next = libc::dlsym(libc::RTLD_NEXT, name);
                if !next.is_null() {
                    return next;
                }
                // The Vulkan loader opens drivers for themselves alone, so what they bring along is not behind us in the search.
                let loaded = libc::dlopen(library.as_ptr(), libc::RTLD_LAZY | libc::RTLD_NOLOAD);
                if loaded.is_null() {
                    loaded
                } else {
                    libc::dlsym(loaded, name)
                }
            }
        };
        let alloc = find(c"amdgpu_va_range_alloc".as_ptr());
        let free = find(c"amdgpu_va_range_free".as_ptr());
        if alloc.is_null()
            || free.is_null()
            || alloc == amdgpu_va_range_alloc as Alloc as *mut c_void
        {
            return None;
        }
        // SAFETY: libdrm's header gives the two functions these forms.
        Some(unsafe {
            Self {
                alloc: std::mem::transmute::<*mut c_void, Alloc>(alloc),
                free: std::mem::transmute::<*mut c_void, Free>(free),
            }
        })
    }
}

/// Hands a call on to `libdrm`, or fails it: [`say_lost`] says so later.
///
/// # Safety
/// As [`amdgpu_va_range_alloc`].
unsafe fn hand_on(
    libdrm: Option<Libdrm>,
    device: *mut c_void,
    kind: u32,
    call: Call,
    at: *mut u64,
    handle: *mut *mut c_void,
) -> c_int {
    let Some(libdrm) = libdrm else {
        LOST.fetch_add(1, Relaxed);
        return -libc::ENOSYS;
    };
    // SAFETY: the caller's.
    unsafe { libdrm.answer(device, kind, call, at, handle) }
}

/// Only a find is kept: a later call may come after libdrm was loaded.
fn libdrm() -> Option<Libdrm> {
    static FOUND: OnceLock<Libdrm> = OnceLock::new();
    FOUND.get().copied().or_else(|| {
        Libdrm::look_up(c"libdrm_amdgpu.so.1").map(|found| *FOUND.get_or_init(|| found))
    })
}

/// Keeps the linker from leaving the function out: nothing here calls it.
#[used]
static KEPT: Alloc = amdgpu_va_range_alloc;

/// # Safety
/// As libdrm's function of this name.
#[unsafe(no_mangle)]
unsafe extern "C" fn amdgpu_va_range_alloc(
    device: *mut c_void,
    kind: u32,
    size: u64,
    align: u64,
    required: u64,
    at: *mut u64,
    handle: *mut *mut c_void,
    flags: u64,
) -> c_int {
    CALLS.fetch_add(1, Relaxed);
    // SAFETY: the caller's.
    unsafe {
        hand_on(
            libdrm(),
            device,
            kind,
            Call {
                size,
                align,
                required,
                flags,
            },
            at,
            handle,
        )
    }
}

#[cfg(test)]
#[path = "low_addresses_tests.rs"]
mod tests;
