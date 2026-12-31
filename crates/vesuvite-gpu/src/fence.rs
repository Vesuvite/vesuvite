//! Fences: a 64-bit value and the events waiting for it.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use crate::object::{self, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 4] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory at the fence's GPU address.
    value: AtomicU64,
    flags: u32,
    /// Events to set once the value reaches theirs (handles as integers).
    waiters: Mutex<Vec<(u64, usize)>>,
    /// Told under `waiters` whenever the value moves, for blocking waits (no event).
    moved: Condvar,
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "win64" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence: made");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        waiters: Mutex::new(Vec::new()),
        moved: Condvar::new(),
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    let _ = crate::os::set_event(event);
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "win64" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}
/// The title's call: the value.
extern "win64" fn completed(this: This) -> u64 {
    let _zone = vesuvite_tracy::zone_fine!("fence: completed value");
    fence(this).value.load(Ordering::Acquire)
}
/// The value, for the layer's own looks.
pub(crate) fn value(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}
extern "win64" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let _zone = vesuvite_tracy::zone!("fence: SetEventOnCompletion");
    let fence = fence(this);
    let waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if fence.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    if event.is_null() {
        drop(waiters);
        // Late submissions (`crate::host::late`) may carry the signal: settling the one holding it sets it.
        if crate::host::late() {
            crate::host::settle_for_fence_value(this as usize, value, (&raw const fence.value) as usize);
        }
        block_until(fence, value);
        return S_OK;
    }
    let mut waiters = waiters;
    waiters.push((value, event as usize));
    #[cfg(feature = "diagnostics")]
    crate::copystat::fence_asked(event as usize);
    S_OK
}

/// How long a blocking wait (no event) goes before it says it still waits; it then waits on.
const BLOCKING_WAIT_REPORT: Duration = Duration::from_secs(2);

/// A null event: blocks the caller until the value reaches `value`, as D3D12 does.
fn block_until(fence: &Fence, value: u64) {
    let _zone = vesuvite_tracy::zone!("fence: blocking wait");
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    let mut reported = false;
    while fence.value.load(Ordering::Acquire) < value {
        let (guard, timed_out) = fence
            .moved
            .wait_timeout(waiters, BLOCKING_WAIT_REPORT)
            .unwrap_or_else(|e| e.into_inner());
        waiters = guard;
        if timed_out.timed_out() && !reported {
            reported = true;
            let now = fence.value.load(Ordering::Acquire);
            tracing::warn!(value, now, "fence: a blocking wait (no event) is still waiting");
        }
    }
}

/// Moves the fence to `value` (only up unless `rewind`) and sets the events that waited for it.
fn advance(this: This, value: u64, rewind: bool) {
    let fence = fence(this);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    let now = if rewind {
        fence.value.store(value, Ordering::Release);
        value
    } else {
        fence.value.fetch_max(value, Ordering::Release).max(value)
    };
    crate::framewaits::reached(this as usize, now);
    waiters.retain(|&(wanted, event)| {
        let reached = wanted <= now;
        if reached {
            set_event(event);
            #[cfg(feature = "diagnostics")]
            crate::copystat::fence_set(event);
        }
        !reached
    });
    drop(waiters);
    fence.moved.notify_all();
}
/// A late completion (host reaps, relayed or held queue signals): the fence only rises.
pub(crate) fn set(this: This, value: u64) {
    advance(this, value, false);
}
/// The title's signal, or a queue's sent in order: the value as given, lower ones included.
pub(crate) extern "win64" fn signal(this: This, value: u64) -> HRESULT {
    advance(this, value, true);
    // A queue may have waited for it: what it held runs now.
    crate::queue::release_held(false, crate::queue::Releaser::Fence);
    S_OK
}

extern "win64" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "win64" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, including console).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;

    fn made(initial: u64) -> This {
        let mut out: This = std::ptr::null();
        assert_eq!(create(std::ptr::null(), initial, 0, &FENCE_IIDS[0], &mut out), S_OK);
        out
    }

    #[test]
    fn a_late_completion_never_takes_the_fence_back() {
        let this = made(0);
        set(this, 9);
        set(this, 4);
        assert_eq!(value(this), 9, "an out-of-order landing keeps the higher value");
        release(this);
    }

    #[test]
    fn a_title_signal_rewinds_the_fence_as_d3d12_does() {
        let this = made(0);
        assert_eq!(signal(this, 9), S_OK);
        assert_eq!(signal(this, 2), S_OK);
        assert_eq!(value(this), 2, "Signal sets the value, lower ones included");
        set(this, 1);
        assert_eq!(value(this), 2);
        set(this, 3);
        assert_eq!(value(this), 3);
        release(this);
    }

    #[test]
    fn a_null_event_blocks_until_the_value_is_reached() {
        let this = made(1);
        assert_eq!(set_event_on_completion(this, 1, std::ptr::null_mut()), S_OK, "reached: at once");
        let addr = this as usize;
        let (tx, rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let hr = set_event_on_completion(addr as This, 5, std::ptr::null_mut());
            tx.send(hr).unwrap();
        });
        assert!(rx.recv_timeout(Duration::from_millis(50)).is_err(), "returned before the value was reached");
        set(this, 4);
        assert!(rx.recv_timeout(Duration::from_millis(50)).is_err(), "returned below the value");
        set(this, 5);
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).expect("the wait never returned"), S_OK);
        waiter.join().unwrap();
        release(this);
    }

    #[test]
    fn a_rewinding_signal_wakes_a_blocking_wait_it_reaches() {
        let this = made(0);
        let addr = this as usize;
        let (tx, rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            tx.send(set_event_on_completion(addr as This, 3, std::ptr::null_mut())).unwrap();
        });
        assert!(rx.recv_timeout(Duration::from_millis(30)).is_err());
        assert_eq!(signal(this, 7), S_OK);
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)).expect("not woken"), S_OK);
        waiter.join().unwrap();
        release(this);
    }
}
