//! Device capabilities a test injects into this thread's compiler selection; with none injected the production path decides.

use std::cell::Cell;
use std::marker::PhantomData;

use vesuvite_gpu_abi::DeviceCapabilities;

use super::{ActiveConfig, config_for};

thread_local! {
    static INJECTED: Cell<Option<ActiveConfig>> = const { Cell::new(None) };
}

/// Restores what the thread had injected before; pinned to its thread.
#[must_use]
pub(crate) struct TestDevice {
    previous: Option<ActiveConfig>,
    _thread: PhantomData<*const ()>,
}

impl Drop for TestDevice {
    fn drop(&mut self) {
        INJECTED.set(self.previous);
    }
}

/// Selects the compiler on this thread by the production rule over `caps`, as a device with them would.
pub(crate) fn with_test_device(caps: &DeviceCapabilities) -> TestDevice {
    TestDevice { previous: INJECTED.replace(Some(config_for(Some(caps)))), _thread: PhantomData }
}

pub(super) fn injected() -> Option<ActiveConfig> {
    INJECTED.get()
}
