//! Memory at the title's addresses by way L ([`low_addresses`](crate::memory::low_addresses)): some drivers refuse them, or put the buffer elsewhere, but ask our function where their memory shall lie. [`find`] tells once for a device which way it has; everybody goes by that answer.

use vesuvite_gpu_abi::address_map::BUFFER_AREAS;

use super::*;
use crate::memory::address_class::Way;
use crate::memory::low_addresses::{NotTaken, Taken, Wish, counts, wishing};

pub(in crate::memory) type Allocated = Result<vk::DeviceMemory, vk::Result>;

/// What [`find`] makes and gives back, at a title address that nothing takes at the start.
const TRIED_BYTES: u64 = 2 << 20;
pub(in crate::memory) const TRIED: u64 = BUFFER_AREAS.end() - TRIED_BYTES;

/// One range of the title's, and the device that is to give it.
pub(in crate::memory) trait Driver {
    /// The range's buffer and memory, bound. `wish_on_buffer` asks the driver itself for the title's address, if it takes that; `around` is given the memory's bytes and its allocation, which it runs.
    fn make(
        &self,
        wish_on_buffer: bool,
        around: impl FnOnce(u64, &dyn Fn() -> Allocated) -> Allocated,
    ) -> BackendResult<FixedParts>;
    /// Frees what [`Self::make`] made and nobody has seen.
    fn give_back(&self, parts: FixedParts);
}

/// Which way gives this device's memory the title's addresses, by a real try at `at` that leaves nothing. None where no driver of the process ever asked us (`calls` is 0): there is one way then. The normal way comes first, so a driver that gives the address is never wished anything.
pub(in crate::memory) fn find(calls: u64, driver: &impl Driver, at: u64) -> Way {
    if calls == 0 {
        return Way::Normal { tried: false };
    }
    let normal = match driver.make(true, |_, allocate| allocate()) {
        Ok(parts) => {
            let card = parts.card;
            driver.give_back(parts);
            if card == at {
                return Way::Normal { tried: true };
            }
            format!("it lies at {card:#x}")
        }
        Err(error) => error.to_string(),
    };
    match by_way_l(driver, at) {
        Ok(parts) => {
            driver.give_back(parts);
            Way::L
        }
        Err(why) => Way::Neither(format!("the driver does not give the address {at:#x} when asked ({normal}), nor through libdrm (way L): {why}")),
    }
}

/// Memory for the title's `at`, by the device's `way`. The normal way's lies where the driver put it, which the caller compares; any other is at `at` or an error that leaves nothing.
pub(in crate::memory) fn at_title_address(way: &Way, driver: &impl Driver, at: u64) -> BackendResult<FixedParts> {
    let why = match way {
        Way::Normal { .. } => return driver.make(true, |_, allocate| allocate()),
        Way::L => match by_way_l(driver, at) {
            Ok(parts) => return Ok(parts),
            Err(why) => why,
        },
        Way::Neither(why) => why.clone(),
    };
    let error = format!("fixed memory: none at the title's address {at:#x}: {why}");
    let failed = NOT_AT_ADDRESS.hit();
    if should_warn_pow2(failed) {
        tracing::error!(error, failed, "fixed memory: not made (counted; said at each count that doubles)");
    }
    Err(BackendError::Unsupported(error))
}

/// Memory by the wish for `at`, and there; else why not, with nothing left of it.
fn by_way_l(driver: &impl Driver, at: u64) -> Result<FixedParts, String> {
    let (mut answer, mut bytes) = (Err(NotTaken::default()), 0);
    let made = driver.make(false, |size, allocate| {
        let (made, what) = wishing(Wish::At(at), size, allocate);
        (answer, bytes) = (what, size);
        made
    });
    let error = match made {
        Ok(parts) if parts.card == at && answer.is_ok() => return Ok(parts),
        Ok(parts) => {
            let card = parts.card;
            driver.give_back(parts);
            format!("the driver puts the buffer at {card:#x} on the card")
        }
        Err(error) => error.to_string(),
    };
    let libdrm = match answer {
        Ok(Taken { error: 0, at, .. }) => format!("libdrm gave {at:#x}"),
        Ok(Taken { error, at: 0, .. }) => format!("libdrm refused with {error}"),
        Ok(Taken { at, .. }) => format!("libdrm gave {at:#x}, which was refused"),
        Err(seen) => not_taken(seen, bytes),
    };
    Err(format!("{error}; {libdrm}"))
}

/// Why nobody took up a wish for memory of `bytes`.
pub(in crate::memory) fn not_taken(seen: NotTaken, bytes: u64) -> String {
    match seen {
        NotTaken { calls: 0, .. } => format!("the driver did not call our function for this memory of {bytes} bytes (drivers of this process did {} times)", counts().calls),
        NotTaken { calls, size } => format!("the driver called our function {calls} times but asked for no range like this memory's: {bytes} bytes were to be made, {size} were asked for last (RADV_DEBUG=vm adds a gap)"),
    }
}

/// The device's own driver.
pub(in crate::memory) struct OnDevice<'a> {
    pub(super) memory: &'a MemoryManager,
    pub(super) at: u64,
    pub(super) len: u64,
    pub(super) kind: MemoryKind,
    pub(super) pool: MemoryPool,
    /// It goes at once, and so is noted as nobody's.
    pub(super) a_try: bool,
}

impl<'a> OnDevice<'a> {
    /// What [`find`] tries.
    pub(in crate::memory) fn for_the_try(memory: &'a MemoryManager) -> Self {
        Self { memory, at: TRIED, len: TRIED_BYTES, kind: MemoryKind::Card, pool: MemoryPool::Diagnostics, a_try: true }
    }
}

impl Driver for OnDevice<'_> {
    fn make(
        &self,
        wish_on_buffer: bool,
        around: impl FnOnce(u64, &dyn Fn() -> Allocated) -> Allocated,
    ) -> BackendResult<FixedParts> {
        let &Self { memory, at, len, kind, pool, a_try } = self;
        let device = &memory.device;
        let asked = (wish_on_buffer && device.has_capture_replay).then_some(at);
        memory.fixed_parts_with(0, len, kind, pool, asked, |info| {
            around(info.allocation_size, &|| if a_try { device.allocate_for_a_try(info) } else { device.allocate_memory(info, format_args!("fixed memory of pool {pool:?}")) })
        })
    }

    fn give_back(&self, parts: FixedParts) {
        // SAFETY: both just made, and in no table yet.
        unsafe {
            self.memory.device.raw.destroy_buffer(parts.buffer, None);
            self.memory.device.free_memory(parts.memory);
        }
    }
}
