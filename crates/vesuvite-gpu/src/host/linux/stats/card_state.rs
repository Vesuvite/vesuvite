//! What state the card was in while a recording ran: its clocks, temperature and power, and the memory in use by
//! every program. Two recordings whose cards ran at other clocks, or beside other programs, are not alike.
//!
//! Read once a second from NVIDIA's management library on a thread of its own, only while something records. Another
//! maker's card has no such values here, and the recording then holds none.

use std::ffi::{c_int, c_uint, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const EVERY: Duration = Duration::from_secs(1);
const LIBRARY: &std::ffi::CStr = c"libnvidia-ml.so.1";

type Device = *mut c_void;
type Status = c_int;
const OK: Status = 0;
const CLOCK_GRAPHICS: c_uint = 0;
const CLOCK_MEMORY: c_uint = 2;
const SENSOR_CARD: c_uint = 0;

#[repr(C)]
#[derive(Default)]
struct Memory {
    total: u64,
    free: u64,
    used: u64,
}

/// The functions of the library that are used; it stays loaded.
struct Nvml {
    device: Device,
    clock: unsafe extern "C" fn(Device, c_uint, *mut c_uint) -> Status,
    temperature: unsafe extern "C" fn(Device, c_uint, *mut c_uint) -> Status,
    power: unsafe extern "C" fn(Device, *mut c_uint) -> Status,
    memory: unsafe extern "C" fn(Device, *mut Memory) -> Status,
}

/// One reading; `None` where the driver does not tell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CardState {
    clock_mhz: Option<u64>,
    memory_clock_mhz: Option<u64>,
    temperature_c: Option<u64>,
    power_mw: Option<u64>,
    memory_used_mb: Option<u64>,
}

impl Nvml {
    fn open() -> Result<Self, String> {
        // SAFETY: the driver's own library, by its name.
        let library = unsafe { libc::dlopen(LIBRARY.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if library.is_null() {
            return Err(format!("{} is not there", LIBRARY.to_string_lossy()));
        }
        let find = |name: &std::ffi::CStr| {
            // SAFETY: an open library and a terminated name.
            let at = unsafe { libc::dlsym(library, name.as_ptr()) };
            if at.is_null() { Err(format!("{} lacks {}", LIBRARY.to_string_lossy(), name.to_string_lossy())) } else { Ok(at) }
        };
        let ok = |what: &str, status: Status| if status == OK { Ok(()) } else { Err(format!("{what} failed with {status}")) };
        // SAFETY: each function has the signature nvml.h gives it, and its results are ours to write.
        unsafe {
            let init: unsafe extern "C" fn() -> Status = std::mem::transmute(find(c"nvmlInit_v2")?);
            let count: unsafe extern "C" fn(*mut c_uint) -> Status = std::mem::transmute(find(c"nvmlDeviceGetCount_v2")?);
            let by_index: unsafe extern "C" fn(c_uint, *mut Device) -> Status = std::mem::transmute(find(c"nvmlDeviceGetHandleByIndex_v2")?);
            ok("nvmlInit", init())?;
            let mut cards = 0;
            ok("nvmlDeviceGetCount", count(&mut cards))?;
            if cards != 1 {
                return Err(format!("{cards} NVIDIA cards: which one runs the title is not known here"));
            }
            let mut device = std::ptr::null_mut();
            ok("nvmlDeviceGetHandleByIndex", by_index(0, &mut device))?;
            Ok(Self {
                device,
                clock: std::mem::transmute::<*mut c_void, _>(find(c"nvmlDeviceGetClockInfo")?),
                temperature: std::mem::transmute::<*mut c_void, _>(find(c"nvmlDeviceGetTemperature")?),
                power: std::mem::transmute::<*mut c_void, _>(find(c"nvmlDeviceGetPowerUsage")?),
                memory: std::mem::transmute::<*mut c_void, _>(find(c"nvmlDeviceGetMemoryInfo")?),
            })
        }
    }

    fn read(&self) -> CardState {
        let number = |get: &dyn Fn(*mut c_uint) -> Status| {
            let mut value = 0;
            (get(&mut value) == OK).then_some(u64::from(value))
        };
        let mut memory = Memory::default();
        // SAFETY: the library's functions with its own device; each writes the one value it is given.
        unsafe {
            CardState {
                clock_mhz: number(&|v| (self.clock)(self.device, CLOCK_GRAPHICS, v)),
                memory_clock_mhz: number(&|v| (self.clock)(self.device, CLOCK_MEMORY, v)),
                temperature_c: number(&|v| (self.temperature)(self.device, SENSOR_CARD, v)),
                power_mw: number(&|v| (self.power)(self.device, v)),
                memory_used_mb: ((self.memory)(self.device, &mut memory) == OK).then_some(memory.used >> 20),
            }
        }
    }
}

/// Puts a reading into the capture's gauges.
fn publish(state: &CardState) {
    let registry = vesuvite_perf_format::registry();
    for (name, unit, value) in [
        ("card.clock", "MHz", state.clock_mhz),
        ("card.memory_clock", "MHz", state.memory_clock_mhz),
        ("card.temperature", "C", state.temperature_c),
        ("card.power", "mW", state.power_mw),
        ("card.memory_used", "MB", state.memory_used_mb),
    ] {
        if let Some(value) = value {
            registry.gauge_with_unit(name, &[], unit).set(value);
        }
    }
}

/// Reads for a recording's length. The gauges then go back to 0, "no reading": the next recording must not begin
/// with this one's values.
fn while_recording(recording: impl Fn() -> bool, read: impl Fn() -> CardState, every: Duration) {
    while recording() {
        publish(&read());
        std::thread::sleep(every);
    }
    let none = Some(0);
    publish(&CardState { clock_mhz: none, memory_clock_mhz: none, temperature_c: none, power_mw: none, memory_used_mb: none });
}

static RUNNING: AtomicBool = AtomicBool::new(false);

/// Called once a second by a recording present: starts the thread if none runs.
pub(super) fn wanted() {
    if RUNNING.swap(true, Ordering::AcqRel) {
        return;
    }
    let started = std::thread::Builder::new().name("vesuvite-card-state".into()).spawn(|| {
        match Nvml::open() {
            Ok(nvml) => {
                while_recording(vesuvite_perf_format::is_recording, || nvml.read(), EVERY);
                RUNNING.store(false, Ordering::Release);
            }
            // Left running: it is said once and not tried again.
            Err(why) => tracing::warn!("recording: no card clocks, temperature or memory of other programs: {why}"),
        }
    });
    if let Err(e) = started {
        tracing::warn!("recording: no thread to read the card's state: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reading_stays_in_the_captures_gauges_until_the_recording_ends() {
        publish(&CardState { clock_mhz: Some(2_745), temperature_c: Some(61), ..CardState::default() });
        let registry = vesuvite_perf_format::registry();
        assert_eq!(registry.gauge_with_unit("card.clock", &[], "MHz").get(), 2_745);
        assert_eq!(registry.gauge_with_unit("card.temperature", &[], "C").get(), 61);
        publish(&CardState { temperature_c: Some(62), ..CardState::default() });
        assert_eq!(registry.gauge_with_unit("card.clock", &[], "MHz").get(), 2_745, "the last value known stays");

        let left = std::cell::Cell::new(2);
        let read = || CardState { clock_mhz: Some(2_100), memory_used_mb: Some(9_000), ..CardState::default() };
        let recording = || {
            if left.get() == 1 {
                assert_eq!(registry.gauge_with_unit("card.memory_used", &[], "MB").get(), 9_000);
            }
            left.replace(left.get() - 1) > 0
        };
        while_recording(recording, read, Duration::ZERO);
        for (name, unit) in [("card.clock", "MHz"), ("card.temperature", "C"), ("card.memory_used", "MB")] {
            assert_eq!(registry.gauge_with_unit(name, &[], unit).get(), 0, "{name} after the recording");
        }
    }

    #[test]
    fn the_driver_here_answers_or_says_why_not() {
        match Nvml::open() {
            Ok(nvml) => {
                let state = nvml.read();
                assert!(state.temperature_c.is_some_and(|t| (1..130).contains(&t)), "{state:?}");
                assert!(state.memory_used_mb.is_some_and(|m| m > 0), "{state:?}");
            }
            Err(why) => assert!(!why.is_empty()),
        }
    }
}
