//! One CPU-clock perf event with its mapped ring, attached to one thread of this process.

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

use super::CpuSamplerError;
use super::ring::{Record, RingData};

const PERF_TYPE_SOFTWARE: u32 = 1;
const PERF_COUNT_SW_CPU_CLOCK: u64 = 0;
const SAMPLE_IP: u64 = 1 << 0;
const SAMPLE_TID: u64 = 1 << 1;
const FLAG_DISABLED: u64 = 1 << 0;
const FLAG_EXCLUDE_KERNEL: u64 = 1 << 5;
const FLAG_COMM: u64 = 1 << 9;
const FLAG_FREQ: u64 = 1 << 10;
const OPEN_FD_CLOEXEC: libc::c_ulong = 1 << 3;
const IOC_ENABLE: libc::Ioctl = 0x2400;
const IOC_DISABLE: libc::Ioctl = 0x2401;
const DATA_HEAD_OFFSET: usize = 1024;
const DATA_TAIL_OFFSET: usize = 1032;
/// `PERF_FORMAT_LOST`, new in Linux 6.0; older kernels refuse it with EINVAL.
const READ_LOST: u64 = 1 << 4;
const RING_BYTES: usize = 64 * 1024;

/// How every thread's event is opened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EventSettings {
    pub hz: u32,
    /// Off when the kernel refuses them for lack of permission.
    pub kernel_samples: bool,
    /// Off before Linux 6.0; then losses are only known from the ring's own LOST records.
    pub lost_counter: bool,
    /// A power of two, at least one page.
    pub ring_bytes: usize,
}

/// `struct perf_event_attr` up to `PERF_ATTR_SIZE_VER0`, which every kernel accepts.
#[repr(C)]
struct PerfEventAttr {
    kind: u32,
    size: u32,
    config: u64,
    sample_freq: u64,
    sample_type: u64,
    read_format: u64,
    flags: u64,
    /// Zero makes the kernel wake pollers when the ring is half full.
    wakeup_events: u32,
    breakpoint_type: u32,
    config1: u64,
}

const _: () = assert!(size_of::<PerfEventAttr>() == 64);

pub(super) struct ThreadEvent {
    fd: OwnedFd,
    ring: Ring,
    losses: Losses,
}

/// The one source of truth for lost records, so that none is counted twice.
enum Losses {
    /// The kernel's running total for this event, as far as it was already reported.
    Counter { reported: u64 },
    /// LOST records since the last report; a loss that no later record follows stays unknown.
    Records { unreported: u64 },
}

impl ThreadEvent {
    /// Opens and starts sampling `tid`; 0 is the calling thread.
    pub(super) fn open(tid: u32, settings: EventSettings) -> Result<Self, CpuSamplerError> {
        let mut flags = FLAG_DISABLED | FLAG_COMM | FLAG_FREQ;
        if !settings.kernel_samples {
            flags |= FLAG_EXCLUDE_KERNEL;
        }
        let attr = PerfEventAttr {
            kind: PERF_TYPE_SOFTWARE,
            size: size_of::<PerfEventAttr>() as u32,
            config: PERF_COUNT_SW_CPU_CLOCK,
            sample_freq: u64::from(settings.hz),
            sample_type: SAMPLE_IP | SAMPLE_TID,
            read_format: if settings.lost_counter { READ_LOST } else { 0 },
            flags,
            wakeup_events: 0,
            breakpoint_type: 0,
            config1: 0,
        };
        // SAFETY: `attr` is a valid VER0 attribute block that outlives the call.
        let fd = unsafe {
            libc::syscall(
                libc::SYS_perf_event_open,
                &attr,
                tid as libc::pid_t,
                -1 as libc::c_int,
                -1 as libc::c_int,
                OPEN_FD_CLOEXEC,
            )
        };
        if fd < 0 {
            let source = io::Error::last_os_error();
            let fix = open_fix(&source, settings.hz);
            return Err(CpuSamplerError::Open { source, fix });
        }
        // SAFETY: the syscall just returned this descriptor and nothing else owns it.
        let fd = unsafe { OwnedFd::from_raw_fd(fd as RawFd) };
        let ring =
            Ring::map(&fd, settings.ring_bytes).map_err(|source| CpuSamplerError::MapRing {
                source,
                fix: "raise `kernel.perf_event_mlock_kb` or the locked-memory limit (`ulimit -l`)"
                    .into(),
            })?;
        let losses = if settings.lost_counter {
            Losses::Counter { reported: 0 }
        } else {
            Losses::Records { unreported: 0 }
        };
        let event = Self { fd, ring, losses };
        event
            .control(IOC_ENABLE)
            .map_err(|source| CpuSamplerError::Open {
                source,
                fix: "the event opened but could not be enabled".into(),
            })?;
        Ok(event)
    }

    pub(super) fn disable(&self) -> io::Result<()> {
        self.control(IOC_DISABLE)
    }

    /// Hands out every record written so far; `Err` means the ring held an undecodable record.
    pub(super) fn drain(&mut self, mut emit: impl FnMut(Record)) -> Result<(), u64> {
        let Self { ring, losses, .. } = self;
        ring.drain(|record| match (record, &mut *losses) {
            (Record::Lost { count }, Losses::Records { unreported }) => *unreported += count,
            (Record::Lost { .. }, Losses::Counter { .. }) => {}
            (record, _) => emit(record),
        })
    }

    /// Records lost to a full ring since the previous call.
    pub(super) fn take_lost(&mut self) -> io::Result<u64> {
        match &mut self.losses {
            Losses::Records { unreported } => Ok(std::mem::take(unreported)),
            Losses::Counter { reported } => {
                let total = read_lost_total(&self.fd)?;
                Ok(total.saturating_sub(std::mem::replace(reported, total)))
            }
        }
    }

    fn control(&self, request: libc::Ioctl) -> io::Result<()> {
        // SAFETY: enable and disable take no pointer argument.
        match unsafe { libc::ioctl(self.fd.as_raw_fd(), request, 0) } {
            0 => Ok(()),
            _ => Err(io::Error::last_os_error()),
        }
    }
}

fn read_lost_total(fd: &OwnedFd) -> io::Result<u64> {
    // The layout for `READ_LOST` alone: the event's value, then its lost records.
    let mut values = [0u64; 2];
    // SAFETY: the kernel writes at most the passed length into `values`.
    let read = unsafe {
        libc::read(
            fd.as_raw_fd(),
            values.as_mut_ptr().cast(),
            size_of_val(&values),
        )
    };
    match usize::try_from(read) {
        Err(_) => Err(io::Error::last_os_error()),
        Ok(read) if read == size_of_val(&values) => Ok(values[1]),
        Ok(read) => Err(io::Error::other(format!(
            "a perf event read gave {read} bytes"
        ))),
    }
}

impl AsRawFd for ThreadEvent {
    fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }
}

struct Ring {
    control: NonNull<u8>,
    map_bytes: usize,
    data: RingData,
}

impl Ring {
    fn map(fd: &OwnedFd, data_bytes: usize) -> io::Result<Self> {
        // SAFETY: sysconf has no preconditions.
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
            .map_err(|_| io::Error::last_os_error())?;
        let map_bytes = page + data_bytes;
        // SAFETY: a fresh shared mapping at an address the kernel picks.
        let map = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if map == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let control = NonNull::new(map.cast::<u8>())
            .ok_or_else(|| io::Error::other("the perf ring was mapped at address zero"))?;
        // SAFETY: the data area follows the control page inside the mapping that `Ring` owns.
        let data = unsafe { RingData::new(control.add(page).cast(), data_bytes) };
        Ok(Self {
            control,
            map_bytes,
            data,
        })
    }

    fn position(&self, offset: usize) -> &AtomicU64 {
        // SAFETY: both offsets name aligned u64 fields of the mapped control page.
        unsafe { AtomicU64::from_ptr(self.control.add(offset).cast().as_ptr()) }
    }

    fn drain(&mut self, emit: impl FnMut(Record)) -> Result<(), u64> {
        let tail = self.position(DATA_TAIL_OFFSET).load(Ordering::Relaxed);
        let head = self.position(DATA_HEAD_OFFSET).load(Ordering::Acquire);
        if head == tail {
            return Ok(());
        }
        let result = self.data.decode(tail, head, emit);
        self.position(DATA_TAIL_OFFSET)
            .store(head, Ordering::Release);
        result
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        // SAFETY: the mapping came from `map` and no reference into it outlives `self`.
        unsafe { libc::munmap(self.control.as_ptr().cast(), self.map_bytes) };
    }
}

/// Opens and closes one event on the calling thread and reports the settings this kernel accepts.
pub(super) fn probe(hz: u32) -> Result<EventSettings, CpuSamplerError> {
    let wanted = EventSettings {
        hz,
        kernel_samples: true,
        lost_counter: true,
        ring_bytes: RING_BYTES,
    };
    negotiate(wanted, |settings| ThreadEvent::open(0, settings).map(drop))
}

/// Gives up one optional setting per refusal, in whatever order the kernel checks them.
fn negotiate(
    mut settings: EventSettings,
    mut open: impl FnMut(EventSettings) -> Result<(), CpuSamplerError>,
) -> Result<EventSettings, CpuSamplerError> {
    loop {
        let error = match open(settings) {
            Ok(()) => return Ok(settings),
            Err(error) => error,
        };
        let CpuSamplerError::Open { source, .. } = &error else {
            return Err(error);
        };
        match source.raw_os_error() {
            Some(libc::EACCES) if settings.kernel_samples => settings.kernel_samples = false,
            Some(libc::EINVAL) if settings.lost_counter => settings.lost_counter = false,
            _ => return Err(error),
        }
    }
}

fn open_fix(error: &io::Error, hz: u32) -> String {
    let sysctl = |name: &str| {
        std::fs::read_to_string(format!("/proc/sys/kernel/{name}"))
            .map_or_else(|e| format!("unreadable: {e}"), |v| v.trim().to_owned())
    };
    match error.raw_os_error() {
        Some(libc::EACCES | libc::EPERM) => format!(
            "run `sudo sysctl kernel.perf_event_paranoid=1` (now {}), and in a container also allow \
             perf_event_open in its seccomp profile",
            sysctl("perf_event_paranoid")
        ),
        Some(libc::ENOSYS) => "the kernel lacks CONFIG_PERF_EVENTS, or a seccomp profile hides \
                               perf_event_open"
            .into(),
        Some(libc::EINVAL) => format!(
            "{hz} Hz must not exceed `kernel.perf_event_max_sample_rate` (now {})",
            sysctl("perf_event_max_sample_rate")
        ),
        Some(libc::EMFILE | libc::ENFILE) => {
            "every sampled thread needs one file descriptor; raise the limit (`ulimit -n`)".into()
        }
        _ => "see the errno in perf_event_open(2)".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SETTINGS: EventSettings = EventSettings {
        hz: 999,
        kernel_samples: false,
        lost_counter: false,
        ring_bytes: RING_BYTES,
    };

    /// A kernel that refuses kernel samples, the lost counter, or any event faster than `max_hz`.
    fn negotiate_with(
        allows_kernel: bool,
        knows_lost: bool,
        max_hz: u32,
        permission_first: bool,
    ) -> Result<(bool, bool), Option<i32>> {
        let wanted = EventSettings {
            kernel_samples: true,
            lost_counter: true,
            ..SETTINGS
        };
        let refuse = |errno| {
            Err(CpuSamplerError::Open {
                source: io::Error::from_raw_os_error(errno),
                fix: String::new(),
            })
        };
        negotiate(wanted, |tried| {
            let denied = tried.kernel_samples && !allows_kernel;
            let invalid = (tried.lost_counter && !knows_lost) || tried.hz > max_hz;
            match (denied, invalid) {
                (true, invalid) if permission_first || !invalid => refuse(libc::EACCES),
                (_, true) => refuse(libc::EINVAL),
                _ => Ok(()),
            }
        })
        .map(|settings| (settings.kernel_samples, settings.lost_counter))
        .map_err(|error| match error {
            CpuSamplerError::Open { source, .. } => source.raw_os_error(),
            _ => None,
        })
    }

    #[test]
    fn both_optional_settings_can_be_refused_in_any_order() {
        for order in [false, true] {
            assert_eq!(negotiate_with(true, true, 999, order), Ok((true, true)));
            assert_eq!(negotiate_with(false, true, 999, order), Ok((false, true)));
            assert_eq!(negotiate_with(true, false, 999, order), Ok((true, false)));
            assert_eq!(negotiate_with(false, false, 999, order), Ok((false, false)));
            for (kernel, lost) in [(true, true), (false, false)] {
                let refused = negotiate_with(kernel, lost, 100, order);
                assert_eq!(refused, Err(Some(libc::EINVAL)));
            }
        }
    }

    #[test]
    fn a_refused_open_names_the_errno_and_the_fix() {
        for (errno, words) in [
            (libc::EACCES, "perf_event_paranoid"),
            (libc::EPERM, "seccomp"),
            (libc::ENOSYS, "CONFIG_PERF_EVENTS"),
            (libc::EINVAL, "perf_event_max_sample_rate"),
            (libc::EMFILE, "ulimit -n"),
        ] {
            let source = io::Error::from_raw_os_error(errno);
            let fix = open_fix(&source, 999);
            let message = CpuSamplerError::Open { source, fix }.to_string();
            assert!(message.contains(words), "{message}");
            assert!(message.contains(&format!("errno {errno}")), "{message}");
        }
    }

    #[test]
    fn an_exited_thread_cannot_be_opened() {
        let tid = std::thread::spawn(|| unsafe { libc::gettid() } as u32)
            .join()
            .unwrap();
        let Err(CpuSamplerError::Open { source, .. }) = ThreadEvent::open(tid, SETTINGS) else {
            panic!("tid {tid} is gone but was opened");
        };
        assert_eq!(source.raw_os_error(), Some(libc::ESRCH));
    }

    #[test]
    fn a_thread_exit_hangs_up_its_event_before_the_tid_can_be_reused() {
        let (tid_out, tid_in) = std::sync::mpsc::channel();
        let (exit, may_exit) = std::sync::mpsc::channel::<()>();
        let thread = std::thread::spawn(move || {
            tid_out.send(unsafe { libc::gettid() } as u32).unwrap();
            let _ = may_exit.recv();
        });
        let event = ThreadEvent::open(tid_in.recv().unwrap(), SETTINGS).unwrap();
        let poll = |timeout| {
            let mut polled = libc::pollfd {
                fd: event.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            unsafe { libc::poll(&mut polled, 1, timeout) };
            polled.revents
        };
        assert_eq!(poll(0) & libc::POLLHUP, 0);
        drop(exit);
        thread.join().unwrap();
        assert_ne!(poll(5000) & libc::POLLHUP, 0);
    }
}
