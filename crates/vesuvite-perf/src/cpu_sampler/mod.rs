//! Sampling CPU profiler for our own threads: leaf addresses only, read from perf rings, never by signal.

#[cfg(target_os = "linux")]
mod eh_frame;
#[cfg(target_os = "linux")]
mod guest;
#[cfg(target_os = "linux")]
mod kernel;
#[cfg(target_os = "linux")]
mod modules;
#[cfg(target_os = "linux")]
mod own_memory;
#[cfg(target_os = "linux")]
mod perf_event;
#[cfg(target_os = "linux")]
mod resolver;
#[cfg(target_os = "linux")]
mod ring;
#[cfg(target_os = "linux")]
mod sampler;
#[cfg(target_os = "linux")]
mod symbols;
#[cfg(target_os = "linux")]
mod threads;

use std::io;
use std::time::Duration;

use vesuvite_perf_format::CpuProfileWindow;

pub const DEFAULT_HZ: u32 = 999;
pub const MAX_HZ: u32 = 10_000;
/// A shorter interval would flush more often than new samples arrive.
pub const MIN_FLUSH_INTERVAL: Duration = Duration::from_millis(10);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuSamplerConfig {
    /// Samples per second of on-CPU time, per thread.
    pub hz: u32,
    pub flush_interval: Duration,
}

impl Default for CpuSamplerConfig {
    fn default() -> Self {
        Self {
            hz: DEFAULT_HZ,
            flush_interval: Duration::from_secs(1),
        }
    }
}

impl CpuSamplerConfig {
    fn validate(&self) -> Result<(), CpuSamplerError> {
        if self.hz == 0 || self.hz > MAX_HZ {
            return Err(CpuSamplerError::InvalidRate { hz: self.hz });
        }
        if self.flush_interval < MIN_FLUSH_INTERVAL {
            return Err(CpuSamplerError::InvalidFlushInterval {
                interval: self.flush_interval,
            });
        }
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CpuSamplerError {
    #[error("the CPU sampler needs Linux perf events; this platform has none")]
    Unsupported,
    #[error("CPU sampling rate {hz} Hz is outside 1..={MAX_HZ}")]
    InvalidRate { hz: u32 },
    #[error("CPU sampler flush interval {interval:?} is below {MIN_FLUSH_INTERVAL:?}")]
    InvalidFlushInterval { interval: Duration },
    #[error("perf_event_open failed: {source} (errno {}); {fix}", source.raw_os_error().unwrap_or(0))]
    Open { source: io::Error, fix: String },
    #[error("mapping a perf ring failed: {source} (errno {}); {fix}", source.raw_os_error().unwrap_or(0))]
    MapRing { source: io::Error, fix: String },
    #[error("starting the CPU sampler thread failed: {0}")]
    Thread(io::Error),
    #[error("the CPU sampler cannot list /proc/self/task: {0}")]
    ListThreads(io::Error),
    #[error("the CPU sampler found no thread to sample")]
    NoThreads,
}

/// Cheap startup check: opens and closes one event on the calling thread.
pub fn probe(hz: u32) -> Result<(), CpuSamplerError> {
    CpuSamplerConfig {
        hz,
        ..Default::default()
    }
    .validate()?;
    #[cfg(target_os = "linux")]
    return perf_event::probe(hz).map(drop);
    #[cfg(not(target_os = "linux"))]
    Err(CpuSamplerError::Unsupported)
}

/// A running sampler with its `veprof-cpu` thread; dropping it stops it exactly like [`CpuSampler::stop`].
#[derive(Debug)]
pub struct CpuSampler {
    #[cfg(target_os = "linux")]
    _worker: sampler::Worker,
}

impl CpuSampler {
    /// `clock` returns the capture's timestamp in ns; `sink` runs on the sampler thread for every flush.
    pub fn start(
        cfg: CpuSamplerConfig,
        clock: impl Fn() -> u64 + Send + 'static,
        sink: impl FnMut(CpuProfileWindow) + Send + 'static,
    ) -> Result<CpuSampler, CpuSamplerError> {
        cfg.validate()?;
        #[cfg(target_os = "linux")]
        return Ok(CpuSampler {
            _worker: sampler::Worker::start(cfg, clock, sink)?,
        });
        #[cfg(not(target_os = "linux"))]
        {
            drop((clock, sink));
            Err(CpuSamplerError::Unsupported)
        }
    }

    /// Disables the events, drains every ring, delivers the final window and joins the sampler thread.
    pub fn stop(self) {}
}

/// Names a PE image that the loader mapped by hand; a no-op where no sampler can run.
///
/// # Safety
/// `[base, base + size)` must stay mapped as this image while a sampler runs.
pub unsafe fn register_guest_image(name: &str, base: usize, size: usize) {
    #[cfg(target_os = "linux")]
    guest::register(name, base, size);
    #[cfg(not(target_os = "linux"))]
    let _ = (name, base, size);
}
