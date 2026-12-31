//! The `veprof-cpu` thread: waits, drains, and flushes one window per interval.

use std::collections::HashMap;
use std::io::{self, PipeReader, PipeWriter, Write};
use std::os::fd::AsRawFd;
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use vesuvite_perf_format::{CpuProfileRow, CpuProfileWindow};

use super::perf_event;
use super::resolver::Resolver;
use super::threads::{RawWindow, Threads};
use super::{CpuSamplerConfig, CpuSamplerError};

const THREAD_NAME: &str = "veprof-cpu";
/// How often new threads are looked for and every ring is emptied.
const SCAN_INTERVAL: Duration = Duration::from_millis(50);

#[derive(Debug)]
pub(super) struct Worker {
    stop: PipeWriter,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    pub(super) fn start(
        cfg: CpuSamplerConfig,
        clock: impl Fn() -> u64 + Send + 'static,
        sink: impl FnMut(CpuProfileWindow) + Send + 'static,
    ) -> Result<Self, CpuSamplerError> {
        let settings = perf_event::probe(cfg.hz)?;
        if !settings.lost_counter {
            tracing::warn!(
                "this kernel has no PERF_FORMAT_LOST (Linux 6.0); the lost sample count may be too low"
            );
        }
        if !settings.kernel_samples {
            tracing::warn!(
                "kernel CPU samples are refused; kernel time will be missing. Run `sudo sysctl kernel.perf_event_paranoid=1`"
            );
        }
        let (stopped, stop) = io::pipe().map_err(CpuSamplerError::Thread)?;
        let (attached, first_scan) = mpsc::sync_channel(1);
        let thread = std::thread::Builder::new()
            .name(THREAD_NAME.into())
            .spawn(move || {
                // SAFETY: gettid has no preconditions.
                let own_tid = unsafe { libc::gettid() } as u32;
                let mut threads = Threads::new(own_tid, settings);
                let outcome = threads.attach_first();
                let running = outcome.is_ok();
                // `start` waits for this answer; without a sampled thread there is nothing to run.
                if attached.send(outcome).is_err() || !running {
                    return;
                }
                Loop {
                    threads,
                    resolver: Resolver::default(),
                    last_drain: Instant::now(),
                    window_start: clock(),
                    sample_period_ns: 1_000_000_000 / u64::from(cfg.hz),
                    clock,
                    sink,
                }
                .run(cfg.flush_interval, &stopped);
            })
            .map_err(CpuSamplerError::Thread)?;
        let worker = Self {
            stop,
            thread: Some(thread),
        };
        let died = |_| CpuSamplerError::Thread(io::Error::other("it ended before its first scan"));
        first_scan.recv().map_err(died)??;
        Ok(worker)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // The write only fails if the thread already ended, which `join` reports.
        let _ = self.stop.write_all(&[1]);
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::error!("the cpu sampler thread panicked; its last window is lost");
        }
    }
}

struct Loop<C, S> {
    threads: Threads,
    resolver: Resolver,
    last_drain: Instant,
    window_start: u64,
    sample_period_ns: u64,
    clock: C,
    sink: S,
}

impl<C: Fn() -> u64, S: FnMut(CpuProfileWindow)> Loop<C, S> {
    fn run(mut self, flush_interval: Duration, stopped: &PipeReader) {
        let mut next_scan = Instant::now() + SCAN_INTERVAL;
        let mut next_flush = Instant::now() + flush_interval;
        loop {
            match self.wait(stopped, next_scan.min(next_flush)) {
                Ok(true) => {}
                Ok(false) => break,
                Err(error) => {
                    tracing::error!(%error, "cpu sampler cannot poll its events; sampling ends here");
                    break;
                }
            }
            if Instant::now() >= next_scan {
                self.threads.rescan();
                self.drain();
                next_scan = Instant::now() + SCAN_INTERVAL;
            }
            if Instant::now() >= next_flush {
                next_flush = Instant::now() + flush_interval;
                self.flush();
            }
        }
        self.threads.disable_all();
        self.flush();
    }

    /// Sleeps until `deadline`, a half-full ring or a thread exit; `false` means stop.
    fn wait(&mut self, stopped: &PipeReader, deadline: Instant) -> io::Result<bool> {
        let (tids, fds): (Vec<_>, Vec<_>) = self.threads.descriptors().unzip();
        let mut polled: Vec<libc::pollfd> = std::iter::once(stopped.as_raw_fd())
            .chain(fds)
            .map(|fd| libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            })
            .collect();
        let left = deadline.saturating_duration_since(Instant::now());
        let timeout = left.as_micros().div_ceil(1000) as libc::c_int;
        // SAFETY: `polled` is a live array of exactly the length passed.
        let ready = unsafe { libc::poll(polled.as_mut_ptr(), polled.len() as _, timeout) };
        if ready < 0 {
            let error = io::Error::last_os_error();
            return match error.kind() {
                io::ErrorKind::Interrupted => Ok(true),
                _ => Err(error),
            };
        }
        if polled[0].revents != 0 {
            return Ok(false);
        }
        let mut half_full = false;
        for (&tid, event) in tids.iter().zip(&polled[1..]) {
            if event.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL) != 0 {
                self.threads.retire(tid);
            } else {
                half_full |= event.revents != 0;
            }
        }
        if half_full {
            self.drain();
        }
        Ok(true)
    }

    fn drain(&mut self) {
        self.threads.drain();
        self.last_drain = Instant::now();
    }

    fn flush(&mut self) {
        self.drain();
        let end = (self.clock)();
        let raw = self.threads.take_window();
        let window = CpuProfileWindow {
            start_ns: std::mem::replace(&mut self.window_start, end),
            end_ns: end,
            sample_period_ns: self.sample_period_ns,
            lost_samples: raw.lost_samples,
            threads_sampled: raw.threads_sampled,
            threads_unavailable: raw.threads_unavailable,
            rows: self.rows(&raw),
        };
        (self.sink)(window);
    }

    fn rows(&mut self, raw: &RawWindow) -> Vec<CpuProfileRow> {
        self.resolver.begin_window();
        let mut by_function: HashMap<(u32, u32), u64> = HashMap::new();
        for (&(thread, address), samples) in &raw.counts {
            let function = self.resolver.id_of(address);
            *by_function.entry((thread, function)).or_default() += samples;
            // Loading a module's symbols takes long enough for a fast ring to fill up.
            if self.last_drain.elapsed() > SCAN_INTERVAL {
                self.drain();
            }
        }
        let mut rows: Vec<CpuProfileRow> = by_function
            .into_iter()
            .map(|((thread, function), samples)| {
                let thread = &raw.threads[&thread];
                let function = self.resolver.function(function);
                CpuProfileRow {
                    thread: thread.name.clone(),
                    tid: thread.tid,
                    module: function.module.to_string(),
                    symbol: function.symbol.clone(),
                    function_offset: function.offset,
                    samples,
                }
            })
            .collect();
        rows.sort_unstable_by(|a, b| {
            let key = |r: &CpuProfileRow| (std::cmp::Reverse(r.samples), r.tid, r.function_offset);
            key(a).cmp(&key(b)).then_with(|| a.symbol.cmp(&b.symbol))
        });
        rows
    }
}
