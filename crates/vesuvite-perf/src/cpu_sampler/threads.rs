//! The set of sampled threads: discovers them, drains their rings and counts leaf addresses.

use std::collections::{HashMap, HashSet};
use std::io;
use std::os::fd::{AsRawFd, RawFd};
use std::time::{Duration, Instant};

use super::CpuSamplerError;
use super::perf_event::{EventSettings, ThreadEvent};
use super::ring::Record;

const WARN_INTERVAL: Duration = Duration::from_secs(10);

/// One thread's lifetime; a reused tid gets a new key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ThreadIdentity {
    pub tid: u32,
    pub name: String,
}

struct SampledThread {
    key: u32,
    identity: ThreadIdentity,
    event: ThreadEvent,
}

/// What the rings held since the previous `take_window`.
#[derive(Default)]
pub(super) struct RawWindow {
    /// Samples per (thread key, instruction address).
    pub counts: HashMap<(u32, u64), u64>,
    pub threads: HashMap<u32, ThreadIdentity>,
    pub lost_samples: u64,
    pub threads_sampled: u32,
    pub threads_unavailable: u32,
}

pub(super) struct Threads {
    own_tid: u32,
    settings: EventSettings,
    next_key: u32,
    live: HashMap<u32, SampledThread>,
    /// Threads that ended inside the current window.
    ended: HashMap<u32, ThreadIdentity>,
    /// Tids whose event did not open; each is retried once per window.
    refused: HashSet<u32>,
    pending: Pending,
    open_warning: WarnLimit,
}

#[derive(Default)]
struct Pending {
    counts: HashMap<(u32, u64), u64>,
    lost: u64,
    /// Threads whose loss count could not be read.
    unread_losses: u64,
    /// Samples that named another thread than the ring's owner; also part of `lost`.
    foreign: u64,
    throttled: u64,
    undecodable: u64,
}

impl Threads {
    pub(super) fn new(own_tid: u32, settings: EventSettings) -> Self {
        Self {
            own_tid,
            settings,
            next_key: 0,
            live: HashMap::new(),
            ended: HashMap::new(),
            refused: HashSet::new(),
            pending: Pending::default(),
            open_warning: WarnLimit::default(),
        }
    }

    pub(super) fn descriptors(&self) -> impl Iterator<Item = (u32, RawFd)> {
        self.live
            .iter()
            .map(|(&tid, thread)| (tid, thread.event.as_raw_fd()))
    }

    /// The first scan; an error when it leaves no thread sampled.
    pub(super) fn attach_first(&mut self) -> Result<(), CpuSamplerError> {
        let mut refusal = None;
        for tid in list_tids().map_err(CpuSamplerError::ListThreads)? {
            if tid != self.own_tid
                && let Err(error) = self.attach(tid)
            {
                refusal = Some(error);
            }
        }
        match refusal {
            Some(error) if self.live.is_empty() => Err(error),
            _ if self.live.is_empty() => Err(CpuSamplerError::NoThreads),
            _ => Ok(()),
        }
    }

    /// Opens events for new threads and retires those that left `/proc/self/task`.
    pub(super) fn rescan(&mut self) {
        let listed = match list_tids() {
            Ok(listed) => listed,
            Err(error) => {
                if let Some(suppressed) = self.open_warning.permit() {
                    tracing::warn!(%error, suppressed, "cpu sampler cannot list /proc/self/task; new threads are missed");
                }
                return;
            }
        };
        let gone: Vec<u32> = self
            .live
            .keys()
            .copied()
            .filter(|tid| !listed.contains(tid))
            .collect();
        for tid in gone {
            self.retire(tid);
        }
        for tid in listed {
            if tid != self.own_tid && !self.live.contains_key(&tid) && !self.refused.contains(&tid)
            {
                // `attach` has counted and logged a refusal.
                let _ = self.attach(tid);
            }
        }
    }

    fn attach(&mut self, tid: u32) -> Result<(), CpuSamplerError> {
        match ThreadEvent::open(tid, self.settings) {
            Ok(event) => {
                let key = self.next_key;
                self.next_key += 1;
                let name = read_comm(tid).unwrap_or_else(|| format!("tid-{tid}"));
                let identity = ThreadIdentity { tid, name };
                self.live.insert(
                    tid,
                    SampledThread {
                        key,
                        identity,
                        event,
                    },
                );
                Ok(())
            }
            Err(CpuSamplerError::Open { source, .. })
                if source.raw_os_error() == Some(libc::ESRCH) =>
            {
                Ok(())
            }
            Err(error) => {
                self.refused.insert(tid);
                if let Some(suppressed) = self.open_warning.permit() {
                    tracing::warn!(tid, %error, suppressed, "cpu sampler cannot sample a thread; its CPU time is missing");
                }
                Err(error)
            }
        }
    }

    /// Drains and closes the event of a thread that exited.
    pub(super) fn retire(&mut self, tid: u32) {
        if let Some(mut thread) = self.live.remove(&tid) {
            self.pending.drain(&mut thread);
            self.pending.collect_lost(&mut thread);
            self.ended.insert(thread.key, thread.identity);
        }
    }

    pub(super) fn drain(&mut self) {
        for thread in self.live.values_mut() {
            self.pending.drain(thread);
        }
    }

    pub(super) fn disable_all(&self) {
        for thread in self.live.values() {
            if let Err(error) = thread.event.disable() {
                tracing::warn!(tid = thread.identity.tid, %error, "cpu sampler cannot disable a perf event");
            }
        }
    }

    pub(super) fn take_window(&mut self) -> RawWindow {
        for thread in self.live.values_mut() {
            self.pending.collect_lost(thread);
        }
        let pending = std::mem::take(&mut self.pending);
        if pending.lost > 0 {
            tracing::warn!(
                samples = pending.lost,
                "cpu sampler lost samples; CPU time is undercounted by that many"
            );
        }
        if pending.unread_losses > 0 {
            tracing::warn!(
                threads = pending.unread_losses,
                "cpu sampler cannot read some loss counters; lost samples may be undercounted"
            );
        }
        if pending.foreign > 0 {
            tracing::warn!(
                samples = pending.foreign,
                "cpu sampler dropped samples that named another thread than their ring's"
            );
        }
        if pending.throttled > 0 {
            tracing::warn!(
                events = pending.throttled,
                "the kernel throttled cpu sampling; CPU time is undercounted"
            );
        }
        if pending.undecodable > 0 {
            tracing::warn!(
                rings = pending.undecodable,
                "cpu sampler skipped undecodable perf records"
            );
        }
        let sampled: HashSet<u32> = pending.counts.keys().map(|&(key, _)| key).collect();
        let threads_sampled = (self.live.len() + self.ended.len()) as u32;
        let mut threads = std::mem::take(&mut self.ended);
        for thread in self.live.values_mut() {
            if sampled.contains(&thread.key) {
                if let Some(name) = read_comm(thread.identity.tid) {
                    thread.identity.name = name;
                }
                threads.insert(thread.key, thread.identity.clone());
            }
        }
        let threads_unavailable = self.refused.len() as u32;
        self.refused.clear();
        RawWindow {
            counts: pending.counts,
            threads,
            lost_samples: pending.lost,
            threads_sampled,
            threads_unavailable,
        }
    }
}

impl Pending {
    fn drain(&mut self, thread: &mut SampledThread) {
        let SampledThread {
            key,
            identity,
            event,
        } = thread;
        let decoded = event.drain(|record| match record {
            Record::Sample { ip, tid } if tid == identity.tid => {
                *self.counts.entry((*key, ip)).or_default() += 1;
            }
            Record::Sample { .. } => {
                self.foreign += 1;
                self.lost += 1;
            }
            // `ThreadEvent` keeps the loss count itself.
            Record::Lost { .. } => {}
            Record::Throttled => self.throttled += 1,
            Record::Renamed { tid, name } if tid == identity.tid => identity.name = name,
            Record::Renamed { .. } => {}
        });
        self.undecodable += u64::from(decoded.is_err());
    }

    fn collect_lost(&mut self, thread: &mut SampledThread) {
        match thread.event.take_lost() {
            Ok(lost) => self.lost += lost,
            Err(_) => self.unread_losses += 1,
        }
    }
}

fn list_tids() -> io::Result<HashSet<u32>> {
    let mut tids = HashSet::new();
    for entry in std::fs::read_dir("/proc/self/task")? {
        let name = entry?.file_name();
        let tid = name.to_str().and_then(|name| name.parse().ok());
        tids.insert(tid.ok_or_else(|| io::Error::other(format!("{name:?} is not a tid")))?);
    }
    Ok(tids)
}

/// `None` once the thread has exited.
fn read_comm(tid: u32) -> Option<String> {
    let bytes = std::fs::read(format!("/proc/self/task/{tid}/comm")).ok()?;
    Some(String::from_utf8_lossy(bytes.trim_ascii_end()).into_owned())
}

/// Lets one warning through per interval and counts the ones it held back.
#[derive(Default)]
struct WarnLimit {
    last: Option<Instant>,
    suppressed: u64,
}

impl WarnLimit {
    fn permit(&mut self) -> Option<u64> {
        if self.last.is_some_and(|last| last.elapsed() < WARN_INTERVAL) {
            self.suppressed += 1;
            return None;
        }
        self.last = Some(Instant::now());
        Some(std::mem::take(&mut self.suppressed))
    }
}

#[cfg(test)]
#[path = "threads_tests.rs"]
mod tests;
