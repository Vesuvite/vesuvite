//! The CPU sampler of one capture session, and the images it names guest code by.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::{Context, Result};
use vesuvite_loader::LoadedImage;
use vesuvite_perf::cpu_sampler::{self, CpuSampler, CpuSamplerConfig};
use vesuvite_perf_format::recorder::{self, Publish};

/// Set once a requested CPU profile proved possible; guest images are only registered then.
static REQUESTED: AtomicBool = AtomicBool::new(false);

pub(super) fn probe(hz: u32) -> Result<()> {
    cpu_sampler::probe(hz).context("--cpu-profile (VSV_CPU_PROFILE) cannot sample on this system")?;
    REQUESTED.store(true, Ordering::Release);
    Ok(())
}

/// Lets CPU samples in guest code be named after `image`.
pub(crate) fn register_guest_image(name: &str, image: &LoadedImage) {
    if REQUESTED.load(Ordering::Acquire) {
        // SAFETY: the loader mapped the image and keeps it mapped for the whole run.
        unsafe { cpu_sampler::register_guest_image(name, image.base(), image.info().size_of_image as usize) };
    }
}

#[derive(Default)]
pub(crate) struct CpuProfileSession {
    running: Option<(u64, CpuSampler)>,
}

impl CpuProfileSession {
    /// Samples into the active session `id`, on the clock of its frames.
    pub(crate) fn start(&mut self, id: u64, hz: u32) -> Result<(), String> {
        if let Some((other, _)) = &self.running {
            return Err(format!("the CPU sampler still runs for session {other}"));
        }
        let last = AtomicU64::new(0);
        let clock = move || match recorder::elapsed_ns_for(id) {
            Some(ns) => {
                last.store(ns, Ordering::Relaxed);
                ns
            }
            None => last.load(Ordering::Relaxed),
        };
        let sink = move |window| match recorder::record_cpu_profile_for(id, window) {
            Publish::Accepted => {}
            outcome => tracing::warn!(session_id = id, ?outcome, "veprof: a CPU profile window was not recorded"),
        };
        let config = CpuSamplerConfig { hz, ..CpuSamplerConfig::default() };
        let sampler = CpuSampler::start(config, clock, sink).map_err(|err| err.to_string())?;
        self.running = Some((id, sampler));
        Ok(())
    }

    /// Hands over the last window and joins the sampler's thread; call it while `id` still accepts records.
    pub(crate) fn stop(&mut self, id: u64) {
        if let Some((_, sampler)) = self.running.take_if(|(running, _)| *running == id) {
            sampler.stop();
        }
    }
}
