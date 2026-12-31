//! Profiling flags of `vesuvite run`; each sets the variable the runtime reads, so an inherited one means the same.

mod sampler;
#[cfg(test)]
mod tests;

use std::ffi::OsString;

use anyhow::{Result, bail};
use vesuvite_hle::settings::{
    CAPTURE_HASH_ENV, CAPTURE_INPUTS_ENV, MICRO_CAPTURE_HASH_ENV, env_switch_on, parse_capture_hashes,
};
use vesuvite_perf::cpu_sampler::{DEFAULT_HZ, MAX_HZ};
use vesuvite_perf_format::{CAPTURE_PAIRS_ENV, PairSelection};

pub(crate) use sampler::{CpuProfileSession, register_guest_image};

pub(crate) const CARD_TIMES_ENV: &str = "VSV_CARD_TIMES";
pub(crate) const BREADCRUMBS_ENV: &str = "VSV_VK_BREADCRUMBS";
pub(crate) const CPU_PROFILE_ENV: &str = "VSV_CPU_PROFILE";
pub(crate) const CPU_PROFILE_HZ_ENV: &str = "VSV_CPU_PROFILE_HZ";
const DIAGNOSTICS_BUILD: &str = "cargo build --profile diag -p vesuvite --features diagnostics";

#[derive(clap::Args, Clone, Debug, Default, PartialEq, Eq)]
#[command(next_help_heading = "Profiling")]
pub(crate) struct ProfFlags {
    /// Time every pass on the GPU (`VSV_CARD_TIMES=1`).
    #[arg(long)]
    card_times: bool,
    /// Record the memory bound to each pipeline in every capture, for replay (`VSV_CAPTURE_INPUTS=1`).
    /// Large FPS cost; not for perf captures.
    #[arg(long)]
    capture_inputs: bool,
    /// Record inputs only for these shader hashes; repeat or separate with commas (`VSV_MICRO_CAPTURE_HASH`).
    /// Starts a capture by itself.
    #[arg(long, value_name = "HASH", requires = "capture_inputs", value_parser = parse_hash_arg)]
    capture_hash: Vec<String>,
    /// Record the depth prepass draw and the g-buffer draw of the same meshes, whole, for replay (`VSV_CAPTURE_PAIRS`):
    /// characters, skinned, objects or all, joined by commas, or the path of a list from `vesuvite prof pair-list`.
    #[arg(long, value_name = "WHICH", conflicts_with = "capture_hash", value_parser = parse_pairs_arg)]
    capture_pairs: Option<String>,
    /// Mark every GPU command for hang reports (`VSV_VK_BREADCRUMBS=1`). Needs a diagnostics build;
    /// large FPS cost.
    #[arg(long)]
    breadcrumbs: bool,
    /// Sample which functions the CPU threads run, into the capture (`VSV_CPU_PROFILE=1`).
    #[arg(long)]
    cpu_profile: bool,
    /// Samples per second of CPU time for --cpu-profile (`VSV_CPU_PROFILE_HZ`) [default: 999].
    #[arg(long, value_name = "HZ", requires = "cpu_profile",
        value_parser = clap::value_parser!(u32).range(1..=i64::from(MAX_HZ)))]
    cpu_profile_hz: Option<u32>,
}

fn parse_hash_arg(raw: &str) -> Result<String, String> {
    let hashes = parse_capture_hashes(Some(raw));
    if hashes.is_empty() { Err("expected at least one shader hash".to_owned()) } else { Ok(hashes.join(",")) }
}

fn parse_pairs_arg(raw: &str) -> Result<String, String> {
    PairSelection::parse(raw).map(|_| raw.to_owned())
}

impl ProfFlags {
    fn any(&self) -> bool {
        *self != Self::default()
    }

    /// The variables these flags set; `None` removes one, so that a flag wins over an inherited value.
    fn env_changes(&self) -> Vec<(&'static str, Option<OsString>)> {
        let mut out = Vec::new();
        for (on, key) in [
            (self.card_times, CARD_TIMES_ENV),
            (self.capture_inputs, CAPTURE_INPUTS_ENV),
            (self.breadcrumbs, BREADCRUMBS_ENV),
            (self.cpu_profile, CPU_PROFILE_ENV),
        ] {
            if on {
                out.push((key, Some("1".into())));
            }
        }
        if !self.capture_hash.is_empty() {
            out.push((MICRO_CAPTURE_HASH_ENV, Some(self.capture_hash.join(",").into())));
            out.push((CAPTURE_HASH_ENV, None));
        }
        if let Some(pairs) = &self.capture_pairs {
            out.push((CAPTURE_PAIRS_ENV, Some(pairs.into())));
        }
        if let Some(hz) = self.cpu_profile_hz {
            out.push((CPU_PROFILE_HZ_ENV, Some(hz.to_string().into())));
        }
        out
    }

    fn check_build(&self, breadcrumbs_supported: bool) -> Result<()> {
        if self.breadcrumbs && !breadcrumbs_supported {
            bail!("--breadcrumbs needs a diagnostics build, which this one is not: {DIAGNOSTICS_BUILD}");
        }
        Ok(())
    }

    /// Puts the flags into the environment. Only for `main`, before any thread exists and before anything reads them.
    pub(crate) fn apply(&self) -> Result<()> {
        self.check_build(vesuvite_gpu_vk::diag::BREADCRUMBS_SUPPORTED)?;
        for (key, value) in self.env_changes() {
            // SAFETY: main has only parsed arguments, before any thread exists.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
        Ok(())
    }
}

/// The profiling variables as they stood at the start.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ProfEnv {
    pub(crate) capture_inputs: bool,
    /// Which meshes to record as pairs of draws.
    pub(crate) capture_pairs: Option<String>,
    breadcrumbs: bool,
    cpu_profile: bool,
    cpu_profile_hz: Option<String>,
}

impl ProfEnv {
    pub(crate) fn from_lookup<'a>(get: impl Fn(&str) -> Option<&'a str>) -> Self {
        Self {
            capture_inputs: env_switch_on(get(CAPTURE_INPUTS_ENV)),
            capture_pairs: get(CAPTURE_PAIRS_ENV).map(str::trim).filter(|v| !v.is_empty()).map(ToOwned::to_owned),
            breadcrumbs: get(BREADCRUMBS_ENV) == Some("1"),
            cpu_profile: env_switch_on(get(CPU_PROFILE_ENV)),
            cpu_profile_hz: get(CPU_PROFILE_HZ_ENV).map(str::trim).filter(|v| !v.is_empty()).map(ToOwned::to_owned),
        }
    }

    /// The sampling rate, or `None` when no CPU profile was asked for.
    pub(crate) fn cpu_profile_hz(&self) -> Result<Option<u32>, String> {
        if !self.cpu_profile {
            return Ok(None);
        }
        let Some(raw) = &self.cpu_profile_hz else {
            return Ok(Some(DEFAULT_HZ));
        };
        match raw.parse::<u32>() {
            Ok(hz) if (1..=MAX_HZ).contains(&hz) => Ok(Some(hz)),
            _ => Err(format!("{CPU_PROFILE_HZ_ENV}={raw} is not a rate in 1..={MAX_HZ} Hz")),
        }
    }
}

/// What is on for this run, as the start-up lines report it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Modes {
    card_times: bool,
    capture_inputs: bool,
    capture_hashes: usize,
    capture_pairs: bool,
    breadcrumbs: bool,
    cpu_profile_hz: Option<u32>,
}

impl Modes {
    fn describe(&self) -> Option<String> {
        let mut on = Vec::new();
        if self.card_times {
            on.push("card-times".to_owned());
        }
        if self.capture_inputs {
            on.push(match self.capture_hashes {
                _ if self.capture_pairs => "capture-inputs (pairs of draws)".to_owned(),
                0 => "capture-inputs (every pipeline)".to_owned(),
                n => format!("capture-inputs ({n} hash filter)"),
            });
        }
        if self.breadcrumbs {
            on.push("breadcrumbs".to_owned());
        }
        if let Some(hz) = self.cpu_profile_hz {
            on.push(format!("cpu-profile ({hz} Hz)"));
        }
        (!on.is_empty()).then(|| on.join(", "))
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Warning {
    mode: &'static str,
    text: String,
}

fn warnings(flags: &ProfFlags, env: &ProfEnv, modes: Modes, breadcrumbs_supported: bool, auto_start: bool) -> Vec<Warning> {
    let mut out = Vec::new();
    let mut warn = |mode, text: String| out.push(Warning { mode, text });
    if modes.breadcrumbs {
        warn(
            "breadcrumbs",
            "breadcrumbs are on: a checkpoint per command and barriers after every indirect draw and dispatch. \
             Large FPS cost; a capture of this run is not a clean perf capture."
                .to_owned(),
        );
    }
    if env.breadcrumbs && !breadcrumbs_supported {
        warn(
            "breadcrumbs",
            format!("{BREADCRUMBS_ENV}=1 has no effect: it needs a diagnostics build ({DIAGNOSTICS_BUILD})."),
        );
    }
    if modes.capture_pairs {
        warn(
            "capture-pairs",
            "capture-pairs is on: each capture records both draws of a few meshes. Press F10 with the meshes on screen, press it again \
             after 10 to 20 seconds, then run `vesuvite prof summary <file>`: its Pairs line says OK or RETAKE. \
             Not a clean perf capture."
                .to_owned(),
        );
        if modes.capture_hashes != 0 {
            warn("capture-pairs", "the shader hash filter has no effect together with capture-pairs.".to_owned());
        }
    } else if modes.capture_inputs {
        let scope = if modes.capture_hashes == 0 {
            "No hash filter is set, so every pipeline is recorded, which is far worse than with --capture-hash. "
        } else {
            ""
        };
        warn(
            "capture-inputs",
            format!(
                "capture-inputs is on: the GPU copies the memory bound to each recorded pipeline and the CPU reads it back. \
                 {scope}Large FPS cost; a capture of this run is not a clean perf capture. Two earlier captures, without and \
                 with inputs: median frame 71.8 and 126.6 ms, submit 6.1 and 36 ms, 1% low 2.35 and 0.09 FPS."
            ),
        );
    }
    if env.cpu_profile_hz.is_some() && !env.cpu_profile {
        warn("cpu-profile", format!("{CPU_PROFILE_HZ_ENV} has no effect without {CPU_PROFILE_ENV}=1 or --cpu-profile."));
    }
    if !auto_start && !modes.capture_pairs && (flags.any() || env.capture_inputs || env.cpu_profile) {
        warn(
            "no-capture",
            "no capture starts with this run, so the profiling flags only apply to captures started in-game (F10). \
             Pass --veprof <PATH> to record from the start."
                .to_owned(),
        );
    }
    out
}

/// Checks the requested modes and reports them; for `vesuvite run`, once logging is up and before a capture starts.
pub(crate) fn startup(flags: &ProfFlags, env: &ProfEnv, capture_hashes: usize, auto_start: bool) -> Result<()> {
    let cpu_profile_hz = env.cpu_profile_hz().map_err(anyhow::Error::msg)?;
    if let Some(hz) = cpu_profile_hz {
        sampler::probe(hz)?;
    }
    if let Some(raw) = &env.capture_pairs {
        PairSelection::parse(raw).map_err(|e| anyhow::anyhow!("{CAPTURE_PAIRS_ENV}={raw}: {e}"))?;
    }
    let modes = Modes {
        capture_pairs: env.capture_pairs.is_some(),
        card_times: vesuvite_gpu::cardzones::card_times_mode().0,
        capture_inputs: env.capture_inputs || env.capture_pairs.is_some() || capture_hashes != 0,
        capture_hashes,
        breadcrumbs: vesuvite_gpu_vk::diag::breadcrumbs_enabled(),
        cpu_profile_hz,
    };
    if let Some(on) = modes.describe() {
        tracing::info!(
            card_times = modes.card_times,
            capture_inputs = modes.capture_inputs,
            breadcrumbs = modes.breadcrumbs,
            cpu_profile_hz = modes.cpu_profile_hz,
            "profiling modes on: {on}"
        );
    }
    for Warning { mode, text } in warnings(flags, env, modes, vesuvite_gpu_vk::diag::BREADCRUMBS_SUPPORTED, auto_start) {
        tracing::warn!(mode, "{text}");
        eprintln!("warning: {text}");
    }
    Ok(())
}
