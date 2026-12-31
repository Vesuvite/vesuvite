//! Asks the game's own question of every planned pipeline before the preparation counts any: [`interface::settled`], as the game's builder does. One the game will leave out leaves the plan, by its name and with the reason.

use std::collections::HashSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use super::{
    CatalogDefect, CatalogPlan, ExecutableAliases, ExpectedStageIdentity, HashMap, LetGoShaders, Pending, PhaseEnv, PrepareBackend, PrepareOptions,
    Shader, collect_compute_jobs, collect_frag_coverage, compute_identity, job_bytes, miss_of, panic_message, parallel_map_grouped_code_hold,
    pre_rast_shader_group_key, ps_shader_ptr, resolve_cold_shaders_with, resolve_worker_count, sidecar, warm_compute_jobs_to_resolve,
    warm_jobs_to_resolve, worker_count,
};
use crate::pipeline::interface::{self, AtCreation, Why};
use crate::pipeline::make::quad_key;

#[cfg(test)]
#[path = "settle_tests.rs"]
mod settle_tests;

/// Translates what the cold pipelines of `plan` need, then takes those out that the game will leave out. The translations that panicked.
pub(super) fn resolve<B: PrepareBackend + ?Sized>(
    env: &PhaseEnv<'_, B>,
    plan: &mut CatalogPlan,
    opts: &PrepareOptions,
    translate: &(impl Fn(&Shader, bool) + Sync),
) -> usize {
    let (stage_jobs, compute_jobs) = (plan.stage_jobs(), collect_compute_jobs(&plan.compute_jobs));
    let (graphics, compute) = if env.binary_active {
        let coverage = if env.gpl { collect_frag_coverage(&stage_jobs) } else { HashMap::new() };
        let threads = worker_count(opts);
        (
            warm_jobs_to_resolve(env.backend, plan, &env.caps, env.mode, &coverage, env.gpl_seal, threads),
            warm_compute_jobs_to_resolve(env.backend, &compute_jobs, env.mode, threads),
        )
    } else {
        (stage_jobs, compute_jobs)
    };
    let threads = resolve_worker_count(opts);
    let panics = if graphics.is_empty() && compute.is_empty() { 0 } else { resolve_cold_shaders_with(&graphics, &compute, threads, translate) };
    let cold: HashSet<&str> = graphics.iter().map(|job| job.key()).collect();
    take_out(env, plan, &cold, threads);
    panics
}

/// What the game will say of a pipeline.
enum Answer {
    Settled(Result<(), Why>),
    /// Its binary is there, and what the shader cache keeps of a program does not hold: the game makes no pipeline of it.
    Fault(String),
    /// Its binary is there and a program of it is not in the shader cache. A warm start translates nothing for it, so the game's maker is the first to know.
    Unknown,
}

/// Whether the binary is there that a pipeline would be counted ready by. `cold`: the graphics pipelines that miss a part, by key.
fn is_stored<B: PrepareBackend + ?Sized>(env: &PhaseEnv<'_, B>, job: &Pending, quad: bool, cold: &HashSet<&str>) -> bool {
    let stored = |check: &([u8; 32], ExpectedStageIdentity)| miss_of(env.backend, check).is_none();
    if !env.binary_active {
        return false;
    }
    let Some(graphics) = job.effective_graphics() else {
        let alias = sidecar::alias_of_pending(job.key(), job.shaders(), None, false, env.mode);
        return stored(&(alias, compute_identity(job.shaders(), env.mode)));
    };
    if !quad && !cold.contains(job.key()) {
        return true;
    }
    let [mono, primary] = ExecutableAliases::of(job, graphics, quad, env.gpl, env.mode, &env.icaps).checks();
    stored(&primary) && (env.gpl_seal && !quad || stored(&mono))
}

/// By what is known: every program of a cold pipeline was translated by now, but for the quad mask variant's own.
fn ask<B: PrepareBackend + ?Sized>(env: &PhaseEnv<'_, B>, job: &Pending, quad: bool, cold: &HashSet<&str>) -> Answer {
    let (shaders, graphics) = (job.shaders(), job.effective_graphics());
    // The name the game's builder asks under.
    let key = if quad && !job.is_quad() { quad_key(job.key()) } else { job.key().to_owned() };
    let known = interface::settled_already(shaders, graphics, quad, Some(&key));
    if known.is_err() {
        return Answer::Settled(known);
    }
    match interface::at_creation(shaders, graphics, quad) {
        AtCreation::Checked => return Answer::Settled(known),
        // A cold one stays planned: its compile fails by name and is counted there.
        AtCreation::Fault(_) if !is_stored(env, job, quad, cold) => return Answer::Settled(known),
        AtCreation::Fault(why) => {
            interface::fault(&key, shaders, &why);
            return Answer::Fault(why);
        }
        AtCreation::Unknown => {}
    }
    if !quad || shaders.iter().any(|shader| shader.container.is_empty()) || is_stored(env, job, true, cold) {
        return Answer::Unknown;
    }
    let _let_go = LetGoShaders(shaders);
    // One that panics stays planned, and its compile fails by name.
    let settled = catch_unwind(AssertUnwindSafe(|| interface::settled(shaders, graphics, true, Some(&key))));
    Answer::Settled(settled.unwrap_or_else(|panic| {
        tracing::error!(key, panic = panic_message(panic.as_ref()), "prepare-pipelines: the translation of a quad mask variant panicked");
        Ok(())
    }))
}

fn take_out<B: PrepareBackend + ?Sized>(env: &PhaseEnv<'_, B>, plan: &mut CatalogPlan, cold: &HashSet<&str>, threads: usize) {
    let compute = plan.compute_jobs.iter().map(|job| (Arc::clone(job), false));
    let all: Vec<(Arc<Pending>, bool)> = compute.chain(plan.all_graphics_for_stages.iter().map(|r| (Arc::clone(&r.job), r.quad))).collect();
    let group = |(job, _): &(Arc<Pending>, bool)| ((pre_rast_shader_group_key(job.shaders()), ps_shader_ptr(job.shaders())), job_bytes(job));
    let answers = parallel_map_grouped_code_hold(&all, threads, group, &|(job, quad)| ask(env, job, *quad, cold));
    let unknown = answers.iter().filter(|answer| matches!(answer, Answer::Unknown)).count();
    if unknown > 0 {
        tracing::info!(unknown, of = all.len(), "prepare-pipelines: pipelines with a program that the shader cache does not have: not known here whether the game leaves them out, and nothing is translated to find out; the game says so when it makes them");
    }
    let mut out: HashSet<(&str, bool)> = HashSet::new();
    for ((job, quad), answer) in all.iter().zip(&answers) {
        let why = match answer {
            Answer::Settled(Err(why)) => why.to_string(),
            Answer::Fault(why) => format!("{}: {why}", Why::PlanFault),
            Answer::Settled(Ok(())) | Answer::Unknown => continue,
        };
        tracing::warn!(key = job.key(), quad = *quad, why, shaders = ?job.shaders(), "prepare-pipelines: the game will leave this pipeline out, so it is not counted ready");
        plan.defects.push(CatalogDefect::LeftOut { key: job.key().to_owned(), quad: *quad, why });
        out.insert((job.key(), *quad));
    }
    if !out.is_empty() {
        plan.compute_jobs.retain(|job| !out.contains(&(job.key(), false)));
        plan.all_graphics_for_stages.retain(|r| !out.contains(&(r.job.key(), r.quad)));
        plan.monolithic_executables.retain(|r| !out.contains(&(r.job.key(), r.quad)));
    }
}
