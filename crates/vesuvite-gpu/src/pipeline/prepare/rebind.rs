//! Rebinds cold units whose binary the parent's store already holds, so only units whose identity changed reach a compile.

use std::sync::Arc;
use std::time::{Duration, Instant};

use vesuvite_gpu_abi::PipelineBinaryKind;

use super::{
    AliasKind, Budget, ColdGroup, FragJob, HostPipeline, JobClock, LetGoShaders, NoRoom, Pending,
    PhaseEnv, PreRastJob, PrepareBackend, PrepareCodeHold, PrepareReport, PrepareTally, QueuePhase, Shader,
    WeightGate, compile_compute_group, compile_drawn_item_shard_mono, compile_frag_group,
    compile_pre_rast_group, giant_cap_for_shard, job_bytes, panic_message,
    parallel_map_grouped_code_hold, parallel_map_steal, ps_shader_ptr,
};

#[cfg(test)]
#[path = "rebind_tests.rs"]
mod rebind_tests;

/// The members of one unit found cold, and their progress bytes.
pub(super) struct ColdMembers<'a, M> {
    members: Vec<&'a M>,
    bytes: u64,
}

impl<'a, M> ColdMembers<'a, M> {
    pub(super) fn new() -> Self {
        Self {
            members: Vec::new(),
            bytes: 0,
        }
    }

    pub(super) fn push(&mut self, member: &'a M, bytes: u64) {
        self.members.push(member);
        self.bytes = self.bytes.saturating_add(bytes);
    }

    /// `id` is the identity digest of the one binary every member binds; `queued` is what a worker gets if it cannot be rebound.
    pub(super) fn into_unit<T>(
        self,
        id: Option<[u8; 32]>,
        queued: ColdGroup<T>,
    ) -> ColdUnit<'a, M, T> {
        ColdUnit {
            id,
            cold: self,
            queued,
        }
    }
}

pub(super) struct ColdUnit<'a, M, T> {
    id: Option<[u8; 32]>,
    cold: ColdMembers<'a, M>,
    queued: ColdGroup<T>,
}

/// What a session rebound, per [`QueuePhase`].
#[derive(Default)]
pub(super) struct RebindTotals {
    pub(super) units: [usize; 4],
    pub(super) items: [usize; 4],
    pub(super) bytes: [u64; 4],
    /// Outcome counts of the rebound items only.
    pub(super) report: PrepareReport,
}

/// Units a rebind was tried on but that stay cold, per [`QueuePhase`].
#[derive(Default)]
struct Requeued {
    rejected: [usize; 4],
    recompiled: [usize; 4],
    first_panic: Option<String>,
}

enum UnitOutcome {
    Rebound(PrepareReport),
    /// The store claimed the identity but served no binary, so the driver compiled it.
    Recompiled,
    Rejected(Option<String>),
}

/// Runs one unit against its own tally, so nothing of a failed attempt reaches the report.
fn rebind_unit<M>(
    members: &[&M],
    shaders_of: &impl Fn(&M) -> &[Arc<Shader>],
    bind: impl FnOnce(&PrepareTally, &JobClock),
) -> UnitOutcome {
    let tally = PrepareTally::default();
    let bound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _code = PrepareCodeHold::begin();
        let shaders: Vec<Arc<Shader>> = members
            .iter()
            .flat_map(|&m| shaders_of(m).iter().cloned())
            .collect();
        let _let_go = LetGoShaders(&shaders);
        bind(&tally, &JobClock::start(1));
    }));
    if let Err(payload) = bound {
        return UnitOutcome::Rejected(Some(panic_message(payload.as_ref()).to_owned()));
    }
    let counts = tally.counts();
    if counts.compute_compiled + counts.libs_compiled() + counts.drawn_compiled > 0 {
        return UnitOutcome::Recompiled;
    }
    let settled = counts.compute_aliased
        + counts.compute_skipped
        + counts.libs_aliased()
        + counts.libs_skipped()
        + counts.drawn_aliased
        + counts.drawn_skipped;
    let clean = counts.failed == 0 && counts.untranslated == 0 && counts.reopen_failures == 0;
    if clean && settled == members.len() {
        UnitOutcome::Rebound(counts)
    } else {
        UnitOutcome::Rejected(None)
    }
}

fn binary_kind(phase: QueuePhase) -> PipelineBinaryKind {
    match phase {
        QueuePhase::Compute => PipelineBinaryKind::Compute,
        QueuePhase::PreRast => PipelineBinaryKind::PreRast,
        QueuePhase::Frag => PipelineBinaryKind::Frag,
        QueuePhase::DrawnMono => PipelineBinaryKind::Monolithic,
    }
}

/// Rebinds each phase's cold units in turn; every method returns the units that stay cold.
pub(super) struct Rebinder<'e, 'b, B: PrepareBackend + ?Sized> {
    env: &'e PhaseEnv<'b, B>,
    threads: usize,
    room: &'e dyn Fn() -> Result<Budget, NoRoom>,
    totals: RebindTotals,
    requeued: Requeued,
    elapsed: Duration,
}

impl<'e, 'b, B: PrepareBackend + ?Sized> Rebinder<'e, 'b, B> {
    pub(super) fn new(
        env: &'e PhaseEnv<'b, B>,
        threads: usize,
        room: &'e dyn Fn() -> Result<Budget, NoRoom>,
    ) -> Self {
        Self {
            env,
            threads,
            room,
            totals: RebindTotals::default(),
            requeued: Requeued::default(),
            elapsed: Duration::ZERO,
        }
    }

    pub(super) fn compute<T: Send + Sync>(
        &mut self,
        units: Vec<ColdUnit<'_, Arc<Pending>, T>>,
    ) -> Result<Vec<ColdGroup<T>>, NoRoom> {
        let env = self.env;
        self.phase(
            QueuePhase::Compute,
            units,
            |job| job.shaders(),
            |tally, gate, idx, members, clock| {
                compile_compute_group(env, tally, gate, idx, members, clock);
            },
        )
    }

    pub(super) fn pre_rast<T: Send + Sync>(
        &mut self,
        units: Vec<ColdUnit<'_, PreRastJob, T>>,
    ) -> Result<Vec<ColdGroup<T>>, NoRoom> {
        let env = self.env;
        self.phase(
            QueuePhase::PreRast,
            units,
            |item| item.pending.shaders(),
            |tally, gate, idx, members, clock| {
                compile_pre_rast_group(env, tally, gate, idx, members, clock);
            },
        )
    }

    pub(super) fn frag<T: Send + Sync>(
        &mut self,
        units: Vec<ColdUnit<'_, FragJob, T>>,
    ) -> Result<Vec<ColdGroup<T>>, NoRoom> {
        let env = self.env;
        self.phase(
            QueuePhase::Frag,
            units,
            |item| item.pending.shaders(),
            |tally, gate, idx, members, clock| {
                compile_frag_group(env, tally, gate, idx, members, clock);
            },
        )
    }

    /// Under GPL this binds the monolithic alias only; finalization or the in-process run seals the primary, as for a worker-built one.
    pub(super) fn drawn_mono<T: Send + Sync>(
        &mut self,
        mut units: Vec<ColdUnit<'_, (Arc<Pending>, bool), T>>,
    ) -> Result<Vec<ColdGroup<T>>, NoRoom> {
        let env = self.env;
        self.resolve_quad_ids(&mut units);
        self.phase(
            QueuePhase::DrawnMono,
            units,
            |(job, _)| job.shaders(),
            |tally, _, _, members, _| {
                for (job, quad) in members {
                    compile_drawn_item_shard_mono(env, tally, job, *quad);
                }
            },
        )
    }

    /// Session resolve translates base variants only, so a quad's identity needs its quad pixel stage translated here instead of in its worker.
    fn resolve_quad_ids<T: Sync>(&mut self, units: &mut [ColdUnit<'_, (Arc<Pending>, bool), T>]) {
        if !self.env.binary_active {
            return;
        }
        let began = Instant::now();
        let env = self.env;
        let missing: Vec<(usize, &Arc<Pending>)> = units
            .iter()
            .enumerate()
            .filter(|(_, u)| u.id.is_none())
            .filter_map(|(idx, u)| {
                u.cold
                    .members
                    .first()
                    .filter(|(_, quad)| *quad)
                    .map(|(job, _)| (idx, job))
            })
            .collect();
        let ids = parallel_map_grouped_code_hold(
            &missing,
            self.threads,
            |(_, job)| (ps_shader_ptr(job.shaders()), job_bytes(job)),
            &|(idx, job)| {
                let digest = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _let_go = LetGoShaders(job.shaders());
                    let graphics = job.effective_graphics()?;
                    HostPipeline::expected_graphics_identity_digests(
                        job.shaders(),
                        graphics,
                        true,
                        AliasKind::Monolithic,
                        &env.icaps,
                        env.mode,
                    )?
                    .first()
                    .copied()
                }));
                (
                    *idx,
                    digest.map_err(|payload| panic_message(payload.as_ref()).to_owned()),
                )
            },
        );
        for (idx, digest) in ids {
            match digest {
                Ok(id) => units[idx].id = id,
                Err(panic) => {
                    self.requeued.rejected[QueuePhase::DrawnMono as usize] += 1;
                    self.requeued.first_panic.get_or_insert(panic);
                }
            }
        }
        self.elapsed += began.elapsed();
    }

    fn phase<M: Sync, T: Send + Sync>(
        &mut self,
        phase: QueuePhase,
        units: Vec<ColdUnit<'_, M, T>>,
        shaders_of: impl Fn(&M) -> &[Arc<Shader>] + Sync,
        bind: impl Fn(&PrepareTally, &WeightGate, usize, &[&M], &JobClock) + Sync,
    ) -> Result<Vec<ColdGroup<T>>, NoRoom> {
        let began = Instant::now();
        let (env, threads, p) = (self.env, self.threads, phase as usize);
        let stored: Vec<usize> = if env.binary_active {
            parallel_map_steal(&units, threads, &|unit| {
                unit.id
                    .is_some_and(|id| env.backend.stores_identity(binary_kind(phase), &id))
            })
            .into_iter()
            .enumerate()
            .filter_map(|(idx, held)| held.then_some(idx))
            .collect()
        } else {
            Vec::new()
        };
        let mut rebound = vec![false; units.len()];
        if !stored.is_empty() {
            let gate = WeightGate::for_run((self.room)()?, threads, giant_cap_for_shard(0, 1));
            let batch = env.backend.binary_batch();
            let outcomes = parallel_map_steal(&stored, threads, &|&idx| {
                let members = &units[idx].cold.members;
                rebind_unit(members, &shaders_of, |tally, clock| {
                    bind(tally, &gate, idx, members, clock)
                })
            });
            drop(batch);
            for (&idx, outcome) in stored.iter().zip(outcomes) {
                match outcome {
                    UnitOutcome::Rebound(counts) => {
                        let cold = &units[idx].cold;
                        rebound[idx] = true;
                        self.totals.units[p] += 1;
                        self.totals.items[p] += cold.members.len();
                        self.totals.bytes[p] = self.totals.bytes[p].saturating_add(cold.bytes);
                        self.totals.report.add_outcome_counts(&counts);
                    }
                    UnitOutcome::Recompiled => self.requeued.recompiled[p] += 1,
                    UnitOutcome::Rejected(panic) => {
                        self.requeued.rejected[p] += 1;
                        if let Some(panic) = panic {
                            self.requeued.first_panic.get_or_insert(panic);
                        }
                    }
                }
            }
        }
        self.elapsed += began.elapsed();
        Ok(units
            .into_iter()
            .zip(rebound)
            .filter(|(_, done)| !done)
            .map(|(unit, _)| unit.queued)
            .collect())
    }

    /// Logs the one rebind line, and one warning when tried units go back to the queue.
    pub(super) fn finish(self) -> RebindTotals {
        let (t, r) = (self.totals, self.requeued);
        if self.env.binary_active {
            tracing::info!(
                compute = t.items[QueuePhase::Compute as usize],
                compute_units = t.units[QueuePhase::Compute as usize],
                pre_rast = t.items[QueuePhase::PreRast as usize],
                pre_rast_units = t.units[QueuePhase::PreRast as usize],
                frag = t.items[QueuePhase::Frag as usize],
                frag_units = t.units[QueuePhase::Frag as usize],
                drawn_mono = t.items[QueuePhase::DrawnMono as usize],
                drawn_mono_units = t.units[QueuePhase::DrawnMono as usize],
                ms = self.elapsed.as_millis() as u64,
                "prepare-pipelines: rebound already stored binaries without compiling"
            );
        }
        if r.rejected.iter().chain(&r.recompiled).any(|&n| n > 0) {
            tracing::warn!(
                phases = ?QueuePhase::ALL.map(QueuePhase::name),
                rejected_units = ?r.rejected,
                recompiled_units = ?r.recompiled,
                first_panic = r.first_panic.as_deref().unwrap_or("none"),
                "prepare-pipelines: could not rebind some units; queued them for a compile"
            );
        }
        t
    }
}
