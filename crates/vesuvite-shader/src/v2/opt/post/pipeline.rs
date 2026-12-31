//! The ordered `opt::post` pass list and the runner that composes its remaps.
use super::{
    PostCtx, PostDomCache, Roots, coalesce_guards, core_with_dom, cse_hoist, dce, fp_facts, fp_home, fp_lower, half_unpack, loop_caps, pass_values,
    lower_desc, lower_predicates, pick_report, point_coord_round, push_plan, remat, saturate, scratch_coalesce, seal_mem_meta, shfl_licm, simplify, uniform_votes, untouched,
};
use crate::v2::certify::EntryFp32Mode;
use crate::v2::contracts::{LoopPolicy, Phase, V2Error, WaveModel, refuse};
use crate::v2::driver::Observer;
use crate::v2::host::{HostModule, HostRemap, inverse};
use crate::v2::ir::{HostOp, Op, ValueId};
use crate::v2::pass::{PassKind, PassRunner, PassSpec};

pub(in crate::v2) struct PostPass {
    pub spec: PassSpec,
    pub run: fn(&mut HostModule, &PostCtx<'_>, &mut PostDomCache) -> Result<HostRemap, V2Error>,
}

pub(in crate::v2) const SPEC_FP_HOME: PassSpec = PassSpec::optional("post::fp_home", Phase::Wave);
pub(in crate::v2) const SPEC_CORE: PassSpec = PassSpec::optional("post::core_fold_gvn", Phase::Wave);
pub(in crate::v2) const SPEC_SHFL_LICM: PassSpec = PassSpec::optional("post::shfl_licm", Phase::Wave);
pub(in crate::v2) const SPEC_SCRATCH_COALESCE: PassSpec = PassSpec::optional("post::scratch_coalesce", Phase::Wave);
pub(in crate::v2) const SPEC_FINAL_DCE: PassSpec = PassSpec::optional("post::final_dce", Phase::Wave);

pub(in crate::v2) const POST_PIPELINE: &[PostPass] = &[
    PostPass { spec: seal_mem_meta::SPEC, run: pass_seal_mem_meta },
    PostPass { spec: SPEC_CORE, run: pass_core },
    PostPass { spec: SPEC_SHFL_LICM, run: pass_shfl_licm },
    PostPass { spec: SPEC_SCRATCH_COALESCE, run: pass_scratch_coalesce },
    PostPass { spec: fp_facts::SPEC, run: pass_fp_facts },
    PostPass { spec: SPEC_FP_HOME, run: pass_fp_home },
    PostPass { spec: fp_lower::SPEC, run: pass_fp_lower },
    PostPass { spec: saturate::SPEC, run: pass_saturate },
    PostPass { spec: lower_desc::SPEC, run: pass_lower_desc },
    PostPass { spec: point_coord_round::SPEC, run: pass_point_coord_round },
    PostPass { spec: lower_predicates::SPEC, run: pass_lower_predicates },
    PostPass { spec: pick_report::SPEC, run: pass_pick_report },
    PostPass { spec: simplify::SPEC, run: pass_simplify },
    PostPass { spec: half_unpack::SPEC, run: pass_half_unpack },
    PostPass { spec: coalesce_guards::SPEC, run: pass_coalesce_guards },
    PostPass { spec: cse_hoist::SPEC, run: pass_hoist_cse },
    PostPass { spec: loop_caps::SPEC, run: pass_loop_caps },
    PostPass { spec: remat::SPEC, run: pass_remat_pressure },
    PostPass { spec: uniform_votes::SPEC, run: pass_uniform_votes },
    PostPass { spec: SPEC_FINAL_DCE, run: pass_final_dce },
    PostPass { spec: pass_values::SPEC, run: |host, ctx, _| pass_values::run(host, ctx) },
    PostPass { spec: push_plan::SPEC, run: |host, ctx, _| push_plan::run(host, ctx) },
];

fn pass_seal_mem_meta(host: &mut HostModule, ctx: &PostCtx<'_>, _cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let robust = ctx.options.is_some_and(|o| o.robust_ssbo_loads);
    seal_mem_meta::run_with_robust(host, ctx, robust)
}

fn pass_lower_desc(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let r = lower_desc::run(host, ctx)?;
    if !r.is_identity() {
        cache.post_core_changed = true;
    }
    Ok(r)
}

fn pass_point_coord_round(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let r = point_coord_round::run(host, ctx)?;
    if !r.is_identity() {
        cache.post_core_changed = true;
    }
    Ok(r)
}

fn pass_lower_predicates(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let r = lower_predicates::run(host, ctx)?;
    if !r.is_identity() {
        cache.post_core_changed = true;
    }
    Ok(r)
}

fn pass_pick_report(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let r = pick_report::run(host, ctx)?;
    if !r.is_identity() {
        cache.post_core_changed = true;
    }
    Ok(r)
}

fn pass_simplify(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let r = simplify::run(host, ctx)?;
    if !r.is_identity() {
        cache.post_core_changed = true;
    }
    Ok(r)
}

fn pass_half_unpack(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let r = half_unpack::run(host, ctx)?;
    if !r.is_identity() {
        cache.post_core_changed = true;
    }
    Ok(r)
}

fn pass_coalesce_guards(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let r = coalesce_guards::run(host, ctx)?;
    if !r.is_identity() {
        cache.post_core_changed = true;
    }
    Ok(r)
}

fn pass_hoist_cse(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let (dom, children) = cache.dom_and_children(host);
    let r = cse_hoist::run_with_dom(host, ctx, dom, children)?;
    if !r.is_identity() {
        cache.post_core_changed = true;
    }
    Ok(r)
}

fn pass_loop_caps(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let policy = ctx.options.map_or(LoopPolicy::DEFAULT, |o| o.loops);
    let r = loop_caps::run_with_policy(host, ctx, policy)?;
    if !r.is_identity() {
        cache.post_core_changed = true;
    }
    Ok(r)
}

fn pass_remat_pressure(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let (dom, children) = cache.dom_and_children(host);
    let r = remat::run_with_dom(host, ctx, dom, children)?;
    if !r.is_identity() {
        cache.post_core_changed = true;
    }
    Ok(r)
}

fn pass_uniform_votes(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let blocks = host.module.blocks.len();
    let values = uniform_votes::run_with_dom(host, ctx, cache.dom(host));
    Ok(HostRemap::values_only(values, blocks))
}

fn pass_fp_facts(host: &mut HostModule, ctx: &PostCtx<'_>, _cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let contract = ctx.options.map_or(host.lowering_meta.fp.contract, |o| o.float);
    fp_facts::run_with_contract(host, ctx, contract)
}

fn pass_fp_home(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let r = fp_home::run(host, ctx)?;
    if !r.is_identity() {
        cache.post_core_changed = true;
    }
    Ok(r)
}

fn pass_fp_lower(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let entry_mode = match ctx.execution.fp32_mode {
        EntryFp32Mode::Unconstrained => host.lowering_meta.fp.entry_mode,
        mode => mode,
    };
    let cfg = match ctx.options {
        Some(opts) => fp_lower::FpLowerConfig::from_options(entry_mode, opts),
        None => fp_lower::FpLowerConfig::from_host_ctx(host, ctx),
    };
    let r = fp_lower::run_with_config(host, ctx, cfg, None)?;
    if !r.is_identity() {
        cache.post_core_changed = true;
    }
    Ok(r)
}

fn pass_saturate(host: &mut HostModule, _ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    cache.post_core_changed |= saturate::run(host)?;
    Ok(HostRemap::identity(host.module.values.len(), host.module.blocks.len()))
}

fn pass_core(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let blocks = host.module.blocks.len();
    let (dom, children) = cache.dom_and_children(host);
    let values = core_with_dom(host, ctx, dom, children)?;
    Ok(HostRemap::values_only(values, blocks))
}

fn pass_shfl_licm(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let blocks = host.module.blocks.len();
    let dom = cache.dom(host);
    let values = shfl_licm::run_with_dom(host, ctx, dom)?;
    if !values.is_identity() {
        cache.post_core_changed = true;
    }
    Ok(HostRemap::values_only(values, blocks))
}

fn pass_scratch_coalesce(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let blocks = host.module.blocks.len();
    let (dom, children) = cache.dom_and_children(host);
    let values = scratch_coalesce::run_with_dom(host, ctx, dom, children)?;
    if !values.is_identity() {
        cache.post_core_changed = true;
    }
    Ok(HostRemap::values_only(values, blocks))
}

fn pass_final_dce(host: &mut HostModule, ctx: &PostCtx<'_>, cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
    let blocks = host.module.blocks.len();
    let has_scratch_store = host.model == WaveModel::SplitExchange
        && host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::ScratchStore { .. })));
    // Off SplitExchange (or with no scratch stores) `dce(Final)` roots exactly what `dce(Core)` already swept.
    if !(has_scratch_store || cache.post_core_changed) {
        return Ok(HostRemap::identity(host.module.values.len(), blocks));
    }
    let values = dce(host, ctx, Roots::Final)?;
    Ok(HostRemap::values_only(values, blocks))
}

pub(in crate::v2) fn run_pipeline<O: Observer>(
    host: &mut HostModule,
    ctx: &PostCtx<'_>,
    runner: &mut PassRunner<'_, O>,
    pipeline: &[PostPass],
    run_optional: bool,
) -> Result<HostRemap, V2Error> {
    let mut remap = HostRemap::identity(host.module.values.len(), host.module.blocks.len());
    let mut origin: Vec<Option<ValueId>> = Vec::new();
    let mut dom_cache = PostDomCache::default();
    let mut ran_any = false;
    for pass in pipeline {
        let unwanted = pass.spec.name == push_plan::SPEC.name && !push_plan::wanted(ctx)
            || pass.spec.name == pick_report::SPEC.name && !pick_report::wanted(ctx)
            || pass.spec.name == pass_values::SPEC.name && !pass_values::wanted(host, ctx);
        if unwanted {
            continue;
        }
        let skip_untouched = pass.spec.name != SPEC_FP_HOME.name
            && pass.spec.name != coalesce_guards::SPEC.name
            && pass.spec.name != cse_hoist::SPEC.name
            && pass.spec.name != remat::SPEC.name
            && pass.spec.name != SPEC_FINAL_DCE.name;
        if pass.spec.kind == PassKind::Optional && (!run_optional || (skip_untouched && untouched(host, ctx))) {
            continue;
        }
        ran_any = true;
        let pass_ctx = PostCtx {
            origin: &origin,
            value_remap: Some(&remap.values),
            block_remap: Some(&remap.blocks),
            ..*ctx
        };
        let r = runner.run_host(&pass.spec, 0, host, |h| (pass.run)(h, &pass_ctx, &mut dom_cache))?;
        if r.values.old_len() != remap.values.new_len() {
            return Err(refuse(Phase::Wave, "post pass remap over a different module"));
        }
        if r.blocks.old_len() != remap.blocks.new_len() {
            return Err(refuse(Phase::Wave, "post pass block remap over a different module"));
        }
        if !r.blocks.is_identity() {
            dom_cache.invalidate();
        }
        if !r.is_identity() {
            remap = remap.compose(&r)?;
            if !remap.values.images.is_empty() {
                origin = inverse(&remap.values, host.module.values.len());
            } else {
                origin.clear();
            }
        }
    }
    saturate::report_open(host);
    // Every merge is done, so this judges each plain view by the users its load ends with.
    host.refresh_relaxed_views();
    if ran_any || !run_optional || cfg!(any(test, debug_assertions)) {
        host.verify()?;
    } else {
        host.verify_host_only()?;
    }
    Ok(remap)
}

pub(in crate::v2) fn run_observed<O: Observer>(
    host: &mut HostModule,
    ctx: &PostCtx<'_>,
    runner: &mut PassRunner<'_, O>,
    run_optional: bool,
) -> Result<HostRemap, V2Error> {
    run_pipeline(host, ctx, runner, POST_PIPELINE, run_optional)
}

#[cfg(test)]
pub(in crate::v2) fn run(host: &mut HostModule, ctx: &PostCtx<'_>) -> Result<crate::v2::host::PostRemap, V2Error> {
    let mut obs = ();
    let mut runner = PassRunner::new(&mut obs, 0, host.module.stage);
    run_observed(host, ctx, &mut runner, true).map(|r| r.values)
}
