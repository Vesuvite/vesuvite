use super::births;
use super::contracts::{Phase, V2Error};
use super::driver::Observer;
use super::dump;
use super::host::{HostModule, HostRemap};
use super::ir::Module;
use crate::HwStage;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PassKind {
    Required,
    Optional,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) struct PassSpec {
    pub name: &'static str,
    pub phase: Phase,
    pub kind: PassKind,
}

impl PassSpec {
    pub const fn required(name: &'static str, phase: Phase) -> Self {
        Self {
            name,
            phase,
            kind: PassKind::Required,
        }
    }

    pub const fn optional(name: &'static str, phase: Phase) -> Self {
        Self {
            name,
            phase,
            kind: PassKind::Optional,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassEvent {
    pub phase: Phase,
    pub pass: &'static str,
    pub round: u16,
    pub changed: bool,
    pub blocks_before: u32,
    pub blocks_after: u32,
    pub values_before: u32,
    pub values_after: u32,
    pub elapsed_us: u64,
}

pub type PassTiming = PassEvent;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassFailureDump {
    pub shader_hash: u64,
    pub stage: HwStage,
    pub phase: Phase,
    pub failing_pass: &'static str,
    pub round: u16,
    pub error: String,
    pub ir_before: String,
    pub ir_after: String,
}

fn parse_verify_flag(val: Option<&OsStr>, default: bool) -> bool {
    match val.and_then(OsStr::to_str) {
        Some(s) if s == "1" || s.eq_ignore_ascii_case("true") => true,
        Some(s) if s == "0" || s.eq_ignore_ascii_case("false") => false,
        _ => default,
    }
}

pub(in crate::v2) fn verify_each_pass_from_env() -> bool {
    static VERIFY: OnceLock<bool> = OnceLock::new();
    *VERIFY.get_or_init(|| {
        let default = cfg!(any(test, debug_assertions, feature = "diagnostics"));
        parse_verify_flag(
            std::env::var_os("VSV_V2_VERIFY_EACH_PASS").as_deref(),
            default,
        )
    })
}

pub(in crate::v2) fn dump_on_fail_dir_from_env() -> Option<&'static Path> {
    static DUMP_DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DUMP_DIR
        .get_or_init(|| {
            std::env::var_os("VSV_V2_DUMP_ON_FAIL")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .as_deref()
}

fn open_tracy_zone(name: &'static str) -> vesuvite_tracy::Zone {
    if !vesuvite_tracy::connected() {
        return vesuvite_tracy::Zone::off();
    }
    match name {
        "post::core_fold_gvn" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("post::core_fold_gvn")),
        "post::shfl_licm" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("post::shfl_licm")),
        "post::scratch_coalesce" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("post::scratch_coalesce")),
        "post::final_dce" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("post::final_dce")),
        "post::seal_mem_meta" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("post::seal_mem_meta")),
        "post::lower_desc" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("post::lower_desc")),
        "post::point_coord_round" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("post::point_coord_round")),
        "post::fp_facts" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("post::fp_facts")),
        "post::fp_home" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("post::fp_home")),
        "post::saturate" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("post::saturate")),
        "post::fp_lower" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("post::fp_lower")),
        "post::lower_predicates" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("post::lower_predicates")),
        "post::image_guard_coalesce" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("post::image_guard_coalesce")),
        "post::loop_caps" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("post::loop_caps")),
        "post::hoist_cse" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("post::hoist_cse")),
        "opt::mem2reg_init_zero" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::mem2reg_init_zero")),
        "opt::fast_local_fold" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::fast_local_fold")),
        "opt::empty_masks" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::empty_masks")),
        "opt::prune_empty_skips" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::prune_empty_skips")),
        "opt::mem2reg" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::mem2reg")),
        "opt::reconstruct_split_masks" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::reconstruct_split_masks")),
        "opt::algebraic_fold" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::algebraic_fold")),
        "opt::fold_predicated_mask_any" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::fold_predicated_mask_any")),
        "opt::specialize_select_arms" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::specialize_select_arms")),
        "opt::specialize_lane_bounded_arms" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::specialize_lane_bounded_arms")),
        "opt::gvn" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::gvn")),
        "opt::pre_hoist" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::pre_hoist")),
        "opt::demand_mask" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::demand_mask")),
        "opt::split_scalar_loads" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::split_scalar_loads")),
        "opt::dce" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::dce")),
        "opt::elide_masked_selects" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::elide_masked_selects")),
        "opt::discharge_refused" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::discharge_refused")),
        "opt::if_convert_diamonds" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::if_convert_diamonds")),
        "opt::waterfall" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::waterfall")),
        "opt::elide_skip_branches" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::elide_skip_branches")),
        "opt::merge_chains" => vesuvite_tracy::Zone::at(vesuvite_tracy::location!("opt::merge_chains")),
        _ => vesuvite_tracy::Zone::named(name),
    }
}

pub(in crate::v2) struct PassRunner<'a, O: Observer> {
    obs: &'a mut O,
    shader_hash: u64,
    stage: HwStage,
    verify_each_pass: bool,
    dump_dir: Option<PathBuf>,
}

impl<'a, O: Observer> PassRunner<'a, O> {
    pub(in crate::v2) fn shader_hash(&self) -> u64 {
        self.shader_hash
    }

    pub(in crate::v2) fn new(obs: &'a mut O, shader_hash: u64, stage: HwStage) -> Self {
        Self {
            obs,
            shader_hash,
            stage,
            verify_each_pass: verify_each_pass_from_env(),
            dump_dir: dump_on_fail_dir_from_env().map(Path::to_path_buf),
        }
    }

    #[cfg(test)]
    pub(in crate::v2) fn with_controls(
        obs: &'a mut O,
        shader_hash: u64,
        stage: HwStage,
        verify_each_pass: bool,
        dump_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            obs,
            shader_hash,
            stage,
            verify_each_pass,
            dump_dir,
        }
    }

    fn handle_failure(
        &mut self,
        spec: &PassSpec,
        round: u16,
        err: V2Error,
        dump_enabled: bool,
        ir_before: Option<String>,
        ir_after: impl FnOnce() -> String,
    ) -> V2Error {
        let err = err.with_pass(spec.name);
        if dump_enabled {
            let dump = PassFailureDump {
                shader_hash: self.shader_hash,
                stage: self.stage,
                phase: spec.phase,
                failing_pass: spec.name,
                round,
                error: format!("{err:?}"),
                ir_before: ir_before.unwrap_or_default(),
                ir_after: ir_after(),
            };
            self.obs.on_pass_failure(&dump);
            if let Some(dir) = &self.dump_dir {
                let _ = dump::write_failure_dump(dir, &dump);
            }
        }
        err
    }

    #[allow(dead_code, reason = "Wave B1-opt-runner seam")]
    pub(in crate::v2) fn run_guest(
        &mut self,
        spec: &PassSpec,
        round: u16,
        module: &mut Module,
        f: impl FnOnce(&mut Module) -> Result<bool, V2Error>,
    ) -> Result<bool, V2Error> {
        let f = |m: &mut Module| births::during(spec.name, m, |m| m.values.len(), f);
        let observe = O::RECORDS_PASSES
            || tracing::enabled!(tracing::Level::TRACE)
            || vesuvite_tracy::connected();
        let dump_enabled = O::DUMPS_ON_FAIL || self.dump_dir.is_some();
        if !observe && !self.verify_each_pass && !dump_enabled {
            return f(module).map_err(|e| e.with_pass(spec.name));
        }

        let ir_before = dump_enabled.then(|| dump::format_module_compact(module));
        let blocks_before = module.blocks.len() as u32;
        let values_before = module.values.len() as u32;
        let span = if observe && tracing::enabled!(tracing::Level::TRACE) {
            Some(tracing::trace_span!(
                "v2.pass",
                phase = ?spec.phase,
                pass = spec.name,
                round,
                changed = tracing::field::Empty,
                elapsed_us = tracing::field::Empty,
            ))
        } else {
            None
        };
        let _enter = span.as_ref().map(tracing::Span::enter);
        let _zone = if observe {
            open_tracy_zone(spec.name)
        } else {
            vesuvite_tracy::Zone::off()
        };
        let start = observe.then(Instant::now);

        let changed = match f(module) {
            Ok(changed) => {
                if self.verify_each_pass
                    && let Err(error) = module.verify()
                {
                    let err = V2Error::PassInvalid {
                        phase: spec.phase,
                        pass: spec.name,
                        round,
                        error,
                    };
                    return Err(self.handle_failure(
                        spec,
                        round,
                        err,
                        dump_enabled,
                        ir_before,
                        || dump::format_module_compact(module),
                    ));
                }
                changed
            }
            Err(err) => {
                return Err(self.handle_failure(
                    spec,
                    round,
                    err,
                    dump_enabled,
                    ir_before,
                    || dump::format_module_compact(module),
                ));
            }
        };

        if observe {
            let elapsed_us = start
                .map_or(0, |t| u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX));
            if let Some(s) = &span {
                s.record("changed", changed);
                s.record("elapsed_us", elapsed_us);
            }
            self.obs.pass_event(&PassEvent {
                phase: spec.phase,
                pass: spec.name,
                round,
                changed,
                blocks_before,
                blocks_after: module.blocks.len() as u32,
                values_before,
                values_after: module.values.len() as u32,
                elapsed_us,
            });
        }
        Ok(changed)
    }

    pub(in crate::v2) fn run_host(
        &mut self,
        spec: &PassSpec,
        round: u16,
        host: &mut HostModule,
        f: impl FnOnce(&mut HostModule) -> Result<HostRemap, V2Error>,
    ) -> Result<HostRemap, V2Error> {
        let f = |h: &mut HostModule| births::during(spec.name, h, |h| h.module.values.len(), f);
        let observe = O::RECORDS_PASSES
            || tracing::enabled!(tracing::Level::TRACE)
            || vesuvite_tracy::connected();
        let dump_enabled = O::DUMPS_ON_FAIL || self.dump_dir.is_some();
        if !observe && !self.verify_each_pass && !dump_enabled {
            return f(host).map_err(|e| e.with_pass(spec.name));
        }

        let ir_before = dump_enabled.then(|| dump::format_host_compact(host));
        let blocks_before = host.module.blocks.len() as u32;
        let values_before = host.module.values.len() as u32;
        let span = if observe && tracing::enabled!(tracing::Level::TRACE) {
            Some(tracing::trace_span!(
                "v2.pass",
                phase = ?spec.phase,
                pass = spec.name,
                round,
                changed = tracing::field::Empty,
                elapsed_us = tracing::field::Empty,
            ))
        } else {
            None
        };
        let _enter = span.as_ref().map(tracing::Span::enter);
        let _zone = if observe {
            open_tracy_zone(spec.name)
        } else {
            vesuvite_tracy::Zone::off()
        };
        let start = observe.then(Instant::now);

        let remap = match f(host) {
            Ok(remap) => {
                if self.verify_each_pass
                    && let Err(err) = host.verify()
                {
                    let err = match err {
                        V2Error::Invalid(error) => V2Error::PassInvalid {
                            phase: spec.phase,
                            pass: spec.name,
                            round,
                            error,
                        },
                        other => other.with_pass(spec.name),
                    };
                    return Err(self.handle_failure(
                        spec,
                        round,
                        err,
                        dump_enabled,
                        ir_before,
                        || dump::format_host_compact(host),
                    ));
                }
                remap
            }
            Err(err) => {
                return Err(self.handle_failure(
                    spec,
                    round,
                    err,
                    dump_enabled,
                    ir_before,
                    || dump::format_host_compact(host),
                ));
            }
        };

        if observe {
            let changed = !remap.is_identity();
            let elapsed_us = start
                .map_or(0, |t| u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX));
            if let Some(s) = &span {
                s.record("changed", changed);
                s.record("elapsed_us", elapsed_us);
            }
            self.obs.pass_event(&PassEvent {
                phase: spec.phase,
                pass: spec.name,
                round,
                changed,
                blocks_before,
                blocks_after: host.module.blocks.len() as u32,
                values_before,
                values_after: host.module.values.len() as u32,
                elapsed_us,
            });
        }
        Ok(remap)
    }

    #[allow(dead_code, reason = "Wave B1-opt-runner seam")]
    pub(in crate::v2) fn fixpoint(
        &mut self,
        loop_name: &'static str,
        max_rounds: u16,
        mut body: impl FnMut(u16, &mut Self) -> Result<bool, V2Error>,
    ) -> Result<u16, V2Error> {
        let span = if tracing::enabled!(tracing::Level::TRACE) {
            Some(tracing::trace_span!(
                "v2.fixpoint",
                loop_name,
                max_rounds,
                rounds_run = tracing::field::Empty,
            ))
        } else {
            None
        };
        let _enter = span.as_ref().map(tracing::Span::enter);
        let mut rounds_run = 0u16;
        for round in 0..max_rounds {
            rounds_run = round + 1;
            if !body(round, self)? {
                break;
            }
        }
        if let Some(s) = &span {
            s.record("rounds_run", rounds_run);
        }
        Ok(rounds_run)
    }
}

#[cfg(test)]
mod tests {
    use super::super::contracts::{WavePlan, refuse};
    use super::super::ir::{Invalid, Op, Ty, ValueId, Width};
    use super::super::wave::build::{Build, caps, options};
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Default)]
    struct RecordingObs {
        events: Vec<PassEvent>,
        dumps: Vec<PassFailureDump>,
    }

    impl Observer for RecordingObs {
        const RECORDS_PASSES: bool = true;
        const DUMPS_ON_FAIL: bool = true;

        fn pass_event(&mut self, event: &PassEvent) {
            self.events.push(*event);
        }

        fn on_pass_failure(&mut self, dump: &PassFailureDump) {
            self.dumps.push(dump.clone());
        }
    }

    fn temp_test_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("vesuvite_v2_pass_{tag}_{}_{id}", std::process::id()))
    }

    fn make_valid_host() -> HostModule {
        let b1 = Build::cs(Width::W32, [64, 1, 1]);
        let b2 = Build::cs(Width::W32, [64, 1, 1]);
        let plan = WavePlan::lower(&super::super::wave::Wave, b1.m, options(caps(Width::W32, true)))
            .expect("minimal cs lowers");
        super::super::wave::lower::lower(b2.m, plan.execution(), plan.route())
            .expect("minimal host lowers")
    }

    #[test]
    fn parse_verify_flag_respects_values_and_defaults() {
        assert!(parse_verify_flag(Some(OsStr::new("1")), false));
        assert!(parse_verify_flag(Some(OsStr::new("true")), false));
        assert!(parse_verify_flag(Some(OsStr::new("TRUE")), false));
        assert!(!parse_verify_flag(Some(OsStr::new("0")), true));
        assert!(!parse_verify_flag(Some(OsStr::new("false")), true));
        assert!(!parse_verify_flag(Some(OsStr::new("FALSE")), true));
        assert!(parse_verify_flag(None, true));
        assert!(!parse_verify_flag(None, false));
        assert!(parse_verify_flag(Some(OsStr::new("maybe")), true));
        assert!(!parse_verify_flag(Some(OsStr::new("")), false));
    }

    #[test]
    fn run_guest_catches_invalid_ir_with_pass_invalid() {
        let mut m = Build::cs(Width::W32, [64, 1, 1]).m;
        let mut obs = ();
        let mut runner = PassRunner::with_controls(&mut obs, 0x1234, HwStage::Cs, true, None);
        let spec = PassSpec::optional("opt::corrupt_guest", Phase::Optimize);
        let err = runner
            .run_guest(&spec, 2, &mut m, |m| {
                m.blocks[0].instructions.push(ValueId(999));
                Ok(true)
            })
            .unwrap_err();
        assert!(
            matches!(
                err,
                V2Error::PassInvalid {
                    phase: Phase::Optimize,
                    pass: "opt::corrupt_guest",
                    round: 2,
                    error: Invalid::Value(ValueId(999)),
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn run_guest_fast_path_stamps_refusal_pass() {
        let mut m = Build::cs(Width::W32, [64, 1, 1]).m;
        let mut obs = ();
        let mut runner = PassRunner::with_controls(&mut obs, 0, HwStage::Cs, false, None);
        let spec = PassSpec::required("opt::refuse_fast", Phase::Optimize);
        let err = runner
            .run_guest(&spec, 0, &mut m, |_| Err(refuse(Phase::Optimize, "boom")))
            .unwrap_err();
        match err {
            V2Error::Refused(r) => {
                assert_eq!(r.pass, Some("opt::refuse_fast"));
                assert_eq!(r.obligation, "boom");
            }
            other => panic!("expected Refused, got {other:?}"),
        }
    }

    #[test]
    fn run_host_catches_invalid_ir_and_host_refusal() {
        let mut host = make_valid_host();
        let mut obs = ();
        let mut runner = PassRunner::with_controls(&mut obs, 0x5678, HwStage::Cs, true, None);
        let spec = PassSpec::optional("post::corrupt_host", Phase::Wave);
        let err = runner
            .run_host(&spec, 1, &mut host, |h| {
                h.module.blocks[0].instructions.push(ValueId(999));
                Ok(HostRemap::identity(h.module.values.len(), h.module.blocks.len()))
            })
            .unwrap_err();
        assert!(
            matches!(
                err,
                V2Error::PassInvalid {
                    phase: Phase::Wave,
                    pass: "post::corrupt_host",
                    round: 1,
                    error: Invalid::Value(ValueId(999)),
                }
            ),
            "{err:?}"
        );

        let mut host2 = make_valid_host();
        let spec2 = PassSpec::required("post::bad_chunks", Phase::Wave);
        let err2 = runner
            .run_host(&spec2, 0, &mut host2, |h| {
                h.chunks = 99;
                Ok(HostRemap::identity(h.module.values.len(), h.module.blocks.len()))
            })
            .unwrap_err();
        match err2 {
            V2Error::Refused(r) => assert_eq!(r.pass, Some("post::bad_chunks")),
            other => panic!("expected Refused with pass, got {other:?}"),
        }
    }

    #[test]
    fn dump_on_fail_writes_atomic_json_with_zero_tmp_leaks() {
        let dir = temp_test_dir("dump");
        let mut m = Build::cs(Width::W32, [64, 1, 1]).m;
        let mut obs = RecordingObs::default();
        let mut runner = PassRunner::with_controls(
            &mut obs,
            0xdead_beef_cafe_babe,
            HwStage::Cs,
            true,
            Some(dir.clone()),
        );
        let spec = PassSpec::optional("opt::bad_pass", Phase::Optimize);
        let _ = runner
            .run_guest(&spec, 4, &mut m, |m| {
                m.blocks[0].instructions.push(ValueId(777));
                Ok(true)
            })
            .unwrap_err();

        assert_eq!(obs.dumps.len(), 1);
        assert_eq!(obs.dumps[0].shader_hash, 0xdead_beef_cafe_babe);
        assert_eq!(obs.dumps[0].failing_pass, "opt::bad_pass");
        assert_eq!(obs.dumps[0].round, 4);
        assert!(!obs.dumps[0].ir_before.is_empty());
        assert!(obs.dumps[0].ir_after.contains("v777 <out-of-range>"));

        let entries: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(entries.len(), 1, "expected exactly 1 json dump: {entries:?}");
        assert!(
            entries
                .iter()
                .all(|p| p.extension().and_then(OsStr::to_str) == Some("json")),
            "leftover non-json/tmp files: {entries:?}"
        );
        let file_name = entries[0].file_name().and_then(OsStr::to_str).unwrap();
        assert!(
            file_name.contains("_Cs_"),
            "dump filename must include stage to prevent cross-stage overwrites: {file_name}"
        );
        let content = std::fs::read_to_string(&entries[0]).unwrap();
        assert!(content.contains("\"shader_hash\": \"0xdeadbeefcafebabe\""), "{content}");
        assert!(content.contains("\"stage\": \"Cs\""), "{content}");
        assert!(content.contains("\"phase\": \"Optimize\""), "{content}");
        assert!(content.contains("\"failing_pass\": \"opt::bad_pass\""), "{content}");
        assert!(content.contains("\"round\": 4"), "{content}");
        assert!(
            content.contains(r#""error": "PassInvalid { phase: Optimize, pass: \"opt::bad_pass\", round: 4, error: Value(ValueId(777)) }""#),
            "{content}"
        );
        assert!(content.contains("\"ir_before\": \""), "{content}");
        assert!(content.contains("v777 <out-of-range>"), "{content}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fixpoint_bounds_rounds_and_records_pass_events() {
        let mut b = Build::cs(Width::W32, [64, 1, 1]);
        let mut obs = RecordingObs::default();
        let spec = PassSpec::optional("opt::step", Phase::Optimize);
        let rounds = {
            let mut runner = PassRunner::with_controls(&mut obs, 0, HwStage::Cs, true, None);
            runner
                .fixpoint("opt.converge", 5, |round, r| {
                    r.run_guest(&spec, round, &mut b.m, |m| {
                        if round < 2 {
                            let id = ValueId(m.values.len() as u32);
                            m.values.push(super::super::ir::Value {
                                offset: 0,
                                ty: Ty::U32,
                                op: Op::Bits(u64::from(round)),
                                guard: None,
                            });
                            m.blocks[0].instructions.push(id);
                            Ok(true)
                        } else {
                            Ok(false)
                        }
                    })
                })
                .unwrap()
        };
        assert_eq!(rounds, 3);
        assert_eq!(obs.events.len(), 3);
        assert_eq!(obs.events[0].round, 0);
        assert!(obs.events[0].changed);
        assert_eq!(obs.events[0].values_after, obs.events[0].values_before + 1);
        assert_eq!(obs.events[1].round, 1);
        assert!(obs.events[1].changed);
        assert_eq!(obs.events[2].round, 2);
        assert!(!obs.events[2].changed);
        assert_eq!(obs.events[2].values_after, obs.events[2].values_before);

        let capped = {
            let mut runner = PassRunner::with_controls(&mut obs, 0, HwStage::Cs, true, None);
            runner
                .fixpoint("opt.capped", 2, |round, r| {
                    r.run_guest(&spec, round, &mut b.m, |_| Ok(true))
                })
                .unwrap()
        };
        assert_eq!(capped, 2);
        assert_eq!(obs.events.len(), 5);
    }
}
