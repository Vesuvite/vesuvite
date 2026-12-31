use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use super::capture::*;
use super::catalog::*;
use super::types::*;
use super::vk_device::write_atomic_0600;

pub const MAX_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;

pub fn golden_manifest_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(GOLDEN_MANIFEST_REL_PATH)
}

pub fn load_golden_manifest(path: &Path) -> Result<GoldenManifest, String> {
    let bytes = read_file_bounded(path, MAX_MANIFEST_BYTES, None)?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|e| format!("golden manifest {} is not UTF-8: {e}", path.display()))?;
    GoldenManifest::from_json(text).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn validate_manifest_write_size(len: usize) -> Result<(), String> {
    if len as u64 > MAX_MANIFEST_BYTES {
        return Err(format!(
            "golden manifest serializes to {len} bytes, above the {MAX_MANIFEST_BYTES}-byte ceiling the loader enforces"
        ));
    }
    Ok(())
}

pub fn write_golden_manifest_atomic(path: &Path, manifest: &GoldenManifest) -> Result<(), String> {
    manifest.validate()?;
    let json = manifest.to_json()?;
    validate_manifest_write_size(json.len())?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .map_err(|e| format!("create {}: {e}", parent.display()))?;
    write_atomic_0600(path, json.as_bytes())
        .map_err(|e| format!("write golden manifest {}: {e}", path.display()))
}

pub fn expected_translation_switches() -> BTreeMap<String, Option<String>> {
    vesuvite_shader::SWITCHES
        .iter()
        .map(|&name| (name.to_owned(), (name == ENV_LOOP_REPORT).then(|| "1".to_owned())))
        .collect()
}

fn pinned_file(byte_len: u64, sha256: &str) -> PinnedFileManifest {
    PinnedFileManifest {
        byte_len,
        sha256: sha256.to_owned(),
    }
}

pub fn expected_pinned_inputs() -> PinnedInputsManifest {
    PinnedInputsManifest {
        captures: [LIVE_CAPTURE_1797237485, LIVE_CAPTURE_1797237527]
            .into_iter()
            .map(|c| (c.name.to_owned(), pinned_file(c.byte_len, c.sha256)))
            .collect(),
        shader_catalog: pinned_file(PINNED_SHADERS_CATALOG_BYTES, PINNED_SHADERS_CATALOG_SHA256),
        pipeline_catalog: pinned_file(
            PINNED_PIPELINES_CATALOG_BYTES,
            PINNED_PIPELINES_CATALOG_SHA256,
        ),
        strict_limits: StrictLimitsManifest {
            max_compressed_bytes: LIVE_CAPTURE_STRICT_LIMITS.max_compressed_bytes,
            max_inflated_bytes: LIVE_CAPTURE_STRICT_LIMITS.max_inflated_bytes,
            max_retained_blob_bytes: LIVE_CAPTURE_STRICT_LIMITS.max_retained_blob_bytes,
            max_decoded_mem_bytes: LIVE_CAPTURE_STRICT_LIMITS.max_decoded_mem_bytes,
            require_footer: LIVE_CAPTURE_STRICT_LIMITS.require_footer,
        },
    }
}

fn present_on_every_target(
    results: &BTreeMap<(CaseId, TargetId), CaseExecutionResult>,
    id: &CaseId,
) -> bool {
    REQUIRED_TARGETS
        .iter()
        .all(|&target| results.contains_key(&(id.clone(), target)))
}

fn changed_on_every_target(
    results: &BTreeMap<(CaseId, TargetId), CaseExecutionResult>,
    id: &CaseId,
) -> bool {
    REQUIRED_TARGETS.iter().all(|&target| {
        results
            .get(&(id.clone(), target))
            .is_some_and(|r| r.changed_from_baseline)
    })
}

pub fn select_stratified_cache_witnesses(
    plan: &FrozenCoveragePlan,
    results: &BTreeMap<(CaseId, TargetId), CaseExecutionResult>,
) -> Result<BTreeMap<StageCombo, CaseId>, String> {
    let mut by_combo: BTreeMap<StageCombo, BTreeSet<&CaseId>> = BTreeMap::new();
    for sample in &plan.admitted {
        by_combo
            .entry(sample.candidate.stage_combo)
            .or_default()
            .insert(&sample.candidate.case_id);
    }
    let mut witnesses = BTreeMap::new();
    let mut errors = Vec::new();
    for (combo, ids) in by_combo {
        let picked = ids
            .iter()
            .copied()
            .find(|id| changed_on_every_target(results, id))
            .or_else(|| ids.iter().copied().find(|id| present_on_every_target(results, id)));
        match picked {
            Some(id) => {
                witnesses.insert(combo, id.clone());
            }
            None => errors.push(format!(
                "stage combo {} has no admitted case with execution results on all of {REQUIRED_TARGETS:?}",
                combo.as_str()
            )),
        }
    }
    if witnesses.is_empty()
        || !witnesses
            .values()
            .any(|id| changed_on_every_target(results, id))
    {
        errors.push(format!(
            "no admitted stage combo has a cache witness with changed_from_baseline on all of {REQUIRED_TARGETS:?}"
        ));
    }
    if errors.is_empty() {
        Ok(witnesses)
    } else {
        Err(errors.join("; "))
    }
}

pub fn build_golden_manifest(
    plan: &FrozenCoveragePlan,
    results: &BTreeMap<(CaseId, TargetId), CaseExecutionResult>,
    witnesses: BTreeMap<StageCombo, CaseId>,
    loop_report_instrumented: bool,
    loop_limit: u32,
) -> Result<GoldenManifest, String> {
    let mut errors = Vec::new();
    if !loop_report_instrumented {
        errors.push("golden manifest requires loop_report_instrumented == true".to_owned());
    }
    if loop_limit != vesuvite_shader::emit::DEFAULT_LOOP_LIMIT {
        errors.push(format!(
            "loop_limit {loop_limit} != DEFAULT_LOOP_LIMIT {}",
            vesuvite_shader::emit::DEFAULT_LOOP_LIMIT
        ));
    }
    let mut cases = BTreeMap::new();
    let mut admitted_ids = BTreeSet::new();
    for sample in &plan.admitted {
        let id = &sample.candidate.case_id;
        admitted_ids.insert(id.clone());
        let mut targets = BTreeMap::new();
        for target in REQUIRED_TARGETS {
            let Some(result) = results.get(&(id.clone(), target)) else {
                errors.push(format!("{id} on {target}: no execution result"));
                continue;
            };
            for (flag, name) in [
                (result.repeats_matched, "repeats_matched"),
                (result.loop_report_zero, "loop_report_zero"),
                (result.faults_zero, "faults_zero"),
                (result.loop_report_instrumented, "loop_report_instrumented"),
            ] {
                if !flag {
                    errors.push(format!("{id} on {target}: {name} is false"));
                }
            }
            targets.insert(
                target,
                GoldenTargetEntry {
                    output_blake3: result.output_blake3.clone(),
                    total_output_bytes: result.total_output_bytes,
                    stage_waves: result.stage_waves.clone(),
                },
            );
        }
        cases.insert(
            id.clone(),
            GoldenCaseEntry {
                stage_combo: sample.candidate.stage_combo,
                targets,
            },
        );
    }
    for (id, target) in results.keys() {
        if !admitted_ids.contains(id) {
            errors.push(format!("{id} on {target}: result for a case that is not admitted"));
        }
    }
    let mut cases_by_combo: BTreeMap<StageCombo, Vec<&CaseId>> = BTreeMap::new();
    for (id, c) in &cases {
        cases_by_combo.entry(c.stage_combo).or_default().push(id);
    }
    for (&combo, combo_ids) in &cases_by_combo {
        let combo_has_change = combo_ids
            .iter()
            .any(|id| changed_on_every_target(results, id));
        match witnesses.get(&combo) {
            None => errors.push(format!("no cache witness for stage combo {}", combo.as_str())),
            Some(id) if combo_has_change && !changed_on_every_target(results, id) => {
                errors.push(format!(
                    "cache witness {id} for {} is not changed_from_baseline on every target",
                    combo.as_str()
                ))
            }
            Some(_) => {}
        }
    }
    if !witnesses
        .values()
        .any(|id| changed_on_every_target(results, id))
    {
        errors.push(
            "at least one cache witness must be changed_from_baseline on every target".to_owned(),
        );
    }
    if let Some(combo) = witnesses.keys().find(|c| !cases_by_combo.contains_key(c)) {
        errors.push(format!("cache witness for non-admitted stage combo {}", combo.as_str()));
    }
    if !errors.is_empty() {
        return Err(errors.join("; "));
    }
    let manifest = GoldenManifest {
        schema_version: GOLDEN_MANIFEST_SCHEMA_VERSION,
        pinned_inputs: expected_pinned_inputs(),
        translation_switches: expected_translation_switches(),
        loop_report_instrumented,
        loop_limit,
        admission_summary: AdmissionSummaryManifest::from_dispositions(&plan.dispositions),
        dispositions: plan.dispositions.clone(),
        cache_witness_ids: witnesses,
        cases,
    };
    manifest.validate()?;
    Ok(manifest)
}

#[cfg(test)]
pub mod test_fixtures {
    use vesuvite_perf_format::v1::ShaderStageKind;

    use super::*;

    pub struct Fixture {
        pub plan: FrozenCoveragePlan,
        pub results: BTreeMap<(CaseId, TargetId), CaseExecutionResult>,
        pub witnesses: BTreeMap<StageCombo, CaseId>,
        pub cs_unchanged_on_w32: CaseId,
        pub cs_witness: CaseId,
        pub vs_ps: CaseId,
        pub excluded: CaseId,
    }

    pub fn wave_evidence(combo: StageCombo, target: TargetId) -> BTreeMap<StageRole, StageWaveEvidence> {
        let wave = target.expected_wave();
        match combo {
            StageCombo::Compute => BTreeMap::from([(
                StageRole::Compute,
                StageWaveEvidence::Pinned {
                    wave,
                    full_subgroups: true,
                },
            )]),
            _ => combo
                .roles()
                .iter()
                .map(|&role| (role, StageWaveEvidence::FixedHardware { wave }))
                .collect(),
        }
    }

    pub fn result_for(
        id: &CaseId,
        combo: StageCombo,
        target: TargetId,
        changed: bool,
    ) -> CaseExecutionResult {
        CaseExecutionResult {
            case_id: id.clone(),
            target,
            stage_waves: wave_evidence(combo, target),
            output_blake3: blake3::hash(format!("{id}/{target}").as_bytes())
                .to_hex()
                .to_string(),
            total_output_bytes: 256,
            changed_from_baseline: changed,
            repeats_matched: true,
            loop_report_zero: true,
            faults_zero: true,
            loop_report_instrumented: true,
            recorded: None,
        }
    }

    fn admitted_sample(
        id: &CaseId,
        combo: StageCombo,
        stage_hashes: Vec<(StageRole, u64)>,
    ) -> AdmittedSample {
        AdmittedSample {
            candidate: Stage1Candidate {
                case_id: id.clone(),
                capture_index: 0,
                capture_tag: "cap0".into(),
                capture_sample_ordinal: 0,
                pipeline_id: 1,
                stage_combo: combo,
                dispatch_kind: 1,
                stage_hashes,
                quad_mask_needed: false,
                dual_src_blend: false,
                rect_list_gs_needed: false,
                graphics_state: None,
                viewport_extent: None,
                heap_layout: ReplayHeapLayout::default(),
            },
            validated_dispatch: match combo {
                StageCombo::Compute => ValidatedDispatch::ComputeDirect { groups: [1, 1, 1] },
                StageCombo::MeshPixel | StageCombo::MeshOnly => ValidatedDispatch::Mesh { groups: [1, 1, 1] },
                StageCombo::VertexPixel | StageCombo::VertexOnly => ValidatedDispatch::Draw {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
            },
            output_count: 1,
            resolved_depth_format_by_target: BTreeMap::new(),
        }
    }

    pub fn fixture() -> Fixture {
        let cs_unchanged_on_w32 = CaseId::new("cap0", &[(ShaderStageKind::Compute, 0x10)], 0);
        let cs_witness = CaseId::new("cap0", &[(ShaderStageKind::Compute, 0x11)], 0);
        let vs_ps = CaseId::new(
            "cap0",
            &[(ShaderStageKind::Vertex, 0x20), (ShaderStageKind::Pixel, 0x21)],
            0,
        );
        let excluded = CaseId::new("cap0", &[(ShaderStageKind::Compute, 0x30)], 0);
        let admitted = [
            (&cs_unchanged_on_w32, StageCombo::Compute, vec![(StageRole::Compute, 0x10)]),
            (&cs_witness, StageCombo::Compute, vec![(StageRole::Compute, 0x11)]),
            (
                &vs_ps,
                StageCombo::VertexPixel,
                vec![(StageRole::Vertex, 0x20), (StageRole::Pixel, 0x21)],
            ),
        ];
        let mut dispositions = BTreeMap::new();
        for (id, combo, _) in &admitted {
            dispositions.insert(
                (*id).clone(),
                SampleDisposition::Admitted {
                    stage_combo: *combo,
                    dispatch_kind: "Dispatch".into(),
                },
            );
        }
        dispositions.insert(
            excluded.clone(),
            SampleDisposition::Excluded {
                reason: ExclusionReason::UnsupportedBindingKind,
            },
        );
        let mut results = BTreeMap::new();
        for (id, combo, _) in &admitted {
            for target in REQUIRED_TARGETS {
                let changed = !(**id == cs_unchanged_on_w32 && target == TargetId::RadvW32);
                results.insert(((*id).clone(), target), result_for(id, *combo, target, changed));
            }
        }
        let samples = admitted
            .iter()
            .map(|(id, combo, hashes)| admitted_sample(id, *combo, hashes.clone()))
            .collect();
        let mut plan = FrozenCoveragePlan::from_parts(dispositions, samples, BTreeMap::new())
            .expect("fixture plan is consistent");
        let witnesses =
            select_stratified_cache_witnesses(&plan, &results).expect("fixture has witnesses");
        plan.cache_witness_ids = witnesses.clone();
        Fixture {
            plan,
            results,
            witnesses,
            cs_unchanged_on_w32,
            cs_witness,
            vs_ps,
            excluded,
        }
    }

    pub fn fixture_manifest(fx: &Fixture) -> GoldenManifest {
        build_golden_manifest(
            &fx.plan,
            &fx.results,
            fx.witnesses.clone(),
            true,
            vesuvite_shader::emit::DEFAULT_LOOP_LIMIT,
        )
        .expect("fixture manifest builds")
    }
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::test_fixtures::*;
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("time")
                .as_nanos();
            Self(std::env::temp_dir().join(format!(
                "veprof_manifest_{tag}_{}_{nonce}",
                std::process::id()
            )))
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn golden_manifest_path_is_under_the_crate_manifest_dir() {
        let path = golden_manifest_path();
        assert!(path.starts_with(env!("CARGO_MANIFEST_DIR")));
        assert!(path.ends_with(GOLDEN_MANIFEST_REL_PATH));
    }

    #[test]
    fn checked_in_golden_manifest_is_valid_and_matches_pins() {
        let manifest = load_golden_manifest(&golden_manifest_path())
            .unwrap_or_else(|e| panic!("checked-in golden manifest: {e}"));
        manifest.validate().unwrap();
        assert_eq!(manifest.pinned_inputs, expected_pinned_inputs());
        assert_eq!(manifest.translation_switches, expected_translation_switches());
        assert!(manifest.loop_report_instrumented);
        assert_eq!(manifest.loop_limit, vesuvite_shader::emit::DEFAULT_LOOP_LIMIT);
        assert!(!manifest.cases.is_empty());
    }

    #[test]
    fn write_golden_manifest_never_unlinks_a_foreign_file_next_to_it() {
        let dir = TempDir::new("foreign");
        fs::create_dir_all(&dir.0).unwrap();
        let path = dir.0.join("golden_manifest.json");
        let foreign = dir.0.join(".golden_manifest.json.tmp.foreign");
        fs::write(&foreign, b"someone else's").unwrap();
        write_golden_manifest_atomic(&path, &fixture_manifest(&fixture())).unwrap();
        assert_eq!(fs::read(&foreign).unwrap(), b"someone else's");
        let mut names: Vec<_> = fs::read_dir(&dir.0).unwrap().map(|e| e.unwrap().file_name()).collect();
        names.sort();
        assert_eq!(names, [std::ffi::OsString::from(".golden_manifest.json.tmp.foreign"), "golden_manifest.json".into()]);
    }

    #[test]
    fn expected_translation_switches_cover_every_switch_and_only_pin_loop_report() {
        let switches = expected_translation_switches();
        assert_eq!(switches.len(), vesuvite_shader::SWITCHES.len());
        for &name in vesuvite_shader::SWITCHES {
            let want = (name == ENV_LOOP_REPORT).then(|| "1".to_owned());
            assert_eq!(switches.get(name), Some(&want), "{name}");
        }
    }

    #[test]
    fn expected_pinned_inputs_match_the_pinned_constants() {
        let pinned = expected_pinned_inputs();
        assert_eq!(pinned.captures.len(), 2);
        for cap in [LIVE_CAPTURE_1797237485, LIVE_CAPTURE_1797237527] {
            let entry = &pinned.captures[cap.name];
            assert_eq!((entry.byte_len, entry.sha256.as_str()), (cap.byte_len, cap.sha256));
        }
        assert_eq!(pinned.shader_catalog.byte_len, PINNED_SHADERS_CATALOG_BYTES);
        assert_eq!(pinned.shader_catalog.sha256, PINNED_SHADERS_CATALOG_SHA256);
        assert_eq!(pinned.pipeline_catalog.byte_len, PINNED_PIPELINES_CATALOG_BYTES);
        assert_eq!(pinned.pipeline_catalog.sha256, PINNED_PIPELINES_CATALOG_SHA256);
        let live = LIVE_CAPTURE_STRICT_LIMITS;
        assert_eq!(
            pinned.strict_limits,
            StrictLimitsManifest {
                max_compressed_bytes: live.max_compressed_bytes,
                max_inflated_bytes: live.max_inflated_bytes,
                max_retained_blob_bytes: live.max_retained_blob_bytes,
                max_decoded_mem_bytes: live.max_decoded_mem_bytes,
                require_footer: live.require_footer,
            }
        );
        assert!(pinned.strict_limits.require_footer);
    }

    #[test]
    fn built_manifest_round_trips_deterministically_through_atomic_write_and_load() {
        let fx = fixture();
        let manifest = fixture_manifest(&fx);
        assert_eq!(manifest.cases.len(), 3);
        assert!(manifest.cases.values().all(|c| c.targets.len() == REQUIRED_TARGETS.len()));
        assert_eq!(manifest.cache_witness_ids, fx.witnesses);
        assert_eq!(manifest.admission_summary.total_samples, 4);

        let dir = TempDir::new("roundtrip");
        let path = dir.0.join("nested").join("golden_manifest.json");
        write_golden_manifest_atomic(&path, &manifest).unwrap();
        let first = fs::read(&path).unwrap();
        assert!(first.ends_with(b"\n"));
        assert_eq!(load_golden_manifest(&path).unwrap(), manifest);

        write_golden_manifest_atomic(&path, &manifest).unwrap();
        assert_eq!(fs::read(&path).unwrap(), first);

        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let entries: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(entries, [std::ffi::OsString::from("golden_manifest.json")]);
    }

    #[test]
    fn write_rejects_an_invalid_manifest_before_touching_the_filesystem() {
        let dir = TempDir::new("invalid");
        let path = dir.0.join("sub").join("golden_manifest.json");
        let mut manifest = fixture_manifest(&fixture());
        manifest.schema_version += 1;
        assert!(write_golden_manifest_atomic(&path, &manifest).is_err());
        assert!(!dir.0.exists());
    }

    #[test]
    fn write_size_ceiling_matches_the_read_ceiling() {
        let max = usize::try_from(MAX_MANIFEST_BYTES).unwrap();
        assert!(validate_manifest_write_size(0).is_ok());
        assert!(validate_manifest_write_size(max).is_ok());
        let err = validate_manifest_write_size(max + 1).unwrap_err();
        assert!(err.contains("ceiling"), "{err}");
        assert!(validate_manifest_write_size(usize::MAX).is_err());
    }

    #[test]
    fn load_rejects_missing_malformed_and_unknown_field_files() {
        let dir = TempDir::new("load");
        fs::create_dir_all(&dir.0).unwrap();
        assert!(load_golden_manifest(&dir.0.join("absent.json")).is_err());
        assert!(load_golden_manifest(&dir.0).unwrap_err().contains("not a regular file"));

        let bad = dir.0.join("bad.json");
        fs::write(&bad, "{not json").unwrap();
        assert!(load_golden_manifest(&bad).unwrap_err().contains("parse golden manifest"));

        let json = fixture_manifest(&fixture()).to_json().unwrap();
        fs::write(&bad, json.replacen('{', "{\"extra\": 1,", 1)).unwrap();
        assert!(load_golden_manifest(&bad).is_err());

        fs::write(&bad, [0xff, 0xfe]).unwrap();
        assert!(load_golden_manifest(&bad).unwrap_err().contains("UTF-8"));
    }

    #[test]
    fn validate_rejects_drift_in_the_built_manifest() {
        let base = fixture_manifest(&fixture());
        assert!(base.validate().is_ok());

        let mut m = base.clone();
        m.admission_summary.total_samples += 1;
        assert!(m.validate().unwrap_err().contains("admission_summary"));

        let mut m = base.clone();
        m.schema_version += 1;
        assert!(m.validate().unwrap_err().contains("schema"));

        let mut m = base.clone();
        m.cases.values_mut().next().unwrap().targets.remove(&TargetId::RadvW32);
        assert!(m.validate().unwrap_err().contains("covers targets"));

        let mut m = base;
        m.translation_switches.remove(ENV_LOOP_REPORT);
        assert!(m.validate().is_err());
    }

    #[test]
    fn build_rejects_non_instrumented_loop_report_and_wrong_loop_limit() {
        let fx = fixture();
        let build = |instrumented, limit| {
            build_golden_manifest(&fx.plan, &fx.results, fx.witnesses.clone(), instrumented, limit)
        };
        let limit = vesuvite_shader::emit::DEFAULT_LOOP_LIMIT;
        assert!(build(true, limit).is_ok());
        assert!(build(false, limit).unwrap_err().contains("loop_report_instrumented"));
        assert!(build(true, limit + 1).unwrap_err().contains("DEFAULT_LOOP_LIMIT"));
    }

    #[test]
    fn build_rejects_missing_unstable_and_foreign_results() {
        let fx = fixture();
        let build = |results: &BTreeMap<_, _>| {
            build_golden_manifest(
                &fx.plan,
                results,
                fx.witnesses.clone(),
                true,
                vesuvite_shader::emit::DEFAULT_LOOP_LIMIT,
            )
        };

        let mut results = fx.results.clone();
        results.remove(&(fx.vs_ps.clone(), TargetId::RadvW64));
        assert!(build(&results).unwrap_err().contains("no execution result"));

        for (name, flip) in [
            (
                "repeats_matched",
                (|r: &mut CaseExecutionResult| r.repeats_matched = false)
                    as fn(&mut CaseExecutionResult),
            ),
            ("loop_report_zero", |r| r.loop_report_zero = false),
            ("faults_zero", |r| r.faults_zero = false),
            ("loop_report_instrumented", |r| r.loop_report_instrumented = false),
        ] {
            let mut results = fx.results.clone();
            flip(results.get_mut(&(fx.vs_ps.clone(), TargetId::RadvW32)).unwrap());
            assert!(build(&results).unwrap_err().contains(name), "{name}");
        }

        let mut results = fx.results.clone();
        let foreign = result_for(&fx.excluded, StageCombo::Compute, TargetId::RadvW32, true);
        results.insert((fx.excluded.clone(), TargetId::RadvW32), foreign);
        assert!(build(&results).unwrap_err().contains("not admitted"));
    }

    #[test]
    fn build_rejects_missing_unchanged_or_foreign_witnesses() {
        let fx = fixture();
        let build = |witnesses: BTreeMap<StageCombo, CaseId>| {
            build_golden_manifest(
                &fx.plan,
                &fx.results,
                witnesses,
                true,
                vesuvite_shader::emit::DEFAULT_LOOP_LIMIT,
            )
        };

        let mut w = fx.witnesses.clone();
        w.remove(&StageCombo::VertexPixel);
        assert!(build(w).unwrap_err().contains("no cache witness"));

        let mut w = fx.witnesses.clone();
        w.insert(StageCombo::Compute, fx.cs_unchanged_on_w32.clone());
        assert!(build(w).unwrap_err().contains("not changed_from_baseline"));

        let mut w = fx.witnesses.clone();
        w.insert(StageCombo::MeshOnly, fx.vs_ps.clone());
        assert!(build(w).unwrap_err().contains("non-admitted stage combo"));
    }

    #[test]
    fn witness_selection_is_deterministic_and_requires_change_on_every_target() {
        let fx = fixture();
        let witnesses = select_stratified_cache_witnesses(&fx.plan, &fx.results).unwrap();
        assert_eq!(
            witnesses,
            BTreeMap::from([
                (StageCombo::Compute, fx.cs_witness.clone()),
                (StageCombo::VertexPixel, fx.vs_ps.clone()),
            ])
        );
        assert!(fx.cs_unchanged_on_w32 < fx.cs_witness);

        let mut reversed = fx.plan.clone();
        reversed.admitted.reverse();
        assert_eq!(
            select_stratified_cache_witnesses(&reversed, &fx.results).unwrap(),
            witnesses
        );
    }

    #[test]
    fn witness_selection_prefers_the_lexicographically_first_fully_changed_case() {
        let fx = fixture();
        let mut results = fx.results.clone();
        results.insert(
            (fx.cs_unchanged_on_w32.clone(), TargetId::RadvW32),
            result_for(&fx.cs_unchanged_on_w32, StageCombo::Compute, TargetId::RadvW32, true),
        );
        let witnesses = select_stratified_cache_witnesses(&fx.plan, &results).unwrap();
        assert_eq!(witnesses[&StageCombo::Compute], fx.cs_unchanged_on_w32);
    }

    #[test]
    fn witness_selection_falls_back_per_combo_only_when_another_combo_changes() {
        let fx = fixture();
        let mut results = fx.results.clone();
        for target in REQUIRED_TARGETS {
            results.get_mut(&(fx.vs_ps.clone(), target)).unwrap().changed_from_baseline = false;
        }
        let picked = select_stratified_cache_witnesses(&fx.plan, &results).unwrap();
        assert_eq!(picked[&StageCombo::Compute], fx.cs_witness);
        assert_eq!(picked[&StageCombo::VertexPixel], fx.vs_ps);

        for target in REQUIRED_TARGETS {
            results.get_mut(&(fx.cs_witness.clone(), target)).unwrap().changed_from_baseline = false;
            results.get_mut(&(fx.cs_unchanged_on_w32.clone(), target)).unwrap().changed_from_baseline = false;
        }
        let err = select_stratified_cache_witnesses(&fx.plan, &results).unwrap_err();
        assert!(err.contains("no admitted stage combo has a cache witness with changed_from_baseline"), "{err}");

        let mut results = fx.results.clone();
        results.remove(&(fx.cs_witness.clone(), TargetId::RadvW64));
        results.remove(&(fx.cs_unchanged_on_w32.clone(), TargetId::RadvW64));
        let err = select_stratified_cache_witnesses(&fx.plan, &results).unwrap_err();
        assert!(err.contains("compute"), "{err}");
    }
}
