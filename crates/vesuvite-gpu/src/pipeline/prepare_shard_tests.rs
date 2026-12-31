use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use vesuvite_gpu_abi::{DxgiFormat, HostBackend};
use vesuvite_shader::emit::HostShader;
use vesuvite_shader::emit_spirv::{SpirvCapabilities, SpirvShader};

use super::tests::{
    FakeBackend, PersistedBinaryStore, StatefulHostBackend, fake_translate, short_hash, test_gfx,
    test_gfx_with, work_stealing_catalog,
};
use super::{
    GIANT_SHARD_RAM_BYTES, GIANT_SPIRV_BYTES, HOST_RAM_SAFETY_RESERVE_BYTES,
    MIN_AVAIL_BYTES_PER_SHARD, PrepareOptions, QueuePhase, SharedWorkQueueState,
    StageWeightScope, begin_prepare_session_with, catalog_jobs, cold_group_for,
    host_giant_cap_for_ram, job_bytes_for, job_weight_and_giant_for, plan_catalog_prewarm,
    ready_spirv_bytes_for, reload_gpl_seal_drawn_jobs_from_dir, resolve_cold_shaders_scoped,
    run_work_stealing_lazy, run_work_stealing_with, shard_lpt_weight,
};
use crate::pipeline::created::{ShaderFileIndex, parse_catalog_snapshot_bytes, visit_listed_file};
use crate::pipeline::host::{GraphicsState, sidecar};
use crate::pipeline::make::{GplPrewarmScope, Pending};
use crate::pipeline::{Shader, SpirvBytes, Translated};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn scratch_dir(label: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("vesuvite-{label}-{}-{seq}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn tagged_blob(tag: &[u8; 8], bodies: &[&[u8]]) -> Vec<u8> {
    let mut out = tag.to_vec();
    for body in bodies {
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
    }
    out
}

fn stage_code(stage: &str) -> u8 {
    match stage {
        "vertex" => 0,
        "pixel" => 1,
        "compute" => 5,
        "mesh" => 7,
        other => panic!("unexpected test stage: {other}"),
    }
}

fn encode_recipe(shaders: &[(&str, &str)], graphics_topology: Option<u32>) -> Vec<u8> {
    let mut body = vec![shaders.len() as u8];
    for &(stage, hash) in shaders {
        body.push(stage_code(stage));
        body.extend_from_slice(&u64::from_str_radix(hash, 16).unwrap().to_le_bytes());
    }
    match graphics_topology {
        None => body.push(0),
        Some(topo) => {
            body.push(1);
            body.extend_from_slice(&14u32.to_le_bytes());
            body.extend_from_slice(&4u32.to_le_bytes());
            body.extend_from_slice(&topo.to_le_bytes());
        }
    }
    body
}

fn shader_with_spirv_len(stage: &'static str, hash: &str, container_len: usize, spirv_bytes: usize) -> Arc<Shader> {
    let hw_stage = match stage {
        "pixel" => vesuvite_shader::HwStage::Ps,
        "compute" => vesuvite_shader::HwStage::Cs,
        "mesh" => vesuvite_shader::HwStage::Ms,
        _ => vesuvite_shader::HwStage::Vs,
    };
    let spv = SpirvShader {
        stage: hw_stage,
        spirv: Vec::new(),
        entry_point: "main",
        workgroup_size: None,
        required_subgroup_size: None,
        mesh_info: None,
        capabilities: SpirvCapabilities::default(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_bindings: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        input_semantics: Vec::new(),
        output_semantics: Vec::new(),
        prim_output_semantics: Vec::new(),
        push_plan: None,
    };
    let tr = Translated {
        host: HostShader {
            stage: hw_stage,
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        },
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        spirv: Some(Arc::new(spv)),
        spirv_bytes: Some(SpirvBytes::resident(Arc::from(vec![0u8; spirv_bytes]))),
        final_memo: crate::pipeline::FinalBytecodeMemo::default(),
        layout: crate::pipeline::interface::tests::stage_layout(hw_stage),
        roots: Vec::new(),
    };
    let cell = OnceLock::new();
    let _ = cell.set(Some(tr));
    Arc::new(Shader {
        stage,
        hash: hash.to_owned(),
        container: Arc::new(vec![0x42; container_len]),
        translated: cell,
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: crate::pipeline::interface::tests::on_records(stage, &hash),
    })
}

pub(super) fn real_shader_fresh(stage: &'static str, container: Vec<u8>) -> Arc<Shader> {
    Arc::new(Shader {
        under: crate::pipeline::interface::tests::on_records(stage, &short_hash(&container)),
        stage,
        hash: short_hash(&container),
        container: Arc::new(container),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
    })
}

#[test]
fn shader_file_index_streams_offsets_and_loads_without_global_table_insertion() {
    let dir = scratch_dir("shader-file-index");
    let c1 = b"w23-unique-shader-blob-alpha-0001";
    let c2 = b"w23-unique-shader-blob-beta-0002-longer";
    let h1 = short_hash(c1);
    let h2 = short_hash(c2);
    let mut shaders_file = tagged_blob(b"VICPSHD1", &[c1, c2]);
    // Append a torn trailing record to prove streaming stops cleanly at the last complete entry.
    shaders_file.extend_from_slice(&999u32.to_le_bytes());
    shaders_file.extend_from_slice(b"torn");
    let shaders_path = dir.join("created-shaders.bin");
    std::fs::write(&shaders_path, &shaders_file).unwrap();

    let index = ShaderFileIndex::open(&shaders_path).expect("open shader index");
    assert_eq!(index.byte_len(&h1), Some(c1.len() as u32));
    assert_eq!(index.byte_len(&h2), Some(c2.len() as u32));
    assert_eq!(index.byte_len("0000000000000000"), None);

    let full1 = *blake3::hash(c1).as_bytes();
    let full2 = *blake3::hash(c2).as_bytes();
    let s1 = index.load_shader("vertex", &h1).expect("load s1");
    let s2 = index.load_shader("pixel", &h2).expect("load s2");
    assert_eq!(s1.stage, "vertex");
    assert_eq!(s1.hash, h1);
    assert_eq!(s1.container.as_slice(), c1);
    assert_eq!(s2.stage, "pixel");
    assert_eq!(s2.hash, h2);
    assert_eq!(s2.container.as_slice(), c2);

    let global_has_either = crate::pipeline::SHADERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|map| map.contains_key(&full1) || map.contains_key(&full2));
    assert!(!global_has_either, "ShaderFileIndex::load_shader must not insert into global SHADERS");

    let catalog_path = dir.join("created-pipelines.bin");
    let rec1 = encode_recipe(&[("vertex", &h1), ("pixel", &h2)], Some(3));
    let rec2 = encode_recipe(&[("compute", &h1)], None);
    let mut catalog_bytes = tagged_blob(b"VICPSOS1", &[&rec1, &rec2]);
    let valid_end = catalog_bytes.len() as u64;
    catalog_bytes.extend_from_slice(&50u32.to_le_bytes());
    catalog_bytes.push(1);
    std::fs::write(&catalog_path, &catalog_bytes).unwrap();

    let mut visited = Vec::new();
    let whole = visit_listed_file(&catalog_path, |l| visited.push((l.shaders.clone(), l.has_state())))
        .expect("visit_listed_file");
    assert_eq!(whole, valid_end);
    assert_eq!(visited.len(), 2);
    assert!(visited[0].1);
    assert!(!visited[1].1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lazy_shard_catalog_compiles_all_phases_including_conservative_and_quad_without_global_shaders() {
    if !crate::pipeline::interface::tests::alone_in_a_run("pipeline::prepare::prepare_shard_tests::lazy_shard_catalog_compiles_all_phases_including_conservative_and_quad_without_global_shaders") {
        return;
    }
    let dir = scratch_dir("lazy-shard-catalog");
    let cs_bytes = b"w23-lazy-cs-container-unique-001";
    let vs_bytes = b"w23-lazy-vs-container-unique-002";
    let ps_bytes = b"w23-lazy-ps-container-unique-003";
    let cs_h = short_hash(cs_bytes);
    let vs_h = short_hash(vs_bytes);
    let ps_h = short_hash(ps_bytes);

    let cs_rec = encode_recipe(&[("compute", &cs_h)], None);
    let gfx_rec = encode_recipe(&[("vertex", &vs_h), ("pixel", &ps_h)], Some(3));
    let catalog_bytes = tagged_blob(b"VICPSOS1", &[&cs_rec, &gfx_rec]);
    let shaders_bytes = tagged_blob(b"VICPSHD1", &[cs_bytes, vs_bytes, ps_bytes]);
    let snap_for_keys = parse_catalog_snapshot_bytes(Some(&catalog_bytes), Some(&shaders_bytes), None, None);
    let gfx_key = snap_for_keys.entries[1].listed.key();
    let drawn_txt = format!("{gfx_key}\n");
    let quads_txt = format!("{gfx_key}\n");

    std::fs::write(dir.join("created-pipelines.bin"), &catalog_bytes).unwrap();
    std::fs::write(dir.join("created-shaders.bin"), &shaders_bytes).unwrap();
    std::fs::write(dir.join("drawn-pipelines.txt"), &drawn_txt).unwrap();
    std::fs::write(dir.join("quad-pipelines.txt"), &quads_txt).unwrap();

    let snap = parse_catalog_snapshot_bytes(
        Some(&catalog_bytes),
        Some(&shaders_bytes),
        Some(drawn_txt.as_bytes()),
        Some(quads_txt.as_bytes()),
    );
    let (jobs, defects) = catalog_jobs(&snap, &shaders_bytes);
    assert!(defects.is_empty(), "{defects:?}");
    let parent_plan = plan_catalog_prewarm(&jobs, &snap.drawn, &snap.quads, GplPrewarmScope::FullCorpus, true, &[], Vec::new());
    drop(jobs);

    let parent = FakeBackend::gpl();
    let opts = PrepareOptions {
        threads: Some(1),
        conservative_variants: true,
        monolithic: true,
        ..Default::default()
    };
    let mut session = begin_prepare_session_with(&parent, parent_plan, opts.clone(), &fake_translate).unwrap();
    let _ = session.release_heavy_state_for_shard_wait();
    let (queue, state_path, plans) = session
        .build_work_stealing_plans(1, 1, [0x44; 32], &dir, &dir, &dir)
        .expect("build plans after release");
    assert_eq!(queue.units(QueuePhase::Compute), 1);
    assert_eq!(queue.units(QueuePhase::PreRast), 2, "base + conservative flipped variant");
    assert_eq!(queue.units(QueuePhase::Frag), 1);
    assert_eq!(queue.units(QueuePhase::DrawnMono), 2, "base + quad drawn_mono");

    let worker = FakeBackend::gpl();
    let state = SharedWorkQueueState::open(&state_path).unwrap();
    let outcome = run_work_stealing_lazy(
        &worker,
        &dir,
        &queue,
        &state,
        &opts,
        u64::MAX,
        plans[0].host_giant_cap,
        &fake_translate,
    )
    .expect("run lazy shard worker");

    let full_hashes = [
        *blake3::hash(cs_bytes).as_bytes(),
        *blake3::hash(vs_bytes).as_bytes(),
        *blake3::hash(ps_bytes).as_bytes(),
    ];
    let global_has_any = crate::pipeline::SHADERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|map| full_hashes.iter().any(|h| map.contains_key(h)));
    assert!(!global_has_any, "lazy shard worker must not insert loaded shaders into global SHADERS");

    assert_eq!((outcome.report.failed, outcome.report.untranslated, outcome.report.reopen_failures), (0, 0, 0));
    assert_eq!(outcome.report.compute_compiled, 1);
    assert_eq!(outcome.report.pre_rast_compiled, 2);
    assert_eq!(outcome.report.frag_compiled, 1);
    assert_eq!(outcome.report.drawn_compiled, 2);
    assert_eq!(worker.mono_only_calls.lock().unwrap().len(), 2);

    let reloaded = reload_gpl_seal_drawn_jobs_from_dir(
        &dir,
        &queue.drawn_mono.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(),
    );
    assert_eq!(reloaded.len(), 2, "reloader must materialize both base and quad drawn keys");

    parent.stored_binaries.lock().unwrap().extend(worker.stored_binaries.lock().unwrap().iter().copied());
    parent.aliases.lock().unwrap().extend(worker.aliases.lock().unwrap().iter().map(|(k, v)| (*k, v.clone())));
    parent.sidecars.lock().unwrap().extend(worker.sidecars.lock().unwrap().iter().map(|(k, v)| (*k, v.clone())));
    let (report, exclusions) = session.finalize_with_reloader(&parent, std::slice::from_ref(&outcome), |keys| {
        reload_gpl_seal_drawn_jobs_from_dir(&dir, keys)
    });
    assert!(report.is_complete(), "{report:?}");
    assert!(exclusions.is_empty(), "{exclusions:?}");
    let reader_keys = |a: &[u8; 32]| parent.stored_alias_keys(a);
    let reader_sidecar = |a: &[u8; 32]| parent.sidecars.lock().unwrap().get(a).cloned();
    assert_eq!(session.verify_aliases_with_reader_excluding(&exclusions, reader_keys, reader_sidecar), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sharded_drawn_mono_gpl_does_zero_stage_lib_compiles_in_workers_and_seals_primary_post_merge() {
    let _spirv_serial =
        crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let real_translate = |s: &Shader, dual_src: bool| {
        let _ = s.ps_translated(false, dual_src);
    };
    let make_catalog = || {
        let vs = real_shader_fresh("vertex", sidecar::test_containers::minimal_vs_container());
        let ps = real_shader_fresh("pixel", sidecar::test_containers::minimal_ps_dual_target_container());
        let g1 = test_gfx(&vs, Some(&ps), 1);
        let mut st_a = GraphicsState::default();
        st_a.topology = 3;
        st_a.targets.num_render_targets = 0;
        let g2 = test_gfx_with(&vs, None, st_a);
        let mut st_b = GraphicsState::default();
        st_b.topology = 3;
        st_b.targets.num_render_targets = 1;
        st_b.targets.rt_formats[0] = DxgiFormat(28);
        let g3 = test_gfx_with(&vs, None, st_b);
        let g2_quad = Arc::new(Pending::quad_of(&g2));
        let g3_quad = Arc::new(Pending::quad_of(&g3));
        let drawn = HashSet::from([g1.key().to_owned(), g2.key().to_owned(), g3.key().to_owned()]);
        let quads = HashSet::from([g2.key().to_owned(), g3.key().to_owned()]);
        let jobs = vec![g1, g2, g2_quad, g3, g3_quad];
        let plan = plan_catalog_prewarm(&jobs, &drawn, &quads, GplPrewarmScope::FullCorpus, true, &[], Vec::new());
        (jobs, plan)
    };

    for monolithic in [true, false] {
        let dir = scratch_dir(if monolithic { "w23-mono-dedup" } else { "w23-seal-dedup" });
        let parent_store = Arc::new(PersistedBinaryStore::default());
        let parent_backend = StatefulHostBackend::new(Arc::clone(&parent_store), true);
        let _device = crate::shader_cache::test_device::with_test_device(&parent_backend.capabilities());
        let (_, parent_plan) = make_catalog();
        let opts = PrepareOptions { threads: Some(1), monolithic, ..Default::default() };
        let mut session = begin_prepare_session_with(
            &parent_backend as &dyn HostBackend,
            parent_plan,
            opts.clone(),
            &real_translate,
        )
        .unwrap();
        let _ = session.release_heavy_state_for_shard_wait();
        let (queue, state_path, plans) = session
            .build_work_stealing_plans(1, 1, [0x77; 32], &dir, &dir, &dir)
            .expect("build plans");

        let shard_store = Arc::new(PersistedBinaryStore::default());
        let shard_backend = StatefulHostBackend::new(Arc::clone(&shard_store), true);
        let (_, worker_plan) = make_catalog();
        let state = SharedWorkQueueState::open(&state_path).unwrap();
        let outcome = run_work_stealing_with(
            &shard_backend as &dyn HostBackend,
            &worker_plan,
            &queue,
            &state,
            &opts,
            u64::MAX,
            plans[0].host_giant_cap,
            &real_translate,
        );
        assert_eq!((outcome.report.failed, outcome.report.untranslated, outcome.report.reopen_failures), (0, 0, 0));
        // Phase 2 compiled 1 PreRast, Phase 3 compiled 1 Frag; DrawnMono must add ZERO PreRast/Frag compiles!
        assert_eq!(shard_backend.pre_rast_compiles.load(Ordering::Relaxed), 1, "monolithic={monolithic}: DrawnMono must not compile PreRast");
        assert_eq!(shard_backend.frag_compiles.load(Ordering::Relaxed), 1, "monolithic={monolithic}: DrawnMono must not compile Frag");
        let expected_mono = if monolithic { 5 } else { 2 };
        assert_eq!(shard_backend.mono_compiles.load(Ordering::Relaxed), expected_mono, "monolithic={monolithic}");

        parent_store.merge_from(&shard_store);
        let (reload_jobs, _) = make_catalog();
        let reload = |keys: &[&str]| -> Vec<Arc<Pending>> {
            keys.iter()
                .filter_map(|&k| reload_jobs.iter().find(|j| j.key() == k).cloned())
                .collect()
        };
        let (report, exclusions) = session.finalize_with_reloader(
            &parent_backend as &dyn HostBackend,
            std::slice::from_ref(&outcome),
            reload,
        );
        assert!(report.is_complete(), "monolithic={monolithic}: {report:?}");
        assert!(exclusions.is_empty(), "monolithic={monolithic}: {exclusions:?}");
        assert_eq!(parent_backend.pre_rast_compiles.load(Ordering::Relaxed), 0, "monolithic={monolithic}: post-merge must reuse merged PreRast");
        assert_eq!(parent_backend.frag_compiles.load(Ordering::Relaxed), 1, "monolithic={monolithic}: two shared quad pipelines compile quad Frag once");
        assert_eq!(report.drawn_total, 5, "monolithic={monolithic}: {report:?}");
        assert_eq!(report.drawn_compiled, expected_mono as usize, "monolithic={monolithic}: {report:?}");
        if !monolithic {
            assert_eq!(report.drawn_aliased, 3, "non-quad drawn pipelines sealed from merged stage libs: {report:?}");
        }
        let reader_keys = |a: &[u8; 32]| parent_store.alias_keys(a);
        let reader_sidecar = |a: &[u8; 32]| parent_store.get_sidecar(a);
        assert_eq!(
            session.verify_aliases_with_reader_excluding(&exclusions, reader_keys, reader_sidecar),
            0,
            "monolithic={monolithic}: both mono and GPL primary aliases must reopen cleanly"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The compiler refuses a stage while the workers translate it, so the plan has the pipeline under records and whoever creates it from then on, the reload for the seal and the game, has it under lists; and the other way round, as a new compiler refuses less.
#[test]
fn a_pipeline_that_changes_its_names_after_the_plan_is_sealed_and_checked_as_the_game_will_ask_for_it() {
    use crate::pipeline::interface::{self, tests::run_on};
    use vesuvite_gpu_abi::interface::ShaderInterface;
    let _spirv_serial = crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let real_translate = |s: &Shader, dual_src: bool| {
        let _ = s.ps_translated(false, dual_src);
    };
    let catalog = |k_high: u32| {
        let vs = real_shader_fresh("vertex", sidecar::test_containers::minimal_vs_container());
        let ps = real_shader_fresh("pixel", sidecar::test_containers::minimal_ps_dual_target_container());
        let mut g = GraphicsState::default();
        (g.topology, g.targets.num_render_targets) = (3, 1);
        // The title's own programs: the run gives them their K.
        let shaders: Vec<Arc<Shader>> = [vs, ps].into_iter().map(|s| Arc::new(Shader { under: Default::default(), ..Arc::into_inner(s).unwrap() })).collect();
        let job = Arc::new(Pending::new_in(run_on(k_high), shaders, Some(Box::new(g))));
        assert_eq!(interface::of(job.shaders()), Some(ShaderInterface::Records { k_high }));
        let drawn = HashSet::from([job.key().to_owned()]);
        let plan = plan_catalog_prewarm(&[Arc::clone(&job)], &drawn, &HashSet::new(), GplPrewarmScope::FullCorpus, true, &[], Vec::new());
        (job, plan)
    };
    for planned in [0, 1] {
        let dir = scratch_dir("moved-interface");
        let store = Arc::new(PersistedBinaryStore::default());
        let backend = StatefulHostBackend::new(Arc::clone(&store), true);
        let _device = crate::shader_cache::test_device::with_test_device(&backend.capabilities());
        let opts = PrepareOptions { threads: Some(1), monolithic: false, ..Default::default() };
        let mut session = begin_prepare_session_with(&backend as &dyn HostBackend, catalog(planned).1, opts.clone(), &real_translate).unwrap();
        let _ = session.release_heavy_state_for_shard_wait();
        let (queue, state_path, plans) = session.build_work_stealing_plans(1, 1, [0x78; 32], &dir, &dir, &dir).expect("build plans");
        let state = SharedWorkQueueState::open(&state_path).unwrap();
        let worker_store = Arc::new(PersistedBinaryStore::default());
        let worker = StatefulHostBackend::new(Arc::clone(&worker_store), true);
        let (_, worker_plan) = catalog(planned);
        let outcome = run_work_stealing_with(&worker as &dyn HostBackend, &worker_plan, &queue, &state, &opts, u64::MAX, plans[0].host_giant_cap, &real_translate);
        store.merge_from(&worker_store);

        let (now, _) = catalog(1 - planned);
        let (report, exclusions) = session.finalize_with_reloader(&backend as &dyn HostBackend, std::slice::from_ref(&outcome), |_| vec![Arc::clone(&now)]);
        assert_eq!((report.reopen_failures, report.failed, report.is_complete()), (0, 0, true), "planned with K {planned}: {report:?}");
        assert!(exclusions.is_empty(), "checked, not left out: {exclusions:?}");
        let (keys, sidecar_of) = (|a: &[u8; 32]| store.alias_keys(a), |a: &[u8; 32]| store.get_sidecar(a));
        assert_eq!(session.verify_aliases_with_reader_excluding(&exclusions, keys, sidecar_of), 0);
        // What the game asks for at its next start, and nothing under the names it had in the plan.
        let g = now.effective_graphics().unwrap();
        let alias = |job: &Pending| sidecar::alias_of_pending(job.key(), job.shaders(), Some(g), false, sidecar::cache_mode_of(&backend));
        assert!(store.alias_keys(&alias(&now)).is_some() && store.alias_keys(&alias(&catalog(planned).0)).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn stage_specific_giant_weighting_isolates_vs_and_ps_across_phases() {
    let giant = GIANT_SPIRV_BYTES as usize + 64 * 1024;
    let tiny = 4 * 1024;

    let tiny_vs = shader_with_spirv_len("vertex", "1000000000000001", 2_000, tiny);
    let giant_ps = shader_with_spirv_len("pixel", "1000000000000002", 900_000, giant);
    let ps_giant_job = test_gfx(&tiny_vs, Some(&giant_ps), 1);

    assert_eq!(ready_spirv_bytes_for(&ps_giant_job, StageWeightScope::PreRast), tiny as u64);
    assert_eq!(ready_spirv_bytes_for(&ps_giant_job, StageWeightScope::Frag), giant as u64);
    assert_eq!(ready_spirv_bytes_for(&ps_giant_job, StageWeightScope::All), (tiny + giant) as u64);
    assert_eq!(job_bytes_for(&ps_giant_job, StageWeightScope::PreRast), 2_000);
    assert_eq!(job_bytes_for(&ps_giant_job, StageWeightScope::Frag), 900_000);
    assert!(!job_weight_and_giant_for(&ps_giant_job, StageWeightScope::PreRast, false).1);
    assert!(job_weight_and_giant_for(&ps_giant_job, StageWeightScope::Frag, false).1);
    assert!(job_weight_and_giant_for(&ps_giant_job, StageWeightScope::All, false).1);
    assert!(!cold_group_for(&ps_giant_job, StageWeightScope::PreRast, ()).giant);
    assert!(cold_group_for(&ps_giant_job, StageWeightScope::Frag, ()).giant);
    assert!(cold_group_for(&ps_giant_job, StageWeightScope::All, ()).giant);

    let giant_vs = shader_with_spirv_len("vertex", "2000000000000001", 900_000, giant);
    let tiny_ps = shader_with_spirv_len("pixel", "2000000000000002", 2_000, tiny);
    let vs_giant_job = test_gfx(&giant_vs, Some(&tiny_ps), 1);

    assert!(job_weight_and_giant_for(&vs_giant_job, StageWeightScope::PreRast, false).1);
    assert!(!job_weight_and_giant_for(&vs_giant_job, StageWeightScope::Frag, false).1);
    assert!(job_weight_and_giant_for(&vs_giant_job, StageWeightScope::All, false).1);
    assert!(cold_group_for(&vs_giant_job, StageWeightScope::PreRast, ()).giant);
    assert!(!cold_group_for(&vs_giant_job, StageWeightScope::Frag, ()).giant);
    assert!(cold_group_for(&vs_giant_job, StageWeightScope::All, ()).giant);

    let dir = scratch_dir("stage-giant-queue");
    let drawn = HashSet::from([ps_giant_job.key().to_owned(), vs_giant_job.key().to_owned()]);
    let jobs = vec![ps_giant_job, vs_giant_job];
    let plan = plan_catalog_prewarm(&jobs, &drawn, &HashSet::new(), GplPrewarmScope::FullCorpus, true, &[], Vec::new());
    let backend = FakeBackend::gpl();
    let session = begin_prepare_session_with(
        &backend,
        plan,
        PrepareOptions { threads: Some(1), monolithic: true, ..Default::default() },
        &fake_translate,
    )
    .unwrap();
    let (queue, _, _) = session
        .build_work_stealing_plans(2, 1, [0x99; 32], &dir, &dir, &dir)
        .expect("build queue");
    assert_eq!(queue.giant_units(QueuePhase::PreRast), 1, "only the giant-VS pipeline is a PreRast giant");
    assert_eq!(queue.giant_units(QueuePhase::Frag), 1, "only the giant-PS pipeline is a Frag giant");
    assert_eq!(queue.giant_units(QueuePhase::DrawnMono), 2, "both pipelines are DrawnMono giants");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn session_cold_queues_survive_heavy_release_and_resolve_shaders_uses_superlinear_weights() {
    let dir = scratch_dir("cold-queues-and-resolve-weight");
    let (_, plan) = work_stealing_catalog("w23cq", 2, 1);
    let backend = FakeBackend::gpl();
    let mut session = begin_prepare_session_with(
        &backend,
        plan,
        PrepareOptions { threads: Some(1), monolithic: true, ..Default::default() },
        &fake_translate,
    )
    .unwrap();
    let _ = session.release_heavy_state_for_shard_wait();
    assert_eq!(session.release_heavy_state_for_shard_wait(), 0);
    let (queue, _, plans) = session
        .build_work_stealing_plans(2, 1, [0x11; 32], &dir, &dir, &dir)
        .expect("plans build cleanly from cold_queues after heavy release");
    assert_eq!(plans.len(), 2);
    assert_eq!(queue.units(QueuePhase::Compute), 2);
    assert_eq!(queue.units(QueuePhase::DrawnMono), 1);

    let small_len = 8 * 1024u64;
    let giant_len = 512 * 1024u64;
    assert!(
        shard_lpt_weight(giant_len) > shard_lpt_weight(small_len) * (giant_len / small_len),
        "shard_lpt_weight must be strictly super-linear for giant shaders"
    );
    let cs_small = Arc::new(crate::pipeline::interface::tests::pending(
        vec![Arc::new(Shader {
            stage: "compute",
            hash: "3000000000000001".to_owned(),
            container: Arc::new(vec![1u8; small_len as usize]),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
            under: crate::pipeline::interface::tests::on_records("compute", &"3000000000000001"),
        })],
        None,
    ));
    let cs_giant = Arc::new(crate::pipeline::interface::tests::pending(
        vec![Arc::new(Shader {
            stage: "compute",
            hash: "3000000000000002".to_owned(),
            container: Arc::new(vec![2u8; giant_len as usize]),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
            under: crate::pipeline::interface::tests::on_records("compute", &"3000000000000002"),
        })],
        None,
    ));
    let panics = resolve_cold_shaders_scoped(&[], &[], &[cs_small, cs_giant], 1, &fake_translate);
    assert_eq!(panics, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn host_giant_cap_scales_to_all_shards_on_high_ram_and_throttles_low_ram() {
    assert!(
        GIANT_SHARD_RAM_BYTES >= MIN_AVAIL_BYTES_PER_SHARD,
        "giant shard RAM estimate must not fall below general shard reservation"
    );
    assert_eq!(host_giant_cap_for_ram(24, 12, Some(61 << 30)), 24);
    assert_eq!(host_giant_cap_for_ram(24, 12, Some(32 << 30)), 24);
    assert_eq!(host_giant_cap_for_ram(24, 12, Some(21 << 30)), 24);
    assert_eq!(host_giant_cap_for_ram(24, 12, Some(18 << 30)), 20);
    let low_16 = host_giant_cap_for_ram(24, 12, Some(16 << 30));
    assert_eq!(low_16, 17);
    assert!((low_16 as u64) * GIANT_SHARD_RAM_BYTES <= (16 << 30) - HOST_RAM_SAFETY_RESERVE_BYTES);
    assert_eq!(host_giant_cap_for_ram(24, 12, Some(10 << 30)), 12);
    assert_eq!(host_giant_cap_for_ram(13, 8, Some(16 << 30)), 13);
    assert_eq!(host_giant_cap_for_ram(24, 12, None), 24);
    assert_eq!(host_giant_cap_for_ram(4, 12, Some(16 << 30)), 4);
    assert_eq!(host_giant_cap_for_ram(0, 12, Some(16 << 30)), 1);
}
