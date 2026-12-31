//! A preparation over binaries that were made for another pipeline layout of the records interface.

use std::collections::HashSet;
use std::sync::Arc;

use vesuvite_gpu_abi::HostBackend;
use vesuvite_gpu_abi::interface::ShaderInterface;
use vesuvite_gpu_abi::records_layout::RecordsLayout;

use super::tests::{PersistedBinaryStore, StatefulHostBackend};
use super::prepare_shard_tests::real_shader_fresh;
use super::{PrepareOptions, PrepareReport, prepare_pipelines_with_resolver};
use crate::pipeline::Shader;
use crate::pipeline::host::GraphicsState;
use crate::pipeline::host::sidecar::{self, FragRequestKey, PreRastRequestKey, RequestKey};
use crate::pipeline::interface::{self, driver_key_bytes_of, driver_key_text, driver_key_text_of, tests::a_run};
use crate::pipeline::make::Pending;

const RECORDS: ShaderInterface = ShaderInterface::Records { k_high: 0 };
/// As the final set was before it had 393,216 slots.
const OLD: RecordsLayout = RecordsLayout::of(1 << 18, false);

/// A compute and a graphics pipeline of shaders nobody translated yet.
fn jobs() -> Vec<Arc<Pending>> {
    use sidecar::test_containers::{minimal_cs_container, minimal_ps_dual_target_container, minimal_vs_container};
    let pending = |shaders: Vec<Arc<Shader>>, g: Option<Box<GraphicsState>>| {
        Arc::new(Pending::new_in(a_run(), shaders, g))
    };
    let mut g = GraphicsState::default();
    (g.topology, g.targets.num_render_targets) = (3, 1);
    vec![
        pending(vec![real_shader_fresh("compute", minimal_cs_container())], None),
        pending(vec![real_shader_fresh("vertex", minimal_vs_container()), real_shader_fresh("pixel", minimal_ps_dual_target_container())], Some(Box::new(g))),
    ]
}

/// Every name the binaries of `jobs` are found by, for the layout `backend` has and for `layout`.
fn names(backend: &StatefulHostBackend, jobs: &[Arc<Pending>], layout: &RecordsLayout) -> Vec<[[u8; 32]; 2]> {
    let (caps, mode) = (backend.capabilities(), sidecar::cache_mode_of(backend));
    let mut out = Vec::new();
    for job in jobs {
        let (shaders, g) = (job.shaders(), job.effective_graphics());
        let driver = driver_key_bytes_of(interface::of(shaders), layout);
        for key in [job.key().to_owned(), format!("{}:mono", job.key())] {
            out.push([sidecar::alias_of_pending(&key, shaders, g, false, mode), sidecar::alias_for_request(&RequestKey::of_layout(&key, shaders, g, false, &driver), mode.under(interface::of(shaders).unwrap()))]);
        }
        let Some(g) = g else { continue };
        let (pre, frag) = (PreRastRequestKey::of(shaders, g, &caps).unwrap(), FragRequestKey::of(shaders, g, false).unwrap());
        out.push([sidecar::pre_stage_alias(&pre, mode), sidecar::pre_stage_alias_of_layout(&pre, mode, &driver)]);
        out.push([sidecar::frag_stage_alias(&frag, mode), sidecar::frag_stage_alias_of_layout(&frag, mode, &driver)]);
        let pixel = &shaders[1];
        let named = format!("{}{}", pixel.hash, driver_key_text_of(pixel.interface(), if *layout == RecordsLayout::PLAIN { &RecordsLayout::OURS } else { layout }));
        out.push([sidecar::frag_ps_alias(Some(pixel.name()), mode), sidecar::frag_ps_alias(Some(&named), mode)]);
    }
    out
}

#[test]
fn every_name_of_a_driver_binary_holds_the_layout() {
    assert_ne!(driver_key_text(RECORDS), driver_key_text_of(RECORDS, &OLD), "of the warm list, the blobs and the pixel stages");
    let mut backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), true);
    for plain in [false, true] {
        backend.plain_final_set = Some(plain);
        let jobs = jobs();
        for other in [&RecordsLayout::of(1 << 18, plain), &RecordsLayout { binding_flags: 5, ..*RecordsLayout::ours(plain) }] {
            assert!(names(&backend, &jobs, other).iter().all(|[now, old]| now != old));
        }
        assert!(names(&backend, &jobs, RecordsLayout::ours(plain)).iter().all(|[now, same]| now == same));
    }
}

/// Else it says that all is there, and the game makes everything as it is drawn.
#[test]
fn a_preparation_makes_anew_what_was_made_for_another_layout() {
    let _spirv_serial = crate::pipeline::translate::spirv_bytes_tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let translate = |s: &Shader, dual_src: bool| {
        let _ = s.ps_translated(false, dual_src);
    };
    let store = Arc::new(PersistedBinaryStore::default());
    let backend = StatefulHostBackend::new(Arc::clone(&store), true);
    let _device = crate::shader_cache::test_device::with_test_device(&backend.capabilities());
    let prepare = || {
        let jobs = jobs();
        let drawn = HashSet::from([jobs[1].key().to_owned()]);
        let opts = PrepareOptions { threads: Some(1), ..Default::default() };
        prepare_pipelines_with_resolver(&backend as &dyn HostBackend, jobs, &drawn, &HashSet::new(), &opts, &translate)
    };
    let made = |r: &PrepareReport| [r.compute_compiled + r.compute_aliased, r.pre_rast_compiled + r.pre_rast_aliased, r.frag_compiled + r.frag_aliased];
    let there = |r: &PrepareReport| [r.compute_skipped, r.pre_rast_skipped, r.frag_skipped];
    let first = prepare();
    assert_eq!((made(&first), there(&first), first.failed), ([1; 3], [0; 3], 0), "{first:?}");
    let again = prepare();
    assert_eq!((made(&again), there(&again)), ([0; 3], [1; 3]), "{again:?}");

    // As an older version left the store: the same binaries, by the names of its layout.
    let jobs = jobs();
    let named = names(&backend, &jobs, &OLD);
    let old: Vec<_> = named.iter().filter_map(|[now, old]| Some((*old, store.alias_keys(now)?, store.get_sidecar(now)?))).collect();
    assert!(old.len() >= 4, "{}", old.len());
    store.retain_aliases(|_| false);
    for (alias, keys, sidecar) in &old {
        store.put_alias_checked(*alias, keys, sidecar, true);
    }
    let over = prepare();
    assert_eq!((made(&over), there(&over)), ([1; 3], [0; 3]), "{over:?}");
    assert!(over.is_complete());
}
