//! What a bind pays to ask a stage for a translation it already has.

use super::*;
use crate::shader_cache::{ActiveConfig, ProfileCacheStore, Selector, SpirvProfile, TranslateEntry, test_support};
use std::cell::Cell;

thread_local! {
    static ENV_READS: Cell<u64> = const { Cell::new(0) };
}

pub(super) fn note_env_read() {
    ENV_READS.set(ENV_READS.get() + 1);
}

fn shader(stage: &'static str, container: Vec<u8>) -> Shader {
    Shader {
        stage,
        hash: format!("hotpath{stage}"),
        container: Arc::new(container),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: crate::pipeline::interface::tests::on_records(stage, &format!("hotpath{stage}")),
    }
}

fn made_compute() -> Shader {
    let made = shader("compute", crate::pipeline::host::sidecar::test_containers::minimal_cs_container());
    let t = translate_raw_with(
        &ProfileCacheStore::new(),
        &made.container,
        false,
        false,
        Selector { config: ActiveConfig::Ok, entry: TranslateEntry::Custom(test_support::relabeled) },
        SpirvProfile::default().under(made.interface().expect("on records")),
    )
    .expect("the minimal compute container translates");
    assert!(made.translated.set(Some(t)).is_ok());
    made
}

#[test]
fn a_made_translation_is_answered_without_the_environment_or_the_profile() {
    let made = made_compute();
    let before = ENV_READS.get();
    let asks = crate::shader_cache::PROFILE_ASKS.get();
    for _ in 0..1000 {
        assert!(made.ps_translated(false, false).is_some());
        assert!(made.translated().is_some());
    }
    assert_eq!(ENV_READS.get(), before, "a bind of a made stage must not read the environment");
    assert_eq!(crate::shader_cache::PROFILE_ASKS.get(), asks, "nor work out the device's shader profile");
}

#[test]
fn a_refused_translation_reads_the_environment_once_and_stays_refused() {
    let refused = shader("compute", vec![0; 16]);
    let before = ENV_READS.get();
    for _ in 0..100 {
        assert!(refused.translated().is_none());
    }
    assert_eq!(ENV_READS.get(), before + 1, "only the attempt itself reads VSV_SHADER_SAVE");
}

/// `cargo test --profile gpu-test -p vesuvite-gpu --lib hot_path_tests -- --ignored --nocapture`
#[test]
#[ignore = "timing only"]
fn bench_made_translation_lookup() {
    const THREADS: usize = 12;
    const CALLS: u32 = 200_000;
    let made = made_compute();
    let run = |old: bool| {
        let began = std::time::Instant::now();
        std::thread::scope(|s| {
            for _ in 0..THREADS {
                s.spawn(|| {
                    for _ in 0..CALLS {
                        if old {
                            std::hint::black_box(std::env::var_os("VSV_SHADER_SAVE"));
                        }
                        std::hint::black_box(std::hint::black_box(&made).ps_translated(false, false));
                    }
                });
            }
        });
        began.elapsed().as_nanos() as f64 / f64::from(CALLS)
    };
    let (with_read, now) = (run(true), run(false));
    println!("ps_translated of a made stage, {THREADS} threads: {with_read:.1} ns/call with the environment read, {now:.1} without");
}
