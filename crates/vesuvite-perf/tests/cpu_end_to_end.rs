//! Real samples of a real Rust function, through the recorder into a `.veprof`, out of the CLI.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use vesuvite_perf::cpu_sampler::{CpuSampler, CpuSamplerConfig};
use vesuvite_perf::run_from_args_to_writer;
use vesuvite_perf_format::recorder::{Publish, elapsed_ns_for, session_id};
use vesuvite_perf_format::v1::{FramePhase, FrameSample, RunHeader};
use vesuvite_perf_format::{finish, init_path, record_cpu_profile_for, record_frame};

/// All its time is in its own body, also in an unoptimised build.
#[inline(never)]
fn mix_descriptors_until(stop: &AtomicBool) {
    while !stop.load(Ordering::Relaxed) {
        // SAFETY: counts one register down to zero and touches nothing else.
        unsafe {
            std::arch::asm!("2:", "sub {n}, 1", "jnz 2b", n = inout(reg) 1_000_000u64 => _, options(nomem, nostack));
        }
    }
}

fn cli(args: &[&str]) -> String {
    let mut out = Vec::new();
    run_from_args_to_writer(std::iter::once("veprof").chain(args.iter().copied()), &mut out)
        .unwrap_or_else(|e| panic!("{args:?}: {e:#}"));
    String::from_utf8(out).unwrap()
}

#[test]
fn sampled_function_reaches_top_cpu_and_summary() {
    let path = std::env::temp_dir().join(format!("veprof_cpu_e2e_{}.veprof", std::process::id()));
    let cfg = CpuSamplerConfig {
        flush_interval: Duration::from_millis(100),
        ..CpuSamplerConfig::default()
    };
    let header = RunHeader {
        cpu_profile: true,
        cpu_profile_hz: cfg.hz,
        ..RunHeader::default()
    };
    let guard = init_path(&path, header).unwrap();
    let id = session_id();
    assert_ne!(id, 0);

    let stop = Arc::new(AtomicBool::new(false));
    let worker = std::thread::Builder::new()
        .name("render-main".into())
        .spawn({
            let stop = stop.clone();
            move || mix_descriptors_until(&stop)
        })
        .unwrap();
    let sampler = CpuSampler::start(
        cfg,
        move || elapsed_ns_for(id).unwrap_or(0),
        move |window| assert!(matches!(record_cpu_profile_for(id, window), Publish::Accepted)),
    )
    .unwrap_or_else(|e| panic!("the CPU sampler must work on a test host: {e}"));

    let started = Instant::now();
    let mut frame_index = 0;
    while started.elapsed() < Duration::from_millis(1500) {
        std::thread::sleep(Duration::from_millis(10));
        frame_index += 1;
        record_frame(FrameSample {
            frame_index,
            timestamp_ns: elapsed_ns_for(id).unwrap(),
            phase: FramePhase::FramePhase3d as i32,
            frame_us: 10_000,
            ..FrameSample::default()
        });
    }
    sampler.stop();
    finish("test");
    drop(guard);
    stop.store(true, Ordering::Relaxed);
    worker.join().unwrap();

    let file = path.to_str().unwrap();
    let top = cli(&["top-cpu", file]);
    let by_thread = cli(&["top-cpu", file, "--by-thread", "--n", "3"]);
    let summary = cli(&["summary", file]);
    let json: serde_json::Value = serde_json::from_str(&cli(&["top-cpu", file, "--json"])).unwrap();
    std::fs::remove_file(&path).unwrap();
    println!("{top}\n{by_thread}\n{summary}");

    let first = top.lines().find(|l| l.trim_start().starts_with("1 ")).expect("a first row");
    assert!(first.contains("mix_descriptors_until") && first.contains("render-main"), "{top}");
    assert!(by_thread.contains("render-main"), "{by_thread}");
    assert!(summary.contains("cpu_profile=true"), "{summary}");
    assert!(summary.contains("Top CPU Hotspots"), "{summary}");
    assert!(summary.contains("mix_descriptors_until"), "{summary}");
    assert!(json.to_string().contains("mix_descriptors_until"), "{json}");
}
