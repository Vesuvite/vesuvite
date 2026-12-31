//! The final shader code from the start to a pipeline made late, through the progress thread and the workers as in the game.

use std::sync::{Barrier, Weak};

use vesuvite_gpu_abi::HostBackend as _;

use super::*;
use crate::pipeline::{code_read_again, late_reads, memo_bytes};
use crate::test_child::{run_in_isolated_child_with, within_waits};

struct Dir(std::path::PathBuf);

impl Dir {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("vesuvite-start-over-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    /// Every file of the shader cache.
    fn files(&self) -> Vec<std::path::PathBuf> {
fn below(dir: &std::path::Path, all: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).unwrap().flatten() {
                if entry.file_type().unwrap().is_dir() { below(&entry.path(), all) } else { all.push(entry.path()) }
            }
        }
        let mut all = Vec::new();
        below(&self.0, &mut all);
        all
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn child(name: &str) -> bool {
    run_in_isolated_child_with("VSV_TEST_START_OVER", &format!("pipeline::make::start_over_tests::{name}"), |c| {
        c.env("VSV_PRELOAD_THREADS", "4").env("VSV_NO_HOLD", "0").env("VSV_SHADER_REPLACE", "0").env_remove("VSV_PRELOAD");
    })
}

/// A backend, a shader cache of its own and a pipeline of two stages.
fn rig() -> (Dir, Arc<Pending>) {
    use crate::pipeline::host::sidecar::test_containers::{minimal_ps_dual_target_container, minimal_vs_container};
    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};
    let dir = Dir::new();
    crate::shader_cache::use_shader_cache(dir.0.clone());
    crate::backend::install_backend(Box::new(StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), true)));
    let vs = crate::pipeline::shader("vertex", &minimal_vs_container());
    let ps = crate::pipeline::shader("pixel", &minimal_ps_dual_target_container());
    (dir, test_gfx(&vs, Some(&ps), 1, 3))
}

fn test_gfx(vs: &Arc<Shader>, ps: Option<&Arc<Shader>>, num_rts: u32, topology: u32) -> Arc<Pending> {
    let mut g = GraphicsState::default();
    g.targets.num_render_targets = num_rts;
    g.topology = topology;
    Arc::new(crate::pipeline::interface::tests::pending(std::iter::once(vs).chain(ps).cloned().collect(), Some(Box::new(g))))
}

/// The digest of everything the pipeline is made from, its code before all, as a making asks for it.
fn make(p: &Pending) -> [u8; 16] {
    let _making = CodeHold::begin();
    HostPipeline::canonical_fingerprint(p.shaders(), p.effective_graphics(), false).expect("a pipeline")
}

/// The code of `stages`, held by a memo or read here.
fn code(stages: &[Arc<Shader>]) -> Vec<Arc<[u8]>> {
    let _making = CodeHold::begin();
    stages.iter().map(|s| s.translated_if_ready().unwrap().code(s).expect("code")).collect()
}

/// The shaders of `p` in the forms its pipeline is made of.
fn forms(p: &Pending) -> Vec<Arc<Shader>> {
    let form = |s: &Arc<Shader>| match s.under_records() {
        Some(records) if records.translated_if_ready().is_some() => Arc::clone(records),
        _ => Arc::clone(s),
    };
    p.shaders().iter().map(form).collect()
}

static COLLECTED: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn note_collect() {
    COLLECTED.lock().unwrap().push(std::thread::current().name().unwrap_or_default().to_owned());
}

#[test]
fn the_start_ends_with_its_last_pipeline_and_a_late_one_gets_the_same_code() {
    if !child("the_start_ends_with_its_last_pipeline_and_a_late_one_gets_the_same_code") {
        return;
    }
    let (dir, p) = rig();
    crate::pipeline::allocator_collects(note_collect);
    let first = make(&p);
    let stages = forms(&p);
    let kept: Vec<Weak<[u8]>> = code(&stages).iter().map(Arc::downgrade).collect();
    let bytes: Vec<Vec<u8>> = code(&stages).iter().map(|c| c.to_vec()).collect();
    assert!(memo_bytes() > 0 && kept.iter().all(|c| c.upgrade().is_some()), "the start keeps it");
    // The other form of a program keeps code of its own, also when the pipeline at hand takes the first.
    let vs = &p.shaders()[0];
    let other = if Arc::ptr_eq(&stages[0], vs) { vs.records(0) } else { Arc::clone(vs) };
    let _ = other.translated.set(Some(crate::pipeline::host::tests::cached_stage(vesuvite_shader::HwStage::Vs)));
    let t = other.translated_if_ready().unwrap();
    let extra = || Some(vesuvite_gpu_abi::ShaderBytecode::new(vesuvite_gpu_abi::ShaderTarget::Spirv, vesuvite_gpu_abi::ShaderStage::Vertex, Arc::from([7u8; 64]), 1, None));
    t.memo_stage_bytecode(false, extra).unwrap();
    assert_eq!(t.stage_memo_len(), 1);

    let unmade = crate::pipeline::shader("compute", &crate::pipeline::host::sidecar::test_containers::minimal_cs_container()).records(0);
    let untold = unmade.translated().expect("translated for a pipeline that is not made");
    let last = crate::pipeline::interface::tests::pending(Vec::new(), None);
    HOLD.store(true, Ordering::Release);
    BOOT.join(&last, QUEUED, true);
    assert!(workers());
    LISTED_QUEUED.store(true, Ordering::Release);
    progress::progress(Instant::now());
    std::thread::sleep(progress::HOLD_EMPTY + Duration::from_secs(2));
    assert!(HOLD.load(Ordering::Acquire) && kept.iter().all(|c| c.upgrade().is_some()), "a pipeline of the start is still being made");
    assert_eq!((t.stage_memo_len(), code_read_again()), (1, [0, 0]));
    assert!(untold.has_resident_spirv());

    BOOT.leave(&last);
    within_waits(60, |second| {
        std::thread::sleep(second);
        (memo_bytes() == 0).then_some(())
    })
    .expect("the start ends");
    assert!(!HOLD.load(Ordering::Acquire));
    assert!(kept.iter().all(|c| c.upgrade().is_none()), "nobody holds it");
    assert_eq!(t.stage_memo_len(), 0);
    assert!(!untold.has_resident_spirv(), "nor of a program with no pipeline yet");
    let lasting: Vec<String> = (0..WORKERS.load(Ordering::Acquire)).map(|i| format!("vesuvite-pipelines-{i}")).collect();
    within_waits(30, |second| {
        std::thread::sleep(second);
        let names = COLLECTED.lock().unwrap();
        (!lasting.is_empty() && lasting.iter().all(|w| names.contains(w))).then_some(())
    })
    .unwrap_or_else(|| panic!("{lasting:?} each give back what they made: {:?}", COLLECTED.lock().unwrap()));
    std::thread::sleep(Duration::from_millis(300));
    let names = COLLECTED.lock().unwrap().clone();
    assert!(lasting.iter().all(|w| names.iter().filter(|n| *n == w).count() == 1), "once each: {names:?}");

    let (both, before) = (Barrier::new(2), late_reads());
    let made: Vec<[u8; 16]> = std::thread::scope(|s| {
        let late = |name: &str| {
            let both = &both;
            let p = &p;
            std::thread::Builder::new().name(name.to_owned()).spawn_scoped(s, move || {
                both.wait();
                make(p)
            })
        };
        let threads = [late("vesuvite-pipelines-9").unwrap(), late("RenderThread").unwrap()];
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    assert_eq!(made, [first; 2], "the very same code, for two at once");
    let after = late_reads();
    assert!((1..=4).contains(&(after[0] - before[0])), "read, by one or by both: {after:?}");
    assert_eq!(code(&stages).iter().map(|c| c.to_vec()).collect::<Vec<_>>(), bytes);
    let elsewhere = late_reads()[1];
    assert!(elsewhere > 0, "a thread that is no worker of ours is named");
    assert_eq!((memo_bytes(), code_read_again()[1]), (0, 0), "kept by nobody again, nothing translated");
    assert!(code_read_again()[0] >= after[0]);

    // As before this: a file that is gone is made again, counted as a fault.
    for file in dir.files() {
        std::fs::remove_file(file).unwrap();
    }
    assert_eq!(make(&p), first);
    assert!(code_read_again()[1] > 0, "said");
}

#[test]
fn code_asked_for_while_it_is_let_go_is_whole_and_not_kept() {
    if !child("code_asked_for_while_it_is_let_go_is_whole_and_not_kept") {
        return;
    }
    let (_dir, p) = rig();
    let first = make(&p);
    assert!(memo_bytes() > 0);
    let stop = AtomicBool::new(false);
    let started = Barrier::new(5);
    std::thread::scope(|s| {
        let asking: Vec<_> = (0..4)
            .map(|_| {
                s.spawn(|| {
                    started.wait();
                    let mut asked = 0u32;
                    while !stop.load(Ordering::Relaxed) || asked < 20 {
                        assert_eq!(make(&p), first);
                        asked += 1;
                    }
                })
            })
            .collect();
        started.wait();
        std::thread::sleep(Duration::from_millis(50));
        crate::pipeline::final_code::let_go_all();
        std::thread::sleep(Duration::from_millis(200));
        stop.store(true, Ordering::Relaxed);
        asking.into_iter().for_each(|t| t.join().unwrap());
    });
    assert_eq!(memo_bytes(), 0);
    for s in forms(&p) {
        let t = s.translated_if_ready().unwrap();
        assert_eq!((t.stage_memo_len(), t.pixel_memo_len()), (0, 0));
    }
    assert_eq!(code_read_again()[1], 0);
}

fn faults(name: &str) -> u64 {
    vesuvite_core::faults::snapshot_nonzero().iter().filter(|f| f.subsystem == "gpu.pipeline" && f.name == name).map(|f| f.count).sum()
}

fn built(p: &Pending) -> Option<(HostPipeline, Option<Vec<u8>>)> {
    use crate::pipeline::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};
    // A store of its own: the driver has nothing of the pipeline, so it is compiled from the code.
    let backend = StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), true);
    let _making = CodeHold::begin();
    let caps = backend.capabilities();
    HostPipeline::build_with_backend(&backend, caps, p.shaders(), p.graphics.as_ref(), false, Some(p.key()))
}

/// Ways 1 and 3: a pipeline the driver's store does not have, and the recordings' probe, which takes the modules of a pipeline made at the start.
#[test]
fn a_compile_and_a_recordings_probe_get_the_code_read_again() {
    if !child("a_compile_and_a_recordings_probe_get_the_code_read_again") {
        return;
    }
    let (_dir, p) = rig();
    let (pipeline, record) = built(&p).expect("made at the start");
    let modules = |h: &HostPipeline| {
        let _reading = CodeHold::begin();
        let desc = h.probe_graphics_desc()?;
        Some([desc.vs?, desc.ps?].map(|bc| (bc.content(), bc.bytes().to_vec())))
    };
    let first = modules(&pipeline).expect("its modules");
    assert!(first.iter().all(|(_, words)| words.len() > 20));
    crate::pipeline::final_code::let_go_all();
    assert_eq!((memo_bytes(), late_reads()[0]), (0, 0));

    let (again, record_again) = built(&p).expect("compiled from its code");
    let reads = late_reads()[0];
    assert!(reads > 0, "read again and counted");
    assert_eq!(record_again, record, "the store is told of the very same code");
    assert_eq!(modules(&again).as_ref(), Some(&first));
    assert_eq!(modules(&pipeline).as_ref(), Some(&first), "one of the start, probed late");
    assert!(late_reads()[0] > reads);
    assert_eq!((code_read_again()[1], faults("code_lost"), faults("code_differs"), memo_bytes()), (0, 0, 0, 0));
}

/// Way 2: a program first seen in play is translated once, as ever, and its code is not kept.
#[test]
fn a_program_first_seen_in_play_is_made_and_not_kept() {
    if !child("a_program_first_seen_in_play_is_made_and_not_kept") {
        return;
    }
    let (_dir, p) = rig();
    crate::pipeline::final_code::let_go_all();
    let first = make(&p);
    assert_eq!((memo_bytes(), code_read_again()[1]), (0, 0));
    assert!(forms(&p).iter().all(|s| !s.translated_if_ready().unwrap().has_resident_spirv()), "gone with its making");
    assert_eq!(make(&p), first);
    assert_eq!((memo_bytes(), code_read_again()[1]), (0, 0));
}

/// Way 4: our own program in place of the title's is never let go, so it needs no file.
#[test]
fn a_replaced_program_keeps_its_code() {
    if !child("a_replaced_program_keeps_its_code") {
        return;
    }
    let (_dir, p) = rig();
    let shader = &p.shaders()[0];
    let ours: Arc<[u8]> = Arc::from([9u8; 64]);
    let replaced = crate::pipeline::Translated {
        replaced: true,
        spirv: None,
        spirv_bytes: Some(crate::pipeline::SpirvBytes::replacement(Arc::clone(&ours))),
        ..crate::pipeline::host::tests::cached_stage(vesuvite_shader::HwStage::Vs)
    };
    assert!(shader.translated.set(Some(replaced)).is_ok());
    crate::pipeline::final_code::let_go_all();
    shader.let_go_code();
    let _making = CodeHold::begin();
    assert_eq!(shader.translated_if_ready().unwrap().code(shader), Some(ours));
    assert_eq!((late_reads(), code_read_again()), ([0; 3], [0, 0]));
}

/// Way 6: what a player who prepares anew while the game runs can leave behind.
#[test]
fn a_file_that_is_gone_short_or_another_s_gives_the_same_code_or_an_error_by_name() {
    if !child("a_file_that_is_gone_short_or_another_s_gives_the_same_code_or_an_error_by_name") {
        return;
    }
    let (dir, p) = rig();
    let first = make(&p);
    crate::pipeline::final_code::let_go_all();
    let entries: Vec<_> = dir.files().into_iter().filter(|f| std::fs::read(f).unwrap().starts_with(b"VSV2")).collect();
    assert!(entries.len() >= 2, "{entries:?}");
    let whole: Vec<Vec<u8>> = entries.iter().map(|f| std::fs::read(f).unwrap()).collect();
    let mut made_again = 0;
    let mut expect_made_again = |what: &str| {
        assert_eq!(make(&p), first, "{what}");
        let now = code_read_again()[1];
        assert!(now > made_again, "{what}: counted");
        made_again = now;
    };
    entries.iter().zip(&whole).for_each(|(f, bytes)| std::fs::write(f, &bytes[..bytes.len() / 2]).unwrap());
    expect_made_again("short");
    entries.iter().zip(whole.iter().rev()).for_each(|(f, bytes)| std::fs::write(f, bytes).unwrap());
    expect_made_again("another program's");
    entries.iter().for_each(|f| std::fs::remove_file(f).unwrap());
    expect_made_again("gone");
    assert_eq!((faults("code_lost"), faults("code_differs")), (0, 0));

    // Other code than at the start, however it came: refused, never used.
    let shader = &forms(&p)[0];
    let t = shader.translated_if_ready().unwrap();
    let other = || Some(vesuvite_gpu_abi::ShaderBytecode::new(vesuvite_gpu_abi::ShaderTarget::Spirv, vesuvite_gpu_abi::ShaderStage::Vertex, Arc::from([1u8; 64]), 1, None));
    assert!(t.memo_stage_bytecode(false, other).is_none());
    assert_eq!(faults("code_differs"), 1);

    // Neither read nor made: no code, said by name, and no pipeline of it.
    let broken = Arc::new(Shader {
        stage: "vertex",
        hash: "00000000deadbeef".to_owned(),
        container: Arc::new(b"no container".to_vec()),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: crate::pipeline::interface::tests::on_records("vertex", &"00000000deadbeef"),
    });
    assert!(broken.translated.set(Some(crate::pipeline::host::tests::cached_stage(vesuvite_shader::HwStage::Vs))).is_ok());
    let _ = broken.records(0).translated.set(Some(crate::pipeline::host::tests::cached_stage(vesuvite_shader::HwStage::Vs)));
    broken.let_go_code();
    broken.records(0).let_go_code();
    assert!(built(&test_gfx(&broken, None, 1, 3)).is_none());
    assert!(faults("code_lost") > 0);
}

/// A pipeline whose one program is read from its file or not at all: its container does not translate, and the file is made out to be of that container.
fn read_or_nothing(dir: &Dir) -> (Arc<Shader>, std::path::PathBuf, Vec<u8>) {
    let vertex = Shader {
        stage: "vertex",
        hash: "00000000deadbeef".to_owned(),
        container: Arc::new(crate::pipeline::host::sidecar::test_containers::minimal_vs_container()),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: crate::pipeline::interface::tests::on_records("vertex", &"00000000deadbeef"),
    };
    let before = dir.files();
    assert!(vertex.translated().is_some());
    let file = dir.files().into_iter().find(|f| !before.contains(f) && std::fs::read(f).unwrap().starts_with(b"VSV2")).expect("its entry");
    let container = b"no container".to_vec();
    let bytes = std::fs::read(&file).unwrap();
    let end = 8 + u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let mut identity = vesuvite_shader::CacheIdentity::decode(&bytes[8..end]).unwrap();
    identity.input_digest = *blake3::hash(&container).as_bytes();
    let header = identity.header();
    let mut record = b"VSV2".to_vec();
    record.extend((header.len() as u32).to_le_bytes());
    record.extend(header);
    record.extend(&bytes[end..]);
    std::fs::write(&file, &record).unwrap();
    let shader = Shader { container: Arc::new(container), ..vertex };
    shader.let_go_code();
    (Arc::new(shader), file, record)
}

/// The next ask that finds `p` made, or found unmakeable.
fn settled(p: &Arc<Pending>) -> bool {
    within_waits(30, |second| {
        let made = ready(p).is_some();
        let over = p.made.get().is_some() && p.second.get().is_none_or(|s| s.made.get().is_some());
        if !over {
            std::thread::sleep(second);
        }
        over.then_some(made)
    })
    .expect("settled")
}

/// Code that can be neither read nor made is a fault by name, and the pipeline gets one more try, not at once and not a third.
#[test]
fn a_pipeline_without_its_code_is_tried_once_more_and_no_more() {
    if !child("a_pipeline_without_its_code_is_tried_once_more_and_no_more") {
        return;
    }
    let (dir, _) = rig();
    let (shader, file, record) = read_or_nothing(&dir);
    crate::pipeline::final_code::let_go_all();
    // The file as it should be: made, so what fails below is the file's absence.
    assert!(settled(&test_gfx(&shader, None, 1, 3)));
    assert_eq!(faults("code_lost"), 0);

    std::fs::remove_file(&file).unwrap();
    let back = test_gfx(&shader, None, 2, 3);
    assert!(!settled(&back));
    let lost = faults("code_lost");
    assert!(lost > 0);
    assert!(ready(&back).is_none() && back.second.get().is_none(), "not at once");
    std::fs::write(&file, &record).unwrap();
    std::thread::sleep(Duration::from_millis(400));
    ready(&back);
    assert!(back.second.get().is_some(), "the file stands differently: before the seconds are over");
    assert!(settled(&back) && ready(&back).is_some(), "drawn from here on");
    assert_eq!(faults("code_lost"), lost);

    std::fs::remove_file(&file).unwrap();
    let gone = test_gfx(&shader, None, 3, 3);
    assert!(!settled(&gone));
    std::thread::sleep(Duration::from_millis(3_200));
    assert!(!settled(&gone));
    let after = faults("code_lost");
    assert!(after > lost + 1, "both tries are counted: {after}");
    std::fs::write(&file, &record).unwrap();
    std::thread::sleep(Duration::from_millis(3_500));
    assert!(ready(&gone).is_none() && gone.second.get().unwrap().second.get().is_none(), "no third");
    assert_eq!(faults("code_lost"), after);
}
