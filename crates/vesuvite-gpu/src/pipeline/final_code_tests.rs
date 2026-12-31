//! Whether let-go code leaves the process: by its private memory, as a weak reference that fails says nothing of the memory it points at.

use super::super::host::tests::{cached_stage, test_shader};
use super::super::make::CodeHold;
use super::*;

const PROGRAMS: usize = 64;
const EACH: usize = 1 << 20;
/// Of 64 MB of code; the rest is what other threads of the test do.
const GONE: i64 = 60;
const EACH_ROUND: i64 = 64;

/// Each test alone in its process, as the resident size is everybody's.
fn alone(name: &str) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_CODE_GONE", &format!("pipeline::final_code::tests::{name}"), |_| ())
}

fn collect_all() {
    // SAFETY: the system's allocator, these tests' own, gives its free pages back, of every thread's arena.
    unsafe { libc::malloc_trim(0) };
}

fn private_mb() -> i64 {
    collect_all();
    (crate::host::process_anon().expect("the system says it") >> 20) as i64
}

fn code(n: usize) -> Arc<[u8]> {
    let mut bytes = vec![n as u8 | 1; EACH];
    bytes[..20].copy_from_slice(&[0x03, 0x02, 0x23, 0x07, 0, 0, 1, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0]);
    Arc::from(bytes)
}

/// Programs in the shader cache, made by four threads.
fn cached() -> Vec<SpirvBytes> {
    let some = |t: usize| (0..PROGRAMS / 4).map(|n| SpirvBytes::cached(code(t * 16 + n), false, false, Default::default(), None)).collect::<Vec<_>>();
    std::thread::scope(|s| (0..4).map(|t| s.spawn(move || some(t))).collect::<Vec<_>>().into_iter().flat_map(|t| t.join().unwrap()).collect())
}

/// Every program's code asked for by a making of its own.
fn make_each(programs: &[SpirvBytes], reread: bool) {
    for (n, program) in programs.iter().enumerate() {
        let _making = CodeHold::begin();
        let read = program.get(false, |_, _, _| reread.then(|| code(n))).expect("its code");
        assert_eq!(read.len(), EACH);
    }
}

#[test]
fn let_go_code_leaves_the_process() {
    if !alone("let_go_code_leaves_the_process") {
        return;
    }
    let programs = cached();
    let held = private_mb();
    let reader = programs[0].shared().unwrap().0.clone();
    programs.iter().for_each(SpirvBytes::let_go);
    let left = private_mb();
    assert!(held - left >= GONE, "{held} -> {left}");
    assert_eq!(&reader[20..], &code(0)[20..], "who reads it loses nothing");
}

/// A compute program keeps no final code: its making alone holds the code, also after the start and when read again.
#[test]
fn compute_code_leaves_with_its_making_early_and_late() {
    if !alone("compute_code_leaves_with_its_making_early_and_late") {
        return;
    }
    let programs = cached();
    let held = private_mb();
    make_each(&programs, false);
    let left = private_mb();
    assert!(held - left >= GONE, "{held} -> {left}");
    let_go_all();
    // The first round also takes some MB for good that are no code (the letting go's own, the allocator's).
    let late = [0; 4].map(|_| {
        make_each(&programs, true);
        private_mb()
    });
    assert!(late[0] - left <= EACH_ROUND - GONE + 12, "read again and gone again: {left} -> {late:?}");
    assert!(late[3] - late[0] <= 4, "nothing stays of 192 MB more: {late:?}");
}

/// Final code that is the program's own bytes: one copy for all its variants until the start is over, then none.
#[test]
fn final_code_is_one_copy_for_all_variants_and_leaves_at_the_end_of_the_start() {
    if !alone("final_code_is_one_copy_for_all_variants_and_leaves_at_the_end_of_the_start") {
        return;
    }
    let shader = test_shader("vertex", "00000000000c0de5");
    let programs: Vec<Translated> = (0..PROGRAMS)
        .map(|n| Translated { spirv_bytes: Some(SpirvBytes::cached(code(n), false, false, Default::default(), None)), ..cached_stage(vesuvite_shader::HwStage::Vs) })
        .collect();
    let held = private_mb();
    for program in &programs {
        for quad in [false, true] {
            // Two makings, so the first one's hold does not serve the second.
            let _making = CodeHold::begin();
            program
                .memo_stage_bytecode(quad, || {
                    let own = program.code(&shader).expect("held, never read: there is no file");
                    Some(ShaderBytecode::new(vesuvite_gpu_abi::ShaderTarget::Spirv, vesuvite_gpu_abi::ShaderStage::Vertex, own, 1, None))
                })
                .unwrap();
        }
        assert_eq!(program.stage_memo_len(), 2);
    }
    assert_eq!((memo_bytes(), super::super::code_read_again()), ((PROGRAMS * EACH) as u64, [0, 0]));
    let kept = private_mb();
    assert!((kept - held).abs() <= 4, "no second copy: {held} -> {kept}");
    programs.iter().for_each(|p| {
        p.final_memo.let_go();
        p.spirv_bytes.as_ref().unwrap().let_go();
    });
    let left = private_mb();
    assert!(kept - left >= GONE, "{kept} -> {left}");
}

#[test]
fn what_the_process_gave_back_is_said_as_it_is() {
    let mb = |n: u64| Some(n << 20);
    assert_eq!(gave_back(mb(4000), mb(3300)), "700");
    assert_eq!(gave_back(mb(4000), mb(4000)), "0", "nothing left, whatever was let go");
    assert_eq!(gave_back(mb(4000), mb(4100)), "-100");
    assert_eq!([gave_back(None, mb(1)), gave_back(mb(1), None)], ["n/a", "n/a"]);
}
