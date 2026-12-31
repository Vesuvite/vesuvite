//! What mimalloc holds, page by page, for the memory census ([`vesuvite_gpu::heapcensus`]).

use std::ffi::c_void;

use vesuvite_gpu::heapcensus::HeapUse;

/// `mi_heap_area_t` of the linked mimalloc 3.
#[repr(C)]
struct Area {
    blocks: *mut c_void,
    reserved: usize,
    committed: usize,
    used: usize,
    block_size: usize,
    full_block_size: usize,
    page: *mut c_void,
}

type Visit = unsafe extern "C" fn(*const c_void, *const Area, *mut c_void, usize, *mut c_void) -> bool;

unsafe extern "C" {
    fn mi_heap_visit_blocks(heap: *mut c_void, visit_blocks: bool, visitor: Visit, arg: *mut c_void) -> bool;
    fn mi_collect(force: bool);
}

unsafe extern "C" fn add(_: *const c_void, area: *const Area, _: *mut c_void, _: usize, sum: *mut c_void) -> bool {
    // SAFETY: mimalloc passes its area and the sum `walk` gave it.
    let (area, sum) = unsafe { (&*area, &mut *sum.cast::<HeapUse>()) };
    sum.page(area.full_block_size, area.used, area.committed);
    true
}

/// Pages only: the counts other threads change meanwhile are read as they stand, and no block is touched.
fn walk() -> HeapUse {
    let mut sum = HeapUse::default();
    // SAFETY: null names the main heap, which all threads share; `add` keeps nothing. A page freed meanwhile stays mapped and reads as empty.
    unsafe { mi_heap_visit_blocks(std::ptr::null_mut(), false, add, (&raw mut sum).cast()) };
    sum
}

pub(crate) fn offer() {
    vesuvite_gpu::heapcensus::heap_walk(walk);
    vesuvite_gpu::pipeline::allocator_collects(collect);
}

/// Gives the calling thread's empty pages back to the system, those too whose blocks another thread freed.
pub(crate) fn collect() {
    // SAFETY: frees nothing that is in use.
    unsafe { mi_collect(true) };
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_large_block_shows_in_its_row_while_it_lives() {
        const BLOCK: usize = 40 << 20;
        let row = vesuvite_gpu::heapcensus::ROWS.len() - 1;
        let block = vec![1u8; BLOCK];
        let with = super::walk().used[row];
        assert!(with >= BLOCK as u64, "{with}");
        let many: Vec<Vec<u8>> = (0..64).map(|_| vec![1u8; 200 << 10]).collect();
        let held = super::walk();
        assert!(held.used[3] >= 64 * (200 << 10), "{held:?}");
        drop((block, many));
    }

    /// What the end of the start relies on: blocks made on one thread and freed by another are gone from memory once both have collected. Alone in its process, as the resident size is everybody's.
    #[test]
    #[cfg(target_os = "linux")]
    fn memory_freed_elsewhere_goes_back_when_its_maker_collects() {
        const CHILD: &str = "VSV_TEST_COLLECT";
        if std::env::var_os(CHILD).is_none() {
            let name = "heap_walk::tests::memory_freed_elsewhere_goes_back_when_its_maker_collects";
            let out = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", name, "--nocapture"]).env(CHILD, "1").output().unwrap();
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && text.contains("1 passed"), "{text}\n{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        const MB: usize = 256;
        let resident_mb = || {
            let status = std::fs::read_to_string("/proc/self/status").unwrap();
            let line = status.lines().find_map(|l| l.strip_prefix("RssAnon:")).unwrap();
            line.trim().trim_end_matches(" kB").parse::<usize>().unwrap() >> 10
        };
        let (blocks, made) = std::sync::mpsc::channel();
        let (go, told) = std::sync::mpsc::channel::<()>();
        let (collected, done) = std::sync::mpsc::channel();
        let before = resident_mb();
        let maker = std::thread::spawn(move || {
            blocks.send((0..MB * 4).map(|_| vec![1u8; 256 << 10]).collect::<Vec<_>>()).unwrap();
            told.recv().unwrap();
            super::collect();
            collected.send(()).unwrap();
            let _ = told.recv();
        });
        let blocks = made.recv().unwrap();
        assert!(resident_mb() >= before + MB - 16);
        drop(blocks);
        super::collect();
        let freed = resident_mb();
        go.send(()).unwrap();
        done.recv().unwrap();
        let after = resident_mb();
        assert!(after < before + MB / 8, "before {before}, freed elsewhere {freed}, its maker collected {after} MB");
        drop(go);
        maker.join().unwrap();
    }

    /// How much of the final shader code leaves the process: real programs, made by 12 threads that then sleep, among blocks that stay. `VSV_BENCH_SHADERS=<cache>/shaders/c2/p07`, `--ignored --nocapture`, alone.
    #[test]
    #[ignore = "reads this machine's shader cache"]
    #[cfg(target_os = "linux")]
    fn what_leaves_the_process_when_the_shader_code_is_let_go() {
        use std::path::PathBuf;
        use std::sync::atomic::Ordering::Relaxed;
        use std::sync::{Arc, Barrier, Mutex};
        const MAKERS: usize = 12;
        const CODE: usize = 343 << 20;
        let resident = || {
            let status = std::fs::read_to_string("/proc/self/status").unwrap();
            let line = status.lines().find_map(|l| l.strip_prefix("RssAnon:")).unwrap();
            line.trim().trim_end_matches(" kB").parse::<f64>().unwrap() / 1024.0
        };
        let dir = std::env::var_os("VSV_BENCH_SHADERS").expect("VSV_BENCH_SHADERS names a folder of the cache");
        let mut files = Vec::new();
        let mut folders = vec![PathBuf::from(dir)];
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(folder).unwrap().flatten() {
                if entry.file_type().unwrap().is_dir() { folders.push(entry.path()) } else { files.push(entry.path()) }
            }
        }
        files.sort_by_key(|f| f.file_name().map(std::ffi::OsStr::to_owned));
        for (busy, stay_of_100) in [(false, 0usize), (true, 0), (true, 10), (true, 30)] {
            let over = std::sync::atomic::AtomicBool::new(false);
            let next = std::sync::atomic::AtomicUsize::new(0);
            let taken = std::sync::atomic::AtomicUsize::new(0);
            let (code, stays) = (Mutex::new(Vec::<Arc<[u8]>>::new()), Mutex::new(Vec::<Vec<u8>>::new()));
            let step = Barrier::new(MAKERS + 1);
            std::thread::scope(|s| {
                // Threads at work, as the game's are: they have the allocator give back what waits.
                for k in 0..if busy { 6u64 } else { 0 } {
                    let over = &over;
                    s.spawn(move || {
                        let (mut x, mut held) = (k + 1, vec![Vec::new(); 64]);
                        while !over.load(Relaxed) {
                            x ^= x << 13;
                            x ^= x >> 7;
                            x ^= x << 17;
                            held[x as usize % 64] = vec![1u8; 16 + (x >> 8) as usize % 300_000];
                            std::thread::sleep(std::time::Duration::from_micros(100));
                        }
                    });
                }
                std::thread::sleep(std::time::Duration::from_secs(1));
                let before = resident();
                for _ in 0..MAKERS {
                    s.spawn(|| {
                        while taken.load(Relaxed) < CODE {
                            let i = next.fetch_add(1, Relaxed);
                            // The file, the words out of it, and what is learned of the program and kept.
                            let file = std::fs::read(&files[i % files.len()]).unwrap();
                            let words: Arc<[u8]> = Arc::from(&file[file.len() / 20..]);
                            let mut kept: Vec<Vec<u8>> = (0..30).map(|k| vec![k as u8; 64 << (k % 6)]).collect();
                            if i % 100 < stay_of_100 {
                                kept.push(vec![1; words.len()]);
                            }
                            taken.fetch_add(words.len(), Relaxed);
                            code.lock().unwrap().push(words);
                            stays.lock().unwrap().extend(kept);
                        }
                        step.wait();
                        step.wait();
                        super::collect();
                        step.wait();
                    });
                }
                step.wait();
                let made = resident();
                let mb = taken.load(Relaxed) as f64 / f64::from(1 << 20);
                let programs = code.lock().unwrap().len();
                drop(std::mem::take(&mut *code.lock().unwrap()));
                let freed = resident();
                super::collect();
                let freer = resident();
                std::thread::sleep(std::time::Duration::from_secs(3));
                let waited = resident();
                step.wait();
                step.wait();
                std::thread::sleep(std::time::Duration::from_secs(3));
                let makers = resident();
                over.store(true, Relaxed);
                println!(
                    "{programs} programs, {mb:.0} MB of code, others at work {busy}, {stay_of_100} of 100 with a block of its size that stays: resident {:.0} MB, freed by another thread -{:.0}, that thread collects -{:.0}, 3 s later -{:.0}, the makers collect -{:.0} ({:.0} % of the code)",
                    made - before, made - freed, made - freer, made - waited, made - makers, (made - makers) * 100.0 / mb
                );
            });
            drop(stays);
            super::collect();
        }
    }
}
