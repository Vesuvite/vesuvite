//! The queue's arenas under the threads that cut there: 16 loading threads and the texture thread.

use std::sync::Barrier;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use super::*;
use crate::oneblock::{Blocks, Lacks};

/// From a full arena, and over many: one new arena at a time, the pieces on [`PLACEMENT`] and apart, a long one in a buffer of its own, and no arena for nothing.
#[test]
fn sixteen_threads_get_one_new_arena_and_pieces_apart() {
    const THREADS: usize = 16;
    let made = AtomicUsize::new(0);
    // Never written, so it is no memory.
    let memory = Mutex::new(Vec::<Vec<u8>>::new());
    let new = |bytes: u64| {
        std::thread::sleep(std::time::Duration::from_millis(3));
        let mut block = Vec::<u8>::with_capacity(bytes as usize);
        let data = block.as_mut_ptr();
        memory.lock().unwrap().push(block);
        (HostBuffer::new(vesuvite_gpu_abi::BufferId::from_parts(0x5100 + made.fetch_add(1, SeqCst) as u32, 1)), data)
    };
    let make = |lacks| match lacks {
        Lacks::Own(bytes) => {
            let (buffer, data) = new(bytes);
            Ok::<_, ()>(Made::Own(buffer, data))
        }
        Lacks::Block => {
            let (buffer, data) = new(ARENA);
            Ok(Made::Arena(Arena { buffer, data, used: 0 }))
        }
    };
    let (buffer, data) = new(ARENA);
    let (lock, blocks) = (Mutex::new(Some(Queue { arena: Some(Arena { buffer, data, used: ARENA }), ..Queue::default() })), Blocks::new("test"));
    let start = Barrier::new(THREADS);
    // (The address as a number: a pointer does not go between threads.)
    let cut = |len: u64| blocks.cut(&lock, len, make).map(|(buffer, at, data)| (buffer, at, data as usize)).unwrap();
    let (first, later): (Vec<_>, Vec<_>) = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..THREADS)
            .map(|t| {
                let (start, cut, blocks) = (&start, &cut, &blocks);
                scope.spawn(move || {
                    start.wait();
                    let first = cut(1000);
                    start.wait();
                    assert!(blocks.line().starts_with("made=1 unused=0"), "{}", blocks.line());
                    start.wait();
                    let later = (0..20u64).map(|i| ((t as u64 * 977 + i * 131_071 * 13) % (OWN_UPLOAD + (1 << 20))).max(1)).map(|len| (len, cut(len))).collect::<Vec<_>>();
                    (first, later)
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).unzip()
    });
    let mut pieces: Vec<(u64, u64, u64)> = first.into_iter().map(|cut| (1000, cut)).chain(later.into_iter().flatten()).filter_map(|(len, (buffer, at, data))| {
        assert!(at.is_multiple_of(PLACEMENT));
        assert!(data != 0);
        if len > OWN_UPLOAD {
            assert_eq!(at, 0);
            return None;
        }
        assert!(at + len <= ARENA);
        Some((buffer.id().raw(), at, at + len))
    }).collect();
    pieces.sort_unstable();
    assert!(pieces.windows(2).all(|w| w[0].0 != w[1].0 || w[0].2 <= w[1].1), "two pieces share bytes");
    let line = blocks.line();
    assert!(line.contains(" unused=0 ") && line.contains(" overdue=0 "), "{line}");
}
