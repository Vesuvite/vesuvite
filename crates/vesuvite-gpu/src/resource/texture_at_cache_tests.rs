use super::*;

static TEST_EPOCH_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A 64x64 `R8G8B8A8_UNORM` 2D texture, as the title's description words.
fn placed_words() -> [u32; 14] {
    let mut words = [0u32; 14];
    words[0] = 3;
    words[2] = 0x1_0000;
    words[4] = 64;
    words[6] = 64;
    words[7] = 1 | 1 << 16;
    words[8] = 28;
    words[9] = 1;
    words
}

fn placed_between(start: u64, end: u64) -> usize {
    PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).range((start, [0; 14])..(end, [0; 14])).count()
}

#[test]
fn an_unmapped_range_evicts_the_overlapping_placed_textures_and_retires_them_through_the_host_epoch() {
    use std::sync::Arc;
    let _epoch = TEST_EPOCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const AT: u64 = 0x5A00_0000_0000;
    let key = placed_desc_key(&placed_words());
    let bytes = placed_bytes(&key).expect("a texture has a size");
    assert!(bytes > 1);
    let (first, second) = (AT, AT + bytes.next_multiple_of(0x1_0000) + 0x1_0000);
    let made_first = texture_at_table(first, &key).expect("placed").this();
    let _ = texture_at_table(second, &key).expect("placed");
    assert_eq!(placed_between(first, second + bytes), 2);

    let old = {
        let mut held = placed_at(first);
        assert_eq!(held.len(), 1);
        held.remove(0)
    };
    assert_eq!(old.this(), made_first);
    assert_eq!(Arc::strong_count(old.as_arc()), 2, "the table and this holder");

    assert_eq!(evict_placed(first + 8, first), 0);
    assert_eq!(evict_placed(first + bytes, first + bytes + 1), 0);
    assert_eq!(placed_between(first, second + bytes), 2);

    let list = crate::reclaim::HOST.begin();
    crate::titleslab::view_unmapped((first + bytes - 1) as usize, 1);
    assert_eq!(placed_between(first, second + bytes), 1, "the table shrank by the texture the unmap overlapped");
    assert!(placed_at(first).is_empty());
    assert_eq!(placed_at(second).len(), 1, "a texture the unmap did not touch stays");
    assert_eq!(Arc::strong_count(old.as_arc()), 2, "the table's hold went to the host epoch");

    let reaped = crate::reclaim::HOST.end(list);
    assert!(!reaped.ready.is_empty(), "the evicted texture must be in the reaped batch");
    assert_eq!(Arc::strong_count(old.as_arc()), 2, "still held by the reaped batch until dropped");
    drop(reaped.ready);
    assert_eq!(Arc::strong_count(old.as_arc()), 1);

    // Placed again after the eviction, it is a new resource.
    let again = texture_at_table(first, &key).expect("placed again").this();
    assert_ne!(again, made_first);

    assert_eq!(evict_placed(first, second + bytes), 2);
    assert_eq!(placed_between(first, second + bytes), 0);
}

#[test]
fn title_memory_released_evicts_a_texture_that_starts_before_the_range() {
    let _epoch = TEST_EPOCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const AT: u64 = 0x5A10_0000_0000;
    const PAGE: u64 = 0x1000;
    let key = placed_desc_key(&placed_words());
    let bytes = placed_bytes(&key).expect("a texture has a size");
    assert!(bytes >= 2 * PAGE);
    let neighbour = AT + bytes.next_multiple_of(0x1_0000) + 0x1_0000;
    let _ = texture_at_table(AT, &key).expect("placed");
    let _ = texture_at_table(neighbour, &key).expect("placed");

    assert_eq!(crate::title_memory_released(AT + bytes, PAGE), 0, "the page after the texture is not its memory");
    assert_eq!(crate::title_memory_released(AT + bytes / 2, 0), 0, "no length, no range");
    assert_eq!(placed_at(AT).len(), 1);

    assert_eq!(crate::title_memory_released(AT + bytes / 2, PAGE), 1, "a page in its middle ends it");
    assert!(placed_at(AT).is_empty());
    assert_eq!(placed_at(neighbour).len(), 1, "a disjoint neighbour stays");

    assert_eq!(crate::title_memory_released(neighbour, bytes), 1, "its own bytes");
    assert!(placed_at(neighbour).is_empty());
}

#[test]
fn owning_placed_guard_outlives_immediate_eviction_with_no_live_epochs() {
    use std::sync::Arc;
    let _epoch = TEST_EPOCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const AT: u64 = 0x5A20_0000_0000;
    let key = placed_desc_key(&placed_words());
    let bytes = placed_bytes(&key).expect("a texture has a size");
    assert!(bytes > 1);

    let guard = texture_at_table(AT, &key).expect("placed");
    let old_this = guard.this();
    assert_eq!(Arc::strong_count(guard.as_arc()), 2, "table and returned guard");

    assert_eq!(evict_placed(AT, AT + bytes), 1);
    assert!(placed_at(AT).is_empty());
    if crate::reclaim::HOST.report().live == 0 {
        assert_eq!(Arc::strong_count(guard.as_arc()), 1, "only caller guard keeps resource alive");
    }

    assert!(is_resource(old_this));
    assert_eq!(resource(old_this).desc.width, 64);
    assert_eq!(resource(old_this).desc.height, 64);
    assert!(resource(old_this).host.placed.load(std::sync::atomic::Ordering::Relaxed));
    assert!(host_copy(old_this).is_none());

    let fresh = texture_at_table(AT, &key).expect("fresh placed after eviction");
    assert_ne!(fresh.this(), old_this, "evicted entry yields a fresh resource while old guard lives");
    drop(guard);

    assert!(is_resource(fresh.this()));
    assert_eq!(Arc::strong_count(fresh.as_arc()), 2);
    assert_eq!(evict_placed(AT, AT + bytes), 1);
    drop(fresh);
    assert!(placed_at(AT).is_empty());
}

#[test]
fn t_r5_cross_thread_texture_at_and_evict_placed_keeps_guard_alive() {
    fn assert_send_sync_static<T: Send + Sync + 'static>() {}
    assert_send_sync_static::<Placed>();
    assert_send_sync_static::<PlacedRef>();

    let _epoch = TEST_EPOCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const BASE: u64 = 0x5A40_0000_0000;
    let words = placed_words();
    let bytes = placed_bytes(&words).expect("a texture has a size");
    let stride = bytes.next_multiple_of(0x1_0000) + 0x1_0000;

    for iter in 0..32u64 {
        let addr = BASE + iter * stride;
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let b2 = barrier.clone();
        let evictor = std::thread::spawn(move || {
            b2.wait();
            evict_placed(addr, addr + bytes);
            crate::frame::reap();
        });
        barrier.wait();
        let guard = texture_at(addr, &words).expect("placed");
        evictor.join().expect("evictor thread");
        evict_placed(addr, addr + bytes);
        crate::frame::reap();
        assert!(placed_at(addr).is_empty());
        assert!(is_resource(guard.this()));
        assert_eq!(resource(guard.this()).desc.width, 64);
        assert_eq!(resource(guard.this()).desc.height, 64);
        drop(guard);
    }
}

#[test]
fn t_r5_placed_ref_survives_in_recording_retain_and_flight_ref_across_reset() {
    use std::sync::Arc;
    let _epoch = TEST_EPOCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const AT: u64 = 0x5A50_0000_0000;
    let words = placed_words();
    let bytes = placed_bytes(&words).expect("a texture has a size");

    let guard = texture_at(AT, &words).expect("placed");
    let this = guard.this();
    let weak = Arc::downgrade(guard.as_arc());
    assert_eq!(evict_placed(AT, AT + bytes), 1);
    crate::frame::reap();
    assert!(placed_at(AT).is_empty());

    let mut retain = vesuvite_gpu_abi::RecordingRetain::new();
    retain.retain(guard.as_arc());
    let flight = retain.flight_ref();
    drop(guard);
    retain.reset();

    assert!(weak.strong_count() >= 1, "FlightRef keeps Placed alive after reset and eviction");
    assert!(is_resource(this));
    assert_eq!(resource(this).desc.width, 64);

    drop(flight);
    crate::frame::reap();
    if crate::reclaim::HOST.report().live == 0 {
        assert_eq!(weak.strong_count(), 0, "Placed drops once FlightRef drops");
    }
}
