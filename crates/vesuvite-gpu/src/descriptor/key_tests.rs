use super::held::Held;
use super::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[repr(align(32))]
#[derive(Clone, Copy)]
struct AlignedSlot([u32; 8]);

fn key_of(view: View) -> u64 {
    let [i, generation] = words_for(view);
    (u64::from(generation) << 32) | u64::from(i)
}

fn key_words(kind: u32, payload: u64) -> u64 {
    let [i, generation] = kind_words(kind, payload);
    (u64::from(generation) << 32) | u64::from(i)
}

fn parity(key: u64) -> bool {
    let alive = key_alive(key);
    assert_eq!(alive, view_of_key(key).is_some(), "key {key:#x}");
    alive
}

/// `count` buffers of the title's from `at` on. A view ends while its object stands ([`forget`] looks at it), so the views here are of real ones.
fn buffers(at: u64, count: usize) -> Vec<usize> {
    (0..count as u64).map(|n| crate::resource::test_buffer_at(at + n * BUFFER_BYTES, BUFFER_BYTES) as usize).collect()
}

const BUFFER_BYTES: u64 = 1 << 16;

fn end(buffers: Vec<usize>) {
    buffers.into_iter().for_each(|buffer| crate::resource::test_ends(buffer as crate::object::This));
}

/// A raw view of 64 bytes of `buffer`, from word `first` on.
fn raw_view(buffer: usize, first: u32) -> View {
    View::Shader(buffer, Some([39, 1, 0x1688, 0, first, 0, 16, 0, 1, 0]))
}

fn placed_view(tag: u32) -> View {
    let mut desc = [0u32; 16];
    desc[1] = 4;
    desc[2] = tag;
    desc[10] = 0x1000;
    View::Placed(false, [0; 14], desc)
}

#[test]
fn key_alive_constant_key_from_a_view_heap_record() {
    let mut backing = vec![AlignedSlot([0; 8]); 32];
    let mut heap = crate::descriptor::test_view_heap();
    heap.start = backing.as_mut_ptr() as u64;
    let handle = heap.handle(4).unwrap();
    let desc = [0x00C0_1000u32, 0, 256, 0];
    create_cbv(std::ptr::null(), std::ptr::from_ref(&desc), handle);
    let (key, view) = view_with_key(handle, false);
    assert_eq!(key >> 62, 1);
    assert_eq!(view, Some(View::Constant(0x00C0_1000, 256)));
    assert!(parity(key));
    assert!(key_alive(key));
}

#[test]
fn key_alive_placed_keys_follow_their_shape() {
    let key = key_of(placed_view(0x7A57_0001));
    assert_eq!((key >> 62) as u32, PLACED);
    assert!(parity(key));
    assert!(key_alive(key));
    let unknown = key_words(PLACED, ((SHAPES as u64) - 1) << PLACED_ADDRESS_BITS | 0x1000);
    assert!(!parity(unknown));
}

#[test]
fn key_alive_mip_key_with_known_shape() {
    let placed = key_of(placed_view(0x7A57_0002));
    let shape = payload(placed as u32, (placed >> 32) as u32) >> PLACED_ADDRESS_BITS;
    let key = key_words(MIP, shape << PLACED_ADDRESS_BITS | 5);
    assert_eq!((key >> 62) as u32, MIP);
    assert!(parity(key));
    assert!(key_alive(key));
    assert!(!parity(key_words(MIP, ((SHAPES as u64) - 1) << PLACED_ADDRESS_BITS | 5)));
}

#[test]
fn key_alive_table_entry_keys() {
    let sampler = key_of(View::Sampler([0x5A3B_0001; 13]));
    assert_eq!(sampler >> 62, 0);
    assert!(parity(sampler));
    assert!(key_alive(sampler));

    let buffer = buffers(0x5_D5E1_0000, 1);
    let shader = key_of(View::Shader(buffer[0], None));
    assert!(parity(shader));
    assert!(key_alive(shader));
    forget(buffer[0]);
    assert!(!parity(shader));
    assert!(!key_alive(shader));
    end(buffer);
}

#[test]
fn key_alive_rejects_generation_zero_and_stale_generations() {
    let live = key_of(View::Sampler([0x5A3B_0002; 13]));
    let i = live & 0xffff_ffff;
    assert!(!parity(i));
    let generation = (live >> 32) as u32;
    let other = (u64::from(generation.wrapping_add(1) & GENERATIONS).max(1) << 32) | i;
    assert!(!parity(other));
    assert!(parity(live));
}

#[test]
fn key_alive_table_entries_beyond_the_view_pages_and_missing_pages() {
    let beyond = (VIEW_PAGES_MAX * VIEW_PAGE) as u64;
    assert!(!parity((1 << 32) | beyond));
    assert!(!parity((1 << 32) | u64::from(u32::MAX)));
    assert!(!parity((1 << 32) | ((VIEW_PAGES_MAX * VIEW_PAGE) as u64 - 1)));
}

#[test]
fn view_slot_alive_agrees_with_view_slot_read() {
    let view = View::Sampler([0x5A3B_0003; 13]);
    let [i, generation] = words_for(view);
    let i = i as usize;
    assert!(view_slot_alive(i, generation));
    assert_eq!(view_slot_alive(i, generation), view_slot_read(i, generation).is_some());
    assert!(!view_slot_alive(i, generation.wrapping_add(1)));
    assert!(!view_slot_alive(VIEW_PAGES_MAX * VIEW_PAGE, 1));
    assert!(!view_slot_alive(usize::MAX >> 1, 1));
}

#[test]
fn key_alive_is_monotonic_while_resources_are_forgotten() {
    const ROUNDS: usize = 3000;
    let resources = buffers(0x5_D5E2_0000, 8);
    let keys = std::sync::Mutex::new(Vec::<u64>::new());
    let done = AtomicBool::new(false);
    let checked = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for round in 0..ROUNDS {
                for &resource in &resources {
                    let key = key_of(raw_view(resource, round as u32));
                    keys.lock().unwrap().push(key);
                }
                for &resource in &resources {
                    forget(resource);
                }
            }
            done.store(true, Ordering::Release);
        });
        for _ in 0..4 {
            scope.spawn(|| {
                let (mut seen, mut dead) = (Vec::<u64>::new(), std::collections::HashSet::<u64>::new());
                let mut last = false;
                while !last {
                    last = done.load(Ordering::Acquire);
                    seen.extend_from_slice(&keys.lock().unwrap()[seen.len()..]);
                    for &key in &seen {
                        if key_alive(key) {
                            assert!(!dead.contains(&key), "key {key:#x} came back to life");
                        } else {
                            dead.insert(key);
                        }
                    }
                    checked.fetch_add(seen.len(), Ordering::Relaxed);
                }
                assert!(seen.iter().all(|&key| !key_alive(key)), "every view was forgotten");
            });
        }
    });
    assert!(checked.load(Ordering::Relaxed) > 0);
    end(resources);
}

/// What a view that ends does depends on the lists open anywhere in the process: here one is, throughout.
#[test]
fn views_end_the_same_while_a_list_is_open() {
    let test = "descriptor::key_tests::views_end_the_same_while_a_list_is_open";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_VIEWS_END", test, |_| ()) {
        return;
    }
    let list = crate::reclaim::HOST.begin();
    key_alive_table_entry_keys();
    key_alive_is_monotonic_while_resources_are_forgotten();
    concurrent_views_entry_and_forget_stress();

    let buffer = buffers(0x5_D5E5_0000, 1);
    let key = key_of(raw_view(buffer[0], 4));
    let held = || crate::descriptor::held::view_held(key);
    let Some(Held::Stands(view)) = held() else { panic!("it stands") };
    end(buffer);
    assert_eq!(held(), Some(Held::Ended(view)), "kept for the open list");
    crate::reclaim::release(crate::reclaim::HOST.end(list).ready);
    assert_eq!(held(), None);
}

#[test]
fn record_stripe_helpers_track_in_progress_and_monotonic_done_count() {
    let handle = 0x1000u64;
    let other_handle = handle + 32;
    let s = record_stripe_index(handle);
    let s_other = record_stripe_index(other_handle);
    assert_ne!(s, s_other);
    assert!(!stripe_word_idle(record_stripe_word(RECORD_STRIPES as u32)));

    let before = record_stripe_word(s);
    let guard = writing(handle);
    let mid = record_stripe_word(s);
    assert!(!stripe_word_idle(mid));
    assert_eq!(mid & STRIPE_IN_PROGRESS_MASK, (before & STRIPE_IN_PROGRESS_MASK) + 1);
    drop(guard);
    let after = record_stripe_word(s);
    assert!(after >= before + STRIPE_DONE_BIT);
}

#[test]
fn record_stripe_gate_pauses_mid_write_and_handles_out_of_order_finish() {
    let handle_a = 0x2000u64;
    let handle_b = handle_a + (RECORD_STRIPES as u64) * 32;
    let s = record_stripe_index(handle_a);
    assert_eq!(s, record_stripe_index(handle_b));

    let gate_a = test_gate::TestGate::new();
    let gate_b = test_gate::TestGate::new();
    let gate_a_w = gate_a.clone();
    let gate_b_w = gate_b.clone();
    let pre = record_stripe_word(s);

    std::thread::scope(|scope| {
        let ta = scope.spawn(move || {
            let _g = test_gate::install_record_gates(Some(gate_a_w), None);
            let _w = writing(handle_a);
        });
        gate_a.wait_paused();
        assert!(!stripe_word_idle(record_stripe_word(s)));

        let tb = scope.spawn(move || {
            let _g = test_gate::install_record_gates(Some(gate_b_w), None);
            let _w = writing(handle_b);
        });
        gate_b.wait_paused();
        let both_active = record_stripe_word(s);
        assert!((both_active & STRIPE_IN_PROGRESS_MASK) >= 2);

        gate_b.resume();
        tb.join().unwrap();
        let after_b_only = record_stripe_word(s);
        assert!(!stripe_word_idle(after_b_only));
        assert!((after_b_only >> 16) > (pre >> 16));

        gate_a.resume();
        ta.join().unwrap();
    });

    let post = record_stripe_word(s);
    assert!((post >> 16) >= (pre >> 16) + 2);
}

#[test]
fn free_ownerless_bumps_view_slot_generation() {
    let v1 = View::Constant(1u64 << CONSTANT_ADDRESS_BITS, 0xD500_0001);
    let v2 = View::Constant(1u64 << CONSTANT_ADDRESS_BITS, 0xD500_0002);

    let (k1, k2) = {
        let mut views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
        let saved = std::mem::take(&mut views.ownerless);

        let [i1, g1] = views.entry_kept(v1.clone(), 1);
        assert!((i1 as usize) < VIEW_PAGES_MAX * VIEW_PAGE);
        let k1 = (u64::from(g1) << 32) | u64::from(i1);
        assert!(view_slot_alive(i1 as usize, g1));
        assert_eq!(view_slot_read(i1 as usize, g1), Some(v1.clone()));
        assert!(parity(k1));

        let [i2, g2] = views.entry_kept(v2.clone(), 1);
        assert!((i2 as usize) < VIEW_PAGES_MAX * VIEW_PAGE);
        let k2 = (u64::from(g2) << 32) | u64::from(i2);

        let evicted_alive = view_slot_alive(i1 as usize, g1);
        let evicted_read = view_slot_read(i1 as usize, g1);
        let free_before_repeat = views.free.len();
        views.free_ownerless(i1, g1);
        let free_after_repeat = views.free.len();

        views.free_ownerless(i2, g2);
        let direct_alive = view_slot_alive(i2 as usize, g2);
        let direct_read = view_slot_read(i2 as usize, g2);
        views.ownerless = saved;

        assert!(!evicted_alive, "free_ownerless eviction must bump view_slot generation");
        assert_eq!(evicted_read, None);
        assert_eq!(free_after_repeat, free_before_repeat, "stale free_ownerless must be a no-op");
        assert!(!direct_alive, "direct free_ownerless must bump view_slot generation");
        assert_eq!(direct_read, None);
        (k1, k2)
    };

    assert!(!parity(k1));
    assert!(!parity(k2));
}

#[test]
fn concurrent_views_entry_and_forget_stress() {
    const RACE_THREADS: usize = 4;
    const RACE_ROUNDS: usize = 256;
    const CHURN_RES: usize = 16;
    const CHURN_ROUNDS: usize = 512;
    let raced = buffers(0x5_D5E3_0000, 4);
    let churned = buffers(0x5_D5F0_0000, CHURN_RES);

    let persistent: Vec<(View, [u32; 2], u64)> = (0..16u32)
        .map(|k| {
            let view = View::Sampler([0x5A3C_0000 + k; 13]);
            let words = words_for(view.clone());
            let key = (u64::from(words[1]) << 32) | u64::from(words[0]);
            assert_eq!(VIEWS.read().unwrap_or_else(|e| e.into_inner()).lookup(&view), Some(words));
            (view, words, key)
        })
        .collect();

    let race_barrier = std::sync::Barrier::new(RACE_THREADS);
    let race_results: [std::sync::Mutex<[u32; 2]>; RACE_THREADS] =
        std::array::from_fn(|_| std::sync::Mutex::new([0, 0]));
    let churn_keys = std::sync::Mutex::new(Vec::<(u64, View)>::new());
    let creators_done = AtomicUsize::new(0);
    let forgetters_done = AtomicUsize::new(0);

    std::thread::scope(|scope| {
        for tid in 0..RACE_THREADS {
            let barrier = &race_barrier;
            let results = &race_results;
            let raced = &raced;
            let persistent = &persistent;
            scope.spawn(move || {
                for round in 0..RACE_ROUNDS {
                    let res = raced[round % 4];
                    let view = raw_view(res, round as u32);
                    let (pv, pwords, pkey) = &persistent[(round + tid) % persistent.len()];
                    assert_eq!(words_for(pv.clone()), *pwords);
                    assert!(key_alive(*pkey));

                    barrier.wait();
                    let got = words_for(view.clone());
                    *results[tid].lock().unwrap() = got;
                    barrier.wait();

                    let first = *results[0].lock().unwrap();
                    assert_eq!(got, first, "double-checked miss must deduplicate concurrent writers");
                    let key = (u64::from(first[1]) << 32) | u64::from(first[0]);
                    assert_eq!(view_of_key(key), Some(view));
                    barrier.wait();

                    if tid == 0 {
                        forget(res);
                    }
                    barrier.wait();
                    assert!(!key_alive(key));
                    assert_eq!(view_of_key(key), None);
                }
            });
        }

        for cid in 0..2usize {
            let churn_keys = &churn_keys;
            let creators_done = &creators_done;
            let persistent = &persistent;
            let churned = &churned;
            scope.spawn(move || {
                for round in 0..CHURN_ROUNDS {
                    for &resource in churned {
                        let view = raw_view(resource, (round as u32) << 2 | cid as u32);
                        let [i, generation] = words_for(view.clone());
                        let key = (u64::from(generation) << 32) | u64::from(i);
                        if let Some(decoded) = view_of_key(key) {
                            assert_eq!(decoded, view);
                        }
                        churn_keys.lock().unwrap().push((key, view));
                    }
                    let (pv, pwords, _) = &persistent[round % persistent.len()];
                    assert_eq!(words_for(pv.clone()), *pwords);
                }
                creators_done.fetch_add(1, Ordering::Release);
            });
        }

        for fid in 0..2usize {
            let creators_done = &creators_done;
            let forgetters_done = &forgetters_done;
            let churned = &churned;
            scope.spawn(move || {
                let mut prev_ended = ended_count();
                while creators_done.load(Ordering::Acquire) < 2 {
                    for &resource in churned.iter().skip(fid).step_by(2) {
                        forget(resource);
                    }
                    let now_ended = ended_count();
                    assert!(now_ended >= prev_ended);
                    prev_ended = now_ended;
                }
                for &resource in churned.iter().skip(fid).step_by(2) {
                    forget(resource);
                }
                forgetters_done.fetch_add(1, Ordering::Release);
            });
        }

        for rid in 0..2usize {
            let churn_keys = &churn_keys;
            let forgetters_done = &forgetters_done;
            let persistent = &persistent;
            scope.spawn(move || {
                let mut seen = Vec::<(u64, View)>::new();
                let mut dead = std::collections::HashSet::<u64>::new();
                let mut last = false;
                let mut iter = 0usize;
                while !last {
                    last = forgetters_done.load(Ordering::Acquire) == 2;
                    let (pv, pwords, pkey) = &persistent[(iter + rid) % persistent.len()];
                    assert_eq!(words_for(pv.clone()), *pwords);
                    assert!(key_alive(*pkey));
                    iter += 1;

                    let guard = churn_keys.lock().unwrap();
                    if guard.len() > seen.len() {
                        seen.extend_from_slice(&guard[seen.len()..]);
                    }
                    drop(guard);

                    for (key, expected) in &seen {
                        if key_alive(*key) {
                            assert!(!dead.contains(key), "key {key:#x} came back to life");
                            if let Some(got) = view_of_key(*key) {
                                assert_eq!(&got, expected);
                            }
                        } else {
                            dead.insert(*key);
                        }
                    }
                }
                assert!(seen.iter().all(|(key, _)| !key_alive(*key)));
            });
        }
    });

    for (pv, pwords, pkey) in &persistent {
        assert_eq!(words_for(pv.clone()), *pwords);
        assert!(parity(*pkey));
    }
    end(raced);
    end(churned);
}
