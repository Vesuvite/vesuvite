//! The title's calls that change what a list's packets find run the lists that hold packets first, or take effect behind them; our own releases and creates do neither. Each test alone in its process: no other test's list may run here.

use super::*;
use crate::test_child::{WaitingList, run_in_isolated_child_with};

const UNORDERED: u32 = 4;

fn texture(flags: u32) -> ResourceDesc {
    ResourceDesc { dimension: 3, alignment: 0, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format: 28, sample_count: 1, sample_quality: 0, layout: 0, flags }
}

fn buffer(bytes: u64) -> ResourceDesc {
    ResourceDesc { dimension: BUFFER, width: bytes, height: 1, format: 0, layout: 1, ..texture(0) }
}

fn properties() -> HeapProperties {
    HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 }
}

/// What the title gets from a create method.
fn made(create: impl FnOnce(*const Iid, *mut This) -> HRESULT) -> This {
    let mut out: This = std::ptr::null();
    let iid = PAGEABLE_IIDS[0];
    assert_eq!(create(&raw const iid, &raw mut out), S_OK);
    out
}

fn committed_texture(desc: ResourceDesc) -> This {
    made(|iid, out| create_committed(std::ptr::null(), &properties(), 0, &desc, 0, std::ptr::null(), iid, out))
}

/// The release in the object's own table, as the title calls it.
fn release(this: This) -> u32 {
    // SAFETY: an object of ours; slot 2 is its release.
    let release: extern "win64" fn(This) -> u32 = unsafe { std::mem::transmute(*(*this).table().add(2)) };
    release(this)
}

fn heap_of(bytes: u64) -> This {
    made(|iid, out| create_heap(std::ptr::null(), &HeapDesc { size: bytes, properties: properties(), alignment: 0, flags: 0 }, iid, out))
}

/// Whether object `this` has not been freed; it may have been.
fn stands(this: This) -> bool {
    const SIZE_ONLY: *mut u8 = std::ptr::null_mut();
    let get: extern "win64" fn(This, *const Iid, *mut u32, *mut u8) -> HRESULT = {
        // SAFETY: slot 3 of a texture's table reads private data by the object's address alone.
        unsafe { std::mem::transmute(RESOURCE_FUNCTIONS.0[3]) }
    };
    let mut size = 0;
    get(this, &MARK, &raw mut size, SIZE_ONLY) == S_OK && size == 1
}

const MARK: Iid = [0x4D; 16];

/// Marks `this` for [`stands`]: the mark goes when it is freed.
fn marked(this: This) -> This {
    // SAFETY: an object of ours; slot 4 of its table sets private data.
    let set: extern "win64" fn(This, *const Iid, u32, *const u8) -> HRESULT = unsafe { std::mem::transmute(*(*this).table().add(4)) };
    assert_eq!(set(this, &MARK, 1, MARK.as_ptr()), S_OK);
    this
}

/// In a child of the test `name`, one without list workers and one with eight.
fn alone(name: &str) -> bool {
    let test = format!("resource::settle_tests::{name}");
    ["0", "8"].iter().any(|workers| {
        run_in_isolated_child_with("VSV_TEST_RELEASE", &test, |child| {
            child.env("VSV_LIST_WORKERS", workers);
        })
    })
}

/// Title memory of its own, `count` times 64 KiB.
fn title_memory(count: usize) -> u64 {
    let memory = Box::leak(vec![0u64; (count + 1) << 13].into_boxed_slice()).as_ptr() as u64;
    memory.next_multiple_of(1 << 16)
}

fn at_address(address: u64, desc: ResourceDesc) -> This {
    made(|iid, out| create_at_address(std::ptr::dangling(), address, &desc, 0, std::ptr::null(), iid, out))
}

fn heap_at(address: u64) -> This {
    // Eight views that shaders see, then the placement.
    let words = [0u32, 8, 1, 0, address as u32, (address >> 32) as u32, 32 * 8, 0];
    made(|iid, out| crate::descriptor::create_heap(std::ptr::null(), words.as_ptr().cast(), iid, out))
}

#[test]
fn the_last_release_of_a_title_object_waits_for_no_list_and_it_ends_behind_those_that_hold_packets() {
    if !alone("the_last_release_of_a_title_object_waits_for_no_list_and_it_ends_behind_those_that_hold_packets") {
        return;
    }
    let zeros = [0u64; 32];
    let ptr = zeros.as_ptr();
    let null = std::ptr::null();
    let list = std::thread::spawn(WaitingList::new).join().unwrap();
    let objects = || {
        [
            ("texture", committed_texture(texture(0))),
            ("target", committed_texture(texture(UNORDERED))),
            ("target at an address", at_address(title_memory(1), texture(UNORDERED))),
            ("buffer", committed_texture(buffer(256))),
            ("heap", heap_of(1 << 16)),
            ("descriptor heap", made(|iid, out| crate::descriptor::create_heap(null, [0u32, 8, 0, 0, 0, 0, 0, 0].as_ptr().cast(), iid, out))),
            ("descriptor heap at an address", heap_at(title_memory(1))),
            ("command signature", made(|iid, out| crate::signature::create(null, ptr.cast(), null, iid, out))),
            ("pipeline", made(|iid, out| crate::pipeline::create_compute(null, ptr.cast(), iid, out))),
        ]
        .map(|(what, object)| (what, marked(object)))
    };
    let held = objects();
    for (what, object) in held {
        object::add_ref(object);
        assert_eq!((release(object), release(object)), (1, 0), "{what}");
        assert!(list.waits() && stands(object), "{what}: its last release runs no list, and a packet finds it");
    }
    let left = resource(held[2].1).data() as u64;
    assert!(target_at(left).is_none() && viewed::found_at(left).nothing(), "a texture is found by its object alone");
    list.sent();
    for (what, object) in held {
        assert!(!stands(object), "{what}: its lists have run");
    }
    for (what, object) in objects() {
        assert_eq!(release(object), 0, "{what}");
        assert!(!stands(object), "{what}: no list holds packets");
    }

    // A heap that a placed resource keeps ends with the resource, by our own release of it.
    list.records();
    let heap = marked(heap_of(1 << 16));
    let placed = made(|iid, out| create_placed(null, heap, 0, &buffer(256), 0, std::ptr::null(), iid, out));
    assert_eq!((release(heap), release(placed)), (1, 0));
    assert!(list.waits() && stands(heap));
    list.sent();
    assert!(!stands(heap));

    // A texture of ours for a placed view, which decoding may let go of.
    list.records();
    let title = title_memory(1);
    let view = texture_at(title, &crate::resource::placed_desc_key(&words(texture(UNORDERED)))).expect("a texture for the view");
    assert!(target_at(title).is_some());
    assert_eq!(evict_placed(title, title + 1), 1);
    drop(view);
    assert!(list.waits(), "neither its create nor its release may wait for a list");
}

fn words(desc: ResourceDesc) -> [u32; 14] {
    // SAFETY: 56 bytes in the description's layout; the callers clear its padding.
    unsafe { std::mem::transmute::<ResourceDesc, [u32; 14]>(desc) }
}

#[test]
fn a_release_runs_the_lists_where_what_comes_after_could_tell() {
    if !alone("a_release_runs_the_lists_where_what_comes_after_could_tell") {
        return;
    }
    let list = std::thread::spawn(WaitingList::new).join().unwrap();
    let ends = |what: &str, object: This| {
        if !list.waits() {
            list.records();
        }
        marked(object);
        assert_eq!(release(object), 0, "{what}");
        assert_eq!(list.waits(), stands(object), "{what}: it ends with the lists");
        !stands(object)
    };
    let memory = title_memory(8);
    let at = |n: u64| memory + n * 0x1_0000;
    view_written(at(0));
    assert!(ends("a view named its address", at_address(at(0), texture(UNORDERED))));
    assert!(ends("a buffer, filled from the title's memory", at_address(at(1), buffer(256))));
    assert!(ends("its first use would read the title's memory", at_address(at(2), texture(0))));
    let heap = heap_of(1 << 16);
    let placed = made(|iid, out| create_placed(std::ptr::null(), heap, 0, &texture(0), 0, std::ptr::null(), iid, out));
    assert!(ends("its first use would read the heap's memory", placed));
    assert!(!ends("its first use reads its own memory", committed_texture(texture(0))));
    assert!(!ends("the host writes it", at_address(at(3), texture(UNORDERED))));
}

/// The title's allocator with a block of room for one target, as it has for its back buffers: whether it is given out, and who gave it back.
static BLOCK: std::sync::Mutex<(bool, Option<std::thread::ThreadId>)> = std::sync::Mutex::new((false, None));

fn block() -> u64 {
    static AT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *AT.get_or_init(|| title_memory(1))
}

extern "win64" fn takes_block(_: usize, _: u64) -> *mut c_void {
    let mut block_taken = BLOCK.lock().unwrap();
    // As the title's heap does, with its lock held (`crate::wcdemand::allocated`).
    crate::list::releases::make_room(block()..block() + 0x1_0000, crate::list::releases::Made { by: "test", what: "block" });
    if std::mem::replace(&mut block_taken.0, true) { std::ptr::null_mut() } else { block() as *mut c_void }
}

extern "win64" fn gives_block(at: *mut c_void, _: u64) {
    assert_eq!(at as u64, block());
    *BLOCK.lock().unwrap() = (false, Some(std::thread::current().id()));
}

#[test]
fn a_target_in_the_title_s_block_gives_it_back_in_its_release_and_the_next_finds_room() {
    if !alone("a_target_in_the_title_s_block_gives_it_back_in_its_release_and_the_next_finds_room") {
        return;
    }
    use_allocator(takes_block, gives_block);
    let list = std::thread::spawn(WaitingList::new).join().unwrap();
    for round in 0..20 {
        let flags = if round % 4 == 3 { 0 } else { UNORDERED };
        let target = committed_texture(texture(flags));
        assert_eq!(resource(target).data() as u64, block());
        let (mut out, iid): (This, _) = (std::ptr::null(), PAGEABLE_IIDS[0]);
        let full = create_committed(std::ptr::null(), &properties(), 0, &texture(flags), 0, std::ptr::null(), &iid, &raw mut out);
        assert_eq!(full, E_OUTOFMEMORY, "there is room for one");
        if !list.waits() {
            list.records();
        }
        // Another thing of the title's that waits for the list, ahead of it.
        let queued = marked(at_address(title_memory(1), texture(UNORDERED)));
        assert_eq!(release(queued), 0);
        assert!(list.waits() && stands(queued));
        BLOCK.lock().unwrap().1 = None;
        assert_eq!(release(target), 0);
        assert_eq!(*BLOCK.lock().unwrap(), (false, Some(std::thread::current().id())), "back at the return, on the title's thread");
        assert!(!list.waits() && !stands(queued), "the lists ran, and what was released before it has ended");
    }
    let text = crate::list::releases::take_text(|n| n as f64);
    assert!(text.contains("title_memory=20]") && text.contains("texture=[at_once=20.00,queued=20.00]"), "{text}");
    list.records();
    list.sent();
    let target = committed_texture(texture(UNORDERED));
    assert_eq!(release(target), 0);
    let text = crate::list::releases::take_text(|n| n as f64);
    assert!(text.contains("title_memory=0]") && text.contains("texture=[at_once=1.00,queued=0.00]"), "no list to run: {text}");
}

#[test]
fn what_is_made_or_viewed_where_a_released_object_waits_finds_the_new_one() {
    if !alone("what_is_made_or_viewed_where_a_released_object_waits_finds_the_new_one") {
        return;
    }
    let list = std::thread::spawn(WaitingList::new).join().unwrap();
    let memory = title_memory(8);
    let at = |n: u64| memory + n * 0x1_0000;
    let released = |object: This| {
        if !list.waits() {
            list.records();
        }
        marked(object);
        assert_eq!(release(object), 0);
        assert!(list.waits() && stands(object));
        object
    };

    let heap = heap_of(2 << 16);
    let placed = |offset, desc: ResourceDesc| made(|iid, out| create_placed(std::ptr::null(), heap, offset, &desc, 0, std::ptr::null(), iid, out));
    let (first, second) = (released(placed(0, buffer(0x1_0000))), released(placed(1 << 16, buffer(256))));
    let address = resource(first).data() as u64;
    let new = placed(0, buffer(256));
    assert!(!stands(first) && !stands(second), "all that waits ends, in order");
    assert_eq!(crate::shadow::extent(address), Some((address, 256)), "the new buffer answers for its address");
    assert_eq!(release(new), 0);

    let old = released(heap_at(at(4)));
    let new = heap_at(at(4));
    assert!(!stands(old));
    let text = crate::list::releases::take_text(|n| n as f64);
    let [first, second] = ["placed:buffer_over_buffer=[n=1,same_place=1,", "create_descriptor_heap:descriptor_heap_over_descriptor_heap=[n=1,same_place=1,"];
    assert!(text.contains("created=2,") && text.contains(first) && text.contains(second) && text.contains("recordings=1,waited_for=1]"), "{text}");
    assert!(crate::descriptor::test_heap_of(at(4) + 32).is_some_and(|heap| std::ptr::eq(heap.cast(), new)), "its slots are the new heap's");
}

#[test]
fn a_released_texture_leaves_its_address_to_the_next_one_with_no_list_run() {
    if !alone("a_released_texture_leaves_its_address_to_the_next_one_with_no_list_run") {
        return;
    }
    let list = std::thread::spawn(WaitingList::new).join().unwrap();
    let memory = title_memory(8);
    let at = |n: u64| memory + n * 0x1_0000;
    let there = |address| (target_at(address), viewed::found_at(address).objects, ADDRESSED.lock().unwrap().get(&address).cloned().unwrap_or_default());
    let releases = |object: This| {
        assert_eq!(release(marked(object)), 0);
        assert!(list.waits() && stands(object) && crate::list::releases::holds(object as usize), "it waits for the list");
        object
    };
    crate::resource::take_callers();
    // Two at one address, which their second create runs the lists for.
    let first = at_address(at(0), ResourceDesc { width: 256, height: 256, ..texture(UNORDERED) });
    let second = at_address(at(0), texture(UNORDERED));
    list.records();
    releases(first);
    assert_eq!(there(at(0)), (Some(second), 1, vec![second as usize]), "the other stays");
    releases(second);
    assert_eq!(there(at(0)), (None, 0, vec![]));
    crate::list::releases::make_room(at(0)..at(4), crate::list::releases::Made { by: "test", what: "allocation" });
    let new = at_address(at(0), texture(UNORDERED));
    let behind = at_address(at(1), buffer(256));
    assert!(list.waits() && stands(first) && stands(second), "nobody waited");
    let now = (Some(new), 1, vec![new as usize]);
    assert_eq!(there(at(0)), now);

    // A view placed there from now on shows the new one.
    view_written(at(0));
    assert!(list.waits() && target_at(at(0)) == Some(new));
    list.sent();
    assert!(!stands(first) && !stands(second));
    assert_eq!(there(at(0)), now, "their ends took nothing of it");
    let text = crate::resource::take_callers().text(|n| n as f64);
    assert!(text.ends_with("texture_addresses=[stay_viewed=0.00,stay_first_use=0.00,stay_title_memory=0.00,left=2.00]"), "{text}");
    let text = crate::list::releases::take_text(|n| n as f64);
    assert!(text.contains("release_queue_settled=[full=0,card=0,old=0,created=0,placed=0,"), "{text}");
    for object in [new, behind] {
        assert_eq!(release(object), 0);
    }
    assert_eq!(there(at(0)), (None, 0, vec![]));
    let text = crate::resource::take_callers().text(|n| n as f64);
    assert!(text.ends_with("texture_addresses=[stay_viewed=1.00,stay_first_use=0.00,stay_title_memory=0.00,left=0.00]"), "{text}");
}

#[test]
fn a_view_written_as_the_texture_is_released_finds_it_until_the_lists_have_run_or_never() {
    if !alone("a_view_written_as_the_texture_is_released_finds_it_until_the_lists_have_run_or_never") {
        return;
    }
    use crate::object::Titles;
    let list = std::thread::spawn(WaitingList::new).join().unwrap();
    let memory = title_memory(8);
    let at = |n: u64| memory + n * 0x1_0000;

    // Between the release's first question and its leaving: today's way.
    let first = at_address(at(0), texture(UNORDERED));
    assert_eq!(resource(first).cannot_wait(), None);
    view_written(at(0));
    assert_eq!(resource(first).leaves(), Err(crate::list::releases::Why::Viewed));
    assert!(target_at(at(0)) == Some(first) && viewed::found_at(at(0)).objects == 1, "a packet of then finds it");
    assert_eq!(release(marked(first)), 0);
    assert!(!list.waits() && !stands(first), "behind every list");

    // After it: nobody finds it, neither then nor later, and no list has to run for that.
    list.records();
    let second = at_address(at(1), texture(UNORDERED));
    assert_eq!((resource(second).cannot_wait(), resource(second).leaves()), (None, Ok(true)));
    view_written(at(1));
    assert!(list.waits() && target_at(at(1)).is_none());
}

/// What the change ends may be a texture, whose end locks the tables on the same thread.
#[test]
fn a_texture_s_leaving_is_told_after_it_left_with_no_table_locked() {
    if !alone("a_texture_s_leaving_is_told_after_it_left_with_no_table_locked") {
        return;
    }
    use crate::descriptor::cardrec::{now::Key, test_rig::stops};
    let _list = std::thread::spawn(WaitingList::new).join().unwrap();
    let at = title_memory(1);
    let object = at_address(at, texture(UNORDERED)) as usize;
    let gate = crate::descriptor::test_gate::TestGate::new();
    let (targets, addressed) = std::thread::scope(|scope| {
        scope.spawn(|| {
            stops::hold_at(stops::Stop::BeforeNote, Some(Key::At(at)), &gate);
            assert_eq!(release(object as This), 0);
        });
        gate.wait_paused();
        let left = (TARGETS_AT.try_lock().map(|t| !t.contains_key(&at)).ok(), ADDRESSED.try_lock().map(|a| !a.contains_key(&at)).ok());
        gate.resume();
        left
    });
    assert_eq!((targets, addressed), (Some(true), Some(true)), "both free, and it is in neither");
}

/// Views written on one thread while another releases the texture there: a lookup after the view's write finds the texture only while it is in both tables, and what is looked up after the release does not find it.
#[test]
fn views_and_releases_of_the_same_textures_at_once_leave_nothing_of_them() {
    if !alone("views_and_releases_of_the_same_textures_at_once_leave_nothing_of_them") {
        return;
    }
    const COUNT: usize = 512;
    let memory = title_memory(COUNT);
    let at = |n: usize| memory + n as u64 * 0x1_0000;
    let textures: Vec<usize> = (0..COUNT).map(|n| at_address(at(n), texture(UNORDERED)) as usize).collect();
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let list = WaitingList::new();
            for (n, &object) in textures.iter().enumerate() {
                if n % 8 == 0 {
                    start.wait();
                }
                list.records();
                assert_eq!(release(object as This), 0);
                assert_ne!(target_at(at(n)), Some(object as This), "{n}: it is released");
            }
        });
        scope.spawn(|| {
            for (n, &object) in textures.iter().enumerate() {
                if n % 8 == 0 {
                    start.wait();
                }
                view_written(at(n));
                let mut found = target_at(at(n)) == Some(object as This);
                for _ in 0..64 {
                    let now = target_at(at(n)) == Some(object as This);
                    assert!(found || !now, "{n}: gone and back");
                    found = now;
                }
            }
        });
    });
    crate::list::releases::empty();
    crate::list::releases::tests::emptied();
    assert!((0..COUNT).all(|n| target_at(at(n)).is_none() && viewed::found_at(at(n)).objects == 0));
}

#[test]
fn releases_creates_views_and_lists_on_eight_threads_find_no_ended_object() {
    if !alone("releases_creates_views_and_lists_on_eight_threads_find_no_ended_object") {
        return;
    }
    const THREADS: usize = 8;
    const ROUNDS: usize = 300;
    std::thread::scope(|scope| {
        for thread in 0..THREADS {
            scope.spawn(move || {
                let list = WaitingList::new();
                let memory = title_memory(4);
                let heap = heap_of(4 << 16);
                let mut standing: [Option<This>; 4] = [None; 4];
                for round in 0..ROUNDS {
                    list.records();
                    let n = (round * 7 + thread) % 4;
                    let address = memory + n as u64 * 0x1_0000;
                    if let Some(old) = standing[n].take() {
                        assert_eq!(target_at(address), Some(old));
                        assert_eq!(release(old), 0);
                    }
                    let new = at_address(address, texture(UNORDERED));
                    assert_eq!(target_at(address), Some(new), "round {round}");
                    standing[n] = Some(new);
                    if round % 50 == 49 {
                        view_written(address);
                    }
                    let own = committed_texture(texture(0));
                    let placed = made(|iid, out| create_placed(std::ptr::null(), heap, n as u64 * 0x1_0000, &buffer(256), 0, std::ptr::null(), iid, out));
                    let at = resource(placed).data() as u64;
                    assert_eq!(crate::shadow::extent(at), Some((at, 256)));
                    assert_eq!((release(placed), release(own)), (0, 0));
                    if round % 5 == thread % 5 {
                        list.resets(round % 2 == 0);
                    }
                }
                for this in standing.into_iter().flatten() {
                    assert_eq!(release(this), 0);
                }
            });
        }
    });
    crate::list::releases::empty();
    crate::list::releases::tests::emptied();
    assert!(!crate::list::releases::would_wait(), "every list is gone, and what waited behind them");
}

fn count(name: &str) -> u64 {
    vesuvite_core::faults::snapshot().iter().find(|e| (e.subsystem, e.name) == ("gpu.lists", name)).map_or(0, |e| e.count)
}

#[test]
fn what_waits_for_no_list_is_counted_while_one_holds_packets() {
    const NAME: &str = "resource::settle_tests::what_waits_for_no_list_is_counted_while_one_holds_packets";
    if !run_in_isolated_child_with("VSV_TEST_COUNTED_WHILE_HELD", NAME, |_| ()) {
        return;
    }
    let title = Box::leak(vec![0u64; 1 << 14].into_boxed_slice()).as_ptr() as u64;
    let words = |flags| crate::resource::placed_desc_key(&unsafe { std::mem::transmute::<ResourceDesc, [u32; 14]>(texture(flags)) });
    let steps: [(&str, &dyn Fn(u64)); 2] = [
        ("alias_pool_freed_while_held", &|_| crate::fixed::pool_freed(vesuvite_gpu_abi::address_map::ALIAS_POOL.at, 1 << 16)),
        ("targets_made_by_views_while_held", &|n| {
            let at = title + n * 0x8000;
            assert!(texture_at(at, &words(0)).is_some() && target_at(at).is_none());
            assert!(texture_at(at, &words(UNORDERED)).is_some() && target_at(at).is_some());
            assert!(texture_at(at, &words(UNORDERED)).is_some(), "made once");
        }),
    ];
    for (name, step) in &steps {
        step(0);
        assert_eq!(count(name), 0, "{name}: no list holds packets");
    }
    let list = std::thread::spawn(WaitingList::new).join().unwrap();
    for (name, step) in &steps {
        step(1);
        assert_eq!(count(name), 1, "{name}");
        assert!(list.waits(), "{name}: no list was run for it");
    }
}

/// The title's write of an unordered view of a texture at `address`, on another thread.
fn view_written(address: u64) {
    let slot = Box::leak(Box::new([0u64; 5])).as_ptr() as u64;
    let words = crate::resource::placed_desc_key(&unsafe { std::mem::transmute::<ResourceDesc, [u32; 14]>(texture(UNORDERED)) });
    let mut desc = [0u32; 16];
    (desc[0], desc[1], desc[10], desc[11]) = (28, 4, address as u32, (address >> 32) as u32);
    let write = move || crate::descriptor::create_placed_uav(std::ptr::null(), &words, &desc, slot.next_multiple_of(8));
    std::thread::spawn(write).join().unwrap();
}

#[test]
fn the_title_s_create_of_a_texture_runs_the_lists_first_where_a_packet_may_find_another_answer() {
    const NAME: &str = "resource::settle_tests::the_title_s_create_of_a_texture_runs_the_lists_first_where_a_packet_may_find_another_answer";
    if !run_in_isolated_child_with("VSV_TEST_TARGET_CREATE", NAME, |_| ()) {
        return;
    }
    const STEP: u64 = 1 << 16;
    let memory = Box::leak(vec![0u64; 5 << 13].into_boxed_slice()).as_ptr() as u64;
    let memory = memory.next_multiple_of(STEP);
    let at_address = |n: u64, desc: ResourceDesc| {
        made(|iid, out| create_at_address(std::ptr::dangling(), memory + n * STEP, &desc, 0, std::ptr::null(), iid, out))
    };
    let committed = |_, desc| committed_texture(desc);
    let committed3 = |_, desc: ResourceDesc| {
        made(|iid, out| create_committed3(std::ptr::null(), &properties(), 0, &desc, 0, std::ptr::null(), std::ptr::null(), 0, std::ptr::null(), iid, out))
    };
    let heap = heap_of(4 * STEP);
    let placed = |n: u64, desc: ResourceDesc| made(|iid, out| create_placed(std::ptr::null(), heap, n * STEP, &desc, 0, std::ptr::null(), iid, out));
    let list = std::thread::spawn(WaitingList::new).join().unwrap();
    let runs = |create: &dyn Fn(u64, ResourceDesc) -> This, n, desc| {
        if !list.waits() {
            list.records();
        }
        let object = create(n, desc);
        (!list.waits(), object)
    };

    for (what, create) in [("committed", &committed as &dyn Fn(_, _) -> _), ("committed 3", &committed3)] {
        for flag in [0, 1, 2, UNORDERED] {
            let (ran, _) = runs(create, 0, ResourceDesc { format: if flag == 2 { 40 } else { 28 }, ..texture(flag) });
            assert!(!ran, "{what}: memory of its own, named by no view ({flag})");
        }
    }

    for (what, create, start, any) in [("placed", &placed as &dyn Fn(_, _) -> _, resource(placed(0, buffer(256))).data() as u64, false), ("at an address", &at_address, memory, true)] {
        let ran = |n, desc| runs(create, n, desc).0;
        assert!(!ran(0, texture(UNORDERED)), "{what}: named by no view");
        assert!(ran(0, texture(UNORDERED)), "{what}: another stands there");
        assert!(!ran(0, buffer(256)), "{what}: a buffer");
        assert_eq!(ran(0, texture(0)), any, "{what}: one the title fills");

        list.records();
        view_written(start + STEP);
        assert!(list.waits());
        assert_eq!(ran(1, texture(0)), any, "{what}: one the title fills, where a view was placed");
        view_written(start + 2 * STEP);
        assert!(ran(2, texture(1)), "{what}: a view was placed there");

        view_written(start + 3 * STEP + 0x2000);
        assert!(!ran(3, texture(UNORDERED)), "{what}: a view further into its memory asks with its own address");
        // The view after the create: the packets that name it want the new texture.
        view_written(start + 3 * STEP);
        assert!(list.waits() && target_at(start + 3 * STEP).is_some());
    }

    let (_, first) = runs(&at_address, 4, texture(UNORDERED));
    assert_eq!(release(first), 0);
    let (ran, second) = runs(&at_address, 4, texture(UNORDERED));
    assert!(!ran, "the one that stood there waits for the list, but not at its address");
    assert_eq!(release(second), 0);
}

#[test]
fn creates_and_views_at_the_same_addresses_on_eight_threads_never_miss_a_wait() {
    const NAME: &str = "resource::settle_tests::creates_and_views_at_the_same_addresses_on_eight_threads_never_miss_a_wait";
    if !run_in_isolated_child_with("VSV_TEST_CREATE_RACES", NAME, |_| ()) {
        return;
    }
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    const ADDRESSES: usize = 512;
    const STEP: u64 = 1 << 16;
    let memory = Box::leak(vec![0u64; (ADDRESSES + 1) << 13].into_boxed_slice()).as_ptr() as u64;
    let memory = memory.next_multiple_of(STEP);
    let words = crate::resource::placed_desc_key(&unsafe { std::mem::transmute::<ResourceDesc, [u32; 14]>(texture(UNORDERED)) });
    let (viewed, stands): (Vec<_>, Vec<_>) = (0..ADDRESSES).map(|_| (AtomicBool::new(false), AtomicBool::new(false))).unzip();
    let (due, spared) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let start = std::sync::Barrier::new(8);
    std::thread::scope(|scope| {
        for thread in 0..8 {
            let (viewed, stands, due, spared, start) = (&viewed, &stands, &due, &spared, &start);
            scope.spawn(move || {
                let slot = [0u64; 5];
                let slot = (slot.as_ptr() as u64).next_multiple_of(8);
                start.wait();
                for n in 0..ADDRESSES {
                    let at = memory + n as u64 * STEP;
                    // Two of the threads create, others at each address.
                    if (n + thread) % 4 != 0 {
                        let mut desc = [0u32; 16];
                        (desc[0], desc[1], desc[10], desc[11]) = (28, 4, at as u32, (at >> 32) as u32);
                        crate::descriptor::create_placed_uav(std::ptr::null(), &words, &desc, slot);
                        viewed[n].store(true, Ordering::Release);
                        continue;
                    }
                    let must = viewed[n].load(Ordering::Acquire) || stands[n].load(Ordering::Acquire);
                    let ran = before_target(viewed::Entry::AtAddress, &texture(UNORDERED), at);
                    assert!(ran || !must, "{at:#x}: a view or a texture was there before the create");
                    due.fetch_add(usize::from(must), Ordering::Relaxed);
                    spared.fetch_add(usize::from(!ran), Ordering::Relaxed);
                    made(|iid, out| create_at_address(std::ptr::dangling(), at, &texture(UNORDERED), 0, std::ptr::null(), iid, out));
                    stands[n].store(true, Ordering::Release);
                    assert!(target_at(at).is_some());
                }
            });
        }
    });
    let (due, spared) = (due.into_inner(), spared.into_inner());
    assert!(due > 0 && due + spared <= 2 * ADDRESSES, "{due} due, {spared} spared");
    assert!((0..ADDRESSES).all(|n| viewed::found_at(memory + n as u64 * STEP) == viewed::Found { viewed: true, objects: 2 }));
}
