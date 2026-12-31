//! The addresses that placed views name, the texture objects that stand at one, and the counts of the title's creates and releases.

use super::*;
use crate::resource::addresses::ADDRESS;
use crate::test_child::run_in_isolated_child_with;

const BASE: u64 = 0x5E_0000_0000;

fn texture(flags: u32) -> ResourceDesc {
    ResourceDesc { dimension: 3, alignment: 0, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format: 28, sample_count: 1, sample_quality: 0, layout: 0, flags }
}

fn words(desc: ResourceDesc) -> [u32; 14] {
    // SAFETY: 56 bytes of a description; its padding is cleared.
    placed_desc_key(&unsafe { std::mem::transmute::<ResourceDesc, [u32; 14]>(desc) })
}

fn view(address: u64) -> [u32; 16] {
    let mut desc = [0u32; 16];
    (desc[0], desc[1], desc[10], desc[11]) = (28, 4, address as u32, (address >> 32) as u32);
    desc
}

#[repr(align(32))]
struct Slot([u32; 8]);

fn slots(count: usize) -> &'static [Slot] {
    Box::leak((0..count).map(|_| Slot([0; 8])).collect())
}

fn handle(slot: &Slot) -> u64 {
    std::ptr::from_ref(slot) as u64
}

/// The title's write of an unordered view of a texture at `address` into `slot`.
fn write_view(address: u64, slot: &Slot) {
    crate::descriptor::create_placed_uav(std::ptr::null(), &words(texture(4)), &view(address), handle(slot));
}

#[test]
fn a_set_holds_the_4_kib_of_each_address_put_in_and_no_other() {
    static SET: Viewed = Addresses::new();
    let set = &SET;
    let edge = 1u64 << Viewed::LEAF;
    for at in [0x1000, 0x4_0000, edge - 1, edge, (1 << ADDRESS) - 1] {
        assert!(!set.contains(at), "{at:#x}");
        set.insert(at);
        set.insert(at);
        assert!(set.contains(at) && set.contains(at & !0xFFF) && set.contains(at | 0xFFF), "{at:#x}");
    }
    for at in [0, 0x2000, 0x3_FFFF, 0x4_1000, edge - 0x1001, edge + 0x1000, 2 * edge, (1 << ADDRESS) - 0x1001] {
        assert!(!set.contains(at), "{at:#x}");
    }
    set.insert(1 << ADDRESS);
    assert!(set.contains(1 << ADDRESS) && set.contains(u64::MAX), "one it has no bit for counts as in it");
}

#[test]
fn every_write_of_a_placed_texture_view_names_its_address() {
    let slot = &slots(1)[0];
    let memory = Box::leak(vec![0u64; 7 << 13].into_boxed_slice()).as_ptr() as u64;
    let at = |n: u64| memory.next_multiple_of(1 << 16) + n * 0x1_0000;
    let shown = |n: u64| found_at(at(n)).viewed;
    let srv = |resource: [u32; 14], address| crate::descriptor::create_placed_srv(std::ptr::null(), &resource, &view(address), handle(slot));

    write_view(at(0), slot);
    assert!(shown(0), "an unordered view");
    srv(words(texture(0)), at(1));
    assert!(shown(1), "a shader view of a texture that no object stands for");
    let mut target: This = std::ptr::null();
    assert_eq!(create_at_address(std::ptr::dangling(), at(5), &texture(4), 0, std::ptr::null(), &PAGEABLE_IIDS[0], &mut target), S_OK);
    srv(words(texture(0)), at(5));
    assert!(shown(5), "a shader view at a target");
    crate::mips::view_of(&words(texture(0)), &view(at(2)), handle(slot), false);
    assert!(shown(2), "the title's own writer of handles' views, given an address");

    let mut buffer = words(texture(0));
    (buffer[0], buffer[4]) = (BUFFER, 256);
    srv(buffer, at(3));
    crate::descriptor::create_placed_uav(std::ptr::null(), &buffer, &view(at(3)), handle(slot));
    write_view(at(4), slot);
    assert!(!shown(3), "a buffer's view asks for no texture");
    assert!(shown(4) && !shown(6));
}

#[test]
fn an_object_stands_at_its_address_from_its_making_to_its_end() {
    let memory = Box::leak(vec![0u64; 1 << 15].into_boxed_slice()).as_ptr() as u64;
    let at = memory.next_multiple_of(1 << 16);
    let objects = || found_at(at).objects;
    let make = |flags| {
        let mut out: This = std::ptr::null();
        let device = std::ptr::dangling();
        assert_eq!(create_at_address(device, at, &texture(flags), 0, std::ptr::null(), &PAGEABLE_IIDS[0], &mut out), S_OK);
        out
    };
    assert_eq!(objects(), 0);
    let title = make(0);
    let target = make(4);
    assert_eq!(objects(), 2);
    let ours = texture_at(at, &words(texture(0))).expect("a texture for a view");
    assert_eq!(objects(), 3);
    for object in [target, title] {
        object::release_boxed::<Resource>(object);
    }
    assert_eq!(objects(), 1);
    assert_eq!(evict_placed(at, at + 1), 1);
    drop(ours);
    crate::reclaim::release(crate::reclaim::HOST.retire_now(crate::frame::submitted(), Vec::new()).ready);
    assert!(objects() <= 1);

    let mut out: This = std::ptr::null();
    let unknown = [0xA5u8; 16];
    assert_ne!(create_at_address(std::ptr::null(), at + (1 << 16), &texture(0), 0, std::ptr::null(), &unknown, &mut out), S_OK);
    assert_eq!(found_at(at + (1 << 16)).objects, 0, "one refused is gone");
}

#[test]
fn views_written_on_eight_threads_are_in_the_set_before_their_records_are_read() {
    const THREADS: usize = 8;
    const ADDRESSES: usize = 4096;
    const FIRST: u64 = BASE + 0x10_0000_0000;
    let records = slots(ADDRESSES);
    let start = std::sync::Barrier::new(THREADS);
    let read: usize = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..THREADS)
            .map(|thread| {
                let start = &start;
                scope.spawn(move || {
                    start.wait();
                    let mut read = 0;
                    for n in 0..ADDRESSES {
                        if n % THREADS == thread {
                            write_view(FIRST + n as u64 * 0x1_0000, &records[n]);
                        }
                        // The slot another thread writes at this moment, and one it may just have written.
                        for near in [n, n.saturating_sub(THREADS)] {
                            let (key, _) = crate::descriptor::view_with_key(handle(&records[near]), false);
                            if key == 0 {
                                continue;
                            }
                            let address = crate::descriptor::placed_address(key as u32, (key >> 32) as u32).expect("a placed view's record");
                            assert_eq!(address, FIRST + near as u64 * 0x1_0000);
                            assert!(found_at(address).viewed, "{address:#x}: its record was read and the set did not have it");
                            read += 1;
                        }
                    }
                    read
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).sum()
    });
    assert!(read > ADDRESSES, "{read} records read");
}

#[test]
fn creates_and_last_releases_are_counted_by_what_was_found() {
    const NAME: &str = "resource::viewed::tests::creates_and_last_releases_are_counted_by_what_was_found";
    if !run_in_isolated_child_with("VSV_TEST_CALLERS", NAME, |_| ()) {
        return;
    }
    assert_eq!(take_callers(), Callers::default());
    let list = std::thread::spawn(crate::test_child::WaitingList::new).join().unwrap();
    let (none, viewed, standing) = (Found { viewed: false, objects: 0 }, Found { viewed: true, objects: 0 }, Found { viewed: true, objects: 2 });
    for (entry, found) in [(Entry::Committed, none), (Entry::Placed, viewed), (Entry::AtAddress, standing), (Entry::AtAddress, none)] {
        created(entry, &texture(4), BASE, found);
    }
    let texture = test_committed_texture(&words(texture(0)));
    let at = resource(texture).data() as u64;
    write_view(at, &slots(1)[0]);
    stands(at);
    assert_eq!(resource_release(texture), 0);
    assert!(!list.waits());
    let mut heap: This = std::ptr::null();
    let properties = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
    assert_eq!(create_heap(std::ptr::null(), &HeapDesc { size: 1 << 16, properties, alignment: 0, flags: 0 }, &PAGEABLE_IIDS[0], &mut heap), S_OK);
    object::release_titles::<Heap>(heap);

    let counted = take_callers();
    assert_eq!(counted, Callers { creates: [1, 0, 1, 2], why: [2, 1, 2, 2], places: [1, 0, 0, 0], releases: vec![("resource::heap::Heap", [1, 0, 0, 0]), ("texture", [1, 1, 1, 1])] });
    assert_eq!(
        counted.text(|n| n as f64 / 2.0),
        "target_creates=[committed=0.50,committed_3=0.00,placed=0.50,at_address=1.00,viewed=1.00,standing=0.50,neither=1.00,neither_while_held=1.00] \
         releases=[resource::heap::Heap=[all=0.50,while_held=0.00,viewed=0.00,others_standing=0.00],texture=[all=0.50,while_held=0.50,viewed=0.50,others_standing=0.50]] \
         texture_addresses=[stay_viewed=0.50,stay_first_use=0.00,stay_title_memory=0.00,left=0.00]"
    );
    assert_eq!(take_callers(), Callers::default());
}

#[test]
fn the_first_calls_of_a_kind_are_said_apart_for_those_while_lists_held_packets() {
    let first = FirstCalls::new();
    for held in [true, false] {
        let said = (0..20).filter(|_| first.caller(held).is_some()).count();
        assert_eq!(said, FirstCalls::MOST as usize, "{held}");
    }
}

/// Prints what a view's write adds, on one thread and on eight that share the addresses.
#[test]
#[ignore = "a timing, nothing asserted"]
fn time_of_naming_an_address_that_was_named_before() {
    const VIEWS: u64 = 10_000;
    const ROUNDS: u64 = 1_000;
    let resource = words(texture(0));
    let views: Vec<_> = (0..VIEWS).map(|n| view(BASE + 0x20_0000_0000 + n * 0x1_0000)).collect();
    for threads in [1, 8] {
        let all = |rounds| {
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                views.iter().for_each(|desc| view_named(std::hint::black_box(&resource), std::hint::black_box(desc)));
            }
            started.elapsed()
        };
        all(1);
        let took: Vec<_> = std::thread::scope(|scope| {
            let running: Vec<_> = (0..threads).map(|_| scope.spawn(|| all(ROUNDS))).collect();
            running.into_iter().map(|t| t.join().unwrap()).collect()
        });
        let longest = took.into_iter().max().unwrap();
        println!("{threads} threads: {:.2} ns a view", longest.as_nanos() as f64 / (VIEWS * ROUNDS) as f64);
    }
}
