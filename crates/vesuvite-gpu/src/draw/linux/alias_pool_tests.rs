//! Title buffers of the alias pool as parts of its one buffer on the card (`crate::fixed::alias`).

use vesuvite_gpu_abi::address_map::ALIAS_POOL;
use vesuvite_gpu_abi::{BufferId, CmdListHandle};

use super::tests::{FIXED, MockDrawBackend};
use super::*;
use crate::fixed::alias;
use crate::shader_interface::RefusalKind;

const LINE: u64 = 64 << 10;
const GIB: u64 = 1 << 30;

const CHUNK: u64 = 2 << 20;

/// Bytes of card memory the pool holds.
fn card() -> u64 {
    crate::hostmem::now().pools[crate::hostmem::Pool::AliasPool as usize][crate::hostmem::Place::Card as usize]
}

/// A buffer as the title makes one at an address (device method 0x428) and lets it go (the object's own release).
struct TitleBuffer(crate::object::This);

impl TitleBuffer {
    fn new(at: u64, len: u64) -> Self {
        Self(crate::resource::test_buffer_at(at, len))
    }
}

impl Drop for TitleBuffer {
    fn drop(&mut self) {
        // SAFETY: the object's own table; the third method is its release.
        let left = unsafe {
            let release: extern "win64" fn(crate::object::This) -> u32 = std::mem::transmute(*(*self.0.cast::<*const *const ()>()).add(2));
            release(self.0)
        };
        assert_eq!(left, 0);
    }
}

fn count(name: &str) -> u64 {
    vesuvite_core::faults::snapshot().iter().find(|e| e.name == name).map_or(0, |e| e.count)
}

#[test]
fn every_title_buffer_of_the_pool_is_a_part_of_one_buffer_at_its_own_address() {
    if !crate::test_child::run_in_isolated_child_with(
        "VSV_TEST_ALIAS_POOL",
        "draw::linux::alias_pool_tests::every_title_buffer_of_the_pool_is_a_part_of_one_buffer_at_its_own_address",
        |_| (),
    ) {
        return;
    }
    let mut backend = MockDrawBackend::new();
    backend.makes_fixed = true;
    crate::backend::install_backend(Box::new(backend));
    assert!(alias::alias_pool_at_start().unwrap().contains("card address 0x1a00000000"));
    let pool = BufferId::from_parts(FIXED, 1);

    // At the start, over 1 GiB and 4 GiB, and at the end.
    let at = [(0, 3 * LINE), (GIB - LINE, 2 * LINE), (4 * GIB - LINE, 2 * LINE), (ALIAS_POOL.len - LINE, LINE)];
    let buffers = at.map(|(from, len)| TitleBuffer::new(ALIAS_POOL.at + from, len));
    assert_eq!(alias::take_zeros().ranges, at, "each starts zeroed, and nothing else is touched");
    // Memory in 2 MiB: under the two at a border both sides have some.
    assert_eq!(card(), 6 * CHUNK);
    for (from, len) in at {
        let (first, last) = (ALIAS_POOL.at + from, ALIAS_POOL.at + from + len - 4);
        for address in [first, last] {
            let copy = crate::shadow::find(address, 4).expect("the pool's");
            assert_eq!((copy.buffer, copy.gpu(address), copy.offset(address)), (pool, address, address - ALIAS_POOL.at));
            assert!(copy.owned() && copy.only_the_card_has_it() && copy.only_held());
        }
    }

    // Elements of 12 bytes lie on a line's grid for every buffer, whatever line it starts on.
    let copy = crate::shadow::find(ALIAS_POOL.at, 4).unwrap();
    for (from, _) in at {
        let address = ALIAS_POOL.at + from + 36;
        if copy.offset(address).is_multiple_of(12) {
            continue;
        }
        let (grid, offset, bytes) = copy.on_element(address, 12).expect("a buffer from that line on");
        assert!(offset.is_multiple_of(12) && offset + u64::from(grid.index() - FIXED) * LINE == from + 36, "{from:#x}");
        assert_eq!(offset + copy.left(address), bytes, "to the pool's end");
    }

    // A root view goes on past its title buffer, as the console's has no end: to the pool's, or as far as 32 bits reach.
    let list = HostList::new(CmdListHandle::from_parts(0x1b1, 1));
    let mut state = State::default();
    state.set_view(true, 0, ALIAS_POOL.at + 256, 64);
    let zero = BdaBuffer { addr: 0x5A5A_0000, size_bytes: 64, _pad: 0 };
    let got = state.resolve_root_desc(&list, true, RootDescKind::Uav, 0, true, true, zero).expect("resolved");
    assert_eq!((got.addr, u64::from(got.size_bytes)), (ALIAS_POOL.at + 256, u64::from(u32::MAX)));

    // A view with a size that ends past its title buffer is counted, one that fills it is not.
    let past = || count("alias_pool_sized_past_end");
    let before = past();
    let _ = crate::shadow::find(ALIAS_POOL.at + LINE, 2 * LINE);
    assert_eq!(past(), before);
    let _ = crate::shadow::find(ALIAS_POOL.at + LINE, 2 * LINE + 4);
    assert_eq!(past(), before + 1);
    let views = || (crate::fixed::past_end::ALIAS.counts()[0], count("alias_pool_past_end"));
    let before = views();
    let mut named = 0;
    for (address, size) in [(LINE, 2 * LINE), (LINE, 2 * LINE + 4), (LINE, 0), (LINE, 2 * LINE + 8)] {
        crate::fixed::past_end::root_view(ALIAS_POOL.at + address, size, false, ("a shader", 0, 3), || {
            named += 1;
            "a shader".to_owned()
        });
    }
    assert_eq!((views(), named), ((before.0 + 4, before.1 + 2), 2), "named once, and once more as it ended past");
    let before = views();
    assert_eq!(crate::draw::binds_root_view(&list, "a program", ALIAS_POOL.at + 256), Some(ALIAS_POOL.at + 256));
    assert_eq!(views(), (before.0 + 1, before.1), "one of a pipeline on records asks too");
    assert_eq!(alias::left_in_title_buffer(ALIAS_POOL.at + 256), Some(Some(3 * LINE - 256)), "what a capture keeps of it");
    assert_eq!((alias::left_in_title_buffer(ALIAS_POOL.at + 3 * LINE), alias::left_in_title_buffer(ALIAS_POOL.end())), (Some(None), None));

    // A frame reset: the buffers go and others come, each zeroed once.
    drop(buffers);
    assert_eq!(alias::left_in_title_buffer(ALIAS_POOL.at + 256), Some(None), "the last release took it out");
    let after = TitleBuffer::new(ALIAS_POOL.at + LINE, 4 * LINE);
    let zeros = alias::take_zeros();
    assert_eq!((zeros.buffer, &zeros.ranges[..]), (Some(pool), &[(LINE, 4 * LINE)][..]));
    assert!(alias::take_zeros().is_empty());
    zeros.dropped();
    assert_eq!(alias::take_zeros().ranges, [(LINE, 4 * LINE)], "a submission that never ran leaves them for the next");

    // The title frees the pool with a buffer still held: the next one there is over nothing, and gets its zeros.
    let over = count("alias_pool_over_live");
    crate::fixed::pool_freed(ALIAS_POOL.at, 54_051 << 16);
    let next = TitleBuffer::new(ALIAS_POOL.at, 5 * LINE);
    assert_eq!((alias::take_zeros().ranges, count("alias_pool_over_live")), (vec![(0, 5 * LINE)], over));
    drop(after);
    assert_eq!(alias::left_in_title_buffer(ALIAS_POOL.at + LINE), Some(Some(4 * LINE)), "the late release is the old one's");
    let _over = TitleBuffer::new(ALIAS_POOL.at + LINE, LINE);
    assert_eq!((count("alias_pool_over_live"), alias::take_zeros().ranges), (over + 1, vec![]), "the bytes of the one that is there stay");
    drop(next);
}

/// A list that may read a title buffer holds its memory; then it goes, unless another title buffer lies in the same 2 MiB.
#[test]
fn a_title_buffers_memory_goes_after_the_lists_that_may_read_it() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_ALIAS_MEMORY", "draw::linux::alias_pool_tests::a_title_buffers_memory_goes_after_the_lists_that_may_read_it", |_| ()) {
        return;
    }
    let mut backend = MockDrawBackend::new();
    backend.makes_fixed = true;
    crate::backend::install_backend(Box::new(backend));
    alias::alias_pool_at_start().unwrap();
    assert_eq!(card(), 0, "addresses only");
    let (one, next) = (TitleBuffer::new(ALIAS_POOL.at, 5 * CHUNK - LINE), TitleBuffer::new(ALIAS_POOL.at + 5 * CHUNK - LINE, LINE));
    let _far = TitleBuffer::new(ALIAS_POOL.at + 8 * GIB, LINE);
    assert_eq!(card(), 6 * CHUNK);
    let mut list = crate::reclaim::Live::default();
    list.begin();
    drop(one);
    crate::frame::reap();
    assert_eq!(card(), 6 * CHUNK, "a list recorded before may read it");
    list.end();
    crate::frame::reap();
    assert_eq!(card(), 2 * CHUNK, "nothing was mapped yet: it goes at once, but for the part another one lies in");
    drop(next);
}

#[test]
fn a_title_buffer_the_card_has_no_memory_for_is_counted() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_ALIAS_FULL", "draw::linux::alias_pool_tests::a_title_buffer_the_card_has_no_memory_for_is_counted", |_| ()) {
        return;
    }
    let mut backend = MockDrawBackend::new();
    (backend.makes_fixed, backend.refuses_placed) = (true, true);
    crate::backend::install_backend(Box::new(backend));
    alias::alias_pool_at_start().unwrap();
    let _buffer = TitleBuffer::new(ALIAS_POOL.at, LINE);
    assert_eq!((count("alias_pool_no_memory"), card()), (1, 0));
}

#[test]
fn a_small_card_keeps_a_buffer_for_each_title_buffer() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_ALIAS_SMALL", "draw::linux::alias_pool_tests::a_small_card_keeps_a_buffer_for_each_title_buffer", |c| {
        c.env("VSV_ALIAS_SHARE", "1");
    }) {
        return;
    }
    let mut backend = MockDrawBackend::new();
    backend.makes_fixed = true;
    crate::backend::install_backend(Box::new(backend));
    assert!(alias::alias_pool_at_start().unwrap().contains("shared memory (as on a card with little memory, by VSV_ALIAS_SHARE=1)"));
    let _buffer = TitleBuffer::new(ALIAS_POOL.at, LINE);
    assert!(crate::shadow::meets_registered(ALIAS_POOL.at as usize, 4), "the title buffers' table has it, as before");
    assert_eq!(alias::left_in_title_buffer(ALIAS_POOL.at), None);
}

#[test]
fn no_card_memory_for_the_pool_ends_the_start() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_ALIAS_NONE", "draw::linux::alias_pool_tests::no_card_memory_for_the_pool_ends_the_start", |_| ()) {
        return;
    }
    crate::backend::install_backend(Box::new(MockDrawBackend::new()));
    let refused = alias::alias_pool_at_start().unwrap_err();
    assert!(refused.kind == RefusalKind::Addresses && refused.detail.contains("12 GiB"), "{refused:?}");
}

const RADV_LACK: &str = "the driver's largest buffer is 4 GiB";

/// Whether this is the child, with a driver that cannot hold the pool and `VSV_ALIAS_SHARE` as `switch` says.
fn on_a_driver_that_lacks_it(test: &str, switch: Option<&str>) -> bool {
    let child = crate::test_child::run_in_isolated_child_with("VSV_TEST_ALIAS_LACK", &format!("draw::linux::alias_pool_tests::{test}"), |c| {
        match switch {
            Some(value) => c.env("VSV_ALIAS_SHARE", value),
            None => c.env_remove("VSV_ALIAS_SHARE"),
        };
    });
    if child {
        let mut backend = MockDrawBackend::new();
        // It would make the buffers: only its answer keeps the pool off the big way.
        (backend.makes_fixed, backend.lacks_reserved) = (true, Some(RADV_LACK));
        crate::backend::install_backend(Box::new(backend));
    }
    child
}

#[test]
fn a_driver_that_cannot_hold_the_pool_takes_the_small_way_by_itself() {
    if !on_a_driver_that_lacks_it("a_driver_that_cannot_hold_the_pool_takes_the_small_way_by_itself", None) {
        return;
    }
    let areas = crate::areas::at_start().unwrap();
    assert!(areas.contains("96 MiB mapped, 0 MiB card-only") && areas.contains(&format!("({RADV_LACK}: the rest made as they are needed)")), "{areas}");
    assert_eq!(alias::alias_pool_at_start().unwrap(), format!("alias pool     shared memory ({RADV_LACK})"));
    assert_eq!(alias::left_in_title_buffer(ALIAS_POOL.at), None, "no buffer over the window");
}

#[test]
fn a_driver_that_cannot_hold_the_pool_shares_it_with_the_switch_on_1_too() {
    if !on_a_driver_that_lacks_it("a_driver_that_cannot_hold_the_pool_shares_it_with_the_switch_on_1_too", Some("1")) {
        return;
    }
    assert_eq!(alias::alias_pool_at_start().unwrap(), format!("alias pool     shared memory (as on a card with little memory, by VSV_ALIAS_SHARE=1, and {RADV_LACK})"));
}

#[test]
fn the_switch_on_0_is_a_refused_start_on_a_driver_that_cannot_hold_the_pool() {
    if !on_a_driver_that_lacks_it("the_switch_on_0_is_a_refused_start_on_a_driver_that_cannot_hold_the_pool", Some("0")) {
        return;
    }
    let refused = alias::alias_pool_at_start().unwrap_err();
    assert_eq!((refused.kind, refused.detail.as_str()), (RefusalKind::Switch, "VSV_ALIAS_SHARE=0 asks for the alias pool in 3 sparse buffers of 12 GiB, and the driver's largest buffer is 4 GiB: leave it unset"));
}

#[test]
fn a_driver_that_holds_the_pool_says_the_same_lines_as_ever() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_ALIAS_HELD", "draw::linux::alias_pool_tests::a_driver_that_holds_the_pool_says_the_same_lines_as_ever", |c| {
        c.env_remove("VSV_ALIAS_SHARE");
    }) {
        return;
    }
    let mut backend = MockDrawBackend::new();
    backend.makes_fixed = true;
    crate::backend::install_backend(Box::new(backend));
    let areas = crate::areas::at_start().unwrap();
    assert!(areas.contains("256 MiB mapped, 384 MiB card-only") && areas.contains("(the next made as they are needed)"), "{areas}");
    assert_eq!(alias::alias_pool_at_start().unwrap(), "alias pool     12 GiB of addresses at card address 0x1a00000000 (title 0x1a00000000), refused 0; memory as its buffers are made");
}
