//! Binds of records on the recording backend, each test alone in its process: the title's heap at its address, records written as its view calls write them, tables beside them.

use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use vesuvite_gpu_abi::graphics_heap::HELD;
use vesuvite_gpu_abi::push_plan::{Kind, PushPlan, ROOTS_AT, RootKind, Side, StagePlan, Wanted, What, place_roots};
use vesuvite_gpu_abi::view_record::{Content, NULL_TABLE, UNMADE_SLOT, WORD_SLOT, ZEROS, null, pack};
use vesuvite_gpu_abi::{CmdListHandle, PipelineId};

use super::super::draw::micro_capture_tests::{BackendAdapter, RecordingMicroCaptureBackend, SimRecordsBind, UnboundedIndirectGuard, make_compute_pipeline, title_compute_pipeline};
use super::super::{DropReason, DROPPED, State};
use super::differs::{Compared, compare};
use super::late::Words;
use super::facts;
use super::report::{F, N, counted, faulted, found_in};
use crate::descriptor::View;
use crate::descriptor::cardrec::test_rig::{InSlot, Rig};
use crate::descriptor::cardrec::{TableNote, at_bind, bound, versions};
use crate::fixed::{CardAt, HeapName};
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::{HostPipeline, TablePlan};
use crate::pipeline::interface::PipelineLayout;
use crate::tablefill::test_tables::{layout, persistent_table};

/// Places the title's views are written at; its tables lie behind them.
const VIEWS: u32 = 1024;
const MAPPED: usize = 1 << 20;
pub(super) const TABLE: u8 = 0;
const CONSTANTS: u8 = 1;
pub(super) const PERSISTENT: u8 = 2;

pub(in crate::draw::linux) struct Bench {
    pub(in crate::draw::linux) backend: Arc<RecordingMicroCaptureBackend>,
    pub(in crate::draw::linux) rig: Rig,
    pub(in crate::draw::linux) state: State,
    lists: u32,
    /// The next free place for a table.
    free: u32,
    views: u32,
}

#[path = "short_tests.rs"]
mod short;
#[path = "bind_cost_tests.rs"]
mod bind_cost;
#[path = "bind_entries_tests.rs"]
mod bind_entries;
#[path = "ended_tests.rs"]
mod ended;
#[path = "structures_tests.rs"]
mod structures;
#[path = "told_tests.rs"]
mod told;
#[path = "picks_tests.rs"]
mod picked;
#[path = "passed_tests.rs"]
mod passed;
#[path = "freed_tests.rs"]
mod freed;

fn alone(name: &str) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_BIND", &format!("draw::linux::records::live_tests::{name}"), |_| ())
}

impl Bench {
    pub(super) fn new() -> Self {
        Self::over(RecordingMicroCaptureBackend::new(65535))
    }

    pub(super) fn over(backend: Arc<RecordingMicroCaptureBackend>) -> Self {
        backend.accept_views.store(true, Relaxed);
        crate::backend::install_backend(Box::new(BackendAdapter(Arc::clone(&backend))));
        crate::host::host().expect("a host");
        crate::test_pages::map(HELD.at, MAPPED, crate::test_pages::Access::Write);
        let places = (MAPPED / 32) as u32;
        let heap = Box::leak(crate::descriptor::test_view_heap_at(HELD.at, places));
        crate::descriptor::test_register(heap);
        let rig = Rig::over(HELD.at, VIEWS, 1024).installed();
        // Nothing of the title's is on the card at its own address.
        *rig.card.odd.lock().unwrap() = Some((0, CardAt::NotMoved(HeapName::Coherent)));
        let mut state = State::default();
        state.set_heaps(&[std::ptr::from_ref(heap) as This]);
        Self { backend, rig, state, lists: 0x9000, free: VIEWS, views: 0 }
    }

    /// The fed copy of the title's graphics heap, with its lines, and 64 KiB of title memory there, all 0x3c, 1 MiB in.
    fn fed(&self) -> (Arc<crate::shadow::Shadow>, u64) {
        use vesuvite_gpu_abi::graphics_heap::FED;
        self.has_the_graphics_heap();
        let fed = Arc::new(crate::shadow::Shadow::fed_copy(FED.at, FED.len).unwrap_or_else(|why| panic!("{why}")));
        crate::heapfeed::lines_for_test(FED.at as usize, FED.end() as usize);
        let (at, len) = (FED.at + (1 << 20), 1 << 16);
        crate::test_pages::map(at, len, crate::test_pages::Access::Write);
        // SAFETY: the memory just mapped, filled before anybody reads it.
        unsafe { std::ptr::write_bytes(at as *mut u8, 0x3c, len) };
        (fed, at)
    }

    /// The record of `size` bytes of constants at `at`, memory at its own address on the card.
    fn constants_at(&mut self, at: u64, size: u32) -> Words {
        let mut record = self.record(&View::Constant(at, size));
        (record[0], record[1], record[WORD_SLOT]) = (at as u32, (at >> 32) as u32, 7);
        record
    }

    /// The card has the graphics heap at the title's address; asked for before anything of it is.
    fn has_the_graphics_heap(&self) {
        self.has_the_heap(None);
    }

    /// And, in `front`, the copy of the view heap, without which no run begins with records. This backend has no bytes there, so a test that sends lists goes without.
    pub(super) fn has_the_heap(&self, front: Option<vesuvite_gpu_abi::BufferId>) {
        use vesuvite_gpu_abi::graphics_heap::{FED, GraphicsHeap};
        let heap = GraphicsHeap { memory: vesuvite_gpu_abi::HeapId::from_parts(7, 1), buffer: vesuvite_gpu_abi::BufferId::from_parts(8, 1), card: FED.at, held: true, front, cpu: None };
        *self.backend.graphics_heap.lock().unwrap() = Some(heap);
        assert_eq!(crate::fixed::card_of(FED.at, 64), CardAt::Final(FED.at));
    }

    pub(super) fn list(&mut self) -> HostList {
        self.lists += 1;
        HostList::new(CmdListHandle::from_parts(self.lists, 1))
    }

    /// A title buffer of `len` bytes, each `fill`.
    pub(super) fn buffer(&self, len: usize, fill: u8) -> u64 {
        let words = vec![u128::from_ne_bytes([fill; 16]); len.div_ceil(16)];
        let at = Box::leak(words.into_boxed_slice()).as_ptr() as u64;
        crate::shadow::register(at as usize, at, len as u64);
        at
    }

    /// The record of `view` as the title's view call leaves it.
    pub(super) fn record(&mut self, view: &View) -> Words {
        self.views += 1;
        self.rig.write(self.views - 1, view);
        self.rig.words(self.views - 1)
    }

    pub(in crate::draw::linux) fn table(&mut self, records: &[Words]) -> u64 {
        let at = HELD.at + 32 * u64::from(self.free);
        self.free += records.len() as u32;
        // SAFETY: in the test's mapping, behind every table before.
        unsafe { std::ptr::copy_nonoverlapping(records.as_ptr(), at as *mut Words, records.len()) };
        at
    }

    pub(super) fn set(&mut self, slot: u8, records: &[Words]) -> u64 {
        let at = self.table(records);
        self.state.set_table(true, slot.into(), at, TableNote::Nothing);
        at
    }

    pub(super) fn bind(&mut self, list: &HostList, p: &HostPipeline) -> Vec<SimRecordsBind> {
        assert!(self.state.bind(list, p, true));
        self.backend.take_records_binds()
    }

    /// The push words of the one bind this makes.
    fn pushed(&mut self, list: &HostList, p: &HostPipeline) -> [u32; 64] {
        let binds = self.bind(list, p);
        assert_eq!(binds.len(), 1);
        binds[0].push
    }
}

pub(super) fn want(slot: u8, entry: u16, what: What) -> Wanted {
    Wanted { slot, entry, what }
}

pub(super) fn pipeline(id: u32, wanted: Vec<Wanted>, persistent: Option<u8>) -> HostPipeline {
    let roots = place_roots([(TABLE, RootKind::Table), (CONSTANTS, RootKind::Constants(2)), (PERSISTENT, RootKind::Table)]).unwrap();
    on(id, StagePlan::seal(Side::Compute, roots, wanted, persistent, 0).unwrap())
}

pub(super) fn on(id: u32, plan: StagePlan) -> HostPipeline {
    let mut p = make_compute_pipeline(&format!("records_{id:x}"), 0x7000 + id, Vec::new(), 0, false, Vec::new(), &[]);
    p.layout = PipelineLayout(PushPlan::join(Some(plan), None).unwrap());
    p
}

/// A compute pipeline on records whose program reads nothing.
pub(in crate::draw::linux) fn reads_nothing() -> HostPipeline {
    pipeline(0xff, vec![], None)
}

/// And one that reads a view at root slot 0.
pub(in crate::draw::linux) fn reads_a_root_view() -> HostPipeline {
    on(0xfe, StagePlan::seal(Side::Compute, place_roots([(0, RootKind::View)]).unwrap(), vec![], None, 0).unwrap())
}

/// Where the card finds a root view of `address` that program `program` on records binds in `list`.
pub(crate) fn binds_root_view(list: &HostList, program: &str, address: u64) -> Option<u64> {
    let mut state = State::default();
    state.set_view(true, 0, address, 0);
    state.root_view_card(list, [program; 2], true, 0, &mut super::live::Bound::default())
}

fn place(p: &HostPipeline, slot: u8, entry: u16, kind: Kind) -> usize {
    p.layout.plan().first.as_ref().unwrap().place(slot, entry, kind).unwrap().into()
}

pub(super) fn address_at(push: &[u32; 64], at: usize) -> u64 {
    u64::from(push[at + 1]) << 32 | u64::from(push[at])
}

pub(super) fn memory(slot: u32) -> Words {
    pack(Content::Memory { address: 0x2100_0000, size: 256, stride: 4, slot }, 1).unwrap()
}

/// A typed view of the first `count` words of the title's buffer at `at`.
pub(super) fn typed(at: u64, count: u32) -> View {
    let (mut resource, mut desc) = ([0; 14], [0; 16]);
    (resource[0], resource[4]) = (1, 4 * count);
    (desc[0], desc[1], desc[6]) = (42, 1, count);
    (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
    View::Placed(false, resource, desc)
}

/// A structured view of `count` words of the title's buffer at `at`, from its word `first` on.
pub(super) fn structured(at: u64, first: u32, count: u32) -> View {
    let View::Placed(unordered, resource, mut desc) = typed(at, first + count) else { unreachable!() };
    (desc[0], desc[4], desc[6], desc[7]) = (0, first, count, 4);
    View::Placed(unordered, resource, desc)
}

#[test]
fn a_view_that_begins_inside_its_descriptor_says_where_on_every_path() {
    if !alone("a_view_that_begins_inside_its_descriptor_says_where_on_every_path") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let copy = crate::shadow::find(at, 4096).expect("a copy");
    let p = pipeline(1, vec![want(TABLE, 0, What::Slot)], None);
    let list = b.list();
    for first in 1..4 {
        let (view, card) = (structured(at, first, 64), copy.gpu(at + 4 * u64::from(first)));
        assert_eq!(crate::descriptor::host::buffer_range(&view), Some((at + 4 * u64::from(first), 256)));
        let homeless = b.record(&view);
        let start = (card % 16) as u32;
        assert_ne!(start, 0);
        // Made at the bind.
        b.set(TABLE, &[homeless]);
        let word = b.pushed(&list, &p)[place(&p, TABLE, 0, Kind::Slot)];
        assert_eq!((word >> 20, b.rig.card.at(word & 0xf_ffff)), (start, Some(InSlot::Buffer(card, 256))));
        // From a record that names its place, and against today's resolver.
        let mut named = homeless;
        (named[0], named[1], named[WORD_SLOT]) = (card as u32, (card >> 32) as u32, start << 20 | 7);
        b.set(TABLE, &[named]);
        assert_eq!(b.pushed(&list, &p)[place(&p, TABLE, 0, Kind::Slot)], start << 20 | 7);
        assert_eq!(compare(&named, 0), Compared::Same);
        named[WORD_SLOT] = 7;
        assert!(matches!(compare(&named, 0), Compared::Differs(_)), "the first bytes of the descriptor are not the view's");
    }
}

#[test]
fn a_bind_walks_only_where_something_changed_and_tells_the_card_only_what_did() {
    if !alone("a_bind_walks_only_where_something_changed_and_tells_the_card_only_what_did") {
        return;
    }
    let mut b = Bench::new();
    let p = pipeline(1, vec![want(TABLE, 0, What::Slot)], None);
    let list = b.list();
    b.set(TABLE, &[memory(7)]);
    b.state.set_constants(true, CONSTANTS.into(), &[1, 2], 0);
    let first = b.bind(&list, &p);
    let slot = place(&p, TABLE, 0, Kind::Slot);
    assert_eq!((first.len(), first[0].pipeline, first[0].compute, first[0].cmd), (1, Some(p.id), true, list.unnamed()));
    assert_eq!((first[0].push[slot], &first[0].push[5..7], first[0].words.clone()), (7, &[1, 2][..], [0..slot as u8 + 1, 64..64]));
    assert!(address_at(&first[0].push, 0) != 0 && first[0].push[2..4] == [0, 0], "host block, no quad mask");

    assert!(b.bind(&list, &p).is_empty(), "nothing changed");
    b.state.set_constants(true, CONSTANTS.into(), &[1, 2], 0);
    assert!(b.bind(&list, &p).is_empty(), "the same constants again");
    assert_eq!((counted(N::Walks), counted(N::Unchanged)), (1, 2));

    b.state.set_constants(true, CONSTANTS.into(), &[3], 1);
    let again = b.bind(&list, &p);
    assert_eq!((again[0].pipeline, &again[0].push[5..7], again[0].push[slot]), (None, &[1, 3][..], 7));
    assert_eq!((counted(N::Walks), counted(N::ConstantsAlone)), (1, 1), "constants alone need no walk");

    b.set(TABLE, &[memory(9)]);
    assert_eq!((b.pushed(&list, &p)[slot], counted(N::Walks)), (9, 2));
    let other = pipeline(2, vec![want(TABLE, 0, What::Records)], None);
    let push = b.pushed(&list, &other);
    assert_eq!((push[place(&other, TABLE, 0, Kind::Records)], counted(N::Walks)), (64, 3), "another pipeline has another plan");

    b.state.host_compute_lost();
    let named = b.bind(&list, &other);
    assert_eq!((named[0].pipeline, named[0].push, counted(N::Walks)), (Some(other.id), push, 3), "a pass of ours dropped the pipeline");
    let next = b.list();
    assert_eq!(b.bind(&next, &other)[0].pipeline, Some(other.id), "another list has nothing");
    assert_eq!(counted(N::Dispatches), 8);
}

/// With `VSV_RECORD_CHECK=1`: the list knows each slot, however often it is bound, and a bind that did not walk is held against a walk.
#[test]
fn with_the_check_on_a_list_knows_every_slot_its_binds_name() {
    use crate::descriptor::cardrec::named::{asked_line, faults, handed_out};
    let name = "draw::linux::records::live_tests::with_the_check_on_a_list_knows_every_slot_its_binds_name";
    let child = |command: &mut std::process::Command| {
        command.env("VSV_RECORD_CHECK", "1");
    };
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_BIND", name, child) {
        return;
    }
    let mut b = Bench::new();
    let p = pipeline(1, vec![want(TABLE, 0, What::Slot), want(TABLE, 1, What::Slot)], None);
    let list = b.list();
    b.set(TABLE, &[memory(7), memory(8)]);
    b.state.set_constants(true, CONSTANTS.into(), &[4], 0);
    b.bind(&list, &p);
    b.state.set_constants(true, CONSTANTS.into(), &[5], 0);
    b.bind(&list, &p);
    let other = b.list();
    b.bind(&other, &p);
    let counts = || faults().map(|fault| fault.get());
    list.named.before_run();
    assert_eq!((counts(), faulted(F::PushDiffers), counted(N::ConstantsAlone)), ([0; 5], 0, 1));
    handed_out(8);
    handed_out(9);
    list.named.before_run();
    assert_eq!(counts(), [1, 0, 0, 0, 0]);
    drop(other.named.take());
    assert_eq!(counts(), [1, 1, 0, 0, 0]);
    // The second bind of `list` walked for the check alone.
    let asked = asked_line();
    assert!(asked.ends_with(" slots_before_run=4 slots_in_flight=2 slots_freed=0 kept_binds=1 slots_show_before=0]"), "{asked}");
    assert!(!asked.contains("binds=0") && !asked.contains(" slots=0"), "{asked}");
}

#[test]
fn a_pipeline_that_is_not_made_leaves_the_bind_before_it_as_it_was() {
    if !alone("a_pipeline_that_is_not_made_leaves_the_bind_before_it_as_it_was") {
        return;
    }
    let mut b = Bench::new();
    let p = pipeline(1, vec![want(TABLE, 0, What::Slot)], None);
    // Another digest than the program of `p` has: that one is made already, and what is made is refused no more.
    let mut code = crate::pipeline::host::sidecar::test_containers::minimal_cs_container();
    code[4] ^= 1;
    crate::pipeline::interface::tests::have_a_run();
    crate::pipeline::interface::tests::refuse("compute", &code);
    let refused = title_compute_pipeline(&code);
    assert!(crate::pipeline::host_pipeline(refused).is_none());
    let list = b.list();
    b.set(TABLE, &[memory(7)]);
    assert_eq!(b.bind(&list, &p).len(), 1);
    let before = b.state.pipeline;
    b.state.set_pipeline(refused);
    b.state.dispatch(&list, 1, 1, 1, false);
    b.state.pipeline = before;
    assert!(b.backend.take_records_binds().is_empty());
    assert!(b.bind(&list, &p).is_empty(), "the card still has the pipeline and its words");
    b.set(TABLE, &[memory(8)]);
    let next = b.bind(&list, &p);
    assert_eq!((next[0].pipeline, next[0].push[place(&p, TABLE, 0, Kind::Slot)]), (None, 8));
    assert_eq!((counted(N::Dispatches), counted(N::ListDispatches), counted(N::Walks)), (3, 1, 2));
}

#[test]
fn a_dispatch_enters_its_list_as_a_draw_does() {
    if !alone("a_dispatch_enters_its_list_as_a_draw_does") {
        return;
    }
    let mut b = Bench::new();
    let list = b.list();
    b.state.noted_pipelines.insert(PipelineId::from_parts(0x7777, 1));
    assert!(b.state.bind(&list, &reads_nothing(), true));
    assert_eq!(b.state.seen_refresh_list_id, list.id());
    assert!(!b.state.noted_pipelines.contains(&PipelineId::from_parts(0x7777, 1)), "what the list before left is gone");
}

#[test]
fn a_draw_whose_memory_has_no_final_place_gets_the_copy_and_a_slot_of_the_lists() {
    if !alone("a_draw_whose_memory_has_no_final_place_gets_the_copy_and_a_slot_of_the_lists") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let (buffer, constants) = (typed(at, 64), View::Constant(at + 256, 256));
    let records = [b.record(&buffer), b.record(&constants)];
    assert!(records.iter().all(|record| record[WORD_SLOT] & 0xf_ffff == 0 && record[2] == 256), "a size and no slot");
    let wanted = vec![want(TABLE, 0, What::Slot), want(TABLE, 0, What::Records), want(TABLE, 0, What::TitleAddress), want(TABLE, 1, What::Constant { end: 256 })];
    let p = pipeline(1, wanted, None);
    let list = b.list();
    b.set(TABLE, &records);
    let push = b.pushed(&list, &p);
    let copy = crate::shadow::find(at, 256).expect("the bind made it");
    let slot = push[place(&p, TABLE, 0, Kind::Slot)] & 0xf_ffff;
    assert_eq!(b.rig.card.at(slot), Some(InSlot::Typed(buffer.clone())));
    assert_eq!(push[place(&p, TABLE, 0, Kind::Records)], 256 / records[0][3].wrapping_rem(1 << 19).max(1));
    assert_eq!(address_at(&push, place(&p, TABLE, 0, Kind::TitleAddress)), at, "the title's own, not the copy's");
    assert_eq!(address_at(&push, place(&p, TABLE, 1, Kind::Constant)), copy.gpu(at + 256));
    assert_eq!(list.refresh_steps_for_test(), [(at as usize, 256), (at as usize + 256, 256)], "its bytes go up before the list runs");
    assert_eq!((found_in(HeapName::Coherent), counted(N::SlotsAtBind)), (2, 1));

    b.set(TABLE, &records);
    b.pushed(&list, &p);
    assert_eq!((found_in(HeapName::Coherent), counted(N::SlotsAtBind)), (2, 1), "one slot a list");
    let next = b.list();
    let again = b.pushed(&next, &p);
    assert_eq!(next.refresh_steps_for_test().len(), 2, "each list asks for the bytes anew");
    assert!(b.rig.card.at(again[place(&p, TABLE, 0, Kind::Slot)] & 0xf_ffff).is_some());
    assert_eq!([F::Nowhere, F::NoSlot, F::Differs].map(faulted), [0; 3]);
    // The records at their places name nothing yet, for whoever picks them by index.
    at_bind::count_homeless();
    let picked = vesuvite_core::faults::snapshot().iter().find(|e| e.name == "picked_nowhere").map_or(0, |e| e.count);
    assert_eq!(picked, 2);
    assert!(list.reads_records() && !b.list().reads_records());
    assert!(!list.picks_records(), "none of its programs does, so its submission counts nothing");
}

#[test]
fn a_view_of_memory_the_card_has_nowhere_is_the_null_record_to_every_word() {
    if !alone("a_view_of_memory_the_card_has_nowhere_is_the_null_record_to_every_word") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let record = b.record(&typed(at, 64));
    let every = [What::Slot, What::Constant { end: 64 }, What::Records, What::TitleAddress, What::CardAddress];
    let p = pipeline(1, every.map(|what| want(TABLE, 0, what)).to_vec(), None);
    let list = b.list();
    // What every bind needs is made by the first.
    b.set(TABLE, &[memory(7)]);
    b.pushed(&list, &p);
    b.set(TABLE, &[record]);
    b.backend.refuse_buffers.store(true, Relaxed);
    let push = b.pushed(&list, &p);
    let word = |kind| push[place(&p, TABLE, 0, kind)];
    let address = |kind| address_at(&push, place(&p, TABLE, 0, kind));
    assert_eq!((word(Kind::Slot), word(Kind::Records)), (0, 0));
    assert_eq!([Kind::Constant, Kind::TitleAddress, Kind::CardAddress].map(address), [ZEROS.at, 0, 0]);
    assert!(faulted(F::Nowhere) > 0 && crate::shadow::find(at, 256).is_none());
}

#[test]
fn a_store_through_a_view_a_shader_only_read_before_is_told_to_the_list() {
    if !alone("a_store_through_a_view_a_shader_only_read_before_is_told_to_the_list") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    // An unordered view has its count where a shader view has another field.
    let View::Placed(_, resource, mut desc) = typed(at, 64) else { unreachable!() };
    (desc[4], desc[6]) = (64, 0);
    let record = b.record(&View::Placed(true, resource, desc));
    let table = b.table(&[record]);
    let [reads, stores] = [(1, false), (2, true)].map(|(id, writes)| {
        let p = pipeline(id, vec![want(TABLE, 0, What::Slot)], None);
        // In place of a program that does or does not.
        facts::known_for_test(&p, facts::Facts { stores: [writes; 2], ..facts::make(&p, p.layout.plan()) });
        p
    });
    let mut told = |order: [&HostPipeline; 3]| {
        let list = b.list();
        for p in order {
            b.state.set_table(true, TABLE.into(), 0, TableNote::Nothing);
            b.state.set_table(true, TABLE.into(), table, TableNote::Nothing);
            assert!(b.state.bind(&list, p, true));
        }
        list.gpu_writes_for_test()
    };
    assert_eq!(told([&reads, &stores, &reads]), [(at as usize, 256)]);
    assert_eq!(told([&stores, &reads, &stores]), [(at as usize, 256)], "once a list");
}

#[test]
fn a_record_that_names_an_old_copy_is_a_fault_and_one_that_names_todays_is_none() {
    if !alone("a_record_that_names_an_old_copy_is_a_fault_and_one_that_names_todays_is_none") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let now = crate::shadow::find(at, 256).expect("a copy").gpu(at);
    let p = pipeline(1, vec![want(TABLE, 0, What::Constant { end: 256 })], None);
    let homeless = b.record(&View::Constant(at, 256));
    for (card, old) in [(now, 0), (now + (1 << 32), 1)] {
        let mut record = homeless;
        (record[0], record[1], record[WORD_SLOT]) = (card as u32, (card >> 32) as u32, 7);
        b.set(TABLE, &[record]);
        // The memory is asked for once a list.
        let list = b.list();
        assert_eq!(address_at(&b.pushed(&list, &p), place(&p, TABLE, 0, Kind::Constant)), card);
        assert_eq!(faulted(F::OldCopy), old);
    }
}

#[test]
fn memory_found_at_a_bind_is_told_again_after_a_pass_of_ours() {
    if !alone("memory_found_at_a_bind_is_told_again_after_a_pass_of_ours") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let record = b.record(&typed(at, 64));
    let p = pipeline(1, vec![want(TABLE, 0, What::Slot)], None);
    let list = b.list();
    b.set(TABLE, &[record]);
    b.pushed(&list, &p);
    assert!(b.bind(&list, &p).is_empty() && list.refresh_steps_for_test().len() == 1);
    b.state.host_compute_lost();
    b.pushed(&list, &p);
    // A step for the same bytes joins the one before it, so the bind's own count tells.
    assert_eq!((counted(N::Walks), found_in(HeapName::Coherent)), (2, 2));
}

#[test]
fn a_table_read_before_the_title_set_its_heap_is_read_again_after() {
    if !alone("a_table_read_before_the_title_set_its_heap_is_read_again_after") {
        return;
    }
    let mut b = Bench::new();
    let p = pipeline(1, vec![want(TABLE, 0, What::Slot)], None);
    let list = b.list();
    let heap = std::ptr::from_ref(b.state.view_heap().expect("the bench's")) as This;
    b.set(TABLE, &[memory(7)]);
    b.state.set_heaps(&[]);
    let slot = place(&p, TABLE, 0, Kind::Slot);
    assert_eq!((b.pushed(&list, &p)[slot], faulted(F::Table)), (0, 1));
    b.state.set_heaps(&[heap]);
    assert_eq!((b.pushed(&list, &p)[slot], faulted(F::Table)), (7, 1));
}

/// A pipeline whose shaders pick buffers of the view heap by index.
fn picks(id: u32, stores: bool) -> HostPipeline {
    let p = pipeline(id, vec![], None);
    facts::known_for_test(&p, facts::Facts { picks: Some(stores), ..facts::make(&p, p.layout.plan()) });
    p
}

/// The title writes a view of its buffer at `at` at place `place` of the view heap.
fn show_in_the_heap(unordered: bool, place: u64, at: u64) {
    let View::Placed(_, resource, mut desc) = typed(at, 64) else { unreachable!() };
    let handle = HELD.at + 32 * place;
    if unordered {
        // The same elements as an unordered view says them.
        (desc[2], desc[3], desc[4], desc[5], desc[6]) = (0, 0, desc[6], 0, 0);
        crate::descriptor::create_placed_uav(std::ptr::null(), &raw const resource, &raw const desc, handle);
    } else {
        crate::descriptor::create_placed_srv(std::ptr::null(), &raw const resource, &raw const desc, handle);
    }
}

#[test]
fn constants_nobody_made_a_slot_for_get_one_only_where_a_shader_asks() {
    if !alone("constants_nobody_made_a_slot_for_get_one_only_where_a_shader_asks") {
        return;
    }
    let mut b = Bench::new();
    let view = View::Constant(0x2100_0100, 256);
    let mut record = b.record(&view);
    // As the title's view call leaves constants in a heap of its contexts.
    (record[0], record[1], record[WORD_SLOT]) = (0x2100_0100, 0, UNMADE_SLOT);
    let by_address = pipeline(1, vec![want(TABLE, 0, What::Constant { end: 256 })], None);
    let by_slot = pipeline(2, vec![want(TABLE, 0, What::Slot)], None);
    let list = b.list();
    b.set(TABLE, &[record]);
    assert_eq!(address_at(&b.pushed(&list, &by_address), place(&by_address, TABLE, 0, Kind::Constant)), 0x2100_0100);
    assert_eq!(counted(N::SlotsAtBind), 0);
    let slot = b.pushed(&list, &by_slot)[place(&by_slot, TABLE, 0, Kind::Slot)];
    assert_eq!(b.rig.card.at(slot), Some(InSlot::Buffer(0x2100_0100, 256)));
    assert_eq!((counted(N::SlotsAtBind), found_in(HeapName::Graphics), faulted(F::Structure)), (1, 0, 0));
}

/// A table the shader reads in memory, whose used entries are its first `entries`.
pub(super) fn in_memory(p: &mut HostPipeline, entries: u32) {
    let used = |entry: u32| vesuvite_shader::UsedResource {
        kind: vesuvite_shader::ResourceType::Srv,
        root: vesuvite_shader::RootType::Table,
        table_offset_dwords: 8 * entry,
        lower_bound: entry,
        stride: 0,
        dwords: 8,
        user_data: 0,
        slot: PERSISTENT,
    };
    p.stages[0].plan.tables.push(TablePlan {
        slot: PERSISTENT,
        used: (0..entries).map(used).collect(),
        named: Vec::new(),
        named_bits: Vec::new(),
        indexed: Vec::new(),
        halves: Vec::new(),
        half_dwords: Vec::new(),
        slot_bits: Vec::new(),
        every_slot: false,
        #[cfg(feature = "diagnostics")]
        constant_reads: Vec::new(),
    });
}

#[test]
fn a_persistent_table_is_bound_as_its_version_and_set_right_for_the_list_alone() {
    if !alone("a_persistent_table_is_bound_as_its_version_and_set_right_for_the_list_alone") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let mut p = pipeline(1, vec![want(PERSISTENT, 1, What::Check { end: 128 })], Some(PERSISTENT));
    in_memory(&mut p, 2);
    let root = usize::from(ROOTS_AT) + 3;
    let table = b.table(&[memory(7); 2]);
    persistent_table(layout(2, [&[0], &[], &[1]]), table);
    let list = b.list();
    let _live = list.recording();
    let TableNote::Version(good) = bound(table, list.live_serial()) else { panic!("a persistent table has a version") };
    b.state.set_table(true, PERSISTENT.into(), table, TableNote::Version(Arc::clone(&good)));
    assert_eq!((b.pushed(&list, &p)[root], counted(N::Walks)), (good.card(), 1));
    b.state.set_table(true, PERSISTENT.into(), table, bound(table, list.live_serial()));
    assert!(b.bind(&list, &p).is_empty());
    assert_eq!(counted(N::Walks), 1, "the same version");

    let late = vec![b.record(&typed(at, 64)), b.record(&View::Constant(at + 256, 256))];
    let version = versions::for_a_bind(late.clone()).expect("room");
    b.state.set_table(true, PERSISTENT.into(), table, TableNote::Version(Arc::clone(&version)));
    let own = b.pushed(&list, &p)[root];
    assert!(own != version.card() && own != good.card() && own != NULL_TABLE.at as u32);
    assert_eq!((version.records(), counted(N::OwnTables), counted(N::Walks)), (&late[..], 1, 2), "the version's bytes never change");
    let why = || [N::OwnForSlotless, N::OwnForHomeless, N::OwnForShort, N::OwnForUnnamed].map(counted);
    assert_eq!(why(), [0, 1, 0, 0]);

    // Constants as a context's view call leaves them: they have a place, and no slot.
    let mut slotless = b.record(&View::Constant(0x2100_0100, 256));
    (slotless[0], slotless[1], slotless[WORD_SLOT]) = (0x2100_0100, 0, UNMADE_SLOT);
    let version = versions::for_a_bind(vec![memory(7), slotless]).expect("room");
    b.state.set_table(true, PERSISTENT.into(), table, TableNote::Version(Arc::clone(&version)));
    assert_ne!(b.pushed(&list, &p)[root], version.card());
    assert_eq!((counted(N::OwnTables), why()), (2, [1, 1, 0, 0]));
    assert_eq!((counted(N::Short), [F::NoOwnTable, F::NoVersion, F::OldCopy].map(faulted)), (0, [0; 3]));
}

#[test]
fn a_copys_address_in_a_table_read_in_memory_is_counted_and_a_pushed_title_address_is_right() {
    if !alone("a_copys_address_in_a_table_read_in_memory_is_counted_and_a_pushed_title_address_is_right") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let card = crate::shadow::find(at, 4096).expect("a copy").gpu(at);
    let homeless = b.record(&typed(at, 64));
    let mut named = homeless;
    (named[0], named[1], named[WORD_SLOT]) = (card as u32, (card >> 32) as u32, 7);
    let mut constants = b.record(&View::Constant(at, 256));
    (constants[0], constants[1], constants[WORD_SLOT]) = (card as u32, (card >> 32) as u32, 7);
    // Entry 1 it reads as constants.
    let mut p = pipeline(1, vec![want(TABLE, 0, What::TitleAddress), want(PERSISTENT, 1, What::Check { end: 256 })], Some(PERSISTENT));
    in_memory(&mut p, 2);
    let title = place(&p, TABLE, 0, Kind::TitleAddress);
    let table = b.table(&[memory(7); 2]);
    persistent_table(layout(2, [&[0], &[], &[1]]), table);
    let list = b.list();
    let mut counted_with = |record: Words| {
        let version = versions::for_a_bind(vec![record, constants]).expect("room");
        b.state.set_table(true, PERSISTENT.into(), table, TableNote::Version(version));
        b.set(TABLE, &[record]);
        (address_at(&b.pushed(&list, &p), title), counted(N::CopiedInTable))
    };
    assert_eq!(counted_with(memory(7)).1, 0, "at the title's own address");
    assert_eq!(counted_with(named), (at, 1), "a record that names the copy");
    assert_eq!(counted_with(homeless), (at, 2), "one the bind's own table names it for");
    assert_eq!([F::OldCopy, F::NoOwnTable, F::NoVersion].map(faulted), [0; 3]);
}

#[test]
fn two_tables_that_are_not_there_each_get_one_of_their_own_length() {
    if !alone("two_tables_that_are_not_there_each_get_one_of_their_own_length") {
        return;
    }
    let mut b = Bench::new();
    let checks = vec![want(TABLE, 1, What::Check { end: 64 }), want(PERSISTENT, 5, What::Check { end: 64 })];
    let p = pipeline(1, checks, None);
    let list = b.list();
    let push = b.pushed(&list, &p);
    let [one, other] = [4, 7].map(|at| push[at]);
    assert!(one != other && ![one, other].contains(&(NULL_TABLE.at as u32)), "{one:#x} {other:#x}");
    assert_eq!((counted(N::OwnTables), faulted(F::NoOwnTable)), (2, 0));
    assert_eq!([N::UnsetRoots, N::NullTables, N::NullRootViews].map(counted), [3, 2, 0], "three roots, two of them tables it reads");
}

/// A list of the title's that we cut goes on in another host list, with no bind of the title's between.
#[test]
fn a_cut_list_goes_on_with_the_bytes_of_the_titles_bind() {
    if !alone("a_cut_list_goes_on_with_the_bytes_of_the_titles_bind") {
        return;
    }
    let mut b = Bench::new();
    let mut p = pipeline(1, vec![want(PERSISTENT, 1, What::Check { end: 128 })], Some(PERSISTENT));
    in_memory(&mut p, 2);
    let root = usize::from(ROOTS_AT) + 3;
    let table = b.table(&[memory(7); 2]);
    persistent_table(layout(2, [&[0], &[], &[1]]), table);
    let list = b.list();
    let _live = list.recording();
    let TableNote::Version(version) = bound(table, list.live_serial()) else { panic!("a persistent table has a version") };
    b.state.set_table(true, PERSISTENT.into(), table, TableNote::Version(Arc::clone(&version)));
    assert_eq!((b.pushed(&list, &p)[root], counted(N::OlderVersions)), (version.card(), 0));

    super::closed_elsewhere_tests::rewrite(table, memory(9));
    let next = b.list();
    b.state.replay(&next);
    let again = b.bind(&next, &p);
    assert_eq!((again.len(), again[0].pipeline, again[0].push[root]), (1, Some(p.id), version.card()), "all of it, on the new list");
    assert_eq!((version.records(), counted(N::OlderVersions)), (&[memory(7); 2][..], 1), "the older bytes, and it is counted");
    assert_eq!([F::NoVersion, F::NoOwnTable].map(faulted), [0; 2]);
    let TableNote::Version(newer) = bound(table, next.live_serial()) else { panic!("a version") };
    b.state.set_table(true, PERSISTENT.into(), table, TableNote::Version(Arc::clone(&newer)));
    assert_ne!(newer.card(), version.card());
    assert_eq!((b.pushed(&next, &p)[root], newer.records()[0], counted(N::OlderVersions)), (newer.card(), memory(9), 1));
}

#[test]
fn what_the_title_did_not_set_reads_null_and_drops_no_draw() {
    if !alone("what_the_title_did_not_set_reads_null_and_drops_no_draw") {
        return;
    }
    let mut b = Bench::new();
    let p = pipeline(1, vec![want(TABLE, 0, What::Slot), want(TABLE, 1, What::Constant { end: 16 })], None);
    let list = b.list();
    let push = b.pushed(&list, &p);
    assert_eq!((push[4], push[place(&p, TABLE, 0, Kind::Slot)]), (NULL_TABLE.at as u32, 0));
    assert_eq!(address_at(&push, place(&p, TABLE, 1, Kind::Constant)), ZEROS.at);
    b.state.set_table(true, TABLE.into(), 0x5_0000_0000, TableNote::Nothing);
    assert!(b.state.bind(&list, &p, true), "a table in no heap of the title's");
    assert_eq!((faulted(F::Table), faulted(F::Absent) > 0), (1, true));
}

#[test]
fn a_table_of_the_signature_that_no_shader_reads_is_no_fault() {
    if !alone("a_table_of_the_signature_that_no_shader_reads_is_no_fault") {
        return;
    }
    let mut b = Bench::new();
    let p = pipeline(1, vec![want(TABLE, 0, What::Slot)], None);
    let list = b.list();
    b.set(TABLE, &[memory(7)]);
    for other in [None, Some(0), Some(b.table(&[memory(8)]))] {
        if let Some(at) = other {
            b.state.set_table(true, PERSISTENT.into(), at, TableNote::Nothing);
        }
        assert!(b.state.bind(&list, &p, true));
    }
    assert_eq!([F::Absent, F::Table, F::BadTag].map(faulted), [0; 3]);
}

#[test]
fn a_root_view_is_pushed_where_the_card_has_it_or_the_draw_is_refused_as_today() {
    if !alone("a_root_view_is_pushed_where_the_card_has_it_or_the_draw_is_refused_as_today") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    let p = on(1, StagePlan::seal(Side::Compute, place_roots([(0, RootKind::View)]).unwrap(), vec![], None, 0).unwrap());
    let list = b.list();
    b.state.set_view(true, 0, at + 16, 0);
    let card = address_at(&b.pushed(&list, &p), 4);
    assert_eq!((card, card != at + 16), (crate::shadow::find(at, 1).unwrap().gpu(at + 16), true));
    assert_eq!([N::UnsetRoots, N::NullRootViews].map(counted), [0; 2]);
    b.state.set_view(true, 0, 0, 0);
    assert_eq!(address_at(&b.pushed(&list, &p), 4), ZEROS.at);
    assert_eq!([N::UnsetRoots, N::NullRootViews].map(counted), [0, 1], "set, and null");
    b.backend.refuse_buffers.store(true, Relaxed);
    b.state.set_view(true, 0, 0x40_0000_1000, 0);
    assert!(!b.state.bind(&list, &p, true));
    assert_eq!((b.backend.take_records_binds().len(), faulted(F::RootView)), (0, 1));
}

#[test]
fn a_dispatch_over_the_cards_limit_in_any_axis_is_refused_by_name_and_one_at_it_runs() {
    if !alone("a_dispatch_over_the_cards_limit_in_any_axis_is_refused_by_name_and_one_at_it_runs") {
        return;
    }
    let mut b = Bench::new();
    let p = pipeline(1, vec![], None);
    let list = b.list();
    let backend = crate::backend::backend().unwrap();
    let mut groups = |[x, y, z]: [u32; 3]| {
        b.state.dispatch_pipeline(backend, &list, list.unnamed(), &p, x, y, z, false);
        (b.backend.recorded_op_count(list.unnamed()), DROPPED[DropReason::DispatchTooWide as usize].get())
    };
    assert_eq!(groups([65535; 3]), (1, 0));
    for (n, over) in [[65536, 1, 1], [1, 65536, 1], [1, 1, 65536]].into_iter().enumerate() {
        assert_eq!(groups(over), (1, n as u64 + 1), "{over:?}");
    }
}

/// How many indirect dispatches of a program without a known bound run on a card that takes `most` groups in x, and how many are refused: without a count from the card and with one.
fn indirect_on(most: u32) -> [(usize, u64); 2] {
    let mut b = Bench::over(RecordingMicroCaptureBackend::new(most));
    let p = pipeline(1, vec![], None);
    let _unbounded = UnboundedIndirectGuard::enter(&p.stages[0].shader.hash);
    let arguments = b.buffer(64, 0);
    let backend = crate::backend::backend().unwrap();
    [None, Some(arguments + 32)].map(|count| {
        let list = HostList::new(backend.create_cmd_list(vesuvite_gpu_abi::QueueKind::Graphics, true).unwrap());
        let before = DROPPED[DropReason::DispatchTooWide as usize].get();
        b.state.execute_indirect_pipeline(backend, &list, &p, (2, 12, 1), arguments, count);
        (b.backend.recorded_op_count(list.unnamed()), DROPPED[DropReason::DispatchTooWide as usize].get() - before)
    })
}

#[test]
fn an_indirect_dispatch_that_may_pass_the_cards_limit_is_refused_by_name() {
    if alone("an_indirect_dispatch_that_may_pass_the_cards_limit_is_refused_by_name") {
        assert_eq!(indirect_on(65535), [(0, 1); 2]);
    }
}

#[test]
fn an_indirect_dispatch_the_card_takes_whole_runs_with_a_count_and_without() {
    if alone("an_indirect_dispatch_the_card_takes_whole_runs_with_a_count_and_without") {
        assert_eq!(indirect_on(2_147_483_647), [(1, 0); 2]);
    }
}

#[test]
fn the_check_tells_the_inner_of_two_nested_buffers_from_the_outer_one() {
    if !alone("the_check_tells_the_inner_of_two_nested_buffers_from_the_outer_one") {
        return;
    }
    let mut b = Bench::new();
    let outer = b.buffer(4096, 0x3c);
    let of_outer = crate::shadow::find(outer, 4096).expect("a copy");
    let inner = outer + 1024;
    let view = View::Constant(inner, 256);
    let record = b.record(&view);
    let naming = |card: u64| {
        let mut record = record;
        (record[0], record[1], record[WORD_SLOT]) = (card as u32, (card >> 32) as u32, 7);
        record
    };
    assert_eq!(compare(&naming(of_outer.gpu(inner)), 0), Compared::Same, "there is only the outer one yet");
    crate::shadow::register(inner as usize, inner, 256);
    let of_inner = crate::shadow::find(inner, 256).expect("a copy of its own");
    assert_ne!(of_inner.gpu(inner), of_outer.gpu(inner));
    assert_eq!(compare(&naming(of_inner.gpu(inner)), 0), Compared::Same);
    assert!(matches!(compare(&naming(of_outer.gpu(inner)), 0), Compared::Differs(_)));
    let mut shorter = naming(of_inner.gpu(inner));
    shorter[2] = 240;
    assert!(matches!(compare(&shorter, 0), Compared::Differs(_)), "the range counts too");
    assert!(matches!(compare(&null(u64::from(record[7]) << 32 | u64::from(record[6])), 0), Compared::Differs(_)), "and a null view where today shows bytes");
    assert_eq!(compare(&record, 0), Compared::Not, "not final: the bind finds it itself");
}

#[test]
fn one_walk_in_1024_is_compared_and_a_wrong_one_is_named() {
    if !alone("one_walk_in_1024_is_compared_and_a_wrong_one_is_named") {
        return;
    }
    let mut b = Bench::new();
    let at = b.buffer(4096, 0x3c);
    crate::shadow::find(at, 4096).expect("a copy, or nobody can tell");
    let mut wrong = b.record(&View::Constant(at, 256));
    (wrong[0], wrong[1], wrong[WORD_SLOT]) = (0x2100_0000, 0, 7);
    let p = pipeline(1, vec![want(TABLE, 0, What::Constant { end: 256 })], None);
    let list = b.list();
    for _ in 0..2048 {
        b.set(TABLE, &[wrong]);
        assert!(b.state.bind(&list, &p, true));
    }
    assert_eq!((counted(N::Walks), counted(N::Compared), faulted(F::Differs)), (2048, 2, 2));
    assert_eq!(PipelineId::from_parts(0x7001, 1), p.id);
}

#[test]
fn a_list_of_records_dispatches_alone_holds_its_slots_until_its_flight_ends() {
    if !alone("a_list_of_records_dispatches_alone_holds_its_slots_until_its_flight_ends") {
        return;
    }
    let mut b = Bench::new();
    let p = pipeline(1, vec![want(TABLE, 0, What::Slot)], None);
    let (host, backend) = (crate::host::host().unwrap(), crate::backend::backend().unwrap());
    let list = || HostList::new(backend.create_cmd_list(vesuvite_gpu_abi::QueueKind::Graphics, true).unwrap());
    let live = |serial| crate::reclaim::HOST.is_live(serial);
    let empty = list();
    empty.open_live();
    let serial = empty.live_serial();
    assert!(live(serial));
    empty.close();
    assert!(!live(serial), "a list that names nothing lets go");

    let list = list();
    list.open_live();
    let serial = list.live_serial();
    b.set(TABLE, &[memory(7)]);
    b.state.dispatch_pipeline(backend, &list, list.unnamed(), &p, 1, 1, 1, false);
    assert_eq!((b.backend.take_records_binds().len(), counted(N::Dispatches)), (1, 1));
    list.close();
    assert!(live(serial) && list.live_serial() == serial && !list.untouched(), "nothing but a dispatch of records, and it holds");
    host.execute(&[&list]);
    host.reap_in_flight();
    assert!(!live(serial), "until its flight landed");
}

#[test]
fn a_persistent_table_without_a_version_is_never_bound() {
    if !alone("a_persistent_table_without_a_version_is_never_bound") {
        return;
    }
    let mut b = Bench::new();
    let mut p = pipeline(1, vec![want(PERSISTENT, 1, What::Check { end: 128 })], Some(PERSISTENT));
    in_memory(&mut p, 2);
    let table = b.table(&[memory(7); 2]);
    persistent_table(layout(2, [&[0], &[], &[1]]), table);
    let list = b.list();
    b.state.set_table(true, PERSISTENT.into(), table, TableNote::Nothing);
    assert!(!b.state.bind(&list, &p, true) && b.backend.take_records_binds().is_empty());
    assert_eq!(faulted(F::NoVersion), 1);
}

#[test]
fn an_entry_no_fill_wrote_reads_null_though_a_record_lies_there() {
    if !alone("an_entry_no_fill_wrote_reads_null_though_a_record_lies_there") {
        return;
    }
    let mut b = Bench::new();
    let p = pipeline(1, vec![want(TABLE, 0, What::Slot), want(TABLE, 1, What::Slot)], None);
    let list = b.list();
    let table = b.table(&[memory(7), memory(8)]);
    let slots = |push: [u32; 64]| [0, 1].map(|entry| push[place(&p, TABLE, entry, Kind::Slot)]);
    b.state.set_table(true, TABLE.into(), table, TableNote::Fill(crate::tablefill::Filled::by(layout(2, [&[0, 1], &[], &[]]))));
    assert_eq!((slots(b.pushed(&list, &p)), faulted(F::Unnamed)), ([7, 8], 0));
    b.state.set_table(true, TABLE.into(), table, TableNote::Fill(crate::tablefill::Filled::by(layout(2, [&[0], &[], &[]]))));
    assert_eq!((slots(b.pushed(&list, &p)), faulted(F::Unnamed), counted(N::Undescribed)), ([7, 0], 1, 0));
    b.set(TABLE, &[memory(7), memory(8)]);
    assert_eq!((slots(b.pushed(&list, &p)), counted(N::Undescribed)), ([7, 8], 1), "read as today, and counted");
}
