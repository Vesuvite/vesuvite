//! The check of late packets on descriptor tables: a dispatch recorded through the title's own calls, held while the title changes what its table held at the bind.

use std::sync::Arc;

use vesuvite_gpu_abi::ImageId;
use vesuvite_gpu_abi::push_plan::Kind;
use vesuvite_gpu_abi::view_record::SLOT_MASK;

use super::draw::micro_capture_tests::{RecordingMicroCaptureBackend, title_compute_pipeline};
use super::mixed_stage_tests::{ConsoleStage, table_container};
use super::records::live_tests::Bench;
use super::records::program_tests::bench;
use crate::descriptor::cardrec::peek;
use crate::descriptor::{Heap, View, test_write};
use crate::object::{S_OK, This};
use crate::packets::check::late::{checking, last_line, no_difference, one_difference};
use crate::packets::check::slots::Backing;

mod resolved;
mod views;

/// The list's own method in `slot`.
fn method<F: Copy>(list: This, slot: usize) -> F {
    // SAFETY: the object starts with its table; the caller names the method's type (`list::tables`).
    unsafe { std::mem::transmute_copy(&*(*list.cast::<*const *const ()>()).add(slot)) }
}

/// Entries of the table: 0 a shader view, which the program reads, 1 an unordered one, and 2, which the layout does not name.
const COUNT: u32 = 3;
const FIRST: u32 = 8;
const SAMPLERS: u32 = 1;

pub(super) struct Title {
    /// Its memory at the title's addresses.
    bench: Bench,
    heap: &'static Heap,
    pipeline: This,
    pub(super) list: This,
    layout: &'static mut [u32; 8],
    buffers: [This; 2],
    pub(super) backend: Arc<RecordingMicroCaptureBackend>,
}

impl Title {
    fn new(test: &str) -> Option<Self> {
        if !checking(&format!("draw::linux::packet_check_tests::{test}")) {
            return None;
        }
        Some(Self::made())
    }

    /// On a backend of its own, which the process keeps, in a run with records.
    pub(super) fn made() -> Self {
        let bench = bench();
        let backend = Arc::clone(&bench.backend);
        let pipeline = title_compute_pipeline(&table_container(ConsoleStage::Compute));
        assert!(crate::pipeline::host_pipeline(pipeline).is_some_and(|p| p.compute));
        let heap = crate::descriptor::heap(bench.state.heaps[0] as This);
        let mut layout = [0u32; 8];
        // Its size in slots at byte 8, one shader view at 11, one unordered at 13; from 24 on a word for each.
        (layout[2], layout[3], layout[6], layout[7]) = (COUNT | 1 << 24, 1 << 8, 0, 1 << 16);
        let title = Self { bench, heap, pipeline, list: std::ptr::null(), layout: Box::leak(Box::new(layout)), buffers: [buffer(), buffer()], backend };
        title.show(0, 0);
        title.show(1, 1);
        title
    }

    pub(super) fn table(&self) -> u64 {
        self.heap.handle(FIRST).expect("a slot")
    }

    /// Entry `entry` names buffer `buffer`.
    fn show(&self, entry: u32, buffer: usize) {
        const BUFFER: [u32; 10] = [42, 1, 0, 0, 0, 0, 16, 0, 0, 0];
        let view = if entry == 1 { View::Unordered(self.buffers[buffer] as usize, 0, Some(BUFFER)) } else { View::Shader(self.buffers[buffer] as usize, Some(BUFFER)) };
        assert!(test_write(self.table() + 32 * u64::from(entry), view));
    }

    /// The image the last list that ran has shown its program.
    pub(super) fn shown(&self) -> Option<ImageId> {
        let bind = self.backend.take_records_binds().pop()?;
        let plan = crate::pipeline::host_pipeline(self.pipeline).expect("on records").layout.plan();
        let at = plan.first.as_ref().and_then(|stage| stage.place(0, 0, Kind::Slot)).expect("it reads entry 0");
        match peek::slot_shows(bind.push[usize::from(at)] & SLOT_MASK) {
            Some(Backing::Image(image)) => Some(image),
            _ => None,
        }
    }

    /// Records a bind of the table at `table`, just filled if `filled`, and `dispatches` dispatches that read it; closed and held.
    fn records(&mut self, heap: &Heap, table: u64, filled: bool, dispatches: u32) {
        self.begins(heap, table, filled, dispatches);
        self.closes();
        assert!(crate::list::pending().is_some(), "held");
    }

    /// [`Self::records`] with the title's own heap and one dispatch, left open.
    pub(super) fn reads(&mut self, table: u64) {
        self.begins(self.heap, table, true, 1);
    }

    pub(super) fn closes(&self) {
        assert_eq!(method::<extern "win64" fn(This) -> i32>(self.list, 9)(self.list), S_OK);
    }

    fn begins(&mut self, heap: &Heap, table: u64, filled: bool, dispatches: u32) {
        let iid = crate::object::guid(0x5b160d0f, 0xac1b, 0x4185, [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55]);
        assert_eq!(crate::list::create_list(std::ptr::null(), 0, 0, std::ptr::dangling(), std::ptr::null(), &raw const iid, &raw mut self.list), S_OK);
        let heaps = [std::ptr::from_ref(heap) as This];
        method::<extern "win64" fn(This, u32, *const This)>(self.list, 32)(self.list, 1, heaps.as_ptr());
        method::<extern "win64" fn(This, This)>(self.list, 25)(self.list, self.pipeline);
        if filled {
            crate::tablefill::filled(table, std::ptr::from_ref(&*self.layout) as u64);
        }
        method::<extern "win64" fn(This, u32, u64)>(self.list, 35)(self.list, 0, table);
        for _ in 0..dispatches {
            method::<extern "win64" fn(This, u32, u32, u32)>(self.list, 14)(self.list, 1, 1, 1);
        }
    }

    pub(super) fn sends(&self) {
        crate::list::settle_submitted(&[self.list]);
        assert!(crate::list::pending().is_none());
    }
}

/// Another heap of the title's, of `count` descriptors that shaders see.
fn heap(kind: u32, count: u32) -> &'static Heap {
    // The description and, behind it, no placement.
    let desc = [[kind, count, 1, 0], [0; 4]];
    let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
    let mut out: This = std::ptr::null();
    assert_eq!(crate::descriptor::create_heap(std::ptr::null(), desc.as_ptr().cast(), &raw const iid, &raw mut out), S_OK);
    crate::descriptor::heap(out)
}

fn buffer() -> This {
    let mut desc = [0u32; 14];
    (desc[0], desc[4], desc[6], desc[7], desc[9], desc[11]) = (1, 0x1_0000, 1, 1 | 1 << 16, 1, 1);
    crate::resource::test_committed_texture(&desc)
}

#[test]
fn a_table_that_stays_is_the_one_of_its_bind_at_every_dispatch() {
    let Some(mut title) = Title::new("a_table_that_stays_is_the_one_of_its_bind_at_every_dispatch") else { return };
    title.records(title.heap, title.table(), true, 3);
    title.sends();
    no_difference();
    let line = last_line().0;
    assert!(line.contains("binds=1,draws=3,tables=3,entries=6,") && line.contains("table_bound_before_or_never=0,") && line.contains("draw_without_a_pipeline=0,"), "{line}");
    println!("{line}");
}

#[test]
fn an_entry_written_since_the_bind_is_told_once_for_all_dispatches() {
    let Some(mut title) = Title::new("an_entry_written_since_the_bind_is_told_once_for_all_dispatches") else { return };
    title.records(title.heap, title.table(), true, 3);
    title.show(0, 1);
    title.sends();
    let of = |k: usize| format!("of {:#x}", title.buffers[k] as usize);
    one_difference("table_entry", &["entry 0: at the call view ", "packet 5 (Dispatch)", &of(0), &of(1), &format!("address {:#x}", title.table())]);
}

#[test]
fn words_beside_an_entrys_view_written_since_the_bind_are_told() {
    let Some(mut title) = Title::new("words_beside_an_entrys_view_written_since_the_bind_are_told") else { return };
    title.records(title.heap, title.table(), true, 1);
    // SAFETY: the size in entry 1, 32 bytes of the heap.
    unsafe { ((title.table() + 32 + 4 * vesuvite_gpu_abi::view_record::WORD_SIZE as u64) as *mut u32).write(9) };
    title.sends();
    one_difference("table_entry_words", &["entry 1, hash of the words beside its view"]);
}

#[test]
fn bytes_of_no_entry_written_since_the_bind_are_told() {
    let Some(mut title) = Title::new("bytes_of_no_entry_written_since_the_bind_are_told") else { return };
    title.records(title.heap, title.table(), true, 1);
    title.show(2, 0);
    title.sends();
    one_difference("table_bytes_no_entry", &["no entry of its layout being another"]);
}

#[test]
fn a_layout_written_since_the_bind_is_told() {
    let Some(mut title) = Title::new("a_layout_written_since_the_bind_is_told") else { return };
    title.records(title.heap, title.table(), true, 1);
    title.layout[7] = 2 << 16;
    title.sends();
    one_difference("table_layout", &["hash of the table's layout"]);
}

#[test]
fn an_entry_the_program_reads_of_a_table_without_a_layout_is_told() {
    let Some(mut title) = Title::new("an_entry_the_program_reads_of_a_table_without_a_layout_is_told") else { return };
    title.records(title.heap, title.table(), false, 1);
    // Entry 1 is none of the program's.
    title.show(1, 0);
    title.show(0, 1);
    title.sends();
    one_difference("table_entry", &["entry 0: "]);
}

#[test]
fn a_sampler_written_since_the_bind_is_told() {
    let Some(mut title) = Title::new("a_sampler_written_since_the_bind_is_told") else { return };
    let samplers = heap(SAMPLERS, 100);
    let sampler = |filter: u32| {
        let mut desc = [0u32; 13];
        (desc[0], desc[1], desc[2], desc[3]) = (filter, 1, 1, 1);
        crate::descriptor::create_sampler(std::ptr::null(), &raw const desc, samplers.handle(40).expect("a slot"));
    };
    sampler(0);
    let at = samplers.handle(40).expect("a slot");
    title.records(samplers, at, false, 1);
    title.sends();
    no_difference();
    assert!(last_line().0.contains("samplers=1,"), "{}", last_line().0);
    title.records(samplers, at, false, 1);
    sampler(0x15);
    title.sends();
    one_difference("sampler", &["entry 0: at the call view "]);
}

