use std::collections::BTreeMap;

use vesuvite_gpu_abi::push_plan::{Side, What};
use vesuvite_gpu_abi::graphics_heap::HELD;
use vesuvite_gpu_abi::interface::host_block;
use vesuvite_gpu_abi::view_record::{Content, START_SHIFT, VIEW_BYTES, VIEW_WORDS, WORD_SLOT, ZEROS, unpack};
use vesuvite_perf_format::v1::BindingSourceKind::{ResourceHeap, TableCbv, TableSrv};

use crate::gpu::records_host::memory::*;

use super::super::types::{ReplayPlan, StageRole};
use super::fixture::{Case, reads, set, stage, stage_plan};
use super::plan::under_records;

const CS: StageRole = StageRole::Compute;
const TITLE: u64 = 0x1_2000_0000;

fn case() -> ReplayPlan {
    let mut case = Case::compute();
    let idx = case.buffer(TITLE, vec![0; 256]);
    let raw = case.bytes(idx, 64, 72, 12, 20);
    case.at(CS, TableSrv, 1, 0, raw);
    case.at(CS, ResourceHeap, 0, 1000, raw);
    let constants = case.bytes(idx, 128, 64, 0, 0);
    case.at(CS, TableCbv, 0, 700, constants);
    let image = case.image(1, 1, &[[1.0; 4]]);
    case.at(CS, TableSrv, 0, 3, image);
    case.root_view(CS, 2, idx, 32, 4);
    let wanted = [(1, 0, What::Slot), (1, 0, What::Constant { end: 32 }), (1, 0, What::Records), (1, 0, What::TitleAddress), (1, 0, What::CardAddress), (0, 700, What::Check { end: 64 })];
    under_records(&case.0, &set(vec![stage(CS, stage_plan(Side::Compute, Some(0), &wanted), reads(&[]))])).unwrap()
}

fn given(first: u64) -> Laid {
    let plan = case();
    let buffers = [(first, 256)];
    lay_out(plan.records.as_ref().unwrap(), &Given { buffers: &buffers, sink: 0x5_0000_0000, fault_ring: (0x6_0000_0000, 77), k_high: 0 }).unwrap()
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn qword(bytes: &[u8], at: u32) -> u64 {
    u64::from_le_bytes(bytes[at as usize..at as usize + 8].try_into().unwrap())
}

fn record(bytes: &[u8], entry: usize) -> [u32; VIEW_WORDS] {
    std::array::from_fn(|i| word(bytes, entry * VIEW_BYTES as usize + 4 * i))
}

fn pushed(laid: &Laid, at: usize) -> u64 {
    u64::from(laid.push[at]) | u64::from(laid.push[at + 1]) << 32
}

#[test]
fn every_kind_of_address_is_the_cards_and_the_title_address_stays() {
    let writes = |laid: &Laid| laid.writes.iter().cloned().collect::<BTreeMap<u64, Vec<u8>>>();
    for first in [0x3_4560_0000, 0x9000_0000] {
        let laid = given(first);
        assert_eq!(pushed(&laid, 0), HOST_BLOCK);
        assert_eq!(pushed(&laid, 6), first + 36, "the root view");
        assert_eq!(laid.push[10] >> START_SHIFT, 12, "the view begins 12 bytes into its descriptor");
        assert_eq!((pushed(&laid, 11), laid.push[13], pushed(&laid, 14), pushed(&laid, 16)), (first + 76, 3, TITLE + 76, first + 76));
        let writes = writes(&laid);
        let table = &writes[&u64::from(laid.push[4])];
        let of = |entry| unpack(record(table, entry)).unwrap().0;
        assert!(matches!(of(700), Content::Memory { address, size: 64, stride: 16, .. } if address == first + 128));
        assert!(matches!(of(3), Content::Numbered { .. }));
        assert_eq!((of(0), of(1023)), (Content::Null, Content::Null), "between and behind the captured entries");
        assert_eq!(table.len(), MIN_ENTRIES * VIEW_BYTES as usize);
        let pick = &writes[&(HELD.at + 1000 * VIEW_BYTES)];
        assert!(matches!(unpack(record(pick, 0)).unwrap().0, Content::Memory { address, size: 60, stride: 20, .. } if address == first + 76));
        assert_eq!(record(pick, 0)[WORD_SLOT], laid.push[10], "one view has one slot, pushed or picked");
        assert!(laid.writes.iter().all(|(at, bytes)| [LOW, HIGH].iter().any(|s| s.at <= *at && at + bytes.len() as u64 <= s.at + s.len)));
    }
}

#[test]
fn the_host_block_names_what_the_interface_puts_where() {
    let laid = given(0x3_0000_0000);
    let (at, block) = &laid.writes[0];
    assert_eq!((*at, block.len()), (HOST_BLOCK, 128));
    assert_eq!((qword(block, host_block::ZEROS), qword(block, host_block::SINK), qword(block, host_block::VIEW_HEAP)), (ZEROS.at, 0x5_0000_0000, HELD.at));
    assert_eq!((qword(block, host_block::FAULT_RING), qword(block, host_block::FAULT_RING_SIZE)), (0x6_0000_0000, 77));
    assert_eq!((qword(block, 24), qword(block, 64)), (0, 0), "reserved and free");
}

#[test]
fn a_view_no_record_can_say_and_a_buffer_that_is_not_there_are_errors() {
    let plan = case();
    let form = plan.records.as_ref().unwrap();
    let lay = |buffers: &[(u64, u64)]| lay_out(form, &Given { buffers, sink: 1, fault_ring: (1, 1), k_high: 0 }).unwrap_err();
    assert!(lay(&[(1 << 37, 256)]).contains("PastAddresses"));
    assert!(lay(&[]).contains("missing buffer 0"));
    assert!(lay(&[(0x3_0000_0000, 64)]).contains("which has 64"));
}
