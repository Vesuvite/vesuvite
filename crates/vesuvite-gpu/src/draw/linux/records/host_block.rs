//! The bytes the first two push words name (`vesuvite_gpu_abi::interface::host_block`): one block for the run, never written again.

use std::sync::OnceLock;

use vesuvite_core::faults::{FaultCounter, FaultKind};
use vesuvite_gpu_abi::graphics_heap::HELD;
use vesuvite_gpu_abi::interface::host_block::{BYTES, RT_COUNTS, SINK, VIEW_HEAP, ZEROS};
use vesuvite_gpu_abi::view_record;

use super::super::BdaArena;
use crate::descriptor::cardrec::spare;

pub(super) static NOT_MADE: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "gpu.records", "no_host_block").what("no memory for the host block: every bind of a pipeline that reads records is refused");

struct HostBlock {
    _buffer: crate::host::OwnedBuffer,
    card: u64,
}

/// The block's words. `rt_counts`: the card address of the ray counters. Positions and the fault ring stay 0: a program that reads them reads the slot lists (`pipeline::interface::Why::RayStructure`), and no read under records can leave its view.
fn words(k_high: u32, rt_counts: u64) -> [u8; BYTES as usize] {
    words_at(k_high, rt_counts, crate::fixed::zeros_card(), crate::fixed::sink_card(), crate::fixed::view_heap_card())
}

fn words_at(k_high: u32, rt_counts: u64, zeros: u64, sink: u64, view_heap: u64) -> [u8; BYTES as usize] {
    let mut block = [0; BYTES as usize];
    let k = u64::from(k_high) << 32;
    for (at, address) in [(ZEROS, zeros), (SINK, sink), (VIEW_HEAP, view_heap)] {
        block[at as usize..][..8].copy_from_slice(&(address + k).to_le_bytes());
    }
    // A buffer of our own: its address is the card's already.
    block[RT_COUNTS as usize..][..8].copy_from_slice(&rt_counts.to_le_bytes());
    block
}

/// The block's card address; `None` (said, counted once) if there is no memory for it. `k_high` is one for the run.
pub(super) fn address(k_high: u32) -> Option<u64> {
    static BLOCK: OnceLock<Option<HostBlock>> = OnceLock::new();
    let make = || {
        let made = BdaArena::mapped(BYTES as usize, "records host block");
        if made.is_none() {
            NOT_MADE.hit();
            tracing::error!("records: no memory for the host block, every bind of a pipeline that reads records is refused");
        }
        let (buffer, at, card) = made?;
        // The block is written once, so the counters' buffer has to be there before it.
        let rt_counts = crate::rt::counts_made().unwrap_or_else(|| {
            tracing::warn!("records: nothing traces rays yet, so what programs count of theirs is lost for this run (diagnostic builds count)");
            crate::fixed::sink_card() + (u64::from(k_high) << 32)
        });
        tracing::info!(rt_counts = %format_args!("{rt_counts:#x}"), view_heap = %format_args!("{:#x}", crate::fixed::view_heap_card()), zeros = %format_args!("{:#x}", crate::fixed::zeros_card()), "records: the host block is made");
        // SAFETY: `at` is mapped for that many bytes, and nobody else has the buffer yet.
        unsafe { std::ptr::copy_nonoverlapping(words(k_high, rt_counts).as_ptr(), at, BYTES as usize) };
        Some(HostBlock { _buffer: buffer, card })
    };
    BLOCK.get_or_init(make).as_ref().map(|block| block.card)
}

#[cfg(test)]
#[test]
fn every_address_in_the_block_is_the_cards_and_the_rest_is_zero() {
    let word = |block: &[u8], at: u32| u64::from_le_bytes(block[at as usize..][..8].try_into().unwrap());
    for k_high in [0, 3] {
        let (block, k) = (words(k_high, 0x7_1234_5678), u64::from(k_high) << 32);
        assert_eq!([ZEROS, SINK, VIEW_HEAP].map(|at| word(&block, at)), [0x2b93_0000 + k, 0x2b95_0000 + k, 0x2001_0000 + k]);
        assert_eq!(word(&block, RT_COUNTS), 0x7_1234_5678, "a buffer's address is the card's own");
        assert!(block[24..32].iter().chain(&block[40..]).all(|&byte| byte == 0));
    }
}
