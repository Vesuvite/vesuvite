//! The heap between its making and the run's tables, on a device. Nothing is submitted.

use super::*;
use crate::device_gate::require_device;
use crate::instance::VkInstance;

fn bare() -> Option<(Arc<VkDevice>, MemoryManager)> {
    let device = require_device(VkInstance::new(&[]).and_then(|instance| VkDevice::new(instance, &[])))?;
    let memory = MemoryManager::new(Arc::clone(&device));
    Some((device, memory))
}

#[test]
fn a_start_that_ends_before_the_tables_have_the_heap_gives_all_of_it_back() {
    let Some((device, memory)) = bare() else { return };
    let before = device.first_card.rest();
    let taken = memory.take_graphics_heap().expect("the heap");
    assert_ne!(device.first_card.rest(), before);
    drop(taken);
    assert_eq!(device.first_card.rest(), before);
    assert!(memory.graphics_heap().is_none() && memory.graphics_heap_lead().is_none());
}

#[test]
fn the_normal_way_has_the_heap_lead_bytes_into_a_memory_of_its_own() {
    let Some((_, memory)) = bare() else { return };
    if !matches!(memory.way(), Way::Normal { .. }) {
        return crate::device_gate::skip(format!("this device has {:?}", memory.way()));
    }
    let taken = memory.take_graphics_heap().expect("the heap");
    assert_eq!((taken.lead, taken.bytes), (LEAD, LEAD + CARD_BYTES));
    assert!(taken.front.as_ref().is_none_or(|front| front.memory != taken.heap.memory));
}

#[cfg(target_os = "linux")]
mod in_one {
    use super::super::one_memory::{HEAP_IN_ONE, ONE, OnCard, Pair, Steps};
    use super::*;

    /// One memory as way L makes it, but at the driver's own addresses.
    fn taken(memory: &MemoryManager, kind: MemoryKind) -> TakenHeap {
        let steps = OnCard { memory, kind, a_try: false };
        let pair = Pair::new(&steps, |bytes, allocate| {
            assert_eq!(bytes, ONE.len);
            allocate()
        });
        let pair = pair.expect("both buffers in one memory");
        let cards = pair.buffers.map(|buffer| steps.address(buffer));
        assert_eq!(cards[1] - cards[0], CARD.at - HELD.at);
        TakenHeap::of_one_memory(memory, pair, kind, cards)
    }

    #[test]
    fn the_tables_say_where_the_heap_begins_and_the_cpu_writes_its_bytes() {
        let Some((device, memory)) = bare() else { return };
        let memory = Arc::new(memory);
        let before = device.first_card.rest();
        let kind = memory.heap_kinds().next().expect("a kind");
        let taken = taken(&memory, kind);
        assert_eq!(device.first_card.rest().0, before.0 + 1, "one memory for both");
        let mapped = taken.mapped;
        let resources = ResourceStore::new(Arc::clone(&device), Arc::clone(&memory));
        let heap = memory.publish_graphics_heap(&resources, taken);
        assert_eq!(memory.graphics_heap_lead(), Some(HEAP_IN_ONE));
        assert!(heap.held && memory.graphics_heap().is_some_and(|made| made.buffer == heap.buffer && made.cpu == heap.cpu));
        assert_eq!(memory.get_heap(heap.memory).map(|entry| entry.size), Some(ONE.len));
        let front = heap.front.expect("the view pool");
        assert_eq!(resources.buffer_gpu_address(heap.buffer) - resources.buffer_gpu_address(front), CARD.at - HELD.at);
        match (mapped, heap.cpu) {
            (Some(all), Some(cpu)) => {
                assert_eq!(cpu.get() - all.get(), HEAP_IN_ONE as usize);
                let bytes = unsafe { std::slice::from_raw_parts(all.get() as *const u8, ONE.len as usize) };
                assert!(bytes.iter().all(|&b| b == 0));
            }
            (None, None) => crate::device_gate::skip("the CPU does not reach this memory"),
            other => panic!("{other:?}"),
        }
        // As at the run's end: the buffers with the store, the memory with the manager.
        drop(resources);
        drop(memory);
        assert_eq!(device.first_card.rest(), before);
    }

    #[test]
    fn one_that_no_table_has_goes_whole() {
        let Some((device, memory)) = bare() else { return };
        let before = device.first_card.rest();
        drop(taken(&memory, MemoryKind::Card));
        assert_eq!(device.first_card.rest(), before);
    }

    #[test]
    fn a_device_that_does_not_ask_us_gets_none_and_keeps_nothing() {
        let Some((device, memory)) = bare() else { return };
        if *memory.way() == Way::L {
            return crate::device_gate::skip("this device asks us");
        }
        let before = device.first_card.rest();
        assert!(memory.tries_one_memory().is_err());
        assert_eq!((device.first_card.rest(), device.first_card.user()), (before, None));
    }
}
