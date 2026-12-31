//! What a list writes of the title's graphics heap, from its recording to a whole submission: when title memory gives way to it.

use vesuvite_gpu_abi::graphics_heap::FED;

use super::*;
use crate::heapfeed::{Event, FrameBuffer, turned, written};
use crate::host::HostList;

/// Two buffers of a frame heap, and the counters the title sets in the first one each turn.
const ONE: (usize, usize) = (FED.at as usize + (1 << 20), FED.at as usize + (2 << 20));
const TWO: (usize, usize) = (ONE.1, ONE.1 + (1 << 20));
const COUNTERS: (usize, usize) = (ONE.0 + 0x410, ONE.0 + 0x438);

struct Heap {
    card: usize,
    copy: Arc<crate::shadow::Shadow>,
}

impl Heap {
    /// The title's heap, its first fill sent and done.
    fn new(sim: Sim, host: &Host) -> Self {
        let [_title, card] = [FED.at, 0].map(|at| crate::test_pages::map(at, FED.len as usize, crate::test_pages::Access::Write) as usize);
        let ids = (HeapId::from_parts(0x9e01, 1), BufferId::from_parts(0x9e02, 1));
        let heap = GraphicsHeap { memory: ids.0, buffer: ids.1, card: FED.at, held: true, front: None, cpu: std::num::NonZeroUsize::new(card) };
        assert!(sim.heap.set(heap).is_ok());
        crate::heapfeed::hooked();
        crate::titleviews::title_memory_view(FED.at as usize, FED.len as usize, 1, 0);
        crate::regions::reserved(FED.at as usize, FED.len as usize, 0x2040_6000, 0x27, 0x8404, true);
        crate::shadow::register(0x5401, FED.at, FED.len);
        let copy = crate::shadow::find(FED.at + 0x100, 256).expect("a list uses the heap");
        sim.finishes.store(true, Ordering::Relaxed);
        let heap = Self { card, copy };
        let list = heap.recorded(0x9e10, None);
        heap.sent(host, &list);
        heap
    }

    /// A list, which writes `writes` on the card.
    fn recorded(&self, id: u32, writes: Option<(usize, usize)>) -> HostList {
        let list = HostList::new(CmdListHandle::from_parts(id, 1));
        let _ = list.recording().cmd();
        if let Some((from, to)) = writes {
            self.copy.gpu_writes(&list, from as u64, (to - from) as u64);
        }
        list
    }

    fn sent(&self, host: &Host, list: &HostList) {
        host.execute(&[list]);
        host.flush_submit_worker();
        crate::host::reap_completed();
    }

    /// The title's frame heap flips to its first buffer again, and it fills that as it always does.
    fn next_turn(&self) {
        for filled in [TWO, ONE] {
            turned(&[ONE, TWO].map(|(from, to)| FrameBuffer { heap: 1, from, to, filled: (from, to) == filled }));
        }
        // SAFETY: the title's memory of this test.
        unsafe { std::ptr::write_bytes(COUNTERS.0 as *mut u8, 5, COUNTERS.1 - COUNTERS.0) };
    }

    /// The title's job writes back all that the buffer holds.
    fn job(&self) {
        written(ONE.0, 0x2000, Event::WriteBackAll);
    }

    /// The program adds to the counters.
    fn counted(&self) {
        // SAFETY: the card's memory of this test.
        unsafe { std::ptr::write_bytes((self.card + COUNTERS.0 - FED.at as usize) as *mut u8, 6, COUNTERS.1 - COUNTERS.0) };
    }

    fn counters(&self) -> [u8; COUNTERS.1 - COUNTERS.0] {
        // SAFETY: as above.
        unsafe { std::ptr::read_volatile((self.card + COUNTERS.0 - FED.at as usize) as *const _) }
    }
}

alone!(title_memory_gives_way_to_a_lists_words_once_it_is_sent_and_not_before, |sim, host| {
    let heap = Heap::new(sim, host);
    heap.next_turn();
    heap.job();
    assert_eq!(heap.counters(), [5; _]);
    heap.counted();

    heap.next_turn();
    let list = heap.recorded(0x9e11, Some(COUNTERS));
    heap.job();
    assert_eq!(heap.counters(), [5; _], "recorded alone: the list is to find what the title set");
    heap.sent(host, &list);
    heap.counted();
    heap.job();
    assert_eq!(heap.counters(), [6; _], "sent: what it made of that stays");

    // One that is sent and never runs.
    heap.next_turn();
    heap.job();
    let list = heap.recorded(0x9e12, Some(COUNTERS));
    sim.refuse_submits.store(true, Ordering::Relaxed);
    heap.sent(host, &list);
    sim.refuse_submits.store(false, Ordering::Relaxed);
    heap.counted();
    heap.job();
    assert_eq!(heap.counters(), [5; _], "never ran: nothing is the card's");
});

// With the check, whose lock an announcement holds: a list the card is done with leaves a value in the heap, and it is a write-back of the title's that finds the list done.
alone!(a_value_a_list_leaves_in_the_heap_is_announced_while_the_check_is_on, |sim, host| {
    // SAFETY: the process's other threads read no variable of its environment.
    unsafe { std::env::set_var("VSV_HEAP_CHECK", "1") };
    let heap = Heap::new(sim, host);
    assert!(crate::heapfeed::check_on());
    heap.next_turn();
    heap.job();
    let value = COUNTERS.1 + 0x100;
    let list = heap.recorded(0x9e21, None);
    list.defer_write(value as *mut u8, crate::queue::Written::Value(0x1234_5678), 4);
    host.execute(&[&list]);
    host.flush_submit_worker();
    // SAFETY: the title's memory of this test.
    let found = || unsafe { (value as *const u32).read_volatile() };
    assert_eq!(found(), 0, "nobody has looked at what the card finished");
    heap.job();
    assert_eq!(found(), 0x1234_5678);
});
