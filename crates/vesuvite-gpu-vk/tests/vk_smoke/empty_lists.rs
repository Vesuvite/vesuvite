//! Lists that recorded nothing are left out of their submission and lose nothing else by it; lists of barriers alone are counted.

use vesuvite_gpu_abi::{CardWork, CardWorkWatch, FenceHandle, QueryPoolHandle, SubmitCounts};

use super::multipass_barriers::{card_buffer, uav_to_srv};
use super::*;

/// A closed list of what `record` recorded.
fn list(backend: &VulkanBackend, record: impl FnOnce(CmdListHandle)) -> CmdListHandle {
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
    record(cmd);
    assert_eq!(backend.cmd_fault(cmd), None);
    backend.close_cmd_list(cmd).expect("close");
    cmd
}

fn waited(backend: &VulkanBackend, fence: FenceHandle, value: u64) {
    assert!(backend.fence_wait_cpu(fence, value, FENCE_TIMEOUT_NS).expect("wait"));
}

/// Sends `lists` as one submission and waits for it; what the backend counted for it.
fn sent(backend: &VulkanBackend, lists: &[CmdListHandle]) -> SubmitCounts {
    let before = backend.submit_counts();
    let fence = backend.create_fence(0).expect("fence");
    backend.queue_submit(QueueKind::Graphics, lists, &[], &[(fence, 1)]).expect("submit");
    waited(backend, fence, 1);
    backend.destroy_fence(fence);
    backend.submit_counts().since(before)
}

/// Asks for a timestamp ahead of each command and behind the last, as the card's times do.
struct Stamps(QueryPoolHandle, std::sync::atomic::AtomicU32);

impl CardWorkWatch for Stamps {
    fn begins(&self, _: CardWork) -> Option<(QueryPoolHandle, u32)> {
        Some((self.0, self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed)))
    }

    fn ends(&self) -> Option<(QueryPoolHandle, u32)> {
        let n = self.1.load(std::sync::atomic::Ordering::Relaxed);
        (n > 0).then_some((self.0, n))
    }
}

#[test]
fn vk_a_submission_leaves_out_its_lists_with_no_command_and_counts_those_with_barriers_alone() {
    let backend = &create_backend();
    let (from, to) = (card_buffer(backend, 4096), card_buffer(backend, 4096));
    let pool = backend.create_host_read_timestamps(8).expect("timestamps");
    let timed = |record: &dyn Fn(CmdListHandle)| {
        list(backend, |cmd| {
            assert!(backend.cmd_watch_work(cmd, Arc::new(Stamps(pool, 0.into()))));
            record(cmd);
        })
    };
    let barrier = |cmd| backend.cmd_barrier(cmd, &[], &[], &[uav_to_srv(from)]);
    let copy = |cmd| backend.cmd_copy_buffer_region(cmd, to, 0, from, 0, 64);
    let of = |cmd| {
        let c = sent(backend, &[cmd]);
        (c.lists_left_out, c.lists_only_barriers)
    };
    assert_eq!(of(list(backend, |_| ())), (1, 0));
    assert_eq!(of(list(backend, barrier)), (0, 1));
    assert_eq!(of(list(backend, copy)), (0, 0));
    assert_eq!(of(list(backend, |cmd| { barrier(cmd); copy(cmd) })), (0, 0));
    assert_eq!(of(list(backend, |cmd| { copy(cmd); barrier(cmd) })), (0, 0));
    assert_eq!(of(timed(&|_| ())), (1, 0), "a watch that is told of nothing leaves the list empty");
    assert_eq!(of(timed(&barrier)), (0, 1), "the watch's timestamps are no work");
    assert_eq!(of(timed(&copy)), (0, 0));
    assert_eq!(of(list(backend, |cmd| backend.cmd_write_timestamp(cmd, pool, 7))), (0, 0), "a timestamp asked for is");
    let set = |cmd| backend.cmd_set_viewports(cmd, &[Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 8.0, height: 8.0, min_depth: 0.0, max_depth: 1.0 }]);
    assert_eq!(of(list(backend, set)), (0, 0), "so is any state that reached the buffer");
    let again = list(backend, barrier);
    assert_eq!(of(again), (0, 1));
    backend.open_cmd_list(again).expect("open");
    backend.close_cmd_list(again).expect("close");
    assert_eq!(of(again), (1, 0), "a list opened anew holds nothing of before");
    let all = sent(backend, &[list(backend, copy), again, list(backend, barrier), list(backend, |_| ())]);
    assert_eq!((all.lists, all.lists_left_out, all.lists_only_barriers), (2, 2, 1));
}

/// A list that writes `value` into the first word of `buffer`.
fn writes(backend: &VulkanBackend, buffer: BufferId, value: u32) -> CmdListHandle {
    list(backend, |cmd| backend.cmd_write_buffer_immediate(cmd, buffer, 0, value, true))
}

fn read_back(backend: &VulkanBackend) -> (BufferId, impl Fn() -> u32) {
    let buffer = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, 256, false, false).expect("readback");
    let at = backend.buffer_mapped_ptr(buffer).expect("mapped") as usize;
    // SAFETY: the buffer's own mapping, kept by the backend; the card writes the word before the fence the reader waited for.
    (buffer, move || unsafe { (at as *const u32).read_volatile() })
}

/// Every working list leaves a word of its own, and the first word tells which ran last. Up to 16 lists go by the submit's own array, more by another way, also when few of them are sent.
#[test]
fn vk_the_working_lists_around_empty_ones_run_in_their_order() {
    let backend = &create_backend();
    let (buffer, _) = read_back(backend);
    let words = backend.buffer_mapped_ptr(buffer).expect("mapped") as usize;
    // SAFETY: the buffer's own mapping of 64 words; the card writes before the fence `sent` waits for.
    let word = |n: u32| unsafe { (words as *const u32).add(n as usize).read_volatile() };
    let empty = || list(backend, |_| ());
    for (round, (count, empties)) in (1u32..).zip([(2u32, 1usize), (20, 1), (3, 9), (1, 30)]) {
        let mut lists: Vec<_> = (0..empties).map(|_| empty()).collect();
        for n in 1..=count {
            lists.push(list(backend, |cmd| {
                backend.cmd_write_buffer_immediate(cmd, buffer, 0, round * 100 + n, true);
                backend.cmd_write_buffer_immediate(cmd, buffer, u64::from(n) * 4, round * 1000 + n, true);
            }));
            lists.extend((0..empties).map(|_| empty()));
        }
        let counts = sent(backend, &lists);
        assert_eq!((counts.lists, counts.lists_left_out), (u64::from(count), lists.len() as u64 - u64::from(count)));
        assert_eq!(word(0), round * 100 + count, "round {round}: the last list's");
        assert_eq!((1..=count).map(word).collect::<Vec<_>>(), (1..=count).map(|n| round * 1000 + n).collect::<Vec<_>>(), "round {round}");
    }
}

/// Memory that was written to and given back, then a new buffer: the submission that carries its zeros has empty lists alone.
#[test]
fn vk_a_submission_of_empty_lists_carries_the_zeros_of_new_memory() {
    let backend = &create_backend();
    let dirty = backend.create_buffer(MemoryKind::Card, MemoryPool::Copies, 256, false, false).expect("buffer");
    sent(backend, &[writes(backend, dirty, 0xAAAA_AAAA)]);
    backend.destroy_buffer(dirty);
    let fresh = backend.create_buffer(MemoryKind::Card, MemoryPool::Copies, 256, false, false).expect("buffer");
    let counts = sent(backend, &[list(backend, |_| ())]);
    assert_eq!((counts.submissions, counts.lists, counts.lists_left_out), (1, 0, 1));
    let (into, word) = read_back(backend);
    sent(backend, &[writes(backend, into, 7)]);
    assert_eq!(word(), 7);
    sent(backend, &[list(backend, |cmd| backend.cmd_copy_buffer_region(cmd, into, 0, fresh, 0, 4))]);
    assert_eq!(word(), 0);
}

/// Two of the title's submissions sent as one, as the submit thread does with those that wait for nothing in between.
#[test]
fn vk_two_submissions_of_empty_lists_joined_reach_both_their_values() {
    let backend = &create_backend();
    let done = backend.create_fence(0).expect("fence");
    let before = backend.submitted_values()[0];
    let reserved = vec![backend.reserve_submit(QueueKind::Graphics).expect("first"), backend.reserve_submit(QueueKind::Graphics).expect("second")];
    let lists = [list(backend, |_| ()), list(backend, |_| ())];
    backend.queue_submit_reserved(reserved, &lists, &[], &[(done, 2)]).expect("submit");
    waited(backend, done, 2);
    assert_eq!((backend.submitted_values()[0], backend.completed_values()[0]), (before + 2, before + 2));
    let counts = sent(backend, &lists);
    assert_eq!((counts.lists, counts.lists_left_out), (0, 2), "and their lists are free to go again");
}

/// What the layer writes for the title once a submission has run, it writes at the signal: that must come behind all sent before.
#[test]
fn vk_a_submission_of_empty_lists_waits_and_signals_in_its_turn() {
    let backend = &create_backend();
    let (buffer, word) = read_back(backend);
    let (from, to) = (card_buffer(backend, 64 << 20), card_buffer(backend, 64 << 20));
    let gate = backend.create_fence(0).expect("fence");
    let done = backend.create_fence(0).expect("fence");
    let empty = [list(backend, |_| ()), list(backend, |_| ())];
    let long = list(backend, |cmd| {
        let copied = GlobalBarrier { sync: [BarrierSync::COPY.0; 2], access: [BarrierAccess::COPY_DEST.0; 2] };
        for _ in 0..64 {
            backend.cmd_copy_buffer_region(cmd, to, 0, from, 0, 64 << 20);
            backend.cmd_barrier(cmd, &[copied], &[], &[]);
        }
        backend.cmd_write_buffer_immediate(cmd, buffer, 0, 77, true);
    });
    backend.queue_submit(QueueKind::Graphics, &[long], &[(gate, 1)], &[]).expect("submit");
    let before = backend.submit_counts();
    backend.queue_submit(QueueKind::Graphics, &empty, &[(gate, 1)], &[(done, 1)]).expect("submit");
    let counts = backend.submit_counts().since(before);
    assert_eq!((counts.submissions, counts.semaphore_waits, counts.lists, counts.lists_left_out), (1, 1, 0, 2));
    std::thread::sleep(std::time::Duration::from_millis(20));
    assert_eq!(backend.fence_completed_value(done), 0, "it waits as any submission");
    backend.queue_signal(QueueKind::Compute, gate, 1).expect("signal");
    waited(backend, done, 1);
    assert_eq!(word(), 77, "its signal comes behind the work sent before it");
}

#[test]
fn vk_an_empty_list_is_recorded_sent_and_destroyed_again_at_any_time() {
    let backend = &create_backend();
    let (buffer, word) = read_back(backend);
    let gate = backend.create_fence(0).expect("fence");
    let done = backend.create_fence(0).expect("fence");
    let empties: Vec<_> = (0..4).map(|_| list(backend, |_| ())).collect();
    backend.queue_submit(QueueKind::Graphics, &empties, &[(gate, 1)], &[(done, 1)]).expect("submit");
    // Still ahead of their submission's signal: one is recorded anew, one destroyed, one is asked to be thrown away.
    let [again, gone, thrown, twice] = empties[..] else { unreachable!() };
    backend.open_cmd_list(again).expect("open");
    backend.cmd_write_buffer_immediate(again, buffer, 0, 5, true);
    backend.close_cmd_list(again).expect("close");
    backend.destroy_cmd_list(gone);
    backend.discard_cmd_list(thrown);
    backend.queue_signal(QueueKind::Compute, gate, 1).expect("signal");
    waited(backend, done, 1);
    let counts = sent(backend, &[twice, again, thrown]);
    assert_eq!((counts.lists, counts.lists_left_out, word()), (1, 2, 5));
    let counts = sent(backend, &[twice]);
    assert_eq!((counts.lists, counts.lists_left_out), (0, 1), "sent again with no reset");
    backend.open_cmd_list(again).expect("open");
    backend.close_cmd_list(again).expect("close");
    assert_eq!(sent(backend, &[again]).lists_left_out, 1);
    // Never sent, and then thrown away: it cannot be sent, as before.
    let unsent = list(backend, |_| ());
    backend.discard_cmd_list(unsent);
    assert!(backend.queue_submit(QueueKind::Graphics, &[unsent], &[], &[]).is_err());
}

#[test]
fn vk_a_list_with_a_query_and_nothing_else_is_sent() {
    let backend = &create_backend();
    let pool = backend.create_query_pool(QueryKind::Occlusion, 1).expect("pool");
    let asked = list(backend, |cmd| {
        backend.cmd_begin_query(cmd, pool, QueryKind::Occlusion, 0);
        backend.cmd_end_query(cmd, pool, QueryKind::Occlusion, 0);
    });
    let (buffer, word) = read_back(backend);
    let resolve = list(backend, |cmd| backend.cmd_resolve_query_data(cmd, pool, QueryKind::Occlusion, 0, 1, buffer, 0));
    let counts = sent(backend, &[asked, resolve]);
    assert_eq!((counts.lists, counts.lists_left_out, word()), (2, 0, 0));
}
