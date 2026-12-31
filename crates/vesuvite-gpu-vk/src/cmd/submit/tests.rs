use super::*;

fn cb(n: u64) -> vk::CommandBuffer {
    vk::CommandBuffer::from_raw(n)
}

fn sig(n: u32) -> SignalPair {
    (FenceHandle::from_parts(n, 1), u64::from(n))
}

fn run_append<const N: usize>(base: usize, extras: [Option<SignalPair>; N]) -> Vec<SignalPair> {
    let base_sigs: Vec<SignalPair> = (0..base as u32).map(|i| sig(100 + i)).collect();
    let mut stack = [sig(0); INLINE_LISTS];
    let mut heap = Vec::new();
    let out = append_extra_pairs(&base_sigs, extras, &mut stack, &mut heap).to_vec();
    let spilled = !heap.is_empty();
    let expected_extra = extras.iter().flatten().count();
    assert_eq!(spilled, expected_extra > 0 && base + expected_extra > INLINE_LISTS);
    out
}

#[test]
fn signals_append_across_stack_heap_boundary() {
    for base in [0usize, 14, 15, 16, 17] {
        let expected_base: Vec<SignalPair> = (0..base as u32).map(|i| sig(100 + i)).collect();
        let cases = [
            [None, None],
            [Some(sig(1)), None],
            [None, Some(sig(2))],
            [Some(sig(1)), Some(sig(2))],
        ];
        for extras in cases {
            let mut expected = expected_base.clone();
            expected.extend(extras.iter().flatten().copied());
            assert_eq!(
                run_append(base, extras),
                expected,
                "base={base} extras={extras:?}"
            );
        }
    }
}

#[test]
fn signals_without_extras_borrow_base_untouched() {
    let base: Vec<SignalPair> = (0..20).map(sig).collect();
    let mut stack = [sig(0); INLINE_LISTS];
    let mut heap = Vec::new();
    let out = append_extra_pairs(&base, [None, None], &mut stack, &mut heap);
    assert!(std::ptr::eq(out.as_ptr(), base.as_ptr()));
    assert!(heap.is_empty());
}

#[test]
fn append_extra_pairs_takes_any_extra_count() {
    for base in [0usize, 12, 13, 14, 15, 16, 17] {
        let expected_base: Vec<SignalPair> = (0..base as u32).map(|i| sig(100 + i)).collect();
        for extras in [[None, None, None], [Some(sig(1)), None, Some(sig(3))], [Some(sig(1)), Some(sig(2)), Some(sig(3))], [None, Some(sig(2)), None]] {
            let mut expected = expected_base.clone();
            expected.extend(extras.iter().flatten().copied());
            assert_eq!(run_append(base, extras), expected, "N=3 base={base} extras={extras:?}");
        }
        for extras in [[None, Some(sig(2))], [Some(sig(1)), Some(sig(2))]] {
            let mut expected = expected_base.clone();
            expected.extend(extras.iter().flatten().copied());
            assert_eq!(run_append(base, extras), expected, "N=2 base={base} extras={extras:?}");
        }
    }
    assert_eq!(run_append(16, [Some(sig(1)), None, None]).len(), 17, "one extra past a full stack spills to the heap");
    assert_eq!(run_append(13, [Some(sig(1)), Some(sig(2)), Some(sig(3))]).len(), 16, "three extras that fill the stack stay inline");
}

fn run_prepend(head: Option<vk::CommandBuffer>, tail_len: usize) -> Vec<vk::CommandBuffer> {
    let tail: Vec<vk::CommandBuffer> = (0..tail_len as u64).map(|i| cb(100 + i)).collect();
    let mut stack = [vk::CommandBuffer::null(); INLINE_LISTS];
    let mut heap = Vec::new();
    prepend_cmd(head, &tail, &mut stack, &mut heap).to_vec()
}

#[test]
fn a_command_buffer_prepends_in_front_of_lists() {
    for tail_len in [1usize, 14, 15, 16, 17] {
        let tail: Vec<vk::CommandBuffer> = (0..tail_len as u64).map(|i| cb(100 + i)).collect();
        assert_eq!(run_prepend(None, tail_len), tail);
        let mut with_upload = vec![cb(2)];
        with_upload.extend_from_slice(&tail);
        assert_eq!(run_prepend(Some(cb(2)), tail_len), with_upload);
    }
}

#[test]
fn accepted_vulkan_submit_unwind_settles_cb_and_init_as_live() {
    use std::sync::{Arc, Mutex};
    use crate::device::{SubmitTicket, settle_then_accept};
    use crate::pipeline::OwnedPipeline;
    use vesuvite_gpu_abi::submit_reservation::{ReservationBook, SubmitReservation};

    #[derive(Default)]
    struct MockBook {
        committed: Mutex<Vec<(u8, Vec<u64>, Option<(FenceHandle, u64)>)>>,
        cancelled: Mutex<Vec<(u8, u64)>>,
    }
    impl ReservationBook for MockBook {
        fn book_id(&self) -> u64 {
            77
        }
        fn commit(&self, line: u8, serials: &[u64], tracked: Option<(FenceHandle, u64)>) {
            self.committed.lock().unwrap().push((line, serials.to_vec(), tracked));
        }
        fn cancel(&self, line: u8, serial: u64) {
            self.cancelled.lock().unwrap().push((line, serial));
        }
    }

    let book = Arc::new(MockBook::default());
    let res_tok = SubmitReservation::new(Arc::clone(&book) as Arc<dyn ReservationBook>, QueueKind::Graphics, 0, 11);
    let ticket = SubmitTicket::Reserved { queue: QueueKind::Graphics, line: 0, tokens: vec![res_tok] };

    let pipe_destroyed = Arc::new(Mutex::new(Vec::new()));
    let pipe_flag = Arc::clone(&pipe_destroyed);
    let pipe = Arc::new(OwnedPipeline::for_test(vk::Pipeline::from_raw(0xABCD), move |p| {
        pipe_flag.lock().unwrap().push(p.as_raw());
    }));
    let bundle = RecycledCmdPool {
        pool: vk::CommandPool::null(),
        room: Default::default(),
        buf: vk::CommandBuffer::null(),
        budget_back: None,
        dispatch_budget: None,
        dispatch_scratch: None,
    };
    let mut slot = CmdListSlot::new(QueueKind::Graphics, bundle, false);
    slot.cb = slot.cb.begin().end().reserve_submit(|_| true).expect("reserve_submit");
    slot.retain.retain(&pipe);
    drop(pipe);
    let table = CmdSlotTable::<CmdListSlot>::new();
    let handle = table.insert(CmdListHandle::from_parts, slot);
    let notify = SubmitNotify::new();
    let lists = [handle];

    let init_resource = Arc::new(42u64);
    let init_submitted = Arc::new(Mutex::new(None::<Arc<u64>>));
    let init_cancelled = Arc::new(Mutex::new(false));

    let init_res_move = Arc::clone(&init_resource);
    let init_sub_move = Arc::clone(&init_submitted);
    let init_can_move = Arc::clone(&init_cancelled);

    let tracked = Some((FenceHandle::from_parts(5, 1), 99));
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut reservation = SubmitReservationGuard::new(&table, &notify, &lists, |h, sig| {
            table.with_mut(h, cmd_parts, |s| {
                s.cb = s.cb.commit_submit(Some(sig));
            });
        });
        reservation.note_reserved();

        let mut settle = SubmitSettlement::new(move |accepted| {
            if accepted {
                *init_sub_move.lock().unwrap() = Some(init_res_move);
            } else {
                *init_can_move.lock().unwrap() = true;
            }
        });

        let _ = settle_then_accept(ticket, tracked, Ok::<(), ()>(()), || {
            settle.mark_accepted();
            if let Some(sig) = tracked {
                reservation.record_accepted(sig);
            }
            panic!("fault injected after Vulkan acceptance and before normal settlement");
        });
        settle.finish();
        reservation.commit();
    }));

    assert!(unwound.is_err(), "fault injection must unwind");
    assert_eq!(*book.committed.lock().unwrap(), vec![(0, vec![11], tracked)]);
    assert!(book.cancelled.lock().unwrap().is_empty());
    table.with_mut(handle, cmd_parts, |s| {
        assert_eq!(s.cb.pending(), tracked, "accepted CB must commit on unwind");
    });
    assert!(pipe_destroyed.lock().unwrap().is_empty(), "retained pipeline must stay live after accepted unwind");
    assert!(init_submitted.lock().unwrap().is_some(), "init batch must settle as submitted on unwind");
    assert!(!*init_cancelled.lock().unwrap(), "init batch must not cancel on accepted unwind");
    assert_eq!(Arc::strong_count(&init_resource), 2, "deferred init resource must stay alive");
}

#[test]
fn rejected_vulkan_submit_rolls_back_cb_and_init() {
    use std::sync::{Arc, Mutex};
    use crate::device::{SubmitTicket, settle_then_accept};
    use vesuvite_gpu_abi::submit_reservation::{ReservationBook, SubmitReservation};

    #[derive(Default)]
    struct MockBook {
        committed: Mutex<Vec<(u8, Vec<u64>, Option<(FenceHandle, u64)>)>>,
        cancelled: Mutex<Vec<(u8, u64)>>,
    }
    impl ReservationBook for MockBook {
        fn book_id(&self) -> u64 {
            78
        }
        fn commit(&self, line: u8, serials: &[u64], tracked: Option<(FenceHandle, u64)>) {
            self.committed.lock().unwrap().push((line, serials.to_vec(), tracked));
        }
        fn cancel(&self, line: u8, serial: u64) {
            self.cancelled.lock().unwrap().push((line, serial));
        }
    }

    let book = Arc::new(MockBook::default());
    let res_tok = SubmitReservation::new(Arc::clone(&book) as Arc<dyn ReservationBook>, QueueKind::Graphics, 0, 12);
    let ticket = SubmitTicket::Reserved { queue: QueueKind::Graphics, line: 0, tokens: vec![res_tok] };

    let bundle = RecycledCmdPool {
        pool: vk::CommandPool::null(),
        room: Default::default(),
        buf: vk::CommandBuffer::null(),
        budget_back: None,
        dispatch_budget: None,
        dispatch_scratch: None,
    };
    let mut slot = CmdListSlot::new(QueueKind::Graphics, bundle, false);
    slot.cb = slot.cb.begin().end().reserve_submit(|_| true).expect("reserve_submit");
    let table = CmdSlotTable::<CmdListSlot>::new();
    let handle = table.insert(CmdListHandle::from_parts, slot);
    let notify = SubmitNotify::new();
    let lists = [handle];

    let init_cancelled = Arc::new(Mutex::new(false));

    let init_can_move = Arc::clone(&init_cancelled);

    let tracked = Some((FenceHandle::from_parts(5, 1), 100));
    {
        let mut reservation = SubmitReservationGuard::new(&table, &notify, &lists, |h, sig| {
            table.with_mut(h, cmd_parts, |s| {
                s.cb = s.cb.commit_submit(Some(sig));
            });
        });
        reservation.note_reserved();
        let mut settle = SubmitSettlement::new(move |accepted| {
            if !accepted {
                *init_can_move.lock().unwrap() = true;
            }
        });
        let res = settle_then_accept(ticket, tracked, Err::<(), &'static str>("vk fail"), || {
            settle.mark_accepted();
            if let Some(sig) = tracked {
                reservation.record_accepted(sig);
            }
        });
        assert!(res.is_err());
        settle.finish();
        drop(reservation);
    }

    assert!(book.committed.lock().unwrap().is_empty());
    assert_eq!(*book.cancelled.lock().unwrap(), vec![(0, 12)]);
    table.with_mut(handle, cmd_parts, |s| {
        assert_eq!(s.cb.pending(), None, "rejected CB must abort submit");
    });
    assert!(*init_cancelled.lock().unwrap());
}

#[test]
fn timeline_settlement_runs_before_queue_turn_drops_on_return_and_unwind() {
    use std::sync::{Arc, Mutex};

    struct TurnDropLog(Arc<Mutex<Vec<&'static str>>>);
    impl Drop for TurnDropLog {
        fn drop(&mut self) {
            self.0.lock().unwrap().push("drop_turn");
        }
    }

    for should_panic in [false, true] {
        let log = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let log_post = Arc::clone(&log);
        let log_turn = Arc::clone(&log);
        let log_in = Arc::clone(&log);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let mut post_turn = SubmitSettlement::new(move |accepted| {
                assert!(accepted);
                log_post.lock().unwrap().push("post_turn_pools");
            });
            {
                let turn = TurnDropLog(log_turn);
                let mut in_turn = SubmitSettlement::new(move |accepted| {
                    assert!(accepted);
                    log_in.lock().unwrap().push("in_turn_init_and_fallback");
                });
                in_turn.mark_accepted();
                post_turn.mark_accepted();
                if should_panic {
                    panic!("simulated unwind after accept");
                }
                in_turn.finish();
                drop(turn);
            }
            post_turn.finish();
        }));
        assert_eq!(res.is_err(), should_panic);
        assert_eq!(
            *log.lock().unwrap(),
            vec!["in_turn_init_and_fallback", "drop_turn", "post_turn_pools"]
        );
    }
}

#[test]
fn parity_rejected_submit_then_recording_reuse() {
    use std::sync::{Arc, Mutex};

    let mut epoch: u64 = 0;
    let published: Arc<Mutex<Vec<(u64, usize)>>> = Arc::new(Mutex::new(Vec::new()));

    epoch = epoch.wrapping_add(1);
    let rec1 = RecordingParity {
        epoch,
        uses: vec![RecordedUse {
            pipeline_id: PipelineId::from_parts(1, 1),
            pipeline_parity: None,
            is_compute: false,
            is_indirect: false,
            bound_static_samplers: Vec::new(),
        }],
        qfot_barriers: Vec::new(),
    };
    let mut state = Some(RecordingParityState::Sealed(Arc::new(rec1)));
    let frozen_n = match &state {
        Some(RecordingParityState::Sealed(arc)) => Arc::clone(arc),
        _ => panic!("expected sealed epoch 1"),
    };
    let pub_rej = Arc::clone(&published);
    {
        let settle = SubmitSettlement::new(move |accepted| {
            if accepted {
                pub_rej.lock().unwrap().push((frozen_n.epoch, frozen_n.uses.len()));
            }
        });
        settle.finish();
    }
    assert!(published.lock().unwrap().is_empty(), "rejected epoch N must not publish");

    epoch = epoch.wrapping_add(1);
    let rec2 = RecordingParity {
        epoch,
        uses: vec![
            RecordedUse {
                pipeline_id: PipelineId::from_parts(2, 1),
                pipeline_parity: None,
                is_compute: true,
                is_indirect: true,
                bound_static_samplers: Vec::new(),
            },
            RecordedUse {
                pipeline_id: PipelineId::from_parts(3, 1),
                pipeline_parity: None,
                is_compute: false,
                is_indirect: false,
                bound_static_samplers: Vec::new(),
            },
        ],
        qfot_barriers: Vec::new(),
    };
    state = Some(RecordingParityState::Sealed(Arc::new(rec2)));
    let frozen_n1 = match &state {
        Some(RecordingParityState::Sealed(arc)) => Arc::clone(arc),
        _ => panic!("expected sealed epoch 2"),
    };
    let pub_acc = Arc::clone(&published);
    {
        let mut settle = SubmitSettlement::new(move |accepted| {
            if accepted {
                pub_acc.lock().unwrap().push((frozen_n1.epoch, frozen_n1.uses.len()));
            }
        });
        settle.mark_accepted();
        settle.finish();
    }
    assert_eq!(*published.lock().unwrap(), vec![(2, 2)]);

    let frozen_resubmit = match &state {
        Some(RecordingParityState::Sealed(arc)) => Arc::clone(arc),
        _ => panic!("expected sealed epoch 2 on resubmit"),
    };
    let pub_unwind = Arc::clone(&published);
    let unwind_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let mut settle = SubmitSettlement::new(move |accepted| {
            if accepted {
                pub_unwind.lock().unwrap().push((frozen_resubmit.epoch, frozen_resubmit.uses.len()));
            }
        });
        settle.mark_accepted();
        panic!("simulated acceptance callback unwind");
    }));
    assert!(unwind_res.is_err());
    assert_eq!(*published.lock().unwrap(), vec![(2, 2), (2, 2)]);

    // F136 regression: Classic acceptance and deferred evaluation/retirement share the exact QFOT-assigned ordinal, and missing ordinal on an accepted submit records an explicit X1 invariant fault instead of silently dropping.
    let sink = vesuvite_gpu_abi::parity::TestSink::new();
    let slot = Arc::new(AcceptedSubmitOrdinal::new());
    assert_eq!(slot.load(), None);
    let slot_cb = Arc::clone(&slot);
    let classic_accept_id: Arc<Mutex<Option<u64>>> = Arc::new(Mutex::new(None));
    let deferred_eval_id: Arc<Mutex<Option<u64>>> = Arc::new(Mutex::new(None));
    let eval_slot = Arc::clone(&slot);
    let eval_out = Arc::clone(&deferred_eval_id);
    let mut settle_ord = SubmitSettlement::new(move |accepted| {
        if accepted {
            *eval_out.lock().unwrap() =
                AcceptedSubmitOrdinal::require_or_fault(Some(eval_slot.as_ref()), &sink, "accepted submit");
        }
    });
    let qfot_assigned = 77u64;
    let published_id = slot_cb.publish(qfot_assigned);
    *classic_accept_id.lock().unwrap() = Some(published_id);
    settle_ord.mark_accepted();
    settle_ord.finish();
    assert_eq!(*classic_accept_id.lock().unwrap(), Some(qfot_assigned));
    assert_eq!(*deferred_eval_id.lock().unwrap(), Some(qfot_assigned));

    let missing_sink = vesuvite_gpu_abi::parity::TestSink::new();
    let missing_slot = AcceptedSubmitOrdinal::new();
    let mut settle_missing = SubmitSettlement::new(|accepted| {
        if accepted {
            assert_eq!(
                AcceptedSubmitOrdinal::require_or_fault(
                    Some(&missing_slot),
                    &missing_sink,
                    "missing ordinal test",
                ),
                None
            );
        }
    });
    settle_missing.mark_accepted();
    settle_missing.finish();
    assert_eq!(missing_sink.fault_count(vesuvite_gpu_abi::parity::Validator::War), 1);
    assert!(
        missing_sink
            .faults(vesuvite_gpu_abi::parity::Validator::War)
            .iter()
            .any(|(code, _)| *code == "parity_missing_submit_ordinal")
    );

    let rejected_slot = AcceptedSubmitOrdinal::new();
    let rejected_seen: Arc<Mutex<Option<u64>>> = Arc::new(Mutex::new(Some(999)));
    let rej_out = Arc::clone(&rejected_seen);
    let settle_rej = SubmitSettlement::new(move |accepted| {
        *rej_out.lock().unwrap() = if accepted { rejected_slot.load() } else { None };
    });
    settle_rej.finish();
    assert_eq!(*rejected_seen.lock().unwrap(), None);
}

/// By what each kind of list records: whether its buffer goes to the queue, with no card at hand. The calls themselves are recorded in `records_tests`.
#[test]
fn only_a_list_with_no_command_is_left_out() {
    let here = std::panic::Location::caller();
    let list = |record: &dyn Fn(&ListBuffer)| {
        let buf = ListBuffer::new(cb(7));
        record(&buf);
        let mut held = ListsHeld::default();
        let sends = held.sends(&buf) == Some(cb(7));
        (sends, [held.sent, held.barriers, held.empty], buf.unnoted().is_some())
    };
    let pipeline_set_and_words = |buf: &ListBuffer| (0..3).for_each(|_| _ = buf.work());
    let work = |buf: &ListBuffer| {
        buf.told(here);
        let _ = buf.work();
    };
    assert_eq!(list(&|_| ()), (false, [0, 0, 1], false), "nothing");
    assert_eq!(list(&|buf| _ = buf.id()), (false, [0, 0, 1], false), "looked up alone");
    assert_eq!(list(&pipeline_set_and_words), (true, [1, 0, 0], false), "a bind of records with no draw behind it");
    assert_eq!(list(&|buf| { pipeline_set_and_words(buf); work(buf) }), (true, [1, 0, 0], false), "that and a dispatch");
    assert_eq!(list(&work), (true, [1, 0, 0], false), "a draw alone, or a copy of ours");
    assert_eq!(list(&|buf| _ = buf.barriers()), (true, [1, 1, 0], false), "barriers alone");
    assert_eq!(list(&|buf| { _ = buf.barriers(); work(buf); _ = buf.barriers() }), (true, [1, 0, 0], false), "patches of view records between two barriers");
    assert_eq!(list(&|buf| buf.told(here)), (true, [1, 0, 0], true), "work recorded past the calls that note it is sent, and a fault");
}
