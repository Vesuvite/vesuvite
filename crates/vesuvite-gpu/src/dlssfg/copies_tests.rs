//! No two frames share depth and motion pictures while one is in use, and every way a list can go gives them back.

use std::collections::VecDeque;

use vesuvite_gpu_abi::{BarrierAccess, BarrierSync, CmdListHandle, ImageId};

use super::*;
use crate::titlecopy::Frame;

const SIZE: MadeFor = made_for(2560, 1440);
const OTHER: MadeFor = made_for(3840, 2160);

const fn made_for(width: u64, height: u32) -> MadeFor {
    [picture(width, height, 40), picture(width, height, 34)]
}

pub(super) const fn picture(width: u64, height: u32, format: u32) -> vesuvite_gpu_abi::ResourceDesc {
    vesuvite_gpu_abi::ResourceDesc {
        dimension: 3,
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: vesuvite_gpu_abi::DxgiFormat(format),
        sample_desc: vesuvite_gpu_abi::SampleDesc { count: 1, quality: 0 },
        layout: 0,
        flags: 0,
    }
}

/// The ring over pictures no card has, numbered as they are made.
#[derive(Default)]
struct Frames {
    ring: Ring,
    made: u32,
    submitted: Option<Inputs>,
}

impl Frames {
    fn take(&mut self, made_for: MadeFor) -> Result<Arc<InputCopies>, NoCopies> {
        let made = &mut self.made;
        self.ring.take(made_for, || {
            *made += 1;
            Ok(InputCopies { depth: ImageId::from_parts(*made, 7), vectors: ImageId::from_parts(*made, 8), made_for })
        })
    }

    /// The title records a dispatch into `host`, which holds the pictures as `copy_inputs` has it do.
    fn record(&mut self, host: &HostList) -> Option<ImageId> {
        let copies = self.take(SIZE).ok();
        if let Some(copies) = &copies {
            host.hold(Box::new(copies.clone()));
        }
        let depth = copies.as_ref().map(|c| c.depth);
        host.framegen.note(copies.map(|copies| inputs(copies, false)).ok_or(None));
        depth
    }

    /// The card has `host`, and its frame's present asks.
    fn send(&mut self, host: &HostList) {
        host.framegen.given(Frame::for_test(1));
        let mut handed = Handed::new();
        handed.accept(&host.framegen);
        self.submitted = handed.for_present(Frame::for_test(1)).ok();
    }

    /// How many pictures a next frame could take now.
    fn free(&mut self) -> usize {
        let taken: Vec<_> = std::iter::from_fn(|| self.take(SIZE).ok()).collect();
        taken.len()
    }
}

pub(super) fn inputs(copies: Arc<InputCopies>, reset: bool) -> Inputs {
    Inputs {
        copies,
        render: [2560, 1440],
        vectors_size: [2560, 1440],
        vectors_scale: [1.0; 2],
        jitter: [0.25, -0.125],
        reset,
        planes: [0.1, 10_000.0],
        fov: 50f32.to_radians(),
        depth_inverted: true,
        vectors_jittered: false,
        vectors_at_output: false,
        camera: None,
    }
}

fn list(n: u32) -> HostList {
    HostList::new(CmdListHandle::from_parts(0x7_f600 + n, 1))
}

#[test]
fn frames_on_their_way_never_share_a_picture_and_a_finished_one_is_used_again() {
    let mut frames = Frames::default();
    // Each frame: the list that writes the copy, and then the call of NGX that reads it, until the card is through.
    let mut on_the_card = VecDeque::new();
    for n in 0..40u32 {
        // The copy of the frame before is through long before NGX has read it.
        on_the_card.back().inspect(|(list, _): &&(HostList, Inputs)| list.release());
        let list = list(n);
        let depth = frames.record(&list).expect("a picture is free");
        assert!(on_the_card.iter().all(|(_, read)| read.copies.depth != depth), "frame {n} writes what is read");
        frames.send(&list);
        on_the_card.push_back((list, frames.submitted.take().expect("sent")));
        if on_the_card.len() == MOST_COPIES {
            on_the_card.pop_front();
        }
    }
    assert_eq!(frames.made as usize, MOST_COPIES, "made once each");
}

#[test]
fn a_picture_is_in_use_while_either_the_list_or_the_reader_holds_it() {
    let mut frames = Frames::default();
    let list = list(100);
    let depth = frames.record(&list);
    frames.send(&list);
    let read = frames.submitted.take().expect("sent");
    list.release();
    assert_eq!(frames.free(), MOST_COPIES - 1, "the reader has it still");
    drop(read);
    assert_eq!(frames.take(SIZE).map(|c| c.depth).ok(), depth);

    let list = self::list(101);
    frames.record(&list);
    frames.send(&list);
    drop(frames.submitted.take());
    assert_eq!(frames.free(), MOST_COPIES - 1, "the list writes it still");
    list.release();
    assert_eq!(frames.free(), MOST_COPIES);
}

#[test]
fn with_all_in_use_a_frame_has_no_inputs_and_nothing_more_is_made() {
    let mut frames = Frames::default();
    let lists: Vec<_> = (0..=MOST_COPIES as u32).map(|n| list(200 + n)).collect();
    let mut read = Vec::new();
    for host in &lists[..MOST_COPIES] {
        assert!(frames.record(host).is_some());
        frames.send(host);
        read.extend(frames.submitted.take());
    }
    assert_eq!(frames.take(SIZE).err(), Some(NoCopies::AllInUse));
    assert_eq!(frames.record(&lists[MOST_COPIES]), None);
    frames.send(&lists[MOST_COPIES]);
    assert!(frames.submitted.is_none(), "the present finds none");
    assert_eq!((frames.ring.held(), frames.made as usize), (MOST_COPIES, MOST_COPIES));
    drop(read);
    lists[0].release();
    assert!(frames.record(&lists[0]).is_some());
}

#[test]
fn a_list_that_is_reset_dropped_or_recorded_again_gives_its_pictures_back() {
    let mut frames = Frames::default();
    // Reset, or refused by the host: both release the list.
    let reset = list(400);
    frames.record(&reset);
    reset.release();
    assert_eq!(frames.free(), MOST_COPIES);
    // Let go of without a word before it was ever sent.
    let dropped = list(401);
    frames.record(&dropped);
    drop(dropped);
    assert_eq!(frames.free(), MOST_COPIES);
    // A second dispatch in one list: the list writes both until it goes, the frame's inputs are the later ones.
    let twice = list(402);
    frames.record(&twice);
    let later = frames.record(&twice);
    assert_eq!(frames.free(), MOST_COPIES - 2);
    frames.send(&twice);
    assert_eq!(frames.submitted.as_ref().map(|i| i.copies.depth), later);
    twice.release();
    assert_eq!(frames.free(), MOST_COPIES - 1);
}

#[test]
fn a_list_kept_unsent_keeps_its_picture_until_it_is_sent_late() {
    let mut frames = Frames::default();
    let kept = list(500);
    let depth = frames.record(&kept);
    for n in 0..20 {
        let list = list(501 + n);
        assert_ne!(frames.record(&list), depth, "frame {n} writes what the kept list writes too");
        frames.send(&list);
        drop(frames.submitted.take());
    }
    frames.send(&kept);
    assert_eq!(frames.submitted.take().map(|i| i.copies.depth), depth);
    kept.release();
    assert_eq!(frames.free(), MOST_COPIES);
}

#[test]
fn a_list_the_card_ran_gives_its_picture_back() {
    let card = crate::host::test_card::Card::new();
    let mut frames = Frames::default();
    let list = list(600);
    frames.record(&list);
    frames.send(&list);
    assert!(card.runs(&[&list]));
    drop(frames.submitted.take());
    assert_eq!(frames.free(), MOST_COPIES - 1, "the list has it until it is recycled");
    drop(card);
    list.release();
    assert_eq!(frames.free(), MOST_COPIES, "and the submission does not have it any more");
}

#[test]
fn pictures_of_another_size_go_when_free_and_count_until_then() {
    let mut frames = Frames::default();
    let idle = Arc::downgrade(&frames.take(SIZE).expect("free"));
    let used: Vec<_> = (0..2).map(|_| frames.take(SIZE).expect("free")).collect();
    let new: Vec<_> = (0..2).map(|_| frames.take(OTHER).expect("free")).collect();
    assert!(new.iter().all(|c| c.made_for == OTHER));
    assert_eq!((frames.ring.held(), idle.strong_count()), (MOST_COPIES, 2), "the idle one was taken again");
    assert_eq!(frames.take(OTHER).err(), Some(NoCopies::AllInUse), "the bound is over both sizes");
    drop(used);
    assert!(frames.take(OTHER).is_ok());
    assert_eq!((frames.ring.held(), idle.strong_count()), (3, 0));
}

#[test]
fn switched_off_the_pictures_are_freed_as_their_last_users_finish() {
    let mut frames = Frames::default();
    let list = list(700);
    frames.record(&list);
    frames.send(&list);
    let read = frames.submitted.take().expect("sent");
    let (used, idle) = (Arc::downgrade(&read.copies), Arc::downgrade(&frames.take(SIZE).expect("free")));
    assert_eq!((used.strong_count(), idle.strong_count()), (3, 1));
    frames.ring = Ring::default();
    assert_eq!((used.strong_count(), idle.strong_count()), (2, 0));
    list.release();
    drop(read);
    assert_eq!(used.strong_count(), 0);
}

#[test]
fn a_picture_that_cannot_be_made_is_said_and_takes_no_place() {
    let mut ring = Ring::default();
    let none = Failure { why: "no memory".to_owned(), memory: true };
    assert_eq!(ring.take(SIZE, || Err(none.clone())).err(), Some(NoCopies::NotMade(none)));
    assert_eq!(ring.held(), 0);
}

#[test]
fn the_copy_is_ordered_behind_the_last_read_and_ahead_of_the_next() {
    let copies = InputCopies { depth: ImageId::from_parts(1, 1), vectors: ImageId::from_parts(2, 1), made_for: SIZE };
    let (before, after) = (before_copy(&copies), after_copy(&copies));
    for (image, (before, after)) in [copies.depth, copies.vectors].into_iter().zip(before.into_iter().zip(after)) {
        assert_eq!((before.image, after.image), (image, image));
        assert_eq!((before.sync[1], after.sync[0]), (BarrierSync::COPY.0, BarrierSync::COPY.0));
        assert_eq!((before.layout[1], after.access[0]), (after.layout[0], BarrierAccess::COPY_DEST.0));
        assert_eq!((before.sync[0], after.sync[1]), (BarrierSync::COMPUTE_SHADING.0, BarrierSync::COMPUTE_SHADING.0));
        assert_eq!(after.access[1], BarrierAccess::SHADER_RESOURCE.0);
    }
}

#[test]
fn pictures_of_another_shape_samples_or_flags_are_not_used_again() {
    let mut frames = Frames::default();
    let first = frames.take(SIZE).expect("free").depth;
    assert_eq!(frames.take(SIZE).expect("free").depth, first, "the same again");
    let changes: [fn(&mut vesuvite_gpu_abi::ResourceDesc); 5] =
        [|d| d.sample_desc.count = 4, |d| d.depth_or_array_size = 2, |d| d.mip_levels = 3, |d| d.dimension = 4, |d| d.flags = 2];
    for (change, which) in changes.into_iter().flat_map(|change| [(change, 0), (change, 1)]) {
        let first = frames.take(SIZE).expect("free").depth;
        let mut other = SIZE;
        change(&mut other[which]);
        let made = frames.take(other).expect("free");
        assert_eq!((made.made_for == other, made.depth != first), (true, true), "{other:?}");
    }
}
