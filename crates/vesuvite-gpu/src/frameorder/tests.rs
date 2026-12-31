use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Arc;

use vesuvite_gpu_abi::{BarrierAsk, CardWork, CopyEnd, WorkBarrier};

use super::session::{PATIENCE, SETTLE, WARM, wait_into};
use super::write::Writer;
use super::*;
use crate::descriptor::View;

const MEMORY: CardWork = CardWork::Barrier(WorkBarrier { all_commands: true, layouts: 0, image: None });

#[test]
fn the_variable_names_frames_and_maybe_a_present() {
    assert_eq!(parse("4"), Ok((4, Start::Recording)));
    assert_eq!(parse(" 2@1200 "), Ok((2, Start::Present(1200))));
    for wrong in ["", "0", "17", "x", "3@", "3@x", "-1"] {
        assert!(parse(wrong).is_err(), "{wrong}");
    }
}

/// A 64x32 texture of 4 mips and 6 slices in RGBA8 at `at`.
fn placed(at: u64, unordered: bool, view: &[u32]) -> View {
    let mut resource = [0u32; 14];
    (resource[0], resource[4], resource[6], resource[7], resource[8], resource[9]) = (3, 64, 32, 6 | 4 << 16, 28, 1);
    let mut desc = [0u32; 16];
    desc[..view.len()].copy_from_slice(view);
    (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
    View::Placed(unordered, resource, desc)
}

fn found(view: &View, stores: (bool, bool)) -> (Vec<Touch>, Vec<Unknown>) {
    let (mut touches, mut unknown) = (Vec::new(), Vec::new());
    push_view(view, stores, &mut touches, &mut unknown);
    (touches, unknown)
}

#[test]
fn a_view_names_the_subresources_it_shows() {
    let part = |unordered, view: &[u32]| match &found(&placed(0x7000_0000, unordered, view), (true, true)).0[..] {
        [Touch { place: Place::Image { at: 0x7000_0000, part, shape: [3, 64, 32, 6, 4, 28], .. }, writes, .. }] => {
            assert_eq!(*writes, unordered);
            (part.mips, part.slices, part.planes)
        }
        other => panic!("{other:?}"),
    };
    assert_eq!(part(false, &[28, 4, 0, 0, 1, 2, 0]), ((1, 2), (0, 1), (0, 1)), "2D");
    assert_eq!(part(false, &[28, 5, 0, 0, 0, u32::MAX, 2, 3, 0]), ((0, u32::MAX), (2, 3), (0, 1)), "2D array");
    assert_eq!(part(false, &[28, 9, 0, 0, 0, 1]), ((0, 1), (0, 6), (0, 1)), "cube");
    assert_eq!(part(true, &[28, 4, 3, 0]), ((3, 1), (0, 1), (0, 1)), "2D, unordered");
    assert_eq!(part(true, &[28, 5, 1, 4, 2, 0]), ((1, 1), (4, 2), (0, 1)), "2D array, unordered");
}

#[test]
fn an_unordered_view_is_written_only_by_a_shader_that_stores_to_images() {
    let view = placed(0x7000_0000, true, &[28, 4, 0, 0]);
    let writes = |stores| found(&view, stores).0[0].writes;
    assert!(writes((false, true)));
    assert!(!writes((true, false)));
}

#[test]
fn a_view_of_a_mip_handle_shares_no_address_with_memory() {
    let handle = crate::mips::HANDLE | 5;
    let (touches, unknown) = found(&placed(handle, false, &[28, 4, 0, 0, 0, 1]), (true, true));
    assert!(unknown.is_empty());
    assert!(matches!(touches[0].place, Place::Image { at, len: 1, .. } if at == handle), "{touches:?}");
}

#[test]
fn null_views_touch_nothing_and_structures_have_a_place_of_their_own() {
    assert_eq!(found(&View::Constant(0, 256), (true, true)), (vec![], vec![]));
    assert_eq!(found(&View::Shader(0, None), (true, true)), (vec![], vec![]));
    assert_eq!(found(&View::Unordered(0, 0, None), (true, true)), (vec![], vec![]));
    assert_eq!(found(&View::Sampler([0; 13]), (true, true)), (vec![], vec![]));
    let mut words = [0u32; 10];
    (words[1], words[4]) = (11, 0x5000);
    let (touches, _) = found(&View::Shader(0, Some(words)), (true, true));
    assert_eq!(touches, [Touch::new(Place::Structure { at: 0x5000 }, Via::Structure, true, false)]);
}

struct Folder(PathBuf);

impl Folder {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("vesuvite-frame-order-{}", std::process::id()));
        Self(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn program(id: u64, name: &str) -> Arc<Program> {
    let stage = ProgramStage { stage: "cs", hash: format!("{id:016x}"), name: Some(format!("{name}.hlsl")) };
    Arc::new(Program { id, name: name.to_owned(), stages: vec![stage] })
}

fn buffer(at: u64, len: u64, reads: bool, writes: bool) -> Touch {
    Touch::new(Place::Buffer { at, len }, if writes { Via::Unordered } else { Via::Read }, reads, writes)
}

fn dispatch(p: &Arc<Program>, touches: Vec<Touch>) -> Entry {
    Entry::Op(Op { kind: "dispatch", program: Some(Arc::clone(p)), args: vec![8, 8, 1], touches, constants: 7, ..Op::default() })
}

fn work(work: CardWork, stretch: u32) -> Entry {
    Entry::Work(Work { work, stretch })
}

/// Two passes, the second reading what the first wrote: the title asks for the barrier between and the layer for one behind.
fn list(zones: &OnList, input: u64) {
    let log = zones.order();
    log.begin(on());
    let (first, second) = (program(0xa, "Cull \"near\""), program(0xb, "Light"));
    log.add(dispatch(&first, vec![buffer(input, 16, true, false), buffer(0x1_0000, 256, true, true)]));
    log.add(work(CardWork::Dispatch, 1));
    log.add(Entry::Barrier(vec![buffer(0x1_0000, 256, true, true)]));
    {
        let _asker = asking(TITLE);
        asked(log, BarrierAsk { own: None, all_commands: false });
    }
    asked(log, BarrierAsk { own: Some("ClampPre"), all_commands: true });
    let mut picked = dispatch(&second, vec![buffer(0x1_0040, 64, true, false), buffer(0x2_0000, 64, true, true)]);
    if let Entry::Op(op) = &mut picked {
        op.unknown.push(Unknown { why: Reach::Heap, at: 0x9000, reads_buffers: false, reads_images: true, writes_buffers: false, writes_images: false });
    }
    log.add(picked);
    log.add(work(MEMORY, 2));
    log.add(work(CardWork::Dispatch, 3));
    asked(log, BarrierAsk { own: None, all_commands: true });
    log.add(work(MEMORY, 4));
    log.add(Entry::Value("write", 0x3_0000, 9));
}

/// A list of the layer's own ahead of the first: a copy between two host buffers no title memory is known for.
fn uploads() -> Vec<LayerLog> {
    let end = |n, at| CopyEnd::Buffer { buffer: vesuvite_gpu_abi::BufferId::from_parts(n, 0), at, bytes: 64 };
    let log = LogSlot::default();
    log.add(Entry::Copies(end(1, 0), end(2, 128)));
    log.add(work(CardWork::CopyBuffer { bytes: 64 }, 0));
    vec![LayerLog { before: 0, name: Cow::Borrowed("layer: uploads"), log: log.take() }]
}

/// The analyser's own test (`tools/frame-order`) reads the same file.
const SAMPLE: &str = include_str!("../../../../tools/frame-order/testdata/recorder.jsonl");

#[test]
fn whole_frames_are_written_in_the_order_they_were_sent() {
    let name = "frameorder::tests::whole_frames_are_written_in_the_order_they_were_sent";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_FRAME_ORDER", name, |_| ()) {
        return;
    }
    let folder = Folder::new();
    let path = folder.0.join("frame-order.jsonl");
    // Title memory the first pass reads: the same place for both frames, other content in the second.
    let input: &'static mut [u8; 16] = Box::leak(Box::new([1; 16]));
    let at = input.as_ptr() as u64;
    wait_into(2, Start::Recording, Some(Writer::create(&path).expect("file")));
    let early = OnList::default();
    for _ in 0..=SETTLE {
        assert!(!on(), "the recording has to settle first");
        session::presented(true);
    }
    assert!(on());
    list(&early, at);
    sent(1, TitleQueue::Direct, &[&early], Vec::new);
    for _ in 0..WARM {
        session::presented(true);
    }
    for frame in 0..2u64 {
        input.fill(1 + frame as u8);
        let zones = OnList::default();
        list(&zones, at);
        let none = OnList::default();
        none.order().take();
        edge("wait", Some(TitleQueue::Compute), 0x77, 5 + frame);
        sent(10 + frame, TitleQueue::Direct, &[&zones, &none], uploads);
        session::presented(true);
    }
    assert!(!on() && busy(), "every frame is sent, none has run");
    // The second submission's times are read first.
    for frame in [1u64, 0] {
        let ns = [0, 100, 5_100, 5_300, 9_300, 9_400].map(|t| 1_000_000 * (frame + 1) + t).to_vec();
        let layers = vec![vec![500_000, 501_000]];
        landed(10 + frame, || Landed { lists: vec![(0, ns)], layers });
    }
    landed(1, || panic!("a submission ahead of the first frame is not asked for"));
    session::presented(true);
    assert!(!busy());
    let text = std::fs::read_to_string(&path).expect("written").replace(&format!("\"at\":{at},"), "\"at\":4096,");
    let hash = |byte: u8| u64::from_le_bytes(*blake3::hash(&[byte; 16]).as_bytes().first_chunk().unwrap());
    let text = text.replace(&hash(1).to_string(), "111").replace(&hash(2).to_string(), "222");
    if std::env::var_os("VSV_TEST_FRAME_ORDER_SHOW").is_some() {
        println!("{text}");
    }
    assert_eq!(text, SAMPLE);
}

#[test]
fn a_submission_without_timestamps_is_written_once_it_has_run() {
    let name = "frameorder::tests::a_submission_without_timestamps_is_written_once_it_has_run";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_FRAME_ORDER_UNTIMED", name, |_| ()) {
        return;
    }
    let folder = Folder::new();
    let path = folder.0.join("frame-order.jsonl");
    wait_into(1, Start::Present(1), Some(Writer::create(&path).expect("file")));
    for _ in 0..=WARM {
        session::presented(false);
    }
    sent(3, TitleQueue::Direct, &[&OnList::default()], Vec::new);
    session::presented(false);
    assert!(busy());
    crate::cardzones::flight_landed(3);
    session::presented(false);
    assert!(!busy(), "nothing is waited for");
    let text = std::fs::read_to_string(&path).expect("written");
    assert_eq!(text.lines().last(), Some(r#"{"t":"end","frames":1,"submissions":1,"unlogged":0,"unread":0}"#));
}

#[test]
fn submissions_that_never_run_do_not_hold_the_file_open() {
    let name = "frameorder::tests::submissions_that_never_run_do_not_hold_the_file_open";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_FRAME_ORDER_LOST", name, |_| ()) {
        return;
    }
    let folder = Folder::new();
    let path = folder.0.join("frame-order.jsonl");
    wait_into(1, Start::Present(1), Some(Writer::create(&path).expect("file")));
    for _ in 0..=WARM {
        session::presented(false);
    }
    sent(3, TitleQueue::Direct, &[&OnList::default()], Vec::new);
    for _ in 0..=PATIENCE {
        assert!(busy());
        session::presented(false);
    }
    session::presented(false);
    assert!(!busy());
    let text = std::fs::read_to_string(&path).expect("written");
    let last = text.lines().last().expect("an end");
    assert_eq!(last, r#"{"t":"end","frames":1,"submissions":0,"unlogged":0,"unread":1}"#);
}
