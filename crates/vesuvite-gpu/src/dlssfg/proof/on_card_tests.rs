//! On the card, without the generator: what is saved is what the pictures held when their frame was sent, though they are written again at once, and the points are the title's own texels.
//! `cargo test -p vesuvite-gpu --lib dlssfg::proof::on_card_tests -- --ignored`, in a process of its own; on the software driver by `records/framegen/soft.sh .. proof`.

use vesuvite_gpu_abi::{DsvDesc, LegacyBarrier, Rect, RtvDesc};

use super::super::matrices_tests::{camera, view};
use super::*;
use crate::titlecopy::Frame;

#[path = "../../list/stencil_card/held.rs"]
mod held;
#[path = "../../list/stencil_card/tap.rs"]
mod tap;

use held::Held;

const SIZE: [u32; 2] = [320, 180];
const RENDER: [u32; 2] = [160, 90];
const WAIT_NS: u64 = 20_000_000_000;
const DEPTH_WRITE: u32 = 0x10;
const RENDER_TARGET: u32 = 0x4;
const SHADER_READ: u32 = 0xC0;

fn texture(format: u32, flags: u32) -> This {
    let mut desc = [0u32; 14];
    (desc[0], desc[2], desc[4], desc[6]) = (3, 0x1_0000, RENDER[0], RENDER[1]);
    (desc[7], desc[8], desc[9], desc[12]) = (1 | 1 << 16, format, 1, flags);
    crate::resource::test_committed_texture(&desc)
}

/// A texel of picture `which` in frame `frame`: no two pictures and no two rows are alike.
fn colour(frame: u32, which: u32, x: u32, y: u32) -> [u8; 3] {
    [(x + 40 * frame) as u8, (y + 90 * which) as u8, (x / 8 + y + 17 * frame + 60 * which) as u8]
}

struct Bench {
    host: &'static Host,
    backend: &'static dyn HostBackend,
    pictures: Arc<Pictures>,
}

type Sent = Held<(HostList, BufferId)>;

impl Bench {
    fn list(&self) -> HostList {
        HostList::new(self.backend.create_cmd_list(QueueKind::Graphics, true).expect("a list"))
    }

    fn sends(&self, what: &'static str, list: HostList, buffer: BufferId) -> Sent {
        assert_eq!(list.fault(), None, "{what}");
        list.close();
        Held::sent(what, (list, buffer), |(list, _)| self.host.execute(&[list]))
    }

    /// Both of our pictures get what frame `frame` shows, as the generator's list leaves them.
    fn fills(&self, frame: u32) -> Sent {
        let (backend, pitch) = (self.backend, (SIZE[0] * 4).next_multiple_of(256));
        let each = u64::from(pitch * SIZE[1]).next_multiple_of(APART);
        let buffer = backend.create_buffer(MemoryKind::Upload, MemoryPool::Upload, 2 * each, false, false).expect("a buffer");
        let to = backend.buffer_mapped_ptr(buffer).expect("mapped");
        for (which, y, x) in (0..2).flat_map(|w| (0..SIZE[1]).flat_map(move |y| (0..SIZE[0]).map(move |x| (w, y, x)))) {
            let [r, g, b] = colour(frame, which, x, y);
            let at = u64::from(which) * each + u64::from(y * pitch + x * 4);
            // SAFETY: a texel inside the buffer, which no list has yet.
            unsafe { to.add(at as usize).cast::<[u8; 4]>().write([r, g, b, 255]) };
        }
        let (list, images) = (self.list(), [self.pictures.kept, self.pictures.generated]);
        let cmd = list.recording().cmd();
        let turn = |before, after| {
            let all = images.map(|image| LegacyBarrier::ImageTransition { image, subresource: u32::MAX, before, after });
            backend.cmd_legacy_barriers(cmd, &all);
        };
        turn(PICTURE_REST, STATE_COPY_DEST);
        for (which, image) in images.into_iter().enumerate() {
            let footprint = SubresourceFootprint { format: DxgiFormat::R8G8B8A8_UNORM, width: SIZE[0], height: SIZE[1], depth: 1, row_pitch: pitch };
            let from = TextureCopyLocation::PlacedFootprint { buffer, footprint: PlacedSubresourceFootprint { offset: which as u64 * each, footprint } };
            backend.cmd_copy_texture_region_host(cmd, &TextureCopyLocation::SubresourceIndex { image, subresource: 0 }, [0; 3], &from, None);
        }
        turn(STATE_COPY_DEST, PICTURE_REST);
        self.sends("the list that fills our pictures, and its buffer", list, buffer)
    }

    fn back(&self, sent: Sent) {
        let (list, buffer) = sent.back(|(list, _)| self.host.through_with(list, WAIT_NS));
        drop(list);
        self.backend.destroy_buffer(buffer);
    }

    /// The title's depth and vectors, their right halves apart from the left, and our copies of them.
    fn inputs(&self, this: [This; 2]) -> (Held<HostList>, Inputs) {
        let (backend, list) = (self.backend, self.list());
        let cmd = list.recording().cmd();
        let [depth, vectors] = this.map(|t| crate::resource::host_resource(t).expect("made"));
        let turns = |from: [u32; 2], to: [u32; 2]| (0..2).for_each(|i| crate::barriers::title_transition(&list, this[i] as usize, u32::MAX, from[i], to[i]));
        let rtv = RtvDesc { format: RG16F, dimension: 4, mip_slice: 0, first_array_slice: 0, array_size: 1, plane_slice: 0 };
        let dsv = DsvDesc { format: DxgiFormat(20), dimension: 3, array_size: 1, ..DsvDesc::default() };
        turns([0; 2], [DEPTH_WRITE, RENDER_TARGET]);
        for (depth_of, vector, left) in [(0.5, [1.5, -0.25], 0), (0.125, [-3.0, 2.0], RENDER[0] / 2)] {
            let half = [Rect { left: left as i32, top: 0, right: (left + RENDER[0] / 2) as i32, bottom: RENDER[1] as i32 }];
            backend.cmd_clear_dsv(cmd, depth, &dsv, 1, depth_of, 0, &half);
            backend.cmd_clear_rtv(cmd, vectors, &rtv, [vector[0], vector[1], 0.0, 0.0], &half);
            let next = |s: BarrierSync, a: BarrierAccess| GlobalBarrier { sync: [s.0; 2], access: [a.0; 2] };
            backend.cmd_barrier(cmd, &[next(BarrierSync::DEPTH_STENCIL, BarrierAccess::DEPTH_STENCIL_WRITE), next(BarrierSync::RENDER_TARGET, BarrierAccess::RENDER_TARGET)], &[], &[]);
        }
        turns([DEPTH_WRITE, RENDER_TARGET], [SHADER_READ; 2]);
        dispatched(&list, || Dispatched { render: RENDER, vectors_scale: [2.0, 4.0], ..Dispatched::for_test(this[0], this[1], 0.0) });
        let frame = Frame::for_test(1);
        list.framegen.given(frame);
        assert_eq!(list.fault(), None);
        list.close();
        let sent = Held::sent("the title's list, its pictures and the copies", list, |list| self.host.execute(&[list]));
        let inputs = super::held(&HANDED).for_present(frame).expect("the frame's inputs");
        (sent, inputs)
    }
}

#[test]
#[ignore = "needs the graphics card or the software driver, in a process of its own"]
fn what_is_saved_is_what_the_card_had_when_the_frame_was_sent() {
    // Ahead of the backend: `view` lets go of pictures with made-up numbers, which would be real ones of ours.
    let of = |x: f64| view(&camera([x, 0.0, 0.0], 0.0, 0.0, 50.0), true);
    let matrices = of(0.01).matrices(Some(&of(0.0))).expect("matrices");
    generates_for_test();
    tap::listen();
    crate::backend::install_backend(Box::new(tap::device()));
    let host = crate::host::host().expect("a host");
    let backend = crate::backend::require_backend();
    if tap::validated() {
        assert!(tap::looks_at_the_order(backend), "the layer was asked for and does not look at the order");
    }
    let desc = vesuvite_gpu_abi::ResourceDesc { flags: 0x4, ..super::super::copies_tests::picture(u64::from(SIZE[0]), SIZE[1], 28) };
    let [kept, generated] = [(); 2].map(|()| make_image(&desc, PICTURE_REST).expect("a picture"));
    let bench = Bench { host, backend, pictures: Arc::new(Pictures { kept, generated, made_for: (SIZE[0], SIZE[1], 28) }) };
    let folder = std::env::temp_dir().join(format!("vesuvite-framegen-proof-{}", std::process::id()));
    std::fs::create_dir_all(&folder).expect("a folder");
    let mut watch = Watch::new(folder.clone(), 2, None);
    let (title, inputs) = bench.inputs([texture(19, 2 | 4), texture(34, 1 | 4)]);
    let mut lists = Vec::new();
    for frame in 1..=3 {
        lists.push(bench.fills(frame));
        let nth = Some(u64::from(frame));
        watch.look(host, &Seen { frame: 100 + u64::from(frame), nth, pictures: &bench.pictures, size: SIZE, format: DxgiFormat::R8G8B8A8_UNORM, inputs: &inputs, matrices: &matrices });
    }
    let text = folder.join("triple-1.txt");
    assert!((0..6_000).any(|_| text.is_file() || { std::thread::sleep(Duration::from_millis(5)); false }), "nothing was saved in 30 s");
    for (name, frame, which) in [("1-real-101", 1, 0), ("2-generated-between-101-and-102", 2, 1), ("3-real-102", 2, 0)] {
        let (size, pixels) = read_for_test(&folder.join(format!("triple-1-{name}.png")));
        assert_eq!(size, SIZE);
        let wrong = pixels.iter().enumerate().filter(|&(i, p)| *p != colour(frame, which, i as u32 % SIZE[0], i as u32 / SIZE[0])).count();
        assert_eq!(wrong, 0, "{name}: texels of another picture");
    }
    let text = std::fs::read_to_string(text).expect("the text");
    // Output is twice the vectors' size: 1.5, -0.25 times 2, 4 times 2; and -3, 2 likewise.
    let has = |place: &str, wants: &str| text.lines().any(|l| l.starts_with(place) && l.contains(wants));
    assert!(has("point 1 ", "depth 0.500000 title 6.00 -2.00 camera") && has("point 9 ", "depth 0.125000 title -12.00 16.00 camera"), "{text}");
    lists.into_iter().for_each(|sent| bench.back(sent));
    drop(title.back(|list| host.through_with(list, WAIT_NS)));
    crate::frame::reap();
    let said = tap::take_validation();
    said.iter().for_each(|(line, times)| println!("validation ({times}x): {line}"));
    assert!(said.is_empty(), "messages of the validation layer");
    std::fs::remove_dir_all(&folder).expect("removed");
    println!("validated: {}; ran on the card: 3 pictures of {} texels and 9 points", tap::validated(), SIZE[0] * SIZE[1]);
}
