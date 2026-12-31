//! The whole way on the card: the title's lists draw a moving square, its depth and its motion, and present it; the swapchain is headless, and what the generator made is read from the files of the proof and judged.
//! `cargo test -p vesuvite-gpu --lib frame_generation::on_card -- --ignored`, in a process of its own, with NVIDIA's libnvidia-ngx-dlssg.so in `VSV_DLSS_PATH`; the files go to `VSV_FRAMEGEN_OUT`. On the software driver (`records/framegen/soft.sh .. joined`) there is no generator: the title's lists and presents run there and nothing else.

use std::path::{Path, PathBuf};
use std::time::Duration;

use vesuvite_gpu_abi::{BarrierAccess, BarrierSync, DsvDesc, GlobalBarrier, HostBackend, QueueKind, Rect, RtvDesc};

use super::*;
use crate::dlssfg::{Camera, Dispatched, counts, dispatched, generated_each};
use crate::host::HostList;
use crate::queue::QueueForTest;

#[path = "../../stencil_card/held.rs"]
mod held;
#[allow(dead_code)]
#[path = "../../../../../vesuvite-gpu-vk/src/upscale/framegen_scene.rs"]
mod scene;
#[path = "../../stencil_card/tap.rs"]
mod tap;

use held::Held;
use scene::{GROUND, Picture, SQUARE, Scene};

const SCENE: Scene = Scene { size: [1280, 720], side: 160, speed: 48 };
const RENDER: [u32; 2] = [640, 360];
/// The first is shown before frame generation is on, the second starts anew: pictures from the third on, and the second and third of these are saved.
const FRAMES: u32 = 12;
const WAIT_NS: u64 = 20_000_000_000;
const NEAR: f32 = 0.1;
const FAR: f32 = 1000.0;
const DEPTH_WRITE: u32 = 0x10;
const RENDER_TARGET: u32 = 0x4;
const SHADER_READ: u32 = 0xC0;

fn camera() -> Option<Camera> {
    let matrix = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    Some(Camera { matrix, near: NEAR, far: FAR, fov_degrees: 1f32.to_degrees(), aspect: SCENE.size[0] as f32 / SCENE.size[1] as f32 })
}

fn picture(size: [u32; 2], format: u32, flags: u32) -> This {
    let mut desc = [0u32; 14];
    (desc[0], desc[2], desc[4], desc[6]) = (3, 0x1_0000, size[0], size[1]);
    (desc[7], desc[8], desc[9], desc[12]) = (1 | 1 << 16, format, 1, flags);
    test_committed_texture(&desc)
}

/// A list as the title makes one, on the card and not on a noted handle.
fn title_list() -> TitleList {
    let iid = crate::object::guid(0x5b160d0f, 0xac1b, 0x4185, [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55]);
    let mut list: This = std::ptr::null();
    assert_eq!(crate::list::create_list(std::ptr::null(), 0, 0, std::ptr::dangling(), std::ptr::null(), &raw const iid, &raw mut list), crate::object::S_OK);
    TitleList(list)
}

struct Title {
    backend: &'static dyn HostBackend,
    depth: This,
    vectors: This,
    shown: This,
}

impl Title {
    /// Frame `frame` of the scene, and the title's upscaler call for it.
    fn records(&self, list: &HostList, frame: u32) {
        let (backend, cmd) = (self.backend, list.recording().cmd());
        let all = [self.depth, self.vectors, self.shown];
        let [depth, vectors, shown] = all.map(|t| crate::resource::host_resource(t).expect("made"));
        let turns = |from: [u32; 3], to: [u32; 3]| (0..3).for_each(|i| crate::barriers::title_transition(list, all[i] as usize, u32::MAX, from[i], to[i]));
        let drawn = [DEPTH_WRITE, RENDER_TARGET, RENDER_TARGET];
        let rests = [SHADER_READ, SHADER_READ, 0];
        turns(if frame == 0 { [0; 3] } else { rests }, drawn);
        let whole = |size: [u32; 2]| Rect { left: 0, top: 0, right: size[0] as i32, bottom: size[1] as i32 };
        let left = SCENE.left(frame as f32) as u32;
        let square = |part: u32| {
            let [left, top, side] = [left, SCENE.top(), SCENE.side].map(|v| (v / part) as i32);
            Rect { left, top, right: left + side, bottom: top + side }
        };
        let to_render = SCENE.size[0] / RENDER[0];
        let (a, b) = (NEAR / (FAR - NEAR), NEAR * FAR / (FAR - NEAR));
        let still = [0.0; 4];
        let moved = [-((SCENE.speed / to_render) as f32), 0.0, 0.0, 0.0];
        let colour = |c: scene::Rgb| [c[0], c[1], c[2], 255].map(|v| f32::from(v) / 255.0);
        let rtv = |format| RtvDesc { format: DxgiFormat(format), dimension: 4, mip_slice: 0, first_array_slice: 0, array_size: 1, plane_slice: 0 };
        let dsv = DsvDesc { format: DxgiFormat(20), dimension: 3, array_size: 1, ..DsvDesc::default() };
        // The square 1 from the camera, the ground 10.
        for (away, vector, shade, small, large) in [(10.0, still, GROUND, whole(RENDER), whole(SCENE.size)), (1.0, moved, SQUARE, square(to_render), square(1))] {
            backend.cmd_clear_dsv(cmd, depth, &dsv, 1, b / away - a, 0, &[small]);
            backend.cmd_clear_rtv(cmd, vectors, &rtv(34), vector, &[small]);
            backend.cmd_clear_rtv(cmd, shown, &rtv(RGBA8), colour(shade), &[large]);
            let next = |s: BarrierSync, a: BarrierAccess| GlobalBarrier { sync: [s.0; 2], access: [a.0; 2] };
            backend.cmd_barrier(cmd, &[next(BarrierSync::DEPTH_STENCIL, BarrierAccess::DEPTH_STENCIL_WRITE), next(BarrierSync::RENDER_TARGET, BarrierAccess::RENDER_TARGET)], &[], &[]);
        }
        turns(drawn, rests);
        dispatched(list, || Dispatched { render: RENDER, upscale: SCENE.size, ..Dispatched::for_test(self.depth, self.vectors, 0.0) });
    }
}

/// The one run's folder in `folder`, once the text that is written last is there.
fn saved(folder: &Path) -> PathBuf {
    let run = std::fs::read_dir(folder).expect("the folder").map(|e| e.expect("an entry").path()).max().expect("a run");
    let there = (0..12_000).any(|_| run.join("triple-1.txt").is_file() || { std::thread::sleep(Duration::from_millis(5)); false });
    assert!(there, "nothing was saved in 60 s");
    run
}

fn read(path: &Path) -> Picture {
    let (size, pixels) = crate::dlssfg::read_for_test(path);
    Picture { size, pixels }
}

/// The saved pictures against the scene: title frame `n` of the log is the scene's `n - 1`.
fn judged(run: &Path) {
    let at = |name: &str| read(&run.join(format!("triple-1-{name}.png")));
    for (name, nr) in [("1-real-4", 4), ("3-real-5", 5)] {
        assert!(at(name).pixels == SCENE.draw((nr - 1) as f32).pixels, "{name} is not the title's frame");
    }
    let found = SCENE.judge(&at("2-generated-between-4-and-5"), 4);
    println!("GENERATED {found:?}");
    found.expect("the square is halfway");
    let text = std::fs::read_to_string(run.join("triple-1.txt")).expect("the text");
    println!("{text}");
    assert!(text.matches(" apart 0.00").count() >= 6, "the ground does not move, and most points are on it");
}

#[test]
#[ignore = "hardware: an RTX 40 card and NVIDIA's libnvidia-ngx-dlssg.so in VSV_DLSS_PATH, in a process of its own"]
fn a_moving_square_goes_through_the_titles_presents_and_a_picture_halfway_goes_ahead_of_each() {
    let out = std::env::var_os("VSV_FRAMEGEN_OUT").map_or_else(std::env::temp_dir, PathBuf::from).join(format!("joined-{}", std::process::id()));
    for (name, value) in [("VSV_FRAMEGEN_PROOF", out.as_os_str()), ("VSV_FRAMEGEN_PROOF_AT", "3".as_ref()), ("VSV_FRAMEGEN_PROOF_EVERY", "0".as_ref())] {
        // SAFETY: the first lines of the one test of this process; nothing else reads the environment yet.
        unsafe { std::env::set_var(name, value) };
    }
    tap::listen();
    crate::backend::install_backend(Box::new(tap::device()));
    let host = crate::host::host().expect("a host");
    let backend = crate::backend::require_backend();
    if tap::validated() {
        assert!(tap::looks_at_the_order(backend), "the layer was asked for and does not look at the order");
    }
    crate::dlssfg::set_camera_source(camera);
    crate::dlssfg::ask(1);
    crate::dlss::dlss_for_test(true);
    crate::dlssfg::prepare().iter().for_each(|line| println!("{line}"));
    let generates = !tap::software();
    assert_eq!(backend.framegen_caps().dlss_max_generated > 0, generates, "{:?}", backend.framegen_caps());
    let title = Title { backend, depth: picture(RENDER, 19, 2 | 4), vectors: picture(RENDER, 34, 1 | 4), shown: picture(SCENE.size, RGBA8, 1 | 4) };
    let queue: &'static QueueForTest = leaked(QueueForTest::new());
    let mut sent = Vec::new();
    for frame in 0..FRAMES {
        let list = title_list();
        crate::list::with_state(list.0, |host, _| title.records(host, frame));
        list.close();
        sent.push(Held::sent("a list of the title's", list, |list| queue.submits(&[list.0])));
        queue.presents(title.shown);
        assert_eq!(generated_each(), u32::from(generates), "{}", crate::dlssfg::status());
    }
    // Behind all of the run on the same line: when the card is through with this one, it is with every one before.
    let last = HostList::new(backend.create_cmd_list(QueueKind::Graphics, true).expect("a list"));
    last.close();
    let last = Held::sent("the last list, behind the whole run", last, |last| host.execute(&[last])).back(|last| host.through_with(last, WAIT_NS));
    let lists: Vec<_> = sent.into_iter().map(|held| held.back(|_| host.through_with(&last, WAIT_NS))).collect();
    let c = counts();
    if generates {
        judged(&saved(&out));
        println!("SAVED {}", out.display());
        let made = u64::from(FRAMES) - 2;
        assert_eq!((c.real, c.made, c.real_queued, c.generated_queued, c.features), (u64::from(FRAMES), made, u64::from(FRAMES), made, 1));
        assert_eq!((c.by_name("none sent"), c.by_name("anew")), (1, 1));
    } else {
        assert_eq!(c, Default::default(), "nothing counts while it is off");
        println!("NOT SHOWN: the generator, its picture, two presents of one frame and the saved files: the software driver has no NGX");
    }
    drop(lists);
    crate::host::reap_completed();
    crate::frame::reap();
    // Every message is red, NVIDIA's own objects' among them: which of those are excused is for card_test.rs of vesuvite-gpu-vk to say, once it does.
    let said = tap::take_validation();
    said.iter().for_each(|(line, times)| println!("validation ({times}x): {line}"));
    assert!(said.is_empty(), "messages of the validation layer");
    println!("validated: {}; ran on the card: {FRAMES} frames of {:?}", tap::validated(), SCENE.size);
}
