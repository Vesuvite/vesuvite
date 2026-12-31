//! What DLSS gets of the title's upscaler dispatch, value by value: every number here is what the engine gave before FSR came in beside it.
//! A new field of a description may be added to these; no value that stands here may change.

mod card;
mod first_line;

use vesuvite_gpu_abi::{DxgiFormat, ImageId, UpscalerCamera, UpscalerCreateDesc, UpscalerEvalDesc, UpscalerKind};

use self::card::{Card, Told};
use super::*;
use crate::test_child::WaitingList;

const HDR: u32 = 0x01;
const JITTERED: u32 = 0x04;
const INVERTED: u32 = 0x08;
const INFINITE: u32 = 0x10;
const AUTO: u32 = 0x20;
const TITLES: u32 = HDR | JITTERED | INVERTED | INFINITE | AUTO;

/// The card, in the child of the test `name`, whose environment has `env` and nothing else for DLSS; the parent runs that child.
fn isolated(name: &str, env: &[(&str, &str)]) -> Option<Card> {
    let test = format!("dlss::dispatch::guard_tests::{name}");
    let inside = crate::test_child::run_in_isolated_child_with("VSV_TEST_DLSS_GUARD", &test, |child| {
        for other in ["VSV_UPSCALER", "VSV_DLSS_JITTER", "VSV_DLSS_PRESET", "VSV_DLSS_PATH"] {
            child.env_remove(other);
        }
        child.envs(env.iter().copied());
    });
    if !inside {
        return None;
    }
    let card = Card::new();
    crate::backend::install_backend(Box::new(card));
    crate::host::host().expect("a host");
    prepare().expect("the card has DLSS");
    ask_upscaler(None);
    Some(card)
}

fn texture(format: u32, flags: u32) -> This {
    let mut desc = [0u32; 14];
    (desc[0], desc[2], desc[4], desc[6]) = (3, 0x1_0000, 64, 64);
    (desc[7], desc[8], desc[9], desc[12]) = (1 | 1 << 16, format, 1, flags);
    crate::resource::test_committed_texture(&desc)
}

/// A resource of the title's that has no picture on the card.
fn buffer() -> This {
    let mut desc = [0u32; 14];
    (desc[0], desc[4], desc[6], desc[7], desc[9], desc[11]) = (1, 0x1_0000, 1, 1 | 1 << 16, 1, 1);
    crate::resource::test_committed_texture(&desc)
}

fn image(of: This) -> ImageId {
    crate::resource::host_resource(of).expect("a picture on the card")
}

/// `ffxDispatchDescUpscale` as the title fills it.
#[derive(Clone, Copy)]
struct Given {
    color: This,
    depth: This,
    vectors: This,
    exposure: This,
    reactive: This,
    transparency: This,
    output: This,
    jitter: [f32; 2],
    scale: [f32; 2],
    render: [u32; 2],
    upscale: [u32; 2],
    sharpen: (u8, f32),
    frame_ms: f32,
    pre_exposure: f32,
    reset: bool,
    near: f32,
    far: f32,
    fov: f32,
    metres: f32,
    flags: u32,
}

impl Given {
    fn new() -> Self {
        Self {
            color: texture(10, 1),
            depth: texture(40, 2),
            vectors: texture(34, 4),
            exposure: std::ptr::null(),
            reactive: std::ptr::null(),
            transparency: std::ptr::null(),
            output: texture(10, 4),
            jitter: [0.25, -0.125],
            scale: [-1280.0, 720.0],
            render: [1280, 720],
            upscale: [2560, 1440],
            sharpen: (1, 0.75),
            frame_ms: 16.5,
            pre_exposure: 1.5,
            reset: false,
            near: 10_000.0,
            far: 0.1,
            fov: 0.875,
            metres: 2.0,
            flags: 0,
        }
    }

    fn words(&self, list: This) -> [u64; 0x1B0 / 8] {
        let mut words = [0u64; 0x1B0 / 8];
        let base = words.as_mut_ptr().cast::<u8>();
        fn put<T>(base: *mut u8, at: usize, value: T) {
            assert!(at + size_of::<T>() <= 0x1B0);
            // SAFETY: inside the words, as asserted.
            unsafe { base.add(at).cast::<T>().write_unaligned(value) }
        }
        put(base, 0x0, DISPATCH_UPSCALE);
        put(base, 0x10, list);
        for (at, resource) in [
            (0x18, self.color),
            (0x48, self.depth),
            (0x78, self.vectors),
            (0xA8, self.exposure),
            (0xD8, self.reactive),
            (0x108, self.transparency),
            (0x138, self.output),
        ] {
            put(base, at, resource);
        }
        put(base, 0x168, self.jitter);
        put(base, 0x170, self.scale);
        put(base, 0x178, self.render);
        put(base, 0x180, self.upscale);
        put(base, 0x188, self.sharpen.0);
        put(base, 0x18C, self.sharpen.1);
        put(base, 0x190, self.frame_ms);
        put(base, 0x194, self.pre_exposure);
        put(base, 0x198, u8::from(self.reset));
        put(base, 0x19C, self.near);
        put(base, 0x1A0, self.far);
        put(base, 0x1A4, self.fov);
        put(base, 0x1A8, self.metres);
        put(base, 0x1AC, self.flags);
        words
    }
}

/// The title's context, made through the call the title makes.
struct Made(*mut c_void);

impl Made {
    fn new(flags: u32, max_render: [u32; 2], max_upscale: [u32; 2]) -> Self {
        let sizes = |s: [u32; 2]| u64::from(s[0]) | u64::from(s[1]) << 32;
        let mut words = [CREATE_UPSCALE, 0, u64::from(flags), 0, 0, 0];
        let at = words.as_mut_ptr().cast::<u8>();
        // SAFETY: inside the words.
        unsafe {
            at.add(0x14).cast::<u64>().write_unaligned(sizes(max_render));
            at.add(0x1C).cast::<u64>().write_unaligned(sizes(max_upscale));
        }
        let mut made = std::ptr::null_mut();
        assert_eq!(create_context(&raw mut made, words.as_ptr().cast(), std::ptr::null()), FFX_OK);
        Self(made)
    }

    fn titles() -> Self {
        Self::new(TITLES, [1280, 720], [2560, 1440])
    }

    /// The code the title gets.
    fn dispatches(&mut self, list: &WaitingList, given: &Given) -> u32 {
        dispatch(&raw mut self.0, given.words(list.this()).as_ptr().cast())
    }
}

impl Drop for Made {
    fn drop(&mut self) {
        assert_eq!(destroy_context(&raw mut self.0, std::ptr::null()), FFX_OK);
    }
}

fn created() -> UpscalerCreateDesc {
    UpscalerCreateDesc {
        kind: UpscalerKind::Dlss,
        render_width: 1280,
        render_height: 720,
        output_width: 2560,
        output_height: 1440,
        hdr: true,
        depth_inverted: true,
        auto_exposure: true,
        mv_jittered: true,
        depth_infinite: true,
        mv_at_output: false,
        preset: 13,
    }
}

fn evaluated(given: &Given) -> UpscalerEvalDesc {
    UpscalerEvalDesc {
        color: image(given.color),
        depth: image(given.depth),
        motion_vectors: image(given.vectors),
        output: image(given.output),
        exposure: None,
        render_size: [1280, 720],
        jitter: [0.25, -0.125],
        mv_scale: [-1280.0, 720.0],
        reset: false,
        sharpness: 0.0,
        pre_exposure: 1.5,
        reactive: None,
        transparency: None,
        frame_ms: 16.5,
        camera: UpscalerCamera { near: 10_000.0, far: 0.1, fov: 0.875, metres: 2.0 },
    }
}

#[test]
fn a_frame_and_the_ones_behind_it() {
    let Some(card) = isolated("a_frame_and_the_ones_behind_it", &[]) else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), Made::titles());
    let plain = evaluated(&given);
    let anew = UpscalerEvalDesc { reset: true, ..plain };

    assert_eq!(made.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Create(created()), Told::Evaluate(1, anew)], "a new feature has no history");
    assert_eq!(made.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Evaluate(1, plain)]);
    assert_eq!(made.dispatches(&list, &Given { reset: true, ..given }), 0);
    assert_eq!(card.told(), [Told::Evaluate(1, anew)]);

    assert_eq!(made.dispatches(&list, &Given { scale: [0.0, 0.0], pre_exposure: 0.0, ..given }), 0);
    assert_eq!(card.told(), [Told::Evaluate(1, UpscalerEvalDesc { mv_scale: [1.0, 1.0], pre_exposure: 1.0, ..plain })]);
    assert_eq!(made.dispatches(&list, &Given { scale: [-0.0, 3.0], pre_exposure: f32::INFINITY, ..given }), 0);
    assert_eq!(card.told(), [Told::Evaluate(1, UpscalerEvalDesc { mv_scale: [1.0, 3.0], pre_exposure: f32::INFINITY, ..plain })]);

    let unread = Given { sharpen: (0, 0.0), frame_ms: 0.0, near: 0.0, far: 0.0, fov: 0.0, metres: 0.0, flags: 3, ..given };
    assert_eq!(made.dispatches(&list, &unread), 0);
    assert_eq!(card.told(), [Told::Evaluate(1, UpscalerEvalDesc { frame_ms: 0.0, camera: UpscalerCamera::default(), ..plain })], "DLSS is told nothing of the others");
}

#[test]
fn a_dispatch_that_did_not_run_starts_the_history_anew() {
    let Some(card) = isolated("a_dispatch_that_did_not_run_starts_the_history_anew", &[]) else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), Made::titles());
    let plain = evaluated(&given);
    let anew = UpscalerEvalDesc { reset: true, ..plain };
    assert_eq!(made.dispatches(&list, &given), 0);
    card.told();

    for lacks in [
        Given { color: buffer(), ..given },
        Given { depth: std::ptr::null(), ..given },
        Given { vectors: buffer(), ..given },
        Given { output: std::ptr::null(), ..given },
        Given { exposure: buffer(), ..given },
    ] {
        assert_eq!(made.dispatches(&list, &lacks), 1);
        assert_eq!(card.told(), []);
        assert_eq!(made.dispatches(&list, &given), 0);
        assert_eq!(card.told(), [Told::Evaluate(1, anew)]);
        assert_eq!(made.dispatches(&list, &given), 0);
        assert_eq!(card.told(), [Told::Evaluate(1, plain)]);
    }

    card.refuses(false, true);
    assert_eq!(made.dispatches(&list, &given), 1);
    assert_eq!(card.told(), [Told::Evaluate(1, plain)]);
    card.refuses(false, false);
    assert_eq!(made.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Evaluate(1, anew)]);
}

#[test]
fn every_flag_of_the_context_and_no_other() {
    let Some(card) = isolated("every_flag_of_the_context_and_no_other", &[("VSV_DLSS_PRESET", "k")]) else { return };
    let (list, given) = (WaitingList::new(), Given { exposure: texture(41, 0), ..Given::new() });
    let none = UpscalerCreateDesc { hdr: false, depth_inverted: false, auto_exposure: false, mv_jittered: false, depth_infinite: false, preset: 11, ..created() };
    for (flags, wanted) in [
        (0, none),
        (HDR, UpscalerCreateDesc { hdr: true, ..none }),
        // Vectors at the output's size: DLSS is not told.
        (0x02, UpscalerCreateDesc { mv_at_output: true, ..none }),
        (JITTERED, UpscalerCreateDesc { mv_jittered: true, ..none }),
        (INVERTED, UpscalerCreateDesc { depth_inverted: true, ..none }),
        (INFINITE, UpscalerCreateDesc { depth_infinite: true, ..none }),
        (AUTO, UpscalerCreateDesc { auto_exposure: true, ..none }),
        (0x40, none),
    ] {
        let mut made = Made::new(flags, [1280, 720], [2560, 1440]);
        assert_eq!(made.dispatches(&list, &given), 0);
        assert_eq!(card.told()[0], Told::Create(wanted), "{flags:#x}");
    }
}

#[test]
fn exposure_given_and_not() {
    let Some(card) = isolated("exposure_given_and_not", &[]) else { return };
    let (list, without) = (WaitingList::new(), Given::new());
    let with = Given { exposure: texture(41, 0), ..without };
    let plain = evaluated(&without);
    let textured = UpscalerEvalDesc { exposure: Some(image(with.exposure)), ..plain };
    let by_texture = UpscalerCreateDesc { auto_exposure: false, ..created() };

    let mut made = Made::titles();
    assert_eq!(made.dispatches(&list, &with), 0);
    assert_eq!(card.told(), [Told::Create(created()), Told::Evaluate(1, UpscalerEvalDesc { reset: true, ..textured })], "the texture goes in beside the context's auto exposure");
    assert_eq!(made.dispatches(&list, &without), 0);
    assert_eq!(card.told(), [Told::Evaluate(1, plain)]);

    let mut made = Made::new(TITLES & !AUTO, [1280, 720], [2560, 1440]);
    assert_eq!(made.dispatches(&list, &with), 0);
    assert_eq!(card.told(), [Told::Create(by_texture), Told::Evaluate(2, UpscalerEvalDesc { reset: true, ..textured })]);
    assert_eq!(made.dispatches(&list, &without), 0);
    assert_eq!(card.told(), [Told::Create(created()), Told::Evaluate(3, UpscalerEvalDesc { reset: true, ..plain })], "a feature with auto exposure");
    assert_eq!(made.dispatches(&list, &with), 0);
    assert_eq!(card.told(), [Told::Evaluate(3, textured)], "which serves the texture too");
}

#[test]
fn sizes_and_the_feature_made_for_them() {
    let Some(card) = isolated("sizes_and_the_feature_made_for_them", &[]) else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), Made::titles());
    let plain = evaluated(&given);
    let anew = UpscalerEvalDesc { reset: true, ..plain };
    assert_eq!(made.dispatches(&list, &given), 0);
    card.told();

    assert_eq!(made.dispatches(&list, &Given { render: [960, 540], ..given }), 0);
    assert_eq!(card.told(), [Told::Evaluate(1, UpscalerEvalDesc { render_size: [960, 540], ..plain })], "fewer pixels: the same feature");
    assert_eq!(made.dispatches(&list, &Given { render: [1920, 540], ..given }), 0);
    let wide = UpscalerCreateDesc { render_width: 1920, render_height: 720, ..created() };
    assert_eq!(card.told(), [Told::Create(wide), Told::Evaluate(2, UpscalerEvalDesc { render_size: [1920, 540], ..anew })]);
    assert_eq!(made.dispatches(&list, &Given { upscale: [3840, 2160], ..given }), 0);
    let larger = UpscalerCreateDesc { output_width: 3840, output_height: 2160, ..created() };
    assert_eq!(card.told(), [Told::Create(larger), Told::Evaluate(3, anew)]);
    assert_eq!(made.dispatches(&list, &Given { upscale: [0, 0], ..given }), 0);
    let nothing = UpscalerCreateDesc { output_width: 0, output_height: 0, ..created() };
    assert_eq!(card.told(), [Told::Create(nothing), Told::Evaluate(4, anew)], "0x0 is not the context's maximum for DLSS");
}

#[test]
fn a_feature_that_cannot_be_made_is_asked_for_once() {
    let Some(card) = isolated("a_feature_that_cannot_be_made_is_asked_for_once", &[]) else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), Made::titles());
    card.refuses(true, false);
    assert_eq!(made.dispatches(&list, &given), 1);
    assert_eq!(card.told(), [Told::Create(created())]);
    card.refuses(false, false);
    assert_eq!(made.dispatches(&list, &given), 1);
    assert_eq!(card.told(), []);
    assert_eq!(made.dispatches(&list, &Given { upscale: [3840, 2160], ..given }), 0);
    assert_eq!(card.told()[0], Told::Create(UpscalerCreateDesc { output_width: 3840, output_height: 2160, ..created() }));
}

#[test]
fn masks_change_nothing_whatever_they_are() {
    let Some(card) = isolated("masks_change_nothing_whatever_they_are", &[]) else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), Made::titles());
    let plain = evaluated(&given);
    assert_eq!(made.dispatches(&list, &given), 0);
    card.told();
    card.commands();
    assert_eq!(made.dispatches(&list, &given), 0);
    assert_eq!(card.told(), [Told::Evaluate(1, plain)]);
    let commands = card.commands();
    for (reactive, transparency) in [(texture(61, 1), texture(61, 1)), (buffer(), std::ptr::null()), (std::ptr::null(), buffer()), (buffer(), buffer())] {
        assert_eq!(made.dispatches(&list, &Given { reactive, transparency, ..given }), 0);
        assert_eq!(card.told(), [Told::Evaluate(1, plain)]);
        assert_eq!(card.commands(), commands, "nor is a mask of the title's touched");
    }
}

#[test]
fn sharpening_behind_it() {
    let Some(card) = isolated("sharpening_behind_it", &[]) else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), Made::titles());
    let evaluate = Told::Evaluate(1, evaluated(&given));
    assert_eq!(made.dispatches(&list, &given), 0);
    card.told();
    crate::sharpen::ask(0.5);
    assert_eq!(made.dispatches(&list, &given), 0);
    let rest = |first: [f32; 12]| {
        let mut words = [0u32; 28];
        words[..12].copy_from_slice(&first.map(f32::to_bits));
        words[12..18].copy_from_slice(&[1.0f32, 1.0, 0.015625, 0.015625, 0.015625, 0.015625].map(f32::to_bits));
        (words[20], words[21], words[24], words[25]) = (64, 64, 64, 64);
        words
    };
    let hdr = rest([2.201_171_9, 0.031_25, 1.5, 0.285_714_3, 1.0, 0.003_921_569, 0.3, 5.000_000_5, 0.4, 1.800_000_1, 0.1, 0.5]);
    let sharpen = Told::Sharpen { output: image(given.output), format: DxgiFormat(10), words: hdr, size: [64, 64], hdr: true };
    assert_eq!(card.told(), [evaluate, sharpen], "the picture's own size, behind DLSS");

    let mut made = Made::new(TITLES & !HDR, [1280, 720], [2560, 1440]);
    assert_eq!(made.dispatches(&list, &given), 0);
    let sdr = rest([2.201_171_9, 0.0625, 2.0, 0.125, 1.0, 0.003_921_569, 0.45, 2.222_222_3, 0.4, 1.2, 0.14, 0.36]);
    let sharpen = Told::Sharpen { output: image(given.output), format: DxgiFormat(10), words: sdr, size: [64, 64], hdr: false };
    assert_eq!(card.told()[2..], [sharpen]);

    card.refuses(false, true);
    assert_eq!(made.dispatches(&list, &given), 1);
    assert_eq!(card.told().len(), 1, "nothing is sharpened that DLSS did not write");
}

#[test]
fn the_switch_turns_dlss_jitter_and_frame_generation_keeps_the_titles() {
    let name = "the_switch_turns_dlss_jitter_and_frame_generation_keeps_the_titles";
    let Some(card) = isolated(name, &[("VSV_DLSS_JITTER", "negate")]) else { return };
    let (list, given, mut made) = (WaitingList::new(), Given::new(), Made::titles());
    crate::dlssfg::generates_for_test();
    assert_eq!(made.dispatches(&list, &given), 0);
    assert_eq!(card.told()[1], Told::Evaluate(1, UpscalerEvalDesc { jitter: [-0.25, 0.125], reset: true, ..evaluated(&given) }));

    // As the host does with a list the card has.
    let frame = crate::titlecopy::Frame::for_test(1);
    crate::list::with_state(list.this(), |host, _| {
        host.framegen.given(frame);
        crate::dlssfg::sent(&host.framegen);
    });
    let ([depth, vectors], jitter) = crate::dlssfg::taken_for_test(frame).expect("the frame's inputs");
    assert_eq!(jitter, 0.25);
    let copies: Vec<_> = card.commands().into_iter().filter(|c| c.starts_with("copy_image_whole")).collect();
    assert_eq!(copies, [(depth, image(given.depth)), (vectors, image(given.vectors))].map(|pair| format!("copy_image_whole {pair:?}")));
}

#[test]
fn what_frame_generation_is_told() {
    let Some(_) = isolated("what_frame_generation_is_told", &[]) else { return };
    let given = Given { exposure: texture(41, 0), ..Given::new() };
    let words = given.words(std::ptr::null());
    let told = |flags, reset| {
        let crate::dlssfg::Dispatched { depth, vectors, render, upscale, vectors_scale, jitter, reset, planes, fov, depth_inverted, vectors_jittered, vectors_at_output } =
            for_frame_generation(words.as_ptr().cast(), flags, reset);
        assert_eq!((depth, vectors), (given.depth, given.vectors));
        assert_eq!((render, upscale), ([1280, 720], [2560, 1440]));
        assert_eq!((vectors_scale, jitter), ([-1280.0, 720.0], [0.25, -0.125]));
        assert_eq!((planes, fov), ([10_000.0, 0.1], 0.875));
        (reset, depth_inverted, vectors_jittered, vectors_at_output)
    };
    assert_eq!(told(0, false), (false, false, false, false));
    assert_eq!(told(0, true), (true, false, false, false));
    assert_eq!(told(INVERTED, false), (false, true, false, false));
    assert_eq!(told(JITTERED, false), (false, false, true, false));
    assert_eq!(told(0x02, false), (false, false, false, true));
    assert_eq!(told(HDR | INFINITE | AUTO | 0x40, false), (false, false, false, false));
}
