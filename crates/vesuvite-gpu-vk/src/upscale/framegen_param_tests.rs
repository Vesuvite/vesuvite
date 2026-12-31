//! The parameter block of frame generation, set into a mock of NGX's parameter map.

use std::collections::BTreeMap;

use super::*;
use ash::vk::Handle;
use vesuvite_gpu_abi::{DxgiFormat, FrameGenMatrices};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Set {
    F(f32),
    U(u32),
    I(i32),
    P(usize),
}

/// Laid out as NGX's: the vtable first. Slots as in [`PARAM_LAYOUTS`]`[0]`.
#[repr(C)]
struct MockParams {
    ngx: NgxParams,
    set: BTreeMap<String, Set>,
}

unsafe fn store(params: *mut NgxParams, name: *const c_char, value: Set) {
    // SAFETY: every map of these tests points at a `MockParams`, whose first field is its `NgxParams`.
    let (mock, name) = unsafe { (&mut *params.cast::<MockParams>(), CStr::from_ptr(name)) };
    mock.set.insert(name.to_str().unwrap().to_owned(), value);
}
unsafe extern "C" fn set_f32(p: *mut NgxParams, n: *const c_char, v: f32) {
    unsafe { store(p, n, Set::F(v)) };
}
unsafe extern "C" fn set_u32(p: *mut NgxParams, n: *const c_char, v: u32) {
    unsafe { store(p, n, Set::U(v)) };
}
unsafe extern "C" fn set_i32(p: *mut NgxParams, n: *const c_char, v: i32) {
    unsafe { store(p, n, Set::I(v)) };
}
unsafe extern "C" fn set_ptr(p: *mut NgxParams, n: *const c_char, v: *const c_void) {
    unsafe { store(p, n, Set::P(v as usize)) };
}
extern "C" fn other_slot() {
    std::process::abort();
}

fn told(tell: impl FnOnce(&ParamMap)) -> BTreeMap<String, Set> {
    let mut vtable = [other_slot as *const () as usize; 16];
    vtable[1] = set_f32 as *const () as usize;
    vtable[3] = set_u32 as *const () as usize;
    vtable[4] = set_i32 as *const () as usize;
    vtable[7] = set_ptr as *const () as usize;
    let mut mock = Box::new(MockParams { ngx: NgxParams { vtable: vtable.as_ptr() }, set: BTreeMap::new() });
    tell(&ParamMap { params: (&raw mut *mock).cast(), layout: PARAM_LAYOUTS[0] });
    mock.set
}

fn picture(size: [u32; 2], read_write: bool) -> NgxResourceVk {
    NgxResourceVk {
        image_view_info: NgxImageViewInfoVk {
            image_view: vk::ImageView::from_raw(1),
            image: vk::Image::from_raw(2),
            subresource_range: vk::ImageSubresourceRange::default(),
            format: vk::Format::R8G8B8A8_UNORM,
            width: size[0],
            height: size[1],
        },
        res_type: NGX_RESOURCE_VK_TYPE_IMAGEVIEW,
        read_write,
    }
}

const OUTPUT: [u32; 2] = [3840, 2160];

/// The title's pictures are larger than the part a frame fills.
fn pictures(hudless: bool) -> framegen::Pictures {
    framegen::Pictures {
        backbuffer: picture(OUTPUT, false),
        depth: picture([2600, 1500], false),
        motion_vectors: picture([2700, 1600], false),
        output: picture(OUTPUT, true),
        hudless: hudless.then(|| picture(OUTPUT, false)),
    }
}

fn made() -> FrameGenCreateDesc {
    FrameGenCreateDesc {
        width: OUTPUT[0],
        height: OUTPUT[1],
        render_width: 2560,
        render_height: 1440,
        color_format: DxgiFormat::R10G10B10A2_UNORM,
        depth_format: DxgiFormat::D32_FLOAT,
        mv_format: DxgiFormat::R16G16_FLOAT,
        hdr: true,
        depth_inverted: true,
        max_generated: 3,
    }
}

pub(super) fn call() -> FrameGenEvalDesc {
    let image = ImageId::from_parts(1, 1);
    let matrix = |at: f32| std::array::from_fn(|r| std::array::from_fn(|c| at + (r * 4 + c) as f32));
    FrameGenEvalDesc {
        backbuffer: image,
        hudless: None,
        depth: image,
        motion_vectors: image,
        output: image,
        width: OUTPUT[0],
        height: OUTPUT[1],
        render_size: [2560, 1440],
        depth_size: [2560, 1440],
        mv_size: [2400, 1350],
        jitter: [0.25, 0.5],
        mv_scale: [1.0, 1.0],
        mv_jittered: true,
        camera_pos: [1.0, 2.0, 3.0],
        camera_up: [0.0, 0.0, 1.0],
        camera_right: [1.0, 0.0, 0.0],
        camera_fwd: [0.0, 1.0, 0.0],
        camera_near: 0.1,
        camera_far: 1000.0,
        camera_fov: 1.0,
        camera_aspect: 2.4,
        matrices: FrameGenMatrices {
            view_to_clip: matrix(100.0),
            clip_to_view: matrix(200.0),
            clip_to_lens_clip: matrix(300.0),
            clip_to_prev_clip: matrix(400.0),
            prev_clip_to_clip: matrix(500.0),
        },
        generated_index: 2,
        generated_count: 3,
        reset: false,
        frame_index: 7,
    }
}

#[test]
fn framegen_is_made_for_the_output_and_the_render_size() {
    let set = told(|map| framegen::set_create(map, &made()));
    for (name, value) in [
        ("Width", 3840),
        ("Height", 2160),
        ("DLSSG.Width", 3840),
        ("DLSSG.Height", 2160),
        ("DLSSG.RenderWidth", 2560),
        ("DLSSG.RenderHeight", 1440),
        ("DLSSG.InternalWidth", 2560),
        ("DLSSG.InternalHeight", 1440),
        ("DLSSG.BackbufferFormat", vk::Format::A2B10G10R10_UNORM_PACK32.as_raw() as u32),
        ("DLSSG.ColorBuffersHDR", 1),
    ] {
        assert_eq!(set.get(name), Some(&Set::U(value)), "{name}");
    }
}

#[test]
fn framegen_call_names_each_picture_size_and_index_of_its_own() {
    let (made, eval, pictures) = (made(), call(), pictures(true));
    framegen::check(&made, &eval, &pictures).expect("a call that fits");
    let set = told(|map| framegen::set_evaluate(map, &made, &eval, &pictures));
    for (name, value) in [
        ("DLSSG.MultiFrameCount", 3),
        ("DLSSG.MultiFrameIndex", 2),
        ("DLSSG.MVecsSubrectWidth", 2400),
        ("DLSSG.MVecsSubrectHeight", 1350),
        ("DLSSG.DepthSubrectWidth", 2560),
        ("DLSSG.DepthSubrectHeight", 1440),
        ("DLSSG.InputBackbufferSubrectWidth", 3840),
        ("DLSSG.OutputInterpolatedSubrectHeight", 2160),
        ("DLSSG.HUDLessSubrectWidth", 3840),
        ("DLSSG.MvecJittered", 1),
        ("DLSSG.DepthInverted", 1),
        ("DLSSG.ColorBuffersHDR", 1),
        ("DLSSG.Reset", 0),
    ] {
        assert_eq!(set.get(name), Some(&Set::U(value)), "{name}");
    }
    let hudless = pictures.hudless.as_ref().unwrap();
    for (name, at) in [
        ("DLSSG.Backbuffer", &pictures.backbuffer),
        ("DLSSG.Depth", &pictures.depth),
        ("DLSSG.MVecs", &pictures.motion_vectors),
        ("DLSSG.OutputInterpolated", &pictures.output),
        ("DLSSG.HUDLess", hudless),
    ] {
        assert_eq!(set.get(name), Some(&Set::P(std::ptr::from_ref(at) as usize)), "{name}");
    }
    let m = &eval.matrices;
    for (name, at) in [
        ("DLSSG.CameraViewToClip", &m.view_to_clip),
        ("DLSSG.ClipToCameraView", &m.clip_to_view),
        ("DLSSG.ClipToLensClip", &m.clip_to_lens_clip),
        ("DLSSG.ClipToPrevClip", &m.clip_to_prev_clip),
        ("DLSSG.PrevClipToClip", &m.prev_clip_to_clip),
    ] {
        assert_eq!(set.get(name), Some(&Set::P(at.as_ptr() as usize)), "{name}");
    }
}

#[test]
fn framegen_jitter_is_scaled_once_by_the_render_size() {
    let set = told(|map| framegen::set_evaluate(map, &made(), &call(), &pictures(false)));
    assert_eq!(set.get("DLSSG.JitterOffsetX"), Some(&Set::F(2.0 * 0.25 / 2560.0)));
    assert_eq!(set.get("DLSSG.JitterOffsetY"), Some(&Set::F(-2.0 * 0.5 / 1440.0)));
}

#[test]
fn framegen_is_told_the_cameras_aspect_and_not_the_pictures() {
    let set = told(|map| framegen::set_evaluate(map, &made(), &call(), &pictures(false)));
    assert_eq!(set.get("DLSSG.CameraAspectRatio"), Some(&Set::F(2.4)));
}

#[test]
fn framegen_without_a_hudless_picture_takes_back_the_last_one() {
    let set = told(|map| {
        framegen::set_evaluate(map, &made(), &call(), &pictures(true));
        framegen::set_evaluate(map, &made(), &call(), &pictures(false));
    });
    assert_eq!(set.get("DLSSG.HUDLess"), Some(&Set::P(0)));
    assert_eq!(set.get("DLSSG.HUDLessSubrectWidth"), Some(&Set::U(0)));
}

#[test]
fn framegen_refuses_a_call_that_does_not_fit_its_feature_or_pictures() {
    let refused = |change: fn(&mut FrameGenEvalDesc)| {
        let mut eval = call();
        change(&mut eval);
        matches!(framegen::check(&made(), &eval, &pictures(false)), Err(BackendError::InvalidArgument(_)))
    };
    assert!(!refused(|_| ()));
    assert!(refused(|e| e.generated_index = 0));
    assert!(refused(|e| e.generated_index = 4));
    assert!(refused(|e| (e.generated_index, e.generated_count) = (4, 4)));
    assert!(refused(|e| e.width = 1920));
    assert!(refused(|e| e.depth_size = OUTPUT));
    assert!(refused(|e| e.mv_size = OUTPUT));
    assert!(refused(|e| e.mv_size = [0, 0]));
    let small = framegen::Pictures { hudless: Some(picture([1920, 1080], false)), ..pictures(false) };
    assert!(framegen::check(&made(), &call(), &small).is_err());
}
