//! The questions about typed buffers and images on a card: what the backend's own writers wrote, asked as the engine asks. Each test is a process of its own, as the set's form is chosen as the device is made. Nothing is submitted.

use vesuvite_gpu_abi::{BarrierLayout, HostBackend as _};

use super::*;
use crate::VulkanBackend;
use crate::device_gate::require_device;
use crate::instance::WindowSurfaceDesc;

const FORM: &str = "VSV_VK_FINAL_SET";
const BUFFERS: &str = "VSV_VK_DESC_BUFFER";
const DONE: &str = "the plain set was asked";
const SLOT: u32 = 400;

/// Runs `case` with a backend that has a plain set, in processes of its own for the test `name`: with descriptor buffers for the rest, and without any, where a typed view comes ready made.
fn with_a_plain_set(name: &str, case: impl FnOnce(&VulkanBackend, DescHeapHandle)) {
    if require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)).is_none() {
        return;
    }
    if std::env::var(FORM).as_deref() != Ok("plain") {
        let test = format!("descriptors::final_set::shows::card_tests::{name}");
        for buffers in ["1", "0"] {
            let out = std::process::Command::new("timeout")
                .args(["-k", "5", "120"])
                .arg(std::env::current_exe().expect("current_exe"))
                .args(["--exact", &test, "--nocapture"])
                .env(FORM, "plain")
                .env(BUFFERS, buffers)
                .output()
                .expect("the process");
            let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            assert!(out.status.success() && said.contains(DONE), "{BUFFERS}={buffers}, {}: {said}", out.status);
        }
        return;
    }
    let backend = VulkanBackend::new(WindowSurfaceDesc::Headless).expect("the start");
    assert!(backend.test_device().plain_final_set, "this device takes no plain set");
    assert!(std::env::var(BUFFERS).as_deref() != Ok("0") || !backend.test_device().uses_descriptor_buffer());
    let set = backend.create_final_set(vesuvite_gpu_abi::FINAL_VIEW_SLOTS).expect("the final set");
    case(&backend, set.heap);
    println!("{DONE}");
}

#[test]
fn typed_buffers_are_asked_of_a_plain_set() {
    with_a_plain_set("typed_buffers_are_asked_of_a_plain_set", |backend, heap| {
        let make = || backend.create_buffer(MemoryKind::Card, MemoryPool::Bind, 4096, true, false).expect("a buffer");
        let buffer = make();
        let base = backend.buffer_gpu_address(buffer);
        // Bytes of an element, the format, and its 16-bit twin or itself.
        for (element, format, twin) in [(8u64, 10, 12), (4, 34, 36), (2, 54, 57), (4, 42, 42), (16, 2, 2), (1, 61, 61)] {
            let (at, len) = (base + 16 * element, 20 * element);
            for written in [false, true] {
                for (slot, format) in [(SLOT, format), (SLOT + 1, twin)] {
                    let format = DxgiFormat(format);
                    let said = if written {
                        backend.write_uav_buffer_checked(heap, slot, buffer, &BufferUavDesc { format, first_element: 16, num_elements: 20, ..Default::default() })
                    } else {
                        backend.write_srv_buffer_checked(heap, slot, buffer, &BufferSrvDesc { format, first_element: 16, num_elements: 20, ..Default::default() })
                    };
                    assert_eq!(said, ViewWrite::Written, "{format:?}");
                }
                let is = |slot, at, len, format| backend.final_typed_is(slot, at, len, DxgiFormat(format), written);
                assert_eq!([is(SLOT, at, len, format), is(SLOT + 1, at, len, twin)], [Some(true); 2], "{format} and {twin}, written {written}");
                assert_eq!(is(SLOT, at, len, twin), Some(format == twin), "the twin's format is not the view's");
                assert_eq!([is(SLOT, at + element, len, format), is(SLOT, at, len - element, format), is(SLOT + 2, at, len, format)], [Some(false); 3]);
                assert_eq!(backend.final_typed_is(SLOT, at, len, DxgiFormat(format), !written), Some(false));
                assert_eq!(backend.final_buffer_is(SLOT, at, len), Some(false), "not a storage buffer alone");
                backend.clear_final_slots(&[SLOT, SLOT + 1]);
                assert_eq!([is(SLOT, at, len, format), is(SLOT + 1, at, len, twin)], [Some(false); 2], "null");
            }
        }
        // Two bytes have no storage buffer beside them.
        let two = BufferSrvDesc { format: DxgiFormat(57), first_element: 16, num_elements: 1, ..Default::default() };
        assert_eq!(backend.write_srv_buffer_checked(heap, SLOT, buffer, &two), ViewWrite::Written);
        assert_eq!([57, 54].map(|format| backend.final_typed_is(SLOT, base + 32, 2, DxgiFormat(format), false)), [Some(true), Some(false)]);
        let desc = BufferSrvDesc { format: DxgiFormat(42), num_elements: 16, ..Default::default() };
        let is = |at| backend.final_typed_is(SLOT, at, 64, DxgiFormat(42), false);
        assert_eq!(backend.write_srv_buffer_checked(heap, SLOT, buffer, &desc), ViewWrite::Written);
        assert_eq!(is(base), Some(true));
        backend.destroy_buffer(buffer);
        assert_eq!(is(base), Some(false), "the buffer ended");
        backend.clear_final_slots(&[SLOT]);
        assert_eq!(backend.final_typed_is(0, base, 64, DxgiFormat(42), false), Some(false), "a slot that stays null");
    });
}

#[test]
fn images_are_asked_of_a_plain_set() {
    with_a_plain_set("images_are_asked_of_a_plain_set", |backend, heap| {
        // A texture may be written; D3D12's flag for it.
        let desc = ResourceDesc {
            dimension: 3,
            width: 64,
            height: 64,
            depth_or_array_size: 12,
            mip_levels: 4,
            format: DxgiFormat::R8G8B8A8_UNORM,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            flags: 0x4,
            ..Default::default()
        };
        let make = || backend.create_image(MemoryPool::Textures, &desc, BarrierLayout::UNDEFINED.0, &[], None).expect("an image");
        let (image, other) = (make(), make());
        let format = DxgiFormat::R8G8B8A8_UNORM;
        let read = ImageSrvDesc { format, dimension: 5, mip_levels: 2, most_detailed_mip: 1, first_array_slice: 2, array_size: 3, ..Default::default() };
        let reads = |image, view: ImageSrvDesc| backend.final_image_is(SLOT, image, FinalImage::Read(&view));
        for view in [read, ImageSrvDesc { mip_levels: u32::MAX, array_size: u32::MAX, ..read }, ImageSrvDesc { dimension: 9, first_array_slice: 6, array_size: 1, ..read }, ImageSrvDesc { format: DxgiFormat::UNKNOWN, ..read }] {
            assert_eq!(backend.write_srv_image_checked(heap, SLOT, image, &view), ViewWrite::Written);
            assert_eq!([reads(image, view), reads(other, view)], [Some(true), Some(false)], "{view:?}");
            for wrong in [ImageSrvDesc { most_detailed_mip: 0, ..view }, ImageSrvDesc { mip_levels: 1, ..view }, ImageSrvDesc { first_array_slice: 1, ..view }, ImageSrvDesc { dimension: 4, ..view }] {
                assert_eq!(reads(image, wrong), Some(false), "{view:?} is not {wrong:?}");
            }
        }
        let write = ImageUavDesc { format, dimension: 5, mip_slice: 2, first_array_slice: 4, array_size: 2, ..Default::default() };
        let writes = |image, view: ImageUavDesc| backend.final_image_is(SLOT, image, FinalImage::Written(&view));
        assert_eq!(writes(image, write), Some(false), "it shows a view to read");
        assert_eq!(backend.write_uav_image_checked(heap, SLOT, image, &write), ViewWrite::Written);
        assert_eq!([writes(image, write), writes(other, write), reads(image, read)], [Some(true), Some(false), Some(false)]);
        for wrong in [ImageUavDesc { mip_slice: 1, ..write }, ImageUavDesc { first_array_slice: 3, ..write }, ImageUavDesc { array_size: 1, ..write }, ImageUavDesc { format: DxgiFormat(42), ..write }] {
            assert_eq!(writes(image, wrong), Some(false), "{wrong:?}");
        }
        backend.clear_final_slots(&[SLOT]);
        assert_eq!(writes(image, write), Some(false), "null");
        assert_eq!(backend.write_uav_image_checked(heap, SLOT, image, &write), ViewWrite::Written);
        backend.destroy_image(image);
        assert_eq!(writes(image, write), Some(false), "the image ended");
        backend.clear_final_slots(&[SLOT]);
        backend.destroy_image(other);
    });
}
