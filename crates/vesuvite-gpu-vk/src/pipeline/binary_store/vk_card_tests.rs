//! On the device: binaries repacked without their dictionary hold what the driver wrote, and it makes a pipeline of them.

use super::*;
use crate::device_gate::{nothing_to_check, require_device, skip};
use crate::instance::VkInstance;

const CODE: &[u8] = include_bytes!("../../shaders/detile.comp.spv");

/// Now and then the driver gives an uncompressed binary, for what reason we do not know: a new pipeline is asked for its binary so often.
const TRIES: u32 = 4;

#[test]
fn repacked_binaries_hold_the_drivers_content_and_restore() {
    let Some(device) = require_device(VkInstance::new(&[]).and_then(|instance| VkDevice::new(instance, &[]))) else { return };
    let Some(pb) = device.pipeline_binary.as_ref() else { return skip("the device has no pipeline binaries") };
    let raw = &device.raw;
    let words = ash::util::read_spv(&mut std::io::Cursor::new(CODE)).expect("spv");
    let push = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 128 }];
    // SAFETY: every handle is made on this device, used by this thread and destroyed below, before the device.
    unsafe {
        let module = raw.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).expect("module");
        let layout = raw
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None)
            .expect("layout");
        let (mut tries, mut outcome) = (0, None);
        while outcome.is_none() && tries < TRIES {
            tries += 1;
            // A constant the shader does not have: each try is a pipeline of its own to the driver.
            let entry = [vk::SpecializationMapEntry { constant_id: 0xF1F0, offset: 0, size: 4 }];
            let data = tries.to_ne_bytes();
            let special = vk::SpecializationInfo::default().map_entries(&entry).data(&data);
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main").specialization_info(&special);
            let base = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
            let mut flags2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(capture_flags2(base.create_flags()));
            flags2.p_next = base.next_ptr();
            let mut capture = base;
            capture.set_next_ptr(std::ptr::from_ref(&flags2).cast());
            let built = capture.create_one(raw, vk::PipelineCache::null()).expect("compile");
            let stored = {
                let _release = CapturedDataGuard { device: raw.handle(), fns: &pb.fns, pipeline: built };
                capture_binaries(raw.handle(), &pb.fns, built).expect("capture")
            };
            let packed = stored.iter().find(|b| b.data.get(4..8) == Some(&[0x28, 0xb5, 0x2f, 0xfd][..]));
            // No module, as in play: the binary alone can make the pipeline.
            let bare = base.stage(stage.module(vk::ShaderModule::null()));
            outcome = packed.map(|bin| {
                let entry = nvdict::tests::with_dictionary(bin);
                let repacked = nvdict::transcode_for_restore(&entry, &Default::default()).expect("repack").expect("had a dictionary");
                assert_eq!(repacked.len(), 1);
                // Making the pipeline proves little: the driver takes half a frame too, as it reads the code later.
                let unpacked = |b: &CapturedBinary| nvdict::tests::decode_dictless_payload(b, u32::from_le_bytes(b.data[..4].try_into().unwrap()) as usize);
                assert!(unpacked(&repacked[0]) == unpacked(bin), "repacked binaries must hold the driver's own content");
                assert_eq!((repacked[0].key, repacked[0].key_size), (bin.key, bin.key_size));
                create_from_binaries(raw, &pb.fns, &bare, &repacked)
            });
            raw.destroy_pipeline(built, None);
            if let Some(Ok(restored)) = &outcome {
                raw.destroy_pipeline(*restored, None);
            }
        }
        raw.destroy_pipeline_layout(layout, None);
        raw.destroy_shader_module(module, None);
        match outcome {
            Some(made) => assert!(made.is_ok(), "{made:?}"),
            None => nothing_to_check(format_args!("the driver gave an uncompressed binary {tries} times in a row")),
        }
    }
}
