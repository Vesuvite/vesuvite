use super::*;

use ash::vk;
use vesuvite_gpu_vk::device::parse_desc_buffer_env;

fn device_has_descriptor_buffer() -> bool {
    let inst = VkInstance::new(&[]).expect("VkInstance::new failed");
    let exts = unsafe { inst.instance.enumerate_device_extension_properties(inst.physical_device) }
        .expect("enumerate_device_extension_properties failed");
    let listed = exts
        .iter()
        .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == vk::EXT_DESCRIPTOR_BUFFER_NAME));
    if !listed {
        return false;
    }
    let mut db = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
    {
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut db);
        unsafe { inst.instance.get_physical_device_features2(inst.physical_device, &mut f2) };
    }
    db.descriptor_buffer == vk::TRUE
}

#[test]
fn vk_descbuf_mode_matches_env() {
    let want = parse_desc_buffer_env(std::env::var("VSV_VK_DESC_BUFFER").ok().as_deref());
    let available = device_has_descriptor_buffer();
    let backend = shared_backend();
    let effective = backend.capabilities().supports_descriptor_buffer;
    assert_eq!(
        effective,
        want && available,
        "effective descriptor-buffer mode (want={want}, device available={available})"
    );
}
