use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use vesuvite_gpu_abi::{BufferId, ImportedRange};

use super::*;
use crate::resource::ResourceStore;

const MIN_IMPORT_ALIGN: u64 = 4096;

/// Memory of the PC's named by its address.
pub(super) const HOST_POINTER: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;

/// Host imports made and not released, by their store's address, with their length: the caller releases one only once nothing may read it (vesuvite-gpu `titleslab`'s ticket), and only once.
static LIVE: Mutex<Option<HashMap<(usize, BufferId), u64>>> = Mutex::new(None);

fn note_import(store: usize, buffer: BufferId, len: u64) {
    LIVE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert((store, buffer), len);
}

/// The length of `buffer` if it was a live import of `store`, which it is no more.
fn forget_import(store: usize, buffer: BufferId) -> Option<u64> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|live| live.remove(&(store, buffer)))
}

fn zero_copy_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("VSV_ZERO_COPY").is_ok_and(|v| {
            let v = v.trim();
            v == "0" || v.eq_ignore_ascii_case("off")
        })
    })
}

fn unsupported(msg: impl Into<String>) -> BackendError {
    BackendError::Unsupported(msg.into())
}

pub(super) fn validate_import_range(ptr: *mut u8, len: u64, device_align: u64) -> BackendResult<()> {
    let align = device_align.max(MIN_IMPORT_ALIGN);
    if ptr.is_null() {
        return Err(unsupported("host import: null pointer"));
    }
    if len == 0 {
        return Err(unsupported("host import: zero length"));
    }
    if !align.is_power_of_two() {
        return Err(unsupported(format!(
            "host import: alignment {align} is not a power of two"
        )));
    }
    if (ptr as u64) % align != 0 {
        return Err(unsupported(format!(
            "host import: pointer {ptr:p} not aligned to {align}"
        )));
    }
    if len % align != 0 {
        return Err(unsupported(format!(
            "host import: length {len} not a multiple of {align}"
        )));
    }
    Ok(())
}

fn find_import_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
) -> Option<u32> {
    let required = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let count = (mem_props.memory_type_count as usize).min(mem_props.memory_types.len());
    (0..count as u32).find(|&i| {
        type_bits & (1u32 << i) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(required)
    })
}

/// A memory type the CPU sees at once that takes both the pointer and the buffer.
pub(super) fn shared_memory_type(mem_props: &vk::PhysicalDeviceMemoryProperties, pointer_types: u32, buffer_types: u32) -> BackendResult<u32> {
    find_import_memory_type(mem_props, pointer_types & buffer_types)
        .ok_or_else(|| unsupported(format!("host import: no HOST_VISIBLE|HOST_COHERENT type (host 0x{pointer_types:x}, buffer 0x{buffer_types:x})")))
}

/// Whether buffers may lie over imported RAM that other buffers may use too, by what the driver says of it.
fn import_features_ok(features: vk::ExternalMemoryFeatureFlags) -> BackendResult<()> {
    if !features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE) {
        return Err(unsupported("host import: the driver imports no RAM for such a buffer"));
    }
    if features.contains(vk::ExternalMemoryFeatureFlags::DEDICATED_ONLY) {
        return Err(unsupported("host import: the driver imports RAM only as memory dedicated to one buffer"));
    }
    Ok(())
}

/// Asks the driver whether a buffer of `flags` and `usage` may lie over imported RAM.
pub(super) fn importable_or_why(dev: &VkDevice, flags: vk::BufferCreateFlags, usage: vk::BufferUsageFlags) -> BackendResult<()> {
    let info = vk::PhysicalDeviceExternalBufferInfo::default().flags(flags).usage(usage).handle_type(HOST_POINTER);
    let mut props = vk::ExternalBufferProperties::default();
    unsafe { dev.instance.instance.get_physical_device_external_buffer_properties(dev.instance.physical_device, &info, &mut props) };
    import_features_ok(props.external_memory_properties.external_memory_features)
}

impl MemoryManager {
    /// The memory types the driver takes the RAM at `ptr` as.
    pub(super) fn host_pointer_types(&self, ptr: *mut u8) -> BackendResult<u32> {
        let Some(ext) = self.device.ext_external_memory_host.as_ref() else {
            return Err(unsupported("VK_EXT_external_memory_host import"));
        };
        let mut props = vk::MemoryHostPointerPropertiesEXT::default();
        let result = unsafe { (ext.fp().get_memory_host_pointer_properties_ext)(ext.device(), HOST_POINTER, ptr.cast_const().cast(), &mut props) };
        result.result().map_err(|e| unsupported(format!("vkGetMemoryHostPointerPropertiesEXT: {e:?}")))?;
        Ok(props.memory_type_bits)
    }

    pub fn import_host(
        &self,
        resources: &ResourceStore,
        ptr: *mut u8,
        len: u64,
    ) -> BackendResult<ImportedRange> {
        static LOGGED_UNSUPPORTED: OnceLock<()> = OnceLock::new();
        let dev = &self.device;
        match dev.ext_external_memory_host.as_ref() {
            Some(_) if dev.has_external_memory_host && zero_copy_enabled() => {}
            _ => {
                LOGGED_UNSUPPORTED.get_or_init(|| {
                    tracing::info!(
                        device_ext = dev.has_external_memory_host,
                        env_enabled = zero_copy_enabled(),
                        "host-pointer import unavailable"
                    );
                });
                return Err(unsupported("VK_EXT_external_memory_host import"));
            }
        }
        validate_import_range(ptr, len, dev.min_imported_host_pointer_alignment)?;

        let raw = &dev.raw;
        let handle_type = HOST_POINTER;
        let sharing_families = dev.buffer_sharing_families();
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER;
        if dev.caps.raytracing_tier > 0 {
            usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        }
        let mut buffer_info = vk::BufferCreateInfo::default()
            .size(len)
            .usage(usage)
            .push_next(&mut external);
        buffer_info = match sharing_families {
            Some(ref families) => buffer_info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families),
            None => buffer_info.sharing_mode(vk::SharingMode::EXCLUSIVE),
        };
        let buffer = unsafe { raw.create_buffer(&buffer_info, None) }
            .map_err(|e| vk_err(e, "vkCreateBuffer(host import)"))?;
        let destroy_buffer = || unsafe { raw.destroy_buffer(buffer, None) };

        let pointer_types = self.host_pointer_types(ptr).inspect_err(|_| destroy_buffer())?;
        let req = unsafe { raw.get_buffer_memory_requirements(buffer) };
        if req.size > len {
            destroy_buffer();
            return Err(unsupported(format!(
                "host import: buffer requires {} bytes, range is {len}",
                req.size
            )));
        }
        let memory_type = shared_memory_type(&self.mem_props, pointer_types, req.memory_type_bits).inspect_err(|_| destroy_buffer())?;

        let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(handle_type)
            .host_pointer(ptr.cast());
        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(len)
            .memory_type_index(memory_type)
            .push_next(&mut import_info)
            .push_next(&mut flags_info);
        let class = AddressClass::of(self.way(), MemoryPool::Copies, true);
        let allocate = || self.device.allocate_memory(&alloc_info, "imported title memory");
        // SAFETY: just made, and nothing uses it.
        let give_back = |memory| unsafe { self.device.free_memory(memory) };
        let memory = match address_class::in_class(class, len, "vkAllocateMemory(host import)", allocate, give_back) {
            Ok(m) => m,
            Err(e) => {
                destroy_buffer();
                return Err(e);
            }
        };
        if let Err(e) = unsafe { raw.bind_buffer_memory(buffer, memory, 0) } {
            destroy_buffer();
            unsafe { self.device.free_memory(memory) };
            return Err(vk_err(e, "vkBindBufferMemory(host import)"));
        }

        let gpu_va = unsafe {
            raw.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        if let Err(e) = address_class::really_in_class(class, len, "host import", || Ok(gpu_va)) {
            destroy_buffer();
            unsafe { self.device.free_memory(memory) };
            return Err(e);
        }
        self.record_alloc(MemoryKind::Shared, MemoryPool::Copies, len);
        let token = AllocToken {
            memory,
            offset: 0,
            size: len,
            mapped: None,
            slab_id: None,
            dedicated: false,
            pool: MemoryPool::Copies,
            kind: MemoryKind::Shared,
        };
        let id = resources.register_imported_buffer(buffer, token, gpu_va, ptr, len);
        note_import(std::ptr::from_ref(resources) as usize, id, len);
        self.note_import(len);
        Ok(ImportedRange {
            buffer: id,
            gpu_va,
            len,
        })
    }

    /// Releases a live host import; one released already or never imported is refused, said once.
    pub fn release_import(&self, resources: &ResourceStore, buffer: BufferId) {
        let Some(len) = forget_import(std::ptr::from_ref(resources) as usize, buffer) else {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::error!(?buffer, "host import: release of a buffer that is no live import refused"));
            return;
        };
        self.note_import_released(len);
        resources.destroy_imported_buffer(buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ptr_at(addr: usize) -> *mut u8 {
        addr as *mut u8
    }

    #[test]
    fn rejects_null_and_zero_len() {
        assert!(validate_import_range(std::ptr::null_mut(), 4096, 4096).is_err());
        assert!(validate_import_range(ptr_at(0x10000), 0, 4096).is_err());
    }

    #[test]
    fn rejects_unaligned_ptr_and_len() {
        assert!(validate_import_range(ptr_at(0x10010), 4096, 4096).is_err());
        assert!(validate_import_range(ptr_at(0x10000), 4097, 4096).is_err());
    }

    #[test]
    fn device_alignment_raises_floor_and_must_be_power_of_two() {
        assert!(validate_import_range(ptr_at(0x10000), 4096, 65536).is_err());
        assert!(validate_import_range(ptr_at(0x10000), 65536, 65536).is_ok());
        assert!(validate_import_range(ptr_at(0x10000), 4096, 5000).is_err());
        assert!(validate_import_range(ptr_at(0x10000), 8192, 0).is_ok());
    }

    #[test]
    fn an_import_is_released_once_and_only_by_its_store() {
        let (store, other) = (0x5eed_0000usize, 0x5eed_1000usize);
        let buffer = BufferId::from_parts(0x1e, 1);
        assert_eq!(forget_import(store, buffer), None, "never imported");
        note_import(store, buffer, 8192);
        assert_eq!(forget_import(other, buffer), None, "another store's");
        assert_eq!(forget_import(store, buffer), Some(8192));
        assert_eq!(forget_import(store, buffer), None, "released already");
    }

    #[test]
    fn memory_type_requires_visible_and_coherent() {
        use vk::MemoryPropertyFlags as F;
        let mut props = vk::PhysicalDeviceMemoryProperties::default();
        props.memory_type_count = 3;
        props.memory_types[0].property_flags = F::DEVICE_LOCAL;
        props.memory_types[1].property_flags = F::HOST_VISIBLE;
        props.memory_types[2].property_flags = F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED;
        assert_eq!(find_import_memory_type(&props, 0b111), Some(2));
        assert_eq!(find_import_memory_type(&props, 0b011), None);
        assert_eq!(find_import_memory_type(&props, 0), None);
        assert_eq!(shared_memory_type(&props, 0b110, 0b101).ok(), Some(2));
        assert!(shared_memory_type(&props, 0b111, 0b011).is_err(), "the buffer does not take the only type that would do");
        assert!(shared_memory_type(&props, 0b011, 0b111).is_err(), "the pointer does not");
    }

    #[test]
    fn ram_is_imported_only_where_the_driver_says_so_and_not_for_one_buffer_alone() {
        use vk::ExternalMemoryFeatureFlags as F;
        assert!(import_features_ok(F::IMPORTABLE).is_ok());
        assert!(import_features_ok(F::IMPORTABLE | F::EXPORTABLE).is_ok());
        assert!(import_features_ok(F::empty()).is_err());
        assert!(import_features_ok(F::EXPORTABLE).is_err());
        assert!(import_features_ok(F::IMPORTABLE | F::DEDICATED_ONLY).is_err());
    }
}
