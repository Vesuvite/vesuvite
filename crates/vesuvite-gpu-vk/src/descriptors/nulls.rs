use super::raw::floor_set0_ssbo_range;
use super::*;

pub(super) const NULL_WRITES_MAX: usize = 6;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum NullTlas {
    Absent,
    Accel,
    Buffer,
}

// The one rule for which TLAS null a view element carries: an acceleration structure, element 0's buffer without ray query, or none.
pub(super) fn null_tlas(has_ray_query: bool, has_robustness2: bool, tlas_slots: u32, slot: u32) -> NullTlas {
    if has_ray_query && has_robustness2 && slot < tlas_slots {
        NullTlas::Accel
    } else if !has_ray_query && slot == 0 {
        NullTlas::Buffer
    } else {
        NullTlas::Absent
    }
}

// What a view null points at: VK_EXT_robustness2 nullDescriptor handles, or v1's shared backing on devices without it (v2 is refused there, D-4).
pub(super) enum NullSources {
    Descriptor,
    Backed(NullResources),
}

impl NullSources {
    // `null_descriptor` is `VkDevice::has_robustness2`, set only when nullDescriptor is enabled; then nothing is allocated.
    pub(super) fn create(resources: &ResourceStore, null_descriptor: bool) -> BackendResult<Self> {
        if null_descriptor {
            Ok(Self::Descriptor)
        } else {
            create_null_resources(resources).map(Self::Backed)
        }
    }

    pub(super) fn destroy(&self, resources: &ResourceStore) {
        if let Self::Backed(res) = self {
            resources.destroy_image(res.image_id);
            resources.destroy_buffer(res.buffer_id);
        }
    }

    fn image(&self) -> Set0Src {
        let view = match self {
            Self::Descriptor => vk::ImageView::null(),
            Self::Backed(res) => res.image_view,
        };
        Set0Src::Image {
            view,
            image_id: None,
        }
    }

    pub(super) fn buffer(&self, max_storage_range: u64) -> Set0Src {
        match self {
            Self::Descriptor => Set0Src::Buffer {
                buffer: vk::Buffer::null(),
                offset: 0,
                range: vk::WHOLE_SIZE,
                avail: 0,
                addr: 0,
            },
            Self::Backed(res) => Set0Src::Buffer {
                buffer: res.buffer,
                offset: 0,
                range: floor_set0_ssbo_range(NULL_BUFFER_SIZE, NULL_BUFFER_SIZE, 0, max_storage_range)
                    .expect("maxStorageBufferRange is at least 2^27, so the null buffer keeps whole dwords"),
                avail: NULL_BUFFER_SIZE,
                addr: res.buffer_va,
            },
        }
    }

    fn texel(&self, descbuf: bool) -> Set0Src {
        let (view, addr, range) = match self {
            Self::Descriptor => (vk::BufferView::null(), 0, vk::WHOLE_SIZE),
            Self::Backed(res) => (
                if descbuf { vk::BufferView::null() } else { res.buffer_view },
                res.buffer_va,
                NULL_BUFFER_SIZE,
            ),
        };
        Set0Src::Texel {
            view,
            of: None,
            addr,
            range,
            format: vk::Format::R32_UINT,
        }
    }
}

// Null descriptors of every view binding for one slot; `tlas` is the slot's [`null_tlas`].
pub(super) fn null_view_writes_from(
    sources: &NullSources,
    descbuf: bool,
    max_storage_range: u64,
    tlas: NullTlas,
    slot: u32,
) -> ([Set0Write; NULL_WRITES_MAX], usize) {
    let image = sources.image();
    let buffer = sources.buffer(max_storage_range);
    let texel = sources.texel(descbuf);
    let at = |binding, src| Set0Write {
        binding,
        elem: slot,
        src,
    };
    let mut writes = [at(BIND_SAMPLED_IMAGE, image); NULL_WRITES_MAX];
    writes[1] = at(BIND_STORAGE_IMAGE, image);
    writes[2] = at(BIND_STORAGE_BUFFER, buffer);
    writes[3] = at(BIND_UNIFORM_TEXEL, texel);
    writes[4] = at(BIND_STORAGE_TEXEL, texel);
    let mut len = 5usize;
    match tlas {
        NullTlas::Accel => writes[len] = at(BIND_TLAS, Set0Src::null_accel()),
        NullTlas::Buffer => writes[len] = at(BIND_TLAS, buffer),
        NullTlas::Absent => return (writes, len),
    }
    len += 1;
    (writes, len)
}

impl DescriptorManager {
    /// The nulls that fill every array of a final set of `slots` views, in a descriptor buffer or not.
    pub(super) fn final_null_writes(&self, descbuf: bool, slots: u32) -> ([Set0Write; NULL_WRITES_MAX], usize) {
        let tlas = null_tlas(self.device.has_ray_query, self.device.has_robustness2, slots, 0);
        null_view_writes_from(&self.null_res, descbuf, self.device.max_storage_buffer_range, tlas, 0)
    }
}
