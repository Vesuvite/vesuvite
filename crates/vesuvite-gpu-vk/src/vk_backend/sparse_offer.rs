//! What the driver can hold of sparse buffers, for the title's alias pool.

use ash::vk;
use vesuvite_gpu_abi::QueueKind;

use crate::device::VkDevice;

/// What the driver says of sparse buffers.
#[derive(Clone, Copy, Debug)]
pub(super) struct SparseOffer {
    /// Of any buffer, in bytes; 0 where the driver names none.
    largest_buffer: u64,
    /// Card addresses for all sparse resources together, in bytes.
    addresses: u64,
    buffers: bool,
    aliased: bool,
    /// What has no memory reads 0.
    zeros: bool,
    graphics_queue_binds: bool,
}

impl SparseOffer {
    pub(super) fn of(device: &VkDevice) -> Self {
        let (instance, card) = (&device.instance.instance, device.instance.physical_device);
        let mut sizes = vk::PhysicalDeviceMaintenance4Properties::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut sizes);
        // SAFETY: the instance's own device.
        unsafe { instance.get_physical_device_properties2(card, &mut props) };
        let props = props.properties;
        // SAFETY: as above.
        let families = unsafe { instance.get_physical_device_queue_family_properties(card) };
        let graphics = families.get(device.queue(QueueKind::Graphics).family as usize);
        Self {
            largest_buffer: sizes.max_buffer_size,
            addresses: props.limits.sparse_address_space_size,
            buffers: device.has_sparse_buffer,
            aliased: device.caps.tiled_resources_tier >= 2,
            zeros: props.sparse_properties.residency_non_resident_strict == vk::TRUE,
            graphics_queue_binds: graphics.is_some_and(|f| f.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)),
        }
    }

    /// `HostBackend::holds_reserved`.
    pub(super) fn holds(self, size: u64, count: u32) -> Result<(), String> {
        let all = size.saturating_mul(u64::from(count));
        let lacks = [
            (!self.buffers).then(|| "the driver has no sparse buffers".to_owned()),
            (self.largest_buffer == 0).then(|| "the driver does not name its largest buffer".to_owned()),
            (self.largest_buffer != 0 && self.largest_buffer < size).then(|| format!("the driver's largest buffer is {}", gib(self.largest_buffer))),
            (self.addresses < all).then(|| format!("the driver has {} of addresses for sparse buffers", gib(self.addresses))),
            (self.buffers && !self.aliased).then(|| "the driver's sparse buffers cannot share memory".to_owned()),
            (!self.zeros).then(|| "the driver does not promise zeros where a sparse buffer has no memory".to_owned()),
            (!self.graphics_queue_binds).then(|| "the driver's graphics queue binds no sparse memory".to_owned()),
        ];
        let lacks: Vec<String> = lacks.into_iter().flatten().collect();
        if lacks.is_empty() { Ok(()) } else { Err(lacks.join(", and ")) }
    }
}

/// `bytes` in GiB, to a tenth: `4 GiB` of RADV's 0xfffffffc.
fn gib(bytes: u64) -> String {
    let text = format!("{:.1}", bytes as f64 / (1u64 << 30) as f64);
    format!("{} GiB", text.strip_suffix(".0").unwrap_or(&text))
}

#[cfg(test)]
mod tests {
    use super::SparseOffer;

    const GIB: u64 = 1 << 30;

    /// The 4090's own numbers (boot probe, 30 Dec 2026).
    const RTX_4090: SparseOffer = SparseOffer { largest_buffer: 0x100_0000_0000, addresses: 1024 * GIB, buffers: true, aliased: true, zeros: true, graphics_queue_binds: true };
    /// RADV's on the AMD chip of the same PC, Mesa 26.3.3.
    const RADV: SparseOffer = SparseOffer { largest_buffer: 0xffff_fffc, addresses: 131_072 * GIB, ..RTX_4090 };

    fn pool(offer: SparseOffer) -> Result<(), String> {
        offer.holds(12 * GIB, 3)
    }

    #[test]
    fn the_4090_holds_the_pool_and_radv_names_its_largest_buffer() {
        assert_eq!(pool(RTX_4090), Ok(()));
        assert_eq!(pool(RADV), Err("the driver's largest buffer is 4 GiB".into()));
        assert_eq!(RADV.holds(4 * GIB - 4, 3), Ok(()), "a pool of its size it would hold");
    }

    #[test]
    fn each_lack_by_itself_is_a_no_with_its_own_reason() {
        let lacks = [
            (SparseOffer { largest_buffer: 12 * GIB - 1, ..RTX_4090 }, "the driver's largest buffer is 12 GiB"),
            (SparseOffer { largest_buffer: 0, ..RTX_4090 }, "the driver does not name its largest buffer"),
            (SparseOffer { addresses: 36 * GIB - 1, ..RTX_4090 }, "the driver has 36 GiB of addresses for sparse buffers"),
            (SparseOffer { addresses: 12 * GIB, ..RTX_4090 }, "the driver has 12 GiB of addresses for sparse buffers"),
            (SparseOffer { buffers: false, ..RTX_4090 }, "the driver has no sparse buffers"),
            (SparseOffer { aliased: false, ..RTX_4090 }, "the driver's sparse buffers cannot share memory"),
            (SparseOffer { zeros: false, ..RTX_4090 }, "the driver does not promise zeros where a sparse buffer has no memory"),
            (SparseOffer { graphics_queue_binds: false, ..RTX_4090 }, "the driver's graphics queue binds no sparse memory"),
        ];
        for (offer, why) in lacks {
            assert_eq!(pool(offer), Err(why.into()), "{offer:?}");
        }
        assert_eq!(pool(SparseOffer { largest_buffer: 12 * GIB, addresses: 36 * GIB, ..RTX_4090 }), Ok(()), "just enough");
        assert_eq!(pool(SparseOffer { zeros: false, ..RADV }), Err("the driver's largest buffer is 4 GiB, and the driver does not promise zeros where a sparse buffer has no memory".into()), "all it lacks");
    }
}
