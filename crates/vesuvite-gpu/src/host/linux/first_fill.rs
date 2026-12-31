//! An image whose first fill cannot be recorded yet: its lists run ahead of the fill, so it holds zeros until then.
//!
//! The backend clears a new image only where it may: not a block-compressed one, and not one in shared memory. Those would show what the memory held before.

use super::*;
use crate::resource::HostTexture;
use crate::texevents::ObjectUpload;
use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout, BarrierSync, PlacedSubresourceFootprint, TextureBarrier, TextureCopyLocation};

static CLEARED: vesuvite_core::FaultCounter = vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Fault, "gpu.texture", "first_fill_cleared")
    .what("Texture whose first fill went back to the queue; it holds zeros until the fill is sent");
static NOT_CLEARED: vesuvite_core::FaultCounter = vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Fault, "gpu.texture", "first_fill_not_cleared")
    .what("Texture whose first fill went back to the queue with no memory for the zeros; its lists read what its memory held");

/// The barriers of `host` into a copy's destination, from the layout it has in `txn`, and out of it for the shaders.
pub(super) fn copy_brackets(host: &HostTexture, txn: &crate::resource::LayoutTxn, to_copy: &mut Vec<TextureBarrier>, to_srv: &mut Vec<TextureBarrier>) {
    for (sub, layout) in host.layouts_in(Some(txn)) {
        let (sync, access, discard) = if layout == crate::barriers::LAYOUT_UNDEFINED {
            (BarrierSync::NONE.0, BarrierAccess::NO_ACCESS.0, true)
        } else {
            (BarrierSync::ALL.0, BarrierAccess::COMMON.0, false)
        };
        to_copy.push(TextureBarrier {
            sync: [sync, BarrierSync::COPY.0],
            access: [access, BarrierAccess::COPY_DEST.0],
            layout: [layout, BarrierLayout::COPY_DEST.0],
            image: host.image,
            sub,
            discard,
        });
        to_srv.push(TextureBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::ALL_SHADING.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::SHADER_RESOURCE.0],
            layout: [BarrierLayout::COPY_DEST.0, BarrierLayout::SHADER_RESOURCE.0],
            image: host.image,
            sub,
            discard: false,
        });
    }
}

type ImageCopies = (Arc<HostTexture>, Vec<(u32, PlacedSubresourceFootprint)>);

/// The zero copies of the images in `requeued` that never had a fill: per image each subresource its fills name, once, from the start of one zero buffer; and the bytes that buffer needs.
fn plan(requeued: &[ObjectUpload]) -> (Vec<ImageCopies>, u64) {
    let mut images: Vec<ImageCopies> = Vec::new();
    let mut bytes = 0;
    for u in requeued.iter().filter(|u| !u.host.on_card()) {
        let at = images.iter().position(|(h, _)| Arc::ptr_eq(h, &u.host)).unwrap_or_else(|| {
            images.push((u.host.clone(), Vec::new()));
            images.len() - 1
        });
        for &(sub, footprint) in &u.copies {
            if images[at].1.iter().all(|&(s, _)| s != sub) {
                bytes = bytes.max(footprint_bytes(&footprint));
                images[at].1.push((sub, PlacedSubresourceFootprint { offset: 0, ..footprint }));
            }
        }
    }
    (images, bytes)
}

impl Host {
    /// Records zeros into the images of `requeued` that never had a fill, ahead of the lists of this submission, and gives those images; the zero buffer goes to `held`.
    pub(super) fn zero_unfilled(
        &self,
        cmd: CmdListHandle,
        requeued: &[ObjectUpload],
        txn: &crate::resource::LayoutTxn,
        held: &mut Vec<OwnedBuffer>,
    ) -> Vec<Arc<HostTexture>> {
        let (images, bytes) = plan(requeued);
        if images.is_empty() || bytes == 0 {
            return Vec::new();
        }
        let memory = self.upload_buffer(MemoryPool::Upload, bytes);
        self.record_zeros(cmd, images, bytes, memory, txn, held)
    }

    /// `memory`: a buffer of `bytes` mapped bytes no one uses yet.
    fn record_zeros(
        &self,
        cmd: CmdListHandle,
        images: Vec<ImageCopies>,
        bytes: u64,
        memory: Option<(BufferId, *mut u8)>,
        txn: &crate::resource::LayoutTxn,
        held: &mut Vec<OwnedBuffer>,
    ) -> Vec<Arc<HostTexture>> {
        let Some((zeros, ptr)) = memory else {
            if NOT_CLEARED.add(images.len() as u64) == images.len() as u64 {
                tracing::error!(images = images.len(), bytes, "host: no memory for the zeros of textures whose first fill waits");
            }
            return Vec::new();
        };
        // SAFETY: the caller gives a buffer of `bytes` mapped bytes that nothing reads yet.
        unsafe { std::ptr::write_bytes(ptr, 0, bytes as usize) };
        held.push(OwnedBuffer::new(zeros));
        let (mut to_copy, mut to_srv) = (Vec::new(), Vec::new());
        for (host, _) in &images {
            copy_brackets(host, txn, &mut to_copy, &mut to_srv);
        }
        self.backend.cmd_barrier(cmd, &[], &to_copy, &[]);
        for (host, copies) in &images {
            for &(subresource, footprint) in copies {
                let dst = TextureCopyLocation::SubresourceIndex { image: host.image, subresource };
                let src = TextureCopyLocation::PlacedFootprint { buffer: zeros, footprint };
                self.backend.cmd_copy_texture_region_host(cmd, &dst, [0, 0, 0], &src, None);
            }
        }
        self.backend.cmd_barrier(cmd, &[], &to_srv, &[]);
        CLEARED.add(images.len() as u64);
        images.into_iter().map(|(host, _)| host).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::linux::present::fault_latch_tests::LatchBackend;
    use crate::host::linux::side_sends::tests::OBJECT_QUEUE;
    use vesuvite_gpu_abi::{ImageId, SubresourceFootprint};

    fn image(id: u32) -> Arc<HostTexture> {
        let shape = vesuvite_gpu_abi::ImageShape { mips: 2, layers: 1, guest_planes: 1, host_aspects: vesuvite_gpu_abi::HostAspects::Color, split_ds_layouts: false };
        HostTexture::test_with_shape(ImageId::from_parts(id, 1), shape, crate::barriers::LAYOUT_UNDEFINED)
    }

    fn fill(host: &Arc<HostTexture>, buffer: u32, sub: u32, rows: u32, hopeless: bool) -> ObjectUpload {
        let footprint = SubresourceFootprint { width: 64, height: rows, depth: 1, row_pitch: 256, ..Default::default() };
        ObjectUpload {
            host: host.clone(),
            placed: None,
            buffer: OwnedBuffer::new(BufferId::from_parts(buffer, 1)),
            copies: vec![(sub, PlacedSubresourceFootprint { offset: 4096, footprint })],
            retile: hopeless.then(crate::retile::tests::hopeless_job),
        }
    }

    #[test]
    fn each_subresource_is_zeroed_once_from_the_start_of_the_buffer_and_a_filled_image_is_not() {
        let (new, old) = (image(0x7a11), image(0x7a12));
        old.set_on_card();
        let fills = [fill(&new, 1, 0, 64, false), fill(&old, 2, 0, 999, false), fill(&new, 3, 1, 32, false), fill(&new, 4, 0, 64, false)];
        let (images, bytes) = plan(&fills);
        assert_eq!(images.len(), 1);
        assert!(Arc::ptr_eq(&images[0].0, &new));
        assert_eq!(images[0].1.iter().map(|(sub, f)| (*sub, f.offset)).collect::<Vec<_>>(), [(0, 0), (1, 0)]);
        assert_eq!(bytes, footprint_bytes(&fills[0].copies[0].1));
    }

    #[test]
    fn a_first_fill_that_goes_back_leaves_zeros_and_waits_itself() {
        let _queue = OBJECT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let host = Host::create_with_backend(LatchBackend::new()).expect("mock host");
        let tex = image(0x7a21);
        let fills = [fill(&tex, 0x7a22, 0, 64, true)];
        let (images, bytes) = plan(&fills);
        let mut memory = vec![0xEEu8; bytes as usize];
        let txn = crate::resource::LayoutTxn::new(crate::resource::LayoutTxn::next_id());
        let cmd = CmdListHandle::from_parts(0x7a23, 1);
        let mut held = Vec::new();
        let before = CLEARED.get();
        let zeros = Some((BufferId::from_parts(0x7a24, 1), memory.as_mut_ptr()));
        let cleared = host.record_zeros(cmd, images, bytes, zeros, &txn, &mut held);
        txn.finish();
        assert!(memory.iter().all(|&b| b == 0));
        assert_eq!((cleared.len(), held.len(), CLEARED.get() - before), (1, 1, 1));
        assert!(Arc::ptr_eq(&cleared[0], &tex));

        // The mock has no memory to give: said and counted, and the image counts as unfilled still.
        let mut txn = crate::resource::LayoutTxn::new(crate::resource::LayoutTxn::next_id());
        let before = NOT_CLEARED.get();
        let phases = SubmissionPhases::new();
        let side = host.record_side_sends(1, fills.into(), Vec::new(), None, &mut txn, phases.side_phase());
        drop(side.unwrap_or_else(|_| panic!("the side list was refused")));
        txn.finish();
        let mine = BufferId::from_parts(0x7a22, 1);
        let (back, others): (Vec<_>, Vec<_>) = crate::texevents::take_objects().into_iter().partition(|u| u.buffer.id() == mine);
        crate::texevents::requeue_objects(others);
        assert_eq!((back.len(), NOT_CLEARED.get() - before, tex.on_card()), (1, 1, false));
        host.quiesce_for_shutdown();
    }
}
