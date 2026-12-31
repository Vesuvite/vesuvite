//! The pictures a frame's depth and motion vectors are copied into, as the title writes its own again for the next frame.
//! A ring of six such pictures is PengVIn's idea (GPL-3.0, `crates/pengvin-vk/src/vk/dlssg.rs`); here a picture is free by who holds it, not by a count.

use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout, BarrierSync, TextureBarrier};

use super::*;

/// Three frames on their way (`PRESENT_SLOTS` of the host's presents) and the one being recorded.
pub(super) const MOST_COPIES: usize = 4;

/// All that decides how our depth and motion pictures are made.
pub(super) type MadeFor = [vesuvite_gpu_abi::ResourceDesc; 2];

pub(super) struct InputCopies {
    pub(super) depth: vesuvite_gpu_abi::ImageId,
    pub(super) vectors: vesuvite_gpu_abi::ImageId,
    pub(super) made_for: MadeFor,
}

impl Drop for InputCopies {
    fn drop(&mut self) {
        if let Some(backend) = crate::backend::backend() {
            backend.destroy_image(self.depth);
            backend.destroy_image(self.vectors);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum NoCopies {
    /// Every one is still written or read, or waits for its list.
    AllInUse,
    /// The title's own pictures are not known.
    Unknown,
    /// The card gave no picture of ours.
    NotMade(Failure),
}

/// Each user holds its pictures until the card is through with them: the list that writes them, the frame's inputs until they are used, `Presenting::retire` behind the call that reads them.
#[derive(Default)]
pub(super) struct Ring {
    copies: Vec<Arc<InputCopies>>,
}

/// Only the ring hands clones out, so what it alone holds nobody can come to hold meanwhile.
fn free(copies: &Arc<InputCopies>) -> bool {
    let alone = Arc::strong_count(copies) == 1;
    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
    alone
}

fn fits(copies: &InputCopies, made_for: &MadeFor) -> bool {
    copies.made_for == *made_for
}

impl Ring {
    /// Pictures nobody uses. Those of another size or format go as soon as they are free, and count until then.
    pub(super) fn take(&mut self, made_for: MadeFor, make: impl FnOnce() -> Result<InputCopies, Failure>) -> Result<Arc<InputCopies>, NoCopies> {
        self.copies.retain(|c| fits(c, &made_for) || !free(c));
        if let Some(copies) = self.copies.iter().find(|c| fits(c, &made_for) && free(c)) {
            return Ok(copies.clone());
        }
        if self.copies.len() >= MOST_COPIES {
            return Err(NoCopies::AllInUse);
        }
        let made = Arc::new(make().map_err(NoCopies::NotMade)?);
        self.copies.push(made.clone());
        Ok(made)
    }

    #[cfg(test)]
    pub(super) fn held(&self) -> usize {
        self.copies.len()
    }
}

fn describe(image: vesuvite_gpu_abi::ImageId) -> Option<vesuvite_gpu_abi::ResourceDesc> {
    let (mut desc, _) = describe_image(image)?;
    desc.alignment = 0;
    desc.flags &= 0x2;
    Some(desc)
}

/// Pictures for one frame's `depth` and `vectors`; it never waits.
pub(super) fn input_copies(depth: vesuvite_gpu_abi::ImageId, vectors: vesuvite_gpu_abi::ImageId) -> Result<Arc<InputCopies>, NoCopies> {
    let (Some(depth_desc), Some(vectors_desc)) = (describe(depth), describe(vectors)) else {
        return Err(NoCopies::Unknown);
    };
    let made_for = [depth_desc, vectors_desc];
    let mut ring = held(&COPIES);
    COPIES_ANY.store(true, Relaxed);
    ring.get_or_insert_default().take(made_for, || {
        let depth = make_image(&depth_desc, BarrierLayout::COMMON.0)?;
        let vectors = make_image(&vectors_desc, BarrierLayout::COMMON.0).inspect_err(|_| {
            if let Some(backend) = crate::backend::backend() {
                backend.destroy_image(depth);
            }
        })?;
        Ok(InputCopies { depth, vectors, made_for })
    })
}

fn both(copies: &InputCopies, sync: [BarrierSync; 2], access: [BarrierAccess; 2], layout: [BarrierLayout; 2]) -> [TextureBarrier; 2] {
    [copies.depth, copies.vectors].map(|image| TextureBarrier {
        sync: sync.map(|s| s.0),
        access: access.map(|a| a.0),
        layout: layout.map(|l| l.0),
        image,
        sub: crate::barriers::WHOLE,
        discard: false,
    })
}

/// Ahead of the copy: what the pictures held is not needed; their last reader was a call of NGX.
pub(super) fn before_copy(copies: &InputCopies) -> [TextureBarrier; 2] {
    both(
        copies,
        [BarrierSync::COMPUTE_SHADING, BarrierSync::COPY],
        [BarrierAccess::NO_ACCESS, BarrierAccess::COPY_DEST],
        [BarrierLayout::UNDEFINED, BarrierLayout::COPY_DEST],
    )
}

/// Behind it: NGX samples them in compute shaders, in a later submission to the same queue. Both layouts are Vulkan's GENERAL.
pub(super) fn after_copy(copies: &InputCopies) -> [TextureBarrier; 2] {
    both(
        copies,
        [BarrierSync::COPY, BarrierSync::COMPUTE_SHADING],
        [BarrierAccess::COPY_DEST, BarrierAccess::SHADER_RESOURCE],
        [BarrierLayout::COPY_DEST, BarrierLayout::SHADER_RESOURCE],
    )
}
