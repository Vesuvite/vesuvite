//! What the final set is asked of a slot, for a check: the view as the backend was given it when the slot was written, worked out anew by the functions the writer uses, and not the title's words.

use vesuvite_gpu_abi::{FinalImage, HostBackend};

use super::drawstat::WriteKind;
use super::*;

/// Whether `slot` shows the typed `view` alone, whose `len` bytes the card has at `card`; `None`: the set cannot tell.
pub(in crate::descriptor) fn typed_in_set(backend: &dyn HostBackend, slot: u32, card: u64, len: u64, view: &View) -> Option<bool> {
    let (at, format, written) = match typed_given(backend, card, view) {
        Ok(given) => given,
        Err(says) => return says,
    };
    backend.final_typed_is(slot, at, len, format, written)
}

/// Where the typed `view` begins in the buffer it was made on, its format there, and whether shaders write it; else what to say of the slot: no slot can show it, or its memory has no copy now, and a question makes none.
fn typed_given(backend: &dyn HostBackend, card: u64, view: &View) -> Result<(u64, DxgiFormat, bool), Option<bool>> {
    const NEVER: Option<bool> = Some(false);
    let (written, words) = buffer_words(view).ok_or(NEVER)?;
    let asked = if written { unordered_view(&words) } else { shader_view(&words) };
    let (element, _) = crate::resource::element(asked.format).ok_or(NEVER)?;
    let (base, title) = buffer_extent(view).ok_or(NEVER)?;
    let crate::shadow::Peeked::Copy(copy) = crate::shadow::peek(base, title) else { return Err(None) };
    let at = if copy.offset(base).is_multiple_of(element) {
        card
    } else {
        let (buffer, at) = copy.element_made(base, element).ok_or(NEVER)?;
        backend.buffer_gpu_address(buffer) + at + asked.first * element
    };
    Ok((at, DxgiFormat(asked.format), written))
}

/// Whether `slot` shows `image` alone as shaders read it through the view's `words`, `casts` being the formats it was made for.
pub(in crate::descriptor) fn read_in_set(backend: &dyn HostBackend, slot: u32, image: ImageId, words: Option<&[u32; 10]>, casts: &[u32]) -> Option<bool> {
    let Some((desc, _)) = resolve_srv_image(WriteKind::SrvImage, backend, slot, image, words, casts) else { return Some(false) };
    backend.final_image_is(slot, image, FinalImage::Read(&desc))
}

/// Whether `slot` shows `image` alone as shaders write it through `desc`.
pub(in crate::descriptor) fn written_in_set(backend: &dyn HostBackend, slot: u32, image: ImageId, desc: ImageUavDesc) -> Option<bool> {
    let Some((desc, _)) = resolve_uav_image(slot, image, &backend.image_desc(image), desc) else { return Some(false) };
    backend.final_image_is(slot, image, FinalImage::Written(&desc))
}

#[cfg(test)]
#[path = "asked_of_set_tests.rs"]
mod tests;
