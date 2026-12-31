//! Where a title texture's memory lies, for `crate::frameorder`.

use super::*;

/// A title texture's address (a mip handle where it has no memory), its bytes and its description as words.
pub(crate) fn texture_extent(this: This) -> Option<(u64, u64, [u32; 14])> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    // SAFETY: 56 bytes in the description's layout.
    let desc: [u32; 14] = unsafe { std::ptr::from_ref(&r.desc).cast::<[u32; 14]>().read_unaligned() };
    let words = placed_desc_key(&desc);
    let (at, len) = match r.backing {
        Backing::Handle(handle) => (handle, 1),
        _ => (r.data() as u64, placed_bytes(&words)?),
    };
    Some((at, len, words))
}

/// [`texture_extent`] of `this` if it is a texture that stands, else `None`. Any address, any thread.
pub(crate) fn standing_extent(this: This) -> Option<Option<(u64, u64, [u32; 14])>> {
    let all = textures();
    all.contains(&(this as usize)).then(|| texture_extent(this))
}
