//! What a view of the title's shows on the host, and the writing of views into the final set: the images and buffers a view names, and their descriptors.

pub(crate) use linux::*;

/// What a host structure view slot keeps and its `SLOT_SHIFTS` dword: every platform's structure slot goes through here so none can omit the mark.
pub(crate) fn structure_kept<K>(shown: Option<K>) -> Option<(Option<K>, u32)> {
    shown.map(|kept| (Some(kept), vesuvite_shader::emit::SHIFT_STRUCTURE))
}

mod linux;
