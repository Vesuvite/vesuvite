//! Where a typed buffer view may start, and how many elements it holds.
//!
//! No shader adds a rest to its element index, so a view is made at the title's own start or not at all.

use std::fmt;

use ash::vk;
use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

use super::vk_format_texel_block_size;
use crate::device::VkDevice;

/// The start one kind of texel view asks for (`VkPhysicalDeviceTexelBufferAlignmentProperties`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KindStart {
    pub bytes: u64,
    pub single_texel: bool,
}

impl KindStart {
    fn step(self, texel: u64) -> u64 {
        let coarse = self.bytes.max(1);
        if !self.single_texel {
            return coarse;
        }
        // Three-part texels count by the size of one part.
        let own = if texel % 3 == 0 { texel / 3 } else { texel };
        coarse.min(own.max(1))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexelStarts {
    pub uniform: KindStart,
    pub storage: KindStart,
}

impl TexelStarts {
    /// `minTexelBufferOffsetAlignment` alone, for a card without the texelBufferAlignment feature.
    pub const fn coarse(bytes: u64) -> Self {
        let kind = KindStart { bytes, single_texel: false };
        Self { uniform: kind, storage: kind }
    }

    pub fn from_props(p: &vk::PhysicalDeviceTexelBufferAlignmentProperties<'_>) -> Self {
        Self {
            uniform: KindStart {
                bytes: p.uniform_texel_buffer_offset_alignment_bytes,
                single_texel: p.uniform_texel_buffer_offset_single_texel_alignment == vk::TRUE,
            },
            storage: KindStart {
                bytes: p.storage_texel_buffer_offset_alignment_bytes,
                single_texel: p.storage_texel_buffer_offset_single_texel_alignment == vk::TRUE,
            },
        }
    }

    /// Every view here can be bound as both kinds, so the stricter one counts (all steps are powers of two).
    pub fn step(self, texel: u64) -> u64 {
        self.uniform.step(texel).max(self.storage.step(texel))
    }
}

/// A view as the driver gets it: the title's own start and whole elements only, never `WHOLE_SIZE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexelRange {
    pub offset: u64,
    pub range: u64,
    /// Elements past the card's element limit, which the view had to leave out.
    pub left_out: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexelRangeFault {
    /// The card cannot start a view here.
    Start { offset: u64, step: u64 },
    /// Not one whole element lies between the start and the end.
    NoElement { offset: u64, bytes: u64, texel: u64 },
}

impl fmt::Display for TexelRangeFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Start { offset, step } => {
                write!(f, "a typed view cannot start at byte {offset}: the card asks for a multiple of {step} for this format")
            }
            Self::NoElement { offset, bytes, texel } => {
                write!(f, "a typed view at byte {offset} has {bytes} bytes and no whole element of {texel}")
            }
        }
    }
}

/// `range` may be `WHOLE_SIZE` (up to `size`); `step` is [`TexelStarts::step`]; `max_elements` 0 means no limit.
pub fn texel_view_range(
    offset: u64,
    range: u64,
    size: u64,
    step: u64,
    texel: u64,
    max_elements: u32,
) -> Result<TexelRange, TexelRangeFault> {
    let step = step.max(1);
    let texel = texel.max(1);
    if offset % step != 0 {
        return Err(TexelRangeFault::Start { offset, step });
    }
    let bytes = range.min(size.saturating_sub(offset));
    let whole = bytes / texel;
    if whole == 0 {
        return Err(TexelRangeFault::NoElement { offset, bytes, texel });
    }
    let kept = if max_elements == 0 { whole } else { whole.min(u64::from(max_elements)) };
    Ok(TexelRange { offset, range: kept * texel, left_out: whole - kept })
}

static OVER_LIMIT: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.desc", "texel_view_over_element_limit")
    .what("typed buffer view longer than the card's element limit was cut; reads past the cut give 0");

impl VkDevice {
    pub(crate) fn texel_view_range(
        &self,
        format: vk::Format,
        offset: u64,
        range: u64,
        size: u64,
    ) -> Result<TexelRange, TexelRangeFault> {
        let texel = vk_format_texel_block_size(format);
        let at = texel_view_range(offset, range, size, self.texel_starts.step(texel), texel, self.max_texel_buffer_elements)?;
        if at.left_out != 0 {
            let n = OVER_LIMIT.hit();
            if should_warn_pow2(n) {
                tracing::warn!(target: "vesuvite_gpu_vk::descriptors", count = n, ?format, offset, elements_left_out = at.left_out, limit = self.max_texel_buffer_elements, "typed buffer view longer than the card's element limit was cut");
            }
        }
        Ok(at)
    }
}
