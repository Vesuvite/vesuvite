//! The swapchain's pictures of one present: the title's own, and ahead of it a generated one while frame generation is on.

use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout, BarrierSync, PresentStatus, Shows, TextureBarrier};

use super::*;
use crate::dlssfg::Between;
use crate::hdr::Encoding;
use crate::planes::Source;

/// An acquired picture; `token` is that very acquire's and is spent by its present.
#[derive(Clone, Copy, Debug)]
pub(super) struct Back {
    pub(super) token: u32,
    pub(super) image: ImageId,
    pub(super) size: [u32; 2],
    pub(super) format: DxgiFormat,
    /// Of the swapchain it was acquired from: one rebuilt since refuses the token.
    pub(super) encoding: Encoding,
}

/// All that one present has acquired. Each must be presented, whatever becomes of the frame.
pub(super) struct Backs {
    /// Acquired and shown first.
    pub(super) generated: Option<Back>,
    pub(super) real: Back,
    /// Acquired while frame generation was on, whatever it is now.
    pub(super) on: bool,
}

impl Backs {
    /// In the order they are shown.
    pub(super) fn all(&self) -> impl Iterator<Item = &Back> {
        self.generated.iter().chain([&self.real])
    }
}

/// How the last write left a picture: sync, access, layout.
type Left = (u32, u32, u32);

fn turn(image: ImageId, from: Left, to: Left, discard: bool) -> TextureBarrier {
    TextureBarrier { sync: [from.0, to.0], access: [from.1, to.1], layout: [from.2, to.2], image, sub: crate::barriers::WHOLE, discard }
}

const DRAWN: Left = (BarrierSync::RENDER_TARGET.0, BarrierAccess::RENDER_TARGET.0, BarrierLayout::RENDER_TARGET.0);
const COPIED: Left = (BarrierSync::COPY.0, BarrierAccess::COPY_DEST.0, BarrierLayout::COPY_DEST.0);
const RESTS: Left = (BarrierSync::ALL.0, BarrierAccess::COMMON.0, BarrierLayout::COMMON.0);
const READ: Left = (BarrierSync::PIXEL_SHADING.0, BarrierAccess::SHADER_RESOURCE.0, BarrierLayout::SHADER_RESOURCE.0);

impl Host {
    /// The present's pictures: two with a picture `between`, where the swapchain gives the second in time, else one. `None`, counted, for a frame a later one was shown ahead of: it is left out.
    pub(super) fn acquire_backs(&self, sc: SwapchainHandle, format: DxgiFormat, between: Option<&Between>, frame: u64) -> BackendResult<Option<Backs>> {
        let acquire = || {
            let (token, image) = self.backend.swapchain_acquire_next(sc)?;
            // WSI surfaces may clamp the swapchain extent below the title's requested size.
            let desc = self.backend.image_desc(image);
            Ok(Back { token, image, size: [(desc.width as u32).max(1), desc.height.max(1)], format: swap_format(desc.format).unwrap_or(format), encoding: Encoding::of_swapchain(self.backend.swapchain_is_hdr10(sc)) })
        };
        let on = crate::dlssfg::generated_each() != 0;
        if on && crate::dlssfg::overtaken(frame) {
            return Ok(None);
        }
        let first = acquire()?;
        crate::hdr::follow(first.encoding.is_pq());
        let second = if on { crate::dlssfg::second(between.is_some(), (first.size, first.format), acquire) } else { None };
        Ok(Some(match second {
            Some(real) => Backs { generated: Some(first), real, on },
            None => Backs { generated: None, real: first, on },
        }))
    }

    #[allow(clippy::too_many_arguments)]
    /// Draws `base` over the whole of `back`, the planes `over` it, then our panels; `back` is left in `final_layout`.
    pub(super) fn compose(&self, cmd: CmdListHandle, back: &Back, base: Source, over: &[Source], final_layout: u32, panels: bool) -> Option<Vec<OwnedBuffer>> {
        let Back { image, size, format, encoding, .. } = *back;
        let fresh = (BarrierSync::ALL.0, BarrierAccess::COMMON.0, BarrierLayout::UNDEFINED.0);
        self.backend.cmd_barrier(cmd, &[], &[turn(image, fresh, DRAWN, true), turn(base.image, RESTS, READ, false)], &[]);
        crate::planes::record(cmd, image, size, format, encoding, base, false);
        self.backend.cmd_barrier(cmd, &[], &[turn(base.image, READ, RESTS, false)], &[]);
        for plane in over.iter().filter(|plane| crate::planes::lays_over(plane.encoding, encoding)) {
            self.backend.cmd_barrier(cmd, &[], &[turn(image, DRAWN, DRAWN, false), turn(plane.image, RESTS, READ, false)], &[]);
            crate::planes::record(cmd, image, size, format, encoding, *plane, true);
            self.backend.cmd_barrier(cmd, &[], &[turn(plane.image, READ, RESTS, false)], &[]);
        }
        let mut left = DRAWN;
        let panels = if panels && crate::overlay::shown() {
            self.backend.cmd_barrier(cmd, &[], &[turn(image, DRAWN, COPIED, false)], &[]);
            left = COPIED;
            crate::overlay::record(cmd, image, format, size[0], size[1], encoding.is_pq())
        } else {
            None
        };
        let shown = (BarrierSync::ALL.0, BarrierAccess::COMMON.0, final_layout);
        self.backend.cmd_barrier(cmd, &[], &[turn(image, left, shown, false)], &[]);
        panels
    }

    /// Hands the frame's pictures to the swapchain, the generated one first and without a wait between them: the present worker holds the title's own back. Then it rebuilds an out-of-date swapchain once none is held. Whether the title's own was accepted.
    pub(super) fn show_backs(&self, sc: SwapchainHandle, backs: &Backs, extent: [u32; 2], format: DxgiFormat, frame: u64) -> bool {
        if !backs.on {
            return self.show(sc, backs.real.token, extent, format, frame);
        }
        let handing_over = crate::dlssfg::handing_over(frame);
        let first = backs.generated.as_ref().map(|generated| {
            let first = self.hand_over(sc, generated, frame, Shows::Generated);
            if first == Some(PresentStatus::OutOfDate) || first.is_none() {
                tracing::debug!(frame, status = ?first, "host: the generated picture was not accepted");
            }
            first
        });
        let real = self.hand_over(sc, &backs.real, frame, Shows::Real);
        drop(handing_over);
        let first = first.flatten();
        if [first, real].contains(&Some(PresentStatus::OutOfDate)) {
            self.rebuild_out_of_date(sc, extent, format, frame);
        }
        let taken = |status| matches!(status, Some(PresentStatus::Ok | PresentStatus::Suboptimal));
        if taken(real) {
            NOT_SHOWN.store(0, Ordering::Relaxed);
            crate::dlssfg::real_shown();
        }
        crate::dlssfg::queued(real.is_some(), first.is_some());
        // The driver's own answers, those to these two not yet among them.
        crate::overlay::perf::accepted(crate::dlssfg::newly_accepted(&*self.backend));
        taken(real)
    }

    /// The status known as it is queued to the present worker; `None` when it was refused with an error, which is said.
    pub(super) fn hand_over(&self, sc: SwapchainHandle, back: &Back, frame: u64, shows: Shows) -> Option<PresentStatus> {
        self.backend.swapchain_present_counted(sc, back.token, frame, shows).inspect_err(|e| self.present_failed("swapchain_present", e, frame)).ok()
    }
}
