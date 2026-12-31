//! The viewport and scissor a capture recorded for a draw, as the backend sets them.

use ash::vk;
use vesuvite_perf_format::v1;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RasterArea {
    viewport: v1::ViewportSnapshot,
    scissor: Option<v1::ScissorSnapshot>,
}

impl RasterArea {
    /// The first viewport and scissor of the draw; `None` if the capture recorded no viewport.
    pub fn of(sample: &v1::PipelineInputSample) -> Option<Self> {
        let area = sample.raster_area.as_ref()?;
        Some(Self { viewport: *area.viewports.first()?, scissor: area.scissors.first().copied() })
    }

    /// The area a draw without targets rasterizes into: up to the end of its viewport. `None` where that is no whole number of pixels from 1 on.
    pub fn end(self) -> Option<[u32; 2]> {
        let v = self.viewport;
        let whole = |end: f32| (end >= 1.0 && end <= 16_384.0 && end.fract() == 0.0).then_some(end as u32);
        Some([whole(v.x + v.width)?, whole(v.y + v.height)?])
    }

    /// The Vulkan state, with the scissor cut to the attachments: Vulkan refuses a negative offset, the title's D3D12 does not.
    pub fn to_vk(self, extent: [u32; 2]) -> (vk::Viewport, vk::Rect2D) {
        let v = self.viewport;
        let viewport = vk::Viewport { x: v.x, y: v.y + v.height, width: v.width, height: -v.height, min_depth: v.min_depth, max_depth: v.max_depth };
        let [w, h] = extent.map(|e| i32::try_from(e).unwrap_or(i32::MAX));
        let s = self.scissor.unwrap_or(v1::ScissorSnapshot { left: 0, top: 0, right: w, bottom: h });
        let (left, top) = (s.left.clamp(0, w), s.top.clamp(0, h));
        let (right, bottom) = (s.right.clamp(left, w), s.bottom.clamp(top, h));
        let extent = vk::Extent2D { width: (right - left) as u32, height: (bottom - top) as u32 };
        (viewport, vk::Rect2D { offset: vk::Offset2D { x: left, y: top }, extent })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::veprof_replay::executor::production_viewport;

    #[test]
    fn a_draw_without_targets_ends_with_its_viewport() {
        let end = |x: f32, width: f32| {
            let viewport = v1::ViewportSnapshot { x, y: 0.0, width, height: 45.0, min_depth: 0.0, max_depth: 1.0 };
            RasterArea { viewport, scissor: None }.end()
        };
        assert_eq!(end(0.0, 80.0), Some([80, 45]));
        assert_eq!(end(16.0, 64.0), Some([80, 45]));
        for (x, width) in [(0.0, 0.0), (0.0, 80.5), (-90.0, 80.0), (0.0, f32::NAN)] {
            assert_eq!(end(x, width), None, "{x} {width}");
        }
    }

    fn sample(viewports: Vec<v1::ViewportSnapshot>, scissors: Vec<v1::ScissorSnapshot>) -> v1::PipelineInputSample {
        v1::PipelineInputSample { raster_area: Some(v1::RasterAreaSnapshot { viewports, scissors }), ..Default::default() }
    }

    fn full(w: f32, h: f32) -> v1::ViewportSnapshot {
        v1::ViewportSnapshot { x: 0.0, y: 0.0, width: w, height: h, min_depth: 0.0, max_depth: 1.0 }
    }

    #[test]
    fn a_recorded_full_viewport_equals_the_assumed_one() {
        let area = RasterArea::of(&sample(vec![full(64.0, 32.0)], vec![])).unwrap();
        let (a, b) = (area.to_vk([64, 32]), production_viewport([64, 32]));
        assert_eq!((a.0.y, a.0.height, a.0.max_depth, a.1), (b.0.y, b.0.height, b.0.max_depth, b.1));
        assert!(RasterArea::of(&v1::PipelineInputSample::default()).is_none(), "an older capture");
        assert!(RasterArea::of(&sample(vec![], vec![])).is_none());
    }

    #[test]
    fn a_partial_viewport_and_an_outside_scissor_are_kept_within_the_target() {
        let v = v1::ViewportSnapshot { x: 8.0, y: 4.0, width: 16.0, height: 10.0, min_depth: 0.25, max_depth: 0.5 };
        let s = v1::ScissorSnapshot { left: -5, top: 2, right: 500, bottom: 20 };
        let (view, scissor) = RasterArea::of(&sample(vec![v], vec![s])).unwrap().to_vk([64, 32]);
        assert_eq!((view.x, view.y, view.width, view.height, view.min_depth, view.max_depth), (8.0, 14.0, 16.0, -10.0, 0.25, 0.5));
        assert_eq!((scissor.offset.x, scissor.offset.y, scissor.extent.width, scissor.extent.height), (0, 2, 64, 18));
    }
}
