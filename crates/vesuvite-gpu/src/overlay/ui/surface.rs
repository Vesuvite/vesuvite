//! Premultiplied RGBA software surface, output identity atomics, and double-buffered FramePool.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::geom::IRect;

/// Premultiplied RGBA8 software buffer (r,g,b <= a for every pixel).
#[derive(Debug, Clone, Default)]
pub struct Surface {
    pub w: u32,
    pub h: u32,
    pub px: Vec<[u8; 4]>,
}

impl Surface {
    pub fn new(w: u32, h: u32) -> Self {
        let mut s = Self::default();
        s.reset(w, h);
        s
    }

    /// Resizes and clears the surface to transparent black while preserving allocation capacity.
    pub fn reset(&mut self, w: u32, h: u32) {
        self.w = w;
        self.h = h;
        let len = (w as usize).saturating_mul(h as usize);
        self.px.clear();
        self.px.resize(len, [0, 0, 0, 0]);
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: [u8; 4] has alignment 1, size 4, and no padding bytes.
        unsafe { std::slice::from_raw_parts(self.px.as_ptr().cast::<u8>(), self.px.len() * 4) }
    }

    /// Source-over blends a premultiplied pixel into (x, y) if in bounds.
    #[inline]
    pub fn blend_pixel(&mut self, x: i32, y: i32, src: [u8; 4]) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 || src[3] == 0 {
            return;
        }
        let idx = y as usize * self.w as usize + x as usize;
        self.blend_over(idx, src);
    }

    /// Source-over blends a premultiplied pixel at flat index idx.
    #[inline]
    pub fn blend_over(&mut self, idx: usize, src: [u8; 4]) {
        let sa = src[3];
        if sa == 0 {
            return;
        }
        if sa == 255 {
            self.px[idx] = src;
            return;
        }
        let dst = self.px[idx];
        let inv = u16::from(255 - sa);
        let out_a = (u16::from(sa) + (u16::from(dst[3]) * inv + 127) / 255).min(255) as u8;
        let r = (u16::from(src[0]) + (u16::from(dst[0]) * inv + 127) / 255).min(u16::from(out_a)) as u8;
        let g = (u16::from(src[1]) + (u16::from(dst[1]) * inv + 127) / 255).min(u16::from(out_a)) as u8;
        let b = (u16::from(src[2]) + (u16::from(dst[2]) * inv + 127) / 255).min(u16::from(out_a)) as u8;
        self.px[idx] = [r, g, b, out_a];
    }
}

/// Swapchain dimensions and aspect-ratio squeeze factors (in 4096ths) for a rendered overlay frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OutputKey {
    pub width: u32,
    pub height: u32,
    pub squeeze: (u32, u32),
}

impl Default for OutputKey {
    fn default() -> Self {
        Self { width: 1920, height: 1080, squeeze: (4096, 4096) }
    }
}

const DEFAULT_SIZE_PACKED: u64 = (1920u64 << 32) | 1080u64;
const DEFAULT_SQUEEZE_PACKED: u64 = (4096u64 << 32) | 4096u64;

static OUTPUT_SIZE: AtomicU64 = AtomicU64::new(DEFAULT_SIZE_PACKED);
static OUTPUT_SQUEEZE: AtomicU64 = AtomicU64::new(DEFAULT_SQUEEZE_PACKED);

pub fn output() -> OutputKey {
    let size = OUTPUT_SIZE.load(Ordering::Acquire);
    let sq = OUTPUT_SQUEEZE.load(Ordering::Relaxed);
    OutputKey {
        width: (size >> 32) as u32,
        height: size as u32,
        squeeze: ((sq >> 32) as u32, sq as u32),
    }
}

pub(crate) fn set_output(key: OutputKey) {
    let sq = (u64::from(key.squeeze.0) << 32) | u64::from(key.squeeze.1);
    let size = (u64::from(key.width) << 32) | u64::from(key.height);
    OUTPUT_SQUEEZE.store(sq, Ordering::Relaxed);
    OUTPUT_SIZE.store(size, Ordering::Release);
}

/// Painted overlay surface anchored at output pixel position at with a monotonic generation.
#[derive(Debug, Default)]
pub struct Frame {
    pub output: OutputKey,
    pub at: (i32, i32),
    pub surface: Surface,
    pub generation: u64,
}

impl Frame {
    pub const fn rect(&self) -> IRect {
        IRect::new(self.at.0, self.at.1, self.surface.w, self.surface.h)
    }
}

static GENERATION: AtomicU64 = AtomicU64::new(1);

/// Double-buffered frame pool that reuses whichever Arc<Frame> the compositor no longer holds.
#[derive(Default)]
pub struct FramePool {
    slots: [Option<Arc<Frame>>; 2],
    active: usize,
}

impl FramePool {
    pub const fn new() -> Self {
        Self { slots: [None, None], active: 0 }
    }

    pub fn begin(&mut self) -> &mut Frame {
        let first = self.active;
        let second = first ^ 1;
        let idx = if self.slots[first].as_ref().is_none_or(|a| Arc::strong_count(a) == 1) {
            first
        } else if self.slots[second].as_ref().is_none_or(|a| Arc::strong_count(a) == 1) {
            second
        } else {
            self.slots[first] = Some(Arc::new(Frame::default()));
            first
        };
        if self.slots[idx].is_none() {
            self.slots[idx] = Some(Arc::new(Frame::default()));
        }
        self.active = idx;
        Arc::get_mut(self.slots[idx].as_mut().expect("slot populated")).expect("unique slot")
    }

    pub fn finish(&mut self) -> Arc<Frame> {
        let idx = self.active;
        let arc = self.slots[idx].as_mut().expect("finish called after begin");
        let frame = Arc::get_mut(arc).expect("active slot unique before finish");
        frame.generation = GENERATION.fetch_add(1, Ordering::Relaxed);
        self.active = idx ^ 1;
        Arc::clone(arc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_pool_reuses_released_slot_and_preserves_capacity() {
        let mut pool = FramePool::new();
        let f1 = {
            let f = pool.begin();
            f.surface.reset(16, 16);
            pool.finish()
        };
        let cap1 = f1.surface.px.capacity();
        let g1 = f1.generation;
        let f2 = {
            let f = pool.begin();
            f.surface.reset(8, 8);
            pool.finish()
        };
        assert!(f2.generation > g1);
        drop(f1);
        let f3 = {
            let f = pool.begin();
            assert!(f.surface.px.capacity() >= cap1);
            f.surface.reset(12, 12);
            pool.finish()
        };
        assert!(f3.generation > f2.generation);
    }

    #[test]
    fn surface_blend_preserves_premul_invariant() {
        let mut s = Surface::new(2, 2);
        s.blend_pixel(0, 0, [100, 50, 25, 128]);
        s.blend_pixel(0, 0, [64, 128, 32, 128]);
        let p = s.px[0];
        assert!(p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3]);
    }
}
