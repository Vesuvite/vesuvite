//! The moving square that frame generation is tested with, and the judge of a generated picture.
//! The scene and its measure after PengVIn, GPL-3.0 (`crates/pengvin-vk/src/vk/dlssg.rs`, the test of the moving square).

pub(super) type Rgb = [u8; 3];

pub(super) const SQUARE: Rgb = [230, 200, 40];
pub(super) const GROUND: Rgb = [90, 90, 90];

/// A square on an even ground, moving to the right by `speed` pixels a frame.
#[derive(Clone, Copy, Debug)]
pub(super) struct Scene {
    pub(super) size: [u32; 2],
    pub(super) side: u32,
    pub(super) speed: u32,
}

pub(super) struct Picture {
    pub(super) size: [u32; 2],
    pub(super) pixels: Vec<Rgb>,
}

/// Where the square of a generated picture lies: 0 is the frame before, 1 the frame after.
#[derive(Clone, Copy, Debug)]
pub(super) struct Found {
    /// By the centre of its colour.
    pub(super) centre: f32,
    /// The place whose drawn scene is nearest, in fortieths.
    pub(super) fitted: f32,
    /// Its left edge in pixels, by the centre.
    pub(super) left: f32,
}

impl Scene {
    pub(super) fn top(&self) -> u32 {
        (self.size[1] - self.side) / 2
    }

    pub(super) fn left(&self, frame: f32) -> f32 {
        self.size[0] as f32 / 8.0 + self.speed as f32 * frame
    }

    pub(super) fn inside(&self, x: f32, y: f32, frame: f32) -> bool {
        let (left, top, side) = (self.left(frame), self.top() as f32, self.side as f32);
        x >= left && x < left + side && y >= top && y < top + side
    }

    pub(super) fn draw(&self, frame: f32) -> Picture {
        let [w, h] = self.size;
        let at = |x: u32, y: u32| if self.inside(x as f32 + 0.5, y as f32 + 0.5, frame) { SQUARE } else { GROUND };
        Picture { size: self.size, pixels: (0..h).flat_map(|y| (0..w).map(move |x| at(x, y))).collect() }
    }

    /// The square's place in `picture`, generated between `after - 1` and `after`; what is wrong if it is not about halfway.
    pub(super) fn judge(&self, picture: &Picture, after: u32) -> Result<Found, String> {
        assert_eq!(picture.size, self.size);
        let (before, after) = (after as f32 - 1.0, after as f32);
        let [w, _] = self.size;
        let (top, side, speed) = (self.top(), self.side, self.speed as f32);
        let margin = side / 8;
        // Rows of the square, and columns wide enough for both of its neighbours.
        let rows = top + margin..top + side - margin;
        let columns = self.left(before) as u32 - margin..self.left(after) as u32 + side + margin;
        for (y, row) in picture.pixels.chunks_exact(w as usize).enumerate() {
            let near = (top - margin..top + side + margin).contains(&(y as u32));
            for (x, pixel) in row.iter().enumerate() {
                let own = near && columns.contains(&(x as u32));
                if !own && (0..3).any(|c| pixel[c].abs_diff(GROUND[c]) > 8) {
                    return Err(format!("the ground at {x}, {y} is {pixel:?}, not {GROUND:?}"));
                }
            }
        }
        let axis: [f32; 3] = std::array::from_fn(|c| f32::from(SQUARE[c]) - f32::from(GROUND[c]));
        let length: f32 = axis.iter().map(|a| a * a).sum();
        let (mut sum, mut moment) = (0.0f64, 0.0f64);
        for y in rows.clone() {
            for x in columns.clone() {
                let pixel = picture.pixels[(y * w + x) as usize];
                let dot: f32 = (0..3).map(|c| (f32::from(pixel[c]) - f32::from(GROUND[c])) * axis[c]).sum();
                let part = f64::from((dot / length).clamp(0.0, 1.0));
                sum += part;
                moment += part * (f64::from(x) + 0.5);
            }
        }
        let width = sum as f32 / rows.len() as f32;
        if (width - side as f32).abs() > side as f32 * 0.1 {
            return Err(format!("the square is {width:.1} pixels wide, not {side}"));
        }
        let left = (moment / sum) as f32 - side as f32 / 2.0;
        let centre = (left - self.left(before)) / speed;
        let distance = |expected: &dyn Fn(f32) -> [f32; 3]| -> f64 {
            let mut all = 0.0;
            for x in columns.clone() {
                let want = expected(x as f32 + 0.5);
                for y in rows.clone() {
                    let pixel = picture.pixels[(y * w + x) as usize];
                    all += (0..3).map(|c| f64::from((f32::from(pixel[c]) - want[c]).abs())).sum::<f64>();
                }
            }
            all
        };
        let middle = top as f32 + side as f32 / 2.0;
        let scene_at = |x: f32, frame: f32| (if self.inside(x, middle, frame) { SQUARE } else { GROUND }).map(f32::from);
        let to = |t: f32| distance(&|x| scene_at(x, before + t));
        let fitted = (0..=40).map(|j| j as f32 / 40.0).map(|t| (t, to(t))).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
        let blend = distance(&|x| {
            let (b, a) = (scene_at(x, before), scene_at(x, after));
            std::array::from_fn(|c| (b[c] + a[c]) / 2.0)
        });
        for (what, place) in [("centre", centre), ("best fit", fitted)] {
            if (place - 0.5).abs() > 0.15 {
                return Err(format!("the square's {what} is at {place:.3} of the way, not about halfway"));
            }
        }
        if to(0.5) * 2.0 > blend {
            return Err(format!("nearer a blend of both neighbours ({blend:.0}) than the scene halfway ({:.0})", to(0.5)));
        }
        Ok(Found { centre, fitted, left })
    }
}

impl Picture {
    pub(super) fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        let mut file = format!("P6\n{} {}\n255\n", self.size[0], self.size[1]).into_bytes();
        file.extend(self.pixels.iter().flatten());
        std::fs::write(path, file)
    }
}
