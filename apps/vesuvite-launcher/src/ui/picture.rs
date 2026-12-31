//! The window as a picture, drawn on the processor for tests: no display, no graphics card.

use egui::epaint::{ImageData, Primitive, Vertex};
use egui::{Color32, ColorImage, Pos2, Rect, TextureId, Vec2};

use crate::model::{AppModel, UiLocal};

/// A PPM of `model` in a window of `size` points at `scale` pixels a point.
pub fn draw(model: &AppModel, size: Vec2, scale: f32) -> Vec<u8> {
    let ctx = egui::Context::default();
    crate::theme::install(&ctx);
    let mut font = ColorImage::default();
    let mut local = UiLocal::default();
    let mut last = None;
    for frame in 0..4 {
        let mut input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)), time: Some(f64::from(frame)), ..Default::default() };
        input.viewports.entry(egui::ViewportId::ROOT).or_default().native_pixels_per_point = Some(scale);
        let output = ctx.run(input, |ctx| super::show(ctx, model, &mut local, &mut Vec::new()));
        for (id, delta) in &output.textures_delta.set {
            assert_eq!(*id, TextureId::default(), "only the fonts have a texture");
            let ImageData::Color(image) = &delta.image;
            match delta.pos {
                None => font = (**image).clone(),
                Some([x, y]) => {
                    for row in 0..image.size[1] {
                        let to = (y + row) * font.size[0] + x;
                        font.pixels[to..to + image.size[0]].copy_from_slice(&image.pixels[row * image.size[0]..][..image.size[0]]);
                    }
                }
            }
        }
        last = Some(output);
    }
    let output = last.expect("a frame");
    let (width, height) = ((size.x * scale) as usize, (size.y * scale) as usize);
    let mut pixels = vec![[0.0f32; 3]; width * height];
    for part in ctx.tessellate(output.shapes, output.pixels_per_point) {
        let Primitive::Mesh(mesh) = part.primitive else { panic!("a paint callback has no picture") };
        for corners in mesh.indices.chunks_exact(3) {
            let corners = [0, 1, 2].map(|i| mesh.vertices[corners[i] as usize]);
            triangle(&mut pixels, (width, height), &font, part.clip_rect * output.pixels_per_point, corners, output.pixels_per_point);
        }
    }
    let mut out = format!("P6\n{width} {height}\n255\n").into_bytes();
    out.extend(pixels.iter().flatten().map(|value| value.round().clamp(0.0, 255.0) as u8));
    out
}

fn triangle(pixels: &mut [[f32; 3]], (width, height): (usize, usize), font: &ColorImage, clip: Rect, corners: [Vertex; 3], scale: f32) {
    let at = corners.map(|corner| corner.pos * scale);
    let edge = |a: Pos2, b: Pos2, p: Pos2| (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
    let area = edge(at[0], at[1], at[2]);
    if area == 0.0 {
        return;
    }
    let bounds = Rect::from_points(&at).intersect(clip);
    let rows = bounds.top().floor().max(0.0) as usize..(bounds.bottom().ceil().max(0.0) as usize).min(height);
    let columns = bounds.left().floor().max(0.0) as usize..(bounds.right().ceil().max(0.0) as usize).min(width);
    // Of two triangles that share an edge only one takes a pixel centre on it.
    let takes = |weight: f32, a: Pos2, b: Pos2| weight > 0.0 || weight == 0.0 && ((b.y - a.y) * area.signum() < 0.0 || b.y == a.y && (b.x - a.x) * area.signum() > 0.0);
    for y in rows {
        for x in columns.clone() {
            let p = Pos2::new(x as f32 + 0.5, y as f32 + 0.5);
            let weights = [(1, 2), (2, 0), (0, 1)].map(|(a, b)| (edge(at[a], at[b], p) / area, at[a], at[b]));
            if !clip.contains(p) || !weights.iter().all(|&(weight, a, b)| takes(weight, a, b)) {
                continue;
            }
            let mix = |of: &dyn Fn(&Vertex) -> f32| (0..3).map(|i| weights[i].0 * of(&corners[i])).sum::<f32>();
            let texel = sample(font, mix(&|v| v.uv.x), mix(&|v| v.uv.y));
            let color: [f32; 4] = std::array::from_fn(|i| mix(&|v| f32::from(v.color.to_array()[i])) * texel[i] / 255.0);
            for (to, from) in pixels[y * width + x].iter_mut().zip(color) {
                *to = from + *to * (1.0 - color[3] / 255.0);
            }
        }
    }
}

fn sample(font: &ColorImage, u: f32, v: f32) -> [f32; 4] {
    let [width, height] = font.size;
    let (x, y) = (u * width as f32 - 0.5, v * height as f32 - 0.5);
    let texel = |x: f32, y: f32| -> Color32 { font.pixels[(y.clamp(0.0, height as f32 - 1.0) as usize) * width + x.clamp(0.0, width as f32 - 1.0) as usize] };
    let (left, top) = (x.floor(), y.floor());
    let (right, low) = (x - left, y - top);
    let four = [(left, top, (1.0 - right) * (1.0 - low)), (left + 1.0, top, right * (1.0 - low)), (left, top + 1.0, (1.0 - right) * low), (left + 1.0, top + 1.0, right * low)];
    std::array::from_fn(|i| four.iter().map(|&(x, y, share)| f32::from(texel(x, y).to_array()[i]) * share).sum())
}
