//! Pure-Rust RGBA/RGB PNG writer using zlib_rs plus basalt backdrop and premultiplied compositing helpers.

use std::io;
use std::path::Path;

use super::surface::Surface;
use super::tokens::{OBSIDIAN_800, OBSIDIAN_900, OBSIDIAN_950};

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(kind);
    png.extend(data);
    let crc = crc32(&png[start..]);
    png.extend(crc.to_be_bytes());
}

fn encode_png(w: u32, h: u32, color_type: u8, raw: &[u8]) -> io::Result<Vec<u8>> {
    if w == 0 || h == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "zero PNG dimension"));
    }
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::with_capacity(13);
    header.extend(w.to_be_bytes());
    header.extend(h.to_be_bytes());
    header.extend([8, color_type, 0, 0, 0]);
    chunk(&mut png, b"IHDR", &header);
    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, rc) = zlib_rs::compress_slice(&mut compressed, raw, zlib_rs::DeflateConfig::new(6));
    if rc != zlib_rs::ReturnCode::Ok {
        return Err(io::Error::other(format!("zlib_rs compress failed: {rc:?}")));
    }
    chunk(&mut png, b"IDAT", idat);
    chunk(&mut png, b"IEND", &[]);
    Ok(png)
}

fn write_bytes(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, bytes)
}

/// Reinterprets a slice of [u8; 4] pixels as a flat RGBA byte slice.
pub fn pixels_as_bytes(px: &[[u8; 4]]) -> &[u8] {
    // SAFETY: [u8; 4] has alignment 1, size 4, and no padding bytes.
    unsafe { std::slice::from_raw_parts(px.as_ptr().cast::<u8>(), px.len() * 4) }
}

/// Writes an 8-bit RGBA PNG (color type 6) compressed at zlib level 6.
pub fn write_rgba(path: &Path, w: u32, h: u32, rgba: &[u8]) -> io::Result<()> {
    let row_bytes = (w as usize).saturating_mul(4);
    let need = row_bytes.saturating_mul(h as usize);
    if rgba.len() < need {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "rgba buffer shorter than w*h*4"));
    }
    let mut raw = Vec::with_capacity((row_bytes + 1).saturating_mul(h as usize));
    for y in 0..h as usize {
        raw.push(0);
        raw.extend_from_slice(&rgba[y * row_bytes..(y + 1) * row_bytes]);
    }
    let png = encode_png(w, h, 6, &raw)?;
    write_bytes(path, &png)
}

/// Writes an 8-bit RGB PNG (color type 2), accepting either packed RGB (w*h*3) or RGBA (w*h*4) input.
pub fn write_rgb(path: &Path, w: u32, h: u32, pixels: &[u8]) -> io::Result<()> {
    let count = (w as usize).saturating_mul(h as usize);
    let row_rgb = (w as usize).saturating_mul(3);
    let mut raw = Vec::with_capacity((row_rgb + 1).saturating_mul(h as usize));
    if pixels.len() == count.saturating_mul(3) {
        for y in 0..h as usize {
            raw.push(0);
            raw.extend_from_slice(&pixels[y * row_rgb..(y + 1) * row_rgb]);
        }
    } else if pixels.len() >= count.saturating_mul(4) {
        let row_rgba = (w as usize).saturating_mul(4);
        for y in 0..h as usize {
            raw.push(0);
            for p in pixels[y * row_rgba..(y + 1) * row_rgba].chunks_exact(4) {
                raw.extend_from_slice(&p[..3]);
            }
        }
    } else {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "pixel buffer shorter than w*h*3"));
    }
    let png = encode_png(w, h, 2, &raw)?;
    write_bytes(path, &png)
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    (f32::from(a) + (f32::from(b) - f32::from(a)) * t).round().clamp(0.0, 255.0) as u8
}

/// Generates the artboard volcanic basalt gradient (#090B0C -> #0E1113 -> #1B2125) as opaque RGBA pixels.
pub fn backdrop(w: u32, h: u32) -> Vec<[u8; 4]> {
    let mut out = vec![[0u8; 4]; (w as usize).saturating_mul(h as usize)];
    let denom_x = (w.saturating_sub(1)).max(1) as f32;
    let denom_y = (h.saturating_sub(1)).max(1) as f32;
    let c0 = OBSIDIAN_950.0;
    let c1 = OBSIDIAN_900.0;
    let c2 = OBSIDIAN_800.0;
    for y in 0..h as usize {
        let ty = y as f32 / denom_y;
        for x in 0..w as usize {
            let tx = x as f32 / denom_x;
            let t = (tx * 0.35 + ty * 0.65).clamp(0.0, 1.0);
            let (a, b, u) = if t < 0.5 { (c0, c1, t * 2.0) } else { (c1, c2, (t - 0.5) * 2.0) };
            out[y * w as usize + x] = [lerp_u8(a[0], b[0], u), lerp_u8(a[1], b[1], u), lerp_u8(a[2], b[2], u), 255];
        }
    }
    out
}

/// Composites a premultiplied Surface over dst (stride dw pixels) at pixel origin at.
pub fn composite_over(dst: &mut [[u8; 4]], dw: u32, src: &Surface, at: (i32, i32)) {
    if dw == 0 || src.w == 0 || src.h == 0 {
        return;
    }
    let dh = (dst.len() / dw as usize) as i32;
    for sy in 0..src.h as i32 {
        let dy = at.1 + sy;
        if dy < 0 || dy >= dh {
            continue;
        }
        let srow = sy as usize * src.w as usize;
        let drow = dy as usize * dw as usize;
        for sx in 0..src.w as i32 {
            let dx = at.0 + sx;
            if dx < 0 || dx >= dw as i32 {
                continue;
            }
            let sp = src.px[srow + sx as usize];
            let sa = sp[3];
            if sa == 0 {
                continue;
            }
            let idx = drow + dx as usize;
            if sa == 255 {
                dst[idx] = sp;
                continue;
            }
            let dp = dst[idx];
            let inv = u16::from(255 - sa);
            let a = (u16::from(sa) + (u16::from(dp[3]) * inv + 127) / 255).min(255) as u8;
            let r = (u16::from(sp[0]) + (u16::from(dp[0]) * inv + 127) / 255).min(u16::from(a)) as u8;
            let g = (u16::from(sp[1]) + (u16::from(dp[1]) * inv + 127) / 255).min(u16::from(a)) as u8;
            let b = (u16::from(sp[2]) + (u16::from(dp[2]) * inv + 127) / 255).min(u16::from(a)) as u8;
            dst[idx] = [r, g, b, a];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_chunks(bytes: &[u8]) -> Vec<([u8; 4], &[u8])> {
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        let mut pos = 8;
        let mut chunks = Vec::new();
        while pos < bytes.len() {
            let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            let kind: [u8; 4] = bytes[pos + 4..pos + 8].try_into().unwrap();
            let data = &bytes[pos + 8..pos + 8 + len];
            let expected_crc = u32::from_be_bytes(bytes[pos + 8 + len..pos + 12 + len].try_into().unwrap());
            assert_eq!(crc32(&bytes[pos + 4..pos + 8 + len]), expected_crc);
            chunks.push((kind, data));
            pos += 12 + len;
        }
        chunks
    }

    #[test]
    fn write_rgba_and_rgb_emit_valid_png_chunks() {
        let dir = std::env::temp_dir().join(format!("vesuvite-png-test-{}", std::process::id()));
        let rgba_path = dir.join("rgba.png");
        let rgb_path = dir.join("rgb.png");
        let px: [[u8; 4]; 4] = [[255, 0, 0, 255], [0, 128, 0, 128], [0, 0, 64, 64], [10, 20, 30, 255]];
        write_rgba(&rgba_path, 2, 2, pixels_as_bytes(&px)).expect("write_rgba");
        write_rgb(&rgb_path, 2, 2, pixels_as_bytes(&px)).expect("write_rgb");

        let rgba_bytes = std::fs::read(&rgba_path).unwrap();
        let chunks = parse_chunks(&rgba_bytes);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].0, *b"IHDR");
        assert_eq!(chunks[0].1[8], 8);
        assert_eq!(chunks[0].1[9], 6);
        assert_eq!(chunks[1].0, *b"IDAT");
        assert_eq!(chunks[2].0, *b"IEND");
        let mut out = vec![0u8; 2 * (1 + 2 * 4)];
        let (decompressed, rc) = zlib_rs::decompress_slice(&mut out, chunks[1].1, zlib_rs::InflateConfig::default());
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        assert_eq!(decompressed[0], 0);
        assert_eq!(&decompressed[1..5], &[255, 0, 0, 255]);

        let rgb_bytes = std::fs::read(&rgb_path).unwrap();
        let rgb_chunks = parse_chunks(&rgb_bytes);
        assert_eq!(rgb_chunks[0].1[9], 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn backdrop_and_composite_over_blend_premultiplied() {
        let mut bg = backdrop(4, 4);
        assert_eq!(bg[0], OBSIDIAN_950.0);
        assert_eq!(bg[15], OBSIDIAN_800.0);
        let mut s = Surface::new(2, 2);
        s.px.fill([128, 0, 0, 128]);
        composite_over(&mut bg, 4, &s, (1, 1));
        assert_eq!(bg[5][3], 255);
        assert!(bg[5][0] >= 128);
    }
}
