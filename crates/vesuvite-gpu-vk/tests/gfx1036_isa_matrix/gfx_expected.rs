use super::{
    gfx_opcodes::{
        MED3_CASES, PKRTZ_INPUTS, SAMPLE_D_CL_TEXEL, SAMPLE_D_TEXEL, SIDE, dmask, has,
        mip_texel_base, texel_value,
    },
    types::*,
};

fn exact_half(x: f32) -> u32 {
    let bits = x.to_bits();
    assert!(x.is_normal() && (2f32.powi(-14)..=65504.0).contains(&x) && bits & 0x1fff == 0);
    (bits - (112 << 23)) >> 13
}

fn f32_to_f16_rtz(bits: u32) -> u32 {
    let sign = (bits >> 16) & 0x8000;
    let abs = bits & 0x7fff_ffff;
    assert!((0x3880_0000..0x4780_0000).contains(&abs));
    sign | ((abs - 0x3800_0000) >> 13)
}

fn sampled_color(key: &CellKey, x: u32, y: u32, color: &mut [u32; 4]) {
    if key.name == "image_get_lod" {
        color[0] = 1f32.to_bits();
        color[1] = 2f32.to_bits();
        return;
    }
    let mip = match key.name.as_str() {
        "image_sample_b" => 1,
        "image_sample_d" => {
            if matches!(x & 3, 1 | 2) {
                2
            } else {
                1
            }
        }
        "image_sample_d_cl" => {
            if (x & 3) == 0 {
                1
            } else {
                2
            }
        }
        _ => unreachable!(),
    };
    let layer = if has(key, "CUBE") {
        4
    } else if has(key, "2D_ARRAY") {
        1
    } else {
        0
    };
    let (tx, ty) = match key.name.as_str() {
        "image_sample_b" => (x / 2, y / 2),
        "image_sample_d" | "image_sample_d_cl" => {
            if mip == 2 {
                SAMPLE_D_CL_TEXEL
            } else {
                SAMPLE_D_TEXEL
            }
        }
        _ => unreachable!(),
    };
    let value = |ch: u32| texel_value(mip, layer, tx, ty, ch);
    let mask = dmask(key);
    if has(key, "d16") {
        assert_eq!(mask, 3);
        color[0] = exact_half(value(0)) | (exact_half(value(1)) << 16);
    } else {
        for (dst, ch) in (0..4).filter(|&ch| mask >> ch & 1 != 0).enumerate() {
            color[dst] = value(ch).to_bits();
        }
    }
}

fn covered_color(case: &GraphicsCase, x: u32, y: u32) -> [u32; 4] {
    let key = &case.key;
    let name = key.name.as_str();
    let mut color = [0.25f32, 0.5, 0.75, 1.].map(f32::to_bits);
    if case.tested.stage == HwStage::Ms {
        return [0x0020_0400, 0x51a7_0001, 0, 4f32.to_bits()];
    }
    if name == "s_swappc_b64" {
        return std::array::from_fn(|i| {
            u32::from_le_bytes(
                case.vertex_input.bytes[i * 4..i * 4 + 4]
                    .try_into()
                    .unwrap(),
            )
        });
    }
    if case.tested.stage == HwStage::Vs {
        return [0, 0, 0, 4f32.to_bits()];
    }
    match name {
        "v_interp_mov_f32" => color[0] = 4f32.to_bits(),
        "exp" if has(key, "null") => return case.clear_color,
        "exp" => {}
        "v_interp_p1_f32" | "v_interp_p2_f32" | "v_interp_p1ll_f16" | "v_interp_p2_f16" => {
            let val = (x as f32 + 0.5 + 2.0 * (y as f32 + 0.5)) / 16.;
            color[0] = if name.ends_with("f16") {
                exact_half(val)
            } else {
                val.to_bits()
            };
        }
        "s_not_b64" => {
            color[0] = !0x0123_4567;
            color[1] = !0x89ab_cdef;
        }
        "s_cmp_lg_u64" => {
            let lhs = 0x89ab_cdef_0123_4567_u64;
            let mut acc = 0u32;
            for rhs_hi in [0x19ab_cdef_u64, 0x89ab_cdef_u64, 0xf9ab_cdef_u64] {
                let rhs = (rhs_hi << 32) | 0x0123_4567_u64;
                acc = (acc << 1) | u32::from(lhs != rhs);
            }
            color[0] = acc;
        }
        "v_cvt_pkrtz_f16_f32" => {
            color[0] = f32_to_f16_rtz(PKRTZ_INPUTS[0]) | (f32_to_f16_rtz(PKRTZ_INPUTS[1]) << 16);
        }
        "v_med3_f16" => color[0] = MED3_CASES[(x & 3) as usize].1,
        "v_cmpx_eq_u64" => {
            if x & 1 != 0 {
                return case.clear_color;
            }
        }
        "v_cmpx_eq_f16" | "v_cmpx_ge_f16" | "v_cmpx_lt_f16" => {
            let keep = match name {
                "v_cmpx_eq_f16" => (x & 3) == 1,
                "v_cmpx_ge_f16" => (x & 3) <= 1,
                "v_cmpx_lt_f16" => (x & 3) > 1,
                _ => unreachable!(),
            };
            if !keep {
                return case.clear_color;
            }
        }
        "image_sample_b" | "image_sample_d" | "image_sample_d_cl" | "image_get_lod" => {
            sampled_color(key, x, y, &mut color)
        }
        _ => unreachable!("unrecognized PS case {key:?}"),
    }
    color
}

pub fn analytical_expected_pixels(case: &GraphicsCase) -> Vec<ExpectedPixel> {
    let null = has(&case.key, "null");
    let mut pixels = Vec::new();
    for y in 0..case.height {
        for x in 0..case.width {
            // Exclude diagonal pixel centers except for null-export where every pixel must stay clear.
            if !null && x + y + 1 == SIDE {
                continue;
            }
            let inside = x + y + 1 < SIDE;
            pixels.push(ExpectedPixel {
                x,
                y,
                color: if inside && !null {
                    covered_color(case, x, y)
                } else {
                    case.clear_color
                },
                channel_mask: 15,
                depth_bits: case
                    .depth_attachment
                    .then_some(if inside { 0.25f32 } else { 1f32 }.to_bits()),
            });
        }
    }
    pixels
}

fn expected_words(case: &GraphicsCase, mut visit: impl FnMut(RegionName, u32, u8, u32)) {
    for pixel in &case.expected_pixels {
        let lane = pixel.y * case.width + pixel.x;
        for (i, &value) in pixel.color.iter().enumerate() {
            if pixel.channel_mask >> i & 1 != 0 {
                visit(RegionName::ColorTarget, lane, i as u8, value);
            }
        }
        if let Some(depth) = pixel.depth_bits {
            visit(RegionName::DepthTarget, lane, 0, depth);
        }
        if has(&case.key, "null") && pixel.x + pixel.y + 1 != SIDE {
            visit(
                RegionName::Output,
                lane,
                0,
                if pixel.x + pixel.y + 1 < SIDE {
                    COMPLETION_SENTINEL
                } else {
                    0
                },
            );
        }
    }
}

fn offset(region: RegionName, lane: u32, component: u8) -> u32 {
    let stride = if region == RegionName::ColorTarget {
        16
    } else {
        4
    };
    lane * stride + 4 * u32::from(component)
}

pub(super) fn graphics_observations(case: &GraphicsCase) -> Vec<Observation> {
    let mut out = Vec::new();
    expected_words(case, |region, lane, component, _| {
        out.push(Observation {
            id: match region {
                RegionName::ColorTarget => "color",
                RegionName::DepthTarget => "depth",
                RegionName::Output => "completion",
                _ => unreachable!(),
            }
            .into(),
            region,
            lane: lane as u16,
            component,
            byte_offset: offset(region, lane, component),
            kind: ValueKind::Bits32,
            precision: PrecisionRule::ExactBits,
            mask: u32::MAX.into(),
        });
    });
    out
}

pub fn verify_graphics_readback(case: &GraphicsCase, actual: &Readback) -> Vec<String> {
    let mut errors = Vec::new();
    let pixels = (case.width * case.height) as usize;
    for (region, needed) in [
        (RegionName::ColorTarget, true),
        (RegionName::DepthTarget, case.depth_attachment),
        (RegionName::Output, has(&case.key, "null")),
    ] {
        if !needed {
            continue;
        }
        let len = actual.regions.get(&region).map(Vec::len);
        let expected = if region == RegionName::ColorTarget {
            16
        } else {
            4
        } * pixels;
        if len != Some(expected) {
            errors.push(format!("{region:?} expected {expected} bytes, got {len:?}"));
        }
    }
    if case.expected_pixels.is_empty() {
        errors.push("empty graphics oracle".into());
    }
    if !errors.is_empty() {
        return errors;
    }
    expected_words(case, |region, lane, component, expected| {
        let at = offset(region, lane, component) as usize;
        let got = u32::from_le_bytes(actual.regions[&region][at..at + 4].try_into().unwrap());
        if got != expected {
            errors.push(format!(
                "{region:?} ({},{}) channel {component} expected {expected:#010x}, got {got:#010x}",
                lane % case.width,
                lane / case.width
            ));
        }
    });
    errors
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx_opcodes::fixtures;

    fn pixel(case: &GraphicsCase, x: u32, y: u32) -> &ExpectedPixel {
        case.expected_pixels
            .iter()
            .find(|p| (p.x, p.y) == (x, y))
            .unwrap()
    }

    fn f32_to_f16_rne(bits: u32) -> u32 {
        let sign = (bits >> 16) & 0x8000;
        let abs = bits & 0x7fff_ffff;
        assert!((0x3880_0000..0x4780_0000).contains(&abs));
        let rebased = abs - 0x3800_0000;
        let lsb = (rebased >> 13) & 1;
        sign | ((rebased + 0x0fff + lsb) >> 13)
    }

    #[test]
    fn interior_quads_and_exterior_match_exact_bits() {
        let mut images = 0;
        for c in fixtures() {
            let null = has(&c.key, "null");
            assert_eq!(c.expected_pixels.len(), if null { 256 } else { 240 });
            if null {
                for y in 0..SIDE {
                    for x in 0..SIDE {
                        assert_eq!(pixel(&c, x, y).color, c.clear_color);
                    }
                }
            }
            for (x, y) in [(2, 2), (4, 3), (3, 4), (5, 5)] {
                for yy in [y & !1, y | 1] {
                    for xx in [x & !1, x | 1] {
                        assert_eq!(pixel(&c, xx, yy).channel_mask, 15);
                    }
                }
            }
            let p = pixel(&c, 2, 2);
            let q = pixel(&c, 3, 4);
            let r = pixel(&c, 4, 3);
            let s = pixel(&c, 5, 5);
            assert_eq!(pixel(&c, 14, 14).color, c.clear_color);
            if c.depth_attachment {
                assert_eq!(p.depth_bits, Some(0x3e80_0000));
                assert_eq!(pixel(&c, 14, 14).depth_bits, Some(0x3f80_0000));
            }
            match c.key.name.as_str() {
                "v_interp_mov_f32" => assert_eq!(p.color[0], 0x4080_0000),
                "v_interp_p1_f32" | "v_interp_p2_f32" => {
                    assert_eq!([p.color[0], q.color[0]], [0x3ef0_0000, 0x3f48_0000])
                }
                "v_interp_p1ll_f16" | "v_interp_p2_f16" => {
                    assert_eq!([p.color[0], q.color[0]], [0x3780, 0x3a40])
                }
                "v_cvt_pkrtz_f16_f32" => {
                    assert_eq!(p.color[0], 0xbc00_3c00);
                    for bits in PKRTZ_INPUTS {
                        assert_ne!(f32_to_f16_rtz(bits), f32_to_f16_rne(bits));
                    }
                }
                "v_med3_f16" => {
                    assert_eq!(
                        [r.color[0], s.color[0], p.color[0], q.color[0]],
                        [0x3c00, 0x3e00, 0x4000, 0x3800]
                    );
                    for src_idx in 0..3 {
                        assert!(
                            MED3_CASES.iter().any(|(inp, exp)| inp[src_idx] != *exp),
                            "v_med3_f16 must reject passthrough of src{src_idx}"
                        );
                    }
                }
                "s_not_b64" => assert_eq!(p.color[..2], [0xfedc_ba98, 0x7654_3210]),
                "s_cmp_lg_u64" => {
                    assert_eq!(p.color[0], 0b101);
                    let lhs = 0x89ab_cdef_0123_4567_u64;
                    let pairs = [
                        0x19ab_cdef_0123_4567_u64,
                        0x89ab_cdef_0123_4567_u64,
                        0xf9ab_cdef_0123_4567_u64,
                    ];
                    let eval = |pred: fn(u64, u64) -> bool| {
                        pairs
                            .iter()
                            .fold(0u32, |acc, &rhs| (acc << 1) | u32::from(pred(lhs, rhs)))
                    };
                    for alt in [
                        eval(|a, b| a == b),
                        eval(|a, b| a > b),
                        eval(|a, b| a >= b),
                        eval(|a, b| a < b),
                        eval(|a, b| a <= b),
                    ] {
                        assert_ne!(alt, p.color[0]);
                    }
                }
                "v_cmpx_eq_u64" => {
                    assert_ne!(p.color, c.clear_color);
                    assert_eq!(q.color, c.clear_color);
                }
                "v_cmpx_eq_f16" => {
                    assert_eq!(r.color, c.clear_color);
                    assert_ne!(s.color, c.clear_color);
                    assert_eq!(p.color, c.clear_color);
                    assert_eq!(q.color, c.clear_color);
                }
                "v_cmpx_ge_f16" => {
                    assert_ne!(r.color, c.clear_color);
                    assert_ne!(s.color, c.clear_color);
                    assert_eq!(p.color, c.clear_color);
                    assert_eq!(q.color, c.clear_color);
                }
                "v_cmpx_lt_f16" => {
                    assert_eq!(r.color, c.clear_color);
                    assert_eq!(s.color, c.clear_color);
                    assert_ne!(p.color, c.clear_color);
                    assert_ne!(q.color, c.clear_color);
                }
                name if name.starts_with("image_") => {
                    images += 1;
                    if name == "image_get_lod" {
                        assert_eq!(p.color[0], 0x3f80_0000);
                        assert_eq!(p.color[1], 0x4000_0000);
                        assert_ne!(p.color[0], p.color[1]);
                    } else if has(&c.key, "d16") {
                        assert_eq!(p.color[0], 0x4026_4025);
                        assert_ne!(r.color[0], q.color[0]);
                    } else {
                        let image = &c.resources.images[0];
                        let layer = match image.shape {
                            ImageShape::Cube => 4,
                            ImageShape::Dim2DArray => 1,
                            _ => 0,
                        };
                        let check_pixel = |px: &ExpectedPixel, mip: u32, tx: u32, ty: u32| {
                            assert_ne!(tx, ty);
                            let side = SIDE >> mip;
                            let at = 16
                                * (mip_texel_base(mip) * image.depth_or_layers
                                    + layer * side * side
                                    + ty * side
                                    + tx) as usize;
                            for (dst, ch) in (0usize..4)
                                .filter(|&ch| dmask(&c.key) >> ch & 1 != 0)
                                .enumerate()
                            {
                                let start = at + 4 * ch;
                                assert_eq!(
                                    px.color[dst].to_le_bytes(),
                                    image.canonical_texels[start..start + 4]
                                );
                            }
                        };
                        match name {
                            "image_sample_b" => {
                                check_pixel(r, 1, r.x / 2, r.y / 2);
                                assert_ne!(r.color[0], q.color[0]);
                            }
                            "image_sample_d" => {
                                check_pixel(r, 1, SAMPLE_D_TEXEL.0, SAMPLE_D_TEXEL.1);
                                check_pixel(s, 2, SAMPLE_D_CL_TEXEL.0, SAMPLE_D_CL_TEXEL.1);
                                check_pixel(p, 2, SAMPLE_D_CL_TEXEL.0, SAMPLE_D_CL_TEXEL.1);
                                check_pixel(q, 1, SAMPLE_D_TEXEL.0, SAMPLE_D_TEXEL.1);
                                assert_ne!(r.color[0], s.color[0]);
                            }
                            "image_sample_d_cl" => {
                                check_pixel(r, 1, SAMPLE_D_TEXEL.0, SAMPLE_D_TEXEL.1);
                                check_pixel(s, 2, SAMPLE_D_CL_TEXEL.0, SAMPLE_D_CL_TEXEL.1);
                                check_pixel(p, 2, SAMPLE_D_CL_TEXEL.0, SAMPLE_D_CL_TEXEL.1);
                                check_pixel(q, 2, SAMPLE_D_CL_TEXEL.0, SAMPLE_D_CL_TEXEL.1);
                                assert_ne!(r.color[0], s.color[0]);
                                assert_ne!(r.color[0], p.color[0]);
                            }
                            _ => unreachable!(),
                        }
                    }
                }
                _ => {}
            }
        }
        assert_eq!(images, 21);
    }

    #[test]
    fn rotated_fetch_changes_the_flat_value() {
        let mut c = fixtures().find(|c| c.key.name == "s_swappc_b64").unwrap();
        assert_eq!(
            pixel(&c, 2, 2).color,
            [-1f32, -1., 0., 1.].map(f32::to_bits)
        );
        c.vertex_input.bytes.rotate_left(16);
        c.expected_pixels = analytical_expected_pixels(&c);
        assert_eq!(pixel(&c, 2, 2).color, [1f32, -1., 0., 1.].map(f32::to_bits));
    }

    #[test]
    fn verification_detects_missing_regions_and_single_bit_changes() {
        for case in fixtures() {
            let mut read = Readback::default();
            assert!(!verify_graphics_readback(&case, &read).is_empty());
            expected_words(&case, |region, lane, ch, value| {
                let at = offset(region, lane, ch) as usize;
                let bytes = read.regions.entry(region).or_insert_with(|| {
                    vec![
                        0;
                        if region == RegionName::ColorTarget {
                            4096
                        } else {
                            1024
                        }
                    ]
                });
                bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
            });
            assert!(verify_graphics_readback(&case, &read).is_empty());
            for region in read.regions.keys().copied().collect::<Vec<_>>() {
                let mut lanes = vec![34, 238];
                if region == RegionName::ColorTarget && has(&case.key, "null") {
                    lanes.push(8 * SIDE + 7);
                }
                for lane in lanes {
                    let at = offset(region, lane, 0) as usize;
                    read.regions.get_mut(&region).unwrap()[at] ^= 1;
                    assert_eq!(verify_graphics_readback(&case, &read).len(), 1);
                    read.regions.get_mut(&region).unwrap()[at] ^= 1;
                }
                let mut bad = read.clone();
                bad.regions.get_mut(&region).unwrap().pop();
                assert!(!verify_graphics_readback(&case, &bad).is_empty());
            }
        }
    }
}
