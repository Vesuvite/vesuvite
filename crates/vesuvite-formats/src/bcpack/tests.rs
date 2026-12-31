use super::*;

/// The BC7 dictionary as the console's decoder reads it: the word after
/// the widths is pixel 0's index (the widths again in all entries but the
/// first), so set 1 holds only the spilled 32nd word. The old reading
/// (`VSV_BCPACK_OLD_BC7=1`) is the same words one pixel earlier.
#[test]
fn bc7_dictionary_indices_line_up() {
    let (new, old) = (
        Tables::parse_with(BUILTIN, false).unwrap(),
        Tables::parse_with(BUILTIN, true).unwrap(),
    );
    for (k, ((_, ix), (_, was))) in new.bc7.iter().zip(&old.bc7).enumerate() {
        assert!(ix.bits[1] != 0 || ix.ix[1][1..] == [0; 15], "entry {k}: {:?}", ix.ix);
        if k > 0 {
            let widths = i16::from(ix.bits[0]) | i16::from(ix.bits[1]) << 8;
            assert_eq!(ix.ix[0][0], widths, "entry {k}");
        }
        assert_eq!(ix.ix.as_flattened()[1..], was.ix.as_flattened()[..31], "entry {k}");
    }
}

#[test]
fn decode_reuses_thread_local_scratch() {
    let tables = Tables::parse_with(BUILTIN, false).unwrap();
    let src = [0u8; 4096];
    let mut dst = vec![0u8; 16 * 16];
    // Valid-sized empty/short calls or error recovery both exercise scratch resize/reuse cleanly.
    let _ = decode(7, &src, &mut dst, &tables);
    let cap_first = RECORDS.with(|s| s.borrow().capacity());
    assert!(cap_first >= 16 * 32);
    let _ = decode(1, &src, &mut dst[..8 * 8], &tables);
    let cap_second = RECORDS.with(|s| s.borrow().capacity());
    assert_eq!(cap_second, cap_first);
}

fn encode_lane_fragment(
    t: &Tables,
    width: u8,
    shape: u8,
    shrink: u8,
    reset: bool,
    syms: &[u8],
) -> Vec<u8> {
    let group = width - shrink;
    let model = usize::from(group) * 16 + usize::from(shape & 15);
    let mut x = LOW;
    let mut payload = Vec::new();
    for &sym in syms.iter().rev() {
        let b = if sym == 0 {
            0
        } else {
            (8 - sym.leading_zeros()) as usize
        };
        let (f, slot_in_bucket) = if b == 0 {
            (t.freq[model][0] - 1, 1u32)
        } else {
            let f = t.freq[model][b];
            let q = u32::from(sym) - (1u32 << (b - 1));
            (f, t.start[model][b] + q * f)
        };
        let max_x = f << 16;
        while x >= max_x {
            payload.push((x & 0xff) as u8);
            x >>= 8;
        }
        let q = x / f;
        let rem = x % f;
        x = (q << 16) + slot_in_bucket + rem;
    }
    while x > 0 {
        payload.push((x & 0xff) as u8);
        x >>= 8;
    }
    payload.reverse();
    let len = payload.len();
    let long = len > 256;
    let hdr = (shrink << 6) | (u8::from(long) << 5) | (u8::from(reset) << 4) | (shape & 15);
    let mut out = Vec::with_capacity(len + 3);
    out.push(hdr);
    if long {
        let v = len - 257;
        out.push((v & 0xff) as u8);
        out.push(((v >> 8) & 0xff) as u8);
    } else {
        out.push((len - 1) as u8);
    }
    out.extend_from_slice(&payload);
    out
}

fn interleave_lanes(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    per_lane: &[Vec<u8>],
) -> Vec<u8> {
    let mut cursors = vec![0usize; widths.len()];
    let mut stream = Vec::new();
    let mut lanes = [Lane::default(); 16];
    let lanes = &mut lanes[..widths.len()];
    for (lane, &width) in lanes.iter_mut().zip(widths) {
        lane.width = width;
        lane.need = true;
    }
    let full = (1u32 << widths.len()) - 1;
    let (mut pos, mut done) = (0, 0u32);
    while pos < blocks * per {
        let mut taken = 0;
        for (j, lane) in lanes.iter_mut().enumerate() {
            let bit = 1 << j;
            let before = taken;
            if !lane.stalled {
                lane.step(t).unwrap();
            }
            let waiting = lane.out.is_some() && done & bit != 0;
            if lane.need && !waiting && taken < ROUND_BYTES && cursors[j] < per_lane[j].len() {
                let b = per_lane[j][cursors[j]];
                cursors[j] += 1;
                stream.push(b);
                lane.latch = Some(b);
                taken += 1;
            }
            lane.stalled = (lane.need && before >= ROUND_BYTES) || waiting;
            if !lane.stalled && lane.out.take().is_some() {
                done |= bit;
            }
        }
        if done == full {
            pos += 1;
            done = 0;
        }
    }
    stream
}

fn make_bc_stream(t: &Tables, bc: u8, blocks: usize, seed: u64) -> Vec<u8> {
    let (widths, per): (&[u8], usize) = match bc {
        1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
        3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
        4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
        5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
        6 => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
        _ => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
    };
    let valid_ctrl7: Vec<(u8, u8)> = (0u16..512)
        .filter(|&i| t.ctrl7[usize::from(i)] != 0)
        .map(|i| ((i & 31) as u8, ((i >> 5) & 15) as u8))
        .collect();
    let mut rng = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let total = blocks * per;
    let mut lane_syms = vec![vec![0u8; total + 4]; widths.len()];
    for b in 0..blocks {
        let (ctrl_lo, ctrl_hi) = valid_ctrl7[(next_u64() as usize) % valid_ctrl7.len()];
        for p in 0..per {
            let idx = b * per + p;
            for (j, &w) in widths.iter().enumerate() {
                let max_sym = (1u32 << (w + 1)) - 1;
                let mut sym = (next_u64() as u32 & max_sym) as u8;
                if bc == 6 && j == 15 {
                    sym = if p == 0 {
                        (next_u64() % 14) as u8
                    } else {
                        (next_u64() & 31) as u8
                    };
                }
                if bc == 7 && j == 15 {
                    sym = if p == 0 { ctrl_lo } else { ctrl_hi };
                }
                lane_syms[j][idx] = sym;
            }
        }
    }
    let mut per_lane = Vec::with_capacity(widths.len());
    for (j, &w) in widths.iter().enumerate() {
        let mut bytes = Vec::new();
        let split = (total / 2).max(1);
        let shape0 = (next_u64() & 15) as u8;
        let shape1 = (next_u64() & 15) as u8;
        if total > 4 {
            bytes.extend_from_slice(&encode_lane_fragment(
                t,
                w,
                shape0,
                0,
                true,
                &lane_syms[j][..split],
            ));
            bytes.extend_from_slice(&encode_lane_fragment(
                t,
                w,
                shape1,
                0,
                true,
                &lane_syms[j][split..],
            ));
        } else {
            bytes.extend_from_slice(&encode_lane_fragment(
                t,
                w,
                shape0,
                0,
                true,
                &lane_syms[j],
            ));
        }
        per_lane.push(bytes);
    }
    interleave_lanes(t, widths, per, blocks, &per_lane)
}

#[test]
fn lut_helpers_match_reference() {
    for a in 0u8..=255 {
        let half = |v: u8| (0..4).fold(0u8, |acc, k| acc | (v >> (2 * k) & 1) << k);
        let z = |u: u8| i16::from(u >> 1) ^ -i16::from(u & 1);
        let expected = [z(half(a)), z(half(a >> 1))];
        assert_eq!(nibbles(a, false), expected);
        assert_eq!(nibbles(a, true), [expected[1], expected[0]]);
    }
    for a in 0u8..=15 {
        for b in 0u8..=15 {
            let spread = |v: u8| (0..4).fold(0u8, |acc, k| acc | (v >> k & 1) << (2 * k));
            assert_eq!(interleave(a, b), spread(a) | (spread(b) << 1));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_matches_scalar_all_formats() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let tables = Tables::parse_with(BUILTIN, false).unwrap();
    for bc in [1u8, 3, 4, 5, 6, 7] {
        let block = match bc {
            1 | 4 => 8,
            _ => 16,
        };
        let (widths, per): (&[u8], usize) = match bc {
            1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
            3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
            4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
            5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
            6 => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
            _ => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
        };
        let stride = widths.len() * per;
        for blocks in [1usize, 2, 7, 64, 300] {
            let src = make_bc_stream(&tables, bc, blocks, u64::from(bc) * 1000 + blocks as u64);
            let mut rec_scalar = vec![0u8; blocks * stride];
            let mut rec_avx2 = vec![0u8; blocks * stride];
            lanes_scalar(&tables, widths, per, blocks, &src, &mut rec_scalar).unwrap();
            unsafe { lanes_avx2(&tables, widths, per, blocks, &src, &mut rec_avx2) }.unwrap();
            assert_eq!(rec_avx2, rec_scalar, "lanes mismatch bc={bc} blocks={blocks}");

            let mut out_scalar = vec![0u8; blocks * block];
            let mut out_avx2 = vec![0u8; blocks * block];
            let r_s = rec_scalar.chunks_exact(stride);
            let o_s = out_scalar.chunks_exact_mut(block);
            let r_a = rec_avx2.chunks_exact(stride);
            let o_a = out_avx2.chunks_exact_mut(block);
            match bc {
                1 => {
                    plain_scalar(r_s, o_s, &tables.bc1, &BC1, |s| bc1_residual(&tables, s), bc1_pack).unwrap();
                    unsafe { plain_avx2(r_a, o_a, &tables.bc1, &BC1, |s| bc1_residual(&tables, s), bc1_pack) }.unwrap();
                }
                3 => {
                    plain_scalar(r_s, o_s, &tables.bc3, &BC3, |s| bc3_residual(&tables, s), bc3_pack).unwrap();
                    unsafe { plain_avx2(r_a, o_a, &tables.bc3, &BC3, |s| bc3_residual(&tables, s), bc3_pack) }.unwrap();
                }
                4 => {
                    plain_scalar(r_s, o_s, &tables.bc4, &BC4, |s| bc4_residual(&tables, s), bc4_pack).unwrap();
                    unsafe { plain_avx2(r_a, o_a, &tables.bc4, &BC4, |s| bc4_residual(&tables, s), bc4_pack) }.unwrap();
                }
                5 => {
                    plain_scalar(r_s, o_s, &tables.bc5, &BC5, |s| bc5_residual(&tables, s), bc5_pack).unwrap();
                    unsafe { plain_avx2(r_a, o_a, &tables.bc5, &BC5, |s| bc5_residual(&tables, s), bc5_pack) }.unwrap();
                }
                6 => {
                    bc6_impl(r_s, o_s, &tables.bc6, false).unwrap();
                    bc6_impl(r_a, o_a, &tables.bc6, true).unwrap();
                }
                _ => {
                    bc7_impl(r_s, o_s, &tables, false).unwrap();
                    bc7_impl(r_a, o_a, &tables, true).unwrap();
                }
            }
            assert_eq!(out_avx2, out_scalar, "rebuild mismatch bc={bc} blocks={blocks}");

            let mut out_decode = vec![0u8; blocks * block];
            decode(bc, &src, &mut out_decode, &tables).unwrap();
            assert_eq!(out_decode, out_scalar, "decode mismatch bc={bc} blocks={blocks}");
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_handles_truncated_streams_identically() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let tables = Tables::parse_with(BUILTIN, false).unwrap();
    let src = make_bc_stream(&tables, 7, 32, 0xdead_beef);
    let widths: &[u8] = &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4];
    for cut in [0usize, 1, 15, src.len() / 2, src.len().saturating_sub(1)] {
        let mut r_s = vec![0u8; 32 * 32];
        let mut r_a = vec![0u8; 32 * 32];
        let res_s = lanes_scalar(&tables, widths, 2, 32, &src[..cut], &mut r_s);
        let res_a = unsafe { lanes_avx2(&tables, widths, 2, 32, &src[..cut], &mut r_a) };
        assert_eq!(res_a.is_ok(), res_s.is_ok(), "cut={cut}");
        if res_s.is_ok() {
            assert_eq!(r_a, r_s, "cut={cut}");
        }
    }
}
