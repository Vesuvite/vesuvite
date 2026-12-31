use super::*;

/// One coordinate axis of a single-texel `Image` or `TypedBuffer` address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::v2) enum CoordAxis {
    Affine {
        base: Option<ValueId>,
        strides: [u64; 3],
        constant: u64,
        wave_lane: bool,
    },
    Checkerboard {
        base: Option<ValueId>,
        dim: u8,
        parity_dim: u8,
        parity_base: Option<ValueId>,
        xor_bit: u64,
    },
}

/// Affine per-lane byte address or injective texel coordinate tuple inside one view, both agreed by the guest wave for one visit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::v2) enum LaneKey {
    Byte {
        descriptor: Option<ValueId>,
        base: Option<ValueId>,
        strides: [u64; 3],
        dims: [u64; 3],
        constant: u64,
        bytes: u64,
        wave_lane: bool,
    },
    Texel {
        descriptor: Option<ValueId>,
        dims: [u64; 3],
        guest_lanes: u64,
        coords: [Option<CoordAxis>; 3],
    },
}

impl LaneKey {
    /// Collapse a contiguous 1D/2D/3D stride layout into one flat `(stride, lanes)` progression when exact.
    fn flat_1d_parts(strides: [u64; 3], dims: [u64; 3]) -> Option<(u64, u64)> {
        let mut active: Vec<(u64, u64)> = (0..3)
            .filter(|&d| dims[d] > 1)
            .map(|d| (strides[d], dims[d]))
            .collect();
        if active.is_empty() {
            return None;
        }
        active.sort_by_key(|&(s, _)| s);
        let s = active[0].0;
        if s == 0 {
            return None;
        }
        let mut lanes = active[0].1;
        for &(next_s, next_d) in &active[1..] {
            if next_s != s.checked_mul(lanes)? {
                return None;
            }
            lanes = lanes.checked_mul(next_d)?;
        }
        Some((s, lanes))
    }

    /// True when no two distinct coordinates in `dims` overlap intervals `[constant, constant + bytes)` vs `[other_const, other_const + other_bytes)`.
    fn strides_disjoint(
        strides: [u64; 3],
        dims: [u64; 3],
        c_self: u64,
        b_self: u64,
        c_other: u64,
        b_other: u64,
    ) -> bool {
        if let Some((s, lanes)) = Self::flat_1d_parts(strides, dims) {
            let s = i128::from(s);
            let delta = i128::from(c_self) - i128::from(c_other);
            let lo = (delta - i128::from(b_other)).div_euclid(s) + 1;
            let hi = -(-(delta + i128::from(b_self))).div_euclid(s) - 1;
            let far = i128::from(lanes) - 1;
            let (lo, hi) = (lo.max(-far), hi.min(far));
            return lo > hi || (lo == 0 && hi == 0);
        }
        let mut active: Vec<(i128, i128)> = (0..3)
            .filter(|&d| dims[d] > 1)
            .map(|d| (i128::from(strides[d]), i128::from(dims[d])))
            .collect();
        if active.is_empty() || active.iter().any(|&(s, _)| s == 0) {
            return false;
        }
        active.sort_by_key(|&(s, _)| s);
        let mut spans = vec![0i128; active.len()];
        let mut acc = 0i128;
        for (i, &(s, d)) in active.iter().enumerate() {
            spans[i] = acc;
            acc += (d - 1) * s;
        }
        fn has_nonzero_hit(
            active: &[(i128, i128)],
            spans: &[i128],
            idx: usize,
            delta: i128,
            lo_b: i128,
            hi_b: i128,
            nonzero: bool,
        ) -> Option<bool> {
            let (s, d) = active[idx];
            let span = spans[idx];
            let far = d - 1;
            let lo = ((delta - lo_b - span).div_euclid(s) + 1).max(-far);
            let hi = (-(-(delta + hi_b + span)).div_euclid(s) - 1).min(far);
            if lo > hi {
                return Some(false);
            }
            if hi - lo >= 8 {
                return None;
            }
            if idx == 0 {
                return Some(if nonzero { true } else { lo < 0 || hi > 0 });
            }
            for k in lo..=hi {
                if has_nonzero_hit(active, spans, idx - 1, delta - k * s, lo_b, hi_b, nonzero || k != 0)? {
                    return Some(true);
                }
            }
            Some(false)
        }
        let delta = i128::from(c_self) - i128::from(c_other);
        has_nonzero_hit(&active, &spans, active.len() - 1, delta, i128::from(b_other), i128::from(b_self), false)
            == Some(false)
    }

    /// The wave-uniform descriptor and base values whose loop-invariance F537 requires for cross-visit disjointness.
    pub(super) fn visit_values(&self) -> impl Iterator<Item = ValueId> {
        let mut out = [None; 7];
        match *self {
            Self::Byte { descriptor, base, .. } => (out[0], out[1]) = (descriptor, base),
            Self::Texel { descriptor, coords, .. } => {
                out[0] = descriptor;
                for (k, c) in coords.into_iter().enumerate() {
                    (out[1 + 2 * k], out[2 + 2 * k]) = match c {
                        Some(CoordAxis::Affine { base, .. }) => (base, None),
                        Some(CoordAxis::Checkerboard { base, parity_base, .. }) => (base, parity_base),
                        None => (None, None),
                    };
                }
            }
        }
        out.into_iter().flatten()
    }

    /// `disjoint` for texels of two views that name the same texel of one image or no common one at all: a dispatch may not use two
    /// images that share memory, and views of one image keep its texel grid or name another level or slice.
    pub(in crate::v2) fn disjoint_texels(self, other: Self) -> bool {
        let bare = |key| match key {
            Self::Texel { dims, guest_lanes, coords, .. } => Some(Self::Texel { descriptor: None, dims, guest_lanes, coords }),
            Self::Byte { .. } => None,
        };
        bare(self).zip(bare(other)).is_some_and(|(a, b)| a.disjoint(&b))
    }

    /// No two distinct lanes touch a common byte or texel through `self` and `other`.
    pub(in crate::v2) fn disjoint(&self, other: &Self) -> bool {
        match (*self, *other) {
            (
                Self::Byte {
                    descriptor: d1,
                    base: b1,
                    strides: s1,
                    dims: dm1,
                    constant: c1,
                    bytes: by1,
                    wave_lane: w1,
                },
                Self::Byte {
                    descriptor: d2,
                    base: b2,
                    strides: s2,
                    dims: dm2,
                    constant: c2,
                    bytes: by2,
                    wave_lane: w2,
                },
            ) => {
                d1 == d2
                    && b1 == b2
                    && s1 == s2
                    && dm1 == dm2
                    && w1 == w2
                    && Self::strides_disjoint(s1, dm1, c1, by1, c2, by2)
            }
            (
                Self::Texel {
                    descriptor: d1,
                    dims: dm1,
                    guest_lanes: g1,
                    coords: cs1,
                },
                Self::Texel {
                    descriptor: d2,
                    dims: dm2,
                    guest_lanes: g2,
                    coords: cs2,
                },
            ) => {
                if d1 != d2 || dm1 != dm2 || g1 != g2 {
                    return false;
                }
                let mut fixed_dims = [false; 3];
                let mut fixed_wave = false;
                for k in 0..3 {
                    if let (
                        Some(CoordAxis::Affine { base: b1, strides: s1, constant: c1, wave_lane: w1 }),
                        Some(CoordAxis::Affine { base: b2, strides: s2, constant: c2, wave_lane: w2 }),
                    ) = (cs1[k], cs2[k])
                    {
                        if b1 != b2 || s1 != s2 || w1 != w2 {
                            continue;
                        }
                        let eff = if w1 {
                            [g1, 1, 1]
                        } else {
                            [
                                if s1[0] > 0 { dm1[0] } else { 1 },
                                if s1[1] > 0 { dm1[1] } else { 1 },
                                if s1[2] > 0 { dm1[2] } else { 1 },
                            ]
                        };
                        if !Self::strides_disjoint(s1, eff, c1, 1, c2, 1) {
                            continue;
                        }
                        if c1 != c2 {
                            return true;
                        }
                        if w1 {
                            fixed_wave = true;
                        } else {
                            for d in 0..3 {
                                if s1[d] > 0 {
                                    fixed_dims[d] = true;
                                }
                            }
                        }
                    }
                }
                for k in 0..3 {
                    if let (
                        Some(CoordAxis::Checkerboard {
                            base: b1,
                            dim: dim1,
                            parity_dim: pd1,
                            parity_base: pb1,
                            xor_bit: x1,
                        }),
                        Some(CoordAxis::Checkerboard {
                            base: b2,
                            dim: dim2,
                            parity_dim: pd2,
                            parity_base: pb2,
                            xor_bit: x2,
                        }),
                    ) = (cs1[k], cs2[k])
                    {
                        if b1 != b2 || dim1 != dim2 || pd1 != pd2 || pb1 != pb2 || !fixed_dims[usize::from(pd1)] {
                            continue;
                        }
                        if x1 != x2 {
                            return true;
                        }
                        fixed_dims[usize::from(dim1)] = true;
                    }
                }
                fixed_wave || (0..3).all(|d| dm1[d] <= 1 || fixed_dims[d])
            }
            _ => false,
        }
    }
}


pub(super) fn access_bytes(m: &Module, a: &MemAccess) -> Option<u64> {
    // An atomic touches one element: a compare-swap's second operand is the comparand, not more bytes.
    let operands = match a.op {
        MemOp::Atomic { .. } => &a.data.as_slice()[..a.data.as_slice().len().min(1)],
        _ => a.data.as_slice(),
    };
    let bits: u32 = if writes(a) {
        operands
            .iter()
            .map(|d| m.values.get(d.index()).and_then(|v| v.ty.bits()))
            .sum::<Option<u32>>()?
    } else {
        a.result?.bits()?
    };
    (bits > 0).then(|| u64::from(bits.div_ceil(8)))
}

fn is_lds_pair_access(m: &Module, a: &MemAccess) -> bool {
    let ty = match a.op {
        MemOp::Load => a.result,
        MemOp::Store => a.data.as_slice().first().and_then(|d| m.values.get(d.index())).map(|v| v.ty),
        _ => None,
    };
    matches!(a.address, Address::Lds { .. }) && matches!(ty, Some(Ty::V(_, 2)))
}

pub(in crate::v2) fn lane_keys_with(m: &Module, a: &MemAccess, varying: Option<&[bool]>) -> Option<([LaneKey; 2], usize)> {
    if !one_descriptor(m, a, varying) {
        return None;
    }
    let wg = m.workgroup_size.filter(|d| d[0] > 0 && d[1] > 0 && d[2] > 0)?;
    let dims = [u64::from(wg[0]), u64::from(wg[1]), u64::from(wg[2])];
    let guest_lanes = u64::from(m.guest.lanes());
    let is_typed_buf = a.format.is_some()
        || a.descriptor.is_some_and(|d| {
            matches!(m.values.get(d.index()).map(|v| v.ty), Some(Ty::Desc(DescKind::TypedBuffer)))
        });
    match &a.address {
        Address::Image { coords, offset: None, .. }
            if is_image_texture(m, a)
                && matches!(a.op, MemOp::Image(ImageOp::Load { .. } | ImageOp::Store { .. }) | MemOp::Atomic { .. })
                && !coords.is_empty() =>
        {
            let mut axes = [None; 3];
            for (slot, &c) in coords.iter().take(3).enumerate() {
                axes[slot] = texel_coord(m, c, dims, a.lanes.0, varying);
            }
            let key = LaneKey::Texel { descriptor: a.descriptor, dims, guest_lanes, coords: axes };
            return key.disjoint(&key).then_some(([key, key], 1));
        }
        Address::Offset { index: Some(i), offset: None, soffset: None, constant: 0 } if is_typed_buf => {
            let axis = texel_coord(m, *i, dims, a.lanes.0, varying)?;
            let key = LaneKey::Texel { descriptor: a.descriptor, dims, guest_lanes, coords: [Some(axis), None, None] };
            return key.disjoint(&key).then_some(([key, key], 1));
        }
        _ => {}
    }
    let total_bytes = access_bytes(m, a)?;
    let (base_id, offsets, count, elem_bytes) = match &a.address {
        Address::Lds { address, offsets } if is_lds_pair_access(m, a) => {
            if total_bytes % 2 != 0 || total_bytes == 0 {
                return None;
            }
            (*address, [i64::from(offsets[0]), i64::from(offsets[1])], 2usize, total_bytes / 2)
        }
        Address::Lds { address, offsets: [offset, 0] } => (*address, [i64::from(*offset), 0], 1usize, total_bytes),
        Address::Offset { index: None, offset: Some(o), soffset: None, constant } => {
            (*o, [i64::from(*constant), 0], 1usize, total_bytes)
        }
        Address::Pointer { address, offset: None, constant } => (*address, [i64::from(*constant), 0], 1usize, total_bytes),
        _ => return None,
    };
    let aff = linear(m, base_id, dims, a.lanes.0, varying, 12)?;
    if !aff.has_lane() {
        return None;
    }
    let eff_dims = if aff.wave_lane { [guest_lanes, 1, 1] } else { dims };
    let span = aff.max_lane_span(dims, guest_lanes)?;
    let make = |off: i64| -> Option<LaneKey> {
        let constant = aff.constant.checked_add_signed(off)?;
        let max_end = span.checked_add_signed(off)?.checked_add(elem_bytes)?;
        if max_end > (1 << 32) {
            return None;
        }
        if let Some(b) = aff.base
            && let Some((_, hi)) = value_range(m, b, 10)
            && hi.checked_add(max_end)? > (1 << 32)
        {
            return None;
        }
        Some(LaneKey::Byte {
            descriptor: a.descriptor,
            base: aff.base,
            strides: aff.strides,
            dims: eff_dims,
            constant,
            bytes: elem_bytes,
            wave_lane: aff.wave_lane,
        })
    };
    let k0 = make(offsets[0])?;
    let k1 = if count == 2 { make(offsets[1])? } else { k0 };
    Some(([k0, k1], count))
}

#[cfg(test)]
#[cfg(test)]
pub(in crate::v2) fn lane_key(m: &Module, a: &MemAccess) -> Option<LaneKey> {
    lane_keys_with(m, a, None).and_then(|(ks, n)| (n == 1).then_some(ks[0]))
}

pub(super) fn keys_disjoint(a: &([LaneKey; 2], usize), b: &([LaneKey; 2], usize)) -> bool {
    a.0[..a.1].iter().all(|x| b.0[..b.1].iter().all(|y| x.disjoint(y)))
}


/// 4-byte-word-aligned byte span `[lo, hi)` any invocation of the workgroup can touch through an LDS access,
/// when no address wraps. Rounding outward to the backing `u32` LDS word boundaries ensures adjacent sub-dword
/// (`u8`/`u16`) or unaligned accesses sharing a single `lds[dword]` element are never treated as disjoint.
pub(in crate::v2) fn lds_span(m: &Module, a: &MemAccess) -> Option<(u64, u64)> {
    let Address::Lds { address, offsets } = a.address else {
        return None;
    };
    let (lo, hi) = value_range(m, address, 12)?;
    let bytes = access_bytes(m, a)?;
    // `ds_read2`/`ds_write2` carry a two-element vector, one element at each offset (as G emits them).
    let ty = match a.op {
        MemOp::Load => a.result,
        MemOp::Store => a.data.as_slice().first().and_then(|d| m.values.get(d.index())).map(|v| v.ty),
        _ => None,
    };
    let (first, last, size) = if matches!(ty, Some(Ty::V(_, 2))) {
        (offsets[0].min(offsets[1]), offsets[0].max(offsets[1]), bytes / 2)
    } else {
        (offsets[0], offsets[0], bytes)
    };
    let end = hi + u64::from(last) + size;
    if end > 1 << 32 {
        return None;
    }
    let lo_aligned = (lo + u64::from(first)) & !3;
    let hi_aligned = (end + 3) & !3;
    Some((lo_aligned, hi_aligned))
}

