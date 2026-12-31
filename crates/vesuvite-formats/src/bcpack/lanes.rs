use super::*;

// Lanes.

#[derive(Clone, Copy, Default)]
pub(super) struct Lane {
    pub(super) width: u8,
    phase: u8,
    long: bool,
    reset: bool,
    model: u8,
    pub(super) need: bool,
    pub(super) latch: Option<u8>,
    pub(super) out: Option<u8>,
    pub(super) stalled: bool,
    x: u32,
    left: u32,
}

impl Lane {
    /// One step: take the latched byte (header, length or payload) and
    /// decode at most one symbol.
    pub(super) fn step(&mut self, t: &Tables) -> Result<(), Error> {
        if self.phase != 3 {
            let Some(b) = self.latch.take() else {
                return Ok(());
            };
            self.need = true;
            match self.phase {
                0 => {
                    // The top two bits shrink the alphabet; width >= 3.
                    let group = self.width - (b >> 6);
                    self.model = group * 16 + (b & 15);
                    self.reset = b & 0x10 != 0;
                    self.long = b & 0x20 != 0;
                    self.left = 0;
                    self.phase = 1;
                }
                1 if self.long => {
                    self.left = b.into();
                    self.phase = 2;
                }
                1 => {
                    self.left = u32::from(b) + 1;
                    self.phase = 3;
                }
                _ => {
                    self.left = (u32::from(b) << 8 | self.left) + 257;
                    self.phase = 3;
                }
            }
            return Ok(());
        }
        let mut x = self.x;
        if x < LOW
            && let Some(b) = self.latch.take()
        {
            self.left = self.left.wrapping_sub(1);
            x = x << 8 | u32::from(b);
        }
        self.need = self.left != 0 && self.latch.is_none();
        if x > LOW {
            let freq = &t.freq[usize::from(self.model)];
            let start = &t.start[usize::from(self.model)];
            let slot = x & 0xffff;
            // The bucket: starts are ascending, and 65536 past the model's last.
            let b = bucket_of(t, self.model, slot);
            // Bucket 0 holds symbol 0, which owns slots 1 .. f[0] - 1 (slot 0
            // is never used). Bucket b > 0 holds 2^(b-1) symbols of frequency
            // f[b] from start[b] on; offset and frequency are below 2^16, where
            // the reciprocal divides exactly.
            let (sym, f, rem) = if b == 0 {
                (0, freq[0] - 1, slot.wrapping_sub(1))
            } else {
                let offset = slot - start[b];
                let q = ((u64::from(offset) * t.recip[usize::from(self.model)][b]) >> 32) as u32;
                ((1u32 << (b - 1)) + q, freq[b], offset - q * freq[b])
            };
            self.x = (x >> 16).wrapping_mul(f).wrapping_add(rem);
            self.out = Some(sym as u8);
        } else if self.left != 0 {
            // At exactly 2^24 the lane neither reads nor decodes again; only a
            // lane that has delivered its symbols may end up there.
            self.x = x;
        } else {
            // The fragment ends; a byte read in this step does not reach the carried state.
            self.phase = 0;
            self.need = self.latch.is_none();
            if self.reset {
                self.x = 0;
            }
        }
        Ok(())
    }
}

/// The bucket holding `slot` (below 65536): the last whose start is at or
/// below it. The window table gives the bucket of the window's first slot;
/// later buckets that start inside the window are stepped over.
#[inline]
fn bucket_of(t: &Tables, model: u8, slot: u32) -> usize {
    let start = &t.start[usize::from(model)];
    let mut b = usize::from(t.bucket[usize::from(model)][(slot >> 8) as usize]);
    while start[b + 1] <= slot {
        b += 1;
    }
    b
}

pub(super) fn lanes(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return unsafe { lanes_avx2(t, widths, per, blocks, src, records) };
    }
    lanes_scalar(t, widths, per, blocks, src, records)
}

pub(super) fn lanes_scalar(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<(), Error> {
    let mut lanes = [Lane::default(); 16];
    let lanes = &mut lanes[..widths.len()];
    for (lane, &width) in lanes.iter_mut().zip(widths) {
        lane.width = width;
        lane.need = true;
    }
    let stride = widths.len() * per;
    let full = (1u32 << widths.len()) - 1;
    let (mut pos, mut done, mut idle, mut src_pos) = (0, 0u32, 0, 0usize);
    let mut at = 0;
    while pos < blocks * per {
        let (mut taken, mut moved) = (0, false);
        for (j, lane) in lanes.iter_mut().enumerate() {
            let bit = 1 << j;
            let before = taken;
            if !lane.stalled {
                lane.step(t)?;
            }
            let waiting = lane.out.is_some() && done & bit != 0;
            if lane.need && !waiting && taken < ROUND_BYTES && src_pos < src.len() {
                lane.latch = Some(src[src_pos]);
                src_pos += 1;
                taken += 1;
            }
            lane.stalled = (lane.need && before >= ROUND_BYTES) || waiting;
            if !lane.stalled
                && let Some(sym) = lane.out.take()
            {
                records[at + j * per] = sym;
                done |= bit;
                moved = true;
            }
        }
        if done == full {
            pos += 1;
            at += if pos.is_multiple_of(per) {
                stride - per + 1
            } else {
                1
            };
            done = 0;
            moved = true;
        }
        idle = if taken > 0 || moved { 0 } else { idle + 1 };
        if idle > 3 {
            return Err(Error("the stream ends early or is corrupt"));
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
const PACKUS_SLOT: [usize; 16] = [0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15];

#[cfg(target_arch = "x86_64")]
const SHUF8: [[u8; 16]; 256] = {
    let mut tab = [[0x80u8; 16]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut rank = 0u8;
        let mut i = 0usize;
        while i < 8 {
            if (m >> i) & 1 != 0 {
                tab[m][i] = rank;
                rank += 1;
            }
            i += 1;
        }
        m += 1;
    }
    tab
};

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct Avx2Model16 {
    base_m1_biased: [[i16; 16]; BUCKETS - 1],
    base16: [[u16; 16]; BUCKETS],
    fadj16: [[u16; 16]; BUCKETS],
    inv16: [[u16; 16]; BUCKETS],
    loaded_model: [u8; 16],
}

#[cfg(target_arch = "x86_64")]
impl Avx2Model16 {
    fn new() -> Self {
        Self {
            base_m1_biased: [[i16::MAX; 16]; BUCKETS - 1],
            base16: [[0; 16]; BUCKETS],
            fadj16: [[1; 16]; BUCKETS],
            inv16: [[0; 16]; BUCKETS],
            loaded_model: [0xFF; 16],
        }
    }

    fn sync_lane(&mut self, t: &Tables, lane: usize, model: u8) {
        if self.loaded_model[lane] == model {
            return;
        }
        self.loaded_model[lane] = model;
        let slot = PACKUS_SLOT[lane];
        let m = usize::from(model);
        for b in 0..BUCKETS {
            self.base16[b][slot] = t.base16[m][b];
            self.fadj16[b][slot] = t.fadj16[m][b];
            self.inv16[b][slot] = t.inv16[m][b];
        }
        for k in 0..(BUCKETS - 1) {
            self.base_m1_biased[k][slot] = t.base_m1_biased[m][k];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn keep_lowest_8(m: u16) -> u16 {
    if m.count_ones() <= 8 {
        return m;
    }
    let mut rem = m;
    let mut out = 0u16;
    for _ in 0..8 {
        let low = rem & rem.wrapping_neg();
        out |= low;
        rem ^= low;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mask8_to_epi32(m: u32) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let vm = _mm256_set1_epi32(m as i32);
    _mm256_cmpeq_epi32(_mm256_and_si256(vm, bits), bits)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mask16_to_epi8(m: u16) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    let v = _mm_set1_epi16(m as i16);
    let shuf = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    let bytes = _mm_shuffle_epi8(v, shuf);
    let bits = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    _mm_cmpeq_epi8(_mm_and_si128(bytes, bits), bits)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn lanes_avx2(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<(), Error> {
    use std::arch::x86_64::*;

    let n = widths.len();
    let mut lanes = [Lane::default(); 16];
    for (lane, &width) in lanes[..n].iter_mut().zip(widths) {
        lane.width = width;
        lane.need = true;
    }
    let mut model = Avx2Model16::new();
    let stride = n * per;
    let total = blocks * per;
    let full = (1u32 << n) - 1;
    let all_m = full as u16;
    let hi_m = all_m >> 8;
    let (mut pos, mut done, mut idle, mut src_pos) = (0usize, 0u32, 0u32, 0usize);
    let mut at = 0usize;

    let v_low = _mm256_set1_epi32(LOW as i32);
    let v_one = _mm256_set1_epi32(1);
    let v_zero = _mm256_setzero_si256();
    let v_neg1 = _mm256_set1_epi32(-1);
    let v_ffff = _mm256_set1_epi32(0xFFFF);
    let v_8000 = _mm256_set1_epi16(0x8000u16 as i16);
    let v_valid1 = unsafe { mask8_to_epi32(u32::from(hi_m)) };
    let v_sbase_lut = _mm256_setr_epi8(
        0, 1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0,
        0, 1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0,
    );
    let v_80_128 = _mm_set1_epi8(-128);

    while pos < total {
        let ready = src_pos + ROUND_BYTES <= src.len()
            && lanes[..n].iter().all(|l| {
                l.phase == 3
                    && (l.left >= 2
                        || (l.left == 1 && l.x >= LOW)
                        || (l.left == 0 && l.x > LOW))
            });

        if ready {
            let mut st = [0u32; 16];
            let mut lf = [0u32; 16];
            let mut inb = [0u8; 16];
            let mut outb = [0u8; 16];
            let mut slotb = [0u8; 16];
            let mut stalled_m = 0u16;
            let mut has_latch_m = 0u16;
            let mut has_out_m = 0u16;
            let mut need_m = 0u16;
            for j in 0..n {
                let l = &lanes[j];
                model.sync_lane(t, j, l.model);
                st[j] = l.x;
                lf[j] = l.left;
                if let Some(b) = l.latch {
                    inb[j] = b;
                    has_latch_m |= 1 << j;
                }
                if let Some(s) = l.out {
                    outb[j] = s;
                    has_out_m |= 1 << j;
                }
                if l.stalled {
                    stalled_m |= 1 << j;
                }
                if l.need {
                    need_m |= 1 << j;
                }
                if done & (1 << j) != 0 {
                    slotb[j] = records[at + j * per];
                }
            }
            let mut done_m = done as u16;
            let mut v_state0 = unsafe { _mm256_loadu_si256(st.as_ptr() as *const __m256i) };
            let mut v_state1 = unsafe { _mm256_loadu_si256(st.as_ptr().add(8) as *const __m256i) };
            let mut v_left0 = unsafe { _mm256_loadu_si256(lf.as_ptr() as *const __m256i) };
            let mut v_left1 = unsafe { _mm256_loadu_si256(lf.as_ptr().add(8) as *const __m256i) };
            let mut v_inbuf16 = unsafe { _mm_loadu_si128(inb.as_ptr() as *const __m128i) };
            let mut v_out16 = unsafe { _mm_loadu_si128(outb.as_ptr() as *const __m128i) };
            let mut v_slot16 = unsafe { _mm_loadu_si128(slotb.as_ptr() as *const __m128i) };
            let mut v_slot_even = _mm_setzero_si128();
            let mut has_even = false;

            while pos < total && src_pos + ROUND_BYTES <= src.len() {
                let lt0 = _mm256_cmpeq_epi32(_mm256_srli_epi32(v_state0, 24), v_zero);
                let le0 = _mm256_or_si256(lt0, _mm256_cmpeq_epi32(v_state0, v_low));
                let bad0 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_cmpeq_epi32(v_left0, v_zero), le0),
                    _mm256_and_si256(_mm256_cmpeq_epi32(v_left0, v_one), lt0),
                );
                let lt1 = _mm256_cmpeq_epi32(_mm256_srli_epi32(v_state1, 24), v_zero);
                let le1 = _mm256_or_si256(lt1, _mm256_cmpeq_epi32(v_state1, v_low));
                let bad1 = _mm256_and_si256(
                    v_valid1,
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_cmpeq_epi32(v_left1, v_zero), le1),
                        _mm256_and_si256(_mm256_cmpeq_epi32(v_left1, v_one), lt1),
                    ),
                );
                if _mm256_testz_si256(_mm256_or_si256(bad0, bad1), v_neg1) == 0 {
                    break;
                }

                let active_m = all_m & !stalled_m;
                let can_consume_m = active_m & has_latch_m;
                let v_act0 = unsafe { mask8_to_epi32(u32::from(active_m & 0xFF)) };
                let v_act1 = unsafe { mask8_to_epi32(u32::from((active_m >> 8) & hi_m)) };
                let v_nb0 = _mm256_and_si256(
                    lt0,
                    unsafe { mask8_to_epi32(u32::from(can_consume_m & 0xFF)) },
                );
                let v_nb1 = _mm256_and_si256(
                    lt1,
                    unsafe { mask8_to_epi32(u32::from((can_consume_m >> 8) & hi_m)) },
                );
                let v_in0 = _mm256_cvtepu8_epi32(v_inbuf16);
                let v_in1 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(v_inbuf16));
                let v_st0 = _mm256_blendv_epi8(
                    v_state0,
                    _mm256_or_si256(_mm256_slli_epi32(v_state0, 8), v_in0),
                    v_nb0,
                );
                let v_st1 = _mm256_blendv_epi8(
                    v_state1,
                    _mm256_or_si256(_mm256_slli_epi32(v_state1, 8), v_in1),
                    v_nb1,
                );
                v_left0 = _mm256_add_epi32(v_left0, v_nb0);
                v_left1 = _mm256_add_epi32(v_left1, v_nb1);
                let c0 = _mm256_movemask_ps(_mm256_castsi256_ps(v_nb0)) as u16;
                let c1 = (_mm256_movemask_ps(_mm256_castsi256_ps(v_nb1)) as u16) & hi_m;
                has_latch_m ^= c0 | (c1 << 8);

                let lz0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                    v_left0, v_zero,
                ))) as u16;
                let lz1 = (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                    v_left1, v_zero,
                ))) as u16)
                    & hi_m;
                let left_zero_m = lz0 | (lz1 << 8);
                let active_need_m = (!left_zero_m) & (!has_latch_m) & active_m;
                need_m = (need_m & !active_m) | active_need_m;

                let lt_st0 = _mm256_cmpeq_epi32(_mm256_srli_epi32(v_st0, 24), v_zero);
                let lt_st1 = _mm256_cmpeq_epi32(_mm256_srli_epi32(v_st1, 24), v_zero);
                let eq_st0 = _mm256_cmpeq_epi32(v_st0, v_low);
                let eq_st1 = _mm256_cmpeq_epi32(v_st1, v_low);
                let v_dec0 = _mm256_andnot_si256(_mm256_or_si256(lt_st0, eq_st0), v_act0);
                let v_dec1 = _mm256_andnot_si256(_mm256_or_si256(lt_st1, eq_st1), v_act1);
                let d0 = _mm256_movemask_ps(_mm256_castsi256_ps(v_dec0)) as u16;
                let d1 = (_mm256_movemask_ps(_mm256_castsi256_ps(v_dec1)) as u16) & hi_m;
                let dec_m = d0 | (d1 << 8);

                if dec_m != 0 {
                    let v_cf16 = _mm256_packus_epi32(
                        _mm256_and_si256(v_st0, v_ffff),
                        _mm256_and_si256(v_st1, v_ffff),
                    );
                    let v_hi16 = _mm256_packus_epi32(
                        _mm256_srli_epi32(v_st0, 16),
                        _mm256_srli_epi32(v_st1, 16),
                    );
                    let v_cf16_b = _mm256_xor_si256(v_cf16, v_8000);

                    let m_b0 = unsafe {
                        _mm256_load_si256(model.base_m1_biased[0].as_ptr() as *const __m256i)
                    };
                    let m_base1 =
                        unsafe { _mm256_load_si256(model.base16[1].as_ptr() as *const __m256i) };
                    let m_f0 =
                        unsafe { _mm256_load_si256(model.fadj16[0].as_ptr() as *const __m256i) };
                    let m_f1 =
                        unsafe { _mm256_load_si256(model.fadj16[1].as_ptr() as *const __m256i) };
                    let m_inv1 =
                        unsafe { _mm256_load_si256(model.inv16[1].as_ptr() as *const __m256i) };

                    let c0_b = _mm256_cmpgt_epi16(v_cf16_b, m_b0);
                    let mut v_p16 = _mm256_sub_epi16(v_zero, c0_b);
                    let mut v_b16 = _mm256_and_si256(m_base1, c0_b);
                    let mut v_f16 = _mm256_blendv_epi8(m_f0, m_f1, c0_b);
                    let mut v_inv16 = _mm256_and_si256(m_inv1, c0_b);

                    for k in 1..(BUCKETS - 1) {
                        let m_bk = unsafe {
                            _mm256_load_si256(model.base_m1_biased[k].as_ptr() as *const __m256i)
                        };
                        let ck = _mm256_cmpgt_epi16(v_cf16_b, m_bk);
                        v_p16 = _mm256_sub_epi16(v_p16, ck);
                        let m_base = unsafe {
                            _mm256_load_si256(model.base16[k + 1].as_ptr() as *const __m256i)
                        };
                        let m_f = unsafe {
                            _mm256_load_si256(model.fadj16[k + 1].as_ptr() as *const __m256i)
                        };
                        let m_inv = unsafe {
                            _mm256_load_si256(model.inv16[k + 1].as_ptr() as *const __m256i)
                        };
                        v_b16 = _mm256_blendv_epi8(v_b16, m_base, ck);
                        v_f16 = _mm256_blendv_epi8(v_f16, m_f, ck);
                        v_inv16 = _mm256_blendv_epi8(v_inv16, m_inv, ck);
                    }

                    let v_off16 = _mm256_sub_epi16(v_cf16, v_b16);
                    let mut v_qd16 = _mm256_mulhi_epu16(v_off16, v_inv16);
                    let mut v_rem16 = _mm256_sub_epi16(v_off16, _mm256_mullo_epi16(v_qd16, v_f16));
                    let v_ge = _mm256_cmpeq_epi16(_mm256_max_epu16(v_rem16, v_f16), v_rem16);
                    let v_fix = _mm256_and_si256(c0_b, v_ge);
                    v_qd16 = _mm256_sub_epi16(v_qd16, v_fix);
                    v_rem16 = _mm256_sub_epi16(v_rem16, _mm256_and_si256(v_f16, v_fix));

                    let v_sbase16 = _mm256_shuffle_epi8(v_sbase_lut, v_p16);
                    let v_s16 = _mm256_add_epi16(v_sbase16, v_qd16);
                    let v_s_ord = _mm256_permute4x64_epi64::<0xD8>(v_s16);
                    let v_s8 = _mm_packus_epi16(
                        _mm256_castsi256_si128(v_s_ord),
                        _mm256_extracti128_si256::<1>(v_s_ord),
                    );
                    v_out16 = _mm_blendv_epi8(v_out16, v_s8, unsafe { mask16_to_epi8(dec_m) });
                    has_out_m |= dec_m;

                    let v_plo = _mm256_mullo_epi16(v_f16, v_hi16);
                    let v_phi = _mm256_mulhi_epu16(v_f16, v_hi16);
                    let v_prod0 = _mm256_unpacklo_epi16(v_plo, v_phi);
                    let v_prod1 = _mm256_unpackhi_epi16(v_plo, v_phi);
                    let v_rem0 = _mm256_unpacklo_epi16(v_rem16, v_zero);
                    let v_rem1 = _mm256_unpackhi_epi16(v_rem16, v_zero);
                    let v_bias16 = _mm256_andnot_si256(c0_b, v_neg1);
                    let v_bias0 = _mm256_unpacklo_epi16(v_bias16, v_bias16);
                    let v_bias1 = _mm256_unpackhi_epi16(v_bias16, v_bias16);
                    let v_adv0 = _mm256_add_epi32(_mm256_add_epi32(v_prod0, v_rem0), v_bias0);
                    let v_adv1 = _mm256_add_epi32(_mm256_add_epi32(v_prod1, v_rem1), v_bias1);

                    v_state0 = _mm256_blendv_epi8(v_st0, v_adv0, v_dec0);
                    v_state1 = _mm256_blendv_epi8(v_st1, v_adv1, v_dec1);
                } else {
                    v_state0 = v_st0;
                    v_state1 = v_st1;
                }

                let waiting_m = has_out_m & done_m;
                let wants_m = need_m & !waiting_m;
                let granted_m = keep_lowest_8(wants_m);
                if granted_m != 0 {
                    let next8 = u64::from_le_bytes(
                        src[src_pos..src_pos + 8].try_into().unwrap_or([0; 8]),
                    );
                    src_pos += granted_m.count_ones() as usize;
                    let g0 = usize::from(granted_m & 0xFF);
                    let g1 = usize::from((granted_m >> 8) & hi_m);
                    if g0 != 0 {
                        let raw8 = _mm_cvtsi64_si128(next8 as i64);
                        let shuf = unsafe { _mm_loadu_si128(SHUF8[g0].as_ptr() as *const __m128i) };
                        v_inbuf16 = _mm_blendv_epi8(_mm_shuffle_epi8(raw8, shuf), v_inbuf16, shuf);
                    }
                    if g1 != 0 {
                        let next8_hi = next8 >> (g0.count_ones() * 8);
                        let raw8 = _mm_cvtsi64_si128(next8_hi as i64);
                        let shuf = unsafe { _mm_loadu_si128(SHUF8[g1].as_ptr() as *const __m128i) };
                        let shuf_hi = _mm_alignr_epi8::<8>(shuf, v_80_128);
                        v_inbuf16 =
                            _mm_blendv_epi8(_mm_shuffle_epi8(raw8, shuf_hi), v_inbuf16, shuf_hi);
                    }
                    has_latch_m |= granted_m;
                }

                stalled_m = (wants_m ^ granted_m) | waiting_m;
                let emit_m = (!stalled_m) & has_out_m;
                if emit_m != 0 {
                    v_slot16 = _mm_blendv_epi8(v_slot16, v_out16, unsafe { mask16_to_epi8(emit_m) });
                    has_out_m ^= emit_m;
                    done_m |= emit_m;
                }

                if done_m == all_m {
                    if per == 1 {
                        let mut tmp = [0u8; 16];
                        unsafe { _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, v_slot16) };
                        records[at..at + n].copy_from_slice(&tmp[..n]);
                    } else if pos & 1 == 0 {
                        v_slot_even = v_slot16;
                        has_even = true;
                    } else if has_even {
                        debug_assert!(n >= 8);
                        let lo = _mm_unpacklo_epi8(v_slot_even, v_slot16);
                        let hi = _mm_unpackhi_epi8(v_slot_even, v_slot16);
                        let base = at - 1;
                        unsafe {
                            _mm_storeu_si128(records.as_mut_ptr().add(base) as *mut __m128i, lo);
                        }
                        if n == 16 {
                            unsafe {
                                _mm_storeu_si128(
                                    records.as_mut_ptr().add(base + 16) as *mut __m128i,
                                    hi,
                                );
                            }
                        } else {
                            let mut tmp = [0u8; 16];
                            unsafe { _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, hi) };
                            records[base + 16..base + stride].copy_from_slice(&tmp[..stride - 16]);
                        }
                        has_even = false;
                    } else {
                        let mut tmp = [0u8; 16];
                        unsafe { _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, v_slot16) };
                        for j in 0..n {
                            records[at + j * per] = tmp[j];
                        }
                    }
                    pos += 1;
                    at += if pos.is_multiple_of(per) {
                        stride - per + 1
                    } else {
                        1
                    };
                    done_m = 0;
                }

                if granted_m != 0 || emit_m != 0 {
                    idle = 0;
                } else {
                    idle += 1;
                    if idle > 3 {
                        return Err(Error("the stream ends early or is corrupt"));
                    }
                }
            }

            if has_even {
                let mut tmp = [0u8; 16];
                unsafe { _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, v_slot_even) };
                let base = at - 1;
                for j in 0..n {
                    records[base + j * per] = tmp[j];
                }
            }
            if done_m != 0 {
                let mut tmp = [0u8; 16];
                unsafe { _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, v_slot16) };
                for j in 0..n {
                    if (done_m >> j) & 1 != 0 {
                        records[at + j * per] = tmp[j];
                    }
                }
            }
            unsafe {
                _mm256_storeu_si256(st.as_mut_ptr() as *mut __m256i, v_state0);
                _mm256_storeu_si256(st.as_mut_ptr().add(8) as *mut __m256i, v_state1);
                _mm256_storeu_si256(lf.as_mut_ptr() as *mut __m256i, v_left0);
                _mm256_storeu_si256(lf.as_mut_ptr().add(8) as *mut __m256i, v_left1);
                _mm_storeu_si128(inb.as_mut_ptr() as *mut __m128i, v_inbuf16);
                _mm_storeu_si128(outb.as_mut_ptr() as *mut __m128i, v_out16);
            }
            for j in 0..n {
                let l = &mut lanes[j];
                l.x = st[j];
                l.left = lf[j];
                l.latch = if (has_latch_m >> j) & 1 != 0 {
                    Some(inb[j])
                } else {
                    None
                };
                l.out = if (has_out_m >> j) & 1 != 0 {
                    Some(outb[j])
                } else {
                    None
                };
                l.stalled = (stalled_m >> j) & 1 != 0;
                l.need = (need_m >> j) & 1 != 0;
            }
            done = u32::from(done_m);
            continue;
        }

        let (mut taken, mut moved) = (0, false);
        for (j, lane) in lanes[..n].iter_mut().enumerate() {
            let bit = 1 << j;
            let before = taken;
            if !lane.stalled {
                lane.step(t)?;
            }
            let waiting = lane.out.is_some() && done & bit != 0;
            if lane.need && !waiting && taken < ROUND_BYTES && src_pos < src.len() {
                lane.latch = Some(src[src_pos]);
                src_pos += 1;
                taken += 1;
            }
            lane.stalled = (lane.need && before >= ROUND_BYTES) || waiting;
            if !lane.stalled
                && let Some(sym) = lane.out.take()
            {
                records[at + j * per] = sym;
                done |= bit;
                moved = true;
            }
        }
        if done == full {
            pos += 1;
            at += if pos.is_multiple_of(per) {
                stride - per + 1
            } else {
                1
            };
            done = 0;
            moved = true;
        }
        idle = if taken > 0 || moved { 0 } else { idle + 1 };
        if idle > 3 {
            return Err(Error("the stream ends early or is corrupt"));
        }
    }
    Ok(())
}
