//! SHA-256 by the processor's own instructions: a recording hashes each large buffer whole, and in plain code that is most of its time.

use std::arch::x86_64::{
    __m128i, _mm_add_epi32, _mm_alignr_epi8, _mm_blend_epi16, _mm_loadu_si128, _mm_set_epi64x, _mm_sha256msg1_epu32, _mm_sha256msg2_epu32, _mm_sha256rnds2_epu32,
    _mm_shuffle_epi8, _mm_shuffle_epi32, _mm_storeu_si128,
};

use super::ROUND_K;

pub(super) fn there() -> bool {
    is_x86_feature_detected!("sha") && is_x86_feature_detected!("ssse3") && is_x86_feature_detected!("sse4.1")
}

/// Adds the 64-byte blocks of `input` to `state`. Whole blocks alone are read.
///
/// # Safety
/// [`there`] said yes.
#[target_feature(enable = "sha,ssse3,sse4.1")]
pub(super) unsafe fn compress(state: &mut [u32; 8], input: &[u8]) {
    let order = _mm_set_epi64x(0x0c0d_0e0f_0809_0a0b, 0x0405_0607_0001_0203);
    // SAFETY: both halves of the state's 32 bytes.
    let (low, high) = unsafe { (_mm_loadu_si128(state.as_ptr().cast()), _mm_loadu_si128(state.as_ptr().add(4).cast())) };
    let (low, high) = (_mm_shuffle_epi32(low, 0xb1), _mm_shuffle_epi32(high, 0x1b));
    let (mut abef, mut cdgh) = (_mm_alignr_epi8(low, high, 8), _mm_blend_epi16(high, low, 0xf0));
    for block in input.chunks_exact(64) {
        let (abef_before, cdgh_before) = (abef, cdgh);
        // SAFETY: four times 16 bytes of a block of 64.
        let mut w: [__m128i; 4] = std::array::from_fn(|k| _mm_shuffle_epi8(unsafe { _mm_loadu_si128(block.as_ptr().add(16 * k).cast()) }, order));
        for four in 0..16 {
            if four >= 4 {
                let next = _mm_add_epi32(_mm_sha256msg1_epu32(w[0], w[1]), _mm_alignr_epi8(w[3], w[2], 4));
                w = [w[1], w[2], w[3], _mm_sha256msg2_epu32(next, w[3])];
            }
            // SAFETY: the round constants are 16 times four words.
            let k = unsafe { _mm_loadu_si128(ROUND_K.as_ptr().add(4 * four).cast()) };
            let words = _mm_add_epi32(w[four.min(3)], k);
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, words);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(words, 0x0e));
        }
        (abef, cdgh) = (_mm_add_epi32(abef, abef_before), _mm_add_epi32(cdgh, cdgh_before));
    }
    let (feba, dchg) = (_mm_shuffle_epi32(abef, 0x1b), _mm_shuffle_epi32(cdgh, 0xb1));
    // SAFETY: both halves of the state's 32 bytes.
    unsafe {
        _mm_storeu_si128(state.as_mut_ptr().cast(), _mm_blend_epi16(feba, dchg, 0xf0));
        _mm_storeu_si128(state.as_mut_ptr().add(4).cast(), _mm_alignr_epi8(dchg, feba, 8));
    }
}
