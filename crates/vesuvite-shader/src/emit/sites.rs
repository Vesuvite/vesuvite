//! Host ray-query ABI shared by the translator and the layer: the root views a translated
//! trace program reads its host structures from and the counter/sample buffer layout.

/// Host structure views a program may query: the root SRVs [`SLOT_RTAS`]`..+RTAS_VIEWS`.
pub const RTAS_VIEWS: u8 = 4;
/// The root SRV `t<SLOT_RTAS + k>` in `ROOT_CBV_SPACE`: the host top-level structure for the
/// program's structure view `k`, the one whose table slot and dword the user-data dword of
/// kind [`USER_RTAS`]` + k` names (the shader does not read the dword).
pub const SLOT_RTAS: u8 = 248;
/// The root UAV `u<SLOT_RT_COUNTS>`: four dwords per query site (lanes that traced,
/// candidates, commits, lanes that left with a hit), then the samples ([`SAMPLES_AT`]).
pub const SLOT_RT_COUNTS: u8 = 252;
/// Dwords of the [`SLOT_RT_COUNTS`] counters.
pub const RT_COUNTS: u32 = 4 * 64;
/// The samples of the committed hits, in the [`SLOT_RT_COUNTS`] buffer from this dword
/// (after the counters and the instance pass's misses): for each of the first
/// [`SAMPLE_SITES`] sites by ordinal, [`SITE_SAMPLES`] dwords: the count of lanes that left
/// the site with a hit, then up to [`SAMPLES_KEPT`] records of [`SAMPLE_DWORDS`], the first
/// such lanes since the host last read and cleared the count. A record: origin x y z,
/// direction x y z, t min, t max, then of the committed hit t, instance index, instance ID,
/// geometry index, primitive index, front face (1 or 0), then two dwords 0 (a record is
/// stored in fours).
pub const SAMPLES_AT: u32 = RT_COUNTS + 4;
pub const SAMPLE_SITES: u32 = 16;
pub const SAMPLE_DWORDS: u32 = 16;
pub const SAMPLES_KEPT: u32 = 16;
pub const SITE_SAMPLES: u32 = 1 + SAMPLES_KEPT * SAMPLE_DWORDS;
/// Dwords of the samples.
pub const SAMPLES: u32 = SAMPLE_SITES * SITE_SAMPLES;
/// `RootType::Other` code: see [`SLOT_RTAS`].
pub const USER_RTAS: u32 = 0x105;

/// Whether root SRV `slot` is one of the host structures ([`SLOT_RTAS`]).
pub fn is_rtas_slot(slot: u8) -> bool {
    (SLOT_RTAS..SLOT_RTAS + RTAS_VIEWS).contains(&slot)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rtas_slots_are_exactly_the_structure_views() {
        let slots: Vec<u8> = (0..=u8::MAX).filter(|&s| is_rtas_slot(s)).collect();
        assert_eq!(slots, [248, 249, 250, 251]);
        assert!(!is_rtas_slot(SLOT_RT_COUNTS));
    }
}
