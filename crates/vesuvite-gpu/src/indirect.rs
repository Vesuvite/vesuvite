//! Which indirect dispatches of the title's can ask for more groups than a card takes. Such a program runs whole where the card's limit holds the most it can ask, and is refused by name elsewhere (`DropReason::DispatchTooWide`).
//!
//! What bounds a record that the title's passes write on the card is the backend's own clamp, but for a dispatch that runs as the title made it ([`can_dispatch_indirect_direct`]).

/// Groups every host runs in one dimension: D3D12's limit, Vulkan's least `maxComputeWorkGroupCount`.
pub(crate) const GROUP_LIMIT_FLOOR: u32 = 65_535;
pub(crate) const MAX_SPLIT_EXTENT: (u32, u32) = (4096, 2160);
const FINAL_GATHER_GROUPS_PER_TILE: u32 = 8;
pub(crate) const MAX_DISPATCH_GROUPS: u32 = 1 << 20;
#[cfg(test)]
pub(crate) const SPLIT_GROUPS: u32 = split_groups_for_extent(MAX_SPLIT_EXTENT.0, MAX_SPLIT_EXTENT.1);

const fn clamp_u32(val: u32, min: u32, max: u32) -> u32 {
    if val < min {
        min
    } else if val > max {
        max
    } else {
        val
    }
}

pub(crate) const fn split_groups_for_extent(width: u32, height: u32) -> u32 {
    let tiles_x = width.div_ceil(16) as u64;
    let tiles_y = height.div_ceil(16) as u64;
    let groups = (FINAL_GATHER_GROUPS_PER_TILE as u64).saturating_mul(tiles_x).saturating_mul(tiles_y);
    if groups < GROUP_LIMIT_FLOOR as u64 {
        GROUP_LIMIT_FLOOR
    } else if groups > MAX_DISPATCH_GROUPS as u64 {
        MAX_DISPATCH_GROUPS
    } else {
        groups as u32
    }
}

pub(crate) fn supported_split_extent() -> (u32, u32) {
    match vesuvite_core::NATIVE_OUTPUT.get().copied() {
        Some((w, h)) => (MAX_SPLIT_EXTENT.0.max(w), MAX_SPLIT_EXTENT.1.max(h)),
        None => MAX_SPLIT_EXTENT,
    }
}

/// Groups in x an [`OVER`] record can ask at the largest render size the layer gives.
pub(crate) fn supported_split_groups() -> u32 {
    let (w, h) = supported_split_extent();
    split_groups_for_extent(w, h)
}

/// The bit of the clamp's `has_count` that checks a record executed as made ([`record_check`]).
#[cfg(feature = "diagnostics")]
const CHECK: u32 = 8;

/// Why an indirect dispatch of a program with a group base is executed as
/// the title made it on every card ([`bounded`]): what keeps its record at
/// or below [`GROUP_LIMIT_FLOOR`] groups in x at every render size the layer gives (at
/// most 3840x2160: 240 x 136 tiles of 16 pixels), or that nothing read
/// says it can pass them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Bound {
    /// The CPU writes the count and caps it: the batch cull's blocks
    /// (at most 17 and 1,024).
    Cpu = 0,
    /// The writer adds a fixed amount once per group of a dispatch of its
    /// own (the classified gathers, at most 9,180 at 2160p; the
    /// reconstruction, 1,170 at 1080p; the water simulation, 1,024).
    Writer = 1,
    /// The writer adds once per 16x16 tile of the screen (at most 32,640).
    Screen = 2,
    /// No bound is read for it, and nothing read says its record can pass
    /// the limit (it is not one of [`OVER`]); a diagnostics build checks
    /// every such record ([`record_check`]).
    Unread = 3,
}

/// The programs whose indirect dispatches run only where the card's x limit
/// holds [`supported_split_groups`] ([`can_dispatch_indirect_direct_for`]): by
/// their writer's arithmetic the record can pass [`GROUP_LIMIT_FLOOR`]
/// groups in x at a render size the layer gives. By hash, in order.
const OVER: &[&str] = &[
    "0ea6fac38d096770", // DenoiseShadowMaskLDSPacked: by content
    "1f1fbd86759b3da2", // ProjDecalReduceClassification_Scalarized: 129,600 at 2160p
    "2dc364df5d3278b8", // FinalGather_0_1_1_0: 115,200 at 1440p
    "34992f2b65a789a5", // TemporalResolve1_Alpha: 129,600 at 2160p
    "559d9f0184e15fe3", // TraceShadowRays_Checkerboard: by content
    "71883e40620a567a", // TemporalResolve2_Opaque_FrameStatistics: 129,600 at 2160p
    "940c2635dc1312f4", // FinalGather_1_1_1_0: 115,200 at 1440p
    "b96880482a17f632", // ProjDecalReduceClassification_Vectorized
    "c4183d3cbee28e8e", // ProjDecalResolve_Vectorized
    "cad2edef5ecea3ba", // Transmission: 129,600 at 2160p
    "e4a9f58e3acfcf7b", // ProjDecalResolve_Scalarized
];

/// The programs whose record's bound is read ([`Bound`]), by hash, in
/// order.
const BOUNDED: &[(&str, Bound)] = &[
    ("0184869d6e47e5fa", Bound::Writer), // Gather_Classified_8
    ("037ba4fa5aecbf89", Bound::Writer), // Gather_Classified_15
    ("06796b9a23b4a7b1", Bound::Writer), // GatherRaymarchedLocalLightsClassified13
    ("0a4eca09cad151c0", Bound::Writer), // Gather_Classified_31
    ("0d6e8ac93ccea91b", Bound::Writer), // GatherRaymarchedLocalLightsClassified6
    ("13f18b271bfdaca6", Bound::Writer), // GatherRaymarchedLocalLightsClassified28
    ("1ac5f63486c4698b", Bound::Writer), // GatherRaymarchedLocalLightsClassified30
    ("20ab5ea44cad8dca", Bound::Writer), // GatherRaymarchedLocalLightsClassified3
    ("26cf79a814c4a7c8", Bound::Writer), // Gather_Classified_25
    ("2854b7f2e22168ed", Bound::Screen), // NearPlaneTileClassificationSingleRender_UseEarlyOut
    ("2862e80ae0bfbd1f", Bound::Writer), // Gather_Classified_5
    ("2d1a812e23c2b70f", Bound::Writer), // GatherRaymarchedLocalLightsClassified11
    ("2dc1a06791036e46", Bound::Writer), // GatherRaymarchedLocalLightsClassified8
    ("374e035a642e7955", Bound::Screen), // NearPlaneTileClassificationSingleRender_BoundsCheck_UseEarlyOut
    ("38c735dff962d023", Bound::Writer), // Sweep
    ("3b471c122be79b3e", Bound::Cpu), // BatchCullMeshlets
    ("481d8caa494c661c", Bound::Writer), // Gather_Classified_22
    ("4a88a9732b2f30c4", Bound::Writer), // GatherRaymarchedLocalLightsClassified10
    ("4c97c2ac777ebc3c", Bound::Writer), // GatherRaymarchedLocalLightsClassified5
    ("4c9cd93d98b9347f", Bound::Writer), // GatherRaymarchedLocalLightsClassified15
    ("4fed4bf6248dbea2", Bound::Writer), // GatherRaymarchedLocalLightsClassified29
    ("542917a7b1af4dcd", Bound::Writer), // GatherRaymarchedLocalLightsClassified21
    ("5b919f378a79b1a1", Bound::Writer), // GatherRaymarchedLocalLightsClassified19
    ("5d31643ffcd84085", Bound::Writer), // Gather_Classified_27
    ("5d6ccbb896943e8f", Bound::Screen), // NearPlaneTileClassificationSingleRender
    ("5e197ce95da2d6ad", Bound::Writer), // GatherRaymarchedLocalLightsClassified22
    ("63381c3250b287fa", Bound::Screen), // SpatialFilter_Std
    ("6697dff15287e544", Bound::Writer), // GatherRaymarchedLocalLightsClassified16
    ("6f47c21364591991", Bound::Screen), // NearPlaneTileClassificationSingleRender_BoundsCheck
    ("7398df71d31fc190", Bound::Writer), // GatherRaymarchedLocalLightsClassified4
    ("756fa3f4e4b4e935", Bound::Writer), // Gather_Classified_29
    ("764ca63daec9c616", Bound::Cpu), // BatchCullMeshlets_ParaboloidShadows
    ("776d835da5ffa646", Bound::Writer), // Gather_Classified_18
    ("782e8e19cfa21ce1", Bound::Writer), // GatherRaymarchedLocalLightsClassified12
    ("7a071f906f98311b", Bound::Writer), // GatherRaymarchedLocalLightsClassified20
    ("7c1419b5888b6d38", Bound::Writer), // Gather_Classified_4
    ("7cd148448c6f5f5e", Bound::Screen), // ClearTileSingleRender
    ("84eafa50504bc9ef", Bound::Writer), // Gather_Classified_16
    ("85f8e9aba7fde2a6", Bound::Writer), // Gather_Classified_20
    ("87df99711607dd60", Bound::Writer), // Gather_Classified_19
    ("8a7b68076089f7a8", Bound::Writer), // Gather_Classified_17
    ("8bbcbda6008eaa37", Bound::Writer), // Gather_Classified_2
    ("8d0899ce5fcf72a7", Bound::Writer), // GatherRaymarchedLocalLightsClassified9
    ("90f66a7ce8cd6085", Bound::Writer), // Gather_Classified_7
    ("9146291b38ea9ce1", Bound::Cpu), // BatchCullInitArgs
    ("915ed81ea580a276", Bound::Writer), // Gather_Classified_3
    ("919bafe017d59512", Bound::Writer), // Gather_Classified_11
    ("95233550c259a69e", Bound::Writer), // GatherRaymarchedLocalLightsClassified31
    ("962a7cfc5520cf4f", Bound::Writer), // GatherRaymarchedLocalLightsClassified7
    ("982f3cccd5c04294", Bound::Writer), // ReconstructRaymarchClassifiedNoAlpha
    ("9c15f00bc28065f6", Bound::Writer), // GatherRaymarchedLocalLightsClassified0
    ("9c6637ef8c1f1d96", Bound::Writer), // Gather_Classified_13
    ("a76402b7158613cf", Bound::Writer), // Gather_Classified_23
    ("a9983f75e1e974a1", Bound::Writer), // GatherRaymarchedLocalLightsClassified14
    ("aa1b3f9d32f16240", Bound::Screen), // FillTileSingleRender
    ("ab8bd5a9904baf76", Bound::Writer), // GatherRaymarchedLocalLightsClassified2
    ("b3077d23eaff71b8", Bound::Writer), // Gather_Classified_14
    ("b461734931c923ed", Bound::Writer), // GatherRaymarchedLocalLightsClassified18
    ("b4939788e50c1ed7", Bound::Writer), // Gather_Classified_12
    ("b90ad53ea8b086b0", Bound::Writer), // GatherRaymarchedLocalLightsClassified26
    ("bba90b2f0ff2eada", Bound::Writer), // Gather_Classified_9
    ("bc6ca78d5425c179", Bound::Writer), // Gather_Classified_1
    ("c33149466b5352ed", Bound::Writer), // Gather_Classified_28
    ("c5c4a7e31b5aa399", Bound::Writer), // GatherRaymarchedLocalLightsClassified27
    ("c7feccae4e01e454", Bound::Writer), // Gather_Classified_0
    ("ce30cb330ef34306", Bound::Writer), // Gather_Classified_10
    ("d1934235b4c1a802", Bound::Writer), // GatherRaymarchedLocalLightsClassified17
    ("d6328cc01ebc6026", Bound::Screen), // FillTileSingleRender_BoundsCheck
    ("d650520811a54b13", Bound::Screen), // ClearTileSingleRender_BoundsCheck
    ("d9978c76c746d809", Bound::Writer), // ReconstructRaymarchClassifiedFull
    ("dafaedf3b3cf3c09", Bound::Writer), // GatherRaymarchedLocalLightsClassified1
    ("db18772fff8e2c62", Bound::Writer), // Gather_Classified_21
    ("dd1a1a8167ae636e", Bound::Writer), // Gather_Classified_24
    ("df3aef23e6df0b24", Bound::Writer), // Gather_Classified_6
    ("e1efefa86dc88889", Bound::Writer), // ComputeTimestep
    ("e5008781a83e9e6d", Bound::Writer), // Gather_Classified_26
    ("e510f34f4e2abadb", Bound::Writer), // GatherRaymarchedLocalLightsClassified23
    ("e71c92f2a86c8760", Bound::Writer), // GatherRaymarchedLocalLightsClassified24
    ("e8dae012dd07a9ba", Bound::Cpu), // BatchCullMeshlets_ParaboloidShadows_Prev
    ("ede59e0c382bd4d9", Bound::Writer), // Gather_Classified_30
    ("fb251bdc3c450bd3", Bound::Writer), // GatherRaymarchedLocalLightsClassified25
    ("fc5e66f8f873d3bb", Bound::Cpu), // BatchCullMeshlets_Prev
    ("ff6fdf23ce0b9048", Bound::Screen), // SpatialFilter
];

/// Whether an indirect dispatch of program `hash` is executed as the title
/// made it, and why: every program but those of [`OVER`].
pub(crate) fn bounded(hash: &str) -> Option<Bound> {
    if OVER.binary_search(&hash).is_ok() {
        return None;
    }
    Some(BOUNDED.binary_search_by(|(h, _)| (*h).cmp(hash)).map_or(Bound::Unread, |i| BOUNDED[i].1))
}

/// Diagnostics, from the budget words of a list's last run (word 7: exempt
/// records that asked more than [`GROUP_LIMIT_FLOOR`] groups in a dimension; word 8: the
/// largest x one asked; word 9: the tag of a program one of them was of,
/// its hash's first eight digits), since the last report.
#[cfg(feature = "diagnostics")]
pub(crate) static EXEMPT_ASKED: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

impl Bound {
    pub(crate) const fn max_work_group_count(self) -> [u32; 3] {
        match self {
            Self::Cpu | Self::Writer | Self::Screen | Self::Unread => [GROUP_LIMIT_FLOOR; 3],
        }
    }
}

pub(crate) fn can_dispatch_indirect_direct(
    kind: vesuvite_gpu_abi::IndirectKind,
    bound: Option<Bound>,
    has_count_buffer: bool,
    max_command_count: u32,
    max_compute_work_group_count: [u32; 3],
) -> bool {
    can_dispatch_indirect_direct_for(
        kind,
        bound,
        has_count_buffer,
        max_command_count,
        max_compute_work_group_count,
        supported_split_groups(),
    )
}

/// Whether a dispatch record runs as the title made it, unclamped: an [`OVER`] program (`bound == None`) only where the card takes all `split_groups`.
pub(crate) const fn can_dispatch_indirect_direct_for(
    kind: vesuvite_gpu_abi::IndirectKind,
    bound: Option<Bound>,
    has_count_buffer: bool,
    max_command_count: u32,
    max_compute_work_group_count: [u32; 3],
    split_groups: u32,
) -> bool {
    if !matches!(kind, vesuvite_gpu_abi::IndirectKind::Dispatch)
        || has_count_buffer
        || max_command_count == 0
    {
        return false;
    }
    let required = match bound {
        Some(b) => b.max_work_group_count(),
        None => [
            clamp_u32(split_groups, GROUP_LIMIT_FLOOR, MAX_DISPATCH_GROUPS),
            GROUP_LIMIT_FLOOR,
            GROUP_LIMIT_FLOOR,
        ],
    };
    required[0] <= max_compute_work_group_count[0]
        && required[1] <= max_compute_work_group_count[1]
        && required[2] <= max_compute_work_group_count[2]
}

/// Whether a diagnostics build checks each record executed as made ([`record_check`]): two barriers a dispatch, so only on `VSV_INDIRECT_CHECK=1`.
#[cfg(feature = "diagnostics")]
pub(crate) fn record_check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_record_check_env(std::env::var("VSV_INDIRECT_CHECK").ok().as_deref()))
}

#[cfg(any(feature = "diagnostics", test))]
fn parse_record_check_env(val: Option<&str>) -> bool {
    matches!(val.map(str::trim), Some("1" | "true" | "on"))
}

#[cfg(feature = "diagnostics")]
pub(crate) fn record_check(
    cmd: vesuvite_gpu_abi::CmdListHandle,
    budget_va: u64,
    (src, src_offset): (vesuvite_gpu_abi::BufferId, u64),
    tag: u32,
) -> bool {
    if !src_offset.is_multiple_of(4) {
        return false;
    }
    let Some(backend) = crate::backend::backend() else { return false };
    let base = backend.buffer_gpu_address(src);
    let (src_gpu, args_offset) = match src_offset.checked_add(12).filter(|&end| end <= u64::from(u32::MAX)) {
        Some(_) => (base, src_offset as u32),
        None => {
            let Some(rebased) = base.checked_add(src_offset) else { return false };
            (rebased, 0)
        }
    };
    if !src_gpu.is_multiple_of(4) || !budget_va.is_multiple_of(4) {
        return false;
    }
    let params = vesuvite_gpu_abi::IndirectClampParams {
        kind: 2,
        stride: 12,
        records: 1,
        args_offset,
        has_count: CHECK,
        count_offset: tag,
    };
    backend.cmd_clamp_indirect(cmd, &params, src_gpu, src_gpu, budget_va, budget_va);
    true
}

#[cfg(test)]
mod tests {
    use vesuvite_gpu_abi::{DeviceCapabilities, IndirectKind};

    use super::{
        Bound, GROUP_LIMIT_FLOOR, MAX_DISPATCH_GROUPS, MAX_SPLIT_EXTENT, SPLIT_GROUPS, bounded, can_dispatch_indirect_direct,
        can_dispatch_indirect_direct_for, parse_record_check_env, split_groups_for_extent,
    };

    #[test]
    fn split_groups_for_extent_scales_and_clamps() {
        assert_eq!(split_groups_for_extent(0, 0), GROUP_LIMIT_FLOOR);
        assert_eq!(split_groups_for_extent(1280, 720), GROUP_LIMIT_FLOOR);
        assert_eq!(split_groups_for_extent(1920, 1080), GROUP_LIMIT_FLOOR);
        assert_eq!(split_groups_for_extent(3840, 2160), 259_200);
        assert_eq!(split_groups_for_extent(MAX_SPLIT_EXTENT.0, MAX_SPLIT_EXTENT.1), 276_480);
        assert_eq!(split_groups_for_extent(5120, 1440), 230_400);
        assert_eq!(split_groups_for_extent(7680, 4320), 1_036_800);
        assert_eq!(split_groups_for_extent(8192, 4320), MAX_DISPATCH_GROUPS);
        assert_eq!(split_groups_for_extent(u32::MAX, u32::MAX), MAX_DISPATCH_GROUPS);
    }

    #[test]
    fn record_check_is_opt_in() {
        assert!(!parse_record_check_env(None));
        for off in ["", "0", "false", "off", "yes"] {
            assert!(!parse_record_check_env(Some(off)), "{off:?}");
        }
        for on in ["1", " 1 ", "true", "on"] {
            assert!(parse_record_check_env(Some(on)), "{on:?}");
        }
    }

    #[test]
    fn direct_indirect_allows_bounded_single_and_multi_dispatch() {
        let caps_default = DeviceCapabilities::default().max_compute_work_group_count;
        let caps_wide_x = [2_147_483_647, GROUP_LIMIT_FLOOR, GROUP_LIMIT_FLOOR];
        for b in [Bound::Cpu, Bound::Writer, Bound::Screen, Bound::Unread] {
            for max in [1, 2, 8, 64] {
                assert!(can_dispatch_indirect_direct(IndirectKind::Dispatch, Some(b), false, max, caps_default));
                assert!(can_dispatch_indirect_direct(IndirectKind::Dispatch, Some(b), false, max, caps_wide_x));
            }
        }
        for hash in ["3b471c122be79b3e", "0184869d6e47e5fa", "2854b7f2e22168ed", "deadbeefcafebabe"] {
            let b = bounded(hash);
            assert!(b.is_some());
            assert!(can_dispatch_indirect_direct(IndirectKind::Dispatch, b, false, 1, caps_default));
            assert!(can_dispatch_indirect_direct(IndirectKind::Dispatch, b, false, 4, caps_wide_x));
        }
    }

    #[test]
    fn direct_indirect_clamps_count_buffer_unbounded_zero_and_non_dispatch() {
        let caps_wide_x = [2_147_483_647, GROUP_LIMIT_FLOOR, GROUP_LIMIT_FLOOR];
        for b in [Bound::Cpu, Bound::Writer, Bound::Screen, Bound::Unread] {
            assert!(!can_dispatch_indirect_direct(IndirectKind::Dispatch, Some(b), true, 1, caps_wide_x));
            assert!(!can_dispatch_indirect_direct(IndirectKind::Dispatch, Some(b), true, 4, caps_wide_x));
            assert!(!can_dispatch_indirect_direct(IndirectKind::Dispatch, Some(b), false, 0, caps_wide_x));
            for kind in [IndirectKind::Draw, IndirectKind::DrawIndexed, IndirectKind::DispatchMesh] {
                assert!(!can_dispatch_indirect_direct(kind, Some(b), false, 1, caps_wide_x));
            }
        }
        assert_eq!(bounded("2dc364df5d3278b8"), None);
        let over = |count: bool, max: u32, caps: [u32; 3]| {
            can_dispatch_indirect_direct_for(IndirectKind::Dispatch, None, count, max, caps, SPLIT_GROUPS)
        };
        assert!(over(false, 1, caps_wide_x));
        assert!(over(false, 4, caps_wide_x));
        assert!(!over(true, 1, caps_wide_x));
        assert!(!over(false, 0, caps_wide_x));
        for kind in [IndirectKind::Draw, IndirectKind::DrawIndexed, IndirectKind::DispatchMesh] {
            assert!(!can_dispatch_indirect_direct_for(kind, None, false, 1, caps_wide_x, SPLIT_GROUPS));
        }
        for max_x in [65_535, 262_140, SPLIT_GROUPS - 1] {
            assert!(!over(false, 1, [max_x, GROUP_LIMIT_FLOOR, GROUP_LIMIT_FLOOR]), "{max_x}");
        }
        assert!(!over(false, 1, [2_147_483_647, GROUP_LIMIT_FLOOR - 1, GROUP_LIMIT_FLOOR]));
        assert!(!over(false, 1, [2_147_483_647, GROUP_LIMIT_FLOOR, GROUP_LIMIT_FLOOR - 1]));
        assert!(!can_dispatch_indirect_direct(IndirectKind::Dispatch, None, false, 1, [GROUP_LIMIT_FLOOR; 3]));
    }

    #[test]
    fn over_direct_dispatch_exactly_when_the_card_takes_the_split_groups() {
        const FINAL_GATHER_8K: u32 = 1_036_800;
        assert_eq!(split_groups_for_extent(7680, 4320), FINAL_GATHER_8K);
        for split_groups in [SPLIT_GROUPS, FINAL_GATHER_8K, MAX_DISPATCH_GROUPS] {
            let direct = |max: [u32; 3]| {
                can_dispatch_indirect_direct_for(IndirectKind::Dispatch, None, false, 1, max, split_groups)
            };
            let floor = GROUP_LIMIT_FLOOR;
            assert!(!direct([split_groups - 1, floor, floor]), "{split_groups}");
            assert!(direct([split_groups, floor, floor]), "{split_groups}");
            assert!(direct([u32::MAX, floor, floor]), "{split_groups}");
            assert!(!direct([split_groups, floor - 1, floor]), "{split_groups}");
            assert!(!direct([split_groups, floor, floor - 1]), "{split_groups}");
            assert!(!can_dispatch_indirect_direct_for(
                IndirectKind::Dispatch,
                None,
                true,
                1,
                [split_groups, floor, floor],
                split_groups,
            ));
        }
        assert!(!can_dispatch_indirect_direct_for(
            IndirectKind::Dispatch,
            None,
            false,
            1,
            [MAX_DISPATCH_GROUPS - 1, GROUP_LIMIT_FLOOR, GROUP_LIMIT_FLOOR],
            u32::MAX,
        ));
        assert!(can_dispatch_indirect_direct_for(
            IndirectKind::Dispatch,
            None,
            false,
            1,
            [GROUP_LIMIT_FLOOR; 3],
            0,
        ));
        let totals = [0, GROUP_LIMIT_FLOOR, 259_200, SPLIT_GROUPS, FINAL_GATHER_8K, MAX_DISPATCH_GROUPS, u32::MAX];
        for split_groups in totals {
            for max_x in [
                GROUP_LIMIT_FLOOR,
                131_070,
                262_140,
                SPLIT_GROUPS - 1,
                SPLIT_GROUPS,
                FINAL_GATHER_8K - 1,
                FINAL_GATHER_8K,
                MAX_DISPATCH_GROUPS - 1,
                MAX_DISPATCH_GROUPS,
                2_147_483_647,
                u32::MAX,
            ] {
                let holds = max_x >= split_groups.clamp(GROUP_LIMIT_FLOOR, MAX_DISPATCH_GROUPS);
                let direct = can_dispatch_indirect_direct_for(
                    IndirectKind::Dispatch,
                    None,
                    false,
                    1,
                    [max_x, GROUP_LIMIT_FLOOR, GROUP_LIMIT_FLOOR],
                    split_groups,
                );
                assert_eq!(holds, direct, "max_x={max_x} split_groups={split_groups}");
            }
        }
    }

    #[test]
    fn direct_wrapper_uses_the_supported_split_groups() {
        let groups = super::supported_split_groups();
        assert!(groups >= SPLIT_GROUPS);
        for max_x in [groups - 1, groups, u32::MAX] {
            let caps = [max_x, GROUP_LIMIT_FLOOR, GROUP_LIMIT_FLOOR];
            assert_eq!(
                can_dispatch_indirect_direct(IndirectKind::Dispatch, None, false, 1, caps),
                can_dispatch_indirect_direct_for(IndirectKind::Dispatch, None, false, 1, caps, groups),
                "{max_x}"
            );
        }
    }

    #[test]
    fn direct_indirect_checks_every_workgroup_axis_and_exact_boundary() {
        for b in [Bound::Cpu, Bound::Writer, Bound::Screen, Bound::Unread] {
            let req = b.max_work_group_count();
            assert_eq!(req, [GROUP_LIMIT_FLOOR, GROUP_LIMIT_FLOOR, GROUP_LIMIT_FLOOR]);
            assert!(can_dispatch_indirect_direct(IndirectKind::Dispatch, Some(b), false, 1, req));
            assert!(can_dispatch_indirect_direct(IndirectKind::Dispatch, Some(b), false, 4, req));
            assert!(!can_dispatch_indirect_direct(
                IndirectKind::Dispatch,
                Some(b),
                false,
                1,
                [req[0] - 1, req[1], req[2]],
            ));
            assert!(!can_dispatch_indirect_direct(
                IndirectKind::Dispatch,
                Some(b),
                false,
                1,
                [req[0], req[1] - 1, req[2]],
            ));
            assert!(!can_dispatch_indirect_direct(
                IndirectKind::Dispatch,
                Some(b),
                false,
                1,
                [req[0], req[1], req[2] - 1],
            ));
            assert!(!can_dispatch_indirect_direct(
                IndirectKind::Dispatch,
                Some(b),
                false,
                1,
                [2_147_483_647, req[1] - 1, req[2]],
            ));
            assert!(!can_dispatch_indirect_direct(
                IndirectKind::Dispatch,
                Some(b),
                false,
                1,
                [2_147_483_647, req[1], req[2] - 1],
            ));
            assert!(!can_dispatch_indirect_direct(IndirectKind::Dispatch, Some(b), false, 1, [0, 0, 0]));
        }
    }
}
