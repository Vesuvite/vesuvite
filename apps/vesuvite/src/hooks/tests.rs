use super::manifest;
use super::map_upscaler_mode;

fn manifest_row(feature: &str) -> String {
    let report = manifest::report();
    let row = report.lines().find(|line| line.split_whitespace().next() == Some(feature));
    row.unwrap_or_else(|| panic!("no manifest row for {feature}:\n{report}")).to_owned()
}

fn assert_not_this_build(features: &[&str]) {
    for feature in features {
        let row = manifest_row(feature);
        assert!(row.contains("absent") && row.contains("not this build"), "{feature} is not absent for this build: {row}");
    }
}

#[test]
fn manifest_records_not_this_build_for_unknown_hash() {
    super::capacities("0000", 0);
    super::wcheap_final("0000", 0);
    assert!(!super::bvh_memory("0000", 0));
    super::view_pool_free("0000", 0);
    super::stream_band_choice("0000", 0);
    super::streamed_final("0000", 0);
    super::render_phases_create("0000", 0);
    super::video_planes("0000", 0);
    super::boot_order("0000", 0);
    super::geometry_ranges("0000", 0);
    super::ultra_light("0000", 0);
    super::game_clock("0000", 0);
    let refused = super::stream_pager("0000", 0, None);
    assert!(refused.is_err(), "a build without the pager's table must stop the run");
    let mut features = vec![
        "wc_heap",
        "alias_pool",
        "wcheap_final",
        "wcheap_rings",
        "wcheap_release",
        "bvh_memory",
        "view_pool_free",
        "stream_band",
        "streamed_vertex_fills",
        "streamed_chunks",
        "render_phases_create",
        "video_planes",
        "boot_order",
        "geometry_ranges",
        "ultra_light",
        "game_clock",
        "stream_pager",
    ];
    if cfg!(feature = "diagnostics") {
        features.push("wcheap_ring_lock");
    }
    assert_not_this_build(&features);
}

#[test]
fn manifest_records_render_phases_as_absent_for_unknown_hash() {
    super::render_phases("0000", 0);
    let row = manifest_row("render_phases");
    let why = if vesuvite_tracy::ON { "not this build" } else { "not a profiler build" };
    assert!(row.contains(why), "render_phases row: {row}");
}

#[test]
fn map_upscaler_mode_handles_series_s_fallback_and_pc_upscaler() {
    // Without a PC upscaler answering, Series S native mode 7 falls back to TAA2 (6).
    assert_eq!(map_upscaler_mode(7, 0x40, false), 6);
    assert_eq!(map_upscaler_mode(7, 0x00, false), 6);
    assert_eq!(map_upscaler_mode(6, 0x40, false), 6);

    // With a ready PC upscaler answering, mode 6 with cap bit 0x40 maps to 7, without cap stays 6, and mode 7 stays 7.
    assert_eq!(map_upscaler_mode(6, 0x40, true), 7);
    assert_eq!(map_upscaler_mode(6, 0x00, true), 6);
    assert_eq!(map_upscaler_mode(7, 0x40, true), 7);

    // Unrelated modes remain unchanged in both directions.
    for mode in [0, 1, 5, 8] {
        assert_eq!(map_upscaler_mode(mode, 0x40, false), mode);
        assert_eq!(map_upscaler_mode(mode, 0x40, true), mode);
    }
}

fn synthetic_budgets_fn(site_va: usize, page_pool_va: usize, stream_table_va: usize) -> Vec<u8> {
    let mut b = vec![
        0x48, 0x83, 0xec, 0x28,
        0xe8, 0x11, 0x22, 0x33, 0x44,
        0x84, 0xc0,
        0xb8, 0x00, 0x00, 0x50, 0x40,
        0xb9, 0x00, 0x00, 0xf0, 0x73,
        0xba, 0x00, 0x00, 0x60, 0x0f,
        0x41, 0xb9, 0x00, 0x00, 0x00, 0x01,
        0x41, 0xba, 0x00, 0x00, 0x00, 0x04,
        0x41, 0xb8, 0x00, 0x00, 0x80, 0x0c,
        0x49, 0xbb, 0x00, 0x00, 0xc0, 0x85, 0x01, 0x00, 0x00, 0x00,
        0x48, 0x0f, 0x45, 0xc8,
        0xb8, 0x00, 0x00, 0x00, 0x06,
        0x4d, 0x0f, 0x45, 0xd1,
        0x41, 0xb9, 0x00, 0x00, 0x90, 0xf8,
        0x48, 0x0f, 0x45, 0xd0,
        0xb8, 0x00, 0x00, 0x40, 0x06,
        0x4d, 0x0f, 0x45, 0xd9,
        0x4c, 0x0f, 0x45, 0xc0,
        0x45, 0x31, 0xc9,
    ];
    let push_rip7 = |buf: &mut Vec<u8>, op: [u8; 3], target: usize| {
        buf.extend_from_slice(&op);
        let next_ip = site_va + buf.len() + 4;
        let disp = (target as isize - next_ip as isize) as i32;
        buf.extend_from_slice(&disp.to_le_bytes());
    };
    let push_rip11 = |buf: &mut Vec<u8>, target: usize, imm: [u8; 4]| {
        buf.extend_from_slice(&[0x48, 0xc7, 0x05]);
        let next_ip = site_va + buf.len() + 8;
        let disp = (target as isize - next_ip as isize) as i32;
        buf.extend_from_slice(&disp.to_le_bytes());
        buf.extend_from_slice(&imm);
    };
    push_rip7(&mut b, [0x48, 0x89, 0x15], stream_table_va + 0x08);
    push_rip7(&mut b, [0x4c, 0x89, 0x15], stream_table_va + 0x28);
    push_rip11(&mut b, stream_table_va + 0x30, [0x00, 0x00, 0x80, 0x00]);
    push_rip7(&mut b, [0x48, 0x89, 0x0d], stream_table_va);
    push_rip11(&mut b, stream_table_va + 0x18, [0x00, 0x00, 0x00, 0x05]);
    push_rip7(&mut b, [0x48, 0x89, 0x05], stream_table_va + 0x20);
    push_rip7(&mut b, [0x4c, 0x89, 0x15], stream_table_va + 0x38);
    push_rip11(&mut b, stream_table_va + 0x40, [0x00, 0x00, 0x10, 0x00]);
    push_rip7(&mut b, [0x4c, 0x89, 0x1d], page_pool_va);
    push_rip7(&mut b, [0x4c, 0x89, 0x0d], stream_table_va + 0x48);
    push_rip7(&mut b, [0x4c, 0x89, 0x0d], page_pool_va + 0x100);
    push_rip7(&mut b, [0x4c, 0x89, 0x05], stream_table_va + 0x10);
    b.extend_from_slice(&[0x48, 0x83, 0xc4, 0x28, 0xc3]);
    b
}

#[test]
fn budgets_extracts_live_targets_and_rejects_mismatches() {
    let text_va = 0x1424_79600usize;
    let site_va = text_va + 0x90;
    let pool_va = 0x149c_3e060usize;
    let table_va = 0x1498_d26e0usize;
    let mut text = vec![0x90u8; 0x90];
    text.extend_from_slice(&synthetic_budgets_fn(site_va, pool_va, table_va));
    text.extend_from_slice(&[0xcc; 32]);

    assert_eq!(
        super::budgets::extract_live_budget_targets(text_va, &text),
        Some((pool_va, table_va))
    );

    let mut bad = text.clone();
    bad[0x90 + 10] ^= 0xff;
    assert_eq!(super::budgets::extract_live_budget_targets(text_va, &bad), None);

    let mut dup = text.clone();
    dup.extend_from_slice(&text);
    assert_eq!(super::budgets::extract_live_budget_targets(text_va, &dup), None);
}

#[test]
fn shrink_safety_patterns_and_stubs_are_exact() {
    let text_va = 0x1400_01000usize;
    let mut text = vec![0xccu8; 32];
    let batch_start = text.len();
    text.extend_from_slice(&[
        0xe8, 0x01, 0x02, 0x03, 0x04, 0x48, 0x89, 0xc6, 0xe8, 0x05, 0x06, 0x07, 0x08,
        0x48, 0x29, 0xc6, 0x48, 0x89, 0xf1, 0xe8, 0x09, 0x0a, 0x0b, 0x0c, 0x48, 0x85, 0xc0,
        0x0f, 0x84, 0x10, 0x00, 0x00, 0x00, 0x48, 0x89, 0xc6, 0x31, 0xc0, 0x48, 0x8d, 0x4c, 0x24, 0x34,
    ]);
    text.extend_from_slice(&[0x90; 16]);
    let subpage_start = text.len();
    text.extend_from_slice(&[
        0x48, 0x8b, 0x05, 0xaa, 0xbb, 0xcc, 0x00, 0x48, 0x3b, 0x05, 0xdd, 0xee, 0xff, 0x00,
        0x74, 0x62, 0xb9, 0x01, 0x00, 0x00, 0x00, 0xe8, 0x11, 0x22, 0x33, 0x44,
        0x3d, 0xff, 0xff, 0x1f, 0x00, 0x74, 0x51, 0x89, 0xc3,
    ]);
    text.extend_from_slice(&[0x90; 16]);
    let free_start = text.len();
    text.extend_from_slice(&[
        0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0xe8, 1, 2, 3, 4, 0x48, 0x89, 0xc6,
        0xe8, 5, 6, 7, 8, 0x48, 0x29, 0xc6, 0xe8, 9, 10, 11, 12, 0xb9, 7, 0, 0, 0,
        0x48, 0x89, 0xc7, 0xe8, 13, 14, 15, 16, 0x48, 0x29, 0xc7, 0x48, 0x89, 0xf8,
        0x48, 0xc1, 0xf8, 0x3f, 0xc4, 0xe2, 0xf8, 0xf2, 0xc7,
        0x48, 0x39, 0xf0, 0x48, 0x0f, 0x42, 0xf0, 0x48, 0x89, 0xf0,
    ]);

    let (b, s, f) = super::budgets::find_shrink_safety_sites(text_va, &text);
    assert_eq!(b, Some(text_va + batch_start + 13));
    assert_eq!(s, Some(text_va + subpage_start + 14));
    assert_eq!(f, Some(text_va + free_start + 55));
    assert_eq!(super::budgets::CLAMP_BATCH_STUB.last(), Some(&0xc3));
    assert_eq!(super::budgets::CLAMP_FREE_STUB.last(), Some(&0xc3));
    assert_eq!(super::budgets::find_shrink_safety_sites(text_va, &[0u8; 16]), (None, None, None));
}

#[test]
fn commit_hooks_locate_entity_batch_sites_without_touching_explicit_writeback() {
    let text_va = 0x1440_00000usize;
    let wb_bytes = [
        0x48, 0x8d, 0x44, 0x0a, 0xff, 0x48, 0x83, 0xe1, 0xc0,
        0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00,
        0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x40, 0x48, 0x39, 0xc1, 0x76, 0xf3, 0xc3,
    ];
    let wb_only = super::commits::find_commit_sites(text_va, &wb_bytes);
    assert!(wb_only.entity_batch_transform.is_none());
    assert!(wb_only.entity_batch_adjust_z.is_none());
    assert!(wb_only.entity_batch_copy_dist.is_none());

    let mut text = vec![0x90u8; 16];
    let wb_start = text.len();
    text.extend_from_slice(&wb_bytes);
    let wb_end = text.len();
    text.extend_from_slice(&[0xcc; 16]);
    let tr_start = text.len();
    text.extend_from_slice(&[
        0x89, 0xd1, 0x89, 0xd7, 0x4c, 0x89, 0xc2, 0x48, 0xc1, 0xe1, 0x06,
        0x48, 0x03, 0x88, 0x90, 0x00, 0x00, 0x00, 0xe8, 1, 2, 3, 4,
        0x48, 0x89, 0xf1, 0x89, 0xfa, 0x48, 0x83, 0xc4, 0x28, 0x5f, 0x5e,
        0xe9, 5, 6, 7, 8, 0x90, 0x48, 0x83, 0xc4, 0x28, 0x5f, 0x5e, 0xc3,
    ]);
    text.extend_from_slice(&[0xcc; 16]);
    let az_start = text.len();
    text.extend_from_slice(&[
        0x48, 0xc1, 0xe1, 0x06, 0x48, 0x8d, 0x4c, 0x08, 0x20,
        0xc5, 0xf9, 0x6e, 0x49, 0x0c, 0xc5, 0xf9, 0x7e, 0xc8,
        0xc5, 0xf2, 0x58, 0xc8, 0xc5, 0xf9, 0x7e, 0xca,
        0xf0, 0x0f, 0xb1, 0x51, 0x0c, 0xc5, 0xf9, 0x6e, 0xc8, 0x75, 0xe9, 0xc3,
    ]);
    text.extend_from_slice(&[0xcc; 16]);
    let cd_start = text.len();
    text.extend_from_slice(&[
        0x48, 0x8b, 0x92, 0x90, 0x00, 0x00, 0x00, 0x89, 0xc0, 0x48, 0xc1, 0xe0, 0x06,
        0xc5, 0xfa, 0x2a, 0xc1, 0xc4, 0xe3, 0x79, 0x1d, 0xc0, 0x03,
        0xc4, 0xe3, 0x79, 0x15, 0x44, 0x02, 0x3c, 0x00, 0xeb, 0xb3,
    ]);

    let sites = super::commits::find_commit_sites(text_va, &text);
    assert_eq!(sites.entity_batch_transform, Some(text_va + tr_start + 11));
    assert_eq!(&text[tr_start + 11..tr_start + 18], &super::commits::ENTITY_BATCH_TRANSFORM_OLD);
    assert_eq!(text[tr_start + 18], 0xe8, "entity_batch_transform must hook add rcx,[rax+0x90] right before the clobbering call");
    assert_eq!(sites.entity_batch_adjust_z, Some(text_va + az_start + 9));
    assert_eq!(sites.entity_batch_copy_dist, Some(text_va + cd_start + 23));
    for site in [sites.entity_batch_transform, sites.entity_batch_adjust_z, sites.entity_batch_copy_dist]
        .into_iter()
        .flatten()
    {
        assert!(site < text_va + wb_start || site >= text_va + wb_end, "commit hook must not overlap xmem_cache_writeback_range");
    }

    let empty = super::commits::find_commit_sites(text_va, &[0u8; 64]);
    assert!(empty.entity_batch_transform.is_none());
    assert!(empty.entity_batch_adjust_z.is_none());
    assert!(empty.entity_batch_copy_dist.is_none());

    let stub = super::commits::jmp_abs_stub(0x1122_3344_5566_7788);
    assert_eq!(&stub[..6], &[0xff, 0x25, 0, 0, 0, 0]);
    assert_eq!(u64::from_le_bytes(stub[6..14].try_into().unwrap()), 0x1122_3344_5566_7788);
}
