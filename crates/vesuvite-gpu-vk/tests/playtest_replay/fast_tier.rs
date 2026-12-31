#![allow(dead_code)]

use std::collections::HashSet;

use super::checkpoint::CheckpointStore;
use super::manifest::{PipelineKind, PlaytestEntry, PlaytestManifest, hex16};

#[derive(Debug, Clone, Copy)]
pub struct FastTierItem {
    pub id: &'static str,
    pub kind: PipelineKind,
    pub first_hash: u64,
    pub pixel_hash: Option<u64>,
    pub axis: &'static str,
    pub rationale: &'static str,
    pub required_written_regions: &'static [&'static str],
}

const DISALLOWED_V2_TAGS: [&str; 4] = [
    "v2_refused",
    "v2_refused_replayed_via_replacement",
    "v2_provenance_failed",
    "v2_fallback",
];

const FAST_TIER_ITEMS: [FastTierItem; 19] = [
    FastTierItem {
        id: "rep_cs:6d7fe7745ab9c6d8",
        kind: PipelineKind::ReplaceCompute,
        first_hash: 0x6d7f_e774_5ab9_c6d8,
        pixel_hash: None,
        axis: "rt_bvh_replacement",
        rationale: "Rank 51 (459.8ms) hottest RT BVH replacement (RT_VBUFFER, heap_direct, lds, wave32, wave_ops, EXACT)",
        required_written_regions: &[],
    },
    FastTierItem {
        id: "cs:f0c91b4d2578f5bf",
        kind: PipelineKind::Compute,
        first_hash: 0xf0c9_1b4d_2578_f5bf,
        pixel_hash: None,
        axis: "gi_lighting_wave64",
        rationale: "Rank 2 (2694.5ms) #1 hottest compute (3,119i, 400 LegacyMul, 8 OMOD, 24 2D imgs, compute_deriv_linear, non_writable_ssbo, LanePairs, EXACT)",
        required_written_regions: &[],
    },
    FastTierItem {
        id: "cs:8bbcbda6008eaa37",
        kind: PipelineKind::Compute,
        first_hash: 0x8bbc_bda6_008e_aa37,
        pixel_hash: None,
        axis: "console_wave32_3d_gi",
        rationale: "Rank 7 (1519.3ms) hottest active console-Wave32 shader (3,258i, 24 3D + 44 2D imgs, 534 LegacyMul, 3 OMOD, heap_direct, EXACT)",
        required_written_regions: &[],
    },
    FastTierItem {
        id: "cs:8bb272e763f76148",
        kind: PipelineKind::Compute,
        first_hash: 0x8bb2_72e7_63f7_6148,
        pixel_hash: None,
        axis: "wave64_lds_wide_wg",
        rationale: "Rank 28 (764.9ms) hottest EXACT wg=[1024,1,1] Wave64 LanePairs + 3,072-dword LDS + wave_ops shader",
        required_written_regions: &[],
    },
    FastTierItem {
        id: "cs:a53a7977fe762268",
        kind: PipelineKind::Compute,
        first_hash: 0xa53a_7977_fe76_2268,
        pixel_hash: None,
        axis: "fp_heavy_cube_omod_lmul",
        rationale: "Rank 48 (499.1ms) richest FP ALU compute in top 60 (48 Cube, 43 OMOD, 2,578 LegacyMul, compute_deriv_linear, lds, heap_direct, EXACT)",
        required_written_regions: &[],
    },
    FastTierItem {
        id: "cs:545138fdb1d94e1b",
        kind: PipelineKind::Compute,
        first_hash: 0x5451_38fd_b1d9_4e1b,
        pixel_hash: None,
        axis: "sentinel_c1_compute_ftz32",
        rationale: "Rank 305 (67.3ms) Sky/Atmosphere LUT directly reproducing Bug C1 (DenormPreserve 32 + no-op ftz_word under NvObservation on RTX)",
        required_written_regions: &[],
    },
    FastTierItem {
        id: "cs:647443e8b7b68415",
        kind: PipelineKind::Compute,
        first_hash: 0x6474_43e8_b7b6_8415,
        pixel_hash: None,
        axis: "taa_bloom_sentinel_c2_lds",
        rationale: "Rank 293 (68.6ms) 13-tap 4-mip HDR Bloom Downsample (244i, 256-dword LDS) directly reproducing Bug C2 (uninitialized guest LDS on RADV)",
        required_written_regions: &[],
    },
    FastTierItem {
        id: "ms_ps:d27a28b2a81e6227+939cfeb940ab3530",
        kind: PipelineKind::MeshPixel,
        first_hash: 0xd27a_28b2_a81e_6227,
        pixel_hash: Some(0x939c_feb9_40ab_3530),
        axis: "mesh_pixel_lanepairs_mega_ps",
        rationale: "Rank 31 (717.0ms) hottest EXACT LanePairs MS+PS + sampler_heap + wave32_console + mega-PS (5,900i, 13 OMOD, 178 trans, 103 sample, 7 f16)",
        required_written_regions: &[],
    },
    FastTierItem {
        id: "ms_ps:6b57e37fe499c6e7+573d1857e903fab5",
        kind: PipelineKind::MeshPixel,
        first_hash: 0x6b57_e37f_e499_c6e7,
        pixel_hash: Some(0x573d_1857_e903_fab5),
        axis: "sentinel_c1_mesh_ftz32",
        rationale: "Rank 550 (26.8ms) fast LanePairs MS+PS Bug C1 sentinel (v_cmp_eq_f32 s4, 0 subnormal branch flip 0.5 vs 0.0)",
        required_written_regions: &[],
    },
    FastTierItem {
        id: "vs_ps:25ebc92075b62822+48e74d16cbfa45e3",
        kind: PipelineKind::VertexPixel,
        first_hash: 0x25eb_c920_75b6_2822,
        pixel_hash: Some(0x48e7_4d16_cbfa_45e3),
        axis: "vertex_pixel_lanepairs_cube_omod",
        rationale: "Rank 18 (1003.9ms) #2 hottest graphics pipeline; LanePairs VS+PS + wave32_console + mega-PS (3,077i, 11 OMOD, 24 Cube, 118 trans, 37 f16, 31 sample, EXACT)",
        required_written_regions: &[],
    },
    FastTierItem {
        id: "vs_ps:88dc833624e2c5ec+a7cfe758751c20aa",
        kind: PipelineKind::VertexPixel,
        first_hash: 0x88dc_8336_24e2_c5ec,
        pixel_hash: Some(0xa7cf_e758_751c_20aa),
        axis: "vertex_pixel_active_raster_fp",
        rationale: "Rank 348 (52.9ms) active rasterizing (pixel_contributed=true into color0) VS+PS with 3 OMOD, 3 Cube, 62 trans, 15 sample (EXACT)",
        required_written_regions: &[],
    },
    FastTierItem {
        id: "vs_ps:167501e87c356551+144249440a4b420e",
        kind: PipelineKind::VertexPixel,
        first_hash: 0x1675_01e8_7c35_6551,
        pixel_hash: Some(0x1442_4944_0a4b_420e),
        axis: "sentinel_c1_ps_uav",
        rationale: "Rank 67 (354.3ms) top-70 hottest shader; LanePairs VS+PS + 4 UAVs (storage_img1.y rtx32=1.0 vs radv=0.0, fast sentinel for PS image_load/image_store & Bug C1)",
        required_written_regions: &[],
    },
    FastTierItem {
        id: "ms:db875f50a166bd91",
        kind: PipelineKind::MeshDepthOnly,
        first_hash: 0xdb87_5f50_a166_bd91,
        pixel_hash: None,
        axis: "mesh_depth_only_lanepairs",
        rationale: "Rank 85 (291.1ms) hottest EXACT depth-only mesh draw (LanePairs, depth_output)",
        required_written_regions: &[],
    },
    FastTierItem {
        id: "vs:58c9487ae46facf1",
        kind: PipelineKind::VertexDepthOnly,
        first_hash: 0x58c9_487a_e46f_acf1,
        pixel_hash: None,
        axis: "vertex_depth_only_raster",
        rationale: "Rank 166 (141.2ms) hottest EXACT depth-only vertex draw (depth_contributed=true, depth_output)",
        required_written_regions: &[],
    },
    FastTierItem {
        id: "vs_ps:022926508d7aa8ba+c3f65a5eb6b8cbb3",
        kind: PipelineKind::VertexPixel,
        first_hash: 0x0229_2650_8d7a_a8ba,
        pixel_hash: Some(0xc3f6_5a5e_b6b8_cbb3),
        axis: "pixel_image_atomics_no_target",
        rationale: "Rank 457 fog volume proxies: no target, image atomics alone; our replacement of it is retired, so the title's own program (VENDOR_FP_TOLERATED)",
        required_written_regions: &[],
    },
    FastTierItem {
        id: "cs:811d22a5c9d794db",
        kind: PipelineKind::Compute,
        first_hash: 0x811d_22a5_c9d7_94db,
        pixel_hash: None,
        axis: "w22_witness_811d_storage_img7",
        rationale: "Rank 351 (52.2ms) W22 regression witness (lds, wave64_console, workgroup_wide; storage image slot 7)",
        required_written_regions: &["storage image slot 7 "],
    },
    FastTierItem {
        id: "cs:54bcc8478432ba15",
        kind: PipelineKind::Compute,
        first_hash: 0x54bc_c847_8432_ba15,
        pixel_hash: None,
        axis: "w22_witness_54bc_storage_img2093",
        rationale: "Rank 556 (26.3ms) W22 regression witness (heap_direct, wave32_console, wave_ops; storage image slot 2093)",
        required_written_regions: &["storage image slot 2093 "],
    },
    FastTierItem {
        id: "cs:1aa247ed3653b616",
        kind: PipelineKind::Compute,
        first_hash: 0x1aa2_47ed_3653_b616,
        pixel_hash: None,
        axis: "w22_witness_1aa2_slot2055_img2057",
        rationale: "Rank 429 (40.2ms) W22 regression witness (wave64_console, wave_ops; table 1 entry 3 slot 2055 + storage image slot 2057)",
        required_written_regions: &["table 1 entry 3 (slot 2055,", "storage image slot 2057 "],
    },
    FastTierItem {
        id: "cs:ef154ebc9e03d1b1",
        kind: PipelineKind::Compute,
        first_hash: 0xef15_4ebc_9e03_d1b1,
        pixel_hash: None,
        axis: "w22_witness_ef15_storage_img15",
        rationale: "Rank 756 (12.8ms) W22 regression witness (wave64_console, wave_ops, workgroup_wide; storage image slot 15)",
        required_written_regions: &["storage image slot 15 "],
    },
];

pub fn fast_tier_enabled() -> bool {
    std::env::var("VSV_PLAYTEST_FAST").ok().as_deref() == Some("1")
}

pub fn fast_tier_items() -> &'static [FastTierItem] {
    &FAST_TIER_ITEMS
}

pub fn parse_filter_tokens(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

pub fn entry_matches_tokens(entry: &PlaytestEntry, tokens: &[String]) -> bool {
    if tokens.is_empty() {
        return true;
    }
    let id_lc = entry.id.to_ascii_lowercase();
    let label_lc = entry.label.to_ascii_lowercase();
    let first_hex = hex16(entry.first_hash);
    let pixel_hex = entry.pixel_hash.map(hex16);
    tokens.iter().any(|tok| {
        let needle = tok.as_str();
        id_lc.contains(needle)
            || label_lc.contains(needle)
            || first_hex.contains(needle)
            || pixel_hex.as_deref().is_some_and(|p| p.contains(needle))
    })
}

pub fn filter_entries_by_tokens(
    entries: Vec<PlaytestEntry>,
    replacements: Vec<PlaytestEntry>,
    tokens: &[String],
) -> (Vec<PlaytestEntry>, Vec<PlaytestEntry>) {
    if tokens.is_empty() {
        return (entries, replacements);
    }
    let entries = entries
        .into_iter()
        .filter(|e| entry_matches_tokens(e, tokens))
        .collect();
    let replacements = replacements
        .into_iter()
        .filter(|e| entry_matches_tokens(e, tokens))
        .collect();
    (entries, replacements)
}

pub fn playtest_filter_tokens_from_env() -> Vec<String> {
    std::env::var("VSV_PLAYTEST_FILTER")
        .ok()
        .map(|raw| parse_filter_tokens(&raw))
        .unwrap_or_default()
}

pub fn playtest_filter_is_active() -> bool {
    !playtest_filter_tokens_from_env().is_empty()
}

pub fn apply_playtest_filter(
    entries: Vec<PlaytestEntry>,
    replacements: Vec<PlaytestEntry>,
) -> (Vec<PlaytestEntry>, Vec<PlaytestEntry>) {
    let tokens = playtest_filter_tokens_from_env();
    filter_entries_by_tokens(entries, replacements, &tokens)
}

pub fn filter_manifest_for_fast_tier_with_tokens(
    manifest: &PlaytestManifest,
    tokens: &[String],
) -> (Vec<PlaytestEntry>, Vec<PlaytestEntry>) {
    let wanted: HashSet<&str> = FAST_TIER_ITEMS.iter().map(|i| i.id).collect();
    let entries: Vec<PlaytestEntry> = manifest
        .entries
        .iter()
        .filter(|e| wanted.contains(e.id.as_str()))
        .cloned()
        .collect();
    let replacements: Vec<PlaytestEntry> = manifest
        .replacements
        .iter()
        .filter(|e| wanted.contains(e.id.as_str()))
        .cloned()
        .collect();
    if tokens.is_empty() {
        let matched: HashSet<&str> = entries
            .iter()
            .chain(replacements.iter())
            .map(|e| e.id.as_str())
            .collect();
        let missing: Vec<&str> = FAST_TIER_ITEMS
            .iter()
            .map(|i| i.id)
            .filter(|id| !matched.contains(id))
            .collect();
        assert!(
            missing.is_empty(),
            "fast-tier manifest missing {} of {} required Fast-19 item(s): {}",
            missing.len(),
            FAST_TIER_ITEMS.len(),
            missing.join(", ")
        );
        let total = entries.len() + replacements.len();
        assert_eq!(
            total,
            FAST_TIER_ITEMS.len(),
            "fast-tier manifest matched {total} entries (expected exact {})",
            FAST_TIER_ITEMS.len()
        );
    }
    filter_entries_by_tokens(entries, replacements, tokens)
}

pub fn filter_manifest_for_fast_tier(
    manifest: &PlaytestManifest,
) -> (Vec<PlaytestEntry>, Vec<PlaytestEntry>) {
    let tokens = playtest_filter_tokens_from_env();
    filter_manifest_for_fast_tier_with_tokens(manifest, &tokens)
}

pub fn verify_fast_tier_gate(checkpoint: &CheckpointStore) -> Result<(), String> {
    const EXPECTED_FAST_TIER_COUNT: usize = 19;
    let mut violations = Vec::new();
    if FAST_TIER_ITEMS.len() != EXPECTED_FAST_TIER_COUNT {
        violations.push(format!(
            "FAST_TIER_ITEMS count mismatch: got {}, expected {EXPECTED_FAST_TIER_COUNT}",
            FAST_TIER_ITEMS.len()
        ));
    }

    let mut present = 0usize;
    for item in &FAST_TIER_ITEMS {
        let Some(rec) = checkpoint.get(item.id) else {
            violations.push(format!("{}: missing checkpoint record", item.id));
            continue;
        };
        present += 1;

        if !rec.verdict.is_accepted() {
            violations.push(format!(
                "{}: verdict {} is not accepted (reason: {})",
                item.id,
                rec.verdict.as_str(),
                rec.reason
            ));
        }

        if !item.kind.is_replacement() {
            for &bad_tag in &DISALLOWED_V2_TAGS {
                if rec.feature_tags.iter().any(|t| t == bad_tag) {
                    violations.push(format!(
                        "{}: non-V2 execution tag {:?} present in feature_tags {:?}",
                        item.id, bad_tag, rec.feature_tags
                    ));
                }
            }
            if rec.modes_run.is_empty() {
                violations.push(format!(
                    "{}: non-replacement item has empty modes_run",
                    item.id
                ));
            }
        }

        for &req_prefix in item.required_written_regions {
            if !rec
                .written_region_names
                .iter()
                .any(|name| name.starts_with(req_prefix))
            {
                violations.push(format!(
                    "{}: required written region prefix {:?} not found in written_region_names {:?}",
                    item.id, req_prefix, rec.written_region_names
                ));
            }
        }
    }

    if present != EXPECTED_FAST_TIER_COUNT {
        violations.push(format!(
            "fast-tier record count mismatch: {present}/{EXPECTED_FAST_TIER_COUNT} present"
        ));
    }

    if violations.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "Fast-19 gate failed ({} violation(s)):\n  - {}",
            violations.len(),
            violations.join("\n  - ")
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::super::checkpoint::{DiffMetrics, PipelineRecord, VerdictKind};
    use super::super::run_key::RunKey;
    use super::*;

    fn temp_ckpt_path(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "vesuvite_fast19_{tag}_{}_{nanos}.jsonl",
            std::process::id()
        ))
    }

    fn open_store(path: &std::path::Path) -> CheckpointStore {
        let key = RunKey::new("unit".to_owned(), &[], &std::collections::BTreeMap::new());
        CheckpointStore::open_fresh(path, &key).expect("open")
    }

    fn entry_for_item(item: &FastTierItem) -> PlaytestEntry {
        PlaytestEntry {
            id: item.id.to_owned(),
            kind: item.kind,
            label: item.axis.to_owned(),
            rank: Some(1),
            gpu_us_total: 1000,
            gpu_ms_total: 1.0,
            pct_gpu_time: 1.0,
            invocations: 1,
            longest_us: 100,
            first_hash: item.first_hash,
            pixel_hash: item.pixel_hash,
            is_replaced_in_playtest: item.kind.is_replacement(),
            replacement_spv_path: None,
        }
    }

    fn manifest_from_items(items: &[FastTierItem]) -> PlaytestManifest {
        let mut entries = Vec::new();
        let mut replacements = Vec::new();
        for item in items {
            let e = entry_for_item(item);
            if item.kind.is_replacement() {
                replacements.push(e);
            } else {
                entries.push(e);
            }
        }
        PlaytestManifest {
            source_path: "unit-fast19".to_owned(),
            total_frames: 1,
            total_gpu_us: 19_000,
            layer_entries: Vec::new(),
            sentinel_entries: Vec::new(),
            entries,
            replacements,
        }
    }

    fn valid_record_for_item(item: &FastTierItem) -> PipelineRecord {
        let written_region_names: Vec<String> = item
            .required_written_regions
            .iter()
            .map(|prefix| {
                if prefix.ends_with(',') {
                    format!("{prefix} stride=16)")
                } else {
                    format!("{prefix}TYPE_2D R32G32B32A32_SFLOAT")
                }
            })
            .collect();
        let written_regions = written_region_names.len().max(1);
        PipelineRecord {
            id: item.id.to_owned(),
            kind: item.kind,
            label: item.axis.to_owned(),
            rank: Some(1),
            gpu_us_total: 1000,
            invocations: 1,
            first_hash: hex16(item.first_hash),
            pixel_hash: item.pixel_hash.map(hex16),
            verdict: VerdictKind::Exact,
            reason: "exact".to_owned(),
            selected_seed: Some(1),
            written_regions,
            written_region_names,
            total_regions: written_regions,
            pixel_contributed: false,
            depth_contributed: false,
            uav_contributed: true,
            stage_tap_contributed: false,
            loop_cap_hits: 0,
            elapsed_ms: 10,
            diff: DiffMetrics::default(),
            feature_tags: if item.kind.is_replacement() {
                vec!["replaced".to_owned()]
            } else {
                vec!["wave64_console".to_owned()]
            },
            modes_run: vec!["rtx32".to_owned(), "radv64".to_owned(), "radv32".to_owned()],
            detail: String::new(),
        }
    }

    #[test]
    fn fast_tier_seed_covers_all_pipeline_kinds_with_valid_ids() {
        let items = fast_tier_items();
        assert_eq!(items.len(), 19);
        let mut seen_ids = HashSet::new();
        let mut seen_axes = HashSet::new();
        let mut seen_kinds = HashSet::new();
        for item in items {
            assert!(seen_ids.insert(item.id), "duplicate fast-tier id {}", item.id);
            assert!(
                seen_axes.insert(item.axis),
                "duplicate fast-tier axis {}",
                item.axis
            );
            seen_kinds.insert(item.kind);
            let expected_id = match (item.kind, item.pixel_hash) {
                (PipelineKind::Compute, None) => format!("cs:{}", hex16(item.first_hash)),
                (PipelineKind::VertexPixel, Some(p)) => {
                    format!("vs_ps:{}+{}", hex16(item.first_hash), hex16(p))
                }
                (PipelineKind::MeshPixel, Some(p)) => {
                    format!("ms_ps:{}+{}", hex16(item.first_hash), hex16(p))
                }
                (PipelineKind::MeshDepthOnly, None) => format!("ms:{}", hex16(item.first_hash)),
                (PipelineKind::VertexDepthOnly, None) => format!("vs:{}", hex16(item.first_hash)),
                (PipelineKind::ReplaceCompute, None) => {
                    format!("rep_cs:{}", hex16(item.first_hash))
                }
                (PipelineKind::ReplacePixel, Some(p)) => {
                    format!("rep_ps:{}+{}", hex16(item.first_hash), hex16(p))
                }
                other => panic!("invalid kind/pixel_hash pair: {other:?}"),
            };
            assert_eq!(item.id, expected_id);
        }
        // No replaced pixel program is left in the playtest's recording.
        for kind in PipelineKind::ALL.into_iter().filter(|&kind| kind != PipelineKind::ReplacePixel) {
            assert!(
                seen_kinds.contains(&kind),
                "fast tier missing PipelineKind::{kind:?}"
            );
        }
        let expected_witnesses: [(&str, &[&str]); 4] = [
            ("cs:811d22a5c9d794db", &["storage image slot 7 "]),
            ("cs:54bcc8478432ba15", &["storage image slot 2093 "]),
            (
                "cs:1aa247ed3653b616",
                &["table 1 entry 3 (slot 2055,", "storage image slot 2057 "],
            ),
            ("cs:ef154ebc9e03d1b1", &["storage image slot 15 "]),
        ];
        for (id, req) in expected_witnesses {
            let item = items
                .iter()
                .find(|i| i.id == id)
                .unwrap_or_else(|| panic!("missing W22 witness {id}"));
            assert_eq!(item.required_written_regions, req);
        }
        let witness_ids: HashSet<&str> = expected_witnesses.iter().map(|(id, _)| *id).collect();
        for item in items {
            if !witness_ids.contains(item.id) {
                assert!(
                    item.required_written_regions.is_empty(),
                    "unexpected required_written_regions on non-witness {}",
                    item.id
                );
            }
        }
    }

    #[test]
    fn filter_manifest_for_fast_tier_accepts_complete_fast19_manifest() {
        let mut manifest = manifest_from_items(fast_tier_items());
        manifest.entries.push(PlaytestEntry {
            id: "cs:0000000000000000".to_owned(),
            kind: PipelineKind::Compute,
            label: "unrelated".to_owned(),
            rank: None,
            gpu_us_total: 1,
            gpu_ms_total: 0.001,
            pct_gpu_time: 0.0,
            invocations: 1,
            longest_us: 1,
            first_hash: 0,
            pixel_hash: None,
            is_replaced_in_playtest: false,
            replacement_spv_path: None,
        });
        let (entries, replacements) = filter_manifest_for_fast_tier_with_tokens(&manifest, &[]);
        assert_eq!(entries.len() + replacements.len(), 19);
    }

    #[test]
    #[should_panic(expected = "fast-tier manifest missing 1 of 19 required Fast-19 item(s): cs:ef154ebc9e03d1b1")]
    fn filter_manifest_for_fast_tier_panics_when_item_missing() {
        let partial: Vec<FastTierItem> = fast_tier_items()
            .iter()
            .copied()
            .filter(|i| i.id != "cs:ef154ebc9e03d1b1")
            .collect();
        let manifest = manifest_from_items(&partial);
        let _ = filter_manifest_for_fast_tier_with_tokens(&manifest, &[]);
    }

    #[test]
    fn verify_fast_tier_gate_accepts_complete_valid_fast19_records() {
        let path = temp_ckpt_path("valid");
        let mut store = open_store(&path);
        for item in fast_tier_items() {
            store.record(valid_record_for_item(item)).expect("record");
        }
        let res = verify_fast_tier_gate(&store);
        let _ = std::fs::remove_file(&path);
        assert!(res.is_ok(), "expected Fast-19 gate pass, got {res:?}");
    }

    #[test]
    fn verify_fast_tier_gate_rejects_missing_verdict_fallback_and_wrong_witness_region() {
        let missing_path = temp_ckpt_path("missing");
        let mut store = open_store(&missing_path);
        for item in fast_tier_items().iter().skip(1) {
            store.record(valid_record_for_item(item)).expect("record");
        }
        let err = verify_fast_tier_gate(&store).expect_err("missing record must fail");
        let _ = std::fs::remove_file(&missing_path);
        assert!(err.contains("missing checkpoint record"), "{err}");
        assert!(err.contains("18/19"), "{err}");

        let verdict_path = temp_ckpt_path("loopcap");
        let mut store = open_store(&verdict_path);
        for item in fast_tier_items() {
            let mut rec = valid_record_for_item(item);
            if item.id == "cs:811d22a5c9d794db" {
                rec.verdict = VerdictKind::LoopCap;
                rec.reason = "loop_cap(rtx32)".to_owned();
            }
            store.record(rec).expect("record");
        }
        let err = verify_fast_tier_gate(&store).expect_err("LoopCap verdict must fail");
        let _ = std::fs::remove_file(&verdict_path);
        assert!(err.contains("cs:811d22a5c9d794db"), "{err}");
        assert!(err.contains("LOOP_CAP is not accepted"), "{err}");

        let inert_path = temp_ckpt_path("inert");
        let mut store = open_store(&inert_path);
        for item in fast_tier_items() {
            let mut rec = valid_record_for_item(item);
            if item.id == "cs:f0c91b4d2578f5bf" {
                rec.written_regions = 0;
            }
            store.record(rec).expect("record");
        }
        let err = verify_fast_tier_gate(&store).expect_err("a pinned item that wrote nothing must fail");
        let _ = std::fs::remove_file(&inert_path);
        assert!(err.contains("cs:f0c91b4d2578f5bf: verdict INERT is not accepted"), "{err}");

        let fallback_path = temp_ckpt_path("fallback");
        let mut store = open_store(&fallback_path);
        for item in fast_tier_items() {
            let mut rec = valid_record_for_item(item);
            if item.id == "cs:1aa247ed3653b616" {
                rec.feature_tags
                    .push("v2_refused_replayed_via_replacement".to_owned());
            }
            store.record(rec).expect("record");
        }
        let err = verify_fast_tier_gate(&store).expect_err("non-V2 fallback tag must fail");
        let _ = std::fs::remove_file(&fallback_path);
        assert!(err.contains("cs:1aa247ed3653b616"), "{err}");
        assert!(err.contains("v2_refused_replayed_via_replacement"), "{err}");

        let region_path = temp_ckpt_path("region");
        let mut store = open_store(&region_path);
        for item in fast_tier_items() {
            let mut rec = valid_record_for_item(item);
            if item.id == "cs:54bcc8478432ba15" {
                rec.written_region_names =
                    vec!["storage image slot 99 TYPE_2D R32G32B32A32_SFLOAT".to_owned()];
            }
            store.record(rec).expect("record");
        }
        let err = verify_fast_tier_gate(&store).expect_err("wrong witness region must fail");
        let _ = std::fs::remove_file(&region_path);
        assert!(err.contains("cs:54bcc8478432ba15"), "{err}");
        assert!(err.contains("storage image slot 2093 "), "{err}");
        assert!(err.contains("storage image slot 99"), "{err}");

        let partial_img_path = temp_ckpt_path("partial_1aa2_missing_img");
        let mut store = open_store(&partial_img_path);
        for item in fast_tier_items() {
            let mut rec = valid_record_for_item(item);
            if item.id == "cs:1aa247ed3653b616" {
                rec.written_region_names =
                    vec!["table 1 entry 3 (slot 2055, stride=16)".to_owned()];
            }
            store.record(rec).expect("record");
        }
        let err = verify_fast_tier_gate(&store)
            .expect_err("cs:1aa247ed3653b616 missing storage image slot 2057 must fail");
        let _ = std::fs::remove_file(&partial_img_path);
        assert!(err.contains("cs:1aa247ed3653b616"), "{err}");
        assert!(err.contains("storage image slot 2057 "), "{err}");
        assert!(err.contains("table 1 entry 3 (slot 2055,"), "{err}");

        let partial_buf_path = temp_ckpt_path("partial_1aa2_missing_buf");
        let mut store = open_store(&partial_buf_path);
        for item in fast_tier_items() {
            let mut rec = valid_record_for_item(item);
            if item.id == "cs:1aa247ed3653b616" {
                rec.written_region_names =
                    vec!["storage image slot 2057 TYPE_2D R32G32B32A32_SFLOAT".to_owned()];
            }
            store.record(rec).expect("record");
        }
        let err = verify_fast_tier_gate(&store)
            .expect_err("cs:1aa247ed3653b616 missing table 1 entry 3 slot 2055 must fail");
        let _ = std::fs::remove_file(&partial_buf_path);
        assert!(err.contains("cs:1aa247ed3653b616"), "{err}");
        assert!(err.contains("table 1 entry 3 (slot 2055,"), "{err}");
        assert!(err.contains("storage image slot 2057 "), "{err}");
    }
}
