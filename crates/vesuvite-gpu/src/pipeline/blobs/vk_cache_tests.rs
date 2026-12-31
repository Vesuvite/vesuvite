use super::*;
use vesuvite_gpu_abi::backend::PipelineCacheFlush;
use std::cell::Cell;
use std::sync::{Arc, mpsc};

const UUID: &str = "00112233445566778899aabbccddeeff";
const OTHER_UUID: &str = "ffeeddccbbaa99887766554433221100";
const FP_A: [u8; 16] = [0xab; 16];
const FP_B: [u8; 16] = [0xcd; 16];

fn test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vesuvite-vk-cache-test-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn cache_bytes(uuid_hex: &str) -> Vec<u8> {
    let mut bytes = vec![0u8; 64];
    bytes[0..4].copy_from_slice(&32u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
    for (i, byte) in bytes[16..32].iter_mut().enumerate() {
        *byte = u8::from_str_radix(&uuid_hex[i * 2..i * 2 + 2], 16).unwrap();
    }
    bytes
}

fn write_legacy_cache(dir: &Path) {
    std::fs::write(dir.join(VK_CACHE_FILE), cache_bytes("00000000000000000000000000000000")).unwrap();
}

fn zero_identity() -> CacheIdentity {
    CacheIdentity::parse("00000000000000000000000000000000").unwrap()
}

#[test]
fn same_build_entries_load_as_trusted_with_and_without_fingerprints() {
    let text = format!("#build=b1\n#v=2\nwith_fp\t{}\nlegacy_bare\nbad_fp\tzz\n", fp_hex(&FP_A));
    let names = WarmedNames::parse(&text, "b1").unwrap();
    assert_eq!(names.trusted.len(), 3);
    assert_eq!(names.trusted["with_fp"], Some(FP_A));
    assert_eq!(names.trusted["legacy_bare"], None);
    assert_eq!(names.trusted["bad_fp"], None);
    assert!(names.candidates.is_empty());
}

#[test]
fn other_build_entries_load_as_candidates_only_with_a_valid_fingerprint() {
    let text = format!("#build=old\n#v=2\nwith_fp\t{}\nlegacy_bare\nbad_fp\tzz\n", fp_hex(&FP_A));
    let names = WarmedNames::parse(&text, "new").unwrap();
    assert!(names.trusted.is_empty());
    assert_eq!(names.candidates.len(), 1);
    assert_eq!(names.candidates["with_fp"], FP_A);
}

#[test]
fn v1_file_without_version_line_loads_cleanly() {
    let dir = test_dir("v1");
    let id = zero_identity();
    write_legacy_cache(&dir);
    std::fs::write(vk_warmed_path(&dir, Some(&id)), "#build=b1\nkey_one\nkey_two\n").unwrap();
    let same = load_warmed_names_from_uuid(&dir, "b1", Some(&id));
    assert_eq!(same.trusted.len(), 2);
    assert!(same.trusted.values().all(Option::is_none));
    let other = load_warmed_names_from_uuid(&dir, "b2", Some(&id));
    assert!(other.is_empty());
    assert!(vk_warmed_path(&dir, Some(&id)).exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn file_without_a_header_line_is_removed() {
    let dir = test_dir("empty");
    let id = zero_identity();
    write_legacy_cache(&dir);
    std::fs::write(vk_warmed_path(&dir, Some(&id)), "").unwrap();
    assert!(load_warmed_names_from_uuid(&dir, "b1", Some(&id)).is_empty());
    assert!(!vk_warmed_path(&dir, Some(&id)).exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn other_build_file_is_kept_on_disk_with_its_candidates() {
    let dir = test_dir("keep");
    let id = zero_identity();
    write_legacy_cache(&dir);
    let text = format!("#build=old\n#v=2\nk\t{}\n", fp_hex(&FP_A));
    std::fs::write(vk_warmed_path(&dir, Some(&id)), &text).unwrap();
    let names = load_warmed_names_from_uuid(&dir, "new", Some(&id));
    assert_eq!(names.candidates["k"], FP_A);
    assert_eq!(std::fs::read_to_string(vk_warmed_path(&dir, Some(&id))).unwrap(), text);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn save_writes_header_version_and_only_trusted_entries() {
    let dir = test_dir("save");
    let id = zero_identity();
    write_legacy_cache(&dir);
    let text = format!("#build=old\n#v=2\npromoted\t{}\ndropped\t{}\n", fp_hex(&FP_A), fp_hex(&FP_B));
    let mut names = WarmedNames::parse(&text, "new").unwrap();
    assert!(names.note("promoted", Some(FP_A)));
    assert!(names.note("fresh_with_fp", Some(FP_B)));
    assert!(names.note("fresh_bare", None));
    save_warmed_names_to_uuid(&dir, "new", &names, Some(&id)).unwrap();
    let written = std::fs::read_to_string(vk_warmed_path(&dir, Some(&id))).unwrap();
    let expected = format!(
        "#build=new\n#v=2\nfresh_bare\nfresh_with_fp\t{}\npromoted\t{}\n",
        fp_hex(&FP_B),
        fp_hex(&FP_A)
    );
    assert_eq!(written, expected);
    assert!(!written.contains("dropped"));
    let reloaded = load_warmed_names_from_uuid(&dir, "new", Some(&id));
    assert_eq!(reloaded.trusted.len(), 3);
    assert_eq!(reloaded.trusted["promoted"], Some(FP_A));
    assert!(reloaded.candidates.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn note_keeps_an_existing_fingerprint_when_none_is_given() {
    let mut names = WarmedNames::default();
    assert!(names.note("k", Some(FP_A)));
    assert!(!names.note("k", None));
    assert!(!names.note("k", Some(FP_A)));
    assert_eq!(names.trusted["k"], Some(FP_A));
    assert!(names.note("k", Some(FP_B)));
    assert_eq!(names.trusted["k"], Some(FP_B));
}

#[test]
fn warm_check_trusts_same_build_entries_without_asking_for_a_fingerprint() {
    linux_warmed().write().unwrap().trusted.insert("vkt_trusted".to_owned(), Some(FP_A));
    let asked = Cell::new(false);
    let verdict = linux_warm_check("vkt_trusted", || {
        asked.set(true);
        Some(FP_B)
    });
    assert_eq!(verdict, WarmCheck::Trusted);
    assert!(!asked.get());
}

#[test]
fn warm_check_promotes_a_candidate_whose_fingerprint_matches() {
    linux_warmed().write().unwrap().candidates.insert("vkt_match".to_owned(), FP_A);
    assert_eq!(linux_warm_check("vkt_match", || Some(FP_A)), WarmCheck::Verified);
    {
        let names = linux_warmed().read().unwrap();
        assert_eq!(names.trusted["vkt_match"], Some(FP_A));
        assert!(!names.candidates.contains_key("vkt_match"));
    }
    assert!(linux_on_disk("vkt_match"));
    let asked = Cell::new(false);
    let again = linux_warm_check("vkt_match", || {
        asked.set(true);
        None
    });
    assert_eq!(again, WarmCheck::Trusted);
    assert!(!asked.get());
}

#[test]
fn warm_check_compiles_on_mismatch_missing_fingerprint_or_unknown_key() {
    linux_warmed().write().unwrap().candidates.insert("vkt_miss".to_owned(), FP_A);
    assert_eq!(linux_warm_check("vkt_miss", || Some(FP_B)), WarmCheck::Compile);
    assert_eq!(linux_warm_check("vkt_miss", || None), WarmCheck::Compile);
    assert!(!linux_on_disk("vkt_miss"));
    let asked = Cell::new(false);
    let unknown = linux_warm_check("vkt_unknown", || {
        asked.set(true);
        Some(FP_A)
    });
    assert_eq!(unknown, WarmCheck::Compile);
    assert!(!asked.get());
}

#[test]
fn maint8_uuid_matches_the_cache_header_after_stripping_the_suffix() {
    let dir = test_dir("maint8-match");
    let path = dir.join("cache.bin");
    std::fs::write(&path, cache_bytes(UUID)).unwrap();
    assert!(vk_cache_file_matches(&path, Some(&format!("{UUID}-maint8"))));
    assert!(vk_cache_file_matches(&path, Some(UUID)));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn maint8_uuid_mismatch_is_rejected() {
    let dir = test_dir("maint8-mismatch");
    let path = dir.join("cache.bin");
    std::fs::write(&path, cache_bytes(OTHER_UUID)).unwrap();
    assert!(!vk_cache_file_matches(&path, Some(&format!("{UUID}-maint8"))));
    assert!(!vk_cache_file_matches(&path, Some(UUID)));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn maint8_uuid_accepts_only_the_suffixed_cache_file() {
    let dir = test_dir("maint8-valid");
    let maint8 = format!("{UUID}-maint8");
    std::fs::write(dir.join(VK_CACHE_FILE), cache_bytes(UUID)).unwrap();
    assert!(!vk_cache_valid_for(&dir, Some(&maint8)));
    assert!(vk_cache_valid_for(&dir, Some(UUID)));
    std::fs::write(vk_cache_path(&dir, Some(&maint8)), cache_bytes(OTHER_UUID)).unwrap();
    assert!(!vk_cache_valid_for(&dir, Some(&maint8)));
    std::fs::write(vk_cache_path(&dir, Some(&maint8)), cache_bytes(UUID)).unwrap();
    assert!(vk_cache_valid_for(&dir, Some(&maint8)));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn maint8_uuid_ignores_the_legacy_warmed_names_cache() {
    let dir = test_dir("maint8-warmed");
    let maint8 = format!("{UUID}-maint8");
    std::fs::write(dir.join(VK_CACHE_FILE), cache_bytes(UUID)).unwrap();
    let warmed = vk_warmed_path(&dir, Some(&maint8));
    std::fs::write(&warmed, "#build=b1\n#v=2\nk\n").unwrap();
    assert!(load_warmed_names_from_uuid(&dir, "b1", Some(&maint8)).is_empty());
    assert!(!warmed.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn descbuf_uuids_match_the_cache_header_after_stripping_all_mode_suffixes() {
    let dir = test_dir("descbuf-match");
    let path = dir.join("cache.bin");
    std::fs::write(&path, cache_bytes(UUID)).unwrap();
    assert!(vk_cache_file_matches(&path, Some(&format!("{UUID}-descbuf"))));
    assert!(vk_cache_file_matches(&path, Some(&format!("{UUID}-maint8-descbuf"))));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn descbuf_uuid_mismatch_is_rejected() {
    let dir = test_dir("descbuf-mismatch");
    let path = dir.join("cache.bin");
    std::fs::write(&path, cache_bytes(OTHER_UUID)).unwrap();
    assert!(!vk_cache_file_matches(&path, Some(&format!("{UUID}-descbuf"))));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn descbuf_uuid_blocks_the_legacy_cache_fallback() {
    let dir = test_dir("descbuf-valid");
    let descbuf = format!("{UUID}-descbuf");
    let both = format!("{UUID}-maint8-descbuf");
    // The legacy file carries a matching header, so only the suffix can reject it.
    std::fs::write(dir.join(VK_CACHE_FILE), cache_bytes(UUID)).unwrap();
    assert!(vk_cache_valid_for(&dir, Some(UUID)));
    assert!(!vk_cache_valid_for(&dir, Some(&descbuf)));
    assert!(!vk_cache_valid_for(&dir, Some(&both)));
    std::fs::write(vk_cache_path(&dir, Some(&descbuf)), cache_bytes(UUID)).unwrap();
    assert!(vk_cache_valid_for(&dir, Some(&descbuf)));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn warmed_path_differs_across_all_cache_modes() {
    let dir = test_dir("warmed-modes");
    let paths = [
        vk_warmed_path(&dir, Some(UUID)),
        vk_warmed_path(&dir, Some(&format!("{UUID}-maint8"))),
        vk_warmed_path(&dir, Some(&format!("{UUID}-descbuf"))),
        vk_warmed_path(&dir, Some(&format!("{UUID}-maint8-descbuf"))),
    ];
    for (i, a) in paths.iter().enumerate() {
        for b in &paths[i + 1..] {
            assert_ne!(a, b);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn drv_uuid_is_valid_without_any_cache_file() {
    let dir = test_dir("drv-valid");
    assert!(vk_cache_valid_for(&dir, Some(&format!("{UUID}-drv"))));
    assert!(vk_cache_valid_for(&dir, Some(&format!("{UUID}-maint8-descbuf-drv"))));
    assert!(!vk_cache_valid_for(&dir, Some(UUID)));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn drv_warmed_names_round_trip_in_an_empty_dir() {
    let dir = test_dir("drv-roundtrip");
    let uuid = format!("{UUID}-drv");
    let mut names = WarmedNames::default();
    names.note("pso_a", Some(FP_A));
    names.note("pso_b", None);
    save_warmed_names_to_uuid(&dir, "b1", &names, Some(&uuid)).unwrap();
    assert!(vk_warmed_path(&dir, Some(&uuid)).exists());
    let loaded = load_warmed_names_from_uuid(&dir, "b1", Some(&uuid));
    assert_eq!(loaded.trusted.len(), 2);
    assert_eq!(loaded.trusted["pso_a"], Some(FP_A));
    assert_eq!(loaded.trusted["pso_b"], None);
    assert!(vk_warmed_path(&dir, Some(&uuid)).exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn drv_warmed_path_differs_from_the_plain_uuid() {
    let dir = test_dir("drv-path");
    assert_ne!(vk_warmed_path(&dir, Some(UUID)), vk_warmed_path(&dir, Some(&format!("{UUID}-drv"))));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn drv_is_stripped_with_every_other_mode_suffix() {
    assert_eq!(strip_mode_suffixes("abc-drv"), "abc");
    assert_eq!(strip_mode_suffixes("abc-maint8-descbuf-drv"), "abc");
    assert_eq!(strip_mode_suffixes("abc-drv-maint8"), "abc");
    assert_eq!(strip_mode_suffixes("abc-descbuf-drv-maint8"), "abc");
    assert_eq!(strip_mode_suffixes("abc"), "abc");
}

#[test]
fn drv_uuid_matches_the_cache_header_after_stripping() {
    let dir = test_dir("drv-match");
    let path = dir.join("cache.bin");
    std::fs::write(&path, cache_bytes(UUID)).unwrap();
    assert!(vk_cache_file_matches(&path, Some(&format!("{UUID}-drv"))));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pbin_uuid_is_valid_without_any_cache_file() {
    let dir = test_dir("pbin-valid");
    assert!(vk_cache_valid_for(&dir, Some(&format!("{UUID}-pbin"))));
    assert!(vk_cache_valid_for(&dir, Some(&format!("{UUID}-maint8-descbuf-pbin"))));
    assert!(!vk_cache_valid_for(&dir, Some(UUID)));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pbin_warmed_path_and_suffix_stripping() {
    let dir = test_dir("pbin-path");
    assert_ne!(
        vk_warmed_path(&dir, Some(UUID)),
        vk_warmed_path(&dir, Some(&format!("{UUID}-pbin")))
    );
    assert_ne!(
        vk_warmed_path(&dir, Some(&format!("{UUID}-drv"))),
        vk_warmed_path(&dir, Some(&format!("{UUID}-pbin")))
    );
    assert_eq!(strip_mode_suffixes("abc-pbin"), "abc");
    assert_eq!(strip_mode_suffixes("abc-maint8-descbuf-pbin"), "abc");
    assert_eq!(strip_mode_suffixes("abc-pbin-maint8"), "abc");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn linux_probe_is_unsupported_and_skips_the_closure_without_a_backend() {
    let called = Cell::new(false);
    let probe = linux_probe(|| {
        called.set(true);
        Some(1u32)
    });
    assert!(matches!(probe, Probe::Unsupported));
    assert!(!called.get());
    assert!(!linux_probing());
}

#[test]
fn flush_is_never_due_without_new_pipelines() {
    assert!(!linux_flush_due(600_000, 0, 0, false, 0));
    assert!(!linux_flush_due(600_000, 0, 0, true, 0));
}

#[test]
fn bulk_flush_needs_a_hundred_new_pipelines_for_the_early_trigger() {
    assert!(!linux_flush_due(30_000, 0, 99, true, 0));
    assert!(!linux_flush_due(29_999, 0, 100, true, 500));
    assert!(linux_flush_due(30_000, 0, 100, true, 500));
}

#[test]
fn bulk_flush_backs_off_by_twenty_times_the_last_flush() {
    assert!(!linux_flush_due(30_000, 0, 100, true, 3_000));
    assert!(!linux_flush_due(59_999, 0, 100, true, 3_000));
    assert!(linux_flush_due(60_000, 0, 100, true, 3_000));
}

#[test]
fn bulk_flush_falls_back_to_five_minutes_for_few_pipelines() {
    assert!(!linux_flush_due(299_999, 0, 1, true, 0));
    assert!(linux_flush_due(300_000, 0, 1, true, 0));
}

#[test]
fn non_bulk_flush_waits_a_minute() {
    assert!(!linux_flush_due(59_999, 0, 1, false, 0));
    assert!(linux_flush_due(60_000, 0, 1, false, 0));
    assert!(!linux_flush_due(100_000, 50_000, 1, false, 0));
}

#[test]
fn flush_linux_cache_returns_skipped_without_backend() {
    assert_eq!(flush_linux_cache(false), PipelineCacheFlush::Skipped);
    assert_eq!(flush_linux_cache(true), PipelineCacheFlush::Skipped);
}

#[test]
fn flush_returns_skipped_and_keeps_unflushed_when_save_fails() {
    let dir = test_dir("save-err");
    let lock = Mutex::new(());
    let warmed = RwLock::new(WarmedNames {
        trusted: [("k1".to_owned(), None)].into_iter().collect(),
        candidates: HashMap::new(),
    });
    let pending = Mutex::new([("k1".to_owned(), 1u64)].into_iter().collect());
    let dirty = AtomicBool::new(true);
    let state = FlushState {
        lock: &lock,
        warmed: &warmed,
        pending: &pending,
        dirty: &dirty,
    };

    let err_complete = flush_linux_cache_with(
        &state,
        false,
        Some(dir.as_path()),
        |_| PipelineCacheFlush::Complete,
        |_, _, _| Err(std::io::Error::other("disk full")),
    );
    assert_eq!(err_complete, PipelineCacheFlush::Skipped);
    assert_eq!(pending.lock().unwrap().get("k1"), Some(&1));
    assert!(dirty.load(Relaxed));

    let err_partial = flush_linux_cache_with(
        &state,
        false,
        Some(dir.as_path()),
        |_| PipelineCacheFlush::Partial { flushed_before_epoch: 2 },
        |_, _, _| Err(std::io::Error::other("disk full")),
    );
    assert_eq!(err_partial, PipelineCacheFlush::Skipped);
    assert_eq!(pending.lock().unwrap().get("k1"), Some(&1));
    assert!(dirty.load(Relaxed));

    let no_dir = flush_linux_cache_with(
        &state,
        false,
        None,
        |_| PipelineCacheFlush::Complete,
        |_, _, _| Ok(()),
    );
    assert_eq!(no_dir, PipelineCacheFlush::Skipped);
    assert_eq!(pending.lock().unwrap().get("k1"), Some(&1));

    let ok = flush_linux_cache_with(
        &state,
        false,
        Some(dir.as_path()),
        |_| PipelineCacheFlush::Complete,
        |_, _, _| Ok(()),
    );
    assert_eq!(ok, PipelineCacheFlush::Complete);
    assert!(pending.lock().unwrap().is_empty());
    assert!(!dirty.load(Relaxed));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn flush_lock_skips_overlapping_opportunistic_and_serializes_final_last() {
    struct SharedState {
        lock: Mutex<()>,
        warmed: RwLock<WarmedNames>,
        pending: Mutex<HashMap<String, u64>>,
        dirty: AtomicBool,
    }
    impl SharedState {
        fn as_state(&self) -> FlushState<'_> {
            FlushState {
                lock: &self.lock,
                warmed: &self.warmed,
                pending: &self.pending,
                dirty: &self.dirty,
            }
        }
    }

    let dir = test_dir("flush-lock");
    let id = zero_identity();
    write_legacy_cache(&dir);
    let shared = Arc::new(SharedState {
        lock: Mutex::new(()),
        warmed: RwLock::new(WarmedNames {
            trusted: [("first".to_owned(), None)].into_iter().collect(),
            candidates: HashMap::new(),
        }),
        pending: Mutex::new([("first".to_owned(), 1u64)].into_iter().collect()),
        dirty: AtomicBool::new(true),
    });
    let saved_snapshots: Arc<Mutex<Vec<Vec<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let (opp_entered_tx, opp_entered_rx) = mpsc::channel();
    let (opp_proceed_tx, opp_proceed_rx) = mpsc::channel();

    let opp_thread = {
        let shared = Arc::clone(&shared);
        let saved = Arc::clone(&saved_snapshots);
        let dir = dir.clone();
        let id = id.clone();
        std::thread::spawn(move || {
            let state = shared.as_state();
            flush_linux_cache_with(
                &state,
                false,
                Some(dir.as_path()),
                |is_final| {
                    assert!(!is_final);
                    opp_entered_tx.send(()).unwrap();
                    opp_proceed_rx.recv().unwrap();
                    PipelineCacheFlush::Partial { flushed_before_epoch: 2 }
                },
                |d, build, names| {
                    let mut keys: Vec<String> = names.trusted.keys().cloned().collect();
                    keys.sort_unstable();
                    saved.lock().unwrap().push(keys);
                    save_warmed_names_to_uuid(d, build, names, Some(&id))
                },
            )
        })
    };
    opp_entered_rx.recv_timeout(Duration::from_secs(5)).expect("opportunistic entered");

    let mut overlapping_called = false;
    let skipped = flush_linux_cache_with(
        &shared.as_state(),
        false,
        Some(dir.as_path()),
        |_| {
            overlapping_called = true;
            PipelineCacheFlush::Complete
        },
        |_, _, _| Ok(()),
    );
    assert_eq!(skipped, PipelineCacheFlush::Skipped);
    assert!(!overlapping_called);

    shared.warmed.write().unwrap().note("second", None);
    shared.pending.lock().unwrap().insert("second".to_owned(), 2);
    shared.dirty.store(true, Relaxed);

    let (final_entered_tx, final_entered_rx) = mpsc::channel();
    let final_thread = {
        let shared = Arc::clone(&shared);
        let saved = Arc::clone(&saved_snapshots);
        let dir = dir.clone();
        let id = id.clone();
        std::thread::spawn(move || {
            let state = shared.as_state();
            flush_linux_cache_with(
                &state,
                true,
                Some(dir.as_path()),
                |is_final| {
                    assert!(is_final);
                    final_entered_tx.send(()).unwrap();
                    PipelineCacheFlush::Complete
                },
                |d, build, names| {
                    let mut keys: Vec<String> = names.trusted.keys().cloned().collect();
                    keys.sort_unstable();
                    saved.lock().unwrap().push(keys);
                    save_warmed_names_to_uuid(d, build, names, Some(&id))
                },
            )
        })
    };
    assert!(final_entered_rx.recv_timeout(Duration::from_millis(80)).is_err());

    opp_proceed_tx.send(()).unwrap();
    assert_eq!(
        opp_thread.join().unwrap(),
        PipelineCacheFlush::Partial { flushed_before_epoch: 2 }
    );
    assert_eq!(final_thread.join().unwrap(), PipelineCacheFlush::Complete);

    let snapshots = saved_snapshots.lock().unwrap();
    assert_eq!(
        *snapshots,
        vec![
            vec!["first".to_owned()],
            vec!["first".to_owned(), "second".to_owned()],
        ]
    );
    let on_disk = load_warmed_names_from_uuid(&dir, crate::shader_cache::build_hash_hex(), Some(&id));
    assert!(on_disk.trusted.contains_key("first"));
    assert!(on_disk.trusted.contains_key("second"));
    assert!(shared.pending.lock().unwrap().is_empty());
    assert!(!shared.dirty.load(Relaxed));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn linux_invalidate_warmed_clears_trusted_and_unflushed_for_recompile() {
    let key = "f5_invalidate_probe_miss_key";
    linux_note_warmed(key);
    assert_eq!(linux_warm_check(key, || None), WarmCheck::Trusted);
    linux_invalidate_warmed(key);
    assert_eq!(linux_warm_check(key, || None), WarmCheck::Compile);
    assert!(!unflushed().contains_key(key));
}

#[test]
fn warmed_name_still_compiles_when_unless_on_disk_is_disabled() {
    let name = "f5_compute_probe_miss_name";
    let expected = vesuvite_gpu_abi::PipelineId(std::num::NonZeroU64::new(99).unwrap());
    linux_note_warmed(name);
    let mut created = false;
    let (res, passed) = unless_on_disk(false, || {
        super::lookup::pipeline(name, "compute", || {
            created = true;
            Ok(expected)
        })
        .ok()
    });
    assert!(!passed);
    assert!(created);
    assert_eq!(res, Some(expected));
    linux_invalidate_warmed(name);
}

static MADE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn note_key_warmed_in_records_key_and_fingerprint_without_counting_made() {
    let _guard = MADE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let state = RwLock::new(WarmedNames::default());
    let key = format!("l5_note_in_key_{}", std::process::id());
    let before = MADE.load(Relaxed);
    note_key_warmed_in(&state, &key, Some(FP_A));
    let names = state.read().unwrap();
    assert_eq!(names.trusted.get(&key), Some(&Some(FP_A)));
    drop(names);
    assert_eq!(MADE.load(Relaxed), before);
    unflushed().remove(&key);
}

#[test]
fn compile_through_lookup_pipeline_times_driver_and_leaves_name_unwarmed() {
    let name = format!("l5_driver_ns_name_{}", std::process::id());
    let expected = vesuvite_gpu_abi::PipelineId(std::num::NonZeroU64::new(7).unwrap());
    let before = LINUX_DRIVER_NS.load(Relaxed);
    let (res, passed) = unless_on_disk(false, || {
        super::lookup::pipeline(&name, "graphics", || {
            std::thread::sleep(std::time::Duration::from_millis(2));
            Ok(expected)
        })
        .ok()
    });
    assert!(!passed);
    assert_eq!(res, Some(expected));
    assert!(!linux_key_warmed(&name));
    assert!(LINUX_DRIVER_NS.load(Relaxed) >= before + 1_000_000);
}

#[test]
fn pbin_restore_times_pbin_restore_ns_without_incrementing_driver_ns() {
    let name = format!("w17_pbin_restore_ns_name_{}", std::process::id());
    let expected = vesuvite_gpu_abi::PipelineId(std::num::NonZeroU64::new(8).unwrap());
    let before_pbin = LINUX_PBIN_RESTORE_NS.load(Relaxed);
    let (res, passed) = unless_on_disk(false, || {
        super::lookup::pipeline_with_restore_check(
            &name,
            "graphics",
            || {
                std::thread::sleep(std::time::Duration::from_millis(2));
                Ok(expected)
            },
            || true,
        )
        .ok()
    });
    assert!(!passed);
    assert_eq!(res, Some(expected));
    assert!(!linux_key_warmed(&name));
    assert!(LINUX_PBIN_RESTORE_NS.load(Relaxed) >= before_pbin + 1_000_000);

    let local_driver = AtomicU64::new(0);
    let local_pbin = AtomicU64::new(0);
    let restored = super::lookup::pipeline_with_counters(
        &name,
        "graphics",
        || {
            std::thread::sleep(std::time::Duration::from_millis(2));
            Ok(expected)
        },
        || true,
        &local_driver,
        &local_pbin,
    );
    assert_eq!(restored.ok(), Some(expected));
    assert_eq!(local_driver.load(Relaxed), 0);
    assert!(local_pbin.load(Relaxed) >= 1_000_000);

    let local_driver_compile = AtomicU64::new(0);
    let local_pbin_compile = AtomicU64::new(0);
    let compiled = super::lookup::pipeline_with_counters(
        &name,
        "graphics",
        || {
            std::thread::sleep(std::time::Duration::from_millis(2));
            Ok(expected)
        },
        || false,
        &local_driver_compile,
        &local_pbin_compile,
    );
    assert_eq!(compiled.ok(), Some(expected));
    assert!(local_driver_compile.load(Relaxed) >= 1_000_000);
    assert_eq!(local_pbin_compile.load(Relaxed), 0);
}

#[test]
fn count_warm_compiled_increments_made() {
    let _guard = MADE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = MADE.load(Relaxed);
    linux_count_warm_compiled();
    assert_eq!(MADE.load(Relaxed), before + 1);
}

#[test]
fn all_cache_mode_suffixes_and_stacks_enforce_uuid_and_block_legacy_fallback() {
    let dir = test_dir("all-mode-suffixes");
    let matching = dir.join("matching.bin");
    let mismatched = dir.join("mismatched.bin");
    std::fs::write(&matching, cache_bytes(UUID)).unwrap();
    std::fs::write(&mismatched, cache_bytes(OTHER_UUID)).unwrap();
    std::fs::write(dir.join(VK_CACHE_FILE), cache_bytes(UUID)).unwrap();

    let single_suffixes = [
        vesuvite_gpu_abi::identity::CacheModeBit::Maint8.suffix(),
        vesuvite_gpu_abi::identity::CacheModeBit::Descbuf.suffix(),
        vesuvite_gpu_abi::identity::CacheModeBit::Eds3DepthClip.suffix(),
        vesuvite_gpu_abi::identity::CacheModeBit::Eds3PolygonMode.suffix(),
        vesuvite_gpu_abi::identity::CacheModeBit::Lto.suffix(),
        vesuvite_gpu_abi::identity::CacheModeBit::DepthBiasControl.suffix(),
        vesuvite_gpu_abi::identity::CacheModeBit::DepthClampZeroOne.suffix(),
        vesuvite_gpu_abi::identity::CacheModeBit::Rba.suffix(),
        vesuvite_gpu_abi::identity::CacheModeBit::Rba2.suffix(),
        vesuvite_gpu_abi::identity::CacheModeBit::Ria2.suffix(),
    ];
    let mut keys: Vec<String> = single_suffixes.iter().map(|s| format!("{UUID}{s}")).collect();
    keys.push(format!("{UUID}-descbuf-eds3dc-lto-rba2-ria2"));
    keys.push(format!("{UUID}-maint8-descbuf-eds3dc-eds3pm-lto-dbc-dczo-rba-rba2-ria2"));

    for key in &keys {
        assert!(vk_cache_file_matches(&matching, Some(key)), "should match {key}");
        assert!(!vk_cache_file_matches(&mismatched, Some(key)), "should reject {key}");
        assert!(!vk_cache_valid_for(&dir, Some(key)), "legacy fallback must be blocked for {key}");

        let primary = vk_cache_path(&dir, Some(key));
        std::fs::write(&primary, cache_bytes(OTHER_UUID)).unwrap();
        assert!(!vk_cache_valid_for(&dir, Some(key)), "mismatched primary must be rejected for {key}");
        std::fs::write(&primary, cache_bytes(UUID)).unwrap();
        assert!(vk_cache_valid_for(&dir, Some(key)), "matching primary must be accepted for {key}");
        let _ = std::fs::remove_file(&primary);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn assert_table_key_isolated(dir: &Path, key: &str) {
    use vesuvite_gpu_abi::identity::{CacheModeBit, parse_vk_cache_uuid, strip_vk_cache_mode_suffixes};
    let expected = parse_vk_cache_uuid(UUID).unwrap();
    assert_eq!(strip_vk_cache_mode_suffixes(key), UUID, "strip must reach the base UUID for {key}");
    assert_eq!(parse_vk_cache_uuid(key), Some(expected), "parse must succeed for {key}");
    assert!(vk_cache_file_matches(&dir.join("matching.bin"), Some(key)), "should match {key}");
    assert!(!vk_cache_file_matches(&dir.join("mismatched.bin"), Some(key)), "should reject {key}");
    if key.ends_with(CacheModeBit::DriverCache.suffix()) || key.ends_with(CacheModeBit::PipelineBinary.suffix()) {
        assert!(vk_cache_valid_for(dir, Some(key)), "driver-managed tail must bypass the blob check for {key}");
        return;
    }
    assert!(!vk_cache_valid_for(dir, Some(key)), "legacy fallback must be blocked for {key}");
    let primary = vk_cache_path(dir, Some(key));
    assert_ne!(primary, dir.join(VK_CACHE_FILE), "suffixed key must not share the legacy path: {key}");
    std::fs::write(&primary, cache_bytes(OTHER_UUID)).unwrap();
    assert!(!vk_cache_valid_for(dir, Some(key)), "mismatched primary must be rejected for {key}");
    std::fs::write(&primary, cache_bytes(UUID)).unwrap();
    assert!(vk_cache_valid_for(dir, Some(key)), "matching primary must be accepted for {key}");
    let _ = std::fs::remove_file(&primary);
}

#[test]
fn every_table_suffix_single_and_stacked_pair_is_isolated_from_legacy() {
    use vesuvite_gpu_abi::identity::{CACHE_MODE_TABLE, CacheModeSet, CacheTail, parse_vk_cache_uuid};
    let dir = test_dir("t7-table-suffixes");
    std::fs::write(dir.join("matching.bin"), cache_bytes(UUID)).unwrap();
    std::fs::write(dir.join("mismatched.bin"), cache_bytes(OTHER_UUID)).unwrap();
    std::fs::write(dir.join(VK_CACHE_FILE), cache_bytes(UUID)).unwrap();
    assert!(vk_cache_valid_for(&dir, Some(UUID)), "bare UUID keeps the legacy fallback");

    let mut checked = 0usize;
    for &(_, s1, _) in &CACHE_MODE_TABLE {
        assert_table_key_isolated(&dir, &format!("{UUID}{s1}"));
        checked += 1;
        for &(_, s2, _) in &CACHE_MODE_TABLE {
            if s1 != s2 {
                assert_table_key_isolated(&dir, &format!("{UUID}{s1}{s2}"));
                checked += 1;
            }
        }
    }
    let n = CACHE_MODE_TABLE.len();
    assert_eq!(checked, n + n * (n - 1));

    for &(bit, _, pbin_bit) in &CACHE_MODE_TABLE {
        if pbin_bit.is_none() {
            continue;
        }
        for tail in [CacheTail::Pbin, CacheTail::Drv] {
            let key = CacheModeSet::EMPTY.with_bit(bit, true).with_tail(tail).key(UUID);
            assert!(key.ends_with(tail.suffix().unwrap()), "tail must be last in {key}");
            assert_table_key_isolated(&dir, &key);
        }
    }

    for &(_, s1, _) in &CACHE_MODE_TABLE {
        for bad in [format!("{UUID}-bogus"), format!("{UUID}{s1}-bogus"), format!("{UUID}-bogus{s1}")] {
            assert_eq!(parse_vk_cache_uuid(&bad), None, "unknown suffix must not parse: {bad}");
            assert!(!vk_cache_file_matches(&dir.join("matching.bin"), Some(&bad)), "file match must reject {bad}");
            assert!(!vk_cache_valid_for(&dir, Some(&bad)), "valid_for must reject {bad}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn malformed_or_unknown_suffix_uuids_fail_closed() {
    let dir = test_dir("fail-closed");
    let matching = dir.join("matching.bin");
    std::fs::write(&matching, cache_bytes(UUID)).unwrap();
    std::fs::write(dir.join(VK_CACHE_FILE), cache_bytes(UUID)).unwrap();

    let invalid_uuids = [
        String::new(),
        format!("{UUID}-unknown"),
        format!("{UUID}-eds3dc-unknown"),
        format!("{UUID}-unknown-drv"),
        format!("{UUID}-unknown-pbin"),
        "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz".to_owned(),
        UUID.to_ascii_uppercase(),
        UUID[..16].to_owned(),
    ];

    for bad in &invalid_uuids {
        assert!(!vk_cache_file_matches(&matching, Some(bad)), "file match must reject {bad:?}");
        let primary = vk_cache_path(&dir, Some(bad));
        std::fs::write(&primary, cache_bytes(UUID)).unwrap();
        assert!(!vk_cache_valid_for(&dir, Some(bad)), "valid_for must reject {bad:?}");
        if primary != dir.join(VK_CACHE_FILE) {
            let _ = std::fs::remove_file(&primary);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn invalid_header_size_is_rejected() {
    let dir = test_dir("bad-header-size");
    let small_path = dir.join("small.bin");
    let mut small = cache_bytes(UUID);
    small[0..4].copy_from_slice(&16u32.to_le_bytes());
    std::fs::write(&small_path, &small).unwrap();
    assert!(!vk_cache_file_matches(&small_path, Some(UUID)));
    assert!(!vk_cache_file_matches(&small_path, Some(&zero_identity())));

    let oversize_path = dir.join("oversize.bin");
    let mut oversize = cache_bytes(UUID);
    oversize[0..4].copy_from_slice(&128u32.to_le_bytes());
    std::fs::write(&oversize_path, &oversize).unwrap();
    assert!(!vk_cache_file_matches(&oversize_path, Some(UUID)));
    assert!(!vk_cache_file_matches(&oversize_path, Some(&zero_identity())));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn no_identity_is_a_cold_miss_even_with_a_legacy_cache() {
    let dir = test_dir("no-identity-cold");
    let matching = dir.join("matching.bin");
    std::fs::write(&matching, cache_bytes(UUID)).unwrap();
    std::fs::write(dir.join(VK_CACHE_FILE), cache_bytes(UUID)).unwrap();
    let id = CacheIdentity::parse(UUID).unwrap();
    let warmed = vk_warmed_path(&dir, Some(&id));
    let text = "#build=b1\n#v=2\nk\n";
    std::fs::write(&warmed, text).unwrap();
    let legacy_warmed = dir.join(VK_WARMED_FILE);
    std::fs::write(&legacy_warmed, text).unwrap();
    assert!(!vk_cache_file_matches::<CacheIdentity>(&matching, None));
    assert!(!vk_cache_valid_for::<CacheIdentity>(&dir, None));
    assert!(load_warmed_names_from_uuid::<CacheIdentity>(&dir, "b1", None).is_empty());
    assert_eq!(std::fs::read_to_string(&warmed).unwrap(), text);
    assert_eq!(std::fs::read_to_string(&legacy_warmed).unwrap(), text);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn no_identity_never_writes_warmed_names() {
    let dir = test_dir("no-identity-save");
    write_legacy_cache(&dir);
    let mut names = WarmedNames::default();
    names.note("must_not_persist", None);
    save_warmed_names_to_uuid::<CacheIdentity>(&dir, "b1", &names, None).unwrap();
    let written: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(written, vec![std::ffi::OsString::from(VK_CACHE_FILE)]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn malformed_uuid_is_no_identity() {
    let malformed = [
        String::new(),
        format!("{UUID}-unknown"),
        format!("{UUID}-maint8-unknown"),
        "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz".to_owned(),
        UUID.to_ascii_uppercase(),
        UUID[..16].to_owned(),
    ];
    for bad in &malformed {
        assert_eq!(CacheIdentity::parse(bad), None, "{bad:?} must not parse");
    }
    let id = CacheIdentity::parse(&format!("{UUID}-maint8-descbuf")).unwrap();
    assert_eq!(id.hex(), format!("{UUID}-maint8-descbuf"));
    assert_eq!(id.uuid(), vesuvite_gpu_abi::parse_vk_cache_uuid(UUID));
}
