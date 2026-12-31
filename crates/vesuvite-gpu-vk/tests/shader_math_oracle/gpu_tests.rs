//! CPU tests of the oracle pipeline-cache persistence and the CPU worker pool.

use super::gpu::*;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

mod pipeline_cache_tests {
    use super::*;

    fn sample_key() -> PipelineCacheKey {
        PipelineCacheKey {
            vendor_id: 0x10de,
            device_id: 0x2684,
            driver_version: 0x89ab_cdef,
            pipeline_cache_uuid: [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe],
        }
    }

    fn header_v1(header_size: u32, header_version: u32, key: &PipelineCacheKey, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + payload.len());
        out.extend_from_slice(&header_size.to_le_bytes());
        out.extend_from_slice(&header_version.to_le_bytes());
        out.extend_from_slice(&key.vendor_id.to_le_bytes());
        out.extend_from_slice(&key.device_id.to_le_bytes());
        out.extend_from_slice(&key.pipeline_cache_uuid);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn valid_header_requires_exact_v1_size_of_32_bytes() {
        let key = sample_key();
        assert!(validate_pipeline_cache_header(&header_v1(32, 1, &key, &[]), &key));
        assert!(validate_pipeline_cache_header(&header_v1(32, 1, &key, &[0xaa; 24]), &key));
        assert!(!validate_pipeline_cache_header(&header_v1(48, 1, &key, &[0xbb; 32]), &key));
    }

    #[test]
    fn uuid_mismatch_is_rejected() {
        let key = sample_key();
        for idx in 0..16 {
            let mut wrong = key;
            wrong.pipeline_cache_uuid[idx] ^= 0x01;
            let bytes = header_v1(32, 1, &wrong, &[0xcc; 16]);
            assert!(!validate_pipeline_cache_header(&bytes, &key), "flipped uuid byte {idx} must be rejected");
        }
    }

    #[test]
    fn vendor_device_and_version_mismatches_are_rejected() {
        let key = sample_key();
        let wrong_vendor = PipelineCacheKey { vendor_id: 0x1002, ..key };
        let wrong_device = PipelineCacheKey { device_id: 0x164e, ..key };
        assert!(!validate_pipeline_cache_header(&header_v1(32, 1, &wrong_vendor, &[0; 8]), &key));
        assert!(!validate_pipeline_cache_header(&header_v1(32, 1, &wrong_device, &[0; 8]), &key));
        assert!(!validate_pipeline_cache_header(&header_v1(32, 0, &key, &[0; 8]), &key));
        assert!(!validate_pipeline_cache_header(&header_v1(32, 2, &key, &[0; 8]), &key));
    }

    #[test]
    fn truncated_buffers_and_invalid_header_sizes_are_rejected() {
        let key = sample_key();
        let full = header_v1(32, 1, &key, &[0; 8]);
        for len in [0usize, 1, 15, 16, 31] {
            assert!(!validate_pipeline_cache_header(&full[..len], &key), "truncated len {len} must be rejected");
        }
        assert!(!validate_pipeline_cache_header(&header_v1(0, 1, &key, &[0; 8]), &key));
        assert!(!validate_pipeline_cache_header(&header_v1(31, 1, &key, &[0; 8]), &key));
        assert!(!validate_pipeline_cache_header(&header_v1(41, 1, &key, &[0; 8]), &key));
        assert!(!validate_pipeline_cache_header(&header_v1(u32::MAX, 1, &key, &[0; 8]), &key));
    }

    #[test]
    fn cache_dir_filename_and_atomic_write_are_deterministic_and_clean() {
        let key = sample_key();
        assert_eq!(
            key.filename("shader_opt_diff"),
            "vkpc_10de_2684_89abcdef_0123456789abcdef1032547698badcfe_shader_opt_diff.bin"
        );
        assert_eq!(strip_cargo_hash("shader_opt_diff-0123456789abcdef"), "shader_opt_diff");
        assert_eq!(strip_cargo_hash("shader_opt_diff"), "shader_opt_diff");
        let fallback = Path::new("/private/workspace/target");
        let os = |s: &str| Some(OsString::from(s));
        let all = CacheDirEnv { oracle_dir: os("/oracle/vkpc"), xdg_cache_home: os("/xdg"), home: os("/home/u"), cargo_target_dir: os("/tmp/custom-target") };
        assert_eq!(pipeline_cache_dir_from(&all, fallback), PathBuf::from("/oracle/vkpc"));
        let xdg = CacheDirEnv { oracle_dir: os(""), ..all.clone() };
        assert_eq!(pipeline_cache_dir_from(&xdg, fallback), PathBuf::from("/xdg/vesuvite/oracle-vk-cache"));
        let home = CacheDirEnv { xdg_cache_home: None, ..xdg.clone() };
        assert_eq!(pipeline_cache_dir_from(&home, fallback), PathBuf::from("/home/u/.cache/vesuvite/oracle-vk-cache"));
        assert_eq!(pipeline_cache_dir_from(&CacheDirEnv { xdg_cache_home: os(""), ..home.clone() }, fallback), PathBuf::from("/home/u/.cache/vesuvite/oracle-vk-cache"));
        let target = CacheDirEnv { home: os(""), ..home.clone() };
        assert_eq!(pipeline_cache_dir_from(&target, fallback), PathBuf::from("/tmp/custom-target/test-vk-cache"));
        let bare = CacheDirEnv { cargo_target_dir: None, ..target.clone() };
        assert_eq!(pipeline_cache_dir_from(&bare, fallback), PathBuf::from("/private/workspace/target/test-vk-cache"));
        assert_eq!(pipeline_cache_dir_from(&CacheDirEnv { cargo_target_dir: os(""), ..bare.clone() }, fallback), PathBuf::from("/private/workspace/target/test-vk-cache"));
        assert_ne!(pipeline_cache_dir_from(&CacheDirEnv::default(), &default_target_dir()), std::env::temp_dir().join("vesuvite-test-vk-cache"));

        let test_root = std::env::var_os("CARGO_TARGET_DIR").filter(|s| !s.is_empty()).map(PathBuf::from).unwrap_or_else(default_target_dir);
        let dir = test_root.join(format!("vesuvite-vkpc-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let target = dir.join(key.filename("unit"));
        let first = header_v1(32, 1, &key, b"first");
        let second = header_v1(32, 1, &key, b"second-payload");
        atomic_write_file(&target, &first).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), first);
        atomic_write_file(&target, &second).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), second);
        let entries: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(entries.len(), 1, "no temporary files should remain after atomic rename: {entries:?}");
        #[cfg(unix)]
        {
            use std::os::unix::fs::{PermissionsExt, symlink};
            let victim = dir.join("victim.txt");
            std::fs::write(&victim, b"preserve-me").unwrap();
            let file_name = target.file_name().unwrap().to_str().unwrap();
            let pid = std::process::id();
            for seq in 0..8u64 {
                let _ = symlink(&victim, dir.join(format!(".{file_name}.tmp.{pid}.{seq}")));
            }
            let third = header_v1(32, 1, &key, b"third-payload");
            atomic_write_file(&target, &third).unwrap();
            assert_eq!(std::fs::read(&victim).unwrap(), b"preserve-me");
            assert_eq!(std::fs::read(&target).unwrap(), third);

            let external_dir = test_root.join(format!("vesuvite-vkpc-ext-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&external_dir);
            std::fs::create_dir_all(&external_dir).unwrap();
            std::fs::write(external_dir.join("cache.bin"), &third).unwrap();
            std::fs::set_permissions(&external_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
            let link_dir = test_root.join(format!("vesuvite-vkpc-link-{}", std::process::id()));
            let _ = std::fs::remove_file(&link_dir);
            symlink(&external_dir, &link_dir).unwrap();
            let err = atomic_write_file(&link_dir.join("cache.bin"), &third).unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);
            assert!(read_private_cache_file(&link_dir.join("cache.bin")).is_none());
            assert_eq!(std::fs::metadata(&external_dir).unwrap().permissions().mode() & 0o777, 0o755);
            let err_public = atomic_write_file(&external_dir.join("cache.bin"), &third).unwrap_err();
            assert_eq!(err_public.kind(), std::io::ErrorKind::PermissionDenied);
            assert!(read_private_cache_file(&external_dir.join("cache.bin")).is_none());
            assert_eq!(std::fs::metadata(&external_dir).unwrap().permissions().mode() & 0o777, 0o755);
            std::fs::remove_file(&link_dir).unwrap();
            std::fs::remove_dir_all(&external_dir).unwrap();
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn on_both_runs_its_two_sides_at_the_same_time_and_keeps_their_order() {
        use std::sync::mpsc::channel;
        use std::time::Duration;
        let (to_b, from_a) = channel::<&str>();
        let (to_a, from_b) = channel::<&str>();
        let wait = Duration::from_secs(10);
        let (a, b) = on_both(
            move || {
                to_b.send("a").unwrap();
                from_b.recv_timeout(wait).map_err(|e| format!("a never met b: {e}"))
            },
            move || {
                to_a.send("b").unwrap();
                from_a.recv_timeout(wait).map_err(|e| format!("b never met a: {e}"))
            },
        );
        assert_eq!((a, b), (Ok("b"), Ok("a")), "each side must observe the other while it is still running");
        let panicked = std::panic::catch_unwind(|| on_both(|| 1, || -> u32 { panic!("side b") }));
        assert!(panicked.is_err(), "a panic on either side must reach the caller");
    }

    #[test]
    fn pipeline_factories_are_shareable_across_creation_threads() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<PipelineFactory<'static>>();
        assert_send_sync::<PersistentPipelineCache>();
    }

    #[test]
    fn parallel_map_preserves_deterministic_input_order() {
        let inputs: Vec<usize> = (0..64).collect();
        let got = parallel_map(&inputs, |i, &v| (i, v * 3 + 1));
        let want: Vec<(usize, usize)> = (0..64).map(|i| (i, i * 3 + 1)).collect();
        assert_eq!(got, want);
        assert!(parallel_map::<usize, usize>(&[], |_, &v| v).is_empty());
    }
}

mod records_tests {
    use std::collections::BTreeMap;

    use ash::vk;
    use vesuvite_gpu_abi::push_plan::{RootKind, Side, StagePlan, Wanted, What, place_roots};

    use super::records_host::bound::Bound;
    use super::records_host::form::check_reads;
    use super::*;

    /// A plan of table 0, whose entry 0 is taken by its slot, and two constants at root parameter 1; and the first word of these.
    fn plan() -> (StagePlan, u8) {
        let roots = place_roots([(0, RootKind::Table), (1, RootKind::Constants(2))]).expect("roots");
        let at = roots[1].at;
        (StagePlan::seal(Side::Compute, roots, vec![Wanted { slot: 0, entry: 0, what: What::Slot }], None, 0).expect("a plan"), at)
    }

    /// A module that loads word `word` of push data and nothing else.
    fn reads(word: u32) -> Vec<u32> {
        let mut out = vec![0x0723_0203, 0x0001_0600, 0, 100, 0];
        for op in [&[21, 1, 32, 0][..], &[59, 2, 3, 9], &[43, 1, 4, 0], &[43, 1, 5, word], &[65, 2, 6, 3, 4, 5]] {
            out.push((op.len() as u32) << 16 | op[0]);
            out.extend(&op[1..]);
        }
        out
    }

    #[test]
    fn a_constant_the_fixture_never_set_may_not_be_read() {
        let (plan, at) = plan();
        let bound = Bound { views: Vec::new(), root_views: BTreeMap::new(), constant: &|slot, dword| (dword == 0).then_some(u32::from(slot) + 6), quad_mask: None };
        let (form, _) = bound.fill(Some(&plan), None, 0, &[]).expect("a form");
        let run = |word: u8| check_reads("a program", &reads(word.into()), Some(Side::Compute), &form);
        assert_eq!(run(at), Ok(()));
        assert!(run(at + 1).unwrap_err().to_string().contains(&format!("push word {}", at + 1)));
    }

    /// `constant_bytes` of the game, vesuvite-gpu/src/descriptor/host/linux/buffer_views.rs.
    #[test]
    fn constants_end_where_the_game_cuts_them() {
        use super::records_host::form::constant_bytes;
        for (view, record) in [(1, 16), (16, 16), (17, 32), (0xfff1, 0x1_0000), (0x1_0000, 0x1_0000), (0x1_0001, 0x1_0000), (1 << 20, 0x1_0000)] {
            assert_eq!(constant_bytes(view), record, "{view:#x}");
        }
    }

    #[test]
    fn behind_a_typed_view_stands_its_unsigned_twin_and_behind_any_other_nothing() {
        let texel = |format| Set0Desc::Texel { buf: 0, offset: 16, range: 64, format };
        let buffer = Set0Desc::Buffer { buf: 0, offset: 0, range: 16 };
        let binding = |ty, slots| Set0Binding { binding: 0, ty, slots };
        let half = texel(vk::Format::R16G16B16A16_SFLOAT);
        let job = CorpusJob {
            spirv: &[],
            required_subgroup_size: None,
            groups: [1; 3],
            push: [0; PUSH_BYTES as usize],
            push_ptrs: Vec::new(),
            buffers: vec![vec![0; 64]],
            ptrs: Vec::new(),
            set0: vec![
                binding(vk::DescriptorType::UNIFORM_TEXEL_BUFFER, vec![Set0Desc::Null, Set0Desc::Null, half, texel(vk::Format::R32_UINT)]),
                binding(vk::DescriptorType::STORAGE_BUFFER, vec![Set0Desc::Null, buffer, buffer, Set0Desc::Null]),
                binding(vk::DescriptorType::SAMPLED_IMAGE, vec![Set0Desc::Null, Set0Desc::Null, Set0Desc::Image { image: 0 }, Set0Desc::Null]),
            ],
            images: Vec::new(),
            samplers: Vec::new(),
            records: None,
        };
        let bound = Bound { views: Vec::new(), root_views: BTreeMap::new(), constant: &|_, _| None, quad_mask: None };
        let job = job.onto_records(Some(&plan().0), None, 0, 1, &bound).expect("a job on records");
        let slots = |n: usize| job.set0[n].slots[2..].to_vec();
        let null = Set0Desc::Null;
        assert_eq!(slots(0), [null, null, half, texel(vk::Format::R16G16B16A16_UINT), texel(vk::Format::R32_UINT), texel(vk::Format::R32_UINT)]);
        assert_eq!(slots(1), [buffer, null, buffer, null, null, null], "the loop reports at slot 2, then the view");
        assert_eq!(slots(2), [null, null, Set0Desc::Image { image: 0 }, null, null, null]);
    }
}
