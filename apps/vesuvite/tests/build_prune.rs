#[allow(dead_code)]
#[path = "../build.rs"]
mod build_script;

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("vesuvite-build-prune-{label}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn touch(path: &Path, bytes: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, bytes).unwrap();
}

fn native_root(dir: &Path) -> build_script::OutputRoot {
    build_script::OutputRoot { target_dir: dir.to_path_buf(), cross_subdir: None }
}

#[test]
fn resolve_target_dir_priorities_and_output_root() {
    let repo = Path::new("/workspace/vesuvite");
    let empty_cfg = build_script::CargoBuildConfig::default();
    let host = "x86_64-unknown-linux-gnu";
    let cli_out = Path::new("/cli-target/debug/build/vesuvite-abcdef0123456789/out");
    let rel_from_pkg_out = Path::new("/workspace/vesuvite/apps/vesuvite/rel-target/debug/build/vesuvite-abcdef0123456789/out");
    let triple_named_native_out = Path::new("/tmp/x86_64-unknown-linux-gnu/debug/build/vesuvite-abcdef0123456789/out");
    let cross_out = Path::new("/derived/target/x86_64-pc-windows-msvc/release/build/vesuvite-abcdef0123456789/out");
    let separate_build_out = Path::new("/separate-build-dir/debug/build/vesuvite-abcdef0123456789/out");

    assert_eq!(
        build_script::resolve_target_dir(
            repo,
            None,
            Some(OsStr::new("/tmp/x86_64-unknown-linux-gnu")),
            None,
            None,
            &empty_cfg,
            Some(triple_named_native_out),
            host,
            host,
        ),
        Ok(PathBuf::from("/tmp/x86_64-unknown-linux-gnu")),
    );

    assert_eq!(
        build_script::resolve_target_dir(
            repo,
            Some(OsStr::new("/authoritative-target")),
            Some(OsStr::new("/env-target")),
            None,
            None,
            &empty_cfg,
            Some(separate_build_out),
            host,
            host,
        ),
        Ok(PathBuf::from("/authoritative-target")),
    );

    assert!(
        build_script::resolve_target_dir(
            repo,
            Some(OsStr::new("rel-override")),
            None,
            None,
            None,
            &empty_cfg,
            Some(cli_out),
            host,
            host,
        )
        .is_err()
    );

    let explicit_target_tmp = TempDir::new("explicit-host-target");
    let explicit_root = explicit_target_tmp.path().join("target");
    touch(&explicit_root.join("CACHEDIR.TAG"), b"Signature: 8a477f597d28d172789f06886806bc55\n");
    let explicit_host_out = explicit_root.join(host).join("debug/build/vesuvite-abcdef0123456789/out");
    assert_eq!(
        build_script::resolve_target_dir(
            repo,
            None,
            None,
            None,
            None,
            &empty_cfg,
            Some(&explicit_host_out),
            host,
            host,
        ),
        Ok(explicit_root),
    );

    assert_eq!(
        build_script::resolve_target_dir(
            repo,
            None,
            Some(OsStr::new("/env-target")),
            None,
            None,
            &empty_cfg,
            Some(cli_out),
            host,
            host,
        ),
        Ok(PathBuf::from("/cli-target")),
    );

    assert_eq!(
        build_script::resolve_target_dir(
            repo,
            None,
            Some(OsStr::new("rel-target")),
            None,
            None,
            &empty_cfg,
            Some(rel_from_pkg_out),
            host,
            host,
        ),
        Ok(PathBuf::from("/workspace/vesuvite/apps/vesuvite/rel-target")),
    );

    assert_eq!(
        build_script::resolve_target_dir(
            repo,
            None,
            Some(OsStr::new("/abs/custom-target")),
            None,
            Some(OsStr::new("/separate-build-dir")),
            &empty_cfg,
            Some(separate_build_out),
            host,
            host,
        ),
        Ok(PathBuf::from("/abs/custom-target")),
    );

    assert_eq!(
        build_script::resolve_target_dir(
            repo,
            None,
            Some(OsStr::new("target")),
            None,
            Some(OsStr::new("/separate-build-dir")),
            &empty_cfg,
            Some(separate_build_out),
            host,
            host,
        ),
        Ok(repo.join("target")),
    );

    let cfg_with_build_dir = build_script::CargoBuildConfig {
        target_dir: Some(PathBuf::from("/cfg-target")),
        build_dir: Some(PathBuf::from("/separate-build-dir")),
    };
    assert_eq!(
        build_script::resolve_target_dir(
            repo,
            None,
            None,
            None,
            None,
            &cfg_with_build_dir,
            Some(separate_build_out),
            host,
            host,
        ),
        Ok(PathBuf::from("/cfg-target")),
    );

    let cfg_build_dir_only = build_script::CargoBuildConfig {
        target_dir: None,
        build_dir: Some(PathBuf::from("/separate-build-dir")),
    };
    assert_eq!(
        build_script::resolve_target_dir(
            repo,
            None,
            None,
            None,
            None,
            &cfg_build_dir_only,
            Some(separate_build_out),
            host,
            host,
        ),
        Ok(repo.join("target")),
    );

    assert_eq!(
        build_script::resolve_target_dir(
            repo,
            None,
            None,
            None,
            None,
            &empty_cfg,
            Some(cross_out),
            "x86_64-pc-windows-msvc",
            host,
        ),
        Ok(PathBuf::from("/derived/target")),
    );

    assert_eq!(
        build_script::resolve_target_dir(
            repo,
            None,
            None,
            None,
            None,
            &empty_cfg,
            None,
            host,
            host,
        ),
        Ok(repo.join("target")),
    );

    assert_eq!(
        build_script::output_root_for(
            repo,
            None,
            None,
            None,
            None,
            &empty_cfg,
            Some(cross_out),
            false,
            "x86_64-pc-windows-msvc",
            host,
        ),
        Ok(build_script::OutputRoot {
            target_dir: PathBuf::from("/derived/target"),
            cross_subdir: Some(String::from("x86_64-pc-windows-msvc")),
        }),
    );

    let linux_cross_out = Path::new("/derived/target/x86_64-unknown-linux-gnu/release/build/vesuvite-abcdef0123456789/out");
    assert_eq!(
        build_script::output_root_for(
            repo,
            None,
            None,
            None,
            None,
            &empty_cfg,
            Some(linux_cross_out),
            true,
            host,
            "x86_64-pc-windows-msvc",
        ),
        Ok(build_script::OutputRoot {
            target_dir: PathBuf::from("/derived/target"),
            cross_subdir: None,
        }),
    );

    let tmp = TempDir::new("cargo-config");
    let ws = tmp.path().join("ws");
    let pkg = ws.join("apps/vesuvite");
    fs::create_dir_all(&pkg).unwrap();
    touch(
        &ws.join(".cargo/config.toml"),
        b"[build]\ntarget-dir = \"custom-artifacts\"\nbuild-dir = \"custom-build\"\n",
    );
    let parsed = build_script::read_cargo_build_config(&pkg, None);
    assert_eq!(parsed.target_dir, Some(ws.join("custom-artifacts")));
    assert_eq!(parsed.build_dir, Some(ws.join("custom-build")));
}

#[test]
fn prune_removes_retired_stale_artifacts_and_variant_sidecars() {
    let tmp = TempDir::new("prune-all");
    let out_root = tmp.path();
    let active_hash = "0123456789abcdef";

    let mut source_files = vec![
        PathBuf::from(format!("shaders/replace/{active_hash}.compute.hlsl")),
        PathBuf::from(format!("shaders/replace/{active_hash}.compute.views")),
        PathBuf::from(format!("shaders/replace/{active_hash}.compute.interface")),
        PathBuf::from("shaders/replace/common.hlsli"),
    ];
    for retired in build_script::retired::RETIRED_COMPUTE {
        source_files.push(PathBuf::from(format!("shaders/replace/{retired}.compute.hlsl")));
        source_files.push(PathBuf::from(format!("shaders/replace/{retired}.compute.views")));
        source_files.push(PathBuf::from(format!("shaders/replace/{retired}.compute.interface")));
    }

    for retired in build_script::retired::RETIRED_PIXEL {
        source_files.push(PathBuf::from(format!("shaders/replace/{retired}.pixel.hlsl")));
    }

    assert_eq!(build_script::retired::RETIRED_COMPUTE.len(), 13);
    assert_eq!(build_script::retired::RETIRED_PIXEL.len(), 2);
    let active = build_script::collect_active_outputs(&source_files);
    assert_eq!(active.primary.len(), 3);
    assert_eq!(active.variant_spv.len(), 1);
    assert!(active.variant_spv.contains(&format!("{active_hash}.compute.spv")));
    assert!(active.rt_position_fetch_spv.is_empty());

    let roots = ["shader-replace-spv", "shader-replace-spv-diag"];
    let variants = ["heap-2097152", "nvidia-od", "nvidia-od/heap-2097152"];

    for root in roots {
        let base = out_root.join(root);
        touch(&base.join(format!("{active_hash}.compute.spv")), b"active-spv");
        touch(&base.join(format!("{active_hash}.compute.views")), b"active-views");
        touch(&base.join(format!("{active_hash}.compute.interface")), b"active-iface");
        touch(&base.join("deadbeefdeadbeef.pixel.spv"), b"stale-spv");
        touch(&base.join("deadbeefdeadbeef.pixel.views"), b"orphan-views");
        touch(&base.join("deadbeefdeadbeef.pixel.interface"), b"orphan-iface");
        touch(&base.join(format!("{active_hash}.compute.spv.part")), b"partial");

        for retired in build_script::retired::RETIRED_COMPUTE {
            touch(&base.join(format!("{retired}.compute.spv")), b"retired");
            touch(&base.join(format!("{retired}.compute.views")), b"retired");
            touch(&base.join(format!("{retired}.compute.interface")), b"retired");
        }
        for retired in build_script::retired::RETIRED_PIXEL {
            touch(&base.join(format!("{retired}.pixel.spv")), b"retired");
        }

        for sub in variants {
            let vdir = base.join(sub);
            touch(&vdir.join(format!("{active_hash}.compute.spv")), b"active-variant-spv");
            touch(&vdir.join(format!("{active_hash}.compute.views")), b"forbidden-views");
            touch(&vdir.join(format!("{active_hash}.compute.interface")), b"forbidden-iface");
            touch(&vdir.join(format!("{active_hash}.compute.spv.part")), b"variant-partial");
            touch(&vdir.join("deadbeefdeadbeef.pixel.spv"), b"stale-variant-spv");
            for retired in build_script::retired::RETIRED_COMPUTE {
                touch(&vdir.join(format!("{retired}.compute.spv")), b"retired-variant");
            }
        }
    }

    build_script::prune_stale_outputs(&native_root(out_root), &active);

    for root in roots {
        let base = out_root.join(root);
        assert!(base.join(format!("{active_hash}.compute.spv")).is_file());
        assert!(base.join(format!("{active_hash}.compute.views")).is_file());
        assert!(base.join(format!("{active_hash}.compute.interface")).is_file());
        assert!(!base.join("deadbeefdeadbeef.pixel.spv").exists());
        assert!(!base.join("deadbeefdeadbeef.pixel.views").exists());
        assert!(!base.join("deadbeefdeadbeef.pixel.interface").exists());
        assert!(!base.join(format!("{active_hash}.compute.spv.part")).exists());

        for retired in build_script::retired::RETIRED_COMPUTE {
            assert!(!base.join(format!("{retired}.compute.spv")).exists());
            assert!(!base.join(format!("{retired}.compute.views")).exists());
            assert!(!base.join(format!("{retired}.compute.interface")).exists());
        }
        for retired in build_script::retired::RETIRED_PIXEL {
            assert!(!base.join(format!("{retired}.pixel.spv")).exists());
        }

        for sub in variants {
            let vdir = base.join(sub);
            assert!(vdir.join(format!("{active_hash}.compute.spv")).is_file());
            assert!(!vdir.join(format!("{active_hash}.compute.views")).exists());
            assert!(!vdir.join(format!("{active_hash}.compute.interface")).exists());
            assert!(!vdir.join(format!("{active_hash}.compute.spv.part")).exists());
            assert!(!vdir.join("deadbeefdeadbeef.pixel.spv").exists());
            for retired in build_script::retired::RETIRED_COMPUTE {
                assert!(!vdir.join(format!("{retired}.compute.spv")).exists());
            }
        }
    }
}

#[test]
fn prune_preserves_active_mtime_unrelated_files_and_absent_diag_dir() {
    let tmp = TempDir::new("preserve-mtime");
    let out_root = tmp.path();
    let primary = out_root.join("shader-replace-spv");
    let diag = out_root.join("shader-replace-spv-diag");
    let active_spv = primary.join("0123456789abcdef.pixel.spv");
    let stale_spv = primary.join("fedcba9876543210.pixel.spv");
    let unrelated = primary.join("notes.txt");

    touch(&active_spv, b"original-spirv-bytes");
    touch(&stale_spv, b"stale-bytes");
    touch(&unrelated, b"keep-me");

    let backdated = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    File::options().write(true).open(&active_spv).unwrap().set_modified(backdated).unwrap();
    let expected_mtime = fs::metadata(&active_spv).unwrap().modified().unwrap();

    let active = build_script::ActiveOutputs {
        primary: HashSet::from([String::from("0123456789abcdef.pixel.spv")]),
        variant_spv: HashSet::from([String::from("0123456789abcdef.pixel.spv")]),
        rt_position_fetch_spv: HashSet::new(),
    };
    build_script::prune_stale_outputs(&native_root(out_root), &active);

    assert!(active_spv.is_file());
    assert_eq!(fs::metadata(&active_spv).unwrap().modified().unwrap(), expected_mtime);
    assert_eq!(fs::read(&active_spv).unwrap(), b"original-spirv-bytes");
    assert!(!stale_spv.exists());
    assert_eq!(fs::read(&unrelated).unwrap(), b"keep-me");
    assert!(!diag.exists());
}

#[test]
fn prune_empty_active_variant_spv_failsafe_deletes_nothing() {
    let tmp = TempDir::new("empty-failsafe");
    let out_root = tmp.path();
    let primary_spv = out_root.join("shader-replace-spv/0123456789abcdef.compute.spv");
    let primary_views = out_root.join("shader-replace-spv/0123456789abcdef.compute.views");
    let variant_spv = out_root.join("shader-replace-spv/nvidia-od/0123456789abcdef.compute.spv");
    let rt_pos_spv = out_root.join("shader-replace-spv/rt-position-fetch/0123456789abcdef.compute.spv");
    let diag_spv = out_root.join("shader-replace-spv-diag/0123456789abcdef.compute.spv");

    for path in [&primary_spv, &primary_views, &variant_spv, &rt_pos_spv, &diag_spv] {
        touch(path, b"keep");
    }

    build_script::prune_stale_outputs(&native_root(out_root), &build_script::ActiveOutputs::default());

    for path in [&primary_spv, &primary_views, &variant_spv, &rt_pos_spv, &diag_spv] {
        assert!(path.is_file(), "{} should not have been deleted", path.display());
    }
}

#[cfg(unix)]
#[test]
fn prune_does_not_follow_dir_symlinks_and_unlinks_stale_file_symlinks() {
    use std::os::unix::fs::symlink;

    let tmp = TempDir::new("symlinks");
    let out_root = tmp.path().join("target");
    let external_root = tmp.path().join("external-root");
    let external_variant = tmp.path().join("external-variant");
    let external_rt_pos = tmp.path().join("external-rt-pos");
    let external_target = tmp.path().join("external-file.spv");

    let external_root_file = external_root.join("deadbeefdeadbeef.pixel.spv");
    let external_variant_file = external_variant.join("deadbeefdeadbeef.pixel.spv");
    let external_nested_file = external_variant.join("heap-2097152/deadbeefdeadbeef.pixel.spv");
    let external_rt_pos_file = external_rt_pos.join("deadbeefdeadbeef.pixel.spv");
    touch(&external_root_file, b"must-survive-root");
    touch(&external_variant_file, b"must-survive-variant");
    touch(&external_nested_file, b"must-survive-nested");
    touch(&external_rt_pos_file, b"must-survive-rt-pos");
    touch(&external_target, b"must-survive-target");

    let primary = out_root.join("shader-replace-spv");
    fs::create_dir_all(&primary).unwrap();
    touch(&primary.join("0123456789abcdef.compute.spv"), b"active");
    symlink(&external_target, primary.join("deadbeefdeadbeef.pixel.spv")).unwrap();
    symlink(&external_variant, primary.join("nvidia-od")).unwrap();
    symlink(&external_rt_pos, primary.join("rt-position-fetch")).unwrap();
    symlink(&external_root, out_root.join("shader-replace-spv-diag")).unwrap();

    let active = build_script::ActiveOutputs {
        primary: HashSet::from([String::from("0123456789abcdef.compute.spv")]),
        variant_spv: HashSet::from([String::from("0123456789abcdef.compute.spv")]),
        rt_position_fetch_spv: HashSet::new(),
    };
    build_script::prune_stale_outputs(&native_root(&out_root), &active);

    assert!(primary.join("0123456789abcdef.compute.spv").is_file());
    assert!(fs::symlink_metadata(primary.join("deadbeefdeadbeef.pixel.spv")).is_err());
    assert!(external_target.is_file());
    assert!(external_root_file.is_file());
    assert!(external_variant_file.is_file());
    assert!(external_nested_file.is_file());
    assert!(external_rt_pos_file.is_file());

    let external_cross_target = tmp.path().join("external-cross-target");
    let external_cross_spv = external_cross_target.join("x86_64-pc-windows-msvc/shader-replace-spv/deadbeefdeadbeef.pixel.spv");
    touch(&external_cross_spv, b"must-survive-linked-target");
    let linked_target = tmp.path().join("linked-target");
    symlink(&external_cross_target, &linked_target).unwrap();
    let cross_root = build_script::OutputRoot {
        target_dir: linked_target,
        cross_subdir: Some(String::from("x86_64-pc-windows-msvc")),
    };
    build_script::prune_stale_outputs(&cross_root, &active);
    assert!(external_cross_spv.is_file());
}

#[test]
fn read_source_files_fails_closed_on_missing_directory() {
    let tmp = TempDir::new("missing-src");
    let err = build_script::read_source_files(&tmp.path().join("does-not-exist")).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
}

#[test]
fn views_positions_gating_and_rt_position_fetch_collection() {
    assert!(build_script::views_text_declares_positions("0 1 24 positions\n"));
    assert!(build_script::views_text_declares_positions("# header [positions]\n0 1 24\n1 1 32 positions # inline\n"));
    assert!(!build_script::views_text_declares_positions("# k root parameter dword [positions]\n0 1 24\nheap\n"));
    assert!(!build_script::views_text_declares_positions("# 0 1 24 positions\n0 1 24\n"));
    assert!(!build_script::views_text_declares_positions("foo 1 24 positions\n"));
    assert!(!build_script::views_text_declares_positions("0 1 24 positions extra\n"));

    let tmp = TempDir::new("views-positions-gating");
    let src = tmp.path();
    let pos_hash = "0fa0a1fcb90a8d21";
    let nonpos_hash = "002e93a6cc2aa355";
    let noviews_hash = "1111222233334444";
    let orphan_hash = "5555666677778888";
    let retired_hash = build_script::retired::RETIRED_COMPUTE[0];

    touch(&src.join(format!("{pos_hash}.compute.hlsl")), b"hlsl");
    touch(&src.join(format!("{pos_hash}.compute.views")), b"# comment\n0 1 24 positions\n1 1 48\n");
    touch(&src.join(format!("{nonpos_hash}.compute.hlsl")), b"hlsl");
    touch(&src.join(format!("{nonpos_hash}.compute.views")), b"# k slot dword [positions]\n0 1 24\nheap\n");
    touch(&src.join(format!("{noviews_hash}.pixel.hlsl")), b"hlsl");
    touch(&src.join(format!("{orphan_hash}.compute.views")), b"0 1 16 positions\n");
    touch(&src.join(format!("{retired_hash}.compute.hlsl")), b"hlsl");
    touch(&src.join(format!("{retired_hash}.compute.views")), b"0 1 8 positions\n");

    let files = build_script::read_source_files(src).unwrap();

    let active = build_script::collect_active_outputs(&files);
    assert_eq!(active.rt_position_fetch_spv, HashSet::from([format!("{pos_hash}.compute.spv")]));
    assert!(active.variant_spv.contains(&format!("{nonpos_hash}.compute.spv")));
    assert!(active.variant_spv.contains(&format!("{noviews_hash}.pixel.spv")));
    assert!(!active.variant_spv.contains(&format!("{retired_hash}.compute.spv")));
}

#[test]
fn prune_rt_position_fetch_keeps_positions_and_prunes_non_positions_and_stale() {
    let tmp = TempDir::new("prune-rt-pos");
    let src = tmp.path().join("src");
    let out_root = tmp.path().join("target");
    let pos_hash = "0fa0a1fcb90a8d21";
    let nonpos_hash = "002e93a6cc2aa355";
    let stale_hash = "deadbeefdeadbeef";
    let retired_hash = build_script::retired::RETIRED_COMPUTE[0];

    touch(&src.join(format!("{pos_hash}.compute.hlsl")), b"hlsl");
    touch(&src.join(format!("{pos_hash}.compute.views")), b"0 1 24 positions\n");
    touch(&src.join(format!("{nonpos_hash}.compute.hlsl")), b"hlsl");
    touch(&src.join(format!("{nonpos_hash}.compute.views")), b"0 1 24\n");
    touch(&src.join(format!("{retired_hash}.compute.hlsl")), b"hlsl");
    touch(&src.join(format!("{retired_hash}.compute.views")), b"0 1 8 positions\n");

    let files = build_script::read_source_files(&src).unwrap();
    let active = build_script::collect_active_outputs(&files);

    let backdated = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    let mut expected_mtimes = Vec::new();
    let roots = ["shader-replace-spv", "shader-replace-spv-diag"];
    for root in roots {
        let base = out_root.join(root);
        let rt_dir = base.join("rt-position-fetch");
        let od_dir = base.join("nvidia-od");

        touch(&base.join(format!("{pos_hash}.compute.spv")), b"primary-pos");
        touch(&base.join(format!("{nonpos_hash}.compute.spv")), b"primary-nonpos");
        touch(&od_dir.join(format!("{nonpos_hash}.compute.spv")), b"od-nonpos");

        let keep_rt = rt_dir.join(format!("{pos_hash}.compute.spv"));
        touch(&keep_rt, b"rt-pos-keep");
        File::options().write(true).open(&keep_rt).unwrap().set_modified(backdated).unwrap();
        expected_mtimes.push((keep_rt.clone(), fs::metadata(&keep_rt).unwrap().modified().unwrap()));

        touch(&rt_dir.join(format!("{nonpos_hash}.compute.spv")), b"rt-nonpos-stale");
        touch(&rt_dir.join(format!("{stale_hash}.compute.spv")), b"rt-removed-stale");
        touch(&rt_dir.join(format!("{retired_hash}.compute.spv")), b"rt-retired-stale");
        touch(&rt_dir.join(format!("{pos_hash}.compute.views")), b"rt-forbidden-views");
        touch(&rt_dir.join(format!("{pos_hash}.compute.interface")), b"rt-forbidden-iface");
        touch(&rt_dir.join(format!("{pos_hash}.compute.spv.part")), b"rt-partial");
        touch(&rt_dir.join("notes.txt"), b"keep-unrelated");
    }

    build_script::prune_stale_outputs(&native_root(&out_root), &active);

    for (keep_rt, expected_mtime) in &expected_mtimes {
        assert!(keep_rt.is_file());
        assert_eq!(fs::metadata(keep_rt).unwrap().modified().unwrap(), *expected_mtime);
        assert_eq!(fs::read(keep_rt).unwrap(), b"rt-pos-keep");
    }
    for root in roots {
        let base = out_root.join(root);
        let rt_dir = base.join("rt-position-fetch");
        assert!(base.join(format!("{nonpos_hash}.compute.spv")).is_file());
        assert!(base.join("nvidia-od").join(format!("{nonpos_hash}.compute.spv")).is_file());
        assert!(!rt_dir.join(format!("{nonpos_hash}.compute.spv")).exists());
        assert!(!rt_dir.join(format!("{stale_hash}.compute.spv")).exists());
        assert!(!rt_dir.join(format!("{retired_hash}.compute.spv")).exists());
        assert!(!rt_dir.join(format!("{pos_hash}.compute.views")).exists());
        assert!(!rt_dir.join(format!("{pos_hash}.compute.interface")).exists());
        assert!(!rt_dir.join(format!("{pos_hash}.compute.spv.part")).exists());
        assert_eq!(fs::read(rt_dir.join("notes.txt")).unwrap(), b"keep-unrelated");
    }

    // Removing `positions` from all `.views` prunes remaining rt-position-fetch outputs while preserving primaries.
    touch(&src.join(format!("{pos_hash}.compute.views")), b"0 1 24\n");
    let no_pos_active = build_script::collect_active_outputs(&files);
    assert!(no_pos_active.rt_position_fetch_spv.is_empty());
    assert!(!no_pos_active.variant_spv.is_empty());
    build_script::prune_stale_outputs(&native_root(&out_root), &no_pos_active);
    for root in roots {
        let base = out_root.join(root);
        assert!(base.join(format!("{pos_hash}.compute.spv")).is_file());
        assert!(!base.join("rt-position-fetch").join(format!("{pos_hash}.compute.spv")).exists());
    }
}
