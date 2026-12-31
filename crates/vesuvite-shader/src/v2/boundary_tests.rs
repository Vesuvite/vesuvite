use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

fn inspect(path: &Path) {
    if path.is_dir() {
        for entry in fs::read_dir(path).unwrap() {
            inspect(&entry.unwrap().path());
        }
    } else if path.extension().is_some_and(|x| x == "rs") {
        let src = fs::read_to_string(path).unwrap();
        let code = src
            .lines()
            .map(|line| {
                line.split("//")
                    .next()
                    .unwrap()
                    .split('"')
                    .step_by(2)
                    .collect::<String>()
            })
            .collect::<String>();
        let allow_tracy = path.ends_with(Path::new("v2/pass.rs"));
        for token in code.split(|c: char| !c.is_alphanumeric() && c != '_') {
            assert!(
                !matches!(token, "faults" | "thiserror" | "zlib_rs" | "blake3")
                    && (allow_tracy || token != "vesuvite_tracy"),
                "{}: {token}",
                path.display()
            );
        }
        let compact: String = code.chars().filter(|c| !c.is_whitespace()).collect();
        for forbidden in [
            "patched_code",
            "crate::emit",
            "crate::console_abi",
            "crate::io",
            "crate::structure",
            "crate::resource",
            "crate::spill",
            "crate::native::",
            "crate::faults",
            "include!",
            "#[path=",
            "externcrate",
            "vesuvite_shader::",
        ] {
            assert!(
                !compact.contains(forbidden),
                "{}: {forbidden}",
                path.display()
            );
        }
    }
}

#[test]
fn imports_stay_raw_even_in_inactive_sources() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    inspect(&src.join("v2.rs"));
    inspect(&src.join("v2"));
}

/// Build the entire callable closure with legacy symbols absent, including raw helpers.
fn isolated_root() -> String {
    let lib = include_str!("../lib.rs");
    let error = &lib[lib.find("#[derive(Debug, thiserror::Error").unwrap()..];
    let error = &error[..error.find("\n}").unwrap() + 2];
    let native = include_str!("../native.rs");
    format!(
        r#"
        mod bvh;
        mod dxbc;
        mod dxil;
        mod gfx10;
        mod native_meta;
        mod spirv_val;
        mod {counters};
        mod raw {{
            mod native {{ {native} }}
            pub use native::{{ComputeIo, ExportPatch, HwStage, MeshIo, NativeProgram, PsInput, ResourceType, RootParam, RootType, StageIo, Usage, UsedResource, VsInput, VsOutput, native_programs}};
        }}
        mod native {{ pub use super::raw::*; }}
        pub use raw::*;
        {error}
        pub mod v2;
    "#,
        counters = "faults"
    )
}

/// What a run is asked for: `Mir` prints the call graph, `Check` stops after analysis, which reports every compile error.
#[derive(Clone, Copy)]
enum Emit {
    Mir,
    Check,
}

fn compile(root: &str, diagnostics: bool, emit: Emit) -> Result<String, String> {
    let deps = std::env::current_exe()
        .unwrap()
        .parent()
        .unwrap()
        .to_owned();
    let mut cmd = Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()));
    if diagnostics {
        cmd.args(["--cfg", r#"feature="diagnostics""#]);
    }
    cmd.current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("src"))
        .args([
            "--crate-name",
            "isolated_shader",
            "--edition=2024",
            "--crate-type=lib",
            "-Awarnings",
        ])
        .args(match emit {
            Emit::Mir => ["--emit=mir", "-o", "-"],
            Emit::Check => ["--emit=metadata", "-o", "-"],
        })
        .arg("-L")
        .arg(format!("dependency={}", deps.display()));
    for name in ["thiserror", "vesuvite_gpu_abi", "vesuvite_tracy", "zlib_rs", "tracing"] {
        let prefix = format!("lib{name}-");
        let lib = fs::read_dir(&deps)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| {
                p.extension().is_some_and(|s| s == "rlib")
                    && p.file_name()
                        .unwrap()
                        .to_string_lossy()
                        .starts_with(&prefix)
            })
            .max_by_key(|p| p.metadata().unwrap().modified().unwrap())
            .expect("Cargo dependency");
        cmd.arg("--extern").arg(format!("{name}={}", lib.display()));
    }
    let mut child = cmd
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(root.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    if out.status.success() {
        Ok(match emit {
            Emit::Mir => String::from_utf8(out.stdout).unwrap(),
            Emit::Check => String::new(),
        })
    } else {
        Err(String::from_utf8(out.stderr).unwrap())
    }
}

#[test]
fn resolved_call_graph_has_no_legacy_edges() {
    let root = isolated_root();
    let bad = root.clone()
        + "use crate::io::raise as adapter;"
        + "fn transit(p: &NativeProgram) { helper(p) }"
        + "fn helper(p: &NativeProgram) { let _ = p.patched_code(); }";
    let (graphs, refused) = std::thread::scope(|s| {
        let graphs = [false, true].map(|diagnostics| s.spawn({
            let root = &root;
            move || compile(root, diagnostics, Emit::Mir)
        }));
        let refused = compile(&bad, false, Emit::Check);
        (graphs.map(|g| g.join().unwrap()), refused)
    });
    for mir in graphs {
        let mir = mir.unwrap_or_else(|err| panic!("{err}"));
        assert!(
            mir.contains("Module::verify") || mir.contains(">::verify(_1: &ir::Module)"),
            "isolated MIR lacks Module::verify"
        );
        for symbol in [
            "native_programs(",
            "driver::compile",
            "fixture_output(",
            "WavePlan>::emit::<",
            "WavePlan>::emit_validated::<",
        ] {
            assert!(mir.contains(symbol), "isolated MIR lacks {symbol}");
        }
    }
    let diagnostics = refused.unwrap_err();
    assert!(
        diagnostics.contains("E0432") && diagnostics.contains("E0599"),
        "{diagnostics}"
    );
}

#[test]
fn diagnostics_grouped_import_cannot_bypass_isolation() {
    let probe = isolated_root()
        + r#"#[cfg(feature="diagnostics")] use crate::{gfx10::Instruction, io::raise as bypass};"#;
    let (plain, bypass) = std::thread::scope(|s| {
        let plain = s.spawn(|| compile(&probe, false, Emit::Check));
        let bypass = compile(&probe, true, Emit::Check);
        (plain.join().unwrap(), bypass)
    });
    plain.unwrap();
    let err = bypass.unwrap_err();
    assert!(err.contains("E0432") && err.contains("io"), "{err}");
}
