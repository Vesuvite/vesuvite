//! Publishes `VSV_SHADER_TOOLCHAIN` and generates `$OUT_DIR/sources.rs` from the files the shader identity covers (`build/covered.rs`).
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "build/covered.rs"]
mod covered;
#[path = "build/module_tree.rs"]
mod module_tree;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build/covered.rs");
    println!("cargo:rerun-if-changed=build/module_tree.rs");
    for var in ["RUSTC", "TARGET", "PROFILE", "OPT_LEVEL", "DEBUG"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_owned());
    let output = Command::new(&rustc)
        .arg("-vV")
        .output()
        .unwrap_or_else(|e| panic!("running `{rustc} -vV`: {e}"));
    assert!(
        output.status.success(),
        "`{rustc} -vV` failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let version = String::from_utf8(output.stdout).expect("rustc -vV prints UTF-8");
    let mut parts: Vec<String> = version
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect();
    for var in ["TARGET", "PROFILE", "OPT_LEVEL", "DEBUG"] {
        let value = std::env::var(var).unwrap_or_default();
        parts.push(format!("{var}={value}"));
    }
    println!("cargo:rustc-env=VSV_SHADER_TOOLCHAIN={}", parts.join("; "));
    generate_sources();
}

/// `to` as a path from `from`; both are absolute.
fn relative(from: &Path, to: &Path) -> String {
    let shared = from.components().zip(to.components()).take_while(|(a, b)| a == b).count();
    let up = from.components().skip(shared).map(|_| "..".to_owned());
    let down = to.components().skip(shared).map(|c| c.as_os_str().to_str().expect("a UTF-8 path").to_owned());
    up.chain(down).collect::<Vec<_>>().join("/")
}

fn generate_sources() {
    let manifest_dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap())
        .canonicalize()
        .expect("the package's directory");
    let covered = covered::collect(&manifest_dir, covered::CRATES).unwrap_or_else(|e| panic!("the shader identity: {e}"));
    for name in &covered.unreached {
        println!("cargo:warning={name} is reached by no `mod` declaration; it still counts as a translator source");
    }
    // A directory is watched with all below it, so a new or removed file counts too.
    for path in covered.watched.iter().chain(covered.sources.iter().map(|source| &source.file)) {
        println!("cargo:rerun-if-changed={}", relative(&manifest_dir, path));
    }

    let mut out = String::new();
    writeln!(&mut out, "/// The covered files as `<crate>/src/<path>` with their text, by name.").unwrap();
    writeln!(&mut out, "#[doc(hidden)]").unwrap();
    writeln!(&mut out, "pub const SOURCES: &[(&str, &str)] = &[").unwrap();
    for source in &covered.sources {
        let include_path = format!("/{}", relative(&manifest_dir, &source.file));
        writeln!(&mut out, "    ({:?}, include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), {include_path:?}))),", source.name).unwrap();
    }
    writeln!(&mut out, "];").unwrap();

    let out_path = PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("sources.rs");
    if fs::read_to_string(&out_path).ok().as_deref() != Some(out.as_str()) {
        fs::write(&out_path, out)
            .unwrap_or_else(|e| panic!("writing {}: {e}", out_path.display()));
    }
}
