//! `vesuvite_shader::SOURCES` and `vesuvite_shader::SWITCHES` key every kept translation; kept here, not in `src/`, so this test is not part of that key.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use covered::Cover;

#[path = "../build/covered.rs"]
mod covered;
#[path = "../build/module_tree.rs"]
mod module_tree;

const NOT_TRANSLATION_SWITCHES: &[&str] = &[
    "VSV_SPIRV_VAL_CLI",
    "VSV_VALIDATE_SPIRV",
    "VSV_V2_VERIFY_EACH_PASS",
    "VSV_V2_DUMP_ON_FAIL",
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

fn sources_by_name() -> Vec<(String, String)> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    let mut named: Vec<(String, String)> = files
        .into_iter()
        .map(|path| {
            let name = path
                .strip_prefix(&src)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            let text = std::fs::read_to_string(&path).unwrap();
            (name, text)
        })
        .collect();
    named.sort_by(|a, b| a.0.cmp(&b.0));
    named
}

/// Files of the crate in `manifest` one compiler run reads, asked of rustc itself so it does not share `module_tree`'s reading.
fn compiled_files(manifest: &Path, name: &str, extra: &[&str]) -> BTreeSet<String> {
    let src = manifest.join("src").canonicalize().unwrap();
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("sources.rs"), "pub const SOURCES: &[(&str, &str)] = &[];").unwrap();
    let deps = out.join("deps.d");
    let _ = std::fs::remove_file(&deps);
    // Dependencies are not passed, so rustc reports errors, but it still writes every file it read.
    let run = std::process::Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
        .current_dir(manifest)
        .env("OUT_DIR", &out)
        .args(["--edition", "2024", "--crate-type", "lib", "--cap-lints", "allow", "src/lib.rs"])
        .arg(format!("--emit=dep-info={}", deps.display()))
        .args(extra)
        .output()
        .unwrap();
    let text = std::fs::read_to_string(&deps)
        .unwrap_or_else(|e| panic!("rustc wrote no dep-info: {e}\n{}", String::from_utf8_lossy(&run.stderr)));
    let files: BTreeSet<String> = text
        .lines()
        .filter_map(|line| line.strip_suffix(':'))
        .filter_map(|file| manifest.join(file).canonicalize().ok())
        .filter_map(|file| file.strip_prefix(&src).ok().map(|f| f.to_string_lossy().replace('\\', "/")))
        .collect();
    assert!(files.contains("lib.rs"), "dep-info names no `src/lib.rs`: {text}");
    files
}

/// The covered files of the crate `name`, relative to its `src/`.
fn covered_files(name: &str) -> BTreeSet<String> {
    let prefix = format!("{name}/src/");
    vesuvite_shader::SOURCES.iter().filter_map(|(file, _)| file.strip_prefix(&prefix)).map(str::to_owned).collect()
}

fn read_all(covered: &covered::Covered) -> Vec<(String, String)> {
    covered.sources.iter().map(|s| (s.name.clone(), std::fs::read_to_string(&s.file).unwrap())).collect()
}

#[test]
fn sources_holds_every_covered_file_once() {
    let covered = covered::collect(Path::new(env!("CARGO_MANIFEST_DIR")), covered::CRATES).unwrap();
    let disk = read_all(&covered);
    let names = |all: &mut dyn Iterator<Item = &str>| all.map(str::to_owned).collect::<Vec<_>>();
    assert_eq!(
        names(&mut vesuvite_shader::SOURCES.iter().map(|(name, _)| *name)),
        names(&mut disk.iter().map(|(name, _)| name.as_str())),
    );
    let differ: Vec<_> = vesuvite_shader::SOURCES.iter().zip(&disk).filter(|(a, b)| a.1 != b.1).map(|(a, _)| a.0).collect();
    assert!(differ.is_empty(), "other text than on disk: {differ:?}");
    assert!(disk.windows(2).all(|pair| pair[0].0 < pair[1].0), "sorted, each once");
    assert_eq!(vesuvite_shader::sources().len(), disk.len());
    assert_eq!(*vesuvite_shader::source_digest(), vesuvite_shader::digest_of(vesuvite_shader::SOURCES.iter().copied()));
    println!("{} covered files, {} of vesuvite-gpu-abi", disk.len(), covered_files("vesuvite-gpu-abi").len());
}

#[test]
fn the_digest_leaves_out_exactly_the_files_only_a_test_build_reads() {
    let own = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut whole = 0;
    for &(name, cover) in covered::CRATES {
        let kept = covered_files(name);
        if matches!(cover, Cover::Exempt(_)) || kept.is_empty() {
            assert!(kept.is_empty(), "{name} is exempt");
            continue;
        }
        let manifest = own.join("..").join(name);
        let mut production = compiled_files(&manifest, &format!("{name}-plain"), &[]);
        production.extend(compiled_files(&manifest, &format!("{name}-diagnostics"), &["--cfg", "feature=\"diagnostics\""]));
        let test = compiled_files(&manifest, &format!("{name}-test"), &["--test"]);
        if let Cover::Modules(set) = cover {
            production.retain(|file| set.iter().any(|m| file.strip_prefix(m).is_some_and(|rest| rest == ".rs" || rest.starts_with('/'))));
            assert_eq!(kept, production, "{name}: the covered modules' files, and those rustc reads of them");
            continue;
        }
        whole += 1;
        let missing: Vec<_> = production.difference(&kept).collect();
        assert!(missing.is_empty(), "{name}: production files missing from the digest: {missing:?}");
        let mut files = Vec::new();
        let src = manifest.join("src");
        rust_files(&src, &mut files);
        let left_out: BTreeSet<String> = files
            .iter()
            .map(|path| path.strip_prefix(&src).unwrap().to_string_lossy().replace('\\', "/"))
            .filter(|file| !kept.contains(file))
            .collect();
        let test_only: BTreeSet<String> = test.difference(&production).cloned().collect();
        assert!(name != "vesuvite-shader" || test_only.contains("adapter_v2_tests.rs"), "the test build reads no gated file");
        let wrong: Vec<_> = left_out.symmetric_difference(&test_only).collect();
        assert!(wrong.is_empty(), "{name}: left out of the digest but not test-only, or test-only but kept: {wrong:?}");
    }
    assert!(whole > 0);
}

/// `vesuvite-gpu`'s `shader_cache.rs` hashes its own modules by a list of its own.
#[test]
fn the_shader_cache_hashes_all_its_modules() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../vesuvite-gpu/src");
    let tree = module_tree::read_module(&src, "shader_cache").unwrap();
    let text = std::fs::read_to_string(src.join("shader_cache.rs")).unwrap();
    let list = text.split_once("const OWN_MODULES").and_then(|(_, rest)| rest.split_once("];")).expect("the list").0;
    let listed: BTreeSet<String> = list
        .lines()
        .filter_map(|line| line.trim().strip_prefix("(\""))
        .map(|line| {
            let (name, rest) = line.split_once('"').unwrap();
            assert_eq!(rest, format!(", include_str!(\"{name}\")),"), "a name with another file's text");
            name.to_owned()
        })
        .collect();
    let modules: BTreeSet<String> = tree.production.into_iter().filter(|file| file != "shader_cache.rs").collect();
    assert_eq!(listed, modules, "OWN_MODULES, and the modules declared");
    assert!(!modules.is_empty());
}

const ROOT: &str = r#"
    [workspace]
    members = ["a", # one
        "b"]
    [workspace.dependencies]
    rules-of-host = { path = "b" }
    named = { version = "1", features = ["x # no comment", "y"] }
"#;
const STARTS: &str = r#"
    [package]
    name = "starts"
    [dependencies]
    named.workspace = true
    rules-of-host.workspace = true
    [dev-dependencies]
    only-tests = { path = "../nowhere" }
"#;
const RULES: &[(&str, Cover)] = &[("starts", Cover::Whole), ("rules-of-host", Cover::Modules(&["plan"])), ("never-met", Cover::Modules(&["x"]))];
const HOST: &str = "[package]\nname = \"rules-of-host\"\n";
const HOST_LIB: &str = "pub mod other; pub mod plan; pub use other::*; pub use plan::*;";

/// A workspace of `starts` in `a` and `rules-of-host` in `b`; `changes` replaces or adds files, and removes those without text.
fn collected(name: &str, crates: &[(&str, Cover)], changes: &[(&str, &str)]) -> Result<Vec<(String, String)>, String> {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("covered").join(name);
    let _ = std::fs::remove_dir_all(&root);
    let base = [
        ("Cargo.toml", ROOT),
        ("a/Cargo.toml", STARTS),
        ("a/src/lib.rs", "use rules_of_host::plan::{self, place}; #[cfg(test)] mod tests { use rules_of_host::Other; }"),
        ("b/Cargo.toml", HOST),
        ("b/src/lib.rs", HOST_LIB),
        ("b/src/plan.rs", "pub(crate) struct Plan; pub fn place() {} mod deep; #[cfg(test)] mod tests { use super::*; use crate::other::Other; }"),
        ("b/src/plan/deep.rs", "use super::Plan;"),
        ("b/src/other.rs", "use crate::plan::Plan; pub struct Other(Plan); impl From<Plan> for Other { fn from(p: Plan) -> Self { Self(p) } }"),
    ];
    let files = base.iter().filter(|(file, _)| changes.iter().all(|(other, _)| other != file)).chain(changes.iter().filter(|(_, text)| !text.is_empty()));
    for (file, text) in files {
        let path = root.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    covered::collect(&root.join("a"), crates).map(|covered| read_all(&covered))
}

fn digest(files: &[(String, String)]) -> [u8; 32] {
    vesuvite_shader::digest_of(files.iter().map(|(name, text)| (name.as_str(), text.as_str())).collect::<Vec<_>>().into_iter())
}

#[test]
fn a_change_in_a_covered_file_of_another_crate_changes_the_identity() {
    let of = |name, changes| collected(name, RULES, changes).unwrap();
    let base = of("base", &[]);
    let names: Vec<_> = base.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["rules-of-host/src/plan.rs", "rules-of-host/src/plan/deep.rs", "starts/src/lib.rs"]);
    let deep = of("deep", &[("b/src/plan/deep.rs", "use super::Plan; const N: u32 = 1;")]);
    assert_ne!(digest(&base), digest(&deep));
    let moved = of("moved", &[("b/src/plan.rs", "mod low; pub fn place() {}"), ("b/src/plan/low.rs", "use super::Plan;"), ("b/src/plan/deep.rs", "")]);
    let named_back = [moved[0].clone(), (base[1].0.clone(), moved[1].1.clone()), moved[2].clone()];
    assert_ne!(digest(&moved), digest(&named_back), "the path counts, not the text alone");
    let outside = of("outside", &[("b/src/other.rs", "pub struct Other;")]);
    assert_eq!(digest(&base), digest(&outside), "a module outside the set decides nothing");

    let real = vesuvite_shader::SOURCES;
    let at = real.iter().position(|(name, _)| !name.starts_with("vesuvite-shader/"));
    // A state of the tree whose translator needs no other crate has nothing to change here.
    let Some(at) = at else { return assert!(covered_files("vesuvite-gpu-abi").is_empty()) };
    let mut changed = real.to_vec();
    let text = format!("{}\n", changed[at].1);
    changed[at].1 = &text;
    assert_ne!(vesuvite_shader::digest_of(changed.iter().copied()), *vesuvite_shader::source_digest(), "{}", changed[at].0);
}

#[test]
fn what_no_list_covers_stops_the_build() {
    let exempt = &[("starts", Cover::Whole), ("rules-of-host", Cover::Exempt("it draws no pixel"))];
    assert_eq!(collected("exempt", exempt, &[]).unwrap().len(), 1);
    let whole = &[("starts", Cover::Whole), ("rules-of-host", Cover::Whole)];
    assert_eq!(collected("whole", whole, &[]).unwrap().len(), 5);

    let refused = |name: &str, crates: &[(&str, Cover)], changes: &[(&str, &str)], want: &str| {
        let error = collected(name, crates, changes).expect_err(name);
        assert!(error.contains(want), "{name}: {error}");
    };
    refused("unlisted", &RULES[..1], &[], "`rules-of-host`, which stands in no list");
    refused("no_reason", &[RULES[0], ("rules-of-host", Cover::Exempt(""))], &[], "without a reason");
    refused("no_module", &[RULES[0], ("rules-of-host", Cover::Modules(&["plan", "gone"]))], &[], "rules-of-host::gone");
    refused("no_files", &[RULES[0], ("rules-of-host", Cover::Modules(&[]))], &[], "no covered file");
    refused("not_built", RULES, &[("b/src/lib.rs", "pub mod other;")], "does not build the listed file");
    let direct = STARTS.replace("rules-of-host.workspace = true", "rules-of-host.path = '../b'");
    refused("direct", &RULES[..1], &[("a/Cargo.toml", &direct)], "stands in no list");
    let table = STARTS.replace("rules-of-host.workspace = true", "[target.'cfg(unix)'.dependencies.rules-of-host]\npath = \"../b\"");
    refused("table", &RULES[..1], &[("a/Cargo.toml", &table)], "stands in no list");
    let script = STARTS.replace("[dev-dependencies]", "[build-dependencies]\nrules-of-host = { path = \"../b\" }\n[dev-dependencies]").replace("rules-of-host.workspace = true", "");
    refused("script", &RULES[..1], &[("a/Cargo.toml", &script)], "stands in no list");
    let renamed = ROOT.replace("{ path = \"b\" }", "{ path = \"b\", package = \"else\" }");
    refused("renamed", RULES, &[("Cargo.toml", &renamed)], "a renamed crate");
    refused("patched", RULES, &[("Cargo.toml", &format!("{ROOT}\n[patch.crates-io]\nnamed = {{ path = \"c\" }}"))], "replaced crates");
    refused("generates", RULES, &[("b/build.rs", "fn main() {}")], "has a build script");

    for (name, lib, want) in [
        ("other_module", "use rules_of_host::other::Other;", "`rules_of_host::other` is not covered"),
        ("root_name", "fn f(_: rules_of_host::Other) {}", "`rules_of_host::Other` is not covered"),
        ("group", "use rules_of_host::{plan::{self, place}, other};", "`rules_of_host::other` is not covered"),
        ("glob", "use rules_of_host::*;", "`rules_of_host::*` is not covered"),
        ("alias", "use rules_of_host as host;", "without a module"),
    ] {
        refused(name, RULES, &[("a/src/lib.rs", lib)], want);
    }
    for (name, plan, want) in [
        ("plan_needs_other", "use crate::other::Other;", "`crate::other` is not covered"),
        ("plan_needs_root", "use crate::{plan::X, Other};", "`crate::Other` is not covered"),
        ("plan_goes_up", "use super::other::Other;", "leads out of the covered module"),
    ] {
        refused(name, RULES, &[("b/src/plan.rs", plan)], want);
    }
    refused("deep_goes_up", RULES, &[("b/src/plan/deep.rs", "use super::super::other::Other;")], "leads out of the covered module");
    refused("foreign_impl", RULES, &[("b/src/other.rs", "use crate::plan::Plan; impl Plan { fn rule() -> u32 { 7 } }")], "an `impl` of `Plan`");
}

/// The module tree of a crate made of `files`, written below the test's own directory.
fn tree_of(name: &str, files: &[(&str, &str)]) -> Result<module_tree::ModuleTree, String> {
    let src = Path::new(env!("CARGO_TARGET_TMPDIR")).join("module_tree").join(name);
    let _ = std::fs::remove_dir_all(&src);
    for (file, text) in files {
        let path = src.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    module_tree::read(&src, "lib.rs")
}

fn test_only_of(name: &str, files: &[(&str, &str)]) -> Vec<String> {
    let tree = tree_of(name, files).unwrap();
    assert_eq!(tree.production.len() + tree.test_only.len(), files.len(), "{tree:?}");
    tree.test_only.into_iter().collect()
}

#[test]
fn module_tree_follows_the_gate_not_the_name() {
    let lib = r##"
        //! mod commented;
        /* mod blocked; /* nested */ mod blocked2; */
        const S: &str = "mod quoted; {"; const R: &str = r#"mod "raw"; {"#; const C: [char; 3] = ['{', '\'', '"'];
        fn f<'a>(x: &'a str) -> &'a str { x }
        mod ungated_tests;
        #[cfg(any(test, feature = "diagnostics"))] pub(crate) mod either;
        #[cfg(not(test))] mod only_production;
        #[cfg(feature = "test")] mod feature;
        #[cfg(all(unix, test))] mod both;
        #[cfg(test)] #[allow(dead_code, reason = "a; b")] pub(in crate) mod plain;
        #[cfg(test)] #[path = "odd/name.rs"] mod renamed;
        #[cfg(test)] use std::fmt; mod after_gated_use;
        #[cfg(test)] mod inline { mod below; }
        mod shared;
        #[cfg(test)] #[path = "shared.rs"] mod shared_again;
        const T: &str = include_str!("plain/read.rs");
    "##;
    let files = [
        ("lib.rs", lib),
        ("ungated_tests.rs", "#[cfg(test)] mod tests;"),
        ("ungated_tests/tests.rs", "mod deep;"),
        ("ungated_tests/tests/deep/mod.rs", "mod deeper;"),
        ("ungated_tests/tests/deep/deeper.rs", ""),
        ("either.rs", ""),
        ("only_production.rs", ""),
        ("feature.rs", ""),
        ("both.rs", ""),
        ("plain.rs", "mod read;"),
        ("plain/read.rs", ""),
        ("odd/name.rs", "mod sibling;"),
        ("odd/sibling.rs", ""),
        ("after_gated_use.rs", ""),
        ("inline/below.rs", ""),
        ("shared.rs", ""),
    ];
    assert_eq!(
        test_only_of("gates", &files),
        [
            "both.rs",
            "inline/below.rs",
            "odd/name.rs",
            "odd/sibling.rs",
            "plain.rs",
            "ungated_tests/tests.rs",
            "ungated_tests/tests/deep/deeper.rs",
            "ungated_tests/tests/deep/mod.rs",
        ]
    );
}

#[test]
fn module_tree_refuses_what_it_cannot_resolve() {
    for (name, lib) in [
        ("missing", "mod nowhere;"),
        ("missing_gated", "#[cfg(test)] mod nowhere;"),
        ("ambiguous", "mod twice;"),
        ("macro", "macro_rules! m { ($n:ident) => { mod $n; } }"),
        ("attribute", "#[cfg_attr(test, path = \"x.rs\")] mod x;"),
        ("inner", "#![cfg(test)]"),
        ("block", "fn f() { mod x; }"),
        ("include", "include!(concat!(env!(\"DIR\"), \"/x.rs\"));"),
        ("include_source", "include!(\"x.rs\");"),
        ("include_data", "const T: &[u8] = include_bytes!(\"x.bin\");"),
        ("unbalanced", "mod x {"),
    ] {
        let files = [("lib.rs", lib), ("x.rs", ""), ("twice.rs", ""), ("twice/mod.rs", "")];
        assert!(tree_of(name, &files).is_err(), "{name}: `{lib}` must be refused");
    }
}

#[test]
fn v2_source_files_stay_under_1000_loc() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let v2 = manifest_dir.join("src").join("v2");
    let mut files = Vec::new();
    rust_files(&v2, &mut files);
    assert!(!files.is_empty(), "expected `.rs` files under {}", v2.display());
    files.sort();
    let mut over = Vec::new();
    for path in files {
        let lines = std::fs::read_to_string(&path).unwrap().lines().count();
        if lines >= 1_000 {
            let name = path
                .strip_prefix(manifest_dir)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            over.push(format!("{name}: {lines} lines"));
        }
    }
    assert!(
        over.is_empty(),
        "src/v2/ files at or above 1,000 LOC:\n{}",
        over.join("\n")
    );
}

#[test]
fn every_switch_read_is_a_known_switch() {
    let production = covered_files("vesuvite-shader");
    let mut read = Vec::new();
    let mut unknown = Vec::new();
    for (name, text) in sources_by_name() {
        for call in ["env::var(\"", "env::var_os(\""] {
            for (at, _) in text.match_indices(call) {
                let rest = &text[at + call.len()..];
                let switch = &rest[..rest.find('"').unwrap()];
                if !switch.starts_with("VSV_") {
                    continue;
                }
                // A read in a test-only file does not reach a translation.
                if production.contains(&name) {
                    read.push(switch.to_string());
                }
                if !vesuvite_shader::SWITCHES.contains(&switch)
                    && !NOT_TRANSLATION_SWITCHES.contains(&switch)
                {
                    unknown.push(format!("{name}: {switch}"));
                }
            }
        }
    }
    assert!(
        vesuvite_shader::SWITCHES
            .iter()
            .all(|s| read.iter().any(|r| r == s)),
        "a switch in `vesuvite_shader::SWITCHES` is never read by a production source: read {read:?}"
    );
    assert!(
        unknown.is_empty(),
        "switches read but not in `vesuvite_shader::SWITCHES` (or the allowlist): {unknown:?}"
    );
}
