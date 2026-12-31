import io
import tempfile
import unittest
from pathlib import Path

import check_unread_atomics as cua

HEAD = "use std::sync::atomic::{AtomicU64, AtomicBool, Ordering};\n"


class Repo:
    def __init__(self, case, files, crate="crates/demo"):
        self.tmp = tempfile.TemporaryDirectory()
        case.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / crate).mkdir(parents=True, exist_ok=True)
        (self.root / crate / "Cargo.toml").write_text("[package]\nname = \"demo\"\n")
        for rel, text in files.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def unread(self, include_tests=False):
        return cua.analyze(cua.load_files(self.root, ["crates", "apps"], include_tests))

    def names(self, **kw):
        return sorted(d.name for d in self.unread(**kw))

    def run(self, allowlist=None, **kw):
        out, err = io.StringIO(), io.StringIO()
        path = None
        if allowlist is not None:
            path = self.root / "allowlist.txt"
            path.write_text("\n".join(allowlist) + "\n")
        args = dict(
            root=self.root, dirs=["crates", "apps"], allowlist=path, use_allowlist=allowlist is not None,
            strict_allowlist=False, include_tests=False, report_only=False,
        )
        args.update(kw)
        code = cua.run(args.pop("root"), args.pop("dirs"), args.pop("allowlist"), args.pop("use_allowlist"),
                       args.pop("strict_allowlist"), args.pop("include_tests"), args.pop("report_only"), out=out, err=err)
        return code, out.getvalue(), err.getvalue()


def src(body):
    return {"crates/demo/src/lib.rs": HEAD + body}


class ReadWriteTests(unittest.TestCase):
    def test_private_discarded_counter_is_flagged(self):
        r = Repo(self, src("static HITS: AtomicU64 = AtomicU64::new(0);\nfn f() { HITS.fetch_add(1, Ordering::Relaxed); }\n"))
        self.assertEqual(r.names(), ["HITS"])

    def test_counter_with_load_is_clean(self):
        r = Repo(self, src("static HITS: AtomicU64 = AtomicU64::new(0);\nfn f() { HITS.fetch_add(1, Ordering::Relaxed); }\n"
                     "fn g() -> u64 { HITS.load(Ordering::Relaxed) }\n"))
        self.assertEqual(r.names(), [])

    def test_every_write_method_is_a_write(self):
        methods = ["fetch_add(1, O)", "fetch_sub(1, O)", "fetch_or(1, O)", "fetch_and(1, O)", "fetch_max(1, O)",
                   "fetch_min(1, O)", "store(1, O)", "swap(1, O)", "compare_exchange(0, 1, O, O)",
                   "compare_exchange_weak(0, 1, O, O)"]
        for call in methods:
            with self.subTest(call=call):
                body = f"use Ordering::Relaxed as O;\nstatic C: AtomicU64 = AtomicU64::new(0);\nfn f() {{ C.{call}; }}\n"
                self.assertEqual(Repo(self, src(body)).names(), ["C"])

    def test_let_underscore_and_ok_chain_are_discarded(self):
        body = ("static C: AtomicU64 = AtomicU64::new(0);\nstatic D: AtomicU64 = AtomicU64::new(0);\n"
                "fn f() { let _ = C.fetch_add(1, Ordering::Relaxed); "
                "D.compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed).ok(); }\n")
        self.assertEqual(Repo(self, src(body)).names(), ["C", "D"])

    def test_id_allocator_with_consumed_result_is_clean(self):
        body = ("static NEXT_ID: AtomicU64 = AtomicU64::new(1);\nstatic NEXT_B: AtomicU64 = AtomicU64::new(1);\n"
                "static NEXT_C: AtomicU64 = AtomicU64::new(1);\nstatic ONCE: AtomicBool = AtomicBool::new(false);\n"
                "fn a() { let id = NEXT_ID.fetch_add(1, Ordering::Relaxed); use_id(id); }\n"
                "fn b() -> u64 { NEXT_B.fetch_add(1, Ordering::Relaxed) + 1 }\n"
                "fn c() -> u64 { NEXT_C.fetch_add(1, Ordering::Relaxed) }\n"
                "fn d() { if !ONCE.swap(true, Ordering::AcqRel) { init(); } }\n")
        self.assertEqual(Repo(self, src(body)).names(), [])

    def test_arrays_are_tracked_by_index_expression(self):
        body = ("static A: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];\n"
                "static B: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];\n"
                "fn f(i: usize) { A[i].fetch_add(1, Ordering::Relaxed); B[i & 3].fetch_add(1, Ordering::Relaxed); }\n"
                "fn g(i: usize) -> u64 { B[i].load(Ordering::Relaxed) }\n")
        self.assertEqual(Repo(self, src(body)).names(), ["A"])

    def test_multiline_and_path_qualified_declaration(self):
        body = ("static C: std::sync::atomic::AtomicU64 =\n    std::sync::atomic::AtomicU64::new(0);\n"
                "pub(super) static D: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);\n"
                "fn f() { C.fetch_add(1, std::sync::atomic::Ordering::Relaxed); D.store(true, Ordering::Relaxed); }\n")
        r = Repo(self, src(body))
        self.assertEqual(r.names(), ["C", "D"])
        self.assertEqual({d.name: d.line for d in r.unread()}, {"C": 2, "D": 4})

    def test_non_counter_atomic_types_are_ignored(self):
        body = ("static P: std::sync::atomic::AtomicPtr<u8> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());\n"
                "fn f() { P.store(std::ptr::null_mut(), Ordering::Relaxed); }\n")
        self.assertEqual(Repo(self, src(body)).names(), [])

    def test_bare_reference_registers_the_counter(self):
        body = ("static C: AtomicU64 = AtomicU64::new(0);\nstatic D: AtomicU64 = AtomicU64::new(0);\n"
                "static E: AtomicU64 = AtomicU64::new(0);\n"
                "static REGISTRY: &[(&str, &AtomicU64)] = &[(\"c\", &C)];\n"
                "fn f() { C.fetch_add(1, Ordering::Relaxed); D.fetch_add(1, Ordering::Relaxed); "
                "E.fetch_add(1, Ordering::Relaxed); register(\"d\", &D); fault_counter!(E); }\n")
        self.assertEqual(Repo(self, src(body)).names(), [])

    def test_format_string_inline_arg_is_a_read(self):
        body = ("static C: AtomicU64 = AtomicU64::new(0);\n"
                "fn f() { C.fetch_add(1, Ordering::Relaxed); println!(\"{C:?}\"); }\n")
        self.assertEqual(Repo(self, src(body)).names(), [])


class LexingTests(unittest.TestCase):
    def test_comments_and_strings_do_not_mark_counter_as_read(self):
        body = ("static C: AtomicU64 = AtomicU64::new(0);\n"
                "/// docs mention C.load(Ordering::Relaxed)\n"
                "fn f() {\n"
                "    // C.load(Ordering::Relaxed)\n"
                "    /* outer /* nested C.load(x) */ still C.load(y) */\n"
                "    let s = \"C.load(Ordering::Relaxed) // not a comment\";\n"
                "    let r = r#\"C.load(\"quoted\")\"#;\n"
                "    C.fetch_add(1, Ordering::Relaxed);\n"
                "}\n")
        self.assertEqual(Repo(self, src(body)).names(), ["C"])

    def test_string_with_comment_marker_does_not_hide_following_code(self):
        body = ("static C: AtomicU64 = AtomicU64::new(0);\n"
                "fn f() { let _s = \"//\"; let _c = '\"'; C.fetch_add(1, Ordering::Relaxed); }\n"
                "fn g() -> u64 { C.load(Ordering::Relaxed) }\n")
        self.assertEqual(Repo(self, src(body)).names(), [])

    def test_commented_out_write_does_not_create_a_finding(self):
        body = "static C: AtomicU64 = AtomicU64::new(0);\n// C.fetch_add(1, Ordering::Relaxed);\n"
        self.assertEqual(Repo(self, src(body)).names(), [])

    def test_lifetimes_and_brace_chars_keep_scopes_intact(self):
        body = ("fn f<'a>(x: &'a str) -> char { static C: AtomicU64 = AtomicU64::new(0); "
                "C.fetch_add(1, Ordering::Relaxed); let _b = '{'; x.chars().next().unwrap() }\n"
                "fn g() -> u64 { 0 }\n")
        r = Repo(self, src(body))
        self.assertEqual([d.key for d in r.unread()], ["crates/demo/src/lib.rs:f::C"])


class ScopeTests(unittest.TestCase):
    def test_pub_crate_read_in_other_file_is_clean(self):
        r = Repo(self, {
            "crates/demo/src/lib.rs": "mod a;\nmod b;\n",
            "crates/demo/src/a.rs": HEAD + "pub(crate) static C: AtomicU64 = AtomicU64::new(0);\n"
                                           "pub fn bump() { C.fetch_add(1, Ordering::Relaxed); }\n",
            "crates/demo/src/b.rs": HEAD + "pub fn get() -> u64 { crate::a::C.load(Ordering::Relaxed) }\n",
        })
        self.assertEqual(r.names(), [])

    def test_pub_crate_without_any_reader_is_flagged(self):
        r = Repo(self, {
            "crates/demo/src/lib.rs": "mod a;\nmod b;\n",
            "crates/demo/src/a.rs": HEAD + "pub(crate) static C: AtomicU64 = AtomicU64::new(0);\n"
                                           "pub fn bump() { C.fetch_add(1, Ordering::Relaxed); }\n",
            "crates/demo/src/b.rs": "pub fn nothing() {}\n",
        })
        self.assertEqual(r.names(), ["C"])

    def test_pub_static_read_from_another_crate_is_clean(self):
        r = Repo(self, {
            "crates/demo/src/lib.rs": HEAD + "pub static C: AtomicU64 = AtomicU64::new(0);\n"
                                             "pub fn bump() { C.fetch_add(1, Ordering::Relaxed); }\n",
            "apps/tool/Cargo.toml": "[package]\nname = \"tool\"\n",
            "apps/tool/src/main.rs": HEAD + "fn main() { println!(\"{}\", demo::C.load(Ordering::Relaxed)); }\n",
        })
        self.assertEqual(r.names(), [])

    def test_pub_crate_static_is_not_read_by_a_different_crate(self):
        r = Repo(self, {
            "crates/demo/src/lib.rs": HEAD + "pub(crate) static C: AtomicU64 = AtomicU64::new(0);\n"
                                             "pub fn bump() { C.fetch_add(1, Ordering::Relaxed); }\n",
            "apps/tool/Cargo.toml": "[package]\nname = \"tool\"\n",
            "apps/tool/src/main.rs": HEAD + "static C: AtomicU64 = AtomicU64::new(0);\nfn main() { C.load(Ordering::Relaxed); }\n",
        })
        self.assertEqual(r.names(), ["C"])

    def test_private_static_is_not_read_by_unrelated_sibling_file(self):
        r = Repo(self, {
            "crates/demo/src/lib.rs": "mod a;\nmod b;\n",
            "crates/demo/src/a.rs": HEAD + "static C: AtomicU64 = AtomicU64::new(0);\n"
                                           "fn bump() { C.fetch_add(1, Ordering::Relaxed); }\n",
            "crates/demo/src/b.rs": HEAD + "static C: AtomicU64 = AtomicU64::new(0);\n"
                                           "fn get() -> u64 { C.load(Ordering::Relaxed) }\n",
        })
        self.assertEqual([d.key for d in r.unread()], ["crates/demo/src/a.rs:C"])

    def test_private_static_read_by_child_module_file_is_clean(self):
        r = Repo(self, {
            "crates/demo/src/lib.rs": "mod a;\n",
            "crates/demo/src/a.rs": HEAD + "static C: AtomicU64 = AtomicU64::new(0);\nmod inner;\n"
                                           "fn bump() { C.fetch_add(1, Ordering::Relaxed); }\n",
            "crates/demo/src/a/inner.rs": HEAD + "pub fn get() -> u64 { super::C.load(Ordering::Relaxed) }\n",
        })
        self.assertEqual(r.names(), [])

    def test_function_local_statics_with_same_name_are_scoped_separately(self):
        body = ("fn read_one() -> u64 {\n    static C: AtomicU64 = AtomicU64::new(0);\n"
                "    C.fetch_add(1, Ordering::Relaxed);\n    C.load(Ordering::Relaxed)\n}\n"
                "fn write_only() {\n    static C: AtomicU64 = AtomicU64::new(0);\n"
                "    C.fetch_add(1, Ordering::Relaxed);\n}\n")
        r = Repo(self, src(body))
        self.assertEqual([d.key for d in r.unread()], ["crates/demo/src/lib.rs:write_only::C"])

    def test_function_local_static_does_not_shadow_module_static_reads(self):
        body = ("static C: AtomicU64 = AtomicU64::new(0);\n"
                "fn bump() { C.fetch_add(1, Ordering::Relaxed); }\n"
                "fn local() { static C: AtomicU64 = AtomicU64::new(0); C.load(Ordering::Relaxed); }\n")
        r = Repo(self, src(body))
        self.assertEqual([d.key for d in r.unread()], ["crates/demo/src/lib.rs:C"])

    def test_use_import_is_not_a_read(self):
        r = Repo(self, {
            "crates/demo/src/lib.rs": "mod a;\nmod b;\n",
            "crates/demo/src/a.rs": HEAD + "pub(crate) static C: AtomicU64 = AtomicU64::new(0);\n"
                                           "pub fn bump() { C.fetch_add(1, Ordering::Relaxed); }\n",
            "crates/demo/src/b.rs": "use crate::a::C;\npub fn nothing() {}\n",
        })
        self.assertEqual(r.names(), ["C"])


class TestCodeTests(unittest.TestCase):
    def test_cfg_test_module_declarations_and_writes_are_ignored(self):
        body = ("#[cfg(test)]\nmod tests {\n    use super::*;\n"
                "    static T: AtomicU64 = AtomicU64::new(0);\n"
                "    #[test]\n    fn t() { T.fetch_add(1, Ordering::Relaxed); }\n}\n")
        self.assertEqual(Repo(self, src(body)).names(), [])

    def test_read_only_in_tests_is_flagged_and_marked(self):
        body = ("static C: AtomicU64 = AtomicU64::new(0);\nfn bump() { C.fetch_add(1, Ordering::Relaxed); }\n"
                "#[cfg(test)]\nmod tests {\n    use super::*;\n"
                "    #[test]\n    fn t() { assert_eq!(C.load(Ordering::Relaxed), 0); }\n}\n")
        r = Repo(self, src(body))
        self.assertEqual(r.names(), ["C"])
        self.assertEqual(r.names(include_tests=True), [])
        code, out, err = r.run(allowlist=[])
        self.assertEqual(code, 1)
        self.assertIn("(read only by test code)", err)

    def test_out_of_line_test_module_and_tests_dir_are_ignored(self):
        r = Repo(self, {
            "crates/demo/src/lib.rs": "#[cfg(test)]\nmod unit_tests;\n",
            "crates/demo/src/unit_tests.rs": HEAD + "static T: AtomicU64 = AtomicU64::new(0);\n"
                                                    "fn f() { T.fetch_add(1, Ordering::Relaxed); }\n",
            "crates/demo/tests/it.rs": HEAD + "static U: AtomicU64 = AtomicU64::new(0);\n"
                                              "fn f() { U.fetch_add(1, Ordering::Relaxed); }\n",
        })
        self.assertEqual(r.names(), [])
        self.assertEqual(r.names(include_tests=True), ["T", "U"])

    def test_cfg_test_item_is_blanked_but_following_code_is_kept(self):
        body = ("#[cfg(test)]\nfn only_test() { C.load(Ordering::Relaxed); }\n"
                "static C: AtomicU64 = AtomicU64::new(0);\nfn f() { C.fetch_add(1, Ordering::Relaxed); }\n")
        self.assertEqual(Repo(self, src(body)).names(), ["C"])


class AllowlistTests(unittest.TestCase):
    BODY = "static C: AtomicU64 = AtomicU64::new(0);\nfn f() { C.fetch_add(1, Ordering::Relaxed); }\n"
    KEY = "crates/demo/src/lib.rs:C"

    def test_allowlisted_counter_passes_and_is_reported(self):
        code, out, err = Repo(self, src(self.BODY)).run(allowlist=[self.KEY, "# comment"])
        self.assertEqual(code, 0)
        self.assertIn("allowlisted: crates/demo/src/lib.rs:2: C", out)
        self.assertEqual(err, "")

    def test_new_unread_counter_fails_with_file_line_ident(self):
        code, out, err = Repo(self, src(self.BODY)).run(allowlist=[])
        self.assertEqual(code, 1)
        self.assertIn("crates/demo/src/lib.rs:2: C:", err)

    def test_stale_entry_is_reported_and_fails_only_when_strict(self):
        r = Repo(self, src("static C: AtomicU64 = AtomicU64::new(0);\nfn g() -> u64 { C.load(Ordering::Relaxed) }\n"))
        code, out, err = r.run(allowlist=[self.KEY])
        self.assertEqual(code, 0)
        self.assertIn(f"stale allowlist entry (fixed or removed): {self.KEY}", out)
        code, out, err = r.run(allowlist=[self.KEY], strict_allowlist=True)
        self.assertEqual(code, 1)
        self.assertIn("--strict-allowlist", err)

    def test_no_allowlist_fails_on_any_unread_and_report_mode_never_fails(self):
        r = Repo(self, src(self.BODY))
        code, out, _ = r.run(use_allowlist=False)
        self.assertEqual((code, "C (written, never read)" in out), (1, True))
        code, out, _ = r.run(use_allowlist=False, report_only=True)
        self.assertEqual((code, "1 unread counter(s)" in out), (0, True))

    def test_update_allowlist_roundtrips_to_a_clean_run(self):
        r = Repo(self, src(self.BODY))
        text = cua.render_allowlist(r.unread())
        self.assertIn(self.KEY, cua.parse_allowlist(text))
        code, _, _ = r.run(allowlist=sorted(cua.parse_allowlist(text)))
        self.assertEqual(code, 0)

    def test_second_same_name_static_in_one_file_needs_its_own_entry(self):
        body = ("fn a() { static C: AtomicU64 = AtomicU64::new(0); C.fetch_add(1, Ordering::Relaxed); }\n"
                "fn b() { static C: AtomicU64 = AtomicU64::new(0); C.fetch_add(1, Ordering::Relaxed); }\n")
        r = Repo(self, src(body))
        self.assertEqual(sorted(d.key for d in r.unread()), ["crates/demo/src/lib.rs:a::C", "crates/demo/src/lib.rs:b::C"])
        code, _, err = r.run(allowlist=["crates/demo/src/lib.rs:a::C"])
        self.assertEqual(code, 1)
        self.assertIn("lib.rs:3: C", err)


if __name__ == "__main__":
    unittest.main()
