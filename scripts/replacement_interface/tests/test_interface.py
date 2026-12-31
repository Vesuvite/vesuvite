"""Tests of the converter, on small shaders in fixtures/. `python3 -m unittest discover -s scripts/replacement_interface/tests`"""

from __future__ import annotations

import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import build  # noqa: E402
import compare  # noqa: E402
import convert  # noqa: E402

KNOWN = HERE / "fixtures/known"
UNKNOWN = HERE / "fixtures/unknown"
INCLUDE = HERE.parent / "include"
GENERATED, WRITTEN = "0000000000000001.compute", "0000000000000002.compute"
TOOLS = all(shutil.which(t) for t in ("dxc", "spirv-dis", "spirv-val"))


class Folder(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)

    def converted(self, name: str) -> str:
        _, errors = convert.run(KNOWN, self.tmp / "out", [], 1)
        self.assertEqual(errors, {})
        return (self.tmp / "out" / f"{name}.hlsl").read_text()


class Conversion(Folder):
    def test_no_trace_of_todays_interface_is_left(self) -> None:
        for name in (GENERATED, WRITTEN):
            text = re.sub(r"//.*", "", self.converted(name))
            for word in ("table_lists", "view_shifts", "ResourceDescriptorHeap", "NULL_SLOT", "TITLE_LIMIT", "register("):
                self.assertNotIn(word, text, name)

    def test_entries_name_root_parameter_and_byte(self) -> None:
        text = self.converted(GENERATED)
        self.assertIn("li_entry(1u, 64u)", text)
        self.assertIn("li_entry(0u, 160u)", text)
        self.assertIn("candidate(li_entry_key(1u, 32u), _70)", text)

    def test_literal_offsets_are_told_from_computed_ones(self) -> None:
        text = self.converted(GENERATED)
        self.assertRegex(text, r"li_load_literal\(_114, .*, 1420u\)")
        self.assertRegex(text, r"li_const_literal\(_154, .*, 20u\)")
        self.assertRegex(text, r"li_load\(_114, \(min\(\(\(_128")

    def test_a_literal_given_to_a_function_stays_literal(self) -> None:
        text = self.converted(WRITTEN)
        self.assertRegex(text, r"uint cbv_u_lit_off\(Cbv c, uint off\)\n\{\n.*\n.*li_const_literal\(b, .*, off\);")
        self.assertIn("cbv_u_lit_off(c, 0x90u) + cbv_u(c, id.x * 4u)", text)
        self.assertRegex(text, r"uint cbv_row_lit_row\(Cbv c, uint row\) \{ .*li_const_literal\(b, .*, row \* 16u\)")
        # A row need not be a multiple of 4, an offset that is cut to whole dwords must be.
        self.assertIn("cbv_row_lit_row(c, 5u) + cbv_u(c, 0x52u)", text)

    def test_a_buffer_view_is_never_read_as_constants(self) -> None:
        self.assertRegex(self.converted(WRITTEN), r"x \+= li_load_literal\(raw, .*, 8u\)")

    def test_a_store_through_a_local_resource_stays(self) -> None:
        self.assertIn("list[shared_words[1]] =", self.converted(WRITTEN))

    def test_host_words_and_dead_code(self) -> None:
        text = self.converted(GENERATED)
        self.assertIn("li_group_base()", text)
        self.assertIn("li_structure_address(1, 8).y", text)
        for name in ("_205", "_209", "_149"):  # nothing reads them, and the interface has no such thing
            self.assertNotIn(name, text)
        self.assertIn("_400 = _300;", text)  # nothing reads it either, but it needs nothing special

    def test_the_same_input_gives_the_same_output(self) -> None:
        for out in ("a", "b"):
            convert.run(KNOWN, self.tmp / out, [], 2)
        files = sorted(p.name for p in (self.tmp / "a").iterdir())
        self.assertGreaterEqual(len(files), 4)
        for name in files:
            self.assertEqual((self.tmp / "a" / name).read_bytes(), (self.tmp / "b" / name).read_bytes(), name)

    def test_every_unknown_access_is_an_error_with_its_line(self) -> None:
        census, errors = convert.run(UNKNOWN, self.tmp / "out", [], 2)
        self.assertEqual(len(census), 6)
        for path in sorted(UNKNOWN.glob("*.hlsl")):
            line, message = re.match(r"// expect (\d+): (.*)", path.read_text()).groups()
            found = "\n".join(errors.get(path.stem, []))
            self.assertIn(f"{path.name}:{line}: ", found)
            self.assertIn(message, found, path.name)
            self.assertFalse((self.tmp / "out" / path.name).exists())


@unittest.skipUnless(TOOLS, "needs dxc, spirv-dis and spirv-val")
class Compiled(Folder):
    def compiled(self, source: Path, out: str, include: list[Path], defines: list[str] = []) -> Path:
        result = build.build(source, self.tmp / out, defines, include, [], 2)
        self.assertEqual({k: v for k, v in result.items() if v}, {})
        return self.tmp / out

    def test_equal_with_todays_include(self) -> None:
        self.converted(GENERATED)
        before = self.compiled(KNOWN, "before", [])
        after = self.compiled(self.tmp / "out", "after", [INCLUDE / "today", KNOWN], ["LI_LANES_AS_BEFORE"])
        for name in (GENERATED, WRITTEN):
            self.assertEqual(compare.pair((before / f"{name}.spv", after / f"{name}.spv"))[1:], (True, ""), name)
        form = "VSV_FIRST_FORM=1"  # the other branch of an #if, with a macro of the same name
        before = self.compiled(KNOWN, "before-form", [], [form])
        after = self.compiled(self.tmp / "out", "after-form", [INCLUDE / "today", KNOWN], ["LI_LANES_AS_BEFORE", form])
        self.assertTrue(compare.pair((before / f"{WRITTEN}.spv", after / f"{WRITTEN}.spv"))[1])

    def test_the_comparison_sees_a_change(self) -> None:
        changes = {
            GENERATED: [("+ 1420u", "+ 1424u"), ("* 116u", "* 112u"), ("17u, 213u", "17u, 212u"), ("+ 64u) >> 5u", "+ 96u) >> 5u")],
            WRITTEN: [("list[shared_words[1]] =", "x +="), ("off + s;", "off - s;"), ("id.x * 4u", "id.y * 4u"), ("P float", "float")],
        }
        before = self.compiled(KNOWN, "before", [])
        for name, pairs in changes.items():
            for i, (old, new) in enumerate(pairs):
                source = self.tmp / f"{name}{i}"
                source.mkdir()
                text = (KNOWN / f"{name}.hlsl").read_text()
                self.assertIn(old.replace("+ 1420u", "1420u +"), text)
                old, new = (x.replace("+ 142", "142") + (" +" if "142" in x else "") for x in (old, new))
                (source / f"{name}.hlsl").write_text(text.replace(old, new))
                shutil.copy(KNOWN / "view_heap_layout.hlsli", source)
                after = self.compiled(source, f"{name}{i}-spv", [])
                self.assertFalse(compare.pair((before / f"{name}.spv", after / f"{name}.spv"))[1], new)


if __name__ == "__main__":
    unittest.main()
