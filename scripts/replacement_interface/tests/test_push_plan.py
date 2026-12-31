"""The place function, on the cases the Rust side runs too."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from push_plan import PlanFault, outside, place_roots, seal, tables_left_in_memory  # noqa: E402

VECTORS = json.loads((HERE / "push_plan_vectors.json").read_text())


def result(make):
    try:
        return make()
    except PlanFault as e:
        return e.name


class Vectors(unittest.TestCase):
    def test_roots(self) -> None:
        for case in VECTORS["roots"]:
            with self.subTest(case["name"]):
                got = result(lambda: [[r.slot, r.at] for r in place_roots(map(tuple, case["params"]))])
                self.assertEqual(got, case.get("places", case.get("fault")))

    def test_plans(self) -> None:
        for case in VECTORS["plans"]:
            roots = place_roots(map(tuple, case["roots"]))
            wanted = [tuple(w) for w in case["wanted"]]
            for order in (wanted, wanted[::-1]):
                with self.subTest(case["name"]):
                    self.assertEqual(result(lambda: tables_left_in_memory(case["side"], roots, order)), case["left"])
                    words = result(lambda: seal(case["side"], roots, order, case["persistent"]))
                    self.assertEqual(words if isinstance(words, str) else [list(w) for w in words], case.get("words", case.get("fault")))
                    if not isinstance(words, str):
                        self.assertEqual(outside(words, roots), [])

    def test_a_word_on_anothers_place_is_seen(self) -> None:
        roots = place_roots([(0, "Table", 1), (1, "Table", 1)])
        words = seal("First", roots, [(1, 0, "Constant", 16), (1, 1, "Slot", 0)])
        for at in (5, 7, 64):  # a root word, the other half of the constant, past the end
            self.assertEqual(len(outside([words[0], words[1]._replace(at=at)], roots)), 1, at)


if __name__ == "__main__":
    unittest.main()
