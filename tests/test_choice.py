import unittest
from collections import Counter

from routing.choice import DESKS, LETTERS, ORDER, WARM, directories, intervention
from routing.choice_report import compare, valid
from routing.report import exact


class DirectoryTest(unittest.TestCase):
    def test_complete_counterbalance(self):
        seen = set()
        for b in range(len(ORDER)):
            rows = directories(b)
            self.assertEqual(len(rows), 56)
            for r in rows:
                self.assertIn(f"{r['expected']} = {r['desk']}\n", r["prompt"])
                self.assertNotIn(r["ticket"], seen)
                seen.add(r["ticket"])
            pairs = Counter((r["desk"], r["expected"]) for r in rows[WARM:])
            self.assertEqual(
                pairs, Counter({(d, k): 3 for d in DESKS for k in LETTERS})
            )
            for phase in ("before", "burst", "after"):
                counts = Counter(r["expected"] for r in rows if r["phase"] == phase)
                self.assertEqual(len(set(counts.values())), 1)
            self.assertEqual(rows, directories(b))

    def test_only_the_constraint_changes(self):
        original = {"prompt": [1, 2], "max_tokens": 512}
        a, b = [intervention(original, mode) for mode in ("free", "choice")]
        self.assertEqual(b.pop("structured_outputs"), {"choice": ["A", "B", "C", "D"]})
        self.assertEqual(b, a)
        self.assertIsNot(a, original)
        with self.assertRaises(ValueError):
            intervention(original, "temperature")

    def test_valid_can_be_wrong(self):
        x = dict(
            status=200,
            reason="stop",
            answer="C",
            expected="A",
            scheduled_s=1,
            finish_s=7,
        )
        self.assertTrue(valid(x))
        self.assertFalse(exact(x))
        self.assertFalse(valid({**x, "reason": "length"}))
        self.assertFalse(valid({"error": "timeout"}))
        self.assertFalse(valid({**x, "answer": ""}))
        y = {**x, "answer": "A"}
        a = dict(identity=[1, 2], block=0, rows=[x, y])
        b = dict(identity=[1, 2], block=0, rows=[y, x])
        self.assertEqual(
            compare(a, b), dict(block=0, free_only=1, choice_only=1, both=0, neither=0)
        )
        with self.assertRaises(ValueError):
            compare(a, {**b, "identity": [2, 1]})
