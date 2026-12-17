import unittest
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

from windows.capture import COUNTS, orders
from windows.report import check_tokens, compute, initial, measures, paired


def request(i, *, first=750, pace=35):
    return {
        "i": i,
        "start_ms": (i // 8) * 2000 + i,
        "e2e_ms": 1800,
        "ttft_ms": first,
        "tpot_ms": pace,
        "prompt_sha256": f"p{i}",
        "text_sha256": f"t{i}",
    }


class FiniteWindows(unittest.TestCase):
    def test_orders_use_all_permutations(self):
        plan = list(map(tuple, orders()))
        self.assertCountEqual(plan, permutations(COUNTS))
        for slot in range(3):
            for count in COUNTS:
                self.assertEqual(sum(nt[slot] == count for nt in plan), 2)

    def test_joint_limits_and_threshold(self):
        rows = [request(i) for i in range(20)]
        rows[0]["ttft_ms"] += 0.01
        self.assertTrue(measures(rows)["clears_floor"])
        rows[1]["tpot_ms"] += 0.01
        self.assertFalse(measures(rows)["clears_floor"])
        self.assertEqual(measures(rows)["passed"], 18)

    def test_no_concurrency_if_first_wave_is_serial(self):
        rows = [request(i) for i in range(16)]
        self.assertEqual(initial(rows), 7)
        rows[7]["start_ms"] = 1900
        with self.assertRaisesRegex(ValueError, "concurrent"):
            initial(rows)
        rows[7]["start_ms"] = 7
        rows[8]["start_ms"] = 0
        with self.assertRaisesRegex(ValueError, "overlap"):
            initial(rows)

    def test_percentage_change_with_identical_first_outcomes(self):
        rows = [request(i, first=800 if i < 4 else 450) for i in range(32)]
        contrast = paired(101, rows[:16], rows)
        self.assertEqual(contrast["flips"], 0)
        self.assertAlmostEqual(contrast["change_pp"], 12.5)
        broken = [dict(x) for x in rows]
        broken[5]["prompt_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "unpaired"):
            paired(101, rows[:16], broken)

    def test_counters_and_cache(self):
        keys = [
            "llamacpp:" + x
            for x in (
                "prompt_tokens_total",
                "prompt_tokens_cached_total",
                "tokens_predicted_total",
            )
        ]
        trial = {
            "before": dict.fromkeys(keys, 0),
            "after": dict(zip(keys, [192 * 16, 0, 96 * 16], strict=True)),
        }
        check_tokens(trial, 16)
        trial["after"][keys[1]] = 1
        with self.assertRaisesRegex(ValueError, "cached"):
            check_tokens(trial, 16)

    def test_incomplete_capture(self):
        with (
            TemporaryDirectory() as path,
            self.assertRaisesRegex(ValueError, "incomplete"),
        ):
            compute(Path(path))
