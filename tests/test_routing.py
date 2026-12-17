import unittest
from collections import Counter

from bench import digest
from routing.design import ORDER, WARM, cases
from routing.report import check_rows, count, group, paired


def fixture(block=0):
    rows = []
    for case in cases(block):
        r = case.copy()
        prompt = r.pop("prompt")
        r.update(
            prompt_sha256=digest(prompt),
            input_tokens=79,
            status=200,
            answer=r["expected"],
            reason="stop",
            start_s=r["scheduled_s"] + 0.01,
            finish_s=r["scheduled_s"] + 1,
            output_tokens=128,
        )
        rows.append(r)
    return rows


class JointServiceContract(unittest.TestCase):
    def test_seeded_block_design(self):
        seen = set()
        for b in range(len(ORDER)):
            rows = fixture(b)
            check_rows(rows, b)
            arms = [r["phase"] for r in rows[WARM:]]
            self.assertEqual(Counter(arms), {"before": 8, "burst": 32, "after": 8})
            for name in set(arms):
                c = Counter(r["expected"] for r in rows if r["phase"] == name)
                self.assertEqual(len(c), 4)
                self.assertEqual(len(set(c.values())), 1)
            ids = {r["ticket"] for r in rows}
            self.assertTrue(ids.isdisjoint(seen))
            seen.update(ids)
            self.assertEqual(fixture(b), rows)

    def test_failures_and_scheduled_clock(self):
        r = fixture()[:5]
        for x in r:
            x["phase"] = "test"
        r[0]["error"] = "TimeoutError"
        r[1]["reason"] = "length"
        r[2]["answer"] = "other"
        r[3].update(start_s=4, finish_s=7)
        r[4].update(start_s=1, finish_s=6)
        c = count(r, 6)
        self.assertEqual(
            (c["good"], c["correct_late"], c["exact"], c["errors"], c["limit"]),
            (1, 1, 2, 1, 1),
        )
        self.assertFalse(c["pass_floor"])

    def test_invalid_pair_and_changed_input_fail(self):
        a, b = fixture(), fixture()
        b[4]["scheduled_s"] += 0.01
        with self.assertRaises(ValueError):
            check_rows(b, 0)
        b = fixture()
        b[41]["prompt_sha256"] = "f" * 64
        items = [
            dict(identity=check_rows(x, 0), rows=x[WARM:], block=0) for x in [a, b]
        ]
        with self.assertRaises(ValueError):
            paired(*items, 6)
        self.assertEqual(paired(items[0], items[0], 6)["both"], 48)

    def test_charge_full_window_and_undefined_price(self):
        rows = fixture()[WARM:]
        arm = dict(rows=rows, engine="vllm", seconds=30, joules=1200, aligned=True)
        s = group([arm])
        self.assertAlmostEqual(s["usd_1k"], 30 / 3.6 / 48)
        self.assertAlmostEqual(s["good_per_s"], 48 / 30)
        self.assertIsNone(group([arm], deadline=0.2)["usd_1k"])

    def test_dispatch_only_clock_can_hide_a_miss(self):
        from routing.report import clock_sensitivity

        row = fixture()[WARM]
        row.update(scheduled_s=1, start_s=1.5, finish_s=7.1)
        outcome = clock_sensitivity(dict(block=0, engine="vllm", rows=[row]), 6)
        self.assertEqual(outcome["from_plan"], 0)
        self.assertEqual(outcome["from_dispatch"], 1)
        self.assertEqual(outcome["lag_above_10ms"], 1)
