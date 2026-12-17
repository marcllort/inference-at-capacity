import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fleet"))
from model import arrivals, Request, simulate, CLASSES
from plan import count


def profile():
    return {
        (k, b): [dict(duration=1, rows=[dict(first=0.1, last=1)] * b)]
        for k in CLASSES
        for b in range(1, 5)
    }


class TestFleet(unittest.TestCase):
    def test_loss_counts_and_drain(self):
        requests = [Request(0, 0, "ticket"), Request(0.2, 1, "ticket")]
        rows, meta = simulate(requests, 1, profile(), 0, fault=(0.5, 2))
        self.assertEqual([x["status"] for x in rows], ["lost", "ok"])
        self.assertEqual(meta["seconds"], 3)
        self.assertEqual(meta["billable_gpu_s"], 3)
        self.assertAlmostEqual(rows[1]["wait_s"], 1.8)
        self.assertEqual(count(rows, meta, 1)["attainment"], 0)

    def test_sharing_and_overflow(self):
        rs = [Request(0.01, i, "ticket") for i in range(7)]
        rows, _ = simulate(rs, 1, profile(), 0, queue_size=4)
        self.assertEqual(sum(r["passed"] for r in rows), 4)
        self.assertEqual(len([r for r in rows if r["status"] == "rejected"]), 0)
        rows, _ = simulate(rs, 1, profile(), 0, queue_size=2)
        self.assertEqual(sum(r["status"] == "rejected" for r in rows), 5)
        self.assertEqual(sum(r["passed"] for r in rows), 2)
        self.assertAlmostEqual(
            count(
                rows,
                dict(
                    billable_gpu_s=1, seconds=1, peak_replicas=1, peak_queue=2, waves=1
                ),
                1,
            )["attainment"],
            200 / 7,
        )

    def test_scaling_charges_boot(self):
        trace = [Request(4.8, i, "ticket") for i in range(10)]
        _, meta = simulate(trace, 10, profile(), 4, replicas=1, boot=3, ceiling=2)
        self.assertEqual(meta["starts"], [0, 5])
        self.assertEqual(meta["billable_gpu_s"], 15)

    def test_reproducibility(self):
        t, d = arrivals(103, [(30, 5)])
        self.assertEqual(simulate(t, d, profile(), 2), simulate(t, d, profile(), 2))
        with self.assertRaises(ValueError):
            simulate(t + t, d, profile(), 2)
