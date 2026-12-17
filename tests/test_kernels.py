import json
import unittest
from scripts.kernel_report import reduce_trace, intervals


class KernelReport(unittest.TestCase):
    def test_strip_and_merge(self):
        def event(t, d, name="hidden/host:private"):
            return dict(
                cat="kernel",
                ph="X",
                ts=t,
                dur=d,
                name=name,
                args={"device": 0, "id": "private"},
            )

        rows = reduce_trace(
            dict(
                traceEvents=[
                    event(105, 7),
                    event(100, 10, "gemm_tile[private]"),
                    event(117, 1),
                    dict(cat="cpu_op", ph="X"),
                ]
            )
        )
        self.assertNotIn("private", json.dumps(rows))
        self.assertEqual(rows[0]["family"], "GEMM")
        self.assertEqual(intervals(rows), (3, 18, 13, 18))
        with self.assertRaises(ValueError):
            reduce_trace(dict(traceEvents=[event(1, -1)]))
