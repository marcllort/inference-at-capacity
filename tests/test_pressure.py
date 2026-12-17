import unittest
from pressure.design import N, INPUT, OUTPUT, BYTES
from pressure.capture import gauges, capacity
from pathlib import Path
from unittest.mock import patch


class Pressure(unittest.TestCase):
    def test_bounds(self):
        quota = 256 * 2**20 // BYTES
        self.assertLess(N * INPUT, quota)
        self.assertGreater(N * (INPUT + OUTPUT - 1), quota)
        self.assertLess(N * (INPUT + OUTPUT), 1024 * 2**20 // BYTES)
        self.assertEqual(BYTES, 36864)

    def test_occupancy(self):
        text = "\n".join(
            "vllm:" + key + '{engine="0"} ' + str(v)
            for key, v in [
                ("num_requests_running", 8),
                ("num_requests_waiting", 0),
                ("kv_cache_usage_perc", 0.91),
                ("num_preemptions_total", 2),
            ]
        )
        self.assertEqual(gauges(text)["kv_cache_usage_perc"], 0.91)
        with self.assertRaises(ValueError):
            gauges(text + "\n" + text)
        with self.assertRaises(ValueError):
            gauges(text.replace("0.91", "91.0"))

    @patch.object(Path, "read_text")
    def test_startup(self, read):
        read.return_value = "private GPU KV cache size: 29,120 tokens, other"
        self.assertEqual(capacity(Path("log")), 29120)
        read.return_value *= 2
        with self.assertRaises(ValueError):
            capacity(Path("log"))
