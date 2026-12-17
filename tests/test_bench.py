import json
import unittest
from bench import Stream, metrics, synthetic
from analyze import quantile, summarize


class Streaming(unittest.TestCase):
    def test_partial_and_empty_events(self):
        s = Stream()
        for stamp, item in [
            (0.03, {"choices": [{"text": ""}]}),
            (0.10, {"choices": [{"text": "A"}]}),
            (0.16, {"choices": [{"text": "BC", "finish_reason": "length"}]}),
            (
                0.17,
                {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 3}},
            ),
        ]:
            s.feed(b"data: " + json.dumps(item).encode(), stamp)
        with self.assertRaises(ValueError):
            s.result(0, 0.2, 12, 3)
        s.feed(b"data: [DONE]", 0.19)
        rec = s.result(0, 0.2, 12, 3)
        self.assertEqual(
            (rec["ttft_ms"], rec["tpot_ms"], rec["e2e_ms"]), (100, 30, 200)
        )
        self.assertEqual(rec["event_deltas_us"], [60000])
        self.assertEqual(rec["text_events"], 2)
        with self.assertRaises(ValueError):
            s.result(0, 0.2, 12, 4)

    def test_private_labels_not_stored(self):
        self.assertEqual(
            metrics(
                '# HELP metric\nvllm:prefix_cache_hits_total{model_name="local"} 19\nunrelated 2'
            ),
            {"vllm:prefix_cache_hits_total": 19},
        )

    def test_shared_workload(self):
        self.assertEqual(synthetic(1, 1, True)[0], synthetic(2, 1, True)[0])
        self.assertNotEqual(synthetic(1, 1, False)[0], synthetic(2, 1, False)[0])

    def test_quantile(self):
        self.assertEqual(quantile([500, 100, 300], 0.95), 480)
        self.assertEqual(quantile([10], 0.05), 10)

    def test_cost_and_goodput_use_all_time(self):
        row = {
            "ttft_ms": 400,
            "tpot_ms": 25,
            "e2e_ms": 2700,
            "output_tokens": 100,
            "text_events": 100,
            "event_deltas_us": [25000] * 99,
        }
        fails = dict(row, ttft_ms=750.1)
        s = dict(core_c=60, busy=70, mem_busy=40, used_mib=10000, t_ms=5, energy_mj=0)
        data = [
            (dict(seconds=4), [row, fails], [s, dict(s, t_ms=4000, energy_mj=800000)])
        ]
        result = summarize(data, hourly=0.90)
        self.assertEqual(result["gpu_pct"], 70)
        self.assertAlmostEqual(result["watts"], 800 / 3.995)
        self.assertEqual(result["tok_s"], 50)
        self.assertEqual(result["good_req_s"], 0.25)
        self.assertAlmostEqual(result["cost_per_1k_good"], 1)
        self.assertAlmostEqual(result["j_per_token"], 4)
        self.assertIsNone(summarize(data, ttft=10)["cost_per_1k_good"])
