import unittest
from scripts.chat_check import parse
from scripts.sg_graphs import observe
from controls import metrics, rescore
from scripts.verify_control import verify
from pathlib import Path
from unittest.mock import patch


class Controls(unittest.TestCase):
    def test_joint_objective_counts_every_offer(self):
        rows = [
            dict(ttft_ms=750, tpot_ms=35),
            dict(ttft_ms=1, tpot_ms=36),
            dict(ttft_ms=751, tpot_ms=5),
            dict(error="timeout"),
        ]
        group = [(dict(seconds=2), rows, [])]
        self.assertEqual(rescore(group, 750, 35)["passed"], 1)
        self.assertEqual(rescore(group, 750, 35)["good_req_s"], 0.5)
        self.assertEqual(rescore(group, 750, 35)["pass_pct"], 25)
        self.assertEqual(rescore(group, 750, 36)["passed"], 2)
        self.assertIsNone(rescore(group, 0, 35)["cost_per_1k_good"])

    def test_graph_status_only(self):
        lines = [
            "private metadata: cuda graph: True",
            "Decode batch, x, cuda graph: False, x",
            "Decode batch, cuda graph: True",
        ]
        self.assertEqual(observe("\n".join(lines)), dict(graph=1, eager=1))
        with self.assertRaises(ValueError):
            observe(lines[0])

    def test_strict_final_only(self):
        self.assertEqual(parse("<think>irrelevant</think>\n A"), "A")
        self.assertEqual(parse(" A "), "A")
        self.assertEqual(parse("<think>B"), "unfinished")
        self.assertEqual(parse("Answer is D."), "other")

    def test_deferred_metrics_marked(self):
        expected = dict(
            request_queue_time_seconds_count=2,
            prefix_cache_queries_total=8,
            prefix_cache_hits_total=4,
            prompt_tokens_total=8,
            generation_tokens_total=12,
            request_queue_time_seconds_sum=0.01,
            request_prefill_time_seconds_sum=0.03,
            request_decode_time_seconds_sum=0.23,
            num_preemptions_total=0,
        )
        sample = dict(
            after={"vllm:" + k: v for k, v in expected.items()},
            before={"vllm:" + k: 0 for k in expected},
        )
        rows = [dict(cached=2, input_tokens=4, output_tokens=6)] * 2
        self.assertEqual(metrics(sample, rows)["cache_delta"], 0)
        self.assertTrue(metrics(sample, rows)["aligned"])
        sample["after"]["vllm:generation_tokens_total"] = 9
        self.assertFalse(metrics(sample, rows)["aligned"])
        sample["after"]["vllm:generation_tokens_total"] = -1
        with self.assertRaises(ValueError):
            metrics(sample, rows)

    @patch("scripts.verify_control.workloads")
    def test_changed_token_id_refused(self, workloads):
        fields = [
            "gpu",
            "driver",
            "limit_w",
            "input",
            "output",
            "seed",
            "count",
            "warm",
            "mode",
            "shared",
            "control_template",
            "unique_trials",
        ]
        cfg = {k: 1 for k in fields}
        workloads.side_effect = [
            (cfg, {"case": ("a", 192, 96)}),
            (cfg, {"case": ("b", 192, 96)}),
        ]
        with self.assertRaises(ValueError):
            verify([Path("one"), Path("two")])
