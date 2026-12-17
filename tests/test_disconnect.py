import unittest
from gateway.capture import counts
from gateway.report import by_group


class GatewayTests(unittest.TestCase):
    def test_metrics_dont_leak_labels(self):
        names = (
            "prompt_tokens_total",
            "generation_tokens_total",
            "prefix_cache_hits_total",
            "num_preemptions_total",
            "num_requests_waiting",
            "num_requests_running",
        )
        text = "\n".join(f'vllm:{key}{{model="private"}} 0.0' for key in names)
        details = (
            '\nvllm:request_success_total{finished_reason="length",model="private"} 12.0\n'
            + 'vllm:request_success_total{finished_reason="abort",model="private"} 6.0'
        )
        with self.assertRaises(ValueError):
            counts(text)
        result = counts(text + details)
        self.assertNotIn("private", str(result))
        self.assertEqual(result["abort"], 6)
        self.assertEqual(result["length"], 12)

    def test_partition(self):
        data = [
            dict(mode=mode, block=block)
            for block in (1, 2)
            for mode in ("drain", "cancel")
        ]
        self.assertEqual(len(by_group(data)), 4)
