import hashlib
import unittest
from unittest.mock import patch
from scripts import tied_head
from scripts.control_check import cases


class Compatibility(unittest.TestCase):
    def test_patch_reversible_and_pinned(self):
        old = b"# synthetic fixture\n" + tied_head.OLD + b"\n"
        with self.assertRaises(ValueError):
            tied_head.updated(old)
        with patch.object(tied_head, "BEFORE", hashlib.sha256(old).hexdigest()):
            new = tied_head.updated(old)
            self.assertEqual(tied_head.updated(new, True), old)
            with self.assertRaises(ValueError):
                tied_head.updated(new)
            with self.assertRaises(ValueError):
                tied_head.updated(new + b"unknown", True)

    def test_letters(self):
        prompts = cases()
        self.assertEqual(len(set(prompts)), 16)
        self.assertEqual(sorted(x[1] for x in prompts), list("AAAABBBBCCCCDDDD"))

    def test_log_allowlist(self):
        from scripts.backend import summarize

        lines = [
            "Resolved architecture: Qwen2ForCausalLM",
            "GPU KV cache size: 29,120 tokens",
            "attention |  36 | FLASH_ATTN    | private-context",
            "linear  |  146 | unquantized [w=float16] | private-path",
            "Graph capturing finished in 9 seconds",
        ]
        x = summarize("\n".join(lines))
        self.assertNotIn("private", str(x))
        self.assertEqual(x["kv_tokens"], 29120)
        self.assertTrue(x["capture_finished"])
        with self.assertRaises(ValueError):
            summarize("\n".join(lines * 2))
