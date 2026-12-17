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
