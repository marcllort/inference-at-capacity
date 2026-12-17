from scripts.materialize import mapping
from math import prod
import unittest


class Weights(unittest.TestCase):
    def test_control_map(self):
        names = mapping()
        self.assertEqual(len(names), 434)
        self.assertEqual(len({h for h, _ in names.values()}), 434)
        self.assertEqual(
            names["blk.1.attn_k.bias"], ("model.layers.1.self_attn.k_proj.bias", (256,))
        )
        self.assertEqual(sum(prod(s) for _, s in names.values()), 3085938688)
