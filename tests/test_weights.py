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

    def test_payload_excludes_packaging_but_tracks_data_and_vocab(self):
        from types import SimpleNamespace
        from array import array
        from scripts.payload import fingerprint

        class Buffer(array):
            @property
            def size(self):
                return len(self)

        def field(value):
            return SimpleNamespace(parts=[Buffer("B", [value])])

        t = SimpleNamespace(
            name="layer",
            tensor_type=SimpleNamespace(name="Q8_0"),
            shape=[1],
            data=bytearray([1]),
        )
        r = SimpleNamespace(
            fields={"general.name": field(1), "tokenizer.ggml.tokens": field(2)},
            tensors=[t],
        )
        orig = fingerprint(r)
        r.fields["general.name"] = field(8)
        self.assertEqual(fingerprint(r), orig)
        r.fields["tokenizer.ggml.tokens"] = field(3)
        changed = fingerprint(r)
        self.assertNotEqual(changed, orig)
        t.data[0] = 4
        self.assertNotEqual(fingerprint(r), changed)
        r.tensors.append(t)
        with self.assertRaises(ValueError):
            fingerprint(r)
