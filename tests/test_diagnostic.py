import unittest

from routing.diagnostic import read_probability
from routing.diagnostic_report import metrics


class Evidence(unittest.TestCase):
    def test_selected_id_and_actual_top(self):
        pos = {
            "151665": {"rank": 1, "logprob": -0.1},
            "32": {"rank": 280, "logprob": -18.2},
        }
        r = read_probability(pos, 32, 151665)
        self.assertEqual(r, dict(rank=280, logp=-18.2, top_is_marker=True))

    def test_tied_legal_logits_do_not_pick_an_arbitrary_winner(self):
        base = dict(i=0, ticket="C-0", prompt_sha256="hash", expected="A", answer="B")
        data = dict(
            **base,
            block=0,
            outcomes={"ABCD": "B", "DCBA": "B"},
            scores={k: dict(rank=20, logp=-4, top_is_marker=True) for k in "ABCD"},
        )
        first = metrics(data, base)
        self.assertEqual(first["raw_winner"], "tie")
        self.assertAlmostEqual(first["winner_share"], 0.25)
        data["scores"]["B"]["logp"] = -3
        self.assertEqual(metrics(data, base)["raw_winner"], "B")
        with self.assertRaises(ValueError):
            metrics(data, {**base, "i": 1})
        data["scores"]["A"]["logp"] = float("nan")
        with self.assertRaises(ValueError):
            metrics(data, base)

    def test_trial_discovery_is_separate_from_position_diagnostics(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from analyze import benchmark_configs

        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            for name, cfg in [
                ("test", {"levels": [1, 2]}),
                ("partial", {}),
                ("scores", {"files": {"routing/diagnostic.py": "digest"}}),
            ]:
                (p / name).mkdir()
                (p / name / "config.json").write_text(json.dumps(cfg))
            self.assertEqual(
                [c.parent.name for c in benchmark_configs(p)], ["partial", "test"]
            )
