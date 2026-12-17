import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fleet"))
from assignments import extract, associate
from placement import runs, LAYOUTS


class Layouts(unittest.TestCase):
    def test_runs(self):
        self.assertEqual(list(map(runs, LAYOUTS.values())), [1, 1, 2, 3, 4])

    def test_filter(self):
        sample = [
            "0.111 I slot print_timing: id  2 | task 05 |        eval time =  500.30 ms /    48 tokens (",
            "private content we do not want",
            "0.112 I slot print_timing: id  3 | task 06 | prompt eval time =  500.30 ms /    48 tokens (",
        ]
        data = extract(sample)
        self.assertEqual(data, [(2, 500.30, 48)])
        self.assertEqual(
            associate(data, [("test", "ticket", 1, 1.0)])[0]["assigned"], [2]
        )
        with self.assertRaises(ValueError):
            associate(data, [("test", "history", 1, 1.0)])
