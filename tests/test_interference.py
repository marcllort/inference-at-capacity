import unittest
from interference.report import worst_pause, summarize, audit
from interference.design import order, ISOLATED, MIXED


def stream(i):
    return dict(
        i=i,
        role="chat",
        status=200,
        cached=0,
        input_tokens=192,
        output_tokens=128,
        schedule_ms=0,
        start_ms=1,
        ttft_ms=80,
        tpot_ms=1,
        event_deltas_us=[1000] * 126 + [80000],
        last_ms=286,
        e2e_ms=290,
        text_events=128,
    )


class Interference(unittest.TestCase):
    def test_long_pause_despite_fast_average(self):
        rows = [stream(0), stream(1)]
        audit(rows, False)
        x = summarize(
            [
                dict(
                    mixed=False,
                    budget=256,
                    rows=rows,
                    aligned=True,
                    seconds=0.291,
                    joules=42,
                    preemptions=0,
                )
            ]
        )
        self.assertEqual(x["pause95_ms"], 80)
        self.assertEqual(x["chats_ok"], 0)
        self.assertIsNone(x["doc_e2e95_ms"])

    def test_unmatched_timing_or_volume(self):
        with self.assertRaises(ValueError):
            audit([stream(0), stream(1)], True)
        x = stream(0)
        x["text_events"] -= 1
        with self.assertRaises(ValueError):
            worst_pause(x)
        x = stream(0)
        x["last_ms"] -= 10
        with self.assertRaises(ValueError):
            worst_pause(x)

    def test_nominal_plans(self):
        self.assertEqual(order(0).count(False), ISOLATED)
        self.assertEqual(order(0).count(True), MIXED)
        self.assertNotEqual(order(0), order(1))
