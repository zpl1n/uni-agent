"""CPU checks for online TP4/TP2 layout replay and paired throughput."""

import json
import unittest

from examples.qwen4_rl.tp_online_report import ARMS, summarize


def _event(tp, *rids, kind="serve", changed=False):
    return dict(
        tp=tp,
        kind=kind,
        wall_s=0.25,
        rids=list(rids),
        inputs=["a" * 64 for _ in rids],
        tokens=[[1, int(rid[-1])] for rid in rids],
        intervention=changed,
    )


def _runs(rounds=4):
    runs = []
    for i in range(rounds):
        for arm, wall in zip(ARMS, (8, 6, 7, 5), strict=True):
            tp = 2 if arm == "fixed2" else 4
            events = [_event(tp, "a.0")]
            if arm == "predict":
                events.extend(
                    [
                        _event(2, kind="switch", changed=True),
                        _event(2, "b.0", "a.1"),
                        _event(4, kind="restore"),
                    ]
                )
            else:
                events.extend([_event(tp, "a.1"), _event(tp, "b.0")])
            runs.append(
                dict(
                    arm=arm,
                    round=i,
                    wall_s=wall,
                    events=events,
                    trajectories=[dict(uid="a", turns=2), dict(uid="b", turns=1)],
                )
            )
    return runs


def _with_control(times=(6, 6, 6, 6)):
    runs = _runs(len(times))
    for i, wall in enumerate(times):
        first = dict(_event(2, "a.0"), pairing=dict(wait_s=0.125))
        pair = dict(_event(2, "b.0", "a.1", changed=True), pairing=dict(wait_s=0.25))
        runs.append(
            dict(
                arm="fixed2_pair",
                round=i,
                wall_s=wall,
                events=[first, pair],
                trajectories=[dict(uid="a", turns=2), dict(uid="b", turns=1)],
            )
        )
    return runs


class OnlineReportTest(unittest.TestCase):
    def test_wall_throughput_and_direction_counts(self):
        runs = _runs()
        runs[-1]["wall_s"] = 7
        runs[-1]["trajectories"].reverse()
        report = summarize(runs[::-1], 4)
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["success"])
        self.assertEqual(report["best_fixed"], "fixed2")
        pred = report["arms"]["predict"]
        self.assertEqual((pred["trajectories"], pred["wall_s"], pred["trajectories_per_s"]), (8, 22, 8 / 22))
        self.assertEqual((pred["switches"], pred["switch_s"], pred["restores"], pred["restore_s"]), (4, 1, 4, 1))
        self.assertEqual((pred["tp4_to_tp2"], pred["tp2_to_tp4"], pred["intervention_rounds"]), (4, 4, 4))
        pair = report["comparisons"]["vs_fixed2"]
        self.assertEqual(pair["gain"], 2 / 22)
        self.assertEqual((pair["wins"], pair["ties"], pair["losses"]), (3, 0, 1))
        self.assertEqual((pred["forecast_layout_changes"], pred["paired_after_wait"], pred["waits"]), (4, 0, 0))
        self.assertNotIn("vs_fixed2_pair", report["comparisons"])

    def test_optional_paired_control_is_an_independent_comparison(self):
        for times, beats in (
            ((6, 6, 6, 4), True),
            ((9, 9, 4, 4), False),
            ((4, 4, 4, 4), False),
            ((5, 5, 5, 5), False),
        ):
            with self.subTest(times=times):
                report = summarize(_with_control(times), 4, paired_control=True)
                self.assertTrue(report["success"])
                self.assertEqual(report["best_fixed"], "fixed2")
                self.assertEqual(report["beats_paired_fixed"], beats)
                pair = report["comparisons"]["vs_fixed2_pair"]
                self.assertEqual(pair["meets_target"], beats)
                self.assertEqual(pair["gain"], (sum(times) - 20) / 20)
                fixed = report["arms"]["fixed2_pair"]
                self.assertEqual((fixed["waits"], fixed["wait_s"], fixed["paired_after_wait"]), (8, 1.5, 4))
                self.assertEqual((fixed["interventions"], fixed["forecast_layout_changes"]), (4, 0))

    def test_paired_control_requires_complete_and_consistent_samples(self):
        one = summarize(_with_control((7,)), 1, paired_control=True)
        self.assertFalse(one["beats_paired_fixed"])
        runs = _with_control()
        runs[-1]["events"][-1]["tokens"][0][0] += 1
        report = summarize(runs, 4, paired_control=True)
        self.assertEqual(report["status"], "inconsistent")
        self.assertFalse(report["beats_paired_fixed"])
        with self.assertRaises(ValueError):
            summarize(_runs(), 4, paired_control=True)
        with self.assertRaises(ValueError):
            summarize(_with_control(), 4)

    def test_paired_control_rejects_layout_changes_and_invalid_waits(self):
        for wait in (-1, True, float("inf"), 6):
            with self.subTest(wait=wait), self.assertRaises(ValueError):
                runs = _with_control()
                runs[-1]["events"][0]["pairing"]["wait_s"] = wait
                summarize(runs, 4, paired_control=True)
        runs = _with_control()
        runs[-1]["events"].extend([_event(4, kind="switch"), _event(2, kind="restore")])
        with self.assertRaisesRegex(ValueError, "Invalid layout"):
            summarize(runs, 4, paired_control=True)

    def test_gains_alone_are_insufficient(self):
        for n in (1, 3, 5):
            self.assertEqual(summarize(_runs(n), n)["status"], "insufficient_samples")
        for mode in ("no_majority", "few_interventions", "no_switch", "only_tp2", "loss"):
            runs = _runs()
            for i, run in enumerate(r for r in runs if r["arm"] == "predict"):
                if mode == "no_majority":
                    run["wall_s"] = (1, 1, 6, 6)[i]
                if mode == "few_interventions":
                    run["events"][1]["intervention"] = i < 2
                if mode == "no_switch":
                    run["events"] = [_event(4, "a.0", changed=True), _event(4, "b.0"), _event(4, "a.1")]
                if mode == "only_tp2":
                    run["events"][0:2] = [run["events"][1], _event(2, "a.0")]
                if mode == "loss":
                    run["wall_s"] = 6
            with self.subTest(mode=mode):
                self.assertEqual(summarize(runs, 4)["status"], "target_not_met")

    def test_token_divergence_retains_diagnostic_throughput(self):
        runs = _runs()
        runs[1]["events"][0]["tokens"] = [[1, 2]]
        runs[1]["events"][1]["inputs"] = ["b" * 64]
        report = summarize(runs[::-1], 4)
        self.assertFalse(report["consistent"])
        self.assertFalse(report["success"])
        self.assertEqual(report["status"], "inconsistent")
        self.assertEqual(report["arms"]["fixed2"]["trajectories_per_s"], 8 / 24)
        self.assertFalse(report["comparisons"]["vs_fixed2"]["meets_target"])
        first, second = report["mismatches"]
        self.assertEqual((first["arm"], first["rid"], first["actual_tokens"]), ("fixed2", "a.0", [1, 2]))
        self.assertEqual((second["rid"], second["input_changed"], second["output_changed"]), ("a.1", True, False))

    def test_reject_incomplete_runs(self):
        runs = _runs()
        for subset in (runs[1:], runs + [runs[0]], [runs[0], *runs[:-1]]):
            with self.assertRaises(ValueError):
                summarize(subset, 4)

    def test_reject_invalid_evidence(self):
        for index, patch in (
            (None, dict(round=True)),
            (None, dict(wall_s=0.9)),
            (None, dict(trajectories=[dict(uid="a", turns=2)])),
            (None, dict(trajectories=[dict(uid="a", turns=2)] * 2)),
            (0, dict(wall_s=float("nan"))),
            (0, dict(inputs=["A" * 64])),
            (0, dict(inputs=["b" * 64])),
            (0, dict(tokens=[[True, 0]])),
            (0, dict(rids=["a.1"])),
            (0, dict(intervention=1)),
            (0, _event(4, "a.0", "b.0")),
            (1, dict(tp=4)),
            (1, dict(kind="restore")),
            (1, dict(inputs=["a" * 64])),
            (2, dict(tp=4)),
            (2, dict(rids=["a.0", "a.1"])),
            (2, dict(tokens=[])),
            (2, _event(2, "a.1")),
            (3, dict(intervention=True)),
        ):
            with self.subTest(index=index, patch=patch), self.assertRaises(ValueError):
                runs = _runs()
                run = runs[-1]
                (run if index is None else run["events"][index]).update(patch)
                summarize(runs, 4)

    def test_reject_same_session_in_parallel_or_missing_restore(self):
        runs = _runs()
        runs[-1]["events"].pop()
        with self.assertRaises(ValueError):
            summarize(runs, 4)
        runs[1]["events"] = [_event(2, "a.0", "a.1"), _event(2, "b.0")]
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            summarize(runs[:4], 1)


if __name__ == "__main__":
    unittest.main()
