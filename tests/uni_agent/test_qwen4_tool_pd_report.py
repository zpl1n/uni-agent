"""CPU checks for paired, complete-group PD comparisons."""

import json
import unittest
from copy import deepcopy

from examples.qwen4_rl.longtail_workload import digest
from examples.qwen4_rl.tool_pd_report import summarize


def _fixture(backend="live"):
    workload = [
        dict(
            uid=uid,
            session_id=sid,
            request_id=f"{uid}-{sid}",
            input_ids=[10, 11 if uid == "a" else 12],
            turns=[
                dict(budget=2, tool="search", delay_s=0.1, result_tokens=8),
                dict(budget=sid + 1, tool=None, delay_s=0, result_tokens=0),
            ],
        )
        for uid in ("a", "b")
        for sid in (0, 1)
    ]
    trajectories = []
    for row in workload:
        rid = row["request_id"]
        trajectories.append(
            dict(
                uid=row["uid"],
                request_id=rid,
                session_id=row["session_id"],
                version="v1",
                turns=[
                    dict(
                        output_sha256=digest([rid, i]),
                        routes_sha256=digest([rid, i, "R3"]),
                        logprobs=[-2.0] * turn["budget"],
                        version="v1",
                    )
                    for i, turn in enumerate(row["turns"])
                ],
            )
        )
    runs = []
    for arm, times in (
        ("fixed_1p2d", (5, 15, 10)),
        ("fixed_2p1d", (18, 8, 8)),
        ("backlog", (8, 18, 9)),
        ("predict", (8, 8, 8)),
    ):
        dynamic = arm in ("backlog", "predict")
        for repeat, wall in enumerate(times):
            runs.append(
                dict(
                    arm=arm,
                    repeat=repeat,
                    workload_sha256=digest(workload),
                    backend=backend,
                    version="v1",
                    wall_s=wall,
                    drain_s=0.5 if dynamic else 0,
                    switch_s=1.5 if dynamic else 0,
                    switches=int(dynamic),
                    trajectories=deepcopy(trajectories),
                )
            )
    return workload, runs


def _batched():
    workload, runs = _fixture()
    for run in runs:
        arm = run["arm"]
        dynamic = arm in ("backlog", "predict")
        initial = 2 if arm == "fixed_2p1d" else 1
        first = 2 if dynamic else initial
        second = 1 if arm == "backlog" else first
        run.update(batches=[], changes=[], switches=2 if dynamic else 0, switch_s=0.5 if dynamic else 0)
        for index, (start, end, inherited, used) in enumerate(
            [(0, 2, initial, first), (2, run["wall_s"] - 0.25, first, second)]
        ):
            rows = run["trajectories"][index * 2 : index * 2 + 2]
            run["batches"].append(
                dict(
                    index=index,
                    request_ids=[r["request_id"] for r in rows],
                    start_s=start,
                    end_s=end,
                    start_prefills=inherited,
                    first_prefills=used,
                    end_prefills=used,
                )
            )
            for row in rows:
                for i, turn in enumerate(row["turns"]):
                    t = start + 0.5 * (i + 1)
                    turn.update(submitted_s=t, generated_s=t + 0.25)
                row["finished_s"] = start + 1.25
            if dynamic:
                restore = arm == "predict" and index == 1
                run["changes"].append(
                    dict(
                        batch_index=index,
                        at_s=end if restore else start,
                        elapsed_s=0.25,
                        old=inherited,
                        new=3 - inherited,
                        reason="restore" if restore else "pressure",
                        forecast_changed=arm == "predict" and not restore and run["repeat"] != 0,
                    )
                )
    return workload, runs


class TestToolPdReport(unittest.TestCase):
    def test_inherited_layout_requires_actual_first_dispatch_for_reuse(self):
        workload, runs = _batched()
        for run in runs:
            run["decisions"] = [{"decision": {"target": 2, "backlog_target": 1}}]
        result = summarize(workload, runs)
        self.assertEqual(result["forecast_changed_repeats"], 2)
        self.assertEqual(result["carried_boundaries"], dict(fixed_1p2d=0, fixed_2p1d=0, backlog=3, predict=3))
        self.assertEqual(result["reused_boundaries"], dict(fixed_1p2d=0, fixed_2p1d=0, backlog=0, predict=3))
        self.assertAlmostEqual(result["tool_floor_s"], 0.2)
        self.assertEqual(result["arms"]["predict"]["trajectories"], 12)

    def test_batches_must_match_across_arms_and_cannot_split_a_group(self):
        workload, runs = _batched()
        a, b = runs[0]["batches"]
        runs[0]["batches"] = [dict(a, request_ids=a["request_ids"] + b["request_ids"], end_s=b["end_s"])]
        with self.assertRaisesRegex(ValueError, "partition"):
            summarize(workload, runs)
        runs[0]["batches"] = [a, b]
        b["request_ids"].insert(0, a["request_ids"].pop())
        with self.assertRaisesRegex(ValueError, "complete groups"):
            summarize(workload, runs)
        del runs[0]["batches"]
        with self.assertRaisesRegex(ValueError, "Mixed"):
            summarize(workload, runs)

    def test_inconsistent_batch_evidence_is_rejected(self):
        for field, patch in (
            ("run", dict(switches=1)),
            ("run", dict(switch_s=0.25)),
            ("run", dict(changes=[], switches=0, switch_s=0)),
            ("batch", dict(index=True)),
            ("batch", dict(start_s=2.1)),
            ("batch", dict(end_s=8.1)),
            ("batch", dict(request_ids=["b-1", "b-0"])),
            ("batch", dict(start_prefills=1)),
            ("batch", dict(first_prefills=1)),
            ("batch", dict(end_prefills=1)),
            ("pressure", dict(at_s=0.6)),
            ("pressure", dict(old=2)),
            ("pressure", dict(new=1)),
            ("pressure", dict(forecast_changed=1)),
            ("pressure", dict(batch_index=1)),
            ("restore", dict(forecast_changed=True)),
            ("restore", dict(at_s=7.7)),
            ("restore", dict(at_s=7.8)),
            ("restore", dict(reason="pressure")),
            ("trajectory", dict(finished_s=3.1)),
            ("trajectory", dict(finished_s=7.9)),
            ("turn", dict(submitted_s=2.8)),
            ("turn", dict(generated_s=2.9)),
            ("turn", dict(submitted_s=float("nan"))),
        ):
            with self.subTest(field=field, patch=patch), self.assertRaises(ValueError):
                workload, runs = _batched()
                run = runs[-1]
                trajectory = run["trajectories"][-1]
                objects = dict(
                    run=run,
                    batch=run["batches"][-1],
                    pressure=run["changes"][0],
                    restore=run["changes"][1],
                    trajectory=trajectory,
                    turn=trajectory["turns"][-1],
                )
                objects[field].update(patch)
                summarize(workload, runs)

    def test_whole_run_baseline_and_complete_trajectory_rate(self):
        workload, runs = _fixture()
        runs[1]["trajectories"].reverse()
        report = summarize(workload, runs[::-1], min_gain=0.25)
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["success"])
        self.assertEqual(report["status"], "success")
        self.assertEqual(report["best_fixed"], "fixed_1p2d")
        self.assertEqual(report["repeats"], 3)
        pred = report["arms"]["predict"]
        self.assertEqual((pred["complete_groups"], pred["trajectories"]), (6, 12))
        self.assertEqual((pred["wall_s"], pred["switches"], pred["switch_s"], pred["drain_s"]), (24, 3, 4.5, 1.5))
        self.assertEqual(pred["trajectories_per_s"], 12 / 24)
        fixed = report["comparisons"]["vs_fixed"]
        self.assertEqual(fixed["paired_gains"], [-3 / 8, 7 / 8, 2 / 8])
        self.assertEqual(fixed["gain"], 0.25)
        self.assertEqual((fixed["wins"], fixed["ties"], fixed["losses"]), (2, 0, 1))
        backlog = report["comparisons"]["vs_backlog"]
        self.assertAlmostEqual(backlog["gain"], 11 / 24)
        self.assertEqual((backlog["wins"], backlog["ties"], backlog["losses"]), (2, 1, 0))
        self.assertFalse(summarize(workload, runs, min_gain=0.26)["success"])

    def test_simulated_or_too_few_repeats_never_claim_live_gains(self):
        workload, runs = _fixture("sim")
        sim = summarize(workload, runs)
        self.assertFalse(sim["success"])
        self.assertEqual(sim["status"], "simulation")
        workload, runs = _fixture()
        live = summarize(workload, [r for r in runs if r["repeat"] < 2])
        self.assertFalse(live["success"])
        self.assertFalse(live["sufficient_samples"])
        self.assertEqual(live["status"], "insufficient_samples")

    def test_no_gain_or_one_outlier_win_fails(self):
        for times in ((8, 8, 8), (7, 7, 7), (7, 7, 60)):
            with self.subTest(times=times):
                workload, runs = _fixture()
                for run in runs:
                    if run["arm"] == "backlog":
                        run["wall_s"] = times[run["repeat"]]
                report = summarize(workload, runs)
                self.assertFalse(report["success"])
                self.assertEqual(report["status"], "target_not_met")
                self.assertFalse(report["comparisons"]["vs_backlog"]["meets_target"])

    def test_serial_tool_delays_include_final_submit_but_overlap_across_sessions(self):
        workload, runs = _fixture()
        for row in workload:
            row["turns"][0]["delay_s"] = 2
            row["turns"][1]["delay_s"] = 3
        for run in runs:
            run["workload_sha256"] = digest(workload)
        runs[0]["wall_s"] = 5 - 5e-9
        self.assertEqual(summarize(workload, runs)["tool_floor_s"], 5)
        runs[0]["wall_s"] = 5 - 2e-8
        with self.assertRaisesRegex(ValueError, "timings"):
            summarize(workload, runs)

    def test_logprob_range_includes_all_observations(self):
        workload, runs = _fixture()
        runs[1]["trajectories"][0]["turns"][0]["logprobs"][1] += 1e-4
        self.assertAlmostEqual(summarize(workload, runs)["max_abs_logprob_diff"], 1e-4)
        runs[-1]["trajectories"][0]["turns"][0]["logprobs"][1] -= 1e-5
        with self.assertRaisesRegex(ValueError, "Logprob"):
            summarize(workload, runs)

    def test_missing_duplicate_or_gapped_arms_are_not_dropped(self):
        workload, runs = _fixture()
        for rows in ([], runs[:-1], runs + [runs[0]], [r for r in runs if r["repeat"] != 1]):
            with self.subTest(length=len(rows)), self.assertRaises(ValueError):
                summarize(workload, rows)

    def test_one_bad_observation_invalidates_the_experiment(self):
        for location, patch in (
            ("run", dict(arm="oracle")),
            ("run", dict(repeat=True)),
            ("run", dict(backend="sim")),
            ("run", dict(workload_sha256=digest([]))),
            ("run", dict(version="v2")),
            ("run", dict(wall_s=0)),
            ("run", dict(drain_s=-0.1)),
            ("run", dict(switch_s=float("nan"))),
            ("run", dict(switches=False)),
            ("run", dict(switch_s=7, drain_s=2)),
            ("trajectory", dict(uid="b")),
            ("trajectory", dict(request_id="a-1")),
            ("trajectory", dict(session_id=False)),
            ("trajectory", dict(version="v2")),
            ("trajectory", dict(finished=False)),
            ("trajectory", dict(turns=[])),
            ("turn", dict(error="tool failed")),
            ("turn", dict(version="v2")),
            ("turn", dict(output_sha256=digest([0]))),
            ("turn", dict(routes_sha256=digest([0]))),
            ("turn", dict(logprobs=[-1])),
            ("turn", dict(logprobs=[-2, float("inf")])),
        ):
            with self.subTest(location=location, patch=patch), self.assertRaises(ValueError):
                workload, runs = _fixture()
                row = runs[-1]["trajectories"][0]
                {"run": runs[-1], "trajectory": row, "turn": row["turns"][0]}[location].update(patch)
                summarize(workload, runs)

    def test_invalid_workloads_and_thresholds(self):
        workload, runs = _fixture()
        for limit in (-1, False, float("inf")):
            with self.assertRaises(ValueError):
                summarize(workload, runs, min_gain=limit)
        for change in (dict(session_id=1), dict(input_ids=[44]), dict(turns=[])):
            bad = deepcopy(workload)
            bad[0].update(change)
            for run in runs:
                run["workload_sha256"] = digest(bad)
            with self.assertRaises(ValueError):
                summarize(bad, runs)


if __name__ == "__main__":
    unittest.main()
