"""CPU tests for paired Qwen4 request workloads and timing evidence."""

import json
import math
import random
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

from examples.qwen4_rl import longtail_report as report
from examples.qwen4_rl import longtail_workload as workload


def _fixture():
    requests = workload.build_workload(groups=2, mix=(1, 0, 0), prompt_lengths=(3, 4, 5), budgets=(2, 4, 8))
    results = [
        {
            "request_id": req["request_id"],
            "lane": "regular" if index < 2 else "fast",
            "queued_s": 1,
            "start_s": start,
            "end_s": end,
            "output_ids": [3, 4],
            "output_logprobs": [-1.0, -2.0],
            "policy_version": 0,
            "finish_reason": "length",
        }
        for index, (req, start, end) in enumerate(zip(requests, (1, 2, 3, 4), (2, 4, 5, 9), strict=True))
    ]
    return requests, results


class TestLongTailWorkload(unittest.TestCase):
    def test_seed_group_identity_and_mix(self):
        state = random.getstate()
        requests = workload.build_workload()
        self.assertEqual(requests, workload.build_workload())
        self.assertEqual(random.getstate(), state)
        self.assertNotEqual(requests, workload.build_workload(seed=7))
        self.assertEqual(len({r["request_id"] for r in requests}), 32)
        self.assertEqual(Counter(r["bucket"] for r in requests), {"short": 20, "medium": 8, "long": 4})
        for a, b in zip(requests[::2], requests[1::2], strict=True):
            self.assertEqual((a["session_id"], b["session_id"]), (0, 1))
            self.assertEqual(a["uid"], b["uid"])
            self.assertEqual(a["input_ids"], b["input_ids"])
            self.assertIsNot(a["input_ids"], b["input_ids"])
            self.assertEqual(a["max_new_tokens"], b["max_new_tokens"])

    def test_config_and_validation(self):
        rows = workload.build_workload(7, prompt_lengths=(8, 8, 8), budgets=(1, 4, 32), mix=(0, 0, 1))
        self.assertEqual(len(rows), 14)
        self.assertTrue(all(len(r["input_ids"]) == 8 and r["max_new_tokens"] == 32 for r in rows))
        for kwargs in ({"groups": False}, {"budgets": (0, 1, 2)}, {"mix": (0, 0, 0)}, {"prompt_lengths": (1,)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                workload.build_workload(**kwargs)
        for change in (
            {"request_id": rows[1]["request_id"]},
            {"session_id": 1},
            {"uid": "different"},
            {"input_ids": [True]},
            {"max_new_tokens": 3},
            {"bucket": "missing"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                workload.validate_workload([{**rows[0], **change}, rows[1]])

    def test_cli_default_roundtrip_and_invalid_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, result, dest = (Path(tmp) / name for name in ("requests.jsonl", "outputs.jsonl", "metrics.json"))
            workload.main(["--output", str(path)])
            self.assertEqual(workload.load_workload(path), workload.build_workload())
            with self.assertRaises(FileExistsError):
                workload.main(["--output", str(path)])
            result.write_text("", encoding="utf-8")
            with self.assertRaises(SystemExit) as exc:
                report.main(["--workload", str(path), "--results", str(result), "--output", str(dest)])
            self.assertEqual(exc.exception.code, 1)
            summary = json.loads(dest.read_text(encoding="utf-8"))
            self.assertFalse(summary["valid"])
            self.assertIsNone(summary["output_tokens_per_s"])
            self.assertEqual(len(summary["missing_ids"]), 32)


class TestLongTailMetrics(unittest.TestCase):
    def test_concurrent_wall_goodput_and_tails(self):
        requests, results = _fixture()
        initial = deepcopy(results)
        metrics = report.summarize(requests, results[::-1])
        self.assertEqual(initial, results)
        self.assertTrue(metrics["valid"])
        self.assertEqual(metrics["wall_s"], 8)
        self.assertEqual(metrics["complete_groups"], 2)
        self.assertEqual(metrics["total_tokens"], 20)
        self.assertEqual(metrics["total_tokens_per_s"], 2.5)
        self.assertEqual(metrics["output_tokens_per_s"], 1)
        self.assertEqual(metrics["effective"]["output_tokens_per_s"], 1)
        self.assertEqual(metrics["latency_s"]["p50"], 3.5)
        self.assertEqual(metrics["group_wait_s"]["mean"], 3)
        self.assertAlmostEqual(metrics["tail_wait_s"], 1.2)
        self.assertEqual(metrics["by_lane"]["fast"]["output_tokens_per_s"], 0.5)
        self.assertEqual(metrics["by_bucket"]["short"]["queue_s"]["max"], 3)
        self.assertEqual(metrics["request_output_tokens_per_s"]["max"], 2)
        self.assertIsNone(metrics["ttft_s"])
        results[1]["first_token_s"] = 2.5
        self.assertEqual(report.summarize(requests, results)["ttft_s"]["p95"], 0.5)

    def test_missing_duplicate_unexpected_and_failed_are_distinct(self):
        requests, results = _fixture()
        duplicate = {**results[0], "end_s": 10}
        unknown = {**results[3], "request_id": "unknown"}
        metrics = report.summarize(requests, [results[0], duplicate, *results[2:], unknown])
        self.assertFalse(metrics["valid"])
        self.assertEqual(metrics["missing_ids"], [requests[1]["request_id"]])
        self.assertEqual(metrics["duplicate_ids"], [requests[0]["request_id"]])
        self.assertEqual(metrics["unexpected_ids"], ["unknown"])
        self.assertEqual(metrics["requests"], 2)
        self.assertEqual(metrics["wall_s"], 9)
        self.assertEqual(metrics["complete_groups"], 1)
        self.assertEqual(metrics["incomplete_uids"], [requests[0]["uid"]])
        for change in (
            {"error": "timeout"},
            {"uid": "another"},
            {"session_id": True},
            {"max_new_tokens": 9},
            {"finish_reason": "abort"},
            {"output_ids": [3]},
            {"output_ids": [1, 2, 3], "output_logprobs": None},
            {"output_logprobs": [math.nan, -3]},
        ):
            with self.subTest(change=change):
                metrics = report.summarize(requests, [{**results[0], **change}, *results[1:]])
                self.assertFalse(metrics["valid"])
                self.assertEqual(metrics["failed_ids"], [requests[0]["request_id"]])
                self.assertEqual(metrics["requests"], 3)
                self.assertEqual(metrics["effective"]["requests"], 2)

    def test_invalid_clock_or_policy_version(self):
        requests, results = _fixture()
        for change in (
            {"start_s": 0},
            {"end_s": 1},
            {"end_s": math.inf},
            {"first_token_s": 4},
            {"policy_version": True},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.summarize(requests, [{**results[0], **change}, *results[1:]])
        results[0]["policy_version"] = 1
        metrics = report.summarize(requests, results)
        self.assertFalse(metrics["valid"])
        self.assertTrue(metrics["mixed_versions"])

    def test_compare_admission_settings(self):
        requests, results = _fixture()
        for row in results:
            row.update(ignore_eos=True, concurrency=2)
        baseline = report.summarize(requests, results)
        self.assertTrue(baseline["valid"])
        self.assertTrue(report.compare(baseline, baseline)["same_outputs"])
        for change in ({"concurrency": 3}, {"ignore_eos": False}):
            modified = [{**r, **change} for r in results]
            comparison = report.compare(baseline, report.summarize(requests, modified))
            self.assertFalse(comparison["comparable"])
            self.assertFalse(comparison["same_settings"])
        results[0]["concurrency"] = 1
        metrics = report.summarize(requests, results)
        self.assertTrue(metrics["mixed_settings"])
        self.assertFalse(metrics["valid"])

    def test_logprob_identity_requires_same_tokens_and_complete_scores(self):
        requests, results = _fixture()
        baseline = report.summarize(requests, results)

        def compare():
            return report.compare(baseline, report.summarize(requests, results))

        self.assertTrue(compare()["same_logprobs"])
        results[0]["output_logprobs"][1] -= 0.1
        difference = compare()
        self.assertTrue(difference["same_outputs"])
        self.assertFalse(difference["same_logprobs"])
        self.assertEqual(difference["different_logprob_ids"], [requests[0]["request_id"]])
        results[0]["output_ids"][0] = 9
        self.assertEqual(compare()["different_logprob_ids"], [])
        self.assertIsNone(compare()["same_logprobs"])
        results[0]["output_ids"][0] = 3
        del results[0]["output_logprobs"]
        self.assertEqual(compare()["logprob_compared_requests"], 3)
        self.assertIsNone(compare()["same_logprobs"])

    def test_paired_comparison_separates_speed_and_token_identity(self):
        requests, results = _fixture()
        baseline = report.summarize(requests, results)
        results[3].update(end_s=5, output_ids=[10], output_logprobs=[-1], finish_reason="stop")
        candidate = report.summarize(requests, results)
        diff = report.compare(baseline, candidate)
        self.assertTrue(diff["comparable"])
        self.assertEqual(diff["wall_speedup"], 2)
        self.assertEqual(diff["output_throughput_ratio"], 1.75)
        self.assertFalse(diff["same_outputs"])
        self.assertEqual(diff["different_output_ids"], [requests[3]["request_id"]])
        self.assertEqual(diff["unpaired_ids"], [])
        invalid = report.compare(baseline, report.summarize(requests, results[:3]))
        self.assertFalse(invalid["comparable"])
        self.assertEqual(invalid["different_output_ids"], [])
        self.assertEqual(invalid["unpaired_ids"], [requests[3]["request_id"]])
        self.assertEqual(invalid["candidate_issues"], {"missing_ids": [requests[3]["request_id"]]})
        duplicate = report.summarize(requests, [*results, results[3]])
        invalid = report.compare(duplicate, baseline)
        self.assertEqual(invalid["baseline_issues"], {"duplicate_ids": [requests[3]["request_id"]]})
        self.assertIsNone(invalid["wall_speedup"])
        for row in results:
            row["policy_version"] = "other"
        self.assertFalse(report.compare(baseline, report.summarize(requests, results))["comparable"])
        for row in requests:
            row["max_new_tokens"] = 3
        changed = [dict(r, policy_version=0, finish_reason="stop") for r in results]
        self.assertFalse(report.compare(baseline, report.summarize(requests, changed))["comparable"])


if __name__ == "__main__":
    unittest.main()
