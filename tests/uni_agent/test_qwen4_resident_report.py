"""CPU-only checks of the resident Qwen4 TP round-trip evidence."""

import math
import unittest
from copy import deepcopy

from examples.qwen4_rl.resident_report import verify_resident


def _report(trained=False):
    sessions = {}
    for slot, pid, tp, base in (("tp4", 1, 4, 0), ("tp2_a", 6, 2, 0), ("tp2_b", 9, 2, 2)):
        sessions[slot] = {
            "pid": pid,
            "scheduler_pids": list(range(pid + 1, pid + tp + 1)),
            "tp": tp,
            "base_gpu_id": base,
            "startup_s": 0.5,
            "baseline_ids": [0, 1, 2, tp],
        }

    def op(slot, action, rpc_s):
        session = sessions[slot]
        entry = dict(
            slot=slot, action=action, pid=session["pid"], scheduler_pids=session["scheduler_pids"][:], rpc_s=rpc_s
        )
        if action == "restore":
            entry.update(greedy_ids=[int(trained), 1, 2, session["tp"]], generate_s=0.5)
        return entry

    row = {
        "forward_s": 4.5,
        "reverse_s": 5.5,
        "operations": [
            op("tp4", "export", 1),
            op("tp2_a", "restore", 2),
            op("tp2_b", "restore", 3),
            op("tp2_a", "export", 4),
            op("tp2_b", "export", 2),
            op("tp4", "restore", 1),
        ],
    }
    return {
        "version": "3" if trained else "base",
        "trained_step": 3 if trained else None,
        "sessions": sessions,
        "rounds": [row, deepcopy(row)],
    }


class TestResidentReport(unittest.TestCase):
    def test_baseline_and_trained_round_trips(self):
        for trained in (False, True):
            report = _report(trained)
            original = deepcopy(report)
            self.assertIsNone(verify_resident(report))
            self.assertEqual(report, original)

    def test_version_and_structure(self):
        for fields in (
            {"version": " "},
            {"version": 3},
            {"trained_step": 1},
            {"trained_step": True, "version": "True"},
            {"trained_step": 0, "version": "0"},
            {"sessions": {}},
            {"rounds": []},
            {"rounds": [None]},
            {"rounds": [{"operations": []}]},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                verify_resident({**_report(), **fields})
        report = _report()
        del report["trained_step"]
        with self.assertRaises(ValueError):
            verify_resident(report)

    def test_resident_layout_and_unique_processes(self):
        for key, value in (
            ("pid", 0),
            ("pid", True),
            ("pid", 7),
            ("tp", 2),
            ("base_gpu_id", False),
            ("scheduler_pids", [2, 3]),
            ("scheduler_pids", [2, 3, 4, 4]),
            ("scheduler_pids", [2, 3, 4, 9]),
            ("startup_s", math.inf),
            ("baseline_ids", [True, 1, 2, 4]),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                report = _report(trained=True)
                report["sessions"]["tp4"][key] = value
                verify_resident(report)

    def test_operation_evidence(self):
        for index, key, value in (
            (0, "pid", True),
            (1, "pid", 55),
            (2, "scheduler_pids", [11, 10]),
            (3, "action", "restore"),
            (4, "slot", "tp2_a"),
            (5, "rpc_s", math.nan),
            (0, "rpc_s", False),
            (1, "generate_s", -1),
            (2, "generate_s", 0),
            (1, "greedy_ids", [1, 2]),
            (2, "greedy_ids", [-1, 1, 2, 2]),
            (5, "greedy_ids", [1, 1, 2, 4]),
        ):
            with self.subTest(index=index, key=key, value=value), self.assertRaises(ValueError):
                report = _report()
                report["rounds"][0]["operations"][index][key] = value
                verify_resident(report)

    def test_trained_replica_and_round_consistency(self):
        report = _report(trained=True)
        report["sessions"]["tp2_a"]["baseline_ids"][0] = 99
        with self.assertRaisesRegex(ValueError, "baseline"):
            verify_resident(report)
        for index, round_number in ((1, 0), (5, 1)):
            report = _report(trained=True)
            report["rounds"][round_number]["operations"][index]["greedy_ids"][0] = 99
            with self.assertRaises(ValueError):
                verify_resident(report)

    def test_parallel_timing_bounds(self):
        for field in ("forward_s", "reverse_s"):
            report = _report()
            report["rounds"][0][field] -= 0.001
            self.assertIsNone(verify_resident(report))
            report["rounds"][0][field] -= 0.0001
            with self.assertRaisesRegex(ValueError, field):
                verify_resident(report)
            for value in (0, math.inf, math.nan, 10**500, "1", None):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    report["rounds"][0][field] = value
                    verify_resident(report)
