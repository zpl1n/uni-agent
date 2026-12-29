"""End-to-end CPU checks of logical dispatch and the paired SGLang wire protocol."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from examples.qwen4_rl import fast_lane, fast_lane_client, longtail_report
from examples.qwen4_rl.longtail_workload import build_workload, read_jsonl

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


@pytest.fixture
def service():
    calls, pairs = [], {}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            _, role, action = self.path.split("/")
            assert action == "generate"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                calls.append((role, body))
                if "bootstrap_room" in body:
                    pair = pairs.setdefault(body["bootstrap_room"], threading.Barrier(2, timeout=4))
            if "bootstrap_room" in body:
                pair.wait()  # A sequential P-then-D client cannot complete.
            if role == "unavailable":
                self.send_error(503)
                return
            budget = body["sampling_params"]["max_new_tokens"]
            count = 1 if role in ("p", "wrong_handoff", "stop", "truncated") else budget
            ids = list(range(count))
            if role == "wrong_handoff":
                ids[0] += 1
            probs = [[-0.5, i, None] for i in ids]
            if role == "bad_probs":
                probs[0][0] = None
            meta = dict(
                id=body["rid"] if role != "wrong_id" else "unknown",
                weight_version="stale" if role == "wrong_version" else "default",
                output_token_logprobs=probs,
                completion_tokens=len(ids),
                finish_reason={"type": "stop" if role == "stop" else "length"},
                queue_time=0.002,
                e2e_latency=0.013,
            )
            if role == "bad_ids":
                ids[0] += 1
            encoded = json.dumps(dict(meta_info=meta, output_ids=ids)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", calls
        finally:
            server.shutdown()
            thread.join()


def workload():
    return build_workload(groups=3, mix=(1, 1, 1), budgets=(2, 3, 4))


def test_paired_ab_real_http(service):
    url, calls = service
    rows = workload()
    options = dict(
        regular_urls=[url + "/d0", url + "/d1/generate"],
        prefill_url=url + "/p",
        bootstrap_host="localhost",
        bootstrap_port=32000,
        fast_url=url + "/fast",
        ignore_eos=True,
        concurrency=3,
        timeout=6,
    )
    baseline = fast_lane_client.benchmark(rows, **options)
    assert all(r["lane"] == "regular" for r in baseline)
    assert {role for role, _ in calls} == {"p", "d0", "d1"}
    calls.clear()
    candidate = fast_lane_client.benchmark(rows, mode="rules", **options)
    comparison = longtail_report.compare(
        longtail_report.summarize(rows, baseline), longtail_report.summarize(rows, candidate)
    )
    assert comparison["comparable"] and comparison["same_outputs"]
    assert {r["lane"] for r in candidate} == {"regular", "fast"}
    assert len({r["rid"] for r in baseline + candidate}) == 2 * len(rows)
    rooms = set()
    for source, result in zip(rows, candidate, strict=True):
        assert result["request_id"] == source["request_id"]
        assert result["queued_s"] == 0 <= result["start_s"] < result["end_s"]
        assert "first_token_s" not in result
        stages = result["stages"]
        for stage in stages.values():
            assert result["start_s"] <= stage["start_s"] < stage["end_s"] <= result["end_s"]
            assert stage["server_queue_time_s"] == 0.002
        legs = [(role, body) for role, body in calls if body["rid"] == result["rid"]]
        if result["lane"] == "fast":
            assert len(source["input_ids"]) >= 256
            assert [role for role, _ in legs] == ["fast"]
            assert "bootstrap_room" not in legs[0][1]
        else:
            assert len(legs) == 2 and legs[0][1] == legs[1][1]
            assert {role for role, _ in legs} == {"p", f"d{result['slot']}"}
            assert set(stages) == {"prefill", "decode"}
            assert max(s["start_s"] for s in stages.values()) < min(s["end_s"] for s in stages.values())
            room = legs[0][1]["bootstrap_room"]
            assert room not in rooms and room == result["bootstrap_room"]
            rooms.add(room)
        assert legs[0][1]["sampling_params"] == {
            "temperature": 0,
            "ignore_eos": True,
            "max_new_tokens": source["max_new_tokens"],
        }


def test_work_conserving_limits_and_no_head_of_line_blocking():
    entered = threading.Barrier(2, timeout=3)
    first = []
    fast_done = threading.Event()

    def send(i, event, epoch):
        if i in (0, 2):
            first.append(i)
            entered.wait()
        if i == 0:
            assert fast_done.wait(3)
        elif i == 1:
            fast_done.set()

    result = fast_lane.dispatch(
        [256, 320, 8], send, mode="rules", threshold=256, regular_count=1, concurrency=2, fast_concurrency=1
    )
    assert not any(r.get("error") for r in result)
    assert sorted(first) == [0, 2]
    assert [r["decision"] for r in result] == ["long_prompt", "spillover", "short_prompt"]
    assert result[2]["end_s"] <= result[1]["start_s"] < result[0]["end_s"]


def test_rules_do_not_read_budget_bucket_or_output(service):
    url, _ = service
    rows = build_workload(groups=3, mix=(1, 1, 1), budgets=(1, 2, 24), prompt_lengths=(24, 24, 24))
    for row in rows:
        row["output_ids"] = [0] * 1000
    result = fast_lane_client.benchmark(
        rows, regular_urls=[url + "/mixed"], fast_url=url + "/fast", mode="rules", threshold=25
    )
    assert {r["lane"] for r in result} == {"regular"}
    assert longtail_report.summarize(rows, result)["valid"]


@pytest.mark.parametrize(
    "role", ["wrong_id", "wrong_version", "bad_probs", "bad_ids", "truncated", "stop", "unavailable"]
)
def test_fail_closed_without_replaying(service, role):
    url, calls = service
    rows = workload()[:2]
    events = fast_lane_client.benchmark(rows, regular_urls=[url + "/" + role], ignore_eos=True)
    assert len(calls) == len(events) == 2
    assert all(e["error"] and not e["output_ids"] and e["end_s"] > e["start_s"] for e in events)
    assert not longtail_report.summarize(rows, events)["valid"]


def test_pd_handoff_disagreement(service):
    url, _ = service
    events = fast_lane_client.benchmark(
        workload()[:2],
        regular_urls=[url + "/d"],
        prefill_url=url + "/wrong_handoff",
        bootstrap_host="localhost",
        bootstrap_port=32000,
    )
    assert all("handoff" in event["error"] for event in events)


def test_preflight_rejects_ambiguous_ids_and_services(service):
    url, calls = service
    rows = workload()
    with pytest.raises(ValueError, match="duplicate"):
        fast_lane_client.benchmark([*rows, rows[0]], regular_urls=[url + "/d"])
    with pytest.raises(ValueError, match="Fast"):
        fast_lane_client.benchmark(rows, regular_urls=[url + "/d"], fast_url=url + "/d/generate", mode="rules")
    with pytest.raises(ValueError, match="bootstrap"):
        fast_lane_client.benchmark(rows, regular_urls=[url + "/d"], prefill_url=url + "/p")
    assert calls == []


def test_cli_keeps_failure_events_and_accepts_early_stop(service):
    url, calls = service
    with TemporaryDirectory() as directory:
        path = Path(directory)
        prompts = path / "prompts.jsonl"
        prompts.write_text("".join(json.dumps(row) + "\n" for row in workload()[:2]), encoding="utf-8")
        args = ["--regular-url", url + "/stop", "--workload", str(prompts), "--output"]
        fast_lane_client.main([*args, str(path / "natural.jsonl")])
        assert all(e["finish_reason"] == "stop" for e in read_jsonl(path / "natural.jsonl"))
        with pytest.raises(SystemExit, match="1"):
            fast_lane_client.main([*args, str(path / "exact.jsonl"), "--ignore-eos"])
        assert all(e.get("error") for e in read_jsonl(path / "exact.jsonl"))
        assert len(calls) == 4
