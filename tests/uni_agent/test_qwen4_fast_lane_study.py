"""CPU checks for the dual-service replay preflight and measurement plan."""

import json

import pytest

from examples.qwen4_rl import fast_lane_study as study

pytestmark = [pytest.mark.cpu, pytest.mark.level0]
URLS = {"regular": "http://regular", "fast": "http://fast"}
PROMPT = [{"input_ids": [4, 7], "request_id": "one"}]


@pytest.mark.parametrize("mode", ["ok", "ignored", "leaked", "wrong_version", "wrong_id"])
def test_preflight(monkeypatch, mode):
    calls = []

    def serve(url, payload, timeout):
        calls.append(url)
        assert payload["input_ids"] == [4, 7]
        params = payload["sampling_params"]
        prefix = params.get("custom_params", {}).get("qwen4_replay_prefix", [])
        tokens = [1, 9, 8, 7]
        if mode != "ignored":
            tokens[: len(prefix)] = prefix
        if len(calls) == 3 and mode == "leaked":
            tokens[0] = 2
        return {
            "output_ids": tokens,
            "meta_info": dict(
                id="bad" if mode == "wrong_id" else payload["rid"],
                weight_version="v3" if mode == "wrong_version" else "v2",
                finish_reason={"type": "length"},
                output_token_logprobs=[[-1, i] for i in tokens],
            ),
        }

    monkeypatch.setattr(study.probe_pd, "generate", serve)
    if mode != "ok":
        with pytest.raises(ValueError):
            study.verify_replay(URLS, [4, 7], 5, "v2")
        return
    checks = study.verify_replay(URLS, [4, 7], 5, "v2")
    assert calls == [URLS["regular"]] * 3 + [URLS["fast"]] * 3
    assert checks["fast"]["forced"] == [2, 1]
    assert checks["regular"]["replayed"] == [2, 1, 8, 7]


def test_handoff_plan(monkeypatch, tmp_path):
    seen = set()

    def run(*args, **kwargs):
        assert kwargs["recovery"] == "decode_replay" and kwargs["policy_version"] == "v2"
        unique = (kwargs["direction"], kwargs["split"])
        assert unique not in seen
        seen.add(unique)
        src, dst = kwargs["direction"].split("_to_")
        ok = src == dst
        return dict(
            control=ok,
            success=ok,
            committed=ok,
            version_verified=True,
            tokens_equal=True,
            routes_equal=ok,
            logprobs_within_tolerance=ok,
            routes_sha256=src,
            output_sha256=dst,
        )

    monkeypatch.setattr(study, "verify_replay", lambda *args: {"passed": True})
    monkeypatch.setattr(study.fast_lane_handoff, "run_handoff", run)
    report = study.handoffs(tmp_path, URLS, PROMPT * 2, {}, 8, recovery="decode_replay", policy_version="v2")
    assert len(seen) == 12 and {s for _, s in seen} == {1, 4, 7}
    assert report["control"]["pass"] == 6
    assert report["cross"]["pass"] == 0 and report["cross"]["compared"] == 6
    assert all(row["same_split_routes"] and not row["same_split_output"] for row in report["comparisons"])
    assert json.loads((tmp_path / "handoffs.json").read_text()) == report


@pytest.mark.parametrize("version", ["default", "", None])
def test_requires_version(tmp_path, version):
    with pytest.raises(ValueError, match="explicit policy"):
        study.handoffs(tmp_path, URLS, PROMPT, {}, recovery="decode_replay", policy_version=version)


def test_study_shares_explicit_version(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model_type": "qwen4_moe", "text_config": {}}))
    versions = []

    def mock_handoffs(*args):
        versions.append(args[-1])
        return dict.fromkeys(("control", "cross"), {"cases": 1, "compared": 1})

    def mock_matrix(directory, **kwargs):
        versions.append(kwargs["policy_version"])
        return {"valid": True, "runs": []}

    monkeypatch.setattr(study, "handoffs", mock_handoffs)
    monkeypatch.setattr(study.fast_lane_matrix, "run_matrix", mock_matrix)
    monkeypatch.setattr(
        study.fast_lane_parity,
        "run",
        lambda *args, **kwargs: dict(completed=True, consistent=True, elapsed_s=0.0, errors=[]),
    )
    args = [
        "--regular-url",
        URLS["regular"],
        "--fast-url",
        URLS["fast"],
        "--config",
        str(config),
        "--output",
        str(tmp_path / "study"),
        "--recovery",
        "decode_replay",
    ]
    with pytest.raises(SystemExit):
        study.main(args)
    assert not (tmp_path / "study").exists()
    study.main([*args, "--policy-version", "checkpoint-7"])
    assert versions == ["checkpoint-7", "checkpoint-7"]
