"""CPU checks for multi-layout checkpoint replay."""

import pytest

from examples.qwen4_rl import tp_online_reference as ref

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def test_independent_replica_and_cross_tp_verdicts():
    a, b = [1] * 4, [2] * 4
    cases = {"key": dict(name="peer", ids=[1], observations=[(2, a, "serve"), (4, b, "serve"), (2, b, "diagnose")])}
    results = {name: {"key": dict(tokens=b if name == "tp4" else a)} for name in ref.LAYOUT}
    verdict = ref.compare(cases, results)
    assert verdict["requests"] == {2: 1, 4: 1}
    assert verdict["same_tp_mismatches"] == {2: 0, 4: 0}
    assert verdict["native_divergences"] == 1
    cases["key"]["observations"].append((2, b, "serve"))
    assert ref.compare(cases, results)["same_tp_mismatches"] == {2: 1, 4: 0}
    results["tp2_b"]["key"]["tokens"] = b
    with pytest.raises(ValueError, match="replicas disagree"):
        ref.compare(cases, results)
    del results["tp2_b"]
    with pytest.raises(ValueError, match="Incomplete"):
        ref.compare(cases, results)


def test_real_continuations_are_reconstructed(monkeypatch):
    ids, peer = [21], [33]
    tokens = [16, 18, 23, 24]
    monkeypatch.setattr(ref.tp_online_report, "summarize", lambda *args, **kwargs: {"status": "inconsistent"})
    summary = dict(
        rounds=1,
        paired_control=True,
        status="inconsistent",
        budget=4,
        prompt_audit={tp: {k: tokens for k in ("first", "peer", "newline")} for tp in ("tp2", "tp4")},
    )
    events = [
        dict(tp=tp, rids=[f"g1s1.{i}"], inputs=[ref.tp_online_queue.fingerprint(prompt)], tokens=[tokens])
        for i, (tp, prompt) in enumerate(((4, peer), (2, peer + tokens + ids)))
    ]
    cases = ref.prompts(ids, peer, [dict(events=events)], summary)
    assert len(cases) == 4
    assert list(cases.values())[-1]["ids"] == peer + tokens + ids
    events[-1]["inputs"] = ["wrong"]
    with pytest.raises(ValueError, match="input mismatch"):
        ref.prompts(ids, peer, [dict(events=events)], summary)
