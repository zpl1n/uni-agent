"""Check the paired /generate wire format without inference hardware."""

import base64
import threading
from types import SimpleNamespace

import pytest

from examples.qwen4_rl import probe_pd

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def run_probe(monkeypatch, *, tokens=3, defect=None):
    pair = threading.Barrier(2, timeout=3)
    requests = {}
    rows = [bytes([i]) * 8 for i in range(2 + tokens - 1)]
    pairs = [[-0.3, 42 + i, None] for i in range(tokens)]

    def generate(role, payload, timeout):
        requests[role] = payload
        if role != "ref":
            pair.wait()
        part = {"p": rows[:2], "d": rows[2:], "ref": rows}[role]
        lp = pairs[:1] if role == "p" else pairs
        if role == "p" and defect == "missing":
            part = []
        if role == "d" and defect == "duplicate":
            part = rows
        if role == "d" and defect == "truncated":
            lp = pairs[1:]
        if role == "p" and defect == "handoff":
            lp = [[-0.4, 42, None]]
        return {
            "meta_info": {
                "finish_reason": {"type": "length"},
                "output_token_logprobs": lp,
                "routed_experts": base64.b64encode(b"".join(part)).decode(),
            }
        }

    monkeypatch.setattr(probe_pd, "generate", generate)
    args = SimpleNamespace(
        prefill="p", decode="d", bootstrap_host="host", bootstrap_port=8000, tokens=tokens, timeout=5, reference="ref"
    )
    result = probe_pd.probe(args, [100, 101], {"num_hidden_layers": 2, "num_experts_per_tok": 1})
    assert requests["p"]["bootstrap_room"] == requests["d"]["bootstrap_room"]
    assert requests["d"]["routed_experts_start_len"] == 2
    assert "bootstrap_room" not in requests["ref"]
    return result


@pytest.mark.parametrize("tokens", [1, 3])
def test_paired_requests_match_reference(monkeypatch, tokens):
    result = run_probe(monkeypatch, tokens=tokens)
    assert result["routes_equal"] and result["handoff_compared"]
    assert result["max_logprob_diff"] == 0
    assert result["decode_route_rows"] == tokens - 1


@pytest.mark.parametrize("defect", ["missing", "duplicate", "truncated", "handoff"])
def test_incomplete_transfer_is_rejected(monkeypatch, defect):
    with pytest.raises(ValueError):
        run_probe(monkeypatch, defect=defect)
