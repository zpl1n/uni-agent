"""CPU checks for layer-wise TP reductions and route alignment."""

import pytest
import torch

from examples.qwen4_rl.tp_layer_report import compare

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def _captures(n):
    x = torch.arange(16).view(2, 2, 4)
    ranks = [
        {"00.pre_proj": part, "00.gdn_core": part, "00.ar0.pre": torch.full((2, 1), 1 / n)} for part in x.chunk(n, -1)
    ]
    ranks[0].update({"00.input": x.clone(), "00.ar0.post": torch.ones((2, 1), dtype=torch.bfloat16)})
    return ranks


def test_reconstruct_shards_and_separate_collective_error():
    left, right = _captures(4), _captures(2)
    left[0]["00.ar0.post"][1, 0] = 0.5
    right[0]["00.input"][0, 1, 0] += 2
    result = compare(left, right)
    assert [r["key"] for r in result] == list(left[0])
    assert all(r["bad_rows"] == 0 for r in result[:3])
    assert result[3]["max_abs"] == 2 and result[3]["bad_rows"] == 1 and result[3]["rows"] == 2
    post = result[-1]
    assert post["rel_l2"] == pytest.approx(0.5 / (1.25**0.5))
    assert post["tp4_sum_rel_l2"] == pytest.approx(0.5 / (2**0.5))
    assert post["tp4_bf16_mismatches"] == 1
    assert post["tp2_bf16_mismatches"] == post["tp2_sum_rel_l2"] == 0


def test_route_permutation_and_missing_expert():
    left, right = _captures(4), _captures(2)
    left[0].update({"01.ids": torch.tensor([[7, 2], [4, 5]]), "01.weights": torch.tensor([[0.2, 0.8], [0.25, 0.75]])})
    right[0].update({"01.ids": torch.tensor([[2, 7], [4, 6]]), "01.weights": torch.tensor([[0.8, 0.2], [0.25, 0.75]])})
    ids, weights = compare(left, right)[-2:]
    assert ids["bad_rows"] == weights["bad_rows"] == 1
    assert ids["first_bad_row"] == 1
    assert ids["tp4_ids"] == [4, 5] and ids["tp2_ids"] == [4, 6]
    assert weights["max_abs"] == 0.75


@pytest.mark.parametrize(
    "key,rank,value",
    [
        ("00.input", 0, torch.ones(2, 8)),
        ("00.input", 0, torch.full((2, 2, 4), float("nan"))),
        ("00.gdn_core", 1, None),
        ("00.pre_proj", 1, torch.zeros((2, 2, 1))),
        ("00.ar0.pre", 1, torch.full((2, 1), float("inf"))),
        ("00.ar0.post", 0, torch.zeros(2)),
        ("01.weights", 0, torch.zeros(2)),
    ],
)
def test_invalid_capture(key, rank, value):
    left, right = _captures(4), _captures(2)
    right[rank][key] = value
    with pytest.raises(ValueError):
        compare(left, right)
