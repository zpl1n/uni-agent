"""Compare one TP4 and TP2 forward step on CPU, in TP4 capture order."""

import re

import torch

_REDUCE = re.compile(r"(?:^|\.)ar\d+\.(pre|post)$")


def _tensor(ranks, key, *, sharded=False):
    values = []
    for rank in ranks if sharded else ranks[:1]:
        x = rank.get(key)
        if not isinstance(x, torch.Tensor) or not x.ndim or not x.numel() or x.is_complex():
            raise ValueError(f"Missing or invalid capture for {key}")
        x = x.detach().cpu()
        if not torch.isfinite(x).all():
            raise ValueError(f"Nonfinite capture for {key}")
        if values and values[0].shape != x.shape:
            raise ValueError(f"Inconsistent rank shapes for {key}")
        values.append(x)
    if sharded and key.endswith(".pre"):
        total = torch.stack([v.float() for v in values]).sum(0)
        if not torch.isfinite(total).all():
            raise ValueError(f"FP32 sum overflow for {key}")
        return total
    if sharded and values[0].ndim < 2:
        raise ValueError(f"Missing shard dimension for {key}")
    return torch.cat(values, dim=-1) if sharded else values[0]


def _relative(a, b):
    # A zero reference has no relative error scale. Keep the result finite for JSON.
    scale = torch.linalg.vector_norm(a).item()
    return torch.linalg.vector_norm(a - b).item() / max(scale, 1e-30)


def _aligned(left, right, key, a, b):
    # Index both sparse top-k vectors by the union of selected expert IDs.
    # A missing expert has zero weight, even when two selected weights tie.
    ids = key.removesuffix(".weights") + ".ids"
    x, y = (_tensor(r, ids) for r in (left, right))
    if x.shape != a.shape or y.shape != b.shape:
        raise ValueError(f"Route/weight shape mismatch for {key}")
    experts, cols = torch.unique(torch.stack((x, y)), return_inverse=True)
    return tuple(
        v.new_zeros((len(v), len(experts))).scatter_add_(1, c.reshape(len(v), -1), v.reshape(len(v), -1))
        for v, c in zip((a, b), cols, strict=True)
    )


def compare(left, right):
    """Report row-wise differences, taking TP4 as the relative-error reference."""
    if len(left) != 4 or len(right) != 2 or not left[0] or left[0].keys() != right[0].keys():
        raise ValueError("Expected matching TP4 and TP2 step captures")
    result = []
    for key in left[0]:
        reduce = _REDUCE.search(key)
        summed = bool(reduce and reduce[1] == "pre")
        sharded = summed or key.endswith((".pre_proj", ".gdn_core"))
        a, b = (_tensor(r, key, sharded=sharded) for r in (left, right))
        if a.shape != b.shape:
            raise ValueError(f"Cross-TP shape mismatch for {key}")
        row = dict(key=key, rows=len(a))
        if reduce and reduce[1] == "post":
            pre = key.removesuffix(".post") + ".pre"
            for tp, ranks, observed in ((4, left, a), (2, right, b)):
                ref = _tensor(ranks, pre, sharded=True)
                if ref.shape != observed.shape:
                    raise ValueError(f"Collective shape mismatch for {key}")
                row[f"tp{tp}_sum_rel_l2"] = _relative(ref.double(), observed.double())
                row[f"tp{tp}_bf16_mismatches"] = int((ref.bfloat16() != observed).sum())
        if key.endswith(".ids"):
            if any(not torch.equal(x, x.long()) for x in (a, b)):
                raise ValueError(f"Invalid expert index for {key}")
            x, y = a.reshape(len(a), -1), b.reshape(len(b), -1)
            a, b = x.sort(1).values, y.sort(1).values
            bad = (a != b).any(1).nonzero()
            i = int(bad[0, 0]) if len(bad) else None
            row.update(
                first_bad_row=i,
                tp4_ids=x[i].long().tolist() if i is not None else None,
                tp2_ids=y[i].long().tolist() if i is not None else None,
            )
        a, b = a.double(), b.double()
        if key.endswith(".weights"):
            a, b = _aligned(left, right, key, a, b)
        row.update(
            rel_l2=_relative(a, b),
            max_abs=(a - b).abs().max().item(),
            bad_rows=int((a != b).reshape(len(a), -1).any(1).sum()),
        )
        result.append(row)
    return result
