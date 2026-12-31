"""Reconcile trajectory membership, PD decisions, request routes and measured handoffs."""

import math
import re
from collections import Counter, defaultdict

PDT_STAGES = {"pd-train-cycle", "pd-train-static"}
STAGES = ("planned", "written", "sampled", "dispatch", "trained")
PHASES = (8, 16, 8)


def _seconds(d, field):
    ns = int(d[field])
    if ns < 0 or (ns == 0 and field != "drain_ns"):
        raise ValueError(f"invalid {field}")
    return ns / 1e9


def _performance(rows):
    elapsed = sum(r["step_s"] for r in rows)
    return {
        "steps": len(rows),
        "total_s": elapsed,
        "mean_step_s": elapsed / len(rows),
        "trajectories_per_s": 32 * len(rows) / elapsed,
        "tokens_per_s": sum(r["tokens"] for r in rows) / elapsed,
        "response_tokens_per_s": sum(r["response_tokens"] for r in rows) / elapsed,
        "mean_switch_s": sum(r["switch_s"] for r in rows) / len(rows),
        "mean_drain_s": sum(r["drain_s"] for r in rows) / len(rows),
        "mean_to_train_s": sum(r["to_train_s"] for r in rows) / len(rows),
        "mean_to_rollout_s": sum(r["to_rollout_s"] for r in rows) / len(rows),
    }


class RoundReport:
    def __init__(self, stage, steps, issues, *, policy=None):
        if policy is not None and policy not in ("fixed1", "fixed2", "backlog", "predict"):
            raise ValueError("Invalid PDT policy")
        self.policy = policy
        self.mode = stage.removeprefix("pd-train-")
        self.steps = range(1, steps + 1)
        self.issues = issues
        self.events = defaultdict(dict)
        self.routes = defaultdict(Counter)
        self.seen = set()

    def observe(self, line):
        # Ray can interleave actors. Join on step/version and slot, never log order.
        m = re.search(r"UA_QWEN4_TRACE event=(pdt_\w+|pd_pair) (.*)", line)
        if not m:
            return
        event = m[1]
        d = dict(re.findall(r"(\w+)=([\w,.-]+)", m[2]))
        try:
            if event == "pd_pair":
                step = int(d["step"]) + 1
                phase = int(d["phase"])
                if step not in self.steps or phase < 0 or (not self.policy and phase > 2):
                    raise ValueError("unexpected phase or version")
                self.routes[step, phase][int(d["prefill_slot"]), int(d["decode_slot"])] += 1
                return
            if self.policy and event in ("pdt_closed", "pdt_decision"):
                step = int(d["version"]) + 1
                if d["arm"] != self.policy:
                    raise ValueError("unexpected scheduling arm")
                if event == "pdt_closed":
                    name = "closed"
                    value = {k: int(d[k]) for k in ("requests", "trajectories", "tools", "switches", "epoch")}
                    if (value["requests"], value["trajectories"], value["tools"]) != (64, 32, 32):
                        raise ValueError("incomplete two-turn batch")
                else:
                    number = int(d["decision_id"])
                    name = f"decision_{number}"
                    value = {k: int(d[k]) for k in ("phase", "current", "target", "backlog_target")}
                    value.update(reason=d["reason"], forecast_returns=float(d["forecast_returns"]), net_s=float(d["net_s"]))
                    if not math.isfinite(value["net_s"]) or not 0 <= value["forecast_returns"] <= 32:
                        raise ValueError("invalid cost or prediction")
            elif event == "pdt_keys":
                step, name = int(d["step"]), d["stage"]
                value = d["ids"].split(",")
                if name not in STAGES or any(not re.fullmatch("[0-9a-f]{32}", k) for k in value):
                    raise ValueError("invalid trajectory IDs")
            elif event == "pdt_switch":
                step, phase = int(d["version"]) + 1, int(d["phase"])
                expected = ("decode", "prefill", "decode") if self.mode == "cycle" else ("decode",) * 3
                if self.policy and phase > 0:
                    expected = ("decode", "prefill") if phase % 2 else ("prefill", "decode")
                elif phase in (1, 2):
                    expected = expected[phase - 1 : phase + 1]
                else:
                    raise ValueError("invalid switch phase")
                if d["slot"] != "3" or (d["old"], d["new"]) != expected:
                    raise ValueError("wrong role change")
                name = f"switch_{phase}"
                value = {
                    "from": d["old"], "to": d["new"], "drain_s": _seconds(d, "drain_ns"),
                    "switch_s": _seconds(d, "switch_ns"),
                }
            elif event == "pdt_handoff":
                step, name = int(d["step"]), d["direction"]
                if name not in ("to_train", "to_rollout"):
                    raise ValueError("invalid handoff")
                value = _seconds(d, "elapsed_ns")
            elif event in ("pdt_release", "pdt_resume"):
                slot = int(d["slot"])
                if slot not in range(4) or d["role"] != ("prefill" if slot == 0 else "decode"):
                    raise ValueError("unexpected slot or role at handoff")
                step = int(d["version"]) + int(event == "pdt_release")
                name = f"{event}_{slot}"
                value = _seconds(d, "elapsed_ns")
                if event == "pdt_resume" and step == 0:  # initial publication is outside the step
                    return
            else:
                raise ValueError("unknown PDT event")
            if step not in self.steps or name in self.events[step]:
                raise ValueError(f"unexpected or duplicate {name} at step {step}")
            self.events[step][name] = value
        except (KeyError, ValueError) as exc:
            self.issues.append(f"Invalid {event} trace: {exc}")

    def _membership(self, step, data):
        planned = Counter(data.get("planned", []))
        reused = len(self.seen.intersection(planned))
        if len(planned) != 32 or reused:
            self.issues.append(f"Step {step}: missing or reused trajectory IDs")
        self.seen.update(planned)
        result = {}
        for stage in STAGES:
            actual = Counter(data.get(stage, []))
            result[stage] = {
                "rows": sum(actual.values()),
                "unique": len(actual),
                "lost": len(planned.keys() - actual.keys()),
                "duplicates": sum(actual.values()) - len(actual),
                "unexpected": len(actual.keys() - planned.keys()),
            }
            if actual != planned or len(actual) != 32 or sum(actual.values()) != 32:
                self.issues.append(f"Step {step} {stage}: {result[stage]}")
        return {"stages": result, "reused_from_previous_steps": reused}

    def _phases(self, step):
        rows = []
        for phase, count in enumerate(PHASES):
            ps = [0, 3] if self.mode == "cycle" and phase == 1 else [0]
            ds = [i for i in range(4) if i not in ps]
            expected = Counter((ps[(i // len(ds)) % len(ps)], ds[i % len(ds)]) for i in range(count))
            pairs = self.routes[step, phase]
            if expected != pairs:
                self.issues.append(f"Step {step} phase {phase}: unexpected route counts {dict(pairs)}")
            rows.append({f"{p}->{d}": n for (p, d), n in sorted(pairs.items())})
        return rows

    def _policy_round(self, step, data, row, epoch):
        closed = data["closed"]
        phase = 0
        decisions = []
        for i in range(1, 1 + sum(key.startswith("decision_") for key in data)):
            event = data[f"decision_{i}"]
            current, target = event["current"], event["target"]
            if event["phase"] != phase or current != 1 + phase % 2 or target not in (1, 2):
                raise ValueError("decision disagrees with committed layout")
            if event["backlog_target"] not in (1, 2):
                raise ValueError("invalid comparison target")
            if event["reason"] == "train_restore":
                if i != sum(key.startswith("decision_") for key in data) or target != 1:
                    raise ValueError("unexpected restore")
            elif self.policy in ("fixed1", "fixed2") and target != int(self.policy[-1]):
                raise ValueError("fixed policy changed placement")
            decisions.append(event)
            phase += int(current != target)
        if (
            len(decisions) < 64 or phase % 2 or phase != closed["switches"] or closed["epoch"] != epoch + phase
            or phase != sum(key.startswith("switch_") for key in data)
        ):
            raise ValueError("missing decision, switch or layout restoration")
        routes = []
        for i in range(phase + 1):
            pairs = self.routes[step, i]
            ps, ds = ([0, 3], [1, 2]) if i % 2 else ([0], [1, 2, 3])
            expected = Counter((ps[(n // len(ds)) % len(ps)], ds[n % len(ds)]) for n in range(sum(pairs.values())))
            if pairs != expected or (self.policy == "fixed2" and i != 1 and pairs):
                raise ValueError("illegal routing for the active layout")
            routes.append({f"{p}->{d}": n for (p, d), n in sorted(pairs.items())})
        if sum(sum(r.values()) for r in routes) != 64 or any(s == step and i > phase for s, i in self.routes):
            raise ValueError("unexpected number of routed model requests")
        changes = [e for e in decisions if e["target"] != e["current"]]
        row.update(
            routes=routes, closed=closed, decisions=decisions,
            forecast_switches=sum(
                e["forecast_returns"] > 0 and e["target"] != e["backlog_target"] for e in changes
            ),
        )
        return [data[f"switch_{i}"] for i in range(1, phase + 1)]

    def finish(self, metrics):
        rows = []
        epoch = 0
        for step in self.steps:
            data = self.events[step]
            row = {"step": step, "membership": self._membership(step, data)}
            rows.append(row)
            try:
                fields = metrics[step]
                if self.policy:
                    switches = self._policy_round(step, data, row, epoch)
                    epoch += len(switches)
                else:
                    row["routes"] = self._phases(step)
                    switches = [data["switch_1"], data["switch_2"]]
                row.update(
                    transitions=switches,
                    switch_s=sum(x["switch_s"] for x in switches),
                    drain_s=sum(x["drain_s"] for x in switches),
                    to_train_s=data["to_train"],
                    to_rollout_s=data["to_rollout"],
                    release_slot_s=[data[f"pdt_release_{i}"] for i in range(4)],
                    resume_slot_s=[data[f"pdt_resume_{i}"] for i in range(4)],
                    step_s=fields["timing_s/step"],
                    actor_s=fields["timing_s/update_actor"],
                    tokens=fields["perf/total_num_tokens"],
                    response_tokens=round(fields["response_length/mean"] * 32),
                )
                overlap = row["switch_s"] + row["drain_s"] + row["to_train_s"] + row["to_rollout_s"] + row["actor_s"]
                if not math.isfinite(overlap) or overlap > row["step_s"] + 0.01 or row["response_tokens"] > row["tokens"]:
                    self.issues.append(f"Step {step}: inconsistent timing or token counts")
            except (KeyError, ValueError) as exc:
                self.issues.append(f"Step {step}: missing PDT evidence {exc}")
        result = {"mode": self.mode, "rounds": rows}
        if self.policy:
            result["policy"] = self.policy
        if not self.issues:
            result["all_steps"] = _performance(rows)
            if len(rows) > 1:
                result["after_first_step"] = _performance(rows[1:])
        return result
