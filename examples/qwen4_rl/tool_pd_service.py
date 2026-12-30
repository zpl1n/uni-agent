"""Run one tool-use benchmark on a private A5 1P2D/2P1D SGLang deployment."""

import hashlib
import ipaddress
import json
import math
import secrets
import socket
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import fast_lane_client, pd_profile, pd_service, probe_pd
else:
    import fast_lane_client
    import pd_profile
    import pd_service
    import probe_pd

MAX_CONCURRENCY = 4
_SLOTS = ("prefill", "decode", "flex")


def _options(args, root):
    host = ipaddress.IPv4Address(getattr(args, "rpc_host", None) or socket.gethostbyname(socket.gethostname()))
    if host.is_multicast or host.is_unspecified or host.is_loopback:
        raise ValueError("Provide the container's non-loopback IPv4 address as rpc_host")
    options = SimpleNamespace(
        model=Path(args.model).resolve(),
        sglang_root=Path(args.sglang_root).resolve(),
        rpc_host=str(host),
        mf_protocol=getattr(args, "mf_protocol", "device_urma"),
        mem_fraction_static=getattr(args, "mem_fraction_static", None),
        base_port=getattr(args, "base_port", 30000),
        bootstrap_port=getattr(args, "bootstrap_port", 8998),
        context_length=getattr(args, "context_length", 8192),
        timeout=getattr(args, "timeout", 300),
        startup_timeout=getattr(args, "startup_timeout", 1800),
        version=str(getattr(args, "policy_version", "0")),
        reference_only=False,
        switch_mode="rebalance",
        profile_switch=True,
        input_ids=root / "warmup.json",
        tokens=[2],
    )
    ports = [options.base_port + i for i in range(4)] + [options.bootstrap_port + i for i in range(3)]
    if len(set(ports)) != len(ports) or any(not 0 < p < 65536 for p in ports):
        raise ValueError("HTTP and bootstrap ports must be valid and disjoint")
    if not options.version.strip() or options.version in ("default", "None"):
        raise ValueError("Expected an explicit policy_version")
    if options.context_length < 3 or not all(0 < x < math.inf for x in (options.timeout, options.startup_timeout)):
        raise ValueError("Invalid context length or timeout")
    if options.mem_fraction_static is not None and not 0 < options.mem_fraction_static < 1:
        raise ValueError("Invalid static memory fraction")
    if options.mf_protocol not in ("device_urma", "device_sdma"):
        raise ValueError("Unsupported MemFabric protocol")
    # Reuse the PD preflight for the model, device namespace and local bind checks.
    options.input_ids.write_text(json.dumps([1] * min(64, options.context_length - 2)), encoding="utf-8")
    return options


@contextmanager
def live_backend(args, directory: Path):
    """Launch only the two fixed roles and the switchable TP2. Never attach to existing workers."""
    directory.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="tool-pd-", dir=directory)).resolve()
    options = _options(args, root)
    ids, text = pd_service.inputs(options)
    services = pd_service.plan(options, root)
    del services["reference"]
    (root / "tent.json").write_text(json.dumps(pd_service.tent_config(options.rpc_host)), encoding="utf-8")
    profiles = root / "switch-profiles"
    profiles.mkdir(mode=0o700)
    for slot, service in services.items():
        service["cmd"].extend(
            [
                "--prefill-max-requests",
                "1",
                "--disable-overlap-schedule",
                "--sampling-defaults",
                "openai",
                "--weight-version",
                options.version,
            ]
        )
        # Keep the admin key out of argv, manifests and user-facing traces.
        env = service["env"]
        env["SGLANG_ADMIN_API_KEY"] = secrets.token_urlsafe(32)
        env["SGLANG_NPU_QSA_BATCH_INVARIANT"] = "1"
        env["SGLANG_DISAGG_STAGING_BUFFER"] = "0"
        if slot == "flex":
            env[pd_service.REUSE_ENV] = "1"
            env["SGLANG_PD_SWITCH_PROFILE_DIR"] = str(profiles)
    with pd_service.running(services, _SLOTS, root, options.startup_timeout) as children:
        # Join all pair workers before closing the pool they use for concurrent Prefill.
        with ThreadPoolExecutor(MAX_CONCURRENCY) as prefills, ThreadPoolExecutor(MAX_CONCURRENCY) as pairs:
            backend = _Backend(options, root, services, children, text, ids, prefills, pairs)
            yield backend
        backend.verify()


class _Backend:
    clock = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)

    def __init__(self, options, root, services, children, text, ids, prefill_pool, pair_pool):
        self.options = options
        self.root = root
        self.services = services
        self.children = children
        self.vocab = text["vocab_size"]
        self.row_bytes = 4 * text["num_hidden_layers"] * text["num_experts_per_tok"]
        self.warmup_ids = ids
        self.prefill_pool = prefill_pool
        self.pair_pool = pair_pool
        self.prefills = 1
        self._lock = threading.Lock()
        self._load = dict.fromkeys(_SLOTS, 0)
        self._last = dict.fromkeys(_SLOTS, 0)
        self._room = secrets.randbits(62)
        self._active = set()
        self._failed = False
        self._switching = False
        self._timings = []

    def _check(self):
        if self._failed:
            raise RuntimeError("A previous PD operation failed")
        if self._switching:
            raise RuntimeError("PD switch in progress")
        pd_service.check_alive(self.children)

    def switch(self, prefills: int):
        if type(prefills) is not int or prefills not in (1, 2):
            raise ValueError("Only 1P2D and 2P1D are supported")
        with self._lock:
            self._check()
            if self._active:
                raise RuntimeError("Drain both sides of every PD request before switching")
            if prefills == self.prefills:
                return
            self._switching = True
        target = "prefill" if prefills == 2 else "decode"
        try:
            pd_service.switch_roles(
                self.children,
                self.services,
                {"flex": target},
                self.root,
                len(self._timings) + 1,
                self.options.timeout,
                timings=self._timings,
            )
            # switch_roles verifies the service identity and mode via /model_info after /health.
            if self.services["flex"]["role"] != target:
                raise RuntimeError("Unexpected role after PD switch")
            self.prefills = prefills
        except Exception:
            self._failed = True
            raise
        finally:
            with self._lock:
                self._switching = False

    def begin_arm(self):
        """Start tie-breaking from the same replica without reusing room IDs."""
        with self._lock:
            self._check()
            if self._active or any(self._load.values()):
                raise RuntimeError("Cannot reset routing with requests in flight")
            self._last = dict.fromkeys(_SLOTS, 0)

    def _choose(self, role):
        slots = [s for s in _SLOTS if self.services[s]["role"] == role]
        return min(slots, key=lambda s: (self._load[s], self._last[s]))

    def submit(self, key: str, ids: list[int], budget: int, prefill_done: threading.Event) -> Future[dict]:
        if not key or type(budget) is not int or prefill_done.is_set():
            raise ValueError("Expected a request key, integer budget and fresh prefill event")
        payload = probe_pd.payload_for(ids, budget)
        if max(ids) >= self.vocab or len(ids) + budget > self.options.context_length:
            raise ValueError("Prompt exceeds the vocabulary or context length")
        with self._lock:
            self._check()
            if key in self._active or len(self._active) >= MAX_CONCURRENCY:
                raise RuntimeError("Duplicate in-flight key or more than four active PD pairs")
            p, d = self._choose("prefill"), self._choose("decode")
            self._room += 1
            payload.update(
                input_ids=list(ids),
                rid=f"tool-{self._room:x}",
                bootstrap_room=self._room,
                bootstrap_host=pd_service.LOOPBACK,
                bootstrap_port=self.services[p]["bootstrap"],
            )
            self._active.add(key)
            for slot in (p, d):
                self._load[slot] += 1
                self._last[slot] = self._room
            task = self.pair_pool.submit(self._run, p, d, payload, budget, prefill_done)
        # Once posted, both HTTP calls must drain. Publish completion only after releasing the slots.
        receipt = Future()
        receipt.set_running_or_notify_cancel()
        task.add_done_callback(lambda done: self._release(done, key, d, receipt))
        return receipt

    def _release(self, task, key, d, receipt):
        error = task.exception()
        with self._lock:
            if error is not None:
                self._failed = True
            self._active.remove(key)
            self._load[d] -= 1
        if error is None:
            receipt.set_result(task.result())
        else:
            receipt.set_exception(error)

    def _prefill(self, p, payload, event):
        try:
            return fast_lane_client._request(self.services[p]["url"], payload, self.options.timeout, self.clock(), {})
        finally:
            with self._lock:
                self._load[p] -= 1
            event.set()

    def _run(self, p, d, payload, budget, event):
        n = len(payload["input_ids"])
        future = self.prefill_pool.submit(self._prefill, p, payload, event)
        try:
            decode = fast_lane_client._request(
                self.services[d]["url"],
                {**payload, "routed_experts_start_len": n},
                self.options.timeout,
                self.clock(),
                {},
            )
        finally:
            # A decode error cannot allow the driver to switch while P is still running.
            prefill = future.result()
        for reply in (prefill, decode):
            meta = reply["meta_info"]
            if str(meta.get("weight_version")) != self.options.version:
                raise ValueError("PD response weight version mismatch")
            for field in ("weight_versions", "prefill_weight_versions"):
                if any(str(span["version"]) != self.options.version for span in meta.get(field) or []):
                    raise ValueError("PD response mixed weight versions")
            if meta.get("prompt_tokens", n) != n or meta.get("finish_reason", {}).get("type") != "length":
                raise ValueError("Incomplete PD response")
        sampled = fast_lane_client._sampled(decode, budget, True, prefill)
        if max(sampled["output_ids"]) >= self.vocab:
            raise ValueError("Generated token outside vocabulary")
        prefix = probe_pd.routes(prefill, n, self.row_bytes, "prefill")
        suffix = probe_pd.routes(decode, budget - 1, self.row_bytes, "decode")
        return dict(
            output_ids=sampled["output_ids"],
            logprobs=sampled["output_logprobs"],
            routes_sha256=hashlib.sha256(prefix + suffix).hexdigest(),
            version=self.options.version,
        )

    def warmup(self):
        """Check each legal edge in both directions and finish at 1P2D."""
        reference = None
        for count in (1, 2, 1):
            self.switch(count)
            for index in range(2):
                reply = self.submit(f"warmup-{index}", self.warmup_ids, 2, threading.Event()).result()
                if reference is None:
                    reference = reply
                if reply != reference:
                    raise ValueError("Warmup outputs, logprobs or expert routes differ across PD pairs")

    def verify(self):
        self._check()
        if self._timings:
            report = pd_profile.summarize(self.root / "switch-profiles", self._timings, tp=2, expect_reuse=True)
            (self.root / "switch-profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            if report["reuse"]["issues"]:
                raise RuntimeError(f"Mooncake registration reuse failed: {report['reuse']['issues']}")
