#!/usr/bin/env python3
"""QDO (Queue-Drain Optimizer) controller — B60 whole-card swap arbiter.

Polls one llama-swap instance, runs the deterministic arbitration policy
(policy.py: minimum residency + drain-gated eviction + fairness + livelock
backoff), and — only when `enforce` is set — drives the documented llama-swap
unload/load API. It NEVER force-kills a child (that is the D-state cause) and
never touches the Kubernetes API. If the controller dies, llama-swap keeps its
own reactive (thrashing-but-alive) behavior, so the failure mode is safe.

Stdlib only (delivered via ConfigMap, run on a pinned python image). The controller reads the llama-swap API.

The controller computes and exports the admission-fence set
(`qdo_fence_desired`). The active `litellm-redis` backend writes/refreshes/
clears `qdo:fence:<model>` keys in the existing litellm-redis instance
(apps/ai/litellm); apps/ai/litellm/files/qdo_fence_admission_hook.py holds a
request bounded instead of admitting it mid-swap. The independent footprint
cache reuses the same Redis connection — see the PN-04 design doc.

The lane envelope publishes configured engine capacity and the last
concurrency observed with work queued. Before that observation, concurrency
uses capacity and is marked unmeasured. The fence uses the existing slots
and queue figures for admission.
"""

from __future__ import annotations

import json
import math
import os
import re
import signal
import socket
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import policy

BASE_URL = os.environ.get(
    "QDO_LLAMASWAP_BASE_URL", "http://llama-swap.ai.svc.cluster.local:80"
)
ENFORCE = os.environ.get("QDO_ENFORCE", "false").lower() == "true"
FENCE_BACKEND = os.environ.get("QDO_FENCE_BACKEND", "none").lower()
FENCE_TTL_SECONDS = float(os.environ.get("QDO_FENCE_TTL_SECONDS", "5"))
# Phase 2 only (fence.backend: litellm-redis) — the litellm-redis instance
# apps/ai/litellm already runs for its response/semantic cache, reused here.
FENCE_REDIS_HOST = os.environ.get("QDO_FENCE_REDIS_HOST", "")
FENCE_REDIS_PORT = int(os.environ.get("QDO_FENCE_REDIS_PORT", "6379"))
FENCE_REDIS_PASSWORD = os.environ.get("QDO_FENCE_REDIS_PASSWORD", "")
FENCE_REDIS_TIMEOUT = 3
# Redis is across the site link from both QDO instances. A transport retry is
# useful, but its complete connect/AUTH/command budget must stay below every
# short-lived coordination key TTL. The cap is not a per-socket timeout raise:
# every blocking phase shares this one monotonic end-to-end deadline.
REDIS_IO_BUDGET_CAP_SECONDS = 4.0
REDIS_IO_ATTEMPTS = 2
REDIS_RETRY_DELAY_SECONDS = 0.05
# Lane-scoped steering: this instance publishes ONLY its own lane's admit table
# (qdo:lane:<lane>:admit), which apps/ai/litellm/files/qdo_fence_admission_hook.py
# reads in async_filter_deployments. Gated on FENCE_REDIS_HOST alone, never on
# FENCE_BACKEND: the retired logical-group fence stays off.
LANE_ADMIT_ENABLED = os.environ.get("QDO_LANE_ADMIT_ENABLED", "false").lower() == "true"
LANE_NAME = os.environ.get("QDO_LANE_NAME", "")
LANE_ADMIT_TTL_SECONDS = float(os.environ.get("QDO_LANE_ADMIT_TTL_SECONDS", "15"))
CATALOGUE_STARTUP_WAIT_SECONDS = float(
    os.environ.get("QDO_CATALOGUE_STARTUP_WAIT_SECONDS", LANE_ADMIT_TTL_SECONDS)
)
WARM_ENABLED = os.environ.get("QDO_WARM_ENABLED", "false").lower() == "true"
POLL_INTERVAL = float(os.environ.get("QDO_POLL_INTERVAL_SECONDS", "2"))
STOP = threading.Event()
STOP_JOIN_SECONDS = float(os.environ.get("QDO_STOP_JOIN_SECONDS", "20"))
DEMAND_TTL = float(os.environ.get("QDO_DEMAND_TTL_SECONDS", "20"))
METRICS_PORT = int(os.environ.get("QDO_METRICS_PORT", "9110"))
# Prometheus can exceed a 5 s budget under scrape load (measured 3.0 s for a
# trivial `up` query while QDO polls every 2 s), which made EVERY VRAM read fail
# with "vram read failed: TimeoutError" -> the arbiter ran blind while looking
# healthy. Configurable, and defaulted above the observed worst case.
HTTP_TIMEOUT = float(os.environ.get("QDO_HTTP_TIMEOUT_SECONDS", "15"))
# Two serial VRAM queries must finish well inside LANE_ADMIT_TTL_SECONDS.
VRAM_READ_TIMEOUT = float(os.environ.get("QDO_VRAM_READ_TIMEOUT_SECONDS", "3"))

# VRAM headroom signal. Intel xe has NO nvidia-smi/rocm-smi (llama-swap logs
# "GPU monitoring not available"); the authoritative signal is the cgroup-v2
# dmem controller, published by the apps/infra/xe-vram-exporter DaemonSet as
# Prometheus series. QDO consumes those series (the intended contract) as a
# fail-safe safety/telemetry input; an absent signal is treated as UNAVAILABLE
# (never zero) and never blocks a swap. Default off until the exporter merges.
VRAM_SOURCE = os.environ.get("QDO_VRAM_SOURCE", "none").lower()
PROMETHEUS_URL = os.environ.get("QDO_PROMETHEUS_URL", "")
VRAM_USED_QUERY = os.environ.get("QDO_VRAM_USED_QUERY", "sum(xe_vram_used_bytes)")
VRAM_CAPACITY_QUERY = os.environ.get(
    "QDO_VRAM_CAPACITY_QUERY", "sum(xe_vram_capacity_bytes)"
)
VRAM_FOOTPRINT_QUERY = os.environ.get(
    "QDO_VRAM_FOOTPRINT_QUERY",
    'xe_vram_used_bytes{exported_namespace="ai",exported_pod=~"llama-swap.*"}',
)
VRAM_HEADROOM_BYTES = float(os.environ.get("QDO_VRAM_HEADROOM_BYTES", str(1024**3)))
VRAM_SCRAPE_INTERVAL_SECONDS = float(
    os.environ.get("QDO_VRAM_SCRAPE_INTERVAL_SECONDS", "30")
)
VRAM_LOG_INTERVAL_SECONDS = 60.0
FOOTPRINT_STABILITY_TOLERANCE = float(
    os.environ.get("QDO_FOOTPRINT_STABILITY_TOLERANCE", "0.02")
)
# Plausibility floor for a learned footprint. VRAM_FOOTPRINT_QUERY reads PER-POD
# attribution, which is structurally unreliable for this lane: llama-swap's OVMS
# children allocate outside the container cgroup, so on 2026-08-08 the pod series
# read 0.02 GiB while its two resident models actually held 23.5 GiB by card
# total. Learning that would tell fit admission a 15.7 GB model costs 24 MB and
# let it co-load sets that cannot physically fit — the same under-declaration
# that produced the BUG-54 wedge (see the 5.6 -> 10.7 GB correction in
# apps/ai/llama-swap/values.yaml). No text-generation OVMS child is this small,
# so a reading below the floor means the probe is degraded, not that the model
# shrank. Card total stays the load-bearing free-VRAM signal either way.
FOOTPRINT_MIN_BYTES = float(
    os.environ.get("QDO_FOOTPRINT_MIN_BYTES", str(512 * 1024**2))
)
VRAM_SPILL_THRESHOLD = float(os.environ.get("QDO_VRAM_SPILL_THRESHOLD", "0.98"))
# Engine-queue backpressure. VRAM alone cannot see a full engine: on 2026-08-28
# the q27 engine sat at 100% KV with up to 22 requests queued against its slots
# while the card read a healthy 79%, so the fence never held. On the GenAI path
# every accepted generate request holds a MediaPipe graph, so
# ovms_current_graphs above the engine's own --max_num_seqs is queued work at a
# full engine. Both sides of the comparison are MEASURED from the running
# child (metrics and cmdline), never configured per model. "none" disables.
ENGINE_QUEUE_SOURCE = os.environ.get("QDO_ENGINE_QUEUE_SOURCE", "llamaswap").lower()
# Queue depth tolerated above the batch slots before the lane reports
# saturated. A short queue keeps prefill overlapped and the engine fed; the
# signal exists to stop 20-deep floods, not to run the engine exactly full.
ENGINE_QUEUE_ALLOWANCE = int(os.environ.get("QDO_ENGINE_QUEUE_ALLOWANCE", "3"))
# Queue tolerance must scale with the batch. A constant 3 is 150% overcommit on
# a 2-slot engine and 19% on a 16-slot one; the absolute value above is now a
# CEILING, so this can only ever tighten a lane, never loosen one.
ENGINE_QUEUE_ALLOWANCE_RATIO = float(
    os.environ.get("QDO_ENGINE_QUEUE_ALLOWANCE_RATIO", "0.5")
)
# The probe rides the 2s tick and the lane key lives 15s. The general
# HTTP_TIMEOUT (15s) could stall a tick past the TTL on one slow child and
# open a fail-open admit gap, so the probe gets the same short budget as the
# off-cluster pool reads: an unreadable engine contributes nothing this tick.
ENGINE_QUEUE_EXPORTER_PORT = int(
    os.environ.get("QDO_ENGINE_QUEUE_EXPORTER_PORT", "9109")
)
# Past this age the executor pair is treated as absent and the lane falls back
# to the configured slots. Fail-open, like every other blind read here.
ENGINE_QUEUE_EXPORTER_MAX_STALE_SECONDS = float(
    os.environ.get("QDO_ENGINE_QUEUE_EXPORTER_MAX_STALE_SECONDS", "60")
)
# Measured KV-cache usage at which an engine stops taking new work.
ENGINE_KV_KNEE_THRESHOLD = float(os.environ.get("QDO_ENGINE_KV_KNEE_THRESHOLD", "0.85"))
ENGINE_QUEUE_PROBE_TIMEOUT = float(
    os.environ.get("QDO_ENGINE_QUEUE_PROBE_TIMEOUT_SECONDS", "3")
)
# One pool, every device (ADR-0062): [{"name","source",...}, ...]. Each lane
# declares HOW it is measured, so an off-cluster card joins the pool as one
# topology entry and zero model configuration. Never a model->card map.
POOL_LANES = json.loads(os.environ.get("QDO_POOL_LANES", "[]"))
# In-cluster xe cards: the same dmem series as the local card, re-scoped per node.
POOL_SOURCE_PROMETHEUS_XE = "prometheus-xe"
# Off-cluster HTTP devices: no xe exporter, so they report through their own API.
POOL_SOURCE_HTTP_OLLAMA = "http-ollama"
POOL_SOURCE_HTTP_LMSTUDIO = "http-lmstudio"
# Any lane whose host runs the lane reporter: measured bytes + loaded models.
POOL_SOURCE_HTTP_LANE_REPORT = "http-lane-report"
POOL_LANE_REPORT_VERSION = 1
POOL_LANE_REPORT_MAX_AGE = float(
    os.environ.get("QDO_POOL_LANE_REPORT_MAX_AGE_SECONDS", "120")
)
POOL_SOURCE_NONE = "none"
# The pool refresh runs on the poll thread, so an unreachable off-cluster device
# must fail fast instead of stalling arbitration for the full HTTP budget.
POOL_HTTP_TIMEOUT = float(os.environ.get("QDO_POOL_HTTP_TIMEOUT_SECONDS", "3"))
VRAM_WARM_MIN_HEADROOM_BYTES = float(
    os.environ.get("QDO_VRAM_WARM_MIN_HEADROOM_BYTES", "0")
)
SSE_DEADLINE_SECONDS = 8.0
SSE_BYTE_BUDGET = 16 * 1024 * 1024
ACTIVITY_PAGE_LIMIT = 999

READY_STATES = ("ready",)
INCOMING_STATES = ("starting",)
# The served catalogue changes only on a llama-swap config reload.
CATALOGUE_REFRESH_SECONDS = 60.0


class RedisTransportError(ConnectionError):
    """Typed Redis connect/write/read failure; never a server/protocol error."""


class RedisProtocolError(RuntimeError):
    """Malformed or operation-incompatible RESP; never safe to replay."""


_REDIS_TRANSPORT_METRICS_LOCK = threading.Lock()
_REDIS_TRANSPORT_METRICS = {
    "retries_total": 0,
    "recoveries_total": 0,
    "exhausted_total": 0,
}
_REDIS_RESOLVE_LOCK = threading.Lock()
_REDIS_RESOLVE_PENDING = None
_LANE_ENGINE_LOCK = threading.Lock()
_LANE_ENGINE_VIEWS = {}


def _record_redis_transport_retry():
    with _REDIS_TRANSPORT_METRICS_LOCK:
        _REDIS_TRANSPORT_METRICS["retries_total"] = (
            _REDIS_TRANSPORT_METRICS.get("retries_total", 0) + 1
        )


def _record_redis_transport_recovery():
    with _REDIS_TRANSPORT_METRICS_LOCK:
        _REDIS_TRANSPORT_METRICS["recoveries_total"] = (
            _REDIS_TRANSPORT_METRICS.get("recoveries_total", 0) + 1
        )


def _record_redis_transport_exhausted():
    with _REDIS_TRANSPORT_METRICS_LOCK:
        _REDIS_TRANSPORT_METRICS["exhausted_total"] = (
            _REDIS_TRANSPORT_METRICS.get("exhausted_total", 0) + 1
        )


def _redis_transport_metrics():
    with _REDIS_TRANSPORT_METRICS_LOCK:
        return {
            key: _REDIS_TRANSPORT_METRICS.get(key, 0)
            for key in ("retries_total", "recoveries_total", "exhausted_total")
        }


def build_config() -> policy.QdoConfig:
    """Read the arbitrated-engine roster and tunables from the environment."""
    arbitrated = {}
    for entry in json.loads(os.environ.get("QDO_ARBITRATED", "[]")):
        arbitrated[entry["name"]] = policy.ModelPolicy(
            priority=int(entry.get("priority", 0)),
            min_residency_seconds=_opt_float(entry.get("minResidencySeconds")),
            max_wait_seconds=_opt_float(entry.get("maxWaitSeconds")),
        )
    allowed_sets = tuple(
        frozenset(item)
        for item in json.loads(os.environ.get("QDO_CO_RESIDENCY_ALLOWED_SETS", "[]"))
    )
    return policy.QdoConfig(
        arbitrated=arbitrated,
        min_residency_seconds=float(os.environ.get("QDO_MIN_RESIDENCY_SECONDS", "90")),
        load_cost_multiplier=float(os.environ.get("QDO_LOAD_COST_MULTIPLIER", "3")),
        max_residency_seconds=float(os.environ.get("QDO_MAX_RESIDENCY_SECONDS", "600")),
        default_max_wait_seconds=float(
            os.environ.get("QDO_DEFAULT_MAX_WAIT_SECONDS", "180")
        ),
        livelock_window_seconds=float(
            os.environ.get("QDO_LIVELOCK_WINDOW_SECONDS", "300")
        ),
        livelock_max_swaps=int(os.environ.get("QDO_LIVELOCK_MAX_SWAPS", "6")),
        livelock_backoff_factor=float(
            os.environ.get("QDO_LIVELOCK_BACKOFF_FACTOR", "3")
        ),
        livelock_backoff_seconds=float(
            os.environ.get("QDO_LIVELOCK_BACKOFF_SECONDS", "300")
        ),
        livelock_backoff_cap_seconds=float(
            os.environ.get("QDO_LIVELOCK_BACKOFF_CAP_SECONDS", "600")
        ),
        co_residency_enabled=(
            os.environ.get("QDO_CO_RESIDENCY_ENABLED", "false").lower() == "true"
        ),
        co_residency_allowed_sets=allowed_sets,
        vram_headroom_bytes=VRAM_HEADROOM_BYTES,
    )


def _opt_float(value):
    return None if value is None else float(value)


def fetch_json(path, timeout=None):
    """GET a JSON endpoint under BASE_URL and return the parsed body."""
    with urllib.request.urlopen(
        BASE_URL + path, timeout=HTTP_TIMEOUT if timeout is None else timeout
    ) as resp:
        return json.loads(resp.read())


def fetch_text(path, timeout=None):
    with urllib.request.urlopen(
        BASE_URL + path, timeout=HTTP_TIMEOUT if timeout is None else timeout
    ) as resp:
        return resp.read().decode("utf-8", "replace")


def fetch_catalogue(timeout=None):
    """Model ids this llama-swap actually serves — never a hand-written roster."""
    payload = fetch_json("/v1/models", timeout=timeout)
    return sorted(
        {
            entry["id"]
            for entry in (payload.get("data") or [])
            if isinstance(entry, dict) and entry.get("id")
        }
    )


def fetch_inflight_snapshot():
    """Initial /api/events inflight snapshot (same reader as stats_exporter.py)."""
    req = urllib.request.Request(
        BASE_URL + "/api/events", headers={"Accept": "text/event-stream"}
    )
    deadline = time.monotonic() + SSE_DEADLINE_SECONDS
    seen_bytes = 0
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        for raw in resp:
            seen_bytes += len(raw)
            if seen_bytes > SSE_BYTE_BUDGET or time.monotonic() > deadline:
                raise RuntimeError("inflight snapshot not found within budget")
            if not raw.startswith(b'data:{"type":"inflight"'):
                continue
            envelope = json.loads(raw[5:].decode("utf-8"))
            if envelope.get("type") != "inflight":
                continue
            payload = json.loads(envelope["data"])
            if payload.get("operation") == "snapshot":
                return payload.get("requests") or []
    raise RuntimeError("event stream ended before inflight snapshot")


def unload_model(model):
    req = urllib.request.Request(
        BASE_URL + "/api/models/unload/" + urllib.parse.quote(model), method="POST"
    )
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        return resp.status


def swap_unload_line(decision, state, vram):
    """Pure: the stdout line naming why a SWAP unloads, printed before the call."""
    started = state.waiting_since.get(decision.target)
    target_wait = "unknown"
    if started is not None:
        target_wait = "%.1f" % max(0.0, state.now - started)
    resident_age = "unknown"
    if state.resident_since is not None:
        resident_age = "%.1f" % max(0.0, state.now - state.resident_since)
    free_bytes = "unknown"
    if vram.get("available") and vram.get("headroom") is not None:
        free_bytes = "%d" % vram["headroom"]
    return (
        "swap unload: evict=%s target=%s reason=%s evict_inflight=%d "
        "target_wait_s=%s resident_age_s=%s free_bytes=%s livelock_backoff=%d"
        % (
            decision.evict,
            decision.target,
            decision.reason,
            state.inflight.get(decision.evict, 0),
            target_wait,
            resident_age,
            free_bytes,
            1 if decision.livelock_backoff else 0,
        )
    )


def fence_key(model):
    """Pure: the Redis key apps/ai/litellm/files/qdo_fence_admission_hook.py polls."""
    return "qdo:fence:%s" % model


def _lane_measurement_key(lane, measurement, model):
    """Pure: hardware-derived measurements never cross a lane boundary."""
    if not lane:
        raise ValueError("lane is required for QDO measurement cache keys")
    return "qdo:lane:%s:%s:%s" % (lane, measurement, model)


def footprint_key(lane, model):
    return _lane_measurement_key(lane, "footprint", model)


def load_seconds_key(lane, model):
    """Pure: where the MEASURED starting->ready load duration is cached."""
    return _lane_measurement_key(lane, "loadseconds", model)


def lane_demand_key(lane, model):
    """Pure: the key the LiteLLM first hop sets when it routes past this lane's
    leg for `model` because the card holds another model."""
    return "qdo:lane:%s:demand:%s" % (lane, model)


def interactive_demand_key(lane, model):
    """Pure: the key the LiteLLM hook sets for an interactive first-choice request."""
    return "qdo:lane:%s:interactive:%s" % (lane, model)


def lane_admit_key(lane):
    """Pure: the Redis key the LiteLLM deployment filter reads for this lane."""
    return "qdo:lane:%s:admit" % lane


def fence_redis_ops(current_fence, previous_fence):
    """Pure: derive this tick's SET (refresh) and DEL (clear) model lists.

    Every model still in `current_fence` gets its TTL re-armed; a model that
    dropped out since the last tick (swap completed / decision changed) is
    cleared immediately instead of waiting out the TTL. Sorted for
    deterministic test assertions and RESP command ordering.
    """
    sets = sorted(current_fence)
    dels = sorted(previous_fence - current_fence)
    return sets, dels


def _redis_encode(*parts):
    """Pure: encode a RESP command array (stdlib only — no redis-py dependency)."""
    out = ("*%d\r\n" % len(parts)).encode()
    for part in parts:
        raw = part if isinstance(part, bytes) else str(part).encode()
        out += b"$%d\r\n%s\r\n" % (len(raw), raw)
    return out


def _redis_io_budget_seconds():
    """One command's monotonic budget, strictly below both ephemeral key TTLs."""
    ttls = (FENCE_TTL_SECONDS, LANE_ADMIT_TTL_SECONDS)
    if any(not math.isfinite(ttl) or ttl <= 0 for ttl in ttls):
        return 0.0
    return min(REDIS_IO_BUDGET_CAP_SECONDS, min(ttls) * 0.8)


def _redis_phase_timeout(deadline, phase):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RedisTransportError("%s: end-to-end retry budget exhausted" % phase)
    return min(FENCE_REDIS_TIMEOUT, remaining)


def _redis_recv(sock, size, deadline, phase):
    try:
        sock.settimeout(_redis_phase_timeout(deadline, phase))
        return sock.recv(size)
    except RedisTransportError:
        raise
    except OSError as exc:
        raise RedisTransportError("%s: %s" % (phase, exc)) from exc


def _redis_send(sock, payload, deadline, phase):
    try:
        sock.settimeout(_redis_phase_timeout(deadline, phase))
        sock.sendall(payload)
    except RedisTransportError:
        raise
    except OSError as exc:
        raise RedisTransportError("%s: %s" % (phase, exc)) from exc


def _spawn_redis_resolver(key, deadline):
    """Create a pending DNS lookup record and start its background resolver thread."""
    pending = {
        "key": key,
        "event": threading.Event(),
        "addresses": None,
        "error": None,
        "expired": False,
        "deadline": deadline,
    }

    def resolve(record=pending):
        """Resolve *key* via getaddrinfo and store the outcome on *record*."""
        try:
            record["addresses"] = socket.getaddrinfo(
                key[0], key[1], type=socket.SOCK_STREAM
            )
        except BaseException as exc:  # noqa: BLE001 - delivered to caller
            record["error"] = exc
        finally:
            record["event"].set()

    threading.Thread(
        target=resolve,
        name="qdo-redis-resolve",
        daemon=True,
    ).start()
    return pending


def _redis_resolve(deadline):
    """Resolve within the same command deadline as connect/AUTH/command I/O.

    ``socket.create_connection`` performs blocking DNS outside its timeout and
    then grants that timeout independently to every address. Run resolution in
    a daemon thread and consume its result only while the shared monotonic
    budget remains. A resolver that outlives the budget cannot authorize a
    connection or actuation later.
    """
    global _REDIS_RESOLVE_PENDING
    key = (FENCE_REDIS_HOST, FENCE_REDIS_PORT)
    with _REDIS_RESOLVE_LOCK:
        pending = _REDIS_RESOLVE_PENDING
        if (
            pending is not None
            and pending["key"] == key
            and time.monotonic() >= pending["deadline"]
        ):
            pending["expired"] = True
        if pending is not None and pending["key"] == key and pending.get("expired"):
            # A result that missed its originating command's deadline is never
            # authoritative for a later command. Keep at most one stuck resolver
            # thread, though: until it exits, later calls fail closed instead of
            # starting an unbounded series of daemon threads.
            if not pending["event"].is_set():
                raise RedisTransportError(
                    "resolve: previous timed-out lookup is still pending"
                )
            if _REDIS_RESOLVE_PENDING is pending:
                _REDIS_RESOLVE_PENDING = None
            pending = None
        if pending is None or pending["key"] != key:
            pending = _spawn_redis_resolver(key, deadline)
            _REDIS_RESOLVE_PENDING = pending
    if not pending["event"].wait(timeout=_redis_phase_timeout(deadline, "resolve")):
        with _REDIS_RESOLVE_LOCK:
            pending["expired"] = True
        raise RedisTransportError("resolve: end-to-end retry budget exhausted")
    addresses = pending["addresses"]
    error = pending["error"]
    with _REDIS_RESOLVE_LOCK:
        if time.monotonic() >= pending["deadline"]:
            pending["expired"] = True
        expired = pending.get("expired", False)
        if _REDIS_RESOLVE_PENDING is pending:
            _REDIS_RESOLVE_PENDING = None
    if expired:
        raise RedisTransportError("resolve: discarded result from expired lookup")
    if error is not None:
        raise RedisTransportError("resolve: %s" % error) from error
    if not addresses:
        raise RedisTransportError("resolve: no addresses returned")
    return addresses


def _redis_connect(deadline):
    addresses = _redis_resolve(deadline)
    last_error = None
    seen = set()
    for family, socktype, proto, _canonname, sockaddr in addresses:
        address_key = (family, socktype, proto, sockaddr)
        if address_key in seen:
            continue
        seen.add(address_key)
        sock = None
        try:
            sock = socket.socket(family, socktype, proto)
            sock.settimeout(_redis_phase_timeout(deadline, "connect"))
            sock.connect(sockaddr)
            return sock
        except RedisTransportError:
            if sock is not None:
                sock.close()
            raise
        except OSError as exc:
            last_error = exc
            if sock is not None:
                sock.close()
            if deadline - time.monotonic() <= 0:
                raise RedisTransportError(
                    "connect: end-to-end retry budget exhausted"
                ) from exc
    raise RedisTransportError("connect: %s" % (last_error or "all addresses failed"))


def _redis_read_reply(sock, deadline=None, phase="reply read"):
    """Read one RESP reply from *sock* within *deadline*."""
    if deadline is None:
        deadline = time.monotonic() + FENCE_REDIS_TIMEOUT
    buf = b""
    while b"\r\n" not in buf:
        chunk = _redis_recv(sock, 4096, deadline, phase)
        if not chunk:
            raise RedisTransportError("%s: connection closed unexpectedly" % phase)
        buf += chunk
    header, body = buf.split(b"\r\n", 1)
    if not header:
        raise RedisProtocolError("%s: empty RESP header" % phase)
    prefix = header[:1]
    if prefix == b"-":
        if body:
            raise RedisProtocolError("%s: trailing bytes after Redis error" % phase)
        raise RuntimeError("redis error: %r" % (header + b"\r\n"))
    if prefix == b"+":
        if len(header) == 1 or body:
            raise RedisProtocolError("%s: malformed simple-string reply" % phase)
        return header + b"\r\n"
    if prefix == b":":
        if body:
            raise RedisProtocolError("%s: trailing bytes after integer reply" % phase)
        raw_integer = header[1:]
        integer_digits = (
            raw_integer[1:] if raw_integer.startswith(b"-") else raw_integer
        )
        if not integer_digits or not integer_digits.isdigit():
            raise RedisProtocolError("%s: malformed integer reply" % phase)
        return header + b"\r\n"
    if prefix == b"$":
        raw_length = header[1:]
        if raw_length == b"-1":
            if body:
                raise RedisProtocolError("%s: malformed nil bulk reply" % phase)
            return header + b"\r\n"
        if not raw_length or not raw_length.isdigit():
            raise RedisProtocolError("%s: malformed bulk length" % phase)
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise RedisProtocolError("%s: bulk length is out of range" % phase) from exc
        wanted = length + 2
        while len(body) < wanted:
            chunk = _redis_recv(sock, wanted - len(body), deadline, phase)
            if not chunk:
                raise RedisTransportError("%s: bulk reply truncated" % phase)
            body += chunk
        if body[length : length + 2] != b"\r\n" or len(body) != wanted:
            raise RedisProtocolError("%s: malformed bulk payload" % phase)
        return header + b"\r\n" + body
    raise RedisProtocolError("%s: unsupported RESP prefix %r" % (phase, prefix))


def _redis_token(value):
    if isinstance(value, bytes):
        try:
            return value.decode("ascii").upper()
        except UnicodeDecodeError:
            return None
    if isinstance(value, str):
        try:
            value.encode("ascii")
        except UnicodeEncodeError:
            return None
        return value.upper()
    return None


def _redis_positive_decimal(value):
    """True only for an exact positive decimal accepted in replay-safe SET TTLs."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return 0 < value <= 9223372036854775807
    if isinstance(value, bytes):
        raw = value
    elif isinstance(value, str):
        try:
            raw = value.encode("ascii")
        except UnicodeEncodeError:
            return False
    else:
        return False
    if not raw or len(raw) > 19 or not raw.isdigit():
        return False
    return 0 < int(raw) <= 9223372036854775807


def _redis_retry_safe(args):
    """Only current state-idempotent calls may replay after a lost reply."""
    if not args:
        return False
    operation = _redis_token(args[0])
    if operation == "GET":
        return len(args) == 2
    if operation == "DEL":
        return len(args) >= 2
    if operation != "SET" or len(args) < 3:
        return False
    modifiers = list(args[3:])
    if not modifiers:
        return True
    # Current unconditional SETs (including EX/PX TTL refreshes) are
    # state-idempotent. Do not silently extend this to conditional/result-bearing
    # SET modes whose second reply could differ after the first write landed.
    index = 0
    expiry_mode = None
    while index < len(modifiers):
        option = _redis_token(modifiers[index])
        if option in {"NX", "XX", "GET"} or option is None:
            return False
        if option in {"EX", "PX", "EXAT", "PXAT"}:
            if expiry_mode is not None or index + 1 >= len(modifiers):
                return False
            if not _redis_positive_decimal(modifiers[index + 1]):
                return False
            expiry_mode = option
            index += 2
            continue
        if option == "KEEPTTL":
            if expiry_mode is not None:
                return False
            expiry_mode = option
            index += 1
            continue
        return False
    return True


def _redis_validate_command_reply(operation, reply, phase="command read"):
    if operation == "SET":
        if reply != b"+OK\r\n":
            raise RedisProtocolError("%s: SET did not return +OK" % phase)
        return reply
    if operation == "DEL":
        if not reply.startswith(b":"):
            raise RedisProtocolError("%s: DEL did not return an integer" % phase)
        try:
            value = int(reply[1:-2].decode("ascii"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise RedisProtocolError("%s: malformed DEL integer" % phase) from exc
        if value < 0:
            raise RedisProtocolError("%s: negative DEL count" % phase)
        return reply
    if operation == "GET":
        if not reply.startswith(b"$"):
            raise RedisProtocolError("%s: GET did not return bulk or nil" % phase)
        return reply
    raise ValueError("unsupported Redis command %r" % operation)


def _redis_command_once(deadline, *args):
    # One short-lived connection per command: QDO ships no pip dependencies
    # (stdlib-only, ConfigMap-delivered), and fence writes are a handful of
    # cheap ops per poll tick. A retry always gets a fresh connection; carrying
    # an ambiguously half-read socket forward would not be safe.
    operation = _redis_token(args[0])
    if operation not in {"GET", "SET", "DEL"}:
        raise ValueError("unsupported Redis command %r" % (args[0],))
    sock = _redis_connect(deadline)
    with sock:
        if FENCE_REDIS_PASSWORD:
            _redis_send(
                sock,
                _redis_encode("AUTH", FENCE_REDIS_PASSWORD),
                deadline,
                "AUTH write",
            )
            auth_reply = _redis_read_reply(sock, deadline, "AUTH read")
            if auth_reply != b"+OK\r\n":
                raise RedisProtocolError("AUTH read: AUTH did not return +OK")
        _redis_send(sock, _redis_encode(*args), deadline, "command write")
        return _redis_validate_command_reply(
            operation,
            _redis_read_reply(sock, deadline, "command read"),
        )


def _redis_command(*args):
    if not args:
        raise ValueError("Redis command is required")
    deadline = time.monotonic() + _redis_io_budget_seconds()
    attempts = REDIS_IO_ATTEMPTS if _redis_retry_safe(args) else 1
    operation = _redis_token(args[0]) or repr(args[0])
    for attempt in range(1, attempts + 1):
        try:
            reply = _redis_command_once(deadline, *args)
            if attempt > 1:
                _record_redis_transport_recovery()
            return reply
        except RedisTransportError as exc:
            if attempt >= attempts or deadline - time.monotonic() <= 0:
                if attempts > 1:
                    _record_redis_transport_exhausted()
                raise
            _record_redis_transport_retry()
            print(
                "WARNING: Redis %s transport attempt %d/%d failed: %s; "
                "reconnecting within one bounded budget"
                % (operation, attempt, attempts, exc),
                flush=True,
            )
            time.sleep(
                min(
                    REDIS_RETRY_DELAY_SECONDS,
                    max(0.0, deadline - time.monotonic()),
                )
            )
    raise AssertionError("unreachable Redis retry loop")


def redis_set_fence(model):
    _redis_command("SET", fence_key(model), "1", "EX", max(1, int(FENCE_TTL_SECONDS)))


def redis_clear_fence(model):
    _redis_command("DEL", fence_key(model))


def _redis_get_positive_float(key):
    reply = _redis_command("GET", key)
    if reply == b"$-1\r\n":
        return None
    if not reply.startswith(b"$"):
        raise RuntimeError("unexpected Redis bulk reply: %r" % reply)
    # _redis_read_reply reads the header and body in one recv for these tiny values.
    body = reply.split(b"\r\n", 1)[1].split(b"\r\n", 1)[0]
    value = float(body)
    return value if math.isfinite(value) and value > 0 else None


def redis_get_footprint(lane, model):
    return _redis_get_positive_float(footprint_key(lane, model))


def redis_set_footprint(lane, model, value):
    _redis_command("SET", footprint_key(lane, model), "%.0f" % value)


def redis_get_load_seconds(lane, model):
    return _redis_get_positive_float(load_seconds_key(lane, model))


def redis_set_load_seconds(lane, model, value):
    _redis_command("SET", load_seconds_key(lane, model), "%.3f" % value)


def redis_routed_demand(lane, models):
    """Models the LiteLLM first hop asked this lane for but routed elsewhere."""
    return frozenset(
        model
        for model in models
        if _redis_command("GET", lane_demand_key(lane, model)) != b"$-1\r\n"
    )


def redis_interactive_demand(lane, models):
    """Models an interactive caller asked this lane for as its first choice."""
    return frozenset(
        model
        for model in models
        if _redis_command("GET", interactive_demand_key(lane, model)) != b"$-1\r\n"
    )


def redis_set_lane_admit(lane, payload):
    """Publish the lane-admit table to Redis with a short PX TTL."""
    # PX, not EX: the table is rewritten every tick and must expire quickly into
    # "no table" (which the consumer reads as admit-everything) if QDO dies.
    _redis_command(
        "SET",
        lane_admit_key(lane),
        payload,
        "PX",
        max(1, int(LANE_ADMIT_TTL_SECONDS * 1000)),
    )


def _values_stable(first, second, tolerance):
    """True when two positive samples agree within a relative tolerance."""
    return (
        math.isfinite(first)
        and math.isfinite(second)
        and first > 0
        and second > 0
        and abs(first - second) <= max(first, second) * tolerance
    )


def compute_vram_view(used_bytes, capacity_bytes, spill_threshold):
    """Pure: derive headroom + spill suspicion from the dmem-exporter signal.

    Fail-safe: any missing input yields available=False and never a false zero,
    so the caller falls back to the queue/residency policy instead of blocking.
    dmem.max is 'max' (unbounded), so used can exceed capacity — that is exactly
    the xe spill condition (~16x throughput collapse) the physics warns about.
    """
    if used_bytes is None or capacity_bytes is None or capacity_bytes <= 0:
        return {
            "available": False,
            "used": used_bytes,
            "capacity": capacity_bytes,
            "headroom": None,
            "spill_suspected": False,
        }
    return {
        "available": True,
        "used": used_bytes,
        "capacity": capacity_bytes,
        "headroom": max(0.0, capacity_bytes - used_bytes),
        "spill_suspected": used_bytes > capacity_bytes * spill_threshold,
    }


_MAX_NUM_SEQS_RE = re.compile(r"--max_num_seqs[ =](\d+)")
_REST_PORT_RE = re.compile(r"--rest_port[ =](\d+)")


def parse_rest_port(cmd):
    """The child's own REST port from its /running cmdline; None when absent."""
    match = _REST_PORT_RE.search(cmd or "")
    return int(match.group(1)) if match else None


def child_metrics_url(base_url, port):
    """Same host as llama-swap, the child's port: bypasses llama-swap's
    per-model concurrencyLimit, which turns the /upstream proxy path into a
    429 exactly when the lane is saturated."""
    parsed = urllib.parse.urlsplit(base_url)
    host = parsed.hostname or "127.0.0.1"
    return "%s://%s:%d/metrics" % (parsed.scheme or "http", host, port)


_CURRENT_GRAPHS_RE = re.compile(
    r"^ovms_current_graphs(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$", re.MULTILINE
)


def parse_max_num_seqs(cmd):
    """Engine batch slots, read from the child's OWN command line (never config)."""
    match = _MAX_NUM_SEQS_RE.search(cmd or "")
    return int(match.group(1)) if match else None


_REQUESTS_ACCEPTED_RE = re.compile(
    r"^ovms_requests_accepted\{[^}]*api=\"V3\"[^}]*\}\s+([0-9.eE+-]+)\s*$", re.MULTILINE
)
_GRAPHS_COMPLETED_RE = re.compile(
    r"^ovms_graph_processing_time_us_count(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$",
    re.MULTILINE,
)


def parse_graphs_completed(metrics_text):
    """Graphs the child has FINISHED since it started: V3 requests accepted
    (all methods) minus the graphs it still holds. A stalled engine keeps
    accepting graphs while this number stops moving - the signature that went
    unnoticed for two hours on 2026-08-28.

    Measured 2026-08-29 on a healthy serving process: 50 Unary + 2 Stream
    requests accepted and real completions flowing while every
    ovms_graph_processing_time_us_count series stayed at 0 - that histogram
    only moves for streaming graphs, so it is a fallback, never the signal.
    None when neither source is present."""
    text = metrics_text or ""
    accepted = _REQUESTS_ACCEPTED_RE.findall(text)
    if accepted:
        graphs = parse_current_graphs(text)
        try:
            total = float(sum(float(v) for v in accepted))
        except ValueError:
            return None
        return max(0.0, total - (graphs or 0.0))
    values = _GRAPHS_COMPLETED_RE.findall(text)
    if not values:
        return None
    try:
        return float(sum(float(v) for v in values))
    except ValueError:
        return None


def parse_current_graphs(metrics_text):
    """ovms_current_graphs gauge from a child /metrics page; None when absent."""
    match = _CURRENT_GRAPHS_RE.search(metrics_text or "")
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def exporter_metrics_url(base_url, port):
    """The lane's stats-exporter page: same host as llama-swap, its own port."""
    return child_metrics_url(base_url, port)


def _labelled_gauge(metrics_text, name, model):
    """Extract a Prometheus gauge value for *model* from *metrics_text*."""
    pattern = re.compile(
        r'^%s\{[^}]*model="%s"[^}]*\}\s+([0-9.eE+-]+)\s*$'
        % (re.escape(name), re.escape(model)),
        re.MULTILINE,
    )
    match = pattern.search(metrics_text or "")
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def parse_executor_capacity(metrics_text, model, max_stale_seconds):
    """The engine's OWN {all, scheduled} for one model, or None.

    --max_num_seqs is the scheduler's upper limit, not what the engine can
    schedule now: over 24 h on 2026-09-06 the B580 lane's measured Scheduled
    requests moved between 6 and 18 against --max_num_seqs 16, so the constant
    was wrong most of the day. None whenever the pair is absent or its sample is
    older than the bound, which puts the lane back on the configured slots.
    """
    all_requests = _labelled_gauge(metrics_text, "llamaswap_ovms_requests_all", model)
    scheduled = _labelled_gauge(
        metrics_text, "llamaswap_ovms_requests_scheduled", model
    )
    age = _labelled_gauge(
        metrics_text, "llamaswap_ovms_executor_sample_age_seconds", model
    )
    if all_requests is None or scheduled is None or age is None:
        return None
    if age > max_stale_seconds:
        return None
    return {"all": all_requests, "scheduled": scheduled}


def parse_kv_usage(metrics_text, model, max_stale_seconds):
    """Measured KV-cache usage ratio for one model, or None (unknown, not zero)."""
    ratio = _labelled_gauge(metrics_text, "llamaswap_ovms_kv_cache_usage_ratio", model)
    age = _labelled_gauge(
        metrics_text, "llamaswap_ovms_executor_sample_age_seconds", model
    )
    if ratio is None or age is None or age > max_stale_seconds:
        return None
    return ratio


def exporter_count_time(sent, age):
    """Conservative sample time from the exporter's six-digit age gauge."""
    if age is None or not math.isfinite(age) or age < 0:
        return None
    return sent - age - max(1e-6, age * 1e-5)


def _with_kv(entry, kv_usage, threshold):
    """Add kv_usage/kv_full to a published entry; an unknown usage adds nothing."""
    if kv_usage is None:
        return entry
    entry["kv_usage"] = kv_usage
    entry["kv_full"] = kv_usage >= threshold
    return entry


def effective_allowance(slots, allowance, ratio):
    """Queue tolerance as a fraction of the measured batch, capped by `allowance`.

    Tolerating N queued requests means tolerating N extra generations of wait,
    so a constant N is a different latency budget on every engine. At q27's
    measured 500-660 s per call the old constant 3 allowed ~25-33 min of queue
    before backpressure engaged, which is why all 35 agent timeouts on
    2026-08-30 were q27 and none were q9 (16 slots, same constant). Floor of 1:
    saturating the instant every slot is busy would churn a healthy engine.
    """
    return max(1, min(int(allowance), int(slots * ratio)))


def _build_engine_entry(
    graphs, slots, configured, concurrency, queued, tolerated, kv_usage, kv_threshold
):
    """Assemble one published engine-queue entry with capacity, concurrency, and KV state."""
    return _with_kv(
        {
            "graphs": graphs,
            "slots": slots,
            "capacity": configured,
            "concurrency": configured if concurrency is None else concurrency,
            "concurrency_basis": "unmeasured" if concurrency is None else "measured",
            "queued": queued,
            "tolerated": tolerated,
        },
        kv_usage,
        kv_threshold,
    )


def _engine_entry_from_measured(measured, view, configured, concurrency, kv_threshold):
    """Build an engine-queue entry and saturation flag from a measured executor pair."""
    # The engine's own verdict: everything it holds beyond what it schedules is
    # its internal queue. No allowance applies -- the tolerance existed only
    # because the slots side was a config number that could not see the queue
    # at all.
    graphs = measured["all"]
    scheduled = measured["scheduled"]
    queued = max(0.0, graphs - scheduled)
    slots = scheduled if queued else max(scheduled, configured)
    if queued > 0:
        concurrency = scheduled if view.get("use_measured_concurrency", True) else None
    entry = _build_engine_entry(
        graphs,
        slots,
        configured,
        concurrency,
        queued,
        0,
        view.get("kv_usage"),
        kv_threshold,
    )
    return entry, queued > 0


def _engine_entry_from_slots(
    view, configured, concurrency, allowance, ratio, kv_threshold
):
    """Build an engine-queue entry and saturation flag from configured slots and graphs."""
    graphs = view.get("graphs")
    if graphs is None or configured <= 0:
        return None, False
    queued = max(0.0, graphs - configured)
    tolerated = effective_allowance(configured, allowance, ratio)
    entry = _build_engine_entry(
        graphs,
        configured,
        configured,
        concurrency,
        queued,
        tolerated,
        view.get("kv_usage"),
        kv_threshold,
    )
    return entry, graphs >= configured + tolerated


def compute_engine_queue_view(models, allowance, ratio, kv_threshold=None):
    """Pure: derive engine-queue saturation from measured graphs vs slots.

    `models` maps name -> {"graphs": float|None, "slots": int|None,
    "measured": {"all", "scheduled"}|None}. The measured pair is the executor's
    own verdict and wins whenever it is present; the configured-slots path is
    the fallback for a lane whose exporter does not publish it. A model needs
    configured slots and either a measured pair or a graph count to contribute.
    Verified 2026-08-28 that
    ovms_current_graphs tracks the scheduler's "All requests" exactly (13 == 13
    on simultaneous samples). An optional measured "kv_usage" adds kv_usage and
    kv_full (usage >= kv_threshold) to the entry; unknown usage adds nothing.
    Capacity uses the configured slots. Concurrency uses scheduled
    work when there is a measured queue, otherwise the caller's optional
    per-model "held_concurrency". Without either, capacity is the unmeasured
    concurrency estimate. Set "use_measured_concurrency" to false when the
    executor pair lacks a sample time after the model became ready.
    """
    if kv_threshold is None:
        kv_threshold = ENGINE_KV_KNEE_THRESHOLD
    observed = {}
    saturated = False
    available = False
    for name, view in (models or {}).items():
        measured = view.get("measured")
        configured = view.get("slots")
        if configured is None:
            continue
        concurrency = view.get("held_concurrency")
        if measured is not None:
            entry, is_sat = _engine_entry_from_measured(
                measured, view, configured, concurrency, kv_threshold
            )
        else:
            entry, is_sat = _engine_entry_from_slots(
                view, configured, concurrency, allowance, ratio, kv_threshold
            )
            if entry is None:
                continue
        available = True
        observed[name] = entry
        saturated = saturated or is_sat
    return {"available": available, "saturated": saturated, "models": observed}


def _prometheus_scalar(query, timeout=None):
    """Run an instant PromQL query and return the first scalar result."""
    url = (
        PROMETHEUS_URL.rstrip("/") + "/api/v1/query?query=" + urllib.parse.quote(query)
    )
    with urllib.request.urlopen(
        url, timeout=HTTP_TIMEOUT if timeout is None else timeout
    ) as resp:
        payload = json.loads(resp.read())
    if payload.get("status") != "success":
        return None
    results = payload.get("data", {}).get("result") or []
    if not results:
        return None
    # Instant vector: take the first sample's value; scalar: the value pair.
    sample = results[0]
    value = sample.get("value") if isinstance(sample, dict) else sample
    if not value or len(value) < 2:
        return None
    return float(value[1])


def _prometheus_single_vector(query):
    """Return one positive vector value, or None unless the series is clean."""
    url = (
        PROMETHEUS_URL.rstrip("/") + "/api/v1/query?query=" + urllib.parse.quote(query)
    )
    with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT) as resp:
        payload = json.loads(resp.read())
    results = (
        payload.get("data", {}).get("result")
        if payload.get("status") == "success"
        else None
    )
    if not results or len(results) != 1:
        return None
    value = results[0].get("value")
    if not value or len(value) < 2:
        return None
    measured = float(value[1])
    return measured if math.isfinite(measured) and measured > 0 else None


def vram_read_enabled():
    """Return True when Prometheus VRAM reading is configured and enabled."""
    return VRAM_SOURCE == "prometheus" and bool(PROMETHEUS_URL)


def read_vram_strict():
    """One blocking read of the xe-vram-exporter series; never call it from a tick."""
    return _prometheus_scalar(VRAM_USED_QUERY, VRAM_READ_TIMEOUT), _prometheus_scalar(
        VRAM_CAPACITY_QUERY, VRAM_READ_TIMEOUT
    )


def vram_fresh_seconds():
    """Return the maximum age in seconds for a VRAM reading to count as fresh."""
    # Fresh inside one bounded two-query read plus two ticks.
    return 2 * VRAM_READ_TIMEOUT + 2 * POLL_INTERVAL


def vram_max_stale_seconds():
    """Return the maximum age in seconds before a stale VRAM reading expires."""
    # Past two exporter scrapes the last value is no longer a measurement.
    return 2 * VRAM_SCRAPE_INTERVAL_SECONDS


class VramReader:
    """Last measured VRAM with its age; only refresh() touches the network.

    The socket timeout bounds one socket operation, not name resolution or a
    trickling body, so one read can outlive the lane admit TTL. The tick reads
    snapshot() and never waits on Prometheus.
    """

    def __init__(self):
        """Initialise an unmeasured VRAM state container."""
        self.lock = threading.Lock()
        self.used = None
        self.capacity = None
        self.measured_at = None
        self.error = None
        self.attempt_started = None
        self.failures_total = 0
        self.logged_at = {}

    def store(self, used, capacity, now=None):
        """Record one complete measurement and clear the last error."""
        with self.lock:
            self.used = used
            self.capacity = capacity
            self.measured_at = time.monotonic() if now is None else now
            self.error = None
            self.attempt_started = None

    def refresh(self):
        """One read attempt; a failure keeps the last value and names the error."""
        if not vram_read_enabled():
            return
        with self.lock:
            self.attempt_started = time.monotonic()
        try:
            used, capacity = read_vram_strict()
            error = None if used is not None and capacity is not None else "NoSeries"
        except Exception as exc:  # the reader survives any read fault
            error = type(exc).__name__
        if error is None:
            self.store(used, capacity)
            return
        with self.lock:
            self.attempt_started = None
            self.error = error
            self.failures_total += 1
        self._log_failure(error)

    def _log_failure(self, error):
        """Log *error* with last-value age at most once per VRAM_LOG_INTERVAL_SECONDS."""
        now = time.monotonic()
        with self.lock:
            last = self.logged_at.get(error)
            if last is not None and now - last < VRAM_LOG_INTERVAL_SECONDS:
                return
            self.logged_at[error] = now
        snap = self.snapshot(now)
        age = snap["age_seconds"]
        print(
            "vram read failed: %s (last value age %s, state %s)"
            % (error, "none" if age is None else "%.1fs" % age, snap["state"]),
            flush=True,
        )

    def snapshot(self, now=None):
        """Non-blocking view: values, age, state and the last error name."""
        now = time.monotonic() if now is None else now
        with self.lock:
            used, capacity = self.used, self.capacity
            measured_at, error = self.measured_at, self.error
            attempt_started = self.attempt_started
            failures = self.failures_total
        if (
            attempt_started is not None
            and now - attempt_started > 2 * VRAM_READ_TIMEOUT
        ):
            error = "ReadStalled"
        age = None if measured_at is None else max(0.0, now - measured_at)
        if age is None:
            state = "unmeasured" if vram_read_enabled() else "disabled"
        elif age <= vram_fresh_seconds():
            state = "fresh"
        elif age <= vram_max_stale_seconds():
            state = "stale"
        else:
            state = "expired"
        if state not in ("fresh", "stale"):
            used = capacity = None
        return {
            "used": used,
            "capacity": capacity,
            "age_seconds": age,
            "error": error,
            "state": state,
            "failures_total": failures,
        }


def lane_reading(used=None, capacity=None, reachable=None, loaded=None):
    """Pure: one pooled device's measurement, where every unknown stays None."""
    return {
        "used": used,
        "capacity": capacity,
        "reachable": reachable,
        "loaded": loaded,
    }


def _get_json(url, timeout, headers=None):
    """GET *url* with optional headers and return parsed JSON."""
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        return json.loads(resp.read())


def _bearer_headers(token_file):
    """Authorization header from a mounted token file; none when unset or empty.

    A missing token is not an error here: the device answers 401 and the lane
    reads unreachable, which the pool already treats as UNAVAILABLE.
    """
    if not token_file:
        return {}
    try:
        with open(token_file, encoding="utf-8") as handle:
            token = handle.read().strip()
    except OSError:
        return {}
    return {"Authorization": "Bearer " + token} if token else {}


def read_ollama_lane(base_url):
    """MEASURED resident VRAM on an Ollama host: the sum of /api/ps size_vram.

    Ollama publishes no card capacity, so capacity stays None and this lane's
    free VRAM reads UNAVAILABLE (fail open) instead of being invented.
    """
    payload = _get_json(base_url.rstrip("/") + "/api/ps", POOL_HTTP_TIMEOUT)
    models = payload.get("models") or []
    used = 0.0
    for entry in models:
        value = entry.get("size_vram") if isinstance(entry, dict) else None
        if isinstance(value, (int, float)) and math.isfinite(value) and value > 0:
            used += float(value)
    return lane_reading(used=used, reachable=True, loaded=len(models))


def read_ollama_ready(base_url):
    """MEASURED load state on an Ollama host: the model names /api/ps lists."""
    payload = _get_json(base_url.rstrip("/") + "/api/ps", POOL_HTTP_TIMEOUT)
    return sorted(
        {
            entry["name"]
            for entry in payload.get("models") or []
            if isinstance(entry, dict)
            and isinstance(entry.get("name"), str)
            and entry["name"]
        }
    )


def pool_envelope_payload(ready, engine_queue=None, saturated=False, measured_at=None):
    """Pure: the read-only v2 envelope of an off-cluster lane QDO does not arbitrate.

    It carries the measured ready list and, when the source publishes engine
    slot telemetry, engine_queue with capacity and concurrency, and saturation.
    The LiteLLM fallback hop keeps such a leg only for a model in `ready`, so
    a host holding another model stays withheld.
    """
    return json.dumps(
        {
            "version": 2,
            "models": {},
            "ready": list(ready),
            "drain": [],
            "leaving": [],
            "saturated": bool(saturated),
            "engine_queue": engine_queue or None,
            "free_bytes": None,
            "measured_at": measured_at,
        },
        sort_keys=True,
    )


def publish_pool_envelopes(lanes=None):
    """Publish one envelope per http-ollama or lane-report lane; returns the lanes written.

    An unreachable host or a failed write publishes nothing, so the key
    expires and the consumer withholds the leg on the fallback hop.
    """
    if not LANE_ADMIT_ENABLED or not FENCE_REDIS_HOST:
        return []
    written = []
    for lane in POOL_LANES if lanes is None else lanes:
        name = lane.get("name")
        source = lane.get("source")
        if not name or source not in (
            POOL_SOURCE_HTTP_OLLAMA,
            POOL_SOURCE_HTTP_LANE_REPORT,
        ):
            continue
        try:
            if source == POOL_SOURCE_HTTP_OLLAMA:
                payload = pool_envelope_payload(read_ollama_ready(lane["baseUrl"]))
            else:
                try:
                    ready, engine_queue, saturated, measured_at = (
                        read_lane_report_envelope(lane["laneReport"])
                    )
                except Exception:
                    with _LANE_ENGINE_LOCK:
                        _LANE_ENGINE_VIEWS[name] = {
                            "readable": False,
                            "saturated": False,
                            "models": {},
                        }
                    raise
                with _LANE_ENGINE_LOCK:
                    _LANE_ENGINE_VIEWS[name] = {
                        "readable": engine_queue is not None,
                        "saturated": saturated,
                        "models": engine_queue or {},
                    }
                payload = pool_envelope_payload(
                    ready, engine_queue, saturated, measured_at
                )
            redis_set_lane_admit(name, payload)
        except Exception as exc:  # noqa: BLE001 — the key expires; fail closed
            print("pool envelope for %s skipped: %r" % (name, exc), flush=True)
            continue
        written.append(name)
    return written


def read_lmstudio_lane(base_url, token_file=None):
    """Loaded-instance count on an LM Studio host (/api/v1/models).

    The v1 API lists each model's loaded_instances and needs the API token once
    the host requires authentication. It reports no byte counts, so used and
    capacity both stay None: the device is observable, its VRAM signal
    UNAVAILABLE.
    """
    payload = _get_json(
        base_url.rstrip("/") + "/api/v1/models",
        POOL_HTTP_TIMEOUT,
        _bearer_headers(token_file),
    )
    loaded = 0
    for entry in payload.get("models") or []:
        instances = entry.get("loaded_instances") if isinstance(entry, dict) else None
        if isinstance(instances, list):
            loaded += len(instances)
    return lane_reading(reachable=True, loaded=loaded)


def measure_pool_lane(lane):
    """Read ONE pooled device through its DECLARED source; unknown is never 0."""
    source = lane.get("source") or POOL_SOURCE_PROMETHEUS_XE
    name = lane.get("name")
    try:
        if source == POOL_SOURCE_PROMETHEUS_XE:
            if VRAM_SOURCE != "prometheus" or not PROMETHEUS_URL:
                return lane_reading()
            return lane_reading(
                used=_prometheus_scalar(lane["usedQuery"]),
                capacity=_prometheus_scalar(lane["capacityQuery"]),
                reachable=True,
            )
        if source == POOL_SOURCE_HTTP_OLLAMA:
            return read_ollama_lane(lane["baseUrl"])
        if source == POOL_SOURCE_HTTP_LMSTUDIO:
            return read_lmstudio_lane(lane["baseUrl"], lane.get("tokenFile"))
        if source == POOL_SOURCE_HTTP_LANE_REPORT:
            return read_lane_report(lane["laneReport"])
        if source != POOL_SOURCE_NONE:
            print("pool lane %s: unknown source %r" % (name, source), flush=True)
        return lane_reading()
    except Exception as exc:  # noqa: BLE001 — a pool read must never crash a tick
        print("pool read failed for %s: %r" % (name, exc), flush=True)
        return lane_reading(reachable=False)


def _byte_count(value):
    """A finite non-negative number, else None (bool is not a byte count)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def parse_lane_report(payload, now=None):
    """Pure: one lane-reporter document (tools/workstation-ai/lane-reporter) -> reading.

    Fails closed: an unknown major version or a stale/undated report raises, and
    the caller reads the lane unreachable. Bytes sum over EVERY device; one
    device without a usable total/used makes the sum unknown (None), because a
    partial sum would understate the lane.
    """
    if not isinstance(payload, dict):
        raise ValueError("lane report is not an object")
    version = payload.get("version")
    if isinstance(version, bool) or version != POOL_LANE_REPORT_VERSION:
        raise ValueError("unsupported lane report version %r" % (version,))
    generated = payload.get("generated_at")
    if isinstance(generated, bool) or not isinstance(generated, (int, float)):
        raise ValueError("lane report has no generated_at")
    if not math.isfinite(generated):
        raise ValueError("lane report has non-finite generated_at")
    age = (time.time() if now is None else now) - generated
    if abs(age) > POOL_LANE_REPORT_MAX_AGE:
        raise ValueError("lane report is stale (age %.0fs)" % age)
    used = capacity = None
    devices = payload.get("devices")
    if isinstance(devices, list) and devices:
        pairs = [
            (_byte_count(d.get("used_bytes")), _byte_count(d.get("total_bytes")))
            if isinstance(d, dict)
            else (None, None)
            for d in devices
        ]
        if all(u is not None and t is not None for u, t in pairs):
            used = sum(u for u, _ in pairs)
            capacity = sum(t for _, t in pairs)
    loaded = payload.get("loaded")
    return lane_reading(
        used=used,
        capacity=capacity,
        reachable=True,
        loaded=len(loaded) if isinstance(loaded, list) else None,
    )


def read_lane_report(url):
    """MEASURED bytes and loaded models from the host's own lane reporter."""
    return parse_lane_report(_get_json(url, POOL_HTTP_TIMEOUT))


def _whole_count(value):
    """A finite non-negative integer count, else None (bool is not a count)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0 or int(value) != value:
        return None
    return int(value)


def lane_report_ready(payload, now=None):
    """Pure: the loaded model names of a lane report, after the same fail-closed checks."""
    parse_lane_report(payload, now)
    return sorted(
        {
            entry["model"]
            for entry in payload.get("loaded") or []
            if isinstance(entry, dict)
            and isinstance(entry.get("model"), str)
            and entry["model"]
        }
    )


def lane_report_engine_queue(payload, ready=None, now=None):
    """Pure: (engine_queue, saturated) for ready models in a lane report."""
    if ready is None:
        ready = lane_report_ready(payload, now)
    else:
        parse_lane_report(payload, now)
    engines = payload.get("engines")
    if not isinstance(engines, dict):
        return None, False
    lan = payload.get("lan")
    if lan is not None and not isinstance(lan, dict):
        return None, False
    by_model = lan.get("in_flight_by_model") if isinstance(lan, dict) else None
    if by_model is not None and not isinstance(by_model, dict):
        return None, False
    observed = {}
    saturated = False
    for model in ready:
        entry = engines.get(model)
        if not isinstance(entry, dict):
            continue
        slots = _whole_count(entry.get("slots"))
        processing = _whole_count(entry.get("processing"))
        if slots is None or slots <= 0 or processing is None:
            continue
        raw_deferred = entry.get("deferred")
        deferred = 0 if raw_deferred is None else _whole_count(raw_deferred)
        if deferred is None:
            continue
        raw_read_at = entry.get("read_at")
        if raw_read_at is not None and _whole_count(raw_read_at) is None:
            continue
        in_flight = 0
        if isinstance(by_model, dict) and model in by_model:
            in_flight = _whole_count(by_model.get(model))
            if in_flight is None:
                continue
        graphs = max(in_flight, processing + deferred)
        queued = max(0, graphs - slots)
        observed[model] = {
            "slots": slots,
            "capacity": slots,
            "concurrency": slots,
            "concurrency_basis": "measured",
            "graphs": graphs,
            "queued": queued,
            "tolerated": 0,
        }
        if graphs >= slots:
            saturated = True
    return (observed or None), saturated


def lane_report_envelope(payload, now=None):
    """Pure: (ready, engine_queue, saturated) from one validated lane report."""
    ready = lane_report_ready(payload, now)
    engine_queue, saturated = lane_report_engine_queue(payload, ready, now)
    return ready, engine_queue, saturated


def read_lane_report_ready(url):
    """MEASURED load state on a lane-reporter host: the models its report lists loaded."""
    return lane_report_ready(_get_json(url, POOL_HTTP_TIMEOUT))


def read_lane_report_envelope(url):
    """MEASURED ready list, engine_queue and saturation on a lane-reporter host."""
    sent = time.time()
    report = _get_json(url, POOL_HTTP_TIMEOUT)
    ready, queue, saturated = lane_report_envelope(report)
    reads = [
        _whole_count(report["engines"][model].get("read_at")) for model in (queue or {})
    ]
    measured_at = None
    if reads and all(value is not None for value in reads):
        measured_at = sent - max(0, report["generated_at"] - min(reads)) - 1
    return ready, queue, saturated, measured_at


def validate_pool_lanes(lanes):
    """Fail by lane name when a lane's declared source lacks its required field."""
    for lane in lanes:
        if lane.get("source") == POOL_SOURCE_HTTP_LANE_REPORT and not lane.get(
            "laneReport"
        ):
            raise ValueError(
                "pool lane %r: source %s needs a laneReport URL"
                % (lane.get("name"), POOL_SOURCE_HTTP_LANE_REPORT)
            )


validate_pool_lanes(POOL_LANES)


def read_pool_lanes():
    """Measured reading per pooled device, keyed by lane name."""
    return {
        lane["name"]: measure_pool_lane(lane) for lane in POOL_LANES if lane.get("name")
    }


def pool_free_bytes(readings, spill_threshold=None):
    """Pure: capacity - used per lane; a lane missing either input is None, not 0."""
    threshold = VRAM_SPILL_THRESHOLD if spill_threshold is None else spill_threshold
    free = {}
    for name, reading in readings.items():
        view = compute_vram_view(
            reading.get("used"), reading.get("capacity"), threshold
        )
        free[name] = view["headroom"] if view["available"] else None
    return free


def warm_model(model):
    # Best-effort pre-warm through the documented /upstream path. Kept optional
    # and off by default; a bare metadata GET may be a no-op depending on the
    # llama-swap load trigger, so it is never relied on for correctness.
    path = "/upstream/" + urllib.parse.quote(model) + "/v3/models"
    with urllib.request.urlopen(BASE_URL + path, timeout=HTTP_TIMEOUT) as resp:
        return resp.status


def _initial_controller_metrics():
    """Return a fresh controller metrics dictionary with default counters and gauges."""
    return {
        "poll_errors_total": 0,
        "last_poll_success": 0,
        "poll_duration_seconds": 0.0,
        "decision_duration_seconds": 0.0,
        "decisions_total": {},
        "batch_waits_total": 0,
        "interactive": None,
        "swaps_total": {},
        "swap_blocked_no_fence_total": 0,
        "admission_publication_blocked_total": {
            policy.LOAD: 0,
            policy.SWAP: 0,
        },
        "unload_calls_total": 0,
        "unload_errors_total": 0,
        "warm_calls_total": 0,
        "fence_redis_writes_total": 0,
        "fence_redis_errors_total": 0,
        "lane_admit_writes_total": 0,
        "lane_admit_errors_total": 0,
        "engine_queue_probe_errors_total": 0,
        "lane_admit": {},
        "lane_drain": set(),
        "lane_leaving": set(),
        "lane_ready": None,
        "last_action": policy.NONE,
        "fence": set(),
        "inflight": {},
        "demand": {},
        "waiting_seconds": {},
        "resident": None,
        "residents": set(),
        "resident_seconds": 0.0,
        "livelock_backoff_active": 0,
        "vram": {
            "available": False,
            "used": None,
            "capacity": None,
            "headroom": None,
            "spill_suspected": False,
            "state": "unmeasured",
            "age_seconds": None,
            "error": None,
            "failures_total": 0,
        },
        "vram_fit": policy.VramFitResult(available=False),
    }


def _lane_admit_payload(table, ready, drain, leaving, vram, engine_queue, measured_at):
    """Build the version-2 lane-admit envelope dictionary before JSON serialization."""
    # Measured backpressure, not a configured concurrency number. The
    # consumer holds a request bounded while its selected lane reports
    # saturated, so the ceiling on in-flight work is the card's OWN
    # measured occupancy rather than an integer someone picked. An
    # unavailable VRAM read publishes saturated=false: a blind arbiter
    # must not throttle, it must get out of the way.
    engine_queue = engine_queue or {}
    # Engine queue depth (requests stacked beyond the child's measured
    # batch slots) is authoritative whenever it is measured: a card
    # full of resident weights with idle slots is not saturated, and
    # a real spill shows up as a queue. VRAM spill decides only while
    # the queue is unmeasured. Both fail open independently.
    if engine_queue.get("available"):
        saturated = bool(engine_queue.get("saturated"))
    else:
        saturated = bool(vram.get("available")) and bool(vram.get("spill_suspected"))
    return {
        "version": 2,
        "models": table,
        "ready": ready,
        "drain": drain,
        "leaving": leaving,
        "saturated": saturated,
        # Per-engine figures used for pool counts and admission.
        "engine_queue": engine_queue.get("models") or None,
        # Observability only; the consumer keys off `saturated` so a
        # future capacity change needs no consumer edit.
        "free_bytes": vram.get("headroom") if vram.get("available") else None,
        "measured_at": measured_at,
        # Observability only: state, age and last read error of that value.
        "vram": {
            "state": vram.get("state"),
            "age_seconds": (
                None
                if vram.get("age_seconds") is None
                else round(vram["age_seconds"], 1)
            ),
            "error": vram.get("error"),
        },
    }


def _metric_gauge(lines, name, help_text):
    """Append Prometheus HELP and gauge TYPE lines to *lines*."""
    lines.append("# HELP %s %s" % (name, help_text))
    lines.append("# TYPE %s gauge" % name)


def _metric_counter(lines, name, help_text):
    """Append Prometheus HELP and counter TYPE lines to *lines*."""
    lines.append("# HELP %s %s" % (name, help_text))
    lines.append("# TYPE %s counter" % name)


def _render_health_metrics(lines, m):
    """Append controller liveness, Redis transport, and timing metrics."""
    _metric_gauge(lines, "qdo_up", "QDO controller process is serving metrics.")
    lines.append("qdo_up 1")
    _metric_gauge(
        lines,
        "qdo_enforce_enabled",
        "1 when the controller drives llama-swap unload/load.",
    )
    lines.append("qdo_enforce_enabled %d" % (1 if ENFORCE else 0))
    _metric_gauge(
        lines,
        "qdo_last_poll_success",
        "1 when the most recent control tick fully succeeded.",
    )
    lines.append("qdo_last_poll_success %d" % m["last_poll_success"])
    _metric_counter(
        lines,
        "qdo_poll_errors_total",
        "Control ticks that failed against the llama-swap APIs.",
    )
    lines.append("qdo_poll_errors_total %d" % m["poll_errors_total"])
    redis_transport = _redis_transport_metrics()
    _metric_counter(
        lines,
        "qdo_redis_transport_retries_total",
        "Fresh reconnect attempts started for state-idempotent Redis commands after a transport failure.",
    )
    lines.append(
        "qdo_redis_transport_retries_total %d" % redis_transport["retries_total"]
    )
    _metric_counter(
        lines,
        "qdo_redis_transport_recoveries_total",
        "State-idempotent Redis commands recovered by a fresh reconnect.",
    )
    lines.append(
        "qdo_redis_transport_recoveries_total %d" % redis_transport["recoveries_total"]
    )
    _metric_counter(
        lines,
        "qdo_redis_transport_exhausted_total",
        "State-idempotent Redis commands that exhausted the bounded retry path without recovery.",
    )
    lines.append(
        "qdo_redis_transport_exhausted_total %d" % redis_transport["exhausted_total"]
    )
    _metric_gauge(
        lines,
        "qdo_poll_duration_seconds",
        "Wall time of the last observation phase (overhead).",
    )
    lines.append("qdo_poll_duration_seconds %g" % m["poll_duration_seconds"])
    _metric_gauge(
        lines,
        "qdo_decision_duration_seconds",
        "Wall time of the last policy decision (overhead).",
    )
    lines.append("qdo_decision_duration_seconds %g" % m["decision_duration_seconds"])


def _render_decision_metrics(lines, m, arb, co_residency_enabled):
    """Append residency, arbitration decision, and interactive demand metrics."""
    _metric_gauge(
        lines,
        "qdo_resident_model",
        "1 for each arbitrated engine currently resident on the card.",
    )
    metric_residents = (
        set(m["residents"])
        if co_residency_enabled
        else ({m["resident"]} if m["resident"] is not None else set())
    )
    for model in arb:
        lines.append(
            'qdo_resident_model{model="%s"} %d'
            % (model, 1 if model in metric_residents else 0)
        )
    _metric_gauge(
        lines, "qdo_resident_seconds", "Age of the current residency in seconds."
    )
    lines.append("qdo_resident_seconds %g" % m["resident_seconds"])
    _metric_gauge(lines, "qdo_decision", "1 for the action chosen on the last tick.")
    for action in (policy.NONE, policy.LOAD, policy.HOLD, policy.SWAP):
        lines.append(
            'qdo_decision{action="%s"} %d'
            % (action, 1 if m["last_action"] == action else 0)
        )
    _metric_counter(lines, "qdo_decisions_total", "Decisions taken per action.")
    for action in (policy.NONE, policy.LOAD, policy.HOLD, policy.SWAP):
        lines.append(
            'qdo_decisions_total{action="%s"} %d'
            % (action, m["decisions_total"].get(action, 0))
        )
    _metric_counter(
        lines,
        "qdo_batch_waits_total",
        "Ticks a batch-only contender waited for the busy resident to go idle.",
    )
    lines.append("qdo_batch_waits_total %d" % m["batch_waits_total"])
    _metric_gauge(
        lines,
        "qdo_interactive_demand_readable",
        "1 when the interactive demand markers were readable on the last tick.",
    )
    lines.append("qdo_interactive_demand_readable %d" % (m["interactive"] is not None))
    _metric_gauge(
        lines,
        "qdo_model_interactive_demand",
        "1 when an interactive caller asked for the model first on this lane.",
    )
    for model in arb:
        lines.append(
            'qdo_model_interactive_demand{model="%s"} %d'
            % (model, model in (m["interactive"] or ()))
        )


def _render_demand_metrics(lines, m, arb):
    """Append desired fence, in-flight, demand, and contender wait metrics."""
    _metric_gauge(
        lines,
        "qdo_fence_desired",
        "1 for a model the controller would fence at LiteLLM right now.",
    )
    for model in arb:
        lines.append(
            'qdo_fence_desired{model="%s"} %d'
            % (model, 1 if model in m["fence"] else 0)
        )
    _metric_gauge(
        lines,
        "qdo_model_in_flight",
        "In-flight requests per arbitrated model (from /api/events).",
    )
    for model in arb:
        lines.append(
            'qdo_model_in_flight{model="%s"} %d' % (model, m["inflight"].get(model, 0))
        )
    _metric_gauge(
        lines, "qdo_model_demand", "1 when an arbitrated model is demanding the card."
    )
    for model in arb:
        lines.append(
            'qdo_model_demand{model="%s"} %d' % (model, m["demand"].get(model, 0))
        )
    _metric_gauge(
        lines,
        "qdo_contender_wait_seconds",
        "How long a blocked contender has waited for the card.",
    )
    for model in arb:
        lines.append(
            'qdo_contender_wait_seconds{model="%s"} %g'
            % (model, m["waiting_seconds"].get(model, 0.0))
        )


def _render_actuation_metrics(lines, m):
    """Append swap, blocked-actuation, unload, and warm counters."""
    _metric_counter(lines, "qdo_swaps_total", "Observed/driven engine->engine swaps.")
    for key, value in sorted(m["swaps_total"].items()):
        frm, _, to = key.partition("->")
        lines.append('qdo_swaps_total{from="%s",to="%s"} %d' % (frm, to, value))
    _metric_counter(
        lines,
        "qdo_swap_blocked_no_fence_total",
        "Ticks a fair swap was authorized but blocked because the resident "
        "would not drain and no admission fence is wired (measures the phase-2 gap).",
    )
    lines.append(
        "qdo_swap_blocked_no_fence_total %d" % m["swap_blocked_no_fence_total"]
    )
    _metric_counter(
        lines,
        "qdo_admission_publication_blocked_total",
        "LOAD or SWAP actions blocked because a configured request-path publication failed.",
    )
    for action in (policy.LOAD, policy.SWAP):
        lines.append(
            'qdo_admission_publication_blocked_total{action="%s"} %d'
            % (action, m["admission_publication_blocked_total"].get(action, 0))
        )
    _metric_counter(
        lines, "qdo_unload_calls_total", "Successful llama-swap unload calls."
    )
    lines.append("qdo_unload_calls_total %d" % m["unload_calls_total"])
    _metric_counter(lines, "qdo_unload_errors_total", "Failed llama-swap unload calls.")
    lines.append("qdo_unload_errors_total %d" % m["unload_errors_total"])
    _metric_counter(lines, "qdo_warm_calls_total", "Best-effort pre-warm calls.")
    lines.append("qdo_warm_calls_total %d" % m["warm_calls_total"])


def _render_channel_metrics(lines, m):
    """Append Redis fence, lane-admit publication, and child probe counters."""
    _metric_counter(
        lines,
        "qdo_fence_redis_writes_total",
        "Successful qdo:fence:<model> SET/DEL calls (phase 2, fence.backend: litellm-redis).",
    )
    lines.append("qdo_fence_redis_writes_total %d" % m["fence_redis_writes_total"])
    _metric_counter(
        lines,
        "qdo_fence_redis_errors_total",
        "Failed qdo:fence:<model> SET/DEL calls (phase 2, fence.backend: litellm-redis).",
    )
    lines.append("qdo_fence_redis_errors_total %d" % m["fence_redis_errors_total"])
    _metric_counter(
        lines,
        "qdo_lane_admit_writes_total",
        "Successful qdo:lane:<lane>:admit publishes for this instance's lane.",
    )
    lines.append("qdo_lane_admit_writes_total %d" % m["lane_admit_writes_total"])
    _metric_counter(
        lines,
        "qdo_lane_admit_errors_total",
        "Failed qdo:lane:<lane>:admit publishes; the key expires and the "
        "LiteLLM filter falls back to admitting every lane.",
    )
    lines.append("qdo_lane_admit_errors_total %d" % m["lane_admit_errors_total"])
    _metric_counter(
        lines,
        "qdo_engine_queue_probe_errors_total",
        "Failed direct probes of a child's /metrics; each one fails open, so a "
        "rising count means the lane is being admitted blind.",
    )
    lines.append(
        "qdo_engine_queue_probe_errors_total %d" % m["engine_queue_probe_errors_total"]
    )


def _render_engine_metrics(lines, gauges):
    """Append per-model ready engine queue, capacity, and concurrency gauges."""
    _metric_gauge(
        lines,
        "qdo_engine_graphs",
        "Graphs (accepted requests) currently held by a READY engine child.",
    )
    _metric_gauge(
        lines,
        "qdo_engine_slots",
        "Admission slots for a READY engine child: scheduled requests when "
        "queued, with configured --max_num_seqs available while idle or "
        "when the executor pair is absent.",
    )
    _metric_gauge(
        lines,
        "qdo_engine_capacity",
        "Configured engine slots for a READY engine child.",
    )
    _metric_gauge(
        lines,
        "qdo_engine_concurrency",
        "Scheduled work while queued. Otherwise the last positive measured "
        "concurrency for this load, or configured capacity.",
    )
    _metric_gauge(
        lines,
        "qdo_engine_queued",
        "Graphs beyond the child's slots: measured queue depth.",
    )
    _metric_gauge(
        lines,
        "qdo_engine_graphs_completed_total",
        "Graphs the child has completed since it started; flat while graphs are "
        "held means a stalled engine (BUG-39 signature).",
    )
    for name in sorted(gauges):
        v = gauges[name]
        label = 'model="%s"' % name.replace('"', "")
        for key, metric in (
            ("graphs", "qdo_engine_graphs"),
            ("slots", "qdo_engine_slots"),
            ("capacity", "qdo_engine_capacity"),
            ("concurrency", "qdo_engine_concurrency"),
            ("queued", "qdo_engine_queued"),
            ("completed", "qdo_engine_graphs_completed_total"),
        ):
            if v.get(key) is not None:
                lines.append("%s{%s} %g" % (metric, label, float(v[key])))


def _render_lane_engine_metrics(lines):
    """Append off-cluster lane-report engine gauges from _LANE_ENGINE_VIEWS."""
    with _LANE_ENGINE_LOCK:
        lane_engines = dict(_LANE_ENGINE_VIEWS)
    _metric_gauge(
        lines,
        "qdo_lane_engine_readable",
        "1 when the lane report has usable engine figures.",
    )
    _metric_gauge(
        lines, "qdo_lane_engine_saturated", "1 when a lane report engine is saturated."
    )
    _metric_gauge(
        lines, "qdo_lane_engine_slots", "Measured engine slots from a lane report."
    )
    _metric_gauge(
        lines, "qdo_lane_engine_graphs", "Measured engine graphs from a lane report."
    )
    _metric_gauge(
        lines,
        "qdo_lane_engine_queued",
        "Measured engine queue depth from a lane report.",
    )
    for lane, view in sorted(lane_engines.items()):
        lane_label = 'lane="%s"' % lane.replace('"', "")
        lines.append("qdo_lane_engine_readable{%s} %d" % (lane_label, view["readable"]))
        if not view["readable"]:
            continue
        lines.append(
            "qdo_lane_engine_saturated{%s} %d" % (lane_label, view["saturated"])
        )
        for model, values in sorted(view["models"].items()):
            labels = '%s,model="%s"' % (lane_label, model.replace('"', ""))
            for key in ("slots", "graphs", "queued"):
                lines.append("qdo_lane_engine_%s{%s} %d" % (key, labels, values[key]))


def _render_lane_admit_metrics(lines, m, arb):
    """Append lane admit, drain, leaving, and ready gauges when published."""
    if not (LANE_NAME and m["lane_admit"]):
        return
    _metric_gauge(
        lines,
        "qdo_lane_admit",
        "1 when this lane can serve the model in the current tick: it is "
        "resident, it fits measured free VRAM, or the shortfall is "
        "measurably reclaimable from an evictable resident.",
    )
    for model, value in sorted(m["lane_admit"].items()):
        lines.append(
            'qdo_lane_admit{lane="%s",model="%s"} %d' % (LANE_NAME, model, value)
        )
    _metric_gauge(
        lines,
        "qdo_lane_drain",
        "1 while this lane is transiently draining a model for its current QDO decision.",
    )
    for model in sorted(arb):
        lines.append(
            'qdo_lane_drain{lane="%s",model="%s"} %d'
            % (LANE_NAME, model, 1 if model in m["lane_drain"] else 0)
        )
    _metric_gauge(
        lines,
        "qdo_lane_leaving",
        "1 while new calls to the model wait because this lane empties its card.",
    )
    for model in sorted(arb):
        lines.append(
            'qdo_lane_leaving{lane="%s",model="%s"} %d'
            % (LANE_NAME, model, 1 if model in m["lane_leaving"] else 0)
        )
    if m["lane_ready"] is not None:
        _metric_gauge(
            lines,
            "qdo_lane_ready",
            "1 while this lane's executor reports the model loaded and ready. "
            "Absent when the load state was not read.",
        )
        for model in sorted(set(m["lane_admit"]) | m["lane_ready"]):
            lines.append(
                'qdo_lane_ready{lane="%s",model="%s"} %d'
                % (LANE_NAME, model, 1 if model in m["lane_ready"] else 0)
            )


def _render_learned_residency_metrics(
    lines, m, arb, footprints, load_durations, min_residency, default_min_residency
):
    """Append livelock, learned footprint, load duration, and residency gauges."""
    _metric_gauge(
        lines,
        "qdo_livelock_backoff_active",
        "1 while a livelock backoff extends minimum residency.",
    )
    lines.append("qdo_livelock_backoff_active %d" % m["livelock_backoff_active"])
    _metric_gauge(
        lines,
        "qdo_model_footprint_bytes",
        "Measured sole-resident VRAM footprint in bytes; absent until learned.",
    )
    for model in arb:
        footprint = footprints.get(model)
        if footprint is not None:
            lines.append(
                'qdo_model_footprint_bytes{model="%s"} %g' % (model, footprint)
            )
    _metric_gauge(
        lines,
        "qdo_model_load_seconds",
        "Measured starting->ready load duration in seconds; absent until observed.",
    )
    for model in arb:
        measured = load_durations.get(model)
        if measured is not None:
            lines.append('qdo_model_load_seconds{model="%s"} %g' % (model, measured))
    _metric_gauge(
        lines,
        "qdo_effective_min_residency_seconds",
        "Eviction protection now in force per model: load-cost multiplier x "
        "measured load seconds, floored at minResidencySeconds and capped at "
        "maxResidencySeconds (the floor itself while unmeasured).",
    )
    for model in arb:
        lines.append(
            'qdo_effective_min_residency_seconds{model="%s"} %g'
            % (model, min_residency.get(model, default_min_residency))
        )


def _render_vram_fit_metrics(lines, vram_fit, arb):
    """Append free VRAM, would-fit, and would-evict gauges when available."""
    if not (vram_fit and vram_fit.available and vram_fit.free_bytes is not None):
        return
    _metric_gauge(
        lines,
        "qdo_free_vram_bytes",
        "Free VRAM in bytes on the card (capacity - used).",
    )
    lines.append("qdo_free_vram_bytes %g" % vram_fit.free_bytes)
    _metric_gauge(
        lines,
        "qdo_would_fit",
        "1 if the model fits or would fit in free VRAM (with eviction if needed).",
    )
    for model in arb:
        val = vram_fit.would_fit.get(model, 0)
        lines.append('qdo_would_fit{model="%s"} %d' % (model, val))
    _metric_gauge(
        lines,
        "qdo_would_evict",
        "1 for a resident model that would need to be evicted to fit the demanded model.",
    )
    for model in arb:
        val = vram_fit.would_evict.get(model, 0)
        lines.append('qdo_would_evict{model="%s"} %d' % (model, val))


def _render_vram_metrics(lines, m, arb):
    """Append local card VRAM signal, freshness, usage, and fit metrics."""
    vram = m["vram"]
    _metric_gauge(
        lines,
        "qdo_vram_signal_available",
        "1 when the cgroup-dmem/xe-vram-exporter VRAM signal is readable.",
    )
    lines.append("qdo_vram_signal_available %d" % (1 if vram["available"] else 0))
    _metric_gauge(
        lines,
        "qdo_vram_signal_stale",
        "1 when the VRAM value is older than one bounded read plus two ticks.",
    )
    lines.append(
        "qdo_vram_signal_stale %d"
        % (1 if vram.get("state") in ("stale", "expired") else 0)
    )
    if vram.get("age_seconds") is not None:
        _metric_gauge(
            lines,
            "qdo_vram_signal_age_seconds",
            "Age of the last measured VRAM value at the last tick.",
        )
        lines.append("qdo_vram_signal_age_seconds %g" % vram["age_seconds"])
    _metric_counter(
        lines, "qdo_vram_read_failures_total", "Failed out-of-band VRAM reads."
    )
    lines.append("qdo_vram_read_failures_total %d" % (vram.get("failures_total") or 0))
    if not vram["available"]:
        return
    _metric_gauge(
        lines,
        "qdo_vram_used_bytes",
        "VRAM used on the card (mirror of xe_vram_used_bytes sum).",
    )
    lines.append("qdo_vram_used_bytes %g" % vram["used"])
    _metric_gauge(
        lines,
        "qdo_vram_capacity_bytes",
        "VRAM capacity on the card (mirror of xe_vram_capacity_bytes).",
    )
    lines.append("qdo_vram_capacity_bytes %g" % vram["capacity"])
    _metric_gauge(
        lines,
        "qdo_vram_headroom_bytes",
        "capacity - used; free VRAM the card can still admit.",
    )
    lines.append("qdo_vram_headroom_bytes %g" % vram["headroom"])
    _metric_gauge(
        lines,
        "qdo_vram_spill_suspected",
        "1 when used exceeds capacity*threshold (xe spill / ~16x collapse).",
    )
    lines.append("qdo_vram_spill_suspected %d" % (1 if vram["spill_suspected"] else 0))
    _render_vram_fit_metrics(lines, m.get("vram_fit"), arb)


def _render_pool_placement_metrics(lines, lanes, arb, pool):
    """Append pool free bytes, per-lane fit, and preferred lane gauges."""
    _metric_gauge(
        lines, "qdo_pool_lane_free_bytes", "Measured free VRAM per pooled device."
    )
    for lane in lanes:
        if lane in pool.free_bytes:
            lines.append(
                'qdo_pool_lane_free_bytes{lane="%s"} %g' % (lane, pool.free_bytes[lane])
            )
    _metric_gauge(
        lines,
        "qdo_pool_model_fits",
        "1 when a model's measured footprint currently fits that card's measured free VRAM.",
    )
    for lane in lanes:
        for model in arb:
            lines.append(
                'qdo_pool_model_fits{lane="%s",model="%s"} %d'
                % (lane, model, pool.fits.get(lane, {}).get(model, 0))
            )
    _metric_gauge(
        lines,
        "qdo_pool_preferred_lane",
        "1 for the card with the most measured free VRAM among those that fit the model.",
    )
    for lane in lanes:
        for model in arb:
            lines.append(
                'qdo_pool_preferred_lane{lane="%s",model="%s"} %d'
                % (lane, model, 1 if pool.preferred.get(model) == lane else 0)
            )


def _render_pool_metrics(lines, arb, pool, pool_readings):
    """Append cross-device pool observability and placement gauges."""
    if not POOL_LANES:
        return
    lanes = sorted(lane["name"] for lane in POOL_LANES if lane.get("name"))
    _metric_gauge(
        lines,
        "qdo_pool_lane_signal_available",
        "1 when a pooled device's measured VRAM signal is readable (ADR-0062).",
    )
    for lane in lanes:
        lines.append(
            'qdo_pool_lane_signal_available{lane="%s"} %d'
            % (lane, 1 if lane in pool.free_bytes else 0)
        )
    _metric_gauge(
        lines,
        "qdo_pool_lane_reachable",
        "1 when a pooled device's declared measurement source answered.",
    )
    for lane in lanes:
        reachable = pool_readings.get(lane, {}).get("reachable")
        if reachable is not None:
            lines.append(
                'qdo_pool_lane_reachable{lane="%s"} %d' % (lane, 1 if reachable else 0)
            )
    _metric_gauge(
        lines,
        "qdo_pool_lane_used_bytes",
        "Measured VRAM in use per pooled device; absent when the source "
        "reports no byte count (never a false zero).",
    )
    for lane in lanes:
        used = pool_readings.get(lane, {}).get("used")
        if used is not None:
            lines.append('qdo_pool_lane_used_bytes{lane="%s"} %g' % (lane, used))
    _metric_gauge(
        lines,
        "qdo_pool_lane_loaded_models",
        "Models the pooled device currently reports as loaded.",
    )
    for lane in lanes:
        loaded = pool_readings.get(lane, {}).get("loaded")
        if loaded is not None:
            lines.append('qdo_pool_lane_loaded_models{lane="%s"} %d' % (lane, loaded))
    _render_pool_placement_metrics(lines, lanes, arb, pool)


class Controller:
    def __init__(self, config: policy.QdoConfig):
        """Initialise cross-tick state, metrics, and caches."""
        self.config = config
        self.lock = threading.Lock()
        # Cross-tick residency/wait/livelock/demand memory.
        self.resident = None
        self.resident_since = None
        self.waiting_since = {}
        self.recent_swaps = []
        self.livelock_until = None
        self.handover = None
        self.drain_hold = None
        self.model_max_id = {}
        self.engine_concurrency = {}
        self.engine_ready_since = None
        self.global_max_id = 0
        self.last_demand_at = {}
        self.baseline_done = False
        # Phase-2 fence.backend=litellm-redis: models currently SET in Redis,
        # so the next tick knows which keys to DEL when they drop out.
        self.fenced = frozenset()
        self.footprints = {}
        self.footprint_candidates = {}
        self.footprint_last_probe = {}
        # Measured load cost: model -> observed starting->ready seconds, and the
        # in-progress load starts it is derived from. Learned exactly like a
        # footprint, so eviction protection scales with what a reload costs
        # instead of one flat number for a 20 GB engine and a 3 GB tagger.
        self.load_durations = {}
        self.load_started = {}
        self.min_residency = policy.compute_min_residency(config, {})
        # Cross-device pool view, refreshed no faster than the exporter scrape.
        self.pool = policy.PoolPlacement()
        self.pool_readings = {}
        self.pool_last_read = None
        self.vram_reader = VramReader()
        self.learn_observation = None
        # Per-model load time: co-residents arrive on different ticks, so the
        # single resident_since above cannot say which resident is still young.
        self.residency_started = {}
        self.catalogue = []
        self.catalogue_last_read = None
        # Counters + last-decision gauges for the metrics endpoint.
        self._probe_failure_logged = {}
        self.engine_gauges = {}
        self.metrics = _initial_controller_metrics()
        self.startup_caches_restored = False

    # ---- observation -------------------------------------------------------

    def _observe_resident(self, running_states, now):
        """Derive the current resident from llama-swap running states."""
        arb = self.config.arbitrated
        ready = [m for m, s in running_states.items() if m in arb and s in READY_STATES]
        incoming = [
            m for m, s in running_states.items() if m in arb and s in INCOMING_STATES
        ]
        if self.config.co_residency_enabled and (ready or incoming):
            # Future acting mode: victim is strictly lowest priority across
            # ready and incoming; readiness never outranks policy priority.
            new_resident = min(ready + incoming, key=lambda m: (arb[m].priority, m))
        elif ready:
            new_resident = self.resident if self.resident in ready else sorted(ready)[0]
        elif incoming:
            new_resident = (
                self.resident if self.resident in incoming else sorted(incoming)[0]
            )
        else:
            new_resident = None

        if new_resident != self.resident:
            # Count an engine->engine transition as a swap for livelock detection
            # (covers both reactive llama-swap swaps and controller-driven ones).
            if self.resident is not None and new_resident is not None:
                self._record_swap(now)
            self.resident = new_resident
            self.resident_since = now if new_resident is not None else None
            # Stability evidence never crosses a residency transition.
            self.footprint_candidates.clear()
            self.footprint_last_probe.clear()
        return new_resident

    def _learn_load_duration(self, running, now):
        """Learn each engine's load cost from its own starting->ready edge.

        Lazy and observational, like footprint learning: the value is whatever
        the last observed load actually cost, so a warm-cache reload recalibrates
        it downwards and no per-model constant exists anywhere. A load that never
        reaches ready (evicted or wedged mid-load) yields no measurement at all.
        """
        for model, state in running.items():
            if model not in self.config.arbitrated:
                continue
            if state in INCOMING_STATES:
                self.load_started.setdefault(model, now)
            elif state in READY_STATES:
                started = self.load_started.pop(model, None)
                measured = None if started is None else now - started
                if measured is None or not math.isfinite(measured) or measured <= 0:
                    continue
                with self.lock:
                    self.load_durations[model] = measured
                self._persist_load_duration(model, measured)
        for model in list(self.load_started):
            if model not in running:
                del self.load_started[model]

    def _persist_load_duration(self, model, measured):
        """Write the measured load duration to this lane's Redis key so a restart restores it."""
        if not FENCE_REDIS_HOST or not LANE_NAME:
            return
        try:
            redis_set_load_seconds(LANE_NAME, model, measured)
        except Exception as exc:  # noqa: BLE001 — learning must not crash a tick
            print(
                "WARNING: load duration persist failed for %s: %r" % (model, exc),
                flush=True,
            )

    def _observe_residency_ages(self, residents, now):
        """Track when each resident arrived; departures drop out immediately."""
        for model in residents:
            self.residency_started.setdefault(model, now)
        for model in list(self.residency_started):
            if model not in residents:
                del self.residency_started[model]
        return dict(self.residency_started)

    def _record_swap(self, now):
        self.recent_swaps.append(now)
        window_start = now - self.config.livelock_window_seconds
        self.recent_swaps = [t for t in self.recent_swaps if t >= window_start]
        if policy.detect_livelock(self.recent_swaps, now, self.config):
            self.livelock_until = now + self.config.livelock_backoff_seconds

    def _routed_demand(self, residents):
        """Skipped-leg demand from the LiteLLM first hop for models this card
        does not hold; an unreadable key reads as no demand, as before it existed."""
        if not FENCE_REDIS_HOST or not LANE_NAME:
            return frozenset()
        try:
            return redis_routed_demand(
                LANE_NAME, [m for m in self.config.arbitrated if m not in residents]
            )
        except Exception as exc:  # noqa: BLE001 — the request-path counts still drive demand
            print("WARNING: routed demand unreadable: %r" % (exc,), flush=True)
            return frozenset()

    def _interactive_demand(self):
        """Interactive first-choice demand per model; None keeps class-blind arbitration."""
        if not FENCE_REDIS_HOST or not LANE_NAME:
            return None
        try:
            return redis_interactive_demand(LANE_NAME, list(self.config.arbitrated))
        except (OSError, RuntimeError, ValueError) as exc:
            print(
                "WARNING: interactive demand unreadable, arbitrating class-blind: %r"
                % (exc,),
                flush=True,
            )
            return None

    def _update_demand(self, rows, inflight, now, routed=frozenset()):
        """Recompute per-model demand from activity rows, inflight counts and routed models."""
        arb = self.config.arbitrated
        ids = [r["id"] for r in rows if "id" in r]
        max_id = max(ids) if ids else 0
        if max_id and max_id < self.global_max_id:
            # llama-swap restarted; sqlite ids reset.
            self.model_max_id = {}
            self.global_max_id = 0
        for row in rows:
            model = row.get("model")
            rid = row.get("id")
            if model is None or rid is None:
                continue
            if rid > self.model_max_id.get(model, -1):
                self.model_max_id[model] = rid
                if self.baseline_done:
                    self.last_demand_at[model] = now
        self.global_max_id = max(self.global_max_id, max_id)
        if not self.baseline_done:
            # First poll seeds baselines only; do not treat history as demand.
            self.baseline_done = True

        demand = {}
        for model in arb:
            if inflight.get(model, 0) > 0 or model in routed:
                self.last_demand_at[model] = now
            last = self.last_demand_at.get(model)
            demand[model] = 1 if (last is not None and now - last <= DEMAND_TTL) else 0
        return demand

    def _update_waiting(self, demand, now):
        arb = self.config.arbitrated
        for model in arb:
            contending = model != self.resident and demand.get(model, 0) > 0
            if contending:
                self.waiting_since.setdefault(model, now)
            else:
                self.waiting_since.pop(model, None)

    # ---- one control tick --------------------------------------------------

    def _poll_tick_inputs(self):
        """Poll running states, engine queue, activity rows, and inflight counts."""
        t0 = time.monotonic()
        running_entries = [
            e for e in fetch_json("/running").get("running", []) if e.get("model")
        ]
        running = {e["model"]: e.get("state") for e in running_entries}
        measured_at = time.time()
        engine_queue = self._probe_engine_queue(running_entries)
        exporter_time = engine_queue.get("measured_at", measured_at)
        measured_at = (
            min(measured_at, exporter_time) if exporter_time is not None else None
        )
        page = fetch_json("/api/metrics/activity?limit=%d" % ACTIVITY_PAGE_LIMIT)
        rows = page.get("data") or []
        inflight = {}
        for entry in fetch_inflight_snapshot():
            model = entry.get("model")
            if model:
                inflight[model] = inflight.get(model, 0) + 1
        return running, engine_queue, measured_at, rows, inflight, time.monotonic() - t0

    def _build_tick_state(self, running, rows, inflight, now):
        """Update residency, demand, and wait tracking and return tick state plus VRAM."""
        if self.livelock_until is not None and now >= self.livelock_until:
            self.livelock_until = None
        resident = self._observe_resident(running, now)
        residents = frozenset(
            model
            for model, status in running.items()
            if model in self.config.arbitrated
            and status in READY_STATES + INCOMING_STATES
        )
        demand = self._update_demand(
            rows, inflight, now, self._routed_demand(residents)
        )
        self._update_waiting(demand, now)
        resident_since = self._observe_residency_ages(residents, now)
        state = policy.QdoState(
            now=now,
            resident=resident,
            residents=residents,
            resident_since=self.resident_since,
            inflight={m: inflight.get(m, 0) for m in self.config.arbitrated},
            demand=demand,
            waiting_since=dict(self.waiting_since),
            livelock_until=self.livelock_until,
            interactive=self._interactive_demand(),
        )
        # Non-blocking: the vram-reader thread owns every Prometheus call.
        vram_read = self.vram_reader.snapshot()
        vram = compute_vram_view(
            vram_read["used"], vram_read["capacity"], VRAM_SPILL_THRESHOLD
        )
        for key in ("state", "age_seconds", "error", "failures_total"):
            vram[key] = vram_read[key]
        return resident, state, resident_since, vram

    def tick(self):
        """Run one observe-decide-actuate-publish control cycle."""
        running, engine_queue, measured_at, rows, inflight, poll_seconds = (
            self._poll_tick_inputs()
        )
        now = time.monotonic()
        resident, state, resident_since, vram = self._build_tick_state(
            running, rows, inflight, now
        )
        min_residency = policy.compute_min_residency(
            self.config, dict(self.load_durations)
        )
        with self.lock:
            self.min_residency = min_residency
        ready = {model for model, status in running.items() if status in READY_STATES}
        if not policy.handover_open(self.handover, state, ready):
            self.handover = None
        d0 = time.monotonic()
        decision = policy.decide(
            state, self.config, vram, self.footprints, min_residency
        )
        decide_seconds = time.monotonic() - d0
        self.drain_hold = policy.next_drain_hold(
            self.drain_hold,
            decision,
            state.residents,
            now,
            self.config.drain_hold_seconds,
        )
        vram_fit = policy.compute_vram_fit(state, self.config, vram, self.footprints)
        # Publish every configured request-path safety channel before actuation.
        # Footprint and pool probes are observational and may cross the site
        # link; they run on the vram-reader thread, never inside a tick.
        lane_published = self._publish_lane_admit(
            state,
            resident_since,
            vram,
            now,
            min_residency,
            decision,
            engine_queue,
            running,
            measured_at,
        )
        fence_published = self._actuate_fence(decision)
        # No configured publisher preserves the pre-publication controller
        # mode. Once a channel is configured, however, its failure blocks.
        admission_ready = all(
            r for r in (lane_published, fence_published) if r is not None
        )
        self._actuate(decision, state, vram, admission_ready)
        self._publish(
            decision, state, poll_seconds, decide_seconds, now, vram, vram_fit
        )
        self._observe_catalogue(now)
        self._restore_startup_caches_once()
        self._learn_load_duration(running, now)
        with self.lock:
            self.learn_observation = (dict(running), resident, now, self.resident_since)

    def observe_out_of_band(self, now):
        """Footprint and pool probes on the reader thread, from the last tick's view."""
        with self.lock:
            observation = self.learn_observation
            self.learn_observation = None
        if observation is not None and now - observation[2] <= vram_fresh_seconds():
            self._learn_footprint(*observation)
        self._refresh_pool(now)

    def _refresh_pool(self, now):
        """Recompute the cross-card fit view, throttled to the scrape interval.

        Observational by design: QDO holds no lock and is not in the request
        path, so this publishes WHERE each model measurably fits rather than
        sending it there. Cross-card actuation waits for the routing layer.
        """
        if not POOL_LANES:
            return
        if (
            self.pool_last_read is not None
            and now - self.pool_last_read < VRAM_SCRAPE_INTERVAL_SECONDS
        ):
            return
        self.pool_last_read = now
        readings = read_pool_lanes()
        lane_free = pool_free_bytes(readings)
        footprints_by_lane = {}
        if FENCE_REDIS_HOST:
            for lane, free_bytes in lane_free.items():
                if free_bytes is None:
                    continue
                lane_footprints = {}
                for model in self.config.arbitrated:
                    try:
                        value = (
                            self.footprints.get(model)
                            if lane == LANE_NAME
                            else redis_get_footprint(lane, model)
                        )
                        if value is not None:
                            lane_footprints[model] = value
                    except Exception as exc:  # noqa: BLE001 — unknown is safe
                        print(
                            "WARNING: pool footprint cache unavailable for %s: %r"
                            % (lane, exc),
                            flush=True,
                        )
                        break
                footprints_by_lane[lane] = lane_footprints
        placement = policy.compute_pool_placement(
            lane_free,
            sorted(self.config.arbitrated),
            footprints_by_lane,
            self.config.vram_headroom_bytes,
        )
        with self.lock:
            self.pool = placement
            self.pool_readings = readings

    def await_first_catalogue(self, bound=None):
        """Block until the lane catalogue is observed or *bound* expires."""
        if not LANE_ADMIT_ENABLED or not LANE_NAME or not FENCE_REDIS_HOST:
            return None
        bound = CATALOGUE_STARTUP_WAIT_SECONDS if bound is None else bound
        started = time.monotonic()
        deadline = started + bound
        last_error = "empty catalogue"
        while not STOP.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                catalogue = fetch_catalogue(timeout=min(HTTP_TIMEOUT, remaining))
            except Exception as exc:  # startup must still reach the tick loop
                last_error = exc
            else:
                if STOP.is_set():
                    return False
                if catalogue:
                    self.catalogue = catalogue
                    self.catalogue_last_read = time.monotonic()
                    print(
                        "qdo: lane catalogue observed (%d models) after %.1fs"
                        % (len(catalogue), self.catalogue_last_read - started),
                        flush=True,
                    )
                    return True
                last_error = "empty catalogue"
            remaining = deadline - time.monotonic()
            if remaining > 0:
                STOP.wait(min(POLL_INTERVAL, remaining))
        if not STOP.is_set():
            print(
                "qdo: lane catalogue not observed after %ss (%r), "
                "ticking without a lane envelope" % (bound, last_error),
                flush=True,
            )
        return False

    def _refresh_catalogue(self, now):
        if (
            self.catalogue_last_read is None
            or now - self.catalogue_last_read >= CATALOGUE_REFRESH_SECONDS
        ):
            self.catalogue = fetch_catalogue()
            self.catalogue_last_read = now
        return self.catalogue

    def _observe_catalogue(self, now):
        """Refresh after safety publication; retain the last proven list on error."""
        try:
            self._refresh_catalogue(now)
        except Exception as exc:  # noqa: BLE001 — stale is safer than blocking a tick
            print("WARNING: catalogue refresh failed: %r" % exc, flush=True)

    def _note_probe_failure(self, name, exc):
        """Rate-limited visibility. A silent fail-open was how the /upstream
        429 hid for an hour: the envelope read engine_queue=null and nothing
        said why."""
        now = time.monotonic()
        last = self._probe_failure_logged.get(name, 0.0)
        if now - last >= 60.0:
            self._probe_failure_logged[name] = now
            print("engine-queue probe failed for %s: %r" % (name, exc), flush=True)
        with self.lock:
            self.metrics["engine_queue_probe_errors_total"] += 1

    def _probe_child_metrics(self, name, port):
        """Read graphs and completed from a single child's metrics endpoint."""
        try:
            with urllib.request.urlopen(
                child_metrics_url(BASE_URL, port),
                timeout=ENGINE_QUEUE_PROBE_TIMEOUT,
            ) as resp:
                text = resp.read().decode("utf-8", "replace")
                return parse_current_graphs(text), parse_graphs_completed(text)
        except Exception as exc:  # noqa: BLE001 — telemetry must not crash a tick
            self._note_probe_failure(name, exc)
            return None, None

    def _sync_ready_engines(self, ready_models, poll_time):
        """Track ready arrival times and drop held concurrency for non-ready models."""
        if self.engine_ready_since is None:
            # First-poll residents have no observed ready boundary.
            self.engine_ready_since = dict.fromkeys(ready_models)
        else:
            self.engine_ready_since = {
                name: self.engine_ready_since.get(name, poll_time)
                for name in ready_models
            }
        self.engine_concurrency = {
            name: value
            for name, value in self.engine_concurrency.items()
            if name in ready_models
        }

    def _probe_exporter_metrics(self):
        """Fetch the lane stats-exporter metrics text and its request send time."""
        exporter_text = ""
        exporter_sent = time.time()
        try:
            with urllib.request.urlopen(
                exporter_metrics_url(BASE_URL, ENGINE_QUEUE_EXPORTER_PORT),
                timeout=ENGINE_QUEUE_PROBE_TIMEOUT,
            ) as resp:
                exporter_text = resp.read().decode("utf-8", "replace")
        except Exception as exc:  # noqa: BLE001 — an absent pair falls back, never crashes
            self._note_probe_failure("lane-exporter", exc)
        return exporter_text, exporter_sent

    def _probe_ready_engine_entry(
        self, entry, exporter_text, exporter_sent, sample_times
    ):
        """Build one ready child's raw queue input dictionary, or None if unparseable."""
        name = entry["model"]
        cmd = entry.get("cmd") or ""
        slots = parse_max_num_seqs(cmd)
        port = parse_rest_port(cmd)
        measured = parse_executor_capacity(
            exporter_text, name, ENGINE_QUEUE_EXPORTER_MAX_STALE_SECONDS
        )
        if slots is None or port is None:
            return None
        graphs, completed = self._probe_child_metrics(name, port)
        kv_usage = parse_kv_usage(
            exporter_text, name, ENGINE_QUEUE_EXPORTER_MAX_STALE_SECONDS
        )
        sample_time = None
        if measured is not None or kv_usage is not None:
            age = _labelled_gauge(
                exporter_text, "llamaswap_ovms_executor_sample_age_seconds", name
            )
            sample_time = exporter_count_time(exporter_sent, age)
            sample_times.append(sample_time)
        ready_since = self.engine_ready_since[name]
        return {
            "graphs": graphs,
            "slots": slots,
            "completed": completed,
            "measured": measured,
            "kv_usage": kv_usage,
            "held_concurrency": self.engine_concurrency.get(name),
            "use_measured_concurrency": ready_since is None
            or (sample_time is not None and sample_time > ready_since),
        }

    def _probe_engine_queue(self, running_entries):
        """Measure per-engine queue depth for READY children only.

        Metrics ride llama-swap's /upstream/{model}/metrics proxy, which routes
        to the loaded child. Only READY models are probed: the proxy path
        triggers a swap-in for absent models, and telemetry must NEVER wake a
        model (the admission rule that produced hour-long hangs when violated).
        Every failure is fail-open — an unreadable engine contributes nothing.

        The lane's stats-exporter republishes the OVMS executor's own
        {All, Scheduled} pair. A fresh pair measures queued work, and a
        nonempty queue reveals concurrency for this load of the model.
        """
        poll_time = time.time()
        ready_entries = [e for e in running_entries if e.get("state") in READY_STATES]
        self._sync_ready_engines({e["model"] for e in ready_entries}, poll_time)
        models = {}
        if ENGINE_QUEUE_SOURCE != "llamaswap":
            return compute_engine_queue_view(
                models, ENGINE_QUEUE_ALLOWANCE, ENGINE_QUEUE_ALLOWANCE_RATIO
            )
        exporter_text, exporter_sent = self._probe_exporter_metrics()
        sample_times = []
        for entry in ready_entries:
            probed = self._probe_ready_engine_entry(
                entry, exporter_text, exporter_sent, sample_times
            )
            if probed is not None:
                models[entry["model"]] = probed
        view = compute_engine_queue_view(
            models, ENGINE_QUEUE_ALLOWANCE, ENGINE_QUEUE_ALLOWANCE_RATIO
        )
        # A stall closes slots for this sample without replacing the last
        # positive concurrency estimate needed once the engine drains.
        self.engine_concurrency.update(
            (name, entry["concurrency"])
            for name, entry in view["models"].items()
            if entry["concurrency_basis"] == "measured" and entry["concurrency"] > 0
        )
        if sample_times:
            view["measured_at"] = (
                min(sample_times) if all(t is not None for t in sample_times) else None
            )
        with self.lock:
            self.engine_gauges = {
                name: {
                    "graphs": v.get("graphs"),
                    "slots": v.get("slots"),
                    "capacity": v.get("capacity"),
                    "concurrency": v.get("concurrency"),
                    "queued": v.get("queued"),
                    "completed": (models.get(name) or {}).get("completed"),
                }
                for name, v in (view.get("models") or {}).items()
            }
        return view

    def _build_lane_admit_state(
        self, state, resident_since, vram, now, min_residency, decision, running
    ):
        """Derive this tick's lane admit table, drain, leaving, and ready lists."""
        if not self.catalogue:
            raise RuntimeError("lane catalogue has not been observed yet")
        table = policy.compute_lane_admit(
            residents=state.residents,
            resident_since=resident_since,
            now=now,
            footprints=dict(self.footprints),
            free_bytes=vram["headroom"] if vram.get("available") else None,
            headroom_bytes=self.config.vram_headroom_bytes,
            min_residency=min_residency,
            catalogue=list(self.catalogue),
            priorities={
                model: item.priority for model, item in self.config.arbitrated.items()
            },
            allowed_sets=self.config.co_residency_allowed_sets,
        )
        drain = policy.compute_lane_drain(decision, self.handover)
        # Observe mode unloads nothing, so no call may wait for an unload.
        leaving = (
            policy.compute_lane_leaving(
                decision,
                self.handover,
                self.drain_hold,
                now,
                self.config.drain_hold_seconds,
            )
            if ENFORCE
            else []
        )
        ready = (
            None
            if running is None
            else sorted(m for m, s in running.items() if s in READY_STATES)
        )
        return table, drain, leaving, ready

    def _publish_lane_admit(
        self,
        state,
        resident_since,
        vram,
        now,
        min_residency,
        decision,
        engine_queue=None,
        running=None,
        measured_at=None,
    ):
        """Publish THIS lane's capacity table and transient drain decision.

        One lane per instance, so adding a card is one more QDO release and no
        model configuration anywhere. Every failure path leaves the key to
        expire, and an absent key is admit-everything at the consumer. The v2
        envelope keeps measured capacity separate from the drain set: during
        SWAP, and after the unload until the target is ready, only this physical
        lane stops receiving the leaving model while other lanes stay available.
        Legacy flat tables remain readable by the consumer during rollout. `ready` is the
        measured load state from this tick's `/running` read, not an admission:
        `models` says what the lane can serve by loading, `ready` what it has
        loaded. None means the load state was not read. `vram` names the state,
        age and last read error of the VRAM value behind `free_bytes`.
        """
        if not LANE_ADMIT_ENABLED:
            return None
        if not LANE_NAME or not FENCE_REDIS_HOST:
            return False
        try:
            table, drain, leaving, ready = self._build_lane_admit_state(
                state, resident_since, vram, now, min_residency, decision, running
            )
            payload = _lane_admit_payload(
                table, ready, drain, leaving, vram, engine_queue, measured_at
            )
            redis_set_lane_admit(LANE_NAME, json.dumps(payload, sort_keys=True))
            with self.lock:
                self.metrics["lane_admit"] = table
                self.metrics["lane_drain"] = set(drain)
                self.metrics["lane_leaving"] = set(leaving)
                self.metrics["lane_ready"] = None if ready is None else set(ready)
                self.metrics["lane_admit_writes_total"] += 1
            return True
        except Exception as exc:  # noqa: BLE001 — publishing must not crash a tick
            with self.lock:
                self.metrics["lane_admit_errors_total"] += 1
            print("lane admit publish failed: %r" % exc, flush=True)
            return False

    def _footprint_eligible(self, running, resident, now, resident_since=None):
        """Return True when state and scrape spacing allow a footprint probe."""
        if resident_since is None:
            resident_since = self.resident_since
        loaded = [
            model
            for model, state in running.items()
            if state in READY_STATES + INCOMING_STATES
        ]
        return bool(
            FENCE_REDIS_HOST
            and LANE_NAME
            and VRAM_SOURCE == "prometheus"
            and PROMETHEUS_URL
            and resident is not None
            and running.get(resident) in READY_STATES
            and loaded == [resident]
            and resident_since is not None
            and now - resident_since >= VRAM_SCRAPE_INTERVAL_SECONDS
            and now - self.footprint_last_probe.get(resident, float("-inf"))
            >= VRAM_SCRAPE_INTERVAL_SECONDS
        )

    def _learn_footprint(self, running, resident, now, resident_since=None):
        """Persist only fresh, stable, sole-resident pod measurements."""
        if resident_since is None:
            resident_since = self.resident_since
        if not self._footprint_eligible(running, resident, now, resident_since):
            return
        try:
            # Record the attempt BEFORE the call so a Prometheus outage still
            # throttles to the scrape interval instead of re-probing every tick.
            self.footprint_last_probe[resident] = now
            measured = _prometheus_single_vector(VRAM_FOOTPRINT_QUERY)
            if self.resident_since != resident_since:
                # Residency changed during the probe: the value has no owner.
                self.footprint_candidates.pop(resident, None)
                return
            if measured is None or not math.isfinite(measured) or measured <= 0:
                self.footprint_candidates.pop(resident, None)
                return
            if measured < FOOTPRINT_MIN_BYTES:
                # Fail closed on an implausibly small reading: keep whatever
                # footprint is already known rather than persisting a value that
                # would let fit admission overcommit the card.
                print(
                    "footprint probe for %s implausible: %.0f B < floor %.0f B "
                    "— per-pod attribution degraded, not learning"
                    % (resident, measured, FOOTPRINT_MIN_BYTES),
                    flush=True,
                )
                self.footprint_candidates.pop(resident, None)
                return
            cached = self.footprints.get(resident)
            if cached is not None and _values_stable(
                cached, measured, FOOTPRINT_STABILITY_TOLERANCE
            ):
                self.footprint_candidates.pop(resident, None)
                return
            candidate = self.footprint_candidates.get(resident)
            if candidate is None or not _values_stable(
                candidate[0], measured, FOOTPRINT_STABILITY_TOLERANCE
            ):
                self.footprint_candidates[resident] = (measured, now)
                return
            if now - candidate[1] < VRAM_SCRAPE_INTERVAL_SECONDS:
                return
            redis_set_footprint(LANE_NAME, resident, measured)
            with self.lock:
                self.footprints[resident] = measured
            self.footprint_candidates.pop(resident, None)
        except Exception as exc:  # noqa: BLE001 — learning must not crash a tick
            print(
                "WARNING: footprint learn failed for %s: %r" % (resident, exc),
                flush=True,
            )

    def load_footprints(self):
        if not FENCE_REDIS_HOST or not LANE_NAME:
            print(
                "WARNING: footprint cache unavailable: Redis host or lane is not configured; "
                "learning remains safely disabled",
                flush=True,
            )
            return
        for model in self.config.arbitrated:
            try:
                value = redis_get_footprint(LANE_NAME, model)
                if value is not None:
                    self.footprints[model] = value
            except Exception as exc:  # noqa: BLE001 — unknown is the safe fallback
                print(
                    "WARNING: footprint cache unavailable: %r; "
                    "learning remains safely disabled" % (exc,),
                    flush=True,
                )
                return

    def restore_load_durations(self):
        """Reload measured load costs so a restart keeps protecting by cost."""
        if not FENCE_REDIS_HOST or not LANE_NAME:
            return
        for model in self.config.arbitrated:
            try:
                value = redis_get_load_seconds(LANE_NAME, model)
                if value is not None:
                    self.load_durations[model] = value
            except Exception as exc:  # noqa: BLE001 — unmeasured is the safe fallback
                print(
                    "WARNING: load duration cache unavailable: %r; "
                    "residency falls back to the flat floor" % (exc,),
                    flush=True,
                )
                return
        self.min_residency = policy.compute_min_residency(
            self.config, dict(self.load_durations)
        )

    def _restore_startup_caches_once(self):
        """Restore observational Redis caches only after safety publication.

        The first tick must get the first chance at the short-lived lane/fence
        keys. Cache reads are useful but never authorize actuation and may wait
        on the cross-site Redis path, so they run once after that opportunity.
        """
        if self.startup_caches_restored:
            return
        self.startup_caches_restored = True
        self.load_footprints()
        self.restore_load_durations()

    def _actuate_fence(self, decision):
        # Independent of ENFORCE: qdo_fence_desired is already exported
        # regardless of enforce, and the fence is a separate actuation channel
        # from the unload/warm calls _actuate drives. Pure no-op when backend
        # is not litellm-redis (the default) — never opens a socket.
        if FENCE_BACKEND == "none":
            return None
        if FENCE_BACKEND != "litellm-redis":
            print(
                "fence publication blocked: unknown backend %r" % FENCE_BACKEND,
                flush=True,
            )
            return False
        sets, dels = fence_redis_ops(decision.fence, self.fenced)
        published = True
        for model in sets:
            try:
                redis_set_fence(model)
                with self.lock:
                    self.metrics["fence_redis_writes_total"] += 1
            except Exception as exc:  # noqa: BLE001 — fence writes must not crash the loop
                published = False
                with self.lock:
                    self.metrics["fence_redis_errors_total"] += 1
                print("fence set failed for %s: %r" % (model, exc), flush=True)
        for model in dels:
            try:
                redis_clear_fence(model)
                with self.lock:
                    self.metrics["fence_redis_writes_total"] += 1
            except Exception as exc:  # noqa: BLE001 — fence writes must not crash the loop
                published = False
                with self.lock:
                    self.metrics["fence_redis_errors_total"] += 1
                print("fence clear failed for %s: %r" % (model, exc), flush=True)
        self.fenced = decision.fence
        return published

    def _actuate(self, decision, state, vram, admission_ready):
        """Execute the decided action: unload, warm, or skip."""
        if not ENFORCE:
            return
        if decision.action in (policy.LOAD, policy.SWAP) and not admission_ready:
            with self.lock:
                self.metrics["admission_publication_blocked_total"][
                    decision.action
                ] += 1
            print(
                "actuation blocked: no configured admission publication completed",
                flush=True,
            )
            return
        if decision.action == policy.SWAP:
            if decision.ready_to_unload:
                print(swap_unload_line(decision, state, vram), flush=True)
                try:
                    unload_model(decision.evict)
                    self.drain_hold = None
                    self.handover = policy.Handover(
                        leaving=decision.evict,
                        target=decision.target,
                        until=time.monotonic()
                        + self._handover_seconds(decision.target),
                    )
                    with self.lock:
                        self.metrics["unload_calls_total"] += 1
                        key = "%s->%s" % (decision.evict, decision.target)
                        self.metrics["swaps_total"][key] = (
                            self.metrics["swaps_total"].get(key, 0) + 1
                        )
                    # The controller drove this swap; count it for livelock too.
                    self._record_swap(state.now)
                    if WARM_ENABLED:
                        self._warm(decision.target, vram)
                except Exception as exc:  # noqa: BLE001 — actuation must not crash the loop
                    with self.lock:
                        self.metrics["unload_errors_total"] += 1
                    print("unload failed: %r" % exc, flush=True)
            elif FENCE_BACKEND == "none":
                # A fair swap is authorized but the resident will not drain and
                # we have no fence to stop its traffic. Measure the gap.
                with self.lock:
                    self.metrics["swap_blocked_no_fence_total"] += 1
        elif decision.action == policy.LOAD and WARM_ENABLED:
            if self.handover is None or decision.target != self.handover.leaving:
                self._warm(decision.target, vram)

    def _handover_seconds(self, target):
        """The target's own residency protection: its measured load time, bounded."""
        return self.min_residency.get(target, self.config.min_residency_seconds)

    def _warm(self, model, vram):
        """Pre-warm *model* unless VRAM headroom is too low."""
        # Fail-safe VRAM guard: skip a pre-warm only when the signal is present
        # AND headroom is short (avoid forcing a spill). Absent signal never
        # blocks — the swap completes on the next real request regardless.
        if (
            VRAM_WARM_MIN_HEADROOM_BYTES > 0
            and vram["available"]
            and vram["headroom"] is not None
            and vram["headroom"] < VRAM_WARM_MIN_HEADROOM_BYTES
        ):
            print(
                "warm skipped: vram headroom %s < %s"
                % (vram["headroom"], VRAM_WARM_MIN_HEADROOM_BYTES),
                flush=True,
            )
            return
        self._warm_call(model)

    def _warm_call(self, model):
        try:
            warm_model(model)
            with self.lock:
                self.metrics["warm_calls_total"] += 1
        except Exception as exc:  # noqa: BLE001 — warm is best-effort
            print("warm failed: %r" % exc, flush=True)

    def _publish(
        self, decision, state, poll_seconds, decide_seconds, now, vram, vram_fit=None
    ):
        """Record tick metrics under the lock for the /metrics endpoint."""
        with self.lock:
            m = self.metrics
            m["vram"] = dict(vram)
            if vram_fit is not None:
                m["vram_fit"] = vram_fit
            m["last_poll_success"] = 1
            m["poll_duration_seconds"] = poll_seconds
            m["decision_duration_seconds"] = decide_seconds
            m["decisions_total"][decision.action] = (
                m["decisions_total"].get(decision.action, 0) + 1
            )
            if decision.reason == "batch_waits_for_idle":
                m["batch_waits_total"] += 1
            m["interactive"] = (
                None if state.interactive is None else set(state.interactive)
            )
            m["last_action"] = decision.action
            m["fence"] = set(decision.fence)
            m["inflight"] = dict(state.inflight)
            m["demand"] = dict(state.demand)
            m["waiting_seconds"] = {
                model: max(0.0, now - since)
                for model, since in self.waiting_since.items()
            }
            m["resident"] = state.resident
            m["residents"] = set(state.residents)
            m["resident_seconds"] = (
                0.0
                if state.resident_since is None
                else max(0.0, now - state.resident_since)
            )
            m["livelock_backoff_active"] = 1 if decision.livelock_backoff else 0

    def record_failure(self):
        with self.lock:
            self.metrics["poll_errors_total"] += 1
            self.metrics["last_poll_success"] = 0

    def render(self):
        """Return the full Prometheus exposition text for /metrics."""
        with self.lock:
            m = {
                k: (dict(v) if isinstance(v, dict) else v)
                for k, v in self.metrics.items()
            }
            m["fence"] = set(self.metrics["fence"])
            m["residents"] = set(self.metrics["residents"])
            footprints = dict(self.footprints)
            load_durations = dict(self.load_durations)
            min_residency = dict(self.min_residency)
            pool = self.pool
            pool_readings = dict(self.pool_readings)
            gauges = dict(self.engine_gauges)
        arb = sorted(self.config.arbitrated)
        lines = []
        _render_health_metrics(lines, m)
        _render_decision_metrics(lines, m, arb, self.config.co_residency_enabled)
        _render_demand_metrics(lines, m, arb)
        _render_actuation_metrics(lines, m)
        _render_channel_metrics(lines, m)
        _render_engine_metrics(lines, gauges)
        _render_lane_engine_metrics(lines)
        _render_lane_admit_metrics(lines, m, arb)
        _render_learned_residency_metrics(
            lines,
            m,
            arb,
            footprints,
            load_durations,
            min_residency,
            self.config.min_residency_seconds,
        )
        _render_vram_metrics(lines, m, arb)
        _render_pool_metrics(lines, arb, pool, pool_readings)
        return "\n".join(lines) + "\n"


_controller = None


def pool_envelope_loop():
    """Publish pool envelopes on its own cadence until STOP fires."""
    # Own thread: an unreachable workstation must not stretch the controller tick.
    while not STOP.is_set():
        start = time.monotonic()
        publish_pool_envelopes()
        STOP.wait(max(0.0, POLL_INTERVAL - (time.monotonic() - start)))


def vram_reader_loop(controller):
    """Refresh VRAM and run out-of-band probes on POLL_INTERVAL until STOP fires."""
    # Own thread: a stalled Prometheus must not stretch the controller tick.
    while not STOP.is_set():
        start = time.monotonic()
        try:
            controller.vram_reader.refresh()
            controller.observe_out_of_band(time.monotonic())
        except Exception as exc:  # noqa: BLE001 — the reader must survive any fault
            print("vram reader failed: %r" % exc, flush=True)
        STOP.wait(max(0.0, POLL_INTERVAL - (time.monotonic() - start)))


def poll_loop(controller):
    """Run the controller tick loop until STOP fires."""
    controller.await_first_catalogue()
    while not STOP.is_set():
        start = time.monotonic()
        try:
            controller.tick()
        except Exception as exc:  # noqa: BLE001 — controller must survive any tick fault
            controller.record_failure()
            print("tick failed: %r" % exc, flush=True)
        elapsed = time.monotonic() - start
        STOP.wait(max(0.0, POLL_INTERVAL - elapsed))


def stop_handler(server):
    """Return a signal handler that sets STOP and shuts down *server*."""

    def handler(signum, _frame):
        """Handle SIGTERM/SIGINT by requesting a graceful shutdown."""
        if STOP.is_set():
            return
        print(
            "qdo: %s received, stopping after the current tick"
            % signal.Signals(signum).name,
            flush=True,
        )
        STOP.set()
        threading.Thread(target=server.shutdown, name="shutdown", daemon=True).start()

    return handler


class MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 — BaseHTTPRequestHandler contract
        if self.path.split("?", 1)[0] != "/metrics":
            self.send_response(404)
            self.end_headers()
            return
        body = _controller.render().encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):  # silence per-scrape access logs
        pass


def main():
    """Start the controller, poller, and metrics HTTP server."""
    global _controller
    if FENCE_BACKEND not in ("none", "litellm-redis"):
        raise ValueError("unknown QDO fence backend %r" % FENCE_BACKEND)
    config = build_config()
    _controller = Controller(config)
    poller = threading.Thread(
        target=poll_loop, args=(_controller,), name="controller", daemon=True
    )
    poller.start()
    envelopes = threading.Thread(
        target=pool_envelope_loop, name="pool-envelopes", daemon=True
    )
    envelopes.start()
    vram_reader = threading.Thread(
        target=vram_reader_loop, args=(_controller,), name="vram-reader", daemon=True
    )
    vram_reader.start()
    server = ThreadingHTTPServer(("0.0.0.0", METRICS_PORT), MetricsHandler)
    handler = stop_handler(server)
    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)
    print(
        "qdo controller serving :%d, polling %s every %ss, enforce=%s, fence=%s"
        % (METRICS_PORT, BASE_URL, POLL_INTERVAL, ENFORCE, FENCE_BACKEND),
        flush=True,
    )
    server.serve_forever()
    deadline = time.monotonic() + STOP_JOIN_SECONDS
    poller.join(timeout=max(0.0, deadline - time.monotonic()))
    if poller.is_alive():
        print(
            "qdo: tick still running after %ss, exiting" % STOP_JOIN_SECONDS, flush=True
        )
    envelopes.join(timeout=max(0.0, deadline - time.monotonic()))
    if envelopes.is_alive():
        print(
            "qdo: pool envelopes still publishing after %ss, exiting"
            % STOP_JOIN_SECONDS,
            flush=True,
        )
    vram_reader.join(timeout=max(0.0, deadline - time.monotonic()))
    if vram_reader.is_alive():
        print(
            "qdo: vram reader still reading after %ss, exiting" % STOP_JOIN_SECONDS,
            flush=True,
        )
    server.server_close()
    print("qdo: stopped", flush=True)


if __name__ == "__main__":
    main()
