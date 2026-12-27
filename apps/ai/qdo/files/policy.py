#!/usr/bin/env python3
"""QDO arbitration policy — pure, deterministic, no I/O.

Given a residency/queue state and a config, decide which whole-card B60 engine
should be resident. Footprint measurements are observational unless the
co-residency gate is explicitly enabled and the llama-swap matrix permits the
complete resulting resident set.

This module is intentionally free of HTTP/clock/env access so the controller can
feed it exact states in unit tests. The controller (qdo.py) supplies `now` as a
monotonic value, observes llama-swap, and actuates the returned Decision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

# Decision actions.
NONE = "none"  # nothing demanded; keep resident (if any).
LOAD = "load"  # free card, a contender is demanded; let it in.
HOLD = "hold"  # a contender is demanded but deferred (min-residency/backoff).
SWAP = "swap"  # a contender wins; evict resident (drain-gated at actuation).


@dataclass(frozen=True)
class ModelPolicy:
    """Per-engine arbitration policy. Higher priority = higher SLO weight."""

    priority: int = 0
    min_residency_seconds: Optional[float] = None  # override of the default
    max_wait_seconds: Optional[float] = None  # override of the default


@dataclass(frozen=True)
class VramFitResult:
    available: bool
    free_bytes: Optional[float] = None
    would_fit: dict[str, int] = field(default_factory=dict)
    would_evict: dict[str, int] = field(default_factory=dict)


def compute_vram_fit(
    state: QdoState,
    config: QdoConfig,
    vram: dict,
    footprints: dict[str, float],
) -> VramFitResult:
    """Compute a measured-only fit view; unknown never means zero."""
    if not vram.get("available"):
        return VramFitResult(
            available=False, free_bytes=None, would_fit={}, would_evict={}
        )

    free_bytes = vram.get("headroom")
    if free_bytes is None:
        if vram.get("capacity") is not None and vram.get("used") is not None:
            free_bytes = max(0.0, vram["capacity"] - vram["used"])
        else:
            return VramFitResult(
                available=False, free_bytes=None, would_fit={}, would_evict={}
            )

    resident = state.resident
    would_fit = {}
    would_evict = {m: 0 for m in config.arbitrated}

    for model_name in config.arbitrated:
        if model_name == resident:
            would_fit[model_name] = 1
        else:
            needed = footprints.get(model_name)
            would_fit[model_name] = int(
                needed is not None
                and needed > 0
                and free_bytes >= needed + config.vram_headroom_bytes
            )

    contenders = _contenders(state, config)
    if contenders:
        target = contenders[0]
        needed_target = footprints.get(target)
        if (
            needed_target is not None
            and needed_target > 0
            and (
                vram.get("capacity") is None
                or needed_target + config.vram_headroom_bytes <= vram["capacity"]
            )
            and free_bytes < needed_target + config.vram_headroom_bytes
            and resident
        ):
            would_evict[resident] = 1

    return VramFitResult(
        available=True,
        free_bytes=free_bytes,
        would_fit=would_fit,
        would_evict=would_evict,
    )


@dataclass(frozen=True)
class PoolPlacement:
    """Cross-card fit view over the whole accelerator pool (ADR-0062)."""

    free_bytes: dict[str, float] = field(default_factory=dict)  # lane -> free
    fits: dict[str, dict[str, int]] = field(
        default_factory=dict
    )  # lane -> model -> 0/1
    preferred: dict[str, Optional[str]] = field(default_factory=dict)  # model -> lane


def compute_pool_placement(
    lane_free_bytes: dict[str, Optional[float]],
    models,
    footprints_by_lane: dict[str, dict[str, float]],
    headroom_bytes: float,
) -> PoolPlacement:
    """Pure: which cards can currently take each model, and which is preferred.

    Placement is derived only from MEASURED inputs — each card's free VRAM
    (capacity minus used, from the xe cgroup dmem exporter) and each model's
    measured sole-resident footprint ON THAT LANE. A card whose signal is
    unreadable is absent from the view, never treated as empty, and a
    lane/model pair without a measured footprint claims no fit: unknown is
    unavailable, never zero. The preferred card is simply the fitting card
    with the most measured free VRAM (name breaks ties), so an idle card wins
    over a saturated one without anybody hand-assigning a model to a device.
    """
    free = {
        lane: value
        for lane, value in lane_free_bytes.items()
        if value is not None and value >= 0
    }
    fits: dict[str, dict[str, int]] = {}
    preferred: dict[str, Optional[str]] = {}
    for model in models:
        usable = []
        for lane, value in free.items():
            needed = footprints_by_lane.get(lane, {}).get(model)
            if needed is not None and needed > 0 and value >= needed + headroom_bytes:
                usable.append(lane)
        for lane in free:
            fits.setdefault(lane, {})[model] = int(lane in usable)
        preferred[model] = (
            max(sorted(usable), key=lambda lane: free[lane]) if usable else None
        )
    return PoolPlacement(free_bytes=dict(free), fits=fits, preferred=preferred)


def compute_min_residency(config: QdoConfig, load_seconds: dict) -> dict[str, float]:
    """Pure: how long each engine's fresh residency is protected, from measurement.

    Eviction protection is worth what the reload costs, and that cost is not one
    number: a 20 GB OVMS engine spends ~90 s compiling on the card while a small
    tagger is back in seconds. So protection is `load_cost_multiplier` times the
    model's MEASURED starting->ready duration — one global knob, never a
    per-model table. `min_residency_seconds` is the floor: an engine QDO has
    never watched load (or whose measurement is not a positive finite number)
    keeps exactly the flat protection it had before, never zero and never
    infinite, which would be a static pin by another name.
    `max_residency_seconds` is the ceiling, so no measurement can starve a
    contender; it can never cut a model below its own floor.
    """
    measurements = load_seconds or {}
    table: dict[str, float] = {}
    for model, model_policy in config.arbitrated.items():
        floor = model_policy.min_residency_seconds
        if floor is None:
            floor = config.min_residency_seconds
        measured = measurements.get(model)
        if measured is None or not math.isfinite(measured) or measured <= 0:
            table[model] = floor
            continue
        scaled = measured * config.load_cost_multiplier
        table[model] = min(max(scaled, floor), max(config.max_residency_seconds, floor))
    return table


def _young_residents(resident_set, ages: dict, protection: dict, now: float):
    """Return residents still inside their effective minimum-residency window."""
    return frozenset(
        model
        for model in resident_set
        if ages.get(model) is not None
        and protection.get(model) is not None
        and now - ages[model] < protection[model]
    )


def _matrix_permits(matrix, model, residents_to_keep) -> bool:
    """Return True when *model* is unmapped or *matrix* permits the combined set."""
    if not any(model in allowed for allowed in matrix):
        return True  # unknown matrix membership retains the fail-open contract
    wanted = frozenset(residents_to_keep) | {model}
    return any(wanted <= allowed for allowed in matrix)


def _non_reclaimable_residents(resident_set, young, weights: dict, model):
    """Return residents protected by age or equal/higher priority than *model*."""
    wanted_rank = weights.get(model)
    return frozenset(
        other
        for other in resident_set
        if other in young
        or (
            wanted_rank is not None
            and weights.get(other) is not None
            and weights[other] >= wanted_rank
        )
    )


def _reclaimable_bytes(resident_set, protected, footprints: dict) -> Optional[float]:
    """Return measured bytes freeing evictable residents yields, or None if unknown."""
    total = 0.0
    for other in resident_set:
        if other in protected:
            continue  # this lane will not give these bytes up this tick
        measured = footprints.get(other)
        if measured is None or measured <= 0:
            return None  # unknown resident size: UNAVAILABLE, never zero
        total += measured
    return total


# The steer primitive the logical-group fence never was, and a RESIDENCY
# signal rather than a capability catalogue: a lane advertises a model only
# when it is already resident, when its MEASURED footprint fits the lane's
# MEASURED free VRAM, or when the bytes it is short of are measurably
# reclaimable right now. A measured fit is co-loadable only when the complete
# resident set is permitted by the same matrix sets llama-swap enforces;
# otherwise the incompatible residents must be reclaimable. Reclaimable means
# a resident this lane may actually give up this tick — past its effective
# residency (`min_residency`, the
# load-cost-derived table `compute_min_residency` returns) and not outranking
# the incoming model, because an executor never evicts a stronger resident for
# a weaker contender and advertising that swap sends traffic to a lane that
# will reject it. Everything else is refused so the request lands on a lane
# that can serve it now; the same model stays admitted on every other lane, so
# nothing is pinned and no leg is deleted. Unknown admits: an unreadable VRAM
# signal, a resident with no residency entry or measured size, an unranked
# model or a model outside the catalogue can never starve a group. An
# unmeasured footprint admits too, except beside a protected resident the
# matrix does not pair it with: that conflict is known without any footprint.
def compute_lane_admit(
    residents,
    resident_since: dict,
    now: float,
    footprints: dict,
    free_bytes: Optional[float],
    headroom_bytes: float,
    min_residency: dict,
    catalogue,
    priorities: Optional[dict] = None,
    allowed_sets=(),
) -> dict[str, int]:
    """Pure: per catalogue model, return 1 when this lane can serve it this tick.

    Admits residents, empty cards, unreadable VRAM, matrix-permitted co-loads
    in measured free VRAM, or swaps whose shortfall is reclaimable from
    evictable residents. Unknowns fail open except beside a protected resident
    that conflicts in the co-residency matrix.
    """
    resident_set = frozenset(residents or ())
    weights = priorities or {}
    matrix = tuple(frozenset(item) for item in (allowed_sets or ()))
    young = _young_residents(
        resident_set, resident_since or {}, min_residency or {}, now
    )
    table: dict[str, int] = {}
    for model in catalogue:
        needed = footprints.get(model)
        if (
            model in resident_set  # already here: serving it evicts nothing
            or not resident_set  # empty card takes anything
            or free_bytes is None  # unreadable VRAM signal (fail open)
        ):
            table[model] = 1
            continue
        protected = _non_reclaimable_residents(resident_set, young, weights, model)
        if not _matrix_permits(matrix, model, protected):
            # At least one resident that cannot be evicted this tick conflicts
            # with the target in llama-swap's matrix. Transient free VRAM while
            # that resident is still loading must not advertise a false co-load.
            table[model] = 0
            continue
        if needed is None or needed <= 0:
            table[model] = 1  # unmeasured footprint, no known conflict (fail open)
            continue
        want = needed + headroom_bytes
        if free_bytes >= want and _matrix_permits(matrix, model, resident_set):
            table[model] = 1  # measured co-residency, still no eviction
            continue
        reclaimable = _reclaimable_bytes(resident_set, protected, footprints)
        table[model] = int(reclaimable is None or free_bytes + reclaimable >= want)
    return table


@dataclass(frozen=True)
class QdoConfig:
    arbitrated: dict  # model name -> ModelPolicy (whole-card engines only)
    min_residency_seconds: float = 90.0  # floor for an unmeasured engine
    load_cost_multiplier: float = 3.0  # protect for K x measured load cost
    max_residency_seconds: float = 600.0  # ceiling; anti-starvation cap
    default_max_wait_seconds: float = 180.0
    livelock_window_seconds: float = 300.0
    livelock_max_swaps: int = 6
    livelock_backoff_factor: float = 3.0
    livelock_backoff_seconds: float = 300.0
    livelock_backoff_cap_seconds: float = 600.0
    co_residency_enabled: bool = False
    co_residency_allowed_sets: tuple[frozenset[str], ...] = ()
    vram_headroom_bytes: float = 1024**3
    # The LiteLLM hook's swapWaitSeconds: a longer mark outlasts the calls it holds.
    drain_hold_seconds: float = 300.0


@dataclass(frozen=True)
class QdoState:
    now: float  # monotonic seconds
    resident: Optional[str] = None  # resident arbitrated engine
    residents: frozenset = frozenset()  # all resident arbitrated engines
    resident_since: Optional[float] = None  # monotonic load time
    inflight: dict = field(default_factory=dict)  # model -> in-flight count
    demand: dict = field(default_factory=dict)  # model -> demand signal (>0 wants card)
    waiting_since: dict = field(
        default_factory=dict
    )  # contender -> monotonic wait start
    livelock_until: Optional[float] = None  # backoff active while now < this
    # Models with first-choice interactive demand; None = class unreadable.
    interactive: Optional[frozenset] = None


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    target: Optional[str] = None  # contender to bring in (LOAD/HOLD/SWAP)
    evict: Optional[str] = None  # resident to unload (SWAP)
    ready_to_unload: bool = False  # SWAP: True iff evict has drained
    fence: frozenset = frozenset()  # models whose new requests to block now
    livelock_backoff: bool = False  # backoff-extended residency applied


@dataclass(frozen=True)
class Handover:
    """A finished unload whose card still waits for the model it was made for."""

    leaving: str
    target: str
    until: float  # monotonic; the target had its measured chance to load


def handover_open(handover: Optional[Handover], state: QdoState, ready) -> bool:
    """Pure: whether the unloaded model must still stay away from its card.

    It ends when the target is ready, when nobody wants the target any more, when
    the unloaded model is back, or at the bound.
    """
    if handover is None or state.now >= handover.until:
        return False
    if handover.target in ready or handover.leaving in state.residents:
        return False
    return (
        handover.target in state.residents or state.demand.get(handover.target, 0) > 0
    )


@dataclass(frozen=True)
class DrainHold:
    """One attempt to empty the card of a model: when its calls began to wait."""

    model: str
    since: float  # monotonic


def next_drain_hold(
    hold: Optional[DrainHold],
    decision: Decision,
    residents,
    now: float,
    seconds: float,
) -> Optional[DrainHold]:
    """Pure: the attempt this tick belongs to.

    An attempt holds calls for `seconds` and then rests as long. It keeps its
    start when the decision changes in between, so a contender that comes and
    goes cannot stretch the wait. It ends early when its model has left the card,
    so a later load of that model starts with a full wait.
    """
    swap = decision.action == SWAP
    if hold is not None and hold.model not in residents:
        hold = None
    if hold is not None and now < hold.since + 2 * seconds:
        if not swap or decision.evict == hold.model:
            return hold
    return DrainHold(decision.evict, now) if swap else None


def compute_lane_drain(
    decision: Decision, handover: Optional[Handover] = None
) -> list[str]:
    """Pure: the models this lane takes no new calls for in the current tick."""
    leaving = {handover.leaving} if handover is not None else set()
    return sorted(leaving | decision.fence)


def compute_lane_leaving(
    decision: Decision,
    handover: Optional[Handover],
    hold: Optional[DrainHold],
    now: float,
    seconds: float,
) -> list[str]:
    """Pure: the models whose new calls wait until the card is empty.

    A contender in `drain` waits for its own turn and is not listed. A resident
    that did not empty within `seconds` is not listed for the rest of its
    attempt: a call would wait and the unload would still not come.
    """
    leaving = {handover.leaving} if handover is not None else set()
    if decision.action == SWAP and hold is not None and now < hold.since + seconds:
        leaving.add(decision.evict)
    return sorted(leaving)


def _wait(state: QdoState, model: str) -> float:
    started = state.waiting_since.get(model)
    if started is None:
        return 0.0
    return max(0.0, state.now - started)


def _contenders(state: QdoState, config: QdoConfig):
    """Arbitrated engines that are demanded and are not the resident, best first.

    Ordered by (priority desc, wait desc, name asc) so ties are deterministic.
    """
    names = [
        m
        for m in config.arbitrated
        if m != state.resident
        and (not config.co_residency_enabled or m not in state.residents)
        and state.demand.get(m, 0) > 0
    ]
    return sorted(
        names,
        key=lambda m: (config.arbitrated[m].priority, _wait(state, m), _neg_name(m)),
        reverse=True,
    )


def _resident_busy(state: QdoState, resident: str) -> bool:
    """Return True when the resident has in-flight work or active demand."""
    return state.inflight.get(resident, 0) > 0 or state.demand.get(resident, 0) > 0


def _neg_name(name: str):
    # Make name sort ascending under reverse=True on the tuple.
    return tuple(-ord(c) for c in name)


def effective_min_residency(
    state: QdoState,
    config: QdoConfig,
    resident: str,
    min_residency: Optional[dict] = None,
) -> float:
    """Return the active minimum residency for *resident*, with backoff."""
    # The measured per-model table wins; an absent entry keeps the flat floor.
    base = (min_residency or {}).get(resident)
    if base is None:
        base = config.arbitrated[resident].min_residency_seconds
    if base is None:
        base = config.min_residency_seconds
    if state.livelock_until is not None and state.now < state.livelock_until:
        return min(
            base * config.livelock_backoff_factor, config.livelock_backoff_cap_seconds
        )
    return base


def detect_livelock(recent_swaps, now: float, config: QdoConfig) -> bool:
    """True when swaps within the window exceed the configured ceiling.

    `recent_swaps` is an iterable of monotonic swap timestamps. Pure: the
    controller owns the list and the resulting `livelock_until` clock.
    """
    window_start = now - config.livelock_window_seconds
    in_window = sum(1 for t in recent_swaps if t >= window_start)
    return in_window >= config.livelock_max_swaps


def _can_co_load_fit(
    state: QdoState,
    config: QdoConfig,
    resident: str,
    target: str,
    vram: Optional[dict],
    footprints: Optional[dict[str, float]],
    age: float,
    min_res: float,
) -> bool:
    """Return True when *target* is matrix-permitted and measurably fits free VRAM."""
    measured = (footprints or {}).get(target)
    resulting_residents = (state.residents or frozenset({resident})) | {target}
    matrix_permits = any(
        resulting_residents <= allowed for allowed in config.co_residency_allowed_sets
    )
    return bool(
        config.co_residency_enabled
        and matrix_permits
        and measured is not None
        and measured > 0
        and vram is not None
        and vram.get("available")
        and vram.get("headroom") is not None
        and config.vram_headroom_bytes > 0
        and vram["headroom"] >= measured + config.vram_headroom_bytes
        and age >= min_res
    )


def _evict_or_hold(
    state: QdoState,
    config: QdoConfig,
    resident: str,
    target: str,
    age: float,
    min_res: float,
    backoff: bool,
) -> Decision:
    """Return SWAP once protection elapsed or higher priority starves, else HOLD."""
    wait_t = _wait(state, target)
    max_wait = config.arbitrated[target].max_wait_seconds
    if max_wait is None:
        max_wait = config.default_max_wait_seconds
    min_res_elapsed = age >= min_res
    starving = wait_t >= max_wait
    higher_priority = (
        config.arbitrated[target].priority > config.arbitrated[resident].priority
    )
    # Defer eviction until (min-residency elapsed) UNLESS a strictly
    # higher-priority contender is starving (the one documented early-exit).
    if min_res_elapsed or (higher_priority and starving):
        ready = state.inflight.get(resident, 0) == 0
        reason = (
            "min_residency_elapsed" if min_res_elapsed else "priority_preempt_starving"
        )
        return Decision(
            SWAP,
            reason=reason,
            target=target,
            evict=resident,
            ready_to_unload=ready,
            # Drain the resident: stop its new requests so its queue empties.
            fence=frozenset({resident}),
            livelock_backoff=backoff,
        )
    # Hold the contender: defer it so it cannot reactively flip the card before
    # the resident has served its minimum residency.
    return Decision(
        HOLD,
        reason="livelock_backoff" if backoff else "min_residency_hold",
        target=target,
        evict=resident,
        fence=frozenset({target}),
        livelock_backoff=backoff,
    )


def decide(
    state: QdoState,
    config: QdoConfig,
    vram: Optional[dict] = None,
    footprints: Optional[dict[str, float]] = None,
    min_residency: Optional[dict] = None,
) -> Decision:
    """Choose a LOAD, SWAP, HOLD, or NONE action for this arbitration tick."""
    resident = state.resident
    contenders = _contenders(state, config)

    if resident is None:
        if not contenders:
            return Decision(NONE, reason="idle")
        return Decision(LOAD, reason="free_card", target=contenders[0])

    if not contenders:
        return Decision(NONE, reason="resident_serving")

    target = contenders[0]
    age = state.now - (
        state.resident_since if state.resident_since is not None else state.now
    )
    min_res = effective_min_residency(state, config, resident, min_residency)
    backoff = state.livelock_until is not None and state.now < state.livelock_until
    if _can_co_load_fit(
        state, config, resident, target, vram, footprints, age, min_res
    ):
        # Keep the contender fenced until llama-swap reports it resident. The
        # matrix remains the lifecycle authority; LOAD only admits that path.
        return Decision(
            LOAD,
            reason="measured_fit",
            target=target,
            fence=frozenset({target}),
            livelock_backoff=backoff,
        )

    # Batch-only demand waits for a busy resident to go idle instead of evicting it.
    if state.interactive is not None and _resident_busy(state, resident):
        wanted = [m for m in contenders if m in state.interactive]
        if not wanted:
            return Decision(
                HOLD,
                reason="batch_waits_for_idle",
                target=target,
                evict=resident,
                fence=frozenset({target}),
                livelock_backoff=backoff,
            )
        target = wanted[0]

    return _evict_or_hold(state, config, resident, target, age, min_res, backoff)
