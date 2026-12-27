# AGENTS.md — QDO swap-arbitration controller

Scope: `apps/ai/qdo/`.

## Ownership

- QDO = per-device queue and swap controller.
- 1 instance arbitrates **residency** on exactly 1 llama-swap lane (`qdo` drives B60, `qdo-b580` drives B580).
- No fleet queue ownership, no worker discovery.
- Publishes pool-wide measured fit view (`qdo_pool_*`, ADR-0062) = cross-card placement exported measurement, not action.
- QDO not in request path; never selects card for request.
- llama-swap = authority for local process lifecycle, co-residency, eviction, concurrency.
- QDO reads JSON APIs; drives documented `unload`/`upstream` endpoints.
- Never force-kill children, rewrite llama-swap config, or become second B60 residency owner.
- LiteLLM owns fleet request admission; QDO never calls LiteLLM API.
- Governs only 1 llama-swap worker.
- Old Redis fence disabled (`controller.fence.backend: none`, LiteLLM roster empty); keyed by logical model before deployment selection, blocked unrelated healthy workers.
- Footprint learning independently reuses Redis; remains active.
- Future fence must be deployment-aware or enforced inside physical worker path.

## Invariants

- **Pure policy stays pure.** `files/policy.py` performs zero I/O. HTTP and clock access live in `files/qdo.py`. Policy changes ship with deterministic tests in `tests/test_policy.py` (pre-commit `qdo-arbitration-policy`).
- **Never force-kill.** Only mutating call = `POST /api/models/unload/{m}`, issued only when in-flight for `m` = 0 (drain-gated). Force path reintroduces D-state.
- **Fence writes: stdlib-only, fail-safe.** `redis_set_fence`/`redis_clear_fence` speak raw RESP over 1 short-lived socket per call; zero pip dependencies. DNS resolution, connect, AUTH, command write, reply parsing share 1 monotonic budget below coordination TTLs.
- Transport retry: exact GET, DEL, unconditional SET with at most 1 positive EX/PX/EXAT/PXAT or KEEPTTL mode reconnect once after typed transport failure. Byte or text NX/XX/GET SET modifiers, Redis error replies, malformed or incompatible RESP, unknown or non-idempotent commands never replay.
- AUTH, SET require exact `+OK`; DEL requires integer; GET requires bulk or nil.
- TTL (`controller.fence.ttlSeconds`, refreshed per poll tick) = backstop: controller death mid-fence -> key self-expires, prevents admission wedging.
- SET/DEL failure increments `qdo_fence_redis_errors_total`; never crashes control loop.
- **Fail-safe.** Defaults: enabled, observe only. Keep enforcement opt-in.
- **No invented series.** Alerts and dashboards use exported `qdo_*` series (README) plus kube-state-metrics.
- **Measured footprints only.** Persist `qdo:lane:<lane>:footprint:<model>` only after `/running` proves model sole ready child for >= 1 scrape interval and 2 scrape-spaced positive pod-consumer samples agree within configured tolerance.
- Footprints and load durations = hardware-derived; scope to measuring lane/card class. Never read legacy shared keys. Never substitute estimates; never record co-resident sum.
- **Routed-past demand counts.** LiteLLM first hop skips lane leg because card holds other model -> sets `qdo:lane:<lane>:demand:<model>`; each tick reads that key for arbitrated models card does not hold and counts it as demand (`DEMAND_TTL`).
- Unreadable key reads as no demand; without key, skipped model never asks for load -> placement freezes.
- **Residency derived from measurement, never tabulated.** Eviction protection = `controller.loadCostMultiplier` x measured `starting -> ready` duration (`qdo:lane:<lane>:loadseconds:<model>`), floored at `controller.minResidencySeconds`, capped at `controller.maxResidencySeconds`.
- Zero model->seconds maps, zero per-model constants, zero uncapped or infinite protection. Unmeasured falls back to flat floor (never zero); every model evictable within ceiling.
- `compute_min_residency` = pure, feeds `compute_lane_admit`/`decide`; controller measures.
- **LEARN and ACT separate.** Learning uses configured Redis independently of `fence.backend`. `controller.coResidency.enabled: true` activates only path proving matrix-permitted full resident set, non-zero headroom, minimum residency, livelock backoff, deployment-aware lane admission, drain gating, strictly lowest-priority ready-or-incoming eviction victim.
- **Lane envelope steers, never pins.** `qdo:lane:<lane>:admit` carries 1 lane per instance. `models` table derived from observed residency, mirrored llama-swap co-residency matrix, measured free VRAM, measured footprints, arbitrated ranking.
- Starting model counts as resident: transiently free bytes during cold load never authorize matrix-forbidden co-load.
- Capacity 0 legal only for non-resident model measurably not fitting with non-reclaimable shortfall (residents holding bytes are inside effective residency or outrank contender).
- Envelope = CURRENT-TICK signal; not capability catalogue, not permanent refusal.
- Matrix check runs before footprint check: model in `allowedSets` = 0 beside protected resident zero sets pair with, footprint measured or not (BUG-93); keep order.
- `drain` list contains only transient fence set of current pure-policy decision plus model unloaded by last `SWAP` until successor ready (`policy.Handover`, bounded, dropped with successor demand); removes model from physical lane after deployment selection while other lanes stay available; expires with same short TTL.
- `leaving` list = models whose new calls LiteLLM holds: current `SWAP` resident plus handover model, never waiting contender; every entry bounded: resident listed `drain_hold_seconds`, then rests equal duration (`policy.DrainHold`); keep equal to LiteLLM `swapWaitSeconds` (verify in the router integration).
- `ready` list = models whose executor state is ready in this tick's `/running` read: measured load state, never admission, never derived from `models`; loading model stays out; `null` = not read, never rewritten to empty list.
- Unknowns (absent VRAM signal, unmeasured footprint or resident size, unranked model, model outside catalogue) = 1, except matrix conflict.
- Catalogue comes from lane `GET /v1/models`, never hand-written roster.
- Publishing gated on `fence.redis.host` alone; works with `fence.backend: none`; decoupled from retired fence.
- Publish configured admission channels before unload/warm actuation; block actuation if required publication fails.
- Envelope uses last proven catalogue; empty startup cache blocks tick, refreshes afterward.
- Catalogue/Prometheus probes, measurement persistence, cross-lane cache reads run after admission publishing; observability never consumes Redis budget ahead of admission state.
- **Pool view = topology, not model map.** `controller.pool.lanes` lists devices with `source` measured through, identical per instance; adding device = 1 entry, zero model configuration.
- `compute_pool_placement` derives fit and preference from measured free VRAM and lane-specific measured footprints only. Unreadable device absent from view (never treated as empty); unmeasured lane/model pair claims zero fit.
- Lane overlay never trims `arbitratedModels` or `coResidency.allowedSets` per device: fitting impossible by measurement -> set already unsatisfiable.
- Include every device in the pool and report only measured capacity.
- Neither API exposes capacity; Prometheus carries zero nvidia/DCGM series -> free VRAM = UNAVAILABLE, claim zero fit -> fail OPEN; never hardcode capacity.
- New source belongs in `measure_pool_lane` plus 1 `qdo.poolLanes` branch; never in per-model branch.
- Host running lane reporter joins as `http-lane-report` (`laneReport` URL): measured Σ used/total bytes + loaded count, schema v1 only, stale or unknown-version report = unreachable (fail closed).
- Lane without `laneReport` fails by name (`qdo.poolLanes` + `validate_pool_lanes`).
- `http-lane-report` envelopes: ready models in `engines` publish measured `engine_queue` (`graphs = max(lan.in_flight_by_model[m], processing + (deferred or 0))`, `tolerated = 0`) and `saturated: true` at `graphs >= slots`; reported slot limit supplies `capacity` and measured `concurrency`.
- **Pool counts and admission limits.** llama-swap engines publish `capacity` from `--max_num_seqs` for ready children with `--rest_port`.
- Hold positive queued `concurrency` until model leaves ready; ready transitions after initial poll require sample time after first ready poll; eligible stalled sample publishes zero concurrency for poll; configured capacity with `concurrency_basis: unmeasured` when unestimated.
- LiteLLM pool free = 0 on positive queue (including replay) or full KV, else `max(0, min(concurrency, usable capacity) - graphs)`; LiteLLM fence reads admission `slots` and queue values.
- **Off-cluster tokens come from Secret file, never value.** `tokenSecret` on `http-lmstudio` lane (lane-report source reads no token) mounts Secret key `token` optional; `qdo.py` reads file per request.
- Never put token in `QDO_POOL_LANES` or env value.
- **VRAM signal = cgroup dmem, never nvidia-smi/rocm-smi** (absent on Intel xe). Consume `apps/infra/xe-vram-exporter` Prometheus series (`xe_vram_used_bytes`/`xe_vram_capacity_bytes`/`xe_vram_max_bytes`); read cgroup `dmem` directly only as fallback.
- Absent signal = UNAVAILABLE, never zero; never authorize co-load.
- **No Prometheus call inside `tick()`.** `vram-reader` thread owns VRAM read, footprint probe, pool refresh; `tick()` reads `VramReader.snapshot()` only.
- Socket timeout bounds 1 socket operation, not whole read: inline read lets `qdo:lane:<lane>:admit` expire (2026-11-17).
- Keep last value with age (`fresh` -> `stale` -> `expired`), name error in envelope `vram` block, never drop envelope on failed read; `tests/test_vram_reader.py` plants stall.

## Validation

- `python3 -m unittest discover -s apps/ai/qdo/tests -p "test_*.py"`
- `helm lint apps/ai/qdo`
- `helm unittest apps/ai/qdo`
- `helm template apps/ai/qdo --set enabled=true | kubeconform`
- Scoped pre-commit hooks.
- Arbitration policy change requires observe-only re-burn-in before re-enabling `enforce`.
