# Controller guide

[QDO](../../../README.md) / Controller guide · [Cluster configuration](../../../COUPLING.md) · [Chart values](values.yaml)

Run one QDO instance per GPU serving lane. A lane is one llama-swap endpoint and the device it manages. The serving process remains responsible for model lifecycles.

## How a swap works

1. Read the queue and in-flight counts. Rank competing requests by priority and wait time.
2. Keep the resident model loaded long enough to amortize its measured load time. The example policy protects it for three times the load duration, bounded by 90 and 600 seconds.
3. Wait for in-flight calls to drain. With enforcement enabled, ask llama-swap to unload the model through its API. In observation mode the controller reports its decision without loading or unloading models. It can still write shared state to Redis.

See the [decision policy](files/policy.py) for the selection rules and the [controller](files/qdo.py) for polling, metrics and actuation.

## Configure a lane

Match the model IDs in your placement sets and priority list to the serving process. QDO measures memory footprints when a model runs alone. An unknown measurement is not proof that a model fits. Pool metrics describe placement opportunities. Your router decides where to send requests.

For a second instance, apply [the example override](values-b580.yaml) after the shared values. Give each instance its own service endpoint, node and resource name. Verify that the footprint query selects only its serving pods.

## Metrics

`qdo_resident_model`, `qdo_resident_seconds`, `qdo_decision{action}`,
`qdo_decisions_total{action}`, `qdo_fence_desired{model}`,
`qdo_model_in_flight{model}`, `qdo_model_demand{model}`,
`qdo_model_interactive_demand{model}`, `qdo_interactive_demand_readable`,
`qdo_batch_waits_total`,
`qdo_contender_wait_seconds{model}`, `qdo_swaps_total{from,to}`,
`qdo_swap_blocked_no_fence_total`, `qdo_unload_calls_total`,
`qdo_unload_errors_total`, `qdo_fence_redis_writes_total`,
`qdo_fence_redis_errors_total`, `qdo_redis_transport_retries_total`,
`qdo_redis_transport_recoveries_total`, `qdo_redis_transport_exhausted_total`,
`qdo_admission_publication_blocked_total{action}`,
`qdo_lane_admit{lane,model}`,
`qdo_lane_drain{lane,model}`, `qdo_lane_leaving{lane,model}`,
`qdo_lane_ready{lane,model}`,
`qdo_lane_admit_writes_total`, `qdo_lane_admit_errors_total`,
`qdo_engine_queue_probe_errors_total`, `qdo_engine_graphs{model}`,
`qdo_engine_slots{model}`, `qdo_engine_capacity{model}`,
`qdo_engine_concurrency{model}`, `qdo_engine_queued{model}`,
`qdo_lane_engine_readable{lane}`, `qdo_lane_engine_saturated{lane}`,
`qdo_lane_engine_slots{lane,model}`, `qdo_lane_engine_graphs{lane,model}`,
`qdo_lane_engine_queued{lane,model}` (engine figures from lane-report hosts),
`qdo_engine_graphs_completed_total{model}` (queued work with a flat
completion counter is the BUG-39 stall signature; `QdoEngineStalled` fires on it),
`qdo_livelock_backoff_active`, `qdo_model_footprint_bytes`,
`qdo_model_load_seconds`, `qdo_effective_min_residency_seconds`,
`qdo_vram_signal_available`, `qdo_vram_used_bytes`, `qdo_vram_capacity_bytes`,
`qdo_vram_headroom_bytes`, `qdo_vram_spill_suspected`,
`qdo_vram_signal_stale`, `qdo_vram_signal_age_seconds`,
`qdo_vram_read_failures_total`,
`qdo_pool_lane_signal_available`, `qdo_pool_lane_reachable`,
`qdo_pool_lane_used_bytes`, `qdo_pool_lane_loaded_models`,
`qdo_pool_lane_free_bytes`, `qdo_pool_model_fits`, `qdo_pool_preferred_lane`,
`qdo_poll_duration_seconds`, `qdo_decision_duration_seconds`,
`qdo_last_poll_success`, `qdo_poll_errors_total`, `qdo_enforce_enabled`,
`qdo_up`.

## Tests

Run the [controller tests](tests/) and Helm checks from the [repository root](../../../README.md). The tests use local fixtures and require no live GPU or cluster.
