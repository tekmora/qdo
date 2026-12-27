"""Measured-footprint / measured-load-cost learning and admission safety proofs."""

import pathlib
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "files"))

import policy  # noqa: E402
import qdo  # noqa: E402

GB = 1024**3


def make_config(**changes):
    """Build a QdoConfig with test defaults and optional overrides."""
    values = dict(
        arbitrated={
            "n27": policy.ModelPolicy(priority=100),
            "g20": policy.ModelPolicy(priority=50),
        },
        min_residency_seconds=90,
        vram_headroom_bytes=GB,
    )
    values.update(changes)
    return policy.QdoConfig(**values)


class CacheKeyTests(unittest.TestCase):
    def test_hardware_measurements_are_scoped_by_lane_and_model(self):
        """Verify Redis keys embed lane and model identifiers."""
        self.assertEqual(qdo.footprint_key("b60", "n27"), "qdo:lane:b60:footprint:n27")
        self.assertEqual(
            qdo.footprint_key("b580", "n27"), "qdo:lane:b580:footprint:n27"
        )
        self.assertEqual(
            qdo.load_seconds_key("b60", "n27"), "qdo:lane:b60:loadseconds:n27"
        )
        self.assertNotEqual(
            qdo.footprint_key("b60", "n27"), qdo.footprint_key("b580", "n27")
        )

    def test_missing_lane_cannot_fall_back_to_the_legacy_shared_key(self):
        """Verify empty lane name raises ValueError."""
        with self.assertRaises(ValueError):
            qdo.footprint_key("", "n27")
        with self.assertRaises(ValueError):
            qdo.load_seconds_key("", "n27")


class LearnTests(unittest.TestCase):
    def setUp(self):
        self.controller = qdo.Controller(make_config())
        self.controller.resident = "n27"
        self.controller.resident_since = 100
        self.patches = (
            mock.patch.object(qdo, "FENCE_REDIS_HOST", "redis"),
            mock.patch.object(qdo, "VRAM_SOURCE", "prometheus"),
            mock.patch.object(qdo, "PROMETHEUS_URL", "http://prometheus"),
            mock.patch.object(qdo, "VRAM_SCRAPE_INTERVAL_SECONDS", 30),
            mock.patch.object(qdo, "LANE_NAME", "b60"),
        )
        for patcher in self.patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def learn(self, now, values):
        """Run _learn_footprint ticks and return probe and persist."""
        with (
            mock.patch.object(
                qdo, "_prometheus_single_vector", side_effect=values
            ) as probe,
            mock.patch.object(qdo, "redis_set_footprint") as persist,
        ):
            for tick in now if isinstance(now, list) else [now]:
                self.controller._learn_footprint({"n27": "ready"}, "n27", tick)
            return probe, persist

    def test_age_below_scrape_interval_is_not_cached(self):
        probe, persist = self.learn(129, [15 * GB])
        probe.assert_not_called()
        persist.assert_not_called()

    def test_two_unstable_samples_are_not_cached(self):
        _, persist = self.learn([130, 160], [10 * GB, 15 * GB])
        persist.assert_not_called()
        self.assertNotIn("n27", self.controller.footprints)

    def test_stable_fresh_value_is_cached_once_not_each_tick(self):
        probe, persist = self.learn(
            [130, 131, 160, 161, 190],
            [15 * GB, 15 * GB, 15 * GB],
        )
        self.assertEqual(probe.call_count, 3)
        persist.assert_called_once_with("b60", "n27", 15 * GB)
        self.assertEqual(self.controller.footprints["n27"], 15 * GB)

    def test_co_resident_sum_is_not_cached(self):
        with mock.patch.object(qdo, "_prometheus_single_vector") as probe:
            self.controller._learn_footprint(
                {"n27": "ready", "g20": "ready"}, "n27", 130
            )
        probe.assert_not_called()

    def test_starting_model_is_not_cached(self):
        with mock.patch.object(qdo, "_prometheus_single_vector") as probe:
            self.controller._learn_footprint({"n27": "starting"}, "n27", 130)
        probe.assert_not_called()

    def assert_reading_not_persisted(self, value, now=130):
        """Probe one ready reading *value* at *now* and verify nothing is persisted."""
        self.controller.footprint_last_probe.clear()
        with (
            mock.patch.object(qdo, "_prometheus_single_vector", return_value=value),
            mock.patch.object(qdo, "redis_set_footprint") as persist,
        ):
            self.controller._learn_footprint({"n27": "ready"}, "n27", now)
        persist.assert_not_called()

    def test_nan_and_inf_are_not_cached(self):
        """A repeated non-finite reading is dropped before it becomes a candidate."""
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                self.controller.footprint_last_probe.clear()
                self.controller.footprint_candidates.clear()
                probe, persist = self.learn([130, 160, 190], [value] * 3)
                self.assertEqual(probe.call_count, 3)
                persist.assert_not_called()
                self.assertNotIn("n27", self.controller.footprint_candidates)
                self.assertNotIn("n27", self.controller.footprints)

    def test_redis_down_is_not_cached(self):
        with (
            mock.patch.object(qdo, "FENCE_REDIS_HOST", ""),
            mock.patch.object(qdo, "_prometheus_single_vector") as probe,
        ):
            self.controller._learn_footprint({"n27": "ready"}, "n27", 130)
        probe.assert_not_called()

    def test_implausibly_small_reading_is_not_cached(self):
        """Per-pod attribution is structurally unreliable for this lane.

        Measured 2026-08-08: xe_vram_used_bytes for the b60 llama-swap pod read
        0.02 GiB while its two resident models actually held 23.5 GiB by card
        total, because the OVMS children allocate outside the container cgroup.
        Persisting that would tell fit admission a 15.7 GB model costs 24 MB and
        let it co-load sets that cannot physically fit — the BUG-54 wedge.
        """
        for value in (24 * 1024**2, 1.0, 511 * 1024**2):
            self.controller.footprint_candidates.clear()
            self.assert_reading_not_persisted(value)
            self.assertNotIn("n27", self.controller.footprints)
            self.assertNotIn("n27", self.controller.footprint_candidates)

    def test_a_degraded_reading_does_not_overwrite_a_good_footprint(self):
        """Fail closed: a stable run of degraded readings keeps the good value.

        One reading is only a candidate and never persists, so the run has to be
        long enough that only the plausibility floor can stop it.
        """
        self.controller.footprints["n27"] = 15 * GB
        probe, persist = self.learn([130, 160, 190], [24 * 1024**2] * 3)
        self.assertEqual(probe.call_count, 3)
        persist.assert_not_called()
        self.assertEqual(self.controller.footprints["n27"], 15 * GB)

    def test_a_plausible_reading_above_the_floor_still_learns(self):
        """The floor must not block legitimate small-model measurements."""
        probe, persist = self.learn([130, 160, 190], [2 * GB, 2 * GB, 2 * GB])
        persist.assert_called_once_with("b60", "n27", 2 * GB)
        self.assertEqual(self.controller.footprints["n27"], 2 * GB)


class LoadDurationTests(unittest.TestCase):
    """Load cost comes from the observed starting->ready edge, never a constant."""

    def setUp(self):
        self.controller = qdo.Controller(make_config())
        persist = mock.patch.object(qdo, "redis_set_load_seconds")
        self.persist = persist.start()
        self.addCleanup(persist.stop)
        host = mock.patch.object(qdo, "FENCE_REDIS_HOST", "redis")
        host.start()
        self.addCleanup(host.stop)
        lane = mock.patch.object(qdo, "LANE_NAME", "b60")
        lane.start()
        self.addCleanup(lane.stop)

    def test_starting_to_ready_edge_is_measured_and_persisted(self):
        self.controller._learn_load_duration({"n27": "starting"}, 100.0)
        self.controller._learn_load_duration({"n27": "starting"}, 140.0)
        self.controller._learn_load_duration({"n27": "ready"}, 190.0)
        self.assertEqual(self.controller.load_durations["n27"], 90.0)
        self.persist.assert_called_once_with("b60", "n27", 90.0)

    def test_measured_cost_makes_the_expensive_engine_outlast_the_cheap_one(self):
        self.controller._learn_load_duration({"n27": "starting"}, 100.0)
        self.controller._learn_load_duration({"n27": "ready"}, 190.0)
        self.controller._learn_load_duration({"g20": "starting"}, 200.0)
        self.controller._learn_load_duration({"g20": "ready"}, 204.0)
        table = policy.compute_min_residency(
            self.controller.config, self.controller.load_durations
        )
        self.assertEqual(table["n27"], 270.0)
        self.assertEqual(table["g20"], 90.0)

    def test_an_engine_already_ready_at_startup_is_never_measured(self):
        self.controller._learn_load_duration({"n27": "ready"}, 100.0)
        self.assertEqual(self.controller.load_durations, {})
        self.persist.assert_not_called()

    def test_a_load_that_never_reaches_ready_is_not_measured(self):
        self.controller._learn_load_duration({"n27": "starting"}, 100.0)
        self.controller._learn_load_duration({}, 140.0)  # evicted mid-load
        self.controller._learn_load_duration({"n27": "ready"}, 200.0)
        self.assertEqual(self.controller.load_durations, {})

    def test_the_next_load_recalibrates_the_measurement(self):
        self.controller._learn_load_duration({"n27": "starting"}, 100.0)
        self.controller._learn_load_duration({"n27": "ready"}, 190.0)
        self.controller._learn_load_duration({"n27": "starting"}, 300.0)
        self.controller._learn_load_duration({"n27": "ready"}, 310.0)
        self.assertEqual(self.controller.load_durations["n27"], 10.0)

    def test_a_model_outside_the_arbitrated_roster_is_ignored(self):
        self.controller._learn_load_duration({"other": "starting"}, 100.0)
        self.controller._learn_load_duration({"other": "ready"}, 190.0)
        self.assertEqual(self.controller.load_durations, {})

    def test_redis_absent_still_learns_in_memory(self):
        with mock.patch.object(qdo, "FENCE_REDIS_HOST", ""):
            self.controller._learn_load_duration({"n27": "starting"}, 100.0)
            self.controller._learn_load_duration({"n27": "ready"}, 190.0)
        self.assertEqual(self.controller.load_durations["n27"], 90.0)
        self.persist.assert_not_called()

    def test_engine_queue_gauges_are_exported_per_model(self):
        # The stall signature (queued work, flat completions) must be visible on
        # /metrics so an alert can catch it in minutes, not hours (BUG-39).
        self.controller.engine_gauges = {
            "n27": {"graphs": 25.0, "slots": 2, "queued": 23.0, "completed": 9.0},
            "blind": {"graphs": None, "slots": 2, "queued": None, "completed": None},
        }
        rendered = self.controller.render()
        self.assertIn('qdo_engine_graphs{model="n27"} 25', rendered)
        self.assertIn('qdo_engine_slots{model="n27"} 2', rendered)
        self.assertIn('qdo_engine_queued{model="n27"} 23', rendered)
        self.assertIn('qdo_engine_graphs_completed_total{model="n27"} 9', rendered)
        # A blind engine exports only what was measured - never a fake zero.
        self.assertIn('qdo_engine_slots{model="blind"} 2', rendered)
        self.assertNotIn('qdo_engine_queued{model="blind"}', rendered)
        self.assertNotIn('qdo_engine_graphs_completed_total{model="blind"}', rendered)

    def test_the_effective_residency_and_its_input_are_exported_per_model(self):
        # A wrong derivation must be visible on /metrics, not silent.
        self.controller._learn_load_duration({"n27": "starting"}, 100.0)
        self.controller._learn_load_duration({"n27": "ready"}, 190.0)
        self.controller.min_residency = policy.compute_min_residency(
            self.controller.config, self.controller.load_durations
        )
        rendered = self.controller.render()
        self.assertIn('qdo_model_load_seconds{model="n27"} 90', rendered)
        self.assertNotIn('qdo_model_load_seconds{model="g20"}', rendered)
        self.assertIn('qdo_effective_min_residency_seconds{model="n27"} 270', rendered)
        self.assertIn('qdo_effective_min_residency_seconds{model="g20"} 90', rendered)

    def test_a_persist_failure_never_crashes_the_tick(self):
        self.persist.side_effect = RuntimeError("redis down")
        self.controller._learn_load_duration({"n27": "starting"}, 100.0)
        self.controller._learn_load_duration({"n27": "ready"}, 190.0)
        self.assertEqual(self.controller.load_durations["n27"], 90.0)


class ObserveTests(unittest.TestCase):
    def test_gate_off_preserves_tracked_resident_without_spurious_swap(self):
        controller = qdo.Controller(make_config())
        controller.resident = "n27"
        controller.resident_since = 100
        controller._observe_resident({"n27": "ready", "g20": "ready"}, 200)
        self.assertEqual(controller.resident, "n27")
        self.assertEqual(controller.resident_since, 100)
        self.assertEqual(controller.recent_swaps, [])

    def test_gate_on_victim_is_lowest_priority_even_when_starting(self):
        controller = qdo.Controller(make_config(co_residency_enabled=True))
        resident = controller._observe_resident(
            {"n27": "ready", "g20": "starting"}, 200
        )
        self.assertEqual(resident, "g20")


class ActTests(unittest.TestCase):
    def state(self, **changes):
        values = dict(
            now=1010,
            resident="n27",
            residents=frozenset({"n27"}),
            resident_since=1000,
            demand={"g20": 1},
            inflight={"n27": 0},
            waiting_since={"g20": 1000},
        )
        values.update(changes)
        return policy.QdoState(**values)

    def test_known_fit_gate_off_is_pre_pr_fenced_hold(self):
        state = self.state()
        cfg = make_config()
        baseline = policy.decide(state, cfg)
        decision = policy.decide(
            state,
            cfg,
            {"available": True, "headroom": 14 * GB},
            {"g20": 12 * GB},
        )
        self.assertEqual(decision, baseline)
        self.assertEqual(decision.action, policy.HOLD)
        self.assertEqual(decision.reason, "min_residency_hold")
        self.assertEqual(decision.fence, frozenset({"g20"}))
        self.assertNotEqual(decision.reason, "measured_fit")

    def test_known_fit_gate_off_honors_livelock_backoff(self):
        decision = policy.decide(
            self.state(now=1100, livelock_until=2000),
            make_config(),
            {"available": True, "headroom": 14 * GB},
            {"g20": 12 * GB},
        )
        self.assertEqual(decision.action, policy.HOLD)
        self.assertEqual(decision.reason, "livelock_backoff")
        self.assertEqual(decision.fence, frozenset({"g20"}))

    def test_gate_on_requires_matrix_and_sets_fence(self):
        cfg = make_config(
            co_residency_enabled=True,
            co_residency_allowed_sets=(frozenset({"n27", "g20"}),),
        )
        decision = policy.decide(
            self.state(now=1100),
            cfg,
            {"available": True, "headroom": 14 * GB},
            {"g20": 12 * GB},
        )
        self.assertEqual(decision.action, policy.LOAD)
        self.assertEqual(decision.reason, "measured_fit")
        self.assertEqual(decision.fence, frozenset({"g20"}))

    def test_gate_on_without_matrix_permission_stays_single_resident(self):
        decision = policy.decide(
            self.state(),
            make_config(co_residency_enabled=True),
            {"available": True, "headroom": 14 * GB},
            {"g20": 12 * GB},
        )
        self.assertEqual(decision.action, policy.HOLD)

    def test_signal_unavailable_uses_safe_single_resident_fallback(self):
        decision = policy.decide(
            self.state(now=1100),
            make_config(),
            {"available": False, "headroom": None},
            {"g20": 12 * GB},
        )
        self.assertEqual(decision.action, policy.SWAP)
        self.assertEqual(decision.evict, "n27")


if __name__ == "__main__":
    unittest.main(verbosity=2)
