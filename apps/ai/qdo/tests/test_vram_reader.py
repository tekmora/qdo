"""On 2026-11-17 a tick waited on the VRAM read and the lane admit key expired.

The socket timeout bounds one socket operation, not a whole read, so the tick
must never wait on Prometheus: a reader thread measures, the tick takes the
last value with its age, and the envelope names a stale or failed read.
"""

import contextlib
import io
import json
import pathlib
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "files"))

import policy
import qdo

GB = 1024**3
# Upper bound for a thread to make progress; no passing test waits this long.
PROGRESS_BOUND = 30.0


def make_config():
    """Return a two-model QdoConfig for VRAM reader tests."""
    return policy.QdoConfig(
        arbitrated={
            "n27": policy.ModelPolicy(priority=100),
            "g20": policy.ModelPolicy(priority=50),
        },
    )


def prometheus_settings(**overrides):
    """Return a patcher configuring Prometheus VRAM reader globals."""
    values = {
        "VRAM_SOURCE": "prometheus",
        "PROMETHEUS_URL": "http://prom",
        "VRAM_READ_TIMEOUT": 3.0,
        "POLL_INTERVAL": 2.0,
        "VRAM_SCRAPE_INTERVAL_SECONDS": 30.0,
    }
    values.update(overrides)
    return mock.patch.multiple(qdo, **values)


class VramReaderStateTests(unittest.TestCase):
    def setUp(self):
        """Patch Prometheus globals and create a fresh VramReader."""
        settings = prometheus_settings()
        settings.start()
        self.addCleanup(settings.stop)
        self.reader = qdo.VramReader()

    def refresh(self, result):
        """Run one VramReader.refresh with patched read_vram_strict and return stdout."""
        output = io.StringIO()
        with (
            mock.patch.object(qdo, "read_vram_strict", side_effect=result),
            contextlib.redirect_stdout(output),
        ):
            self.reader.refresh()
        return output.getvalue()

    def test_bounds_derive_from_the_read_budget_and_the_scrape_interval(self):
        """Verify fresh and max-stale bounds derive from read and scrape intervals."""
        self.assertEqual(qdo.vram_fresh_seconds(), 10.0)
        self.assertEqual(qdo.vram_max_stale_seconds(), 60.0)

    def test_never_measured_is_unmeasured_without_values(self):
        """Verify an unread VramReader reports unmeasured with None values."""
        snap = self.reader.snapshot(100.0)
        self.assertEqual(snap["state"], "unmeasured")
        self.assertEqual((snap["used"], snap["capacity"]), (None, None))
        self.assertIsNone(snap["age_seconds"])

    def test_no_prometheus_source_is_disabled(self):
        """Verify an empty Prometheus URL reports state disabled without reading."""
        with mock.patch.object(qdo, "PROMETHEUS_URL", ""):
            with mock.patch.object(qdo, "read_vram_strict") as read:
                self.reader.refresh()
            self.assertEqual(self.reader.snapshot(100.0)["state"], "disabled")
        read.assert_not_called()

    def test_value_ages_from_fresh_to_stale_to_expired(self):
        """Verify stored VRAM measurements transition from fresh to stale to expired."""
        self.reader.store(8 * GB, 24 * GB, now=100.0)
        fresh = self.reader.snapshot(110.0)
        stale = self.reader.snapshot(110.1)
        last_stale = self.reader.snapshot(160.0)
        expired = self.reader.snapshot(160.1)
        self.assertEqual(fresh["state"], "fresh")
        self.assertEqual(stale["state"], "stale")
        self.assertEqual((stale["used"], stale["capacity"]), (8 * GB, 24 * GB))
        self.assertAlmostEqual(stale["age_seconds"], 10.1)
        self.assertEqual(last_stale["state"], "stale")
        self.assertEqual(expired["state"], "expired")
        self.assertEqual((expired["used"], expired["capacity"]), (None, None))
        self.assertAlmostEqual(expired["age_seconds"], 60.1)

    def test_failed_read_keeps_the_last_value_and_names_the_error(self):
        """Verify a failed refresh preserves the prior measurement and records the error."""
        self.refresh([(8 * GB, 24 * GB)])
        measured_at = self.reader.measured_at
        logged = self.refresh(TimeoutError("timed out"))
        snap = self.reader.snapshot(measured_at + 1.0)
        self.assertEqual((snap["used"], snap["capacity"]), (8 * GB, 24 * GB))
        self.assertEqual(snap["state"], "fresh")
        self.assertEqual(snap["error"], "TimeoutError")
        self.assertEqual(snap["failures_total"], 1)
        self.assertRegex(
            logged, r"vram read failed: TimeoutError \(last value age \d+\.\ds, state"
        )

    def test_missing_series_is_a_named_failure_not_a_measurement(self):
        """Verify a missing Prometheus series records NoSeries without updating values."""
        self.refresh([(8 * GB, 24 * GB)])
        measured_at = self.reader.measured_at
        self.refresh([(None, 24 * GB)])
        snap = self.reader.snapshot(measured_at + 1.0)
        self.assertEqual(snap["error"], "NoSeries")
        self.assertEqual((snap["used"], snap["capacity"]), (8 * GB, 24 * GB))
        self.assertEqual(self.reader.measured_at, measured_at)

    def test_first_read_failing_stays_unmeasured_by_name(self):
        """Verify an initial read failure stays unmeasured and logs the error."""
        logged = self.refresh(OSError("refused"))
        snap = self.reader.snapshot()
        self.assertEqual(snap["state"], "unmeasured")
        self.assertEqual(snap["error"], "OSError")
        self.assertIn("vram read failed: OSError (last value age none", logged)

    def test_success_clears_the_error(self):
        """Verify a subsequent successful refresh clears the recorded error."""
        self.refresh(TimeoutError("timed out"))
        self.refresh([(8 * GB, 24 * GB)])
        snap = self.reader.snapshot()
        self.assertIsNone(snap["error"])
        self.assertEqual(snap["failures_total"], 1)

    def test_failure_log_is_bounded_per_error_name(self):
        """Verify repeated identical errors are rate-limited while distinct errors log."""
        first = self.refresh(TimeoutError("timed out"))
        second = self.refresh(TimeoutError("timed out"))
        other = self.refresh(OSError("refused"))
        self.assertIn("TimeoutError", first)
        self.assertEqual(second, "")
        self.assertIn("OSError", other)
        self.assertEqual(self.reader.snapshot()["failures_total"], 3)

    def test_read_in_flight_past_its_budget_is_named_stalled(self):
        """Verify an in-flight read exceeding twice the read timeout reports ReadStalled."""
        self.reader.store(8 * GB, 24 * GB, now=100.0)
        self.reader.attempt_started = 102.0
        self.assertIsNone(self.reader.snapshot(108.0)["error"])
        self.assertEqual(self.reader.snapshot(108.1)["error"], "ReadStalled")


class VramMetricsTests(unittest.TestCase):
    def render(self, state, age):
        """Render controller metrics for a given VRAM signal state and age."""
        controller = qdo.Controller(make_config())
        controller.metrics["vram"].update(
            state=state, age_seconds=age, error="TimeoutError", failures_total=4
        )
        return controller.render()

    def test_stale_value_is_exported_with_its_age_and_failures(self):
        """Verify stale VRAM state exports stale=1, age, and failure count."""
        rendered = self.render("stale", 12.5)
        self.assertIn("qdo_vram_signal_stale 1\n", rendered)
        self.assertIn("qdo_vram_signal_age_seconds 12.5\n", rendered)
        self.assertIn("qdo_vram_read_failures_total 4\n", rendered)
        self.assertIn("# TYPE qdo_vram_read_failures_total counter\n", rendered)

    def test_fresh_and_unmeasured_values_are_not_stale(self):
        """Verify fresh and unmeasured VRAM states export stale=0."""
        self.assertIn("qdo_vram_signal_stale 0\n", self.render("fresh", 1.0))
        unmeasured = self.render("unmeasured", None)
        self.assertIn("qdo_vram_signal_stale 0\n", unmeasured)
        self.assertNotIn("qdo_vram_signal_age_seconds", unmeasured)

    def test_expired_value_is_stale(self):
        """Verify expired VRAM state exports stale=1."""
        self.assertIn("qdo_vram_signal_stale 1\n", self.render("expired", 61.0))


class OutOfBandObservationTests(unittest.TestCase):
    def setUp(self):
        """Patch lane settings and initialize a controller with n27 resident."""
        settings = prometheus_settings(
            LANE_NAME="b60", FENCE_REDIS_HOST="redis", POOL_LANES=[]
        )
        settings.start()
        self.addCleanup(settings.stop)
        self.controller = qdo.Controller(make_config())
        self.controller.resident = "n27"
        self.controller.resident_since = 100.0

    def test_observation_is_probed_once_with_its_own_residency(self):
        """Verify observe_out_of_band consumes a fresh tick observation once."""
        self.controller.learn_observation = ({"n27": "ready"}, "n27", 140.0, 100.0)
        with mock.patch.object(self.controller, "_learn_footprint") as learn:
            self.controller.observe_out_of_band(141.0)
            self.controller.observe_out_of_band(143.0)
        learn.assert_called_once_with({"n27": "ready"}, "n27", 140.0, 100.0)

    def test_observation_from_a_stopped_tick_is_not_probed(self):
        """Verify an observation older than vram_fresh_seconds is skipped."""
        self.controller.learn_observation = ({"n27": "ready"}, "n27", 140.0, 100.0)
        with mock.patch.object(self.controller, "_learn_footprint") as learn:
            self.controller.observe_out_of_band(150.1)
        learn.assert_not_called()

    def test_probe_answering_after_a_residency_change_is_discarded(self):
        """Verify a footprint probe that finishes after residency changes is dropped."""
        self.controller.footprint_candidates["n27"] = (20 * GB, 100.0)

        def swap_during_probe(_query):
            """Simulate a residency transition mid-probe."""
            self.controller.resident_since = 139.0
            return 20.0 * GB

        with (
            mock.patch.object(
                qdo, "_prometheus_single_vector", side_effect=swap_during_probe
            ),
            mock.patch.object(qdo, "redis_set_footprint") as persist,
        ):
            self.controller._learn_footprint({"n27": "ready"}, "n27", 140.0, 100.0)
        persist.assert_not_called()
        self.assertNotIn("n27", self.controller.footprint_candidates)
        self.assertNotIn("n27", self.controller.footprints)


class ReaderLoopTests(unittest.TestCase):
    def setUp(self):
        """Clear STOP before and after each reader loop test."""
        qdo.STOP.clear()
        self.addCleanup(qdo.STOP.clear)

    def test_reader_loop_finishes_the_running_read_then_stops(self):
        """Verify vram_reader_loop completes one cycle before exiting on STOP."""
        controller = mock.Mock()
        controller.vram_reader.refresh.side_effect = qdo.STOP.set
        worker = threading.Thread(
            target=qdo.vram_reader_loop, args=(controller,), daemon=True
        )
        worker.start()
        worker.join(timeout=PROGRESS_BOUND)
        self.assertFalse(worker.is_alive())
        controller.vram_reader.refresh.assert_called_once_with()
        controller.observe_out_of_band.assert_called_once()

    def test_reader_loop_survives_a_probe_fault(self):
        """Verify vram_reader_loop logs an observation error and continues polling."""
        controller = mock.Mock()
        controller.observe_out_of_band.side_effect = [RuntimeError("boom"), None]
        reads = []

        def refresh():
            """Count refresh calls and set STOP on the second call."""
            reads.append(1)
            if len(reads) == 2:
                qdo.STOP.set()

        controller.vram_reader.refresh.side_effect = refresh
        output = io.StringIO()
        with (
            mock.patch.object(qdo, "POLL_INTERVAL", 0.0),
            contextlib.redirect_stdout(output),
        ):
            qdo.vram_reader_loop(controller)
        self.assertEqual(controller.vram_reader.refresh.call_count, 2)
        self.assertIn("vram reader failed: RuntimeError('boom')", output.getvalue())


class StalledPrometheusTests(unittest.TestCase):
    """Planted case: Prometheus answers once, then blocks past the admit TTL."""

    TTL = 2.0

    def setUp(self):
        """Configure fast poll/TTL bounds and stall synchronization primitives."""
        qdo.STOP.clear()
        self.addCleanup(qdo.STOP.clear)
        settings = prometheus_settings(
            LANE_ADMIT_ENABLED=True,
            LANE_NAME="b60",
            FENCE_REDIS_HOST="redis",
            FENCE_BACKEND="none",
            LANE_ADMIT_TTL_SECONDS=self.TTL,
            POLL_INTERVAL=0.02,
            VRAM_READ_TIMEOUT=0.05,
            VRAM_SCRAPE_INTERVAL_SECONDS=0.3,
            POOL_LANES=[{"name": "b60"}],
        )
        settings.start()
        self.addCleanup(settings.stop)
        self.controller = qdo.Controller(make_config())
        self.controller.catalogue = ["g20", "n27"]
        self.stalled = threading.Event()
        self.release = threading.Event()
        self.writes = []
        self.written = threading.Condition()

    def blocked(self):
        """Block on release and raise TimeoutError while stalled is set."""
        if self.stalled.is_set():
            self.release.wait(PROGRESS_BOUND)
            raise TimeoutError("timed out")

    def prometheus_scalar(self, query, timeout=None):
        """Return used or capacity bytes unless Prometheus is stalled."""
        self.blocked()
        return 8.0 * GB if query == qdo.VRAM_USED_QUERY else 24.0 * GB

    def prometheus_vector(self, _query):
        """Return None unless Prometheus is stalled."""
        self.blocked()
        return None

    def pool_lanes(self):
        """Return empty pool readings unless Prometheus is stalled."""
        self.blocked()
        return {}

    def record(self, lane, payload):
        """Record a published lane-admit envelope and wake waiting predicates."""
        with self.written:
            self.writes.append((time.monotonic(), lane, json.loads(payload)))
            self.written.notify_all()

    def wait_for(self, predicate, bound):
        """Wait up to *bound* seconds until *predicate* holds over recorded writes."""
        with self.written:
            self.written.wait_for(lambda: predicate(self.writes), timeout=bound)
            return list(self.writes)

    @staticmethod
    def fetch_json(url, *_args, **_kwargs):
        """Return canned /running or empty /data payloads."""
        if "running" in url:
            return {"running": [{"model": "n27", "state": "ready"}]}
        return {"data": []}

    @staticmethod
    def states(writes, since=0.0):
        """Return published VRAM states for writes at or after *since*."""
        return [w[2]["vram"]["state"] for w in writes if w[0] >= since]

    def run_stall_cycle(self):
        """Run poll and reader threads across fresh, stalled, and recovered phases."""
        controller = self.controller
        output = io.StringIO()
        threads = [
            threading.Thread(target=qdo.poll_loop, args=(controller,), daemon=True),
            threading.Thread(
                target=qdo.vram_reader_loop, args=(controller,), daemon=True
            ),
        ]
        with (
            mock.patch.object(qdo, "_prometheus_scalar", self.prometheus_scalar),
            mock.patch.object(qdo, "_prometheus_single_vector", self.prometheus_vector),
            mock.patch.object(qdo, "read_pool_lanes", self.pool_lanes),
            mock.patch.object(qdo, "redis_set_lane_admit", self.record),
            mock.patch.object(qdo, "redis_get_footprint", return_value=None),
            mock.patch.object(qdo, "redis_set_footprint"),
            mock.patch.object(qdo, "fetch_json", self.fetch_json),
            mock.patch.object(qdo, "fetch_inflight_snapshot", return_value=[]),
            mock.patch.object(
                qdo.urllib.request, "urlopen", side_effect=OSError("no network")
            ),
            mock.patch.object(controller, "await_first_catalogue"),
            mock.patch.object(controller, "_routed_demand", return_value=set()),
            mock.patch.object(controller, "_observe_catalogue"),
            mock.patch.object(controller, "_restore_startup_caches_once"),
            mock.patch.object(controller, "_learn_load_duration"),
            contextlib.redirect_stdout(output),
        ):
            try:
                for thread in threads:
                    thread.start()
                self.wait_for(lambda w: "fresh" in self.states(w), PROGRESS_BOUND)
                stall_at = time.monotonic()
                self.stalled.set()
                self.wait_for(
                    lambda w: self.states(w, stall_at).count("expired") >= 3,
                    3 * self.TTL,
                )
                stall_end = time.monotonic()
                self.stalled.clear()
                self.release.set()
                recovered_from = len(self.writes)
                self.wait_for(
                    lambda w: "fresh" in self.states(w[recovered_from:]),
                    PROGRESS_BOUND,
                )
            finally:
                qdo.STOP.set()
                self.stalled.clear()
                self.release.set()
                for thread in threads:
                    thread.join(timeout=PROGRESS_BOUND)
        return threads, stall_at, stall_end, recovered_from, output

    def test_stalled_prometheus_keeps_lane_admit_live_with_stale_marker(self):
        """Verify lane admit keeps publishing through a Prometheus stall and recovers."""
        threads, stall_at, stall_end, recovered_from, output = self.run_stall_cycle()
        self.assertFalse(any(thread.is_alive() for thread in threads))
        writes = list(self.writes)
        self.assertEqual({lane for _at, lane, _payload in writes}, {"b60"})
        during = [w for w in writes if stall_at <= w[0] <= stall_end]
        times = [stall_at] + [at for at, _lane, _payload in during] + [stall_end]
        longest_gap = max(b - a for a, b in zip(times, times[1:], strict=False))
        self.assertLess(
            longest_gap, self.TTL, "lane admit key expired while Prometheus stalled"
        )
        self.assertGreater(stall_end - stall_at, qdo.vram_max_stale_seconds())
        stale = [p for _at, _lane, p in during if p["vram"]["state"] == "stale"]
        expired = [p for _at, _lane, p in during if p["vram"]["state"] == "expired"]
        self.assertTrue(stale, "no stale marker published during the stall")
        self.assertGreaterEqual(len(expired), 3)
        for payload in stale:
            # The last measured headroom stays in use, marked with its age.
            self.assertEqual(payload["free_bytes"], 16.0 * GB)
            self.assertGreaterEqual(
                payload["vram"]["age_seconds"], round(qdo.vram_fresh_seconds(), 1)
            )
        self.assertEqual(stale[-1]["vram"]["error"], "ReadStalled")
        for payload in expired:
            # Fail closed on the value by name; the lane itself stays published.
            self.assertIsNone(payload["free_bytes"])
            self.assertEqual(payload["vram"]["error"], "ReadStalled")
            self.assertGreaterEqual(
                payload["vram"]["age_seconds"],
                round(qdo.vram_max_stale_seconds(), 1),
            )
        for payload in stale + expired:
            self.assertEqual(payload["version"], 2)
            self.assertEqual(payload["models"], {"g20": 1, "n27": 1})
            self.assertEqual(payload["ready"], ["n27"])
        ages = [p["vram"]["age_seconds"] for p in stale + expired]
        self.assertEqual(ages, sorted(ages))
        self.assertGreater(ages[-1], ages[0])
        recovered = [p for _at, _lane, p in writes[recovered_from:]]
        fresh = [p for p in recovered if p["vram"]["state"] == "fresh"]
        self.assertTrue(fresh, "value did not recover after Prometheus answered")
        self.assertEqual(fresh[-1]["free_bytes"], 16.0 * GB)
        self.assertIsNone(fresh[-1]["vram"]["error"])
        self.assertIn("vram read failed: TimeoutError", output.getvalue())
        self.assertNotIn("tick failed", output.getvalue())
        self.assertNotIn("lane admit publish failed", output.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
