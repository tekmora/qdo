"""Unit tests for the pure engine-queue helpers.

VRAM alone cannot see a full engine (2026-08-28: q27 at 100% KV with 22 queued
while the card read 79% free), so the lane's saturation also reads
ovms_current_graphs against the child's own --max_num_seqs. Both sides are
measured; every absence fails open, mirroring compute_vram_view.
"""

import contextlib
import io
import pathlib
import socket
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "files"))

import qdo  # noqa: E402


class ParseMaxNumSeqsTests(unittest.TestCase):
    def test_space_form(self):
        """Verify space-separated --max_num_seqs is parsed."""
        self.assertEqual(
            qdo.parse_max_num_seqs("/ovms/bin/ovms --max_num_seqs 3 --x"), 3
        )

    def test_equals_form(self):
        self.assertEqual(qdo.parse_max_num_seqs("--max_num_seqs=16"), 16)

    def test_absent_is_none_not_zero(self):
        self.assertIsNone(qdo.parse_max_num_seqs("/ovms/bin/ovms --cache_size 4"))

    def test_none_cmd(self):
        self.assertIsNone(qdo.parse_max_num_seqs(None))


class ParseRestPortTests(unittest.TestCase):
    def test_port_from_cmdline(self):
        """Verify --rest_port is extracted from a cmdline string."""
        self.assertEqual(
            qdo.parse_rest_port("/ovms/bin/ovms --rest_port 5803 --port 9106"), 5803
        )

    def test_absent_is_none(self):
        self.assertIsNone(qdo.parse_rest_port("/ovms/bin/ovms --port 9106"))


class ChildMetricsUrlTests(unittest.TestCase):
    def test_same_host_child_port(self):
        """Bypasses llama-swap's /upstream proxy, which 429s a probe exactly
        when the lane is saturated (per-model concurrencyLimit)."""
        self.assertEqual(
            qdo.child_metrics_url("http://llama-swap.ai.svc.cluster.local:80", 5803),
            "http://llama-swap.ai.svc.cluster.local:5803/metrics",
        )

    def test_never_routes_through_upstream_proxy(self):
        self.assertNotIn("/upstream/", qdo.child_metrics_url("http://h:80", 5800))


class ParseGraphsCompletedTests(unittest.TestCase):
    TEXT = (
        'ovms_graph_processing_time_us_count{method="Stream",name="q"} 6\n'
        'ovms_graph_processing_time_us_count{method="Unary",name="q"} 2\n'
        'ovms_graph_processing_time_us_count{method="ModelInferStream",name="q"} 0\n'
        'ovms_graph_processing_time_us_sum{method="Stream",name="q"} 12345\n'
        'ovms_current_graphs{name="q"} 8\n'
    )

    ACCEPTED = (
        'ovms_requests_accepted{api="V3",interface="REST",method="Stream",name="q"} 2\n'
        'ovms_requests_accepted{api="V3",interface="REST",method="Unary",name="q"} 50\n'
        'ovms_requests_accepted{api="KServe",interface="gRPC",method="ModelInfer",name="q"} 7\n'
        'ovms_graph_processing_time_us_count{method="Stream",name="q"} 0\n'
        'ovms_current_graphs{name="q"} 19\n'
    )

    def test_completed_is_v3_accepted_minus_held(self):
        """Live 2026-08-29: 52 V3 requests accepted, 19 held, completions
        flowing, histogram count 0 - the histogram would have false-alerted."""
        self.assertEqual(qdo.parse_graphs_completed(self.ACCEPTED), 33.0)

    def test_kserve_accepted_is_not_counted(self):
        """Verify KServe gRPC requests are excluded from V3 count."""
        text = self.ACCEPTED.replace(
            'method="Unary",name="q"} 50', 'method="Unary",name="q"} 20'
        )
        self.assertEqual(qdo.parse_graphs_completed(text), 3.0)

    def test_falls_back_to_the_histogram_when_accepted_is_absent(self):
        self.assertEqual(qdo.parse_graphs_completed(self.TEXT), 8.0)

    def test_sum_series_does_not_leak_into_count(self):
        """The _sum series shares the prefix; only _count must be summed."""
        self.assertEqual(qdo.parse_graphs_completed(self.TEXT), 8.0)

    def test_absent_is_none(self):
        """Verify missing accepted and histogram returns None."""
        self.assertIsNone(
            qdo.parse_graphs_completed('ovms_current_graphs{name="q"} 8\n')
        )
        self.assertIsNone(qdo.parse_graphs_completed(""))


class ParseCurrentGraphsTests(unittest.TestCase):
    def test_labeled_gauge(self):
        text = '# TYPE ovms_current_graphs gauge\novms_current_graphs{name="qwen3-8-27b"} 13\n'
        self.assertEqual(qdo.parse_current_graphs(text), 13.0)

    def test_unlabeled_gauge(self):
        self.assertEqual(qdo.parse_current_graphs("ovms_current_graphs 2\n"), 2.0)

    def test_absent_is_none(self):
        self.assertIsNone(qdo.parse_current_graphs("ovms_requests_success 5\n"))

    def test_prefix_must_not_match_other_series(self):
        # ovms_current_requests must never satisfy the graphs lookup.
        self.assertIsNone(qdo.parse_current_graphs("ovms_current_requests 9\n"))

    def test_empty_and_none(self):
        self.assertIsNone(qdo.parse_current_graphs(""))
        self.assertIsNone(qdo.parse_current_graphs(None))


class EngineQueueViewTests(unittest.TestCase):
    def test_empty_is_unavailable_and_never_saturated(self):
        v = qdo.compute_engine_queue_view({}, 3, 0.5)
        self.assertFalse(v["available"])
        self.assertFalse(v["saturated"])

    def test_missing_graphs_fails_open(self):
        v = qdo.compute_engine_queue_view({"m": {"graphs": None, "slots": 3}}, 3, 0.5)
        self.assertFalse(v["available"])
        self.assertFalse(v["saturated"])

    def test_missing_slots_fails_open(self):
        """Verify None slots yields unavailable, not saturated."""
        v = qdo.compute_engine_queue_view(
            {"m": {"graphs": 22.0, "slots": None}}, 3, 0.5
        )
        self.assertFalse(v["available"])
        self.assertFalse(v["saturated"])

    def test_full_slots_with_no_queue_is_not_saturated(self):
        # slots 3, ratio 0.5 -> offset 1. A busy engine is not a backed-up one:
        # saturation needs a queue, never merely full slots.
        v = qdo.compute_engine_queue_view({"m": {"graphs": 3.0, "slots": 3}}, 3, 0.5)
        self.assertTrue(v["available"])
        self.assertFalse(v["saturated"])
        self.assertEqual(v["models"]["m"]["queued"], 0.0)

    def test_first_queued_request_saturates_a_small_lane(self):
        v = qdo.compute_engine_queue_view({"m": {"graphs": 4.0, "slots": 3}}, 3, 0.5)
        self.assertTrue(v["saturated"])
        self.assertEqual(v["models"]["m"]["tolerated"], 1)

    def test_boundary_exactly_slots_plus_tolerance_saturates(self):
        v = qdo.compute_engine_queue_view({"m": {"graphs": 4.0, "slots": 3}}, 3, 1.0)
        self.assertFalse(v["saturated"])
        v = qdo.compute_engine_queue_view({"m": {"graphs": 6.0, "slots": 3}}, 3, 1.0)
        self.assertTrue(v["saturated"])

    def test_flood_saturates(self):
        # The observed incident shape: 22 requests against 2 slots.
        v = qdo.compute_engine_queue_view({"m": {"graphs": 22.0, "slots": 2}}, 3, 0.5)
        self.assertTrue(v["saturated"])
        self.assertEqual(v["models"]["m"]["queued"], 20.0)

    def test_any_model_saturates_the_lane(self):
        v = qdo.compute_engine_queue_view(
            {
                "idle": {"graphs": 1.0, "slots": 16},
                "full": {"graphs": 9.0, "slots": 2},
            },
            3,
            0.5,
        )
        self.assertTrue(v["saturated"])


class ParseExecutorCapacityTests(unittest.TestCase):
    """The lane exporter republishes the executor's own {All, Scheduled}."""

    LIVE = (
        'llamaswap_ovms_requests_all{model="qwythos-9b-v2"} 28\n'
        'llamaswap_ovms_requests_scheduled{model="qwythos-9b-v2"} 10\n'
        'llamaswap_ovms_executor_sample_age_seconds{model="qwythos-9b-v2"} 0.4\n'
    )

    def test_fresh_pair_is_read(self):
        """Verify a fresh All/Scheduled pair is returned."""
        self.assertEqual(
            qdo.parse_executor_capacity(self.LIVE, "qwythos-9b-v2", 60),
            {"all": 28.0, "scheduled": 10.0},
        )

    def test_a_stale_pair_is_absent_not_trusted(self):
        """NEGATIVE CONTROL: an old sample must fall back, never steer."""
        stale = self.LIVE.replace("} 0.4", "} 61")
        self.assertIsNone(qdo.parse_executor_capacity(stale, "qwythos-9b-v2", 60))

    def test_another_models_series_is_never_borrowed(self):
        """NEGATIVE CONTROL: label matching, not a bare prefix search."""
        self.assertIsNone(qdo.parse_executor_capacity(self.LIVE, "qwen3-8-27b", 60))

    def test_a_half_present_pair_is_absent(self):
        """Verify a missing Scheduled series returns None."""
        half = self.LIVE.replace(
            'llamaswap_ovms_requests_scheduled{model="qwythos-9b-v2"} 10\n', ""
        )
        self.assertIsNone(qdo.parse_executor_capacity(half, "qwythos-9b-v2", 60))

    def test_empty_page_is_absent(self):
        """Verify empty metrics page returns None."""
        self.assertIsNone(qdo.parse_executor_capacity("", "qwythos-9b-v2", 60))

    def test_exporter_url_is_the_lane_host_on_its_own_port(self):
        """Verify exporter URL reuses the host with its own port."""
        self.assertEqual(
            qdo.exporter_metrics_url(
                "http://llama-swap-b580.ai.svc.cluster.local:80", 9109
            ),
            "http://llama-swap-b580.ai.svc.cluster.local:9109/metrics",
        )


class MeasuredEngineQueueViewTests(unittest.TestCase):
    """--max_num_seqs is an upper limit, not what the engine schedules now."""

    def test_capacity_stays_configured_and_concurrency_holds_when_queue_clears(self):
        """Verify capacity stays configured and measured concurrency holds once idle."""
        queued = {
            "slots": 16,
            "measured": {"all": 6.0, "scheduled": 4.0},
        }
        idle = {**queued, "measured": {"all": 2.0, "scheduled": 2.0}}
        busy = qdo.compute_engine_queue_view({"m": queued}, 3, 0.5)["models"]["m"]
        self.assertEqual(
            busy,
            {
                "graphs": 6.0,
                "slots": 4.0,
                "capacity": 16,
                "concurrency": 4.0,
                "concurrency_basis": "measured",
                "queued": 2.0,
                "tolerated": 0,
            },
        )
        held = {**idle, "held_concurrency": busy["concurrency"]}
        view = qdo.compute_engine_queue_view({"m": held}, 3, 0.5)["models"]["m"]
        self.assertEqual(
            view,
            {
                "graphs": 2.0,
                "slots": 16,
                "capacity": 16,
                "concurrency": 4.0,
                "concurrency_basis": "measured",
                "queued": 0.0,
                "tolerated": 0,
            },
        )
        unmeasured = qdo.compute_engine_queue_view({"m": idle}, 3, 0.5)["models"]["m"]
        self.assertEqual(unmeasured["capacity"], 16)
        self.assertEqual(unmeasured["concurrency"], 16)
        self.assertEqual(unmeasured["concurrency_basis"], "unmeasured")

    def test_the_incident_shape_saturates_on_the_engines_own_verdict(self):
        """Verify measured scheduled capacity detects the incident shape."""
        # 2026-09-06 live: 28 held, 10 scheduled, KV 100%. Against the
        # configured 16 slots plus tolerance 3 this read NOT saturated, so the
        # b580 lane hold never engaged while turns ran to the agent timeout.
        configured = qdo.compute_engine_queue_view(
            {"q9": {"graphs": 28.0, "slots": 16}}, 3, 0.5
        )
        self.assertTrue(configured["saturated"])  # 28 >= 16+3, but only just
        borderline = qdo.compute_engine_queue_view(
            {"q9": {"graphs": 17.0, "slots": 16}}, 3, 0.5
        )
        self.assertFalse(borderline["saturated"])

        measured = qdo.compute_engine_queue_view(
            {
                "q9": {
                    "graphs": 17.0,
                    "slots": 16,
                    "measured": {"all": 17.0, "scheduled": 10.0},
                }
            },
            3,
            0.5,
        )
        self.assertTrue(measured["saturated"])
        self.assertEqual(measured["models"]["q9"]["slots"], 10.0)
        self.assertEqual(measured["models"]["q9"]["queued"], 7.0)
        self.assertEqual(measured["models"]["q9"]["tolerated"], 0)

    def test_all_equals_scheduled_is_not_saturated(self):
        """NEGATIVE CONTROL: a full engine with no queue is healthy."""
        view = qdo.compute_engine_queue_view(
            {
                "q9": {
                    "graphs": 16.0,
                    "slots": 16,
                    "measured": {"all": 16.0, "scheduled": 16.0},
                }
            },
            3,
            0.5,
        )
        self.assertTrue(view["available"])
        self.assertFalse(view["saturated"])
        self.assertEqual(view["models"]["q9"]["queued"], 0.0)

    def test_a_busy_engine_without_queue_keeps_its_configured_capacity(self):
        """Verify no-queue engines keep configured slots, not measured."""
        # 2026-10-20 live: q27 ran 1 of 2 slots and qwythos 5 of 16 with no
        # queue, the envelope published slots == scheduled, and the pool
        # free-slot route read 0, so the local lane refused every call.
        view = qdo.compute_engine_queue_view(
            {
                "q27": {
                    "graphs": 1.0,
                    "slots": 2,
                    "measured": {"all": 1.0, "scheduled": 1.0},
                },
                "q9": {
                    "graphs": 5.0,
                    "slots": 16,
                    "measured": {"all": 5.0, "scheduled": 5.0},
                },
            },
            3,
            0.5,
        )
        self.assertFalse(view["saturated"])
        self.assertEqual(view["models"]["q27"]["slots"], 2)
        self.assertEqual(view["models"]["q9"]["slots"], 16)
        self.assertEqual(view["models"]["q9"]["queued"], 0.0)

    def test_an_engine_scheduling_past_its_flag_keeps_the_measured_figure(self):
        """Verify measured scheduled above the flag is preserved."""
        view = qdo.compute_engine_queue_view(
            {
                "q9": {
                    "graphs": 18.0,
                    "slots": 16,
                    "measured": {"all": 18.0, "scheduled": 18.0},
                }
            },
            3,
            0.5,
        )
        self.assertEqual(view["models"]["q9"]["slots"], 18.0)

    def test_no_allowance_can_reopen_a_measured_queue(self):
        """NEGATIVE CONTROL: the tolerance must not survive on the measured path."""
        for allowance in (0, 3, 99):
            for ratio in (0.0, 0.5, 4.0):
                view = qdo.compute_engine_queue_view(
                    {"q9": {"slots": 16, "measured": {"all": 11.0, "scheduled": 10.0}}},
                    allowance,
                    ratio,
                )
                self.assertTrue(view["saturated"])

    def test_an_absent_pair_falls_back_to_the_configured_slots(self):
        """Verify None measured falls back to configured slots."""
        view = qdo.compute_engine_queue_view(
            {"q9": {"graphs": 17.0, "slots": 16, "measured": None}}, 3, 0.5
        )
        self.assertFalse(view["saturated"])
        self.assertEqual(view["models"]["q9"]["slots"], 16)

    def test_a_measured_pair_without_configured_slots_publishes_no_capacity(self):
        """Verify a measured pair without configured slots publishes no entry."""
        view = qdo.compute_engine_queue_view(
            {
                "q9": {
                    "graphs": None,
                    "slots": None,
                    "measured": {"all": 9.0, "scheduled": 4.0},
                }
            },
            3,
            0.5,
        )
        self.assertEqual(view, {"available": False, "saturated": False, "models": {}})


class EffectiveAllowanceTests(unittest.TestCase):
    """The flat allowance was a different latency budget on every engine."""

    def test_small_lane_tightens(self):
        # q27: 2 slots. Old rule tolerated 3 queued (~25 min at 500-660 s per
        # call, and every one of the 35 agent timeouts on 2026-08-30 was q27).
        self.assertEqual(qdo.effective_allowance(2, 3, 0.5), 1)

    def test_large_lane_is_unchanged(self):
        # q9: 16 slots. 16 * 0.5 = 8, capped by the ceiling back to the old 3,
        # so the lane that was never timing out keeps its exact behaviour.
        self.assertEqual(qdo.effective_allowance(16, 3, 0.5), 3)

    def test_ceiling_can_only_tighten_never_loosen(self):
        # Negative control: no slot count and no ratio may exceed `allowance`.
        for slots in range(1, 65):
            for ratio in (0.5, 1.0, 2.0, 4.0):
                self.assertLessEqual(qdo.effective_allowance(slots, 3, ratio), 3)

    def test_single_slot_still_tolerates_one(self):
        # Floor of 1: saturating the instant the only slot is busy would churn.
        self.assertEqual(qdo.effective_allowance(1, 3, 0.5), 1)

    def test_ratio_zero_would_still_not_starve(self):
        self.assertEqual(qdo.effective_allowance(16, 3, 0.0), 1)

    def test_zero_slots_contributes_nothing(self):
        v = qdo.compute_engine_queue_view({"m": {"graphs": 4.0, "slots": 0}}, 3, 0.5)
        self.assertFalse(v["available"])


class KvKneeTests(unittest.TestCase):
    """Measured KV usage at the knee (0.85) publishes kv_full; unknown adds nothing."""

    def view(self, kv, slots=16, scheduled=4.0, threshold=0.85):
        """Build a single-model engine view with the given KV usage."""
        m = {
            "graphs": scheduled,
            "slots": slots,
            "measured": {"all": scheduled, "scheduled": scheduled},
            "kv_usage": kv,
        }
        return qdo.compute_engine_queue_view({"m": m}, 3, 0.5, threshold)["models"]["m"]

    def test_at_threshold_is_full(self):
        """Verify KV at threshold is marked full."""
        e = self.view(0.85)
        self.assertTrue(e["kv_full"])
        self.assertEqual(e["kv_usage"], 0.85)

    def test_below_threshold_is_not_full(self):
        """Verify KV just below threshold is not marked full."""
        self.assertFalse(self.view(0.84)["kv_full"])

    def test_missing_kv_adds_no_fields(self):
        """Verify None KV omits kv_full and kv_usage keys."""
        e = self.view(None)
        self.assertNotIn("kv_full", e)
        self.assertNotIn("kv_usage", e)
        self.assertEqual(e["slots"], 16)

    def test_two_slot_engine_one_scheduled_half_kv_admits(self):
        """Verify a half-used KV on a small engine is not full."""
        e = self.view(0.5, slots=2, scheduled=1.0)
        self.assertFalse(e["kv_full"])
        self.assertEqual(e["slots"], 2)

    def test_fallback_path_carries_kv(self):
        """Verify the configured-slots fallback still reads KV."""
        v = qdo.compute_engine_queue_view(
            {"m": {"graphs": 1.0, "slots": 2, "kv_usage": 0.9}}, 3, 0.5, 0.85
        )
        self.assertTrue(v["models"]["m"]["kv_full"])

    def test_default_threshold_is_the_module_constant(self):
        """Verify the default KV knee matches the module constant."""
        self.assertEqual(qdo.ENGINE_KV_KNEE_THRESHOLD, 0.85)
        v = qdo.compute_engine_queue_view(
            {"m": {"graphs": 1.0, "slots": 2, "kv_usage": 0.85}}, 3, 0.5
        )
        self.assertTrue(v["models"]["m"]["kv_full"])


class ParseKvUsageTests(unittest.TestCase):
    TEXT = (
        'llamaswap_ovms_kv_cache_usage_ratio{model="m"} 0.862\n'
        'llamaswap_ovms_executor_sample_age_seconds{model="m"} 1.5\n'
    )

    def test_fresh_sample(self):
        """Verify a fresh KV usage sample is returned."""
        self.assertEqual(qdo.parse_kv_usage(self.TEXT, "m", 60), 0.862)

    def test_stale_sample_is_unknown(self):
        """Verify an aged-out sample returns None."""
        self.assertIsNone(qdo.parse_kv_usage(self.TEXT, "m", 1))

    def test_absent_is_none_not_zero(self):
        """Verify missing or wrong-model KV returns None."""
        self.assertIsNone(qdo.parse_kv_usage("", "m", 60))
        self.assertIsNone(qdo.parse_kv_usage(self.TEXT, "other", 60))


class _FakeHTTPResponse(io.BytesIO):
    def __enter__(self):
        """Enter the fake HTTP response context."""
        return self

    def __exit__(self, *_exc):
        """Exit the fake HTTP response context without suppressing exceptions."""
        return False


class EngineQueueProbeTests(unittest.TestCase):
    """Hermetic tests for Controller._probe_child_metrics and _probe_engine_queue."""

    BASE_URL = "http://llama-swap.ai.svc.cluster.local:80"
    EXPORTER_PORT = 9109
    PROBE_TIMEOUT = 3.0

    def setUp(self):
        """Patch engine-queue globals, disable DNS, and construct a controller."""
        env_patcher = mock.patch.multiple(
            qdo,
            BASE_URL=self.BASE_URL,
            ENGINE_QUEUE_SOURCE="llamaswap",
            ENGINE_QUEUE_EXPORTER_PORT=self.EXPORTER_PORT,
            ENGINE_QUEUE_PROBE_TIMEOUT=self.PROBE_TIMEOUT,
            ENGINE_QUEUE_EXPORTER_MAX_STALE_SECONDS=60.0,
            ENGINE_QUEUE_ALLOWANCE=3,
            ENGINE_QUEUE_ALLOWANCE_RATIO=0.5,
        )
        dns_patcher = mock.patch.object(
            socket,
            "getaddrinfo",
            side_effect=AssertionError("socket.getaddrinfo disabled in unit tests"),
        )
        env_patcher.start()
        dns_patcher.start()
        self.addCleanup(dns_patcher.stop)
        self.addCleanup(env_patcher.stop)
        self.controller = qdo.Controller(qdo.policy.QdoConfig(arbitrated={}))
        self.opened = []

    def install_urlopen(self, routes):
        """Patch urlopen to serve canned responses or raise exceptions per URL."""

        def fake_urlopen(url, timeout=None):
            """Return the next configured response for *url* and record the call."""
            self.opened.append((url, timeout))
            if url not in routes:
                raise AssertionError(f"unexpected URL opened: {url}")
            outcome = routes[url]
            if isinstance(outcome, list):
                outcome = outcome.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return _FakeHTTPResponse(outcome.encode("utf-8"))

        patcher = mock.patch.object(qdo.urllib.request, "urlopen", fake_urlopen)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_probe_child_metrics_returns_graphs_and_completed(self):
        """Verify _probe_child_metrics parses current and completed graphs."""
        child_url = qdo.child_metrics_url(self.BASE_URL, 5803)
        self.install_urlopen({child_url: ParseGraphsCompletedTests.ACCEPTED})

        pair = self.controller._probe_child_metrics("qwythos-9b-v2", 5803)

        self.assertEqual(pair, (19.0, 33.0))
        self.assertEqual(self.opened, [(child_url, self.PROBE_TIMEOUT)])
        self.assertEqual(self.controller.metrics["engine_queue_probe_errors_total"], 0)

    def test_probe_child_metrics_handles_errors_and_missing_gauges(self):
        """Verify _probe_child_metrics fails open on transport errors and missing gauges."""
        child_url = qdo.child_metrics_url(self.BASE_URL, 5803)
        self.install_urlopen(
            {
                child_url: [
                    OSError("connection refused"),
                    TimeoutError("timed out"),
                    "ovms_requests_success 5\n",
                ]
            }
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                self.controller._probe_child_metrics("qwythos-9b-v2", 5803),
                (None, None),
            )
            self.assertEqual(
                self.controller.metrics["engine_queue_probe_errors_total"], 1
            )
            self.assertEqual(
                self.controller._probe_child_metrics("qwythos-9b-v2", 5803),
                (None, None),
            )
            self.assertEqual(
                self.controller.metrics["engine_queue_probe_errors_total"], 2
            )
            self.assertEqual(
                self.controller._probe_child_metrics("qwythos-9b-v2", 5803),
                (None, None),
            )
        self.assertEqual(self.controller.metrics["engine_queue_probe_errors_total"], 2)

    def test_probe_engine_queue_ready_entry_populates_view_and_engine_gauges(self):
        """Verify _probe_engine_queue populates view, gauges, and rendered metrics."""
        exporter_url = qdo.exporter_metrics_url(self.BASE_URL, self.EXPORTER_PORT)
        child_url = qdo.child_metrics_url(self.BASE_URL, 5803)
        self.install_urlopen(
            {
                exporter_url: ParseExecutorCapacityTests.LIVE,
                child_url: ParseGraphsCompletedTests.ACCEPTED,
            }
        )
        entry = {
            "model": "qwythos-9b-v2",
            "state": "ready",
            "cmd": "/ovms/bin/ovms --max_num_seqs 16 --rest_port 5803",
        }

        view = self.controller._probe_engine_queue([entry])

        self.assertEqual(
            self.opened,
            [(exporter_url, self.PROBE_TIMEOUT), (child_url, self.PROBE_TIMEOUT)],
        )
        self.assertTrue(view["available"])
        self.assertEqual(
            view["models"]["qwythos-9b-v2"],
            {
                "graphs": 28.0,
                "slots": 10.0,
                "capacity": 16,
                "concurrency": 10.0,
                "concurrency_basis": "measured",
                "queued": 18.0,
                "tolerated": 0,
            },
        )
        self.assertEqual(
            self.controller.engine_gauges,
            {
                "qwythos-9b-v2": {
                    "graphs": 28.0,
                    "slots": 10.0,
                    "capacity": 16,
                    "concurrency": 10.0,
                    "queued": 18.0,
                    "completed": 33.0,
                }
            },
        )
        metrics = self.controller.render()
        self.assertIn('qdo_engine_capacity{model="qwythos-9b-v2"} 16\n', metrics)
        self.assertIn('qdo_engine_concurrency{model="qwythos-9b-v2"} 10\n', metrics)

    def test_engine_concurrency_is_held_until_the_model_leaves_ready(self):
        """Verify positive measured concurrency persists across idle polls until reload."""
        name = "qwythos-9b-v2"
        exporter_url = qdo.exporter_metrics_url(self.BASE_URL, self.EXPORTER_PORT)
        child_url = qdo.child_metrics_url(self.BASE_URL, 5803)
        busy = ParseExecutorCapacityTests.LIVE
        stalled = busy.replace("} 10\n", "} 0\n")
        idle = busy.replace("} 28\n", "} 0\n").replace("} 10\n", "} 0\n")
        replay = busy.replace("} 0.4\n", "} 5.4\n")
        self.install_urlopen(
            {
                exporter_url: [busy, stalled, idle, "", "", replay, idle, busy, idle],
                child_url: ParseGraphsCompletedTests.ACCEPTED,
            }
        )
        entry = {
            "model": name,
            "state": "ready",
            "cmd": "/ovms/bin/ovms --max_num_seqs 16 --rest_port 5803",
        }
        with mock.patch.object(qdo.time, "time") as clock:
            for now, expected in enumerate((10.0, 0.0, 10.0, 10.0), start=100):
                clock.return_value = now
                view = self.controller._probe_engine_queue([entry])["models"][name]
                self.assertEqual(view["concurrency"], expected)
                self.assertEqual(view["concurrency_basis"], "measured")
            clock.return_value = 104.0
            self.controller._probe_engine_queue([{**entry, "state": "starting"}])

            for now, slots, queued, saturated in (
                (105.0, 10.0, 18.0, True),
                (106.0, 16, 0.0, False),
            ):
                with self.subTest(now=now):
                    clock.return_value = now
                    view = self.controller._probe_engine_queue([entry])
                    reloaded = view["models"][name]
                    self.assertEqual(reloaded["concurrency"], 16)
                    self.assertEqual(reloaded["concurrency_basis"], "unmeasured")
                    self.assertEqual(reloaded["slots"], slots)
                    self.assertEqual(reloaded["queued"], queued)
                    self.assertIs(view["saturated"], saturated)

            for now in (107.0, 108.0):
                with self.subTest(now=now):
                    clock.return_value = now
                    view = self.controller._probe_engine_queue([entry])["models"][name]
                    self.assertEqual(view["concurrency"], 10.0)
                    self.assertEqual(view["concurrency_basis"], "measured")

    def test_engine_concurrency_cannot_be_seeded_without_sample_time_after_reload(self):
        """Verify missing or invalid sample age after reload keeps concurrency unmeasured."""
        name = "qwythos-9b-v2"
        exporter_url = qdo.exporter_metrics_url(self.BASE_URL, self.EXPORTER_PORT)
        child_url = qdo.child_metrics_url(self.BASE_URL, 5803)
        busy = ParseExecutorCapacityTests.LIVE
        no_age = busy.rsplit("\n", 2)[0] + "\n"
        invalid_age = busy.replace("} 0.4\n", "} -1\n")
        idle = busy.replace("} 28\n", "} 0\n").replace("} 10\n", "} 0\n")
        self.install_urlopen(
            {
                exporter_url: [busy, "", no_age, invalid_age, idle],
                child_url: "ovms_current_graphs 0\n",
            }
        )
        entry = {
            "model": name,
            "state": "ready",
            "cmd": "/ovms/bin/ovms --max_num_seqs 16 --rest_port 5803",
        }
        with mock.patch.object(qdo.time, "time") as clock:
            clock.return_value = 100.0
            self.controller._probe_engine_queue([entry])
            clock.return_value = 101.0
            self.controller._probe_engine_queue([])
            for now in (102.0, 103.0, 104.0):
                with self.subTest(now=now):
                    clock.return_value = now
                    view = self.controller._probe_engine_queue([entry])["models"][name]
                    self.assertEqual(view["concurrency"], 16)
                    self.assertEqual(view["concurrency_basis"], "unmeasured")

    def assert_skips_child_probes(self, entries, exporter_body):
        """Probe *entries* with *exporter_body* and assert no child metrics open."""
        exporter_url = qdo.exporter_metrics_url(self.BASE_URL, self.EXPORTER_PORT)
        self.install_urlopen({exporter_url: exporter_body})

        view = self.controller._probe_engine_queue(entries)

        self.assertEqual(self.opened, [(exporter_url, self.PROBE_TIMEOUT)])
        self.assertEqual(view["models"], {})
        self.assertEqual(self.controller.engine_gauges, {})

    def test_probe_engine_queue_never_probes_non_ready_entry(self):
        """Verify non-ready child states are skipped without opening child metrics."""
        entries = [
            {
                "model": "qwythos-9b-v2",
                "state": state,
                "cmd": "/ovms/bin/ovms --max_num_seqs 16 --rest_port 5803",
            }
            for state in ("starting", "stopping", "unloaded")
        ]
        self.assert_skips_child_probes(entries, ParseExecutorCapacityTests.LIVE)

    def test_probe_engine_queue_exporter_failure_still_probes_ready_children(self):
        """Verify an unreachable exporter falls back to probing ready children directly."""
        exporter_url = qdo.exporter_metrics_url(self.BASE_URL, self.EXPORTER_PORT)
        child_url = qdo.child_metrics_url(self.BASE_URL, 5803)
        self.install_urlopen(
            {
                exporter_url: OSError("exporter unreachable"),
                child_url: ParseGraphsCompletedTests.ACCEPTED,
            }
        )
        entry = {
            "model": "qwythos-9b-v2",
            "state": "ready",
            "cmd": "/ovms/bin/ovms --max_num_seqs 16 --rest_port 5803",
        }

        with contextlib.redirect_stdout(io.StringIO()):
            view = self.controller._probe_engine_queue([entry])

        self.assertEqual(
            self.opened,
            [(exporter_url, self.PROBE_TIMEOUT), (child_url, self.PROBE_TIMEOUT)],
        )
        self.assertEqual(self.controller.metrics["engine_queue_probe_errors_total"], 1)
        self.assertIn("lane-exporter", self.controller._probe_failure_logged)
        self.assertEqual(view["models"]["qwythos-9b-v2"]["graphs"], 19.0)
        self.assertEqual(view["models"]["qwythos-9b-v2"]["slots"], 16)
        self.assertEqual(
            self.controller.engine_gauges["qwythos-9b-v2"]["completed"], 33.0
        )

    def test_probe_engine_queue_non_llamaswap_source_opens_no_urls(self):
        """Verify setting ENGINE_QUEUE_SOURCE to none skips all metric HTTP probes."""
        self.install_urlopen({})
        entry = {
            "model": "qwythos-9b-v2",
            "state": "ready",
            "cmd": "/ovms/bin/ovms --max_num_seqs 16 --rest_port 5803",
        }
        with mock.patch.object(qdo, "ENGINE_QUEUE_SOURCE", "none"):
            view = self.controller._probe_engine_queue([entry])

        self.assertEqual(self.opened, [])
        self.assertEqual(view, {"available": False, "saturated": False, "models": {}})

    def test_probe_engine_queue_skips_entry_missing_slots_or_rest_port(self):
        """Verify ready entries missing --max_num_seqs or --rest_port are ignored."""
        entries = [
            {
                "model": "missing-slots",
                "state": "ready",
                "cmd": "/ovms/bin/ovms --rest_port 5801",
            },
            {
                "model": "missing-port",
                "state": "ready",
                "cmd": "/ovms/bin/ovms --max_num_seqs 8",
            },
        ]
        self.assert_skips_child_probes(entries, "")

    def test_note_probe_failure_rate_limits_and_logs_again_at_sixty_seconds(self):
        """Verify _note_probe_failure counts every error and rate-limits stdout to 60s."""
        output = io.StringIO()
        with (
            mock.patch.object(qdo.time, "monotonic", side_effect=[100.0, 159.9, 160.0]),
            contextlib.redirect_stdout(output),
        ):
            self.controller._note_probe_failure("q27", OSError("first"))
            self.assertEqual(len(output.getvalue().splitlines()), 1)
            self.assertEqual(
                self.controller.metrics["engine_queue_probe_errors_total"], 1
            )

            self.controller._note_probe_failure("q27", OSError("second"))
            self.assertEqual(len(output.getvalue().splitlines()), 1)
            self.assertEqual(
                self.controller.metrics["engine_queue_probe_errors_total"], 2
            )

            self.controller._note_probe_failure("q27", OSError("third"))
            self.assertEqual(len(output.getvalue().splitlines()), 2)
            self.assertEqual(
                self.controller.metrics["engine_queue_probe_errors_total"], 3
            )


if __name__ == "__main__":
    unittest.main()
