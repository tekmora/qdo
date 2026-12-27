"""Unit tests for the cross-device pool placement view (ADR-0062).

All accelerator capacity is one dynamically-arbitrated pool: a model may land
on any device whose MEASURED free VRAM fits its MEASURED footprint, and the
device with the most room wins. These tests pin the two properties that keep
that from degrading into a pin: nothing is decided from a name, and an unknown
or unreadable measurement never becomes an implicit zero.

The lane-source tests cover the second half of "one pool": off-cluster devices
that carry no xe exporter (such as Ollama and LM Studio hosts) join through their own API, and report their VRAM signal as
UNAVAILABLE rather than fabricating a capacity.
"""

import io
import json
import pathlib
import sys
import tempfile
import time
import unittest
import urllib.error
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "files"))

import policy  # noqa: E402
import qdo  # noqa: E402

GB = 1000**3
HEADROOM = 1024**3

# Measured footprints (qdo_model_footprint_bytes), not IR size.
FOOTPRINTS = {
    "qwen3-8-27b": 22.1 * GB,
    "qwythos-9b": 5.6 * GB,
    "qwen3-5-4b": 3.5 * GB,
}
MODELS = sorted(FOOTPRINTS)
FOOTPRINTS_BY_LANE = {"b60": FOOTPRINTS, "b580": FOOTPRINTS}


class PoolPlacementTests(unittest.TestCase):
    def test_idle_card_wins_over_the_saturated_one(self):
        # The live failure ADR-0062 names: the B60 is full serving 27b while
        # the B580 idles. The 9b must be placed on the card with room.
        placement = policy.compute_pool_placement(
            {"b60": 3.5 * GB, "b580": 8.5 * GB},
            MODELS,
            FOOTPRINTS_BY_LANE,
            HEADROOM,
        )
        self.assertEqual(placement.preferred["qwythos-9b"], "b580")
        self.assertEqual(placement.fits["b60"]["qwythos-9b"], 0)
        self.assertEqual(placement.fits["b580"]["qwythos-9b"], 1)

    def test_big_engine_only_fits_the_big_card(self):
        # Physics, not a pin: 22.1 GB never fits 8.5 GB of measured free VRAM.
        placement = policy.compute_pool_placement(
            {"b60": 25.6 * GB, "b580": 8.5 * GB},
            MODELS,
            FOOTPRINTS_BY_LANE,
            HEADROOM,
        )
        self.assertEqual(placement.preferred["qwen3-8-27b"], "b60")
        self.assertEqual(placement.fits["b580"]["qwen3-8-27b"], 0)

    def test_the_same_model_moves_when_the_measurement_moves(self):
        # No name is bound to a card: flip the free VRAM and the choice flips.
        first = policy.compute_pool_placement(
            {"b60": 20 * GB, "b580": 8.5 * GB},
            MODELS,
            FOOTPRINTS_BY_LANE,
            HEADROOM,
        )
        second = policy.compute_pool_placement(
            {"b60": 6.0 * GB, "b580": 8.5 * GB},
            MODELS,
            FOOTPRINTS_BY_LANE,
            HEADROOM,
        )
        self.assertEqual(first.preferred["qwen3-5-4b"], "b60")
        self.assertEqual(second.preferred["qwen3-5-4b"], "b580")

    def test_no_card_fits_yields_no_preference(self):
        placement = policy.compute_pool_placement(
            {"b60": 1 * GB, "b580": 0.5 * GB},
            MODELS,
            FOOTPRINTS_BY_LANE,
            HEADROOM,
        )
        self.assertIsNone(placement.preferred["qwen3-8-27b"])
        self.assertIsNone(placement.preferred["qwythos-9b"])

    def test_unmeasured_model_claims_no_fit_anywhere(self):
        placement = policy.compute_pool_placement(
            {"b60": 25.6 * GB, "b580": 8.5 * GB},
            MODELS + ["qwen3-6-35b-a3b"],
            FOOTPRINTS_BY_LANE,
            HEADROOM,
        )
        self.assertIsNone(placement.preferred["qwen3-6-35b-a3b"])
        self.assertEqual(placement.fits["b60"]["qwen3-6-35b-a3b"], 0)
        self.assertEqual(placement.fits["b580"]["qwen3-6-35b-a3b"], 0)

    def test_unreadable_card_is_absent_never_empty(self):
        placement = policy.compute_pool_placement(
            {"b60": 25.6 * GB, "b580": None},
            MODELS,
            FOOTPRINTS_BY_LANE,
            HEADROOM,
        )
        self.assertNotIn("b580", placement.free_bytes)
        self.assertNotIn("b580", placement.fits)
        self.assertEqual(placement.preferred["qwythos-9b"], "b60")

    def test_headroom_reserve_is_enforced(self):
        # Free VRAM exactly equal to the footprint leaves no reserve, so the
        # card must not be offered (xe overcommit is silent, not an error).
        placement = policy.compute_pool_placement(
            {"b580": 5.6 * GB},
            ["qwythos-9b"],
            FOOTPRINTS_BY_LANE,
            HEADROOM,
        )
        self.assertEqual(placement.fits["b580"]["qwythos-9b"], 0)
        self.assertIsNone(placement.preferred["qwythos-9b"])

    def test_ties_are_deterministic(self):
        placement = policy.compute_pool_placement(
            {"b60": 9 * GB, "b580": 9 * GB},
            ["qwen3-5-4b"],
            FOOTPRINTS_BY_LANE,
            HEADROOM,
        )
        self.assertEqual(placement.preferred["qwen3-5-4b"], "b580")

    def test_each_lane_uses_its_own_measurement_for_the_same_model(self):
        placement = policy.compute_pool_placement(
            {"b60": 18 * GB, "b580": 18 * GB},
            ["qwen3-8-27b"],
            {
                "b60": {"qwen3-8-27b": 20.3 * GB},
                "b580": {"qwen3-8-27b": 15.9 * GB},
            },
            HEADROOM,
        )
        self.assertEqual(placement.fits["b60"]["qwen3-8-27b"], 0)
        self.assertEqual(placement.fits["b580"]["qwen3-8-27b"], 1)
        self.assertEqual(placement.preferred["qwen3-8-27b"], "b580")

    def test_empty_pool_is_inert(self):
        placement = policy.compute_pool_placement(
            {}, MODELS, FOOTPRINTS_BY_LANE, HEADROOM
        )
        self.assertEqual(placement.free_bytes, {})
        self.assertEqual(placement.fits, {})
        self.assertTrue(all(lane is None for lane in placement.preferred.values()))


class PoolRefreshTests(unittest.TestCase):
    def test_controller_reads_each_remote_lanes_own_footprints(self):
        """Verify pool refresh fetches per-lane footprints from Redis."""
        config = policy.QdoConfig(
            arbitrated={"qwen3-8-27b": policy.ModelPolicy(priority=100)},
            vram_headroom_bytes=HEADROOM,
        )
        controller = qdo.Controller(config)
        controller.footprints = {"qwen3-8-27b": 20.3 * GB}
        readings = {
            "b60": qdo.lane_reading(used=7.7 * GB, capacity=25.7 * GB, reachable=True),
            "b580": qdo.lane_reading(used=7.7 * GB, capacity=25.7 * GB, reachable=True),
        }
        with (
            mock.patch.object(qdo, "POOL_LANES", [{"name": "b60"}, {"name": "b580"}]),
            mock.patch.object(qdo, "FENCE_REDIS_HOST", "redis"),
            mock.patch.object(qdo, "LANE_NAME", "b60"),
            mock.patch.object(qdo, "read_pool_lanes", return_value=readings),
            mock.patch.object(
                qdo, "redis_get_footprint", return_value=15.9 * GB
            ) as get,
        ):
            controller._refresh_pool(100)
        get.assert_called_once_with("b580", "qwen3-8-27b")
        self.assertEqual(controller.pool.fits["b60"]["qwen3-8-27b"], 0)
        self.assertEqual(controller.pool.fits["b580"]["qwen3-8-27b"], 1)


# Live shapes, captured from the running devices (ollama 0.32.5 /api/ps and
# LM Studio /api/v0/models) — not remembered API sketches.
OLLAMA_PS = {
    "models": [
        {"name": "qwen3.6:27b", "size": 17580813188, "size_vram": 17580813188},
        {"name": "Qwythos-9B:Q8_0", "size": 10400000000, "size_vram": 10400000000},
    ]
}
LMSTUDIO_MODELS = {
    "models": [
        {
            "key": "qwen/qwen3.5-9b",
            "loaded_instances": [
                {"id": "qwen/qwen3.5-9b", "config": {"context_length": 8192}},
                {"id": "qwen/qwen3.5-9b:2", "config": {"context_length": 4096}},
            ],
        },
        {"key": "gpt-oss-20b", "loaded_instances": []},
        {"key": "google/gemma-4-12b"},
    ]
}

OLLAMA_LANE = {
    "name": "example-ollama",
    "source": "http-ollama",
    "baseUrl": "http://192.0.2.167:11434",
}
LMSTUDIO_LANE = {
    "name": "external-gpu",
    "source": "http-lmstudio",
    "baseUrl": "http://192.0.2.101:1234",
}
LANE_REPORT_LANE = {
    "name": "external-gpu",
    "source": "http-lane-report",
    "laneReport": "http://192.0.2.101:8390/lane/report",
}
REPORT_NOW = 1_800_000_000
FIXTURES = pathlib.Path(__file__).parent / "fixtures"


def lane_report(**overrides):
    """Planted lane-reporter document (schema: tools/workstation-ai/lane-reporter)."""
    report = {
        "version": 1,
        "generated_at": REPORT_NOW,
        "loaded": [{"model": "a"}, {"model": "b"}],
        "devices": [
            {
                "vendor": "intel",
                "index": 0,
                "total_bytes": 100,
                "used_bytes": 30,
                "free_bytes": 70,
            },
            {
                "vendor": "intel",
                "index": 1,
                "total_bytes": 50,
                "used_bytes": 5,
                "free_bytes": 45,
            },
        ],
    }
    report.update(overrides)
    return report


XE_LANE = {
    "name": "b60",
    "source": "prometheus-xe",
    "usedQuery": 'sum(xe_vram_used_total_bytes{node="gpu-node-2"})',
    "capacityQuery": 'sum(xe_vram_capacity_bytes{node="gpu-node-2"})',
}


class LaneSourceTests(unittest.TestCase):
    """A lane declares HOW it is measured; the shape is per-source, not per-model."""

    def test_ollama_lane_measures_used_and_never_invents_capacity(self):
        with mock.patch.object(qdo, "_get_json", return_value=OLLAMA_PS) as get:
            reading = qdo.measure_pool_lane(OLLAMA_LANE)
        self.assertEqual(get.call_args[0][0], "http://192.0.2.167:11434/api/ps")
        self.assertAlmostEqual(reading["used"], 17580813188 + 10400000000)
        self.assertIsNone(reading["capacity"])
        self.assertTrue(reading["reachable"])
        self.assertEqual(reading["loaded"], 2)

    def test_ollama_lane_vram_signal_is_unavailable_and_fails_open(self):
        """Verify unmeasurable capacity is absent, not zero."""
        # The proof the operator asked for: a lane whose capacity cannot be
        # measured reports UNAVAILABLE, is absent from the pool view rather
        # than reading as full or empty, claims no fit, and refuses nothing —
        # every other device keeps its measured preference.
        with mock.patch.object(qdo, "_get_json", return_value=OLLAMA_PS):
            readings = {
                "b60": qdo.lane_reading(
                    used=20 * GB, capacity=25.7 * GB, reachable=True
                ),
                "example-ollama": qdo.measure_pool_lane(OLLAMA_LANE),
            }
        free = qdo.pool_free_bytes(readings, spill_threshold=0.98)
        self.assertIsNone(free["example-ollama"])
        placement = policy.compute_pool_placement(
            free, MODELS, {"b60": FOOTPRINTS}, HEADROOM
        )
        self.assertNotIn("example-ollama", placement.free_bytes)
        self.assertNotIn("example-ollama", placement.fits)
        self.assertEqual(placement.preferred["qwen3-5-4b"], "b60")

    def test_lmstudio_lane_reports_loaded_instances_and_no_byte_counts(self):
        """Verify LM Studio returns loaded count without byte totals."""
        with mock.patch.object(qdo, "_get_json", return_value=LMSTUDIO_MODELS) as get:
            reading = qdo.measure_pool_lane(LMSTUDIO_LANE)
        self.assertEqual(get.call_args[0][0], "http://192.0.2.101:1234/api/v1/models")
        self.assertEqual(get.call_args[0][2], {})
        self.assertIsNone(reading["used"])
        self.assertIsNone(reading["capacity"])
        self.assertTrue(reading["reachable"])
        self.assertEqual(reading["loaded"], 2)

    def test_lmstudio_lane_sends_the_mounted_token_as_bearer(self):
        """Verify token file contents become the Authorization header."""
        with tempfile.TemporaryDirectory() as folder:
            token_file = pathlib.Path(folder) / "token"
            token_file.write_text("lmst-fixture-token\n", encoding="utf-8")
            lane = dict(LMSTUDIO_LANE, tokenFile=str(token_file))
            with mock.patch.object(
                qdo, "_get_json", return_value=LMSTUDIO_MODELS
            ) as get:
                reading = qdo.measure_pool_lane(lane)
        self.assertEqual(
            get.call_args[0][2], {"Authorization": "Bearer lmst-fixture-token"}
        )
        self.assertTrue(reading["reachable"])

    def test_lmstudio_lane_without_its_token_file_sends_no_header(self):
        """Verify absent or empty token file sends no auth header."""
        # Optional Secret not created yet: no header, never an empty Bearer.
        for content in (None, "", "\n"):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as folder:
                token_file = pathlib.Path(folder) / "token"
                if content is not None:
                    token_file.write_text(content, encoding="utf-8")
                lane = dict(LMSTUDIO_LANE, tokenFile=str(token_file))
                with mock.patch.object(
                    qdo, "_get_json", return_value=LMSTUDIO_MODELS
                ) as get:
                    qdo.measure_pool_lane(lane)
                self.assertEqual(get.call_args[0][2], {})

    def test_lmstudio_lane_refused_for_auth_reads_unreachable(self):
        """Verify HTTP 401 marks the lane unreachable."""
        refused = urllib.error.HTTPError(
            "http://192.0.2.101:1234/api/v1/models", 401, "Unauthorized", {}, None
        )
        with mock.patch.object(qdo, "_get_json", side_effect=refused):
            reading = qdo.measure_pool_lane(LMSTUDIO_LANE)
        self.assertFalse(reading["reachable"])
        self.assertIsNone(reading["loaded"])

    def test_lane_report_sums_used_and_total_over_every_device(self):
        """Verify device byte totals are aggregated correctly."""
        reading = qdo.parse_lane_report(lane_report(), now=REPORT_NOW + 5)
        self.assertEqual(reading["used"], 35)
        self.assertEqual(reading["capacity"], 150)
        self.assertEqual(reading["loaded"], 2)
        self.assertTrue(reading["reachable"])
        free = qdo.pool_free_bytes({"l": reading}, spill_threshold=1.0)
        self.assertEqual(free["l"], 115)

    def test_lane_report_is_selected_by_the_lane_row_and_reads_its_url(self):
        """Verify the laneReport URL from the lane row is fetched."""
        with mock.patch.object(qdo, "_get_json", return_value=lane_report()) as get:
            with mock.patch.object(qdo.time, "time", return_value=REPORT_NOW):
                reading = qdo.measure_pool_lane(LANE_REPORT_LANE)
        self.assertEqual(get.call_args[0][0], "http://192.0.2.101:8390/lane/report")
        self.assertEqual(reading["capacity"], 150)

    def test_lane_report_live_shape_fixture(self):
        """Verify parsing of a synthetic multi-device lane report."""
        payload = json.loads((FIXTURES / "example-lane-report.json").read_text())
        reading = qdo.parse_lane_report(payload, now=payload["generated_at"] + 3)
        self.assertEqual(reading["used"], 1073741824 + 0)
        self.assertEqual(reading["capacity"], 8589934592 + 1073741824)
        self.assertEqual(reading["loaded"], 0)
        self.assertTrue(reading["reachable"])

    def test_lane_report_unknown_fields_stay_none_never_zero(self):
        """Verify malformed device arrays yield None, not zero."""
        for devices in (
            None,
            [],
            "x",
            [{"total_bytes": 10}],
            [{"total_bytes": 10, "used_bytes": 1}, {"used_bytes": 2}],
            [{"total_bytes": 10, "used_bytes": -1}],
            [{"total_bytes": True, "used_bytes": 1}],
        ):
            with self.subTest(devices=devices):
                doc = lane_report(devices=devices)
                if devices is None:
                    del doc["devices"]
                reading = qdo.parse_lane_report(doc, now=REPORT_NOW)
                self.assertIsNone(reading["used"])
                self.assertIsNone(reading["capacity"])
                self.assertTrue(reading["reachable"])
        doc = lane_report()
        del doc["loaded"]
        self.assertIsNone(qdo.parse_lane_report(doc, now=REPORT_NOW)["loaded"])

    def test_lane_report_refused_reads_unavailable(self):
        """Verify stale, future, or invalid reports read as unreachable."""
        stale = lane_report(generated_at=REPORT_NOW - 10_000)
        future = lane_report(generated_at=REPORT_NOW + 10_000)
        cases = {
            "unknown major version": lane_report(version=2),
            "missing version": {
                k: v for k, v in lane_report().items() if k != "version"
            },
            "stale": stale,
            "future-dated": future,
            "nan": lane_report(generated_at=float("nan")),
            "inf": lane_report(generated_at=float("inf")),
            "-inf": lane_report(generated_at=float("-inf")),
            "undated": {k: v for k, v in lane_report().items() if k != "generated_at"},
            "not an object": [],
        }
        for label, doc in cases.items():
            with (
                self.subTest(label),
                mock.patch.object(qdo, "_get_json", return_value=doc),
                mock.patch.object(qdo.time, "time", return_value=REPORT_NOW),
            ):
                reading = qdo.measure_pool_lane(LANE_REPORT_LANE)
            self.assertFalse(reading["reachable"])
            self.assertIsNone(reading["used"])
            self.assertIsNone(reading["capacity"])
            self.assertIsNone(reading["loaded"])

    def test_parse_lane_report_rejects_non_finite_and_enforces_age_boundary(self):
        """Verify parse_lane_report enforces the exact age cap and rejects non-finite times."""
        exact = lane_report(generated_at=REPORT_NOW - qdo.POOL_LANE_REPORT_MAX_AGE)
        reading = qdo.parse_lane_report(exact, now=REPORT_NOW)
        self.assertTrue(reading["reachable"])
        self.assertEqual(reading["used"], 35)
        self.assertEqual(reading["capacity"], 150)

        older = lane_report(generated_at=REPORT_NOW - qdo.POOL_LANE_REPORT_MAX_AGE - 1)
        with self.assertRaises(ValueError):
            qdo.parse_lane_report(older, now=REPORT_NOW)

        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(generated_at=bad), self.assertRaises(ValueError):
                qdo.parse_lane_report(lane_report(generated_at=bad), now=REPORT_NOW)

        nan_from_json = json.loads(
            '{"version": 1, "generated_at": NaN, "loaded": [], "devices": []}'
        )
        with self.assertRaises(ValueError):
            qdo.parse_lane_report(nan_from_json, now=REPORT_NOW)

    def test_lane_report_http_error_reads_unreachable(self):
        """Verify HTTP 503 marks the lane report unreachable."""
        failed = urllib.error.HTTPError(
            LANE_REPORT_LANE["laneReport"], 503, "runtime_unreadable", {}, None
        )
        with mock.patch.object(qdo, "_get_json", side_effect=failed):
            reading = qdo.measure_pool_lane(LANE_REPORT_LANE)
        self.assertFalse(reading["reachable"])
        self.assertIsNone(reading["capacity"])

    def test_lane_report_lane_without_url_fails_by_name(self):
        """Verify missing laneReport URL raises with the lane name."""
        lane = {"name": "external-gpu", "source": "http-lane-report"}
        with self.assertRaises(ValueError) as caught:
            qdo.validate_pool_lanes([XE_LANE, lane])
        self.assertIn("external-gpu", str(caught.exception))
        self.assertIn("laneReport", str(caught.exception))
        qdo.validate_pool_lanes([XE_LANE, LANE_REPORT_LANE])

    def test_get_json_puts_the_headers_on_the_request(self):
        """Verify custom headers reach the HTTP request object."""
        seen = {}

        class Response(io.BytesIO):
            def __enter__(self):
                """Return self for context manager entry."""
                return self

            def __exit__(self, *exc):
                """No-op context manager exit."""
                return False

        def fake_urlopen(request, timeout):
            """Capture request headers and return canned JSON."""
            seen["auth"] = request.get_header("Authorization")
            seen["timeout"] = timeout
            return Response(b'{"models": []}')

        with mock.patch.object(qdo.urllib.request, "urlopen", fake_urlopen):
            payload = qdo._get_json(
                "http://lane/api/v1/models", 3, {"Authorization": "Bearer t"}
            )
        self.assertEqual(payload, {"models": []})
        self.assertEqual(seen, {"auth": "Bearer t", "timeout": 3})

    def test_unreachable_device_is_unavailable_never_zero(self):
        """Verify connection failure yields None free bytes."""
        with mock.patch.object(
            qdo, "_get_json", side_effect=OSError("connection refused")
        ):
            reading = qdo.measure_pool_lane(OLLAMA_LANE)
        self.assertFalse(reading["reachable"])
        self.assertIsNone(reading["used"])
        self.assertIsNone(qdo.pool_free_bytes({"example-ollama": reading}, 0.98)["example-ollama"])

    def test_prometheus_xe_lane_keeps_the_measured_dmem_shape(self):
        """Verify Prometheus xe queries produce correct free bytes."""
        values = {
            XE_LANE["usedQuery"]: 22.1 * GB,
            XE_LANE["capacityQuery"]: 25.7 * GB,
        }
        with (
            mock.patch.object(qdo, "VRAM_SOURCE", "prometheus"),
            mock.patch.object(qdo, "PROMETHEUS_URL", "http://prom:9090"),
            mock.patch.object(qdo, "_prometheus_scalar", side_effect=values.get),
        ):
            reading = qdo.measure_pool_lane(XE_LANE)
        self.assertAlmostEqual(reading["used"], 22.1 * GB)
        self.assertAlmostEqual(reading["capacity"], 25.7 * GB)
        free = qdo.pool_free_bytes({"b60": reading}, 0.98)
        self.assertAlmostEqual(free["b60"], 3.6 * GB, places=0)

    def test_lane_without_a_source_defaults_to_the_xe_series(self):
        """Verify omitted source falls back to prometheus-xe."""
        with (
            mock.patch.object(qdo, "VRAM_SOURCE", "prometheus"),
            mock.patch.object(qdo, "PROMETHEUS_URL", "http://prom:9090"),
            mock.patch.object(qdo, "_prometheus_scalar", return_value=1.0),
        ):
            reading = qdo.measure_pool_lane(
                {k: v for k, v in XE_LANE.items() if k != "source"}
            )
        self.assertEqual(reading["used"], 1.0)

    def test_unknown_source_is_inert_and_never_crashes(self):
        reading = qdo.measure_pool_lane({"name": "mystery", "source": "http-something"})
        self.assertIsNone(reading["used"])
        self.assertIsNone(reading["capacity"])
        self.assertIsNone(reading["reachable"])

    def test_every_lane_including_the_unmeasurable_ones_is_exported(self):
        """Verify all lanes appear in Prometheus metrics output."""
        config = policy.QdoConfig(
            arbitrated={"qwythos-9b": policy.ModelPolicy(priority=40)},
            vram_headroom_bytes=HEADROOM,
        )
        lanes = [XE_LANE, OLLAMA_LANE, LMSTUDIO_LANE]
        with mock.patch.object(qdo, "POOL_LANES", lanes):
            controller = qdo.Controller(config)
            controller.footprints = {"qwythos-9b": 5.6 * GB}
            controller.pool = policy.compute_pool_placement(
                {"b60": 20 * GB, "example-ollama": None, "external-gpu": None},
                ["qwythos-9b"],
                {"b60": controller.footprints},
                HEADROOM,
            )
            controller.pool_readings = {
                "b60": qdo.lane_reading(
                    used=5.7 * GB, capacity=25.7 * GB, reachable=True
                ),
                "example-ollama": qdo.lane_reading(used=27.98 * GB, reachable=True, loaded=2),
                "external-gpu": qdo.lane_reading(reachable=True, loaded=1),
            }
            rendered = controller.render()
        for lane in ("b60", "example-ollama", "external-gpu"):
            self.assertIn(
                'qdo_pool_model_fits{lane="%s",model="qwythos-9b"}' % lane, rendered
            )
            self.assertIn(
                'qdo_pool_preferred_lane{lane="%s",model="qwythos-9b"}' % lane, rendered
            )
            self.assertIn('qdo_pool_lane_reachable{lane="%s"} 1' % lane, rendered)
        self.assertIn('qdo_pool_lane_signal_available{lane="example-ollama"} 0', rendered)
        self.assertIn(
            'qdo_pool_model_fits{lane="example-ollama",model="qwythos-9b"} 0', rendered
        )
        # Measured used is published even where capacity is not measurable...
        self.assertIn('qdo_pool_lane_used_bytes{lane="example-ollama"}', rendered)
        # ...and free VRAM is never published for a lane that cannot measure it.
        self.assertNotIn('qdo_pool_lane_free_bytes{lane="example-ollama"}', rendered)
        self.assertNotIn('qdo_pool_lane_used_bytes{lane="external-gpu"}', rendered)


class PoolEnvelopeTests(unittest.TestCase):
    """An Ollama host publishes its measured ready list as a read-only envelope."""

    def _publish(self, lanes, ps=OLLAMA_PS, error=None):
        """Run publish_pool_envelopes and return result, written, get."""
        written = {}
        get = mock.Mock(side_effect=error) if error else mock.Mock(return_value=ps)
        with (
            mock.patch.object(qdo, "LANE_ADMIT_ENABLED", True),
            mock.patch.object(qdo, "FENCE_REDIS_HOST", "redis"),
            mock.patch.object(qdo, "_get_json", get),
            mock.patch.object(
                qdo, "redis_set_lane_admit", side_effect=written.__setitem__
            ),
        ):
            result = qdo.publish_pool_envelopes(lanes)
        return result, {k: json.loads(v) for k, v in written.items()}, get

    def setUp(self):
        """Clear cached lane engine views before and after each test."""
        views = mock.patch.dict(qdo._LANE_ENGINE_VIEWS, clear=True)
        views.start()
        self.addCleanup(views.stop)

    def _engine_report(self, slots=2, processing=1, in_flight=1):
        """Build a lane report containing one ready model and engine telemetry."""
        return lane_report(
            generated_at=time.time(),
            loaded=[{"model": "m"}],
            engines={"m": {"slots": slots, "processing": processing, "deferred": 0}},
            lan={"in_flight_by_model": {"m": in_flight}},
        )

    def _render(self):
        """Render Prometheus metrics from a fresh single-model Controller."""
        config = policy.QdoConfig(
            arbitrated={"m": policy.ModelPolicy(priority=100)},
            vram_headroom_bytes=HEADROOM,
        )
        return qdo.Controller(config).render()

    def test_lane_engine_metrics(self):
        """Verify lane-report engine slots, graphs, queued, and saturation gauges render."""
        self._publish([LANE_REPORT_LANE], ps=self._engine_report())
        rendered = self._render()
        for metric, value in (("slots", 2), ("graphs", 1), ("queued", 0)):
            self.assertIn(
                'qdo_lane_engine_%s{lane="external-gpu",model="m"} %d'
                % (metric, value),
                rendered,
            )
        self.assertIn('qdo_lane_engine_readable{lane="external-gpu"} 1', rendered)
        self.assertIn('qdo_lane_engine_saturated{lane="external-gpu"} 0', rendered)

    def test_lane_engine_metrics_saturated(self):
        """Verify lane-report engine metrics reflect queued graphs and saturation."""
        self._publish(
            [LANE_REPORT_LANE], ps=self._engine_report(processing=2, in_flight=5)
        )
        rendered = self._render()
        self.assertIn(
            'qdo_lane_engine_graphs{lane="external-gpu",model="m"} 5', rendered
        )
        self.assertIn(
            'qdo_lane_engine_queued{lane="external-gpu",model="m"} 3', rendered
        )
        self.assertIn('qdo_lane_engine_saturated{lane="external-gpu"} 1', rendered)

    def test_lane_engine_metrics_clear_after_read_error(self):
        """Verify a failed lane-report read marks the lane engine unreadable."""
        self._publish([LANE_REPORT_LANE], ps=self._engine_report())
        self.assertIn(
            'qdo_lane_engine_readable{lane="external-gpu"} 1', self._render()
        )
        self._publish([LANE_REPORT_LANE], error=urllib.error.URLError("refused"))
        rendered = self._render()
        self.assertIn('qdo_lane_engine_readable{lane="external-gpu"} 0', rendered)
        self.assertNotIn('qdo_lane_engine_slots{lane="external-gpu"', rendered)
        self.assertNotIn('qdo_lane_engine_saturated{lane="external-gpu"', rendered)

    def test_lane_engine_metrics_malformed(self):
        """Verify malformed lane-report engine values mark the lane engine unreadable."""
        self._publish([LANE_REPORT_LANE], ps=self._engine_report(slots="2"))
        rendered = self._render()
        self.assertIn('qdo_lane_engine_readable{lane="external-gpu"} 0', rendered)
        self.assertNotIn('qdo_lane_engine_slots{lane="external-gpu"', rendered)

    def test_ollama_lane_publishes_the_measured_ready_list(self):
        """Verify Ollama ps response becomes a ready-list envelope."""
        result, written, get = self._publish([OLLAMA_LANE, LMSTUDIO_LANE, XE_LANE])
        self.assertEqual(result, ["example-ollama"])
        self.assertEqual(get.call_args[0][0], "http://192.0.2.167:11434/api/ps")
        envelope = written["example-ollama"]
        self.assertEqual(envelope["version"], 2)
        self.assertEqual(envelope["ready"], ["Qwythos-9B:Q8_0", "qwen3.6:27b"])
        self.assertEqual(envelope["models"], {})
        self.assertEqual(envelope["drain"], [])
        self.assertEqual(envelope["leaving"], [])
        self.assertFalse(envelope["saturated"])
        self.assertIsNone(envelope["measured_at"])

    def test_exporter_count_time_is_conservative_or_unknown(self):
        """Verify exporter_count_time subtracts age conservatively and rejects bad ages."""
        self.assertLess(qdo.exporter_count_time(100, 2), 98)
        for age in (None, -1, float("inf"), float("nan")):
            with self.subTest(age=age):
                self.assertIsNone(qdo.exporter_count_time(100, age))

    def test_lane_report_count_time_uses_report_lag_and_truncation(self):
        """Verify lane-report envelopes derive measured_at when read_at is present."""
        report = self._engine_report()
        generated = report["generated_at"]
        report["engines"]["m"]["read_at"] = int(generated) - 3
        with mock.patch.object(qdo.time, "time", return_value=generated):
            _, written, _ = self._publish([LANE_REPORT_LANE], ps=report)
        self.assertEqual(
            written["external-gpu"]["measured_at"],
            generated - (generated - report["engines"]["m"]["read_at"]) - 1,
        )
        del report["engines"]["m"]["read_at"]
        _, written, _ = self._publish([LANE_REPORT_LANE], ps=report)
        self.assertIsNone(written["external-gpu"]["measured_at"])

    def test_empty_host_publishes_an_empty_ready_list(self):
        """Verify host with no loaded models publishes empty ready."""
        _, written, _ = self._publish([OLLAMA_LANE], ps={"models": []})
        self.assertEqual(written["example-ollama"]["ready"], [])

    def test_unreachable_host_publishes_nothing_so_the_key_expires(self):
        """Verify unreachable host writes no envelope to Redis."""
        refused = urllib.error.URLError("connection refused")
        result, written, _ = self._publish([OLLAMA_LANE], error=refused)
        self.assertEqual(result, [])
        self.assertEqual(written, {})

    def test_lane_report_lane_publishes_its_loaded_models(self):
        """Verify lane-report loaded list becomes a ready envelope."""
        report = lane_report(
            generated_at=time.time(),
            loaded=[{"model": "gpt-oss:20b"}, {"model": ""}, "junk"],
        )
        result, written, get = self._publish([LANE_REPORT_LANE], ps=report)
        self.assertEqual(result, ["external-gpu"])
        self.assertEqual(get.call_args[0][0], LANE_REPORT_LANE["laneReport"])
        envelope = written["external-gpu"]
        self.assertEqual(envelope["ready"], ["gpt-oss:20b"])
        self.assertEqual(envelope["models"], {})
        self.assertFalse(envelope["saturated"])

    def test_stale_or_unknown_lane_report_publishes_nothing(self):
        """Verify invalid lane reports produce no envelope."""
        for report in (
            lane_report(generated_at=time.time() - 3600),
            lane_report(generated_at=time.time(), version=2),
            lane_report(generated_at=None),
        ):
            with self.subTest(report=report):
                result, written, _ = self._publish([LANE_REPORT_LANE], ps=report)
                self.assertEqual(result, [])
                self.assertEqual(written, {})

    def test_without_redis_or_lane_admit_nothing_is_read(self):
        """Verify disabled Redis or lane-admit skips all reads."""
        for enabled, host in ((False, "redis"), (True, "")):
            with (
                self.subTest(enabled=enabled, host=host),
                mock.patch.object(qdo, "LANE_ADMIT_ENABLED", enabled),
                mock.patch.object(qdo, "FENCE_REDIS_HOST", host),
                mock.patch.object(qdo, "_get_json") as get,
            ):
                self.assertEqual(qdo.publish_pool_envelopes([OLLAMA_LANE]), [])
                get.assert_not_called()

    def test_lane_report_engine_queue_and_saturation(self):
        """Verify lane-report engine_queue and saturation across full, queued, and half loads."""
        full_report = lane_report(
            generated_at=time.time(),
            loaded=[{"model": "m"}],
            engines={"m": {"slots": 2, "processing": 2, "deferred": 0}},
            lan={"in_flight_by_model": {"m": 2}},
        )
        _, written, _ = self._publish([LANE_REPORT_LANE], ps=full_report)
        envelope = written["external-gpu"]
        self.assertTrue(envelope["saturated"])
        engine = {
            "slots": 2,
            "capacity": 2,
            "concurrency": 2,
            "concurrency_basis": "measured",
            "graphs": 2,
            "queued": 0,
            "tolerated": 0,
        }
        self.assertEqual(
            envelope["engine_queue"],
            {"m": engine},
        )

        queued_report = lane_report(
            generated_at=time.time(),
            loaded=[{"model": "m"}],
            engines={"m": {"slots": 2, "processing": 2, "deferred": 0}},
            lan={"in_flight_by_model": {"m": 5}},
        )
        _, written, _ = self._publish([LANE_REPORT_LANE], ps=queued_report)
        envelope = written["external-gpu"]
        self.assertTrue(envelope["saturated"])
        self.assertEqual(
            envelope["engine_queue"]["m"],
            {**engine, "graphs": 5, "queued": 3},
        )

        half_report = lane_report(
            generated_at=time.time(),
            loaded=[{"model": "m"}],
            engines={"m": {"slots": 2, "processing": 1, "deferred": 0}},
            lan={"in_flight_by_model": {"m": 1}},
        )
        _, written, _ = self._publish([LANE_REPORT_LANE], ps=half_report)
        envelope = written["external-gpu"]
        self.assertFalse(envelope["saturated"])
        self.assertEqual(
            envelope["engine_queue"]["m"],
            {**engine, "graphs": 1},
        )

    def test_lane_report_without_engines_matches_previous_envelope_byte_for_byte(self):
        """Verify a lane report without engines matches pool_envelope_payload exactly."""
        report = lane_report(
            generated_at=time.time(),
            loaded=[{"model": "m"}],
        )
        raw_written = {}
        with (
            mock.patch.object(qdo, "LANE_ADMIT_ENABLED", True),
            mock.patch.object(qdo, "FENCE_REDIS_HOST", "redis"),
            mock.patch.object(qdo, "_get_json", return_value=report),
            mock.patch.object(
                qdo, "redis_set_lane_admit", side_effect=raw_written.__setitem__
            ),
        ):
            qdo.publish_pool_envelopes([LANE_REPORT_LANE])
        self.assertEqual(
            raw_written["external-gpu"],
            qdo.pool_envelope_payload(["m"]),
        )

    def test_lane_report_malformed_engine_values_drop_that_models_figure(self):
        """Verify non-whole or invalid engine fields omit that model from engine_queue."""
        bad_values = (True, False, float("nan"), float("inf"), -1, "2")
        for bad in bad_values:
            for field in ("slots", "processing", "deferred", "in_flight"):
                with self.subTest(field=field, bad=bad):
                    eng = {"slots": 2, "processing": 1, "deferred": 0}
                    inflight = {"m": 1}
                    if field == "in_flight":
                        inflight["m"] = bad
                    else:
                        eng[field] = bad
                    report = lane_report(
                        generated_at=time.time(),
                        loaded=[{"model": "m"}],
                        engines={"m": eng},
                        lan={"in_flight_by_model": inflight},
                    )
                    _, written, _ = self._publish([LANE_REPORT_LANE], ps=report)
                    envelope = written["external-gpu"]
                    self.assertIsNone(envelope["engine_queue"])
                    self.assertFalse(envelope["saturated"])


if __name__ == "__main__":
    unittest.main()
