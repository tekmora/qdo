"""Unit tests for the pure VRAM-view helper (cgroup-dmem / xe-vram-exporter).

The controller reads xe_vram_used_bytes / xe_vram_capacity_bytes from Prometheus
(or dmem directly); compute_vram_view turns that into headroom + spill suspicion
and MUST fail safe (absent signal -> unavailable, never a false zero).
"""

import contextlib
import io
import pathlib
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "files"))

import qdo  # noqa: E402

GB = 1024**3


import policy  # noqa: E402


class VramViewTests(unittest.TestCase):
    def test_missing_used_is_unavailable_not_zero(self):
        v = qdo.compute_vram_view(None, 24 * GB, 0.98)
        self.assertFalse(v["available"])
        self.assertIsNone(v["headroom"])
        self.assertFalse(v["spill_suspected"])

    def test_missing_capacity_is_unavailable(self):
        v = qdo.compute_vram_view(10 * GB, None, 0.98)
        self.assertFalse(v["available"])

    def test_nonpositive_capacity_is_unavailable(self):
        v = qdo.compute_vram_view(10 * GB, 0, 0.98)
        self.assertFalse(v["available"])

    def test_headroom_and_no_spill_for_single_resident_engine(self):
        # 27b ~14.6 GB resident in 24 GB: healthy headroom, no spill.
        v = qdo.compute_vram_view(14.6 * GB, 24 * GB, 0.98)
        self.assertTrue(v["available"])
        self.assertAlmostEqual(v["headroom"], (24 - 14.6) * GB, places=0)
        self.assertFalse(v["spill_suspected"])

    def test_spill_suspected_when_used_exceeds_capacity(self):
        # 27b + gpt-oss co-resident ~26.6 GB in 24 GB: dmem.max is unbounded so
        # used exceeds capacity -> spill.
        v = qdo.compute_vram_view(26.6 * GB, 24 * GB, 0.98)
        self.assertTrue(v["spill_suspected"])
        self.assertEqual(v["headroom"], 0.0)  # clamped, never negative


class VramFitTests(unittest.TestCase):
    def setUp(self):
        self.config = policy.QdoConfig(
            arbitrated={
                "n27": policy.ModelPolicy(priority=100),
                "g20": policy.ModelPolicy(priority=50),
                "m35": policy.ModelPolicy(priority=80),
                "s9": policy.ModelPolicy(priority=40),
            },
            vram_headroom_bytes=GB,
        )
        self.footprints = {
            "n27": 14.6 * GB,
            "g20": 12.0 * GB,
            "m35": 18.3 * GB,
            "s9": 5.5 * GB,
        }

    def test_fits_without_eviction(self):
        """Verify small model fits in free headroom without eviction."""
        state = policy.QdoState(now=1000.0, resident=None, demand={"s9": 1})
        vram = {
            "available": True,
            "capacity": 24 * GB,
            "used": 14.6 * GB,
            "headroom": 9.4 * GB,
        }
        res = policy.compute_vram_fit(state, self.config, vram, self.footprints)
        self.assertTrue(res.available)
        self.assertEqual(res.would_fit["s9"], 1)
        self.assertEqual(sum(res.would_evict.values()), 0)

    def test_doesnt_fit_freely_needs_eviction_plan(self):
        """Verify insufficient headroom produces an eviction plan."""
        state = policy.QdoState(now=1000.0, resident="n27", demand={"g20": 1})
        vram = {
            "available": True,
            "capacity": 24 * GB,
            "used": 14.75 * GB,
            "headroom": 9.25 * GB,
        }
        res = policy.compute_vram_fit(state, self.config, vram, self.footprints)
        self.assertTrue(res.available)
        self.assertEqual(res.would_fit["g20"], 0)
        self.assertEqual(res.would_evict["n27"], 1)

    def test_exceeds_card_capacity_even_with_eviction(self):
        """Verify model too large for the card is refused outright."""
        state = policy.QdoState(now=1000.0, resident="n27", demand={"m35": 1})
        vram = {
            "available": True,
            "capacity": 24 * GB,
            "used": 23.0 * GB,
            "headroom": 1.0 * GB,
        }
        footprints = dict(self.footprints)
        footprints["m35"] = 24 * GB
        res = policy.compute_vram_fit(state, self.config, vram, footprints)
        self.assertTrue(res.available)
        self.assertEqual(res.would_fit["m35"], 0)
        self.assertEqual(res.would_evict["n27"], 0)

    def test_vram_unavailable_emits_nothing_and_never_zero(self):
        """Verify unavailable VRAM omits fit metrics entirely."""
        state = policy.QdoState(now=1000.0, resident="n27", demand={"g20": 1})
        vram = {"available": False, "capacity": None, "used": None, "headroom": None}
        res = policy.compute_vram_fit(state, self.config, vram, self.footprints)
        self.assertFalse(res.available)

        ctrl = qdo.Controller(self.config)
        ctrl.metrics["vram"] = vram
        ctrl.metrics["vram_fit"] = res
        rendered = ctrl.render()
        self.assertNotIn("qdo_free_vram_bytes", rendered)
        self.assertNotIn("qdo_would_fit", rendered)
        self.assertNotIn("qdo_would_evict", rendered)


class VramReadBoundTests(unittest.TestCase):
    """A slow Prometheus must not stall a tick past the lane envelope TTL."""

    def test_read_vram_bounds_each_query_inside_the_ttl(self):
        """Verify VramReader bounds Prometheus query timeout below lane TTL and records errors."""
        timeouts = []

        def slow(_url, timeout=None):
            """Record timeout and raise to simulate a slow query."""
            timeouts.append(timeout)
            raise TimeoutError("timed out")

        with (
            mock.patch.object(qdo, "VRAM_SOURCE", "prometheus"),
            mock.patch.object(qdo, "PROMETHEUS_URL", "http://prom"),
            mock.patch.object(qdo.urllib.request, "urlopen", side_effect=slow),
        ):
            reader = qdo.VramReader()
            with contextlib.redirect_stdout(io.StringIO()):
                reader.refresh()
            snap = reader.snapshot()
        self.assertEqual((snap["used"], snap["capacity"]), (None, None))
        self.assertEqual(snap["error"], "TimeoutError")
        self.assertEqual(len(timeouts), 1)
        self.assertLess(2 * timeouts[0], qdo.LANE_ADMIT_TTL_SECONDS)
        self.assertLessEqual(timeouts[0], qdo.VRAM_READ_TIMEOUT)

    def test_default_read_budget_is_inside_the_ttl(self):
        self.assertLess(2 * qdo.VRAM_READ_TIMEOUT, qdo.LANE_ADMIT_TTL_SECONDS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
