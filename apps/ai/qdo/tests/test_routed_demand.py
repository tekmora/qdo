"""Demand the LiteLLM first hop publishes when it routes past a card holding another model."""

import pathlib
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "files"))

import policy  # noqa: E402
import qdo  # noqa: E402

NIL = b"$-1\r\n"


def make_controller():
    """Return a Controller with two arbitrated models."""
    return qdo.Controller(
        policy.QdoConfig(
            arbitrated={
                "qwen3-8-27b": policy.ModelPolicy(priority=100),
                "gpt-oss-20b": policy.ModelPolicy(priority=50),
            }
        )
    )


class FakeRedis:
    """GET replies per key; every other key reads as nil."""

    def __init__(self, values):
        """Store per-key reply values and an access log."""
        self.values = values
        self.keys = []

    def __call__(self, operation, key):
        """Reply to a GET with the stored value or RESP nil."""
        assert operation == "GET"
        self.keys.append(key)
        return self.values.get(key, NIL)


class _LaneDemandTestCase(unittest.TestCase):
    """Shared controller and lane-scoped Redis setup for demand tests."""

    def setUp(self):
        """Create a controller and patch Redis host and lane name."""
        self.controller = make_controller()
        for patch in (
            mock.patch.object(qdo, "FENCE_REDIS_HOST", "redis"),
            mock.patch.object(qdo, "LANE_NAME", "b60"),
        ):
            patch.start()
            self.addCleanup(patch.stop)


class RoutedDemandTests(_LaneDemandTestCase):
    def routed(self, values, residents=frozenset({"qwen3-8-27b"})):
        """Run _routed_demand and return (result, keys read)."""
        redis = FakeRedis(values)
        with mock.patch.object(qdo, "_redis_command", redis):
            return self.controller._routed_demand(residents), redis.keys

    def test_key_matches_the_litellm_writer(self):
        """Verify the Redis key format matches the LiteLLM writer."""
        self.assertEqual(
            qdo.lane_demand_key("b60", "gpt-oss-20b"), "qdo:lane:b60:demand:gpt-oss-20b"
        )

    def test_skipped_request_becomes_demand_for_its_model(self):
        """Verify a routed-past key creates demand for that model."""
        routed, _ = self.routed({"qdo:lane:b60:demand:gpt-oss-20b": b"$1\r\n1\r\n"})

        self.assertEqual(routed, frozenset({"gpt-oss-20b"}))
        demand = self.controller._update_demand([], {}, 100.0, routed)
        self.assertEqual(demand, {"qwen3-8-27b": 0, "gpt-oss-20b": 1})

    def test_routed_demand_lasts_the_demand_ttl(self):
        """Verify routed demand persists for exactly the TTL."""
        self.controller._update_demand([], {}, 100.0, frozenset({"gpt-oss-20b"}))

        held = self.controller._update_demand(
            [], {}, 100.0 + qdo.DEMAND_TTL, frozenset()
        )
        lapsed = self.controller._update_demand(
            [], {}, 100.0 + qdo.DEMAND_TTL + 1, frozenset()
        )

        self.assertEqual(held["gpt-oss-20b"], 1)
        self.assertEqual(lapsed["gpt-oss-20b"], 0)

    def test_absent_key_is_no_demand(self):
        """Verify a missing Redis key produces no demand."""
        routed, _ = self.routed({})

        self.assertEqual(routed, frozenset())

    def test_resident_models_are_not_read(self):
        """Verify already-resident models skip the Redis read."""
        _, keys = self.routed({})

        self.assertEqual(keys, ["qdo:lane:b60:demand:gpt-oss-20b"])

    def test_unreadable_redis_reads_as_no_demand(self):
        """Verify a Redis connection error yields empty demand."""

        def down(*args):
            """Simulate an unreachable Redis."""
            raise ConnectionError("redis unreachable")

        with mock.patch.object(qdo, "_redis_command", down):
            self.assertEqual(self.controller._routed_demand(frozenset()), frozenset())

    def test_unconfigured_lane_reads_nothing(self):
        """Verify an empty lane name skips all Redis reads."""
        with (
            mock.patch.object(qdo, "LANE_NAME", ""),
            mock.patch.object(qdo, "_redis_command") as redis,
        ):
            self.assertEqual(self.controller._routed_demand(frozenset()), frozenset())
        redis.assert_not_called()


class InteractiveDemandTests(_LaneDemandTestCase):
    """The class of demand the LiteLLM hook marks for an interactive first hop."""

    MARK = b"$1\r\n1\r\n"

    def interactive(self, values):
        """Run _interactive_demand against FakeRedis and return (models, keys)."""
        redis = FakeRedis(values)
        with mock.patch.object(qdo, "_redis_command", redis):
            return self.controller._interactive_demand(), redis.keys

    def test_key_matches_the_litellm_writer(self):
        """Verify the interactive Redis key format matches the LiteLLM writer."""
        self.assertEqual(
            qdo.interactive_demand_key("b60", "gpt-oss-20b"),
            "qdo:lane:b60:interactive:gpt-oss-20b",
        )

    def test_marked_model_reads_as_interactive(self):
        """Verify a present interactive Redis key marks its model interactive."""
        found, _ = self.interactive({"qdo:lane:b60:interactive:qwen3-8-27b": self.MARK})

        self.assertEqual(found, frozenset({"qwen3-8-27b"}))

    def test_every_arbitrated_model_is_read_resident_included(self):
        """Verify _interactive_demand queries every arbitrated model including residents."""
        found, keys = self.interactive({})

        self.assertEqual(found, frozenset())
        self.assertEqual(
            keys,
            [
                "qdo:lane:b60:interactive:qwen3-8-27b",
                "qdo:lane:b60:interactive:gpt-oss-20b",
            ],
        )

    def test_unreadable_redis_reads_as_unknown_class(self):
        """Verify a Redis failure returns None so arbitration stays class-blind."""

        def down(*args):
            """Raise ConnectionError to simulate an unreachable Redis."""
            raise ConnectionError("redis unreachable")

        with mock.patch.object(qdo, "_redis_command", down):
            self.assertIsNone(self.controller._interactive_demand())

    def test_unconfigured_lane_reads_as_unknown_class(self):
        """Verify an empty lane name returns None without querying Redis."""
        with (
            mock.patch.object(qdo, "LANE_NAME", ""),
            mock.patch.object(qdo, "_redis_command") as redis,
        ):
            self.assertIsNone(self.controller._interactive_demand())
        redis.assert_not_called()

    def test_metrics_show_the_class_and_the_batch_waits(self):
        """Verify interactive demand and batch-wait metrics render when readable."""
        self.controller.metrics["interactive"] = {"qwen3-8-27b"}
        self.controller.metrics["batch_waits_total"] = 3

        rendered = self.controller.render()

        self.assertIn("qdo_interactive_demand_readable 1", rendered)
        self.assertIn('qdo_model_interactive_demand{model="qwen3-8-27b"} 1', rendered)
        self.assertIn('qdo_model_interactive_demand{model="gpt-oss-20b"} 0', rendered)
        self.assertIn("qdo_batch_waits_total 3", rendered)

    def test_metrics_show_an_unreadable_class(self):
        """Verify qdo_interactive_demand_readable renders 0 when interactive is None."""
        rendered = self.controller.render()

        self.assertIn("qdo_interactive_demand_readable 0", rendered)


if __name__ == "__main__":
    unittest.main()
