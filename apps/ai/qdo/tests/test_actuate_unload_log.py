"""Unit tests for the SWAP unload log line (Controller._actuate, swap_unload_line).

On 2026-11-10 QDO unloaded qwen3-8-27b as a SWAP and logged nothing. Every
SWAP unload now prints one `swap unload:` line with the decision inputs before
the unload call, so a lost model can be explained from the pod log.
"""

import contextlib
import io
import pathlib
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "files"))

import policy
import qdo

VRAM = {"available": True, "headroom": 1249787904}


def make_config():
    """Return a QdoConfig with two arbitrated models."""
    return policy.QdoConfig(
        arbitrated={
            "n27": policy.ModelPolicy(priority=100),
            "g20": policy.ModelPolicy(priority=50),
        },
    )


def swap(**overrides):
    """Return a SWAP Decision with sensible defaults."""
    fields = dict(
        reason="min_residency_elapsed",
        target="g20",
        evict="n27",
        ready_to_unload=True,
    )
    fields.update(overrides)
    return policy.Decision(policy.SWAP, **fields)


def state(**overrides):
    """Return a QdoState with sensible defaults."""
    fields = dict(
        now=500.0,
        resident_since=100.0,
        waiting_since={"g20": 380.0},
        inflight={"n27": 0},
    )
    fields.update(overrides)
    return policy.QdoState(**fields)


def actuate(decision, qdo_state, vram, *, enforce=True, unload=None):
    """Run _actuate and return (stdout, unload mock)."""
    unload = unload or mock.Mock()
    buf = io.StringIO()
    with (
        mock.patch.object(qdo, "ENFORCE", enforce),
        mock.patch.object(qdo, "unload_model", unload),
        contextlib.redirect_stdout(buf),
    ):
        qdo.Controller(make_config())._actuate(decision, qdo_state, vram, True)
    return buf.getvalue(), unload


def swap_lines(output):
    """Extract swap-unload log lines from captured stdout."""
    return [line for line in output.splitlines() if line.startswith("swap unload:")]


class ActuateUnloadLogTests(unittest.TestCase):
    def test_planted_ready_swap_logs_reason_and_inputs_before_unload(self):
        """Verify the swap-unload line appears before the unload call."""
        buf = io.StringIO()
        seen_at_unload = []

        def record(_model):
            """Capture swap lines visible at the moment of unload."""
            seen_at_unload.append(swap_lines(buf.getvalue()))

        with (
            mock.patch.object(qdo, "ENFORCE", True),
            mock.patch.object(qdo, "unload_model", side_effect=record),
            contextlib.redirect_stdout(buf),
        ):
            qdo.Controller(make_config())._actuate(swap(), state(), VRAM, True)
        expected = (
            "swap unload: evict=n27 target=g20 reason=min_residency_elapsed "
            "evict_inflight=0 target_wait_s=120.0 resident_age_s=400.0 "
            "free_bytes=1249787904 livelock_backoff=0"
        )
        self.assertEqual(swap_lines(buf.getvalue()), [expected])
        self.assertEqual(seen_at_unload, [[expected]])

    def test_empty_vram_and_unknown_residency_still_log(self):
        """Verify log line prints 'unknown' for missing VRAM and age."""
        output, unload = actuate(swap(), state(resident_since=None), {})
        (line,) = swap_lines(output)
        self.assertIn("free_bytes=unknown", line)
        self.assertIn("resident_age_s=unknown", line)
        unload.assert_called_once_with("n27")

    def test_unmeasured_target_wait_prints_unknown_not_zero(self):
        """Verify unmeasured target wait is 'unknown', not zero."""
        output, unload = actuate(swap(), state(waiting_since={}, inflight={}), VRAM)
        (line,) = swap_lines(output)
        self.assertIn("target_wait_s=unknown", line)
        self.assertIn("evict_inflight=0", line)
        unload.assert_called_once_with("n27")

    def test_not_ready_swap_neither_logs_nor_unloads(self):
        """Verify a not-ready swap produces no log and no unload."""
        output, unload = actuate(
            swap(ready_to_unload=False), state(inflight={"n27": 1}), VRAM
        )
        self.assertEqual(swap_lines(output), [])
        unload.assert_not_called()

    def test_failed_unload_keeps_the_reason_line(self):
        """Verify the log line persists even when unload raises."""
        output, _ = actuate(
            swap(), state(), VRAM, unload=mock.Mock(side_effect=RuntimeError("drop"))
        )
        self.assertEqual(len(swap_lines(output)), 1)
        self.assertIn("unload failed: RuntimeError('drop')", output)

    def controller_after(self, unload, measured=None):
        """Run one enforced SWAP actuation and return the resulting Controller."""
        controller = qdo.Controller(make_config())
        controller.drain_hold = policy.DrainHold("n27", 400.0)
        controller.min_residency = measured or {}
        with (
            mock.patch.object(qdo, "ENFORCE", True),
            mock.patch.object(qdo, "unload_model", unload),
            mock.patch.object(qdo.time, "monotonic", return_value=500.0),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            controller._actuate(swap(), state(), VRAM, True)
        return controller

    def handover_after(self, unload, measured=None):
        """Return the controller handover recorded after one enforced SWAP actuation."""
        return self.controller_after(unload, measured).handover

    def test_only_a_made_unload_ends_the_attempt_to_empty_the_card(self):
        """Verify drain_hold clears only when unload_model succeeds."""
        self.assertIsNone(self.controller_after(mock.Mock()).drain_hold)
        failed = mock.Mock(side_effect=RuntimeError("drop"))
        self.assertEqual(
            self.controller_after(failed).drain_hold, policy.DrainHold("n27", 400.0)
        )

    def test_an_unload_opens_a_handover_bounded_by_the_measured_load(self):
        """Verify a successful unload opens a handover bounded by target min-residency."""
        self.assertEqual(
            self.handover_after(mock.Mock(), {"g20": 36.0, "n27": 300.0}),
            policy.Handover(leaving="n27", target="g20", until=536.0),
        )
        self.assertEqual(self.handover_after(mock.Mock()).until, 590.0)

    def test_a_failed_unload_opens_no_handover(self):
        """Verify a failing unload leaves handover unset."""
        failed = mock.Mock(side_effect=RuntimeError("drop"))
        self.assertIsNone(self.handover_after(failed))

    def test_the_unloaded_model_is_not_warmed_during_the_handover(self):
        """Verify LOAD skips warming the leaving handover model while warming the target."""
        controller = qdo.Controller(make_config())
        controller.handover = policy.Handover("n27", "g20", 536.0)
        with (
            mock.patch.object(qdo, "ENFORCE", True),
            mock.patch.object(qdo, "WARM_ENABLED", True),
            mock.patch.object(controller, "_warm") as warm,
        ):
            for target in ("n27", "g20"):
                load = policy.Decision(policy.LOAD, reason="x", target=target)
                controller._actuate(load, state(), VRAM, True)
        warm.assert_called_once_with("g20", VRAM)

    def test_enforce_off_prints_nothing(self):
        """Verify dry-run mode produces no output and no unload."""
        output, unload = actuate(swap(), state(), VRAM, enforce=False)
        self.assertEqual(output, "")
        unload.assert_not_called()

    def test_starving_preempt_with_backoff_names_both(self):
        """Verify preempt reason and livelock backoff both appear."""
        output, _ = actuate(
            swap(reason="priority_preempt_starving", livelock_backoff=True),
            state(),
            VRAM,
        )
        (line,) = swap_lines(output)
        self.assertIn("reason=priority_preempt_starving", line)
        self.assertIn("livelock_backoff=1", line)


if __name__ == "__main__":
    unittest.main()
