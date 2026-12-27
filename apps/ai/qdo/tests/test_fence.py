"""Unit tests for the phase-2 admission fence (BUG-54, fence.backend=litellm-redis).

Covers the pure key/diff helpers (fence_key, fence_redis_ops, _redis_encode)
and the Controller._actuate_fence wiring: SET-refresh every currently fenced
model, DEL-clear any model that dropped out since the last tick, count
writes/errors, and stay a complete no-op when fence.backend is not
litellm-redis (the default) — never opens a socket.

Also covers the lane-scoped steering publisher (Controller._publish_lane_admit),
which is gated on the Redis host alone so it works while that group fence stays
retired, publishes only this instance's own lane, and degrades to no key.
"""

import contextlib
import io
import json
import pathlib
import socket
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "files"))

import policy  # noqa: E402
import qdo  # noqa: E402

# Upper bound for a helper thread to make progress. No test asserts on it: a
# stubbed lookup stays blocked until its test releases it, and a wait on a
# helper ends as soon as the helper is done. The deadlines a test expects to
# expire stay short. A bound of a few hundred milliseconds here made the
# outcome depend on how busy the host was.
HELPER_PROGRESS_BOUND = 30.0


def fresh_vram():
    """Return a fresh zero-used VRAM snapshot dictionary."""
    return {
        "used": 0.0,
        "capacity": 32e9,
        "age_seconds": 0.0,
        "error": None,
        "state": "fresh",
        "failures_total": 0,
    }


def make_config():
    return policy.QdoConfig(
        arbitrated={
            "n27": policy.ModelPolicy(priority=100),
            "g20": policy.ModelPolicy(priority=50),
        },
    )


class PureHelperTests(unittest.TestCase):
    def test_fence_key_matches_the_hook_contract(self):
        self.assertEqual(qdo.fence_key("gpt-oss-20b"), "qdo:fence:gpt-oss-20b")

    def test_fence_redis_ops_sets_every_current_model_every_tick(self):
        """Verify SET ops refresh every fenced model each tick."""
        # Refreshed every poll, not just on change, so the TTL never lapses
        # while a model stays fenced.
        sets, dels = qdo.fence_redis_ops(
            frozenset({"n27", "g20"}), frozenset({"n27", "g20"})
        )
        self.assertEqual(sets, ["g20", "n27"])
        self.assertEqual(dels, [])

    def test_fence_redis_ops_clears_models_that_dropped_out(self):
        sets, dels = qdo.fence_redis_ops(frozenset({"g20"}), frozenset({"n27", "g20"}))
        self.assertEqual(sets, ["g20"])
        self.assertEqual(dels, ["n27"])

    def test_fence_redis_ops_clears_all_when_fence_fully_lifts(self):
        sets, dels = qdo.fence_redis_ops(frozenset(), frozenset({"n27"}))
        self.assertEqual(sets, [])
        self.assertEqual(dels, ["n27"])

    def test_redis_encode_matches_resp_array_wire_format(self):
        encoded = qdo._redis_encode("SET", "qdo:fence:n27", "1", "EX", 5)
        self.assertEqual(
            encoded,
            b"*5\r\n$3\r\nSET\r\n$13\r\nqdo:fence:n27\r\n$1\r\n1\r\n$2\r\nEX\r\n$1\r\n5\r\n",
        )


class _FakeRedisSocket:
    """One deterministic connection, including a lost command reply."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []
        self.timeouts = []
        self.connected = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def settimeout(self, value):
        self.timeouts.append(value)

    def connect(self, address):
        self.connected.append(address)

    def close(self):
        self.closed = True

    def sendall(self, value):
        self.sent.append(value)

    def recv(self, _size):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class RedisTransportRetryTests(unittest.TestCase):
    def run_lost_reply(self, command):
        """Run a command through two sockets to exercise retry on lost reply."""
        first = _FakeRedisSocket([TimeoutError("timed out after write")])
        second_reply = b":1\r\n" if command[0] == "DEL" else b"+OK\r\n"
        second = _FakeRedisSocket([second_reply])
        with (
            mock.patch.object(qdo, "FENCE_REDIS_PASSWORD", ""),
            mock.patch.object(
                qdo, "_redis_connect", side_effect=[first, second]
            ) as connect,
            mock.patch.object(qdo.time, "sleep") as sleep,
            mock.patch.dict(
                qdo._REDIS_TRANSPORT_METRICS,
                {"retries_total": 0, "recoveries_total": 0, "exhausted_total": 0},
                clear=True,
            ),
        ):
            reply = qdo._redis_command(*command)
            self.assertEqual(qdo._redis_transport_metrics()["retries_total"], 1)
            self.assertEqual(qdo._redis_transport_metrics()["recoveries_total"], 1)
            self.assertEqual(qdo._redis_transport_metrics()["exhausted_total"], 0)
        self.assertEqual(reply, second_reply)
        self.assertEqual(connect.call_count, 2)
        self.assertEqual(first.sent, [qdo._redis_encode(*command)])
        self.assertEqual(second.sent, [qdo._redis_encode(*command)])
        sleep.assert_called_once()

    def test_set_lost_reply_reconnects_and_replays_state_idempotently(self):
        self.run_lost_reply(("SET", "qdo:lane:b60:admit", "payload", "PX", 15000))

    def test_del_lost_reply_reconnects_and_replays_state_idempotently(self):
        self.run_lost_reply(("DEL", "qdo:fence:n27"))

    def test_get_transport_timeout_reconnects_once(self):
        """Verify GET retries once on transport timeout then succeeds."""
        command = mock.Mock(
            side_effect=[qdo.RedisTransportError("connect: timed out"), b"$-1\r\n"]
        )
        with (
            mock.patch.object(qdo, "_redis_command_once", command),
            mock.patch.object(qdo.time, "sleep"),
        ):
            self.assertEqual(qdo._redis_command("GET", "key"), b"$-1\r\n")
        self.assertEqual(command.call_count, 2)
        self.assertEqual(
            command.call_args_list[0].args[0], command.call_args_list[1].args[0]
        )

    def test_connect_write_and_read_share_one_monotonic_deadline(self):
        """Verify all phases share one monotonic deadline."""
        sock = _FakeRedisSocket([b"+OK\r\n"])
        # start, connect, command write, command read: every phase consumes the
        # same deadline instead of receiving a fresh full timeout.
        clock = mock.Mock(side_effect=[100.0, 100.5, 102.0, 103.5])
        with (
            mock.patch.object(qdo, "FENCE_REDIS_PASSWORD", ""),
            mock.patch.object(qdo.time, "monotonic", clock),
            mock.patch.object(
                qdo,
                "_redis_resolve",
                return_value=[
                    (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 6379)),
                ],
            ),
            mock.patch.object(qdo.socket, "socket", return_value=sock),
        ):
            self.assertEqual(qdo._redis_command("SET", "key", "value"), b"+OK\r\n")
        self.assertEqual(sock.connected, [("127.0.0.1", 6379)])
        self.assertEqual(sock.timeouts, [3.0, 2.0, 0.5])

    def test_dns_resolution_is_bounded_by_the_command_deadline(self):
        """Verify DNS lookup aborts when the command deadline expires."""
        release = qdo.threading.Event()

        def delayed_resolution(*_args, **_kwargs):
            release.wait(0.10)
            return []

        started = time.monotonic()
        try:
            with (
                mock.patch.object(qdo.socket, "getaddrinfo", delayed_resolution),
                mock.patch.object(qdo, "_REDIS_RESOLVE_PENDING", None),
            ):
                with self.assertRaisesRegex(qdo.RedisTransportError, "resolve"):
                    qdo._redis_resolve(time.monotonic() + 0.02)
        finally:
            release.set()
        self.assertLess(time.monotonic() - started, 0.08)

    @staticmethod
    def _two_call_resolution(release):
        """Return (resolution, calls, fresh_addresses) blocking call 1 on *release*."""
        calls = []
        old_addresses = [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("192.0.2.1", 6379)),
        ]
        fresh_addresses = [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("192.0.2.2", 6379)),
        ]

        def resolution(*_args, **_kwargs):
            """Return old addresses on first call after *release*, fresh on second."""
            calls.append(len(calls) + 1)
            if len(calls) == 1:
                release.wait(HELPER_PROGRESS_BOUND)
                return old_addresses
            return fresh_addresses

        return resolution, calls, fresh_addresses

    def test_expired_dns_result_is_not_reused_by_a_later_command(self):
        """Verify stale DNS result triggers a fresh lookup."""
        release = qdo.threading.Event()
        resolution, calls, fresh_addresses = self._two_call_resolution(release)

        with (
            mock.patch.object(qdo.socket, "getaddrinfo", resolution),
            mock.patch.object(qdo, "_REDIS_RESOLVE_PENDING", None),
        ):
            with self.assertRaisesRegex(qdo.RedisTransportError, "budget exhausted"):
                qdo._redis_resolve(time.monotonic() + 0.02)
            expired = qdo._REDIS_RESOLVE_PENDING
            release.set()
            self.assertTrue(expired["event"].wait(HELPER_PROGRESS_BOUND))
            self.assertEqual(
                qdo._redis_resolve(time.monotonic() + HELPER_PROGRESS_BOUND),
                fresh_addresses,
            )
        self.assertEqual(calls, [1, 2])

    def test_stuck_expired_dns_resolution_does_not_spawn_more_threads(self):
        """Verify a stuck resolver blocks new threads from spawning."""
        release = qdo.threading.Event()
        calls = []

        def resolution(*_args, **_kwargs):
            """Block on release event and return empty addresses."""
            calls.append(1)
            release.wait(HELPER_PROGRESS_BOUND)
            return []

        try:
            with (
                mock.patch.object(qdo.socket, "getaddrinfo", resolution),
                mock.patch.object(qdo, "_REDIS_RESOLVE_PENDING", None),
            ):
                with self.assertRaises(qdo.RedisTransportError):
                    qdo._redis_resolve(time.monotonic() + 0.01)
                with self.assertRaisesRegex(qdo.RedisTransportError, "still pending"):
                    qdo._redis_resolve(time.monotonic() + 0.10)
                self.assertEqual(calls, [1])
        finally:
            release.set()

    @staticmethod
    def _expiry_barrier_lock(owner_at_expire, release_owner):
        """Return a lock wrapper that pauses qdo-timeout-owner on its second entry."""

        class ExpiryBarrierLock:
            def __init__(self):
                """Initialise the underlying lock and owner entry counter."""
                self.lock = qdo.threading.Lock()
                self.owner_entries = 0

            def __enter__(self):
                """Acquire lock; block owner thread on second entry."""
                if qdo.threading.current_thread().name == "qdo-timeout-owner":
                    self.owner_entries += 1
                    if self.owner_entries == 2:
                        owner_at_expire.set()
                        release_owner.wait(HELPER_PROGRESS_BOUND)
                self.lock.acquire()
                return self

            def __exit__(self, *_args):
                """Release the underlying lock."""
                self.lock.release()

        return ExpiryBarrierLock()

    def test_concurrent_caller_cannot_consume_dns_after_origin_deadline(self):
        """Verify expired owner cannot consume a late DNS result."""
        owner_at_expire = qdo.threading.Event()
        release_owner = qdo.threading.Event()
        release_dns = qdo.threading.Event()
        # The clock stands still until the test moves it, so the owner always
        # reaches its wait with budget left and times out there, however late
        # its thread is scheduled.
        clock = [1000.0]
        resolution, resolver_calls, fresh_addresses = self._two_call_resolution(
            release_dns
        )

        owner_result = {}

        def timeout_owner():
            """Resolve DNS in a named thread that will time out."""
            try:
                owner_result["value"] = qdo._redis_resolve(clock[0] + 0.01)
            except Exception as exc:  # noqa: BLE001 - asserted below
                owner_result["error"] = exc

        barrier_lock = self._expiry_barrier_lock(owner_at_expire, release_owner)
        with (
            mock.patch.object(qdo, "_REDIS_RESOLVE_LOCK", barrier_lock),
            mock.patch.object(qdo, "_REDIS_RESOLVE_PENDING", None),
            mock.patch.object(qdo.socket, "getaddrinfo", resolution),
            mock.patch.object(qdo.time, "monotonic", lambda: clock[0]),
        ):
            owner = qdo.threading.Thread(target=timeout_owner, name="qdo-timeout-owner")
            owner.start()
            self.assertTrue(owner_at_expire.wait(HELPER_PROGRESS_BOUND))
            expired_record = qdo._REDIS_RESOLVE_PENDING
            self.assertFalse(expired_record["expired"])
            clock[0] += 1.0
            release_dns.set()
            self.assertTrue(expired_record["event"].wait(HELPER_PROGRESS_BOUND))
            later_result = qdo._redis_resolve(clock[0] + HELPER_PROGRESS_BOUND)
            release_owner.set()
            owner.join(HELPER_PROGRESS_BOUND)

        self.assertFalse(owner.is_alive())
        self.assertIsInstance(owner_result.get("error"), qdo.RedisTransportError)
        self.assertNotIn("value", owner_result)
        self.assertEqual(later_result, fresh_addresses)
        self.assertEqual(resolver_calls, [1, 2])

    def test_result_delivered_after_the_deadline_is_discarded(self):
        """Verify late DNS result is discarded, not cached."""
        clock = [1000.0]
        addresses = [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("192.0.2.1", 6379)),
        ]

        budget_read = qdo.threading.Event()
        phase_timeout = qdo._redis_phase_timeout

        def phase_timeout_then_signal(deadline, phase):
            """Wrap phase_timeout to signal when budget is read."""
            try:
                return phase_timeout(deadline, phase)
            finally:
                budget_read.set()

        def late_resolution(*_args, **_kwargs):
            """Resolve after the deadline passes mid-wait."""
            # The deadline passes only after the caller found budget left, so
            # the result reaches a caller that is already waiting for it.
            budget_read.wait(HELPER_PROGRESS_BOUND)
            clock[0] += 10.0
            return addresses

        with (
            mock.patch.object(qdo.socket, "getaddrinfo", late_resolution),
            mock.patch.object(qdo, "_REDIS_RESOLVE_PENDING", None),
            mock.patch.object(qdo, "_redis_phase_timeout", phase_timeout_then_signal),
            mock.patch.object(qdo.time, "monotonic", lambda: clock[0]),
        ):
            with self.assertRaisesRegex(qdo.RedisTransportError, "expired lookup"):
                qdo._redis_resolve(clock[0] + 5.0)
            self.assertIsNone(qdo._REDIS_RESOLVE_PENDING)

    def test_multiple_addresses_share_remaining_deadline(self):
        """Verify connection attempts split the remaining budget."""
        first = _FakeRedisSocket([])
        second = _FakeRedisSocket([])
        first.connect = mock.Mock(side_effect=TimeoutError("first timed out"))
        clock = mock.Mock(side_effect=[103.5, 103.6, 103.75])
        addresses = [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("192.0.2.1", 6379)),
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("192.0.2.2", 6379)),
        ]
        with (
            mock.patch.object(qdo, "_redis_resolve", return_value=addresses),
            mock.patch.object(qdo.socket, "socket", side_effect=[first, second]),
            mock.patch.object(qdo.time, "monotonic", clock),
        ):
            self.assertIs(qdo._redis_connect(104.0), second)
        self.assertEqual(first.timeouts, [0.5])
        self.assertEqual(second.timeouts, [0.25])

    def test_exhausted_transport_retry_raises_after_two_attempts(self):
        """Verify retry gives up after two failed transport attempts."""
        command = mock.Mock(
            side_effect=qdo.RedisTransportError("command read: timed out")
        )
        with (
            mock.patch.object(qdo, "_redis_command_once", command),
            mock.patch.object(qdo.time, "sleep"),
        ):
            with self.assertRaisesRegex(qdo.RedisTransportError, "command read"):
                qdo._redis_command("SET", "key", "value")
        self.assertEqual(command.call_count, 2)

    def test_first_attempt_consuming_deadline_records_exhaustion(self):
        """Verify exhaustion metric increments when budget runs out."""
        command = mock.Mock(
            side_effect=qdo.RedisTransportError("command read: timed out")
        )
        with (
            mock.patch.object(qdo, "_redis_command_once", command),
            mock.patch.object(qdo.time, "monotonic", side_effect=[100.0, 104.1]),
            mock.patch.dict(
                qdo._REDIS_TRANSPORT_METRICS,
                {"retries_total": 0, "recoveries_total": 0, "exhausted_total": 0},
                clear=True,
            ),
        ):
            with self.assertRaises(qdo.RedisTransportError):
                qdo._redis_command("SET", "key", "value")
            metrics = qdo._redis_transport_metrics()
        command.assert_called_once()
        self.assertEqual(
            metrics,
            {
                "retries_total": 0,
                "recoveries_total": 0,
                "exhausted_total": 1,
            },
        )

    def test_server_and_parse_errors_are_not_retried(self):
        """Verify server and protocol errors fail immediately."""
        failures = (
            RuntimeError("redis error: ERR bad command"),
            qdo.RedisProtocolError("invalid RESP length"),
        )
        for failure in failures:
            with self.subTest(failure=type(failure).__name__):
                command = mock.Mock(side_effect=failure)
                with (
                    mock.patch.object(qdo, "_redis_command_once", command),
                    mock.patch.object(qdo.time, "sleep") as sleep,
                ):
                    with self.assertRaises(type(failure)):
                        qdo._redis_command("SET", "key", "value")
                command.assert_called_once()
                sleep.assert_not_called()

    def test_unknown_or_non_idempotent_command_is_never_retried(self):
        """Verify non-idempotent commands are never retried."""
        for command_args in (
            ("INCR", "key"),
            ("EVAL", "return 1", 0),
            ("SET", "key", "value", "NX"),
            ("SET", "key", "value", "XX"),
            ("SET", "key", "value", "GET"),
            ("SET", "key", "value", b"NX"),
            (b"SET", "key", "value", b"XX"),
        ):
            with self.subTest(operation=command_args[0]):
                command = mock.Mock(
                    side_effect=qdo.RedisTransportError("command read: timed out")
                )
                with (
                    mock.patch.object(qdo, "_redis_command_once", command),
                    mock.patch.object(qdo.time, "sleep") as sleep,
                ):
                    with self.assertRaises(qdo.RedisTransportError):
                        qdo._redis_command(*command_args)
                command.assert_called_once()
                sleep.assert_not_called()

    def test_invalid_or_conflicting_set_expiry_grammar_is_never_retried(self):
        for modifiers in (
            ("EX", 1, "PX", 2),
            ("KEEPTTL", "EX", 1),
            ("KEEPTTL", "KEEPTTL"),
            ("EX", 0),
            ("EX", -1),
            ("EX", 1.5),
            ("EX", True),
            ("EX", 9223372036854775808),
            ("EX", "+1"),
            ("EX", " 1"),
            ("EX", b"-1"),
            ("EX", b"9" * 5000),
        ):
            with self.subTest(modifiers=modifiers):
                self.assertFalse(
                    qdo._redis_retry_safe(("SET", "key", "value", *modifiers))
                )

    def test_exact_positive_set_expiry_grammar_remains_retry_safe(self):
        for modifiers in (
            (),
            ("EX", 1),
            (b"PX", b"15000"),
            ("EXAT", "1"),
            ("PXAT", 1),
            ("KEEPTTL",),
        ):
            with self.subTest(modifiers=modifiers):
                self.assertTrue(
                    qdo._redis_retry_safe(("SET", "key", "value", *modifiers))
                )

    def test_retry_budget_is_monotonic_and_below_both_key_ttls(self):
        """Verify I/O budget stays below both fence and lane TTLs."""
        with (
            mock.patch.object(qdo, "FENCE_TTL_SECONDS", 5.0),
            mock.patch.object(qdo, "LANE_ADMIT_TTL_SECONDS", 15.0),
        ):
            budget = qdo._redis_io_budget_seconds()
        self.assertGreater(budget, 0)
        self.assertLess(budget, 5.0)
        self.assertLess(budget, 15.0)

    def test_closed_connection_is_a_typed_transport_failure(self):
        with self.assertRaises(qdo.RedisTransportError):
            qdo._redis_read_reply(_FakeRedisSocket([b""]))

    def test_malformed_resp_prefix_is_a_non_retryable_protocol_failure(self):
        with self.assertRaisesRegex(qdo.RedisProtocolError, "unsupported RESP"):
            qdo._redis_read_reply(_FakeRedisSocket([b"?malformed\r\n"]))

    def test_malformed_resp_numeric_grammar_is_rejected(self):
        for reply in (
            b": 1\r\n",
            b":+1\r\n",
            b":-\r\n",
            b"$+1\r\na\r\n",
            b"$ 1\r\na\r\n",
            b"$-0\r\n",
            b"$" + (b"9" * 5000) + b"\r\n",
        ):
            with self.subTest(reply=reply):
                with self.assertRaises(qdo.RedisProtocolError):
                    qdo._redis_read_reply(_FakeRedisSocket([reply]))

    def test_wrong_reply_types_fail_closed_per_operation(self):
        for operation, reply in (
            ("SET", b":1\r\n"),
            ("DEL", b"+OK\r\n"),
            ("GET", b"+OK\r\n"),
        ):
            with self.subTest(operation=operation):
                with self.assertRaises(qdo.RedisProtocolError):
                    qdo._redis_validate_command_reply(operation, reply)

    def test_valid_reply_types_are_accepted_per_operation(self):
        self.assertEqual(
            qdo._redis_validate_command_reply("SET", b"+OK\r\n"), b"+OK\r\n"
        )
        self.assertEqual(qdo._redis_validate_command_reply("DEL", b":0\r\n"), b":0\r\n")
        self.assertEqual(
            qdo._redis_validate_command_reply("GET", b"$-1\r\n"), b"$-1\r\n"
        )

    def test_auth_transport_failures_retry_only_with_safe_command(self):
        """Verify AUTH transport failures retry for safe commands."""
        for first_failure in (
            TimeoutError("AUTH write timed out"),
            TimeoutError("AUTH reply lost"),
        ):
            with self.subTest(phase=str(first_failure)):
                first = _FakeRedisSocket([])
                if "write" in str(first_failure):
                    first.sendall = mock.Mock(side_effect=first_failure)
                else:
                    first.replies = [first_failure]
                second = _FakeRedisSocket([b"+OK\r\n", b"$-1\r\n"])
                with (
                    mock.patch.object(qdo, "FENCE_REDIS_PASSWORD", "secret"),
                    mock.patch.object(
                        qdo, "_redis_connect", side_effect=[first, second]
                    ),
                    mock.patch.object(qdo.time, "sleep"),
                ):
                    self.assertEqual(qdo._redis_command("GET", "key"), b"$-1\r\n")

    def test_auth_server_and_malformed_replies_never_retry(self):
        """Verify bad AUTH replies fail without retry."""
        for reply, error in (
            (b"-ERR invalid password\r\n", RuntimeError),
            (b"?malformed\r\n", qdo.RedisProtocolError),
            (b"+PONG\r\n", qdo.RedisProtocolError),
        ):
            with self.subTest(reply=reply):
                sock = _FakeRedisSocket([reply])
                connect = mock.Mock(return_value=sock)
                with (
                    mock.patch.object(qdo, "FENCE_REDIS_PASSWORD", "secret"),
                    mock.patch.object(qdo, "_redis_connect", connect),
                    mock.patch.object(qdo.time, "sleep") as sleep,
                ):
                    with self.assertRaises(error):
                        qdo._redis_command("GET", "key")
                connect.assert_called_once()
                sleep.assert_not_called()

    def test_ambiguous_command_write_timeout_retries_unconditional_set(self):
        """Verify write timeout on unconditional SET still retries."""
        first = _FakeRedisSocket([])
        first.sendall = mock.Mock(side_effect=TimeoutError("command write timed out"))
        second = _FakeRedisSocket([b"+OK\r\n"])
        with (
            mock.patch.object(qdo, "FENCE_REDIS_PASSWORD", ""),
            mock.patch.object(qdo, "_redis_connect", side_effect=[first, second]),
            mock.patch.object(qdo.time, "sleep"),
        ):
            self.assertEqual(qdo._redis_command("SET", "key", "value"), b"+OK\r\n")

    def test_auth_must_return_exact_ok(self):
        """Verify AUTH rejects any reply other than +OK."""
        sock = _FakeRedisSocket([b"+PONG\r\n"])
        with (
            mock.patch.object(qdo, "FENCE_REDIS_PASSWORD", "secret"),
            mock.patch.object(qdo, "_redis_connect", return_value=sock),
        ):
            with self.assertRaisesRegex(qdo.RedisProtocolError, "AUTH"):
                qdo._redis_command_once(time.monotonic() + 1, "GET", "key")
        self.assertEqual(sock.sent, [qdo._redis_encode("AUTH", "secret")])

    def test_retry_counter_is_rendered_for_live_verification(self):
        controller = qdo.Controller(make_config())
        with mock.patch.dict(
            qdo._REDIS_TRANSPORT_METRICS,
            {"retries_total": 7, "recoveries_total": 5, "exhausted_total": 2},
            clear=True,
        ):
            rendered = controller.render()
        self.assertIn("# TYPE qdo_redis_transport_retries_total counter", rendered)
        self.assertIn("qdo_redis_transport_retries_total 7", rendered)
        self.assertIn("qdo_redis_transport_recoveries_total 5", rendered)
        self.assertIn("qdo_redis_transport_exhausted_total 2", rendered)


class ActuateFenceTests(unittest.TestCase):
    def setUp(self):
        self.controller = qdo.Controller(make_config())

    def actuate_swap(self, backend="litellm-redis"):
        """Actuate a fenced SWAP decision under *backend* and return the mocks."""
        with (
            mock.patch.object(qdo, "FENCE_BACKEND", backend),
            mock.patch.object(qdo, "redis_set_fence") as set_mock,
            mock.patch.object(qdo, "redis_clear_fence") as clear_mock,
        ):
            decision = policy.Decision(
                policy.SWAP, reason="x", fence=frozenset({"n27"})
            )
            self.controller._actuate_fence(decision)
        return set_mock, clear_mock

    def test_noop_when_backend_is_none(self):
        """Verify fence is skipped entirely when backend is none."""
        set_mock, clear_mock = self.actuate_swap(backend="none")
        set_mock.assert_not_called()
        clear_mock.assert_not_called()
        self.assertEqual(self.controller.fenced, frozenset())
        self.assertEqual(self.controller.metrics["fence_redis_writes_total"], 0)

    def test_sets_every_fenced_model_and_records_the_new_fence_set(self):
        """Verify SET writes for each fenced model and updates state."""
        set_mock, clear_mock = self.actuate_swap()
        set_mock.assert_called_once_with("n27")
        clear_mock.assert_not_called()
        self.assertEqual(self.controller.fenced, frozenset({"n27"}))
        self.assertEqual(self.controller.metrics["fence_redis_writes_total"], 1)
        self.assertEqual(self.controller.metrics["fence_redis_errors_total"], 0)

    def test_clears_a_model_that_drops_out_of_the_fence_on_the_next_tick(self):
        """Verify DEL fires when a model leaves the fence set."""
        with (
            mock.patch.object(qdo, "FENCE_BACKEND", "litellm-redis"),
            mock.patch.object(qdo, "redis_set_fence"),
            mock.patch.object(qdo, "redis_clear_fence") as clear_mock,
        ):
            self.controller._actuate_fence(
                policy.Decision(policy.SWAP, reason="x", fence=frozenset({"n27"}))
            )
            # The swap completed: the next decision no longer fences n27.
            self.controller._actuate_fence(
                policy.Decision(policy.NONE, reason="resident_serving")
            )
        clear_mock.assert_called_once_with("n27")
        self.assertEqual(self.controller.fenced, frozenset())

    def test_set_failure_increments_errors_without_crashing(self):
        """Verify SET error increments counter without raising."""
        with (
            mock.patch.object(qdo, "FENCE_BACKEND", "litellm-redis"),
            mock.patch.object(qdo, "redis_set_fence", side_effect=RuntimeError("boom")),
            mock.patch.object(qdo, "redis_clear_fence"),
        ):
            self.controller._actuate_fence(
                policy.Decision(policy.SWAP, reason="x", fence=frozenset({"n27"}))
            )
        self.assertEqual(self.controller.metrics["fence_redis_errors_total"], 1)
        self.assertEqual(self.controller.metrics["fence_redis_writes_total"], 0)
        # Still recorded as fenced: TTL is the fail-safe backstop, and the
        # unconditional per-tick refresh (not a diff) retries the SET next tick.
        self.assertEqual(self.controller.fenced, frozenset({"n27"}))

    def test_clear_failure_increments_errors_without_crashing(self):
        """Verify DEL error increments counter without raising."""
        with (
            mock.patch.object(qdo, "FENCE_BACKEND", "litellm-redis"),
            mock.patch.object(qdo, "redis_set_fence"),
            mock.patch.object(
                qdo, "redis_clear_fence", side_effect=RuntimeError("boom")
            ),
        ):
            self.controller._actuate_fence(
                policy.Decision(policy.SWAP, reason="x", fence=frozenset({"n27"}))
            )
            self.controller._actuate_fence(
                policy.Decision(policy.NONE, reason="resident_serving")
            )
        self.assertEqual(self.controller.metrics["fence_redis_errors_total"], 1)

    def test_exhausted_transport_retry_keeps_fence_failure_semantics(self):
        """Verify exhausted retry counts as a fence error."""
        transport = mock.Mock(
            side_effect=qdo.RedisTransportError("command read: timed out")
        )
        with (
            mock.patch.object(qdo, "FENCE_BACKEND", "litellm-redis"),
            mock.patch.object(qdo, "_redis_command_once", transport),
            mock.patch.object(qdo.time, "sleep"),
            mock.patch.object(qdo, "redis_clear_fence"),
        ):
            self.controller._actuate_fence(
                policy.Decision(policy.SWAP, reason="x", fence=frozenset({"n27"}))
            )
        self.assertEqual(transport.call_count, 2)
        self.assertEqual(self.controller.metrics["fence_redis_errors_total"], 1)
        self.assertEqual(self.controller.metrics["fence_redis_writes_total"], 0)
        self.assertEqual(self.controller.fenced, frozenset({"n27"}))


class PublishLaneAdmitTests(unittest.TestCase):
    """The lane-scoped steer channel: one lane per instance, fail-open always."""

    def setUp(self):
        """Initialise controller footprints, catalogue, state, and stale VRAM view."""
        self.controller = qdo.Controller(make_config())
        self.controller.footprints = {"n27": 22.1e9, "g20": 5.6e9}
        self.controller.catalogue = ["g20", "n27"]
        self.state = policy.QdoState(
            now=1000.0, resident="n27", residents=frozenset({"n27"})
        )
        self.vram = {
            "available": True,
            "headroom": 3.5e9,
            "state": "stale",
            "age_seconds": 12.26,
            "error": "TimeoutError",
        }

    def publish(
        self,
        set_mock,
        decision=None,
        engine_queue=None,
        running=None,
        measured_at=None,
        **env,
    ):
        """Run _publish_lane_admit with patched settings and return it."""
        settings = {
            "LANE_ADMIT_ENABLED": True,
            "LANE_NAME": "b60",
            "FENCE_REDIS_HOST": "litellm-redis.ai.svc.cluster.local",
            "FENCE_BACKEND": "none",
        }
        settings.update(env)
        with (
            mock.patch.multiple(qdo, **settings),
            mock.patch.object(qdo, "redis_set_lane_admit", set_mock),
        ):
            return self.controller._publish_lane_admit(
                self.state,
                {"n27": 970.0},
                self.vram,
                1000.0,
                {"n27": 90.0, "g20": 90.0},
                decision or policy.Decision(policy.NONE, reason="resident_serving"),
                engine_queue,
                running,
                measured_at,
            )

    def test_managed_envelope_carries_count_time(self):
        """Verify measured_at is serialized into the lane-admit envelope."""
        set_mock = mock.Mock()
        self.publish(set_mock, measured_at=100.0)
        self.assertEqual(json.loads(set_mock.call_args[0][1])["measured_at"], 100.0)

    def test_observe_mode_lists_no_model_as_leaving(self):
        """Verify observe mode publishes an empty leaving list even during handover."""
        self.controller.handover = policy.Handover("n27", "g20", 1030.0)
        set_mock = mock.Mock()
        with mock.patch.object(qdo, "ENFORCE", False):
            self.publish(
                set_mock, policy.Decision(policy.LOAD, "free_card", target="g20")
            )
        self.assertEqual(json.loads(set_mock.call_args[0][1])["leaving"], [])

    @mock.patch.object(qdo, "ENFORCE", True)
    def test_the_unloaded_model_stays_listed_during_the_handover(self):
        """Verify enforced handover lists the unloaded model in drain and leaving."""
        self.controller.handover = policy.Handover("n27", "g20", 1030.0)
        set_mock = mock.Mock()
        self.publish(set_mock, policy.Decision(policy.LOAD, "free_card", target="g20"))
        payload = json.loads(set_mock.call_args[0][1])
        self.assertEqual(payload["drain"], ["n27"])
        self.assertEqual(payload["leaving"], ["n27"])

    def test_publishes_with_the_group_fence_backend_disabled(self):
        """Verify lane publish works without a group fence backend."""
        set_mock = mock.Mock()
        self.publish(set_mock)
        lane, payload = set_mock.call_args[0]
        self.assertEqual(lane, "b60")
        self.assertEqual(
            json.loads(payload),
            {
                "version": 2,
                "models": {"g20": 0, "n27": 1},
                "ready": None,
                "drain": [],
                "leaving": [],
                "saturated": False,
                "engine_queue": None,
                "free_bytes": 3.5e9,
                "measured_at": None,
                "vram": {
                    "state": "stale",
                    "age_seconds": 12.3,
                    "error": "TimeoutError",
                },
            },
        )
        self.assertEqual(self.controller.metrics["lane_admit_writes_total"], 1)
        self.assertEqual(self.controller.metrics["lane_admit_errors_total"], 0)

    def test_ready_lists_only_models_the_executor_reports_ready(self):
        """Load state is measured apart from the admit table.

        The 2026-10-11 reading: the B60 table admitted the 20B (it could be
        loaded by eviction) while only the 27B was ready. A loading model is
        not ready either.
        """
        set_mock = mock.Mock()
        self.vram = {"available": False, "headroom": None}
        self.publish(
            set_mock, running={"n27": "ready", "g20": "starting", "x1": "stopping"}
        )
        payload = json.loads(set_mock.call_args[0][1])
        self.assertEqual(payload["models"], {"g20": 1, "n27": 1})
        self.assertEqual(payload["ready"], ["n27"])
        with mock.patch.object(qdo, "LANE_NAME", "b60"):
            rendered = self.controller.render()
        self.assertIn('qdo_lane_ready{lane="b60",model="n27"} 1', rendered)
        self.assertIn('qdo_lane_ready{lane="b60",model="g20"} 0', rendered)

    def test_an_empty_executor_publishes_an_empty_ready_list(self):
        """Verify empty running state yields an empty ready list."""
        set_mock = mock.Mock()
        self.publish(set_mock, running={})
        self.assertEqual(json.loads(set_mock.call_args[0][1])["ready"], [])

    def test_an_unread_load_state_is_published_as_unknown_not_as_empty(self):
        """Verify unread load state publishes ready=None, not []."""
        set_mock = mock.Mock()
        self.publish(set_mock)
        self.assertIsNone(json.loads(set_mock.call_args[0][1])["ready"])
        with mock.patch.object(qdo, "LANE_NAME", "b60"):
            self.assertNotIn("qdo_lane_ready", self.controller.render())

    def test_engine_queue_saturation_folds_into_the_same_flag(self):
        """A full engine saturates the lane even while VRAM reads healthy.

        The 2026-08-28 incident shape: card at 79% (no spill) while the engine
        queued 22 requests against its slots. The consumer keys off `saturated`
        alone, so this fold needs no consumer edit.
        """
        set_mock = mock.Mock()
        self.publish(
            set_mock,
            engine_queue={
                "available": True,
                "saturated": True,
                "models": {"n27": {"graphs": 22.0, "slots": 2, "queued": 20.0}},
            },
        )
        _, payload = set_mock.call_args[0]
        decoded = json.loads(payload)
        self.assertTrue(decoded["saturated"])
        self.assertEqual(decoded["engine_queue"]["n27"]["queued"], 20.0)

    def test_unavailable_engine_queue_never_saturates(self):
        """A blind probe must not throttle: unavailable folds to False."""
        set_mock = mock.Mock()
        self.publish(
            set_mock,
            engine_queue={"available": False, "saturated": True, "models": {}},
        )
        _, payload = set_mock.call_args[0]
        self.assertFalse(json.loads(payload)["saturated"])

    def test_publishes_measured_saturation_so_the_consumer_can_backpressure(self):
        """The lane table carries the card's OWN occupancy, not a configured cap."""
        set_mock = mock.Mock()
        self.vram = {"available": True, "headroom": 1.0e8, "spill_suspected": True}
        self.publish(set_mock)
        payload = json.loads(set_mock.call_args[0][1])
        self.assertTrue(payload["saturated"])
        self.assertEqual(payload["free_bytes"], 1.0e8)

    def test_full_card_with_idle_engine_slots_is_not_saturated(self):
        """A full card whose engine has free slots must not hold requests.

        The 2026-10-20 B60 shape: resident weights kept used above the spill
        threshold for most of the hour while q27 ran 0-1 of 2 slots, and every
        held batch call waited on an idle engine.
        """
        set_mock = mock.Mock()
        self.vram = {"available": True, "headroom": 1.0e7, "spill_suspected": True}
        self.publish(
            set_mock,
            engine_queue={
                "available": True,
                "saturated": False,
                "models": {"n27": {"graphs": 1.0, "slots": 2, "queued": 0.0}},
            },
        )
        self.assertFalse(json.loads(set_mock.call_args[0][1])["saturated"])

    def test_blind_vram_read_publishes_unsaturated_so_it_never_throttles(self):
        """A blind arbiter must get out of the way, not hold every request."""
        set_mock = mock.Mock()
        self.vram = {"available": False, "headroom": None, "spill_suspected": True}
        self.publish(set_mock)
        payload = json.loads(set_mock.call_args[0][1])
        self.assertFalse(payload["saturated"])
        self.assertIsNone(payload["free_bytes"])

    @mock.patch.object(qdo, "ENFORCE", True)
    def test_swap_publishes_only_this_lanes_resident_drain(self):
        """Verify SWAP publishes resident drain and leaving sets and exports metrics."""
        set_mock = mock.Mock()
        self.controller.drain_hold = policy.DrainHold("n27", 900.0)
        self.publish(
            set_mock,
            decision=policy.Decision(
                policy.SWAP,
                reason="min_residency_elapsed",
                evict="n27",
                fence=frozenset({"n27"}),
            ),
        )
        payload = json.loads(set_mock.call_args[0][1])
        self.assertEqual(payload["models"], {"g20": 0, "n27": 1})
        self.assertEqual(payload["drain"], ["n27"])
        self.assertEqual(payload["leaving"], ["n27"])
        self.assertEqual(self.controller.metrics["lane_drain"], {"n27"})
        with mock.patch.object(qdo, "LANE_NAME", "b60"):
            rendered = self.controller.render()
        self.assertIn('qdo_lane_drain{lane="b60",model="n27"} 1', rendered)
        self.assertIn('qdo_lane_drain{lane="b60",model="g20"} 0', rendered)
        self.assertIn('qdo_lane_leaving{lane="b60",model="n27"} 1', rendered)
        self.assertIn('qdo_lane_leaving{lane="b60",model="g20"} 0', rendered)

    def test_publishes_only_this_instances_lane(self):
        set_mock = mock.Mock()
        self.publish(set_mock, LANE_NAME="b580")
        self.assertEqual(set_mock.call_args[0][0], "b580")
        self.assertEqual(set_mock.call_count, 1)

    def test_no_lane_name_publishes_nothing(self):
        set_mock = mock.Mock()
        self.assertFalse(self.publish(set_mock, LANE_NAME=""))
        set_mock.assert_not_called()

    def test_no_redis_host_publishes_nothing(self):
        set_mock = mock.Mock()
        self.assertFalse(self.publish(set_mock, FENCE_REDIS_HOST=""))
        set_mock.assert_not_called()

    def test_disabled_publishes_nothing(self):
        set_mock = mock.Mock()
        self.assertIsNone(self.publish(set_mock, LANE_ADMIT_ENABLED=False))
        set_mock.assert_not_called()

    def test_empty_startup_catalogue_blocks_publish_until_observed(self):
        self.controller.catalogue = []
        set_mock = mock.Mock()
        self.assertFalse(self.publish(set_mock))
        set_mock.assert_not_called()
        self.assertEqual(self.controller.metrics["lane_admit_errors_total"], 1)

    def test_publish_uses_last_proven_catalogue_without_http(self):
        set_mock = mock.Mock()
        with mock.patch.object(
            qdo, "fetch_catalogue", side_effect=AssertionError("HTTP before SET")
        ):
            self.assertTrue(self.publish(set_mock))
        set_mock.assert_called_once()

    def test_redis_failure_is_counted_and_never_crashes_the_tick(self):
        set_mock = mock.Mock(side_effect=RuntimeError("redis down"))
        self.publish(set_mock)
        self.assertEqual(self.controller.metrics["lane_admit_errors_total"], 1)
        self.assertEqual(self.controller.metrics["lane_admit_writes_total"], 0)
        # No table published: the key expires and the consumer admits every lane.
        self.assertEqual(self.controller.metrics["lane_admit"], {})

    def test_exhausted_transport_retry_keeps_lane_failure_semantics(self):
        """Verify exhausted retry counts as a lane admit error."""
        transport = mock.Mock(
            side_effect=qdo.RedisTransportError("command read: timed out")
        )
        setter = mock.Mock(side_effect=qdo.redis_set_lane_admit)
        with (
            mock.patch.object(qdo, "_redis_command_once", transport),
            mock.patch.object(qdo.time, "sleep"),
        ):
            self.publish(setter)
        self.assertEqual(transport.call_count, 2)
        self.assertEqual(self.controller.metrics["lane_admit_errors_total"], 1)
        self.assertEqual(self.controller.metrics["lane_admit_writes_total"], 0)
        self.assertEqual(self.controller.metrics["lane_admit"], {})


class FirstCatalogueTests(unittest.TestCase):
    def setUp(self):
        """Reset STOP event and patch lane settings."""
        qdo.STOP.clear()
        settings = mock.patch.multiple(
            qdo,
            LANE_ADMIT_ENABLED=True,
            LANE_NAME="b60",
            FENCE_REDIS_HOST="redis",
            FENCE_BACKEND="none",
            POLL_INTERVAL=0.01,
        )
        settings.start()
        self.addCleanup(settings.stop)
        self.controller = qdo.Controller(make_config())

    def tearDown(self):
        """Clear STOP event after each test."""
        qdo.STOP.clear()

    def test_first_tick_publishes_after_catalogue_observed(self):
        """Verify first tick waits for catalogue before publishing."""
        output = io.StringIO()
        tick = self.controller.tick

        def first_tick():
            """Run one tick then set the stop signal."""
            try:
                tick()
            finally:
                qdo.STOP.set()

        with (
            mock.patch.object(
                qdo,
                "fetch_catalogue",
                side_effect=[RuntimeError("not ready"), ["g20", "n27"]],
            ) as catalogue,
            mock.patch.object(qdo, "redis_set_lane_admit") as publish,
            mock.patch.object(
                qdo, "fetch_json", side_effect=[{"running": []}, {"data": []}]
            ),
            mock.patch.object(qdo, "fetch_inflight_snapshot", return_value=[]),
            mock.patch.object(qdo.VramReader, "snapshot", return_value=fresh_vram()),
            mock.patch.object(
                qdo.urllib.request, "urlopen", side_effect=OSError("no network")
            ),
            mock.patch.object(self.controller, "_routed_demand", return_value=set()),
            mock.patch.object(self.controller, "_restore_startup_caches_once"),
            mock.patch.object(self.controller, "_refresh_pool"),
            mock.patch.object(self.controller, "tick", side_effect=first_tick) as ticks,
            contextlib.redirect_stdout(output),
        ):
            worker = threading.Thread(
                target=qdo.poll_loop, args=(self.controller,), daemon=True
            )
            worker.start()
            worker.join(timeout=2)
            qdo.STOP.set()
            worker.join(timeout=2)
        self.assertFalse(worker.is_alive())
        ticks.assert_called_once_with()
        publish.assert_called_once()
        lane, payload = publish.call_args.args
        self.assertEqual(lane, "b60")
        self.assertEqual(json.loads(payload)["models"], {"g20": 1, "n27": 1})
        self.assertEqual(catalogue.call_count, 2)
        self.assertIsNotNone(self.controller.catalogue_last_read)
        self.assertIn("lane catalogue observed (2 models)", output.getvalue())
        self.assertNotIn("lane admit publish failed", output.getvalue())

    def test_catalogue_wait_is_bounded(self):
        """Verify catalogue wait respects its time bound."""
        output = io.StringIO()
        with (
            mock.patch.object(
                qdo, "fetch_catalogue", side_effect=RuntimeError("not ready")
            ) as fetch,
            contextlib.redirect_stdout(output),
        ):
            started = time.monotonic()
            self.assertFalse(self.controller.await_first_catalogue(bound=0.3))
            elapsed = time.monotonic() - started
        self.assertGreaterEqual(elapsed, 0.3)
        self.assertLess(elapsed, 1.3)
        self.assertGreater(fetch.call_count, 1)
        self.assertTrue(
            all(0 < call.kwargs["timeout"] <= 0.3 for call in fetch.call_args_list)
        )
        self.assertIn("lane catalogue not observed after", output.getvalue())
        self.assertIn("not ready", output.getvalue())
        self.assertEqual(self.controller.catalogue, [])
        self.assertIsNone(self.controller.catalogue_last_read)

    def test_catalogue_wait_skipped_without_lane_publishing(self):
        """Verify no catalogue wait when lane publishing is off."""
        for name, value in (
            ("LANE_ADMIT_ENABLED", False),
            ("LANE_NAME", ""),
            ("FENCE_REDIS_HOST", ""),
        ):
            with self.subTest(setting=name), mock.patch.object(qdo, name, value):
                with mock.patch.object(qdo, "fetch_catalogue") as fetch:
                    self.assertIsNone(self.controller.await_first_catalogue())
                fetch.assert_not_called()

    def test_catalogue_wait_stops_on_signal(self):
        """Verify catalogue wait exits early on STOP signal."""
        output = io.StringIO()
        qdo.STOP.set()
        with (
            mock.patch.object(qdo, "fetch_catalogue") as fetch,
            contextlib.redirect_stdout(output),
        ):
            started = time.monotonic()
            self.assertFalse(self.controller.await_first_catalogue(bound=0.3))
            elapsed = time.monotonic() - started
        self.assertLess(elapsed, 0.3)
        fetch.assert_not_called()
        self.assertNotIn("not observed", output.getvalue())


@contextlib.contextmanager
def _patch_ready_tick_inputs():
    """Patch running models, inflight requests, and VRAM for a ready n27 tick."""
    with (
        mock.patch.object(
            qdo,
            "fetch_json",
            side_effect=[
                {"running": [{"model": "n27", "state": "ready"}]},
                {"data": []},
            ],
        ),
        mock.patch.object(qdo, "fetch_inflight_snapshot", return_value=[]),
        mock.patch.object(qdo.VramReader, "snapshot", return_value=fresh_vram()),
    ):
        yield


@contextlib.contextmanager
def _stub_controller_tail(controller):
    """Stub post-actuation controller methods shared by tick actuation tests."""
    with (
        mock.patch.object(controller, "_learn_load_duration"),
        mock.patch.object(controller, "_learn_footprint"),
        mock.patch.object(controller, "_observe_catalogue"),
        mock.patch.object(controller, "_restore_startup_caches_once"),
        mock.patch.object(controller, "_refresh_pool"),
        mock.patch.object(controller, "_publish"),
    ):
        yield


class TickOrderingTests(unittest.TestCase):
    def setUp(self):
        """Forbid DNS lookups and live HTTP connections during tick ordering tests."""
        dns_calls = []

        def forbid_getaddrinfo(*args, **_kwargs):
            """Record unexpected getaddrinfo arguments and fail the test."""
            dns_calls.append(args[:2])
            raise AssertionError(f"unexpected socket.getaddrinfo call: {args[:2]!r}")

        dns_patcher = mock.patch.object(
            socket, "getaddrinfo", side_effect=forbid_getaddrinfo
        )
        urlopen_patcher = mock.patch.object(
            qdo.urllib.request,
            "urlopen",
            side_effect=OSError("network disabled in tests"),
        )
        dns_patcher.start()
        urlopen_patcher.start()
        self.addCleanup(
            lambda: self.assertEqual(
                dns_calls, [], f"unexpected DNS lookup: {dns_calls!r}"
            )
        )
        self.addCleanup(dns_patcher.stop)
        self.addCleanup(urlopen_patcher.stop)

    def test_main_performs_no_observational_cache_read_before_poller_start(self):
        """Verify main starts pollers before reading cached state."""
        controller = mock.Mock()
        controller.render.return_value = ""
        started = []

        class FakeThread:
            def __init__(self, **kwargs):
                """Store thread name from kwargs."""
                self.name = kwargs.get("name")

            def start(self):
                """Record thread name at start time."""
                started.append(self.name)

        class FakeServer:
            def __init__(self, *_args):
                """Accept HTTP server constructor arguments."""

            def serve_forever(self):
                """Raise RuntimeError to exit main after thread startup."""
                raise RuntimeError("stop")

        with (
            mock.patch.object(qdo, "FENCE_BACKEND", "none"),
            mock.patch.object(qdo, "build_config", return_value=make_config()),
            mock.patch.object(qdo, "Controller", return_value=controller),
            mock.patch.object(qdo.threading, "Thread", FakeThread),
            mock.patch.object(qdo, "ThreadingHTTPServer", FakeServer),
        ):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                qdo.main()
        self.assertEqual(started, ["controller", "pool-envelopes", "vram-reader"])
        controller.load_footprints.assert_not_called()
        controller.restore_load_durations.assert_not_called()

    @staticmethod
    def _record_tick_phases(controller):
        """Run one controller tick with phase spies and return (calls, published)."""
        calls = []
        published = []
        with (
            _patch_ready_tick_inputs(),
            mock.patch.multiple(
                controller,
                _learn_load_duration=lambda *_a: calls.append("load-persist"),
                _learn_footprint=lambda *_a: calls.append("footprint-probe"),
                _publish_lane_admit=lambda *a: (
                    calls.append("lane"),
                    published.append(a[-2]),
                    True,
                )[2],
                _actuate_fence=lambda *_a: (calls.append("fence"), True)[1],
                _actuate=lambda *_a: calls.append("actuate"),
                _publish=lambda *_a: calls.append("metrics"),
                _observe_catalogue=lambda *_a: calls.append("catalogue-refresh"),
                _restore_startup_caches_once=lambda *_a: calls.append("startup-cache"),
                _refresh_pool=lambda *_a: calls.append("pool"),
            ),
        ):
            controller.tick()
        return calls, published

    def test_safety_precedes_slow_catalogue_footprint_and_pool_io(self):
        """Verify tick phases run in the required safety order."""
        controller = qdo.Controller(make_config())
        calls, published = self._record_tick_phases(controller)
        self.assertEqual(
            calls,
            [
                "lane",
                "fence",
                "actuate",
                "metrics",
                "catalogue-refresh",
                "startup-cache",
                "load-persist",
            ],
        )
        # Footprint and pool probes cross the network: never inside a tick.
        self.assertNotIn("footprint-probe", calls)
        self.assertNotIn("pool", calls)
        self.assertEqual(controller.learn_observation[:2], ({"n27": "ready"}, "n27"))
        # The publisher gets this tick's measured load state, not a cached one.
        self.assertEqual(published, [{"n27": "ready"}])

    def run_ready_swap(
        self, redis_set, *, lane_enabled=False, fence_backend="litellm-redis"
    ):
        """Execute a tick with a ready SWAP decision and return events."""
        controller = qdo.Controller(make_config())
        decision = policy.Decision(
            policy.SWAP,
            reason="drained",
            target="g20",
            evict="n27",
            ready_to_unload=True,
            fence=frozenset({"n27"}),
        )
        events = []
        unload = mock.Mock(side_effect=lambda _model: events.append("unload"))

        def record_fence(model):
            """Record fence event and invoke *redis_set*."""
            events.append("fence")
            return redis_set(model)

        with (
            mock.patch.object(qdo, "ENFORCE", True),
            mock.patch.object(qdo, "LANE_ADMIT_ENABLED", lane_enabled),
            mock.patch.object(qdo, "FENCE_BACKEND", fence_backend),
            _patch_ready_tick_inputs(),
            mock.patch.object(qdo.policy, "decide", return_value=decision),
            mock.patch.object(qdo, "redis_set_fence", side_effect=record_fence),
            mock.patch.object(qdo, "unload_model", unload),
            _stub_controller_tail(controller),
        ):
            controller.tick()
        return controller, events, unload

    def test_fence_set_completes_before_a_ready_unload(self):
        controller, events, unload = self.run_ready_swap(mock.Mock())
        self.assertEqual(events, ["fence", "unload"])
        unload.assert_called_once_with("n27")
        self.assertEqual(controller.metrics["unload_calls_total"], 1)

    def test_exhausted_fence_transport_failure_blocks_the_unload(self):
        """Verify failed fence SET prevents the model unload."""
        transport = mock.Mock(
            side_effect=qdo.RedisTransportError("command read: timed out")
        )

        def exhausted(_model):
            """Simulate an exhausted transport during fence SET."""
            with (
                mock.patch.object(qdo, "_redis_command_once", transport),
                mock.patch.object(qdo.time, "sleep"),
            ):
                qdo._redis_command(
                    "SET",
                    qdo.fence_key("n27"),
                    "1",
                    "EX",
                    max(1, int(qdo.FENCE_TTL_SECONDS)),
                )

        controller, events, unload = self.run_ready_swap(exhausted)
        self.assertEqual(transport.call_count, 2)
        self.assertEqual(events, ["fence"])
        unload.assert_not_called()
        self.assertEqual(controller.metrics["unload_calls_total"], 0)
        self.assertEqual(controller.metrics["fence_redis_errors_total"], 1)
        self.assertEqual(
            controller.metrics["admission_publication_blocked_total"][policy.SWAP],
            1,
        )
        self.assertEqual(controller.metrics["swap_blocked_no_fence_total"], 0)

    def test_intentionally_disabled_publishers_preserve_existing_actuation(self):
        controller, events, unload = self.run_ready_swap(
            mock.Mock(), fence_backend="none"
        )
        self.assertEqual(events, ["unload"])
        unload.assert_called_once_with("n27")
        self.assertEqual(controller.metrics["unload_calls_total"], 1)

    def test_either_configured_publisher_failure_blocks_swap(self):
        """Verify a failed publisher prevents the swap actuation."""
        controller = qdo.Controller(make_config())
        decision = policy.Decision(
            policy.SWAP,
            reason="drained",
            target="g20",
            evict="n27",
            ready_to_unload=True,
            fence=frozenset({"n27"}),
        )
        with (
            mock.patch.object(qdo, "ENFORCE", True),
            mock.patch.object(controller, "_publish_lane_admit", return_value=False),
            mock.patch.object(controller, "_actuate_fence", return_value=True),
            mock.patch.object(qdo, "unload_model") as unload,
        ):
            controller._actuate(decision, policy.QdoState(now=1), {}, False)
        unload.assert_not_called()
        self.assertEqual(
            controller.metrics["admission_publication_blocked_total"][policy.SWAP], 1
        )

    def test_either_configured_publisher_failure_blocks_load_warm(self):
        """Verify a failed publisher prevents warm-loading."""
        controller = qdo.Controller(make_config())
        decision = policy.Decision(policy.LOAD, reason="cold", target="g20")
        with (
            mock.patch.object(qdo, "ENFORCE", True),
            mock.patch.object(qdo, "WARM_ENABLED", True),
            mock.patch.object(controller, "_warm") as warm,
        ):
            controller._actuate(decision, policy.QdoState(now=1), {}, False)
        warm.assert_not_called()
        self.assertEqual(
            controller.metrics["admission_publication_blocked_total"][policy.LOAD], 1
        )

    def test_unknown_fence_backend_fails_closed(self):
        controller = qdo.Controller(make_config())
        with mock.patch.object(qdo, "FENCE_BACKEND", "typo"):
            self.assertFalse(
                controller._actuate_fence(policy.Decision(policy.NONE, reason="x"))
            )

    def test_both_publishers_enabled_either_failure_blocks_load_and_swap(self):
        """Verify any publisher failure blocks both LOAD and SWAP."""
        for action, lane_result, fence_result in (
            (policy.SWAP, False, True),
            (policy.SWAP, True, False),
            (policy.LOAD, False, True),
            (policy.LOAD, True, False),
        ):
            with self.subTest(
                action=action, lane_result=lane_result, fence_result=fence_result
            ):
                controller = qdo.Controller(make_config())
                decision = policy.Decision(
                    action,
                    reason="publication-test",
                    target="g20",
                    evict="n27" if action == policy.SWAP else None,
                    ready_to_unload=action == policy.SWAP,
                    fence=frozenset({"n27"}) if action == policy.SWAP else frozenset(),
                )
                with (
                    mock.patch.object(qdo, "ENFORCE", True),
                    mock.patch.object(qdo, "WARM_ENABLED", True),
                    _patch_ready_tick_inputs(),
                    mock.patch.object(qdo.policy, "decide", return_value=decision),
                    mock.patch.object(
                        controller, "_publish_lane_admit", return_value=lane_result
                    ),
                    mock.patch.object(
                        controller, "_actuate_fence", return_value=fence_result
                    ),
                    _stub_controller_tail(controller),
                    mock.patch.object(qdo, "unload_model") as unload,
                    mock.patch.object(controller, "_warm") as warm,
                ):
                    controller.tick()
                unload.assert_not_called()
                warm.assert_not_called()
                self.assertEqual(
                    controller.metrics["admission_publication_blocked_total"][action],
                    1,
                )


class ResidencyAgeTests(unittest.TestCase):
    def test_each_co_resident_keeps_its_own_arrival_time(self):
        controller = qdo.Controller(make_config())
        controller._observe_residency_ages(frozenset({"n27"}), 100.0)
        ages = controller._observe_residency_ages(frozenset({"n27", "g20"}), 160.0)
        self.assertEqual(ages, {"n27": 100.0, "g20": 160.0})

    def test_a_departed_model_drops_out_immediately(self):
        controller = qdo.Controller(make_config())
        controller._observe_residency_ages(frozenset({"n27", "g20"}), 100.0)
        ages = controller._observe_residency_ages(frozenset({"g20"}), 160.0)
        self.assertEqual(ages, {"g20": 100.0})


if __name__ == "__main__":
    unittest.main(verbosity=2)
