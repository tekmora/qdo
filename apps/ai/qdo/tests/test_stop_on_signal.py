"""On 2026-11-10 QDO ignored SIGTERM as PID 1, delaying every Recreate rollout.

These tests prove termination exits zero inside grace, including as PID 1,
and both worker loops stop after their running work finishes.
"""

import contextlib
import io
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "files"))

import qdo

QDO_PATH = pathlib.Path(__file__).parents[1] / "files" / "qdo.py"


def clean_env():
    """Return a minimal env dict for a QDO subprocess."""
    return {
        "PATH": os.defpath,
        "QDO_LLAMASWAP_BASE_URL": "http://127.0.0.1:9",
        "QDO_METRICS_PORT": "0",
        "QDO_POLL_INTERVAL_SECONDS": "0.2",
        "QDO_HTTP_TIMEOUT_SECONDS": "0.5",
    }


def child_pid(process):
    """Read the first child PID from procfs task children; refuse PIDs <= 1."""
    children = pathlib.Path(
        f"/proc/{process.pid}/task/{process.pid}/children"
    ).read_text()
    (child,) = children.split()
    pid = int(child)
    if pid <= 1:
        raise ValueError("refusing to signal PID %d" % pid)
    return pid


def cleanup_process(process, reader, pid1):
    """Kill and reap a QDO subprocess and its reader thread."""
    if process.poll() is None:
        if pid1:
            try:
                os.kill(child_pid(process), signal.SIGKILL)
            except (ProcessLookupError, FileNotFoundError, ValueError):
                pass
        process.kill()
    process.wait(timeout=5)
    reader.join(timeout=5)
    process.stdout.close()


class ChildPidBoundTests(unittest.TestCase):
    def read_as(self, text):
        """Return child_pid for a fake process whose procfs children read as text."""
        process = mock.Mock(pid=4242)
        with mock.patch.object(pathlib.Path, "read_text", return_value=text):
            return child_pid(process)

    def test_returns_pid_above_one(self):
        """Verify a child PID of 2 is returned unchanged."""
        self.assertEqual(self.read_as("2\n"), 2)

    def test_refuses_pid_one_and_zero(self):
        """Verify PIDs 1 and 0 raise instead of reaching os.kill."""
        for text in ("1\n", "0\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.read_as(text)


class StopOnSignalTests(unittest.TestCase):
    def setUp(self):
        """Clear the global stop event before each test."""
        qdo.STOP.clear()

    def tearDown(self):
        """Clear the global stop event after each test."""
        qdo.STOP.clear()

    def start_qdo(self, env, prefix=()):
        """Launch QDO as a subprocess and wait for the serving line."""
        process = subprocess.Popen(
            [*prefix, sys.executable, "-B", "-u", str(QDO_PATH)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        output = []
        serving = threading.Event()

        def read_lines():
            """Drain stdout into output and signal when serving."""
            for line in process.stdout:
                output.append(line)
                if "qdo controller serving" in line:
                    serving.set()

        reader = threading.Thread(target=read_lines, daemon=True)
        reader.start()
        self.addCleanup(cleanup_process, process, reader, bool(prefix))
        self.assertTrue(serving.wait(15), "QDO did not start:\n" + "".join(output))
        return process, reader, output

    def test_sigterm_exits_zero_inside_grace(self):
        """Verify SIGTERM produces exit 0 within the grace period."""
        process, reader, output = self.start_qdo(clean_env())
        started = time.monotonic()
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=10)
        elapsed = time.monotonic() - started
        reader.join(timeout=2)
        self.assertEqual(process.returncode, 0, "".join(output))
        self.assertLess(elapsed, 10)
        self.assertIn("SIGTERM received, stopping", "".join(output))
        self.assertIn("qdo: stopped", "".join(output))

    def test_sigterm_as_pid1_exits_zero(self):
        """Verify SIGTERM exits zero when QDO runs as PID 1."""
        unshare = shutil.which("unshare")
        if unshare is None:
            self.skipTest("unshare -Urpf unavailable: executable not found")
        available = subprocess.run(
            [unshare, "-Urpf", "true"],
            env=clean_env(),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if available.returncode:
            self.skipTest("unshare -Urpf unavailable: " + available.stderr.strip())
        process, reader, output = self.start_qdo(clean_env(), (unshare, "-Urpf"))
        os.kill(child_pid(process), signal.SIGTERM)
        process.wait(timeout=10)
        reader.join(timeout=2)
        self.assertEqual(process.returncode, 0, "".join(output))
        self.assertIn("qdo: stopped", "".join(output))

    def test_poll_loop_finishes_running_tick_then_stops(self):
        """Verify poll loop completes the current tick before exiting."""
        controller = mock.Mock()
        controller.tick.side_effect = qdo.STOP.set
        worker = threading.Thread(target=qdo.poll_loop, args=(controller,), daemon=True)
        worker.start()
        worker.join(timeout=2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(controller.tick.call_count, 1)

    def test_pool_envelope_loop_stops(self):
        """Verify envelope loop exits after STOP is set."""
        with mock.patch.object(
            qdo, "publish_pool_envelopes", side_effect=qdo.STOP.set
        ) as publish:
            worker = threading.Thread(target=qdo.pool_envelope_loop, daemon=True)
            worker.start()
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
            publish.assert_called_once_with()

    @staticmethod
    def _fake_thread_class(started, joined):
        """Build a fake Thread class recording starts and bounded timeout joins."""

        class FakeThread:
            def __init__(self, **kwargs):
                """Store the thread name from keyword arguments."""
                self.name = kwargs.get("name")

            def start(self):
                """Record that this fake thread started."""
                started.append(self.name)

            def join(self, timeout=None):
                """Record the join timeout and sleep up to that bounded duration."""
                joined.append((self.name, timeout))
                if timeout is not None and timeout > 0:
                    end = time.monotonic() + timeout
                    for _ in range(64):
                        remaining = end - time.monotonic()
                        if remaining <= 0:
                            break
                        time.sleep(remaining)

            def is_alive(self):
                """Report the fake thread as still running."""
                return True

        return FakeThread

    def test_main_joins_every_thread_within_shared_deadline(self):
        """Verify main starts and joins all three worker threads within one deadline."""
        started = []
        joined = []
        stop_join = 0.05
        output = io.StringIO()
        fake_thread = self._fake_thread_class(started, joined)

        class FakeServer:
            def __init__(self, *_args):
                """Initialise an unclosed fake HTTP server."""
                self.closed = False

            def serve_forever(self):
                """Return immediately to exercise the shutdown path."""
                return None

            def server_close(self):
                """Mark the fake HTTP server closed."""
                self.closed = True

        with (
            mock.patch.object(qdo, "FENCE_BACKEND", "none"),
            mock.patch.object(qdo, "STOP_JOIN_SECONDS", stop_join),
            mock.patch.object(qdo, "_controller", None),
            mock.patch.object(qdo, "build_config", return_value=mock.Mock()),
            mock.patch.object(qdo, "Controller", return_value=mock.Mock()),
            mock.patch.object(qdo.threading, "Thread", fake_thread),
            mock.patch.object(qdo, "ThreadingHTTPServer", FakeServer),
            mock.patch.object(qdo.signal, "signal"),
            contextlib.redirect_stdout(output),
        ):
            qdo.main()

        threads = ["controller", "pool-envelopes", "vram-reader"]
        self.assertEqual(started, threads)
        self.assertEqual([name for name, _ in joined], threads)
        for _name, timeout in joined:
            self.assertIsInstance(timeout, (int, float))
            self.assertNotIsInstance(timeout, bool)
            self.assertGreaterEqual(timeout, 0.0)
            self.assertLessEqual(timeout, stop_join)
        self.assertLessEqual(sum(timeout for _, timeout in joined), stop_join)
        self.assertIn("pool envelopes", output.getvalue())

    def test_start_qdo_passes_dont_write_bytecode_flag(self):
        """Verify start_qdo launches Python with -B and -u."""
        fake_proc = mock.Mock()
        fake_proc.poll.return_value = 0
        fake_proc.stdout = io.StringIO("qdo controller serving :0\n")
        with mock.patch.object(subprocess, "Popen", return_value=fake_proc) as popen:
            self.start_qdo(clean_env())
        self.assertEqual(
            popen.call_args[0][0],
            [sys.executable, "-B", "-u", str(QDO_PATH)],
        )


if __name__ == "__main__":
    unittest.main()
