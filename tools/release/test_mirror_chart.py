"""Unit tests for tools/release/mirror_chart.py: a simulated registry pair stands in for skopeo, oras and cosign."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import math
import os
import pathlib
import signal
import stat
import subprocess
import sys
import tempfile
import types
import unittest
import unittest.mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import mirror_chart
from chart_release import ReleaseError

SOURCE = "ghcr.io/owner/charts/qdo"
DEST = "harbor.example.org/charts-private/qdo"
ENVIRON = {
    "SOURCE_REGISTRY_USER": "reader",
    "SOURCE_REGISTRY_TOKEN": "source-secret",
    "DEST_REGISTRY_USER": "robot$copy",
    "DEST_REGISTRY_TOKEN": "dest-secret",
}


def digest_of(raw: bytes) -> str:
    """Return the manifest digest of raw."""
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def chart_manifest(version: str = "0.2.0") -> bytes:
    """Return a chart manifest that names version."""
    return json.dumps({"schemaVersion": 2, "annotations": {mirror_chart.VERSION_KEY: version}}).encode()


CHART = chart_manifest()
DIGEST = digest_of(CHART)
SIGNATURE_TAG = DIGEST.replace(":", "-")
SIGNATURES = json.dumps({"manifests": [{"artifactType": mirror_chart.BUNDLE_TYPE + ".v0.3+json"}]}).encode()


class FakeTools:
    """Answers skopeo, oras and cosign calls from two in-memory repositories."""

    def __init__(self) -> None:
        """Start with a signed chart in the source and an empty target."""
        self.store = {
            f"{SOURCE}@{DIGEST}": CHART,
            f"{SOURCE}:{SIGNATURE_TAG}": SIGNATURES,
            f"{SOURCE}@{digest_of(SIGNATURES)}": SIGNATURES,
        }
        self.calls: list[list[str]] = []
        self.environments: list[dict[str, str]] = []
        self.timeouts: list[float | None] = []
        self.source_signed, self.copy_signature_valid = True, True
        self.anonymous_error: str | None = "unauthorized: access refused"
        self.absent_error = "unknown: artifact charts-private/qdo:0.2.0 not found"
        self.corrupt: str | None = None
        self.copy_fails: str | None = None

    def run(
        self, command: list[str], *, env: dict[str, str], timeout: float | None = None, **_: object
    ) -> subprocess.CompletedProcess[bytes]:
        """Stand in for subprocess.run."""
        self.calls.append(command)
        self.environments.append(env)
        self.timeouts.append(timeout)
        handler = {"inspect": self._inspect, "cp": self._copy, "verify": self._verify}[command[1]]
        code, out, err = handler(command)
        return subprocess.CompletedProcess(command, code, out, err.encode())

    def writes(self) -> list[list[str]]:
        """Return the copy calls."""
        return [call for call in self.calls if call[1] == "cp"]

    def _inspect(self, command: list[str]) -> tuple[int, bytes, str]:
        """Answer skopeo inspect --raw."""
        if "--no-creds" in command and self.anonymous_error is not None:
            return 1, b"", self.anonymous_error
        raw = self.store.get(command[-1].removeprefix("docker://"))
        return (0, raw, "") if raw is not None else (1, b"", self.absent_error)

    def _copy(self, command: list[str]) -> tuple[int, bytes, str]:
        """Answer oras cp."""
        source, target = command[-2:]
        repository, _, tag = target.rpartition(":")
        if self.copy_fails == tag:
            return 1, b"", "denied: no push right"
        raw = b"{}" if self.corrupt == tag else self.store[source]
        self.store[target] = raw
        self.store[f"{repository}@{digest_of(raw)}"] = raw
        return 0, b"", ""

    def _verify(self, command: list[str]) -> tuple[int, bytes, str]:
        """Answer cosign verify: the copy counts as signed once its signature list is there."""
        if command[-1].startswith(SOURCE):
            good = self.source_signed
        else:
            repository = command[-1].partition("@")[0]
            good = self.copy_signature_valid and f"{repository}:{SIGNATURE_TAG}" in self.store
        return (0, b"[]", "") if good else (1, b"", "no signatures found")


class MirrorCase(unittest.TestCase):
    """Runs one Mirror against FakeTools and a stubbed Harbor project answer."""

    def setUp(self) -> None:
        """Patch the process and HTTP boundaries."""
        self.tools = FakeTools()
        self.statuses = [401]
        self.refusal = b'{"errors":[{"code":"UNAUTHORIZED","message":"unauthorized"}]}'
        self.urls: list[str] = []
        self.auth = pathlib.Path("/nonexistent/login/config.json")
        for place, name, stub in (
            (mirror_chart.subprocess, "run", self.tools.run),
            (mirror_chart, "_http", self._http),
        ):
            patcher = unittest.mock.patch.object(place, name, stub)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _http(self, _method: str, url: str, headers: dict[str, str], _timeout: float) -> tuple[int, dict, bytes]:
        """Answer the project request with the next planned status; the last one repeats."""
        self.urls.append(url)
        self.assertEqual(headers, {"Accept": "application/json", "X-Is-Resource-Name": "true"})
        return (self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]), {}, self.refusal

    def mirror(
        self, *, key: pathlib.Path = pathlib.Path("cosign.pub"), loopback: bool = False, **changes: str
    ) -> mirror_chart.Mirror:
        """Return a Mirror of the default references with changes applied."""
        values = {"source": SOURCE, "dest": DEST, "digest": DIGEST} | changes
        return mirror_chart.Mirror(**values, key=key, auth=self.auth, loopback=loopback)

    def assert_refused(self, message: str, *, writes: int = 0, apply: bool = True) -> None:
        """Assert that the run fails with message after exactly this many copies."""
        with self.assertRaisesRegex(ReleaseError, message):
            self.mirror().run(apply)
        self.assertEqual(len(self.tools.writes()), writes)


class TestCopy(MirrorCase):
    """The normal path."""

    def test_dry_run_checks_and_writes_nothing(self) -> None:
        """The dry form reads both sides only."""
        self.assertIn("DRY RUN, nothing written", self.mirror().run(False))
        self.assertEqual(self.tools.writes(), [])
        self.assertEqual(self.urls, ["https://harbor.example.org/api/v2.0/projects/charts-private"])

    def test_apply_copies_chart_then_signature_by_digest(self) -> None:
        """Both copies name a digest as their source and keep it."""
        self.assertIn(f"verified: {DEST}:0.2.0@{DIGEST} (2 of 2 parts copied now)", self.mirror().run(True))
        self.assertEqual(
            [call[-2:] for call in self.tools.writes()],
            [
                [f"{SOURCE}@{DIGEST}", f"{DEST}:0.2.0"],
                [f"{SOURCE}@{digest_of(SIGNATURES)}", f"{DEST}:{SIGNATURE_TAG}"],
            ],
        )
        for call in self.tools.writes():
            self.assertEqual(call[:2], ["oras", "cp"])
            self.assertEqual(call[call.index("--to-distribution-spec") + 1], "v1.1-referrers-api")
            for side in ("--from-registry-config", "--to-registry-config"):
                self.assertEqual(call[call.index(side) + 1], str(self.auth))

    def test_default_mirror_uses_no_plain_http(self) -> None:
        """Without loopback, as main builds it, no call and no request leaves TLS."""
        insecure = {"--allow-http-registry", "--tls-verify=false", "--to-plain-http", "--to-insecure"}
        mirror_chart.Mirror(SOURCE, DEST, DIGEST, pathlib.Path("cosign.pub"), self.auth).run(True)
        self.assertTrue(insecure.isdisjoint({item for call in self.tools.calls for item in call}))
        self.assertTrue(self.urls and all(url.startswith("https://") for url in self.urls))

    def test_build_metadata_becomes_a_valid_tag(self) -> None:
        """A tag cannot hold +, so 1.0.0+b1 is copied as 1.0.0_b1, as Helm does."""
        self.tools.store[f"{SOURCE}@{DIGEST}"] = chart_manifest("1.0.0+b1")
        self.assertIn(f"{DEST}:1.0.0_b1@{DIGEST}", self.mirror().run(False))

    def test_second_apply_repairs_a_missing_signature(self) -> None:
        """A run that stopped after the chart can be run again."""
        self.tools.copy_fails = SIGNATURE_TAG
        self.assert_refused("copy of .* failed", writes=2)
        self.tools.copy_fails = None
        self.tools.calls.clear()
        self.assertIn("1 of 2 parts missing", self.mirror().run(False))
        self.assertIn("1 of 2 parts copied now", self.mirror().run(True))
        self.assertEqual([call[-1] for call in self.tools.writes()], [f"{DEST}:{SIGNATURE_TAG}"])

    def test_complete_copy_is_checked_again_without_a_write(self) -> None:
        """A third run writes nothing and still verifies the copy."""
        self.mirror().run(True)
        self.tools.calls.clear()
        self.assertIn("0 of 2 parts copied now", self.mirror().run(True))
        self.assertEqual(self.tools.writes(), [])
        self.assertEqual([call[-1] for call in self.tools.calls if call[1] == "verify"][-1], f"{DEST}@{DIGEST}")

    def test_credentials_stay_out_of_arguments_and_tool_environment(self) -> None:
        """No tool sees a token, or a variable that would change what a check reads."""
        allowed = {
            "PATH",
            "HOME",
            "TMPDIR",
            "SSL_CERT_FILE",
            "SSL_CERT_DIR",
            "HTTPS_PROXY",
            "HTTP_PROXY",
            "NO_PROXY",
            "DOCKER_CONFIG",
        }
        forbidden = (
            "COSIGN_REPOSITORY",
            "REGISTRY_AUTH_FILE",
            "SOURCE_REGISTRY_USER",
            "SOURCE_REGISTRY_TOKEN",
            "DEST_REGISTRY_USER",
            "DEST_REGISTRY_TOKEN",
        )
        extra = {
            "COSIGN_REPOSITORY": SOURCE,
            "REGISTRY_AUTH_FILE": "/other",
            "UNLISTED_VARIABLE": "ignored",
            "https_proxy": "http://proxy",
        }
        with unittest.mock.patch.dict(os.environ, ENVIRON | extra):
            self.mirror().run(True)
        self.assertEqual(set(mirror_chart.PASSED), allowed - {"DOCKER_CONFIG"})
        self.assertTrue(self.tools.environments)
        for call, environ in zip(self.tools.calls, self.tools.environments, strict=True):
            self.assertNotRegex(" ".join(call), "secret")
            upper = {name.upper() for name in environ}
            self.assertLessEqual(upper, allowed)
            for name in forbidden:
                self.assertNotIn(name, upper)
            self.assertEqual(environ["https_proxy"], "http://proxy")
            self.assertEqual(environ["DOCKER_CONFIG"], str(self.auth.parent))

    def test_verify_pins_key_and_tlog_and_keeps_tls_when_loopback_is_off(self) -> None:
        """Every verify call pins --key and --insecure-ignore-tlog, and loopback=False disables no TLS check."""
        key = pathlib.Path("/etc/keys/release-cosign.pub")
        insecure = {"--allow-http-registry", "--tls-verify=false", "--to-plain-http", "--to-insecure"}
        for dest in (DEST, "127.0.0.1:15055/charts-private/qdo"):
            with self.subTest(dest=dest):
                self.tools = FakeTools()
                with unittest.mock.patch.object(mirror_chart.subprocess, "run", self.tools.run):
                    self.mirror(key=key, dest=dest).run(True)
                verifies = [call for call in self.tools.calls if call[:2] == ["cosign", "verify"]]
                self.assertEqual([call[-1] for call in verifies], [f"{SOURCE}@{DIGEST}", f"{dest}@{DIGEST}"])
                for call in verifies:
                    index = call.index("--key")
                    self.assertEqual(call[index + 1], str(key))
                    self.assertIn("--insecure-ignore-tlog", call)
                for call in self.tools.calls:
                    self.assertTrue(insecure.isdisjoint(call))
        self.tools = FakeTools()
        loopback_dest = "127.0.0.1:15055/charts-private/qdo"
        with unittest.mock.patch.object(mirror_chart.subprocess, "run", self.tools.run):
            self.mirror(key=key, dest=loopback_dest, loopback=True).run(True)
        for call in (item for item in self.tools.calls if item[:2] == ["cosign", "verify"]):
            self.assertEqual(call[call.index("--key") + 1], str(key))
            self.assertLessEqual({"--insecure-ignore-tlog", "--allow-http-registry"}, set(call))
        source_inspects = [item for item in self.tools.calls if item[1] == "inspect" and SOURCE in item[-1]]
        for call in source_inspects:
            self.assertNotIn("--tls-verify=false", call)

    def test_every_tool_call_has_a_finite_positive_timeout(self) -> None:
        """Every skopeo, oras and cosign call runs with a finite positive timeout."""
        self.mirror().run(True)
        self.assertEqual(len(self.tools.timeouts), len(self.tools.calls))
        self.assertGreaterEqual(len(self.tools.timeouts), 7)
        for timeout in self.tools.timeouts:
            if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
                self.fail(f"expected numeric timeout, got {timeout!r}")
            self.assertTrue(math.isfinite(timeout))
            self.assertGreater(timeout, 0)

    def test_real_registry_refusal_wordings_count_as_anonymous_refusal(self) -> None:
        """Each registry's real auth refusal wording satisfies the post-copy anonymous check."""
        wordings = (
            "reading manifest 0.2.0 in 127.0.0.1:15055/p/qdo: authentication required",
            (
                f"reading manifest {DIGEST} in harbor.example.org/p/qdo: unauthorized: "
                "unauthorized to access repository: p/qdo, action: pull: "
                "unauthorized to access repository: p/qdo, action: pull"
            ),
            "requesting bearer token: invalid status code from registry 401 (Unauthorized)",
            "reading manifest 0.2.0 in ghcr.io/o/n: denied: requested access to the resource is denied",
        )
        for text in wordings:
            with self.subTest(text=text):
                self.tools = FakeTools()
                self.tools.anonymous_error = text
                with unittest.mock.patch.object(mirror_chart.subprocess, "run", self.tools.run):
                    self.assertIn("verified:", self.mirror().run(True))


class TestRefusals(MirrorCase):
    """Every check stops the run."""

    def test_unsigned_source(self) -> None:
        """An unsigned chart is not copied."""
        self.tools.source_signed = False
        self.assert_refused("no valid signature on ghcr.io")

    def test_signature_list_without_a_signature(self) -> None:
        """A list of other artifacts is not a signature."""
        for raw in (b'{"manifests": []}', b'{"manifests": [{"artifactType": "text/plain"}]}', b"{}"):
            with self.subTest(raw=raw):
                self.tools.store[f"{SOURCE}:{SIGNATURE_TAG}"] = raw
                self.assert_refused("holds no signature")

    def test_chart_without_a_semantic_version(self) -> None:
        """The target tag comes from the chart manifest only."""
        for raw in (chart_manifest("latest"), b"{}"):
            with self.subTest(raw=raw):
                self.tools.store[f"{SOURCE}@{DIGEST}"] = raw
                self.assert_refused("no semantic version")

    def test_public_or_unclear_project(self) -> None:
        """Only a refusal without a login counts as private."""
        for status in (200, 302, 404, 500):
            with self.subTest(status=status):
                self.statuses = [status]
                self.assert_refused(f"not private: HTTP {status}")

    def test_refusal_that_is_not_from_harbor(self) -> None:
        """A proxy in front of a public project may answer 401 or 403 too."""
        for body in (b"{}", b'{"errors": [{"code": "NOT_FOUND"}]}', b"<html>"):
            with self.subTest(body=body):
                self.refusal = body
                self.assert_refused("does not come from Harbor|Harbor answer")

    def test_target_tag_with_other_content(self) -> None:
        """Neither a published version nor its signature list is replaced, and the dry form says so."""
        for tag in ("0.2.0", SIGNATURE_TAG):
            for apply in (False, True):
                with self.subTest(tag=tag, apply=apply):
                    self.tools.store[f"{DEST}:{tag}"] = b'{"other": 1}'
                    self.assert_refused("published content never changes", apply=apply)
            del self.tools.store[f"{DEST}:{tag}"]

    def test_unreadable_target(self) -> None:
        """Neither a refused login nor an unknown error counts as an absent tag."""
        for text in (
            "unauthorized: project p not found: project p not found",
            "unauthorized: manifest unknown",
            "reading manifest 0.2.0 in 127.0.0.1:15055/p/qdo: authentication required",
            "requesting bearer token: invalid status code from registry 401 (Unauthorized)",
            "reading manifest 0.2.0 in ghcr.io/o/n: denied: requested access to the resource is denied",
            "StatusCode: 404, 404 page not found",
            "connection reset",
        ):
            with self.subTest(text=text):
                self.tools.absent_error = text
                self.assert_refused("cannot read harbor.example.org", apply=False)

    def test_absent_target_in_the_words_of_each_registry(self) -> None:
        """Harbor and the plain registry name an absent tag in different words, even for tricky project names."""
        for dest, text in (
            (DEST, "unknown: repository p/qdo not found"),
            (DEST, "manifest unknown"),
            (DEST, "repository name not known to registry"),
            (
                "harbor.example.org/unauthorized-mirror/x-denied",
                (
                    "reading manifest 0.2.0 in harbor.example.org/unauthorized-mirror/x-denied: "
                    "unknown: artifact unauthorized-mirror/x-denied:0.2.0 not found"
                ),
            ),
            (
                "harbor.example.org/unauthorized/denied",
                (
                    "reading manifest 0.2.0 in harbor.example.org/unauthorized/denied: "
                    "unknown: artifact unauthorized/denied:0.2.0 not found"
                ),
            ),
        ):
            with self.subTest(dest=dest, text=text):
                self.tools.absent_error = text
                self.assertIn("2 of 2 parts missing", self.mirror(dest=dest).run(False))

    def test_changed_content_after_the_copy(self) -> None:
        """The digest is read back for the chart and for the signature list."""
        for tag, writes in (("0.2.0", 1), (SIGNATURE_TAG, 2)):
            with self.subTest(tag=tag):
                self.tools.calls.clear()
                for name in ("0.2.0", SIGNATURE_TAG):
                    self.tools.store.pop(f"{DEST}:{name}", None)
                self.tools.corrupt = tag
                self.assert_refused("reads back as", writes=writes)

    def test_invalid_signature_on_the_copy(self) -> None:
        """The copy is verified by itself."""
        self.tools.copy_signature_valid = False
        self.assert_refused("no valid signature on harbor.example.org", writes=2)

    def test_project_made_public_during_the_copy(self) -> None:
        """Privacy is checked again after the copy."""
        self.statuses = [401, 200]
        self.assert_refused("not private: HTTP 200", writes=2)

    def test_copy_readable_without_a_login(self) -> None:
        """An anonymous read of the copy fails the run."""
        self.tools.anonymous_error = None
        self.assert_refused("readable without a login", writes=2)

    def test_anonymous_error_that_is_no_refusal(self) -> None:
        """Transport errors and echoed reference names are no proof of privacy."""
        cases = (
            (DEST, "connection reset"),
            (
                "unauthorized-mirror.example.org/charts-private/qdo",
                (
                    "pinging container registry unauthorized-mirror.example.org: "
                    'Get "https://unauthorized-mirror.example.org/v2/": '
                    "dial tcp 127.0.0.1:1: connect: connection refused"
                ),
            ),
            (DEST, 'Get "https://harbor.example.org/v2/": dial tcp 127.0.0.1:1: connect: permission denied'),
            (
                "harbor.example.org/unauthorized-mirror/x-denied",
                (
                    f"reading manifest {DIGEST} in harbor.example.org/unauthorized-mirror/x-denied: "
                    "dial tcp 127.0.0.1:1: connect: connection refused"
                ),
            ),
            (
                "harbor.example.org/denied/denied",
                (
                    f"reading manifest {DIGEST} in harbor.example.org/denied/denied: "
                    "dial tcp 127.0.0.1:1: connect: connection refused"
                ),
            ),
            (
                "harbor.example.org/unauthorized/denied",
                (
                    f"reading manifest {DIGEST} in harbor.example.org/unauthorized/denied: "
                    "dial tcp 127.0.0.1:1: connect: permission denied"
                ),
            ),
        )
        for dest, text in cases:
            with self.subTest(dest=dest, text=text):
                self.tools = FakeTools()
                self.tools.anonymous_error = text
                with (
                    unittest.mock.patch.object(mirror_chart.subprocess, "run", self.tools.run),
                    self.assertRaisesRegex(ReleaseError, "no clear refusal"),
                ):
                    self.mirror(dest=dest).run(True)
                self.assertEqual(len(self.tools.writes()), 2)

    def test_malformed_references(self) -> None:
        """Tags, digests and short names are refused."""
        for changes in (
            {"digest": "sha256:abc"},
            {"digest": DIGEST + "0"},
            {"dest": DEST + ":0.2.0"},
            {"dest": "harbor.example.org/qdo"},
            {"dest": "harbor/charts-private/qdo"},
            {"source": f"{SOURCE}@{DIGEST}"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ReleaseError):
                self.mirror(**changes)

    def test_missing_tool(self) -> None:
        """A tool that does not start or times out is an error."""
        for failure in (FileNotFoundError("cosign"), subprocess.TimeoutExpired(cmd="cosign", timeout=180.0)):
            with (
                self.subTest(failure=failure),
                unittest.mock.patch.object(mirror_chart.subprocess, "run", side_effect=failure),
                self.assertRaisesRegex(ReleaseError, "cosign did not run"),
            ):
                self.mirror().run(False)


class TestLogin(unittest.TestCase):
    """The temporary login file and the command line."""

    def test_auth_file_is_private_and_keeps_the_hosts_apart(self) -> None:
        """Each registry gets its own login only."""
        with tempfile.TemporaryDirectory() as folder:
            path = mirror_chart.write_auth(pathlib.Path(folder), SOURCE, DEST, ENVIRON)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            auths = json.loads(path.read_text(encoding="utf-8"))["auths"]
        decoded = {host: base64.b64decode(entry["auth"]).decode() for host, entry in auths.items()}
        self.assertEqual(decoded, {"ghcr.io": "reader:source-secret", "harbor.example.org": "robot$copy:dest-secret"})

    def test_missing_credentials_are_named_and_same_registry_is_refused(self) -> None:
        """The error names the variables."""
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ReleaseError, "set DEST_REGISTRY_TOKEN$"):
                mirror_chart.write_auth(pathlib.Path(folder), SOURCE, DEST, ENVIRON | {"DEST_REGISTRY_TOKEN": ""})
            with self.assertRaisesRegex(ReleaseError, "same registry"):
                mirror_chart.write_auth(pathlib.Path(folder), SOURCE, SOURCE, ENVIRON)

    def test_login_file_is_removed_on_success_error_and_sigterm(self) -> None:
        """No login file stays behind after success, error, SIGTERM or SIGHUP."""
        signals = [signal.SIGTERM]
        if hasattr(signal, "SIGHUP"):
            signals.append(signal.SIGHUP)
        for sig in signals:
            self.addCleanup(signal.signal, sig, signal.getsignal(sig))
            signal.signal(sig, lambda *_: None)
        seen: list[pathlib.Path] = []
        actions: list[BaseException | signal.Signals | None] = [None, ReleaseError("stop"), *signals]

        def record(mirror: mirror_chart.Mirror, _apply: bool) -> str:
            """Record the temporary login path and trigger the planned exit."""
            self.assertTrue(mirror.auth.is_file())
            action = actions[len(seen)]
            seen.append(mirror.auth)
            if isinstance(action, BaseException):
                raise action
            if isinstance(action, signal.Signals):
                signal.raise_signal(action)
            return "done"

        base = ["--source", SOURCE, "--dest", DEST, "--digest", DIGEST]
        with (
            unittest.mock.patch.dict(os.environ, ENVIRON),
            unittest.mock.patch.object(mirror_chart.Mirror, "run", record),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual([mirror_chart.main(base), mirror_chart.main(base)], [0, 1])
            for sig in signals:
                with self.subTest(sig=sig):
                    with self.assertRaises(SystemExit) as stop:
                        mirror_chart.main(base)
                    self.assertEqual(stop.exception.code, 128 + int(sig))
        self.assertEqual([path.parent.exists() for path in seen], [False] * len(actions))

    def test_command_line_runs_without_sighup_attribute(self) -> None:
        """Platforms without SIGHUP, such as Windows, still run and handle SIGTERM."""
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        signal.signal(signal.SIGTERM, lambda *_: None)
        without_sighup = types.SimpleNamespace(SIGTERM=signal.SIGTERM, signal=signal.signal)
        seen: list[pathlib.Path] = []

        def record(mirror: mirror_chart.Mirror, _apply: bool) -> str:
            """Check the login file and raise SIGTERM on the second run."""
            self.assertTrue(mirror.auth.is_file())
            seen.append(mirror.auth)
            if len(seen) == 2:
                signal.raise_signal(signal.SIGTERM)
            return "done"

        base = ["--source", SOURCE, "--dest", DEST, "--digest", DIGEST]
        with (
            unittest.mock.patch.dict(os.environ, ENVIRON),
            unittest.mock.patch.object(mirror_chart, "signal", without_sighup),
            unittest.mock.patch.object(mirror_chart.Mirror, "run", record),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(mirror_chart.main(base), 0)
            with self.assertRaises(SystemExit) as stop:
                mirror_chart.main(base)
        self.assertEqual(stop.exception.code, 143)
        self.assertEqual([path.parent.exists() for path in seen], [False, False])

    def test_command_line_writes_only_with_apply(self) -> None:
        """The dry form is the default and an error gives exit code 1."""
        for name in ("SIGTERM", "SIGHUP"):
            sig = getattr(signal, name, None)
            if sig is not None:
                self.addCleanup(signal.signal, sig, signal.getsignal(sig))
        base = ["--source", SOURCE, "--dest", DEST, "--digest", DIGEST]
        for extra, apply in (([], False), (["--apply"], True)):
            with (
                self.subTest(extra=extra),
                unittest.mock.patch.dict(os.environ, ENVIRON),
                unittest.mock.patch.object(mirror_chart.Mirror, "run", return_value="done") as run,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(mirror_chart.main([*base, *extra]), 0)
                run.assert_called_once_with(apply)
        with unittest.mock.patch.dict(os.environ, clear=True), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(mirror_chart.main(base), 1)
        self.assertIn("set SOURCE_REGISTRY_USER", err.getvalue())


if __name__ == "__main__":
    unittest.main()
