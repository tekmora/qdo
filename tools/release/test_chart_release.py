"""Unit tests for tools/release/chart_release.py and release workflow contracts."""

from __future__ import annotations

import base64
import hashlib
import http.server
import io
import json
import pathlib
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import threading
import unittest
import unittest.mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from typing import ClassVar, Self

import chart_release

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
VALID_DIGEST = "sha256:" + ("a1" * 32)


def write_chart_yaml(directory: pathlib.Path, version: str = "0.2.0", name: str = "qdo") -> pathlib.Path:
    """Write a minimal Chart.yaml in directory and return its path."""
    path = directory / "Chart.yaml"
    path.write_text(
        f'apiVersion: v2\nname: {name}\nversion: {version}\nappVersion: "0.1.0"\n',
        encoding="utf-8",
    )
    return path


def build_chart_tgz(
    tgz_path: pathlib.Path,
    *,
    chart_name: str = "qdo",
    include_license: bool = True,
    license_bytes: bytes = b"EUPL-1.2 licence text\n",
    extra_member: tarfile.TarInfo | None = None,
    extra_data: bytes = b"",
    values: dict[str, str] | None = None,
) -> pathlib.Path:
    """Build a synthetic packaged Helm chart .tgz for unit tests."""
    with tarfile.open(tgz_path, "w:gz") as archive:
        chart_bytes = f"apiVersion: v2\nname: {chart_name}\nversion: 0.2.0\n".encode()
        info = tarfile.TarInfo(f"{chart_name}/Chart.yaml")
        info.size = len(chart_bytes)
        archive.addfile(info, io.BytesIO(chart_bytes))
        for file_name, text in (values or {}).items():
            entry = tarfile.TarInfo(f"{chart_name}/{file_name}")
            entry.size = len(text.encode())
            archive.addfile(entry, io.BytesIO(text.encode()))
        if include_license:
            lic = tarfile.TarInfo(f"{chart_name}/LICENSE")
            lic.size = len(license_bytes)
            archive.addfile(lic, io.BytesIO(license_bytes))
        if extra_member is not None:
            archive.addfile(extra_member, io.BytesIO(extra_data) if extra_data else None)
    return tgz_path


LANE_VALUES = {"values.yaml": "enabled: true\n", "values-b580.yaml": "instance: qdo-b580\n"}


def workflow_steps(job: str) -> tuple[str, dict[str, str]]:
    """Split one job of release.yml into its head and its steps by name, in file order."""
    text = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    jobs = re.split(r"^  ([a-z]+):\n", text.partition("\njobs:\n")[2], flags=re.MULTILINE)
    body = dict(zip(jobs[1::2], jobs[2::2], strict=True))[job]
    head, *steps = re.split(r"^      - name: (.+)\n", body, flags=re.MULTILINE)
    return head, dict(zip(steps[::2], steps[1::2], strict=True))


def secret_expressions(text: str) -> set[str]:
    """Return every workflow expression in text that names the secrets context, which ignores case."""
    # A quoted string is skipped as a whole: it may hold the closing braces.
    expressions = re.findall(r"\$\{\{(?:'[^']*'|[^'])*?\}\}", text)
    return {found for found in expressions if "secrets" in found.lower()}


def run_step(step: str, env: dict[str, str], stub_folder: pathlib.Path, job: str = "publish") -> int:
    """Run the shell block of one step with the given environment; commands in stub_folder come first."""
    script = workflow_steps(job)[1][step].partition("        run: |\n")[2]
    path = f"{stub_folder}:/usr/bin:/bin"
    done = subprocess.run(
        ["bash", "-c", textwrap.dedent(script)], env={"PATH": path, **env}, capture_output=True, timeout=10, check=False
    )
    return done.returncode


def write_spdx_sbom(sbom_path: pathlib.Path, file_names: list[str]) -> pathlib.Path:
    """Write a minimal SPDX JSON SBOM listing file_names."""
    doc = {
        "spdxVersion": "SPDX-2.3",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": "qdo",
        "files": [{"SPDXID": f"SPDXRef-File-{i}", "fileName": name} for i, name in enumerate(file_names)],
    }
    sbom_path.write_text(json.dumps(doc), encoding="utf-8")
    return sbom_path


class _LoopbackServer:
    """Context manager running an ephemeral ThreadingHTTPServer on 127.0.0.1."""

    def __init__(self, handler_cls: type[http.server.BaseHTTPRequestHandler]) -> None:
        """Initialize the server with handler_cls."""
        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> Self:
        """Start serving in a daemon thread."""
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        """Shut down and close the listening socket."""
        self._server.shutdown()
        self._server.server_close()


class _ReleasesHandler(http.server.BaseHTTPRequestHandler):
    """Recording GitHub Releases REST server."""

    events: ClassVar[list[tuple[str, str, object]]] = []
    existing = False
    fail_upload = False
    upload_base = ""

    def log_message(self, *_args: object) -> None:
        """Silence HTTP test logging."""

    def _send_json(self, code: int, obj: object) -> None:
        """Serialize obj as JSON response."""
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> bytes:
        """Read the request body."""
        return self.rfile.read(int(self.headers.get("Content-Length", "0")))

    def do_GET(self) -> None:
        """Answer the lookup of a release by tag."""
        self.events.append(("GET", self.path, None))
        if self.existing:
            self._send_json(200, {"id": 9, "tag_name": "v0.2.0", "draft": False})
        else:
            self._send_json(404, {"message": "Not Found"})

    def do_POST(self) -> None:
        """Handle draft creation and asset uploads."""
        raw = self._body()
        if self.path == "/repos/tekmora/qdo/releases":
            payload = json.loads(raw)
            self.events.append(("POST", self.path, payload))
            host = f"http://127.0.0.1:{self.server.server_address[1]}"
            upload_url = f"{self.upload_base or host}/uploads/releases/42/assets{{?name,label}}"
            self._send_json(201, {"id": 42, "draft": payload["draft"], "upload_url": upload_url})
            return
        self.events.append(("UPLOAD", self.path, len(raw)))
        if self.fail_upload:
            self._send_json(500, {"message": "upload failed"})
        else:
            self._send_json(201, {"state": "uploaded", "size": len(raw)})

    def do_PATCH(self) -> None:
        """Handle final draft=false publication."""
        payload = json.loads(self._body())
        self.events.append(("PATCH", self.path, payload))
        self._send_json(200, {"id": 42, "draft": payload["draft"]})


class TagAndMetadataTests(unittest.TestCase):
    """Positive, negative, and boundary tests for Chart.yaml and tag checks."""

    def test_check_tag_matches_exact_version_and_prerelease(self) -> None:
        """Accept tags equal to v + Chart.yaml version, including prereleases."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            chart_path = write_chart_yaml(root, version='"0.2.0" # inline comment')
            self.assertEqual(chart_release.check_tag(chart_path, "v0.2.0"), "0.2.0")
            rc_chart = write_chart_yaml(root, version="0.2.0-rc.1")
            self.assertEqual(chart_release.check_tag(rc_chart, "v0.2.0-rc.1"), "0.2.0-rc.1")

    def test_planted_check_tag_rejects_mismatch_with_both_values(self) -> None:
        """Planted negative: fail on tag mismatch and name both tag and Chart.yaml version."""
        with tempfile.TemporaryDirectory() as tmp:
            chart_path = write_chart_yaml(pathlib.Path(tmp), version="0.2.0")
            with self.assertRaises(chart_release.ReleaseError) as ctx:
                chart_release.check_tag(chart_path, "v0.2.1")
            self.assertIn("v0.2.1", str(ctx.exception))
            self.assertIn("0.2.0", str(ctx.exception))

    def test_check_tag_boundary_missing_v_prefix_or_invalid_semver(self) -> None:
        """Reject bare version tags without 'v' prefix and malformed Chart.yaml versions."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            chart_path = write_chart_yaml(root, version="0.2.0")
            with self.assertRaises(chart_release.ReleaseError):
                chart_release.check_tag(chart_path, "0.2.0")
            with self.assertRaises(chart_release.ReleaseError):
                chart_release.check_tag(chart_path, "")
            bad_chart = write_chart_yaml(root, version="not-semver")
            with self.assertRaises(chart_release.ReleaseError):
                chart_release.read_chart_metadata(bad_chart)


class PackageAndSbomTests(unittest.TestCase):
    """Positive, negative, and boundary tests for archive and SPDX SBOM checks."""

    def test_verify_package_extracts_and_writes_github_env(self) -> None:
        """Unpack a valid chart .tgz containing LICENSE and record env variables."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            chart_path = write_chart_yaml(root)
            dist = root / "dist"
            dist.mkdir()
            build_chart_tgz(dist / "qdo-0.2.0.tgz")
            unpack = root / "unpacked"
            gh_env = root / "github.env"
            tgz, sbom = chart_release.verify_package(chart_path, dist, unpack, gh_env)
            self.assertEqual(tgz, dist / "qdo-0.2.0.tgz")
            self.assertEqual(sbom, dist / "qdo-0.2.0.spdx.json")
            self.assertTrue((unpack / "qdo" / "LICENSE").is_file())
            self.assertIn("CHART_VERSION=0.2.0\n", gh_env.read_text(encoding="utf-8"))

    def test_planted_verify_package_fails_when_license_missing_or_empty(self) -> None:
        """Planted negative: fail when the packaged .tgz lacks qdo/LICENSE or it is empty."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            chart_path = write_chart_yaml(root)
            dist = root / "dist"
            dist.mkdir()
            build_chart_tgz(dist / "qdo-0.2.0.tgz", include_license=False)
            with self.assertRaises(chart_release.ReleaseError) as ctx:
                chart_release.verify_package(chart_path, dist, root / "u1")
            self.assertIn("LICENSE", str(ctx.exception))
            build_chart_tgz(dist / "qdo-0.2.0.tgz", include_license=True, license_bytes=b"")
            with self.assertRaises(chart_release.ReleaseError):
                chart_release.verify_package(chart_path, dist, root / "u2")

    def test_verify_package_rejects_traversal_and_symlinks(self) -> None:
        """Boundary: reject tar path traversal and symlink entries before extraction."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            chart_path = write_chart_yaml(root)
            dist = root / "dist"
            dist.mkdir()
            escape = tarfile.TarInfo("../escape.txt")
            escape.size = 4
            build_chart_tgz(dist / "qdo-0.2.0.tgz", extra_member=escape, extra_data=b"nope")
            with self.assertRaises(chart_release.ReleaseError):
                chart_release.verify_package(chart_path, dist, root / "u1")
            sym = tarfile.TarInfo("qdo/link")
            sym.type = tarfile.SYMTYPE
            sym.linkname = "/etc/passwd"
            build_chart_tgz(dist / "qdo-0.2.0.tgz", extra_member=sym)
            with self.assertRaises(chart_release.ReleaseError):
                chart_release.verify_package(chart_path, dist, root / "u2")

    def test_verify_sbom_accepts_valid_and_planted_rejects_empty_files(self) -> None:
        """Accept SPDX JSON listing chart files; planted negative fails when files is empty."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            valid = write_spdx_sbom(root / "ok.spdx.json", ["qdo/Chart.yaml", "qdo/LICENSE"])
            self.assertEqual(chart_release.verify_sbom(valid), 2)
            empty = write_spdx_sbom(root / "empty.spdx.json", [])
            with self.assertRaises(chart_release.ReleaseError):
                chart_release.verify_sbom(empty)
            no_lic = write_spdx_sbom(root / "nolic.spdx.json", ["qdo/Chart.yaml"])
            with self.assertRaises(chart_release.ReleaseError):
                chart_release.verify_sbom(no_lic)

    def test_resolve_artifact_checks_downloaded_bundle(self) -> None:
        """Validate downloaded .tgz and .spdx.json without rebuilding; fail on missing SBOM."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            chart_path = write_chart_yaml(root)
            art = root / "artifact"
            art.mkdir()
            tgz = build_chart_tgz(art / "qdo-0.2.0.tgz")
            with self.assertRaises(chart_release.ReleaseError):
                chart_release.resolve_artifact(chart_path, "v0.2.0", art)
            write_spdx_sbom(art / "qdo-0.2.0.spdx.json", ["qdo/Chart.yaml", "qdo/LICENSE"])
            gh_env = root / "gh.env"
            got_tgz, _, digest_hex = chart_release.resolve_artifact(chart_path, "v0.2.0", art, gh_env)
            self.assertEqual(got_tgz, tgz)
            self.assertEqual(digest_hex, hashlib.sha256(tgz.read_bytes()).hexdigest())


class RegistryAbsenceTests(unittest.TestCase):
    """Tests for OCI registry duplicate-version refusal and error classification."""

    def _run_registry_case(self, status: int, body: bytes, token_status: int = 200) -> str:
        """Start an OCI stub server configured with status/body and run check_registry_absent."""
        seen_scopes: list[str] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            """Minimal OCI v2 auth + manifest test server."""

            def log_message(self, *_args: object) -> None:
                """Silence HTTP test logging."""

            def do_GET(self) -> None:
                """Serve /token and /v2/.../manifests/... responses."""
                if self.path.startswith("/token"):
                    seen_scopes.append(self.path)
                    expected = "Basic " + base64.b64encode(b"actor:tok123").decode("ascii")
                    if self.headers.get("Authorization") != expected or token_status != 200:
                        self.send_response(token_status if token_status != 200 else 401)
                        self.end_headers()
                        return
                    payload = json.dumps({"token": "bearer-xyz"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if self.headers.get("Authorization") != "Bearer bearer-xyz":
                    host = f"http://127.0.0.1:{self.server.server_address[1]}"
                    self.send_response(401)
                    self.send_header(
                        "Www-Authenticate",
                        f'Bearer realm="{host}/token",service="ghcr.io"',
                    )
                    self.end_headers()
                    return
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with _LoopbackServer(Handler) as srv:
            chart_release.check_registry_absent(
                srv.base_url,
                "tekmora/qdo-charts/qdo",
                "0.2.0",
                "actor",
                "tok123",
                allow_http_loopback=True,
            )
        return seen_scopes[0] if seen_scopes else ""

    def test_absent_manifest_and_brand_new_package_pass(self) -> None:
        """Accept OCI 404 MANIFEST_UNKNOWN and NAME_UNKNOWN after pull,push token exchange."""
        for code in ("MANIFEST_UNKNOWN", "NAME_UNKNOWN"):
            body = json.dumps({"errors": [{"code": code}]}).encode("utf-8")
            scope_path = self._run_registry_case(404, body)
            self.assertIn("pull%2Cpush", scope_path.replace(",", "%2C"))

    def test_planted_existing_version_is_refused(self) -> None:
        """Planted negative: refuse when the chart version already exists (HTTP 200)."""
        with self.assertRaises(chart_release.ReleaseError) as ctx:
            self._run_registry_case(200, b'{"schemaVersion":2}')
        self.assertIn("already exists", str(ctx.exception))

    def test_planted_other_registry_errors_and_html_404_fail(self) -> None:
        """Planted negative: distinguish OCI not-found from 401/403/500 and proxy HTML 404."""
        for status, body in (
            (403, b'{"errors":[{"code":"DENIED"}]}'),
            (500, b"internal server error"),
            (404, b"<html>gateway 404</html>"),
            (404, b'{"errors":[{"code":"DENIED"}]}'),
            (404, b'{"errors":[{"code":"MANIFEST_UNKNOWN"},{"code":"DENIED"}]}'),
            (404, b'{"errors":[]}'),
            (404, b"{}"),
        ):
            with self.subTest(status=status, body=body), self.assertRaises(chart_release.ReleaseError):
                self._run_registry_case(status, body)
        with self.assertRaises(chart_release.ReleaseError):
            self._run_registry_case(404, b'{"errors":[{"code":"MANIFEST_UNKNOWN"}]}', token_status=401)

    def test_planted_foreign_token_service_and_redirect_get_no_credentials(self) -> None:
        """Planted negative: never send credentials to another token host or follow a redirect."""
        seen: list[str] = []

        class Foreign(http.server.BaseHTTPRequestHandler):
            """Host that must receive nothing."""

            def log_message(self, *_args: object) -> None:
                """Silence HTTP test logging."""

            def do_GET(self) -> None:
                """Record the request."""
                seen.append(self.path)
                self.send_response(200)
                self.end_headers()

        with _LoopbackServer(Foreign) as foreign:

            class Registry(http.server.BaseHTTPRequestHandler):
                """Registry that points at the foreign host."""

                def log_message(self, *_args: object) -> None:
                    """Silence HTTP test logging."""

                def do_GET(self) -> None:
                    """Answer /redirect with a redirect and everything else with a foreign challenge."""
                    self.send_response(302 if self.path == "/redirect" else 401)
                    self.send_header("Location", f"{foreign.base_url}/stolen")
                    self.send_header("Www-Authenticate", f'Bearer realm="{foreign.base_url}/token",service="x"')
                    self.end_headers()

            with _LoopbackServer(Registry) as srv:
                with self.assertRaisesRegex(chart_release.ReleaseError, "unexpected token service"):
                    chart_release.check_registry_absent(
                        srv.base_url, "tekmora/qdo-charts/qdo", "0.2.0", "actor", "tok", allow_http_loopback=True
                    )
                status, _, _ = chart_release._http("GET", f"{srv.base_url}/redirect", {"Authorization": "x"}, 10)
                self.assertEqual(status, 302)
        self.assertEqual(seen, [])

    def test_rejects_plaintext_http_without_loopback_opt_in(self) -> None:
        """Boundary: reject non-HTTPS registry URLs in production mode."""
        with self.assertRaises(chart_release.ReleaseError):
            chart_release.check_registry_absent("http://ghcr.io", "tekmora/qdo-charts/qdo", "0.2.0", "actor", "tok")


class DigestAndPulledVerificationTests(unittest.TestCase):
    """Tests for helm push digest parsing and pulled-chart verification."""

    def test_parse_push_digest_positive_and_planted_empty_failure(self) -> None:
        """Extract sha256 digest from helm push log; planted negative fails when missing/empty."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            log_ok = root / "push.log"
            log_ok.write_text(
                f"Pushed: ghcr.io/tekmora/qdo-charts/qdo:0.2.0\nDigest: {VALID_DIGEST}\n",
                encoding="utf-8",
            )
            gh_env = root / "gh.env"
            self.assertEqual(chart_release.parse_push_digest(log_ok, gh_env), VALID_DIGEST)
            self.assertIn(f"CHART_DIGEST={VALID_DIGEST}\n", gh_env.read_text(encoding="utf-8"))
            for bad_text in ("Pushed: x\nDigest: \n", "Pushed: x\n", "Digest: sha256:1234\n"):
                bad = root / "bad.log"
                bad.write_text(bad_text, encoding="utf-8")
                with self.assertRaises(chart_release.ReleaseError):
                    chart_release.parse_push_digest(bad)

    def _make_fake_helm(self, root: pathlib.Path, mismatch_b580: bool = False) -> pathlib.Path:
        """Write an executable fake helm script that renders deterministic lane output."""
        script = root / "fake-helm"
        mismatch_snippet = "if 'b580' in args and '.tgz' in target: out += '\\ndrift: true'\n" if mismatch_b580 else ""
        script.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "args = ' '.join(sys.argv[1:])\n"
            "target = sys.argv[3]\n"
            "lane = 'b580' if 'values-b580.yaml' in args else 'default'\n"
            "out = f'kind: Deployment\\nlane: {lane}'\n"
            f"{mismatch_snippet}"
            "print(out)\n",
            encoding="utf-8",
        )
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
        return script

    def _pulled_case(self, root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
        """Write a checkout chart, the pushed archive and an empty pull folder."""
        chart_dir = root / "chart"
        chart_dir.mkdir()
        write_chart_yaml(chart_dir)
        for name, text in LANE_VALUES.items():
            (chart_dir / name).write_text(text, encoding="utf-8")
        pulled_dir = root / "pulled"
        pulled_dir.mkdir()
        return build_chart_tgz(root / "qdo-0.2.0.tgz", values=LANE_VALUES), pulled_dir, chart_dir

    def test_verify_pulled_matches_sha256_and_both_lanes(self) -> None:
        """Accept pulled digest archive matching pushed SHA-256 and both rendered lanes."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pushed, pulled_dir, chart_dir = self._pulled_case(root)
            pulled_file = pulled_dir / "qdo@sha256-a1.tgz"
            shutil.copy2(pushed, pulled_file)
            fake_helm = self._make_fake_helm(root)
            got = chart_release.verify_pulled(pushed, pulled_dir, chart_dir, helm_bin=str(fake_helm))
            self.assertEqual(got, pulled_file)

    def test_planted_verify_pulled_rejects_other_bytes_and_file_counts(self) -> None:
        """Planted negative: with a helm that never drifts, fail on no file, other bytes and an extra file."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pushed, pulled_dir, chart_dir = self._pulled_case(root)
            helm = str(self._make_fake_helm(root))
            with self.assertRaisesRegex(chart_release.ReleaseError, "found 0"):
                chart_release.verify_pulled(pushed, pulled_dir, chart_dir, helm_bin=helm)
            pulled_file = pulled_dir / "qdo@sha256-a1.tgz"
            build_chart_tgz(pulled_file, values=LANE_VALUES, license_bytes=b"other licence\n")
            with self.assertRaisesRegex(chart_release.ReleaseError, "SHA-256"):
                chart_release.verify_pulled(pushed, pulled_dir, chart_dir, helm_bin=helm)
            shutil.copy2(pushed, pulled_file)
            (pulled_dir / "extra.tgz").write_bytes(b"x")
            with self.assertRaisesRegex(chart_release.ReleaseError, "found 2"):
                chart_release.verify_pulled(pushed, pulled_dir, chart_dir, helm_bin=helm)

    def test_planted_verify_pulled_rejects_template_and_values_drift(self) -> None:
        """Planted negative: fail on a lane that renders differently and on changed or missing packaged values."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pushed, pulled_dir, chart_dir = self._pulled_case(root)
            pulled_file = pulled_dir / "qdo@sha256-a1.tgz"
            shutil.copy2(pushed, pulled_file)
            drifting = str(self._make_fake_helm(root, mismatch_b580=True))
            with self.assertRaisesRegex(chart_release.ReleaseError, "lane b580"):
                chart_release.verify_pulled(pushed, pulled_dir, chart_dir, helm_bin=drifting)
            helm = str(self._make_fake_helm(root))
            for name in LANE_VALUES:
                changed = {**LANE_VALUES, name: "enabled: false\n"}
                missing = {key: text for key, text in LANE_VALUES.items() if key != name}
                for values, message in ((changed, f"^{name} in the pulled chart differs"), (missing, f"lacks {name}$")):
                    build_chart_tgz(pushed, values=values)
                    shutil.copy2(pushed, pulled_file)
                    with self.subTest(message), self.assertRaisesRegex(chart_release.ReleaseError, message):
                        chart_release.verify_pulled(pushed, pulled_dir, chart_dir, helm_bin=helm)


class ForgeVisibilityAndReleaseTests(unittest.TestCase):
    """Tests for GitHub package visibility check and draft-first release publication."""

    def test_verify_visibility_private_passes_and_planted_public_fails(self) -> None:
        """Accept private package visibility (%2F encoded); planted negative rejects public/internal."""
        state = {"status": 200, "visibility": "private", "last_path": ""}

        class Handler(http.server.BaseHTTPRequestHandler):
            """Stub GitHub Packages REST endpoint."""

            def log_message(self, *_args: object) -> None:
                """Silence HTTP test logging."""

            def do_GET(self) -> None:
                """Return package metadata JSON."""
                state["last_path"] = self.path
                body = json.dumps({"name": "qdo-charts/qdo", "visibility": state["visibility"]}).encode()
                self.send_response(int(state["status"]))  # type: ignore[arg-type]
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with _LoopbackServer(Handler) as srv:
            chart_release.verify_package_visibility(
                srv.base_url, "tekmora", "qdo-charts/qdo", "tok", allow_http_loopback=True
            )
            self.assertEqual(state["last_path"], "/orgs/tekmora/packages/container/qdo-charts%2Fqdo")
            for bad_vis in ("public", "internal", ""):
                state["visibility"] = bad_vis
                with self.assertRaises(chart_release.ReleaseError):
                    chart_release.verify_package_visibility(
                        srv.base_url, "tekmora", "qdo-charts/qdo", "tok", allow_http_loopback=True
                    )
                with self.assertRaises(chart_release.ReleaseError):
                    chart_release.verify_package_visibility(
                        srv.base_url, "tekmora", "qdo-charts/qdo", "tok", allow_missing=True, allow_http_loopback=True
                    )
            state["visibility"] = "private"
            state["status"] = 403
            with self.assertRaises(chart_release.ReleaseError):
                chart_release.verify_package_visibility(
                    srv.base_url, "tekmora", "qdo-charts/qdo", "tok", allow_missing=True, allow_http_loopback=True
                )
            state["status"] = 404
            chart_release.verify_package_visibility(
                srv.base_url, "tekmora", "qdo-charts/qdo", "tok", allow_missing=True, allow_http_loopback=True
            )
            with self.assertRaises(chart_release.ReleaseError):
                chart_release.verify_package_visibility(
                    srv.base_url, "tekmora", "qdo-charts/qdo", "tok", allow_http_loopback=True
                )

    def _run_release_flow(
        self, *, existing: bool = False, fail_upload: bool = False, upload_base: str = ""
    ) -> list[tuple[str, str, object]]:
        """Run publish_github_release against a recording GitHub Releases server."""

        class Handler(_ReleasesHandler):
            """Releases server configured for this case."""

        Handler.events = []
        Handler.existing = existing
        Handler.fail_upload = fail_upload
        Handler.upload_base = upload_base
        with tempfile.TemporaryDirectory() as tmp, _LoopbackServer(Handler) as srv:
            root = pathlib.Path(tmp)
            tgz = build_chart_tgz(root / "qdo-0.2.0.tgz")
            sbom = write_spdx_sbom(root / "qdo-0.2.0.spdx.json", ["qdo/Chart.yaml", "qdo/LICENSE"])
            try:
                chart_release.publish_github_release(
                    srv.base_url,
                    "tekmora/qdo",
                    "v0.2.0",
                    tgz,
                    sbom,
                    VALID_DIGEST,
                    "ghcr.io/tekmora/qdo-charts/qdo",
                    "tok",
                    allow_http_loopback=True,
                )
            finally:
                self.last_methods = [event[0] for event in Handler.events]
        return Handler.events

    def test_publish_creates_draft_uploads_assets_and_publishes_last(self) -> None:
        """Verify draft release creation, both asset uploads, digest notes, and final publish."""
        events = self._run_release_flow()
        self.assertEqual([e[0] for e in events], ["GET", "POST", "UPLOAD", "UPLOAD", "PATCH"])
        create_body = events[1][2]
        assert isinstance(create_body, dict)
        self.assertTrue(create_body["draft"])
        self.assertIn(f"ghcr.io/tekmora/qdo-charts/qdo@{VALID_DIGEST}", create_body["body"])
        self.assertIn("name=qdo-0.2.0.tgz", events[2][1])
        self.assertIn("name=qdo-0.2.0.spdx.json", events[3][1])
        self.assertEqual(events[4], ("PATCH", "/repos/tekmora/qdo/releases/42", {"draft": False}))

    def test_planted_publish_refuses_existing_or_aborts_before_patch_on_upload_error(self) -> None:
        """Planted negative: refuse existing release tag and never publish if asset upload fails."""
        with self.assertRaises(chart_release.ReleaseError):
            self._run_release_flow(existing=True)
        self.assertEqual(self.last_methods, ["GET"])
        with self.assertRaises(chart_release.ReleaseError):
            self._run_release_flow(fail_upload=True)
        self.assertEqual(self.last_methods, ["GET", "POST", "UPLOAD"])
        with self.assertRaisesRegex(chart_release.ReleaseError, "unexpected upload host"):
            self._run_release_flow(upload_base="https://uploads.example.invalid")
        self.assertEqual(self.last_methods, ["GET", "POST"])


class CommandLineTests(unittest.TestCase):
    """The workflow sees only exit codes, so a failed check must end with 1."""

    def test_exit_code_follows_the_check(self) -> None:
        """Return 0 for a matching tag and 1 for another one."""
        with tempfile.TemporaryDirectory() as tmp:
            chart = str(write_chart_yaml(pathlib.Path(tmp)))
            self.assertEqual(chart_release.main(["check-tag", "--chart", chart, "--tag", "v0.2.0"]), 0)
            self.assertEqual(chart_release.main(["check-tag", "--chart", chart, "--tag", "v0.2.1"]), 1)

    def test_only_the_check_before_the_push_accepts_a_missing_package(self) -> None:
        """A 404 passes before the push and fails after it; a public package always fails, a private one passes."""
        options = ["--api-url", "https://api.example.invalid", "--owner", "o", "--package", "p", "--token-env", "TOK"]
        for status, body, before, after in (
            (404, b"{}", 0, 1),
            (200, b'{"visibility":"public"}', 1, 1),
            (200, b'{"visibility":"private"}', 0, 0),
        ):
            with (
                self.subTest(status=status, body=body),
                unittest.mock.patch.dict("os.environ", {"TOK": "x"}),
                unittest.mock.patch.object(chart_release, "_http", return_value=(status, {}, body)),
            ):
                self.assertEqual(chart_release.main(["verify-private-or-new", *options]), before)
                self.assertEqual(chart_release.main(["verify-visibility", *options]), after)


class WorkflowAndMetadataContractTests(unittest.TestCase):
    """Static contract tests over Chart.yaml, release.yml, cosign.pub, and README.md."""

    def test_chart_yaml_and_license_contract(self) -> None:
        """Verify Chart.yaml 0.2.0 metadata and bundled apps/ai/qdo/LICENSE."""
        chart_path = REPO_ROOT / "apps" / "ai" / "qdo" / "Chart.yaml"
        text = chart_path.read_text(encoding="utf-8")
        self.assertEqual(chart_release.read_chart_metadata(chart_path), ("qdo", "0.2.0"))
        self.assertIn('appVersion: "0.1.0"', text)
        self.assertIn("https://github.com/tekmora/qdo", text)
        self.assertIn("artifacthub.io/license: EUPL-1.2", text)
        self.assertGreater((REPO_ROOT / "apps" / "ai" / "qdo" / "LICENSE").stat().st_size, 0)

    def test_public_checks_and_chart_are_safe_without_deployment_settings(self) -> None:
        """Fork checks run on hosted runners and example values never drive model swaps."""
        workflows = REPO_ROOT / ".github" / "workflows"
        ci = (workflows / "ci.yml").read_text(encoding="utf-8")
        package, _ = workflow_steps("package")
        release = (workflows / "release.yml").read_text(encoding="utf-8")
        self.assertIn('helm push "$CHART_TGZ" oci://ghcr.io/tekmora/qdo-charts ', release)
        self.assertEqual(release.count("--package qdo-charts/qdo "), 2)
        self.assertEqual(re.findall(r"^    runs-on: (.+)$", ci, re.MULTILINE), ["ubuntu-26.04"] * 2)
        self.assertIn("    runs-on: ubuntu-26.04\n", package)
        values = (REPO_ROOT / "apps/ai/qdo/values.yaml").read_text(encoding="utf-8")
        self.assertRegex(values, r"(?m)^enforce: false$")
        self.assertNotRegex(values, r"(?m)^ +(?:baseUrl|laneReport): https?://[0-9]")

    def test_release_workflow_draft_step_pins_and_no_run_expressions(self) -> None:
        """Verify release.yml draft steps, SHA pins, secret scoping, and zero run expressions."""
        release_text = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertTrue(release_text.startswith("#"))
        draft_match = re.search(
            r"(      - name: Stop on a draft pull request\n(?:        .*\n)+?          exit 1\n)",
            ci_text,
        )
        self.assertIsNotNone(draft_match)
        assert draft_match is not None
        self.assertEqual(release_text.count(draft_match.group(1)), 1)
        for block in re.findall(r"run: \|\n((?:          .*\n)+)", release_text):
            self.assertNotIn("${{", block)
        uses_lines = re.findall(r"^\s*(?:-\s+)?uses:\s+(.+)$", release_text, flags=re.MULTILINE)
        self.assertGreaterEqual(len(uses_lines), 7)
        for entry in uses_lines:
            self.assertRegex(entry, r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40} # v[0-9]+\.[0-9]+\.[0-9]+$")
        self.assertEqual(
            len(re.findall(r"COSIGN_PRIVATE_KEY:\s*\$\{\{\s*secrets\.COSIGN_PRIVATE_KEY\s*\}\}", release_text)), 1
        )
        self.assertEqual(
            len(re.findall(r"COSIGN_PASSWORD:\s*\$\{\{\s*secrets\.COSIGN_PASSWORD\s*\}\}", release_text)), 1
        )
        self.assertIn("cosign sign --key env://COSIGN_PRIVATE_KEY", release_text)
        self.assertIn("syft scan", release_text)

    def test_publish_job_runs_on_tags_only_with_least_rights(self) -> None:
        """Only the tag-triggered publish job may write packages; no other trigger or job reaches the key."""
        text = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        triggers = text.partition("\non:\n")[2].partition("\npermissions:\n")[0]
        self.assertEqual(
            re.findall(r"^  ([a-z_]+):", triggers, re.MULTILINE), ["pull_request", "push", "workflow_dispatch"]
        )
        self.assertIn('  push:\n    tags:\n      - "v*"\n  workflow_dispatch:\n', triggers)
        self.assertIn("\npermissions:\n  contents: read\n\n", text)
        self.assertIn("-${{ github.event.number || github.ref }}\n", text)
        jobs = re.findall(r"^  ([a-z]+):$", text.partition("\njobs:\n")[2], re.MULTILINE)
        self.assertEqual(jobs, ["package", "publish", "mirror"])
        head, _ = workflow_steps("publish")
        self.assertIn("    needs: package\n", head)
        self.assertIn("    if: github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')\n", head)
        self.assertIn("    permissions:\n      contents: write\n      packages: write\n    outputs:\n", head)
        self.assertEqual(text.count("packages: write"), 1)
        self.assertNotIn("permissions:", workflow_steps("package")[0])

    def test_signing_key_reaches_only_the_presence_check_and_the_signing_step(self) -> None:
        """The key is named in two publish steps, and its value only in the signing step."""
        head, steps = workflow_steps("package")
        self.assertNotIn("secrets", (head + "".join(steps.values())).lower())
        head, steps = workflow_steps("publish")
        self.assertNotIn("secrets", head.lower())
        naming = [name for name, body in steps.items() if "secrets.COSIGN" in body]
        self.assertEqual(naming, ["Require Cosign signing secrets", "Sign pushed chart digest"])
        for found in re.findall(r"\$\{\{[^}]*secrets\.COSIGN[^}]*\}\}", steps[naming[0]]):
            self.assertRegex(found, r"secrets\.COSIGN_[A-Z_]+ != '' \}\}$")
        keys = ("COSIGN_PRIVATE_KEY", "COSIGN_PASSWORD")
        allowed = {f"${{{{ secrets.{key}{suffix} }}}}" for key in keys for suffix in ("", " != ''")}
        self.assertEqual(secret_expressions("".join(steps.values())), allowed | {"${{ secrets.GITHUB_TOKEN }}"})
        text = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        self.assertEqual(secret_expressions(text.partition("\njobs:\n")[0]), set())

    def test_planted_secret_expressions_are_found_in_every_spelling(self) -> None:
        """Planted negative: each spelling that reads a secret is found, and plain text is not."""
        planted = (
            "${{ secrets.KEY }}",
            "${{secrets['KEY']}}",
            "${{ SECRETS.KEY }}",
            "${{ toJSON(secrets) }}",
            "${{ format('}}', secrets.KEY) }}",
            "${{ github.ref ||\n  secrets.KEY }}",
        )
        for text in planted:
            with self.subTest(text):
                self.assertEqual(secret_expressions(f"a: ${{{{ github.sha }}}}\nb: {text}\n"), {text})
        self.assertEqual(
            secret_expressions("# secrets stay out\nb: ${{ github.sha }} secrets ${{ vars.KEY }}\n"), set()
        )

    def test_planted_missing_secret_or_foreign_commit_stops_the_job(self) -> None:
        """Planted negative: run the two shell guards; one missing secret or a commit off main must fail."""
        with tempfile.TemporaryDirectory() as tmp:
            stubs = pathlib.Path(tmp)
            for key, password in (("true", "true"), ("true", "false"), ("false", "true"), ("false", "false")):
                env = {"HAS_COSIGN_PRIVATE_KEY": key, "HAS_COSIGN_PASSWORD": password}
                with self.subTest(env):
                    code = run_step("Require Cosign signing secrets", env, stubs)
                    self.assertEqual(code == 0, key == password == "true")
            git = stubs / "git"
            for answer in (0, 1, 128):
                git.write_text(f"#!/bin/sh\nexit {answer}\n", encoding="utf-8")
                git.chmod(0o755)
                with self.subTest(git=answer):
                    code = run_step("Refuse a tag on a commit that is not on main", {}, stubs)
                    self.assertEqual(code == 0, answer == 0)

    def test_publish_steps_keep_their_order_and_none_can_be_skipped(self) -> None:
        """Every guard stands before the step that it guards, and no step is conditional."""
        _, steps = workflow_steps("publish")
        commands = (
            "HAS_COSIGN_PRIVATE_KEY",
            "git merge-base --is-ancestor HEAD origin/main",
            "chart_release.py resolve-artifact",
            "chart_release.py check-registry-absent",
            "chart_release.py verify-private-or-new",
            "helm push",
            "cosign sign ",
            "cosign verify ",
            "chart_release.py verify-pulled",
            "chart_release.py verify-visibility",
            "chart_release.py publish-release",
        )
        bodies = list(steps.values())
        places = [[i for i, body in enumerate(bodies) if command in body] for command in commands]
        self.assertEqual([len(place) for place in places], [1] * len(commands), places)
        self.assertEqual(places, sorted(places))
        text = "".join(bodies) + "".join(workflow_steps("package")[1].values())
        self.assertNotIn("continue-on-error", text)
        self.assertNotIn("|| true", text)
        self.assertNotRegex("".join(bodies), r"(?m)^        if:")
        for body in bodies:
            if "run: |" in body:
                self.assertIn("run: |\n          set -euo pipefail\n", body)

    def test_signature_covers_the_pushed_digest_without_transparency_log(self) -> None:
        """Sign and verify by digest, with a signing configuration that names no public log."""
        _, steps = workflow_steps("publish")
        sign, verify = steps["Sign pushed chart digest"], steps["Verify chart signature on pushed digest"]
        self.assertIn('cosign signing-config create --out "$RUNNER_TEMP/signing-config.json"\n', sign)
        self.assertIn('--signing-config "$RUNNER_TEMP/signing-config.json"', sign)
        for body in (sign, verify):
            self.assertTrue(body.rstrip().endswith('"ghcr.io/tekmora/qdo-charts/qdo@$CHART_DIGEST"'))
        self.assertIn("--key tools/release/cosign.pub", verify)

    def test_mirror_job_reads_the_robot_from_its_environment_only(self) -> None:
        """The copy runs after a release or by hand on main, and one step gets the robot login."""
        head, steps = workflow_steps("mirror")
        self.assertIn("    needs: publish\n", head)
        self.assertIn("    environment: chart-mirror\n", head)
        permissions = re.search(r"^    permissions:\n((?:      .+\n)+)", head, flags=re.MULTILINE)
        self.assertEqual(permissions and permissions.group(1), "      contents: read\n      packages: read\n")
        self.assertRegex(head, r"(?m)^    timeout-minutes: [1-9][0-9]?$")
        self.assertIn("          persist-credentials: false\n", steps["Check out"])
        self.assertIn('robot_expiry.py --expires "$ROBOT_EXPIRES"', steps["Check the robot expiry date"])

        self.assertEqual(list(steps)[-1], "Copy chart and signature by digest")
        self.assertIn("--source ghcr.io/tekmora/qdo-charts/qdo ", steps["Copy chart and signature by digest"])
        condition = " ".join(head.partition("    if: >-\n")[2].partition("    runs-on:")[0].split())
        self.assertEqual(
            condition,
            "!cancelled() && vars.QDO_HARBOR_MIRROR == 'true' && ((github.event_name == 'push' && needs.publish.result == 'success') || "
            "(github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main'))",
        )
        self.assertIn("    if: github.event_name != 'workflow_dispatch'\n", workflow_steps("package")[0])
        self.assertEqual(secret_expressions(head), set())
        used = {name: secret_expressions(body) for name, body in steps.items() if secret_expressions(body)}
        keys = ("HARBOR_ROBOT_USER", "HARBOR_ROBOT_TOKEN")
        values = {f"${{{{ secrets.{key} }}}}" for key in keys} | {"${{ secrets.GITHUB_TOKEN }}"}
        present = {f"${{{{ secrets.{key} != '' }}}}" for key in keys}
        self.assertEqual(
            used, {"Require the Harbor login and target": present, "Copy chart and signature by digest": values}
        )
        expiry = (REPO_ROOT / ".github" / "workflows" / "chart-mirror-expiry.yml").read_text(encoding="utf-8")
        self.assertEqual(secret_expressions(expiry), set())
        text = "".join(steps.values())
        self.assertNotIn("continue-on-error", text)
        self.assertNotIn("|| true", text)
        self.assertNotRegex(text, r"(?m)^        if:")

    def test_copy_job_sends_each_login_to_its_own_registry_and_writes_only_on_request(self) -> None:
        """The exact inputs of the copy step: no swapped login, and a manual run stays dry by default."""
        copy = workflow_steps("mirror")[1]["Copy chart and signature by digest"]
        env = dict(
            re.findall(r"^          ([A-Z_]+): (.+)$", copy.partition("        run: |\n")[0], flags=re.MULTILINE)
        )
        self.assertEqual(
            env,
            {
                "SOURCE_REGISTRY_USER": "${{ github.actor }}",
                "SOURCE_REGISTRY_TOKEN": "${{ secrets.GITHUB_TOKEN }}",
                "DEST_REGISTRY_USER": "${{ secrets.HARBOR_ROBOT_USER }}",
                "DEST_REGISTRY_TOKEN": "${{ secrets.HARBOR_ROBOT_TOKEN }}",
                "CHART_MIRROR_DEST": "${{ vars.CHART_MIRROR_DEST }}",
                "CHART_DIGEST": "${{ github.event_name == 'push' && needs.publish.outputs.digest || inputs.digest }}",
                "APPLY": "${{ github.event_name == 'push' || inputs.apply }}",
            },
        )
        text = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        apply = re.search(r"^      apply:\n((?:        .+\n)+)", text, flags=re.MULTILINE)
        self.assertIsNotNone(apply)
        assert apply is not None
        self.assertIn("        type: boolean\n", apply.group(1))
        self.assertIn("        default: false\n", apply.group(1))
        self.assertEqual(len(set(re.findall(r"cosign-release: (\S+)", text))), 1)

    def test_planted_missing_robot_login_or_target_stops_the_copy(self) -> None:
        """Planted negative: each missing value stops the job before the checkout."""
        _, steps = workflow_steps("mirror")
        step = "Require the Harbor login and target"
        self.assertEqual(next(iter(steps)), step)
        names = ("HAS_HARBOR_ROBOT_USER", "HAS_HARBOR_ROBOT_TOKEN", "HAS_CHART_MIRROR_DEST")
        with tempfile.TemporaryDirectory() as tmp:
            for missing in (None, *names):
                env = {name: str(name != missing).lower() for name in names}
                with self.subTest(missing=missing):
                    self.assertEqual(run_step(step, env, pathlib.Path(tmp), "mirror") == 0, missing is None)

    def test_copy_step_writes_only_when_asked_and_passes_a_failure_on(self) -> None:
        """Run the copy step with a stub: --apply appears for APPLY=true only, and its exit code counts."""
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp)
            stub = folder / "python3"
            for apply, answer in (("true", 0), ("false", 0), ("", 0), ("true", 1)):
                stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{folder}/args"\nexit {answer}\n', encoding="utf-8")
                stub.chmod(0o755)
                env = {
                    "APPLY": apply,
                    "CHART_MIRROR_DEST": "harbor.example.org/charts/qdo",
                    "CHART_DIGEST": "sha256:1 --apply",
                    "GITHUB_STEP_SUMMARY": str(folder / "summary"),
                }
                with self.subTest(apply=apply, answer=answer):
                    self.assertEqual(run_step("Copy chart and signature by digest", env, folder, "mirror"), answer)
                    args = (folder / "args").read_text(encoding="utf-8").splitlines()
                    self.assertEqual("--apply" in args, apply == "true")
                    self.assertIn("sha256:1 --apply", args)

    def test_downloaded_tools_are_checked_against_a_checksum(self) -> None:
        """Helm needs its published checksum, Syft and ORAS the committed one before they are unpacked."""
        for job in ("package", "publish"):
            self.assertIn("checksum-policy: required", workflow_steps(job)[1]["Set up Helm"])
        syft = workflow_steps("package")[1]["Install Syft from a pinned archive"]
        oras = workflow_steps("mirror")[1]["Install ORAS from a pinned archive"]
        for name, step in (("SYFT", syft), ("ORAS", oras)):
            with self.subTest(name):
                self.assertRegex(step, rf"{name}_SHA256: [0-9a-f]{{64}}\n")
                self.assertRegex(step, r"\| sha256sum --check --strict -\n")
                self.assertLess(step.index("sha256sum --check --strict"), step.index("tar -xzf"))

    def test_readme_documents_cosign_pub_fingerprint_and_release_flow(self) -> None:
        """Verify README names tools/release/cosign.pub, DER SHA-256, and key rotation."""
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("Source Monorepo", readme)
        self.assertIn("## Chart releases", readme)
        self.assertIn("tools/release/cosign.pub", readme)
        self.assertIn("0823bfb93d92f757fc17fe70a8ec0ec1e5a76e6f1e76f50bce30c20084ff0d62", readme)
        self.assertIn("cosign generate-key-pair github://tekmora/qdo", readme)
        if shutil.which("openssl"):
            proc = subprocess.run(
                [
                    "openssl",
                    "pkey",
                    "-pubin",
                    "-in",
                    str(REPO_ROOT / "tools" / "release" / "cosign.pub"),
                    "-outform",
                    "DER",
                ],
                check=True,
                capture_output=True,
                timeout=10,
            )
            self.assertEqual(
                hashlib.sha256(proc.stdout).hexdigest(),
                "0823bfb93d92f757fc17fe70a8ec0ec1e5a76e6f1e76f50bce30c20084ff0d62",
            )


if __name__ == "__main__":
    unittest.main()
