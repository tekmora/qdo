"""Copy one released chart and its signature by digest into a private Harbor project.

The package in the source registry stays the source of record. Without --apply nothing is written:
the source signature, the privacy of the target project and the state of the target are still checked.
Credentials come from the environment and reach skopeo, oras and cosign through a temporary file only.
Every check fails closed.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping

from chart_release import SEMVER, ReleaseError, _http, _json_object, _require_url

DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
REPOSITORY = re.compile(r"([a-z0-9-]+(?:\.[a-z0-9-]+)+(?::\d+)?)/([a-z0-9][a-z0-9._-]*)/([a-z0-9][a-z0-9._/-]*)")
ABSENT = re.compile(
    r"manifest unknown|repository name not known|name unknown|unknown: (?:artifact|repository) \S+ not found",
    re.IGNORECASE,
)
# Anchored to the position of an error code: a refusal word in an echoed name is no refusal.
REFUSED = re.compile(
    r'(?:^|[:"]\s*)(?:unauthorized:|denied:|authentication required\b|requested access to the resource is denied\b)'
    r"|\b401 \(unauthorized\)",
    re.IGNORECASE,
)
BUNDLE_TYPE = "application/vnd.dev.sigstore.bundle"
VERSION_KEY = "org.opencontainers.image.version"
# The tools get these variables only: others, such as COSIGN_REPOSITORY, change what a check reads.
PASSED = ("PATH", "HOME", "TMPDIR", "SSL_CERT_FILE", "SSL_CERT_DIR", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY")
CREDENTIALS = ("SOURCE_REGISTRY_USER", "SOURCE_REGISTRY_TOKEN", "DEST_REGISTRY_USER", "DEST_REGISTRY_TOKEN")
TIMEOUT = 180.0


def _split(repository: str) -> tuple[str, str]:
    """Return host and project of a host/project/name reference that carries no tag and no digest."""
    found = REPOSITORY.fullmatch(repository)
    if found is None:
        raise ReleaseError(f"expected host/project/name without tag or digest, got {repository!r}")
    return found[1], found[2]


def write_auth(folder: pathlib.Path, source: str, dest: str, environ: Mapping[str, str]) -> pathlib.Path:
    """Write the registry logins to folder/config.json, readable by the owner only."""
    missing = [name for name in CREDENTIALS if not environ.get(name)]
    if missing:
        raise ReleaseError(f"set {', '.join(missing)}")
    hosts = (_split(source)[0], _split(dest)[0])
    if hosts[0] == hosts[1]:
        raise ReleaseError("source and target are the same registry")
    auths = {}
    for host, user, token in zip(hosts, CREDENTIALS[::2], CREDENTIALS[1::2], strict=True):
        auths[host] = {"auth": base64.b64encode(f"{environ[user]}:{environ[token]}".encode()).decode("ascii")}
    path = folder / "config.json"
    path.touch(mode=0o600)
    path.write_text(json.dumps({"auths": auths}), encoding="utf-8")
    return path


class Mirror:
    """One copy of a chart digest between two registries."""

    def __init__(
        self, source: str, dest: str, digest: str, key: pathlib.Path, auth: pathlib.Path, *, loopback: bool = False
    ) -> None:
        """Keep the validated references; loopback allows plain HTTP to 127.0.0.1 in tests."""
        if not DIGEST.fullmatch(digest):
            raise ReleaseError(f"not a sha256 digest: {digest!r}")
        self.host, self.project = _split(dest)
        _split(source)
        self.source, self.dest, self.digest = source, dest, digest
        self.key, self.auth, self.loopback = key, auth, loopback
        self.signature_tag = digest.replace(":", "-")

    def _run(self, command: list[str]) -> subprocess.CompletedProcess[bytes]:
        """Run one tool with the passed variables and the login folder as its whole environment."""
        environ = {name: value for name, value in os.environ.items() if name.upper() in PASSED}
        environ["DOCKER_CONFIG"] = str(self.auth.parent)
        try:
            return subprocess.run(command, check=False, capture_output=True, timeout=TIMEOUT, env=environ)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ReleaseError(f"{command[0]} did not run: {error}") from error

    def _inspect(self, reference: str, *, anonymous: bool = False) -> tuple[bytes | None, str]:
        """Return the raw manifest, or None and the error text."""
        login = ["--no-creds"] if anonymous else ["--authfile", str(self.auth)]
        tls = ["--tls-verify=false"] if self.loopback and reference.startswith("127.0.0.1:") else []
        done = self._run(["skopeo", "inspect", "--raw", *login, *tls, f"docker://{reference}"])
        return (done.stdout, "") if done.returncode == 0 else (None, done.stderr.decode("utf-8", "replace")[-500:])

    def _manifest(self, reference: str) -> bytes:
        """Return the raw manifest of reference or fail."""
        raw, detail = self._inspect(reference)
        if raw is None:
            raise ReleaseError(f"cannot read {reference}: {detail}")
        return raw

    def verify_signature(self, repository: str) -> None:
        """Check the chart signature in repository against the committed public key."""
        http = ["--allow-http-registry"] if self.loopback else []
        command = ["cosign", "verify", "--key", str(self.key), "--insecure-ignore-tlog", *http]
        done = self._run([*command, f"{repository}@{self.digest}"])
        if done.returncode != 0:
            detail = done.stderr.decode("utf-8", "replace")[-500:]
            raise ReleaseError(f"no valid signature on {repository}@{self.digest}: {detail}")

    def read_source(self) -> tuple[str, str]:
        """Return the version tag of the chart and the digest of its signature list."""
        chart = _json_object(self._manifest(f"{self.source}@{self.digest}"), "chart manifest")
        notes = chart.get("annotations")
        version = notes.get(VERSION_KEY) if isinstance(notes, dict) else None
        if not isinstance(version, str) or not SEMVER.fullmatch(version):
            raise ReleaseError(f"the chart manifest names no semantic version in {VERSION_KEY}")
        raw = self._manifest(f"{self.source}:{self.signature_tag}")
        entries = _json_object(raw, "signature list").get("manifests")
        types = [str(entry.get("artifactType", "")) for entry in entries or [] if isinstance(entry, dict)]
        if not any(kind.startswith(BUNDLE_TYPE) for kind in types):
            raise ReleaseError("the signature list of the source holds no signature")
        return version.replace("+", "_"), f"sha256:{hashlib.sha256(raw).hexdigest()}"

    def check_project_private(self) -> None:
        """Pass only when Harbor itself refuses to show the project without a login."""
        scheme = "http" if self.loopback else "https"
        url = f"{scheme}://{self.host}/api/v2.0/projects/{self.project}"
        _require_url(url, self.loopback)
        # Without the second header Harbor reads a project name of digits as a project number.
        headers = {"Accept": "application/json", "X-Is-Resource-Name": "true"}
        status, _, body = _http("GET", url, headers, 30.0)
        if status not in (401, 403):
            raise ReleaseError(f"project {self.project} is not private: HTTP {status} without a login")
        errors = _json_object(body, "Harbor answer").get("errors")
        codes = [error.get("code") for error in errors or [] if isinstance(error, dict)]
        if not {"UNAUTHORIZED", "FORBIDDEN"} & set(codes):
            raise ReleaseError(f"HTTP {status} for project {self.project} does not come from Harbor")

    def target_holds(self, tag: str, digest: str) -> bool:
        """Return whether the target tag already is digest; refuse a tag with other content."""
        reference = f"{self.dest}:{tag}"
        raw, detail = self._inspect(reference)
        if raw is None:
            if ABSENT.search(detail) and not REFUSED.search(detail):
                return False
            raise ReleaseError(f"cannot read {reference}: {detail}")
        found = f"sha256:{hashlib.sha256(raw).hexdigest()}"
        if found != digest:
            raise ReleaseError(f"{reference} is {found}, not {digest}; published content never changes")
        return True

    def _copy(self, digest: str, tag: str) -> None:
        """Copy one manifest with everything it lists and read its digest back."""
        login = ["--from-registry-config", str(self.auth), "--to-registry-config", str(self.auth)]
        http = ["--to-plain-http"] if self.loopback else []
        # skopeo 1.13 (Ubuntu 24.04) cannot copy a signature list unchanged. Without the referrers API option oras
        # may write a list of its own under the signature tag.
        api = ["--to-distribution-spec", "v1.1-referrers-api"]
        done = self._run(
            ["oras", "cp", "--no-tty", *login, *http, *api, f"{self.source}@{digest}", f"{self.dest}:{tag}"]
        )
        if done.returncode != 0:
            detail = done.stderr.decode("utf-8", "replace")[-500:]
            raise ReleaseError(f"copy of {digest} to {self.dest}:{tag} failed: {detail}")
        found = f"sha256:{hashlib.sha256(self._manifest(f'{self.dest}:{tag}')).hexdigest()}"
        if found != digest:
            raise ReleaseError(f"{self.dest}:{tag} reads back as {found}, expected {digest}")

    def _check_anonymous_refused(self) -> None:
        """Pass only when the registry itself refuses the copy without a login."""
        reference = f"{self.dest}@{self.digest}"
        raw, detail = self._inspect(reference, anonymous=True)
        if raw is not None:
            raise ReleaseError(f"{reference} is readable without a login")
        if not REFUSED.search(detail):
            raise ReleaseError(f"no clear refusal without a login: {detail}")

    def run(self, apply: bool) -> str:
        """Check everything, copy when asked to, and return one line that says what happened."""
        self.verify_signature(self.source)
        tag, signature = self.read_source()
        self.check_project_private()
        parts = ((self.digest, tag), (signature, self.signature_tag))
        missing = [part for part in parts if not self.target_holds(part[1], part[0])]
        target = f"{self.dest}:{tag}@{self.digest}"
        if not apply:
            return f"DRY RUN, nothing written: {target} ({len(missing)} of {len(parts)} parts missing)"
        for digest, name in missing:
            self._copy(digest, name)
        self.verify_signature(self.dest)
        self.check_project_private()
        self._check_anonymous_refused()
        return f"verified: {target} ({len(missing)} of {len(parts)} parts copied now)"


def main(argv: list[str] | None = None) -> int:
    """Run the copy from the command line."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--source", required=True, help="source repository, host/owner/name")
    parser.add_argument("--dest", required=True, help="target repository, harbor-host/project/name")
    parser.add_argument("--digest", required=True, help="chart digest, sha256:<64 hex>")
    parser.add_argument(
        "--key",
        type=pathlib.Path,
        default=pathlib.Path(__file__).with_name("cosign.pub"),
        help="public key of the chart signature, default: the committed key",
    )
    parser.add_argument("--apply", action="store_true", help="write; without it only check and report")
    args = parser.parse_args(argv)
    # Plain termination signals would leave the login file behind; an exit removes it.
    for name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is not None:
            signal.signal(sig, lambda signum, *_: sys.exit(128 + signum))
    try:
        with tempfile.TemporaryDirectory(prefix="chart-mirror-") as folder:
            auth = write_auth(pathlib.Path(folder), args.source, args.dest, os.environ)
            print(Mirror(args.source, args.dest, args.digest, args.key, auth).run(args.apply))
    except ReleaseError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
