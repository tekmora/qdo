"""Checks and forge calls for the Helm chart release workflow (.github/workflows/release.yml).

Python standard library only. Every command fails closed: an answer that is not the expected one
raises ReleaseError and the job stops.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request

SEMVER = re.compile(r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?")
DIGEST_LINE = re.compile(r"^Digest:[ \t]*(sha256:[0-9a-f]{64})[ \t]*$", re.MULTILINE)
CHALLENGE_FIELD = re.compile(r'([a-z_]+)="([^"]*)"')
MANIFEST_TYPES = "application/vnd.oci.image.manifest.v1+json, application/vnd.oci.image.index.v1+json"
ABSENT_CODES = {"MANIFEST_UNKNOWN", "NAME_UNKNOWN"}
UPLOAD_HOST = "uploads.github.com"
MAX_ANSWER_BYTES = 8 * 1024 * 1024
MAX_MEMBERS = 1000
MAX_UNPACKED_BYTES = 64 * 1024 * 1024
LANES = (("default", ("values.yaml",)), ("b580", ("values.yaml", "values-b580.yaml")))


class ReleaseError(RuntimeError):
    """Raised when a chart release invariant fails."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: urllib would send the Authorization header on to the new host."""

    def redirect_request(self, *_args: object, **_kwargs: object) -> None:
        """Turn every redirect into an HTTPError."""
        return


def _require_url(url: str, allow_http_loopback: bool) -> urllib.parse.SplitResult:
    """Return the parsed URL when it is HTTPS, or loopback HTTP in tests."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme == "https" and parts.hostname:
        return parts
    if allow_http_loopback and parts.scheme == "http" and parts.hostname == "127.0.0.1":
        return parts
    raise ReleaseError(f"refusing URL without HTTPS: {url!r}")


def _http(
    method: str, url: str, headers: dict[str, str], timeout: float, body: bytes | None = None
) -> tuple[int, dict[str, str], bytes]:
    """Send one request; return status, lower-case headers and body for every HTTP answer."""
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=timeout) as answer:
            status, fields, raw = answer.status, answer.headers, answer.read(MAX_ANSWER_BYTES)
    except urllib.error.HTTPError as error:
        with error:
            status, fields, raw = error.code, error.headers, error.read(MAX_ANSWER_BYTES)
    except OSError as error:
        raise ReleaseError(f"{method} {url} failed: {error}") from error
    return status, {name.lower(): value for name, value in fields.items()}, raw


def _json_object(raw: bytes, what: str) -> dict[str, object]:
    """Parse raw as a JSON object or fail, naming what it was."""
    try:
        value = json.loads(raw)
    except ValueError as error:
        raise ReleaseError(f"{what}: answer is not JSON") from error
    if not isinstance(value, dict):
        raise ReleaseError(f"{what}: answer is not a JSON object")
    return value


def _write_env(github_env: pathlib.Path | None, values: dict[str, str]) -> None:
    """Append single-line NAME=value pairs to the workflow environment file."""
    if github_env is None:
        return
    for name, value in values.items():
        if "\n" in value or "\r" in value:
            raise ReleaseError(f"{name} holds a line break")
    with github_env.open("a", encoding="utf-8") as handle:
        handle.writelines(f"{name}={value}\n" for name, value in values.items())


def _sha256(path: pathlib.Path) -> str:
    """Return the hex SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _top_level_scalar(text: str, key: str) -> str:
    """Return the one top-level plain or quoted scalar of key in Chart.yaml text."""
    pattern = rf"^{re.escape(key)}:[ \t]*(?:\"([^\"\n]*)\"|'([^'\n]*)'|([^\s#\"']+))[ \t]*(?:#.*)?$"
    found = re.findall(pattern, text, re.MULTILINE)
    if len(found) != 1:
        raise ReleaseError(f"Chart.yaml: expected one top-level {key!r}, found {len(found)}")
    return "".join(found[0])


def read_chart_metadata(chart_yaml_path: pathlib.Path) -> tuple[str, str]:
    """Return chart name and version; fail when the version is not a semantic version."""
    text = chart_yaml_path.read_text(encoding="utf-8")
    name, version = _top_level_scalar(text, "name"), _top_level_scalar(text, "version")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
        raise ReleaseError(f"Chart.yaml: invalid chart name {name!r}")
    if not SEMVER.fullmatch(version):
        raise ReleaseError(f"Chart.yaml: version {version!r} is not a semantic version")
    return name, version


def check_tag(chart_yaml_path: pathlib.Path, tag: str) -> str:
    """Return the chart version when tag equals v + version."""
    _, version = read_chart_metadata(chart_yaml_path)
    if tag != f"v{version}":
        raise ReleaseError(f"tag {tag!r} does not match Chart.yaml version {version!r} (expected 'v{version}')")
    return version


def _check_members(archive: tarfile.TarFile, chart_name: str) -> None:
    """Refuse links, special files, paths outside the chart folder and oversized archives."""
    total = 0
    for count, member in enumerate(archive, start=1):
        path = pathlib.PurePosixPath(member.name)
        total += member.size
        if count > MAX_MEMBERS or total > MAX_UNPACKED_BYTES:
            raise ReleaseError(f"chart archive is larger than {MAX_MEMBERS} files or {MAX_UNPACKED_BYTES} bytes")
        if not (member.isfile() or member.isdir()):
            raise ReleaseError(f"chart archive holds a link or special file: {member.name!r}")
        if path.is_absolute() or ".." in path.parts or path.parts[:1] != (chart_name,):
            raise ReleaseError(f"chart archive entry outside {chart_name}/: {member.name!r}")


def verify_package(
    chart_yaml_path: pathlib.Path,
    dist_dir: pathlib.Path,
    unpack_dir: pathlib.Path,
    github_env: pathlib.Path | None = None,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Unpack the packaged chart after checking its entries and licence text; return archive and SBOM paths."""
    name, version = read_chart_metadata(chart_yaml_path)
    tgz = dist_dir / f"{name}-{version}.tgz"
    if sorted(dist_dir.glob("*.tgz")) != [tgz]:
        raise ReleaseError(f"expected exactly {tgz.name} in {dist_dir}")
    unpack_dir.mkdir(parents=True)
    try:
        with tarfile.open(tgz, "r:gz") as archive:
            _check_members(archive, name)
            archive.extractall(unpack_dir, filter="data")
    except tarfile.TarError as error:
        raise ReleaseError(f"{tgz.name} is not a readable chart archive: {error}") from error
    licence = unpack_dir / name / "LICENSE"
    if not licence.is_file() or licence.stat().st_size == 0:
        raise ReleaseError(f"{tgz.name} lacks a non-empty {name}/LICENSE")
    sbom = dist_dir / f"{name}-{version}.spdx.json"
    _write_env(github_env, {"CHART_VERSION": version, "CHART_TGZ": str(tgz), "CHART_SBOM": str(sbom)})
    return tgz, sbom


def verify_sbom(sbom_path: pathlib.Path) -> int:
    """Return the number of files an SPDX JSON SBOM lists; the licence text must be one of them."""
    doc = _json_object(sbom_path.read_bytes(), sbom_path.name)
    if not str(doc.get("spdxVersion", "")).startswith("SPDX-"):
        raise ReleaseError(f"{sbom_path.name} is not an SPDX document")
    entries = doc.get("files")
    names = [str(entry.get("fileName", "")) for entry in entries or [] if isinstance(entry, dict)]
    if not names:
        raise ReleaseError(f"{sbom_path.name} lists no file")
    if not any(pathlib.PurePosixPath(name).name == "LICENSE" for name in names):
        raise ReleaseError(f"{sbom_path.name} does not list the chart LICENSE")
    return len(names)


def resolve_artifact(
    chart_yaml_path: pathlib.Path,
    tag: str,
    artifact_dir: pathlib.Path,
    github_env: pathlib.Path | None = None,
) -> tuple[pathlib.Path, pathlib.Path, str]:
    """Check the downloaded archive and SBOM against tag and Chart.yaml; return both paths and the SHA-256."""
    version = check_tag(chart_yaml_path, tag)
    name, _ = read_chart_metadata(chart_yaml_path)
    tgz = artifact_dir / f"{name}-{version}.tgz"
    sbom = artifact_dir / f"{name}-{version}.spdx.json"
    if sorted(artifact_dir.iterdir()) != sorted([tgz, sbom]):
        raise ReleaseError(f"expected exactly {tgz.name} and {sbom.name} in the downloaded artifact")
    verify_sbom(sbom)
    _write_env(github_env, {"CHART_VERSION": version, "CHART_TGZ": str(tgz), "CHART_SBOM": str(sbom)})
    return tgz, sbom, _sha256(tgz)


def _registry_token(
    challenge: str, registry: urllib.parse.SplitResult, repository: str, basic: str, loopback: bool, timeout: float
) -> str:
    """Exchange the job credentials for a registry token; the token service must be the registry host."""
    fields = dict(CHALLENGE_FIELD.findall(challenge))
    realm = fields.get("realm", "")
    if not challenge.lower().startswith("bearer ") or _require_url(realm, loopback).netloc != registry.netloc:
        raise ReleaseError(f"registry named an unexpected token service: {realm!r}")
    query = urllib.parse.urlencode(
        {"service": fields.get("service", ""), "scope": f"repository:{repository}:pull,push"}
    )
    status, _, raw = _http("GET", f"{realm}?{query}", {"Authorization": f"Basic {basic}"}, timeout)
    if status != 200:
        raise ReleaseError(f"registry token request answered HTTP {status}")
    token = _json_object(raw, "registry token").get("token")
    if not isinstance(token, str) or not token:
        raise ReleaseError("registry token answer holds no token")
    return token


def check_registry_absent(
    registry_url: str,
    repository: str,
    version: str,
    username: str,
    token: str,
    *,
    allow_http_loopback: bool = False,
    timeout: float = 30.0,
) -> None:
    """Pass only when the registry itself says that this chart version does not exist."""
    registry = _require_url(registry_url, allow_http_loopback)
    reference = version.replace("+", "_")  # Helm stores a build suffix this way, a tag has no plus sign
    url = f"{registry_url}/v2/{repository}/manifests/{reference}"
    status, headers, raw = _http("GET", url, {"Accept": MANIFEST_TYPES}, timeout)
    if status == 401:
        basic = base64.b64encode(f"{username}:{token}".encode()).decode("ascii")
        challenge = headers.get("www-authenticate", "")
        bearer = _registry_token(challenge, registry, repository, basic, allow_http_loopback, timeout)
        wanted = {"Accept": MANIFEST_TYPES, "Authorization": f"Bearer {bearer}"}
        status, _, raw = _http("GET", url, wanted, timeout)
    if status == 200:
        raise ReleaseError(f"{repository}:{version} already exists; published versions never change")
    if status != 404:
        raise ReleaseError(f"registry answered HTTP {status} for {repository}:{version}")
    errors = _json_object(raw, "registry 404").get("errors")
    codes = {error.get("code") for error in errors if isinstance(error, dict)} if isinstance(errors, list) else set()
    if not codes or not codes <= ABSENT_CODES:
        raise ReleaseError(f"registry 404 does not say that {repository}:{version} is unknown")


def parse_push_digest(push_log_path: pathlib.Path, github_env: pathlib.Path | None = None) -> str:
    """Return the one digest that helm push printed."""
    found = DIGEST_LINE.findall(push_log_path.read_text(encoding="utf-8"))
    if len(found) != 1:
        raise ReleaseError(f"helm push printed {len(found)} valid digests, expected one")
    _write_env(github_env, {"CHART_DIGEST": found[0]})
    return found[0]


def _render(helm_bin: str, chart: pathlib.Path, values: list[pathlib.Path], timeout: float) -> bytes:
    """Return the helm template output of chart with the given values files."""
    command = [helm_bin, "template", "qdo", str(chart)]
    for path in values:
        command += ["-f", str(path)]
    try:
        done = subprocess.run(command, check=True, capture_output=True, timeout=timeout)
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode("utf-8", "replace")[-500:]
        raise ReleaseError(f"helm template {chart} failed: {detail}") from error
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ReleaseError(f"helm template {chart} did not run: {error}") from error
    if not done.stdout.strip():
        raise ReleaseError(f"helm template {chart} printed nothing")
    return done.stdout


def _check_values_files(pulled_tgz: pathlib.Path, checkout_chart_dir: pathlib.Path) -> None:
    """Compare the packaged values files with the checkout: rendering with -f would hide a difference."""
    chart_name, _ = read_chart_metadata(checkout_chart_dir / "Chart.yaml")
    with tarfile.open(pulled_tgz, "r:gz") as archive:
        for name in sorted({name for _, names in LANES for name in names}):
            try:
                packaged = archive.extractfile(f"{chart_name}/{name}")
            except KeyError as error:
                raise ReleaseError(f"the pulled chart lacks {name}") from error
            if packaged is None or packaged.read() != (checkout_chart_dir / name).read_bytes():
                raise ReleaseError(f"{name} in the pulled chart differs from the checkout")


def verify_pulled(
    pushed_tgz: pathlib.Path,
    pulled_dir: pathlib.Path,
    checkout_chart_dir: pathlib.Path,
    *,
    helm_bin: str = "helm",
    timeout: float = 60.0,
) -> pathlib.Path:
    """Check that the pulled chart has the pushed bytes and renders like the checkout in every lane."""
    pulled = sorted(pulled_dir.iterdir())
    if len(pulled) != 1 or not pulled[0].is_file():
        raise ReleaseError(f"expected one pulled file, found {len(pulled)}")
    if _sha256(pulled[0]) != _sha256(pushed_tgz):
        raise ReleaseError("SHA-256 of the pulled chart differs from the pushed archive")
    _check_values_files(pulled[0], checkout_chart_dir)
    for lane, names in LANES:
        values = [checkout_chart_dir / name for name in names]
        if _render(helm_bin, pulled[0], values, timeout) != _render(helm_bin, checkout_chart_dir, values, timeout):
            raise ReleaseError(f"lane {lane}: the pulled chart renders differently from the checkout")
    return pulled[0]


def _forge(
    method: str, url: str, token: str, timeout: float, body: bytes | None = None, content_type: str = "application/json"
) -> tuple[int, bytes]:
    """Send one authenticated GitHub REST request; return status and body."""
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "User-Agent": "chart-release",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if body is not None:
        headers["Content-Type"] = content_type
    status, _, raw = _http(method, url, headers, timeout, body)
    return status, raw


def verify_package_visibility(
    api_url: str,
    owner: str,
    package_name: str,
    token: str,
    *,
    allow_missing: bool = False,
    allow_http_loopback: bool = False,
    timeout: float = 30.0,
) -> None:
    """Pass only when GitHub reports the container package as private, or as missing when that is allowed."""
    _require_url(api_url, allow_http_loopback)
    quoted = urllib.parse.quote(package_name, safe="")
    status, raw = _forge("GET", f"{api_url}/orgs/{owner}/packages/container/{quoted}", token, timeout)
    if status == 404 and allow_missing:
        return
    if status != 200:
        raise ReleaseError(f"package {package_name}: GitHub answered HTTP {status}, visibility unknown")
    visibility = _json_object(raw, "package").get("visibility")
    if visibility != "private":
        raise ReleaseError(f"package {package_name} has visibility {visibility!r}, expected 'private'")


def _upload_asset(upload_url: str, path: pathlib.Path, token: str, timeout: float) -> None:
    """Upload one release asset and check the size GitHub stored."""
    data = path.read_bytes()
    url = f"{upload_url}?{urllib.parse.urlencode({'name': path.name})}"
    status, raw = _forge("POST", url, token, timeout, data, "application/octet-stream")
    if status != 201:
        raise ReleaseError(f"upload of {path.name} answered HTTP {status}")
    answer = _json_object(raw, "asset upload")
    if answer.get("state") != "uploaded" or answer.get("size") != len(data):
        raise ReleaseError(f"upload of {path.name} is incomplete")


def _create_draft(releases_url: str, tag: str, notes: str, token: str, timeout: float) -> tuple[int, str]:
    """Create a draft release; return its id and upload address."""
    payload = {"tag_name": tag, "name": tag, "body": notes, "draft": True, "prerelease": "-" in tag}
    status, raw = _forge("POST", releases_url, token, timeout, json.dumps(payload).encode())
    if status != 201:
        raise ReleaseError(f"creating the draft release answered HTTP {status}")
    draft = _json_object(raw, "draft release")
    release_id, upload_url = draft.get("id"), draft.get("upload_url")
    if draft.get("draft") is not True or not isinstance(release_id, int) or not isinstance(upload_url, str):
        raise ReleaseError("GitHub did not create a draft release")
    return release_id, upload_url.partition("{")[0]


def publish_github_release(
    api_url: str,
    repository: str,
    tag: str,
    chart_tgz: pathlib.Path,
    sbom_path: pathlib.Path,
    digest: str,
    oci_repository: str,
    token: str,
    *,
    allow_http_loopback: bool = False,
    timeout: float = 60.0,
) -> dict[str, object]:
    """Create a draft release, upload both files, and publish it as the last step."""
    _require_url(api_url, allow_http_loopback)
    releases_url = f"{api_url}/repos/{repository}/releases"
    status, _ = _forge("GET", f"{releases_url}/tags/{urllib.parse.quote(tag, safe='')}", token, timeout)
    if status != 404:
        raise ReleaseError(f"release lookup for {tag} answered HTTP {status}, expected 404 (no release yet)")
    notes = (
        f"Helm chart, private OCI package:\n\n```text\n{oci_repository}@{digest}\n```\n\n"
        f"SHA-256 of `{chart_tgz.name}`: `{_sha256(chart_tgz)}`\n\n"
        "The digest is signed; verify it with `tools/release/cosign.pub` as the README describes.\n"
    )
    release_id, upload_url = _create_draft(releases_url, tag, notes, token, timeout)
    host = _require_url(upload_url, allow_http_loopback).hostname
    if host != UPLOAD_HOST and not (allow_http_loopback and host == "127.0.0.1"):
        raise ReleaseError(f"GitHub named an unexpected upload host: {host!r}")
    for path in (chart_tgz, sbom_path):
        _upload_asset(upload_url, path, token, timeout)
    status, raw = _forge("PATCH", f"{releases_url}/{release_id}", token, timeout, b'{"draft": false}')
    release = _json_object(raw, "published release") if status == 200 else {}
    if release.get("draft") is not False:
        raise ReleaseError(f"publishing the draft release answered HTTP {status}")
    return release


def _token(name: str) -> str:
    """Return the token in environment variable name; fail when it is empty."""
    value = os.environ.get(name, "")
    if not value:
        raise ReleaseError(f"environment variable {name} is empty")
    return value


def _run(args: argparse.Namespace) -> str:
    """Run the chosen command and return the line to print."""
    if args.command == "check-tag":
        return f"tag matches chart version {check_tag(args.chart, args.tag)}"
    if args.command == "verify-package":
        return f"packaged {verify_package(args.chart, args.dist_dir, args.unpack_dir, args.github_env)[0].name}"
    if args.command == "verify-sbom":
        return f"SBOM lists {verify_sbom(args.sbom)} files"
    if args.command == "resolve-artifact":
        tgz, _, digest = resolve_artifact(args.chart, args.tag, args.artifact_dir, args.github_env)
        return f"{tgz.name} sha256:{digest}"
    if args.command == "check-registry-absent":
        check_registry_absent(args.registry, args.repository, args.version, args.username, _token(args.token_env))
        return f"{args.repository}:{args.version} does not exist yet"
    if args.command == "parse-push-digest":
        return f"pushed {parse_push_digest(args.log, args.github_env)}"
    if args.command == "verify-pulled":
        return f"{verify_pulled(args.pushed_tgz, args.pulled_dir, args.checkout_chart).name}: same bytes, same render"
    if args.command == "verify-visibility":
        verify_package_visibility(args.api_url, args.owner, args.package, _token(args.token_env))
        return f"{args.package} is private"
    if args.command == "verify-private-or-new":
        verify_package_visibility(args.api_url, args.owner, args.package, _token(args.token_env), allow_missing=True)
        return f"{args.package} is private or does not exist yet"
    release = publish_github_release(
        args.api_url,
        args.repository,
        args.tag,
        args.tgz,
        args.sbom,
        args.digest,
        args.oci_repository,
        _token(args.token_env),
    )
    return f"published {release.get('html_url', args.tag)}"


def _parser() -> argparse.ArgumentParser:
    """Build the command line; every option is required."""
    path = pathlib.Path
    commands: dict[str, dict[str, type]] = {
        "check-tag": {"chart": path, "tag": str},
        "verify-package": {"chart": path, "dist-dir": path, "unpack-dir": path, "github-env": path},
        "verify-sbom": {"sbom": path},
        "resolve-artifact": {"chart": path, "tag": str, "artifact-dir": path, "github-env": path},
        "check-registry-absent": {
            "registry": str,
            "repository": str,
            "version": str,
            "username": str,
            "token-env": str,
        },
        "parse-push-digest": {"log": path, "github-env": path},
        "verify-pulled": {"pushed-tgz": path, "pulled-dir": path, "checkout-chart": path},
        "verify-visibility": {"api-url": str, "owner": str, "package": str, "token-env": str},
        "verify-private-or-new": {"api-url": str, "owner": str, "package": str, "token-env": str},
        "publish-release": {
            "api-url": str,
            "repository": str,
            "tag": str,
            "tgz": path,
            "sbom": path,
            "digest": str,
            "oci-repository": str,
            "token-env": str,
        },
    }
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command, options in commands.items():
        sub = subparsers.add_parser(command)
        for option, kind in options.items():
            sub.add_argument(f"--{option}", type=kind, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one command; print the reason and return 1 when a check fails."""
    try:
        print(_run(_parser().parse_args(argv)))
    except (ReleaseError, OSError) as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
