# QDO

Queue-Drain Optimizer (QDO, pronounced “cue-dee-oh”) helps GPUs finish queued requests before swapping language models.

[![Verification](https://github.com/tekmora/qdo/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/tekmora/qdo/actions/workflows/ci.yml)
[![Chart](https://github.com/tekmora/qdo/actions/workflows/release.yml/badge.svg)](https://github.com/tekmora/qdo/releases)
[![EUPL 1.2](https://img.shields.io/badge/license-EUPL--1.2-2854A1)](LICENSE)

<picture>
  <source media="(max-width: 600px)" srcset="docs/assets/readme-phone.png">
  <img src="docs/assets/readme.png" width="100%" alt="qdo — drain queues before GPU swaps. A brass hopper feeds queued work to a GPU.">
</picture>

[Preview and install QDO](https://tekmora.github.io/qdo/) · [Configure your cluster](COUPLING.md) · [Controller guide](apps/ai/qdo/README.md) · [Metrics](apps/ai/qdo/README.md#metrics) · [Contribute](CONTRIBUTING.md)

## When two models share a GPU

A long model load can cost more time than the request that follows it. When two queues alternate and their models cannot fit together, loading a different model for every request wastes most of the GPU’s time.

QDO measures load time, protects a newly loaded model for a minimum interval and waits for active requests to finish. With enforcement enabled it asks [llama-swap](https://github.com/mostlygeek/llama-swap) to unload the resident model. It never kills a running process.

| Signal | How QDO uses it |
| --- | --- |
| Recent demand and queue depth | Selects which model should run next |
| Measured load time | Sets a minimum stay between 90 and 600 seconds by default |
| In-flight requests | Delays eviction until the count reaches zero |
| GPU memory and model footprints | Reports which models fit across the pool |

## Try the chart locally

Use [Helm](https://helm.sh/) to render the chart. These commands do not connect to a cluster.

```sh
git clone https://github.com/tekmora/qdo.git
cd qdo
helm lint --strict apps/ai/qdo
helm template qdo apps/ai/qdo --namespace ai > qdo-preview.yaml
```

Look for `QDO_ENFORCE` in the rendered Deployment. Its default is `false`. This prevents model swaps. A running controller can still read metrics and write shared state to Redis.

Before installing, set your own service addresses, node selectors, Redis secret and model names in a [deployment values file](COUPLING.md). Keep enforcement off until the metrics match the requests on your GPU.

## Develop and test

The controller is [Python](https://www.python.org/) and runs outside the request path. The chart deploys one controller per [Kubernetes](https://kubernetes.io/) serving lane. [Prometheus](https://prometheus.io/) supplies memory measurements and [Redis](https://redis.io/) stores shared state.

```sh
python3 -m unittest discover -s apps/ai/qdo/tests -p 'test_*.py'
python3 -m unittest discover -s tools/release -p 'test_*.py'
helm unittest apps/ai/qdo
```

The last command uses the [Helm unittest plugin](https://github.com/helm-unittest/helm-unittest). See the [security policy](SECURITY.md) for private vulnerability reports.

<details>
<summary>Chart packaging, signing and optional Harbor mirror</summary>

## Chart releases

The release workflow attaches the chart and software bill of materials to GitHub releases. The OCI package is private. You can install from the chart directory without registry access.

### Cutting a release

1. Bump `version` in [`apps/ai/qdo/Chart.yaml`](apps/ai/qdo/Chart.yaml) and merge the change to `main`.
2. Push a signed Git tag `v<version>` (for example `v0.2.0`).
3. [`.github/workflows/release.yml`](.github/workflows/release.yml) does the rest and stops at the first failed check:
   - lints and renders both lanes (`values.yaml` alone, and `values.yaml` + `values-b580.yaml`)
   - checks that the tag equals `v` + `version` and that the package holds [`apps/ai/qdo/LICENSE`](apps/ai/qdo/LICENSE)
   - writes an SPDX JSON SBOM of the unpacked package with Syft
   - refuses a tag on a commit that is not on `main`, a version that already exists in `ghcr.io/tekmora/qdo-charts/qdo`, and a package that is not private, then pushes the chart
   - signs the pushed digest with Cosign, without an entry in the public transparency log, and verifies it with the committed key
   - pulls the chart back by digest and compares its bytes and both rendered lanes
   - checks that the package is private, then publishes a GitHub release with the package, the SBOM and the digest
4. If you enable the Harbor mirror, the same run copies the digest and its signature into the registry that the cluster reads, see [Copying a release to Harbor](#copying-a-release-to-harbor).

A published version never changes. A run that fails before the push leaves nothing behind: fix the cause and run it again. A run that fails later leaves a partial release, and a second run of the same tag stops because the version already exists:

| Failed step | What stays behind |
| :--- | :--- |
| Push, signing or signature check | The chart, if the registry took it, possibly without a valid signature. It can still be pulled, so always verify before use. |
| Pull check or privacy check | The signed chart in the registry, without a GitHub release. |
| GitHub release | The signed chart in the registry, and possibly a draft release. |
| Copy to Harbor | A complete release. Harbor may lack the chart or its signature: fix the cause and re-run the failed job. |

For every step but the last: fix the cause, delete the draft release if there is one, and release the next version. Delete the package version of a failed run when it has no valid signature.

### Verifying and pulling by digest

Log in to `ghcr.io`, verify the signature against [`tools/release/cosign.pub`](tools/release/cosign.pub) with transparency-log verification disabled, and pull the chart by its immutable digest:

```bash
printf '%s' "$GHCR_TOKEN" | helm registry login ghcr.io --username "$GHCR_USER" --password-stdin
printf '%s' "$GHCR_TOKEN" | cosign login ghcr.io --username "$GHCR_USER" --password-stdin
cosign verify --key tools/release/cosign.pub --insecure-ignore-tlog "ghcr.io/tekmora/qdo-charts/qdo@sha256:<digest>"
helm pull "oci://ghcr.io/tekmora/qdo-charts/qdo@sha256:<digest>" --destination ./pulled
```

### Copying a release to Harbor

The mirror and its weekly robot expiry check are off by default. To enable them, configure the protected environment below and set the repository variable `QDO_HARBOR_MIRROR` to `true`. The target must be reachable from the GitHub-hosted runner. For a private network, keep the workflow off and run the [copy script](#the-copy-script) from your own network instead.

To copy an older version, or to try again, start the workflow by hand on `main`. It accepts every digest in the package that is signed with the release key, also one whose release run failed later, so use the digest of a finished release. Without `apply` it only checks:

```bash
gh workflow run release.yml --ref main -f digest=sha256:<digest>
gh workflow run release.yml --ref main -f digest=sha256:<digest> -f apply=true
```

The job takes its settings from the GitHub environment `chart-mirror`:

| Name | Kind | Value |
| :--- | :--- | :--- |
| `HARBOR_ROBOT_USER`, `HARBOR_ROBOT_TOKEN` | Secret | Harbor robot with pull and push on the target project, and no other right |
| `CHART_MIRROR_DEST` | Variable | `<harbor-host>/<private-project>/qdo` |
| `HARBOR_ROBOT_EXPIRES` | Variable | Day on which the robot expires, `YYYY-MM-DD` |

The environment must allow the branch `main` and the tags `v*` only. GitHub then refuses it to a pull request, also to one that changes a workflow. Any workflow that is already merged on `main` can still read the robot, and so can whoever may push a `v*` tag.

[`chart-mirror-expiry.yml`](.github/workflows/chart-mirror-expiry.yml) checks the expiry date every Monday and fails from 14 days before it. Renew the robot, then set both secrets and the date.

#### The copy script

[`tools/release/mirror_chart.py`](tools/release/mirror_chart.py) copies one digest and its signature. It needs `skopeo`, `oras` (tested with 1.5.0) and `cosign` (version 3; tested with 3.1.7), and these variables:

| Variable | Right |
| :--- | :--- |
| `SOURCE_REGISTRY_USER`, `SOURCE_REGISTRY_TOKEN` | Read the chart package on `ghcr.io` |
| `DEST_REGISTRY_USER`, `DEST_REGISTRY_TOKEN` | Harbor robot of the target project with pull and push |

```bash
python3 tools/release/mirror_chart.py \
  --source ghcr.io/tekmora/qdo-charts/qdo \
  --dest <harbor-host>/<private-project>/qdo \
  --digest sha256:<digest>
```

This form writes nothing. It verifies the signature, refuses a project that Harbor shows without a login, and refuses a version or signature list that already exists with other content. Add `--apply` to copy what is missing. The script then verifies the signature on the copy and checks that the copy cannot be read without a login. A run that stopped half way can be run again. If a chart is signed again on GitHub after the copy, the script refuses it until the old `sha256-<digest>` tag is removed in Harbor.

A chart signed with another key needs `--key <public-key-file>`.

### Signing key

[`tools/release/cosign.pub`](tools/release/cosign.pub) has DER SHA-256 fingerprint `0823bfb93d92f757fc17fe70a8ec0ec1e5a76e6f1e76f50bce30c20084ff0d62` (`openssl pkey -pubin -in tools/release/cosign.pub -outform DER | sha256sum`).

To replace the signing key: run `cosign generate-key-pair github://tekmora/qdo`, which overwrites the Actions secrets `COSIGN_PRIVATE_KEY`, `COSIGN_PASSWORD` and `COSIGN_PUBLIC_KEY`, commit the new public key as `tools/release/cosign.pub`, and update the fingerprint above. Verify older releases with the `cosign.pub` from their own tag.

</details>

## Licence

QDO is under the European Union Public Licence, version 1.2 (`EUPL-1.2`). The text is in [`LICENSE`](LICENSE), and [`REUSE.toml`](REUSE.toml) states the licence of the files in this repository; `reuse lint` checks it.

Two parts carry MIT code or text from other projects:

- The packed Praetor source in `.devcontainer/praetor-source.*.b64` holds third-party code by Vectorize AI and Meta. Its notices are inside the archive.
- Three agent skills are adapted from MIT projects. The `LICENSE` files beside them, in `.agents/skills` and its `.claude/skills` copy, are those projects' notices. REUSE skips files with that name.

<details>
<summary>Repository checks</summary>

<!-- praetor:readme-governance:start -->
[![HISS Adopted][praetor-hiss-badge]][praetor-hiss-agents]

Praetor manages this repository's declared governance policy. This managed
block records adoption state; it is not a verification certificate.

**Verification**: `make verify-all` runs the repository's configured
verification cascade.

**HISS Audit**: `praetorctl audit` enforces policy, generated-surface
integrity, and the debt ratchet.

**Context Sync**: `praetorctl compile-context --verify` verifies every
generated agent context against `AGENTS.md`.

**Debt Baseline**: `.standards-baseline.json` anchors the debt ratchet at
11 recorded infractions; audit forbids growth.

[praetor-hiss-badge]: https://img.shields.io/badge/Standards-HISS%20Adopted%20(11%20baselined)-yellow
[praetor-hiss-agents]: https://github.com/tekmora/qdo/blob/HEAD/AGENTS.md
<!-- praetor:readme-governance:end -->

</details>
