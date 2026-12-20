# XHalo private runtime

This fork exposes Hivision through a private, signed FastAPI adapter. It is not
an Internet-facing API and must be reached only through the XHalo Image Gateway,
Cloudflare Tunnel and Cloudflare Access.

## Image targets

The default `production` target contains the service/API runtime only. Gradio is
intentionally absent, and the `production-default` model set excludes the
RetinaFace weight whose provenance is still under review.

```bash
docker build --platform linux/arm64 \
  --target production \
  --build-arg MODEL_SET=production-default \
  -t xhalo/hivision-compute:<immutable-version> .
```

The `legacy` target adds the internal Gradio regression client. It mounts
Gradio at `/legacy/gradio/` in the same process and shares the same
request-scoped service and `ModelRegistry`; it does not start a second model
server.

```bash
docker build --platform linux/arm64 \
  --target legacy \
  --build-arg MODEL_SET=preview-default \
  -t xhalo/hivision-legacy:<immutable-version> .
```

Only the immutable Production target may be published by the release workflow.
The Legacy target remains a loopback-only Preview/regression artifact.

Production runs with `compose.production.yaml`, a unique `.env.production`, a
dedicated Tunnel token and the loopback-only listener `127.0.0.1:18092`. The
compose boundary excludes Gradio, drops all capabilities, uses a read-only root
filesystem and retains the measured four-request admission limit. Never reuse
the Preview Tunnel token, HMAC secret or model set in Production.

## Preview startup

1. Copy `.env.preview.example` to `.env.preview`.
2. Replace `HIVISION_HMAC_SECRET` with an environment-specific random secret.
3. For a local build, leave `HIVISION_IMAGE_REF` on its local-only default and
   start `docker compose -f compose.preview.yaml up -d --build`.
4. For a VPS Preview deployment, set `HIVISION_IMAGE_REF` to the verified
   registry digest (`repository/image@sha256:...`), pull it, and start with
   `docker compose -f compose.preview.yaml up -d --no-build`. Never resolve a
   mutable tag during rollout.
5. Confirm the host listener is `127.0.0.1:18090`; never publish port 8090 on
   `0.0.0.0` at the VPS boundary.
6. Route the loopback listener through a dedicated Preview Tunnel protected by
   an Access service token. The browser must never receive Access or HMAC
   credentials.

The container is read-only, drops all Linux capabilities, enables
`no-new-privileges`, limits CPU/RAM/PIDs and places Gradio/Hugging Face caches
under the bounded `/tmp` tmpfs.

Preview reserves an 8 GiB cgroup ceiling for the optional BiRefNet v1 Lite
model. Its model-specific admission gate requires at least 7168 MiB available
before inference; lower headroom returns `MODEL_UNAVAILABLE` without loading the
ONNX graph. This does not change the single-compute semaphore or authorize the
Preview-only weight for Production.

## Release checks

Before using an image digest in Preview or Production:

```bash
python -m pytest -q -p no:cacheprovider \
  tests/test_contracts.py tests/test_release_gates.py
python scripts/verify_model_provenance.py --set preview-default
python scripts/verify_model_provenance.py --set production-default
docker run --rm --platform linux/arm64 \
  --network none --memory 1g --memory-swap 1g --pids-limit 256 \
  --read-only --tmpfs /tmp:size=64m,mode=1777 \
  --security-opt no-new-privileges:true --cap-drop ALL \
  --entrypoint python xhalo/hivision-compute:<immutable-version> \
  scripts/probe_memory_pressure.py
python -m pip_audit -r requirements.txt -r requirements-app.txt
python -m pip_audit -r requirements.txt -r requirements-app.txt \
  -r requirements-legacy.txt
docker compose -f compose.preview.yaml config --quiet
```

The licensed five-lane Golden corpus and real ARM benchmark are separate
release gates. Synthetic tests and a successful image build do not authorize a
Production rollout.

Every Docker target validates `models/provenance.json` after checksum
verification. A Preview-only model cannot enter a Production model set by a
manifest-only change; its provenance decision must first be explicitly updated
with the missing evidence and pass the release-gate tests.

Compute admission is non-blocking at concurrency one and requires at least
`HIVISION_MIN_AVAILABLE_MEMORY_MB` (default 2048 MiB) across both host
`MemAvailable` and cgroup headroom. Busy or memory-pressure requests return a
503 `MODEL_UNAVAILABLE` envelope with `Retry-After`; they do not wait for the
Gateway timeout or continue toward an OOM.

The full processing path is additionally bounded by
`HIVISION_MAX_INFLIGHT_REQUESTS` (default 4). The 2026-08-25 live ARM Preview
test kept four simultaneous default-output requests below the 30-second gate;
six exceeded it. Requests above the four-slot bound fail fast with the same
retryable 503 contract instead of increasing latency and retained buffers.

Asset persistence is separately bounded by `HIVISION_ASSET_UPLOAD_CONCURRENCY`
(default 4). Idempotent upload, finalize, derivative-attachment and
process-completion callbacks retry transient network/429/5xx failures up to
`HIVISION_ASSET_CALLBACK_ATTEMPTS` (default 3). Upload-session creation receives
at most one retry; if the first response was lost, its object-free session is
removed by the existing expired-session reconciliation path.

## Image Tools compute

The OpenCV Image Tools service (`api/tools_main.py`, `services/image_tools.py`;
`/v1/images/process`, `/v1/images/inpaint`) is built from `Dockerfile.tools` and
shares the request-ID, contract, validator and asset-broker modules with
Hivision. It has no models and needs only `IMAGE_TOOLS_HMAC_SECRET`.

```bash
docker build --platform linux/arm64 -f Dockerfile.tools \
  -t xhalo-image-tools-production:<immutable-version> .
```

| Environment | Compose file | Loopback | CPU / RAM |
| --- | --- | --- | --- |
| Preview | `compose.tools-preview.yaml` (`.env.preview`) | `127.0.0.1:18091` | 2.0 / 2 GiB |
| Production | `compose.tools-production.yaml` (`.env.production`) | `127.0.0.1:18093` | 1.0 / 2 GiB |

Production rides the existing Hivision Production Tunnel as a second ingress
(`image-tools-origin.xhalo.co`) behind its own Access application that admits
only the Image Gateway Production service token. Its HMAC secret is unique to
Production and must equal the Gateway's `IMAGE_TOOLS_HMAC_SECRET` in the
`production` environment; never reuse the Preview value.

## Deployed source provenance

The mapping records immutable runtime images and their source revisions. The
2026-11-20 baseline was verified by comparing the running containers with Git
(line endings ignored). On 2026-12-20 the existing verified images received
only the layout contract and renderer changes, reusing their model layers and
dependencies. The new images also carry the OCI revision label.

| Running image | Source | Evidence |
| --- | --- | --- |
| `xhalo-hivision-production:30e2791` (`:18092`, since 2026-12-20) | tag `xhalo-hivision-production-30e2791` → `30e2791` (tree identical to merge `d3fe78e`) | offline build from production `f994a0a`; verified both changed files against the previous source; the exact candidate ran real inference and encoded landscape and portrait JPEG layouts at 1795×1205 and 1205×1795 pixels |
| `xhalo-hivision-preview:befd01f` (`:18090`, since 2026-12-20) | tag `xhalo-hivision-preview-befd01f` → `befd01f` | offline build from preview `f1ec637`; real Preview Gateway generation and signed downloads verified both paper orientations |
| `xhalo-hivision-production:f994a0a` (rollback; adds `rmbg-1.4`) | tag `xhalo-hivision-production-f994a0a` → `f994a0a` (tree identical to `xhalo/main` `81e2422`) | built on the VPS with `--target production --build-arg MODEL_SET=production-default` and an `org.opencontainers.image.revision` label; 23 release-gate/contract tests pass inside the image |
| `xhalo-hivision-production:ee6072a` (rollback) | tag `xhalo-hivision-production-ee6072a` → `ee6072a` | 14/14 `api/` + `services/` files identical; restore `.images.production.env.bak-ee6072a-pre-f994a0a` to roll back |
| `xhalo-image-tools-preview:phase2-20260826-contract2` (`:18091`) and its retag `xhalo-image-tools-production:phase2-20260826-contract2` (`:18093`) | tag `xhalo-image-tools-phase2-20260826-contract2` → `21e59f6` | 15/15 files identical |

`/opt/xhalo/image-tools-preview/releases/20260826-phase2/` on the VPS is an
older contract1 snapshot (its inpaint mask check accepts any bytes) and is
**not** the running source. Rebuild from the tag, not from that directory.

When building a new image, add
`--label org.opencontainers.image.revision=$(git rev-parse HEAD)` and record the
new tag here.

The layout release rollback env files are
`/opt/xhalo/hivision-production/.images.production.env.rollback-layout-20261220`
and `/opt/xhalo/hivision-preview/.env.rollback-layout-20261220`. Restore the
corresponding image reference and recreate only the compute service. Roll back
the new web and Gateway release before switching to images without orientation
support.
