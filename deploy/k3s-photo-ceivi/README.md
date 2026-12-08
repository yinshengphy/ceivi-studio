# photo.ceivi.com deployment

Each push starts the Linux/amd64 CPU image build. A newer push on the same branch cancels an older pending or running build. The workflow reuses npm, Python and operating-system dependency layers through the shared BuildKit cache. A successful `main` build publishes `ghcr.io/yinshengphy/ceivi-studio:sha-<commit>` and advances `:candidate`; other branches build and test without publishing.

Before applying the production overlay, pin the image to the tested digest or import the checksum-verified offline image and use its commit tag. For an offline image, run **Build and publish CPU image** manually with **export_image** enabled. The workflow artifact contains the image archive and its SHA-256.

The `photo-ceivi` PVC must be provisioned with the pinned CPU weights from `backend/weights_manifest.json`. The init container checks the exact models required by the configured device and refuses to start if one is missing or fails its checksum. App-only releases reuse the volume and do not download weights. Schedule separately any update that changes the required model set or a checksum.

Render the overlay and run a server-side dry run before applying. Verify the rollout and probe `/api/health` through the public hostname. The expected JSON status is `ok`; Kubernetes probes returning HTTP 200 alone do not prove that all models are ready. Keep Tunnel credentials on the host. This workflow does not grant GitHub Actions access to the cluster.
