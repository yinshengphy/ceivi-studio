# photo.ceivi.com deployment

Each push starts the Linux/amd64 CPU image build. A newer push on the same branch cancels an older pending or running build. The workflow reuses npm, Python and operating-system dependency layers through the shared BuildKit cache. A successful `main` build publishes `ghcr.io/yinshengphy/ceivi-studio:sha-<commit>` and advances `:candidate`; other branches build and test without publishing.

After tests pass, the workflow advances `:production` for the current tip of `main`. On the K3s host, `ceivi-photo-release.timer` checks GHCR every 15 seconds after the previous check finishes. The service preloads the immutable digest, updates both containers in `photo-ceivi/ceivi-studio`, and checks that the same commit answers the cluster and public health endpoints. A rollout failure restores the previous images and skips the failed digest until a different digest is published.

The GitHub Actions **Verify the public deployment** job checks the live commit independently of the host. Its outcome appears in the production deployment history and in the workflow result. GitHub sends workflow notifications according to each account's Actions notification settings.

Install `release.py` as root at `/usr/local/libexec/ceivi-photo-release.py` and the supplied systemd units under `/etc/systemd/system`. Run `sudo systemctl daemon-reload` and `sudo systemctl enable --now ceivi-photo-release.timer`. Read release results with `sudo journalctl -u ceivi-photo-release.service`. Stop the timer before a manual rollback or a deployment that changes the model volume or cluster settings.

Before applying the production overlay, pin the image to the tested digest or import the checksum-verified offline image and use its commit tag. For an offline image, run **Build and publish CPU image** manually with **export_image** enabled. The workflow artifact contains the image archive and its SHA-256.

The `photo-ceivi` PVC must be provisioned with the pinned CPU weights from `backend/weights_manifest.json`. The init container checks the exact models required by the configured device and refuses to start if one is missing or fails its checksum. App-only releases reuse the volume and do not download weights. Schedule separately any update that changes the required model set or a checksum.

Render the overlay and run a server-side dry run before applying cluster configuration changes. Verify the rollout and probe `/api/health` through the public hostname. The expected JSON status is `ok` with an empty `missing_required_models` list. GitHub Actions publishes images to GHCR and the host pulls them using outbound HTTPS.
