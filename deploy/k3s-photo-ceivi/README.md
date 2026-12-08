# photo.ceivi.com production deployment

A signed GitHub push to `main` wakes `ceivi-local-release.service` on the K3s host. A 45-second timer reconciles the public Git branch if delivery was missed. The host compares the last applied tree with the latest `main` and builds only the affected application. GitHub Actions runs PR checks and verifies public production releases.

- Frontend changes run unit tests and the Vite production build using the host's npm cache. Nginx serves versioned static releases from the read-only `ceivi-web-releases` volume. The host atomically switches the release symlink. Hashed assets are shared across versions so an already-open browser can still load its assets after a release.
- Backend changes use rootless Buildah and a cached runtime keyed by the Python dependency file and runtime Dockerfile stage. The image is stored in a loopback-only registry, preloaded into K3s and deployed by digest. The existing CPU weights volume is mounted read-only and verified before startup.
- Mixed changes build both first. The backend is updated before the frontend switches. Both revisions must pass public checks. They should be compatible during this brief transition. A failed rollout restores the previous images and frontend, and a later push can retry with a new revision.
- Documentation changes alone leave the running application in place.

Nginx serves the UI on `photo.ceivi.com`. Traefik routes `/api` to FastAPI. Browser AI calls use that same origin, including in browsers with older custom server settings. Public `/release.json` contains the deployed site and backend revisions used by the GitHub verification job.

## Operations

- Review a build with `sudo journalctl -u ceivi-local-release.service` and the signed receiver with `sudo journalctl -u ceivi-github-hook.service`.
- The host runs `ceivi-github-hook.service`, `ceivi-local-release.path`, `ceivi-local-release.timer` and `ceivi-local-registry.service`. The production K3s namespace is `photo-ceivi`. Host installation includes Node 22, rootless Buildah and the local registry binary with the settings in this directory. Keep the GitHub webhook secret in the host systemd credential file.
- The builder uses a repository-specific read-only SSH deploy key on `ssh.github.com:443` and checks GitHub's pinned host key. HTTPS is the fallback. The official Python base is warmed locally so a dependency rebuild can reuse it.
- Stop the path and timer and wait for any active release before editing manifests or performing a manual rollout. Preserve the live backend digest when applying the production overlay. The image entry in the overlay supports an explicit manual release.
- The existing model files must match `backend/weights_manifest.json`. Plan any model-weight update together with its matching application release.
- The GitHub Actions workflow can still build the bundled CPU image and export it for offline recovery through manual dispatch.
