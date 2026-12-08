# photo.ceivi.com production deployment

A signed GitHub push to `main` wakes `ceivi-local-release.service` on the K3s host. A 45-second timer reconciles the public Git branch if delivery was missed. The host compares the last applied tree with the latest `main` and builds only the affected application. GitHub Actions runs PR checks and verifies public production releases.

- Frontend changes run unit tests and the Vite production build using the host's npm cache. Nginx serves versioned static releases from the read-only `ceivi-web-releases` volume. The host atomically switches the release symlink. Hashed assets are shared across versions so an already-open browser can still load its assets after a release.
- Backend changes use rootless Buildah and cache both the Python and CUDA runtime layers. The image is stored in a loopback-only registry, preloaded into K3s and deployed by digest. The weights volume is mounted read-only and verified before startup.
- Mixed changes build both first. The backend is updated before the frontend switches. Both revisions must pass public checks. They should be compatible during this brief transition. A failed rollout restores the previous images and frontend, and a later push can retry with a new revision.
- Documentation changes alone leave the running application in place.

Nginx serves the UI on `photo.ceivi.com`. Traefik routes `/api` to FastAPI. Browser AI calls use that same origin, including in browsers with older custom server settings. Public `/release.json` contains the deployed site and backend revisions used by the GitHub verification job.

## Kubernetes configuration

Render the production manifests with `kubectl kustomize deploy/k3s-photo-ceivi`. The overlay contains the namespace, backend and frontend Deployments and their Pod templates, Services, Ingresses, the manually managed webhook EndpointSlice, configuration maps, and storage declarations. The Deployment templates specify resource requests and limits, health probes, container privileges, and volume mounts. Kubernetes creates the running Pods from those templates.

The pinned backend digest records the production image at the time this configuration was checked in. Later application releases update the running Deployment through the host publisher. Before applying infrastructure changes, read the live image from `kubectl -n photo-ceivi get deployment ceivi-studio -o jsonpath='{.spec.template.spec.containers[0].image}'`, pin that digest in the overlay, and run `kubectl apply --dry-run=server -k deploy/k3s-photo-ceivi`. The loopback image reference requires the host's local registry and the preloaded image. Fresh hosts also need the static release directory and the pinned model files.

## Operations

- Review a build with `sudo journalctl -u ceivi-local-release.service` and the signed receiver with `sudo journalctl -u ceivi-github-hook.service`.
- The host runs `ceivi-github-hook.service`, `ceivi-local-release.path`, `ceivi-local-release.timer` and `ceivi-local-registry.service`. The production K3s namespace is `photo-ceivi`. Host installation includes Node 22, rootless Buildah and the local registry binary with the settings in this directory. Keep the GitHub webhook secret in the host systemd credential file.
- The builder uses a repository-specific read-only SSH deploy key on `ssh.github.com:443` and checks GitHub's pinned host key. HTTPS is the fallback. The official Python base is warmed locally so a dependency rebuild can reuse it.
- Stop the path and timer and wait for any active release before applying manifests or performing a manual rollout.
- The existing model files must match `backend/weights_manifest.json`. Plan any model-weight update together with its matching application release.
- The GitHub Actions workflow can still build the bundled CPU image and export it for offline recovery through manual dispatch.

## RTX 2060

`gpu-backend.patch.yaml` selects the NVIDIA runtime and requests one GPU share for the backend. The node's existing NVIDIA device plugin uses `gpu-device-plugin.yaml` and the accompanying DaemonSet patch to advertise two shares on the single card, one for Ollama and one for Ceivi. The two shares use the same 6 GiB of physical VRAM. The Ceivi process budgets 2400 MiB for ONNX model memory, processes one heavy request at a time, and releases heavy sessions when idle. MODNet runs through CUDA with the existing pinned weights. MediaPipe's lightweight components continue to use XNNPACK.

The CUDA pod starts an ONNX session before becoming ready. The release service and GitHub require `device: cuda` and `cuda_ready: true` from the running revision. Once both shares are occupied, a backend update verifies CUDA startup on the replacement Pod and rolls back its image if readiness fails. The GitHub workflow's manual **Publish a CUDA runtime layer** input supports one-time provisioning when the host cannot fetch the CUDA wheels directly.
