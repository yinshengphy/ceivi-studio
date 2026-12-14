#!/usr/bin/env python3
"""Build trusted main on the host and publish the affected Ceivi services."""

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path


K3S = "/usr/local/bin/k3s"
REPO = "https://github.com/yinshengphy/ceivi-studio.git"
SSH_REPO = "ssh://git@ssh.github.com:443/yinshengphy/ceivi-studio.git"
ORIGIN = "https://photo.ceivi.com"
WORKLOAD = "deployment/ceivi-studio"
STATE = Path("/var/lib/ceivi-local-release")
BUILDER = Path("/var/lib/ceivi-builder")
SOURCE = BUILDER / "source"
WEB = Path("/var/lib/ceivi-web")
LIVE = WEB / "current"
APPLIED = STATE / "applied.json"
PENDING = STATE / "pending.json"
FAILED = STATE / "failed.json"
BUILD_ENV = ("PATH=/usr/local/bin:/usr/bin:/bin", "VITE_DISABLE_DEMO_ASSETS=1", "GIT_TERMINAL_PROMPT=0")
BUILD_PROXY_HOST = "127.0.0.1"
BUILD_PROXY_PORT = 7890
BUILD_NO_PROXY = "127.0.0.1,localhost,::1,.local,.svc,.cluster.local"
REGISTRY = "127.0.0.1:18463"
GIT = ("git", "-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=512",
       "-c", "http.lowSpeedTime=5")
SSH_KEY = BUILDER / ".ssh/ceivi-source"
SOURCE_SSH = (f"GIT_SSH_COMMAND=ssh -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=5 "
              f"-o StrictHostKeyChecking=yes -o UserKnownHostsFile={BUILDER}/.ssh/github_known_hosts "
              f"-o ServerAliveInterval=4 -o ServerAliveCountMax=2 -i {SSH_KEY}")


def run(*args, timeout=35, capture=True):
    return subprocess.run(args, check=True, text=True, timeout=timeout,
                          stdout=subprocess.PIPE if capture else None).stdout


def host_proxy_url():
    """Return local Mihomo proxy URL when listening on 127.0.0.1:7890, else None."""
    try:
        with socket.create_connection((BUILD_PROXY_HOST, BUILD_PROXY_PORT), timeout=0.5):
            return f"http://{BUILD_PROXY_HOST}:{BUILD_PROXY_PORT}"
    except OSError:
        return None


def build_proxy_env():
    proxy = host_proxy_url()
    if not proxy:
        return ()
    return (
        f"http_proxy={proxy}",
        f"https_proxy={proxy}",
        f"HTTP_PROXY={proxy}",
        f"HTTPS_PROXY={proxy}",
        f"no_proxy={BUILD_NO_PROXY}",
        f"NO_PROXY={BUILD_NO_PROXY}",
    )


def build_proxy_args():
    proxy = host_proxy_url()
    if not proxy:
        return ()
    return (
        "--build-arg", f"http_proxy={proxy}",
        "--build-arg", f"https_proxy={proxy}",
        "--build-arg", f"HTTP_PROXY={proxy}",
        "--build-arg", f"HTTPS_PROXY={proxy}",
        "--build-arg", f"no_proxy={BUILD_NO_PROXY}",
        "--build-arg", f"NO_PROXY={BUILD_NO_PROXY}",
    )


def build(*args, cwd=SOURCE, timeout=600, capture=True, extra_env=()):
    return run("/usr/sbin/runuser", "-u", "ceivi-build", "--", "/usr/bin/env", "-i",
               f"HOME={BUILDER}", "USER=ceivi-build", *BUILD_ENV, *extra_env, SOURCE_SSH, "/bin/sh", "-c",
               'cd "$1" || exit; shift; exec "$@"', "ceivi-build", str(cwd), *args,
               timeout=timeout, capture=capture)


def kube(*args, timeout=30):
    return run(K3S, "kubectl", "--cache-dir", str(STATE / "kubectl-cache"),
               "-n", "photo-ceivi", *args, timeout=timeout)


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value) + "\n")
    os.replace(temp, path)


def snapshot():
    images = json.loads(kube("get", WORKLOAD, "-o", "json"))["spec"]["template"]["spec"]
    return {item["name"]: item["image"] for item in images["containers"] + images["initContainers"]}


def set_images(images):
    kube("set", "image", WORKLOAD, *(f"{name}={image}" for name, image in images.items()))


def switch(target):
    temp = WEB / ".next"
    temp.unlink(missing_ok=True)
    temp.symlink_to(target)
    os.replace(temp, LIVE)


def probe(url, predicate, seconds=30):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            response = run("/usr/bin/curl", "-fSs", "--max-time", "6",
                           f"{url}?check={time.time_ns()}", timeout=8)
            data = json.loads(response)
            if predicate(data):
                return data
        except (subprocess.SubprocessError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError(f"Release verification failed at {url}")


def backend_device():
    spec = json.loads(kube("get", WORKLOAD, "-o", "json"))["spec"]["template"]["spec"]
    return "cuda" if spec.get("runtimeClassName") == "nvidia" else "cpu"


def healthy(data, revision=None, device="cpu"):
    return (isinstance(data, dict) and data.get("status") == "ok" and data.get("device") == device
            and (device != "cuda" or data.get("cuda_ready") is True)
            and data.get("authMode") in ("off", "account") and data.get("missing_required_models") == []
            and (revision is None or data.get("revision") == revision))


def rollout(revision=None):
    device = backend_device()
    kube("rollout", "status", WORKLOAD, "--timeout=120s", timeout=130)
    ip = kube("get", "svc/ceivi-studio", "-o", "jsonpath={.spec.clusterIP}").strip()
    return probe(f"http://{ip}:8000/api/health", lambda data: healthy(data, revision, device))


def smoke_backend(image, revision):
    device = backend_device()
    name = "ceivi-release-check"
    template = json.loads(kube("get", WORKLOAD, "-o", "json"))["spec"]["template"]["spec"]
    for item in template["containers"] + template["initContainers"]:
        item["image"] = image
    template.update(restartPolicy="Never", terminationGracePeriodSeconds=5)
    pod = {"apiVersion": "v1", "kind": "Pod", "metadata": {"name": name, "namespace": "photo-ceivi"},
           "spec": template}
    kube("delete", f"pod/{name}", "--ignore-not-found", "--timeout=25s")
    manifest = STATE / "backend-smoke.json"
    write_json(manifest, pod)
    try:
        kube("create", "-f", str(manifest))
        kube("wait", "--for=condition=Ready", f"pod/{name}", "--timeout=90s", timeout=100)
        ip = kube("get", f"pod/{name}", "-o", "jsonpath={.status.podIP}").strip()
        probe(f"http://{ip}:8000/api/health", lambda data: healthy(data, revision, device))
    finally:
        kube("delete", f"pod/{name}", "--ignore-not-found", "--wait=false")
        manifest.unlink(missing_ok=True)


def build_web():
    frontend = SOURCE / "frontend"
    inputs = hashlib.sha256((frontend / "package-lock.json").read_bytes()).hexdigest()
    lock = STATE / "npm-lock"
    if not lock.exists() or lock.read_text() != inputs or not (frontend / "node_modules/.bin/vite").is_file():
        build("npm", "ci", "--no-audit", "--no-fund", cwd=frontend, capture=False, extra_env=build_proxy_env())
        lock.write_text(inputs)
    build("npm", "test", cwd=frontend, capture=False)
    build("npm", "run", "build", cwd=frontend, capture=False)
    archive = BUILDER / "frontend.tar"
    build("tar", "-cf", str(archive), "-C", "dist", ".", cwd=frontend)
    return archive


def runtime_key(commit):
    recipe = build("git", "show", f"{commit}:Dockerfile")
    start = re.search(r"(?m)^FROM (.+python:.+?) AS .+$", recipe)
    if not start:
        raise ValueError("Could not identify the Python runtime stage")
    end = re.search(r"(?m)^FROM |^COPY .*backend/app ", recipe[start.end():])
    if not end:
        raise ValueError("Could not identify the end of the runtime stage")
    steps = recipe[start.end():start.end() + end.start()].strip()
    requirements = build("git", "show", f"{commit}:backend/requirements.txt")
    return hashlib.sha256((start[1] + "\n" + steps + "\n" + requirements).encode()).hexdigest()


def tag_runtime_seed(commit):
    name = f"localhost/ceivi-runtime:{runtime_key(commit)}"
    build("buildah", "tag", "localhost/ceivi-runtime:seed", name)


def stage_web(revision, backend_revision, archive):
    release = {"revision": revision, "backendRevision": backend_revision}
    target = f"releases/{revision}"
    with tempfile.TemporaryDirectory(dir=WEB) as directory:
        staging = Path(directory) / "release"
        if archive is None:
            shutil.copytree(LIVE, staging)
        else:
            staging.mkdir(mode=0o755)
            with tarfile.open(archive) as tar:
                members = tar.getmembers()
                if any(not (member.isfile() or member.isdir()) for member in members):
                    raise ValueError("Unexpected file type in frontend output")
                tar.extractall(staging, filter="data")
            if not (staging / "index.html").is_file() or not (staging / "assets").is_dir():
                raise ValueError("Frontend build output is incomplete")
            for asset in (staging / "assets").iterdir():
                if not asset.is_file():
                    raise ValueError("Unexpected asset directory")
                destination = WEB / "shared/assets" / asset.name
                if destination.exists() and destination.read_bytes() != asset.read_bytes():
                    raise ValueError(f"Asset hash collision: {asset.name}")
                if not destination.exists():
                    temp = destination.with_suffix(".incoming")
                    shutil.copyfile(asset, temp)
                    os.replace(temp, destination)
            shutil.rmtree(staging / "assets")
        write_json(staging / "release.json", release)
        if not (WEB / target).exists():
            staging.rename(WEB / target)
    return target, release


def image_cached(image):
    return image in build("buildah", "images", "--format", "{{.Name}}:{{.Tag}}").splitlines()


def cuda_runtime_key(revision):
    recipe = build("git", "show", f"{revision}:Dockerfile.cuda")
    stage = recipe.split(" AS cuda-runtime-base", 1)[1].split("FROM ${CEIVI_CUDA_RUNTIME}", 1)[0]
    requirements = build("git", "show", f"{revision}:backend/requirements-cuda.txt")
    return hashlib.sha256((runtime_key(revision) + stage + requirements).encode()).hexdigest()


def cuda_base_name(revision):
    return f"localhost/ceivi-cuda-runtime:{cuda_runtime_key(revision)}"


def build_backend(revision, device):
    image = f"{REGISTRY}/ceivi-backend:sha-{revision}"
    base = f"localhost/ceivi-runtime:{runtime_key(revision)}"
    proxy_args = build_proxy_args()
    proxy_env = build_proxy_env()
    if not image_cached(base):
        build("buildah", "bud", "--isolation", "chroot", "--layers", "--format", "docker", "--pull=missing",
              *proxy_args, "--target", "runtime-base", "--tag", base, ".", timeout=1500, capture=False,
              extra_env=proxy_env)
    dockerfile, base_arg = "Dockerfile", "CEIVI_RUNTIME_BASE"
    if device == "cuda":
        cuda_base = cuda_base_name(revision)
        if not image_cached(cuda_base):
            build("buildah", "bud", "--isolation", "chroot", "--layers", "--format", "docker",
                  "--pull=never", "-f", "Dockerfile.cuda", "--target", "cuda-runtime-base",
                  *proxy_args, "--build-arg", f"CEIVI_CUDA_BASE={base}", "--build-arg", "CEIVI_CUDA_REUSE_SYSTEM=1",
                  "--tag", cuda_base, ".", timeout=1800, capture=False, extra_env=proxy_env)
        dockerfile, base_arg, base = "Dockerfile.cuda", "CEIVI_CUDA_RUNTIME", cuda_base
    build("buildah", "bud", "--isolation", "chroot", "--layers", "--format", "docker",
          "--pull=never", "-f", dockerfile, "--target", "backend-runtime", *proxy_args,
          "--build-arg", f"{base_arg}={base}",
          "--build-arg", f"CEIVI_SOURCE_REVISION={revision}",
          "--tag", image, ".", timeout=3600, capture_output=False, extra_env=proxy_env)
    build("buildah", "push", "--format", "oci", "--tls-verify=false", image, f"docker://{image}",
          timeout=900, capture=False)
    manifest = run("/usr/bin/curl", "-fsS", "-H", "Accept: application/vnd.oci.image.manifest.v1+json",
                   f"http://{REGISTRY}/v2/ceivi-backend/manifests/sha-{revision}")
    immutable = f"{REGISTRY}/ceivi-backend@sha256:{hashlib.sha256(manifest.encode()).hexdigest()}"
    run(K3S, "ctr", "images", "pull", "--plain-http", immutable, timeout=600, capture=False)
    return immutable


def rollback():
    old = json.loads(PENDING.read_text())
    switch(old["web"])
    if snapshot() != old["images"]:
        set_images(old["images"])
        rollout(old["backendRevision"])
    write_json(FAILED, old["failed"])
    PENDING.unlink()
    print(f"Restored the previous release after {old['failed']}", flush=True)


def latest(fetch=True):
    remotes = (SSH_REPO, REPO, SSH_REPO) if SSH_KEY.exists() else (REPO, REPO)
    for attempt, remote in enumerate(remotes, start=1):
        try:
            if fetch:
                build(*GIT, "fetch", "--no-tags", remote,
                      "+refs/heads/main:refs/remotes/origin/main", timeout=16)
                commit = build("git", "rev-parse", "refs/remotes/origin/main").strip()
            else:
                refs = build(*GIT, "ls-remote", "--exit-code", remote, "refs/heads/main", timeout=12)
                commit = refs.split()[0]
            break
        except subprocess.SubprocessError as error:
            if attempt == len(remotes):
                raise
            print(f"Retrying GitHub main lookup: {error.__class__.__name__}", flush=True)
    if not re.fullmatch("[a-f0-9]{40}", commit):
        raise ValueError("Invalid main revision")
    return commit


def bootstrap(archive=None):
    backend_revision = rollout()["revision"]
    if not re.fullmatch("[a-f0-9]{40}", backend_revision):
        raise ValueError("The existing backend has no valid revision")
    build("git", "checkout", "--detach", backend_revision)
    target, release = stage_web(backend_revision, backend_revision, archive or build_web())
    switch(target)
    write_json(APPLIED, release)
    print(f"Staged frontend {backend_revision}", flush=True)


def reconcile():
    if PENDING.exists():
        if json.loads(APPLIED.read_text())["revision"] == json.loads(PENDING.read_text())["failed"]:
            PENDING.unlink()
        else:
            rollback()
    previous = json.loads(APPLIED.read_text())
    commit = latest()
    if commit == previous["revision"] or (FAILED.exists() and json.loads(FAILED.read_text()) == commit):
        return

    paths = build("git", "diff", "--name-only", previous["revision"], commit).splitlines()
    frontend = any(path.startswith("frontend/") for path in paths)
    backend = any(path.startswith("backend/") or path in {"Dockerfile", "Dockerfile.cuda", ".dockerignore", "start.sh"}
                  for path in paths)
    if not frontend and not backend:
        release = {**previous, "revision": commit}
        write_json(APPLIED, release)
        print(f"No application changes at {commit}", flush=True)
        return

    print(f"Building {commit}: frontend={frontend} backend={backend}", flush=True)
    device = backend_device()
    try:
        build("git", "checkout", "--detach", commit)
        archive = build_web() if frontend else None
        image = build_backend(commit, device) if backend else None
        # The two GPU allocations are reserved by the live workloads. CUDA is checked
        # by the new Pod's startup before it becomes ready; failed rollouts restore the prior image.
        if image is not None and device == "cpu":
            smoke_backend(image, commit)
        try:
            head = latest(fetch=False)
        except subprocess.SubprocessError:
            print("Cannot confirm current main; deferring publication", flush=True)
            return
        if head != commit:
            print("A newer main revision arrived during build", flush=True)
            return
        old_target = os.readlink(LIVE)
        target, release = stage_web(commit, commit if backend else previous["backendRevision"], archive)
        old_images = snapshot()
        write_json(PENDING, {"web": old_target, "images": old_images, "failed": commit,
                             "backendRevision": previous["backendRevision"]})
        if image is not None:
            set_images(dict.fromkeys(old_images, image))
            rollout(commit)
        switch(target)
        probe(f"{ORIGIN}/release.json", lambda data: data == release)
        probe(f"{ORIGIN}/api/health", lambda data: healthy(data, release["backendRevision"], device))
        write_json(APPLIED, release)
        PENDING.unlink()
    except (RuntimeError, ValueError, subprocess.SubprocessError):
        if PENDING.exists():
            rollback()
        else:
            write_json(FAILED, commit)
        raise
    print(f"Live at photo.ceivi.com: {commit}, backend {release['backendRevision']}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--bootstrap-web"]:
        bootstrap()
    elif len(sys.argv) == 3 and sys.argv[1] == "--bootstrap-web":
        bootstrap(sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == "--tag-runtime-seed":
        tag_runtime_seed(sys.argv[2])
    elif sys.argv[1:] == ["--smoke-live"]:
        current = rollout()
        if current["device"] == "cuda":
            print(f"Live CUDA verification passed for {current['revision']}", flush=True)
        else:
            smoke_backend(snapshot()["ceivi-studio"], current["revision"])
    elif not sys.argv[1:]:
        reconcile()
    else:
        raise SystemExit("Unknown release option")
