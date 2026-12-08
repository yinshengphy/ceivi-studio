#!/usr/bin/env python3
"""Reconcile the tested GHCR production image on the Ceivi K3s host."""

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


K3S = "/usr/local/bin/k3s"
REGISTRY = "https://ghcr.io"
REPO = "yinshengphy/ceivi-studio"
IMAGE = f"ghcr.io/{REPO}"
WORKLOAD = "deployment/ceivi-studio"
STATE = Path("/var/lib/ceivi-photo-release")
PENDING = STATE / "pending.json"
REJECTED = STATE / "rejected.json"
PUBLIC_HEALTH = "https://photo.ceivi.com/api/health"


def run(*args, timeout=20):
    return subprocess.run(args, check=True, timeout=timeout, text=True, stdout=subprocess.PIPE).stdout


def kubectl(*args, timeout=20):
    return run(K3S, "kubectl", "--cache-dir", str(STATE / "kubectl-cache"),
               "-n", "photo-ceivi", *args, timeout=timeout)


def json_url(url):
    with urlopen(url, timeout=6) as response:
        return json.load(response)


def production_image():
    token = json_url(f"{REGISTRY}/token?service=ghcr.io&scope=repository:{REPO}:pull")["token"]
    request = Request(f"{REGISTRY}/v2/{REPO}/manifests/production", headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json",
    })
    with urlopen(request, timeout=8) as response:
        digest = "sha256:" + hashlib.sha256(response.read()).hexdigest()
        if response.headers.get("Docker-Content-Digest") != digest:
            raise ValueError("The image manifest did not match its digest")
    return f"{IMAGE}@{digest}"


def current_images():
    pod = json.loads(kubectl("get", WORKLOAD, "-o", "json"))["spec"]["template"]["spec"]
    images = {item["name"]: item["image"] for item in pod["containers"] + pod["initContainers"]}
    return {name: images[name] for name in ("ceivi-studio", "weights-bootstrap")}


def set_images(images):
    kubectl("set", "image", WORKLOAD, *(f"{name}={image}" for name, image in images.items()))


def check_health(url, revision=None):
    deadline = time.monotonic() + 28
    while True:
        try:
            probe = f"{url}?releaseCheck={time.time_ns()}"
            if url == PUBLIC_HEALTH:
                health = json.loads(run("/usr/bin/curl", "--fail", "--silent", "--show-error",
                                        "--max-time", "6", probe, timeout=8))
            else:
                health = json_url(probe)
            if (isinstance(health, dict) and health.get("status") == "ok" and health.get("device") == "cpu"
                    and health.get("authMode") == "off" and health.get("missing_required_models") == []
                    and (revision is None or health.get("revision") == revision)):
                return
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Production health check failed for {url}")
        time.sleep(2)


def verify_rollout(revision=None):
    kubectl("rollout", "status", WORKLOAD, "--timeout=120s", timeout=130)
    ip = kubectl("get", "svc/ceivi-studio", "-o", "jsonpath={.spec.clusterIP}").strip()
    check_health(f"http://{ip}:8000/api/health", revision)
    if revision is not None:
        check_health(PUBLIC_HEALTH, revision)


def write_state(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value))
    os.replace(temp, path)


def rollback(transaction):
    set_images(transaction["previous"])
    verify_rollout()
    write_state(REJECTED, transaction["image"])
    PENDING.unlink()
    print(f"Restored previous image after rejecting {transaction['image']}", flush=True)


def reconcile():
    if PENDING.exists():
        rollback(json.loads(PENDING.read_text()))
        return
    try:
        image = production_image()
    except URLError as error:
        if getattr(error, "code", None) == 404:
            print("Waiting for the first tested production image", flush=True)
            return
        raise
    previous = current_images()
    if all(value == image for value in previous.values()):
        return
    if REJECTED.exists() and json.loads(REJECTED.read_text()) == image:
        return

    print(f"Preloading {image}", flush=True)
    run(K3S, "crictl", "pull", image, timeout=420)
    details = json.loads(run(K3S, "crictl", "inspecti", image))
    labels = details["info"]["imageSpec"]["config"]["Labels"]
    revision = labels.get("org.opencontainers.image.revision", "")
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("The release image is missing a valid commit revision")
    if production_image() != image:
        print("A newer production image arrived during preload", flush=True)
        return

    transaction = {"image": image, "previous": previous}
    write_state(PENDING, transaction)
    try:
        set_images(dict.fromkeys(previous, image))
        verify_rollout(revision)
    except (RuntimeError, subprocess.SubprocessError):
        rollback(transaction)
        raise
    PENDING.unlink()
    print(f"Live at photo.ceivi.com: {revision} ({image})", flush=True)


if __name__ == "__main__":
    reconcile()
