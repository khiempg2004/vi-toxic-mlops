"""Chạy huấn luyện LoRA dưới dạng Kubernetes Job (GPU được scheduler cấp qua nvidia.com/gpu).

Ví dụ:
  python -m vitoxic.pipeline.k8s_train --run-id v2 data.batches_upto=3
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

NAMESPACE = os.environ.get("VITOXIC_NAMESPACE", "vitoxic")
REPO_DIR = os.environ.get("VITOXIC_HOST_REPO", "/home/ubuntu/vi-toxic-mlops")
HF_CACHE = os.environ.get("VITOXIC_HOST_HF_CACHE", "/home/ubuntu/.cache/huggingface")
# Image train do CI push lên GHCR cùng tag commit với vitoxic-api (xem resolve_train_image).
TRAIN_IMAGE = os.environ.get("VITOXIC_TRAIN_IMAGE", "")


def job_name(run_id: str) -> str:
    name = re.sub(r"[^a-z0-9-]", "-", f"train-{run_id}".lower()).strip("-")
    return name[:63].rstrip("-")


def resolve_train_image() -> str:
    """Image train cùng commit với API đang chạy (ArgoCD đã triển khai), để code train khớp code phục vụ."""
    if TRAIN_IMAGE:
        return TRAIN_IMAGE
    try:
        api_image = _kubectl(
            "get", "deploy", "api", "-n", NAMESPACE, "-o", "jsonpath={.spec.template.spec.containers[0].image}"
        ).stdout.strip()
    except subprocess.CalledProcessError:
        api_image = ""
    if "/vitoxic-api:" in api_image:
        return api_image.replace("/vitoxic-api:", "/vitoxic-train:")
    return "ghcr.io/khiempg2004/vitoxic-train:latest"


def build_job(run_id: str, overrides: list[str], image: str) -> dict:
    def host(path: str, kind: str = "Directory") -> dict:
        return {"hostPath": {"path": path, "type": kind}}

    secret_env = [
        {"name": key, "valueFrom": {"secretKeyRef": {"name": "vitoxic-secrets", "key": key, "optional": True}}}
        for key in ("HF_TOKEN", "WANDB_API_KEY")
    ]
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": job_name(run_id),
            "namespace": NAMESPACE,
            "labels": {"app": "train", "app.kubernetes.io/part-of": "vitoxic"},
            "annotations": {"vitoxic/run-id": run_id},
        },
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 7 * 24 * 3600,
            "template": {
                "metadata": {"labels": {"app": "train"}},
                "spec": {
                    "restartPolicy": "Never",
                    "runtimeClassName": "nvidia",
                    "securityContext": {"runAsUser": 1000, "runAsGroup": 1000},
                    "containers": [
                        {
                            "name": "train",
                            "image": image,
                            "imagePullPolicy": "Always" if image.endswith(":latest") else "IfNotPresent",
                            "workingDir": "/workspace",
                            "command": ["python", "-m", "vitoxic.train_lora"],
                            "args": [f"train.run_id={run_id}", *overrides],
                            "env": [
                                {"name": "HOME", "value": "/tmp"},
                                {"name": "HF_HOME", "value": "/cache/huggingface"},
                                {"name": "VITOXIC_ROOT", "value": "/workspace"},
                                {"name": "WANDB_PROJECT", "value": "vi-toxic-mlops"},
                                *secret_env,
                            ],
                            "resources": {
                                "requests": {"cpu": "4", "memory": "16Gi"},
                                "limits": {"nvidia.com/gpu": 1},
                            },
                            "volumeMounts": [
                                {"name": "data", "mountPath": "/workspace/data", "readOnly": True},
                                {"name": "models", "mountPath": "/workspace/models"},
                                {"name": "configs", "mountPath": "/workspace/configs", "readOnly": True},
                                {"name": "hf-cache", "mountPath": "/cache/huggingface"},
                                {"name": "dshm", "mountPath": "/dev/shm"},
                            ],
                        }
                    ],
                    "volumes": [
                        {"name": "data", **host(f"{REPO_DIR}/data")},
                        {"name": "models", **host(f"{REPO_DIR}/models", "DirectoryOrCreate")},
                        {"name": "configs", **host(f"{REPO_DIR}/configs")},
                        {"name": "hf-cache", **host(HF_CACHE, "DirectoryOrCreate")},
                        {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "8Gi"}},
                    ],
                },
            },
        },
    }


def _kubectl(*args: str, input_: str | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["kubectl", *args], input=input_, text=True, capture_output=True, check=check)


def job_status(name: str) -> str:
    out = _kubectl("get", "job", name, "-n", NAMESPACE, "-o", "json").stdout
    st = json.loads(out).get("status", {})
    if st.get("succeeded"):
        return "succeeded"
    if st.get("failed"):
        return "failed"
    return "running"


def run(run_id: str, overrides: list[str], timeout_s: int = 6 * 3600) -> None:
    name = job_name(run_id)
    job = build_job(run_id, overrides, resolve_train_image())
    print(f"Tạo Job {NAMESPACE}/{name} (image {job['spec']['template']['spec']['containers'][0]['image']})")
    _kubectl("delete", "job", name, "-n", NAMESPACE, "--ignore-not-found", "--wait=true")
    _kubectl("create", "-f", "-", input_=json.dumps(job))

    # Đợi pod chạy rồi stream log (kubectl logs -f kết thúc khi container dừng).
    subprocess.run(
        ["kubectl", "logs", "-f", f"job/{name}", "-n", NAMESPACE, "--pod-running-timeout=30m"], check=False
    )
    deadline = time.time() + timeout_s
    while (status := job_status(name)) == "running":
        if time.time() > deadline:
            raise TimeoutError(f"Job {name} quá {timeout_s}s")
        time.sleep(10)
    if status != "succeeded":
        raise RuntimeError(f"Job {name} thất bại. Xem: kubectl describe job/{name} -n {NAMESPACE}")
    print(f"Job {name} hoàn thành")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--dry-run", action="store_true", help="Chỉ in manifest Job")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    if args.dry_run:
        json.dump(build_job(args.run_id, args.overrides, resolve_train_image()), sys.stdout, indent=2)
        return
    run(args.run_id, args.overrides)


if __name__ == "__main__":
    main()
