from vitoxic.pipeline.k8s_train import build_job, job_name


def test_job_name_is_dns_safe():
    name = job_name("qwen1.5b-b3-20261124-043949")
    assert name == "train-qwen1-5b-b3-20261124-043949"
    assert len(job_name("x" * 200)) <= 63


def test_job_requests_gpu_and_passes_overrides():
    job = build_job("v2", ["data.batches_upto=3"], image="img:tag")
    pod = job["spec"]["template"]["spec"]
    c = pod["containers"][0]
    assert pod["runtimeClassName"] == "nvidia" and pod["restartPolicy"] == "Never"
    assert c["resources"]["limits"]["nvidia.com/gpu"] == 1
    assert c["args"] == ["train.run_id=v2", "data.batches_upto=3"] and c["image"] == "img:tag"
    mounts = {m["mountPath"]: m for m in c["volumeMounts"]}
    assert mounts["/workspace/data"]["readOnly"] and not mounts["/workspace/models"].get("readOnly")
    assert job["spec"]["backoffLimit"] == 0


def test_latest_tag_always_pulls():
    job = build_job("v3", [], image="ghcr.io/x/vitoxic-train:latest")
    assert job["spec"]["template"]["spec"]["containers"][0]["imagePullPolicy"] == "Always"
