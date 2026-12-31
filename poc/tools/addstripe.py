#!/usr/bin/env python3
"""addstripe.py DGD.json N GROUP: run the striped prefetch before vLLM and load from /dev/shm/q."""
import json, sys
p, n, group = sys.argv[1], sys.argv[2], sys.argv[3]
script = sys.argv[4] if len(sys.argv) > 4 else "striped_prefetch.py"
SRC = "/modelcache/Qwen3-30B-A3B-Instruct-2507-FP8"
M = "mc-master.mooncake.svc.cluster.local"
d = json.load(open(p))
for c in d["spec"]["components"]:
    if c["name"] != "aggregated":
        continue
    spec = c["podTemplate"]["spec"]; m = spec["containers"][0]
    spec.setdefault("volumes", []).append({"name": "stripe", "configMap": {"name": "mx-striped-prefetch"}})
    m.setdefault("volumeMounts", []).append({"name": "stripe", "mountPath": "/opt/stripe", "readOnly": True})
    m["env"] += [{"name": "POD_IP", "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}}},
                 {"name": "STRIPE_SRC", "value": SRC}, {"name": "STRIPE_DEST", "value": "/dev/shm/q"},
                 {"name": "STRIPE_N", "value": n}, {"name": "STRIPE_GROUP", "value": group},
                 {"name": "STRIPE_MX", "value": "modelexpress.mx-test.svc.cluster.local:8001"},
                 {"name": "MC_MASTER", "value": f"{M}:50051"}, {"name": "MC_META", "value": f"http://{M}:8080/metadata"},
                 {"name": "MX_MODEL_NAME_OVERRIDE", "value": SRC}]
    for vm in m["volumeMounts"]:
        if vm["name"] == "modelcache-pvc":
            vm["mountPath"] = "/mnt/efs"
    spec["volumes"].append({"name": "stripe-dest", "emptyDir": {"medium": "Memory", "sizeLimit": "40Gi"}})
    m["volumeMounts"].append({"name": "stripe-dest", "mountPath": SRC})
    m["env"] = [e for e in m["env"] if e["name"] not in ("STRIPE_SRC", "STRIPE_DEST", "MX_MODEL_NAME_OVERRIDE")]
    m["env"] += [{"name": "STRIPE_SRC", "value": "/mnt/efs/" + SRC.split("/")[-1]}, {"name": "STRIPE_DEST", "value": SRC}]
    args = list(m["args"])
    m["command"] = ["bash", "-c"]
    m["args"] = [f"python3 /opt/stripe/{script} && exec python3 -m dynamo.vllm " + " ".join(args)]
json.dump(d, open(p, "w"), indent=1)
