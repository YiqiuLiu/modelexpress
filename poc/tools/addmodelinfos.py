#!/usr/bin/env python3
"""addmodelinfos.py DGD.json: pre-seed vLLM's model-info cache in the worker."""
import json, sys
p = sys.argv[1]; d = json.load(open(p))
for c in d["spec"]["components"]:
    if c["name"] != "aggregated":
        continue
    spec = c["podTemplate"]["spec"]; m = spec["containers"][0]
    spec.setdefault("volumes", []).append({"name": "modelinfos", "configMap": {"name": "mx-modelinfos"}})
    m.setdefault("volumeMounts", []).append({"name": "modelinfos", "mountPath": "/opt/modelinfos", "readOnly": True})
    seed = "mkdir -p $HOME/.cache/vllm/modelinfos && cp /opt/modelinfos/*.json $HOME/.cache/vllm/modelinfos/ && "
    if m.get("command") == ["bash", "-c"]:
        m["args"] = [seed + m["args"][0]]
    else:
        m["args"] = [seed + "exec " + " ".join(m.get("command", ["python3", "-m", "dynamo.vllm"])) + " " + " ".join(m["args"])]
        m["command"] = ["bash", "-c"]
json.dump(d, open(p, "w"), indent=1)
