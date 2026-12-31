#!/usr/bin/env python3
"""addshim.py DGD.json: mount the Mooncake compatibility shim into the worker and put it on PYTHONPATH."""
import json, sys
p = sys.argv[1]; d = json.load(open(p))
for c in d["spec"]["components"]:
    if c["name"] != "aggregated":
        continue
    spec = c["podTemplate"]["spec"]; m = spec["containers"][0]
    spec.setdefault("volumes", []).append({"name": "mc-shim", "configMap": {"name": "mx-mc-shim"}})
    m.setdefault("volumeMounts", []).append({"name": "mc-shim", "mountPath": "/opt/mxshim", "readOnly": True})
    m["env"].append({"name": "PYTHONPATH", "value": "/opt/mxshim"})
json.dump(d, open(p, "w"), indent=1)
