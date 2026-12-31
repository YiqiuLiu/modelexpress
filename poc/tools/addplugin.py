#!/usr/bin/env python3
"""addplugin.py DGD.json N: mount the striped load plugin and enable it for the worker."""
import json, sys
p, n = sys.argv[1], sys.argv[2]
d = json.load(open(p))
for c in d["spec"]["components"]:
    if c["name"] != "aggregated":
        continue
    spec = c["podTemplate"]["spec"]; m = spec["containers"][0]
    spec.setdefault("volumes", []).append({"name": "mx-plugin", "configMap": {"name": "mx-striped-plugin"}})
    m.setdefault("volumeMounts", []).append({"name": "mx-plugin", "mountPath": "/opt/modelexpress/plugins", "readOnly": True})
    m["env"] += [{"name": "MX_LOAD_PLUGIN", "value": "striped"}, {"name": "MX_LOAD_PLUGIN_BEFORE", "value": "instant_tensor"},
                 {"name": "MX_STRIPED_GROUP_SIZE", "value": n}]
json.dump(d, open(p, "w"), indent=1)
