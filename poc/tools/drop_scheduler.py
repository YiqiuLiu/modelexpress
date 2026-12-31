#!/usr/bin/env python3
"""drop_scheduler.py DGD.json: remove a custom schedulerName so the default scheduler places the pods."""
import json, sys
p = sys.argv[1]; d = json.load(open(p))
for c in d["spec"]["components"]:
    c["podTemplate"]["spec"].pop("schedulerName", None)
json.dump(d, open(p, "w"), indent=1)
