#!/usr/bin/env python3
"""Per-replica timeline for a test run: collect_run.py RUN [--wait]  ->  results/<RUN>.csv + summary."""
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
KR = os.environ.get("COLLECT_KR", "kubectl")
NS = os.environ.get("COLLECT_NS", "default")
YEAR = 2026


def kr(*args):
    return subprocess.run([KR, "-n", NS, *args], capture_output=True, text=True).stdout


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def vllm_ts(line):
    m = re.search(r"INFO (\d\d)-(\d\d) (\d\d:\d\d:\d\d)", line)
    if m:
        return datetime.fromisoformat(f"{YEAR}-{m[1]}-{m[2]}T{m[3]}+00:00")


def pods(run):
    d = json.loads(kr("get", "pods", "-l",
                      f"nvidia.com/dynamo-graph-deployment-name={os.environ.get('COLLECT_DGD', 'cold-start-' + run)},nvidia.com/dynamo-component-type=worker",
                      "-o", "json"))
    return d["items"]


def parse(log):
    r = {}
    for line in log.splitlines():
        if "Loading safetensors using" in line or "Capturing CUDA" in line:
            continue
        t = vllm_ts(line)
        if "MxModelLoader starting" in line:
            r["loader_start"] = t
        elif "MX cold start" in line or "cold start election" in line or "cold-start" in line.lower() and "MX" in line:
            r.setdefault("election", line.split("] ", 1)[-1][:160])
        elif "No RDMA source available" in line and "Strategy rdma failed" in line:
            r["path"] = "storage"
        elif "RDMA transfer complete" in line or "Strategy rdma succeeded" in line:
            r["path"] = "rdma"
            r.setdefault("rdma_line", line.split("] ", 1)[-1][:160])
        elif "Attempting model streamer loading" in line:
            r["path"] = "s3"
        elif "InstantTensor weight loading complete" in line:
            r["path"] = r.get("path", "storage")
        elif "load_model() COMPLETE in" in line:
            r["load_end"] = t
            r["load_s"] = float(re.search(r"COMPLETE in ([\d.]+)s", line)[1])
        elif "Published P2P metadata" in line:
            r.setdefault("published", t)
        elif "torch.compile took" in line:
            r["compile_s"] = float(re.search(r"took ([\d.]+) s", line)[1])
    return r


def main():
    run = sys.argv[1]
    if "--wait" in sys.argv:
        while True:
            ps = pods(run)
            ready = sum(1 for p in ps if all(c.get("ready") for c in p["status"].get("containerStatuses", [{}])))
            print(f"{datetime.now(timezone.utc):%H:%M:%S} ready {ready}/{len(ps)}", flush=True)
            if ps and ready == len(ps):
                break
            time.sleep(30)
    ps = pods(run)
    os.makedirs(os.path.join(ROOT, "runs", run), exist_ok=True)
    rows = []
    for p in ps:
        name = p["metadata"]["name"]
        log = kr("logs", name)
        open(os.path.join(ROOT, "runs", run, name + ".log"), "w").write(log)
        r = parse(log)
        created = ts(p["metadata"]["creationTimestamp"])
        cond = {c["type"]: ts(c["lastTransitionTime"]) for c in p["status"].get("conditions", [])}
        cs = (p["status"].get("containerStatuses") or [{}])[0]
        ready = cond.get("Ready") if cs.get("ready") else None
        rel = lambda t: round((t - created).total_seconds()) if t else ""
        rows.append({"pod": name, "node": p["spec"].get("nodeName"), "restarts": cs.get("restartCount"),
                     "created": created.isoformat(), "path": r.get("path", ""),
                     "loader_start_s": rel(r.get("loader_start")), "load_s": r.get("load_s", ""),
                     "published_s": rel(r.get("published")), "compile_s": r.get("compile_s", ""),
                     "ready_s": rel(ready), "election": r.get("election", "")})
    rows.sort(key=lambda x: x["created"])
    out = os.path.join(ROOT, "results", f"{run}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    def stats(k):
        v = [x[k] for x in rows if x[k] != ""]
        return f"min {min(v)} p50 {statistics.median(v)} max {max(v)}" if v else "-"
    paths = {}
    for x in rows:
        paths[x["path"]] = paths.get(x["path"], 0) + 1
    print(f"{run}: n={len(rows)} paths={paths} restarts={sum(x['restarts'] or 0 for x in rows)}")
    for k in ("loader_start_s", "load_s", "published_s", "ready_s"):
        print(f"  {k}: {stats(k)}")
    el = {}
    for x in rows:
        el[x["election"][:90]] = el.get(x["election"][:90], 0) + 1
    print("  election:", el)
    print("  csv:", out)


if __name__ == "__main__":
    main()
