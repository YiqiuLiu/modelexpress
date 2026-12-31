#!/bin/bash
# Two 5-minute windows of server read/write counters for 16 Ready replicas: coalescing on, then off.
# Set MX_CHART to the modelexpress Helm chart and run from the directory holding tools/ and manifests/.
H="${HELM:-helm}"; K="${KUBECTL:-kubectl}"; NS="${MX_NS:-mx-test}"
timeout 1500 python3 tools/collect_run.py hb16 --wait > runs/hb16.collect 2>&1
snap() { $K -n "$NS" logs deploy/modelexpress | grep "ModelMetadata reads" | tail -1 | sed -E 's/^.*reads: //'; }
sleep 40; echo "on  start $(date -u +%T) $(snap)"; sleep 300; echo "on  end   $(date -u +%T) $(snap)"
$H upgrade modelexpress "$MX_CHART" -n "$NS" -f manifests/test-mxhb-nocoalesce-values.yaml >/dev/null 2>&1
sleep 75; echo "off start $(date -u +%T) $(snap)"; sleep 300; echo "off end   $(date -u +%T) $(snap)"
