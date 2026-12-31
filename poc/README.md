# Batch cold-start POC (RFCs #1142, #1143, #1144)

Prototype code behind three RFCs for faster batch cold starts. This is a proof of concept on top of
`release/0.9.0` (5a1007bc), not a proposed merge. Test results are not included.

## RFC parts and where they are

| RFC | Part | Where |
|---|---|---|
| #1142 Kubernetes backend at scale | Donor leases on `coordination.k8s.io` Lease objects | commit `c176521b` |
| #1142 | Watch-backed cache for `ModelMetadata` reads (`MX_K8S_WATCH_CACHE`, on unless `0`/`false`/`off`) | commit `8a8322ee` |
| #1142 | Heartbeats read from the watch cache; unchanged heartbeats written at most every `MX_K8S_HEARTBEAT_COALESCE_SECS` (default 45) | commit `acbcf50d` |
| #1142 | RBAC for leases and the watch, as applied in the test namespace | `manifests/lease-rbac.yaml`, `manifests/watch-rbac.yaml`; the leases rule is also in `helm/templates/rbac.yaml` |
| #1143 Coordinated cold start | `MX_WEIGHTS_READY=loaded` weight-readiness gate, so followers of an elected donor pull weights before the donor's engine finishes initializing | commit `a5321284` (client) |
| #1143 | Mooncake `soft_pin_action` compatibility fix (upstream as #1141) | commit `a5321284` (client) |
| #1143 | Election of one donor per topology domain | stock `MX_P2P_COLD_START` with donor leases; no new code |
| #1143 | Tree fan-out from the first loaded replicas | not built; see the last section |
| #1144 Striped load | Load-strategy plugin: each of N replicas reads 1/N of the checkpoint from storage and gets the rest from its peers over RDMA (NIXL) | `striped/mx_plugin_striped.py` |
| #1144 | Earlier pre-launch versions of the same idea, run before vLLM starts: peer exchange over Mooncake TCP, then over NIXL | `striped/striped_prefetch.py`, `striped/striped_prefetch_nixl.py` |
| Test harness | Compiled-artifact cache on a Mooncake master and store | `manifests/mooncake.yaml`, `manifests/mooncake-store.yaml` |
| Test harness | Mooncake 0.3.13 compatibility shim for the stock client image (on `PYTHONPATH`) | `shim/sitecustomize.py` |
| Test harness | Pre-seeded vLLM model-info cache | `modelinfos/` |
| Test harness | DGD JSON edits, a per-replica timeline collector, server metrics, the heartbeat measurement | `tools/` |

## What was tested

Runs served Qwen3-30B-A3B-Instruct-2507-FP8 (TP1) with vLLM and `--load-format mx` on p5e or p5 nodes. The
exceptions are `imm1`, `imc4` and `imp4` (MiniMax-M2.5, TP8) and `mp4a` (MiniMax-M2.5, TP8 PP2 across two
nodes). All runs set `MX_NIXL_BACKEND=LIBFABRIC`, `MODEL_EXPRESS_NO_SHARED_STORAGE=1`,
`MX_COLD_START_FORMAT=safetensors`, `MX_P2P_TOPOLOGY_DOMAIN=zone` and `MX_P2P_TOPOLOGY_ENFORCEMENT=required`.
Every server ran with `MX_METADATA_BACKEND=kubernetes`.

Client images:
- **stock**: the MX 0.9.0 client (upstream `release/0.9.0` `668bd7d0` plus #907, #963, #1008 and #1049) in a
  vLLM 0.31.0 runtime image. This client code is not on this branch.
- **053893d0**: the client from commit `053893d0` on `5a1007bc`. Its `modelexpress_client` tree is identical
  to the one at `a5321284` on this branch.

Server commits: `e7f99790`, `4592b886` and `bd99e574` are the tested commits; their trees are identical to
`c176521b`, `8a8322ee` and `acbcf50d` on this branch. "Mooncake artifacts" means `MX_ARTIFACT_TRANSFER=1` with
`MX_ARTIFACT_BACKEND=mooncake`.

| Run group | Server values file; server commit | Client | Plugin or pre-launch file | Settings beyond the common ones |
|---|---|---|---|---|
| r1-r5, l1, s1 | `test-mx-values.yaml`; MX 0.8.0 release server | stock | none | r5: `MX_P2P_COLD_START=1`; l1: `MX_INSTANT_TENSOR=0`, runai streamer |
| r5b | `test-mx090-values.yaml`; `5a1007bc` | stock | none | `MX_P2P_COLD_START=1` |
| r6s, r6, r7, r8 | `test-mxlease-values.yaml`; `e7f99790` | stock | none | `MX_P2P_COLD_START=1` |
| a1, a2, w1, c8 | `test-mxlease-values.yaml`; `e7f99790` | stock | none | `MX_ARTIFACT_TRANSFER=1` (nixl artifacts); c8 also `MX_P2P_COLD_START=1` |
| m1, m8 | `test-mxlease-values.yaml`; `e7f99790` | stock + `shim/` | none | Mooncake artifacts; m8 also `MX_P2P_COLD_START=1` |
| m1b, g8 | `test-mxlease-values.yaml`; `e7f99790` | 053893d0 | none | Mooncake artifacts; g8 also `MX_P2P_COLD_START=1`, `MX_WEIGHTS_READY=loaded` |
| st8, st8b | `test-mxlease-values.yaml`; `e7f99790` | 053893d0 | `tested/striped_prefetch-d87b02b885a2.py` | Mooncake artifacts; `STRIPE_N=8` |
| st64 | same | 053893d0 | `striped_prefetch.py` | Mooncake artifacts; `STRIPE_N=64` |
| st8n | same | 053893d0 | `tested/striped_prefetch_nixl-e2741e4a62c7.py` | Mooncake artifacts; `STRIPE_N=8` |
| st64n | same | 053893d0 | `tested/striped_prefetch_nixl-78624b00e4c2.py` | Mooncake artifacts; `STRIPE_N=64` |
| st64p | same | 053893d0 | `tested/striped_prefetch_nixl-bc5bd414fdf0.py` | Mooncake artifacts; `STRIPE_N=64` |
| st64q | same | 053893d0 | `tested/striped_prefetch_nixl-cfeb6441daa4.py` | Mooncake artifacts; `STRIPE_N=64` |
| st64r | same | 053893d0 | `striped_prefetch_nixl.py` | Mooncake artifacts; `STRIPE_N=64`, `STRIPE_READY_FLAG` |
| pl8 | `test-mxlease-values.yaml`; `e7f99790` | 053893d0 | `tested/mx_plugin_striped-d003d7481750.py` | Mooncake artifacts; `MX_LOAD_PLUGIN=striped`, `MX_LOAD_PLUGIN_BEFORE=instant_tensor`, `MX_STRIPED_GROUP_SIZE=8` |
| pl64 | same | 053893d0 | `tested/mx_plugin_striped-2a636239634e.py` | as pl8, group size 64 |
| pl64b | same | 053893d0 | `tested/mx_plugin_striped-47bc48cd92a5.py` | as pl8, group size 64 |
| pl64c | same | 053893d0 | `tested/mx_plugin_striped-9204545cf667.py` | as pl8, group size 64 |
| pl64w | `test-mxwatch-values.yaml`; `4592b886` | 053893d0 | `tested/mx_plugin_striped-9204545cf667.py` | as pl8, group size 64 |
| pl8mi | `test-mxwatch-values.yaml`; `4592b886` | 053893d0 | `tested/mx_plugin_striped-9204545cf667.py` | as pl8, plus `modelinfos/` |
| hb16 | `test-mxhb-values.yaml`, then `test-mxhb-nocoalesce-values.yaml` partway through (`tools/hb_measure.sh`); `bd99e574` | stock | none | 16 replicas |
| q1 | `test-mxhb-nocoalesce-values.yaml`; `bd99e574` | stock | none | none |
| ps8a | `test-mxhb-nocoalesce-values.yaml`; `bd99e574` | 053893d0 | `tested/mx_plugin_striped-997acb05aa97.py` | as pl8, plus `MX_WEIGHTS_READY=loaded` |
| ps8b, ps8c | same | 053893d0 | `tested/mx_plugin_striped-6c7536ea6a84.py` | as ps8a |
| ps8d | same | 053893d0 | `mx_plugin_striped.py` | as ps8a |
| mm8a, mm8b | same | 053893d0 | `mx_plugin_striped.py` | as ps8a, plus `MX_STRIPED_RECV_WINDOW_MB=2048`, `MX_STRIPED_RECV_WINDOWS=2` |
| mp4a | same | 053893d0 | `mx_plugin_striped.py` | as mm8a; 4 replicas of 2 nodes each |
| i1, i8 | `test-mx-values.yaml`; MX 0.8.0 release server (second region) | stock | none | none |
| ic1, ic8, ic8m, imm1, imc4 | `test-mxhb-values.yaml`; `bd99e574` (second region) | 053893d0 | none | Mooncake artifacts; ic8m also `modelinfos/` |
| ip8 | same | 053893d0 | `mx_plugin_striped.py` | as pl8, plus `modelinfos/` |
| imp4 | same | 053893d0 | `mx_plugin_striped.py` | as pl8, group size 4, `MX_STRIPED_RECV_WINDOW_MB=2048`, `MX_STRIPED_RECV_WINDOWS=2` |

Each server image was built from its server commit alone, and the 053893d0 client image from its client commit
alone. The combined tree at `a5321284` was never built or run as one image.

## How to run

1. Build a server image from the commit under test and install the chart with the matching values file from
   `manifests/`, filling in the `<registry>`, `<repository>` and node placeholders. The values files were written
   for an internal copy of the 0.8.0 chart, so check their keys against `helm/` first. Apply
   `manifests/lease-rbac.yaml` and `manifests/watch-rbac.yaml` in the server namespace (`mx-test` here).
2. For Mooncake artifacts, apply `manifests/mooncake.yaml` and `manifests/mooncake-store.yaml`. On the workers set
   `MX_ARTIFACT_BACKEND=mooncake`, `MX_MC_MASTER_SERVER`, `MX_MC_METADATA_ADDR` and `MX_MC_PROTOCOL=tcp`.
3. Start from a DynamoGraphDeployment JSON whose worker component is named `aggregated`, and edit it with the
   scripts in `tools/`:
   - `addplugin.py DGD.json N` mounts the `mx-striped-plugin` ConfigMap and turns the plugin on;
   - `addstripe.py DGD.json N GROUP [script]` runs a pre-launch prefetch from the `mx-striped-prefetch` ConfigMap;
   - `addshim.py`, `addmodelinfos.py` and `drop_scheduler.py` add the shim and the model-info cache, and drop a custom scheduler.

   Create each ConfigMap from the file listed for the run, for example
   `kubectl create configmap mx-striped-plugin --from-file=mx_plugin_striped.py=striped/tested/mx_plugin_striped-9204545cf667.py`.
4. `tools/collect_run.py RUN --wait` waits for the replicas and writes a per-replica timeline. It reads
   `COLLECT_NS` (default `default`) and `COLLECT_DGD` (default `cold-start-RUN`).

### Striped-load plugin settings

The plugin uses the client's plugin hook; no image change is needed.

1. Make the file available in the worker container as `/opt/modelexpress/plugins/mx_plugin_striped.py`, or point
   `MX_PLUGIN_DIR` at its directory.
2. Set `MX_LOAD_PLUGIN=striped` and `MX_STRIPED_GROUP_SIZE=<replicas in the burst>`, and run vLLM with
   `--load-format mx`. The strategy runs after `rdma` and before the native storage loaders.
3. Give the pod shared memory at least the size of the checkpoint (staging is in `/dev/shm`).
4. Donor leases must be available on the metadata backend: the Redis backend, or the Kubernetes backend from this branch.

Other settings, with defaults: `MX_STRIPED_GROUP_TAG` (empty; a suffix that keeps repeated bursts apart),
`MX_STRIPED_STAGING` (`/dev/shm/mx-striped`), `MX_STRIPED_STRAGGLER_SECS` (45), `MX_STRIPED_SERVE_SECS` (180),
`MX_STRIPED_THREADS` (8), `MX_STRIPED_TIMEOUT_SECS` (1800), `MX_STRIPED_RECV_WINDOW_MB` (4096) and
`MX_STRIPED_RECV_WINDOWS` (4).

## Provenance and what is not included

- `striped/mx_plugin_striped.py`, `striped_prefetch.py` and `striped_prefetch_nixl.py` are the files as they stood
  after the last run. Each file in `striped/tested/` is named `<file>-<sha256 prefix>.py` and was rebuilt by
  replaying the recorded edits in order, taking the content at each ConfigMap update. Replaying to the end
  reproduces the final files byte for byte. The intermediate versions cannot be checked against the cluster,
  because those ConfigMaps have since been replaced. Each run used the version loaded last before it started.
- One plugin version (`8970b7dbf29e`) was loaded and then replaced about a minute later, before any run started.
  It is left out.
- Tree fan-out (#1143) was not implemented. No commit or file in this POC contains it.
- Left out: the DGD generators and their base DGD, which an internal control plane rendered with internal labels,
  images and volumes; the kubeconfig wrappers; the S3 read probes and EFS/Mooncake probe pods; per-region copies
  of the manifests; the test plan and results.
- The test images were deleted from their registry after the runs. The image-to-commit mapping above rests on the
  image tags, which name the commit each image was built from.
