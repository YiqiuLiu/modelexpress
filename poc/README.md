# Batch cold-start POC (RFCs #1142, #1143, #1144)

Prototype code behind three RFCs for faster batch cold starts. This is a proof of concept on top of
`release/0.9.0` (5a1007bc), not a proposed merge.

| RFC | What | Where |
|---|---|---|
| #1142 Kubernetes backend at scale | Donor leases on `coordination.k8s.io` Lease objects; a watch-backed cache for `ModelMetadata` reads (`MX_K8S_WATCH_CACHE`); heartbeat write coalescing (`MX_K8S_HEARTBEAT_COALESCE_SECS`, default 45) | server commits on this branch |
| #1143 Coordinated cold start | `MX_WEIGHTS_READY=loaded`: a weight-readiness gate, so followers of an elected donor pull weights before the donor's engine finishes initializing. Also a Mooncake `soft_pin_action` compatibility fix (upstream as #1141). | client commit on this branch |
| #1144 Striped load | A load-strategy plugin: the N replicas of a burst each read 1/N of the checkpoint from storage and exchange the rest over RDMA (NIXL) | `striped/mx_plugin_striped.py` |

## Loading the striped-load plugin

The plugin uses the client's plugin hook; no image change is needed.

1. Make the file available in the worker container as `/opt/modelexpress/plugins/mx_plugin_striped.py` (for example
   from a ConfigMap), or point `MX_PLUGIN_DIR` at its directory.
2. Set `MX_LOAD_PLUGIN=striped` and `MX_STRIPED_GROUP_SIZE=<replicas in the burst>`, and run vLLM with
   `--load-format mx`. The strategy runs after `rdma` and before the native storage loaders.
3. Give the pod a shared-memory size at least the checkpoint size (staging is in `/dev/shm`).
4. Donor leases must be available on the metadata backend: the Redis backend, or the Kubernetes backend from this branch.

Other settings: `MX_STRIPED_STAGING` (default `/dev/shm/mx-striped`), `MX_STRIPED_STRAGGLER_SECS` (45),
`MX_STRIPED_SERVE_SECS` (180), `MX_STRIPED_RECV_WINDOW_MB` / `MX_STRIPED_RECV_WINDOWS` (4096 / 4).
