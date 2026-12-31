// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kubernetes CRD backend for P2P model metadata storage.
//!
//! Uses ModelMetadata CRD and ConfigMaps for tensor descriptors.

use super::{
    ArtifactSourceMetadataRecord, MetadataBackend, MetadataResult, ModelMetadataRecord,
    TensorRecord, WorkerRecord,
};
use crate::backend_config::KubernetesOptions;
use crate::metrics::backend::BackendMetrics;
use crate::p2p::k8s_types::{
    ArtifactSourceStatus, ModelMetadata, ModelMetadataSpec, TensorDescriptorJson, WorkerStatus,
};
use async_trait::async_trait;
use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
use futures::StreamExt;
use k8s_openapi::{
    api::{
        coordination::v1::{Lease, LeaseSpec},
        core::v1::ConfigMap,
    },
    apimachinery::pkg::apis::meta::v1::{MicroTime, OwnerReference},
    jiff::{SignedDuration, Timestamp},
};
use kube::{
    Client,
    api::{Api, DeleteParams, ListParams, Patch, PatchParams, PostParams, Preconditions},
    runtime::{WatchStreamExt, reflector, watcher},
};
use modelexpress_common::grpc::p2p::{SourceIdentity, SourceStatus, WorkerMetadata};
use serde_json::json;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use tracing::{debug, info, warn};

const SOURCE_ID_LABEL: &str = "modelexpress.nvidia.com/mx-source-id";
const DONOR_LEASE_PREFIX: &str = "mx-donor-";
/// The 63-character object-name limit minus the prefix.
const DONOR_LEASE_KEY_MAX: usize = 54;
/// Smallest `source_load` change a coalesced heartbeat may hide.
const HEARTBEAT_LOAD_EPSILON: f32 = 0.05;

fn donor_lease_name(compatibility_key: &str, owner_token: &str) -> MetadataResult<String> {
    if compatibility_key.is_empty() || owner_token.is_empty() {
        return Err("donor lease compatibility key and owner token must not be empty".into());
    }
    let valid = compatibility_key.len() <= DONOR_LEASE_KEY_MAX
        && compatibility_key
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
    if !valid || compatibility_key.ends_with('-') {
        return Err(format!("invalid donor lease compatibility key '{compatibility_key}'").into());
    }
    Ok(format!("{DONOR_LEASE_PREFIX}{compatibility_key}"))
}

fn donor_lease_seconds(duration: Duration) -> MetadataResult<i32> {
    let secs = duration
        .as_secs()
        .saturating_add(u64::from(duration.subsec_nanos() > 0));
    match i32::try_from(secs) {
        Ok(secs) if secs > 0 => Ok(secs),
        _ => Err("donor lease duration must be between 1 s and i32::MAX s".into()),
    }
}

/// A lease with no holder, no renew time or no duration counts as expired, so a
/// half-written object can always be taken over.
fn donor_lease_expired(spec: &LeaseSpec, now: Timestamp) -> bool {
    let (Some(_), Some(renewed), Some(secs)) = (
        spec.holder_identity.as_deref().filter(|h| !h.is_empty()),
        spec.renew_time.as_ref().or(spec.acquire_time.as_ref()),
        spec.lease_duration_seconds,
    ) else {
        return true;
    };
    match renewed
        .0
        .checked_add(SignedDuration::from_secs(i64::from(secs)))
    {
        Ok(expiry) => expiry <= now,
        Err(_) => false,
    }
}

fn donor_lease_held_by(spec: &LeaseSpec, owner_token: &str, now: Timestamp) -> bool {
    spec.holder_identity.as_deref() == Some(owner_token) && !donor_lease_expired(spec, now)
}

fn donor_lease_spec(owner_token: &str, secs: i32, now: Timestamp, transitions: i32) -> LeaseSpec {
    LeaseSpec {
        holder_identity: Some(owner_token.to_string()),
        lease_duration_seconds: Some(secs),
        acquire_time: Some(MicroTime(now)),
        renew_time: Some(MicroTime(now)),
        lease_transitions: Some(transitions),
        ..Default::default()
    }
}

/// Another caller changed or removed the object between our read and write.
fn lost_race(err: &kube::Error) -> bool {
    matches!(err, kube::Error::Api(e) if e.code == 409 || e.code == 404)
}

fn rfc3339_millis(ts: Option<&str>) -> Option<i64> {
    ts.and_then(|ts| chrono::DateTime::parse_from_rfc3339(ts).ok())
        .map(|dt| dt.timestamp_millis())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeartbeatWrite {
    Write,
    Coalesce,
    OutOfOrder,
}

impl HeartbeatWrite {
    fn label(self) -> &'static str {
        match self {
            Self::Write => "written",
            Self::Coalesce => "coalesced",
            Self::OutOfOrder => "out_of_order",
        }
    }
}

/// Whether a heartbeat must be written over `stored`. One older than the stored
/// status is dropped, as the Redis backend does, so a delayed heartbeat handled
/// by another server replica cannot overwrite a newer one.
fn heartbeat_write(
    stored: &WorkerStatus,
    status_name: &str,
    updated_at: i64,
    source_load: Option<f32>,
    coalesce: Duration,
) -> HeartbeatWrite {
    let Some(last_ms) = rfc3339_millis(stored.updated_at.as_deref()) else {
        return HeartbeatWrite::Write;
    };
    if last_ms > updated_at {
        return HeartbeatWrite::OutOfOrder;
    }
    let load_same = match (stored.source_load, source_load) {
        (Some(a), Some(b)) => (a - b).abs() < HEARTBEAT_LOAD_EPSILON,
        (None, None) => true,
        _ => false,
    };
    let coalesce_ms = i64::try_from(coalesce.as_millis()).unwrap_or(i64::MAX);
    if stored.status == status_name && load_same && updated_at.saturating_sub(last_ms) < coalesce_ms
    {
        HeartbeatWrite::Coalesce
    } else {
        HeartbeatWrite::Write
    }
}

struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Reflector over the namespace's `ModelMetadata` objects. `synced` is false
/// until a full list has been applied, and again while a re-list runs.
struct WatchCache {
    store: reflector::Store<ModelMetadata>,
    synced: Arc<AtomicBool>,
    _task: Option<AbortOnDrop>,
}

impl WatchCache {
    fn start(api: Api<ModelMetadata>, namespace: &str) -> Self {
        let (store, writer) = reflector::store();
        let synced = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&synced);
        let namespace = namespace.to_string();
        let task = tokio::spawn(async move {
            let mut events = std::pin::pin!(
                reflector(writer, watcher(api, watcher::Config::default())).default_backoff()
            );
            let mut warned = false;
            while let Some(event) = events.next().await {
                Self::track(&flag, &event, &mut warned, &namespace);
            }
        });
        Self {
            store,
            synced,
            _task: Some(AbortOnDrop(task)),
        }
    }

    fn track(
        synced: &AtomicBool,
        event: &Result<watcher::Event<ModelMetadata>, watcher::Error>,
        warned: &mut bool,
        namespace: &str,
    ) {
        match event {
            Ok(watcher::Event::Init) => synced.store(false, Ordering::Release),
            Ok(watcher::Event::InitDone) => {
                if !synced.swap(true, Ordering::AcqRel) {
                    info!("ModelMetadata watch cache synced in namespace '{namespace}'");
                }
                *warned = false;
            }
            Ok(_) => {}
            Err(e) if !*warned => {
                warn!(
                    "ModelMetadata watch in namespace '{namespace}' failed: {e}; \
                     reads go to the API server until it has synced (needs list and watch on modelmetadatas)"
                );
                *warned = true;
            }
            Err(e) => debug!("ModelMetadata watch error: {e}"),
        }
    }

    fn ready(&self) -> Option<&reflector::Store<ModelMetadata>> {
        self.synced.load(Ordering::Acquire).then_some(&self.store)
    }
}

/// Read and heartbeat counts since the last activity log line.
#[derive(Default)]
struct ActivityCounts {
    api_reads: AtomicU64,
    cache_reads: AtomicU64,
    written: AtomicU64,
    coalesced: AtomicU64,
    out_of_order: AtomicU64,
}

impl ActivityCounts {
    const LOG_INTERVAL: Duration = Duration::from_secs(30);

    fn heartbeat(&self, decision: HeartbeatWrite) -> &AtomicU64 {
        match decision {
            HeartbeatWrite::Write => &self.written,
            HeartbeatWrite::Coalesce => &self.coalesced,
            HeartbeatWrite::OutOfOrder => &self.out_of_order,
        }
    }

    /// The counts since the previous call, or `None` when nothing happened.
    fn take_summary(&self) -> Option<String> {
        let [api, cache, written, coalesced, out_of_order] = [
            &self.api_reads,
            &self.cache_reads,
            &self.written,
            &self.coalesced,
            &self.out_of_order,
        ]
        .map(|c| c.swap(0, Ordering::Relaxed));
        (api | cache | written | coalesced | out_of_order != 0).then(|| {
            format!(
                "ModelMetadata reads: api={api} cache={cache}; heartbeats: written={written} \
                 coalesced={coalesced} out_of_order={out_of_order}"
            )
        })
    }

    fn start_logging(counts: &Arc<Self>) -> AbortOnDrop {
        let counts = Arc::downgrade(counts);
        AbortOnDrop(tokio::spawn(async move {
            let mut tick = tokio::time::interval(Self::LOG_INTERVAL);
            tick.tick().await;
            loop {
                tick.tick().await;
                let Some(counts) = counts.upgrade() else {
                    return;
                };
                if let Some(summary) = counts.take_summary() {
                    info!("{summary} (last {} s)", Self::LOG_INTERVAL.as_secs());
                }
            }
        }))
    }
}

/// Kubernetes backend for metadata storage
pub struct KubernetesBackend {
    client: Client,
    namespace: String,
    cache: Option<WatchCache>,
    heartbeat_coalesce: Duration,
    metrics: Option<BackendMetrics>,
    counts: Arc<ActivityCounts>,
    _activity_log: Option<AbortOnDrop>,
}

impl KubernetesBackend {
    /// Create a new Kubernetes backend
    pub async fn new(
        namespace: &str,
        options: KubernetesOptions,
        metrics: Option<BackendMetrics>,
    ) -> MetadataResult<Self> {
        let client = crate::kube_client::connect().await?;
        let cache = options.watch_cache.then(|| {
            info!("Starting the ModelMetadata watch cache in namespace '{namespace}'");
            WatchCache::start(Api::namespaced(client.clone(), namespace), namespace)
        });
        info!(
            "Kubernetes backend: watch cache {}, heartbeat coalescing {}",
            if cache.is_some() { "on" } else { "off" },
            if options.heartbeat_coalesce.is_zero() {
                "off".to_string()
            } else {
                format!("{} s", options.heartbeat_coalesce.as_secs())
            }
        );
        let counts = Arc::new(ActivityCounts::default());
        let activity_log = Some(ActivityCounts::start_logging(&counts));
        Ok(Self {
            client,
            namespace: namespace.to_string(),
            cache,
            heartbeat_coalesce: options.heartbeat_coalesce,
            metrics,
            counts,
            _activity_log: activity_log,
        })
    }

    #[cfg(test)]
    fn from_parts(
        client: Client,
        namespace: &str,
        cache: Option<WatchCache>,
        heartbeat_coalesce: Duration,
    ) -> Self {
        Self {
            client,
            namespace: namespace.to_string(),
            cache,
            heartbeat_coalesce,
            metrics: None,
            counts: Arc::default(),
            _activity_log: None,
        }
    }

    fn ready_cache(&self) -> Option<&reflector::Store<ModelMetadata>> {
        self.cache.as_ref().and_then(WatchCache::ready)
    }

    fn cached(&self, cr_name: &str) -> Option<Option<Arc<ModelMetadata>>> {
        self.ready_cache()
            .map(|store| store.get(&reflector::ObjectRef::new(cr_name).within(&self.namespace)))
    }

    fn count_read(&self, op: &'static str, from_cache: bool) {
        let count = if from_cache {
            &self.counts.cache_reads
        } else {
            &self.counts.api_reads
        };
        count.fetch_add(1, Ordering::Relaxed);
        if let Some(metrics) = &self.metrics {
            metrics.k8s_read(op, if from_cache { "cache" } else { "api" });
        }
    }

    /// Get the API handle for ModelMetadata CRD
    fn model_metadata_api(&self) -> Api<ModelMetadata> {
        Api::namespaced(self.client.clone(), &self.namespace)
    }

    /// Get the API handle for ConfigMaps
    fn configmap_api(&self) -> Api<ConfigMap> {
        Api::namespaced(self.client.clone(), &self.namespace)
    }

    fn lease_api(&self) -> Api<Lease> {
        Api::namespaced(self.client.clone(), &self.namespace)
    }

    fn pod_owner_references(
        pod_name: &str,
        pod_uid: &str,
        pod_namespace: &str,
        metadata_namespace: &str,
    ) -> Option<Vec<OwnerReference>> {
        if pod_name.is_empty()
            || pod_uid.is_empty()
            || pod_namespace.is_empty()
            || pod_namespace != metadata_namespace
        {
            return None;
        }

        Some(vec![OwnerReference {
            api_version: "v1".to_string(),
            kind: "Pod".to_string(),
            name: pod_name.to_string(),
            uid: pod_uid.to_string(),
            controller: Some(false),
            block_owner_deletion: Some(false),
        }])
    }

    /// Create or update a ConfigMap with tensor descriptors for a worker.
    /// If `owner_uid` and `owner_name` are provided, sets ownerReferences
    /// so K8s garbage-collects ConfigMaps when the parent CR is deleted.
    async fn upsert_tensor_configmap(
        &self,
        source_id: &str,
        worker_id: &str,
        worker_rank: u32,
        tensors: &[TensorRecord],
        owner_name: Option<&str>,
        owner_uid: Option<&str>,
    ) -> MetadataResult<String> {
        let cr_name = format!("mx-source-{}-{}", source_id, worker_id);
        let cm_name = format!("{}-tensors-worker-{}", cr_name, worker_rank);

        // Convert tensors to JSON
        let tensor_json: Vec<TensorDescriptorJson> = tensors
            .iter()
            .map(|t| TensorDescriptorJson {
                name: t.name.clone(),
                addr: t.addr.to_string(),
                size: t.size.to_string(),
                device_id: t.device_id,
                dtype: t.dtype.clone(),
                mem_type: t.mem_type,
            })
            .collect();

        let tensors_data = serde_json::to_string_pretty(&tensor_json)?;

        let mut data = BTreeMap::new();
        data.insert("tensors.json".to_string(), tensors_data);

        let mut labels = BTreeMap::new();
        labels.insert(
            "modelexpress.nvidia.com/mx-source-id".to_string(),
            source_id.to_string(),
        );
        labels.insert(
            "modelexpress.nvidia.com/worker".to_string(),
            worker_rank.to_string(),
        );

        let owner_references = match (owner_name, owner_uid) {
            (Some(name), Some(uid)) => Some(vec![
                k8s_openapi::apimachinery::pkg::apis::meta::v1::OwnerReference {
                    api_version: "modelexpress.nvidia.com/v1alpha1".to_string(),
                    kind: "ModelMetadata".to_string(),
                    name: name.to_string(),
                    uid: uid.to_string(),
                    controller: Some(true),
                    block_owner_deletion: Some(true),
                },
            ]),
            _ => None,
        };

        let cm = ConfigMap {
            metadata: kube::api::ObjectMeta {
                name: Some(cm_name.clone()),
                namespace: Some(self.namespace.clone()),
                labels: Some(labels),
                owner_references,
                ..Default::default()
            },
            data: Some(data),
            ..Default::default()
        };

        let api = self.configmap_api();

        // Try to create, if exists then patch
        match api.create(&PostParams::default(), &cm).await {
            Ok(_) => {
                debug!("Created ConfigMap {} for worker {}", cm_name, worker_rank);
            }
            Err(kube::Error::Api(err)) if err.code == 409 => {
                // Already exists — use merge patch to avoid SSA field manager conflicts
                api.patch(&cm_name, &PatchParams::default(), &Patch::Merge(&cm))
                    .await?;
                debug!("Updated ConfigMap {} for worker {}", cm_name, worker_rank);
            }
            Err(e) => return Err(e.into()),
        }

        Ok(cm_name)
    }

    /// Read tensor descriptors from a ConfigMap
    async fn read_tensor_configmap(&self, cm_name: &str) -> MetadataResult<Vec<TensorRecord>> {
        let api = self.configmap_api();
        let cm = api.get(cm_name).await?;

        let tensors_json = cm
            .data
            .and_then(|d| d.get("tensors.json").cloned())
            .ok_or("ConfigMap missing tensors.json")?;

        let tensor_descs: Vec<TensorDescriptorJson> = serde_json::from_str(&tensors_json)?;

        let tensors = tensor_descs
            .into_iter()
            .map(|t| {
                let addr = t.addr.parse::<u64>().map_err(|e| {
                    format!("Invalid tensor addr '{}' for '{}': {}", t.addr, t.name, e)
                })?;
                let size = t.size.parse::<u64>().map_err(|e| {
                    format!("Invalid tensor size '{}' for '{}': {}", t.size, t.name, e)
                })?;
                Ok(TensorRecord {
                    name: t.name,
                    addr,
                    size,
                    device_id: t.device_id,
                    dtype: t.dtype,
                    mem_type: t.mem_type,
                })
            })
            .collect::<MetadataResult<Vec<_>>>()?;

        Ok(tensors)
    }
}

#[async_trait]
impl MetadataBackend for KubernetesBackend {
    async fn connect(&self) -> MetadataResult<()> {
        // Test connection by listing CRDs (will fail if no permissions)
        let api = self.model_metadata_api();
        let _ = api.list(&ListParams::default().limit(1)).await?;
        info!(
            "Connected to Kubernetes, using namespace '{}'",
            self.namespace
        );
        Ok(())
    }

    /// Create the Lease, or take over an expired one with a replace conditioned
    /// on its resourceVersion. Losing either race returns `false`.
    async fn try_acquire_donor_lease(
        &self,
        compatibility_key: &str,
        owner_token: &str,
        duration: Duration,
    ) -> MetadataResult<bool> {
        let name = donor_lease_name(compatibility_key, owner_token)?;
        let secs = donor_lease_seconds(duration)?;
        let api = self.lease_api();
        let now = Timestamp::now();
        let Some(mut existing) = api.get_opt(&name).await? else {
            let lease = Lease {
                metadata: kube::api::ObjectMeta {
                    name: Some(name.clone()),
                    namespace: Some(self.namespace.clone()),
                    labels: Some(BTreeMap::from([(
                        "app.kubernetes.io/managed-by".to_string(),
                        "modelexpress".to_string(),
                    )])),
                    ..Default::default()
                },
                spec: Some(donor_lease_spec(owner_token, secs, now, 0)),
            };
            return match api.create(&PostParams::default(), &lease).await {
                Ok(_) => {
                    info!("Acquired donor lease '{name}'");
                    Ok(true)
                }
                Err(e) if lost_race(&e) => Ok(false),
                Err(e) => Err(e.into()),
            };
        };
        let spec = existing.spec.clone().unwrap_or_default();
        if !donor_lease_expired(&spec, now) {
            return Ok(false);
        }
        let transitions = spec.lease_transitions.unwrap_or(0).saturating_add(1);
        existing.spec = Some(donor_lease_spec(owner_token, secs, now, transitions));
        match api.replace(&name, &PostParams::default(), &existing).await {
            Ok(_) => {
                info!("Acquired donor lease '{name}' (took over an expired lease)");
                Ok(true)
            }
            Err(e) if lost_race(&e) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    async fn renew_donor_lease(
        &self,
        compatibility_key: &str,
        owner_token: &str,
        duration: Duration,
    ) -> MetadataResult<bool> {
        let name = donor_lease_name(compatibility_key, owner_token)?;
        let secs = donor_lease_seconds(duration)?;
        let api = self.lease_api();
        let now = Timestamp::now();
        let Some(mut existing) = api.get_opt(&name).await? else {
            return Ok(false);
        };
        let mut spec = existing.spec.clone().unwrap_or_default();
        if !donor_lease_held_by(&spec, owner_token, now) {
            return Ok(false);
        }
        spec.renew_time = Some(MicroTime(now));
        spec.lease_duration_seconds = Some(secs);
        existing.spec = Some(spec);
        match api.replace(&name, &PostParams::default(), &existing).await {
            Ok(_) => Ok(true),
            Err(e) if lost_race(&e) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    async fn release_donor_lease(
        &self,
        compatibility_key: &str,
        owner_token: &str,
    ) -> MetadataResult<bool> {
        let name = donor_lease_name(compatibility_key, owner_token)?;
        let api = self.lease_api();
        let Some(existing) = api.get_opt(&name).await? else {
            return Ok(false);
        };
        let spec = existing.spec.clone().unwrap_or_default();
        if !donor_lease_held_by(&spec, owner_token, Timestamp::now()) {
            return Ok(false);
        }
        let params = DeleteParams {
            preconditions: Some(Preconditions {
                resource_version: existing.metadata.resource_version.clone(),
                uid: existing.metadata.uid.clone(),
            }),
            ..Default::default()
        };
        match api.delete(&name, &params).await {
            Ok(_) => {
                info!("Released donor lease '{name}'");
                Ok(true)
            }
            Err(e) if lost_race(&e) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    async fn publish_metadata(
        &self,
        identity: &SourceIdentity,
        worker_id: &str,
        worker: WorkerMetadata,
        pod_name: &str,
        pod_uid: &str,
        pod_namespace: &str,
    ) -> MetadataResult<()> {
        let source_id = crate::p2p::source_identity::compute_mx_source_id(identity)?;
        let source_id = source_id.as_str();
        let model_name = &identity.model_name;
        let api = self.model_metadata_api();
        let cr_name = format!("mx-source-{}-{}", source_id, worker_id);
        let now = chrono::Utc::now().to_rfc3339();

        let worker_record = WorkerRecord::from(worker);

        // First, ensure the CR exists
        let existing = api.get_opt(&cr_name).await?;
        let pod_owner_references =
            Self::pod_owner_references(pod_name, pod_uid, pod_namespace, &self.namespace);

        if existing.is_none() {
            let new_cr = ModelMetadata {
                metadata: kube::api::ObjectMeta {
                    name: Some(cr_name.clone()),
                    namespace: Some(self.namespace.clone()),
                    labels: Some({
                        let mut labels = BTreeMap::new();
                        labels.insert(
                            "modelexpress.nvidia.com/mx-source-id".to_string(),
                            source_id.to_string(),
                        );
                        labels.insert(
                            "modelexpress.nvidia.com/mx-worker-id".to_string(),
                            worker_id.to_string(),
                        );
                        labels
                    }),
                    owner_references: pod_owner_references.clone(),
                    ..Default::default()
                },
                spec: ModelMetadataSpec {
                    model_name: model_name.to_string(),
                    source_type: ModelMetadataSpec::source_type_name_from_proto(
                        identity.mx_source_type,
                    ),
                },
                status: None,
            };

            match api.create(&PostParams::default(), &new_cr).await {
                Ok(_) => {
                    info!("Created ModelMetadata CR '{}'", cr_name);
                }
                Err(kube::Error::Api(err)) if err.code == 409 => {
                    debug!(
                        "ModelMetadata CR '{}' already exists, proceeding to update",
                        cr_name
                    );
                }
                Err(e) => return Err(e.into()),
            }
        }

        // Get CR UID for ownerReferences on ConfigMaps
        let cr = api.get(&cr_name).await?;
        if let Some(owner_references) = &pod_owner_references
            && cr.metadata.owner_references.as_ref() != Some(owner_references)
        {
            let owner_patch = json!({
                "metadata": { "ownerReferences": owner_references }
            });
            api.patch(
                &cr_name,
                &PatchParams::default(),
                &Patch::Merge(&owner_patch),
            )
            .await?;
        }
        let owner_uid = cr.metadata.uid.as_deref();
        let owner_name = cr.metadata.name.as_deref();

        let cm_name = self
            .upsert_tensor_configmap(
                source_id,
                worker_id,
                worker_record.worker_rank,
                &worker_record.tensors,
                owner_name,
                owner_uid,
            )
            .await?;

        let backend_type = worker_record
            .backend_metadata
            .backend_type_str()
            .to_string();
        let (nixl_metadata, transfer_engine_session_id) = match &worker_record.backend_metadata {
            super::BackendMetadataRecord::Nixl(data) => (BASE64.encode(data), None),
            super::BackendMetadataRecord::TransferEngine(sid) => (String::new(), Some(sid.clone())),
            super::BackendMetadataRecord::None => (String::new(), None),
        };

        let worker_status = WorkerStatus {
            worker_rank: worker_record.worker_rank as i32,
            backend_type: Some(backend_type),
            nixl_metadata,
            transfer_engine_session_id,
            tensor_count: worker_record.tensors.len() as i32,
            tensor_config_map: Some(cm_name),
            status: WorkerStatus::status_name_from_proto(worker_record.status),
            updated_at: Some(now.clone()),
            metadata_endpoint: worker_record.metadata_endpoint.clone(),
            agent_name: worker_record.agent_name.clone(),
            worker_grpc_endpoint: worker_record.worker_grpc_endpoint.clone(),
            accelerator: worker_record.accelerator.clone(),
            source_load: worker_record.source_load,
            topology: worker_record.topology.clone(),
            artifact_source: worker_record
                .artifact_source
                .clone()
                .map(ArtifactSourceStatus::try_from)
                .transpose()?,
        };

        let max_retries: u32 = 5;
        let mut status_updated = false;
        for attempt in 0..max_retries {
            let current = api.get(&cr_name).await?;
            let resource_version = current.metadata.resource_version.unwrap_or_default();
            let generation = current.metadata.generation.unwrap_or(0);

            let mut crd_status = current.status.unwrap_or_default();
            crd_status.update_ready_condition(worker_record.status);

            let status_patch = json!({
                "metadata": { "resourceVersion": resource_version },
                "status": {
                    "worker": worker_status,
                    "publishedAt": now,
                    "conditions": crd_status.conditions,
                    "observedGeneration": generation
                }
            });

            match api
                .patch_status(
                    &cr_name,
                    &PatchParams::default(),
                    &Patch::Merge(&status_patch),
                )
                .await
            {
                Ok(_) => {
                    status_updated = true;
                    break;
                }
                Err(kube::Error::Api(err)) if err.code == 409 => {
                    debug!(
                        "Conflict updating status for source '{}' instance '{}', retrying ({}/{})",
                        source_id,
                        worker_id,
                        attempt.saturating_add(1),
                        max_retries
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(
                        100_u64.saturating_mul(u64::from(attempt).saturating_add(1)),
                    ))
                    .await;
                }
                Err(e) => return Err(e.into()),
            }
        }

        if !status_updated {
            return Err(format!(
                "Failed to update status for source '{}' instance '{}' after {} retries",
                source_id, worker_id, max_retries
            )
            .into());
        }

        info!(
            "Published metadata for '{}' (source_id={}, worker_id={}): rank {} ({} tensors)",
            model_name,
            source_id,
            worker_id,
            worker_record.worker_rank,
            worker_record.tensors.len(),
        );

        Ok(())
    }

    async fn get_metadata(
        &self,
        source_id: &str,
        worker_id: &str,
    ) -> MetadataResult<Option<ModelMetadataRecord>> {
        let api = self.model_metadata_api();
        let cr_name = format!("mx-source-{}-{}", source_id, worker_id);

        let found = match self.cached(&cr_name) {
            Some(hit) => {
                self.count_read("get_metadata", true);
                hit.map(|cr| (*cr).clone())
            }
            None => {
                self.count_read("get_metadata", false);
                api.get_opt(&cr_name).await?
            }
        };
        let cr = match found {
            Some(cr) => cr,
            None => {
                debug!(
                    "No ModelMetadata CR found for source_id={} worker_id={}",
                    source_id, worker_id
                );
                return Ok(None);
            }
        };

        let status = match cr.status {
            Some(s) => s,
            None => {
                debug!("ModelMetadata CR '{}' has no status", cr_name);
                return Ok(None);
            }
        };

        let mut workers = Vec::new();
        if let Some(worker_status) = status.worker {
            let nixl_bytes = if !worker_status.nixl_metadata.is_empty() {
                BASE64.decode(&worker_status.nixl_metadata).map_err(|e| {
                    format!(
                        "Failed to decode NIXL metadata for worker {}: {}",
                        worker_status.worker_rank, e
                    )
                })?
            } else {
                Vec::new()
            };
            let backend_metadata = super::BackendMetadataRecord::from_flat(
                nixl_bytes,
                worker_status.transfer_engine_session_id.clone(),
                worker_status.backend_type.as_deref(),
            );

            let tensors = if let Some(cm_name) = &worker_status.tensor_config_map {
                match self.read_tensor_configmap(cm_name).await {
                    Ok(t) => t,
                    Err(e) => {
                        warn!("Failed to read tensor ConfigMap '{}': {}", cm_name, e);
                        Vec::new()
                    }
                }
            } else {
                Vec::new()
            };

            let status = WorkerStatus::status_proto_from_name(&worker_status.status);
            let updated_at = worker_status
                .updated_at
                .as_deref()
                .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                .map(|dt| dt.timestamp_millis())
                .unwrap_or(0);

            workers.push(WorkerRecord {
                worker_rank: worker_status.worker_rank as u32,
                backend_metadata,
                tensors,
                status,
                updated_at,
                metadata_endpoint: worker_status.metadata_endpoint.clone(),
                agent_name: worker_status.agent_name.clone(),
                worker_grpc_endpoint: worker_status.worker_grpc_endpoint.clone(),
                accelerator: worker_status.accelerator.clone(),
                source_load: worker_status.source_load,
                topology: worker_status.topology.clone(),
                // TODO: store replica_key in the CRD so Kubernetes can list ready replicas.
                replica_key: String::new(),
                artifact_source: worker_status
                    .artifact_source
                    .clone()
                    .map(ArtifactSourceMetadataRecord::try_from)
                    .transpose()?,
            });
        }

        let published_at = status
            .published_at
            .and_then(|s| chrono::DateTime::parse_from_rfc3339(&s).ok())
            .map(|dt| dt.timestamp())
            .unwrap_or(0);

        debug!(
            "Retrieved metadata for source_id={} worker_id={}: {} workers",
            source_id,
            worker_id,
            workers.len()
        );

        Ok(Some(ModelMetadataRecord {
            source_id: source_id.to_string(),
            worker_id: worker_id.to_string(),
            model_name: cr.spec.model_name.clone(),
            workers,
            published_at,
            // K8s CRD backend doesn't yet round-trip the full SourceIdentity.
            // v2 RL clients fall back to the sidecar transport (synthetic
            // TensorDescriptor named __mx_v2_meta__) until the CRD schema is
            // extended; see modelexpress_client/python/modelexpress/nemo_rl_v2.py.
            identity: None,
        }))
    }

    async fn list_workers(
        &self,
        source_id: Option<String>,
        status_filter: Option<SourceStatus>,
    ) -> MetadataResult<Vec<super::SourceInstanceInfo>> {
        let items: Vec<Arc<ModelMetadata>> = if let Some(store) = self.ready_cache() {
            self.count_read("list_workers", true);
            store.state_filter(|cr| {
                source_id.as_deref().is_none_or(|sid| {
                    cr.metadata
                        .labels
                        .as_ref()
                        .and_then(|l| l.get(SOURCE_ID_LABEL))
                        .is_some_and(|v| v == sid)
                })
            })
        } else {
            self.count_read("list_workers", false);
            let list_params = match &source_id {
                Some(sid) => ListParams::default().labels(&format!("{SOURCE_ID_LABEL}={sid}")),
                None => ListParams::default(),
            };
            self.model_metadata_api()
                .list(&list_params)
                .await?
                .items
                .into_iter()
                .map(Arc::new)
                .collect()
        };

        let mut result = Vec::new();
        for cr in items {
            let sid = cr
                .metadata
                .labels
                .as_ref()
                .and_then(|l| l.get(SOURCE_ID_LABEL))
                .cloned()
                .unwrap_or_default();
            let iid = cr
                .metadata
                .labels
                .as_ref()
                .and_then(|l| l.get("modelexpress.nvidia.com/mx-worker-id"))
                .cloned()
                .unwrap_or_default();

            let worker_rank = cr
                .status
                .as_ref()
                .and_then(|s| s.worker.as_ref())
                .map(|w| w.worker_rank as u32)
                .unwrap_or(0);

            if let Some(required_status) = status_filter {
                let required_name = crate::p2p::k8s_types::WorkerStatus::status_name_from_proto(
                    required_status as i32,
                );
                let matches = cr
                    .status
                    .as_ref()
                    .map(|s| s.worker.as_ref().is_some_and(|w| w.status == required_name))
                    .unwrap_or(false);
                if !matches {
                    continue;
                }
            }

            let (status, updated_at) = cr
                .status
                .as_ref()
                .and_then(|s| s.worker.as_ref())
                .map(|w| {
                    let proto_status =
                        crate::p2p::k8s_types::WorkerStatus::status_proto_from_name(&w.status);
                    let millis = w
                        .updated_at
                        .as_deref()
                        .and_then(|ts| chrono::DateTime::parse_from_rfc3339(ts).ok())
                        .map(|dt| dt.timestamp_millis())
                        .unwrap_or(0);
                    (proto_status, millis)
                })
                .unwrap_or((0, 0));

            let accelerator = cr
                .status
                .as_ref()
                .and_then(|s| s.worker.as_ref())
                .map(|w| w.accelerator.clone())
                .unwrap_or_default();
            let source_load = cr
                .status
                .as_ref()
                .and_then(|s| s.worker.as_ref())
                .and_then(|w| w.source_load);

            let topology = cr
                .status
                .as_ref()
                .and_then(|s| s.worker.as_ref())
                .map(|w| w.topology.clone())
                .unwrap_or_default();

            result.push(super::SourceInstanceInfo {
                source_id: sid,
                worker_id: iid,
                model_name: cr.spec.model_name.clone(),
                worker_rank,
                status,
                updated_at,
                accelerator,
                source_load,
                topology,
                // TODO: store replica_key in the CRD so Kubernetes can list ready replicas.
                replica_key: String::new(),
                // The current CRD list shape does not round-trip
                // SourceIdentity.extra_parameters.
                training_step: None,
                layout_signature: None,
            });
        }

        Ok(result)
    }

    async fn remove_metadata(&self, source_id: &str) -> MetadataResult<()> {
        let api = self.model_metadata_api();

        // Delete all CRs for this source_id via label selector
        let crs = api
            .list(&ListParams::default().labels(&format!(
                "modelexpress.nvidia.com/mx-source-id={}",
                source_id
            )))
            .await?;

        for cr in crs.items {
            if let Some(name) = cr.metadata.name {
                match api.delete(&name, &kube::api::DeleteParams::default()).await {
                    Ok(_) => info!("Deleted ModelMetadata CR '{}'", name),
                    Err(kube::Error::Api(err)) if err.code == 404 => {
                        debug!("ModelMetadata CR '{}' not found", name);
                    }
                    Err(e) => return Err(e.into()),
                }
            }
        }

        // ConfigMaps are garbage-collected via ownerReferences; also sweep by label
        let cm_api = self.configmap_api();
        let cms = cm_api
            .list(&ListParams::default().labels(&format!(
                "modelexpress.nvidia.com/mx-source-id={}",
                source_id
            )))
            .await?;

        for cm in cms {
            if let Some(name) = cm.metadata.name {
                match cm_api
                    .delete(&name, &kube::api::DeleteParams::default())
                    .await
                {
                    Ok(_) => debug!("Deleted ConfigMap '{}'", name),
                    Err(e) => warn!("Failed to delete ConfigMap '{}': {}", name, e),
                }
            }
        }

        Ok(())
    }

    async fn remove_worker(&self, source_id: &str, worker_id: &str) -> MetadataResult<()> {
        let api = self.model_metadata_api();
        let cr_name = format!("mx-source-{}-{}", source_id, worker_id);

        match api
            .delete(&cr_name, &kube::api::DeleteParams::default())
            .await
        {
            Ok(_) => info!("Deleted ModelMetadata CR '{}'", cr_name),
            Err(kube::Error::Api(err)) if err.code == 404 => {
                debug!("ModelMetadata CR '{}' already gone", cr_name);
            }
            Err(e) => return Err(e.into()),
        }

        Ok(())
    }

    async fn list_sources(&self) -> MetadataResult<Vec<(String, String)>> {
        let items: Vec<Arc<ModelMetadata>> = if let Some(store) = self.ready_cache() {
            self.count_read("list_sources", true);
            store.state()
        } else {
            self.count_read("list_sources", false);
            self.model_metadata_api()
                .list(&ListParams::default())
                .await?
                .items
                .into_iter()
                .map(Arc::new)
                .collect()
        };

        // De-duplicate by source_id (multiple instances share the same source_id)
        let mut seen = std::collections::BTreeMap::new();
        for cr in items {
            let source_id = cr
                .metadata
                .labels
                .as_ref()
                .and_then(|l| l.get(SOURCE_ID_LABEL))
                .cloned();
            if let Some(sid) = source_id {
                seen.entry(sid)
                    .or_insert_with(|| cr.spec.model_name.clone());
            }
        }

        Ok(seen.into_iter().collect())
    }

    async fn update_status(
        &self,
        source_id: &str,
        worker_id: &str,
        worker_rank: u32,
        status: SourceStatus,
        updated_at: i64,
        source_load: Option<f32>,
    ) -> MetadataResult<()> {
        let api = self.model_metadata_api();
        let cr_name = format!("mx-source-{}-{}", source_id, worker_id);
        let status_name = WorkerStatus::status_name_from_proto(status as i32);
        let updated_at_rfc3339 = chrono::DateTime::from_timestamp_millis(updated_at)
            .map(|dt| dt.to_rfc3339())
            .unwrap_or_else(|| chrono::Utc::now().to_rfc3339());

        let max_retries: u32 = 5;
        let mut try_cache = true;
        for attempt in 0..max_retries {
            let cached = if try_cache {
                self.cached(&cr_name).flatten()
            } else {
                None
            };
            let current = match cached {
                Some(cr) => {
                    self.count_read("update_status", true);
                    (*cr).clone()
                }
                None => {
                    self.count_read("update_status", false);
                    api.get(&cr_name).await?
                }
            };
            let mut crd_status = current.status.ok_or_else(|| {
                format!(
                    "update_status: no status in source '{}' worker '{}'",
                    source_id, worker_id
                )
            })?;

            let mut worker = crd_status.worker.take().ok_or_else(|| {
                format!(
                    "update_status: no worker in source '{}' worker '{}'",
                    source_id, worker_id
                )
            })?;

            let decision = heartbeat_write(
                &worker,
                &status_name,
                updated_at,
                source_load,
                self.heartbeat_coalesce,
            );
            self.counts
                .heartbeat(decision)
                .fetch_add(1, Ordering::Relaxed);
            if let Some(metrics) = &self.metrics {
                metrics.k8s_heartbeat(decision.label());
            }
            if decision == HeartbeatWrite::OutOfOrder {
                debug!(
                    "Dropped an out-of-order status update for source '{}' worker '{}'",
                    source_id, worker_id
                );
            }
            if decision != HeartbeatWrite::Write {
                return Ok(());
            }

            worker.status = status_name.clone();
            worker.updated_at = Some(updated_at_rfc3339.clone());
            worker.source_load = source_load;

            crd_status.update_ready_condition(status as i32);

            let generation = current.metadata.generation.unwrap_or(0);
            let resource_version = current.metadata.resource_version.unwrap_or_default();
            let status_patch = serde_json::json!({
                "metadata": { "resourceVersion": resource_version },
                "status": {
                    "worker": worker,
                    "conditions": crd_status.conditions,
                    "observedGeneration": generation
                }
            });

            match api
                .patch_status(
                    &cr_name,
                    &PatchParams::default(),
                    &Patch::Merge(&status_patch),
                )
                .await
            {
                Ok(_) => {
                    debug!(
                        "Updated status for source '{}' worker '{}' rank {} -> {}",
                        source_id, worker_id, worker_rank, status_name
                    );
                    return Ok(());
                }
                Err(kube::Error::Api(err)) if err.code == 409 => {
                    try_cache = false;
                    debug!(
                        "Conflict updating status for source '{}' worker '{}', retrying ({}/{})",
                        source_id,
                        worker_id,
                        attempt.saturating_add(1),
                        max_retries
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(
                        100_u64.saturating_mul(u64::from(attempt).saturating_add(1)),
                    ))
                    .await;
                }
                Err(e) => return Err(e.into()),
            }
        }

        Err(format!(
            "Failed to update status for source '{}' worker '{}' rank {} after {} retries",
            source_id, worker_id, worker_rank, max_retries
        )
        .into())
    }
}

impl TryFrom<ArtifactSourceMetadataRecord> for ArtifactSourceStatus {
    type Error = std::io::Error;

    fn try_from(record: ArtifactSourceMetadataRecord) -> Result<Self, Self::Error> {
        let total_size = i64::try_from(record.total_size).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "artifact total_size {} exceeds Kubernetes int64 range",
                    record.total_size
                ),
            )
        })?;

        Ok(Self {
            artifact_id: record.artifact_id,
            total_size,
            file_count: record.file_count,
            chunk_count: record.chunk_count,
            node_rank: record.node_rank,
        })
    }
}

impl TryFrom<ArtifactSourceStatus> for ArtifactSourceMetadataRecord {
    type Error = std::io::Error;

    fn try_from(status: ArtifactSourceStatus) -> Result<Self, Self::Error> {
        let total_size = u64::try_from(status.total_size).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "artifact totalSize {} from Kubernetes is negative",
                    status.total_size
                ),
            )
        })?;

        Ok(Self {
            artifact_id: status.artifact_id,
            total_size,
            file_count: status.file_count,
            chunk_count: status.chunk_count,
            node_rank: status.node_rank,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(secs: i64) -> Timestamp {
        Timestamp::from_second(1_800_000_000_i64.saturating_add(secs)).expect("valid timestamp")
    }

    #[test]
    fn donor_lease_name_accepts_source_ids_and_rejects_bad_keys() {
        assert_eq!(
            donor_lease_name("9c7c2757414d97a7", "tok").expect("valid"),
            "mx-donor-9c7c2757414d97a7"
        );
        assert!(donor_lease_name("", "tok").is_err());
        assert!(donor_lease_name("abc", "").is_err());
        assert!(donor_lease_name("Upper", "tok").is_err());
        assert!(donor_lease_name("a/b", "tok").is_err());
        assert!(donor_lease_name("abc-", "tok").is_err());
        assert!(donor_lease_name(&"a".repeat(55), "tok").is_err());
        assert!(donor_lease_name(&"a".repeat(54), "tok").is_ok());
    }

    #[test]
    fn donor_lease_seconds_rounds_up_and_rejects_zero() {
        assert_eq!(
            donor_lease_seconds(Duration::from_secs(60)).expect("ok"),
            60
        );
        assert_eq!(
            donor_lease_seconds(Duration::from_millis(1500)).expect("ok"),
            2
        );
        assert_eq!(
            donor_lease_seconds(Duration::from_millis(1)).expect("ok"),
            1
        );
        assert!(donor_lease_seconds(Duration::ZERO).is_err());
        assert!(donor_lease_seconds(Duration::from_secs(u64::MAX)).is_err());
    }

    #[test]
    fn donor_lease_expiry_follows_renew_time_and_duration() {
        let spec = donor_lease_spec("owner", 60, at(0), 0);
        assert!(!donor_lease_expired(&spec, at(59)));
        assert!(donor_lease_expired(&spec, at(60)));
        assert!(donor_lease_held_by(&spec, "owner", at(30)));
        assert!(!donor_lease_held_by(&spec, "other", at(30)));
        assert!(!donor_lease_held_by(&spec, "owner", at(61)));

        let mut renewed = spec.clone();
        renewed.renew_time = Some(MicroTime(at(50)));
        assert!(!donor_lease_expired(&renewed, at(100)));
        assert!(donor_lease_expired(&renewed, at(110)));
    }

    #[test]
    fn incomplete_donor_lease_counts_as_expired() {
        let now = at(0);
        assert!(donor_lease_expired(&LeaseSpec::default(), now));
        let mut spec = donor_lease_spec("owner", 60, now, 0);
        spec.holder_identity = Some(String::new());
        assert!(donor_lease_expired(&spec, now));
        let mut spec = donor_lease_spec("owner", 60, now, 0);
        spec.lease_duration_seconds = None;
        assert!(donor_lease_expired(&spec, now));
        let mut spec = donor_lease_spec("owner", 60, now, 0);
        spec.renew_time = None;
        assert!(
            !donor_lease_expired(&spec, now),
            "falls back to acquire time"
        );
        spec.acquire_time = None;
        assert!(donor_lease_expired(&spec, now));
    }

    fn stored_worker(status: &str, updated_at_ms: i64, source_load: Option<f32>) -> WorkerStatus {
        WorkerStatus {
            status: status.to_string(),
            updated_at: chrono::DateTime::from_timestamp_millis(updated_at_ms)
                .map(|dt| dt.to_rfc3339()),
            source_load,
            ..Default::default()
        }
    }

    #[test]
    fn heartbeat_write_coalesces_only_unchanged_recent_heartbeats() {
        const T: i64 = 1_800_000_000_000;
        let coalesce = Duration::from_secs(45);
        let w = stored_worker("Ready", T, Some(0.2));
        let decide = |status: &str, at: i64, load| heartbeat_write(&w, status, at, load, coalesce);

        assert_eq!(
            decide("Ready", T + 10_000, Some(0.22)),
            HeartbeatWrite::Coalesce
        );
        assert_eq!(decide("Ready", T, Some(0.2)), HeartbeatWrite::Coalesce);
        assert_eq!(
            decide("Ready", T + 45_000, Some(0.2)),
            HeartbeatWrite::Write
        );
        assert_eq!(
            decide("Ready", T + 10_000, Some(0.3)),
            HeartbeatWrite::Write
        );
        assert_eq!(decide("Ready", T + 10_000, None), HeartbeatWrite::Write);
        assert_eq!(
            decide("Stale", T + 10_000, Some(0.2)),
            HeartbeatWrite::Write
        );
        assert_eq!(
            decide("Ready", T - 1, Some(0.2)),
            HeartbeatWrite::OutOfOrder
        );
        assert_eq!(
            decide("Stale", T - 1, Some(0.2)),
            HeartbeatWrite::OutOfOrder
        );

        assert_eq!(
            heartbeat_write(&w, "Ready", T + 1, Some(0.2), Duration::ZERO),
            HeartbeatWrite::Write,
            "a zero interval disables coalescing"
        );
        assert_eq!(
            heartbeat_write(&w, "Ready", T - 1, Some(0.2), Duration::ZERO),
            HeartbeatWrite::OutOfOrder,
            "the ordering check applies without coalescing"
        );
        let unstamped = WorkerStatus {
            status: "Ready".to_string(),
            ..Default::default()
        };
        assert_eq!(
            heartbeat_write(&unstamped, "Ready", T, None, coalesce),
            HeartbeatWrite::Write
        );
    }

    /// In-process stand-in for the API server: Leases and ModelMetadata objects
    /// with resourceVersion preconditions, and a log of every request.
    mod fake_api {
        use http::{Method, Request, Response, StatusCode};
        use kube::client::Body;
        use serde_json::{Value, json};
        use std::collections::HashMap;
        use std::sync::{Arc, Mutex, MutexGuard};

        pub const NS: &str = "mx";
        const LEASES: &str = "/apis/coordination.k8s.io/v1/namespaces/mx/leases";
        const METADATA: &str =
            "/apis/modelexpress.nvidia.com/v1alpha1/namespaces/mx/modelmetadatas";

        type Interference = Box<dyn FnOnce(&mut State) + Send>;

        #[derive(Default)]
        pub struct State {
            pub leases: HashMap<String, Value>,
            pub metadata: HashMap<String, Value>,
            pub requests: Vec<String>,
            /// Simulates another server replica writing an object between this
            /// caller's read and its next write.
            pub interfere_next_write: Option<Interference>,
            next_rv: u64,
        }

        impl State {
            pub fn bump(&mut self) -> String {
                self.next_rv = self.next_rv.saturating_add(1);
                self.next_rv.to_string()
            }

            pub fn put_lease(&mut self, mut lease: Value) {
                let rv = self.bump();
                lease["metadata"]["resourceVersion"] = json!(rv);
                lease["metadata"]["uid"] = json!(format!("uid-{rv}"));
                let name = lease["metadata"]["name"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string();
                self.leases.insert(name, lease);
            }

            pub fn put_metadata(&mut self, mut obj: Value) -> Value {
                let rv = self.bump();
                obj["metadata"]["resourceVersion"] = json!(rv);
                let name = obj["metadata"]["name"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string();
                self.metadata.insert(name, obj.clone());
                obj
            }

            pub fn take_requests(&mut self) -> Vec<String> {
                std::mem::take(&mut self.requests)
            }
        }

        #[derive(Clone, Default)]
        pub struct FakeApi(pub Arc<Mutex<State>>);

        impl FakeApi {
            pub fn lock(&self) -> MutexGuard<'_, State> {
                self.0
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
            }

            pub fn client(&self) -> kube::Client {
                let state = self.clone();
                let service = tower::service_fn(move |req: Request<Body>| {
                    let state = state.clone();
                    async move { Ok::<_, std::convert::Infallible>(state.handle(req).await) }
                });
                kube::Client::new(service, NS)
            }

            async fn handle(&self, req: Request<Body>) -> Response<Body> {
                let method = req.method().clone();
                let path = req.uri().path().to_string();
                let body = req.into_body().collect_bytes().await.unwrap_or_default();
                let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let mut state = self.lock();
                state.requests.push(format!("{method} {path}"));
                if method != Method::GET
                    && let Some(interfere) = state.interfere_next_write.take()
                {
                    interfere(&mut state);
                }
                if let Some(rest) = path.strip_prefix(LEASES) {
                    lease_op(&mut state, &method, rest.trim_start_matches('/'), body)
                } else if let Some(rest) = path.strip_prefix(METADATA) {
                    metadata_op(&mut state, &method, rest.trim_start_matches('/'), body)
                } else {
                    status(StatusCode::NOT_FOUND, "NotFound")
                }
            }
        }

        fn respond(code: StatusCode, value: &Value) -> Response<Body> {
            let mut response = Response::new(Body::from(value.to_string().into_bytes()));
            *response.status_mut() = code;
            response
        }

        fn status(code: StatusCode, reason: &str) -> Response<Body> {
            respond(
                code,
                &json!({
                    "kind": "Status", "apiVersion": "v1", "metadata": {},
                    "status": "Failure", "message": reason, "reason": reason,
                    "code": code.as_u16(),
                }),
            )
        }

        fn rv(value: &Value) -> Option<&str> {
            value["metadata"]["resourceVersion"].as_str()
        }

        fn lease_op(state: &mut State, method: &Method, name: &str, body: Value) -> Response<Body> {
            match (method.clone(), name) {
                (Method::POST, "") => {
                    let name = body["metadata"]["name"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string();
                    if state.leases.contains_key(&name) {
                        return status(StatusCode::CONFLICT, "AlreadyExists");
                    }
                    state.put_lease(body);
                    respond(StatusCode::CREATED, &state.leases[&name])
                }
                (Method::GET, name) => match state.leases.get(name) {
                    Some(lease) => respond(StatusCode::OK, lease),
                    None => status(StatusCode::NOT_FOUND, "NotFound"),
                },
                (Method::PUT, name) => {
                    let Some(current) = state.leases.get(name) else {
                        return status(StatusCode::NOT_FOUND, "NotFound");
                    };
                    if rv(current) != rv(&body) {
                        return status(StatusCode::CONFLICT, "Conflict");
                    }
                    let mut lease = body;
                    let uid = current["metadata"]["uid"].clone();
                    let new_rv = state.bump();
                    lease["metadata"]["resourceVersion"] = json!(new_rv);
                    lease["metadata"]["uid"] = uid;
                    state.leases.insert(name.to_string(), lease.clone());
                    respond(StatusCode::OK, &lease)
                }
                (Method::DELETE, name) => {
                    let Some(current) = state.leases.get(name) else {
                        return status(StatusCode::NOT_FOUND, "NotFound");
                    };
                    let pre = &body["preconditions"];
                    if pre["resourceVersion"].as_str() != rv(current)
                        || pre["uid"] != current["metadata"]["uid"]
                    {
                        return status(StatusCode::CONFLICT, "Conflict");
                    }
                    let removed = state.leases.remove(name).unwrap_or_default();
                    respond(StatusCode::OK, &removed)
                }
                _ => status(StatusCode::METHOD_NOT_ALLOWED, "MethodNotAllowed"),
            }
        }

        fn metadata_op(
            state: &mut State,
            method: &Method,
            name: &str,
            body: Value,
        ) -> Response<Body> {
            match (method.clone(), name.strip_suffix("/status")) {
                (Method::GET, None) if name.is_empty() => {
                    let items: Vec<Value> = state.metadata.values().cloned().collect();
                    let list = json!({
                        "apiVersion": "modelexpress.nvidia.com/v1alpha1",
                        "kind": "ModelMetadataList",
                        "metadata": { "resourceVersion": state.next_rv.to_string() },
                        "items": items,
                    });
                    respond(StatusCode::OK, &list)
                }
                (Method::GET, None) => match state.metadata.get(name) {
                    Some(obj) => respond(StatusCode::OK, obj),
                    None => status(StatusCode::NOT_FOUND, "NotFound"),
                },
                (Method::PATCH, Some(name)) => {
                    let Some(current) = state.metadata.get(name).cloned() else {
                        return status(StatusCode::NOT_FOUND, "NotFound");
                    };
                    if rv(&body).is_some_and(|wanted| Some(wanted) != rv(&current)) {
                        return status(StatusCode::CONFLICT, "Conflict");
                    }
                    let mut obj = current;
                    if let (Some(dst), Some(src)) =
                        (obj["status"].as_object_mut(), body["status"].as_object())
                    {
                        for (k, v) in src {
                            dst.insert(k.clone(), v.clone());
                        }
                    }
                    let obj = state.put_metadata(obj);
                    respond(StatusCode::OK, &obj)
                }
                _ => status(StatusCode::METHOD_NOT_ALLOWED, "MethodNotAllowed"),
            }
        }
    }

    use fake_api::{FakeApi, NS};

    fn lease_backend(api: &FakeApi) -> KubernetesBackend {
        KubernetesBackend::from_parts(api.client(), NS, None, Duration::ZERO)
    }

    const KEY: &str = "9c7c2757414d97a7";
    const TTL: Duration = Duration::from_secs(60);

    fn lease_spec(api: &FakeApi) -> LeaseSpec {
        let lease = api.lock().leases.get("mx-donor-9c7c2757414d97a7").cloned();
        let lease: Lease = serde_json::from_value(lease.expect("lease exists")).expect("lease");
        lease.spec.expect("lease spec")
    }

    #[tokio::test]
    async fn donor_lease_acquire_renew_release_lifecycle() {
        let api = FakeApi::default();
        let backend = lease_backend(&api);

        assert!(
            !backend
                .renew_donor_lease(KEY, "a", TTL)
                .await
                .expect("renew")
        );
        assert!(
            !backend
                .release_donor_lease(KEY, "a")
                .await
                .expect("release")
        );
        assert!(
            backend
                .try_acquire_donor_lease(KEY, "a", TTL)
                .await
                .expect("acquire")
        );
        let spec = lease_spec(&api);
        assert_eq!(spec.holder_identity.as_deref(), Some("a"));
        assert_eq!(spec.lease_duration_seconds, Some(60));
        assert_eq!(spec.lease_transitions, Some(0));

        assert!(
            !backend
                .try_acquire_donor_lease(KEY, "b", TTL)
                .await
                .expect("held")
        );
        assert!(
            !backend
                .try_acquire_donor_lease(KEY, "a", TTL)
                .await
                .expect("held by self")
        );
        assert!(
            !backend
                .renew_donor_lease(KEY, "b", TTL)
                .await
                .expect("not holder")
        );
        assert!(
            !backend
                .release_donor_lease(KEY, "b")
                .await
                .expect("not holder")
        );
        assert!(
            backend
                .renew_donor_lease(KEY, "a", Duration::from_secs(90))
                .await
                .expect("renew")
        );
        assert_eq!(lease_spec(&api).lease_duration_seconds, Some(90));
        assert!(
            backend
                .release_donor_lease(KEY, "a")
                .await
                .expect("release")
        );
        assert!(api.lock().leases.is_empty());
        assert!(
            backend
                .try_acquire_donor_lease(KEY, "b", TTL)
                .await
                .expect("free again")
        );
    }

    fn expired_lease(holder: &str) -> serde_json::Value {
        let long_ago = Timestamp::now()
            .checked_sub(SignedDuration::from_secs(120))
            .expect("timestamp");
        json!({
            "apiVersion": "coordination.k8s.io/v1",
            "kind": "Lease",
            "metadata": { "name": "mx-donor-9c7c2757414d97a7", "namespace": NS },
            "spec": donor_lease_spec(holder, 60, long_ago, 3),
        })
    }

    #[tokio::test]
    async fn donor_lease_expired_lease_is_taken_over_and_not_renewable() {
        let api = FakeApi::default();
        api.lock().put_lease(expired_lease("a"));
        let backend = lease_backend(&api);

        assert!(
            !backend
                .renew_donor_lease(KEY, "a", TTL)
                .await
                .expect("expired")
        );
        assert!(
            !backend
                .release_donor_lease(KEY, "a")
                .await
                .expect("expired")
        );
        assert!(
            backend
                .try_acquire_donor_lease(KEY, "b", TTL)
                .await
                .expect("takeover")
        );
        let spec = lease_spec(&api);
        assert_eq!(spec.holder_identity.as_deref(), Some("b"));
        assert_eq!(spec.lease_transitions, Some(4));
    }

    #[tokio::test]
    async fn donor_lease_partially_written_lease_is_taken_over() {
        let api = FakeApi::default();
        api.lock().put_lease(json!({
            "apiVersion": "coordination.k8s.io/v1",
            "kind": "Lease",
            "metadata": { "name": "mx-donor-9c7c2757414d97a7", "namespace": NS },
            "spec": { "holderIdentity": "a" },
        }));
        let backend = lease_backend(&api);
        assert!(
            backend
                .try_acquire_donor_lease(KEY, "b", TTL)
                .await
                .expect("takeover")
        );
        assert_eq!(lease_spec(&api).holder_identity.as_deref(), Some("b"));
    }

    #[tokio::test]
    async fn donor_lease_losing_a_create_race_returns_false() {
        let api = FakeApi::default();
        api.lock().interfere_next_write = Some(Box::new(|state| {
            let now = Timestamp::now();
            state.put_lease(json!({
                "apiVersion": "coordination.k8s.io/v1",
                "kind": "Lease",
                "metadata": { "name": "mx-donor-9c7c2757414d97a7", "namespace": NS },
                "spec": donor_lease_spec("winner", 60, now, 0),
            }));
        }));
        let backend = lease_backend(&api);
        assert!(
            !backend
                .try_acquire_donor_lease(KEY, "loser", TTL)
                .await
                .expect("lost")
        );
        assert_eq!(lease_spec(&api).holder_identity.as_deref(), Some("winner"));
    }

    #[tokio::test]
    async fn donor_lease_losing_a_takeover_race_returns_false() {
        let api = FakeApi::default();
        api.lock().put_lease(expired_lease("a"));
        api.lock().interfere_next_write = Some(Box::new(|state| {
            let now = Timestamp::now();
            let mut lease = state.leases["mx-donor-9c7c2757414d97a7"].clone();
            lease["spec"] = json!(donor_lease_spec("winner", 60, now, 4));
            state.put_lease(lease);
        }));
        let backend = lease_backend(&api);
        assert!(
            !backend
                .try_acquire_donor_lease(KEY, "loser", TTL)
                .await
                .expect("lost")
        );
        assert_eq!(lease_spec(&api).holder_identity.as_deref(), Some("winner"));
    }

    #[tokio::test]
    async fn donor_lease_release_is_conditioned_on_the_observed_version() {
        let api = FakeApi::default();
        let backend = lease_backend(&api);
        assert!(
            backend
                .try_acquire_donor_lease(KEY, "a", TTL)
                .await
                .expect("acquire")
        );
        api.lock().interfere_next_write = Some(Box::new(|state| {
            let lease = state.leases["mx-donor-9c7c2757414d97a7"].clone();
            state.put_lease(lease);
        }));
        assert!(!backend.release_donor_lease(KEY, "a").await.expect("lost"));
        assert_eq!(api.lock().leases.len(), 1);
    }

    #[tokio::test]
    async fn donor_lease_concurrent_acquires_elect_one_holder() {
        let api = FakeApi::default();
        let backend = Arc::new(lease_backend(&api));
        let attempts: Vec<_> = (0..16)
            .map(|i| {
                let backend = Arc::clone(&backend);
                tokio::spawn(async move {
                    backend
                        .try_acquire_donor_lease(KEY, &format!("owner-{i}"), TTL)
                        .await
                        .expect("acquire")
                })
            })
            .collect();
        let mut winners = 0;
        for attempt in attempts {
            if attempt.await.expect("task") {
                winners += 1;
            }
        }
        assert_eq!(winners, 1);
    }

    fn metadata_object(
        name: &str,
        source_id: &str,
        status: &str,
        updated_at_ms: i64,
    ) -> serde_json::Value {
        let mut cr = ModelMetadata::new(
            name,
            ModelMetadataSpec {
                model_name: "org/model".to_string(),
                source_type: "weights".to_string(),
            },
        );
        cr.metadata.namespace = Some(NS.to_string());
        cr.metadata.labels = Some(BTreeMap::from([
            (SOURCE_ID_LABEL.to_string(), source_id.to_string()),
            (
                "modelexpress.nvidia.com/mx-worker-id".to_string(),
                "w1".to_string(),
            ),
        ]));
        cr.status = Some(crate::p2p::k8s_types::ModelMetadataStatus {
            worker: Some(stored_worker(status, updated_at_ms, Some(0.2))),
            ..Default::default()
        });
        serde_json::to_value(cr).expect("serialize")
    }

    /// A cache that the test drives through the same events the reflector sees.
    struct DrivenCache {
        writer: reflector::store::Writer<ModelMetadata>,
        synced: Arc<AtomicBool>,
    }

    impl DrivenCache {
        fn new() -> (Self, WatchCache) {
            let (store, writer) = reflector::store();
            let synced = Arc::new(AtomicBool::new(false));
            let cache = WatchCache {
                store,
                synced: Arc::clone(&synced),
                _task: None,
            };
            (Self { writer, synced }, cache)
        }

        fn event(&mut self, event: watcher::Event<ModelMetadata>) {
            self.writer.apply_watcher_event(&event);
            WatchCache::track(&self.synced, &Ok(event), &mut false, NS);
        }

        fn sync(&mut self, objects: &[&serde_json::Value]) {
            self.event(watcher::Event::Init);
            for obj in objects {
                let cr = serde_json::from_value((*obj).clone()).expect("ModelMetadata");
                self.event(watcher::Event::InitApply(cr));
            }
            self.event(watcher::Event::InitDone);
        }
    }

    const SID: &str = "9c7c2757414d97a7";
    const CR: &str = "mx-source-9c7c2757414d97a7-w1";

    #[tokio::test]
    async fn reads_go_live_until_the_cache_has_synced() {
        let api = FakeApi::default();
        let obj = api
            .lock()
            .put_metadata(metadata_object(CR, SID, "Ready", 1_000));
        let (mut driver, cache) = DrivenCache::new();
        let backend = KubernetesBackend::from_parts(api.client(), NS, Some(cache), Duration::ZERO);

        let workers = backend
            .list_workers(Some(SID.to_string()), None)
            .await
            .expect("list");
        assert_eq!(workers.len(), 1);
        assert!(
            backend
                .get_metadata(SID, "w1")
                .await
                .expect("get")
                .is_some()
        );
        assert_eq!(
            api.lock().take_requests().len(),
            2,
            "unsynced reads are live"
        );

        driver.sync(&[&obj]);
        let workers = backend
            .list_workers(Some(SID.to_string()), None)
            .await
            .expect("list");
        assert_eq!(workers.len(), 1);
        assert_eq!(workers[0].worker_id, "w1");
        assert!(
            backend
                .list_workers(Some("0000000000000000".to_string()), None)
                .await
                .expect("list")
                .is_empty()
        );
        assert!(
            backend
                .get_metadata(SID, "w1")
                .await
                .expect("get")
                .is_some()
        );
        assert_eq!(backend.list_sources().await.expect("sources").len(), 1);
        assert!(
            api.lock().take_requests().is_empty(),
            "synced reads hit the cache"
        );

        let cr: ModelMetadata = serde_json::from_value(obj.clone()).expect("ModelMetadata");
        driver.event(watcher::Event::Delete(cr));
        assert!(
            backend
                .get_metadata(SID, "w1")
                .await
                .expect("get")
                .is_none()
        );

        driver.event(watcher::Event::Init);
        assert_eq!(
            backend.list_workers(None, None).await.expect("list").len(),
            1,
            "a re-list in progress sends reads back to the API server"
        );
        assert_eq!(api.lock().take_requests().len(), 1);
    }

    #[tokio::test]
    async fn activity_summary_reports_counts_since_the_last_one() {
        const T: i64 = 1_800_000_000_000;
        let api = FakeApi::default();
        api.lock()
            .put_metadata(metadata_object(CR, SID, "Ready", T));
        let backend =
            KubernetesBackend::from_parts(api.client(), NS, None, Duration::from_secs(45));
        assert_eq!(backend.counts.take_summary(), None);
        backend.list_workers(None, None).await.expect("list");
        for at in [T + 1_000, T + 60_000, T - 1] {
            backend
                .update_status(SID, "w1", 0, SourceStatus::Ready, at, Some(0.2))
                .await
                .expect("beat");
        }
        assert_eq!(
            backend.counts.take_summary().as_deref(),
            Some(
                "ModelMetadata reads: api=4 cache=0; heartbeats: written=1 coalesced=1 out_of_order=1"
            )
        );
        assert_eq!(backend.counts.take_summary(), None);
    }

    #[tokio::test]
    async fn reads_without_a_cache_are_always_live() {
        let api = FakeApi::default();
        api.lock()
            .put_metadata(metadata_object(CR, SID, "Ready", 1_000));
        let backend = KubernetesBackend::from_parts(api.client(), NS, None, Duration::ZERO);
        for _ in 0..3 {
            backend.list_workers(None, None).await.expect("list");
        }
        assert_eq!(api.lock().take_requests().len(), 3);
    }

    fn patches(requests: &[String]) -> usize {
        requests.iter().filter(|r| r.starts_with("PATCH")).count()
    }

    #[tokio::test]
    async fn heartbeats_from_the_cache_coalesce_unchanged_writes() {
        const T: i64 = 1_800_000_000_000;
        let api = FakeApi::default();
        let obj = api
            .lock()
            .put_metadata(metadata_object(CR, SID, "Ready", T));
        let (mut driver, cache) = DrivenCache::new();
        driver.sync(&[&obj]);
        let backend =
            KubernetesBackend::from_parts(api.client(), NS, Some(cache), Duration::from_secs(45));
        let beat = |status, at, load| backend.update_status(SID, "w1", 0, status, at, load);

        beat(SourceStatus::Ready, T + 30_000, Some(0.21))
            .await
            .expect("beat");
        assert!(
            api.lock().take_requests().is_empty(),
            "coalesced without any API call"
        );

        beat(SourceStatus::Ready, T + 50_000, Some(0.21))
            .await
            .expect("beat");
        let requests = api.lock().take_requests();
        assert_eq!(requests.len(), 1, "{requests:?}");
        assert_eq!(patches(&requests), 1);

        beat(SourceStatus::Stale, T + 31_000, None)
            .await
            .expect("beat");
        assert_eq!(
            patches(&api.lock().take_requests()),
            1,
            "a state change is written"
        );

        beat(SourceStatus::Ready, T - 1, Some(0.2))
            .await
            .expect("beat");
        assert!(
            api.lock().take_requests().is_empty(),
            "out of order is dropped"
        );
    }

    #[tokio::test]
    async fn heartbeats_write_every_time_when_coalescing_is_off() {
        const T: i64 = 1_800_000_000_000;
        let api = FakeApi::default();
        api.lock()
            .put_metadata(metadata_object(CR, SID, "Ready", T));
        let backend = KubernetesBackend::from_parts(api.client(), NS, None, Duration::ZERO);
        for i in 1..=3 {
            backend
                .update_status(SID, "w1", 0, SourceStatus::Ready, T + i, Some(0.2))
                .await
                .expect("beat");
        }
        let requests = api.lock().take_requests();
        assert_eq!(patches(&requests), 3);
        assert_eq!(
            requests.len(),
            6,
            "one live GET per heartbeat: {requests:?}"
        );
    }

    #[tokio::test]
    async fn heartbeat_retry_after_conflict_rereads_and_drops_an_older_update() {
        const T: i64 = 1_800_000_000_000;
        let api = FakeApi::default();
        let obj = api
            .lock()
            .put_metadata(metadata_object(CR, SID, "Ready", T));
        let (mut driver, cache) = DrivenCache::new();
        driver.sync(&[&obj]);
        let backend = KubernetesBackend::from_parts(api.client(), NS, Some(cache), Duration::ZERO);
        api.lock().interfere_next_write = Some(Box::new(|state| {
            let newer = metadata_object(CR, SID, "Ready", T + 20_000);
            state.put_metadata(newer);
        }));

        backend
            .update_status(SID, "w1", 0, SourceStatus::Stale, T + 10_000, None)
            .await
            .expect("beat");
        let requests = api.lock().take_requests();
        assert_eq!(
            patches(&requests),
            1,
            "only the conflicting attempt: {requests:?}"
        );
        assert!(
            requests.iter().any(|r| r.starts_with("GET")),
            "the retry reads live"
        );
        let stored = api.lock().metadata[CR]["status"]["worker"]["status"].clone();
        assert_eq!(stored, json!("Ready"), "the newer status survives");
    }

    /// Runs against the cluster in the current kubeconfig, with the CRDs from
    /// `examples/crds.yaml` installed, in namespace `MX_TEST_K8S_NAMESPACE`.
    #[tokio::test]
    #[ignore = "requires a Kubernetes API server and MX_TEST_K8S_NAMESPACE"]
    async fn real_api_server_leases_cache_and_coalescing() {
        use crate::metrics::{encode_text, new_registry};
        use modelexpress_common::grpc::p2p::WorkerMetadata;

        let namespace = std::env::var("MX_TEST_K8S_NAMESPACE").expect("MX_TEST_K8S_NAMESPACE");
        let mut registry = new_registry();
        let metrics = BackendMetrics::register(&mut registry);
        let options = KubernetesOptions {
            watch_cache: true,
            heartbeat_coalesce: Duration::from_secs(45),
        };
        let a = Arc::new(
            KubernetesBackend::new(&namespace, options, Some(metrics.clone()))
                .await
                .expect("backend a"),
        );
        let b = Arc::new(
            KubernetesBackend::new(&namespace, KubernetesOptions::default(), None)
                .await
                .expect("backend b"),
        );

        let key = format!("{:016x}", rand_key());
        let attempts: Vec<_> = (0..8)
            .map(|i| {
                let backend = if i % 2 == 0 {
                    Arc::clone(&a)
                } else {
                    Arc::clone(&b)
                };
                let key = key.clone();
                tokio::spawn(async move {
                    backend
                        .try_acquire_donor_lease(&key, &format!("owner-{i}"), TTL)
                        .await
                        .expect("acquire")
                })
            })
            .collect();
        let mut winners = Vec::new();
        for (i, attempt) in attempts.into_iter().enumerate() {
            if attempt.await.expect("task") {
                winners.push(i);
            }
        }
        assert_eq!(winners.len(), 1, "{winners:?}");
        let holder = format!("owner-{}", winners[0]);
        assert!(
            b.renew_donor_lease(&key, &holder, TTL)
                .await
                .expect("renew")
        );
        assert!(
            !a.release_donor_lease(&key, "someone-else")
                .await
                .expect("release")
        );
        assert!(a.release_donor_lease(&key, &holder).await.expect("release"));
        assert!(
            a.try_acquire_donor_lease(&key, "short", Duration::from_secs(1))
                .await
                .expect("acquire")
        );
        tokio::time::sleep(Duration::from_millis(2100)).await;
        assert!(
            b.try_acquire_donor_lease(&key, "next", TTL)
                .await
                .expect("takeover")
        );
        assert!(
            !a.renew_donor_lease(&key, "short", TTL)
                .await
                .expect("renew")
        );
        assert!(b.release_donor_lease(&key, "next").await.expect("release"));

        let identity = SourceIdentity {
            model_name: format!("rfc1142/{key}"),
            tensor_parallel_size: 1,
            ..Default::default()
        };
        let sid = crate::p2p::source_identity::compute_mx_source_id(&identity).expect("sid");
        let now = chrono::Utc::now().timestamp_millis();
        b.publish_metadata(
            &identity,
            "w1",
            WorkerMetadata {
                worker_rank: 0,
                status: SourceStatus::Ready as i32,
                updated_at: now,
                ..Default::default()
            },
            "",
            "",
            "",
        )
        .await
        .expect("publish");

        let mut found = false;
        for _ in 0..50 {
            if a.ready_cache().is_some()
                && a.list_workers(Some(sid.clone()), Some(SourceStatus::Ready))
                    .await
                    .expect("list")
                    .len()
                    == 1
            {
                found = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert!(found, "the watch cache never saw the published worker");
        assert!(a.get_metadata(&sid, "w1").await.expect("get").is_some());

        let stored = b
            .list_workers(Some(sid.clone()), None)
            .await
            .expect("list")
            .remove(0)
            .updated_at;
        a.update_status(&sid, "w1", 0, SourceStatus::Ready, stored + 1_000, None)
            .await
            .expect("coalesced beat");
        a.update_status(&sid, "w1", 0, SourceStatus::Ready, stored + 60_000, None)
            .await
            .expect("written beat");
        for _ in 0..50 {
            let cached = a.list_workers(Some(sid.clone()), None).await.expect("list");
            if cached.first().map(|w| w.updated_at) == Some(stored + 60_000) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        a.update_status(&sid, "w1", 0, SourceStatus::Ready, stored + 30_000, None)
            .await
            .expect("out of order beat");
        let workers = b.list_workers(Some(sid.clone()), None).await.expect("list");
        assert_eq!(workers[0].updated_at, stored + 60_000);

        b.remove_metadata(&sid).await.expect("remove");
        let encoded = encode_text(&registry).expect("encode");
        for expected in [
            r#"mx_backend_k8s_heartbeats_total{result="coalesced"} 1"#,
            r#"mx_backend_k8s_heartbeats_total{result="written"} 1"#,
            r#"mx_backend_k8s_heartbeats_total{result="out_of_order"} 1"#,
            r#"mx_backend_k8s_reads_total{op="get_metadata",source="cache"} 1"#,
        ] {
            assert!(
                encoded.contains(expected),
                "{expected} missing from {encoded}"
            );
        }
    }

    fn rand_key() -> u64 {
        use std::hash::{BuildHasher, Hasher};
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u128(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or_default(),
        );
        hasher.finish()
    }

    #[test]
    fn artifact_status_rejects_total_size_above_k8s_int64() {
        let record = ArtifactSourceMetadataRecord {
            artifact_id: "artifact".to_string(),
            total_size: i64::MAX as u64 + 1,
            file_count: 1,
            chunk_count: 1,
            node_rank: 0,
        };

        assert!(ArtifactSourceStatus::try_from(record).is_err());
    }

    #[test]
    fn artifact_record_rejects_negative_k8s_total_size() {
        let status = ArtifactSourceStatus {
            artifact_id: "artifact".to_string(),
            total_size: -1,
            file_count: 1,
            chunk_count: 1,
            node_rank: 0,
        };

        assert!(ArtifactSourceMetadataRecord::try_from(status).is_err());
    }

    #[test]
    fn worker_status_topology_survives_serde_round_trip() {
        // The k8s backend stores WorkerStatus as CR JSON, so a non-empty
        // topology must survive the round trip. The deployed CRD schema must
        // also carry status.worker.topology (examples/crds.yaml) or the API
        // server prunes it.
        let status = WorkerStatus {
            topology: std::collections::HashMap::from([
                ("rack".to_string(), "r3".to_string()),
                ("block".to_string(), "b1".to_string()),
            ]),
            ..Default::default()
        };
        let json = serde_json::to_string(&status).expect("serialize");
        let back: WorkerStatus = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.topology, status.topology);
        assert_eq!(back.topology.get("rack").map(String::as_str), Some("r3"));
    }

    #[test]
    fn pod_owner_references_require_complete_same_namespace_identity() {
        assert!(KubernetesBackend::pod_owner_references("pod-0", "", "ns", "ns").is_none());
        assert!(KubernetesBackend::pod_owner_references("", "pod-uid", "ns", "ns").is_none());
        assert!(KubernetesBackend::pod_owner_references("pod-0", "pod-uid", "", "ns").is_none());
        assert!(
            KubernetesBackend::pod_owner_references("pod-0", "pod-uid", "other", "ns").is_none()
        );
    }

    #[test]
    fn pod_owner_references_identify_the_publishing_pod() {
        let Some(owner_references) =
            KubernetesBackend::pod_owner_references("pod-0", "pod-uid", "ns", "ns")
        else {
            panic!("a complete same-namespace pod identity should produce an owner reference");
        };

        assert_eq!(owner_references.len(), 1);
        assert_eq!(owner_references[0].api_version, "v1");
        assert_eq!(owner_references[0].kind, "Pod");
        assert_eq!(owner_references[0].name, "pod-0");
        assert_eq!(owner_references[0].uid, "pod-uid");
    }
}
