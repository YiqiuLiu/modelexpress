// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kubernetes CRD backend for P2P model metadata storage.
//!
//! Uses ModelMetadata CRD and ConfigMaps for tensor descriptors.

use super::{
    ArtifactSourceMetadataRecord, MetadataBackend, MetadataResult, ModelMetadataRecord,
    TensorRecord, WorkerRecord,
};
use crate::p2p::k8s_types::{
    ArtifactSourceStatus, ModelMetadata, ModelMetadataSpec, TensorDescriptorJson, WorkerStatus,
};
use async_trait::async_trait;
use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
use k8s_openapi::{
    api::{
        coordination::v1::{Lease, LeaseSpec},
        core::v1::ConfigMap,
    },
    apimachinery::pkg::apis::meta::v1::{MicroTime, OwnerReference},
    jiff::{SignedDuration, Timestamp},
};
use futures::StreamExt;
use kube::{
    Client,
    api::{Api, DeleteParams, ListParams, Patch, PatchParams, PostParams, Preconditions},
    runtime::{WatchStreamExt, reflector, watcher},
};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use modelexpress_common::grpc::p2p::{SourceIdentity, SourceStatus, WorkerMetadata};
use serde_json::json;
use std::collections::BTreeMap;
use tracing::{debug, info, warn};

const DONOR_LEASE_PREFIX: &str = "mx-donor-";
/// 63-character object-name limit minus the prefix.
const DONOR_LEASE_KEY_MAX: usize = 54;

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

fn donor_lease_seconds(duration: std::time::Duration) -> MetadataResult<i32> {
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

fn is_api_conflict(err: &kube::Error) -> bool {
    matches!(err, kube::Error::Api(e) if e.code == 409 || e.code == 404)
}

/// Kubernetes backend for metadata storage
pub struct KubernetesBackend {
    client: Client,
    namespace: String,
    cache: Option<reflector::Store<ModelMetadata>>,
    cache_ready: Arc<std::sync::atomic::AtomicBool>,
}

/// Live API calls the backend made for ModelMetadata reads, logged every 30 s.
static API_LISTS: AtomicU64 = AtomicU64::new(0);
static API_GETS: AtomicU64 = AtomicU64::new(0);
static CACHE_READS: AtomicU64 = AtomicU64::new(0);
static STATUS_WRITES: AtomicU64 = AtomicU64::new(0);
static STATUS_COALESCED: AtomicU64 = AtomicU64::new(0);

/// Heartbeats that change nothing are written at most this often; must stay under the reaper's timeout.
fn heartbeat_coalesce_ms() -> i64 {
    std::env::var("MX_K8S_HEARTBEAT_COALESCE_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<i64>().ok())
        .unwrap_or(45)
        .saturating_mul(1000)
}

fn watch_cache_enabled() -> bool {
    !matches!(
        std::env::var("MX_K8S_WATCH_CACHE").as_deref().map(str::trim),
        Ok("0") | Ok("false") | Ok("off")
    )
}

impl KubernetesBackend {
    /// Create a new Kubernetes backend
    pub async fn new(namespace: &str) -> MetadataResult<Self> {
        let client = crate::kube_client::connect().await?;
        let cache_ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cache = if watch_cache_enabled() {
            let api: Api<ModelMetadata> = Api::namespaced(client.clone(), namespace);
            let (reader, writer) = reflector::store();
            let stream = reflector(writer, watcher(api, watcher::Config::default()))
                .default_backoff()
                .applied_objects();
            tokio::spawn(async move {
                stream
                    .for_each(|event| async move {
                        if let Err(e) = event {
                            warn!("ModelMetadata watch error: {e}");
                        }
                    })
                    .await;
            });
            info!("ModelMetadata watch cache started in namespace '{namespace}'");
            let ready_reader = reader.clone();
            let ready_flag = cache_ready.clone();
            tokio::spawn(async move {
                if ready_reader.wait_until_ready().await.is_ok() {
                    ready_flag.store(true, Ordering::Release);
                    info!("ModelMetadata watch cache synced ({} objects)", ready_reader.state().len());
                }
            });
            Some(reader)
        } else {
            None
        };
        tokio::spawn(async {
            let mut tick = tokio::time::interval(std::time::Duration::from_secs(30));
            loop {
                tick.tick().await;
                info!(
                    "ModelMetadata reads: api_lists={} api_gets={} cache_reads={}; status writes={} coalesced={}",
                    API_LISTS.load(Ordering::Relaxed),
                    API_GETS.load(Ordering::Relaxed),
                    CACHE_READS.load(Ordering::Relaxed),
                    STATUS_WRITES.load(Ordering::Relaxed),
                    STATUS_COALESCED.load(Ordering::Relaxed)
                );
            }
        });
        Ok(Self {
            client,
            namespace: namespace.to_string(),
            cache,
            cache_ready,
        })
    }

    /// The cache once it has completed its initial list; before that, reads go to the API server.
    fn ready_cache(&self) -> Option<&reflector::Store<ModelMetadata>> {
        self.cache
            .as_ref()
            .filter(|_| self.cache_ready.load(Ordering::Acquire))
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

    /// Acquire a donor lease: create the Lease, or take over an expired one with
    /// an update conditioned on its resourceVersion. Losing either race is `false`.
    async fn try_acquire_donor_lease(
        &self,
        compatibility_key: &str,
        owner_token: &str,
        duration: std::time::Duration,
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
                    info!("Acquired donor lease '{name}' (created)");
                    Ok(true)
                }
                Err(e) if is_api_conflict(&e) => Ok(false),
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
            Err(e) if is_api_conflict(&e) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    async fn renew_donor_lease(
        &self,
        compatibility_key: &str,
        owner_token: &str,
        duration: std::time::Duration,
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
            Err(e) if is_api_conflict(&e) => Ok(false),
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
            Err(e) if is_api_conflict(&e) => Ok(false),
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

        let cached = self.ready_cache().map(|store| {
            CACHE_READS.fetch_add(1, Ordering::Relaxed);
            store.get(&reflector::ObjectRef::new(&cr_name).within(&self.namespace))
        });
        let found = match cached {
            Some(hit) => hit.map(|cr| (*cr).clone()),
            None => {
                API_GETS.fetch_add(1, Ordering::Relaxed);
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
        let api = self.model_metadata_api();

        let source_id_filter = source_id.clone();
        let label_selector = match source_id {
            Some(sid) => format!("modelexpress.nvidia.com/mx-source-id={}", sid),
            None => String::new(),
        };

        let items: Vec<Arc<ModelMetadata>> = if let Some(store) = self.ready_cache() {
            CACHE_READS.fetch_add(1, Ordering::Relaxed);
            store
                .state()
                .into_iter()
                .filter(|cr| {
                    source_id_filter.as_deref().is_none_or(|sid| {
                        cr.metadata
                            .labels
                            .as_ref()
                            .and_then(|l| l.get("modelexpress.nvidia.com/mx-source-id"))
                            .is_some_and(|v| v == sid)
                    })
                })
                .collect()
        } else {
            let list_params = if label_selector.is_empty() {
                ListParams::default()
            } else {
                ListParams::default().labels(&label_selector)
            };
            API_LISTS.fetch_add(1, Ordering::Relaxed);
            api.list(&list_params).await?.items.into_iter().map(Arc::new).collect()
        };
        let mut result = Vec::new();
        for cr in items {
            let sid = cr
                .metadata
                .labels
                .as_ref()
                .and_then(|l| l.get("modelexpress.nvidia.com/mx-source-id"))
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
        let api = self.model_metadata_api();
        let crs = api.list(&ListParams::default()).await?;

        // De-duplicate by source_id (multiple instances share the same source_id)
        let mut seen = std::collections::BTreeMap::new();
        for cr in crs.items {
            let source_id = cr
                .metadata
                .labels
                .as_ref()
                .and_then(|l| l.get("modelexpress.nvidia.com/mx-source-id"))
                .cloned();
            if let Some(sid) = source_id {
                seen.entry(sid).or_insert_with(|| cr.spec.model_name);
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
        for attempt in 0..max_retries {
            // First attempt reads the cache; a conflict means it was stale, so retries read the API.
            let cached = if attempt == 0 {
                self.ready_cache().and_then(|store| {
                    store.get(&reflector::ObjectRef::new(&cr_name).within(&self.namespace))
                })
            } else {
                None
            };
            let current = match cached {
                Some(cr) => (*cr).clone(),
                None => {
                    API_GETS.fetch_add(1, Ordering::Relaxed);
                    api.get(&cr_name).await?
                }
            };
            if attempt == 0
                && let Some(w) = current.status.as_ref().and_then(|s| s.worker.as_ref())
            {
                let last_ms = w
                    .updated_at
                    .as_deref()
                    .and_then(|ts| chrono::DateTime::parse_from_rfc3339(ts).ok())
                    .map(|dt| dt.timestamp_millis())
                    .unwrap_or(0);
                let load_same = match (w.source_load, source_load) {
                    (Some(a), Some(b)) => (a - b).abs() < 0.05,
                    (None, None) => true,
                    _ => false,
                };
                if w.status == status_name
                    && load_same
                    && updated_at.saturating_sub(last_ms) < heartbeat_coalesce_ms()
                {
                    STATUS_COALESCED.fetch_add(1, Ordering::Relaxed);
                    return Ok(());
                }
            }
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

            STATUS_WRITES.fetch_add(1, Ordering::Relaxed);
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
        use std::time::Duration;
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
