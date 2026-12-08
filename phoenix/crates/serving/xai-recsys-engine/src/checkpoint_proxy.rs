// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 X.AI Corp.
use crate::{
    checkpoint_proxy_metrics::*,
    checkpoint_store::{Store, get_store_async, is_storage_url, parse_storage_url},
    r#const::ROOT_DIR,
    emb_table::{apply_copy_port_http2, list_entries, send_entries},
    ocdbt_index::{
        AsyncRangeReader, OcdbtShard, OcdbtValue, StoreRangeReader, load_shard_sources_async,
    },
};
use futures::stream::{self, StreamExt};
use log::{info, warn};
use memmap2::MmapMut;
use object_store::path::Path as ObjectPath;
use std::{
    cmp,
    collections::{BTreeMap, HashMap},
    fs, io,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::io::AsyncWriteExt;
use tonic::transport;

struct CheckpointPaths {
    grpc_prefix: String,
    staging_top: PathBuf,
    staging_dir: PathBuf,
    final_dir: PathBuf,
}

impl CheckpointPaths {
    fn new_in(root_dir: &Path, prefix: &str) -> Self {
        let top_dir = prefix.split('/').next().unwrap_or(prefix);
        Self {
            grpc_prefix: format!("{}/", prefix),
            staging_top: root_dir.join(format!(".{}", top_dir)),
            staging_dir: root_dir.join(format!(".{}", prefix)),
            final_dir: root_dir.join(top_dir),
        }
    }

    fn to_local<'a>(&self, grpc_name: &'a str) -> &'a str {
        grpc_name
            .strip_prefix(&self.grpc_prefix)
            .unwrap_or(grpc_name)
    }
}

const DEFAULT_CHUNK_SIZE: usize = 256 << 20;

const O2_MIRROR_CHUNK_BYTES: usize = 16 * 1024 * 1024;

const O2_MIRROR_CONCURRENCY: usize = 16;

const O2_COL_BLOCK_SHARDS: usize = 16;

const OCDBT_VALUE_HASH_LEN: usize = 20;

pub struct CheckpointProxy {
    copy_url: String,
    o2_checkpoint_url: Option<String>,
    o2_store_override: Option<Store>,
    root_dir: PathBuf,
    server_index: usize,
    num_servers: usize,
    last_prefix: tokio::sync::Mutex<String>,
    last_o2_target: tokio::sync::Mutex<Option<(String, String)>>,
    downloading: AtomicBool,
    max_entries: usize,
    verify_checksums: bool,
    num_trainers: Option<usize>,
    download_concurrency: usize,
    request_timeout: Duration,
    evict_guard: Option<Arc<parking_lot::Mutex<()>>>,
}

impl CheckpointProxy {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        copy_url: String,
        server_index: usize,
        num_servers: usize,
        num_trainers: Option<usize>,
        max_entries: usize,
        verify_checksums: bool,
        download_concurrency: usize,
        request_timeout: Duration,
    ) -> Self {
        Self {
            copy_url,
            o2_checkpoint_url: None,
            o2_store_override: None,
            root_dir: PathBuf::from(ROOT_DIR),
            server_index,
            num_servers,
            num_trainers,
            last_prefix: tokio::sync::Mutex::new(String::new()),
            last_o2_target: tokio::sync::Mutex::new(None),
            downloading: AtomicBool::new(false),
            max_entries,
            verify_checksums,
            download_concurrency,
            request_timeout,
            evict_guard: None,
        }
    }

    pub fn with_evict_guard(mut self, guard: Arc<parking_lot::Mutex<()>>) -> Self {
        self.evict_guard = Some(guard);
        self
    }

    pub fn with_o2_checkpoint_url(mut self, url: impl Into<String>) -> Self {
        let s = url.into();
        let trimmed = s.trim();
        self.o2_checkpoint_url = (!trimmed.is_empty()).then(|| trimmed.to_string());
        self
    }

    pub fn with_root_dir(mut self, root_dir: impl Into<PathBuf>) -> Self {
        self.root_dir = root_dir.into();
        self
    }

    pub fn with_o2_store(mut self, store: Store) -> Self {
        self.o2_store_override = Some(store);
        self
    }

    async fn resolve_and_connect(
        &self,
    ) -> Result<Vec<(SocketAddr, transport::Channel)>, io::Error> {
        let (scheme, hostport) = if let Some(rest) = self.copy_url.strip_prefix("https://") {
            ("https", rest)
        } else {
            ("http", self.copy_url.trim_start_matches("http://"))
        };
        let tls = crate::tls::ClientTlsOptions::from_env()?;
        let (name, port) = hostport.rsplit_once(':').ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("copy_url must be host:port, got {}", self.copy_url),
            )
        })?;

        let connect_timeout = std::time::Duration::from_secs(
            std::env::var("COPY_PORT_CONNECT_TIMEOUT_SECS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(10),
        );

        let lookup = format!("{}:{}", name, port);
        let addrs: Vec<SocketAddr> =
            tokio::time::timeout(connect_timeout, tokio::net::lookup_host(&lookup))
                .await
                .map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!("DNS lookup for {lookup} timed out after {connect_timeout:?}"),
                    )
                })??
                .collect();

        if addrs.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("DNS resolution returned 0 addresses for {}", name),
            ));
        }

        let dns_count = addrs.len();

        let request_timeout = self.request_timeout;

        let mut endpoints = Vec::with_capacity(addrs.len());
        for addr in &addrs {
            endpoints.push(crate::tls::endpoint_for(
                &format!("{scheme}://{addr}"),
                tls.as_ref(),
            )?);
        }
        let results =
            futures::future::join_all(addrs.iter().zip(endpoints).map(|(addr, endpoint)| {
                let timeout = connect_timeout;
                async move {
                    let result = apply_copy_port_http2(endpoint)
                        .connect_timeout(timeout)
                        .timeout(request_timeout)
                        .http2_keep_alive_interval(Duration::from_secs(30))
                        .keep_alive_timeout(Duration::from_secs(10))
                        .keep_alive_while_idle(true)
                        .connect()
                        .await;
                    (*addr, result)
                }
            }))
            .await;

        let mut connected: Vec<(SocketAddr, transport::Channel)> = results
            .into_iter()
            .filter_map(|(addr, result)| match result {
                Ok(channel) => Some((addr, channel)),
                Err(e) => {
                    info!("connect failed for {} (filtered out): {}", addr, e);
                    None
                }
            })
            .collect();

        if connected.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "failed to connect to any trainer",
            ));
        }

        connected.sort_by_key(|(addr, _)| *addr);

        if connected.len() != dns_count {
            info!(
                "DNS returned {} addresses, {} reachable (unreachable nodes filtered out)",
                dns_count,
                connected.len(),
            );
        }

        assign_trainer_channels(
            connected,
            self.num_trainers,
            self.server_index,
            self.num_servers,
        )
    }

    async fn extra_trainer_channels(&self, addr: SocketAddr, n: usize) -> Vec<transport::Channel> {
        if n == 0 {
            return Vec::new();
        }
        let scheme = if self.copy_url.starts_with("https://") {
            "https"
        } else {
            "http"
        };
        let tls = match crate::tls::ClientTlsOptions::from_env() {
            Ok(tls) => tls,
            Err(e) => {
                warn!("extra trainer channels: tls config: {e}");
                return Vec::new();
            }
        };
        let connect_timeout = Duration::from_secs(
            std::env::var("COPY_PORT_CONNECT_TIMEOUT_SECS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(10),
        );
        let request_timeout = self.request_timeout;
        let url = format!("{scheme}://{addr}");
        let results = futures::future::join_all((0..n).map(|_| {
            let tls = tls.as_ref();
            let url = url.clone();
            async move {
                let endpoint = crate::tls::endpoint_for(&url, tls).ok()?;
                apply_copy_port_http2(endpoint)
                    .connect_timeout(connect_timeout)
                    .timeout(request_timeout)
                    .http2_keep_alive_interval(Duration::from_secs(30))
                    .keep_alive_timeout(Duration::from_secs(10))
                    .keep_alive_while_idle(true)
                    .connect()
                    .await
                    .ok()
            }
        }))
        .await;
        results.into_iter().flatten().collect()
    }

    pub async fn poll_and_download(
        &self,
    ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
        POLL_TOTAL.inc();

        if self
            .downloading
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            info!("poll: download already in progress, skipping");
            return Ok(false);
        }
        let _guard = scopeguard::guard((), |_| {
            self.downloading.store(false, Ordering::SeqCst);
        });

        let has_copy = !self.copy_url.trim().is_empty();
        if has_copy {
            match self.poll_and_download_copy_port().await {
                Ok(true) => return Ok(true),
                Ok(false) => {
                    if let Some(o2_url) = &self.o2_checkpoint_url {
                        return self.poll_and_download_o2(o2_url).await;
                    }
                    return Ok(false);
                }
                Err(copy_err) => {
                    if let Some(o2_url) = &self.o2_checkpoint_url {
                        warn!("poll: copy_port failed ({copy_err}); falling back to O2 ({o2_url})");
                        return self.poll_and_download_o2(o2_url).await;
                    }
                    return Err(copy_err);
                }
            }
        }

        if let Some(o2_url) = &self.o2_checkpoint_url {
            return self.poll_and_download_o2(o2_url).await;
        }

        Err("no upstream configured (set --copy-url and/or --o2-checkpoint-url)".into())
    }

    async fn poll_and_download_copy_port(
        &self,
    ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
        let assigned = self.resolve_and_connect().await?;
        TRAINER_URL_COUNT.set(assigned.len() as f64);
        let channels: Vec<transport::Channel> = assigned.iter().map(|(_, ch)| ch.clone()).collect();

        let entries = list_entries(&channels, "").await?;

        let latest_prefix = find_latest_complete_prefix(&entries, channels.len());
        let Some(prefix) = latest_prefix else {
            info!("poll: no complete checkpoint found on all trainers");
            return Ok(false);
        };

        {
            let last = self.last_prefix.lock().await;
            if !last.is_empty() && prefix <= *last {
                return Ok(false);
            }
        }

        info!("poll: found new checkpoint {}", prefix);
        let t0 = Instant::now();

        let paths = CheckpointPaths::new_in(&self.root_dir, &prefix);
        let mut checkpoint_entries: Vec<Vec<(String, usize)>> = Vec::with_capacity(entries.len());
        for channel_entries in &entries {
            let filtered: Vec<(String, usize)> = channel_entries
                .iter()
                .filter(|(name, _)| name.starts_with(&paths.grpc_prefix))
                .cloned()
                .collect();
            checkpoint_entries.push(filtered);
        }

        match self
            .download_checkpoint(&paths, &assigned, &checkpoint_entries)
            .await
        {
            Ok(()) => {}
            Err(e) => {
                DOWNLOAD_ERRORS_TOTAL.inc();
                return Err(e);
            }
        }

        self.finalize_and_cleanup(&paths)?;

        let elapsed = t0.elapsed();
        let total_bytes: usize = checkpoint_entries
            .iter()
            .flat_map(|v| v.iter())
            .map(|(_, s)| s)
            .sum();

        DOWNLOAD_TOTAL.inc();
        DOWNLOAD_DURATION_SECONDS.observe(elapsed.as_secs_f64());
        DOWNLOAD_BYTES_TOTAL.inc_by(total_bytes as f64);
        if elapsed.as_secs_f64() > 0.0 {
            DOWNLOAD_RATE_BYTES_PER_SEC.observe(total_bytes as f64 / elapsed.as_secs_f64());
        }
        LATEST_CHECKPOINT_TIMESTAMP.set(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs_f64(),
        );

        info!(
            "checkpoint {} downloaded and finalized: {:.2} GB in {:.1}s ({:.2} GB/s)",
            prefix,
            total_bytes as f64 * 1e-9,
            elapsed.as_secs_f64(),
            total_bytes as f64 * 1e-9 / elapsed.as_secs_f64(),
        );

        *self.last_prefix.lock().await = prefix;
        Ok(true)
    }

    async fn poll_and_download_o2(
        &self,
        o2_url: &str,
    ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
        let (store, base_prefix) =
            resolve_o2_store(o2_url, self.o2_store_override.as_ref()).await?;
        let Some(found) = discover_latest_o2_checkpoint(
            &store,
            &base_prefix,
            o2_url,
            self.o2_store_override.as_ref(),
        )
        .await?
        else {
            info!("poll(o2): no complete checkpoint found under {o2_url}");
            return Ok(false);
        };

        let exact_on_disk = self.has_exact_o2_mirror(&found.serving_prefix, &found.leaf_prefix);
        if found.from_serving_offer {
            let last_target = self.last_o2_target.lock().await;
            if last_target.as_ref()
                == Some(&(found.serving_prefix.clone(), found.leaf_prefix.clone()))
                && exact_on_disk
            {
                return Ok(false);
            }
            if exact_on_disk {
                let was_restart = last_target.is_none();
                drop(last_target);
                let pruned = self.prune_above_offer(&found.serving_prefix);
                *self.last_o2_target.lock().await =
                    Some((found.serving_prefix.clone(), found.leaf_prefix.clone()));
                *self.last_prefix.lock().await = found.serving_prefix;
                return Ok(!was_restart && pruned);
            }
        } else {
            let last = self.last_prefix.lock().await;
            if !last.is_empty() && found.serving_prefix <= *last {
                return Ok(false);
            }
            if last.is_empty() && exact_on_disk {
                drop(last);
                *self.last_o2_target.lock().await =
                    Some((found.serving_prefix.clone(), found.leaf_prefix.clone()));
                *self.last_prefix.lock().await = found.serving_prefix;
                return Ok(false);
            }
        }

        info!(
            "poll(o2): found new checkpoint {} at {} (from_serving_offer={})",
            found.serving_prefix, found.leaf_prefix, found.from_serving_offer
        );
        let t0 = Instant::now();
        let paths = CheckpointPaths::new_in(&self.root_dir, &found.serving_prefix);

        let total_bytes = match self
            .download_checkpoint_from_o2(&paths, &found.store, &found.leaf_prefix)
            .await
        {
            Ok(bytes) => bytes,
            Err(e) => {
                let _ = fs::remove_dir_all(&paths.staging_top);
                DOWNLOAD_ERRORS_TOTAL.inc();
                return Err(e);
            }
        };

        self.finalize_and_cleanup_with_ceiling(
            &paths,
            found
                .from_serving_offer
                .then_some(found.serving_prefix.as_str()),
        )?;
        self.record_o2_mirror_leaf(&found.serving_prefix, &found.leaf_prefix);

        let elapsed = t0.elapsed();
        DOWNLOAD_TOTAL.inc();
        DOWNLOAD_DURATION_SECONDS.observe(elapsed.as_secs_f64());
        DOWNLOAD_BYTES_TOTAL.inc_by(total_bytes as f64);
        if elapsed.as_secs_f64() > 0.0 {
            DOWNLOAD_RATE_BYTES_PER_SEC.observe(total_bytes as f64 / elapsed.as_secs_f64());
        }
        LATEST_CHECKPOINT_TIMESTAMP.set(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs_f64(),
        );

        info!(
            "checkpoint {} mirrored from O2 and finalized: {:.2} GB in {:.1}s ({:.2} GB/s)",
            found.serving_prefix,
            total_bytes as f64 * 1e-9,
            elapsed.as_secs_f64(),
            if elapsed.as_secs_f64() > 0.0 {
                total_bytes as f64 * 1e-9 / elapsed.as_secs_f64()
            } else {
                0.0
            },
        );

        *self.last_o2_target.lock().await =
            Some((found.serving_prefix.clone(), found.leaf_prefix.clone()));
        *self.last_prefix.lock().await = found.serving_prefix;
        Ok(true)
    }

    async fn download_checkpoint_from_o2(
        &self,
        paths: &CheckpointPaths,
        store: &Store,
        leaf_prefix: &str,
    ) -> Result<u64, Box<dyn std::error::Error + Send + Sync>> {
        let orbax_prefix = o2_join_prefix(leaf_prefix, "orbax-ckpt");
        let reader = StoreRangeReader::new(store.clone(), orbax_prefix);
        let shards = load_shard_sources_async(&reader, "")
            .await
            .map_err(|e| format!("o2 proxy ocdbt index: {e}"))?;

        let mut data_by_key: HashMap<String, Vec<OcdbtShard>> = HashMap::new();
        let mut zarr_meta_by_key: HashMap<String, OcdbtShard> = HashMap::new();
        for shard in shards {
            if let Some(key) = shard.name.strip_suffix("/zarr.json") {
                zarr_meta_by_key.insert(key.to_string(), shard);
            } else if is_zarr_data_chunk(&shard.name)
                && let Some(key) = array_key_from_chunk_name(&shard.name)
            {
                if is_skip_key(key) {
                    continue;
                }
                data_by_key.entry(key.to_string()).or_default().push(shard);
            }
        }

        let checksums_path = o2_join_path(leaf_prefix, "checksums.0.json");
        let checksums_bytes = if store
            .exists(&checksums_path, "o2-proxy-checksums-exists")
            .await
            .map_err(|e| format!("o2 proxy checksums exists: {e}"))?
        {
            Some(
                store
                    .get(&checksums_path, "o2-proxy-checksums")
                    .await
                    .map_err(|e| format!("o2 proxy checksums get: {e}"))?,
            )
        } else {
            None
        };

        let export_prefix = o2_join_prefix(leaf_prefix, "export");
        let export_objects = store
            .list(
                &ObjectPath::from(export_prefix.as_str()),
                "o2-proxy-export-list",
            )
            .await
            .unwrap_or_default();

        struct FlatFilePlan {
            rel_path: String,
            shards: Vec<OcdbtShard>,
            total_bytes: u64,
        }

        struct ColTransposePlan {
            key: String,
            col_shards: Vec<(String, usize, usize)>,
            total_rows: usize,
            row_start: usize,
            row_count: usize,
            row_size: usize,
            out_rel_path: String,
        }

        let mut flat_plans: Vec<FlatFilePlan> = Vec::new();
        let mut transpose_plans: Vec<ColTransposePlan> = Vec::new();

        let mut keys: Vec<String> = data_by_key.keys().cloned().collect();
        keys.sort();

        for key in keys {
            let mut list = data_by_key.remove(&key).unwrap_or_default();
            if is_row_sharded_table_key(&key) {
                list.sort_by_key(|a| shard_sort_key(&a.name));
                let Some((nseg, col_shards_per_seg)) = classify_2d_shards(&list) else {
                    list.sort_by_key(|s| chunk_sort_key(&s.name));
                    let total = list.len();
                    for (idx, shard) in list.into_iter().enumerate() {
                        if piece_owner(idx, total, self.num_servers) != self.server_index {
                            continue;
                        }
                        let sz = ocdbt_shard_len(&shard) as u64;
                        flat_plans.push(FlatFilePlan {
                            rel_path: format!("{key}/c/{idx}/0"),
                            shards: vec![shard],
                            total_bytes: sz,
                        });
                    }
                    continue;
                };

                if col_shards_per_seg == 1 {
                    for (seg, shard) in list.into_iter().enumerate() {
                        if piece_owner(seg, nseg, self.num_servers) != self.server_index {
                            continue;
                        }
                        let sz = ocdbt_shard_len(&shard) as u64;
                        flat_plans.push(FlatFilePlan {
                            rel_path: format!("{key}/c/{seg}/0"),
                            shards: vec![shard],
                            total_bytes: sz,
                        });
                    }
                } else if nseg == 1 {
                    let Some(zarr_shard) = zarr_meta_by_key.get(&key) else {
                        return Err(format!(
                            "o2 proxy: column-sharded {key} requires {key}/zarr.json in OCDBT"
                        )
                        .into());
                    };
                    let (total_rows, width, itemsize) =
                        read_zarr_2d_geometry(&reader, zarr_shard).await?;
                    let row_size = width * itemsize;
                    let (piece_idx, row_start, row_count) =
                        replica_row_slice(total_rows, self.server_index, self.num_servers);
                    if row_count == 0 {
                        continue;
                    }
                    let mut col_shards = Vec::with_capacity(list.len());
                    for s in list {
                        match s.value {
                            OcdbtValue::File {
                                fname,
                                offset,
                                size,
                            } => col_shards.push((fname, offset, size)),
                            OcdbtValue::Inline(_) => {
                                return Err(format!(
                                    "o2 proxy: inline column shard not supported for {key}"
                                )
                                .into());
                            }
                        }
                    }
                    transpose_plans.push(ColTransposePlan {
                        key: key.clone(),
                        col_shards,
                        total_rows,
                        row_start,
                        row_count,
                        row_size,
                        out_rel_path: format!("{key}/c/{piece_idx}/0"),
                    });
                } else {
                    return Err(format!(
                        "o2 proxy: unsupported 2D sharded layout for {key} (nseg={nseg}, cols={col_shards_per_seg})"
                    )
                    .into());
                }
            } else {
                list.sort_by_key(|s| chunk_sort_key(&s.name));
                let total_bytes: u64 = list.iter().map(|s| ocdbt_shard_len(s) as u64).sum();
                flat_plans.push(FlatFilePlan {
                    rel_path: format!("{key}/c/0"),
                    shards: list,
                    total_bytes,
                });
            }
        }

        let mut required: u64 = checksums_bytes.as_ref().map_or(0, |b| b.len() as u64);
        for obj in &export_objects {
            required = required.saturating_add(obj.size);
        }
        for plan in &flat_plans {
            required = required.saturating_add(plan.total_bytes);
        }
        for plan in &transpose_plans {
            required = required.saturating_add((plan.row_count * plan.row_size) as u64);
        }
        self.ensure_free_space(required)?;

        if paths.staging_top.exists() {
            fs::remove_dir_all(&paths.staging_top)?;
        }
        fs::create_dir_all(&paths.staging_dir)?;

        let mut total_written = 0u64;

        if let Some(ck) = checksums_bytes {
            tokio::fs::write(paths.staging_dir.join("checksums.0.json"), &ck).await?;
            total_written += ck.len() as u64;
        }
        for obj in export_objects {
            let loc = obj.location.as_ref().trim_matches('/');
            let rel = loc
                .strip_prefix(leaf_prefix.trim_matches('/'))
                .unwrap_or(loc)
                .trim_start_matches('/');
            if rel.is_empty() || rel.contains("..") {
                continue;
            }
            let bytes = store
                .get(&obj.location, rel)
                .await
                .map_err(|e| format!("o2 proxy export {rel}: {e}"))?;
            let dest = paths.staging_dir.join(rel);
            if let Some(parent) = dest.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            tokio::fs::write(&dest, &bytes).await?;
            total_written += bytes.len() as u64;
        }

        let reader_ref = &reader;
        let staging_dir = &paths.staging_dir;
        let concurrency = self.download_concurrency.clamp(1, O2_MIRROR_CONCURRENCY);
        {
            let futs: Vec<_> = flat_plans
                .into_iter()
                .map(|plan| async move {
                    let dest = staging_dir.join(&plan.rel_path);
                    if let Some(parent) = dest.parent() {
                        tokio::fs::create_dir_all(parent).await?;
                    }
                    let mut file = tokio::fs::File::create(&dest).await?;
                    let mut written = 0u64;
                    for shard in &plan.shards {
                        match &shard.value {
                            OcdbtValue::Inline(bytes) => {
                                let payload = inline_chunk_payload(bytes);
                                file.write_all(payload).await?;
                                written += payload.len() as u64;
                            }
                            OcdbtValue::File {
                                fname,
                                offset,
                                size,
                            } => {
                                let mut pos = 0usize;
                                while pos < *size {
                                    let len = cmp::min(O2_MIRROR_CHUNK_BYTES, *size - pos);
                                    let bytes = reader_ref
                                        .read_range(fname, (*offset + pos) as u64, len)
                                        .await
                                        .map_err(|e| io::Error::other(e.to_string()))?;
                                    if bytes.len() != len {
                                        return Err(io::Error::other(format!(
                                            "short O2 range read on {fname}: expected {len}, got {}",
                                            bytes.len()
                                        )));
                                    }
                                    file.write_all(&bytes).await?;
                                    pos += len;
                                    written += len as u64;
                                }
                            }
                        }
                    }
                    file.flush().await?;
                    Ok::<u64, io::Error>(written)
                })
                .collect();
            let mut stream = stream::iter(futs).buffer_unordered(concurrency);
            while let Some(res) = stream.next().await {
                total_written += res?;
            }
        }

        for plan in transpose_plans {
            let num_cols = plan.col_shards.len();
            if !plan.row_size.is_multiple_of(num_cols) {
                return Err(format!(
                    "o2 proxy: {} row_size {} not divisible by {} col shards",
                    plan.key, plan.row_size, num_cols
                )
                .into());
            }
            let col_width = plan.row_size / num_cols;
            let expected_shard_bytes = plan.total_rows * col_width;
            for (c, (_, _, sz)) in plan.col_shards.iter().enumerate() {
                if *sz != expected_shard_bytes {
                    return Err(format!(
                        "o2 proxy: {} col shard {c} has {sz} bytes, expected {expected_shard_bytes}",
                        plan.key
                    )
                    .into());
                }
            }

            let dest = paths.staging_dir.join(&plan.out_rel_path);
            if let Some(parent) = dest.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            let mut file = tokio::fs::File::create(&dest).await?;
            let rows_per_strip = cmp::max(1, O2_MIRROR_CHUNK_BYTES / col_width.max(1));
            let mut row_rel = 0usize;
            while row_rel < plan.row_count {
                let this_rows = cmp::min(rows_per_strip, plan.row_count - row_rel);
                let global_row = plan.row_start + row_rel;
                let mut strip_buf = vec![0u8; this_rows * plan.row_size];
                let shard_read_off = global_row * col_width;
                let shard_read_len = this_rows * col_width;

                for col_start in (0..num_cols).step_by(O2_COL_BLOCK_SHARDS) {
                    let col_end = cmp::min(col_start + O2_COL_BLOCK_SHARDS, num_cols);
                    let futs: Vec<_> = (col_start..col_end)
                        .map(|c| {
                            let (fname, base_off, _) = &plan.col_shards[c];
                            let off = (*base_off + shard_read_off) as u64;
                            async move {
                                let bytes = reader_ref
                                    .read_range(fname, off, shard_read_len)
                                    .await
                                    .map_err(|e| io::Error::other(e.to_string()))?;
                                if bytes.len() != shard_read_len {
                                    return Err(io::Error::other(format!(
                                        "short O2 col read on {fname}: expected {shard_read_len}, got {}",
                                        bytes.len()
                                    )));
                                }
                                Ok::<(usize, bytes::Bytes), io::Error>((c, bytes))
                            }
                        })
                        .collect();
                    let mut stream = stream::iter(futs).buffer_unordered(concurrency);
                    while let Some(res) = stream.next().await {
                        let (c, col_bytes) = res?;
                        for r in 0..this_rows {
                            let src_off = r * col_width;
                            let dst_off = r * plan.row_size + c * col_width;
                            strip_buf[dst_off..dst_off + col_width]
                                .copy_from_slice(&col_bytes[src_off..src_off + col_width]);
                        }
                    }
                }

                file.write_all(&strip_buf).await?;
                total_written += strip_buf.len() as u64;
                row_rel += this_rows;
            }
            file.flush().await?;
        }

        Ok(total_written)
    }

    async fn download_checkpoint(
        &self,
        paths: &CheckpointPaths,
        trainers: &[(SocketAddr, transport::Channel)],
        entries: &[Vec<(String, usize)>],
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let concurrency = self.download_concurrency.max(1);

        let mut seen_files = std::collections::HashSet::new();
        let mut deduped_entries: Vec<Vec<(String, usize)>> =
            entries.iter().map(|_| Vec::new()).collect();

        for (ch_idx, ch_entries) in entries.iter().enumerate() {
            for (name, size) in ch_entries {
                let local_name = paths.to_local(name);
                if seen_files.insert(local_name.to_string()) {
                    deduped_entries[ch_idx].push((name.clone(), *size));
                }
            }
        }

        let required: u64 = deduped_entries
            .iter()
            .flat_map(|v| v.iter())
            .map(|(_, s)| *s as u64)
            .sum();
        self.ensure_free_space(required)?;

        if paths.staging_top.exists() {
            fs::remove_dir_all(&paths.staging_top)?;
        }
        fs::create_dir_all(&paths.staging_dir)?;

        let total_deduped: usize = deduped_entries.iter().map(|e| e.len()).sum();
        let total_original: usize = entries.iter().map(|e| e.len()).sum();
        if total_deduped < total_original {
            info!(
                "deduplicated {total_original} -> {total_deduped} entries ({} replicated files skipped)",
                total_original - total_deduped,
            );
        }

        let mut handles = Vec::with_capacity(trainers.len());

        for (ch_idx, ((addr, channel), ch_entries)) in
            trainers.iter().zip(deduped_entries).enumerate()
        {
            if ch_entries.is_empty() {
                continue;
            }

            let extras = concurrency.saturating_sub(1);
            let mut pool = vec![channel.clone()];
            if extras > 0 {
                let extra = self.extra_trainer_channels(*addr, extras).await;
                if extra.len() < extras {
                    warn!(
                        "trainer {addr}: opened {}/{} extra connections; downloading on {}",
                        extra.len(),
                        extras,
                        extra.len() + 1
                    );
                }
                pool.extend(extra);
            }
            info!(
                "trainer {addr}: downloading on {} HTTP/2 connection(s) (concurrency={concurrency})",
                pool.len(),
            );

            let staging_dir = paths.staging_dir.clone();
            let grpc_prefix = paths.grpc_prefix.clone();
            let verify = self.verify_checksums;

            let handle = tokio::spawn(async move {
                download_channel_files(
                    &staging_dir,
                    &grpc_prefix,
                    pool,
                    &ch_entries,
                    ch_idx,
                    verify,
                )
                .await
            });
            handles.push(handle);
        }

        let results: Vec<_> = futures::future::join_all(handles).await;
        for result in results {
            match result {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    let _ = fs::remove_dir_all(&paths.staging_top);
                    return Err(e);
                }
                Err(e) => {
                    let _ = fs::remove_dir_all(&paths.staging_top);
                    return Err(Box::new(e));
                }
            }
        }

        Ok(())
    }

    fn finalize_and_cleanup(&self, paths: &CheckpointPaths) -> io::Result<()> {
        self.finalize_and_cleanup_with_ceiling(paths, None)
    }

    fn finalize_and_cleanup_with_ceiling(
        &self,
        paths: &CheckpointPaths,
        offer_ceiling: Option<&str>,
    ) -> io::Result<()> {
        if paths.final_dir.exists() {
            let _evicting = self.evict_guard.as_ref().map(|g| g.lock());
            match exchange_dirs_atomic(&paths.staging_top, &paths.final_dir) {
                Ok(()) => {
                    let _ = fs::remove_dir_all(&paths.staging_top);
                }
                Err(e)
                    if matches!(
                        e.raw_os_error(),
                        Some(libc::ENOSYS | libc::EINVAL | libc::EOPNOTSUPP)
                    ) =>
                {
                    let top_name = paths
                        .final_dir
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy();
                    let backup = paths.final_dir.with_file_name(format!(".{top_name}.old"));
                    if backup.exists() {
                        let _ = fs::remove_dir_all(&backup);
                    }
                    fs::rename(&paths.final_dir, &backup)?;
                    if let Err(err) = fs::rename(&paths.staging_top, &paths.final_dir) {
                        let _ = fs::rename(&backup, &paths.final_dir);
                        return Err(err);
                    }
                    let _ = fs::remove_dir_all(&backup);
                }
                Err(e) => return Err(e),
            }
        } else {
            fs::rename(&paths.staging_top, &paths.final_dir)?;
        }
        info!(
            "finalized: {} -> {}",
            paths.staging_top.display(),
            paths.final_dir.display(),
        );
        if let Some(offered) = offer_ceiling {
            self.prune_above_offer(offered);
        }
        self.cleanup_old_checkpoints();
        Ok(())
    }

    fn prune_above_offer(&self, offered_prefix: &str) -> bool {
        let Some(offered_top) = offered_prefix.split('/').next() else {
            return false;
        };
        let Ok(read_dir) = fs::read_dir(&self.root_dir) else {
            return false;
        };
        let _evicting = self.evict_guard.as_ref().map(|g| g.lock());
        let mut pruned = false;
        for entry in read_dir.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("elapsed_samples_")
                && entry.path().is_dir()
                && name.as_str() > offered_top
            {
                let path = entry.path();
                info!(
                    "rollback cleanup: removing checkpoint {} above offered {}",
                    path.display(),
                    offered_top
                );
                if let Err(e) = fs::remove_dir_all(&path) {
                    warn!(
                        "rollback cleanup: failed to remove {}: {}",
                        path.display(),
                        e
                    );
                } else {
                    pruned = true;
                }
            }
        }
        if pruned {
            self.prune_o2_mirror_index();
        }
        pruned
    }

    fn o2_mirror_index_path(&self) -> PathBuf {
        self.root_dir.join(".o2_mirrors.json")
    }

    fn read_o2_mirror_index(&self) -> BTreeMap<String, String> {
        fs::read(self.o2_mirror_index_path())
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    fn write_o2_mirror_index(&self, map: &BTreeMap<String, String>) {
        let path = self.o2_mirror_index_path();
        let tmp = self.root_dir.join(".o2_mirrors.json.tmp");
        if let Ok(bytes) = serde_json::to_vec(map)
            && fs::write(&tmp, bytes).is_ok()
        {
            let _ = fs::rename(&tmp, &path);
        }
    }

    fn record_o2_mirror_leaf(&self, serving_prefix: &str, leaf_prefix: &str) {
        let mut map = self.read_o2_mirror_index();
        map.retain(|prefix, _| self.root_dir.join(prefix).is_dir());
        map.insert(serving_prefix.to_string(), leaf_prefix.to_string());
        self.write_o2_mirror_index(&map);
    }

    fn prune_o2_mirror_index(&self) {
        let mut map = self.read_o2_mirror_index();
        let before = map.len();
        map.retain(|prefix, _| self.root_dir.join(prefix).is_dir());
        if map.len() != before {
            self.write_o2_mirror_index(&map);
        }
    }

    fn has_exact_o2_mirror(&self, serving_prefix: &str, leaf_prefix: &str) -> bool {
        if !self.root_dir.join(serving_prefix).is_dir() {
            return false;
        }
        self.read_o2_mirror_index()
            .get(serving_prefix)
            .is_some_and(|recorded| recorded == leaf_prefix)
    }

    fn cleanup_old_checkpoints(&self) {
        let Ok(read_dir) = fs::read_dir(&self.root_dir) else {
            return;
        };

        let mut elapsed_dirs: Vec<String> = read_dir
            .filter_map(|entry| {
                let entry = entry.ok()?;
                let name = entry.file_name().to_str()?.to_string();
                if name.starts_with("elapsed_samples_") && entry.path().is_dir() {
                    Some(name)
                } else {
                    None
                }
            })
            .collect();

        elapsed_dirs.sort();
        CHECKPOINTS_AVAILABLE.set(elapsed_dirs.len() as f64);

        if elapsed_dirs.len() > self.max_entries {
            let _evicting = self.evict_guard.as_ref().map(|g| g.lock());
            let to_remove = elapsed_dirs.len() - self.max_entries;
            for name in &elapsed_dirs[..to_remove] {
                let path = self.root_dir.join(name);
                info!("cleanup: removing old checkpoint {}", path.display());
                if let Err(e) = fs::remove_dir_all(&path) {
                    warn!("cleanup: failed to remove {}: {}", path.display(), e);
                }
            }
        }

        cleanup_stale_staging_dirs_in(&self.root_dir);
    }

    fn ensure_free_space(&self, required: u64) -> io::Result<()> {
        let needed = required + required / 20;

        cleanup_stale_staging_dirs_in(&self.root_dir);
        let mut free = free_bytes(&self.root_dir)?;
        if free >= needed {
            return Ok(());
        }

        let read_dir = fs::read_dir(&self.root_dir).map_err(|e| {
            io::Error::new(
                io::ErrorKind::StorageFull,
                format!(
                    "need {:.1} GiB but only {:.1} GiB free, and cannot enumerate {} to evict: {}",
                    needed as f64 / (1u64 << 30) as f64,
                    free as f64 / (1u64 << 30) as f64,
                    self.root_dir.display(),
                    e,
                ),
            )
        })?;
        let mut elapsed_dirs: Vec<String> = read_dir
            .filter_map(|entry| {
                let entry = entry.ok()?;
                let name = entry.file_name().to_str()?.to_string();
                (name.starts_with("elapsed_samples_") && entry.path().is_dir()).then_some(name)
            })
            .collect();
        elapsed_dirs.sort();

        let _evicting = self.evict_guard.as_ref().map(|g| g.lock());
        while free < needed && elapsed_dirs.len() > 1 {
            let name = elapsed_dirs.remove(0);
            let path = self.root_dir.join(&name);
            warn!(
                "low space: need {:.1} GiB, {:.1} GiB free — evicting old checkpoint {}",
                needed as f64 / (1u64 << 30) as f64,
                free as f64 / (1u64 << 30) as f64,
                path.display(),
            );
            if let Err(e) = fs::remove_dir_all(&path) {
                warn!("eviction failed for {}: {}", path.display(), e);
                break;
            }
            free = free_bytes(&self.root_dir)?;
        }

        if free < needed {
            return Err(io::Error::new(
                io::ErrorKind::StorageFull,
                format!(
                    "not enough space for checkpoint: need {:.1} GiB, {:.1} GiB free after eviction",
                    needed as f64 / (1u64 << 30) as f64,
                    free as f64 / (1u64 << 30) as f64,
                ),
            ));
        }
        Ok(())
    }

    pub fn has_existing_checkpoints(&self) -> bool {
        let Ok(read_dir) = fs::read_dir(&self.root_dir) else {
            return false;
        };
        read_dir.filter_map(|e| e.ok()).any(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("elapsed_samples_"))
                && e.path().is_dir()
        })
    }
}

async fn download_channel_files(
    staging_dir: &Path,
    grpc_prefix: &str,
    channels: Vec<transport::Channel>,
    entries: &[(String, usize)],
    ch_idx: usize,
    _verify_checksums: bool,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let t0 = Instant::now();
    let mut total_bytes: usize = 0;

    for (name, size) in entries {
        let local_name = name.strip_prefix(grpc_prefix).unwrap_or(name);
        let file_path = staging_dir.join(local_name);
        if let Some(parent) = file_path.parent() {
            fs::create_dir_all(parent)?;
        }
        if *size == 0 {
            fs::File::create(&file_path)?;
        }
    }

    let n_conns = channels.len().max(1);
    let sem = Arc::new(tokio::sync::Semaphore::new(n_conns));
    let mut handles = Vec::new();
    let mut chunk_idx = 0usize;

    for (name, size) in entries {
        if *size == 0 {
            continue;
        }

        let local_name = name.strip_prefix(grpc_prefix).unwrap_or(name);
        let file_path = staging_dir.join(local_name);

        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&file_path)
            .map_err(|e| format!("failed to create {}: {}", file_path.display(), e))?;
        file.set_len(*size as u64).map_err(|e| {
            format!(
                "failed to set_len({}) on {}: {}",
                size,
                file_path.display(),
                e
            )
        })?;
        let mmap_inner = unsafe { MmapMut::map_mut(&file) }
            .map_err(|e| format!("failed to mmap {}: {}", file_path.display(), e))?;
        if mmap_inner.len() != *size {
            return Err(format!(
                "mmap size mismatch for {}: expected {}, got {} (name={}, local_name={})",
                file_path.display(),
                size,
                mmap_inner.len(),
                name,
                local_name,
            )
            .into());
        }
        let mmap = Arc::new(parking_lot::Mutex::new(mmap_inner));

        let chunk_size = DEFAULT_CHUNK_SIZE;
        let mut offset = 0usize;
        while offset < *size {
            let this_chunk = cmp::min(chunk_size, *size - offset);
            let channel = channels[chunk_idx % n_conns].clone();
            chunk_idx += 1;
            let name = name.clone();
            let sem = sem.clone();
            let mmap = mmap.clone();
            let chunk_offset = offset;

            let handle = tokio::spawn(async move {
                let _permit = sem.acquire().await.unwrap();
                download_chunk(channel, &name, chunk_offset, this_chunk, &mmap, ch_idx).await
            });
            handles.push(handle);
            offset += this_chunk;
        }

        total_bytes += size;
    }

    let results: Vec<_> = futures::future::join_all(handles).await;
    for result in results {
        match result {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(e),
            Err(e) => return Err(Box::new(e)),
        }
    }

    let elapsed = t0.elapsed();
    CHANNEL_DOWNLOAD_DURATION_SECONDS.observe(elapsed.as_secs_f64());
    if elapsed.as_secs_f64() > 0.0 {
        CHANNEL_DOWNLOAD_RATE_BYTES_PER_SEC.observe(total_bytes as f64 / elapsed.as_secs_f64());
    }
    info!(
        "channel {}: downloaded {} files, {:.2} GB in {:.1}s ({:.2} GB/s) [connections={}]",
        ch_idx,
        entries.len(),
        total_bytes as f64 * 1e-9,
        elapsed.as_secs_f64(),
        if elapsed.as_secs_f64() > 0.0 {
            total_bytes as f64 * 1e-9 / elapsed.as_secs_f64()
        } else {
            0.0
        },
        n_conns,
    );

    Ok(())
}

async fn download_chunk(
    channel: transport::Channel,
    name: &str,
    offset: usize,
    size: usize,
    mmap: &Arc<parking_lot::Mutex<MmapMut>>,
    ch_idx: usize,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let padded = size + 64;
    let mut buf = vec![0u8; padded];
    let buf_ref: &'static mut [u8] = unsafe { std::mem::transmute(&mut buf[..]) };

    let (bytes_written, _checksum) = send_entries(
        channel,
        vec![name.as_bytes().to_vec()],
        vec![offset],
        vec![size],
        buf_ref,
        String::new(),
        #[cfg(target_os = "linux")]
        (Vec::new(), Arc::new(Vec::new()), Arc::new(Vec::new())),
    )
    .await;

    if bytes_written == usize::MAX {
        return Err(format!(
            "channel {}: gRPC transfer failed for {} (offset={}, size={})",
            ch_idx, name, offset, size,
        )
        .into());
    }
    if bytes_written != size {
        return Err(format!(
            "channel {}: size mismatch for {} offset={}: expected {}, got {}",
            ch_idx, name, offset, size, bytes_written,
        )
        .into());
    }

    {
        let mut mmap_guard = mmap.lock();
        mmap_guard[offset..offset + size].copy_from_slice(&buf[..size]);
    }

    Ok(())
}

fn assign_trainer_channels(
    connected: Vec<(SocketAddr, transport::Channel)>,
    num_trainers: Option<usize>,
    server_index: usize,
    num_servers: usize,
) -> Result<Vec<(SocketAddr, transport::Channel)>, io::Error> {
    let total_trainers = if let Some(expected) = num_trainers {
        if connected.len() < expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "only {} trainers reachable but --num-trainers expects {}",
                    connected.len(),
                    expected,
                ),
            ));
        }
        expected
    } else {
        connected.len()
    };

    if !total_trainers.is_multiple_of(num_servers) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "connected trainer count {} is not divisible by num_servers {}",
                total_trainers, num_servers,
            ),
        ));
    }

    let per_server = total_trainers / num_servers;
    let start = server_index * per_server;

    let my_slice: Vec<_> = connected
        .into_iter()
        .take(total_trainers)
        .skip(start)
        .take(per_server)
        .collect();

    let my_ips: Vec<_> = my_slice.iter().map(|(addr, _)| addr.to_string()).collect();

    info!(
        "{} trainers reachable (sorted by IP), this server (index {}) mirrors {}-{}: {:?}",
        total_trainers,
        server_index,
        start,
        start + per_server - 1,
        my_ips,
    );

    Ok(my_slice)
}

fn free_bytes(path: &Path) -> io::Result<u64> {
    let stat = nix::sys::statvfs::statvfs(path)
        .map_err(|e| io::Error::other(format!("statvfs({}): {}", path.display(), e)))?;
    #[allow(clippy::unnecessary_cast)]
    let free = stat.blocks_available() as u64 * stat.fragment_size() as u64;
    Ok(free)
}

pub fn cleanup_stale_staging_dirs() {
    cleanup_stale_staging_dirs_in(Path::new(ROOT_DIR));
}

fn exchange_dirs_atomic(a: &Path, b: &Path) -> io::Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let c_a = CString::new(a.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL byte in path"))?;
    let c_b = CString::new(b.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL byte in path"))?;
    let rc = unsafe {
        libc::syscall(
            libc::SYS_renameat2,
            libc::AT_FDCWD,
            c_a.as_ptr(),
            libc::AT_FDCWD,
            c_b.as_ptr(),
            libc::RENAME_EXCHANGE,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

fn cleanup_stale_staging_dirs_in(root_dir: &Path) {
    let Ok(read_dir) = fs::read_dir(root_dir) else {
        return;
    };
    for entry in read_dir.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with(".elapsed_samples_") && entry.path().is_dir() {
            let path = entry.path();
            if let Some(stem) = name.strip_prefix('.').and_then(|s| s.strip_suffix(".old")) {
                let live = root_dir.join(stem);
                if !live.exists() {
                    info!(
                        "cleanup: restoring interrupted swap backup {} -> {}",
                        path.display(),
                        live.display()
                    );
                    if let Err(e) = fs::rename(&path, &live) {
                        warn!(
                            "cleanup: failed to restore backup {} -> {} (leaving in place): {}",
                            path.display(),
                            live.display(),
                            e
                        );
                    }
                    continue;
                }
            }
            info!("cleanup: removing stale staging dir {}", path.display());
            let _ = fs::remove_dir_all(&path);
        }
    }
}

fn extract_prefix(name: &str) -> Option<&str> {
    let i = name.find('/')?;
    let j = name[i + 1..].find('/')?;
    Some(&name[..i + j + 1])
}

fn find_latest_complete_prefix(
    entries: &[Vec<(String, usize)>],
    num_channels: usize,
) -> Option<String> {
    let mut counts = BTreeMap::<String, usize>::new();
    for channel_entries in entries {
        let mut seen_prefixes = std::collections::HashSet::new();
        for (name, _) in channel_entries {
            if let Some(prefix) = extract_prefix(name)
                && seen_prefixes.insert(prefix.to_string())
            {
                *counts.entry(prefix.to_string()).or_default() += 1;
            }
        }
    }

    let mut latest: Option<String> = None;
    for (prefix, count) in &counts {
        if *count == num_channels {
            latest = Some(prefix.clone());
        }
    }
    latest
}

struct O2CheckpointFound {
    store: Store,
    leaf_prefix: String,
    serving_prefix: String,
    from_serving_offer: bool,
}

fn o2_join_prefix(base: &str, child: &str) -> String {
    let base = base.trim_matches('/');
    let child = child.trim_matches('/');
    if base.is_empty() {
        child.to_string()
    } else if child.is_empty() {
        base.to_string()
    } else {
        format!("{base}/{child}")
    }
}

fn o2_join_path(base: &str, child: &str) -> ObjectPath {
    ObjectPath::from(o2_join_prefix(base, child))
}

async fn resolve_o2_store(
    url: &str,
    override_store: Option<&Store>,
) -> Result<(Store, String), Box<dyn std::error::Error + Send + Sync>> {
    let (_, _, path) = parse_storage_url(url)?;
    let prefix = path.as_ref().trim_matches('/').to_string();
    if let Some(store) = override_store {
        return Ok((store.clone(), prefix));
    }
    let (store, _) = get_store_async(url).await?;
    Ok((store, prefix))
}

fn discover_root_prefix(prefix: &str) -> String {
    let parts: Vec<&str> = prefix
        .trim_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();
    if let Some(last) = parts.last()
        && last.starts_with("elapsed_samples_")
    {
        return parts[..parts.len() - 1].join("/");
    }
    if parts.len() >= 2 && parts[parts.len() - 2].starts_with("elapsed_samples_") {
        return parts[..parts.len() - 2].join("/");
    }
    parts.join("/")
}

fn parse_elapsed_from_path(path: &str) -> Option<u64> {
    for seg in path.trim_matches('/').split('/').rev() {
        if let Some(n) = seg.strip_prefix("elapsed_samples_")
            && let Ok(v) = n.parse::<u64>()
        {
            return Some(v);
        }
    }
    None
}

async fn is_completed_o2_ocdbt_leaf(
    store: &Store,
    leaf_prefix: &str,
) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
    let has_commit = store
        .exists(
            &o2_join_path(leaf_prefix, "_o2/commit.json"),
            "o2-proxy-commit",
        )
        .await
        .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })?;
    if !has_commit {
        let has_completed = store
            .exists(
                &o2_join_path(leaf_prefix, "completed"),
                "o2-proxy-completed",
            )
            .await
            .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })?
            || store
                .exists(
                    &o2_join_path(leaf_prefix, ".COMPLETED"),
                    "o2-proxy-dot-completed",
                )
                .await
                .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })?;
        if !has_completed {
            return Ok(false);
        }
        let mirror = store
            .list_delimited(&o2_join_path(leaf_prefix, "_o2"), "o2-proxy-mirror-dir")
            .await
            .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })?;
        if !mirror.objects.is_empty() || !mirror.common_prefixes.is_empty() {
            return Ok(false);
        }
    }
    let has_manifest = store
        .exists(
            &o2_join_path(leaf_prefix, "orbax-ckpt/manifest.ocdbt"),
            "o2-proxy-manifest",
        )
        .await
        .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })?;
    Ok(has_manifest)
}

async fn check_o2_serving_offer(
    store: &Store,
    prefix: &str,
    o2_url: &str,
    override_store: Option<&Store>,
) -> Result<Option<Option<O2CheckpointFound>>, Box<dyn std::error::Error + Send + Sync>> {
    let offer_path = o2_join_path(prefix, "serving_offer.json");
    if !store
        .exists(&offer_path, "o2-proxy-offer-exists")
        .await
        .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })?
    {
        return Ok(None);
    }
    let raw = store
        .get(&offer_path, "o2-proxy-offer-get")
        .await
        .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })?;
    let v: serde_json::Value = serde_json::from_slice(&raw)?;
    let target = v
        .get("target_url")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .trim();
    if target.is_empty() {
        return Ok(Some(None));
    }
    let (target_store, leaf_prefix) = if is_storage_url(target) {
        resolve_o2_store(target, override_store).await?
    } else {
        (store.clone(), target.trim_matches('/').to_string())
    };
    if !is_completed_o2_ocdbt_leaf(&target_store, &leaf_prefix).await? {
        return Err(format!("o2 proxy: serving_offer target {target} is incomplete").into());
    }
    let serving_prefix = if let Some(sp) = v.get("serving_prefix").and_then(|s| s.as_str())
        && !sp.trim().is_empty()
    {
        sp.trim_matches('/').to_string()
    } else {
        let elapsed = v
            .get("elapsed_samples")
            .and_then(|e| e.as_u64())
            .or_else(|| parse_elapsed_from_path(target))
            .ok_or_else(|| {
                format!("o2 proxy: serving_offer.json missing elapsed_samples ({o2_url})")
            })?;
        let run_id = leaf_prefix
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty() && !s.starts_with("elapsed_samples_"))
            .unwrap_or("o2");
        format!("elapsed_samples_{elapsed:018}/{run_id}")
    };
    Ok(Some(Some(O2CheckpointFound {
        store: target_store,
        leaf_prefix,
        serving_prefix,
        from_serving_offer: true,
    })))
}

async fn discover_latest_o2_checkpoint(
    store: &Store,
    base_prefix: &str,
    o2_url: &str,
    override_store: Option<&Store>,
) -> Result<Option<O2CheckpointFound>, Box<dyn std::error::Error + Send + Sync>> {
    let root_prefix = discover_root_prefix(base_prefix);

    if let Some(decision) =
        check_o2_serving_offer(store, base_prefix, o2_url, override_store).await?
    {
        return Ok(decision);
    }
    if root_prefix != base_prefix
        && let Some(decision) =
            check_o2_serving_offer(store, &root_prefix, o2_url, override_store).await?
    {
        return Ok(decision);
    }

    let listed = store
        .list_delimited(&ObjectPath::from(root_prefix.as_str()), "o2-proxy-discover")
        .await
        .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })?;
    let mut candidates: Vec<(u64, String)> = listed
        .common_prefixes
        .into_iter()
        .filter_map(|p| {
            let s = p.as_ref().trim_matches('/').to_string();
            let last = s.rsplit('/').next()?;
            let elapsed = last.strip_prefix("elapsed_samples_")?.parse::<u64>().ok()?;
            Some((elapsed, s))
        })
        .collect();
    candidates.sort_by_key(|a| std::cmp::Reverse(a.0));

    for (elapsed, elapsed_prefix) in candidates {
        if is_completed_o2_ocdbt_leaf(store, &elapsed_prefix).await? {
            return Ok(Some(O2CheckpointFound {
                store: store.clone(),
                leaf_prefix: elapsed_prefix,
                serving_prefix: format!("elapsed_samples_{elapsed:018}/o2"),
                from_serving_offer: false,
            }));
        }
        let sub_listed = store
            .list_delimited(
                &ObjectPath::from(elapsed_prefix.as_str()),
                "o2-proxy-discover-run",
            )
            .await
            .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })?;
        for sub in sub_listed.common_prefixes {
            let sub_str = sub.as_ref().trim_matches('/').to_string();
            let run_id = sub_str.rsplit('/').next().unwrap_or("");
            if run_id.is_empty()
                || run_id == "orbax-ckpt"
                || run_id == "_o2"
                || run_id.starts_with('.')
            {
                continue;
            }
            if is_completed_o2_ocdbt_leaf(store, &sub_str).await? {
                let serving_prefix = format!("elapsed_samples_{elapsed:018}/{run_id}");
                return Ok(Some(O2CheckpointFound {
                    store: store.clone(),
                    leaf_prefix: sub_str,
                    serving_prefix,
                    from_serving_offer: false,
                }));
            }
        }
    }

    Ok(None)
}

fn is_zarr_data_chunk(name: &str) -> bool {
    name.contains("/c/") || name.ends_with("/c")
}

fn array_key_from_chunk_name(name: &str) -> Option<&str> {
    name.split_once("/c/")
        .map(|(key, _)| key)
        .or_else(|| name.strip_suffix("/c"))
}

fn is_skip_key(key: &str) -> bool {
    matches!(key, "opt_state")
        || key.starts_with("opt_state.")
        || key.starts_with("rce_ema")
        || key.starts_with("calib_ema")
        || key.starts_with("offset_keys")
        || key.starts_with("offset_values")
        || key.contains("in_out_embed.embeddings")
}

fn is_row_sharded_table_key(key: &str) -> bool {
    key == "emb_table" || key == "post_embeddings.embeddings"
}

fn inline_chunk_payload(bytes: &[u8]) -> &[u8] {
    if bytes.len() >= OCDBT_VALUE_HASH_LEN {
        &bytes[..bytes.len() - OCDBT_VALUE_HASH_LEN]
    } else {
        bytes
    }
}

fn ocdbt_shard_len(shard: &OcdbtShard) -> usize {
    match &shard.value {
        OcdbtValue::Inline(b) => inline_chunk_payload(b).len(),
        OcdbtValue::File { size, .. } => *size,
    }
}

fn shard_sort_key(name: &str) -> Option<(usize, usize)> {
    let mut parts = name.rsplit('/');
    let idx = parts.next()?.parse().ok()?;
    let seg = parts.next()?.parse().ok()?;
    Some((seg, idx))
}

fn chunk_sort_key(name: &str) -> Vec<usize> {
    name.split('/')
        .skip_while(|p| *p != "c")
        .skip(1)
        .filter_map(|p| p.parse().ok())
        .collect()
}

fn classify_2d_shards(sorted: &[OcdbtShard]) -> Option<(usize, usize)> {
    if sorted.is_empty() {
        return None;
    }
    let (max_seg, _) = shard_sort_key(&sorted.last()?.name)?;
    let nseg = max_seg + 1;
    if sorted.len() < nseg || !sorted.len().is_multiple_of(nseg) {
        return None;
    }
    let cols = sorted.len() / nseg;
    for (i, s) in sorted.iter().enumerate() {
        let want = (i / cols, i % cols);
        if shard_sort_key(&s.name) != Some(want) {
            return None;
        }
    }
    Some((nseg, cols))
}

fn piece_owner(piece_idx: usize, total_pieces: usize, num_servers: usize) -> usize {
    let num_servers = num_servers.max(1);
    if total_pieces == 0 {
        return 0;
    }
    if total_pieces < num_servers {
        return piece_idx % num_servers;
    }
    (piece_idx * num_servers) / total_pieces
}

fn replica_row_slice(
    total_rows: usize,
    server_index: usize,
    num_servers: usize,
) -> (usize, usize, usize) {
    let num_servers = num_servers.max(1);
    if total_rows.is_multiple_of(num_servers) && total_rows >= num_servers {
        let per = total_rows / num_servers;
        (server_index, server_index * per, per)
    } else if server_index == 0 {
        (0, 0, total_rows)
    } else {
        (server_index, total_rows, 0)
    }
}

fn dtype_itemsize(dtype: &str) -> Option<usize> {
    match dtype {
        "int8" | "uint8" | "bool" => Some(1),
        "bfloat16" | "float16" | "int16" | "uint16" => Some(2),
        "float32" | "int32" | "uint32" => Some(4),
        "float64" | "int64" | "uint64" => Some(8),
        _ => None,
    }
}

async fn read_zarr_2d_geometry(
    reader: &dyn AsyncRangeReader,
    shard: &OcdbtShard,
) -> Result<(usize, usize, usize), Box<dyn std::error::Error + Send + Sync>> {
    let raw: Vec<u8> = match &shard.value {
        OcdbtValue::Inline(b) => b.clone(),
        OcdbtValue::File {
            fname,
            offset,
            size,
        } => reader
            .read_range(fname, *offset as u64, *size)
            .await
            .map_err(|e| format!("read zarr.json: {e}"))?
            .to_vec(),
    };
    let parse = |b: &[u8]| -> Option<(usize, usize, usize)> {
        let v: serde_json::Value = serde_json::from_slice(b).ok()?;
        let shape = v.get("shape")?.as_array()?;
        if shape.len() != 2 {
            return None;
        }
        let rows = shape[0].as_u64()? as usize;
        let width = shape[1].as_u64()? as usize;
        let dtype = v.get("data_type").and_then(|d| d.as_str())?;
        let itemsize = dtype_itemsize(dtype)?;
        Some((rows, width, itemsize))
    };
    if let Some(g) = parse(&raw) {
        return Ok(g);
    }
    if raw.len() > OCDBT_VALUE_HASH_LEN
        && let Some(g) = parse(&raw[..raw.len() - OCDBT_VALUE_HASH_LEN])
    {
        return Ok(g);
    }
    if let Some(end) = raw.iter().rposition(|&b| b == b'}')
        && let Some(g) = parse(&raw[..=end])
    {
        return Ok(g);
    }
    Err(format!("o2 proxy: could not parse 2D zarr.json for {}", shard.name).into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint_store::CheckpointStore;
    use bytes::Bytes;
    use object_store::ObjectStore;
    use object_store::memory::InMemory;

    fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn wrap_outer(magic: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let compressed = zstd::stream::encode_all(payload, 0).unwrap();
        let total = 14 + compressed.len() + 4;
        let mut raw = Vec::with_capacity(total);
        raw.extend_from_slice(magic);
        raw.extend_from_slice(&(total as u64).to_le_bytes());
        raw.extend_from_slice(&[0u8, 1u8]);
        raw.extend_from_slice(&compressed);
        raw.extend_from_slice(&[0u8; 4]);
        raw
    }

    fn encode_names(names: &[&str], extra_lens: Option<&[usize]>, out: &mut Vec<u8>) {
        encode_varint(names.len() as u64, out);
        for _ in 1..names.len() {
            encode_varint(0, out);
        }
        for n in names {
            encode_varint(n.len() as u64, out);
        }
        if let Some(lens) = extra_lens {
            for &l in lens {
                encode_varint(l as u64, out);
            }
        }
        for n in names {
            out.extend_from_slice(n.as_bytes());
        }
    }

    async fn seed_ocdbt_leaf(
        store: &Store,
        leaf_prefix: &str,
        entries: Vec<(&str, Vec<u8>, bool)>,
        checksums_json: Option<&str>,
    ) {
        let orbax = o2_join_prefix(leaf_prefix, "orbax-ckpt");
        let mut data_file = Vec::new();
        let mut key_names = Vec::new();
        let mut val_lens = Vec::new();
        let mut val_kinds = Vec::new();
        let mut ind_offsets = Vec::new();
        let mut inline_blobs = Vec::new();

        for (key, payload, is_inline) in entries {
            key_names.push(key);
            if is_inline {
                let mut blob = payload;
                blob.extend_from_slice(&[0xEEu8; OCDBT_VALUE_HASH_LEN]);
                val_lens.push(blob.len());
                val_kinds.push(0u64);
                inline_blobs.push(blob);
            } else {
                let off = data_file.len();
                let sz = payload.len();
                data_file.extend_from_slice(&payload);
                data_file.extend_from_slice(&[0u8; OCDBT_VALUE_HASH_LEN]);
                val_lens.push(sz + OCDBT_VALUE_HASH_LEN);
                val_kinds.push(1u64);
                ind_offsets.push(off);
            }
        }

        let mut leaf_payload = Vec::new();
        leaf_payload.push(0u8);
        encode_names(&["d/0"], Some(&[0]), &mut leaf_payload);
        encode_names(&key_names, None, &mut leaf_payload);
        for l in &val_lens {
            encode_varint(*l as u64, &mut leaf_payload);
        }
        for k in &val_kinds {
            encode_varint(*k, &mut leaf_payload);
        }
        for _ in 0..ind_offsets.len() {
            encode_varint(0, &mut leaf_payload);
        }
        for off in &ind_offsets {
            encode_varint(*off as u64, &mut leaf_payload);
        }
        for blob in inline_blobs {
            leaf_payload.extend_from_slice(&blob);
        }

        let node_bytes = wrap_outer(&[0x0c, 0xdb, 0x20, 0xde], &leaf_payload);
        let node_offset = data_file.len();
        data_file.extend_from_slice(&node_bytes);

        let mut man_payload = Vec::new();
        man_payload.extend_from_slice(&[0u8; 16]);
        man_payload.push(0u8);
        encode_varint(1024, &mut man_payload);
        encode_varint(1024, &mut man_payload);
        encode_varint(4, &mut man_payload);
        man_payload.push(1u8);
        man_payload.extend_from_slice(&[0u8; 4]);
        encode_names(&["d/0"], Some(&[0]), &mut man_payload);
        encode_varint(1, &mut man_payload);
        encode_varint(1, &mut man_payload);
        encode_varint(0, &mut man_payload);
        encode_varint(0, &mut man_payload);
        encode_varint(node_offset as u64, &mut man_payload);
        encode_varint(node_bytes.len() as u64, &mut man_payload);
        encode_varint(key_names.len() as u64, &mut man_payload);
        encode_varint(node_bytes.len() as u64, &mut man_payload);
        encode_varint(0, &mut man_payload);
        man_payload.extend_from_slice(&[0u8; 8]);
        let man_bytes = wrap_outer(&[0x0c, 0xdb, 0x3a, 0x2a], &man_payload);

        store
            .put(
                &o2_join_path(leaf_prefix, "completed"),
                Bytes::from_static(b"ok"),
                "c",
            )
            .await
            .unwrap();
        if let Some(ck) = checksums_json {
            store
                .put(
                    &o2_join_path(leaf_prefix, "checksums.0.json"),
                    Bytes::from(ck.as_bytes().to_vec()),
                    "ck",
                )
                .await
                .unwrap();
        }
        store
            .put(
                &o2_join_path(&orbax, "manifest.ocdbt"),
                Bytes::from(man_bytes),
                "m",
            )
            .await
            .unwrap();
        store
            .put(&o2_join_path(&orbax, "d/0"), Bytes::from(data_file), "d0")
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn o2_proxy_mirrors_row_sharded_and_dense_across_two_replicas() {
        let mem: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let store = Store::ObjectStore(Arc::new(CheckpointStore::from_object_store(mem)));
        let leaf = "runs/r1/elapsed_samples_000000000000001000/r0";

        let dense_w = vec![0x11u8; 32];
        let emb_segs: Vec<Vec<u8>> = (0..4u8).map(|i| vec![0xA0 + i; 64]).collect();
        let pe_segs: Vec<Vec<u8>> = (0..2u8).map(|i| vec![0xC0 + i; 48]).collect();
        let ck = r#"{"global_checksums":{"params.w":123}}"#;

        let mut entries = vec![
            ("params.w/c/0", dense_w.clone(), true),
            ("params.vec/c/0", vec![0u8; 4], true),
            ("params.vec/c/1", vec![1u8; 4], true),
            ("params.vec/c/10", vec![10u8; 4], true),
            ("params.vec/c/2", vec![2u8; 4], true),
            ("params.vec/c/3", vec![3u8; 4], true),
            ("params.vec/c/4", vec![4u8; 4], true),
            ("params.vec/c/5", vec![5u8; 4], true),
            ("params.vec/c/6", vec![6u8; 4], true),
            ("params.vec/c/7", vec![7u8; 4], true),
            ("params.vec/c/8", vec![8u8; 4], true),
            ("params.vec/c/9", vec![9u8; 4], true),
            ("opt_state.m/c/0", vec![0xFFu8; 16], false),
            ("emb_table/c/0/0", emb_segs[0].clone(), false),
            ("emb_table/c/1/0", emb_segs[1].clone(), false),
            ("emb_table/c/2/0", emb_segs[2].clone(), false),
            ("emb_table/c/3/0", emb_segs[3].clone(), false),
            (
                "post_embeddings.embeddings/c/0/0",
                pe_segs[0].clone(),
                false,
            ),
            (
                "post_embeddings.embeddings/c/1/0",
                pe_segs[1].clone(),
                false,
            ),
        ];
        entries.sort_by(|a, b| a.0.cmp(b.0));

        seed_ocdbt_leaf(&store, leaf, entries, Some(ck)).await;

        let dir0 = tempfile::tempdir().unwrap();
        let dir1 = tempfile::tempdir().unwrap();
        let o2_url = "o2://test-bucket/runs/r1";
        let p0 = CheckpointProxy::new(
            String::new(),
            0,
            2,
            None,
            2,
            true,
            4,
            Duration::from_secs(30),
        )
        .with_o2_checkpoint_url(o2_url)
        .with_o2_store(store.clone())
        .with_root_dir(dir0.path());
        let p1 = CheckpointProxy::new(
            String::new(),
            1,
            2,
            None,
            2,
            true,
            4,
            Duration::from_secs(30),
        )
        .with_o2_checkpoint_url(o2_url)
        .with_o2_store(store.clone())
        .with_root_dir(dir1.path());

        assert!(p0.poll_and_download_o2(o2_url).await.unwrap());
        assert!(p1.poll_and_download_o2(o2_url).await.unwrap());
        assert!(!p0.poll_and_download_o2(o2_url).await.unwrap());

        let restarted = CheckpointProxy::new(
            String::new(),
            0,
            2,
            None,
            2,
            true,
            4,
            Duration::from_secs(30),
        )
        .with_o2_checkpoint_url(o2_url)
        .with_o2_store(store)
        .with_root_dir(dir0.path());
        assert!(!restarted.poll_and_download_o2(o2_url).await.unwrap());

        let base0 = dir0.path().join("elapsed_samples_000000000000001000/r0");
        let base1 = dir1.path().join("elapsed_samples_000000000000001000/r0");

        let want_vec: Vec<u8> = (0..=10u8).flat_map(|i| vec![i; 4]).collect();

        for base in [&base0, &base1] {
            assert_eq!(fs::read(base.join("params.w/c/0")).unwrap(), dense_w);
            assert_eq!(fs::read(base.join("params.vec/c/0")).unwrap(), want_vec);
            assert_eq!(
                fs::read_to_string(base.join("checksums.0.json")).unwrap(),
                ck
            );
            assert!(!base.join("opt_state.m").exists());
        }

        assert_eq!(
            fs::read(base0.join("emb_table/c/0/0")).unwrap(),
            emb_segs[0]
        );
        assert_eq!(
            fs::read(base0.join("emb_table/c/1/0")).unwrap(),
            emb_segs[1]
        );
        assert!(!base0.join("emb_table/c/2/0").exists());
        assert!(!base0.join("emb_table/c/3/0").exists());
        assert_eq!(
            fs::read(base0.join("post_embeddings.embeddings/c/0/0")).unwrap(),
            pe_segs[0]
        );
        assert!(!base0.join("post_embeddings.embeddings/c/1/0").exists());

        assert!(!base1.join("emb_table/c/0/0").exists());
        assert!(!base1.join("emb_table/c/1/0").exists());
        assert_eq!(
            fs::read(base1.join("emb_table/c/2/0")).unwrap(),
            emb_segs[2]
        );
        assert_eq!(
            fs::read(base1.join("emb_table/c/3/0")).unwrap(),
            emb_segs[3]
        );
        assert!(!base1.join("post_embeddings.embeddings/c/0/0").exists());
        assert_eq!(
            fs::read(base1.join("post_embeddings.embeddings/c/1/0")).unwrap(),
            pe_segs[1]
        );
    }

    #[tokio::test]
    async fn o2_proxy_transposes_column_sharded_emb_table_across_replicas() {
        let mem: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let store = Store::ObjectStore(Arc::new(CheckpointStore::from_object_store(mem)));
        let leaf = "col/elapsed_samples_000000000000000500/r0";

        let rows = 8usize;
        let row_size = 32usize;
        let num_cols = 4usize;
        let col_width = row_size / num_cols;
        let mut expected_row_major = vec![0u8; rows * row_size];
        for (i, b) in expected_row_major.iter_mut().enumerate() {
            *b = ((i * 7 + 13) % 251) as u8;
        }
        let mut col_shards = vec![vec![0u8; rows * col_width]; num_cols];
        for r in 0..rows {
            for c in 0..num_cols {
                let src = &expected_row_major
                    [r * row_size + c * col_width..r * row_size + (c + 1) * col_width];
                col_shards[c][r * col_width..(r + 1) * col_width].copy_from_slice(src);
            }
        }
        let zarr_json = br#"{"shape":[8,16],"data_type":"bfloat16"}"#.to_vec();

        seed_ocdbt_leaf(
            &store,
            leaf,
            vec![
                ("emb_table/zarr.json", zarr_json, true),
                ("emb_table/c/0/0", col_shards[0].clone(), false),
                ("emb_table/c/0/1", col_shards[1].clone(), false),
                ("emb_table/c/0/2", col_shards[2].clone(), false),
                ("emb_table/c/0/3", col_shards[3].clone(), false),
            ],
            None,
        )
        .await;

        let dir0 = tempfile::tempdir().unwrap();
        let dir1 = tempfile::tempdir().unwrap();
        let p0 = CheckpointProxy::new(
            String::new(),
            0,
            2,
            None,
            2,
            true,
            4,
            Duration::from_secs(30),
        )
        .with_o2_checkpoint_url("o2://test-bucket/col")
        .with_o2_store(store.clone())
        .with_root_dir(dir0.path());
        let p1 = CheckpointProxy::new(
            String::new(),
            1,
            2,
            None,
            2,
            true,
            4,
            Duration::from_secs(30),
        )
        .with_o2_checkpoint_url("o2://test-bucket/col")
        .with_o2_store(store)
        .with_root_dir(dir1.path());

        assert!(
            p0.poll_and_download_o2("o2://test-bucket/col")
                .await
                .unwrap()
        );
        assert!(
            p1.poll_and_download_o2("o2://test-bucket/col")
                .await
                .unwrap()
        );

        let half0 = fs::read(
            dir0.path()
                .join("elapsed_samples_000000000000000500/r0/emb_table/c/0/0"),
        )
        .unwrap();
        let half1 = fs::read(
            dir1.path()
                .join("elapsed_samples_000000000000000500/r0/emb_table/c/1/0"),
        )
        .unwrap();
        let mut combined = Vec::new();
        combined.extend_from_slice(&half0);
        combined.extend_from_slice(&half1);
        assert_eq!(combined, expected_row_major);
    }

    #[tokio::test]
    async fn o2_proxy_honors_serving_offer_ceiling_and_evicts_old_checkpoints() {
        let mem: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let store = Store::ObjectStore(Arc::new(CheckpointStore::from_object_store(mem)));

        seed_ocdbt_leaf(
            &store,
            "slot/elapsed_samples_000000000000000100/r0",
            vec![("params.w/c/0", vec![1u8; 8], true)],
            None,
        )
        .await;
        seed_ocdbt_leaf(
            &store,
            "slot/elapsed_samples_000000000000000200/r0",
            vec![("params.w/c/0", vec![2u8; 8], true)],
            None,
        )
        .await;

        let offer = serde_json::json!({
            "serving_prefix": "elapsed_samples_000000000000000100/r0",
            "elapsed_samples": 100,
            "target_url": "o2://test-bucket/slot/elapsed_samples_000000000000000100/r0",
        });
        store
            .put(
                &ObjectPath::from("slot/serving_offer.json"),
                Bytes::from(serde_json::to_vec(&offer).unwrap()),
                "offer",
            )
            .await
            .unwrap();

        let dir = tempfile::tempdir().unwrap();
        let proxy = CheckpointProxy::new(
            String::new(),
            0,
            1,
            None,
            1,
            true,
            2,
            Duration::from_secs(30),
        )
        .with_o2_checkpoint_url("o2://test-bucket/slot")
        .with_o2_store(store.clone())
        .with_root_dir(dir.path());

        assert!(
            proxy
                .poll_and_download_o2("o2://test-bucket/slot")
                .await
                .unwrap()
        );
        assert!(
            dir.path()
                .join("elapsed_samples_000000000000000100")
                .is_dir()
        );
        assert!(
            !dir.path()
                .join("elapsed_samples_000000000000000200")
                .exists()
        );

        let offer2 = serde_json::json!({
            "serving_prefix": "elapsed_samples_000000000000000200/r0",
            "elapsed_samples": 200,
            "target_url": "o2://test-bucket/slot/elapsed_samples_000000000000000200/r0",
        });
        store
            .put(
                &ObjectPath::from("slot/serving_offer.json"),
                Bytes::from(serde_json::to_vec(&offer2).unwrap()),
                "offer2",
            )
            .await
            .unwrap();

        assert!(
            proxy
                .poll_and_download_o2("o2://test-bucket/slot")
                .await
                .unwrap()
        );
        assert!(
            !dir.path()
                .join("elapsed_samples_000000000000000100")
                .exists()
        );
        assert!(
            dir.path()
                .join("elapsed_samples_000000000000000200")
                .is_dir()
        );

        store
            .put(
                &ObjectPath::from("slot/serving_offer.json"),
                Bytes::from(serde_json::to_vec(&offer).unwrap()),
                "rollback",
            )
            .await
            .unwrap();

        assert!(
            proxy
                .poll_and_download_o2("o2://test-bucket/slot")
                .await
                .unwrap()
        );
        assert!(
            dir.path()
                .join("elapsed_samples_000000000000000100")
                .is_dir()
        );
        assert!(
            !dir.path()
                .join("elapsed_samples_000000000000000200")
                .exists()
        );

        seed_ocdbt_leaf(
            &store,
            "slot/elapsed_samples_000000000000000100/r_alt",
            vec![("params.w/c/0", vec![5u8; 8], true)],
            None,
        )
        .await;
        let offer_alt = serde_json::json!({
            "serving_prefix": "elapsed_samples_000000000000000100/r_alt",
            "elapsed_samples": 100,
            "target_url": "o2://test-bucket/slot/elapsed_samples_000000000000000100/r_alt",
        });
        store
            .put(
                &ObjectPath::from("slot/serving_offer.json"),
                Bytes::from(serde_json::to_vec(&offer_alt).unwrap()),
                "offer-alt",
            )
            .await
            .unwrap();
        assert!(
            proxy
                .poll_and_download_o2("o2://test-bucket/slot")
                .await
                .unwrap()
        );
        assert!(
            dir.path()
                .join("elapsed_samples_000000000000000100/r_alt")
                .is_dir()
        );
        assert!(
            !dir.path()
                .join("elapsed_samples_000000000000000100/r0")
                .exists()
        );

        seed_ocdbt_leaf(
            &store,
            "slot/elapsed_samples_000000000000000100/r_alt_v2",
            vec![("params.w/c/0", vec![9u8; 8], true)],
            None,
        )
        .await;
        let offer_alt_v2 = serde_json::json!({
            "serving_prefix": "elapsed_samples_000000000000000100/r_alt",
            "elapsed_samples": 100,
            "target_url": "o2://test-bucket/slot/elapsed_samples_000000000000000100/r_alt_v2",
        });
        store
            .put(
                &ObjectPath::from("slot/serving_offer.json"),
                Bytes::from(serde_json::to_vec(&offer_alt_v2).unwrap()),
                "offer-alt-v2",
            )
            .await
            .unwrap();
        let restarted = CheckpointProxy::new(
            String::new(),
            0,
            1,
            None,
            1,
            true,
            2,
            Duration::from_secs(30),
        )
        .with_o2_checkpoint_url("o2://test-bucket/slot")
        .with_o2_store(store)
        .with_root_dir(dir.path());
        assert!(
            restarted
                .poll_and_download_o2("o2://test-bucket/slot")
                .await
                .unwrap()
        );
        assert_eq!(
            fs::read(
                dir.path()
                    .join("elapsed_samples_000000000000000100/r_alt/params.w/c/0")
            )
            .unwrap(),
            vec![9u8; 8]
        );
    }

    #[tokio::test]
    async fn o2_proxy_honors_o2_commit_json_and_skips_uncommitted_uploads() {
        let mem: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let store = Store::ObjectStore(Arc::new(CheckpointStore::from_object_store(mem)));

        let p100 = "slot/elapsed_samples_000000000000000100/r0";
        store
            .put(
                &o2_join_path(p100, "orbax-ckpt/manifest.ocdbt"),
                Bytes::from_static(b"stub"),
                "m100",
            )
            .await
            .unwrap();
        store
            .put(
                &o2_join_path(p100, "_o2/commit.json"),
                Bytes::from_static(b"{\"version\":1}"),
                "c100",
            )
            .await
            .unwrap();

        let p200 = "slot/elapsed_samples_000000000000000200/r0";
        store
            .put(
                &o2_join_path(p200, "completed"),
                Bytes::from_static(b"ok"),
                "comp200",
            )
            .await
            .unwrap();
        store
            .put(
                &o2_join_path(p200, "orbax-ckpt/manifest.ocdbt"),
                Bytes::from_static(b"stub"),
                "m200",
            )
            .await
            .unwrap();
        store
            .put(
                &o2_join_path(p200, "_o2/process_00000.json"),
                Bytes::from_static(b"{\"files\":{}}"),
                "proc200",
            )
            .await
            .unwrap();

        let found = discover_latest_o2_checkpoint(&store, "slot", "o2://test-bucket/slot", None)
            .await
            .unwrap()
            .expect("step 100");
        assert_eq!(found.leaf_prefix, p100);

        store
            .put(
                &o2_join_path(p200, "_o2/commit.json"),
                Bytes::from_static(b"{\"version\":1}"),
                "c200",
            )
            .await
            .unwrap();
        let found200 = discover_latest_o2_checkpoint(&store, "slot", "o2://test-bucket/slot", None)
            .await
            .unwrap()
            .expect("step 200");
        assert_eq!(found200.leaf_prefix, p200);

        let p300 = "slot/elapsed_samples_000000000000000300/r0";
        store
            .put(
                &o2_join_path(p300, "completed"),
                Bytes::from_static(b"ok"),
                "comp300",
            )
            .await
            .unwrap();
        store
            .put(
                &o2_join_path(p300, "orbax-ckpt/manifest.ocdbt"),
                Bytes::from_static(b"stub"),
                "m300",
            )
            .await
            .unwrap();
        let found300 = discover_latest_o2_checkpoint(&store, "slot", "o2://test-bucket/slot", None)
            .await
            .unwrap()
            .expect("step 300");
        assert_eq!(found300.leaf_prefix, p300);
    }
}
