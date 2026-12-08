// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 X.AI Corp.
use async_trait::async_trait;
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt, stream};
use log::{debug, error, info, warn};
use object_store::aws::AmazonS3Builder;
use object_store::chunked::ChunkedStore;
use object_store::gcp::{GcpCredential, GoogleCloudStorageBuilder};
pub use object_store::path::Path as ObjectPath;
use object_store::{
    ClientOptions, ObjectStore, ObjectStoreExt, PutPayload, RetryConfig, WriteMultipart,
};
use std::collections::HashMap;
use std::env;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::sync::Semaphore;

use xai_o2::base_client::{BaseO2Client, GetOptions, ListOptions, O2ByteStream};
use xai_o2::{DnsResolver, O2ClientBuilder};

const MAX_CONCURRENT: usize = 16;

const MAX_RETRIES: usize = 6;

const MULTIPART_THRESHOLD: usize = 100 * 1024 * 1024;

const MULTIPART_PART_SIZE: usize = 32 * 1024 * 1024;

const STREAM_FILE_CHUNK_SIZE: usize = 8 * 1024 * 1024;

const MAX_CONCURRENT_WRITE_REQUESTS: usize = 1;

const DEFAULT_O2_READ_CHUNK_SIZE_MIB: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageScheme {
    O2,
    Gcs,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StorageObjectMeta {
    pub location: ObjectPath,
    pub size: u64,
    pub last_modified_secs: Option<i64>,
    pub e_tag: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StorageListResult {
    pub objects: Vec<StorageObjectMeta>,
    pub common_prefixes: Vec<ObjectPath>,
}

pub fn is_o2_url(url: &str) -> bool {
    url.starts_with("o2://") || url.starts_with("s3://") || url.starts_with("s3-o2://")
}

pub fn is_gcs_url(url: &str) -> bool {
    url.starts_with("gs://")
}

pub fn is_storage_url(url: &str) -> bool {
    is_o2_url(url) || is_gcs_url(url)
}

pub fn parse_storage_url(
    url: &str,
) -> Result<(StorageScheme, String, ObjectPath), Box<dyn std::error::Error + Send + Sync>> {
    let scheme = if is_gcs_url(url) {
        StorageScheme::Gcs
    } else if is_o2_url(url) {
        StorageScheme::O2
    } else {
        return Err(format!(
            "Unsupported storage URL scheme (expected o2://, s3://, s3-o2://, or gs://): {}",
            url
        )
        .into());
    };

    let parsed = url::Url::parse(url)?;
    let bucket = parsed
        .host_str()
        .filter(|h| !h.is_empty())
        .ok_or_else(|| format!("No bucket in URL: {}", url))?
        .to_string();
    let path = parsed.path().trim_start_matches('/');
    Ok((scheme, bucket, ObjectPath::from(path)))
}

pub fn sanitize_path_for_o2(path: &str) -> String {
    path.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric()
                || matches!(
                    c,
                    '-' | '_' | '=' | ' ' | '.' | '@' | '+' | '(' | ')' | '!' | '/'
                )
            {
                c
            } else {
                '_'
            }
        })
        .collect()
}

pub(crate) fn verify_etag(
    name: &str,
    etag: Option<&str>,
    crc32c_value: u32,
    data: &[u8],
) -> Result<(), String> {
    let Some(etag_value) = etag else {
        debug!(
            "No ETag available for {}, skipping checksum verification",
            name
        );
        return Ok(());
    };
    let etag_clean = etag_value.trim_matches('"');
    if let Some((checksum_hex, _size_str)) = etag_clean.split_once('-') {
        if checksum_hex.len() == 8 && checksum_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            let computed_crc32c = format!("{:08x}", crc32c_value);
            if !computed_crc32c.eq_ignore_ascii_case(checksum_hex) {
                return Err(format!(
                    "CRC32C mismatch for {}: expected {} (from ETag), computed {}",
                    name, checksum_hex, computed_crc32c
                ));
            }
            debug!("CRC32C verified for {} ({})", name, computed_crc32c);
        } else {
            debug!(
                "Skipping checksum verification for {} (unrecognized ETag format: {})",
                name, etag_clean
            );
        }
    } else if etag_clean.len() == 32 && etag_clean.bytes().all(|b| b.is_ascii_hexdigit()) {
        let computed_md5 = format!("{:x}", md5::compute(data));
        if !computed_md5.eq_ignore_ascii_case(etag_clean) {
            return Err(format!(
                "MD5 mismatch for {}: expected {} (from ETag), computed {}",
                name, etag_clean, computed_md5
            ));
        }
        debug!("MD5 verified for {} ({})", name, computed_md5);
    } else {
        debug!(
            "Skipping checksum verification for {} (unrecognized ETag format: {})",
            name, etag_clean
        );
    }
    Ok(())
}

fn env_usize(name: &str, default: usize) -> usize {
    match env::var(name) {
        Ok(raw) => match raw.trim().parse::<usize>() {
            Ok(v) => v,
            Err(_) => {
                warn!(
                    "[checkpoint-store] invalid {}={:?}, using default {}",
                    name, raw, default
                );
                default
            }
        },
        Err(_) => default,
    }
}

fn env_opt_usize(name: &str) -> Option<usize> {
    let raw = env::var(name).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<usize>() {
        Ok(v) if v > 0 => Some(v),
        _ => {
            warn!(
                "[checkpoint-store] invalid {}={:?}, ignoring override",
                name, raw
            );
            None
        }
    }
}

fn env_opt_string(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn parse_dns_resolver(raw: Option<&str>) -> DnsResolver {
    match raw.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("hickory") => DnsResolver::Hickory,
        Some(v) if v.is_empty() || v.eq_ignore_ascii_case("system") => DnsResolver::System,
        Some(other) => {
            warn!(
                "[checkpoint-store] unknown XAI_RECSYS_O2_DNS_RESOLVER={:?}, using system",
                other
            );
            DnsResolver::System
        }
        None => DnsResolver::System,
    }
}

fn parse_dscp(raw: Option<&str>) -> Option<u8> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<u8>() {
        Ok(v) if v <= 63 => Some(v),
        _ => {
            warn!(
                "[checkpoint-store] invalid XAI_RECSYS_O2_DSCP={:?} (expected 0..=63), ignoring",
                trimmed
            );
            None
        }
    }
}

async fn file_byte_stream(local_path: &Path, chunk_size: usize) -> Result<O2ByteStream, String> {
    let file = tokio::fs::File::open(local_path)
        .await
        .map_err(|e| format!("open {} failed: {}", local_path.display(), e))?;
    let path_display = local_path.display().to_string();
    let stream = stream::try_unfold(
        (file, path_display),
        move |(mut file, path_display)| async move {
            let mut buf = vec![0u8; chunk_size];
            let mut filled = 0usize;
            while filled < chunk_size {
                let n = file
                    .read(&mut buf[filled..])
                    .await
                    .map_err(|e| anyhow::anyhow!("read {} failed: {}", path_display, e))?;
                if n == 0 {
                    break;
                }
                filled += n;
            }
            if filled == 0 {
                Ok(None)
            } else {
                buf.truncate(filled);
                Ok(Some((Bytes::from(buf), (file, path_display))))
            }
        },
    );
    Ok(Box::pin(stream))
}

fn object_meta_to_storage(meta: object_store::ObjectMeta) -> StorageObjectMeta {
    StorageObjectMeta {
        location: meta.location,
        size: meta.size,
        last_modified_secs: Some(meta.last_modified.timestamp()),
        e_tag: meta.e_tag,
    }
}

fn is_non_retriable_object_store_err(err: &object_store::Error) -> bool {
    matches!(
        err,
        object_store::Error::NotFound { .. }
            | object_store::Error::InvalidPath { .. }
            | object_store::Error::AlreadyExists { .. }
            | object_store::Error::Precondition { .. }
            | object_store::Error::NotSupported { .. }
    )
}

#[derive(Debug)]
enum RetryError {
    Transient(String),
    Permanent(String),
}

impl RetryError {
    fn from_object_store(err: object_store::Error, context: String) -> Self {
        if is_non_retriable_object_store_err(&err) {
            Self::Permanent(context)
        } else {
            Self::Transient(context)
        }
    }
}

pub struct CheckpointStore {
    client: Arc<dyn ObjectStore>,
    sem: Arc<Semaphore>,
    retry_base_delay: Duration,
}

impl CheckpointStore {
    fn new(client: Arc<dyn ObjectStore>) -> Self {
        Self {
            client,
            sem: Arc::new(Semaphore::new(MAX_CONCURRENT)),
            retry_base_delay: Duration::from_millis(1000),
        }
    }

    pub fn from_object_store(client: Arc<dyn ObjectStore>) -> Self {
        Self::new(client)
    }

    #[cfg(test)]
    fn with_retry_base_delay(mut self, delay: Duration) -> Self {
        self.retry_base_delay = delay;
        self
    }

    pub async fn get(&self, path: &ObjectPath, label: &str) -> Result<Bytes, String> {
        self.with_retry(label, || async {
            let data = self.client.get(path).await.map_err(|e| {
                let msg = format!("GET {} failed: {}", label, e);
                RetryError::from_object_store(e, msg)
            })?;
            data.bytes()
                .await
                .map_err(|e| RetryError::Transient(format!("read bytes {} failed: {}", label, e)))
        })
        .await
    }

    pub async fn get_range(
        &self,
        path: &ObjectPath,
        range: Range<u64>,
        label: &str,
    ) -> Result<Bytes, String> {
        if range.start > range.end {
            return Err(format!(
                "GET range {} invalid: start {} > end {}",
                label, range.start, range.end
            ));
        }
        let expected_len = range.end - range.start;
        if expected_len == 0 {
            return Ok(Bytes::new());
        }
        self.with_retry(label, || {
            let range = range.clone();
            async move {
                let bytes = self
                    .client
                    .get_range(path, range.clone())
                    .await
                    .map_err(|e| {
                        let msg = format!("GET range {} ({:?}) failed: {}", label, range, e);
                        RetryError::from_object_store(e, msg)
                    })?;
                if bytes.len() as u64 != expected_len {
                    return Err(RetryError::Transient(format!(
                        "GET range {} ({:?}) size mismatch: expected {}, got {}",
                        label,
                        range,
                        expected_len,
                        bytes.len()
                    )));
                }
                Ok(bytes)
            }
        })
        .await
    }

    pub async fn get_into_slice(
        &self,
        path: &ObjectPath,
        buf: &mut [u8],
        verify_etag_flag: bool,
        allow_shorter: bool,
        label: &str,
    ) -> Result<usize, String> {
        let mut last_error: Option<String> = None;
        for attempt in 1..=MAX_RETRIES {
            let attempt_res: Result<usize, (bool, String)> = async {
                let _permit = self
                    .sem
                    .acquire()
                    .await
                    .map_err(|e| (false, format!("semaphore: {}", e)))?;

                let result = self.client.get(path).await.map_err(|e| {
                    let retriable = !is_non_retriable_object_store_err(&e);
                    (retriable, format!("GET {} failed: {}", label, e))
                })?;
                let etag = result.meta.e_tag.clone();
                let mut stream = result.into_stream();

                let mut offset = 0usize;
                let mut crc32c_value = 0u32;
                while let Some(chunk_res) = stream.next().await {
                    let chunk = chunk_res.map_err(|e| {
                        let retriable = !is_non_retriable_object_store_err(&e);
                        (
                            retriable,
                            format!("stream error for {} at offset {}: {}", label, offset, e),
                        )
                    })?;
                    if offset + chunk.len() > buf.len() {
                        return Err((
                            false,
                            format!(
                                "Size mismatch for {}: buffer size is {}, but received at least {} bytes",
                                label,
                                buf.len(),
                                offset + chunk.len()
                            ),
                        ));
                    }
                    if verify_etag_flag {
                        crc32c_value = crc32c::crc32c_append(crc32c_value, &chunk);
                    }
                    buf[offset..offset + chunk.len()].copy_from_slice(&chunk);
                    offset += chunk.len();
                }

                if verify_etag_flag {
                    verify_etag(label, etag.as_deref(), crc32c_value, &buf[..offset])
                        .map_err(|e| (true, e))?;
                }
                if !allow_shorter && offset != buf.len() {
                    return Err((
                        false,
                        format!(
                            "Size mismatch for {}: expected {}, got {}",
                            label,
                            buf.len(),
                            offset
                        ),
                    ));
                }
                Ok(offset)
            }
            .await;

            match attempt_res {
                Ok(bytes_read) => {
                    if attempt > 1 {
                        info!(
                            "[checkpoint-store] {} succeeded after {} attempts",
                            label, attempt
                        );
                    }
                    return Ok(bytes_read);
                }
                Err((retriable, msg)) => {
                    if !retriable {
                        return Err(msg);
                    }
                    last_error = Some(msg.clone());
                    if attempt < MAX_RETRIES {
                        let backoff = self.retry_base_delay * (1u32 << (attempt - 1));
                        error!(
                            "[checkpoint-store] {} failed (attempt {}/{}): {}. Retrying in {:?}",
                            label, attempt, MAX_RETRIES, msg, backoff
                        );
                        tokio::time::sleep(backoff).await;
                    }
                }
            }
        }
        Err(format!(
            "[checkpoint-store] {} failed after {} attempts. Last error: {}",
            label,
            MAX_RETRIES,
            last_error.unwrap_or_else(|| "unknown".to_string())
        ))
    }

    pub async fn put(&self, path: &ObjectPath, data: Bytes, label: &str) -> Result<(), String> {
        let use_multipart = data.len() >= MULTIPART_THRESHOLD;
        self.with_retry(label, || {
            let data = data.clone();
            let path = path.clone();
            async move {
                if use_multipart {
                    let upload = self.client.put_multipart(&path).await.map_err(|e| {
                        let msg = format!("PUT multipart {} failed: {}", label, e);
                        RetryError::from_object_store(e, msg)
                    })?;
                    let mut writer =
                        WriteMultipart::new_with_chunk_size(upload, MULTIPART_PART_SIZE);
                    for chunk in data.chunks(MULTIPART_PART_SIZE) {
                        writer
                            .wait_for_capacity(MAX_CONCURRENT)
                            .await
                            .map_err(|e| {
                                let msg = format!("PUT multipart {} capacity: {}", label, e);
                                RetryError::from_object_store(e, msg)
                            })?;
                        writer.write(chunk);
                    }
                    writer.finish().await.map(|_| ()).map_err(|e| {
                        let msg = format!("PUT multipart {} finish: {}", label, e);
                        RetryError::from_object_store(e, msg)
                    })
                } else {
                    self.client
                        .put(&path, PutPayload::from_bytes(data))
                        .await
                        .map(|_| ())
                        .map_err(|e| {
                            let msg = format!("PUT {} failed: {}", label, e);
                            RetryError::from_object_store(e, msg)
                        })
                }
            }
        })
        .await
    }

    pub async fn put_file(
        &self,
        path: &ObjectPath,
        local_path: &Path,
        label: &str,
    ) -> Result<u64, String> {
        self.put_file_with_threshold(path, local_path, MULTIPART_THRESHOLD as u64, label)
            .await
    }

    async fn put_file_with_threshold(
        &self,
        path: &ObjectPath,
        local_path: &Path,
        multipart_threshold: u64,
        label: &str,
    ) -> Result<u64, String> {
        let meta = tokio::fs::metadata(local_path)
            .await
            .map_err(|e| format!("stat {} failed: {}", local_path.display(), e))?;
        let file_len = meta.len();
        if file_len < multipart_threshold {
            let contents = tokio::fs::read(local_path)
                .await
                .map_err(|e| format!("read {} failed: {}", local_path.display(), e))?;
            self.put(path, Bytes::from(contents), label).await?;
            return Ok(file_len);
        }

        let local_path = local_path.to_path_buf();
        self.with_retry(label, || {
            let path = path.clone();
            let local_path = local_path.clone();
            async move {
                let mut file = tokio::fs::File::open(&local_path).await.map_err(|e| {
                    RetryError::Permanent(format!("open {} failed: {}", local_path.display(), e))
                })?;
                let upload = self.client.put_multipart(&path).await.map_err(|e| {
                    let msg = format!("PUT multipart {} failed: {}", label, e);
                    RetryError::from_object_store(e, msg)
                })?;
                let mut writer = WriteMultipart::new_with_chunk_size(upload, MULTIPART_PART_SIZE);
                let mut chunk = vec![0u8; STREAM_FILE_CHUNK_SIZE];
                let mut written = 0u64;
                loop {
                    let mut filled = 0usize;
                    while filled < chunk.len() {
                        let n = file.read(&mut chunk[filled..]).await.map_err(|e| {
                            RetryError::Permanent(format!(
                                "read {} failed: {}",
                                local_path.display(),
                                e
                            ))
                        })?;
                        if n == 0 {
                            break;
                        }
                        filled += n;
                    }
                    if filled == 0 {
                        break;
                    }
                    writer
                        .wait_for_capacity(MAX_CONCURRENT)
                        .await
                        .map_err(|e| {
                            let msg = format!("PUT multipart {} capacity: {}", label, e);
                            RetryError::from_object_store(e, msg)
                        })?;
                    writer.write(&chunk[..filled]);
                    written += filled as u64;
                }
                writer.finish().await.map_err(|e| {
                    let msg = format!("PUT multipart {} finish: {}", label, e);
                    RetryError::from_object_store(e, msg)
                })?;
                Ok(written)
            }
        })
        .await
    }

    pub async fn list(
        &self,
        prefix: &ObjectPath,
        label: &str,
    ) -> Result<Vec<StorageObjectMeta>, String> {
        let prefix_opt = if prefix.as_ref().is_empty() {
            None
        } else {
            Some(prefix)
        };
        self.with_retry(label, || async {
            let metas: Vec<object_store::ObjectMeta> = self
                .client
                .list(prefix_opt)
                .try_collect()
                .await
                .map_err(|e| {
                    let msg = format!("LIST {} failed: {}", label, e);
                    RetryError::from_object_store(e, msg)
                })?;
            Ok(metas.into_iter().map(object_meta_to_storage).collect())
        })
        .await
    }

    pub async fn list_delimited(
        &self,
        prefix: &ObjectPath,
        label: &str,
    ) -> Result<StorageListResult, String> {
        let prefix_opt = if prefix.as_ref().is_empty() {
            None
        } else {
            Some(prefix)
        };
        self.with_retry(label, || async {
            let res = self
                .client
                .list_with_delimiter(prefix_opt)
                .await
                .map_err(|e| {
                    let msg = format!("LIST delimited {} failed: {}", label, e);
                    RetryError::from_object_store(e, msg)
                })?;
            Ok(StorageListResult {
                objects: res
                    .objects
                    .into_iter()
                    .map(object_meta_to_storage)
                    .collect(),
                common_prefixes: res.common_prefixes,
            })
        })
        .await
    }

    pub async fn stat(&self, path: &ObjectPath, label: &str) -> Result<StorageObjectMeta, String> {
        self.with_retry(label, || async {
            let meta = self.client.head(path).await.map_err(|e| {
                let msg = format!("STAT {} failed: {}", label, e);
                RetryError::from_object_store(e, msg)
            })?;
            Ok(object_meta_to_storage(meta))
        })
        .await
    }

    pub async fn exists(&self, path: &ObjectPath, label: &str) -> Result<bool, String> {
        self.with_retry(label, || async {
            match self.client.head(path).await {
                Ok(_) => Ok(true),
                Err(object_store::Error::NotFound { .. }) => Ok(false),
                Err(e) => {
                    let msg = format!("EXISTS {} failed: {}", label, e);
                    Err(RetryError::from_object_store(e, msg))
                }
            }
        })
        .await
    }

    pub async fn delete(&self, path: &ObjectPath, label: &str) -> Result<(), String> {
        self.with_retry(label, || async {
            match self.client.delete(path).await {
                Ok(()) | Err(object_store::Error::NotFound { .. }) => Ok(()),
                Err(e) => {
                    let msg = format!("DELETE {} failed: {}", label, e);
                    Err(RetryError::from_object_store(e, msg))
                }
            }
        })
        .await
    }

    pub async fn delete_all(&self, prefix: &ObjectPath, label: &str) -> Result<(), String> {
        let objects = self.list(prefix, label).await?;
        let mut futs = Vec::with_capacity(objects.len());
        for obj in objects {
            let loc = obj.location;
            let obj_label = format!("{}/{}", label, loc);
            futs.push(async move { self.delete(&loc, &obj_label).await });
        }
        let results = futures::future::join_all(futs).await;
        for r in results {
            r?;
        }
        Ok(())
    }

    async fn with_retry<F, Fut, T>(&self, label: &str, op: F) -> Result<T, String>
    where
        F: Fn() -> Fut,
        Fut: std::future::Future<Output = Result<T, RetryError>>,
    {
        let mut last_error: Option<String> = None;
        for attempt in 1..=MAX_RETRIES {
            let result = {
                let _permit = self
                    .sem
                    .acquire()
                    .await
                    .map_err(|e| format!("semaphore: {}", e))?;
                op().await
            };
            match result {
                Ok(v) => {
                    if attempt > 1 {
                        info!(
                            "[checkpoint-store] {} succeeded after {} attempts",
                            label, attempt
                        );
                    }
                    return Ok(v);
                }
                Err(RetryError::Permanent(msg)) => return Err(msg),
                Err(RetryError::Transient(e)) => {
                    last_error = Some(e.clone());
                    if attempt < MAX_RETRIES {
                        let backoff = self.retry_base_delay * (1u32 << (attempt - 1));
                        error!(
                            "[checkpoint-store] {} failed (attempt {}/{}): {}. Retrying in {:?}",
                            label, attempt, MAX_RETRIES, e, backoff
                        );
                        tokio::time::sleep(backoff).await;
                    }
                }
            }
        }
        Err(format!(
            "[checkpoint-store] {} failed after {} attempts. Last error: {}",
            label,
            MAX_RETRIES,
            last_error.unwrap_or_else(|| "unknown".to_string()),
        ))
    }
}

pub struct XaiO2Store {
    client: Arc<dyn BaseO2Client>,
    retry_base_delay: Duration,
}

impl XaiO2Store {
    pub fn from_client(client: Arc<dyn BaseO2Client>) -> Self {
        Self {
            client,
            retry_base_delay: Duration::from_millis(1000),
        }
    }

    #[cfg(test)]
    fn with_retry_base_delay(mut self, delay: Duration) -> Self {
        self.retry_base_delay = delay;
        self
    }

    pub fn client(&self) -> &Arc<dyn BaseO2Client> {
        &self.client
    }

    pub async fn get(&self, path: &ObjectPath, label: &str) -> Result<Bytes, String> {
        let buf = self
            .client
            .get(path.as_ref())
            .await
            .map_err(|e| format!("GET {} failed: {:#}", label, e))?;
        Ok(buf.to_bytes())
    }

    pub async fn get_range(
        &self,
        path: &ObjectPath,
        range: Range<u64>,
        label: &str,
    ) -> Result<Bytes, String> {
        if range.start > range.end {
            return Err(format!(
                "GET range {} invalid: start {} > end {}",
                label, range.start, range.end
            ));
        }
        let expected_len = range.end - range.start;
        if expected_len == 0 {
            return Ok(Bytes::new());
        }
        let buf = self
            .client
            .get_with_range(path.as_ref(), GetOptions::default(), Some(range.clone()))
            .await
            .map_err(|e| format!("GET range {} ({:?}) failed: {:#}", label, range, e))?;
        let bytes = buf.to_bytes();
        if bytes.len() as u64 != expected_len {
            return Err(format!(
                "GET range {} ({:?}) size mismatch: expected {}, got {}",
                label,
                range,
                expected_len,
                bytes.len()
            ));
        }
        Ok(bytes)
    }

    pub async fn get_into_slice(
        &self,
        path: &ObjectPath,
        buf: &mut [u8],
        verify_etag_flag: bool,
        allow_shorter: bool,
        label: &str,
    ) -> Result<usize, String> {
        let mut last_error: Option<String> = None;
        for attempt in 1..=MAX_RETRIES {
            let attempt_res: Result<usize, (bool, String)> = async {
                let etag = if verify_etag_flag {
                    self.client
                        .stat(path.as_ref())
                        .await
                        .map_err(|e| (false, format!("STAT {} failed: {:#}", label, e)))?
                        .etag
                } else {
                    None
                };

                let mut stream = self
                    .client
                    .get_stream(path.as_ref())
                    .await
                    .map_err(|e| (false, format!("GET stream {} failed: {:#}", label, e)))?;

                let mut offset = 0usize;
                let mut crc32c_value = 0u32;
                while let Some(chunk_res) = stream.next().await {
                    let chunk = chunk_res.map_err(|e| {
                        (
                            true,
                            format!("stream error for {} at offset {}: {:#}", label, offset, e),
                        )
                    })?;
                    if offset + chunk.len() > buf.len() {
                        return Err((
                            false,
                            format!(
                                "Size mismatch for {}: buffer size is {}, but received at least {} bytes",
                                label,
                                buf.len(),
                                offset + chunk.len()
                            ),
                        ));
                    }
                    if verify_etag_flag {
                        crc32c_value = crc32c::crc32c_append(crc32c_value, &chunk);
                    }
                    buf[offset..offset + chunk.len()].copy_from_slice(&chunk);
                    offset += chunk.len();
                }

                if verify_etag_flag {
                    verify_etag(label, etag.as_deref(), crc32c_value, &buf[..offset])
                        .map_err(|e| (true, e))?;
                }
                if !allow_shorter && offset != buf.len() {
                    return Err((
                        false,
                        format!(
                            "Size mismatch for {}: expected {}, got {}",
                            label,
                            buf.len(),
                            offset
                        ),
                    ));
                }
                Ok(offset)
            }
            .await;

            match attempt_res {
                Ok(bytes_read) => {
                    if attempt > 1 {
                        info!(
                            "[checkpoint-store/xai-o2] {} succeeded after {} attempts",
                            label, attempt
                        );
                    }
                    return Ok(bytes_read);
                }
                Err((retriable, msg)) => {
                    if !retriable {
                        return Err(msg);
                    }
                    last_error = Some(msg.clone());
                    if attempt < MAX_RETRIES {
                        let backoff = self.retry_base_delay * (1u32 << (attempt - 1));
                        error!(
                            "[checkpoint-store/xai-o2] {} failed (attempt {}/{}): {}. Retrying in {:?}",
                            label, attempt, MAX_RETRIES, msg, backoff
                        );
                        tokio::time::sleep(backoff).await;
                    }
                }
            }
        }
        Err(format!(
            "[checkpoint-store/xai-o2] {} failed after {} attempts. Last error: {}",
            label,
            MAX_RETRIES,
            last_error.unwrap_or_else(|| "unknown".to_string())
        ))
    }

    pub async fn put(&self, path: &ObjectPath, data: Bytes, label: &str) -> Result<(), String> {
        self.client
            .put(path.as_ref(), data)
            .await
            .map_err(|e| format!("PUT {} failed: {:#}", label, e))
    }

    pub async fn put_stream(
        &self,
        path: &ObjectPath,
        stream: O2ByteStream,
        label: &str,
    ) -> Result<u64, String> {
        self.client
            .put_stream(path.as_ref(), stream)
            .await
            .map_err(|e| format!("PUT stream {} failed: {:#}", label, e))
    }

    pub async fn put_file(
        &self,
        path: &ObjectPath,
        local_path: &Path,
        label: &str,
    ) -> Result<u64, String> {
        self.put_file_with_threshold(path, local_path, MULTIPART_THRESHOLD as u64, label)
            .await
    }

    async fn put_file_with_threshold(
        &self,
        path: &ObjectPath,
        local_path: &Path,
        multipart_threshold: u64,
        label: &str,
    ) -> Result<u64, String> {
        let meta = tokio::fs::metadata(local_path)
            .await
            .map_err(|e| format!("stat {} failed: {}", local_path.display(), e))?;
        let file_len = meta.len();
        if file_len < multipart_threshold {
            let contents = tokio::fs::read(local_path)
                .await
                .map_err(|e| format!("read {} failed: {}", local_path.display(), e))?;
            self.put(path, Bytes::from(contents), label).await?;
            return Ok(file_len);
        }
        let stream = file_byte_stream(local_path, STREAM_FILE_CHUNK_SIZE).await?;
        self.put_stream(path, stream, label).await
    }

    pub async fn list(
        &self,
        prefix: &ObjectPath,
        label: &str,
    ) -> Result<Vec<StorageObjectMeta>, String> {
        let dir = prefix.as_ref();
        let mut objects = Vec::new();
        let mut cursor: Option<String> = None;
        loop {
            let page = self
                .client
                .list(
                    dir,
                    ListOptions {
                        recursive: true,
                        limit: None,
                        start_after: cursor,
                    },
                )
                .await
                .map_err(|e| format!("LIST {} failed: {:#}", label, e))?;
            for entry in page.entries {
                if entry.is_file() {
                    let meta = entry.metadata();
                    objects.push(StorageObjectMeta {
                        location: ObjectPath::from(entry.path().trim_matches('/')),
                        size: meta.size,
                        last_modified_secs: Some(meta.last_modified),
                        e_tag: meta.etag.clone(),
                    });
                }
            }
            match page.cursor {
                Some(next) => cursor = Some(next),
                None => break,
            }
        }
        Ok(objects)
    }

    pub async fn list_delimited(
        &self,
        prefix: &ObjectPath,
        label: &str,
    ) -> Result<StorageListResult, String> {
        let dir = prefix.as_ref();
        let self_trimmed = dir.trim_matches('/');
        let mut result = StorageListResult::default();
        let mut cursor: Option<String> = None;
        loop {
            let page = self
                .client
                .list(
                    dir,
                    ListOptions {
                        recursive: false,
                        limit: None,
                        start_after: cursor,
                    },
                )
                .await
                .map_err(|e| format!("LIST delimited {} failed: {:#}", label, e))?;
            for entry in page.entries {
                let trimmed = entry.path().trim_matches('/');
                if entry.is_file() {
                    let meta = entry.metadata();
                    result.objects.push(StorageObjectMeta {
                        location: ObjectPath::from(trimmed),
                        size: meta.size,
                        last_modified_secs: Some(meta.last_modified),
                        e_tag: meta.etag.clone(),
                    });
                } else if entry.is_dir() && !trimmed.is_empty() && trimmed != self_trimmed {
                    result.common_prefixes.push(ObjectPath::from(trimmed));
                }
            }
            match page.cursor {
                Some(next) => cursor = Some(next),
                None => break,
            }
        }
        Ok(result)
    }

    pub async fn stat(&self, path: &ObjectPath, label: &str) -> Result<StorageObjectMeta, String> {
        let meta = self
            .client
            .stat(path.as_ref())
            .await
            .map_err(|e| format!("STAT {} failed: {:#}", label, e))?;
        Ok(StorageObjectMeta {
            location: path.clone(),
            size: meta.size,
            last_modified_secs: Some(meta.last_modified),
            e_tag: meta.etag,
        })
    }

    pub async fn exists(&self, path: &ObjectPath, label: &str) -> Result<bool, String> {
        self.client
            .exists(path.as_ref())
            .await
            .map_err(|e| format!("EXISTS {} failed: {:#}", label, e))
    }

    pub async fn delete(&self, path: &ObjectPath, label: &str) -> Result<(), String> {
        self.client
            .delete(path.as_ref())
            .await
            .map_err(|e| format!("DELETE {} failed: {:#}", label, e))
    }

    pub async fn delete_all(&self, prefix: &ObjectPath, label: &str) -> Result<(), String> {
        let trimmed = prefix.as_ref().trim_matches('/');
        let dir = if trimmed.is_empty() {
            String::new()
        } else {
            format!("{}/", trimmed)
        };
        self.client
            .delete_all(&dir)
            .await
            .map_err(|e| format!("DELETE ALL {} failed: {:#}", label, e))
    }
}

#[derive(Clone)]
pub enum Store {
    ObjectStore(Arc<CheckpointStore>),
    XaiO2(Arc<XaiO2Store>),
}

impl Store {
    pub fn in_memory() -> Self {
        let mem: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        Store::ObjectStore(Arc::new(CheckpointStore::from_object_store(mem)))
    }

    pub fn backend_name(&self) -> &'static str {
        match self {
            Store::ObjectStore(_) => "object_store",
            Store::XaiO2(_) => "xai-o2",
        }
    }

    pub async fn get(&self, path: &ObjectPath, label: &str) -> Result<Bytes, String> {
        match self {
            Store::ObjectStore(s) => s.get(path, label).await,
            Store::XaiO2(s) => s.get(path, label).await,
        }
    }

    pub async fn get_range(
        &self,
        path: &ObjectPath,
        range: Range<u64>,
        label: &str,
    ) -> Result<Bytes, String> {
        match self {
            Store::ObjectStore(s) => s.get_range(path, range, label).await,
            Store::XaiO2(s) => s.get_range(path, range, label).await,
        }
    }

    pub async fn get_into_slice(
        &self,
        path: &ObjectPath,
        buf: &mut [u8],
        verify_etag_flag: bool,
        allow_shorter: bool,
        label: &str,
    ) -> Result<usize, String> {
        match self {
            Store::ObjectStore(s) => {
                s.get_into_slice(path, buf, verify_etag_flag, allow_shorter, label)
                    .await
            }
            Store::XaiO2(s) => {
                s.get_into_slice(path, buf, verify_etag_flag, allow_shorter, label)
                    .await
            }
        }
    }

    pub async fn put(&self, path: &ObjectPath, data: Bytes, label: &str) -> Result<(), String> {
        match self {
            Store::ObjectStore(s) => s.put(path, data, label).await,
            Store::XaiO2(s) => s.put(path, data, label).await,
        }
    }

    pub async fn put_file(
        &self,
        path: &ObjectPath,
        local_path: &Path,
        label: &str,
    ) -> Result<u64, String> {
        match self {
            Store::ObjectStore(s) => s.put_file(path, local_path, label).await,
            Store::XaiO2(s) => s.put_file(path, local_path, label).await,
        }
    }

    pub async fn list(
        &self,
        prefix: &ObjectPath,
        label: &str,
    ) -> Result<Vec<StorageObjectMeta>, String> {
        match self {
            Store::ObjectStore(s) => s.list(prefix, label).await,
            Store::XaiO2(s) => s.list(prefix, label).await,
        }
    }

    pub async fn list_delimited(
        &self,
        prefix: &ObjectPath,
        label: &str,
    ) -> Result<StorageListResult, String> {
        match self {
            Store::ObjectStore(s) => s.list_delimited(prefix, label).await,
            Store::XaiO2(s) => s.list_delimited(prefix, label).await,
        }
    }

    pub async fn stat(&self, path: &ObjectPath, label: &str) -> Result<StorageObjectMeta, String> {
        match self {
            Store::ObjectStore(s) => s.stat(path, label).await,
            Store::XaiO2(s) => s.stat(path, label).await,
        }
    }

    pub async fn exists(&self, path: &ObjectPath, label: &str) -> Result<bool, String> {
        match self {
            Store::ObjectStore(s) => s.exists(path, label).await,
            Store::XaiO2(s) => s.exists(path, label).await,
        }
    }

    pub async fn delete(&self, path: &ObjectPath, label: &str) -> Result<(), String> {
        match self {
            Store::ObjectStore(s) => s.delete(path, label).await,
            Store::XaiO2(s) => s.delete(path, label).await,
        }
    }

    pub async fn delete_all(&self, prefix: &ObjectPath, label: &str) -> Result<(), String> {
        match self {
            Store::ObjectStore(s) => s.delete_all(prefix, label).await,
            Store::XaiO2(s) => s.delete_all(prefix, label).await,
        }
    }
}

#[derive(Debug)]
struct WorkloadIdentityCredentialProvider {
    inner: google_cloud_auth::credentials::AccessTokenCredentials,
}

impl WorkloadIdentityCredentialProvider {
    fn from_file(path: &str) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let contents = std::fs::read_to_string(path)?;
        let config: serde_json::Value = serde_json::from_str(&contents)?;

        let cred_type = config.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if cred_type != "external_account" {
            return Err(format!(
                "WorkloadIdentityCredentialProvider only handles external_account, got {:?}",
                cred_type
            )
            .into());
        }

        let creds = google_cloud_auth::credentials::external_account::Builder::new(config)
            .with_scopes(["https://www.googleapis.com/auth/cloud-platform"])
            .build_access_token_credentials()
            .map_err(|e| format!("failed to build external_account credentials: {}", e))?;

        Ok(Self { inner: creds })
    }

    fn from_file_on_runtime(
        path: &str,
        runtime: &tokio::runtime::Runtime,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let path = path.to_string();
        let _guard = runtime.enter();
        Self::from_file(&path)
    }
}

#[async_trait]
impl object_store::client::CredentialProvider for WorkloadIdentityCredentialProvider {
    type Credential = GcpCredential;

    async fn get_credential(&self) -> object_store::Result<Arc<GcpCredential>> {
        let token = self
            .inner
            .access_token()
            .await
            .map_err(|e| object_store::Error::Generic {
                store: "GCS",
                source: format!("workload identity token fetch failed: {}", e).into(),
            })?;

        Ok(Arc::new(GcpCredential {
            bearer: token.token,
        }))
    }
}

fn is_external_account_credential(path: &str) -> bool {
    let Ok(contents) = std::fs::read_to_string(path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&contents) else {
        return false;
    };
    v.get("type").and_then(|t| t.as_str()) == Some("external_account")
}

static STORES: OnceLock<Mutex<HashMap<String, Arc<CheckpointStore>>>> = OnceLock::new();

static XAI_O2_STORES: OnceLock<Mutex<HashMap<String, Arc<XaiO2Store>>>> = OnceLock::new();

pub fn get_checkpoint_store(
    url: &str,
    runtime: Option<&tokio::runtime::Runtime>,
) -> Result<(Arc<CheckpointStore>, ObjectPath), Box<dyn std::error::Error + Send + Sync>> {
    let (scheme, bucket, object_path) = parse_storage_url(url)?;
    let is_gcs = scheme == StorageScheme::Gcs;

    let cache_key = if is_gcs {
        format!("gs://{}", bucket)
    } else {
        format!("s3://{}", bucket)
    };

    let stores = STORES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = stores.lock().map_err(|e| format!("lock poisoned: {}", e))?;

    if let Some(store) = map.get(&cache_key) {
        return Ok((store.clone(), object_path));
    }

    let client: Arc<dyn ObjectStore> = if is_gcs {
        let mut builder = GoogleCloudStorageBuilder::new().with_bucket_name(&bucket);

        let cred_path = env::var("GOOGLE_APPLICATION_CREDENTIALS").ok();
        if let Some(ref cp) = cred_path {
            if is_external_account_credential(cp) {
                info!(
                    "[checkpoint-store] Using WorkloadIdentityCredentialProvider for {}",
                    cp,
                );
                let provider = if let Some(rt) = runtime {
                    WorkloadIdentityCredentialProvider::from_file_on_runtime(cp, rt)?
                } else {
                    WorkloadIdentityCredentialProvider::from_file(cp)?
                };
                builder = builder.with_credentials(Arc::new(provider));
            } else {
                builder = builder.with_application_credentials(cp);
            }
        }

        let retry_config = RetryConfig {
            max_retries: 0,
            ..Default::default()
        };
        builder = builder.with_retry(retry_config);

        let client_options = ClientOptions::default()
            .with_connect_timeout(Duration::from_secs(30))
            .with_timeout(Duration::from_secs(300));
        builder = builder.with_client_options(client_options);

        Arc::new(builder.build()?)
    } else {
        let client_options = ClientOptions::default()
            .with_connect_timeout(Duration::from_secs(30))
            .with_timeout(Duration::from_secs(300))
            .with_allow_http(true);

        let retry_config = RetryConfig {
            max_retries: 0,
            ..Default::default()
        };

        let endpoint = env::var("O2_ENDPOINT_URL").map_err(|_| {
            "O2 endpoint not set: set XAI_O2_ENDPOINT_URL or O2_ENDPOINT_URL".to_string()
        })?;
        let access_key = env::var("O2_ACCESS_KEY_ID").unwrap_or_else(|_| "anonymous".to_string());
        let secret_key =
            env::var("O2_SECRET_ACCESS_KEY").unwrap_or_else(|_| "anonymous".to_string());

        let builder = AmazonS3Builder::new()
            .with_region("global")
            .with_virtual_hosted_style_request(false)
            .with_endpoint(endpoint)
            .with_bucket_name(&bucket)
            .with_client_options(client_options)
            .with_retry(retry_config);
        let skip_signature = access_key == "anonymous" && secret_key == "anonymous";
        let builder = builder
            .with_access_key_id(access_key)
            .with_secret_access_key(secret_key)
            .with_skip_signature(skip_signature);

        let client = builder.build()?;

        let chunk_size = env::var("O2_CHUNK_SIZE_BYTES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        if chunk_size > 0 {
            Arc::new(ChunkedStore::new(Arc::new(client), chunk_size))
        } else {
            Arc::new(client)
        }
    };

    let store = Arc::new(CheckpointStore::new(client));
    map.insert(cache_key, store.clone());

    Ok((store, object_path))
}

fn use_xai_o2_for(url: &str) -> bool {
    if !is_o2_url(url) {
        return false;
    }
    match env::var("XAI_RECSYS_S3_BACKEND") {
        Ok(raw) => {
            let v = raw.trim();
            if v.eq_ignore_ascii_case("xai-o2") {
                true
            } else {
                if !v.is_empty() {
                    warn!(
                        "[checkpoint-store] unknown XAI_RECSYS_S3_BACKEND={:?}, \
                         using object_store (set to \"xai-o2\" for the xai-o2 backend)",
                        raw
                    );
                }
                false
            }
        }
        Err(_) => false,
    }
}

pub async fn get_store_async(
    url: &str,
) -> Result<(Store, ObjectPath), Box<dyn std::error::Error + Send + Sync>> {
    if use_xai_o2_for(url) {
        let (store, path) = get_xai_o2_store_async(url).await?;
        return Ok((Store::XaiO2(store), path));
    }
    let (store, path) = get_checkpoint_store(url, None)?;
    Ok((Store::ObjectStore(store), path))
}

pub fn get_store(
    url: &str,
    runtime: Option<&tokio::runtime::Runtime>,
) -> Result<(Store, ObjectPath), Box<dyn std::error::Error + Send + Sync>> {
    if use_xai_o2_for(url) {
        let (store, path) = get_xai_o2_store(url, runtime)?;
        return Ok((Store::XaiO2(store), path));
    }
    let (store, path) = get_checkpoint_store(url, runtime)?;
    Ok((Store::ObjectStore(store), path))
}

fn get_xai_o2_store(
    url: &str,
    runtime: Option<&tokio::runtime::Runtime>,
) -> Result<(Arc<XaiO2Store>, ObjectPath), Box<dyn std::error::Error + Send + Sync>> {
    let (_scheme, bucket, object_path) = parse_storage_url(url)?;
    let cache_key = format!("s3://{}", bucket);
    let stores = XAI_O2_STORES.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let map = stores.lock().map_err(|e| format!("lock poisoned: {}", e))?;
        if let Some(store) = map.get(&cache_key) {
            return Ok((store.clone(), object_path));
        }
    }

    let (builder, needs_async) = configure_xai_o2_builder(&bucket)?;
    let client = if needs_async {
        if let Some(rt) = runtime {
            rt.block_on(async {
                builder
                    .build_async()
                    .await
                    .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })
            })?
        } else if let Ok(handle) = tokio::runtime::Handle::try_current() {
            tokio::task::block_in_place(|| {
                handle.block_on(async {
                    builder
                        .build_async()
                        .await
                        .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })
                })
            })?
        } else {
            return Err(
                "xai-o2 mTLS client requires a tokio runtime (use get_store_async or pass runtime)"
                    .into(),
            );
        }
    } else {
        builder
            .build()
            .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })?
    };

    let mut map = stores.lock().map_err(|e| format!("lock poisoned: {}", e))?;
    let store = map
        .entry(cache_key)
        .or_insert_with(|| Arc::new(XaiO2Store::from_client(client)))
        .clone();
    Ok((store, object_path))
}

async fn get_xai_o2_store_async(
    url: &str,
) -> Result<(Arc<XaiO2Store>, ObjectPath), Box<dyn std::error::Error + Send + Sync>> {
    let (_scheme, bucket, object_path) = parse_storage_url(url)?;
    let cache_key = format!("s3://{}", bucket);
    let stores = XAI_O2_STORES.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let map = stores.lock().map_err(|e| format!("lock poisoned: {}", e))?;
        if let Some(store) = map.get(&cache_key) {
            return Ok((store.clone(), object_path));
        }
    }

    let (builder, needs_async) = configure_xai_o2_builder(&bucket)?;
    let client = if needs_async {
        builder
            .build_async()
            .await
            .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })?
    } else {
        builder
            .build()
            .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })?
    };

    let mut map = stores.lock().map_err(|e| format!("lock poisoned: {}", e))?;
    let store = map
        .entry(cache_key)
        .or_insert_with(|| Arc::new(XaiO2Store::from_client(client)))
        .clone();
    Ok((store, object_path))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct XaiO2EnvConfig {
    endpoint: String,
    access_key: String,
    secret_key: String,
    mtls_role: Option<String>,
    mtls_identity_files: Option<(PathBuf, PathBuf)>,
    dns_resolver: DnsResolver,
    dscp: Option<u8>,
    max_write_reqs: usize,
    write_chunk_concurrency: usize,
    write_chunk_size_mib: usize,
    max_read_reqs: Option<usize>,
    read_chunk_concurrency: Option<usize>,
    read_chunk_size_mib: usize,
}

impl XaiO2EnvConfig {
    fn from_env() -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let endpoint = env::var("O2_ENDPOINT_URL").map_err(|_| {
            "O2 endpoint not set: set XAI_O2_ENDPOINT_URL or O2_ENDPOINT_URL".to_string()
        })?;
        let access_key = env::var("O2_ACCESS_KEY_ID").unwrap_or_else(|_| "anonymous".to_string());
        let secret_key =
            env::var("O2_SECRET_ACCESS_KEY").unwrap_or_else(|_| "anonymous".to_string());
        let mtls_role = env_opt_string("XAI_RECSYS_O2_MTLS_ROLE");
        let mtls_cert = env_opt_string("XAI_RECSYS_O2_MTLS_CERT");
        let mtls_key = env_opt_string("XAI_RECSYS_O2_MTLS_KEY");
        let mtls_identity_files = match (mtls_cert, mtls_key) {
            (Some(c), Some(k)) => Some((PathBuf::from(c), PathBuf::from(k))),
            (Some(_), None) | (None, Some(_)) => {
                return Err(
                    "both XAI_RECSYS_O2_MTLS_CERT and XAI_RECSYS_O2_MTLS_KEY must be set together"
                        .into(),
                );
            }
            (None, None) => None,
        };
        if mtls_identity_files.is_some() && mtls_role.is_none() {
            return Err("XAI_RECSYS_O2_MTLS_ROLE is required when setting MTLS cert/key".into());
        }

        let dns_resolver =
            parse_dns_resolver(env::var("XAI_RECSYS_O2_DNS_RESOLVER").ok().as_deref());
        let dscp = parse_dscp(env::var("XAI_RECSYS_O2_DSCP").ok().as_deref());
        let max_write_reqs = env_usize(
            "XAI_RECSYS_O2_MAX_CONCURRENT_WRITE_REQUESTS",
            MAX_CONCURRENT_WRITE_REQUESTS,
        )
        .max(1);
        let write_chunk_concurrency =
            env_usize("XAI_RECSYS_O2_WRITE_CHUNK_CONCURRENCY", MAX_CONCURRENT).max(1);
        let write_chunk_size_mib = env_usize(
            "XAI_RECSYS_O2_WRITE_CHUNK_SIZE_MIB",
            MULTIPART_PART_SIZE / (1024 * 1024),
        )
        .max(1);
        let max_read_reqs = env_opt_usize("XAI_RECSYS_O2_MAX_CONCURRENT_READ_REQUESTS");
        let read_chunk_concurrency = env_opt_usize("XAI_RECSYS_O2_READ_CHUNK_CONCURRENCY");
        let read_chunk_size_mib = env_usize(
            "XAI_RECSYS_O2_READ_CHUNK_SIZE_MIB",
            DEFAULT_O2_READ_CHUNK_SIZE_MIB,
        )
        .max(1);

        Ok(Self {
            endpoint,
            access_key,
            secret_key,
            mtls_role,
            mtls_identity_files,
            dns_resolver,
            dscp,
            max_write_reqs,
            write_chunk_concurrency,
            write_chunk_size_mib,
            max_read_reqs,
            read_chunk_concurrency,
            read_chunk_size_mib,
        })
    }
}

fn configure_xai_o2_builder(
    bucket: &str,
) -> Result<(O2ClientBuilder, bool), Box<dyn std::error::Error + Send + Sync>> {
    let cfg = XaiO2EnvConfig::from_env()?;
    let needs_async = cfg.mtls_role.is_some();

    info!(
        "[checkpoint-store] Creating xai-o2 client bucket={} mtls={} dns={:?} dscp={:?} \
         max_write_reqs={} write_chunk_concurrency={} write_chunk_size_mib={} \
         max_read_reqs={:?} read_chunk_concurrency={:?} read_chunk_size_mib={}",
        bucket,
        needs_async,
        cfg.dns_resolver,
        if needs_async { None } else { cfg.dscp },
        cfg.max_write_reqs,
        cfg.write_chunk_concurrency,
        cfg.write_chunk_size_mib,
        cfg.max_read_reqs,
        cfg.read_chunk_concurrency,
        cfg.read_chunk_size_mib,
    );

    let mut builder = O2ClientBuilder::default();
    builder
        .endpoint(cfg.endpoint)
        .bucket(bucket)
        .prefix("")
        .dns_resolver(cfg.dns_resolver)
        .write_chunk_size_mib(cfg.write_chunk_size_mib)
        .write_chunk_concurrency(cfg.write_chunk_concurrency)
        .max_concurrent_write_requests(cfg.max_write_reqs)
        .read_chunk_size_mib(cfg.read_chunk_size_mib)
        .retry_max_times(MAX_RETRIES)
        .retry_min_delay(Duration::from_secs(1))
        .retry_max_delay(Duration::from_secs(32))
        .timeout(Duration::from_secs(300))
        .io_timeout(Duration::from_secs(300))
        .trace_always(false);

    if let Some(max_read) = cfg.max_read_reqs {
        builder.max_concurrent_read_requests(max_read);
    }
    if let Some(read_conc) = cfg.read_chunk_concurrency {
        builder.read_chunk_concurrency(read_conc);
    }

    if let Some(role) = cfg.mtls_role {
        if cfg.dscp.is_some() {
            warn!(
                "[checkpoint-store] ignoring XAI_RECSYS_O2_DSCP because xai-o2 does not support DSCP with mTLS"
            );
        }
        builder.mtls_role(role);
        if let Some((cert, key)) = cfg.mtls_identity_files {
            builder.mtls_identity_files(cert, key);
        }
    } else {
        if let Some(dscp) = cfg.dscp {
            builder.dscp(dscp);
        }
        let skip_signature = cfg.access_key == "anonymous" && cfg.secret_key == "anonymous";
        if skip_signature {
            builder.allow_anonymous(true);
        } else {
            builder
                .access_key_id(cfg.access_key)
                .secret_access_key(cfg.secret_key);
        }
    }

    Ok((builder, needs_async))
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use xai_o2::base_client::{ListResult, O2Buffer, O2Entry, O2EntryMode, O2Metadata};

    #[derive(Debug)]
    struct MockO2Client {
        bucket: String,
        objects: Mutex<BTreeMap<String, (Bytes, i64)>>,
        list_page_size: usize,
        put_stream_calls: AtomicUsize,
        put_calls: AtomicUsize,
        stat_calls: AtomicUsize,
        get_stream_calls: AtomicUsize,
        fail_mid_stream_attempts: AtomicUsize,
    }

    impl MockO2Client {
        fn new(list_page_size: usize) -> Self {
            Self {
                bucket: "test-bucket".to_string(),
                objects: Mutex::new(BTreeMap::new()),
                list_page_size,
                put_stream_calls: AtomicUsize::new(0),
                put_calls: AtomicUsize::new(0),
                stat_calls: AtomicUsize::new(0),
                get_stream_calls: AtomicUsize::new(0),
                fail_mid_stream_attempts: AtomicUsize::new(0),
            }
        }

        fn o2_etag(data: &[u8]) -> String {
            let crc = crc32c::crc32c(data);
            format!("\"{:08x}-{}\"", crc, data.len())
        }
    }

    #[async_trait]
    impl BaseO2Client for MockO2Client {
        fn bucket(&self) -> &str {
            &self.bucket
        }

        fn prefix(&self) -> &str {
            ""
        }

        async fn put(&self, key: &str, data: Bytes) -> anyhow::Result<()> {
            self.put_calls.fetch_add(1, Ordering::SeqCst);
            let key = key.trim_start_matches('/').to_string();
            self.objects
                .lock()
                .unwrap()
                .insert(key, (data, 1_700_000_000));
            Ok(())
        }

        async fn get(&self, key: &str) -> anyhow::Result<O2Buffer> {
            let key = key.trim_start_matches('/');
            let data = self
                .objects
                .lock()
                .unwrap()
                .get(key)
                .map(|(b, _)| b.clone())
                .ok_or_else(|| anyhow::anyhow!("not found: {}", key))?;
            Ok(O2Buffer::from_chunks(vec![data]))
        }

        async fn get_with_range(
            &self,
            key: &str,
            _opts: GetOptions,
            range: Option<Range<u64>>,
        ) -> anyhow::Result<O2Buffer> {
            let key = key.trim_start_matches('/');
            let data = self
                .objects
                .lock()
                .unwrap()
                .get(key)
                .map(|(b, _)| b.clone())
                .ok_or_else(|| anyhow::anyhow!("not found: {}", key))?;
            let slice = match range {
                None => data,
                Some(r) => {
                    let start = (r.start as usize).min(data.len());
                    let end = (r.end as usize).min(data.len());
                    data.slice(start..end)
                }
            };
            Ok(O2Buffer::from_chunks(vec![slice]))
        }

        async fn delete(&self, key: &str) -> anyhow::Result<()> {
            let key = key.trim_start_matches('/');
            self.objects.lock().unwrap().remove(key);
            Ok(())
        }

        async fn delete_all(&self, path: &str) -> anyhow::Result<()> {
            let prefix = path.trim_start_matches('/');
            let mut map = self.objects.lock().unwrap();
            let to_remove: Vec<String> = map
                .keys()
                .filter(|k| k.starts_with(prefix))
                .cloned()
                .collect();
            for k in to_remove {
                map.remove(&k);
            }
            Ok(())
        }

        async fn list(&self, dir: &str, opts: ListOptions) -> anyhow::Result<ListResult> {
            let mut prefix = dir.trim_start_matches('/').to_string();
            if !prefix.is_empty() && !prefix.ends_with('/') {
                prefix.push('/');
            }

            let map = self.objects.lock().unwrap();
            let mut all_entries: Vec<O2Entry> = Vec::new();
            let mut seen_dirs = std::collections::BTreeSet::new();

            if !opts.recursive && !prefix.is_empty() {
                all_entries.push(O2Entry::new(
                    prefix.clone(),
                    O2EntryMode::Dir,
                    O2Metadata {
                        size: 0,
                        last_modified: 0,
                        etag: None,
                    },
                ));
            }

            for (key, (data, ts)) in map.iter() {
                if !key.starts_with(&prefix) {
                    continue;
                }
                let rest = &key[prefix.len()..];
                if opts.recursive || !rest.contains('/') {
                    all_entries.push(O2Entry::new(
                        key.clone(),
                        O2EntryMode::File,
                        O2Metadata {
                            size: data.len() as u64,
                            last_modified: *ts,
                            etag: Some(Self::o2_etag(data)),
                        },
                    ));
                } else if let Some(first_slash) = rest.find('/') {
                    let subdir = format!("{}{}/", prefix, &rest[..first_slash]);
                    if seen_dirs.insert(subdir.clone()) {
                        all_entries.push(O2Entry::new(
                            subdir,
                            O2EntryMode::Dir,
                            O2Metadata {
                                size: 0,
                                last_modified: 0,
                                etag: None,
                            },
                        ));
                    }
                }
            }

            all_entries.sort_by(|a, b| a.path().cmp(b.path()));
            let filtered: Vec<O2Entry> = match opts.start_after {
                Some(ref after) => all_entries
                    .into_iter()
                    .filter(|e| e.path() > after.as_str())
                    .collect(),
                None => all_entries,
            };

            let limit = opts.limit.unwrap_or(self.list_page_size);
            if filtered.len() > limit {
                let page: Vec<O2Entry> = filtered.into_iter().take(limit).collect();
                let cursor = page.last().map(|e| e.path().to_string());
                Ok(ListResult {
                    entries: page,
                    cursor,
                })
            } else {
                Ok(ListResult {
                    entries: filtered,
                    cursor: None,
                })
            }
        }

        async fn stat(&self, key: &str) -> anyhow::Result<O2Metadata> {
            self.stat_calls.fetch_add(1, Ordering::SeqCst);
            let key = key.trim_start_matches('/');
            let map = self.objects.lock().unwrap();
            let (data, ts) = map
                .get(key)
                .ok_or_else(|| anyhow::anyhow!("not found: {}", key))?;
            Ok(O2Metadata {
                size: data.len() as u64,
                last_modified: *ts,
                etag: Some(Self::o2_etag(data)),
            })
        }

        async fn exists(&self, key: &str) -> anyhow::Result<bool> {
            let key = key.trim_start_matches('/');
            Ok(self.objects.lock().unwrap().contains_key(key))
        }

        async fn get_stream(&self, key: &str) -> anyhow::Result<O2ByteStream> {
            self.get_stream_calls.fetch_add(1, Ordering::SeqCst);
            let key = key.trim_start_matches('/');
            let data = self
                .objects
                .lock()
                .unwrap()
                .get(key)
                .map(|(b, _)| b.clone())
                .ok_or_else(|| anyhow::anyhow!("not found: {}", key))?;
            let mut chunks: Vec<anyhow::Result<Bytes>> = Vec::new();
            let mut pos = 0;
            while pos < data.len() {
                let end = (pos + 7).min(data.len());
                chunks.push(Ok(data.slice(pos..end)));
                pos = end;
            }
            if self
                .fail_mid_stream_attempts
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                .is_ok()
            {
                let cut = chunks.len().min(1);
                chunks.truncate(cut);
                chunks.push(Err(anyhow::anyhow!("injected mid-stream disconnect")));
            }
            Ok(Box::pin(stream::iter(chunks)))
        }

        async fn put_stream(&self, key: &str, mut stream: O2ByteStream) -> anyhow::Result<u64> {
            self.put_stream_calls.fetch_add(1, Ordering::SeqCst);
            let mut acc = Vec::new();
            while let Some(chunk) = stream.try_next().await? {
                acc.extend_from_slice(&chunk);
            }
            let len = acc.len() as u64;
            let key = key.trim_start_matches('/').to_string();
            self.objects
                .lock()
                .unwrap()
                .insert(key, (Bytes::from(acc), 1_700_000_000));
            Ok(len)
        }
    }

    #[test]
    fn url_scheme_detection_and_parsing() {
        assert!(is_o2_url("o2://bucket/prefix/a"));
        assert!(is_o2_url("s3://bucket/prefix/a"));
        assert!(is_o2_url("s3-o2://bucket/prefix/a"));
        assert!(!is_o2_url("gs://bucket/prefix/a"));
        assert!(!is_o2_url("/data/checkpoints/run"));

        assert!(is_gcs_url("gs://bucket/prefix/a"));
        assert!(!is_gcs_url("o2://bucket/prefix/a"));

        assert!(is_storage_url("o2://bucket/p"));
        assert!(is_storage_url("s3://bucket/p"));
        assert!(is_storage_url("s3-o2://bucket/p"));
        assert!(is_storage_url("gs://bucket/p"));
        assert!(!is_storage_url("/data/checkpoints"));

        for url in [
            "o2://my-bucket/a/b/c",
            "s3://my-bucket/a/b/c",
            "s3-o2://my-bucket/a/b/c",
        ] {
            let (scheme, bucket, path) = parse_storage_url(url).unwrap();
            assert_eq!(scheme, StorageScheme::O2);
            assert_eq!(bucket, "my-bucket");
            assert_eq!(path.as_ref(), "a/b/c");
        }

        let (scheme, bucket, path) = parse_storage_url("gs://gcs-bucket/x/y").unwrap();
        assert_eq!(scheme, StorageScheme::Gcs);
        assert_eq!(bucket, "gcs-bucket");
        assert_eq!(path.as_ref(), "x/y");

        assert!(parse_storage_url("http://example.com/a").is_err());
        assert!(parse_storage_url("o2:///missing-bucket").is_err());
    }

    #[test]
    fn sanitize_path_replaces_disallowed_chars() {
        assert_eq!(sanitize_path_for_o2("params.foo/c/0/0"), "params.foo/c/0/0");
        assert_eq!(sanitize_path_for_o2("a~b:c*d/e"), "a_b_c_d/e");
    }

    #[test]
    fn etag_verification_checks_o2_crc32c_and_s3_md5() {
        let data = b"hello recsys checkpoint";
        let crc = crc32c::crc32c(data);
        let good_o2 = format!("\"{:08x}-{}\"", crc, data.len());
        assert!(verify_etag("k", Some(&good_o2), crc, data).is_ok());

        let bad_o2 = format!("\"{:08x}-{}\"", crc ^ 1, data.len());
        assert!(verify_etag("k", Some(&bad_o2), crc, data).is_err());

        let good_md5 = format!("\"{:x}\"", md5::compute(data));
        assert!(verify_etag("k", Some(&good_md5), crc, data).is_ok());
        assert!(verify_etag("k", Some("\"00000000000000000000000000000000\""), crc, data).is_err());

        assert!(
            verify_etag(
                "k",
                Some("\"abcdef0123456789abcdef0123456789-4\""),
                crc,
                data
            )
            .is_ok()
        );
        assert!(verify_etag("k", None, crc, data).is_ok());
    }

    #[test]
    fn parse_dns_resolver_and_dscp_knobs() {
        assert_eq!(parse_dns_resolver(None), DnsResolver::System);
        assert_eq!(parse_dns_resolver(Some("system")), DnsResolver::System);
        assert_eq!(parse_dns_resolver(Some("Hickory")), DnsResolver::Hickory);
        assert_eq!(parse_dns_resolver(Some("unknown")), DnsResolver::System);

        assert_eq!(parse_dscp(None), None);
        assert_eq!(parse_dscp(Some("")), None);
        assert_eq!(parse_dscp(Some("0")), Some(0));
        assert_eq!(parse_dscp(Some("24")), Some(24));
        assert_eq!(parse_dscp(Some("63")), Some(63));
        assert_eq!(parse_dscp(Some("64")), None);
        assert_eq!(parse_dscp(Some("abc")), None);
    }

    #[tokio::test]
    async fn xai_o2_store_full_ops_roundtrip() {
        let mock = Arc::new(MockO2Client::new(2));
        let o2_store = Arc::new(XaiO2Store::from_client(mock.clone()));
        let store = Store::XaiO2(o2_store.clone());

        let p1 = ObjectPath::from("run/elapsed_samples_100/r0/completed");
        let p2 = ObjectPath::from("run/elapsed_samples_100/r0/orbax-ckpt/manifest.ocdbt");
        let p3 = ObjectPath::from("run/elapsed_samples_200/r0/completed");
        let p_sibling = ObjectPath::from("run/elapsed_samples_1000/r0/completed");

        store
            .put(&p1, Bytes::from_static(b"100"), "p1")
            .await
            .unwrap();
        store
            .put(&p2, Bytes::from_static(b"0123456789abcdefghij"), "p2")
            .await
            .unwrap();
        store
            .put(&p3, Bytes::from_static(b"200"), "p3")
            .await
            .unwrap();
        store
            .put(&p_sibling, Bytes::from_static(b"1000"), "p_sibling")
            .await
            .unwrap();

        assert_eq!(store.get(&p1, "p1").await.unwrap().as_ref(), b"100");
        assert!(store.exists(&p1, "p1").await.unwrap());
        assert!(
            !store
                .exists(&ObjectPath::from("run/missing"), "missing")
                .await
                .unwrap()
        );
        let meta = store.stat(&p2, "p2").await.unwrap();
        assert_eq!(meta.size, 20);
        assert_eq!(meta.last_modified_secs, Some(1_700_000_000));
        assert!(meta.e_tag.is_some());

        assert_eq!(
            store.get_range(&p2, 4..10, "p2").await.unwrap().as_ref(),
            b"456789"
        );
        assert!(
            store
                .get_range(&p2, 5..5, "empty")
                .await
                .unwrap()
                .is_empty()
        );
        assert!(
            store
                .get_range(&p2, Range { start: 10, end: 5 }, "inverted")
                .await
                .is_err()
        );
        assert!(store.get_range(&p2, 15..25, "past-eof").await.is_err());

        let mut buf = vec![0u8; 20];
        let n = store
            .get_into_slice(&p2, &mut buf, true, false, "p2")
            .await
            .unwrap();
        assert_eq!(n, 20);
        assert_eq!(&buf, b"0123456789abcdefghij");

        let mut larger = vec![0u8; 32];
        let n = store
            .get_into_slice(&p2, &mut larger, true, true, "p2-short")
            .await
            .unwrap();
        assert_eq!(n, 20);
        assert!(
            store
                .get_into_slice(&p2, &mut larger, true, false, "p2-exact-fail")
                .await
                .is_err()
        );

        let all = store
            .list(&ObjectPath::from("run"), "list-all")
            .await
            .unwrap();
        assert_eq!(all.len(), 4);

        let delim = store
            .list_delimited(&ObjectPath::from("run"), "list-delim")
            .await
            .unwrap();
        assert!(delim.objects.is_empty());
        let mut dirs: Vec<&str> = delim.common_prefixes.iter().map(|p| p.as_ref()).collect();
        dirs.sort();
        assert_eq!(
            dirs,
            vec![
                "run/elapsed_samples_100",
                "run/elapsed_samples_1000",
                "run/elapsed_samples_200"
            ]
        );

        let tmp = tempfile::tempdir().unwrap();
        let small_file = tmp.path().join("small.bin");
        let large_file = tmp.path().join("large.bin");
        std::fs::write(&small_file, b"tiny-file").unwrap();
        let big_payload: Vec<u8> = (0..1024u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&large_file, &big_payload).unwrap();

        let p_small = ObjectPath::from("uploads/small.bin");
        let p_large = ObjectPath::from("uploads/large.bin");
        let puts_before = mock.put_calls.load(Ordering::SeqCst);
        let streams_before = mock.put_stream_calls.load(Ordering::SeqCst);
        assert_eq!(
            o2_store
                .put_file_with_threshold(&p_small, &small_file, 256, "small")
                .await
                .unwrap(),
            9
        );
        assert_eq!(
            o2_store
                .put_file_with_threshold(&p_large, &large_file, 256, "large")
                .await
                .unwrap(),
            1024
        );
        assert_eq!(mock.put_calls.load(Ordering::SeqCst), puts_before + 1);
        assert_eq!(
            mock.put_stream_calls.load(Ordering::SeqCst),
            streams_before + 1
        );
        assert_eq!(
            store.get(&p_small, "small").await.unwrap().as_ref(),
            b"tiny-file"
        );
        assert_eq!(
            store.get(&p_large, "large").await.unwrap().as_ref(),
            big_payload.as_slice()
        );

        store
            .delete_all(&ObjectPath::from("run/elapsed_samples_100"), "del-100")
            .await
            .unwrap();
        assert!(!store.exists(&p1, "p1").await.unwrap());
        assert!(!store.exists(&p2, "p2").await.unwrap());
        assert!(store.exists(&p_sibling, "p_sibling").await.unwrap());

        store.delete(&p3, "p3").await.unwrap();
        assert!(!store.exists(&p3, "p3").await.unwrap());
    }

    #[tokio::test]
    async fn checkpoint_store_object_store_full_ops_roundtrip() {
        let mem: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let ckpt_store = Arc::new(
            CheckpointStore::from_object_store(mem).with_retry_base_delay(Duration::from_millis(1)),
        );
        let store = Store::ObjectStore(ckpt_store.clone());

        let p1 = ObjectPath::from("ckpt/elapsed_samples_10/r0/completed");
        let p2 = ObjectPath::from("ckpt/elapsed_samples_10/r0/data.bin");
        let p3 = ObjectPath::from("ckpt/elapsed_samples_100/r0/completed");
        store
            .put(&p1, Bytes::from_static(b"ok"), "p1")
            .await
            .unwrap();
        store
            .put(&p2, Bytes::from_static(b"abcdefghijklmnop"), "p2")
            .await
            .unwrap();
        store
            .put(&p3, Bytes::from_static(b"ok"), "p3")
            .await
            .unwrap();

        assert_eq!(
            store.get_range(&p2, 2..7, "range").await.unwrap().as_ref(),
            b"cdefg"
        );
        assert!(store.get_range(&p2, 10..20, "oob").await.is_err());

        let mut buf = vec![0u8; 16];
        let n = store
            .get_into_slice(&p2, &mut buf, false, false, "slice")
            .await
            .unwrap();
        assert_eq!(n, 16);
        assert_eq!(&buf, b"abcdefghijklmnop");

        assert!(store.exists(&p1, "p1").await.unwrap());
        assert!(
            !store
                .exists(&ObjectPath::from("ckpt/none"), "none")
                .await
                .unwrap()
        );
        assert_eq!(store.stat(&p2, "p2").await.unwrap().size, 16);

        let delim = store
            .list_delimited(&ObjectPath::from("ckpt"), "delim")
            .await
            .unwrap();
        let mut dirs: Vec<&str> = delim.common_prefixes.iter().map(|p| p.as_ref()).collect();
        dirs.sort();
        assert_eq!(
            dirs,
            vec!["ckpt/elapsed_samples_10", "ckpt/elapsed_samples_100"]
        );

        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("streamed.bin");
        let payload: Vec<u8> = (0..512u32).map(|i| (i % 199) as u8).collect();
        std::fs::write(&file, &payload).unwrap();
        let dest = ObjectPath::from("uploads/streamed.bin");
        assert_eq!(
            ckpt_store
                .put_file_with_threshold(&dest, &file, 128, "streamed")
                .await
                .unwrap(),
            512
        );
        assert_eq!(
            store.get(&dest, "streamed").await.unwrap().as_ref(),
            payload.as_slice()
        );

        store
            .delete_all(&ObjectPath::from("ckpt/elapsed_samples_10"), "del10")
            .await
            .unwrap();
        assert!(!store.exists(&p1, "p1").await.unwrap());
        assert!(!store.exists(&p2, "p2").await.unwrap());
        assert!(store.exists(&p3, "p3").await.unwrap());
    }

    #[tokio::test]
    async fn get_into_slice_does_not_retry_permanent_errors_and_retries_mid_stream_failures() {
        let missing = ObjectPath::from("missing/array.bin");
        let mut buf = vec![0u8; 32];

        let mem: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let ckpt_store =
            CheckpointStore::from_object_store(mem).with_retry_base_delay(Duration::from_secs(60));
        let err = tokio::time::timeout(
            Duration::from_secs(2),
            ckpt_store.get_into_slice(&missing, &mut buf, true, false, "missing"),
        )
        .await
        .expect("CheckpointStore::get_into_slice must not retry NotFound")
        .unwrap_err();
        assert!(
            err.contains("GET missing failed"),
            "unexpected err: {}",
            err
        );

        let mock = Arc::new(MockO2Client::new(4));
        let o2_store =
            XaiO2Store::from_client(mock.clone()).with_retry_base_delay(Duration::from_secs(60));

        let err = tokio::time::timeout(
            Duration::from_secs(2),
            o2_store.get_into_slice(&missing, &mut buf, true, false, "missing-stat"),
        )
        .await
        .expect("XaiO2Store::get_into_slice must not retry stat failure")
        .unwrap_err();
        assert!(
            err.contains("STAT missing-stat failed"),
            "unexpected err: {}",
            err
        );
        assert_eq!(mock.stat_calls.load(Ordering::SeqCst), 1);
        assert_eq!(mock.get_stream_calls.load(Ordering::SeqCst), 0);

        let err = tokio::time::timeout(
            Duration::from_secs(2),
            o2_store.get_into_slice(&missing, &mut buf, false, false, "missing-stream"),
        )
        .await
        .expect("XaiO2Store::get_into_slice must not retry get_stream failure")
        .unwrap_err();
        assert!(
            err.contains("GET stream missing-stream failed"),
            "unexpected err: {}",
            err
        );
        assert_eq!(mock.get_stream_calls.load(Ordering::SeqCst), 1);

        let payload = b"0123456789abcdefghij0123456789ab";
        let key = ObjectPath::from("present/array.bin");
        o2_store
            .put(&key, Bytes::from_static(payload), "seed")
            .await
            .unwrap();
        mock.fail_mid_stream_attempts.store(1, Ordering::SeqCst);
        let fast_o2_store =
            XaiO2Store::from_client(mock.clone()).with_retry_base_delay(Duration::from_millis(1));
        let streams_before = mock.get_stream_calls.load(Ordering::SeqCst);
        let n = fast_o2_store
            .get_into_slice(&key, &mut buf, true, false, "retry-mid-stream")
            .await
            .unwrap();
        assert_eq!(n, payload.len());
        assert_eq!(&buf, payload);
        assert_eq!(
            mock.get_stream_calls.load(Ordering::SeqCst),
            streams_before + 2
        );
    }

    #[test]
    #[serial_test::serial]
    fn env_config_parses_mtls_dns_dscp_and_backend_opt_in() {
        struct EnvGuard(Vec<(&'static str, Option<String>)>);
        impl EnvGuard {
            fn set(pairs: &[(&'static str, Option<&str>)]) -> Self {
                let mut prev = Vec::with_capacity(pairs.len());
                for &(k, v) in pairs {
                    prev.push((k, env::var(k).ok()));
                    match v {
                        Some(val) => unsafe { env::set_var(k, val) },
                        None => unsafe { env::remove_var(k) },
                    }
                }
                Self(prev)
            }
        }
        impl Drop for EnvGuard {
            fn drop(&mut self) {
                for (k, prev) in self.0.drain(..) {
                    match prev {
                        Some(val) => unsafe { env::set_var(k, val) },
                        None => unsafe { env::remove_var(k) },
                    }
                }
            }
        }

        {
            let _g = EnvGuard::set(&[("XAI_RECSYS_S3_BACKEND", Some("xai-o2"))]);
            assert!(use_xai_o2_for("o2://b/k"));
            assert!(use_xai_o2_for("s3://b/k"));
            assert!(use_xai_o2_for("s3-o2://b/k"));
            assert!(!use_xai_o2_for("gs://b/k"));
        }

        {
            let _g = EnvGuard::set(&[
                ("XAI_O2_ENDPOINT_URL", Some("http://nova.o2.int-x.ai")),
                ("XAI_O2_ACCESS_KEY_ID", Some("anonymous")),
                ("XAI_O2_SECRET_ACCESS_KEY", Some("anonymous")),
                ("XAI_RECSYS_O2_MTLS_ROLE", None),
                ("XAI_RECSYS_O2_MTLS_CERT", None),
                ("XAI_RECSYS_O2_MTLS_KEY", None),
                ("XAI_RECSYS_O2_DNS_RESOLVER", Some("hickory")),
                ("XAI_RECSYS_O2_DSCP", Some("24")),
                ("XAI_RECSYS_O2_MAX_CONCURRENT_READ_REQUESTS", Some("64")),
                ("XAI_RECSYS_O2_READ_CHUNK_CONCURRENCY", Some("12")),
                ("XAI_RECSYS_O2_READ_CHUNK_SIZE_MIB", Some("16")),
            ]);
            let cfg = XaiO2EnvConfig::from_env().unwrap();
            assert_eq!(cfg.dns_resolver, DnsResolver::Hickory);
            assert_eq!(cfg.dscp, Some(24));
            assert_eq!(cfg.max_read_reqs, Some(64));
            assert_eq!(cfg.read_chunk_concurrency, Some(12));
            assert_eq!(cfg.read_chunk_size_mib, 16);
            let (_builder, needs_async) = configure_xai_o2_builder("b").unwrap();
            assert!(!needs_async);
        }

        {
            let _g = EnvGuard::set(&[
                ("XAI_O2_ENDPOINT_URL", Some("https://atla.o2.int-x.ai")),
                ("XAI_RECSYS_O2_MTLS_ROLE", Some("recsys-reader")),
                ("XAI_RECSYS_O2_MTLS_CERT", Some("/etc/tls/tls.crt")),
                ("XAI_RECSYS_O2_MTLS_KEY", Some("/etc/tls/tls.key")),
                ("XAI_RECSYS_O2_DSCP", Some("24")),
            ]);
            let (_builder, needs_async) = configure_xai_o2_builder("b").unwrap();
            assert!(needs_async);
        }
        {
            let _g = EnvGuard::set(&[
                ("XAI_O2_ENDPOINT_URL", Some("https://atla.o2.int-x.ai")),
                ("XAI_RECSYS_O2_MTLS_ROLE", Some("recsys-reader")),
                ("XAI_RECSYS_O2_MTLS_CERT", Some("/etc/tls/tls.crt")),
                ("XAI_RECSYS_O2_MTLS_KEY", None),
            ]);
            assert!(XaiO2EnvConfig::from_env().is_err());
        }
    }
}
