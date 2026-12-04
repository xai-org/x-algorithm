// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 X.AI Corp.
use std::fmt::Debug;

use anyhow::Result;
use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::BoxStream;

#[derive(Debug, Clone, Default)]
pub struct ListOptions {
    pub recursive: bool,
    pub limit: Option<usize>,
    pub start_after: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ListResult {
    pub entries: Vec<O2Entry>,
    pub cursor: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum O2EntryMode {
    File,
    Dir,
}

#[derive(Debug, Clone)]
pub struct O2Entry {
    path: String,
    mode: O2EntryMode,
    metadata: O2Metadata,
}

impl O2Entry {
    pub fn new(path: String, mode: O2EntryMode, metadata: O2Metadata) -> Self {
        Self {
            path,
            mode,
            metadata,
        }
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn mode(&self) -> O2EntryMode {
        self.mode
    }

    pub fn is_file(&self) -> bool {
        self.mode == O2EntryMode::File
    }

    pub fn is_dir(&self) -> bool {
        self.mode == O2EntryMode::Dir
    }

    pub fn metadata(&self) -> &O2Metadata {
        &self.metadata
    }
}

#[derive(Debug, Clone, Default)]
pub struct GetOptions {
    pub if_match: Option<String>,
}

pub type O2ByteStream = BoxStream<'static, Result<Bytes>>;

#[derive(Debug, Clone)]
pub struct O2Buffer {
    chunks: Vec<Bytes>,
    len: usize,
}

impl O2Buffer {
    pub fn from_chunks(chunks: Vec<Bytes>) -> Self {
        let len = chunks.iter().map(|c| c.len()).sum();
        Self { chunks, len }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn to_bytes(&self) -> Bytes {
        match self.chunks.len() {
            0 => Bytes::new(),
            1 => self.chunks[0].clone(),
            _ => {
                let mut buf = Vec::with_capacity(self.len);
                for chunk in &self.chunks {
                    buf.extend_from_slice(chunk);
                }
                Bytes::from(buf)
            }
        }
    }

    pub fn chunks(&self) -> &[Bytes] {
        &self.chunks
    }
}

#[derive(Debug, Clone)]
pub struct O2Metadata {
    pub size: u64,
    pub last_modified: i64,
    pub etag: Option<String>,
}

impl O2Metadata {
    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn etag(&self) -> Option<&str> {
        self.etag.as_deref()
    }
}

#[async_trait]
pub trait BaseO2Client: Debug + Send + Sync {
    fn bucket(&self) -> &str;

    fn prefix(&self) -> &str;

    async fn put(&self, key: &str, data: Bytes) -> Result<()>;

    async fn get(&self, key: &str) -> Result<O2Buffer>;

    async fn get_with_range(
        &self,
        key: &str,
        opts: GetOptions,
        range: Option<std::ops::Range<u64>>,
    ) -> Result<O2Buffer> {
        let _ = (key, opts, range);
        Err(anyhow::anyhow!(
            "get_with_range is not supported by this client"
        ))
    }

    async fn delete(&self, key: &str) -> Result<()>;

    async fn delete_all(&self, path: &str) -> Result<()>;

    async fn list(&self, dir: &str, opts: ListOptions) -> Result<ListResult>;

    async fn stat(&self, key: &str) -> Result<O2Metadata>;

    async fn exists(&self, key: &str) -> Result<bool>;

    async fn get_stream(&self, key: &str) -> Result<O2ByteStream>;

    async fn get_stream_with_range(
        &self,
        key: &str,
        opts: GetOptions,
        range: Option<std::ops::Range<u64>>,
    ) -> Result<O2ByteStream> {
        let _ = (key, opts, range);
        Err(anyhow::anyhow!(
            "get_stream_with_range is not supported by this client"
        ))
    }

    async fn put_stream(&self, key: &str, stream: O2ByteStream) -> Result<u64>;
}
