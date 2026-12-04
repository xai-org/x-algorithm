// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 X.AI Corp.
use std::fmt;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use bytes::Bytes;
use object_store::path::Path as ObjectPath;

use crate::checkpoint_store::{Store, get_store_async};

const MANIFEST_MAGIC: [u8; 4] = [0x0c, 0xdb, 0x3a, 0x2a];
const BTREE_NODE_MAGIC: [u8; 4] = [0x0c, 0xdb, 0x20, 0xde];
const VERSION_ZSTD: [u8; 2] = [0, 1];
const OUTER_HEADER_LEN: usize = 14;
const OUTER_CRC_LEN: usize = 4;
pub const INDIRECT_VALUE_TRAILER: usize = 20;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OcdbtValue {
    File {
        fname: String,
        offset: usize,
        size: usize,
    },
    Inline(Vec<u8>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcdbtShard {
    pub name: String,
    pub value: OcdbtValue,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OcdbtError {
    Transient(String),
    Permanent(String),
}

impl fmt::Display for OcdbtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Transient(s) => write!(f, "transient: {s}"),
            Self::Permanent(s) => write!(f, "permanent: {s}"),
        }
    }
}

impl std::error::Error for OcdbtError {}

fn bad(what: impl Into<String>) -> OcdbtError {
    OcdbtError::Permanent(format!("ocdbt: {}", what.into()))
}

fn io_err(path: &Path, e: std::io::Error) -> OcdbtError {
    OcdbtError::Transient(format!("ocdbt: {}: {e}", path.display()))
}

pub trait RangeReader: Send + Sync {
    fn read_all(&self, rel_path: &str) -> Result<Vec<u8>, OcdbtError>;

    fn read_range(&self, rel_path: &str, offset: u64, size: usize) -> Result<Vec<u8>, OcdbtError>;
}

#[async_trait]
pub trait AsyncRangeReader: Send + Sync {
    async fn read_all(&self, rel_path: &str) -> Result<Bytes, OcdbtError>;

    async fn read_range(
        &self,
        rel_path: &str,
        offset: u64,
        size: usize,
    ) -> Result<Bytes, OcdbtError>;
}

#[derive(Debug, Clone)]
pub struct LocalFileRangeReader {
    root: PathBuf,
}

impl LocalFileRangeReader {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
}

impl RangeReader for LocalFileRangeReader {
    fn read_all(&self, rel_path: &str) -> Result<Vec<u8>, OcdbtError> {
        let path = self.root.join(rel_path);
        std::fs::read(&path).map_err(|e| io_err(&path, e))
    }

    fn read_range(&self, rel_path: &str, offset: u64, size: usize) -> Result<Vec<u8>, OcdbtError> {
        let path = self.root.join(rel_path);
        let mut f = std::fs::File::open(&path).map_err(|e| io_err(&path, e))?;
        f.seek(SeekFrom::Start(offset))
            .map_err(|e| io_err(&path, e))?;
        let mut buf = vec![0u8; size];
        f.read_exact(&mut buf).map_err(|e| io_err(&path, e))?;
        Ok(buf)
    }
}

#[async_trait]
impl AsyncRangeReader for LocalFileRangeReader {
    async fn read_all(&self, rel_path: &str) -> Result<Bytes, OcdbtError> {
        let reader = self.clone();
        let rel = rel_path.to_string();
        tokio::task::spawn_blocking(move || RangeReader::read_all(&reader, &rel).map(Bytes::from))
            .await
            .map_err(|e| OcdbtError::Transient(format!("ocdbt: local read join: {e}")))?
    }

    async fn read_range(
        &self,
        rel_path: &str,
        offset: u64,
        size: usize,
    ) -> Result<Bytes, OcdbtError> {
        let reader = self.clone();
        let rel = rel_path.to_string();
        tokio::task::spawn_blocking(move || {
            RangeReader::read_range(&reader, &rel, offset, size).map(Bytes::from)
        })
        .await
        .map_err(|e| OcdbtError::Transient(format!("ocdbt: local range read join: {e}")))?
    }
}

#[derive(Clone)]
pub struct StoreRangeReader {
    store: Store,
    root_prefix: String,
}

impl StoreRangeReader {
    pub fn new(store: Store, root_prefix: impl Into<String>) -> Self {
        Self {
            store,
            root_prefix: root_prefix.into().trim_matches('/').to_string(),
        }
    }

    pub async fn from_url(url: &str) -> Result<Self, OcdbtError> {
        let (store, base_path) = get_store_async(url)
            .await
            .map_err(|e| OcdbtError::Transient(format!("ocdbt: open store {url}: {e}")))?;
        Ok(Self::new(store, base_path.as_ref()))
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    pub fn root_prefix(&self) -> &str {
        &self.root_prefix
    }

    fn object_path(&self, rel_path: &str) -> ObjectPath {
        let rel = rel_path.trim_start_matches('/');
        if self.root_prefix.is_empty() {
            ObjectPath::from(rel)
        } else if rel.is_empty() {
            ObjectPath::from(self.root_prefix.as_str())
        } else {
            ObjectPath::from(format!("{}/{}", self.root_prefix, rel))
        }
    }
}

#[async_trait]
impl AsyncRangeReader for StoreRangeReader {
    async fn read_all(&self, rel_path: &str) -> Result<Bytes, OcdbtError> {
        let path = self.object_path(rel_path);
        self.store
            .get(&path, rel_path)
            .await
            .map_err(|e| OcdbtError::Transient(format!("ocdbt: {e}")))
    }

    async fn read_range(
        &self,
        rel_path: &str,
        offset: u64,
        size: usize,
    ) -> Result<Bytes, OcdbtError> {
        let end = offset
            .checked_add(size as u64)
            .ok_or_else(|| bad("byte range overflow"))?;
        let path = self.object_path(rel_path);
        self.store
            .get_range(&path, offset..end, rel_path)
            .await
            .map_err(|e| OcdbtError::Transient(format!("ocdbt: {e}")))
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn varint(&mut self) -> Result<u64, OcdbtError> {
        let mut val: u64 = 0;
        let mut shift = 0u32;
        loop {
            let b = *self
                .data
                .get(self.pos)
                .ok_or_else(|| bad("truncated varint"))?;
            if shift >= 64 {
                return Err(bad("varint overflow"));
            }
            val |= u64::from(b & 0x7f) << shift;
            shift += 7;
            self.pos += 1;
            if b & 0x80 == 0 {
                return Ok(val);
            }
        }
    }

    fn varint_usize(&mut self) -> Result<usize, OcdbtError> {
        usize::try_from(self.varint()?).map_err(|_| bad("varint does not fit usize"))
    }

    fn u8(&mut self) -> Result<u8, OcdbtError> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or_else(|| bad("truncated byte"))?;
        self.pos += 1;
        Ok(b)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], OcdbtError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| bad("length overflow"))?;
        let s = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| bad("truncated bytes"))?;
        self.pos = end;
        Ok(s)
    }

    fn skip(&mut self, n: usize) -> Result<(), OcdbtError> {
        self.take(n).map(|_| ())
    }

    fn lists(&mut self, count: usize, lists: &mut [&mut Vec<usize>]) -> Result<(), OcdbtError> {
        for list in lists.iter_mut() {
            list.reserve(count);
            for _ in 0..count {
                let v = self.varint_usize()?;
                list.push(v);
            }
        }
        Ok(())
    }

    fn names(&mut self, with_lengths: bool) -> Result<(Vec<String>, Vec<usize>), OcdbtError> {
        let num = self.varint_usize()?;
        let mut prefix_lens = Vec::with_capacity(num);
        if num > 0 {
            prefix_lens.push(0usize);
            for _ in 1..num {
                let v = self.varint_usize()?;
                prefix_lens.push(v);
            }
        }
        let mut suffix_lens = Vec::with_capacity(num);
        for _ in 0..num {
            let v = self.varint_usize()?;
            suffix_lens.push(v);
        }
        let mut lengths = Vec::new();
        if with_lengths {
            self.lists(num, &mut [&mut lengths])?;
        }
        let mut names: Vec<String> = Vec::with_capacity(num);
        for (p_len, s_len) in prefix_lens.into_iter().zip(suffix_lens) {
            let suffix =
                std::str::from_utf8(self.take(s_len)?).map_err(|_| bad("name is not utf-8"))?;
            let name = if p_len == 0 {
                suffix.to_string()
            } else {
                let prev = names
                    .last()
                    .ok_or_else(|| bad("prefix without predecessor"))?;
                let base = prev
                    .get(..p_len)
                    .ok_or_else(|| bad("name prefix out of range"))?;
                format!("{base}{suffix}")
            };
            names.push(name);
        }
        Ok((names, lengths))
    }

    fn data_files(&mut self) -> Result<Vec<String>, OcdbtError> {
        let (names, _base_path_lens) = self.names(true)?;
        Ok(names)
    }
}

fn decode_outer(raw: &[u8], magic: &[u8; 4], what: &str) -> Result<Vec<u8>, OcdbtError> {
    if raw.len() < OUTER_HEADER_LEN + OUTER_CRC_LEN {
        return Err(bad(format!("{what} too short")));
    }
    if raw[..4] != magic[..] {
        return Err(bad(format!("bad {what} magic")));
    }
    let declared = u64::from_le_bytes(raw[4..12].try_into().expect("8 bytes"));
    if declared != raw.len() as u64 {
        return Err(bad(format!("bad {what} size")));
    }
    if raw[12..14] != VERSION_ZSTD[..] {
        return Err(bad(format!("{what} is not version 0 zstd-compressed")));
    }
    let compressed = &raw[OUTER_HEADER_LEN..raw.len() - OUTER_CRC_LEN];
    zstd::stream::decode_all(compressed).map_err(|e| bad(format!("{what} zstd: {e}")))
}

#[derive(Debug, Clone)]
struct NodeRef {
    fname: String,
    offset: usize,
    size: usize,
    inherited: String,
}

enum DecodedNode {
    Interior(Vec<NodeRef>),
    Leaf(Vec<OcdbtShard>),
}

fn parse_manifest_root(raw: &[u8]) -> Result<NodeRef, OcdbtError> {
    let manifest = decode_outer(raw, &MANIFEST_MAGIC, "manifest")?;
    let mut c = Cursor::new(&manifest);

    c.skip(16)?;
    if c.u8()? != 0 {
        return Err(bad("manifest is not single"));
    }
    let _max_inline_value_bytes = c.varint()?;
    let _max_decoded_node_bytes = c.varint()?;
    let _version_tree_arity_log2 = c.varint()?;
    if c.u8()? != 1 {
        return Err(bad("compression is not zstd"));
    }
    c.skip(4)?;

    let fnames = c.data_files()?;

    let num_versions = c.varint_usize()?;
    if num_versions == 0 {
        return Err(bad("manifest has no versions"));
    }
    let mut generations = Vec::new();
    c.lists(num_versions, &mut [&mut generations])?;
    let mut root_heights = Vec::new();
    c.lists(num_versions, &mut [&mut root_heights])?;
    let (mut ids, mut offsets, mut lens) = (Vec::new(), Vec::new(), Vec::new());
    let (mut n_keys, mut n_tree, mut n_indirect) = (Vec::new(), Vec::new(), Vec::new());
    c.lists(
        num_versions,
        &mut [
            &mut ids,
            &mut offsets,
            &mut lens,
            &mut n_keys,
            &mut n_tree,
            &mut n_indirect,
        ],
    )?;
    c.skip(8 * num_versions)?;

    let latest = num_versions - 1;
    let root = fnames
        .get(ids[latest])
        .ok_or_else(|| bad("root data file id out of range"))?;

    Ok(NodeRef {
        fname: root.clone(),
        offset: offsets[latest],
        size: lens[latest],
        inherited: String::new(),
    })
}

fn child_may_match_prefix(
    prefix: &str,
    lo: &str,
    next_lo: Option<&str>,
    child_prefix: &str,
) -> bool {
    if prefix.is_empty() {
        return true;
    }
    if !(child_prefix.starts_with(prefix) || prefix.starts_with(child_prefix)) {
        return false;
    }
    if lo > prefix && !lo.starts_with(prefix) {
        return false;
    }
    if let Some(upper) = next_lo
        && upper <= prefix
    {
        return false;
    }
    true
}

fn parse_btree_node(raw: &[u8], inherited: &str, prefix: &str) -> Result<DecodedNode, OcdbtError> {
    let node = decode_outer(raw, &BTREE_NODE_MAGIC, "B+tree node")?;
    let mut c = Cursor::new(&node);

    let height = c.u8()?;
    let fnames = c.data_files()?;
    let (names, common_prefix_lens) = c.names(height != 0)?;

    if height != 0 {
        let (mut ids, mut offsets, mut lens) = (Vec::new(), Vec::new(), Vec::new());
        let (mut n_keys, mut n_tree, mut n_indirect) = (Vec::new(), Vec::new(), Vec::new());
        c.lists(
            names.len(),
            &mut [
                &mut ids,
                &mut offsets,
                &mut lens,
                &mut n_keys,
                &mut n_tree,
                &mut n_indirect,
            ],
        )?;
        if c.pos != node.len() {
            return Err(bad("bad B+tree node"));
        }

        let full_keys: Vec<String> = names.iter().map(|n| format!("{inherited}{n}")).collect();
        let mut children = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let child = fnames
                .get(ids[i])
                .ok_or_else(|| bad("interior entry data file id out of range"))?;
            let common = name
                .get(..common_prefix_lens[i])
                .ok_or_else(|| bad("subtree common prefix out of range"))?;
            let child_prefix = format!("{inherited}{common}");
            let next_lo = full_keys.get(i + 1).map(String::as_str);
            if !child_may_match_prefix(prefix, &full_keys[i], next_lo, &child_prefix) {
                continue;
            }
            children.push(NodeRef {
                fname: child.clone(),
                offset: offsets[i],
                size: lens[i],
                inherited: child_prefix,
            });
        }
        return Ok(DecodedNode::Interior(children));
    }

    let (mut value_lens, mut value_kinds) = (Vec::new(), Vec::new());
    c.lists(names.len(), &mut [&mut value_lens, &mut value_kinds])?;
    let num_indirect = value_kinds.iter().filter(|k| **k != 0).count();
    let (mut ind_fids, mut ind_offsets) = (Vec::new(), Vec::new());
    c.lists(num_indirect, &mut [&mut ind_fids, &mut ind_offsets])?;

    let mut out = Vec::new();
    let mut j = 0usize;
    for (i, name) in names.iter().enumerate() {
        let len = value_lens[i];
        let full = format!("{inherited}{name}");
        if value_kinds[i] == 0 {
            let bytes = c.take(len)?;
            if full.starts_with(prefix) {
                out.push(OcdbtShard {
                    name: full,
                    value: OcdbtValue::Inline(bytes.to_vec()),
                });
            }
        } else {
            let fid = ind_fids[j];
            let off = ind_offsets[j];
            j += 1;
            if full.starts_with(prefix) {
                let fname = fnames
                    .get(fid)
                    .ok_or_else(|| bad("leaf entry data file id out of range"))?;
                out.push(OcdbtShard {
                    name: full,
                    value: OcdbtValue::File {
                        fname: fname.clone(),
                        offset: off,
                        size: len
                            .checked_sub(INDIRECT_VALUE_TRAILER)
                            .ok_or_else(|| bad("indirect value shorter than its trailer"))?,
                    },
                });
            }
        }
    }
    if c.pos != node.len() {
        return Err(bad("bad B+tree node"));
    }
    Ok(DecodedNode::Leaf(out))
}

pub fn load_shard_sources(ocdbt_path: &Path, prefix: &str) -> Result<Vec<OcdbtShard>, OcdbtError> {
    load_shard_sources_with_reader(&LocalFileRangeReader::new(ocdbt_path), prefix)
}

pub fn load_shard_sources_with_reader(
    reader: &dyn RangeReader,
    prefix: &str,
) -> Result<Vec<OcdbtShard>, OcdbtError> {
    let manifest_raw = reader.read_all("manifest.ocdbt")?;
    let root = parse_manifest_root(&manifest_raw)?;

    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(node_ref) = stack.pop() {
        let raw = reader.read_range(&node_ref.fname, node_ref.offset as u64, node_ref.size)?;
        match parse_btree_node(&raw, &node_ref.inherited, prefix)? {
            DecodedNode::Interior(children) => {
                for child in children.into_iter().rev() {
                    stack.push(child);
                }
            }
            DecodedNode::Leaf(shards) => out.extend(shards),
        }
    }
    Ok(out)
}

pub async fn load_shard_sources_async(
    reader: &dyn AsyncRangeReader,
    prefix: &str,
) -> Result<Vec<OcdbtShard>, OcdbtError> {
    let manifest_raw = reader.read_all("manifest.ocdbt").await?;
    let root = parse_manifest_root(&manifest_raw)?;

    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(node_ref) = stack.pop() {
        let raw = reader
            .read_range(&node_ref.fname, node_ref.offset as u64, node_ref.size)
            .await?;
        match parse_btree_node(&raw, &node_ref.inherited, prefix)? {
            DecodedNode::Interior(children) => {
                for child in children.into_iter().rev() {
                    stack.push(child);
                }
            }
            DecodedNode::Leaf(shards) => out.extend(shards),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint_store::CheckpointStore;
    use object_store::ObjectStore;
    use object_store::memory::InMemory;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingReader<R> {
        inner: R,
        read_all_calls: AtomicUsize,
        read_range_calls: AtomicUsize,
    }

    impl<R> CountingReader<R> {
        fn new(inner: R) -> Self {
            Self {
                inner,
                read_all_calls: AtomicUsize::new(0),
                read_range_calls: AtomicUsize::new(0),
            }
        }
    }

    #[async_trait]
    impl<R: AsyncRangeReader> AsyncRangeReader for CountingReader<R> {
        async fn read_all(&self, rel_path: &str) -> Result<Bytes, OcdbtError> {
            self.read_all_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.read_all(rel_path).await
        }

        async fn read_range(
            &self,
            rel_path: &str,
            offset: u64,
            size: usize,
        ) -> Result<Bytes, OcdbtError> {
            self.read_range_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.read_range(rel_path, offset, size).await
        }
    }

    #[test]
    fn varint_matches_leb128() {
        let mut c = Cursor::new(&[0x00, 0x7f, 0x80, 0x01, 0xff, 0xff, 0x03]);
        assert_eq!(c.varint().unwrap(), 0);
        assert_eq!(c.varint().unwrap(), 127);
        assert_eq!(c.varint().unwrap(), 128);
        assert_eq!(c.varint().unwrap(), 65535);
        assert!(c.varint().is_err(), "past the end");
    }

    #[test]
    fn names_prefix_compression() {
        let mut buf = vec![3u8, 3, 6, 3, 4, 1];
        buf.extend_from_slice(b"emb/c/01");
        let mut c = Cursor::new(&buf);
        let (names, lens) = c.names(false).unwrap();
        assert_eq!(
            names,
            vec![
                "emb".to_string(),
                "emb/c/0".to_string(),
                "emb/c/1".to_string()
            ]
        );
        assert!(lens.is_empty());
        assert_eq!(c.pos, buf.len());
    }

    #[test]
    fn data_files_keep_full_paths_across_the_base_path_split() {
        let mut buf = vec![1u8, 19, 16];
        buf.extend_from_slice(b"ocdbt.process_0/d/x");
        let mut c = Cursor::new(&buf);
        assert_eq!(
            c.data_files().unwrap(),
            vec!["ocdbt.process_0/d/x".to_string()]
        );
        assert_eq!(c.pos, buf.len());
        let mut c = Cursor::new(&buf);
        assert_eq!(
            c.names(true).unwrap(),
            (vec!["ocdbt.process_0/d/x".to_string()], vec![16])
        );
    }

    #[test]
    fn outer_header_validation() {
        let mut raw = Vec::new();
        raw.extend_from_slice(&MANIFEST_MAGIC);
        raw.extend_from_slice(&0u64.to_le_bytes());
        raw.extend_from_slice(&VERSION_ZSTD);
        raw.extend_from_slice(&[0, 0, 0, 0]);
        assert!(decode_outer(&raw, &MANIFEST_MAGIC, "manifest").is_err());
        let n = raw.len() as u64;
        raw[4..12].copy_from_slice(&n.to_le_bytes());
        assert!(decode_outer(&raw, &BTREE_NODE_MAGIC, "B+tree node").is_err());
        assert!(decode_outer(&raw, &MANIFEST_MAGIC, "manifest").is_err());
    }

    #[test]
    fn missing_manifest_is_transient_io_error() {
        let err = load_shard_sources(Path::new("/nonexistent/orbax-ckpt"), "").unwrap_err();
        assert!(matches!(err, OcdbtError::Transient(_)), "{err}");
    }

    #[test]
    fn child_prefix_pruning_rules() {
        assert!(child_may_match_prefix("", "a/0", Some("b/0"), "a/"));
        assert!(!child_may_match_prefix(
            "params.",
            "emb/c/0",
            Some("emb/c/9"),
            "emb/"
        ));
        assert!(!child_may_match_prefix(
            "t.k1",
            "t.k00/c/0",
            Some("t.k09/c/0"),
            "t.k"
        ));
        assert!(!child_may_match_prefix(
            "t.k1",
            "t.k00/c/0",
            Some("t.k1"),
            "t.k"
        ));
        assert!(!child_may_match_prefix("t.k1", "t.k20/c/0", None, "t.k"));
        assert!(child_may_match_prefix(
            "t.k1",
            "t.k05/c/0",
            Some("t.k20/c/0"),
            "t.k"
        ));
        assert!(child_may_match_prefix(
            "t.k1",
            "t.k10/c/0",
            Some("t.k20/c/0"),
            "t.k1"
        ));
        assert!(child_may_match_prefix(
            "emb",
            "emb_table/c/0/0",
            None,
            "emb_table/c/"
        ));
    }

    #[tokio::test]
    async fn store_range_reader_roundtrip_over_synthetic_ocdbt() {
        fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
            loop {
                let mut byte = (v & 0x7f) as u8;
                v >>= 7;
                if v != 0 {
                    byte |= 0x80;
                }
                out.push(byte);
                if v == 0 {
                    break;
                }
            }
        }

        fn encode_outer(magic: &[u8; 4], payload: &[u8]) -> Vec<u8> {
            let compressed = zstd::stream::encode_all(payload, 1).unwrap();
            let total_len = (OUTER_HEADER_LEN + compressed.len() + OUTER_CRC_LEN) as u64;
            let mut out = Vec::with_capacity(total_len as usize);
            out.extend_from_slice(magic);
            out.extend_from_slice(&total_len.to_le_bytes());
            out.extend_from_slice(&VERSION_ZSTD);
            out.extend_from_slice(&compressed);
            out.extend_from_slice(&[0u8; OUTER_CRC_LEN]);
            out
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

        let mut leaf0 = Vec::new();
        leaf0.push(0);
        encode_names(&["d/data0"], Some(&[0]), &mut leaf0);
        encode_names(&["0/c/0", "1/c/0"], None, &mut leaf0);
        for v in [8usize, 52] {
            encode_varint(v as u64, &mut leaf0);
        }
        for k in [0usize, 1] {
            encode_varint(k as u64, &mut leaf0);
        }
        encode_varint(0, &mut leaf0);
        encode_varint(0, &mut leaf0);
        leaf0.extend_from_slice(b"inline0!");
        let leaf0_bytes = encode_outer(&BTREE_NODE_MAGIC, &leaf0);

        let mut leaf1 = Vec::new();
        leaf1.push(0);
        encode_names(&[], Some(&[]), &mut leaf1);
        encode_names(&["0/c/0"], None, &mut leaf1);
        encode_varint(7, &mut leaf1);
        encode_varint(0, &mut leaf1);
        leaf1.extend_from_slice(b"inlineB");
        let leaf1_bytes = encode_outer(&BTREE_NODE_MAGIC, &leaf1);

        let leaf0_off = 0usize;
        let leaf1_off = leaf0_bytes.len();
        let mut nodes_file = Vec::new();
        nodes_file.extend_from_slice(&leaf0_bytes);
        nodes_file.extend_from_slice(&leaf1_bytes);

        let mut root_node = Vec::new();
        root_node.push(1);
        encode_names(&["d/nodes"], Some(&[0]), &mut root_node);
        encode_names(&["a.0/c/0", "b.0/c/0"], Some(&[2, 2]), &mut root_node);
        for list in [
            [0usize, 0],
            [leaf0_off, leaf1_off],
            [leaf0_bytes.len(), leaf1_bytes.len()],
            [2, 1],
            [0, 0],
            [0, 0],
        ] {
            for v in list {
                encode_varint(v as u64, &mut root_node);
            }
        }
        let root_bytes = encode_outer(&BTREE_NODE_MAGIC, &root_node);
        let root_off = nodes_file.len();
        nodes_file.extend_from_slice(&root_bytes);

        let mut manifest = Vec::new();
        manifest.extend_from_slice(&[0u8; 16]);
        manifest.push(0);
        encode_varint(100, &mut manifest);
        encode_varint(65536, &mut manifest);
        encode_varint(4, &mut manifest);
        manifest.push(1);
        manifest.extend_from_slice(&[0u8; 4]);
        encode_names(&["d/nodes"], Some(&[0]), &mut manifest);
        encode_varint(1, &mut manifest);
        encode_varint(1, &mut manifest);
        encode_varint(1, &mut manifest);
        for v in [0usize, root_off, root_bytes.len(), 3, 0, 0] {
            encode_varint(v as u64, &mut manifest);
        }
        manifest.extend_from_slice(&[0u8; 8]);
        let manifest_bytes = encode_outer(&MANIFEST_MAGIC, &manifest);

        let mem: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let store = Store::ObjectStore(Arc::new(CheckpointStore::from_object_store(mem)));
        store
            .put(
                &ObjectPath::from("ckpt/orbax-ckpt/manifest.ocdbt"),
                Bytes::from(manifest_bytes),
                "manifest",
            )
            .await
            .unwrap();
        store
            .put(
                &ObjectPath::from("ckpt/orbax-ckpt/d/nodes"),
                Bytes::from(nodes_file),
                "nodes",
            )
            .await
            .unwrap();

        let reader = StoreRangeReader::new(store, "ckpt/orbax-ckpt");

        let counting_all = CountingReader::new(reader.clone());
        let all = load_shard_sources_async(&counting_all, "").await.unwrap();
        assert_eq!(all.len(), 3);
        assert_eq!(counting_all.read_all_calls.load(Ordering::SeqCst), 1);
        assert_eq!(counting_all.read_range_calls.load(Ordering::SeqCst), 3);

        let counting_b = CountingReader::new(reader.clone());
        let b_only = load_shard_sources_async(&counting_b, "b.").await.unwrap();
        assert_eq!(b_only.len(), 1);
        assert_eq!(b_only[0].name, "b.0/c/0");
        assert_eq!(b_only[0].value, OcdbtValue::Inline(b"inlineB".to_vec()));
        assert_eq!(counting_b.read_range_calls.load(Ordering::SeqCst), 2);

        let counting_z = CountingReader::new(reader);
        let z_only = load_shard_sources_async(&counting_z, "z.").await.unwrap();
        assert!(z_only.is_empty());
        assert_eq!(counting_z.read_range_calls.load(Ordering::SeqCst), 1);
    }
}
