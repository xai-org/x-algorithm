// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 X.AI Corp.
use std::cmp;
use std::sync::Arc;
use std::time::Duration;

use futures::{StreamExt, TryStreamExt, stream};
use log::info;
use rayon::prelude::*;
use simd_adler32::adler32;
use tokio::sync::{Mutex, Semaphore};
use tokio::time::Instant;

use crate::adler32::adler32_combine;
use crate::ocdbt_index::{AsyncRangeReader, OcdbtError, OcdbtValue, load_shard_sources_async};

pub const DEFAULT_MAX_CONCURRENT_READS: usize = 32;

pub const DEFAULT_RANGE_READ_BYTES: usize = 8 * 1024 * 1024;

pub const DEFAULT_COL_BLOCK_SHARDS: usize = 16;

const REASSEMBLY_PARALLELISM: usize = 16;

const ADLER32_PARALLEL_CHUNKS: usize = 16;

#[derive(Debug, Clone)]
pub struct O2EmbLoadConfig {
    pub max_concurrent_reads: usize,
    pub range_read_bytes: usize,
    pub col_block_shards: usize,
    pub rate_limit_bytes_per_sec: Option<u64>,
}

impl Default for O2EmbLoadConfig {
    fn default() -> Self {
        Self {
            max_concurrent_reads: DEFAULT_MAX_CONCURRENT_READS,
            range_read_bytes: DEFAULT_RANGE_READ_BYTES,
            col_block_shards: DEFAULT_COL_BLOCK_SHARDS,
            rate_limit_bytes_per_sec: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct O2EmbLoadResult {
    pub checksum: u32,
    pub bytes: u64,
    pub range_requests: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcdbtFileShard {
    pub name: String,
    pub fname: String,
    pub offset: usize,
    pub size: usize,
}

struct BytePacer {
    bytes_per_sec: u64,
    next_ready: Mutex<Instant>,
}

impl BytePacer {
    fn new(rate_limit_bytes_per_sec: Option<u64>) -> Option<Arc<Self>> {
        let rate = rate_limit_bytes_per_sec.filter(|&r| r > 0)?;
        Some(Arc::new(Self {
            bytes_per_sec: rate,
            next_ready: Mutex::new(Instant::now()),
        }))
    }

    async fn pace(&self, n_bytes: usize) {
        if n_bytes == 0 {
            return;
        }
        let wait_until = {
            let mut next = self.next_ready.lock().await;
            let now = Instant::now();
            let start = (*next).max(now);
            let dur = Duration::from_secs_f64(n_bytes as f64 / self.bytes_per_sec as f64);
            *next = start + dur;
            start
        };
        if wait_until > Instant::now() {
            tokio::time::sleep_until(wait_until).await;
        }
    }
}

fn parallel_adler32_slice(data: &[u8]) -> u32 {
    if data.is_empty() {
        return 1;
    }
    if data.len() < 1 << 20 {
        return adler32(&data);
    }
    let chunk_size = data.len().div_ceil(ADLER32_PARALLEL_CHUNKS).max(1);
    let partials: Vec<(u32, usize)> = data
        .par_chunks(chunk_size)
        .map(|chunk| (adler32(&chunk), chunk.len()))
        .collect();
    let mut acc = 1u32;
    for (sum, len) in partials {
        adler32_combine(&mut acc, sum, len);
    }
    acc
}

fn is_zarr_data_chunk(name: &str) -> bool {
    name.contains("/c/") || name.ends_with("/c")
}

fn shard_sort_key(name: &str) -> Option<(usize, usize)> {
    let mut parts = name.rsplit('/');
    let idx = parts.next()?.parse().ok()?;
    let seg = parts.next()?.parse().ok()?;
    Some((seg, idx))
}

pub async fn load_emb_table_from_ocdbt_async(
    reader: &dyn AsyncRangeReader,
    prefix: &str,
    row_size: usize,
    tensor: &mut [u8],
    config: &O2EmbLoadConfig,
) -> Result<O2EmbLoadResult, OcdbtError> {
    let key = prefix.trim_end_matches('/').trim_end_matches("/c");
    let mut shards = load_shard_sources_async(reader, prefix).await?;
    shards.retain(|s| is_zarr_data_chunk(&s.name));
    if shards.is_empty() {
        return Err(OcdbtError::Transient(format!(
            "o2 emb_table: no shards found for key={key} (prefix={prefix})"
        )));
    }
    shards.sort_by_key(|a| shard_sort_key(&a.name));

    let num_row_segments = shard_sort_key(&shards.last().unwrap().name)
        .map(|(seg, _)| seg + 1)
        .ok_or_else(|| OcdbtError::Permanent(format!("o2 emb_table: bad shard name in {key}")))?;
    if num_row_segments == 0
        || shards.len() < num_row_segments
        || !shards.len().is_multiple_of(num_row_segments)
    {
        return Err(OcdbtError::Transient(format!(
            "o2 emb_table {key}: incomplete shards: listed {} for num_row_segments={num_row_segments}",
            shards.len()
        )));
    }

    let num_col_shards = shards.len() / num_row_segments;
    let name_root = format!("{key}/c");
    let mut file_shards = Vec::with_capacity(shards.len());
    for (i, shard) in shards.iter().enumerate() {
        let row_seg = i / num_col_shards;
        let col_idx = i % num_col_shards;
        let expected = format!("{name_root}/{row_seg}/{col_idx}");
        if shard.name != expected {
            return Err(OcdbtError::Transient(format!(
                "o2 emb_table: unexpected shard {} (expected {expected})",
                shard.name
            )));
        }
        match &shard.value {
            OcdbtValue::File {
                fname,
                offset,
                size,
            } => file_shards.push(OcdbtFileShard {
                name: shard.name.clone(),
                fname: fname.clone(),
                offset: *offset,
                size: *size,
            }),
            OcdbtValue::Inline(_) => {
                return Err(OcdbtError::Permanent(format!(
                    "o2 emb_table: inline chunk not supported for sharded table ({})",
                    shard.name
                )));
            }
        }
    }

    load_tensor_from_range_reader(
        reader,
        &file_shards,
        tensor,
        row_size,
        num_row_segments,
        config,
    )
    .await
}

pub async fn load_tensor_from_range_reader(
    reader: &dyn AsyncRangeReader,
    shard_sources: &[OcdbtFileShard],
    tensor: &mut [u8],
    row_size: usize,
    num_row_segments: usize,
    config: &O2EmbLoadConfig,
) -> Result<O2EmbLoadResult, OcdbtError> {
    let tensor_size = tensor.len();
    if num_row_segments == 0 || !tensor_size.is_multiple_of(num_row_segments) {
        return Err(OcdbtError::Permanent(format!(
            "o2 emb_table: tensor size {tensor_size} must be divisible by num_row_segments {num_row_segments}"
        )));
    }
    let row_segment_size = tensor_size / num_row_segments;
    if row_size == 0 || !row_segment_size.is_multiple_of(row_size) {
        return Err(OcdbtError::Permanent(format!(
            "o2 emb_table: row_segment_size {row_segment_size} must be divisible by row_size {row_size}"
        )));
    }
    if shard_sources.is_empty() || !shard_sources.len().is_multiple_of(num_row_segments) {
        return Err(OcdbtError::Permanent(format!(
            "o2 emb_table: shard count {} must be non-empty and divisible by num_row_segments {num_row_segments}",
            shard_sources.len()
        )));
    }
    let num_col_shards = shard_sources.len() / num_row_segments;
    if !row_size.is_multiple_of(num_col_shards) {
        return Err(OcdbtError::Permanent(format!(
            "o2 emb_table: row_size {row_size} must be divisible by num_col_shards {num_col_shards}"
        )));
    }
    let shard_size = row_segment_size / num_col_shards;
    for shard in shard_sources {
        if shard.size != shard_size {
            return Err(OcdbtError::Permanent(format!(
                "o2 emb_table: bad shard size for {}: wanted {shard_size}, got {}",
                shard.name, shard.size
            )));
        }
    }

    if tensor_size == 0 {
        return Ok(O2EmbLoadResult {
            checksum: 1,
            bytes: 0,
            range_requests: 0,
        });
    }

    let max_concurrent = config.max_concurrent_reads.max(1);
    let range_read_bytes = config.range_read_bytes.max(row_size);
    let pacer = BytePacer::new(config.rate_limit_bytes_per_sec);

    let t0 = std::time::Instant::now();
    let res = if num_col_shards == 1 {
        load_row_sharded(
            reader,
            shard_sources,
            tensor,
            row_segment_size,
            range_read_bytes,
            max_concurrent,
            pacer,
        )
        .await?
    } else {
        let col_block_shards = config.col_block_shards.max(1).min(num_col_shards);
        load_col_sharded(
            reader,
            shard_sources,
            tensor,
            row_size,
            num_row_segments,
            num_col_shards,
            range_read_bytes,
            col_block_shards,
            max_concurrent,
            pacer,
        )
        .await?
    };

    let secs = t0.elapsed().as_secs_f64();
    let gbs = if secs > 0.0 {
        (res.bytes as f64) / secs / 1e9
    } else {
        0.0
    };
    info!(
        "o2 emb_table loaded: bytes={} row_segments={} col_shards={} range_reqs={} \
         adler32={} in {:.2}s ({:.2} GB/s)",
        res.bytes, num_row_segments, num_col_shards, res.range_requests, res.checksum, secs, gbs
    );
    Ok(res)
}

async fn load_row_sharded(
    reader: &dyn AsyncRangeReader,
    shard_sources: &[OcdbtFileShard],
    tensor: &mut [u8],
    row_segment_size: usize,
    chunk_bytes: usize,
    max_concurrent: usize,
    pacer: Option<Arc<BytePacer>>,
) -> Result<O2EmbLoadResult, OcdbtError> {
    let chunk_bytes = chunk_bytes.max(1);
    let mut jobs: Vec<(usize, &str, u64, &mut [u8])> = Vec::new();
    let mut job_idx = 0usize;

    for (seg_idx, seg_slice) in tensor.chunks_exact_mut(row_segment_size).enumerate() {
        let shard = &shard_sources[seg_idx];
        let mut seg_off = 0usize;
        for dst in seg_slice.chunks_mut(chunk_bytes) {
            let len = dst.len();
            let file_off = (shard.offset + seg_off) as u64;
            jobs.push((job_idx, shard.fname.as_str(), file_off, dst));
            job_idx += 1;
            seg_off += len;
        }
    }

    let range_requests = jobs.len();
    let futs: Vec<_> = jobs
        .into_iter()
        .map(|(idx, fname, file_off, dst)| {
            let pacer = pacer.clone();
            async move {
                let len = dst.len();
                if let Some(p) = &pacer {
                    p.pace(len).await;
                }
                let bytes = reader.read_range(fname, file_off, len).await?;
                if bytes.len() != len {
                    return Err(OcdbtError::Transient(format!(
                        "o2 emb_table: short range read from {fname} at {file_off}: expected {len}, got {}",
                        bytes.len()
                    )));
                }
                dst.copy_from_slice(&bytes);
                let sum = adler32(&bytes.as_ref());
                Ok::<(usize, u32, usize), OcdbtError>((idx, sum, len))
            }
        })
        .collect();
    let mut partials: Vec<(usize, u32, usize)> = stream::iter(futs)
        .buffer_unordered(max_concurrent)
        .try_collect()
        .await?;

    partials.sort_unstable_by_key(|&(idx, _, _)| idx);
    let mut checksum = 1u32;
    for (_, sum, len) in partials {
        adler32_combine(&mut checksum, sum, len);
    }

    Ok(O2EmbLoadResult {
        checksum,
        bytes: tensor.len() as u64,
        range_requests,
    })
}

#[allow(clippy::too_many_arguments)]
async fn load_col_sharded(
    reader: &dyn AsyncRangeReader,
    shard_sources: &[OcdbtFileShard],
    tensor: &mut [u8],
    row_size: usize,
    num_row_segments: usize,
    num_col_shards: usize,
    range_read_bytes: usize,
    col_block_shards: usize,
    max_concurrent: usize,
    pacer: Option<Arc<BytePacer>>,
) -> Result<O2EmbLoadResult, OcdbtError> {
    let row_segment_size = tensor.len() / num_row_segments;
    let rows_per_segment = row_segment_size / row_size;
    let col_width = row_size / num_col_shards;
    let strip_rows = cmp::max(1, cmp::min(rows_per_segment, range_read_bytes / col_width));

    let sem = Arc::new(Semaphore::new(max_concurrent));
    let mut global_checksum = 1u32;
    let mut range_requests = 0usize;

    for (seg_idx, seg_slice) in tensor.chunks_exact_mut(row_segment_size).enumerate() {
        let seg_shards = &shard_sources[seg_idx * num_col_shards..(seg_idx + 1) * num_col_shards];
        let mut row_start = 0usize;

        while row_start < rows_per_segment {
            let this_rows = cmp::min(strip_rows, rows_per_segment - row_start);
            let strip_dst =
                &mut seg_slice[row_start * row_size..(row_start + this_rows) * row_size];
            let shard_read_off = row_start * col_width;
            let shard_read_len = this_rows * col_width;

            for col_start in (0..num_col_shards).step_by(col_block_shards) {
                let col_end = cmp::min(col_start + col_block_shards, num_col_shards);
                let block_shards = &seg_shards[col_start..col_end];
                range_requests += block_shards.len();

                let futs = block_shards.iter().map(|shard| {
                    let sem = sem.clone();
                    let pacer = pacer.clone();
                    let file_off = (shard.offset + shard_read_off) as u64;
                    async move {
                        let _permit = sem.acquire().await.map_err(|e| {
                            OcdbtError::Transient(format!("o2 emb_table semaphore: {e}"))
                        })?;
                        if let Some(p) = &pacer {
                            p.pace(shard_read_len).await;
                        }
                        let bytes = reader
                            .read_range(&shard.fname, file_off, shard_read_len)
                            .await?;
                        if bytes.len() != shard_read_len {
                            return Err(OcdbtError::Transient(format!(
                                "o2 emb_table: short range read from {} at {file_off}: expected {shard_read_len}, got {}",
                                shard.fname,
                                bytes.len()
                            )));
                        }
                        Ok::<bytes::Bytes, OcdbtError>(bytes)
                    }
                });
                let col_bufs = futures::future::try_join_all(futs).await?;

                let dst_col_byte_start = col_start * col_width;
                let rows_per_slice = cmp::max(1, this_rows.div_ceil(REASSEMBLY_PARALLELISM));
                let slice_bytes = rows_per_slice * row_size;

                strip_dst.par_chunks_mut(slice_bytes).enumerate().for_each(
                    |(slice_idx, out_slice)| {
                        let local_row_base = slice_idx * rows_per_slice;
                        let n_rows = out_slice.len() / row_size;
                        for r in 0..n_rows {
                            let src_row_off = (local_row_base + r) * col_width;
                            let dst_row_off = r * row_size + dst_col_byte_start;
                            for (c_idx, col_buf) in col_bufs.iter().enumerate() {
                                let dst_off = dst_row_off + c_idx * col_width;
                                out_slice[dst_off..dst_off + col_width].copy_from_slice(
                                    &col_buf[src_row_off..src_row_off + col_width],
                                );
                            }
                        }
                    },
                );
            }

            let strip_sum = parallel_adler32_slice(strip_dst);
            adler32_combine(&mut global_checksum, strip_sum, strip_dst.len());
            row_start += this_rows;
        }
    }

    Ok(O2EmbLoadResult {
        checksum: global_checksum,
        bytes: tensor.len() as u64,
        range_requests,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint_store::{CheckpointStore, Store};
    use crate::ocdbt_index::{LocalFileRangeReader, StoreRangeReader};
    use bytes::Bytes;
    use object_store::ObjectStore;
    use object_store::memory::InMemory;
    use object_store::path::Path as ObjectPath;

    async fn build_sharded_table_in_store(
        num_rows: usize,
        row_size: usize,
        num_row_segments: usize,
        num_col_shards: usize,
    ) -> (Vec<u8>, StoreRangeReader, Vec<OcdbtFileShard>) {
        let total_bytes = num_rows * row_size;
        let expected: Vec<u8> = (0..total_bytes)
            .map(|i| ((i * 31 + 17) % 251) as u8)
            .collect();

        let rows_per_seg = num_rows / num_row_segments;
        let col_width = row_size / num_col_shards;

        let mut packed = [vec![0xAAu8; 37], vec![0xBBu8; 113]];
        let mut shards = Vec::with_capacity(num_row_segments * num_col_shards);

        for seg in 0..num_row_segments {
            for col in 0..num_col_shards {
                let file_idx = (seg + col) % packed.len();
                let offset = packed[file_idx].len();
                let mut shard_bytes = Vec::with_capacity(rows_per_seg * col_width);
                for local_r in 0..rows_per_seg {
                    let global_r = seg * rows_per_seg + local_r;
                    let src_off = global_r * row_size + col * col_width;
                    shard_bytes.extend_from_slice(&expected[src_off..src_off + col_width]);
                }
                let size = shard_bytes.len();
                packed[file_idx].extend_from_slice(&shard_bytes);
                packed[file_idx].extend_from_slice(&[0xCCu8; 20]);

                shards.push(OcdbtFileShard {
                    name: format!("emb_table/c/{seg}/{col}"),
                    fname: format!("ocdbt.process_{file_idx}/d/data_{file_idx}"),
                    offset,
                    size,
                });
            }
        }

        let mem: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let store = Store::ObjectStore(Arc::new(CheckpointStore::from_object_store(mem)));
        for (i, bytes) in packed.into_iter().enumerate() {
            let path = ObjectPath::from(format!("run/orbax-ckpt/ocdbt.process_{i}/d/data_{i}"));
            store.put(&path, Bytes::from(bytes), "data").await.unwrap();
        }
        let reader = StoreRangeReader::new(store, "run/orbax-ckpt");
        (expected, reader, shards)
    }

    #[tokio::test]
    async fn column_sharded_transpose_and_checksum_match_for_multiple_geometries() {
        for (num_rows, row_size, num_col_shards, range_read_bytes, col_block) in [
            (128, 64, 1, 1024, 1),
            (130, 64, 4, 256, 2),
            (513, 256, 16, 1024, 5),
            (257, 512, 32, 768, 7),
        ] {
            let (expected, reader, shards) =
                build_sharded_table_in_store(num_rows, row_size, 1, num_col_shards).await;
            let mut dest = vec![0xFFu8; expected.len()];
            let cfg = O2EmbLoadConfig {
                max_concurrent_reads: 8,
                range_read_bytes,
                col_block_shards: col_block,
                rate_limit_bytes_per_sec: None,
            };

            let res = load_tensor_from_range_reader(&reader, &shards, &mut dest, row_size, 1, &cfg)
                .await
                .unwrap();

            assert_eq!(
                dest, expected,
                "mismatch for rows={num_rows} row_size={row_size} cols={num_col_shards}"
            );
            assert_eq!(res.bytes, expected.len() as u64);
            assert_eq!(res.checksum, adler32(&expected.as_slice()));
            assert!(res.range_requests >= num_col_shards);
        }
    }

    #[tokio::test]
    async fn row_sharded_use_row_emb_streams_directly_with_exact_checksum() {
        let (expected, reader, shards) = build_sharded_table_in_store(400, 128, 8, 1).await;
        let mut dest = vec![0xEEu8; expected.len()];
        let cfg = O2EmbLoadConfig {
            max_concurrent_reads: 4,
            range_read_bytes: 2048,
            col_block_shards: 1,
            rate_limit_bytes_per_sec: None,
        };

        let res = load_tensor_from_range_reader(&reader, &shards, &mut dest, 128, 8, &cfg)
            .await
            .unwrap();

        assert_eq!(dest, expected);
        assert_eq!(res.bytes, expected.len() as u64);
        assert_eq!(res.checksum, adler32(&expected.as_slice()));
        assert_eq!(res.range_requests, 32);
    }

    #[tokio::test]
    async fn mixed_2d_sharded_table_loads_and_checksums_correctly() {
        let (expected, reader, shards) = build_sharded_table_in_store(300, 256, 3, 8).await;
        let mut dest = vec![0u8; expected.len()];
        let cfg = O2EmbLoadConfig {
            max_concurrent_reads: 6,
            range_read_bytes: 1024,
            col_block_shards: 3,
            rate_limit_bytes_per_sec: None,
        };

        let res = load_tensor_from_range_reader(&reader, &shards, &mut dest, 256, 3, &cfg)
            .await
            .unwrap();

        assert_eq!(dest, expected);
        assert_eq!(res.checksum, adler32(&expected.as_slice()));
    }

    #[tokio::test]
    async fn rejects_bad_geometry_and_shard_size_mismatch() {
        let (expected, reader, mut shards) = build_sharded_table_in_store(64, 32, 2, 4).await;
        let mut dest = vec![0u8; expected.len()];
        let cfg = O2EmbLoadConfig::default();

        assert!(
            load_tensor_from_range_reader(&reader, &shards, &mut dest, 32, 0, &cfg)
                .await
                .is_err()
        );
        assert!(
            load_tensor_from_range_reader(&reader, &shards, &mut dest, 30, 2, &cfg)
                .await
                .is_err()
        );
        shards[0].size += 1;
        assert!(
            load_tensor_from_range_reader(&reader, &shards, &mut dest, 32, 2, &cfg)
                .await
                .is_err()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn rate_limiter_paces_range_reads() {
        let (expected, reader, shards) = build_sharded_table_in_store(100, 64, 4, 1).await;
        let mut dest = vec![0u8; expected.len()];
        let cfg = O2EmbLoadConfig {
            max_concurrent_reads: 4,
            range_read_bytes: 1600,
            col_block_shards: 1,
            rate_limit_bytes_per_sec: Some(1600),
        };
        let t0 = Instant::now();
        let res = load_tensor_from_range_reader(&reader, &shards, &mut dest, 64, 4, &cfg)
            .await
            .unwrap();
        let elapsed = t0.elapsed();
        assert_eq!(dest, expected);
        assert_eq!(res.checksum, adler32(&expected.as_slice()));
        assert!(
            elapsed >= Duration::from_secs(3),
            "expected paced duration >= 3s, got {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn local_file_range_reader_end_to_end_matches_store_reader() {
        let tmp = tempfile::tempdir().unwrap();
        let (expected, store_reader, shards) = build_sharded_table_in_store(96, 64, 1, 4).await;

        for fname in ["ocdbt.process_0/d/data_0", "ocdbt.process_1/d/data_1"] {
            let data = store_reader.read_all(fname).await.unwrap();
            let dst = tmp.path().join(fname);
            std::fs::create_dir_all(dst.parent().unwrap()).unwrap();
            std::fs::write(&dst, &data).unwrap();
        }

        let local_reader = LocalFileRangeReader::new(tmp.path());
        let mut from_store = vec![0u8; expected.len()];
        let mut from_local = vec![0u8; expected.len()];
        let cfg = O2EmbLoadConfig {
            max_concurrent_reads: 4,
            range_read_bytes: 512,
            col_block_shards: 2,
            rate_limit_bytes_per_sec: None,
        };

        let r1 =
            load_tensor_from_range_reader(&store_reader, &shards, &mut from_store, 64, 1, &cfg)
                .await
                .unwrap();
        let r2 =
            load_tensor_from_range_reader(&local_reader, &shards, &mut from_local, 64, 1, &cfg)
                .await
                .unwrap();

        assert_eq!(from_store, expected);
        assert_eq!(from_local, expected);
        assert_eq!(r1.checksum, r2.checksum);
        assert_eq!(r1.checksum, adler32(&expected.as_slice()));
    }
}
