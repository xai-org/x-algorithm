// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 X.AI Corp.
use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::path::Path;
use std::sync::atomic::{AtomicU16, AtomicU64, Ordering, fence};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use half::f16;
use memmap2::{MmapMut, MmapOptions};

use crate::snowflake;

pub struct EmbeddingCache {
    inner: RwLock<Inner>,
    ttl: Duration,
}

struct Slot {
    post_id: u64,
    embedding: Arc<Vec<f16>>,
}

struct Inner {
    slots: Vec<Option<Slot>>,
    index: BTreeMap<u64, usize>,
    head: usize,
    tail: usize,
    capacity: usize,
}

impl EmbeddingCache {
    pub fn new(capacity: usize, ttl: Duration) -> Self {
        let mut slots = Vec::with_capacity(capacity);
        slots.resize_with(capacity, || None);
        Self {
            inner: RwLock::new(Inner {
                slots,
                index: BTreeMap::new(),
                head: 0,
                tail: 0,
                capacity,
            }),
            ttl,
        }
    }

    pub fn insert(&self, post_id: u64, embedding: Arc<Vec<f16>>) {
        let mut inner = self.inner.write().unwrap();
        Self::insert_inner(&mut inner, post_id, embedding);
    }

    pub fn bulk_insert(&self, records: impl Iterator<Item = (u64, Arc<Vec<f16>>)>) {
        let mut inner = self.inner.write().unwrap();
        for (post_id, embedding) in records {
            Self::insert_inner(&mut inner, post_id, embedding);
        }
        while !inner.index.is_empty() {
            if let Some(slot) = &inner.slots[inner.tail]
                && snowflake::snowflake_age(slot.post_id).is_some_and(|age| age > self.ttl)
            {
                let tail = inner.tail;
                let old = inner.slots[tail].take().unwrap();
                inner.index.remove(&old.post_id);
                inner.tail = (inner.tail + 1) % inner.capacity;
                continue;
            }
            break;
        }
    }

    fn insert_inner(inner: &mut Inner, post_id: u64, embedding: Arc<Vec<f16>>) {
        if let Some(&slot_idx) = inner.index.get(&post_id) {
            inner.slots[slot_idx] = Some(Slot { post_id, embedding });
            return;
        }

        if inner.index.len() >= inner.capacity {
            if let Some(old) = inner.slots[inner.tail].take() {
                inner.index.remove(&old.post_id);
            }
            inner.tail = (inner.tail + 1) % inner.capacity;
        }

        let slot_idx = inner.head;
        inner.slots[slot_idx] = Some(Slot { post_id, embedding });
        inner.index.insert(post_id, slot_idx);
        inner.head = (inner.head + 1) % inner.capacity;
    }

    pub fn get(&self, post_id: u64) -> Option<Arc<Vec<f16>>> {
        if snowflake::snowflake_age(post_id).is_some_and(|age| age > self.ttl) {
            return None;
        }
        let inner = self.inner.read().unwrap();
        let &slot_idx = inner.index.get(&post_id)?;
        inner.slots[slot_idx]
            .as_ref()
            .map(|s| Arc::clone(&s.embedding))
    }

    pub fn copy_to(&self, post_id: u64, dst: &mut [f16]) -> bool {
        if snowflake::snowflake_age(post_id).is_some_and(|age| age > self.ttl) {
            return false;
        }
        let inner = self.inner.read().unwrap();
        if let Some(&slot_idx) = inner.index.get(&post_id)
            && let Some(slot) = &inner.slots[slot_idx]
        {
            assert_eq!(
                dst.len(),
                slot.embedding.len(),
                "dst length must match embedding dim"
            );
            dst.copy_from_slice(&slot.embedding);
            return true;
        }
        false
    }

    pub fn len(&self) -> usize {
        self.inner.read().unwrap().index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn drain_all(&self) -> Vec<(u64, Vec<f16>)> {
        let mut inner = self.inner.write().unwrap();
        let indices: Vec<(u64, usize)> = inner.index.iter().map(|(&k, &v)| (k, v)).collect();
        let mut out = Vec::with_capacity(indices.len());
        for (post_id, slot_idx) in indices {
            if let Some(slot) = inner.slots[slot_idx].take() {
                out.push((
                    post_id,
                    Arc::try_unwrap(slot.embedding).unwrap_or_else(|arc| (*arc).clone()),
                ));
            }
        }
        inner.index.clear();
        inner.head = 0;
        inner.tail = 0;
        out
    }
}

const HEADER_SIZE: usize = 64;

const SLOT_HEADER_SIZE: usize = 16;

const MAX_SEQLOCK_RETRIES: usize = 64;

const LMDB_META_KEY_EMB_DIM: u64 = 0;

pub struct LmdbEmbeddingCache {
    env: heed::Env,
    db: heed::Database<
        heed::types::U64<heed::byteorder::NativeEndian>,
        heed::types::U64<heed::byteorder::NativeEndian>,
    >,
    mmap: MmapMut,
    capacity: usize,
    emb_dim: usize,
    slot_size: usize,
    ttl: std::time::Duration,
}

unsafe impl Send for EmbeddingCache {}
unsafe impl Sync for EmbeddingCache {}

#[repr(C)]
struct Header {
    count: AtomicU64,
    head: AtomicU64,
    tail: AtomicU64,
}

impl LmdbEmbeddingCache {
    pub fn create(
        lmdb_path: &Path,
        data_path: &Path,
        capacity: usize,
        emb_dim: usize,
        ttl: std::time::Duration,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(capacity > 0 && emb_dim > 0);

        std::fs::create_dir_all(lmdb_path)?;
        let index_map_size = (capacity * 1024).max(64 * 1024 * 1024);
        const PAGE_ALIGN: usize = 65536;
        let index_map_size = index_map_size.div_ceil(PAGE_ALIGN) * PAGE_ALIGN;

        let env = unsafe {
            heed::EnvOpenOptions::new()
                .map_size(index_map_size)
                .max_readers(1024)
                .open(lmdb_path)?
        };
        let mut wtxn = env.write_txn()?;
        let db = env.create_database(&mut wtxn, None)?;
        db.put(&mut wtxn, &LMDB_META_KEY_EMB_DIM, &(emb_dim as u64))?;
        wtxn.commit()?;

        let slot_size = Self::slot_size_for(emb_dim);
        let total_size = HEADER_SIZE + capacity * slot_size;

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(data_path)?;
        file.set_len(total_size as u64)?;
        let mmap = unsafe { MmapOptions::new().len(total_size).map_mut(&file)? };

        #[cfg(target_os = "linux")]
        {
            use std::ffi::c_void;
            unsafe extern "C" {
                fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
            }
            const MADV_POPULATE_WRITE: i32 = 23;
            let ret = unsafe {
                madvise(
                    mmap.as_ptr() as *mut c_void,
                    mmap.len(),
                    MADV_POPULATE_WRITE,
                )
            };
            if ret != 0 {
                log::warn!("madvise(POPULATE_WRITE) failed, falling back to manual pre-fault");
                let ptr = mmap.as_ptr() as *mut u8;
                for offset in (0..mmap.len()).step_by(4096) {
                    unsafe { std::ptr::write_volatile(ptr.add(offset), 0) };
                }
            }
        }

        log::info!(
            "EmbeddingCache: created lmdb={} data={} (capacity={}, emb_dim={}, \
             index={:.2} GB, data={:.2} GB)",
            lmdb_path.display(),
            data_path.display(),
            capacity,
            emb_dim,
            index_map_size as f64 / 1e9,
            total_size as f64 / 1e9,
        );

        Ok(Self {
            env,
            db,
            mmap,
            capacity,
            emb_dim,
            slot_size,
            ttl,
        })
    }

    pub fn open(
        lmdb_path: &Path,
        data_path: &Path,
        ttl: std::time::Duration,
    ) -> anyhow::Result<Self> {
        let data_mdb = lmdb_path.join("data.mdb");
        let map_size = std::fs::metadata(&data_mdb)
            .map(|m| m.len() as usize)
            .unwrap_or(0)
            .max(1024 * 1024);

        let env = unsafe {
            heed::EnvOpenOptions::new()
                .map_size(map_size)
                .max_readers(1024)
                .open(lmdb_path)?
        };
        let rtxn = env.read_txn()?;
        let db = env.open_database(&rtxn, None)?.ok_or_else(|| {
            anyhow::anyhow!("EmbeddingCache: no database in {}", lmdb_path.display())
        })?;
        let emb_dim = db
            .get(&rtxn, &LMDB_META_KEY_EMB_DIM)?
            .ok_or_else(|| anyhow::anyhow!("EmbeddingCache: missing emb_dim metadata"))?
            as usize;
        rtxn.commit()?;

        let file = OpenOptions::new().read(true).write(true).open(data_path)?;
        let mmap = unsafe { MmapMut::map_mut(&file)? };
        let slot_size = Self::slot_size_for(emb_dim);
        let capacity = (mmap.len() - HEADER_SIZE) / slot_size;

        log::info!(
            "EmbeddingCache: opened lmdb={} data={} (capacity={}, emb_dim={})",
            lmdb_path.display(),
            data_path.display(),
            capacity,
            emb_dim,
        );

        Ok(Self {
            env,
            db,
            mmap,
            capacity,
            emb_dim,
            slot_size,
            ttl,
        })
    }

    pub fn insert_many(&self, records: Vec<(u64, Vec<f16>)>) {
        let mut wtxn = match self.env.write_txn() {
            Ok(t) => t,
            Err(e) => {
                eprintln!("LmdbEmbeddingCache::insert_many: write txn failed: {}", e);
                log::error!("LmdbEmbeddingCache::insert_many: write txn failed: {}", e);
                return;
            }
        };

        let header = self.header();
        let mut head = header.head.load(Ordering::Relaxed) as usize;
        let mut tail = header.tail.load(Ordering::Relaxed) as usize;
        let mut count = header.count.load(Ordering::Relaxed) as usize;

        for (post_id, embedding) in records {
            if post_id == 0 || embedding.len() != self.emb_dim {
                continue;
            }

            if let Ok(Some(existing_idx)) = self.db.get(&wtxn, &post_id) {
                self.write_slot(existing_idx as usize, post_id, &embedding);
                continue;
            }

            let slot_idx;
            if count >= self.capacity {
                slot_idx = tail;
                let victim = self.read_slot_post_id(tail, Ordering::Relaxed);
                if victim != 0 {
                    let _ = self.db.delete(&mut wtxn, &victim);
                }
                tail = (tail + 1) % self.capacity;
                head = (head + 1) % self.capacity;
            } else {
                slot_idx = head;
                head = (head + 1) % self.capacity;
                count += 1;
            }

            self.write_slot(slot_idx, post_id, &embedding);

            if let Err(e) = self.db.put(&mut wtxn, &post_id, &(slot_idx as u64)) {
                eprintln!("LmdbEmbeddingCache: put failed: {}", e);
                log::error!("LmdbEmbeddingCache: put failed: {}", e);
                return;
            }
        }

        while count > 0 {
            let pid = self.read_slot_post_id(tail, Ordering::Relaxed);
            if pid == 0 {
                break;
            }
            match snowflake::snowflake_age(pid) {
                Some(age) if age > self.ttl => {
                    self.clear_slot(tail);
                    let _ = self.db.delete(&mut wtxn, &pid);
                    tail = (tail + 1) % self.capacity;
                    count -= 1;
                }
                _ => break,
            }
        }

        if let Err(e) = wtxn.commit() {
            eprintln!("LmdbEmbeddingCache::insert_many: commit failed: {}", e);
            log::error!("LmdbEmbeddingCache::insert_many: commit failed: {}", e);
            return;
        }

        header.head.store(head as u64, Ordering::Release);
        header.tail.store(tail as u64, Ordering::Release);
        header.count.store(count as u64, Ordering::Release);
    }

    pub fn copy_to(&self, post_id: u64, dst: &mut [f16]) -> bool {
        if post_id == 0 {
            return false;
        }
        if snowflake::snowflake_age(post_id).is_some_and(|age| age > self.ttl) {
            return false;
        }
        let rtxn = match self.env.read_txn() {
            Ok(t) => t,
            Err(e) => {
                log::error!("LmdbEmbeddingCache::copy_to: read_txn failed: {}", e);
                return false;
            }
        };
        match self.db.get(&rtxn, &post_id) {
            Ok(Some(slot_idx)) => self.try_read_slot(slot_idx as usize, post_id, dst),
            _ => false,
        }
    }

    pub fn copy_batch(&self, post_ids: &[u64], emb_dim: usize, out: &mut [f16]) -> usize {
        let rtxn = match self.env.read_txn() {
            Ok(t) => t,
            Err(e) => {
                log::error!("LmdbEmbeddingCache::copy_batch: read_txn failed: {}", e);
                return post_ids.len();
            }
        };
        let mut missing = 0usize;
        for (idx, &post_id) in post_ids.iter().enumerate() {
            if post_id == 0 || snowflake::snowflake_age(post_id).is_some_and(|age| age > self.ttl) {
                missing += 1;
                continue;
            }
            let dst = &mut out[idx * emb_dim..(idx + 1) * emb_dim];
            match self.db.get(&rtxn, &post_id) {
                Ok(Some(slot_idx)) => {
                    if !self.try_read_slot(slot_idx as usize, post_id, dst) {
                        missing += 1;
                    }
                }
                _ => missing += 1,
            }
        }
        missing
    }

    pub fn len(&self) -> usize {
        self.header().count.load(Ordering::Relaxed) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn emb_dim(&self) -> usize {
        self.emb_dim
    }

    pub fn flush(&self) -> anyhow::Result<()> {
        self.mmap.flush()?;
        self.env.force_sync()?;
        Ok(())
    }

    fn slot_size_for(emb_dim: usize) -> usize {
        (SLOT_HEADER_SIZE + emb_dim * std::mem::size_of::<f16>()).next_multiple_of(8)
    }

    fn header(&self) -> &Header {
        unsafe { &*(self.mmap.as_ptr() as *const Header) }
    }

    fn slot_offset(&self, idx: usize) -> usize {
        HEADER_SIZE + idx * self.slot_size
    }

    fn read_slot_seq(&self, idx: usize, ordering: Ordering) -> u64 {
        let off = self.slot_offset(idx);
        let atom = unsafe { &*(self.mmap.as_ptr().add(off) as *const AtomicU64) };
        atom.load(ordering)
    }

    fn write_slot_seq(&self, idx: usize, seq: u64, ordering: Ordering) {
        let off = self.slot_offset(idx);
        let atom = unsafe { &*(self.mmap.as_ptr().add(off) as *const AtomicU64) };
        atom.store(seq, ordering);
    }

    fn read_slot_post_id(&self, idx: usize, ordering: Ordering) -> u64 {
        let off = self.slot_offset(idx) + 8;
        let atom = unsafe { &*(self.mmap.as_ptr().add(off) as *const AtomicU64) };
        atom.load(ordering)
    }

    fn write_slot_post_id(&self, idx: usize, post_id: u64, ordering: Ordering) {
        let off = self.slot_offset(idx) + 8;
        let atom = unsafe { &*(self.mmap.as_ptr().add(off) as *const AtomicU64) };
        atom.store(post_id, ordering);
    }

    fn write_slot(&self, idx: usize, post_id: u64, embedding: &[f16]) {
        let seq = self.read_slot_seq(idx, Ordering::Relaxed);
        self.write_slot_seq(idx, seq.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        self.write_slot_post_id(idx, post_id, Ordering::Relaxed);
        self.write_slot_embedding(idx, embedding);
        self.write_slot_seq(idx, seq.wrapping_add(2), Ordering::Release);
    }

    fn clear_slot(&self, idx: usize) {
        let seq = self.read_slot_seq(idx, Ordering::Relaxed);
        self.write_slot_seq(idx, seq.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        self.write_slot_post_id(idx, 0, Ordering::Relaxed);
        self.write_slot_seq(idx, seq.wrapping_add(2), Ordering::Release);
    }

    fn try_read_slot(&self, idx: usize, post_id: u64, dst: &mut [f16]) -> bool {
        let mut touched = false;
        for _ in 0..MAX_SEQLOCK_RETRIES {
            let seq1 = self.read_slot_seq(idx, Ordering::Acquire);
            if (seq1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            if self.read_slot_post_id(idx, Ordering::Relaxed) != post_id {
                if touched {
                    dst[..self.emb_dim].fill(f16::ZERO);
                }
                return false;
            }
            self.read_slot_embedding(idx, dst);
            touched = true;
            fence(Ordering::Acquire);
            if self.read_slot_seq(idx, Ordering::Relaxed) == seq1 {
                return true;
            }
            std::hint::spin_loop();
        }
        if touched {
            dst[..self.emb_dim].fill(f16::ZERO);
        }
        false
    }

    fn write_slot_embedding(&self, idx: usize, embedding: &[f16]) {
        let base = unsafe {
            self.mmap
                .as_ptr()
                .add(self.slot_offset(idx) + SLOT_HEADER_SIZE)
        };
        let (chunks, rem) = embedding.as_chunks::<4>();
        let word_ptr = base as *const AtomicU64;
        for (i, chunk) in chunks.iter().enumerate() {
            let word = (chunk[0].to_bits() as u64)
                | ((chunk[1].to_bits() as u64) << 16)
                | ((chunk[2].to_bits() as u64) << 32)
                | ((chunk[3].to_bits() as u64) << 48);
            unsafe { &*word_ptr.add(i) }.store(word, Ordering::Relaxed);
        }
        let tail_ptr = unsafe { base.add(chunks.len() * 8) as *const AtomicU16 };
        for (i, &val) in rem.iter().enumerate() {
            unsafe { &*tail_ptr.add(i) }.store(val.to_bits(), Ordering::Relaxed);
        }
    }

    fn read_slot_embedding(&self, idx: usize, dst: &mut [f16]) {
        let base = unsafe {
            self.mmap
                .as_ptr()
                .add(self.slot_offset(idx) + SLOT_HEADER_SIZE)
        };
        let (chunks, rem) = dst[..self.emb_dim].as_chunks_mut::<4>();
        let word_ptr = base as *const AtomicU64;
        for (i, chunk) in chunks.iter_mut().enumerate() {
            let word = unsafe { &*word_ptr.add(i) }.load(Ordering::Relaxed);
            chunk[0] = f16::from_bits(word as u16);
            chunk[1] = f16::from_bits((word >> 16) as u16);
            chunk[2] = f16::from_bits((word >> 32) as u16);
            chunk[3] = f16::from_bits((word >> 48) as u16);
        }
        let tail_ptr = unsafe { base.add(chunks.len() * 8) as *const AtomicU16 };
        for (i, out) in rem.iter_mut().enumerate() {
            let bits = unsafe { &*tail_ptr.add(i) }.load(Ordering::Relaxed);
            *out = f16::from_bits(bits);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};
    use tempfile::tempdir;

    const TEST_TTL: Duration = Duration::from_secs(2 * 24 * 3600);

    fn fresh_id(seq: u64) -> u64 {
        const TWEPOCH_MS: u64 = 1288834974657;
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;
        ((now_ms - TWEPOCH_MS) << 22) | (seq & 0x3FFFFF)
    }

    fn aged_id(age: Duration, seq: u64) -> u64 {
        const TWEPOCH_MS: u64 = 1288834974657;
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;
        let ts_ms = now_ms - age.as_millis() as u64;
        ((ts_ms - TWEPOCH_MS) << 22) | (seq & 0x3FFFFF)
    }

    fn emb(seed: u64, dim: usize) -> Vec<f16> {
        (0..dim)
            .map(|i| f16::from_f32((seed.wrapping_add(i as u64) as f32) * 0.001))
            .collect()
    }

    #[test]
    fn basic_insert_get() {
        let dir = tempdir().unwrap();
        let lp = dir.path().join("idx.lmdb");
        let dp = dir.path().join("data.dat");
        let c = LmdbEmbeddingCache::create(&lp, &dp, 1000, 4, TEST_TTL).unwrap();

        let id1 = fresh_id(1);
        let id2 = fresh_id(2);
        c.insert_many(vec![(id1, emb(10, 4)), (id2, emb(20, 4))]);
        assert_eq!(c.len(), 2);

        let mut dst = vec![f16::ZERO; 4];
        assert!(c.copy_to(id1, &mut dst));
        assert_eq!(dst, emb(10, 4));
        assert!(c.copy_to(id2, &mut dst));
        assert_eq!(dst, emb(20, 4));
        assert!(!c.copy_to(fresh_id(99), &mut dst));
    }

    #[test]
    fn update_existing() {
        let dir = tempdir().unwrap();
        let lp = dir.path().join("idx.lmdb");
        let dp = dir.path().join("data.dat");
        let c = LmdbEmbeddingCache::create(&lp, &dp, 1000, 4, TEST_TTL).unwrap();

        let id1 = fresh_id(1);
        c.insert_many(vec![(id1, emb(10, 4))]);
        c.insert_many(vec![(id1, emb(999, 4))]);
        assert_eq!(c.len(), 1);

        let mut dst = vec![f16::ZERO; 4];
        assert!(c.copy_to(id1, &mut dst));
        assert_eq!(dst, emb(999, 4));
    }

    #[test]
    fn fifo_eviction() {
        let dir = tempdir().unwrap();
        let lp = dir.path().join("idx.lmdb");
        let dp = dir.path().join("data.dat");
        let c = LmdbEmbeddingCache::create(&lp, &dp, 3, 4, TEST_TTL).unwrap();

        let ids: Vec<u64> = (1..=4).map(fresh_id).collect();
        c.insert_many(vec![
            (ids[0], emb(10, 4)),
            (ids[1], emb(20, 4)),
            (ids[2], emb(30, 4)),
        ]);
        assert_eq!(c.len(), 3);

        c.insert_many(vec![(ids[3], emb(40, 4))]);
        assert_eq!(c.len(), 3);

        let mut dst = vec![f16::ZERO; 4];
        assert!(!c.copy_to(ids[0], &mut dst));
        assert!(c.copy_to(ids[1], &mut dst));
        assert!(c.copy_to(ids[3], &mut dst));
        assert_eq!(dst, emb(40, 4));
    }

    #[test]
    #[ignore]
    fn persistent_across_open() {
        let dir = tempdir().unwrap();
        let lp = dir.path().join("idx.lmdb");
        let dp = dir.path().join("data.dat");
        let id1 = fresh_id(1);
        {
            let c = LmdbEmbeddingCache::create(&lp, &dp, 1000, 4, TEST_TTL).unwrap();
            c.insert_many(vec![(id1, emb(10, 4))]);
            c.flush().unwrap();
        }
        let c = LmdbEmbeddingCache::open(&lp, &dp, TEST_TTL).unwrap();
        assert_eq!(c.len(), 1);
        let mut dst = vec![f16::ZERO; 4];
        assert!(c.copy_to(id1, &mut dst));
        assert_eq!(dst, emb(10, 4));
    }

    #[test]
    fn copy_batch_basic() {
        let dir = tempdir().unwrap();
        let lp = dir.path().join("idx.lmdb");
        let dp = dir.path().join("data.dat");
        let c = LmdbEmbeddingCache::create(&lp, &dp, 1000, 4, TEST_TTL).unwrap();
        let id1 = fresh_id(1);
        let id2 = fresh_id(2);
        c.insert_many(vec![(id1, emb(10, 4)), (id2, emb(20, 4))]);

        let ids = vec![id1, fresh_id(99), id2];
        let mut out = vec![f16::ZERO; 3 * 4];
        let missing = c.copy_batch(&ids, 4, &mut out);
        assert_eq!(missing, 1);
        assert_eq!(&out[0..4], &emb(10, 4));
        assert_eq!(&out[8..12], &emb(20, 4));
    }

    #[test]
    fn skip_zero_post_id() {
        let dir = tempdir().unwrap();
        let lp = dir.path().join("idx.lmdb");
        let dp = dir.path().join("data.dat");
        let c = LmdbEmbeddingCache::create(&lp, &dp, 1000, 4, TEST_TTL).unwrap();
        c.insert_many(vec![(0, emb(10, 4)), (fresh_id(1), emb(20, 4))]);
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn in_process_bulk_insert_evicts_expired_at_full_capacity() {
        let ttl = Duration::from_secs(60);
        let cache = EmbeddingCache::new(3, ttl);

        let exp1 = aged_id(Duration::from_secs(120), 1);
        let exp2 = aged_id(Duration::from_secs(120), 2);
        let fresh3 = fresh_id(3);

        // Filling to exact capacity leaves head == tail == 0.
        cache.bulk_insert(
            [
                (exp1, Arc::new(emb(1, 4))),
                (exp2, Arc::new(emb(2, 4))),
                (fresh3, Arc::new(emb(3, 4))),
            ]
            .into_iter(),
        );
        assert_eq!(cache.len(), 1);
        assert!(cache.get(fresh3).is_some());

        // Subsequent inserts must keep valid ring-buffer state and FIFO order.
        let fresh4 = fresh_id(4);
        let fresh5 = fresh_id(5);
        cache.bulk_insert(
            [(fresh4, Arc::new(emb(4, 4))), (fresh5, Arc::new(emb(5, 4)))].into_iter(),
        );
        assert_eq!(cache.len(), 3);
        assert!(cache.get(fresh3).is_some());
        assert!(cache.get(fresh4).is_some());
        assert!(cache.get(fresh5).is_some());

        // All-expired full cache must drain cleanly to len == 0.
        let cache_all_expired = EmbeddingCache::new(3, ttl);
        cache_all_expired.bulk_insert(
            [
                (aged_id(Duration::from_secs(120), 10), Arc::new(emb(10, 4))),
                (aged_id(Duration::from_secs(120), 11), Arc::new(emb(11, 4))),
                (aged_id(Duration::from_secs(120), 12), Arc::new(emb(12, 4))),
            ]
            .into_iter(),
        );
        assert_eq!(cache_all_expired.len(), 0);
        assert!(cache_all_expired.is_empty());
    }

    #[test]
    fn lmdb_concurrent_eviction_never_returns_torn_or_wrong_embedding() {
        use std::sync::atomic::{AtomicBool, AtomicUsize};

        let dir = tempdir().unwrap();
        let lp = dir.path().join("idx.lmdb");
        let dp = dir.path().join("data.dat");
        const DIM: usize = 2048;
        const CAP: usize = 2;
        let cache = Arc::new(LmdbEmbeddingCache::create(&lp, &dp, CAP, DIM, TEST_TTL).unwrap());

        let ids: Vec<u64> = (1..=3).map(fresh_id).collect();
        let embs: Vec<Vec<f16>> = ids
            .iter()
            .enumerate()
            .map(|(i, _)| vec![f16::from_bits(((i + 1) as u16) << 8 | 0x5Au16); DIM])
            .collect();

        cache.insert_many(vec![(ids[0], embs[0].clone()), (ids[1], embs[1].clone())]);

        let stop = Arc::new(AtomicBool::new(false));
        let corruptions = Arc::new(AtomicUsize::new(0));
        let hits = Arc::new(AtomicUsize::new(0));

        let mut readers = Vec::new();
        for r in 0..4 {
            let cache = Arc::clone(&cache);
            let ids = ids.clone();
            let stop = Arc::clone(&stop);
            let corruptions = Arc::clone(&corruptions);
            let hits = Arc::clone(&hits);
            readers.push(std::thread::spawn(move || {
                let mut dst = vec![f16::ZERO; DIM];
                let mut batch_out = vec![f16::ZERO; 2 * DIM];
                let mut step = r;
                while !stop.load(Ordering::Relaxed) {
                    let i = step % ids.len();
                    let expected = (((i + 1) as u16) << 8) | 0x5Au16;
                    dst.fill(f16::ZERO);
                    if cache.copy_to(ids[i], &mut dst) {
                        hits.fetch_add(1, Ordering::Relaxed);
                        if dst.iter().any(|v| v.to_bits() != expected) {
                            corruptions.fetch_add(1, Ordering::Relaxed);
                        }
                    } else if dst.iter().any(|v| v.to_bits() != 0) {
                        corruptions.fetch_add(1, Ordering::Relaxed);
                    }

                    let j = (i + 1) % ids.len();
                    let expected_j = (((j + 1) as u16) << 8) | 0x5Au16;
                    batch_out.fill(f16::ZERO);
                    let missing = cache.copy_batch(&[ids[i], ids[j]], DIM, &mut batch_out);
                    let s0 = &batch_out[0..DIM];
                    let s1 = &batch_out[DIM..2 * DIM];
                    let s0_nonzero = s0.iter().any(|v| v.to_bits() != 0);
                    let s1_nonzero = s1.iter().any(|v| v.to_bits() != 0);
                    let populated = usize::from(s0_nonzero) + usize::from(s1_nonzero);
                    if populated + missing != 2 {
                        corruptions.fetch_add(1, Ordering::Relaxed);
                    }
                    if s0_nonzero && s0.iter().any(|v| v.to_bits() != expected) {
                        corruptions.fetch_add(1, Ordering::Relaxed);
                    }
                    if s1_nonzero && s1.iter().any(|v| v.to_bits() != expected_j) {
                        corruptions.fetch_add(1, Ordering::Relaxed);
                    }
                    step = step.wrapping_add(1);
                }
            }));
        }

        for round in 0..4000usize {
            let i = round % ids.len();
            cache.insert_many(vec![(ids[i], embs[i].clone())]);
        }

        stop.store(true, Ordering::Relaxed);
        for handle in readers {
            handle.join().unwrap();
        }

        assert_eq!(
            corruptions.load(Ordering::Relaxed),
            0,
            "observed torn or wrong-post embeddings under concurrent eviction"
        );
        assert!(hits.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn lmdb_concurrent_in_place_update_never_returns_torn_embedding() {
        use std::sync::atomic::{AtomicBool, AtomicUsize};

        let dir = tempdir().unwrap();
        let lp = dir.path().join("idx.lmdb");
        let dp = dir.path().join("data.dat");
        const DIM: usize = 512;
        let cache = Arc::new(LmdbEmbeddingCache::create(&lp, &dp, 4, DIM, TEST_TTL).unwrap());

        let id = fresh_id(7);
        cache.insert_many(vec![(id, vec![f16::from_bits(1); DIM])]);

        let stop = Arc::new(AtomicBool::new(false));
        let torn = Arc::new(AtomicUsize::new(0));
        let hits = Arc::new(AtomicUsize::new(0));

        let mut readers = Vec::new();
        for _ in 0..4 {
            let cache = Arc::clone(&cache);
            let stop = Arc::clone(&stop);
            let torn = Arc::clone(&torn);
            let hits = Arc::clone(&hits);
            readers.push(std::thread::spawn(move || {
                let mut dst = vec![f16::ZERO; DIM];
                while !stop.load(Ordering::Relaxed) {
                    if cache.copy_to(id, &mut dst) {
                        hits.fetch_add(1, Ordering::Relaxed);
                        let first = dst[0].to_bits();
                        if first == 0 || dst.iter().any(|v| v.to_bits() != first) {
                            torn.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }));
        }

        for ver in 1u16..=4000u16 {
            cache.insert_many(vec![(id, vec![f16::from_bits(ver); DIM])]);
        }

        stop.store(true, Ordering::Relaxed);
        for handle in readers {
            handle.join().unwrap();
        }

        assert_eq!(
            torn.load(Ordering::Relaxed),
            0,
            "observed torn embedding during concurrent in-place update"
        );
        assert!(hits.load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn lmdb_odd_embedding_dim_maintains_slot_alignment() {
        let dir = tempdir().unwrap();
        let lp = dir.path().join("idx.lmdb");
        let dp = dir.path().join("data.dat");
        const DIM: usize = 5;
        let c = LmdbEmbeddingCache::create(&lp, &dp, 8, DIM, TEST_TTL).unwrap();

        let id1 = fresh_id(1);
        let id2 = fresh_id(2);
        let id3 = fresh_id(3);
        c.insert_many(vec![
            (id1, emb(10, DIM)),
            (id2, emb(20, DIM)),
            (id3, emb(30, DIM)),
        ]);
        assert_eq!(c.len(), 3);

        let mut dst = vec![f16::ZERO; DIM];
        assert!(c.copy_to(id1, &mut dst));
        assert_eq!(dst, emb(10, DIM));
        assert!(c.copy_to(id2, &mut dst));
        assert_eq!(dst, emb(20, DIM));
        assert!(c.copy_to(id3, &mut dst));
        assert_eq!(dst, emb(30, DIM));
    }
}
