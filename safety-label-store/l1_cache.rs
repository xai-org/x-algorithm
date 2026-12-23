use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::mem::size_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use anyhow::bail;
use parking_lot::{Mutex, RwLock};
use quanta::{Clock, Instant};
use quick_cache::unsync::Cache as UnsyncCache;
use quick_cache::{Lifecycle, OptionsBuilder, UnitWeighter};
use tracing::{info, warn};

use crate::consistency::CooldownTrigger;
use crate::encoded::{BITSET_WORDS, EncodedLabelMap, EncodedLabels, PresenceQuery};
use crate::metrics::Metrics;

pub(crate) const DEFAULT_LOCAL_TTL_SECS: u64 = 10;
#[cfg(test)]
pub(crate) const DEFAULT_LOCAL_TTL: Duration = Duration::from_secs(DEFAULT_LOCAL_TTL_SECS);
const HAS_EXPIRY_FLAG: u64 = 1 << 63;
const BITSET_OVERFLOW_FLAG: u64 = 1 << 62;
const COOLDOWN_TTL_FLAG: u64 = 1 << 61;
const POST_AGE_TIER_SHIFT: u32 = 57;
const POST_AGE_TIER_BITS: u64 = 0xF;
const POST_AGE_TIER_MASK: u64 = POST_AGE_TIER_BITS << POST_AGE_TIER_SHIFT;
const POST_AGE_TIER_FALLBACK: u8 = 0xF;
const MAX_POST_AGE_TTL_TIERS: usize = POST_AGE_TIER_FALLBACK as usize;
const TIME_MASK: u64 = (1 << POST_AGE_TIER_SHIFT) - 1;
const HEALTHY_TTL_JITTER_DIVISOR: u64 = 6;
const TARGET_ENTRIES_PER_SHARD: usize = 8_192;
const MAX_CACHE_SHARDS: usize = 8_192;
const MIN_ITEMS_PER_SHARD: usize = 32;
const L1_HOT_ALLOCATION: f64 = 0.55;
pub(crate) const DEFAULT_L1_GHOST_ALLOCATION: f64 = 0.17;
const OCCUPANCY_SAMPLE_INTERVAL: u64 = 1_024;

const SNOWFLAKE_EPOCH_MS: u64 = 1_288_834_974_657;
const SNOWFLAKE_TIMESTAMP_SHIFT: u32 = 22;

pub(crate) const DEFAULT_POST_AGE_TTL_TIERS_SPEC: &str =
    "30:15,120:45,600:120,1800:240,3600:300,21600:450";
pub(crate) const DEFAULT_RECENT_INVALIDATION_CAPACITY: usize = 2_000_000;
pub(crate) const DEFAULT_ANTI_REPOISON_WINDOW_SECS: u64 = 10;
pub(crate) const DEFAULT_INVALIDATION_COOLDOWN_WINDOW_SECS: u64 = 150;
pub(crate) const DEFAULT_INVALIDATION_COOLDOWN_TTL_SECS: u64 = 30;
const RECENT_INVALIDATION_TARGET_PER_SHARD: usize = 8_192;
const MAX_RECENT_INVALIDATION_SHARDS: usize = 256;

const _: () = {
    assert!(MAX_CACHE_SHARDS.is_power_of_two());
    assert!(MAX_RECENT_INVALIDATION_SHARDS.is_power_of_two());
    assert!(L1_HOT_ALLOCATION > 0.0 && L1_HOT_ALLOCATION < 1.0);
    assert!(DEFAULT_L1_GHOST_ALLOCATION >= 0.0 && DEFAULT_L1_GHOST_ALLOCATION <= 1.0);
    assert!(OCCUPANCY_SAMPLE_INTERVAL > 0);
    assert!((HAS_EXPIRY_FLAG | BITSET_OVERFLOW_FLAG | COOLDOWN_TTL_FLAG) & POST_AGE_TIER_MASK == 0);
    assert!(
        TIME_MASK
            == !(HAS_EXPIRY_FLAG | BITSET_OVERFLOW_FLAG | COOLDOWN_TTL_FLAG | POST_AGE_TIER_MASK)
    );
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PostAgeTtlTier {
    max_age_ms: u64,
    ttl_ns: u64,
}

#[cfg(test)]
const DEFAULT_REFINED_SAFE_TIERS: &[PostAgeTtlTier] = &[
    PostAgeTtlTier {
        max_age_ms: 30_000,
        ttl_ns: 15 * 1_000_000_000,
    },
    PostAgeTtlTier {
        max_age_ms: 120_000,
        ttl_ns: 45 * 1_000_000_000,
    },
    PostAgeTtlTier {
        max_age_ms: 600_000,
        ttl_ns: 120 * 1_000_000_000,
    },
    PostAgeTtlTier {
        max_age_ms: 1_800_000,
        ttl_ns: 240 * 1_000_000_000,
    },
    PostAgeTtlTier {
        max_age_ms: 3_600_000,
        ttl_ns: 300 * 1_000_000_000,
    },
    PostAgeTtlTier {
        max_age_ms: 21_600_000,
        ttl_ns: 450 * 1_000_000_000,
    },
];

#[cfg(test)]
const _: () = {
    assert!(DEFAULT_REFINED_SAFE_TIERS.len() <= MAX_POST_AGE_TTL_TIERS);
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PostAgeTtlTiers(Arc<[PostAgeTtlTier]>);

impl PostAgeTtlTiers {
    #[cfg(test)]
    pub(crate) fn default_refined_safe() -> Self {
        Self(Arc::from(DEFAULT_REFINED_SAFE_TIERS))
    }

    pub(crate) fn disabled() -> Self {
        Self(Arc::from([]))
    }

    pub(crate) fn parse(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Ok(Self::disabled());
        }
        let mut tiers = Vec::new();
        let mut prev_max_age_secs = 0u64;
        for entry in trimmed.split(',') {
            let entry = entry.trim();
            let Some((age_str, ttl_str)) = entry.split_once(':') else {
                return Err(format!(
                    "invalid post-age TTL tier {entry:?}; expected <max_age_secs>:<ttl_secs>"
                ));
            };
            let max_age_secs: u64 = age_str
                .trim()
                .parse()
                .map_err(|_| format!("invalid max_age_secs in tier {entry:?}"))?;
            let ttl_secs: u64 = ttl_str
                .trim()
                .parse()
                .map_err(|_| format!("invalid ttl_secs in tier {entry:?}"))?;
            if max_age_secs == 0 || ttl_secs == 0 {
                return Err(format!(
                    "tier {entry:?} must have max_age_secs >= 1 and ttl_secs >= 1"
                ));
            }
            if max_age_secs <= prev_max_age_secs {
                return Err(format!(
                    "tier {entry:?} max_age_secs must be strictly greater than previous {prev_max_age_secs}"
                ));
            }
            let max_age_ms = max_age_secs
                .checked_mul(1_000)
                .ok_or_else(|| format!("max_age_secs overflow in tier {entry:?}"))?;
            let ttl_ns = ttl_secs
                .checked_mul(1_000_000_000)
                .ok_or_else(|| format!("ttl_secs overflow in tier {entry:?}"))?;
            prev_max_age_secs = max_age_secs;
            tiers.push(PostAgeTtlTier { max_age_ms, ttl_ns });
            if tiers.len() > MAX_POST_AGE_TTL_TIERS {
                return Err(format!(
                    "at most {MAX_POST_AGE_TTL_TIERS} post-age TTL tiers are supported"
                ));
            }
        }
        Ok(Self(Arc::from(tiers)))
    }

    #[inline]
    fn tier_index_for_age(&self, age_ms: u64) -> u8 {
        for (idx, tier) in self.0.iter().enumerate() {
            if age_ms < tier.max_age_ms {
                return u8::try_from(idx).unwrap_or(POST_AGE_TIER_FALLBACK);
            }
        }
        POST_AGE_TIER_FALLBACK
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HealthyTtl {
    Disabled,
    EvictionOnly,
    Bounded(u64),
}

impl HealthyTtl {
    pub(crate) fn from_invalidation(healthy_ttl: Option<Duration>) -> Self {
        match healthy_ttl {
            Some(ttl) => Self::Bounded(duration_to_ns(ttl)),
            None => Self::EvictionOnly,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct L1InvalidationGuardConfig {
    pub(crate) recent_invalidation_capacity: usize,
    pub(crate) anti_repoison_window: Duration,
    pub(crate) cooldown_window: Duration,
    pub(crate) cooldown_ttl: Duration,
}

impl Default for L1InvalidationGuardConfig {
    fn default() -> Self {
        Self {
            recent_invalidation_capacity: DEFAULT_RECENT_INVALIDATION_CAPACITY,
            anti_repoison_window: Duration::from_secs(DEFAULT_ANTI_REPOISON_WINDOW_SECS),
            cooldown_window: Duration::from_secs(DEFAULT_INVALIDATION_COOLDOWN_WINDOW_SECS),
            cooldown_ttl: Duration::from_secs(DEFAULT_INVALIDATION_COOLDOWN_TTL_SECS),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct L1CacheConfig {
    pub(crate) capacity: Option<usize>,
    pub(crate) ghost_allocation: f64,
    pub(crate) local_ttl: Duration,
    pub(crate) healthy_ttl: HealthyTtl,
    pub(crate) post_age_ttl_tiers: PostAgeTtlTiers,
    pub(crate) invalidation_guard: L1InvalidationGuardConfig,
}

impl L1CacheConfig {
    pub(crate) fn validate(&self) -> anyhow::Result<()> {
        if self.local_ttl.is_zero() {
            bail!("L1_TTL_SECS must be at least 1");
        }
        if !(0.0..=1.0).contains(&self.ghost_allocation) {
            bail!("L1_GHOST_ALLOCATION must be between 0.0 and 1.0");
        }
        if let HealthyTtl::Bounded(healthy_ns) = self.healthy_ttl
            && healthy_ns < duration_to_ns(self.local_ttl)
        {
            bail!(
                "L1_HEALTHY_TTL_SECS must be 0 or >= L1_TTL_SECS when L1 invalidation is enabled"
            );
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn for_test(capacity: Option<usize>) -> Self {
        Self {
            capacity,
            ghost_allocation: DEFAULT_L1_GHOST_ALLOCATION,
            local_ttl: DEFAULT_LOCAL_TTL,
            healthy_ttl: HealthyTtl::Disabled,
            post_age_ttl_tiers: PostAgeTtlTiers::default_refined_safe(),
            invalidation_guard: L1InvalidationGuardConfig {
                recent_invalidation_capacity: capacity
                    .map_or(0, |cap| cap.clamp(64, DEFAULT_RECENT_INVALIDATION_CAPACITY)),
                ..L1InvalidationGuardConfig::default()
            },
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_local_ttl(mut self, local_ttl: Duration) -> Self {
        self.local_ttl = local_ttl;
        self
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_invalidation_ttl(mut self, healthy_ttl: Option<Duration>) -> Self {
        self.healthy_ttl = HealthyTtl::from_invalidation(healthy_ttl);
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SnowflakeAge {
    Unknown,
    Future,
    AgeMs(u64),
}

fn snowflake_age(tweet_id: u64, now_ms: i64) -> SnowflakeAge {
    let Ok(now_ms) = u64::try_from(now_ms) else {
        return SnowflakeAge::Unknown;
    };
    if now_ms < SNOWFLAKE_EPOCH_MS {
        return SnowflakeAge::Unknown;
    }
    let offset_ms = tweet_id >> SNOWFLAKE_TIMESTAMP_SHIFT;
    if offset_ms == 0 {
        return SnowflakeAge::Unknown;
    }
    match offset_ms
        .checked_add(SNOWFLAKE_EPOCH_MS)
        .and_then(|created_ms| now_ms.checked_sub(created_ms))
    {
        Some(age_ms) => SnowflakeAge::AgeMs(age_ms),
        None => SnowflakeAge::Future,
    }
}

#[cfg(test)]
pub(crate) fn tweet_id_for_created_ms(created_ms: i64) -> u64 {
    u64::try_from(created_ms)
        .ok()
        .and_then(|ms| ms.checked_sub(SNOWFLAKE_EPOCH_MS))
        .expect("timestamp must be on or after Snowflake epoch")
        << SNOWFLAKE_TIMESTAMP_SHIFT
}

fn mix_jitter_hash(tweet_id: u64, seed: u64) -> u64 {
    let mut x = (tweet_id ^ seed).wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn jittered_ttl_ns(tweet_id: u64, seed: u64, ttl_ns: u64) -> u64 {
    let span = ttl_ns / HEALTHY_TTL_JITTER_DIVISOR;
    if span == 0 {
        return ttl_ns;
    }
    ttl_ns - (mix_jitter_hash(tweet_id, seed) % span)
}

fn healthy_entry_ttl_ns(
    tweet_id: u64,
    seed: u64,
    timestamp_ns: u64,
    local_ttl_ns: u64,
    target_ttl_ns: u64,
) -> u64 {
    let floor_ns = local_ttl_ns.min(target_ttl_ns);
    if timestamp_ns < target_ttl_ns {
        let spread = target_ttl_ns.saturating_sub(floor_ns);
        if spread == 0 {
            return floor_ns;
        }
        floor_ns + (mix_jitter_hash(tweet_id, seed) % spread)
    } else {
        jittered_ttl_ns(tweet_id, seed, target_ttl_ns).max(floor_ns)
    }
}

fn duration_to_ns(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

#[derive(Clone)]
pub(crate) struct EncodedEntry {
    payload: Option<EncodedLabelMap>,
    stamp: u64,
    label_bits: [u64; BITSET_WORDS],
}

const _: () = {
    assert!(size_of::<EncodedEntry>() == 56);
};

impl EncodedEntry {
    fn new(labels: EncodedLabels, inserted_ns: u64, post_age_tier: u8, cooldown_ttl: bool) -> Self {
        let (payload, label_bits, overflow) = labels.into_parts();
        let tier_bits = (u64::from(post_age_tier) & POST_AGE_TIER_BITS) << POST_AGE_TIER_SHIFT;
        let cooldown_flag = if cooldown_ttl { COOLDOWN_TTL_FLAG } else { 0 };
        let expiry_flag = if payload
            .as_ref()
            .is_some_and(|p| p.min_expires_at_msec().is_some())
        {
            HAS_EXPIRY_FLAG
        } else {
            0
        };
        let overflow_flag = if overflow { BITSET_OVERFLOW_FLAG } else { 0 };
        Self {
            payload,
            stamp: (inserted_ns & TIME_MASK)
                | tier_bits
                | cooldown_flag
                | expiry_flag
                | overflow_flag,
            label_bits,
        }
    }

    pub(crate) fn payload(&self) -> Option<&EncodedLabelMap> {
        self.payload.as_ref()
    }

    pub(crate) fn into_payload(self) -> Option<EncodedLabelMap> {
        self.payload
    }

    pub(crate) fn has_expiry(&self) -> bool {
        self.stamp & HAS_EXPIRY_FLAG != 0
    }

    fn has_overflow(&self) -> bool {
        self.stamp & BITSET_OVERFLOW_FLAG != 0
    }

    fn has_cooldown_ttl(&self) -> bool {
        self.stamp & COOLDOWN_TTL_FLAG != 0
    }

    fn post_age_tier(&self) -> u8 {
        u8::try_from((self.stamp >> POST_AGE_TIER_SHIFT) & POST_AGE_TIER_BITS)
            .unwrap_or(POST_AGE_TIER_FALLBACK)
    }

    pub(crate) fn timestamp_ns(&self) -> u64 {
        self.stamp & TIME_MASK
    }

    #[inline]
    pub(crate) fn try_fast_mask(
        &self,
        query: &PresenceQuery<'_>,
        now_ms: impl FnOnce() -> i64,
    ) -> Option<u64> {
        let Some(encoded) = &self.payload else {
            return Some(0);
        };
        if self.has_expiry() && !encoded.is_all_live(now_ms()) {
            return None;
        }
        if self.has_overflow() && query.has_out_of_range() {
            return None;
        }
        Some(query.match_bitset(&self.label_bits))
    }

    #[inline]
    pub(crate) fn presence_mask(
        &self,
        query: &PresenceQuery<'_>,
        mut now_ms: impl FnMut() -> i64,
    ) -> (u64, usize) {
        if let Some(mask) = self.try_fast_mask(query, &mut now_ms) {
            return (mask, 0);
        }
        let Some(encoded) = &self.payload else {
            return (0, 0);
        };
        let now = if self.has_expiry() { now_ms() } else { 0 };
        encoded.presence_mask(query, now)
    }
}

struct DeferredDrop {
    inline: [Option<EncodedLabelMap>; 2],
    overflow: Vec<EncodedLabelMap>,
}

impl DeferredDrop {
    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.inline.iter().all(Option::is_none) && self.overflow.is_empty()
    }
}

struct DeferredDropLifecycle;

impl Lifecycle<u64, EncodedEntry> for DeferredDropLifecycle {
    type RequestState = DeferredDrop;

    #[inline]
    fn begin_request(&self) -> Self::RequestState {
        DeferredDrop {
            inline: [None, None],
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn on_evict(&self, state: &mut Self::RequestState, _key: u64, val: EncodedEntry) {
        let Some(payload) = val.into_payload() else {
            return;
        };
        for slot in &mut state.inline {
            if slot.is_none() {
                *slot = Some(payload);
                return;
            }
        }
        state.overflow.push(payload);
    }
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Clone, Copy, Default)]
struct U64MixHasher(u64);

impl Hasher for U64MixHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = mix64(self.0 ^ u64::from(byte));
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = mix64(i);
    }
}

#[derive(Clone, Copy, Default)]
struct U64MixBuildHasher;

impl BuildHasher for U64MixBuildHasher {
    type Hasher = U64MixHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        U64MixHasher(0)
    }
}

type ShardCache =
    UnsyncCache<u64, EncodedEntry, UnitWeighter, U64MixBuildHasher, DeferredDropLifecycle>;

#[repr(align(64))]
struct AlignedShard {
    cache: RwLock<ShardCache>,
    len: AtomicUsize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OccupancySnapshot {
    pub(crate) total: usize,
    pub(crate) shard_min: usize,
    pub(crate) shard_max: usize,
}

struct ShardedCache {
    shards: Box<[AlignedShard]>,
    shards_mask: u64,
}

fn shard_layout(capacity: usize) -> (usize, usize) {
    let mut num_shards = capacity
        .div_ceil(TARGET_ENTRIES_PER_SHARD)
        .clamp(1, MAX_CACHE_SHARDS)
        .next_power_of_two();
    let mut per_shard = capacity.div_ceil(num_shards);
    while per_shard < MIN_ITEMS_PER_SHARD && num_shards > 1 {
        num_shards /= 2;
        per_shard = capacity.div_ceil(num_shards);
    }
    (num_shards, per_shard)
}

impl ShardedCache {
    fn new(capacity: usize, ghost_allocation: f64) -> Self {
        let (num_shards, per_shard) = shard_layout(capacity);
        let shards = (0..num_shards)
            .map(|_| {
                #[expect(
                    clippy::expect_used,
                    reason = "both capacity options `build` requires are set, so it cannot fail"
                )]
                let options = OptionsBuilder::new()
                    .estimated_items_capacity(per_shard)
                    .weight_capacity(u64::try_from(per_shard).unwrap_or(u64::MAX))
                    .hot_allocation(L1_HOT_ALLOCATION)
                    .ghost_allocation(ghost_allocation)
                    .build()
                    .expect("capacity options are set");
                let mut shard = UnsyncCache::with_options(
                    options,
                    UnitWeighter,
                    U64MixBuildHasher,
                    DeferredDropLifecycle,
                );
                shard.reserve(per_shard);
                AlignedShard {
                    cache: RwLock::new(shard),
                    len: AtomicUsize::new(0),
                }
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            shards,
            shards_mask: u64::try_from(num_shards - 1).unwrap_or(0),
        }
    }

    #[inline]
    fn shard_index(&self, key: u64) -> usize {
        usize::try_from((mix64(key) >> 32) & self.shards_mask).unwrap_or(0)
    }

    #[inline]
    fn shard(&self, key: u64) -> Option<&AlignedShard> {
        self.shards.get(self.shard_index(key))
    }

    fn occupancy(&self) -> OccupancySnapshot {
        let mut total = 0usize;
        let mut shard_min = usize::MAX;
        let mut shard_max = 0usize;
        for shard in &self.shards {
            let len = shard.len.load(Ordering::Relaxed);
            total = total.saturating_add(len);
            shard_min = shard_min.min(len);
            shard_max = shard_max.max(len);
        }
        if self.shards.is_empty() {
            shard_min = 0;
        }
        OccupancySnapshot {
            total,
            shard_min,
            shard_max,
        }
    }

            #[inline]
    fn peek_then_touch<R>(
        &self,
        key: u64,
        f: impl FnOnce(&EncodedEntry) -> (R, bool),
    ) -> Option<R> {
        let guard = self.shard(key)?.cache.read();
        let entry = guard.peek(&key)?;
        let (out, should_promote) = f(entry);
        if should_promote {
            let _ = guard.get(&key);
        }
        Some(out)
    }

    #[inline]
    fn peek(&self, key: &u64) -> Option<EncodedEntry> {
        self.shard(*key)?.cache.read().peek(key).cloned()
    }

    #[cfg(test)]
    #[inline]
    fn insert(&self, key: u64, value: EncodedEntry) {
        let evicted = self.shard(key).map(|shard| {
            let mut guard = shard.cache.write();
            let evicted = guard.insert_with_lifecycle(key, value);
            shard.len.store(guard.len(), Ordering::Relaxed);
            evicted
        });
        drop(evicted);
    }
}

const INVALIDATION_SENTINEL: u32 = u32::MAX;

struct InvalidationNode {
    key: u64,
    inv_ns: u64,
    prev: u32,
    next: u32,
}

struct RecentInvalidationShard {
    capacity: usize,
    index: HashMap<u64, u32, U64MixBuildHasher>,
    nodes: Vec<InvalidationNode>,
    head: u32,
    tail: u32,
}

impl RecentInvalidationShard {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.min(usize::try_from(INVALIDATION_SENTINEL).unwrap_or(usize::MAX)),
            index: HashMap::with_hasher(U64MixBuildHasher),
            nodes: Vec::new(),
            head: INVALIDATION_SENTINEL,
            tail: INVALIDATION_SENTINEL,
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        debug_assert_eq!(self.index.len(), self.nodes.len());
        self.nodes.len()
    }

    #[inline]
    fn get(&self, key: u64) -> Option<u64> {
        let &idx = self.index.get(&key)?;
        let idx_usize = usize::try_from(idx).ok()?;
        self.nodes.get(idx_usize).map(|node| node.inv_ns)
    }

    fn move_to_tail(&mut self, idx: u32) {
        if idx == self.tail {
            return;
        }
        let Ok(idx_usize) = usize::try_from(idx) else {
            return;
        };
        let Some((prev, next)) = self.nodes.get(idx_usize).map(|node| (node.prev, node.next))
        else {
            return;
        };
        if prev == INVALIDATION_SENTINEL {
            self.head = next;
        } else if let Ok(prev_usize) = usize::try_from(prev)
            && let Some(prev_node) = self.nodes.get_mut(prev_usize)
        {
            prev_node.next = next;
        }
        if next == INVALIDATION_SENTINEL {
            self.tail = prev;
        } else if let Ok(next_usize) = usize::try_from(next)
            && let Some(next_node) = self.nodes.get_mut(next_usize)
        {
            next_node.prev = prev;
        }
        let old_tail = self.tail;
        if old_tail == INVALIDATION_SENTINEL {
            self.head = idx;
        } else if let Ok(tail_usize) = usize::try_from(old_tail)
            && let Some(tail_node) = self.nodes.get_mut(tail_usize)
        {
            tail_node.next = idx;
        }
        if let Some(node) = self.nodes.get_mut(idx_usize) {
            node.prev = old_tail;
            node.next = INVALIDATION_SENTINEL;
        }
        self.tail = idx;
    }

    fn record(&mut self, key: u64, inv_ns: u64) {
        if self.capacity == 0 {
            return;
        }
        if let Some(&idx) = self.index.get(&key) {
            if let Ok(idx_usize) = usize::try_from(idx)
                && let Some(node) = self.nodes.get_mut(idx_usize)
            {
                if node.inv_ns >= inv_ns {
                    return;
                }
                node.inv_ns = inv_ns;
            }
            self.move_to_tail(idx);
            return;
        }
        if self.nodes.len() < self.capacity {
            let Ok(idx) = u32::try_from(self.nodes.len()) else {
                return;
            };
            let old_tail = self.tail;
            self.nodes.push(InvalidationNode {
                key,
                inv_ns,
                prev: old_tail,
                next: INVALIDATION_SENTINEL,
            });
            if old_tail == INVALIDATION_SENTINEL {
                self.head = idx;
            } else if let Ok(tail_usize) = usize::try_from(old_tail)
                && let Some(tail_node) = self.nodes.get_mut(tail_usize)
            {
                tail_node.next = idx;
            }
            self.tail = idx;
            self.index.insert(key, idx);
            return;
        }
        let reuse_idx = self.head;
        let Ok(reuse_usize) = usize::try_from(reuse_idx) else {
            return;
        };
        let Some(node) = self.nodes.get_mut(reuse_usize) else {
            return;
        };
        let old_key = node.key;
        node.key = key;
        node.inv_ns = inv_ns;
        self.index.remove(&old_key);
        self.index.insert(key, reuse_idx);
        self.move_to_tail(reuse_idx);
    }
}

#[repr(align(64))]
struct AlignedInvalidationShard(RwLock<RecentInvalidationShard>);

struct RecentInvalidations {
    shards: Box<[AlignedInvalidationShard]>,
    shards_mask: u64,
}

impl RecentInvalidations {
    fn new(capacity: usize) -> Self {
        if capacity == 0 {
            return Self {
                shards: Box::new([]),
                shards_mask: 0,
            };
        }
        let num_shards = capacity
            .div_ceil(RECENT_INVALIDATION_TARGET_PER_SHARD)
            .clamp(1, MAX_RECENT_INVALIDATION_SHARDS)
            .next_power_of_two();
        let per_shard = capacity.div_ceil(num_shards);
        let shards = (0..num_shards)
            .map(|_| AlignedInvalidationShard(RwLock::new(RecentInvalidationShard::new(per_shard))))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            shards,
            shards_mask: u64::try_from(num_shards - 1).unwrap_or(0),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.shards.is_empty()
    }

    #[inline]
    fn shard_index(&self, key: u64) -> usize {
        usize::try_from((mix64(key) >> 32) & self.shards_mask).unwrap_or(0)
    }

    #[inline]
    fn shard(&self, key: u64) -> Option<&RwLock<RecentInvalidationShard>> {
        if self.shards.is_empty() {
            return None;
        }
        self.shards
            .get(self.shard_index(key))
            .map(|aligned| &aligned.0)
    }

    #[inline]
    fn record(&self, tweet_id: u64, inv_ns: u64) {
        if let Some(shard) = self.shard(tweet_id) {
            shard.write().record(tweet_id, inv_ns);
        }
    }

    #[inline]
    fn get(&self, tweet_id: u64) -> Option<u64> {
        self.shard(tweet_id)?.read().get(tweet_id)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BackfillOutcome {
    Inserted,
    InsertedCooldown,
    SkippedFuture,
    SkippedRepoison,
}

pub(crate) enum L1Lookup<H> {
    Hit(H),
    Expired(EncodedEntry),
    Miss,
}

#[derive(Clone, Copy)]
enum HealthyState {
    Fallback,
    EvictionOnly { since_ns: u64 },
    Bounded { since_ns: u64, max_ttl_ns: u64 },
}

#[derive(Clone, Copy)]
pub(crate) struct TtlWindow<'a> {
    local: &'a LocalCache,
    now_ns: u64,
    healthy: HealthyState,
    consistency_cooldown_ttl_ns: Option<u64>,
}

impl TtlWindow<'_> {
    #[inline]
    fn effective_ttl_ns(&self, tweet_id: u64, entry: &EncodedEntry) -> u64 {
        let mut ttl_ns = self.local.compute_base_ttl_ns(
            tweet_id,
            entry.timestamp_ns(),
            entry.post_age_tier(),
            self.healthy,
        );
        if entry.has_cooldown_ttl() && self.local.cooldown_ttl_ns > 0 {
            ttl_ns = ttl_ns.min(self.local.cooldown_ttl_ns);
        }
        if let Some(cap_ns) = self.consistency_cooldown_ttl_ns {
            ttl_ns = ttl_ns.min(cap_ns);
        }
        ttl_ns
    }

    #[inline]
    pub(crate) fn get_with<H>(
        &self,
        tweet_id: u64,
        on_hit: impl FnOnce(&EncodedEntry, u64) -> H,
    ) -> L1Lookup<H> {
        match self.local.cache.peek_then_touch(tweet_id, |entry| {
            let age_ns = self.now_ns.saturating_sub(entry.timestamp_ns());
            if age_ns < self.effective_ttl_ns(tweet_id, entry) {
                (L1Lookup::Hit(on_hit(entry, age_ns)), true)
            } else {
                (L1Lookup::Expired(entry.clone()), false)
            }
        }) {
            Some(lookup) => lookup,
            None => L1Lookup::Miss,
        }
    }
}

pub(crate) struct LocalCache {
    cache: ShardedCache,
    recorded_batches: AtomicU64,
    local_ttl_ns: u64,
    healthy_ttl: HealthyTtl,
    healthy_since_plus_one: AtomicU64,
    post_age_ttl_tiers: PostAgeTtlTiers,
    jitter_seed: u64,
    recent_invalidations: RecentInvalidations,
    anti_repoison_window_ns: u64,
    cooldown_window_ns: u64,
    cooldown_ttl_ns: u64,
    consistency_cooldown_until_plus_one: AtomicU64,
    consistency_cooldown_ttl_ns: u64,
    consistency_cooldown_lock: Mutex<()>,
    clock: Clock,
    epoch: Instant,
    metrics: Metrics,
}

impl LocalCache {
    pub(crate) fn from_config(
        config: L1CacheConfig,
        consistency_cooldown_ttl: Duration,
        clock: Clock,
        metrics: Metrics,
    ) -> Option<Self> {
        let capacity = config.capacity.filter(|&cap| cap > 0)?;
        info!(
            cache_capacity = capacity,
            l1_ghost_allocation = config.ghost_allocation,
            ttl_secs = config.local_ttl.as_secs(),
            healthy_ttl = ?config.healthy_ttl,
            "Hot-key cache initialized (encoded, single pool, per-entry TTL)"
        );
        let epoch = clock.now();
        let guard = config.invalidation_guard;
        let anti_repoison_window_ns = duration_to_ns(guard.anti_repoison_window);
        let cooldown_window_ns = duration_to_ns(guard.cooldown_window);
        let cooldown_ttl_ns = duration_to_ns(guard.cooldown_ttl);
        let recent_capacity =
            if anti_repoison_window_ns > 0 || (cooldown_window_ns > 0 && cooldown_ttl_ns > 0) {
                guard.recent_invalidation_capacity
            } else {
                0
            };
        let consistency_cooldown_ttl_ns = duration_to_ns(consistency_cooldown_ttl);
        Some(Self {
            cache: ShardedCache::new(capacity, config.ghost_allocation),
            recorded_batches: AtomicU64::new(0),
            local_ttl_ns: duration_to_ns(config.local_ttl),
            healthy_ttl: config.healthy_ttl,
            healthy_since_plus_one: AtomicU64::new(0),
            post_age_ttl_tiers: config.post_age_ttl_tiers,
            jitter_seed: RandomState::new().hash_one(0u64),
            recent_invalidations: RecentInvalidations::new(recent_capacity),
            anti_repoison_window_ns,
            cooldown_window_ns,
            cooldown_ttl_ns,
            consistency_cooldown_until_plus_one: AtomicU64::new(0),
            consistency_cooldown_ttl_ns,
            consistency_cooldown_lock: Mutex::new(()),
            clock,
            epoch,
            metrics,
        })
    }

    pub(crate) fn record_batch_occupancy(&self) {
        if self.metrics.records()
            && self
                .recorded_batches
                .fetch_add(1, Ordering::Relaxed)
                .is_multiple_of(OCCUPANCY_SAMPLE_INTERVAL)
        {
            let snapshot = self.cache.occupancy();
            self.metrics
                .l1_cache_occupancy(snapshot.total, snapshot.shard_min, snapshot.shard_max);
        }
    }

    #[cfg(test)]
    pub(crate) fn occupancy(&self) -> OccupancySnapshot {
        self.cache.occupancy()
    }

    #[inline]
    pub(crate) fn now_ns(&self) -> u64 {
        let nanos = self
            .clock
            .now()
            .saturating_duration_since(self.epoch)
            .as_nanos();
        u64::try_from(nanos).unwrap_or(TIME_MASK) & TIME_MASK
    }

    #[inline]
    fn invalidation_guard_enabled(&self) -> bool {
        !self.recent_invalidations.is_empty()
    }

    #[inline]
    fn healthy_state(&self) -> HealthyState {
        match self.healthy_ttl {
            HealthyTtl::Disabled => HealthyState::Fallback,
            HealthyTtl::EvictionOnly => self
                .healthy_since_plus_one
                .load(Ordering::Acquire)
                .checked_sub(1)
                .map_or(HealthyState::Fallback, |since_ns| {
                    HealthyState::EvictionOnly { since_ns }
                }),
            HealthyTtl::Bounded(healthy_ns) => self
                .healthy_since_plus_one
                .load(Ordering::Acquire)
                .checked_sub(1)
                .map_or(HealthyState::Fallback, |since_ns| HealthyState::Bounded {
                    since_ns,
                    max_ttl_ns: healthy_ns.max(self.local_ttl_ns),
                }),
        }
    }

    #[inline]
    fn compute_base_ttl_ns(
        &self,
        tweet_id: u64,
        timestamp_ns: u64,
        post_age_tier: u8,
        healthy: HealthyState,
    ) -> u64 {
        match healthy {
            HealthyState::EvictionOnly { since_ns } if timestamp_ns >= since_ns => u64::MAX,
            HealthyState::Bounded {
                since_ns,
                max_ttl_ns,
            } if timestamp_ns >= since_ns => {
                let target_ttl_ns = self
                    .post_age_ttl_tiers
                    .0
                    .get(usize::from(post_age_tier))
                    .map_or(max_ttl_ns, |tier| tier.ttl_ns.min(max_ttl_ns));
                healthy_entry_ttl_ns(
                    tweet_id,
                    self.jitter_seed,
                    timestamp_ns,
                    self.local_ttl_ns,
                    target_ttl_ns,
                )
            }
            HealthyState::Fallback
            | HealthyState::EvictionOnly { .. }
            | HealthyState::Bounded { .. } => self.local_ttl_ns,
        }
    }

    pub(crate) fn begin_probe(&self) -> TtlWindow<'_> {
        let now_ns = self.now_ns();
        TtlWindow {
            local: self,
            now_ns,
            healthy: self.healthy_state(),
            consistency_cooldown_ttl_ns: self.active_consistency_cooldown_ttl_ns(now_ns),
        }
    }

    #[inline]
    pub(crate) fn peek_stale(&self, tweet_id: u64) -> Option<EncodedEntry> {
        self.cache.peek(&tweet_id)
    }

    pub(crate) fn set_invalidation_healthy(&self, healthy: bool) {
        if !healthy {
            self.healthy_since_plus_one.store(0, Ordering::Release);
            return;
        }
        if self.healthy_since_plus_one.load(Ordering::Acquire) != 0 {
            return;
        }
        let now_ns = self.now_ns();
        let _ignored = self.healthy_since_plus_one.compare_exchange(
            0,
            now_ns.saturating_add(1),
            Ordering::AcqRel,
            Ordering::Relaxed,
        );
    }

    pub(crate) fn invalidate_keys(&self, tweet_ids: &[u64]) -> usize {
        if tweet_ids.is_empty() {
            return 0;
        }
        let mut evicted = 0usize;
        for &tweet_id in tweet_ids {
            let Some(shard) = self.cache.shard(tweet_id) else {
                continue;
            };
            {
                let read = shard.cache.read();
                if read.peek(&tweet_id).is_none() {
                    if self.invalidation_guard_enabled() {
                        self.recent_invalidations.record(tweet_id, self.now_ns());
                    }
                    continue;
                }
            }
            let removed = {
                let mut guard = shard.cache.write();
                if self.invalidation_guard_enabled() {
                    self.recent_invalidations.record(tweet_id, self.now_ns());
                }
                let removed = guard.remove(&tweet_id);
                shard.len.store(guard.len(), Ordering::Relaxed);
                removed
            };
            if removed.is_some() {
                evicted += 1;
            }
            drop(removed);
        }
        self.metrics.l1_invalidations(tweet_ids.len(), evicted);
        evicted
    }

    fn remove_if_timestamp(
        &self,
        tweet_id: u64,
        expected_timestamp_ns: u64,
    ) -> Option<EncodedEntry> {
        let shard = self.cache.shard(tweet_id)?;
        let mut guard = shard.cache.write();
        let removed = guard
            .remove_if(&tweet_id, |entry| {
                entry.timestamp_ns() == expected_timestamp_ns
            })
            .map(|(_, entry)| entry);
        shard.len.store(guard.len(), Ordering::Relaxed);
        if removed.is_some() && self.invalidation_guard_enabled() {
            self.recent_invalidations.record(tweet_id, self.now_ns());
        }
        removed
    }

    pub(crate) fn heal_if_timestamp(&self, tweet_id: u64, expected_timestamp_ns: u64) -> bool {
        let removed = self.remove_if_timestamp(tweet_id, expected_timestamp_ns);
        let healed = removed.is_some();
        drop(removed);
        if healed {
            self.metrics.l1_consistency_healed();
        }
        healed
    }

    pub(crate) fn activate_consistency_cooldown(
        &self,
        duration: Duration,
        trigger: CooldownTrigger,
    ) -> bool {
        let duration_ns = duration_to_ns(duration);
        let ttl_ns = self.consistency_cooldown_ttl_ns;
        if duration_ns == 0 || ttl_ns == 0 {
            return false;
        }
        let _guard = self.consistency_cooldown_lock.lock();
        let now_ns = self.now_ns();
        let cur = self
            .consistency_cooldown_until_plus_one
            .load(Ordering::Acquire);
        let was_active = cur.checked_sub(1).is_some_and(|until| now_ns < until);
        let new_until_plus_one = now_ns.saturating_add(duration_ns).saturating_add(1);
        let next = if was_active {
            cur.max(new_until_plus_one)
        } else {
            new_until_plus_one
        };
        self.consistency_cooldown_until_plus_one
            .store(next, Ordering::Release);
        if !was_active {
            self.metrics.l1_consistency_cooldown_active(true);
            self.metrics.l1_consistency_cooldown_activation(trigger);
            warn!(
                trigger = <&'static str>::from(trigger),
                cooldown_ttl_secs = ttl_ns / 1_000_000_000,
                cooldown_duration_secs = duration.as_secs(),
                "L1 consistency cooldown activated; capping L1 TTL"
            );
        }
        !was_active
    }

    pub(crate) fn expire_consistency_cooldown_if_elapsed(&self, now_ns: u64) {
        let _ = self.active_consistency_cooldown_ttl_ns(now_ns);
    }

    fn active_consistency_cooldown_ttl_ns(&self, now_ns: u64) -> Option<u64> {
        let cur = self
            .consistency_cooldown_until_plus_one
            .load(Ordering::Acquire);
        let until = cur.checked_sub(1)?;
        if now_ns < until {
            return Some(self.consistency_cooldown_ttl_ns);
        }
        let _guard = self.consistency_cooldown_lock.lock();
        let cur = self
            .consistency_cooldown_until_plus_one
            .load(Ordering::Acquire);
        let until = cur.checked_sub(1)?;
        let now_ns = self.now_ns().max(now_ns);
        if now_ns < until {
            return Some(self.consistency_cooldown_ttl_ns);
        }
        self.consistency_cooldown_until_plus_one
            .store(0, Ordering::Release);
        self.metrics.l1_consistency_cooldown_active(false);
        info!("L1 consistency cooldown expired; restoring normal dynamic L1 TTLs");
        None
    }

    pub(crate) fn insert_backfill(
        &self,
        tweet_id: u64,
        labels: EncodedLabels,
        read_ns: u64,
        now_ms: i64,
    ) -> BackfillOutcome {
        let post_age_tier = match snowflake_age(tweet_id, now_ms) {
            SnowflakeAge::Future => return BackfillOutcome::SkippedFuture,
            SnowflakeAge::Unknown => POST_AGE_TIER_FALLBACK,
            SnowflakeAge::AgeMs(age_ms) => self.post_age_ttl_tiers.tier_index_for_age(age_ms),
        };
        let Some(shard) = self.cache.shard(tweet_id) else {
            return BackfillOutcome::Inserted;
        };
        let (within_cooldown_window, evicted) = {
            let mut guard = shard.cache.write();
            let within_cooldown_window = if self.invalidation_guard_enabled() {
                match self.recent_invalidations.get(tweet_id) {
                    Some(inv_ns)
                        if self.anti_repoison_window_ns > 0
                            && read_ns < inv_ns
                            && self.now_ns().saturating_sub(inv_ns)
                                <= self.anti_repoison_window_ns =>
                    {
                        return BackfillOutcome::SkippedRepoison;
                    }
                    Some(inv_ns)
                        if self.cooldown_window_ns > 0
                            && self.cooldown_ttl_ns > 0
                            && read_ns >= inv_ns
                            && read_ns.saturating_sub(inv_ns) <= self.cooldown_window_ns =>
                    {
                        true
                    }
                    Some(_) | None => false,
                }
            } else {
                false
            };
            let evicted = guard.insert_with_lifecycle(
                tweet_id,
                EncodedEntry::new(labels, read_ns, post_age_tier, within_cooldown_window),
            );
            shard.len.store(guard.len(), Ordering::Relaxed);
            (within_cooldown_window, evicted)
        };
        drop(evicted);
        if within_cooldown_window {
            let base_ttl_ns =
                self.compute_base_ttl_ns(tweet_id, read_ns, post_age_tier, self.healthy_state());
            let effective_ttl_ns = base_ttl_ns.min(
                self.active_consistency_cooldown_ttl_ns(read_ns)
                    .unwrap_or(u64::MAX),
            );
            if self.cooldown_ttl_ns < effective_ttl_ns {
                return BackfillOutcome::InsertedCooldown;
            }
        }
        BackfillOutcome::Inserted
    }

    #[cfg(test)]
    pub(crate) fn seed_live(&self, tweet_id: u64, labels: EncodedLabels) {
        let now_ns = self.now_ns();
        self.cache.insert(
            tweet_id,
            EncodedEntry::new(labels, now_ns, POST_AGE_TIER_FALLBACK, false),
        );
    }

    #[cfg(test)]
    pub(crate) fn entry_timestamp_ns(&self, tweet_id: u64) -> Option<u64> {
        self.cache.peek(&tweet_id).map(|entry| entry.timestamp_ns())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use rustc_hash::FxHashSet;
    use xai_safety_label_store_proto as sls_pb;

    use super::*;

    fn single_label_map(label_id: i32) -> sls_pb::SafetyLabelMap {
        sls_pb::SafetyLabelMap {
            labels: HashMap::from([(label_id, sls_pb::SafetyLabel::default())]),
        }
    }

    #[test]
    fn sharded_cache_and_heal_defer_payload_drop_until_after_shard_write_lock_releases() {
        let labels_a = EncodedLabels::from_proto(&single_label_map(1));
        let payload_a = labels_a.payload().unwrap().clone();
        let labels_b = EncodedLabels::from_proto(&single_label_map(2));
        let payload_b = labels_b.payload().unwrap().clone();
        let labels_c = EncodedLabels::from_proto(&single_label_map(3));

        let cache = ShardedCache::new(1, DEFAULT_L1_GHOST_ALLOCATION);
        let shard = cache.shard(1).unwrap();

        let initial = shard.cache.write().insert_with_lifecycle(
            1,
            EncodedEntry::new(labels_a, 10, POST_AGE_TIER_FALLBACK, false),
        );
        assert!(initial.is_empty());
        assert_eq!(payload_a.strong_count(), 2);

        let replaced = {
            let mut guard = shard.cache.write();
            guard.insert_with_lifecycle(
                1,
                EncodedEntry::new(labels_b, 20, POST_AGE_TIER_FALLBACK, false),
            )
        };
        assert!(shard.cache.try_write().is_some());
        assert_eq!(payload_a.strong_count(), 2);
        drop(replaced);
        assert_eq!(payload_a.strong_count(), 1);
        assert_eq!(payload_b.strong_count(), 2);

        let evicted = {
            let mut guard = shard.cache.write();
            guard.insert_with_lifecycle(
                2,
                EncodedEntry::new(labels_c, 30, POST_AGE_TIER_FALLBACK, false),
            )
        };
        assert!(shard.cache.try_write().is_some());
        assert_eq!(payload_b.strong_count(), 2);
        drop(evicted);
        assert_eq!(payload_b.strong_count(), 1);

        let (clock, mock) = Clock::mock();
        assert!(
            LocalCache::from_config(
                L1CacheConfig::for_test(None),
                Duration::ZERO,
                clock.clone(),
                Metrics::default(),
            )
            .is_none()
        );
        assert!(
            LocalCache::from_config(
                L1CacheConfig::for_test(Some(0)),
                Duration::ZERO,
                clock.clone(),
                Metrics::default(),
            )
            .is_none()
        );
        let (metrics, stats) = Metrics::recording();
        let local = LocalCache::from_config(
            L1CacheConfig::for_test(Some(64)),
            Duration::ZERO,
            clock,
            metrics,
        )
        .unwrap();
        mock.increment(Duration::from_nanos(40));
        let labels_d = EncodedLabels::from_proto(&single_label_map(4));
        let payload_d = labels_d.payload().unwrap().clone();
        local.seed_live(2, labels_d);
        assert_eq!(payload_d.strong_count(), 2);

        assert!(local.remove_if_timestamp(2, 39).is_none());
        assert_eq!(payload_d.strong_count(), 2);
        assert!(local.recent_invalidations.get(2).is_none());

        let healed_entry = local
            .remove_if_timestamp(2, 40)
            .expect("matching timestamp removes entry");
        assert!(local.cache.shard(2).unwrap().cache.try_write().is_some());
        assert_eq!(payload_d.strong_count(), 2);
        drop(healed_entry);
        assert_eq!(payload_d.strong_count(), 1);
        assert_eq!(local.recent_invalidations.get(2), Some(40));

        let labels_e = EncodedLabels::from_proto(&single_label_map(5));
        let payload_e = labels_e.payload().unwrap().clone();
        local.seed_live(3, labels_e);
        assert!(!local.heal_if_timestamp(3, 39));
        assert_eq!(payload_e.strong_count(), 2);
        assert!(local.heal_if_timestamp(3, 40));
        assert_eq!(payload_e.strong_count(), 1);
        assert_eq!(local.recent_invalidations.get(3), Some(40));
        assert_eq!(
            stats.count(
                "vf_label_source_l1_invalidations",
                &[("result", "consistency_healed")]
            ),
            1
        );
    }

    #[test]
    fn deferred_drop_lifecycle_buffers_more_than_two_evictions_outside_lock() {
        let lifecycle = DeferredDropLifecycle;
        let mut state = lifecycle.begin_request();
        let mut retained = Vec::new();
        for i in 1..=5 {
            let labels = EncodedLabels::from_proto(&single_label_map(i));
            retained.push(labels.payload().unwrap().clone());
            lifecycle.on_evict(
                &mut state,
                u64::try_from(i).unwrap(),
                EncodedEntry::new(labels, 10, POST_AGE_TIER_FALLBACK, false),
            );
        }
        assert_eq!(state.overflow.len(), 3);
        for payload in &retained {
            assert_eq!(payload.strong_count(), 2);
        }
        drop(state);
        for payload in &retained {
            assert_eq!(payload.strong_count(), 1);
        }
    }

    #[test]
    fn sharded_cache_retains_cold_entries_beyond_default_hot_allocation() {
        let cache = ShardedCache::new(1_000, DEFAULT_L1_GHOST_ALLOCATION);
        let entry =
            || EncodedEntry::new(EncodedLabels::default(), 10, POST_AGE_TIER_FALLBACK, false);
        for key in 0..1_000 {
            cache.insert(key, entry());
        }
        cache.insert(10_000, entry());
        for key in 20_000..20_200 {
            cache.insert(key, entry());
        }
        assert!(cache.peek(&10_000).is_some());
    }

    #[test]
    fn snowflake_seq_zero_keys_spread_uniformly_across_cache_and_invalidation_shards() {
        assert_eq!(shard_layout(50_000_000), (MAX_CACHE_SHARDS, 6_104));

        let cache = ShardedCache::new(32 * TARGET_ENTRIES_PER_SHARD, DEFAULT_L1_GHOST_ALLOCATION);
        assert_eq!(cache.shards.len(), 32);
        let entry =
            || EncodedEntry::new(EncodedLabels::default(), 10, POST_AGE_TIER_FALLBACK, false);
        for i in 0..8_192u64 {
            let snowflake = (1_000_000 + i) << SNOWFLAKE_TIMESTAMP_SHIFT;
            cache.insert(snowflake, entry());
        }
        let snap = cache.occupancy();
        assert_eq!(snap.total, 8_192);
        assert!(snap.shard_min >= 128, "cache min shard too low: {snap:?}");
        assert!(snap.shard_max <= 384, "cache max shard too high: {snap:?}");

        let recent = RecentInvalidations::new(DEFAULT_RECENT_INVALIDATION_CAPACITY);
        assert_eq!(recent.shards.len(), MAX_RECENT_INVALIDATION_SHARDS);
        let mut recent_counts = vec![0usize; recent.shards.len()];
        for i in 0..16_384u64 {
            let snowflake = (1_000_000 + i) << SNOWFLAKE_TIMESTAMP_SHIFT;
            recent.record(snowflake, i + 1);
            recent_counts[recent.shard_index(snowflake)] += 1;
        }
        let recent_min = *recent_counts.iter().min().unwrap();
        let recent_max = *recent_counts.iter().max().unwrap();
        assert!(recent_min >= 24, "recent min shard too low: {recent_min}");
        assert!(recent_max <= 112, "recent max shard too high: {recent_max}");

        let prod_mask = u64::try_from(MAX_CACHE_SHARDS - 1).unwrap();
        let mut prod_counts = vec![0usize; MAX_CACHE_SHARDS];
        for i in 0..u64::try_from(MAX_CACHE_SHARDS * 32).unwrap() {
            let snowflake = (1_000_000 + i) << SNOWFLAKE_TIMESTAMP_SHIFT;
            let idx = usize::try_from((mix64(snowflake) >> 32) & prod_mask).unwrap();
            prod_counts[idx] += 1;
        }
        let prod_min = *prod_counts.iter().min().unwrap();
        let prod_max = *prod_counts.iter().max().unwrap();
        assert!(prod_min >= 8, "prod 8192-shard min too low: {prod_min}");
        assert!(prod_max <= 72, "prod 8192-shard max too high: {prod_max}");
    }

    #[test]
    fn healthy_ttl_jitter_desynchronizes_pods_and_spreads_startup_expirations() {
        let local_ns = duration_to_ns(Duration::from_secs(10));
        let ttl_ns = duration_to_ns(Duration::from_secs(900));
        let min_steady = ttl_ns - ttl_ns / HEALTHY_TTL_JITTER_DIVISOR;
        let mut distinct = FxHashSet::default();
        let mut differs_across_seeds = 0usize;
        let mut startup_early = 0usize;
        let mut startup_late = 0usize;
        for id in 1_000..1_200 {
            let jittered_a = jittered_ttl_ns(id, 11, ttl_ns);
            let jittered_b = jittered_ttl_ns(id, 29, ttl_ns);
            assert!(jittered_a > min_steady && jittered_a <= ttl_ns);
            distinct.insert(jittered_a);
            if jittered_a != jittered_b {
                differs_across_seeds += 1;
            }
            let startup_ttl = healthy_entry_ttl_ns(id, 11, 0, local_ns, ttl_ns);
            assert!(startup_ttl >= local_ns && startup_ttl < ttl_ns);
            if startup_ttl < ttl_ns / 2 {
                startup_early += 1;
            } else {
                startup_late += 1;
            }
        }
        assert!(distinct.len() > 150);
        assert!(differs_across_seeds > 180);
        assert!(startup_early > 50 && startup_late > 50);

        let base_ms = 1_700_000_000_000i64;
        let base_id = tweet_id_for_created_ms(base_ms - 8 * 3_600 * 1_000);
        let ids: Vec<u64> = (0..64).map(|offset| base_id + offset).collect();
        let (clock_a, mock_a) = Clock::mock();
        let (clock_b, mock_b) = Clock::mock();
        let config = L1CacheConfig::for_test(Some(128))
            .with_local_ttl(Duration::from_secs(10))
            .with_invalidation_ttl(Some(Duration::from_secs(900)));
        let local_a =
            LocalCache::from_config(config.clone(), Duration::ZERO, clock_a, Metrics::default())
                .unwrap();
        let local_b =
            LocalCache::from_config(config, Duration::ZERO, clock_b, Metrics::default()).unwrap();
        assert_ne!(local_a.jitter_seed, local_b.jitter_seed);
        local_a.set_invalidation_healthy(true);
        local_b.set_invalidation_healthy(true);

        let fill = |local: &LocalCache| {
            let read_ns = local.now_ns();
            for &id in &ids {
                assert_eq!(
                    local.insert_backfill(
                        id,
                        EncodedLabels::from_proto(&single_label_map(1)),
                        read_ns,
                        base_ms,
                    ),
                    BackfillOutcome::Inserted
                );
            }
        };
        let expired_subset = |local: &LocalCache| -> Vec<u64> {
            let window = local.begin_probe();
            ids.iter()
                .copied()
                .filter(|&id| matches!(window.get_with(id, |_, _| ()), L1Lookup::Expired(_)))
                .collect()
        };

        fill(&local_a);
        fill(&local_b);
        mock_a.increment(Duration::from_secs(450));
        mock_b.increment(Duration::from_secs(450));
        let expired_a = expired_subset(&local_a);
        let expired_b = expired_subset(&local_b);
        assert!(!expired_a.is_empty() && expired_a.len() < ids.len());
        assert!(!expired_b.is_empty() && expired_b.len() < ids.len());
        assert_ne!(expired_a, expired_b);

        mock_a.increment(Duration::from_secs(600));
        mock_b.increment(Duration::from_secs(600));
        fill(&local_a);
        fill(&local_b);
        mock_a.increment(Duration::from_secs(825));
        mock_b.increment(Duration::from_secs(825));
        let steady_a = expired_subset(&local_a);
        let steady_b = expired_subset(&local_b);
        assert!(!steady_a.is_empty() && steady_a.len() < ids.len());
        assert!(!steady_b.is_empty() && steady_b.len() < ids.len());
        assert_ne!(steady_a, steady_b);
    }

    #[test]
    fn cooldown_never_extends_startup_spread_ttl_or_resurrects_expired_entries() {
        let (clock, mock) = Clock::mock();
        let local = LocalCache::from_config(
            L1CacheConfig::for_test(Some(128))
                .with_local_ttl(Duration::from_secs(10))
                .with_invalidation_ttl(Some(Duration::from_secs(900))),
            Duration::from_secs(60),
            clock,
            Metrics::default(),
        )
        .unwrap();
        local.set_invalidation_healthy(true);

        mock.increment(Duration::from_secs(100));
        let insert_ns = local.now_ns();
        let cooldown_cap_ns = duration_to_ns(Duration::from_secs(60));
        let short_key = (1u64..10_000)
            .find(|&id| {
                let entry = EncodedEntry::new(
                    EncodedLabels::default(),
                    insert_ns,
                    POST_AGE_TIER_FALLBACK,
                    false,
                );
                let ttl = local.begin_probe().effective_ttl_ns(id, &entry);
                ttl < duration_to_ns(Duration::from_secs(45))
            })
            .expect("startup spread yields keys below 45 s");
        local.seed_live(short_key, EncodedLabels::from_proto(&single_label_map(1)));
        let base_entry = local.cache.peek(&short_key).unwrap();
        let base_ttl_ns = local.begin_probe().effective_ttl_ns(short_key, &base_entry);
        assert!(base_ttl_ns < cooldown_cap_ns);

        let before = local.begin_probe();
        for id in 1u64..500 {
            let plain = EncodedEntry::new(
                EncodedLabels::default(),
                insert_ns,
                POST_AGE_TIER_FALLBACK,
                false,
            );
            let with_inv_cooldown = EncodedEntry::new(
                EncodedLabels::default(),
                insert_ns,
                POST_AGE_TIER_FALLBACK,
                true,
            );
            assert!(
                before.effective_ttl_ns(id, &with_inv_cooldown)
                    <= before.effective_ttl_ns(id, &plain),
                "post-invalidation cooldown extended startup-spread TTL for key {id}"
            );
        }

        mock.increment(Duration::from_nanos(base_ttl_ns));
        assert!(matches!(
            local.begin_probe().get_with(short_key, |_, age| age),
            L1Lookup::Expired(_)
        ));

        assert!(
            local.activate_consistency_cooldown(
                Duration::from_secs(300),
                CooldownTrigger::FastBurst,
            )
        );
        let during_cooldown = local.begin_probe();
        assert_eq!(
            during_cooldown.effective_ttl_ns(short_key, &base_entry),
            base_ttl_ns
        );
        assert!(matches!(
            during_cooldown.get_with(short_key, |_, age| age),
            L1Lookup::Expired(_)
        ));
        for id in 1u64..500 {
            let plain = EncodedEntry::new(
                EncodedLabels::default(),
                insert_ns,
                POST_AGE_TIER_FALLBACK,
                false,
            );
            assert!(
                during_cooldown.effective_ttl_ns(id, &plain) <= before.effective_ttl_ns(id, &plain),
                "consistency cooldown extended startup-spread TTL for key {id}"
            );
        }
    }

    #[test]
    fn recent_invalidations_evicts_lru_without_unbounded_growth_and_skips_when_windows_zero() {
        let recent = RecentInvalidations::new(3);
        recent.record(10, 100);
        recent.record(20, 200);
        recent.record(30, 300);
        recent.record(20, 150);
        assert_eq!(recent.get(20), Some(200));
        for ts in [305, 330, 360, 390] {
            recent.record(10, ts);
        }
        assert_eq!(recent.get(10), Some(390));
        assert_eq!(recent.get(20), Some(200));
        assert_eq!(recent.get(30), Some(300));
        recent.record(40, 400);
        assert_eq!(recent.get(20), None);
        assert_eq!(recent.get(10), Some(390));
        assert_eq!(recent.get(30), Some(300));
        assert_eq!(recent.get(40), Some(400));

        let mut shard = RecentInvalidationShard::new(16);
        let mut ts = 0u64;
        let mut next_ts = || {
            ts += 10;
            ts
        };
        let mut expected_ts = HashMap::new();
        for key in 1u64..=100 {
            let t = next_ts();
            shard.record(key, t);
            expected_ts.insert(key, t);
        }
        assert_eq!(shard.len(), 16);
        for key in 1u64..=84 {
            assert_eq!(shard.get(key), None, "older key {key} should be evicted");
        }
        for key in 85u64..=100 {
            assert_eq!(
                shard.get(key),
                expected_ts.get(&key).copied(),
                "recent key {key} should be retained"
            );
        }

        for _ in 0..5 {
            for hot_key in [85u64, 86] {
                let t = next_ts();
                shard.record(hot_key, t);
                expected_ts.insert(hot_key, t);
            }
        }
        for key in 101u64..=114 {
            let t = next_ts();
            shard.record(key, t);
            expected_ts.insert(key, t);
        }
        assert_eq!(shard.len(), 16);
        for key in (1u64..=84).chain(87..=100) {
            assert_eq!(shard.get(key), None, "evicted key {key} must stay absent");
        }
        for key in [85u64, 86].into_iter().chain(101..=114) {
            assert_eq!(
                shard.get(key),
                expected_ts.get(&key).copied(),
                "retained key {key} must keep its latest timestamp"
            );
        }

        assert_eq!(shard.get(85), expected_ts.get(&85).copied());
        shard.record(115, next_ts());
        assert_eq!(shard.len(), 16);
        assert_eq!(shard.get(85), None);
        let ts_86 = expected_ts[&86];
        shard.record(86, ts_86);
        shard.record(86, ts_86 - 1);
        assert_eq!(shard.get(86), Some(ts_86));
        shard.record(116, next_ts());
        assert_eq!(shard.len(), 16);
        assert_eq!(shard.get(86), None);
        for key in 101u64..=116 {
            assert!(shard.get(key).is_some(), "key {key} should remain retained");
        }

        let mut single = RecentInvalidationShard::new(1);
        single.record(1, 10);
        single.record(1, 20);
        assert_eq!(single.len(), 1);
        assert_eq!(single.get(1), Some(20));
        single.record(2, 30);
        assert_eq!(single.len(), 1);
        assert_eq!(single.get(1), None);
        assert_eq!(single.get(2), Some(30));

        for disabled_guard in [
            L1InvalidationGuardConfig {
                recent_invalidation_capacity: 1_024,
                anti_repoison_window: Duration::ZERO,
                cooldown_window: Duration::ZERO,
                cooldown_ttl: Duration::from_secs(30),
            },
            L1InvalidationGuardConfig {
                recent_invalidation_capacity: 1_024,
                anti_repoison_window: Duration::ZERO,
                cooldown_window: Duration::from_secs(150),
                cooldown_ttl: Duration::ZERO,
            },
        ] {
            let (clock, mock) = Clock::mock();
            let config = L1CacheConfig {
                invalidation_guard: disabled_guard,
                ..L1CacheConfig::for_test(Some(64))
                    .with_invalidation_ttl(Some(Duration::from_secs(900)))
            };
            let local =
                LocalCache::from_config(config, Duration::ZERO, clock, Metrics::default()).unwrap();
            assert!(local.recent_invalidations.is_empty());
            assert!(!local.invalidation_guard_enabled());
            local.set_invalidation_healthy(true);
            let read_before = local.now_ns();
            mock.increment(Duration::from_secs(1));
            assert_eq!(local.invalidate_keys(&[42]), 0);
            assert_eq!(
                local.insert_backfill(42, EncodedLabels::default(), read_before, 10_000),
                BackfillOutcome::Inserted
            );
        }
    }

    #[test]
    fn invalidation_guard_enforces_anti_repoison_cooldown_edges_and_outcome_accuracy() {
        let now_ms = 1_700_000_000_000i64;
        let fresh_id = tweet_id_for_created_ms(now_ms - 5_000);
        let medium_id = tweet_id_for_created_ms(now_ms - 60_000);
        let old_id = tweet_id_for_created_ms(now_ms - 8 * 3_600 * 1_000);

        let (clock, mock) = Clock::mock();
        let local = LocalCache::from_config(
            L1CacheConfig::for_test(Some(64))
                .with_local_ttl(Duration::from_secs(10))
                .with_invalidation_ttl(Some(Duration::from_secs(900))),
            Duration::from_secs(20),
            clock,
            Metrics::default(),
        )
        .unwrap();
        mock.increment(Duration::from_secs(1_000));

        local.invalidate_keys(&[old_id]);
        mock.increment(Duration::from_secs(1));
        assert_eq!(
            local.insert_backfill(old_id, EncodedLabels::default(), local.now_ns(), now_ms),
            BackfillOutcome::Inserted
        );

        local.set_invalidation_healthy(true);
        local.invalidate_keys(&[fresh_id, medium_id, old_id]);
        mock.increment(Duration::from_secs(1));
        let read_ns = local.now_ns();
        assert_eq!(
            local.insert_backfill(fresh_id, EncodedLabels::default(), read_ns, now_ms),
            BackfillOutcome::Inserted
        );
        assert_eq!(
            local.insert_backfill(medium_id, EncodedLabels::default(), read_ns, now_ms),
            BackfillOutcome::InsertedCooldown
        );
        assert_eq!(
            local.insert_backfill(old_id, EncodedLabels::default(), read_ns, now_ms),
            BackfillOutcome::InsertedCooldown
        );

        let stale_read_ns = local.now_ns();
        mock.increment(Duration::from_secs(1));
        local.invalidate_keys(&[old_id]);
        mock.increment(Duration::from_secs(DEFAULT_ANTI_REPOISON_WINDOW_SECS));
        assert_eq!(
            local.insert_backfill(old_id, EncodedLabels::default(), stale_read_ns, now_ms),
            BackfillOutcome::SkippedRepoison
        );
        mock.increment(Duration::from_nanos(1));
        assert_eq!(
            local.insert_backfill(old_id, EncodedLabels::default(), stale_read_ns, now_ms),
            BackfillOutcome::Inserted
        );

        local.invalidate_keys(&[old_id]);
        let inv_ns = local.now_ns();
        let at_edge = inv_ns
            + duration_to_ns(Duration::from_secs(
                DEFAULT_INVALIDATION_COOLDOWN_WINDOW_SECS,
            ));
        assert_eq!(
            local.insert_backfill(old_id, EncodedLabels::default(), at_edge, now_ms),
            BackfillOutcome::InsertedCooldown
        );
        assert_eq!(
            local.insert_backfill(old_id, EncodedLabels::default(), at_edge + 1, now_ms),
            BackfillOutcome::Inserted
        );

        assert!(
            local.activate_consistency_cooldown(
                Duration::from_secs(60),
                CooldownTrigger::FastBurst,
            )
        );
        local.invalidate_keys(&[old_id]);
        mock.increment(Duration::from_secs(1));
        assert_eq!(
            local.insert_backfill(old_id, EncodedLabels::default(), local.now_ns(), now_ms),
            BackfillOutcome::Inserted
        );

        let (clock_loose, mock_loose) = Clock::mock();
        let local_loose = LocalCache::from_config(
            L1CacheConfig::for_test(Some(64))
                .with_local_ttl(Duration::from_secs(10))
                .with_invalidation_ttl(Some(Duration::from_secs(900))),
            Duration::from_secs(60),
            clock_loose,
            Metrics::default(),
        )
        .unwrap();
        mock_loose.increment(Duration::from_secs(1_000));
        local_loose.set_invalidation_healthy(true);
        assert!(local_loose.activate_consistency_cooldown(
            Duration::from_secs(60),
            CooldownTrigger::FastBurst,
        ));
        local_loose.invalidate_keys(&[old_id]);
        mock_loose.increment(Duration::from_secs(1));
        assert_eq!(
            local_loose.insert_backfill(
                old_id,
                EncodedLabels::default(),
                local_loose.now_ns(),
                now_ms
            ),
            BackfillOutcome::InsertedCooldown
        );
    }

    #[test]
    fn snowflake_age_and_backfill_use_injected_now_ms_consistently() {
        let base_ms = 1_700_000_000_000i64;
        let post_id = tweet_id_for_created_ms(base_ms + 60_000);
        assert_eq!(snowflake_age(42, base_ms), SnowflakeAge::Unknown);
        assert_eq!(snowflake_age(post_id, 10_000), SnowflakeAge::Unknown);
        assert_eq!(snowflake_age(post_id, base_ms), SnowflakeAge::Future);
        assert_eq!(
            snowflake_age(post_id, base_ms + 65_000),
            SnowflakeAge::AgeMs(5_000)
        );

        let (clock, mock) = Clock::mock();
        let local = LocalCache::from_config(
            L1CacheConfig::for_test(Some(64))
                .with_local_ttl(Duration::from_secs(10))
                .with_invalidation_ttl(Some(Duration::from_secs(900))),
            Duration::ZERO,
            clock,
            Metrics::default(),
        )
        .unwrap();
        mock.increment(Duration::from_secs(1_000));
        local.set_invalidation_healthy(true);

        assert_eq!(
            local.insert_backfill(post_id, EncodedLabels::default(), local.now_ns(), base_ms),
            BackfillOutcome::SkippedFuture
        );
        assert!(local.entry_timestamp_ns(post_id).is_none());

        assert_eq!(
            local.insert_backfill(
                post_id,
                EncodedLabels::default(),
                local.now_ns(),
                base_ms + 65_000,
            ),
            BackfillOutcome::Inserted
        );
        assert!(matches!(
            local.begin_probe().get_with(post_id, |_, age| age),
            L1Lookup::Hit(_)
        ));
        mock.increment(Duration::from_secs(15));
        assert!(matches!(
            local.begin_probe().get_with(post_id, |_, age| age),
            L1Lookup::Expired(_)
        ));
    }
}
