use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::future::Future;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use tonic::transport::Channel;
use tonic::{Request, Response, Status};
use xai_safety_label_store::{SafetyLabelFailure, SafetyLabelType};
use xai_safety_label_store_proto as sls_pb;
use xai_safety_label_store_proto::safety_label_store_service_server::SafetyLabelStoreService;
use xai_stats_receiver::StatsReceiverExt;
use xai_visibility_common::safety_label_wire::UniqueTweetIds;
use xai_visibility_common::testing::Recording;

use crate::thrift_client::test_server::loopback;
use crate::thrift_client::{
    ProdTweetSafetyLabelClient, TweetSafetyLabelClient, TweetSafetyLabelClientExt,
};
use crate::{label_schema, LabelSet};

const DEFAULT_SEED: u64 = 0x534C_535F_434C_4945;

struct Rng(u64);

impl Rng {
    fn from_name(name: &str) -> (Self, u64) {
        let base = std::env::var("VF_PROPTEST_SEED")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(DEFAULT_SEED);
        let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ base;
        for b in name.bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        (Self(h), h)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + self.usize(hi - lo + 1)
    }
}

fn case_count(default: usize, cap: Option<usize>) -> usize {
    let raw = std::env::var("VF_PROPTEST_CASES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default);
    cap.map_or(raw, |c| raw.min(c)).max(1)
}

trait Shrink: Sized + Clone {
    fn shrink(&self) -> Vec<Self>;
}

async fn check_async_prop<T, G, P, Fut>(
    name: &str,
    default_cases: usize,
    cap: Option<usize>,
    mut generate: G,
    mut prop: P,
) where
    T: Shrink + Debug,
    G: FnMut(&mut Rng) -> T,
    P: FnMut(T) -> Fut,
    Fut: Future<Output = Result<(), String>>,
{
    let (mut rng, seed) = Rng::from_name(name);
    let cases = case_count(default_cases, cap);
    for case in 0..cases {
        let input = generate(&mut rng);
        if let Err(mut msg) = prop(input.clone()).await {
            let mut best = input;
            let mut shrinks = 0;
            loop {
                let mut shrunk = None;
                for cand in best.shrink() {
                    if let Err(m) = prop(cand.clone()).await {
                        shrunk = Some((cand, m));
                        break;
                    }
                }
                match shrunk {
                    Some((cand, m)) => {
                        best = cand;
                        msg = m;
                        shrinks += 1;
                    }
                    None => break,
                }
            }
            panic!(
                "proptest `{name}` failed on case {case}/{cases} \
                 (seed=0x{seed:016x}, {shrinks} shrinks):\n  \
                 input: {best:#?}\n  reason: {msg}\n  \
                 reproduce: VF_PROPTEST_SEED={seed} cargo test {name}"
            );
        }
    }
}

type ResponseSchedule = HashMap<Vec<u64>, Result<sls_pb::GetSafetyLabelsResponse, Status>>;
type PresenceResponseSchedule =
    HashMap<Vec<u64>, Result<sls_pb::GetSafetyLabelPresenceResponse, Status>>;

struct TestStoreHarness {
    schedule: Arc<Mutex<ResponseSchedule>>,
    presence_schedule: Arc<Mutex<PresenceResponseSchedule>>,
    channel: Channel,
    server: tokio::task::JoinHandle<()>,
}

impl Drop for TestStoreHarness {
    fn drop(&mut self) {
        self.server.abort();
    }
}

impl TestStoreHarness {
    async fn start() -> Self {
        struct Svc {
            labels: Arc<Mutex<ResponseSchedule>>,
            presence: Arc<Mutex<PresenceResponseSchedule>>,
        }

        #[tonic::async_trait]
        impl SafetyLabelStoreService for Svc {
            async fn get_safety_labels(
                &self,
                req: Request<sls_pb::GetSafetyLabelsRequest>,
            ) -> Result<Response<sls_pb::GetSafetyLabelsResponse>, Status> {
                let ids = req.into_inner().tweet_ids;
                let resp = self
                    .labels
                    .lock()
                    .unwrap()
                    .get(&ids)
                    .cloned()
                    .unwrap_or_else(|| {
                        Ok(sls_pb::GetSafetyLabelsResponse {
                            results: ids
                                .into_iter()
                                .map(|id| (id, sls_pb::SafetyLabelMap::default()))
                                .collect(),
                            failed_ids: Vec::new(),
                        })
                    });
                resp.map(Response::new)
            }

            async fn get_safety_label_presence(
                &self,
                req: Request<sls_pb::GetSafetyLabelPresenceRequest>,
            ) -> Result<Response<sls_pb::GetSafetyLabelPresenceResponse>, Status> {
                let ids = req.into_inner().tweet_ids;
                let resp = self
                    .presence
                    .lock()
                    .unwrap()
                    .get(&ids)
                    .cloned()
                    .unwrap_or_else(|| {
                        Ok(sls_pb::GetSafetyLabelPresenceResponse {
                            presence_masks: vec![0; ids.len()],
                            failed_ids: Vec::new(),
                        })
                    });
                resp.map(Response::new)
            }
        }

        let schedule = Arc::new(Mutex::new(HashMap::new()));
        let presence_schedule = Arc::new(Mutex::new(HashMap::new()));
        let (channel, server) = loopback(Svc {
            labels: Arc::clone(&schedule),
            presence: Arc::clone(&presence_schedule),
        })
        .await;
        Self {
            schedule,
            presence_schedule,
            channel,
            server,
        }
    }

    fn reset(&self, schedule: ResponseSchedule) {
        *self.schedule.lock().unwrap() = schedule;
    }

    fn reset_presence(&self, schedule: PresenceResponseSchedule) {
        *self.presence_schedule.lock().unwrap() = schedule;
    }
}

#[derive(Clone, Debug)]
struct SafetyLabelsCase {
    ids: Vec<u64>,
    batch_size: usize,
    fail_mask: u8,
}

impl Shrink for SafetyLabelsCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        if self.ids.len() > 1 {
            out.push(Self {
                ids: self.ids[..self.ids.len() / 2].to_vec(),
                ..self.clone()
            });
            for i in 0..self.ids.len().min(6) {
                let mut v = self.ids.clone();
                v.remove(i);
                out.push(Self {
                    ids: v,
                    ..self.clone()
                });
            }
        }
        if self.batch_size > 1 {
            out.push(Self {
                batch_size: self.batch_size - 1,
                ..self.clone()
            });
        }
        out
    }
}

#[tokio::test]
async fn prop_get_safety_labels_splitting_and_duplicates_e2e() {
    let harness = Arc::new(TestStoreHarness::start().await);
    check_async_prop(
        "get_safety_labels_splitting_and_duplicates_e2e",
        32,
        Some(400),
        |rng| {
            let n = rng.range(1, 45);
            let pool = rng.range(1, 20) as u64;
            SafetyLabelsCase {
                ids: (0..n).map(|_| 1 + (rng.next_u64() % pool)).collect(),
                batch_size: rng.range(1, 16),
                fail_mask: rng.usize(8) as u8,
            }
        },
        move |c| {
            let harness = Arc::clone(&harness);
            async move {
                let sr = Arc::new(Recording::default());
                let client =
                    ProdTweetSafetyLabelClient::from_channel_for_test(harness.channel.clone())
                        .with_max_batch_size(c.batch_size)
                        .with_stats(Arc::clone(&sr) as Arc<dyn StatsReceiverExt>);

                let unique = UniqueTweetIds::from_slice(&c.ids);
                let batch_size = NonZeroUsize::new(c.batch_size).unwrap();
                let mut responses = HashMap::new();
                let mut expected_failed = HashSet::new();
                for (i, chunk) in unique.chunks(batch_size).enumerate() {
                    let resp = if (c.fail_mask >> (i % 8)) & 1 == 1 {
                        expected_failed.extend(chunk.as_slice().iter().copied());
                        Err(Status::unavailable("batch failed"))
                    } else {
                        let mut results = HashMap::new();
                        let mut failed_ids = Vec::new();
                        for (j, &id) in chunk.as_slice().iter().enumerate() {
                            if j % 5 == 0 {
                                failed_ids.push(id);
                                expected_failed.insert(id);
                                if j % 10 == 0 {
                                    results.insert(id, sls_pb::SafetyLabelMap::default());
                                }
                            } else if j % 7 != 0 {
                                results.insert(id, sls_pb::SafetyLabelMap::default());
                            } else {
                                expected_failed.insert(id);
                            }
                        }
                        results.insert(999_999, sls_pb::SafetyLabelMap::default());
                        failed_ids.push(999_998);
                        Ok(sls_pb::GetSafetyLabelsResponse {
                            results,
                            failed_ids,
                        })
                    };
                    responses.insert(chunk.to_vec(), resp);
                }
                harness.reset(responses);

                let res = client
                    .get_safety_labels(c.ids.clone())
                    .await
                    .map_err(|e| e.to_string())?;
                let distinct: HashSet<u64> = c.ids.iter().copied().collect();
                for id in res.labels.keys().chain(res.failures.keys()) {
                    if !distinct.contains(id) {
                        return Err(format!("unsolicited id {id} leaked"));
                    }
                }
                for id in res.labels.keys() {
                    if res.failures.contains_key(id) {
                        return Err(format!("id {id} in both labels and failures"));
                    }
                }
                for &id in &expected_failed {
                    if !res.failures.contains_key(&id) {
                        return Err(format!("expected failed id {id} missing from failures"));
                    }
                }
                if res.labels.len() + res.failures.len() != distinct.len() {
                    return Err("omitted requested IDs dropped instead of failed".into());
                }
                let failed_metric: f64 = sr
                    .take("vf_client_get_safety_labels_failed_tweets")
                    .iter()
                    .map(|sample| sample.value)
                    .sum();
                if failed_metric != res.failures.len() as f64 {
                    return Err("failed_tweets metric != failures.len()".into());
                }
                Ok(())
            }
        },
    )
    .await;
}

label_schema!(SmallSchema: SPAM, NSFW_HIGH_PRECISION, SOFT_NSFW);

#[derive(Clone, Debug)]
struct PresenceCase {
    ids: Vec<u64>,
    batch_size: usize,
    mode_bits: u64,
    partial_seed: u8,
}

impl Shrink for PresenceCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        if self.ids.len() > 1 {
            out.push(Self {
                ids: self.ids[..self.ids.len() / 2].to_vec(),
                ..self.clone()
            });
            for i in 0..self.ids.len().min(6) {
                let mut v = self.ids.clone();
                v.remove(i);
                out.push(Self {
                    ids: v,
                    ..self.clone()
                });
            }
        }
        if self.batch_size > 1 {
            out.push(Self {
                batch_size: self.batch_size - 1,
                ..self.clone()
            });
        }
        out
    }
}

#[tokio::test]
async fn prop_get_label_presence_e2e() {
    let harness = Arc::new(TestStoreHarness::start().await);
    let all_labels: Vec<SmallSchema> = LabelSet::<SmallSchema>::ALL.iter().collect();
    let valid_bits = (1u64 << all_labels.len()) - 1;
    check_async_prop(
        "get_label_presence_e2e",
        48,
        Some(400),
        |rng| {
            let batch_size = rng.range(1, 16);
            let ids = match rng.usize(10) {
                0 => Vec::new(),
                1..=2 => (1..=rng.range(1, batch_size) as u64)
                    .map(|x| x * 3)
                    .collect(),
                3..=5 => (1..=rng.range(batch_size + 1, batch_size * 3 + 5) as u64)
                    .map(|x| x * 3)
                    .collect(),
                _ => {
                    let pool = rng.range(1, 22) as u64;
                    (0..rng.range(1, 45))
                        .map(|_| 1 + (rng.next_u64() % pool))
                        .collect()
                }
            };
            PresenceCase {
                ids,
                batch_size,
                mode_bits: rng.next_u64(),
                partial_seed: rng.usize(256) as u8,
            }
        },
        move |c| {
            let harness = Arc::clone(&harness);
            let all_labels = all_labels.clone();
            async move {
                let sr = Arc::new(Recording::default());
                let client =
                    ProdTweetSafetyLabelClient::from_channel_for_test(harness.channel.clone())
                        .with_presence_max_batch_size(c.batch_size)
                        .with_stats(Arc::clone(&sr) as Arc<dyn StatsReceiverExt>);

                let mut schedule = HashMap::new();
                let mut expected_by_id = HashMap::new();
                let mut expected_unique_failed = 0usize;
                if !c.ids.is_empty() {
                    let unique = UniqueTweetIds::from_slice(&c.ids);
                    for (i, chunk) in unique
                        .chunks(NonZeroUsize::new(c.batch_size).unwrap())
                        .enumerate()
                    {
                        let mode = ((c.mode_bits >> ((i % 16) * 2)) & 0b11) as u8;
                        let resp = match mode {
                            2 | 3 => {
                                expected_unique_failed += chunk.len();
                                for &id in chunk.as_slice() {
                                    expected_by_id.insert(id, Err(SafetyLabelFailure::BatchFailed));
                                }
                                if mode == 2 {
                                    Err(Status::unavailable("batch failed"))
                                } else {
                                    let bad_len = if chunk.len() > 1 { chunk.len() - 1 } else { 2 };
                                    Ok(sls_pb::GetSafetyLabelPresenceResponse {
                                        presence_masks: vec![1; bad_len],
                                        failed_ids: Vec::new(),
                                    })
                                }
                            }
                            _ => {
                                let mut presence_masks = Vec::with_capacity(chunk.len());
                                let mut failed_ids = Vec::new();
                                for (j, &id) in chunk.as_slice().iter().enumerate() {
                                    let raw = id
                                        .wrapping_mul(0x9e37_79b9)
                                        .wrapping_add(u64::from(c.partial_seed))
                                        | (1u64 << 63);
                                    presence_masks.push(raw);
                                    if (id + j as u64 + u64::from(c.partial_seed)).is_multiple_of(5)
                                    {
                                        failed_ids.push(id);
                                        expected_unique_failed += 1;
                                        expected_by_id
                                            .insert(id, Err(SafetyLabelFailure::LookupFailed));
                                    } else {
                                        expected_by_id.insert(id, Ok(raw & valid_bits));
                                    }
                                }
                                if !failed_ids.is_empty() {
                                    failed_ids.push(999_998);
                                }
                                Ok(sls_pb::GetSafetyLabelPresenceResponse {
                                    presence_masks,
                                    failed_ids,
                                })
                            }
                        };
                        schedule.insert(chunk.to_vec(), resp);
                    }
                }
                harness.reset_presence(schedule);

                let batch = client
                    .get_label_presence::<SmallSchema>(&c.ids)
                    .await
                    .map_err(|e| e.to_string())?;
                if batch.len() != c.ids.len() {
                    return Err("batch.len() mismatch".into());
                }
                let mut expected_failed_positions = 0usize;
                for (idx, (&id, got)) in c.ids.iter().zip(batch.results()).enumerate() {
                    match (expected_by_id[&id], got) {
                        (Err(ef), Err(gf)) if ef == gf => expected_failed_positions += 1,
                        (Ok(mask), Ok(p))
                            if all_labels
                                .iter()
                                .enumerate()
                                .all(|(b, &v)| p.has(v) == (((mask >> b) & 1) != 0)) => {}
                        (e, g) => {
                            return Err(format!("pos {idx} (id={id}): got {g:?}, expected {e:?}"));
                        }
                    }
                }
                if batch.failed_count() != expected_failed_positions {
                    return Err("failed_count mismatch".into());
                }
                let by_id = batch.into_by_id(&c.ids);
                if by_id.len() != expected_by_id.len()
                    || by_id.failed_count() != expected_unique_failed
                {
                    return Err("by_id len or failed_count mismatch".into());
                }
                for (&id, &exp) in &expected_by_id {
                    match (exp, by_id.get(id)) {
                        (Err(ef), Some(Err(gf))) if ef == gf => {}
                        (Ok(mask), Some(Ok(p)))
                            if all_labels
                                .iter()
                                .enumerate()
                                .all(|(b, &v)| p.has(v) == (((mask >> b) & 1) != 0)) => {}
                        (e, g) => {
                            return Err(format!("by_id id={id}: got {g:?}, expected {e:?}"));
                        }
                    }
                }
                let failed_metric: f64 = sr
                    .take("vf_client_get_safety_label_presence_failed_tweets")
                    .iter()
                    .map(|s| s.value)
                    .sum();
                if failed_metric != expected_unique_failed as f64 {
                    return Err("failed_tweets metric mismatch".into());
                }

                let single = client
                    .has_safety_label(&c.ids, SafetyLabelType::SPAM)
                    .await
                    .map_err(|e| e.to_string())?;
                if single.len() != c.ids.len() || single.failed_count() != expected_failed_positions
                {
                    return Err("single batch len or failed_count mismatch".into());
                }
                for (idx, (&id, got)) in c.ids.iter().zip(single.results()).enumerate() {
                    let expected = expected_by_id[&id].map(|mask| (mask & 1) != 0);
                    if got != expected {
                        return Err(format!(
                            "single pos {idx} (id={id}): got {got:?}, expected {expected:?}"
                        ));
                    }
                }
                let single_by_id = single.into_by_id(&c.ids);
                for (&id, &exp) in &expected_by_id {
                    if single_by_id.get(id) != Some(exp.map(|mask| (mask & 1) != 0)) {
                        return Err(format!("single by_id id={id} mismatch"));
                    }
                }
                Ok(())
            }
        },
    )
    .await;
}
