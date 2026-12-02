use std::collections::HashSet;

use prost::Message;
use xai_feature_switches::Params;
use xai_vm_ranker_proto::experiment::CandidatePayload;
use xai_vm_ranker_proto::RankRequest;

use crate::metrics::{
    CONTENT_DEDUP_CANDIDATES_WITH_MEDIA, CONTENT_DEDUP_DROPPED, CONTENT_DEDUP_DROPPED_IN_TOP_K,
    CONTENT_DEDUP_REQUESTS,
};
use crate::params::{ContentDedupEnabled, ContentDedupUseMd5};

pub(crate) fn apply(req: &RankRequest, params: Option<&Params>, scores: &mut [Option<f64>]) {
    let Some(params) = params else {
        return;
    };
    if !params.get(ContentDedupEnabled) {
        return;
    }
    let use_md5 = params.get(ContentDedupUseMd5);

    let mut order: Vec<(usize, f64)> = scores
        .iter()
        .enumerate()
        .filter_map(|(i, score)| score.filter(|s| s.is_finite()).map(|s| (i, s)))
        .collect();
    order.sort_unstable_by(|(ia, sa), (ib, sb)| sb.total_cmp(sa).then_with(|| ia.cmp(ib)));

    let mut seen_posts: HashSet<u64> = HashSet::with_capacity(order.len());
    let mut seen_media: HashSet<u64> = HashSet::with_capacity(order.len());
    let mut seen_md5s: HashSet<String> = HashSet::new();

    let mut dropped_post = 0u64;
    let mut dropped_media = 0u64;
    let mut dropped_md5 = 0u64;
    let mut dropped_top_50 = 0usize;
    let mut dropped_top_150 = 0usize;
    let mut candidates_with_media = 0u64;

    for (rank, (idx, _)) in order.into_iter().enumerate() {
        let candidate = &req.candidates[idx];
        let orig_post_id = if candidate.retweeted_tweet_id != 0 {
            candidate.retweeted_tweet_id
        } else {
            candidate.tweet_id
        };
        let payload = if candidate.experiment_payload.is_empty() {
            None
        } else {
            CandidatePayload::decode(candidate.experiment_payload.as_ref()).ok()
        };
        let quoted_post_id = payload.as_ref().map_or(0, |p| p.quoted_tweet_id);
        let source_post_ids = payload
            .as_ref()
            .map_or(&[][..], |p| p.content_media_source_post_ids.as_slice());
        let media_ids = payload
            .as_ref()
            .map_or(&[][..], |p| p.content_media_ids.as_slice());
        let md5s = payload
            .as_ref()
            .map_or(&[][..], |p| p.content_media_md5s.as_slice());

        if !media_ids.is_empty() {
            candidates_with_media += 1;
        }

        let post_hit = (orig_post_id != 0 && seen_posts.contains(&orig_post_id))
            || (quoted_post_id != 0 && seen_posts.contains(&quoted_post_id))
            || source_post_ids
                .iter()
                .any(|&id| id != 0 && seen_posts.contains(&id));
        let media_hit = !post_hit
            && media_ids
                .iter()
                .any(|&id| id != 0 && seen_media.contains(&id));
        let md5_hit = !post_hit
            && !media_hit
            && use_md5
            && md5s
                .iter()
                .any(|hash| !hash.is_empty() && seen_md5s.contains(hash));

        if post_hit || media_hit || md5_hit {
            scores[idx] = None;
            if post_hit {
                dropped_post += 1;
            } else if media_hit {
                dropped_media += 1;
            } else {
                dropped_md5 += 1;
            }
            if rank < 50 {
                dropped_top_50 += 1;
            }
            if rank < 150 {
                dropped_top_150 += 1;
            }
            continue;
        }

        if orig_post_id != 0 {
            seen_posts.insert(orig_post_id);
        }
        if quoted_post_id != 0 {
            seen_posts.insert(quoted_post_id);
        }
        for &id in source_post_ids {
            if id != 0 {
                seen_posts.insert(id);
            }
        }
        for &id in media_ids {
            if id != 0 {
                seen_media.insert(id);
            }
        }
        if use_md5 {
            for hash in md5s {
                if !hash.is_empty() {
                    seen_md5s.insert(hash.clone());
                }
            }
        }
    }

    if candidates_with_media > 0 {
        CONTENT_DEDUP_CANDIDATES_WITH_MEDIA.inc_by(candidates_with_media);
    }
    let total_dropped = dropped_post + dropped_media + dropped_md5;
    if dropped_post > 0 {
        CONTENT_DEDUP_DROPPED
            .with_label_values(&["post"])
            .inc_by(dropped_post);
    }
    if dropped_media > 0 {
        CONTENT_DEDUP_DROPPED
            .with_label_values(&["media"])
            .inc_by(dropped_media);
    }
    if dropped_md5 > 0 {
        CONTENT_DEDUP_DROPPED
            .with_label_values(&["md5"])
            .inc_by(dropped_md5);
    }
    CONTENT_DEDUP_DROPPED_IN_TOP_K
        .with_label_values(&["50"])
        .observe(dropped_top_50 as f64);
    CONTENT_DEDUP_DROPPED_IN_TOP_K
        .with_label_values(&["150"])
        .observe(dropped_top_150 as f64);
    let outcome = if total_dropped > 0 {
        "applied"
    } else {
        "no_drops"
    };
    CONTENT_DEDUP_REQUESTS.with_label_values(&[outcome]).inc();
}
