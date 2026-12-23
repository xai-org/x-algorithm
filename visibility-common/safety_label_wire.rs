use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::BuildHasher;
use std::num::NonZeroUsize;

use rustc_hash::FxHashSet;

use crate::client_rpc::{env_override, visibility_tls_domain, ChannelParams};

pub const SERVICE_NAME: &str = "xai-safety-label-store";
pub const XDS_LISTENER_ENV: &str = "SAFETY_LABEL_STORE_CLIENT_XDS_LISTENER";
pub const TLS_NAME_ENV: &str = "SAFETY_LABEL_STORE_CLIENT_TLS_NAME";
pub const DEFAULT_XDS_LISTENER: &str = "xai-safety-label-store.prod.visibility:grpc";
pub const DEFAULT_MAX_BATCH_SIZE: NonZeroUsize = NonZeroUsize::MIN.saturating_add(49);
const _: () = assert!(DEFAULT_MAX_BATCH_SIZE.get() == 50);
pub const DEFAULT_PRESENCE_MAX_BATCH_SIZE: NonZeroUsize = NonZeroUsize::MIN.saturating_add(249);
const _: () = assert!(DEFAULT_PRESENCE_MAX_BATCH_SIZE.get() == 250);
pub const MAX_PRESENCE_LABEL_TYPES: usize = 64;

pub fn validate_presence_label_types(len: usize) -> Result<(), String> {
    if len > MAX_PRESENCE_LABEL_TYPES {
        return Err(format!(
            "label_types length {len} exceeds maximum of {MAX_PRESENCE_LABEL_TYPES}"
        ));
    }
    Ok(())
}

#[must_use]
pub fn channel_params_with_env(
    channel_name: &'static str,
    datacenter: &str,
    mut env: impl FnMut(&str) -> Option<String>,
) -> ChannelParams {
    ChannelParams {
        name: channel_name,
        listener: env_override(
            env(XDS_LISTENER_ENV).as_deref(),
            DEFAULT_XDS_LISTENER.to_owned(),
        ),
        tls_domain: env_override(
            env(TLS_NAME_ENV).as_deref(),
            visibility_tls_domain(SERVICE_NAME, datacenter),
        ),
    }
}

#[must_use]
pub fn channel_params(channel_name: &'static str, datacenter: &str) -> ChannelParams {
    channel_params_with_env(channel_name, datacenter, |name| std::env::var(name).ok())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UniqueTweetIds<'a>(Cow<'a, [u64]>);

impl UniqueTweetIds<'static> {
    #[must_use]
    pub fn from_vec(mut ids: Vec<u64>) -> Self {
        if ids.len() > 1 {
            let mut seen = FxHashSet::with_capacity_and_hasher(ids.len(), Default::default());
            ids.retain(|&id| seen.insert(id));
        }
        Self(Cow::Owned(ids))
    }
}

impl<'a> UniqueTweetIds<'a> {
    #[must_use]
    pub fn from_slice(ids: &'a [u64]) -> Self {
        if ids.len() <= 1 {
            return Self(Cow::Borrowed(ids));
        }
        let mut seen = FxHashSet::with_capacity_and_hasher(ids.len(), Default::default());
        let mut iter = ids.iter().copied();
        let mut prefix_len = 0;
        while let Some(id) = iter.next() {
            if !seen.insert(id) {
                let mut deduped = Vec::with_capacity(ids.len() - 1);
                deduped.extend(ids.iter().copied().take(prefix_len));
                for rest in iter {
                    if seen.insert(rest) {
                        deduped.push(rest);
                    }
                }
                return Self(Cow::Owned(deduped));
            }
            prefix_len += 1;
        }
        Self(Cow::Borrowed(ids))
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u64] {
        &self.0
    }

    #[must_use]
    pub fn into_owned_if_deduped(self) -> Option<Vec<u64>> {
        match self.0 {
            Cow::Borrowed(_) => None,
            Cow::Owned(ids) => Some(ids),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn chunks(
        &self,
        max_batch_size: NonZeroUsize,
    ) -> impl ExactSizeIterator<Item = UniqueChunk<'_>> + Clone {
        self.0.chunks(max_batch_size.get()).map(UniqueChunk)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresenceLengthMismatch {
    pub expected: usize,
    pub got: usize,
}

impl std::fmt::Display for PresenceLengthMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "get_safety_label_presence response length mismatch: expected {}, got {}",
            self.expected, self.got
        )
    }
}

impl std::error::Error for PresenceLengthMismatch {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UniqueChunk<'a>(&'a [u64]);

impl<'a> UniqueChunk<'a> {
    #[must_use]
    pub fn as_slice(self) -> &'a [u64] {
        self.0
    }

    #[must_use]
    pub fn len(self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(self) -> bool {
        self.0.is_empty()
    }

    #[must_use]
    pub fn to_vec(self) -> Vec<u64> {
        self.0.to_vec()
    }

    pub fn normalize_response<V, S: BuildHasher>(
        self,
        mut results: HashMap<u64, V, S>,
        failed_ids: &[u64],
    ) -> impl ExactSizeIterator<Item = (u64, Option<V>)> + use<'a, V, S> {
        for id in failed_ids {
            results.remove(id);
        }
        self.0
            .iter()
            .copied()
            .map(move |id| (id, results.remove(&id)))
    }

    pub fn normalize_presence_response(
        self,
        mut presence_masks: Vec<u64>,
        mut failed_ids: Vec<u64>,
    ) -> Result<(Vec<u64>, Vec<usize>), PresenceLengthMismatch> {
        if presence_masks.len() != self.0.len() {
            return Err(PresenceLengthMismatch {
                expected: self.0.len(),
                got: presence_masks.len(),
            });
        }
        let mut failed_positions = Vec::new();
        if !failed_ids.is_empty() {
            if failed_ids.len() > 1 {
                failed_ids.sort_unstable();
            }
            for (idx, (&id, mask)) in self.0.iter().zip(presence_masks.iter_mut()).enumerate() {
                if failed_ids.binary_search(&id).is_ok() {
                    *mask = 0;
                    failed_positions.push(idx);
                }
            }
        }
        Ok((presence_masks, failed_positions))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_of<'a>(vars: &'a [(&'a str, &'a str)]) -> impl FnMut(&str) -> Option<String> + 'a {
        move |name| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        }
    }

    #[test]
    fn channel_params_resolves_defaults_trims_overrides_and_ignores_blanks() {
        let default = channel_params_with_env("safety-label-store", "pdxa", env_of(&[]));
        assert_eq!(default.name, "safety-label-store");
        assert_eq!(default.listener, DEFAULT_XDS_LISTENER);
        assert_eq!(
            default.tls_domain,
            "visibility.xai-safety-label-store.prod.pdxa.s2s.twttr.net"
        );

        let overridden = channel_params_with_env(
            "safety-label-store",
            "atla",
            env_of(&[
                (
                    XDS_LISTENER_ENV,
                    " xai-safety-label-store.staging.visibility:grpc ",
                ),
                (
                    TLS_NAME_ENV,
                    " visibility.xai-safety-label-store.staging.atla.s2s.twttr.net ",
                ),
            ]),
        );
        assert_eq!(
            overridden.listener,
            "xai-safety-label-store.staging.visibility:grpc"
        );
        assert_eq!(
            overridden.tls_domain,
            "visibility.xai-safety-label-store.staging.atla.s2s.twttr.net"
        );

        let blank = channel_params_with_env(
            "safety-label-store",
            "atla",
            env_of(&[(XDS_LISTENER_ENV, "   "), (TLS_NAME_ENV, "")]),
        );
        assert_eq!(blank.listener, DEFAULT_XDS_LISTENER);
        assert_eq!(
            blank.tls_domain,
            "visibility.xai-safety-label-store.prod.atla.s2s.twttr.net"
        );
    }

    #[test]
    fn unique_ids_preserves_first_seen_order_chunks_and_normalizes_responses() {
        let unique = UniqueTweetIds::from_slice(&[3, 1, 3, 2, 1, 4]);
        assert_eq!(unique.len(), 4);

        let chunks: Vec<&[u64]> = unique
            .chunks(NonZeroUsize::new(3).unwrap())
            .map(UniqueChunk::as_slice)
            .collect();
        assert_eq!(chunks, vec![&[3, 1, 2][..], &[4][..]]);

        let chunk = unique.chunks(NonZeroUsize::new(4).unwrap()).next().unwrap();
        let results = HashMap::from([
            (3, "ok"),
            (1, "dual-failed"),
            (999, "unsolicited"),
            (4, "also-ok"),
        ]);
        let normalized: Vec<_> = chunk.normalize_response(results, &[1, 998]).collect();
        assert_eq!(
            normalized,
            vec![(3, Some("ok")), (1, None), (2, None), (4, Some("also-ok"))]
        );
    }

    #[test]
    fn unique_ids_borrows_distinct_dedups_duplicates_and_normalizes_presence_responses() {
        assert_eq!(
            UniqueTweetIds::from_slice(&[]).into_owned_if_deduped(),
            None
        );
        assert_eq!(
            UniqueTweetIds::from_slice(&[7]).into_owned_if_deduped(),
            None
        );
        assert_eq!(
            UniqueTweetIds::from_slice(&[3, 1, 2, 4]).into_owned_if_deduped(),
            None
        );
        let owned = UniqueTweetIds::from_slice(&[3, 1, 3, 2, 1, 4]);
        assert_eq!(owned.as_slice(), &[3, 1, 2, 4]);
        assert_eq!(
            UniqueTweetIds::from_vec(vec![3, 1, 3, 2, 1, 4]).as_slice(),
            &[3, 1, 2, 4]
        );

        let chunk = owned.chunks(NonZeroUsize::new(4).unwrap()).next().unwrap();
        assert_eq!(
            chunk.normalize_presence_response(vec![0b01, 0b11, 0b10, 0], vec![999, 1, 1, 4]),
            Ok((vec![0b01, 0, 0b10, 0], vec![1, 3]))
        );
        assert_eq!(
            chunk.normalize_presence_response(vec![0b01], vec![]),
            Err(PresenceLengthMismatch {
                expected: 4,
                got: 1,
            })
        );
        assert_eq!(owned.into_owned_if_deduped(), Some(vec![3, 1, 2, 4]));

        assert!(validate_presence_label_types(0).is_ok());
        assert!(validate_presence_label_types(MAX_PRESENCE_LABEL_TYPES).is_ok());
        assert!(validate_presence_label_types(MAX_PRESENCE_LABEL_TYPES + 1).is_err());
    }
}
