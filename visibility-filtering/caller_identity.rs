use std::sync::{Arc, LazyLock};

use arc_swap::ArcSwap;
use rustc_hash::FxHashMap;
use tonic::Request;
use x509_parser::extensions::GeneralName;
use x509_parser::parse_x509_certificate;

const S2S_IDENTITY_PREFIX: &str = "twtr:svc:";
const MAX_CACHE_ENTRIES: usize = 256;

type IdentityMap = FxHashMap<Box<[u8]>, Option<Arc<str>>>;

static CACHE: LazyLock<IdentityCache> = LazyLock::new(|| IdentityCache::new(MAX_CACHE_ENTRIES));

struct IdentityCache {
    map: ArcSwap<IdentityMap>,
    max_entries: usize,
}

impl IdentityCache {
    fn new(max_entries: usize) -> Self {
        Self {
            map: ArcSwap::from_pointee(FxHashMap::default()),
            max_entries,
        }
    }

    fn get_or_parse(
        &self,
        der: &[u8],
        parse: impl FnOnce(&[u8]) -> Option<Arc<str>>,
    ) -> Option<Arc<str>> {
        if let Some(cached) = self.map.load().get(der) {
            return cached.clone();
        }
        let parsed = parse(der);
        let key: Box<[u8]> = der.into();
        let max_entries = self.max_entries;
        self.map.rcu(|current| {
            if current.contains_key(key.as_ref()) {
                return Arc::clone(current);
            }
            let mut next = if current.len() >= max_entries {
                FxHashMap::default()
            } else {
                (**current).clone()
            };
            next.insert(key.clone(), parsed.clone());
            Arc::new(next)
        });
        parsed
    }
}

pub(crate) fn identity<T>(request: &Request<T>) -> Option<Arc<str>> {
    request
        .peer_certs()
        .and_then(|certs| CACHE.get_or_parse(certs.first()?.as_ref(), parse_identity))
}

fn parse_identity(der: &[u8]) -> Option<Arc<str>> {
    let (_, cert) = parse_x509_certificate(der).ok()?;
    let san = cert.subject_alternative_name().ok().flatten();
    san.and_then(|san| san.value.general_names.iter().find_map(s2s_identity_uri))
        .or_else(|| {
            cert.subject()
                .iter_common_name()
                .filter_map(|cn| cn.as_str().ok())
                .find(|cn| cn.starts_with(S2S_IDENTITY_PREFIX))
        })
        .map(Arc::from)
}

#[expect(
    clippy::wildcard_enum_match_arm,
    reason = "GeneralName is x509-parser's SAN enum; only a URI name carries an S2S identity, so every other kind is skipped, including any the crate adds"
)]
fn s2s_identity_uri<'a>(name: &GeneralName<'a>) -> Option<&'a str> {
    match name {
        GeneralName::URI(uri) if uri.starts_with(S2S_IDENTITY_PREFIX) => Some(*uri),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    const S2S_IDENTITY: &str = "twtr:svc:example-caller:example-caller:prod:atla";

    const CERT_URI_SAN: &str = "-----BEGIN CERTIFICATE-----
MIICAzCCAaigAwIBAgIURhTmMlB+9nkf4PAvEXeJ3Kq1K9MwCgYIKoZIzj0EAwIw
NzE1MDMGA1UEAwwsdHd0cjpzdmM6b3RoZXItY2FsbGVyOm90aGVyLWNhbGxlcjpw
cm9kOmF0bGEwHhcNMjYwOTIyMjIxOTU2WhcNMzYwOTE5MjIxOTU2WjA3MTUwMwYD
VQQDDCx0d3RyOnN2YzpvdGhlci1jYWxsZXI6b3RoZXItY2FsbGVyOnByb2Q6YXRs
YTBZMBMGByqGSM49AgEGCCqGSM49AwEHA0IABF7KeC/VQJ3Yn3orD0xvIdG6z8Ay
Ukh8pLvT5MuVMdYE6pQ0n4ooiu9huvuQOPdWobJwPuWswnEtXiOks4ctmwajgZEw
gY4wHQYDVR0OBBYEFIndK/WcKSmcOjoFNpiVSmQeq2SKMB8GA1UdIwQYMBaAFInd
K/WcKSmcOjoFNpiVSmQeq2SKMA8GA1UdEwEB/wQFMAMBAf8wOwYDVR0RBDQwMoYw
dHd0cjpzdmM6ZXhhbXBsZS1jYWxsZXI6ZXhhbXBsZS1jYWxsZXI6cHJvZDphdGxh
MAoGCCqGSM49BAMCA0kAMEYCIQCq4/pqYd4TawCBzhTjbMRm4COd09WL6XeSRv07
nq57nAIhAJYaQVHBaSZnA8xxRAUmCw7WxFI3XhTb5rPVQIvX9xBF
-----END CERTIFICATE-----";

    const CERT_CN_ONLY: &str = "-----BEGIN CERTIFICATE-----
MIIByjCCAXGgAwIBAgIUS3R2FofIbToamGbkyqtjD6GjgpkwCgYIKoZIzj0EAwIw
OzE5MDcGA1UEAwwwdHd0cjpzdmM6ZXhhbXBsZS1jYWxsZXI6ZXhhbXBsZS1jYWxs
ZXI6cHJvZDphdGxhMB4XDTI2MDkyMjIyMTk1NloXDTM2MDkxOTIyMTk1NlowOzE5
MDcGA1UEAwwwdHd0cjpzdmM6ZXhhbXBsZS1jYWxsZXI6ZXhhbXBsZS1jYWxsZXI6
cHJvZDphdGxhMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEaN/eKVSe1oNOwMcg
ICsbI7vnZuLZLfaqi5e5bVljMZE6nCZW44beswGHXAdFlqEnmKCWxurkVbo4xuz7
v38WyaNTMFEwHQYDVR0OBBYEFFDk0CzlybHpk3mVikQtrL7IjWhIMB8GA1UdIwQY
MBaAFFDk0CzlybHpk3mVikQtrL7IjWhIMA8GA1UdEwEB/wQFMAMBAf8wCgYIKoZI
zj0EAwIDRwAwRAIgWYxRlwLH+EbqUZxbghkCjM88SEsb1tMtq+JEjnBlBKACICtA
08IB38v4cuLkg58SeovYLjgLo16xlnR2bz4T/CYo
-----END CERTIFICATE-----";

    const CERT_NON_S2S: &str = "-----BEGIN CERTIFICATE-----
MIIBozCCAUmgAwIBAgIUCY7TpfIvhXIqCCfjKC0UTaM7aaAwCgYIKoZIzj0EAwIw
FzEVMBMGA1UEAwwMZXhhbXBsZS1ob3N0MB4XDTI2MDkyMjIyMTk1NloXDTM2MDkx
OTIyMTk1NlowFzEVMBMGA1UEAwwMZXhhbXBsZS1ob3N0MFkwEwYHKoZIzj0CAQYI
KoZIzj0DAQcDQgAECS4vwZjw0hyoUYkX43SKxfBt00fsz4zIC02HjLkMiINZND6c
HtKcKKZVvQFJObhp5SdWHxDQ41RybVv4kpRovaNzMHEwHQYDVR0OBBYEFH/8gm+R
TQ+N41YHE19IP4oRJ4RgMB8GA1UdIwQYMBaAFH/8gm+RTQ+N41YHE19IP4oRJ4Rg
MA8GA1UdEwEB/wQFMAMBAf8wHgYDVR0RBBcwFYYTaHR0cHM6Ly9leGFtcGxlLmNv
bTAKBggqhkjOPQQDAgNIADBFAiEA5G5uc6pIQz8w08GlYl7xnShijhCe129+9lbn
tMYHDu0CIG/uxg3z7cGl6/7g6seBJJ7qqxJNLaQBRlMu1Ntki9Q7
-----END CERTIFICATE-----";

    fn der(pem: &str) -> Vec<u8> {
        let (_, pem) = x509_parser::pem::parse_x509_pem(pem.as_bytes()).unwrap();
        pem.contents
    }

    #[test]
    fn identity_prefers_uri_san_over_common_name() {
        assert_eq!(
            parse_identity(&der(CERT_URI_SAN)).as_deref(),
            Some(S2S_IDENTITY)
        );
    }

    #[test]
    fn identity_falls_back_to_common_name() {
        assert_eq!(
            parse_identity(&der(CERT_CN_ONLY)).as_deref(),
            Some(S2S_IDENTITY)
        );
    }

    #[test]
    fn non_s2s_certificate_has_no_identity() {
        assert_eq!(parse_identity(&der(CERT_NON_S2S)), None);
    }

    #[test]
    fn cache_hits_avoid_reparsing_positive_and_negative_certs() {
        let cache = IdentityCache::new(16);
        let parses = AtomicUsize::new(0);
        let counting_parse = |bytes: &[u8]| {
            parses.fetch_add(1, Ordering::Relaxed);
            parse_identity(bytes)
        };

        let uri_der = der(CERT_URI_SAN);
        let non_s2s_der = der(CERT_NON_S2S);

        assert_eq!(
            cache.get_or_parse(&uri_der, counting_parse).as_deref(),
            Some(S2S_IDENTITY)
        );
        assert_eq!(
            cache.get_or_parse(&uri_der, counting_parse).as_deref(),
            Some(S2S_IDENTITY)
        );
        assert_eq!(parses.load(Ordering::Relaxed), 1);

        assert_eq!(cache.get_or_parse(&non_s2s_der, counting_parse), None);
        assert_eq!(cache.get_or_parse(&non_s2s_der, counting_parse), None);
        assert_eq!(cache.get_or_parse(b"not-a-cert", counting_parse), None);
        assert_eq!(cache.get_or_parse(b"not-a-cert", counting_parse), None);
        assert_eq!(parses.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn cache_evicts_and_caches_rotated_certs_at_capacity() {
        let cache = IdentityCache::new(2);
        let uri_der = der(CERT_URI_SAN);
        let cn_der = der(CERT_CN_ONLY);
        let non_s2s_der = der(CERT_NON_S2S);

        assert_eq!(
            cache.get_or_parse(&uri_der, parse_identity).as_deref(),
            Some(S2S_IDENTITY)
        );
        assert_eq!(
            cache.get_or_parse(&cn_der, parse_identity).as_deref(),
            Some(S2S_IDENTITY)
        );
        assert_eq!(cache.map.load().len(), 2);

        assert_eq!(cache.get_or_parse(&non_s2s_der, parse_identity), None);
        assert!(cache.map.load().len() <= 2);

        let parses = AtomicUsize::new(0);
        let counting_parse = |bytes: &[u8]| {
            parses.fetch_add(1, Ordering::Relaxed);
            parse_identity(bytes)
        };
        assert_eq!(cache.get_or_parse(&non_s2s_der, counting_parse), None);
        assert_eq!(parses.load(Ordering::Relaxed), 0);

        assert_eq!(
            cache.get_or_parse(&uri_der, counting_parse).as_deref(),
            Some(S2S_IDENTITY)
        );
        assert_eq!(
            cache.get_or_parse(&cn_der, counting_parse).as_deref(),
            Some(S2S_IDENTITY)
        );
        assert!(
            parses.load(Ordering::Relaxed) >= 1,
            "at least one older cert must be evicted at capacity"
        );
    }

    #[test]
    fn cache_handles_concurrent_misses_without_losing_entries() {
        let cache = IdentityCache::new(16);
        let certs = [
            (der(CERT_URI_SAN), Some(S2S_IDENTITY)),
            (der(CERT_CN_ONLY), Some(S2S_IDENTITY)),
            (der(CERT_NON_S2S), None),
            (b"not-a-cert".to_vec(), None),
        ];
        let barrier = std::sync::Barrier::new(certs.len());

        std::thread::scope(|scope| {
            for (cert_der, expected) in &certs {
                scope.spawn(|| {
                    barrier.wait();
                    assert_eq!(
                        cache.get_or_parse(cert_der, parse_identity).as_deref(),
                        *expected
                    );
                });
            }
        });

        let snapshot = cache.map.load();
        assert_eq!(snapshot.len(), certs.len());
        for (cert_der, _) in &certs {
            assert!(snapshot.contains_key(cert_der.as_slice()));
        }
    }
}
