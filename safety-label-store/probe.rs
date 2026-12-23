use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::time::Duration;

use anyhow::{bail, Context};
use clap::Parser;
use tonic::codec::CompressionEncoding;
use xai_safety_label_store::types::label_meta;
use xai_safety_label_store_proto as sls_pb;
use xai_safety_label_store_proto::safety_label_store_service_client::SafetyLabelStoreServiceClient;
use xai_x_rpc::grpc_client::{ChannelBuilder, TlsMode};
use xai_x_thrift::tweet_safety_label::SafetyLabelType;

const DEFAULT_CANARY_ADDR: &str = "https://localhost:50051";
const RPC_TIMEOUT: Duration = Duration::from_secs(5);
const RETRY_DELAY: Duration = Duration::from_millis(250);

#[derive(Parser, Debug)]
#[command(name = "probe", about = "Check canary-vs-prod GetSafetyLabels parity")]
pub struct ProbeArgs {
    #[arg(long, default_value = DEFAULT_CANARY_ADDR)]
    pub(crate) canary_addr: String,
    #[arg(long = "prod-addr", required = true)]
    pub(crate) prod_addrs: Vec<String>,
    #[arg(long)]
    pub(crate) datacenter: Option<String>,
    #[arg(long = "tweet-id", value_delimiter = ',', required = true)]
    pub(crate) tweet_ids: Vec<u64>,
}

#[derive(Clone)]
struct Endpoint<'a> {
    addr: &'a str,
    tls: TlsMode,
}

#[derive(Debug)]
struct ParitySummary {
    matched_tweets: usize,
    total_tweets: usize,
    non_empty_tweets: usize,
    mapped_labels: usize,
    diffs: Vec<String>,
}

pub async fn run(args: ProbeArgs) -> anyhow::Result<()> {
    let mut seen = BTreeSet::new();
    let tweet_ids: Vec<u64> = args
        .tweet_ids
        .iter()
        .copied()
        .filter(|id| seen.insert(*id))
        .collect();
    let dc = args.datacenter.as_deref();
    let canary = Endpoint {
        addr: &args.canary_addr,
        tls: tls_mode(&args.canary_addr, dc)?,
    };
    let prod_targets: Vec<Endpoint<'_>> = args
        .prod_addrs
        .iter()
        .map(|addr| {
            Ok(Endpoint {
                addr: addr.as_str(),
                tls: tls_mode(addr, dc)?,
            })
        })
        .collect::<anyhow::Result<_>>()?;

    let mut out = std::io::stdout().lock();
    let Some((first_prod, rest_prods)) = prod_targets.split_first() else {
        bail!("at least one --prod-addr is required");
    };
    let first = probe_once(canary.clone(), first_prod.clone(), &tweet_ids).await;
    let (attempt, result) = match first {
        Ok(summary) if summary.diffs.is_empty() => (1u8, Ok(summary)),
        first_failed => {
            match &first_failed {
                Err(err) => writeln!(
                    out,
                    "parity-gate attempt 1 ({}) retrying: {err:#}",
                    first_prod.addr
                )?,
                Ok(summary) => writeln!(
                    out,
                    "parity-gate attempt 1 ({}) retrying: {} difference(s) ({})",
                    first_prod.addr,
                    summary.diffs.len(),
                    summary.diffs.first().map_or("", String::as_str),
                )?,
            }
            tokio::time::sleep(RETRY_DELAY).await;
            let retry_prod = rest_prods.first().unwrap_or(first_prod).clone();
            (2u8, probe_once(canary, retry_prod, &tweet_ids).await)
        }
    };

    match result {
        Ok(summary) if summary.diffs.is_empty() => {
            writeln!(
                out,
                "parity-gate PASS: matched={}/{} non_empty_tweets={} mapped_labels={} attempts={attempt}",
                summary.matched_tweets,
                summary.total_tweets,
                summary.non_empty_tweets,
                summary.mapped_labels,
            )?;
            Ok(())
        }
        Ok(summary) => {
            writeln!(
                out,
                "parity-gate FAIL (attempts={attempt}): matched={}/{} non_empty_tweets={} mapped_labels={}",
                summary.matched_tweets,
                summary.total_tweets,
                summary.non_empty_tweets,
                summary.mapped_labels,
            )?;
            for diff in &summary.diffs {
                writeln!(out, "  {diff}")?;
            }
            bail!(
                "canary-vs-prod parity gate failed with {} difference(s)",
                summary.diffs.len()
            )
        }
        Err(err) => {
            writeln!(out, "parity-gate FAIL (attempts={attempt}): {err:#}")?;
            Err(err)
        }
    }
}

fn tls_mode(addr: &str, datacenter: Option<&str>) -> anyhow::Result<TlsMode> {
    if addr.starts_with("http://127.0.0.1:")
        || addr.starts_with("http://localhost:")
        || addr.starts_with("http://[::1]:")
    {
        return Ok(TlsMode::Plaintext);
    }
    if addr.starts_with("https://") {
        let dc = datacenter
            .map(str::trim)
            .filter(|dc| !dc.is_empty())
            .context("--datacenter is required for https:// endpoints")?;
        let domain = format!("visibility.xai-safety-label-store.prod.{dc}.s2s.twttr.net");
        return Ok(TlsMode::mtls_from_env()?.with_domain_override(domain));
    }
    bail!("endpoint must use https:// (or loopback http://): {addr}")
}

async fn fetch_labels(
    name: &str,
    endpoint: Endpoint<'_>,
    tweet_ids: &[u64],
) -> anyhow::Result<sls_pb::GetSafetyLabelsResponse> {
    let channel = ChannelBuilder::new(name)
        .destination(endpoint.addr)
        .tls(endpoint.tls)
        .connect_timeout(RPC_TIMEOUT)
        .request_timeout(RPC_TIMEOUT)
        .build()
        .await
        .with_context(|| format!("failed to connect to {name} at {}", endpoint.addr))?;
    let mut client =
        SafetyLabelStoreServiceClient::new(channel).accept_compressed(CompressionEncoding::Zstd);
    let mut request = tonic::Request::new(sls_pb::GetSafetyLabelsRequest {
        tweet_ids: tweet_ids.to_vec(),
    });
    request.set_timeout(RPC_TIMEOUT);
    let response = client
        .get_safety_labels(request)
        .await
        .with_context(|| format!("{name} GetSafetyLabels RPC failed"))?;
    Ok(response.into_inner())
}

async fn probe_once(
    canary: Endpoint<'_>,
    prod: Endpoint<'_>,
    tweet_ids: &[u64],
) -> anyhow::Result<ParitySummary> {
    let canary_fut = fetch_labels("sls-probe-canary", canary, tweet_ids);
    let prod_fut = fetch_labels("sls-probe-prod", prod, tweet_ids);
    let (canary_res, prod_res) = Box::pin(async { tokio::join!(canary_fut, prod_fut) }).await;
    Ok(compare_responses(tweet_ids, &canary_res?, &prod_res?))
}

fn mapped_labels(
    map: &sls_pb::SafetyLabelMap,
) -> BTreeMap<i32, (&'static str, &sls_pb::SafetyLabel)> {
    map.labels
        .iter()
        .filter_map(|(&label_type, label)| {
            label_meta(SafetyLabelType::from(label_type))
                .map(|meta| (label_type, (meta.ident, label)))
        })
        .collect()
}

fn labels_equal(left: &sls_pb::SafetyLabel, right: &sls_pb::SafetyLabel) -> bool {
    if left == right {
        return true;
    }
    if left.score.is_some_and(f64::is_nan) && right.score.is_some_and(f64::is_nan) {
        return sls_pb::SafetyLabel {
            score: None,
            ..left.clone()
        } == sls_pb::SafetyLabel {
            score: None,
            ..right.clone()
        };
    }
    false
}

fn compare_responses(
    tweet_ids: &[u64],
    canary: &sls_pb::GetSafetyLabelsResponse,
    prod: &sls_pb::GetSafetyLabelsResponse,
) -> ParitySummary {
    let mut diffs = Vec::new();
    if !canary.failed_ids.is_empty() || !prod.failed_ids.is_empty() {
        diffs.push(format!(
            "failed_ids non-empty: canary={:?} prod={:?}",
            canary.failed_ids, prod.failed_ids
        ));
    }
    let mut matched_tweets = 0usize;
    let mut non_empty_tweets = 0usize;
    let mut mapped_labels_total = 0usize;
    for &tweet_id in tweet_ids {
        match (canary.results.get(&tweet_id), prod.results.get(&tweet_id)) {
            (Some(c_map), Some(p_map)) => {
                let c_mapped = mapped_labels(c_map);
                let p_mapped = mapped_labels(p_map);
                let keys: BTreeSet<i32> = c_mapped.keys().chain(p_mapped.keys()).copied().collect();
                let before = diffs.len();
                for key in keys {
                    match (c_mapped.get(&key), p_mapped.get(&key)) {
                        (Some((ident, c_label)), Some((_, p_label)))
                            if !labels_equal(c_label, p_label) =>
                        {
                            diffs.push(format!(
                                "tweet {tweet_id}: ~{ident}({key}) differs: canary={c_label:?} prod={p_label:?}"
                            ));
                        }
                        (Some((ident, c_label)), None) => diffs.push(format!(
                            "tweet {tweet_id}: +{ident}({key}) only in canary: {c_label:?}"
                        )),
                        (None, Some((ident, p_label))) => diffs.push(format!(
                            "tweet {tweet_id}: -{ident}({key}) only in prod: {p_label:?}"
                        )),
                        _ => {}
                    }
                }
                if diffs.len() == before {
                    matched_tweets += 1;
                    mapped_labels_total += c_mapped.len();
                    if !c_mapped.is_empty() {
                        non_empty_tweets += 1;
                    }
                }
            }
            (None, Some(_)) => diffs.push(format!("tweet {tweet_id}: missing from canary results")),
            (Some(_), None) => diffs.push(format!("tweet {tweet_id}: missing from prod results")),
            (None, None) => diffs.push(format!(
                "tweet {tweet_id}: missing from both canary and prod results"
            )),
        }
    }
    if diffs.is_empty() && non_empty_tweets == 0 {
        diffs.push(format!(
            "sanity check failed: all {} fixture tweets returned empty mapped safety labels on both canary and prod",
            tweet_ids.len()
        ));
    }
    ParitySummary {
        matched_tweets,
        total_tweets: tweet_ids.len(),
        non_empty_tweets,
        mapped_labels: mapped_labels_total,
        diffs,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::net::SocketAddr;
    use std::sync::Arc;

    use thrift::OrderedFloat;
    use tokio::net::TcpListener;
    use tonic::transport::server::TcpIncoming;
    use tonic::transport::Server;
    use xai_grpc_compression::GrpcZstdLayer;
    use xai_x_thrift::tweet_safety_label::{SafetyLabel, SafetyLabelType};

    use super::*;
    use crate::server::SafetyLabelStoreServer;
    use crate::testing::FakeLabels;

    async fn spawn_server(labels: FakeLabels) -> (String, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr: SocketAddr = listener.local_addr().unwrap();
        let server = SafetyLabelStoreServer::for_test(Arc::new(labels.into_store()));
        let handle = tokio::spawn(async move {
            Server::builder()
                .layer(GrpcZstdLayer)
                .add_service(server)
                .serve_with_incoming(TcpIncoming::from(listener))
                .await
                .unwrap();
        });
        (format!("http://{addr}"), handle)
    }

    fn pb_response(
        entries: &[(u64, &[(SafetyLabelType, f64)])],
        failed_ids: Vec<u64>,
    ) -> sls_pb::GetSafetyLabelsResponse {
        let results = entries
            .iter()
            .map(|&(tweet_id, labels)| {
                let labels = labels
                    .iter()
                    .map(|&(kind, score)| {
                        (
                            i32::from(kind),
                            sls_pb::SafetyLabel {
                                score: Some(score),
                                ..sls_pb::SafetyLabel::default()
                            },
                        )
                    })
                    .collect();
                (tweet_id, sls_pb::SafetyLabelMap { labels })
            })
            .collect::<HashMap<_, _>>();
        sls_pb::GetSafetyLabelsResponse {
            results,
            failed_ids,
        }
    }

    #[tokio::test]
    async fn loopback_probe_passes_over_zstd_ignoring_unmapped_labels() {
        let bounce = SafetyLabel {
            score: Some(OrderedFloat(0.9)),
            ..SafetyLabel::default()
        };
        let (canary, h1) = spawn_server(
            FakeLabels::default()
                .label(10, SafetyLabelType::BOUNCE, bounce.clone())
                .label(10, SafetyLabelType::DEPRECATED_LABEL_144, bounce.clone())
                .not_found(20),
        )
        .await;
        let (prod, h2) = spawn_server(
            FakeLabels::default()
                .label(10, SafetyLabelType::BOUNCE, bounce)
                .not_found(20),
        )
        .await;

        let summary = probe_once(
            Endpoint {
                addr: &canary,
                tls: TlsMode::Plaintext,
            },
            Endpoint {
                addr: &prod,
                tls: TlsMode::Plaintext,
            },
            &[10, 20],
        )
        .await
        .unwrap();
        assert!(summary.diffs.is_empty(), "{:?}", summary.diffs);
        assert_eq!(
            (
                summary.matched_tweets,
                summary.non_empty_tweets,
                summary.mapped_labels
            ),
            (2, 1, 1)
        );
        h1.abort();
        h2.abort();
    }

    #[test]
    fn compare_responses_flags_mismatch_failed_ids_and_all_empty() {
        let prod = pb_response(
            &[(10, &[(SafetyLabelType::BOUNCE, 0.9)]), (20, &[])],
            vec![],
        );

        let diff = compare_responses(
            &[10, 20],
            &pb_response(
                &[(10, &[(SafetyLabelType::BOUNCE, 0.5)]), (20, &[])],
                vec![],
            ),
            &prod,
        );
        assert!(
            diff.diffs
                .iter()
                .any(|d| d.contains("tweet 10") && d.contains("BOUNCE")),
            "{:?}",
            diff.diffs
        );

        let failed = compare_responses(
            &[10, 20],
            &pb_response(&[(10, &[(SafetyLabelType::BOUNCE, 0.9)])], vec![20]),
            &prod,
        );
        assert!(
            failed
                .diffs
                .iter()
                .any(|d| d.contains("failed_ids non-empty")),
            "{:?}",
            failed.diffs
        );

        let empty = pb_response(&[(20, &[])], vec![]);
        let sanity = compare_responses(&[20], &empty, &empty);
        assert!(
            sanity
                .diffs
                .iter()
                .any(|d| d.contains("sanity check failed")),
            "{:?}",
            sanity.diffs
        );
    }
}
