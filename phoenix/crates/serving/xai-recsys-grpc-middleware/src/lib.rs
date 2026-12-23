// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 X.AI Corp.
pub mod admission;
pub mod compression;
pub mod latency;

use std::time::Duration;

use tonic::Request;

pub use admission::{AdmissionConfig, AdmissionController, AdmissionEtaModel};
pub use compression::GrpcCompressionService;
pub use latency::GrpcServerLatencyService;

pub fn latency_buckets_ms() -> Vec<f64> {
    vec![
        1.0, 2.0, 4.0, 7.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 115.0,
        130.0, 150.0, 175.0, 200.0, 225.0, 250.0, 350.0, 500.0, 1000.0, 2500.0, 10000.0,
    ]
}

pub fn grpc_status_label(code: tonic::Code) -> &'static str {
    match code {
        tonic::Code::Ok => "ok",
        tonic::Code::Cancelled => "cancelled",
        tonic::Code::Unknown => "unknown",
        tonic::Code::InvalidArgument => "invalid_argument",
        tonic::Code::DeadlineExceeded => "deadline_exceeded",
        tonic::Code::NotFound => "not_found",
        tonic::Code::AlreadyExists => "already_exists",
        tonic::Code::PermissionDenied => "permission_denied",
        tonic::Code::ResourceExhausted => "resource_exhausted",
        tonic::Code::FailedPrecondition => "failed_precondition",
        tonic::Code::Aborted => "aborted",
        tonic::Code::OutOfRange => "out_of_range",
        tonic::Code::Unimplemented => "unimplemented",
        tonic::Code::Internal => "internal",
        tonic::Code::Unavailable => "unavailable",
        tonic::Code::DataLoss => "data_loss",
        tonic::Code::Unauthenticated => "unauthenticated",
    }
}

pub fn extract_grpc_timeout<T>(request: &Request<T>) -> Option<Duration> {
    let raw = request.metadata().get("grpc-timeout")?.to_str().ok()?;
    let (value, unit) = raw.split_at(raw.len().checked_sub(1)?);
    let n: u64 = value.parse().ok()?;
    let d = match unit {
        "H" => Duration::from_secs(n.checked_mul(3600)?),
        "M" => Duration::from_secs(n.checked_mul(60)?),
        "S" => Duration::from_secs(n),
        "m" => Duration::from_millis(n),
        "u" => Duration::from_micros(n),
        "n" => Duration::from_nanos(n),
        _ => return None,
    };
    Some(d)
}

pub fn remaining_deadline_budget_us(
    grpc_timeout: Option<Duration>,
    fallback_budget_us: Option<u64>,
    elapsed_us: u64,
) -> Option<u64> {
    grpc_timeout
        .map(|t| t.as_micros() as u64)
        .or(fallback_budget_us)
        .map(|budget| budget.saturating_sub(elapsed_us))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_grpc_timeout_units_and_rejects_malformed_values() {
        for (raw, expected) in [
            ("2H", Some(Duration::from_secs(7200))),
            ("3M", Some(Duration::from_secs(180))),
            ("5S", Some(Duration::from_secs(5))),
            ("250m", Some(Duration::from_millis(250))),
            ("1500u", Some(Duration::from_micros(1500))),
            ("500n", Some(Duration::from_nanos(500))),
            ("", None),
            ("m", None),
            ("10x", None),
            ("-5m", None),
        ] {
            let mut req = Request::new(());
            req.metadata_mut()
                .insert("grpc-timeout", raw.parse().unwrap());
            assert_eq!(extract_grpc_timeout(&req), expected, "raw={raw:?}");
        }
        assert_eq!(extract_grpc_timeout(&Request::new(())), None);
    }

    #[test]
    fn remaining_budget_prefers_grpc_timeout_over_fallback() {
        assert_eq!(
            remaining_deadline_budget_us(Some(Duration::from_millis(100)), Some(500_000), 20_000),
            Some(80_000)
        );
        assert_eq!(
            remaining_deadline_budget_us(None, Some(500_000), 20_000),
            Some(480_000)
        );
        assert_eq!(remaining_deadline_budget_us(None, None, 20_000), None);
        assert_eq!(
            remaining_deadline_budget_us(Some(Duration::from_millis(10)), None, 50_000),
            Some(0)
        );
    }
}
