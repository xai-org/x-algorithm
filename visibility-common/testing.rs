use std::fmt;
use std::sync::{Mutex, PoisonError};

use xai_stats_receiver::{HistogramBuckets, StatsReceiverExt};

use crate::metrics::Kind;

#[derive(Clone, Debug, PartialEq)]
pub struct Recorded {
    pub kind: Kind,
    pub name: String,
    pub labels: Vec<(String, String)>,
    pub value: f64,
}

impl Recorded {
    pub fn label(&self, key: &str) -> Option<&str> {
        self.labels
            .iter()
            .find(|(label, _)| label == key)
            .map(|(_, value)| value.as_str())
    }
}

impl fmt::Display for Recorded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let labels: Vec<String> = self
            .labels
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        write!(f, "{}{{{}}} {}", self.name, labels.join(","), self.value)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum SampleValue {
    Counter(u64),
    Histogram(f64),
    Gauge(f64),
}

impl SampleValue {
    fn kind(self) -> Kind {
        match self {
            Self::Counter(_) => Kind::Counter,
            Self::Histogram(_) => Kind::Histogram,
            Self::Gauge(_) => Kind::Gauge,
        }
    }

    fn op(self) -> &'static str {
        match self {
            Self::Counter(_) => "incr",
            Self::Histogram(_) => "observe_vm",
            Self::Gauge(_) => "gauge",
        }
    }

    fn as_f64(self) -> f64 {
        match self {
            Self::Counter(n) => n as f64,
            Self::Histogram(v) | Self::Gauge(v) => v,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Sample {
    name: String,
    labels: Vec<(String, String)>,
    value: SampleValue,
}

impl Sample {
    fn to_recorded(&self) -> Recorded {
        Recorded {
            kind: self.value.kind(),
            name: self.name.clone(),
            labels: self.labels.clone(),
            value: self.value.as_f64(),
        }
    }

    fn matches(&self, name: &str, labels: &[(&str, &str)]) -> bool {
        self.name == name
            && self.labels.len() == labels.len()
            && self
                .labels
                .iter()
                .zip(labels)
                .all(|((k, v), &(ek, ev))| k == ek && v == ev)
    }

    fn series_key(&self) -> String {
        let mut key = String::from(self.value.op());
        key.push(' ');
        key.push_str(&self.name);
        for (k, v) in &self.labels {
            key.push('|');
            key.push_str(k);
            key.push('=');
            key.push_str(v);
        }
        key
    }
}

type ValidateFn = Box<dyn Fn(&str, Kind, &[(&str, &str)]) + Send + Sync>;

#[derive(Default)]
pub struct Recording {
    samples: Mutex<Vec<Sample>>,
    validate: Option<ValidateFn>,
}

impl Recording {
    pub fn with_validator(
        validate: impl Fn(&str, Kind, &[(&str, &str)]) + Send + Sync + 'static,
    ) -> Self {
        Self {
            samples: Mutex::new(Vec::new()),
            validate: Some(Box::new(validate)),
        }
    }

    pub fn take(&self, name: &str) -> Vec<Recorded> {
        let mut recorded = self.samples.lock().unwrap_or_else(PoisonError::into_inner);
        let (taken, kept): (Vec<_>, Vec<_>) =
            recorded.drain(..).partition(|sample| sample.name == name);
        *recorded = kept;
        taken.iter().map(Sample::to_recorded).collect()
    }

    pub fn take_rendered(&self, name: &str) -> Vec<String> {
        self.take(name).iter().map(ToString::to_string).collect()
    }

    pub fn snapshot(&self) -> Vec<Recorded> {
        self.samples
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(Sample::to_recorded)
            .collect()
    }

    pub fn count(&self, name: &str, labels: &[(&str, &str)]) -> u64 {
        self.samples
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter_map(|sample| match sample.value {
                SampleValue::Counter(n) if sample.matches(name, labels) => Some(n),
                SampleValue::Counter(_) | SampleValue::Histogram(_) | SampleValue::Gauge(_) => None,
            })
            .sum()
    }

    pub fn vm_observations(&self, name: &str, labels: &[(&str, &str)]) -> Vec<f64> {
        self.samples
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter_map(|sample| match sample.value {
                SampleValue::Histogram(v) if sample.matches(name, labels) => Some(v),
                SampleValue::Counter(_) | SampleValue::Histogram(_) | SampleValue::Gauge(_) => None,
            })
            .collect()
    }

    pub fn series(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .samples
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(Sample::series_key)
            .collect();
        out.sort();
        out.dedup();
        out
    }

    fn push(&self, name: &str, scopes: &[(&str, &str)], value: SampleValue) {
        if let Some(validate) = &self.validate {
            validate(name, value.kind(), scopes);
        }
        self.samples
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Sample {
                name: name.to_owned(),
                labels: scopes
                    .iter()
                    .map(|&(key, value)| (key.to_owned(), value.to_owned()))
                    .collect(),
                value,
            });
    }
}

impl StatsReceiverExt for Recording {
    fn incr(&self, name: &str, scopes: &[(&str, &str)], count: u64) {
        self.push(name, scopes, SampleValue::Counter(count));
    }

    #[expect(
        clippy::panic,
        reason = "test double enforces vmrange buckets across Visibility services"
    )]
    fn observe(&self, name: &str, _: &[(&str, &str)], _: f64, _: HistogramBuckets) {
        panic!("{name} records fixed buckets; histograms must record vmrange buckets");
    }

    #[expect(
        clippy::panic,
        reason = "test double enforces vmrange buckets across Visibility services"
    )]
    fn observe_expo(&self, name: &str, _: &[(&str, &str)], _: f64) {
        panic!("{name} records exponential buckets; histograms must record vmrange buckets");
    }

    fn observe_vm(&self, name: &str, scopes: &[(&str, &str)], value: f64) {
        self.push(name, scopes, SampleValue::Histogram(value));
    }

    fn gauge(&self, name: &str, scopes: &[(&str, &str)], value: f64) {
        self.push(name, scopes, SampleValue::Gauge(value));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_counters_gauges_and_vmrange_histograms() {
        let recording = Recording::default();
        recording.incr("reqs", &[("outcome", "success")], 2);
        recording.incr("reqs", &[("outcome", "success")], 3);
        recording.observe_vm("latency_ms", &[("rpc", "gsl")], 12.5);
        recording.observe_vm("latency_ms", &[("rpc", "gsl")], 20.0);
        recording.gauge("lag", &[], 3.0);

        assert_eq!(recording.count("reqs", &[("outcome", "success")]), 5);
        assert_eq!(recording.count("reqs", &[("outcome", "failure")]), 0);
        assert_eq!(
            recording.vm_observations("latency_ms", &[("rpc", "gsl")]),
            vec![12.5, 20.0]
        );
        assert_eq!(
            recording.series(),
            [
                "gauge lag",
                "incr reqs|outcome=success",
                "observe_vm latency_ms|rpc=gsl",
            ]
        );

        let reqs = recording.take("reqs");
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].kind, Kind::Counter);
        assert_eq!(reqs[0].label("outcome"), Some("success"));
        assert_eq!(reqs[0].label("missing"), None);
        assert_eq!(reqs[0].to_string(), "reqs{outcome=success} 2");
        assert!(recording.take("reqs").is_empty());

        assert_eq!(
            recording.take_rendered("latency_ms"),
            ["latency_ms{rpc=gsl} 12.5", "latency_ms{rpc=gsl} 20"]
        );
        assert_eq!(recording.take_rendered("lag"), ["lag{} 3"]);
    }

    #[test]
    #[should_panic(expected = "vmrange buckets")]
    fn fixed_bucket_histogram_panics() {
        let recording = Recording::default();
        recording.observe("bad", &[], 1.0, HistogramBuckets::Bucket0To1);
    }

    #[test]
    #[should_panic(expected = "vmrange buckets")]
    fn exponential_bucket_histogram_panics() {
        let recording = Recording::default();
        recording.observe_expo("bad", &[], 1.0);
    }

    #[test]
    #[should_panic(expected = "undeclared")]
    fn validator_rejects_undeclared_samples() {
        let recording = Recording::with_validator(|name, kind, _| {
            assert!(
                name == "allowed" && kind == Kind::Counter,
                "undeclared metric {name} ({kind:?})"
            );
        });
        recording.incr("allowed", &[], 1);
        recording.observe_vm("allowed", &[], 1.0);
    }
}
