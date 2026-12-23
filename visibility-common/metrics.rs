use std::fmt;
use std::marker::PhantomData;

use xai_stats_receiver::StatsReceiverExt;

pub const MAX_LABELS: usize = 11;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Counter,
    Histogram,
    Gauge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Family {
    pub name: &'static str,
    pub kind: Kind,
    pub labels: &'static [&'static str],
    pub scope_labels: &'static [&'static str],
}

impl Family {
    pub const fn new(
        name: &'static str,
        kind: Kind,
        labels: &'static [&'static str],
        scope_labels: &'static [&'static str],
    ) -> Self {
        assert!(labels.len() + scope_labels.len() <= MAX_LABELS);
        Self {
            name,
            kind,
            labels,
            scope_labels,
        }
    }

    pub fn all_labels(&self) -> impl Iterator<Item = &'static str> {
        self.labels.iter().chain(self.scope_labels).copied()
    }

    pub fn matches(&self, name: &str, kind: Kind, scopes: &[(&str, &str)]) -> bool {
        self.name == name
            && self.kind == kind
            && self.labels.len() + self.scope_labels.len() == scopes.len()
            && self
                .all_labels()
                .zip(scopes)
                .all(|(declared, &(key, _))| declared == key)
    }
}

impl fmt::Display for Family {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name)?;
        match self.kind {
            Kind::Counter => write!(f, " counter")?,
            Kind::Histogram => write!(f, " histogram:vm")?,
            Kind::Gauge => write!(f, " gauge")?,
        }
        for key in self.labels {
            write!(f, " {key}")?;
        }
        for key in self.scope_labels {
            write!(f, " +{key}")?;
        }
        writeln!(f)
    }
}

pub struct Plain;

pub struct Counter<const N: usize, S = Plain> {
    pub family: Family,
    scope: PhantomData<S>,
}

pub struct Histogram<const N: usize, S = Plain> {
    pub family: Family,
    scope: PhantomData<S>,
}

pub struct Gauge<const N: usize> {
    pub family: Family,
}

impl<const N: usize, S> Counter<N, S> {
    pub const fn scoped(
        name: &'static str,
        labels: &'static [&'static str; N],
        scope_labels: &'static [&'static str],
    ) -> Self {
        Self {
            family: Family::new(name, Kind::Counter, labels, scope_labels),
            scope: PhantomData,
        }
    }
}

impl<const N: usize> Counter<N, Plain> {
    pub const fn new(name: &'static str, labels: &'static [&'static str; N]) -> Self {
        Self::scoped(name, labels, &[])
    }
}

impl<const N: usize, S> Histogram<N, S> {
    pub const fn scoped(
        name: &'static str,
        labels: &'static [&'static str; N],
        scope_labels: &'static [&'static str],
    ) -> Self {
        Self {
            family: Family::new(name, Kind::Histogram, labels, scope_labels),
            scope: PhantomData,
        }
    }
}

impl<const N: usize> Histogram<N, Plain> {
    pub const fn new(name: &'static str, labels: &'static [&'static str; N]) -> Self {
        Self::scoped(name, labels, &[])
    }
}

impl<const N: usize> Gauge<N> {
    pub const fn new(name: &'static str, labels: &'static [&'static str; N]) -> Self {
        Self {
            family: Family::new(name, Kind::Gauge, labels, &[]),
        }
    }
}

pub fn count<const N: usize, S>(
    sink: &dyn StatsReceiverExt,
    family: &Counter<N, S>,
    own: [&str; N],
    scope: &[&str],
    n: u64,
) {
    if n > 0 {
        emit(sink, &family.family, &own, scope, |sink, name, pairs| {
            sink.incr(name, pairs, n);
        });
    }
}

pub fn observe<const N: usize, S>(
    sink: &dyn StatsReceiverExt,
    family: &Histogram<N, S>,
    own: [&str; N],
    scope: &[&str],
    value: f64,
) {
    emit(sink, &family.family, &own, scope, |sink, name, pairs| {
        sink.observe_vm(name, pairs, value);
    });
}

pub fn set<const N: usize>(
    sink: &dyn StatsReceiverExt,
    family: &Gauge<N>,
    own: [&str; N],
    value: f64,
) {
    emit(sink, &family.family, &own, &[], |sink, name, pairs| {
        sink.gauge(name, pairs, value);
    });
}

fn emit(
    sink: &dyn StatsReceiverExt,
    family: &Family,
    own: &[&str],
    scope: &[&str],
    record: impl FnOnce(&dyn StatsReceiverExt, &str, &[(&str, &str)]),
) {
    let mut pairs = [("", ""); MAX_LABELS];
    let mut len = 0;
    for (pair, (key, &value)) in pairs
        .iter_mut()
        .zip(family.all_labels().zip(own.iter().chain(scope)))
    {
        *pair = (key, value);
        len += 1;
    }
    record(sink, family.name, pairs.get(..len).unwrap_or_default());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Recording;

    #[test]
    fn renders_and_matches_plain_and_scoped_families() {
        struct ByRpc;
        const REQS: Counter<1, ByRpc> = Counter::scoped("svc_reqs", &["outcome"], &["rpc"]);
        const LAT: Histogram<0> = Histogram::new("svc_lat_ms", &[]);
        const HEALTH: Gauge<1> = Gauge::new("svc_health", &["tier"]);

        assert_eq!(REQS.family.to_string(), "svc_reqs counter outcome +rpc\n");
        assert_eq!(LAT.family.to_string(), "svc_lat_ms histogram:vm\n");
        assert_eq!(HEALTH.family.to_string(), "svc_health gauge tier\n");

        assert!(REQS.family.matches(
            "svc_reqs",
            Kind::Counter,
            &[("outcome", "ok"), ("rpc", "get")]
        ));
        assert!(!REQS.family.matches(
            "svc_reqs",
            Kind::Histogram,
            &[("outcome", "ok"), ("rpc", "get")]
        ));
        assert!(!REQS
            .family
            .matches("svc_reqs", Kind::Counter, &[("outcome", "ok")]));

        let recording = Recording::default();
        count(&recording, &REQS, ["ok"], &["get"], 0);
        count(&recording, &REQS, ["ok"], &["get"], 3);
        observe(&recording, &LAT, [], &[], 4.5);
        set(&recording, &HEALTH, ["l1"], 1.0);

        assert_eq!(
            recording.take_rendered("svc_reqs"),
            ["svc_reqs{outcome=ok,rpc=get} 3"]
        );
        assert_eq!(recording.take_rendered("svc_lat_ms"), ["svc_lat_ms{} 4.5"]);
        assert_eq!(
            recording.take_rendered("svc_health"),
            ["svc_health{tier=l1} 1"]
        );
    }
}
