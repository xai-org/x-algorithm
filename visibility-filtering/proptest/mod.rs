use futures::FutureExt;
use std::env;
use std::fmt::Debug;
use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::thread::Result as ThreadResult;

pub(crate) mod batch_invariance;
pub(crate) mod codecs;
pub(crate) mod fault_injection;
pub(crate) mod policy_fold;
pub(crate) mod world;

pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub(crate) fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    pub(crate) fn range_usize(&mut self, lo: usize, hi_inclusive: usize) -> usize {
        lo + self.next_usize(hi_inclusive - lo + 1)
    }

    pub(crate) fn bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    pub(crate) fn weighted(&mut self, num: usize, den: usize) -> bool {
        self.next_usize(den) < num
    }

    pub(crate) fn choose<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.next_usize(items.len())]
    }

    pub(crate) fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }

    pub(crate) fn i64_edge(&mut self) -> i64 {
        match self.next_usize(8) {
            0 => 0,
            1 => 1,
            2 => -1,
            3 => i64::MIN,
            4 => i64::MAX,
            5 => 1i64 << 40,
            _ => self.next_u64().cast_signed(),
        }
    }

    pub(crate) fn string(&mut self, max_len: usize) -> String {
        const PARTS: &[&str] = &["a", "US", "DE", "_", "0", " ", "\u{00e9}", "\u{1f680}"];
        let len = self.next_usize(max_len + 1);
        let mut out = String::new();
        for _ in 0..len {
            out.push_str(self.choose(PARTS));
        }
        out
    }

    pub(crate) fn bytes(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.next_usize(max_len + 1);
        (0..len).map(|_| self.next_u64() as u8).collect()
    }
}

pub(crate) fn prop_cases(default_cases: usize) -> usize {
    env::var("VF_PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default_cases)
}

pub(crate) fn prop_seed(name: &str) -> u64 {
    if let Ok(seed) = env::var("VF_PROPTEST_SEED")
        && let Ok(parsed) = seed.parse::<u64>()
    {
        return parsed;
    }
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in name.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

pub(crate) trait Shrink: Clone + Debug {
    fn shrink(&self) -> Vec<Self>;
}

pub(crate) fn shrink_bytes(bytes: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    if bytes.is_empty() {
        return out;
    }
    out.push(Vec::new());
    if bytes.len() > 1 {
        let mid = bytes.len() / 2;
        out.push(bytes[..mid].to_vec());
        out.push(bytes[mid..].to_vec());
    }
    for i in 0..bytes.len() {
        let mut without = Vec::with_capacity(bytes.len() - 1);
        without.extend_from_slice(&bytes[..i]);
        without.extend_from_slice(&bytes[i + 1..]);
        out.push(without);
    }
    for i in 0..bytes.len() {
        if bytes[i] != 0 {
            let mut zeroed = bytes.to_vec();
            zeroed[i] = 0;
            out.push(zeroed);
        }
    }
    out
}

pub(crate) fn shrink_vec<T: Clone>(items: &[T], min_len: usize) -> Vec<Vec<T>> {
    let mut out = Vec::new();
    if items.len() <= min_len {
        return out;
    }
    if min_len == 0 {
        out.push(Vec::new());
    }
    if items.len() > min_len + 1 {
        let mid = (items.len() / 2).max(min_len);
        out.push(items[..mid].to_vec());
        if items.len() - mid >= min_len {
            out.push(items[mid..].to_vec());
        }
    }
    for i in 0..items.len() {
        let mut without = Vec::with_capacity(items.len() - 1);
        without.extend_from_slice(&items[..i]);
        without.extend_from_slice(&items[i + 1..]);
        out.push(without);
    }
    out
}

fn unwind_result(result: ThreadResult<Result<(), String>>) -> Result<(), String> {
    match result {
        Ok(res) => res,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("non-string panic");
            Err(format!("panicked: {msg}"))
        }
    }
}

fn run_check<T>(check: &impl Fn(&T) -> Result<(), String>, input: &T) -> Result<(), String> {
    unwind_result(catch_unwind(AssertUnwindSafe(|| check(input))))
}

async fn run_async_check<T, F, Fut>(check: &F, input: T) -> Result<(), String>
where
    F: Fn(T) -> Fut,
    Fut: Future<Output = Result<(), String>>,
{
    unwind_result(
        AssertUnwindSafe(async move { check(input).await })
            .catch_unwind()
            .await,
    )
}

pub(crate) fn check_prop<T: Shrink>(
    name: &str,
    default_cases: usize,
    mut generate: impl FnMut(&mut Rng) -> T,
    check: impl Fn(&T) -> Result<(), String>,
) {
    let cases = prop_cases(default_cases);
    let base_seed = prop_seed(name);
    for case in 0..cases {
        let seed = base_seed.wrapping_add(case as u64);
        let mut rng = Rng::new(seed);
        let input = generate(&mut rng);
        if let Err(mut failure) = run_check(&check, &input) {
            let mut current = input;
            let mut steps = 0usize;
            for _ in 0..400 {
                let mut shrunk = false;
                for candidate in current.shrink() {
                    if let Err(err) = run_check(&check, &candidate) {
                        current = candidate;
                        failure = err;
                        steps += 1;
                        shrunk = true;
                        break;
                    }
                }
                if !shrunk {
                    break;
                }
            }
            panic!(
                "property `{name}` failed on case {case}/{cases} (seed={seed}, shrunk {steps} steps)\n\
                 minimal input:\n{current:#?}\n\
                 reason: {failure}"
            );
        }
    }
}

pub(crate) async fn check_async_prop<T, F, Fut>(
    name: &str,
    default_cases: usize,
    mut generate: impl FnMut(&mut Rng) -> T,
    check: F,
) where
    T: Shrink,
    F: Fn(T) -> Fut,
    Fut: Future<Output = Result<(), String>>,
{
    let cases = prop_cases(default_cases);
    let base_seed = prop_seed(name);
    for case in 0..cases {
        let seed = base_seed.wrapping_add(case as u64);
        let mut rng = Rng::new(seed);
        let input = generate(&mut rng);
        if let Err(mut failure) = run_async_check(&check, input.clone()).await {
            let mut current = input;
            let mut steps = 0usize;
            for _ in 0..300 {
                let mut shrunk = false;
                for candidate in current.shrink() {
                    if let Err(err) = run_async_check(&check, candidate.clone()).await {
                        current = candidate;
                        failure = err;
                        steps += 1;
                        shrunk = true;
                        break;
                    }
                }
                if !shrunk {
                    break;
                }
            }
            panic!(
                "property `{name}` failed on case {case}/{cases} (seed={seed}, shrunk {steps} steps)\n\
                 minimal input:\n{current:#?}\n\
                 reason: {failure}"
            );
        }
    }
}
