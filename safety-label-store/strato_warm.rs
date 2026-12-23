use thrift::protocol::{TInputProtocol, TType};
use tonic::async_trait;
use xai_strato::strato_thrift::{strato_decode, MValProtocol, StratoRead, StratoResult};
use xai_strato::{encode, Bytes, StratoGrpc};

use crate::remote::WarmFetcher;

const FETCH: &str = "fetch";
const WARM_COLUMN_PATH: &str = "visibility/baseTweetSafetyLabelMap";

pub(crate) struct StratoWarmFetcher(pub(crate) StratoGrpc);

#[async_trait]
impl WarmFetcher for StratoWarmFetcher {
    async fn fetch(&self, ids: &[u64]) -> usize {
        let calls = ids
            .iter()
            .map(|id| (WARM_COLUMN_PATH, FETCH, [encode(&(id.cast_signed(), ()))]))
            .collect();
        let answers = self.0.batch_call(calls, None).await;
        failed_keys(ids.len(), &answers)
    }
}

fn failed_keys<E>(asked: usize, answers: &[Result<Bytes, E>]) -> usize {
    let fetched = answers
        .iter()
        .filter(|answer| {
            let reply = answer.as_deref().map(strato_decode::<SkippedLabelMap>);
            matches!(reply, Ok(Ok(StratoResult::Ok { .. })))
        })
        .count();
    asked.saturating_sub(fetched)
}

struct SkippedLabelMap;

impl StratoRead for SkippedLabelMap {
    fn read(proto: &mut MValProtocol<'_>) -> thrift::Result<Self> {
        proto.skip(TType::Struct)?;
        Ok(Self)
    }
}

#[cfg(test)]
pub(crate) fn fuzz_decode(bytes: &[u8]) {
    drop(strato_decode::<SkippedLabelMap>(bytes));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found_struct_with_bool() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&[0x0C, 0x00, 0x04]);
        bytes.extend_from_slice(&[0x0C, 0x09, 0xFC]);
        bytes.extend_from_slice(&[0x0C, 0x00, 0x76]);
        bytes.extend_from_slice(&[0x0C, 0x69, 0x14]);
        bytes.extend_from_slice(&[0x02, 0x00, 0x01, 0x01, 0x00]);
        bytes.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
        bytes
    }

    fn no_row() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&[0x0C, 0x00, 0x04]);
        bytes.extend_from_slice(&[0x0C, 0x09, 0xFC]);
        bytes.extend_from_slice(&[0x0C, 0x00, 0x76]);
        bytes.extend_from_slice(&[0x01, 0x23, 0x58]);
        bytes.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
        bytes
    }

    fn strato_error(code: i32, reason: &str) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&[0x0C, 0x00, 0x04]);
        bytes.extend_from_slice(&[0x0C, 0x11, 0x45]);
        bytes.extend_from_slice(&[0x08, 0xAD, 0xED]);
        bytes.extend_from_slice(&code.to_be_bytes());
        bytes.extend_from_slice(&[0x0B, 0x92, 0x44]);
        bytes.extend_from_slice(&(reason.len() as i32).to_be_bytes());
        bytes.extend_from_slice(reason.as_bytes());
        bytes.extend_from_slice(&[0x00, 0x00, 0x00]);
        bytes
    }

    #[test]
    fn a_failed_call_a_column_error_and_an_unanswered_key_count_as_failed() {
        let label_map = found_struct_with_bool();
        let answered = || -> Vec<Result<Bytes, &'static str>> {
            vec![Ok(label_map.clone().into()), Ok(no_row().into())]
        };
        assert_eq!(failed_keys(2, &answered()), 0);
        assert_eq!(failed_keys(3, &answered()), 1);
        let mut failed = answered();
        failed.push(Err("unavailable"));
        failed.push(Ok(strato_error(5, "column failed").into()));
        assert_eq!(failed_keys(4, &failed), 2);
    }

    #[test]
    fn corrupt_or_truncated_reply_counts_as_failed() {
        let valid = found_struct_with_bool();
        let truncated = valid[..valid.len() / 2].to_vec();
        let answers: Vec<Result<Bytes, &'static str>> =
            vec![Ok(truncated.into()), Ok(Bytes::from_static(&[0xFF, 0x00]))];
        assert_eq!(failed_keys(2, &answers), 2);
    }
}
