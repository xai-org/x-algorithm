// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 X.AI Corp.
use prost::bytes::{Buf, BufMut, Bytes, BytesMut};
use prost::encoding::{
    DecodeContext, WireType, encode_key, encode_varint, encoded_len_varint, message, skip_field,
};
use prost::{DecodeError, Message, Name};

use crate::ScoredCandidates;

const TOP_K_CANDIDATES_TAG: u32 = 1;
const CANDIDATES_TAG: u32 = 2;
const USER_ID_TAG: u32 = 1;
const CANDIDATE_TAG: u32 = 1;
const SCORE_TAG: u32 = 2;
const DATASET_TYPE_TAG: u32 = 4;
const TWEET_ID_TAG: u32 = 1;
const AUTHOR_ID_TAG: u32 = 2;

#[derive(Clone, PartialEq, Debug, Default)]
pub struct RetrieveTopKCandidatesResponse {
    pub top_k_candidates: Vec<ScoredCandidates>,
    pub encoded: Option<Bytes>,
}

impl RetrieveTopKCandidatesResponse {
    pub fn encoded_candidates(user_id: u64, candidates: &[(u64, u64, f32, u32)]) -> Self {
        let set_len = varint_field_len(user_id)
            + candidates
                .iter()
                .map(|c| delimited_len(candidate_len(c)))
                .sum::<usize>();
        let mut buf = BytesMut::with_capacity(delimited_len(set_len));
        encode_key(TOP_K_CANDIDATES_TAG, WireType::LengthDelimited, &mut buf);
        encode_varint(set_len as u64, &mut buf);
        put_varint_field(USER_ID_TAG, user_id, &mut buf);
        for candidate in candidates {
            let &(tweet_id, author_id, score, dataset_type) = candidate;
            encode_key(CANDIDATES_TAG, WireType::LengthDelimited, &mut buf);
            encode_varint(candidate_len(candidate) as u64, &mut buf);
            encode_key(CANDIDATE_TAG, WireType::LengthDelimited, &mut buf);
            encode_varint(tweet_len(tweet_id, author_id) as u64, &mut buf);
            put_varint_field(TWEET_ID_TAG, tweet_id, &mut buf);
            put_varint_field(AUTHOR_ID_TAG, author_id, &mut buf);
            if score != 0.0 {
                encode_key(SCORE_TAG, WireType::ThirtyTwoBit, &mut buf);
                buf.put_f32_le(score);
            }
            put_varint_field(DATASET_TYPE_TAG, u64::from(dataset_type), &mut buf);
        }
        debug_assert_eq!(buf.len(), delimited_len(set_len));
        Self {
            top_k_candidates: Vec::new(),
            encoded: Some(buf.freeze()),
        }
    }
}

fn varint_field_len(value: u64) -> usize {
    if value == 0 {
        0
    } else {
        1 + encoded_len_varint(value)
    }
}

fn put_varint_field(tag: u32, value: u64, buf: &mut BytesMut) {
    if value != 0 {
        encode_key(tag, WireType::Varint, buf);
        encode_varint(value, buf);
    }
}

fn delimited_len(len: usize) -> usize {
    1 + encoded_len_varint(len as u64) + len
}

fn tweet_len(tweet_id: u64, author_id: u64) -> usize {
    varint_field_len(tweet_id) + varint_field_len(author_id)
}

fn candidate_len(&(tweet_id, author_id, score, dataset_type): &(u64, u64, f32, u32)) -> usize {
    delimited_len(tweet_len(tweet_id, author_id))
        + if score != 0.0 { 5 } else { 0 }
        + varint_field_len(u64::from(dataset_type))
}

impl Message for RetrieveTopKCandidatesResponse {
    fn encode_raw(&self, buf: &mut impl BufMut) {
        debug_assert!(self.encoded.is_none() || self.top_k_candidates.is_empty());
        message::encode_repeated(TOP_K_CANDIDATES_TAG, &self.top_k_candidates, buf);
        if let Some(encoded) = &self.encoded {
            buf.put_slice(encoded);
        }
    }

    fn merge_field(
        &mut self,
        tag: u32,
        wire_type: WireType,
        buf: &mut impl Buf,
        ctx: DecodeContext,
    ) -> Result<(), DecodeError> {
        debug_assert!(self.encoded.is_none());
        if tag == TOP_K_CANDIDATES_TAG {
            message::merge_repeated(wire_type, &mut self.top_k_candidates, buf, ctx).map_err(
                |mut error| {
                    error.push(Self::NAME, "top_k_candidates");
                    error
                },
            )
        } else {
            skip_field(wire_type, tag, buf, ctx)
        }
    }

    fn encoded_len(&self) -> usize {
        message::encoded_len_repeated(TOP_K_CANDIDATES_TAG, &self.top_k_candidates)
            + self.encoded.as_ref().map_or(0, Bytes::len)
    }

    fn clear(&mut self) {
        self.top_k_candidates.clear();
        self.encoded = None;
    }
}

impl Name for RetrieveTopKCandidatesResponse {
    const NAME: &'static str = "RetrieveTopKCandidatesResponse";
    const PACKAGE: &'static str = "xai.recsys.v1";
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ScoredCandidate, TweetInfo};

    #[derive(Message)]
    struct Files {
        #[prost(message, repeated, tag = "1")]
        file: Vec<File>,
    }

    #[derive(Message)]
    struct File {
        #[prost(message, repeated, tag = "4")]
        message_type: Vec<Descriptor>,
    }

    #[derive(Message)]
    struct Descriptor {
        #[prost(string, tag = "1")]
        name: String,
        #[prost(bytes = "vec", repeated, tag = "2")]
        field: Vec<Vec<u8>>,
    }

    #[test]
    fn follows_the_compiled_proto() {
        let field_counts: Vec<_> = Files::decode(crate::FILE_DESCRIPTOR_SET)
            .unwrap()
            .file
            .iter()
            .flat_map(|file| &file.message_type)
            .filter(|message| message.name == RetrieveTopKCandidatesResponse::NAME)
            .map(|message| message.field.len())
            .collect();
        assert_eq!(field_counts, [1]);

        let candidates = [
            (0, 0, 0.0, 0),
            (1, 0, -0.0, 0),
            (0, 1, 1.0, 1),
            (127, 128, -1.5, 127),
            (16_383, 16_384, f32::MIN_POSITIVE, 128),
            (u64::MAX, u64::MAX, f32::MAX, u32::MAX),
            (1 << 63, 1 << 32, f32::INFINITY, 4),
            (7, 8, f32::NAN, 3),
        ];
        for user_id in [0, u64::MAX] {
            let structs = RetrieveTopKCandidatesResponse {
                top_k_candidates: vec![ScoredCandidates {
                    user_id,
                    candidates: candidates
                        .iter()
                        .map(
                            |&(tweet_id, author_id, score, dataset_type)| ScoredCandidate {
                                candidate: Some(TweetInfo {
                                    tweet_id,
                                    author_id,
                                    ..Default::default()
                                }),
                                score,
                                dataset_type,
                                ..Default::default()
                            },
                        )
                        .collect(),
                }],
                encoded: None,
            }
            .encode_to_vec();
            let direct = RetrieveTopKCandidatesResponse::encoded_candidates(user_id, &candidates);
            assert_eq!(direct.encoded_len(), structs.len());
            assert_eq!(direct.encode_to_vec(), structs);
            let decoded = RetrieveTopKCandidatesResponse::decode(structs.as_slice()).unwrap();
            assert_eq!(decoded.encode_to_vec(), structs);
        }
    }
}
