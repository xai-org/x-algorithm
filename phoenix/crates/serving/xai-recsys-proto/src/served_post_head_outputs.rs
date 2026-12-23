// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 X.AI Corp.
use prost::Message;
use std::collections::HashMap;

pub const WRITE_GUARD_MS: i64 = 1_000;

pub fn key(viewer_id: u64) -> String {
    format!("home_served_post_head_outputs_{viewer_id}")
}

#[derive(Clone, PartialEq, prost::Message)]
pub struct ServedPostHeadOutputsPage {
    #[prost(uint64, tag = "1")]
    pub prediction_id: u64,
    #[prost(int64, tag = "2")]
    pub served_ms: i64,
    #[prost(int64, tag = "3")]
    pub written_ms: i64,
    #[prost(string, tag = "4")]
    pub cluster: String,
    #[prost(uint32, repeated, tag = "5")]
    pub slots: Vec<u32>,
    #[prost(float, repeated, tag = "6")]
    pub seconds_per_unit: Vec<f32>,
    #[prost(fixed64, repeated, tag = "7")]
    pub post_ids: Vec<u64>,
    #[prost(float, repeated, tag = "8")]
    pub values: Vec<f32>,
}

pub fn layout_hash(cluster: &str, slots: &[u32], seconds_per_unit: &[f32]) -> u32 {
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(cluster.as_bytes());
    for (slot, scale) in slots.iter().zip(seconds_per_unit) {
        hasher.update(&slot.to_le_bytes());
        hasher.update(&scale.to_le_bytes());
    }
    hasher.finalize()
}

pub fn encode(page: &ServedPostHeadOutputsPage) -> Vec<u8> {
    page.encode_to_vec()
}

pub fn decode(member: &[u8]) -> Option<ServedPostHeadOutputsPage> {
    ServedPostHeadOutputsPage::decode(member).ok()
}

pub struct PostHeadOutputs<'a> {
    pub page: &'a ServedPostHeadOutputsPage,
    index: usize,
}

impl PostHeadOutputs<'_> {
    pub fn value(&self, slot: u32) -> Option<f32> {
        let column = self.page.slots.iter().position(|&s| s == slot)?;
        let value = self.page.values[self.index * self.page.slots.len() + column];
        (!value.is_nan()).then_some(value)
    }
}

pub struct ServedPostHeadOutputs {
    pages: Vec<ServedPostHeadOutputsPage>,
    by_row: HashMap<(u64, u64), (usize, usize)>,
}

impl ServedPostHeadOutputs {
    pub fn before_request(
        pages: impl IntoIterator<Item = ServedPostHeadOutputsPage>,
        request_ms: i64,
        window_ms: i64,
    ) -> Self {
        Self::new(pages, request_ms, window_ms, request_ms - WRITE_GUARD_MS)
    }

    pub fn at_ingestion(
        pages: impl IntoIterator<Item = ServedPostHeadOutputsPage>,
        now_ms: i64,
        window_ms: i64,
    ) -> Self {
        Self::new(pages, now_ms, window_ms, i64::MAX)
    }

    fn new(
        pages: impl IntoIterator<Item = ServedPostHeadOutputsPage>,
        request_ms: i64,
        window_ms: i64,
        written_by_ms: i64,
    ) -> Self {
        let pages: Vec<ServedPostHeadOutputsPage> = pages
            .into_iter()
            .filter(|page| {
                page.seconds_per_unit.len() == page.slots.len()
                    && page.values.len() == page.post_ids.len() * page.slots.len()
                    && page.written_ms <= written_by_ms
                    && (request_ms - window_ms..=request_ms).contains(&page.served_ms)
            })
            .collect();
        let by_row = pages
            .iter()
            .enumerate()
            .flat_map(|(p, page)| {
                let rows = page.post_ids.iter().enumerate();
                rows.map(move |(index, &post_id)| ((page.prediction_id, post_id), (p, index)))
            })
            .collect();
        Self { pages, by_row }
    }

    pub fn has_page(&self, prediction_id: u64) -> bool {
        self.pages
            .iter()
            .any(|page| page.prediction_id == prediction_id)
    }

    pub fn lookup(&self, prediction_id: u64, post_id: u64) -> Option<PostHeadOutputs<'_>> {
        let &(page, index) = self.by_row.get(&(prediction_id, post_id))?;
        Some(PostHeadOutputs {
            page: &self.pages[page],
            index,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REQUEST_MS: i64 = 1_800_000_000_000;
    const DAY_MS: i64 = 86_400_000;

    fn page(
        prediction_id: u64,
        served_ms: i64,
        post_id: u64,
        value: f32,
    ) -> ServedPostHeadOutputsPage {
        ServedPostHeadOutputsPage {
            prediction_id,
            served_ms,
            written_ms: served_ms + 50,
            cluster: "Experiment23Fou".to_string(),
            slots: vec![4, 7],
            seconds_per_unit: vec![300.0, 1800.0],
            post_ids: vec![post_id],
            values: vec![value, f32::NAN],
        }
    }

    fn value(outputs: &ServedPostHeadOutputs, prediction_id: u64, post_id: u64) -> Option<f32> {
        outputs.lookup(prediction_id, post_id)?.value(4)
    }

    #[test]
    fn the_hash_of_a_fixed_layout_does_not_change() {
        let hash = layout_hash(
            "Experiment23Fou",
            &[4, 5, 6, 7],
            &[300.0, 300.0, 600.0, 1800.0],
        );
        assert_eq!(hash, 3_948_223_777);
        let rescaled = layout_hash(
            "Experiment23Fou",
            &[4, 5, 6, 7],
            &[300.0, 300.0, 600.0, 900.0],
        );
        assert_ne!(rescaled, hash);
    }

    #[test]
    fn a_row_takes_only_the_page_of_its_prediction_id() {
        let outputs = ServedPostHeadOutputs::before_request(
            [
                page(1, REQUEST_MS - 60_000, 11, 0.1),
                page(2, REQUEST_MS - 30_000, 11, 0.2),
            ],
            REQUEST_MS,
            DAY_MS,
        );
        assert_eq!(value(&outputs, 1, 11), Some(0.1));
        assert_eq!(value(&outputs, 2, 11), Some(0.2));
        assert_eq!(value(&outputs, 3, 11), None);
        assert_eq!(value(&outputs, 1, 12), None);
        assert!(outputs.has_page(1) && !outputs.has_page(3));
        let post = outputs.lookup(1, 11).unwrap();
        assert_eq!(post.value(7), None);
        assert_eq!(post.value(5), None);
    }

    #[test]
    fn only_decodable_pages_written_before_the_request_and_inside_the_window_count() {
        let mut late = page(2, REQUEST_MS - 5_000, 2, 0.2);
        late.written_ms = REQUEST_MS - WRITE_GUARD_MS + 1;
        let mut malformed = page(7, REQUEST_MS - 60_000, 7, 0.7);
        malformed.values.pop();
        let mut stored: Vec<Vec<u8>> = [
            page(1, REQUEST_MS - DAY_MS - 1, 1, 0.1),
            late,
            page(3, REQUEST_MS + 1, 3, 0.3),
            page(4, REQUEST_MS - 60_000, 4, 0.4),
            malformed,
        ]
        .iter()
        .map(encode)
        .collect();
        stored.push(b"not a page".to_vec());
        stored.push(encode(&page(6, REQUEST_MS - 60_000, 6, 0.6))[..12].to_vec());
        assert!(decode(&stored[5]).is_none());
        let pages: Vec<_> = stored.iter().filter_map(|member| decode(member)).collect();
        let outputs = ServedPostHeadOutputs::before_request(pages.clone(), REQUEST_MS, DAY_MS);
        assert_eq!(value(&outputs, 4, 4), Some(0.4));
        for id in [1, 2, 3, 6, 7] {
            assert_eq!(value(&outputs, id, id), None, "page {id}");
        }
        let ingested = ServedPostHeadOutputs::at_ingestion(pages, REQUEST_MS, DAY_MS);
        assert_eq!(value(&ingested, 2, 2), Some(0.2));
        assert_eq!(value(&ingested, 4, 4), Some(0.4));
        for id in [1, 3, 6, 7] {
            assert_eq!(value(&ingested, id, id), None, "page {id}");
        }
    }
}
