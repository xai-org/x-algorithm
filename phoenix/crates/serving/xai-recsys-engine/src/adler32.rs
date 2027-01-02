// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 X.AI Corp.
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::PyResult;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use simd_adler32::adler32;

const PARALLEL_ADLER32_CHUNKS: usize = 128;
const CACHE_BLOCK_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FloatDtype {
    Bf16,
    F16,
    F32,
    F64,
}

impl FloatDtype {
    fn parse(name: &str) -> Result<Self, String> {
        match name {
            "bfloat16" | "bf16" => Ok(Self::Bf16),
            "float16" | "f16" => Ok(Self::F16),
            "float32" | "f32" => Ok(Self::F32),
            "float64" | "f64" => Ok(Self::F64),
            other => Err(format!(
                "unsupported float dtype '{other}' (expected bfloat16, float16, float32, or float64)"
            )),
        }
    }

    fn byte_size(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

fn slice_has_nonfinite(bytes: &[u8], dtype: FloatDtype) -> bool {
    match dtype {
        FloatDtype::Bf16 => {
            const EXP_MASK: u16 = 0x7F80;
            let (blocks, rem) = bytes.as_chunks::<64>();
            for block in blocks {
                let mut bad = false;
                for &pair in block.as_chunks::<2>().0 {
                    bad |= (u16::from_ne_bytes(pair) & EXP_MASK) == EXP_MASK;
                }
                if bad {
                    return true;
                }
            }
            rem.as_chunks::<2>()
                .0
                .iter()
                .any(|&pair| (u16::from_ne_bytes(pair) & EXP_MASK) == EXP_MASK)
        }
        FloatDtype::F16 => {
            const EXP_MASK: u16 = 0x7C00;
            let (blocks, rem) = bytes.as_chunks::<64>();
            for block in blocks {
                let mut bad = false;
                for &pair in block.as_chunks::<2>().0 {
                    bad |= (u16::from_ne_bytes(pair) & EXP_MASK) == EXP_MASK;
                }
                if bad {
                    return true;
                }
            }
            rem.as_chunks::<2>()
                .0
                .iter()
                .any(|&pair| (u16::from_ne_bytes(pair) & EXP_MASK) == EXP_MASK)
        }
        FloatDtype::F32 => {
            const EXP_MASK: u32 = 0x7F80_0000;
            let (blocks, rem) = bytes.as_chunks::<64>();
            for block in blocks {
                let mut bad = false;
                for &word in block.as_chunks::<4>().0 {
                    let bits = u32::from_ne_bytes(word);
                    bad |= (bits & EXP_MASK) == EXP_MASK;
                }
                if bad {
                    return true;
                }
            }
            rem.as_chunks::<4>().0.iter().any(|&word| {
                let bits = u32::from_ne_bytes(word);
                (bits & EXP_MASK) == EXP_MASK
            })
        }
        FloatDtype::F64 => {
            const EXP_MASK: u64 = 0x7FF0_0000_0000_0000;
            let (blocks, rem) = bytes.as_chunks::<64>();
            for block in blocks {
                let mut bad = false;
                for &word in block.as_chunks::<8>().0 {
                    let bits = u64::from_ne_bytes(word);
                    bad |= (bits & EXP_MASK) == EXP_MASK;
                }
                if bad {
                    return true;
                }
            }
            rem.as_chunks::<8>().0.iter().any(|&word| {
                let bits = u64::from_ne_bytes(word);
                (bits & EXP_MASK) == EXP_MASK
            })
        }
    }
}

pub fn adler32_combine(checksum1: &mut u32, checksum2: u32, len2: usize) {
    let a1 = *checksum1 & 0xffff;
    let b1 = *checksum1 >> 16;
    let a2 = checksum2 & 0xffff;
    let b2 = checksum2 >> 16;
    let a = (a1 + a2 + 0xfff0) % 0xfff1;
    let b = (b1 + b2 + (a1 + 0xfff0) % 0xfff1 * (len2 % 0xfff1) as u32) % 0xfff1;
    *checksum1 = (b << 16) + a;
}

fn adler32_parallel_checked_impl(
    slice: &[u8],
    num_chunks: usize,
    dtype: Option<FloatDtype>,
) -> Result<(u32, bool), String> {
    let elem_bytes = dtype.map_or(1, FloatDtype::byte_size);
    if !slice.len().is_multiple_of(elem_bytes) {
        return Err(format!(
            "buffer length {} is not a multiple of element size {elem_bytes}",
            slice.len()
        ));
    }
    if slice.is_empty() {
        return Ok((1, true));
    }
    let num_elems = slice.len() / elem_bytes;
    let chunk_bytes = num_elems.div_ceil(num_chunks.max(1)) * elem_bytes;
    let results: Vec<(u32, usize, bool)> = slice
        .par_chunks(chunk_bytes)
        .map(|chunk| {
            let Some(dt) = dtype else {
                return (adler32(&chunk), chunk.len(), false);
            };
            let mut ck = 1u32;
            let mut has_nonfinite = false;
            for block in chunk.chunks(CACHE_BLOCK_BYTES) {
                adler32_combine(&mut ck, adler32(&block), block.len());
                if !has_nonfinite && slice_has_nonfinite(block, dt) {
                    has_nonfinite = true;
                }
            }
            (ck, chunk.len(), has_nonfinite)
        })
        .collect();
    let mut combined = 1u32;
    let mut any_nonfinite = false;
    for (ck, len, has_nonfinite) in results {
        adler32_combine(&mut combined, ck, len);
        any_nonfinite |= has_nonfinite;
    }
    Ok((combined, !any_nonfinite))
}

#[pyfunction]
pub fn adler32_parallel<'py>(py: Python<'py>, arr: PyReadonlyArray1<'py, u8>) -> PyResult<u32> {
    let slice = arr.as_slice()?;
    let (checksum, _) = py
        .detach(|| adler32_parallel_checked_impl(slice, PARALLEL_ADLER32_CHUNKS, None))
        .map_err(PyValueError::new_err)?;
    Ok(checksum)
}

#[pyfunction]
#[pyo3(signature = (arr, dtype=None))]
pub fn adler32_parallel_checked<'py>(
    py: Python<'py>,
    arr: PyReadonlyArray1<'py, u8>,
    dtype: Option<&str>,
) -> PyResult<(u32, bool)> {
    let slice = arr.as_slice()?;
    let parsed = dtype
        .map(FloatDtype::parse)
        .transpose()
        .map_err(PyValueError::new_err)?;
    py.detach(|| adler32_parallel_checked_impl(slice, PARALLEL_ADLER32_CHUNKS, parsed))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
pub fn adler32_combine_py(_py: Python<'_>, checksum1: u32, checksum2: u32, len2: usize) -> u32 {
    let mut result = checksum1;
    adler32_combine(&mut result, checksum2, len2);
    result
}

fn adler32_shard_partial_checked_impl(
    slice: &[u8],
    shard_width: usize,
    shard_index: usize,
    total_cols: usize,
    num_chunks: usize,
    dtype: Option<FloatDtype>,
) -> Result<([u32; 2], bool), String> {
    if shard_width == 0 {
        return Ok(([0u32, 0u32], true));
    }
    if !slice.len().is_multiple_of(shard_width) {
        return Err(format!(
            "shard size {} must be divisible by shard_width {}",
            slice.len(),
            shard_width,
        ));
    }
    if let Some(dt) = dtype
        && !shard_width.is_multiple_of(dt.byte_size())
    {
        return Err(format!(
            "shard_width {shard_width} is not a multiple of element size {}",
            dt.byte_size()
        ));
    }
    if slice.is_empty() {
        return Ok(([0u32, 0u32], true));
    }

    const ADLER_MOD: u64 = 0xfff1;

    let num_rows = slice.len() / shard_width;
    let width_mod = (shard_width % ADLER_MOD as usize) as u64;
    let total_cols_mod = (total_cols % ADLER_MOD as usize) as u64;
    let col_offset_mod = ((shard_index % ADLER_MOD as usize) as u64 * width_mod) % ADLER_MOD;

    let chunk_size = num_rows.div_ceil(num_chunks.max(1));
    let (byte_sum, pos_weighted_sum, any_nonfinite): (u32, u32, bool) = slice
        .par_chunks(chunk_size * shard_width)
        .enumerate()
        .map(|(chunk_idx, chunk_data)| {
            let start_row = chunk_idx * chunk_size;
            let mut row_base_mod = ((start_row % ADLER_MOD as usize) as u64 * total_cols_mod
                + col_offset_mod)
                % ADLER_MOD;
            let mut chunk_byte_sum = 0u64;
            let mut chunk_pos_sum = 0u128;
            let mut chunk_nonfinite = false;

            for row_data in chunk_data.chunks_exact(shard_width) {
                let ck = adler32(&row_data);
                let a = (ck & 0xffff) as u64;
                let b = (ck >> 16) as u64;
                let row_sum = if a == 0 { ADLER_MOD - 1 } else { a - 1 };
                // adler32(row) yields a = (1 + row_sum) mod M and
                // b = (W * a - sum_{k < W} k * row[k]) mod M, so
                // local_pos = (W * a - b) mod M recovers the per-row positional sum
                // directly from SIMD Adler-32 without a scalar per-byte loop.
                let local_pos = width_mod * a + ADLER_MOD - b;
                chunk_byte_sum += row_sum;
                chunk_pos_sum += (row_base_mod * row_sum + local_pos) as u128;

                row_base_mod += total_cols_mod;
                if row_base_mod >= ADLER_MOD {
                    row_base_mod -= ADLER_MOD;
                }

                if !chunk_nonfinite
                    && let Some(dt) = dtype
                    && slice_has_nonfinite(row_data, dt)
                {
                    chunk_nonfinite = true;
                }
            }

            (
                (chunk_byte_sum % ADLER_MOD) as u32,
                (chunk_pos_sum % ADLER_MOD as u128) as u32,
                chunk_nonfinite,
            )
        })
        .reduce(
            || (0u32, 0u32, false),
            |(a1, b1, nf1), (a2, b2, nf2)| ((a1 + a2) % 0xfff1, (b1 + b2) % 0xfff1, nf1 | nf2),
        );

    Ok(([byte_sum, pos_weighted_sum], !any_nonfinite))
}

#[pyfunction]
pub fn adler32_shard_partial<'py>(
    py: Python<'py>,
    shard: PyReadonlyArray1<'py, u8>,
    shard_width: usize,
    shard_index: usize,
    total_cols: usize,
    num_chunks: usize,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let slice = shard.as_slice()?;
    let (partial, _) = py
        .detach(|| {
            adler32_shard_partial_checked_impl(
                slice,
                shard_width,
                shard_index,
                total_cols,
                num_chunks,
                None,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok(partial.to_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (shard, shard_width, shard_index, total_cols, num_chunks, dtype=None))]
pub fn adler32_shard_partial_checked<'py>(
    py: Python<'py>,
    shard: PyReadonlyArray1<'py, u8>,
    shard_width: usize,
    shard_index: usize,
    total_cols: usize,
    num_chunks: usize,
    dtype: Option<&str>,
) -> PyResult<(Bound<'py, PyArray1<u32>>, bool)> {
    let slice = shard.as_slice()?;
    let parsed = dtype
        .map(FloatDtype::parse)
        .transpose()
        .map_err(PyValueError::new_err)?;
    let (partial, all_finite) = py
        .detach(|| {
            adler32_shard_partial_checked_impl(
                slice,
                shard_width,
                shard_index,
                total_cols,
                num_chunks,
                parsed,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok((partial.to_pyarray(py), all_finite))
}

#[pyfunction]
pub fn adler32_combine_partials<'py>(
    _py: Python<'py>,
    partials: PyReadonlyArray2<'py, u32>,
    total_len: usize,
) -> PyResult<u32> {
    let arr = partials.as_array();
    let num_shards = arr.shape()[0];

    if num_shards == 0 || total_len == 0 {
        return Ok(1);
    }

    let mut total_byte_sum = 0u32;
    let mut total_pos_sum = 0u32;

    for shard_idx in 0..num_shards {
        total_byte_sum = (total_byte_sum + arr[[shard_idx, 0]]) % 0xfff1;
        total_pos_sum = (total_pos_sum + arr[[shard_idx, 1]]) % 0xfff1;
    }

    let length = (total_len % 0xfff1) as u32;

    let a = (1 + total_byte_sum) % 0xfff1;

    let la = length * a % 0xfff1;
    let b = (la + 0xfff1 - total_pos_sum) % 0xfff1;

    Ok((b << 16) | a)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_bytes(words: &[u16]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_ne_bytes()).collect()
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_ne_bytes()).collect()
    }

    fn f64_bytes(vals: &[f64]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_ne_bytes()).collect()
    }

    #[test]
    fn adler32_parallel_checked_handles_empty_and_alignment() {
        assert_eq!(
            Ok((1, true)),
            adler32_parallel_checked_impl(&[], PARALLEL_ADLER32_CHUNKS, Some(FloatDtype::Bf16))
        );
        assert_eq!(
            Ok((1, true)),
            adler32_parallel_checked_impl(&[], PARALLEL_ADLER32_CHUNKS, None)
        );
        assert!(adler32_parallel_checked_impl(&[0u8; 3], 4, Some(FloatDtype::Bf16)).is_err());
        assert!(adler32_parallel_checked_impl(&[0u8; 6], 4, Some(FloatDtype::F32)).is_err());
        assert!(adler32_parallel_checked_impl(&[0u8; 12], 4, Some(FloatDtype::F64)).is_err());
        assert!(FloatDtype::parse("int32").is_err());
    }

    #[test]
    fn adler32_parallel_checked_matches_adler32_and_detects_nonfinite_across_dtypes() {
        let mut bf16_words = vec![0x3F80u16; 100_003];
        bf16_words[0] = 0x0000;
        bf16_words[1] = 0x8000;
        bf16_words[2] = 0x0001;
        bf16_words[3] = 0x7F7F;
        bf16_words[4] = 0xFF7F;
        let bytes = bf16_bytes(&bf16_words);
        let (ck, finite) =
            adler32_parallel_checked_impl(&bytes, PARALLEL_ADLER32_CHUNKS, Some(FloatDtype::Bf16))
                .unwrap();
        assert_eq!(ck, adler32(&bytes.as_slice()));
        assert!(finite);

        for &bad_word in &[0x7F80u16, 0xFF80, 0x7FC0, 0x7F81, 0xFFFF] {
            for &pos in &[0usize, bf16_words.len() / 2, bf16_words.len() - 1] {
                let mut mutated = bf16_words.clone();
                mutated[pos] = bad_word;
                let bad_bytes = bf16_bytes(&mutated);
                let (ck, finite) = adler32_parallel_checked_impl(
                    &bad_bytes,
                    PARALLEL_ADLER32_CHUNKS,
                    Some(FloatDtype::Bf16),
                )
                .unwrap();
                assert_eq!(ck, adler32(&bad_bytes.as_slice()));
                assert!(!finite, "missed bf16 0x{bad_word:04x} at index {pos}");
            }
        }

        let f16_ok = bf16_bytes(&[0x0000, 0x8000, 0x0001, 0x7BFF, 0xFBFF, 0x3C00]);
        assert_eq!(
            adler32_parallel_checked_impl(&f16_ok, 4, Some(FloatDtype::F16)).unwrap(),
            (adler32(&f16_ok.as_slice()), true)
        );
        for &bad_word in &[0x7C00u16, 0xFC00, 0x7C01, 0x7E00, 0xFFFF] {
            let bad = bf16_bytes(&[0x3C00, bad_word, 0x0000]);
            assert!(
                !adler32_parallel_checked_impl(&bad, 4, Some(FloatDtype::F16))
                    .unwrap()
                    .1
            );
        }

        let mut f32_vals = vec![1.25f32; 129];
        f32_vals[0] = -0.0;
        f32_vals[1] = f32::MAX;
        f32_vals[2] = f32::MIN;
        f32_vals[3] = f32::from_bits(1);
        let bytes = f32_bytes(&f32_vals);
        assert_eq!(
            adler32_parallel_checked_impl(&bytes, 128, Some(FloatDtype::F32)).unwrap(),
            (adler32(&bytes.as_slice()), true)
        );
        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut mutated = f32_vals.clone();
            mutated[128] = bad_val;
            let bad_bytes = f32_bytes(&mutated);
            let (ck, finite) =
                adler32_parallel_checked_impl(&bad_bytes, 128, Some(FloatDtype::F32)).unwrap();
            assert_eq!(ck, adler32(&bad_bytes.as_slice()));
            assert!(!finite);
        }

        let mut f64_vals = vec![-3.5f64; 37];
        f64_vals[0] = f64::MAX;
        f64_vals[1] = f64::MIN_POSITIVE;
        let bytes = f64_bytes(&f64_vals);
        assert_eq!(
            adler32_parallel_checked_impl(&bytes, 16, Some(FloatDtype::F64)).unwrap(),
            (adler32(&bytes.as_slice()), true)
        );
        for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut mutated = f64_vals.clone();
            mutated[36] = bad_val;
            let bad_bytes = f64_bytes(&mutated);
            assert!(
                !adler32_parallel_checked_impl(&bad_bytes, 16, Some(FloatDtype::F64))
                    .unwrap()
                    .1
            );
        }
    }

    #[test]
    fn adler32_shard_partial_checked_detects_nonfinite_and_matches_checksum() {
        let mut full = vec![0.0f32; 20];
        for (i, v) in full.iter_mut().enumerate() {
            *v = (i as f32) * 0.5 - 2.0;
        }
        let split = |vals: &[f32]| -> (Vec<u8>, Vec<u8>) {
            let (mut s0, mut s1) = (Vec::new(), Vec::new());
            for row in vals.as_chunks::<4>().0 {
                s0.extend_from_slice(&f32_bytes(&row[0..2]));
                s1.extend_from_slice(&f32_bytes(&row[2..4]));
            }
            (s0, s1)
        };
        let (s0, s1) = split(&full);
        let (p0, f0) =
            adler32_shard_partial_checked_impl(&s0, 8, 0, 16, 4, Some(FloatDtype::F32)).unwrap();
        let (p1, f1) =
            adler32_shard_partial_checked_impl(&s1, 8, 1, 16, 4, Some(FloatDtype::F32)).unwrap();
        assert!(f0 && f1);

        let full_bytes = f32_bytes(&full);
        let a = (1 + p0[0] + p1[0]) % 0xfff1;
        let pos_sum = (p0[1] + p1[1]) % 0xfff1;
        let len = (full_bytes.len() % 0xfff1) as u32;
        let b = (len * a % 0xfff1 + 0xfff1 - pos_sum) % 0xfff1;
        assert_eq!((b << 16) | a, adler32(&full_bytes.as_slice()));

        full[19] = f32::NAN;
        let (s0, s1) = split(&full);
        assert!(
            adler32_shard_partial_checked_impl(&s0, 8, 0, 16, 4, Some(FloatDtype::F32))
                .unwrap()
                .1
        );
        assert!(
            !adler32_shard_partial_checked_impl(&s1, 8, 1, 16, 4, Some(FloatDtype::F32))
                .unwrap()
                .1
        );
    }

    fn scalar_shard_partial_oracle(
        slice: &[u8],
        shard_width: usize,
        shard_index: usize,
        total_cols: usize,
    ) -> [u32; 2] {
        if shard_width == 0 || slice.is_empty() {
            return [0, 0];
        }
        let mut byte_sum = 0u64;
        let mut pos_sum = 0u64;
        let col_offset = (shard_index as u128) * (shard_width as u128);
        for (row, row_data) in slice.chunks_exact(shard_width).enumerate() {
            let row_base = (row as u128) * (total_cols as u128) + col_offset;
            for (local_col, &byte) in row_data.iter().enumerate() {
                let b = byte as u64;
                byte_sum = (byte_sum + b) % 0xfff1;
                let pos = ((row_base + local_col as u128) % 0xfff1) as u64;
                pos_sum = (pos_sum + pos * b) % 0xfff1;
            }
        }
        [byte_sum as u32, pos_sum as u32]
    }

    #[test]
    fn adler32_shard_partial_matches_scalar_oracle_across_edge_cases() {
        // W == 0 and empty slices
        assert_eq!(
            adler32_shard_partial_checked_impl(&[], 0, 0, 0, 4, None).unwrap(),
            ([0, 0], true)
        );
        assert_eq!(
            adler32_shard_partial_checked_impl(&[1, 2, 3], 0, 0, 0, 4, None).unwrap(),
            ([0, 0], true)
        );
        assert_eq!(
            adler32_shard_partial_checked_impl(&[], 8, 1, 16, 4, None).unwrap(),
            ([0, 0], true)
        );

        // Force a == 0 (byte sum == 65520 => a = (1 + 65520) % 65521 == 0)
        // and b == 0 edge cases inside single-row and multi-row shards.
        let mut a_zero_row = vec![255u8; 256];
        a_zero_row.push(240); // 256 * 255 + 240 = 65520 => a == 0
        assert_eq!(adler32(&a_zero_row.as_slice()) & 0xffff, 0);
        let mut multi_a_zero = Vec::new();
        for _ in 0..5 {
            multi_a_zero.extend_from_slice(&a_zero_row);
        }
        for &(shard_index, total_cols) in &[(0, 257), (3, 70_001), (65_520, 131_042)] {
            let got = adler32_shard_partial_checked_impl(
                &multi_a_zero,
                a_zero_row.len(),
                shard_index,
                total_cols,
                3,
                None,
            )
            .unwrap()
            .0;
            let expected = scalar_shard_partial_oracle(
                &multi_a_zero,
                a_zero_row.len(),
                shard_index,
                total_cols,
            );
            assert_eq!(
                got, expected,
                "a==0 mismatch for idx={shard_index} cols={total_cols}"
            );
        }

        // Force b == 0 (a == 1): 65521 zero bytes have a = 1, b = 65521 % 65521 = 0.
        let b_zero_row = vec![0u8; 65_521];
        assert_eq!(adler32(&b_zero_row.as_slice()) >> 16, 0);
        assert_eq!(
            adler32_shard_partial_checked_impl(&b_zero_row, 65_521, 2, 131_042, 4, None)
                .unwrap()
                .0,
            scalar_shard_partial_oracle(&b_zero_row, 65_521, 2, 131_042)
        );

        // Force both a == 0 and b == 0 simultaneously with non-zero bytes (adler32 == 0).
        let mut ab_zero_row = vec![255u8; 259];
        ab_zero_row[0] = 119;
        ab_zero_row[129] = 1;
        ab_zero_row[258] = 120;
        assert_eq!(adler32(&ab_zero_row.as_slice()), 0);
        assert_eq!(
            adler32_shard_partial_checked_impl(&ab_zero_row, 259, 5, 1036, 2, None)
                .unwrap()
                .0,
            scalar_shard_partial_oracle(&ab_zero_row, 259, 5, 1036)
        );

        // Sweep small widths W = 1..=64 and Adler-32 NMAX (5552) / MOD (65521) boundaries.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_byte = || -> u8 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 56) as u8
        };

        for width in 1usize..=64 {
            let rows = 5;
            let mut data = vec![0u8; rows * width];
            for b in &mut data {
                *b = next_byte();
            }
            let got = adler32_shard_partial_checked_impl(&data, width, 2, width * 4, 3, None)
                .unwrap()
                .0;
            let expected = scalar_shard_partial_oracle(&data, width, 2, width * 4);
            assert_eq!(got, expected, "small-width mismatch for width={width}");
        }

        for &(rows, width, shard_index, total_cols, chunks) in &[
            (1usize, 1usize, 0usize, 1usize, 1usize),
            (7, 1, 5, 13, 2),
            (19, 17, 3, 100, 4),
            (3, 5_551, 1, 22_204, 2),
            (3, 5_552, 2, 22_208, 2),
            (3, 5_553, 3, 22_212, 2),
            (5, 65_520, 1, 131_040, 2),
            (3, 65_521, 2, 196_563, 3),
            (3, 65_522, 1, 131_044, 2),
            (4, 70_000, 3, 280_000, 4),
            (128, 256, 7, 65_536, 16),
            // Large virtual offsets that would overflow usize if multiplied unreduced.
            (3, 16, 1 << 30, 1 << 32, 2),
        ] {
            let mut data = vec![0u8; rows * width];
            for b in &mut data {
                *b = next_byte();
            }
            let got = adler32_shard_partial_checked_impl(
                &data,
                width,
                shard_index,
                total_cols,
                chunks,
                None,
            )
            .unwrap()
            .0;
            let expected = scalar_shard_partial_oracle(&data, width, shard_index, total_cols);
            assert_eq!(
                got, expected,
                "mismatch for rows={rows} width={width} idx={shard_index} cols={total_cols}"
            );
        }

        // All-0xFF and alternating 0x00/0xFF patterns across multi-shard full Adler-32 check.
        let rows = 37usize;
        let num_shards = 4usize;
        let shard_width = 517usize;
        let total_cols = num_shards * shard_width;
        let full: Vec<u8> = (0..rows * total_cols)
            .map(|i| {
                if i % 3 == 0 {
                    0xff
                } else {
                    (i.wrapping_mul(31) & 0xff) as u8
                }
            })
            .collect();
        let mut total_byte_sum = 0u32;
        let mut total_pos_sum = 0u32;
        for shard_index in 0..num_shards {
            let mut shard = Vec::with_capacity(rows * shard_width);
            for r in 0..rows {
                let start = r * total_cols + shard_index * shard_width;
                shard.extend_from_slice(&full[start..start + shard_width]);
            }
            let (partial, finite) = adler32_shard_partial_checked_impl(
                &shard,
                shard_width,
                shard_index,
                total_cols,
                8,
                None,
            )
            .unwrap();
            assert!(finite);
            total_byte_sum = (total_byte_sum + partial[0]) % 0xfff1;
            total_pos_sum = (total_pos_sum + partial[1]) % 0xfff1;
        }
        let a = (1 + total_byte_sum) % 0xfff1;
        let len = (full.len() % 0xfff1) as u32;
        let b = (len * a % 0xfff1 + 0xfff1 - total_pos_sum) % 0xfff1;
        assert_eq!((b << 16) | a, adler32(&full.as_slice()));
    }
}
