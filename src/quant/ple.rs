//! Fixed-rate product/residual lookup codec. This is a source-free decoder,
//! not a complete checkpoint loader or a model-quality guarantee.
use super::kquant::f16_to_f32;
use std::io::{self, ErrorKind};

mod encoder;
pub use encoder::{PleEncoder, PleGpuAudit, PleGpuBackend, PleGpuVerification, MAX_GPU_BATCH_ROWS};
mod shards;
pub use shards::{PleShardTable, PLE_SHARD_ROWS};
mod gguf_pack;
pub use gguf_pack::assemble_ple_gguf;
mod encode_range;
pub use encode_range::{
    backend_name, encode_ple_range, load_ple_encoder, locate_ple_q5_table, PleEncodeJob,
    PleEncodeReport, PleSourceTable, MAX_ENCODE_ROWS, PLE_SOURCE_ROW_BYTES,
};

pub const ROW_BYTES: usize = 25;
pub const ROW_DIM: usize = 128;
const HEADS: usize = 16;
const GROUPS: usize = 32;
const BASE_BYTES: usize = 197_128;
const RESIDUAL_BYTES: usize = 65_552;

fn invalid(message: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message)
}

struct Group {
    bits: usize,
    centers: Vec<[f32; 4]>,
}

/// Immutable shared dictionaries. Construct once, reuse for each row.
/// The projection metrics in the base book are checked but not retained.
pub struct PleDecoder {
    groups: Vec<Group>,
    residual: Vec<f32>,
}

impl PleDecoder {
    pub fn from_books(base: &[u8], residual: &[u8]) -> io::Result<Self> {
        if base.len() != BASE_BYTES
            || base.get(..8) != Some(b"KSPQ2301")
            || residual.len() != RESIDUAL_BYTES
            || residual.get(..16) != Some(b"KSR16201\x00\x04\x04\x00\x80\x00\x00\x00")
        {
            return Err(invalid("invalid PLE dictionary header or length"));
        }
        let mut groups = Vec::with_capacity(HEADS * GROUPS);
        let mut cursor = 8;
        for _ in 0..HEADS {
            let mut total = 0;
            for _ in 0..GROUPS {
                let bits =
                    usize::from(*base.get(cursor).ok_or_else(|| invalid("truncated group"))?);
                cursor += 1;
                if !matches!(bits, 5 | 6) {
                    return Err(invalid("invalid group bit width"));
                }
                total += bits;
                let metric = base
                    .get(cursor..cursor + 64)
                    .ok_or_else(|| invalid("truncated metric"))?;
                if metric
                    .as_chunks::<4>().0.iter()
                    .any(|x| !f32::from_le_bytes(*x).is_finite())
                {
                    return Err(invalid("nonfinite projection metric"));
                }
                cursor += 64;
                let bytes = (1usize << bits) * 8;
                let encoded = base
                    .get(cursor..cursor + bytes)
                    .ok_or_else(|| invalid("truncated centers"))?;
                let mut centers = Vec::with_capacity(1 << bits);
                for row in encoded.as_chunks::<8>().0 {
                    let center = std::array::from_fn(|i| {
                        f16_to_f32(u16::from_le_bytes([row[2 * i], row[2 * i + 1]]))
                    });
                    if center.iter().any(|v| !v.is_finite()) {
                        return Err(invalid("nonfinite base center"));
                    }
                    centers.push(center);
                }
                cursor += bytes;
                groups.push(Group { bits, centers });
            }
            if total != 168 {
                return Err(invalid("invalid head bit budget"));
            }
        }
        if cursor != base.len() {
            return Err(invalid("unexpected base dictionary suffix"));
        }
        let residual: Vec<f32> = residual[16..]
            .as_chunks::<2>().0.iter()
            .map(|x| f16_to_f32(u16::from_le_bytes(*x)))
            .collect();
        if residual.iter().any(|v| !v.is_finite())
            || residual
                .as_chunks::<{16 * 32}>().0.iter()
                .any(|g| g[..32].iter().any(|&x| x != 0.0))
        {
            return Err(invalid("invalid residual center"));
        }
        Ok(Self { groups, residual })
    }

    /// Decode one row with no heap allocation, no source weights and no I/O.
    /// Output is unchanged if the row is malformed.
    pub fn decode(&self, head: usize, row: &[u8], output: &mut [f32; ROW_DIM]) -> io::Result<()> {
        if head >= HEADS || row.len() != ROW_BYTES {
            return Err(invalid("invalid PLE head or row length"));
        }
        let scale = f16_to_f32(u16::from_le_bytes([row[0], row[1]]));
        if !scale.is_finite() || scale <= 0.0 {
            return Err(invalid("invalid PLE scale"));
        }
        let ids = [
            usize::from(row[23] & 15),
            usize::from(row[23] >> 4),
            usize::from(row[24] & 15),
            usize::from(row[24] >> 4),
        ];
        let mut decoded = [0.0; ROW_DIM];
        let mut bit = 0;
        for (j, group) in self.groups[head * GROUPS..(head + 1) * GROUPS]
            .iter()
            .enumerate()
        {
            let i = 2 + bit / 8;
            let word = u16::from_le_bytes([row[i], row[i + 1]]);
            let id = usize::from((word >> (bit % 8)) & ((1u16 << group.bits) - 1));
            bit += group.bits;
            let center = &group.centers[id];
            let offset = ((head * 4 + j / 8) * 16 + ids[j / 8]) * 32 + (j % 8) * 4;
            for k in 0..4 {
                // Preserve the verified two multiplies and addition, not fused multiply-add.
                decoded[j * 4 + k] = scale * center[k] + scale * self.residual[offset + k];
            }
        }
        if decoded.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite decoded PLE row"));
        }
        *output = decoded;
        Ok(())
    }
}

/// Checked dense addressing from caller-supplied logical head sizes.
/// Allocated padding is deliberately not addressable.
pub struct PleLayout {
    ends: [u64; HEADS],
    allocated: u64,
}

impl PleLayout {
    pub fn new(sizes: [u64; HEADS], allocated: u64) -> io::Result<Self> {
        let mut ends = [0; HEADS];
        let mut total = 0u64;
        for (i, n) in sizes.into_iter().enumerate() {
            if n == 0 {
                return Err(invalid("empty PLE head"));
            }
            total = total
                .checked_add(n)
                .ok_or_else(|| invalid("PLE row count overflow"))?;
            ends[i] = total;
        }
        if allocated < total || allocated.checked_mul(ROW_BYTES as u64).is_none() {
            return Err(invalid("invalid allocated PLE rows"));
        }
        Ok(Self { ends, allocated })
    }

    pub fn address(&self, row: u64, payload_start: u64) -> Option<(usize, u64)> {
        if row >= self.ends[HEADS - 1] {
            return None;
        }
        let head = self.ends.partition_point(|&end| end <= row);
        Some((
            head,
            payload_start.checked_add(row.checked_mul(ROW_BYTES as u64)?)?,
        ))
    }

    pub fn payload_bytes(&self) -> u64 {
        self.allocated * ROW_BYTES as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn books() -> (Vec<u8>, Vec<u8>) {
        let mut base = b"KSPQ2301".to_vec();
        for _ in 0..HEADS {
            for j in 0..GROUPS {
                let bits = if j < 8 { 6 } else { 5 };
                base.push(bits);
                base.extend([0; 64]);
                for id in 0..1usize << bits {
                    for _ in 0..4 {
                        base.extend(if id == 0 { 0u16 } else { 0x3c00u16 }.to_le_bytes());
                    }
                }
            }
        }
        let mut residual = b"KSR16201\x00\x04\x04\x00\x80\x00\x00\x00".to_vec();
        for _ in 0..HEADS * 4 {
            for id in 0..16 {
                for _ in 0..32 {
                    residual.extend(if id == 0 { 0u16 } else { 0x4000u16 }.to_le_bytes());
                }
            }
        }
        (base, residual)
    }

    #[test]
    fn exact_decode_and_reject_without_mutating_output() {
        let (base, residual) = books();
        let decoder = PleDecoder::from_books(&base, &residual).unwrap();
        let mut row = [0xff; ROW_BYTES];
        row[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let mut output = [0.0; ROW_DIM];
        decoder.decode(15, &row, &mut output).unwrap();
        assert_eq!(output, [3.0; ROW_DIM]);
        row[..2].fill(0);
        assert!(decoder.decode(15, &row, &mut output).is_err());
        assert!(decoder.decode(16, &row, &mut output).is_err());
        assert!(decoder.decode(0, &row[..24], &mut output).is_err());
        assert_eq!(output, [3.0; ROW_DIM]);
    }

    #[test]
    fn malformed_books_rejected() {
        let (mut base, mut residual) = books();
        assert!(PleDecoder::from_books(&base[..base.len() - 1], &residual).is_err());
        base[8] = 7;
        assert!(PleDecoder::from_books(&base, &residual).is_err());
        let (base, _) = books();
        residual[16..18].copy_from_slice(&0x3c00u16.to_le_bytes());
        assert!(PleDecoder::from_books(&base, &residual).is_err());
        residual[16..18].fill(0);
        residual[80..82].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(PleDecoder::from_books(&base, &residual).is_err());
    }

    #[test]
    fn native_encoder_streams_and_rejects_invalid_inputs() {
        let (base, residual) = books();
        let mut gram = vec![0.0; HEADS * ROW_DIM * ROW_DIM];
        for h in 0..HEADS {
            for j in 0..ROW_DIM {
                gram[(h * ROW_DIM + j) * ROW_DIM + j] = 1.0;
            }
        }
        assert!(PleEncoder::from_books(&base, &residual, &gram[..1]).is_err());
        let encoder = PleEncoder::from_books(&base, &residual, &gram).unwrap();
        assert!(encoder.encode(HEADS, &[0.0; ROW_DIM]).is_err());
        assert!(encoder.encode(0, &[f32::NAN; ROW_DIM]).is_err());
        let packed = encoder.encode(0, &[0.0; ROW_DIM]).unwrap();
        let mut decoded = [9.0; ROW_DIM];
        PleDecoder::from_books(&base, &residual)
            .unwrap()
            .decode(0, &packed, &mut decoded)
            .unwrap();
        assert_eq!(decoded, [0.0; ROW_DIM]);
        let mut source = [0u8; 88];
        for block in source.as_chunks_mut::<22>().0 {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            block[2..6].fill(0xff);
        }
        let mut output = Vec::new();
        assert_eq!(
            encoder
                .encode_q5_rows(0, 1, &mut &source[..], &mut output)
                .unwrap(),
            25
        );
        assert_eq!(output, packed);
        assert!(encoder
            .encode_q5_rows(0, 1, &mut &source[..87], &mut output)
            .is_err());
        assert_eq!(output, packed);
    }

    #[test]
    fn layout_validates_padding_and_large_offsets() {
        let layout = PleLayout::new([10_000_000; HEADS], 160_000_512).unwrap();
        assert_eq!(layout.address(10_000_000, 10), Some((1, 250_000_010)));
        assert_eq!(layout.address(159_999_999, 10), Some((15, 3_999_999_985)));
        assert_eq!(layout.address(160_000_000, 10), None);
        assert_eq!(layout.address(1, u64::MAX), None);
        assert_eq!(layout.payload_bytes(), 4_000_012_800);
        assert!(PleLayout::new([u64::MAX; HEADS], u64::MAX).is_err());
        assert!(PleLayout::new([1; HEADS], 15).is_err());
    }
}
