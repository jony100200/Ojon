//! Bounded reference encoder for the existing version-1 circular trellis tile
//! decoded by Twarok. This is a candidate generator, not a production NariQ
//! calibration algorithm, model writer or native runtime. No extra dependencies.
use std::io::{self, ErrorKind};

const TILE: usize = 256;
const MAX_BEAM: usize = 64;

fn bad(message: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, message)
}

use super::conditional_memory::level;

fn index(p: usize) -> usize {
    let row = p / 32 + ((p / 4) % 2) * 8;
    let col = ((p / 8) % 4) * 2 + p % 2 + ((p / 2) % 2) * 8;
    row * 16 + col
}

#[derive(Clone, Copy)]
struct Node {
    state: u16,
    cost: f64,
    parent: usize,
    symbol: u8,
}

#[derive(Debug)]
pub struct EncodedTile {
    pub bits: u8,
    pub packed: Vec<u8>,
    /// Weighted squared error against supplied weights, not task quality.
    pub weighted_error: f64,
}

/// Encode one row-major 16x16 tile using a fixed positive scale. Curvature
/// weights are caller-supplied nonnegative diagonal weights, not a Hessian
/// estimate made by this function. Seed zero and a forced zero suffix close
/// the circular state exactly. Beam pruning is approximate; it is not a
/// globally optimal Viterbi search. Only 3 and 4 bit candidates initially.
pub fn encode_tile(
    bits: u8,
    beam: usize,
    scale: f32,
    values: &[f32; TILE],
    curvature: &[f32; TILE],
) -> io::Result<EncodedTile> {
    if !matches!(bits, 3 | 4)
        || !(1..=MAX_BEAM).contains(&beam)
        || !scale.is_finite()
        || scale <= 0.0
        || values.iter().any(|v| !v.is_finite())
        || curvature.iter().any(|v| !v.is_finite() || *v < 0.0)
        || !curvature.iter().any(|v| *v > 0.0)
    {
        return Err(bad("invalid trellis tile inputs"));
    }
    let width = usize::from(bits);
    let symbols = 1usize << width;
    let tail = 16usize.div_ceil(width);
    let mut history: Vec<Vec<Node>> = Vec::with_capacity(TILE + 1);
    history.push(vec![Node {
        state: 0,
        cost: 0.0,
        parent: 0,
        symbol: 0,
    }]);
    let mut candidates = Vec::with_capacity(beam * symbols);
    for p in 0..TILE {
        candidates.clear();
        let i = index(p);
        let count = if p >= TILE - tail { 1 } else { symbols };
        for (parent, prior) in history[p].iter().enumerate() {
            for symbol in 0..count {
                let state = (prior.state << width) | symbol as u16;
                let error = f64::from(level(state) * scale) - f64::from(values[i]);
                let cost = prior.cost + f64::from(curvature[i]) * error * error;
                if !cost.is_finite() {
                    return Err(bad("nonfinite trellis distortion"));
                }
                candidates.push(Node {
                    state,
                    cost,
                    parent,
                    symbol: symbol as u8,
                });
            }
        }
        // Same state implies the same future possibilities. Keep the best
        // predecessor before pruning to beam width.
        candidates.sort_unstable_by(|a, b| {
            a.state
                .cmp(&b.state)
                .then_with(|| a.cost.total_cmp(&b.cost))
                .then_with(|| a.parent.cmp(&b.parent))
                .then_with(|| a.symbol.cmp(&b.symbol))
        });
        candidates.dedup_by_key(|n| n.state);
        candidates.sort_unstable_by(|a, b| {
            a.cost
                .total_cmp(&b.cost)
                .then_with(|| a.state.cmp(&b.state))
        });
        candidates.truncate(beam);
        history.push(candidates.clone());
    }
    let best = history[TILE]
        .first()
        .ok_or_else(|| bad("empty trellis search"))?;
    if best.state != 0 {
        return Err(bad("trellis ring did not close"));
    }
    let mut path = [0u8; TILE];
    let mut node = 0;
    for p in (0..TILE).rev() {
        let n = history[p + 1][node];
        path[p] = n.symbol;
        node = n.parent;
    }
    // Stream bits in MSB-first order inside each u32; the words themselves
    // are serialized little-endian, matching the existing reference reader.
    let mut words = [0u32; 32];
    for (p, symbol) in path.into_iter().enumerate() {
        for j in 0..width {
            let bit = (symbol >> (width - 1 - j)) & 1;
            let at = p * width + j;
            words[at / 32] |= u32::from(bit) << (31 - at % 32);
        }
    }
    let mut packed = Vec::with_capacity(width * 32);
    for word in &words[..width * 8] {
        packed.extend_from_slice(&word.to_le_bytes());
    }
    Ok(EncodedTile {
        bits,
        packed,
        weighted_error: best.cost,
    })
}

/// Bounded matrix-level candidate generation. The source is one contiguous
/// [K, N] K-quant matrix (GGUF row order), not a complete model. For an expert
/// bank the caller selects the exact expert range before invoking this path.
pub struct MatrixSpec<'a> {
    pub kind: super::kquant::KQuant,
    pub k: usize,
    pub n: usize,
    pub bits: u8,
    pub beam: usize,
    /// Optional diagonal input activation/curvature weights, one per column.
    /// None is an uncalibrated uniform-weight reference, not measured quality.
    pub column_weights: Option<&'a [f32]>,
}

#[derive(Debug)]
pub struct EncodedMatrix {
    pub bits: u8,
    pub k: usize,
    pub n: usize,
    /// Half-precision scales, one per group of 16 input columns, shared by
    /// all output rows; exactly the layout expected by the reference decoder.
    pub scales_f16: Vec<u16>,
    pub code_bytes: u64,
    pub source_bytes: u64,
    pub weighted_error: f64,
    pub weighted_source_energy: f64,
    pub calibrated: bool,
}

/// Stream two passes over a matrix: determine group scales, then encode
/// 16-row stripes in output-tile/input-tile order. No dense matrix or
/// full-precision intermediate file. The identity transform and unit pre/post
/// scales are implicit in this internal result; it is NOT a complete GGUF.
/// The caller owns the writer and must discard partial output on error.
pub fn encode_kquant_matrix<R: io::Read + io::Seek, W: io::Write>(
    reader: &mut R,
    writer: &mut W,
    spec: &MatrixSpec<'_>,
) -> io::Result<EncodedMatrix> {
    use super::kquant::{dequantize_row, f16_to_f32, f32_to_f16};
    use std::io::SeekFrom;
    const MAX_DIM: usize = 65_536;
    const MAX_COEFFICIENTS: usize = 8 * 1024 * 1024;
    let MatrixSpec {
        kind,
        k,
        n,
        bits,
        beam,
        column_weights,
    } = *spec;
    if k == 0
        || n == 0
        || k > MAX_DIM
        || n > MAX_DIM
        || k % 256 != 0
        || n % 16 != 0
        || k.checked_mul(n).is_none_or(|v| v > MAX_COEFFICIENTS)
        || !matches!(bits, 3 | 4)
        || !(1..=MAX_BEAM).contains(&beam)
    {
        return Err(bad(
            "unsupported matrix dimensions or reference work budget",
        ));
    }
    if let Some(w) = column_weights {
        if w.len() != k
            || w.iter().any(|v| !v.is_finite() || *v < 0.0)
            || w.as_chunks::<16>().0.iter().any(|g| !g.iter().any(|v| *v > 0.0))
        {
            return Err(bad("invalid column curvature weights"));
        }
    }
    let row_bytes = kind.row_bytes(k);
    let source_bytes = (row_bytes as u64)
        .checked_mul(n as u64)
        .ok_or_else(|| bad("matrix byte size overflow"))?;
    let begin = reader.stream_position()?;
    let end = begin
        .checked_add(source_bytes)
        .ok_or_else(|| bad("matrix range overflow"))?;
    if reader.seek(SeekFrom::End(0))? < end {
        return Err(io::Error::new(
            ErrorKind::UnexpectedEof,
            "truncated source matrix",
        ));
    }
    reader.seek(SeekFrom::Start(begin))?;
    let mut packed = vec![0u8; row_bytes];
    let mut row = vec![0.0f32; k];
    let mut maxima = vec![0.0f32; k / 16];
    let mut energy = 0.0f64;
    for _ in 0..n {
        reader.read_exact(&mut packed)?;
        dequantize_row(kind, &packed, &mut row);
        if row.iter().any(|v| !v.is_finite()) {
            return Err(bad("nonfinite decoded weight"));
        }
        for (i, &v) in row.iter().enumerate() {
            maxima[i / 16] = maxima[i / 16].max(v.abs());
            let x = f64::from(v);
            energy += f64::from(column_weights.map_or(1.0, |w| w[i])) * x * x;
        }
    }
    if !energy.is_finite() {
        return Err(bad("nonfinite source energy"));
    }
    // Initial scale heuristic, intentionally not claimed optimal. Round to
    // the stored F16 representation BEFORE encoding so the error matches
    // the exact reconstructed scale. Reject nonrepresentable large scales.
    let mut scales_f16 = Vec::with_capacity(k / 16);
    for maximum in maxima {
        let scale = if maximum == 0.0 {
            1.0
        } else {
            (maximum / 96.0).max(2.0f32.powi(-24))
        };
        let half = f32_to_f16(scale);
        if !f16_to_f32(half).is_finite() || half == 0 {
            return Err(bad("trellis scale cannot be represented in F16"));
        }
        scales_f16.push(half);
    }
    reader.seek(SeekFrom::Start(begin))?;
    let mut stripe = vec![0.0f32; 16 * k];
    let mut values = [0.0f32; TILE];
    let mut curvature = [1.0f32; TILE];
    let mut error = 0.0f64;
    let mut code_bytes = 0u64;
    for _ in 0..n / 16 {
        for row in stripe.chunks_exact_mut(k) {
            reader.read_exact(&mut packed)?;
            dequantize_row(kind, &packed, row);
        }
        for group in 0..k / 16 {
            for r in 0..16 {
                let start = r * k + group * 16;
                values[r * 16..r * 16 + 16].copy_from_slice(&stripe[start..start + 16]);
                if let Some(w) = column_weights {
                    curvature[r * 16..r * 16 + 16].copy_from_slice(&w[group * 16..group * 16 + 16]);
                }
            }
            let tile = encode_tile(
                bits,
                beam,
                f16_to_f32(scales_f16[group]),
                &values,
                &curvature,
            )?;
            writer.write_all(&tile.packed)?;
            code_bytes = code_bytes
                .checked_add(tile.packed.len() as u64)
                .ok_or_else(|| bad("coded byte size overflow"))?;
            error += tile.weighted_error;
        }
    }
    let expected = (k as u64 / 16) * (n as u64 / 16) * 32 * u64::from(bits);
    if code_bytes != expected || reader.stream_position()? != end || !error.is_finite() {
        return Err(bad("matrix encoder output contract failed"));
    }
    Ok(EncodedMatrix {
        bits,
        k,
        n,
        scales_f16,
        code_bytes,
        source_bytes,
        weighted_error: error,
        weighted_source_energy: energy,
        calibrated: column_weights.is_some(),
    })
}

/// Locate one expert within a standard GGUF bank, without materializing the
/// bank. Only known K-quant matrices and ordinary GGUF v3 are accepted.
fn expert_range(
    info: &crate::gguf::GgufSummary,
    tensors: &[crate::gguf::GgufTensor],
    name: &str,
    expert: usize,
) -> io::Result<(super::kquant::KQuant, usize, usize, u64)> {
    use super::kquant::KQuant;
    if info.version != 3 || info.big_endian || info.split_count.unwrap_or(1) != 1 {
        return Err(bad(
            "expert probe requires single-file little-endian GGUF v3",
        ));
    }
    let mut matches = tensors.iter().filter(|t| t.name == name);
    let t = matches
        .next()
        .ok_or_else(|| bad("expert tensor not found"))?;
    if matches.next().is_some()
        || !name.starts_with("blk.")
        || ![
            ".ffn_gate_exps.weight",
            ".ffn_up_exps.weight",
            ".ffn_gate_up_exps.weight",
            ".ffn_down_exps.weight",
        ]
        .iter()
        .any(|suffix| name.ends_with(suffix))
    {
        return Err(bad("not an unambiguous routed expert tensor"));
    }
    let [k, n, count] = t.shape.as_slice() else {
        return Err(bad("expert tensor must have rank three"));
    };
    let (k, n, count) = (
        usize::try_from(*k).map_err(|_| bad("K overflow"))?,
        usize::try_from(*n).map_err(|_| bad("N overflow"))?,
        usize::try_from(*count).map_err(|_| bad("expert count overflow"))?,
    );
    if k == 0 || n == 0 || k % 256 != 0 || n % 16 != 0 || expert >= count {
        return Err(bad("invalid expert dimensions or index"));
    }
    let kind = match t.storage_type {
        12 => KQuant::Q4K,
        13 => KQuant::Q5K,
        14 => KQuant::Q6K,
        _ => return Err(bad("unsupported source expert quantization")),
    };
    let row_bytes = (k as u64 / 256)
        .checked_mul(kind.block_bytes() as u64)
        .ok_or_else(|| bad("expert row byte overflow"))?;
    let stride = row_bytes
        .checked_mul(n as u64)
        .ok_or_else(|| bad("expert stride overflow"))?;
    let bank_bytes = stride
        .checked_mul(count as u64)
        .ok_or_else(|| bad("bank size overflow"))?;
    let bank_start = info
        .data_offset
        .checked_add(t.relative_offset)
        .ok_or_else(|| bad("bank offset overflow"))?;
    let bank_end = bank_start
        .checked_add(bank_bytes)
        .ok_or_else(|| bad("bank end overflow"))?;
    if bank_end > info.file_bytes {
        return Err(bad("truncated expert bank"));
    }
    // Reject overlapping ranges, including another tensor that starts at the
    // same offset. Unknown storage types fail closed, rather than guessing.
    for other in tensors {
        if std::ptr::eq(other, t) {
            continue;
        }
        let start = info
            .data_offset
            .checked_add(other.relative_offset)
            .ok_or_else(|| bad("tensor offset overflow"))?;
        let (block, bytes) = crate::gguf::ggml_type_block_info(other.storage_type)
            .ok_or_else(|| bad("unknown tensor storage type"))?;
        if other.shape.first().is_none_or(|d| *d % block != 0) || other.elements % block != 0 {
            return Err(bad("incompatible tensor storage shape"));
        }
        let end = (other.elements / block)
            .checked_mul(bytes)
            .and_then(|size| start.checked_add(size))
            .ok_or_else(|| bad("tensor range overflow"))?;
        if end > info.file_bytes || (start < bank_end && bank_start < end) {
            return Err(bad("truncated or overlapping tensor range"));
        }
    }
    let start = stride
        .checked_mul(expert as u64)
        .and_then(|off| bank_start.checked_add(off))
        .ok_or_else(|| bad("expert offset overflow"))?;
    Ok((kind, k, n, start))
}

/// Read-only GGUF source adapter for an individual routed expert. The writer
/// receives raw trellis tile bytes, NOT a standalone runnable model. The
/// caller must discard incomplete output on error and store returned scales
/// alongside it if retaining this experimental candidate.
pub fn encode_gguf_expert<W: io::Write>(
    source: &std::path::Path,
    tensor: &str,
    expert: usize,
    bits: u8,
    beam: usize,
    column_weights: Option<&[f32]>,
    writer: &mut W,
) -> io::Result<EncodedMatrix> {
    use std::io::{Seek, SeekFrom};
    let info = crate::gguf::inspect_gguf(source)?;
    let tensors = crate::gguf::inspect_gguf_tensors(source)?;
    let (kind, k, n, offset) = expert_range(&info, &tensors, tensor, expert)?;
    let mut file = std::fs::File::open(source)?;
    if file.metadata()?.len() != info.file_bytes {
        return Err(bad("source changed during inspection"));
    }
    file.seek(SeekFrom::Start(offset))?;
    encode_kquant_matrix(
        &mut file,
        writer,
        &MatrixSpec {
            kind,
            k,
            n,
            bits,
            beam,
            column_weights,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent bit-by-bit circular reader rather than the encoder's state
    // transitions or packing loop. It matches Twarok's circular 16-bit window.
    fn decode(bytes: &[u8], bits: usize) -> [f32; TILE] {
        let words: Vec<u32> = bytes
            .as_chunks::<4>().0.iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        let ring = bits * TILE;
        let mut out = [0.0; TILE];
        for p in 0..TILE {
            let start = ((p + 1) * bits + ring - 16) % ring;
            let mut state = 0u16;
            for j in 0..16 {
                let at = (start + j) % ring;
                state = (state << 1) | ((words[at / 32] >> (31 - at % 32)) & 1) as u16;
            }
            out[index(p)] = level(state);
        }
        out
    }

    #[test]
    fn packed_ring_matches_reported_error_and_is_repeatable() {
        let values = std::array::from_fn(|i| ((i * 73 % 127) as f32 - 63.0) / 64.0);
        let curvature = std::array::from_fn(|i| (i % 7 + 1) as f32);
        for bits in [3, 4] {
            let scale = 0.015625;
            let a = encode_tile(bits, 24, scale, &values, &curvature).unwrap();
            let b = encode_tile(bits, 24, scale, &values, &curvature).unwrap();
            assert_eq!(a.packed, b.packed);
            assert_eq!(a.packed.len(), usize::from(bits) * 32);
            let decoded = decode(&a.packed, usize::from(bits));
            let err: f64 = (0..TILE)
                .map(|i| {
                    let d = f64::from(decoded[i] * scale) - f64::from(values[i]);
                    f64::from(curvature[i]) * d * d
                })
                .sum();
            assert!((err - a.weighted_error).abs() < 1e-9);
        }
    }

    #[test]
    fn matrix_stream_matches_independent_tile_reader() {
        use super::super::kquant::{dequantize_row, f16_to_f32, quantize_row, KQuant};
        let (k, n) = (256, 32);
        let kind = KQuant::Q6K;
        let weights: Vec<f32> = (0..k).map(|i| (i % 5 + 1) as f32).collect();
        let mut payload = vec![0u8; 64]; // nonzero source offset
        let mut decoded = Vec::new();
        for r in 0..n {
            let row: Vec<f32> = (0..k)
                .map(|i| (((r * k + i) * 73 % 127) as f32 - 63.0) / 64.0)
                .collect();
            let mut packed = vec![0u8; kind.row_bytes(k)];
            quantize_row(kind, &row, &mut packed);
            payload.extend_from_slice(&packed);
            let mut actual = vec![0.0; k];
            dequantize_row(kind, &packed, &mut actual);
            decoded.extend(actual);
        }
        let end = payload.len() as u64;
        payload.extend_from_slice(&[0xff; 32]); // unrelated following tensor
        let spec = MatrixSpec {
            kind,
            k,
            n,
            bits: 3,
            beam: 2,
            column_weights: Some(&weights),
        };
        let mut reader = std::io::Cursor::new(&payload);
        reader.set_position(64);
        let mut codes = Vec::new();
        let result = encode_kquant_matrix(&mut reader, &mut codes, &spec).unwrap();
        assert_eq!(reader.position(), end);
        assert_eq!(result.source_bytes, end - 64);
        assert_eq!(codes.len(), k * n * 3 / 8);
        assert_eq!(result.code_bytes, codes.len() as u64);
        assert_eq!(result.scales_f16.len(), k / 16);
        assert!(result.calibrated);
        let mut error = 0.0f64;
        for (tile_index, tile) in codes.as_chunks::<96>().0.iter().enumerate() {
            let out_group = tile_index / (k / 16);
            let in_group = tile_index % (k / 16);
            let reconstructed = decode(tile, 3);
            let scale = f16_to_f32(result.scales_f16[in_group]);
            for r in 0..16 {
                for c in 0..16 {
                    let col = in_group * 16 + c;
                    let d = f64::from(reconstructed[r * 16 + c] * scale)
                        - f64::from(decoded[(out_group * 16 + r) * k + col]);
                    error += f64::from(weights[col]) * d * d;
                }
            }
        }
        assert!((error - result.weighted_error).abs() <= 1e-9 * error.max(1.0));
        let mut short = std::io::Cursor::new(&payload[..end as usize - 1]);
        short.set_position(64);
        let mut unused = Vec::new();
        assert!(encode_kquant_matrix(&mut short, &mut unused, &spec).is_err());
        assert!(unused.is_empty());
    }

    #[test]
    fn expert_bank_range_is_exact_and_rejects_overlap() {
        let info = crate::gguf::GgufSummary {
            version: 3,
            tensor_count: 2,
            metadata_count: 0,
            file_bytes: 1024 + 3 * 210 * 16 + 32,
            architecture: Some("qwen4exp".into()),
            model_name: None,
            file_type: Some(18),
            data_offset: 1024,
            alignment: 32,
            split_count: None,
            split_no: None,
            big_endian: false,
        };
        let name = "blk.0.ffn_gate_up_exps.weight";
        let mut tensors = vec![
            crate::gguf::GgufTensor {
                name: name.into(),
                elements: 256 * 16 * 3,
                shape: vec![256, 16, 3],
                storage_type: 14,
                relative_offset: 0,
            },
            crate::gguf::GgufTensor {
                name: "output_norm.weight".into(),
                elements: 8,
                shape: vec![8],
                storage_type: 0,
                relative_offset: 3 * 210 * 16,
            },
        ];
        assert_eq!(
            expert_range(&info, &tensors, name, 1).unwrap(),
            (super::super::kquant::KQuant::Q6K, 256, 16, 1024 + 210 * 16)
        );
        assert!(expert_range(&info, &tensors, name, 3).is_err());
        assert!(expert_range(&info, &tensors, "output_norm.weight", 0).is_err());
        tensors[1].relative_offset -= 32;
        assert!(expert_range(&info, &tensors, name, 0).is_err());
    }

    #[test]
    fn matrix_rejects_invalid_shape_and_missing_curvature_group() {
        let mut reader = std::io::Cursor::new(Vec::<u8>::new());
        let mut writer = Vec::new();
        let mut spec = MatrixSpec {
            kind: super::super::kquant::KQuant::Q5K,
            k: 255,
            n: 16,
            bits: 3,
            beam: 1,
            column_weights: None,
        };
        assert!(encode_kquant_matrix(&mut reader, &mut writer, &spec).is_err());
        spec.k = 256;
        spec.column_weights = Some(&[0.0; 256]);
        assert!(encode_kquant_matrix(&mut reader, &mut writer, &spec).is_err());
        assert!(writer.is_empty());
    }

    #[test]
    fn invalid_inputs_fail_closed() {
        assert!(encode_tile(2, 8, 1.0, &[0.0; TILE], &[1.0; TILE]).is_err());
        assert!(encode_tile(3, 0, 1.0, &[0.0; TILE], &[1.0; TILE]).is_err());
        assert!(encode_tile(3, 65, 1.0, &[0.0; TILE], &[1.0; TILE]).is_err());
        assert!(encode_tile(3, 8, f32::NAN, &[0.0; TILE], &[1.0; TILE]).is_err());
        assert!(encode_tile(3, 8, 1.0, &[0.0; TILE], &[0.0; TILE]).is_err());
    }
}
