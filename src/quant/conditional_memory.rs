//! Independently decodable conditional-memory rows, reference codec only.
//! Row record: little-endian f32 norm-restoring scale, followed by LSB-first
//! 2/3/4-bit trellis symbols. Zero initial state; no cross-row dependencies.
//! This experimental record is not a GGUF storage type or production kernel.
use std::io::{self, ErrorKind};

pub const MAX_ROW: usize = 256;
const BEAM: usize = 16;
const MAX_RECORD: usize = 4 + MAX_ROW / 2;

fn bad(message: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, message)
}

// Shared deterministic level function used by the existing tile encoder.
pub(super) fn level(state: u16) -> f32 {
    let h = u32::from(state).wrapping_mul(0x83dc_d12d);
    let sum: u32 = [2, 10, 18, 26].into_iter().map(|s| (h >> s) & 63).sum();
    sum as f32 - 126.0
}

#[derive(Clone, Copy, Default)]
struct Node {
    cost: f64,
    state: u16,
    parent: u8,
    symbol: u8,
}

#[derive(Clone, Copy, Default)]
struct Trace {
    parent: u8,
    symbol: u8,
}

/// Architecture and tensor-role identification, independent of codec support.
/// Only layouts attested by the native loader are classified. Unknown models,
/// ordinary embeddings, hash projections, gates and convolutions stay protected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LookupKind {
    HashedNgram,
    LayerToken,
}

pub fn classify_lookup(architecture: &str, name: &str, shape: &[u64]) -> Option<LookupKind> {
    if name != "per_layer_token_embd.weight" || shape.len() != 2 || shape.contains(&0) {
        return None;
    }
    match architecture {
        "qwen4exp" => Some(LookupKind::HashedNgram),
        "gemma3n" | "gemma4" => Some(LookupKind::LayerToken),
        _ => None,
    }
}

/// Caller-owned, bounded workspace; reused across all rows, no heap
/// allocation in the successful encode/decode paths.
pub struct RowScratch {
    frontier: [Node; BEAM],
    candidates: [Node; BEAM * 16],
    trace: [[Trace; BEAM]; MAX_ROW],
}

impl Default for RowScratch {
    fn default() -> Self {
        Self {
            frontier: [Node::default(); BEAM],
            candidates: [Node::default(); BEAM * 16],
            trace: [[Trace::default(); BEAM]; MAX_ROW],
        }
    }
}

pub fn record_bytes(width: usize, bits: u8) -> io::Result<usize> {
    if !(1..=MAX_ROW).contains(&width) || !matches!(bits, 2..=4) {
        return Err(bad("unsupported conditional-memory row geometry"));
    }
    Ok(4 + (width * usize::from(bits)).div_ceil(8))
}

fn step(state: u16, bits: u8, symbol: u8) -> u16 {
    (state << bits) | u16::from(symbol)
}

fn read_symbol(record: &[u8], at: usize, bits: u8) -> u8 {
    let mut symbol = 0;
    for j in 0..usize::from(bits) {
        let p = at * usize::from(bits) + j;
        symbol |= ((record[4 + p / 8] >> (p % 8)) & 1) << j;
    }
    symbol
}

fn write_symbol(record: &mut [u8], at: usize, bits: u8, symbol: u8) {
    for j in 0..usize::from(bits) {
        let p = at * usize::from(bits) + j;
        record[4 + p / 8] |= ((symbol >> j) & 1) << (p % 8);
    }
}

/// Fixed-width beam search, not globally optimal Viterbi or tail-biting.
/// The source row norm is restored after selecting the symbol sequence.
pub fn encode_row(
    values: &[f32],
    bits: u8,
    record: &mut [u8],
    scratch: &mut RowScratch,
) -> io::Result<()> {
    let len = record_bytes(values.len(), bits)?;
    if record.len() != len || values.iter().any(|v| !v.is_finite()) {
        return Err(bad("invalid conditional-memory row input"));
    }
    let energy: f64 = values.iter().map(|&v| f64::from(v).powi(2)).sum();
    let mut result = [0u8; MAX_RECORD];
    if energy == 0.0 {
        record.copy_from_slice(&result[..len]);
        return Ok(());
    }
    // Standard deviation of the sum of four uniform 6-bit values.
    let scale = (energy / values.len() as f64 / 1365.0).sqrt();
    scratch.frontier[0] = Node::default();
    let mut active = 1;
    for (at, &value) in values.iter().enumerate() {
        let mut n = 0;
        for (parent, prior) in scratch.frontier[..active].iter().enumerate() {
            for symbol in 0..(1u8 << bits) {
                let state = step(prior.state, bits, symbol);
                let delta = f64::from(level(state)) - f64::from(value) / scale;
                scratch.candidates[n] = Node {
                    cost: prior.cost + delta * delta,
                    state,
                    parent: parent as u8,
                    symbol,
                };
                n += 1;
            }
        }
        let candidates = &mut scratch.candidates[..n];
        candidates.sort_unstable_by(|a, b| {
            a.cost
                .total_cmp(&b.cost)
                .then_with(|| a.state.cmp(&b.state))
                .then_with(|| a.parent.cmp(&b.parent))
                .then_with(|| a.symbol.cmp(&b.symbol))
        });
        active = 0;
        for &node in candidates.iter() {
            if scratch.frontier[..active]
                .iter()
                .any(|p| p.state == node.state)
            {
                continue;
            }
            scratch.frontier[active] = node;
            scratch.trace[at][active] = Trace {
                parent: node.parent,
                symbol: node.symbol,
            };
            active += 1;
            if active == BEAM {
                break;
            }
        }
    }
    let mut node = 0;
    for at in (0..values.len()).rev() {
        let trace = scratch.trace[at][node];
        write_symbol(&mut result, at, bits, trace.symbol);
        node = usize::from(trace.parent);
    }
    let mut state = 0;
    let mut reconstructed_energy = 0.0;
    for at in 0..values.len() {
        state = step(state, bits, read_symbol(&result, at, bits));
        reconstructed_energy += f64::from(level(state)).powi(2);
    }
    if reconstructed_energy == 0.0 {
        return Err(bad("zero-energy reconstruction"));
    }
    let restored = (energy / reconstructed_energy).sqrt() as f32;
    if !restored.is_finite() || restored <= 0.0 {
        return Err(bad("row scale outside f32 range"));
    }
    result[..4].copy_from_slice(&restored.to_le_bytes());
    // Do not publish a row which the decoder cannot represent.
    let mut decoded = [0.0f32; MAX_ROW];
    decode_row(&result[..len], bits, &mut decoded[..values.len()])?;
    record.copy_from_slice(&result[..len]);
    Ok(())
}

pub fn decode_row(record: &[u8], bits: u8, output: &mut [f32]) -> io::Result<()> {
    let len = record_bytes(output.len(), bits)?;
    if record.len() != len {
        return Err(bad("conditional-memory record length mismatch"));
    }
    let scale = f32::from_le_bytes([record[0], record[1], record[2], record[3]]);
    let used = output.len() * usize::from(bits) % 8;
    if !scale.is_finite()
        || scale.is_sign_negative()
        || (used != 0 && record[len - 1] >> used != 0)
        || (scale == 0.0 && record[4..].iter().any(|&b| b != 0))
    {
        return Err(bad("invalid conditional-memory record"));
    }
    let mut state = 0;
    let mut decoded = [0.0f32; MAX_ROW];
    for (at, value) in decoded[..output.len()].iter_mut().enumerate() {
        state = step(state, bits, read_symbol(record, at, bits));
        *value = if scale == 0.0 {
            0.0
        } else {
            scale * level(state)
        };
        if !value.is_finite() {
            return Err(bad("conditional-memory decode overflow"));
        }
    }
    output.copy_from_slice(&decoded[..output.len()]);
    Ok(())
}

/// Select the smallest candidate meeting a caller-defined row distortion limit.
/// This is an offline numerical gate, NOT a prediction of model intelligence or
/// the runtime gate from conditional-memory research. None means preserve the
/// source representation. No output bytes are changed on rejection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowChoice {
    pub bits: u8,
    pub bytes: usize,
    pub relative_l2: f64,
}

pub fn select_row(
    values: &[f32],
    max_relative_l2: f64,
    output: &mut [u8],
    scratch: &mut RowScratch,
) -> io::Result<Option<RowChoice>> {
    let max_bytes = record_bytes(values.len(), 4)?;
    if output.len() < max_bytes
        || !max_relative_l2.is_finite()
        || max_relative_l2 < 0.0
        || values.iter().any(|v| !v.is_finite())
    {
        return Err(bad("invalid conditional-memory selection inputs"));
    }
    let energy: f64 = values.iter().map(|&v| f64::from(v).powi(2)).sum();
    let mut record = [0u8; MAX_RECORD];
    let mut decoded = [0.0f32; MAX_ROW];
    for bits in 2..=4 {
        let bytes = record_bytes(values.len(), bits)?;
        encode_row(values, bits, &mut record[..bytes], scratch)?;
        decode_row(&record[..bytes], bits, &mut decoded[..values.len()])?;
        let error: f64 = values
            .iter()
            .zip(&decoded)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum();
        let relative_l2 = if energy == 0.0 {
            0.0
        } else {
            (error / energy).sqrt()
        };
        if relative_l2 <= max_relative_l2 {
            output[..bytes].copy_from_slice(&record[..bytes]);
            return Ok(Some(RowChoice {
                bits,
                bytes,
                relative_l2,
            }));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_classification_is_architecture_specific() {
        assert_eq!(
            classify_lookup("qwen4exp", "per_layer_token_embd.weight", &[128, 160003584]),
            Some(LookupKind::HashedNgram)
        );
        for architecture in ["gemma3n", "gemma4"] {
            assert_eq!(
                classify_lookup(architecture, "per_layer_token_embd.weight", &[4096, 100]),
                Some(LookupKind::LayerToken)
            );
        }
        for (architecture, name, shape) in [
            ("unknown", "per_layer_token_embd.weight", &[128, 100][..]),
            ("qwen4exp", "token_embd.weight", &[128, 100][..]),
            ("qwen4exp", "per_layer_token_embd.weight", &[128, 0][..]),
            (
                "qwen4exp",
                "per_layer_token_embd.weight",
                &[128, 100, 1][..],
            ),
            ("qwen4exp", "per_layer_proj.weight", &[128, 100][..]),
        ] {
            assert_eq!(classify_lookup(architecture, name, shape), None);
        }
    }

    #[test]
    fn selection_is_smallest_acceptable_or_preserves_output() {
        let mut scratch = RowScratch::default();
        let row: Vec<_> = (0..128).map(|i| ((i as f32) * 1.37).sin()).collect();
        let mut output = [0x7f; 68];
        assert_eq!(
            select_row(&row, 0.0, &mut output, &mut scratch).unwrap(),
            None
        );
        assert_eq!(output, [0x7f; 68]);
        let result = select_row(&row, 1.0, &mut output, &mut scratch)
            .unwrap()
            .unwrap();
        assert_eq!(result.bits, 2);
        assert!(result.relative_l2 <= 1.0);
        let zero = select_row(&[0.0; 128], 0.0, &mut output, &mut scratch)
            .unwrap()
            .unwrap();
        assert_eq!(zero.bits, 2);
        assert_eq!(zero.relative_l2, 0.0);
        assert!(select_row(&row, f64::NAN, &mut output, &mut scratch).is_err());
    }

    #[test]
    fn row_sizes_and_bounds() {
        assert_eq!(record_bytes(128, 2).unwrap(), 36);
        assert_eq!(record_bytes(128, 3).unwrap(), 52);
        assert_eq!(record_bytes(128, 4).unwrap(), 68);
        assert!(record_bytes(0, 2).is_err());
        assert!(record_bytes(257, 3).is_err());
        assert!(record_bytes(128, 1).is_err());
    }

    #[test]
    fn independent_deterministic_rows_restore_norm() {
        let mut scratch = RowScratch::default();
        for width in [128, 160, 256] {
            let a: Vec<_> = (0..width).map(|i| ((i as f32) * 1.37).sin()).collect();
            let b: Vec<_> = a.iter().map(|x| -x * 0.3).collect();
            for bits in 2..=4 {
                let size = record_bytes(width, bits).unwrap();
                let mut first = vec![0; size];
                let mut other = vec![0; size];
                let mut repeat = vec![0; size];
                encode_row(&a, bits, &mut first, &mut scratch).unwrap();
                encode_row(&b, bits, &mut other, &mut scratch).unwrap();
                encode_row(&a, bits, &mut repeat, &mut scratch).unwrap();
                assert_eq!(first, repeat);
                let mut decoded = vec![0.0; width];
                decode_row(&other, bits, &mut decoded).unwrap();
                decode_row(&first, bits, &mut decoded).unwrap();
                let energy = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>();
                assert!((energy(&decoded) / energy(&a) - 1.0).abs() < 1e-6);
                assert!(
                    decoded
                        .iter()
                        .zip(&a)
                        .map(|(x, y)| f64::from(*x - *y).powi(2))
                        .sum::<f64>()
                        < energy(&a)
                );
            }
        }
    }

    #[test]
    fn rejects_malformed_records_without_partial_output() {
        let mut scratch = RowScratch::default();
        let mut record = [9u8; 5];
        assert!(encode_row(&[f32::NAN], 3, &mut record, &mut scratch).is_err());
        assert_eq!(record, [9; 5]);
        encode_row(&[0.0], 3, &mut record, &mut scratch).unwrap();
        assert_eq!(record, [0; 5]);
        let mut output = [7.0];
        record[4] = 0x80;
        assert!(decode_row(&record, 3, &mut output).is_err());
        assert_eq!(output, [7.0]);
        record[4] = 0;
        decode_row(&record, 3, &mut output).unwrap();
        assert_eq!(output, [0.0]);
        record[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(decode_row(&record, 3, &mut output).is_err());
    }
}
