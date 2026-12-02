//! CPU numerical reference for spatiotemporal activation smoothing.
//! This is not an inference kernel or a production checkpoint format.
use super::w4a8::{numeric, stream::ErrorStats};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io;
const MAX_VALUES: usize = 1 << 20;
const MAX_TILE_TOKENS: usize = 64;
const GROUP: usize = 16;
fn invalid(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, s)
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Probe {
    /// T,H,W,C contiguous, channel last.
    pub shape: [usize; 4],
    pub cube: [usize; 3],
    pub values: Vec<f32>,
}
#[derive(Debug, Serialize)]
struct Tile {
    core: Vec<u8>,
    core_scale: f32,
    delta_scale: f32,
    packed: Vec<u8>,
    values: usize,
}
fn scale(max: f64, divisor: f64) -> f32 {
    (max / divisor).max(f64::from(f32::MIN_POSITIVE)) as f32
}
fn int4(x: f64, s: f32) -> u8 {
    ((x / f64::from(s)).round_ties_even().clamp(-7., 7.) as i32 + 7) as u8
}
fn restore(code: u8, s: f32) -> f64 {
    f64::from(code as i32 - 7) * f64::from(s)
}
/// Encode one spatial cube and channel group, then reconstruct from actual bytes.
/// Residuals are relative to the decoded FP8 mean (compensates mean rounding).
fn encode_tile(x: &[f32], channels: usize) -> io::Result<(Tile, Vec<f32>, Vec<f32>)> {
    let tokens = x.len() / channels;
    let means = (0..channels)
        .map(|c| {
            x.iter()
                .skip(c)
                .step_by(channels)
                .map(|&v| f64::from(v))
                .sum::<f64>()
                / tokens as f64
        })
        .collect::<Vec<_>>();
    let cs = scale(means.iter().map(|v| v.abs()).fold(0., f64::max), 448.);
    let core = means
        .iter()
        .map(|&v| numeric::f32_to_e4m3((v / f64::from(cs)).clamp(-448., 448.) as f32))
        .collect::<Vec<_>>();
    let decoded = core
        .iter()
        .map(|&b| f64::from(numeric::e4m3_to_f32(b)) * f64::from(cs))
        .collect::<Vec<_>>();
    let ds = scale(
        x.iter()
            .enumerate()
            .map(|(i, &v)| (f64::from(v) - decoded[i % channels]).abs())
            .fold(0., f64::max),
        7.,
    );
    let direct_scale = scale(x.iter().map(|v| f64::from(v.abs())).fold(0., f64::max), 7.);
    let mut packed = vec![0u8; x.len().div_ceil(2)];
    for (i, &v) in x.iter().enumerate() {
        let code = int4(f64::from(v) - decoded[i % channels], ds);
        packed[i / 2] |= code << ((i % 2) * 4);
    }
    let mut reconstructed = Vec::with_capacity(x.len());
    let mut direct = Vec::with_capacity(x.len());
    for (i, &v) in x.iter().enumerate() {
        let q = (packed[i / 2] >> ((i % 2) * 4)) & 15;
        let y = (decoded[i % channels] + restore(q, ds)) as f32;
        let d = restore(int4(f64::from(v), direct_scale), direct_scale) as f32;
        if !y.is_finite() || !d.is_finite() {
            return Err(invalid("activation reconstruction overflow"));
        }
        reconstructed.push(y);
        direct.push(d);
    }
    Ok((
        Tile {
            core,
            core_scale: cs,
            delta_scale: ds,
            packed,
            values: x.len(),
        },
        reconstructed,
        direct,
    ))
}
pub fn probe(p: &Probe) -> io::Result<Value> {
    let [t, h, w, c] = p.shape;
    let [ct, ch, cw] = p.cube;
    let count = p
        .shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| invalid("activation shape overflow"))?;
    let cube = p
        .cube
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| invalid("cube overflow"))?;
    if count == 0
        || count > MAX_VALUES
        || p.values.len() != count
        || cube == 0
        || cube > MAX_TILE_TOKENS
        || p.values.iter().any(|x| !x.is_finite())
    {
        return Err(invalid(
            "expected finite matching THWC values (max 1M) and nonzero cube (max 64 tokens)",
        ));
    }
    let mut delta = ErrorStats::default();
    let mut direct = ErrorStats::default();
    let mut tiles = 0u64;
    let mut payload = 0u64;
    let mut direct_payload = 0u64;
    for ti in (0..t).step_by(ct) {
        for hi in (0..h).step_by(ch) {
            for wi in (0..w).step_by(cw) {
                for ci in (0..c).step_by(GROUP) {
                    let channels = GROUP.min(c - ci);
                    let mut x = Vec::with_capacity(cube * channels);
                    for tt in ti..ti.saturating_add(ct).min(t) {
                        for hh in hi..hi.saturating_add(ch).min(h) {
                            for ww in wi..wi.saturating_add(cw).min(w) {
                                let i = ((tt * h + hh) * w + ww) * c + ci;
                                x.extend_from_slice(&p.values[i..i + channels]);
                            }
                        }
                    }
                    let (tile, back, baseline) = encode_tile(&x, channels)?;
                    for ((&a, &b), &d) in x.iter().zip(&back).zip(&baseline) {
                        delta.add(a, b)?;
                        direct.add(a, d)?;
                    }
                    // Encoded payload accounting: core bytes, nibble plane, two f32 scales.
                    // Shape/index metadata and runtime padding excluded.
                    payload += (tile.core.len() + tile.packed.len() + 8) as u64;
                    direct_payload += (x.len().div_ceil(2) + 4) as u64;
                    tiles += 1;
                }
            }
        }
    }
    Ok(
        json!({"schema":"ojon.video_delta_probe.v1","shape":p.shape,"cube":p.cube,"channel_group":GROUP,"tiles":tiles,
        "delta_error":delta.json(),"direct_int4_error":direct.json(),"delta_payload_bytes":payload,"direct_payload_bytes":direct_payload,
        "source_f32_bytes":count*4,"runtime_verified":false,"video_quality_verified":false,
        "scope":"CPU activation reconstruction; FP8 E4M3 mean + symmetric INT4 residual; payload excludes metadata/padding"}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn smooth_tokens_improve_over_direct_int4() {
        let p = Probe {
            shape: [2, 2, 2, 16],
            cube: [2, 2, 2],
            values: (0..8)
                .flat_map(|t| (0..16).map(move |c| 0.8 + c as f32 * 0.37 + t as f32 * 0.005))
                .collect(),
        };
        let r = probe(&p).unwrap();
        let a = r["delta_error"]["error_l2_squared"].as_f64().unwrap();
        let b = r["direct_int4_error"]["error_l2_squared"].as_f64().unwrap();
        assert!(a < b * 0.1, "delta {a} direct {b}");
        assert_eq!(r["delta_error"]["elements"], 128);
        assert_eq!(r["delta_payload_bytes"], 88);
    }
    #[test]
    fn border_tiles_odd_nibbles_and_validation() {
        let p = Probe {
            shape: [3, 3, 3, 17],
            cube: [2, 2, 2],
            values: vec![0.; 459],
        };
        let r = probe(&p).unwrap();
        assert_eq!(r["tiles"], 16);
        assert_eq!(r["delta_error"]["elements"], 459);
        assert_eq!(r["delta_error"]["error_l2_squared"], 0.);
        let bad = Probe {
            shape: [1, 1, 1, 1],
            cube: [0, 1, 1],
            values: vec![0.],
        };
        assert!(probe(&bad).is_err());
        let bad = Probe {
            shape: [1, 1, 1, 1],
            cube: [1, 1, 1],
            values: vec![f32::NAN],
        };
        assert!(probe(&bad).is_err());
    }
}
