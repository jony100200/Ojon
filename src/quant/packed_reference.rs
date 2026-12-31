//! Plain reference spec for the fast codec in `packed.rs`: half floats and bit-packed codes.
//! Written from the definitions only (IEEE 754 binary16, round to nearest even; little-endian
//! bit order), in f64 and one bit at a time, so it shares no tricks with the fast code.
//! The tests below prove the fast code equal to it: exhaustively where the input space is small.

/// binary16 -> value, straight from the definition.
pub fn f16_value(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 31) as i32;
    let frac = (h & 0x3ff) as f64;
    match exp {
        0 => sign * frac * 2f64.powi(-24),
        31 if frac == 0.0 => sign * f64::INFINITY,
        31 => f64::NAN,
        _ => sign * (1.0 + frac / 1024.0) * 2f64.powi(exp - 15),
    }
}

/// value -> binary16, round to nearest, ties to even; overflow goes to infinity.
/// NaN is outside the contract: `decode_float` rejects non-finite weights before anything is encoded
/// (the fast `f32_f16` turns NaN into infinity).
/// Searches the 31744 finite magnitudes instead of manipulating bits.
pub fn f16_bits(v: f32) -> u16 {
    let sign: u16 = if v.is_sign_negative() { 0x8000 } else { 0 };
    let a = (v as f64).abs();
    if a.is_infinite() {
        return sign | 0x7c00;
    }
    // largest finite half is 65504; values at or past the midpoint to 2^16 round to infinity
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    // magnitudes are increasing in their bit pattern: binary search the last one <= a
    let (mut lo, mut hi) = (0u16, 0x7bffu16);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if f16_value(mid) <= a { lo = mid } else { hi = mid - 1 }
    }
    if lo == 0x7bff {
        return sign | lo;
    }
    let (below, above) = (f16_value(lo), f16_value(lo + 1));
    let pick = if a - below < above - a { lo } else if above - a < a - below { lo + 1 } else if lo & 1 == 0 { lo } else { lo + 1 };
    sign | pick
}

/// codes -> bytes, one bit at a time, bit k of the stream = bit (k % 8) of byte k / 8.
pub fn pack(codes: &[u8], bits: u8) -> Vec<u8> {
    let mut out = vec![0u8; (codes.len() * bits as usize).div_ceil(8)];
    for (i, &c) in codes.iter().enumerate() {
        for b in 0..bits as usize {
            if c >> b & 1 == 1 {
                let k = i * bits as usize + b;
                out[k / 8] |= 1 << (k % 8);
            }
        }
    }
    out
}

/// bytes -> one code, one bit at a time.
pub fn unpack(bytes: &[u8], bits: u8, index: usize) -> u8 {
    (0..bits as usize).fold(0u8, |c, b| {
        let k = index * bits as usize + b;
        c | ((bytes[k / 8] >> (k % 8)) & 1) << b
    })
}

#[cfg(test)]
mod proof {
    use super::super::{f16_f32, f32_f16, pack_codes, unpack_code};
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[test]
    fn f16_decode_equals_spec_for_every_half() {
        for h in 0..=u16::MAX {
            let (fast, spec) = (f16_f32(h) as f64, f16_value(h));
            assert!(fast == spec || (fast.is_nan() && spec.is_nan()), "{h:#06x}: {fast} vs {spec}");
            if fast == 0.0 {
                assert_eq!(f16_f32(h).is_sign_negative(), h & 0x8000 != 0, "{h:#06x}: sign of zero");
            }
        }
    }

    /// every finite half survives the trip back: decode then encode gives the same bits
    #[test]
    fn f16_round_trip_for_every_finite_half() {
        for h in (0..=u16::MAX).filter(|h| h & 0x7c00 != 0x7c00) {
            assert_eq!(f32_f16(f16_f32(h)), h, "{h:#06x}");
        }
    }

    /// encoding: the exact boundaries (midpoints, ties, subnormal edge, overflow edge) plus 4M random floats
    #[test]
    fn f16_encode_equals_spec_on_boundaries_and_random_floats() {
        let mut probes = vec![0.0f32, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::MIN_POSITIVE, f32::MAX, 65504.0, 65519.99, 65520.0, 1e-8, 2.98e-8, 2.99e-8, 5.96e-8];
        for h in 0..0x7c00u16 {
            let (a, b) = (f16_value(h), f16_value(h + 1));
            let mid = (a + b) / 2.0;
            for v in [a, mid, b] {
                let x = v as f32;
                probes.extend([x, f32::from_bits(x.to_bits().wrapping_sub(1)), f32::from_bits(x.to_bits() + 1)]);
            }
        }
        let mut r = Rng(0x9e3779b97f4a7c15);
        probes.extend((0..4_000_000).map(|_| f32::from_bits(r.next() as u32)).filter(|v| !v.is_nan()));
        for v in probes.into_iter().filter(|v| !v.is_nan()) {
            assert_eq!(f32_f16(v), f16_bits(v), "{v:e} ({:#010x})", v.to_bits());
        }
    }

    /// all 2^32 floats except NaN; ~1 min in release: cargo test --release --lib packed_reference -- --ignored
    #[test]
    #[ignore]
    fn f16_encode_equals_spec_for_every_float() {
        for u in 0..=u32::MAX {
            let v = f32::from_bits(u);
            if !v.is_nan() {
                assert_eq!(f32_f16(v), f16_bits(v), "{u:#010x}");
            }
        }
    }

    #[test]
    fn pack_and_unpack_equal_spec_for_every_width_and_length() {
        let mut r = Rng(7);
        for bits in 1..=8u8 {
            for len in 0..=67usize {
                for _ in 0..20 {
                    let codes: Vec<u8> = (0..len).map(|_| (r.next() as u8) & ((1u16 << bits) - 1) as u8).collect();
                    let spec = pack(&codes, bits);
                    let mut fast = vec![0xa5u8; spec.len()];
                    pack_codes(&codes, bits, &mut fast);
                    assert_eq!(fast, spec, "pack bits={bits} len={len}");
                    for (i, &c) in codes.iter().enumerate() {
                        assert_eq!(unpack_code(&fast, bits, i), c, "unpack bits={bits} i={i}");
                        assert_eq!(unpack(&spec, bits, i), c);
                    }
                }
            }
        }
    }
}
