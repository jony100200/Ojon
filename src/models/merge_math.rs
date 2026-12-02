//! O7 numerical primitives. No checkpoint I/O or runtime assumptions.
pub(super) const RADIX: usize = 65536;
#[derive(Default)]
pub(super) struct SphericalStats {
    pub aa: f64,
    pub bb: f64,
    pub ab: f64,
}
impl SphericalStats {
    pub fn add(&mut self, a: f64, b: f64) {
        self.aa += a * a;
        self.bb += b * b;
        self.ab += a * b;
    }
    /// Standard model-weight SLERP: interpolate original vectors with
    /// coefficients computed from their normalized dot product.
    /// Degenerate / nearly parallel / antipodal vectors fall back to linear.
    pub fn coefficients(&self, t: f64) -> (f64, f64, bool) {
        if t == 0. || t == 1. {
            return (1. - t, t, false);
        }
        if self.aa == 0. || self.bb == 0. {
            return (1. - t, t, true);
        }
        let dot = (self.ab / (self.aa.sqrt() * self.bb.sqrt())).clamp(-1., 1.);
        if dot.abs() > 0.9995 {
            return (1. - t, t, true);
        }
        let theta = dot.acos();
        (
            ((1. - t) * theta).sin() / theta.sin(),
            (t * theta).sin() / theta.sin(),
            false,
        )
    }
}

/// Exact per-tensor magnitude order statistic using four 16-bit radix passes.
/// Nonnegative finite f64 bit patterns sort in numerical magnitude order.
pub(super) struct Rank {
    pub prefix: u64,
    pub rank: u64,
    pub hist: Vec<u64>,
}
impl Rank {
    pub fn new(k: u64) -> Self {
        Self {
            prefix: 0,
            rank: k,
            hist: vec![0; RADIX],
        }
    }
    pub fn observe(&mut self, bits: u64, shift: u32) {
        if shift == 48 || bits >> (shift + 16) == self.prefix >> (shift + 16) {
            self.hist[((bits >> shift) & 0xffff) as usize] += 1;
        }
    }
    pub fn narrow(&mut self, shift: u32) -> bool {
        for i in (0..RADIX).rev() {
            let count = self.hist[i];
            if self.rank > count {
                self.rank -= count;
            } else if self.rank > 0 {
                self.prefix |= (i as u64) << shift;
                self.hist.fill(0);
                return true;
            }
        }
        false
    }
}
pub(super) struct Trim {
    pub threshold: u64,
    pub ties_left: u64,
}
impl Trim {
    pub fn keep(&mut self, delta: f64) -> bool {
        let b = delta.abs().to_bits();
        if b > self.threshold {
            true
        } else if b == self.threshold && self.ties_left > 0 {
            self.ties_left -= 1;
            true
        } else {
            false
        }
    }
}

/// Weighted sign-consensus disjoint mean. Exact vote ties yield zero.
/// Nonnegative weights vote by signed magnitude; only agreeing deltas
/// contribute to the normalized mean. Return conflict and discarded count.
pub(super) fn disjoint(deltas: &[f64], weights: &[f64]) -> (f64, bool, u64) {
    let mut positive = 0.;
    let mut negative = 0.;
    for (&d, &w) in deltas.iter().zip(weights) {
        if d > 0. {
            positive += w * d;
        } else if d < 0. {
            negative -= w * d;
        }
    }
    let conflict = positive > 0. && negative > 0.;
    let sign = if positive > negative {
        1.
    } else if negative > positive {
        -1.
    } else {
        0.
    };
    let mut sum = 0.;
    let mut denom = 0.;
    let mut discarded = 0;
    for (&d, &w) in deltas.iter().zip(weights) {
        if w == 0. || d == 0. {
            continue;
        }
        if d * sign > 0. {
            sum += w * d;
            denom += w;
        } else {
            discarded += 1;
        }
    }
    (
        if denom > 0. { sum / denom } else { 0. },
        conflict,
        discarded,
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_rank_and_stable_ties() {
        let values = [1., 4., 4., 2., 3.];
        let mut r = Rank::new(2);
        for shift in [48, 32, 16, 0] {
            for &v in &values {
                r.observe(f64::to_bits(v), shift);
            }
            assert!(r.narrow(shift));
        }
        assert_eq!(f64::from_bits(r.prefix), 4.);
        let mut t = Trim {
            threshold: r.prefix,
            ties_left: r.rank,
        };
        assert_eq!(values.map(|v| t.keep(v)), [false, true, true, false, false]);
    }
    #[test]
    fn weighted_conflict_and_exact_vote_tie() {
        assert_eq!(disjoint(&[4., -2., 2.], &[1., 1., 1.]), (3., true, 1));
        assert_eq!(disjoint(&[2., -2.], &[1., 1.]), (0., true, 2));
        assert_eq!(disjoint(&[4., -2.], &[1., 3.]), (-2., true, 1));
    }
}
