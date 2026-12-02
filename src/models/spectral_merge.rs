//! Deterministic two-pass randomized range finder + projected SVD.
//! A is read in row-major order through a repeatable streaming visitor.
//! All computation uses f64; no full dense input matrix is retained.
use std::io;
pub(super) const FACTOR_LIMIT: usize = 128 * 1024 * 1024;
pub(super) const MAX_RANK: usize = 64;
pub(super) const MAX_OVERSAMPLE: usize = 16;
fn invalid(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, s)
}
fn bad(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}

pub(super) fn workspace(
    rows: usize,
    cols: usize,
    rank: usize,
    oversample: usize,
    donors: usize,
) -> io::Result<usize> {
    let l = rank.saturating_add(oversample).min(rows).min(cols);
    let k = rank.min(l);
    let dims = rows
        .checked_add(cols)
        .ok_or_else(|| invalid("spectral dimension overflow"))?;
    // Omega, Y/Q, B, eigensolver matrices, retained donor factors.
    let scratch = cols
        .checked_mul(l)
        .and_then(|x| x.checked_add(rows.checked_mul(l)?))
        .and_then(|x| x.checked_add(cols.checked_mul(l)?))
        .and_then(|x| x.checked_add(l.checked_mul(l)?.checked_mul(4)?))
        .ok_or_else(|| invalid("spectral workspace overflow"))?;
    let factors = dims
        .checked_mul(k)
        .and_then(|x| x.checked_mul(donors))
        .ok_or_else(|| invalid("spectral factor overflow"))?;
    let bytes = scratch
        .checked_add(factors)
        .and_then(|x| x.checked_mul(8))
        .ok_or_else(|| invalid("spectral workspace overflow"))?;
    if bytes > FACTOR_LIMIT {
        return Err(invalid(
            "spectral factors exceed 128 MiB; reduce rank or donors",
        ));
    }
    Ok(bytes)
}
fn random(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / 9007199254740992.0) * 2. - 1.
}
/// Modified Gram-Schmidt twice, dropping numerically dependent columns.
fn orthonormalize(y: &mut [f64], m: usize, l: usize) -> usize {
    let max_norm = (0..l)
        .map(|j| (0..m).map(|i| y[i * l + j].powi(2)).sum::<f64>())
        .fold(0., f64::max)
        .sqrt();
    let mut k = 0;
    for j in 0..l {
        for _ in 0..2 {
            for c in 0..k {
                let dot = (0..m).map(|i| y[i * l + c] * y[i * l + j]).sum::<f64>();
                for i in 0..m {
                    y[i * l + j] -= dot * y[i * l + c];
                }
            }
        }
        let norm = (0..m).map(|i| y[i * l + j].powi(2)).sum::<f64>().sqrt();
        if norm <= max_norm * 1e-12 || norm == 0. {
            continue;
        }
        for i in 0..m {
            y[i * l + k] = y[i * l + j] / norm;
        }
        k += 1;
    }
    k
}
/// Symmetric Jacobi eigensolver; columns of v are eigenvectors.
fn eigen(mut a: Vec<f64>, n: usize) -> io::Result<(Vec<f64>, Vec<f64>)> {
    let mut v = vec![0.; n * n];
    for i in 0..n {
        v[i * n + i] = 1.;
    }
    let scale = a.iter().map(|x| x.abs()).fold(0., f64::max);
    if scale == 0. {
        return Ok((vec![0.; n], v));
    }
    for _ in 0..80 {
        let mut peak = 0f64;
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                peak = peak.max(apq.abs());
                if apq.abs() <= scale * 1e-13 {
                    continue;
                }
                let tau = (a[q * n + q] - a[p * n + p]) / (2. * apq);
                let t = if tau >= 0. { 1. } else { -1. } / (tau.abs() + tau.hypot(1.));
                let c = 1. / (1. + t * t).sqrt();
                let s = t * c;
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.;
                a[q * n + p] = 0.;
                for k in 0..n {
                    if k != p && k != q {
                        let x = a[k * n + p];
                        let y = a[k * n + q];
                        a[k * n + p] = c * x - s * y;
                        a[p * n + k] = a[k * n + p];
                        a[k * n + q] = s * x + c * y;
                        a[q * n + k] = a[k * n + q];
                    }
                    let x = v[k * n + p];
                    let y = v[k * n + q];
                    v[k * n + p] = c * x - s * y;
                    v[k * n + q] = s * x + c * y;
                }
            }
        }
        if peak <= scale * 1e-12 {
            return Ok(((0..n).map(|i| a[i * n + i]).collect(), v));
        }
    }
    Err(bad("spectral eigensolver did not converge"))
}
pub(super) struct Factors {
    pub rank: usize,
    pub left: Vec<f64>,
    pub right: Vec<f64>,
    pub cols: usize,
    pub energy: f64,
    pub captured: f64,
}
impl Factors {
    pub fn value(&self, i: usize, j: usize) -> f64 {
        (0..self.rank)
            .map(|k| self.left[i * self.rank + k] * self.right[k * self.cols + j])
            .sum()
    }
}
/// The scanner must call the visitor once for every matrix element, in
/// row-major order, on each invocation. Two full scans; deterministic seed.
pub(super) fn decompose(
    m: usize,
    n: usize,
    rank: usize,
    oversample: usize,
    mut seed: u64,
    mut scan: impl FnMut(&mut dyn FnMut(usize, f64) -> io::Result<()>) -> io::Result<()>,
) -> io::Result<Factors> {
    workspace(m, n, rank, oversample, 1)?;
    let l = rank.saturating_add(oversample).min(m).min(n);
    let count = m
        .checked_mul(n)
        .ok_or_else(|| invalid("matrix element overflow"))?;
    if l == 0 {
        return Ok(Factors {
            rank: 0,
            left: vec![],
            right: vec![],
            cols: n,
            energy: 0.,
            captured: 0.,
        });
    }
    let omega: Vec<f64> = (0..n * l).map(|_| random(&mut seed)).collect();
    let mut y = vec![0.; m * l];
    let mut energy = 0.;
    let mut seen = 0;
    scan(&mut |idx, a| {
        if idx != seen || idx >= count || !a.is_finite() {
            return Err(bad("invalid spectral scan"));
        }
        seen += 1;
        energy += a * a;
        let (i, j) = (idx / n, idx % n);
        for k in 0..l {
            y[i * l + k] += a * omega[j * l + k];
        }
        Ok(())
    })?;
    if seen != count {
        return Err(bad("short spectral scan"));
    }
    drop(omega);
    let q = orthonormalize(&mut y, m, l);
    if q == 0 {
        return Ok(Factors {
            rank: 0,
            left: vec![],
            right: vec![],
            cols: n,
            energy,
            captured: 0.,
        });
    }
    let mut b = vec![0.; q * n];
    seen = 0;
    scan(&mut |idx, a| {
        if idx != seen || idx >= count || !a.is_finite() {
            return Err(bad("invalid projected scan"));
        }
        seen += 1;
        let (i, j) = (idx / n, idx % n);
        for k in 0..q {
            b[k * n + j] += y[i * l + k] * a;
        }
        Ok(())
    })?;
    if seen != count {
        return Err(bad("short projected scan"));
    }
    let mut gram = vec![0.; q * q];
    for i in 0..q {
        for j in i..q {
            let dot = (0..n).map(|c| b[i * n + c] * b[j * n + c]).sum::<f64>();
            gram[i * q + j] = dot;
            gram[j * q + i] = dot;
        }
    }
    let (vals, v) = eigen(gram, q)?;
    let mut order: Vec<usize> = (0..q).collect();
    order.sort_by(|&a, &b| vals[b].total_cmp(&vals[a]));
    let k = rank.min(q);
    let mut left = vec![0.; m * k];
    let mut right = vec![0.; k * n];
    for (j, &col) in order.iter().take(k).enumerate() {
        for i in 0..m {
            left[i * k + j] = (0..q).map(|s| y[i * l + s] * v[s * q + col]).sum();
        }
        for i in 0..n {
            right[j * n + i] = (0..q).map(|s| v[s * q + col] * b[s * n + i]).sum();
        }
    }
    let captured = right.iter().map(|x| x * x).sum::<f64>();
    if !energy.is_finite() || !captured.is_finite() {
        return Err(bad("nonfinite spectral energy"));
    }
    Ok(Factors {
        rank: k,
        left,
        right,
        cols: n,
        energy,
        captured,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn dense(a: &[f64], m: usize, n: usize, r: usize) -> Factors {
        decompose(m, n, r, 4, 123, |visit| {
            for (i, &v) in a.iter().enumerate() {
                visit(i, v)?;
            }
            Ok(())
        })
        .unwrap()
    }
    #[test]
    fn rank_one_reconstruction() {
        let a = [2., 4., 6., 3., 6., 9.];
        let f = dense(&a, 2, 3, 1);
        for i in 0..2 {
            for j in 0..3 {
                assert!((a[i * 3 + j] - f.value(i, j)).abs() < 1e-9);
            }
        }
        assert!((f.energy - f.captured).abs() < 1e-8);
    }
    #[test]
    fn leading_component_and_zero() {
        let f = dense(&[3., 0., 0., 1.], 2, 2, 1);
        assert!((f.value(0, 0) - 3.).abs() < 1e-9);
        assert!(f.value(1, 1).abs() < 1e-9);
        assert!((f.captured - 9.).abs() < 1e-8);
        let z = dense(&[0.; 6], 2, 3, 1);
        assert_eq!(z.rank, 0);
        assert_eq!(z.value(1, 2), 0.);
    }
    #[test]
    fn non_diagonal_rank_two_and_reproducibility() {
        let a: Vec<f64> = (0..7)
            .flat_map(|i| {
                (0..9).map(move |j| {
                    ((i + 1) * (j + 2)) as f64 + (i as f64 - 2.) * (j as f64 - 4.).powi(2)
                })
            })
            .collect();
        let f = dense(&a, 7, 9, 2);
        let g = dense(&a, 7, 9, 2);
        assert_eq!(f.left, g.left);
        assert_eq!(f.right, g.right);
        let error = (0..7)
            .flat_map(|i| (0..9).map(move |j| (i, j)))
            .map(|(i, j)| (a[i * 9 + j] - f.value(i, j)).powi(2))
            .sum::<f64>();
        assert!(error / f.energy < 1e-20);
        let one = dense(&a, 7, 9, 1);
        let actual = (0..7)
            .flat_map(|i| (0..9).map(move |j| (i, j)))
            .map(|(i, j)| (a[i * 9 + j] - one.value(i, j)).powi(2))
            .sum::<f64>();
        assert!((actual - (one.energy - one.captured)).abs() / one.energy < 1e-10);
    }
    #[test]
    fn workspace_rejects_oversized() {
        assert!(workspace(1_000_000, 1_000_000, 64, 16, 8).is_err());
    }
}
