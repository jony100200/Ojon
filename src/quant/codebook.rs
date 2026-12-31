//! Encoder for the codebook formats of ggml (IQ1_S, IQ2_XXS, IQ2_S): every eight weights become a row of a shared
//! book. Any engine that reads those types reads the result. `heat` says how much each input column matters (its mean
//! square); the encoder lowers `heat · (weight - stored)²`. The books are ggml's (MIT, see THIRD_PARTY_NOTICES).
use super::kquant::{f16_to_f32, f32_to_f16};
use std::sync::OnceLock;

pub const BLOCK: usize = 256;
const ROW: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Book {
    Iq1S,
    Iq2Xxs,
    Iq2S,
}

/// Rows of a book, and for each of the 3^8 ways to round eight weights the rows close to it.
struct Rows {
    codes: Vec<[u8; ROW]>,
    near: Vec<Vec<u16>>,
}

impl Rows {
    fn new(packed: &[u8], shells: usize) -> Self {
        let codes: Vec<[u8; ROW]> = packed
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| std::array::from_fn(|i| (u16::from_le_bytes(*p) >> (2 * i) & 3) as u8))
            .collect();
        let near = (0..3usize.pow(8))
            .map(|key| {
                let (mut k, mut point) = (key, [0i32; ROW]);
                for p in &mut point {
                    (*p, k) = ((k % 3) as i32, k / 3);
                }
                let far = |c: &[u8; ROW]| c.iter().zip(&point).map(|(c, p)| (i32::from(*c) - p).pow(2)).sum::<i32>();
                let away: Vec<i32> = codes.iter().map(far).collect();
                let mut steps = away.clone();
                steps.sort_unstable();
                steps.dedup();
                let limit = if steps[0] == 0 { 0 } else { steps[(shells - 1).min(steps.len() - 1)] };
                (0..codes.len()).filter(|&i| away[i] <= limit).map(|i| i as u16).collect()
            })
            .collect();
        Self { codes, near }
    }
}

/// Eight weights as a row of the book, and what is left of them.
struct Pick {
    row: u16,
    loss: f32,
}

impl Book {
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Iq1S => 50,
            Self::Iq2Xxs => 66,
            Self::Iq2S => 82,
        }
    }

    pub fn ggml_type(self) -> u32 {
        match self {
            Self::Iq1S => 19,
            Self::Iq2Xxs => 16,
            Self::Iq2S => 22,
        }
    }

    fn rows(self) -> &'static Rows {
        static BOOKS: [OnceLock<Rows>; 3] = [const { OnceLock::new() }; 3];
        let (packed, shells): (&[u8], _) = match self {
            Self::Iq1S => (include_bytes!("codebook/thirds_2048.bin"), 2),
            Self::Iq2Xxs => (include_bytes!("codebook/pairs_256.bin"), 2),
            Self::Iq2S => (include_bytes!("codebook/pairs_1024.bin"), 2),
        };
        BOOKS[self as usize].get_or_init(|| Rows::new(packed, shells))
    }

    /// Weights that share a step.
    fn group(self) -> usize {
        if self == Self::Iq2S { 16 } else { 32 }
    }

    fn top_step(self) -> i32 {
        if self == Self::Iq1S { 7 } else { 15 }
    }

    /// What the codes 0, 1, 2 mean, for each of the choices a group has.
    fn levels(self) -> &'static [[f32; 3]] {
        match self {
            Self::Iq1S => &[[-0.875, 0.125, 1.125], [-1.125, -0.125, 0.875]],
            _ => &[[1.0, 3.125, 5.375]],
        }
    }
}

fn pick(rows: &Rows, levels: &[f32; 3], x: &[f32], heat: &[f32], scale: f32) -> Pick {
    let (low, high) = ((levels[0] + levels[1]) / 2.0 * scale, (levels[1] + levels[2]) / 2.0 * scale);
    let key = x.iter().rev().fold(0, |k, &x| 3 * k + usize::from(x > low) + usize::from(x > high));
    let at: [[f32; 3]; ROW] = std::array::from_fn(|i| levels.map(|l| heat[i] * (x[i] - scale * l).powi(2)));
    let mut best = Pick { row: 0, loss: f32::INFINITY };
    for &row in &rows.near[key] {
        let loss: f32 = rows.codes[usize::from(row)].iter().zip(&at).map(|(&c, a)| a[usize::from(c)]).sum();
        if loss < best.loss {
            best = Pick { row, loss };
        }
    }
    best
}

/// The least-squares scale of a group whose rows are chosen: (Σ heat·x·q, Σ heat·q²).
fn fit(rows: &Rows, levels: &[f32; 3], picks: &[Pick], x: &[f32], heat: &[f32]) -> (f32, f32) {
    let (mut a, mut b) = (0.0, 0.0);
    for ((p, x), h) in picks.iter().zip(x.as_chunks::<ROW>().0).zip(heat.as_chunks::<ROW>().0) {
        for ((&c, x), h) in rows.codes[usize::from(p.row)].iter().zip(x).zip(h) {
            let q = levels[usize::from(c)];
            a += h * x * q;
            b += h * q * q;
        }
    }
    (a, b)
}

/// The scale of a group, and which levels it uses.
struct Group {
    choice: usize,
    scale: f32,
}

fn choose(rows: &Rows, levels: &[f32; 3], x: &[f32], heat: &[f32], scale: f32) -> Vec<Pick> {
    x.as_chunks::<ROW>().0.iter().zip(heat.as_chunks::<ROW>().0).map(|(x, h)| pick(rows, levels, x, h, scale)).collect()
}

/// Encodes `x` (a multiple of 256 weights, one row) into `out`.
pub fn encode_row(book: Book, x: &[f32], heat: &[f32], out: &mut [u8]) {
    assert!(x.len().is_multiple_of(BLOCK) && x.len() == heat.len() && out.len() == x.len() / BLOCK * book.block_bytes());
    for ((x, heat), out) in x
        .as_chunks::<BLOCK>().0.iter()
        .zip(heat.as_chunks::<BLOCK>().0)
        .zip(out.chunks_exact_mut(book.block_bytes()))
    {
        encode_block(book, x, heat, out);
    }
}

fn encode_block(book: Book, x: &[f32], heat: &[f32], out: &mut [u8]) {
    let (rows, levels, group) = (book.rows(), book.levels(), book.group());
    out.fill(0);
    // Sizes and signs apart for the two-bit books; the one-bit book keeps the sign in its codes.
    let mut size: [f32; BLOCK] = x.try_into().expect("block");
    let mut minus = [0u8; BLOCK / ROW];
    if book != Book::Iq1S {
        for ((x, h), minus) in size.as_chunks_mut::<ROW>().0.iter_mut().zip(heat.as_chunks::<ROW>().0).zip(&mut minus) {
            for (i, x) in x.iter_mut().enumerate() {
                *minus |= u8::from(*x < 0.0) << i;
                *x = x.abs();
            }
            // Only an even number of minus signs can be stored: the cheapest weight gives way.
            if book == Book::Iq2Xxs && minus.count_ones() % 2 == 1 {
                let cost = |i: &usize| h[*i] * x[*i] * x[*i];
                let i = (0..ROW).min_by(|a, b| cost(a).total_cmp(&cost(b))).expect("eight weights");
                *minus ^= 1 << i;
                x[i] = -x[i];
            }
        }
    }
    let groups: Vec<Group> = size
        .chunks_exact(group)
        .zip(heat.chunks_exact(group))
        .map(|(x, h)| {
            let peak = x.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let (mut best, mut least) = (Group { choice: 0, scale: 0.0 }, f32::INFINITY);
            if peak < 1e-12 {
                return best;
            }
            for (choice, levels) in levels.iter().enumerate() {
                for step in 0..12 {
                    let scale = peak / levels[2] * (0.42 + 0.055 * step as f32);
                    let picks = choose(rows, levels, x, h, scale);
                    let (a, b) = fit(rows, levels, &picks, x, h);
                    // Loss after the best scale for these rows, less the part all choices share.
                    let loss = if a > 0.0 { -a * a / b.max(1e-30) } else { 0.0 };
                    if loss < least {
                        least = loss;
                        best = Group { choice, scale: (a / b.max(1e-30)).max(0.0) };
                    }
                }
            }
            best
        })
        .collect();
    let top = book.top_step();
    let peak = groups.iter().fold(0.0f32, |m, g| m.max(g.scale));
    if peak == 0.0 {
        return;
    }
    // The block keeps one unit and an odd step per group; rows are chosen again for the steps as stored.
    let mut unit = peak / (2 * top + 1) as f32;
    let mut stored: Vec<(i32, usize, Vec<Pick>)> = Vec::new();
    for _ in 0..2 {
        stored = groups
            .iter()
            .zip(size.chunks_exact(group).zip(heat.chunks_exact(group)))
            .map(|(g, (x, h))| {
                let step = ((g.scale / unit - 1.0) / 2.0).round_ties_even().clamp(0.0, top as f32) as i32;
                (step, g.choice, choose(rows, &levels[g.choice], x, h, unit * (2 * step + 1) as f32))
            })
            .collect();
        let (mut a, mut b) = (0.0, 0.0);
        for ((step, choice, picks), (x, h)) in stored.iter().zip(size.chunks_exact(group).zip(heat.chunks_exact(group))) {
            let (x, y) = fit(rows, &levels[*choice], picks, x, h);
            let odd = (2 * step + 1) as f32;
            a += x * odd;
            b += y * odd * odd;
        }
        if a > 0.0 {
            unit = a / b;
        }
    }
    out[..2].copy_from_slice(&f32_to_f16(unit).to_le_bytes());
    let out = &mut out[2..];
    let row = |r: usize| stored[r * ROW / group].2[r % (group / ROW)].row;
    match book {
        Book::Iq2Xxs => {
            for (g, out) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let mut high = (stored[g].0 as u32) << 28;
                for k in 0..4 {
                    out[k] = row(4 * g + k) as u8;
                    high |= u32::from(minus[4 * g + k] & 127) << (7 * k);
                }
                out[4..].copy_from_slice(&high.to_le_bytes());
            }
        }
        Book::Iq2S => {
            for r in 0..BLOCK / ROW {
                out[r] = row(r) as u8;
                out[32 + r] = minus[r];
                out[64 + r / 4] |= ((row(r) >> 8) as u8) << (2 * (r % 4));
            }
            for (g, s) in stored.iter().enumerate() {
                out[72 + g / 2] |= (s.0 as u8) << (4 * (g % 2));
            }
        }
        Book::Iq1S => {
            for (g, s) in stored.iter().enumerate() {
                let mut high = (s.0 as u16) << 12 | (s.1 as u16) << 15;
                for k in 0..4 {
                    out[4 * g + k] = row(4 * g + k) as u8;
                    high |= (row(4 * g + k) >> 8) << (3 * k);
                }
                out[32 + 2 * g..][..2].copy_from_slice(&high.to_le_bytes());
            }
        }
    }
}

/// The weights an engine reads back from `data`.
pub fn decode_row(book: Book, data: &[u8], out: &mut [f32]) {
    let (rows, group) = (book.rows(), book.group());
    for (b, out) in data.chunks_exact(book.block_bytes()).zip(out.as_chunks_mut::<BLOCK>().0) {
        let short = |at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
        let unit = f16_to_f32(short(0));
        let b = &b[2..];
        for (r, out) in out.as_chunks_mut::<ROW>().0.iter_mut().enumerate() {
            let g = r * ROW / group;
            let (row, step, choice, minus) = match book {
                Book::Iq2Xxs => {
                    let high = u32::from_le_bytes([b[8 * g + 4], b[8 * g + 5], b[8 * g + 6], b[8 * g + 7]]);
                    let signs = (high >> (7 * (r % 4)) & 127) as u8;
                    (usize::from(b[8 * g + r % 4]), high >> 28, 0, signs | ((signs.count_ones() % 2) as u8) << 7)
                }
                Book::Iq2S => {
                    let row = usize::from(b[r]) | usize::from(b[64 + r / 4] >> (2 * (r % 4)) & 3) << 8;
                    (row, u32::from(b[72 + g / 2] >> (4 * (g % 2)) & 15), 0, b[32 + r])
                }
                Book::Iq1S => {
                    let high = usize::from(u16::from_le_bytes([b[32 + 2 * g], b[33 + 2 * g]]));
                    let row = usize::from(b[r]) | (high >> (3 * (r % 4)) & 7) << 8;
                    (row, (high >> 12 & 7) as u32, high >> 15, 0)
                }
            };
            let scale = unit * (2 * step + 1) as f32;
            for (i, (out, &c)) in out.iter_mut().zip(&rows.codes[row]).enumerate() {
                let value = scale * book.levels()[choice][usize::from(c)];
                *out = if minus >> i & 1 == 1 { -value } else { value };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closeness_and_size() {
        let mut seed = 7u32;
        let mut flat = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32 - 0.5
        };
        let x: Vec<f32> = (0..64 * BLOCK).map(|_| (0..6).map(|_| flat()).sum::<f32>() * 0.03).collect();
        let heat: Vec<f32> = (0..x.len()).map(|i| 1.0 + (i % 5) as f32).collect();
        for (book, limit) in [(Book::Iq2S, 0.062), (Book::Iq2Xxs, 0.115), (Book::Iq1S, 0.235)] {
            let mut out = vec![0; x.len() / BLOCK * book.block_bytes()];
            encode_row(book, &x, &heat, &mut out);
            let mut y = vec![0.0; x.len()];
            decode_row(book, &out, &mut y);
            let sum = |f: &dyn Fn(usize) -> f32| (0..x.len()).map(|i| heat[i] * f(i)).sum::<f32>();
            let loss = sum(&|i| (x[i] - y[i]).powi(2)) / sum(&|i| x[i] * x[i]);
            assert!(loss < limit, "{book:?}: {loss}");
        }
        let mut out = [1; 82];
        encode_row(Book::Iq2S, &[0.0; BLOCK], &[1.0; BLOCK], &mut out);
        assert_eq!(out, [0; 82]);
    }
}
