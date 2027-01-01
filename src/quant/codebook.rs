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

/// Sizes and signs of eight weights, apart, for the two-bit books (the one-bit book keeps the sign in its codes).
/// Only an even number of minus signs can be stored in IQ2_XXS: the cheapest weight gives way.
fn split_signs(book: Book, x: &mut [f32; ROW], heat: &[f32]) -> u8 {
    if book == Book::Iq1S {
        return 0;
    }
    let mut minus = 0u8;
    for (i, x) in x.iter_mut().enumerate() {
        minus |= u8::from(*x < 0.0) << i;
        *x = x.abs();
    }
    if book == Book::Iq2Xxs && minus.count_ones() % 2 == 1 {
        let cost = |i: &usize| heat[*i] * x[*i] * x[*i];
        let i = (0..ROW).min_by(|a, b| cost(a).total_cmp(&cost(b))).expect("eight weights");
        minus ^= 1 << i;
        x[i] = -x[i];
    }
    minus
}

/// How a block is stored: one unit, and an odd step and a choice of levels per group. `None` for a block of zeros.
struct Plan {
    unit: f32,
    groups: Vec<(i32, usize)>,
}

impl Plan {
    fn scale(&self, book: Book, r: usize) -> (f32, usize) {
        let (step, choice) = self.groups[r * ROW / book.group()];
        (self.unit * (2 * step + 1) as f32, choice)
    }
}

/// Chooses the unit, steps and choices for `size` (signs already taken apart); also the rows for that plan.
fn plan_block(book: Book, size: &[f32; BLOCK], heat: &[f32]) -> Option<(Plan, Vec<u16>)> {
    let (rows, levels, group) = (book.rows(), book.levels(), book.group());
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
        return None;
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
    // The unit is stored as f16; every later choice uses the value an engine will read.
    let unit = f16_to_f32(f32_to_f16(unit));
    let plan = Plan { unit, groups: stored.iter().map(|s| (s.0, s.1)).collect() };
    let picked = (0..BLOCK / ROW)
        .map(|r| {
            let (scale, choice) = plan.scale(book, r);
            pick(rows, &levels[choice], &size[r * ROW..][..ROW], &heat[r * ROW..][..ROW], scale).row
        })
        .collect();
    Some((plan, picked))
}

fn encode_block(book: Book, x: &[f32], heat: &[f32], out: &mut [u8]) {
    out.fill(0);
    let mut size: [f32; BLOCK] = x.try_into().expect("block");
    let mut minus = [0u8; BLOCK / ROW];
    for ((x, h), minus) in size.as_chunks_mut::<ROW>().0.iter_mut().zip(heat.as_chunks::<ROW>().0).zip(&mut minus) {
        *minus = split_signs(book, x, h);
    }
    if let Some((plan, rows)) = plan_block(book, &size, heat) {
        write_block(book, &plan, &rows, &minus, out);
    }
}

/// Writes a planned block with its rows and minus signs.
fn write_block(book: Book, plan: &Plan, rows: &[u16], minus: &[u8; BLOCK / ROW], out: &mut [u8]) {
    let stored = &plan.groups;
    out[..2].copy_from_slice(&f32_to_f16(plan.unit).to_le_bytes());
    let out = &mut out[2..];
    let row = |r: usize| rows[r];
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

/// Rounds `w` (rows × n, n a multiple of 256) knowing how the layer's inputs move together: `f` holds
/// H = U·D·Uᵀ of the inputs, and the error of every eight weights is carried into the weights after them, so the
/// output error `e·H·eᵀ` is what gets lowered, not each weight's own error. Same file format as [`encode_row`];
/// returns the weights an engine reads back. With a diagonal H it gives the same bytes as [`encode_row`].
pub fn encode_carried(book: Book, w: &[f32], f: &super::pooled::Factor, out: &mut [u8]) -> Vec<f32> {
    let (n, bytes) = (f.n, book.block_bytes());
    assert!(n.is_multiple_of(BLOCK) && w.len().is_multiple_of(n) && out.len() == w.len() / BLOCK * bytes);
    let (codes, levels) = (book.rows(), book.levels());
    let mut back = vec![0.0f32; w.len()];
    let mut e = vec![0.0f32; n];
    for ((w, back), out) in w.chunks_exact(n).zip(back.chunks_exact_mut(n)).zip(out.chunks_exact_mut(n / BLOCK * bytes)) {
        for (b, out) in out.chunks_exact_mut(bytes).enumerate() {
            out.fill(0);
            let c0 = b * BLOCK;
            let heat = &f.d[c0..c0 + BLOCK];
            // The target: these weights plus the pull of every error already made in earlier blocks.
            let mut t = [0.0f32; BLOCK];
            t.copy_from_slice(&w[c0..c0 + BLOCK]);
            for (k, &ek) in e[..c0].iter().enumerate() {
                axpy(ek, &f.u[k * n + c0..][..BLOCK], &mut t);
            }
            let mut size = t;
            let mut minus = [0u8; BLOCK / ROW];
            for ((x, h), m) in size.as_chunks_mut::<ROW>().0.iter_mut().zip(heat.as_chunks::<ROW>().0).zip(&mut minus) {
                *m = split_signs(book, x, h);
            }
            let Some((plan, _)) = plan_block(book, &size, heat) else {
                for j in c0..c0 + BLOCK {
                    (back[j], e[j]) = (0.0, w[j]);
                }
                continue;
            };
            let mut rows = [0u16; BLOCK / ROW];
            for r in 0..BLOCK / ROW {
                let j = c0 + r * ROW;
                // V: how the eight pull on each other. r_: what the eight stored values should make, with that pull.
                let v = |a: usize, c: usize| f.u[(j + a) * n + j + c];
                let mut goal = [0.0f32; ROW];
                for i in 0..ROW {
                    goal[i] = t[r * ROW + i] - w[j + i] + (0..=i).map(|k| w[j + k] * v(k, i)).sum::<f32>();
                }
                // The eight values that would meet the goal exactly (V is unit upper: solved in one pass).
                let mut aim = [0.0f32; ROW];
                for i in 0..ROW {
                    aim[i] = goal[i] - (0..i).map(|k| aim[k] * v(k, i)).sum::<f32>();
                }
                let h = &heat[r * ROW..][..ROW];
                minus[r] = split_signs(book, &mut aim, h);
                let (scale, choice) = plan.scale(book, r);
                let lv = &levels[choice];
                let (low, high) = ((lv[0] + lv[1]) / 2.0 * scale, (lv[1] + lv[2]) / 2.0 * scale);
                let key = aim.iter().rev().fold(0, |k, &x| 3 * k + usize::from(x > low) + usize::from(x > high));
                let value = |row: u16, i: usize| {
                    let q = scale * lv[usize::from(codes.codes[usize::from(row)][i])];
                    if minus[r] >> i & 1 == 1 { -q } else { q }
                };
                let (mut best, mut least) = (0u16, f32::INFINITY);
                for &row in &codes.near[key] {
                    let mut loss = 0.0f32;
                    for i in 0..ROW {
                        let made: f32 = (0..=i).map(|k| value(row, k) * v(k, i)).sum();
                        loss += h[i] * (goal[i] - made).powi(2);
                    }
                    if loss < least {
                        (best, least) = (row, loss);
                    }
                }
                rows[r] = best;
                for i in 0..ROW {
                    back[j + i] = value(best, i);
                    e[j + i] = w[j + i] - back[j + i];
                }
                // Carry the new errors into the rest of the block.
                for i in 0..ROW {
                    let rest = (r + 1) * ROW;
                    axpy(e[j + i], &f.u[(j + i) * n + c0 + rest..][..BLOCK - rest], &mut t[rest..]);
                }
            }
            write_block(book, &plan, &rows, &minus, out);
        }
    }
    back
}

fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += a * x;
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

    /// H from inputs that move together: x_t = a·x_(t-1) + noise along the 256·k columns.
    fn moving_together(n: usize, a: f32) -> Vec<f32> {
        (0..n * n).map(|i| a.powi((i / n).abs_diff(i % n) as i32)).collect()
    }

    fn weights(len: usize) -> Vec<f32> {
        let mut seed = 11u32;
        (0..len)
            .map(|_| {
                (0..6)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 17;
                        seed ^= seed << 5;
                        seed as f32 / u32::MAX as f32 - 0.5
                    })
                    .sum::<f32>()
                    * 0.03
            })
            .collect()
    }

    /// e·H·eᵀ over all rows, as a share of w·H·wᵀ.
    fn output_error(w: &[f32], y: &[f32], h: &[f32], n: usize) -> f64 {
        let form = |v: &dyn Fn(usize) -> f32| {
            w.chunks_exact(n)
                .enumerate()
                .map(|(r, _)| {
                    let row: Vec<f64> = (0..n).map(|i| f64::from(v(r * n + i))).collect();
                    (0..n).map(|i| (0..n).map(|j| row[i] * f64::from(h[i * n + j]) * row[j]).sum::<f64>()).sum::<f64>()
                })
                .sum::<f64>()
        };
        form(&|i| w[i] - y[i]) / form(&|i| w[i])
    }

    #[test]
    fn carried_equals_plain_when_inputs_are_independent() {
        let n = 2 * BLOCK;
        let w = weights(4 * n);
        let diag: Vec<f32> = (0..n).map(|i| 1.0 + (i % 7) as f32).collect();
        let mut h = vec![0.0f32; n * n];
        for i in 0..n {
            h[i * n + i] = diag[i];
        }
        let f = crate::quant::pooled::Factor::new(&h, n);
        for book in [Book::Iq2S, Book::Iq2Xxs, Book::Iq1S] {
            let (mut plain, mut carried) = (vec![0u8; w.len() / BLOCK * book.block_bytes()], vec![0u8; w.len() / BLOCK * book.block_bytes()]);
            for (row, out) in w.chunks_exact(n).zip(plain.chunks_exact_mut(n / BLOCK * book.block_bytes())) {
                encode_row(book, row, &diag, out);
            }
            let back = encode_carried(book, &w, &f, &mut carried);
            assert!(plain == carried, "{book:?}: bytes differ");
            let mut y = vec![0.0; n];
            decode_row(book, &carried[..n / BLOCK * book.block_bytes()], &mut y);
            assert_eq!(&back[..n], &y[..], "{book:?}: returned weights are not what an engine reads");
        }
    }

    #[test]
    fn carried_lowers_output_error_when_inputs_move_together() {
        let n = 2 * BLOCK;
        let w = weights(8 * n);
        let h = moving_together(n, 0.9);
        let f = crate::quant::pooled::Factor::new(&h, n);
        let heat: Vec<f32> = (0..n).map(|i| h[i * n + i]).collect();
        for book in [Book::Iq2S, Book::Iq2Xxs, Book::Iq1S] {
            let bytes = n / BLOCK * book.block_bytes();
            let mut plain = vec![0u8; w.len() / BLOCK * book.block_bytes()];
            let mut alone = vec![0.0f32; w.len()];
            for ((row, out), y) in w.chunks_exact(n).zip(plain.chunks_exact_mut(bytes)).zip(alone.chunks_exact_mut(n)) {
                encode_row(book, row, &heat, out);
                decode_row(book, out, y);
            }
            let mut carried = vec![0u8; plain.len()];
            let back = encode_carried(book, &w, &f, &mut carried);
            let mut y = vec![0.0f32; w.len()];
            for (d, y) in carried.chunks_exact(bytes).zip(y.chunks_exact_mut(n)) {
                decode_row(book, d, y);
            }
            assert_eq!(back, y, "{book:?}: returned weights are not what an engine reads");
            let (before, after) = (output_error(&w, &alone, &h, n), output_error(&w, &back, &h, n));
            assert!(after < 0.85 * before, "{book:?}: carried {after:.4} vs plain {before:.4}");
        }
    }
}
