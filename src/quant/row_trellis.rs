//! Word-table rows as a trellis: 2 to 4 bits a number, every row on its own, any width up to 256.
//!
//! A number is the level that belongs to the last 16 bits written, so each new symbol also refines what the symbols
//! before it said. The encoder keeps the best few paths through a row. A row may start with its own scale; a model
//! that brings every row to the same length after reading it needs none.
use super::conditional_memory::level;
use std::io::{self, ErrorKind};

pub const LONGEST: usize = 256;
/// Mean square of the levels: four uniform 6-bit values added up.
const POWER: f32 = 1365.0;
/// A shorter target than the row itself: the best code word lies inside the sphere of the data.
const SHORTER: f32 = 0.94;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Layout {
    pub columns: usize,
    pub bits: u32,
    /// Rows start with a little-endian f32 that restores their length.
    pub scaled: bool,
}

impl Layout {
    pub fn new(columns: usize, bits: u32, scaled: bool) -> io::Result<Self> {
        if !(1..=LONGEST).contains(&columns) || !(2..=4).contains(&bits) {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "a row trellis takes 1 to 256 columns at 2 to 4 bits",
            ));
        }
        Ok(Self {
            columns,
            bits,
            scaled,
        })
    }

    fn head(self) -> usize {
        if self.scaled {
            4
        } else {
            0
        }
    }

    pub fn row_bytes(self) -> usize {
        self.head() + (self.columns * self.bits as usize).div_ceil(8)
    }
}

/// The level of every 16-bit state.
pub fn levels() -> Vec<f32> {
    (0..=u16::MAX).map(level).collect()
}

pub fn decode(layout: Layout, levels: &[f32], record: &[u8], out: &mut [f32]) {
    let (head, symbols) = record.split_at(layout.head());
    let scale = head.first_chunk().map_or(1.0, |b| f32::from_le_bytes(*b));
    let (mut state, mask) = (0u16, (1u16 << layout.bits) - 1);
    for (at, value) in out.iter_mut().enumerate() {
        let bit = at * layout.bits as usize;
        let low = u16::from(symbols[bit / 8]);
        let high = symbols.get(bit / 8 + 1).map_or(0, |&b| u16::from(b));
        state = state << layout.bits | (low | high << 8) >> (bit % 8) & mask;
        *value = scale * levels[usize::from(state)];
    }
}

/// Encodes rows; keeps its working memory between them.
pub struct Encoder<'a> {
    layout: Layout,
    levels: &'a [f32],
    beam: usize,
    /// Cost and state of the kept paths, and the same for the next number.
    paths: Vec<(f32, u16)>,
    next: Vec<(f32, u16)>,
    /// Cost above, parent and symbol below: sorts like the cost.
    candidates: Vec<u64>,
    /// Parent and symbol of every kept path, `beam` for each number.
    trace: Vec<(u8, u8)>,
}

impl<'a> Encoder<'a> {
    /// More paths (1 to 256) find a better code and take longer.
    pub fn new(layout: Layout, levels: &'a [f32], beam: usize) -> Self {
        let beam = beam.clamp(1, 256);
        let trace = vec![(0, 0); beam * layout.columns];
        Self {
            layout,
            levels,
            beam,
            paths: Vec::new(),
            next: Vec::new(),
            candidates: Vec::new(),
            trace,
        }
    }

    pub fn encode(&mut self, row: &[f32], record: &mut [u8]) {
        record.fill(0);
        let energy: f32 = row.iter().map(|v| v * v).sum();
        if energy == 0.0 || !energy.is_finite() {
            return;
        }
        let size = (energy / row.len() as f32 / POWER).sqrt() / SHORTER;
        self.search(row, size);
        let best =
            (0..self.paths.len()).min_by(|&a, &b| self.paths[a].0.total_cmp(&self.paths[b].0));
        let (bits, head) = (self.layout.bits as usize, self.layout.head());
        let mut path = best.unwrap_or(0);
        for at in (0..row.len()).rev() {
            let (parent, symbol) = self.trace[at * self.beam + path];
            path = parent.into();
            let (byte, shifted) = (head + at * bits / 8, u16::from(symbol) << (at * bits % 8));
            record[byte] |= shifted as u8;
            if shifted > 255 {
                record[byte + 1] |= (shifted >> 8) as u8;
            }
        }
        if self.layout.scaled {
            let mut plain = [0.0; LONGEST];
            record[..4].copy_from_slice(&1f32.to_le_bytes());
            decode(self.layout, self.levels, record, &mut plain[..row.len()]);
            let own: f32 = plain.iter().map(|v| v * v).sum();
            record[..4]
                .copy_from_slice(&(energy / own.max(f32::MIN_POSITIVE)).sqrt().to_le_bytes());
        }
    }

    fn search(&mut self, row: &[f32], size: f32) {
        let (bits, symbols) = (self.layout.bits, 1usize << self.layout.bits);
        self.paths.clear();
        self.paths.push((0.0, 0));
        for (value, trace) in row.iter().zip(self.trace.chunks_mut(self.beam)) {
            let value = value / size;
            self.candidates.clear();
            for (parent, &(cost, state)) in self.paths.iter().enumerate() {
                let first = usize::from(state << bits);
                for (symbol, level) in self.levels[first..first + symbols].iter().enumerate() {
                    let cost = cost + (level - value) * (level - value);
                    self.candidates
                        .push(u64::from(cost.to_bits()) << 32 | (parent * symbols + symbol) as u64);
                }
            }
            if self.candidates.len() > self.beam {
                self.candidates.select_nth_unstable(self.beam - 1);
                self.candidates.truncate(self.beam);
            }
            self.next.clear();
            for (candidate, trace) in self.candidates.iter().zip(trace) {
                let step = *candidate as u32 as usize;
                let (parent, symbol) = (step / symbols, step % symbols);
                let state = self.paths[parent].1 << bits | symbol as u16;
                self.next
                    .push((f32::from_bits((candidate >> 32) as u32), state));
                *trace = (parent as u8, symbol as u8);
            }
            std::mem::swap(&mut self.paths, &mut self.next);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(columns: usize, seed: u32) -> Vec<f32> {
        let wave = |i: usize, s: u32| ((i as u32 * 7919 + s * 104_729 + 13) as f32 * 0.618).sin();
        (0..columns)
            .map(|i| wave(i, seed) + wave(i, seed + 50) + wave(i, seed + 99))
            .collect()
    }

    /// Squared error of the best scaled copy, as a share of the row.
    fn error(a: &[f32], b: &[f32]) -> f32 {
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        1.0 - dot(a, b).powi(2) / (dot(a, a) * dot(b, b))
    }

    #[test]
    fn every_layout_comes_close_to_the_row() {
        let levels = levels();
        for (bits, most) in [(2, 0.13), (3, 0.045), (4, 0.016)] {
            for (columns, scaled) in [(96, false), (128, true), (131, false), (256, true)] {
                let layout = Layout::new(columns, bits, scaled).unwrap();
                let mut encoder = Encoder::new(layout, &levels, 16);
                let mut mean = 0.0;
                for seed in 0..16 {
                    let row = row(columns, seed);
                    let (mut record, mut back) = (vec![0; layout.row_bytes()], vec![0.0; columns]);
                    encoder.encode(&row, &mut record);
                    decode(layout, &levels, &record, &mut back);
                    mean += error(&row, &back) / 16.0;
                    if scaled {
                        let energy = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>();
                        assert!((energy(&back) / energy(&row) - 1.0).abs() < 1e-4);
                    }
                }
                assert!(mean < most, "{layout:?}: {mean}");
            }
        }
    }

    #[test]
    fn rows_do_not_depend_on_each_other() {
        let (levels, layout) = (levels(), Layout::new(96, 2, false).unwrap());
        let (mut one, mut other) = (vec![0; layout.row_bytes()], vec![0; layout.row_bytes()]);
        let mut encoder = Encoder::new(layout, &levels, 16);
        encoder.encode(&row(96, 1), &mut one);
        encoder.encode(&row(96, 2), &mut other);
        encoder.encode(&row(96, 1), &mut other);
        assert_eq!(one, other);
    }

    #[test]
    fn unsupported_shapes_are_refused() {
        assert!(Layout::new(0, 2, false).is_err() && Layout::new(257, 2, false).is_err());
        assert!(Layout::new(96, 1, false).is_err() && Layout::new(96, 5, false).is_err());
    }
}
