//! Reader for `ks_gram` files: per weight tensor and expert, block-diagonal input Gram matrices
//! (`n_in / HB` blocks of HB×HB f32). Layout: "KSGRAM1", i32 n_tensor, then per tensor: i32 name_len, name,
//! i32 n_expert, i32 n_in, i32 HB, i64 count[n_expert], f32 H[n_expert][n_in/HB][HB][HB].

use super::ldlq_grid::HB;
use super::pio::read_exact_at;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

pub struct Grams {
    file: File,
    index: BTreeMap<String, (usize, usize, u64)>,
}

impl Grams {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut magic = [0u8; 7];
        f.read_exact(&mut magic)?;
        if &magic != b"KSGRAM1" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a ks_gram file"));
        }
        let mut b4 = [0u8; 4];
        let mut rd = |f: &mut File| -> io::Result<usize> { f.read_exact(&mut b4)?; Ok(i32::from_le_bytes(b4) as usize) };
        let mut index = BTreeMap::new();
        for _ in 0..rd(&mut f)? {
            let mut name = vec![0u8; rd(&mut f)?];
            f.read_exact(&mut name)?;
            let (ne, n_in, b) = (rd(&mut f)?, rd(&mut f)?, rd(&mut f)?);
            if b != HB {
                return Err(io::Error::other(format!("block {b} != {HB}")));
            }
            let h_off = f.stream_position()? + 8 * ne as u64;
            index.insert(String::from_utf8_lossy(&name).into_owned(), (ne, n_in, h_off));
            f.seek(SeekFrom::Start(h_off + (ne * n_in * HB * 4) as u64))?;
        }
        Ok(Self { file: f, index })
    }

    /// `ffn_up_exps` reads the same inputs as `ffn_gate_exps`, so it shares that entry.
    fn key(name: &str) -> String {
        name.replace("ffn_up_exps", "ffn_gate_exps")
    }

    /// (n_expert, n_in) of a tensor, if it has statistics.
    pub fn shape(&self, name: &str) -> Option<(usize, usize)> {
        self.index.get(&Self::key(name)).map(|&(ne, n_in, _)| (ne, n_in))
    }

    /// How many input rows (tokens) expert `expert` of a tensor saw while the statistics were collected.
    pub fn samples(&self, name: &str, expert: usize) -> io::Result<u64> {
        let &(ne, _, off) = self.index.get(&Self::key(name)).ok_or_else(|| io::Error::other(format!("no grams for {name}")))?;
        let mut b = [0u8; 8];
        read_exact_at(&self.file, &mut b, off - 8 * ne as u64 + 8 * expert as u64)?;
        Ok(i64::from_le_bytes(b).max(0) as u64)
    }

    /// The `n_in · HB` Gram values of one expert (0 for a dense tensor). Safe to call from several threads.
    pub fn read(&self, name: &str, expert: usize) -> io::Result<Vec<f32>> {
        let &(_, n_in, off) = self.index.get(&Self::key(name)).ok_or_else(|| io::Error::other(format!("no grams for {name}")))?;
        let mut raw = vec![0u8; n_in * HB * 4];
        read_exact_at(&self.file, &mut raw, off + (expert * n_in * HB * 4) as u64)?;
        Ok(raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}
