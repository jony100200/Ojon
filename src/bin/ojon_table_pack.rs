//! ojon_table_pack SOURCE.gguf OUTPUT.gguf BITS [--scaled] [--beam N] [--threads N]
//! Shrinks the word table of a split model to 2, 3 or 4 bits a number (quant::row_trellis). SOURCE is the part of the
//! model that holds only the table. OUTPUT takes its place: the same header, the table as bytes, and `row_trellis.*`
//! keys that tell an engine how to read it. A stopped run goes on where it was.
use ojon_backend::gguf::{inspect_gguf, inspect_gguf_tensors};
use ojon_backend::quant::kquant::f16_to_f32;
use ojon_backend::quant::row_trellis::{levels, Encoder, Layout};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str =
    "usage: ojon_table_pack SOURCE.gguf OUTPUT.gguf BITS [--scaled] [--beam N] [--threads N]";
/// Rows read, encoded and written together.
const PIECE: usize = 1 << 18;
/// Numbers in a block of the source formats.
const BLOCK: usize = 32;
const BYTES_TYPE: u32 = 24;
const IQ4_NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn bad(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

/// The formats word tables come in.
#[derive(Clone, Copy)]
enum Source {
    Q5_0,
    Q5_1,
    Q8_0,
    Iq4Nl,
}

impl Source {
    fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            20 => Self::Iq4Nl,
            _ => return None,
        })
    }

    fn block_bytes(self) -> usize {
        match self {
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Iq4Nl => 18,
        }
    }

    fn decode(self, bytes: &[u8], out: &mut [f32]) {
        let half = |b: &[u8], at: usize| f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]));
        for (b, out) in bytes
            .chunks_exact(self.block_bytes())
            .zip(out.as_chunks_mut::<BLOCK>().0)
        {
            let scale = half(b, 0);
            let (offset, high, low) = match self {
                Self::Q8_0 => {
                    for (out, &code) in out.iter_mut().zip(&b[2..]) {
                        *out = scale * f32::from(code as i8);
                    }
                    continue;
                }
                Self::Q5_0 => (-16.0 * scale, Some(2), 6),
                Self::Q5_1 => (half(b, 2), Some(4), 8),
                Self::Iq4Nl => (0.0, None, 2),
            };
            let high = high.map_or(0, |at| {
                u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
            });
            for (i, out) in out.iter_mut().enumerate() {
                let code = b[low + i % 16] >> (i / 16 * 4) & 15;
                *out = match self {
                    Self::Iq4Nl => scale * f32::from(IQ4_NL[usize::from(code)]),
                    _ => scale * f32::from(code | ((high >> i & 1) as u8) << 4) + offset,
                };
            }
        }
    }
}

struct Options {
    bits: u32,
    scaled: bool,
    beam: usize,
    threads: usize,
}

fn options(args: &[String]) -> io::Result<Options> {
    let number = |s: Option<&String>| {
        s.and_then(|s| s.parse().ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| bad(USAGE))
    };
    let mut rest = args.iter();
    let mut o = Options {
        bits: number(rest.next())? as u32,
        scaled: false,
        beam: 16,
        threads: std::thread::available_parallelism()?.get(),
    };
    while let Some(word) = rest.next() {
        match word.as_str() {
            "--scaled" => o.scaled = true,
            "--beam" => o.beam = number(rest.next())?,
            "--threads" => o.threads = number(rest.next())?,
            _ => return Err(bad(USAGE)),
        }
    }
    Ok(o)
}

fn text(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

/// The source's header with the table's new shape and the keys that explain it.
fn header(
    source: &[u8],
    name: &str,
    dimensions: usize,
    alignment: usize,
    layout: Layout,
    rows: u64,
) -> io::Result<Vec<u8>> {
    let mut entry = Vec::new();
    text(&mut entry, name);
    let end = source
        .windows(entry.len())
        .rposition(|w| w == entry)
        .ok_or_else(|| bad("no table entry in the header"))?;
    let keys = u64::from_le_bytes(source[16..24].try_into().map_err(|_| bad("short header"))?);
    let mut out = source[..16].to_vec();
    out.extend((keys + 3).to_le_bytes());
    out.extend(&source[24..end]);
    for (key, kind, value) in [
        ("columns", 4u32, layout.columns as u32),
        ("bits", 4, layout.bits),
        ("scaled", 4, layout.scaled.into()),
    ] {
        text(&mut out, &format!("row_trellis.{key}"));
        out.extend(kind.to_le_bytes());
        out.extend(value.to_le_bytes());
    }
    out.extend(entry);
    out.extend((dimensions as u32).to_le_bytes());
    for d in 0..dimensions {
        out.extend(
            [layout.row_bytes() as u64, rows]
                .get(d)
                .copied()
                .unwrap_or(1)
                .to_le_bytes(),
        );
    }
    out.extend(BYTES_TYPE.to_le_bytes());
    out.extend(0u64.to_le_bytes());
    out.resize(out.len().next_multiple_of(alignment), 0);
    Ok(out)
}

fn run(args: &[String]) -> io::Result<()> {
    let [source, output, rest @ ..] = args else {
        return Err(bad(USAGE));
    };
    let (source, output, o) = (Path::new(source), Path::new(output), options(rest)?);
    if output.exists() {
        return Err(bad(format!("{} exists already", output.display())));
    }
    let (summary, tensors) = (inspect_gguf(source)?, inspect_gguf_tensors(source)?);
    let [table] = &tensors[..] else {
        return Err(bad("the source must hold the word table and nothing else"));
    };
    let format = Source::from_id(table.storage_type)
        .ok_or_else(|| bad(format!("no reader for tensor type {}", table.storage_type)))?;
    let (columns, rows) = (table.shape[0] as usize, table.elements / table.shape[0]);
    let layout = Layout::new(columns, o.bits, o.scaled)?;
    if !columns.is_multiple_of(BLOCK) {
        return Err(bad("the table's width is not a multiple of its block"));
    }
    let (read, write) = (columns / BLOCK * format.block_bytes(), layout.row_bytes());

    let mut input = File::open(source)?;
    let mut old = vec![0; summary.data_offset as usize];
    input.read_exact(&mut old)?;
    let new = header(
        &old,
        &table.name,
        table.shape.len(),
        summary.alignment as usize,
        layout,
        rows,
    )?;
    let partial = output.with_extension("gguf.partial");
    let mut out = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&partial)?;
    let ready = (out.metadata()?.len().saturating_sub(new.len() as u64) / (PIECE * write) as u64)
        * PIECE as u64;
    if ready > 0 {
        let mut there = vec![0; new.len()];
        out.read_exact(&mut there)?;
        if there != new {
            return Err(bad(format!("{} belongs to another run", partial.display())));
        }
    }
    out.set_len(new.len() as u64 + ready * write as u64)?;
    out.seek(SeekFrom::Start(0))?;
    out.write_all(&new)?;
    out.seek(SeekFrom::End(0))?;
    input.seek(SeekFrom::Start(
        summary.data_offset + table.relative_offset + ready * read as u64,
    ))?;

    let (levels, start, mut done, mut told) = (levels(), Instant::now(), ready, Instant::now());
    let (mut from, mut to) = (vec![0; PIECE * read], vec![0; PIECE * write]);
    while done < rows {
        let n = PIECE.min((rows - done) as usize);
        input.read_exact(&mut from[..n * read])?;
        let share = n.div_ceil(o.threads);
        std::thread::scope(|s| {
            for (from, to) in from[..n * read]
                .chunks(share * read)
                .zip(to[..n * write].chunks_mut(share * write))
            {
                let levels = &levels;
                s.spawn(move || {
                    let (mut encoder, mut row) =
                        (Encoder::new(layout, levels, o.beam), vec![0.0; columns]);
                    for (from, to) in from.chunks_exact(read).zip(to.chunks_exact_mut(write)) {
                        format.decode(from, &mut row);
                        encoder.encode(&row, to);
                    }
                });
            }
        });
        out.write_all(&to[..n * write])?;
        done += n as u64;
        if told.elapsed().as_secs() >= 60 || done == rows {
            told = Instant::now();
            let speed = (done - ready) as f64 / start.elapsed().as_secs_f64();
            println!(
                "{:.1}% done, {speed:.0} rows/s, {:.0} minutes left",
                100.0 * done as f64 / rows as f64,
                (rows - done) as f64 / speed / 60.0
            );
        }
    }
    let end = out.stream_position()?;
    out.set_len(end.next_multiple_of(summary.alignment.into()))?;
    out.sync_all()?;
    drop(out);
    fs::rename(&partial, output)?;
    println!(
        "{}: {rows} rows of {write} bytes, {:.1} GB instead of {:.1}",
        output.display(),
        end as f64 / 1e9,
        summary.file_bytes as f64 / 1e9
    );
    Ok(())
}

fn main() -> ExitCode {
    match run(&std::env::args().skip(1).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ojon_table_pack: {e}");
            ExitCode::FAILURE
        }
    }
}
