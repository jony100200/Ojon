//! Verified KSDPQ251 shard reader. No original weights are needed at lookup.
use super::{invalid, PleDecoder, HEADS, ROW_BYTES, ROW_DIM};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
    sync::Mutex,
};

const HEADER: u64 = 40;
pub const PLE_SHARD_ROWS: u64 = 262_144;

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn digest_valid(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn number(v: &str) -> io::Result<u64> {
    v.parse()
        .map_err(|_| invalid("invalid shard receipt number"))
}

struct Shard {
    file: Mutex<File>,
    start: u64,
    rows: u64,
    checksum: String,
}

impl Shard {
    fn open(
        dir: &Path,
        head: usize,
        start: u64,
        rows: u64,
        base: &str,
        residual: &str,
    ) -> io::Result<Self> {
        let stem = format!("head{head:02}-start{start:08}");
        let mut receipt = String::new();
        File::open(dir.join(format!("{stem}.receipt")))?
            .take(513)
            .read_to_string(&mut receipt)?;
        if receipt.len() > 512 {
            return Err(invalid("oversized shard receipt"));
        }
        let fields: Vec<_> = receipt.split_ascii_whitespace().collect();
        if fields.len() != 6
            || number(fields[0])? != head as u64
            || number(fields[1])? != start
            || number(fields[2])? != rows
            || !digest_valid(fields[3])
            || fields[4] != base
            || fields[5] != residual
        {
            return Err(invalid("shard receipt mismatch"));
        }
        let mut file = File::open(dir.join(format!("{stem}.pq25")))?;
        let expected = rows
            .checked_mul(ROW_BYTES as u64)
            .and_then(|v| v.checked_add(HEADER))
            .ok_or_else(|| invalid("shard length overflow"))?;
        if file.metadata()?.len() != expected {
            return Err(invalid("shard file length mismatch"));
        }
        let mut header = [0u8; HEADER as usize];
        file.read_exact(&mut header)?;
        let field = |i| u64::from_le_bytes(header[i..i + 8].try_into().expect("fixed header"));
        if &header[..8] != b"KSDPQ251"
            || field(8) != head as u64
            || field(16) != start
            || field(24) != rows
            || field(32) != ROW_BYTES as u64
        {
            return Err(invalid("shard header mismatch"));
        }
        // Hash the same open file handle we will read, without allocating the payload.
        let mut digest = Sha256::new();
        digest.update(header);
        let mut buf = [0u8; 64 * 1024];
        let mut remaining = expected - HEADER;
        while remaining != 0 {
            let n = remaining.min(buf.len() as u64) as usize;
            file.read_exact(&mut buf[..n])?;
            digest.update(&buf[..n]);
            remaining -= n as u64;
        }
        if format!("{:x}", digest.finalize()) != fields[3] {
            return Err(invalid("shard checksum mismatch"));
        }
        Ok(Self {
            file: Mutex::new(file),
            start,
            rows,
            checksum: fields[3].to_owned(),
        })
    }

    fn read(&self, row: u64) -> io::Result<[u8; ROW_BYTES]> {
        let local = row
            .checked_sub(self.start)
            .filter(|&i| i < self.rows)
            .ok_or_else(|| invalid("row outside verified shard"))?;
        let mut file = self
            .file
            .lock()
            .map_err(|_| io::Error::other("shard lock poisoned"))?;
        file.seek(SeekFrom::Start(HEADER + local * ROW_BYTES as u64))?;
        let mut bytes = [0; ROW_BYTES];
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}

/// A verified directory of immutable PQ25 shards. The full opener requires every
/// logical row; use the explicitly diagnostic prefix opener only during conversion.
/// Expected dictionary fingerprints must come from a trusted conversion manifest.
/// Keep verified files immutable for the lifetime of the reader.
pub struct PleShardTable {
    decoder: PleDecoder,
    heads: [Vec<Shard>; HEADS],
    sizes: [u64; HEADS],
    verified_rows: u64,
    books: Vec<u8>,
}

impl PleShardTable {
    pub fn open_complete(
        dir: &Path,
        sizes: [u64; HEADS],
        base_sha: &str,
        residual_sha: &str,
    ) -> io::Result<Self> {
        Self::open(dir, sizes, base_sha, residual_sha, false)
    }

    /// Snapshot of the contiguous published prefix, never suitable for inference.
    /// Missing future receipts end the snapshot; malformed published receipts fail.
    pub fn open_diagnostic_prefix(
        dir: &Path,
        sizes: [u64; HEADS],
        base_sha: &str,
        residual_sha: &str,
    ) -> io::Result<Self> {
        Self::open(dir, sizes, base_sha, residual_sha, true)
    }

    fn open(
        dir: &Path,
        sizes: [u64; HEADS],
        base_sha: &str,
        residual_sha: &str,
        prefix: bool,
    ) -> io::Result<Self> {
        if !digest_valid(base_sha)
            || !digest_valid(residual_sha)
            || sizes.iter().any(|&n| n == 0 || n > i32::MAX as u64)
            || sizes
                .iter()
                .try_fold(0u64, |a, &b| a.checked_add(b))
                .filter(|&n| n <= i32::MAX as u64)
                .is_none()
        {
            return Err(invalid("invalid table configuration"));
        }
        fn book(path: &Path, len: usize) -> io::Result<Vec<u8>> {
            let mut v = Vec::with_capacity(len);
            File::open(path)?.take(len as u64 + 1).read_to_end(&mut v)?;
            if v.len() != len {
                return Err(invalid("dictionary length mismatch"));
            }
            Ok(v)
        }
        let base = book(&dir.join("row_only.book"), super::BASE_BYTES)?;
        let residual = book(&dir.join("adapted.book"), super::RESIDUAL_BYTES)?;
        if hash(&base) != base_sha || hash(&residual) != residual_sha {
            return Err(invalid("dictionary fingerprint mismatch"));
        }
        let decoder = PleDecoder::from_books(&base, &residual)?;
        let mut table = Self {
            decoder,
            heads: std::array::from_fn(|_| Vec::new()),
            sizes,
            verified_rows: 0,
            books: [base, residual].concat(),
        };
        for (h, &size) in sizes.iter().enumerate() {
            let mut start = 0;
            while start < size {
                let rows = (size - start).min(PLE_SHARD_ROWS);
                if prefix {
                    let receipt = dir.join(format!("head{h:02}-start{start:08}.receipt"));
                    match receipt.try_exists() {
                        Ok(false) => return Ok(table),
                        Ok(true) => (),
                        Err(e) => return Err(e),
                    }
                }
                let shard = Shard::open(dir, h, start, rows, base_sha, residual_sha)?;
                table.verified_rows += rows;
                table.heads[h].push(shard);
                start += rows;
            }
        }
        Ok(table)
    }

    pub fn verified_rows(&self) -> u64 {
        self.verified_rows
    }

    pub fn is_complete(&self) -> bool {
        self.verified_rows == self.sizes.iter().sum::<u64>()
    }

    /// Number of packed 25-byte rows including the appended dictionary trailer.
    /// The 16 logical head ranges determine the start of padding; padding is not
    /// addressable. The trailer begins at allocated_rows * 25.
    pub fn dense_rows(&self, allocated_rows: u64) -> io::Result<u64> {
        if !self.is_complete() || allocated_rows < self.verified_rows {
            return Err(invalid("incomplete dense PLE table or invalid padding"));
        }
        let trailer = self.books.len().div_ceil(ROW_BYTES) as u64;
        let rows = allocated_rows
            .checked_add(trailer)
            .ok_or_else(|| invalid("dense row count overflow"))?;
        rows.checked_mul(ROW_BYTES as u64)
            .ok_or_else(|| invalid("dense payload overflow"))?;
        Ok(rows)
    }

    /// Write a complete dense I8 tensor payload, validating each shard again
    /// during copying. The caller must discard partial output on any failure.
    pub fn write_dense<W: Write>(&self, allocated_rows: u64, out: &mut W) -> io::Result<u64> {
        let rows = self.dense_rows(allocated_rows)?;
        let mut buf = [0u8; 64 * 1024];
        for shard in self.heads.iter().flatten() {
            let mut file = shard
                .file
                .lock()
                .map_err(|_| io::Error::other("shard lock poisoned"))?;
            file.seek(SeekFrom::Start(0))?;
            let mut header = [0; HEADER as usize];
            file.read_exact(&mut header)?;
            let mut digest = Sha256::new();
            digest.update(header);
            let mut remaining = shard.rows * ROW_BYTES as u64;
            while remaining > 0 {
                let n = remaining.min(buf.len() as u64) as usize;
                file.read_exact(&mut buf[..n])?;
                digest.update(&buf[..n]);
                out.write_all(&buf[..n])?;
                remaining -= n as u64;
            }
            if format!("{:x}", digest.finalize()) != shard.checksum {
                return Err(invalid("shard changed after verification"));
            }
        }
        buf.fill(0);
        let mut remaining = (allocated_rows - self.verified_rows) * ROW_BYTES as u64;
        while remaining > 0 {
            let n = remaining.min(buf.len() as u64) as usize;
            out.write_all(&buf[..n])?;
            remaining -= n as u64;
        }
        out.write_all(&self.books)?;
        let pad = (ROW_BYTES - self.books.len() % ROW_BYTES) % ROW_BYTES;
        out.write_all(&buf[..pad])?;
        Ok(rows * ROW_BYTES as u64)
    }

    /// Head-relative addressing, matching the model's n-gram hash modulo.
    pub fn decode(
        &self,
        head: usize,
        local_row: u64,
        output: &mut [f32; ROW_DIM],
    ) -> io::Result<()> {
        if head >= HEADS || local_row >= self.sizes[head] {
            return Err(invalid("invalid PLE address"));
        }
        let shard = self.heads[head]
            .get((local_row / PLE_SHARD_ROWS) as usize)
            .ok_or_else(|| invalid("unconverted PLE row"))?;
        self.decoder.decode(head, &shard.read(local_row)?, output)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    pub(in crate::quant::ple) struct Temp(pub(in crate::quant::ple) std::path::PathBuf);
    impl Temp {
        pub(in crate::quant::ple) fn new() -> Self {
            let p = std::env::temp_dir().join(format!(
                "ojon-ple-shard-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    pub(in crate::quant::ple) fn fixture(dir: &Path, heads: usize) -> (String, String) {
        let (base, residual) = super::super::tests::books();
        let (b, r) = (hash(&base), hash(&residual));
        fs::write(dir.join("row_only.book"), base).unwrap();
        fs::write(dir.join("adapted.book"), residual).unwrap();
        for h in 0..heads {
            let mut bytes = b"KSDPQ251".to_vec();
            for v in [h as u64, 0, 1, 25] {
                bytes.extend(v.to_le_bytes());
            }
            let mut row = [0xff; ROW_BYTES];
            row[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            bytes.extend(row);
            let stem = format!("head{h:02}-start00000000");
            fs::write(dir.join(format!("{stem}.pq25")), &bytes).unwrap();
            fs::write(
                dir.join(format!("{stem}.receipt")),
                format!("{h} 0 1 {} {b} {r}\n", hash(&bytes)),
            )
            .unwrap();
        }
        (b, r)
    }
    #[test]
    fn complete_and_prefix_are_distinct() {
        let t = Temp::new();
        let (b, r) = fixture(&t.0, 1);
        assert!(PleShardTable::open_complete(&t.0, [1; HEADS], &b, &r).is_err());
        let p = PleShardTable::open_diagnostic_prefix(&t.0, [1; HEADS], &b, &r).unwrap();
        assert_eq!(p.verified_rows(), 1);
        assert!(!p.is_complete());
        let mut incomplete = Vec::new();
        assert!(p.write_dense(16, &mut incomplete).is_err());
        assert!(incomplete.is_empty());
        let mut out = [0.; ROW_DIM];
        p.decode(0, 0, &mut out).unwrap();
        assert_eq!(out, [3.; ROW_DIM]);
        assert!(p.decode(1, 0, &mut out).is_err());
        assert!(p.decode(0, 1, &mut out).is_err());
        drop(p);
        fixture(&t.0, HEADS);
        let p = PleShardTable::open_complete(&t.0, [1; HEADS], &b, &r).unwrap();
        assert!(p.is_complete());
        p.decode(15, 0, &mut out).unwrap();
        assert_eq!(out, [3.; ROW_DIM]);
        let mut dense = Vec::new();
        assert_eq!(p.write_dense(18, &mut dense).unwrap(), (18 + 10508) * 25);
        assert_eq!(dense.len(), (18 + 10508) * 25);
        assert_eq!(&dense[16 * 25..18 * 25], &[0; 50]);
        assert_eq!(&dense[18 * 25..18 * 25 + 8], b"KSPQ2301");
        assert_eq!(&dense[18 * 25 + 197128..18 * 25 + 197136], b"KSR16201");
        assert_eq!(&dense[dense.len() - 20..], &[0; 20]);
    }
    /// Optional local integration test. Paths and trusted fingerprints are
    /// provided by the caller; no model files are included in this repository.
    #[test]
    #[ignore = "requires an actual conversion directory and source checkpoint"]
    fn real_conversion_prefix_parity() {
        use super::super::PleEncoder;
        let dir = std::path::PathBuf::from(std::env::var_os("OJON_PLE_TEST_DIR").unwrap());
        let source = std::env::var_os("OJON_PLE_TEST_SOURCE").unwrap();
        let offset: u64 = std::env::var("OJON_PLE_TEST_OFFSET")
            .unwrap()
            .parse()
            .unwrap();
        let b = std::env::var("OJON_PLE_TEST_BASE_SHA").unwrap();
        let r = std::env::var("OJON_PLE_TEST_RESIDUAL_SHA").unwrap();
        let sizes: [u64; HEADS] = std::env::var("OJON_PLE_TEST_HEAD_SIZES")
            .unwrap()
            .split(',')
            .map(|s| s.parse().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let table = PleShardTable::open_diagnostic_prefix(&dir, sizes, &b, &r).unwrap();
        let verified = table.verified_rows();
        assert!(verified > 0);
        let base = fs::read(dir.join("row_only.book")).unwrap();
        let residual = fs::read(dir.join("adapted.book")).unwrap();
        let gram: Vec<f32> = fs::read(dir.join("head-projection-gram.f32"))
            .unwrap()
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        let encoder = PleEncoder::from_books(&base, &residual, &gram).unwrap();
        let decoder = PleDecoder::from_books(&base, &residual).unwrap();
        let mut source = File::open(source).unwrap();
        let mut global = 0u64;
        let mut remaining = verified;
        let mut checked = 0u64;
        for (h, &size) in sizes.iter().enumerate() {
            let available = size.min(remaining);
            if available == 0 {
                assert!(table.decode(h, 0, &mut [0.; ROW_DIM]).is_err());
                break;
            }
            // Deterministic sampling across the published prefix, including edges.
            for i in 0..64 {
                let local = i * (available - 1) / 63;
                source
                    .seek(SeekFrom::Start(offset + (global + local) * 88))
                    .unwrap();
                let mut raw = [0u8; 88];
                source.read_exact(&mut raw).unwrap();
                let mut packed = Vec::new();
                encoder
                    .encode_q5_rows(h, 1, &mut &raw[..], &mut packed)
                    .unwrap();
                let mut a = [0.; ROW_DIM];
                let mut z = [0.; ROW_DIM];
                decoder.decode(h, &packed, &mut a).unwrap();
                table.decode(h, local, &mut z).unwrap();
                assert!(a.iter().zip(z).all(|(a, b)| a.to_bits() == b.to_bits()));
                checked += 1;
            }
            if available < size {
                assert!(table.decode(h, available, &mut [0.; ROW_DIM]).is_err());
            }
            global += size;
            remaining -= available;
        }
        println!("PLE_REAL_PREFIX verified_rows={verified} sampled_rows={checked} exact_values={} complete={}", checked * ROW_DIM as u64, table.is_complete());
    }

    #[test]
    fn corruption_and_dictionary_mismatch_fail_closed() {
        let t = Temp::new();
        let (b, r) = fixture(&t.0, 1);
        let f = t.0.join("head00-start00000000.pq25");
        let mut bytes = fs::read(&f).unwrap();
        bytes[40] ^= 1;
        fs::write(&f, &bytes).unwrap();
        assert!(PleShardTable::open_diagnostic_prefix(&t.0, [1; HEADS], &b, &r).is_err());
        assert!(
            PleShardTable::open_diagnostic_prefix(&t.0, [1; HEADS], &"0".repeat(64), &r).is_err()
        );
    }
}
