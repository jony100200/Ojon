//! Positional file reads and writes on Windows and Unix, so several threads can share one `File`.

use std::fs::File;
use std::io;

/// Fill `buf` from `file` starting at byte `off`.
pub fn read_exact_at(file: &File, buf: &mut [u8], off: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, off)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let (mut buf, mut off) = (buf, off);
        while !buf.is_empty() {
            match file.seek_read(buf, off)? {
                0 => return Err(io::ErrorKind::UnexpectedEof.into()),
                n => {
                    buf = &mut buf[n..];
                    off += n as u64;
                }
            }
        }
        Ok(())
    }
}

/// Write all of `buf` into `file` starting at byte `off`.
pub fn write_all_at(file: &File, buf: &[u8], off: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.write_all_at(buf, off)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let (mut buf, mut off) = (buf, off);
        while !buf.is_empty() {
            match file.seek_write(buf, off)? {
                0 => return Err(io::ErrorKind::WriteZero.into()),
                n => {
                    buf = &buf[n..];
                    off += n as u64;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn writes_then_reads_back_at_an_offset() {
        let path = std::env::temp_dir().join(format!("ojon-pio-{}.bin", std::process::id()));
        let f = std::fs::OpenOptions::new().create(true).truncate(true).read(true).write(true).open(&path).unwrap();
        super::write_all_at(&f, b"hello", 3).unwrap();
        let mut b = [0u8; 5];
        super::read_exact_at(&f, &mut b, 3).unwrap();
        assert_eq!(&b, b"hello");
        drop(f);
        let _ = std::fs::remove_file(path);
    }
}
