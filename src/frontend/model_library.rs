//! Bounded filesystem discovery independent of the desktop render loop.
use super::screens::ModelRow;
use ojon_backend::JobHistoryEntry;
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::mpsc,
};
const MAX_MODELS: usize = 200;
const MAX_DIRECTORY_ENTRIES: usize = 400;

fn key(path: &Path) -> String {
    let s = path.to_string_lossy();
    if cfg!(windows) {
        s.to_lowercase()
    } else {
        s.into_owned()
    }
}
fn add(path: PathBuf, made: bool, found: &mut Vec<(PathBuf, bool)>, seen: &mut HashSet<String>) {
    if found.len() < MAX_MODELS && !path.as_os_str().is_empty() && seen.insert(key(&path)) {
        found.push((path, made));
    }
}
pub(super) struct ScanInput {
    found: Vec<(PathBuf, bool)>,
    seen: HashSet<String>,
    folders: Vec<PathBuf>,
}
impl ScanInput {
    pub(super) fn new(
        source: &str,
        history: &[JobHistoryEntry],
        model_directory: Option<&str>,
        outputs: [&str; 2],
    ) -> Self {
        let mut found = Vec::with_capacity(MAX_MODELS);
        let mut seen = HashSet::with_capacity(MAX_MODELS);
        add(PathBuf::from(source.trim()), false, &mut found, &mut seen);
        for job in history.iter().rev() {
            if found.len() >= MAX_MODELS {
                break;
            }
            if let Some(result) = &job.result_artifact {
                add(PathBuf::from(result), true, &mut found, &mut seen);
            }
            add(
                PathBuf::from(&job.source_model),
                false,
                &mut found,
                &mut seen,
            );
        }
        let mut folders = Vec::with_capacity(4);
        let mut dirs = HashSet::with_capacity(4);
        let parent = Path::new(source.trim()).parent();
        for dir in model_directory
            .map(Path::new)
            .into_iter()
            .chain(parent)
            .chain(outputs.into_iter().map(|p| Path::new(p.trim())))
        {
            if !dir.as_os_str().is_empty() && dirs.insert(key(dir)) {
                folders.push(dir.to_path_buf());
            }
        }
        Self {
            found,
            seen,
            folders,
        }
    }
    fn scan(mut self) -> ScanResult {
        for folder in self.folders {
            if self.found.len() >= MAX_MODELS {
                break;
            }
            let Ok(entries) = std::fs::read_dir(folder) else {
                continue;
            };
            for entry in entries.take(MAX_DIRECTORY_ENTRIES).flatten() {
                if self.found.len() >= MAX_MODELS {
                    break;
                }
                let path = entry.path();
                if path.extension().is_some_and(|e| {
                    e.eq_ignore_ascii_case("gguf") || e.eq_ignore_ascii_case("safetensors")
                }) {
                    add(path, false, &mut self.found, &mut self.seen);
                }
            }
        }
        let rows = self
            .found
            .iter()
            .map(|(path, made)| {
                let meta = std::fs::metadata(path).ok();
                let size = meta
                    .as_ref()
                    .filter(|m| m.is_file())
                    .map(|m| {
                        let bytes = m.len() as f64;
                        if bytes >= 1_073_741_824. {
                            format!("{:.2} GiB", bytes / 1_073_741_824.)
                        } else {
                            format!("{:.0} MB", bytes / 1_048_576.)
                        }
                    })
                    .unwrap_or_default();
                ModelRow {
                    name: path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| path.to_string_lossy().into_owned()),
                    folder: path
                        .parent()
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    size,
                    made_by_ojon: *made,
                    missing: meta.is_none(),
                }
            })
            .collect();
        ScanResult {
            rows,
            paths: self.found.into_iter().map(|(p, _)| p).collect(),
        }
    }
}
pub(super) struct ScanResult {
    pub rows: Vec<ModelRow>,
    pub paths: Vec<PathBuf>,
}
/// Exactly one scan worker; repeated requests replace the pending snapshot.
/// A completed outdated scan is discarded when a more recent request exists.
#[derive(Default)]
pub(super) struct Discovery {
    active: Option<mpsc::Receiver<ScanResult>>,
    pending: Option<ScanInput>,
}
impl Discovery {
    pub(super) fn busy(&self) -> bool {
        self.active.is_some()
    }
    pub(super) fn request(&mut self, input: ScanInput) -> std::io::Result<()> {
        if self.active.is_some() {
            self.pending = Some(input);
            return Ok(());
        }
        let (tx, rx) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("ojon-model-discovery".into())
            .spawn(move || {
                let _ = tx.send(input.scan());
            })?;
        self.active = Some(rx);
        Ok(())
    }
    pub(super) fn poll(&mut self) -> std::io::Result<Option<ScanResult>> {
        let result = match &self.active {
            None => return Ok(None),
            Some(rx) => match rx.try_recv() {
                Ok(result) => Ok(result),
                Err(mpsc::TryRecvError::Empty) => return Ok(None),
                Err(mpsc::TryRecvError::Disconnected) => {
                    Err(std::io::Error::other("model scan worker stopped"))
                }
            },
        };
        self.active = None;
        if let Some(next) = self.pending.take() {
            self.request(next)?;
            return Ok(None);
        }
        result.map(Some)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn coalesced_scan_discards_obsolete_results_and_includes_safetensors() {
        let d = std::env::temp_dir().join(format!("ojon-discovery-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let a = d.join("a.gguf");
        let b = d.join("b.safetensors");
        std::fs::write(&a, b"a").unwrap();
        std::fs::write(&b, b"b").unwrap();
        let mut worker = Discovery::default();
        worker
            .request(ScanInput::new("obsolete.gguf", &[], None, ["", ""]))
            .unwrap();
        worker
            .request(ScanInput::new("", &[], Some(d.to_str().unwrap()), ["", ""]))
            .unwrap();
        let start = std::time::Instant::now();
        let result = loop {
            if let Some(r) = worker.poll().unwrap() {
                break r;
            }
            assert!(start.elapsed() < std::time::Duration::from_secs(5));
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        assert_eq!(result.paths.len(), 2);
        assert!(result.paths.contains(&a) && result.paths.contains(&b));
        assert!(!worker.busy());
        std::fs::remove_dir_all(d).unwrap();
    }
}
