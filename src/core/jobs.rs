//! Capture factual, bounded, line-oriented subprocess output for the native GUI.
//! Both stdout and stderr are read concurrently to avoid pipe deadlocks.
//! No fake completion percentages, inferred GPU usage or synthetic progress.

use std::io::Read;
use std::io::{self, BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static JOB_CANCEL_REQUESTED: AtomicBool = AtomicBool::new(false);
static JOB_SEQ: AtomicU64 = AtomicU64::new(1);

/// Request cooperative/immediate cancellation of any active Ojon subprocess job.
pub fn request_job_cancel() {
    JOB_CANCEL_REQUESTED.store(true, Ordering::SeqCst);
}

/// Clear the cancellation flag before starting a new job.
pub fn clear_job_cancel() {
    JOB_CANCEL_REQUESTED.store(false, Ordering::SeqCst);
}

/// Returns true when the user or caller has requested cancellation.
pub fn is_job_cancelled() -> bool {
    JOB_CANCEL_REQUESTED.load(Ordering::SeqCst)
}

/// Peak memory is the model subprocess working-set high-water mark where
/// the host OS exposes it, not whole-system RAM, allocator commit or GPU VRAM.
#[cfg(windows)]
fn peak_process_ram(child: &Child) -> Option<u64> {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    struct Counters {
        cb: u32,
        faults: u32,
        peak_ws: usize,
        working_ws: usize,
        peak_paged: usize,
        paged: usize,
        peak_nonpaged: usize,
        nonpaged: usize,
        pagefile: usize,
        peak_pagefile: usize,
    }
    #[link(name = "psapi")]
    extern "system" {
        fn GetProcessMemoryInfo(process: *mut c_void, counters: *mut Counters, cb: u32) -> i32;
    }
    let mut value = Counters {
        cb: std::mem::size_of::<Counters>() as u32,
        faults: 0,
        peak_ws: 0,
        working_ws: 0,
        peak_paged: 0,
        paged: 0,
        peak_nonpaged: 0,
        nonpaged: 0,
        pagefile: 0,
        peak_pagefile: 0,
    };
    let size = value.cb;
    let success =
        unsafe { GetProcessMemoryInfo(child.as_raw_handle(), &mut value, size) };
    if success == 0 {
        None
    } else {
        Some(value.peak_ws as u64)
    }
}
#[cfg(target_os = "linux")]
fn peak_process_ram(child: &Child) -> Option<u64> {
    let status = std::fs::read_to_string(format!("/proc/{}/status", child.id())).ok()?;
    let kb = status
        .lines()
        .find(|v| v.starts_with("VmHWM:"))?
        .split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()?;
    kb.checked_mul(1024)
}
#[cfg(not(any(windows, target_os = "linux")))]
fn peak_process_ram(_child: &Child) -> Option<u64> {
    None
}

pub struct CapturedProcess {
    pub output: Output,
    pub peak_ram_bytes: Option<u64>,
}

/// Bounded output for untrusted local model executables. Both pipes are
/// drained concurrently even after reaching the configured memory cap.
/// On timeout the child is killed and reaped; no success receipt is produced.
pub fn capture_with_timeout(
    cmd: &mut Command,
    limit: usize,
    timeout: Duration,
) -> io::Result<Output> {
    capture_with_timeout_measured(cmd, limit, timeout).map(|r| r.output)
}
/// Also records actual child-process peak working set, if available.
pub fn capture_with_timeout_measured(
    cmd: &mut Command,
    limit: usize,
    timeout: Duration,
) -> io::Result<CapturedProcess> {
    if limit == 0 || limit > 16 * 1024 * 1024 || timeout.is_zero() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid capture limit or timeout",
        ));
    }
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    fn drain<R: Read>(mut pipe: R, limit: usize) -> io::Result<(Vec<u8>, bool)> {
        let mut data = Vec::new();
        let mut extra = false;
        let mut block = [0u8; 8192];
        loop {
            let n = pipe.read(&mut block)?;
            if n == 0 {
                break;
            }
            let room = limit.saturating_sub(data.len());
            data.extend_from_slice(&block[..n.min(room)]);
            if n > room {
                extra = true;
            }
        }
        Ok((data, extra))
    }
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| io::Error::other("missing stdout pipe"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| io::Error::other("missing stderr pipe"))?;
    let out = thread::spawn(move || drain(stdout, limit));
    let err = thread::spawn(move || drain(stderr, limit));
    let started = Instant::now();
    let mut timed_out = false;
    let mut cancelled = false;
    let mut peak_ram_bytes = peak_process_ram(&child);
    let status = loop {
        if let Some(value) = peak_process_ram(&child) {
            peak_ram_bytes = Some(peak_ram_bytes.unwrap_or(0).max(value));
        }
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if is_job_cancelled() {
            cancelled = true;
            let _ = child.kill();
            break child.wait()?;
        }
        if started.elapsed() > timeout {
            timed_out = true;
            let _ = child.kill();
            break child.wait()?;
        }
        thread::sleep(Duration::from_millis(100));
    };
    let stdout = out
        .join()
        .map_err(|_| io::Error::other("stdout worker panicked"))??;
    let stderr = err
        .join()
        .map_err(|_| io::Error::other("stderr worker panicked"))??;
    if cancelled {
        return Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "Ojon job cancelled by user",
        ));
    }
    if timed_out {
        return Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "model backend exceeded execution timeout",
        ));
    }
    if stdout.1 || stderr.1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "backend output exceeded capture size limit",
        ));
    }
    Ok(CapturedProcess {
        output: Output {
            status,
            stdout: stdout.0,
            stderr: stderr.0,
        },
        peak_ram_bytes,
    })
}

const MAX_LINE_BYTES: usize = 2048;
const MAX_TOTAL_LOG_BYTES: usize = 8 * 1024 * 1024;

/// Build a `Command` for an external tool from a user-supplied path.
///
/// On Windows the loader derives the executable's own directory, the first
/// place dependent DLLs are searched, from the path string as given. A path
/// with forward slashes (common from shells, JSON and cross-platform scripts)
/// can make that lookup miss, so the tool's `ggml.dll` / `llama.dll` are then
/// picked up from PATH, and an older copy there fails with
/// `0xc0000139` (entry point not found). Normalise to backslashes first.
pub fn tool_command(tool: &Path) -> Command {
    let mut cmd = if cfg!(windows) && tool.to_string_lossy().contains('/') {
        Command::new(tool.to_string_lossy().replace('/', "\\"))
    } else {
        Command::new(tool)
    };
    if let Some(path) = sycl_runtime_path(tool) {
        cmd.env("PATH", path);
        if std::env::var_os("ONEAPI_DEVICE_SELECTOR").is_none() {
            cmd.env("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu");
        }
    }
    cmd
}

/// A SYCL llama.cpp build (ggml-sycl.dll beside the tool) needs Intel's oneAPI runtime
/// DLLs. Without them Windows exits 0xC0000135 before the tool prints anything. Returns
/// PATH with the installed runtime folders first, or None when the tool is not SYCL or
/// no runtime is installed. The install root comes from ONEAPI_ROOT, else the standard
/// install location; only folders that exist are added.
fn sycl_runtime_path(tool: &Path) -> Option<std::ffi::OsString> {
    if !cfg!(windows) || !tool.parent()?.join("ggml-sycl.dll").is_file() {
        return None;
    }
    let root = std::env::var_os("ONEAPI_ROOT").map(PathBuf::from).or_else(|| {
        std::env::var_os("ProgramFiles(x86)").map(|p| PathBuf::from(p).join("Intel").join("oneAPI"))
    })?;
    let parts = [
        "compiler/latest/bin", "mkl/latest/bin", "tbb/latest/bin", "umf/latest/bin", "tcm/latest/bin",
        "compiler/latest/bin/compiler", "dnnl/latest/bin",
    ];
    let mut dirs: Vec<PathBuf> = vec![tool.parent()?.to_path_buf()];
    dirs.extend(parts.iter().map(|p| root.join(p)).filter(|d| d.is_dir()));
    if dirs.len() == 1 {
        return None;
    }
    if let Some(old) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&old));
    }
    std::env::join_paths(dirs).ok()
}

/// Streams stdout/stderr text from an existing, explicitly selected backend.
/// The callback must be cheap; GUI callers should forward events to a channel.
/// Lines longer than MAX_LINE_BYTES are split into fragments to bound memory.
/// Total display output is limited; conversion continues even after that limit.
/// The default bound is 4 hours; users may explicitly configure a longer
/// legitimate conversion via OJON_JOB_TIMEOUT_SECONDS (5..=604800, i.e. up to 7 days).
/// This is a local process limit, not a model performance estimate.
pub fn run_with_log<F>(cmd: &mut Command, emit: F) -> io::Result<()>
where
    F: FnMut(&str),
{
    run_with_log_timeout(cmd, job_timeout()?, emit)
}

/// Same bound as `run_with_log`, but the child's stdout is written verbatim to
/// a new file (`create_new`, never overwritten) while stderr still streams to
/// `emit`. For tools whose stdout is one large data document (for example
/// `llama-embedding --embd-output-format json`): the line splitter and the
/// display cap of the streaming path would truncate it.
pub fn run_with_log_to_file<F>(cmd: &mut Command, stdout_file: &Path, emit: F) -> io::Result<()>
where
    F: FnMut(&str),
{
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(stdout_file)?;
    run_streaming(cmd, Some(file), job_timeout()?, emit)
}

const MIN_JOB_TIMEOUT_SECS: u64 = 5;
const MAX_JOB_TIMEOUT_SECS: u64 = 604800;

fn parse_job_timeout(raw: Option<&str>) -> io::Result<Duration> {
    let raw = match raw {
        Some(r) => r,
        None => return Ok(Duration::from_secs(4 * 3600)),
    };
    // Trim: cmd.exe `set X=172800 && ...` stores "172800 " (found on the 27B run).
    let seconds = raw.trim().parse::<u64>().map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    if (MIN_JOB_TIMEOUT_SECS..=MAX_JOB_TIMEOUT_SECS).contains(&seconds) {
        Ok(Duration::from_secs(seconds))
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("OJON_JOB_TIMEOUT_SECONDS must be {MIN_JOB_TIMEOUT_SECS}..={MAX_JOB_TIMEOUT_SECS}"),
        ))
    }
}

/// The subprocess bound used by `run_with_log`: 4 hours unless
/// OJON_JOB_TIMEOUT_SECONDS (5..=604800) says otherwise.
fn job_timeout() -> io::Result<Duration> {
    match std::env::var("OJON_JOB_TIMEOUT_SECONDS") {
        Ok(raw) => parse_job_timeout(Some(&raw)),
        Err(std::env::VarError::NotPresent) => parse_job_timeout(None),
        Err(e) => Err(io::Error::new(io::ErrorKind::InvalidInput, e)),
    }
}

/// Bound even silent subprocesses. Timeout kills and reaps the selected
/// direct child, closes the receiver and never claims successful output.
pub fn run_with_log_timeout<F>(cmd: &mut Command, timeout: Duration, emit: F) -> io::Result<()>
where
    F: FnMut(&str),
{
    run_streaming(cmd, None, timeout, emit)
}

fn run_streaming<F>(
    cmd: &mut Command,
    stdout_file: Option<std::fs::File>,
    timeout: Duration,
    mut emit: F,
) -> io::Result<()>
where
    F: FnMut(&str),
{
    if timeout.is_zero() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "external backend timeout must be positive",
        ));
    }
    let started = Instant::now();
    let to_file = stdout_file.is_some();
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(match stdout_file {
            Some(file) => Stdio::from(file),
            None => Stdio::piped(),
        })
        .stderr(Stdio::piped())
        .spawn()?;

    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| io::Error::other("missing stderr pipe"))?;
    let (tx, rx) = mpsc::sync_channel::<String>(64);

    let mut readers = Vec::new();
    if !to_file {
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("missing stdout pipe"))?;
        let tx = tx.clone();
        readers.push(thread::spawn(move || read_pipe(stdout, tx, "stdout")));
    }
    readers.push(thread::spawn(move || read_pipe(stderr, tx, "stderr")));

    // Drain both pipes until they close. Even after reaching the display cap,
    // keep consuming to avoid stalling the converter.
    let mut forwarded = 0usize;
    loop {
        if is_job_cancelled() {
            let _ = child.kill();
            let _ = child.wait();
            drop(rx);
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "Ojon job cancelled by user",
            ));
        }
        let remaining = timeout.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            let _ = child.kill();
            let _ = child.wait();
            drop(rx);
            // Detached readers exit once the killed process closes its pipes;
            // joining a pipe inherited by a grandchild would reintroduce a
            // potentially unbounded wait on this error path.
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "external backend exceeded Ojon subprocess timeout",
            ));
        }
        match rx.recv_timeout(remaining.min(Duration::from_millis(250))) {
            Ok(line) => {
                if forwarded < MAX_TOTAL_LOG_BYTES {
                    forwarded = forwarded.saturating_add(line.len());
                    emit(&line);
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    let mut reader_errors = Vec::new();
    for reader in readers {
        match reader.join() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => reader_errors.push(e),
            Err(_) => reader_errors.push(io::Error::other("backend output reader panicked")),
        }
    }
    let status = child.wait()?;
    if !status.success() {
        return Err(io::Error::other(format!(
            "external backend exited with {status}"
        )));
    }
    if let Some(error) = reader_errors.into_iter().next() {
        return Err(error);
    }
    Ok(())
}
fn read_pipe<R: io::Read>(input: R, tx: mpsc::SyncSender<String>, stream: &str) -> io::Result<()> {
    let mut reader = BufReader::new(input);
    let mut partial = Vec::new();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if !partial.is_empty() {
                let line = String::from_utf8_lossy(&partial);
                let _ = tx.send(format!("[{stream}] {line}"));
            }
            return Ok(());
        }
        let newline = available.iter().position(|b| *b == b'\n');
        let take = newline.map(|n| n + 1).unwrap_or(available.len());
        let mut consumed = 0;
        while consumed < take {
            let room = MAX_LINE_BYTES.saturating_sub(partial.len());
            let chunk = room.min(take - consumed);
            partial.extend_from_slice(&available[consumed..consumed + chunk]);
            consumed += chunk;
            if partial.len() == MAX_LINE_BYTES {
                let line = String::from_utf8_lossy(&partial);
                if tx.send(format!("[{stream}] {line}")).is_err() {
                    return Ok(());
                }
                partial.clear();
            }
        }
        reader.consume(take);
        if newline.is_some() {
            let line = String::from_utf8_lossy(&partial);
            if !line.trim().is_empty()
                && tx.send(format!("[{stream}] {}", line.trim_end())).is_err()
            {
                return Ok(());
            }
            partial.clear();
        }
    }
}

/// Persistent job history and checkpoint recovery record stored across app restarts.
#[derive(Debug, Clone, PartialEq)]
pub struct JobHistoryEntry {
    pub id: String,
    pub workflow: String,
    pub source_model: String,
    pub output_dir: String,
    pub objective_or_mode: String,
    pub status: String,
    pub current_stage: String,
    pub started_epoch_secs: u64,
    pub finished_epoch_secs: Option<u64>,
    pub result_artifact: Option<String>,
    pub summary_note: String,
}

impl JobHistoryEntry {
    pub fn as_json(&self) -> serde_json::Value {
        serde_json::json!({
            "id": self.id,
            "workflow": self.workflow,
            "source_model": self.source_model,
            "output_dir": self.output_dir,
            "objective_or_mode": self.objective_or_mode,
            "status": self.status,
            "current_stage": self.current_stage,
            "started_epoch_secs": self.started_epoch_secs,
            "finished_epoch_secs": self.finished_epoch_secs,
            "result_artifact": self.result_artifact,
            "summary_note": self.summary_note,
        })
    }

    pub fn from_json(val: &serde_json::Value) -> Option<Self> {
        Some(Self {
            id: val.get("id")?.as_str()?.to_owned(),
            workflow: val.get("workflow")?.as_str()?.to_owned(),
            source_model: val.get("source_model")?.as_str()?.to_owned(),
            output_dir: val.get("output_dir")?.as_str()?.to_owned(),
            objective_or_mode: val.get("objective_or_mode")?.as_str()?.to_owned(),
            status: val.get("status")?.as_str()?.to_owned(),
            current_stage: val
                .get("current_stage")
                .and_then(|v| v.as_str())
                .unwrap_or("completed")
                .to_owned(),
            started_epoch_secs: val
                .get("started_epoch_secs")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            finished_epoch_secs: val.get("finished_epoch_secs").and_then(|v| v.as_u64()),
            result_artifact: val
                .get("result_artifact")
                .and_then(|v| v.as_str())
                .map(str::to_owned),
            summary_note: val
                .get("summary_note")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned(),
        })
    }
}

pub fn job_history_path() -> io::Result<PathBuf> {
    if let Ok(custom) = std::env::var("OJON_JOB_HISTORY_FILE") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    let settings = crate::core::settings::settings_path()?;
    let parent = settings
        .parent()
        .ok_or_else(|| io::Error::other("settings path has no parent directory"))?;
    Ok(parent.join("jobs-history.json"))
}

pub fn load_job_history_from(path: &Path) -> io::Result<Vec<JobHistoryEntry>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let raw = std::fs::read_to_string(path)?;
    let parsed: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid job history JSON: {e}"),
        )
    })?;
    let mut entries = Vec::new();
    for item in parsed["jobs"].as_array().into_iter().flatten() {
        if let Some(mut entry) = JobHistoryEntry::from_json(item) {
            if entry.status == "RUNNING" {
                entry.status = "CHECKPOINT_RECOVERABLE".to_owned();
                if entry.summary_note.is_empty() {
                    entry.summary_note = "Interrupted session detected; ready to resume from existing output directory checkpoints.".to_owned();
                }
            }
            entries.push(entry);
        }
    }
    Ok(entries)
}

pub fn load_job_history() -> io::Result<Vec<JobHistoryEntry>> {
    let path = job_history_path()?;
    load_job_history_from(&path)
}

pub fn save_job_history_to(path: &Path, entries: &[JobHistoryEntry]) -> io::Result<PathBuf> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let retained: Vec<serde_json::Value> = entries
        .iter()
        .rev()
        .take(50)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .map(JobHistoryEntry::as_json)
        .collect();
    let payload = serde_json::to_string_pretty(&serde_json::json!({
        "schema": "ojon.jobs_history.v1",
        "jobs": retained,
    }))
    .map_err(io::Error::other)?;
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    std::fs::write(&tmp, payload)?;
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    std::fs::rename(&tmp, path)?;
    Ok(path.to_path_buf())
}

pub fn save_job_history(entries: &[JobHistoryEntry]) -> io::Result<PathBuf> {
    let path = job_history_path()?;
    save_job_history_to(&path, entries)
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn record_job_start(
    workflow: &str,
    source_model: &Path,
    output_dir: &Path,
    objective_or_mode: &str,
    initial_stage: &str,
) -> io::Result<String> {
    let path = job_history_path()?;
    let mut entries = load_job_history_from(&path).unwrap_or_default();
    let seq = JOB_SEQ.fetch_add(1, Ordering::Relaxed);
    let id = format!("job-{}-{seq}", now_epoch_secs());
    entries.push(JobHistoryEntry {
        id: id.clone(),
        workflow: workflow.to_owned(),
        source_model: source_model.to_string_lossy().into_owned(),
        output_dir: output_dir.to_string_lossy().into_owned(),
        objective_or_mode: objective_or_mode.to_owned(),
        status: "RUNNING".to_owned(),
        current_stage: initial_stage.to_owned(),
        started_epoch_secs: now_epoch_secs(),
        finished_epoch_secs: None,
        result_artifact: None,
        summary_note: "In progress".to_owned(),
    });
    save_job_history_to(&path, &entries)?;
    Ok(id)
}

pub fn update_job_stage(job_id: &str, stage: &str) -> io::Result<()> {
    let path = job_history_path()?;
    let mut entries = load_job_history_from(&path).unwrap_or_default();
    if let Some(entry) = entries.iter_mut().rev().find(|e| e.id == job_id) {
        entry.status = "RUNNING".to_owned();
        entry.current_stage = stage.to_owned();
        save_job_history_to(&path, &entries)?;
    }
    Ok(())
}

pub fn finish_job_history(
    job_id: &str,
    status: &str,
    result_artifact: Option<&Path>,
    summary_note: &str,
) -> io::Result<()> {
    let path = job_history_path()?;
    let mut entries = load_job_history_from(&path).unwrap_or_default();
    if let Some(entry) = entries.iter_mut().rev().find(|e| e.id == job_id) {
        entry.status = status.to_owned();
        entry.finished_epoch_secs = Some(now_epoch_secs());
        entry.result_artifact = result_artifact.map(|p| p.to_string_lossy().into_owned());
        entry.summary_note = summary_note.to_owned();
        save_job_history_to(&path, &entries)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_timeout_defaults_to_four_hours_and_allows_up_to_seven_days() {
        assert_eq!(parse_job_timeout(None).unwrap(), Duration::from_secs(4 * 3600));
        assert_eq!(parse_job_timeout(Some("604800")).unwrap(), Duration::from_secs(604800));
        assert!(parse_job_timeout(Some("604801")).is_err());
        assert!(parse_job_timeout(Some("4")).is_err());
        assert!(parse_job_timeout(Some("abc")).is_err());
        assert_eq!(parse_job_timeout(Some("172800 ")).unwrap(), Duration::from_secs(172800));
    }

    #[test]
    fn stalled_external_process_is_terminated() {
        let mut command = if cfg!(windows) {
            let mut c = Command::new("powershell");
            c.args(["-NoProfile", "-Command", "Start-Sleep -Seconds 5"]);
            c
        } else {
            let mut c = Command::new("sh");
            c.args(["-c", "sleep 5"]);
            c
        };
        let started = Instant::now();
        let error =
            run_with_log_timeout(&mut command, Duration::from_millis(200), |_| {}).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        assert!(started.elapsed() < Duration::from_secs(4));
    }
    #[test]
    fn stdout_file_receives_data_while_stderr_streams() {
        let dir = std::env::temp_dir().join(format!("ojon-jobs-file-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("stdout.txt");
        let mut command = if cfg!(windows) {
            let mut c = Command::new("cmd");
            c.args(["/C", "echo data-line& echo log-line 1>&2"]);
            c
        } else {
            let mut c = Command::new("sh");
            c.args(["-c", "echo data-line; echo log-line 1>&2"]);
            c
        };
        let mut seen = Vec::new();
        run_with_log_to_file(&mut command, &out, |line| seen.push(line.to_owned())).unwrap();
        let data = std::fs::read_to_string(&out).unwrap();
        assert!(data.trim().starts_with("data-line"), "{data:?}");
        assert!(seen.iter().any(|l| l.starts_with("[stderr]") && l.contains("log-line")), "{seen:?}");
        assert!(!seen.iter().any(|l| l.contains("data-line")), "stdout must not reach the log: {seen:?}");
        // Refuses to overwrite an existing capture file.
        let mut again = Command::new(if cfg!(windows) { "cmd" } else { "sh" });
        again.args(if cfg!(windows) { ["/C", "echo x"] } else { ["-c", "echo x"] });
        assert!(run_with_log_to_file(&mut again, &out, |_| {}).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reports_failing_command_without_faking_success() {
        let mut command = if cfg!(windows) {
            let mut c = Command::new("cmd");
            c.args(["/C", "exit 7"]);
            c
        } else {
            let mut c = Command::new("sh");
            c.args(["-c", "exit 7"]);
            c
        };
        assert!(run_with_log(&mut command, |_| {}).is_err());
    }
    #[test]
    fn persistent_job_history_recovers_running_entries_as_checkpoints() {
        let tmp = std::env::temp_dir().join(format!("ojon-jobs-test-{}.json", std::process::id()));
        let entries = vec![JobHistoryEntry {
            id: "job-1".into(),
            workflow: "optimize".into(),
            source_model: "D:/models/base.gguf".into(),
            output_dir: "D:/models/out".into(),
            objective_or_mode: "smallest".into(),
            status: "RUNNING".into(),
            current_stage: "Quantizing candidate Q4_K_M".into(),
            started_epoch_secs: 1000,
            finished_epoch_secs: None,
            result_artifact: None,
            summary_note: String::new(),
        }];
        save_job_history_to(&tmp, &entries).unwrap();
        let loaded = load_job_history_from(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].status, "CHECKPOINT_RECOVERABLE");
        assert!(loaded[0]
            .summary_note
            .contains("Interrupted session detected"));
    }
}

#[cfg(test)]
mod tool_command_tests {
    use super::tool_command;
    use std::path::Path;

    #[test]
    fn forward_slashes_are_normalised_on_windows_only() {
        let cmd = tool_command(Path::new("D:/tools/llama-quantize.exe"));
        let program = cmd.get_program().to_string_lossy().into_owned();
        if cfg!(windows) {
            assert_eq!(program, r"D:\tools\llama-quantize.exe");
        } else {
            assert_eq!(program, "D:/tools/llama-quantize.exe");
        }
        let plain = tool_command(Path::new("llama-quantize"));
        assert_eq!(plain.get_program().to_string_lossy(), "llama-quantize");
    }
}


/// Publish a finished staging file at `output` without ever replacing an existing file.
/// Hard link first (atomic, no replacement). Filesystems without hard links (exFAT: Windows
/// returns ERROR_INVALID_FUNCTION, "Incorrect function") fall back to a same-volume move,
/// still refusing to overwrite.
pub fn publish_no_replace(staged: &Path, output: &Path) -> io::Result<()> {
    match std::fs::hard_link(staged, output) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Err(e),
        Err(link_err) => {
            if output.exists() {
                return Err(io::Error::new(io::ErrorKind::AlreadyExists, "output already exists"));
            }
            std::fs::rename(staged, output).map_err(|move_err| {
                io::Error::new(move_err.kind(), format!("hard link failed ({link_err}); move failed ({move_err})"))
            })
        }
    }
}

#[cfg(test)]
mod publish_tests {
    use super::publish_no_replace;
    #[test]
    fn publishes_once_and_never_replaces() {
        let dir = std::env::temp_dir().join(format!("ojon-publish-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b, out) = (dir.join("a.tmp"), dir.join("b.tmp"), dir.join("out.gguf"));
        std::fs::write(&a, b"first").unwrap();
        std::fs::write(&b, b"second").unwrap();
        publish_no_replace(&a, &out).unwrap();
        assert!(publish_no_replace(&b, &out).is_err());
        assert_eq!(std::fs::read(&out).unwrap(), b"first");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
