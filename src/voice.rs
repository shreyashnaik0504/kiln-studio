use crate::hardware::quiet_cmd;
use crate::hf::TransferProgress;
use crate::registry::KilnPaths;
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use zip::ZipArchive;

#[derive(Debug, Clone, Serialize)]
pub struct WhisperStatus {
    pub ready: bool,
    pub exe_path: String,
    pub model_path: String,
    pub model_size_mb: u64,
}

#[derive(Debug, Deserialize)]
struct GhRelease {
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Debug, Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
    size: u64,
}

pub fn whisper_dir(paths: &KilnPaths) -> PathBuf {
    paths.root.join("whisper")
}

pub fn inspect_whisper(paths: &KilnPaths) -> WhisperStatus {
    let dir = whisper_dir(paths);
    let cli = dir.join("whisper-cli.exe");
    let main_alt = dir.join("main.exe");
    let exe = if cli.is_file() { cli } else { main_alt };
    let model = dir.join("ggml-tiny.en.bin");
    let model_size_mb = fs::metadata(&model).map(|m| m.len() / (1024 * 1024)).unwrap_or(0);
    let ready = exe.is_file() && model.is_file() && model_size_mb >= 30;
    WhisperStatus {
        ready,
        exe_path: exe.display().to_string(),
        model_path: model.display().to_string(),
        model_size_mb,
    }
}

pub fn setup_whisper_offline<F>(
    paths: &KilnPaths,
    cancel: Option<&AtomicBool>,
    mut on_progress: F,
) -> Result<WhisperStatus, String>
where
    F: FnMut(TransferProgress),
{
    paths.ensure_initialized()?;
    let dir = whisper_dir(paths);
    fs::create_dir_all(&dir)
        .map_err(|e| format!("Failed creating whisper dir {}: {e}", dir.display()))?;

    let client = Client::builder()
        .user_agent("kiln/0.4.0 (Rust local LLM studio)")
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(60 * 15))
        .http1_only()
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    on_progress(TransferProgress {
        stage: "Fetching whisper.cpp Windows release".into(),
        downloaded_bytes: 0,
        total_bytes: 0,
        speed_bps: 0.0,
        eta_seconds: None,
    });

    let raw = client
        .get("https://api.github.com/repos/ggml-org/whisper.cpp/releases?per_page=3")
        .header("Accept", "application/vnd.github+json")
        .send()
        .map_err(|e| format!("Failed querying whisper.cpp releases: {e}"))?
        .error_for_status()
        .map_err(|e| format!("GitHub whisper releases error: {e}"))?
        .text()
        .map_err(|e| format!("Failed reading whisper release response: {e}"))?;

    let releases: Vec<GhRelease> =
        serde_json::from_str(&raw).map_err(|e| format!("Failed parsing whisper releases: {e}"))?;

    let asset = releases
        .into_iter()
        .flat_map(|r| r.assets)
        .find(|a| a.name.eq_ignore_ascii_case("whisper-bin-x64.zip"))
        .ok_or_else(|| "Could not find whisper-bin-x64.zip in recent whisper.cpp releases.".to_string())?;

    let model_url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en.bin?download=true";
    let model_est = 77_700_000u64;
    let grand_total = asset.size.max(5_000_000) + model_est;

    let zip_path = dir.join(&asset.name);
    stream_to_file(
        &client,
        &asset.browser_download_url,
        &zip_path,
        asset.size,
        0,
        grand_total,
        "whisper-bin-x64.zip",
        cancel,
        &mut on_progress,
    )?;

    on_progress(TransferProgress {
        stage: "Extracting whisper-cli.exe".into(),
        downloaded_bytes: asset.size,
        total_bytes: grand_total,
        speed_bps: 0.0,
        eta_seconds: None,
    });
    extract_flat_zip(&zip_path, &dir)?;
    let _ = fs::remove_file(&zip_path);

    let model_path = dir.join("ggml-tiny.en.bin");
    if !model_path.is_file() || fs::metadata(&model_path).map(|m| m.len()).unwrap_or(0) < 30_000_000 {
        stream_to_file(
            &client,
            model_url,
            &model_path,
            model_est,
            asset.size,
            grand_total,
            "ggml-tiny.en.bin (~75MB)",
            cancel,
            &mut on_progress,
        )?;
    }

    let st = inspect_whisper(paths);
    if !st.ready {
        return Err("Whisper setup finished, but whisper-cli.exe or ggml-tiny.en.bin is missing.".into());
    }
    Ok(st)
}

pub fn transcribe_wav_bytes(wav_bytes: &[u8], paths: &KilnPaths) -> Result<String, String> {
    let st = inspect_whisper(paths);
    if !st.ready {
        return Err("Offline Whisper voice pack is not installed yet. Click 'Install Offline Voice' first.".into());
    }
    if wav_bytes.len() < 44 {
        return Err("Audio recording is empty or too short.".into());
    }

    let tmp_wav = paths
        .logs_dir
        .join(format!("mic_{}.wav", chrono::Utc::now().timestamp_millis()));
    fs::write(&tmp_wav, wav_bytes)
        .map_err(|e| format!("Failed writing temp audio {}: {e}", tmp_wav.display()))?;

    let mut cmd = quiet_cmd(&st.exe_path);
    if let Some(dir) = Path::new(&st.exe_path).parent() {
        cmd.current_dir(dir);
    }
    let out = cmd
        .arg("-m")
        .arg(&st.model_path)
        .arg("-f")
        .arg(&tmp_wav)
        .arg("-nt")
        .arg("-np")
        .output();

    let _ = fs::remove_file(&tmp_wav);

    let out = out.map_err(|e| format!("Failed running whisper-cli: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("Whisper error: {}", err.trim()));
    }

    let text = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('['))
        .collect::<Vec<_>>()
        .join(" ");
    Ok(text.trim().to_string())
}

fn stream_to_file<F>(
    client: &Client,
    url: &str,
    dest: &Path,
    expected_bytes: u64,
    base_done: u64,
    grand_total: u64,
    label: &str,
    cancel: Option<&AtomicBool>,
    on_progress: &mut F,
) -> Result<(), String>
where
    F: FnMut(TransferProgress),
{
    let mut resp = client
        .get(url)
        .send()
        .map_err(|e| format!("Download error ({label}): {e}"))?
        .error_for_status()
        .map_err(|e| format!("HTTP error ({label}): {e}"))?;

    let total = expected_bytes.max(resp.content_length().unwrap_or(0));
    let effective_grand = grand_total.max(base_done + total);
    let file = File::create(dest).map_err(|e| format!("Failed creating {}: {e}", dest.display()))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    let mut buf = vec![0u8; 256 * 1024];
    let mut cur = 0u64;
    let mut last_bytes = 0u64;
    let mut last_tick = Instant::now();
    let mut ewma = 0.0f64;

    loop {
        if cancel.map_or(false, |c| c.load(Ordering::Relaxed)) {
            return Err("Cancelled by user.".into());
        }
        let n = resp.read(&mut buf).map_err(|e| format!("Read error ({label}): {e}"))?;
        if n == 0 {
            break;
        }
        writer.write_all(&buf[..n]).map_err(|e| format!("Write error: {e}"))?;
        cur += n as u64;
        let dt = last_tick.elapsed().as_secs_f64();
        if dt >= 0.25 {
            let inst = (cur - last_bytes) as f64 / dt;
            ewma = if ewma <= 1.0 { inst } else { ewma * 0.65 + inst * 0.35 };
            let done = base_done + cur;
            let eta = if effective_grand > done && ewma > 100.0 {
                Some((effective_grand - done) as f64 / ewma)
            } else {
                None
            };
            on_progress(TransferProgress {
                stage: format!("Downloading {label}"),
                downloaded_bytes: done,
                total_bytes: effective_grand,
                speed_bps: ewma,
                eta_seconds: eta,
            });
            last_tick = Instant::now();
            last_bytes = cur;
        }
    }
    writer.flush().map_err(|e| format!("Flush error: {e}"))?;
    Ok(())
}

fn extract_flat_zip(zip_path: &Path, target_dir: &Path) -> Result<(), String> {
    let file = File::open(zip_path).map_err(|e| format!("Open zip failed: {e}"))?;
    let mut archive = ZipArchive::new(file).map_err(|e| format!("Invalid zip: {e}"))?;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| format!("Zip entry error: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let Some(name) = Path::new(entry.name()).file_name().map(|n| n.to_os_string()) else {
            continue;
        };
        let out_path = target_dir.join(name);
        let mut out_file = File::create(&out_path)
            .map_err(|e| format!("Extract failed {}: {e}", out_path.display()))?;
        io::copy(&mut entry, &mut out_file)
            .map_err(|e| format!("Write failed {}: {e}", out_path.display()))?;
    }
    Ok(())
}
