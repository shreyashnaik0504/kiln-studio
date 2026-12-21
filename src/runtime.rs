use crate::hardware::HardwareProfile;
use crate::hf::TransferProgress;
use crate::registry::KilnPaths;
use chrono::Utc;
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use zip::ZipArchive;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RuntimeBackend {
    Cuda,
    Cuda13,
    Vulkan,
    Cpu,
}

impl RuntimeBackend {
    pub fn as_str(&self) -> &'static str {
        match self {
            RuntimeBackend::Cuda => "cuda",
            RuntimeBackend::Cuda13 => "cuda13",
            RuntimeBackend::Vulkan => "vulkan",
            RuntimeBackend::Cpu => "cpu",
        }
    }

    pub fn from_arg(arg: &str, hw: &HardwareProfile) -> Result<Self, String> {
        match arg.trim().to_ascii_lowercase().as_str() {
            "auto" => {
                if hw.gpu.is_some() {
                    Ok(RuntimeBackend::Cuda)
                } else if hw.fallback_adapters.iter().any(|a| {
                    let l = a.to_ascii_lowercase();
                    l.contains("radeon") || l.contains("arc")
                }) {
                    Ok(RuntimeBackend::Vulkan)
                } else {
                    Ok(RuntimeBackend::Cpu)
                }
            }
            "cuda" | "cuda12" => Ok(RuntimeBackend::Cuda),
            "cuda13" => Ok(RuntimeBackend::Cuda13),
            "vulkan" => Ok(RuntimeBackend::Vulkan),
            "cpu" => Ok(RuntimeBackend::Cpu),
            other => Err(format!(
                "Unknown runtime backend '{other}'. Expected one of: auto, cuda, cuda13, vulkan, cpu."
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeManifest {
    pub backend: RuntimeBackend,
    pub release_tag: String,
    pub server_exe: String,
    pub installed_at: String,
}

#[derive(Debug, Deserialize)]
struct GhRelease {
    tag_name: String,
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Debug, Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
    size: u64,
}

fn build_client() -> Result<Client, String> {
    Client::builder()
        .user_agent("kiln/0.3.0 (Rust local LLM studio)")
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(60 * 15))
        .http1_only()
        .build()
        .map_err(|e| format!("Failed to build HTTP client: {e}"))
}

pub fn runtime_dir_for(paths: &KilnPaths, backend: RuntimeBackend) -> PathBuf {
    paths.runtime_dir.join(backend.as_str())
}

pub fn load_manifest(paths: &KilnPaths, backend: RuntimeBackend) -> Option<RuntimeManifest> {
    let manifest_path = runtime_dir_for(paths, backend).join("runtime_manifest.json");
    let raw = fs::read_to_string(manifest_path).ok()?;
    let manifest: RuntimeManifest = serde_json::from_str(&raw).ok()?;
    if Path::new(&manifest.server_exe).exists() {
        Some(manifest)
    } else {
        None
    }
}

pub fn list_installed_runtimes(paths: &KilnPaths) -> Vec<RuntimeManifest> {
    [
        RuntimeBackend::Cuda13,
        RuntimeBackend::Cuda,
        RuntimeBackend::Vulkan,
        RuntimeBackend::Cpu,
    ]
    .into_iter()
    .filter_map(|b| load_manifest(paths, b))
    .collect()
}

pub fn select_release_assets<'a>(
    assets: &'a [(String, String, u64)],
    backend: RuntimeBackend,
) -> Option<Vec<&'a (String, String, u64)>> {
    match backend {
        RuntimeBackend::Cuda => {
            let main = assets
                .iter()
                .find(|(n, _, _)| {
                    n.starts_with("llama-") && n.ends_with("-bin-win-cuda-12.4-x64.zip")
                })
                .or_else(|| {
                    assets.iter().find(|(n, _, _)| {
                        n.starts_with("llama-")
                            && n.contains("-bin-win-cuda-")
                            && n.ends_with("-x64.zip")
                    })
                })?;
            let cudart = assets
                .iter()
                .find(|(n, _, _)| n == "cudart-llama-bin-win-cuda-12.4-x64.zip")
                .or_else(|| {
                    assets.iter().find(|(n, _, _)| {
                        n.starts_with("cudart-llama-bin-win-cuda-") && n.ends_with("-x64.zip")
                    })
                });
            let mut out = vec![main];
            if let Some(rt) = cudart {
                out.push(rt);
            }
            Some(out)
        }
        RuntimeBackend::Cuda13 => {
            let main = assets.iter().find(|(n, _, _)| {
                n.starts_with("llama-")
                    && n.contains("-bin-win-cuda-13.")
                    && n.ends_with("-x64.zip")
            })?;
            let cudart = assets.iter().find(|(n, _, _)| {
                n.starts_with("cudart-llama-bin-win-cuda-13.") && n.ends_with("-x64.zip")
            });
            let mut out = vec![main];
            if let Some(rt) = cudart {
                out.push(rt);
            }
            Some(out)
        }
        RuntimeBackend::Vulkan => {
            let main = assets.iter().find(|(n, _, _)| {
                n.starts_with("llama-") && n.ends_with("-bin-win-vulkan-x64.zip")
            })?;
            Some(vec![main])
        }
        RuntimeBackend::Cpu => {
            let main = assets.iter().find(|(n, _, _)| {
                n.starts_with("llama-") && n.ends_with("-bin-win-cpu-x64.zip")
            })?;
            Some(vec![main])
        }
    }
}

fn fetch_releases(client: &Client) -> Result<Vec<GhRelease>, String> {
    let mut last_err = String::new();
    for per_page in [3, 5] {
        let url = format!(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page={per_page}"
        );
        match client
            .get(&url)
            .header("Accept", "application/vnd.github+json")
            .header("X-GitHub-Api-Version", "2022-11-28")
            .send()
        {
            Ok(resp) => {
                if !resp.status().is_success() {
                    last_err = format!("GitHub API HTTP {}", resp.status().as_u16());
                    continue;
                }
                match resp.text() {
                    Ok(raw) => match serde_json::from_str::<Vec<GhRelease>>(&raw) {
                        Ok(list) => return Ok(list),
                        Err(e) => {
                            last_err = format!("JSON decode error ({} bytes): {e}", raw.len());
                        }
                    },
                    Err(e) => {
                        last_err = format!("Response body read error: {e}");
                    }
                }
            }
            Err(e) => {
                last_err = format!("Request failed: {e}");
            }
        }
    }

    // Fallback: resolve recent bXXXX tags from GitHub HTML if API throttles or drops large JSON chunks
    if let Ok(list) = fetch_releases_html_fallback(client) {
        if !list.is_empty() {
            return Ok(list);
        }
    }

    Err(format!("Failed querying llama.cpp releases: {last_err}"))
}

fn fetch_releases_html_fallback(client: &Client) -> Result<Vec<GhRelease>, String> {
    let html = client
        .get("https://github.com/ggml-org/llama.cpp/releases")
        .send()
        .map_err(|e| e.to_string())?
        .error_for_status()
        .map_err(|e| e.to_string())?
        .text()
        .map_err(|e| e.to_string())?;

    let mut tags: Vec<String> = Vec::new();
    for seg in html.split("/ggml-org/llama.cpp/releases/tag/") {
        let tag: String = seg
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '.' || *c == '-' || *c == '_')
            .collect();
        if tag.starts_with('b') && tag.len() >= 4 && !tags.contains(&tag) {
            tags.push(tag);
            if tags.len() >= 3 {
                break;
            }
        }
    }

    let mut releases = Vec::new();
    for tag in tags {
        let exp_url = format!("https://github.com/ggml-org/llama.cpp/releases/expanded_assets/{tag}");
        let Ok(resp) = client.get(&exp_url).send() else { continue };
        let Ok(body) = resp.text() else { continue };
        let mut assets = Vec::new();
        let needle = format!("/ggml-org/llama.cpp/releases/download/{tag}/");
        for part in body.split(&needle).skip(1) {
            let filename: String = part
                .chars()
                .take_while(|c| *c != '"' && *c != '\'' && *c != '?' && *c != '<')
                .collect();
            if filename.ends_with(".zip") {
                assets.push(GhAsset {
                    browser_download_url: format!(
                        "https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{filename}"
                    ),
                    name: filename,
                    size: 0,
                });
            }
        }
        if !assets.is_empty() {
            releases.push(GhRelease { tag_name: tag, assets });
        }
    }
    Ok(releases)
}

pub fn install_runtime(
    paths: &KilnPaths,
    backend: RuntimeBackend,
    force: bool,
    quiet: bool,
) -> Result<RuntimeManifest, String> {
    install_runtime_with_progress(paths, backend, force, quiet, |_| {})
}

pub fn install_runtime_with_progress<F>(
    paths: &KilnPaths,
    backend: RuntimeBackend,
    force: bool,
    quiet: bool,
    on_progress: F,
) -> Result<RuntimeManifest, String>
where
    F: FnMut(TransferProgress),
{
    install_runtime_with_controls(paths, backend, force, quiet, None, on_progress)
}

pub fn install_runtime_with_controls<F>(
    paths: &KilnPaths,
    backend: RuntimeBackend,
    force: bool,
    quiet: bool,
    cancel: Option<&AtomicBool>,
    mut on_progress: F,
) -> Result<RuntimeManifest, String>
where
    F: FnMut(TransferProgress),
{
    paths.ensure_initialized()?;

    if !force {
        if let Some(existing) = load_manifest(paths, backend) {
            return Ok(existing);
        }
    }

    on_progress(TransferProgress {
        stage: "Querying llama.cpp releases".into(),
        downloaded_bytes: 0,
        total_bytes: 0,
        speed_bps: 0.0,
        eta_seconds: None,
    });

    let client = build_client()?;
    let releases = fetch_releases(&client)?;

    let mut chosen_tag = None;
    let mut chosen_assets: Vec<(String, String, u64)> = Vec::new();

    for rel in releases {
        let flat: Vec<(String, String, u64)> = rel
            .assets
            .into_iter()
            .map(|a| (a.name, a.browser_download_url, a.size))
            .collect();
        if let Some(picked) = select_release_assets(&flat, backend) {
            chosen_tag = Some(rel.tag_name);
            chosen_assets = picked.into_iter().cloned().collect();
            break;
        }
    }

    let tag = chosen_tag.ok_or_else(|| {
        format!(
            "Could not find Windows x64 '{}' assets in recent llama.cpp GitHub releases.",
            backend.as_str()
        )
    })?;

    let target_dir = runtime_dir_for(paths, backend);
    if force && target_dir.exists() {
        let _ = fs::remove_dir_all(&target_dir);
    }
    fs::create_dir_all(&target_dir)
        .map_err(|e| format!("Failed to create runtime dir {}: {e}", target_dir.display()))?;

    let grand_total: u64 = chosen_assets.iter().map(|(_, _, s)| *s).sum();
    let mut base_done = 0u64;

    for (name, url, size) in chosen_assets {
        if cancel.map_or(false, |c| c.load(Ordering::Relaxed)) {
            return Err("Cancelled by user.".into());
        }
        let zip_path = target_dir.join(&name);
        download_zip(
            &client,
            &url,
            &zip_path,
            size,
            &name,
            quiet,
            cancel,
            base_done,
            grand_total,
            &mut on_progress,
        )?;
        base_done += size;
        on_progress(TransferProgress {
            stage: format!("Extracting {name}"),
            downloaded_bytes: base_done,
            total_bytes: grand_total.max(base_done),
            speed_bps: 0.0,
            eta_seconds: None,
        });
        extract_runtime_zip(&zip_path, &target_dir)?;
        let _ = fs::remove_file(&zip_path);
    }

    let server_exe = target_dir.join("llama-server.exe");
    if !server_exe.exists() {
        return Err(format!(
            "Runtime extraction completed, but {} was not found.",
            server_exe.display()
        ));
    }

    let manifest = RuntimeManifest {
        backend,
        release_tag: tag,
        server_exe: server_exe.display().to_string(),
        installed_at: Utc::now().to_rfc3339(),
    };
    let manifest_path = target_dir.join("runtime_manifest.json");
    let raw = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("Failed to serialize runtime manifest: {e}"))?;
    fs::write(&manifest_path, raw)
        .map_err(|e| format!("Failed to write {}: {e}", manifest_path.display()))?;

    Ok(manifest)
}

pub fn ensure_runtime_ready(
    paths: &KilnPaths,
    hw: &HardwareProfile,
    backend_arg: &str,
    quiet: bool,
) -> Result<RuntimeManifest, String> {
    let backend = RuntimeBackend::from_arg(backend_arg, hw)?;
    if let Some(existing) = load_manifest(paths, backend) {
        return Ok(existing);
    }
    if !quiet {
        println!(
            "Installing llama.cpp ({}) runtime into {} (one-time setup)...",
            backend.as_str(),
            runtime_dir_for(paths, backend).display()
        );
    }
    install_runtime(paths, backend, false, quiet)
}

fn download_zip<F>(
    client: &Client,
    url: &str,
    dest: &Path,
    expected_bytes: u64,
    label: &str,
    quiet: bool,
    cancel: Option<&AtomicBool>,
    base_done: u64,
    grand_total: u64,
    on_progress: &mut F,
) -> Result<(), String>
where
    F: FnMut(TransferProgress),
{
    let mut resp = client
        .get(url)
        .send()
        .map_err(|e| format!("Failed downloading {label}: {e}"))?
        .error_for_status()
        .map_err(|e| format!("HTTP error downloading {label}: {e}"))?;

    let total = if expected_bytes > 0 {
        expected_bytes
    } else {
        resp.content_length().unwrap_or(0)
    };
    let effective_grand = grand_total.max(base_done + total);

    let pb = if quiet {
        ProgressBar::hidden()
    } else {
        let bar = if total > 0 {
            ProgressBar::new(total)
        } else {
            ProgressBar::new_spinner()
        };
        bar.set_style(
            ProgressStyle::with_template(
                "{msg}\n[{elapsed_precise}] [{bar:36.magenta/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA {eta})",
            )
            .unwrap_or_else(|_| ProgressStyle::default_bar())
            .progress_chars("=> "),
        );
        bar.set_message(format!("Downloading {label}"));
        bar
    };

    let file = File::create(dest)
        .map_err(|e| format!("Failed to create {}: {e}", dest.display()))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    let mut buf = vec![0u8; 256 * 1024];
    let mut cur = 0u64;
    let mut last_tick_bytes = 0u64;
    let mut last_tick = Instant::now();
    let mut ewma_bps = 0.0f64;

    loop {
        if cancel.map_or(false, |c| c.load(Ordering::Relaxed)) {
            return Err("Cancelled by user.".into());
        }
        let n = resp
            .read(&mut buf)
            .map_err(|e| format!("Error reading {label}: {e}"))?;
        if n == 0 {
            break;
        }
        writer
            .write_all(&buf[..n])
            .map_err(|e| format!("Error writing {label}: {e}"))?;
        cur += n as u64;
        pb.inc(n as u64);

        let dt = last_tick.elapsed().as_secs_f64();
        if dt >= 0.25 {
            let inst_bps = (cur - last_tick_bytes) as f64 / dt;
            ewma_bps = if ewma_bps <= 1.0 {
                inst_bps
            } else {
                ewma_bps * 0.65 + inst_bps * 0.35
            };
            let overall_done = base_done + cur;
            let eta_seconds = if effective_grand > overall_done && ewma_bps > 100.0 {
                Some((effective_grand - overall_done) as f64 / ewma_bps)
            } else {
                None
            };
            on_progress(TransferProgress {
                stage: format!("Downloading {label}"),
                downloaded_bytes: overall_done,
                total_bytes: effective_grand,
                speed_bps: ewma_bps,
                eta_seconds,
            });
            last_tick = Instant::now();
            last_tick_bytes = cur;
        }
    }
    writer.flush().map_err(|e| format!("Flush error: {e}"))?;
    pb.finish_and_clear();
    Ok(())
}

fn extract_runtime_zip(zip_path: &Path, target_dir: &Path) -> Result<(), String> {
    let file = File::open(zip_path)
        .map_err(|e| format!("Failed to open {}: {e}", zip_path.display()))?;
    let mut archive = ZipArchive::new(file)
        .map_err(|e| format!("Invalid zip archive {}: {e}", zip_path.display()))?;

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Zip entry read error: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let Some(name) = Path::new(entry.name()).file_name().map(|n| n.to_os_string()) else {
            continue;
        };
        let out_path = target_dir.join(name);
        let mut out_file = File::create(&out_path)
            .map_err(|e| format!("Failed to extract {}: {e}", out_path.display()))?;
        io::copy(&mut entry, &mut out_file)
            .map_err(|e| format!("Failed writing {}: {e}", out_path.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_cuda_12_4_plus_cudart() {
        let assets = vec![
            ("llama-b13377-bin-win-cpu-x64.zip".into(), "u1".into(), 10),
            ("llama-b13377-bin-win-cuda-12.4-x64.zip".into(), "u2".into(), 20),
            ("cudart-llama-bin-win-cuda-12.4-x64.zip".into(), "u3".into(), 30),
            ("llama-b13377-bin-win-cuda-13.5-x64.zip".into(), "u4".into(), 40),
        ];

        let cuda = select_release_assets(&assets, RuntimeBackend::Cuda).unwrap();
        assert_eq!(cuda.len(), 2);
        assert_eq!(cuda[0].0, "llama-b13377-bin-win-cuda-12.4-x64.zip");
        assert_eq!(cuda[1].0, "cudart-llama-bin-win-cuda-12.4-x64.zip");

        let cpu = select_release_assets(&assets, RuntimeBackend::Cpu).unwrap();
        assert_eq!(cpu.len(), 1);
        assert_eq!(cpu[0].0, "llama-b13377-bin-win-cpu-x64.zip");
    }
}
