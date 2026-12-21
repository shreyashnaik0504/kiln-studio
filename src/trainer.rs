use crate::catalog::starter_catalog;
use crate::dataset::{dataset_dir, sanitize_dataset_name};
use crate::hardware::{quiet_cmd, HardwareProfile};
use crate::registry::{KilnPaths, LocalAdapterRecord};
use chrono::Utc;
use indicatif::{ProgressBar, ProgressStyle};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};

const TRAIN_WORKER_PY: &str = include_str!("../trainer/train_qlora.py");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainerEnvStatus {
    pub venv_exists: bool,
    pub python_exe: String,
    pub torch_version: Option<String>,
    pub cuda_available: bool,
    pub cuda_device: Option<String>,
    pub peft_version: Option<String>,
    pub bitsandbytes_version: Option<String>,
    pub transformers_version: Option<String>,
    pub ready: bool,
}

#[derive(Debug, Clone)]
pub struct TrainOptions {
    pub base_model: String,
    pub dataset_name: String,
    pub adapter_name: String,
    pub preset: String,
    pub epochs: Option<f64>,
    pub rank: Option<u32>,
    pub lr: Option<f64>,
    pub max_seq_len: Option<u32>,
    pub allow_cpu: bool,
    pub quiet: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event")]
pub enum TrainEvent {
    #[serde(rename = "status")]
    Status {
        stage: String,
        message: String,
        #[serde(default)]
        cuda: Option<bool>,
        #[serde(default)]
        device: Option<String>,
        #[serde(default)]
        trainable_params: Option<u64>,
    },
    #[serde(rename = "progress")]
    Progress {
        step: u64,
        total_steps: u64,
        loss: f64,
        #[serde(default)]
        eval_loss: Option<f64>,
        #[serde(default)]
        lr: Option<f64>,
        #[serde(default)]
        epoch: Option<f64>,
        #[serde(default)]
        vram_mb: Option<u64>,
        #[serde(default)]
        elapsed_s: Option<f64>,
        #[serde(default)]
        eta_s: Option<f64>,
    },
    #[serde(rename = "done")]
    Done {
        base_repo: String,
        preset: String,
        rank: u32,
        final_loss: f64,
        elapsed_s: f64,
        output_dir: String,
    },
    #[serde(rename = "error")]
    Error { message: String },
}

pub fn trainer_venv_dir(paths: &KilnPaths) -> PathBuf {
    paths.root.join("trainer_venv")
}

pub fn trainer_python_exe(paths: &KilnPaths) -> PathBuf {
    let venv = trainer_venv_dir(paths);
    if cfg!(target_os = "windows") {
        venv.join("Scripts").join("python.exe")
    } else {
        venv.join("bin").join("python")
    }
}

pub fn ensure_worker_script(paths: &KilnPaths) -> Result<PathBuf, String> {
    let dir = paths.root.join("trainer");
    fs::create_dir_all(&dir)
        .map_err(|e| format!("Failed creating trainer dir {}: {e}", dir.display()))?;
    let script = dir.join("train_qlora.py");
    fs::write(&script, TRAIN_WORKER_PY)
        .map_err(|e| format!("Failed writing worker script {}: {e}", script.display()))?;
    Ok(script)
}

pub fn resolve_base_repo(target: &str) -> Result<(String, String, f64), String> {
    let trimmed = target.trim();
    if let Some(m) = starter_catalog()
        .into_iter()
        .find(|m| m.id.eq_ignore_ascii_case(trimmed))
    {
        return Ok((m.id.to_string(), m.hf_repo_base.to_string(), m.params_b));
    }
    if trimmed.contains('/') {
        return Ok((trimmed.to_string(), trimmed.to_string(), 3.0));
    }
    Err(format!(
        "Unknown base model '{target}'. Use a catalog ID (e.g. `qwen2.5:1.5b`, `llama3.2:3b`) or Hugging Face base repo (e.g. `Qwen/Qwen2.5-1.5B-Instruct`)."
    ))
}

pub fn inspect_trainer_env(paths: &KilnPaths) -> TrainerEnvStatus {
    let py = trainer_python_exe(paths);
    let venv_exists = py.exists();
    if !venv_exists {
        return TrainerEnvStatus {
            venv_exists: false,
            python_exe: py.display().to_string(),
            torch_version: None,
            cuda_available: false,
            cuda_device: None,
            peft_version: None,
            bitsandbytes_version: None,
            transformers_version: None,
            ready: false,
        };
    }

    let probe = r#"
import json
out = {"torch": None, "cuda": False, "device": None, "peft": None, "bnb": None, "transformers": None}
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda"] = bool(torch.cuda.is_available())
    if out["cuda"]:
        out["device"] = torch.cuda.get_device_name(0)
except Exception:
    pass
for key, mod in [("peft", "peft"), ("bnb", "bitsandbytes"), ("transformers", "transformers")]:
    try:
        m = __import__(mod)
        out[key] = getattr(m, "__version__", "installed")
    except Exception:
        pass
print(json.dumps(out))
"#;

    let output = quiet_cmd(&py.display().to_string()).args(["-c", probe]).output();
    if let Ok(out) = output {
        if out.status.success() {
            let txt = String::from_utf8_lossy(&out.stdout);
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(txt.trim()) {
                let torch_v = val["torch"].as_str().map(str::to_string);
                let cuda = val["cuda"].as_bool().unwrap_or(false);
                let dev = val["device"].as_str().map(str::to_string);
                let peft = val["peft"].as_str().map(str::to_string);
                let bnb = val["bnb"].as_str().map(str::to_string);
                let tf = val["transformers"].as_str().map(str::to_string);
                let ready = torch_v.is_some() && peft.is_some() && tf.is_some();
                return TrainerEnvStatus {
                    venv_exists: true,
                    python_exe: py.display().to_string(),
                    torch_version: torch_v,
                    cuda_available: cuda,
                    cuda_device: dev,
                    peft_version: peft,
                    bitsandbytes_version: bnb,
                    transformers_version: tf,
                    ready,
                };
            }
        }
    }

    TrainerEnvStatus {
        venv_exists: true,
        python_exe: py.display().to_string(),
        torch_version: None,
        cuda_available: false,
        cuda_device: None,
        peft_version: None,
        bitsandbytes_version: None,
        transformers_version: None,
        ready: false,
    }
}

pub fn setup_trainer_env(
    paths: &KilnPaths,
    hw: &HardwareProfile,
    force_cpu: bool,
    quiet: bool,
) -> Result<TrainerEnvStatus, String> {
    paths.ensure_initialized()?;
    let venv_dir = trainer_venv_dir(paths);
    let py = trainer_python_exe(paths);

    if !py.exists() {
        if !quiet {
            println!("Creating isolated Python venv at {}...", venv_dir.display());
        }
        let status = quiet_cmd("python")
            .args(["-m", "venv", &venv_dir.display().to_string()])
            .status()
            .map_err(|e| format!("Failed launching `python -m venv`: {e}"))?;
        if !status.success() {
            return Err("`python -m venv` failed. Ensure Python 3.10+ is installed.".to_string());
        }
    }

    let use_cuda = !force_cpu && hw.gpu.is_some();
    if !quiet {
        println!(
            "Installing PyTorch ({}) + transformers/peft/bitsandbytes into trainer_venv...",
            if use_cuda { "CUDA 12.4" } else { "CPU" }
        );
    }

    let mut torch_cmd = quiet_cmd(&py.display().to_string());
    torch_cmd.args(["-m", "pip", "install", "--upgrade", "pip"]);
    if !quiet {
        let _ = torch_cmd.status();
    } else {
        let _ = torch_cmd.output();
    }

    let mut install_torch = quiet_cmd(&py.display().to_string());
    install_torch.args(["-m", "pip", "install", "torch"]);
    if use_cuda {
        install_torch.args(["--index-url", "https://download.pytorch.org/whl/cu124"]);
    }
    let torch_res = if quiet {
        install_torch.output().map(|o| o.status)
    } else {
        install_torch.status()
    }
    .map_err(|e| format!("Failed installing PyTorch: {e}"))?;

    if !torch_res.success() {
        return Err("PyTorch installation failed inside trainer_venv.".to_string());
    }

    let mut install_ml = quiet_cmd(&py.display().to_string());
    install_ml.args([
        "-m",
        "pip",
        "install",
        "transformers",
        "peft",
        "bitsandbytes",
        "datasets",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "gguf",
    ]);
    let ml_res = if quiet {
        install_ml.output().map(|o| o.status)
    } else {
        install_ml.status()
    }
    .map_err(|e| format!("Failed installing QLoRA packages: {e}"))?;

    if !ml_res.success() {
        return Err("QLoRA package installation failed inside trainer_venv.".to_string());
    }

    let _ = ensure_worker_script(paths)?;
    Ok(inspect_trainer_env(paths))
}

pub fn run_qlora_training<F>(
    opts: TrainOptions,
    paths: &KilnPaths,
    hw: &HardwareProfile,
    on_event: F,
) -> Result<LocalAdapterRecord, String>
where
    F: FnMut(&TrainEvent),
{
    run_qlora_training_with_cancel(opts, paths, hw, None, on_event)
}

pub fn run_qlora_training_with_cancel<F>(
    opts: TrainOptions,
    paths: &KilnPaths,
    hw: &HardwareProfile,
    cancel: Option<&AtomicBool>,
    mut on_event: F,
) -> Result<LocalAdapterRecord, String>
where
    F: FnMut(&TrainEvent),
{
    paths.ensure_initialized()?;

    let env_status = inspect_trainer_env(paths);
    if !env_status.ready {
        return Err(
            "Trainer environment not installed yet. Run `kiln trainer setup` (or click Setup Trainer in Web UI)."
                .to_string(),
        );
    }

    let (base_id, base_repo, approx_params_b) = resolve_base_repo(&opts.base_model)?;
    if hw.gpu.is_none() && approx_params_b > 0.65 && !opts.allow_cpu {
        return Err(format!(
            "No active NVIDIA GPU detected (Eco/Battery mode?). Training '{}' ({:.1}B) on CPU is too slow—plug in AC & enable your RTX 5060, or pass `--allow-cpu` / pick `smollm2:360m` or `qwen2.5:0.5b`.",
            base_id, approx_params_b
        ));
    }

    let ds_name = sanitize_dataset_name(&opts.dataset_name)?;
    let ds_dir = dataset_dir(paths, &ds_name);
    let train_file = ds_dir.join("train.jsonl");
    let val_file = ds_dir.join("val.jsonl");
    if !train_file.exists() {
        return Err(format!(
            "Dataset '{}' not found at {}. Import it first with `kiln dataset import`.",
            ds_name,
            ds_dir.display()
        ));
    }

    let adapter_name = sanitize_dataset_name(&opts.adapter_name)?;
    let out_dir = paths.adapters_dir.join(&adapter_name);
    let script_path = ensure_worker_script(paths)?;
    let py = trainer_python_exe(paths);

    let mut cmd = quiet_cmd(&py.display().to_string());
    cmd.arg("-u")
        .arg(&script_path)
        .arg("--base-repo")
        .arg(&base_repo)
        .arg("--train-file")
        .arg(&train_file)
        .arg("--output-dir")
        .arg(&out_dir)
        .arg("--preset")
        .arg(&opts.preset)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    if val_file.exists() {
        cmd.arg("--val-file").arg(&val_file);
    }
    if let Some(ep) = opts.epochs {
        cmd.arg("--epochs").arg(ep.to_string());
    }
    if let Some(r) = opts.rank {
        cmd.arg("--rank").arg(r.to_string());
    }
    if let Some(lr) = opts.lr {
        cmd.arg("--lr").arg(lr.to_string());
    }
    if let Some(seq) = opts.max_seq_len {
        cmd.arg("--max-seq-len").arg(seq.to_string());
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed launching QLoRA trainer: {e}"))?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Failed capturing trainer stdout".to_string())?;
    let stderr = child.stderr.take();

    let log_path = paths.logs_dir.join(format!("train_{adapter_name}.log"));
    let stderr_handle = stderr.map(|err_pipe| {
        let lp = log_path.clone();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(err_pipe);
            let mut buf = String::new();
            let mut collected = String::new();
            while reader.read_line(&mut buf).unwrap_or(0) > 0 {
                collected.push_str(&buf);
                buf.clear();
            }
            let _ = fs::write(&lp, &collected);
            collected
        })
    });

    let pb = if opts.quiet {
        ProgressBar::hidden()
    } else {
        let bar = ProgressBar::new_spinner();
        bar.set_style(
            ProgressStyle::with_template("{spinner:.magenta} {msg}")
                .unwrap_or_else(|_| ProgressStyle::default_spinner()),
        );
        bar.set_message(format!("Starting QLoRA training '{adapter_name}' on {base_id}..."));
        bar.enable_steady_tick(std::time::Duration::from_millis(120));
        bar
    };

    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    let mut done_info: Option<(String, String, u32, f64)> = None;
    let mut worker_error: Option<String> = None;

    while reader.read_line(&mut line).unwrap_or(0) > 0 {
        if cancel.map_or(false, |c| c.load(Ordering::Relaxed)) {
            let _ = child.kill();
            let _ = child.wait();
            pb.finish_and_clear();
            return Err("Training stopped by user.".to_string());
        }
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            if let Some(evt) = parse_train_event(trimmed) {
                on_event(&evt);
                match &evt {
                    TrainEvent::Status { message, .. } => {
                        pb.set_message(message.clone());
                    }
                    TrainEvent::Progress {
                        step,
                        total_steps,
                        loss,
                        vram_mb,
                        eta_s,
                        ..
                    } => {
                        pb.set_length(*total_steps);
                        pb.set_position(*step);
                        pb.set_style(
                            ProgressStyle::with_template(
                                "[{bar:30.magenta/blue}] {pos}/{len} · {msg}",
                            )
                            .unwrap_or_else(|_| ProgressStyle::default_bar())
                            .progress_chars("=> "),
                        );
                        pb.set_message(format!(
                            "loss={:.4} · VRAM={}MB · ETA={:.0}s",
                            loss,
                            vram_mb.unwrap_or(0),
                            eta_s.unwrap_or(0.0)
                        ));
                    }
                    TrainEvent::Done {
                        base_repo,
                        preset,
                        rank,
                        final_loss,
                        ..
                    } => {
                        done_info = Some((base_repo.clone(), preset.clone(), *rank, *final_loss));
                    }
                    TrainEvent::Error { message } => {
                        worker_error = Some(message.clone());
                    }
                }
            }
        }
        line.clear();
    }

    pb.finish_and_clear();
    let status = child
        .wait()
        .map_err(|e| format!("Failed waiting for trainer process: {e}"))?;
    let stderr_text = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    if let Some(err_msg) = worker_error {
        return Err(err_msg);
    }

    if !status.success() {
        let tail: Vec<&str> = stderr_text.lines().rev().take(15).collect();
        let tail_rev: Vec<&str> = tail.into_iter().rev().collect();
        return Err(format!(
            "QLoRA trainer exited with status {status}. Log: {}\n{}",
            log_path.display(),
            tail_rev.join("\n")
        ));
    }

    let (resolved_repo, preset_used, rank_used, final_loss) =
        done_info.unwrap_or((base_repo, opts.preset.clone(), opts.rank.unwrap_or(16), 0.0));

    let record = LocalAdapterRecord {
        name: adapter_name,
        base_model_id: base_id,
        base_repo: resolved_repo,
        adapter_path: out_dir.display().to_string(),
        gguf_path: None,
        rank: rank_used,
        preset: preset_used,
        dataset: ds_name,
        final_loss: Some(final_loss),
        created_at: Utc::now().to_rfc3339(),
    };

    let mut reg = paths.load_registry()?;
    reg.upsert_adapter(record.clone());
    paths.save_registry(&reg)?;

    // Auto-convert PEFT adapter to GGUF so `kiln run --lora` & Base-vs-LoRA work immediately
    match crate::gguf_export::convert_adapter_to_gguf(&record.name, paths, opts.quiet) {
        Ok(updated) => Ok(updated),
        Err(err) => {
            if !opts.quiet {
                eprintln!(
                    "Note: PEFT LoRA saved, but auto-GGUF conversion was skipped ({err}). Run `kiln adapter to-gguf {}` later.",
                    record.name
                );
            }
            Ok(record)
        }
    }
}

pub fn remove_adapter(name: &str, paths: &KilnPaths) -> Result<LocalAdapterRecord, String> {
    let mut reg = paths.load_registry()?;
    let removed = reg
        .remove_adapter(name)
        .ok_or_else(|| format!("Adapter '{name}' not found in registry."))?;
    let dir = Path::new(&removed.adapter_path);
    if dir.exists() {
        let _ = fs::remove_dir_all(dir);
    }
    paths.save_registry(&reg)?;
    Ok(removed)
}

pub fn parse_train_event(line: &str) -> Option<TrainEvent> {
    serde_json::from_str::<TrainEvent>(line.trim()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_catalog_and_hf_base_repos() {
        let (id, repo, p) = resolve_base_repo("qwen2.5:1.5b").unwrap();
        assert_eq!(id, "qwen2.5:1.5b");
        assert_eq!(repo, "Qwen/Qwen2.5-1.5B-Instruct");
        assert!((p - 1.5).abs() < 0.01);

        let (id2, repo2, _) = resolve_base_repo("HuggingFaceTB/SmolLM2-360M-Instruct").unwrap();
        assert_eq!(id2, repo2);
    }

    #[test]
    fn parses_worker_progress_json() {
        let raw = r#"{"event":"progress","step":4,"total_steps":20,"loss":1.6543,"vram_mb":4120,"eta_s":32.5}"#;
        match parse_train_event(raw).unwrap() {
            TrainEvent::Progress {
                step,
                total_steps,
                loss,
                vram_mb,
                ..
            } => {
                assert_eq!(step, 4);
                assert_eq!(total_steps, 20);
                assert!((loss - 1.6543).abs() < 1e-4);
                assert_eq!(vram_mb, Some(4120));
            }
            _ => panic!("Expected Progress event"),
        }
    }
}
