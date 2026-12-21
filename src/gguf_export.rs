use crate::hardware::{quiet_cmd, HardwareProfile};
use crate::registry::{KilnPaths, LocalAdapterRecord, LocalModelRecord};
use crate::runtime::{ensure_runtime_ready, list_installed_runtimes};
use crate::trainer::{inspect_trainer_env, trainer_python_exe};
use chrono::Utc;
use reqwest::blocking::Client;
use serde::Serialize;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;
use zip::ZipArchive;

const MERGE_EXPORT_PY: &str = include_str!("../trainer/merge_export.py");

#[derive(Debug, Clone, Serialize)]
pub struct ExportOutcome {
    pub adapter_name: String,
    pub base_repo: String,
    pub quant: String,
    pub gguf_path: String,
    pub size_bytes: u64,
    pub modelfile_path: String,
    pub registered_model_id: Option<String>,
}

pub fn llama_scripts_dir(paths: &KilnPaths) -> PathBuf {
    paths.root.join("trainer").join("llama_cpp")
}

pub fn ensure_merge_script(paths: &KilnPaths) -> Result<PathBuf, String> {
    let dir = paths.root.join("trainer");
    fs::create_dir_all(&dir)
        .map_err(|e| format!("Failed creating trainer dir {}: {e}", dir.display()))?;
    let p = dir.join("merge_export.py");
    fs::write(&p, MERGE_EXPORT_PY)
        .map_err(|e| format!("Failed writing merge_export.py: {e}"))?;
    Ok(p)
}

pub fn ensure_llama_conversion_scripts(paths: &KilnPaths, quiet: bool) -> Result<PathBuf, String> {
    let scripts_dir = llama_scripts_dir(paths);
    let lora_script = scripts_dir.join("convert_lora_to_gguf.py");
    let hf_script = scripts_dir.join("convert_hf_to_gguf.py");
    let conv_init = scripts_dir.join("conversion").join("__init__.py");
    if lora_script.exists() && hf_script.exists() && conv_init.exists() {
        return Ok(scripts_dir);
    }

    let tag = list_installed_runtimes(paths)
        .into_iter()
        .next()
        .map(|m| m.release_tag);

    let archive_url = match &tag {
        Some(t) => format!("https://github.com/ggml-org/llama.cpp/archive/refs/tags/{t}.zip"),
        None => "https://github.com/ggml-org/llama.cpp/archive/refs/heads/master.zip".to_string(),
    };

    if !quiet {
        println!(
            "Fetching llama.cpp GGUF conversion scripts ({})...",
            tag.as_deref().unwrap_or("master")
        );
    }

    let trainer_dir = paths.root.join("trainer");
    fs::create_dir_all(&trainer_dir)
        .map_err(|e| format!("Failed creating trainer dir {}: {e}", trainer_dir.display()))?;
    let zip_path = trainer_dir.join("_llama_scripts.zip");

    let client = Client::builder()
        .user_agent("kiln/0.8.0")
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(60 * 5))
        .build()
        .map_err(|e| format!("Failed creating HTTP client: {e}"))?;

    let resp = client
        .get(&archive_url)
        .send()
        .map_err(|e| format!("Failed downloading llama.cpp scripts archive: {e}"))?
        .error_for_status()
        .map_err(|e| format!("GitHub archive error ({archive_url}): {e}"))?;

    {
        let file = File::create(&zip_path)
            .map_err(|e| format!("Failed creating temp zip {}: {e}", zip_path.display()))?;
        let mut writer = BufWriter::new(file);
        let mut reader = resp;
        let mut buf = vec![0u8; 256 * 1024];
        loop {
            let n = reader
                .read(&mut buf)
                .map_err(|e| format!("Read error downloading scripts: {e}"))?;
            if n == 0 {
                break;
            }
            writer
                .write_all(&buf[..n])
                .map_err(|e| format!("Write error saving scripts: {e}"))?;
        }
        writer.flush().map_err(|e| format!("Flush error: {e}"))?;
    }

    let extract_res = extract_conversion_subset(&zip_path, &scripts_dir);
    let _ = fs::remove_file(&zip_path);
    extract_res?;

    if !lora_script.exists() {
        return Err("convert_lora_to_gguf.py was not found in downloaded archive.".to_string());
    }
    Ok(scripts_dir)
}

fn extract_conversion_subset(zip_path: &Path, dest_dir: &Path) -> Result<(), String> {
    if dest_dir.exists() {
        let _ = fs::remove_dir_all(dest_dir);
    }
    fs::create_dir_all(dest_dir)
        .map_err(|e| format!("Failed creating {}: {e}", dest_dir.display()))?;

    let file = File::open(zip_path)
        .map_err(|e| format!("Failed opening {}: {e}", zip_path.display()))?;
    let mut archive =
        ZipArchive::new(file).map_err(|e| format!("Invalid zip archive: {e}"))?;

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Zip entry read error: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        // Archive entries have leading `llama.cpp-<tag>/...`
        let full = entry.name().replace('\\', "/");
        let Some((_, rel)) = full.split_once('/') else {
            continue;
        };

        let keep = rel == "convert_lora_to_gguf.py"
            || rel == "convert_hf_to_gguf.py"
            || rel.starts_with("conversion/")
            || rel.starts_with("gguf-py/");
        if !keep {
            continue;
        }

        let out_path = dest_dir.join(rel);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating {}: {e}", parent.display()))?;
        }
        let mut out_file = File::create(&out_path)
            .map_err(|e| format!("Failed extracting {}: {e}", out_path.display()))?;
        io::copy(&mut entry, &mut out_file)
            .map_err(|e| format!("Failed writing {}: {e}", out_path.display()))?;
    }

    Ok(())
}

pub fn convert_adapter_to_gguf(
    adapter_name: &str,
    paths: &KilnPaths,
    quiet: bool,
) -> Result<LocalAdapterRecord, String> {
    let env = inspect_trainer_env(paths);
    if !env.ready {
        return Err("Trainer Python environment not installed yet. Run `kiln trainer setup`.".to_string());
    }

    let mut reg = paths.load_registry()?;
    let adapter = reg
        .find_adapter(adapter_name)
        .cloned()
        .ok_or_else(|| format!("Adapter '{adapter_name}' not found. Run `kiln list`."))?;

    let base_repo = if adapter.base_repo.is_empty() {
        crate::trainer::resolve_base_repo(&adapter.base_model_id)?.1
    } else {
        adapter.base_repo.clone()
    };

    let scripts_dir = ensure_llama_conversion_scripts(paths, quiet)?;
    let script = scripts_dir.join("convert_lora_to_gguf.py");
    let adapter_dir = Path::new(&adapter.adapter_path);
    let out_gguf = adapter_dir.join("adapter.gguf");
    let py = trainer_python_exe(paths);

    if !quiet {
        println!(
            "Converting LoRA '{}' to GGUF ({})...",
            adapter.name,
            out_gguf.display()
        );
    }

    let output = quiet_cmd(&py.display().to_string())
        .arg(&script)
        .arg("--base")
        .arg(&base_repo)
        .arg("--outfile")
        .arg(&out_gguf)
        .arg(adapter_dir)
        .current_dir(&scripts_dir)
        .output()
        .map_err(|e| format!("Failed launching convert_lora_to_gguf.py: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(format!(
            "GGUF LoRA conversion failed:\n{}\n{}",
            stdout.trim(),
            stderr.trim()
        ));
    }

    if !out_gguf.exists() {
        return Err("convert_lora_to_gguf.py succeeded but adapter.gguf was not created.".to_string());
    }

    let mut updated = adapter;
    updated.gguf_path = Some(out_gguf.display().to_string());
    reg.upsert_adapter(updated.clone());
    paths.save_registry(&reg)?;
    Ok(updated)
}

pub fn export_merged_gguf(
    adapter_name: &str,
    quant: &str,
    out_path_opt: Option<&Path>,
    register_model: bool,
    paths: &KilnPaths,
    hw: &HardwareProfile,
    quiet: bool,
) -> Result<ExportOutcome, String> {
    paths.ensure_initialized()?;
    let env = inspect_trainer_env(paths);
    if !env.ready {
        return Err("Trainer Python environment not installed yet. Run `kiln trainer setup`.".to_string());
    }

    let mut reg = paths.load_registry()?;
    let adapter = reg
        .find_adapter(adapter_name)
        .cloned()
        .ok_or_else(|| format!("Adapter '{adapter_name}' not found. Run `kiln list`."))?;

    let base_repo = if adapter.base_repo.is_empty() {
        crate::trainer::resolve_base_repo(&adapter.base_model_id)?.1
    } else {
        adapter.base_repo.clone()
    };

    let quant_upper = quant.trim().to_ascii_uppercase();
    let merge_script = ensure_merge_script(paths)?;
    let scripts_dir = ensure_llama_conversion_scripts(paths, quiet)?;
    let hf_to_gguf = scripts_dir.join("convert_hf_to_gguf.py");
    let py = trainer_python_exe(paths);

    let work_dir = paths.exports_dir.join(format!("_work_{}", adapter.name));
    if work_dir.exists() {
        let _ = fs::remove_dir_all(&work_dir);
    }
    let merged_hf_dir = work_dir.join("merged_hf");
    fs::create_dir_all(&merged_hf_dir)
        .map_err(|e| format!("Failed creating export work dir: {e}"))?;

    if !quiet {
        println!("Step 1/3: Merging LoRA '{}' into base {}...", adapter.name, base_repo);
    }
    let merge_out = quiet_cmd(&py.display().to_string())
        .arg(&merge_script)
        .arg("--base-repo")
        .arg(&base_repo)
        .arg("--adapter-dir")
        .arg(&adapter.adapter_path)
        .arg("--merged-dir")
        .arg(&merged_hf_dir)
        .output()
        .map_err(|e| format!("Failed launching merge_export.py: {e}"))?;

    if !merge_out.status.success() {
        let _ = fs::remove_dir_all(&work_dir);
        return Err(format!(
            "LoRA merge failed:\n{}",
            String::from_utf8_lossy(&merge_out.stderr)
        ));
    }

    let f16_gguf = work_dir.join(format!("{}-f16.gguf", adapter.name));
    if !quiet {
        println!("Step 2/3: Converting merged model to F16 GGUF...");
    }
    let conv_out = quiet_cmd(&py.display().to_string())
        .arg(&hf_to_gguf)
        .arg(&merged_hf_dir)
        .arg("--outfile")
        .arg(&f16_gguf)
        .arg("--outtype")
        .arg("f16")
        .current_dir(&scripts_dir)
        .output()
        .map_err(|e| format!("Failed launching convert_hf_to_gguf.py: {e}"))?;

    if !conv_out.status.success() || !f16_gguf.exists() {
        let _ = fs::remove_dir_all(&work_dir);
        return Err(format!(
            "convert_hf_to_gguf.py failed:\n{}",
            String::from_utf8_lossy(&conv_out.stderr)
        ));
    }

    let final_gguf = match out_path_opt {
        Some(p) => p.to_path_buf(),
        None => paths
            .exports_dir
            .join(format!("{}-{}.gguf", adapter.name, quant_upper.to_ascii_lowercase())),
    };
    if let Some(parent) = final_gguf.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating output folder {}: {e}", parent.display()))?;
    }

    if quant_upper == "F16" || quant_upper == "FP16" {
        fs::rename(&f16_gguf, &final_gguf)
            .map_err(|e| format!("Failed moving exported GGUF: {e}"))?;
    } else {
        let runtime = ensure_runtime_ready(paths, hw, "auto", quiet)?;
        let runtime_dir = Path::new(&runtime.server_exe)
            .parent()
            .ok_or_else(|| "Invalid runtime dir".to_string())?;
        let quantize_exe = runtime_dir.join(if cfg!(target_os = "windows") {
            "llama-quantize.exe"
        } else {
            "llama-quantize"
        });
        if !quantize_exe.exists() {
            let _ = fs::remove_dir_all(&work_dir);
            return Err(format!(
                "Quantizer binary {} not found in installed llama.cpp runtime.",
                quantize_exe.display()
            ));
        }

        if !quiet {
            println!("Step 3/3: Quantizing standalone GGUF to {}...", quant_upper);
        }
        let q_out = quiet_cmd(&quantize_exe.display().to_string())
            .arg(&f16_gguf)
            .arg(&final_gguf)
            .arg(&quant_upper)
            .current_dir(runtime_dir)
            .output()
            .map_err(|e| format!("Failed running llama-quantize: {e}"))?;

        if !q_out.status.success() || !final_gguf.exists() {
            let _ = fs::remove_dir_all(&work_dir);
            return Err(format!(
                "llama-quantize failed:\n{}",
                String::from_utf8_lossy(&q_out.stderr)
            ));
        }
    }

    let _ = fs::remove_dir_all(&work_dir);
    let size_bytes = fs::metadata(&final_gguf).map(|m| m.len()).unwrap_or(0);

    // Write companion Modelfile for easy portability
    let modelfile_path = final_gguf.with_extension("Modelfile");
    let modelfile_body = format!(
        "FROM ./{}\nPARAMETER temperature 0.7\nSYSTEM \"Fine-tuned with kiln QLoRA ({}, dataset: {}, r={}).\"\n",
        final_gguf
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.gguf"),
        base_repo,
        adapter.dataset,
        adapter.rank
    );
    let _ = fs::write(&modelfile_path, modelfile_body);

    let registered_model_id = if register_model {
        let model_id = format!("{}:{}", adapter.name, quant_upper.to_ascii_lowercase());
        let rec = LocalModelRecord {
            id: model_id.clone(),
            gguf_path: final_gguf.display().to_string(),
            quant: quant_upper.clone(),
            size_bytes,
            hf_repo: format!("local/merged/{}", adapter.name),
            filename: final_gguf
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string(),
            sha256: None,
            mmproj_path: None,
            pulled_at: Utc::now().to_rfc3339(),
        };
        reg.upsert_model(rec);
        paths.save_registry(&reg)?;
        Some(model_id)
    } else {
        None
    };

    Ok(ExportOutcome {
        adapter_name: adapter.name,
        base_repo,
        quant: quant_upper,
        gguf_path: final_gguf.display().to_string(),
        size_bytes,
        modelfile_path: modelfile_path.display().to_string(),
        registered_model_id,
    })
}
