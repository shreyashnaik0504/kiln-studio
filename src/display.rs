use crate::bench::BenchmarkRecord;
use crate::catalog::{EvaluatedModel, FitStatus, TrainStatus};
use crate::dataset::{DatasetMeta, DatasetPreview};
use crate::gguf_export::ExportOutcome;
use crate::hardware::{HardwareProfile, PowerMode};
use crate::hf::{HfGgufFile, HfSearchResult, PullOutcome};
use crate::registry::{KilnPaths, KilnRegistry, LocalAdapterRecord, LocalProfileRecord};
use crate::runtime::RuntimeManifest;
use crate::trainer::TrainerEnvStatus;
use colored::Colorize;
use comfy_table::{presets::UTF8_FULL, Cell, Color, ContentArrangement, Table};

pub fn print_doctor(hw: &HardwareProfile, paths: &KilnPaths) {
    println!("\n{}", "kiln doctor — Hardware & Runtime Diagnostics".bold().cyan());
    println!("{}", "─".repeat(54).dimmed());

    println!("{:<18} {}", "OS:".bold(), hw.os_name);
    println!(
        "{:<18} {} ({} physical / {} logical cores)",
        "CPU:".bold(),
        hw.cpu_brand,
        hw.physical_cores,
        hw.logical_cores
    );
    println!(
        "{:<18} {:.2} GB total · {:.2} GB free (Safe budget: {:.1} GB)",
        "Memory:".bold(),
        hw.total_ram_gb,
        hw.available_ram_gb,
        hw.safe_ram_budget_gb()
    );
    println!(
        "{:<18} {:.1} GB free at {}",
        "Storage:".bold(),
        hw.disk_free_gb,
        paths.root.display()
    );

    let power_str = match hw.power_mode {
        PowerMode::AcPluggedIn => "AC Plugged In".green(),
        PowerMode::Battery => "On Battery (Eco/MUX risk)".yellow(),
        PowerMode::DesktopOrUnknown => "Desktop / Unknown".normal(),
    };
    println!("{:<18} {}", "Power Mode:".bold(), power_str);

    match &hw.gpu {
        Some(gpu) => {
            let total_gb = gpu.vram_total_mb as f64 / 1024.0;
            let free_gb = gpu.vram_free_mb as f64 / 1024.0;
            println!(
                "{:<18} {} {}",
                "NVIDIA GPU:".bold(),
                gpu.name.bright_green().bold(),
                format!("({:.2} GB total · {:.2} GB free)", total_gb, free_gb).green()
            );
            println!(
                "{:<18} {} (Safe model VRAM budget: {:.1} GB)",
                "CUDA Driver:".bold(),
                gpu.driver_version,
                hw.safe_vram_budget_gb()
            );
            if let (Some(draw), Some(limit)) = (gpu.power_draw_w, gpu.power_limit_w) {
                println!("{:<18} {:.1} W / {:.1} W", "GPU Power:".bold(), draw, limit);
            }
        }
        None => {
            println!(
                "{:<18} {}",
                "NVIDIA GPU:".bold(),
                "Not detected via nvidia-smi".yellow()
            );
            if !hw.fallback_adapters.is_empty() {
                println!(
                    "{:<18} {}",
                    "Display Adapters:".bold(),
                    hw.fallback_adapters.join(", ")
                );
            }
            if hw.dgpu_eco_disconnected {
                println!(
                    "\n{}",
                    "⚠ Laptop is on battery and discrete GPU appears disconnected/Eco-disabled."
                        .yellow()
                        .bold()
                );
                println!(
                    "  {}",
                    "CPU inference still works, but plug in AC and re-enable your RTX GPU before Stage 7 QLoRA training."
                        .dimmed()
                );
            }
        }
    }

    println!(
        "{:<18} {}",
        "Python:".bold(),
        hw.python_available
            .as_deref()
            .unwrap_or("Not found (needed later for Stage 7 QLoRA worker)")
    );
    println!(
        "{:<18} {}",
        "FFmpeg:".bold(),
        if hw.ffmpeg_available {
            "Installed".green().to_string()
        } else {
            "Not found (optional)".dimmed().to_string()
        }
    );
    println!();
}

pub fn print_model_table(title: &str, items: &[EvaluatedModel]) {
    println!("\n{}", title.bold().cyan());
    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec![
            "Model ID",
            "Params",
            "Quant",
            "Disk",
            "Infer VRAM",
            "Inference Fit",
            "QLoRA Train Fit",
            "Best Use",
        ]);

    for item in items {
        let m = &item.model;
        let infer_cell = match item.inference_fit {
            FitStatus::GpuFast => Cell::new(item.inference_fit.label()).fg(Color::Green),
            FitStatus::GpuTight => Cell::new(item.inference_fit.label()).fg(Color::Yellow),
            FitStatus::CpuFallback => Cell::new(item.inference_fit.label()).fg(Color::Cyan),
            FitStatus::TooLarge => Cell::new(item.inference_fit.label()).fg(Color::Red),
            FitStatus::CheckRepo => Cell::new(item.inference_fit.label()).fg(Color::DarkGrey),
        };

        let train_cell = match item.training_fit {
            TrainStatus::LocalFast => Cell::new(item.training_fit.label()).fg(Color::Green),
            TrainStatus::LocalGradCheckpoint => {
                Cell::new(item.training_fit.label()).fg(Color::Yellow)
            }
            TrainStatus::CpuTinyOnly => Cell::new(item.training_fit.label()).fg(Color::Cyan),
            TrainStatus::NeedsCloudOrMoreVram => {
                Cell::new(item.training_fit.label()).fg(Color::Red)
            }
        };

        let disk_str = if item.disk_ok {
            format!("{:.1} GB", m.disk_gb)
        } else {
            format!("{:.1} GB (!)", m.disk_gb)
        };

        table.add_row(vec![
            Cell::new(m.id).fg(Color::White),
            Cell::new(format!("{:.2}B", m.params_b)),
            Cell::new(m.default_quant),
            Cell::new(disk_str),
            Cell::new(format!("{:.1} GB", m.infer_vram_gb)),
            infer_cell,
            train_cell,
            Cell::new(m.specialty),
        ]);
    }

    println!("{table}\n");
}

pub fn print_local_registry(reg: &KilnRegistry, paths: &KilnPaths) {
    println!("\n{}", "kiln list — Local Models & LoRA Adapters".bold().cyan());
    println!("Workspace: {}\n", paths.root.display().to_string().dimmed());

    if reg.models.is_empty() {
        println!(
            "  {} No GGUF models downloaded yet. Try `kiln pull smollm2:360m` or `kiln search qwen2.5`.",
            "•".dimmed()
        );
    } else {
        let mut table = Table::new();
        table
            .load_preset(UTF8_FULL)
            .set_content_arrangement(ContentArrangement::Dynamic)
            .set_header(vec!["Model ID", "Quant", "Size", "SHA-256", "Hugging Face Repo", "Path"]);
        for m in &reg.models {
            let size_str = format_bytes(m.size_bytes);
            let sha_short = m
                .sha256
                .as_deref()
                .map(|s| &s[..s.len().min(12)])
                .unwrap_or("—");
            table.add_row(vec![
                Cell::new(&m.id).fg(Color::Green),
                Cell::new(&m.quant),
                Cell::new(size_str),
                Cell::new(sha_short),
                Cell::new(&m.hf_repo),
                Cell::new(&m.gguf_path),
            ]);
        }
        println!("{table}");
    }

    if reg.adapters.is_empty() {
        println!(
            "  {} No LoRA adapters trained yet. Try `kiln dataset import` -> `kiln train`.",
            "•".dimmed()
        );
    } else {
        let mut table = Table::new();
        table
            .load_preset(UTF8_FULL)
            .set_content_arrangement(ContentArrangement::Dynamic)
            .set_header(vec!["Adapter Name", "Base Model", "Dataset", "Rank", "Final Loss", "GGUF Ready"]);
        for a in &reg.adapters {
            let loss_str = a
                .final_loss
                .map(|l| format!("{l:.4}"))
                .unwrap_or_else(|| "—".to_string());
            let gguf_str = if a.gguf_path.is_some() { "Yes" } else { "Run `kiln adapter to-gguf`" };
            table.add_row(vec![
                Cell::new(&a.name).fg(Color::Magenta),
                Cell::new(&a.base_model_id),
                Cell::new(if a.dataset.is_empty() { "—" } else { &a.dataset }),
                Cell::new(format!("r={}", a.rank)),
                Cell::new(loss_str),
                Cell::new(gguf_str),
            ]);
        }
        println!("{table}");
    }

    if !reg.profiles.is_empty() {
        println!("\n{}", "Saved Profiles:".bold());
        for p in &reg.profiles {
            println!(
                "  [PROFILE] {} -> base: {}{} (temp={:.2}, ctx={})",
                p.name.cyan().bold(),
                p.base_model_id,
                p.lora_name
                    .as_deref()
                    .map(|l| format!(" + {l}"))
                    .unwrap_or_default(),
                p.temperature,
                p.ctx_size
            );
        }
    }
    println!();
}

pub fn print_paths(paths: &KilnPaths) {
    println!("\n{}", "kiln paths — Local Storage Layout".bold().cyan());
    println!("  {:<14} {}", "Root:".bold(), paths.root.display());
    println!("  {:<14} {}", "Models:".bold(), paths.models_dir.display());
    println!("  {:<14} {}", "Adapters:".bold(), paths.adapters_dir.display());
    println!("  {:<14} {}", "Datasets:".bold(), paths.datasets_dir.display());
    println!("  {:<14} {}", "Exports:".bold(), paths.exports_dir.display());
    println!("  {:<14} {}", "Runtime:".bold(), paths.runtime_dir.display());
    println!("  {:<14} {}", "Logs:".bold(), paths.logs_dir.display());
    println!("  {:<14} {}", "Registry:".bold(), paths.registry_file.display());
    println!();
}

pub fn print_search_results(query: &str, results: &[HfSearchResult]) {
    println!(
        "\n{} {}",
        "kiln search — Hugging Face GGUF Results for".bold().cyan(),
        format!("\"{query}\"").white().bold()
    );
    if results.is_empty() {
        println!("  No matching GGUF repos found.\n");
        return;
    }

    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec!["Hugging Face Repo", "Catalog Alias", "Downloads", "Likes"]);

    for r in results {
        let alias = r.catalog_alias.as_deref().unwrap_or("—");
        table.add_row(vec![
            Cell::new(&r.repo_id).fg(Color::White),
            Cell::new(alias).fg(if r.catalog_alias.is_some() {
                Color::Green
            } else {
                Color::DarkGrey
            }),
            Cell::new(format_count(r.downloads)),
            Cell::new(r.likes.to_string()),
        ]);
    }
    println!("{table}");
    println!(
        "{}",
        "Tip: inspect files with `kiln files <repo>` or download via `kiln pull <repo-or-alias>`.\n"
            .dimmed()
    );
}

pub fn print_repo_files(repo: &str, files: &[HfGgufFile]) {
    println!(
        "\n{} {}",
        "kiln files — GGUF Files in".bold().cyan(),
        repo.white().bold()
    );
    if files.is_empty() {
        println!("  No .gguf files found in this repo.\n");
        return;
    }

    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec!["Quant", "Size", "SHA-256", "Type", "Path"]);

    for f in files {
        let sha = f
            .sha256
            .as_deref()
            .map(|s| &s[..s.len().min(12)])
            .unwrap_or("—");
        let kind = if f.is_split { "Split Shard" } else { "Single GGUF" };
        table.add_row(vec![
            Cell::new(&f.quant).fg(Color::Cyan),
            Cell::new(format_bytes(f.size_bytes)),
            Cell::new(sha),
            Cell::new(kind),
            Cell::new(&f.path),
        ]);
    }
    println!("{table}");
    println!(
        "{}",
        format!("Tip: run `kiln pull {repo} --quant Q4_K_M` or `--file <path>`.\n").dimmed()
    );
}

pub fn print_pull_outcome(outcome: &PullOutcome) {
    let r = &outcome.record;
    println!();
    if outcome.already_cached {
        println!(
            "{} {} ({}, {}) already cached & verified.",
            "✓".green().bold(),
            r.id.bold(),
            r.quant,
            format_bytes(r.size_bytes)
        );
    } else {
        let resume_note = if outcome.resumed_from_bytes > 0 {
            format!(" (resumed from {})", format_bytes(outcome.resumed_from_bytes))
        } else {
            String::new()
        };
        println!(
            "{} Pulled {} ({}, {}){}",
            "✓".green().bold(),
            r.id.bold(),
            r.quant,
            format_bytes(r.size_bytes),
            resume_note
        );
    }

    if outcome.sha256_verified {
        if let Some(sha) = &r.sha256 {
            println!("  {} SHA-256 verified: {}", "🔒".normal(), &sha[..sha.len().min(16)]);
        }
    }
    println!("  {} Saved at: {}", "📁".normal(), r.gguf_path);
    println!(
        "  {}",
        "Next (Stage 3): `kiln run` will launch this model on your RTX 5060.\n".dimmed()
    );
}

fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

fn format_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

pub fn print_runtime_status(manifests: &[RuntimeManifest]) {
    println!("\n{}", "kiln runtime status — Installed llama.cpp Backends".bold().cyan());
    if manifests.is_empty() {
        println!(
            "  {} No local llama.cpp runtime installed yet. Run `kiln runtime install` (or `kiln run <model>`).\n",
            "•".dimmed()
        );
        return;
    }

    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec!["Backend", "Release Tag", "Server Executable", "Installed At"]);

    for m in manifests {
        table.add_row(vec![
            Cell::new(m.backend.as_str()).fg(Color::Green),
            Cell::new(&m.release_tag),
            Cell::new(&m.server_exe),
            Cell::new(&m.installed_at),
        ]);
    }
    println!("{table}\n");
}

pub fn print_dataset_list(datasets: &[DatasetMeta]) {
    println!("\n{}", "kiln dataset list — Prepared ChatML Datasets".bold().cyan());
    if datasets.is_empty() {
        println!(
            "  {} No datasets prepared yet. Import one via `kiln dataset import <file> --name <name>`.\n",
            "•".dimmed()
        );
        return;
    }

    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec!["Name", "Format", "Train / Val", "Dups Removed", "Avg / Max Chars", "Est. Max Tok"]);

    for d in datasets {
        table.add_row(vec![
            Cell::new(&d.name).fg(Color::Green),
            Cell::new(&d.detected_format),
            Cell::new(format!("{} / {}", d.train_rows, d.val_rows)),
            Cell::new(d.duplicates_removed.to_string()),
            Cell::new(format!("{} / {}", d.avg_chars, d.max_chars)),
            Cell::new(d.estimated_max_tokens.to_string()),
        ]);
    }
    println!("{table}\n");
}

pub fn print_dataset_preview(preview: &DatasetPreview) {
    let m = &preview.meta;
    println!("\n{} {}", "kiln dataset —".bold().cyan(), m.name.green().bold());
    println!(
        "  Format: {} | Valid: {} | Train: {} | Val: {} | Dropped: {} | Deduped: {}",
        m.detected_format, m.total_valid_rows, m.train_rows, m.val_rows, m.dropped_empty_or_invalid, m.duplicates_removed
    );
    println!(
        "  Avg length: {} chars | Max length: {} chars (~{} tokens)\n",
        m.avg_chars, m.max_chars, m.estimated_max_tokens
    );
    for (idx, row) in preview.sample_rows.iter().enumerate() {
        println!("{} #{}", "Sample".bold().yellow(), idx + 1);
        for msg in &row.messages {
            println!("  {}: {}", msg.role.cyan().bold(), msg.content);
        }
        println!();
    }
}

pub fn print_trainer_status(st: &TrainerEnvStatus) {
    println!("\n{}", "kiln trainer status — Isolated QLoRA Python Environment".bold().cyan());
    println!("  {:<16} {}", "Venv Ready:".bold(), if st.ready { "Yes".green() } else { "No".yellow() });
    println!("  {:<16} {}", "Python:".bold(), st.python_exe);
    println!("  {:<16} {}", "PyTorch:".bold(), st.torch_version.as_deref().unwrap_or("Not installed"));
    println!(
        "  {:<16} {}",
        "CUDA Active:".bold(),
        if st.cuda_available {
            format!("Yes ({})", st.cuda_device.as_deref().unwrap_or("GPU")).green().to_string()
        } else {
            "No".yellow().to_string()
        }
    );
    println!("  {:<16} {}", "Transformers:".bold(), st.transformers_version.as_deref().unwrap_or("—"));
    println!("  {:<16} {}", "PEFT:".bold(), st.peft_version.as_deref().unwrap_or("—"));
    println!("  {:<16} {}\n", "bitsandbytes:".bold(), st.bitsandbytes_version.as_deref().unwrap_or("—"));
}

pub fn print_adapter_trained(a: &LocalAdapterRecord) {
    println!();
    println!(
        "{} Trained LoRA adapter '{}' (base: {}, rank r={})",
        "✓".green().bold(),
        a.name.magenta().bold(),
        a.base_model_id,
        a.rank
    );
    if let Some(loss) = a.final_loss {
        println!("  Final training loss: {:.4}", loss);
    }
    if let Some(gguf) = &a.gguf_path {
        println!("  GGUF LoRA ready: {}", gguf);
    }
    println!("  Saved at: {}\n", a.adapter_path);
}

pub fn print_profiles_list(profiles: &[LocalProfileRecord]) {
    println!("\n{}", "kiln profile list — Saved Model/LoRA Presets".bold().cyan());
    if profiles.is_empty() {
        println!(
            "  {} No saved profiles yet. Create one with `kiln profile create --name <name> --base <model>`.\n",
            "•".dimmed()
        );
        return;
    }

    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec!["Name", "Base Model", "LoRA Adapter", "Temp", "Ctx", "System Prompt"]);

    for p in profiles {
        let sys_preview = if p.system_prompt.len() > 42 {
            format!("{}…", &p.system_prompt[..41])
        } else if p.system_prompt.is_empty() {
            "—".to_string()
        } else {
            p.system_prompt.clone()
        };
        table.add_row(vec![
            Cell::new(&p.name).fg(Color::Cyan),
            Cell::new(&p.base_model_id),
            Cell::new(p.lora_name.as_deref().unwrap_or("—")),
            Cell::new(format!("{:.2}", p.temperature)),
            Cell::new(p.ctx_size.to_string()),
            Cell::new(sys_preview),
        ]);
    }
    println!("{table}\n");
}

pub fn print_export_outcome(out: &ExportOutcome) {
    println!();
    println!(
        "{} Exported standalone GGUF ({}, {})",
        "✓".green().bold(),
        out.quant,
        format_bytes(out.size_bytes)
    );
    println!("  GGUF file: {}", out.gguf_path);
    println!("  Modelfile: {}", out.modelfile_path);
    if let Some(mid) = &out.registered_model_id {
        println!("  Registered locally as '{}' -> run with `kiln run {}`", mid.green().bold(), mid);
    }
    println!();
}

pub fn print_benchmark_record(b: &BenchmarkRecord) {
    println!("\n{}", "kiln bench — Performance Telemetry".bold().cyan());
    println!("  {:<18} {} ({})", "Model:".bold(), b.model_id.green().bold(), b.quant);
    if let Some(lora) = &b.lora {
        println!("  {:<18} {}", "LoRA Adapter:".bold(), lora.magenta());
    }
    println!(
        "  {:<18} {} ({})",
        "Backend:".bold(),
        b.backend.as_str(),
        b.gpu_name.as_deref().unwrap_or("CPU")
    );
    println!("  {:<18} {} ms", "Load Time:".bold(), b.load_time_ms);
    println!("  {:<18} {:.1} ms", "Avg TTFT:".bold(), b.avg_ttft_ms);
    println!(
        "  {:<18} {} (peak {:.1} tok/s)",
        "Gen Speed:".bold(),
        format!("{:.1} tok/s", b.avg_tokens_per_sec).bright_green().bold(),
        b.peak_tokens_per_sec
    );
    if let Some(vram) = b.vram_delta_mb {
        println!("  {:<18} ~{} MB", "VRAM Delta:".bold(), vram);
    }
    println!();
}

pub fn print_benchmark_history(records: &[BenchmarkRecord]) {
    println!("\n{}", "kiln bench --history — Saved Runs".bold().cyan());
    if records.is_empty() {
        println!(
            "  {} No benchmark runs recorded yet. Run `kiln bench <model_id>`.\n",
            "•".dimmed()
        );
        return;
    }

    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec!["Model", "Quant", "Backend", "Load (ms)", "Avg TTFT", "Avg tok/s", "Peak tok/s", "VRAM Delta"]);

    for r in records {
        let model_col = match &r.lora {
            Some(l) => format!("{} + {l}", r.model_id),
            None => r.model_id.clone(),
        };
        table.add_row(vec![
            Cell::new(model_col).fg(Color::White),
            Cell::new(&r.quant),
            Cell::new(r.backend.as_str()),
            Cell::new(r.load_time_ms.to_string()),
            Cell::new(format!("{:.1} ms", r.avg_ttft_ms)),
            Cell::new(format!("{:.1}", r.avg_tokens_per_sec)).fg(Color::Green),
            Cell::new(format!("{:.1}", r.peak_tokens_per_sec)),
            Cell::new(
                r.vram_delta_mb
                    .map(|v| format!("{v} MB"))
                    .unwrap_or_else(|| "—".into()),
            ),
        ]);
    }
    println!("{table}\n");
}
