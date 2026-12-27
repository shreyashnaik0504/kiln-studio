use crate::hardware::HardwareProfile;
use crate::registry::KilnPaths;
use crate::runner::{
    default_ngl, resolve_local_model, resolve_lora_path, spawn_llama_server_compressed,
    stream_completion, ChatMessage,
};
use crate::runtime::{ensure_runtime_ready, RuntimeBackend};
use chrono::Utc;
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct BenchOptions {
    pub model_target: String,
    pub lora: Option<String>,
    pub runs: usize,
    pub max_tokens: u32,
    pub ctx_size: u32,
    pub backend: String,
    pub vram_compression: String,
    pub quiet: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkRecord {
    pub model_id: String,
    pub quant: String,
    pub lora: Option<String>,
    pub backend: RuntimeBackend,
    pub gpu_name: Option<String>,
    pub runs: usize,
    pub max_tokens: u32,
    pub load_time_ms: u128,
    pub avg_ttft_ms: f64,
    pub avg_tokens_per_sec: f64,
    pub peak_tokens_per_sec: f64,
    pub vram_delta_mb: Option<u64>,
    pub timestamp: String,
}

fn benchmarks_file(paths: &KilnPaths) -> PathBuf {
    paths.root.join("benchmarks.json")
}

pub fn load_benchmarks(paths: &KilnPaths) -> Vec<BenchmarkRecord> {
    let p = benchmarks_file(paths);
    let Ok(raw) = fs::read_to_string(p) else {
        return Vec::new();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

pub fn save_benchmark(paths: &KilnPaths, rec: &BenchmarkRecord) -> Result<(), String> {
    let mut all = load_benchmarks(paths);
    all.insert(0, rec.clone());
    all.truncate(30);
    let raw = serde_json::to_string_pretty(&all)
        .map_err(|e| format!("Failed serializing benchmarks: {e}"))?;
    fs::write(benchmarks_file(paths), raw)
        .map_err(|e| format!("Failed writing benchmarks.json: {e}"))
}

pub fn run_benchmark(
    opts: BenchOptions,
    paths: &KilnPaths,
    hw: &HardwareProfile,
) -> Result<BenchmarkRecord, String> {
    paths.ensure_initialized()?;
    let model = resolve_local_model(&opts.model_target, false, paths, hw, opts.quiet)?;
    let lora_path = resolve_lora_path(opts.lora.as_deref(), paths)?;
    let runtime = ensure_runtime_ready(paths, hw, &opts.backend, opts.quiet)?;
    let ngl = default_ngl(runtime.backend, hw);

    let baseline_free_mb = hw.gpu.as_ref().map(|g| g.vram_free_mb);

    let load_start = Instant::now();
    let vram_free = hw.gpu.as_ref().map(|g| g.vram_free_mb as f64 / 1024.0);
    let guard = spawn_llama_server_compressed(
        &runtime,
        &model,
        lora_path.as_deref(),
        opts.ctx_size,
        ngl,
        paths,
        opts.quiet,
        &opts.vram_compression,
        vram_free,
    )?;
    let load_time_ms = load_start.elapsed().as_millis();

    let after_hw = HardwareProfile::detect(&paths.root);
    let vram_delta_mb = match (baseline_free_mb, after_hw.gpu.as_ref().map(|g| g.vram_free_mb)) {
        (Some(before), Some(after)) => Some(before.saturating_sub(after)),
        _ => None,
    };

    let client = Client::builder()
        .timeout(Duration::from_secs(60 * 5))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let prompts = [
        "Explain how a B-tree index speeds up database queries in 4 concise bullet points.",
        "Write a clean Rust function to merge two sorted slices and explain its time complexity.",
        "Compare LoRA and full fine-tuning for an 8GB VRAM GPU in 4 crisp sentences.",
    ];

    let runs = opts.runs.clamp(1, 10);
    let mut ttft_sum = 0f64;
    let mut tps_sum = 0f64;
    let mut peak_tps = 0f64;

    // Short warmup so first-kernel JIT compiles aren't counted
    let warmup_msgs = vec![ChatMessage {
        role: "user".to_string(),
        content: "Say ok.".to_string(),
    }];
    let _ = stream_completion(&client, guard.port(), &warmup_msgs, 0.0, Some(8), false);

    for i in 0..runs {
        let p = prompts[i % prompts.len()];
        let msgs = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "Be concise and technical.".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: p.to_string(),
            },
        ];
        if !opts.quiet {
            println!("Running benchmark pass {}/{}...", i + 1, runs);
        }
        let (_, metrics) = stream_completion(
            &client,
            guard.port(),
            &msgs,
            0.2,
            Some(opts.max_tokens),
            false,
        )?;
        ttft_sum += metrics.ttft_ms as f64;
        tps_sum += metrics.tokens_per_sec;
        peak_tps = peak_tps.max(metrics.tokens_per_sec);
    }

    let rec = BenchmarkRecord {
        model_id: model.id,
        quant: model.quant,
        lora: opts.lora,
        backend: runtime.backend,
        gpu_name: hw.gpu.as_ref().map(|g| g.name.clone()),
        runs,
        max_tokens: opts.max_tokens,
        load_time_ms,
        avg_ttft_ms: (ttft_sum / runs as f64 * 10.0).round() / 10.0,
        avg_tokens_per_sec: (tps_sum / runs as f64 * 10.0).round() / 10.0,
        peak_tokens_per_sec: (peak_tps * 10.0).round() / 10.0,
        vram_delta_mb,
        timestamp: Utc::now().to_rfc3339(),
    };

    save_benchmark(paths, &rec)?;
    Ok(rec)
}
