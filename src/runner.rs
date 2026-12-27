use crate::gguf_export;
use crate::hardware::{quiet_cmd, HardwareProfile};
use crate::hf;
use crate::registry::{KilnPaths, LocalModelRecord};
use crate::runtime::{ensure_runtime_ready, RuntimeBackend, RuntimeManifest};
use colored::Colorize;
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Child, Stdio};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct RunOptions {
    pub model_target: String,
    pub prompt: Option<String>,
    pub system_prompt: Option<String>,
    pub lora: Option<String>,
    pub ctx_size: u32,
    pub temperature: f32,
    pub max_tokens: Option<u32>,
    pub gpu_layers: Option<i32>,
    pub backend: String,
    pub auto_pull: bool,
    pub json: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct TurnMetrics {
    pub ttft_ms: u128,
    pub total_ms: u128,
    pub completion_tokens: u64,
    pub tokens_per_sec: f64,
}

#[derive(Debug, Serialize)]
pub struct OneShotJson {
    pub model: String,
    pub backend: RuntimeBackend,
    pub lora: Option<String>,
    pub reply: String,
    pub metrics: TurnMetrics,
}

#[derive(Debug, Deserialize)]
struct SseChunk {
    #[serde(default)]
    choices: Vec<SseChoice>,
    #[serde(default)]
    usage: Option<SseUsage>,
}

#[derive(Debug, Deserialize)]
struct SseChoice {
    #[serde(default)]
    delta: SseDelta,
}

#[derive(Debug, Deserialize, Default)]
struct SseDelta {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct SseUsage {
    #[serde(default)]
    completion_tokens: Option<u64>,
}

pub struct ServerGuard {
    child: Child,
    port: u16,
}

impl ServerGuard {
    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub fn quantize_local_model(
    source_id: &str,
    out_quant: &str,
    paths: &KilnPaths,
    hw: &HardwareProfile,
) -> Result<LocalModelRecord, String> {
    let mut reg = paths.ensure_initialized()?;
    let src = reg
        .find_model(source_id)
        .cloned()
        .ok_or_else(|| format!("Local model '{source_id}' not found."))?;

    let q_upper = out_quant.trim().to_ascii_uppercase();
    if q_upper.is_empty() {
        return Err("Target quantization cannot be empty.".into());
    }

    let runtime = ensure_runtime_ready(paths, hw, "auto", true)?;
    let exe_dir = Path::new(&runtime.server_exe)
        .parent()
        .ok_or_else(|| "Invalid runtime directory.".to_string())?;
    let quant_exe = exe_dir.join("llama-quantize.exe");
    if !quant_exe.is_file() {
        return Err(format!(
            "llama-quantize.exe not found in {}. Install or update a llama.cpp runtime first.",
            exe_dir.display()
        ));
    }

    let base_name = src.id.split(':').next().unwrap_or(&src.id);
    let new_id = format!("{base_name}:{}", q_upper.to_ascii_lowercase());
    let out_filename = format!(
        "{}__{}.gguf",
        base_name.replace(['/', '\\', ':', ' '], "_"),
        q_upper
    );
    let out_path = paths.models_dir.join(&out_filename);

    let out = quiet_cmd(quant_exe.to_str().unwrap_or("llama-quantize.exe"))
        .current_dir(exe_dir)
        .arg(&src.gguf_path)
        .arg(&out_path)
        .arg(&q_upper)
        .output()
        .map_err(|e| format!("Failed launching llama-quantize: {e}"))?;

    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("Quantization failed: {}", err.lines().rev().take(6).collect::<Vec<_>>().join(" ")));
    }

    let size_bytes = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    let rec = LocalModelRecord {
        id: new_id,
        gguf_path: out_path.display().to_string(),
        quant: q_upper,
        size_bytes,
        hf_repo: src.hf_repo,
        filename: out_filename,
        sha256: None,
        mmproj_path: src.mmproj_path,
        pulled_at: chrono::Utc::now().to_rfc3339(),
    };
    reg.upsert_model(rec.clone());
    paths.save_registry(&reg)?;
    Ok(rec)
}

pub fn default_ngl(backend: RuntimeBackend, _hw: &HardwareProfile) -> i32 {
    match backend {
        RuntimeBackend::Cuda | RuntimeBackend::Cuda13 | RuntimeBackend::Vulkan => 999,
        RuntimeBackend::Cpu => 0,
    }
}

fn find_free_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("Failed to bind ephemeral port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Failed reading local port: {e}"))?
        .port();
    Ok(port)
}

pub fn resolve_local_model(
    target: &str,
    auto_pull: bool,
    paths: &KilnPaths,
    hw: &HardwareProfile,
    quiet: bool,
) -> Result<LocalModelRecord, String> {
    let reg = paths.ensure_initialized()?;
    if let Some(found) = reg.find_model(target) {
        if Path::new(&found.gguf_path).exists() {
            return Ok(found.clone());
        }
    }

    if auto_pull {
        if !quiet {
            println!(
                "Model '{}' not downloaded yet — pulling it now via Stage 2 downloader...",
                target.bold()
            );
        }
        let outcome = hf::pull_model(target, None, None, false, paths, hw, quiet)?;
        return Ok(outcome.record);
    }

    Err(format!(
        "Model '{}' is not downloaded locally. Run `kiln pull {}` or pass `--auto-pull`.",
        target, target
    ))
}

pub fn resolve_lora_path(lora_arg: Option<&str>, paths: &KilnPaths) -> Result<Option<String>, String> {
    let Some(raw) = lora_arg else {
        return Ok(None);
    };
    let p = Path::new(raw);
    if p.is_file() {
        return Ok(Some(p.display().to_string()));
    }
    let reg = paths.load_registry()?;
    if let Some(adapter) = reg.find_adapter(raw) {
        if let Some(gguf) = &adapter.gguf_path {
            if Path::new(gguf).is_file() {
                return Ok(Some(gguf.clone()));
            }
        }
        // Auto-convert PEFT adapter to GGUF on first use
        let updated = gguf_export::convert_adapter_to_gguf(&adapter.name, paths, false)?;
        if let Some(gguf) = updated.gguf_path {
            return Ok(Some(gguf));
        }
    }
    Err(format!(
        "LoRA adapter '{}' not found as a .gguf file or registered adapter.",
        raw
    ))
}

pub fn spawn_llama_server(
    runtime: &RuntimeManifest,
    model: &LocalModelRecord,
    lora_path: Option<&str>,
    ctx_size: u32,
    ngl: i32,
    paths: &KilnPaths,
    quiet: bool,
) -> Result<ServerGuard, String> {
    spawn_llama_server_compressed(
        runtime,
        model,
        lora_path,
        ctx_size,
        ngl,
        paths,
        quiet,
        "balanced",
        None,
    )
}

pub fn spawn_llama_server_compressed(
    runtime: &RuntimeManifest,
    model: &LocalModelRecord,
    lora_path: Option<&str>,
    ctx_size: u32,
    ngl: i32,
    paths: &KilnPaths,
    quiet: bool,
    vram_compression: &str,
    vram_free_gb: Option<f64>,
) -> Result<ServerGuard, String> {
    let first = spawn_llama_once(
        runtime,
        model,
        lora_path,
        ctx_size,
        ngl,
        paths,
        quiet,
        vram_compression,
        vram_free_gb,
    );
    if first.is_ok() {
        return first;
    }
    let first_err = first.err().unwrap_or_default();

    // Step 2: retry on GPU without aggressive KV/flash-attn/ncmoe flags
    if vram_compression != "safe" && ngl != 0 {
        if let Ok(g) = spawn_llama_once(
            runtime,
            model,
            lora_path,
            ctx_size.min(2048),
            ngl,
            paths,
            quiet,
            "safe",
            vram_free_gb,
        ) {
            return Ok(g);
        }
    }

    // Step 3: final safe CPU/mmap fallback if GPU offload OOMs or driver rejects
    if ngl != 0 {
        spawn_llama_once(
            runtime,
            model,
            lora_path,
            ctx_size.min(2048),
            0,
            paths,
            quiet,
            "safe",
            None,
        )
        .map_err(|e2| format!("{first_err} (safe fallback also failed: {e2})"))
    } else {
        Err(first_err)
    }
}

fn spawn_llama_once(
    runtime: &RuntimeManifest,
    model: &LocalModelRecord,
    lora_path: Option<&str>,
    ctx_size: u32,
    ngl: i32,
    paths: &KilnPaths,
    quiet: bool,
    vram_compression: &str,
    vram_free_gb: Option<f64>,
) -> Result<ServerGuard, String> {
    let port = find_free_port()?;
    let log_path = paths.logs_dir.join("llama-server.log");
    let log_out = File::create(&log_path)
        .map_err(|e| format!("Failed creating log {}: {e}", log_path.display()))?;
    let log_err = log_out
        .try_clone()
        .map_err(|e| format!("Failed cloning log handle: {e}"))?;

    let optimal_threads = thread::available_parallelism()
        .map(|n| (n.get() / 2).clamp(2, 8))
        .unwrap_or(4);

    let comp = vram_compression.trim().to_ascii_lowercase();
    let model_gb = (model.size_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    let lower_id = format!("{} {}", model.id, model.gguf_path).to_ascii_lowercase();
    let is_moe = ["a3b", "moe", "mixtral", "deepseek-v2", "deepseek-v3", "qwen3-30b"]
        .iter()
        .any(|k| lower_id.contains(k));

    // Smart hybrid VRAM/RAM layer split so 14B-30B+ models fit in 6-8 GB VRAM without OOM crashes
    let effective_ngl = if comp == "airstream" {
        0 // Air-Stream: stream layers via NVMe mmap + system RAM (<1 GB VRAM)
    } else if ngl <= 0 || comp == "off" {
        ngl
    } else if let Some(free_gb) = vram_free_gb {
        let budget = if comp == "extreme" { (free_gb - 1.1).max(0.4) } else { (free_gb - 0.85).max(0.6) };
        if model_gb > budget && model_gb > 0.5 {
            if is_moe && comp == "extreme" {
                999 // MoE keeps attention in VRAM while -ncmoe offloads experts to RAM
            } else {
                let ratio = (budget / model_gb).clamp(0.05, 0.95);
                ((ratio * 34.0).round() as i32).clamp(2, 99)
            }
        } else {
            ngl
        }
    } else {
        ngl
    };

    let effective_ctx = if comp == "airstream" { ctx_size.min(2048) } else { ctx_size };
    let mut cmd = quiet_cmd(&runtime.server_exe);
    cmd.arg("-m")
        .arg(&model.gguf_path)
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("-c")
        .arg(effective_ctx.to_string())
        .arg("-ngl")
        .arg(effective_ngl.to_string())
        .arg("-np")
        .arg("1")
        .arg("-t")
        .arg(optimal_threads.to_string())
        .arg("-tb")
        .arg(optimal_threads.to_string())
        .arg("--no-warmup")
        .stdout(Stdio::from(log_out))
        .stderr(Stdio::from(log_err));

    match comp.as_str() {
        "airstream" => {
            cmd.arg("-fa").arg("on")
                .arg("-ctk").arg("q4_0")
                .arg("-ctv").arg("q4_0")
                .arg("-b").arg("256")
                .arg("-ub").arg("256");
        }
        "extreme" => {
            cmd.arg("-fa").arg("on")
                .arg("-ctk").arg("q4_0")
                .arg("-ctv").arg("q4_0");
            if is_moe {
                cmd.arg("-ncmoe").arg("999");
            }
        }
        "balanced" => {
            cmd.arg("-fa").arg("on")
                .arg("-ctk").arg("q8_0")
                .arg("-ctv").arg("q8_0");
        }
        "safe" => {}
        _ => {
            cmd.arg("-fa").arg("auto");
        }
    }

    if let Some(lora) = lora_path {
        cmd.arg("--lora").arg(lora);
    }

    if let Some(mmproj) = model.mmproj_path.as_deref() {
        if Path::new(mmproj).is_file() {
            cmd.arg("--mmproj").arg(mmproj);
        }
    }

    if let Some(exe_dir) = Path::new(&runtime.server_exe).parent() {
        cmd.current_dir(exe_dir);
    }

    let child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start llama-server ({}): {e}", runtime.server_exe))?;

    let mut guard = ServerGuard { child, port };

    let client = Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;
    let health_url = format!("http://127.0.0.1:{port}/health");

    let pb = if quiet {
        ProgressBar::hidden()
    } else {
        let bar = ProgressBar::new_spinner();
        bar.set_style(
            ProgressStyle::with_template("{spinner:.cyan} {msg}")
                .unwrap_or_else(|_| ProgressStyle::default_spinner()),
        );
        bar.set_message(format!(
            "Loading {} ({}, ngl={}) on {}...",
            model.id,
            model.quant,
            ngl,
            runtime.backend.as_str()
        ));
        bar.enable_steady_tick(Duration::from_millis(90));
        bar
    };

    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        if let Ok(Some(status)) = guard.child.try_wait() {
            pb.finish_and_clear();
            let tail = read_log_tail(&log_path, 20);
            return Err(format!(
                "llama-server exited early with status {status}.\nLog ({}):\n{tail}",
                log_path.display()
            ));
        }

        if let Ok(resp) = client.get(&health_url).send() {
            if resp.status().is_success() {
                pb.finish_and_clear();
                return Ok(guard);
            }
        }

        if Instant::now() >= deadline {
            pb.finish_and_clear();
            let tail = read_log_tail(&log_path, 20);
            return Err(format!(
                "Timed out waiting for llama-server /health.\nLog ({}):\n{tail}",
                log_path.display()
            ));
        }

        thread::sleep(Duration::from_millis(180));
    }
}

fn read_log_tail(path: &Path, lines: usize) -> String {
    let Ok(raw) = fs::read_to_string(path) else {
        return String::from("(no log available)");
    };
    let all: Vec<&str> = raw.lines().collect();
    let start = all.len().saturating_sub(lines);
    all[start..].join("\n")
}

pub fn parse_sse_line(line: &str) -> Option<Result<(Option<String>, Option<u64>), String>> {
    let trimmed = line.trim();
    if trimmed.is_empty() || !trimmed.starts_with("data:") {
        return None;
    }
    let payload = trimmed.trim_start_matches("data:").trim();
    if payload == "[DONE]" {
        return Some(Ok((None, None)));
    }
    match serde_json::from_str::<SseChunk>(payload) {
        Ok(chunk) => {
            let text = chunk
                .choices
                .into_iter()
                .next()
                .and_then(|c| c.delta.content);
            let tokens = chunk.usage.and_then(|u| u.completion_tokens);
            Some(Ok((text, tokens)))
        }
        Err(e) => Some(Err(format!("Failed parsing SSE chunk: {e}"))),
    }
}

pub fn stream_completion(
    client: &Client,
    port: u16,
    messages: &[ChatMessage],
    temperature: f32,
    max_tokens: Option<u32>,
    print_live: bool,
) -> Result<(String, TurnMetrics), String> {
    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let mut body = serde_json::json!({
        "messages": messages,
        "temperature": temperature,
        "stream": true,
        "stream_options": { "include_usage": true }
    });
    if let Some(mt) = max_tokens {
        body["max_tokens"] = serde_json::json!(mt);
    }

    let start = Instant::now();
    let resp = client
        .post(&url)
        .json(&body)
        .send()
        .map_err(|e| format!("Chat request failed: {e}"))?
        .error_for_status()
        .map_err(|e| format!("Inference server returned error: {e}"))?;

    let mut reader = BufReader::new(resp);
    let mut line = String::new();
    let mut full_reply = String::new();
    let mut first_token_ms: Option<u128> = None;
    let mut chunk_count = 0u64;
    let mut usage_tokens: Option<u64> = None;

    let mut stdout = io::stdout();
    loop {
        line.clear();
        let bytes_read = reader
            .read_line(&mut line)
            .map_err(|e| format!("Stream read error: {e}"))?;
        if bytes_read == 0 {
            break;
        }

        if let Some(parsed) = parse_sse_line(&line) {
            match parsed {
                Ok((Some(delta), usage)) => {
                    if let Some(u) = usage {
                        usage_tokens = Some(u);
                    }
                    if !delta.is_empty() {
                        if first_token_ms.is_none() {
                            first_token_ms = Some(start.elapsed().as_millis());
                        }
                        chunk_count += 1;
                        full_reply.push_str(&delta);
                        if print_live {
                            print!("{delta}");
                            let _ = stdout.flush();
                        }
                    }
                }
                Ok((None, usage)) => {
                    if let Some(u) = usage {
                        usage_tokens = Some(u);
                    }
                    if line.trim() == "data: [DONE]" {
                        break;
                    }
                }
                Err(_) => continue,
            }
        }
    }

    let total_ms = start.elapsed().as_millis().max(1);
    let ttft_ms = first_token_ms.unwrap_or(total_ms);
    let completion_tokens = usage_tokens.unwrap_or(chunk_count);
    let gen_ms = if first_token_ms.is_some() && total_ms > ttft_ms + 10 {
        total_ms - ttft_ms
    } else {
        total_ms
    };
    let tokens_per_sec = if completion_tokens > 0 {
        (completion_tokens as f64) / (gen_ms as f64 / 1000.0)
    } else {
        0.0
    };

    Ok((
        full_reply,
        TurnMetrics {
            ttft_ms,
            total_ms,
            completion_tokens,
            tokens_per_sec,
        },
    ))
}

pub fn run_model(mut opts: RunOptions, paths: &KilnPaths, hw: &HardwareProfile) -> Result<(), String> {
    // Allow launching directly by saved profile name (`kiln run rust-mentor`)
    if let Ok(reg) = paths.load_registry() {
        if let Some(profile) = reg.find_profile(&opts.model_target) {
            opts.model_target = profile.base_model_id.clone();
            if opts.lora.is_none() {
                opts.lora = profile.lora_name.clone();
            }
            if opts.system_prompt.is_none() && !profile.system_prompt.trim().is_empty() {
                opts.system_prompt = Some(profile.system_prompt.clone());
            }
            opts.temperature = profile.temperature;
            opts.ctx_size = profile.ctx_size;
        }
    }

    let model = resolve_local_model(&opts.model_target, opts.auto_pull, paths, hw, opts.json)?;
    let lora_path = resolve_lora_path(opts.lora.as_deref(), paths)?;
    let runtime = ensure_runtime_ready(paths, hw, &opts.backend, opts.json)?;
    let ngl = opts.gpu_layers.unwrap_or_else(|| default_ngl(runtime.backend, hw));
    // On low-RAM CPU-only PCs, cap default context at 2048 so memory stays safe
    let effective_ctx = if hw.is_low_resource_pc() && opts.ctx_size > 2048 {
        2048
    } else {
        opts.ctx_size
    };

    let guard = spawn_llama_server(
        &runtime,
        &model,
        lora_path.as_deref(),
        effective_ctx,
        ngl,
        paths,
        opts.json,
    )?;

    let chat_client = Client::builder()
        .timeout(Duration::from_secs(60 * 10))
        .build()
        .map_err(|e| format!("Chat HTTP client error: {e}"))?;

    let mut system_prompt = opts
        .system_prompt
        .clone()
        .unwrap_or_else(|| "You are a helpful, concise, technically accurate AI assistant.".to_string());

    let mut history: Vec<ChatMessage> = vec![ChatMessage {
        role: "system".to_string(),
        content: system_prompt.clone(),
    }];

    // One-shot prompt mode
    if let Some(single_prompt) = opts.prompt {
        history.push(ChatMessage {
            role: "user".to_string(),
            content: single_prompt,
        });
        let (reply, metrics) = stream_completion(
            &chat_client,
            guard.port,
            &history,
            opts.temperature,
            opts.max_tokens,
            !opts.json,
        )?;
        if opts.json {
            let payload = OneShotJson {
                model: model.id,
                backend: runtime.backend,
                lora: lora_path,
                reply,
                metrics,
            };
            println!("{}", serde_json::to_string_pretty(&payload).unwrap());
        } else {
            println!(
                "\n\n{}",
                format!(
                    "[{} tokens · TTFT {} ms · {:.1} tok/s]",
                    metrics.completion_tokens, metrics.ttft_ms, metrics.tokens_per_sec
                )
                .dimmed()
            );
        }
        return Ok(());
    }

    // Interactive terminal chat mode
    println!(
        "\n{} {} ({}, backend: {}, ctx: {})",
        "kiln chat —".bold().cyan(),
        model.id.green().bold(),
        model.quant,
        runtime.backend.as_str(),
        opts.ctx_size
    );
    if let Some(lora) = &lora_path {
        println!("{} {}", "LoRA attached:".bold().magenta(), lora);
    }
    println!(
        "{}\n",
        "Type a message to chat. Commands: /clear, /stats, /system <text>, /help, /exit".dimmed()
    );

    let mut last_metrics: Option<TurnMetrics> = None;
    let mut total_tokens = 0u64;
    let mut total_gen_ms = 0u128;

    let stdin = io::stdin();
    let mut input = String::new();
    loop {
        print!("{} ", "you>".bright_cyan().bold());
        let _ = io::stdout().flush();

        input.clear();
        let read = stdin
            .read_line(&mut input)
            .map_err(|e| format!("Failed reading terminal input: {e}"))?;
        if read == 0 {
            break;
        }
        let trimmed = input.trim();
        if trimmed.is_empty() {
            continue;
        }

        if trimmed.starts_with('/') {
            let mut parts = trimmed.splitn(2, ' ');
            let cmd = parts.next().unwrap_or("");
            let arg = parts.next().unwrap_or("").trim();
            match cmd {
                "/exit" | "/quit" => break,
                "/help" => {
                    println!("  /clear          Reset conversation history");
                    println!("  /stats          Show last-turn & session tok/s metrics");
                    println!("  /system <text>  Update system prompt & reset chat");
                    println!("  /exit           Stop llama-server and exit\n");
                    continue;
                }
                "/clear" => {
                    history.truncate(1);
                    println!("{}\n", "Conversation cleared.".dimmed());
                    continue;
                }
                "/system" => {
                    if arg.is_empty() {
                        println!("Current system prompt: {}\n", system_prompt);
                    } else {
                        system_prompt = arg.to_string();
                        history = vec![ChatMessage {
                            role: "system".to_string(),
                            content: system_prompt.clone(),
                        }];
                        println!("{}\n", "System prompt updated & chat reset.".dimmed());
                    }
                    continue;
                }
                "/stats" => {
                    if let Some(m) = &last_metrics {
                        let avg_tps = if total_gen_ms > 0 {
                            (total_tokens as f64) / (total_gen_ms as f64 / 1000.0)
                        } else {
                            0.0
                        };
                        println!(
                            "Last turn: {} tokens · TTFT {} ms · {:.1} tok/s | Session avg: {:.1} tok/s ({} tokens)\n",
                            m.completion_tokens, m.ttft_ms, m.tokens_per_sec, avg_tps, total_tokens
                        );
                    } else {
                        println!("{}\n", "No turns completed yet.".dimmed());
                    }
                    continue;
                }
                _ => {
                    println!("Unknown command '{}'. Type /help.\n", cmd);
                    continue;
                }
            }
        }

        history.push(ChatMessage {
            role: "user".to_string(),
            content: trimmed.to_string(),
        });

        print!("{} ", "kiln>".bright_green().bold());
        let _ = io::stdout().flush();

        let (reply, metrics) = stream_completion(
            &chat_client,
            guard.port,
            &history,
            opts.temperature,
            opts.max_tokens,
            true,
        )?;

        history.push(ChatMessage {
            role: "assistant".to_string(),
            content: reply,
        });

        total_tokens += metrics.completion_tokens;
        total_gen_ms += metrics.total_ms.saturating_sub(metrics.ttft_ms).max(1);
        println!(
            "\n{}\n",
            format!(
                "[{} tokens · TTFT {} ms · {:.1} tok/s]",
                metrics.completion_tokens, metrics.ttft_ms, metrics.tokens_per_sec
            )
            .dimmed()
        );
        last_metrics = Some(metrics);
    }

    Ok(())
}

#[derive(Debug, Serialize)]
pub struct CompareOutcome {
    pub prompt: String,
    pub base_model: String,
    pub lora_name: String,
    pub base_reply: String,
    pub base_metrics: TurnMetrics,
    pub lora_reply: String,
    pub lora_metrics: TurnMetrics,
}

pub fn compare_base_vs_lora(
    base_target: &str,
    lora_name: &str,
    prompt: &str,
    system_prompt: Option<&str>,
    ctx_size: u32,
    temperature: f32,
    backend_arg: &str,
    paths: &KilnPaths,
    hw: &HardwareProfile,
    json_mode: bool,
) -> Result<CompareOutcome, String> {
    let model = resolve_local_model(base_target, false, paths, hw, json_mode)?;
    let lora_path = resolve_lora_path(Some(lora_name), paths)?
        .ok_or_else(|| format!("LoRA adapter '{lora_name}' could not be resolved."))?;
    let runtime = ensure_runtime_ready(paths, hw, backend_arg, json_mode)?;
    let ngl = default_ngl(runtime.backend, hw);

    let sys = system_prompt
        .unwrap_or("You are a helpful, concise, technically accurate AI assistant.")
        .to_string();
    let messages = vec![
        ChatMessage {
            role: "system".to_string(),
            content: sys,
        },
        ChatMessage {
            role: "user".to_string(),
            content: prompt.to_string(),
        },
    ];

    let client = Client::builder()
        .timeout(Duration::from_secs(60 * 10))
        .build()
        .map_err(|e| format!("Chat HTTP client error: {e}"))?;

    if !json_mode {
        println!("\n{} {}", "[1/2] Base Model:".bold().cyan(), model.id.bold());
    }
    let (base_reply, base_metrics) = {
        let guard = spawn_llama_server(&runtime, &model, None, ctx_size, ngl, paths, json_mode)?;
        let res = stream_completion(&client, guard.port, &messages, temperature, None, !json_mode)?;
        if !json_mode {
            println!(
                "\n{}\n",
                format!(
                    "[Base · {} tokens · TTFT {} ms · {:.1} tok/s]",
                    res.1.completion_tokens, res.1.ttft_ms, res.1.tokens_per_sec
                )
                .dimmed()
            );
        }
        res
    };

    if !json_mode {
        println!(
            "{} {} + {}",
            "[2/2] Base + LoRA:".bold().magenta(),
            model.id.bold(),
            lora_name.magenta().bold()
        );
    }
    let (lora_reply, lora_metrics) = {
        let guard = spawn_llama_server(
            &runtime,
            &model,
            Some(&lora_path),
            ctx_size,
            ngl,
            paths,
            json_mode,
        )?;
        let res = stream_completion(&client, guard.port, &messages, temperature, None, !json_mode)?;
        if !json_mode {
            println!(
                "\n{}\n",
                format!(
                    "[LoRA · {} tokens · TTFT {} ms · {:.1} tok/s]",
                    res.1.completion_tokens, res.1.ttft_ms, res.1.tokens_per_sec
                )
                .dimmed()
            );
        }
        res
    };

    Ok(CompareOutcome {
        prompt: prompt.to_string(),
        base_model: model.id,
        lora_name: lora_name.to_string(),
        base_reply,
        base_metrics,
        lora_reply,
        lora_metrics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_openai_sse_chunks() {
        let line = r#"data: {"choices":[{"delta":{"content":"Hello"}}]}"#;
        let parsed = parse_sse_line(line).unwrap().unwrap();
        assert_eq!(parsed.0.as_deref(), Some("Hello"));
        assert_eq!(parsed.1, None);

        let usage_line = r#"data: {"choices":[],"usage":{"completion_tokens":42}}"#;
        let parsed_usage = parse_sse_line(usage_line).unwrap().unwrap();
        assert_eq!(parsed_usage.0, None);
        assert_eq!(parsed_usage.1, Some(42));

        let done = parse_sse_line("data: [DONE]").unwrap().unwrap();
        assert_eq!(done.0, None);
        assert_eq!(done.1, None);

        assert!(parse_sse_line(": keepalive").is_none());
    }
}
