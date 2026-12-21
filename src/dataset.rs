use crate::registry::KilnPaths;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatExample {
    pub messages: Vec<DatasetMessage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetMeta {
    pub name: String,
    pub source_file: String,
    pub detected_format: String,
    pub total_valid_rows: usize,
    pub dropped_empty_or_invalid: usize,
    pub duplicates_removed: usize,
    pub train_rows: usize,
    pub val_rows: usize,
    pub avg_chars: usize,
    pub max_chars: usize,
    pub estimated_max_tokens: usize,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DatasetPreview {
    pub meta: DatasetMeta,
    pub sample_rows: Vec<ChatExample>,
}

pub fn sanitize_dataset_name(name: &str) -> Result<String, String> {
    let clean: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = clean.trim_matches('-').to_string();
    if trimmed.is_empty() {
        return Err("Dataset name must contain at least one alphanumeric character.".to_string());
    }
    Ok(trimmed)
}

pub fn dataset_dir(paths: &KilnPaths, name: &str) -> PathBuf {
    paths.datasets_dir.join(name)
}

pub fn import_dataset_from_file(
    source_path: &Path,
    name: &str,
    val_ratio: f64,
    default_system: Option<&str>,
    paths: &KilnPaths,
) -> Result<DatasetPreview, String> {
    let raw = fs::read_to_string(source_path)
        .map_err(|e| format!("Failed to read dataset file {}: {e}", source_path.display()))?;
    let source_name = source_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("dataset.txt")
        .to_string();
    import_dataset_from_text(&raw, &source_name, name, val_ratio, default_system, paths)
}

pub fn import_dataset_from_text(
    raw: &str,
    source_name: &str,
    name: &str,
    val_ratio: f64,
    default_system: Option<&str>,
    paths: &KilnPaths,
) -> Result<DatasetPreview, String> {
    paths.ensure_initialized()?;
    let safe_name = sanitize_dataset_name(name)?;
    let ext = Path::new(source_name)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let (parsed, dropped, detected_format) =
        parse_raw_examples(raw, &ext, default_system.map(str::trim).filter(|s| !s.is_empty()))?;

    if parsed.is_empty() {
        return Err(
            "No valid training rows found. Supported: ChatML .jsonl, Alpaca .json/.jsonl, prompt/response .csv, or User:/Assistant: .txt."
                .to_string(),
        );
    }

    // Deduplicate exact message sequences while preserving deterministic order
    let mut seen = HashSet::new();
    let mut unique = Vec::with_capacity(parsed.len());
    let mut duplicates_removed = 0usize;
    for ex in parsed {
        let key = serde_json::to_string(&ex).unwrap_or_default();
        if seen.insert(key) {
            unique.push(ex);
        } else {
            duplicates_removed += 1;
        }
    }

    // Deterministic shuffle so train/val split isn't biased by file order
    deterministic_shuffle(&mut unique);

    let clamped_ratio = val_ratio.clamp(0.0, 0.4);
    let val_count = if unique.len() >= 5 && clamped_ratio > 0.0 {
        ((unique.len() as f64 * clamped_ratio).round() as usize).clamp(1, unique.len() - 1)
    } else {
        0
    };
    let train_count = unique.len() - val_count;
    let train_rows = &unique[..train_count];
    let val_rows = &unique[train_count..];

    let mut total_chars = 0usize;
    let mut max_chars = 0usize;
    for ex in &unique {
        let len: usize = ex.messages.iter().map(|m| m.content.len()).sum();
        total_chars += len;
        max_chars = max_chars.max(len);
    }
    let avg_chars = total_chars / unique.len();
    let estimated_max_tokens = (max_chars as f64 / 3.6).ceil() as usize;

    let out_dir = dataset_dir(paths, &safe_name);
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("Failed creating dataset dir {}: {e}", out_dir.display()))?;

    write_jsonl(&out_dir.join("train.jsonl"), train_rows)?;
    write_jsonl(&out_dir.join("val.jsonl"), val_rows)?;

    let meta = DatasetMeta {
        name: safe_name,
        source_file: source_name.to_string(),
        detected_format,
        total_valid_rows: unique.len(),
        dropped_empty_or_invalid: dropped,
        duplicates_removed,
        train_rows: train_rows.len(),
        val_rows: val_rows.len(),
        avg_chars,
        max_chars,
        estimated_max_tokens,
        created_at: Utc::now().to_rfc3339(),
    };

    let meta_json = serde_json::to_string_pretty(&meta)
        .map_err(|e| format!("Failed serializing dataset meta: {e}"))?;
    fs::write(out_dir.join("dataset_meta.json"), meta_json)
        .map_err(|e| format!("Failed writing dataset_meta.json: {e}"))?;

    let sample_rows = unique.into_iter().take(5).collect();
    Ok(DatasetPreview { meta, sample_rows })
}

pub fn list_datasets(paths: &KilnPaths) -> Result<Vec<DatasetMeta>, String> {
    if !paths.datasets_dir.exists() {
        return Ok(Vec::new());
    }
    let mut list = Vec::new();
    let entries = fs::read_dir(&paths.datasets_dir)
        .map_err(|e| format!("Failed reading datasets dir: {e}"))?;
    for entry in entries.flatten() {
        let meta_path = entry.path().join("dataset_meta.json");
        if meta_path.exists() {
            if let Ok(raw) = fs::read_to_string(&meta_path) {
                if let Ok(meta) = serde_json::from_str::<DatasetMeta>(&raw) {
                    list.push(meta);
                }
            }
        }
    }
    list.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    Ok(list)
}

pub fn preview_dataset(
    name: &str,
    max_rows: usize,
    paths: &KilnPaths,
) -> Result<DatasetPreview, String> {
    let dir = dataset_dir(paths, name);
    let meta_path = dir.join("dataset_meta.json");
    if !meta_path.exists() {
        return Err(format!("Dataset '{name}' not found. Run `kiln dataset list`."));
    }
    let meta_raw = fs::read_to_string(&meta_path)
        .map_err(|e| format!("Failed reading {}: {e}", meta_path.display()))?;
    let meta: DatasetMeta = serde_json::from_str(&meta_raw)
        .map_err(|e| format!("Invalid dataset_meta.json: {e}"))?;

    let train_raw = fs::read_to_string(dir.join("train.jsonl")).unwrap_or_default();
    let mut sample_rows = Vec::new();
    for line in train_raw.lines().take(max_rows.max(1)) {
        if let Ok(ex) = serde_json::from_str::<ChatExample>(line) {
            sample_rows.push(ex);
        }
    }

    Ok(DatasetPreview { meta, sample_rows })
}

pub fn remove_dataset(name: &str, paths: &KilnPaths) -> Result<(), String> {
    let dir = dataset_dir(paths, name);
    if !dir.exists() {
        return Err(format!("Dataset '{name}' does not exist."));
    }
    fs::remove_dir_all(&dir)
        .map_err(|e| format!("Failed removing dataset {}: {e}", dir.display()))
}

fn write_jsonl(path: &Path, rows: &[ChatExample]) -> Result<(), String> {
    let file = File::create(path)
        .map_err(|e| format!("Failed creating {}: {e}", path.display()))?;
    let mut writer = BufWriter::new(file);
    for row in rows {
        let line = serde_json::to_string(row)
            .map_err(|e| format!("JSON serialize error: {e}"))?;
        writeln!(writer, "{line}").map_err(|e| format!("Write error: {e}"))?;
    }
    writer.flush().map_err(|e| format!("Flush error: {e}"))
}

fn deterministic_shuffle<T>(items: &mut [T]) {
    // Simple deterministic Fisher-Yates using FNV-seeded xorshift64
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15 ^ (items.len() as u64);
    for i in (1..items.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let j = (state as usize) % (i + 1);
        items.swap(i, j);
    }
}

fn parse_raw_examples(
    raw: &str,
    ext: &str,
    default_system: Option<&str>,
) -> Result<(Vec<ChatExample>, usize, String), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Input dataset is empty.".to_string());
    }

    if ext == "csv" {
        return parse_csv(trimmed, default_system);
    }

    if ext == "json" || (trimmed.starts_with('[') && ext != "jsonl") {
        if let Ok(arr) = serde_json::from_str::<Vec<serde_json::Value>>(trimmed) {
            return parse_json_values(arr, default_system, "JSON Array");
        }
    }

    if ext == "jsonl" || trimmed.starts_with('{') {
        let mut vals = Vec::new();
        let mut dropped = 0usize;
        for line in trimmed.lines() {
            let l = line.trim();
            if l.is_empty() {
                continue;
            }
            match serde_json::from_str::<serde_json::Value>(l) {
                Ok(v) => vals.push(v),
                Err(_) => dropped += 1,
            }
        }
        if !vals.is_empty() {
            let (examples, inner_drop, fmt) = parse_json_values(vals, default_system, "JSONL")?;
            return Ok((examples, dropped + inner_drop, fmt));
        }
    }

    // Fallback: CSV auto-detect if commas & header present
    if ext != "txt" && trimmed.lines().next().unwrap_or("").contains(',') {
        if let Ok(res) = parse_csv(trimmed, default_system) {
            if !res.0.is_empty() {
                return Ok(res);
            }
        }
    }

    parse_text_dialogue(trimmed, default_system)
}

fn parse_json_values(
    values: Vec<serde_json::Value>,
    default_system: Option<&str>,
    prefix: &str,
) -> Result<(Vec<ChatExample>, usize, String), String> {
    let mut out = Vec::new();
    let mut dropped = 0usize;
    let mut kind = format!("{prefix} (Alpaca/QA)");

    for val in values {
        if let Some(msgs) = val.get("messages").and_then(|v| v.as_array()) {
            kind = format!("{prefix} (ChatML)");
            let mut clean_msgs = Vec::new();
            for m in msgs {
                let role = m
                    .get("role")
                    .and_then(|r| r.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase();
                let content = m
                    .get("content")
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if !role.is_empty() && !content.is_empty() {
                    clean_msgs.push(DatasetMessage { role, content });
                }
            }
            if clean_msgs.iter().any(|m| m.role == "user")
                && clean_msgs.iter().any(|m| m.role == "assistant")
            {
                if let Some(sys) = default_system {
                    if !clean_msgs.iter().any(|m| m.role == "system") {
                        clean_msgs.insert(
                            0,
                            DatasetMessage {
                                role: "system".to_string(),
                                content: sys.to_string(),
                            },
                        );
                    }
                }
                out.push(ChatExample {
                    messages: clean_msgs,
                });
            } else {
                dropped += 1;
            }
            continue;
        }

        // Alpaca / Prompt-Completion shapes
        let instruction = first_non_empty_str(
            &val,
            &["instruction", "prompt", "question", "user", "query"],
        );
        let input = first_non_empty_str(&val, &["input", "context"]);
        let output = first_non_empty_str(
            &val,
            &["output", "completion", "response", "answer", "assistant"],
        );
        let sys_field = first_non_empty_str(&val, &["system"]);

        match (instruction, output) {
            (Some(inst), Some(ans)) => {
                let user_text = match input {
                    Some(inp) => format!("{inst}\n\n{inp}"),
                    None => inst,
                };
                let mut messages = Vec::new();
                if let Some(sys) = sys_field.or_else(|| default_system.map(str::to_string)) {
                    messages.push(DatasetMessage {
                        role: "system".to_string(),
                        content: sys,
                    });
                }
                messages.push(DatasetMessage {
                    role: "user".to_string(),
                    content: user_text,
                });
                messages.push(DatasetMessage {
                    role: "assistant".to_string(),
                    content: ans,
                });
                out.push(ChatExample { messages });
            }
            _ => dropped += 1,
        }
    }

    Ok((out, dropped, kind))
}

fn first_non_empty_str(val: &serde_json::Value, keys: &[&str]) -> Option<String> {
    for k in keys {
        if let Some(s) = val.get(*k).and_then(|v| v.as_str()) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn parse_csv(
    raw: &str,
    default_system: Option<&str>,
) -> Result<(Vec<ChatExample>, usize, String), String> {
    let mut reader = csv::ReaderBuilder::new()
        .flexible(true)
        .from_reader(raw.as_bytes());
    let headers: Vec<String> = reader
        .headers()
        .map_err(|e| format!("Failed reading CSV headers: {e}"))?
        .iter()
        .map(|h| h.trim().to_ascii_lowercase())
        .collect();

    let find_col = |candidates: &[&str]| -> Option<usize> {
        candidates
            .iter()
            .find_map(|c| headers.iter().position(|h| h == c))
    };

    let user_col = find_col(&["instruction", "prompt", "question", "user", "query", "input"]);
    let input_col = if user_col != find_col(&["input"]) {
        find_col(&["input", "context"])
    } else {
        find_col(&["context"])
    };
    let asst_col = find_col(&["output", "completion", "response", "answer", "assistant"]);
    let sys_col = find_col(&["system"]);

    let (Some(u_idx), Some(a_idx)) = (user_col, asst_col) else {
        return Err(
            "CSV must include prompt/response columns (e.g. `prompt,response` or `instruction,output` or `question,answer`)."
                .to_string(),
        );
    };

    let mut out = Vec::new();
    let mut dropped = 0usize;
    for rec in reader.records() {
        let Ok(row) = rec else {
            dropped += 1;
            continue;
        };
        let u = row.get(u_idx).unwrap_or("").trim();
        let a = row.get(a_idx).unwrap_or("").trim();
        if u.is_empty() || a.is_empty() {
            dropped += 1;
            continue;
        }
        let user_content = match input_col.and_then(|i| row.get(i)).map(str::trim) {
            Some(ctx) if !ctx.is_empty() => format!("{u}\n\n{ctx}"),
            _ => u.to_string(),
        };
        let mut messages = Vec::new();
        let sys_opt = sys_col
            .and_then(|i| row.get(i))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(default_system);
        if let Some(sys) = sys_opt {
            messages.push(DatasetMessage {
                role: "system".to_string(),
                content: sys.to_string(),
            });
        }
        messages.push(DatasetMessage {
            role: "user".to_string(),
            content: user_content,
        });
        messages.push(DatasetMessage {
            role: "assistant".to_string(),
            content: a.to_string(),
        });
        out.push(ChatExample { messages });
    }

    Ok((out, dropped, "CSV (Q&A / Alpaca)".to_string()))
}

fn parse_text_dialogue(
    raw: &str,
    default_system: Option<&str>,
) -> Result<(Vec<ChatExample>, usize, String), String> {
    let mut out = Vec::new();
    let mut dropped = 0usize;

    // Support `User: ...` / `Assistant: ...` (or `Q: ...` / `A: ...`) blocks separated by blank lines or turns
    let mut current_user: Option<String> = None;
    let mut current_asst: Option<String> = None;
    let mut active_role: Option<&str> = None;

    let flush_pair = |u: &mut Option<String>,
                      a: &mut Option<String>,
                      out: &mut Vec<ChatExample>,
                      dropped: &mut usize| {
        match (u.take(), a.take()) {
            (Some(ut), Some(at)) if !ut.trim().is_empty() && !at.trim().is_empty() => {
                let mut messages = Vec::new();
                if let Some(sys) = default_system {
                    messages.push(DatasetMessage {
                        role: "system".to_string(),
                        content: sys.to_string(),
                    });
                }
                messages.push(DatasetMessage {
                    role: "user".to_string(),
                    content: ut.trim().to_string(),
                });
                messages.push(DatasetMessage {
                    role: "assistant".to_string(),
                    content: at.trim().to_string(),
                });
                out.push(ChatExample { messages });
            }
            (Some(_), _) | (_, Some(_)) => *dropped += 1,
            _ => {}
        }
    };

    for line in raw.lines() {
        let t = line.trim();
        if let Some(rest) = strip_prefix_ci(t, &["user:", "q:", "prompt:", "human:"]) {
            if current_user.is_some() && current_asst.is_some() {
                flush_pair(&mut current_user, &mut current_asst, &mut out, &mut dropped);
            }
            current_user = Some(rest.trim().to_string());
            active_role = Some("user");
        } else if let Some(rest) =
            strip_prefix_ci(t, &["assistant:", "a:", "response:", "bot:", "ai:"])
        {
            current_asst = Some(rest.trim().to_string());
            active_role = Some("assistant");
        } else if !t.is_empty() {
            match active_role {
                Some("user") => {
                    if let Some(u) = current_user.as_mut() {
                        u.push('\n');
                        u.push_str(t);
                    }
                }
                Some("assistant") => {
                    if let Some(a) = current_asst.as_mut() {
                        a.push('\n');
                        a.push_str(t);
                    }
                }
                _ => {}
            }
        }
    }
    flush_pair(&mut current_user, &mut current_asst, &mut out, &mut dropped);

    Ok((out, dropped, "Text Dialogue (User/Assistant)".to_string()))
}

fn strip_prefix_ci<'a>(line: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    let lower = line.to_ascii_lowercase();
    for p in prefixes {
        if lower.starts_with(p) {
            return Some(&line[p.len()..]);
        }
    }
    None
}

#[derive(Debug, Clone, Serialize)]
pub struct HfDatasetInfo {
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
    pub tags: Vec<String>,
}

pub fn search_hf_datasets(query: &str, limit: usize) -> Result<Vec<HfDatasetInfo>, String> {
    let client = reqwest::blocking::Client::builder()
        .user_agent("kiln/0.4.0")
        .connect_timeout(std::time::Duration::from_secs(12))
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let mut params = vec![
        ("sort", "downloads".to_string()),
        ("direction", "-1".to_string()),
        ("limit", limit.clamp(6, 30).to_string()),
    ];
    let q = query.trim();
    if !q.is_empty() {
        params.push(("search", q.to_string()));
    }

    #[derive(Deserialize)]
    struct RawDs {
        id: String,
        #[serde(default)]
        downloads: u64,
        #[serde(default)]
        likes: u64,
        #[serde(default)]
        tags: Vec<String>,
    }

    let raw: Vec<RawDs> = client
        .get("https://huggingface.co/api/datasets")
        .query(&params)
        .send()
        .map_err(|e| format!("HF datasets request failed: {e}"))?
        .error_for_status()
        .map_err(|e| format!("HF datasets HTTP error: {e}"))?
        .json()
        .map_err(|e| format!("Failed parsing HF datasets JSON: {e}"))?;

    Ok(raw
        .into_iter()
        .map(|d| HfDatasetInfo {
            id: d.id,
            downloads: d.downloads,
            likes: d.likes,
            tags: d.tags.into_iter().take(4).collect(),
        })
        .collect())
}

pub fn import_hf_dataset(
    repo_id: &str,
    local_name: &str,
    max_rows: usize,
    val_ratio: f64,
    default_system: Option<&str>,
    paths: &KilnPaths,
) -> Result<DatasetPreview, String> {
    let client = reqwest::blocking::Client::builder()
        .user_agent("kiln/0.4.0")
        .connect_timeout(std::time::Duration::from_secs(12))
        .timeout(std::time::Duration::from_secs(60))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    // Discover valid config + split dynamically from datasets-server
    let splits_resp: serde_json::Value = client
        .get("https://datasets-server.huggingface.co/splits")
        .query(&[("dataset", repo_id.trim())])
        .send()
        .map_err(|e| format!("Failed querying dataset splits: {e}"))?
        .error_for_status()
        .map_err(|e| format!("Dataset '{repo_id}' unavailable on datasets-server: {e}"))?
        .json()
        .map_err(|e| format!("Failed parsing dataset splits: {e}"))?;

    let first_split = splits_resp["splits"]
        .as_array()
        .and_then(|arr| {
            arr.iter()
                .find(|s| s["split"].as_str() == Some("train"))
                .or_else(|| arr.first())
        })
        .ok_or_else(|| format!("No downloadable splits exposed for '{repo_id}'."))?;

    let config = first_split["config"].as_str().unwrap_or("default");
    let split = first_split["split"].as_str().unwrap_or("train");

    let target_rows = max_rows.clamp(10, 500);
    let mut jsonl_lines = Vec::new();
    let mut offset = 0usize;
    while jsonl_lines.len() < target_rows {
        let batch = (target_rows - jsonl_lines.len()).min(100);
        let resp: serde_json::Value = client
            .get("https://datasets-server.huggingface.co/rows")
            .query(&[
                ("dataset", repo_id.trim()),
                ("config", config),
                ("split", split),
                ("offset", &offset.to_string()),
                ("length", &batch.to_string()),
            ])
            .send()
            .map_err(|e| format!("Failed downloading rows for '{repo_id}': {e}"))?
            .error_for_status()
            .map_err(|e| format!("Rows HTTP error for '{repo_id}': {e}"))?
            .json()
            .map_err(|e| format!("Failed parsing rows JSON: {e}"))?;

        let rows = resp["rows"].as_array().cloned().unwrap_or_default();
        if rows.is_empty() {
            break;
        }
        for item in &rows {
            if let Some(row_obj) = item.get("row") {
                if let Ok(line) = serde_json::to_string(row_obj) {
                    jsonl_lines.push(line);
                }
            }
        }
        offset += rows.len();
        if rows.len() < batch {
            break;
        }
    }

    if jsonl_lines.is_empty() {
        return Err(format!("No rows retrieved from '{repo_id}'."));
    }

    let combined = jsonl_lines.join("\n");
    import_dataset_from_text(
        &combined,
        &format!("{repo_id}.jsonl"),
        local_name,
        val_ratio,
        default_system,
        paths,
    )
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatTemplatePreview {
    pub template_family: String,
    pub rendered: String,
    pub warning: Option<String>,
    pub est_tokens: usize,
}

pub fn render_chat_template_preview(base_model: &str, messages: &[DatasetMessage]) -> ChatTemplatePreview {
    let low = base_model.to_ascii_lowercase();
    let (family, rendered) = if low.contains("llama-3") || low.contains("llama3") {
        let mut s = "<|begin_of_text|>".to_string();
        for m in messages {
            s.push_str(&format!("<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>", m.role, m.content));
        }
        ("Llama-3".to_string(), s)
    } else if low.contains("gemma") {
        let mut s = "<bos>".to_string();
        for m in messages {
            let role = if m.role == "assistant" { "model" } else { "user" };
            s.push_str(&format!("<start_of_turn>{}\n{}<end_of_turn>\n", role, m.content));
        }
        ("Gemma".to_string(), s)
    } else if low.contains("mistral") {
        let mut s = "<s>".to_string();
        for m in messages {
            if m.role == "assistant" {
                s.push_str(&format!("{}</s>", m.content));
            } else {
                s.push_str(&format!("[INST] {} [/INST]", m.content));
            }
        }
        ("Mistral".to_string(), s)
    } else {
        let mut s = String::new();
        for m in messages {
            s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content));
        }
        ("ChatML (Qwen / Phi / Yi)".to_string(), s)
    };

    let has_sys = messages.iter().any(|m| m.role == "system");
    let warning = if family == "Gemma" && has_sys {
        Some("Gemma templates fold system prompts into the first user turn.".into())
    } else {
        None
    };
    let est_tokens = (rendered.len() as f64 / 3.8).ceil() as usize;
    ChatTemplatePreview {
        template_family: family,
        rendered,
        warning,
        est_tokens,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_csv_and_deduplicates_with_split() {
        let csv_data = "prompt,response\nWhat is LoRA?,Low-Rank Adaptation.\nWhat is LoRA?,Low-Rank Adaptation.\nExplain Rust ownership,Memory safety without GC.\n,empty\nA,B\nC,D\nE,F\n";
        let (examples, dropped, fmt) = parse_raw_examples(csv_data, "csv", Some("Be concise.")).unwrap();
        assert_eq!(fmt, "CSV (Q&A / Alpaca)");
        assert_eq!(dropped, 1);
        assert_eq!(examples.len(), 6);
        assert_eq!(examples[0].messages[0].role, "system");
    }

    #[test]
    fn parses_dialogue_text() {
        let txt = "Q: Why use QLoRA?\nA: Fits 7B models into 8GB VRAM.\n\nUser: Say hi\nAssistant: Hi!";
        let (examples, dropped, _) = parse_raw_examples(txt, "txt", None).unwrap();
        assert_eq!(dropped, 0);
        assert_eq!(examples.len(), 2);
        assert_eq!(examples[1].messages[1].content, "Hi!");
    }

    #[test]
    fn previews_chat_template_families() {
        let msgs = vec![
            DatasetMessage { role: "system".into(), content: "Be helpful.".into() },
            DatasetMessage { role: "user".into(), content: "Hi".into() },
            DatasetMessage { role: "assistant".into(), content: "Hello!".into() },
        ];
        let qwen = render_chat_template_preview("Qwen/Qwen2.5-1.5B-Instruct", &msgs);
        assert!(qwen.rendered.contains("<|im_start|>assistant"));
        assert!(qwen.warning.is_none());

        let gemma = render_chat_template_preview("google/gemma-2-2b-it", &msgs);
        assert!(gemma.rendered.contains("<start_of_turn>model"));
        assert!(gemma.warning.is_some());
    }
}
