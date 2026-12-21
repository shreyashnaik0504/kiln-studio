use crate::catalog::{evaluate_hardware_fit, starter_catalog, FitStatus, TrainStatus};
use crate::hardware::HardwareProfile;
use crate::registry::{KilnPaths, LocalModelRecord};
use chrono::Utc;
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::blocking::Client;
use reqwest::header::RANGE;
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const KNOWN_QUANTS: &[&str] = &[
    "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "Q3_K_M", "Q3_K_L", "Q3_K_S",
    "Q2_K", "IQ4_XS", "IQ4_NL", "IQ3_M", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "BF16", "FP16", "F16",
];

const TRUSTED_HF_ORGS: &[&str] = &[
    "unsloth",
    "bartowski",
    "qwen",
    "ggml-org",
    "lmstudio-community",
    "maziyarpanahi",
    "mistralai",
    "google",
    "deepseek-ai",
    "huggingfacetb",
    "meta-llama",
    "microsoft",
    "mradermacher",
    "nousresearch",
    "nvidia",
    "ibm-granite",
];

const BLOCKED_PIPELINES: &[&str] = &[
    "text-to-speech",
    "automatic-speech-recognition",
    "text-to-audio",
    "audio-to-audio",
    "text-to-image",
    "image-to-image",
    "text-to-video",
    "feature-extraction",
    "sentence-similarity",
    "zero-shot-classification",
    "object-detection",
    "image-classification",
];

#[derive(Debug, Clone, Serialize)]
pub struct HfSearchResult {
    pub repo_id: String,
    pub downloads: u64,
    pub likes: u64,
    pub pipeline_tag: String,
    pub catalog_alias: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HfGgufFile {
    pub path: String,
    pub basename: String,
    pub size_bytes: u64,
    pub sha256: Option<String>,
    pub quant: String,
    pub is_split: bool,
    pub is_mmproj: bool,
    pub split_shards: usize,
    pub split_total_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PullOutcome {
    pub record: LocalModelRecord,
    pub resumed_from_bytes: u64,
    pub already_cached: bool,
    pub sha256_verified: bool,
}

#[derive(Debug, Clone)]
pub struct TransferProgress {
    pub stage: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub speed_bps: f64,
    pub eta_seconds: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HfBrowseOptions {
    pub query: String,
    pub sort: String,
    pub category: String,
    pub cursor: Option<String>,
    pub limit: usize,
    pub quality_only: bool,
    pub trusted_only: bool,
    pub fits_only: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct HfModelCard {
    pub repo_id: String,
    pub author: String,
    pub name: String,
    pub downloads: u64,
    pub likes: u64,
    pub last_modified: String,
    pub pipeline_tag: String,
    pub family: String,
    pub category: String,
    pub params_b: Option<f64>,
    pub active_params_b: Option<f64>,
    pub est_disk_gb: Option<f64>,
    pub est_vram_gb: Option<f64>,
    pub base_model: Option<String>,
    pub trusted_author: bool,
    pub catalog_alias: Option<String>,
    pub inference_fit: FitStatus,
    pub training_fit: TrainStatus,
    pub disk_ok: bool,
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HfBrowseResponse {
    pub items: Vec<HfModelCard>,
    pub next_cursor: Option<String>,
    pub source: String,
    pub cached: bool,
}

#[derive(Debug, Deserialize)]
struct ApiSearchItem {
    id: String,
    #[serde(default)]
    author: Option<String>,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
    #[serde(default)]
    pipeline_tag: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default, rename = "lastModified")]
    last_modified: Option<String>,
    #[serde(default)]
    gated: Option<serde_json::Value>,
    #[serde(default)]
    private: Option<bool>,
    #[serde(default)]
    safetensors: Option<ApiSafetensorsMeta>,
}

#[derive(Debug, Deserialize)]
struct ApiSafetensorsMeta {
    #[serde(default)]
    total: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ApiTreeEntry {
    #[serde(rename = "type")]
    entry_type: String,
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    lfs: Option<ApiLfsMeta>,
}

#[derive(Debug, Deserialize)]
struct ApiLfsMeta {
    oid: String,
    size: u64,
}

fn shared_client() -> Result<&'static Client, String> {
    static CLIENT: OnceLock<Client> = OnceLock::new();
    if let Some(c) = CLIENT.get() {
        return Ok(c);
    }
    let built = Client::builder()
        .user_agent("kiln/0.3.0 (Rust local LLM studio)")
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(60 * 30))
        .pool_max_idle_per_host(8)
        .build()
        .map_err(|e| format!("Failed to build HTTP client: {e}"))?;
    let _ = CLIENT.set(built);
    Ok(CLIENT.get().expect("client initialized"))
}

fn browse_cache() -> &'static Mutex<HashMap<String, (Instant, HfBrowseResponse)>> {
    static CACHE: OnceLock<Mutex<HashMap<String, (Instant, HfBrowseResponse)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn files_cache() -> &'static Mutex<HashMap<String, (Instant, Vec<HfGgufFile>)>> {
    static CACHE: OnceLock<Mutex<HashMap<String, (Instant, Vec<HfGgufFile>)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn infer_quant_from_filename(name: &str) -> String {
    let upper = name.to_ascii_uppercase();
    for q in KNOWN_QUANTS {
        if upper.contains(q) {
            return (*q).to_string();
        }
    }
    "UNKNOWN".to_string()
}

pub fn parse_split_shard(name: &str) -> Option<(String, usize, usize)> {
    let lower = name.to_ascii_lowercase();
    let idx = lower.find("-000")?;
    let rest = &lower[idx + 1..]; // "00001-of-00003.gguf"
    let (num_str, tail) = rest.split_once("-of-")?;
    let total_str = tail.strip_suffix(".gguf")?;
    let part = num_str.parse::<usize>().ok()?;
    let total = total_str.parse::<usize>().ok()?;
    if total > 1 && part >= 1 && part <= total {
        Some((name[..idx].to_string(), part, total))
    } else {
        None
    }
}

pub fn is_split_gguf(name: &str) -> bool {
    parse_split_shard(name).is_some() || name.to_ascii_lowercase().contains("-of-000")
}

pub fn is_mmproj_gguf(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("mmproj") && lower.ends_with(".gguf")
}

pub fn evaluate_file_fit(size_bytes: u64, hw: &HardwareProfile) -> FitStatus {
    let gb = size_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let est_needed = gb + 0.65;
    let (fit, _, _) = evaluate_hardware_fit(gb / 0.6, est_needed, est_needed * 1.4, gb, hw);
    fit
}

pub fn sanitize_local_filename(repo: &str, basename: &str) -> String {
    let safe_repo = repo.replace(['/', '\\', ':', ' '], "__");
    let safe_base = basename.replace(['/', '\\', ':', ' '], "_");
    format!("{safe_repo}__{safe_base}")
}

pub fn resolve_target(target: &str) -> Option<(String, Option<String>, Option<String>)> {
    let trimmed = target.trim();
    if let Some(m) = starter_catalog()
        .into_iter()
        .find(|m| m.id.eq_ignore_ascii_case(trimmed))
    {
        return Some((
            m.hf_repo_gguf.to_string(),
            Some(m.default_quant.to_string()),
            Some(m.id.to_string()),
        ));
    }

    if trimmed.contains('/') {
        return Some((trimmed.to_string(), None, None));
    }

    None
}

pub fn search_gguf_models(query: &str, limit: usize) -> Result<Vec<HfSearchResult>, String> {
    let client = shared_client()?;
    let q_clean = if query.to_ascii_lowercase().contains("gguf") {
        query.trim().to_string()
    } else {
        format!("{} gguf", query.trim())
    };

    let resp = client
        .get("https://huggingface.co/api/models")
        .query(&[
            ("search", q_clean.as_str()),
            ("sort", "downloads"),
            ("direction", "-1"),
            ("limit", &limit.clamp(1, 30).to_string()),
        ])
        .send()
        .map_err(|e| format!("Hugging Face search request failed: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!(
            "Hugging Face API returned HTTP {}",
            resp.status().as_u16()
        ));
    }

    let items: Vec<ApiSearchItem> = resp
        .json()
        .map_err(|e| format!("Failed to parse Hugging Face search response: {e}"))?;

    let catalog = starter_catalog();
    let results = items
        .into_iter()
        .map(|item| {
            let alias = catalog
                .iter()
                .find(|m| m.hf_repo_gguf.eq_ignore_ascii_case(&item.id))
                .map(|m| m.id.to_string());
            HfSearchResult {
                repo_id: item.id,
                downloads: item.downloads,
                likes: item.likes,
                pipeline_tag: item.pipeline_tag.unwrap_or_else(|| "text-generation".into()),
                catalog_alias: alias,
            }
        })
        .collect();

    Ok(results)
}

pub fn browse_hf_models(
    opts: &HfBrowseOptions,
    hw: &HardwareProfile,
) -> Result<HfBrowseResponse, String> {
    let limit = opts.limit.clamp(12, 80);
    let q_trim = opts.query.trim();
    let cat_lower = opts.category.trim().to_ascii_lowercase();
    let sort_key = opts.sort.trim().to_ascii_lowercase();
    let cursor_str = opts.cursor.as_deref().unwrap_or("");
    let cache_key = format!(
        "{q_trim}|{sort_key}|{cat_lower}|{cursor_str}|{limit}|{}|{}|{}|{}",
        opts.quality_only,
        opts.trusted_only,
        opts.fits_only,
        (hw.active_vram_gb() * 10.0).round() as i64
    );

    if let Ok(guard) = browse_cache().lock() {
        if let Some((ts, cached_resp)) = guard.get(&cache_key) {
            if ts.elapsed() < Duration::from_secs(180) {
                let mut cloned = cached_resp.clone();
                cloned.cached = true;
                return Ok(cloned);
            }
        }
    }

    let hf_sort = match sort_key.as_str() {
        "downloads" | "popular" => "downloads",
        "likes" | "top" => "likes",
        "recent" | "new" => "lastModified",
        _ => "likes7d",
    };

    // Query Hugging Face with higher raw limit so strict quality filtering leaves a rich full grid.
    let raw_limit = if opts.fits_only || opts.trusted_only || cat_lower == "potato" {
        (limit * 2).min(100)
    } else {
        (limit + 20).min(100)
    };

    let mut params: Vec<(&str, String)> = vec![
        ("filter", "gguf".to_string()),
        ("sort", hf_sort.to_string()),
        ("direction", "-1".to_string()),
        ("limit", raw_limit.to_string()),
        ("expand[]", "downloads".to_string()),
        ("expand[]", "likes".to_string()),
        ("expand[]", "tags".to_string()),
        ("expand[]", "pipeline_tag".to_string()),
        ("expand[]", "author".to_string()),
        ("expand[]", "lastModified".to_string()),
        ("expand[]", "gated".to_string()),
        ("expand[]", "safetensors".to_string()),
    ];

    let effective_search = if !q_trim.is_empty() {
        Some(q_trim.to_string())
    } else {
        match cat_lower.as_str() {
            "coding" => Some("coder".to_string()),
            "reasoning" => Some("reasoning".to_string()),
            "potato" => Some("1.5B".to_string()),
            _ => None,
        }
    };

    if let Some(s) = &effective_search {
        params.push(("search", s.clone()));
    }
    if cat_lower == "vision" {
        params.push(("pipeline_tag", "image-text-to-text".to_string()));
    }
    if let Some(c) = opts.cursor.as_deref().filter(|s| !s.is_empty()) {
        params.push(("cursor", c.to_string()));
    }

    let client = shared_client()?;
    let resp = client
        .get("https://huggingface.co/api/models")
        .query(&params)
        .send()
        .map_err(|e| format!("Hugging Face browse request failed: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!(
            "Hugging Face API returned HTTP {}",
            resp.status().as_u16()
        ));
    }

    let next_cursor = resp
        .headers()
        .get("link")
        .and_then(|v| v.to_str().ok())
        .and_then(extract_next_cursor);

    let raw_items: Vec<ApiSearchItem> = resp
        .json()
        .map_err(|e| format!("Failed to parse Hugging Face models JSON: {e}"))?;

    let catalog = starter_catalog();
    let is_search = !q_trim.is_empty();
    let mut cards = Vec::with_capacity(raw_items.len());

    for item in raw_items {
        if item.private.unwrap_or(false) {
            continue;
        }
        let is_gated = match &item.gated {
            Some(serde_json::Value::Bool(true)) => true,
            Some(serde_json::Value::String(s)) if !s.is_empty() && s != "false" => true,
            _ => false,
        };
        if opts.quality_only && is_gated {
            continue;
        }

        let pipeline = item
            .pipeline_tag
            .clone()
            .unwrap_or_else(|| "text-generation".to_string());
        let pipeline_lower = pipeline.to_ascii_lowercase();
        if opts.quality_only && BLOCKED_PIPELINES.iter().any(|p| p == &pipeline_lower) {
            continue;
        }

        let author = item
            .author
            .clone()
            .unwrap_or_else(|| item.id.split('/').next().unwrap_or("").to_string());
        let author_lower = author.to_ascii_lowercase();
        let trusted_author = TRUSTED_HF_ORGS.iter().any(|o| *o == author_lower);

        if opts.trusted_only && !trusted_author {
            continue;
        }

        if opts.quality_only && !is_search && item.downloads < 500 && item.likes < 15 && !trusted_author {
            continue;
        }

        let id_lower = item.id.to_ascii_lowercase();
        if opts.quality_only && !is_search {
            let looks_spam = (id_lower.contains("abliterated")
                || id_lower.contains("uncensored")
                || id_lower.contains("erp")
                || id_lower.contains("nsfw"))
                && !trusted_author
                && item.likes < 5000;
            if looks_spam {
                continue;
            }
        }

        let (mut params_b, active_params_b) = estimate_params_from_name(&item.id);
        if params_b.is_none() {
            if let Some(total) = item.safetensors.as_ref().and_then(|s| s.total) {
                if total > 10_000_000 {
                    params_b = Some(((total as f64 / 1e9) * 100.0).round() / 100.0);
                }
            }
        }

        let est_disk_gb = params_b.map(|p| ((p * 0.58) * 10.0).round() / 10.0);
        let est_vram_gb = params_b.map(|p| ((p * 0.65 + 0.45) * 10.0).round() / 10.0);

        let (inference_fit, training_fit, disk_ok) = if let Some(p_eval) = params_b {
            let qlora_est = (p_eval * 0.72 + 1.4).max(1.8);
            evaluate_hardware_fit(
                p_eval,
                est_vram_gb.unwrap_or(3.2),
                qlora_est,
                est_disk_gb.unwrap_or(2.8),
                hw,
            )
        } else {
            (FitStatus::CheckRepo, TrainStatus::NeedsCloudOrMoreVram, true)
        };

        if opts.fits_only && (matches!(inference_fit, FitStatus::TooLarge) || params_b.is_none()) {
            continue;
        }

        let base_model = item
            .tags
            .iter()
            .find_map(|t| {
                t.strip_prefix("base_model:quantized:")
                    .or_else(|| t.strip_prefix("base_model:"))
                    .filter(|b| !b.is_empty())
                    .map(|b| b.to_string())
            });

        let category = classify_hf_model(&item.id, &pipeline_lower, &item.tags, params_b);
        if !matches!(cat_lower.as_str(), "" | "all" | "trending" | "trusted") {
            let cat_match = match cat_lower.as_str() {
                "potato" => params_b.map_or(false, |p| p <= 4.5),
                "sweetspot" => params_b.map_or(false, |p| (4.0..=9.5).contains(&p)),
                "coding" => category == "Coding",
                "reasoning" => category == "Reasoning",
                "vision" => category == "Vision" || pipeline_lower == "image-text-to-text",
                "lora" => base_model.is_some() && !matches!(training_fit, TrainStatus::NeedsCloudOrMoreVram),
                _ => true,
            };
            if !cat_match {
                continue;
            }
        }

        let alias = catalog
            .iter()
            .find(|m| m.hf_repo_gguf.eq_ignore_ascii_case(&item.id))
            .map(|m| m.id.to_string());

        let name = item
            .id
            .split('/')
            .nth(1)
            .unwrap_or(&item.id)
            .trim_end_matches("-GGUF")
            .trim_end_matches("-gguf")
            .to_string();

        let family = infer_family(&item.id);
        let short_tags: Vec<String> = item
            .tags
            .iter()
            .filter(|t| {
                !t.starts_with("base_model:")
                    && !t.starts_with("region:")
                    && !t.starts_with("arxiv:")
                    && *t != "endpoints_compatible"
                    && *t != "gguf"
            })
            .take(5)
            .cloned()
            .collect();

        cards.push(HfModelCard {
            repo_id: item.id,
            author,
            name,
            downloads: item.downloads,
            likes: item.likes,
            last_modified: item.last_modified.unwrap_or_default(),
            pipeline_tag: pipeline,
            family,
            category,
            params_b,
            active_params_b,
            est_disk_gb,
            est_vram_gb,
            base_model,
            trusted_author,
            catalog_alias: alias,
            inference_fit,
            training_fit,
            disk_ok,
            tags: short_tags,
        });

        if cards.len() >= limit {
            break;
        }
    }

    let response = HfBrowseResponse {
        items: cards,
        next_cursor,
        source: "huggingface.co/api/models".to_string(),
        cached: false,
    };

    if let Ok(mut guard) = browse_cache().lock() {
        if guard.len() > 64 {
            guard.clear();
        }
        guard.insert(cache_key, (Instant::now(), response.clone()));
    }

    Ok(response)
}

fn extract_next_cursor(link_header: &str) -> Option<String> {
    for part in link_header.split(',') {
        if part.contains("rel=\"next\"") {
            let start = part.find('<')?;
            let end = part[start + 1..].find('>')? + start + 1;
            let url = &part[start + 1..end];
            if let Some(pos) = url.find("cursor=") {
                let rest = &url[pos + 7..];
                let cursor = rest.split('&').next().unwrap_or("");
                if !cursor.is_empty() {
                    return Some(cursor.to_string());
                }
            }
        }
    }
    None
}

fn infer_family(repo_id: &str) -> String {
    let low = repo_id.to_ascii_lowercase();
    if low.contains("qwen") {
        "Qwen".into()
    } else if low.contains("llama") {
        "Llama".into()
    } else if low.contains("gemma") {
        "Gemma".into()
    } else if low.contains("deepseek") {
        "DeepSeek".into()
    } else if low.contains("mistral") || low.contains("mixtral") || low.contains("ministral") {
        "Mistral".into()
    } else if low.contains("phi") {
        "Phi".into()
    } else if low.contains("smollm") {
        "SmolLM".into()
    } else if low.contains("glm") {
        "GLM".into()
    } else if low.contains("gpt-oss") {
        "GPT-OSS".into()
    } else {
        "Open LLM".into()
    }
}

fn classify_hf_model(
    repo_id: &str,
    pipeline_lower: &str,
    tags: &[String],
    params_b: Option<f64>,
) -> String {
    let low = repo_id.to_ascii_lowercase();
    if low.contains("coder") || low.contains("code") || low.contains("starcoder") || low.contains("devstral") {
        return "Coding".into();
    }
    if low.contains("-r1") || low.contains("reason") || low.contains("thinking") || low.contains("qwq") {
        return "Reasoning".into();
    }
    if pipeline_lower == "image-text-to-text"
        || low.contains("-vl-")
        || low.contains("-vl.")
        || low.contains("vision")
        || tags.iter().any(|t| t == "vision")
    {
        return "Vision".into();
    }
    if params_b.map_or(false, |p| p <= 4.0) {
        return "Compact".into();
    }
    "Chat".into()
}

pub fn estimate_params_from_name(repo_id: &str) -> (Option<f64>, Option<f64>) {
    let name = repo_id.split('/').last().unwrap_or(repo_id);
    let tokens: Vec<&str> = name
        .split(['-', '_', ' ', '/', '+'])
        .filter(|t| !t.is_empty())
        .collect();

    let mut total_b: Option<f64> = None;
    let mut active_b: Option<f64> = None;

    for tok in &tokens {
        let up = tok.to_ascii_uppercase();
        if let Some(rest) = up.strip_prefix('A').and_then(|r| r.strip_suffix('B')) {
            if let Ok(v) = rest.parse::<f64>() {
                if v > 0.05 && v <= 500.0 {
                    active_b = Some(v);
                    continue;
                }
            }
        }
        if let Some(num) = up.strip_suffix('B') {
            if let Ok(v) = num.parse::<f64>() {
                if v >= 0.1 && v <= 1000.0 {
                    total_b = Some(v);
                }
            }
        } else if let Some(num) = up.strip_suffix('M') {
            if let Ok(v) = num.parse::<f64>() {
                if (50.0..=999.0).contains(&v) {
                    total_b = Some((v / 1000.0 * 100.0).round() / 100.0);
                }
            }
        }
    }

    (total_b, active_b)
}

pub fn list_repo_gguf_files(repo: &str) -> Result<Vec<HfGgufFile>, String> {
    if let Ok(guard) = files_cache().lock() {
        if let Some((ts, cached)) = guard.get(repo) {
            if ts.elapsed() < Duration::from_secs(300) {
                return Ok(cached.clone());
            }
        }
    }

    let client = shared_client()?;
    let url = format!("https://huggingface.co/api/models/{repo}/tree/main?recursive=true");
    let resp = client
        .get(&url)
        .send()
        .map_err(|e| format!("Failed to query Hugging Face repo '{repo}': {e}"))?;

    if resp.status() == StatusCode::NOT_FOUND {
        return Err(format!(
            "Hugging Face repo '{repo}' not found (or has no 'main' branch)."
        ));
    }
    if !resp.status().is_success() {
        return Err(format!(
            "Hugging Face repo query returned HTTP {}",
            resp.status().as_u16()
        ));
    }

    let entries: Vec<ApiTreeEntry> = resp
        .json()
        .map_err(|e| format!("Failed to parse repo file tree for '{repo}': {e}"))?;

    let mut files: Vec<HfGgufFile> = entries
        .into_iter()
        .filter(|e| e.entry_type == "file" && e.path.to_ascii_lowercase().ends_with(".gguf"))
        .map(|e| {
            let basename = e
                .path
                .rsplit('/')
                .next()
                .unwrap_or(&e.path)
                .to_string();
            let size_bytes = e.lfs.as_ref().map(|l| l.size).unwrap_or(e.size);
            let sha256 = e.lfs.map(|l| l.oid);
            let quant = infer_quant_from_filename(&basename);
            let is_split = is_split_gguf(&basename);
            let is_mmproj = is_mmproj_gguf(&basename);
            HfGgufFile {
                path: e.path,
                basename,
                size_bytes,
                sha256,
                quant,
                is_split,
                is_mmproj,
                split_shards: 1,
                split_total_bytes: size_bytes,
            }
        })
        .collect();

    // Aggregate multi-part split shard totals onto each group's first shard
    let mut split_sums: HashMap<String, (usize, u64)> = HashMap::new();
    for f in &files {
        if let Some((prefix, _, total)) = parse_split_shard(&f.basename) {
            let entry = split_sums.entry(prefix).or_insert((total, 0));
            entry.1 = entry.1.saturating_add(f.size_bytes);
        }
    }
    for f in &mut files {
        if let Some((prefix, part, _)) = parse_split_shard(&f.basename) {
            if part == 1 {
                if let Some((shards, sum)) = split_sums.get(&prefix) {
                    f.split_shards = *shards;
                    f.split_total_bytes = *sum;
                }
            }
        }
    }

    files.sort_by_key(|f| f.split_total_bytes);
    if let Ok(mut guard) = files_cache().lock() {
        if guard.len() > 128 {
            guard.clear();
        }
        guard.insert(repo.to_string(), (Instant::now(), files.clone()));
    }
    Ok(files)
}

pub fn select_gguf_file<'a>(
    files: &'a [HfGgufFile],
    exact_file: Option<&str>,
    preferred_quant: Option<&str>,
) -> Result<&'a HfGgufFile, String> {
    if files.is_empty() {
        return Err("No .gguf files found in this Hugging Face repository.".to_string());
    }

    if let Some(target_file) = exact_file {
        let needle = target_file.trim();
        return files
            .iter()
            .find(|f| {
                f.path.eq_ignore_ascii_case(needle) || f.basename.eq_ignore_ascii_case(needle)
            })
            .ok_or_else(|| {
                format!(
                    "File '{}' not found in repo. Run `kiln files <target>` to inspect available files.",
                    needle
                )
            });
    }

    let non_mmproj: Vec<&HfGgufFile> = files.iter().filter(|f| !f.is_mmproj).collect();
    let working: Vec<&HfGgufFile> = if non_mmproj.is_empty() {
        files.iter().collect()
    } else {
        non_mmproj
    };

    let single_files: Vec<&HfGgufFile> = working
        .iter()
        .copied()
        .filter(|f| !f.is_split)
        .collect();
    let first_splits: Vec<&HfGgufFile> = working
        .iter()
        .copied()
        .filter(|f| parse_split_shard(&f.basename).map_or(false, |(_, p, _)| p == 1))
        .collect();
    let pool: Vec<&HfGgufFile> = if !single_files.is_empty() {
        single_files
    } else if !first_splits.is_empty() {
        first_splits
    } else {
        working
    };

    if let Some(q) = preferred_quant {
        let q_up = q.trim().to_ascii_uppercase();
        if let Some(found) = pool.iter().copied().find(|f| f.quant == q_up) {
            return Ok(found);
        }
        if let Some(found) = pool
            .iter()
            .copied()
            .find(|f| f.basename.to_ascii_uppercase().contains(&q_up))
        {
            return Ok(found);
        }
        return Err(format!(
            "No GGUF file matching quantization '{}' found. Run `kiln files <target>` to see options.",
            q
        ));
    }

    for fallback in ["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q8_0", "Q6_K"] {
        if let Some(found) = pool.iter().copied().find(|f| f.quant == fallback) {
            return Ok(found);
        }
    }

    Ok(pool[0])
}

pub fn pull_model(
    target: &str,
    quant_override: Option<&str>,
    file_override: Option<&str>,
    force: bool,
    paths: &KilnPaths,
    hw: &HardwareProfile,
    quiet_progress: bool,
) -> Result<PullOutcome, String> {
    pull_model_with_progress(
        target,
        quant_override,
        file_override,
        force,
        paths,
        hw,
        quiet_progress,
        |_| {},
    )
}

pub fn pull_model_with_progress<F>(
    target: &str,
    quant_override: Option<&str>,
    file_override: Option<&str>,
    force: bool,
    paths: &KilnPaths,
    hw: &HardwareProfile,
    quiet_progress: bool,
    on_progress: F,
) -> Result<PullOutcome, String>
where
    F: FnMut(TransferProgress),
{
    pull_model_with_controls(
        target,
        quant_override,
        file_override,
        force,
        false,
        paths,
        hw,
        quiet_progress,
        None,
        on_progress,
    )
}

pub fn pull_model_with_controls<F>(
    target: &str,
    quant_override: Option<&str>,
    file_override: Option<&str>,
    force: bool,
    include_mmproj: bool,
    paths: &KilnPaths,
    hw: &HardwareProfile,
    quiet_progress: bool,
    cancel: Option<&AtomicBool>,
    mut on_progress: F,
) -> Result<PullOutcome, String>
where
    F: FnMut(TransferProgress),
{
    let mut reg = paths.ensure_initialized()?;

    let (repo, catalog_quant, catalog_id) = match resolve_target(target) {
        Some(res) => res,
        None => {
            return Err(format!(
                "Unknown catalog ID '{}'. Use `kiln catalog` or pass a Hugging Face repo like `Qwen/Qwen2.5-1.5B-Instruct-GGUF` (or `kiln search {}`).",
                target, target
            ));
        }
    };

    on_progress(TransferProgress {
        stage: "Resolving repo files".to_string(),
        downloaded_bytes: 0,
        total_bytes: 0,
        speed_bps: 0.0,
        eta_seconds: None,
    });

    let files = list_repo_gguf_files(&repo)?;
    let chosen_quant = quant_override.or(catalog_quant.as_deref());
    let chosen = select_gguf_file(&files, file_override, chosen_quant)?.clone();

    // Collect either the single chosen file or all shards in its split group
    let mut shards: Vec<HfGgufFile> = if let Some((prefix, _, _)) = parse_split_shard(&chosen.basename) {
        let mut group: Vec<HfGgufFile> = files
            .iter()
            .filter(|f| parse_split_shard(&f.basename).map_or(false, |(p, _, _)| p == prefix))
            .cloned()
            .collect();
        group.sort_by_key(|f| parse_split_shard(&f.basename).map(|(_, p, _)| p).unwrap_or(0));
        if group.is_empty() { vec![chosen.clone()] } else { group }
    } else {
        vec![chosen.clone()]
    };

    let primary_shard = shards[0].clone();

    // Optionally include multimodal mmproj GGUF if present and requested
    let mmproj_file: Option<HfGgufFile> = if include_mmproj {
        files
            .iter()
            .filter(|f| f.is_mmproj)
            .min_by_key(|f| f.size_bytes)
            .cloned()
    } else {
        None
    };

    let model_id = if let Some(cid) = catalog_id {
        if let Some(q_ovr) = quant_override {
            let base_name = cid.split(':').next().unwrap_or(&cid);
            format!("{}:{}", base_name, q_ovr.to_ascii_lowercase())
        } else {
            cid
        }
    } else {
        let short_repo = repo.rsplit('/').next().unwrap_or(&repo);
        format!(
            "{}:{}",
            short_repo.to_ascii_lowercase().trim_end_matches("-gguf"),
            primary_shard.quant.to_ascii_lowercase()
        )
    };

    if let Some(mm) = &mmproj_file {
        shards.push(mm.clone());
    }

    let grand_total: u64 = shards.iter().map(|s| s.size_bytes).sum();
    let mut already_on_disk = 0u64;
    for s in &shards {
        let fp = paths.models_dir.join(sanitize_local_filename(&repo, &s.basename));
        let pp = paths.models_dir.join(format!("{}.part", sanitize_local_filename(&repo, &s.basename)));
        if fp.exists() {
            already_on_disk += fs::metadata(&fp).map(|m| m.len()).unwrap_or(0);
        } else if pp.exists() {
            already_on_disk += fs::metadata(&pp).map(|m| m.len()).unwrap_or(0);
        }
    }

    let remaining_bytes = grand_total.saturating_sub(already_on_disk);
    let needed_gb = (remaining_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) + 0.5;
    if hw.disk_free_gb < needed_gb {
        return Err(format!(
            "Insufficient disk space: need ~{:.2} GB free (plus 0.5 GB buffer), but only {:.2} GB available.",
            needed_gb, hw.disk_free_gb
        ));
    }

    let mut base_done = 0u64;
    let mut total_resumed = 0u64;
    let mut all_cached = true;
    let mut sha256_verified = true;

    for (idx, shard) in shards.iter().enumerate() {
        if cancel.map_or(false, |c| c.load(Ordering::Relaxed)) {
            return Err("Cancelled by user.".to_string());
        }

        let local_name = sanitize_local_filename(&repo, &shard.basename);
        let final_path = paths.models_dir.join(&local_name);
        let part_path = paths.models_dir.join(format!("{local_name}.part"));

        if !force && final_path.exists() {
            let existing_len = fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
            if existing_len == shard.size_bytes && shard.size_bytes > 0 {
                let sha_ok = match &shard.sha256 {
                    Some(expected) => compute_sha256(&final_path, quiet_progress)?.eq_ignore_ascii_case(expected),
                    None => true,
                };
                if sha_ok {
                    base_done += shard.size_bytes;
                    sha256_verified &= shard.sha256.is_some();
                    continue;
                }
            }
        }

        all_cached = false;
        if force {
            let _ = fs::remove_file(&final_path);
            let _ = fs::remove_file(&part_path);
        }

        let download_url = format!(
            "https://huggingface.co/{}/resolve/main/{}?download=true",
            repo, shard.path
        );

        let shard_tag = if shards.len() > 1 {
            format!("Shard {}/{}: {}", idx + 1, shards.len(), shard.basename)
        } else {
            shard.basename.clone()
        };

        let resumed_from = download_resumable(
            &download_url,
            &part_path,
            shard.size_bytes,
            &shard_tag,
            quiet_progress,
            cancel,
            base_done,
            grand_total,
            &mut on_progress,
        )?;
        total_resumed += resumed_from;

        if let Some(expected_sha) = &shard.sha256 {
            on_progress(TransferProgress {
                stage: format!("Verifying SHA-256 ({}/{})", idx + 1, shards.len()),
                downloaded_bytes: (base_done + shard.size_bytes).min(grand_total),
                total_bytes: grand_total,
                speed_bps: 0.0,
                eta_seconds: Some(1.0),
            });
            let actual_sha = compute_sha256(&part_path, quiet_progress)?;
            if !actual_sha.eq_ignore_ascii_case(expected_sha) {
                let _ = fs::remove_file(&part_path);
                return Err(format!(
                    "SHA-256 verification failed for '{}'! Expected {}, got {}. Partial file removed.",
                    shard.basename, expected_sha, actual_sha
                ));
            }
        } else {
            sha256_verified = false;
        }

        if final_path.exists() {
            fs::remove_file(&final_path)
                .map_err(|e| format!("Failed to replace existing model file: {e}"))?;
        }
        fs::rename(&part_path, &final_path)
            .map_err(|e| format!("Failed to finalize model file {}: {e}", final_path.display()))?;

        base_done += shard.size_bytes;
    }

    let primary_path = paths
        .models_dir
        .join(sanitize_local_filename(&repo, &primary_shard.basename));
    let mmproj_local_path = mmproj_file.as_ref().map(|m| {
        paths
            .models_dir
            .join(sanitize_local_filename(&repo, &m.basename))
            .display()
            .to_string()
    });
    let final_size = shards
        .iter()
        .filter(|s| !s.is_mmproj)
        .filter_map(|s| {
            fs::metadata(paths.models_dir.join(sanitize_local_filename(&repo, &s.basename)))
                .ok()
                .map(|m| m.len())
        })
        .sum::<u64>()
        .max(primary_shard.split_total_bytes);

    let record = LocalModelRecord {
        id: model_id,
        gguf_path: primary_path.display().to_string(),
        quant: primary_shard.quant.clone(),
        size_bytes: final_size,
        hf_repo: repo,
        filename: primary_shard.basename.clone(),
        sha256: primary_shard.sha256.clone(),
        mmproj_path: mmproj_local_path,
        pulled_at: Utc::now().to_rfc3339(),
    };
    reg.upsert_model(record.clone());
    paths.save_registry(&reg)?;

    Ok(PullOutcome {
        record,
        resumed_from_bytes: total_resumed,
        already_cached: all_cached,
        sha256_verified,
    })
}

fn download_resumable<F>(
    url: &str,
    part_path: &Path,
    expected_total: u64,
    label: &str,
    quiet: bool,
    cancel: Option<&AtomicBool>,
    base_done: u64,
    grand_total: u64,
    on_progress: &mut F,
) -> Result<u64, String>
where
    F: FnMut(TransferProgress),
{
    let client = shared_client()?;
    let existing_len = if part_path.exists() {
        fs::metadata(part_path).map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };

    if expected_total > 0 && existing_len == expected_total {
        on_progress(TransferProgress {
            stage: "Downloading".to_string(),
            downloaded_bytes: existing_len,
            total_bytes: expected_total,
            speed_bps: 0.0,
            eta_seconds: Some(0.0),
        });
        return Ok(existing_len);
    }

    let mut req = client.get(url);
    let mut resume_offset = 0u64;
    if existing_len > 0 && (expected_total == 0 || existing_len < expected_total) {
        req = req.header(RANGE, format!("bytes={existing_len}-"));
        resume_offset = existing_len;
    }

    let mut resp = req
        .send()
        .map_err(|e| format!("Download request failed for {url}: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!(
            "Download failed with HTTP {} for {}",
            resp.status().as_u16(),
            url
        ));
    }

    let is_partial = resp.status() == StatusCode::PARTIAL_CONTENT;
    let actual_resume = if is_partial { resume_offset } else { 0 };
    let total_bytes = if expected_total > 0 {
        expected_total
    } else {
        resp.content_length()
            .map(|c| c + actual_resume)
            .unwrap_or(0)
    };

    let file = if is_partial && actual_resume > 0 {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(part_path)
            .map_err(|e| format!("Failed to open partial file {}: {e}", part_path.display()))?
    } else {
        File::create(part_path)
            .map_err(|e| format!("Failed to create file {}: {e}", part_path.display()))?
    };

    let pb = if quiet {
        ProgressBar::hidden()
    } else {
        let bar = if total_bytes > 0 {
            ProgressBar::new(total_bytes)
        } else {
            ProgressBar::new_spinner()
        };
        bar.set_style(
            ProgressStyle::with_template(
                "{msg}\n[{elapsed_precise}] [{bar:36.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA {eta})",
            )
            .unwrap_or_else(|_| ProgressStyle::default_bar())
            .progress_chars("=> "),
        );
        let verb = if actual_resume > 0 { "Resuming" } else { "Downloading" };
        bar.set_message(format!("{verb} {label}"));
        bar.set_position(actual_resume);
        bar
    };

    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    let mut buf = vec![0u8; 256 * 1024];
    let mut current_bytes = actual_resume;
    let mut last_tick_bytes = current_bytes;
    let mut last_tick = Instant::now();
    let mut ewma_bps = 0.0f64;

    let effective_grand = grand_total.max(base_done + total_bytes);
    on_progress(TransferProgress {
        stage: if actual_resume > 0 { format!("Resuming {label}") } else { format!("Downloading {label}") },
        downloaded_bytes: base_done + current_bytes,
        total_bytes: effective_grand,
        speed_bps: 0.0,
        eta_seconds: None,
    });

    loop {
        if cancel.map_or(false, |c| c.load(Ordering::Relaxed)) {
            let _ = writer.flush();
            return Err("Cancelled by user.".to_string());
        }
        let n = resp
            .read(&mut buf)
            .map_err(|e| format!("Network read error while downloading: {e}"))?;
        if n == 0 {
            break;
        }
        writer
            .write_all(&buf[..n])
            .map_err(|e| format!("Disk write error: {e}"))?;
        current_bytes += n as u64;
        pb.inc(n as u64);

        let dt = last_tick.elapsed().as_secs_f64();
        if dt >= 0.25 {
            let delta = (current_bytes - last_tick_bytes) as f64;
            let inst_bps = delta / dt;
            ewma_bps = if ewma_bps <= 1.0 {
                inst_bps
            } else {
                ewma_bps * 0.65 + inst_bps * 0.35
            };
            let overall_done = base_done + current_bytes;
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
            last_tick_bytes = current_bytes;
        }
    }
    writer
        .flush()
        .map_err(|e| format!("Failed to flush downloaded file: {e}"))?;
    pb.finish_and_clear();
    on_progress(TransferProgress {
        stage: "Downloaded".to_string(),
        downloaded_bytes: base_done + current_bytes,
        total_bytes: effective_grand.max(base_done + current_bytes),
        speed_bps: ewma_bps,
        eta_seconds: Some(0.0),
    });

    Ok(actual_resume)
}

fn compute_sha256(path: &PathBuf, quiet: bool) -> Result<String, String> {
    let size = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let pb = if quiet {
        ProgressBar::hidden()
    } else {
        let bar = ProgressBar::new(size);
        bar.set_style(
            ProgressStyle::with_template("Verifying SHA-256 [{bar:28.green/dim}] {bytes}/{total_bytes}")
                .unwrap_or_else(|_| ProgressStyle::default_bar())
                .progress_chars("##-"),
        );
        bar
    };

    let file = File::open(path)
        .map_err(|e| format!("Failed to open {} for SHA-256 check: {e}", path.display()))?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];

    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("Failed reading file for SHA-256 check: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        pb.inc(n as u64);
    }
    pb.finish_and_clear();

    Ok(hex::encode(hasher.finalize()))
}

pub fn remove_local_model(model_id: &str, paths: &KilnPaths) -> Result<LocalModelRecord, String> {
    let mut reg = paths.load_registry()?;
    let removed = reg
        .remove_model(model_id)
        .ok_or_else(|| format!("Model '{}' not found in local registry. Check `kiln list`.", model_id))?;

    let gguf = Path::new(&removed.gguf_path);
    if gguf.exists() {
        fs::remove_file(gguf)
            .map_err(|e| format!("Failed to delete {}: {e}", gguf.display()))?;
    }
    // Clean up any sibling split GGUF shards if present
    if let Some((prefix, _, _)) = parse_split_shard(&removed.filename) {
        let safe_prefix = sanitize_local_filename(&removed.hf_repo, &prefix);
        if let Ok(entries) = fs::read_dir(&paths.models_dir) {
            for ent in entries.flatten() {
                if let Some(fname) = ent.file_name().to_str() {
                    if fname.starts_with(&safe_prefix) && fname.to_ascii_lowercase().ends_with(".gguf") {
                        let _ = fs::remove_file(ent.path());
                    }
                }
            }
        }
    }
    if let Some(mm) = &removed.mmproj_path {
        let mmp = Path::new(mm);
        if mmp.exists() {
            let _ = fs::remove_file(mmp);
        }
    }
    paths.save_registry(&reg)?;
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infers_quant_tags() {
        assert_eq!(infer_quant_from_filename("qwen2.5-3b-instruct-q4_k_m.gguf"), "Q4_K_M");
        assert_eq!(infer_quant_from_filename("SmolLM2-360M-Instruct-Q8_0.gguf"), "Q8_0");
        assert_eq!(infer_quant_from_filename("Llama-3.2-1B-IQ4_XS.gguf"), "IQ4_XS");
        assert_eq!(infer_quant_from_filename("mystery.gguf"), "UNKNOWN");
    }

    #[test]
    fn resolves_catalog_alias_and_hf_repo() {
        let (repo, q, alias) = resolve_target("qwen2.5:0.5b").unwrap();
        assert_eq!(repo, "Qwen/Qwen2.5-0.5B-Instruct-GGUF");
        assert_eq!(q.as_deref(), Some("Q8_0"));
        assert_eq!(alias.as_deref(), Some("qwen2.5:0.5b"));

        let (repo2, q2, alias2) = resolve_target("bartowski/Llama-3.2-1B-Instruct-GGUF").unwrap();
        assert_eq!(repo2, "bartowski/Llama-3.2-1B-Instruct-GGUF");
        assert!(q2.is_none());
        assert!(alias2.is_none());

        assert!(resolve_target("nonexistent_thing").is_none());
    }

    #[test]
    fn selects_preferred_quant_and_ignores_splits() {
        let files = vec![
            HfGgufFile {
                path: "m-Q2_K.gguf".into(),
                basename: "m-Q2_K.gguf".into(),
                size_bytes: 500,
                sha256: None,
                quant: "Q2_K".into(),
                is_split: false,
                is_mmproj: false,
                split_shards: 1,
                split_total_bytes: 500,
            },
            HfGgufFile {
                path: "m-Q4_K_M.gguf".into(),
                basename: "m-Q4_K_M.gguf".into(),
                size_bytes: 900,
                sha256: None,
                quant: "Q4_K_M".into(),
                is_split: false,
                is_mmproj: false,
                split_shards: 1,
                split_total_bytes: 900,
            },
            HfGgufFile {
                path: "m-Q8_0-00001-of-00002.gguf".into(),
                basename: "m-Q8_0-00001-of-00002.gguf".into(),
                size_bytes: 1200,
                sha256: None,
                quant: "Q8_0".into(),
                is_split: true,
                is_mmproj: false,
                split_shards: 2,
                split_total_bytes: 2400,
            },
        ];

        let picked = select_gguf_file(&files, None, None).unwrap();
        assert_eq!(picked.quant, "Q4_K_M");
        assert_eq!(parse_split_shard("m-Q8_0-00001-of-00002.gguf"), Some(("m-Q8_0".into(), 1, 2)));

        let exact = select_gguf_file(&files, Some("m-Q2_K.gguf"), None).unwrap();
        assert_eq!(exact.basename, "m-Q2_K.gguf");
    }

    #[test]
    fn parses_hf_param_sizes_and_cursors() {
        assert_eq!(estimate_params_from_name("unsloth/Qwen4-35B-A3B-GGUF"), (Some(35.0), Some(3.0)));
        assert_eq!(estimate_params_from_name("bartowski/SmolLM2-360M-Instruct-GGUF"), (Some(0.36), None));
        assert_eq!(estimate_params_from_name("Qwen/Qwen2.5-1.5B-Instruct-GGUF"), (Some(1.5), None));
        let hdr = "<https://huggingface.co/api/models?filter=gguf&cursor=abc123XYZ>; rel=\"next\"";
        assert_eq!(extract_next_cursor(hdr).as_deref(), Some("abc123XYZ"));
    }
}
