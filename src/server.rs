use crate::bench::{self, BenchOptions};
use crate::catalog::evaluate_catalog;
use crate::dataset;
use crate::db::{self, MessageRecord, ThreadRecord};
use crate::gguf_export;
use crate::hardware::{HardwareProfile, LiveHardwareProbe};
use crate::hf;
use crate::rag;
use crate::registry::{KilnPaths, LocalProfileRecord};
use crate::runner::{
    compare_base_vs_lora, default_ngl, quantize_local_model, resolve_local_model,
    resolve_lora_path, spawn_llama_server_compressed, ServerGuard,
};
use crate::runtime::{ensure_runtime_ready, install_runtime_with_controls, list_installed_runtimes, RuntimeBackend, RuntimeManifest};
use crate::trainer::{self, TrainEvent, TrainOptions};
use crate::voice;
use crate::workspace_agent::{
    self, WorkspaceExecReq,
};
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Json, Response};
use axum::routing::{delete, get, post};
use axum::Router;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Mutex as AsyncMutex;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};

const STUDIO_HTML: &str = include_str!("../ui/index.html");
const SPLASH_HTML: &str = include_str!("../ui/splash.html");
const TOKENS_CSS: &str = include_str!("../ui/tokens.css");
const BASE_CSS: &str = include_str!("../ui/base.css");
const SPLASH_JS: &str = include_str!("../ui/splash.js");
const APP_JS: &str = include_str!("../ui/app.js");
const GEIST_WOFF2: &[u8] = include_bytes!("../ui/fonts/Geist-Variable.woff2");
const GEIST_MONO_WOFF2: &[u8] = include_bytes!("../ui/fonts/GeistMono-Variable.woff2");

#[derive(Debug, Clone)]
pub struct ServeOptions {
    pub host: String,
    pub port: u16,
    pub ctx_size: u32,
    pub backend: String,
    pub open_browser: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ActiveEngineSummary {
    pub model_id: String,
    pub lora: Option<String>,
    pub backend: RuntimeBackend,
    pub port: u16,
}

struct ActiveEngine {
    model_id: String,
    lora: Option<String>,
    backend: RuntimeBackend,
    guard: ServerGuard,
}

#[derive(Debug, Clone, Serialize)]
struct JobStatus {
    id: String,
    kind: String,
    target: String,
    status: String,
    stage: String,
    message: String,
    downloaded_bytes: u64,
    total_bytes: u64,
    percent: f64,
    speed_bps: f64,
    eta_seconds: Option<f64>,
}

impl JobStatus {
    fn new(id: impl Into<String>, kind: impl Into<String>, target: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            kind: kind.into(),
            target: target.into(),
            status: "running".to_string(),
            stage: "Starting".to_string(),
            message: message.into(),
            downloaded_bytes: 0,
            total_bytes: 0,
            percent: 0.0,
            speed_bps: 0.0,
            eta_seconds: None,
        }
    }

    fn apply_transfer(&mut self, p: hf::TransferProgress) {
        self.stage = p.stage;
        self.downloaded_bytes = p.downloaded_bytes;
        self.total_bytes = p.total_bytes;
        self.speed_bps = p.speed_bps;
        self.eta_seconds = p.eta_seconds;
        self.percent = if p.total_bytes > 0 {
            ((p.downloaded_bytes as f64 / p.total_bytes as f64) * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };
    }
}

#[derive(Debug, Deserialize)]
struct LoadModelRequest {
    model: String,
    #[serde(default)]
    lora: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct LossPoint {
    step: u64,
    loss: f64,
    eval_loss: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct TrainJobStatus {
    id: String,
    adapter_name: String,
    base_model: String,
    dataset: String,
    preset: String,
    status: String,
    message: String,
    step: u64,
    total_steps: u64,
    latest_loss: Option<f64>,
    vram_mb: Option<u64>,
    eta_s: Option<f64>,
    loss_history: Vec<LossPoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct KilnSettings {
    #[serde(default = "default_auto")]
    pub compute_mode: String, // "auto", "cuda", "vulkan", "cpu"
    #[serde(default)]
    pub gpu_layers: Option<i32>, // None = Auto, Some(999) = GPU Only, Some(0) = CPU Only
    #[serde(default = "default_ctx_val")]
    pub ctx_size: u32,
    #[serde(default)]
    pub potato_mode: bool,
    #[serde(default = "default_vram_comp")]
    pub vram_compression: String, // "off", "balanced", "extreme"
}

fn default_vram_comp() -> String {
    "balanced".to_string()
}

impl KilnSettings {
    fn load(paths: &KilnPaths, fallback_ctx: u32, fallback_backend: &str) -> Self {
        let p = paths.root.join("settings.json");
        if let Ok(raw) = std::fs::read_to_string(&p) {
            if let Ok(mut parsed) = serde_json::from_str::<Self>(&raw) {
                parsed.compute_mode = normalize_compute_mode(&parsed.compute_mode);
                if parsed.ctx_size == 0 {
                    parsed.ctx_size = fallback_ctx.max(512);
                }
                return parsed;
            }
        }
        Self {
            compute_mode: normalize_compute_mode(fallback_backend),
            gpu_layers: None,
            ctx_size: fallback_ctx.max(512),
            potato_mode: false,
            vram_compression: default_vram_comp(),
        }
    }

    fn save(&self, paths: &KilnPaths) -> Result<(), String> {
        let p = paths.root.join("settings.json");
        let raw = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed serializing settings: {e}"))?;
        std::fs::write(&p, raw).map_err(|e| format!("Failed writing {}: {e}", p.display()))
    }
}

fn normalize_compute_mode(mode: &str) -> String {
    match mode.trim().to_ascii_lowercase().as_str() {
        "cuda" | "cuda12" | "dgpu" | "dgpu_only" => "cuda".to_string(),
        "cuda13" => "cuda13".to_string(),
        "vulkan" | "gpu" | "gpu_only" => "vulkan".to_string(),
        "cpu" | "cpu_only" | "eco" => "cpu".to_string(),
        _ => "auto".to_string(),
    }
}

struct AppState {
    api_token: String,
    paths: KilnPaths,
    db: Mutex<rusqlite::Connection>,
    settings: Mutex<KilnSettings>,
    base_hw: HardwareProfile,
    hw_probe: Mutex<LiveHardwareProbe>,
    http_client: reqwest::Client,
    engine: AsyncMutex<Option<ActiveEngine>>,
    last_engine_use: Mutex<std::time::Instant>,
    jobs: Mutex<HashMap<String, JobStatus>>,
    job_cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
    train_jobs: Mutex<HashMap<String, TrainJobStatus>>,
    workspace_dir: Mutex<Option<std::path::PathBuf>>,
}

impl AppState {
    fn sample_hw(&self) -> HardwareProfile {
        let mut probe = self.hw_probe.lock().unwrap();
        probe.sample(&self.base_hw, &self.paths.root)
    }

    fn current_settings(&self) -> KilnSettings {
        self.settings.lock().unwrap().clone()
    }

    fn new_cancel_token(&self, id: &str) -> Arc<AtomicBool> {
        let token = Arc::new(AtomicBool::new(false));
        let mut map = self.job_cancels.lock().unwrap();
        map.insert(id.to_string(), Arc::clone(&token));
        token
    }

    fn trigger_cancel(&self, id: &str) -> bool {
        let map = self.job_cancels.lock().unwrap();
        if let Some(tok) = map.get(id) {
            tok.store(true, Ordering::Relaxed);
            true
        } else {
            false
        }
    }
}

#[derive(Debug, Deserialize)]
struct BrowseQuery {
    #[serde(default)]
    q: String,
    #[serde(default = "default_browse_sort")]
    sort: String,
    #[serde(default = "default_browse_cat")]
    category: String,
    #[serde(default)]
    cursor: Option<String>,
    #[serde(default = "default_browse_limit")]
    limit: usize,
    #[serde(default = "default_true")]
    quality: bool,
    #[serde(default)]
    trusted_only: bool,
    #[serde(default)]
    fits_only: bool,
}

fn default_browse_sort() -> String {
    "trending".to_string()
}

fn default_browse_cat() -> String {
    "all".to_string()
}

fn default_browse_limit() -> usize {
    36
}

#[derive(Debug, Deserialize)]
struct SearchQuery {
    q: String,
    #[serde(default = "default_limit")]
    limit: usize,
}

fn default_limit() -> usize {
    10
}

#[derive(Debug, Deserialize)]
struct FilesQuery {
    #[serde(alias = "repo")]
    target: String,
}

#[derive(Debug, Deserialize)]
struct PullRequest {
    #[serde(alias = "repo")]
    target: String,
    #[serde(default)]
    quant: Option<String>,
    #[serde(default, alias = "filename")]
    file: Option<String>,
    #[serde(default)]
    force: bool,
    #[serde(default)]
    include_mmproj: bool,
}

#[derive(Debug, Deserialize)]
struct QuantizeRequest {
    source_id: String,
    quant: String,
}

#[derive(Debug, Deserialize)]
struct HfDatasetQuery {
    #[serde(default)]
    q: String,
    #[serde(default = "default_limit")]
    limit: usize,
}

#[derive(Debug, Deserialize)]
struct HfDatasetImportRequest {
    repo_id: String,
    local_name: String,
    #[serde(default = "default_hf_ds_rows")]
    max_rows: usize,
    #[serde(default = "default_val_ratio")]
    val_ratio: f64,
    #[serde(default)]
    default_system: Option<String>,
}

fn default_hf_ds_rows() -> usize {
    200
}

#[derive(Debug, Deserialize)]
struct RagExtractQuery {
    filename: String,
    #[serde(default)]
    query: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RuntimeInstallRequest {
    #[serde(default = "default_auto")]
    backend: String,
    #[serde(default)]
    force: bool,
}

#[derive(Debug, Deserialize)]
struct DatasetImportRequest {
    name: String,
    source_name: String,
    content: String,
    #[serde(default = "default_val_ratio")]
    val_ratio: f64,
    #[serde(default)]
    default_system: Option<String>,
}

fn default_val_ratio() -> f64 {
    0.1
}

#[derive(Debug, Deserialize)]
struct TrainerSetupRequest {
    #[serde(default)]
    cpu: bool,
}

#[derive(Debug, Deserialize)]
struct TrainStartRequest {
    base_model: String,
    dataset_name: String,
    adapter_name: String,
    #[serde(default = "default_preset")]
    preset: String,
    #[serde(default)]
    epochs: Option<f64>,
    #[serde(default)]
    rank: Option<u32>,
    #[serde(default)]
    lr: Option<f64>,
    #[serde(default)]
    max_seq_len: Option<u32>,
    #[serde(default)]
    allow_cpu: bool,
}

fn default_preset() -> String {
    "balanced".to_string()
}

#[derive(Debug, Deserialize)]
struct ExportRequest {
    #[serde(default = "default_export_quant")]
    quant: String,
    #[serde(default = "default_true")]
    register: bool,
}

fn default_export_quant() -> String {
    "Q4_K_M".to_string()
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct CompareRequest {
    base_model: String,
    lora_name: String,
    prompt: String,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default = "default_temp_val")]
    temperature: f32,
}

fn default_temp_val() -> f32 {
    0.7
}

#[derive(Debug, Deserialize)]
struct ProfileCreateRequest {
    name: String,
    base_model_id: String,
    #[serde(default)]
    lora_name: Option<String>,
    #[serde(default)]
    system_prompt: String,
    #[serde(default = "default_temp_val")]
    temperature: f32,
    #[serde(default = "default_ctx_val")]
    ctx_size: u32,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<i64>,
}

fn default_ctx_val() -> u32 {
    4096
}

#[derive(Debug, Deserialize)]
struct BenchRequest {
    #[serde(alias = "model")]
    model_id: String,
    #[serde(default)]
    lora: Option<String>,
    #[serde(default = "default_bench_runs")]
    runs: usize,
    #[serde(default = "default_bench_tokens")]
    max_tokens: u32,
}

fn default_bench_runs() -> usize {
    3
}

fn default_bench_tokens() -> u32 {
    128
}

pub struct BackgroundServerHandle {
    pub url: String,
    pub api_token: String,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl Drop for BackgroundServerHandle {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

fn default_auto() -> String {
    "auto".to_string()
}

pub fn parse_model_and_lora(model_field: &str, explicit_lora: Option<&str>) -> (String, Option<String>) {
    if let Some(lora) = explicit_lora.filter(|s| !s.trim().is_empty()) {
        return (model_field.trim().to_string(), Some(lora.trim().to_string()));
    }
    if let Some((base, lora)) = model_field.split_once('+') {
        if !lora.trim().is_empty() {
            return (base.trim().to_string(), Some(lora.trim().to_string()));
        }
    }
    (model_field.trim().to_string(), None)
}

fn generate_api_token() -> String {
    if let Ok(env_tok) = std::env::var("KILN_API_KEY") {
        let trimmed = env_tok.trim().to_string();
        if !trimmed.is_empty() {
            return trimmed;
        }
    }
    let mut bytes = [0u8; 24];
    rand::thread_rng().fill_bytes(&mut bytes);
    hex::encode(bytes)
}

pub fn is_allowed_host(host: &str) -> bool {
    let h = host.trim().to_ascii_lowercase();
    let bare = if let Some(rest) = h.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        h.split(':').next().unwrap_or("")
    };
    matches!(bare, "127.0.0.1" | "localhost" | "::1")
}

pub fn is_allowed_origin(origin: &str) -> bool {
    let o = origin.trim().to_ascii_lowercase();
    if o == "null" || o.is_empty() {
        return false;
    }
    let Some(rest) = o.strip_prefix("http://") else {
        return false;
    };
    let host_port = rest.split('/').next().unwrap_or("");
    is_allowed_host(host_port)
}

pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b.iter()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

pub fn verify_bearer_token(headers: &HeaderMap, query: Option<&str>, expected: &str) -> bool {
    if let Some(auth) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        if let Some(tok) = auth.strip_prefix("Bearer ").or_else(|| auth.strip_prefix("bearer ")) {
            if constant_time_eq(tok.trim().as_bytes(), expected.as_bytes()) {
                return true;
            }
        }
    }
    if let Some(key) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        if constant_time_eq(key.trim().as_bytes(), expected.as_bytes()) {
            return true;
        }
    }
    if let Some(q) = query {
        for pair in q.split('&') {
            if let Some(val) = pair.strip_prefix("token=") {
                if constant_time_eq(val.as_bytes(), expected.as_bytes()) {
                    return true;
                }
            }
        }
    }
    false
}

async fn security_guard(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    if let Some(host) = req.headers().get(header::HOST).and_then(|v| v.to_str().ok()) {
        if !is_allowed_host(host) {
            return err_response(StatusCode::FORBIDDEN, "Rejected non-local Host header.");
        }
    }
    if let Some(origin) = req.headers().get(header::ORIGIN).and_then(|v| v.to_str().ok()) {
        if !is_allowed_origin(origin) {
            return err_response(StatusCode::FORBIDDEN, "Cross-origin access denied.");
        }
    }
    if !verify_bearer_token(req.headers(), req.uri().query(), &state.api_token) {
        return err_response(StatusCode::UNAUTHORIZED, "Missing or invalid API bearer token.");
    }
    next.run(req).await
}

fn build_router(state: Arc<AppState>) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(|origin: &HeaderValue, _| {
            origin.to_str().map(is_allowed_origin).unwrap_or(false)
        }))
        .allow_methods(Any)
        .allow_headers(Any);

    let protected = Router::new()
        .route("/v1/models", get(openai_models))
        .route("/v1/chat/completions", post(openai_chat_completions))
        .route("/v1/completions", post(openai_completions))
        .route("/v1/embeddings", post(openai_embeddings))
        .route("/api/tags", get(ollama_tags))
        .route("/api/show", post(ollama_show))
        .route("/api/chat", post(ollama_chat))
        .route("/api/generate", post(ollama_generate))
        .route("/api/pull", post(api_models_pull))
        .route("/api/status", get(api_status))
        .route("/api/diagnostics", get(api_diagnostics))
        .route("/api/threads", get(api_threads_list).post(api_threads_save))
        .route("/api/threads/:id", delete(api_threads_delete))
        .route("/api/threads/:id/messages", get(api_threads_messages))
        .route("/api/threads/:id/branch", post(api_threads_branch))
        .route("/api/threads/:id/tree", get(api_threads_tree))
        .route("/api/threads/:id/autotitle", post(api_threads_autotitle))
        .route("/api/graph", get(api_graph_overview))
        .route("/api/graph/query", post(api_graph_query))
        .route("/api/graph/compact", post(api_graph_compact))
        .route("/api/workspace", get(api_workspace_get))
        .route("/api/workspace/select", post(api_workspace_select))
        .route("/api/workspace/pick", post(api_workspace_pick))
        .route("/api/workspace/clear", post(api_workspace_clear))
        .route("/api/workspace/exec", post(api_workspace_exec))
        .route("/api/settings", get(api_settings_get).post(api_settings_update))
        .route("/api/catalog", get(api_catalog))
        .route("/api/local", get(api_local))
        .route("/api/jobs", get(api_jobs))
        .route("/api/jobs/completed", delete(api_jobs_clear_completed))
        .route("/api/jobs/:id/cancel", post(api_jobs_cancel))
        .route("/api/hf/browse", get(api_hf_browse))
        .route("/api/hf/search", get(api_hf_search))
        .route("/api/hf/files", get(api_hf_files))
        .route("/api/hf/datasets", get(api_hf_datasets))
        .route("/api/models/pull", post(api_models_pull))
        .route("/api/models/quantize", post(api_models_quantize))
        .route("/api/models/load", post(api_models_load))
        .route("/api/models/unload", post(api_models_unload))
        .route("/api/models/:id", delete(api_models_delete))
        .route("/api/runtime/install", post(api_runtime_install))
        .route("/api/voice/status", get(api_voice_status))
        .route("/api/voice/setup", post(api_voice_setup))
        .route("/api/voice/transcribe", post(api_voice_transcribe))
        .route("/api/rag/extract", post(api_rag_extract))
        .route("/api/knowledge", get(api_knowledge_list))
        .route("/api/knowledge/folder", post(api_knowledge_folder))
        .route("/api/knowledge/files", post(api_knowledge_files))
        .route("/api/knowledge/:name", delete(api_knowledge_delete))
        .route("/api/knowledge/:name/query", post(api_knowledge_query))
        .route("/api/knowledge/:name/generate-qa", post(api_knowledge_generate_qa))
        .route("/api/datasets", get(api_datasets_list))
        .route("/api/datasets/import", post(api_datasets_import))
        .route("/api/datasets/import-hf", post(api_datasets_import_hf))
        .route("/api/datasets/preview-template", post(api_datasets_preview_template))
        .route("/api/datasets/:name", get(api_datasets_preview).delete(api_datasets_delete))
        .route("/api/trainer/status", get(api_trainer_status))
        .route("/api/trainer/doctor", get(api_trainer_doctor))
        .route("/api/trainer/setup", post(api_trainer_setup))
        .route("/api/train/start", post(api_train_start))
        .route("/api/train/:id/stop", post(api_train_stop))
        .route("/api/train/jobs", get(api_train_jobs))
        .route("/api/adapters/:name", delete(api_adapters_delete))
        .route("/api/adapters/:name/to-gguf", post(api_adapters_to_gguf))
        .route("/api/adapters/:name/export", post(api_adapters_export))
        .route("/api/compare", post(api_compare))
        .route("/api/profiles", get(api_profiles_list).post(api_profiles_create))
        .route("/api/profiles/:name", delete(api_profiles_delete))
        .route("/api/bench", get(api_bench_list).post(api_bench_run))
        .route_layer(middleware::from_fn_with_state(Arc::clone(&state), security_guard));

    Router::new()
        .route("/", get(serve_ui))
        .route("/splash", get(serve_splash))
        .route("/ui/tokens.css", get(serve_tokens_css))
        .route("/ui/base.css", get(serve_base_css))
        .route("/ui/splash.js", get(serve_splash_js))
        .route("/ui/app.js", get(serve_app_js))
        .route("/assets/fonts/Geist-Variable.woff2", get(serve_geist))
        .route("/assets/fonts/GeistMono-Variable.woff2", get(serve_geist_mono))
        .route("/health", get(health))
        .merge(protected)
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(cors)
        .with_state(state)
}

pub fn spawn_background_server(
    preferred_port: u16,
    ctx_size: u32,
    backend: String,
    paths: KilnPaths,
) -> Result<BackgroundServerHandle, String> {
    paths.ensure_initialized()?;
    let api_token = generate_api_token();
    let tok_ret = api_token.clone();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(String, tokio::sync::oneshot::Sender<()>), String>>();

    let join = std::thread::spawn(move || {
        let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
            Ok(r) => r,
            Err(e) => {
                let _ = ready_tx.send(Err(format!("Failed creating Tokio runtime: {e}")));
                return;
            }
        };

        rt.block_on(async move {
            let http_client = match reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(10))
                .timeout(Duration::from_secs(60 * 15))
                .build()
            {
                Ok(c) => c,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("HTTP client error: {e}")));
                    return;
                }
            };

            let base_hw = HardwareProfile::detect(&paths.root);
            let hw_probe = Mutex::new(LiveHardwareProbe::new(&base_hw, &paths.root));
            let settings = Mutex::new(KilnSettings::load(&paths, ctx_size, &backend));
            let conn = match db::open_and_migrate(&paths) {
                Ok(c) => {
                    let _ = db::prune_empty_threads(&c);
                    c
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            let state = Arc::new(AppState {
                api_token,
                paths,
                db: Mutex::new(conn),
                settings,
                base_hw,
                hw_probe,
                http_client,
                engine: AsyncMutex::new(None),
                last_engine_use: Mutex::new(std::time::Instant::now()),
                jobs: Mutex::new(HashMap::new()),
                job_cancels: Mutex::new(HashMap::new()),
                train_jobs: Mutex::new(HashMap::new()),
                workspace_dir: Mutex::new(None),
            });
            spawn_idle_ttl_watcher(Arc::clone(&state));

            // Try preferred port first; fall back to ephemeral port if already in use
            let listener = match tokio::net::TcpListener::bind(format!("127.0.0.1:{preferred_port}")).await {
                Ok(l) => l,
                Err(_) => match tokio::net::TcpListener::bind("127.0.0.1:0").await {
                    Ok(l) => l,
                    Err(e) => {
                        let _ = ready_tx.send(Err(format!("Failed binding localhost port: {e}")));
                        return;
                    }
                },
            };

            let local_addr = match listener.local_addr() {
                Ok(a) => a,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("Failed reading bound address: {e}")));
                    return;
                }
            };

            let url = format!("http://{local_addr}");
            let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
            let _ = ready_tx.send(Ok((url, shutdown_tx)));

            let shutdown_state = Arc::clone(&state);
            let app = build_router(state);
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = shutdown_rx.await;
                    let mut guard = shutdown_state.engine.lock().await;
                    *guard = None;
                })
                .await;
        });
    });

    match ready_rx
        .recv()
        .map_err(|e| format!("Server startup channel closed: {e}"))?
    {
        Ok((url, shutdown_tx)) => Ok(BackgroundServerHandle {
            url,
            api_token: tok_ret,
            shutdown_tx: Some(shutdown_tx),
            join: Some(join),
        }),
        Err(e) => {
            let _ = join.join();
            Err(e)
        }
    }
}

pub fn run_server(opts: ServeOptions, paths: KilnPaths) -> Result<(), String> {
    paths.ensure_initialized()?;

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Failed creating Tokio runtime: {e}"))?;

    rt.block_on(async move {
        let http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(60 * 15))
            .build()
            .map_err(|e| format!("Failed building async HTTP client: {e}"))?;

        let base_hw = HardwareProfile::detect(&paths.root);
        let hw_probe = Mutex::new(LiveHardwareProbe::new(&base_hw, &paths.root));
        let settings = Mutex::new(KilnSettings::load(&paths, opts.ctx_size, &opts.backend));
        let conn = db::open_and_migrate(&paths)?;
        let _ = db::prune_empty_threads(&conn);
        let api_token = generate_api_token();
        let state = Arc::new(AppState {
            api_token: api_token.clone(),
            paths,
            db: Mutex::new(conn),
            settings,
            base_hw,
            hw_probe,
            http_client,
            engine: AsyncMutex::new(None),
            last_engine_use: Mutex::new(std::time::Instant::now()),
            jobs: Mutex::new(HashMap::new()),
            job_cancels: Mutex::new(HashMap::new()),
            train_jobs: Mutex::new(HashMap::new()),
            workspace_dir: Mutex::new(None),
        });

        let app = build_router(Arc::clone(&state));

        let addr: SocketAddr = format!("{}:{}", opts.host, opts.port)
            .parse()
            .map_err(|e| format!("Invalid bind address {}:{}: {e}", opts.host, opts.port))?;

        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .map_err(|e| format!("Failed binding {addr}: {e}"))?;

        let url = format!("http://{addr}");
        println!("\nkiln Studio & OpenAI API listening on {url}");
        println!("  Web Studio: {url}/");
        println!("  OpenAI API: {url}/v1/chat/completions");
        println!("  API Token:  {api_token}");
        println!("  Press Ctrl+C to shut down cleanly.\n");

        if opts.open_browser {
            open_browser_url(&url);
        }

        let shutdown_state = Arc::clone(&state);
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = tokio::signal::ctrl_c().await;
                let mut guard = shutdown_state.engine.lock().await;
                *guard = None;
                println!("\nkiln server stopped cleanly.");
            })
            .await
            .map_err(|e| format!("Server error: {e}"))?;

        // Ensure llama-server is dropped on exit
        *state.last_engine_use.lock().unwrap() = std::time::Instant::now();
    let mut guard = state.engine.lock().await;
        *guard = None;
        Ok(())
    })
}

#[cfg(target_os = "windows")]
fn open_browser_url(url: &str) {
    let _ = std::process::Command::new("cmd")
        .args(["/C", "start", "", url])
        .spawn();
}

#[cfg(not(target_os = "windows"))]
fn open_browser_url(_url: &str) {}

fn err_response(status: StatusCode, msg: impl Into<String>) -> Response {
    let body = serde_json::json!({ "error": msg.into() });
    (status, Json(body)).into_response()
}

async fn serve_ui(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Html<String> {
    let sec_site = headers
        .get("sec-fetch-site")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("none");
    let allow_inject = matches!(sec_site, "none" | "same-origin");
    if allow_inject {
        let inject = format!(
            "<script>window.__KILN_TOKEN__ = {};</script></head>",
            serde_json::to_string(&state.api_token).unwrap_or_else(|_| "\"\"".to_string())
        );
        Html(STUDIO_HTML.replacen("</head>", &inject, 1))
    } else {
        Html(STUDIO_HTML.to_string())
    }
}

async fn serve_splash() -> Html<&'static str> {
    Html(SPLASH_HTML)
}

async fn serve_tokens_css() -> Response {
    ([(header::CONTENT_TYPE, "text/css; charset=utf-8")], TOKENS_CSS).into_response()
}

async fn serve_base_css() -> Response {
    ([(header::CONTENT_TYPE, "text/css; charset=utf-8")], BASE_CSS).into_response()
}

async fn serve_splash_js() -> Response {
    ([(header::CONTENT_TYPE, "application/javascript; charset=utf-8")], SPLASH_JS).into_response()
}

async fn serve_app_js() -> Response {
    ([(header::CONTENT_TYPE, "application/javascript; charset=utf-8")], APP_JS).into_response()
}

async fn serve_geist() -> Response {
    (
        [
            (header::CONTENT_TYPE, "font/woff2"),
            (header::CACHE_CONTROL, "public, max-age=31536000, immutable"),
        ],
        GEIST_WOFF2,
    )
        .into_response()
}

async fn serve_geist_mono() -> Response {
    (
        [
            (header::CONTENT_TYPE, "font/woff2"),
            (header::CACHE_CONTROL, "public, max-age=31536000, immutable"),
        ],
        GEIST_MONO_WOFF2,
    )
        .into_response()
}

fn spawn_idle_ttl_watcher(state: Arc<AppState>) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(60));
        loop {
            interval.tick().await;
            let eco = state.current_settings().potato_mode;
            let ttl_secs = if eco { 180 } else { 300 };
            let elapsed = state.last_engine_use.lock().unwrap().elapsed();
            if elapsed >= Duration::from_secs(ttl_secs) {
                *state.last_engine_use.lock().unwrap() = std::time::Instant::now();
                let mut guard = state.engine.lock().await;
                if guard.is_some() {
                    *guard = None;
                }
            }
        }
    });
}

async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ok", "service": "kiln" }))
}

async fn api_status(State(state): State<Arc<AppState>>) -> Response {
    let st = Arc::clone(&state);
    let hw_res = tokio::task::spawn_blocking(move || {
        let hw = st.sample_hw();
        let runtimes = list_installed_runtimes(&st.paths);
        (hw, runtimes)
    })
    .await;

    let (hw, runtimes): (HardwareProfile, Vec<RuntimeManifest>) = match hw_res {
        Ok(v) => v,
        Err(e) => return err_response(StatusCode::INTERNAL_SERVER_ERROR, format!("Task error: {e}")),
    };

    let active_engine = {
        *state.last_engine_use.lock().unwrap() = std::time::Instant::now();
    let mut guard = state.engine.lock().await;
        if let Some(eng) = guard.as_mut() {
            if eng.guard.is_alive() {
                Some(ActiveEngineSummary {
                    model_id: eng.model_id.clone(),
                    lora: eng.lora.clone(),
                    backend: eng.backend,
                    port: eng.guard.port(),
                })
            } else {
                *guard = None;
                None
            }
        } else {
            None
        }
    };

    let settings = state.current_settings();
    let whisper = voice::inspect_whisper(&state.paths);
    Json(serde_json::json!({
        "hardware": hw,
        "runtimes": runtimes,
        "active_engine": active_engine,
        "settings": settings,
        "whisper": whisper,
        "paths": state.paths,
    }))
    .into_response()
}

async fn api_settings_get(State(state): State<Arc<AppState>>) -> Response {
    Json(state.current_settings()).into_response()
}

async fn api_settings_update(
    State(state): State<Arc<AppState>>,
    Json(req): Json<KilnSettings>,
) -> Response {
    let next = KilnSettings {
        compute_mode: normalize_compute_mode(&req.compute_mode),
        gpu_layers: req.gpu_layers,
        ctx_size: req.ctx_size.clamp(512, 32768),
        potato_mode: req.potato_mode,
        vram_compression: match req.vram_compression.trim().to_ascii_lowercase().as_str() {
            "off" | "extreme" | "balanced" | "airstream" => req.vram_compression.trim().to_ascii_lowercase(),
            _ => "balanced".to_string(),
        },
    };

    let changed = {
        let mut guard = state.settings.lock().unwrap();
        let diff = *guard != next;
        *guard = next.clone();
        diff
    };

    if let Err(e) = next.save(&state.paths) {
        return err_response(StatusCode::INTERNAL_SERVER_ERROR, e);
    }

    if changed {
        let mut eng = state.engine.lock().await;
        *eng = None;
    }

    Json(next).into_response()
}

async fn api_catalog(State(state): State<Arc<AppState>>) -> Response {
    Json(evaluate_catalog(&state.base_hw)).into_response()
}

async fn api_local(State(state): State<Arc<AppState>>) -> Response {
    match state.paths.load_registry() {
        Ok(reg) => Json(reg).into_response(),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn api_jobs(State(state): State<Arc<AppState>>) -> Response {
    let jobs = state.jobs.lock().unwrap();
    let list: Vec<JobStatus> = jobs.values().cloned().collect();
    Json(list).into_response()
}

async fn api_jobs_cancel(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let cancelled = state.trigger_cancel(&id);
    if cancelled {
        let mut jobs = state.jobs.lock().unwrap();
        if let Some(j) = jobs.get_mut(&id) {
            j.stage = "Cancelling".into();
        }
    }
    Json(serde_json::json!({ "cancelled": cancelled })).into_response()
}

async fn api_jobs_clear_completed(State(state): State<Arc<AppState>>) -> Response {
    let mut jobs = state.jobs.lock().unwrap();
    let before = jobs.len();
    jobs.retain(|_, j| j.status == "running");
    Json(serde_json::json!({ "cleared": before.saturating_sub(jobs.len()) })).into_response()
}

async fn api_hf_browse(
    State(state): State<Arc<AppState>>,
    Query(q): Query<BrowseQuery>,
) -> Response {
    let hw = state.sample_hw();
    let opts = hf::HfBrowseOptions {
        query: q.q,
        sort: q.sort,
        category: q.category,
        cursor: q.cursor,
        limit: q.limit,
        quality_only: q.quality,
        trusted_only: q.trusted_only,
        fits_only: q.fits_only,
    };
    let res = tokio::task::spawn_blocking(move || hf::browse_hf_models(&opts, &hw)).await;
    match res {
        Ok(Ok(items)) => Json(items).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_GATEWAY, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_hf_search(Query(q): Query<SearchQuery>) -> Response {
    let query = q.q;
    let limit = q.limit;
    let res = tokio::task::spawn_blocking(move || hf::search_gguf_models(&query, limit)).await;
    match res {
        Ok(Ok(items)) => Json(items).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_GATEWAY, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_hf_files(
    State(state): State<Arc<AppState>>,
    Query(q): Query<FilesQuery>,
) -> Response {
    let target = q.target;
    let hw = state.sample_hw();
    let res = tokio::task::spawn_blocking(move || {
        let (repo, _, _) = hf::resolve_target(&target).ok_or_else(|| {
            format!("Unknown target '{target}'. Pass a catalog ID or owner/repo-GGUF.")
        })?;
        let files = hf::list_repo_gguf_files(&repo)?;
        let enriched: Vec<serde_json::Value> = files
            .into_iter()
            .map(|f| {
                let fit = hf::evaluate_file_fit(f.split_total_bytes, &hw);
                serde_json::json!({
                    "path": f.path,
                    "basename": f.basename,
                    "size_bytes": f.size_bytes,
                    "split_total_bytes": f.split_total_bytes,
                    "split_shards": f.split_shards,
                    "is_split": f.is_split,
                    "is_mmproj": f.is_mmproj,
                    "quant": f.quant,
                    "fit": fit,
                })
            })
            .collect();
        Ok::<_, String>(enriched)
    })
    .await;
    match res {
        Ok(Ok(files)) => Json(files).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_hf_datasets(Query(q): Query<HfDatasetQuery>) -> Response {
    let query = q.q;
    let limit = q.limit;
    let res = tokio::task::spawn_blocking(move || dataset::search_hf_datasets(&query, limit)).await;
    match res {
        Ok(Ok(items)) => Json(items).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_GATEWAY, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_models_pull(
    State(state): State<Arc<AppState>>,
    Json(req): Json<PullRequest>,
) -> Response {
    let job_id = format!("pull:{}", req.target);
    let cancel_tok = state.new_cancel_token(&job_id);
    {
        let mut jobs = state.jobs.lock().unwrap();
        jobs.insert(
            job_id.clone(),
            JobStatus::new(
                job_id.clone(),
                "Model Pull",
                req.target.clone(),
                "Resolving repo & downloading GGUF...",
            ),
        );
    }

    let st = Arc::clone(&state);
    let jid = job_id.clone();
    tokio::spawn(async move {
        let paths = st.paths.clone();
        let target = req.target.clone();
        let quant = req.quant.clone();
        let file = req.file.clone();
        let force = req.force;
        let include_mmproj = req.include_mmproj;

        let hw = st.sample_hw();
        let st_cb = Arc::clone(&st);
        let jid_cb = jid.clone();
        let tok_cb = Arc::clone(&cancel_tok);
        let res = tokio::task::spawn_blocking(move || {
            hf::pull_model_with_controls(
                &target,
                quant.as_deref(),
                file.as_deref(),
                force,
                include_mmproj,
                &paths,
                &hw,
                true,
                Some(tok_cb.as_ref()),
                |p| {
                    let mut jobs = st_cb.jobs.lock().unwrap();
                    if let Some(job) = jobs.get_mut(&jid_cb) {
                        job.apply_transfer(p);
                    }
                },
            )
        })
        .await;

        let mut jobs = st.jobs.lock().unwrap();
        if let Some(job) = jobs.get_mut(&jid) {
            match res {
                Ok(Ok(out)) => {
                    job.status = "completed".to_string();
                    job.stage = "Completed".to_string();
                    job.percent = 100.0;
                    job.speed_bps = 0.0;
                    job.eta_seconds = Some(0.0);
                    if job.total_bytes == 0 {
                        job.total_bytes = out.record.size_bytes;
                    }
                    job.downloaded_bytes = out.record.size_bytes;
                    job.message = format!(
                        "Ready: {} ({}){}",
                        out.record.id,
                        out.record.quant,
                        if out.sha256_verified { " · SHA-256 verified" } else { "" }
                    );
                }
                Ok(Err(e)) => {
                    job.status = if e.contains("Cancelled") { "cancelled" } else { "failed" }.to_string();
                    job.stage = if e.contains("Cancelled") { "Cancelled" } else { "Failed" }.to_string();
                    job.speed_bps = 0.0;
                    job.eta_seconds = None;
                    job.message = e;
                }
                Err(e) => {
                    job.status = "failed".to_string();
                    job.stage = "Failed".to_string();
                    job.speed_bps = 0.0;
                    job.eta_seconds = None;
                    job.message = e.to_string();
                }
            }
        }
    });

    Json(serde_json::json!({ "started": true, "job_id": job_id })).into_response()
}

async fn api_models_quantize(
    State(state): State<Arc<AppState>>,
    Json(req): Json<QuantizeRequest>,
) -> Response {
    let job_id = format!("quantize:{}:{}", req.source_id, req.quant);
    {
        let mut jobs = state.jobs.lock().unwrap();
        jobs.insert(
            job_id.clone(),
            JobStatus::new(
                job_id.clone(),
                "Model Quantize",
                format!("{} -> {}", req.source_id, req.quant),
                "Running llama-quantize locally...",
            ),
        );
    }

    let st = Arc::clone(&state);
    let jid = job_id.clone();
    tokio::spawn(async move {
        let paths = st.paths.clone();
        let hw = st.sample_hw();
        let src = req.source_id.clone();
        let q = req.quant.clone();
        let res = tokio::task::spawn_blocking(move || quantize_local_model(&src, &q, &paths, &hw)).await;

        let mut jobs = st.jobs.lock().unwrap();
        if let Some(job) = jobs.get_mut(&jid) {
            match res {
                Ok(Ok(rec)) => {
                    job.status = "completed".into();
                    job.stage = "Completed".into();
                    job.percent = 100.0;
                    job.message = format!("Created {} ({} MB)", rec.id, rec.size_bytes / (1024 * 1024));
                }
                Ok(Err(e)) => {
                    job.status = "failed".into();
                    job.stage = "Failed".into();
                    job.message = e;
                }
                Err(e) => {
                    job.status = "failed".into();
                    job.stage = "Failed".into();
                    job.message = e.to_string();
                }
            }
        }
    });

    Json(serde_json::json!({ "started": true, "job_id": job_id })).into_response()
}

async fn api_models_load(
    State(state): State<Arc<AppState>>,
    Json(req): Json<LoadModelRequest>,
) -> Response {
    match ensure_engine_for(&state, &req.model, req.lora.as_deref()).await {
        Ok(port) => {
            let backend = {
                let guard = state.engine.lock().await;
                guard.as_ref().map(|e| e.backend)
            };
            Json(serde_json::json!({ "loaded": true, "port": port, "backend": backend })).into_response()
        }
        Err(e) => err_response(StatusCode::BAD_REQUEST, e),
    }
}

async fn api_models_unload(State(state): State<Arc<AppState>>) -> Response {
    *state.last_engine_use.lock().unwrap() = std::time::Instant::now();
    let mut guard = state.engine.lock().await;
    *guard = None;
    Json(serde_json::json!({ "unloaded": true })).into_response()
}

async fn api_models_delete(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    {
        *state.last_engine_use.lock().unwrap() = std::time::Instant::now();
    let mut guard = state.engine.lock().await;
        if let Some(eng) = guard.as_ref() {
            if eng.model_id.eq_ignore_ascii_case(&id) {
                *guard = None;
            }
        }
    }

    let paths = state.paths.clone();
    let res = tokio::task::spawn_blocking(move || hf::remove_local_model(&id, &paths)).await;
    match res {
        Ok(Ok(removed)) => Json(removed).into_response(),
        Ok(Err(e)) => err_response(StatusCode::NOT_FOUND, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_runtime_install(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RuntimeInstallRequest>,
) -> Response {
    let job_id = format!("runtime:{}", req.backend);
    let cancel_tok = state.new_cancel_token(&job_id);
    {
        let mut jobs = state.jobs.lock().unwrap();
        jobs.insert(
            job_id.clone(),
            JobStatus::new(
                job_id.clone(),
                "Runtime Install",
                req.backend.clone(),
                "Fetching llama.cpp Windows release...",
            ),
        );
    }

    let st = Arc::clone(&state);
    let jid = job_id.clone();
    tokio::spawn(async move {
        let paths = st.paths.clone();
        let backend_arg = req.backend.clone();
        let force = req.force;

        let hw = st.sample_hw();
        let st_cb = Arc::clone(&st);
        let jid_cb = jid.clone();
        let tok_cb = Arc::clone(&cancel_tok);
        let res = tokio::task::spawn_blocking(move || {
            let chosen = RuntimeBackend::from_arg(&backend_arg, &hw)?;
            install_runtime_with_controls(&paths, chosen, force, true, Some(tok_cb.as_ref()), |p| {
                let mut jobs = st_cb.jobs.lock().unwrap();
                if let Some(job) = jobs.get_mut(&jid_cb) {
                    job.apply_transfer(p);
                }
            })
        })
        .await;

        let mut jobs = st.jobs.lock().unwrap();
        if let Some(job) = jobs.get_mut(&jid) {
            match res {
                Ok(Ok(m)) => {
                    job.status = "completed".to_string();
                    job.stage = "Completed".to_string();
                    job.percent = 100.0;
                    job.speed_bps = 0.0;
                    job.eta_seconds = Some(0.0);
                    job.message = format!("Installed {} ({})", m.release_tag, m.backend.as_str());
                }
                Ok(Err(e)) => {
                    job.status = if e.contains("Cancelled") { "cancelled" } else { "failed" }.to_string();
                    job.stage = if e.contains("Cancelled") { "Cancelled" } else { "Failed" }.to_string();
                    job.speed_bps = 0.0;
                    job.eta_seconds = None;
                    job.message = e;
                }
                Err(e) => {
                    job.status = "failed".to_string();
                    job.stage = "Failed".to_string();
                    job.speed_bps = 0.0;
                    job.eta_seconds = None;
                    job.message = e.to_string();
                }
            }
        }
    });

    Json(serde_json::json!({ "started": true, "job_id": job_id })).into_response()
}

async fn api_voice_status(State(state): State<Arc<AppState>>) -> Response {
    Json(voice::inspect_whisper(&state.paths)).into_response()
}

async fn api_voice_setup(State(state): State<Arc<AppState>>) -> Response {
    let job_id = "voice:setup".to_string();
    let cancel_tok = state.new_cancel_token(&job_id);
    {
        let mut jobs = state.jobs.lock().unwrap();
        jobs.insert(
            job_id.clone(),
            JobStatus::new(
                job_id.clone(),
                "Offline Voice Setup",
                "whisper.cpp + tiny.en",
                "Installing local whisper-cli & voice model (~75 MB)...",
            ),
        );
    }

    let st = Arc::clone(&state);
    let jid = job_id.clone();
    tokio::spawn(async move {
        let paths = st.paths.clone();
        let st_cb = Arc::clone(&st);
        let jid_cb = jid.clone();
        let tok_cb = Arc::clone(&cancel_tok);
        let res = tokio::task::spawn_blocking(move || {
            voice::setup_whisper_offline(&paths, Some(tok_cb.as_ref()), |p| {
                let mut jobs = st_cb.jobs.lock().unwrap();
                if let Some(job) = jobs.get_mut(&jid_cb) {
                    job.apply_transfer(p);
                }
            })
        })
        .await;

        let mut jobs = st.jobs.lock().unwrap();
        if let Some(job) = jobs.get_mut(&jid) {
            match res {
                Ok(Ok(v)) => {
                    job.status = "completed".into();
                    job.stage = "Completed".into();
                    job.percent = 100.0;
                    job.speed_bps = 0.0;
                    job.message = format!("Offline Whisper ready ({} MB model)", v.model_size_mb);
                }
                Ok(Err(e)) => {
                    job.status = if e.contains("Cancelled") { "cancelled" } else { "failed" }.into();
                    job.stage = "Failed".into();
                    job.message = e;
                }
                Err(e) => {
                    job.status = "failed".into();
                    job.message = e.to_string();
                }
            }
        }
    });

    Json(serde_json::json!({ "started": true, "job_id": job_id })).into_response()
}

async fn api_voice_transcribe(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let paths = state.paths.clone();
    let res = tokio::task::spawn_blocking(move || voice::transcribe_wav_bytes(&body, &paths)).await;
    match res {
        Ok(Ok(text)) => Json(serde_json::json!({ "text": text })).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_rag_extract(Query(q): Query<RagExtractQuery>, body: Bytes) -> Response {
    let filename = q.filename;
    let query = q.query;
    let res = tokio::task::spawn_blocking(move || {
        let text = rag::extract_document_text(&filename, &body)?;
        let chunks = rag::chunk_text(&filename, &text);
        let top = if let Some(qry) = query.as_deref().filter(|s| !s.trim().is_empty()) {
            rag::select_relevant_chunks(&chunks, qry, 4)
                .into_iter()
                .cloned()
                .collect::<Vec<_>>()
        } else {
            chunks.clone()
        };
        Ok::<_, String>(serde_json::json!({
            "filename": filename,
            "total_chars": text.len(),
            "total_chunks": chunks.len(),
            "chunks": top,
        }))
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct KnowledgeFolderRequest {
    name: String,
    folder_path: String,
}

#[derive(Deserialize)]
struct KnowledgeFileItem {
    filename: String,
    #[serde(default)]
    content_base64: Option<String>,
    #[serde(default)]
    text: Option<String>,
}

#[derive(Deserialize)]
struct KnowledgeFilesRequest {
    name: String,
    files: Vec<KnowledgeFileItem>,
}

#[derive(Deserialize)]
struct KnowledgeQueryRequest {
    query: String,
    #[serde(default)]
    max_chunks: Option<usize>,
}

fn decode_b64_simple(s: &str) -> Option<Vec<u8>> {
    let clean: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.len() % 4 != 0 {
        return None;
    }
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    for chunk in clean.chunks_exact(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        let c = if chunk[2] == b'=' { None } else { Some(val(chunk[2])?) };
        let d = if chunk[3] == b'=' { None } else { Some(val(chunk[3])?) };
        out.push((a << 2) | (b >> 4));
        if let Some(cv) = c {
            out.push((b << 4) | (cv >> 2));
            if let Some(dv) = d {
                out.push((cv << 6) | dv);
            }
        }
    }
    Some(out)
}

async fn api_knowledge_list(State(state): State<Arc<AppState>>) -> Response {
    let paths = state.paths.clone();
    let res = tokio::task::spawn_blocking(move || rag::list_knowledge_collections(&paths)).await;
    match res {
        Ok(Ok(items)) => Json(items).into_response(),
        Ok(Err(e)) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_knowledge_folder(
    State(state): State<Arc<AppState>>,
    Json(req): Json<KnowledgeFolderRequest>,
) -> Response {
    let paths = state.paths.clone();
    let st = Arc::clone(&state);
    let res = tokio::task::spawn_blocking(move || {
        let meta = rag::index_folder_collection(&req.name, &req.folder_path, &paths)?;
        sync_collection_json_to_sqlite(&meta.name, meta.source_folder.as_deref(), &paths, &st);
        Ok::<_, String>(meta)
    })
    .await;
    match res {
        Ok(Ok(meta)) => Json(meta).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_knowledge_files(
    State(state): State<Arc<AppState>>,
    Json(req): Json<KnowledgeFilesRequest>,
) -> Response {
    let paths = state.paths.clone();
    let st = Arc::clone(&state);
    let res = tokio::task::spawn_blocking(move || {
        let mut parsed = Vec::new();
        for f in req.files {
            if let Some(b64) = f.content_base64 {
                let raw_b64 = b64.split_once(',').map(|x| x.1).unwrap_or(&b64);
                if let Some(bytes) = decode_b64_simple(raw_b64) {
                    parsed.push((f.filename, bytes));
                }
            } else if let Some(txt) = f.text {
                parsed.push((f.filename, txt.into_bytes()));
            }
        }
        let meta = rag::index_uploaded_collection(&req.name, parsed, &paths)?;
        sync_collection_json_to_sqlite(&meta.name, meta.source_folder.as_deref(), &paths, &st);
        Ok::<_, String>(meta)
    })
    .await;
    match res {
        Ok(Ok(meta)) => Json(meta).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

fn sync_collection_json_to_sqlite(name: &str, source_folder: Option<&str>, paths: &KilnPaths, state: &AppState) {
    let path = rag::knowledge_root(paths).join(format!("{name}.json"));
    let Ok(raw) = std::fs::read_to_string(&path) else { return; };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else { return; };
    let Some(chunks_arr) = val.get("chunks").and_then(|c| c.as_array()) else { return; };
    let mut by_file: HashMap<String, Vec<(usize, Option<usize>, usize, usize, String, Option<Vec<f32>>)>> = HashMap::new();
    for c in chunks_arr {
        let src = c.get("source").and_then(|s| s.as_str()).unwrap_or("doc").to_string();
        let idx = c.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let txt = c.get("text").and_then(|s| s.as_str()).unwrap_or("").to_string();
        let page = Some((idx / 3) + 1);
        by_file.entry(src).or_default().push((idx, page, idx * 900, (idx + 1) * 900, txt, None));
    }
    let payload: Vec<_> = by_file
        .into_iter()
        .map(|(src, ch)| {
            let joined: String = ch.iter().map(|x| x.4.as_str()).collect::<Vec<_>>().join("\n");
            let hash = db::file_content_hash(joined.as_bytes());
            (src, hash, ch)
        })
        .collect();
    if let Ok(conn) = state.db.lock() {
        let _ = db::save_collection_sqlite(&conn, name, source_folder, &payload);
    }
}

async fn api_knowledge_delete(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let paths = state.paths.clone();
    let n2 = name.clone();
    let _ = state
        .db
        .lock()
        .map(|c| c.execute("DELETE FROM collections WHERE name = ?1", rusqlite::params![n2]));
    let res = tokio::task::spawn_blocking(move || rag::delete_knowledge_collection(&name, &paths)).await;
    match res {
        Ok(Ok(())) => Json(serde_json::json!({ "deleted": true })).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_knowledge_query(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
    Json(req): Json<KnowledgeQueryRequest>,
) -> Response {
    let paths = state.paths.clone();
    let max_chunks = req.max_chunks.unwrap_or(4);
    let clean_name = rag::sanitize_collection_name(&name).unwrap_or_else(|_| name.clone());
    if let Ok(conn) = state.db.lock() {
        if let Ok(hits) = db::hybrid_search_chunks(&conn, &clean_name, &req.query, None, max_chunks) {
            if !hits.is_empty() {
                return Json(serde_json::json!({ "chunks": hits })).into_response();
            }
        }
    }
    let res = tokio::task::spawn_blocking(move || {
        rag::query_knowledge_collection(&name, &req.query, max_chunks, &paths)
    })
    .await;
    match res {
        Ok(Ok(chunks)) => Json(serde_json::json!({ "chunks": chunks })).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_datasets_import_hf(
    State(state): State<Arc<AppState>>,
    Json(req): Json<HfDatasetImportRequest>,
) -> Response {
    let paths = state.paths.clone();
    let res = tokio::task::spawn_blocking(move || {
        dataset::import_hf_dataset(
            &req.repo_id,
            &req.local_name,
            req.max_rows,
            req.val_ratio,
            req.default_system.as_deref(),
            &paths,
        )
    })
    .await;
    match res {
        Ok(Ok(prev)) => Json(prev).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn openai_models(State(state): State<Arc<AppState>>) -> Response {
    let reg = match state.paths.load_registry() {
        Ok(r) => r,
        Err(e) => return err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
    };

    let mut data: Vec<serde_json::Value> = reg
        .models
        .iter()
        .map(|m| {
            serde_json::json!({
                "id": m.id,
                "object": "model",
                "owned_by": "kiln-local",
                "quant": m.quant,
                "hf_repo": m.hf_repo,
            })
        })
        .collect();

    for a in &reg.adapters {
        data.push(serde_json::json!({
            "id": format!("{}+{}", a.base_model_id, a.name),
            "object": "model",
            "owned_by": "kiln-lora",
            "base_model": a.base_model_id,
            "lora": a.name,
        }));
    }

    for p in &reg.profiles {
        data.push(serde_json::json!({
            "id": p.name,
            "object": "model",
            "owned_by": "kiln-profile",
            "base_model": p.base_model_id,
            "lora": p.lora_name,
        }));
    }

    Json(serde_json::json!({
        "object": "list",
        "data": data,
    }))
    .into_response()
}

async fn ensure_engine_for(
    state: &Arc<AppState>,
    model_name: &str,
    lora_name: Option<&str>,
) -> Result<u16, String> {
    *state.last_engine_use.lock().unwrap() = std::time::Instant::now();
    let mut guard = state.engine.lock().await;
    if let Some(eng) = guard.as_mut() {
        if eng.guard.is_alive()
            && eng.model_id.eq_ignore_ascii_case(model_name)
            && eng.lora.as_deref() == lora_name
        {
            return Ok(eng.guard.port());
        }
        // Unload old model before starting new one so 8GB VRAM is freed cleanly
        *guard = None;
    }

    let paths = state.paths.clone();
    let cfg = state.current_settings();
    let backend_pref = cfg.compute_mode.clone();
    let effective_ctx = if cfg.potato_mode && cfg.ctx_size > 2048 {
        2048
    } else {
        cfg.ctx_size
    };
    let ngl_override = if backend_pref == "cpu" {
        Some(0)
    } else {
        cfg.gpu_layers
    };
    let m_target = model_name.to_string();
    let l_target = lora_name.map(|s| s.to_string());

    let hw = state.sample_hw();
    let vram_comp = cfg.vram_compression.clone();
    let vram_free = hw.gpu.as_ref().map(|g| g.vram_free_mb as f64 / 1024.0);
    let spawned = tokio::task::spawn_blocking(move || {
        let model = resolve_local_model(&m_target, false, &paths, &hw, true)?;
        let lora_path = resolve_lora_path(l_target.as_deref(), &paths)?;
        let runtime = ensure_runtime_ready(&paths, &hw, &backend_pref, true)?;
        let ngl = ngl_override.unwrap_or_else(|| default_ngl(runtime.backend, &hw));
        let server_guard = spawn_llama_server_compressed(
            &runtime,
            &model,
            lora_path.as_deref(),
            effective_ctx,
            ngl,
            &paths,
            true,
            &vram_comp,
            vram_free,
        )?;
        Ok::<_, String>((model.id, l_target, runtime.backend, server_guard))
    })
    .await
    .map_err(|e| format!("Engine spawn join error: {e}"))??;

    let port = spawned.3.port();
    *guard = Some(ActiveEngine {
        model_id: spawned.0,
        lora: spawned.1,
        backend: spawned.2,
        guard: spawned.3,
    });
    Ok(port)
}

async fn proxy_llama_endpoint(
    state: Arc<AppState>,
    endpoint_path: &str,
    mut body: serde_json::Value,
) -> Response {
    let requested_model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let explicit_lora = body
        .get("lora")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let (mut model_id, mut lora_opt) = if requested_model.is_empty() {
        let reg = match state.paths.load_registry() {
            Ok(r) => r,
            Err(e) => return err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
        };
        let Some(first) = reg.models.first() else {
            return err_response(
                StatusCode::BAD_REQUEST,
                "No models downloaded yet. Pull a model via `kiln pull` or the Model Hub UI.",
            );
        };
        (first.id.clone(), explicit_lora)
    } else {
        parse_model_and_lora(&requested_model, explicit_lora.as_deref())
    };

    // Resolve saved profile if `model` matches a profile name
    if let Ok(reg) = state.paths.load_registry() {
        if let Some(prof) = reg.find_profile(&model_id) {
            model_id = prof.base_model_id.clone();
            if lora_opt.is_none() {
                lora_opt = prof.lora_name.clone();
            }
            if body.get("temperature").is_none() {
                body["temperature"] = serde_json::json!(prof.temperature);
            }
            if body.get("top_p").is_none() {
                if let Some(tp) = prof.top_p {
                    body["top_p"] = serde_json::json!(tp);
                }
            }
            if body.get("min_p").is_none() {
                if let Some(mp) = prof.min_p {
                    body["min_p"] = serde_json::json!(mp);
                }
            }
            if body.get("repeat_penalty").is_none() {
                if let Some(rp) = prof.repeat_penalty {
                    body["repeat_penalty"] = serde_json::json!(rp);
                }
            }
            if body.get("seed").is_none() {
                if let Some(sd) = prof.seed {
                    body["seed"] = serde_json::json!(sd);
                }
            }
            if !prof.system_prompt.trim().is_empty() {
                if let Some(msgs) = body.get_mut("messages").and_then(|v| v.as_array_mut()) {
                    let has_sys = msgs
                        .iter()
                        .any(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"));
                    if !has_sys {
                        msgs.insert(
                            0,
                            serde_json::json!({ "role": "system", "content": prof.system_prompt }),
                        );
                    }
                }
            }
        }
    }

    if let Some(obj) = body.as_object_mut() {
        obj.remove("lora");
    }

    let llama_port = match ensure_engine_for(&state, &model_id, lora_opt.as_deref()).await {
        Ok(p) => p,
        Err(e) => return err_response(StatusCode::BAD_REQUEST, e),
    };

    let upstream_url = format!("http://127.0.0.1:{llama_port}{endpoint_path}");
    let is_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);

    let upstream = match state.http_client.post(&upstream_url).json(&body).send().await {
        Ok(r) => r,
        Err(e) => return err_response(StatusCode::BAD_GATEWAY, format!("Upstream llama-server error: {e}")),
    };

    let status = StatusCode::from_u16(upstream.status().as_u16())
        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);

    if is_stream {
        let stream = upstream.bytes_stream();
        let mut resp = Response::new(Body::from_stream(stream));
        *resp.status_mut() = status;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        return resp;
    }

    match upstream.bytes().await {
        Ok(bytes) => {
            let mut resp = Response::new(Body::from(bytes));
            *resp.status_mut() = status;
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
            resp
        }
        Err(e) => err_response(StatusCode::BAD_GATEWAY, format!("Failed reading upstream body: {e}")),
    }
}

async fn openai_chat_completions(
    State(state): State<Arc<AppState>>,
    Json(body): Json<serde_json::Value>,
) -> Response {
    proxy_llama_endpoint(state, "/v1/chat/completions", body).await
}

async fn openai_completions(
    State(state): State<Arc<AppState>>,
    Json(body): Json<serde_json::Value>,
) -> Response {
    proxy_llama_endpoint(state, "/v1/completions", body).await
}

async fn api_datasets_list(State(state): State<Arc<AppState>>) -> Response {
    let paths = state.paths.clone();
    let res = tokio::task::spawn_blocking(move || dataset::list_datasets(&paths)).await;
    match res {
        Ok(Ok(items)) => Json(items).into_response(),
        Ok(Err(e)) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_datasets_import(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DatasetImportRequest>,
) -> Response {
    let paths = state.paths.clone();
    let res = tokio::task::spawn_blocking(move || {
        dataset::import_dataset_from_text(
            &req.content,
            &req.source_name,
            &req.name,
            req.val_ratio,
            req.default_system.as_deref(),
            &paths,
        )
    })
    .await;

    match res {
        Ok(Ok(preview)) => Json(preview).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_datasets_preview(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let paths = state.paths.clone();
    let res = tokio::task::spawn_blocking(move || dataset::preview_dataset(&name, 5, &paths)).await;
    match res {
        Ok(Ok(preview)) => Json(preview).into_response(),
        Ok(Err(e)) => err_response(StatusCode::NOT_FOUND, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_datasets_delete(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let paths = state.paths.clone();
    let res = tokio::task::spawn_blocking(move || dataset::remove_dataset(&name, &paths)).await;
    match res {
        Ok(Ok(())) => Json(serde_json::json!({ "deleted": true })).into_response(),
        Ok(Err(e)) => err_response(StatusCode::NOT_FOUND, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_trainer_status(State(state): State<Arc<AppState>>) -> Response {
    let paths = state.paths.clone();
    let res = tokio::task::spawn_blocking(move || trainer::inspect_trainer_env(&paths)).await;
    match res {
        Ok(st) => Json(st).into_response(),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_trainer_setup(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TrainerSetupRequest>,
) -> Response {
    let job_id = "trainer:setup".to_string();
    {
        let mut jobs = state.jobs.lock().unwrap();
        jobs.insert(
            job_id.clone(),
            JobStatus::new(
                job_id.clone(),
                "Trainer Venv Setup",
                if req.cpu { "CPU" } else { "CUDA 12.4" },
                "Creating trainer_venv & installing PyTorch + PEFT + bitsandbytes...",
            ),
        );
    }

    let st = Arc::clone(&state);
    let jid = job_id.clone();
    tokio::spawn(async move {
        let paths = st.paths.clone();
        let cpu = req.cpu;
        let hw = st.sample_hw();
        let res = tokio::task::spawn_blocking(move || {
            trainer::setup_trainer_env(&paths, &hw, cpu, true)
        })
        .await;

        let mut jobs = st.jobs.lock().unwrap();
        if let Some(job) = jobs.get_mut(&jid) {
            match res {
                Ok(Ok(env)) => {
                    job.status = "completed".to_string();
                    job.message = format!(
                        "Ready: PyTorch {} (CUDA={})",
                        env.torch_version.as_deref().unwrap_or("?"),
                        env.cuda_available
                    );
                }
                Ok(Err(e)) => {
                    job.status = "failed".to_string();
                    job.message = e;
                }
                Err(e) => {
                    job.status = "failed".to_string();
                    job.message = e.to_string();
                }
            }
        }
    });

    Json(serde_json::json!({ "started": true, "job_id": job_id })).into_response()
}

async fn api_train_start(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TrainStartRequest>,
) -> Response {
    // Free 8GB VRAM before launching QLoRA training
    {
        *state.last_engine_use.lock().unwrap() = std::time::Instant::now();
    let mut guard = state.engine.lock().await;
        *guard = None;
    }

    let job_id = format!("train:{}", req.adapter_name);
    let cancel_tok = state.new_cancel_token(&job_id);
    {
        let mut tjobs = state.train_jobs.lock().unwrap();
        tjobs.insert(
            job_id.clone(),
            TrainJobStatus {
                id: job_id.clone(),
                adapter_name: req.adapter_name.clone(),
                base_model: req.base_model.clone(),
                dataset: req.dataset_name.clone(),
                preset: req.preset.clone(),
                status: "running".to_string(),
                message: "Starting QLoRA training worker...".to_string(),
                step: 0,
                total_steps: 0,
                latest_loss: None,
                vram_mb: None,
                eta_s: None,
                loss_history: Vec::new(),
            },
        );
    }

    let st = Arc::clone(&state);
    let jid = job_id.clone();
    tokio::spawn(async move {
        let paths = st.paths.clone();
        let opts = TrainOptions {
            base_model: req.base_model,
            dataset_name: req.dataset_name,
            adapter_name: req.adapter_name,
            preset: req.preset,
            epochs: req.epochs,
            rank: req.rank,
            lr: req.lr,
            max_seq_len: req.max_seq_len,
            allow_cpu: req.allow_cpu,
            quiet: true,
        };

        let st_cb = Arc::clone(&st);
        let jid_cb = jid.clone();
        let hw = st.sample_hw();
        let tok_cb = Arc::clone(&cancel_tok);
        let res = tokio::task::spawn_blocking(move || {
            trainer::run_qlora_training_with_cancel(opts, &paths, &hw, Some(tok_cb.as_ref()), |evt| {
                let mut tjobs = st_cb.train_jobs.lock().unwrap();
                if let Some(job) = tjobs.get_mut(&jid_cb) {
                    match evt {
                        TrainEvent::Status { message, .. } => {
                            job.message = message.clone();
                        }
                        TrainEvent::Progress {
                            step,
                            total_steps,
                            loss,
                            eval_loss,
                            vram_mb,
                            eta_s,
                            ..
                        } => {
                            job.step = *step;
                            job.total_steps = *total_steps;
                            job.latest_loss = Some(*loss);
                            job.vram_mb = *vram_mb;
                            job.eta_s = *eta_s;
                            job.message = format!(
                                "Step {}/{} · loss={:.4} · VRAM={}MB",
                                step,
                                total_steps,
                                loss,
                                vram_mb.unwrap_or(0)
                            );
                            job.loss_history.push(LossPoint {
                                step: *step,
                                loss: *loss,
                                eval_loss: *eval_loss,
                            });
                        }
                        TrainEvent::Done { final_loss, elapsed_s, .. } => {
                            job.status = "completed".to_string();
                            job.latest_loss = Some(*final_loss);
                            job.message = format!(
                                "Completed in {:.1}s · final loss={:.4}",
                                elapsed_s, final_loss
                            );
                        }
                        TrainEvent::Error { message } => {
                            job.status = "failed".to_string();
                            job.message = message.clone();
                        }
                    }
                }
            })
        })
        .await;

        let mut tjobs = st.train_jobs.lock().unwrap();
        if let Some(job) = tjobs.get_mut(&jid) {
            match res {
                Ok(Ok(rec)) => {
                    job.status = "completed".to_string();
                    job.message = format!(
                        "Saved '{}' (r={}, loss={})",
                        rec.name,
                        rec.rank,
                        rec.final_loss.map(|l| format!("{l:.4}")).unwrap_or_else(|| "—".into())
                    );
                }
                Ok(Err(e)) => {
                    job.status = "failed".to_string();
                    job.message = e;
                }
                Err(e) => {
                    job.status = "failed".to_string();
                    job.message = e.to_string();
                }
            }
        }
    });

    Json(serde_json::json!({ "started": true, "job_id": job_id })).into_response()
}

async fn api_train_jobs(State(state): State<Arc<AppState>>) -> Response {
    let tjobs = state.train_jobs.lock().unwrap();
    let list: Vec<TrainJobStatus> = tjobs.values().cloned().collect();
    Json(list).into_response()
}

async fn api_train_stop(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let cancelled = state.trigger_cancel(&id);
    Json(serde_json::json!({ "stopped": cancelled })).into_response()
}

async fn api_adapters_delete(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let paths = state.paths.clone();
    let res = tokio::task::spawn_blocking(move || trainer::remove_adapter(&name, &paths)).await;
    match res {
        Ok(Ok(removed)) => Json(removed).into_response(),
        Ok(Err(e)) => err_response(StatusCode::NOT_FOUND, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_adapters_to_gguf(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let paths = state.paths.clone();
    let res = tokio::task::spawn_blocking(move || {
        gguf_export::convert_adapter_to_gguf(&name, &paths, true)
    })
    .await;
    match res {
        Ok(Ok(updated)) => Json(updated).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_adapters_export(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
    Json(req): Json<ExportRequest>,
) -> Response {
    {
        *state.last_engine_use.lock().unwrap() = std::time::Instant::now();
    let mut guard = state.engine.lock().await;
        *guard = None;
    }

    let job_id = format!("export:{}", name);
    {
        let mut jobs = state.jobs.lock().unwrap();
        jobs.insert(
            job_id.clone(),
            JobStatus::new(
                job_id.clone(),
                "Standalone GGUF Export",
                format!("{} ({})", name, req.quant),
                "Merging LoRA into base model & quantizing GGUF...",
            ),
        );
    }

    let st = Arc::clone(&state);
    let jid = job_id.clone();
    tokio::spawn(async move {
        let paths = st.paths.clone();
        let quant = req.quant.clone();
        let register = req.register;
        let hw = st.sample_hw();
        let res = tokio::task::spawn_blocking(move || {
            gguf_export::export_merged_gguf(&name, &quant, None, register, &paths, &hw, true)
        })
        .await;

        let mut jobs = st.jobs.lock().unwrap();
        if let Some(job) = jobs.get_mut(&jid) {
            match res {
                Ok(Ok(out)) => {
                    job.status = "completed".to_string();
                    job.message = format!(
                        "Exported {} ({}) -> {}",
                        out.quant,
                        out.size_bytes / (1024 * 1024),
                        out.gguf_path
                    );
                }
                Ok(Err(e)) => {
                    job.status = "failed".to_string();
                    job.message = e;
                }
                Err(e) => {
                    job.status = "failed".to_string();
                    job.message = e.to_string();
                }
            }
        }
    });

    Json(serde_json::json!({ "started": true, "job_id": job_id })).into_response()
}

async fn api_compare(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CompareRequest>,
) -> Response {
    {
        *state.last_engine_use.lock().unwrap() = std::time::Instant::now();
    let mut guard = state.engine.lock().await;
        *guard = None;
    }

    let paths = state.paths.clone();
    let cfg = state.current_settings();
    let backend = cfg.compute_mode;
    let ctx_size = cfg.ctx_size;
    let hw = state.sample_hw();
    let res = tokio::task::spawn_blocking(move || {
        compare_base_vs_lora(
            &req.base_model,
            &req.lora_name,
            &req.prompt,
            req.system_prompt.as_deref(),
            ctx_size,
            req.temperature,
            &backend,
            &paths,
            &hw,
            true,
        )
    })
    .await;

    match res {
        Ok(Ok(out)) => Json(out).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_profiles_list(State(state): State<Arc<AppState>>) -> Response {
    match state.paths.load_registry() {
        Ok(reg) => Json(reg.profiles).into_response(),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn api_profiles_create(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ProfileCreateRequest>,
) -> Response {
    let paths = state.paths.clone();
    let res = tokio::task::spawn_blocking(move || {
        let mut reg = paths.ensure_initialized()?;
        let name = req.name.trim().to_string();
        if name.is_empty() {
            return Err("Profile name cannot be empty.".to_string());
        }
        let rec = LocalProfileRecord {
            name,
            base_model_id: req.base_model_id.trim().to_string(),
            lora_name: req.lora_name.filter(|s| !s.trim().is_empty()),
            system_prompt: req.system_prompt,
            temperature: req.temperature,
            ctx_size: req.ctx_size,
            top_p: req.top_p,
            min_p: req.min_p,
            repeat_penalty: req.repeat_penalty,
            seed: req.seed,
            created_at: chrono::Utc::now().to_rfc3339(),
        };
        reg.upsert_profile(rec.clone());
        paths.save_registry(&reg)?;
        Ok(rec)
    })
    .await;

    match res {
        Ok(Ok(rec)) => Json(rec).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_profiles_delete(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
) -> Response {
    let paths = state.paths.clone();
    let res = tokio::task::spawn_blocking(move || {
        let mut reg = paths.load_registry()?;
        let removed = reg
            .remove_profile(&name)
            .ok_or_else(|| format!("Profile '{name}' not found."))?;
        paths.save_registry(&reg)?;
        Ok::<_, String>(removed)
    })
    .await;

    match res {
        Ok(Ok(removed)) => Json(removed).into_response(),
        Ok(Err(e)) => err_response(StatusCode::NOT_FOUND, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_bench_list(State(state): State<Arc<AppState>>) -> Response {
    let paths = state.paths.clone();
    let res = tokio::task::spawn_blocking(move || bench::load_benchmarks(&paths)).await;
    match res {
        Ok(items) => Json(items).into_response(),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_bench_run(
    State(state): State<Arc<AppState>>,
    Json(req): Json<BenchRequest>,
) -> Response {
    {
        *state.last_engine_use.lock().unwrap() = std::time::Instant::now();
    let mut guard = state.engine.lock().await;
        *guard = None;
    }

    let paths = state.paths.clone();
    let cfg = state.current_settings();
    let ctx_size = cfg.ctx_size;
    let backend = cfg.compute_mode;
    let vram_compression = cfg.vram_compression;
    let hw = state.sample_hw();
    let res = tokio::task::spawn_blocking(move || {
        let opts = BenchOptions {
            model_target: req.model_id,
            lora: req.lora,
            runs: req.runs,
            max_tokens: req.max_tokens,
            ctx_size,
            backend,
            vram_compression,
            quiet: true,
        };
        bench::run_benchmark(opts, &paths, &hw)
    })
    .await;

    match res {
        Ok(Ok(rec)) => Json(rec).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_base_plus_lora_syntax() {
        let (m, l) = parse_model_and_lora("qwen2.5:1.5b+rust-helper", None);
        assert_eq!(m, "qwen2.5:1.5b");
        assert_eq!(l.as_deref(), Some("rust-helper"));

        let (m2, l2) = parse_model_and_lora("qwen2.5:1.5b", Some("custom.gguf"));
        assert_eq!(m2, "qwen2.5:1.5b");
        assert_eq!(l2.as_deref(), Some("custom.gguf"));

        let (m3, l3) = parse_model_and_lora("qwen2.5:1.5b", None);
        assert_eq!(m3, "qwen2.5:1.5b");
        assert!(l3.is_none());
    }

    #[test]
    fn enforces_host_origin_and_bearer_token() {
        assert!(is_allowed_host("127.0.0.1:11435"));
        assert!(is_allowed_host("localhost:3000"));
        assert!(!is_allowed_host("evil.example.com:11435"));

        assert!(is_allowed_origin("http://127.0.0.1:11435"));
        assert!(is_allowed_origin("http://localhost:5173"));
        assert!(!is_allowed_origin("https://evil.example.com"));
        assert!(!is_allowed_origin("null"));

        let mut hdrs = HeaderMap::new();
        hdrs.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer secret-123"));
        assert!(verify_bearer_token(&hdrs, None, "secret-123"));
        assert!(!verify_bearer_token(&hdrs, None, "wrong-999"));

        let empty = HeaderMap::new();
        assert!(verify_bearer_token(&empty, Some("foo=1&token=secret-123"), "secret-123"));
        assert!(!verify_bearer_token(&empty, None, "secret-123"));
    }
}

#[derive(Deserialize)]
struct SaveThreadPayload {
    thread: ThreadRecord,
    messages: Vec<MessageRecord>,
}

async fn api_threads_list(State(state): State<Arc<AppState>>) -> Response {
    let conn = state.db.lock().unwrap();
    match db::list_threads(&conn) {
        Ok(items) => Json(items).into_response(),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn api_threads_save(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<SaveThreadPayload>,
) -> Response {
    let conn = state.db.lock().unwrap();
    if let Err(e) = db::upsert_thread(&conn, &payload.thread) {
        return err_response(StatusCode::BAD_REQUEST, e);
    }
    if let Err(e) = db::replace_thread_messages(&conn, &payload.thread.id, &payload.messages) {
        return err_response(StatusCode::BAD_REQUEST, e);
    }
    Json(serde_json::json!({ "saved": true })).into_response()
}

async fn api_threads_messages(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let conn = state.db.lock().unwrap();
    match db::get_thread_messages(&conn, &id) {
        Ok(msgs) => Json(msgs).into_response(),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn api_threads_delete(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let conn = state.db.lock().unwrap();
    match db::delete_thread(&conn, &id) {
        Ok(()) => Json(serde_json::json!({ "deleted": true })).into_response(),
        Err(e) => err_response(StatusCode::BAD_REQUEST, e),
    }
}

#[derive(Deserialize)]
struct BranchReq {
    msg_id: String,
    title: Option<String>,
}

async fn api_threads_branch(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<BranchReq>,
) -> Response {
    let conn = state.db.lock().unwrap();
    match db::create_thread_branch(&conn, &id, &req.msg_id, req.title.as_deref()) {
        Ok(branch) => Json(branch).into_response(),
        Err(e) => err_response(StatusCode::BAD_REQUEST, e),
    }
}

async fn api_threads_tree(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let conn = state.db.lock().unwrap();
    match db::get_thread_tree(&conn, &id) {
        Ok(tree) => Json(tree).into_response(),
        Err(e) => err_response(StatusCode::NOT_FOUND, e),
    }
}

async fn api_graph_overview(State(state): State<Arc<AppState>>) -> Response {
    let conn = state.db.lock().unwrap();
    match db::get_graph_overview(&conn, 60) {
        Ok(ov) => Json(ov).into_response(),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize)]
struct GraphQueryReq {
    query: String,
    exclude_thread_id: Option<String>,
    limit: Option<usize>,
}

async fn api_graph_query(
    State(state): State<Arc<AppState>>,
    Json(req): Json<GraphQueryReq>,
) -> Response {
    let conn = state.db.lock().unwrap();
    match db::query_graph_memory(
        &conn,
        &req.query,
        req.exclude_thread_id.as_deref(),
        req.limit.unwrap_or(4),
    ) {
        Ok(hits) => Json(serde_json::json!({ "hits": hits })).into_response(),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn api_graph_compact(State(state): State<Arc<AppState>>) -> Response {
    let conn = state.db.lock().unwrap();
    match db::compact_graph_storage(&conn) {
        Ok(stats) => Json(stats).into_response(),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize)]
struct WorkspaceSelectReq {
    folder: String,
}

async fn api_workspace_get(State(state): State<Arc<AppState>>) -> Response {
    let cur = state.workspace_dir.lock().unwrap().clone();
    match cur {
        Some(root) => {
            let entries = workspace_agent::list_workspace_entries(&root, "", 200).unwrap_or_default();
            Json(serde_json::json!({
                "folder": root.to_string_lossy(),
                "entries": entries,
            }))
            .into_response()
        }
        None => Json(serde_json::json!({ "folder": null, "entries": [] })).into_response(),
    }
}

async fn api_workspace_select(
    State(state): State<Arc<AppState>>,
    Json(req): Json<WorkspaceSelectReq>,
) -> Response {
    match workspace_agent::validate_workspace_root(&req.folder, &state.paths) {
        Ok(canon) => {
            *state.workspace_dir.lock().unwrap() = Some(canon.clone());
            let entries = workspace_agent::list_workspace_entries(&canon, "", 200).unwrap_or_default();
            Json(serde_json::json!({
                "folder": canon.to_string_lossy(),
                "entries": entries,
            }))
            .into_response()
        }
        Err(e) => err_response(StatusCode::BAD_REQUEST, e),
    }
}

async fn api_workspace_clear(State(state): State<Arc<AppState>>) -> Response {
    *state.workspace_dir.lock().unwrap() = None;
    Json(serde_json::json!({ "folder": null, "entries": [] })).into_response()
}

#[cfg(target_os = "windows")]
fn pick_folder_native() -> Result<Option<String>, String> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x08000000;
    let ps = "Add-Type -AssemblyName System.Windows.Forms; \
              $f = New-Object System.Windows.Forms.Form -Property @{TopMost=$true}; \
              $d = New-Object System.Windows.Forms.FolderBrowserDialog; \
              $d.Description = 'Choose Workspace Folder for kiln Studio'; \
              $d.UseDescriptionForTitle = $true; \
              $d.ShowNewFolderButton = $true; \
              if ($d.ShowDialog($f) -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.SelectedPath }";
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-STA", "-ExecutionPolicy", "Bypass", "-Command", ps])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("Failed opening folder picker: {e}"))?;
    let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if path.is_empty() { Ok(None) } else { Ok(Some(path)) }
}

#[cfg(not(target_os = "windows"))]
fn pick_folder_native() -> Result<Option<String>, String> {
    Err("Native folder picker is only supported on Windows".into())
}

async fn api_workspace_pick(State(state): State<Arc<AppState>>) -> Response {
    let picked = tokio::task::spawn_blocking(pick_folder_native).await;
    match picked {
        Ok(Ok(Some(folder))) => match workspace_agent::validate_workspace_root(&folder, &state.paths) {
            Ok(canon) => {
                *state.workspace_dir.lock().unwrap() = Some(canon.clone());
                let entries = workspace_agent::list_workspace_entries(&canon, "", 200).unwrap_or_default();
                Json(serde_json::json!({
                    "cancelled": false,
                    "folder": canon.to_string_lossy(),
                    "entries": entries,
                }))
                .into_response()
            }
            Err(e) => err_response(StatusCode::BAD_REQUEST, e),
        },
        Ok(Ok(None)) => Json(serde_json::json!({ "cancelled": true })).into_response(),
        Ok(Err(e)) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, format!("Task error: {e}")),
    }
}

async fn api_workspace_exec(
    State(state): State<Arc<AppState>>,
    Json(req): Json<WorkspaceExecReq>,
) -> Response {
    let root = match state.workspace_dir.lock().unwrap().clone() {
        Some(r) => r,
        None => return err_response(StatusCode::BAD_REQUEST, "No workspace folder assigned. Click Folder in Chat to assign one.".to_string()),
    };
    match workspace_agent::exec_workspace_action(&root, &req) {
        Ok(res) => Json(res).into_response(),
        Err(e) => err_response(StatusCode::BAD_REQUEST, e),
    }
}

#[derive(Deserialize)]
struct AutoTitleReq {
    model: String,
    user_text: String,
    assistant_text: String,
}

async fn api_threads_autotitle(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<AutoTitleReq>,
) -> Response {
    let port = match ensure_engine_for(&state, &req.model, None).await {
        Ok(p) => p,
        Err(e) => return err_response(StatusCode::BAD_REQUEST, e),
    };
    let prompt = format!(
        "Write a concise 3 to 5 word title for this conversation. Output ONLY the title without quotes:\nUser: {}\nAssistant: {}",
        req.user_text.chars().take(240).collect::<String>(),
        req.assistant_text.chars().take(240).collect::<String>()
    );
    let body = serde_json::json!({
        "model": req.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 18,
        "temperature": 0.2,
        "stream": false
    });
    let resp = match state
        .http_client
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .json(&body)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => return err_response(StatusCode::BAD_GATEWAY, e.to_string()),
    };
    let val: serde_json::Value = resp.json().await.unwrap_or_default();
    let title = val
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .trim_matches('"')
        .chars()
        .take(48)
        .collect::<String>();
    if !title.is_empty() {
        if let Ok(conn) = state.db.lock() {
            let _ = conn.execute(
                "UPDATE threads SET title = ?1 WHERE id = ?2",
                rusqlite::params![title, id],
            );
        }
    }
    Json(serde_json::json!({ "title": title })).into_response()
}

async fn api_diagnostics(State(state): State<Arc<AppState>>) -> Response {
    let hw = state.sample_hw();
    let runtimes = list_installed_runtimes(&state.paths);
    let cfg = state.current_settings();
    let mut log_lines: Vec<String> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&state.paths.logs_dir) {
        let mut files: Vec<_> = entries.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
        files.sort_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
        if let Some(latest) = files.last() {
            if let Ok(raw) = std::fs::read_to_string(latest) {
                let all: Vec<&str> = raw.lines().collect();
                let start = all.len().saturating_sub(200);
                log_lines = all[start..].iter().map(|s| s.to_string()).collect();
            }
        }
    }
    Json(serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "os": hw.os_name,
        "cpu": hw.cpu_brand,
        "cores": hw.physical_cores,
        "ram_gb": hw.total_ram_gb,
        "gpu": hw.gpu.as_ref().map(|g| serde_json::json!({ "name": g.name, "vram_mb": g.vram_total_mb, "driver": g.driver_version })),
        "power_mode": hw.power_mode,
        "settings": cfg,
        "runtimes": runtimes,
        "logs": log_lines,
    }))
    .into_response()
}

async fn api_trainer_doctor(State(state): State<Arc<AppState>>) -> Response {
    let paths = state.paths.clone();
    let hw = state.sample_hw();
    let res = tokio::task::spawn_blocking(move || {
        let st = trainer::inspect_trainer_env(&paths);
        let is_blackwell = hw.gpu.as_ref().map(|g| g.name.contains("50")).unwrap_or(false);
        let advice = if !st.ready {
            "Click 'Setup CUDA Venv' to create an isolated PyTorch + PEFT + bitsandbytes environment."
        } else if !st.cuda_available {
            "PyTorch is installed without CUDA GPU acceleration. Run 'Setup CUDA Venv' for RTX acceleration."
        } else if is_blackwell {
            "RTX 50-series (Blackwell) detected. Ensure PyTorch >= 2.6 CUDA 12.6+ / cu128 wheel is active."
        } else {
            "All QLoRA training dependencies look healthy."
        };
        serde_json::json!({
            "env": st,
            "gpu_name": hw.gpu.as_ref().map(|g| g.name.clone()),
            "vram_gb": hw.active_vram_gb(),
            "disk_free_gb": hw.disk_free_gb,
            "disk_ok": hw.disk_free_gb >= 12.0,
            "blackwell_detected": is_blackwell,
            "advice": advice,
        })
    })
    .await;
    match res {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct TemplatePreviewReq {
    base_model: String,
    dataset_name: String,
}

async fn api_datasets_preview_template(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TemplatePreviewReq>,
) -> Response {
    let paths = state.paths.clone();
    let res = tokio::task::spawn_blocking(move || {
        let prev = dataset::preview_dataset(&req.dataset_name, 3, &paths)?;
        let first = prev.sample_rows.first().ok_or_else(|| "Dataset has no sample rows.".to_string())?;
        Ok::<_, String>(dataset::render_chat_template_preview(&req.base_model, &first.messages))
    })
    .await;
    match res {
        Ok(Ok(p)) => Json(p).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct GenerateQaReq {
    model: String,
    dataset_name: String,
    #[serde(default)]
    max_pairs: Option<usize>,
}

async fn api_knowledge_generate_qa(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
    Json(req): Json<GenerateQaReq>,
) -> Response {
    let port = match ensure_engine_for(&state, &req.model, None).await {
        Ok(p) => p,
        Err(e) => return err_response(StatusCode::BAD_REQUEST, e),
    };
    let clean = rag::sanitize_collection_name(&name).unwrap_or(name);
    let chunks = {
        let conn = state.db.lock().unwrap();
        db::hybrid_search_chunks(&conn, &clean, "key concepts summary facts", None, req.max_pairs.unwrap_or(6).clamp(1, 10)).unwrap_or_default()
    };
    if chunks.is_empty() {
        return err_response(StatusCode::BAD_REQUEST, "No indexed chunks found in that collection.");
    }
    let mut jsonl_lines = Vec::new();
    for ch in chunks {
        let prompt = format!(
            "Based ONLY on this excerpt, generate ONE JSON object on a single line with keys \"instruction\" and \"output\" testing a key fact:\n\n{}",
            ch.text
        );
        let body = serde_json::json!({ "model": req.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 220, "temperature": 0.3, "stream": false });
        if let Ok(r) = state.http_client.post(format!("http://127.0.0.1:{port}/v1/chat/completions")).json(&body).send().await {
            if let Ok(v) = r.json::<serde_json::Value>().await {
                if let Some(txt) = v.pointer("/choices/0/message/content").and_then(|s| s.as_str()) {
                    for line in txt.lines() {
                        let t = line.trim();
                        if t.starts_with('{') && t.ends_with('}') && serde_json::from_str::<serde_json::Value>(t).is_ok() {
                            jsonl_lines.push(t.to_string());
                            break;
                        }
                    }
                }
            }
        }
    }
    if jsonl_lines.is_empty() {
        return err_response(StatusCode::BAD_REQUEST, "Model did not emit valid JSONL Q&A pairs.");
    }
    let raw_content = jsonl_lines.join("\n");
    let paths = state.paths.clone();
    let ds_name = req.dataset_name.clone();
    let save_res = tokio::task::spawn_blocking(move || {
        dataset::import_dataset_from_text(&ds_name, "synthetic_rag.jsonl", &raw_content, 0.1, None, &paths)
    })
    .await;
    match save_res {
        Ok(Ok(prev)) => Json(prev).into_response(),
        Ok(Err(e)) => err_response(StatusCode::BAD_REQUEST, e),
        Err(e) => err_response(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn openai_embeddings(
    State(_state): State<Arc<AppState>>,
    Json(body): Json<serde_json::Value>,
) -> Response {
    let inputs: Vec<String> = match body.get("input") {
        Some(serde_json::Value::String(s)) => vec![s.clone()],
        Some(serde_json::Value::Array(arr)) => arr.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
        _ => Vec::new(),
    };
    let model = body.get("model").and_then(|v| v.as_str()).unwrap_or("kiln-local").to_string();
    let data: Vec<serde_json::Value> = inputs
        .into_iter()
        .enumerate()
        .map(|(i, text)| {
            let mut vec = vec![0.0f32; 64];
            for tok in text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()) {
                let mut h: u64 = 14695981039346656037;
                for b in tok.to_ascii_lowercase().bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(1099511628211);
                }
                vec[(h as usize) % 64] += 1.0;
            }
            let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for v in &mut vec {
                *v /= norm;
            }
            serde_json::json!({ "object": "embedding", "index": i, "embedding": vec })
        })
        .collect();
    Json(serde_json::json!({ "object": "list", "model": model, "data": data })).into_response()
}

async fn ollama_tags(State(state): State<Arc<AppState>>) -> Response {
    let reg = state.paths.load_registry().unwrap_or_default();
    let models: Vec<serde_json::Value> = reg
        .models
        .into_iter()
        .map(|m| serde_json::json!({ "name": m.id, "model": m.id, "size": m.size_bytes, "digest": m.sha256.unwrap_or_default(), "details": { "format": "gguf", "quantization_level": m.quant } }))
        .collect();
    Json(serde_json::json!({ "models": models })).into_response()
}

async fn ollama_show(State(state): State<Arc<AppState>>, Json(body): Json<serde_json::Value>) -> Response {
    let name = body.get("name").or_else(|| body.get("model")).and_then(|v| v.as_str()).unwrap_or("");
    let reg = state.paths.load_registry().unwrap_or_default();
    match reg.find_model(name) {
        Some(m) => Json(serde_json::json!({ "modelfile": format!("FROM {}", m.gguf_path), "details": { "format": "gguf", "quantization_level": m.quant } })).into_response(),
        None => err_response(StatusCode::NOT_FOUND, format!("Model '{name}' not found.")),
    }
}

async fn ollama_chat(State(state): State<Arc<AppState>>, mut body: Json<serde_json::Value>) -> Response {
    if let Some(obj) = body.0.as_object_mut() {
        obj.entry("stream").or_insert(serde_json::json!(false));
    }
    proxy_llama_endpoint(state, "/v1/chat/completions", body.0).await
}

async fn ollama_generate(State(state): State<Arc<AppState>>, Json(body): Json<serde_json::Value>) -> Response {
    let model = body.get("model").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let prompt = body.get("prompt").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let oai_body = serde_json::json!({ "model": model, "messages": [{"role": "user", "content": prompt}], "stream": stream });
    proxy_llama_endpoint(state, "/v1/chat/completions", oai_body).await
}
