use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "kiln",
    version,
    about = "kiln — Local LLM runner + built-in QLoRA fine-tuning studio",
    long_about = "Stages 1–10: Hardware diagnostics, HF GGUF puller, llama.cpp runner, OpenAI API, native Win11 Studio desktop app, Dataset Studio, QLoRA trainer, GGUF LoRA hot-swap, Export, and Benchmarks."
)]
pub struct Cli {
    /// Output machine-readable JSON instead of formatted tables
    #[arg(long, global = true)]
    pub json: bool,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Inspect CPU, RAM, SSD, NVIDIA GPU VRAM, and laptop AC/Eco power state
    Doctor,

    /// Recommend models & quantizations that fit your active hardware for inference and QLoRA training
    Recommend {
        /// Filter to models suitable for local 4-bit QLoRA training
        #[arg(long)]
        trainable_only: bool,
    },

    /// Browse the full built-in starter catalog with live hardware fit verdicts
    Catalog,

    /// Search Hugging Face Hub for GGUF models
    Search {
        /// Search query (e.g. "qwen2.5", "llama 3.2", "deepseek r1")
        query: String,

        /// Maximum number of results to display
        #[arg(long, default_value_t = 12)]
        limit: usize,
    },

    /// List available .gguf files and quantizations inside a catalog alias or Hugging Face repo
    Files {
        /// Catalog ID (e.g. "qwen2.5:3b") or Hugging Face repo (e.g. "Qwen/Qwen2.5-3B-Instruct-GGUF")
        target: String,
    },

    /// Download a GGUF model (resumable + SHA-256 verified) into your local kiln registry
    Pull {
        /// Catalog ID (e.g. "qwen2.5:0.5b") or Hugging Face repo (e.g. "bartowski/Llama-3.2-1B-Instruct-GGUF")
        target: String,

        /// Preferred quantization tag (e.g. Q4_K_M, Q5_K_M, Q8_0)
        #[arg(long)]
        quant: Option<String>,

        /// Exact GGUF filename inside the repo (overrides --quant)
        #[arg(long)]
        file: Option<String>,

        /// Re-download even if already present locally
        #[arg(long)]
        force: bool,
    },

    /// Run a local model in streaming terminal chat (or one-shot with -p)
    Run {
        /// Local model ID (e.g. "qwen2.5:0.5b") or Hugging Face repo
        target: String,

        /// One-shot prompt (skips interactive chat REPL)
        #[arg(short, long)]
        prompt: Option<String>,

        /// Custom system prompt
        #[arg(long)]
        system: Option<String>,

        /// Attach a GGUF LoRA adapter file or registered adapter name
        #[arg(long)]
        lora: Option<String>,

        /// Context window size
        #[arg(long, default_value_t = 4096)]
        ctx: u32,

        /// Sampling temperature
        #[arg(long, default_value_t = 0.7)]
        temp: f32,

        /// Maximum tokens to generate per response
        #[arg(long)]
        max_tokens: Option<u32>,

        /// Override GPU layers offloaded (-ngl). Defaults to 999 on GPU, 0 on CPU
        #[arg(long)]
        gpu_layers: Option<i32>,

        /// Runtime backend: auto, cuda, vulkan, or cpu
        #[arg(long, default_value = "auto")]
        backend: String,

        /// Automatically download the model via `kiln pull` if not present locally
        #[arg(long)]
        auto_pull: bool,
    },

    /// Start the OpenAI-compatible local API server + kiln Web Studio UI
    Serve {
        /// Host address to bind
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// TCP port to listen on
        #[arg(long, default_value_t = 11435)]
        port: u16,

        /// Default context window size for loaded models
        #[arg(long, default_value_t = 4096)]
        ctx: u32,

        /// Runtime backend: auto, cuda, vulkan, or cpu
        #[arg(long, default_value = "auto")]
        backend: String,

        /// Do not auto-open the Web Studio UI in your browser
        #[arg(long)]
        no_open: bool,
    },

    /// Launch kiln Studio as a native Windows 11 desktop app window (WebView2)
    App {
        /// Preferred local server port
        #[arg(long, default_value_t = 11435)]
        port: u16,

        /// Default context window size
        #[arg(long, default_value_t = 4096)]
        ctx: u32,

        /// Runtime backend: auto, cuda, vulkan, or cpu
        #[arg(long, default_value = "auto")]
        backend: String,
    },

    /// Benchmark a local model's load time, TTFT, tok/s, and RTX VRAM usage
    Bench {
        /// Local model ID to benchmark (omit with --history to view past results)
        target: Option<String>,

        /// Optional LoRA adapter to attach during benchmark
        #[arg(long)]
        lora: Option<String>,

        /// Number of timed inference passes
        #[arg(long, default_value_t = 3)]
        runs: usize,

        /// Max tokens generated per pass
        #[arg(long, default_value_t = 128)]
        tokens: u32,

        /// Context window size
        #[arg(long, default_value_t = 4096)]
        ctx: u32,

        /// Runtime backend: auto, cuda, vulkan, or cpu
        #[arg(long, default_value = "auto")]
        backend: String,

        /// Show saved benchmark history table
        #[arg(long)]
        history: bool,
    },

    /// Prepare, clean, deduplicate, and inspect training datasets (.csv, .json, .jsonl, .txt)
    Dataset {
        #[command(subcommand)]
        action: DatasetAction,
    },

    /// Manage the isolated Python QLoRA training environment & saved adapters
    Trainer {
        #[command(subcommand)]
        action: TrainerAction,
    },

    /// Fine-tune a 4-bit QLoRA adapter on your RTX GPU using a prepared dataset
    Train {
        /// Base model catalog ID (e.g. "qwen2.5:1.5b") or HF repo
        #[arg(long)]
        base: String,

        /// Prepared dataset name (from `kiln dataset list`)
        #[arg(long)]
        dataset: String,

        /// Name for your trained LoRA adapter
        #[arg(long)]
        name: String,

        /// Preset tuned for 8GB VRAM: fast-test, balanced, or deep
        #[arg(long, default_value = "balanced")]
        preset: String,

        /// Override number of epochs
        #[arg(long)]
        epochs: Option<f64>,

        /// Override LoRA rank (r)
        #[arg(long)]
        rank: Option<u32>,

        /// Override learning rate
        #[arg(long)]
        lr: Option<f64>,

        /// Override max sequence length
        #[arg(long)]
        max_seq_len: Option<u32>,

        /// Allow CPU fallback even on >0.6B models (slow)
        #[arg(long)]
        allow_cpu: bool,
    },

    /// Convert or inspect trained LoRA adapters
    Adapter {
        #[command(subcommand)]
        action: AdapterAction,
    },

    /// Side-by-side comparison of Base model vs Base + LoRA adapter on the same prompt
    Compare {
        /// Base model ID
        #[arg(long)]
        base: String,

        /// Registered LoRA adapter name or .gguf path
        #[arg(long)]
        lora: String,

        /// Prompt to evaluate on both Base and LoRA
        #[arg(short, long)]
        prompt: String,

        /// Optional system prompt
        #[arg(long)]
        system: Option<String>,

        /// Context size
        #[arg(long, default_value_t = 4096)]
        ctx: u32,

        /// Sampling temperature
        #[arg(long, default_value_t = 0.7)]
        temp: f32,

        /// Runtime backend: auto, cuda, vulkan, or cpu
        #[arg(long, default_value = "auto")]
        backend: String,
    },

    /// Save & manage reusable model + LoRA + system-prompt profiles
    Profile {
        #[command(subcommand)]
        action: ProfileAction,
    },

    /// Merge a trained LoRA adapter into its base model and export a standalone portable .gguf
    Export {
        /// Registered LoRA adapter name
        #[arg(long)]
        adapter: String,

        /// Target GGUF quantization (e.g. Q4_K_M, Q5_K_M, Q8_0, F16)
        #[arg(long, default_value = "Q4_K_M")]
        quant: String,

        /// Optional custom output .gguf file path
        #[arg(long)]
        out: Option<PathBuf>,

        /// Also register the exported standalone .gguf in kiln's local model list
        #[arg(long)]
        register: bool,
    },

    /// Manage the local llama.cpp inference runtime (CUDA / Vulkan / CPU)
    Runtime {
        #[command(subcommand)]
        action: RuntimeAction,
    },

    /// Remove a downloaded model from local registry and delete its GGUF file
    Rm {
        /// Local model ID (check with `kiln list`)
        model_id: String,
    },

    /// List locally downloaded models and trained LoRA adapters
    List,

    /// Initialize kiln local storage directories and registry.json
    Init,

    /// Show where kiln stores models, LoRA adapters, datasets, and config
    Paths,
}

#[derive(Subcommand, Debug)]
pub enum DatasetAction {
    /// Import, clean, deduplicate, and split a .csv/.json/.jsonl/.txt file into ChatML JSONL
    Import {
        /// Path to source file
        file: PathBuf,

        /// Dataset name inside kiln
        #[arg(long)]
        name: String,

        /// Validation split ratio (0.0 to 0.4)
        #[arg(long, default_value_t = 0.1)]
        val_ratio: f64,

        /// Optional default system prompt injected into rows lacking one
        #[arg(long)]
        system: Option<String>,
    },

    /// List all prepared datasets
    List,

    /// Preview cleaned rows and token statistics for a dataset
    Preview {
        /// Dataset name
        name: String,

        /// Number of sample rows to show
        #[arg(long, default_value_t = 3)]
        rows: usize,
    },

    /// Delete a prepared dataset
    Rm {
        /// Dataset name
        name: String,
    },
}

#[derive(Subcommand, Debug)]
pub enum TrainerAction {
    /// Create isolated trainer_venv and install CUDA PyTorch + transformers + peft + bitsandbytes
    Setup {
        /// Force CPU-only PyTorch wheel instead of CUDA 12.4
        #[arg(long)]
        cpu: bool,
    },

    /// Inspect trainer_venv readiness and installed Python ML packages
    Status,

    /// Remove a trained LoRA adapter from registry and disk
    Rm {
        /// Adapter name
        name: String,
    },
}

#[derive(Subcommand, Debug)]
pub enum AdapterAction {
    /// Convert a trained PEFT LoRA adapter into a llama.cpp-compatible adapter.gguf
    ToGguf {
        /// Registered adapter name
        name: String,
    },
}

#[derive(Subcommand, Debug)]
pub enum ProfileAction {
    /// Create or update a reusable model + LoRA + system prompt profile
    Create {
        /// Profile name (usable directly in `kiln run <name>` and API `model`)
        #[arg(long)]
        name: String,

        /// Base local model ID
        #[arg(long)]
        base: String,

        /// Optional LoRA adapter name
        #[arg(long)]
        lora: Option<String>,

        /// Default system prompt
        #[arg(long, default_value = "")]
        system: String,

        /// Default temperature
        #[arg(long, default_value_t = 0.7)]
        temp: f32,

        /// Default context window
        #[arg(long, default_value_t = 4096)]
        ctx: u32,
    },

    /// List saved profiles
    List,

    /// Remove a saved profile
    Rm {
        /// Profile name
        name: String,
    },
}

#[derive(Subcommand, Debug)]
pub enum RuntimeAction {
    /// Download and install llama.cpp runtime binaries for your GPU/CPU
    Install {
        /// Backend: auto, cuda, vulkan, or cpu
        #[arg(long, default_value = "auto")]
        backend: String,

        /// Re-download and overwrite existing runtime files
        #[arg(long)]
        force: bool,
    },

    /// Show installed llama.cpp runtime backends and versions
    Status,
}
