use crate::hardware::HardwareProfile;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct CatalogModel {
    pub id: &'static str,
    pub family: &'static str,
    pub params_b: f64,
    pub default_quant: &'static str,
    pub hf_repo_gguf: &'static str,
    pub hf_repo_base: &'static str,
    pub disk_gb: f64,
    pub infer_vram_gb: f64,
    pub qlora_vram_gb: f64,
    pub specialty: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub enum FitStatus {
    GpuFast,
    GpuTight,
    CpuFallback,
    TooLarge,
    CheckRepo,
}

impl FitStatus {
    pub fn label(&self) -> &'static str {
        match self {
            FitStatus::GpuFast => "GPU Fast",
            FitStatus::GpuTight => "GPU Tight (Short Ctx)",
            FitStatus::CpuFallback => "CPU Fallback",
            FitStatus::TooLarge => "Too Large",
            FitStatus::CheckRepo => "Inspect Size",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub enum TrainStatus {
    LocalFast,
    LocalGradCheckpoint,
    CpuTinyOnly,
    NeedsCloudOrMoreVram,
}

impl TrainStatus {
    pub fn label(&self) -> &'static str {
        match self {
            TrainStatus::LocalFast => "QLoRA Fast",
            TrainStatus::LocalGradCheckpoint => "QLoRA (Grad Ckpt + Batch=1)",
            TrainStatus::CpuTinyOnly => "CPU Tiny Test Only",
            TrainStatus::NeedsCloudOrMoreVram => "Needs >8GB VRAM",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct EvaluatedModel {
    pub model: CatalogModel,
    pub inference_fit: FitStatus,
    pub training_fit: TrainStatus,
    pub disk_ok: bool,
}

pub fn starter_catalog() -> Vec<CatalogModel> {
    vec![
        CatalogModel {
            id: "smollm2:360m",
            family: "SmolLM2",
            params_b: 0.36,
            default_quant: "Q8_0",
            hf_repo_gguf: "bartowski/SmolLM2-360M-Instruct-GGUF",
            hf_repo_base: "HuggingFaceTB/SmolLM2-360M-Instruct",
            disk_gb: 0.4,
            infer_vram_gb: 0.6,
            qlora_vram_gb: 1.8,
            specialty: "Ultra-fast LoRA pipeline smoke testing (even on CPU)",
        },
        CatalogModel {
            id: "qwen2.5:0.5b",
            family: "Qwen 2.5",
            params_b: 0.5,
            default_quant: "Q8_0",
            hf_repo_gguf: "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            hf_repo_base: "Qwen/Qwen2.5-0.5B-Instruct",
            disk_gb: 0.55,
            infer_vram_gb: 0.8,
            qlora_vram_gb: 2.1,
            specialty: "Instant LoRA experiments, structured JSON & routing",
        },
        CatalogModel {
            id: "llama3.2:1b",
            family: "Llama 3.2",
            params_b: 1.0,
            default_quant: "Q6_K",
            hf_repo_gguf: "bartowski/Llama-3.2-1B-Instruct-GGUF",
            hf_repo_base: "meta-llama/Llama-3.2-1B-Instruct",
            disk_gb: 1.1,
            infer_vram_gb: 1.5,
            qlora_vram_gb: 3.1,
            specialty: "Lightweight mobile/edge assistant & fast LoRA tuning",
        },
        CatalogModel {
            id: "qwen2.5:1.5b",
            family: "Qwen 2.5",
            params_b: 1.5,
            default_quant: "Q4_K_M",
            hf_repo_gguf: "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            hf_repo_base: "Qwen/Qwen2.5-1.5B-Instruct",
            disk_gb: 1.1,
            infer_vram_gb: 1.6,
            qlora_vram_gb: 3.6,
            specialty: "Great speed-to-IQ ratio for custom LoRA chatbots",
        },
        CatalogModel {
            id: "gemma2:2b",
            family: "Gemma 2",
            params_b: 2.6,
            default_quant: "Q4_K_M",
            hf_repo_gguf: "bartowski/gemma-2-2b-it-GGUF",
            hf_repo_base: "google/gemma-2-2b-it",
            disk_gb: 1.7,
            infer_vram_gb: 2.3,
            qlora_vram_gb: 4.5,
            specialty: "Crisp writing & reasoning in small footprint",
        },
        CatalogModel {
            id: "llama3.2:3b",
            family: "Llama 3.2",
            params_b: 3.0,
            default_quant: "Q4_K_M",
            hf_repo_gguf: "bartowski/Llama-3.2-3B-Instruct-GGUF",
            hf_repo_base: "meta-llama/Llama-3.2-3B-Instruct",
            disk_gb: 2.0,
            infer_vram_gb: 2.7,
            qlora_vram_gb: 5.0,
            specialty: "Sweet spot for RTX 5060 8GB QLoRA fine-tuning",
        },
        CatalogModel {
            id: "qwen2.5:3b",
            family: "Qwen 2.5",
            params_b: 3.0,
            default_quant: "Q4_K_M",
            hf_repo_gguf: "Qwen/Qwen2.5-3B-Instruct-GGUF",
            hf_repo_base: "Qwen/Qwen2.5-3B-Instruct",
            disk_gb: 2.1,
            infer_vram_gb: 2.8,
            qlora_vram_gb: 5.1,
            specialty: "Best all-rounder 3B model for coding + LoRA tuning",
        },
        CatalogModel {
            id: "phi3.5:3.8b",
            family: "Phi 3.5",
            params_b: 3.8,
            default_quant: "Q4_K_M",
            hf_repo_gguf: "bartowski/Phi-3.5-mini-instruct-GGUF",
            hf_repo_base: "microsoft/Phi-3.5-mini-instruct",
            disk_gb: 2.4,
            infer_vram_gb: 3.2,
            qlora_vram_gb: 5.8,
            specialty: "Strong STEM/math reasoning for compact 8GB GPUs",
        },
        CatalogModel {
            id: "qwen2.5-coder:7b",
            family: "Qwen 2.5 Coder",
            params_b: 7.6,
            default_quant: "Q4_K_M",
            hf_repo_gguf: "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
            hf_repo_base: "Qwen/Qwen2.5-Coder-7B-Instruct",
            disk_gb: 4.7,
            infer_vram_gb: 5.6,
            qlora_vram_gb: 7.3,
            specialty: "Top local coding assistant; tight QLoRA fits 8GB VRAM",
        },
        CatalogModel {
            id: "llama3.1:8b",
            family: "Llama 3.1",
            params_b: 8.0,
            default_quant: "Q4_K_M",
            hf_repo_gguf: "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
            hf_repo_base: "meta-llama/Meta-Llama-3.1-8B-Instruct",
            disk_gb: 4.9,
            infer_vram_gb: 5.9,
            qlora_vram_gb: 7.6,
            specialty: "Flagship 8B general chat; QLoRA needs grad checkpointing",
        },
        CatalogModel {
            id: "deepseek-r1:8b",
            family: "DeepSeek R1 Distill",
            params_b: 8.0,
            default_quant: "Q4_K_M",
            hf_repo_gguf: "bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF",
            hf_repo_base: "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
            disk_gb: 4.9,
            infer_vram_gb: 5.9,
            qlora_vram_gb: 7.6,
            specialty: "Step-by-step chain-of-thought math & logic reasoning",
        },
        CatalogModel {
            id: "qwen2.5:14b",
            family: "Qwen 2.5",
            params_b: 14.7,
            default_quant: "Q4_K_M",
            hf_repo_gguf: "Qwen/Qwen2.5-14B-Instruct-GGUF",
            hf_repo_base: "Qwen/Qwen2.5-14B-Instruct",
            disk_gb: 9.0,
            infer_vram_gb: 10.2,
            qlora_vram_gb: 13.5,
            specialty: "High-IQ 14B model (partial CPU offload on 8GB VRAM)",
        },
    ]
}

pub fn evaluate_hardware_fit(
    params_b: f64,
    infer_vram_gb: f64,
    qlora_vram_gb: f64,
    disk_gb: f64,
    hw: &HardwareProfile,
) -> (FitStatus, TrainStatus, bool) {
    let vram_budget = hw.safe_vram_budget_gb();
    let vram_total = hw.active_vram_gb();
    let ram_budget = hw.safe_ram_budget_gb();

    let inference_fit = if vram_total > 0.0 {
        if infer_vram_gb <= vram_budget {
            FitStatus::GpuFast
        } else if infer_vram_gb <= vram_total + 0.5 && infer_vram_gb <= ram_budget {
            FitStatus::GpuTight
        } else if infer_vram_gb <= ram_budget {
            FitStatus::CpuFallback
        } else {
            FitStatus::TooLarge
        }
    } else if infer_vram_gb <= ram_budget {
        FitStatus::CpuFallback
    } else {
        FitStatus::TooLarge
    };

    let training_fit = if vram_total > 0.0 {
        if qlora_vram_gb <= vram_budget {
            TrainStatus::LocalFast
        } else if qlora_vram_gb <= vram_total - 0.1 {
            TrainStatus::LocalGradCheckpoint
        } else {
            TrainStatus::NeedsCloudOrMoreVram
        }
    } else if params_b <= 0.6 && qlora_vram_gb <= ram_budget {
        TrainStatus::CpuTinyOnly
    } else {
        TrainStatus::NeedsCloudOrMoreVram
    };

    let disk_ok = hw.disk_free_gb >= disk_gb + 2.0;
    (inference_fit, training_fit, disk_ok)
}

pub fn evaluate_catalog(hw: &HardwareProfile) -> Vec<EvaluatedModel> {
    starter_catalog()
        .into_iter()
        .map(|model| {
            let (inference_fit, training_fit, disk_ok) = evaluate_hardware_fit(
                model.params_b,
                model.infer_vram_gb,
                model.qlora_vram_gb,
                model.disk_gb,
                hw,
            );

            EvaluatedModel {
                model,
                inference_fit,
                training_fit,
                disk_ok,
            }
        })
        .collect()
}
