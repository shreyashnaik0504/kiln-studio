use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize)]
pub struct KilnPaths {
    pub root: PathBuf,
    pub models_dir: PathBuf,
    pub adapters_dir: PathBuf,
    pub datasets_dir: PathBuf,
    pub exports_dir: PathBuf,
    pub runtime_dir: PathBuf,
    pub logs_dir: PathBuf,
    pub registry_file: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LocalModelRecord {
    pub id: String,
    pub gguf_path: String,
    pub quant: String,
    pub size_bytes: u64,
    pub hf_repo: String,
    #[serde(default)]
    pub filename: String,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub mmproj_path: Option<String>,
    #[serde(default)]
    pub pulled_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LocalAdapterRecord {
    pub name: String,
    pub base_model_id: String,
    #[serde(default)]
    pub base_repo: String,
    pub adapter_path: String,
    #[serde(default)]
    pub gguf_path: Option<String>,
    pub rank: u32,
    #[serde(default)]
    pub preset: String,
    #[serde(default)]
    pub dataset: String,
    #[serde(default)]
    pub final_loss: Option<f64>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LocalProfileRecord {
    pub name: String,
    pub base_model_id: String,
    #[serde(default)]
    pub lora_name: Option<String>,
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default = "default_profile_temp")]
    pub temperature: f32,
    #[serde(default = "default_profile_ctx")]
    pub ctx_size: u32,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    pub created_at: String,
}

fn default_profile_temp() -> f32 {
    0.7
}

fn default_profile_ctx() -> u32 {
    4096
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KilnRegistry {
    pub schema_version: u32,
    pub models: Vec<LocalModelRecord>,
    pub adapters: Vec<LocalAdapterRecord>,
    #[serde(default)]
    pub profiles: Vec<LocalProfileRecord>,
}

impl Default for KilnRegistry {
    fn default() -> Self {
        Self {
            schema_version: 1,
            models: Vec::new(),
            adapters: Vec::new(),
            profiles: Vec::new(),
        }
    }
}

impl KilnPaths {
    pub fn resolve() -> Self {
        let base = dirs::data_local_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("kiln");

        Self {
            models_dir: base.join("models"),
            adapters_dir: base.join("adapters"),
            datasets_dir: base.join("datasets"),
            exports_dir: base.join("exports"),
            runtime_dir: base.join("runtime"),
            logs_dir: base.join("logs"),
            registry_file: base.join("registry.json"),
            root: base,
        }
    }

    pub fn ensure_initialized(&self) -> Result<KilnRegistry, String> {
        for dir in [
            &self.root,
            &self.models_dir,
            &self.adapters_dir,
            &self.datasets_dir,
            &self.exports_dir,
            &self.runtime_dir,
            &self.logs_dir,
        ] {
            fs::create_dir_all(dir)
                .map_err(|e| format!("Failed to create directory {}: {}", dir.display(), e))?;
        }

        if !self.registry_file.exists() {
            let fresh = KilnRegistry::default();
            self.save_registry(&fresh)?;
            return Ok(fresh);
        }

        self.load_registry()
    }

    pub fn load_registry(&self) -> Result<KilnRegistry, String> {
        if !self.registry_file.exists() {
            return Ok(KilnRegistry::default());
        }
        let raw = fs::read_to_string(&self.registry_file)
            .map_err(|e| format!("Failed to read {}: {}", self.registry_file.display(), e))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("Corrupt registry {}: {}", self.registry_file.display(), e))
    }

    pub fn save_registry(&self, reg: &KilnRegistry) -> Result<(), String> {
        let raw = serde_json::to_string_pretty(reg)
            .map_err(|e| format!("Failed to serialize registry: {}", e))?;
        fs::write(&self.registry_file, raw)
            .map_err(|e| format!("Failed to write {}: {}", self.registry_file.display(), e))
    }
}

impl KilnRegistry {
    pub fn upsert_model(&mut self, record: LocalModelRecord) {
        if let Some(existing) = self.models.iter_mut().find(|m| m.id == record.id) {
            *existing = record;
        } else {
            self.models.push(record);
        }
    }

    pub fn remove_model(&mut self, model_id: &str) -> Option<LocalModelRecord> {
        let pos = self.models.iter().position(|m| m.id == model_id)?;
        Some(self.models.remove(pos))
    }

    pub fn find_model(&self, query: &str) -> Option<&LocalModelRecord> {
        let q = query.trim();
        self.models
            .iter()
            .find(|m| m.id.eq_ignore_ascii_case(q) || m.hf_repo.eq_ignore_ascii_case(q))
    }

    pub fn find_adapter(&self, name: &str) -> Option<&LocalAdapterRecord> {
        let q = name.trim();
        self.adapters.iter().find(|a| a.name.eq_ignore_ascii_case(q))
    }

    pub fn upsert_adapter(&mut self, record: LocalAdapterRecord) {
        if let Some(existing) = self.adapters.iter_mut().find(|a| a.name == record.name) {
            *existing = record;
        } else {
            self.adapters.push(record);
        }
    }

    pub fn remove_adapter(&mut self, name: &str) -> Option<LocalAdapterRecord> {
        let pos = self.adapters.iter().position(|a| a.name == name)?;
        Some(self.adapters.remove(pos))
    }

    pub fn find_profile(&self, name: &str) -> Option<&LocalProfileRecord> {
        let q = name.trim();
        self.profiles.iter().find(|p| p.name.eq_ignore_ascii_case(q))
    }

    pub fn upsert_profile(&mut self, record: LocalProfileRecord) {
        if let Some(existing) = self.profiles.iter_mut().find(|p| p.name == record.name) {
            *existing = record;
        } else {
            self.profiles.push(record);
        }
    }

    pub fn remove_profile(&mut self, name: &str) -> Option<LocalProfileRecord> {
        let pos = self.profiles.iter().position(|p| p.name == name)?;
        Some(self.profiles.remove(pos))
    }
}
