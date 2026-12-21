use crate::registry::KilnPaths;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeCollection {
    pub name: String,
    pub source_folder: Option<String>,
    pub file_count: usize,
    pub chunk_count: usize,
    pub total_chars: usize,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredKnowledgeIndex {
    pub meta: KnowledgeCollection,
    pub chunks: Vec<RagChunk>,
}

const SUPPORTED_EXTS: &[&str] = &[
    "pdf", "txt", "md", "rs", "py", "js", "ts", "tsx", "jsx", "json", "toml", "yaml", "yml",
    "csv", "c", "cpp", "h", "hpp", "java", "go", "html", "css", "sql", "log",
];

pub fn knowledge_root(paths: &KilnPaths) -> PathBuf {
    paths.root.join("knowledge")
}

pub fn sanitize_collection_name(raw: &str) -> Result<String, String> {
    let cleaned: String = raw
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
    let trimmed = cleaned.trim_matches('-').to_string();
    if trimmed.is_empty() {
        return Err("Provide a valid collection name (letters, numbers, - or _).".into());
    }
    Ok(trimmed)
}

pub fn list_knowledge_collections(paths: &KilnPaths) -> Result<Vec<KnowledgeCollection>, String> {
    let root = knowledge_root(paths);
    if !root.exists() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in fs::read_dir(&root).map_err(|e| format!("Failed reading knowledge dir: {e}"))? {
        let Ok(ent) = entry else { continue };
        if ent.file_type().map(|t| t.is_symlink()).unwrap_or(true) {
            continue;
        }
        let path = ent.path();
        if path.extension().and_then(|s| s.to_str()) == Some("json") {
            if let Ok(raw) = fs::read_to_string(&path) {
                if let Ok(idx) = serde_json::from_str::<StoredKnowledgeIndex>(&raw) {
                    out.push(idx.meta);
                }
            }
        }
    }
    out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    Ok(out)
}

pub fn index_folder_collection(
    raw_name: &str,
    folder_path: &str,
    paths: &KilnPaths,
) -> Result<KnowledgeCollection, String> {
    let name = sanitize_collection_name(raw_name)?;
    let raw_dir = Path::new(folder_path.trim().trim_matches('"'));
    if !raw_dir.is_dir() {
        return Err(format!("Folder does not exist: {}", raw_dir.display()));
    }
    let dir = raw_dir
        .canonicalize()
        .map_err(|e| format!("Cannot resolve folder path: {e}"))?;
    if is_sensitive_system_dir(&dir) {
        return Err("Refusing to index sensitive system or credential directories.".into());
    }

    let mut files = Vec::new();
    collect_files_recursive(&dir, &dir, &mut files, 180)?;
    if files.is_empty() {
        return Err("No readable PDF/code/markdown/text documents found inside that folder.".into());
    }

    save_indexed_collection(&name, Some(dir.display().to_string()), files, paths)
}

fn is_sensitive_system_dir(dir: &Path) -> bool {
    let norm = dir.to_string_lossy().to_ascii_lowercase().replace('/', "\\");
    let blocked = [
        "\\windows",
        "\\program files",
        "\\program files (x86)",
        "\\.ssh",
        "\\.aws",
        "\\.gnupg",
        "\\appdata\\local\\google",
        "\\appdata\\local\\microsoft",
        "\\appdata\\roaming",
        "/etc",
        "/root/.ssh",
    ];
    blocked.iter().any(|b| norm.contains(b))
}

pub fn index_uploaded_collection(
    raw_name: &str,
    files: Vec<(String, Vec<u8>)>,
    paths: &KilnPaths,
) -> Result<KnowledgeCollection, String> {
    let name = sanitize_collection_name(raw_name)?;
    if files.is_empty() {
        return Err("No files provided for knowledge collection.".into());
    }
    save_indexed_collection(&name, None, files, paths)
}

fn save_indexed_collection(
    name: &str,
    source_folder: Option<String>,
    files: Vec<(String, Vec<u8>)>,
    paths: &KilnPaths,
) -> Result<KnowledgeCollection, String> {
    let mut all_chunks = Vec::new();
    let mut file_count = 0usize;
    let mut total_chars = 0usize;

    for (rel_name, bytes) in files {
        if let Ok(text) = extract_document_text(&rel_name, &bytes) {
            if text.trim().is_empty() {
                continue;
            }
            total_chars += text.len();
            file_count += 1;
            all_chunks.extend(chunk_text(&rel_name, &text));
        }
    }

    if all_chunks.is_empty() {
        return Err("Could not extract any indexable text from the supplied files.".into());
    }

    let meta = KnowledgeCollection {
        name: name.to_string(),
        source_folder,
        file_count,
        chunk_count: all_chunks.len(),
        total_chars,
        updated_at: Utc::now().to_rfc3339(),
    };
    let stored = StoredKnowledgeIndex {
        meta: meta.clone(),
        chunks: all_chunks,
    };

    let root = knowledge_root(paths);
    fs::create_dir_all(&root).map_err(|e| format!("Failed creating knowledge dir: {e}"))?;
    let out_file = root.join(format!("{name}.json"));
    let json = serde_json::to_string(&stored).map_err(|e| format!("Serialize error: {e}"))?;
    fs::write(&out_file, json).map_err(|e| format!("Failed saving knowledge index: {e}"))?;
    Ok(meta)
}

pub fn query_knowledge_collection(
    raw_name: &str,
    query: &str,
    max_chunks: usize,
    paths: &KilnPaths,
) -> Result<Vec<RagChunk>, String> {
    let name = sanitize_collection_name(raw_name)?;
    let path = knowledge_root(paths).join(format!("{name}.json"));
    let raw = fs::read_to_string(&path)
        .map_err(|_| format!("Knowledge collection '{name}' not found."))?;
    let stored: StoredKnowledgeIndex =
        serde_json::from_str(&raw).map_err(|e| format!("Corrupt knowledge index: {e}"))?;
    Ok(select_relevant_chunks(&stored.chunks, query, max_chunks.clamp(1, 10))
        .into_iter()
        .cloned()
        .collect())
}

pub fn delete_knowledge_collection(raw_name: &str, paths: &KilnPaths) -> Result<(), String> {
    let name = sanitize_collection_name(raw_name)?;
    let path = knowledge_root(paths).join(format!("{name}.json"));
    if path.exists() {
        fs::remove_file(&path).map_err(|e| format!("Failed deleting collection: {e}"))?;
    }
    Ok(())
}

fn collect_files_recursive(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, Vec<u8>)>,
    cap: usize,
) -> Result<(), String> {
    if out.len() >= cap {
        return Ok(());
    }
    let entries = fs::read_dir(dir).map_err(|e| format!("Read dir error: {e}"))?;
    for entry in entries {
        if out.len() >= cap {
            break;
        }
        let Ok(ent) = entry else { continue };
        if ent.file_type().map(|t| t.is_symlink()).unwrap_or(true) {
            continue;
        }
        let path = ent.path();
        let fname = ent.file_name().to_string_lossy().to_string();
        if path.is_dir() {
            if matches!(
                fname.as_str(),
                ".git" | "node_modules" | "target" | ".venv" | "venv" | "__pycache__" | "dist"
            ) {
                continue;
            }
            let _ = collect_files_recursive(root, &path, out, cap);
        } else if path.is_file() {
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            if !SUPPORTED_EXTS.contains(&ext.as_str()) {
                continue;
            }
            if let Ok(meta) = fs::metadata(&path) {
                if meta.len() == 0 || meta.len() > 5 * 1024 * 1024 {
                    continue;
                }
            }
            if let Ok(bytes) = fs::read(&path) {
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .replace('\\', "/");
                out.push((rel, bytes));
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagChunk {
    pub source: String,
    pub index: usize,
    pub text: String,
}

pub fn extract_document_text(filename: &str, bytes: &[u8]) -> Result<String, String> {
    let lower = filename.to_ascii_lowercase();
    if lower.ends_with(".pdf") {
        pdf_extract::extract_text_from_mem(bytes)
            .map_err(|e| format!("Failed extracting PDF text from '{filename}': {e}"))
    } else {
        Ok(String::from_utf8_lossy(bytes).to_string())
    }
}

pub struct StructuredChunk {
    pub chunk_index: usize,
    pub page_num: Option<usize>,
    pub offset_start: usize,
    pub offset_end: usize,
    pub text: String,
}

/// Structure-aware chunking: splits by headings/blank lines/code fences with overlap and tracks offsets.
pub fn chunk_structured_text(raw_text: &str) -> Vec<StructuredChunk> {
    let normalized = raw_text.replace("\r\n", "\n");
    let mut blocks: Vec<(usize, usize, String)> = Vec::new();
    let mut start = 0usize;
    let mut cur = String::new();
    let mut in_code = false;

    for line in normalized.split_inclusive('\n') {
        let trim = line.trim();
        if trim.starts_with("```") {
            in_code = !in_code;
        }
        let is_heading = !in_code && (trim.starts_with("# ") || trim.starts_with("## ") || trim.starts_with("### "));
        let is_blank = !in_code && trim.is_empty();

        if (is_heading || (is_blank && cur.len() > 450)) && !cur.trim().is_empty() {
            let end = start + cur.len();
            blocks.push((start, end, cur.trim().to_string()));
            start = end;
            cur.clear();
        }
        cur.push_str(line);
        if cur.len() >= 1100 && !in_code {
            let end = start + cur.len();
            blocks.push((start, end, cur.trim().to_string()));
            let tail: String = cur.chars().rev().take(120).collect::<Vec<_>>().into_iter().rev().collect();
            start = end.saturating_sub(tail.len());
            cur = tail;
        }
    }
    if !cur.trim().is_empty() {
        blocks.push((start, start + cur.len(), cur.trim().to_string()));
    }

    blocks
        .into_iter()
        .enumerate()
        .map(|(i, (s, e, text))| StructuredChunk {
            chunk_index: i,
            page_num: Some((s / 2400) + 1),
            offset_start: s,
            offset_end: e,
            text,
        })
        .collect()
}

pub fn chunk_text(source: &str, raw_text: &str) -> Vec<RagChunk> {
    let normalized = raw_text.replace("\r\n", "\n");
    let mut chunks = Vec::new();
    let mut cur = String::new();
    let target_chars = 950;

    for line in normalized.lines() {
        let trimmed = line.trim_end();
        if cur.len() + trimmed.len() + 1 > target_chars && !cur.trim().is_empty() {
            chunks.push(RagChunk {
                source: source.to_string(),
                index: chunks.len(),
                text: cur.trim().to_string(),
            });
            // Keep brief 120-char overlap tail for sentence continuity
            let overlap: String = cur.chars().rev().take(120).collect::<Vec<_>>().into_iter().rev().collect();
            cur = overlap;
        }
        if !cur.is_empty() {
            cur.push('\n');
        }
        cur.push_str(trimmed);
    }

    if !cur.trim().is_empty() {
        chunks.push(RagChunk {
            source: source.to_string(),
            index: chunks.len(),
            text: cur.trim().to_string(),
        });
    }

    chunks
}

pub fn select_relevant_chunks<'a>(
    chunks: &'a [RagChunk],
    query: &str,
    max_chunks: usize,
) -> Vec<&'a RagChunk> {
    if chunks.len() <= max_chunks {
        return chunks.iter().collect();
    }

    let terms: HashSet<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .map(|w| w.to_ascii_lowercase())
        .filter(|w| w.len() >= 3)
        .collect();

    if terms.is_empty() {
        return chunks.iter().take(max_chunks).collect();
    }

    let mut scored: Vec<(usize, usize, &RagChunk)> = chunks
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let low = c.text.to_ascii_lowercase();
            let hits: usize = terms.iter().filter(|t| low.contains(t.as_str())).count();
            (hits, usize::MAX - i, c)
        })
        .collect();

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    scored.into_iter().take(max_chunks).map(|(_, _, c)| c).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_and_ranks_relevant_text() {
        let doc = "Rust ownership avoids garbage collection.\n\n".repeat(40)
            + "CUDA kernel launch uses grid and block dimensions for GPU parallelism.";
        let chunks = chunk_text("notes.txt", &doc);
        assert!(chunks.len() >= 2);
        let top = select_relevant_chunks(&chunks, "How do CUDA block dimensions work?", 2);
        assert!(top.iter().any(|c| c.text.contains("CUDA kernel")));
    }

    #[test]
    fn persists_and_queries_knowledge_collection() {
        let base = std::env::temp_dir().join("kiln_test_knowledge");
        let _ = fs::remove_dir_all(&base);
        let paths = KilnPaths {
            root: base.clone(),
            models_dir: base.join("models"),
            adapters_dir: base.join("adapters"),
            datasets_dir: base.join("datasets"),
            exports_dir: base.join("exports"),
            runtime_dir: base.join("runtime"),
            logs_dir: base.join("logs"),
            registry_file: base.join("registry.json"),
        };
        let meta = index_uploaded_collection(
            "Sem2 Notes",
            vec![("os.md".into(), b"Virtual memory uses page tables and TLB caching.".to_vec())],
            &paths,
        )
        .unwrap();
        assert_eq!(meta.name, "Sem2-Notes");
        let hits = query_knowledge_collection("Sem2 Notes", "page tables TLB", 2, &paths).unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].text.contains("TLB caching"));
        let _ = fs::remove_dir_all(&base);
    }
}
