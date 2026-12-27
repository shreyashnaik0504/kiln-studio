use crate::registry::KilnPaths;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceEntry {
    pub path: String,
    pub is_dir: bool,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceExecReq {
    pub action: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceExecRes {
    pub ok: bool,
    pub action: String,
    pub path: String,
    pub message: String,
    pub content: Option<String>,
    pub entries: Option<Vec<WorkspaceEntry>>,
}

fn is_forbidden_root(canon: &Path, paths: &KilnPaths) -> bool {
    let raw_lower = canon.to_string_lossy().to_ascii_lowercase();
    let lower = raw_lower.strip_prefix("\\\\?\\").unwrap_or(&raw_lower);
    if lower.len() <= 3 && lower.ends_with(":\\") {
        return true; // Drive root like C:\
    }
    let app_root = paths.root.canonicalize().unwrap_or_else(|_| paths.root.clone());
    if canon == app_root || canon.starts_with(&app_root) {
        return true;
    }
    for bad in [
        "c:\\windows",
        "c:\\program files",
        "c:\\program files (x86)",
        "c:\\programdata",
    ] {
        if lower == bad || lower.starts_with(&format!("{bad}\\")) {
            return true;
        }
    }
    false
}

pub fn validate_workspace_root(folder: &str, paths: &KilnPaths) -> Result<PathBuf, String> {
    let trimmed = folder.trim();
    if trimmed.is_empty() {
        return Err("Folder path cannot be empty".into());
    }
    let p = PathBuf::from(trimmed);
    if !p.exists() {
        fs::create_dir_all(&p).map_err(|e| format!("Could not create folder {}: {e}", p.display()))?;
    }
    if !p.is_dir() {
        return Err(format!("Path is not a folder: {}", p.display()));
    }
    let canon = p
        .canonicalize()
        .map_err(|e| format!("Failed resolving folder {}: {e}", p.display()))?;
    if is_forbidden_root(&canon, paths) {
        return Err("System, drive-root, and internal kiln folders cannot be assigned as a workspace.".into());
    }
    Ok(canon)
}

/// Strictly resolves a relative path inside `canon_root`, rejecting `..`, absolute paths,
/// Windows prefixes, and symlink escapes.
pub fn resolve_safe_path(canon_root: &Path, rel: &str, allow_empty: bool) -> Result<PathBuf, String> {
    let cleaned = rel.trim().trim_start_matches(['/', '\\']);
    if cleaned.is_empty() {
        return if allow_empty {
            Ok(canon_root.to_path_buf())
        } else {
            Err("File path cannot be empty".into())
        };
    }
    if cleaned.starts_with("\\\\") {
        return Err("UNC/device paths are blocked".into());
    }
    let rel_path = Path::new(cleaned);
    let mut parts: Vec<String> = Vec::new();
    for comp in rel_path.components() {
        match comp {
            Component::Normal(s) => {
                let st = s.to_string_lossy();
                if st.contains(':') {
                    return Err("Drive prefixes are blocked".into());
                }
                parts.push(st.to_string());
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("Path escapes assigned workspace folder: {rel}"));
            }
        }
    }
    if parts.is_empty() && !allow_empty {
        return Err("File path cannot be empty".into());
    }

    let mut cur = canon_root.to_path_buf();
    for part in parts {
        cur.push(part);
        if cur.exists() {
            let sym_check = cur.canonicalize().map_err(|e| e.to_string())?;
            if !sym_check.starts_with(canon_root) {
                return Err("Symlink escape outside workspace folder is blocked".into());
            }
        }
    }
    if !cur.starts_with(canon_root) {
        return Err("Path escapes workspace folder".into());
    }
    Ok(cur)
}

pub fn list_workspace_entries(canon_root: &Path, rel: &str, max_entries: usize) -> Result<Vec<WorkspaceEntry>, String> {
    let dir = resolve_safe_path(canon_root, rel, true)?;
    if !dir.is_dir() {
        return Err("Target is not a directory".into());
    }
    let mut out = Vec::new();
    collect_entries(canon_root, &dir, 0, max_entries, &mut out);
    out.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then_with(|| a.path.cmp(&b.path)));
    Ok(out)
}

fn collect_entries(root: &Path, dir: &Path, depth: usize, max: usize, out: &mut Vec<WorkspaceEntry>) {
    if depth > 3 || out.len() >= max {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    for ent in rd.flatten() {
        if out.len() >= max {
            break;
        }
        let p = ent.path();
        if let Ok(canon) = p.canonicalize() {
            if !canon.starts_with(root) {
                continue;
            }
        }
        let Ok(meta) = ent.metadata() else { continue };
        let rel = p.strip_prefix(root).unwrap_or(&p).to_string_lossy().replace('\\', "/");
        let is_dir = meta.is_dir();
        out.push(WorkspaceEntry {
            path: rel,
            is_dir,
            size_bytes: if is_dir { 0 } else { meta.len() },
        });
        if is_dir {
            let name = ent.file_name().to_string_lossy().to_ascii_lowercase();
            if !matches!(name.as_str(), "node_modules" | "target" | ".git" | ".venv") {
                collect_entries(root, &p, depth + 1, max, out);
            }
        }
    }
}

pub fn exec_workspace_action(canon_root: &Path, req: &WorkspaceExecReq) -> Result<WorkspaceExecRes, String> {
    let act = req.action.trim().to_ascii_lowercase();
    match act.as_str() {
        "list_dir" | "list" => {
            let entries = list_workspace_entries(canon_root, &req.path, 200)?;
            Ok(WorkspaceExecRes {
                ok: true,
                action: "list_dir".into(),
                path: req.path.clone(),
                message: format!("Listed {} items", entries.len()),
                content: None,
                entries: Some(entries),
            })
        }
        "read_file" | "read" => {
            let target = resolve_safe_path(canon_root, &req.path, false)?;
            if !target.is_file() {
                return Err(format!("File not found: {}", req.path));
            }
            let text = fs::read_to_string(&target).map_err(|e| format!("Read failed: {e}"))?;
            let capped: String = text.chars().take(65536).collect();
            Ok(WorkspaceExecRes {
                ok: true,
                action: "read_file".into(),
                path: req.path.clone(),
                message: format!("Read {} ({} bytes)", req.path, text.len()),
                content: Some(capped),
                entries: None,
            })
        }
        "write_file" | "write" | "create_file" => {
            let target = resolve_safe_path(canon_root, &req.path, false)?;
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).map_err(|e| format!("Create parent dir failed: {e}"))?;
            }
            fs::write(&target, req.content.as_bytes()).map_err(|e| format!("Write failed: {e}"))?;
            Ok(WorkspaceExecRes {
                ok: true,
                action: "write_file".into(),
                path: req.path.clone(),
                message: format!("Wrote {} ({} bytes)", req.path, req.content.len()),
                content: None,
                entries: None,
            })
        }
        "mkdir" | "create_dir" => {
            let target = resolve_safe_path(canon_root, &req.path, false)?;
            fs::create_dir_all(&target).map_err(|e| format!("mkdir failed: {e}"))?;
            Ok(WorkspaceExecRes {
                ok: true,
                action: "mkdir".into(),
                path: req.path.clone(),
                message: format!("Created folder {}", req.path),
                content: None,
                entries: None,
            })
        }
        "delete_file" | "delete" => {
            let target = resolve_safe_path(canon_root, &req.path, false)?;
            if target == canon_root {
                return Err("Cannot delete workspace root".into());
            }
            if target.is_file() {
                fs::remove_file(&target).map_err(|e| format!("Delete failed: {e}"))?;
            } else {
                return Err(format!("File not found: {}", req.path));
            }
            Ok(WorkspaceExecRes {
                ok: true,
                action: "delete_file".into(),
                path: req.path.clone(),
                message: format!("Deleted {}", req.path),
                content: None,
                entries: None,
            })
        }
        _ => Err(format!("Unsupported workspace action: {}", req.action)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_paths(suffix: &str) -> KilnPaths {
        let base = std::env::temp_dir().join(format!("kiln_ws_test_{suffix}"));
        let _ = fs::remove_dir_all(&base);
        KilnPaths {
            root: base.join("app_data"),
            models_dir: base.join("app_data/models"),
            adapters_dir: base.join("app_data/adapters"),
            datasets_dir: base.join("app_data/datasets"),
            exports_dir: base.join("app_data/exports"),
            runtime_dir: base.join("app_data/runtime"),
            logs_dir: base.join("app_data/logs"),
            registry_file: base.join("app_data/registry.json"),
        }
    }

    #[test]
    fn creates_and_reads_files_strictly_inside_assigned_folder() {
        let paths = test_paths("ok");
        let ws = std::env::temp_dir().join("kiln_ws_sandbox_ok");
        let _ = fs::remove_dir_all(&ws);
        let canon = validate_workspace_root(ws.to_str().unwrap(), &paths).unwrap();

        let w = exec_workspace_action(
            &canon,
            &WorkspaceExecReq {
                action: "write_file".into(),
                path: "notes/hello.txt".into(),
                content: "Hello from kiln".into(),
            },
        )
        .unwrap();
        assert!(w.ok);

        let r = exec_workspace_action(
            &canon,
            &WorkspaceExecReq {
                action: "read_file".into(),
                path: "notes/hello.txt".into(),
                content: String::new(),
            },
        )
        .unwrap();
        assert_eq!(r.content.as_deref(), Some("Hello from kiln"));

        // Traversal and drive-escape must fail
        assert!(resolve_safe_path(&canon, "../escape.txt", false).is_err());
        assert!(resolve_safe_path(&canon, "C:\\Windows\\win.ini", false).is_err());
        assert!(validate_workspace_root("C:\\Windows", &paths).is_err());

        let _ = fs::remove_dir_all(&ws);
        let _ = fs::remove_dir_all(&paths.root);
    }
}
