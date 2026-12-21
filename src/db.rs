use crate::registry::KilnPaths;
use chrono::Utc;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Cursor, Read, Write};
use std::path::PathBuf;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreadRecord {
    pub id: String,
    pub title: String,
    pub pinned: bool,
    pub model_id: Option<String>,
    pub lora_name: Option<String>,
    pub system_prompt: Option<String>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub repeat_penalty: Option<f64>,
    pub seed: Option<i64>,
    pub created_at: String,
    pub updated_at: String,
    #[serde(default)]
    pub parent_thread_id: Option<String>,
    #[serde(default)]
    pub branch_point_msg_id: Option<String>,
    #[serde(default)]
    pub branch_count: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageRecord {
    pub id: String,
    pub thread_id: String,
    pub seq: i64,
    pub role: String,
    pub content: String,
    pub meta: Option<String>,
    pub attachments_json: Option<String>,
    pub citations_json: Option<String>,
    pub created_at: String,
    #[serde(default)]
    pub inherited: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridChunkHit {
    pub id: i64,
    pub collection_name: String,
    pub source: String,
    pub chunk_index: usize,
    pub page_num: Option<usize>,
    pub offset_start: usize,
    pub offset_end: usize,
    pub text: String,
    pub score: f64,
}

pub fn db_path(paths: &KilnPaths) -> PathBuf {
    paths.root.join("kiln.db")
}

pub fn open_and_migrate(paths: &KilnPaths) -> Result<Connection, String> {
    fs::create_dir_all(&paths.root)
        .map_err(|e| format!("Failed creating data dir {}: {e}", paths.root.display()))?;

    let path = db_path(paths);
    let is_fresh = !path.exists();
    if is_fresh {
        backup_legacy_json(paths);
    }

    let conn = Connection::open(&path)
        .map_err(|e| format!("Failed opening SQLite DB {}: {e}", path.display()))?;

    conn.execute_batch(
        "
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        PRAGMA foreign_keys = ON;
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL
        );
        ",
    )
    .map_err(|e| format!("Failed initializing SQLite pragmas: {e}"))?;

    let current_ver: i64 = conn
        .query_row(
            "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
            [],
            |r| r.get(0),
        )
        .unwrap_or(0);

    if current_ver < 1 {
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS threads (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                pinned INTEGER NOT NULL DEFAULT 0,
                model_id TEXT,
                lora_name TEXT,
                system_prompt TEXT,
                temperature REAL,
                top_p REAL,
                min_p REAL,
                repeat_penalty REAL,
                seed INTEGER,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                thread_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                meta TEXT,
                attachments_json TEXT,
                citations_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(thread_id) REFERENCES threads(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_messages_thread_seq ON messages(thread_id, seq);

            CREATE TABLE IF NOT EXISTS collections (
                name TEXT PRIMARY KEY,
                source_folder TEXT,
                file_count INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                total_chars INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS collection_files (
                collection_name TEXT NOT NULL,
                rel_path TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(collection_name, rel_path),
                FOREIGN KEY(collection_name) REFERENCES collections(name) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                collection_name TEXT NOT NULL,
                source TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                page_num INTEGER,
                offset_start INTEGER NOT NULL DEFAULT 0,
                offset_end INTEGER NOT NULL DEFAULT 0,
                text TEXT NOT NULL,
                embedding_json TEXT,
                FOREIGN KEY(collection_name) REFERENCES collections(name) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_collection ON chunks(collection_name);

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                text,
                source,
                collection_name,
                content='chunks',
                content_rowid='id'
            );

            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, text, source, collection_name)
                VALUES (new.id, new.text, new.source, new.collection_name);
            END;
            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, text, source, collection_name)
                VALUES ('delete', old.id, old.text, old.source, old.collection_name);
            END;
            CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, text, source, collection_name)
                VALUES ('delete', old.id, old.text, old.source, old.collection_name);
                INSERT INTO chunks_fts(rowid, text, source, collection_name)
                VALUES (new.id, new.text, new.source, new.collection_name);
            END;
            ",
        )
        .map_err(|e| format!("Failed running migration v1: {e}"))?;

        conn.execute(
            "INSERT INTO schema_migrations(version, applied_at) VALUES (1, ?1)",
            params![Utc::now().to_rfc3339()],
        )
        .map_err(|e| format!("Failed recording migration v1: {e}"))?;
    }

    if current_ver < 2 {
        let _ = conn.execute("ALTER TABLE threads ADD COLUMN parent_thread_id TEXT", []);
        let _ = conn.execute("ALTER TABLE threads ADD COLUMN branch_point_msg_id TEXT", []);
        conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS content_blobs (
                hash TEXT PRIMARY KEY,
                raw_bytes INTEGER NOT NULL,
                compressed BLOB NOT NULL,
                ref_count INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS graph_nodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                label TEXT NOT NULL UNIQUE,
                display_label TEXT NOT NULL,
                kind TEXT NOT NULL,
                mention_count INTEGER NOT NULL DEFAULT 1,
                last_seen TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_graph_nodes_label ON graph_nodes(label);

            CREATE TABLE IF NOT EXISTS graph_edges (
                src_id INTEGER NOT NULL,
                dst_id INTEGER NOT NULL,
                rel TEXT NOT NULL,
                weight INTEGER NOT NULL DEFAULT 1,
                thread_id TEXT NOT NULL,
                PRIMARY KEY(src_id, dst_id, rel, thread_id)
            );
            CREATE INDEX IF NOT EXISTS idx_graph_edges_src ON graph_edges(src_id);
            CREATE INDEX IF NOT EXISTS idx_graph_edges_dst ON graph_edges(dst_id);

            CREATE TABLE IF NOT EXISTS thread_graph_links (
                thread_id TEXT NOT NULL,
                node_id INTEGER NOT NULL,
                snippet TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(thread_id, node_id)
            );
            ",
        )
        .map_err(|e| format!("Failed running migration v2: {e}"))?;

        conn.execute(
            "INSERT INTO schema_migrations(version, applied_at) VALUES (2, ?1)",
            params![Utc::now().to_rfc3339()],
        )
        .map_err(|e| format!("Failed recording migration v2: {e}"))?;
    }

    if current_ver < 3 {
        // Re-index all existing threads so persistent user facts (kind='fact') are extracted
        if let Ok(mut stmt) = conn.prepare("SELECT id FROM threads") {
            let tids: Vec<String> = stmt
                .query_map([], |r| r.get::<_, String>(0))
                .ok()
                .into_iter()
                .flatten()
                .filter_map(|r| r.ok())
                .collect();
            for tid in tids {
                if let Ok(msgs) = get_thread_messages(&conn, &tid) {
                    if !msgs.is_empty() {
                        let _ = index_thread_graph(&conn, &tid, &msgs);
                    }
                }
            }
        }
        conn.execute(
            "INSERT INTO schema_migrations(version, applied_at) VALUES (3, ?1)",
            params![Utc::now().to_rfc3339()],
        )
        .map_err(|e| format!("Failed recording migration v3: {e}"))?;
    }

    Ok(conn)
}

fn backup_legacy_json(paths: &KilnPaths) {
    let stamp = Utc::now().format("%Y%m%d_%H%M%S").to_string();
    let backup_dir = paths.root.join("backups").join(format!("pre_sqlite_{stamp}"));
    if paths.registry_file.is_file() {
        let _ = fs::create_dir_all(&backup_dir);
        let _ = fs::copy(&paths.registry_file, backup_dir.join("registry.json"));
    }
    let kn_dir = paths.root.join("knowledge");
    if kn_dir.is_dir() {
        if let Ok(entries) = fs::read_dir(&kn_dir) {
            for ent in entries.flatten() {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) == Some("json") {
                    let _ = fs::create_dir_all(&backup_dir);
                    if let Some(name) = p.file_name() {
                        let _ = fs::copy(&p, backup_dir.join(name));
                    }
                }
            }
        }
    }
}

pub fn prune_empty_threads(conn: &Connection) -> Result<usize, String> {
    conn.execute(
        "DELETE FROM threads
         WHERE parent_thread_id IS NULL
           AND id NOT IN (SELECT DISTINCT thread_id FROM messages)
           AND id NOT IN (SELECT DISTINCT parent_thread_id FROM threads WHERE parent_thread_id IS NOT NULL)",
        [],
    )
    .map_err(|e| format!("Failed pruning empty threads: {e}"))
}

pub fn list_threads(conn: &Connection) -> Result<Vec<ThreadRecord>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT t.id, t.title, t.pinned, t.model_id, t.lora_name, t.system_prompt,
                    t.temperature, t.top_p, t.min_p, t.repeat_penalty, t.seed,
                    t.created_at, t.updated_at, t.parent_thread_id, t.branch_point_msg_id,
                    (SELECT COUNT(*) FROM threads c WHERE c.parent_thread_id = t.id) AS branch_count
             FROM threads t ORDER BY t.pinned DESC, t.updated_at DESC",
        )
        .map_err(|e| format!("Prepare threads failed: {e}"))?;

    let rows = stmt
        .query_map([], |r| {
            Ok(ThreadRecord {
                id: r.get(0)?,
                title: r.get(1)?,
                pinned: r.get::<_, i64>(2)? != 0,
                model_id: r.get(3)?,
                lora_name: r.get(4)?,
                system_prompt: r.get(5)?,
                temperature: r.get(6)?,
                top_p: r.get(7)?,
                min_p: r.get(8)?,
                repeat_penalty: r.get(9)?,
                seed: r.get(10)?,
                created_at: r.get(11)?,
                updated_at: r.get(12)?,
                parent_thread_id: r.get(13)?,
                branch_point_msg_id: r.get(14)?,
                branch_count: r.get(15)?,
            })
        })
        .map_err(|e| format!("Query threads failed: {e}"))?;

    let mut out = Vec::new();
    for item in rows {
        out.push(item.map_err(|e| e.to_string())?);
    }
    Ok(out)
}

pub fn upsert_thread(conn: &Connection, t: &ThreadRecord) -> Result<(), String> {
    conn.execute(
        "INSERT INTO threads (id, title, pinned, model_id, lora_name, system_prompt, temperature, top_p, min_p, repeat_penalty, seed, created_at, updated_at, parent_thread_id, branch_point_msg_id)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
         ON CONFLICT(id) DO UPDATE SET
            title = excluded.title,
            pinned = excluded.pinned,
            model_id = excluded.model_id,
            lora_name = excluded.lora_name,
            system_prompt = excluded.system_prompt,
            temperature = excluded.temperature,
            top_p = excluded.top_p,
            min_p = excluded.min_p,
            repeat_penalty = excluded.repeat_penalty,
            seed = excluded.seed,
            updated_at = excluded.updated_at,
            parent_thread_id = COALESCE(threads.parent_thread_id, excluded.parent_thread_id),
            branch_point_msg_id = COALESCE(threads.branch_point_msg_id, excluded.branch_point_msg_id)",
        params![
            t.id,
            t.title,
            if t.pinned { 1i64 } else { 0i64 },
            t.model_id,
            t.lora_name,
            t.system_prompt,
            t.temperature,
            t.top_p,
            t.min_p,
            t.repeat_penalty,
            t.seed,
            t.created_at,
            t.updated_at,
            t.parent_thread_id,
            t.branch_point_msg_id
        ],
    )
    .map_err(|e| format!("Upsert thread failed: {e}"))?;
    Ok(())
}

fn compress_text_deflate(text: &str) -> Result<Vec<u8>, String> {
    let mut buf = Cursor::new(Vec::new());
    {
        let mut zw = ZipWriter::new(&mut buf);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        zw.start_file("m", opts).map_err(|e| e.to_string())?;
        zw.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
        zw.finish().map_err(|e| e.to_string())?;
    }
    Ok(buf.into_inner())
}

fn decompress_text_deflate(bytes: &[u8]) -> Result<String, String> {
    let mut za = ZipArchive::new(Cursor::new(bytes)).map_err(|e| e.to_string())?;
    let mut f = za.by_index(0).map_err(|e| e.to_string())?;
    let mut out = String::new();
    f.read_to_string(&mut out).map_err(|e| e.to_string())?;
    Ok(out)
}

fn store_or_dedup_content(conn: &Connection, text: &str, now: &str) -> String {
    if text.len() < 120 || text.starts_with("blob:") {
        return text.to_string();
    }
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    let hash = hex::encode(hasher.finalize());
    let exists: bool = conn
        .query_row("SELECT 1 FROM content_blobs WHERE hash = ?1", params![&hash], |r| r.get::<_, i64>(0))
        .is_ok();
    if exists {
        let _ = conn.execute("UPDATE content_blobs SET ref_count = ref_count + 1 WHERE hash = ?1", params![&hash]);
        return format!("blob:{hash}");
    }
    if let Ok(compressed) = compress_text_deflate(text) {
        if compressed.len() + 16 < text.len() {
            if conn.execute(
                "INSERT OR IGNORE INTO content_blobs (hash, raw_bytes, compressed, ref_count, created_at) VALUES (?1, ?2, ?3, 1, ?4)",
                params![&hash, text.len() as i64, &compressed, now],
            ).is_ok() {
                return format!("blob:{hash}");
            }
        }
    }
    text.to_string()
}

fn resolve_content(conn: &Connection, stored: &str) -> String {
    if let Some(hash) = stored.strip_prefix("blob:") {
        if let Ok(bytes) = conn.query_row(
            "SELECT compressed FROM content_blobs WHERE hash = ?1",
            params![hash],
            |r| r.get::<_, Vec<u8>>(0),
        ) {
            if let Ok(text) = decompress_text_deflate(&bytes) {
                return text;
            }
        }
    }
    stored.to_string()
}

fn get_own_thread_messages(conn: &Connection, thread_id: &str, inherited: bool) -> Result<Vec<MessageRecord>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT id, thread_id, seq, role, content, meta, attachments_json, citations_json, created_at
             FROM messages WHERE thread_id = ?1 ORDER BY seq ASC",
        )
        .map_err(|e| format!("Prepare messages failed: {e}"))?;

    let rows = stmt
        .query_map(params![thread_id], |r| {
            let raw_content: String = r.get(4)?;
            Ok(MessageRecord {
                id: r.get(0)?,
                thread_id: r.get(1)?,
                seq: r.get(2)?,
                role: r.get(3)?,
                content: raw_content,
                meta: r.get(5)?,
                attachments_json: r.get(6)?,
                citations_json: r.get(7)?,
                created_at: r.get(8)?,
                inherited,
            })
        })
        .map_err(|e| format!("Query messages failed: {e}"))?;

    let mut out = Vec::new();
    for m in rows {
        let mut msg = m.map_err(|e| e.to_string())?;
        msg.content = resolve_content(conn, &msg.content);
        out.push(msg);
    }
    Ok(out)
}

pub fn get_thread_messages(conn: &Connection, thread_id: &str) -> Result<Vec<MessageRecord>, String> {
    // Walk up ancestor branches (up to 16 levels) to share history without duplicating rows.
    let mut chain: Vec<(String, Option<String>)> = Vec::new();
    let mut cur = Some(thread_id.to_string());
    let mut seen = HashSet::new();
    while let Some(tid) = cur {
        if !seen.insert(tid.clone()) || chain.len() >= 16 {
            break;
        }
        let row: Option<(Option<String>, Option<String>)> = conn
            .query_row(
                "SELECT parent_thread_id, branch_point_msg_id FROM threads WHERE id = ?1",
                params![&tid],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .ok();
        match row {
            Some((Some(parent), bp)) => {
                chain.push((tid, None));
                cur = Some(parent);
                if let Some(last) = chain.last_mut() {
                    last.1 = bp;
                }
            }
            _ => {
                chain.push((tid, None));
                cur = None;
            }
        }
    }
    chain.reverse();

    let mut merged: Vec<MessageRecord> = Vec::new();
    for idx in 0..chain.len() {
        let (ref tid, _) = chain[idx];
        let is_inherited = idx + 1 < chain.len();
        let own = get_own_thread_messages(conn, tid, is_inherited)?;
        if is_inherited {
            let cut_id = chain[idx + 1].1.as_deref();
            for m in own {
                let is_cut = cut_id == Some(m.id.as_str());
                merged.push(m);
                if is_cut {
                    break;
                }
            }
        } else {
            merged.extend(own);
        }
    }
    for (seq, m) in merged.iter_mut().enumerate() {
        m.seq = seq as i64;
    }
    Ok(merged)
}

pub fn create_thread_branch(
    conn: &Connection,
    parent_id: &str,
    branch_msg_id: &str,
    custom_title: Option<&str>,
) -> Result<ThreadRecord, String> {
    let parent: ThreadRecord = conn
        .query_row(
            "SELECT id, title, pinned, model_id, lora_name, system_prompt, temperature, top_p, min_p, repeat_penalty, seed, created_at, updated_at, parent_thread_id, branch_point_msg_id, 0
             FROM threads WHERE id = ?1",
            params![parent_id],
            |r| {
                Ok(ThreadRecord {
                    id: r.get(0)?,
                    title: r.get(1)?,
                    pinned: r.get::<_, i64>(2)? != 0,
                    model_id: r.get(3)?,
                    lora_name: r.get(4)?,
                    system_prompt: r.get(5)?,
                    temperature: r.get(6)?,
                    top_p: r.get(7)?,
                    min_p: r.get(8)?,
                    repeat_penalty: r.get(9)?,
                    seed: r.get(10)?,
                    created_at: r.get(11)?,
                    updated_at: r.get(12)?,
                    parent_thread_id: r.get(13)?,
                    branch_point_msg_id: r.get(14)?,
                    branch_count: 0,
                })
            },
        )
        .map_err(|e| format!("Parent thread not found: {e}"))?;

    let now = Utc::now().to_rfc3339();
    let new_id = format!("br_{}_{:04x}", Utc::now().timestamp_millis(), rand::random::<u16>());
    let title = custom_title
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("{} (Branch)", parent.title.chars().take(36).collect::<String>()));

    let branch = ThreadRecord {
        id: new_id,
        title,
        pinned: false,
        model_id: parent.model_id,
        lora_name: parent.lora_name,
        system_prompt: parent.system_prompt,
        temperature: parent.temperature,
        top_p: parent.top_p,
        min_p: parent.min_p,
        repeat_penalty: parent.repeat_penalty,
        seed: parent.seed,
        created_at: now.clone(),
        updated_at: now,
        parent_thread_id: Some(parent_id.to_string()),
        branch_point_msg_id: Some(branch_msg_id.to_string()),
        branch_count: 0,
    };
    upsert_thread(conn, &branch)?;
    Ok(branch)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreadTreeInfo {
    pub current: ThreadRecord,
    pub parent: Option<ThreadRecord>,
    pub siblings: Vec<ThreadRecord>,
    pub children: Vec<ThreadRecord>,
}

pub fn get_thread_tree(conn: &Connection, thread_id: &str) -> Result<ThreadTreeInfo, String> {
    let all = list_threads(conn)?;
    let current = all
        .iter()
        .find(|t| t.id == thread_id)
        .cloned()
        .ok_or_else(|| format!("Thread '{thread_id}' not found"))?;
    let parent = current
        .parent_thread_id
        .as_ref()
        .and_then(|pid| all.iter().find(|t| &t.id == pid).cloned());
    let siblings = match &current.parent_thread_id {
        Some(pid) => all
            .iter()
            .filter(|t| t.parent_thread_id.as_ref() == Some(pid) && t.id != current.id)
            .cloned()
            .collect(),
        None => Vec::new(),
    };
    let children = all
        .iter()
        .filter(|t| t.parent_thread_id.as_deref() == Some(&current.id))
        .cloned()
        .collect();
    Ok(ThreadTreeInfo {
        current,
        parent,
        siblings,
        children,
    })
}

pub fn replace_thread_messages(
    conn: &Connection,
    thread_id: &str,
    msgs: &[MessageRecord],
) -> Result<(), String> {
    let now = Utc::now().to_rfc3339();
    let tx = conn.unchecked_transaction().map_err(|e| e.to_string())?;
    tx.execute("DELETE FROM messages WHERE thread_id = ?1", params![thread_id])
        .map_err(|e| e.to_string())?;
    let mut own_seq = 0i64;
    for m in msgs.iter() {
        if m.inherited {
            continue;
        }
        let stored_content = store_or_dedup_content(&tx, &m.content, &now);
        tx.execute(
            "INSERT INTO messages (id, thread_id, seq, role, content, meta, attachments_json, citations_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                m.id,
                thread_id,
                own_seq,
                m.role,
                stored_content,
                m.meta,
                m.attachments_json,
                m.citations_json,
                m.created_at
            ],
        )
        .map_err(|e| e.to_string())?;
        own_seq += 1;
    }
    tx.commit().map_err(|e| e.to_string())?;
    let _ = index_thread_graph(conn, thread_id, msgs);
    Ok(())
}

pub fn delete_thread(conn: &Connection, thread_id: &str) -> Result<(), String> {
    conn.execute("DELETE FROM graph_edges WHERE thread_id = ?1", params![thread_id])
        .map_err(|e| format!("Delete graph edges failed: {e}"))?;
    conn.execute("DELETE FROM thread_graph_links WHERE thread_id = ?1", params![thread_id])
        .map_err(|e| format!("Delete graph links failed: {e}"))?;
    conn.execute("DELETE FROM threads WHERE id = ?1", params![thread_id])
        .map_err(|e| format!("Delete thread failed: {e}"))?;
    Ok(())
}

fn extract_concepts(text: &str) -> Vec<(String, String, &'static str)> {
    const STOP: &[&str] = &[
        "this", "that", "with", "from", "have", "will", "your", "what", "when", "where", "which",
        "about", "would", "could", "should", "there", "their", "these", "those", "please", "make",
        "need", "want", "like", "just", "very", "also", "some", "more", "than", "then", "into",
        "using", "used", "code", "file", "here", "does", "work", "sure", "okay", "good",
    ];
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '.') {
        let w = raw.trim_matches(|c: char| c == '.' || c == '-' || c == '_');
        if w.len() < 3 || w.len() > 36 || w.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let lower = w.to_ascii_lowercase();
        if STOP.contains(&lower.as_str()) {
            continue;
        }
        let is_tech = w.contains('_')
            || w.contains('.')
            || w.chars().any(|c| c.is_ascii_uppercase())
            || matches!(
                lower.as_str(),
                "rust" | "python" | "cuda" | "vram" | "qlora" | "lora" | "gguf" | "sqlite"
                    | "rag" | "benchmark" | "llama" | "qwen" | "gemma" | "api" | "ollama"
                    | "graph" | "branch" | "shader" | "webgl" | "html" | "css" | "javascript"
            );
        if !is_tech && w.len() < 5 {
            continue;
        }
        if seen.insert(lower.clone()) {
            let kind = if is_tech { "tech" } else { "topic" };
            out.push((lower, w.to_string(), kind));
            if out.len() >= 12 {
                break;
            }
        }
    }
    out
}

fn extract_user_facts(text: &str) -> Vec<(String, String)> {
    let lower = text.to_ascii_lowercase();
    let mut facts = Vec::new();
    let clean_tail = |start_idx: usize, max_words: usize| -> String {
        text[start_idx..]
            .split(|c: char| matches!(c, '\n' | '.' | ',' | ';' | '!' | '?'))
            .next()
            .unwrap_or("")
            .split_whitespace()
            .take(max_words)
            .collect::<Vec<_>>()
            .join(" ")
            .trim()
            .to_string()
    };

    for pat in ["my name is ", "call me ", "i am named ", "name is "] {
        if let Some(pos) = lower.find(pat) {
            let val = clean_tail(pos + pat.len(), 4);
            if !val.is_empty() && !matches!(val.to_ascii_lowercase().as_str(), "what" | "who" | "not") {
                facts.push(("fact:user_name".to_string(), format!("User's name is {val}")));
                break;
            }
        }
    }
    for pat in ["my gpu is ", "my laptop has ", "my pc has ", "i have an ", "i have a "] {
        if let Some(pos) = lower.find(pat) {
            let val = clean_tail(pos + pat.len(), 10);
            if val.len() >= 3 {
                facts.push(("fact:hardware".to_string(), format!("User hardware: {val}")));
                break;
            }
        }
    }
    for pat in ["i live in ", "i am from ", "i'm from "] {
        if let Some(pos) = lower.find(pat) {
            let val = clean_tail(pos + pat.len(), 5);
            if val.len() >= 2 {
                facts.push(("fact:location".to_string(), format!("User location: {val}")));
                break;
            }
        }
    }
    for pat in ["i am studying ", "i study ", "i work on ", "i am building ", "i'm building "] {
        if let Some(pos) = lower.find(pat) {
            let val = clean_tail(pos + pat.len(), 10);
            if val.len() >= 3 {
                facts.push(("fact:project".to_string(), format!("User works on: {val}")));
                break;
            }
        }
    }
    for pat in ["remember that ", "remember this: ", "remember my "] {
        if let Some(pos) = lower.find(pat) {
            let val = clean_tail(pos + pat.len(), 16);
            if val.len() >= 3 {
                facts.push(("fact:remember".to_string(), format!("Remembered: {val}")));
                break;
            }
        }
    }
    facts
}

pub fn index_thread_graph(conn: &Connection, thread_id: &str, msgs: &[MessageRecord]) -> Result<(), String> {
    let now = Utc::now().to_rfc3339();
    let _ = conn.execute("DELETE FROM graph_edges WHERE thread_id = ?1", params![thread_id]);
    let _ = conn.execute("DELETE FROM thread_graph_links WHERE thread_id = ?1", params![thread_id]);

    let mut thread_nodes: Vec<i64> = Vec::new();
    let mut node_snippet: HashMap<i64, String> = HashMap::new();

    for m in msgs.iter().filter(|m| !m.inherited) {
        let mut concepts = extract_concepts(&m.content);
        if m.role == "user" {
            for (flabel, fdisplay) in extract_user_facts(&m.content) {
                concepts.push((flabel, fdisplay, "fact"));
            }
        }
        let snippet: String = m.content.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(160).collect();
        let mut msg_node_ids = Vec::new();
        for (label, display, kind) in concepts {
            conn.execute(
                "INSERT INTO graph_nodes (label, display_label, kind, mention_count, last_seen)
                 VALUES (?1, ?2, ?3, 1, ?4)
                 ON CONFLICT(label) DO UPDATE SET
                    display_label = CASE WHEN excluded.kind = 'fact' THEN excluded.display_label ELSE graph_nodes.display_label END,
                    kind = CASE WHEN excluded.kind = 'fact' THEN 'fact' ELSE graph_nodes.kind END,
                    mention_count = mention_count + 1,
                    last_seen = excluded.last_seen",
                params![&label, &display, kind, &now],
            )
            .map_err(|e| e.to_string())?;
            let nid: i64 = conn
                .query_row("SELECT id FROM graph_nodes WHERE label = ?1", params![&label], |r| r.get(0))
                .map_err(|e| e.to_string())?;
            msg_node_ids.push(nid);
            if !thread_nodes.contains(&nid) {
                thread_nodes.push(nid);
            }
            node_snippet.entry(nid).or_insert_with(|| snippet.clone());
        }
        for i in 0..msg_node_ids.len() {
            for j in (i + 1)..msg_node_ids.len() {
                let (a, b) = if msg_node_ids[i] < msg_node_ids[j] {
                    (msg_node_ids[i], msg_node_ids[j])
                } else {
                    (msg_node_ids[j], msg_node_ids[i])
                };
                let _ = conn.execute(
                    "INSERT INTO graph_edges (src_id, dst_id, rel, weight, thread_id)
                     VALUES (?1, ?2, 'co_occurs', 1, ?3)
                     ON CONFLICT(src_id, dst_id, rel, thread_id) DO UPDATE SET weight = weight + 1",
                    params![a, b, thread_id],
                );
            }
        }
    }
    for nid in thread_nodes {
        let snip = node_snippet.get(&nid).cloned().unwrap_or_default();
        let _ = conn.execute(
            "INSERT OR REPLACE INTO thread_graph_links (thread_id, node_id, snippet, updated_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![thread_id, nid, snip, &now],
        );
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphNodeDto {
    pub id: i64,
    pub label: String,
    pub display_label: String,
    pub kind: String,
    pub mention_count: i64,
    pub thread_count: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphEdgeDto {
    pub src_id: i64,
    pub dst_id: i64,
    pub rel: String,
    pub weight: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphStatsDto {
    pub total_threads: i64,
    pub branch_count: i64,
    pub node_count: i64,
    pub edge_count: i64,
    pub blob_count: i64,
    pub raw_bytes: i64,
    pub stored_bytes: i64,
    pub saved_bytes: i64,
    pub compression_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphOverviewDto {
    pub nodes: Vec<GraphNodeDto>,
    pub edges: Vec<GraphEdgeDto>,
    pub stats: GraphStatsDto,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphMemoryHit {
    pub concept: String,
    pub thread_id: String,
    pub thread_title: String,
    pub snippet: String,
    pub related: Vec<String>,
    pub score: i64,
}

pub fn get_graph_overview(conn: &Connection, limit: usize) -> Result<GraphOverviewDto, String> {
    let mut n_stmt = conn
        .prepare(
            "SELECT g.id, g.label, g.display_label, g.kind, g.mention_count,
                    (SELECT COUNT(DISTINCT l.thread_id) FROM thread_graph_links l WHERE l.node_id = g.id) AS tc
             FROM graph_nodes g
             ORDER BY tc DESC, g.mention_count DESC
             LIMIT ?1",
        )
        .map_err(|e| e.to_string())?;
    let nodes: Vec<GraphNodeDto> = n_stmt
        .query_map(params![limit as i64], |r| {
            Ok(GraphNodeDto {
                id: r.get(0)?,
                label: r.get(1)?,
                display_label: r.get(2)?,
                kind: r.get(3)?,
                mention_count: r.get(4)?,
                thread_count: r.get(5)?,
            })
        })
        .map_err(|e| e.to_string())?
        .filter_map(|r| r.ok())
        .collect();

    let node_ids: HashSet<i64> = nodes.iter().map(|n| n.id).collect();
    let mut e_stmt = conn
        .prepare(
            "SELECT src_id, dst_id, rel, SUM(weight) AS w
             FROM graph_edges
             GROUP BY src_id, dst_id, rel
             ORDER BY w DESC
             LIMIT 120",
        )
        .map_err(|e| e.to_string())?;
    let edges: Vec<GraphEdgeDto> = e_stmt
        .query_map([], |r| {
            Ok(GraphEdgeDto {
                src_id: r.get(0)?,
                dst_id: r.get(1)?,
                rel: r.get(2)?,
                weight: r.get(3)?,
            })
        })
        .map_err(|e| e.to_string())?
        .filter_map(|r| r.ok())
        .filter(|e| node_ids.contains(&e.src_id) && node_ids.contains(&e.dst_id))
        .collect();

    let total_threads: i64 = conn.query_row("SELECT COUNT(*) FROM threads", [], |r| r.get(0)).unwrap_or(0);
    let branch_count: i64 = conn.query_row("SELECT COUNT(*) FROM threads WHERE parent_thread_id IS NOT NULL", [], |r| r.get(0)).unwrap_or(0);
    let node_count: i64 = conn.query_row("SELECT COUNT(*) FROM graph_nodes", [], |r| r.get(0)).unwrap_or(0);
    let edge_count: i64 = conn.query_row("SELECT COUNT(*) FROM graph_edges", [], |r| r.get(0)).unwrap_or(0);
    let (blob_count, raw_bytes, stored_bytes): (i64, i64, i64) = conn
        .query_row(
            "SELECT COUNT(*), COALESCE(SUM(raw_bytes * ref_count), 0), COALESCE(SUM(LENGTH(compressed)), 0) FROM content_blobs",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .unwrap_or((0, 0, 0));
    let saved_bytes = (raw_bytes - stored_bytes).max(0);
    let compression_pct = if raw_bytes > 0 {
        (saved_bytes as f64 / raw_bytes as f64) * 100.0
    } else {
        0.0
    };

    Ok(GraphOverviewDto {
        nodes,
        edges,
        stats: GraphStatsDto {
            total_threads,
            branch_count,
            node_count,
            edge_count,
            blob_count,
            raw_bytes,
            stored_bytes,
            saved_bytes,
            compression_pct,
        },
    })
}

pub fn query_graph_memory(
    conn: &Connection,
    query: &str,
    exclude_thread_id: Option<&str>,
    limit: usize,
) -> Result<Vec<GraphMemoryHit>, String> {
    let mut hits: Vec<GraphMemoryHit> = Vec::new();
    let mut seen_keys = HashSet::new();

    // 1. Always surface persistent cross-chat User Facts (name, hardware, location, etc.)
    if let Ok(mut f_stmt) = conn.prepare(
        "SELECT g.display_label, COALESCE(l.thread_id, ''), COALESCE(t.title, 'Memory'), COALESCE(l.snippet, g.display_label), g.mention_count
         FROM graph_nodes g
         LEFT JOIN thread_graph_links l ON l.node_id = g.id
         LEFT JOIN threads t ON t.id = l.thread_id
         WHERE g.kind = 'fact'
         ORDER BY g.last_seen DESC
         LIMIT 5",
    ) {
        if let Ok(rows) = f_stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, i64>(4)?,
            ))
        }) {
            for r in rows.flatten() {
                if seen_keys.insert(r.0.clone()) {
                    hits.push(GraphMemoryHit {
                        concept: r.0.clone(),
                        thread_id: r.1,
                        thread_title: r.2,
                        snippet: r.0,
                        related: Vec::new(),
                        score: r.4 + 100,
                    });
                }
            }
        }
    }

    // 2. Concept + 1-hop edge matching across other chats
    let mut terms: Vec<String> = extract_concepts(query).into_iter().map(|(l, _, _)| l).collect();
    for raw in query.split(|c: char| !c.is_alphanumeric()) {
        let w = raw.to_ascii_lowercase();
        if w.len() >= 3 && !terms.contains(&w) {
            terms.push(w);
        }
    }
    let mut seen_threads = HashSet::new();
    for term in terms {
        if hits.len() >= limit + 4 {
            break;
        }
        let pattern = format!("%{term}%");
        let mut stmt = conn
            .prepare(
                "SELECT g.id, g.display_label, l.thread_id, COALESCE(t.title, 'Chat'), l.snippet, g.mention_count
                 FROM graph_nodes g
                 JOIN thread_graph_links l ON l.node_id = g.id
                 LEFT JOIN threads t ON t.id = l.thread_id
                 WHERE g.kind != 'fact' AND (g.label LIKE ?1 OR LOWER(g.display_label) LIKE ?1)
                 ORDER BY g.mention_count DESC, l.updated_at DESC
                 LIMIT ?2",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![pattern, limit as i64], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, i64>(5)?,
                ))
            })
            .map_err(|e| e.to_string())?;
        for r in rows.flatten() {
            if exclude_thread_id == Some(r.2.as_str()) || !seen_threads.insert(r.2.clone()) {
                continue;
            }
            let mut rel_stmt = conn
                .prepare(
                    "SELECT g2.display_label
                     FROM graph_edges e
                     JOIN graph_nodes g2 ON g2.id = CASE WHEN e.src_id = ?1 THEN e.dst_id ELSE e.src_id END
                     WHERE e.src_id = ?1 OR e.dst_id = ?1
                     GROUP BY g2.id
                     ORDER BY SUM(e.weight) DESC
                     LIMIT 4",
                )
                .map_err(|e| e.to_string())?;
            let related: Vec<String> = rel_stmt
                .query_map(params![r.0], |rr| rr.get::<_, String>(0))
                .map_err(|e| e.to_string())?
                .filter_map(|x| x.ok())
                .collect();
            hits.push(GraphMemoryHit {
                concept: r.1,
                thread_id: r.2,
                thread_title: r.3,
                snippet: r.4,
                related,
                score: r.5,
            });
            if hits.len() >= limit + 4 {
                return Ok(hits);
            }
        }
    }
    Ok(hits)
}

pub fn compact_graph_storage(conn: &Connection) -> Result<GraphStatsDto, String> {
    let _ = conn.execute(
        "DELETE FROM content_blobs WHERE hash NOT IN (
            SELECT SUBSTR(content, 6) FROM messages WHERE content LIKE 'blob:%'
        )",
        [],
    );
    let _ = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)", []);
    let _ = conn.execute("VACUUM", []);
    Ok(get_graph_overview(conn, 40)?.stats)
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let xf = *x as f64;
        let yf = *y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        dot / denom
    }
}

/// Hybrid FTS5 BM25 + dense vector cosine search fused with Reciprocal Rank Fusion (RRF).
pub fn hybrid_search_chunks(
    conn: &Connection,
    collection_name: &str,
    query: &str,
    query_embedding: Option<&[f32]>,
    max_chunks: usize,
) -> Result<Vec<HybridChunkHit>, String> {
    let limit = max_chunks.clamp(1, 16);
    let mut fts_ranks: HashMap<i64, usize> = HashMap::new();

    // Build safe FTS5 OR query from alphanumeric tokens >= 2 chars
    let tokens: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .map(|w| w.trim().to_ascii_lowercase())
        .filter(|w| w.len() >= 2)
        .take(12)
        .collect();

    if !tokens.is_empty() {
        let fts_expr = tokens
            .iter()
            .map(|t| format!("\"{}\"", t.replace('"', "")))
            .collect::<Vec<_>>()
            .join(" OR ");
        if let Ok(mut stmt) = conn.prepare(
            "SELECT c.id FROM chunks_fts f
             JOIN chunks c ON c.id = f.rowid
             WHERE c.collection_name = ?1 AND chunks_fts MATCH ?2
             ORDER BY bm25(chunks_fts) ASC
             LIMIT 32",
        ) {
            if let Ok(rows) = stmt.query_map(params![collection_name, fts_expr], |r| r.get::<_, i64>(0)) {
                for (rank, row) in rows.flatten().enumerate() {
                    fts_ranks.insert(row, rank + 1);
                }
            }
        }
    }

    let mut stmt = conn
        .prepare(
            "SELECT id, collection_name, source, chunk_index, page_num, offset_start, offset_end, text, embedding_json
             FROM chunks WHERE collection_name = ?1",
        )
        .map_err(|e| format!("Prepare chunk scan failed: {e}"))?;

    struct Candidate {
        hit: HybridChunkHit,
        vec_sim: f64,
    }
    let mut candidates = Vec::new();
    let rows = stmt
        .query_map(params![collection_name], |r| {
            let emb_raw: Option<String> = r.get(8)?;
            let emb = emb_raw.and_then(|s| serde_json::from_str::<Vec<f32>>(&s).ok());
            Ok((
                HybridChunkHit {
                    id: r.get(0)?,
                    collection_name: r.get(1)?,
                    source: r.get(2)?,
                    chunk_index: r.get::<_, i64>(3)? as usize,
                    page_num: r.get::<_, Option<i64>>(4)?.map(|v| v as usize),
                    offset_start: r.get::<_, i64>(5)? as usize,
                    offset_end: r.get::<_, i64>(6)? as usize,
                    text: r.get(7)?,
                    score: 0.0,
                },
                emb,
            ))
        })
        .map_err(|e| e.to_string())?;

    for row in rows.flatten() {
        let (hit, emb_opt) = row;
        let vec_sim = match (query_embedding, emb_opt.as_deref()) {
            (Some(qe), Some(ce)) => cosine_similarity(qe, ce),
            _ => 0.0,
        };
        candidates.push(Candidate { hit, vec_sim });
    }

    let mut vec_ranks: HashMap<i64, usize> = HashMap::new();
    if query_embedding.is_some() {
        let mut by_vec: Vec<(i64, f64)> = candidates.iter().map(|c| (c.hit.id, c.vec_sim)).collect();
        by_vec.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for (rank, (id, sim)) in by_vec.into_iter().enumerate() {
            if sim > 0.0 {
                vec_ranks.insert(id, rank + 1);
            }
        }
    }

    for c in &mut candidates {
        let mut rrf = 0.0f64;
        if let Some(r) = fts_ranks.get(&c.hit.id) {
            rrf += 1.0 / (60.0 + *r as f64);
        }
        if let Some(r) = vec_ranks.get(&c.hit.id) {
            rrf += 1.0 / (60.0 + *r as f64);
        }
        if rrf == 0.0 && !tokens.is_empty() {
            let low = c.hit.text.to_ascii_lowercase();
            let hits = tokens.iter().filter(|t| low.contains(t.as_str())).count();
            if hits > 0 {
                rrf = (hits as f64) * 0.001;
            }
        }
        c.hit.score = rrf;
    }

    candidates.sort_by(|a, b| {
        b.hit
            .score
            .partial_cmp(&a.hit.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.hit.id.cmp(&b.hit.id))
    });

    Ok(candidates.into_iter().take(limit).map(|c| c.hit).collect())
}

pub fn file_content_hash(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

pub fn save_collection_sqlite(
    conn: &Connection,
    name: &str,
    source_folder: Option<&str>,
    files: &[(String, String, Vec<(usize, Option<usize>, usize, usize, String, Option<Vec<f32>>)>)],
) -> Result<(usize, usize, usize), String> {
    let tx = conn.unchecked_transaction().map_err(|e| e.to_string())?;
    let now = Utc::now().to_rfc3339();
    let total_files = files.len();
    let mut total_chunks = 0usize;
    let mut total_chars = 0usize;

    for (_, _, chunks) in files {
        total_chunks += chunks.len();
        for (_, _, _, _, txt, _) in chunks {
            total_chars += txt.len();
        }
    }

    tx.execute(
        "INSERT INTO collections (name, source_folder, file_count, chunk_count, total_chars, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)
         ON CONFLICT(name) DO UPDATE SET
            source_folder = COALESCE(excluded.source_folder, collections.source_folder),
            file_count = excluded.file_count,
            chunk_count = excluded.chunk_count,
            total_chars = excluded.total_chars,
            updated_at = excluded.updated_at",
        params![name, source_folder, total_files as i64, total_chunks as i64, total_chars as i64, now],
    )
    .map_err(|e| e.to_string())?;

    // Track existing file hashes for incremental updates
    let mut existing_hashes: HashMap<String, String> = HashMap::new();
    {
        let mut stmt = tx
            .prepare("SELECT rel_path, content_hash FROM collection_files WHERE collection_name = ?1")
            .map_err(|e| e.to_string())?;
        if let Ok(rows) = stmt.query_map(params![name], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))) {
            for (p, h) in rows.flatten() {
                existing_hashes.insert(p, h);
            }
        };
    }

    for (rel_path, hash, chunks) in files {
        let unchanged = existing_hashes.get(rel_path).map(|h| h == hash).unwrap_or(false);
        if unchanged {
            continue;
        }
        tx.execute(
            "DELETE FROM chunks WHERE collection_name = ?1 AND source = ?2",
            params![name, rel_path],
        )
        .map_err(|e| e.to_string())?;
        tx.execute(
            "INSERT INTO collection_files (collection_name, rel_path, content_hash, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(collection_name, rel_path) DO UPDATE SET
                content_hash = excluded.content_hash,
                updated_at = excluded.updated_at",
            params![name, rel_path, hash, now],
        )
        .map_err(|e| e.to_string())?;

        for (cidx, page_num, off_s, off_e, txt, emb_opt) in chunks {
            let emb_json = emb_opt.as_ref().and_then(|v| serde_json::to_string(v).ok());
            tx.execute(
                "INSERT INTO chunks (collection_name, source, chunk_index, page_num, offset_start, offset_end, text, embedding_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![
                    name,
                    rel_path,
                    *cidx as i64,
                    page_num.map(|p| p as i64),
                    *off_s as i64,
                    *off_e as i64,
                    txt,
                    emb_json
                ],
            )
            .map_err(|e| e.to_string())?;
        }
    }

    tx.commit().map_err(|e| e.to_string())?;
    Ok((total_files, total_chunks, total_chars))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_paths(suffix: &str) -> KilnPaths {
        let base = std::env::temp_dir().join(format!("kiln_db_test_{suffix}"));
        let _ = fs::remove_dir_all(&base);
        KilnPaths {
            root: base.clone(),
            models_dir: base.join("models"),
            adapters_dir: base.join("adapters"),
            datasets_dir: base.join("datasets"),
            exports_dir: base.join("exports"),
            runtime_dir: base.join("runtime"),
            logs_dir: base.join("logs"),
            registry_file: base.join("registry.json"),
        }
    }

    #[test]
    fn runs_sqlite_migrations_and_backup() {
        let paths = temp_paths("mig");
        fs::create_dir_all(&paths.root).unwrap();
        fs::write(&paths.registry_file, "{}").unwrap();
        let conn = open_and_migrate(&paths).unwrap();
        let ver: i64 = conn
            .query_row("SELECT MAX(version) FROM schema_migrations", [], |r| r.get(0))
            .unwrap();
        assert_eq!(ver, 3);
        assert!(paths.root.join("backups").is_dir());
        drop(conn);
        let _ = fs::remove_dir_all(&paths.root);
    }

    #[test]
    fn persists_threads_pins_and_prunes_empty() {
        let paths = temp_paths("threads");
        let conn = open_and_migrate(&paths).unwrap();
        let now = Utc::now().to_rfc3339();
        let t_empty = ThreadRecord {
            id: "t1".into(),
            title: "Empty".into(),
            pinned: false,
            model_id: None,
            lora_name: None,
            system_prompt: None,
            temperature: None,
            top_p: None,
            min_p: None,
            repeat_penalty: None,
            seed: None,
            created_at: now.clone(),
            updated_at: now.clone(),
            parent_thread_id: None,
            branch_point_msg_id: None,
            branch_count: 0,
        };
        let t_full = ThreadRecord {
            id: "t2".into(),
            title: "Pinned Chat".into(),
            pinned: true,
            ..t_empty.clone()
        };
        upsert_thread(&conn, &t_empty).unwrap();
        upsert_thread(&conn, &t_full).unwrap();
        replace_thread_messages(
            &conn,
            "t2",
            &[MessageRecord {
                id: "m1".into(),
                thread_id: "t2".into(),
                seq: 0,
                role: "user".into(),
                content: "Hello".into(),
                meta: None,
                attachments_json: None,
                citations_json: None,
                created_at: now,
                inherited: false,
            }],
        )
        .unwrap();
        let pruned = prune_empty_threads(&conn).unwrap();
        assert_eq!(pruned, 1);
        let list = list_threads(&conn).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].id, "t2");
        assert!(list[0].pinned);
        drop(conn);
        let _ = fs::remove_dir_all(&paths.root);
    }

    #[test]
    fn hybrid_fts_and_vector_rrf_ranking() {
        let paths = temp_paths("hybrid");
        let conn = open_and_migrate(&paths).unwrap();
        save_collection_sqlite(
            &conn,
            "docs",
            None,
            &[(
                "gpu.md".into(),
                "hash1".into(),
                vec![
                    (0, Some(1), 0, 40, "CPU cache lines and branch prediction.".into(), Some(vec![0.1, 0.9])),
                    (1, Some(2), 41, 95, "CUDA tensor cores accelerate matrix multiplication.".into(), Some(vec![0.95, 0.05])),
                ],
            )],
        )
        .unwrap();

        let hits = hybrid_search_chunks(&conn, "docs", "CUDA tensor cores", Some(&[0.98, 0.02]), 2).unwrap();
        assert!(!hits.is_empty());
        assert!(hits[0].text.contains("CUDA tensor cores"));
        assert_eq!(hits[0].page_num, Some(2));
        drop(conn);
        let _ = fs::remove_dir_all(&paths.root);
    }

    #[test]
    fn branching_shares_history_and_graph_compresses_across_chats() {
        let paths = temp_paths("branch_graph");
        let conn = open_and_migrate(&paths).unwrap();
        let now = Utc::now().to_rfc3339();
        let root = ThreadRecord {
            id: "root_t".into(),
            title: "Rust QLoRA".into(),
            pinned: false,
            model_id: None,
            lora_name: None,
            system_prompt: None,
            temperature: None,
            top_p: None,
            min_p: None,
            repeat_penalty: None,
            seed: None,
            created_at: now.clone(),
            updated_at: now.clone(),
            parent_thread_id: None,
            branch_point_msg_id: None,
            branch_count: 0,
        };
        upsert_thread(&conn, &root).unwrap();
        let long_text = "Rust ownership and QLoRA fine-tuning on CUDA RTX 5060 with GGUF quantization and SQLite graph memory. ".repeat(5);
        replace_thread_messages(
            &conn,
            "root_t",
            &[
                MessageRecord {
                    id: "m1".into(),
                    thread_id: "root_t".into(),
                    seq: 0,
                    role: "user".into(),
                    content: long_text.clone(),
                    meta: None,
                    attachments_json: None,
                    citations_json: None,
                    created_at: now.clone(),
                    inherited: false,
                },
                MessageRecord {
                    id: "m2".into(),
                    thread_id: "root_t".into(),
                    seq: 1,
                    role: "assistant".into(),
                    content: "Use Q4_K_M and rank 16.".into(),
                    meta: None,
                    attachments_json: None,
                    citations_json: None,
                    created_at: now.clone(),
                    inherited: false,
                },
            ],
        )
        .unwrap();

        let br = create_thread_branch(&conn, "root_t", "m1", Some("Alt Branch")).unwrap();
        let br_msgs = get_thread_messages(&conn, &br.id).unwrap();
        assert_eq!(br_msgs.len(), 1);
        assert!(br_msgs[0].inherited);
        assert_eq!(br_msgs[0].id, "m1");

        let ov = get_graph_overview(&conn, 20).unwrap();
        assert!(ov.stats.node_count > 0);
        assert!(ov.stats.saved_bytes > 0);

        let hits = query_graph_memory(&conn, "QLoRA CUDA", Some(&br.id), 5).unwrap();
        assert!(!hits.is_empty());

        // Verify cross-chat user fact recall ("my name is Shreyash" -> recalled in a new chat asking "what is my name")
        let mut t_name = root.clone();
        t_name.id = "t_name".into();
        upsert_thread(&conn, &t_name).unwrap();
        replace_thread_messages(
            &conn,
            "t_name",
            &[MessageRecord {
                id: "mn1".into(),
                thread_id: "t_name".into(),
                seq: 0,
                role: "user".into(),
                content: "Hi, my name is Shreyash and I live in Pune.".into(),
                meta: None,
                attachments_json: None,
                citations_json: None,
                created_at: now,
                inherited: false,
            }],
        )
        .unwrap();
        let fact_hits = query_graph_memory(&conn, "what is my name tell me from memory", Some("other_chat"), 5).unwrap();
        assert!(fact_hits.iter().any(|h| h.snippet.contains("Shreyash")));

        drop(conn);
        let _ = fs::remove_dir_all(&paths.root);
    }
}
