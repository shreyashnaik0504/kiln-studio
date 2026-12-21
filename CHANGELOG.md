# Changelog

## v0.3.0 — Monochrome Redesign, Shared Branching, Cross-Chat Graph Memory & Low-Resource Lifecycle
- **UI Redesign & Themes**: Smooth concentric-curve monochrome Black & White theme (`ink` default) plus 4 additional Look & Feel presets (`noir`, `paper`, `slate`, `terminal`), 5-second geometric opening animation (`ui/splash.js`), rich Markdown/tables/syntax highlighting, and inline message Edit.
- **Shared-History Branching**: Zero-copy conversation branching (`parent_thread_id`, `branch_point_msg_id`) with parent/sibling/child branch switcher bar.
- **Cross-Chat Graph Memory & Compression**: SQLite v3 Deflate content-addressed deduplication (`content_blobs`), persistent user fact extraction (`extract_user_facts`), and interactive `#graphCanvas` with storage savings telemetry.
- **QLoRA Studio & Eval**: Restored Datasets, QLoRA Forge with axis-labeled live loss curve, GGUF export, Base vs LoRA comparison, and Hardware Speed Benchmarks.
- **Low-Resource Lifecycle**: Zero Windows auto-start, adaptive wake-on-focus polling, Win32 working-set RAM trim, 30s hardware probe cache, and 5-minute (3-minute Eco) idle VRAM auto-unload.

## v0.2.0 — Full Design System, SQLite RAG v2 & Security Hardening
- **Security (Phase 0)**: Added per-launch bearer token auth, strict `Host` + localhost `Origin` checks, `AllowOrigin` predicate CORS, delegated `data-*` event handlers (eliminating inline `onclick` XSS), sensitive system directory + symlink protection on folder indexing, and removed Web Speech fallback.
- **Design System (Phase 1)**: Extracted `ui/tokens.css` and `ui/base.css` with bundled `Geist` + `Geist Mono` variable fonts, unified 16px Lucide SVG sprite sheet, and single ember accent (`#FF6A2B`).
- **Window Shell & Navigation (Phase 2)**: Added Win11 Mica backdrop + `DwmExtendFrameIntoClientArea`, saved window geometry (`window.json`), WebView2 browser lockdown, time-grouped SQLite threads with pinning/auto-title, Raycast-style `Ctrl+K`, and expandable Hardware/VRAM HUD.
- **Chat Experience (Phase 3)**: Added auto-growing composer with `@` inline mention popover, slash commands, circular context ring, collapsed `<think>` blocks, sticky code headers with wrap/Canvas, Launchpad empty state, and VRAM-aware auto-sized `n_ctx`.
- **Splash & First Run (Phase 4)**: Built deterministic 60fps WebGL oil-paint splash (`ui/splash.html`) with dual color+height impasto canvases, First-Run Wizard, diagnostics copy, and log viewer.
- **Storage & RAG v2 (Phase 5)**: Added `rusqlite` SQLite WAL + FTS5 schema (`src/db.rs`), structure-aware chunking, hybrid BM25 + vector RRF search, `/v1/embeddings`, and clickable citation chips.
- **QLoRA & APIs (Phase 6–7)**: Added QLoRA Doctor (`/api/trainer/doctor`), chat-template previewer (`/api/datasets/preview-template`), synthetic RAG-to-Q&A (`/api/knowledge/:name/generate-qa`), Ollama-compatible API endpoints, and idle VRAM auto-unload TTL.
