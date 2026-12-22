# kiln Studio

**Local LLM workspace, hybrid RAG studio, and QLoRA fine-tuning forge for Windows — built in Rust + `llama.cpp`.**

> **Made by Shreyash Naik**

## Highlights
- **Native Windows 11 Shell**: Merged Mica titlebar (`DwmSetWindowAttribute` dark/light sync), persistent window geometry, system tray with background API mode, and **Quick Ask (`Ctrl+Shift+Space`)** Spotlight overlay.
- **Zero-Telemetry Privacy**:
  - 100% local inference via `llama.cpp` (`CUDA 13` Blackwell / `CUDA 12.4` / `Vulkan` / `CPU`), local offline `whisper.cpp` voice transcription, and local SQLite WAL (`kiln.db`) storage.
  - Per-launch bearer token authentication + strict `Host` and localhost `Origin` checks on `/api/*` and `/v1/*`.
  - No cloud analytics or telemetry calls; outbound network requests occur only when you browse/pull Hugging Face models/datasets or install local runtimes.
- **Design System & Themes**: Monochrome Black & White logo theme (`ui/tokens.css`, `ui/base.css`) with smooth concentric curves, 5 selectable Look & Feel presets (`ink`, `noir`, `paper`, `slate`, `terminal`), bundled `Geist` & `Geist Mono` variable fonts, system/light/dark mode, and a lightweight 5-second geometric ignition splash (`ui/splash.js`).
- **Chat, Branching & Cross-Chat Memory Graph**: Rich Markdown + syntax-highlighted code blocks, live HTML/SVG Canvas, `@Knowledge` hybrid BM25 + vector RAG citations, **zero-copy shared-history Branching**, and **SQLite v3 Cross-Chat Knowledge Graph** (Deflate blob deduplication + persistent user facts + interactive `#graphCanvas`).
- **QLoRA Studio & Benchmarks**: Guided QLoRA Doctor + 1-click setup, synthetic Q&A dataset generator, chat-template previewer, QLoRA Forge with live loss curve & GGUF export, Base vs LoRA side-by-side eval, and hardware speed benchmarks.
- **Low-Resource Wake-on-Demand Lifecycle**: Zero Windows auto-start, adaptive visibility-aware UI polling, Win32 working-set RAM trim on focus loss, and automatic idle VRAM unload (`5 min` / `3 min` Eco) + both **OpenAI (`/v1/*`)** and **Ollama (`/api/*`)** APIs.

## 1-Click Plug & Play Install (`v0.01`)
1. Download **`kiln-studio-setup-v0.01.exe`** from [Releases](https://github.com/shreyashnaik0504/kiln-studio/releases/tag/v0.01).
2. Double-click the `.exe` — it installs `kiln Studio` + `kiln` CLI, creates Desktop & Start Menu shortcuts, and launches automatically.
3. **SmartScreen Note**: Unsigned local Rust binaries may trigger Windows Defender SmartScreen on first launch ("Windows protected your PC"). Click **More info -> Run anyway**.

## Build from Source
1. Build or run the installer script:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\installer\install_kiln_studio.ps1 -BuildFromSource
   ```

## Development & Tests
```powershell
cargo test
```
