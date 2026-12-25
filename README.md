# kiln Studio

**Run `Qwen3-30B-A3B` (`Q4_K_M`) in `6.4 GB VRAM` on an 8 GB laptop GPU** via `Q4_0` KV-cache quantization + MoE offloading — a 100% local AI workstation, hybrid RAG studio, and QLoRA fine-tuning forge for Windows built in **Rust + `llama.cpp`**.

> **Created by Shreyash Satish Naik**

[![GitHub Downloads](https://img.shields.io/github/downloads/shreyashnaik0504/kiln-studio/total?style=for-the-badge&color=2563EB&label=Downloads)](https://github.com/shreyashnaik0504/kiln-studio/releases)
[![Latest Release](https://img.shields.io/github/v/release/shreyashnaik0504/kiln-studio?style=for-the-badge&color=0F172A)](https://github.com/shreyashnaik0504/kiln-studio/releases/tag/v0.01)
[![License](https://img.shields.io/badge/License-Personal%20Use%20%7C%20DMCA%20Protected-2563EB?style=for-the-badge)](./LICENSE)

---

## Live Demo

![kiln Studio Demo](./assets/demo.gif)

- **Full 1080p Working Video:** [Download / Watch `kiln-demo.mp4`](./assets/kiln-demo.mp4)

### Interface Preview
| Light Mode | Dark Mode |
| :---: | :---: |
| ![kiln Studio Light UI](./assets/ui-light.png) | ![kiln Studio Dark UI](./assets/ui-dark.png) |

---

## Highlights
- **30B Models on 8 GB Laptop VRAM**: `Q4_0` KV-cache quantization + MoE layer offloading fits `Qwen3-30B-A3B` (`Q4_K_M`) inside ~6.4 GB VRAM (tested on RTX 5060 Laptop GPU) with Hugging Face GGUF browsing and auto hardware-fit badges (`GPU Fast`, `GPU Tight`, `CPU Fallback`).
- **Native Windows 11 Shell**: Merged Mica titlebar (`DwmSetWindowAttribute` dark/light sync), persistent window geometry, system tray with background API mode, and **Quick Ask (`Ctrl+Shift+Space`)** Spotlight overlay.
- **Zero-Telemetry Privacy**:
  - 100% local inference via `llama.cpp` (`CUDA 13` Blackwell / `CUDA 12.4` / `Vulkan` / `CPU`), local offline `whisper.cpp` voice transcription, and local SQLite WAL (`kiln.db`) storage.
  - Per-launch bearer token authentication + strict `Host` and localhost `Origin` checks on `/api/*` and `/v1/*`.
  - No cloud analytics or telemetry calls; outbound network requests occur only when you browse/pull Hugging Face models/datasets or install local runtimes.
- **Chat, Branching & Cross-Chat Memory Graph**: Rich Markdown + syntax-highlighted code blocks, live HTML/SVG Canvas, `@Knowledge` hybrid BM25 + vector RAG citations, **zero-copy shared-history Branching**, and **SQLite v3 Cross-Chat Knowledge Graph** (`#graphCanvas` with Deflate deduplication).
- **Sandboxed Workspace Folder Agent**: Pick a project folder via your native file manager so the AI can create/edit files strictly inside that folder while blocking system directories.
- **QLoRA Studio & Benchmarks**: Guided `Data → Train → Evaluate → Export` pipeline, synthetic Q&A dataset generator, live loss curve, 1-click GGUF export, Base vs LoRA eval, and hardware benchmarks.
- **Wake-on-Demand Lifecycle**: Zero Windows auto-start, Win32 working-set RAM trim on focus loss, automatic idle VRAM unload (`0.0 GB` idle VRAM), and both **OpenAI (`/v1/*`)** and **Ollama (`/api/*`)** local APIs.

---

## 1-Click Plug & Play Install (`v0.01`)
1. Download **`kiln-studio-setup-v0.01.exe`** from [Releases](https://github.com/shreyashnaik0504/kiln-studio/releases/tag/v0.01).
2. Double-click the `.exe` — it installs `kiln Studio` + `kiln` CLI, creates Desktop & Start Menu shortcuts, and launches automatically.
3. **SmartScreen Note**: Unsigned local Rust binaries may trigger Windows Defender SmartScreen on first launch (*"Windows protected your PC"*). Click **More info → Run anyway**.

## Build from Source
```powershell
powershell -ExecutionPolicy Bypass -File .\installer\install_kiln_studio.ps1 -BuildFromSource
```

## Development & Tests
```powershell
cargo test
```

---

## License & Contact
- **Downloading & personal local use** is permitted.
- **Redistributing, re-uploading, mirroring, or showcasing unauthorized copies** is strictly prohibited and subject to **DMCA takedown**.
- **Massive-scale / commercial / enterprise use** requires prior written permission from **Shreyash Satish Naik**.
- See [LICENSE](./LICENSE) for full terms.
- **Contact:** `291514932+shreyashnaik0504@users.noreply.github.com`
