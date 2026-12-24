<div align="center">

# Geodesic v0.5

**Native Local AI Coding Agent & 1.58-Bit Ternary 27B CUDA Runtime**
Built in [**Genesis**](https://github.com/SUResearchCompany/genesis) + `genesis-ui` v0.5.0 · By **SU Research Company** (*Systemic Universe*)

[![Language: Genesis](https://img.shields.io/badge/Language-Genesis%20v0.5-2563EB?style=flat-square)](https://github.com/SUResearchCompany/genesis)
[![Native Binary](https://img.shields.io/badge/Desktop%20App-759%20KiB%20Native%20Win32-10B981?style=flat-square)](#measured-performance)
[![CUDA Engine](https://img.shields.io/badge/CUDA%20sm__120-416%20KiB%20Zero--Deps-7C3AED?style=flat-square)](#measured-performance)
[![Zero Electron](https://img.shields.io/badge/Zero-Electron%20%7C%20llama.cpp%20%7C%20PyTorch-F72585?style=flat-square)](#highlights)
[![License: MIT](https://img.shields.io/badge/License-MIT-0EA5E9?style=flat-square)](LICENSE)

</div>

---

**Geodesic** is an ultra-lightweight native desktop AI agent workspace and bare-metal 1.58-bit ternary inference engine written in [Genesis](https://github.com/SUResearchCompany/genesis) and standalone CUDA C++17 — with **zero Electron, zero Chromium, zero Node.js, zero `llama.cpp`, and zero PyTorch**.

- **759 KiB Native Win32 Workspace** (`29.9 µs/frame` CPU UI layout, `0` heap allocs/frame) with real clipped `overflow: scroll` chat & diff panes, multi-line word wrapping, frosted-glass `backdrop_blur` overlays, and **8 live Crystalline Soft-Neumorphic themes**.
- **416 KiB Native Blackwell `sm_120` CUDA Engine** running the real **5.80 GB 27B `Ternary-Bonsai-2.5-27B` (`PTQ1_0`, 1.75 bpw, Qwen3.5 Hybrid 48 Gated-DeltaNet SSM + 16 Full GQA Attention)** model directly in **`5.92 GB` GDDR7 VRAM** at **`29.21 tok/s` (`34.23 ms/tok`, `166.6 GB/s`)** via static **CUDA Graphs (`1 cudaGraphLaunch/tok`)** with **`7e-6` exact CPU-GPU logit parity**.
- **1-Click `AST Fast` ↔ `RTX 27B` Toggle** inside the floating frosted-glass composer: instant local AST indexing (`92.4%` context pruning, `3.57x` warm prefix KV-cache reuse) or live 27B ternary generation directly on your RTX GPU.

---

## Visual Showcase

### Aurora Prism — Frosted-Glass 8-Theme Popover (`z_index: 100`, `backdrop_blur: 14`)
![Geodesic v0.5 — Aurora Prism with Frosted-Glass Theme Popover](assets/geodesic_v05_aurora_popover.png)

### Diamond Light — Crystalline Soft-Neumorphic Default Workspace (`29.9 µs/frame`)
![Geodesic v0.5 — Diamond Light Native 3-Pane Workspace](assets/geodesic_v05_diamond.png)

### Crystalline Soft-Neumorphic Theme Gallery (8 Live Palettes)
| Iridescent Opal | Twilight Amethyst | Emerald Jade |
| :---: | :---: | :---: |
| ![Iridescent Opal](assets/geodesic_theme_opal.png) | ![Twilight Amethyst](assets/geodesic_theme_twilight.png) | ![Emerald Jade](assets/geodesic_theme_emerald.png) |

> Switch instantly between all **8 curated themes** (`diamond`, `cosmic`, `aurora`, `glacial`, `twilight`, `opal`, `ruby`, `emerald`) from the frosted-glass top-right popover or via `--theme <name>`.

---

## Highlights

### 1. Native Desktop Workspace (`genesis-ui` v0.5.0 — Zero Electron)
- **759 KiB single native Win32 executable** — starts in `< 10 ms`, renders `1440×900` in **`29.9 µs/frame` layout** with zero GC pauses and zero browser/DOM runtime.
- **Custom Faceted Hex-Crystal SDF Brand Mark** (`"geodesic"` vector geometry rendered directly in software SDF with subpixel anti-aliasing).
- **Real Clipped `overflow: scroll` Viewports + `WM_MOUSEWHEEL`** across the Conversation Thread, Unified Diff Inspector, Terminal Console, and Runtime Telemetry panes.
- **Automatic Multi-Line Word Wrapping (`wrap: true`)** with clean, unboxed prose rendering directly on the canvas.
- **Frosted-Glass Floating Overlays (`backdrop_blur` + `z_index`):** floating translucent bottom prompt composer (`backdrop_blur: 10`) and 1-click 8-Theme Picker Popover (`backdrop_blur: 14`, `z_index: 100`).
- **Per-Side CSS Hairlines (`border_b`, `border_r`, `border_l`, `border_t`)** for crisp, low-noise 3-pane separation and active tab underlines.

### 2. Native Blackwell `sm_120` 27B Ternary CUDA Engine (`416 KiB` — Zero `llama.cpp` / Zero PyTorch)
- **First-Class PrismML `PTQ1_0` (`GGML TYPE 143`):** Exact `28 bytes / 128 ternary weights` (`1.75 bpw`), executed via 4-lane-per-block GEMV (`32/32` lanes active, `__launch_bounds__(256, 4)` @ 64 regs/thread, 2-stage `uint4` GDDR7 register prefetch, double-buffered XOR-swizzled shared `s_x` eliminating 8-way shared-memory bank conflicts).
- **Fused Shared-Memory Sylvester Walsh-Hadamard (`FWHT-1024`):** Exact `28,672` explicit `±1` signs (`5120 | 6144 | 17408`) with inverse un-rotation on `token_embd.weight` and forward pre-rotation on all 401 linear matrices.
- **Complete 64-Layer `qwen35` Hybrid Architecture:**
  - **48 Gated-DeltaNet (GDN) SSM layers:** 4-tap causal `ssm_conv1d` + SiLU, L2-normalized Q/K, softplus decay, coalesced `48×128×128` delta-rule state recurrence, and `gdn_v_grouped` tiled-to-grouped head permutation.
  - **16 Full GQA Gated Attention layers:** `24 Q / 4 KV` heads (`d=256`), per-head Q/K RMSNorm, Partial 64-dim NeoX RoPE (`freq_base = 10M`), parallel warp-per-token causal softmax, and interleaved `[Q, Gate]` sigmoid output gating.
  - **248,320-Vocab PTQ1_0 LM Head + GPU Top-5 Reduction** with full 256-entry GPT-2 byte-level UTF-8 decoding.
- **Static CUDA Graph Capture:** Entire 64-layer + LM-head + Top-5 decode pass executes in **`1 cudaGraphLaunch` per token** instead of ~725 WDDM launches.

### 3. Zero-Token-Waste Local Agent & CPU Streaming Runtime (Pure Genesis)
- **64-bit Zero-Copy Streaming GGUF v2/v3 Inspector & Runner (`src/gguf.gen`, `src/qwen35_runner.gen`, `src/ternary.gen`):** Inspects and streams multi-GB HuggingFace `.gguf` files straight from disk (`~10–40 ms` header stream), plus `0.00e+00` verified synthetic `TQ2_0` / `TQ1_0` / `MTP-4` kernels and `Q4_0` persistent-arena inference (`src/engine.gen`).
- **Deterministic Local AST Indexer (`src/agent_sandbox.gen`):** Prunes raw source context by **`92.4%`** with **`3.57x` warm Prefix KV-Cache reuse**.

---

## Measured Performance

### Live RTX 5070 Ti Laptop GPU (`sm_120`, 46 SMs, 12 GB GDDR7, CUDA 13.1)
*Model: Real 5.80 GB `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (27B parameters, 64 hybrid layers, 248,320 vocab)*

| Metric | Measured Result |
| :--- | :--- |
| **Native Binaries** | **`759 KiB`** (`geodesic.exe`) + **`416 KiB`** (`geodesic_cuda.exe`) |
| **Model Upload (`5.57 GiB`, 64 layers + embd + LM head)** | **`1.50 s` peak (`3.98 GB/s`)** (`40 ms` GGUF header parse) |
| **Exact Geodesic VRAM Allocation** | **`5,922.6 MiB` / `12,226.6 MiB`** (~`5.1 GiB` free headroom) |
| **Peak Decode Speed (CUDA Graph, idle GPU)** | **`29.21 tok/s`** (`34.23 ms/tok`, **`166.6 GB/s`** effective GDDR7) |
| **Peak Prefill Speed** | **`34.29 tok/s`** |
| **CPU-vs-GPU Logit Parity (`"The capital of France is"`)** | **`#1 id=11751 " Paris"`** (`logit=16.181000` GPU vs `16.181007` CPU — **`7e-6` diff**, `248,320/248,320` finite, `0` NaNs) |

### Native UI & CPU Runtime (`geodesic.exe bench` / `--screenshot`)
| Metric | Measured Result |
| :--- | :--- |
| **UI Layout Time (`1440×900`, Diamond Light)** | **`29.9 µs/frame`** (`282` boxes, `0 GC` / `0` heap allocs) |
| **UI Layout Time (`1440×900`, Aurora + Frosted Popover)** | **`31.9 µs/frame`** (`337` boxes, `backdrop_blur: 14`) |
| **Local AST Context Pruning** | **`92.4%` tokens saved** (`56,020` raw → `4,252` AST index) |
| **Prefix KV-Cache Reuse** | **`3.57x` warm prefill speedup** (`75%` shared prefix hit) |
| **Ternary `TQ2_0` / `TQ1_0` Math Parity vs FP32** | **`0.000000` (`0.00e+00`) exact**, `2.68x–3.27x` MTP-4 speedup |

---

## Quick Start & Build Instructions

### Prerequisites
- **Windows x64** with Visual Studio 2022 Build Tools (MSVC `cl.exe`)
- [**Genesis Compiler v0.5+**](https://github.com/SUResearchCompany/genesis) (`genesis.exe`)
- *(Optional, for RTX GPU inference)* **CUDA Toolkit 12.8+ / 13.x** (`nvcc`) and an NVIDIA RTX GPU (`≥ 8 GB` VRAM recommended for 27B `PTQ1_0`)

### 1. Build Geodesic Native App + RTX CUDA Engine
```powershell
git clone https://github.com/SUResearchCompany/geodesic.git
cd geodesic

# Build the 759 KiB native Win32 workspace & CLI in Genesis
genesis build src/main.gen -o geodesic.exe --release

# (Optional) Build the 416 KiB native CUDA companion engine
# Defaults to Blackwell sm_120; override for Ada/Ampere e.g.: $env:CUDA_ARCH="sm_89"
.\cuda\build_cuda.bat
```

### 2. Launch the Interactive Native Desktop App (No Model Required!)
```powershell
# Default Diamond Light theme (instant startup in AST Fast mode)
.\geodesic.exe --ui

# Or launch directly into Aurora Prism, Opal, Twilight, Emerald, Cosmic, Glacial, or Ruby
.\geodesic.exe --ui --theme aurora
```
Inside the window:
- Click the top-right **Theme button** to open the frosted-glass **8-Theme Picker Popover** (`Esc` to close).
- Scroll the Chat Thread and Unified Diff Inspector with your mouse wheel.
- Type any prompt in the bottom frosted-glass composer and press **Enter** (or click **`↑`**).
- Click **`AST Fast` → `RTX 27B`** in the composer toolbar to route live prompts directly to your RTX GPU!

### 3. Download & Run `Ternary-Bonsai-2.5-27B` (5.80 GB GGUF) on RTX GPU
Place [`Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) into `models\`:
```powershell
mkdir models
# Example using HuggingFace CLI:
hf download prism-ml/Ternary-Bonsai-2.5-27B-GGUF Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --local-dir models

# Inspect the 5.80 GB GGUF v3 header & 866 tensors in ~40 ms
.\geodesic.exe gguf models\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf

# Parity & raw completion on RTX GPU
.\geodesic.exe run models\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --gpu --prompt "The capital of France is" --max-tokens 16

# Qwen3.5 chat mode (coding & systems assistant!)
.\geodesic.exe run models\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --gpu --chat --prompt "Write a fast C function to compute Fibonacci numbers iteratively." --max-tokens 128
```

### 4. Headless Benchmarks & Screenshot CLI
```powershell
# Run full CPU Q4_0 + Ternary 1.58-bit + Prefix KV-Cache + AST Agent benchmark
.\geodesic.exe bench

# Emit 27 coalesced CUDA kernels directly from Genesis zero-GC compute modules
genesis check src/engine.gen
genesis emit-cuda src/engine.gen -o build/geodesic_kernels.cu

# Render 1440x900 headless screenshots in any theme (with optional open theme popover)
.\geodesic.exe --screenshot preview.bmp --theme aurora --open-themes
```

---

## Repository Layout

| Path | Role |
| :--- | :--- |
| [`src/main.gen`](src/main.gen) | CLI entrypoint (`--ui`, `run [--gpu] [--chat]`, `gguf`, `bench`, `ui-dump`) & Win32 interactive loop |
| [`src/ui.gen`](src/ui.gen) | Flagship 3-pane `genesis-ui` v0.5.0 workspace (scrollable chat/diffs, frosted composer & theme popover, live `RTX 27B` hook) |
| [`src/themes.gen`](src/themes.gen) | 8 curated Crystalline Soft-Neumorphic themes + `backdrop_blur` & per-side border styles |
| [`src/gguf.gen`](src/gguf.gen) | 64-bit zero-copy streaming GGUF v2/v3 parser (`F32`/`F16`/`BF16`/`Q4_0`/`Q8_0`/`TQ1_0`/`TQ2_0`/`PTQ1_0`) + test fixture generator |
| [`src/ternary.gen`](src/ternary.gen) | Zero-GC 1.58-bit ternary (`PTQ1_0` Type 143, `TQ2_0`, `TQ1_0`, `MTP-4`) & `FWHT-1024` kernels |
| [`src/qwen35_runner.gen`](src/qwen35_runner.gen) | Pure-Genesis 64-layer CPU streaming reference engine for `qwen35` hybrid GDN + Full-Attn models |
| [`src/engine.gen`](src/engine.gen) | Zero-GC persistent-arena `Q4_0` inference, Cayley RoPE, RMSNorm, SwiGLU, Prefix KV-Cache & `topk_select` |
| [`src/agent_sandbox.gen`](src/agent_sandbox.gen) | Local AST/symbol indexer, context pruner (`92.4%` savings), and draft-speculation telemetry |
| [`src/tokenizer.gen`](src/tokenizer.gen) | Fast GGUF vocab tokenizer & UTF-8 piece decoder |
| [`cuda/geodesic_cuda_engine.cu`](cuda/geodesic_cuda_engine.cu) | Standalone Blackwell `sm_120` CUDA 27B `PTQ1_0` + `qwen35` + CUDA Graph engine (`416 KiB` compiled) |
| [`cuda/build_cuda.bat`](cuda/build_cuda.bat) | Portable Windows MSVC + `nvcc` build script (configurable `CUDA_ARCH`) |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Deep-dive into `PTQ1_0` block packing, `FWHT-1024`, `qwen35` hybrid math, and `genesis-ui` v0.5.0 internals |

---

## License

MIT License — © 2026 **SU Research Company** (*Systemic Universe*). See [LICENSE](LICENSE) for details.
