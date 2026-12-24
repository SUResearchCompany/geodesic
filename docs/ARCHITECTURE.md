# Geodesic v0.5 Architecture

Geodesic combines two zero-bloat native systems built from first principles:
1. A **pure-Genesis native desktop agent workspace & CPU streaming runtime** (`geodesic.exe`, `759 KiB`).
2. A **standalone Blackwell `sm_120` CUDA ternary 27B inference engine** (`geodesic_cuda.exe`, `416 KiB`).

---

## 1. PrismML `PTQ1_0` (`GGML TYPE 143`) Binary Block Format

Each `PTQ1_0` block packs **128 ternary weights** $w_i \in \{-1, 0, +1\} \cdot d$ into **28 bytes** (`1.75 bits/weight`, 16-byte row-aligned for all `qwen35` inner dimensions $K \in \{5120, 6144, 17408\}$):

| Byte Range | Size | Packing | Weight Indices |
| :--- | :--- | :--- | :--- |
| `qs[0..15]` | 16 B | 5 trits/byte ($3^5 = 243 \le 255$) | `n * 16 + m` ($m \in 0..15, n \in 0..4$) → `0..79` |
| `qs[16..23]` | 8 B | 5 trits/byte | `80 + n * 8 + m` ($m \in 0..7, n \in 0..4$) → `80..119` |
| `qh[24..25]` | 2 B | 4 trits/byte | `120 + n * 2 + m` ($m \in 0..1, n \in 0..3$) → `120..127` |
| `d[26..27]` | 2 B | IEEE-754 FP16 scale | Shared block scale $d$ |

Branchless trit extraction per byte `q`:
```c
for (int n = 0; n < count; ++n) {
    uint32_t p = q * 3u;
    int trit = (int)(p >> 8) - 1; // in {-1, 0, +1}
    q = p & 0xFFu;
}
```

### Normalized Sylvester Walsh-Hadamard Pre-Rotation (`FWHT-1024`)
- `prism.hadamard.block_size = 1024`, paired with `28,672` explicit $\pm 1$ signs (`[0..5119]`, `[5120..11263]`, `[11264..28671]`).
- **`token_embd.weight`:** Dequantized row is un-rotated via $x = S \odot H_{1024}(e) / \sqrt{1024}$.
- **All 401 linear projection matrices:** Input activations are pre-rotated via $\tilde{x} = H_{1024}(S \odot x) / \sqrt{1024}$ in a single shared-memory 10-stage butterfly kernel (`fwht_1024_kernel`, `< 2 µs`).

---

## 2. `qwen35` 64-Layer Hybrid Execution Pipeline

For `Ternary-Bonsai-2.5-27B` (`65` total blocks = `64` main layers + `1` Q4_0 NextN MTP block, `d = 5120`, `ffn = 17408`, `vocab = 248,320`):

- **48 Gated-DeltaNet (GDN) SSM Layers** (`(layer + 1) % 4 != 0`):
  1. `RMSNorm` + `FWHT-1024` → `attn_qkv` (`10240`) & `attn_gate` (`6144`)
  2. 4-tap causal depthwise `ssm_conv1d` + `SiLU`
  3. Un-rotated FP32 `ssm_alpha` & `ssm_beta` (`48` heads)
  4. Coalesced `48 × 128 × 128` delta-rule state recurrence (L2-normalized Q/K, softplus decay `g = exp(ssm_a * softplus(alpha + dt_bias))`, rank-1 delta update, per-head `ssm_norm * SiLU(gate)`) with **`gdn_v_grouped`** tiled-to-grouped head permutation (`grp = h % 16, sub = h / 16 → dst_h = grp * 3 + sub`)
  5. `FWHT-1024` → residual-fused `ssm_out` (`5120`)
- **16 Full GQA Gated Attention Layers** (`(layer + 1) % 4 == 0`):
  1. `RMSNorm` + `FWHT-1024` → `attn_q` (`12288` = `24` heads × interleaved `[Q(256), Gate(256)]`), `attn_k` (`1024`), `attn_v` (`1024`)
  2. Per-head `Q`/`K` RMSNorm + Partial 64-dim NeoX RoPE (`freq_base = 10,000,000`)
  3. Parallel warp-per-token causal GQA attention (`24 Q / 4 KV`) × `sigmoid(Gate)`
  4. `FWHT-1024` → residual-fused `attn_output` (`5120`)
- **Shared Fused SwiGLU FFN (all 64 layers):**
  - `RMSNorm` + `FWHT-1024` → fused dual-matrix `gemv_ptq1_swiglu_fused_kernel` (`ffn_gate` + `ffn_up`, `17408`) → `FWHT-1024` → residual-fused `ffn_down` (`5120`).

---

## 3. Blackwell `sm_120` CUDA Kernel Engineering

1. **4-Lane-Per-Block `PTQ1_0` GEMV (`32/32` lanes active):**
   - `8` warps/block compute `8` output rows sharing a double-buffered `s_x[2][1024]` (`8 KB`) tile.
   - Each warp processes `8` `PTQ1_0` blocks (`1024` weights = `224 B` = `14 × uint4` 16-byte aligned) per iteration using 2-stage `uint4` register prefetch to overlap GDDR7 latency with trit unpacking.
   - XOR bank swizzling `swz = (bi & 3) | ((bi & 4) << 2)` eliminates 8-way shared-memory bank conflicts on `s_x` reads (`gcd(7, 32) = 1` keeps `s_w` conflict-free too).
   - `__launch_bounds__(256, 4)` caps register usage at `64 regs/thread` (0 spills on `gemv_ptq1` & `gemv_ptq1_add`), maintaining high occupancy across all 46 SMs.
2. **Static CUDA Graphs (`cudaGraphExec_t`):**
   - Device-resident `*d_tok_id` and `*d_pos` pointers make the entire 64-layer + 248K LM-head + GPU Top-5 reduction static and capturable into a single `cudaGraphLaunch` per decode token, eliminating ~725 Windows WDDM kernel launches per token.
3. **Zero-Sync Memory Footprint:**
   - All 64 layers + `token_embd` + `output.weight` (`5.57 GiB`) + 48 GDN states + 16 KV caches + scratch buffers allocate **`5,922.6 MiB`** once in GDDR7 VRAM.

---

## 4. `genesis-ui` v0.5.0 Native Desktop Renderer

- **Compile-Time Static Styles:** All 8 themes in `src/themes.gen` resolve at compile time to static C17 `GenStyle` structs (`0 ns` runtime parsing).
- **3-Pass Zero-Malloc Layout (`29.9 µs/frame` at `1440×900`):** Flexbox + CSS Grid + Pass 2b greedy word-wrap height reflow (`wrap: true`) + Pass 3 `overflow: scroll` clipping, `WM_MOUSEWHEEL` offsets, and sorted `z_index` stacking contexts.
- **Separable Frosted-Glass Blur (`backdrop_blur`):** Two-pass O(1) sliding blur masked to exact rounded-rect SDF silhouettes for the floating composer (`z_index: 50`, `backdrop_blur: 10`) and 8-Theme Picker Popover (`z_index: 100`, `backdrop_blur: 14`).
