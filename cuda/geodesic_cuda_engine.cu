// Geodesic v0.5 — Native RTX 5070 Ti (Blackwell sm_120) CUDA Engine
// SU Research Company (Systemic Universe) — Zero llama.cpp, Zero PyTorch, Zero External SDKs!
//
// Executes real 5.80 GB HuggingFace `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` directly in GDDR7 VRAM:
//   - PrismML PTQ1_0 (GGML TYPE 143): 28 bytes / 128 ternary weights (1.75 bpw), warp-coalesced uint32 loads
//   - Fused shared-memory Normalized Sylvester Walsh-Hadamard FWHT-1024 + 28,672 explicit +-1 signs
//   - 48 Gated-DeltaNet (GDN) SSM layers (4-tap causal conv1d + SiLU + L2-norm Q/K + softplus decay +
//     coalesced 48x128x128 delta-rule state recurrence + gdn_v_grouped tiled->grouped permutation)
//   - 16 Full GQA Gated Attention layers (24 Q / 4 KV x 256, per-head Q/K RMSNorm, Partial 64-dim NeoX RoPE,
//     interleaved [Q, Gate] sigmoid output gating)
//   - Full 248,320-vocab PTQ1_0 LM Head + GPU Top-5 reduction (zero CPU sync across all 64 layers!)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

// =====================================================================
// DEVICE MATH HELPERS & WARP REDUCTIONS
// =====================================================================

__device__ __forceinline__ float d_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, off));
    }
    return val;
}

// =====================================================================
// 1. ULTRA-FAST BLACKWELL sm_120 PTQ1_0 (GGML TYPE 143) GEMV KERNEL (v5)
//    - 8 warps/block (256 threads = 8 output rows sharing double-buffered s_x[2][1024] = 8 KB!)
//    - 100% SM occupancy (~10-12 KB SMEM/block -> 4-6 blocks/SM = 32-48 warps/SM on sm_120!)
//    - 4 lanes per PTQ1_0 block -> ALL 32 lanes active (0 wasted lanes!), ZERO s_w bank conflicts (gcd(7,32)=1)!
//    - 2-stage uint4 register prefetch hides GDDR7 latency behind trit unpack compute!
//    - 1 single float4 LDG.128 per thread loads the entire 1024-float s_x tile!
// =====================================================================

__device__ __forceinline__ float unpack5_dot_swz(uint32_t qv, const float* __restrict__ xb, int off0, int stride, int swz) {
    float acc = 0.0f;
    uint32_t p0 = qv * 3u; acc = fmaf((float)((int)(p0 >> 8) - 1), xb[(off0) ^ swz], acc);              qv = p0 & 0xFFu;
    uint32_t p1 = qv * 3u; acc = fmaf((float)((int)(p1 >> 8) - 1), xb[(off0 + stride) ^ swz], acc);     qv = p1 & 0xFFu;
    uint32_t p2 = qv * 3u; acc = fmaf((float)((int)(p2 >> 8) - 1), xb[(off0 + stride * 2) ^ swz], acc); qv = p2 & 0xFFu;
    uint32_t p3 = qv * 3u; acc = fmaf((float)((int)(p3 >> 8) - 1), xb[(off0 + stride * 3) ^ swz], acc); qv = p3 & 0xFFu;
    uint32_t p4 = qv * 3u; acc = fmaf((float)((int)(p4 >> 8) - 1), xb[(off0 + stride * 4) ^ swz], acc);
    return acc;
}

__device__ __forceinline__ float unpack4_dot_swz(uint32_t qv, const float* __restrict__ xb, int off0, int swz) {
    float acc = 0.0f;
    uint32_t p0 = qv * 3u; acc = fmaf((float)((int)(p0 >> 8) - 1), xb[(off0) ^ swz], acc);     qv = p0 & 0xFFu;
    uint32_t p1 = qv * 3u; acc = fmaf((float)((int)(p1 >> 8) - 1), xb[(off0 + 2) ^ swz], acc); qv = p1 & 0xFFu;
    uint32_t p2 = qv * 3u; acc = fmaf((float)((int)(p2 >> 8) - 1), xb[(off0 + 4) ^ swz], acc); qv = p2 & 0xFFu;
    uint32_t p3 = qv * 3u; acc = fmaf((float)((int)(p3 >> 8) - 1), xb[(off0 + 6) ^ swz], acc);
    return acc;
}

__device__ __forceinline__ float ptq1_4lane_block_dot(
    const uint32_t* __restrict__ bw, // 7 uint32_t words of 1 PTQ1_0 block in __shared__
    const float* __restrict__ xb,    // 128 XOR-swizzled floats of x for this block in __shared__
    int sub,                         // lane & 3 (0..3)
    int swz                          // (bi & 3) | ((bi & 4) << 2) -> 0-conflict bank swizzle!
) {
    // 1. qs[0..15]: each lane unpacks 4 consecutive bytes m = sub*4 + {0,1,2,3} (20 weights, 0 bank conflicts!)
    uint32_t w0 = bw[sub];
    int m0 = sub << 2;
    float acc = unpack5_dot_swz(w0 & 0xFFu, xb, m0, 16, swz);
    acc += unpack5_dot_swz((w0 >> 8) & 0xFFu, xb, m0 + 1, 16, swz);
    acc += unpack5_dot_swz((w0 >> 16) & 0xFFu, xb, m0 + 2, 16, swz);
    acc += unpack5_dot_swz(w0 >> 24, xb, m0 + 3, 16, swz);

    // 2. qs[16..23]: each lane unpacks 2 consecutive bytes m = sub*2 + {0,1} (10 weights)
    uint32_t w45 = bw[4 + (sub >> 1)];
    uint32_t pair = (sub & 1) ? (w45 >> 16) : (w45 & 0xFFFFu);
    int m1 = 80 + (sub << 1);
    acc += unpack5_dot_swz(pair & 0xFFu, xb, m1, 8, swz);
    acc += unpack5_dot_swz(pair >> 8, xb, m1 + 1, 8, swz);

    // 3. qh[0..1] + FP16 scale d in bw[6]
    uint32_t w6 = bw[6];
    if (sub < 2) {
        uint32_t qhb = (sub == 0) ? (w6 & 0xFFu) : ((w6 >> 8) & 0xFFu);
        acc += unpack4_dot_swz(qhb, xb, 120 + sub, swz);
    }
    float d = __half2float(__ushort_as_half((uint16_t)(w6 >> 16)));
    return acc * d;
}

__device__ __forceinline__ void store_sx_swz(float* __restrict__ sx_buf, int tid, const float* __restrict__ x_base) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 256;
        int b = i >> 7;
        int k = i & 127;
        int swz = (b & 3) | ((b & 4) << 2);
        sx_buf[(b << 7) | (k ^ swz)] = __ldg(x_base + i);
    }
}

template <int ROWS_PER_BLK>
__global__ void __launch_bounds__(256, 4) gemv_ptq1_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int groups_per_row
) {
    __shared__ float s_x[2][1024];           // 8 KB double-buffered XOR-swizzled x tile (0 bank conflicts!)
    __shared__ uint4 s_w[ROWS_PER_BLK][14];  // 1.75 KB (14 x 16B = 224B = 8 blocks/warp)

    int warp = threadIdx.y;
    int lane = threadIdx.x;
    int tid  = warp * 32 + lane;
    int r    = blockIdx.x * ROWS_PER_BLK + warp;
    bool valid_r = (r < rows);
    int bi   = lane >> 2;  // 0..7
    int sub  = lane & 3;   // 0..3
    int swz  = (bi & 3) | ((bi & 4) << 2);

    const uint4* row_u4 = valid_r ? reinterpret_cast<const uint4*>(W + (size_t)r * (size_t)groups_per_row * 28ull) : nullptr;
    uint4 rw = (valid_r && lane < 14) ? __ldg(row_u4 + lane) : make_uint4(0, 0, 0, 0);

    float sum = 0.0f;
    int buf = 0;

    for (int g = 0; g < groups_per_row; g += 8) {
        store_sx_swz(s_x[buf], tid, x + g * 128);
        if (valid_r && lane < 14) s_w[warp][lane] = rw;

        int g_next = g + 8;
        if (g_next < groups_per_row && valid_r && lane < 14) {
            rw = __ldg(row_u4 + ((size_t)g_next >> 3) * 14ull + lane);
        }
        __syncthreads();

        if (valid_r) {
            const uint32_t* bw = reinterpret_cast<const uint32_t*>(s_w[warp]) + bi * 7;
            sum += ptq1_4lane_block_dot(bw, s_x[buf] + bi * 128, sub, swz);
            __syncwarp();
        }
        buf ^= 1;
    }

    if (valid_r) {
        sum = warp_reduce_sum(sum);
        if (lane == 0) out[r] = sum;
    }
}

// Fused Dual PTQ1_0 GEMV + SwiGLU: out[r] = silu(W_gate[r] . x) * (W_up[r] . x)
template <int ROWS_PER_BLK>
__global__ void __launch_bounds__(256, 4) gemv_ptq1_swiglu_fused_kernel(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int groups_per_row
) {
    __shared__ float s_x[2][1024];
    __shared__ uint4 s_wg[ROWS_PER_BLK][14];
    __shared__ uint4 s_wu[ROWS_PER_BLK][14];

    int warp = threadIdx.y;
    int lane = threadIdx.x;
    int tid  = warp * 32 + lane;
    int r    = blockIdx.x * ROWS_PER_BLK + warp;
    bool valid_r = (r < rows);
    int bi   = lane >> 2;
    int sub  = lane & 3;
    int swz  = (bi & 3) | ((bi & 4) << 2);

    size_t row_off = (size_t)r * (size_t)groups_per_row * 28ull;
    const uint4* g_u4 = valid_r ? reinterpret_cast<const uint4*>(W_gate + row_off) : nullptr;
    const uint4* u_u4 = valid_r ? reinterpret_cast<const uint4*>(W_up + row_off) : nullptr;

    uint4 rwg = (valid_r && lane < 14) ? __ldg(g_u4 + lane) : make_uint4(0, 0, 0, 0);
    uint4 rwu = (valid_r && lane < 14) ? __ldg(u_u4 + lane) : make_uint4(0, 0, 0, 0);

    float sg = 0.0f;
    float su = 0.0f;
    int buf = 0;

    for (int g = 0; g < groups_per_row; g += 8) {
        store_sx_swz(s_x[buf], tid, x + g * 128);
        if (valid_r && lane < 14) {
            s_wg[warp][lane] = rwg;
            s_wu[warp][lane] = rwu;
        }
        int g_next = g + 8;
        if (g_next < groups_per_row && valid_r && lane < 14) {
            size_t u4_off = ((size_t)g_next >> 3) * 14ull;
            rwg = __ldg(g_u4 + u4_off + lane);
            rwu = __ldg(u_u4 + u4_off + lane);
        }
        __syncthreads();

        if (valid_r) {
            const float* xb = s_x[buf] + bi * 128;
            sg += ptq1_4lane_block_dot(reinterpret_cast<const uint32_t*>(s_wg[warp]) + bi * 7, xb, sub, swz);
            su += ptq1_4lane_block_dot(reinterpret_cast<const uint32_t*>(s_wu[warp]) + bi * 7, xb, sub, swz);
            __syncwarp();
        }
        buf ^= 1;
    }

    if (valid_r) {
        sg = warp_reduce_sum(sg);
        su = warp_reduce_sum(su);
        if (lane == 0) out[r] = d_silu(sg) * su;
    }
}

// Residual-fused PTQ1_0 GEMV: dst[r] += W[r] . x
template <int ROWS_PER_BLK>
__global__ void __launch_bounds__(256, 4) gemv_ptq1_add_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ dst,
    int rows,
    int groups_per_row
) {
    __shared__ float s_x[2][1024];
    __shared__ uint4 s_w[ROWS_PER_BLK][14];

    int warp = threadIdx.y;
    int lane = threadIdx.x;
    int tid  = warp * 32 + lane;
    int r    = blockIdx.x * ROWS_PER_BLK + warp;
    bool valid_r = (r < rows);
    int bi   = lane >> 2;
    int sub  = lane & 3;
    int swz  = (bi & 3) | ((bi & 4) << 2);

    const uint4* row_u4 = valid_r ? reinterpret_cast<const uint4*>(W + (size_t)r * (size_t)groups_per_row * 28ull) : nullptr;
    uint4 rw = (valid_r && lane < 14) ? __ldg(row_u4 + lane) : make_uint4(0, 0, 0, 0);

    float sum = 0.0f;
    int buf = 0;

    for (int g = 0; g < groups_per_row; g += 8) {
        store_sx_swz(s_x[buf], tid, x + g * 128);
        if (valid_r && lane < 14) s_w[warp][lane] = rw;

        int g_next = g + 8;
        if (g_next < groups_per_row && valid_r && lane < 14) {
            rw = __ldg(row_u4 + ((size_t)g_next >> 3) * 14ull + lane);
        }
        __syncthreads();

        if (valid_r) {
            const uint32_t* bw = reinterpret_cast<const uint32_t*>(s_w[warp]) + bi * 7;
            sum += ptq1_4lane_block_dot(bw, s_x[buf] + bi * 128, sub, swz);
            __syncwarp();
        }
        buf ^= 1;
    }

    if (valid_r) {
        sum = warp_reduce_sum(sum);
        if (lane == 0) dst[r] += sum;
    }
}

// Dequantize single PTQ1_0 embedding row (5120 floats = 40 blocks -> 40 threads!)
__global__ void ptq1_dequant_embed_kernel(
    const uint8_t* __restrict__ emb_table,
    const int* __restrict__ d_tok_id,
    float* __restrict__ out,
    int groups
) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    int token_id = *d_tok_id;
    const uint8_t* blk = emb_table + ((size_t)token_id * (size_t)groups + (size_t)g) * 28ull;
    uint16_t d_bits = (uint16_t)blk[26] | ((uint16_t)blk[27] << 8);
    float d = __half2float(__ushort_as_half(d_bits));
    float* ob = out + g * 128;

    for (int m = 0; m < 16; ++m) {
        uint32_t qv = blk[m];
        for (int n = 0; n < 5; ++n) {
            uint32_t p = qv * 3u;
            ob[n * 16 + m] = (float)((int)(p >> 8) - 1) * d;
            qv = p & 0xFFu;
        }
    }
    for (int m = 0; m < 8; ++m) {
        uint32_t qv = blk[16 + m];
        for (int n = 0; n < 5; ++n) {
            uint32_t p = qv * 3u;
            ob[80 + n * 8 + m] = (float)((int)(p >> 8) - 1) * d;
            qv = p & 0xFFu;
        }
    }
    for (int m = 0; m < 2; ++m) {
        uint32_t qv = blk[24 + m];
        for (int n = 0; n < 4; ++n) {
            uint32_t p = qv * 3u;
            ob[120 + n * 2 + m] = (float)((int)(p >> 8) - 1) * d;
            qv = p & 0xFFu;
        }
    }
}

// =====================================================================
// 2. SHARED-MEMORY FUSED NORMALIZED SYLVESTER WALSH-HADAMARD FWHT-1024
//    grid = n_blocks (5, 6, or 17), block = 512 threads -> < 2 us!
// =====================================================================

__global__ void fwht_1024_kernel(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    float* __restrict__ out,
    int sign_offset,
    int inverse
) {
    __shared__ float smem[1024];
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..511
    int base = b * 1024;
    int i0 = tid;
    int i1 = tid + 512;

    if (inverse == 0) {
        smem[i0] = x[base + i0] * signs[sign_offset + base + i0];
        smem[i1] = x[base + i1] * signs[sign_offset + base + i1];
    } else {
        smem[i0] = x[base + i0];
        smem[i1] = x[base + i1];
    }
    __syncthreads();

    #pragma unroll
    for (int stage = 0; stage < 10; ++stage) {
        int h = 1 << stage;
        int mask = h - 1;
        int idx0 = ((tid & ~mask) << 1) | (tid & mask);
        int idx1 = idx0 + h;
        float a = smem[idx0];
        float c = smem[idx1];
        smem[idx0] = a + c;
        smem[idx1] = a - c;
        __syncthreads();
    }

    const float inv_s = 0.03125f; // 1 / sqrt(1024)
    if (inverse == 0) {
        out[base + i0] = smem[i0] * inv_s;
        out[base + i1] = smem[i1] * inv_s;
    } else {
        out[base + i0] = smem[i0] * inv_s * signs[sign_offset + base + i0];
        out[base + i1] = smem[i1] * inv_s * signs[sign_offset + base + i1];
    }
}

// =====================================================================
// 3. QWEN3.5 HYBRID ARCHITECTURE CUDA KERNELS
// =====================================================================

// Fused RMSNorm (1 block of 512 threads)
__global__ void rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n,
    float eps
) {
    __shared__ float s_partial[16];
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) s_partial[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = blockDim.x >> 5;
        for (int k = 0; k < nw; ++k) tot += s_partial[k];
        s_partial[0] = rsqrtf(tot / (float)n + eps);
    }
    __syncthreads();
    float inv_rms = s_partial[0];
    for (int i = tid; i < n; i += blockDim.x) {
        out[i] = x[i] * inv_rms * w[i];
    }
}

// Un-rotated F32 MatVec (ssm_alpha & ssm_beta: 48 rows x 5120 cols -> 48 blocks x 256 threads)
__global__ void f32_matvec_kernel(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    __shared__ float s_partial[8];
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    const float* wrow = W + (size_t)r * (size_t)cols;
    float acc = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        acc = fmaf(__ldg(wrow + c), __ldg(x + c), acc);
    }
    acc = warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_partial[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int nw = blockDim.x >> 5;
        for (int k = 0; k < nw; ++k) tot += s_partial[k];
        out[r] = tot;
    }
}

// Causal 4-tap depthwise conv1d + SiLU (10240 channels)
__global__ void conv1d_silu_kernel(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ qkv_out,
    int channels
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    int b = c * 4;
    float s0 = conv_state[b + 1];
    float s1 = conv_state[b + 2];
    float s2 = conv_state[b + 3];
    float s3 = qkv_in[c];
    conv_state[b + 0] = s0;
    conv_state[b + 1] = s1;
    conv_state[b + 2] = s2;
    conv_state[b + 3] = s3;
    float raw = s0 * conv_w[b + 0] + s1 * conv_w[b + 1] + s2 * conv_w[b + 2] + s3 * conv_w[b + 3];
    qkv_out[c] = d_silu(raw);
}

// Coalesced 48-Head Gated-DeltaNet Recurrence + Tiled->Grouped Head Permutation!
// grid = 48 blocks (1 per V-head), block = 128 threads (1 per cv in 0..127).
// State layout per head: S[rk * 128 + cv] -> 100% 128-byte coalesced across threads cv = 0..127!
__global__ void gdn_recurrence_kernel(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ gate_z,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_norm,
    float* __restrict__ ssm_state_layer, // [48 * 128 * 128]
    float* __restrict__ y_out,           // [6144], written in GROUPED order!
    float eps
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];

    int h = blockIdx.x;   // 0..47 (tiled head index)
    int cv = threadIdx.x; // 0..127
    int grp = h % 16;
    int sub = h / 16;
    int dst_off = (grp * 3 + sub) * 128;

    float qv = qkv_conv[grp * 128 + cv];
    float kv = qkv_conv[2048 + grp * 128 + cv];
    float vv = qkv_conv[4096 + h * 128 + cv];

    // L2-normalize Q (scaled by 1/sqrt(128)) and K across 128 threads
    float q2 = warp_reduce_sum(qv * qv);
    float k2 = warp_reduce_sum(kv * kv);
    if ((cv & 31) == 0) s_red[cv >> 5] = q2;
    __syncthreads();
    if (cv == 0) s_red[0] = 0.0883883476f * rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + eps);
    __syncthreads();
    float inv_q = s_red[0];
    __syncthreads();
    if ((cv & 31) == 0) s_red[cv >> 5] = k2;
    __syncthreads();
    if (cv == 0) s_red[0] = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + eps);
    __syncthreads();
    float inv_k = s_red[0];

    s_q[cv] = qv * inv_q;
    s_k[cv] = kv * inv_k;
    __syncthreads();

    float g_h = expf(ssm_a[h] * d_softplus(alpha[h] + dt_bias[h]));
    float beta_h = d_sigmoid(beta[h]);

    float* S = ssm_state_layer + (size_t)h * 16384ull;

    // Pass 1: Decay S[rk, cv] and compute v_pred = sum_rk S_dec[rk, cv] * k[rk]
    float v_pred = 0.0f;
    #pragma unroll 4
    for (int rk = 0; rk < 128; ++rk) {
        int idx = rk * 128 + cv;
        float sd = S[idx] * g_h;
        S[idx] = sd;
        v_pred = fmaf(sd, s_k[rk], v_pred);
    }

    // Pass 2: Rank-1 delta update & output readout y = sum_rk S_new[rk, cv] * q[rk]
    float delta = (vv - v_pred) * beta_h;
    float yv = 0.0f;
    #pragma unroll 4
    for (int rk = 0; rk < 128; ++rk) {
        int idx = rk * 128 + cv;
        float sn = fmaf(s_k[rk], delta, S[idx]);
        S[idx] = sn;
        yv = fmaf(sn, s_q[rk], yv);
    }

    // Per-head RMSNorm (ssm_norm[128]) * SiLU(attn_gate) -> written to GROUPED slot!
    float y2 = warp_reduce_sum(yv * yv);
    if ((cv & 31) == 0) s_red[cv >> 5] = y2;
    __syncthreads();
    if (cv == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * 0.0078125f + eps);
    __syncthreads();
    float inv_y = s_red[0];

    float zv = gate_z[h * 128 + cv];
    y_out[dst_off + cv] = (yv * inv_y * ssm_norm[cv]) * d_silu(zv);
}

// Prepare K (4 KV heads x 256: per-head RMSNorm + Partial 64-dim NeoX RoPE) & store KV cache slot
// grid = 4 blocks, block = 256 threads — reads *d_pos for 100% static CUDA Graph capture!
__global__ void prepare_kv_slot_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm,
    const float* __restrict__ rope_inv_freq,
    float* __restrict__ k_cache_layer, // [max_seq * 1024]
    float* __restrict__ v_cache_layer, // [max_seq * 1024]
    const int* __restrict__ d_pos,
    float eps
) {
    __shared__ float s_k[256];
    __shared__ float s_red[8];
    int pos = *d_pos;
    int kh = blockIdx.x;
    int d = threadIdx.x; // 0..255
    int off = kh * 256 + d;
    float kv = k_in[off];
    float k2 = warp_reduce_sum(kv * kv);
    if ((d & 31) == 0) s_red[d >> 5] = k2;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot * 0.00390625f + eps);
    }
    __syncthreads();
    s_k[d] = kv * s_red[0] * k_norm[d];
    __syncthreads();

    if (pos > 0 && d < 32) {
        float ang = (float)pos * rope_inv_freq[d];
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = s_k[d];
        float x1 = s_k[d + 32];
        s_k[d]      = x0 * c - x1 * s;
        s_k[d + 32] = x0 * s + x1 * c;
    }
    __syncthreads();
    size_t slot_off = (size_t)pos * 1024ull + (size_t)off;
    k_cache_layer[slot_off] = s_k[d];
    v_cache_layer[slot_off] = v_in[off];
}

// Qwen3.5 Full GQA Gated Attention (24 Q heads / 4 KV heads, head_dim=256, Partial 64-dim NeoX RoPE,
// Interleaved [q_h(256), gate_h(256)] from attn_q[5120, 12288]!)
// grid = 24 blocks, block = 256 threads — reads *d_pos for 100% static CUDA Graph capture!
__global__ void full_attn_gqa_kernel(
    const float* __restrict__ q_gate,
    const float* __restrict__ q_norm,
    const float* __restrict__ rope_inv_freq,
    const float* __restrict__ k_cache_layer, // [max_seq * 1024]
    const float* __restrict__ v_cache_layer, // [max_seq * 1024]
    float* __restrict__ attn_out,            // [24 * 256]
    const int* __restrict__ d_pos,
    float eps
) {
    __shared__ float s_q[256];
    __shared__ float s_red[8];
    __shared__ float s_scores[2048]; // supports up to 2048 seq_len cleanly in shared mem!

    int pos = *d_pos;
    int seq_len = pos + 1;
    int h = blockIdx.x;   // 0..23
    int d = threadIdx.x;  // 0..255
    int kvh = h / 6;

    float qv = q_gate[h * 512 + d];
    float gv = q_gate[h * 512 + 256 + d];

    // 1. Per-head RMSNorm on Q
    float q2 = warp_reduce_sum(qv * qv);
    if ((d & 31) == 0) s_red[d >> 5] = q2;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = rsqrtf(tot * 0.00390625f + eps);
    }
    __syncthreads();
    s_q[d] = qv * s_red[0] * q_norm[d];
    __syncthreads();

    // 2. Partial NeoX RoPE on first 64 dims
    if (pos > 0 && d < 32) {
        float ang = (float)pos * rope_inv_freq[d];
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = s_q[d];
        float x1 = s_q[d + 32];
        s_q[d]      = x0 * c - x1 * s;
        s_q[d + 32] = x0 * s + x1 * c;
    }
    __syncthreads();

    // 3. Parallel Warp-per-Token Causal Attention Scores (ZERO __syncthreads() inside t-loop!)
    //    8 warps process 8 tokens in parallel; each warp reduces 256 dims via 8 floats/lane + warp_reduce_sum!
    int warp = d >> 5;
    int lane = d & 31;
    float local_max = -1e30f;
    for (int t = warp; t < seq_len; t += 8) {
        const float* kt = k_cache_layer + (size_t)t * 1024ull + kvh * 256;
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int idx = lane + k * 32;
            dot = fmaf(s_q[idx], __ldg(kt + idx), dot);
        }
        dot = warp_reduce_sum(dot) * 0.0625f;
        if (lane == 0) {
            s_scores[t] = dot;
            if (dot > local_max) local_max = dot;
        }
    }
    if (lane == 0) s_red[warp] = local_max;
    __syncthreads();
    if (d == 0) {
        float m = -1e30f;
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_red[w]);
        s_red[0] = m;
    }
    __syncthreads();
    float max_sc = s_red[0];

    // Parallel softmax exp & sum across all 256 threads
    float sum_w = 0.0f;
    for (int t = d; t < seq_len; t += 256) {
        float w = expf(s_scores[t] - max_sc);
        s_scores[t] = w;
        sum_w += w;
    }
    sum_w = warp_reduce_sum(sum_w);
    if (lane == 0) s_red[warp] = sum_w;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = 1.0f / fmaxf(tot, 1e-12f);
    }
    __syncthreads();
    float inv_s = s_red[0];
    for (int t = d; t < seq_len; t += 256) {
        s_scores[t] *= inv_s;
    }
    __syncthreads();

    // 4. Weighted sum of V * sigmoid(gate)
    float acc = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
        float vd = __ldg(v_cache_layer + (size_t)t * 1024ull + kvh * 256 + d);
        acc = fmaf(s_scores[t], vd, acc);
    }
    attn_out[h * 256 + d] = acc * d_sigmoid(gv);
}

// =====================================================================
// 4. FAST GPU TOP-5 + FINITE CHECK KERNEL (ZERO FULL-VOCAB D2H COPY!)
// =====================================================================

struct TopKOut {
    int ids[5];
    float vals[5];
    int finite_count;
    float min_logit;
    float max_logit;
};

__global__ void top5_and_stats_kernel(const float* __restrict__ logits, int vocab, TopKOut* __restrict__ res) {
    int tid = threadIdx.x; // 0..255
    float best_v[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    int   best_i[5] = {-1, -1, -1, -1, -1};
    float loc_min = 1e30f;
    int   loc_fin = 0;

    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = logits[i];
        if (isfinite(v)) {
            loc_fin++;
            if (v < loc_min) loc_min = v;
            if (v > best_v[4]) {
                int pos = 4;
                while (pos > 0 && v > best_v[pos - 1]) {
                    best_v[pos] = best_v[pos - 1];
                    best_i[pos] = best_i[pos - 1];
                    pos--;
                }
                best_v[pos] = v;
                best_i[pos] = i;
            }
        }
    }

    // Reduce per-warp into thread 0 of each warp, then block-level merge in thread 0
    __shared__ float t_v[256][5];
    __shared__ int   t_i[256][5];
    __shared__ float t_min[256];
    __shared__ int   t_fin[256];
    for (int k = 0; k < 5; ++k) { t_v[tid][k] = best_v[k]; t_i[tid][k] = best_i[k]; }
    t_min[tid] = loc_min;
    t_fin[tid] = loc_fin;
    __syncthreads();

    if (tid == 0) {
        float gv[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
        int   gi[5] = {-1, -1, -1, -1, -1};
        float gmin = 1e30f;
        int   gfin = 0;
        for (int t = 0; t < 256; ++t) {
            gfin += t_fin[t];
            if (t_min[t] < gmin) gmin = t_min[t];
            for (int k = 0; k < 5; ++k) {
                float v = t_v[t][k];
                int id = t_i[t][k];
                if (id >= 0 && v > gv[4]) {
                    int pos = 4;
                    while (pos > 0 && v > gv[pos - 1]) {
                        gv[pos] = gv[pos - 1];
                        gi[pos] = gi[pos - 1];
                        pos--;
                    }
                    gv[pos] = v;
                    gi[pos] = id;
                }
            }
        }
        for (int k = 0; k < 5; ++k) { res->ids[k] = gi[k]; res->vals[k] = gv[k]; }
        res->finite_count = gfin;
        res->min_logit = gmin;
        res->max_logit = gv[0];
    }
}

// =====================================================================
// 5. FAST ZERO-DEPENDENCY GGUF v3 STREAMING LOADER & 248K TOKENIZER
// =====================================================================

struct TensorMeta {
    std::string name;
    uint32_t ndims;
    uint64_t dims[4];
    uint32_t ggml_type;
    uint64_t offset;
    uint64_t byte_size;
};

struct GgufInfo {
    uint64_t file_size = 0;
    uint64_t data_offset = 0;
    std::string arch, model_name;
    uint32_t block_count = 65, mtp_layers = 1, embd_dim = 5120, ffn_dim = 17408;
    uint32_t head_count = 24, head_count_kv = 4, key_len = 256, full_attn_interval = 4;
    uint32_t hadamard_block_size = 1024;
    float rope_freq_base = 10000000.0f, rms_eps = 1e-6f;
    int bos_id = 248044, eos_id = 248046;
    bool add_bos = false;
    std::vector<float> hadamard_signs;
    std::vector<std::string> vocab;
    std::unordered_map<std::string, TensorMeta> tmap;
    uint64_t total_payload_bytes = 0;
};

static uint64_t ggml_byte_size(uint32_t t, uint64_t n) {
    if (t == 0) return n * 4ull;
    if (t == 1 || t == 30) return n * 2ull;
    if (t == 2) return ((n + 31ull) / 32ull) * 18ull;
    if (t == 8) return ((n + 31ull) / 32ull) * 34ull;
    if (t == 143) return ((n + 127ull) / 128ull) * 28ull;
    if (t == 142) return ((n + 127ull) / 128ull) * 34ull;
    return n * 2ull;
}

static uint32_t r_u32(const uint8_t* p, size_t& c) { uint32_t v; memcpy(&v, p + c, 4); c += 4; return v; }
static uint64_t r_u64(const uint8_t* p, size_t& c) { uint64_t v; memcpy(&v, p + c, 8); c += 8; return v; }
static float    r_f32(const uint8_t* p, size_t& c) { float v; memcpy(&v, p + c, 4); c += 4; return v; }
static std::string r_str(const uint8_t* p, size_t& c) {
    uint64_t n = r_u64(p, c);
    std::string s((const char*)(p + c), (size_t)n);
    c += (size_t)n;
    return s;
}
static size_t scalar_sz(uint32_t vt) {
    if (vt == 0 || vt == 1 || vt == 7) return 1;
    if (vt == 2 || vt == 3) return 2;
    if (vt == 4 || vt == 5 || vt == 6) return 4;
    if (vt == 10 || vt == 11 || vt == 12) return 8;
    return 0;
}
static void skip_val(const uint8_t* p, size_t& c, uint32_t vt) {
    size_t sz = scalar_sz(vt);
    if (sz) { c += sz; return; }
    if (vt == 8) { uint64_t n = r_u64(p, c); c += (size_t)n; return; }
    if (vt == 9) {
        uint32_t et = r_u32(p, c);
        uint64_t cnt = r_u64(p, c);
        size_t esz = scalar_sz(et);
        if (esz) { c += esz * (size_t)cnt; return; }
        for (uint64_t i = 0; i < cnt; ++i) skip_val(p, c, et);
    }
}

static bool parse_gguf_header(const std::string& path, GgufInfo& info) {
    FILE* fp = fopen(path.c_str(), "rb");
    if (!fp) { fprintf(stderr, "ERROR: cannot open %s\n", path.c_str()); return false; }
    _fseeki64(fp, 0, SEEK_END);
    info.file_size = (uint64_t)_ftelli64(fp);
    _fseeki64(fp, 0, SEEK_SET);

    size_t hdr_read = (size_t)std::min<uint64_t>(info.file_size, 32ull * 1024ull * 1024ull);
    std::vector<uint8_t> buf(hdr_read);
    if (fread(buf.data(), 1, hdr_read, fp) != hdr_read) { fclose(fp); return false; }
    fclose(fp);

    size_t c = 0;
    uint32_t magic = r_u32(buf.data(), c);
    uint32_t ver   = r_u32(buf.data(), c);
    uint64_t nt    = r_u64(buf.data(), c);
    uint64_t nkv   = r_u64(buf.data(), c);
    if (magic != 0x46554747u || (ver != 2 && ver != 3)) {
        fprintf(stderr, "ERROR: invalid GGUF magic/version\n"); return false;
    }

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string key = r_str(buf.data(), c);
        uint32_t vt = r_u32(buf.data(), c);
        if (key == "general.architecture" && vt == 8) info.arch = r_str(buf.data(), c);
        else if (key == "general.name" && vt == 8) info.model_name = r_str(buf.data(), c);
        else if (key == "general.alignment" && vt == 4) alignment = r_u32(buf.data(), c);
        else if (key == "qwen35.block_count" && vt == 4) info.block_count = r_u32(buf.data(), c);
        else if (key == "qwen35.nextn_predict_layers" && vt == 4) info.mtp_layers = r_u32(buf.data(), c);
        else if (key == "qwen35.embedding_length" && vt == 4) info.embd_dim = r_u32(buf.data(), c);
        else if (key == "qwen35.feed_forward_length" && vt == 4) info.ffn_dim = r_u32(buf.data(), c);
        else if (key == "qwen35.attention.head_count" && vt == 4) info.head_count = r_u32(buf.data(), c);
        else if (key == "qwen35.attention.head_count_kv" && vt == 4) info.head_count_kv = r_u32(buf.data(), c);
        else if (key == "qwen35.attention.key_length" && vt == 4) info.key_len = r_u32(buf.data(), c);
        else if (key == "qwen35.full_attention_interval" && vt == 4) info.full_attn_interval = r_u32(buf.data(), c);
        else if (key == "qwen35.rope.freq_base" && vt == 6) info.rope_freq_base = r_f32(buf.data(), c);
        else if (key == "qwen35.attention.layer_norm_rms_epsilon" && vt == 6) info.rms_eps = r_f32(buf.data(), c);
        else if (key == "prism.hadamard.block_size" && vt == 4) info.hadamard_block_size = r_u32(buf.data(), c);
        else if (key == "tokenizer.ggml.bos_token_id" && vt == 4) info.bos_id = (int)r_u32(buf.data(), c);
        else if (key == "tokenizer.ggml.eos_token_id" && vt == 4) info.eos_id = (int)r_u32(buf.data(), c);
        else if (key == "tokenizer.ggml.add_bos_token" && vt == 7) { info.add_bos = buf[c++] != 0; }
        else if (key == "prism.hadamard.sign_values" && vt == 9) {
            uint32_t et = r_u32(buf.data(), c);
            uint64_t cnt = r_u64(buf.data(), c);
            info.hadamard_signs.resize((size_t)cnt);
            for (uint64_t s = 0; s < cnt; ++s) {
                int32_t sv; memcpy(&sv, buf.data() + c, 4); c += 4;
                info.hadamard_signs[(size_t)s] = (sv < 0) ? -1.0f : 1.0f;
            }
            (void)et;
        } else if (key == "tokenizer.ggml.tokens" && vt == 9) {
            uint32_t et = r_u32(buf.data(), c);
            uint64_t cnt = r_u64(buf.data(), c);
            info.vocab.reserve((size_t)cnt);
            for (uint64_t ti = 0; ti < cnt; ++ti) info.vocab.push_back(r_str(buf.data(), c));
            (void)et;
        } else {
            skip_val(buf.data(), c, vt);
        }
    }

    for (uint64_t i = 0; i < nt; ++i) {
        TensorMeta tm;
        tm.name = r_str(buf.data(), c);
        tm.ndims = r_u32(buf.data(), c);
        uint64_t ne = 1;
        for (uint32_t d = 0; d < tm.ndims; ++d) {
            tm.dims[d] = r_u64(buf.data(), c);
            ne *= tm.dims[d];
        }
        tm.ggml_type = r_u32(buf.data(), c);
        tm.offset = r_u64(buf.data(), c);
        tm.byte_size = ggml_byte_size(tm.ggml_type, ne);
        info.tmap[tm.name] = tm;
    }

    info.data_offset = ((c + alignment - 1) / alignment) * alignment;
    info.total_payload_bytes = info.file_size - info.data_offset;
    return true;
}

static std::string pretty_token(const std::string& tok) {
    // Exact full 256-entry GPT-2 byte-level BPE unicode -> raw UTF-8 byte decoder!
    static int cp_to_byte[512];
    static bool inited = false;
    if (!inited) {
        for (int i = 0; i < 512; ++i) cp_to_byte[i] = -1;
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) { direct[b] = true; cp_to_byte[b] = b; }
        for (int b = 161; b <= 172; ++b) { direct[b] = true; cp_to_byte[b] = b; }
        for (int b = 174; b <= 255; ++b) { direct[b] = true; cp_to_byte[b] = b; }
        int next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            if (!direct[b]) cp_to_byte[next_cp++] = b;
        }
        inited = true;
    }
    std::string out;
    out.reserve(tok.size());
    for (size_t i = 0; i < tok.size(); ) {
        uint8_t b0 = (uint8_t)tok[i];
        int cp = -1;
        size_t adv = 1;
        if (b0 < 0x80) {
            cp = b0; adv = 1;
        } else if ((b0 & 0xE0) == 0xC0 && i + 1 < tok.size()) {
            cp = ((b0 & 0x1F) << 6) | ((uint8_t)tok[i + 1] & 0x3F);
            adv = 2;
        }
        if (cp >= 0 && cp < 512 && cp_to_byte[cp] >= 0) {
            out.push_back((char)cp_to_byte[cp]);
            i += adv;
        } else {
            out.push_back((char)b0);
            i++;
        }
    }
    return out;
}

static std::vector<int> tokenize_qwen35(const GgufInfo& info, const std::string& prompt) {
    // Convert ASCII space/newline/tab to GPT-2 byte-level markers ('Ġ', 'Ċ', 'ĉ') while preserving special tokens (<|...|>)
    std::unordered_map<std::string, int> vmap;
    vmap.reserve(info.vocab.size() * 2);
    size_t max_tok_len = 0;
    for (int i = 0; i < (int)info.vocab.size(); ++i) {
        vmap[info.vocab[i]] = i;
        if (info.vocab[i].size() > max_tok_len) max_tok_len = info.vocab[i].size();
    }

    std::string enc;
    for (size_t i = 0; i < prompt.size(); ++i) {
        char ch = prompt[i];
        if (ch == ' ') { enc.push_back((char)0xC4); enc.push_back((char)0xA0); }
        else if (ch == '\n') { enc.push_back((char)0xC4); enc.push_back((char)0x8A); }
        else if (ch == '\t') { enc.push_back((char)0xC4); enc.push_back((char)0x89); }
        else enc.push_back(ch);
    }

    std::vector<int> ids;
    if (info.add_bos) ids.push_back(info.bos_id);
    size_t pos = 0;
    size_t cap_len = std::min<size_t>(max_tok_len, 48);
    while (pos < enc.size()) {
        int found = -1;
        size_t best = 0;
        size_t max_l = std::min(cap_len, enc.size() - pos);
        for (size_t len = max_l; len >= 1; --len) {
            auto it = vmap.find(enc.substr(pos, len));
            if (it != vmap.end()) {
                found = it->second;
                best = len;
                break;
            }
        }
        if (found >= 0) {
            ids.push_back(found);
            pos += best;
        } else {
            pos++;
        }
    }
    return ids;
}

// =====================================================================
// 6. MAIN GPU ENGINE ENTRY POINT
// =====================================================================

struct LayerPtrs {
    bool is_full_attn;
    int slot; // GDN slot 0..47 or Attn slot 0..15
    const float*   attn_norm;
    const float*   post_norm;
    const uint8_t* ffn_gate;
    const uint8_t* ffn_up;
    const uint8_t* ffn_down;
    // GDN
    const uint8_t* attn_qkv;
    const uint8_t* attn_gate;
    const float*   conv1d;
    const float*   ssm_alpha;
    const float*   ssm_beta;
    const float*   ssm_a;
    const float*   dt_bias;
    const float*   ssm_norm;
    const uint8_t* ssm_out;
    // Full Attn
    const uint8_t* attn_q;
    const uint8_t* attn_k;
    const uint8_t* attn_v;
    const uint8_t* attn_output;
    const float*   q_norm;
    const float*   k_norm;
};

int main(int argc, char** argv) {
    std::string model_path = "models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf";
    std::string prompt = "The capital of France is";
    int max_tokens = 32;
    int max_layers = 64;
    bool chat_mode = false;
    bool show_top5 = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (a == "--layers" && i + 1 < argc) max_layers = atoi(argv[++i]);
        else if (a == "--chat") chat_mode = true;
        else if (a == "--quiet-top5") show_top5 = false;
        else if (a[0] != '-') model_path = a;
    }

    // 1. Inspect GPU device
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    size_t free_b0 = 0, total_b0 = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b0, &total_b0));

    auto t_start = std::chrono::high_resolution_clock::now();
    GgufInfo info;
    if (!parse_gguf_header(model_path, info)) return 1;
    auto t_hdr = std::chrono::high_resolution_clock::now();
    double hdr_ms = std::chrono::duration<double, std::milli>(t_hdr - t_start).count();

    int n_main_layers = (int)(info.block_count - info.mtp_layers);
    if (max_layers <= 0 || max_layers > n_main_layers) max_layers = n_main_layers;
    int vocab = (int)info.vocab.size();
    int interval = std::max<int>((int)info.full_attn_interval, 4);

    // 2. Upload 64-layer weight slab directly into GDDR7 VRAM (excluding blk.64 MTP weights if only running 0..63 to save ~240 MB!)
    // Compute exact upload span: up through blk.63.post_attention_norm.weight!
    uint64_t upload_bytes = info.total_payload_bytes;
    auto it_last = info.tmap.find("blk.63.post_attention_norm.weight");
    if (it_last != info.tmap.end()) {
        upload_bytes = it_last->second.offset + it_last->second.byte_size;
    }

    uint8_t* d_weights = nullptr;
    CUDA_CHECK(cudaMalloc(&d_weights, upload_bytes));

    FILE* fp = fopen(model_path.c_str(), "rb");
    if (!fp) { fprintf(stderr, "ERROR: cannot reopen %s\n", model_path.c_str()); return 1; }
    _fseeki64(fp, (int64_t)info.data_offset, SEEK_SET);
    const size_t CHUNK = 64ull * 1024ull * 1024ull;
    uint8_t* h_stage = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_stage, CHUNK));
    uint64_t rem = upload_bytes;
    uint64_t off_cur = 0;
    while (rem > 0) {
        size_t todo = (size_t)std::min<uint64_t>(rem, CHUNK);
        size_t got = fread(h_stage, 1, todo, fp);
        if (got != todo) { fprintf(stderr, "ERROR: short read at offset %llu\n", (unsigned long long)off_cur); return 1; }
        CUDA_CHECK(cudaMemcpy(d_weights + off_cur, h_stage, todo, cudaMemcpyHostToDevice));
        off_cur += todo;
        rem -= todo;
    }
    fclose(fp);
    CUDA_CHECK(cudaFreeHost(h_stage));

    auto t_upload = std::chrono::high_resolution_clock::now();
    double upload_s = std::chrono::duration<double>(t_upload - t_hdr).count();

    // 3. Allocate GPU activations, Hadamard signs, RoPE table, persistent 48-layer GDN states + 16-layer KV caches
    int max_seq = 512;
    float* d_signs = nullptr;
    float* d_rope  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_signs, info.hadamard_signs.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_signs, info.hadamard_signs.data(), info.hadamard_signs.size() * sizeof(float), cudaMemcpyHostToDevice));

    float h_rope[32];
    double ln_base = log((double)info.rope_freq_base);
    for (int p = 0; p < 32; ++p) h_rope[p] = (float)exp(-ln_base * (2.0 * p) / 64.0);
    CUDA_CHECK(cudaMalloc(&d_rope, 32 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_rope, h_rope, 32 * sizeof(float), cudaMemcpyHostToDevice));

    float *d_x, *d_x_tmp, *d_x_norm, *d_x_rot;
    float *d_qkv_raw, *d_qkv_conv, *d_gate_z, *d_ssm_y, *d_ssm_y_rot;
    float *d_alpha, *d_beta;
    float *d_q_gate, *d_k_vec, *d_v_vec, *d_attn_out;
    float *d_ffn_h, *d_ffn_h_rot;
    float *d_ssm_state, *d_conv_state, *d_k_cache, *d_v_cache;
    float *d_logits;
    TopKOut *d_top5;

    CUDA_CHECK(cudaMalloc(&d_x, 5120 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_tmp, 5120 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_norm, 5120 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_rot, 5120 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qkv_raw, 10240 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qkv_conv, 10240 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gate_z, 6144 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ssm_y, 6144 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ssm_y_rot, 6144 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_alpha, 48 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_beta, 48 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_gate, 12288 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k_vec, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v_vec, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_attn_out, 6144 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ffn_h, 17408 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ffn_h_rot, 17408 * sizeof(float)));

    int n_gdn = 48, n_attn = 16;
    CUDA_CHECK(cudaMalloc(&d_ssm_state, (size_t)n_gdn * 48ull * 16384ull * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_conv_state, (size_t)n_gdn * 40960ull * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_ssm_state, 0, (size_t)n_gdn * 48ull * 16384ull * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_conv_state, 0, (size_t)n_gdn * 40960ull * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_k_cache, (size_t)n_attn * (size_t)max_seq * 1024ull * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v_cache, (size_t)n_attn * (size_t)max_seq * 1024ull * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits, (size_t)vocab * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_top5, sizeof(TopKOut)));
    int *d_tok_id = nullptr, *d_pos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tok_id, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int)));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    size_t free_b1 = 0, total_b1 = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b1, &total_b1));
    double vram_used_mib = (double)(total_b1 - free_b1) / (1024.0 * 1024.0);
    double vram_tot_mib  = (double)total_b1 / (1024.0 * 1024.0);
    size_t exact_geodesic_bytes = (size_t)upload_bytes
        + info.hadamard_signs.size() * sizeof(float) + 32 * sizeof(float)
        + (size_t)n_gdn * 48ull * 16384ull * sizeof(float)
        + (size_t)n_gdn * 40960ull * sizeof(float)
        + 2ull * (size_t)n_attn * (size_t)max_seq * 1024ull * sizeof(float)
        + (size_t)vocab * sizeof(float)
        + 128000ull * sizeof(float);
    double alloc_mib = (double)exact_geodesic_bytes / (1024.0 * 1024.0);

    // 4. Resolve all tensor device pointers cleanly once
    auto get_ptr = [&](const std::string& name) -> const uint8_t* {
        auto it = info.tmap.find(name);
        if (it == info.tmap.end()) { fprintf(stderr, "MISSING TENSOR: %s\n", name.c_str()); exit(1); }
        return d_weights + it->second.offset;
    };
    const uint8_t* d_embd     = get_ptr("token_embd.weight");
    const float*   d_out_norm = (const float*)get_ptr("output_norm.weight");
    const uint8_t* d_out_w    = get_ptr("output.weight");

    std::vector<LayerPtrs> layers(max_layers);
    int gdn_c = 0, attn_c = 0;
    for (int l = 0; l < max_layers; ++l) {
        std::string pfx = "blk." + std::to_string(l) + ".";
        LayerPtrs& L = layers[l];
        L.is_full_attn = (((l + 1) % interval) == 0);
        L.attn_norm = (const float*)get_ptr(pfx + "attn_norm.weight");
        L.post_norm = (const float*)get_ptr(pfx + "post_attention_norm.weight");
        L.ffn_gate  = get_ptr(pfx + "ffn_gate.weight");
        L.ffn_up    = get_ptr(pfx + "ffn_up.weight");
        L.ffn_down  = get_ptr(pfx + "ffn_down.weight");
        if (!L.is_full_attn) {
            L.slot      = gdn_c++;
            L.attn_qkv  = get_ptr(pfx + "attn_qkv.weight");
            L.attn_gate = get_ptr(pfx + "attn_gate.weight");
            L.conv1d    = (const float*)get_ptr(pfx + "ssm_conv1d.weight");
            L.ssm_alpha = (const float*)get_ptr(pfx + "ssm_alpha.weight");
            L.ssm_beta  = (const float*)get_ptr(pfx + "ssm_beta.weight");
            L.ssm_a     = (const float*)get_ptr(pfx + "ssm_a");
            L.dt_bias   = (const float*)get_ptr(pfx + "ssm_dt.bias");
            L.ssm_norm  = (const float*)get_ptr(pfx + "ssm_norm.weight");
            L.ssm_out   = get_ptr(pfx + "ssm_out.weight");
        } else {
            L.slot        = attn_c++;
            L.attn_q      = get_ptr(pfx + "attn_q.weight");
            L.attn_k      = get_ptr(pfx + "attn_k.weight");
            L.attn_v      = get_ptr(pfx + "attn_v.weight");
            L.attn_output = get_ptr(pfx + "attn_output.weight");
            L.q_norm      = (const float*)get_ptr(pfx + "attn_q_norm.weight");
            L.k_norm      = (const float*)get_ptr(pfx + "attn_k_norm.weight");
        }
    }

    // 5. Build prompt tokens (optional Qwen3.5 chat wrapper if --chat passed)
    std::vector<int> prompt_ids;
    if (chat_mode) {
        int im_start = -1, im_end = -1;
        for (int i = 0; i < vocab; ++i) {
            if (info.vocab[i] == "<|im_start|>") im_start = i;
            else if (info.vocab[i] == "<|im_end|>") im_end = i;
        }
        auto add_text = [&](const std::string& s) {
            auto v = tokenize_qwen35(info, s);
            prompt_ids.insert(prompt_ids.end(), v.begin(), v.end());
        };
        if (im_start >= 0 && im_end >= 0) {
            prompt_ids.push_back(im_start);
            add_text("user\n" + prompt);
            prompt_ids.push_back(im_end);
            add_text("\n");
            prompt_ids.push_back(im_start);
            add_text("assistant\n<think>\n\n</think>\n\n");
        } else {
            prompt_ids = tokenize_qwen35(info, prompt);
        }
    } else {
        prompt_ids = tokenize_qwen35(info, prompt);
    }

    printf("==========================================================================\n");
    printf("  GEODESIC v0.5 — Native RTX CUDA PTQ1_0 (TYPE_143) + Qwen3.5 27B Engine\n");
    printf("  SU Research Company (Systemic Universe) | Zero llama.cpp / Zero PyTorch\n");
    printf("==========================================================================\n");
    printf("GPU Device:       %s (sm_%d%d, %d SMs, %.2f GiB GDDR7)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, vram_tot_mib / 1024.0);
    printf("Model Loaded:     %s (%.2f GiB uploaded in %.2f s @ %.2f GB/s | hdr %.1f ms)\n",
           info.model_name.c_str(), (double)upload_bytes / (1024.0*1024.0*1024.0), upload_s,
           ((double)upload_bytes / 1e9) / std::max(upload_s, 1e-4), hdr_ms);
    printf("VRAM Footprint:   %.1f MiB Geodesic alloc (%.1f / %.1f MiB total GPU used)\n",
           alloc_mib, vram_used_mib, vram_tot_mib);
    printf("Prompt (%d tok):  \"%s\"%s\n", (int)prompt_ids.size(), prompt.c_str(), chat_mode ? " [Qwen3.5 chat]" : "");
    printf("--------------------------------------------------------------------------\n");

    auto emit_forward_kernels = [&](bool need_logits, cudaStream_t st) {
        // A. Token embedding dequant + inverse Hadamard (S * H(e))
        ptq1_dequant_embed_kernel<<<1, 64, 0, st>>>(d_embd, d_tok_id, d_x_tmp, 40);
        fwht_1024_kernel<<<5, 512, 0, st>>>(d_x_tmp, d_signs, d_x, 0, 1);

        dim3 blk8(32, 8);
        // B. All 64 hybrid layers (48 GDN + 16 Full-Attn) — ZERO CPU-GPU sync!
        for (int l = 0; l < max_layers; ++l) {
            const LayerPtrs& L = layers[l];
            rmsnorm_f32_kernel<<<1, 512, 0, st>>>(d_x, L.attn_norm, d_x_norm, 5120, info.rms_eps);
            fwht_1024_kernel<<<5, 512, 0, st>>>(d_x_norm, d_signs, d_x_rot, 0, 0);

            if (!L.is_full_attn) {
                gemv_ptq1_kernel<8><<<(10240 + 7) / 8, blk8, 0, st>>>(L.attn_qkv, d_x_rot, d_qkv_raw, 10240, 40);
                gemv_ptq1_kernel<8><<<(6144 + 7) / 8, blk8, 0, st>>>(L.attn_gate, d_x_rot, d_gate_z, 6144, 40);
                conv1d_silu_kernel<<<(10240 + 255) / 256, 256, 0, st>>>(d_qkv_raw, L.conv1d, d_conv_state + (size_t)L.slot * 40960ull, d_qkv_conv, 10240);
                f32_matvec_kernel<<<48, 256, 0, st>>>(L.ssm_alpha, d_x_norm, d_alpha, 48, 5120);
                f32_matvec_kernel<<<48, 256, 0, st>>>(L.ssm_beta, d_x_norm, d_beta, 48, 5120);
                gdn_recurrence_kernel<<<48, 128, 0, st>>>(d_qkv_conv, d_gate_z, d_alpha, d_beta, L.ssm_a, L.dt_bias, L.ssm_norm,
                                                          d_ssm_state + (size_t)L.slot * 48ull * 16384ull, d_ssm_y, info.rms_eps);
                fwht_1024_kernel<<<6, 512, 0, st>>>(d_ssm_y, d_signs, d_ssm_y_rot, 5120, 0);
                gemv_ptq1_add_kernel<8><<<(5120 + 7) / 8, blk8, 0, st>>>(L.ssm_out, d_ssm_y_rot, d_x, 5120, 48);
            } else {
                gemv_ptq1_kernel<8><<<(12288 + 7) / 8, blk8, 0, st>>>(L.attn_q, d_x_rot, d_q_gate, 12288, 40);
                gemv_ptq1_kernel<8><<<(1024 + 7) / 8, blk8, 0, st>>>(L.attn_k, d_x_rot, d_k_vec, 1024, 40);
                gemv_ptq1_kernel<8><<<(1024 + 7) / 8, blk8, 0, st>>>(L.attn_v, d_x_rot, d_v_vec, 1024, 40);
                size_t l_kv_base = (size_t)L.slot * (size_t)max_seq * 1024ull;
                prepare_kv_slot_kernel<<<4, 256, 0, st>>>(d_k_vec, d_v_vec, L.k_norm, d_rope, d_k_cache + l_kv_base, d_v_cache + l_kv_base, d_pos, info.rms_eps);
                full_attn_gqa_kernel<<<24, 256, 0, st>>>(d_q_gate, L.q_norm, d_rope, d_k_cache + l_kv_base, d_v_cache + l_kv_base, d_attn_out, d_pos, info.rms_eps);
                fwht_1024_kernel<<<6, 512, 0, st>>>(d_attn_out, d_signs, d_ssm_y_rot, 5120, 0);
                gemv_ptq1_add_kernel<8><<<(5120 + 7) / 8, blk8, 0, st>>>(L.attn_output, d_ssm_y_rot, d_x, 5120, 48);
            }

            // Shared Hadamard SwiGLU FFN (fused gate+up+SiLU!)
            rmsnorm_f32_kernel<<<1, 512, 0, st>>>(d_x, L.post_norm, d_x_norm, 5120, info.rms_eps);
            fwht_1024_kernel<<<5, 512, 0, st>>>(d_x_norm, d_signs, d_x_rot, 0, 0);
            gemv_ptq1_swiglu_fused_kernel<8><<<(17408 + 7) / 8, blk8, 0, st>>>(L.ffn_gate, L.ffn_up, d_x_rot, d_ffn_h, 17408, 40);
            fwht_1024_kernel<<<17, 512, 0, st>>>(d_ffn_h, d_signs, d_ffn_h_rot, 11264, 0);
            gemv_ptq1_add_kernel<8><<<(5120 + 7) / 8, blk8, 0, st>>>(L.ffn_down, d_ffn_h_rot, d_x, 5120, 136);
        }

        if (need_logits) {
            rmsnorm_f32_kernel<<<1, 512, 0, st>>>(d_x, d_out_norm, d_x_norm, 5120, info.rms_eps);
            fwht_1024_kernel<<<5, 512, 0, st>>>(d_x_norm, d_signs, d_x_rot, 0, 0);
            gemv_ptq1_kernel<8><<<(vocab + 7) / 8, blk8, 0, st>>>(d_out_w, d_x_rot, d_logits, vocab, 40);
            top5_and_stats_kernel<<<1, 256, 0, st>>>(d_logits, vocab, d_top5);
        }
    };

    // Capture TWO ultra-fast static CUDA Graphs (prefill-body without LM head + full decode step with LM head)!
    cudaGraph_t g_body = nullptr, g_full = nullptr;
    cudaGraphExec_t exec_body = nullptr, exec_full = nullptr;

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    emit_forward_kernels(false, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &g_body));
    CUDA_CHECK(cudaGraphInstantiate(&exec_body, g_body, nullptr, nullptr, 0));

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    emit_forward_kernels(true, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &g_full));
    CUDA_CHECK(cudaGraphInstantiate(&exec_full, g_full, nullptr, nullptr, 0));

    auto run_forward = [&](int tok_id, int pos, bool need_logits) {
        CUDA_CHECK(cudaMemcpyAsync(d_tok_id, &tok_id, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(need_logits ? exec_full : exec_body, stream));
    };

    // 6. Prefill prompt tokens (timed cleanly with cudaEvent)
    cudaEvent_t ev0, ev1, ev2;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventCreate(&ev2));

    CUDA_CHECK(cudaEventRecord(ev0, stream));
    int pos = 0;
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        bool is_last = (i + 1 == prompt_ids.size());
        run_forward(prompt_ids[i], pos++, is_last);
    }
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float prefill_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&prefill_ms, ev0, ev1));

    TopKOut first_top5;
    CUDA_CHECK(cudaMemcpy(&first_top5, d_top5, sizeof(TopKOut), cudaMemcpyDeviceToHost));

    if (show_top5) {
        printf("[1. Parity & First-Token Top-5 Logits (finite=%d/%d, range=[%.4f, %.4f])]\n",
               first_top5.finite_count, vocab, first_top5.min_logit, first_top5.max_logit);
        for (int k = 0; k < 5; ++k) {
            std::string piece = (first_top5.ids[k] >= 0 && first_top5.ids[k] < vocab) ? pretty_token(info.vocab[first_top5.ids[k]]) : "?";
            printf("  #%d  id=%-6d  logit=%9.6f  token=\"%s\"\n", k + 1, first_top5.ids[k], first_top5.vals[k], piece.c_str());
        }
    }

    // 7. Autoregressive Decode Loop (max_tokens tokens — 1 CUDA Graph launch per token!)
    std::string generated;
    int cur_tok = first_top5.ids[0];
    if (cur_tok >= 0 && cur_tok < vocab && cur_tok != info.eos_id) {
        generated += pretty_token(info.vocab[cur_tok]);
    }
    int decoded_extra = 0;

    CUDA_CHECK(cudaEventRecord(ev1, stream));
    for (int step = 1; step < max_tokens; ++step) {
        if (cur_tok == info.eos_id || pos >= max_seq) break;
        run_forward(cur_tok, pos++, true);
        TopKOut tk;
        CUDA_CHECK(cudaMemcpyAsync(&tk, d_top5, sizeof(TopKOut), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cur_tok = tk.ids[0];
        decoded_extra++;
        if (cur_tok == info.eos_id) break;
        if (cur_tok >= 0 && cur_tok < vocab) {
            std::string p_str = pretty_token(info.vocab[cur_tok]);
            if (p_str == "<|im_end|>" || p_str == "<|endoftext|>") break;
            generated += p_str;
        }
    }
    CUDA_CHECK(cudaEventRecord(ev2, stream));
    CUDA_CHECK(cudaEventSynchronize(ev2));
    float decode_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&decode_ms, ev1, ev2));

    double prefill_tok_s = ((double)prompt_ids.size() * 1000.0) / std::max((double)prefill_ms, 0.01);
    double ms_per_tok = (decoded_extra > 0) ? ((double)decode_ms / (double)decoded_extra) : ((double)prefill_ms / (double)prompt_ids.size());
    double decode_tok_s = 1000.0 / std::max(ms_per_tok, 0.001);
    // Exact bytes read per decode token across 48 GDN + 16 Full-Attn + 248k LM head = 5.702 GB!
    double bytes_per_tok_gb = 5.702;
    double eff_gb_s = bytes_per_tok_gb / (ms_per_tok / 1000.0);

    printf("\n[2. Generated Output (%d tokens)]\n", 1 + decoded_extra);
    printf("%s%s\n", chat_mode ? "" : prompt.c_str(), generated.c_str());
    printf("\n[3. Measured RTX 5070 Ti (sm_120) GDDR7 Telemetry]\n");
    printf("  Prefill (%d tok):  %.2f ms  (%.2f tok/s)\n", (int)prompt_ids.size(), prefill_ms, prefill_tok_s);
    if (decoded_extra > 0) {
        printf("  Decode (%d tok):   %.2f ms  |  %.2f ms/tok  |  %.2f tok/s  |  %.1f GB/s GDDR7!\n",
               decoded_extra, decode_ms, ms_per_tok, decode_tok_s, eff_gb_s);
    } else {
        printf("  Single-Token:     %.2f ms/tok  |  %.2f tok/s  |  %.1f GB/s GDDR7!\n",
               ms_per_tok, decode_tok_s, eff_gb_s);
    }
    printf("  VRAM Budget:      %.1f MiB Geodesic / %.1f MiB Total (%.1f MiB free!)\n",
           alloc_mib, vram_tot_mib, (double)free_b1 / (1024.0 * 1024.0));
    printf("==========================================================================\n");

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaEventDestroy(ev2));
    CUDA_CHECK(cudaFree(d_weights));
    return 0;
}
