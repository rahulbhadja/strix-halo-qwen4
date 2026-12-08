#pragma once
// Phase 4 v4: Ultra-Fast RDNA 3.5 WMMA (v_wmma_f32_16x16x16_f16) B=1024 Cold Prefill Engine for gfx1151!
// - Isolated HSACO module -> ZERO VGPR impact on 120+ tok/s decode!
// - PREFILL_MAX_B = 1024 (avg 32 tokens/expert -> reads 256 experts ONCE for 1,024 tokens!)
// - 2x ds_read_b128 (uint4_t) f16x16 LDS fragment loads (8x fewer LDS ops across ALL WMMA kernels!)
// - Split-K=4 wmma_hc_down_q8_p (saturates all 40 CUs on M=260, K=8192 -> ~5x faster HC-down!)
// - FP16-only xn pipeline (eliminates 2.7 GB FP32 xn traffic across 80 HC-mix calls!)
// - Expert-Grouped BN=64 WMMA MoE with L2-friendly Grid=(row_tiles, 256) + FP16 slot_out
// - Chunk-Parallel WY-Form WMMA Gated DeltaNet (C=16) -> 6x faster GDN prefill!

#include <string>

namespace halo {

constexpr int PREFILL_MAX_B = 2048;
constexpr int SPEC_WMMA_MAX_B = 128;

struct PrefillParams {
    int32_t B;
    int32_t pos0;
    int32_t use_sparse;
    int32_t n_pool_max;
};

struct MoeGroupBuf {
    int32_t exp_cnt[256];
    int32_t exp_off[256];
    int32_t exp_cur[256];
    int32_t tmp_id[PREFILL_MAX_B * 8];
    float   tmp_wt[PREFILL_MAX_B * 8];
    int32_t grp_tok[PREFILL_MAX_B * 8];
    int8_t  grp_slot[PREFILL_MAX_B * 8];
    float   grp_wt[PREFILL_MAX_B * 8];
};

inline std::string get_phase4_wmma_prefill_hip_source() {
    return R"HIP(
#define PREFILL_MAX_B 2048

typedef _Float16 f16x16  __attribute__((ext_vector_type(16)));
typedef _Float16 f16x8   __attribute__((ext_vector_type(8)));
typedef _Float16 f16x4   __attribute__((ext_vector_type(4)));
typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));
typedef float    f32x8   __attribute__((ext_vector_type(8)));

struct PrefillParams {
    int32_t B;
    int32_t pos0;
    int32_t use_sparse;
    int32_t n_pool_max;
};

struct MoeGroupBuf {
    int32_t exp_cnt[256];
    int32_t exp_off[256];
    int32_t exp_cur[256];
    int32_t tmp_id[PREFILL_MAX_B * 8];
    float   tmp_wt[PREFILL_MAX_B * 8];
    int32_t grp_tok[PREFILL_MAX_B * 8];
    int8_t  grp_slot[PREFILL_MAX_B * 8];
    float   grp_wt[PREFILL_MAX_B * 8];
};

__device__ __forceinline__ float siluf(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplusf(float x) { return (x > 20.0f) ? x : logf(1.0f + expf(x)); }
__device__ __forceinline__ float bcast0_f32(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(0, __builtin_bit_cast(int, v)));
}
__device__ __forceinline__ float warp_reduce_max_f32(float v, int lane) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        int src = ((lane + d < 32) ? (lane + d) : lane) << 2;
        float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, v)));
        if (o > v) v = o;
    }
    return bcast0_f32(v);
}
__device__ __forceinline__ float subwarp16_reduce_sum(float v, int lane) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ 8) << 2, __builtin_bit_cast(int, v)));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ 4) << 2, __builtin_bit_cast(int, v)));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ 2) << 2, __builtin_bit_cast(int, v)));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ 1) << 2, __builtin_bit_cast(int, v)));
    return v;
}
__device__ __forceinline__ uint32_t load_u32_u16(const uint8_t* p) {
    const uint16_t* p16 = (const uint16_t*)p;
    return (uint32_t)p16[0] | ((uint32_t)p16[1] << 16);
}
__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
// 2 x ds_read_b128 (16-byte aligned stride-40 LDS!) -> 8x fewer LDS ops than 16x ds_read_u16!
__device__ __forceinline__ f16x16 load_f16x16_lds(const _Float16* p) {
    f16x8 lo = *(const f16x8*)(p);
    f16x8 hi = *(const f16x8*)(p + 8);
    return (f16x16){ lo[0],lo[1],lo[2],lo[3],lo[4],lo[5],lo[6],lo[7],
                     hi[0],hi[1],hi[2],hi[3],hi[4],hi[5],hi[6],hi[7] };
}
__device__ __forceinline__ void store_u4_lds(_Float16* dst, uint4_t v) {
    *(uint4_t*)dst = v; // 16-byte aligned on stride-40 (80-byte) LDS!
}
__device__ __forceinline__ void zero_u4_lds(_Float16* dst) {
    uint4_t z = {0u, 0u, 0u, 0u};
    *(uint4_t*)dst = z;
}

__device__ __forceinline__ void store_f16x4_lds(_Float16* dst, _Float16 a, _Float16 b, _Float16 c, _Float16 d) {
    f16x4 v = { a, b, c, d };
    *(f16x4*)dst = v;
}

// ============================================================================
// 1. High-AI BM=128, BN=128, BK=32 WMMA Q8_0 GEMM (2x less X traffic, 16 WMMAs/warp/barrier!)
//    Grid = ((M+127)/128, (B+127)/128, 1), Block = 256 (20 KiB LDS -> 2 WGs/CU!)
// ============================================================================
extern "C" __global__ void wmma_q8_0_f16_p(const uint8_t* __restrict__ W,
                                           const _Float16* __restrict__ X,
                                           float* __restrict__ Y,
                                           _Float16* __restrict__ Y_f16,
                                           const float* __restrict__ lo_inj,
                                           int M, int K, int B, int out_stride, int mode) {
    int m0 = blockIdx_x * 128;
    int n0 = blockIdx_y * 128;
    if (m0 >= M || n0 >= B) return;

    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 16;
    int wn = (wid & 1) * 32;
    int nb = K >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ULL;

    __shared__ union {
        struct {
            _Float16 W[128][40]; // 10,240 B
            _Float16 X[128][40]; // 10,240 B
        } g;                     // 20,480 B (<32 KiB -> 2 WGs/CU!)
        float ep[64][65];        // 16,640 B (reused across up to 4 coalesced 64x64 passes!)
    } smem;

    f32x8 c00 = {0,0,0,0,0,0,0,0}, c01 = {0,0,0,0,0,0,0,0};
    f32x8 c02 = {0,0,0,0,0,0,0,0}, c03 = {0,0,0,0,0,0,0,0};
    f32x8 c10 = {0,0,0,0,0,0,0,0}, c11 = {0,0,0,0,0,0,0,0};
    f32x8 c12 = {0,0,0,0,0,0,0,0}, c13 = {0,0,0,0,0,0,0,0};

    int wr0 = tid >> 3, wsub = (tid & 7) << 2;
    int xr0 = tid >> 2, xsub = (tid & 3) << 3;
    int l16 = lane & 15;
    bool has_m1 = (m0 + 64 < M);
    bool has_n1 = (n0 + 64 < B);

    for (int k0 = 0; k0 < K; k0 += 32) {
        int ib = k0 >> 5;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int r = wr0 + (p << 5), gm = m0 + r;
            if (gm < M) {
                const uint8_t* blk = W + (uint64_t)gm * row_bytes + (uint64_t)ib * 34ULL;
                float d = f16_to_f32(*(const uint16_t*)blk);
                uint32_t q4 = load_u32_u16(blk + 2 + wsub);
                store_f16x4_lds(&smem.g.W[r][wsub],
                    (_Float16)(d * (float)(int8_t)(q4 & 0xFFu)),
                    (_Float16)(d * (float)(int8_t)((q4 >> 8) & 0xFFu)),
                    (_Float16)(d * (float)(int8_t)((q4 >> 16) & 0xFFu)),
                    (_Float16)(d * (float)(int8_t)((q4 >> 24) & 0xFFu)));
            } else {
                *(uint64_t*)(&smem.g.W[r][wsub]) = 0ULL;
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int xr = xr0 + (p << 6), gn = n0 + xr;
            if (gn < B) store_u4_lds(&smem.g.X[xr][xsub], *(const uint4_t*)(X + (uint64_t)gn * (uint64_t)K + k0 + xsub));
            else zero_u4_lds(&smem.g.X[xr][xsub]);
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            f16x16 a0 = load_f16x16_lds(&smem.g.W[wm + l16][kk]);
            f16x16 b0 = load_f16x16_lds(&smem.g.X[wn +      l16][kk]);
            f16x16 b1 = load_f16x16_lds(&smem.g.X[wn + 16 + l16][kk]);
            c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
            c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
            if (has_n1) {
                f16x16 b2 = load_f16x16_lds(&smem.g.X[wn + 64 + l16][kk]);
                f16x16 b3 = load_f16x16_lds(&smem.g.X[wn + 80 + l16][kk]);
                c02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b2, c02);
                c03 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b3, c03);
                if (has_m1) {
                    f16x16 a1 = load_f16x16_lds(&smem.g.W[wm + 64 + l16][kk]);
                    c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
                    c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
                    c12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b2, c12);
                    c13 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b3, c13);
                }
            } else if (has_m1) {
                f16x16 a1 = load_f16x16_lds(&smem.g.W[wm + 64 + l16][kk]);
                c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
                c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
            }
        }
        __syncthreads();
    }

    int half = lane >> 4, ep_r0 = tid >> 6, ep_c = tid & 63;
    auto flush_ep = [&](int m_base, int n_base, f32x8 ca, f32x8 cb) {
        int gm = m_base + ep_c;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lm = wm + i * 2 + half;
            smem.ep[wn + l16][lm]      = ca[i];
            smem.ep[wn + 16 + l16][lm] = cb[i];
        }
        __syncthreads();
        if (gm < M) {
            for (int r = ep_r0; r < 64; r += 4) {
                int gn = n_base + r;
                if (gn >= B) break;
                float v = smem.ep[r][ep_c];
                if (mode == 0) {
                    Y[(uint64_t)gn * (uint64_t)out_stride + gm] = v;
                } else if (mode == 1) {
                    float s = v * 0.25f;
                    float outv = (gm < 256) ? siluf(s) : s;
                    Y[(uint64_t)gn * 260ULL + gm] = outv;
                    if (gm < 256) Y_f16[(uint64_t)gn * 256ULL + gm] = (_Float16)outv;
                } else if (mode == 2) {
                    const float* inj = lo_inj + (uint64_t)gn * 260ULL + 256ULL;
                    float* dst = Y + (uint64_t)gn * 8192ULL;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) dst[s * M + gm] += v * (2.0f * sigmoidf(inj[s]));
                }
            }
        }
        __syncthreads();
    };
    flush_ep(m0, n0, c00, c01);
    if (has_n1) flush_ep(m0, n0 + 64, c02, c03);
    if (has_m1) {
        flush_ep(m0 + 64, n0, c10, c11);
        if (has_n1) flush_ep(m0 + 64, n0 + 64, c12, c13);
    }
}

// High-Occupancy BM=64, BN=128, BK=32 WMMA Q8_0 GEMM for M <= 2048 & mode==2 (ssm_out, attn_o, shexp!)
// Grid = ((M+63)/64, (B+127)/128, 1), Block = 256 (15 KiB LDS -> 4 WGs/CU, half VGPRs, 2 epilogue passes!)
extern "C" __global__ void wmma_q8_0_f16_m64_p(const uint8_t* __restrict__ W,
                                               const _Float16* __restrict__ X,
                                               float* __restrict__ Y,
                                               _Float16* __restrict__ Y_f16,
                                               const float* __restrict__ lo_inj,
                                               int M, int K, int B, int out_stride, int mode) {
    int m0 = blockIdx_x * 64;
    int n0 = blockIdx_y * 128;
    if (m0 >= M || n0 >= B) return;

    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 16;
    int wn = (wid & 1) * 32;
    int nb = K >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ULL;

    __shared__ union {
        struct {
            _Float16 W[64][40];  //  5,120 B
            _Float16 X[128][40]; // 10,240 B
        } g;                     // 15,360 B -> high CU occupancy!
        float ep[64][65];        // 16,640 B
    } smem;

    f32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
    f32x8 c2 = {0,0,0,0,0,0,0,0}, c3 = {0,0,0,0,0,0,0,0};

    int wr0 = tid >> 3, wsub = (tid & 7) << 2;
    int xr0 = tid >> 2, xsub = (tid & 3) << 3;
    int l16 = lane & 15;
    bool has_n1 = (n0 + 64 < B);

    for (int k0 = 0; k0 < K; k0 += 32) {
        int ib = k0 >> 5;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r = wr0 + (p << 5), gm = m0 + r;
            if (gm < M) {
                const uint8_t* blk = W + (uint64_t)gm * row_bytes + (uint64_t)ib * 34ULL;
                float d = f16_to_f32(*(const uint16_t*)blk);
                uint32_t q4 = load_u32_u16(blk + 2 + wsub);
                store_f16x4_lds(&smem.g.W[r][wsub],
                    (_Float16)(d * (float)(int8_t)(q4 & 0xFFu)),
                    (_Float16)(d * (float)(int8_t)((q4 >> 8) & 0xFFu)),
                    (_Float16)(d * (float)(int8_t)((q4 >> 16) & 0xFFu)),
                    (_Float16)(d * (float)(int8_t)((q4 >> 24) & 0xFFu)));
            } else {
                *(uint64_t*)(&smem.g.W[r][wsub]) = 0ULL;
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int xr = xr0 + (p << 6), gn = n0 + xr;
            if (gn < B) store_u4_lds(&smem.g.X[xr][xsub], *(const uint4_t*)(X + (uint64_t)gn * (uint64_t)K + k0 + xsub));
            else zero_u4_lds(&smem.g.X[xr][xsub]);
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            f16x16 a_frag = load_f16x16_lds(&smem.g.W[wm + l16][kk]);
            f16x16 b0 = load_f16x16_lds(&smem.g.X[wn +      l16][kk]);
            f16x16 b1 = load_f16x16_lds(&smem.g.X[wn + 16 + l16][kk]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b1, c1);
            if (has_n1) {
                f16x16 b2 = load_f16x16_lds(&smem.g.X[wn + 64 + l16][kk]);
                f16x16 b3 = load_f16x16_lds(&smem.g.X[wn + 80 + l16][kk]);
                c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b2, c2);
                c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b3, c3);
            }
        }
        __syncthreads();
    }

    int half = lane >> 4, ep_r0 = tid >> 6, ep_c = tid & 63, gm = m0 + ep_c;
    auto flush_ep = [&](int n_base, f32x8 ca, f32x8 cb) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lm = wm + i * 2 + half;
            smem.ep[wn + l16][lm]      = ca[i];
            smem.ep[wn + 16 + l16][lm] = cb[i];
        }
        __syncthreads();
        if (gm < M) {
            for (int r = ep_r0; r < 64; r += 4) {
                int gn = n_base + r;
                if (gn >= B) break;
                float v = smem.ep[r][ep_c];
                if (mode == 0) {
                    Y[(uint64_t)gn * (uint64_t)out_stride + gm] = v;
                } else if (mode == 1) {
                    float s = v * 0.25f;
                    float outv = (gm < 256) ? siluf(s) : s;
                    Y[(uint64_t)gn * 260ULL + gm] = outv;
                    if (gm < 256) Y_f16[(uint64_t)gn * 256ULL + gm] = (_Float16)outv;
                } else if (mode == 2) {
                    const float* inj = lo_inj + (uint64_t)gn * 260ULL + 256ULL;
                    float* dst = Y + (uint64_t)gn * 8192ULL;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) dst[s * M + gm] += v * (2.0f * sigmoidf(inj[s]));
                }
            }
        }
        __syncthreads();
    };
    flush_ep(n0, c0, c1);
    if (has_n1) flush_ep(n0 + 64, c2, c3);
}

// Split-K=4 WMMA Q8_0 HC-Down (M=260, K=8192): Grid = (5, (B+127)/128, 4), Block = 256
// Launches 160-320 WGs (4-8 WGs/CU!) instead of 20 WGs -> ~4x faster HC-down!
extern "C" __global__ void wmma_hc_down_splitk_q8_p(const uint8_t* __restrict__ W,   // [260, 256*34]
                                                    const _Float16* __restrict__ X,  // [B, 8192]
                                                    float* __restrict__ partial,     // [4, B, 260]
                                                    int M, int K, int B) {
    int m0 = blockIdx_x * 64;
    int n0 = blockIdx_y * 128;
    int sk = blockIdx_z; // 0..3
    if (m0 >= M || n0 >= B) return;

    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;
    int nb = K >> 5;
    int k_chunk = K >> 2; // 2048 per split
    int k_start = sk * k_chunk, k_end = k_start + k_chunk;
    uint64_t row_bytes = (uint64_t)nb * 34ULL;

    __shared__ union {
        struct {
            _Float16 W[64][40];
            _Float16 X[128][40];
        } g;
        float ep[64][65];
    } smem;

    f32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
    f32x8 c2 = {0,0,0,0,0,0,0,0}, c3 = {0,0,0,0,0,0,0,0};

    int wr0 = tid >> 3, wsub = (tid & 7) << 2;
    int xr0 = tid >> 2, xsub = (tid & 3) << 3;
    int l16 = lane & 15;

    for (int k0 = k_start; k0 < k_end; k0 += 32) {
        int ib = k0 >> 5;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r = wr0 + (p << 5), gm = m0 + r;
            if (gm < M) {
                const uint8_t* blk = W + (uint64_t)gm * row_bytes + (uint64_t)ib * 34ULL;
                float d = f16_to_f32(*(const uint16_t*)blk);
                uint32_t q4 = load_u32_u16(blk + 2 + wsub);
                store_f16x4_lds(&smem.g.W[r][wsub],
                    (_Float16)(d * (float)(int8_t)(q4 & 0xFFu)),
                    (_Float16)(d * (float)(int8_t)((q4 >> 8) & 0xFFu)),
                    (_Float16)(d * (float)(int8_t)((q4 >> 16) & 0xFFu)),
                    (_Float16)(d * (float)(int8_t)((q4 >> 24) & 0xFFu)));
            } else {
                *(uint64_t*)(&smem.g.W[r][wsub]) = 0ULL;
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int xr = xr0 + (p << 6), gn = n0 + xr;
            if (gn < B) store_u4_lds(&smem.g.X[xr][xsub], *(const uint4_t*)(X + (uint64_t)gn * (uint64_t)K + k0 + xsub));
            else zero_u4_lds(&smem.g.X[xr][xsub]);
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            f16x16 a_frag = load_f16x16_lds(&smem.g.W[wm + l16][kk]);
            f16x16 b0 = load_f16x16_lds(&smem.g.X[wn +      l16][kk]);
            f16x16 b1 = load_f16x16_lds(&smem.g.X[wn + 16 + l16][kk]);
            f16x16 b2 = load_f16x16_lds(&smem.g.X[wn + 64 + l16][kk]);
            f16x16 b3 = load_f16x16_lds(&smem.g.X[wn + 80 + l16][kk]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b1, c1);
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b2, c2);
            c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b3, c3);
        }
        __syncthreads();
    }

    int half = lane >> 4, ep_r0 = tid >> 6, ep_c = tid & 63, gm = m0 + ep_c;
    float* dst_sk = partial + (uint64_t)sk * (uint64_t)B * 260ULL;
    auto flush_ep = [&](int n_base, f32x8 ca, f32x8 cb) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lm = wm + i * 2 + half;
            smem.ep[wn + l16][lm]      = ca[i];
            smem.ep[wn + 16 + l16][lm] = cb[i];
        }
        __syncthreads();
        if (gm < M) {
            for (int r = ep_r0; r < 64; r += 4) {
                int gn = n_base + r;
                if (gn >= B) break;
                dst_sk[(uint64_t)gn * 260ULL + gm] = smem.ep[r][ep_c];
            }
        }
        __syncthreads();
    };
    flush_ep(n0, c0, c1);
    if (n0 + 64 < B) flush_ep(n0 + 64, c2, c3);
}

// Coalesced Split-K=4 reduce + 0.25x + SiLU -> lo_inj + lo_f16: Grid = (B, 1), Block = 260 (or 288)
extern "C" __global__ void hc_down_reduce_silu_p(const float* __restrict__ partial, // [4, B, 260]
                                                 float* __restrict__ lo_inj,        // [B, 260]
                                                 _Float16* __restrict__ lo_f16,     // [B, 256]
                                                 int B) {
    int t = blockIdx_x;
    int gm = threadIdx_x;
    if (t >= B || gm >= 260) return;
    uint64_t stride = (uint64_t)B * 260ULL;
    uint64_t off = (uint64_t)t * 260ULL + gm;
    float v = (partial[off] + partial[stride + off] + partial[2ULL*stride + off] + partial[3ULL*stride + off]) * 0.25f;
    float ov = (gm < 256) ? siluf(v) : v;
    lo_inj[off] = ov;
    if (gm < 256) lo_f16[(uint64_t)t * 256ULL + gm] = (_Float16)ov;
}

// Coalesced Fused WMMA HC-Up Pre-Mix reading FP16 xn_f16 (HALF the DRAM traffic!)
// Grid = (32, (B+63)/64), Block = 256
extern "C" __global__ void wmma_hc_up_q8_0_p(const uint8_t* __restrict__ W_up,
                                             const _Float16* __restrict__ lo_f16,
                                             const _Float16* __restrict__ xn_f16,
                                             float* __restrict__ out_f32,
                                             _Float16* __restrict__ out_f16,
                                             int d_model, int B) {
    int m0 = blockIdx_x * 64;
    int n0 = blockIdx_y * 64;
    if (m0 >= d_model || n0 >= B) return;

    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;
    int half = lane >> 4, l16 = lane & 15;
    int ep_r0 = tid >> 6, ep_c = tid & 63;
    int gm = m0 + ep_c;
    uint64_t row_bytes = 8ULL * 34ULL;

    __shared__ union {
        struct {
            _Float16 W[64][40];
            _Float16 X[64][40];
        } g;
        float ep[64][65];
    } smem;

    float acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    int wr0 = tid >> 3, wsub = (tid & 7) << 2;
    int xr = tid >> 2, xsub = (tid & 3) << 3;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        f32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
        for (int ib = 0; ib < 8; ++ib) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int r = wr0 + (p << 5);
                const uint8_t* blk = W_up + (uint64_t)(s * d_model + m0 + r) * row_bytes + (uint64_t)ib * 34ULL;
                float d = f16_to_f32(*(const uint16_t*)blk);
                uint32_t q4 = load_u32_u16(blk + 2 + wsub);
                store_f16x4_lds(&smem.g.W[r][wsub],
                    (_Float16)(d * (float)(int8_t)(q4 & 0xFFu)),
                    (_Float16)(d * (float)(int8_t)((q4 >> 8) & 0xFFu)),
                    (_Float16)(d * (float)(int8_t)((q4 >> 16) & 0xFFu)),
                    (_Float16)(d * (float)(int8_t)((q4 >> 24) & 0xFFu)));
            }
            int gn = n0 + xr;
            if (gn < B) store_u4_lds(&smem.g.X[xr][xsub], *(const uint4_t*)(lo_f16 + (uint64_t)gn * 256ULL + (ib << 5) + xsub));
            else zero_u4_lds(&smem.g.X[xr][xsub]);
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                f16x16 a_frag = load_f16x16_lds(&smem.g.W[wm + l16][kk]);
                f16x16 b0 = load_f16x16_lds(&smem.g.X[wn +      l16][kk]);
                f16x16 b1 = load_f16x16_lds(&smem.g.X[wn + 16 + l16][kk]);
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b0, c0);
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b1, c1);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lm = wm + i * 2 + half;
            smem.ep[wn + l16][lm]      = c0[i];
            smem.ep[wn + 16 + l16][lm] = c1[i];
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            int r = ep_r0 + (k << 2), gn = n0 + r;
            if (gn < B) acc[k] += (float)xn_f16[(uint64_t)gn * 8192ULL + s * d_model + gm] * sigmoidf(smem.ep[r][ep_c]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int r = ep_r0 + (k << 2), gn = n0 + r;
        if (gn < B) {
            float v = acc[k] * 0.25f;
            if (out_f32) out_f32[(uint64_t)gn * d_model + gm] = v;
            out_f16[(uint64_t)gn * d_model + gm] = (_Float16)v;
        }
    }
}

// Coalesced WMMA BF16 x FP16 GEMM (BM=64, BN=128)
extern "C" __global__ void wmma_bf16_f16_p(const uint16_t* __restrict__ W,
                                           const _Float16* __restrict__ X,
                                           float* __restrict__ Y,
                                           int M, int K, int B) {
    int m0 = blockIdx_x * 64, n0 = blockIdx_y * 128;
    if (m0 >= M || n0 >= B) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;
    int wr = tid >> 2, wsub = (tid & 3) << 3;
    int xr0 = tid >> 2, xsub = (tid & 3) << 3;
    int l16 = lane & 15;

    __shared__ union {
        struct {
            _Float16 W[64][40];
            _Float16 X[128][40];
        } g;
        float ep[64][65];
    } smem;

    f32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
    f32x8 c2 = {0,0,0,0,0,0,0,0}, c3 = {0,0,0,0,0,0,0,0};

    for (int k0 = 0; k0 < K; k0 += 32) {
        int gm = m0 + wr;
        if (gm < M) {
            uint4_t v = *(const uint4_t*)(W + (uint64_t)gm * (uint64_t)K + k0 + wsub);
            smem.g.W[wr][wsub+0] = (_Float16)bf16_to_f32((uint16_t)(v.x & 0xFFFFu));
            smem.g.W[wr][wsub+1] = (_Float16)bf16_to_f32((uint16_t)(v.x >> 16));
            smem.g.W[wr][wsub+2] = (_Float16)bf16_to_f32((uint16_t)(v.y & 0xFFFFu));
            smem.g.W[wr][wsub+3] = (_Float16)bf16_to_f32((uint16_t)(v.y >> 16));
            smem.g.W[wr][wsub+4] = (_Float16)bf16_to_f32((uint16_t)(v.z & 0xFFFFu));
            smem.g.W[wr][wsub+5] = (_Float16)bf16_to_f32((uint16_t)(v.z >> 16));
            smem.g.W[wr][wsub+6] = (_Float16)bf16_to_f32((uint16_t)(v.w & 0xFFFFu));
            smem.g.W[wr][wsub+7] = (_Float16)bf16_to_f32((uint16_t)(v.w >> 16));
        } else {
            zero_u4_lds(&smem.g.W[wr][wsub]);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int xr = xr0 + (p << 6), gn = n0 + xr;
            if (gn < B) store_u4_lds(&smem.g.X[xr][xsub], *(const uint4_t*)(X + (uint64_t)gn * (uint64_t)K + k0 + xsub));
            else zero_u4_lds(&smem.g.X[xr][xsub]);
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            f16x16 a_frag = load_f16x16_lds(&smem.g.W[wm + l16][kk]);
            f16x16 b0 = load_f16x16_lds(&smem.g.X[wn +      l16][kk]);
            f16x16 b1 = load_f16x16_lds(&smem.g.X[wn + 16 + l16][kk]);
            f16x16 b2 = load_f16x16_lds(&smem.g.X[wn + 64 + l16][kk]);
            f16x16 b3 = load_f16x16_lds(&smem.g.X[wn + 80 + l16][kk]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b1, c1);
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b2, c2);
            c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b3, c3);
        }
        __syncthreads();
    }
    int half = lane >> 4, ep_r0 = tid >> 6, ep_c = tid & 63, gm = m0 + ep_c;
    auto flush_ep = [&](int n_base, f32x8 ca, f32x8 cb) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lm = wm + i * 2 + half;
            smem.ep[wn + l16][lm]      = ca[i];
            smem.ep[wn + 16 + l16][lm] = cb[i];
        }
        __syncthreads();
        if (gm < M) {
            for (int r = ep_r0; r < 64; r += 4) {
                int gn = n_base + r;
                if (gn >= B) break;
                Y[(uint64_t)gn * M + gm] = smem.ep[r][ep_c];
            }
        }
        __syncthreads();
    };
    flush_ep(n0, c0, c1);
    if (n0 + 64 < B) flush_ep(n0 + 64, c2, c3);
}

// Coalesced WMMA FP16 Router + Shared-Expert Gate (BM=64, BN=128)
extern "C" __global__ void wmma_router_f16_p(const _Float16* __restrict__ W_f16,
                                             const _Float16* __restrict__ X_f16,
                                             float* __restrict__ router_logits,
                                             float* __restrict__ sh_gate,
                                             int K, int B) {
    int M = 257;
    int m0 = blockIdx_x * 64, n0 = blockIdx_y * 128;
    if (m0 >= M || n0 >= B) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;
    int wr = tid >> 2, wsub = (tid & 3) << 3;
    int xr0 = tid >> 2, xsub = (tid & 3) << 3;
    int l16 = lane & 15;

    __shared__ union {
        struct {
            _Float16 W[64][40];
            _Float16 X[128][40];
        } g;
        float ep[64][65];
    } smem;

    f32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
    f32x8 c2 = {0,0,0,0,0,0,0,0}, c3 = {0,0,0,0,0,0,0,0};

    for (int k0 = 0; k0 < K; k0 += 32) {
        int gm = m0 + wr;
        if (gm < M) store_u4_lds(&smem.g.W[wr][wsub], *(const uint4_t*)(W_f16 + (uint64_t)gm * (uint64_t)K + k0 + wsub));
        else zero_u4_lds(&smem.g.W[wr][wsub]);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int xr = xr0 + (p << 6), gn = n0 + xr;
            if (gn < B) store_u4_lds(&smem.g.X[xr][xsub], *(const uint4_t*)(X_f16 + (uint64_t)gn * (uint64_t)K + k0 + xsub));
            else zero_u4_lds(&smem.g.X[xr][xsub]);
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            f16x16 a_frag = load_f16x16_lds(&smem.g.W[wm + l16][kk]);
            f16x16 b0 = load_f16x16_lds(&smem.g.X[wn +      l16][kk]);
            f16x16 b1 = load_f16x16_lds(&smem.g.X[wn + 16 + l16][kk]);
            f16x16 b2 = load_f16x16_lds(&smem.g.X[wn + 64 + l16][kk]);
            f16x16 b3 = load_f16x16_lds(&smem.g.X[wn + 80 + l16][kk]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b0, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b1, c1);
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b2, c2);
            c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b3, c3);
        }
        __syncthreads();
    }
    int half = lane >> 4, ep_r0 = tid >> 6, ep_c = tid & 63, gm = m0 + ep_c;
    auto flush_ep = [&](int n_base, f32x8 ca, f32x8 cb) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lm = wm + i * 2 + half;
            smem.ep[wn + l16][lm]      = ca[i];
            smem.ep[wn + 16 + l16][lm] = cb[i];
        }
        __syncthreads();
        for (int r = ep_r0; r < 64; r += 4) {
            int gn = n_base + r;
            if (gn >= B) break;
            if (gm < 256) router_logits[(uint64_t)gn * 256ULL + gm] = smem.ep[r][ep_c];
            else if (gm == 256) sh_gate[gn] = sigmoidf(smem.ep[r][ep_c]);
        }
        __syncthreads();
    };
    flush_ep(n0, c0, c1);
    if (n0 + 64 < B) flush_ep(n0 + 64, c2, c3);
}

// Coalesced BM=64, BN=128 WMMA Q5_K x FP16 GEMM (blk.40 batched KV prefill sync!)
extern "C" __global__ void wmma_q5_k_f16_p(const uint8_t* __restrict__ W,
                                           const _Float16* __restrict__ X,
                                           float* __restrict__ Y,
                                           _Float16* __restrict__ Y_f16,
                                           int M, int K, int B, int mode) {
    int m0 = blockIdx_x * 64, n0 = blockIdx_y * 128;
    if (m0 >= M || n0 >= B) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;
    int wr0 = tid >> 3, wsub = (tid & 7) << 2;
    int xr0 = tid >> 2, xsub = (tid & 3) << 3;
    int l16 = lane & 15;
    int nb = K >> 8;
    uint64_t row_bytes = (uint64_t)nb * 176ULL;

    __shared__ union {
        struct {
            _Float16 W[64][40];
            _Float16 X[128][40];
        } g;
        float ep[64][65];
    } smem;

    f32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
    f32x8 c2 = {0,0,0,0,0,0,0,0}, c3 = {0,0,0,0,0,0,0,0};

    for (int ib = 0; ib < nb; ++ib) {
        #pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            int k0 = (ib << 8) + (sb << 5);
            int il = sb >> 1, hi = sb & 1;
            uint8_t bm = (uint8_t)(1u << sb);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int r = wr0 + (p << 5), gm = m0 + r;
                if (gm < M) {
                    const uint8_t* blk = W + (uint64_t)gm * row_bytes + (uint64_t)ib * 176ULL;
                    float d = f16_to_f32(*(const uint16_t*)blk), dm = f16_to_f32(*(const uint16_t*)(blk + 2));
                    uint8_t sc, m; get_scale_min_k4(sb, blk + 4, sc, m);
                    float ds = d * (float)sc, mn = dm * (float)m;
                    uint32_t qh4 = *(const uint32_t*)(blk + 16 + wsub);
                    uint32_t qs4 = *(const uint32_t*)(blk + 48 + il * 32 + wsub);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint8_t qb = (uint8_t)((qs4 >> (i * 8)) & 0xFFu);
                        uint8_t hb = (uint8_t)((qh4 >> (i * 8)) & 0xFFu);
                        int q = (hi ? (qb >> 4) : (qb & 0xF)) + ((hb & bm) ? 16 : 0);
                        smem.g.W[r][wsub + i] = (_Float16)(ds * (float)q - mn);
                    }
                } else {
                    *(uint64_t*)(&smem.g.W[r][wsub]) = 0ULL;
                }
            }
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int xr = xr0 + (p << 6), gn = n0 + xr;
                if (gn < B) store_u4_lds(&smem.g.X[xr][xsub], *(const uint4_t*)(X + (uint64_t)gn * (uint64_t)K + k0 + xsub));
                else zero_u4_lds(&smem.g.X[xr][xsub]);
            }
            __syncthreads();
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                f16x16 a_frag = load_f16x16_lds(&smem.g.W[wm + l16][kk]);
                f16x16 b0 = load_f16x16_lds(&smem.g.X[wn +      l16][kk]);
                f16x16 b1 = load_f16x16_lds(&smem.g.X[wn + 16 + l16][kk]);
                f16x16 b2 = load_f16x16_lds(&smem.g.X[wn + 64 + l16][kk]);
                f16x16 b3 = load_f16x16_lds(&smem.g.X[wn + 80 + l16][kk]);
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b0, c0);
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b1, c1);
                c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b2, c2);
                c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b3, c3);
            }
            __syncthreads();
        }
    }
    int half = lane >> 4, ep_r0 = tid >> 6, ep_c = tid & 63, gm = m0 + ep_c;
    auto flush_ep = [&](int n_base, f32x8 ca, f32x8 cb) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lm = wm + i * 2 + half;
            smem.ep[wn + l16][lm]      = ca[i];
            smem.ep[wn + 16 + l16][lm] = cb[i];
        }
        __syncthreads();
        if (gm < M) {
            for (int r = ep_r0; r < 64; r += 4) {
                int gn = n_base + r;
                if (gn >= B) break;
                float v = smem.ep[r][ep_c];
                if (mode == 0) Y[(uint64_t)gn * M + gm] = v;
                else if (mode == 1) {
                    float s = v * 0.25f;
                    float ov = (gm < 256) ? siluf(s) : s;
                    Y[(uint64_t)gn * 260ULL + gm] = ov;
                    if (gm < 256) Y_f16[(uint64_t)gn * 256ULL + gm] = (_Float16)ov;
                }
            }
        }
        __syncthreads();
    };
    flush_ep(n0, c0, c1);
    if (n0 + 64 < B) flush_ep(n0 + 64, c2, c3);
}

// ============================================================================
// 2. Parallel 3-Pass MoE Sort + Coalesced-Epilogue BN=128 WMMA MoE!
//    - Parallel Top-8 + atomic histogram + prefix sum + scatter (~2 ms vs 35 ms!)
//    - BN=128 reads ALL 256 experts ONCE for up to 128 tokens/expert!
//    - Union-LDS ep[64][72] coalesced 128-byte cache-line writes (32x less write amp!)
// ============================================================================
extern "C" __global__ void moe_sort_zero_p(MoeGroupBuf* __restrict__ mg) {
    int tid = threadIdx_x;
    if (tid < 256) mg->exp_cnt[tid] = 0;
}

// Grid = (B, 1, 1), Block = 32 (1 warp per token -> 100% parallel Top-8!)
extern "C" __global__ void moe_topk8_hist_p(const float* __restrict__ router_logits,
                                            MoeGroupBuf* __restrict__ mg,
                                            int B) {
    int t = blockIdx_x;
    if (t >= B) return;
    int lane = threadIdx_x & 31;
    const float* rl = router_logits + (uint64_t)t * 256ULL;
    float vals[8], lmax = -1e30f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) { vals[r] = rl[r * 32 + lane]; if (vals[r] > lmax) lmax = vals[r]; }
    float gmax = warp_reduce_max_f32(lmax, lane);
    float lsum = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) { vals[r] = expf(vals[r] - gmax); lsum += vals[r]; }
    float inv_sum = 1.0f / bcast0_f32(warp_reduce_sum(lsum));
    #pragma unroll
    for (int r = 0; r < 8; ++r) vals[r] *= inv_sum;

    float wsum = 0.0f;
    int oid[8]; float ow[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bm = -2.0f; int bi = 0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) if (vals[r] > bm) { bm = vals[r]; bi = r * 32 + lane; }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            int src = ((lane + d < 32) ? (lane + d) : lane) << 2;
            float om = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, bm)));
            int   oi = __builtin_amdgcn_ds_bpermute(src, bi);
            if (om > bm || (om == bm && oi < bi)) { bm = om; bi = oi; }
        }
        float wp = bcast0_f32(bm);
        int   wi = __builtin_amdgcn_ds_bpermute(0, bi);
        if (lane == 0) { oid[k] = wi; ow[k] = wp; wsum += wp; }
        if ((wi & 31) == lane) vals[wi >> 5] = -2.0f;
    }
    if (lane == 0) {
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.125f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            mg->tmp_id[t * 8 + k] = oid[k];
            mg->tmp_wt[t * 8 + k] = ow[k] * inv_w;
            __atomic_fetch_add(&mg->exp_cnt[oid[k]], 1, __ATOMIC_RELAXED);
        }
    }
}

// Grid = (1, 1, 1), Block = 256
extern "C" __global__ void moe_prefix_sum_p(MoeGroupBuf* __restrict__ mg) {
    int tid = threadIdx_x;
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[256];
    s_cnt[tid] = mg->exp_cnt[tid];
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < 256; ++e) { s_off[e] = acc; acc += s_cnt[e]; }
    }
    __syncthreads();
    mg->exp_off[tid] = s_off[tid];
    mg->exp_cur[tid] = s_off[tid];
}

// Grid = ((B*8 + 255)/256, 1, 1), Block = 256
extern "C" __global__ void moe_scatter_p(MoeGroupBuf* __restrict__ mg, int B) {
    int idx = blockIdx_x * 256 + threadIdx_x;
    if (idx >= B * 8) return;
    int e = mg->tmp_id[idx];
    int pos = __atomic_fetch_add(&mg->exp_cur[e], 1, __ATOMIC_RELAXED);
    mg->grp_tok[pos]  = idx >> 3;
    mg->grp_slot[pos] = (int8_t)(idx & 7);
    mg->grp_wt[pos]   = mg->tmp_wt[idx];
}

// Grid = (8 row-tiles, 256 experts) [L2-friendly!], Block = 256 (BM=64, BN=128, BK=32, Coalesced Epilogue!)
extern "C" __global__ void moe_gu_wmma_q4k_p(const uint8_t* __restrict__ w_gate_exps,
                                             const uint8_t* __restrict__ w_up_exps,
                                             const _Float16* __restrict__ cur_f16,
                                             const MoeGroupBuf* __restrict__ mg,
                                             _Float16* __restrict__ moe_mid_f16,
                                             int d_model, int ffn_dim) {
    int e = blockIdx_y;
    int na = mg->exp_cnt[e];
    if (na <= 0) return;
    int off = mg->exp_off[e];
    int row0 = blockIdx_x * 64;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;
    int half = lane >> 4, l16 = lane & 15;
    int nb = d_model >> 8;
    uint64_t rb = (uint64_t)nb * 144ULL;
    uint64_t exp_base = ((uint64_t)e * (uint64_t)ffn_dim + (uint64_t)row0) * rb;
    const uint8_t* rg_base = w_gate_exps + exp_base;
    const uint8_t* ru_base = w_up_exps   + exp_base;

    __shared__ union {
        struct {
            _Float16 Wg[64][40];  //  5,120 B
            _Float16 Wu[64][40];  //  5,120 B
            _Float16 X[128][40];  // 10,240 B
        } g;                      // 20,480 B (<32 KiB -> 2 WGs/CU!)
        _Float16 ep[64][72];      //  9,216 B (coalesced 64-wide FP16 writes!)
    } smem;
    __shared__ int32_t s_tok[128];
    __shared__ int8_t  s_slot[128];

    int wr0 = tid >> 3, wsub = (tid & 7) << 2;
    int xr0 = tid >> 2, xsub = (tid & 3) << 3;
    int ep_r0 = tid >> 6, ep_c = tid & 63;

    for (int t0 = 0; t0 < na; t0 += 128) {
        int tn = na - t0; if (tn > 128) tn = 128;
        if (tid < 128) {
            if (tid < tn) { s_tok[tid] = mg->grp_tok[off + t0 + tid]; s_slot[tid] = mg->grp_slot[off + t0 + tid]; }
            else { s_tok[tid] = -1; s_slot[tid] = 0; }
        }
        __syncthreads();

        bool has_hi = (tn > 64);
        bool do0 = (wn < tn), do1 = (wn + 16 < tn), do2 = (wn + 64 < tn), do3 = (wn + 80 < tn);
        f32x8 cg0 = {0,0,0,0,0,0,0,0}, cg1 = {0,0,0,0,0,0,0,0}, cg2 = {0,0,0,0,0,0,0,0}, cg3 = {0,0,0,0,0,0,0,0};
        f32x8 cu0 = {0,0,0,0,0,0,0,0}, cu1 = {0,0,0,0,0,0,0,0}, cu2 = {0,0,0,0,0,0,0,0}, cu3 = {0,0,0,0,0,0,0,0};

        for (int ib = 0; ib < nb; ++ib) {
            const uint8_t* bg0 = rg_base + (uint64_t)(wr0)      * rb + (uint64_t)ib * 144ULL;
            const uint8_t* bg1 = rg_base + (uint64_t)(wr0 + 32) * rb + (uint64_t)ib * 144ULL;
            const uint8_t* bu0 = ru_base + (uint64_t)(wr0)      * rb + (uint64_t)ib * 144ULL;
            const uint8_t* bu1 = ru_base + (uint64_t)(wr0 + 32) * rb + (uint64_t)ib * 144ULL;
            float dg0 = f16_to_f32(*(const uint16_t*)bg0), dmg0 = f16_to_f32(*(const uint16_t*)(bg0 + 2));
            float dg1 = f16_to_f32(*(const uint16_t*)bg1), dmg1 = f16_to_f32(*(const uint16_t*)(bg1 + 2));
            float du0 = f16_to_f32(*(const uint16_t*)bu0), dmu0 = f16_to_f32(*(const uint16_t*)(bu0 + 2));
            float du1 = f16_to_f32(*(const uint16_t*)bu1), dmu1 = f16_to_f32(*(const uint16_t*)(bu1 + 2));

            #pragma unroll
            for (int il = 0; il < 4; ++il) {
                uint32_t qg0 = *(const uint32_t*)(bg0 + 16 + il * 32 + wsub);
                uint32_t qg1 = *(const uint32_t*)(bg1 + 16 + il * 32 + wsub);
                uint32_t qu0 = *(const uint32_t*)(bu0 + 16 + il * 32 + wsub);
                uint32_t qu1 = *(const uint32_t*)(bu1 + 16 + il * 32 + wsub);

                #pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    int sb = (il << 1) + hi;
                    int k0 = (ib << 8) + (sb << 5);

                    int tk0 = s_tok[xr0];
                    if (tk0 >= 0) store_u4_lds(&smem.g.X[xr0][xsub], *(const uint4_t*)(cur_f16 + (uint64_t)tk0 * (uint64_t)d_model + k0 + xsub));
                    else zero_u4_lds(&smem.g.X[xr0][xsub]);
                    if (has_hi) {
                        int tk1 = s_tok[xr0 + 64];
                        if (tk1 >= 0) store_u4_lds(&smem.g.X[xr0 + 64][xsub], *(const uint4_t*)(cur_f16 + (uint64_t)tk1 * (uint64_t)d_model + k0 + xsub));
                        else zero_u4_lds(&smem.g.X[xr0 + 64][xsub]);
                    }

                    uint8_t sc, m;
                    auto unpack4 = [&](const uint8_t* bp, float d, float dm, uint32_t q, _Float16* dst) {
                        get_scale_min_k4(sb, bp + 4, sc, m);
                        float ds = d * (float)sc, mn = dm * (float)m;
                        uint32_t qq = hi ? ((q >> 4) & 0x0F0F0F0Fu) : (q & 0x0F0F0F0Fu);
                        store_f16x4_lds(dst,
                            (_Float16)(ds * (float)(qq & 0xFFu) - mn),
                            (_Float16)(ds * (float)((qq >> 8) & 0xFFu) - mn),
                            (_Float16)(ds * (float)((qq >> 16) & 0xFFu) - mn),
                            (_Float16)(ds * (float)((qq >> 24) & 0xFFu) - mn));
                    };
                    unpack4(bg0, dg0, dmg0, qg0, &smem.g.Wg[wr0][wsub]);
                    unpack4(bg1, dg1, dmg1, qg1, &smem.g.Wg[wr0 + 32][wsub]);
                    unpack4(bu0, du0, dmu0, qu0, &smem.g.Wu[wr0][wsub]);
                    unpack4(bu1, du1, dmu1, qu1, &smem.g.Wu[wr0 + 32][wsub]);

                    __syncthreads();
                    if (do0) {
                        #pragma unroll
                        for (int kk = 0; kk < 32; kk += 16) {
                            f16x16 ag = load_f16x16_lds(&smem.g.Wg[wm + l16][kk]);
                            f16x16 au = load_f16x16_lds(&smem.g.Wu[wm + l16][kk]);
                            f16x16 b0 = load_f16x16_lds(&smem.g.X[wn + l16][kk]);
                            cg0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ag, b0, cg0);
                            cu0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(au, b0, cu0);
                            if (do1) {
                                f16x16 b1 = load_f16x16_lds(&smem.g.X[wn + 16 + l16][kk]);
                                cg1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ag, b1, cg1);
                                cu1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(au, b1, cu1);
                            }
                            if (do2) {
                                f16x16 b2 = load_f16x16_lds(&smem.g.X[wn + 64 + l16][kk]);
                                cg2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ag, b2, cg2);
                                cu2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(au, b2, cu2);
                            }
                            if (do3) {
                                f16x16 b3 = load_f16x16_lds(&smem.g.X[wn + 80 + l16][kk]);
                                cg3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ag, b3, cg3);
                                cu3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(au, b3, cu3);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        auto flush_gu = [&](int n_off, f32x8 ga, f32x8 ua, f32x8 gb, f32x8 ub) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lm = wm + i * 2 + half;
                smem.ep[wn + l16][lm]      = (_Float16)(siluf(ga[i]) * ua[i]);
                smem.ep[wn + 16 + l16][lm] = (_Float16)(siluf(gb[i]) * ub[i]);
            }
            __syncthreads();
            int lim = tn - n_off; if (lim > 64) lim = 64;
            for (int r = ep_r0; r < lim; r += 4) {
                int tk = s_tok[n_off + r], sl = (int)s_slot[n_off + r];
                moe_mid_f16[((uint64_t)tk * 8ULL + (uint64_t)sl) * (uint64_t)ffn_dim + row0 + ep_c] = smem.ep[r][ep_c];
            }
            __syncthreads();
        };
        flush_gu(0, cg0, cu0, cg1, cu1);
        if (has_hi) flush_gu(64, cg2, cu2, cg3, cu3);
    }
}

extern "C" __global__ void moe_gu_wmma_q5k_p(const uint8_t* __restrict__ w_gate_exps,
                                             const uint8_t* __restrict__ w_up_exps,
                                             const _Float16* __restrict__ cur_f16,
                                             const MoeGroupBuf* __restrict__ mg,
                                             _Float16* __restrict__ moe_mid_f16,
                                             int d_model, int ffn_dim) {
    int e = blockIdx_y;
    int na = mg->exp_cnt[e];
    if (na <= 0) return;
    int off = mg->exp_off[e];
    int row0 = blockIdx_x * 64;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;
    int half = lane >> 4, l16 = lane & 15;
    int nb = d_model >> 8;
    uint64_t rb = (uint64_t)nb * 176ULL;
    uint64_t exp_base = ((uint64_t)e * (uint64_t)ffn_dim + (uint64_t)row0) * rb;
    const uint8_t* rg_base = w_gate_exps + exp_base;
    const uint8_t* ru_base = w_up_exps   + exp_base;

    __shared__ union {
        struct {
            _Float16 Wg[64][40];
            _Float16 Wu[64][40];
            _Float16 X[128][40];
        } g;
        _Float16 ep[64][72];
    } smem;
    __shared__ int32_t s_tok[128];
    __shared__ int8_t  s_slot[128];

    int wr0 = tid >> 3, wsub = (tid & 7) << 2;
    int xr0 = tid >> 2, xsub = (tid & 3) << 3;
    int ep_r0 = tid >> 6, ep_c = tid & 63;

    for (int t0 = 0; t0 < na; t0 += 128) {
        int tn = na - t0; if (tn > 128) tn = 128;
        if (tid < 128) {
            if (tid < tn) { s_tok[tid] = mg->grp_tok[off + t0 + tid]; s_slot[tid] = mg->grp_slot[off + t0 + tid]; }
            else { s_tok[tid] = -1; s_slot[tid] = 0; }
        }
        __syncthreads();

        bool has_hi = (tn > 64);
        bool do0 = (wn < tn), do1 = (wn + 16 < tn), do2 = (wn + 64 < tn), do3 = (wn + 80 < tn);
        f32x8 cg0 = {0,0,0,0,0,0,0,0}, cg1 = {0,0,0,0,0,0,0,0}, cg2 = {0,0,0,0,0,0,0,0}, cg3 = {0,0,0,0,0,0,0,0};
        f32x8 cu0 = {0,0,0,0,0,0,0,0}, cu1 = {0,0,0,0,0,0,0,0}, cu2 = {0,0,0,0,0,0,0,0}, cu3 = {0,0,0,0,0,0,0,0};

        for (int ib = 0; ib < nb; ++ib) {
            const uint8_t* bg0 = rg_base + (uint64_t)(wr0)      * rb + (uint64_t)ib * 176ULL;
            const uint8_t* bg1 = rg_base + (uint64_t)(wr0 + 32) * rb + (uint64_t)ib * 176ULL;
            const uint8_t* bu0 = ru_base + (uint64_t)(wr0)      * rb + (uint64_t)ib * 176ULL;
            const uint8_t* bu1 = ru_base + (uint64_t)(wr0 + 32) * rb + (uint64_t)ib * 176ULL;
            float dg0 = f16_to_f32(*(const uint16_t*)bg0), dmg0 = f16_to_f32(*(const uint16_t*)(bg0 + 2));
            float dg1 = f16_to_f32(*(const uint16_t*)bg1), dmg1 = f16_to_f32(*(const uint16_t*)(bg1 + 2));
            float du0 = f16_to_f32(*(const uint16_t*)bu0), dmu0 = f16_to_f32(*(const uint16_t*)(bu0 + 2));
            float du1 = f16_to_f32(*(const uint16_t*)bu1), dmu1 = f16_to_f32(*(const uint16_t*)(bu1 + 2));
            uint32_t qhg0 = *(const uint32_t*)(bg0 + 16 + wsub);
            uint32_t qhg1 = *(const uint32_t*)(bg1 + 16 + wsub);
            uint32_t qhu0 = *(const uint32_t*)(bu0 + 16 + wsub);
            uint32_t qhu1 = *(const uint32_t*)(bu1 + 16 + wsub);

            #pragma unroll
            for (int il = 0; il < 4; ++il) {
                uint32_t qg0 = *(const uint32_t*)(bg0 + 48 + il * 32 + wsub);
                uint32_t qg1 = *(const uint32_t*)(bg1 + 48 + il * 32 + wsub);
                uint32_t qu0 = *(const uint32_t*)(bu0 + 48 + il * 32 + wsub);
                uint32_t qu1 = *(const uint32_t*)(bu1 + 48 + il * 32 + wsub);

                #pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    int sb = (il << 1) + hi;
                    int k0 = (ib << 8) + (sb << 5);
                    uint8_t bm = (uint8_t)(1u << sb);

                    int tk0 = s_tok[xr0];
                    if (tk0 >= 0) store_u4_lds(&smem.g.X[xr0][xsub], *(const uint4_t*)(cur_f16 + (uint64_t)tk0 * (uint64_t)d_model + k0 + xsub));
                    else zero_u4_lds(&smem.g.X[xr0][xsub]);
                    if (has_hi) {
                        int tk1 = s_tok[xr0 + 64];
                        if (tk1 >= 0) store_u4_lds(&smem.g.X[xr0 + 64][xsub], *(const uint4_t*)(cur_f16 + (uint64_t)tk1 * (uint64_t)d_model + k0 + xsub));
                        else zero_u4_lds(&smem.g.X[xr0 + 64][xsub]);
                    }

                    uint8_t sc, m;
                    auto unpack5 = [&](const uint8_t* bp, float d, float dm, uint32_t q, uint32_t qh, _Float16* dst) {
                        get_scale_min_k4(sb, bp + 4, sc, m);
                        float ds = d * (float)sc, mn = dm * (float)m;
                        uint32_t qq = hi ? ((q >> 4) & 0x0F0F0F0Fu) : (q & 0x0F0F0F0Fu);
                        store_f16x4_lds(dst,
                            (_Float16)(ds * (float)((qq & 0xFFu) + (((qh >>  0) & bm) ? 16 : 0)) - mn),
                            (_Float16)(ds * (float)(((qq >>  8) & 0xFFu) + (((qh >>  8) & bm) ? 16 : 0)) - mn),
                            (_Float16)(ds * (float)(((qq >> 16) & 0xFFu) + (((qh >> 16) & bm) ? 16 : 0)) - mn),
                            (_Float16)(ds * (float)(((qq >> 24) & 0xFFu) + (((qh >> 24) & bm) ? 16 : 0)) - mn));
                    };
                    unpack5(bg0, dg0, dmg0, qg0, qhg0, &smem.g.Wg[wr0][wsub]);
                    unpack5(bg1, dg1, dmg1, qg1, qhg1, &smem.g.Wg[wr0 + 32][wsub]);
                    unpack5(bu0, du0, dmu0, qu0, qhu0, &smem.g.Wu[wr0][wsub]);
                    unpack5(bu1, du1, dmu1, qu1, qhu1, &smem.g.Wu[wr0 + 32][wsub]);

                    __syncthreads();
                    if (do0) {
                        #pragma unroll
                        for (int kk = 0; kk < 32; kk += 16) {
                            f16x16 ag = load_f16x16_lds(&smem.g.Wg[wm + l16][kk]);
                            f16x16 au = load_f16x16_lds(&smem.g.Wu[wm + l16][kk]);
                            f16x16 b0 = load_f16x16_lds(&smem.g.X[wn + l16][kk]);
                            cg0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ag, b0, cg0);
                            cu0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(au, b0, cu0);
                            if (do1) {
                                f16x16 b1 = load_f16x16_lds(&smem.g.X[wn + 16 + l16][kk]);
                                cg1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ag, b1, cg1);
                                cu1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(au, b1, cu1);
                            }
                            if (do2) {
                                f16x16 b2 = load_f16x16_lds(&smem.g.X[wn + 64 + l16][kk]);
                                cg2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ag, b2, cg2);
                                cu2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(au, b2, cu2);
                            }
                            if (do3) {
                                f16x16 b3 = load_f16x16_lds(&smem.g.X[wn + 80 + l16][kk]);
                                cg3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ag, b3, cg3);
                                cu3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(au, b3, cu3);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        auto flush_gu = [&](int n_off, f32x8 ga, f32x8 ua, f32x8 gb, f32x8 ub) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lm = wm + i * 2 + half;
                smem.ep[wn + l16][lm]      = (_Float16)(siluf(ga[i]) * ua[i]);
                smem.ep[wn + 16 + l16][lm] = (_Float16)(siluf(gb[i]) * ub[i]);
            }
            __syncthreads();
            int lim = tn - n_off; if (lim > 64) lim = 64;
            for (int r = ep_r0; r < lim; r += 4) {
                int tk = s_tok[n_off + r], sl = (int)s_slot[n_off + r];
                moe_mid_f16[((uint64_t)tk * 8ULL + (uint64_t)sl) * (uint64_t)ffn_dim + row0 + ep_c] = smem.ep[r][ep_c];
            }
            __syncthreads();
        };
        flush_gu(0, cg0, cu0, cg1, cu1);
        if (has_hi) flush_gu(64, cg2, cu2, cg3, cu3);
    }
}

// Grid = (32 row-tiles, 256 experts) [L2-friendly!], Block = 256 (BM=64, BN=128, BK=32, Coalesced Epilogue!)
extern "C" __global__ void moe_dn_wmma_q4k_p(const uint8_t* __restrict__ w_down_exps,
                                             const _Float16* __restrict__ moe_mid_f16,
                                             const MoeGroupBuf* __restrict__ mg,
                                             _Float16* __restrict__ slot_out_f16,
                                             int ffn_dim, int d_model) {
    int e = blockIdx_y;
    int na = mg->exp_cnt[e];
    if (na <= 0) return;
    int off = mg->exp_off[e];
    int row0 = blockIdx_x * 64;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;
    int half = lane >> 4, l16 = lane & 15;
    uint64_t rb = (uint64_t)(ffn_dim >> 8) * 144ULL;
    const uint8_t* rbase = w_down_exps + ((uint64_t)e * (uint64_t)d_model + (uint64_t)row0) * rb;

    __shared__ union {
        struct {
            _Float16 W[64][40];
            _Float16 X[128][40];
        } g;
        _Float16 ep[64][72];
    } smem;
    __shared__ int32_t s_tok[128];
    __shared__ int8_t  s_slot[128];
    __shared__ float   s_wt[128];

    int wr0 = tid >> 3, wsub = (tid & 7) << 2;
    int xr0 = tid >> 2, xsub = (tid & 3) << 3;
    int ep_r0 = tid >> 6, ep_c = tid & 63;

    for (int t0 = 0; t0 < na; t0 += 128) {
        int tn = na - t0; if (tn > 128) tn = 128;
        if (tid < 128) {
            if (tid < tn) { s_tok[tid] = mg->grp_tok[off + t0 + tid]; s_slot[tid] = mg->grp_slot[off + t0 + tid]; s_wt[tid] = mg->grp_wt[off + t0 + tid]; }
            else { s_tok[tid] = -1; s_slot[tid] = 0; s_wt[tid] = 0.0f; }
        }
        __syncthreads();

        bool has_hi = (tn > 64);
        bool do0 = (wn < tn), do1 = (wn + 16 < tn), do2 = (wn + 64 < tn), do3 = (wn + 80 < tn);
        f32x8 cv0 = {0,0,0,0,0,0,0,0}, cv1 = {0,0,0,0,0,0,0,0}, cv2 = {0,0,0,0,0,0,0,0}, cv3 = {0,0,0,0,0,0,0,0};
        for (int ib = 0; ib < 2; ++ib) {
            const uint8_t* b0 = rbase + (uint64_t)(wr0)      * rb + (uint64_t)ib * 144ULL;
            const uint8_t* b1 = rbase + (uint64_t)(wr0 + 32) * rb + (uint64_t)ib * 144ULL;
            float d0 = f16_to_f32(*(const uint16_t*)b0), dm0 = f16_to_f32(*(const uint16_t*)(b0 + 2));
            float d1 = f16_to_f32(*(const uint16_t*)b1), dm1 = f16_to_f32(*(const uint16_t*)(b1 + 2));

            #pragma unroll
            for (int il = 0; il < 4; ++il) {
                uint32_t q0 = *(const uint32_t*)(b0 + 16 + il * 32 + wsub);
                uint32_t q1 = *(const uint32_t*)(b1 + 16 + il * 32 + wsub);
                #pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    int sb = (il << 1) + hi;
                    int k0 = (ib << 8) + (sb << 5);
                    int tk0 = s_tok[xr0];
                    if (tk0 >= 0) store_u4_lds(&smem.g.X[xr0][xsub], *(const uint4_t*)(moe_mid_f16 + ((uint64_t)tk0 * 8ULL + (uint64_t)s_slot[xr0]) * 512ULL + k0 + xsub));
                    else zero_u4_lds(&smem.g.X[xr0][xsub]);
                    if (has_hi) {
                        int tk1 = s_tok[xr0 + 64];
                        if (tk1 >= 0) store_u4_lds(&smem.g.X[xr0 + 64][xsub], *(const uint4_t*)(moe_mid_f16 + ((uint64_t)tk1 * 8ULL + (uint64_t)s_slot[xr0 + 64]) * 512ULL + k0 + xsub));
                        else zero_u4_lds(&smem.g.X[xr0 + 64][xsub]);
                    }

                    uint8_t sc, m;
                    auto unpack4 = [&](const uint8_t* bp, float d, float dm, uint32_t q, _Float16* dst) {
                        get_scale_min_k4(sb, bp + 4, sc, m);
                        float ds = d * (float)sc, mn = dm * (float)m;
                        uint32_t qq = hi ? ((q >> 4) & 0x0F0F0F0Fu) : (q & 0x0F0F0F0Fu);
                        store_f16x4_lds(dst,
                            (_Float16)(ds * (float)(qq & 0xFFu) - mn),
                            (_Float16)(ds * (float)((qq >> 8) & 0xFFu) - mn),
                            (_Float16)(ds * (float)((qq >> 16) & 0xFFu) - mn),
                            (_Float16)(ds * (float)((qq >> 24) & 0xFFu) - mn));
                    };
                    unpack4(b0, d0, dm0, q0, &smem.g.W[wr0][wsub]);
                    unpack4(b1, d1, dm1, q1, &smem.g.W[wr0 + 32][wsub]);

                    __syncthreads();
                    if (do0) {
                        #pragma unroll
                        for (int kk = 0; kk < 32; kk += 16) {
                            f16x16 af = load_f16x16_lds(&smem.g.W[wm + l16][kk]);
                            cv0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&smem.g.X[wn + l16][kk]), cv0);
                            if (do1) cv1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&smem.g.X[wn + 16 + l16][kk]), cv1);
                            if (do2) cv2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&smem.g.X[wn + 64 + l16][kk]), cv2);
                            if (do3) cv3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&smem.g.X[wn + 80 + l16][kk]), cv3);
                        }
                    }
                    __syncthreads();
                }
            }
        }
        auto flush_dn = [&](int n_off, f32x8 ca, f32x8 cb) {
            float wa = s_wt[n_off + wn + l16], wb = s_wt[n_off + wn + 16 + l16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lm = wm + i * 2 + half;
                smem.ep[wn + l16][lm]      = (_Float16)(wa * ca[i]);
                smem.ep[wn + 16 + l16][lm] = (_Float16)(wb * cb[i]);
            }
            __syncthreads();
            int lim = tn - n_off; if (lim > 64) lim = 64;
            for (int r = ep_r0; r < lim; r += 4) {
                int tk = s_tok[n_off + r], sl = (int)s_slot[n_off + r];
                slot_out_f16[((uint64_t)tk * 8ULL + (uint64_t)sl) * (uint64_t)d_model + row0 + ep_c] = smem.ep[r][ep_c];
            }
            __syncthreads();
        };
        flush_dn(0, cv0, cv1);
        if (has_hi) flush_dn(64, cv2, cv3);
    }
}

extern "C" __global__ void moe_dn_wmma_q5k_p(const uint8_t* __restrict__ w_down_exps,
                                             const _Float16* __restrict__ moe_mid_f16,
                                             const MoeGroupBuf* __restrict__ mg,
                                             _Float16* __restrict__ slot_out_f16,
                                             int ffn_dim, int d_model) {
    int e = blockIdx_y;
    int na = mg->exp_cnt[e];
    if (na <= 0) return;
    int off = mg->exp_off[e];
    int row0 = blockIdx_x * 64;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;
    int half = lane >> 4, l16 = lane & 15;
    uint64_t rb = (uint64_t)(ffn_dim >> 8) * 176ULL;
    const uint8_t* rbase = w_down_exps + ((uint64_t)e * (uint64_t)d_model + (uint64_t)row0) * rb;

    __shared__ union {
        struct {
            _Float16 W[64][40];
            _Float16 X[128][40];
        } g;
        _Float16 ep[64][72];
    } smem;
    __shared__ int32_t s_tok[128];
    __shared__ int8_t  s_slot[128];
    __shared__ float   s_wt[128];

    int wr0 = tid >> 3, wsub = (tid & 7) << 2;
    int xr0 = tid >> 2, xsub = (tid & 3) << 3;
    int ep_r0 = tid >> 6, ep_c = tid & 63;

    for (int t0 = 0; t0 < na; t0 += 128) {
        int tn = na - t0; if (tn > 128) tn = 128;
        if (tid < 128) {
            if (tid < tn) { s_tok[tid] = mg->grp_tok[off + t0 + tid]; s_slot[tid] = mg->grp_slot[off + t0 + tid]; s_wt[tid] = mg->grp_wt[off + t0 + tid]; }
            else { s_tok[tid] = -1; s_slot[tid] = 0; s_wt[tid] = 0.0f; }
        }
        __syncthreads();

        bool has_hi = (tn > 64);
        bool do0 = (wn < tn), do1 = (wn + 16 < tn), do2 = (wn + 64 < tn), do3 = (wn + 80 < tn);
        f32x8 cv0 = {0,0,0,0,0,0,0,0}, cv1 = {0,0,0,0,0,0,0,0}, cv2 = {0,0,0,0,0,0,0,0}, cv3 = {0,0,0,0,0,0,0,0};
        for (int ib = 0; ib < 2; ++ib) {
            const uint8_t* b0 = rbase + (uint64_t)(wr0)      * rb + (uint64_t)ib * 176ULL;
            const uint8_t* b1 = rbase + (uint64_t)(wr0 + 32) * rb + (uint64_t)ib * 176ULL;
            float d0 = f16_to_f32(*(const uint16_t*)b0), dm0 = f16_to_f32(*(const uint16_t*)(b0 + 2));
            float d1 = f16_to_f32(*(const uint16_t*)b1), dm1 = f16_to_f32(*(const uint16_t*)(b1 + 2));
            uint32_t qh0 = *(const uint32_t*)(b0 + 16 + wsub);
            uint32_t qh1 = *(const uint32_t*)(b1 + 16 + wsub);

            #pragma unroll
            for (int il = 0; il < 4; ++il) {
                uint32_t q0 = *(const uint32_t*)(b0 + 48 + il * 32 + wsub);
                uint32_t q1 = *(const uint32_t*)(b1 + 48 + il * 32 + wsub);
                #pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    int sb = (il << 1) + hi;
                    int k0 = (ib << 8) + (sb << 5);
                    uint8_t bm = (uint8_t)(1u << sb);

                    int tk0 = s_tok[xr0];
                    if (tk0 >= 0) store_u4_lds(&smem.g.X[xr0][xsub], *(const uint4_t*)(moe_mid_f16 + ((uint64_t)tk0 * 8ULL + (uint64_t)s_slot[xr0]) * 512ULL + k0 + xsub));
                    else zero_u4_lds(&smem.g.X[xr0][xsub]);
                    if (has_hi) {
                        int tk1 = s_tok[xr0 + 64];
                        if (tk1 >= 0) store_u4_lds(&smem.g.X[xr0 + 64][xsub], *(const uint4_t*)(moe_mid_f16 + ((uint64_t)tk1 * 8ULL + (uint64_t)s_slot[xr0 + 64]) * 512ULL + k0 + xsub));
                        else zero_u4_lds(&smem.g.X[xr0 + 64][xsub]);
                    }

                    uint8_t sc, m;
                    auto unpack5 = [&](const uint8_t* bp, float d, float dm, uint32_t q, uint32_t qh, _Float16* dst) {
                        get_scale_min_k4(sb, bp + 4, sc, m);
                        float ds = d * (float)sc, mn = dm * (float)m;
                        uint32_t qq = hi ? ((q >> 4) & 0x0F0F0F0Fu) : (q & 0x0F0F0F0Fu);
                        store_f16x4_lds(dst,
                            (_Float16)(ds * (float)((qq & 0xFFu) + (((qh >>  0) & bm) ? 16 : 0)) - mn),
                            (_Float16)(ds * (float)(((qq >>  8) & 0xFFu) + (((qh >>  8) & bm) ? 16 : 0)) - mn),
                            (_Float16)(ds * (float)(((qq >> 16) & 0xFFu) + (((qh >> 16) & bm) ? 16 : 0)) - mn),
                            (_Float16)(ds * (float)(((qq >> 24) & 0xFFu) + (((qh >> 24) & bm) ? 16 : 0)) - mn));
                    };
                    unpack5(b0, d0, dm0, q0, qh0, &smem.g.W[wr0][wsub]);
                    unpack5(b1, d1, dm1, q1, qh1, &smem.g.W[wr0 + 32][wsub]);

                    __syncthreads();
                    if (do0) {
                        #pragma unroll
                        for (int kk = 0; kk < 32; kk += 16) {
                            f16x16 af = load_f16x16_lds(&smem.g.W[wm + l16][kk]);
                            cv0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&smem.g.X[wn + l16][kk]), cv0);
                            if (do1) cv1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&smem.g.X[wn + 16 + l16][kk]), cv1);
                            if (do2) cv2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&smem.g.X[wn + 64 + l16][kk]), cv2);
                            if (do3) cv3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&smem.g.X[wn + 80 + l16][kk]), cv3);
                        }
                    }
                    __syncthreads();
                }
            }
        }
        auto flush_dn = [&](int n_off, f32x8 ca, f32x8 cb) {
            float wa = s_wt[n_off + wn + l16], wb = s_wt[n_off + wn + 16 + l16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lm = wm + i * 2 + half;
                smem.ep[wn + l16][lm]      = (_Float16)(wa * ca[i]);
                smem.ep[wn + 16 + l16][lm] = (_Float16)(wb * cb[i]);
            }
            __syncthreads();
            int lim = tn - n_off; if (lim > 64) lim = 64;
            for (int r = ep_r0; r < lim; r += 4) {
                int tk = s_tok[n_off + r], sl = (int)s_slot[n_off + r];
                slot_out_f16[((uint64_t)tk * 8ULL + (uint64_t)sl) * (uint64_t)d_model + row0 + ep_c] = smem.ep[r][ep_c];
            }
            __syncthreads();
        };
        flush_dn(0, cv0, cv1);
        if (has_hi) flush_dn(64, cv2, cv3);
    }
}

extern "C" __global__ void moe_dn_wmma_q6k_p(const uint8_t* __restrict__ w_down_exps,
                                             const _Float16* __restrict__ moe_mid_f16,
                                             const MoeGroupBuf* __restrict__ mg,
                                             _Float16* __restrict__ slot_out_f16,
                                             int ffn_dim, int d_model) {
    int e = blockIdx_y;
    int na = mg->exp_cnt[e];
    if (na <= 0) return;
    int off = mg->exp_off[e];
    int row0 = blockIdx_x * 64;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;
    int half = lane >> 4, l16 = lane & 15;
    uint64_t rb = (uint64_t)(ffn_dim >> 8) * 210ULL;
    const uint8_t* rbase = w_down_exps + ((uint64_t)e * (uint64_t)d_model + (uint64_t)row0) * rb;

    __shared__ union {
        struct {
            _Float16 W[64][40];
            _Float16 X[128][40];
        } g;
        _Float16 ep[64][72];
    } smem;
    __shared__ int32_t s_tok[128];
    __shared__ int8_t  s_slot[128];
    __shared__ float   s_wt[128];

    int wr0 = tid >> 3, wsub = (tid & 7) << 2;
    int is = (wsub >> 4);
    int xr0 = tid >> 2, xsub = (tid & 3) << 3;
    int ep_r0 = tid >> 6, ep_c = tid & 63;

    for (int t0 = 0; t0 < na; t0 += 128) {
        int tn = na - t0; if (tn > 128) tn = 128;
        if (tid < 128) {
            if (tid < tn) { s_tok[tid] = mg->grp_tok[off + t0 + tid]; s_slot[tid] = mg->grp_slot[off + t0 + tid]; s_wt[tid] = mg->grp_wt[off + t0 + tid]; }
            else { s_tok[tid] = -1; s_slot[tid] = 0; s_wt[tid] = 0.0f; }
        }
        __syncthreads();

        bool has_hi = (tn > 64);
        bool do0 = (wn < tn), do1 = (wn + 16 < tn), do2 = (wn + 64 < tn), do3 = (wn + 80 < tn);
        f32x8 cv0 = {0,0,0,0,0,0,0,0}, cv1 = {0,0,0,0,0,0,0,0}, cv2 = {0,0,0,0,0,0,0,0}, cv3 = {0,0,0,0,0,0,0,0};
        for (int ib = 0; ib < 2; ++ib) {
            const uint8_t* b0 = rbase + (uint64_t)(wr0)      * rb + (uint64_t)ib * 210ULL;
            const uint8_t* b1 = rbase + (uint64_t)(wr0 + 32) * rb + (uint64_t)ib * 210ULL;
            float d0 = f16_to_f32(*(const uint16_t*)(b0 + 208));
            float d1 = f16_to_f32(*(const uint16_t*)(b1 + 208));

            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t qh0 = load_u32_u16(b0 + 128 + 32 * h + wsub);
                uint32_t qh1 = load_u32_u16(b1 + 128 + 32 * h + wsub);
                uint32_t ql0a = load_u32_u16(b0 + 64 * h + 0  + wsub);
                uint32_t ql0b = load_u32_u16(b0 + 64 * h + 32 + wsub);
                uint32_t ql1a = load_u32_u16(b1 + 64 * h + 0  + wsub);
                uint32_t ql1b = load_u32_u16(b1 + 64 * h + 32 + wsub);
                const int8_t* sc0 = (const int8_t*)(b0 + 192) + 8 * h;
                const int8_t* sc1 = (const int8_t*)(b1 + 192) + 8 * h;

                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    int k0 = (ib << 8) + (h << 7) + (grp << 5);
                    int tk0 = s_tok[xr0];
                    if (tk0 >= 0) store_u4_lds(&smem.g.X[xr0][xsub], *(const uint4_t*)(moe_mid_f16 + ((uint64_t)tk0 * 8ULL + (uint64_t)s_slot[xr0]) * 512ULL + k0 + xsub));
                    else zero_u4_lds(&smem.g.X[xr0][xsub]);
                    if (has_hi) {
                        int tk1 = s_tok[xr0 + 64];
                        if (tk1 >= 0) store_u4_lds(&smem.g.X[xr0 + 64][xsub], *(const uint4_t*)(moe_mid_f16 + ((uint64_t)tk1 * 8ULL + (uint64_t)s_slot[xr0 + 64]) * 512ULL + k0 + xsub));
                        else zero_u4_lds(&smem.g.X[xr0 + 64][xsub]);
                    }

                    uint32_t ql0 = (grp & 1) ? ql0b : ql0a;
                    uint32_t ql1 = (grp & 1) ? ql1b : ql1a;
                    float wsc0 = d0 * (float)sc0[grp * 2 + is];
                    float wsc1 = d1 * (float)sc1[grp * 2 + is];
                    int qh_sh = grp << 1;

                    auto unpack6 = [&](uint32_t ql, uint32_t qh, float wsc, _Float16* dst) {
                        _Float16 out4[4];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            uint8_t l = (uint8_t)((ql >> (i*8)) & 0xFFu);
                            uint8_t hv = (uint8_t)((qh >> (i*8)) & 0xFFu);
                            uint8_t lo = (grp < 2) ? (l & 0xF) : (l >> 4);
                            uint8_t hi = ((hv >> qh_sh) & 3) << 4;
                            out4[i] = (_Float16)(wsc * (float)((int)(lo | hi) - 32));
                        }
                        store_f16x4_lds(dst, out4[0], out4[1], out4[2], out4[3]);
                    };
                    unpack6(ql0, qh0, wsc0, &smem.g.W[wr0][wsub]);
                    unpack6(ql1, qh1, wsc1, &smem.g.W[wr0 + 32][wsub]);

                    __syncthreads();
                    if (do0) {
                        #pragma unroll
                        for (int kk = 0; kk < 32; kk += 16) {
                            f16x16 af = load_f16x16_lds(&smem.g.W[wm + l16][kk]);
                            cv0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&smem.g.X[wn + l16][kk]), cv0);
                            if (do1) cv1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&smem.g.X[wn + 16 + l16][kk]), cv1);
                            if (do2) cv2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&smem.g.X[wn + 64 + l16][kk]), cv2);
                            if (do3) cv3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&smem.g.X[wn + 80 + l16][kk]), cv3);
                        }
                    }
                    __syncthreads();
                }
            }
        }
        auto flush_dn = [&](int n_off, f32x8 ca, f32x8 cb) {
            float wa = s_wt[n_off + wn + l16], wb = s_wt[n_off + wn + 16 + l16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lm = wm + i * 2 + half;
                smem.ep[wn + l16][lm]      = (_Float16)(wa * ca[i]);
                smem.ep[wn + 16 + l16][lm] = (_Float16)(wb * cb[i]);
            }
            __syncthreads();
            int lim = tn - n_off; if (lim > 64) lim = 64;
            for (int r = ep_r0; r < lim; r += 4) {
                int tk = s_tok[n_off + r], sl = (int)s_slot[n_off + r];
                slot_out_f16[((uint64_t)tk * 8ULL + (uint64_t)sl) * (uint64_t)d_model + row0 + ep_c] = smem.ep[r][ep_c];
            }
            __syncthreads();
        };
        flush_dn(0, cv0, cv1);
        if (has_hi) flush_dn(64, cv2, cv3);
    }
}

extern "C" __global__ void moe_sum_hc_combine_p(const _Float16* __restrict__ slot_out_f16,
                                                const float* __restrict__ shexp_out,
                                                const float* __restrict__ sh_gate,
                                                const float* __restrict__ lo_inj,
                                                float* __restrict__ res_hc,
                                                int d_model, int B) {
    int t = blockIdx_y;
    if (t >= B) return;
    int j = blockIdx_x * 256 + threadIdx_x;
    if (j >= d_model) return;
    const _Float16* st = slot_out_f16 + (uint64_t)t * 8ULL * (uint64_t)d_model + j;
    float msum = (float)st[0*d_model] + (float)st[1*d_model] + (float)st[2*d_model] + (float)st[3*d_model]
               + (float)st[4*d_model] + (float)st[5*d_model] + (float)st[6*d_model] + (float)st[7*d_model];
    float b = msum + shexp_out[(uint64_t)t * d_model + j] * sh_gate[t];
    const float* inj = lo_inj + (uint64_t)t * 260ULL + 256ULL;
    float* dst = res_hc + (uint64_t)t * 8192ULL;
    #pragma unroll
    for (int s = 0; s < 4; ++s) dst[s * d_model + j] += b * (2.0f * sigmoidf(inj[s]));
}

// ============================================================================
// 3. Causal B <= 1024 Embed, Vectorized FP16-Only RMSNorm, PLE, Chunk-WY GDN, Attn & blk.40
// ============================================================================
extern "C" __global__ void embed_iq4_nl_p(const uint8_t* __restrict__ tok_embd,
                                          const int32_t* __restrict__ toks,
                                          float* __restrict__ res_hc,
                                          int d_model, int hc_count, int B) {
    static const int8_t kvalues[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    int t = blockIdx_y;
    if (t >= B) return;
    int idx = blockIdx_x * blockDim_x + threadIdx_x;
    if (idx >= d_model) return;
    int nb = d_model >> 5;
    const uint8_t* row = tok_embd + (uint64_t)toks[t] * (uint64_t)nb * 18ULL;
    int ib = idx >> 5, j = idx & 31;
    const uint8_t* blk = row + (uint64_t)ib * 18ULL;
    float d = f16_to_f32(*(const uint16_t*)blk);
    uint8_t byte = blk[2 + (j & 15)];
    int q = (j < 16) ? (byte & 0xF) : (byte >> 4);
    float val = d * (float)kvalues[q];
    float* dst = res_hc + (uint64_t)t * (uint64_t)(hc_count * d_model);
    #pragma unroll
    for (int s = 0; s < 4; ++s) dst[s * d_model + idx] = val;
}

// Vectorized float4_t Grouped RMSNorm (writes ONLY out_f16 when out_f32==nullptr -> saves 2.7 GB DRAM!)
extern "C" __global__ void grouped_rms_norm_f16_p(const float* __restrict__ x,
                                                  const float* __restrict__ w,
                                                  float* __restrict__ out_f32,
                                                  _Float16* __restrict__ out_f16,
                                                  int dim, int n_groups, int B, float eps) {
    int t = blockIdx_y, g = blockIdx_x;
    if (t >= B || g >= n_groups) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int stride = n_groups * dim;
    const float4_t* xg = (const float4_t*)(x + (uint64_t)t * stride + g * dim);
    const float4_t* wg = (const float4_t*)(w + g * dim);
    float4_t* og = out_f32 ? (float4_t*)(out_f32 + (uint64_t)t * stride + g * dim) : nullptr;
    uint64_t* oh = out_f16 ? (uint64_t*)(out_f16 + (uint64_t)t * stride + g * dim) : nullptr;

    float4_t v0 = xg[tid], v1 = xg[tid + 256];
    float sq = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
             + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
    sq = warp_reduce_sum(sq);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    if (tid == 0) sw[0] = rsqrtf((sw[0]+sw[1]+sw[2]+sw[3]+sw[4]+sw[5]+sw[6]+sw[7]) / (float)dim + eps);
    __syncthreads();
    float inv = sw[0];

    float4_t w0 = wg[tid], w1 = wg[tid + 256];
    float4_t o0 = { v0.x*inv*w0.x, v0.y*inv*w0.y, v0.z*inv*w0.z, v0.w*inv*w0.w };
    float4_t o1 = { v1.x*inv*w1.x, v1.y*inv*w1.y, v1.z*inv*w1.z, v1.w*inv*w1.w };
    if (og) { og[tid] = o0; og[tid + 256] = o1; }
    if (oh) {
        _Float16 h0[4] = { (_Float16)o0.x, (_Float16)o0.y, (_Float16)o0.z, (_Float16)o0.w };
        _Float16 h1[4] = { (_Float16)o1.x, (_Float16)o1.y, (_Float16)o1.z, (_Float16)o1.w };
        oh[tid]       = *(const uint64_t*)h0;
        oh[tid + 256] = *(const uint64_t*)h1;
    }
}

extern "C" __global__ void f32_to_f16_p(const float* __restrict__ src,
                                        _Float16* __restrict__ dst,
                                        int n) {
    int i = blockIdx_x * blockDim_x + threadIdx_x;
    if (i < n) dst[i] = (_Float16)src[i];
}

extern "C" __global__ void silu_mul_f16_p(const float* __restrict__ g,
                                          const float* __restrict__ u,
                                          _Float16* __restrict__ out_f16,
                                          int n) {
    int i = blockIdx_x * blockDim_x + threadIdx_x;
    if (i < n) out_f16[i] = (_Float16)(siluf(g[i]) * u[i]);
}

extern "C" __global__ void ple_gate_value_p(const float* __restrict__ key_norm,
                                            const float* __restrict__ query_norm,
                                            const float* __restrict__ value,
                                            float* __restrict__ gated,
                                            int d_model, int hc, int B) {
    int t = blockIdx_y, s = blockIdx_x;
    if (t >= B || s >= hc) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    const float* ks = key_norm + (uint64_t)t * 8192 + s * d_model;
    const float* qs = query_norm + (uint64_t)t * 8192 + s * d_model;
    const float* vt = value + (uint64_t)t * d_model;
    float* gs = gated + (uint64_t)t * 8192 + s * d_model;
    float dot = 0.0f;
    for (int i = tid; i < d_model; i += 256) dot += ks[i] * qs[i];
    dot = warp_reduce_sum(dot);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = dot;
    __syncthreads();
    if (tid == 0) {
        float sum = sw[0]+sw[1]+sw[2]+sw[3]+sw[4]+sw[5]+sw[6]+sw[7];
        float scaled = sum * rsqrtf((float)d_model);
        float a = scaled >= 0.0f ? scaled : -scaled;
        float mag = sqrtf(a > 1e-6f ? a : 1e-6f);
        float sgn = (scaled > 0.0f) ? 1.0f : ((scaled < 0.0f) ? -1.0f : 0.0f);
        sw[0] = sigmoidf(sgn * mag);
    }
    __syncthreads();
    float gate = sw[0];
    for (int i = tid; i < d_model; i += 256) gs[i] = gate * vt[i];
}

// 100% Parallel Causal PLE Dilated Conv1D (reads hist read-only; followed by O(1) ple_conv_commit_p!)
// Grid = (32, B, 1), Block = 256
extern "C" __global__ void ple_conv1d_prefill_p(float* __restrict__ res_hc,
                                                const float* __restrict__ gated,
                                                const float* __restrict__ normed,
                                                const float* __restrict__ hist,
                                                const uint16_t* __restrict__ conv_w_f16,
                                                int B, int hc_dim) {
    int c = blockIdx_x * 256 + threadIdx_x;
    int t = blockIdx_y;
    if (c >= hc_dim || t >= B) return;
    const uint16_t* wc = conv_w_f16 + c * 4;
    float w0 = f16_to_f32(wc[0]), w1 = f16_to_f32(wc[1]), w2 = f16_to_f32(wc[2]), w3 = f16_to_f32(wc[3]);
    float x0 = (t >= 9) ? normed[(uint64_t)(t - 9) * hc_dim + c] : hist[(uint64_t)(t + 0) * hc_dim + c];
    float x1 = (t >= 6) ? normed[(uint64_t)(t - 6) * hc_dim + c] : hist[(uint64_t)(t + 3) * hc_dim + c];
    float x2 = (t >= 3) ? normed[(uint64_t)(t - 3) * hc_dim + c] : hist[(uint64_t)(t + 6) * hc_dim + c];
    float x3 = normed[(uint64_t)t * hc_dim + c];
    float conv = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
    uint64_t off = (uint64_t)t * hc_dim + c;
    res_hc[off] += gated[off] + siluf(conv);
}

// 100% Parallel Causal GDN Conv1D + SiLU + L2-Norm + beta/g! Grid = (64, B), Block = 32
// Writes FP16 conv_out_f16 (2x less DRAM traffic for Chunk-WY GDN!) + optional FP32 pend_qkv for rollback!
extern "C" __global__ void gdn_conv_l2_bg_prefill_p(const float* __restrict__ qkvz,
                                                    const float* __restrict__ conv_state,
                                                    const float* __restrict__ conv_w,
                                                    const float* __restrict__ ba,
                                                    const float* __restrict__ dt_bias,
                                                    const float* __restrict__ ssm_a,
                                                    _Float16* __restrict__ conv_out_f16,
                                                    float* __restrict__ beta_out,
                                                    float* __restrict__ g_out,
                                                    float* __restrict__ pend_qkv,
                                                    int B, float eps) {
    int h = blockIdx_x, t = blockIdx_y;
    if (t >= B) return;
    int lane = threadIdx_x & 31, base = h * 128;
    float vals[4], sq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int c = base + r * 32 + lane;
        const float* wc = conv_w + c * 4;
        float x0 = (t >= 3) ? qkvz[(uint64_t)(t - 3) * 12288 + c] : conv_state[(t + 0) * 8192 + c];
        float x1 = (t >= 2) ? qkvz[(uint64_t)(t - 2) * 12288 + c] : conv_state[(t + 1) * 8192 + c];
        float x2 = (t >= 1) ? qkvz[(uint64_t)(t - 1) * 12288 + c] : conv_state[(t + 2) * 8192 + c];
        float x3 = qkvz[(uint64_t)t * 12288 + c];
        if (pend_qkv) pend_qkv[(uint64_t)t * 8192 + c] = x3;
        float v = siluf(wc[0]*x0 + wc[1]*x1 + wc[2]*x2 + wc[3]*x3);
        vals[r] = v; sq += v * v;
    }
    if (h < 32) {
        float inv = rsqrtf(bcast0_f32(warp_reduce_sum(sq)) + eps);
        #pragma unroll
        for (int r = 0; r < 4; ++r) conv_out_f16[(uint64_t)t * 8192 + base + r * 32 + lane] = (_Float16)(vals[r] * inv);
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) conv_out_f16[(uint64_t)t * 8192 + base + r * 32 + lane] = (_Float16)vals[r];
        if (lane == 0) {
            int hv = h - 32;
            const float* bat = ba + (uint64_t)t * 64;
            beta_out[t * 32 + hv] = sigmoidf(bat[hv]);
            g_out[t * 32 + hv] = softplusf(bat[32 + hv] + dt_bias[hv]) * ssm_a[hv];
        }
    }
}

// Race-free 5-us conv_state commit for any B >= 1: Grid = (32, 1), Block = 256
extern "C" __global__ void gdn_conv_commit_p(const float* __restrict__ qkvz,
                                             float* __restrict__ conv_state,
                                             int B, int qkv_stride) {
    int c = blockIdx_x * 256 + threadIdx_x;
    if (c >= 8192) return;
    float o0 = conv_state[0 * 8192 + c], o1 = conv_state[1 * 8192 + c], o2 = conv_state[2 * 8192 + c];
    float n0 = (B >= 3) ? qkvz[(uint64_t)(B - 3) * (uint64_t)qkv_stride + c] : ((B == 2) ? o2 : o1);
    float n1 = (B >= 2) ? qkvz[(uint64_t)(B - 2) * (uint64_t)qkv_stride + c] : o2;
    float n2 = qkvz[(uint64_t)(B - 1) * (uint64_t)qkv_stride + c];
    conv_state[0 * 8192 + c] = n0;
    conv_state[1 * 8192 + c] = n1;
    conv_state[2 * 8192 + c] = n2;
}

// ============================================================================
// 32-Col Register-Resident Chunk-Parallel WY-Form WMMA Gated DeltaNet (C = 16)!
// - 4x less Q/K DRAM traffic (FP16 conv_out_f16 + 32 cols/WG via 8 warps!)
// - 28.5 KiB LDS (<32 KiB -> 2 WGs/CU = 512 threads/CU!)
// - 100% ds_read_b128 LDS loads in BOTH Step 2 AND Step 5b (transposed Kt unioned with dead Q!)
// - Full 32-lane warp solves all 32 columns of WY recurrence in parallel!
// Grid = (32 v-heads, 4 col-tiles of 32 = 128 cols), Block = 256 (8 warps)
// ============================================================================
extern "C" __global__ void gdn_step_chunk_wmma_p(const _Float16* __restrict__ conv_out_f16,
                                                 const float* __restrict__ g_in,
                                                 const float* __restrict__ beta_in,
                                                 float* __restrict__ state,
                                                 float* __restrict__ out,
                                                 int B) {
    const int h_v = blockIdx_x, h_k = h_v & 15;
    const int col0 = blockIdx_y * 32;
    const int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    const int cg = wid >> 2, dw = wid & 3; // cg in {0,1} (16 cols each), dw in {0..3} (32 dims each)
    const int half = lane >> 4, l16 = lane & 15;

    __shared__ _Float16 s_Sf16[32][136];  // 8,704 B
    __shared__ _Float16 s_K[16][136];     // 4,352 B
    __shared__ union {
        _Float16 Q[16][136];              // 4,352 B (alive in Step 1..2)
        _Float16 Kt[128][24];             // 6,144 B (transposed K, alive in Step 3..5b!)
    } u_qkt;
    __shared__ float    s_G[16], s_expG[16], s_expGend[16], s_beta[16]; // 256 B
    __shared__ float    s_KK[16][16];     // 1,024 B
    __shared__ float    s_QK[16][16];     // 1,024 B
    __shared__ float    s_SK[32][16];     // 2,048 B
    __shared__ float    s_SQ[32][16];     // 2,048 B
    __shared__ float    s_U[32][16];      // 2,048 B (holds V[c][t] in Step 1, overwritten in-place with U[c][t] in Step 4!)
    __shared__ _Float16 s_Us[32][24];     // 1,536 B
    // Total LDS = 29,184 B (28.5 KiB -> 2 WGs/CU!)

    float* st_base = state + ((uint64_t)h_v * 128ULL + (uint64_t)col0) * 128ULL;

    int d0 = dw * 32 + l16;
    int d1 = d0 + 16;
    int c_base = cg * 16;
    f32x8 s0, s1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = c_base + i * 2 + half;
        float v0 = st_base[c * 128 + d0];
        float v1 = st_base[c * 128 + d1];
        s0[i] = v0; s1[i] = v1;
        s_Sf16[c][d0] = (_Float16)v0;
        s_Sf16[c][d1] = (_Float16)v1;
    }
    __syncthreads();

    // Precompute vectorized load coords: 256 threads x 8 f16s (uint4_t) = 2048 f16s = [16][128] in ONE load!
    int qt_r = tid >> 4;        // 0..15 (token t)
    int qt_c = (tid & 15) << 3; // 0, 8, ..., 120 (8 f16s = 16 bytes!)

    for (int c0 = 0; c0 < B; c0 += 16) {
        int cn = B - c0; if (cn > 16) cn = 16;

        // 1. Single 128-bit coalesced load of Q[16][128] and K[16][128] directly from FP16 conv_out_f16!
        if (qt_r < cn) {
            const _Float16* ct = conv_out_f16 + (uint64_t)(c0 + qt_r) * 8192ULL;
            store_u4_lds(&u_qkt.Q[qt_r][qt_c], *(const uint4_t*)(ct + h_k * 128 + qt_c));
            store_u4_lds(&s_K[qt_r][qt_c],     *(const uint4_t*)(ct + (16 + h_k) * 128 + qt_c));
        } else {
            zero_u4_lds(&u_qkt.Q[qt_r][qt_c]);
            zero_u4_lds(&s_K[qt_r][qt_c]);
        }
        // Coalesced load of V[16][32] -> stored transposed as s_U[c][t] (512 f16s -> 2 per thread!)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 256;
            int t = idx >> 5, c = idx & 31;
            s_U[c][t] = (t < cn) ? (float)conv_out_f16[(uint64_t)(c0 + t) * 8192ULL + 32 * 128 + h_v * 128 + col0 + c] : 0.0f;
        }
        if (tid == 0) {
            float acc_g = 0.0f;
            for (int t = 0; t < 16; ++t) {
                if (t < cn) { acc_g += g_in[(c0 + t) * 32 + h_v]; s_G[t] = acc_g; s_beta[t] = beta_in[(c0 + t) * 32 + h_v]; }
                else { s_G[t] = acc_g; s_beta[t] = 0.0f; }
            }
        }
        __syncthreads();
        if (tid < 16) {
            s_expG[tid] = expf(s_G[tid]);
            s_expGend[tid] = expf(s_G[15] - s_G[tid]);
        }

        // 2. 6 warps compute KK, QK, SK0, SQ0, SK1, SQ1 simultaneously via 8x ds_read_b128 WMMAs!
        if (wid < 6) {
            f32x8 acc = {0,0,0,0,0,0,0,0};
            const _Float16 (*A)[136]  = (wid == 0) ? s_K : ((wid == 1) ? u_qkt.Q : ((wid < 4) ? s_Sf16 : (s_Sf16 + 16)));
            const _Float16 (*Bm)[136] = (wid == 3 || wid == 5) ? u_qkt.Q : s_K;
            #pragma unroll
            for (int d = 0; d < 128; d += 16) {
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_f16x16_lds(&A[l16][d]),
                                                                 load_f16x16_lds(&Bm[l16][d]), acc);
            }
            float (*dst)[16] = (wid == 0) ? s_KK : ((wid == 1) ? s_QK : ((wid == 2) ? s_SK : ((wid == 3) ? s_SQ : ((wid == 4) ? (s_SK + 16) : (s_SQ + 16)))));
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i * 2 + half][l16] = acc[i];
        }
        __syncthreads();

        // 3. Apply causal decay masks (1 entry/thread!) AND transpose s_K -> u_qkt.Kt (s_Q is now dead!)
        {
            int t = tid >> 4, j = tid & 15;
            if (t > j) {
                float e = expf(s_G[t] - s_G[j]);
                s_KK[t][j] *= e;
                s_QK[t][j] *= e;
            } else if (t == j) {
                s_KK[t][j] = 0.0f;
            } else {
                s_KK[t][j] = 0.0f;
                s_QK[t][j] = 0.0f;
            }
        }
        // Transpose s_K[16][128] -> u_qkt.Kt[128][24] (2048 elements / 256 threads = 8 elements/thread)
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int idx = tid + p * 256;
            int t = idx >> 7, d = idx & 127;
            u_qkt.Kt[d][t] = s_K[t][d];
        }
        __syncthreads();

        // 4. Full 32-lane warp solves all 32 columns of 16-step WY recurrence in-place (V -> U -> Us)!
        if (tid < 32) {
            int col_loc = tid;
            float u[16];
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                float kv = s_expG[t] * s_SK[col_loc][t];
                for (int j = 0; j < t; ++j) kv += s_KK[t][j] * u[j];
                float ut = s_beta[t] * (s_U[col_loc][t] - kv);
                u[t] = ut;
                s_U[col_loc][t] = ut;
                s_Us[col_loc][t] = (_Float16)(ut * s_expGend[t]);
            }
        }
        __syncthreads();

        // 5a. ALL 256 threads compute O[t, col_loc] in parallel (512 entries -> 2/thread, 100% coalesced write!)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 256;
            int t = idx >> 5, c = idx & 31;
            if (t < cn) {
                float o = s_expG[t] * s_SQ[c][t];
                for (int j = 0; j <= t; ++j) o += s_QK[t][j] * s_U[c][j];
                out[(uint64_t)(c0 + t) * 4096ULL + h_v * 128 + col0 + c] = o * 0.08838834764831845f;
            }
        }

        // 5b. ALL 8 warps update register-resident s0, s1 in parallel via 2 ds_read_b128 WMMAs/warp!
        {
            f16x16 af  = load_f16x16_lds(&s_Us[c_base + l16][0]);
            f16x16 bf0 = load_f16x16_lds(&u_qkt.Kt[d0][0]);
            f16x16 bf1 = load_f16x16_lds(&u_qkt.Kt[d1][0]);
            f32x8 u0 = {0,0,0,0,0,0,0,0}, u1 = {0,0,0,0,0,0,0,0};
            u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, u0);
            u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, u1);
            float eGend = s_expG[15];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int c = c_base + i * 2 + half;
                s0[i] = eGend * s0[i] + u0[i];
                s1[i] = eGend * s1[i] + u1[i];
                s_Sf16[c][d0] = (_Float16)s0[i];
                s_Sf16[c][d1] = (_Float16)s1[i];
            }
        }
        __syncthreads();
    }

    // Write final register-resident FP32 state back to DRAM ONCE!
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = c_base + i * 2 + half;
        st_base[c * 128 + d0] = s0[i];
        st_base[c * 128 + d1] = s1[i];
    }
}

extern "C" __global__ void gdn_norm_gate_f16_p(const float* __restrict__ in_out,
                                               const float* __restrict__ w_norm,
                                               const float* __restrict__ qkvz,
                                               _Float16* __restrict__ out_f16,
                                               int B, float eps) {
    int t = blockIdx_y, h = blockIdx_x;
    if (t >= B) return;
    int lane = threadIdx_x & 31;
    const float* xh = in_out + (uint64_t)t * 4096 + h * 128;
    const float* zh = qkvz   + (uint64_t)t * 12288 + 8192 + h * 128;
    _Float16* oh    = out_f16 + (uint64_t)t * 4096 + h * 128;
    float x0 = xh[lane], x1 = xh[lane+32], x2 = xh[lane+64], x3 = xh[lane+96];
    float inv = rsqrtf(bcast0_f32(warp_reduce_sum(x0*x0 + x1*x1 + x2*x2 + x3*x3)) * (1.0f/128.0f) + eps);
    oh[lane]    = (_Float16)((x0 * inv * w_norm[lane])    * sigmoidf(zh[lane]));
    oh[lane+32] = (_Float16)((x1 * inv * w_norm[lane+32]) * sigmoidf(zh[lane+32]));
    oh[lane+64] = (_Float16)((x2 * inv * w_norm[lane+64]) * sigmoidf(zh[lane+64]));
    oh[lane+96] = (_Float16)((x3 * inv * w_norm[lane+96]) * sigmoidf(zh[lane+96]));
}

extern "C" __global__ void attn_q_nr_p(const float* __restrict__ q_full, const float* __restrict__ q_norm_w,
                                       float* __restrict__ q_out, float* __restrict__ gate_out,
                                       int pos0, int B, float rope_base, float eps) {
    int t = blockIdx_y, h = blockIdx_x;
    if (t >= B) return;
    int lane = threadIdx_x & 31, pos = pos0 + t;
    const float* src_q = q_full + (uint64_t)t * 8192 + h * 512;
    const float* src_g = src_q + 256;
    float* dq = q_out + (uint64_t)t * 4096 + h * 256;
    float* dg = gate_out + (uint64_t)t * 4096 + h * 256;
    float sq = 0.0f;
    #pragma unroll
    for (int i = lane; i < 256; i += 32) { float v = src_q[i]; sq += v * v; dg[i] = src_g[i]; }
    float inv = rsqrtf(bcast0_f32(warp_reduce_sum(sq)) * (1.0f/256.0f) + eps);
    float x0 = src_q[lane]*inv*q_norm_w[lane], x1 = src_q[lane+32]*inv*q_norm_w[lane+32];
    float theta = (float)pos * __ocml_pow_f32(rope_base, -2.0f * (float)lane / 64.0f);
    float ct = cosf(theta), st = sinf(theta);
    dq[lane] = x0*ct - x1*st; dq[lane+32] = x0*st + x1*ct;
    #pragma unroll
    for (int i = 64 + lane; i < 256; i += 32) dq[i] = src_q[i] * inv * q_norm_w[i];
}

__device__ __forceinline__ void store_q8_group32_p(float v, int8_t* q_dst, uint16_t* sc_dst, int lane) {
    float am = (v < 0.0f) ? -v : v;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(((lane ^ d) << 2), __builtin_bit_cast(int, am)));
        if (o > am) am = o;
    }
    float d = am * (1.0f / 127.0f);
    float id = (am > 0.0f) ? (127.0f / am) : 0.0f;
    float s = v * id;
    int qi = (int)(s + ((s >= 0.0f) ? 0.5f : -0.5f));
    if (qi > 127) qi = 127; else if (qi < -127) qi = -127;
    q_dst[lane] = (int8_t)qi;
    if (lane == 0) *sc_dst = f32_to_f16(d);
}

extern "C" __global__ void attn_kv_store_p(const float* __restrict__ k_in, const float* __restrict__ v_in,
                                           const float* __restrict__ k_norm_w,
                                           uint16_t* __restrict__ k_cache, uint16_t* __restrict__ v_cache,
                                           int pos0, int B, float rope_base, float eps, int kv_q8) {
    int t = blockIdx_y, h = blockIdx_x;
    if (t >= B) return;
    int lane = threadIdx_x & 31, pos = pos0 + t;
    const float* sk = k_in + (uint64_t)t * 512 + h * 256;
    const float* sv = v_in + (uint64_t)t * 512 + h * 256;
    float sq = 0.0f;
    #pragma unroll
    for (int i = lane; i < 256; i += 32) { float v = sk[i]; sq += v * v; }
    float inv = rsqrtf(bcast0_f32(warp_reduce_sum(sq)) * (1.0f/256.0f) + eps);
    float x0 = sk[lane]*inv*k_norm_w[lane], x1 = sk[lane+32]*inv*k_norm_w[lane+32];
    float theta = (float)pos * __ocml_pow_f32(rope_base, -2.0f * (float)lane / 64.0f);
    float ct = cosf(theta), st = sinf(theta);
    float k0 = x0*ct - x1*st, k1 = x0*st + x1*ct;
    if (!kv_q8) {
        uint16_t* dk = k_cache + ((uint64_t)pos * 2ULL + h) * 256ULL;
        uint16_t* dv = v_cache + ((uint64_t)pos * 2ULL + h) * 256ULL;
        #pragma unroll
        for (int i = lane; i < 256; i += 32) dv[i] = f32_to_f16(sv[i]);
        dk[lane] = f32_to_f16(k0); dk[lane+32] = f32_to_f16(k1);
        #pragma unroll
        for (int i = 64 + lane; i < 256; i += 32) dk[i] = f32_to_f16(sk[i] * inv * k_norm_w[i]);
    } else {
        uint8_t* dk = (uint8_t*)k_cache + ((uint64_t)pos * 2ULL + h) * 272ULL;
        uint8_t* dv = (uint8_t*)v_cache + ((uint64_t)pos * 2ULL + h) * 272ULL;
        store_q8_group32_p(k0, (int8_t*)(dk + 0),  (uint16_t*)(dk + 256) + 0, lane);
        store_q8_group32_p(k1, (int8_t*)(dk + 32), (uint16_t*)(dk + 256) + 1, lane);
        #pragma unroll
        for (int g = 2; g < 8; ++g) {
            store_q8_group32_p(sk[g * 32 + lane] * inv * k_norm_w[g * 32 + lane],
                               (int8_t*)(dk + g * 32), (uint16_t*)(dk + 256) + g, lane);
        }
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            store_q8_group32_p(sv[g * 32 + lane], (int8_t*)(dv + g * 32), (uint16_t*)(dv + 256) + g, lane);
        }
    }
}

// Parallel Indexer K Raw Store: Grid = (B, 1, 1), Block = 32
extern "C" __global__ void idx_k_store_raw_p(const float* __restrict__ k_raw_in,
                                             uint16_t* __restrict__ idx_k_raw,
                                             int pos0, int B) {
    int t = blockIdx_x;
    if (t >= B) return;
    int lane = threadIdx_x & 31;
    const float* kin = k_raw_in + (uint64_t)t * 128ULL;
    uint16_t* raw_dst = idx_k_raw + (uint64_t)(pos0 + t) * 128ULL;
    #pragma unroll
    for (int i = lane; i < 128; i += 32) raw_dst[i] = f32_to_f16(kin[i]);
}

// Parallel Indexer K Pool Builder: Grid = (n_new_pools, 1, 1), Block = 32
extern "C" __global__ void idx_k_build_pools_p(const uint16_t* __restrict__ idx_k_raw,
                                               const float* __restrict__ k_norm_w,
                                               uint16_t* __restrict__ idx_k_pool,
                                               int first_pool, int n_pools, float rope_base, float eps) {
    int pi = blockIdx_x;
    if (pi >= n_pools) return;
    int lane = threadIdx_x & 31;
    int pool_id = first_pool + pi;
    int p0 = pool_id << 2;
    float mean_v[4], sq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int i = lane + r * 32;
        float m = 0.25f * (f16_to_f32(idx_k_raw[(uint64_t)(p0+0)*128ULL + i])
                         + f16_to_f32(idx_k_raw[(uint64_t)(p0+1)*128ULL + i])
                         + f16_to_f32(idx_k_raw[(uint64_t)(p0+2)*128ULL + i])
                         + f16_to_f32(idx_k_raw[(uint64_t)(p0+3)*128ULL + i]));
        mean_v[r] = m; sq += m * m;
    }
    float inv = rsqrtf(bcast0_f32(warp_reduce_sum(sq)) * (1.0f/128.0f) + eps);
    uint16_t* dst = idx_k_pool + (uint64_t)pool_id * 128ULL;
    float x0 = mean_v[0]*inv*k_norm_w[lane], x1 = mean_v[1]*inv*k_norm_w[lane+32];
    float theta = (float)p0 * __ocml_pow_f32(rope_base, -2.0f * (float)lane / 64.0f);
    float ct = cosf(theta), st = sinf(theta);
    dst[lane] = f32_to_f16(x0*ct - x1*st); dst[lane+32] = f32_to_f16(x0*st + x1*ct);
    dst[lane+64] = f32_to_f16(mean_v[2]*inv*k_norm_w[lane+64]);
    dst[lane+96] = f32_to_f16(mean_v[3]*inv*k_norm_w[lane+96]);
}

extern "C" __global__ void idx_q_nr_p(float* __restrict__ q_idx, const float* __restrict__ q_norm_w,
                                      int pos0, int B, float rope_base, float eps) {
    int t = blockIdx_y, h = blockIdx_x;
    if (t >= B) return;
    int lane = threadIdx_x & 31, pos = pos0 + t;
    float* qh = q_idx + (uint64_t)t * 512 + h * 128;
    float v0 = qh[lane], v1 = qh[lane+32], v2 = qh[lane+64], v3 = qh[lane+96];
    float inv = rsqrtf(bcast0_f32(warp_reduce_sum(v0*v0+v1*v1+v2*v2+v3*v3)) * (1.0f/128.0f) + eps);
    float x0 = v0*inv*q_norm_w[lane], x1 = v1*inv*q_norm_w[lane+32];
    float theta = (float)pos * __ocml_pow_f32(rope_base, -2.0f * (float)lane / 64.0f);
    float ct = cosf(theta), st = sinf(theta);
    qh[lane] = x0*ct - x1*st; qh[lane+32] = x0*st + x1*ct;
    qh[lane+64] = v2*inv*q_norm_w[lane+64]; qh[lane+96] = v3*inv*q_norm_w[lane+96];
}

// 16x-Bandwidth-Reduced WMMA Indexer Pool Scorer (16 query tokens x 32 pools per WG!)
// Grid = ((np_max + 31)/32, (B + 15)/16, 1), Block = 128 (4 warps = 4 indexer heads!)
extern "C" __global__ void idx_score_pools_p(const float* __restrict__ q_idx,
                                             const uint16_t* __restrict__ idx_k_pool,
                                             float* __restrict__ scores,
                                             int pos0, int B, int score_stride) {
    int p0 = blockIdx_x * 32;
    int t0 = blockIdx_y * 16;
    if (t0 >= B) return;
    int t_end = (t0 + 16 < B) ? (t0 + 16) : B;
    int np_max = (pos0 + t_end) >> 2;
    if (np_max <= 512 || p0 >= np_max) return;

    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int half = lane >> 4, l16 = lane & 15;

    __shared__ _Float16 s_Q[4][16][136]; // 17,408 B
    __shared__ _Float16 s_K[32][136];    //  8,704 B
    __shared__ float    s_H0[16][32];    //  2,048 B
    __shared__ float    s_H1[16][32];    //  2,048 B
    // Total LDS = 30,208 B (< 32 KiB -> 2 WGs/CU!)

    // Load Q[4][16][128] (8,192 floats / 128 threads = 64 floats/thread, coalesced!)
    for (int idx = tid; idx < 8192; idx += 128) {
        int tr = idx >> 9;          // 0..15 (token within tile)
        int rem = idx & 511;
        int h = rem >> 7;           // 0..3 (indexer head)
        int d = rem & 127;          // 0..127
        int gt = t0 + tr;
        s_Q[h][tr][d] = (gt < B) ? (_Float16)q_idx[(uint64_t)gt * 512ULL + (uint64_t)rem] : (_Float16)0;
    }
    // Load K[32][128] via 128-bit uint4_t loads (512 loads / 128 threads = 4/thread!)
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int idx = tid + p * 128;
        int kr = idx >> 4;          // 0..31 (pool within tile)
        int kc = (idx & 15) << 3;   // 0, 8, ..., 120
        int gp = p0 + kr;
        if (gp < np_max) store_u4_lds(&s_K[kr][kc], *(const uint4_t*)(idx_k_pool + (uint64_t)gp * 128ULL + kc));
        else zero_u4_lds(&s_K[kr][kc]);
    }
    __syncthreads();

    // Each warp wid (0..3) computes head h = wid: Q[h][16][128] @ K[32][128]^T via 16 ds_read_b128 WMMAs!
    f32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
    #pragma unroll
    for (int d = 0; d < 128; d += 16) {
        f16x16 af = load_f16x16_lds(&s_Q[wid][l16][d]);
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&s_K[     l16][d]), c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&s_K[16 + l16][d]), c1);
    }
    // Apply ReLU per head & reduce across the 4 warps in 2 barriers (ZERO atomics!)
    if (wid == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = i * 2 + half;
            s_H0[r][     l16] = (c0[i] > 0.0f) ? c0[i] : 0.0f;
            s_H0[r][16 + l16] = (c1[i] > 0.0f) ? c1[i] : 0.0f;
        }
    } else if (wid == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = i * 2 + half;
            s_H1[r][     l16] = (c0[i] > 0.0f) ? c0[i] : 0.0f;
            s_H1[r][16 + l16] = (c1[i] > 0.0f) ? c1[i] : 0.0f;
        }
    }
    __syncthreads();
    if (wid == 2) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = i * 2 + half;
            s_H0[r][     l16] += (c0[i] > 0.0f) ? c0[i] : 0.0f;
            s_H0[r][16 + l16] += (c1[i] > 0.0f) ? c1[i] : 0.0f;
        }
    } else if (wid == 3) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = i * 2 + half;
            s_H1[r][     l16] += (c0[i] > 0.0f) ? c0[i] : 0.0f;
            s_H1[r][16 + l16] += (c1[i] > 0.0f) ? c1[i] : 0.0f;
        }
    }
    __syncthreads();

    // Coalesced write of 16x32 = 512 scores (4 per thread!)
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = tid + k * 128;
        int r = idx >> 5, c = idx & 31;
        int gt = t0 + r, gp = p0 + c;
        if (gt < B) {
            int np = (pos0 + gt + 1) >> 2;
            if (np > 512 && gp < np) {
                scores[(uint64_t)gt * (uint64_t)score_stride + gp] = (s_H0[r][c] + s_H1[r][c]) * 0.08838834764831845f;
            }
        }
    }
}

extern "C" __global__ void idx_select_top512_p(const float* __restrict__ scores,
                                               int* __restrict__ top_pools,
                                               int pos0, int B, int score_stride) {
    int t = blockIdx_x;
    if (t >= B) return;
    int n_pool = (pos0 + t + 1) >> 2;
    if (n_pool <= 512) return;
    const float* st = scores + (uint64_t)t * (uint64_t)score_stride;
    int* out = top_pools + (uint64_t)t * 512ULL;

    __shared__ uint32_t s_hist[4096];
    __shared__ int s_out[512];
    __shared__ uint32_t s_chunk[8], s_tb, s_oc, s_tc;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;

    for (int i = tid; i < 4096; i += 256) s_hist[i] = 0u;
    if (tid == 0) { s_oc = 0u; s_tc = 0u; }
    __syncthreads();
    for (int i = tid; i < n_pool; i += 256) {
        uint32_t bits = __builtin_bit_cast(uint32_t, st[i]);
        if (bits > 0u) __atomic_fetch_add(&s_hist[bits >> 19], 1u, __ATOMIC_RELAXED);
    }
    __syncthreads();
    uint32_t cs = 0u;
    for (int b = wid * 512 + lane; b < (wid + 1) * 512; b += 32) cs += s_hist[b];
    cs = (uint32_t)warp_reduce_sum((float)cs);
    if (lane == 0) s_chunk[wid] = cs;
    __syncthreads();
    if (tid == 0) {
        uint32_t rem = 512u, tb = 0u;
        for (int ch = 7; ch >= 0; --ch) {
            if (rem <= s_chunk[ch]) {
                for (int b = (ch + 1) * 512 - 1; b >= ch * 512; --b) {
                    uint32_t c = s_hist[b];
                    if (rem <= c) { tb = (uint32_t)b; break; }
                    rem -= c;
                }
                break;
            }
            rem -= s_chunk[ch];
        }
        s_tb = tb;
    }
    __syncthreads();
    uint32_t tb = s_tb;
    uint32_t* s_tie_bits = s_hist;
    uint32_t* s_tie_idx  = s_hist + 2048;
    for (int i = tid; i < n_pool; i += 256) {
        uint32_t bits = __builtin_bit_cast(uint32_t, st[i]);
        uint32_t bkt = bits >> 19;
        if (bkt > tb) {
            uint32_t slot = __atomic_fetch_add(&s_oc, 1u, __ATOMIC_RELAXED);
            if (slot < 512u) s_out[slot] = i;
        } else if (bkt == tb && bits > 0u) {
            uint32_t ts = __atomic_fetch_add(&s_tc, 1u, __ATOMIC_RELAXED);
            if (ts < 2048u) { s_tie_bits[ts] = bits; s_tie_idx[ts] = (uint32_t)i; }
        }
    }
    __syncthreads();
    uint32_t oc = s_oc; if (oc > 512u) oc = 512u;
    uint32_t tc = s_tc; if (tc > 2048u) tc = 2048u;
    if (oc < 512u) {
        uint32_t need = 512u - oc;
        if (tc > 0u) {
            if (tc <= need) {
                for (uint32_t k = tid; k < tc; k += 256) s_out[oc + k] = (int)s_tie_idx[k];
                oc += tc;
            } else if (tid == 0) {
                for (uint32_t k = 0; k < need; ++k) {
                    uint32_t bj = 0, bb = 0, bi = 0;
                    for (uint32_t j = 0; j < tc; ++j) {
                        if (s_tie_bits[j] > bb || (s_tie_bits[j] == bb && s_tie_idx[j] > bi)) { bb = s_tie_bits[j]; bi = s_tie_idx[j]; bj = j; }
                    }
                    s_out[oc++] = (int)bi; s_tie_bits[bj] = 0u; s_tie_idx[bj] = 0u;
                }
            }
            if (tc > need) oc = 512u;
        }
        if (oc < 512u && tid == 0) {
            for (int i = n_pool - 1; i >= 0 && oc < 512u; --i) {
                if (__builtin_bit_cast(uint32_t, st[i]) == 0u) s_out[oc++] = i;
            }
        }
    }
    __syncthreads();
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int low = tid & (j - 1);
            int idx1 = ((tid - low) << 1) + low, idx2 = idx1 + j;
            int a = s_out[idx1], b = s_out[idx2];
            if ((a > b) == ((idx1 & k) == 0)) { s_out[idx1] = b; s_out[idx2] = a; }
            __syncthreads();
        }
    }
    out[tid] = s_out[tid];
    out[tid + 256] = s_out[tid + 256];
}

// ============================================================================
// WMMA FlashAttention v8: EXACT Br=4 Merged-Union Sparse & Dense GQA!
// - Uses v_wmma_f32_16x16x16_f16 for BOTH QK^T AND P@V!
// - ALWAYS Br=4 (4 adjacent query tokens x 8 Q-heads = 32 Q rows = 2x16 WMMA M-tiles!)
// - Dense quad: streams sequential KV tiles [0..max_seq)
// - Sparse quad: streaming exact 4-pointer union-merge of sorted top_pools[t0..t0+3]
//   with per-KV 4-bit bitmask (s_kv_mask[32]) -> ~2.2x-2.8x fewer KV DRAM reads & 100% EXACT!
// - Disjoint union LDS layout (s_Q[32][264] + union{K+S, P+Vt}) = 30.3 KiB (<32 KiB -> 2 WGs/CU!)
// Grid = (2 kv_heads, (B+3)/4, 1), Block = 256 (8 warps)
// ============================================================================
extern "C" __global__ void sparse_gqa_prefill_f16_p(const float* __restrict__ q_all,
                                                    const float* __restrict__ gate_all,
                                                    const uint16_t* __restrict__ k_cache,
                                                    const uint16_t* __restrict__ v_cache,
                                                    const int* __restrict__ top_pools,
                                                    _Float16* __restrict__ out_f16,
                                                    int pos0, int B, int /*unused*/) {
    const int hk = blockIdx_x;
    const int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    const int half = lane >> 4, l16 = lane & 15;

    const int t0 = blockIdx_y * 4;
    if (t0 >= B) return;
    int nt = B - t0;
    if (nt > 4) nt = 4;
    const int active_rows = nt * 8;

    __shared__ _Float16 s_Q[32][264];    // 16,896 B
    __shared__ union {
        struct {
            _Float16 K[32][136];         //  8,704 B (offset 0..8704)
            float    S[32][32];          //  4,096 B (offset 8704..12800)
        } qk;
        struct {
            _Float16 P[32][40];          //  2,560 B (offset 0..2560 - disjoint from qk.S!)
            _Float16 Vt[128][40];        // 10,240 B (offset 2560..12800 - disjoint from pv.P!)
        } pv;
    } u_kv;                              // 12,800 B
    __shared__ float    s_m[32], s_l[32], s_alpha[32]; // 384 B
    __shared__ int      s_kv_pos[32];                  // 128 B
    __shared__ uint8_t  s_kv_mask[32];                 //  32 B
    __shared__ int      s_st[6];         // [0..3]=i0..i3, [4]=tcur, [5]=n_valid
    // Total LDS = 30,264 B (< 32 KiB -> 2 WGs/CU!)

    // 1. Load Q[32][256] ONCE into s_Q (8,192 floats / 256 threads = 32/thread, coalesced!)
    for (int idx = tid; idx < 8192; idx += 256) {
        int r = idx >> 8, d = idx & 255;
        if (r < active_rows) {
            int gt = t0 + (r >> 3);
            int hq = hk * 8 + (r & 7);
            s_Q[r][d] = (_Float16)q_all[(uint64_t)gt * 4096ULL + (uint64_t)hq * 256ULL + d];
        } else {
            s_Q[r][d] = (_Float16)0;
        }
    }
    if (tid < 32) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; s_alpha[tid] = 0.0f; }

    int seq_len[4], sp[4], np[4], tail[4];
    const int* tp[4];
    bool quad_dense = true;
    int max_seq = 0;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q < nt) {
            seq_len[q] = pos0 + t0 + q + 1;
            sp[q] = ((seq_len[q] >> 2) > 512) ? 1 : 0;
            if (sp[q]) quad_dense = false;
            np[q] = sp[q] ? 512 : (seq_len[q] >> 2);
            tail[q] = seq_len[q] & ~3;
            tp[q] = top_pools + (uint64_t)(t0 + q) * 512ULL;
            max_seq = seq_len[q];
        } else {
            seq_len[q] = 0; sp[q] = 0; np[q] = 0; tail[q] = 0; tp[q] = top_pools;
        }
    }

    if (tid == 0) {
        s_st[0] = 0; s_st[1] = 0; s_st[2] = 0; s_st[3] = 0;
        s_st[4] = tail[0];
        s_st[5] = 0;
    }
    __syncthreads();

    // Register-resident output accumulators:
    // o0: rows 0..15,  D[wid*16 .. +15]   | o1: rows 16..31, D[wid*16 .. +15]
    // o2: rows 0..15,  D[128+wid*16 ..]   | o3: rows 16..31, D[128+wid*16 ..]
    f32x8 o0 = {0,0,0,0,0,0,0,0}, o1 = {0,0,0,0,0,0,0,0};
    f32x8 o2 = {0,0,0,0,0,0,0,0}, o3 = {0,0,0,0,0,0,0,0};

    const int q_m_tile = wid >> 2;         // 0 = Q rows 0..15, 1 = Q rows 16..31
    const int q_n_tile = (wid >> 1) & 1;   // 0 = KV 0..15, 1 = KV 16..31
    const int q_d_sub  = (wid & 1) * 64;   // 0 or 64 within each 128-dim half

    int kv0_dense = 0;
    while (true) {
        int n_valid = 0;
        if (quad_dense) {
            if (kv0_dense >= max_seq) break;
            n_valid = max_seq - kv0_dense;
            if (n_valid > 32) n_valid = 32;
            if (tid < 32) {
                int idx = kv0_dense + tid;
                if (tid < n_valid) {
                    s_kv_pos[tid] = idx;
                    uint8_t mk = 0u;
                    if (idx < seq_len[0]) mk |= 1u;
                    if (idx < seq_len[1]) mk |= 2u;
                    if (idx < seq_len[2]) mk |= 4u;
                    if (idx < seq_len[3]) mk |= 8u;
                    s_kv_mask[tid] = mk;
                } else {
                    s_kv_pos[tid] = -1;
                    s_kv_mask[tid] = 0u;
                }
            }
            kv0_dense += 32;
            __syncthreads();
        } else {
            // Exact streaming 4-pointer union-merge of sorted pool lists + causal tails!
            if (tid == 0) {
                int i0 = s_st[0], i1 = s_st[1], i2 = s_st[2], i3 = s_st[3];
                int tcur = s_st[4], cnt = 0;
                while (cnt <= 28 && (i0 < np[0] || i1 < np[1] || i2 < np[2] || i3 < np[3])) {
                    int p0 = (i0 < np[0]) ? (sp[0] ? tp[0][i0] : i0) : 0x7FFFFFFF;
                    int p1 = (i1 < np[1]) ? (sp[1] ? tp[1][i1] : i1) : 0x7FFFFFFF;
                    int p2 = (i2 < np[2]) ? (sp[2] ? tp[2][i2] : i2) : 0x7FFFFFFF;
                    int p3 = (i3 < np[3]) ? (sp[3] ? tp[3][i3] : i3) : 0x7FFFFFFF;
                    int pm = p0;
                    if (p1 < pm) pm = p1;
                    if (p2 < pm) pm = p2;
                    if (p3 < pm) pm = p3;
                    uint8_t mk = 0u;
                    if (p0 == pm) { mk |= 1u; ++i0; }
                    if (p1 == pm) { mk |= 2u; ++i1; }
                    if (p2 == pm) { mk |= 4u; ++i2; }
                    if (p3 == pm) { mk |= 8u; ++i3; }
                    int base = pm << 2;
                    s_kv_pos[cnt]     = base;     s_kv_mask[cnt]     = mk;
                    s_kv_pos[cnt + 1] = base + 1; s_kv_mask[cnt + 1] = mk;
                    s_kv_pos[cnt + 2] = base + 2; s_kv_mask[cnt + 2] = mk;
                    s_kv_pos[cnt + 3] = base + 3; s_kv_mask[cnt + 3] = mk;
                    cnt += 4;
                }
                if (i0 >= np[0] && i1 >= np[1] && i2 >= np[2] && i3 >= np[3]) {
                    while (cnt < 32 && tcur < max_seq) {
                        uint8_t mk = 0u;
                        if (tcur >= tail[0] && tcur < seq_len[0]) mk |= 1u;
                        if (tcur >= tail[1] && tcur < seq_len[1]) mk |= 2u;
                        if (tcur >= tail[2] && tcur < seq_len[2]) mk |= 4u;
                        if (tcur >= tail[3] && tcur < seq_len[3]) mk |= 8u;
                        if (mk != 0u) {
                            s_kv_pos[cnt] = tcur;
                            s_kv_mask[cnt] = mk;
                            ++cnt;
                        }
                        ++tcur;
                    }
                }
                for (int k = cnt; k < 32; ++k) { s_kv_pos[k] = -1; s_kv_mask[k] = 0u; }
                s_st[0] = i0; s_st[1] = i1; s_st[2] = i2; s_st[3] = i3;
                s_st[4] = tcur; s_st[5] = cnt;
            }
            __syncthreads();
            n_valid = s_st[5];
            if (n_valid == 0) break;
        }

        // 2+3. QK^T in TWO 128-dim K halves (single register accumulator across all 256 dims!)
        {
            f32x8 acc = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                int d_off = kh * 128;
                // Coalesced 128-bit load of K[32][128] into u_kv.qk.K (512 uint4_t / 256 threads = 2/thread!)
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    int idx = tid + p * 256;
                    int kr = idx >> 4;          // 0..31
                    int kc = (idx & 15) << 3;   // 0, 8, ..., 120
                    int kp = s_kv_pos[kr];
                    if (kp >= 0) {
                        store_u4_lds(&u_kv.qk.K[kr][kc], *(const uint4_t*)(k_cache + ((uint64_t)kp * 2ULL + (uint64_t)hk) * 256ULL + d_off + kc));
                    } else {
                        zero_u4_lds(&u_kv.qk.K[kr][kc]);
                    }
                }
                __syncthreads();
                #pragma unroll
                for (int d = 0; d < 64; d += 16) {
                    f16x16 af = load_f16x16_lds(&s_Q[q_m_tile * 16 + l16][d_off + q_d_sub + d]);
                    f16x16 bf = load_f16x16_lds(&u_kv.qk.K[q_n_tile * 16 + l16][q_d_sub + d]);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
                }
                __syncthreads();
            }
            int col = q_n_tile * 16 + l16;
            if (q_d_sub == 0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) u_kv.qk.S[q_m_tile * 16 + i * 2 + half][col] = acc[i];
            }
            __syncthreads();
            if (q_d_sub == 64) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) u_kv.qk.S[q_m_tile * 16 + i * 2 + half][col] += acc[i];
            }
        }
        __syncthreads();

        // 4. Exact Online Softmax: ALL 8 warps handle 4 rows each (reads qk.S, writes disjoint pv.P!)
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            int r = wid * 4 + rr;
            if (r < active_rows) {
                uint8_t rbit = (uint8_t)(1u << (r >> 3));
                bool valid = (lane < n_valid) && ((s_kv_mask[lane] & rbit) != 0u);
                float sc = valid ? (u_kv.qk.S[r][lane] * 0.0625f) : -1e30f;
                float rm = sc;
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    int src = ((lane + d < 32) ? (lane + d) : lane) << 2;
                    float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, rm)));
                    if (o > rm) rm = o;
                }
                rm = bcast0_f32(rm);
                float m_old = s_m[r];
                float m_new = (rm > m_old) ? rm : m_old;
                float alpha = (m_old > -1e29f && m_new > -1e29f) ? expf(m_old - m_new) : 0.0f;
                float pv = (valid && m_new > -1e29f) ? expf(sc - m_new) : 0.0f;
                float rsum = bcast0_f32(warp_reduce_sum(pv));
                u_kv.pv.P[r][lane] = (_Float16)pv;
                if (lane == 0) {
                    s_alpha[r] = alpha;
                    s_m[r] = m_new;
                    s_l[r] = s_l[r] * alpha + rsum;
                }
            } else {
                u_kv.pv.P[r][lane] = (_Float16)0;
                if (lane == 0) s_alpha[r] = 1.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float al0 = s_alpha[i * 2 + half];
            float al1 = s_alpha[16 + i * 2 + half];
            o0[i] *= al0; o2[i] *= al0;
            o1[i] *= al1; o3[i] *= al1;
        }

        // 5. PV via ALL 8 warps in TWO 128-dim halves (reuses v0, v1 across BOTH Q-row halves!)
        #pragma unroll
        for (int vh = 0; vh < 2; ++vh) {
            int d_base = vh * 128;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int idx = tid + p * 256;
                int vr = idx >> 4;
                int vc = (idx & 15) << 3;
                int kp = s_kv_pos[vr];
                if (kp >= 0) {
                    f16x8 v8 = *(const f16x8*)(v_cache + ((uint64_t)kp * 2ULL + (uint64_t)hk) * 256ULL + d_base + vc);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) u_kv.pv.Vt[vc + j][vr] = v8[j];
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) u_kv.pv.Vt[vc + j][vr] = (_Float16)0;
                }
            }
            __syncthreads();
            f16x16 v0 = load_f16x16_lds(&u_kv.pv.Vt[wid * 16 + l16][0]);
            f16x16 v1 = load_f16x16_lds(&u_kv.pv.Vt[wid * 16 + l16][16]);
            f16x16 p0_lo = load_f16x16_lds(&u_kv.pv.P[l16][0]);
            f16x16 p1_lo = load_f16x16_lds(&u_kv.pv.P[l16][16]);
            f16x16 p0_hi = load_f16x16_lds(&u_kv.pv.P[16 + l16][0]);
            f16x16 p1_hi = load_f16x16_lds(&u_kv.pv.P[16 + l16][16]);
            if (vh == 0) {
                o0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_lo, v0, o0);
                o0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_lo, v1, o0);
                o1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_hi, v0, o1);
                o1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_hi, v1, o1);
            } else {
                o2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_lo, v0, o2);
                o2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_lo, v1, o2);
                o3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_hi, v0, o3);
                o3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_hi, v1, o3);
            }
            __syncthreads();
        }
    }

    // 6. Normalize + Sigmoid Gate + 100% Coalesced FP16 Output Write!
    int d0 = wid * 16 + l16;
    int d1 = 128 + d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r0 = i * 2 + half;
        if (r0 < active_rows) {
            int gt = t0 + (r0 >> 3);
            int hq = hk * 8 + (r0 & 7);
            float inv_l = (s_l[r0] > 0.0f) ? (1.0f / s_l[r0]) : 0.0f;
            uint64_t o_base = (uint64_t)gt * 4096ULL + (uint64_t)hq * 256ULL;
            out_f16[o_base + d0] = (_Float16)(o0[i] * inv_l * sigmoidf(gate_all[o_base + d0]));
            out_f16[o_base + d1] = (_Float16)(o2[i] * inv_l * sigmoidf(gate_all[o_base + d1]));
        }
        int r1 = 16 + r0;
        if (r1 < active_rows) {
            int gt = t0 + (r1 >> 3);
            int hq = hk * 8 + (r1 & 7);
            float inv_l = (s_l[r1] > 0.0f) ? (1.0f / s_l[r1]) : 0.0f;
            uint64_t o_base = (uint64_t)gt * 4096ULL + (uint64_t)hq * 256ULL;
            out_f16[o_base + d0] = (_Float16)(o1[i] * inv_l * sigmoidf(gate_all[o_base + d0]));
            out_f16[o_base + d1] = (_Float16)(o3[i] * inv_l * sigmoidf(gate_all[o_base + d1]));
        }
    }
}

// Dedicated low-VGPR Br=4 Merged-Union Sparse & Dense WMMA FlashAttention for Q8_0 KV (272B/head)!
// Zero branch overhead on FP16 kernel, 1.88x less KV DRAM bandwidth at 25K-262K!
extern "C" __global__ void sparse_gqa_prefill_q8_p(const float* __restrict__ q_all,
                                                   const float* __restrict__ gate_all,
                                                   const uint16_t* __restrict__ k_cache,
                                                   const uint16_t* __restrict__ v_cache,
                                                   const int* __restrict__ top_pools,
                                                   _Float16* __restrict__ out_f16,
                                                   int pos0, int B, int /*unused*/) {
    const int hk = blockIdx_x;
    const int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    const int half = lane >> 4, l16 = lane & 15;

    const int t0 = blockIdx_y * 4;
    if (t0 >= B) return;
    int nt = B - t0;
    if (nt > 4) nt = 4;
    const int active_rows = nt * 8;

    __shared__ _Float16 s_Q[32][264];
    __shared__ union {
        struct {
            _Float16 K[32][136];
            float    S[32][32];
        } qk;
        struct {
            _Float16 P[32][40];
            _Float16 Vt[128][40];
        } pv;
    } u_kv;
    __shared__ float    s_m[32], s_l[32], s_alpha[32];
    __shared__ int      s_kv_pos[32];
    __shared__ uint8_t  s_kv_mask[32];
    __shared__ int      s_st[6];

    for (int idx = tid; idx < 8192; idx += 256) {
        int r = idx >> 8, d = idx & 255;
        if (r < active_rows) {
            int gt = t0 + (r >> 3);
            int hq = hk * 8 + (r & 7);
            s_Q[r][d] = (_Float16)q_all[(uint64_t)gt * 4096ULL + (uint64_t)hq * 256ULL + d];
        } else {
            s_Q[r][d] = (_Float16)0;
        }
    }
    if (tid < 32) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; s_alpha[tid] = 0.0f; }

    int seq_len[4], sp[4], np[4], tail[4];
    const int* tp[4];
    bool quad_dense = true;
    int max_seq = 0;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q < nt) {
            seq_len[q] = pos0 + t0 + q + 1;
            sp[q] = ((seq_len[q] >> 2) > 512) ? 1 : 0;
            if (sp[q]) quad_dense = false;
            np[q] = sp[q] ? 512 : (seq_len[q] >> 2);
            tail[q] = seq_len[q] & ~3;
            tp[q] = top_pools + (uint64_t)(t0 + q) * 512ULL;
            max_seq = seq_len[q];
        } else {
            seq_len[q] = 0; sp[q] = 0; np[q] = 0; tail[q] = 0; tp[q] = top_pools;
        }
    }

    if (tid == 0) {
        s_st[0] = 0; s_st[1] = 0; s_st[2] = 0; s_st[3] = 0;
        s_st[4] = tail[0]; s_st[5] = 0;
    }
    __syncthreads();

    f32x8 o0 = {0,0,0,0,0,0,0,0}, o1 = {0,0,0,0,0,0,0,0};
    f32x8 o2 = {0,0,0,0,0,0,0,0}, o3 = {0,0,0,0,0,0,0,0};
    const int q_m_tile = wid >> 2, q_n_tile = (wid >> 1) & 1, q_d_sub = (wid & 1) * 64;

    int kv0_dense = 0;
    while (true) {
        int n_valid = 0;
        if (quad_dense) {
            if (kv0_dense >= max_seq) break;
            n_valid = max_seq - kv0_dense;
            if (n_valid > 32) n_valid = 32;
            if (tid < 32) {
                int idx = kv0_dense + tid;
                if (tid < n_valid) {
                    s_kv_pos[tid] = idx;
                    uint8_t mk = 0u;
                    if (idx < seq_len[0]) mk |= 1u;
                    if (idx < seq_len[1]) mk |= 2u;
                    if (idx < seq_len[2]) mk |= 4u;
                    if (idx < seq_len[3]) mk |= 8u;
                    s_kv_mask[tid] = mk;
                } else { s_kv_pos[tid] = -1; s_kv_mask[tid] = 0u; }
            }
            kv0_dense += 32;
            __syncthreads();
        } else {
            if (tid == 0) {
                int i0 = s_st[0], i1 = s_st[1], i2 = s_st[2], i3 = s_st[3], tcur = s_st[4], cnt = 0;
                while (cnt <= 28 && (i0 < np[0] || i1 < np[1] || i2 < np[2] || i3 < np[3])) {
                    int p0 = (i0 < np[0]) ? (sp[0] ? tp[0][i0] : i0) : 0x7FFFFFFF;
                    int p1 = (i1 < np[1]) ? (sp[1] ? tp[1][i1] : i1) : 0x7FFFFFFF;
                    int p2 = (i2 < np[2]) ? (sp[2] ? tp[2][i2] : i2) : 0x7FFFFFFF;
                    int p3 = (i3 < np[3]) ? (sp[3] ? tp[3][i3] : i3) : 0x7FFFFFFF;
                    int pm = p0; if (p1 < pm) pm = p1; if (p2 < pm) pm = p2; if (p3 < pm) pm = p3;
                    uint8_t mk = 0u;
                    if (p0 == pm) { mk |= 1u; ++i0; }
                    if (p1 == pm) { mk |= 2u; ++i1; }
                    if (p2 == pm) { mk |= 4u; ++i2; }
                    if (p3 == pm) { mk |= 8u; ++i3; }
                    int base = pm << 2;
                    s_kv_pos[cnt] = base; s_kv_mask[cnt] = mk;
                    s_kv_pos[cnt+1] = base+1; s_kv_mask[cnt+1] = mk;
                    s_kv_pos[cnt+2] = base+2; s_kv_mask[cnt+2] = mk;
                    s_kv_pos[cnt+3] = base+3; s_kv_mask[cnt+3] = mk;
                    cnt += 4;
                }
                if (i0 >= np[0] && i1 >= np[1] && i2 >= np[2] && i3 >= np[3]) {
                    while (cnt < 32 && tcur < max_seq) {
                        uint8_t mk = 0u;
                        if (tcur >= tail[0] && tcur < seq_len[0]) mk |= 1u;
                        if (tcur >= tail[1] && tcur < seq_len[1]) mk |= 2u;
                        if (tcur >= tail[2] && tcur < seq_len[2]) mk |= 4u;
                        if (tcur >= tail[3] && tcur < seq_len[3]) mk |= 8u;
                        if (mk != 0u) { s_kv_pos[cnt] = tcur; s_kv_mask[cnt] = mk; ++cnt; }
                        ++tcur;
                    }
                }
                for (int k = cnt; k < 32; ++k) { s_kv_pos[k] = -1; s_kv_mask[k] = 0u; }
                s_st[0] = i0; s_st[1] = i1; s_st[2] = i2; s_st[3] = i3; s_st[4] = tcur; s_st[5] = cnt;
            }
            __syncthreads();
            n_valid = s_st[5];
            if (n_valid == 0) break;
        }

        // QK^T: 4 threads per 32-elem Q8_0 block (loads uint32_t x2 = 8 bytes + 1 FP16 scale!)
        {
            f32x8 acc = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                int d_off = kh * 128;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    int idx = tid + p * 256;
                    int kr = idx >> 4;
                    int kc = (idx & 15) << 3;
                    int kp = s_kv_pos[kr];
                    if (kp >= 0) {
                        const uint8_t* row = (const uint8_t*)k_cache + ((uint64_t)kp * 2ULL + (uint64_t)hk) * 272ULL;
                        float sc = f16_to_f32(*(const uint16_t*)(row + 256 + (((d_off + kc) >> 5) << 1)));
                        uint32_t qlo = *(const uint32_t*)(row + d_off + kc);
                        uint32_t qhi = *(const uint32_t*)(row + d_off + kc + 4);
                        store_f16x4_lds(&u_kv.qk.K[kr][kc],
                            (_Float16)(sc * (float)(int8_t)(qlo & 0xFFu)),
                            (_Float16)(sc * (float)(int8_t)((qlo >> 8) & 0xFFu)),
                            (_Float16)(sc * (float)(int8_t)((qlo >> 16) & 0xFFu)),
                            (_Float16)(sc * (float)(int8_t)((qlo >> 24) & 0xFFu)));
                        store_f16x4_lds(&u_kv.qk.K[kr][kc + 4],
                            (_Float16)(sc * (float)(int8_t)(qhi & 0xFFu)),
                            (_Float16)(sc * (float)(int8_t)((qhi >> 8) & 0xFFu)),
                            (_Float16)(sc * (float)(int8_t)((qhi >> 16) & 0xFFu)),
                            (_Float16)(sc * (float)(int8_t)((qhi >> 24) & 0xFFu)));
                    } else {
                        zero_u4_lds(&u_kv.qk.K[kr][kc]);
                    }
                }
                __syncthreads();
                #pragma unroll
                for (int d = 0; d < 64; d += 16) {
                    f16x16 af = load_f16x16_lds(&s_Q[q_m_tile * 16 + l16][d_off + q_d_sub + d]);
                    f16x16 bf = load_f16x16_lds(&u_kv.qk.K[q_n_tile * 16 + l16][q_d_sub + d]);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
                }
                __syncthreads();
            }
            int col = q_n_tile * 16 + l16;
            if (q_d_sub == 0) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) u_kv.qk.S[q_m_tile * 16 + i * 2 + half][col] = acc[i];
            }
            __syncthreads();
            if (q_d_sub == 64) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) u_kv.qk.S[q_m_tile * 16 + i * 2 + half][col] += acc[i];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            int r = wid * 4 + rr;
            if (r < active_rows) {
                uint8_t rbit = (uint8_t)(1u << (r >> 3));
                bool valid = (lane < n_valid) && ((s_kv_mask[lane] & rbit) != 0u);
                float sc = valid ? (u_kv.qk.S[r][lane] * 0.0625f) : -1e30f;
                float rm = sc;
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    int src = ((lane + d < 32) ? (lane + d) : lane) << 2;
                    float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, rm)));
                    if (o > rm) rm = o;
                }
                rm = bcast0_f32(rm);
                float m_old = s_m[r], m_new = (rm > m_old) ? rm : m_old;
                float alpha = (m_old > -1e29f && m_new > -1e29f) ? expf(m_old - m_new) : 0.0f;
                float pv = (valid && m_new > -1e29f) ? expf(sc - m_new) : 0.0f;
                float rsum = bcast0_f32(warp_reduce_sum(pv));
                u_kv.pv.P[r][lane] = (_Float16)pv;
                if (lane == 0) { s_alpha[r] = alpha; s_m[r] = m_new; s_l[r] = s_l[r] * alpha + rsum; }
            } else {
                u_kv.pv.P[r][lane] = (_Float16)0;
                if (lane == 0) s_alpha[r] = 1.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float al0 = s_alpha[i * 2 + half], al1 = s_alpha[16 + i * 2 + half];
            o0[i] *= al0; o2[i] *= al0; o1[i] *= al1; o3[i] *= al1;
        }

        #pragma unroll
        for (int vh = 0; vh < 2; ++vh) {
            int d_base = vh * 128;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int idx = tid + p * 256;
                int vr = idx >> 4, vc = (idx & 15) << 3, kp = s_kv_pos[vr];
                if (kp >= 0) {
                    const uint8_t* row = (const uint8_t*)v_cache + ((uint64_t)kp * 2ULL + (uint64_t)hk) * 272ULL;
                    float sc = f16_to_f32(*(const uint16_t*)(row + 256 + (((d_base + vc) >> 5) << 1)));
                    uint32_t qlo = *(const uint32_t*)(row + d_base + vc);
                    uint32_t qhi = *(const uint32_t*)(row + d_base + vc + 4);
                    u_kv.pv.Vt[vc + 0][vr] = (_Float16)(sc * (float)(int8_t)(qlo & 0xFFu));
                    u_kv.pv.Vt[vc + 1][vr] = (_Float16)(sc * (float)(int8_t)((qlo >> 8) & 0xFFu));
                    u_kv.pv.Vt[vc + 2][vr] = (_Float16)(sc * (float)(int8_t)((qlo >> 16) & 0xFFu));
                    u_kv.pv.Vt[vc + 3][vr] = (_Float16)(sc * (float)(int8_t)((qlo >> 24) & 0xFFu));
                    u_kv.pv.Vt[vc + 4][vr] = (_Float16)(sc * (float)(int8_t)(qhi & 0xFFu));
                    u_kv.pv.Vt[vc + 5][vr] = (_Float16)(sc * (float)(int8_t)((qhi >> 8) & 0xFFu));
                    u_kv.pv.Vt[vc + 6][vr] = (_Float16)(sc * (float)(int8_t)((qhi >> 16) & 0xFFu));
                    u_kv.pv.Vt[vc + 7][vr] = (_Float16)(sc * (float)(int8_t)((qhi >> 24) & 0xFFu));
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) u_kv.pv.Vt[vc + j][vr] = (_Float16)0;
                }
            }
            __syncthreads();
            f16x16 v0 = load_f16x16_lds(&u_kv.pv.Vt[wid * 16 + l16][0]);
            f16x16 v1 = load_f16x16_lds(&u_kv.pv.Vt[wid * 16 + l16][16]);
            f16x16 p0_lo = load_f16x16_lds(&u_kv.pv.P[l16][0]);
            f16x16 p1_lo = load_f16x16_lds(&u_kv.pv.P[l16][16]);
            f16x16 p0_hi = load_f16x16_lds(&u_kv.pv.P[16 + l16][0]);
            f16x16 p1_hi = load_f16x16_lds(&u_kv.pv.P[16 + l16][16]);
            if (vh == 0) {
                o0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_lo, v0, o0);
                o0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_lo, v1, o0);
                o1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_hi, v0, o1);
                o1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_hi, v1, o1);
            } else {
                o2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_lo, v0, o2);
                o2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_lo, v1, o2);
                o3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0_hi, v0, o3);
                o3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1_hi, v1, o3);
            }
            __syncthreads();
        }
    }

    int d0 = wid * 16 + l16, d1 = 128 + d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r0 = i * 2 + half;
        if (r0 < active_rows) {
            int gt = t0 + (r0 >> 3), hq = hk * 8 + (r0 & 7);
            float inv_l = (s_l[r0] > 0.0f) ? (1.0f / s_l[r0]) : 0.0f;
            uint64_t o_base = (uint64_t)gt * 4096ULL + (uint64_t)hq * 256ULL;
            out_f16[o_base + d0] = (_Float16)(o0[i] * inv_l * sigmoidf(gate_all[o_base + d0]));
            out_f16[o_base + d1] = (_Float16)(o2[i] * inv_l * sigmoidf(gate_all[o_base + d1]));
        }
        int r1 = 16 + r0;
        if (r1 < active_rows) {
            int gt = t0 + (r1 >> 3), hq = hk * 8 + (r1 & 7);
            float inv_l = (s_l[r1] > 0.0f) ? (1.0f / s_l[r1]) : 0.0f;
            uint64_t o_base = (uint64_t)gt * 4096ULL + (uint64_t)hq * 256ULL;
            out_f16[o_base + d0] = (_Float16)(o1[i] * inv_l * sigmoidf(gate_all[o_base + d0]));
            out_f16[o_base + d1] = (_Float16)(o3[i] * inv_l * sigmoidf(gate_all[o_base + d1]));
        }
    }
}

extern "C" __global__ void mtp_prep_eh_p(const uint8_t* __restrict__ tok_embd,
                                         const float* __restrict__ enorm,
                                         const float* __restrict__ hnorm,
                                         const float* __restrict__ prev_h,
                                         const float* __restrict__ cur_h,
                                         const int32_t* __restrict__ toks,
                                         _Float16* __restrict__ out_eh_f16,
                                         int B, int skip_first, float eps) {
    static const int8_t kvalues[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    int t = blockIdx_y;
    if (t >= B || (skip_first && t == 0)) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    __shared__ float sw[8];

    if (blockIdx_x == 0) {
        const uint8_t* row = tok_embd + (uint64_t)toks[t] * 64ULL * 18ULL;
        float xv[8], sq = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 256 + tid;
            const uint8_t* blk = row + (uint64_t)(idx >> 5) * 18ULL;
            float d = f16_to_f32(*(const uint16_t*)blk);
            int j = idx & 31;
            uint8_t byte = blk[2 + (j & 15)];
            float v = d * (float)kvalues[(j < 16) ? (byte & 0xF) : (byte >> 4)];
            xv[r] = v; sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        if (tid == 0) sw[0] = rsqrtf((sw[0]+sw[1]+sw[2]+sw[3]+sw[4]+sw[5]+sw[6]+sw[7]) * (1.0f/2048.0f) + eps);
        __syncthreads();
        float inv = sw[0];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 256 + tid;
            _Float16 ov = (_Float16)(xv[r] * inv * enorm[idx]);
            #pragma unroll
            for (int s = 0; s < 4; ++s) out_eh_f16[((uint64_t)t * 4ULL + s) * 4096ULL + idx] = ov;
        }
    } else {
        const float* hsrc = (t == 0) ? prev_h : (cur_h + (uint64_t)(t - 1) * 8192ULL);
        float sq = 0.0f;
        for (int i = tid; i < 8192; i += 256) { float v = hsrc[i]; sq += v * v; }
        sq = warp_reduce_sum(sq);
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        if (tid == 0) sw[0] = rsqrtf((sw[0]+sw[1]+sw[2]+sw[3]+sw[4]+sw[5]+sw[6]+sw[7]) * (1.0f/8192.0f) + eps);
        __syncthreads();
        float inv = sw[0];
        for (int i = tid; i < 8192; i += 256) {
            int s = i >> 11, j = i & 2047;
            out_eh_f16[((uint64_t)t * 4ULL + s) * 4096ULL + 2048 + j] = (_Float16)(hsrc[i] * inv * hnorm[i]);
        }
    }
}

extern "C" __global__ void wmma_hc_up_q5_k_p(const uint8_t* __restrict__ W_up,
                                             const _Float16* __restrict__ lo_f16,
                                             const _Float16* __restrict__ xn_f16,
                                             _Float16* __restrict__ out_f16,
                                             int d_model, int B) {
    int m0 = blockIdx_x * 64, n0 = blockIdx_y * 64;
    if (m0 >= d_model || n0 >= B) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;
    int half = lane >> 4, l16 = lane & 15;
    int ep_r0 = tid >> 6, ep_c = tid & 63, gm = m0 + ep_c;
    int wr0 = tid >> 3, wsub = (tid & 7) << 2;
    int xr = tid >> 2, xsub = (tid & 3) << 3;
    uint64_t row_bytes = 176ULL;

    __shared__ union {
        struct {
            _Float16 W[64][40];
            _Float16 X[64][40];
        } g;
        float ep[64][65];
    } smem;

    float acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        f32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            int il = sb >> 1, hi = sb & 1;
            uint8_t bm = (uint8_t)(1u << sb);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int r = wr0 + (p << 5);
                const uint8_t* blk = W_up + (uint64_t)(s * d_model + m0 + r) * row_bytes;
                float d = f16_to_f32(*(const uint16_t*)blk), dm = f16_to_f32(*(const uint16_t*)(blk + 2));
                uint8_t sc, m; get_scale_min_k4(sb, blk + 4, sc, m);
                float ds = d * (float)sc, mn = dm * (float)m;
                uint32_t qh4 = *(const uint32_t*)(blk + 16 + wsub);
                uint32_t qs4 = *(const uint32_t*)(blk + 48 + il * 32 + wsub);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint8_t qb = (uint8_t)((qs4 >> (i * 8)) & 0xFFu);
                    uint8_t hb = (uint8_t)((qh4 >> (i * 8)) & 0xFFu);
                    int q = (hi ? (qb >> 4) : (qb & 0xF)) + ((hb & bm) ? 16 : 0);
                    smem.g.W[r][wsub + i] = (_Float16)(ds * (float)q - mn);
                }
            }
            int gn = n0 + xr;
            if (gn < B) store_u4_lds(&smem.g.X[xr][xsub], *(const uint4_t*)(lo_f16 + (uint64_t)gn * 256ULL + (sb << 5) + xsub));
            else zero_u4_lds(&smem.g.X[xr][xsub]);
            __syncthreads();
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                f16x16 a_frag = load_f16x16_lds(&smem.g.W[wm + l16][kk]);
                f16x16 b0 = load_f16x16_lds(&smem.g.X[wn +      l16][kk]);
                f16x16 b1 = load_f16x16_lds(&smem.g.X[wn + 16 + l16][kk]);
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b0, c0);
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b1, c1);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lm = wm + i * 2 + half;
            smem.ep[wn + l16][lm]      = c0[i];
            smem.ep[wn + 16 + l16][lm] = c1[i];
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            int r = ep_r0 + (k << 2), gn = n0 + r;
            if (gn < B) acc[k] += (float)xn_f16[(uint64_t)gn * 8192ULL + s * d_model + gm] * sigmoidf(smem.ep[r][ep_c]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int r = ep_r0 + (k << 2), gn = n0 + r;
        if (gn < B) out_f16[(uint64_t)gn * d_model + gm] = (_Float16)(acc[k] * 0.25f);
    }
}

// ============================================================================
// 4. Phase 4B: B <= 128 Prompt-Lookup Speculative Verify Helpers
//    - Exact Q6_K WMMA LM Head (BM=64, BN=128 -> reads 417 MB ONCE for all B<=128 tokens!)
//    - O(1) Rollback-safe PLE conv commit + Batched Argmax & Top-64 (greedy & sampled!)
// ============================================================================
// Grid = ((V+63)/64, 1), Block = 256 (BM=64, BN=128, BK=32 -> 1 single weight pass for B<=128!)
extern "C" __global__ void wmma_lmhead_q6k_p(const uint8_t* __restrict__ W_q6k, // [V, 2048/256 * 210]
                                             const _Float16* __restrict__ X_f16,// [B, 2048]
                                             float* __restrict__ logits,        // [B, V]
                                             int K, int V, int B) {
    int m0 = blockIdx_x * 64;
    if (m0 >= V) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 16, wn = (wid & 1) * 32; // All 8 warps active for BOTH B<=64 and B=65..128!
    int half = lane >> 4, l16 = lane & 15;
    int nb = K >> 8;
    uint64_t rb = (uint64_t)nb * 210ULL;

    __shared__ union {
        struct {
            _Float16 W[64][40];   //  5,120 B
            _Float16 X[128][40];  // 10,240 B
        } g;
        float ep[64][65];         // 16,640 B (reused in 2 passes if B > 64!)
    } smem;

    f32x8 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
    f32x8 c2 = {0,0,0,0,0,0,0,0}, c3 = {0,0,0,0,0,0,0,0};
    int wr0 = tid >> 3, wsub = (tid & 7) << 2;
    int is = (wsub >> 4);
    int xr0 = tid >> 2, xsub = (tid & 3) << 3;
    int xr1 = xr0 + 64;
    bool has_hi = (B > 64);
    bool do0 = (wn < B), do1 = (wn + 16 < B), do2 = (wn + 64 < B), do3 = (wn + 80 < B);

    for (int ib = 0; ib < nb; ++ib) {
        int gm0 = m0 + wr0, gm1 = m0 + wr0 + 32;
        const uint8_t* b0 = (gm0 < V) ? (W_q6k + (uint64_t)gm0 * rb + (uint64_t)ib * 210ULL) : nullptr;
        const uint8_t* b1 = (gm1 < V) ? (W_q6k + (uint64_t)gm1 * rb + (uint64_t)ib * 210ULL) : nullptr;
        float d0 = b0 ? f16_to_f32(*(const uint16_t*)(b0 + 208)) : 0.0f;
        float d1 = b1 ? f16_to_f32(*(const uint16_t*)(b1 + 208)) : 0.0f;

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t qh0  = b0 ? load_u32_u16(b0 + 128 + 32 * h + wsub) : 0u;
            uint32_t ql0a = b0 ? load_u32_u16(b0 + 64 * h + 0  + wsub) : 0u;
            uint32_t ql0b = b0 ? load_u32_u16(b0 + 64 * h + 32 + wsub) : 0u;
            const int8_t* sc0 = b0 ? ((const int8_t*)(b0 + 192) + 8 * h) : nullptr;

            uint32_t qh1  = b1 ? load_u32_u16(b1 + 128 + 32 * h + wsub) : 0u;
            uint32_t ql1a = b1 ? load_u32_u16(b1 + 64 * h + 0  + wsub) : 0u;
            uint32_t ql1b = b1 ? load_u32_u16(b1 + 64 * h + 32 + wsub) : 0u;
            const int8_t* sc1 = b1 ? ((const int8_t*)(b1 + 192) + 8 * h) : nullptr;

            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                int k0 = (ib << 8) + (h << 7) + (grp << 5);
                if (xr0 < B) store_u4_lds(&smem.g.X[xr0][xsub], *(const uint4_t*)(X_f16 + (uint64_t)xr0 * (uint64_t)K + k0 + xsub));
                else zero_u4_lds(&smem.g.X[xr0][xsub]);
                if (has_hi) {
                    if (xr1 < B) store_u4_lds(&smem.g.X[xr1][xsub], *(const uint4_t*)(X_f16 + (uint64_t)xr1 * (uint64_t)K + k0 + xsub));
                    else zero_u4_lds(&smem.g.X[xr1][xsub]);
                }

                int qh_sh = grp << 1;
                if (b0) {
                    uint32_t ql0 = (grp & 1) ? ql0b : ql0a;
                    float wsc0 = d0 * (float)sc0[grp * 2 + is];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint8_t l0 = (uint8_t)((ql0 >> (i*8)) & 0xFFu);
                        uint8_t h0 = (uint8_t)((qh0 >> (i*8)) & 0xFFu);
                        uint8_t lo0 = (grp < 2) ? (l0 & 0xF) : (l0 >> 4);
                        uint8_t hi0 = ((h0 >> qh_sh) & 3) << 4;
                        smem.g.W[wr0][wsub + i] = (_Float16)(wsc0 * (float)((int)(lo0 | hi0) - 32));
                    }
                } else { *(uint64_t*)(&smem.g.W[wr0][wsub]) = 0ULL; }

                if (b1) {
                    uint32_t ql1 = (grp & 1) ? ql1b : ql1a;
                    float wsc1 = d1 * (float)sc1[grp * 2 + is];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint8_t l1 = (uint8_t)((ql1 >> (i*8)) & 0xFFu);
                        uint8_t h1 = (uint8_t)((qh1 >> (i*8)) & 0xFFu);
                        uint8_t lo1 = (grp < 2) ? (l1 & 0xF) : (l1 >> 4);
                        uint8_t hi1 = ((h1 >> qh_sh) & 3) << 4;
                        smem.g.W[wr0 + 32][wsub + i] = (_Float16)(wsc1 * (float)((int)(lo1 | hi1) - 32));
                    }
                } else { *(uint64_t*)(&smem.g.W[wr0 + 32][wsub]) = 0ULL; }

                __syncthreads();
                if (do0) {
                    #pragma unroll
                    for (int kk = 0; kk < 32; kk += 16) {
                        f16x16 af = load_f16x16_lds(&smem.g.W[wm + l16][kk]);
                        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&smem.g.X[wn + l16][kk]), c0);
                        if (do1) c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&smem.g.X[wn + 16 + l16][kk]), c1);
                        if (do2) c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&smem.g.X[wn + 64 + l16][kk]), c2);
                        if (do3) c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, load_f16x16_lds(&smem.g.X[wn + 80 + l16][kk]), c3);
                    }
                }
                __syncthreads();
            }
        }
    }

    int ep_r0 = tid >> 6, ep_c = tid & 63, gm = m0 + ep_c;
    // Pass 0: tokens [0 .. min(B, 64) - 1]
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int lm = wm + i * 2 + half;
        smem.ep[wn + l16][lm]      = c0[i];
        smem.ep[wn + 16 + l16][lm] = c1[i];
    }
    __syncthreads();
    int B0 = (B < 64) ? B : 64;
    if (gm < V) {
        for (int r = ep_r0; r < B0; r += 4) {
            logits[(uint64_t)r * (uint64_t)V + gm] = smem.ep[r][ep_c];
        }
    }
    // Pass 1: tokens [64 .. B - 1] (only when B > 64!)
    if (has_hi) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lm = wm + i * 2 + half;
            smem.ep[wn + l16][lm]      = c2[i];
            smem.ep[wn + 16 + l16][lm] = c3[i];
        }
        __syncthreads();
        int B1 = B - 64;
        if (gm < V) {
            for (int r = ep_r0; r < B1; r += 4) {
                logits[(uint64_t)(64 + r) * (uint64_t)V + gm] = smem.ep[r][ep_c];
            }
        }
    }
}

extern "C" __global__ void argmax_f32_s1_p(const float* __restrict__ logits,
                                           float* __restrict__ out_vals,
                                           int* __restrict__ out_ids,
                                           int V, int B) {
    int t = blockIdx_y;
    if (t >= B) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    const float* row = logits + (uint64_t)t * (uint64_t)V;
    float bv = -1e30f; int bi = 0;
    int step = gridDim_x * 256;
    for (int i = blockIdx_x * 256 + tid; i < V; i += step) {
        float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        int src = ((lane + d < 32) ? (lane + d) : lane) << 2;
        float ov = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, bv)));
        int   oi = __builtin_amdgcn_ds_bpermute(src, bi);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8]; __shared__ int si[8];
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0]; int fi = si[0];
        for (int k = 1; k < 8; ++k) if (sv[k] > fv || (sv[k] == fv && si[k] < fi)) { fv = sv[k]; fi = si[k]; }
        out_vals[t * gridDim_x + blockIdx_x] = fv;
        out_ids[t * gridDim_x + blockIdx_x]  = fi;
    }
}

extern "C" __global__ void argmax_f32_s2_p(const float* __restrict__ in_vals,
                                           const int* __restrict__ in_ids,
                                           int32_t* __restrict__ out_toks,
                                           int nb, int B) {
    int t = blockIdx_x;
    if (t >= B) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    float bv = (tid < nb) ? in_vals[t * nb + tid] : -1e30f;
    int   bi = (tid < nb) ? in_ids[t * nb + tid]  : 0;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        int src = ((lane + d < 32) ? (lane + d) : lane) << 2;
        float ov = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, bv)));
        int   oi = __builtin_amdgcn_ds_bpermute(src, bi);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[4]; __shared__ int si[4];
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0]; int fi = si[0];
        for (int k = 1; k < 4; ++k) if (sv[k] > fv || (sv[k] == fv && si[k] < fi)) { fv = sv[k]; fi = si[k]; }
        out_toks[t] = fi;
    }
}

extern "C" __global__ void topk64_s1_p(const float* __restrict__ logits,
                                       float* __restrict__ cand_vals,
                                       int* __restrict__ cand_ids,
                                       int V, int B) {
    int t = blockIdx_y;
    if (t >= B) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    const float* row = logits + (uint64_t)t * (uint64_t)V;
    int blk = blockIdx_x; // 0..63
    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int   i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    int step = gridDim_x * 256;
    for (int i = blk * 256 + tid; i < V; i += step) {
        float v = row[i];
        if (v > v3) {
            if (v > v0) { v3=v2; i3=i2; v2=v1; i2=i1; v1=v0; i1=i0; v0=v; i0=i; }
            else if (v > v1) { v3=v2; i3=i2; v2=v1; i2=i1; v1=v; i1=i; }
            else if (v > v2) { v3=v2; i3=i2; v2=v; i2=i; }
            else { v3=v; i3=i; }
        }
    }
    __shared__ float sv[256 * 4]; __shared__ int si[256 * 4];
    sv[tid*4+0]=v0; si[tid*4+0]=i0; sv[tid*4+1]=v1; si[tid*4+1]=i1;
    sv[tid*4+2]=v2; si[tid*4+2]=i2; sv[tid*4+3]=v3; si[tid*4+3]=i3;
    __syncthreads();
    // Pick top-4 from 1024 candidates via 4 rounds of warp+block max!
    for (int k = 0; k < 4; ++k) {
        float bv = -1e30f; int bi = 0, bpos = 0;
        for (int p = tid; p < 1024; p += 256) {
            if (sv[p] > bv) { bv = sv[p]; bi = si[p]; bpos = p; }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            int src = ((lane + d < 32) ? (lane + d) : lane) << 2;
            float ov = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, bv)));
            int   oi = __builtin_amdgcn_ds_bpermute(src, bi);
            int   op = __builtin_amdgcn_ds_bpermute(src, bpos);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bpos = op; }
        }
        __shared__ float wv[8]; __shared__ int wi[8], wp[8];
        if (lane == 0) { wv[wid]=bv; wi[wid]=bi; wp[wid]=bpos; }
        __syncthreads();
        if (tid == 0) {
            float fv = wv[0]; int fi = wi[0], fp = wp[0];
            for (int w = 1; w < 8; ++w) if (wv[w] > fv || (wv[w] == fv && wi[w] < fi)) { fv=wv[w]; fi=wi[w]; fp=wp[w]; }
            cand_vals[t * 256 + blk * 4 + k] = fv;
            cand_ids[t * 256 + blk * 4 + k]  = fi;
            sv[fp] = -1e30f;
        }
        __syncthreads();
    }
}

extern "C" __global__ void topk64_s2_p(const float* __restrict__ cand_vals,
                                       const int* __restrict__ cand_ids,
                                       float* __restrict__ out_vals,
                                       int* __restrict__ out_ids,
                                       int B) {
    int t = blockIdx_x;
    if (t >= B) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    __shared__ float sv[256]; __shared__ int si[256];
    sv[tid] = cand_vals[t * 256 + tid];
    si[tid] = cand_ids[t * 256 + tid];
    __syncthreads();
    for (int k = 0; k < 64; ++k) {
        float bv = sv[tid]; int bi = si[tid], bpos = tid;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            int src = ((lane + d < 32) ? (lane + d) : lane) << 2;
            float ov = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, bv)));
            int   oi = __builtin_amdgcn_ds_bpermute(src, bi);
            int   op = __builtin_amdgcn_ds_bpermute(src, bpos);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bpos = op; }
        }
        __shared__ float wv[8]; __shared__ int wi[8], wp[8];
        if (lane == 0) { wv[wid]=bv; wi[wid]=bi; wp[wid]=bpos; }
        __syncthreads();
        if (tid == 0) {
            float fv = wv[0]; int fi = wi[0], fp = wp[0];
            for (int w = 1; w < 8; ++w) if (wv[w] > fv || (wv[w] == fv && wi[w] < fi)) { fv=wv[w]; fi=wi[w]; fp=wp[w]; }
            out_vals[t * 64 + k] = fv;
            out_ids[t * 64 + k]  = fi;
            sv[fp] = -1e30f;
        }
        __syncthreads();
    }
}

// O(1) Commit n_acc (1..1024) tokens of saved d_p_ple_normed into d_ple_conv_hist: Grid=(32, 1), Block=256
extern "C" __global__ void ple_conv_commit_p(float* __restrict__ hist,
                                             const float* __restrict__ normed,
                                             int n_acc, int hc_dim) {
    int c = blockIdx_x * 256 + threadIdx_x;
    if (c >= hc_dim) return;
    float old[9];
    if (n_acc < 9) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) old[i] = hist[i * hc_dim + c];
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int src = i + n_acc;
        hist[i * hc_dim + c] = (src < 9) ? old[src] : normed[(uint64_t)(src - 9) * hc_dim + c];
    }
}
)HIP";
}

} // namespace halo
