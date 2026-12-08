#pragma once
// Phase 2C: Native 1207 MTP (blk.40) + Batched B=1..5 Verify Kernels for Qwen4-35B-A3B on gfx1151!
// Reads dense weights (Q8_0, Q6_K, BF16, F32) ONCE for all B=5 tokens simultaneously in registers,
// with zero-copy rollback-safe GDN/PLE state verification and true Sparse Indexer (<=2051 KV slots)!

#include <string>

namespace halo {

constexpr int MAX_VERIFY_B = 8;    // 1 accepted + up to 7 MTP drafts (optimal low-VGPR RDNA 3.5 sweet spot!)
constexpr int MAX_MTP_DRAFTS = 7;

struct BatchParams {
    int32_t  B;                         // active batch size (1..8)
    int32_t  pos0;                      // starting position of root token 0
    int32_t  n_acc;                     // accepted count for commit kernels (1..8)
    int32_t  is_tree;                   // 0 = linear chain (0 overhead!), 1 = tree verify!
    int32_t  toks[MAX_VERIFY_B];        // token IDs for slot t=0..B-1
    int32_t  ple_slots[MAX_VERIFY_B];   // ring buffer slots in d_ple_emb
    int32_t  use_sparse;                // 1 if (pos0 + max_depth + 1) / 4 > 512
    int32_t  n_pool_max;                // (pos0 + max_depth + 1) / 4
    int32_t  parent[MAX_VERIFY_B];      // parent[0]=-1, parent[t] in [0..t-1]
    int32_t  pos_off[MAX_VERIFY_B];     // depth of slot t: pos[t] = pos0 + pos_off[t]
    int32_t  win_slot[MAX_VERIFY_B];    // winning path slot indices [0..n_acc-1] for commit
    uint32_t anc_mask[MAX_VERIFY_B];    // bitmask of ancestors of slot t (including t)
    int8_t   ple_tap[MAX_VERIFY_B][3];  // lags (-9,-6,-3): <0 -> hist[9+val], >=0 -> normed[val]
    int8_t   gdn_tap[MAX_VERIFY_B][3];  // lags (-3,-2,-1): <0 -> conv_state[3+val], >=0 -> qkv[val]
    int8_t   gdn_save_slot[MAX_VERIFY_B]; // -1 or fork slot [0..2] to snapshot S after slot t
    int8_t   gdn_load_slot[MAX_VERIFY_B]; // -1 (from t-1) or fork slot [0..2] to restore S before slot t
    int32_t  kv_q8;                       // 0 = exact FP16 KV (512B/head), 1 = 16B-aligned Q8_0 KV (272B/head)
};

struct MtpStepParams {
    int32_t tok;
    int32_t pos;
    int32_t seq_len;
    int32_t n_pool;
    int32_t use_sparse;
    int32_t n_top_pools;
    int32_t h_src_offset; // offset in floats inside h_pool (0..MAX_VERIFY_B * 8192)
    int32_t active;       // 1 = execute blk.40 draft/kv step, 0 = early-stopped on GPU
    float   p_min;        // base confidence threshold (steps 0..3)
    float   p_min_hi;     // elevated confidence threshold (step 4; steps 5+ use 0.88)
    int32_t kv_q8;        // 0 = exact FP16 KV, 1 = Q8_0 KV
};

struct Q8_1_Blk {
    float d;
    float s;
    int32_t qs[8];
};

struct MoeUniqList {
    int32_t n_uniq;
    int32_t exp_id[64];
    int8_t  n_act[64];
    int8_t  act_tok[64][MAX_VERIFY_B];
    int8_t  act_slot[64][MAX_VERIFY_B];
    float   act_wt[64][MAX_VERIFY_B];
};

inline std::string get_phase2c_mtp_hip_source() {
    return R"HIP(
#define MAX_B 8

struct BatchParams {
    int32_t  B;
    int32_t  pos0;
    int32_t  n_acc;
    int32_t  is_tree;
    int32_t  toks[MAX_B];
    int32_t  ple_slots[MAX_B];
    int32_t  use_sparse;
    int32_t  n_pool_max;
    int32_t  parent[MAX_B];
    int32_t  pos_off[MAX_B];
    int32_t  win_slot[MAX_B];
    uint32_t anc_mask[MAX_B];
    int8_t   ple_tap[MAX_B][3];
    int8_t   gdn_tap[MAX_B][3];
    int8_t   gdn_save_slot[MAX_B];
    int8_t   gdn_load_slot[MAX_B];
    int32_t  kv_q8;
};

struct MtpStepParams {
    int32_t tok;
    int32_t pos;
    int32_t seq_len;
    int32_t n_pool;
    int32_t use_sparse;
    int32_t n_top_pools;
    int32_t h_src_offset;
    int32_t active;
    float   p_min;
    float   p_min_hi;
    int32_t kv_q8;
};

struct Q8_1_Blk {
    float d;
    float s;
    int32_t qs[8];
};

struct MoeUniqList {
    int32_t n_uniq;
    int32_t exp_id[64];
    int8_t  n_act[64];
    int8_t  act_tok[64][MAX_B];
    int8_t  act_slot[64][MAX_B];
    float   act_wt[64][MAX_B];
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
struct alignas(16) u32x4_t { uint32_t x, y, z, w; };
typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float warp_reduce_min_f32(float v, int lane) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        int src = ((lane + d < 32) ? (lane + d) : lane) << 2;
        float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, v)));
        if (o < v) v = o;
    }
    return bcast0_f32(v);
}
__device__ __forceinline__ uint32_t spread4(uint32_t m) {
    return (m * 0x00204081u) & 0x01010101u;
}
__device__ __forceinline__ float subwarp16_reduce_sum(float v, int lane) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ 8) << 2, __builtin_bit_cast(int, v)));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ 4) << 2, __builtin_bit_cast(int, v)));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ 2) << 2, __builtin_bit_cast(int, v)));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ 1) << 2, __builtin_bit_cast(int, v)));
    return v;
}

__device__ __forceinline__ void pack_q8_1_warp(float ov, Q8_1_Blk* __restrict__ dst, int lane) {
    float av = (ov >= 0.0f) ? ov : -ov;
    float amax = warp_reduce_max_f32(av, lane);
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float sc = ov * id;
    int qv = (int)(sc + (sc >= 0.0f ? 0.5f : -0.5f));
    if (qv > 127) qv = 127;
    if (qv < -127) qv = -127;
    float qsum = warp_reduce_sum((float)qv);
    ((int8_t*)dst->qs)[lane] = (int8_t)qv;
    if (lane == 0) { dst->d = d; dst->s = d * qsum; }
}

__device__ __forceinline__ int32_t load_i32_u16(const uint8_t* p) {
    const uint16_t* p16 = (const uint16_t*)p;
    return (int32_t)((uint32_t)p16[0] | ((uint32_t)p16[1] << 16));
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// ============================================================================
// 0. Fast F32 -> Q8_1 Quantizers (8 Q8_1 blocks per 256-thread workgroup)
// ============================================================================
extern "C" __global__ void quantize_f32_to_q8_1_b(const float* __restrict__ x,
                                                  const BatchParams* __restrict__ bp,
                                                  Q8_1_Blk* __restrict__ out,
                                                  int K, int x_stride, int rows_per_tok) {
    int row = blockIdx_y;
    if (row >= bp->B * rows_per_tok) return;
    int ib = blockIdx_x * 8 + (threadIdx_x >> 5);
    int nb = K >> 5;
    if (ib >= nb) return;
    int lane = threadIdx_x & 31;
    float v = x[(uint64_t)row * (uint64_t)x_stride + (ib << 5) + lane];
    float av = (v >= 0.0f) ? v : -v;
    float amax = warp_reduce_max_f32(av, lane);
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float scaled = v * id;
    int qv = (int)(scaled + (scaled >= 0.0f ? 0.5f : -0.5f));
    if (qv > 127) qv = 127;
    if (qv < -127) qv = -127;
    float qsum = warp_reduce_sum((float)qv);
    Q8_1_Blk* dst = out + (uint64_t)row * (uint64_t)nb + ib;
    ((int8_t*)dst->qs)[lane] = (int8_t)qv;
    if (lane == 0) {
        dst->d = d;
        dst->s = d * qsum;
    }
}

extern "C" __global__ void quantize_f32_to_q8_1_n(const float* __restrict__ x,
                                                  Q8_1_Blk* __restrict__ out,
                                                  int K, int x_stride, int n_rows) {
    int row = blockIdx_y;
    if (row >= n_rows) return;
    int ib = blockIdx_x * 8 + (threadIdx_x >> 5);
    int nb = K >> 5;
    if (ib >= nb) return;
    int lane = threadIdx_x & 31;
    float v = x[(uint64_t)row * (uint64_t)x_stride + (ib << 5) + lane];
    float av = (v >= 0.0f) ? v : -v;
    float amax = warp_reduce_max_f32(av, lane);
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float scaled = v * id;
    int qv = (int)(scaled + (scaled >= 0.0f ? 0.5f : -0.5f));
    if (qv > 127) qv = 127;
    if (qv < -127) qv = -127;
    float qsum = warp_reduce_sum((float)qv);
    Q8_1_Blk* dst = out + (uint64_t)row * (uint64_t)nb + ib;
    ((int8_t*)dst->qs)[lane] = (int8_t)qv;
    if (lane == 0) {
        dst->d = d;
        dst->s = d * qsum;
    }
}

extern "C" __global__ void mtp_quantize_f32_to_q8_1(const float* __restrict__ x,
                                                    const MtpStepParams* __restrict__ mp,
                                                    Q8_1_Blk* __restrict__ out,
                                                    int K) {
    if (!mp->active) return;
    int ib = blockIdx_x * 8 + (threadIdx_x >> 5);
    int nb = K >> 5;
    if (ib >= nb) return;
    int lane = threadIdx_x & 31;
    pack_q8_1_warp(x[(ib << 5) + lane], out + ib, lane);
}

// ============================================================================
// 1. RDNA 3.5 sudot4 (v_dot4_i32_i8) Batched Dot Helpers (Q8_0/Q6_K/Q5_K/Q4_K x Q8_1)
//    Each weight block is loaded ONCE from LPDDR5X and multiplied against B tokens!
// ============================================================================

__device__ __forceinline__ void dot_q8_0_q8_1_b(const uint8_t* __restrict__ row,
                                                const Q8_1_Blk* __restrict__ xq, // [B, K/32]
                                                int K, int B, int lane, float out[MAX_B]) {
    int nb = K >> 5;
    int blk_in_wave = lane >> 3;
    int sub = lane & 7;
    if (B == 1) {
        float s0 = 0.0f;
        for (int ib = blk_in_wave; ib < nb; ib += 4) {
            const uint8_t* blk = row + (uint64_t)ib * 34ULL;
            float wd = f16_to_f32(*(const uint16_t*)blk);
            int32_t w4 = load_i32_u16(blk + 2 + (sub << 2));
            const Q8_1_Blk* q0 = xq + ib;
            s0 += (wd * q0->d) * (float)__builtin_amdgcn_sudot4(true, w4, true, q0->qs[sub], 0, false);
        }
        out[0] = warp_reduce_sum(s0);
        return;
    }
    if (B <= 5) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;
        const Q8_1_Blk* x0 = xq + 0 * nb;
        const Q8_1_Blk* x1 = xq + 1 * nb;
        const Q8_1_Blk* x2 = xq + 2 * nb;
        const Q8_1_Blk* x3 = xq + 3 * nb;
        const Q8_1_Blk* x4 = xq + 4 * nb;
        for (int ib = blk_in_wave; ib < nb; ib += 4) {
            const uint8_t* blk = row + (uint64_t)ib * 34ULL;
            float wd = f16_to_f32(*(const uint16_t*)blk);
            int32_t w4 = load_i32_u16(blk + 2 + (sub << 2));
            s0 += (wd * x0[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x0[ib].qs[sub], 0, false);
            s1 += (wd * x1[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x1[ib].qs[sub], 0, false);
            s2 += (wd * x2[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x2[ib].qs[sub], 0, false);
            s3 += (wd * x3[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x3[ib].qs[sub], 0, false);
            s4 += (wd * x4[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x4[ib].qs[sub], 0, false);
        }
        out[0] = warp_reduce_sum(s0); out[1] = warp_reduce_sum(s1);
        out[2] = warp_reduce_sum(s2); out[3] = warp_reduce_sum(s3);
        out[4] = warp_reduce_sum(s4);
        return;
    }
    // Branchless B=6..8 fast path (reads Q8_0 weights ONCE for up to 8 tokens!)
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    const Q8_1_Blk* x0 = xq + 0 * nb; const Q8_1_Blk* x1 = xq + 1 * nb;
    const Q8_1_Blk* x2 = xq + 2 * nb; const Q8_1_Blk* x3 = xq + 3 * nb;
    const Q8_1_Blk* x4 = xq + 4 * nb; const Q8_1_Blk* x5 = xq + 5 * nb;
    const Q8_1_Blk* x6 = xq + 6 * nb; const Q8_1_Blk* x7 = xq + 7 * nb;
    for (int ib = blk_in_wave; ib < nb; ib += 4) {
        const uint8_t* blk = row + (uint64_t)ib * 34ULL;
        float wd = f16_to_f32(*(const uint16_t*)blk);
        int32_t w4 = load_i32_u16(blk + 2 + (sub << 2));
        s0 += (wd * x0[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x0[ib].qs[sub], 0, false);
        s1 += (wd * x1[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x1[ib].qs[sub], 0, false);
        s2 += (wd * x2[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x2[ib].qs[sub], 0, false);
        s3 += (wd * x3[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x3[ib].qs[sub], 0, false);
        s4 += (wd * x4[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x4[ib].qs[sub], 0, false);
        s5 += (wd * x5[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x5[ib].qs[sub], 0, false);
        s6 += (wd * x6[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x6[ib].qs[sub], 0, false);
        s7 += (wd * x7[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x7[ib].qs[sub], 0, false);
    }
    out[0] = warp_reduce_sum(s0); out[1] = warp_reduce_sum(s1);
    out[2] = warp_reduce_sum(s2); out[3] = warp_reduce_sum(s3);
    out[4] = warp_reduce_sum(s4); out[5] = warp_reduce_sum(s5);
    out[6] = warp_reduce_sum(s6); out[7] = warp_reduce_sum(s7);
}

// 2-rows/warp Q8_0 x Q8_1 helper: loads xq ONCE for two weight rows r0, r1 (low VGPR, 2x less L1 traffic!)
__device__ __forceinline__ void dot_q8_0_q8_1_2rows_b(const uint8_t* __restrict__ r0,
                                                      const uint8_t* __restrict__ r1,
                                                      const Q8_1_Blk* __restrict__ xq,
                                                      int K, int B, int lane,
                                                      float out0[MAX_B], float out1[MAX_B]) {
    int nb = K >> 5;
    int blk_in_wave = lane >> 3, sub = lane & 7;
    if (B == 1) {
        float a0 = 0.0f, a1 = 0.0f;
        for (int ib = blk_in_wave; ib < nb; ib += 4) {
            float xd = xq[ib].d; int32_t xv = xq[ib].qs[sub];
            const uint8_t* b0 = r0 + (uint64_t)ib * 34ULL;
            const uint8_t* b1 = r1 + (uint64_t)ib * 34ULL;
            a0 += (f16_to_f32(*(const uint16_t*)b0) * xd) * (float)__builtin_amdgcn_sudot4(true, load_i32_u16(b0 + 2 + (sub << 2)), true, xv, 0, false);
            a1 += (f16_to_f32(*(const uint16_t*)b1) * xd) * (float)__builtin_amdgcn_sudot4(true, load_i32_u16(b1 + 2 + (sub << 2)), true, xv, 0, false);
        }
        out0[0] = warp_reduce_sum(a0); out1[0] = warp_reduce_sum(a1);
        return;
    }
    if (B <= 5) {
        float a0=0,a1=0,a2=0,a3=0,a4=0;
        float c0=0,c1=0,c2=0,c3=0,c4=0;
        const Q8_1_Blk* x0 = xq + 0*nb; const Q8_1_Blk* x1 = xq + 1*nb;
        const Q8_1_Blk* x2 = xq + 2*nb; const Q8_1_Blk* x3 = xq + 3*nb; const Q8_1_Blk* x4 = xq + 4*nb;
        for (int ib = blk_in_wave; ib < nb; ib += 4) {
            float d0=x0[ib].d, d1=x1[ib].d, d2=x2[ib].d, d3=x3[ib].d, d4=x4[ib].d;
            int32_t q0=x0[ib].qs[sub], q1=x1[ib].qs[sub], q2=x2[ib].qs[sub], q3=x3[ib].qs[sub], q4=x4[ib].qs[sub];
            const uint8_t* b0 = r0 + (uint64_t)ib * 34ULL;
            float w0 = f16_to_f32(*(const uint16_t*)b0); int32_t v0 = load_i32_u16(b0 + 2 + (sub << 2));
            a0 += (w0*d0)*(float)__builtin_amdgcn_sudot4(true,v0,true,q0,0,false);
            a1 += (w0*d1)*(float)__builtin_amdgcn_sudot4(true,v0,true,q1,0,false);
            a2 += (w0*d2)*(float)__builtin_amdgcn_sudot4(true,v0,true,q2,0,false);
            a3 += (w0*d3)*(float)__builtin_amdgcn_sudot4(true,v0,true,q3,0,false);
            a4 += (w0*d4)*(float)__builtin_amdgcn_sudot4(true,v0,true,q4,0,false);
            const uint8_t* b1 = r1 + (uint64_t)ib * 34ULL;
            float w1 = f16_to_f32(*(const uint16_t*)b1); int32_t v1 = load_i32_u16(b1 + 2 + (sub << 2));
            c0 += (w1*d0)*(float)__builtin_amdgcn_sudot4(true,v1,true,q0,0,false);
            c1 += (w1*d1)*(float)__builtin_amdgcn_sudot4(true,v1,true,q1,0,false);
            c2 += (w1*d2)*(float)__builtin_amdgcn_sudot4(true,v1,true,q2,0,false);
            c3 += (w1*d3)*(float)__builtin_amdgcn_sudot4(true,v1,true,q3,0,false);
            c4 += (w1*d4)*(float)__builtin_amdgcn_sudot4(true,v1,true,q4,0,false);
        }
        out0[0]=warp_reduce_sum(a0); out0[1]=warp_reduce_sum(a1); out0[2]=warp_reduce_sum(a2); out0[3]=warp_reduce_sum(a3); out0[4]=warp_reduce_sum(a4);
        out1[0]=warp_reduce_sum(c0); out1[1]=warp_reduce_sum(c1); out1[2]=warp_reduce_sum(c2); out1[3]=warp_reduce_sum(c3); out1[4]=warp_reduce_sum(c4);
        return;
    }
    dot_q8_0_q8_1_b(r0, xq, K, B, lane, out0);
    dot_q8_0_q8_1_b(r1, xq, K, B, lane, out1);
}

__device__ __forceinline__ void dot_q4_k_q8_1_mask(const uint8_t* __restrict__ row,
                                                   const Q8_1_Blk* __restrict__ xq_base,
                                                   int K, uint8_t mask, const int8_t* tok_slot,
                                                   int lane, float out[MAX_B]) {
    int nb = K >> 8;
    int nb_q8 = K >> 5;
    int il = lane >> 3;
    int sub = lane & 7;
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) out[t] = 0.0f;

    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = row + (uint64_t)ib * 144ULL;
        float d = f16_to_f32(*(const uint16_t*)blk);
        float dmin = f16_to_f32(*(const uint16_t*)(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(2 * il, scales, sc1, m1);
        get_scale_min_k4(2 * il + 1, scales, sc2, m2);
        float d1 = d * (float)sc1, min1 = dmin * (float)m1;
        float d2 = d * (float)sc2, min2 = dmin * (float)m2;
        uint32_t q4 = *(const uint32_t*)(qs + (il << 5) + (sub << 2));
        int32_t w_lo = (int32_t)(q4 & 0x0F0F0F0Fu);
        int32_t w_hi = (int32_t)((q4 >> 4) & 0x0F0F0F0Fu);
        int ib1 = (ib << 3) + (il << 1);
        int ib2 = ib1 + 1;

        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (mask & (1u << t)) {
                int row_q8 = tok_slot ? (t * 8 + (int)tok_slot[t]) : t;
                const Q8_1_Blk& xb1 = xq_base[row_q8 * nb_q8 + ib1];
                const Q8_1_Blk& xb2 = xq_base[row_q8 * nb_q8 + ib2];
                int32_t dp1 = __builtin_amdgcn_sudot4(true, w_lo, true, xb1.qs[sub], 0, false);
                int32_t dp2 = __builtin_amdgcn_sudot4(true, w_hi, true, xb2.qs[sub], 0, false);
                float v = (d1 * xb1.d) * (float)dp1 + (d2 * xb2.d) * (float)dp2;
                if (sub == 0) v -= min1 * xb1.s + min2 * xb2.s;
                out[t] += v;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        if (mask & (1u << t)) out[t] = warp_reduce_sum(out[t]);
    }
}

__device__ __forceinline__ void dot_q5_k_q8_1_mask(const uint8_t* __restrict__ row,
                                                   const Q8_1_Blk* __restrict__ xq_base,
                                                   int K, uint8_t mask, const int8_t* tok_slot,
                                                   int lane, float out[MAX_B]) {
    int nb = K >> 8;
    int nb_q8 = K >> 5;
    int il = lane >> 3;
    int sub = lane & 7;
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) out[t] = 0.0f;

    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = row + (uint64_t)ib * 176ULL;
        float d = f16_to_f32(*(const uint16_t*)blk);
        float dmin = f16_to_f32(*(const uint16_t*)(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(2 * il, scales, sc1, m1);
        get_scale_min_k4(2 * il + 1, scales, sc2, m2);
        float d1 = d * (float)sc1, min1 = dmin * (float)m1;
        float d2 = d * (float)sc2, min2 = dmin * (float)m2;
        uint32_t q4 = *(const uint32_t*)(qs + (il << 5) + (sub << 2));
        uint32_t qh4 = *(const uint32_t*)(qh + (sub << 2));
        uint32_t h1 = ((qh4 >> (2 * il))     & 0x01010101u) << 4;
        uint32_t h2 = ((qh4 >> (2 * il + 1)) & 0x01010101u) << 4;
        int32_t w_lo = (int32_t)((q4 & 0x0F0F0F0Fu) | h1);
        int32_t w_hi = (int32_t)(((q4 >> 4) & 0x0F0F0F0Fu) | h2);
        int ib1 = (ib << 3) + (il << 1);
        int ib2 = ib1 + 1;

        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (mask & (1u << t)) {
                int row_q8 = tok_slot ? (t * 8 + (int)tok_slot[t]) : t;
                const Q8_1_Blk& xb1 = xq_base[row_q8 * nb_q8 + ib1];
                const Q8_1_Blk& xb2 = xq_base[row_q8 * nb_q8 + ib2];
                int32_t dp1 = __builtin_amdgcn_sudot4(true, w_lo, true, xb1.qs[sub], 0, false);
                int32_t dp2 = __builtin_amdgcn_sudot4(true, w_hi, true, xb2.qs[sub], 0, false);
                float v = (d1 * xb1.d) * (float)dp1 + (d2 * xb2.d) * (float)dp2;
                if (sub == 0) v -= min1 * xb1.s + min2 * xb2.s;
                out[t] += v;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        if (mask & (1u << t)) out[t] = warp_reduce_sum(out[t]);
    }
}

__device__ __forceinline__ void dot_q6_k_q8_1_mask(const uint8_t* __restrict__ row,
                                                   const Q8_1_Blk* __restrict__ xq_base,
                                                   int K, uint8_t mask, const int8_t* tok_slot,
                                                   int lane, float out[MAX_B]) {
    int nb = K >> 8;
    int nb_q8 = K >> 5;
    int grp = lane >> 3;
    int sub = lane & 7;
    int sc_idx = (grp << 1) + (sub >> 2);
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) out[t] = 0.0f;

    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = row + (uint64_t)ib * 210ULL;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t*  sc = (const int8_t*)(blk + 192);
        float d = f16_to_f32(*(const uint16_t*)(blk + 208));
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* qlp = ql + 64 * h;
            const uint8_t* qhp = qh + 32 * h;
            const int8_t*  scp = sc + 8 * h;
            uint32_t ql4 = (uint32_t)load_i32_u16(qlp + ((grp & 1) << 5) + (sub << 2));
            uint32_t qh4 = (uint32_t)load_i32_u16(qhp + (sub << 2));
            uint32_t lo4 = (grp < 2) ? (ql4 & 0x0F0F0F0Fu) : ((ql4 >> 4) & 0x0F0F0F0Fu);
            uint32_t hi4 = ((qh4 >> (grp << 1)) & 0x03030303u) << 4;
            uint32_t q_u8 = lo4 | hi4;
            uint32_t neg = (~q_u8) & 0x20202020u;
            int32_t q_i8 = (int32_t)((q_u8 & 0x1F1F1F1Fu) | neg | (neg << 1) | (neg << 2));
            float wsc = d * (float)scp[sc_idx];
            int q8_ib = (ib << 3) + (h << 2) + grp;
            #pragma unroll
            for (int t = 0; t < MAX_B; ++t) {
                if (mask & (1u << t)) {
                    int row_q8 = tok_slot ? (t * 8 + (int)tok_slot[t]) : t;
                    const Q8_1_Blk& xb = xq_base[row_q8 * nb_q8 + q8_ib];
                    int32_t dp = __builtin_amdgcn_sudot4(true, q_i8, true, xb.qs[sub], 0, false);
                    out[t] += (wsc * xb.d) * (float)dp;
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        if (mask & (1u << t)) out[t] = warp_reduce_sum(out[t]);
    }
}

__device__ __forceinline__ float dot_q5_k_q8_1_single(const uint8_t* __restrict__ row,
                                                      const Q8_1_Blk* __restrict__ xq,
                                                      int K, int lane) {
    int nb = K >> 8;
    int il = lane >> 3;
    int sub = lane & 7;
    float sum = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = row + (uint64_t)ib * 176ULL;
        float d = f16_to_f32(*(const uint16_t*)blk);
        float dmin = f16_to_f32(*(const uint16_t*)(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(2 * il, scales, sc1, m1);
        get_scale_min_k4(2 * il + 1, scales, sc2, m2);
        float d1 = d * (float)sc1, min1 = dmin * (float)m1;
        float d2 = d * (float)sc2, min2 = dmin * (float)m2;
        uint32_t q4 = *(const uint32_t*)(qs + (il << 5) + (sub << 2));
        uint32_t qh4 = *(const uint32_t*)(qh + (sub << 2));
        uint32_t h1 = ((qh4 >> (2 * il))     & 0x01010101u) << 4;
        uint32_t h2 = ((qh4 >> (2 * il + 1)) & 0x01010101u) << 4;
        int32_t w_lo = (int32_t)((q4 & 0x0F0F0F0Fu) | h1);
        int32_t w_hi = (int32_t)(((q4 >> 4) & 0x0F0F0F0Fu) | h2);
        int ib1 = (ib << 3) + (il << 1);
        const Q8_1_Blk& xb1 = xq[ib1];
        const Q8_1_Blk& xb2 = xq[ib1 + 1];
        int32_t dp1 = __builtin_amdgcn_sudot4(true, w_lo, true, xb1.qs[sub], 0, false);
        int32_t dp2 = __builtin_amdgcn_sudot4(true, w_hi, true, xb2.qs[sub], 0, false);
        sum += (d1 * xb1.d) * (float)dp1 + (d2 * xb2.d) * (float)dp2;
        if (sub == 0) sum -= min1 * xb1.s + min2 * xb2.s;
    }
    return warp_reduce_sum(sum);
}

__device__ __forceinline__ float dot_q6_k_q8_1_single(const uint8_t* __restrict__ row,
                                                      const Q8_1_Blk* __restrict__ xq,
                                                      int K, int lane) {
    int nb = K >> 8;
    int grp = lane >> 3;
    int sub = lane & 7;
    int sc_idx = (grp << 1) + (sub >> 2);
    float sum = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = row + (uint64_t)ib * 210ULL;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t*  sc = (const int8_t*)(blk + 192);
        float d = f16_to_f32(*(const uint16_t*)(blk + 208));
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* qlp = ql + 64 * h;
            const uint8_t* qhp = qh + 32 * h;
            const int8_t*  scp = sc + 8 * h;
            uint32_t ql4 = (uint32_t)load_i32_u16(qlp + ((grp & 1) << 5) + (sub << 2));
            uint32_t qh4 = (uint32_t)load_i32_u16(qhp + (sub << 2));
            uint32_t lo4 = (grp < 2) ? (ql4 & 0x0F0F0F0Fu) : ((ql4 >> 4) & 0x0F0F0F0Fu);
            uint32_t hi4 = ((qh4 >> (grp << 1)) & 0x03030303u) << 4;
            uint32_t q_u8 = lo4 | hi4;
            uint32_t neg = (~q_u8) & 0x20202020u;
            int32_t q_i8 = (int32_t)((q_u8 & 0x1F1F1F1Fu) | neg | (neg << 1) | (neg << 2));
            float wsc = d * (float)scp[sc_idx];
            const Q8_1_Blk& xb = xq[(ib << 3) + (h << 2) + grp];
            int32_t dp = __builtin_amdgcn_sudot4(true, q_i8, true, xb.qs[sub], 0, false);
            sum += (wsc * xb.d) * (float)dp;
        }
    }
    return warp_reduce_sum(sum);
}

// Batched Q6_K LM Head using branchless sudot4: reads 417 MB output.weight ONCE for all B=5 tokens!
extern "C" __global__ void gemm_q6_k_b(const uint8_t* __restrict__ W,
                                       const Q8_1_Blk* __restrict__ xq, // [B, K/32]
                                       const BatchParams* __restrict__ bp,
                                       float* __restrict__ y,           // [B, M]
                                       int K, int M) {
    int warp = (blockIdx_x * (blockDim_x >> 5)) + (threadIdx_x >> 5);
    if (warp >= M) return;
    int lane = threadIdx_x & 31;
    int B = bp->B;
    int nb = K >> 8;
    int nb_q8 = K >> 5;
    int grp = lane >> 3;
    int sub = lane & 7;
    int sc_idx = (grp << 1) + (sub >> 2);
    const uint8_t* row = W + (uint64_t)warp * (uint64_t)nb * 210ULL;

    if (B == 1) {
        float s0 = dot_q6_k_q8_1_single(row, xq, K, lane);
        if (lane == 0) y[warp] = s0;
        return;
    }

    if (B <= 5) {
        float s0=0, s1=0, s2=0, s3=0, s4=0;
        const Q8_1_Blk* x0 = xq + 0*nb_q8; const Q8_1_Blk* x1 = xq + 1*nb_q8;
        const Q8_1_Blk* x2 = xq + 2*nb_q8; const Q8_1_Blk* x3 = xq + 3*nb_q8; const Q8_1_Blk* x4 = xq + 4*nb_q8;
        for (int ib = 0; ib < nb; ++ib) {
            const uint8_t* blk = row + (uint64_t)ib * 210ULL;
            const uint8_t* ql = blk, *qh = blk + 128; const int8_t* sc = (const int8_t*)(blk + 192);
            float d = f16_to_f32(*(const uint16_t*)(blk + 208));
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t* qlp = ql + 64 * h, *qhp = qh + 32 * h; const int8_t* scp = sc + 8 * h;
                uint32_t ql4 = (uint32_t)load_i32_u16(qlp + ((grp & 1) << 5) + (sub << 2));
                uint32_t qh4 = (uint32_t)load_i32_u16(qhp + (sub << 2));
                uint32_t lo4 = (grp < 2) ? (ql4 & 0x0F0F0F0Fu) : ((ql4 >> 4) & 0x0F0F0F0Fu);
                uint32_t hi4 = ((qh4 >> (grp << 1)) & 0x03030303u) << 4;
                uint32_t q_u8 = lo4 | hi4;
                uint32_t neg = (~q_u8) & 0x20202020u;
                int32_t q_i8 = (int32_t)((q_u8 & 0x1F1F1F1Fu) | neg | (neg << 1) | (neg << 2));
                float wsc = d * (float)scp[sc_idx];
                int q8_ib = (ib << 3) + (h << 2) + grp;
                s0 += (wsc * x0[q8_ib].d) * (float)__builtin_amdgcn_sudot4(true, q_i8, true, x0[q8_ib].qs[sub], 0, false);
                s1 += (wsc * x1[q8_ib].d) * (float)__builtin_amdgcn_sudot4(true, q_i8, true, x1[q8_ib].qs[sub], 0, false);
                s2 += (wsc * x2[q8_ib].d) * (float)__builtin_amdgcn_sudot4(true, q_i8, true, x2[q8_ib].qs[sub], 0, false);
                s3 += (wsc * x3[q8_ib].d) * (float)__builtin_amdgcn_sudot4(true, q_i8, true, x3[q8_ib].qs[sub], 0, false);
                s4 += (wsc * x4[q8_ib].d) * (float)__builtin_amdgcn_sudot4(true, q_i8, true, x4[q8_ib].qs[sub], 0, false);
            }
        }
        s0 = warp_reduce_sum(s0); s1 = warp_reduce_sum(s1); s2 = warp_reduce_sum(s2); s3 = warp_reduce_sum(s3); s4 = warp_reduce_sum(s4);
        if (lane == 0) {
            y[0ULL*M+warp] = s0;
            if (1 < B) y[1ULL*M+warp] = s1; if (2 < B) y[2ULL*M+warp] = s2;
            if (3 < B) y[3ULL*M+warp] = s3; if (4 < B) y[4ULL*M+warp] = s4;
        }
        return;
    }

    float s0=0, s1=0, s2=0, s3=0, s4=0, s5=0, s6=0, s7=0;
    const Q8_1_Blk* x0 = xq + 0 * nb_q8; const Q8_1_Blk* x1 = xq + 1 * nb_q8;
    const Q8_1_Blk* x2 = xq + 2 * nb_q8; const Q8_1_Blk* x3 = xq + 3 * nb_q8;
    const Q8_1_Blk* x4 = xq + 4 * nb_q8; const Q8_1_Blk* x5 = xq + 5 * nb_q8;
    const Q8_1_Blk* x6 = xq + 6 * nb_q8; const Q8_1_Blk* x7 = xq + 7 * nb_q8;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = row + (uint64_t)ib * 210ULL;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t*  sc = (const int8_t*)(blk + 192);
        float d = f16_to_f32(*(const uint16_t*)(blk + 208));
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* qlp = ql + 64 * h;
            const uint8_t* qhp = qh + 32 * h;
            const int8_t*  scp = sc + 8 * h;
            uint32_t ql4 = (uint32_t)load_i32_u16(qlp + ((grp & 1) << 5) + (sub << 2));
            uint32_t qh4 = (uint32_t)load_i32_u16(qhp + (sub << 2));
            uint32_t lo4 = (grp < 2) ? (ql4 & 0x0F0F0F0Fu) : ((ql4 >> 4) & 0x0F0F0F0Fu);
            uint32_t hi4 = ((qh4 >> (grp << 1)) & 0x03030303u) << 4;
            uint32_t q_u8 = lo4 | hi4;
            uint32_t neg = (~q_u8) & 0x20202020u;
            int32_t q_i8 = (int32_t)((q_u8 & 0x1F1F1F1Fu) | neg | (neg << 1) | (neg << 2));
            float wsc = d * (float)scp[sc_idx];
            int q8_ib = (ib << 3) + (h << 2) + grp;
            s0 += (wsc * x0[q8_ib].d) * (float)__builtin_amdgcn_sudot4(true, q_i8, true, x0[q8_ib].qs[sub], 0, false);
            s1 += (wsc * x1[q8_ib].d) * (float)__builtin_amdgcn_sudot4(true, q_i8, true, x1[q8_ib].qs[sub], 0, false);
            s2 += (wsc * x2[q8_ib].d) * (float)__builtin_amdgcn_sudot4(true, q_i8, true, x2[q8_ib].qs[sub], 0, false);
            s3 += (wsc * x3[q8_ib].d) * (float)__builtin_amdgcn_sudot4(true, q_i8, true, x3[q8_ib].qs[sub], 0, false);
            s4 += (wsc * x4[q8_ib].d) * (float)__builtin_amdgcn_sudot4(true, q_i8, true, x4[q8_ib].qs[sub], 0, false);
            s5 += (wsc * x5[q8_ib].d) * (float)__builtin_amdgcn_sudot4(true, q_i8, true, x5[q8_ib].qs[sub], 0, false);
            s6 += (wsc * x6[q8_ib].d) * (float)__builtin_amdgcn_sudot4(true, q_i8, true, x6[q8_ib].qs[sub], 0, false);
            s7 += (wsc * x7[q8_ib].d) * (float)__builtin_amdgcn_sudot4(true, q_i8, true, x7[q8_ib].qs[sub], 0, false);
        }
    }
    s0 = warp_reduce_sum(s0); s1 = warp_reduce_sum(s1); s2 = warp_reduce_sum(s2); s3 = warp_reduce_sum(s3);
    s4 = warp_reduce_sum(s4); s5 = warp_reduce_sum(s5); s6 = warp_reduce_sum(s6); s7 = warp_reduce_sum(s7);
    if (lane == 0) {
        y[0ULL * M + warp] = s0;
        if (1 < B) y[1ULL * M + warp] = s1;
        if (2 < B) y[2ULL * M + warp] = s2;
        if (3 < B) y[3ULL * M + warp] = s3;
        if (4 < B) y[4ULL * M + warp] = s4;
        if (5 < B) y[5ULL * M + warp] = s5;
        if (6 < B) y[6ULL * M + warp] = s6;
        if (7 < B) y[7ULL * M + warp] = s7;
    }
}

// ============================================================================
// 2. Batched Embed + HC + PLE (B=1..5)
// ============================================================================
extern "C" __global__ void embed_iq4_nl_init_hc_b(const uint8_t* __restrict__ tok_embd,
                                                  const BatchParams* __restrict__ bp,
                                                  float* __restrict__ res_hc, // [B, 8192]
                                                  int d_model, int hc_count) {
    static const int8_t kvalues[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    int t = blockIdx_y;
    if (t >= bp->B) return;
    int idx = blockIdx_x * blockDim_x + threadIdx_x;
    if (idx >= d_model) return;
    int nb = d_model >> 5;
    const uint8_t* row = tok_embd + (uint64_t)bp->toks[t] * (uint64_t)nb * 18ULL;
    int ib = idx >> 5, j = idx & 31;
    const uint8_t* blk = row + (uint64_t)ib * 18ULL;
    float d = f16_to_f32(*(const uint16_t*)blk);
    uint8_t b = blk[2 + (j & 15)];
    float val = d * (float)kvalues[(j < 16) ? (b & 0xF) : (b >> 4)];
    float* dst = res_hc + (uint64_t)t * (uint64_t)(hc_count * d_model);
    for (int s = 0; s < hc_count; ++s) dst[s * d_model + idx] = val;
}

extern "C" __global__ void grouped_rms_norm_b(const float* __restrict__ x, // [B, n_groups*dim]
                                              const float* __restrict__ w, // [n_groups*dim]
                                              const BatchParams* __restrict__ bp,
                                              float* __restrict__ out,
                                              int dim, int n_groups, float eps) {
    int t = blockIdx_y;
    if (t >= bp->B) return;
    int g = blockIdx_x;
    if (g >= n_groups) return;
    int tid = threadIdx_x;
    int stride = n_groups * dim;
    const float4_t* xg = (const float4_t*)(x + (uint64_t)t * stride + g * dim);
    const float4_t* wg = (const float4_t*)(w + g * dim);
    float4_t* og = (float4_t*)(out + (uint64_t)t * stride + g * dim);
    int n4 = dim >> 2;
    float sq = 0.0f;
    for (int i = tid; i < n4; i += blockDim_x) {
        float4_t v = xg[i]; sq += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    sq = warp_reduce_sum(sq);
    __shared__ float s_warp[8];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) s_warp[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < (int)(blockDim_x >> 5); ++k) tot += s_warp[k];
        s_warp[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv = s_warp[0];
    for (int i = tid; i < n4; i += blockDim_x) {
        float4_t v = xg[i], ww = wg[i], o;
        o.x = v.x*inv*ww.x; o.y = v.y*inv*ww.y; o.z = v.z*inv*ww.z; o.w = v.w*inv*ww.w;
        og[i] = o;
    }
}

// Fused Grouped RMSNorm + Q8_1 Quantize (single-read xg into 8 registers -> zero redundant global read!)
// Grid = (4 groups, B), Block = 256 (8 warps = 8 Q8_1 blocks per iter, 8 iters = 64 blocks = 2048 floats!)
extern "C" __global__ void grouped_rms_norm_q8_b(const float* __restrict__ x, // [B, 8192]
                                                 const float* __restrict__ w, // [8192]
                                                 const BatchParams* __restrict__ bp,
                                                 float* __restrict__ out,     // [B, 8192]
                                                 Q8_1_Blk* __restrict__ out_q,// [B, 256]
                                                 int dim, int n_groups, float eps) {
    int t = blockIdx_y;
    if (t >= bp->B) return;
    int g = blockIdx_x;
    if (g >= n_groups) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int stride = n_groups * dim;
    const float* xg = x + (uint64_t)t * stride + g * dim;
    const float* wg = w + g * dim;
    float* og = out + (uint64_t)t * stride + g * dim;
    Q8_1_Blk* qg = out_q + (uint64_t)t * (stride >> 5) + g * (dim >> 5);

    float xv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int ib = wid + r * 8;
        float v = xg[(ib << 5) + lane];
        xv[r] = v;
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    __shared__ float s_warp[8];
    if (lane == 0) s_warp[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_warp[0]+s_warp[1]+s_warp[2]+s_warp[3]+s_warp[4]+s_warp[5]+s_warp[6]+s_warp[7];
        s_warp[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv = s_warp[0];

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int ib = wid + r * 8;
        int idx = (ib << 5) + lane;
        float ov = xv[r] * inv * wg[idx];
        og[idx] = ov;
        pack_q8_1_warp(ov, qg + ib, lane);
    }
}

extern "C" __global__ void hc_down_inject_silu_q8_b(const uint8_t* __restrict__ W,
                                                    const Q8_1_Blk* __restrict__ xq, // [B, 8192/32]
                                                    const BatchParams* __restrict__ bp,
                                                    float* __restrict__ lo_inj,      // [B, 260]
                                                    int K, int M, int n_lo, float scale_out) {
    int row_idx = blockIdx_x;
    if (row_idx >= M) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int B = bp->B;
    int nb = K >> 5;
    const uint8_t* row = W + (uint64_t)row_idx * (uint64_t)nb * 34ULL;
    int blk0 = (wid << 2) + (lane >> 3);
    int sub = lane & 7;
    __shared__ float sw[MAX_B][4];

    if (B == 1) {
        float s0 = 0.0f;
        for (int ib = blk0; ib < nb; ib += 16) {
            const uint8_t* blk = row + (uint64_t)ib * 34ULL;
            float wd = f16_to_f32(*(const uint16_t*)blk);
            int32_t w4 = load_i32_u16(blk + 2 + (sub << 2));
            const Q8_1_Blk* q0 = xq + ib;
            s0 += (wd * q0->d) * (float)__builtin_amdgcn_sudot4(true, w4, true, q0->qs[sub], 0, false);
        }
        float ws = warp_reduce_sum(s0);
        if (lane == 0) sw[0][wid] = ws;
        __syncthreads();
        if (tid == 0) {
            float v = (sw[0][0] + sw[0][1] + sw[0][2] + sw[0][3]) * scale_out;
            lo_inj[row_idx] = (row_idx < n_lo) ? siluf(v) : v;
        }
        return;
    }

    if (B <= 5) {
        float s0=0, s1=0, s2=0, s3=0, s4=0;
        const Q8_1_Blk* x0 = xq + 0*nb; const Q8_1_Blk* x1 = xq + 1*nb;
        const Q8_1_Blk* x2 = xq + 2*nb; const Q8_1_Blk* x3 = xq + 3*nb; const Q8_1_Blk* x4 = xq + 4*nb;
        for (int ib = blk0; ib < nb; ib += 16) {
            const uint8_t* blk = row + (uint64_t)ib * 34ULL;
            float wd = f16_to_f32(*(const uint16_t*)blk);
            int32_t w4 = load_i32_u16(blk + 2 + (sub << 2));
            s0 += (wd * x0[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x0[ib].qs[sub], 0, false);
            s1 += (wd * x1[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x1[ib].qs[sub], 0, false);
            s2 += (wd * x2[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x2[ib].qs[sub], 0, false);
            s3 += (wd * x3[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x3[ib].qs[sub], 0, false);
            s4 += (wd * x4[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x4[ib].qs[sub], 0, false);
        }
        s0 = warp_reduce_sum(s0); s1 = warp_reduce_sum(s1); s2 = warp_reduce_sum(s2); s3 = warp_reduce_sum(s3); s4 = warp_reduce_sum(s4);
        if (lane == 0) { sw[0][wid]=s0; sw[1][wid]=s1; sw[2][wid]=s2; sw[3][wid]=s3; sw[4][wid]=s4; }
        __syncthreads();
        if (tid < B) {
            float v = (sw[tid][0] + sw[tid][1] + sw[tid][2] + sw[tid][3]) * scale_out;
            lo_inj[(uint64_t)tid * 260 + row_idx] = (row_idx < n_lo) ? siluf(v) : v;
        }
        return;
    }

    float s0=0, s1=0, s2=0, s3=0, s4=0, s5=0, s6=0, s7=0;
    const Q8_1_Blk* x0 = xq + 0 * nb; const Q8_1_Blk* x1 = xq + 1 * nb;
    const Q8_1_Blk* x2 = xq + 2 * nb; const Q8_1_Blk* x3 = xq + 3 * nb;
    const Q8_1_Blk* x4 = xq + 4 * nb; const Q8_1_Blk* x5 = xq + 5 * nb;
    const Q8_1_Blk* x6 = xq + 6 * nb; const Q8_1_Blk* x7 = xq + 7 * nb;
    for (int ib = blk0; ib < nb; ib += 16) {
        const uint8_t* blk = row + (uint64_t)ib * 34ULL;
        float wd = f16_to_f32(*(const uint16_t*)blk);
        int32_t w4 = load_i32_u16(blk + 2 + (sub << 2));
        s0 += (wd * x0[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x0[ib].qs[sub], 0, false);
        s1 += (wd * x1[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x1[ib].qs[sub], 0, false);
        s2 += (wd * x2[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x2[ib].qs[sub], 0, false);
        s3 += (wd * x3[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x3[ib].qs[sub], 0, false);
        s4 += (wd * x4[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x4[ib].qs[sub], 0, false);
        s5 += (wd * x5[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x5[ib].qs[sub], 0, false);
        s6 += (wd * x6[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x6[ib].qs[sub], 0, false);
        s7 += (wd * x7[ib].d) * (float)__builtin_amdgcn_sudot4(true, w4, true, x7[ib].qs[sub], 0, false);
    }
    s0 = warp_reduce_sum(s0); s1 = warp_reduce_sum(s1); s2 = warp_reduce_sum(s2); s3 = warp_reduce_sum(s3);
    s4 = warp_reduce_sum(s4); s5 = warp_reduce_sum(s5); s6 = warp_reduce_sum(s6); s7 = warp_reduce_sum(s7);
    if (lane == 0) {
        sw[0][wid]=s0; sw[1][wid]=s1; sw[2][wid]=s2; sw[3][wid]=s3;
        sw[4][wid]=s4; sw[5][wid]=s5; sw[6][wid]=s6; sw[7][wid]=s7;
    }
    __syncthreads();
    if (tid < B) {
        float v = (sw[tid][0] + sw[tid][1] + sw[tid][2] + sw[tid][3]) * scale_out;
        lo_inj[(uint64_t)tid * 260 + row_idx] = (row_idx < n_lo) ? siluf(v) : v;
    }
}

// Fast 1-row/warp zero-copy Q8_0 HC-Up Pre-Mix with inlined LDS Q8_1 pack of lo_inj (eliminates 81 tiny quant launches!)
// Grid = (d_model/8 = 256, 1), Block = 256
extern "C" __global__ void hc_up_pre_mix_q8_b(const uint8_t* __restrict__ W_up,
                                              const float* __restrict__ lo_inj,  // [B, 260]
                                              const float* __restrict__ xn,      // [B, 8192]
                                              const BatchParams* __restrict__ bp,
                                              float* __restrict__ mixed,         // [B, 2048]
                                              int d_model, int n_lo) {
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int B = bp->B;
    __shared__ Q8_1_Blk s_lo[MAX_B][8];
    for (int t = 0; t < B; ++t) {
        pack_q8_1_warp(lo_inj[(uint64_t)t * 260 + (wid << 5) + lane], &s_lo[t][wid], lane);
    }
    __syncthreads();

    int j = (blockIdx_x << 3) + wid;
    if (j >= d_model) return;
    int nb = n_lo >> 5;
    uint64_t row_bytes = (uint64_t)nb * 34ULL;
    int blk_in_wave = lane >> 3; // 0..3
    int sub = lane & 7;          // 0..7

    if (B == 1) {
        const Q8_1_Blk& xb0 = s_lo[0][blk_in_wave];
        const Q8_1_Blk& xb1 = s_lo[0][blk_in_wave + 4];
        float xd0 = xb0.d, xd1 = xb1.d;
        int32_t xq0 = xb0.qs[sub], xq1 = xb1.qs[sub];
        float acc0 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint8_t* row = W_up + (uint64_t)(s * d_model + j) * row_bytes;
            const uint8_t* blk0 = row + (uint64_t)blk_in_wave * 34ULL;
            const uint8_t* blk1 = row + (uint64_t)(blk_in_wave + 4) * 34ULL;
            float wd0 = f16_to_f32(*(const uint16_t*)blk0), wd1 = f16_to_f32(*(const uint16_t*)blk1);
            int32_t w4_0 = load_i32_u16(blk0 + 2 + (sub << 2)), w4_1 = load_i32_u16(blk1 + 2 + (sub << 2));
            float g = warp_reduce_sum((wd0 * xd0) * (float)__builtin_amdgcn_sudot4(true, w4_0, true, xq0, 0, false)
                                    + (wd1 * xd1) * (float)__builtin_amdgcn_sudot4(true, w4_1, true, xq1, 0, false));
            if (lane == 0) acc0 += xn[s * d_model + j] * sigmoidf(g);
        }
        if (lane == 0) mixed[j] = acc0 * 0.25f;
        return;
    }

    if (B <= 5) {
        const Q8_1_Blk* q0 = s_lo[0];
        const Q8_1_Blk* q1 = s_lo[(1 < B) ? 1 : 0];
        const Q8_1_Blk* q2 = s_lo[(2 < B) ? 2 : 0];
        const Q8_1_Blk* q3 = s_lo[(3 < B) ? 3 : 0];
        const Q8_1_Blk* q4 = s_lo[(4 < B) ? 4 : 0];
        float d0a = q0[blk_in_wave].d, d0b = q0[blk_in_wave+4].d; int32_t x0a = q0[blk_in_wave].qs[sub], x0b = q0[blk_in_wave+4].qs[sub];
        float d1a = q1[blk_in_wave].d, d1b = q1[blk_in_wave+4].d; int32_t x1a = q1[blk_in_wave].qs[sub], x1b = q1[blk_in_wave+4].qs[sub];
        float d2a = q2[blk_in_wave].d, d2b = q2[blk_in_wave+4].d; int32_t x2a = q2[blk_in_wave].qs[sub], x2b = q2[blk_in_wave+4].qs[sub];
        float d3a = q3[blk_in_wave].d, d3b = q3[blk_in_wave+4].d; int32_t x3a = q3[blk_in_wave].qs[sub], x3b = q3[blk_in_wave+4].qs[sub];
        float d4a = q4[blk_in_wave].d, d4b = q4[blk_in_wave+4].d; int32_t x4a = q4[blk_in_wave].qs[sub], x4b = q4[blk_in_wave+4].qs[sub];
        float a0=0, a1=0, a2=0, a3=0, a4=0;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint8_t* row = W_up + (uint64_t)(s * d_model + j) * row_bytes;
            const uint8_t* blk0 = row + (uint64_t)blk_in_wave * 34ULL;
            const uint8_t* blk1 = row + (uint64_t)(blk_in_wave + 4) * 34ULL;
            float wd0 = f16_to_f32(*(const uint16_t*)blk0), wd1 = f16_to_f32(*(const uint16_t*)blk1);
            int32_t w4_0 = load_i32_u16(blk0 + 2 + (sub << 2)), w4_1 = load_i32_u16(blk1 + 2 + (sub << 2));
            float g0 = warp_reduce_sum((wd0*d0a)*(float)__builtin_amdgcn_sudot4(true,w4_0,true,x0a,0,false) + (wd1*d0b)*(float)__builtin_amdgcn_sudot4(true,w4_1,true,x0b,0,false));
            float g1 = warp_reduce_sum((wd0*d1a)*(float)__builtin_amdgcn_sudot4(true,w4_0,true,x1a,0,false) + (wd1*d1b)*(float)__builtin_amdgcn_sudot4(true,w4_1,true,x1b,0,false));
            float g2 = warp_reduce_sum((wd0*d2a)*(float)__builtin_amdgcn_sudot4(true,w4_0,true,x2a,0,false) + (wd1*d2b)*(float)__builtin_amdgcn_sudot4(true,w4_1,true,x2b,0,false));
            float g3 = warp_reduce_sum((wd0*d3a)*(float)__builtin_amdgcn_sudot4(true,w4_0,true,x3a,0,false) + (wd1*d3b)*(float)__builtin_amdgcn_sudot4(true,w4_1,true,x3b,0,false));
            float g4 = warp_reduce_sum((wd0*d4a)*(float)__builtin_amdgcn_sudot4(true,w4_0,true,x4a,0,false) + (wd1*d4b)*(float)__builtin_amdgcn_sudot4(true,w4_1,true,x4b,0,false));
            if (lane == 0) {
                a0 += xn[0ULL*8192 + s*d_model + j] * sigmoidf(g0);
                a1 += xn[1ULL*8192 + s*d_model + j] * sigmoidf(g1);
                a2 += xn[2ULL*8192 + s*d_model + j] * sigmoidf(g2);
                a3 += xn[3ULL*8192 + s*d_model + j] * sigmoidf(g3);
                a4 += xn[4ULL*8192 + s*d_model + j] * sigmoidf(g4);
            }
        }
        if (lane == 0) {
            mixed[0ULL*d_model + j] = a0 * 0.25f;
            if (1 < B) mixed[1ULL*d_model + j] = a1 * 0.25f;
            if (2 < B) mixed[2ULL*d_model + j] = a2 * 0.25f;
            if (3 < B) mixed[3ULL*d_model + j] = a3 * 0.25f;
            if (4 < B) mixed[4ULL*d_model + j] = a4 * 0.25f;
        }
        return;
    }

    // Branchless register-unrolled B=6..8 fast path (eliminates LDS-reload cliff at MTP=6/7!)
    const Q8_1_Blk* q0 = s_lo[0]; const Q8_1_Blk* q1 = s_lo[1]; const Q8_1_Blk* q2 = s_lo[2]; const Q8_1_Blk* q3 = s_lo[3];
    const Q8_1_Blk* q4 = s_lo[4]; const Q8_1_Blk* q5 = s_lo[5];
    const Q8_1_Blk* q6 = s_lo[(6 < B) ? 6 : 0]; const Q8_1_Blk* q7 = s_lo[(7 < B) ? 7 : 0];
    float d0a = q0[blk_in_wave].d, d0b = q0[blk_in_wave+4].d; int32_t x0a = q0[blk_in_wave].qs[sub], x0b = q0[blk_in_wave+4].qs[sub];
    float d1a = q1[blk_in_wave].d, d1b = q1[blk_in_wave+4].d; int32_t x1a = q1[blk_in_wave].qs[sub], x1b = q1[blk_in_wave+4].qs[sub];
    float d2a = q2[blk_in_wave].d, d2b = q2[blk_in_wave+4].d; int32_t x2a = q2[blk_in_wave].qs[sub], x2b = q2[blk_in_wave+4].qs[sub];
    float d3a = q3[blk_in_wave].d, d3b = q3[blk_in_wave+4].d; int32_t x3a = q3[blk_in_wave].qs[sub], x3b = q3[blk_in_wave+4].qs[sub];
    float d4a = q4[blk_in_wave].d, d4b = q4[blk_in_wave+4].d; int32_t x4a = q4[blk_in_wave].qs[sub], x4b = q4[blk_in_wave+4].qs[sub];
    float d5a = q5[blk_in_wave].d, d5b = q5[blk_in_wave+4].d; int32_t x5a = q5[blk_in_wave].qs[sub], x5b = q5[blk_in_wave+4].qs[sub];
    float d6a = q6[blk_in_wave].d, d6b = q6[blk_in_wave+4].d; int32_t x6a = q6[blk_in_wave].qs[sub], x6b = q6[blk_in_wave+4].qs[sub];
    float d7a = q7[blk_in_wave].d, d7b = q7[blk_in_wave+4].d; int32_t x7a = q7[blk_in_wave].qs[sub], x7b = q7[blk_in_wave+4].qs[sub];
    float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint8_t* row = W_up + (uint64_t)(s * d_model + j) * row_bytes;
        const uint8_t* blk0 = row + (uint64_t)blk_in_wave * 34ULL;
        const uint8_t* blk1 = row + (uint64_t)(blk_in_wave + 4) * 34ULL;
        float wd0 = f16_to_f32(*(const uint16_t*)blk0), wd1 = f16_to_f32(*(const uint16_t*)blk1);
        int32_t w4_0 = load_i32_u16(blk0 + 2 + (sub << 2)), w4_1 = load_i32_u16(blk1 + 2 + (sub << 2));
        float g0 = warp_reduce_sum((wd0*d0a)*(float)__builtin_amdgcn_sudot4(true,w4_0,true,x0a,0,false) + (wd1*d0b)*(float)__builtin_amdgcn_sudot4(true,w4_1,true,x0b,0,false));
        float g1 = warp_reduce_sum((wd0*d1a)*(float)__builtin_amdgcn_sudot4(true,w4_0,true,x1a,0,false) + (wd1*d1b)*(float)__builtin_amdgcn_sudot4(true,w4_1,true,x1b,0,false));
        float g2 = warp_reduce_sum((wd0*d2a)*(float)__builtin_amdgcn_sudot4(true,w4_0,true,x2a,0,false) + (wd1*d2b)*(float)__builtin_amdgcn_sudot4(true,w4_1,true,x2b,0,false));
        float g3 = warp_reduce_sum((wd0*d3a)*(float)__builtin_amdgcn_sudot4(true,w4_0,true,x3a,0,false) + (wd1*d3b)*(float)__builtin_amdgcn_sudot4(true,w4_1,true,x3b,0,false));
        float g4 = warp_reduce_sum((wd0*d4a)*(float)__builtin_amdgcn_sudot4(true,w4_0,true,x4a,0,false) + (wd1*d4b)*(float)__builtin_amdgcn_sudot4(true,w4_1,true,x4b,0,false));
        float g5 = warp_reduce_sum((wd0*d5a)*(float)__builtin_amdgcn_sudot4(true,w4_0,true,x5a,0,false) + (wd1*d5b)*(float)__builtin_amdgcn_sudot4(true,w4_1,true,x5b,0,false));
        float g6 = warp_reduce_sum((wd0*d6a)*(float)__builtin_amdgcn_sudot4(true,w4_0,true,x6a,0,false) + (wd1*d6b)*(float)__builtin_amdgcn_sudot4(true,w4_1,true,x6b,0,false));
        float g7 = warp_reduce_sum((wd0*d7a)*(float)__builtin_amdgcn_sudot4(true,w4_0,true,x7a,0,false) + (wd1*d7b)*(float)__builtin_amdgcn_sudot4(true,w4_1,true,x7b,0,false));
        if (lane == 0) {
            a0 += xn[0ULL*8192 + s*d_model + j] * sigmoidf(g0);
            a1 += xn[1ULL*8192 + s*d_model + j] * sigmoidf(g1);
            a2 += xn[2ULL*8192 + s*d_model + j] * sigmoidf(g2);
            a3 += xn[3ULL*8192 + s*d_model + j] * sigmoidf(g3);
            a4 += xn[4ULL*8192 + s*d_model + j] * sigmoidf(g4);
            a5 += xn[5ULL*8192 + s*d_model + j] * sigmoidf(g5);
            if (6 < B) a6 += xn[6ULL*8192 + s*d_model + j] * sigmoidf(g6);
            if (7 < B) a7 += xn[7ULL*8192 + s*d_model + j] * sigmoidf(g7);
        }
    }
    if (lane == 0) {
        mixed[0ULL*d_model + j] = a0 * 0.25f; mixed[1ULL*d_model + j] = a1 * 0.25f;
        mixed[2ULL*d_model + j] = a2 * 0.25f; mixed[3ULL*d_model + j] = a3 * 0.25f;
        mixed[4ULL*d_model + j] = a4 * 0.25f; mixed[5ULL*d_model + j] = a5 * 0.25f;
        if (6 < B) mixed[6ULL*d_model + j] = a6 * 0.25f;
        if (7 < B) mixed[7ULL*d_model + j] = a7 * 0.25f;
    }
}

// Fast 2-rows/warp Q8_0 x Q8_1 + HC Combine (amortizes xq L1 loads 2x across r0 and r1!)
// Grid = (d_model/16 = 128, 1), Block = 256 (8 warps x 2 rows = 16 rows/WG!)
extern "C" __global__ void gemm_q8_0_hc_combine_b(const uint8_t* __restrict__ W,
                                                  const Q8_1_Blk* __restrict__ xq,  // [B, K/32]
                                                  const float* __restrict__ lo_inj, // [B, 260]
                                                  const BatchParams* __restrict__ bp,
                                                  float* __restrict__ res_hc,       // [B, 8192]
                                                  int K, int d_model) {
    int j0 = ((blockIdx_x * (blockDim_x >> 5)) + (threadIdx_x >> 5)) << 1;
    if (j0 >= d_model) return;
    int j1 = j0 + 1;
    int lane = threadIdx_x & 31;
    int B = bp->B;
    int nb = K >> 5;
    int blk_in_wave = lane >> 3, sub = lane & 7;
    uint64_t row_bytes = (uint64_t)nb * 34ULL;
    const uint8_t* r0 = W + (uint64_t)j0 * row_bytes;
    const uint8_t* r1 = W + (uint64_t)j1 * row_bytes;

    auto write_hc = [&](int j, float val, int t) {
        const float* inj = lo_inj + (uint64_t)t * 260 + 256;
        float* dst = res_hc + (uint64_t)t * 8192;
        #pragma unroll
        for (int s = 0; s < 4; ++s) dst[s * d_model + j] += val * (2.0f * sigmoidf(inj[s]));
    };

    if (B == 1) {
        float a0 = 0.0f, a1 = 0.0f;
        for (int ib = blk_in_wave; ib < nb; ib += 4) {
            float xd = xq[ib].d; int32_t xv = xq[ib].qs[sub];
            const uint8_t* b0 = r0 + (uint64_t)ib * 34ULL;
            const uint8_t* b1 = r1 + (uint64_t)ib * 34ULL;
            a0 += (f16_to_f32(*(const uint16_t*)b0) * xd) * (float)__builtin_amdgcn_sudot4(true, load_i32_u16(b0 + 2 + (sub << 2)), true, xv, 0, false);
            a1 += (f16_to_f32(*(const uint16_t*)b1) * xd) * (float)__builtin_amdgcn_sudot4(true, load_i32_u16(b1 + 2 + (sub << 2)), true, xv, 0, false);
        }
        a0 = warp_reduce_sum(a0); a1 = warp_reduce_sum(a1);
        if (lane == 0) { write_hc(j0, a0, 0); if (j1 < d_model) write_hc(j1, a1, 0); }
        return;
    }

    if (B <= 5) {
        float a0=0,a1=0,a2=0,a3=0,a4=0;
        float c0=0,c1=0,c2=0,c3=0,c4=0;
        const Q8_1_Blk* x0 = xq + 0*nb; const Q8_1_Blk* x1 = xq + 1*nb;
        const Q8_1_Blk* x2 = xq + 2*nb; const Q8_1_Blk* x3 = xq + 3*nb; const Q8_1_Blk* x4 = xq + 4*nb;
        for (int ib = blk_in_wave; ib < nb; ib += 4) {
            float d0=x0[ib].d, d1=x1[ib].d, d2=x2[ib].d, d3=x3[ib].d, d4=x4[ib].d;
            int32_t q0=x0[ib].qs[sub], q1=x1[ib].qs[sub], q2=x2[ib].qs[sub], q3=x3[ib].qs[sub], q4=x4[ib].qs[sub];
            const uint8_t* b0 = r0 + (uint64_t)ib * 34ULL;
            float w0 = f16_to_f32(*(const uint16_t*)b0); int32_t v0 = load_i32_u16(b0 + 2 + (sub << 2));
            a0 += (w0*d0)*(float)__builtin_amdgcn_sudot4(true,v0,true,q0,0,false);
            a1 += (w0*d1)*(float)__builtin_amdgcn_sudot4(true,v0,true,q1,0,false);
            a2 += (w0*d2)*(float)__builtin_amdgcn_sudot4(true,v0,true,q2,0,false);
            a3 += (w0*d3)*(float)__builtin_amdgcn_sudot4(true,v0,true,q3,0,false);
            a4 += (w0*d4)*(float)__builtin_amdgcn_sudot4(true,v0,true,q4,0,false);
            const uint8_t* b1 = r1 + (uint64_t)ib * 34ULL;
            float w1 = f16_to_f32(*(const uint16_t*)b1); int32_t v1 = load_i32_u16(b1 + 2 + (sub << 2));
            c0 += (w1*d0)*(float)__builtin_amdgcn_sudot4(true,v1,true,q0,0,false);
            c1 += (w1*d1)*(float)__builtin_amdgcn_sudot4(true,v1,true,q1,0,false);
            c2 += (w1*d2)*(float)__builtin_amdgcn_sudot4(true,v1,true,q2,0,false);
            c3 += (w1*d3)*(float)__builtin_amdgcn_sudot4(true,v1,true,q3,0,false);
            c4 += (w1*d4)*(float)__builtin_amdgcn_sudot4(true,v1,true,q4,0,false);
        }
        a0=warp_reduce_sum(a0); a1=warp_reduce_sum(a1); a2=warp_reduce_sum(a2); a3=warp_reduce_sum(a3); a4=warp_reduce_sum(a4);
        c0=warp_reduce_sum(c0); c1=warp_reduce_sum(c1); c2=warp_reduce_sum(c2); c3=warp_reduce_sum(c3); c4=warp_reduce_sum(c4);
        if (lane == 0) {
            write_hc(j0, a0, 0); if (1 < B) write_hc(j0, a1, 1); if (2 < B) write_hc(j0, a2, 2); if (3 < B) write_hc(j0, a3, 3); if (4 < B) write_hc(j0, a4, 4);
            if (j1 < d_model) {
                write_hc(j1, c0, 0); if (1 < B) write_hc(j1, c1, 1); if (2 < B) write_hc(j1, c2, 2); if (3 < B) write_hc(j1, c3, 3); if (4 < B) write_hc(j1, c4, 4);
            }
        }
        return;
    }

    float b0v[MAX_B], b1v[MAX_B];
    dot_q8_0_q8_1_b(r0, xq, K, B, lane, b0v);
    dot_q8_0_q8_1_b(r1, xq, K, B, lane, b1v);
    if (lane == 0) {
        for (int t = 0; t < B; ++t) {
            write_hc(j0, b0v[t], t);
            if (j1 < d_model) write_hc(j1, b1v[t], t);
        }
    }
}

// Batched PLE BF16 GEMM (reads ple_key/ple_value ONCE for B tokens!)
extern "C" __global__ void gemm_bf16_ple_b(const uint16_t* __restrict__ W,
                                           const float* __restrict__ ple_ring,
                                           const BatchParams* __restrict__ bp,
                                           float* __restrict__ y, // [B, M]
                                           int K, int M) {
    int warp = (blockIdx_x * (blockDim_x >> 5)) + (threadIdx_x >> 5);
    if (warp >= M) return;
    int lane = threadIdx_x & 31;
    int B = bp->B;
    const uint32_t* row2 = (const uint32_t*)(W + (uint64_t)warp * (uint64_t)K);
    float sum[MAX_B];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) sum[t] = 0.0f;
    int K2 = K >> 1;
    for (int i = lane; i < K2; i += 32) {
        uint32_t p = row2[i];
        float w0 = bf16_to_f32((uint16_t)(p & 0xFFFFu));
        float w1 = bf16_to_f32((uint16_t)(p >> 16));
        #pragma unroll
        for (int t = 0; t < MAX_B; ++t) {
            if (t < B) {
                const float* xt = ple_ring + (uint64_t)bp->ple_slots[t] * 2048ULL;
                sum[t] += w0 * xt[2 * i] + w1 * xt[2 * i + 1];
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) {
        if (t < B) {
            float s = warp_reduce_sum(sum[t]);
            if (lane == 0) y[(uint64_t)t * M + warp] = s;
        }
    }
}

extern "C" __global__ void ple_gate_value_b(const float* __restrict__ key_norm,
                                            const float* __restrict__ query_norm,
                                            const float* __restrict__ value,
                                            const BatchParams* __restrict__ bp,
                                            float* __restrict__ gated,
                                            int d_model, int hc) {
    int t = blockIdx_y;
    if (t >= bp->B) return;
    int s = blockIdx_x;
    if (s >= hc) return;
    int tid = threadIdx_x;
    const float* ks = key_norm + (uint64_t)t * 8192 + s * d_model;
    const float* qs = query_norm + (uint64_t)t * 8192 + s * d_model;
    const float* vt = value + (uint64_t)t * d_model;
    float* gs = gated + (uint64_t)t * 8192 + s * d_model;
    float dot = 0.0f;
    for (int i = tid; i < d_model; i += blockDim_x) dot += ks[i] * qs[i];
    dot = warp_reduce_sum(dot);
    __shared__ float s_warp[8];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) s_warp[wid] = dot;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < (int)(blockDim_x >> 5); ++k) sum += s_warp[k];
        float scaled = sum * rsqrtf((float)d_model);
        float a = scaled >= 0.0f ? scaled : -scaled;
        float mag = sqrtf(a > 1e-6f ? a : 1e-6f);
        float sgn = (scaled > 0.0f) ? 1.0f : ((scaled < 0.0f) ? -1.0f : 0.0f);
        s_warp[0] = sigmoidf(sgn * mag);
    }
    __syncthreads();
    float g = s_warp[0];
    for (int i = tid; i < d_model; i += blockDim_x) gs[i] = vt[i] * g;
}

// Rollback-safe PLE dilated conv1d verify (supports both linear chains AND arbitrary trees!)
extern "C" __global__ void ple_conv1d_verify_b(float* __restrict__ res_hc,
                                               const float* __restrict__ gated,
                                               const float* __restrict__ normed, // [B, 8192]
                                               const float* __restrict__ hist,   // [9, 8192]
                                               const uint16_t* __restrict__ conv_w_f16,
                                               const BatchParams* __restrict__ bp,
                                               int hc_dim) {
    int c = blockIdx_x * blockDim_x + threadIdx_x;
    if (c >= hc_dim) return;
    int B = bp->B;
    float buf[9 + MAX_B];
    #pragma unroll
    for (int i = 0; i < 9; ++i) buf[i] = hist[i * hc_dim + c];
    for (int t = 0; t < B; ++t) buf[9 + t] = normed[(uint64_t)t * hc_dim + c];
    const uint16_t* wc = conv_w_f16 + c * 4;
    float w0 = f16_to_f32(wc[0]), w1 = f16_to_f32(wc[1]), w2 = f16_to_f32(wc[2]), w3 = f16_to_f32(wc[3]);
    for (int t = 0; t < B; ++t) {
        int i0 = 9 + (int)bp->ple_tap[t][0];
        int i1 = 9 + (int)bp->ple_tap[t][1];
        int i2 = 9 + (int)bp->ple_tap[t][2];
        float acc = w0*buf[i0] + w1*buf[i1] + w2*buf[i2] + w3*buf[9 + t];
        uint64_t off = (uint64_t)t * hc_dim + c;
        res_hc[off] = res_hc[off] + gated[off] + siluf(acc);
    }
}

extern "C" __global__ void ple_conv1d_commit(float* __restrict__ hist,
                                             const float* __restrict__ normed,
                                             const BatchParams* __restrict__ bp,
                                             int hc_dim) {
    int c = blockIdx_x * blockDim_x + threadIdx_x;
    if (c >= hc_dim) return;
    int n_acc = bp->n_acc;
    float buf[9 + MAX_B];
    #pragma unroll
    for (int i = 0; i < 9; ++i) buf[i] = hist[i * hc_dim + c];
    for (int t = 0; t < n_acc; ++t) buf[9 + t] = normed[(uint64_t)bp->win_slot[t] * hc_dim + c];
    #pragma unroll
    for (int i = 0; i < 9; ++i) hist[i * hc_dim + c] = buf[i + n_acc];
}

// ============================================================================
// 3. Batched Rollback-Safe Gated DeltaNet (B=1..5)
// ============================================================================
extern "C" __global__ void gdn_qkvz_ba_q8_b(const uint8_t* __restrict__ W_qkvz,
                                            const uint8_t* __restrict__ W_ba,
                                            const Q8_1_Blk* __restrict__ xq,  // [B, 2048/32]
                                            const BatchParams* __restrict__ bp,
                                            float* __restrict__ y_qkvz,       // [B, 12288]
                                            float* __restrict__ y_ba,         // [B, 64]
                                            int K, int M_qkvz, int M_ba) {
    int r0 = ((blockIdx_x * (blockDim_x >> 5)) + (threadIdx_x >> 5)) << 1;
    int total = M_qkvz + M_ba;
    if (r0 >= total) return;
    int lane = threadIdx_x & 31;
    int B = bp->B;
    uint64_t rb = (uint64_t)(K >> 5) * 34ULL;
    float v0[MAX_B], v1[MAX_B];
    if (r0 < M_qkvz) {
        dot_q8_0_q8_1_2rows_b(W_qkvz + (uint64_t)r0 * rb, W_qkvz + (uint64_t)(r0 + 1) * rb, xq, K, B, lane, v0, v1);
        if (lane == 0) {
            for (int t = 0; t < B; ++t) {
                y_qkvz[(uint64_t)t * M_qkvz + r0]     = v0[t];
                y_qkvz[(uint64_t)t * M_qkvz + r0 + 1] = v1[t];
            }
        }
    } else {
        int r = r0 - M_qkvz;
        dot_q8_0_q8_1_2rows_b(W_ba + (uint64_t)r * rb, W_ba + (uint64_t)(r + 1) * rb, xq, K, B, lane, v0, v1);
        if (lane == 0) {
            for (int t = 0; t < B; ++t) {
                y_ba[(uint64_t)t * M_ba + r]     = v0[t];
                y_ba[(uint64_t)t * M_ba + r + 1] = v1[t];
            }
        }
    }
}

// Rollback-safe GDN conv1d + SiLU + L2-norm + beta/g for B tokens!
// Reads committed conv_state[3, 8192] read-only, writes conv_out[B, 8192], beta[B, 32], g[B, 32],
// AND saves raw qkv_in[0..B-1] into pending_qkv_layer[B, 8192] for exact post-verify commit!
extern "C" __global__ void gdn_conv_l2_bg_verify_b(const float* __restrict__ qkvz_in,  // [B, 12288]
                                                   const float* __restrict__ conv_state, // [3, 8192] read-only!
                                                   const float* __restrict__ conv_w,
                                                   const float* __restrict__ ba,       // [B, 64]
                                                   const float* __restrict__ dt_bias,
                                                   const float* __restrict__ ssm_a,
                                                   const BatchParams* __restrict__ bp,
                                                   float* __restrict__ conv_out,       // [B, 8192]
                                                   float* __restrict__ beta_out,       // [B, 32]
                                                   float* __restrict__ g_out,          // [B, 32]
                                                   float* __restrict__ pend_qkv,       // [B, 8192]
                                                   float eps) {
    int h = blockIdx_x; // 0..63
    int lane = threadIdx_x & 31;
    int B = bp->B;
    int base = h * 128;

    float hist[4][3 + MAX_B];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int c = base + r * 32 + lane;
        hist[r][0] = conv_state[0 * 8192 + c];
        hist[r][1] = conv_state[1 * 8192 + c];
        hist[r][2] = conv_state[2 * 8192 + c];
        for (int t = 0; t < B; ++t) {
            float xv = qkvz_in[(uint64_t)t * 12288 + c];
            hist[r][3 + t] = xv;
            pend_qkv[(uint64_t)t * 8192 + c] = xv;
        }
    }

    for (int t = 0; t < B; ++t) {
        int i0 = 3 + (int)bp->gdn_tap[t][0];
        int i1 = 3 + (int)bp->gdn_tap[t][1];
        int i2 = 3 + (int)bp->gdn_tap[t][2];
        float vals[4];
        float sq = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int c = base + r * 32 + lane;
            const float* wc = conv_w + c * 4;
            float v = siluf(wc[0]*hist[r][i0] + wc[1]*hist[r][i1] + wc[2]*hist[r][i2] + wc[3]*hist[r][3 + t]);
            vals[r] = v;
            sq += v * v;
        }
        if (h < 32) {
            float inv = rsqrtf(bcast0_f32(warp_reduce_sum(sq)) + eps);
            #pragma unroll
            for (int r = 0; r < 4; ++r) conv_out[(uint64_t)t * 8192 + base + r * 32 + lane] = vals[r] * inv;
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) conv_out[(uint64_t)t * 8192 + base + r * 32 + lane] = vals[r];
            if (lane == 0) {
                int hv = h - 32;
                const float* bat = ba + (uint64_t)t * 64;
                beta_out[t * 32 + hv] = sigmoidf(bat[hv]);
                g_out[t * 32 + hv] = softplusf(bat[32 + hv] + dt_bias[hv]) * ssm_a[hv];
            }
        }
    }
}

// Rollback-safe GDN recurrence verify for B=1..8 tokens (linear chains AND up to 3-fork trees!)
// Uses 6 KiB per-thread LDS s_fork[3][4][128] ONLY on tree branch points (ZERO overhead on linear chains!)
extern "C" __global__ void gdn_step_verify_f32_b(const float* __restrict__ conv_out, // [B, 8192]
                                                 const float* __restrict__ g_in,     // [B, 32]
                                                 const float* __restrict__ beta_in,  // [B, 32]
                                                 const float* __restrict__ state,    // [32, 128, 128] read-only!
                                                 const BatchParams* __restrict__ bp,
                                                 float* __restrict__ out) {          // [B, 4096]
    const int h_v = blockIdx_x;
    const int h_k = h_v & 15;
    const int col = blockIdx_y * 4 + (threadIdx_x >> 5);
    const int lane = threadIdx_x & 31;
    const int tid = threadIdx_x;
    const int B = bp->B;

    __shared__ float s_fork[4][4][128]; // 8 KiB LDS (each thread owns its own tid -> ZERO barriers!)

    const float* s_col = state + ((uint64_t)h_v * 128ULL + (uint64_t)col) * 128ULL;
    float s0 = s_col[lane], s1 = s_col[lane + 32], s2 = s_col[lane + 64], s3 = s_col[lane + 96];

    for (int t = 0; t < B; ++t) {
        int ld = (int)bp->gdn_load_slot[t];
        if (ld >= 0) {
            s0 = s_fork[ld][0][tid]; s1 = s_fork[ld][1][tid];
            s2 = s_fork[ld][2][tid]; s3 = s_fork[ld][3][tid];
        }
        const float* ct = conv_out + (uint64_t)t * 8192;
        const float* q_ptr = ct + h_k * 128;
        const float* k_ptr = ct + (16 + h_k) * 128;
        const float  v_col = ct[32 * 128 + h_v * 128 + col];
        const float g_val = expf(g_in[t * 32 + h_v]);
        const float b_val = beta_in[t * 32 + h_v];

        float k0 = k_ptr[lane], k1 = k_ptr[lane+32], k2 = k_ptr[lane+64], k3 = k_ptr[lane+96];
        float kv_col = bcast0_f32(warp_reduce_sum(s0*k0 + s1*k1 + s2*k2 + s3*k3));
        float delta = (v_col - g_val * kv_col) * b_val;
        s0 = g_val*s0 + k0*delta; s1 = g_val*s1 + k1*delta;
        s2 = g_val*s2 + k2*delta; s3 = g_val*s3 + k3*delta;

        float q0 = q_ptr[lane], q1 = q_ptr[lane+32], q2 = q_ptr[lane+64], q3 = q_ptr[lane+96];
        float attn = warp_reduce_sum(s0*q0 + s1*q1 + s2*q2 + s3*q3);
        if (lane == 0) out[(uint64_t)t * 4096 + h_v * 128 + col] = attn * 0.08838834764831845f;

        int sv = (int)bp->gdn_save_slot[t];
        if (sv >= 0) {
            s_fork[sv][0][tid] = s0; s_fork[sv][1][tid] = s1;
            s_fork[sv][2][tid] = s2; s_fork[sv][3][tid] = s3;
        }
    }
}

// Single-launch commit for ALL 30 GDN layers at once! Advances winning path bp->win_slot[0..n_acc-1]!
extern "C" __global__ void gdn_commit_all_states(float* __restrict__ all_states,     // [30, 32, 128, 128]
                                                 const float* __restrict__ all_pend_conv_out, // [30, MAX_B, 8192]
                                                 const float* __restrict__ all_pend_g,        // [30, MAX_B, 32]
                                                 const float* __restrict__ all_pend_beta,     // [30, MAX_B, 32]
                                                 const BatchParams* __restrict__ bp) {
    const int ri = blockIdx_z; // 0..29
    const int h_v = blockIdx_x;
    const int h_k = h_v & 15;
    const int col = blockIdx_y * 4 + (threadIdx_x >> 5);
    const int lane = threadIdx_x & 31;
    const int n_acc = bp->n_acc;

    float* s_col = all_states + (((uint64_t)ri * 32ULL + (uint64_t)h_v) * 128ULL + (uint64_t)col) * 128ULL;
    float s0 = s_col[lane], s1 = s_col[lane + 32], s2 = s_col[lane + 64], s3 = s_col[lane + 96];

    const float* l_conv = all_pend_conv_out + (uint64_t)ri * (MAX_B * 8192ULL);
    const float* l_g    = all_pend_g        + (uint64_t)ri * (MAX_B * 32ULL);
    const float* l_b    = all_pend_beta     + (uint64_t)ri * (MAX_B * 32ULL);

    for (int t = 0; t < n_acc; ++t) {
        int slot = bp->win_slot[t];
        const float* ct = l_conv + (uint64_t)slot * 8192;
        const float* k_ptr = ct + (16 + h_k) * 128;
        const float  v_col = ct[32 * 128 + h_v * 128 + col];
        const float g_val = expf(l_g[slot * 32 + h_v]);
        const float b_val = l_b[slot * 32 + h_v];
        float k0 = k_ptr[lane], k1 = k_ptr[lane+32], k2 = k_ptr[lane+64], k3 = k_ptr[lane+96];
        float kv_col = bcast0_f32(warp_reduce_sum(s0*k0 + s1*k1 + s2*k2 + s3*k3));
        float delta = (v_col - g_val * kv_col) * b_val;
        s0 = g_val*s0 + k0*delta; s1 = g_val*s1 + k1*delta;
        s2 = g_val*s2 + k2*delta; s3 = g_val*s3 + k3*delta;
    }
    s_col[lane] = s0; s_col[lane + 32] = s1; s_col[lane + 64] = s2; s_col[lane + 96] = s3;
}

extern "C" __global__ void gdn_commit_all_convs(float* __restrict__ all_conv_states, // [30, 3, 8192]
                                                const float* __restrict__ all_pend_qkv, // [30, MAX_B, 8192]
                                                const BatchParams* __restrict__ bp) {
    int ri = blockIdx_y;
    int c = blockIdx_x * blockDim_x + threadIdx_x;
    if (c >= 8192) return;
    int n_acc = bp->n_acc;
    float* cs = all_conv_states + (uint64_t)ri * (3ULL * 8192ULL);
    const float* pq = all_pend_qkv + (uint64_t)ri * (MAX_B * 8192ULL);
    float buf[3 + MAX_B];
    buf[0] = cs[0 * 8192 + c]; buf[1] = cs[1 * 8192 + c]; buf[2] = cs[2 * 8192 + c];
    for (int t = 0; t < n_acc; ++t) buf[3 + t] = pq[(uint64_t)bp->win_slot[t] * 8192 + c];
    cs[0 * 8192 + c] = buf[n_acc + 0];
    cs[1 * 8192 + c] = buf[n_acc + 1];
    cs[2 * 8192 + c] = buf[n_acc + 2];
}

// Fused GDN Norm + Sigmoid Gate + Direct Q8_1 Quantization (eliminates 30 quantize_f32_to_q8_1_b launches!)
extern "C" __global__ void gdn_norm_sigmoid_gate_b(const float* __restrict__ in_out, // [B, 4096]
                                                   const float* __restrict__ w_norm,
                                                   const float* __restrict__ qkvz,   // [B, 12288] (z at +8192)
                                                   const BatchParams* __restrict__ bp,
                                                   Q8_1_Blk* __restrict__ out_xq,    // [B, 128]
                                                   float eps) {
    int t = blockIdx_y;
    if (t >= bp->B) return;
    int h = blockIdx_x;
    int lane = threadIdx_x & 31;
    const float* xh = in_out + (uint64_t)t * 4096 + h * 128;
    const float* zh = qkvz   + (uint64_t)t * 12288 + 8192 + h * 128;
    Q8_1_Blk* qh = out_xq + (uint64_t)t * 128 + h * 4;
    float x0 = xh[lane], x1 = xh[lane+32], x2 = xh[lane+64], x3 = xh[lane+96];
    float inv = rsqrtf(bcast0_f32(warp_reduce_sum(x0*x0 + x1*x1 + x2*x2 + x3*x3)) * (1.0f/128.0f) + eps);
    pack_q8_1_warp((x0 * inv * w_norm[lane])    * sigmoidf(zh[lane]),    qh + 0, lane);
    pack_q8_1_warp((x1 * inv * w_norm[lane+32]) * sigmoidf(zh[lane+32]), qh + 1, lane);
    pack_q8_1_warp((x2 * inv * w_norm[lane+64]) * sigmoidf(zh[lane+64]), qh + 2, lane);
    pack_q8_1_warp((x3 * inv * w_norm[lane+96]) * sigmoidf(zh[lane+96]), qh + 3, lane);
}

// ============================================================================
// 4. Batched Full GQA Attention + Sparse Indexer (B=1..5)
// ============================================================================
extern "C" __global__ void attn_qkv_q8_b(const uint8_t* __restrict__ W_q,
                                         const uint8_t* __restrict__ W_k,
                                         const uint8_t* __restrict__ W_v,
                                         const Q8_1_Blk* __restrict__ xq, // [B, 2048/32]
                                         const BatchParams* __restrict__ bp,
                                         float* __restrict__ y_q,         // [B, 8192]
                                         float* __restrict__ y_k,         // [B, 512]
                                         float* __restrict__ y_v,         // [B, 512]
                                         int K, int Mq, int Mk, int Mv) {
    int r0 = ((blockIdx_x * (blockDim_x >> 5)) + (threadIdx_x >> 5)) << 1;
    int lane = threadIdx_x & 31;
    int B = bp->B;
    uint64_t rb = (uint64_t)(K >> 5) * 34ULL;
    float v0[MAX_B], v1[MAX_B];
    if (r0 < Mq) {
        dot_q8_0_q8_1_2rows_b(W_q + (uint64_t)r0 * rb, W_q + (uint64_t)(r0 + 1) * rb, xq, K, B, lane, v0, v1);
        if (lane == 0) for (int t = 0; t < B; ++t) { y_q[(uint64_t)t * Mq + r0] = v0[t]; y_q[(uint64_t)t * Mq + r0 + 1] = v1[t]; }
    } else if (r0 < Mq + Mk) {
        int r = r0 - Mq;
        dot_q8_0_q8_1_2rows_b(W_k + (uint64_t)r * rb, W_k + (uint64_t)(r + 1) * rb, xq, K, B, lane, v0, v1);
        if (lane == 0) for (int t = 0; t < B; ++t) { y_k[(uint64_t)t * Mk + r] = v0[t]; y_k[(uint64_t)t * Mk + r + 1] = v1[t]; }
    } else if (r0 < Mq + Mk + Mv) {
        int r = r0 - Mq - Mk;
        dot_q8_0_q8_1_2rows_b(W_v + (uint64_t)r * rb, W_v + (uint64_t)(r + 1) * rb, xq, K, B, lane, v0, v1);
        if (lane == 0) for (int t = 0; t < B; ++t) { y_v[(uint64_t)t * Mv + r] = v0[t]; y_v[(uint64_t)t * Mv + r + 1] = v1[t]; }
    }
}

extern "C" __global__ void gemm_bf16_cond_b(const uint16_t* __restrict__ W,
                                            const float* __restrict__ x, // [B, K]
                                            const BatchParams* __restrict__ bp,
                                            float* __restrict__ y,       // [B, M]
                                            int K, int M, int only_when_sparse) {
    if (only_when_sparse && !bp->use_sparse) return;
    int warp = (blockIdx_x * (blockDim_x >> 5)) + (threadIdx_x >> 5);
    if (warp >= M) return;
    int lane = threadIdx_x & 31;
    int B = bp->B;
    const uint32_t* row2 = (const uint32_t*)(W + (uint64_t)warp * (uint64_t)K);
    int K2 = K >> 1;
    if (B == 1) {
        float s0 = 0.0f;
        for (int i = lane; i < K2; i += 32) {
            uint32_t p = row2[i];
            float w0 = bf16_to_f32((uint16_t)(p & 0xFFFFu));
            float w1 = bf16_to_f32((uint16_t)(p >> 16));
            s0 += w0 * x[2 * i] + w1 * x[2 * i + 1];
        }
        s0 = warp_reduce_sum(s0);
        if (lane == 0) y[warp] = s0;
        return;
    }
    const float* x0 = x + 0ULL*K, *x1 = x + 1ULL*K, *x2 = x + 2ULL*K, *x3 = x + 3ULL*K;
    const float* x4 = x + 4ULL*K, *x5 = x + 5ULL*K, *x6 = x + 6ULL*K, *x7 = x + 7ULL*K;
    float s0=0, s1=0, s2=0, s3=0, s4=0, s5=0, s6=0, s7=0;
    for (int i = lane; i < K2; i += 32) {
        uint32_t p = row2[i];
        float w0 = bf16_to_f32((uint16_t)(p & 0xFFFFu));
        float w1 = bf16_to_f32((uint16_t)(p >> 16));
        int j0 = 2 * i, j1 = j0 + 1;
        s0 += w0 * x0[j0] + w1 * x0[j1]; s1 += w0 * x1[j0] + w1 * x1[j1];
        s2 += w0 * x2[j0] + w1 * x2[j1]; s3 += w0 * x3[j0] + w1 * x3[j1];
        s4 += w0 * x4[j0] + w1 * x4[j1]; s5 += w0 * x5[j0] + w1 * x5[j1];
        s6 += w0 * x6[j0] + w1 * x6[j1]; s7 += w0 * x7[j0] + w1 * x7[j1];
    }
    s0 = warp_reduce_sum(s0); s1 = warp_reduce_sum(s1); s2 = warp_reduce_sum(s2); s3 = warp_reduce_sum(s3);
    s4 = warp_reduce_sum(s4); s5 = warp_reduce_sum(s5); s6 = warp_reduce_sum(s6); s7 = warp_reduce_sum(s7);
    if (lane == 0) {
        y[0ULL * M + warp] = s0;
        if (1 < B) y[1ULL * M + warp] = s1; if (2 < B) y[2ULL * M + warp] = s2;
        if (3 < B) y[3ULL * M + warp] = s3; if (4 < B) y[4ULL * M + warp] = s4;
        if (5 < B) y[5ULL * M + warp] = s5; if (6 < B) y[6ULL * M + warp] = s6;
        if (7 < B) y[7ULL * M + warp] = s7;
    }
}

extern "C" __global__ void attn_q_norm_rope_b(const float* __restrict__ q_full, // [B, 8192]
                                              const float* __restrict__ q_norm_w,
                                              const BatchParams* __restrict__ bp,
                                              float* __restrict__ q_out,        // [B, 4096]
                                              float* __restrict__ gate_out,     // [B, 4096]
                                              int n_head, float rope_base, float eps) {
    int t = blockIdx_y;
    if (t >= bp->B) return;
    int h = blockIdx_x;
    int lane = threadIdx_x & 31;
    int pos = bp->pos0 + bp->pos_off[t];
    const float* src_q = q_full + (uint64_t)t * 8192 + h * 512;
    const float* src_g = src_q + 256;
    float* dq = q_out    + (uint64_t)t * 4096 + h * 256;
    float* dg = gate_out + (uint64_t)t * 4096 + h * 256;
    float sq = 0.0f;
    #pragma unroll
    for (int i = lane; i < 256; i += 32) { float v = src_q[i]; sq += v*v; dg[i] = src_g[i]; }
    float inv = rsqrtf(bcast0_f32(warp_reduce_sum(sq)) * (1.0f/256.0f) + eps);
    float x0 = src_q[lane]*inv*q_norm_w[lane], x1 = src_q[lane+32]*inv*q_norm_w[lane+32];
    float theta = (float)pos * __ocml_pow_f32(rope_base, -2.0f * (float)lane / 64.0f);
    float ct = cosf(theta), st = sinf(theta);
    dq[lane] = x0*ct - x1*st; dq[lane+32] = x0*st + x1*ct;
    #pragma unroll
    for (int i = 64 + lane; i < 256; i += 32) dq[i] = src_q[i] * inv * q_norm_w[i];
}

__device__ __forceinline__ void store_q8_group32(float v, int8_t* q_dst, uint16_t* sc_dst, int lane) {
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

extern "C" __global__ void attn_kv_norm_rope_store_b(const float* __restrict__ k_in, // [B, 512]
                                                     const float* __restrict__ v_in, // [B, 512]
                                                     const float* __restrict__ k_norm_w,
                                                     const BatchParams* __restrict__ bp,
                                                     uint16_t* __restrict__ k_cache,
                                                     uint16_t* __restrict__ v_cache,
                                                     int n_head_kv, float rope_base, float eps) {
    int t = blockIdx_y;
    if (t >= bp->B) return;
    int h = blockIdx_x;
    int lane = threadIdx_x & 31;
    int slot_pos = bp->pos0 + t;
    int rope_pos = bp->pos0 + bp->pos_off[t];
    const float* sk = k_in + (uint64_t)t * 512 + h * 256;
    const float* sv = v_in + (uint64_t)t * 512 + h * 256;
    float sq = 0.0f;
    #pragma unroll
    for (int i = lane; i < 256; i += 32) { float v = sk[i]; sq += v*v; }
    float inv = rsqrtf(bcast0_f32(warp_reduce_sum(sq)) * (1.0f/256.0f) + eps);
    float x0 = sk[lane]*inv*k_norm_w[lane], x1 = sk[lane+32]*inv*k_norm_w[lane+32];
    float theta = (float)rope_pos * __ocml_pow_f32(rope_base, -2.0f * (float)lane / 64.0f);
    float ct = cosf(theta), st = sinf(theta);
    float k0 = x0*ct - x1*st, k1 = x0*st + x1*ct;
    if (!bp->kv_q8) {
        uint16_t* dk = k_cache + ((uint64_t)slot_pos * n_head_kv + h) * 256ULL;
        uint16_t* dv = v_cache + ((uint64_t)slot_pos * n_head_kv + h) * 256ULL;
        #pragma unroll
        for (int i = lane; i < 256; i += 32) dv[i] = f32_to_f16(sv[i]);
        dk[lane] = f32_to_f16(k0); dk[lane+32] = f32_to_f16(k1);
        #pragma unroll
        for (int i = 64 + lane; i < 256; i += 32) dk[i] = f32_to_f16(sk[i] * inv * k_norm_w[i]);
    } else {
        uint8_t* dk = (uint8_t*)k_cache + ((uint64_t)slot_pos * n_head_kv + h) * 272ULL;
        uint8_t* dv = (uint8_t*)v_cache + ((uint64_t)slot_pos * n_head_kv + h) * 272ULL;
        store_q8_group32(k0, (int8_t*)(dk + 0),  (uint16_t*)(dk + 256) + 0, lane);
        store_q8_group32(k1, (int8_t*)(dk + 32), (uint16_t*)(dk + 256) + 1, lane);
        #pragma unroll
        for (int g = 2; g < 8; ++g) {
            store_q8_group32(sk[g * 32 + lane] * inv * k_norm_w[g * 32 + lane],
                             (int8_t*)(dk + g * 32), (uint16_t*)(dk + 256) + g, lane);
        }
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            store_q8_group32(sv[g * 32 + lane], (int8_t*)(dv + g * 32), (uint16_t*)(dv + 256) + g, lane);
        }
    }
}

// Store B raw indexer keys and pool any completed 4-token blocks (1 warp, sequential over B<=5)
extern "C" __global__ void indexer_k_store_and_pool_b(const float* __restrict__ k_raw_in, // [B, 128]
                                                      const float* __restrict__ k_norm_w,
                                                      const BatchParams* __restrict__ bp,
                                                      uint16_t* __restrict__ idx_k_raw,
                                                      uint16_t* __restrict__ idx_k_pool,
                                                      float rope_base, float eps) {
    int lane = threadIdx_x & 31;
    int B = bp->B;
    for (int t = 0; t < B; ++t) {
        int pos = bp->pos0 + t;
        const float* kr = k_raw_in + (uint64_t)t * 128;
        uint16_t* raw_dst = idx_k_raw + (uint64_t)pos * 128ULL;
        #pragma unroll
        for (int i = lane; i < 128; i += 32) raw_dst[i] = f32_to_f16(kr[i]);
        if (!bp->is_tree && (((pos + 1) & 3) == 0)) {
            int pool_id = pos >> 2, pos0 = pool_id << 2;
            float mean_v[4], sq = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int i = lane + r * 32;
                float m = 0.25f * (f16_to_f32(idx_k_raw[(uint64_t)(pos0+0)*128ULL + i])
                                 + f16_to_f32(idx_k_raw[(uint64_t)(pos0+1)*128ULL + i])
                                 + f16_to_f32(idx_k_raw[(uint64_t)(pos0+2)*128ULL + i])
                                 + kr[i]);
                mean_v[r] = m; sq += m * m;
            }
            float inv = rsqrtf(bcast0_f32(warp_reduce_sum(sq)) * (1.0f/128.0f) + eps);
            uint16_t* dst = idx_k_pool + (uint64_t)pool_id * 128ULL;
            float x0 = mean_v[0]*inv*k_norm_w[lane], x1 = mean_v[1]*inv*k_norm_w[lane+32];
            float theta = (float)pos0 * __ocml_pow_f32(rope_base, -2.0f * (float)lane / 64.0f);
            float ct = cosf(theta), st = sinf(theta);
            dst[lane] = f32_to_f16(x0*ct - x1*st); dst[lane+32] = f32_to_f16(x0*st + x1*ct);
            dst[lane+64] = f32_to_f16(mean_v[2]*inv*k_norm_w[lane+64]);
            dst[lane+96] = f32_to_f16(mean_v[3]*inv*k_norm_w[lane+96]);
        }
    }
}

extern "C" __global__ void indexer_q_norm_rope_b(float* __restrict__ q_idx, // [B, 512]
                                                 const float* __restrict__ q_norm_w,
                                                 const BatchParams* __restrict__ bp,
                                                 float rope_base, float eps) {
    if (!bp->use_sparse) return;
    int t = blockIdx_y;
    if (t >= bp->B) return;
    int h = blockIdx_x, lane = threadIdx_x & 31, pos = bp->pos0 + bp->pos_off[t];
    float* qh = q_idx + (uint64_t)t * 512 + h * 128;
    float v0 = qh[lane], v1 = qh[lane+32], v2 = qh[lane+64], v3 = qh[lane+96];
    float inv = rsqrtf(bcast0_f32(warp_reduce_sum(v0*v0+v1*v1+v2*v2+v3*v3)) * (1.0f/128.0f) + eps);
    float x0 = v0*inv*q_norm_w[lane], x1 = v1*inv*q_norm_w[lane+32];
    float theta = (float)pos * __ocml_pow_f32(rope_base, -2.0f * (float)lane / 64.0f);
    float ct = cosf(theta), st = sinf(theta);
    qh[lane] = x0*ct - x1*st; qh[lane+32] = x0*st + x1*ct;
    qh[lane+64] = v2*inv*q_norm_w[lane+64]; qh[lane+96] = v3*inv*q_norm_w[lane+96];
}

// Native RDNA 3.5 v_dot2_f32_f16 (__builtin_amdgcn_fdot2) 16-lane Half-Warp Pool Scorer!
// ZERO f16_to_f32 conversions, 1 KiB LDS (f16x2), 4 fdot2 per head -> ~190 GB/s DRAM floor!
// Grid = (256, MAX_VERIFY_B), Block = 128
extern "C" __global__ void indexer_score_pools_b(const float* __restrict__ q_idx, // [B, 512]
                                                 const uint16_t* __restrict__ idx_k_pool,
                                                 const BatchParams* __restrict__ bp,
                                                 float* __restrict__ scores,      // [B, score_stride]
                                                 int score_stride) {
    if (!bp->use_sparse) return;
    int t = blockIdx_y;
    if (t >= bp->B) return;
    int np = bp->is_tree ? (bp->pos0 >> 2) : ((bp->pos0 + t + 1) >> 2);
    int tid = threadIdx_x;
    __shared__ f16x2_t s_q2[256]; // 1 KiB LDS: 512 f16s packed as 256 f16x2!
    const float* qt = q_idx + (uint64_t)t * 512;
    for (int i = tid; i < 256; i += blockDim_x) {
        f16x2_t p = { (_Float16)qt[2 * i], (_Float16)qt[2 * i + 1] };
        s_q2[i] = p;
    }
    __syncthreads();

    int sub_id = blockIdx_x * (blockDim_x >> 4) + (tid >> 4);
    int n_subs = gridDim_x * (blockDim_x >> 4);
    int lane = tid & 31, sub_l = tid & 15; // 16 lanes x 4 f16x2 = 128 f16s = 256 bytes/pool!
    int pair_off = sub_l << 2;             // 0, 4, 8, ..., 60 (in f16x2 units)
    float* st = scores + (uint64_t)t * score_stride;

    for (int p = sub_id; p < np; p += n_subs) {
        const f16x2_t* kp2 = (const f16x2_t*)(idx_k_pool + (uint64_t)p * 128ULL) + pair_off;
        f16x2_t k0 = kp2[0], k1 = kp2[1], k2 = kp2[2], k3 = kp2[3];
        float tot = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const f16x2_t* qh = s_q2 + h * 64 + pair_off;
            float acc = 0.0f;
            acc = __builtin_amdgcn_fdot2(qh[0], k0, acc, false);
            acc = __builtin_amdgcn_fdot2(qh[1], k1, acc, false);
            acc = __builtin_amdgcn_fdot2(qh[2], k2, acc, false);
            acc = __builtin_amdgcn_fdot2(qh[3], k3, acc, false);
            float s = subwarp16_reduce_sum(acc, lane);
            if (sub_l == 0 && s > 0.0f) tot += s;
        }
        if (sub_l == 0) st[p] = tot * 0.08838834764831845f;
    }
}

// Fast 100%-deterministic 2-pass 4096-bin (bits>>19) Top-512 selector + LDS Bitonic Sort (ascending kv_pos!)
__device__ __forceinline__ void select_top512_2pass(const float* __restrict__ st, int n_pool, int k_select, int* __restrict__ out) {
    __shared__ uint32_t s_hist[4096]; // 16 KiB LDS (reused as s_tie_bits[2048] + s_tie_idx[2048] in Pass 2!)
    __shared__ int s_out[512];        // 2 KiB LDS for exact ascending Bitonic Sort!
    __shared__ uint32_t s_chunk[8], s_thresh_bkt, s_out_cnt, s_tie_cnt;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;

    for (int i = tid; i < 4096; i += 256) s_hist[i] = 0u;
    if (tid == 0) { s_out_cnt = 0u; s_tie_cnt = 0u; }
    __syncthreads();

    // Pass 1: 12-bit positive-float histogram (skipping bits == 0 eliminates 80% zero-bin atomic storm!)
    for (int i = tid; i < n_pool; i += 256) {
        uint32_t bits = __builtin_bit_cast(uint32_t, st[i]);
        if (bits > 0u) __atomic_fetch_add(&s_hist[bits >> 19], 1u, __ATOMIC_RELAXED);
    }
    __syncthreads();

    // Parallel chunk sums (8 warps x 512 bins each)
    uint32_t csum = 0u;
    for (int b = wid * 512 + lane; b < (wid + 1) * 512; b += 32) csum += s_hist[b];
    csum = (uint32_t)warp_reduce_sum((float)csum);
    if (lane == 0) s_chunk[wid] = csum;
    __syncthreads();

    if (tid == 0) {
        uint32_t rem = (uint32_t)k_select;
        uint32_t tb = 0u;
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
        s_thresh_bkt = tb;
    }
    __syncthreads();

    uint32_t tb = s_thresh_bkt;
    uint32_t* s_tie_bits = s_hist;        // [0..2047]
    uint32_t* s_tie_idx  = s_hist + 2048; // [2048..4095]

    // Pass 2: collect strictly-above-threshold into s_out + non-zero tie-bucket items into s_tie
    for (int i = tid; i < n_pool; i += 256) {
        uint32_t bits = __builtin_bit_cast(uint32_t, st[i]);
        uint32_t bkt = bits >> 19;
        if (bkt > tb) {
            uint32_t slot = __atomic_fetch_add(&s_out_cnt, 1u, __ATOMIC_RELAXED);
            if (slot < 512u) s_out[slot] = i;
        } else if (bkt == tb && bits > 0u) {
            uint32_t ts = __atomic_fetch_add(&s_tie_cnt, 1u, __ATOMIC_RELAXED);
            if (ts < 2048u) { s_tie_bits[ts] = bits; s_tie_idx[ts] = (uint32_t)i; }
        }
    }
    __syncthreads();

    // Deterministic fill from tie bucket + deterministic most-recent zero-score fill if needed
    uint32_t cur_cnt = s_out_cnt;
    if (cur_cnt > 512u) cur_cnt = 512u;
    uint32_t n_ties = s_tie_cnt;
    if (n_ties > 2048u) n_ties = 2048u;
    if (cur_cnt < (uint32_t)k_select) {
        uint32_t need = (uint32_t)k_select - cur_cnt;
        if (n_ties > 0u) {
            if (n_ties <= need) {
                for (uint32_t k = tid; k < n_ties; k += 256) s_out[cur_cnt + k] = (int)s_tie_idx[k];
                cur_cnt += n_ties;
            } else {
                // Deterministic exact 32-bit tie break on (bits, idx)
                if (tid == 0) {
                    for (uint32_t k = 0; k < need; ++k) {
                        uint32_t best_j = 0, best_b = 0, best_i = 0;
                        for (uint32_t j = 0; j < n_ties; ++j) {
                            uint32_t bb = s_tie_bits[j], ii = s_tie_idx[j];
                            if (bb > best_b || (bb == best_b && ii > best_i)) { best_b = bb; best_i = ii; best_j = j; }
                        }
                        s_out[cur_cnt++] = (int)best_i;
                        s_tie_bits[best_j] = 0u;
                        s_tie_idx[best_j] = 0u;
                    }
                }
                cur_cnt = (uint32_t)k_select;
            }
        }
        if (cur_cnt < (uint32_t)k_select) {
            if (tid == 0) {
                for (int i = n_pool - 1; i >= 0 && cur_cnt < (uint32_t)k_select; --i) {
                    if (__builtin_bit_cast(uint32_t, st[i]) == 0u) s_out[cur_cnt++] = i;
                }
            }
        }
    }
    __syncthreads();

    // 9-stage parallel LDS Bitonic Sort (512 ints -> ascending kv_pos order, ~2 us, 100% deterministic!)
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int low = tid & (j - 1);
            int idx1 = ((tid - low) << 1) + low;
            int idx2 = idx1 + j;
            int a = s_out[idx1], b = s_out[idx2];
            bool asc = ((idx1 & k) == 0);
            if ((a > b) == asc) { s_out[idx1] = b; s_out[idx2] = a; }
            __syncthreads();
        }
    }
    out[tid] = s_out[tid];
    out[tid + 256] = s_out[tid + 256];
}

extern "C" __global__ void indexer_select_top512_b(const float* __restrict__ scores,
                                                   const BatchParams* __restrict__ bp,
                                                   int* __restrict__ top_pools, // [B, 512]
                                                   int score_stride) {
    if (!bp->use_sparse) return;
    int t = blockIdx_x;
    if (t >= bp->B) return;
    int n_pool = bp->is_tree ? (bp->pos0 >> 2) : ((bp->pos0 + t + 1) >> 2);
    if (n_pool <= 512) return;
    select_top512_2pass(scores + (uint64_t)t * score_stride, n_pool, 512, top_pools + (uint64_t)t * 512);
}

// Fused 8-Q-heads-per-KV-head 16-Split Sparse GQA Attention!
// Grid = (2 KV heads, 16 KV splits, B tokens) = 160 WGs (4 WGs/CU!), uint16 LDS (4 KiB), f16x2 coalesced loads!
extern "C" __global__ void sparse_gqa_split_b(const float* __restrict__ q_all,    // [B, 4096]
                                              const uint16_t* __restrict__ k_cache,
                                              const uint16_t* __restrict__ v_cache,
                                              const int* __restrict__ top_pools,  // [B, 512]
                                              const BatchParams* __restrict__ bp,
                                              float* __restrict__ sp_m,           // [B, 16, 16]
                                              float* __restrict__ sp_l,           // [B, 16, 16]
                                              float* __restrict__ sp_o) {         // [B, 16, 16, 256]
    int t = blockIdx_z;
    if (t >= bp->B) return;
    const int hk = blockIdx_x; // 0..1
    const int sp = blockIdx_y; // 0..15
    const int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    const int hq = hk * 8 + wid;

    const float* qh = q_all + (uint64_t)t * 4096 + hq * 256;
    float qreg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) qreg[r] = qh[r * 32 + lane];

    const int is_tree = bp->is_tree;
    const int pos0 = bp->pos0;
    const uint32_t amask = bp->anc_mask[t];
    const int seq_len = is_tree ? (pos0 + bp->B) : (pos0 + t + 1);
    const int n_pool = is_tree ? (pos0 >> 2) : (seq_len >> 2);
    const int use_sparse = (n_pool > 512) ? 1 : 0;
    const int n_top_pools = 512;
    const int* tp = top_pools + (uint64_t)t * 512;
    const int tail_start = is_tree ? (pos0 & ~3) : (seq_len - (seq_len & 3));
    const int n_tail = seq_len - tail_start;
    const int total_items = use_sparse ? (n_top_pools * 4 + n_tail) : seq_len;

    __shared__ uint16_t s_k[4][256];
    __shared__ uint16_t s_v[4][256];
    __shared__ int s_kv_ok[4];
    int is_v = tid >> 7;       // 0 = threads 0..127 load K, 1 = threads 128..255 load V
    int pair = tid & 127;      // 128 pairs of f16 = 256 dims via 32-bit coalesced load!

    float m_val = -1e30f, l_val = 0.0f;
    float acc[8] = {0,0,0,0,0,0,0,0};

    // 16 splits x 4 contiguous tokens = stride 64! (Only 32 iterations at 135K!)
    for (int base = 0; base < total_items; base += 64) {
        int idx0 = base + sp * 4;
        if (idx0 >= total_items) break;
        int n_valid = total_items - idx0;
        if (n_valid > 4) n_valid = 4;
        int pool_base = (use_sparse && idx0 < n_top_pools * 4) ? (tp[idx0 >> 2] << 2) : 0;
        const uint16_t* src_cache = is_v ? v_cache : k_cache;
        uint32_t* dst_lds = (uint32_t*)(is_v ? &s_v[0][0] : &s_k[0][0]);
        uint16_t* dst_lds16 = is_v ? &s_v[0][0] : &s_k[0][0];
        const int kv_q8 = bp->kv_q8;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < n_valid) {
                int idx = idx0 + c;
                int kv_pos = !use_sparse ? idx : (idx < n_top_pools * 4 ? (pool_base + c) : (tail_start + idx - n_top_pools * 4));
                if (!kv_q8) {
                    const uint32_t* kv2 = (const uint32_t*)(src_cache + ((uint64_t)kv_pos * 2ULL + (uint64_t)hk) * 256ULL);
                    dst_lds[c * 128 + pair] = kv2[pair];
                } else {
                    const uint8_t* row = (const uint8_t*)src_cache + ((uint64_t)kv_pos * 2ULL + (uint64_t)hk) * 272ULL;
                    float sc = f16_to_f32(*(const uint16_t*)(row + 256 + ((pair >> 4) << 1)));
                    uint16_t q2 = *(const uint16_t*)(row + (pair << 1));
                    dst_lds16[c * 256 + (pair << 1) + 0] = f32_to_f16(sc * (float)(int8_t)(q2 & 0xFFu));
                    dst_lds16[c * 256 + (pair << 1) + 1] = f32_to_f16(sc * (float)(int8_t)(q2 >> 8));
                }
                if (tid == 0) {
                    s_kv_ok[c] = (!is_tree || kv_pos < pos0) ? 1 : (((amask >> (kv_pos - pos0)) & 1u) ? 1 : 0);
                }
            } else if (tid == 0) {
                s_kv_ok[c] = 0;
            }
        }
        __syncthreads();
        for (int c = 0; c < n_valid; ++c) {
            if (!s_kv_ok[c]) continue;
            float dot = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) dot += qreg[r] * f16_to_f32(s_k[c][r * 32 + lane]);
            float score = bcast0_f32(warp_reduce_sum(dot)) * 0.0625f;
            float m_new = (score > m_val) ? score : m_val;
            float alpha = expf(m_val - m_new), beta = expf(score - m_new);
            l_val = l_val * alpha + beta;
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] = acc[r] * alpha + beta * f16_to_f32(s_v[c][r * 32 + lane]);
            m_val = m_new;
        }
        __syncthreads();
    }

    int meta_idx = ((t * 16 + hq) * 16) + sp;
    if (lane == 0) { sp_m[meta_idx] = m_val; sp_l[meta_idx] = l_val; }
    float* out_sp = sp_o + (uint64_t)meta_idx * 256ULL;
    #pragma unroll
    for (int r = 0; r < 8; ++r) out_sp[r * 32 + lane] = acc[r];
}

// Compact winning tree path into contiguous KV/idx_raw slots + rebuild newly completed idx_k_pool buckets!
// Zero cost when bp->is_tree == 0! Grid = (1, 1, 1), Block = 256 per QSA layer (~1.5 us/layer!)
extern "C" __global__ void kv_tree_commit_layer(uint16_t* __restrict__ k_cache,
                                                uint16_t* __restrict__ v_cache,
                                                uint16_t* __restrict__ idx_k_raw,
                                                uint16_t* __restrict__ idx_k_pool,
                                                const float* __restrict__ k_norm_w,
                                                const BatchParams* __restrict__ bp,
                                                float rope_base, float eps) {
    if (!bp->is_tree) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int pos0 = bp->pos0, n_acc = bp->n_acc;

    // 1. Safe in-place compaction (win_slot[i] >= i always since parent < child!)
    const int kv_q8 = bp->kv_q8;
    for (int i = 0; i < n_acc; ++i) {
        int src = bp->win_slot[i];
        if (src != i) {
            if (!kv_q8) {
                uint64_t d_kv = (uint64_t)(pos0 + i) * 512ULL;
                uint64_t s_kv = (uint64_t)(pos0 + src) * 512ULL;
                k_cache[d_kv + tid]       = k_cache[s_kv + tid];
                k_cache[d_kv + 256 + tid] = k_cache[s_kv + 256 + tid];
                v_cache[d_kv + tid]       = v_cache[s_kv + tid];
                v_cache[d_kv + 256 + tid] = v_cache[s_kv + 256 + tid];
            } else {
                uint64_t d_kv = (uint64_t)(pos0 + i) * 272ULL; // 544 bytes = 272 uint16_t
                uint64_t s_kv = (uint64_t)(pos0 + src) * 272ULL;
                k_cache[d_kv + tid] = k_cache[s_kv + tid];
                v_cache[d_kv + tid] = v_cache[s_kv + tid];
                if (tid < 16) {
                    k_cache[d_kv + 256 + tid] = k_cache[s_kv + 256 + tid];
                    v_cache[d_kv + 256 + tid] = v_cache[s_kv + 256 + tid];
                }
            }
            if (tid < 128) {
                idx_k_raw[(uint64_t)(pos0 + i) * 128ULL + tid] = idx_k_raw[(uint64_t)(pos0 + src) * 128ULL + tid];
            }
        }
        __syncthreads();
    }

    // 2. Rebuild any 4-token indexer pools completed in [pos0 .. pos0 + n_acc - 1]
    if (wid == 0) {
        int fp0 = pos0 >> 2;
        int lp1 = (pos0 + n_acc) >> 2;
        for (int pool_id = fp0; pool_id < lp1; ++pool_id) {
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
            dst[lane]    = f32_to_f16(x0*ct - x1*st);
            dst[lane+32] = f32_to_f16(x0*st + x1*ct);
            dst[lane+64] = f32_to_f16(mean_v[2]*inv*k_norm_w[lane+64]);
            dst[lane+96] = f32_to_f16(mean_v[3]*inv*k_norm_w[lane+96]);
        }
    }
}

// Merge 16 KV splits + Sigmoid Gate + Direct Q8_1 Quantization (eliminates 10 quantize launches!)
// Grid = (16 heads, B tokens), Block = 256 (8 warps = 8 Q8_1 blocks per head!)
extern "C" __global__ void sparse_gqa_merge_b(const float* __restrict__ sp_m,
                                              const float* __restrict__ sp_l,
                                              const float* __restrict__ sp_o,
                                              const float* __restrict__ gate_all,
                                              const BatchParams* __restrict__ bp,
                                              Q8_1_Blk* __restrict__ out_xq) {
    int t = blockIdx_y;
    if (t >= bp->B) return;
    int hq = blockIdx_x, tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int base = (t * 16 + hq) * 16;
    float mg = -1e30f;
    float ml[16], ll[16];
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
        ml[s] = sp_m[base + s];
        ll[s] = sp_l[base + s];
        if (ml[s] > mg) mg = ml[s];
    }
    float lg = 0.0f, og = 0.0f;
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
        float e = (ll[s] > 0.0f) ? expf(ml[s] - mg) : 0.0f;
        lg += ll[s] * e;
        og += sp_o[(uint64_t)(base + s) * 256ULL + tid] * e;
    }
    uint64_t oidx = (uint64_t)t * 4096 + hq * 256 + tid;
    float ov = ((lg > 0.0f) ? (og / lg) : 0.0f) * sigmoidf(gate_all[oidx]);
    pack_q8_1_warp(ov, out_xq + (uint64_t)t * 128 + hq * 8 + wid, lane);
}

// ============================================================================
// 5. Batched MoE + Shared Expert + HC Combine (B=1..5)
// ============================================================================
// One-time startup F32 -> FP16 router converter (40 layers x 257 x 2048 -> 42.1 MB, ~0.4 ms!)
// Packs ffn_gate_inp [256, 2048] + ffn_gate_inp_shexp [1, 2048] into ONE contiguous FP16 matrix!
extern "C" __global__ void convert_router_f32_to_f16(const float* __restrict__ W_router,
                                                     const float* __restrict__ W_sh_gate,
                                                     uint16_t* __restrict__ dst_f16,
                                                     int K, int M) {
    int row = blockIdx_x;
    if (row > M) return;
    const float* src = (row < M) ? (W_router + (uint64_t)row * (uint64_t)K) : W_sh_gate;
    uint16_t* dst = dst_f16 + (uint64_t)row * (uint64_t)K;
    for (int i = threadIdx_x; i < K; i += blockDim_x) dst[i] = f32_to_f16(src[i]);
}

// Branchless FP16 MoE Router GEMV + Fused Shared-Expert Gate (2x less DRAM: 84 MB -> 42 MB, native fdot2!)
// Grid = (M + 1 = 257, 1), Block = 128
extern "C" __global__ void moe_router_gemv_f32_b(const uint16_t* __restrict__ W_f16, // [257, 2048] FP16!
                                                 const float* __restrict__ x,        // [B, 2048]
                                                 const BatchParams* __restrict__ bp,
                                                 float* __restrict__ out,            // [B, 256]
                                                 float* __restrict__ sh_gate_out,    // [B]
                                                 int K, int M) {
    int row = blockIdx_x;
    if (row > M) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int B = bp->B;
    const f16x2_t* w2 = (const f16x2_t*)(W_f16 + (uint64_t)row * (uint64_t)K);
    int n4 = K >> 2; // 512 groups of 4 floats (= 2 f16x2 per group -> 4 iters per thread!)
    __shared__ float sw[MAX_B][4];

    if (B == 1) {
        const float4_t* x0 = (const float4_t*)x;
        float s0 = 0.0f;
        for (int i = tid; i < n4; i += 128) {
            f16x2_t wa = w2[2*i], wb = w2[2*i + 1];
            float4_t b = x0[i];
            f16x2_t ba = { (_Float16)b.x, (_Float16)b.y }, bb = { (_Float16)b.z, (_Float16)b.w };
            s0 = __builtin_amdgcn_fdot2(wa, ba, s0, false);
            s0 = __builtin_amdgcn_fdot2(wb, bb, s0, false);
        }
        float ws = warp_reduce_sum(s0);
        if (lane == 0) sw[0][wid] = ws;
        __syncthreads();
        if (tid == 0) {
            float v = sw[0][0] + sw[0][1] + sw[0][2] + sw[0][3];
            if (row < M) out[row] = v; else sh_gate_out[0] = sigmoidf(v);
        }
        return;
    }

    if (B <= 5) {
        const float4_t* x0 = (const float4_t*)(x + 0ULL*K); const float4_t* x1 = (const float4_t*)(x + 1ULL*K);
        const float4_t* x2 = (const float4_t*)(x + 2ULL*K); const float4_t* x3 = (const float4_t*)(x + 3ULL*K);
        const float4_t* x4 = (const float4_t*)(x + 4ULL*K);
        float s0=0, s1=0, s2=0, s3=0, s4=0;
        for (int i = tid; i < n4; i += 128) {
            f16x2_t wa = w2[2*i], wb = w2[2*i + 1];
            float4_t b0 = x0[i]; s0 = __builtin_amdgcn_fdot2(wa, (f16x2_t){(_Float16)b0.x,(_Float16)b0.y}, s0, false); s0 = __builtin_amdgcn_fdot2(wb, (f16x2_t){(_Float16)b0.z,(_Float16)b0.w}, s0, false);
            float4_t b1 = x1[i]; s1 = __builtin_amdgcn_fdot2(wa, (f16x2_t){(_Float16)b1.x,(_Float16)b1.y}, s1, false); s1 = __builtin_amdgcn_fdot2(wb, (f16x2_t){(_Float16)b1.z,(_Float16)b1.w}, s1, false);
            float4_t b2 = x2[i]; s2 = __builtin_amdgcn_fdot2(wa, (f16x2_t){(_Float16)b2.x,(_Float16)b2.y}, s2, false); s2 = __builtin_amdgcn_fdot2(wb, (f16x2_t){(_Float16)b2.z,(_Float16)b2.w}, s2, false);
            float4_t b3 = x3[i]; s3 = __builtin_amdgcn_fdot2(wa, (f16x2_t){(_Float16)b3.x,(_Float16)b3.y}, s3, false); s3 = __builtin_amdgcn_fdot2(wb, (f16x2_t){(_Float16)b3.z,(_Float16)b3.w}, s3, false);
            float4_t b4 = x4[i]; s4 = __builtin_amdgcn_fdot2(wa, (f16x2_t){(_Float16)b4.x,(_Float16)b4.y}, s4, false); s4 = __builtin_amdgcn_fdot2(wb, (f16x2_t){(_Float16)b4.z,(_Float16)b4.w}, s4, false);
        }
        s0 = warp_reduce_sum(s0); s1 = warp_reduce_sum(s1); s2 = warp_reduce_sum(s2); s3 = warp_reduce_sum(s3); s4 = warp_reduce_sum(s4);
        if (lane == 0) { sw[0][wid]=s0; sw[1][wid]=s1; sw[2][wid]=s2; sw[3][wid]=s3; sw[4][wid]=s4; }
        __syncthreads();
        if (tid < B) {
            float v = sw[tid][0] + sw[tid][1] + sw[tid][2] + sw[tid][3];
            if (row < M) out[(uint64_t)tid * M + row] = v;
            else sh_gate_out[tid] = sigmoidf(v);
        }
        return;
    }

    const float4_t* x0 = (const float4_t*)(x + 0ULL*K); const float4_t* x1 = (const float4_t*)(x + 1ULL*K);
    const float4_t* x2 = (const float4_t*)(x + 2ULL*K); const float4_t* x3 = (const float4_t*)(x + 3ULL*K);
    const float4_t* x4 = (const float4_t*)(x + 4ULL*K); const float4_t* x5 = (const float4_t*)(x + 5ULL*K);
    const float4_t* x6 = (const float4_t*)(x + 6ULL*K); const float4_t* x7 = (const float4_t*)(x + 7ULL*K);
    float s0=0, s1=0, s2=0, s3=0, s4=0, s5=0, s6=0, s7=0;
    for (int i = tid; i < n4; i += 128) {
        f16x2_t wa = w2[2*i], wb = w2[2*i + 1];
        float4_t b0 = x0[i]; s0 = __builtin_amdgcn_fdot2(wa, (f16x2_t){(_Float16)b0.x,(_Float16)b0.y}, s0, false); s0 = __builtin_amdgcn_fdot2(wb, (f16x2_t){(_Float16)b0.z,(_Float16)b0.w}, s0, false);
        float4_t b1 = x1[i]; s1 = __builtin_amdgcn_fdot2(wa, (f16x2_t){(_Float16)b1.x,(_Float16)b1.y}, s1, false); s1 = __builtin_amdgcn_fdot2(wb, (f16x2_t){(_Float16)b1.z,(_Float16)b1.w}, s1, false);
        float4_t b2 = x2[i]; s2 = __builtin_amdgcn_fdot2(wa, (f16x2_t){(_Float16)b2.x,(_Float16)b2.y}, s2, false); s2 = __builtin_amdgcn_fdot2(wb, (f16x2_t){(_Float16)b2.z,(_Float16)b2.w}, s2, false);
        float4_t b3 = x3[i]; s3 = __builtin_amdgcn_fdot2(wa, (f16x2_t){(_Float16)b3.x,(_Float16)b3.y}, s3, false); s3 = __builtin_amdgcn_fdot2(wb, (f16x2_t){(_Float16)b3.z,(_Float16)b3.w}, s3, false);
        float4_t b4 = x4[i]; s4 = __builtin_amdgcn_fdot2(wa, (f16x2_t){(_Float16)b4.x,(_Float16)b4.y}, s4, false); s4 = __builtin_amdgcn_fdot2(wb, (f16x2_t){(_Float16)b4.z,(_Float16)b4.w}, s4, false);
        float4_t b5 = x5[i]; s5 = __builtin_amdgcn_fdot2(wa, (f16x2_t){(_Float16)b5.x,(_Float16)b5.y}, s5, false); s5 = __builtin_amdgcn_fdot2(wb, (f16x2_t){(_Float16)b5.z,(_Float16)b5.w}, s5, false);
        float4_t b6 = x6[i]; s6 = __builtin_amdgcn_fdot2(wa, (f16x2_t){(_Float16)b6.x,(_Float16)b6.y}, s6, false); s6 = __builtin_amdgcn_fdot2(wb, (f16x2_t){(_Float16)b6.z,(_Float16)b6.w}, s6, false);
        float4_t b7 = x7[i]; s7 = __builtin_amdgcn_fdot2(wa, (f16x2_t){(_Float16)b7.x,(_Float16)b7.y}, s7, false); s7 = __builtin_amdgcn_fdot2(wb, (f16x2_t){(_Float16)b7.z,(_Float16)b7.w}, s7, false);
    }
    s0 = warp_reduce_sum(s0); s1 = warp_reduce_sum(s1); s2 = warp_reduce_sum(s2); s3 = warp_reduce_sum(s3);
    s4 = warp_reduce_sum(s4); s5 = warp_reduce_sum(s5); s6 = warp_reduce_sum(s6); s7 = warp_reduce_sum(s7);
    if (lane == 0) {
        sw[0][wid]=s0; sw[1][wid]=s1; sw[2][wid]=s2; sw[3][wid]=s3;
        sw[4][wid]=s4; sw[5][wid]=s5; sw[6][wid]=s6; sw[7][wid]=s7;
    }
    __syncthreads();
    if (tid < B) {
        float v = sw[tid][0] + sw[tid][1] + sw[tid][2] + sw[tid][3];
        if (row < M) out[(uint64_t)tid * M + row] = v;
        else sh_gate_out[tid] = sigmoidf(v);
    }
}

// Fused 256-thread Parallel Top-8 + O(1) Bitmap Ascending Expert Deduplication!
// Eliminates 40 kernel launches AND the entire O(N^2) serial sort -> ~15 nanoseconds in LDS!
// Grid = (1, 1), Block = 256 (8 warps: warps 0..B-1 find top-8 in parallel, all 256 threads compact sorted uniq!)
extern "C" __global__ void moe_topk8_and_dedup_b(const float* __restrict__ router_logits, // [B, 256]
                                                 const BatchParams* __restrict__ bp,
                                                 int* __restrict__ top_ids,               // [B, 8]
                                                 float* __restrict__ top_weights,         // [B, 8]
                                                 MoeUniqList* __restrict__ uniq,
                                                 int n_expert) {
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int B = bp->B;

    __shared__ int8_t  s_slot[256][MAX_B];
    __shared__ float   s_wt[256][MAX_B];
    __shared__ int     s_wcnt[8], s_woff[8];

    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) s_slot[tid][t] = -1;
    __syncthreads();

    // 8 warps run parallel Top-8 for tokens 0..B-1 (1 iter for B<=8, 2 iters for B=9..16!)
    for (int t = wid; t < B; t += 8) {
        const float* rl = router_logits + (uint64_t)t * n_expert;
        float vals[8], lmax = -1e30f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) { vals[r] = rl[r*32 + lane]; if (vals[r] > lmax) lmax = vals[r]; }
        float gmax = warp_reduce_max_f32(lmax, lane);
        float lsum = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) { vals[r] = expf(vals[r] - gmax); lsum += vals[r]; }
        float inv_sum = 1.0f / bcast0_f32(warp_reduce_sum(lsum));
        #pragma unroll
        for (int r = 0; r < 8; ++r) vals[r] *= inv_sum;

        float wsum = 0.0f;
        int out_id[8];
        float out_w[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bm = -2.0f;
            int bi = 0;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (vals[r] > bm) { bm = vals[r]; bi = r * 32 + lane; }
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                int src = ((lane + d < 32) ? (lane + d) : lane) << 2;
                float om = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, bm)));
                int   oi = __builtin_amdgcn_ds_bpermute(src, bi);
                if (om > bm || (om == bm && oi < bi)) { bm = om; bi = oi; }
            }
            float win_p = bcast0_f32(bm);
            int   win_i = __builtin_amdgcn_ds_bpermute(0, bi);
            if (lane == 0) { out_id[k] = win_i; out_w[k] = win_p; wsum += win_p; }
            if ((win_i & 31) == lane) vals[win_i >> 5] = -2.0f;
        }
        if (lane == 0) {
            float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.125f;
            int* ti = top_ids + (uint64_t)t * 8;
            float* tw = top_weights + (uint64_t)t * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int eid = out_id[k];
                float w = out_w[k] * inv_w;
                ti[k] = eid; tw[k] = w;
                s_slot[eid][t] = (int8_t)k;
                s_wt[eid][t] = w;
            }
        }
    }
    __syncthreads();

    // All 256 threads compact active experts in STRICTLY ASCENDING exp_id order via wave32 ballot prefix-sum!
    int active = 0;
    for (int t = 0; t < B; ++t) if (s_slot[tid][t] >= 0) active = 1;
    uint32_t wmask = __builtin_amdgcn_ballot_w32(active);
    int wcnt = __builtin_popcount(wmask);
    int rank_in_warp = __builtin_popcount(wmask & ((1u << lane) - 1u));
    if (lane == 0) s_wcnt[wid] = wcnt;
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { s_woff[w] = acc; acc += s_wcnt[w]; }
        uniq->n_uniq = acc;
    }
    __syncthreads();

    if (active) {
        int u = s_woff[wid] + rank_in_warp;
        uniq->exp_id[u] = tid;
        int k = 0;
        for (int t = 0; t < B; ++t) {
            int sl = (int)s_slot[tid][t];
            if (sl >= 0) {
                uniq->act_tok[u][k]  = (int8_t)t;
                uniq->act_slot[u][k] = (int8_t)sl;
                uniq->act_wt[u][k]   = s_wt[tid][t];
                ++k;
            }
        }
        uniq->n_act[u] = (int8_t)k;
    }
}

// Batched Shared Expert Gate+Up+SiLU (loads xq ONCE for BOTH gate & up! Grid=(64,1), Block=256)
extern "C" __global__ void shexp_gate_up_q8_b(const uint8_t* __restrict__ w_gate_sh,
                                              const uint8_t* __restrict__ w_up_sh,
                                              const Q8_1_Blk* __restrict__ xq, // [B, 2048/32]
                                              const BatchParams* __restrict__ bp,
                                              float* __restrict__ shexp_mid,   // [B, 512]
                                              int d_model, int ffn_dim) {
    int row = blockIdx_x * (blockDim_x >> 5) + (threadIdx_x >> 5);
    if (row >= ffn_dim) return;
    int lane = threadIdx_x & 31;
    int B = bp->B;
    uint64_t off = (uint64_t)row * (uint64_t)(d_model >> 5) * 34ULL;
    float g[MAX_B], u[MAX_B];
    dot_q8_0_q8_1_2rows_b(w_gate_sh + off, w_up_sh + off, xq, d_model, B, lane, g, u);
    if (lane == 0) {
        for (int t = 0; t < B; ++t) shexp_mid[(uint64_t)t * ffn_dim + row] = siluf(g[t]) * u[t];
    }
}

// Uniform-lane SGPR FP32 Q4_K / Q5_K / Q6_K MoE helpers (210+ GB/s on gfx1151, ZERO warp divergence!)
// All 32 lanes read 32 consecutive bytes of qs/ql with uniform SGPR scales, reusing weights across NA tokens!
template<int NA>
__device__ __forceinline__ void dot1_q4k_fp32_na(const uint8_t* __restrict__ r,
                                                 const float* __restrict__ x_base,
                                                 const int8_t* tok, const int8_t* slot,
                                                 int K, int lane, float ov[NA]) {
    int nb = K >> 8;
    const float* xp[NA];
    #pragma unroll
    for (int k = 0; k < NA; ++k) {
        int row = slot ? ((int)tok[k] * 8 + (int)slot[k]) : (int)tok[k];
        xp[k] = x_base + (uint64_t)row * (uint64_t)K;
        ov[k] = 0.0f;
    }
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = r + (uint64_t)ib * 144ULL;
        float d = f16_to_f32(*(const uint16_t*)blk);
        float dmin = f16_to_f32(*(const uint16_t*)(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        #pragma unroll
        for (int il = 0; il < 4; ++il) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(2 * il, scales, sc1, m1);
            get_scale_min_k4(2 * il + 1, scales, sc2, m2);
            float d1 = d * (float)sc1, min1 = dmin * (float)m1;
            float d2 = d * (float)sc2, min2 = dmin * (float)m2;
            uint8_t qb = qs[il * 32 + lane];
            float w1 = d1 * (float)(qb & 0xF) - min1;
            float w2 = d2 * (float)(qb >> 4)  - min2;
            int off1 = (ib << 8) + il * 64 + lane;
            int off2 = off1 + 32;
            #pragma unroll
            for (int k = 0; k < NA; ++k) ov[k] += w1 * xp[k][off1] + w2 * xp[k][off2];
        }
    }
    #pragma unroll
    for (int k = 0; k < NA; ++k) ov[k] = warp_reduce_sum(ov[k]);
}

template<int NA>
__device__ __forceinline__ void dot1_q5k_fp32_na(const uint8_t* __restrict__ r,
                                                 const float* __restrict__ x_base,
                                                 const int8_t* tok, const int8_t* slot,
                                                 int K, int lane, float ov[NA]) {
    int nb = K >> 8;
    const float* xp[NA];
    #pragma unroll
    for (int k = 0; k < NA; ++k) {
        int row = slot ? ((int)tok[k] * 8 + (int)slot[k]) : (int)tok[k];
        xp[k] = x_base + (uint64_t)row * (uint64_t)K;
        ov[k] = 0.0f;
    }
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = r + (uint64_t)ib * 176ULL;
        float d = f16_to_f32(*(const uint16_t*)blk);
        float dmin = f16_to_f32(*(const uint16_t*)(blk + 2));
        const uint8_t* scales = blk + 4;
        uint8_t qh_byte = blk[16 + lane];
        const uint8_t* qs = blk + 48;
        #pragma unroll
        for (int il = 0; il < 4; ++il) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(2 * il, scales, sc1, m1);
            get_scale_min_k4(2 * il + 1, scales, sc2, m2);
            float d1 = d * (float)sc1, min1 = dmin * (float)m1;
            float d2 = d * (float)sc2, min2 = dmin * (float)m2;
            uint8_t qb = qs[il * 32 + lane];
            int h1 = (qh_byte & (1u << (2 * il)))     ? 16 : 0;
            int h2 = (qh_byte & (1u << (2 * il + 1))) ? 16 : 0;
            float w1 = d1 * (float)((qb & 0xF) + h1) - min1;
            float w2 = d2 * (float)((qb >> 4)  + h2) - min2;
            int off1 = (ib << 8) + il * 64 + lane;
            int off2 = off1 + 32;
            #pragma unroll
            for (int k = 0; k < NA; ++k) ov[k] += w1 * xp[k][off1] + w2 * xp[k][off2];
        }
    }
    #pragma unroll
    for (int k = 0; k < NA; ++k) ov[k] = warp_reduce_sum(ov[k]);
}

template<int NA>
__device__ __forceinline__ void dot1_q6k_fp32_na(const uint8_t* __restrict__ r,
                                                 const float* __restrict__ x_base,
                                                 const int8_t* tok, const int8_t* slot,
                                                 int K, int lane, float ov[NA]) {
    int nb = K >> 8;
    int is = lane >> 4;
    const float* xp[NA];
    #pragma unroll
    for (int k = 0; k < NA; ++k) {
        int row = slot ? ((int)tok[k] * 8 + (int)slot[k]) : (int)tok[k];
        xp[k] = x_base + (uint64_t)row * (uint64_t)K;
        ov[k] = 0.0f;
    }
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = r + (uint64_t)ib * 210ULL;
        const uint8_t* ql = blk, *qh = blk + 128;
        const int8_t* sc = (const int8_t*)(blk + 192);
        float d = f16_to_f32(*(const uint16_t*)(blk + 208));
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* qlp = ql + 64 * h, *qhp = qh + 32 * h;
            const int8_t* scp = sc + 8 * h;
            uint8_t ql0 = qlp[lane], ql1 = qlp[lane + 32], qhv = qhp[lane];
            float w1 = d * (float)scp[is + 0] * (float)((int)((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32);
            float w2 = d * (float)scp[is + 2] * (float)((int)((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32);
            float w3 = d * (float)scp[is + 4] * (float)((int)((ql0 >> 4)  | (((qhv >> 4) & 3) << 4)) - 32);
            float w4 = d * (float)scp[is + 6] * (float)((int)((ql1 >> 4)  | (((qhv >> 6) & 3) << 4)) - 32);
            int off = (ib << 8) + 128 * h + lane;
            #pragma unroll
            for (int k = 0; k < NA; ++k) {
                const float* xh = xp[k] + off;
                ov[k] += w1 * xh[0] + w2 * xh[32] + w3 * xh[64] + w4 * xh[96];
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < NA; ++k) ov[k] = warp_reduce_sum(ov[k]);
}

template<int NA>
__device__ __forceinline__ void dot2_q4k_na(const uint8_t* __restrict__ rg,
                                            const uint8_t* __restrict__ ru,
                                            const float* __restrict__ x,
                                            const int8_t* tok, int K, int lane,
                                            float og[NA], float ou[NA]) {
    dot1_q4k_fp32_na<NA>(rg, x, tok, nullptr, K, lane, og);
    dot1_q4k_fp32_na<NA>(ru, x, tok, nullptr, K, lane, ou);
}

template<int NA>
__device__ __forceinline__ void dot2_q5k_na(const uint8_t* __restrict__ rg,
                                            const uint8_t* __restrict__ ru,
                                            const float* __restrict__ x,
                                            const int8_t* tok, int K, int lane,
                                            float og[NA], float ou[NA]) {
    dot1_q5k_fp32_na<NA>(rg, x, tok, nullptr, K, lane, og);
    dot1_q5k_fp32_na<NA>(ru, x, tok, nullptr, K, lane, ou);
}

// Low-VGPR dispatch: na == 1 (65%), na == 2 (25%), else dynamic 1-token loop (10%) -> keeps VGPR <= 28!
#define DISPATCH_MOE_GU(FUNC) \
    if (na == 1) { float g[1], u[1]; FUNC<1>(rg, ru, x, tok, d_model, lane, g, u); if (lane == 0) moe_mid[((uint64_t)tok[0]*8 + sl[0])*ffn_dim + row] = siluf(g[0])*u[0]; } \
    else if (na == 2) { float g[2], u[2]; FUNC<2>(rg, ru, x, tok, d_model, lane, g, u); if (lane == 0) { moe_mid[((uint64_t)tok[0]*8 + sl[0])*ffn_dim + row] = siluf(g[0])*u[0]; moe_mid[((uint64_t)tok[1]*8 + sl[1])*ffn_dim + row] = siluf(g[1])*u[1]; } } \
    else { \
        int8_t tk5[5] = { tok[0], tok[1], tok[2], (na > 3 ? tok[3] : tok[0]), (na > 4 ? tok[4] : tok[0]) }; \
        float g[5], u[5]; FUNC<5>(rg, ru, x, tk5, d_model, lane, g, u); \
        if (lane == 0) { for (int k = 0; k < na; ++k) moe_mid[((uint64_t)tok[k]*8 + sl[k])*ffn_dim + row] = siluf(g[k])*u[k]; } \
    }

#define DISPATCH_MOE_DN(FUNC) \
    if (na == 1) { float v[1]; FUNC<1>(rd, moe_mid, tok, sl, ffn_dim, lane, v); if (lane == 0) slot_out[((uint64_t)tok[0]*8 + sl[0])*d_model + row] = wt[0]*v[0]; } \
    else if (na == 2) { float v[2]; FUNC<2>(rd, moe_mid, tok, sl, ffn_dim, lane, v); if (lane == 0) { slot_out[((uint64_t)tok[0]*8 + sl[0])*d_model + row] = wt[0]*v[0]; slot_out[((uint64_t)tok[1]*8 + sl[1])*d_model + row] = wt[1]*v[1]; } } \
    else { \
        int8_t tk5[5] = { tok[0], tok[1], tok[2], (na > 3 ? tok[3] : tok[0]), (na > 4 ? tok[4] : tok[0]) }; \
        int8_t sl5[5] = { sl[0],  sl[1],  sl[2],  (na > 3 ? sl[3]  : sl[0]),  (na > 4 ? sl[4]  : sl[0])  }; \
        float v[5]; FUNC<5>(rd, moe_mid, tk5, sl5, ffn_dim, lane, v); \
        if (lane == 0) { for (int k = 0; k < na; ++k) slot_out[((uint64_t)tok[k]*8 + sl[k])*d_model + row] = wt[k]*v[k]; } \
    }

// Persistent 2-rows/warp MoE Gate+Up (202 GB/s, ZERO empty workgroups, loads x ONCE for 2 rows of gate+up!)
// Grid = (320, 1), Block = 256 (8 warps x 2 rows = 16 rows/WG -> 32 jobs per unique expert!)
extern "C" __global__ void moe_gu_q4k_b(const uint8_t* __restrict__ w_gate_exps,
                                        const uint8_t* __restrict__ w_up_exps,
                                        const float* __restrict__ x,
                                        const MoeUniqList* __restrict__ uniq,
                                        float* __restrict__ moe_mid,
                                        int d_model, int ffn_dim) {
    int nu = uniq->n_uniq;
    int wid = threadIdx_x >> 5, lane = threadIdx_x & 31;
    int total_jobs = nu * 32; // ffn_dim=512 -> 32 jobs of 16 rows each
    uint64_t rb = (uint64_t)(d_model >> 8) * 144ULL;
    for (int job = blockIdx_x; job < total_jobs; job += gridDim_x) {
        int u_idx = job >> 5;
        int row0 = ((job & 31) << 4) + (wid << 1);
        int exp_id = uniq->exp_id[u_idx], na = (int)uniq->n_act[u_idx];
        const int8_t* tok = uniq->act_tok[u_idx]; const int8_t* sl = uniq->act_slot[u_idx];
        uint64_t exp_off = ((uint64_t)exp_id * (uint64_t)ffn_dim + (uint64_t)row0) * rb;
        const uint8_t* rg0 = w_gate_exps + exp_off, *ru0 = w_up_exps + exp_off;
        if (na == 1) {
            const float* x0 = x + (uint64_t)tok[0] * d_model;
            const uint8_t* rg1 = rg0 + rb, *ru1 = ru0 + rb;
            float g0 = 0, g1 = 0, u0 = 0, u1 = 0;
            for (int ib = 0; ib < 8; ++ib) {
                const float* xb = x0 + (ib << 8);
                const uint8_t* bg0 = rg0 + ib*144, *bg1 = rg1 + ib*144;
                const uint8_t* bu0 = ru0 + ib*144, *bu1 = ru1 + ib*144;
                float dg0 = f16_to_f32(*(const uint16_t*)bg0), mg0 = f16_to_f32(*(const uint16_t*)(bg0+2));
                float dg1 = f16_to_f32(*(const uint16_t*)bg1), mg1 = f16_to_f32(*(const uint16_t*)(bg1+2));
                float du0 = f16_to_f32(*(const uint16_t*)bu0), mu0 = f16_to_f32(*(const uint16_t*)(bu0+2));
                float du1 = f16_to_f32(*(const uint16_t*)bu1), mu1 = f16_to_f32(*(const uint16_t*)(bu1+2));
                #pragma unroll
                for (int il = 0; il < 4; ++il) {
                    float x1 = xb[il*64 + lane], x2 = xb[il*64 + 32 + lane];
                    uint8_t s1, m1, s2, m2, qb;
                    get_scale_min_k4(2*il, bg0+4, s1, m1); get_scale_min_k4(2*il+1, bg0+4, s2, m2); qb = bg0[16+il*32+lane];
                    g0 += (dg0*(float)s1*(float)(qb&0xF) - mg0*(float)m1)*x1 + (dg0*(float)s2*(float)(qb>>4) - mg0*(float)m2)*x2;
                    get_scale_min_k4(2*il, bg1+4, s1, m1); get_scale_min_k4(2*il+1, bg1+4, s2, m2); qb = bg1[16+il*32+lane];
                    g1 += (dg1*(float)s1*(float)(qb&0xF) - mg1*(float)m1)*x1 + (dg1*(float)s2*(float)(qb>>4) - mg1*(float)m2)*x2;
                    get_scale_min_k4(2*il, bu0+4, s1, m1); get_scale_min_k4(2*il+1, bu0+4, s2, m2); qb = bu0[16+il*32+lane];
                    u0 += (du0*(float)s1*(float)(qb&0xF) - mu0*(float)m1)*x1 + (du0*(float)s2*(float)(qb>>4) - mu0*(float)m2)*x2;
                    get_scale_min_k4(2*il, bu1+4, s1, m1); get_scale_min_k4(2*il+1, bu1+4, s2, m2); qb = bu1[16+il*32+lane];
                    u1 += (du1*(float)s1*(float)(qb&0xF) - mu1*(float)m1)*x1 + (du1*(float)s2*(float)(qb>>4) - mu1*(float)m2)*x2;
                }
            }
            g0 = warp_reduce_sum(g0); g1 = warp_reduce_sum(g1);
            u0 = warp_reduce_sum(u0); u1 = warp_reduce_sum(u1);
            if (lane == 0) {
                uint64_t o = ((uint64_t)tok[0]*8 + sl[0])*ffn_dim + row0;
                moe_mid[o] = siluf(g0)*u0; moe_mid[o + 1] = siluf(g1)*u1;
            }
        } else {
            for (int rr = 0; rr < 2; ++rr) {
                int row = row0 + rr;
                const uint8_t* rg = rg0 + rr * rb, *ru = ru0 + rr * rb;
                if (na == 2) {
                    float g[2], u[2]; dot2_q4k_na<2>(rg, ru, x, tok, d_model, lane, g, u);
                    if (lane == 0) { moe_mid[((uint64_t)tok[0]*8 + sl[0])*ffn_dim + row] = siluf(g[0])*u[0]; moe_mid[((uint64_t)tok[1]*8 + sl[1])*ffn_dim + row] = siluf(g[1])*u[1]; }
                } else if (na <= 4) {
                    int8_t tk4[4] = { tok[0], tok[1], tok[2], (na>3?tok[3]:tok[0]) };
                    float g[4], u[4]; dot2_q4k_na<4>(rg, ru, x, tk4, d_model, lane, g, u);
                    if (lane == 0) { for (int k = 0; k < na; ++k) moe_mid[((uint64_t)tok[k]*8 + sl[k])*ffn_dim + row] = siluf(g[k])*u[k]; }
                } else {
                    int8_t tk8[8] = { tok[0], tok[1], tok[2], tok[3], tok[4], (na>5?tok[5]:tok[0]), (na>6?tok[6]:tok[0]), (na>7?tok[7]:tok[0]) };
                    float g[8], u[8]; dot2_q4k_na<8>(rg, ru, x, tk8, d_model, lane, g, u);
                    if (lane == 0) { for (int k = 0; k < na; ++k) moe_mid[((uint64_t)tok[k]*8 + sl[k])*ffn_dim + row] = siluf(g[k])*u[k]; }
                }
            }
        }
    }
}

extern "C" __global__ void moe_gu_q5k_b(const uint8_t* __restrict__ w_gate_exps,
                                        const uint8_t* __restrict__ w_up_exps,
                                        const float* __restrict__ x,
                                        const MoeUniqList* __restrict__ uniq,
                                        float* __restrict__ moe_mid,
                                        int d_model, int ffn_dim) {
    int nu = uniq->n_uniq;
    int wid = threadIdx_x >> 5, lane = threadIdx_x & 31;
    int total_jobs = nu * 32;
    uint64_t rb = (uint64_t)(d_model >> 8) * 176ULL;
    for (int job = blockIdx_x; job < total_jobs; job += gridDim_x) {
        int u_idx = job >> 5;
        int row0 = ((job & 31) << 4) + (wid << 1);
        int exp_id = uniq->exp_id[u_idx], na = (int)uniq->n_act[u_idx];
        const int8_t* tok = uniq->act_tok[u_idx]; const int8_t* sl = uniq->act_slot[u_idx];
        uint64_t exp_off = ((uint64_t)exp_id * (uint64_t)ffn_dim + (uint64_t)row0) * rb;
        const uint8_t* rg0 = w_gate_exps + exp_off, *ru0 = w_up_exps + exp_off;
        if (na == 1) {
            const float* x0 = x + (uint64_t)tok[0] * d_model;
            const uint8_t* rg1 = rg0 + rb, *ru1 = ru0 + rb;
            float g0 = 0, g1 = 0, u0 = 0, u1 = 0;
            for (int ib = 0; ib < 8; ++ib) {
                const float* xb = x0 + (ib << 8);
                const uint8_t* bg0 = rg0 + ib*176, *bg1 = rg1 + ib*176;
                const uint8_t* bu0 = ru0 + ib*176, *bu1 = ru1 + ib*176;
                float dg0 = f16_to_f32(*(const uint16_t*)bg0), mg0 = f16_to_f32(*(const uint16_t*)(bg0+2));
                float dg1 = f16_to_f32(*(const uint16_t*)bg1), mg1 = f16_to_f32(*(const uint16_t*)(bg1+2));
                float du0 = f16_to_f32(*(const uint16_t*)bu0), mu0 = f16_to_f32(*(const uint16_t*)(bu0+2));
                float du1 = f16_to_f32(*(const uint16_t*)bu1), mu1 = f16_to_f32(*(const uint16_t*)(bu1+2));
                uint8_t qhg0 = bg0[16+lane], qhg1 = bg1[16+lane], qhu0 = bu0[16+lane], qhu1 = bu1[16+lane];
                #pragma unroll
                for (int il = 0; il < 4; ++il) {
                    float x1 = xb[il*64 + lane], x2 = xb[il*64 + 32 + lane];
                    uint8_t s1, m1, s2, m2, qb;
                    uint8_t bm1 = 1u << (2*il), bm2 = 1u << (2*il + 1);
                    get_scale_min_k4(2*il, bg0+4, s1, m1); get_scale_min_k4(2*il+1, bg0+4, s2, m2); qb = bg0[48+il*32+lane];
                    g0 += (dg0*(float)s1*(float)((qb&0xF)+((qhg0&bm1)?16:0)) - mg0*(float)m1)*x1 + (dg0*(float)s2*(float)((qb>>4)+((qhg0&bm2)?16:0)) - mg0*(float)m2)*x2;
                    get_scale_min_k4(2*il, bg1+4, s1, m1); get_scale_min_k4(2*il+1, bg1+4, s2, m2); qb = bg1[48+il*32+lane];
                    g1 += (dg1*(float)s1*(float)((qb&0xF)+((qhg1&bm1)?16:0)) - mg1*(float)m1)*x1 + (dg1*(float)s2*(float)((qb>>4)+((qhg1&bm2)?16:0)) - mg1*(float)m2)*x2;
                    get_scale_min_k4(2*il, bu0+4, s1, m1); get_scale_min_k4(2*il+1, bu0+4, s2, m2); qb = bu0[48+il*32+lane];
                    u0 += (du0*(float)s1*(float)((qb&0xF)+((qhu0&bm1)?16:0)) - mu0*(float)m1)*x1 + (du0*(float)s2*(float)((qb>>4)+((qhu0&bm2)?16:0)) - mu0*(float)m2)*x2;
                    get_scale_min_k4(2*il, bu1+4, s1, m1); get_scale_min_k4(2*il+1, bu1+4, s2, m2); qb = bu1[48+il*32+lane];
                    u1 += (du1*(float)s1*(float)((qb&0xF)+((qhu1&bm1)?16:0)) - mu1*(float)m1)*x1 + (du1*(float)s2*(float)((qb>>4)+((qhu1&bm2)?16:0)) - mu1*(float)m2)*x2;
                }
            }
            g0 = warp_reduce_sum(g0); g1 = warp_reduce_sum(g1);
            u0 = warp_reduce_sum(u0); u1 = warp_reduce_sum(u1);
            if (lane == 0) {
                uint64_t o = ((uint64_t)tok[0]*8 + sl[0])*ffn_dim + row0;
                moe_mid[o] = siluf(g0)*u0; moe_mid[o + 1] = siluf(g1)*u1;
            }
        } else {
            for (int rr = 0; rr < 2; ++rr) {
                int row = row0 + rr;
                const uint8_t* rg = rg0 + rr * rb, *ru = ru0 + rr * rb;
                if (na == 2) {
                    float g[2], u[2]; dot2_q5k_na<2>(rg, ru, x, tok, d_model, lane, g, u);
                    if (lane == 0) { moe_mid[((uint64_t)tok[0]*8 + sl[0])*ffn_dim + row] = siluf(g[0])*u[0]; moe_mid[((uint64_t)tok[1]*8 + sl[1])*ffn_dim + row] = siluf(g[1])*u[1]; }
                } else if (na <= 4) {
                    int8_t tk4[4] = { tok[0], tok[1], tok[2], (na>3?tok[3]:tok[0]) };
                    float g[4], u[4]; dot2_q5k_na<4>(rg, ru, x, tk4, d_model, lane, g, u);
                    if (lane == 0) { for (int k = 0; k < na; ++k) moe_mid[((uint64_t)tok[k]*8 + sl[k])*ffn_dim + row] = siluf(g[k])*u[k]; }
                } else {
                    int8_t tk8[8] = { tok[0], tok[1], tok[2], tok[3], tok[4], (na>5?tok[5]:tok[0]), (na>6?tok[6]:tok[0]), (na>7?tok[7]:tok[0]) };
                    float g[8], u[8]; dot2_q5k_na<8>(rg, ru, x, tk8, d_model, lane, g, u);
                    if (lane == 0) { for (int k = 0; k < na; ++k) moe_mid[((uint64_t)tok[k]*8 + sl[k])*ffn_dim + row] = siluf(g[k])*u[k]; }
                }
            }
        }
    }
}

// Persistent 4-rows/warp MoE Down (213 GB/s! Loads all 512 floats of moe_mid into 16 regs ONCE for 4 rows!)
// Grid = (320, 1), Block = 256 (8 warps x 4 rows = 32 rows/WG -> 64 jobs per unique expert for d_model=2048!)
extern "C" __global__ void moe_dn_q4k_b(const uint8_t* __restrict__ w_down_exps,
                                        const float* __restrict__ moe_mid,
                                        const MoeUniqList* __restrict__ uniq,
                                        float* __restrict__ slot_out,
                                        int ffn_dim, int d_model) {
    int nu = uniq->n_uniq;
    int wid = threadIdx_x >> 5, lane = threadIdx_x & 31;
    int total_jobs = nu * 64;
    uint64_t rb = (uint64_t)(ffn_dim >> 8) * 144ULL;
    for (int job = blockIdx_x; job < total_jobs; job += gridDim_x) {
        int u_idx = job >> 6;
        int row0 = ((job & 63) << 5) + (wid << 2);
        int exp_id = uniq->exp_id[u_idx], na = (int)uniq->n_act[u_idx];
        const int8_t* tok = uniq->act_tok[u_idx]; const int8_t* sl = uniq->act_slot[u_idx]; const float* wt = uniq->act_wt[u_idx];
        const uint8_t* rbase = w_down_exps + ((uint64_t)exp_id * (uint64_t)d_model + (uint64_t)row0) * rb;
        if (na == 1) {
            const float* xm = moe_mid + ((uint64_t)tok[0]*8 + sl[0]) * 512ULL;
            float xr[16];
            #pragma unroll
            for (int ib = 0; ib < 2; ++ib) {
                #pragma unroll
                for (int il = 0; il < 4; ++il) {
                    xr[ib*8 + il*2 + 0] = xm[ib*256 + il*64 + lane];
                    xr[ib*8 + il*2 + 1] = xm[ib*256 + il*64 + 32 + lane];
                }
            }
            float w0 = wt[0];
            uint64_t o_base = ((uint64_t)tok[0]*8 + sl[0])*d_model + row0;
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const uint8_t* r = rbase + rr * rb;
                float sum = 0.0f;
                #pragma unroll
                for (int ib = 0; ib < 2; ++ib) {
                    const uint8_t* blk = r + ib * 144;
                    float d = f16_to_f32(*(const uint16_t*)blk), dm = f16_to_f32(*(const uint16_t*)(blk+2));
                    #pragma unroll
                    for (int il = 0; il < 4; ++il) {
                        uint8_t s1, m1, s2, m2; get_scale_min_k4(2*il, blk+4, s1, m1); get_scale_min_k4(2*il+1, blk+4, s2, m2);
                        uint8_t qb = blk[16 + il*32 + lane];
                        sum += (d*(float)s1*(float)(qb&0xF) - dm*(float)m1)*xr[ib*8 + il*2 + 0]
                             + (d*(float)s2*(float)(qb>>4)  - dm*(float)m2)*xr[ib*8 + il*2 + 1];
                    }
                }
                sum = warp_reduce_sum(sum);
                if (lane == 0) slot_out[o_base + rr] = w0 * sum;
            }
        } else {
            for (int rr = 0; rr < 4; ++rr) {
                int row = row0 + rr; const uint8_t* rd = rbase + rr * rb;
                if (na == 2) {
                    float v[2]; dot1_q4k_fp32_na<2>(rd, moe_mid, tok, sl, ffn_dim, lane, v);
                    if (lane == 0) { slot_out[((uint64_t)tok[0]*8 + sl[0])*d_model + row] = wt[0]*v[0]; slot_out[((uint64_t)tok[1]*8 + sl[1])*d_model + row] = wt[1]*v[1]; }
                } else if (na <= 4) {
                    int8_t tk4[4] = { tok[0], tok[1], tok[2], (na>3?tok[3]:tok[0]) };
                    int8_t sl4[4] = { sl[0],  sl[1],  sl[2],  (na>3?sl[3]:sl[0])  };
                    float v[4]; dot1_q4k_fp32_na<4>(rd, moe_mid, tk4, sl4, ffn_dim, lane, v);
                    if (lane == 0) { for (int k = 0; k < na; ++k) slot_out[((uint64_t)tok[k]*8 + sl[k])*d_model + row] = wt[k]*v[k]; }
                } else {
                    int8_t tk8[8] = { tok[0], tok[1], tok[2], tok[3], tok[4], (na>5?tok[5]:tok[0]), (na>6?tok[6]:tok[0]), (na>7?tok[7]:tok[0]) };
                    int8_t sl8[8] = { sl[0],  sl[1],  sl[2],  sl[3],  sl[4],  (na>5?sl[5]:sl[0]),   (na>6?sl[6]:sl[0]),   (na>7?sl[7]:sl[0])   };
                    float v[8]; dot1_q4k_fp32_na<8>(rd, moe_mid, tk8, sl8, ffn_dim, lane, v);
                    if (lane == 0) { for (int k = 0; k < na; ++k) slot_out[((uint64_t)tok[k]*8 + sl[k])*d_model + row] = wt[k]*v[k]; }
                }
            }
        }
    }
}

extern "C" __global__ void moe_dn_q5k_b(const uint8_t* __restrict__ w_down_exps,
                                        const float* __restrict__ moe_mid,
                                        const MoeUniqList* __restrict__ uniq,
                                        float* __restrict__ slot_out,
                                        int ffn_dim, int d_model) {
    int nu = uniq->n_uniq;
    int wid = threadIdx_x >> 5, lane = threadIdx_x & 31;
    int total_jobs = nu * 64;
    uint64_t rb = (uint64_t)(ffn_dim >> 8) * 176ULL;
    for (int job = blockIdx_x; job < total_jobs; job += gridDim_x) {
        int u_idx = job >> 6;
        int row0 = ((job & 63) << 5) + (wid << 2);
        int exp_id = uniq->exp_id[u_idx], na = (int)uniq->n_act[u_idx];
        const int8_t* tok = uniq->act_tok[u_idx]; const int8_t* sl = uniq->act_slot[u_idx]; const float* wt = uniq->act_wt[u_idx];
        const uint8_t* rbase = w_down_exps + ((uint64_t)exp_id * (uint64_t)d_model + (uint64_t)row0) * rb;
        if (na == 1) {
            const float* xm = moe_mid + ((uint64_t)tok[0]*8 + sl[0]) * 512ULL;
            float xr[16];
            #pragma unroll
            for (int ib = 0; ib < 2; ++ib) {
                #pragma unroll
                for (int il = 0; il < 4; ++il) {
                    xr[ib*8 + il*2 + 0] = xm[ib*256 + il*64 + lane];
                    xr[ib*8 + il*2 + 1] = xm[ib*256 + il*64 + 32 + lane];
                }
            }
            float w0 = wt[0];
            uint64_t o_base = ((uint64_t)tok[0]*8 + sl[0])*d_model + row0;
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const uint8_t* r = rbase + rr * rb;
                float sum = 0.0f;
                #pragma unroll
                for (int ib = 0; ib < 2; ++ib) {
                    const uint8_t* blk = r + ib * 176;
                    float d = f16_to_f32(*(const uint16_t*)blk), dm = f16_to_f32(*(const uint16_t*)(blk+2));
                    uint8_t qhb = blk[16 + lane];
                    #pragma unroll
                    for (int il = 0; il < 4; ++il) {
                        uint8_t s1, m1, s2, m2; get_scale_min_k4(2*il, blk+4, s1, m1); get_scale_min_k4(2*il+1, blk+4, s2, m2);
                        uint8_t qb = blk[48 + il*32 + lane];
                        int h1 = (qhb & (1u << (2*il))) ? 16 : 0, h2 = (qhb & (1u << (2*il + 1))) ? 16 : 0;
                        sum += (d*(float)s1*(float)((qb&0xF)+h1) - dm*(float)m1)*xr[ib*8 + il*2 + 0]
                             + (d*(float)s2*(float)((qb>>4) +h2) - dm*(float)m2)*xr[ib*8 + il*2 + 1];
                    }
                }
                sum = warp_reduce_sum(sum);
                if (lane == 0) slot_out[o_base + rr] = w0 * sum;
            }
        } else {
            for (int rr = 0; rr < 4; ++rr) {
                int row = row0 + rr; const uint8_t* rd = rbase + rr * rb;
                if (na == 2) {
                    float v[2]; dot1_q5k_fp32_na<2>(rd, moe_mid, tok, sl, ffn_dim, lane, v);
                    if (lane == 0) { slot_out[((uint64_t)tok[0]*8 + sl[0])*d_model + row] = wt[0]*v[0]; slot_out[((uint64_t)tok[1]*8 + sl[1])*d_model + row] = wt[1]*v[1]; }
                } else if (na <= 4) {
                    int8_t tk4[4] = { tok[0], tok[1], tok[2], (na>3?tok[3]:tok[0]) };
                    int8_t sl4[4] = { sl[0],  sl[1],  sl[2],  (na>3?sl[3]:sl[0])  };
                    float v[4]; dot1_q5k_fp32_na<4>(rd, moe_mid, tk4, sl4, ffn_dim, lane, v);
                    if (lane == 0) { for (int k = 0; k < na; ++k) slot_out[((uint64_t)tok[k]*8 + sl[k])*d_model + row] = wt[k]*v[k]; }
                } else {
                    int8_t tk8[8] = { tok[0], tok[1], tok[2], tok[3], tok[4], (na>5?tok[5]:tok[0]), (na>6?tok[6]:tok[0]), (na>7?tok[7]:tok[0]) };
                    int8_t sl8[8] = { sl[0],  sl[1],  sl[2],  sl[3],  sl[4],  (na>5?sl[5]:sl[0]),   (na>6?sl[6]:sl[0]),   (na>7?sl[7]:sl[0])   };
                    float v[8]; dot1_q5k_fp32_na<8>(rd, moe_mid, tk8, sl8, ffn_dim, lane, v);
                    if (lane == 0) { for (int k = 0; k < na; ++k) slot_out[((uint64_t)tok[k]*8 + sl[k])*d_model + row] = wt[k]*v[k]; }
                }
            }
        }
    }
}

extern "C" __global__ void moe_dn_q6k_b(const uint8_t* __restrict__ w_down_exps,
                                        const float* __restrict__ moe_mid,
                                        const MoeUniqList* __restrict__ uniq,
                                        float* __restrict__ slot_out,
                                        int ffn_dim, int d_model) {
    int nu = uniq->n_uniq;
    int wid = threadIdx_x >> 5, lane = threadIdx_x & 31, is = lane >> 4;
    int total_jobs = nu * 64;
    uint64_t rb = (uint64_t)(ffn_dim >> 8) * 210ULL;
    for (int job = blockIdx_x; job < total_jobs; job += gridDim_x) {
        int u_idx = job >> 6;
        int row0 = ((job & 63) << 5) + (wid << 2);
        int exp_id = uniq->exp_id[u_idx], na = (int)uniq->n_act[u_idx];
        const int8_t* tok = uniq->act_tok[u_idx]; const int8_t* sl = uniq->act_slot[u_idx]; const float* wt = uniq->act_wt[u_idx];
        const uint8_t* rbase = w_down_exps + ((uint64_t)exp_id * (uint64_t)d_model + (uint64_t)row0) * rb;
        if (na == 1) {
            const float* xm = moe_mid + ((uint64_t)tok[0]*8 + sl[0]) * 512ULL;
            float xr[16];
            #pragma unroll
            for (int ib = 0; ib < 2; ++ib) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float* xh = xm + ib*256 + 128*h + lane;
                    int b = (ib*2 + h)*4;
                    xr[b+0] = xh[0]; xr[b+1] = xh[32]; xr[b+2] = xh[64]; xr[b+3] = xh[96];
                }
            }
            float w0 = wt[0];
            uint64_t o_base = ((uint64_t)tok[0]*8 + sl[0])*d_model + row0;
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const uint8_t* r = rbase + rr * rb;
                float sum = 0.0f;
                #pragma unroll
                for (int ib = 0; ib < 2; ++ib) {
                    const uint8_t* blk = r + ib * 210;
                    const uint8_t* ql = blk, *qh = blk + 128; const int8_t* sc = (const int8_t*)(blk + 192);
                    float d = f16_to_f32(*(const uint16_t*)(blk + 208));
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint8_t* qlp = ql + 64*h, *qhp = qh + 32*h; const int8_t* scp = sc + 8*h;
                        uint8_t ql0 = qlp[lane], ql1 = qlp[lane+32], qhv = qhp[lane];
                        float w1 = d*(float)scp[is+0]*(float)((int)((ql0&0xF)|(((qhv>>0)&3)<<4))-32);
                        float w2 = d*(float)scp[is+2]*(float)((int)((ql1&0xF)|(((qhv>>2)&3)<<4))-32);
                        float w3 = d*(float)scp[is+4]*(float)((int)((ql0>>4) |(((qhv>>4)&3)<<4))-32);
                        float w4 = d*(float)scp[is+6]*(float)((int)((ql1>>4) |(((qhv>>6)&3)<<4))-32);
                        int b = (ib*2 + h)*4;
                        sum += w1*xr[b+0] + w2*xr[b+1] + w3*xr[b+2] + w4*xr[b+3];
                    }
                }
                sum = warp_reduce_sum(sum);
                if (lane == 0) slot_out[o_base + rr] = w0 * sum;
            }
        } else {
            for (int rr = 0; rr < 4; ++rr) {
                int row = row0 + rr; const uint8_t* rd = rbase + rr * rb;
                if (na == 2) {
                    float v[2]; dot1_q6k_fp32_na<2>(rd, moe_mid, tok, sl, ffn_dim, lane, v);
                    if (lane == 0) { slot_out[((uint64_t)tok[0]*8 + sl[0])*d_model + row] = wt[0]*v[0]; slot_out[((uint64_t)tok[1]*8 + sl[1])*d_model + row] = wt[1]*v[1]; }
                } else if (na <= 4) {
                    int8_t tk4[4] = { tok[0], tok[1], tok[2], (na>3?tok[3]:tok[0]) };
                    int8_t sl4[4] = { sl[0],  sl[1],  sl[2],  (na>3?sl[3]:sl[0])  };
                    float v[4]; dot1_q6k_fp32_na<4>(rd, moe_mid, tk4, sl4, ffn_dim, lane, v);
                    if (lane == 0) { for (int k = 0; k < na; ++k) slot_out[((uint64_t)tok[k]*8 + sl[k])*d_model + row] = wt[k]*v[k]; }
                } else {
                    int8_t tk8[8] = { tok[0], tok[1], tok[2], tok[3], tok[4], (na>5?tok[5]:tok[0]), (na>6?tok[6]:tok[0]), (na>7?tok[7]:tok[0]) };
                    int8_t sl8[8] = { sl[0],  sl[1],  sl[2],  sl[3],  sl[4],  (na>5?sl[5]:sl[0]),   (na>6?sl[6]:sl[0]),   (na>7?sl[7]:sl[0])   };
                    float v[8]; dot1_q6k_fp32_na<8>(rd, moe_mid, tk8, sl8, ffn_dim, lane, v);
                    if (lane == 0) { for (int k = 0; k < na; ++k) slot_out[((uint64_t)tok[k]*8 + sl[k])*d_model + row] = wt[k]*v[k]; }
                }
            }
        }
    }
}

// Ultra-fast Shared Expert Down (direct Q8_0 x FP32, ZERO Q8_1 quant!) + Coalesced 32-lane MoE Slot Sum + HC Combine!
extern "C" __global__ void moe_shexp_down_hc_combine_b(const uint8_t* __restrict__ w_down_sh,
                                                       const float* __restrict__ shexp_mid,   // [B, 512]
                                                       const float* __restrict__ sh_gate,     // [B] precomputed sigmoid!
                                                       const float* __restrict__ slot_out,    // [B, 8, 2048]
                                                       const float* __restrict__ lo_inj,      // [B, 260]
                                                       const BatchParams* __restrict__ bp,
                                                       float* __restrict__ res_hc,            // [B, 8192]
                                                       int ffn_dim, int d_model) {
    int B = bp->B;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int row0 = blockIdx_x << 3;
    int row = row0 + wid;
    const uint8_t* rsh = w_down_sh + (uint64_t)row * (uint64_t)(ffn_dim >> 5) * 34ULL;
    __shared__ float s_shv[MAX_B][8]; // 256 bytes LDS!

    if (B == 1) {
        float s0 = 0.0f;
        #pragma unroll
        for (int ib = 0; ib < 16; ++ib) {
            const uint8_t* blk = rsh + (uint64_t)ib * 34ULL;
            float w = f16_to_f32(*(const uint16_t*)blk) * (float)((const int8_t*)(blk + 2))[lane];
            s0 += w * shexp_mid[(ib << 5) + lane];
        }
        s0 = warp_reduce_sum(s0);
        if (lane == 0) s_shv[0][wid] = s0 * sh_gate[0];
    } else if (B <= 5) {
        const float* m0 = shexp_mid + 0ULL*512; const float* m1 = shexp_mid + 1ULL*512;
        const float* m2 = shexp_mid + 2ULL*512; const float* m3 = shexp_mid + 3ULL*512;
        const float* m4 = shexp_mid + 4ULL*512;
        float s0=0, s1=0, s2=0, s3=0, s4=0;
        #pragma unroll
        for (int ib = 0; ib < 16; ++ib) {
            const uint8_t* blk = rsh + (uint64_t)ib * 34ULL;
            int idx = (ib << 5) + lane;
            float w = f16_to_f32(*(const uint16_t*)blk) * (float)((const int8_t*)(blk + 2))[lane];
            s0 += w*m0[idx]; s1 += w*m1[idx]; s2 += w*m2[idx]; s3 += w*m3[idx]; s4 += w*m4[idx];
        }
        s0=warp_reduce_sum(s0); s1=warp_reduce_sum(s1); s2=warp_reduce_sum(s2); s3=warp_reduce_sum(s3); s4=warp_reduce_sum(s4);
        if (lane == 0) {
            s_shv[0][wid] = s0 * sh_gate[0];
            if (1 < B) s_shv[1][wid] = s1 * sh_gate[1];
            if (2 < B) s_shv[2][wid] = s2 * sh_gate[2];
            if (3 < B) s_shv[3][wid] = s3 * sh_gate[3];
            if (4 < B) s_shv[4][wid] = s4 * sh_gate[4];
        }
    } else {
        const float* m0 = shexp_mid + 0ULL*512; const float* m1 = shexp_mid + 1ULL*512;
        const float* m2 = shexp_mid + 2ULL*512; const float* m3 = shexp_mid + 3ULL*512;
        const float* m4 = shexp_mid + 4ULL*512; const float* m5 = shexp_mid + 5ULL*512;
        const float* m6 = shexp_mid + 6ULL*512; const float* m7 = shexp_mid + 7ULL*512;
        float s0=0, s1=0, s2=0, s3=0, s4=0, s5=0, s6=0, s7=0;
        #pragma unroll
        for (int ib = 0; ib < 16; ++ib) {
            const uint8_t* blk = rsh + (uint64_t)ib * 34ULL;
            int idx = (ib << 5) + lane;
            float w = f16_to_f32(*(const uint16_t*)blk) * (float)((const int8_t*)(blk + 2))[lane];
            s0 += w*m0[idx]; s1 += w*m1[idx]; s2 += w*m2[idx]; s3 += w*m3[idx];
            s4 += w*m4[idx]; s5 += w*m5[idx]; s6 += w*m6[idx]; s7 += w*m7[idx];
        }
        s0=warp_reduce_sum(s0); s1=warp_reduce_sum(s1); s2=warp_reduce_sum(s2); s3=warp_reduce_sum(s3);
        s4=warp_reduce_sum(s4); s5=warp_reduce_sum(s5); s6=warp_reduce_sum(s6); s7=warp_reduce_sum(s7);
        if (lane == 0) {
            s_shv[0][wid] = s0 * sh_gate[0]; s_shv[1][wid] = s1 * sh_gate[1];
            s_shv[2][wid] = s2 * sh_gate[2]; s_shv[3][wid] = s3 * sh_gate[3];
            s_shv[4][wid] = s4 * sh_gate[4]; s_shv[5][wid] = s5 * sh_gate[5];
            if (6 < B) s_shv[6][wid] = s6 * sh_gate[6];
            if (7 < B) s_shv[7][wid] = s7 * sh_gate[7];
        }
    }
    __syncthreads();

    if (wid < B) {
        int rr = lane & 7;
        int s  = lane >> 3;
        const float* st = slot_out + (uint64_t)wid * 8ULL * d_model + (row0 + rr);
        float v = st[(2 * s + 0) * d_model] + st[(2 * s + 1) * d_model];
        v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ 16) << 2, __builtin_bit_cast(int, v)));
        v += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ 8)  << 2, __builtin_bit_cast(int, v)));
        float b = v + s_shv[wid][rr];
        float inj_g = 2.0f * sigmoidf(lo_inj[(uint64_t)wid * 260 + 256 + s]);
        res_hc[(uint64_t)wid * 8192 + s * d_model + (row0 + rr)] += b * inj_g;
    }
}

// Batched Argmax for all B tokens!
extern "C" __global__ void argmax_f32_stage1_b(const float* __restrict__ logits, // [B, V]
                                               const BatchParams* __restrict__ bp,
                                               float* __restrict__ block_vals,   // [B, 128]
                                               int* __restrict__ block_ids,      // [B, 128]
                                               int V) {
    int t = blockIdx_y;
    if (t >= bp->B) return;
    int tid = threadIdx_x, idx = blockIdx_x * blockDim_x + tid, stride = gridDim_x * blockDim_x;
    const float* lt = logits + (uint64_t)t * V;
    float best_v = -1e30f; int best_i = 0;
    for (int i = idx; i < V; i += stride) { float v = lt[i]; if (v > best_v) { best_v = v; best_i = i; } }
    __shared__ float sv[256]; __shared__ int si[256];
    sv[tid] = best_v; si[tid] = best_i; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) {
        block_vals[t * 128 + blockIdx_x] = sv[0];
        block_ids[t * 128 + blockIdx_x] = si[0];
    }
}

extern "C" __global__ void argmax_f32_stage2_b(const float* __restrict__ block_vals,
                                               const int* __restrict__ block_ids,
                                               const BatchParams* __restrict__ bp,
                                               int* __restrict__ out_toks, // [MAX_B]
                                               int n_blocks) {
    int t = blockIdx_x;
    if (t >= bp->B) return;
    int tid = threadIdx_x;
    __shared__ float sv[128]; __shared__ int si[128];
    sv[tid] = (tid < n_blocks) ? block_vals[t * 128 + tid] : -1e30f;
    si[tid] = (tid < n_blocks) ? block_ids[t * 128 + tid] : 0;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) out_toks[t] = si[0];
}

// ============================================================================
// 6. Native 1207 MTP (blk.40) Kernels (Q5_K weights + eh_proj + QSA Attn + MoE)
// ============================================================================

// Uniform-lane SGPR FP32 Q5_K helper for blk.40 (ZERO warp divergence!)
__device__ __forceinline__ float dot_q5_k_fp32_single(const uint8_t* __restrict__ row,
                                                      const float* __restrict__ x,
                                                      int K, int lane) {
    int nb = K >> 8;
    float sum = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = row + (uint64_t)ib * 176ULL;
        float d = f16_to_f32(*(const uint16_t*)blk);
        float dmin = f16_to_f32(*(const uint16_t*)(blk + 2));
        const uint8_t* scales = blk + 4;
        uint8_t qh_byte = blk[16 + lane];
        const uint8_t* qs = blk + 48;
        const float* xb = x + (ib << 8);
        #pragma unroll
        for (int il = 0; il < 4; ++il) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(2 * il, scales, sc1, m1);
            get_scale_min_k4(2 * il + 1, scales, sc2, m2);
            float d1 = d * (float)sc1, min1 = dmin * (float)m1;
            float d2 = d * (float)sc2, min2 = dmin * (float)m2;
            uint8_t qb = qs[il * 32 + lane];
            int h1 = (qh_byte & (1u << (2 * il)))     ? 16 : 0;
            int h2 = (qh_byte & (1u << (2 * il + 1))) ? 16 : 0;
            sum += (d1 * (float)((qb & 0xF) + h1) - min1) * xb[il * 64 + lane]
                 + (d2 * (float)((qb >> 4)  + h2) - min2) * xb[il * 64 + 32 + lane];
        }
    }
    return warp_reduce_sum(sum);
}

// 4-warp Split-K Q5_K HC down + SiLU (260 blocks on 40 CUs, full bandwidth!)
extern "C" __global__ void mtp_hc_down_silu_q5k(const uint8_t* __restrict__ W,
                                                const float* __restrict__ xn,
                                                const MtpStepParams* __restrict__ mp,
                                                float* __restrict__ lo_inj,
                                                int K, int M, int n_lo, float scale_out) {
    if (!mp->active) return;
    int row_idx = blockIdx_x;
    if (row_idx >= M) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int nb = K >> 8;
    const uint8_t* row = W + (uint64_t)row_idx * (uint64_t)nb * 176ULL;
    float sum = 0.0f;
    for (int ib = wid; ib < nb; ib += 4) {
        const uint8_t* blk = row + (uint64_t)ib * 176ULL;
        float d = f16_to_f32(*(const uint16_t*)blk);
        float dmin = f16_to_f32(*(const uint16_t*)(blk + 2));
        const uint8_t* scales = blk + 4;
        uint8_t qh_byte = blk[16 + lane];
        const uint8_t* qs = blk + 48;
        const float* xb = xn + (ib << 8);
        #pragma unroll
        for (int il = 0; il < 4; ++il) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(2 * il, scales, sc1, m1);
            get_scale_min_k4(2 * il + 1, scales, sc2, m2);
            float d1 = d * (float)sc1, min1 = dmin * (float)m1;
            float d2 = d * (float)sc2, min2 = dmin * (float)m2;
            uint8_t qb = qs[il * 32 + lane];
            int h1 = (qh_byte & (1u << (2 * il)))     ? 16 : 0;
            int h2 = (qh_byte & (1u << (2 * il + 1))) ? 16 : 0;
            sum += (d1 * (float)((qb & 0xF) + h1) - min1) * xb[il * 64 + lane]
                 + (d2 * (float)((qb >> 4)  + h2) - min2) * xb[il * 64 + 32 + lane];
        }
    }
    sum = warp_reduce_sum(sum);
    __shared__ float sw[4];
    if (lane == 0) sw[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float v = (sw[0] + sw[1] + sw[2] + sw[3]) * scale_out;
        lo_inj[row_idx] = (row_idx < n_lo) ? siluf(v) : v;
    }
}

extern "C" __global__ void mtp_hc_up_mix_q5k(const uint8_t* __restrict__ W_up,
                                             const float* __restrict__ lo,
                                             const float* __restrict__ xn,
                                             const MtpStepParams* __restrict__ mp,
                                             float* __restrict__ mixed,
                                             int d_model, int n_lo) {
    if (!mp->active) return;
    int j = (blockIdx_x * (blockDim_x >> 5)) + (threadIdx_x >> 5);
    if (j >= d_model) return;
    int lane = threadIdx_x & 31;
    uint64_t row_bytes = (uint64_t)(n_lo >> 8) * 176ULL;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float g = dot_q5_k_fp32_single(W_up + (uint64_t)(s * d_model + j) * row_bytes, lo, n_lo, lane);
        if (lane == 0) acc += xn[s * d_model + j] * sigmoidf(g);
    }
    if (lane == 0) mixed[j] = acc * 0.25f;
}

extern "C" __global__ void mtp_gemv_q5k(const uint8_t* __restrict__ W,
                                        const float* __restrict__ x,
                                        const MtpStepParams* __restrict__ mp,
                                        float* __restrict__ y,
                                        int K, int M) {
    if (!mp->active) return;
    int warp = (blockIdx_x * (blockDim_x >> 5)) + (threadIdx_x >> 5);
    if (warp >= M) return;
    int lane = threadIdx_x & 31;
    const uint8_t* row = W + (uint64_t)warp * (uint64_t)(K >> 8) * 176ULL;
    float s = dot_q5_k_fp32_single(row, x, K, lane);
    if (lane == 0) y[warp] = s;
}

extern "C" __global__ void mtp_gemv_q5k_hc_combine(const uint8_t* __restrict__ W,
                                                   const float* __restrict__ x,
                                                   const float* __restrict__ inj,
                                                   const MtpStepParams* __restrict__ mp,
                                                   float* __restrict__ res_hc,
                                                   int K, int d_model) {
    if (!mp->active) return;
    int j = (blockIdx_x * (blockDim_x >> 5)) + (threadIdx_x >> 5);
    if (j >= d_model) return;
    int lane = threadIdx_x & 31;
    const uint8_t* row = W + (uint64_t)j * (uint64_t)(K >> 8) * 176ULL;
    float b = dot_q5_k_fp32_single(row, x, K, lane);
    if (lane == 0) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) res_hc[s * d_model + j] += b * (2.0f * sigmoidf(inj[s]));
    }
}

// MTP input prep:
// 1. e = rms_norm_2048(embed(mp->tok), enorm)
// 2. h = rms_norm_8192(h_pool + mp->h_src_offset, hnorm)  (ONE 8192-wide RMSNorm per qwen4exp.cpp:329!)
// 3. Writes eh_in[s, 0..4095] = [e[0..2047], h[s*2048 .. (s+1)*2048-1]] for s=0..3
extern "C" __global__ void mtp_prep_eh_in(const uint8_t* __restrict__ tok_embd,
                                          const float* __restrict__ enorm_w,
                                          const float* __restrict__ hnorm_w,
                                          const float* __restrict__ h_pool,
                                          const MtpStepParams* __restrict__ mp,
                                          float* __restrict__ eh_in) { // [4, 4096]
    if (!mp->active) return;
    // Block 0: embed + enorm -> eh_in[s, 0..2047] for s=0..3
    // Block 1: 8192-wide hnorm -> eh_in[s, 2048..4095] for s=0..3
    static const int8_t kvalues[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    __shared__ float sw[8];

    if (blockIdx_x == 0) {
        const uint8_t* row = tok_embd + (uint64_t)mp->tok * 64ULL * 18ULL;
        float sq = 0.0f;
        for (int i = tid; i < 2048; i += 256) {
            int ib = i >> 5, j = i & 31;
            const uint8_t* blk = row + (uint64_t)ib * 18ULL;
            float d = f16_to_f32(*(const uint16_t*)blk);
            uint8_t b = blk[2 + (j & 15)];
            float v = d * (float)kvalues[(j < 16) ? (b & 0xF) : (b >> 4)];
            eh_in[i] = v; // temp store
            sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = sw[0]+sw[1]+sw[2]+sw[3]+sw[4]+sw[5]+sw[6]+sw[7];
            sw[0] = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);
        }
        __syncthreads();
        float inv = sw[0];
        for (int i = tid; i < 2048; i += 256) {
            float v = eh_in[i] * inv * enorm_w[i];
            eh_in[0 * 4096 + i] = v;
            eh_in[1 * 4096 + i] = v;
            eh_in[2 * 4096 + i] = v;
            eh_in[3 * 4096 + i] = v;
        }
    } else {
        const float* h_src = h_pool + mp->h_src_offset;
        float sq = 0.0f;
        for (int i = tid; i < 8192; i += 256) {
            float v = h_src[i]; sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = sw[0]+sw[1]+sw[2]+sw[3]+sw[4]+sw[5]+sw[6]+sw[7];
            sw[0] = rsqrtf(tot * (1.0f / 8192.0f) + 1e-6f);
        }
        __syncthreads();
        float inv = sw[0];
        for (int i = tid; i < 8192; i += 256) {
            int s = i >> 11;
            int j = i & 2047;
            eh_in[s * 4096 + 2048 + j] = h_src[i] * inv * hnorm_w[i];
        }
    }
}

// eh_proj: [4096, 2048] Q5_K applied to all 4 streams [4, 4096] -> res_hc [4, 2048]
// Uniform-lane SGPR FP32, reads W_eh ONCE for all 4 streams simultaneously!
extern "C" __global__ void mtp_eh_proj_q5k(const uint8_t* __restrict__ W_eh,
                                           const float* __restrict__ eh_in, // [4, 4096]
                                           const MtpStepParams* __restrict__ mp,
                                           float* __restrict__ res_hc) {    // [4, 2048]
    if (!mp->active) return;
    int row = blockIdx_x * (blockDim_x >> 5) + (threadIdx_x >> 5);
    if (row >= 2048) return;
    int lane = threadIdx_x & 31;
    const uint8_t* rw = W_eh + (uint64_t)row * 16ULL * 176ULL;
    int8_t tok[4] = {0, 1, 2, 3};
    float vals[4];
    dot1_q5k_fp32_na<4>(rw, eh_in, tok, nullptr, 4096, lane, vals);
    if (lane == 0) {
        res_hc[0 * 2048 + row] = vals[0];
        res_hc[1 * 2048 + row] = vals[1];
        res_hc[2 * 2048 + row] = vals[2];
        res_hc[3 * 2048 + row] = vals[3];
    }
}

// MTP blk.40 Shared Expert + MoE Gate+Up+SiLU (uniform-lane SGPR FP32 Q5_K!)
extern "C" __global__ void mtp_moe_sh_gate_up_q5k(const uint8_t* __restrict__ w_gate_exps,
                                                  const uint8_t* __restrict__ w_up_exps,
                                                  const uint8_t* __restrict__ w_gate_sh,
                                                  const uint8_t* __restrict__ w_up_sh,
                                                  const float* __restrict__ x,
                                                  const int* __restrict__ top_ids,
                                                  const MtpStepParams* __restrict__ mp,
                                                  float* __restrict__ moe_mid,
                                                  float* __restrict__ shexp_mid) {
    if (!mp->active) return;
    int slot = blockIdx_y; // 0..7 routed, 8 = shared
    int row = blockIdx_x * (blockDim_x >> 5) + (threadIdx_x >> 5);
    if (row >= 512) return;
    int lane = threadIdx_x & 31;
    uint64_t rb = 8ULL * 176ULL;
    if (slot == 8) {
        float g = dot_q5_k_fp32_single(w_gate_sh + (uint64_t)row * rb, x, 2048, lane);
        float u = dot_q5_k_fp32_single(w_up_sh   + (uint64_t)row * rb, x, 2048, lane);
        if (lane == 0) shexp_mid[row] = siluf(g) * u;
        return;
    }
    int exp_id = top_ids[slot];
    uint64_t off = ((uint64_t)exp_id * 512ULL + (uint64_t)row) * rb;
    float g = dot_q5_k_fp32_single(w_gate_exps + off, x, 2048, lane);
    float u = dot_q5_k_fp32_single(w_up_exps   + off, x, 2048, lane);
    if (lane == 0) moe_mid[slot * 512 + row] = siluf(g) * u;
}

// MTP blk.40 MoE Down + Shared Expert Down (uniform-lane SGPR FP32 Q5_K) + HC Combine!
extern "C" __global__ void mtp_moe_sh_down_hc_q5k(const uint8_t* __restrict__ w_down_exps,
                                                  const uint8_t* __restrict__ w_down_sh,
                                                  const float* __restrict__ w_gate_inp_sh,
                                                  const float* __restrict__ moe_mid,
                                                  const float* __restrict__ shexp_mid,
                                                  const float* __restrict__ x_in,
                                                  const int* __restrict__ top_ids,
                                                  const float* __restrict__ top_weights,
                                                  const float* __restrict__ inj,
                                                  const MtpStepParams* __restrict__ mp,
                                                  float* __restrict__ res_hc) {
    if (!mp->active) return;
    __shared__ float s_sh_gate;
    __shared__ float s_w[8];
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    const float4_t* x4 = (const float4_t*)x_in;
    const float4_t* w4 = (const float4_t*)w_gate_inp_sh;
    float gdot = 0.0f;
    for (int i = tid; i < 512; i += 256) {
        float4_t a = x4[i], b = w4[i];
        gdot += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
    }
    gdot = warp_reduce_sum(gdot);
    if (lane == 0) s_w[wid] = gdot;
    __syncthreads();
    if (tid == 0) s_sh_gate = sigmoidf(s_w[0]+s_w[1]+s_w[2]+s_w[3]+s_w[4]+s_w[5]+s_w[6]+s_w[7]);
    __syncthreads();

    int row = blockIdx_x * 8 + wid;
    if (row >= 2048) return;
    uint64_t rb = 2ULL * 176ULL;
    float sh_val = dot_q5_k_fp32_single(w_down_sh + (uint64_t)row * rb, shexp_mid, 512, lane);
    uint64_t exp_stride = 2048ULL * rb;
    float acc = 0.0f;
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        int exp_id = top_ids[slot];
        float w = top_weights[slot];
        float v = dot_q5_k_fp32_single(w_down_exps + (uint64_t)exp_id * exp_stride + (uint64_t)row * rb,
                                       moe_mid + slot * 512, 512, lane);
        if (lane == 0) acc += w * v;
    }
    if (lane == 0) {
        float b = acc + sh_val * s_sh_gate;
        #pragma unroll
        for (int s = 0; s < 4; ++s) res_hc[s * 2048 + row] += b * (2.0f * sigmoidf(inj[s]));
    }
}

// Single-token MTP helpers (using MtpStepParams*)
extern "C" __global__ void mtp_attn_q_norm_rope(const float* __restrict__ q_full,
                                                const float* __restrict__ q_norm_w,
                                                const MtpStepParams* __restrict__ mp,
                                                float* __restrict__ q_out,
                                                float* __restrict__ gate_out,
                                                float rope_base, float eps) {
    if (!mp->active) return;
    int h = blockIdx_x, lane = threadIdx_x & 31, pos = mp->pos;
    const float* src_q = q_full + h * 512, *src_g = src_q + 256;
    float* dq = q_out + h * 256, *dg = gate_out + h * 256;
    float sq = 0.0f;
    #pragma unroll
    for (int i = lane; i < 256; i += 32) { float v = src_q[i]; sq += v*v; dg[i] = src_g[i]; }
    float inv = rsqrtf(bcast0_f32(warp_reduce_sum(sq)) * (1.0f/256.0f) + eps);
    float x0 = src_q[lane]*inv*q_norm_w[lane], x1 = src_q[lane+32]*inv*q_norm_w[lane+32];
    float theta = (float)pos * __ocml_pow_f32(rope_base, -2.0f * (float)lane / 64.0f);
    float ct = cosf(theta), st = sinf(theta);
    dq[lane] = x0*ct - x1*st; dq[lane+32] = x0*st + x1*ct;
    #pragma unroll
    for (int i = 64 + lane; i < 256; i += 32) dq[i] = src_q[i] * inv * q_norm_w[i];
}

extern "C" __global__ void mtp_attn_kv_store(const float* __restrict__ k_in,
                                             const float* __restrict__ v_in,
                                             const float* __restrict__ k_norm_w,
                                             const MtpStepParams* __restrict__ mp,
                                             uint16_t* __restrict__ k_cache,
                                             uint16_t* __restrict__ v_cache,
                                             float rope_base, float eps) {
    if (!mp->active) return;
    int h = blockIdx_x, lane = threadIdx_x & 31, pos = mp->pos;
    const float* sk = k_in + h * 256, *sv = v_in + h * 256;
    float sq = 0.0f;
    #pragma unroll
    for (int i = lane; i < 256; i += 32) { float v = sk[i]; sq += v*v; }
    float inv = rsqrtf(bcast0_f32(warp_reduce_sum(sq)) * (1.0f/256.0f) + eps);
    float x0 = sk[lane]*inv*k_norm_w[lane], x1 = sk[lane+32]*inv*k_norm_w[lane+32];
    float theta = (float)pos * __ocml_pow_f32(rope_base, -2.0f * (float)lane / 64.0f);
    float ct = cosf(theta), st = sinf(theta);
    float k0 = x0*ct - x1*st, k1 = x0*st + x1*ct;
    if (!mp->kv_q8) {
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
        store_q8_group32(k0, (int8_t*)(dk + 0),  (uint16_t*)(dk + 256) + 0, lane);
        store_q8_group32(k1, (int8_t*)(dk + 32), (uint16_t*)(dk + 256) + 1, lane);
        #pragma unroll
        for (int g = 2; g < 8; ++g) {
            store_q8_group32(sk[g * 32 + lane] * inv * k_norm_w[g * 32 + lane],
                             (int8_t*)(dk + g * 32), (uint16_t*)(dk + 256) + g, lane);
        }
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            store_q8_group32(sv[g * 32 + lane], (int8_t*)(dv + g * 32), (uint16_t*)(dv + 256) + g, lane);
        }
    }
}

extern "C" __global__ void mtp_idx_k_store_pool(const float* __restrict__ k_raw_in,
                                                const float* __restrict__ k_norm_w,
                                                const MtpStepParams* __restrict__ mp,
                                                uint16_t* __restrict__ idx_k_raw,
                                                uint16_t* __restrict__ idx_k_pool,
                                                float rope_base, float eps) {
    if (!mp->active) return;
    int lane = threadIdx_x & 31, pos = mp->pos;
    uint16_t* raw_dst = idx_k_raw + (uint64_t)pos * 128ULL;
    #pragma unroll
    for (int i = lane; i < 128; i += 32) raw_dst[i] = f32_to_f16(k_raw_in[i]);
    if (((pos + 1) & 3) != 0) return;
    int pool_id = pos >> 2, pos0 = pool_id << 2;
    float mean_v[4], sq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int i = lane + r * 32;
        float m = 0.25f * (f16_to_f32(idx_k_raw[(uint64_t)(pos0+0)*128ULL + i])
                         + f16_to_f32(idx_k_raw[(uint64_t)(pos0+1)*128ULL + i])
                         + f16_to_f32(idx_k_raw[(uint64_t)(pos0+2)*128ULL + i])
                         + k_raw_in[i]);
        mean_v[r] = m; sq += m * m;
    }
    float inv = rsqrtf(bcast0_f32(warp_reduce_sum(sq)) * (1.0f/128.0f) + eps);
    uint16_t* dst = idx_k_pool + (uint64_t)pool_id * 128ULL;
    float x0 = mean_v[0]*inv*k_norm_w[lane], x1 = mean_v[1]*inv*k_norm_w[lane+32];
    float theta = (float)pos0 * __ocml_pow_f32(rope_base, -2.0f * (float)lane / 64.0f);
    float ct = cosf(theta), st = sinf(theta);
    dst[lane] = f32_to_f16(x0*ct - x1*st); dst[lane+32] = f32_to_f16(x0*st + x1*ct);
    dst[lane+64] = f32_to_f16(mean_v[2]*inv*k_norm_w[lane+64]);
    dst[lane+96] = f32_to_f16(mean_v[3]*inv*k_norm_w[lane+96]);
}

extern "C" __global__ void mtp_idx_q_norm_rope(float* __restrict__ q_idx,
                                               const float* __restrict__ q_norm_w,
                                               const MtpStepParams* __restrict__ mp,
                                               float rope_base, float eps) {
    if (!mp->active || !mp->use_sparse) return;
    int h = blockIdx_x, lane = threadIdx_x & 31, pos = mp->pos;
    float* qh = q_idx + h * 128;
    float v0 = qh[lane], v1 = qh[lane+32], v2 = qh[lane+64], v3 = qh[lane+96];
    float inv = rsqrtf(bcast0_f32(warp_reduce_sum(v0*v0+v1*v1+v2*v2+v3*v3)) * (1.0f/128.0f) + eps);
    float x0 = v0*inv*q_norm_w[lane], x1 = v1*inv*q_norm_w[lane+32];
    float theta = (float)pos * __ocml_pow_f32(rope_base, -2.0f * (float)lane / 64.0f);
    float ct = cosf(theta), st = sinf(theta);
    qh[lane] = x0*ct - x1*st; qh[lane+32] = x0*st + x1*ct;
    qh[lane+64] = v2*inv*q_norm_w[lane+64]; qh[lane+96] = v3*inv*q_norm_w[lane+96];
}

extern "C" __global__ void mtp_idx_score_pools(const float* __restrict__ q_idx,
                                               const uint16_t* __restrict__ idx_k_pool,
                                               const MtpStepParams* __restrict__ mp,
                                               float* __restrict__ scores) {
    if (!mp->active || !mp->use_sparse) return;
    int n_pool = mp->n_pool;
    int tid = threadIdx_x;
    __shared__ f16x2_t s_q2[256];
    for (int i = tid; i < 256; i += blockDim_x) {
        f16x2_t p = { (_Float16)q_idx[2 * i], (_Float16)q_idx[2 * i + 1] };
        s_q2[i] = p;
    }
    __syncthreads();
    int sub_id = blockIdx_x * (blockDim_x >> 4) + (tid >> 4);
    int n_subs = gridDim_x * (blockDim_x >> 4);
    int lane = tid & 31, sub_l = tid & 15, pair_off = sub_l << 2;
    for (int p = sub_id; p < n_pool; p += n_subs) {
        const f16x2_t* kp2 = (const f16x2_t*)(idx_k_pool + (uint64_t)p * 128ULL) + pair_off;
        f16x2_t k0 = kp2[0], k1 = kp2[1], k2 = kp2[2], k3 = kp2[3];
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const f16x2_t* qh = s_q2 + h * 64 + pair_off;
            float acc = 0.0f;
            acc = __builtin_amdgcn_fdot2(qh[0], k0, acc, false);
            acc = __builtin_amdgcn_fdot2(qh[1], k1, acc, false);
            acc = __builtin_amdgcn_fdot2(qh[2], k2, acc, false);
            acc = __builtin_amdgcn_fdot2(qh[3], k3, acc, false);
            float s = subwarp16_reduce_sum(acc, lane);
            if (sub_l == 0 && s > 0.0f) total += s;
        }
        if (sub_l == 0) scores[p] = total * 0.08838834764831845f;
    }
}

extern "C" __global__ void mtp_idx_select_top512(const float* __restrict__ scores,
                                                 const MtpStepParams* __restrict__ mp,
                                                 int* __restrict__ top_pools) {
    if (!mp->active || !mp->use_sparse) return;
    select_top512_2pass(scores, mp->n_pool, mp->n_top_pools, top_pools);
}

// Fused 8-Q-heads-per-KV-head 16-Split Attention for blk.40! Grid=(2, 16), Block=256 (32 WGs!)
extern "C" __global__ void mtp_sparse_gqa_split(const float* __restrict__ q_all,
                                                const uint16_t* __restrict__ k_cache,
                                                const uint16_t* __restrict__ v_cache,
                                                const int* __restrict__ top_pools,
                                                const MtpStepParams* __restrict__ mp,
                                                float* __restrict__ sp_m,
                                                float* __restrict__ sp_l,
                                                float* __restrict__ sp_o) {
    if (!mp->active) return;
    const int hk = blockIdx_x, sp = blockIdx_y;
    const int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    const int hq = hk * 8 + wid;
    const float* qh = q_all + hq * 256;
    float qreg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) qreg[r] = qh[r * 32 + lane];
    int seq_len = mp->seq_len, use_sparse = mp->use_sparse, n_top = mp->n_top_pools;
    int n_tail = seq_len & 3, tail_start = seq_len - n_tail;
    int total_items = use_sparse ? (n_top * 4 + n_tail) : seq_len;

    __shared__ uint16_t s_k[4][256], s_v[4][256];
    int is_v = tid >> 7, pair = tid & 127;
    float m_val = -1e30f, l_val = 0.0f;
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int base = 0; base < total_items; base += 64) {
        int idx0 = base + sp * 4;
        if (idx0 >= total_items) break;
        int n_valid = total_items - idx0;
        if (n_valid > 4) n_valid = 4;
        int pool_base = (use_sparse && idx0 < n_top * 4) ? (top_pools[idx0 >> 2] << 2) : 0;
        const uint16_t* src_cache = is_v ? v_cache : k_cache;
        uint32_t* dst_lds = (uint32_t*)(is_v ? &s_v[0][0] : &s_k[0][0]);
        uint16_t* dst_lds16 = is_v ? &s_v[0][0] : &s_k[0][0];
        const int kv_q8 = mp->kv_q8;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < n_valid) {
                int idx = idx0 + c;
                int kv_pos = !use_sparse ? idx : (idx < n_top * 4 ? (pool_base + c) : (tail_start + idx - n_top * 4));
                if (!kv_q8) {
                    const uint32_t* kv2 = (const uint32_t*)(src_cache + ((uint64_t)kv_pos * 2ULL + (uint64_t)hk) * 256ULL);
                    dst_lds[c * 128 + pair] = kv2[pair];
                } else {
                    const uint8_t* row = (const uint8_t*)src_cache + ((uint64_t)kv_pos * 2ULL + (uint64_t)hk) * 272ULL;
                    float sc = f16_to_f32(*(const uint16_t*)(row + 256 + ((pair >> 4) << 1)));
                    uint16_t q2 = *(const uint16_t*)(row + (pair << 1));
                    dst_lds16[c * 256 + (pair << 1) + 0] = f32_to_f16(sc * (float)(int8_t)(q2 & 0xFFu));
                    dst_lds16[c * 256 + (pair << 1) + 1] = f32_to_f16(sc * (float)(int8_t)(q2 >> 8));
                }
            }
        }
        __syncthreads();
        for (int c = 0; c < n_valid; ++c) {
            float dot = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) dot += qreg[r] * f16_to_f32(s_k[c][r * 32 + lane]);
            float score = bcast0_f32(warp_reduce_sum(dot)) * 0.0625f;
            float m_new = (score > m_val) ? score : m_val;
            float alpha = expf(m_val - m_new), beta = expf(score - m_new);
            l_val = l_val * alpha + beta;
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] = acc[r] * alpha + beta * f16_to_f32(s_v[c][r * 32 + lane]);
            m_val = m_new;
        }
        __syncthreads();
    }
    int meta_idx = hq * 16 + sp;
    if (lane == 0) { sp_m[meta_idx] = m_val; sp_l[meta_idx] = l_val; }
    float* out_sp = sp_o + (uint64_t)meta_idx * 256ULL;
    #pragma unroll
    for (int r = 0; r < 8; ++r) out_sp[r * 32 + lane] = acc[r];
}

extern "C" __global__ void mtp_sparse_gqa_merge(const float* __restrict__ sp_m,
                                                const float* __restrict__ sp_l,
                                                const float* __restrict__ sp_o,
                                                const float* __restrict__ gate_all,
                                                const MtpStepParams* __restrict__ mp,
                                                float* __restrict__ out_all) {
    if (!mp->active) return;
    int hq = blockIdx_x, tid = threadIdx_x;
    int base = hq * 16;
    float mg = -1e30f;
    float ml[16], ll[16];
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
        ml[s] = sp_m[base + s]; ll[s] = sp_l[base + s];
        if (ml[s] > mg) mg = ml[s];
    }
    float lg = 0.0f, og = 0.0f;
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
        float e = (ll[s] > 0.0f) ? expf(ml[s] - mg) : 0.0f;
        lg += ll[s] * e;
        og += sp_o[(uint64_t)(base + s) * 256ULL + tid] * e;
    }
    out_all[hq * 256 + tid] = ((lg > 0.0f) ? (og / lg) : 0.0f) * sigmoidf(gate_all[hq * 256 + tid]);
}

extern "C" __global__ void mtp_sparse_gqa_attn(const float* __restrict__ q_all,
                                               const float* __restrict__ gate_all,
                                               const uint16_t* __restrict__ k_cache,
                                               const uint16_t* __restrict__ v_cache,
                                               const int* __restrict__ top_pools,
                                               const MtpStepParams* __restrict__ mp,
                                               float* __restrict__ out_all) {
    const int hq = blockIdx_x, hk = hq >> 3;
    const int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    const float* qh = q_all + hq * 256, *gh = gate_all + hq * 256;
    float* oh = out_all + hq * 256;
    float qreg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) qreg[r] = qh[r * 32 + lane];
    const int seq_len = mp->seq_len, use_sparse = mp->use_sparse, n_top_pools = mp->n_top_pools;
    int n_tail = seq_len & 3, tail_start = seq_len - n_tail;
    int total_items = use_sparse ? (n_top_pools * 4 + n_tail) : seq_len;
    float m_val = -1e30f, l_val = 0.0f, acc[8] = {0,0,0,0,0,0,0,0};
    for (int idx = wid; idx < total_items; idx += 8) {
        int kv_pos = !use_sparse ? idx : (idx < n_top_pools * 4 ? ((top_pools[idx >> 2] << 2) + (idx & 3)) : (tail_start + idx - n_top_pools * 4));
        const uint16_t* kp = k_cache + ((uint64_t)kv_pos * 2ULL + (uint64_t)hk) * 256ULL;
        const uint16_t* vp = v_cache + ((uint64_t)kv_pos * 2ULL + (uint64_t)hk) * 256ULL;
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) dot += qreg[r] * f16_to_f32(kp[r * 32 + lane]);
        float score = bcast0_f32(warp_reduce_sum(dot)) * 0.0625f;
        float m_new = (score > m_val) ? score : m_val;
        float alpha = expf(m_val - m_new), beta = expf(score - m_new);
        l_val = l_val * alpha + beta;
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = acc[r] * alpha + beta * f16_to_f32(vp[r * 32 + lane]);
        m_val = m_new;
    }
    __shared__ float s_m[8], s_l[8], s_acc[8][256];
    if (lane == 0) { s_m[wid] = m_val; s_l[wid] = l_val; }
    #pragma unroll
    for (int r = 0; r < 8; ++r) s_acc[wid][r * 32 + lane] = acc[r];
    __syncthreads();
    float mg = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (s_m[w] > mg) mg = s_m[w];
    float lg = 0.0f, og = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { float ew = expf(s_m[w] - mg); lg += s_l[w]*ew; og += s_acc[w][tid]*ew; }
    oh[tid] = ((lg > 0.0f) ? (og / lg) : 0.0f) * sigmoidf(gh[tid]);
}

extern "C" __global__ void mtp_gemv_bf16_cond(const uint16_t* __restrict__ W,
                                              const float* __restrict__ x,
                                              const MtpStepParams* __restrict__ mp,
                                              float* __restrict__ y,
                                              int K, int M, int only_when_sparse) {
    if (!mp->active || (only_when_sparse && !mp->use_sparse)) return;
    int warp = (blockIdx_x * (blockDim_x >> 5)) + (threadIdx_x >> 5);
    if (warp >= M) return;
    int lane = threadIdx_x & 31;
    const uint32_t* row2 = (const uint32_t*)(W + (uint64_t)warp * (uint64_t)K);
    float sum = 0.0f;
    int K2 = K >> 1;
    for (int i = lane; i < K2; i += 32) {
        uint32_t p = row2[i];
        sum += bf16_to_f32((uint16_t)(p & 0xFFFFu)) * x[2*i]
             + bf16_to_f32((uint16_t)(p >> 16))      * x[2*i+1];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[warp] = sum;
}

extern "C" __global__ void mtp_router_gemv_f32(const float* __restrict__ W,
                                               const float* __restrict__ x,
                                               const MtpStepParams* __restrict__ mp,
                                               float* __restrict__ out, int K, int M) {
    if (!mp->active) return;
    int row = blockIdx_x;
    if (row >= M) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    const float4_t* w4 = (const float4_t*)(W + (uint64_t)row * (uint64_t)K);
    const float4_t* x4 = (const float4_t*)x;
    float sum = 0.0f;
    for (int i = tid; i < (K >> 2); i += 128) {
        float4_t a = w4[i], b = x4[i]; sum += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
    }
    sum = warp_reduce_sum(sum);
    __shared__ float sw[4];
    if (lane == 0) sw[wid] = sum;
    __syncthreads();
    if (tid == 0) out[row] = sw[0]+sw[1]+sw[2]+sw[3];
}

extern "C" __global__ void mtp_router_topk8(const float* __restrict__ rl, const MtpStepParams* __restrict__ mp, int* __restrict__ ti, float* __restrict__ tw) {
    if (!mp->active) return;
    int lane = threadIdx_x & 31;
    float vals[8], lmax = -1e30f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) { vals[r] = rl[r*32 + lane]; if (vals[r] > lmax) lmax = vals[r]; }
    for (int d = 16; d > 0; d >>= 1) {
        int b = __builtin_amdgcn_ds_bpermute(((lane + d < 32) ? (lane + d) : lane) << 2, __builtin_bit_cast(int, lmax));
        float o = __builtin_bit_cast(float, b);
        if (o > lmax) lmax = o;
    }
    float gmax = bcast0_f32(lmax), lsum = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) { vals[r] = expf(vals[r] - gmax); lsum += vals[r]; }
    float inv_sum = 1.0f / bcast0_f32(warp_reduce_sum(lsum));
    __shared__ float s_probs[256];
    #pragma unroll
    for (int r = 0; r < 8; ++r) s_probs[r*32 + lane] = vals[r] * inv_sum;
    __syncthreads();
    if (lane == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int best_id = 0; float best_p = -1.0f;
            for (int e = 0; e < 256; ++e) { float p = s_probs[e]; if (p > best_p) { best_p = p; best_id = e; } }
            ti[k] = best_id; tw[k] = best_p; wsum += best_p; s_probs[best_id] = -2.0f;
        }
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.125f;
        for (int k = 0; k < 8; ++k) tw[k] *= inv_w;
    }
}

extern "C" __global__ void mtp_grouped_rms_norm(const float* __restrict__ x,
                                                const float* __restrict__ w,
                                                const MtpStepParams* __restrict__ mp,
                                                float* __restrict__ out, float eps) {
    if (!mp->active) return;
    int g = blockIdx_x, tid = threadIdx_x;
    const float4_t* xg = (const float4_t*)(x + g * 2048);
    const float4_t* wg = (const float4_t*)(w + g * 2048);
    float4_t* og = (float4_t*)(out + g * 2048);
    float sq = 0.0f;
    for (int i = tid; i < 512; i += 256) { float4_t v = xg[i]; sq += v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w; }
    sq = warp_reduce_sum(sq);
    __shared__ float sw[8];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    if (tid == 0) sw[0] = rsqrtf((sw[0]+sw[1]+sw[2]+sw[3]+sw[4]+sw[5]+sw[6]+sw[7]) * (1.0f/2048.0f) + eps);
    __syncthreads();
    float inv = sw[0];
    for (int i = tid; i < 512; i += 256) {
        float4_t v = xg[i], ww = wg[i], o;
        o.x = v.x*inv*ww.x; o.y = v.y*inv*ww.y; o.z = v.z*inv*ww.z; o.w = v.w*inv*ww.w;
        og[i] = o;
    }
}

extern "C" __global__ void mtp_lmhead_q6k(const uint8_t* __restrict__ W,
                                          const Q8_1_Blk* __restrict__ xq,
                                          float* __restrict__ y, int K, int M) {
    int warp = (blockIdx_x * (blockDim_x >> 5)) + (threadIdx_x >> 5);
    if (warp >= M) return;
    int lane = threadIdx_x & 31;
    const uint8_t* row = W + (uint64_t)warp * (uint64_t)(K >> 8) * 210ULL;
    float s = dot_q6_k_q8_1_single(row, xq, K, lane);
    if (lane == 0) y[warp] = s;
}

// One-time startup GPU quantizer: output.weight (Q6_K, 417 MB) -> Asymmetric Bit-Plane Q3_64 (222.5 MB, ~3 ms!)
// Used ONLY for blk.40 speculative drafting (100% of 248,320 vocab; trunk ALWAYS verifies with exact Q6_K!)
// Layout per 64-weight block: 6 x uint32_t bit-planes (b0_lo,b1_lo,b2_lo,b0_hi,b1_hi,b2_hi) + 1 x uint32_t (d_f16 | min_f16<<16)
extern "C" __global__ void quantize_q6k_to_q3_64_lmhead(const uint8_t* __restrict__ W_q6k,
                                                        uint32_t* __restrict__ out_qs, // [V, K/64, 6]
                                                        uint32_t* __restrict__ out_dm, // [V, K/64] (f16 d | f16 wmin<<16)
                                                        int K, int V) {
    int warp = (blockIdx_x * (blockDim_x >> 5)) + (threadIdx_x >> 5);
    if (warp >= V) return;
    int lane = threadIdx_x & 31;
    int is = lane >> 4;
    int nb_q6 = K >> 8;
    int nb_q3 = K >> 6;
    const uint8_t* row = W_q6k + (uint64_t)warp * (uint64_t)nb_q6 * 210ULL;
    uint32_t* dst_qs = out_qs + (uint64_t)warp * (uint64_t)nb_q3 * 6ULL;
    uint32_t* dst_dm = out_dm + (uint64_t)warp * (uint64_t)nb_q3;

    for (int ib = 0; ib < nb_q6; ++ib) {
        const uint8_t* blk = row + (uint64_t)ib * 210ULL;
        const uint8_t* ql = blk, *qh = blk + 128;
        const int8_t* sc = (const int8_t*)(blk + 192);
        float d6 = f16_to_f32(*(const uint16_t*)(blk + 208));
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* qlp = ql + 64 * h, *qhp = qh + 32 * h;
            const int8_t* scp = sc + 8 * h;
            uint8_t ql0 = qlp[lane], ql1 = qlp[lane + 32], qhv = qhp[lane];
            float w1 = d6 * (float)scp[is + 0] * (float)((int)((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32);
            float w2 = d6 * (float)scp[is + 2] * (float)((int)((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32);
            float w3 = d6 * (float)scp[is + 4] * (float)((int)((ql0 >> 4)  | (((qhv >> 4) & 3) << 4)) - 32);
            float w4 = d6 * (float)scp[is + 6] * (float)((int)((ql1 >> 4)  | (((qhv >> 6) & 3) << 4)) - 32);

            // Block 0 of h: (w1, w2)
            {
                int q3_b = ib * 4 + h * 2 + 0;
                float wmin = warp_reduce_min_f32((w1 < w2) ? w1 : w2, lane);
                float wmax = warp_reduce_max_f32((w1 > w2) ? w1 : w2, lane);
                float d3 = (wmax - wmin) * (1.0f / 7.0f);
                float id = (wmax > wmin) ? (7.0f / (wmax - wmin)) : 0.0f;
                int q1 = (int)((w1 - wmin) * id + 0.5f); if (q1 < 0) q1 = 0; if (q1 > 7) q1 = 7;
                int q2 = (int)((w2 - wmin) * id + 0.5f); if (q2 < 0) q2 = 0; if (q2 > 7) q2 = 7;
                uint32_t b0_lo = __builtin_amdgcn_ballot_w32(q1 & 1);
                uint32_t b1_lo = __builtin_amdgcn_ballot_w32(q1 & 2);
                uint32_t b2_lo = __builtin_amdgcn_ballot_w32(q1 & 4);
                uint32_t b0_hi = __builtin_amdgcn_ballot_w32(q2 & 1);
                uint32_t b1_hi = __builtin_amdgcn_ballot_w32(q2 & 2);
                uint32_t b2_hi = __builtin_amdgcn_ballot_w32(q2 & 4);
                if (lane == 0) {
                    uint32_t* o = dst_qs + (uint64_t)q3_b * 6ULL;
                    o[0] = b0_lo; o[1] = b1_lo; o[2] = b2_lo;
                    o[3] = b0_hi; o[4] = b1_hi; o[5] = b2_hi;
                    dst_dm[q3_b] = (uint32_t)f32_to_f16(d3) | ((uint32_t)f32_to_f16(wmin) << 16);
                }
            }
            // Block 1 of h: (w3, w4)
            {
                int q3_b = ib * 4 + h * 2 + 1;
                float wmin = warp_reduce_min_f32((w3 < w4) ? w3 : w4, lane);
                float wmax = warp_reduce_max_f32((w3 > w4) ? w3 : w4, lane);
                float d3 = (wmax - wmin) * (1.0f / 7.0f);
                float id = (wmax > wmin) ? (7.0f / (wmax - wmin)) : 0.0f;
                int q3 = (int)((w3 - wmin) * id + 0.5f); if (q3 < 0) q3 = 0; if (q3 > 7) q3 = 7;
                int q4 = (int)((w4 - wmin) * id + 0.5f); if (q4 < 0) q4 = 0; if (q4 > 7) q4 = 7;
                uint32_t b0_lo = __builtin_amdgcn_ballot_w32(q3 & 1);
                uint32_t b1_lo = __builtin_amdgcn_ballot_w32(q3 & 2);
                uint32_t b2_lo = __builtin_amdgcn_ballot_w32(q3 & 4);
                uint32_t b0_hi = __builtin_amdgcn_ballot_w32(q4 & 1);
                uint32_t b1_hi = __builtin_amdgcn_ballot_w32(q4 & 2);
                uint32_t b2_hi = __builtin_amdgcn_ballot_w32(q4 & 4);
                if (lane == 0) {
                    uint32_t* o = dst_qs + (uint64_t)q3_b * 6ULL;
                    o[0] = b0_lo; o[1] = b1_lo; o[2] = b2_lo;
                    o[3] = b0_hi; o[4] = b1_hi; o[5] = b2_hi;
                    dst_dm[q3_b] = (uint32_t)f32_to_f16(d3) | ((uint32_t)f32_to_f16(wmin) << 16);
                }
            }
        }
    }
}

// Ultra-fast 2-rows/warp Bit-Plane Q3_64_ASYM x Q8_1 sudot4 LM Head for blk.40 drafting (222.5 MB -> ~1.03 ms/call!)
// Grid = ((V + 15) / 16, 1), Block = 256 (8 warps x 2 rows = 16 rows/WG)
extern "C" __global__ void mtp_lmhead_q3_64(const uint32_t* __restrict__ W_qs,
                                            const uint32_t* __restrict__ W_dm,
                                            const Q8_1_Blk* __restrict__ xq,
                                            const MtpStepParams* __restrict__ mp,
                                            float* __restrict__ y, int K, int M) {
    if (!mp->active) return;
    int r0 = ((blockIdx_x * (blockDim_x >> 5)) + (threadIdx_x >> 5)) << 1;
    if (r0 >= M) return;
    int r1 = (r0 + 1 < M) ? (r0 + 1) : r0;
    int lane = threadIdx_x & 31;
    int blk_in_wave = lane >> 3; // 0..3
    int sub = lane & 7;          // 0..7
    int sh = sub << 2;           // 0, 4, 8, ..., 28
    int nb_q3 = K >> 6;          // 32

    const uint32_t* qs0 = W_qs + (uint64_t)r0 * (uint64_t)nb_q3 * 6ULL;
    const uint32_t* qs1 = W_qs + (uint64_t)r1 * (uint64_t)nb_q3 * 6ULL;
    const uint32_t* dm0 = W_dm + (uint64_t)r0 * (uint64_t)nb_q3;
    const uint32_t* dm1 = W_dm + (uint64_t)r1 * (uint64_t)nb_q3;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (int ib = blk_in_wave; ib < nb_q3; ib += 4) {
        const Q8_1_Blk& x0 = xq[(ib << 1) + 0];
        const Q8_1_Blk& x1 = xq[(ib << 1) + 1];
        float xd0 = x0.d, xd1 = x1.d, xs8 = 0.125f * (x0.s + x1.s);
        int32_t xq0 = x0.qs[sub], xq1 = x1.qs[sub];

        // Row 0
        const uint32_t* p0 = qs0 + ib * 6;
        uint32_t dmp0 = dm0[ib];
        float d3_0 = f16_to_f32((uint16_t)(dmp0 & 0xFFFFu)), mn_0 = f16_to_f32((uint16_t)(dmp0 >> 16));
        int32_t w0a = (int32_t)(spread4((p0[0] >> sh) & 0xFu) | (spread4((p0[1] >> sh) & 0xFu) << 1) | (spread4((p0[2] >> sh) & 0xFu) << 2));
        int32_t w0b = (int32_t)(spread4((p0[3] >> sh) & 0xFu) | (spread4((p0[4] >> sh) & 0xFu) << 1) | (spread4((p0[5] >> sh) & 0xFu) << 2));
        int32_t d0a = __builtin_amdgcn_sudot4(false, w0a, true, xq0, 0, false);
        int32_t d0b = __builtin_amdgcn_sudot4(false, w0b, true, xq1, 0, false);
        sum0 += d3_0 * (xd0 * (float)d0a + xd1 * (float)d0b) + mn_0 * xs8;

        // Row 1
        const uint32_t* p1 = qs1 + ib * 6;
        uint32_t dmp1 = dm1[ib];
        float d3_1 = f16_to_f32((uint16_t)(dmp1 & 0xFFFFu)), mn_1 = f16_to_f32((uint16_t)(dmp1 >> 16));
        int32_t w1a = (int32_t)(spread4((p1[0] >> sh) & 0xFu) | (spread4((p1[1] >> sh) & 0xFu) << 1) | (spread4((p1[2] >> sh) & 0xFu) << 2));
        int32_t w1b = (int32_t)(spread4((p1[3] >> sh) & 0xFu) | (spread4((p1[4] >> sh) & 0xFu) << 1) | (spread4((p1[5] >> sh) & 0xFu) << 2));
        int32_t d1a = __builtin_amdgcn_sudot4(false, w1a, true, xq0, 0, false);
        int32_t d1b = __builtin_amdgcn_sudot4(false, w1b, true, xq1, 0, false);
        sum1 += d3_1 * (xd0 * (float)d1a + xd1 * (float)d1b) + mn_1 * xs8;
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    if (lane == 0) {
        y[r0] = sum0;
        if (r0 + 1 < M) y[r0 + 1] = sum1;
    }
}

// One-time startup GPU quantizer: output.weight (Q6_K, 417 MB) -> Q4_64 shadow copy (270 MB, ~3.5 ms!)
// Used ONLY for blk.40 speculative drafting (100% of 248,320 vocab; trunk ALWAYS verifies with exact Q6_K!)
extern "C" __global__ void quantize_q6k_to_q4_64_lmhead(const uint8_t* __restrict__ W_q6k,
                                                        uint32_t* __restrict__ out_qs, // [V, K/64, 8]
                                                        uint16_t* __restrict__ out_d,  // [V, K/64]
                                                        int K, int V) {
    int warp = (blockIdx_x * (blockDim_x >> 5)) + (threadIdx_x >> 5);
    if (warp >= V) return;
    int lane = threadIdx_x & 31;
    int is = lane >> 4;
    int nb_q6 = K >> 8;
    int nb_q4 = K >> 6;
    const uint8_t* row = W_q6k + (uint64_t)warp * (uint64_t)nb_q6 * 210ULL;
    uint32_t* dst_qs = out_qs + (uint64_t)warp * (uint64_t)nb_q4 * 8ULL;
    uint16_t* dst_d  = out_d  + (uint64_t)warp * (uint64_t)nb_q4;

    for (int ib = 0; ib < nb_q6; ++ib) {
        const uint8_t* blk = row + (uint64_t)ib * 210ULL;
        const uint8_t* ql = blk, *qh = blk + 128;
        const int8_t* sc = (const int8_t*)(blk + 192);
        float d6 = f16_to_f32(*(const uint16_t*)(blk + 208));
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* qlp = ql + 64 * h, *qhp = qh + 32 * h;
            const int8_t* scp = sc + 8 * h;
            uint8_t ql0 = qlp[lane], ql1 = qlp[lane + 32], qhv = qhp[lane];
            float w1 = d6 * (float)scp[is + 0] * (float)((int)((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32);
            float w2 = d6 * (float)scp[is + 2] * (float)((int)((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32);
            float w3 = d6 * (float)scp[is + 4] * (float)((int)((ql0 >> 4)  | (((qhv >> 4) & 3) << 4)) - 32);
            float w4 = d6 * (float)scp[is + 6] * (float)((int)((ql1 >> 4)  | (((qhv >> 6) & 3) << 4)) - 32);

            // Block 0 of h: (w1 [0..31], w2 [32..63])
            {
                int q4_b = ib * 4 + h * 2 + 0;
                float a1 = (w1 >= 0.0f) ? w1 : -w1, a2 = (w2 >= 0.0f) ? w2 : -w2;
                float amax = warp_reduce_max_f32((a1 > a2) ? a1 : a2, lane);
                float d4 = amax * (1.0f / 7.0f);
                float id = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
                int q1 = (int)(w1 * id + (w1 >= 0.0f ? 0.5f : -0.5f)); if (q1 > 7) q1 = 7; if (q1 < -7) q1 = -7;
                int q2 = (int)(w2 * id + (w2 >= 0.0f ? 0.5f : -0.5f)); if (q2 > 7) q2 = 7; if (q2 < -7) q2 = -7;
                ((uint8_t*)(dst_qs + (uint64_t)q4_b * 8ULL))[lane] = (uint8_t)((q1 + 8) | ((q2 + 8) << 4));
                if (lane == 0) dst_d[q4_b] = f32_to_f16(d4);
            }
            // Block 1 of h: (w3 [64..95], w4 [96..127])
            {
                int q4_b = ib * 4 + h * 2 + 1;
                float a3 = (w3 >= 0.0f) ? w3 : -w3, a4 = (w4 >= 0.0f) ? w4 : -w4;
                float amax = warp_reduce_max_f32((a3 > a4) ? a3 : a4, lane);
                float d4 = amax * (1.0f / 7.0f);
                float id = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
                int q3 = (int)(w3 * id + (w3 >= 0.0f ? 0.5f : -0.5f)); if (q3 > 7) q3 = 7; if (q3 < -7) q3 = -7;
                int q4 = (int)(w4 * id + (w4 >= 0.0f ? 0.5f : -0.5f)); if (q4 > 7) q4 = 7; if (q4 < -7) q4 = -7;
                ((uint8_t*)(dst_qs + (uint64_t)q4_b * 8ULL))[lane] = (uint8_t)((q3 + 8) | ((q4 + 8) << 4));
                if (lane == 0) dst_d[q4_b] = f32_to_f16(d4);
            }
        }
    }
}

// Fast 2-rows/warp Q4_64 x Q8_1 sudot4 LM Head for blk.40 drafting (270 MB -> ~1.18 ms/call vs 1.83 ms!)
// Grid = ((V + 15) / 16, 1), Block = 256 (8 warps x 2 rows = 16 rows/WG)
extern "C" __global__ void mtp_lmhead_q4_64(const uint32_t* __restrict__ W_qs,
                                            const uint16_t* __restrict__ W_d,
                                            const Q8_1_Blk* __restrict__ xq,
                                            const MtpStepParams* __restrict__ mp,
                                            float* __restrict__ y, int K, int M) {
    if (!mp->active) return;
    int r0 = ((blockIdx_x * (blockDim_x >> 5)) + (threadIdx_x >> 5)) << 1;
    if (r0 >= M) return;
    int r1 = (r0 + 1 < M) ? (r0 + 1) : r0;
    int lane = threadIdx_x & 31;
    int blk_in_wave = lane >> 3; // 0..3
    int sub = lane & 7;          // 0..7
    int nb_q4 = K >> 6;          // 32

    const uint32_t* qs0 = W_qs + (uint64_t)r0 * (uint64_t)nb_q4 * 8ULL;
    const uint32_t* qs1 = W_qs + (uint64_t)r1 * (uint64_t)nb_q4 * 8ULL;
    const uint16_t* d0p = W_d  + (uint64_t)r0 * (uint64_t)nb_q4;
    const uint16_t* d1p = W_d  + (uint64_t)r1 * (uint64_t)nb_q4;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (int ib = blk_in_wave; ib < nb_q4; ib += 4) {
        const Q8_1_Blk& x0 = xq[(ib << 1) + 0];
        const Q8_1_Blk& x1 = xq[(ib << 1) + 1];
        float xd0 = x0.d, xd1 = x1.d, xs = x0.s + x1.s;
        int32_t xq0 = x0.qs[sub], xq1 = x1.qs[sub];

        uint32_t pk0 = qs0[ib * 8 + sub];
        float wd0 = f16_to_f32(d0p[ib]);
        int32_t d0a = __builtin_amdgcn_sudot4(false, (int32_t)(pk0 & 0x0F0F0F0Fu), true, xq0, 0, false);
        int32_t d0b = __builtin_amdgcn_sudot4(false, (int32_t)((pk0 >> 4) & 0x0F0F0F0Fu), true, xq1, 0, false);
        sum0 += wd0 * (xd0 * (float)d0a + xd1 * (float)d0b - xs);

        uint32_t pk1 = qs1[ib * 8 + sub];
        float wd1 = f16_to_f32(d1p[ib]);
        int32_t d1a = __builtin_amdgcn_sudot4(false, (int32_t)(pk1 & 0x0F0F0F0Fu), true, xq0, 0, false);
        int32_t d1b = __builtin_amdgcn_sudot4(false, (int32_t)((pk1 >> 4) & 0x0F0F0F0Fu), true, xq1, 0, false);
        sum1 += wd1 * (xd0 * (float)d1a + xd1 * (float)d1b - xs);
    }
    sum0 = warp_reduce_sum(sum0);
    sum1 = warp_reduce_sum(sum1);
    if (lane == 0) {
        y[r0] = sum0;
        if (r0 + 1 < M) y[r0 + 1] = sum1;
    }
}

extern "C" __global__ void mtp_argmax_s1(const float* __restrict__ logits, const MtpStepParams* __restrict__ mp, float* __restrict__ bv, int* __restrict__ bi, int n) {
    if (!mp->active) return;
    int tid = threadIdx_x, idx = blockIdx_x * blockDim_x + tid, stride = gridDim_x * blockDim_x;
    float best_v = -1e30f, sum_e = 0.0f;
    int best_i = 0;
    for (int i = idx; i < n; i += stride) {
        float v = logits[i];
        if (v > best_v) {
            sum_e = sum_e * expf(best_v - v) + 1.0f;
            best_v = v; best_i = i;
        } else {
            sum_e += expf(v - best_v);
        }
    }
    __shared__ float sv[256], se[256];
    __shared__ int si[256];
    sv[tid] = best_v; si[tid] = best_i; se[tid] = sum_e;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float m1 = sv[tid], m2 = sv[tid + s];
            if (m2 > m1) {
                se[tid] = se[tid] * expf(m1 - m2) + se[tid + s];
                sv[tid] = m2; si[tid] = si[tid + s];
            } else {
                se[tid] = se[tid] + se[tid + s] * expf(m2 - m1);
            }
        }
        __syncthreads();
    }
    if (tid == 0) { bv[blockIdx_x] = sv[0]; bv[128 + blockIdx_x] = se[0]; bi[blockIdx_x] = si[0]; }
}

extern "C" __global__ void mtp_argmax_s2(const float* __restrict__ bv, const int* __restrict__ bi, const MtpStepParams* __restrict__ mp, int* __restrict__ out_tok, int nb) {
    if (!mp->active) return;
    int tid = threadIdx_x;
    __shared__ float sv[128], se[128];
    __shared__ int si[128];
    sv[tid] = (tid < nb) ? bv[tid] : -1e30f;
    se[tid] = (tid < nb) ? bv[128 + tid] : 0.0f;
    si[tid] = (tid < nb) ? bi[tid] : 0;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            float m1 = sv[tid], m2 = sv[tid + s];
            if (m2 > m1) {
                se[tid] = se[tid] * expf(m1 - m2) + se[tid + s];
                sv[tid] = m2; si[tid] = si[tid + s];
            } else {
                se[tid] = se[tid] + se[tid + s] * expf(m2 - m1);
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_tok[0] = si[0];
        float p_top1 = (se[0] > 0.0f) ? (1.0f / se[0]) : 1.0f;
        out_tok[1] = __builtin_bit_cast(int, p_top1);
    }
}

// GPU-side MTP draft chain controller: eliminates 4-7 CPU-GPU sync round-trips per verify pass!
extern "C" __global__ void mtp_chain_advance(MtpStepParams* __restrict__ mp,
                                             const int32_t* __restrict__ mtp_tok,
                                             int32_t* __restrict__ out_draft_toks, // [4 * MAX_B]: tok1, p1, tok2, p2
                                             int32_t* __restrict__ out_stats,      // [0]=actual_d, [1]=n_draft_exec
                                             int step_idx) {
    if (step_idx == 0) { out_stats[0] = 0; out_stats[1] = 0; }
    if (!mp->active) return;
    out_stats[1] = step_idx + 1;
    int32_t pred = mtp_tok[0];
    float prob = __builtin_bit_cast(float, mtp_tok[1]);
    int32_t pred2 = mtp_tok[2];
    float prob2 = __builtin_bit_cast(float, mtp_tok[3]);
    float thresh = (step_idx >= 5) ? 0.88f : ((step_idx == 4) ? mp->p_min_hi : mp->p_min);
    if (prob < thresh && step_idx > 0) {
        // Still record Top-1/Top-2 if combined mass is strong (0 extra blk.40 cost!)
        if (prob + prob2 >= thresh && prob >= 0.20f) {
            out_draft_toks[0 * MAX_B + step_idx] = pred;
            out_draft_toks[1 * MAX_B + step_idx] = mtp_tok[1];
            out_draft_toks[2 * MAX_B + step_idx] = pred2;
            out_draft_toks[3 * MAX_B + step_idx] = mtp_tok[3];
            out_stats[0] = step_idx + 1;
        }
        mp->active = 0;
        return;
    }
    out_draft_toks[0 * MAX_B + step_idx] = pred;
    out_draft_toks[1 * MAX_B + step_idx] = mtp_tok[1];
    out_draft_toks[2 * MAX_B + step_idx] = pred2;
    out_draft_toks[3 * MAX_B + step_idx] = mtp_tok[3];
    out_stats[0] = step_idx + 1;
    if (prob < thresh) {
        mp->active = 0;
        return;
    }
    mp->tok = pred;
    mp->pos += 1;
    mp->seq_len += 1;
    mp->n_pool = mp->seq_len >> 2;
    mp->use_sparse = (mp->n_pool > 512) ? 1 : 0;
    mp->n_top_pools = mp->use_sparse ? 512 : mp->n_pool;
    mp->h_src_offset = MAX_B * 8192;
}

// ============================================================================
// 8. Batched Top-64 Logit Extractor (for exact temp/top_k/top_p/min_p sampling!)
//    Stage 1: Grid=(64, MAX_B), Block=256 -> each block extracts top-4 (val, id)
//    Stage 2: Grid=(MAX_B, 1),  Block=256 -> merges 256 candidates into sorted Top-64!
// ============================================================================
extern "C" __global__ void topk64_stage1_b(const float* __restrict__ logits,
                                           const BatchParams* __restrict__ bp,
                                           float* __restrict__ cand_vals, // [MAX_B, 256]
                                           int* __restrict__ cand_ids,    // [MAX_B, 256]
                                           int V) {
    int t = blockIdx_y;
    if (t >= bp->B) return;
    int bid = blockIdx_x; // 0..63
    int tid = threadIdx_x;
    const float* row = logits + (uint64_t)t * (uint64_t)V;

    // Each thread scans V/16384 (~15) elements and tracks its local top-2
    float b0 = -1e30f, b1 = -1e30f;
    int   i0 = 0, i1 = 0;
    int start = bid * 256 + tid;
    int stride = 64 * 256;
    for (int i = start; i < V; i += stride) {
        float v = row[i];
        if (v > b0) { b1 = b0; i1 = i0; b0 = v; i0 = i; }
        else if (v > b1) { b1 = v; i1 = i; }
    }

    __shared__ float sv[512];
    __shared__ int   si[512];
    sv[tid] = b0; si[tid] = i0;
    sv[256 + tid] = b1; si[256 + tid] = i1;
    __syncthreads();

    // Extract top-4 out of 512 elements in LDS (4 tiny parallel argmax reductions)
    for (int k = 0; k < 4; ++k) {
        float mv = sv[tid];
        int   mi = tid;
        if (sv[256 + tid] > mv) { mv = sv[256 + tid]; mi = 256 + tid; }
        __shared__ float rmv[256];
        __shared__ int   rmi[256];
        rmv[tid] = mv; rmi[tid] = mi;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && rmv[tid + s] > rmv[tid]) { rmv[tid] = rmv[tid + s]; rmi[tid] = rmi[tid + s]; }
            __syncthreads();
        }
        if (tid == 0) {
            int win = rmi[0];
            cand_vals[t * 256 + bid * 4 + k] = sv[win];
            cand_ids[t * 256 + bid * 4 + k]  = si[win];
            sv[win] = -1e30f;
        }
        __syncthreads();
    }
}

extern "C" __global__ void topk64_stage2_b(const float* __restrict__ cand_vals, // [MAX_B, 256]
                                           const int* __restrict__ cand_ids,    // [MAX_B, 256]
                                           const BatchParams* __restrict__ bp,
                                           float* __restrict__ out_vals,        // [MAX_B, 64]
                                           int* __restrict__ out_ids) {         // [MAX_B, 64]
    int t = blockIdx_x;
    if (t >= bp->B) return;
    int tid = threadIdx_x;
    __shared__ float sv[256];
    __shared__ int   si[256];
    sv[tid] = cand_vals[t * 256 + tid];
    si[tid] = cand_ids[t * 256 + tid];
    __syncthreads();

    // 8-stage parallel Bitonic Sort descending on 256 elements (~1.5 us!)
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                bool desc = ((tid & k) == 0);
                float a = sv[tid], b = sv[ixj];
                if ((a < b) == desc) {
                    sv[tid] = b; sv[ixj] = a;
                    int ia = si[tid]; si[tid] = si[ixj]; si[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
    if (tid < 64) {
        out_vals[t * 64 + tid] = sv[tid];
        out_ids[t * 64 + tid]  = si[tid];
    }
}

// ============================================================================
// 9. 2-Stage Column-Screened Exact Q6_K Draft LM Head for blk.40 (~0.14 ms vs 1.25 ms!)
//    Stage 1: Top-192 energy-weighted columns in column-major INT4 (22.7 MB -> ~0.11 ms)
//             -> extracts 488 global candidates across all 248,320 tokens (100% language-agnostic!)
//    Stage 2: Exact Q6_K on those 488 candidates (0.82 MB -> ~0.015 ms) -> exact argmax + p_top1!
// ============================================================================
#define MTP_K_SUB 192
#define MTP_SCREEN_BLOCKS 122
#define MTP_SCREEN_CANDS (MTP_SCREEN_BLOCKS * 4)

// Grid = (16 col-chunks of 128, 8 row-splits), Block = 256 -> ZERO atomics, 100% deterministic (~1.5 ms!)
extern "C" __global__ void lmhead_col_rms_q6k(const uint8_t* __restrict__ W_q6k,
                                              float* __restrict__ col_sq_partials, // [8, 2048]
                                              int K, int V) {
    int ib = blockIdx_x >> 1; // 0..7
    int h  = blockIdx_x & 1;  // 0..1
    int sp = blockIdx_y;      // 0..7
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int is = lane >> 4;
    uint64_t row_bytes = (uint64_t)(K >> 8) * 210ULL;

    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    int r_start = (V * sp) / 8;
    int r_end   = (V * (sp + 1)) / 8;
    for (int r = r_start + wid; r < r_end; r += 8) {
        const uint8_t* blk = W_q6k + (uint64_t)r * row_bytes + (uint64_t)ib * 210ULL;
        const uint8_t* qlp = blk + 64 * h;
        const uint8_t* qhp = blk + 128 + 32 * h;
        const int8_t*  scp = (const int8_t*)(blk + 192) + 8 * h;
        float d6 = f16_to_f32(*(const uint16_t*)(blk + 208));
        uint8_t ql0 = qlp[lane], ql1 = qlp[lane + 32], qhv = qhp[lane];
        float w1 = d6 * (float)scp[is + 0] * (float)((int)((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32);
        float w2 = d6 * (float)scp[is + 2] * (float)((int)((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32);
        float w3 = d6 * (float)scp[is + 4] * (float)((int)((ql0 >> 4)  | (((qhv >> 4) & 3) << 4)) - 32);
        float w4 = d6 * (float)scp[is + 6] * (float)((int)((ql1 >> 4)  | (((qhv >> 6) & 3) << 4)) - 32);
        sq0 += w1 * w1; sq1 += w2 * w2; sq2 += w3 * w3; sq3 += w4 * w4;
    }
    __shared__ float s_sq[8][128];
    s_sq[wid][lane +  0] = sq0;
    s_sq[wid][lane + 32] = sq1;
    s_sq[wid][lane + 64] = sq2;
    s_sq[wid][lane + 96] = sq3;
    __syncthreads();
    if (tid < 128) {
        float tot = s_sq[0][tid] + s_sq[1][tid] + s_sq[2][tid] + s_sq[3][tid]
                  + s_sq[4][tid] + s_sq[5][tid] + s_sq[6][tid] + s_sq[7][tid];
        col_sq_partials[sp * K + (ib << 8) + (h << 7) + tid] = tot;
    }
}

extern "C" __global__ void lmhead_col_finalize_stats(const float* __restrict__ col_sq_partials,
                                                     float* __restrict__ col_rms,
                                                     float* __restrict__ col_scale,
                                                     int K, int V) {
    for (int i = threadIdx_x; i < K; i += 256) {
        float tot = 0.0f;
        #pragma unroll
        for (int sp = 0; sp < 8; ++sp) tot += col_sq_partials[sp * K + i];
        float rms = sqrtf(tot / (float)V);
        col_rms[i] = rms;
        col_scale[i] = 0.5f * rms; // +-7 maps to +-3.5 sigma (99.95% dynamic range, high SNR!)
    }
}

// Grid = (V/8 = 31040, 1), Block = 256 (8 warps = 8 consecutive vocab rows -> 1 uint32_t per column!)
extern "C" __global__ void lmhead_build_col_q4_q6k(const uint8_t* __restrict__ W_q6k,
                                                   const float* __restrict__ col_scale,
                                                   uint32_t* __restrict__ out_col_q4, // [K, V/8]
                                                   int K, int V) {
    int pack_idx = blockIdx_x;
    int v_packs = V >> 3;
    if (pack_idx >= v_packs) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    int is = lane >> 4;
    int r = (pack_idx << 3) + wid;
    const uint8_t* row = W_q6k + (uint64_t)r * (uint64_t)(K >> 8) * 210ULL;

    __shared__ uint8_t s_q[128][8];
    auto q4_nibble = [](float w, float sc) -> uint8_t {
        float id = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
        float v = w * id;
        int q = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
        if (q > 7) q = 7;
        if (q < -7) q = -7;
        return (uint8_t)(q + 8);
    };

    for (int ib = 0; ib < (K >> 8); ++ib) {
        const uint8_t* blk = row + (uint64_t)ib * 210ULL;
        const uint8_t* ql = blk, *qh = blk + 128;
        const int8_t* sc = (const int8_t*)(blk + 192);
        float d6 = f16_to_f32(*(const uint16_t*)(blk + 208));
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* qlp = ql + 64 * h, *qhp = qh + 32 * h;
            const int8_t* scp = sc + 8 * h;
            uint8_t ql0 = qlp[lane], ql1 = qlp[lane + 32], qhv = qhp[lane];
            float w1 = d6 * (float)scp[is + 0] * (float)((int)((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32);
            float w2 = d6 * (float)scp[is + 2] * (float)((int)((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32);
            float w3 = d6 * (float)scp[is + 4] * (float)((int)((ql0 >> 4)  | (((qhv >> 4) & 3) << 4)) - 32);
            float w4 = d6 * (float)scp[is + 6] * (float)((int)((ql1 >> 4)  | (((qhv >> 6) & 3) << 4)) - 32);
            int base = (ib << 8) + (h << 7);
            s_q[lane +  0][wid] = q4_nibble(w1, col_scale[base + lane +  0]);
            s_q[lane + 32][wid] = q4_nibble(w2, col_scale[base + lane + 32]);
            s_q[lane + 64][wid] = q4_nibble(w3, col_scale[base + lane + 64]);
            s_q[lane + 96][wid] = q4_nibble(w4, col_scale[base + lane + 96]);
            __syncthreads();
            if (tid < 128) {
                uint32_t pk = ((uint32_t)s_q[tid][0])
                            | ((uint32_t)s_q[tid][1] <<  4)
                            | ((uint32_t)s_q[tid][2] <<  8)
                            | ((uint32_t)s_q[tid][3] << 12)
                            | ((uint32_t)s_q[tid][4] << 16)
                            | ((uint32_t)s_q[tid][5] << 20)
                            | ((uint32_t)s_q[tid][6] << 24)
                            | ((uint32_t)s_q[tid][7] << 28);
                out_col_q4[(uint64_t)(base + tid) * (uint64_t)v_packs + (uint64_t)pack_idx] = pk;
            }
            __syncthreads();
        }
    }
}

// Runtime Step 1: Select Top-192 energy-weighted columns of d_cur (|x[k]| * col_rms[k]) (~2 us!)
// Grid = (1, 1), Block = 256
extern "C" __global__ void mtp_select_top_cols(const float* __restrict__ x,
                                               const float* __restrict__ col_rms,
                                               const float* __restrict__ col_scale,
                                               const MtpStepParams* __restrict__ mp,
                                               int* __restrict__ out_cols,
                                               float* __restrict__ out_xw) {
    if (!mp->active) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_hist[4096];
    __shared__ float s_sc[2048];
    __shared__ int s_sel[MTP_K_SUB];
    __shared__ uint32_t s_chunk[8], s_tb, s_oc, s_tc;

    for (int i = tid; i < 4096; i += 256) s_hist[i] = 0u;
    if (tid == 0) { s_oc = 0u; s_tc = 0u; }
    __syncthreads();

    for (int i = tid; i < 2048; i += 256) {
        float v = x[i];
        float sc = ((v >= 0.0f) ? v : -v) * col_rms[i];
        s_sc[i] = sc;
        uint32_t bits = __builtin_bit_cast(uint32_t, sc);
        if (bits > 0u) __atomic_fetch_add(&s_hist[bits >> 19], 1u, __ATOMIC_RELAXED);
    }
    __syncthreads();

    uint32_t cs = 0u;
    for (int b = wid * 512 + lane; b < (wid + 1) * 512; b += 32) cs += s_hist[b];
    cs = (uint32_t)warp_reduce_sum((float)cs);
    if (lane == 0) s_chunk[wid] = cs;
    __syncthreads();

    if (tid == 0) {
        uint32_t rem = MTP_K_SUB, tb = 0u;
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
    int* s_tie = (int*)s_hist; // reuse s_hist!
    for (int i = tid; i < 2048; i += 256) {
        uint32_t bkt = __builtin_bit_cast(uint32_t, s_sc[i]) >> 19;
        if (bkt > tb) {
            uint32_t slot = __atomic_fetch_add(&s_oc, 1u, __ATOMIC_RELAXED);
            if (slot < MTP_K_SUB) s_sel[slot] = i;
        } else if (bkt == tb) {
            uint32_t ts = __atomic_fetch_add(&s_tc, 1u, __ATOMIC_RELAXED);
            if (ts < 2048u) s_tie[ts] = i;
        }
    }
    __syncthreads();

    uint32_t oc = s_oc;
    if (oc < MTP_K_SUB) {
        uint32_t need = MTP_K_SUB - oc;
        uint32_t tc = s_tc;
        for (uint32_t k = tid; k < need; k += 256) {
            s_sel[oc + k] = (k < tc) ? s_tie[k] : (int)k;
        }
    }
    __syncthreads();

    if (tid < MTP_K_SUB) {
        int col = s_sel[tid];
        out_cols[tid] = col;
        out_xw[tid] = x[col] * col_scale[col];
    }
}

// Runtime Step 2: 100%-coalesced Stage-1 INT4 Column Screening across all 248,320 tokens (~0.11 ms!)
// Grid = (122, 1), Block = 256 -> extracts 488 global candidates directly from registers!
extern "C" __global__ void mtp_col_screen_top488(const uint32_t* __restrict__ col_q4, // [2048, V/8]
                                                 const int* __restrict__ sel_cols,    // [192]
                                                 const float* __restrict__ sel_xw,    // [192]
                                                 const MtpStepParams* __restrict__ mp,
                                                 int* __restrict__ out_cand_ids,      // [488]
                                                 int V) {
    if (!mp->active) return;
    int tid = threadIdx_x, wid = tid >> 5, lane = tid & 31;
    __shared__ int s_cols[MTP_K_SUB];
    __shared__ float s_xw[MTP_K_SUB];
    if (tid < MTP_K_SUB) {
        s_cols[tid] = sel_cols[tid];
        s_xw[tid] = sel_xw[tid];
    }
    __syncthreads();

    // Strided 32-pack tiles across blocks: 100% coalesced per warp AND spreads common vocab IDs across all 122 blocks!
    int v_packs = V >> 3; // 31040
    int tile = wid * MTP_SCREEN_BLOCKS + blockIdx_x;
    int pack_idx = (tile << 5) + lane;

    float b0 = -1e30f, b1 = -1e30f;
    int   i0 = 0, i1 = 0;

    if (pack_idx < v_packs) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        #pragma unroll 4
        for (int c = 0; c < MTP_K_SUB; ++c) {
            uint32_t pk = col_q4[(uint64_t)s_cols[c] * (uint64_t)v_packs + (uint64_t)pack_idx];
            float w = s_xw[c];
            a0 += w * (float)(pk & 0xFu);
            a1 += w * (float)((pk >>  4) & 0xFu);
            a2 += w * (float)((pk >>  8) & 0xFu);
            a3 += w * (float)((pk >> 12) & 0xFu);
            a4 += w * (float)((pk >> 16) & 0xFu);
            a5 += w * (float)((pk >> 20) & 0xFu);
            a6 += w * (float)((pk >> 24) & 0xFu);
            a7 += w * (float)(pk >> 28);
        }
        int base_v = pack_idx << 3;
        float vals[8] = { a0, a1, a2, a3, a4, a5, a6, a7 };
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (vals[m] > b0) { b1 = b0; i1 = i0; b0 = vals[m]; i0 = base_v + m; }
            else if (vals[m] > b1) { b1 = vals[m]; i1 = base_v + m; }
        }
    }

    __shared__ float sv[512];
    __shared__ int   si[512];
    __shared__ float rmv[256];
    __shared__ int   rmi[256];
    sv[tid] = b0; si[tid] = i0;
    sv[256 + tid] = b1; si[256 + tid] = i1;
    __syncthreads();

    for (int k = 0; k < 4; ++k) {
        float mv = sv[tid];
        int   mi = tid;
        if (sv[256 + tid] > mv) { mv = sv[256 + tid]; mi = 256 + tid; }
        rmv[tid] = mv; rmi[tid] = mi;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && rmv[tid + s] > rmv[tid]) { rmv[tid] = rmv[tid + s]; rmi[tid] = rmi[tid + s]; }
            __syncthreads();
        }
        if (tid == 0) {
            int win = rmi[0];
            out_cand_ids[blockIdx_x * 4 + k] = si[win];
            sv[win] = -1e30f;
        }
        __syncthreads();
    }
}

// Runtime Step 3a: Exact Q6_K scoring on ONLY the 488 shortlisted candidates (0.82 MB -> ~0.015 ms!)
// Grid = (61, 1), Block = 256 (8 warps x 61 = 488 candidates!)
extern "C" __global__ void mtp_stage2_q6k_cands(const uint8_t* __restrict__ W_q6k,
                                                const Q8_1_Blk* __restrict__ xq,
                                                const int* __restrict__ cand_ids,
                                                const MtpStepParams* __restrict__ mp,
                                                float* __restrict__ cand_logits,
                                                int K, int n_cands) {
    if (!mp->active) return;
    int cid = blockIdx_x * (blockDim_x >> 5) + (threadIdx_x >> 5);
    if (cid >= n_cands) return;
    int lane = threadIdx_x & 31;
    int vocab_id = cand_ids[cid];
    const uint8_t* row = W_q6k + (uint64_t)vocab_id * (uint64_t)(K >> 8) * 210ULL;
    float s = dot_q6_k_q8_1_single(row, xq, K, lane);
    if (lane == 0) cand_logits[cid] = s;
}

// Runtime Step 3b: Exact Top-2 (id1, p1, id2, p2) over the 488 exact Q6_K logits (~2.5 us!)
// Grid = (1, 1), Block = 256
extern "C" __global__ void mtp_stage2_argmax(const float* __restrict__ cand_logits,
                                             const int* __restrict__ cand_ids,
                                             const MtpStepParams* __restrict__ mp,
                                             int* __restrict__ out_tok,
                                             int n_cands) {
    if (!mp->active) return;
    int tid = threadIdx_x;
    float best_v = -1e30f, sum_e = 0.0f;
    int best_i = 0;
    for (int i = tid; i < n_cands; i += 256) {
        float v = cand_logits[i];
        int id = cand_ids[i];
        if (v > best_v) {
            sum_e = sum_e * expf(best_v - v) + 1.0f;
            best_v = v; best_i = id;
        } else {
            sum_e += expf(v - best_v);
        }
    }
    __shared__ float sv[256], se[256];
    __shared__ int si[256];
    sv[tid] = best_v; si[tid] = best_i; se[tid] = sum_e;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float m1 = sv[tid], m2 = sv[tid + s];
            if (m2 > m1) {
                se[tid] = se[tid] * expf(m1 - m2) + se[tid + s];
                sv[tid] = m2; si[tid] = si[tid + s];
            } else {
                se[tid] = se[tid] + se[tid + s] * expf(m2 - m1);
            }
        }
        __syncthreads();
    }
    int top1_id = si[0];
    float top1_v = sv[0];
    float inv_se = (se[0] > 0.0f) ? (1.0f / se[0]) : 1.0f;

    // Pass 2: exact second-best candidate (id != top1_id) for Top-2 Tree-MTP branching!
    float b2_v = -1e30f;
    int b2_i = top1_id;
    for (int i = tid; i < n_cands; i += 256) {
        int id = cand_ids[i];
        if (id != top1_id) {
            float v = cand_logits[i];
            if (v > b2_v) { b2_v = v; b2_i = id; }
        }
    }
    sv[tid] = b2_v; si[tid] = b2_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) {
        out_tok[0] = top1_id;
        out_tok[1] = __builtin_bit_cast(int, inv_se);
        out_tok[2] = si[0];
        float p_top2 = (sv[0] > -1e29f) ? (expf(sv[0] - top1_v) * inv_se) : 0.0f;
        out_tok[3] = __builtin_bit_cast(int, p_top2);
    }
}
)HIP";
}

} // namespace halo
