#pragma once
// halo-qwen4 Phase 2C Engine: Native 1207 MTP (blk.40) + Batched B=1..5 Verify + Persistent HIP Graphs!

#include "engram.hpp"
#include "gguf.hpp"
#include "hip_loader.hpp"
#include "kernels_mtp.hpp"
#include "kernels_prefill.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace halo {

struct DeviceTensor {
    void* ptr = nullptr;
    GgmlType type = GgmlType::F32;
    uint64_t ne[4] = {1, 1, 1, 1};
    size_t nbytes = 0;
};

struct LayerWeights {
    bool is_recr = false;
    bool is_ple = false;
    DeviceTensor hc_attn_norm, hc_attn_down_inject, hc_attn_up;
    DeviceTensor hc_ffn_norm, hc_ffn_down_inject, hc_ffn_up;
    DeviceTensor attn_qkv_gate, ssm_conv1d, ssm_beta_alpha, ssm_dt_bias, ssm_a, ssm_norm, ssm_out;
    DeviceTensor attn_q, attn_k, attn_v, attn_o, attn_q_norm, attn_k_norm;
    DeviceTensor idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;
    DeviceTensor ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
    DeviceTensor ffn_gate_inp, ffn_gate_exps, ffn_up_exps, ffn_down_exps;
    DeviceTensor ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
};

struct MtpWeights {
    bool present = false;
    DeviceTensor eh_proj, enorm, hnorm;
    DeviceTensor hc_head_norm, hc_head_down, hc_head_up;
    DeviceTensor hc_attn_norm, hc_attn_down_inject, hc_attn_up;
    DeviceTensor hc_ffn_norm, hc_ffn_down_inject, hc_ffn_up;
    DeviceTensor attn_q, attn_k, attn_v, attn_o, attn_q_norm, attn_k_norm;
    DeviceTensor idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;
    DeviceTensor ffn_gate_inp, ffn_gate_exps, ffn_up_exps, ffn_down_exps;
    DeviceTensor ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
};

class HaloEngineMTP {
public:
    HipApi hip;
    GgufFile gguf;
    EngramTable engram;
    Qwen4HParams hp;

    hipStream_t stream = nullptr;
    hipModule_t mod = nullptr;
    hipModule_t prefill_mod = nullptr;
    bool use_wmma_prefill = true;
    bool prefill_bufs_ready = false;

    hipGraph_t verify_graph = nullptr, verify_nolm_graph = nullptr, commit_graph = nullptr, mtp_draft_graph = nullptr, mtp_kv_graph = nullptr;
    hipGraphExec_t verify_exec = nullptr, verify_nolm_exec = nullptr, commit_exec = nullptr, mtp_draft_exec = nullptr, mtp_kv_exec = nullptr;
    hipGraph_t mtp_chain_graph[MAX_MTP_DRAFTS + 1]{};
    hipGraphExec_t mtp_chain_exec[MAX_MTP_DRAFTS + 1]{};
    bool graphs_ready = false;

    // Batched trunk kernel handles
    hipFunction_t fn_q8_1_b = nullptr, fn_q8_1_n = nullptr;
    hipFunction_t fn_embed_b = nullptr, fn_rms_b = nullptr, fn_rms_q8_b = nullptr;
    hipFunction_t fn_hc_down_b = nullptr, fn_hc_up_b = nullptr, fn_q8_hc_comb_b = nullptr;
    hipFunction_t fn_ple_bf16_b = nullptr, fn_ple_gv_b = nullptr, fn_ple_conv_ver_b = nullptr, fn_ple_conv_com = nullptr;
    hipFunction_t fn_gdn_qkvz_ba_b = nullptr, fn_gdn_conv_ver_b = nullptr, fn_gdn_step_ver_b = nullptr;
    hipFunction_t fn_gdn_com_states = nullptr, fn_gdn_com_convs = nullptr, fn_gdn_norm_b = nullptr;
    hipFunction_t fn_attn_qkv_b = nullptr, fn_bf16_cond_b = nullptr;
    hipFunction_t fn_attn_q_nr_b = nullptr, fn_attn_kv_store_b = nullptr;
    hipFunction_t fn_idx_k_pool_b = nullptr, fn_idx_q_nr_b = nullptr, fn_idx_score_b = nullptr, fn_idx_top512_b = nullptr;
    hipFunction_t fn_sparse_attn_split_b = nullptr, fn_sparse_attn_merge_b = nullptr, fn_kv_tree_commit = nullptr;
    hipFunction_t fn_moe_router_b = nullptr, fn_convert_router_f16 = nullptr, fn_moe_topk8_dedup_b = nullptr;
    hipFunction_t fn_shexp_gu_b = nullptr, fn_moe_gu_q4k = nullptr, fn_moe_gu_q5k = nullptr;
    hipFunction_t fn_moe_dn_q4k = nullptr, fn_moe_dn_q5k = nullptr, fn_moe_dn_q6k = nullptr, fn_moe_sh_dn_hc_b = nullptr;
    hipFunction_t fn_lmhead_q6k_b = nullptr, fn_argmax_s1_b = nullptr, fn_argmax_s2_b = nullptr;
    hipFunction_t fn_topk64_s1 = nullptr, fn_topk64_s2 = nullptr;

    // MTP blk.40 kernel handles
    hipFunction_t fn_mtp_prep_eh = nullptr, fn_mtp_eh_proj = nullptr;
    hipFunction_t fn_mtp_rms = nullptr, fn_mtp_hc_down = nullptr, fn_mtp_hc_up = nullptr;
    hipFunction_t fn_mtp_gemv_q5k = nullptr, fn_mtp_gemv_q5k_hc = nullptr, fn_mtp_bf16_cond = nullptr;
    hipFunction_t fn_mtp_q_nr = nullptr, fn_mtp_kv_store = nullptr;
    hipFunction_t fn_mtp_idx_k = nullptr, fn_mtp_idx_q = nullptr, fn_mtp_idx_score = nullptr, fn_mtp_idx_top = nullptr;
    hipFunction_t fn_mtp_sparse_split = nullptr, fn_mtp_sparse_merge = nullptr;
    hipFunction_t fn_mtp_router = nullptr, fn_mtp_topk8 = nullptr;
    hipFunction_t fn_mtp_moe_gu = nullptr, fn_mtp_moe_dn_hc = nullptr;
    hipFunction_t fn_mtp_lmhead = nullptr, fn_mtp_q6k_to_q4 = nullptr, fn_mtp_lmhead_q4 = nullptr, fn_mtp_q8_1 = nullptr, fn_mtp_am1 = nullptr, fn_mtp_am2 = nullptr, fn_mtp_chain_adv = nullptr;
    hipFunction_t fn_lmhead_col_rms = nullptr, fn_lmhead_col_fin = nullptr, fn_lmhead_build_col_q4 = nullptr;
    hipFunction_t fn_mtp_sel_cols = nullptr, fn_mtp_col_screen = nullptr, fn_mtp_s2_q6k = nullptr, fn_mtp_s2_am = nullptr;

    // Phase 4 WMMA B=1024 prefill kernel handles (separate HSACO module -> zero decode VGPR impact!)
    hipFunction_t fp_wmma_q8 = nullptr, fp_wmma_q8_m64 = nullptr, fp_wmma_hc_down_sk = nullptr, fp_hc_down_red = nullptr;
    hipFunction_t fp_wmma_hc_up_q8 = nullptr, fp_wmma_bf16 = nullptr, fp_wmma_router = nullptr;
    hipFunction_t fp_wmma_q5k = nullptr, fp_wmma_hc_up_q5k = nullptr;
    hipFunction_t fp_moe_sort_zero = nullptr, fp_moe_topk8_hist = nullptr, fp_moe_prefix_sum = nullptr, fp_moe_scatter = nullptr;
    hipFunction_t fp_moe_gu_q4k = nullptr, fp_moe_gu_q5k = nullptr;
    hipFunction_t fp_moe_dn_q4k = nullptr, fp_moe_dn_q5k = nullptr, fp_moe_dn_q6k = nullptr, fp_moe_sum_hc = nullptr;
    hipFunction_t fp_embed = nullptr, fp_rms_f16 = nullptr, fp_f32_to_f16 = nullptr, fp_silu_mul_f16 = nullptr;
    hipFunction_t fp_ple_gv = nullptr, fp_ple_conv = nullptr;
    hipFunction_t fp_gdn_conv = nullptr, fp_gdn_conv_commit = nullptr, fp_gdn_step = nullptr, fp_gdn_norm_f16 = nullptr;
    hipFunction_t fp_attn_q_nr = nullptr, fp_attn_kv_store = nullptr;
    hipFunction_t fp_idx_k_raw = nullptr, fp_idx_k_build = nullptr, fp_idx_q_nr = nullptr, fp_idx_score = nullptr, fp_idx_top512 = nullptr;
    hipFunction_t fp_sparse_gqa_f16 = nullptr, fp_sparse_gqa_q8 = nullptr, fp_mtp_prep_eh = nullptr;
    hipFunction_t fp_wmma_lmhead_q6k = nullptr, fp_am1_p = nullptr, fp_am2_p = nullptr;
    hipFunction_t fp_tk1_p = nullptr, fp_tk2_p = nullptr, fp_ple_conv_commit = nullptr;

    bool zero_copy_weights = true;
    void* d_weight_base = nullptr;
    size_t weight_data_bytes = 0;

    DeviceTensor tok_embd, output_w, output_hc_norm, output_hc_down, output_hc_up;
    std::vector<LayerWeights> layers;
    MtpWeights mtp;

    int max_ctx = 4096;
    int score_stride = 1024;
    bool kv_q8 = false;
    size_t kv_tok_u16() const { return kv_q8 ? 272ULL : 512ULL; }
    size_t kv_tok_bytes() const { return kv_tok_u16() * sizeof(uint16_t); }
    int n_attn_layers = 0, n_recr_layers = 0;
    std::vector<int> layer_to_attn_idx, layer_to_recr_idx;

    // Trunk KV + Recurrent States
    void* d_k_cache = nullptr;
    void* d_v_cache = nullptr;
    void* d_idx_k_raw = nullptr;
    void* d_idx_k_pool = nullptr;
    void* d_gdn_state = nullptr;
    void* d_gdn_conv = nullptr;
    void* d_ple_conv_hist = nullptr;

    // Pending buffers for rollback-safe GDN/PLE verify -> commit!
    float* d_all_pend_conv_out = nullptr; // [30, MAX_B, 8192]
    float* d_all_pend_g = nullptr;        // [30, MAX_B, 32]
    float* d_all_pend_beta = nullptr;     // [30, MAX_B, 32]
    float* d_all_pend_qkv = nullptr;      // [30, MAX_B, 8192]

    // MTP blk.40 own 1-layer KV + Indexer cache + 2-Stage Column-Screened Exact Q6_K Draft LM Head
    void* d_mtp_k_cache = nullptr;
    void* d_mtp_v_cache = nullptr;
    void* d_mtp_idx_raw = nullptr;
    void* d_mtp_idx_pool = nullptr;
    uint32_t* d_lmhead_col_q4 = nullptr;    // [2048, V/8=31040] col-major INT4 (254.3 MB VRAM)
    float*    d_lmhead_col_sq = nullptr;    // [2048] temp
    float*    d_lmhead_col_rms = nullptr;   // [2048]
    float*    d_lmhead_col_scale = nullptr; // [2048]
    int*      d_sel_cols = nullptr;         // [192]
    float*    d_sel_xw = nullptr;           // [192]
    int*      d_screen_ids = nullptr;       // [488]
    float*    d_screen_logits = nullptr;    // [488]
    uint16_t* d_router_f16 = nullptr;// [40, 257, 2048]    FP16 shadow copy of router + shexp gate

    // Pinned host-side 16-slot ring buffers (zero CPU-GPU race on async HtoD!) + L2-cached VRAM d_bp/d_mp
    BatchParams* h_bp_ring = nullptr;   int bp_ring_idx = 0; BatchParams* d_bp = nullptr;
    MtpStepParams* h_mp_ring = nullptr; int mp_ring_idx = 0; MtpStepParams* d_mp = nullptr;
    BatchParams* h_bp = nullptr;   // alias to slot 0 for tools
    MtpStepParams* h_mp = nullptr; // alias to slot 0 for tools
    int32_t* h_verify_toks = nullptr; int32_t* d_verify_toks = nullptr;
    int32_t* h_mtp_tok = nullptr;     int32_t* d_mtp_tok = nullptr;
    int32_t* h_chain_toks = nullptr;  int32_t* d_chain_toks = nullptr;
    int32_t* h_chain_stats = nullptr; int32_t* d_chain_stats = nullptr;
    float* h_ple_emb = nullptr;       float* d_ple_emb = nullptr;

    // Contiguous h_pool: [0..4] = trunk d_res_hc, [5] = mtp d_res_hc, [6] = zeros (pos=0)
    float* d_h_pool = nullptr;
    float* d_res_hc = nullptr;      // = d_h_pool
    float* d_mtp_res_hc = nullptr;  // = d_h_pool + 5*8192

    // Trunk batched scratch [MAX_B, ...]
    float* d_xn = nullptr;          // [MAX_B, 8192]
    float* d_hc_lo_inj = nullptr;   // [MAX_B, 260]
    float* d_cur = nullptr;         // [MAX_B, 2048]
    float* d_ple_key = nullptr;     // [MAX_B, 8192]
    float* d_ple_key_n = nullptr;   // [MAX_B, 8192]
    float* d_ple_qry_n = nullptr;   // [MAX_B, 8192]
    float* d_ple_val = nullptr;     // [MAX_B, 2048]
    float* d_ple_gated = nullptr;   // [MAX_B, 8192]
    float* d_ple_normed = nullptr;  // [MAX_B, 8192]
    float* d_qkvz = nullptr;        // [MAX_B, 12288]
    float* d_ba = nullptr;          // [MAX_B, 64]
    float* d_gdn_out = nullptr;     // [MAX_B, 4096]
    float* d_gdn_normed = nullptr;  // [MAX_B, 4096]
    float* d_q_full = nullptr;      // [MAX_B, 8192]
    float* d_q = nullptr;           // [MAX_B, 4096]
    float* d_q_gate = nullptr;      // [MAX_B, 4096]
    float* d_k = nullptr;           // [MAX_B, 512]
    float* d_v = nullptr;           // [MAX_B, 512]
    float* d_attn_out = nullptr;    // [MAX_B, 4096]
    float* d_attn_sp_m = nullptr;   // [MAX_B, 16, 4]
    float* d_attn_sp_l = nullptr;   // [MAX_B, 16, 4]
    float* d_attn_sp_o = nullptr;   // [MAX_B, 16, 4, 256]
    float* d_idx_q = nullptr;       // [MAX_B, 512]
    float* d_idx_k = nullptr;       // [MAX_B, 128]
    float* d_idx_scores = nullptr;  // [MAX_B, score_stride]
    int*   d_idx_top_pools = nullptr;// [MAX_B, 512]
    float* d_router_logits = nullptr;// [MAX_B, 256]
    float* d_sh_gate = nullptr;     // [MAX_B]
    int*   d_top_ids = nullptr;     // [MAX_B, 8]
    float* d_top_weights = nullptr; // [MAX_B, 8]
    float* d_moe_mid = nullptr;     // [MAX_B, 8, 512]
    float* d_shexp_mid = nullptr;   // [MAX_B, 512]
    float* d_logits = nullptr;      // [MAX_B, 248320]
    float* d_am_vals = nullptr;     // [MAX_B, 128]
    int*   d_am_ids = nullptr;      // [MAX_B, 128]
    float* d_topk_cand_vals = nullptr; // [MAX_B, 256]
    int*   d_topk_cand_ids  = nullptr; // [MAX_B, 256]
    float* h_topk_vals = nullptr;      // [MAX_B, 64] coherent host-mapped
    float* d_topk_vals = nullptr;
    int*   h_topk_ids  = nullptr;      // [MAX_B, 64] coherent host-mapped
    int*   d_topk_ids  = nullptr;

    // Multi-turn prefix cache (optional, initialized via init_prefix_cache())
    struct StateSnapshot {
        std::vector<int32_t> tokens;
        int32_t next_tok = 0;
        bool has_topk = false;
        float topk_vals[64]{};
        int32_t topk_ids[64]{};
        void* d_gdn_state = nullptr;
        void* d_gdn_conv = nullptr;
        void* d_ple_conv = nullptr;
        float* d_last_h = nullptr;
        uint64_t lru_tick = 0;
    };
    std::vector<StateSnapshot> snapshots;
    std::vector<int32_t> kv_tokens; // exact committed token history currently valid in KV cache
    uint64_t snap_tick = 0;

    // Persistent NVMe prefix checkpoint cache (--cache-dir)
    struct DiskCkptHeader {
        char     magic[8];
        uint32_t version;
        uint32_t n_tokens;
        int32_t  next_tok;
        uint32_t has_topk;
        uint32_t n_recr_layers;
        uint32_t n_attn_layers;
        uint32_t has_mtp;
        uint32_t kv_q8;
        uint64_t token_hash;
        float    topk_vals[64];
        int32_t  topk_ids[64];
    };
    struct DiskCkptEntry {
        std::string path;
        std::vector<int32_t> tokens;
        int32_t  next_tok = 0;
        bool     has_topk = false;
        float    topk_vals[64]{};
        int32_t  topk_ids[64]{};
        uint64_t token_hash = 0;
        uint64_t file_bytes = 0;
        uint64_t lru_tick = 0;
    };
    std::string disk_cache_dir;
    size_t disk_cache_max_bytes = 16ULL << 30;
    int disk_cache_min_tokens = 256;
    std::vector<DiskCkptEntry> disk_ckpts;
    uint64_t disk_cache_hits = 0;
    double last_disk_restore_ms = 0.0;

    // Async background NVMe writer (stages GPU->host in ~15-35 ms, flushes NVMe off critical path!)
    struct PendingDiskWrite {
        std::string tmp_path;
        std::string final_path;
        DiskCkptHeader hdr{};
        std::vector<int32_t> tokens;
        std::vector<uint8_t> payload;
    };
    std::mutex disk_mtx;
    std::condition_variable disk_cv;
    std::deque<PendingDiskWrite> disk_queue;
    std::thread disk_thread;
    bool disk_stop = false;

    void start_disk_writer() {
        if (disk_thread.joinable()) return;
        disk_stop = false;
        disk_thread = std::thread([this]() {
            for (;;) {
                PendingDiskWrite job;
                {
                    std::unique_lock<std::mutex> lk(disk_mtx);
                    disk_cv.wait(lk, [&]() { return disk_stop || !disk_queue.empty(); });
                    if (disk_queue.empty()) {
                        if (disk_stop) return;
                        continue;
                    }
                    job = std::move(disk_queue.front());
                    disk_queue.pop_front();
                }
                auto t0 = std::chrono::steady_clock::now();
                std::ofstream f(job.tmp_path, std::ios::binary | std::ios::trunc);
                bool ok = false;
                if (f) {
                    f.write(reinterpret_cast<const char*>(&job.hdr), sizeof(job.hdr));
                    f.write(reinterpret_cast<const char*>(job.tokens.data()), (std::streamsize)(job.tokens.size() * sizeof(int32_t)));
                    if (!job.payload.empty()) {
                        f.write(reinterpret_cast<const char*>(job.payload.data()), (std::streamsize)job.payload.size());
                    }
                    f.close();
                    ok = (bool)f;
                }
                std::error_code ec;
                if (!ok) {
                    std::filesystem::remove(job.tmp_path, ec);
                    continue;
                }
                std::filesystem::rename(job.tmp_path, job.final_path, ec);
                if (ec) { std::filesystem::remove(job.tmp_path, ec); continue; }
                uint64_t fbytes = (uint64_t)std::filesystem::file_size(job.final_path, ec);
                {
                    std::lock_guard<std::mutex> lk(disk_mtx);
                    bool dup = false;
                    for (auto& e : disk_ckpts) {
                        if (e.token_hash == job.hdr.token_hash && e.tokens.size() == job.tokens.size() && e.tokens == job.tokens) {
                            e.lru_tick = ++snap_tick; dup = true; break;
                        }
                    }
                    if (!dup) {
                        DiskCkptEntry e;
                        e.path = job.final_path;
                        e.tokens = std::move(job.tokens);
                        e.next_tok = job.hdr.next_tok;
                        e.has_topk = (job.hdr.has_topk != 0);
                        std::memcpy(e.topk_vals, job.hdr.topk_vals, sizeof(e.topk_vals));
                        std::memcpy(e.topk_ids,  job.hdr.topk_ids,  sizeof(e.topk_ids));
                        e.token_hash = job.hdr.token_hash;
                        e.file_bytes = fbytes;
                        e.lru_tick = ++snap_tick;
                        disk_ckpts.push_back(std::move(e));
                    }
                    uint64_t total_b = 0;
                    for (const auto& x : disk_ckpts) total_b += x.file_bytes;
                    while (total_b > disk_cache_max_bytes && disk_ckpts.size() > 1) {
                        size_t oldest = 0;
                        for (size_t i = 1; i < disk_ckpts.size(); ++i)
                            if (disk_ckpts[i].lru_tick < disk_ckpts[oldest].lru_tick) oldest = i;
                        total_b -= disk_ckpts[oldest].file_bytes;
                        std::filesystem::remove(disk_ckpts[oldest].path, ec);
                        disk_ckpts.erase(disk_ckpts.begin() + (ptrdiff_t)oldest);
                    }
                }
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                fprintf(stderr, "[halo-cache] Async NVMe saved: %u toks (%.1f MiB) in %.1f ms\n",
                        job.hdr.n_tokens, (double)fbytes / (1024.0 * 1024.0), ms);
            }
        });
    }

    void stop_disk_writer() {
        if (!disk_thread.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(disk_mtx);
            disk_stop = true;
        }
        disk_cv.notify_all();
        disk_thread.join();
    }

    // MTP + Q8_1 + MoE Dedup scratch
    float* d_mtp_eh_in = nullptr;     // [4, 4096]
    Q8_1_Blk* d_xq = nullptr;         // [MAX_B, 8192/32=256]
    Q8_1_Blk* d_xq_moe = nullptr;     // [MAX_B*8, 512/32=16]
    MoeUniqList* d_moe_uniq = nullptr;
    float* d_moe_slot_out = nullptr;  // [MAX_B, 8, 2048]

    // Phase 4 WMMA B=256 prefill scratch (lazily allocated on first cold prompt >= 24 toks, ~150 MB)
    int32_t*     d_p_toks = nullptr;
    float*       h_p_ple_f32 = nullptr; float* d_p_ple_f32 = nullptr;
    uint16_t*    d_p_ple_f16 = nullptr;
    float*       d_p_res_hc = nullptr;
    float*       d_p_splitk_buf = nullptr;
    uint16_t*    d_p_xn_f16 = nullptr;
    float*       d_p_lo_inj = nullptr;
    uint16_t*    d_p_lo_f16 = nullptr;
    float*       d_p_cur = nullptr;
    uint16_t*    d_p_cur_f16 = nullptr;
    float*       d_p_ple_key = nullptr;
    float*       d_p_ple_key_n = nullptr;
    float*       d_p_ple_qry_n = nullptr;
    float*       d_p_ple_val = nullptr;
    float*       d_p_ple_gated = nullptr;
    float*       d_p_ple_normed = nullptr;
    float*       d_p_qkvz = nullptr;
    float*       d_p_ba = nullptr;
    uint16_t*    d_p_conv_out = nullptr;
    float*       d_p_g = nullptr;
    float*       d_p_beta = nullptr;
    float*       d_p_gdn_out = nullptr;
    uint16_t*    d_p_gdn_f16 = nullptr;
    float*       d_p_q_full = nullptr;
    float*       d_p_q = nullptr;
    float*       d_p_q_gate = nullptr;
    float*       d_p_k = nullptr;
    float*       d_p_v = nullptr;
    uint16_t*    d_p_attn_f16 = nullptr;
    float*       d_p_idx_q = nullptr;
    float*       d_p_idx_k = nullptr;
    float*       d_p_idx_scores = nullptr;
    int*         d_p_idx_top = nullptr;
    float*       d_p_router = nullptr;
    float*       d_p_sh_gate = nullptr;
    MoeGroupBuf* d_p_moe_grp = nullptr;
    float*       d_p_shexp_g = nullptr;
    float*       d_p_shexp_u = nullptr;
    uint16_t*    d_p_shexp_f16 = nullptr;
    uint16_t*    d_p_moe_mid_f16 = nullptr;
    uint16_t*    d_p_slot_out = nullptr;
    uint16_t*    d_p_mtp_eh_f16 = nullptr;
    float*       d_p_mtp_res_hc = nullptr;

    // Phase 4B: B <= 128 Prompt-Lookup Speculative Verify scratch + rollback backup
    void*        d_p_bak_gdn_state = nullptr;
    void*        d_p_bak_gdn_conv = nullptr;
    void*        d_p_bak_ple_conv = nullptr;
    uint16_t*    d_p_spec_conv_out = nullptr;
    float*       d_p_spec_qkv = nullptr;
    float*       d_p_spec_g = nullptr;
    float*       d_p_spec_beta = nullptr;
    float*       d_p_logits = nullptr;
    float*       d_p_am_vals = nullptr;
    int*         d_p_am_ids = nullptr;
    int32_t*     h_p_verify_toks = nullptr; int32_t* d_p_verify_toks = nullptr;
    float*       d_p_topk_cvals = nullptr;  int*     d_p_topk_cids = nullptr;
    float*       h_p_topk_vals = nullptr;   float*   d_p_topk_vals = nullptr;
    int*         h_p_topk_ids = nullptr;    int*     d_p_topk_ids = nullptr;

    std::vector<int32_t> token_history;

    ~HaloEngineMTP() { destroy(); }

    void destroy() {
        stop_disk_writer();
        auto hfree = [&](auto*& p) { if (p) { hip.hipFree(p); p = nullptr; } };
        if (hip.lib_hip) {
            if (verify_exec) { hip.hipGraphExecDestroy(verify_exec); verify_exec = nullptr; }
            if (verify_graph) { hip.hipGraphDestroy(verify_graph); verify_graph = nullptr; }
            if (verify_nolm_exec) { hip.hipGraphExecDestroy(verify_nolm_exec); verify_nolm_exec = nullptr; }
            if (verify_nolm_graph) { hip.hipGraphDestroy(verify_nolm_graph); verify_nolm_graph = nullptr; }
            if (commit_exec) { hip.hipGraphExecDestroy(commit_exec); commit_exec = nullptr; }
            if (commit_graph) { hip.hipGraphDestroy(commit_graph); commit_graph = nullptr; }
            if (mtp_draft_exec) { hip.hipGraphExecDestroy(mtp_draft_exec); mtp_draft_exec = nullptr; }
            if (mtp_draft_graph) { hip.hipGraphDestroy(mtp_draft_graph); mtp_draft_graph = nullptr; }
            if (mtp_kv_exec) { hip.hipGraphExecDestroy(mtp_kv_exec); mtp_kv_exec = nullptr; }
            if (mtp_kv_graph) { hip.hipGraphDestroy(mtp_kv_graph); mtp_kv_graph = nullptr; }
            for (int d = 0; d <= MAX_MTP_DRAFTS; ++d) {
                if (mtp_chain_exec[d]) { hip.hipGraphExecDestroy(mtp_chain_exec[d]); mtp_chain_exec[d] = nullptr; }
                if (mtp_chain_graph[d]) { hip.hipGraphDestroy(mtp_chain_graph[d]); mtp_chain_graph[d] = nullptr; }
            }
            hfree(d_k_cache); hfree(d_v_cache); hfree(d_idx_k_raw); hfree(d_idx_k_pool);
            hfree(d_gdn_state); hfree(d_gdn_conv); hfree(d_ple_conv_hist);
            hfree(d_all_pend_conv_out); hfree(d_all_pend_g); hfree(d_all_pend_beta); hfree(d_all_pend_qkv);
            hfree(d_mtp_k_cache); hfree(d_mtp_v_cache); hfree(d_mtp_idx_raw); hfree(d_mtp_idx_pool);
            hfree(d_lmhead_col_q4); hfree(d_lmhead_col_sq); hfree(d_lmhead_col_rms); hfree(d_lmhead_col_scale);
            hfree(d_sel_cols); hfree(d_sel_xw); hfree(d_screen_ids); hfree(d_screen_logits);
            hfree(d_router_f16);
            hfree(d_h_pool); d_res_hc = nullptr; d_mtp_res_hc = nullptr;
            hfree(d_xn); hfree(d_hc_lo_inj); hfree(d_cur);
            hfree(d_ple_key); hfree(d_ple_key_n); hfree(d_ple_qry_n);
            hfree(d_ple_val); hfree(d_ple_gated); hfree(d_ple_normed);
            hfree(d_qkvz); hfree(d_ba); hfree(d_gdn_out); hfree(d_gdn_normed);
            hfree(d_q_full); hfree(d_q); hfree(d_q_gate); hfree(d_k); hfree(d_v);
            hfree(d_attn_out); hfree(d_attn_sp_m); hfree(d_attn_sp_l); hfree(d_attn_sp_o); hfree(d_idx_q); hfree(d_idx_k);
            hfree(d_idx_scores); hfree(d_idx_top_pools);
            hfree(d_router_logits); hfree(d_sh_gate); hfree(d_top_ids); hfree(d_top_weights);
            hfree(d_moe_mid); hfree(d_shexp_mid);
            hfree(d_logits); hfree(d_am_vals); hfree(d_am_ids);
            hfree(d_topk_cand_vals); hfree(d_topk_cand_ids);
            if (h_topk_vals) { hip.hipHostFree(h_topk_vals); h_topk_vals = nullptr; d_topk_vals = nullptr; }
            if (h_topk_ids)  { hip.hipHostFree(h_topk_ids);  h_topk_ids  = nullptr; d_topk_ids  = nullptr; }
            for (auto& s : snapshots) {
                hfree(s.d_gdn_state); hfree(s.d_gdn_conv); hfree(s.d_ple_conv); hfree(s.d_last_h);
            }
            snapshots.clear(); hfree(d_mtp_eh_in);
            hfree(d_xq); hfree(d_xq_moe); hfree(d_moe_uniq); hfree(d_moe_slot_out);
            hfree(d_p_toks); hfree(d_p_ple_f16); hfree(d_p_res_hc); hfree(d_p_splitk_buf); hfree(d_p_xn_f16);
            hfree(d_p_lo_inj); hfree(d_p_lo_f16); hfree(d_p_cur); hfree(d_p_cur_f16);
            hfree(d_p_ple_key); hfree(d_p_ple_key_n); hfree(d_p_ple_qry_n);
            hfree(d_p_ple_val); hfree(d_p_ple_gated); hfree(d_p_ple_normed);
            hfree(d_p_qkvz); hfree(d_p_ba); hfree(d_p_conv_out); hfree(d_p_g); hfree(d_p_beta);
            hfree(d_p_gdn_out); hfree(d_p_gdn_f16);
            hfree(d_p_q_full); hfree(d_p_q); hfree(d_p_q_gate); hfree(d_p_k); hfree(d_p_v); hfree(d_p_attn_f16);
            hfree(d_p_idx_q); hfree(d_p_idx_k); hfree(d_p_idx_scores); hfree(d_p_idx_top);
            hfree(d_p_router); hfree(d_p_sh_gate); hfree(d_p_moe_grp);
            hfree(d_p_shexp_g); hfree(d_p_shexp_u); hfree(d_p_shexp_f16);
            hfree(d_p_moe_mid_f16); hfree(d_p_slot_out); hfree(d_p_mtp_eh_f16); hfree(d_p_mtp_res_hc);
            hfree(d_p_bak_gdn_state); hfree(d_p_bak_gdn_conv); hfree(d_p_bak_ple_conv);
            hfree(d_p_spec_conv_out); hfree(d_p_spec_qkv); hfree(d_p_spec_g); hfree(d_p_spec_beta);
            hfree(d_p_logits); hfree(d_p_am_vals); hfree(d_p_am_ids);
            hfree(d_p_topk_cvals); hfree(d_p_topk_cids);
            if (h_p_ple_f32) { hip.hipHostFree(h_p_ple_f32); h_p_ple_f32 = nullptr; d_p_ple_f32 = nullptr; }
            if (h_p_verify_toks) { hip.hipHostFree(h_p_verify_toks); h_p_verify_toks = nullptr; d_p_verify_toks = nullptr; }
            if (h_p_topk_vals) { hip.hipHostFree(h_p_topk_vals); h_p_topk_vals = nullptr; d_p_topk_vals = nullptr; }
            if (h_p_topk_ids)  { hip.hipHostFree(h_p_topk_ids);  h_p_topk_ids  = nullptr; d_p_topk_ids  = nullptr; }
            prefill_bufs_ready = false;
            hfree(d_bp); hfree(d_mp);
            auto hhost = [&](auto*& p, auto*& dp) { if (p) { hip.hipHostFree(p); p = nullptr; dp = nullptr; } };
            if (h_bp_ring) { hip.hipHostFree(h_bp_ring); h_bp_ring = nullptr; h_bp = nullptr; }
            if (h_mp_ring) { hip.hipHostFree(h_mp_ring); h_mp_ring = nullptr; h_mp = nullptr; }
            hhost(h_verify_toks, d_verify_toks); hhost(h_mtp_tok, d_mtp_tok);
            hhost(h_chain_toks, d_chain_toks); hhost(h_chain_stats, d_chain_stats);
            hhost(h_ple_emb, d_ple_emb);
            if (d_weight_base) {
                if (zero_copy_weights) hip.hipHostUnregister(gguf.mmap_base);
                else hip.hipFree(d_weight_base);
                d_weight_base = nullptr;
            }
            if (prefill_mod) { hip.hipModuleUnload(prefill_mod); prefill_mod = nullptr; }
            if (mod) { hip.hipModuleUnload(mod); mod = nullptr; }
            if (stream) { hip.hipStreamDestroy(stream); stream = nullptr; }
        }
    }

    static uint64_t fnv1a(const std::string& s) {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
        return h;
    }

    void load_kernels(std::string cache_dir = "") {
        if (cache_dir.empty()) {
            const char* env_h = std::getenv("HALO_HSACO_DIR");
            cache_dir = (env_h && *env_h) ? std::string(env_h) : std::string("build");
        }
        std::string src = get_phase2c_mtp_hip_source();
        uint64_t h = fnv1a(src);
        char fname[256];
        snprintf(fname, sizeof(fname), "%s/phase2c_mtp_gfx1151_%016llx.hsaco",
                 cache_dir.c_str(), (unsigned long long)h);

        std::vector<uint8_t> hsaco;
        if (std::filesystem::exists(fname)) {
            std::ifstream ifs(fname, std::ios::binary | std::ios::ate);
            size_t sz = (size_t)ifs.tellg();
            ifs.seekg(0);
            hsaco.resize(sz);
            ifs.read(reinterpret_cast<char*>(hsaco.data()), sz);
            printf("[halo-mtp] Loaded cached gfx1151 HSACO: %s (%.1f KiB)\n", fname, sz / 1024.0);
        } else {
            auto t0 = std::chrono::steady_clock::now();
            hsaco = hip.compile_hip_to_hsaco(src, "phase2c_mtp.hip");
            auto t1 = std::chrono::steady_clock::now();
            std::filesystem::create_directories(cache_dir);
            std::ofstream ofs(fname, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(hsaco.data()), hsaco.size());
            printf("[halo-mtp] Compiled gfx1151 HSACO via COMGR in %.0f ms (%.1f KiB)\n",
                   std::chrono::duration<double, std::milli>(t1 - t0).count(), hsaco.size() / 1024.0);
        }

        hip.check_hip(hip.hipModuleLoadData(&mod, hsaco.data()), "hipModuleLoadData");
        auto gf = [&](hipFunction_t& fn, const char* name) {
            hip.check_hip(hip.hipModuleGetFunction(&fn, mod, name), name);
        };
        gf(fn_q8_1_b, "quantize_f32_to_q8_1_b");
        gf(fn_q8_1_n, "quantize_f32_to_q8_1_n");
        gf(fn_embed_b, "embed_iq4_nl_init_hc_b");
        gf(fn_rms_b, "grouped_rms_norm_b");
        gf(fn_rms_q8_b, "grouped_rms_norm_q8_b");
        gf(fn_hc_down_b, "hc_down_inject_silu_q8_b");
        gf(fn_hc_up_b, "hc_up_pre_mix_q8_b");
        gf(fn_q8_hc_comb_b, "gemm_q8_0_hc_combine_b");
        gf(fn_ple_bf16_b, "gemm_bf16_ple_b");
        gf(fn_ple_gv_b, "ple_gate_value_b");
        gf(fn_ple_conv_ver_b, "ple_conv1d_verify_b");
        gf(fn_ple_conv_com, "ple_conv1d_commit");
        gf(fn_gdn_qkvz_ba_b, "gdn_qkvz_ba_q8_b");
        gf(fn_gdn_conv_ver_b, "gdn_conv_l2_bg_verify_b");
        gf(fn_gdn_step_ver_b, "gdn_step_verify_f32_b");
        gf(fn_gdn_com_states, "gdn_commit_all_states");
        gf(fn_gdn_com_convs, "gdn_commit_all_convs");
        gf(fn_gdn_norm_b, "gdn_norm_sigmoid_gate_b");
        gf(fn_attn_qkv_b, "attn_qkv_q8_b");
        gf(fn_bf16_cond_b, "gemm_bf16_cond_b");
        gf(fn_attn_q_nr_b, "attn_q_norm_rope_b");
        gf(fn_attn_kv_store_b, "attn_kv_norm_rope_store_b");
        gf(fn_idx_k_pool_b, "indexer_k_store_and_pool_b");
        gf(fn_idx_q_nr_b, "indexer_q_norm_rope_b");
        gf(fn_idx_score_b, "indexer_score_pools_b");
        gf(fn_idx_top512_b, "indexer_select_top512_b");
        gf(fn_sparse_attn_split_b, "sparse_gqa_split_b");
        gf(fn_sparse_attn_merge_b, "sparse_gqa_merge_b");
        gf(fn_kv_tree_commit, "kv_tree_commit_layer");
        gf(fn_moe_router_b, "moe_router_gemv_f32_b");
        gf(fn_convert_router_f16, "convert_router_f32_to_f16");
        gf(fn_moe_topk8_dedup_b, "moe_topk8_and_dedup_b");
        gf(fn_shexp_gu_b, "shexp_gate_up_q8_b");
        gf(fn_moe_gu_q4k, "moe_gu_q4k_b");
        gf(fn_moe_gu_q5k, "moe_gu_q5k_b");
        gf(fn_moe_dn_q4k, "moe_dn_q4k_b");
        gf(fn_moe_dn_q5k, "moe_dn_q5k_b");
        gf(fn_moe_dn_q6k, "moe_dn_q6k_b");
        gf(fn_moe_sh_dn_hc_b, "moe_shexp_down_hc_combine_b");
        gf(fn_lmhead_q6k_b, "gemm_q6_k_b");
        gf(fn_argmax_s1_b, "argmax_f32_stage1_b");
        gf(fn_argmax_s2_b, "argmax_f32_stage2_b");
        gf(fn_topk64_s1, "topk64_stage1_b");
        gf(fn_topk64_s2, "topk64_stage2_b");

        gf(fn_mtp_prep_eh, "mtp_prep_eh_in");
        gf(fn_mtp_eh_proj, "mtp_eh_proj_q5k");
        gf(fn_mtp_rms, "mtp_grouped_rms_norm");
        gf(fn_mtp_hc_down, "mtp_hc_down_silu_q5k");
        gf(fn_mtp_hc_up, "mtp_hc_up_mix_q5k");
        gf(fn_mtp_gemv_q5k, "mtp_gemv_q5k");
        gf(fn_mtp_gemv_q5k_hc, "mtp_gemv_q5k_hc_combine");
        gf(fn_mtp_bf16_cond, "mtp_gemv_bf16_cond");
        gf(fn_mtp_q_nr, "mtp_attn_q_norm_rope");
        gf(fn_mtp_kv_store, "mtp_attn_kv_store");
        gf(fn_mtp_idx_k, "mtp_idx_k_store_pool");
        gf(fn_mtp_idx_q, "mtp_idx_q_norm_rope");
        gf(fn_mtp_idx_score, "mtp_idx_score_pools");
        gf(fn_mtp_idx_top, "mtp_idx_select_top512");
        gf(fn_mtp_sparse_split, "mtp_sparse_gqa_split");
        gf(fn_mtp_sparse_merge, "mtp_sparse_gqa_merge");
        gf(fn_mtp_router, "mtp_router_gemv_f32");
        gf(fn_mtp_topk8, "mtp_router_topk8");
        gf(fn_mtp_moe_gu, "mtp_moe_sh_gate_up_q5k");
        gf(fn_mtp_moe_dn_hc, "mtp_moe_sh_down_hc_q5k");
        gf(fn_mtp_lmhead, "mtp_lmhead_q6k");
        gf(fn_mtp_q6k_to_q4, "quantize_q6k_to_q4_64_lmhead");
        gf(fn_mtp_lmhead_q4, "mtp_lmhead_q4_64");
        gf(fn_mtp_q8_1, "mtp_quantize_f32_to_q8_1");
        gf(fn_mtp_am1, "mtp_argmax_s1");
        gf(fn_mtp_am2, "mtp_argmax_s2");
        gf(fn_mtp_chain_adv, "mtp_chain_advance");
        gf(fn_lmhead_col_rms, "lmhead_col_rms_q6k");
        gf(fn_lmhead_col_fin, "lmhead_col_finalize_stats");
        gf(fn_lmhead_build_col_q4, "lmhead_build_col_q4_q6k");
        gf(fn_mtp_sel_cols, "mtp_select_top_cols");
        gf(fn_mtp_col_screen, "mtp_col_screen_top488");
        gf(fn_mtp_s2_q6k, "mtp_stage2_q6k_cands");
        gf(fn_mtp_s2_am, "mtp_stage2_argmax");
    }

    void load_prefill_kernels(std::string cache_dir = "") {
        if (cache_dir.empty()) {
            const char* env_h = std::getenv("HALO_HSACO_DIR");
            cache_dir = (env_h && *env_h) ? std::string(env_h) : std::string("build");
        }
        if (prefill_mod) return;
        std::string src = get_phase4_wmma_prefill_hip_source();
        uint64_t h = fnv1a(src);
        char fname[256];
        snprintf(fname, sizeof(fname), "%s/phase4_wmma_prefill_gfx1151_%016llx.hsaco",
                 cache_dir.c_str(), (unsigned long long)h);

        std::vector<uint8_t> hsaco;
        if (std::filesystem::exists(fname)) {
            std::ifstream ifs(fname, std::ios::binary | std::ios::ate);
            size_t sz = (size_t)ifs.tellg();
            ifs.seekg(0);
            hsaco.resize(sz);
            ifs.read(reinterpret_cast<char*>(hsaco.data()), sz);
            printf("[halo-wmma] Loaded cached WMMA prefill HSACO: %s (%.1f KiB)\n", fname, sz / 1024.0);
        } else {
            auto t0 = std::chrono::steady_clock::now();
            hsaco = hip.compile_hip_to_hsaco(src, "phase4_wmma_prefill.hip");
            auto t1 = std::chrono::steady_clock::now();
            std::filesystem::create_directories(cache_dir);
            std::ofstream ofs(fname, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(hsaco.data()), hsaco.size());
            printf("[halo-wmma] Compiled WMMA prefill HSACO via COMGR in %.0f ms (%.1f KiB)\n",
                   std::chrono::duration<double, std::milli>(t1 - t0).count(), hsaco.size() / 1024.0);
        }
        hip.check_hip(hip.hipModuleLoadData(&prefill_mod, hsaco.data()), "hipModuleLoadData prefill");
        auto gp = [&](hipFunction_t& fn, const char* name) {
            hip.check_hip(hip.hipModuleGetFunction(&fn, prefill_mod, name), name);
        };
        gp(fp_wmma_q8, "wmma_q8_0_f16_p");
        gp(fp_wmma_q8_m64, "wmma_q8_0_f16_m64_p");
        gp(fp_wmma_hc_down_sk, "wmma_hc_down_splitk_q8_p");
        gp(fp_hc_down_red, "hc_down_reduce_silu_p");
        gp(fp_wmma_hc_up_q8, "wmma_hc_up_q8_0_p");
        gp(fp_wmma_bf16, "wmma_bf16_f16_p");
        gp(fp_wmma_router, "wmma_router_f16_p");
        gp(fp_wmma_q5k, "wmma_q5_k_f16_p");
        gp(fp_wmma_hc_up_q5k, "wmma_hc_up_q5_k_p");
        gp(fp_moe_sort_zero, "moe_sort_zero_p");
        gp(fp_moe_topk8_hist, "moe_topk8_hist_p");
        gp(fp_moe_prefix_sum, "moe_prefix_sum_p");
        gp(fp_moe_scatter, "moe_scatter_p");
        gp(fp_moe_gu_q4k, "moe_gu_wmma_q4k_p");
        gp(fp_moe_gu_q5k, "moe_gu_wmma_q5k_p");
        gp(fp_moe_dn_q4k, "moe_dn_wmma_q4k_p");
        gp(fp_moe_dn_q5k, "moe_dn_wmma_q5k_p");
        gp(fp_moe_dn_q6k, "moe_dn_wmma_q6k_p");
        gp(fp_moe_sum_hc, "moe_sum_hc_combine_p");
        gp(fp_embed, "embed_iq4_nl_p");
        gp(fp_rms_f16, "grouped_rms_norm_f16_p");
        gp(fp_f32_to_f16, "f32_to_f16_p");
        gp(fp_silu_mul_f16, "silu_mul_f16_p");
        gp(fp_ple_gv, "ple_gate_value_p");
        gp(fp_ple_conv, "ple_conv1d_prefill_p");
        gp(fp_gdn_conv, "gdn_conv_l2_bg_prefill_p");
        gp(fp_gdn_conv_commit, "gdn_conv_commit_p");
        gp(fp_gdn_step, "gdn_step_chunk_wmma_p");
        gp(fp_gdn_norm_f16, "gdn_norm_gate_f16_p");
        gp(fp_attn_q_nr, "attn_q_nr_p");
        gp(fp_attn_kv_store, "attn_kv_store_p");
        gp(fp_idx_k_raw, "idx_k_store_raw_p");
        gp(fp_idx_k_build, "idx_k_build_pools_p");
        gp(fp_idx_q_nr, "idx_q_nr_p");
        gp(fp_idx_score, "idx_score_pools_p");
        gp(fp_idx_top512, "idx_select_top512_p");
        gp(fp_sparse_gqa_f16, "sparse_gqa_prefill_f16_p");
        gp(fp_sparse_gqa_q8,  "sparse_gqa_prefill_q8_p");
        gp(fp_mtp_prep_eh, "mtp_prep_eh_p");
        gp(fp_wmma_lmhead_q6k, "wmma_lmhead_q6k_p");
        gp(fp_am1_p, "argmax_f32_s1_p");
        gp(fp_am2_p, "argmax_f32_s2_p");
        gp(fp_tk1_p, "topk64_s1_p");
        gp(fp_tk2_p, "topk64_s2_p");
        gp(fp_ple_conv_commit, "ple_conv_commit_p");
    }

    void ensure_prefill_buffers() {
        if (prefill_bufs_ready) return;
        load_prefill_kernels();
        auto alloc = [&](auto*& p, size_t cnt) {
            hip.check_hip(hip.hipMalloc(reinterpret_cast<void**>(&p), cnt * sizeof(*p)), "prefill hipMalloc");
        };
        const size_t MB = PREFILL_MAX_B;
        alloc(d_p_toks, MB);
        unsigned int coh = hipHostMallocMapped | hipHostMallocCoherent;
        hip.check_hip(hip.hipHostMalloc(reinterpret_cast<void**>(&h_p_ple_f32), MB * 2048ULL * sizeof(float), coh), "p_ple coh");
        hip.check_hip(hip.hipHostGetDevicePointer(reinterpret_cast<void**>(&d_p_ple_f32), h_p_ple_f32, 0), "p_ple dev");
        alloc(d_p_ple_f16, MB * 2048ULL);
        alloc(d_p_res_hc, MB * 8192ULL);
        alloc(d_p_splitk_buf, 4ULL * MB * 260ULL);
        alloc(d_p_xn_f16, MB * 8192ULL);
        alloc(d_p_lo_inj, MB * 260ULL);
        alloc(d_p_lo_f16, MB * 256ULL);
        alloc(d_p_cur, MB * 2048ULL);
        alloc(d_p_cur_f16, MB * 2048ULL);
        alloc(d_p_ple_key, MB * 8192ULL);
        alloc(d_p_ple_key_n, MB * 8192ULL);
        alloc(d_p_ple_qry_n, MB * 8192ULL);
        alloc(d_p_ple_val, MB * 2048ULL);
        alloc(d_p_ple_gated, MB * 8192ULL);
        alloc(d_p_ple_normed, MB * 8192ULL);
        alloc(d_p_qkvz, MB * 12288ULL);
        alloc(d_p_ba, MB * 64ULL);
        alloc(d_p_conv_out, MB * 8192ULL);
        alloc(d_p_g, MB * 32ULL);
        alloc(d_p_beta, MB * 32ULL);
        alloc(d_p_gdn_out, MB * 4096ULL);
        alloc(d_p_gdn_f16, MB * 4096ULL);
        alloc(d_p_q_full, MB * 8192ULL);
        alloc(d_p_q, MB * 4096ULL);
        alloc(d_p_q_gate, MB * 4096ULL);
        alloc(d_p_k, MB * 512ULL);
        alloc(d_p_v, MB * 512ULL);
        alloc(d_p_attn_f16, MB * 4096ULL);
        alloc(d_p_idx_q, MB * 512ULL);
        alloc(d_p_idx_k, MB * 128ULL);
        alloc(d_p_idx_scores, MB * (size_t)score_stride);
        alloc(d_p_idx_top, MB * 512ULL);
        alloc(d_p_router, MB * 256ULL);
        alloc(d_p_sh_gate, MB);
        alloc(d_p_moe_grp, 1ULL);
        alloc(d_p_shexp_g, MB * 512ULL);
        alloc(d_p_shexp_u, MB * 512ULL);
        alloc(d_p_shexp_f16, MB * 512ULL);
        alloc(d_p_moe_mid_f16, MB * 8ULL * 512ULL);
        alloc(d_p_slot_out, MB * 8ULL * 2048ULL);
        alloc(d_p_mtp_eh_f16, MB * 4ULL * 4096ULL);
        alloc(d_p_mtp_res_hc, MB * 8192ULL);
        // Phase 4B B<=64 speculative verify buffers
        const size_t SB = SPEC_WMMA_MAX_B;
        hip.check_hip(hip.hipMalloc(&d_p_bak_gdn_state, (size_t)n_recr_layers * 32ULL * 128ULL * 128ULL * sizeof(float)), "bak gdn");
        hip.check_hip(hip.hipMalloc(&d_p_bak_gdn_conv,  (size_t)n_recr_layers * 3ULL * 8192ULL * sizeof(float)), "bak conv");
        hip.check_hip(hip.hipMalloc(&d_p_bak_ple_conv,  9ULL * 8192ULL * sizeof(float)), "bak ple");
        alloc(d_p_spec_conv_out, (size_t)n_recr_layers * SB * 8192ULL);
        alloc(d_p_spec_qkv,      (size_t)n_recr_layers * SB * 8192ULL);
        alloc(d_p_spec_g,        (size_t)n_recr_layers * SB * 32ULL);
        alloc(d_p_spec_beta,     (size_t)n_recr_layers * SB * 32ULL);
        alloc(d_p_logits,        SB * (size_t)hp.vocab_size);
        alloc(d_p_am_vals,       SB * 128ULL);
        alloc(d_p_am_ids,        SB * 128ULL);
        alloc(d_p_topk_cvals,    SB * 256ULL);
        alloc(d_p_topk_cids,     SB * 256ULL);
        auto alloc_coh_p = [&](auto*& hp_ptr, auto*& dp_ptr, size_t cnt) {
            hip.check_hip(hip.hipHostMalloc(reinterpret_cast<void**>(&hp_ptr), cnt * sizeof(*hp_ptr), coh), "alloc coh p");
            hip.check_hip(hip.hipHostGetDevicePointer(reinterpret_cast<void**>(&dp_ptr), hp_ptr, 0), "dev coh p");
        };
        alloc_coh_p(h_p_verify_toks, d_p_verify_toks, SB);
        alloc_coh_p(h_p_topk_vals,   d_p_topk_vals,   SB * 64ULL);
        alloc_coh_p(h_p_topk_ids,    d_p_topk_ids,    SB * 64ULL);
        prefill_bufs_ready = true;
    }

    void init(const std::string& model_path,
              const std::string& engram_path,
              int ctx_len = 4096,
              bool use_zero_copy = false,
              bool load_merges = false,
              bool use_kv_q8 = false) {
        auto t0 = std::chrono::steady_clock::now();
        hip.init();
        hip.check_hip(hip.hipSetDevice(0), "hipSetDevice");
        hip.check_hip(hip.hipStreamCreate(&stream), "hipStreamCreate");
        load_kernels();
        load_prefill_kernels();

        gguf.open_file(model_path, true, load_merges);
        hp = gguf.hp;
        max_ctx = ctx_len;
        kv_q8 = use_kv_q8;
        score_stride = (max_ctx / 4) + 16;
        zero_copy_weights = use_zero_copy;

        if (!engram_path.empty()) {
            engram.open(engram_path, hp);
        }

        weight_data_bytes = gguf.file_size - gguf.data_offset;
        if (zero_copy_weights) {
            hip.check_hip(hip.hipHostRegister(gguf.mmap_base, gguf.file_size, hipHostRegisterMapped), "hipHostRegister");
            void* dev_mmap = nullptr;
            hip.check_hip(hip.hipHostGetDevicePointer(&dev_mmap, gguf.mmap_base, 0), "hipHostGetDevicePointer");
            d_weight_base = static_cast<uint8_t*>(dev_mmap) + gguf.data_offset;
        } else {
            hip.check_hip(hip.hipMalloc(&d_weight_base, weight_data_bytes), "hipMalloc weights");
            const size_t chunk = 512ULL * 1024 * 1024;
            for (size_t off = 0; off < weight_data_bytes; off += chunk) {
                size_t n = std::min(chunk, weight_data_bytes - off);
                hip.check_hip(hip.hipMemcpy(static_cast<uint8_t*>(d_weight_base) + off,
                    gguf.mmap_base + gguf.data_offset + off, n, hipMemcpyHostToDevice), "hipMemcpy weights");
            }
        }

        auto bind = [&](const std::string& name) -> DeviceTensor {
            const auto& ti = gguf.get(name);
            DeviceTensor dt;
            dt.ptr = static_cast<uint8_t*>(d_weight_base) + ti.offset;
            dt.type = ti.type;
            for (int d = 0; d < 4; ++d) dt.ne[d] = ti.ne[d];
            dt.nbytes = ti.nbytes;
            return dt;
        };

        tok_embd       = bind("token_embd.weight");
        output_w       = bind("output.weight");
        output_hc_norm = bind("output_hc_norm.weight");
        output_hc_down = bind("output_hc_down.weight");
        output_hc_up   = bind("output_hc_up.weight");

        layers.resize(hp.n_layer);
        layer_to_attn_idx.assign(hp.n_layer, -1);
        layer_to_recr_idx.assign(hp.n_layer, -1);
        n_attn_layers = 0; n_recr_layers = 0;

        for (int il = 0; il < hp.n_layer; ++il) {
            auto& L = layers[il];
            std::string p = "blk." + std::to_string(il) + ".";
            L.is_recr = (il < (int)hp.is_recurrent.size()) ? hp.is_recurrent[il] : ((il + 1) % 4 != 0);
            L.is_ple  = (il == hp.ple_layer) && gguf.has(p + "ple_key.weight");

            L.hc_attn_norm        = bind(p + "hc_attn_norm.weight");
            L.hc_attn_down_inject = bind(p + "hc_attn_down_inject.weight");
            L.hc_attn_up          = bind(p + "hc_attn_up.weight");
            L.hc_ffn_norm         = bind(p + "hc_ffn_norm.weight");
            L.hc_ffn_down_inject  = bind(p + "hc_ffn_down_inject.weight");
            L.hc_ffn_up           = bind(p + "hc_ffn_up.weight");

            if (L.is_recr) {
                layer_to_recr_idx[il] = n_recr_layers++;
                L.attn_qkv_gate  = bind(p + "attn_qkv_gate.weight");
                L.ssm_conv1d     = bind(p + "ssm_conv1d.weight");
                L.ssm_beta_alpha = bind(p + "ssm_beta_alpha.weight");
                L.ssm_dt_bias    = bind(p + "ssm_dt.bias");
                L.ssm_a          = bind(p + "ssm_a");
                L.ssm_norm       = bind(p + "ssm_norm.weight");
                L.ssm_out        = bind(p + "ssm_out.weight");
            } else {
                layer_to_attn_idx[il] = n_attn_layers++;
                L.attn_q      = bind(p + "attn_q.weight");
                L.attn_k      = bind(p + "attn_k.weight");
                L.attn_v      = bind(p + "attn_v.weight");
                L.attn_o      = bind(p + "attn_output.weight");
                L.attn_q_norm = bind(p + "attn_q_norm.weight");
                L.attn_k_norm = bind(p + "attn_k_norm.weight");
                L.idx_q_proj  = bind(p + "indexer.q_proj.weight");
                L.idx_k_proj  = bind(p + "indexer.k_proj.weight");
                L.idx_q_norm  = bind(p + "indexer.q_norm.weight");
                L.idx_k_norm  = bind(p + "indexer.k_norm.weight");
            }
            if (L.is_ple) {
                L.ple_key        = bind(p + "ple_key.weight");
                L.ple_value      = bind(p + "ple_value.weight");
                L.ple_norm_key   = bind(p + "ple_norm_key.weight");
                L.ple_norm_query = bind(p + "ple_norm_query.weight");
                L.ple_norm_conv  = bind(p + "ple_norm_conv.weight");
                L.ple_conv1d     = bind(p + "ple_conv1d.weight");
            }
            L.ffn_gate_inp       = bind(p + "ffn_gate_inp.weight");
            L.ffn_gate_exps      = bind(p + "ffn_gate_exps.weight");
            L.ffn_up_exps        = bind(p + "ffn_up_exps.weight");
            L.ffn_down_exps      = bind(p + "ffn_down_exps.weight");
            L.ffn_gate_inp_shexp = bind(p + "ffn_gate_inp_shexp.weight");
            L.ffn_gate_shexp     = bind(p + "ffn_gate_shexp.weight");
            L.ffn_up_shexp       = bind(p + "ffn_up_shexp.weight");
            L.ffn_down_shexp     = bind(p + "ffn_down_shexp.weight");
        }

        // Bind grafted blk.40 MTP weights
        if (gguf.has("blk.40.nextn.eh_proj.weight")) {
            mtp.present = true;
            std::string p = "blk.40.";
            mtp.eh_proj            = bind(p + "nextn.eh_proj.weight");
            mtp.enorm              = bind(p + "nextn.enorm.weight");
            mtp.hnorm              = bind(p + "nextn.hnorm.weight");
            mtp.hc_head_norm       = bind(p + "nextn.hc_head_norm.weight");
            mtp.hc_head_down       = bind(p + "nextn.hc_head_down.weight");
            mtp.hc_head_up         = bind(p + "nextn.hc_head_up.weight");
            mtp.hc_attn_norm       = bind(p + "hc_attn_norm.weight");
            mtp.hc_attn_down_inject= bind(p + "hc_attn_down_inject.weight");
            mtp.hc_attn_up         = bind(p + "hc_attn_up.weight");
            mtp.hc_ffn_norm        = bind(p + "hc_ffn_norm.weight");
            mtp.hc_ffn_down_inject = bind(p + "hc_ffn_down_inject.weight");
            mtp.hc_ffn_up          = bind(p + "hc_ffn_up.weight");
            mtp.attn_q             = bind(p + "attn_q.weight");
            mtp.attn_k             = bind(p + "attn_k.weight");
            mtp.attn_v             = bind(p + "attn_v.weight");
            mtp.attn_o             = bind(p + "attn_output.weight");
            mtp.attn_q_norm        = bind(p + "attn_q_norm.weight");
            mtp.attn_k_norm        = bind(p + "attn_k_norm.weight");
            mtp.idx_q_proj         = bind(p + "indexer.q_proj.weight");
            mtp.idx_k_proj         = bind(p + "indexer.k_proj.weight");
            mtp.idx_q_norm         = bind(p + "indexer.q_norm.weight");
            mtp.idx_k_norm         = bind(p + "indexer.k_norm.weight");
            mtp.ffn_gate_inp       = bind(p + "ffn_gate_inp.weight");
            mtp.ffn_gate_exps      = bind(p + "ffn_gate_exps.weight");
            mtp.ffn_up_exps        = bind(p + "ffn_up_exps.weight");
            mtp.ffn_down_exps      = bind(p + "ffn_down_exps.weight");
            mtp.ffn_gate_inp_shexp = bind(p + "ffn_gate_inp_shexp.weight");
            mtp.ffn_gate_shexp     = bind(p + "ffn_gate_shexp.weight");
            mtp.ffn_up_shexp       = bind(p + "ffn_up_shexp.weight");
            mtp.ffn_down_shexp     = bind(p + "ffn_down_shexp.weight");
        }

        auto alloc = [&](auto*& p, size_t count) {
            hip.check_hip(hip.hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(*p)), "hipMalloc");
        };
        auto alloc_bytes = [&](void*& p, size_t bytes) {
            hip.check_hip(hip.hipMalloc(&p, bytes), "hipMalloc bytes");
        };

        size_t kv_per_layer = (size_t)max_ctx * kv_tok_bytes();
        size_t idx_raw_per_layer = (size_t)max_ctx * 128ULL * sizeof(uint16_t);
        size_t idx_pool_per_layer = (size_t)(max_ctx / 4 + 1) * 128ULL * sizeof(uint16_t);

        alloc_bytes(d_k_cache, (size_t)n_attn_layers * kv_per_layer);
        alloc_bytes(d_v_cache, (size_t)n_attn_layers * kv_per_layer);
        alloc_bytes(d_idx_k_raw, (size_t)n_attn_layers * idx_raw_per_layer);
        alloc_bytes(d_idx_k_pool, (size_t)n_attn_layers * idx_pool_per_layer);

        alloc_bytes(d_mtp_k_cache, kv_per_layer);
        alloc_bytes(d_mtp_v_cache, kv_per_layer);
        alloc_bytes(d_mtp_idx_raw, idx_raw_per_layer);
        alloc_bytes(d_mtp_idx_pool, idx_pool_per_layer);
        if (mtp.present) {
            int K = 2048, V = hp.vocab_size;
            int v_packs = V >> 3;
            alloc(d_lmhead_col_q4,    (size_t)K * (size_t)v_packs);
            alloc(d_lmhead_col_sq,    8ULL * (size_t)K);
            alloc(d_lmhead_col_rms,   (size_t)K);
            alloc(d_lmhead_col_scale, (size_t)K);
            alloc(d_sel_cols,         192ULL);
            alloc(d_sel_xw,           192ULL);
            alloc(d_screen_ids,       488ULL);
            alloc(d_screen_logits,    488ULL);
            void* wo = output_w.ptr;
            { void* a[] = { &wo, &d_lmhead_col_sq, &K, &V };
              hip.check_hip(hip.hipModuleLaunchKernel(fn_lmhead_col_rms, 16, 8, 1, 256, 1, 1, 0, stream, a, nullptr), "lmhead col rms"); }
            { void* a[] = { &d_lmhead_col_sq, &d_lmhead_col_rms, &d_lmhead_col_scale, &K, &V };
              hip.check_hip(hip.hipModuleLaunchKernel(fn_lmhead_col_fin, 1, 1, 1, 256, 1, 1, 0, stream, a, nullptr), "lmhead col fin"); }
            { void* a[] = { &wo, &d_lmhead_col_scale, &d_lmhead_col_q4, &K, &V };
              hip.check_hip(hip.hipModuleLaunchKernel(fn_lmhead_build_col_q4, v_packs, 1, 1, 256, 1, 1, 0, stream, a, nullptr), "build col_q4 lmhead"); }
        }

        size_t gdn_state_bytes = (size_t)n_recr_layers * 32ULL * 128ULL * 128ULL * sizeof(float);
        size_t gdn_conv_bytes = (size_t)n_recr_layers * 3ULL * 8192ULL * sizeof(float);
        alloc_bytes(d_gdn_state, gdn_state_bytes);
        alloc_bytes(d_gdn_conv, gdn_conv_bytes);
        alloc_bytes(d_ple_conv_hist, 9ULL * 8192ULL * sizeof(float));

        alloc(d_all_pend_conv_out, (size_t)n_recr_layers * MAX_VERIFY_B * 8192ULL);
        alloc(d_all_pend_g,        (size_t)n_recr_layers * MAX_VERIFY_B * 32ULL);
        alloc(d_all_pend_beta,     (size_t)n_recr_layers * MAX_VERIFY_B * 32ULL);
        alloc(d_all_pend_qkv,      (size_t)n_recr_layers * MAX_VERIFY_B * 8192ULL);

        unsigned int coh = hipHostMallocMapped | hipHostMallocCoherent;
        auto alloc_coh = [&](auto*& hp_ptr, auto*& dp_ptr, size_t cnt) {
            hip.check_hip(hip.hipHostMalloc(reinterpret_cast<void**>(&hp_ptr), cnt * sizeof(*hp_ptr), coh), "alloc coh");
            hip.check_hip(hip.hipHostGetDevicePointer(reinterpret_cast<void**>(&dp_ptr), hp_ptr, 0), "dev coh");
        };
        hip.check_hip(hip.hipHostMalloc(reinterpret_cast<void**>(&h_bp_ring), 16 * sizeof(BatchParams), 0), "h_bp_ring");
        hip.check_hip(hip.hipHostMalloc(reinterpret_cast<void**>(&h_mp_ring), 16 * sizeof(MtpStepParams), 0), "h_mp_ring");
        h_bp = &h_bp_ring[0];
        h_mp = &h_mp_ring[0];
        alloc(d_bp, 1ULL);
        alloc(d_mp, 1ULL);
        alloc_coh(h_verify_toks, d_verify_toks, MAX_VERIFY_B);
        alloc_coh(h_mtp_tok, d_mtp_tok, 4);
        alloc_coh(h_chain_toks, d_chain_toks, 4 * MAX_VERIFY_B);
        alloc_coh(h_chain_stats, d_chain_stats, 2);
        alloc_coh(h_ple_emb, d_ple_emb, 64ULL * 2048);

        // h_pool: MAX_VERIFY_B trunk slots + 1 mtp slot + 1 zero slot + 2 tree-MTP fork save slots!
        alloc(d_h_pool, (size_t)(MAX_VERIFY_B + 4) * 8192ULL);
        hip.check_hip(hip.hipMemsetAsync(d_h_pool + (size_t)(MAX_VERIFY_B + 1) * 8192ULL, 0, 8192 * sizeof(float), stream), "zero h slot");
        d_res_hc = d_h_pool;
        d_mtp_res_hc = d_h_pool + (size_t)MAX_VERIFY_B * 8192ULL;

        alloc(d_xn, (size_t)MAX_VERIFY_B * 8192);
        alloc(d_hc_lo_inj, (size_t)MAX_VERIFY_B * 260);
        alloc(d_cur, (size_t)MAX_VERIFY_B * 2048);
        alloc(d_ple_key, (size_t)MAX_VERIFY_B * 8192);
        alloc(d_ple_key_n, (size_t)MAX_VERIFY_B * 8192);
        alloc(d_ple_qry_n, (size_t)MAX_VERIFY_B * 8192);
        alloc(d_ple_val, (size_t)MAX_VERIFY_B * 2048);
        alloc(d_ple_gated, (size_t)MAX_VERIFY_B * 8192);
        alloc(d_ple_normed, (size_t)MAX_VERIFY_B * 8192);
        alloc(d_qkvz, (size_t)MAX_VERIFY_B * 12288);
        alloc(d_ba, (size_t)MAX_VERIFY_B * 64);
        alloc(d_gdn_out, (size_t)MAX_VERIFY_B * 4096);
        alloc(d_gdn_normed, (size_t)MAX_VERIFY_B * 4096);
        alloc(d_q_full, (size_t)MAX_VERIFY_B * 8192);
        alloc(d_q, (size_t)MAX_VERIFY_B * 4096);
        alloc(d_q_gate, (size_t)MAX_VERIFY_B * 4096);
        alloc(d_k, (size_t)MAX_VERIFY_B * 512);
        alloc(d_v, (size_t)MAX_VERIFY_B * 512);
        alloc(d_attn_out, (size_t)MAX_VERIFY_B * 4096);
        alloc(d_attn_sp_m, (size_t)MAX_VERIFY_B * 16ULL * 16ULL);
        alloc(d_attn_sp_l, (size_t)MAX_VERIFY_B * 16ULL * 16ULL);
        alloc(d_attn_sp_o, (size_t)MAX_VERIFY_B * 16ULL * 16ULL * 256ULL);
        alloc(d_idx_q, (size_t)MAX_VERIFY_B * 512);
        alloc(d_idx_k, (size_t)MAX_VERIFY_B * 128);
        alloc(d_idx_scores, (size_t)MAX_VERIFY_B * score_stride);
        alloc(d_idx_top_pools, (size_t)MAX_VERIFY_B * 512);
        alloc(d_router_logits, (size_t)MAX_VERIFY_B * 256);
        alloc(d_sh_gate, (size_t)MAX_VERIFY_B);
        alloc(d_top_ids, (size_t)MAX_VERIFY_B * 8);
        alloc(d_top_weights, (size_t)MAX_VERIFY_B * 8);
        alloc(d_moe_mid, (size_t)MAX_VERIFY_B * 8 * 512);
        alloc(d_shexp_mid, (size_t)MAX_VERIFY_B * 512);
        alloc(d_logits, (size_t)MAX_VERIFY_B * hp.vocab_size);
        alloc(d_am_vals, (size_t)MAX_VERIFY_B * 128);
        alloc(d_am_ids, (size_t)MAX_VERIFY_B * 128);
        alloc(d_topk_cand_vals, (size_t)MAX_VERIFY_B * 256);
        alloc(d_topk_cand_ids,  (size_t)MAX_VERIFY_B * 256);
        alloc_coh(h_topk_vals, d_topk_vals, (size_t)MAX_VERIFY_B * 64);
        alloc_coh(h_topk_ids,  d_topk_ids,  (size_t)MAX_VERIFY_B * 64);
        alloc(d_mtp_eh_in, 4ULL * 4096);
        alloc(d_xq, (size_t)MAX_VERIFY_B * 256ULL);
        alloc(d_xq_moe, (size_t)MAX_VERIFY_B * 8ULL * 16ULL);
        alloc(d_moe_uniq, 1ULL);
        alloc(d_moe_slot_out, (size_t)MAX_VERIFY_B * 8ULL * 2048ULL);

        // Startup GPU FP16 conversion of all 40 layers' router + shexp gate (84 MB -> 42.1 MB, ~0.4 ms!)
        {
            alloc(d_router_f16, (size_t)hp.n_layer * 257ULL * 2048ULL);
            for (int il = 0; il < hp.n_layer; ++il) {
                void* wr = layers[il].ffn_gate_inp.ptr;
                void* wgi = layers[il].ffn_gate_inp_shexp.ptr;
                uint16_t* dst = d_router_f16 + (size_t)il * 257ULL * 2048ULL;
                int K = 2048, M = 256;
                void* a[] = { &wr, &wgi, &dst, &K, &M };
                hip.check_hip(hip.hipModuleLaunchKernel(fn_convert_router_f16, M + 1, 1, 1, 256, 1, 1, 0, stream, a, nullptr), "conv router f16");
            }
        }

        reset_state();
        capture_all_graphs();

        auto t1 = std::chrono::steady_clock::now();
        printf("[halo-mtp] Ready in %.0f ms | %s | MTP-1207=%s | max_ctx=%d\n",
               std::chrono::duration<double, std::milli>(t1 - t0).count(),
               zero_copy_weights ? "zero-copy UMA" : "hipMalloc VRAM",
               mtp.present ? "ON" : "OFF", max_ctx);
    }

    void reset_state() {
        size_t gdn_state_bytes = (size_t)n_recr_layers * 32ULL * 128ULL * 128ULL * sizeof(float);
        size_t gdn_conv_bytes = (size_t)n_recr_layers * 3ULL * 8192ULL * sizeof(float);
        hip.check_hip(hip.hipMemsetAsync(d_gdn_state, 0, gdn_state_bytes, stream), "zero gdn_state");
        hip.check_hip(hip.hipMemsetAsync(d_gdn_conv, 0, gdn_conv_bytes, stream), "zero gdn_conv");
        hip.check_hip(hip.hipMemsetAsync(d_ple_conv_hist, 0, 9ULL * 8192ULL * sizeof(float), stream), "zero ple_conv");
        hip.check_hip(hip.hipStreamSynchronize(stream), "reset sync");
        token_history.clear();
        kv_tokens.clear();
    }

    void init_prefix_cache(int n_slots = 16) {
        if (!snapshots.empty() || n_slots <= 0) return;
        size_t gdn_state_bytes = (size_t)n_recr_layers * 32ULL * 128ULL * 128ULL * sizeof(float);
        size_t gdn_conv_bytes  = (size_t)n_recr_layers * 3ULL * 8192ULL * sizeof(float);
        size_t ple_conv_bytes  = 9ULL * 8192ULL * sizeof(float);
        snapshots.resize(n_slots);
        for (auto& s : snapshots) {
            hip.check_hip(hip.hipMalloc(&s.d_gdn_state, gdn_state_bytes), "snap gdn_state");
            hip.check_hip(hip.hipMalloc(&s.d_gdn_conv,  gdn_conv_bytes),  "snap gdn_conv");
            hip.check_hip(hip.hipMalloc(&s.d_ple_conv,  ple_conv_bytes),  "snap ple_conv");
            hip.check_hip(hip.hipMalloc(reinterpret_cast<void**>(&s.d_last_h), 8192 * sizeof(float)), "snap last_h");
        }
    }

    void invalidate_diverged_snapshots(int write_pos) {
        if (kv_tokens.size() > (size_t)write_pos) kv_tokens.resize((size_t)write_pos);
        for (auto& s : snapshots) {
            if (s.tokens.size() > (size_t)write_pos) s.tokens.clear();
        }
    }

    static uint64_t hash_tokens_fnv1a(const int32_t* toks, size_t n) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < n; ++i) {
            uint32_t v = (uint32_t)toks[i];
            for (int b = 0; b < 4; ++b) {
                h ^= (v >> (b * 8)) & 0xFFu;
                h *= 1099511628211ULL;
            }
        }
        return h;
    }

    void init_disk_cache(const std::string& dir, size_t max_bytes = 16ULL << 30, int min_tokens = 256) {
        disk_cache_dir = dir;
        disk_cache_max_bytes = max_bytes;
        disk_cache_min_tokens = std::max(1, min_tokens);
        disk_ckpts.clear();
        if (dir.empty()) return;
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) {
            fprintf(stderr, "[halo-cache] WARNING: cannot create cache dir '%s': %s\n", dir.c_str(), ec.message().c_str());
            disk_cache_dir.clear();
            return;
        }
        uint64_t total_b = 0;
        for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
            if (!de.is_regular_file()) continue;
            if (de.path().extension() != ".hckp") continue;
            std::ifstream f(de.path(), std::ios::binary);
            if (!f) continue;
            DiskCkptHeader hdr{};
            if (!f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) continue;
            if (std::memcmp(hdr.magic, "HALOCKP1", 8) != 0 || hdr.version != 2) continue;
            if ((int)hdr.n_recr_layers != n_recr_layers || (int)hdr.n_attn_layers != n_attn_layers) continue;
            if ((hdr.has_mtp != 0) != mtp.present) continue;
            if ((hdr.kv_q8 != 0) != kv_q8) continue;
            if (hdr.n_tokens == 0 || (int)hdr.n_tokens > max_ctx) continue;
            DiskCkptEntry e;
            e.path = de.path().string();
            e.tokens.resize(hdr.n_tokens);
            if (!f.read(reinterpret_cast<char*>(e.tokens.data()), (std::streamsize)hdr.n_tokens * 4)) continue;
            if (hash_tokens_fnv1a(e.tokens.data(), e.tokens.size()) != hdr.token_hash) continue;
            e.next_tok = hdr.next_tok;
            e.has_topk = (hdr.has_topk != 0);
            std::memcpy(e.topk_vals, hdr.topk_vals, sizeof(e.topk_vals));
            std::memcpy(e.topk_ids,  hdr.topk_ids,  sizeof(e.topk_ids));
            e.token_hash = hdr.token_hash;
            e.file_bytes = (uint64_t)std::filesystem::file_size(de.path(), ec);
            e.lru_tick = ++snap_tick;
            total_b += e.file_bytes;
            disk_ckpts.push_back(std::move(e));
        }
        start_disk_writer();
        fprintf(stderr, "[halo-cache] NVMe cache dir '%s': indexed %zu checkpoints (%.1f MiB, limit %.1f GiB, min %d toks, async writer ON)\n",
                dir.c_str(), disk_ckpts.size(), (double)total_b / (1024.0 * 1024.0),
                (double)disk_cache_max_bytes / (1024.0 * 1024.0 * 1024.0), disk_cache_min_tokens);
    }

    void save_disk_snapshot(const StateSnapshot& snap) {
        if (disk_cache_dir.empty()) return;
        size_t n_tok = snap.tokens.size();
        if ((int)n_tok < disk_cache_min_tokens || (int)n_tok > max_ctx) return;
        if (kv_tokens.size() < n_tok || !std::equal(snap.tokens.begin(), snap.tokens.end(), kv_tokens.begin())) return;
        uint64_t th = hash_tokens_fnv1a(snap.tokens.data(), n_tok);
        {
            std::lock_guard<std::mutex> lk(disk_mtx);
            for (auto& e : disk_ckpts) {
                if (e.token_hash == th && e.tokens.size() == n_tok && e.tokens == snap.tokens) {
                    e.lru_tick = ++snap_tick;
                    return; // already persisted on NVMe!
                }
            }
            for (const auto& q : disk_queue) {
                if (q.hdr.token_hash == th && q.tokens.size() == n_tok && q.tokens == snap.tokens) return;
            }
            if (disk_queue.size() >= 4) return; // avoid RAM buildup if NVMe is busy
        }

        char fname[96];
        snprintf(fname, sizeof(fname), "ckpt_%016llx_%zu_%s.hckp", (unsigned long long)th, n_tok, kv_q8 ? "q8" : "f16");
        std::string final_path = (std::filesystem::path(disk_cache_dir) / fname).string();

        PendingDiskWrite job;
        job.final_path = final_path;
        job.tmp_path = final_path + ".tmp";
        std::memcpy(job.hdr.magic, "HALOCKP1", 8);
        job.hdr.version = 2;
        job.hdr.n_tokens = (uint32_t)n_tok;
        job.hdr.next_tok = snap.next_tok;
        job.hdr.has_topk = snap.has_topk ? 1u : 0u;
        job.hdr.n_recr_layers = (uint32_t)n_recr_layers;
        job.hdr.n_attn_layers = (uint32_t)n_attn_layers;
        job.hdr.has_mtp = mtp.present ? 1u : 0u;
        job.hdr.kv_q8 = kv_q8 ? 1u : 0u;
        job.hdr.token_hash = th;
        std::memcpy(job.hdr.topk_vals, snap.topk_vals, sizeof(job.hdr.topk_vals));
        std::memcpy(job.hdr.topk_ids,  snap.topk_ids,  sizeof(job.hdr.topk_ids));
        job.tokens = snap.tokens;

        size_t gdn_state_bytes = (size_t)n_recr_layers * 32ULL * 128ULL * 128ULL * sizeof(float);
        size_t gdn_conv_bytes  = (size_t)n_recr_layers * 3ULL * 8192ULL * sizeof(float);
        size_t ple_conv_bytes  = 9ULL * 8192ULL * sizeof(float);
        size_t last_h_bytes    = 8192ULL * sizeof(float);
        size_t kv_per_layer       = (size_t)max_ctx * kv_tok_bytes();
        size_t idx_raw_per_layer  = (size_t)max_ctx * 128ULL * sizeof(uint16_t);
        size_t idx_pool_per_layer = (size_t)(max_ctx / 4 + 1) * 128ULL * sizeof(uint16_t);
        size_t kv_slice   = n_tok * kv_tok_bytes();
        size_t raw_slice  = n_tok * 128ULL * sizeof(uint16_t);
        size_t pool_slice = (n_tok / 4 + 1) * 128ULL * sizeof(uint16_t);
        size_t per_attn   = 2ULL * kv_slice + raw_slice + pool_slice;
        size_t total_payload = gdn_state_bytes + gdn_conv_bytes + ple_conv_bytes + last_h_bytes
                             + (size_t)n_attn_layers * per_attn + (mtp.present ? per_attn : 0ULL);

        job.payload.resize(total_payload);
        uint8_t* dst = job.payload.data();
        auto stage_dev = [&](const void* dptr, size_t nbytes) {
            if (nbytes == 0) return;
            hip.check_hip(hip.hipMemcpy(dst, dptr, nbytes, hipMemcpyDeviceToHost), "ckpt stage d2h");
            dst += nbytes;
        };
        stage_dev(snap.d_gdn_state, gdn_state_bytes);
        stage_dev(snap.d_gdn_conv,  gdn_conv_bytes);
        stage_dev(snap.d_ple_conv,  ple_conv_bytes);
        stage_dev(snap.d_last_h,    last_h_bytes);
        for (int a = 0; a < n_attn_layers; ++a) {
            stage_dev(static_cast<const uint8_t*>(d_k_cache)    + (size_t)a * kv_per_layer,       kv_slice);
            stage_dev(static_cast<const uint8_t*>(d_v_cache)    + (size_t)a * kv_per_layer,       kv_slice);
            stage_dev(static_cast<const uint8_t*>(d_idx_k_raw)  + (size_t)a * idx_raw_per_layer,  raw_slice);
            stage_dev(static_cast<const uint8_t*>(d_idx_k_pool) + (size_t)a * idx_pool_per_layer, pool_slice);
        }
        if (mtp.present) {
            stage_dev(d_mtp_k_cache,  kv_slice);
            stage_dev(d_mtp_v_cache,  kv_slice);
            stage_dev(d_mtp_idx_raw,  raw_slice);
            stage_dev(d_mtp_idx_pool, pool_slice);
        }

        start_disk_writer();
        {
            std::lock_guard<std::mutex> lk(disk_mtx);
            disk_queue.push_back(std::move(job));
        }
        disk_cv.notify_one();
    }

    bool restore_disk_snapshot(DiskCkptEntry& entry, int& out_pos, int32_t& out_next_tok,
                               bool* out_has_topk, float* out_topk_vals, int32_t* out_topk_ids) {
        auto t0 = std::chrono::steady_clock::now();
        std::ifstream f(entry.path, std::ios::binary);
        if (!f) return false;
        DiskCkptHeader hdr{};
        if (!f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
        size_t n_tok = hdr.n_tokens;
        if (n_tok != entry.tokens.size() || (int)n_tok > max_ctx) return false;
        f.seekg((std::streamoff)(sizeof(hdr) + n_tok * sizeof(int32_t)), std::ios::beg);

        std::vector<uint8_t> buf;
        auto read_dev = [&](void* dptr, size_t nbytes) -> bool {
            if (nbytes == 0) return true;
            if (buf.size() < nbytes) buf.resize(nbytes);
            if (!f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)nbytes)) return false;
            hip.check_hip(hip.hipMemcpy(dptr, buf.data(), nbytes, hipMemcpyHostToDevice), "ckpt h2d");
            return true;
        };

        size_t gdn_state_bytes = (size_t)n_recr_layers * 32ULL * 128ULL * 128ULL * sizeof(float);
        size_t gdn_conv_bytes  = (size_t)n_recr_layers * 3ULL * 8192ULL * sizeof(float);
        size_t ple_conv_bytes  = 9ULL * 8192ULL * sizeof(float);
        bool ok = read_dev(d_gdn_state, gdn_state_bytes)
               && read_dev(d_gdn_conv,  gdn_conv_bytes)
               && read_dev(d_ple_conv_hist, ple_conv_bytes)
               && read_dev(d_h_pool + (size_t)MAX_VERIFY_B * 8192ULL, 8192ULL * sizeof(float));

        size_t kv_per_layer       = (size_t)max_ctx * kv_tok_bytes();
        size_t idx_raw_per_layer  = (size_t)max_ctx * 128ULL * sizeof(uint16_t);
        size_t idx_pool_per_layer = (size_t)(max_ctx / 4 + 1) * 128ULL * sizeof(uint16_t);
        size_t kv_slice   = n_tok * kv_tok_bytes();
        size_t raw_slice  = n_tok * 128ULL * sizeof(uint16_t);
        size_t pool_slice = (n_tok / 4 + 1) * 128ULL * sizeof(uint16_t);

        for (int a = 0; ok && a < n_attn_layers; ++a) {
            ok = read_dev(static_cast<uint8_t*>(d_k_cache)    + (size_t)a * kv_per_layer,       kv_slice)
              && read_dev(static_cast<uint8_t*>(d_v_cache)    + (size_t)a * kv_per_layer,       kv_slice)
              && read_dev(static_cast<uint8_t*>(d_idx_k_raw)  + (size_t)a * idx_raw_per_layer,  raw_slice)
              && read_dev(static_cast<uint8_t*>(d_idx_k_pool) + (size_t)a * idx_pool_per_layer, pool_slice);
        }
        if (ok && mtp.present) {
            ok = read_dev(d_mtp_k_cache,  kv_slice)
              && read_dev(d_mtp_v_cache,  kv_slice)
              && read_dev(d_mtp_idx_raw,  raw_slice)
              && read_dev(d_mtp_idx_pool, pool_slice);
        }
        if (!ok) return false;

        // Invalidate stale in-RAM snapshots whose KV was overwritten, then promote restored state to RAM!
        for (auto& s : snapshots) s.tokens.clear();
        token_history = entry.tokens;
        kv_tokens = entry.tokens;
        entry.lru_tick = ++snap_tick;
        disk_cache_hits++;

        if (!snapshots.empty()) {
            StateSnapshot& dst = snapshots[0];
            hip.check_hip(hip.hipMemcpyAsync(dst.d_gdn_state, d_gdn_state, gdn_state_bytes, hipMemcpyDeviceToDevice, stream), "prom gdn");
            hip.check_hip(hip.hipMemcpyAsync(dst.d_gdn_conv,  d_gdn_conv,  gdn_conv_bytes,  hipMemcpyDeviceToDevice, stream), "prom conv");
            hip.check_hip(hip.hipMemcpyAsync(dst.d_ple_conv,  d_ple_conv_hist, ple_conv_bytes, hipMemcpyDeviceToDevice, stream), "prom ple");
            hip.check_hip(hip.hipMemcpyAsync(dst.d_last_h, d_h_pool + (size_t)MAX_VERIFY_B * 8192ULL, 8192 * sizeof(float), hipMemcpyDeviceToDevice, stream), "prom h");
            hip.check_hip(hip.hipStreamSynchronize(stream), "prom sync");
            dst.tokens = entry.tokens;
            dst.next_tok = entry.next_tok;
            dst.has_topk = entry.has_topk;
            std::memcpy(dst.topk_vals, entry.topk_vals, sizeof(dst.topk_vals));
            std::memcpy(dst.topk_ids,  entry.topk_ids,  sizeof(dst.topk_ids));
            dst.lru_tick = ++snap_tick;
        }

        out_pos = (int)n_tok;
        out_next_tok = entry.next_tok;
        if (out_has_topk) *out_has_topk = entry.has_topk;
        if (entry.has_topk && out_topk_vals && out_topk_ids) {
            std::memcpy(out_topk_vals, entry.topk_vals, 64 * sizeof(float));
            std::memcpy(out_topk_ids,  entry.topk_ids,  64 * sizeof(int32_t));
        }
        last_disk_restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[halo-cache] Restored %zu toks from NVMe (%.1f MiB) in %.1f ms!\n",
                n_tok, (double)entry.file_bytes / (1024.0 * 1024.0), last_disk_restore_ms);
        return true;
    }

    void persist_snapshot_for_tokens(const std::vector<int32_t>& toks) {
        if (disk_cache_dir.empty() || (int)toks.size() < disk_cache_min_tokens) return;
        for (const auto& s : snapshots) {
            if (s.tokens.size() == toks.size() && s.tokens == toks) {
                save_disk_snapshot(s);
                return;
            }
        }
    }

    void save_snapshot(int h_slot, int32_t next_tok, bool save_topk = false, int topk_slot = 0, bool persist_disk = false) {
        if (snapshots.empty() || token_history.empty()) return;
        // Replace existing snapshot of identical length/tokens or pick LRU slot
        StateSnapshot* dst = nullptr;
        for (auto& s : snapshots) {
            if (s.tokens == token_history) { dst = &s; break; }
        }
        if (!dst) {
            for (auto& s : snapshots) {
                if (s.tokens.empty()) { dst = &s; break; }
            }
        }
        if (!dst) {
            dst = &snapshots[0];
            for (auto& s : snapshots) if (s.lru_tick < dst->lru_tick) dst = &s;
        }
        size_t gdn_state_bytes = (size_t)n_recr_layers * 32ULL * 128ULL * 128ULL * sizeof(float);
        size_t gdn_conv_bytes  = (size_t)n_recr_layers * 3ULL * 8192ULL * sizeof(float);
        size_t ple_conv_bytes  = 9ULL * 8192ULL * sizeof(float);
        hip.check_hip(hip.hipMemcpyAsync(dst->d_gdn_state, d_gdn_state, gdn_state_bytes, hipMemcpyDeviceToDevice, stream), "save gdn");
        hip.check_hip(hip.hipMemcpyAsync(dst->d_gdn_conv,  d_gdn_conv,  gdn_conv_bytes,  hipMemcpyDeviceToDevice, stream), "save conv");
        hip.check_hip(hip.hipMemcpyAsync(dst->d_ple_conv,  d_ple_conv_hist, ple_conv_bytes, hipMemcpyDeviceToDevice, stream), "save ple");
        hip.check_hip(hip.hipMemcpyAsync(dst->d_last_h, d_h_pool + (size_t)h_slot * 8192ULL, 8192 * sizeof(float), hipMemcpyDeviceToDevice, stream), "save h");
        hip.check_hip(hip.hipStreamSynchronize(stream), "save snap sync");
        dst->tokens = token_history;
        dst->next_tok = next_tok;
        dst->has_topk = save_topk;
        if (save_topk) {
            std::memcpy(dst->topk_vals, h_topk_vals + topk_slot * 64, 64 * sizeof(float));
            std::memcpy(dst->topk_ids,  h_topk_ids  + topk_slot * 64, 64 * sizeof(int32_t));
        }
        dst->lru_tick = ++snap_tick;
        if (persist_disk) save_disk_snapshot(*dst);
    }

    // Restores the longest valid snapshot (RAM first, then persistent NVMe if longer!)
    // Leaves exact h[out_pos - 1] in d_h_pool[MAX_VERIFY_B] so prefill/MTP can immediately continue!
    bool try_restore_prefix(const std::vector<int32_t>& prompt, int& out_pos, int32_t& out_next_tok,
                            bool allow_full_match = true, bool* out_has_topk = nullptr,
                            float* out_topk_vals = nullptr, int32_t* out_topk_ids = nullptr) {
        const StateSnapshot* best = nullptr;
        for (const auto& s : snapshots) {
            size_t sl = s.tokens.size();
            if (sl == 0 || sl > prompt.size()) continue;
            if (!allow_full_match && sl == prompt.size()) continue;
            if (sl > kv_tokens.size()) continue;
            // Verify snapshot matches both prompt AND current live KV cache
            if (!std::equal(s.tokens.begin(), s.tokens.end(), prompt.begin())) continue;
            if (!std::equal(s.tokens.begin(), s.tokens.end(), kv_tokens.begin())) continue;
            if (!best || sl > best->tokens.size()) best = &s;
        }
        DiskCkptEntry best_disk_copy;
        bool has_best_disk = false;
        {
            std::lock_guard<std::mutex> lk(disk_mtx);
            DiskCkptEntry* best_disk = nullptr;
            for (auto& d : disk_ckpts) {
                size_t dl = d.tokens.size();
                if (dl == 0 || dl > prompt.size() || (int)dl > max_ctx) continue;
                if (!allow_full_match && dl == prompt.size()) continue;
                if (!std::equal(d.tokens.begin(), d.tokens.end(), prompt.begin())) continue;
                if (!best_disk || dl > best_disk->tokens.size()) best_disk = &d;
            }
            if (best_disk && (!best || best_disk->tokens.size() > best->tokens.size())) {
                best_disk->lru_tick = ++snap_tick;
                best_disk_copy = *best_disk;
                has_best_disk = true;
            }
        }
        if (has_best_disk) {
            if (restore_disk_snapshot(best_disk_copy, out_pos, out_next_tok, out_has_topk, out_topk_vals, out_topk_ids)) {
                return true;
            }
        }
        if (!best) return false;
        size_t gdn_state_bytes = (size_t)n_recr_layers * 32ULL * 128ULL * 128ULL * sizeof(float);
        size_t gdn_conv_bytes  = (size_t)n_recr_layers * 3ULL * 8192ULL * sizeof(float);
        size_t ple_conv_bytes  = 9ULL * 8192ULL * sizeof(float);
        hip.check_hip(hip.hipMemcpyAsync(d_gdn_state, best->d_gdn_state, gdn_state_bytes, hipMemcpyDeviceToDevice, stream), "rest gdn");
        hip.check_hip(hip.hipMemcpyAsync(d_gdn_conv,  best->d_gdn_conv,  gdn_conv_bytes,  hipMemcpyDeviceToDevice, stream), "rest conv");
        hip.check_hip(hip.hipMemcpyAsync(d_ple_conv_hist, best->d_ple_conv, ple_conv_bytes, hipMemcpyDeviceToDevice, stream), "rest ple");
        hip.check_hip(hip.hipMemcpyAsync(d_h_pool + (size_t)MAX_VERIFY_B * 8192ULL, best->d_last_h, 8192 * sizeof(float), hipMemcpyDeviceToDevice, stream), "rest h");
        hip.check_hip(hip.hipStreamSynchronize(stream), "restore snap sync");
        token_history = best->tokens;
        out_pos = (int)best->tokens.size();
        out_next_tok = best->next_tok;
        if (out_has_topk) *out_has_topk = best->has_topk;
        if (best->has_topk && out_topk_vals && out_topk_ids) {
            std::memcpy(out_topk_vals, best->topk_vals, 64 * sizeof(float));
            std::memcpy(out_topk_ids,  best->topk_ids,  64 * sizeof(int32_t));
        }
        return true;
    }

    void extract_topk64() {
        int V = hp.vocab_size;
        void* a1[] = { &d_logits, &d_bp, &d_topk_cand_vals, &d_topk_cand_ids, &V };
        hip.check_hip(hip.hipModuleLaunchKernel(fn_topk64_s1, 64, MAX_VERIFY_B, 1, 256, 1, 1, 0, stream, a1, nullptr), "topk64 s1");
        void* a2[] = { &d_topk_cand_vals, &d_topk_cand_ids, &d_bp, &d_topk_vals, &d_topk_ids };
        hip.check_hip(hip.hipModuleLaunchKernel(fn_topk64_s2, MAX_VERIFY_B, 1, 1, 256, 1, 1, 0, stream, a2, nullptr), "topk64 s2");
        hip.check_hip(hip.hipStreamSynchronize(stream), "topk64 sync");
    }

    void zero_kv_cache(int n_pos) {
        if (n_pos <= 0) return;
        int np = std::min(n_pos, max_ctx);
        size_t kv_per_layer = (size_t)max_ctx * kv_tok_bytes();
        size_t idx_raw_per_layer = (size_t)max_ctx * 128ULL * sizeof(uint16_t);
        size_t idx_pool_per_layer = (size_t)(max_ctx / 4 + 1) * 128ULL * sizeof(uint16_t);
        size_t kv_clear = (size_t)np * kv_tok_bytes();
        size_t raw_clear = (size_t)np * 128ULL * sizeof(uint16_t);
        size_t pool_clear = (size_t)(np / 4 + 1) * 128ULL * sizeof(uint16_t);
        for (int a = 0; a < n_attn_layers; ++a) {
            hip.check_hip(hip.hipMemsetAsync(static_cast<uint8_t*>(d_k_cache) + (size_t)a * kv_per_layer, 0, kv_clear, stream), "zero k");
            hip.check_hip(hip.hipMemsetAsync(static_cast<uint8_t*>(d_v_cache) + (size_t)a * kv_per_layer, 0, kv_clear, stream), "zero v");
            hip.check_hip(hip.hipMemsetAsync(static_cast<uint8_t*>(d_idx_k_raw) + (size_t)a * idx_raw_per_layer, 0, raw_clear, stream), "zero raw");
            hip.check_hip(hip.hipMemsetAsync(static_cast<uint8_t*>(d_idx_k_pool) + (size_t)a * idx_pool_per_layer, 0, pool_clear, stream), "zero pool");
        }
        hip.check_hip(hip.hipMemsetAsync(d_mtp_k_cache, 0, kv_clear, stream), "zero mtp k");
        hip.check_hip(hip.hipMemsetAsync(d_mtp_v_cache, 0, kv_clear, stream), "zero mtp v");
        hip.check_hip(hip.hipMemsetAsync(d_mtp_idx_raw, 0, raw_clear, stream), "zero mtp raw");
        hip.check_hip(hip.hipMemsetAsync(d_mtp_idx_pool, 0, pool_clear, stream), "zero mtp pool");
        hip.check_hip(hip.hipStreamSynchronize(stream), "zero kv sync");
    }

    void enqueue_q8_1_b(float* x, Q8_1_Blk* dst, int K, int x_stride, int rows_per_tok = 1, int max_b = MAX_VERIFY_B) {
        int gx = (K >> 5) / 8;
        void* a[] = { &x, &d_bp, &dst, &K, &x_stride, &rows_per_tok };
        hip.hipModuleLaunchKernel(fn_q8_1_b, gx, max_b * rows_per_tok, 1, 256, 1, 1, 0, stream, a, nullptr);
    }

    void enqueue_q8_1_n(float* x, Q8_1_Blk* dst, int K, int x_stride, int n_rows = 1) {
        int gx = (K >> 5) / 8;
        void* a[] = { &x, &dst, &K, &x_stride, &n_rows };
        hip.hipModuleLaunchKernel(fn_q8_1_n, gx, n_rows, 1, 256, 1, 1, 0, stream, a, nullptr);
    }

    // ─── Batched Trunk Enqueue ──────────────────────────────────────────────
    void enqueue_hc_mix_b(const DeviceTensor& w_norm, const DeviceTensor& w_down, const DeviceTensor& w_up, int down_rows, int max_b = MAX_VERIFY_B) {
        int dim = 2048, hc = 4, n_lo = 256, K = 8192;
        float eps = hp.rms_eps, sc = 0.25f;
        void* wn = w_norm.ptr; void* wd = w_down.ptr; void* wu = w_up.ptr;
        { void* a[] = { &d_res_hc, &wn, &d_bp, &d_xn, &d_xq, &dim, &hc, &eps }; hip.hipModuleLaunchKernel(fn_rms_q8_b, 4, max_b, 1, 256, 1, 1, 0, stream, a, nullptr); }
        { void* a[] = { &wd, &d_xq, &d_bp, &d_hc_lo_inj, &K, &down_rows, &n_lo, &sc }; hip.hipModuleLaunchKernel(fn_hc_down_b, down_rows, 1, 1, 128, 1, 1, 0, stream, a, nullptr); }
        { void* a[] = { &wu, &d_hc_lo_inj, &d_xn, &d_bp, &d_cur, &dim, &n_lo }; hip.hipModuleLaunchKernel(fn_hc_up_b, dim / 8, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
        enqueue_q8_1_b(d_cur, d_xq, 2048, 2048, 1, max_b);
    }

    void enqueue_verify_pass(bool with_lm_head = true) {
        const int max_b = with_lm_head ? (MAX_MTP_DRAFTS + 1) : MAX_VERIFY_B;
        {
            void* te = tok_embd.ptr; int d = 2048, hc = 4;
            void* a[] = { &te, &d_bp, &d_res_hc, &d, &hc };
            hip.hipModuleLaunchKernel(fn_embed_b, d / 256, max_b, 1, 256, 1, 1, 0, stream, a, nullptr);
        }

        for (int il = 0; il < hp.n_layer; ++il) {
            const auto& L = layers[il];

            if (L.is_ple && engram.table_base) {
                int K = 2048, Mk = 8192, Mv = 2048, d = 2048, hc = 4, hd = 8192; float eps = hp.rms_eps;
                void* wk = L.ple_key.ptr; void* wv = L.ple_value.ptr;
                void* wnk = L.ple_norm_key.ptr; void* wnq = L.ple_norm_query.ptr; void* wnc = L.ple_norm_conv.ptr; void* cw = L.ple_conv1d.ptr;
                { void* a[] = { &wk, &d_ple_emb, &d_bp, &d_ple_key, &K, &Mk }; hip.hipModuleLaunchKernel(fn_ple_bf16_b, Mk / 8, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &wv, &d_ple_emb, &d_bp, &d_ple_val, &K, &Mv }; hip.hipModuleLaunchKernel(fn_ple_bf16_b, Mv / 8, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_ple_key, &wnk, &d_bp, &d_ple_key_n, &d, &hc, &eps }; hip.hipModuleLaunchKernel(fn_rms_b, 4, max_b, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_res_hc, &wnq, &d_bp, &d_ple_qry_n, &d, &hc, &eps }; hip.hipModuleLaunchKernel(fn_rms_b, 4, max_b, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_ple_key_n, &d_ple_qry_n, &d_ple_val, &d_bp, &d_ple_gated, &d, &hc }; hip.hipModuleLaunchKernel(fn_ple_gv_b, 4, max_b, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_ple_gated, &wnc, &d_bp, &d_ple_normed, &d, &hc, &eps }; hip.hipModuleLaunchKernel(fn_rms_b, 4, max_b, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_res_hc, &d_ple_gated, &d_ple_normed, &d_ple_conv_hist, &cw, &d_bp, &hd }; hip.hipModuleLaunchKernel(fn_ple_conv_ver_b, 32, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
            }

            enqueue_hc_mix_b(L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, 260, max_b);

            if (L.is_recr) {
                int ri = layer_to_recr_idx[il];
                {
                    void* wq = L.attn_qkv_gate.ptr; void* wb = L.ssm_beta_alpha.ptr;
                    int K = 2048, Mq = 12288, Mb = 64;
                    void* a[] = { &wq, &wb, &d_xq, &d_bp, &d_qkvz, &d_ba, &K, &Mq, &Mb };
                    hip.hipModuleLaunchKernel(fn_gdn_qkvz_ba_b, (Mq + Mb + 15) / 16, 1, 1, 256, 1, 1, 0, stream, a, nullptr);
                }
                float* l_conv_st = static_cast<float*>(d_gdn_conv) + (size_t)ri * 3ULL * 8192ULL;
                float* l_state   = static_cast<float*>(d_gdn_state) + (size_t)ri * 32ULL * 128ULL * 128ULL;
                float* p_conv    = d_all_pend_conv_out + (size_t)ri * MAX_VERIFY_B * 8192ULL;
                float* p_g       = d_all_pend_g        + (size_t)ri * MAX_VERIFY_B * 32ULL;
                float* p_b       = d_all_pend_beta     + (size_t)ri * MAX_VERIFY_B * 32ULL;
                float* p_qkv     = d_all_pend_qkv      + (size_t)ri * MAX_VERIFY_B * 8192ULL;
                {
                    void* cw = L.ssm_conv1d.ptr; void* dtb = L.ssm_dt_bias.ptr; void* sa = L.ssm_a.ptr; float eps = hp.rms_eps;
                    void* a[] = { &d_qkvz, &l_conv_st, &cw, &d_ba, &dtb, &sa, &d_bp, &p_conv, &p_b, &p_g, &p_qkv, &eps };
                    hip.hipModuleLaunchKernel(fn_gdn_conv_ver_b, 64, 1, 1, 32, 1, 1, 0, stream, a, nullptr);
                }
                {
                    void* a[] = { &p_conv, &p_g, &p_b, &l_state, &d_bp, &d_gdn_out };
                    hip.hipModuleLaunchKernel(fn_gdn_step_ver_b, 32, 32, 1, 128, 1, 1, 0, stream, a, nullptr);
                }
                {
                    void* sn = L.ssm_norm.ptr; float eps = hp.rms_eps;
                    void* a[] = { &d_gdn_out, &sn, &d_qkvz, &d_bp, &d_xq, &eps };
                    hip.hipModuleLaunchKernel(fn_gdn_norm_b, 32, max_b, 1, 32, 1, 1, 0, stream, a, nullptr);
                }
                {
                    void* wo = L.ssm_out.ptr; int K = 4096, dm = 2048;
                    void* a[] = { &wo, &d_xq, &d_hc_lo_inj, &d_bp, &d_res_hc, &K, &dm };
                    hip.hipModuleLaunchKernel(fn_q8_hc_comb_b, dm / 16, 1, 1, 256, 1, 1, 0, stream, a, nullptr);
                }
            } else {
                int ai = layer_to_attn_idx[il];
                uint16_t* kc = static_cast<uint16_t*>(d_k_cache) + (size_t)ai * (size_t)max_ctx * kv_tok_u16();
                uint16_t* vc = static_cast<uint16_t*>(d_v_cache) + (size_t)ai * (size_t)max_ctx * kv_tok_u16();
                uint16_t* ir = static_cast<uint16_t*>(d_idx_k_raw) + (size_t)ai * max_ctx * 128ULL;
                uint16_t* ip = static_cast<uint16_t*>(d_idx_k_pool) + (size_t)ai * (max_ctx / 4 + 1) * 128ULL;

                { void* wk = L.idx_k_proj.ptr; int K = 2048, M = 128, c = 0; void* a[] = { &wk, &d_cur, &d_bp, &d_idx_k, &K, &M, &c }; hip.hipModuleLaunchKernel(fn_bf16_cond_b, M / 4, 1, 1, 128, 1, 1, 0, stream, a, nullptr); }
                { void* ikn = L.idx_k_norm.ptr; float rb = hp.rope_freq_base, eps = hp.rms_eps; void* a[] = { &d_idx_k, &ikn, &d_bp, &ir, &ip, &rb, &eps }; hip.hipModuleLaunchKernel(fn_idx_k_pool_b, 1, 1, 1, 32, 1, 1, 0, stream, a, nullptr); }
                { void* wq = L.idx_q_proj.ptr; int K = 2048, M = 512, c = 1; void* a[] = { &wq, &d_cur, &d_bp, &d_idx_q, &K, &M, &c }; hip.hipModuleLaunchKernel(fn_bf16_cond_b, M / 4, 1, 1, 128, 1, 1, 0, stream, a, nullptr); }
                { void* iqn = L.idx_q_norm.ptr; float rb = hp.rope_freq_base, eps = hp.rms_eps; void* a[] = { &d_idx_q, &iqn, &d_bp, &rb, &eps }; hip.hipModuleLaunchKernel(fn_idx_q_nr_b, 4, max_b, 1, 32, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_idx_q, &ip, &d_bp, &d_idx_scores, &score_stride }; hip.hipModuleLaunchKernel(fn_idx_score_b, 256, max_b, 1, 128, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_idx_scores, &d_bp, &d_idx_top_pools, &score_stride }; hip.hipModuleLaunchKernel(fn_idx_top512_b, max_b, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
                {
                    void* wq = L.attn_q.ptr; void* wk = L.attn_k.ptr; void* wv = L.attn_v.ptr;
                    int K = 2048, Mq = 8192, Mk = 512, Mv = 512;
                    void* a[] = { &wq, &wk, &wv, &d_xq, &d_bp, &d_q_full, &d_k, &d_v, &K, &Mq, &Mk, &Mv };
                    hip.hipModuleLaunchKernel(fn_attn_qkv_b, (Mq + Mk + Mv) / 16, 1, 1, 256, 1, 1, 0, stream, a, nullptr);
                }
                { void* qn = L.attn_q_norm.ptr; int nh = 16; float rb = hp.rope_freq_base, eps = hp.rms_eps; void* a[] = { &d_q_full, &qn, &d_bp, &d_q, &d_q_gate, &nh, &rb, &eps }; hip.hipModuleLaunchKernel(fn_attn_q_nr_b, 16, max_b, 1, 32, 1, 1, 0, stream, a, nullptr); }
                { void* kn = L.attn_k_norm.ptr; int nhkv = 2; float rb = hp.rope_freq_base, eps = hp.rms_eps; void* a[] = { &d_k, &d_v, &kn, &d_bp, &kc, &vc, &nhkv, &rb, &eps }; hip.hipModuleLaunchKernel(fn_attn_kv_store_b, 2, max_b, 1, 32, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_q, &kc, &vc, &d_idx_top_pools, &d_bp, &d_attn_sp_m, &d_attn_sp_l, &d_attn_sp_o }; hip.hipModuleLaunchKernel(fn_sparse_attn_split_b, 2, 16, max_b, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_attn_sp_m, &d_attn_sp_l, &d_attn_sp_o, &d_q_gate, &d_bp, &d_xq }; hip.hipModuleLaunchKernel(fn_sparse_attn_merge_b, 16, max_b, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* wo = L.attn_o.ptr; int K = 4096, dm = 2048; void* a[] = { &wo, &d_xq, &d_hc_lo_inj, &d_bp, &d_res_hc, &K, &dm }; hip.hipModuleLaunchKernel(fn_q8_hc_comb_b, dm / 16, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
            }

            enqueue_hc_mix_b(L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, 260, max_b);
            { uint16_t* wr16 = d_router_f16 + (size_t)il * 257ULL * 2048ULL; int K = 2048, M = 256; void* a[] = { &wr16, &d_cur, &d_bp, &d_router_logits, &d_sh_gate, &K, &M }; hip.hipModuleLaunchKernel(fn_moe_router_b, M + 1, 1, 1, 128, 1, 1, 0, stream, a, nullptr); }
            { int ne = 256; void* a[] = { &d_router_logits, &d_bp, &d_top_ids, &d_top_weights, &d_moe_uniq, &ne }; hip.hipModuleLaunchKernel(fn_moe_topk8_dedup_b, 1, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* wgs = L.ffn_gate_shexp.ptr; void* wus = L.ffn_up_shexp.ptr; int dm = 2048, fd = 512; void* a[] = { &wgs, &wus, &d_xq, &d_bp, &d_shexp_mid, &dm, &fd }; hip.hipModuleLaunchKernel(fn_shexp_gu_b, fd / 8, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* wg = L.ffn_gate_exps.ptr; void* wu = L.ffn_up_exps.ptr; int dm = 2048, fd = 512; hipFunction_t fgu = (L.ffn_gate_exps.type == GgmlType::Q4_K) ? fn_moe_gu_q4k : fn_moe_gu_q5k; void* a[] = { &wg, &wu, &d_cur, &d_moe_uniq, &d_moe_mid, &dm, &fd }; hip.hipModuleLaunchKernel(fgu, 320, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* wd = L.ffn_down_exps.ptr; int fd = 512, dm = 2048; hipFunction_t fdn = (L.ffn_down_exps.type == GgmlType::Q4_K) ? fn_moe_dn_q4k : ((L.ffn_down_exps.type == GgmlType::Q5_K) ? fn_moe_dn_q5k : fn_moe_dn_q6k); void* a[] = { &wd, &d_moe_mid, &d_moe_uniq, &d_moe_slot_out, &fd, &dm }; hip.hipModuleLaunchKernel(fdn, 320, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
            {
                void* wds = L.ffn_down_shexp.ptr;
                int fd = 512, dm = 2048;
                void* a[] = { &wds, &d_shexp_mid, &d_sh_gate, &d_moe_slot_out, &d_hc_lo_inj, &d_bp, &d_res_hc, &fd, &dm };
                hip.hipModuleLaunchKernel(fn_moe_sh_dn_hc_b, dm / 8, 1, 1, 256, 1, 1, 0, stream, a, nullptr);
            }
        }

        if (!with_lm_head) return;

        // Output HC mix + Batched Q6_K LM Head (sudot4!) + Batched Argmax (only for decode & final prefill chunk!)
        enqueue_hc_mix_b(output_hc_norm, output_hc_down, output_hc_up, 256, max_b);
        {
            void* wo = output_w.ptr; int K = 2048, V = hp.vocab_size;
            void* a[] = { &wo, &d_xq, &d_bp, &d_logits, &K, &V };
            hip.hipModuleLaunchKernel(fn_lmhead_q6k_b, (V + 7) / 8, 1, 1, 256, 1, 1, 0, stream, a, nullptr);
        }
        {
            int V = hp.vocab_size, nb = 128;
            void* a1[] = { &d_logits, &d_bp, &d_am_vals, &d_am_ids, &V };
            hip.hipModuleLaunchKernel(fn_argmax_s1_b, nb, max_b, 1, 256, 1, 1, 0, stream, a1, nullptr);
            void* a2[] = { &d_am_vals, &d_am_ids, &d_bp, &d_verify_toks, &nb };
            hip.hipModuleLaunchKernel(fn_argmax_s2_b, max_b, 1, 1, 128, 1, 1, 0, stream, a2, nullptr);
        }
    }

    void enqueue_commit_pass() {
        {
            void* a[] = { &d_gdn_state, &d_all_pend_conv_out, &d_all_pend_g, &d_all_pend_beta, &d_bp };
            hip.hipModuleLaunchKernel(fn_gdn_com_states, 32, 32, n_recr_layers, 128, 1, 1, 0, stream, a, nullptr);
        }
        {
            void* a[] = { &d_gdn_conv, &d_all_pend_qkv, &d_bp };
            hip.hipModuleLaunchKernel(fn_gdn_com_convs, 32, n_recr_layers, 1, 256, 1, 1, 0, stream, a, nullptr);
        }
        if (engram.table_base) {
            int hd = 8192;
            void* a[] = { &d_ple_conv_hist, &d_ple_normed, &d_bp, &hd };
            hip.hipModuleLaunchKernel(fn_ple_conv_com, 32, 1, 1, 256, 1, 1, 0, stream, a, nullptr);
        }
        // Compact winning tree KV/idx_raw slots & rebuild completed idx_k_pool buckets (~15 us; 0 cost if !is_tree!)
        for (int il = 0; il < hp.n_layer; ++il) {
            if (layers[il].is_recr) continue;
            int ai = layer_to_attn_idx[il];
            uint16_t* kc = static_cast<uint16_t*>(d_k_cache)    + (size_t)ai * (size_t)max_ctx * kv_tok_u16();
            uint16_t* vc = static_cast<uint16_t*>(d_v_cache)    + (size_t)ai * (size_t)max_ctx * kv_tok_u16();
            uint16_t* ir = static_cast<uint16_t*>(d_idx_k_raw)  + (size_t)ai * max_ctx * 128ULL;
            uint16_t* ip = static_cast<uint16_t*>(d_idx_k_pool) + (size_t)ai * (max_ctx / 4 + 1) * 128ULL;
            void* ikn = layers[il].idx_k_norm.ptr;
            float rb = hp.rope_freq_base, eps = hp.rms_eps;
            void* a[] = { &kc, &vc, &ir, &ip, &ikn, &d_bp, &rb, &eps };
            hip.hipModuleLaunchKernel(fn_kv_tree_commit, 1, 1, 1, 256, 1, 1, 0, stream, a, nullptr);
        }
    }

    // ─── MTP blk.40 Enqueue ─────────────────────────────────────────────────
    void enqueue_mtp_hc_mix(const DeviceTensor& wn, const DeviceTensor& wd, const DeviceTensor& wu, int rows) {
        float eps = hp.rms_eps, sc = 0.25f; int K = 8192, dm = 2048, n_lo = 256;
        void* pwn = wn.ptr; void* pwd = wd.ptr; void* pwu = wu.ptr;
        { void* a[] = { &d_mtp_res_hc, &pwn, &d_mp, &d_xn, &eps }; hip.hipModuleLaunchKernel(fn_mtp_rms, 4, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
        { void* a[] = { &pwd, &d_xn, &d_mp, &d_hc_lo_inj, &K, &rows, &n_lo, &sc }; hip.hipModuleLaunchKernel(fn_mtp_hc_down, rows, 1, 1, 128, 1, 1, 0, stream, a, nullptr); }
        { void* a[] = { &pwu, &d_hc_lo_inj, &d_xn, &d_mp, &d_cur, &dm, &n_lo }; hip.hipModuleLaunchKernel(fn_mtp_hc_up, dm / 8, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
    }

    void enqueue_mtp_step(bool with_lm_head) {
        if (!mtp.present) return;
        float* inj = d_hc_lo_inj + 256;
        {
            void* te = tok_embd.ptr; void* en = mtp.enorm.ptr; void* hn = mtp.hnorm.ptr;
            void* a[] = { &te, &en, &hn, &d_h_pool, &d_mp, &d_mtp_eh_in };
            hip.hipModuleLaunchKernel(fn_mtp_prep_eh, 2, 1, 1, 256, 1, 1, 0, stream, a, nullptr);
        }
        {
            void* weh = mtp.eh_proj.ptr;
            void* a[] = { &weh, &d_mtp_eh_in, &d_mp, &d_mtp_res_hc };
            hip.hipModuleLaunchKernel(fn_mtp_eh_proj, 2048 / 8, 1, 1, 256, 1, 1, 0, stream, a, nullptr);
        }

        enqueue_mtp_hc_mix(mtp.hc_attn_norm, mtp.hc_attn_down_inject, mtp.hc_attn_up, 260);

        // blk.40 KV + Indexer K Populate (ALL that's needed for KV-only sync!)
        uint16_t* kc = static_cast<uint16_t*>(d_mtp_k_cache);
        uint16_t* vc = static_cast<uint16_t*>(d_mtp_v_cache);
        uint16_t* ir = static_cast<uint16_t*>(d_mtp_idx_raw);
        uint16_t* ip = static_cast<uint16_t*>(d_mtp_idx_pool);
        { void* wk = mtp.idx_k_proj.ptr; int K = 2048, M = 128, c = 0; void* a[] = { &wk, &d_cur, &d_mp, &d_idx_k, &K, &M, &c }; hip.hipModuleLaunchKernel(fn_mtp_bf16_cond, M / 4, 1, 1, 128, 1, 1, 0, stream, a, nullptr); }
        { void* ikn = mtp.idx_k_norm.ptr; float rb = hp.rope_freq_base, eps = hp.rms_eps; void* a[] = { &d_idx_k, &ikn, &d_mp, &ir, &ip, &rb, &eps }; hip.hipModuleLaunchKernel(fn_mtp_idx_k, 1, 1, 1, 32, 1, 1, 0, stream, a, nullptr); }
        { void* wk = mtp.attn_k.ptr; int K = 2048, M = 512;  void* a[] = { &wk, &d_cur, &d_mp, &d_k, &K, &M }; hip.hipModuleLaunchKernel(fn_mtp_gemv_q5k, M / 4, 1, 1, 128, 1, 1, 0, stream, a, nullptr); }
        { void* wv = mtp.attn_v.ptr; int K = 2048, M = 512;  void* a[] = { &wv, &d_cur, &d_mp, &d_v, &K, &M }; hip.hipModuleLaunchKernel(fn_mtp_gemv_q5k, M / 4, 1, 1, 128, 1, 1, 0, stream, a, nullptr); }
        { void* kn = mtp.attn_k_norm.ptr; float rb = hp.rope_freq_base, eps = hp.rms_eps; void* a[] = { &d_k, &d_v, &kn, &d_mp, &kc, &vc, &rb, &eps }; hip.hipModuleLaunchKernel(fn_mtp_kv_store, 2, 1, 1, 32, 1, 1, 0, stream, a, nullptr); }

        if (!with_lm_head) return;

        // Full blk.40 QSA Attention + MoE + Q4_64 Shadow Draft LM Head (all gated by mp->active!)
        { void* wq = mtp.idx_q_proj.ptr; int K = 2048, M = 512, c = 1; void* a[] = { &wq, &d_cur, &d_mp, &d_idx_q, &K, &M, &c }; hip.hipModuleLaunchKernel(fn_mtp_bf16_cond, M / 4, 1, 1, 128, 1, 1, 0, stream, a, nullptr); }
        { void* iqn = mtp.idx_q_norm.ptr; float rb = hp.rope_freq_base, eps = hp.rms_eps; void* a[] = { &d_idx_q, &iqn, &d_mp, &rb, &eps }; hip.hipModuleLaunchKernel(fn_mtp_idx_q, 4, 1, 1, 32, 1, 1, 0, stream, a, nullptr); }
        { void* a[] = { &d_idx_q, &ip, &d_mp, &d_idx_scores }; hip.hipModuleLaunchKernel(fn_mtp_idx_score, 256, 1, 1, 128, 1, 1, 0, stream, a, nullptr); }
        { void* a[] = { &d_idx_scores, &d_mp, &d_idx_top_pools }; hip.hipModuleLaunchKernel(fn_mtp_idx_top, 1, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }

        { void* wq = mtp.attn_q.ptr; int K = 2048, M = 8192; void* a[] = { &wq, &d_cur, &d_mp, &d_q_full, &K, &M }; hip.hipModuleLaunchKernel(fn_mtp_gemv_q5k, M / 8, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
        { void* qn = mtp.attn_q_norm.ptr; float rb = hp.rope_freq_base, eps = hp.rms_eps; void* a[] = { &d_q_full, &qn, &d_mp, &d_q, &d_q_gate, &rb, &eps }; hip.hipModuleLaunchKernel(fn_mtp_q_nr, 16, 1, 1, 32, 1, 1, 0, stream, a, nullptr); }
        { void* a[] = { &d_q, &kc, &vc, &d_idx_top_pools, &d_mp, &d_attn_sp_m, &d_attn_sp_l, &d_attn_sp_o }; hip.hipModuleLaunchKernel(fn_mtp_sparse_split, 2, 16, 1, 256, 1, 1, 0, stream, a, nullptr); }
        { void* a[] = { &d_attn_sp_m, &d_attn_sp_l, &d_attn_sp_o, &d_q_gate, &d_mp, &d_attn_out }; hip.hipModuleLaunchKernel(fn_mtp_sparse_merge, 16, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
        { void* wo = mtp.attn_o.ptr; int K = 4096, dm = 2048; void* a[] = { &wo, &d_attn_out, &inj, &d_mp, &d_mtp_res_hc, &K, &dm }; hip.hipModuleLaunchKernel(fn_mtp_gemv_q5k_hc, dm / 8, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }

        enqueue_mtp_hc_mix(mtp.hc_ffn_norm, mtp.hc_ffn_down_inject, mtp.hc_ffn_up, 260);
        { void* wr = mtp.ffn_gate_inp.ptr; int K = 2048, M = 256; void* a[] = { &wr, &d_cur, &d_mp, &d_router_logits, &K, &M }; hip.hipModuleLaunchKernel(fn_mtp_router, M, 1, 1, 128, 1, 1, 0, stream, a, nullptr); }
        { void* a[] = { &d_router_logits, &d_mp, &d_top_ids, &d_top_weights }; hip.hipModuleLaunchKernel(fn_mtp_topk8, 1, 1, 1, 32, 1, 1, 0, stream, a, nullptr); }
        {
            void* wg = mtp.ffn_gate_exps.ptr; void* wu = mtp.ffn_up_exps.ptr;
            void* wgs = mtp.ffn_gate_shexp.ptr; void* wus = mtp.ffn_up_shexp.ptr;
            void* a[] = { &wg, &wu, &wgs, &wus, &d_cur, &d_top_ids, &d_mp, &d_moe_mid, &d_shexp_mid };
            hip.hipModuleLaunchKernel(fn_mtp_moe_gu, 512 / 8, 9, 1, 256, 1, 1, 0, stream, a, nullptr);
        }
        {
            void* wd = mtp.ffn_down_exps.ptr; void* wds = mtp.ffn_down_shexp.ptr; void* wgi = mtp.ffn_gate_inp_shexp.ptr;
            void* a[] = { &wd, &wds, &wgi, &d_moe_mid, &d_shexp_mid, &d_cur, &d_top_ids, &d_top_weights, &inj, &d_mp, &d_mtp_res_hc };
            hip.hipModuleLaunchKernel(fn_mtp_moe_dn_hc, 2048 / 8, 1, 1, 256, 1, 1, 0, stream, a, nullptr);
        }

        enqueue_mtp_hc_mix(mtp.hc_head_norm, mtp.hc_head_down, mtp.hc_head_up, 256);
        // 2-Stage Column-Screened Exact Q6_K Draft LM Head (~0.14 ms vs 1.25 ms!)
        { int K = 2048; void* a[] = { &d_cur, &d_mp, &d_xq, &K }; hip.hipModuleLaunchKernel(fn_mtp_q8_1, (K >> 5) / 8, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
        { void* a[] = { &d_cur, &d_lmhead_col_rms, &d_lmhead_col_scale, &d_mp, &d_sel_cols, &d_sel_xw };
          hip.hipModuleLaunchKernel(fn_mtp_sel_cols, 1, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
        { int V = hp.vocab_size; void* a[] = { &d_lmhead_col_q4, &d_sel_cols, &d_sel_xw, &d_mp, &d_screen_ids, &V };
          hip.hipModuleLaunchKernel(fn_mtp_col_screen, 122, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
        { void* wo = output_w.ptr; int K = 2048, nc = 488;
          void* a[] = { &wo, &d_xq, &d_screen_ids, &d_mp, &d_screen_logits, &K, &nc };
          hip.hipModuleLaunchKernel(fn_mtp_s2_q6k, (nc + 7) / 8, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
        { int nc = 488; void* a[] = { &d_screen_logits, &d_screen_ids, &d_mp, &d_mtp_tok, &nc };
          hip.hipModuleLaunchKernel(fn_mtp_s2_am, 1, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
    }

    void capture_all_graphs() {
        if (graphs_ready) return;
        auto cap = [&](hipGraph_t& g, hipGraphExec_t& e, auto&& fn) {
            hip.check_hip(hip.hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "BeginCap");
            fn();
            hip.check_hip(hip.hipStreamEndCapture(stream, &g), "EndCap");
            hip.check_hip(hip.hipGraphInstantiate(&e, g, nullptr, nullptr, 0), "GraphInst");
        };
        cap(verify_graph, verify_exec, [&]() { enqueue_verify_pass(true); });
        cap(verify_nolm_graph, verify_nolm_exec, [&]() { enqueue_verify_pass(false); });
        cap(commit_graph, commit_exec, [&]() { enqueue_commit_pass(); });
        if (mtp.present) {
            cap(mtp_draft_graph, mtp_draft_exec, [&]() { enqueue_mtp_step(true); });
            cap(mtp_kv_graph, mtp_kv_exec, [&]() { enqueue_mtp_step(false); });
            for (int nd = 1; nd <= MAX_MTP_DRAFTS; ++nd) {
                cap(mtp_chain_graph[nd], mtp_chain_exec[nd], [&]() {
                    for (int d = 0; d < nd; ++d) {
                        enqueue_mtp_step(true);
                        int step_idx = d;
                        void* a[] = { &d_mp, &d_mtp_tok, &d_chain_toks, &d_chain_stats, &step_idx };
                        hip.hipModuleLaunchKernel(fn_mtp_chain_adv, 1, 1, 1, 1, 1, 1, 0, stream, a, nullptr);
                    }
                });
            }
        }
        graphs_ready = true;
    }

    // Run ONE batched verify pass of B tokens [toks[0..B-1]] starting at pos0.
    // Returns predicted next tokens in h_verify_toks[0..B-1] and leaves trunk h in d_h_pool[0..B-1].
    BatchParams last_bp{};

    static void fill_tree_metadata(BatchParams* bp, int B, const int32_t* parent_in) {
        bool is_tree = false;
        if (parent_in) {
            for (int t = 0; t < B; ++t) {
                if (parent_in[t] != t - 1) { is_tree = true; break; }
            }
        }
        bp->is_tree = is_tree ? 1 : 0;
        int8_t fork_slot[MAX_VERIFY_B];
        bool needs_save[MAX_VERIFY_B]{};
        for (int t = 0; t < MAX_VERIFY_B; ++t) {
            bp->parent[t] = (t < B && parent_in) ? parent_in[t] : (t - 1);
            bp->win_slot[t] = t;
            bp->gdn_save_slot[t] = -1;
            bp->gdn_load_slot[t] = -1;
            fork_slot[t] = -1;
        }
        if (is_tree) {
            int next_f = 0;
            for (int t = 1; t < B; ++t) {
                int p = bp->parent[t];
                if (p >= 0 && p != t - 1) {
                    if (!needs_save[p]) { needs_save[p] = true; fork_slot[p] = (int8_t)(next_f++); }
                    bp->gdn_load_slot[t] = fork_slot[p];
                }
            }
            for (int t = 0; t < B; ++t) {
                if (needs_save[t]) bp->gdn_save_slot[t] = fork_slot[t];
            }
        }
        for (int t = 0; t < B; ++t) {
            int p = bp->parent[t];
            bp->pos_off[t] = (p >= 0) ? (bp->pos_off[p] + 1) : 0;
            bp->anc_mask[t] = ((p >= 0) ? bp->anc_mask[p] : 0u) | (1u << t);
            int cur = t, below = 0;
            int8_t lag[10];
            for (int k = 1; k <= 9; ++k) {
                if (cur >= 0) cur = bp->parent[cur];
                if (cur < 0) below++;
                lag[k] = (cur >= 0) ? (int8_t)cur : (int8_t)(-below);
            }
            bp->gdn_tap[t][0] = lag[3]; bp->gdn_tap[t][1] = lag[2]; bp->gdn_tap[t][2] = lag[1];
            bp->ple_tap[t][0] = lag[9]; bp->ple_tap[t][1] = lag[6]; bp->ple_tap[t][2] = lag[3];
        }
    }

    void run_verify_tree(const int32_t* toks, const int32_t* parent_in, int B, int pos0, bool with_lm_head = true) {
        BatchParams* slot_bp = &h_bp_ring[(bp_ring_idx++) & 15];
        slot_bp->B = B;
        slot_bp->pos0 = pos0;
        slot_bp->n_acc = B;
        fill_tree_metadata(slot_bp, B, parent_in);
        int max_off = 0;
        for (int t = 0; t < B; ++t) if (slot_bp->pos_off[t] > max_off) max_off = slot_bp->pos_off[t];
        int n_pool_max = slot_bp->is_tree ? (pos0 >> 2) : ((pos0 + max_off + 1) >> 2);
        slot_bp->use_sparse = (n_pool_max > 512) ? 1 : 0;
        slot_bp->n_pool_max = n_pool_max;
        slot_bp->kv_q8 = kv_q8 ? 1 : 0;

        // Prepare Engram lookups for all B tokens using exact tree ancestors!
        size_t hist_n = token_history.size();
        for (int t = 0; t < B; ++t) {
            slot_bp->toks[t] = toks[t];
            int slot = (pos0 + t) & 63;
            slot_bp->ple_slots[t] = slot;
            if (engram.table_base) {
                int p = slot_bp->parent[t];
                int gp = (p >= 0) ? slot_bp->parent[p] : -2;
                int32_t p1 = (p >= 0) ? toks[p] : (hist_n >= 1 ? token_history[hist_n - 1] : -1);
                int32_t p2 = (gp >= 0) ? toks[gp]
                           : (p >= 0 ? (hist_n >= 1 ? token_history[hist_n - 1] : -1)
                                     : (hist_n >= 2 ? token_history[hist_n - 2] : -1));
                engram.lookup_token(toks[t], p1, p2, h_ple_emb + (size_t)slot * 2048ULL);
            }
        }
        last_bp = *slot_bp;
        hip.check_hip(hip.hipMemcpyAsync(d_bp, slot_bp, sizeof(BatchParams), hipMemcpyHostToDevice, stream), "copy bp");
        hip.check_hip(hip.hipGraphLaunch(with_lm_head ? verify_exec : verify_nolm_exec, stream), "launch verify");
        hip.check_hip(hip.hipStreamSynchronize(stream), "sync verify");
    }

    void run_verify(const int32_t* toks, int B, int pos0, bool with_lm_head = true) {
        run_verify_tree(toks, nullptr, B, pos0, with_lm_head);
    }

    void commit_accepted_tree(const int32_t* win_toks, const int32_t* win_slots, int n_acc) {
        BatchParams* slot_bp = &h_bp_ring[(bp_ring_idx++) & 15];
        *slot_bp = last_bp;
        slot_bp->n_acc = n_acc;
        for (int t = 0; t < n_acc; ++t) slot_bp->win_slot[t] = win_slots ? win_slots[t] : t;
        invalidate_diverged_snapshots(last_bp.pos0);
        for (int t = 0; t < n_acc; ++t) {
            token_history.push_back(win_toks[t]);
            kv_tokens.push_back(win_toks[t]);
        }
        hip.check_hip(hip.hipMemcpyAsync(d_bp, slot_bp, sizeof(BatchParams), hipMemcpyHostToDevice, stream), "copy bp commit");
        hip.check_hip(hip.hipGraphLaunch(commit_exec, stream), "launch commit");
    }

    void commit_accepted(const int32_t* toks, int n_acc) {
        commit_accepted_tree(toks, nullptr, n_acc);
    }

    float last_mtp_prob = 1.0f;
    int32_t last_mtp_tok2 = 0;
    float last_mtp_prob2 = 0.0f;

    int32_t run_mtp_step(int32_t tok, int pos, int h_slot, bool with_lm_head) {
        MtpStepParams* slot_mp = &h_mp_ring[(mp_ring_idx++) & 15];
        int seq_len = pos + 1;
        int n_pool = seq_len >> 2;
        slot_mp->tok = tok;
        slot_mp->pos = pos;
        slot_mp->seq_len = seq_len;
        slot_mp->n_pool = n_pool;
        slot_mp->use_sparse = (n_pool > 512) ? 1 : 0;
        slot_mp->n_top_pools = slot_mp->use_sparse ? 512 : n_pool;
        slot_mp->h_src_offset = h_slot * 8192;
        slot_mp->active = 1;
        slot_mp->kv_q8 = kv_q8 ? 1 : 0;
        hip.check_hip(hip.hipMemcpyAsync(d_mp, slot_mp, sizeof(MtpStepParams), hipMemcpyHostToDevice, stream), "copy mp");
        hip.check_hip(hip.hipGraphLaunch(with_lm_head ? mtp_draft_exec : mtp_kv_exec, stream), "launch mtp");
        if (with_lm_head) {
            hip.check_hip(hip.hipStreamSynchronize(stream), "sync mtp");
            std::memcpy(&last_mtp_prob,  &h_mtp_tok[1], sizeof(float));
            last_mtp_tok2 = h_mtp_tok[2];
            std::memcpy(&last_mtp_prob2, &h_mtp_tok[3], sizeof(float));
            return h_mtp_tok[0];
        }
        return 0;
    }

    // Adaptive Top-2 Tree-MTP + Dynamic Depth Drafter (fits up to B=8 nodes, max 3 forks!)
    // Uses 4-5 blk.40 calls to cover 1..4 distinct high-probability paths when entropy is high,
    // and automatically falls back to linear chaining when confidence is high!
    // Returns total node count B (1..max_nodes), with root at index 0.
    int run_mtp_draft_tree(int32_t cur_tok, int pos0, int h_slot, int max_nodes,
                           float p_branch_hi, float p_branch_lo, float p_stop,
                           int32_t* out_toks, int32_t* out_parent) {
        out_toks[0] = cur_tok;
        out_parent[0] = -1;
        int B = 1;
        if (max_nodes <= 1 || !mtp.present) {
            if (mtp.present) run_mtp_step(cur_tok, pos0, h_slot, false);
            return 1;
        }

        // Step 1: Root blk.40 step -> exact Top-2 (a1, pa1, a2, pa2) + saves h_mtp in d_h_pool[MAX_VERIFY_B]
        int32_t a1 = run_mtp_step(cur_tok, pos0, h_slot, true);
        float pa1 = last_mtp_prob;
        int32_t a2 = last_mtp_tok2;
        float pa2 = last_mtp_prob2;

        // Add primary child of root (DFS-contiguous ordering minimizes fork slots!)
        int s_a1 = B++;
        out_toks[s_a1] = a1; out_parent[s_a1] = 0;

        bool branch_root = (a2 != a1 && pa1 < p_branch_hi && pa2 >= p_branch_lo && (B + 1) <= max_nodes);
        if (branch_root) {
            // Snapshot root's blk.40 hidden state so Branch B can resume from it after Branch A runs!
            hip.check_hip(hip.hipMemcpyAsync(d_h_pool + (size_t)(MAX_VERIFY_B + 2) * 8192ULL,
                                             d_h_pool + (size_t)MAX_VERIFY_B * 8192ULL,
                                             8192 * sizeof(float), hipMemcpyDeviceToDevice, stream), "save fork0 h");
        }

        // Dynamic early-exit if root is completely uncertain even across Top-2
        if (pa1 < p_stop && (!branch_root || pa2 < p_branch_lo)) {
            if (branch_root && B < max_nodes) {
                int s_a2 = B++;
                out_toks[s_a2] = a2; out_parent[s_a2] = 0;
            }
            return B;
        }

        // Reserve 2-3 slots for Branch B (a2 + 1-2 children) when root branches!
        int reserve_b = branch_root ? std::min(3, std::max(1, max_nodes - B - 2)) : 0;
        int budget_a = max_nodes - B - reserve_b;
        int cur_slot = s_a1;
        int cur_pos = pos0 + 1;
        float prev_p = pa1;
        int d2_fork_parent = -1;
        int32_t d2_fork_tok = 0;

        // Expand Branch A DFS-contiguously first (primary chain 0 -> 1 -> 2 -> 3...)
        while (budget_a > 0 && B < max_nodes && prev_p >= p_stop) {
            int32_t b1 = run_mtp_step(out_toks[cur_slot], cur_pos, MAX_VERIFY_B, true);
            float pb1 = last_mtp_prob;
            int32_t b2 = last_mtp_tok2;
            float pb2 = last_mtp_prob2;

            int s_b1 = B++;
            out_toks[s_b1] = b1; out_parent[s_b1] = cur_slot;
            budget_a--;

            // Remember first ambiguous depth-2 node to add its Top-2 sibling after primary chain finishes
            if (d2_fork_parent < 0 && b2 != b1 && pb1 < p_branch_hi && pb2 >= p_branch_lo && budget_a > 0) {
                d2_fork_parent = cur_slot;
                d2_fork_tok = b2;
                budget_a--;
            }
            cur_slot = s_b1;
            cur_pos++;
            prev_p = pb1;
            if (cur_pos - pos0 >= 5) break;
        }
        if (d2_fork_parent >= 0 && B < max_nodes) {
            int s_sib = B++;
            out_toks[s_sib] = d2_fork_tok; out_parent[s_sib] = d2_fork_parent;
        }

        // Expand Branch B DFS-contiguously from saved root h_mtp in MAX_VERIFY_B + 2!
        if (branch_root && B < max_nodes) {
            int s_a2 = B++;
            out_toks[s_a2] = a2; out_parent[s_a2] = 0;
            if (B < max_nodes && pa2 >= p_branch_lo) {
                int32_t e1 = run_mtp_step(a2, pos0 + 1, MAX_VERIFY_B + 2, true);
                float pe1 = last_mtp_prob;
                int32_t e2 = last_mtp_tok2;
                float pe2 = last_mtp_prob2;
                int s_e1 = B++;
                out_toks[s_e1] = e1; out_parent[s_e1] = s_a2;
                if (B < max_nodes) {
                    if (pe1 >= p_stop && (pe1 >= p_branch_hi || pe2 < p_branch_lo)) {
                        int32_t f1 = run_mtp_step(e1, pos0 + 2, MAX_VERIFY_B, true);
                        int s_f1 = B++;
                        out_toks[s_f1] = f1; out_parent[s_f1] = s_e1;
                    } else if (e2 != e1 && pe2 >= p_branch_lo) {
                        int s_e2 = B++;
                        out_toks[s_e2] = e2; out_parent[s_e2] = s_a2;
                    }
                }
            }
        }
        return B;
    }

    // Zero-sync GPU draft chain: runs up to n_d blk.40 steps back-to-back with GPU-side confidence early-stop!
    // Eliminates 4-7 CPU-GPU sync round-trips per verify round!
    int run_mtp_draft_chain(int32_t cur_tok, int pos0, int h_slot, int n_d, float p_min, float p_min_hi,
                            int32_t* out_toks, int& out_n_exec) {
        if (n_d <= 0 || !mtp.present) { out_n_exec = 0; return 0; }
        MtpStepParams* slot_mp = &h_mp_ring[(mp_ring_idx++) & 15];
        int seq_len = pos0 + 1;
        int n_pool = seq_len >> 2;
        slot_mp->tok = cur_tok;
        slot_mp->pos = pos0;
        slot_mp->seq_len = seq_len;
        slot_mp->n_pool = n_pool;
        slot_mp->use_sparse = (n_pool > 512) ? 1 : 0;
        slot_mp->n_top_pools = slot_mp->use_sparse ? 512 : n_pool;
        slot_mp->h_src_offset = h_slot * 8192;
        slot_mp->active = 1;
        slot_mp->kv_q8 = kv_q8 ? 1 : 0;
        slot_mp->p_min = p_min;
        slot_mp->p_min_hi = p_min_hi;
        hip.check_hip(hip.hipMemcpyAsync(d_mp, slot_mp, sizeof(MtpStepParams), hipMemcpyHostToDevice, stream), "copy mp chain");
        hip.check_hip(hip.hipGraphLaunch(mtp_chain_exec[n_d], stream), "launch mtp chain");
        hip.check_hip(hip.hipStreamSynchronize(stream), "sync mtp chain");
        int actual_d = h_chain_stats[0];
        out_n_exec = h_chain_stats[1];
        for (int d = 0; d < actual_d; ++d) out_toks[d] = h_chain_toks[d];
        return actual_d;
    }

    // Zero-Cost GPU-Chain Top-2 Leaf-Tree Drafter:
    // Runs ONE zero-sync GPU mtp_chain_exec launch (0 extra blk.40 calls!), then attaches up to `max_leaves`
    // highest-probability Top-2 leaf siblings into any unused slots up to `max_nodes` (<= 8)!
    int run_mtp_draft_chain_leaf_tree(int32_t cur_tok, int pos0, int h_slot, int n_d, int max_nodes,
                                      float p_min, float p_min_hi, float p2_min, int max_leaves,
                                      int32_t* out_toks, int32_t* out_parent, int& out_n_exec) {
        out_toks[0] = cur_tok;
        out_parent[0] = -1;
        if (n_d <= 0 || max_nodes <= 1 || !mtp.present) {
            out_n_exec = 0;
            if (mtp.present) run_mtp_step(cur_tok, pos0, h_slot, false);
            return 1;
        }
        int32_t lin_toks[MAX_VERIFY_B];
        int actual_d = run_mtp_draft_chain(cur_tok, pos0, h_slot, std::min(n_d, max_nodes - 1),
                                           p_min, p_min_hi, lin_toks, out_n_exec);
        int B = 1 + actual_d;
        for (int d = 0; d < actual_d; ++d) {
            out_toks[1 + d] = lin_toks[d];
            out_parent[1 + d] = d;
        }
        if (max_leaves <= 0 || B >= max_nodes) return B;

        // Score each chain position d = 0..actual_d-1 by joint reachability * p2[d]
        struct LeafCand { int parent_slot; int32_t tok2; float score; };
        LeafCand cands[MAX_VERIFY_B];
        int nc = 0;
        float reach = 1.0f;
        for (int d = 0; d < actual_d; ++d) {
            float p1 = 0.0f, p2 = 0.0f;
            std::memcpy(&p1, &h_chain_toks[1 * MAX_VERIFY_B + d], sizeof(float));
            int32_t t2 = h_chain_toks[2 * MAX_VERIFY_B + d];
            std::memcpy(&p2, &h_chain_toks[3 * MAX_VERIFY_B + d], sizeof(float));
            float gain = reach * p2;
            if (t2 != lin_toks[d] && p2 >= p2_min && gain >= p2_min) {
                cands[nc++] = { d, t2, gain };
            }
            reach *= p1;
        }
        // Attach top `max_leaves` leaf siblings (strictly <= 3 forks -> fits s_fork[4] with margin!)
        int added = 0;
        while (added < max_leaves && added < 3 && B < max_nodes && nc > 0) {
            int bi = 0;
            for (int i = 1; i < nc; ++i) if (cands[i].score > cands[bi].score) bi = i;
            out_toks[B] = cands[bi].tok2;
            out_parent[B] = cands[bi].parent_slot;
            B++;
            added++;
            cands[bi] = cands[--nc];
        }
        return B;
    }

    // Phase 4: Dedicated RDNA 3.5 WMMA B<=256 Cold Prefill Chunk (~1,500-2,000+ tok/s!)
    // Commits GDN, PLE, KV, Indexer, and blk.40 KV directly in-place and copies h[pos0+B-1] into d_h_pool[MAX_VERIFY_B].
    void run_prefill_wmma_chunk(const int32_t* toks, int B, int pos0, bool sync_mtp, bool have_prev_h) {
        ensure_prefill_buffers();
        const int gB = (B + 63) / 64;
        float eps = hp.rms_eps;
        float rb = hp.rope_freq_base;
        const bool any_sparse = (((pos0 + B) >> 2) > 512);

        // 1. Copy token IDs & compute Engram PLE embeddings on CPU
        hip.check_hip(hip.hipMemcpyAsync(d_p_toks, toks, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream), "p toks");
        if (engram.table_base) {
            size_t hist_n = token_history.size();
            int32_t hp1 = (hist_n >= 1) ? token_history[hist_n - 1] : -1;
            int32_t hp2 = (hist_n >= 2) ? token_history[hist_n - 2] : -1;
            engram.lookup_batch(toks, B, hp1, hp2, h_p_ple_f32);
            int n_ple = B * 2048;
            void* a[] = { &d_p_ple_f32, &d_p_ple_f16, &n_ple };
            hip.check_hip(hip.hipModuleLaunchKernel(fp_f32_to_f16, (n_ple + 255) / 256, 1, 1, 256, 1, 1, 0, stream, a, nullptr), "p ple f16");
        }

        // Update host-side committed histories immediately (matching commit_accepted)
        invalidate_diverged_snapshots(pos0);
        for (int t = 0; t < B; ++t) {
            token_history.push_back(toks[t]);
            kv_tokens.push_back(toks[t]);
        }

        // 2. Embed IQ4_NL -> d_p_res_hc [B, 8192]
        {
            void* te = tok_embd.ptr; int d = 2048, hc = 4;
            void* a[] = { &te, &d_p_toks, &d_p_res_hc, &d, &hc, &B };
            hip.hipModuleLaunchKernel(fp_embed, 8, B, 1, 256, 1, 1, 0, stream, a, nullptr);
        }

        void* null_ptr = nullptr;
        const int gB128 = (B + 127) / 128;
        auto launch_wmma_q8 = [&](const DeviceTensor& Wt, uint16_t* X, float* Y, uint16_t* Yf16, float* lo_inj,
                                  int M, int K, int out_stride, int mode) {
            void* W = Wt.ptr;
            void* a[] = { &W, &X, &Y, &Yf16, &lo_inj, &M, &K, &B, &out_stride, &mode };
            if (M >= 4096 && mode == 0) {
                hip.hipModuleLaunchKernel(fp_wmma_q8, (M + 127) / 128, gB128, 1, 256, 1, 1, 0, stream, a, nullptr);
            } else {
                hip.hipModuleLaunchKernel(fp_wmma_q8_m64, (M + 63) / 64, gB128, 1, 256, 1, 1, 0, stream, a, nullptr);
            }
        };
        auto launch_hc_mix = [&](const DeviceTensor& wn, const DeviceTensor& wd, const DeviceTensor& wu) {
            int dim = 2048, hc = 4, M_dn = 260, K_dn = 8192;
            void* pwn = wn.ptr; void* pwd = wd.ptr; void* pwu = wu.ptr;
            { void* a[] = { &d_p_res_hc, &pwn, &null_ptr, &d_p_xn_f16, &dim, &hc, &B, &eps };
              hip.hipModuleLaunchKernel(fp_rms_f16, 4, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
            if (B >= 1024) {
                launch_wmma_q8(wd, d_p_xn_f16, d_p_lo_inj, d_p_lo_f16, nullptr, M_dn, K_dn, 260, 1);
            } else {
                { void* a[] = { &pwd, &d_p_xn_f16, &d_p_splitk_buf, &M_dn, &K_dn, &B };
                  hip.hipModuleLaunchKernel(fp_wmma_hc_down_sk, 5, gB128, 4, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_p_splitk_buf, &d_p_lo_inj, &d_p_lo_f16, &B };
                  hip.hipModuleLaunchKernel(fp_hc_down_red, B, 1, 1, 288, 1, 1, 0, stream, a, nullptr); }
            }
            { void* a[] = { &pwu, &d_p_lo_f16, &d_p_xn_f16, &null_ptr, &d_p_cur_f16, &dim, &B };
              hip.hipModuleLaunchKernel(fp_wmma_hc_up_q8, 32, gB, 1, 256, 1, 1, 0, stream, a, nullptr); }
        };

        // 3. 40 Trunk Layers via WMMA!
        for (int il = 0; il < hp.n_layer; ++il) {
            const auto& L = layers[il];

            if (L.is_ple && engram.table_base) {
                int K = 2048, Mk = 8192, Mv = 2048, dim = 2048, hc = 4, hd = 8192;
                void* wk = L.ple_key.ptr; void* wv = L.ple_value.ptr;
                void* wnk = L.ple_norm_key.ptr; void* wnq = L.ple_norm_query.ptr; void* wnc = L.ple_norm_conv.ptr; void* cw = L.ple_conv1d.ptr;
                { void* a[] = { &wk, &d_p_ple_f16, &d_p_ple_key, &Mk, &K, &B }; hip.hipModuleLaunchKernel(fp_wmma_bf16, 128, gB128, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &wv, &d_p_ple_f16, &d_p_ple_val, &Mv, &K, &B }; hip.hipModuleLaunchKernel(fp_wmma_bf16, 32,  gB128, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_p_ple_key, &wnk, &d_p_ple_key_n, &null_ptr, &dim, &hc, &B, &eps }; hip.hipModuleLaunchKernel(fp_rms_f16, 4, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_p_res_hc,  &wnq, &d_p_ple_qry_n, &null_ptr, &dim, &hc, &B, &eps }; hip.hipModuleLaunchKernel(fp_rms_f16, 4, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_p_ple_key_n, &d_p_ple_qry_n, &d_p_ple_val, &d_p_ple_gated, &dim, &hc, &B }; hip.hipModuleLaunchKernel(fp_ple_gv, 4, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_p_ple_gated, &wnc, &d_p_ple_normed, &null_ptr, &dim, &hc, &B, &eps }; hip.hipModuleLaunchKernel(fp_rms_f16, 4, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_p_res_hc, &d_p_ple_gated, &d_p_ple_normed, &d_ple_conv_hist, &cw, &B, &hd }; hip.hipModuleLaunchKernel(fp_ple_conv, 32, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_ple_conv_hist, &d_p_ple_normed, &B, &hd }; hip.hipModuleLaunchKernel(fp_ple_conv_commit, 32, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
            }

            launch_hc_mix(L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up);

            if (L.is_recr) {
                int ri = layer_to_recr_idx[il];
                launch_wmma_q8(L.attn_qkv_gate,  d_p_cur_f16, d_p_qkvz, nullptr, nullptr, 12288, 2048, 12288, 0);
                launch_wmma_q8(L.ssm_beta_alpha, d_p_cur_f16, d_p_ba,   nullptr, nullptr, 64,    2048, 64,    0);
                float* l_conv_st = static_cast<float*>(d_gdn_conv)  + (size_t)ri * 3ULL * 8192ULL;
                float* l_state   = static_cast<float*>(d_gdn_state) + (size_t)ri * 32ULL * 128ULL * 128ULL;
                { void* cw = L.ssm_conv1d.ptr; void* dtb = L.ssm_dt_bias.ptr; void* sa = L.ssm_a.ptr;
                  void* a[] = { &d_p_qkvz, &l_conv_st, &cw, &d_p_ba, &dtb, &sa, &d_p_conv_out, &d_p_beta, &d_p_g, &null_ptr, &B, &eps };
                  hip.hipModuleLaunchKernel(fp_gdn_conv, 64, B, 1, 32, 1, 1, 0, stream, a, nullptr); }
                { int qs = 12288; void* a[] = { &d_p_qkvz, &l_conv_st, &B, &qs };
                  hip.hipModuleLaunchKernel(fp_gdn_conv_commit, 32, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_p_conv_out, &d_p_g, &d_p_beta, &l_state, &d_p_gdn_out, &B };
                  hip.hipModuleLaunchKernel(fp_gdn_step, 32, 4, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* sn = L.ssm_norm.ptr;
                  void* a[] = { &d_p_gdn_out, &sn, &d_p_qkvz, &d_p_gdn_f16, &B, &eps };
                  hip.hipModuleLaunchKernel(fp_gdn_norm_f16, 32, B, 1, 32, 1, 1, 0, stream, a, nullptr); }
                launch_wmma_q8(L.ssm_out, d_p_gdn_f16, d_p_res_hc, nullptr, d_p_lo_inj, 2048, 4096, 2048, 2);
            } else {
                int ai = layer_to_attn_idx[il];
                uint16_t* kc = static_cast<uint16_t*>(d_k_cache)    + (size_t)ai * (size_t)max_ctx * kv_tok_u16();
                uint16_t* vc = static_cast<uint16_t*>(d_v_cache)    + (size_t)ai * (size_t)max_ctx * kv_tok_u16();
                uint16_t* ir = static_cast<uint16_t*>(d_idx_k_raw)  + (size_t)ai * max_ctx * 128ULL;
                uint16_t* ip = static_cast<uint16_t*>(d_idx_k_pool) + (size_t)ai * (max_ctx / 4 + 1) * 128ULL;

                { void* wk = L.idx_k_proj.ptr; int M = 128, K = 2048;
                  void* a[] = { &wk, &d_p_cur_f16, &d_p_idx_k, &M, &K, &B };
                  hip.hipModuleLaunchKernel(fp_wmma_bf16, 2, gB128, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_p_idx_k, &ir, &pos0, &B };
                  hip.hipModuleLaunchKernel(fp_idx_k_raw, B, 1, 1, 32, 1, 1, 0, stream, a, nullptr); }
                { int fp0 = pos0 >> 2, np_new = ((pos0 + B) >> 2) - fp0;
                  if (np_new > 0) {
                      void* ikn = L.idx_k_norm.ptr;
                      void* a[] = { &ir, &ikn, &ip, &fp0, &np_new, &rb, &eps };
                      hip.hipModuleLaunchKernel(fp_idx_k_build, np_new, 1, 1, 32, 1, 1, 0, stream, a, nullptr);
                  }
                }
                if (any_sparse) {
                    { void* wq = L.idx_q_proj.ptr; int M = 512, K = 2048;
                      void* a[] = { &wq, &d_p_cur_f16, &d_p_idx_q, &M, &K, &B };
                      hip.hipModuleLaunchKernel(fp_wmma_bf16, 8, gB128, 1, 256, 1, 1, 0, stream, a, nullptr); }
                    { void* iqn = L.idx_q_norm.ptr;
                      void* a[] = { &d_p_idx_q, &iqn, &pos0, &B, &rb, &eps };
                      hip.hipModuleLaunchKernel(fp_idx_q_nr, 4, B, 1, 32, 1, 1, 0, stream, a, nullptr); }
                    { int np_max = (pos0 + B) >> 2;
                      void* a[] = { &d_p_idx_q, &ip, &d_p_idx_scores, &pos0, &B, &score_stride };
                      hip.hipModuleLaunchKernel(fp_idx_score, (np_max + 31) / 32, (B + 15) / 16, 1, 128, 1, 1, 0, stream, a, nullptr); }
                    { void* a[] = { &d_p_idx_scores, &d_p_idx_top, &pos0, &B, &score_stride };
                      hip.hipModuleLaunchKernel(fp_idx_top512, B, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
                }
                launch_wmma_q8(L.attn_q, d_p_cur_f16, d_p_q_full, nullptr, nullptr, 8192, 2048, 8192, 0);
                launch_wmma_q8(L.attn_k, d_p_cur_f16, d_p_k,      nullptr, nullptr, 512,  2048, 512,  0);
                launch_wmma_q8(L.attn_v, d_p_cur_f16, d_p_v,      nullptr, nullptr, 512,  2048, 512,  0);
                { void* qn = L.attn_q_norm.ptr;
                  void* a[] = { &d_p_q_full, &qn, &d_p_q, &d_p_q_gate, &pos0, &B, &rb, &eps };
                  hip.hipModuleLaunchKernel(fp_attn_q_nr, 16, B, 1, 32, 1, 1, 0, stream, a, nullptr); }
                { void* kn = L.attn_k_norm.ptr; int q8 = kv_q8 ? 1 : 0;
                  void* a[] = { &d_p_k, &d_p_v, &kn, &kc, &vc, &pos0, &B, &rb, &eps, &q8 };
                  hip.hipModuleLaunchKernel(fp_attn_kv_store, 2, B, 1, 32, 1, 1, 0, stream, a, nullptr); }
                { int q8 = kv_q8 ? 1 : 0;
                  void* a[] = { &d_p_q, &d_p_q_gate, &kc, &vc, &d_p_idx_top, &d_p_attn_f16, &pos0, &B, &q8 };
                  hip.hipModuleLaunchKernel(kv_q8 ? fp_sparse_gqa_q8 : fp_sparse_gqa_f16, 2, (B + 3) / 4, 1, 256, 1, 1, 0, stream, a, nullptr); }
                launch_wmma_q8(L.attn_o, d_p_attn_f16, d_p_res_hc, nullptr, d_p_lo_inj, 2048, 4096, 2048, 2);
            }

            // FFN HC-Mix + Router + Shared Expert + L2-Friendly Expert-Grouped BN=64 WMMA MoE!
            launch_hc_mix(L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up);
            { uint16_t* wr16 = d_router_f16 + (size_t)il * 257ULL * 2048ULL; int K = 2048;
              void* a[] = { &wr16, &d_p_cur_f16, &d_p_router, &d_p_sh_gate, &K, &B };
              hip.hipModuleLaunchKernel(fp_wmma_router, 5, gB128, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* a0[] = { &d_p_moe_grp }; hip.hipModuleLaunchKernel(fp_moe_sort_zero, 1, 1, 1, 256, 1, 1, 0, stream, a0, nullptr); }
            { void* a1[] = { &d_p_router, &d_p_moe_grp, &B }; hip.hipModuleLaunchKernel(fp_moe_topk8_hist, B, 1, 1, 32, 1, 1, 0, stream, a1, nullptr); }
            { void* a2[] = { &d_p_moe_grp }; hip.hipModuleLaunchKernel(fp_moe_prefix_sum, 1, 1, 1, 256, 1, 1, 0, stream, a2, nullptr); }
            { void* a3[] = { &d_p_moe_grp, &B }; hip.hipModuleLaunchKernel(fp_moe_scatter, (B * 8 + 255) / 256, 1, 1, 256, 1, 1, 0, stream, a3, nullptr); }
            launch_wmma_q8(L.ffn_gate_shexp, d_p_cur_f16, d_p_shexp_g, nullptr, nullptr, 512, 2048, 512, 0);
            launch_wmma_q8(L.ffn_up_shexp,   d_p_cur_f16, d_p_shexp_u, nullptr, nullptr, 512, 2048, 512, 0);
            { int n_sh = B * 512;
              void* a[] = { &d_p_shexp_g, &d_p_shexp_u, &d_p_shexp_f16, &n_sh };
              hip.hipModuleLaunchKernel(fp_silu_mul_f16, (n_sh + 255) / 256, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* wg = L.ffn_gate_exps.ptr; void* wu = L.ffn_up_exps.ptr; int dm = 2048, fd = 512;
              hipFunction_t fgu = (L.ffn_gate_exps.type == GgmlType::Q4_K) ? fp_moe_gu_q4k : fp_moe_gu_q5k;
              void* a[] = { &wg, &wu, &d_p_cur_f16, &d_p_moe_grp, &d_p_moe_mid_f16, &dm, &fd };
              hip.hipModuleLaunchKernel(fgu, 8, 256, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* wd = L.ffn_down_exps.ptr; int fd = 512, dm = 2048;
              hipFunction_t fdn = (L.ffn_down_exps.type == GgmlType::Q4_K) ? fp_moe_dn_q4k
                                : ((L.ffn_down_exps.type == GgmlType::Q5_K) ? fp_moe_dn_q5k : fp_moe_dn_q6k);
              void* a[] = { &wd, &d_p_moe_mid_f16, &d_p_moe_grp, &d_p_slot_out, &fd, &dm };
              hip.hipModuleLaunchKernel(fdn, 32, 256, 1, 256, 1, 1, 0, stream, a, nullptr); }
            launch_wmma_q8(L.ffn_down_shexp, d_p_shexp_f16, d_p_cur, nullptr, nullptr, 2048, 512, 2048, 0);
            { int dm = 2048;
              void* a[] = { &d_p_slot_out, &d_p_cur, &d_p_sh_gate, &d_p_lo_inj, &d_p_res_hc, &dm, &B };
              hip.hipModuleLaunchKernel(fp_moe_sum_hc, 8, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
        }

        // 4. Batched WMMA blk.40 KV + Indexer K sync
        if (sync_mtp && mtp.present) {
            int skip_first = (pos0 == 0 && !have_prev_h) ? 1 : 0;
            int B_mtp = B - skip_first;
            if (B_mtp > 0) {
                int pos0_mtp = pos0 + skip_first - 1;
                int gBm = (B_mtp + 63) / 64;
                int gBm128 = (B_mtp + 127) / 128;
                float* prev_h = d_h_pool + (size_t)MAX_VERIFY_B * 8192ULL;
                { void* te = tok_embd.ptr; void* en = mtp.enorm.ptr; void* hn = mtp.hnorm.ptr;
                  void* a[] = { &te, &en, &hn, &prev_h, &d_p_res_hc, &d_p_toks, &d_p_mtp_eh_f16, &B, &skip_first, &eps };
                  hip.hipModuleLaunchKernel(fp_mtp_prep_eh, 2, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
                uint16_t* eh_ptr = d_p_mtp_eh_f16 + (skip_first ? 4ULL * 4096ULL : 0ULL);
                { void* weh = mtp.eh_proj.ptr; int M = 2048, K = 4096, Be = B_mtp * 4, mode = 0;
                  void* a[] = { &weh, &eh_ptr, &d_p_mtp_res_hc, &null_ptr, &M, &K, &Be, &mode };
                  hip.hipModuleLaunchKernel(fp_wmma_q5k, 32, (Be + 127) / 128, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* wn = mtp.hc_attn_norm.ptr; int dim = 2048, hc = 4;
                  void* a[] = { &d_p_mtp_res_hc, &wn, &null_ptr, &d_p_xn_f16, &dim, &hc, &B_mtp, &eps };
                  hip.hipModuleLaunchKernel(fp_rms_f16, 4, B_mtp, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* wd = mtp.hc_attn_down_inject.ptr; int M = 260, K = 8192, mode = 1;
                  void* a[] = { &wd, &d_p_xn_f16, &d_p_lo_inj, &d_p_lo_f16, &M, &K, &B_mtp, &mode };
                  hip.hipModuleLaunchKernel(fp_wmma_q5k, 5, gBm128, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* wu = mtp.hc_attn_up.ptr; int dim = 2048;
                  void* a[] = { &wu, &d_p_lo_f16, &d_p_xn_f16, &d_p_cur_f16, &dim, &B_mtp };
                  hip.hipModuleLaunchKernel(fp_wmma_hc_up_q5k, 32, gBm, 1, 256, 1, 1, 0, stream, a, nullptr); }

                uint16_t* kc = static_cast<uint16_t*>(d_mtp_k_cache);
                uint16_t* vc = static_cast<uint16_t*>(d_mtp_v_cache);
                uint16_t* ir = static_cast<uint16_t*>(d_mtp_idx_raw);
                uint16_t* ip = static_cast<uint16_t*>(d_mtp_idx_pool);
                { void* wk = mtp.idx_k_proj.ptr; int M = 128, K = 2048;
                  void* a[] = { &wk, &d_p_cur_f16, &d_p_idx_k, &M, &K, &B_mtp };
                  hip.hipModuleLaunchKernel(fp_wmma_bf16, 2, gBm128, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_p_idx_k, &ir, &pos0_mtp, &B_mtp };
                  hip.hipModuleLaunchKernel(fp_idx_k_raw, B_mtp, 1, 1, 32, 1, 1, 0, stream, a, nullptr); }
                { int fp0 = pos0_mtp >> 2, np_new = ((pos0_mtp + B_mtp) >> 2) - fp0;
                  if (np_new > 0) {
                      void* ikn = mtp.idx_k_norm.ptr;
                      void* a[] = { &ir, &ikn, &ip, &fp0, &np_new, &rb, &eps };
                      hip.hipModuleLaunchKernel(fp_idx_k_build, np_new, 1, 1, 32, 1, 1, 0, stream, a, nullptr);
                  }
                }
                { void* wk = mtp.attn_k.ptr; int M = 512, K = 2048, mode = 0;
                  void* a[] = { &wk, &d_p_cur_f16, &d_p_k, &null_ptr, &M, &K, &B_mtp, &mode };
                  hip.hipModuleLaunchKernel(fp_wmma_q5k, 8, gBm128, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* wv = mtp.attn_v.ptr; int M = 512, K = 2048, mode = 0;
                  void* a[] = { &wv, &d_p_cur_f16, &d_p_v, &null_ptr, &M, &K, &B_mtp, &mode };
                  hip.hipModuleLaunchKernel(fp_wmma_q5k, 8, gBm128, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* kn = mtp.attn_k_norm.ptr; int q8 = kv_q8 ? 1 : 0;
                  void* a[] = { &d_p_k, &d_p_v, &kn, &kc, &vc, &pos0_mtp, &B_mtp, &rb, &eps, &q8 };
                  hip.hipModuleLaunchKernel(fp_attn_kv_store, 2, B_mtp, 1, 32, 1, 1, 0, stream, a, nullptr); }
            }
        }

        // 5. Save h[pos0 + B - 1] into d_h_pool[MAX_VERIFY_B] so next WMMA chunk or final verify_exec has exact prev_h!
        hip.check_hip(hip.hipMemcpyAsync(d_h_pool + (size_t)MAX_VERIFY_B * 8192ULL,
                                         d_p_res_hc + (size_t)(B - 1) * 8192ULL,
                                         8192 * sizeof(float), hipMemcpyDeviceToDevice, stream), "p save prev h");
        hip.check_hip(hip.hipStreamSynchronize(stream), "p chunk sync");
    }

    // Phase 4B: Rollback-Safe B <= 64 WMMA Speculative Verify for Long Prompt-Lookup Hits!
    // Verifies 20..64 draft tokens in ONE pass (~105-132 ms -> up to 480 tok/s!) with 100% exact Q6_K 248K-vocab logits!
    void run_verify_wmma_spec(const int32_t* toks, int B, int pos0, bool need_topk64) {
        ensure_prefill_buffers();
        const int gB = (B + 63) / 64;
        const int gB128 = (B + 127) / 128;
        float eps = hp.rms_eps;
        float rb = hp.rope_freq_base;
        const bool any_sparse = (((pos0 + B) >> 2) > 512);
        void* null_ptr = nullptr;

        // 0. Fast ~0.30 ms DtoD snapshot of GDN/PLE state for zero-cost rollback if n_acc < B!
        size_t gdn_state_bytes = (size_t)n_recr_layers * 32ULL * 128ULL * 128ULL * sizeof(float);
        size_t gdn_conv_bytes  = (size_t)n_recr_layers * 3ULL * 8192ULL * sizeof(float);
        hip.check_hip(hip.hipMemcpyAsync(d_p_bak_gdn_state, d_gdn_state, gdn_state_bytes, hipMemcpyDeviceToDevice, stream), "bak gdn");
        hip.check_hip(hip.hipMemcpyAsync(d_p_bak_gdn_conv,  d_gdn_conv,  gdn_conv_bytes,  hipMemcpyDeviceToDevice, stream), "bak conv");
        hip.check_hip(hip.hipMemcpyAsync(d_p_bak_ple_conv,  d_ple_conv_hist, 9ULL * 8192ULL * sizeof(float), hipMemcpyDeviceToDevice, stream), "bak ple");

        // 1. Copy toks + Engram PLE lookups (read-only on token_history!)
        hip.check_hip(hip.hipMemcpyAsync(d_p_toks, toks, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream), "sp toks");
        if (engram.table_base) {
            size_t hist_n = token_history.size();
            int32_t hp1 = (hist_n >= 1) ? token_history[hist_n - 1] : -1;
            int32_t hp2 = (hist_n >= 2) ? token_history[hist_n - 2] : -1;
            engram.lookup_batch(toks, B, hp1, hp2, h_p_ple_f32);
            int n_ple = B * 2048;
            void* a[] = { &d_p_ple_f32, &d_p_ple_f16, &n_ple };
            hip.check_hip(hip.hipModuleLaunchKernel(fp_f32_to_f16, (n_ple + 255) / 256, 1, 1, 256, 1, 1, 0, stream, a, nullptr), "sp ple f16");
        }

        // 2. Embed IQ4_NL -> d_p_res_hc
        { void* te = tok_embd.ptr; int d = 2048, hc = 4; void* a[] = { &te, &d_p_toks, &d_p_res_hc, &d, &hc, &B };
          hip.hipModuleLaunchKernel(fp_embed, 8, B, 1, 256, 1, 1, 0, stream, a, nullptr); }

        auto launch_wmma_q8 = [&](const DeviceTensor& Wt, uint16_t* X, float* Y, uint16_t* Yf16, float* lo_inj,
                                  int M, int K, int out_stride, int mode) {
            void* W = Wt.ptr;
            void* a[] = { &W, &X, &Y, &Yf16, &lo_inj, &M, &K, &B, &out_stride, &mode };
            if (M >= 4096 && mode == 0) {
                hip.hipModuleLaunchKernel(fp_wmma_q8, (M + 127) / 128, gB128, 1, 256, 1, 1, 0, stream, a, nullptr);
            } else {
                hip.hipModuleLaunchKernel(fp_wmma_q8_m64, (M + 63) / 64, gB128, 1, 256, 1, 1, 0, stream, a, nullptr);
            }
        };
        auto launch_hc_mix = [&](const DeviceTensor& wn, const DeviceTensor& wd, const DeviceTensor& wu, int down_rows = 260) {
            int dim = 2048, hc = 4, K_dn = 8192;
            void* pwn = wn.ptr; void* pwd = wd.ptr; void* pwu = wu.ptr;
            { void* a[] = { &d_p_res_hc, &pwn, &null_ptr, &d_p_xn_f16, &dim, &hc, &B, &eps };
              hip.hipModuleLaunchKernel(fp_rms_f16, 4, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
            if (down_rows == 260) {
                int M_dn = 260;
                { void* a[] = { &pwd, &d_p_xn_f16, &d_p_splitk_buf, &M_dn, &K_dn, &B };
                  hip.hipModuleLaunchKernel(fp_wmma_hc_down_sk, 5, gB128, 4, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_p_splitk_buf, &d_p_lo_inj, &d_p_lo_f16, &B };
                  hip.hipModuleLaunchKernel(fp_hc_down_red, B, 1, 1, 288, 1, 1, 0, stream, a, nullptr); }
            } else {
                launch_wmma_q8(wd, d_p_xn_f16, d_p_lo_inj, d_p_lo_f16, nullptr, down_rows, 8192, 260, 1);
            }
            { void* a[] = { &pwu, &d_p_lo_f16, &d_p_xn_f16, &null_ptr, &d_p_cur_f16, &dim, &B };
              hip.hipModuleLaunchKernel(fp_wmma_hc_up_q8, 32, gB, 1, 256, 1, 1, 0, stream, a, nullptr); }
        };

        // 3. 40 Trunk Layers (saving per-layer GDN pend buffers for exact O(1) rollback!)
        for (int il = 0; il < hp.n_layer; ++il) {
            const auto& L = layers[il];
            if (L.is_ple && engram.table_base) {
                int K = 2048, Mk = 8192, Mv = 2048, dim = 2048, hc = 4, hd = 8192;
                void* wk = L.ple_key.ptr; void* wv = L.ple_value.ptr;
                void* wnk = L.ple_norm_key.ptr; void* wnq = L.ple_norm_query.ptr; void* wnc = L.ple_norm_conv.ptr; void* cw = L.ple_conv1d.ptr;
                { void* a[] = { &wk, &d_p_ple_f16, &d_p_ple_key, &Mk, &K, &B }; hip.hipModuleLaunchKernel(fp_wmma_bf16, 128, gB128, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &wv, &d_p_ple_f16, &d_p_ple_val, &Mv, &K, &B }; hip.hipModuleLaunchKernel(fp_wmma_bf16, 32,  gB128, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_p_ple_key, &wnk, &d_p_ple_key_n, &null_ptr, &dim, &hc, &B, &eps }; hip.hipModuleLaunchKernel(fp_rms_f16, 4, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_p_res_hc,  &wnq, &d_p_ple_qry_n, &null_ptr, &dim, &hc, &B, &eps }; hip.hipModuleLaunchKernel(fp_rms_f16, 4, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_p_ple_key_n, &d_p_ple_qry_n, &d_p_ple_val, &d_p_ple_gated, &dim, &hc, &B }; hip.hipModuleLaunchKernel(fp_ple_gv, 4, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_p_ple_gated, &wnc, &d_p_ple_normed, &null_ptr, &dim, &hc, &B, &eps }; hip.hipModuleLaunchKernel(fp_rms_f16, 4, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_p_res_hc, &d_p_ple_gated, &d_p_ple_normed, &d_ple_conv_hist, &cw, &B, &hd }; hip.hipModuleLaunchKernel(fp_ple_conv, 32, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_ple_conv_hist, &d_p_ple_normed, &B, &hd }; hip.hipModuleLaunchKernel(fp_ple_conv_commit, 32, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
            }

            launch_hc_mix(L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up);

            if (L.is_recr) {
                int ri = layer_to_recr_idx[il];
                launch_wmma_q8(L.attn_qkv_gate,  d_p_cur_f16, d_p_qkvz, nullptr, nullptr, 12288, 2048, 12288, 0);
                launch_wmma_q8(L.ssm_beta_alpha, d_p_cur_f16, d_p_ba,   nullptr, nullptr, 64,    2048, 64,    0);
                float* l_conv_st = static_cast<float*>(d_gdn_conv)  + (size_t)ri * 3ULL * 8192ULL;
                float* l_state   = static_cast<float*>(d_gdn_state) + (size_t)ri * 32ULL * 128ULL * 128ULL;
                uint16_t* s_co = d_p_spec_conv_out + (size_t)ri * SPEC_WMMA_MAX_B * 8192ULL;
                float* s_qkv  = d_p_spec_qkv      + (size_t)ri * SPEC_WMMA_MAX_B * 8192ULL;
                float* s_g    = d_p_spec_g        + (size_t)ri * SPEC_WMMA_MAX_B * 32ULL;
                float* s_beta = d_p_spec_beta     + (size_t)ri * SPEC_WMMA_MAX_B * 32ULL;
                { void* cw = L.ssm_conv1d.ptr; void* dtb = L.ssm_dt_bias.ptr; void* sa = L.ssm_a.ptr;
                  void* a[] = { &d_p_qkvz, &l_conv_st, &cw, &d_p_ba, &dtb, &sa, &s_co, &s_beta, &s_g, &s_qkv, &B, &eps };
                  hip.hipModuleLaunchKernel(fp_gdn_conv, 64, B, 1, 32, 1, 1, 0, stream, a, nullptr); }
                { int qs = 12288; void* a[] = { &d_p_qkvz, &l_conv_st, &B, &qs };
                  hip.hipModuleLaunchKernel(fp_gdn_conv_commit, 32, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &s_co, &s_g, &s_beta, &l_state, &d_p_gdn_out, &B };
                  hip.hipModuleLaunchKernel(fp_gdn_step, 32, 4, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* sn = L.ssm_norm.ptr;
                  void* a[] = { &d_p_gdn_out, &sn, &d_p_qkvz, &d_p_gdn_f16, &B, &eps };
                  hip.hipModuleLaunchKernel(fp_gdn_norm_f16, 32, B, 1, 32, 1, 1, 0, stream, a, nullptr); }
                launch_wmma_q8(L.ssm_out, d_p_gdn_f16, d_p_res_hc, nullptr, d_p_lo_inj, 2048, 4096, 2048, 2);
            } else {
                int ai = layer_to_attn_idx[il];
                uint16_t* kc = static_cast<uint16_t*>(d_k_cache)    + (size_t)ai * (size_t)max_ctx * kv_tok_u16();
                uint16_t* vc = static_cast<uint16_t*>(d_v_cache)    + (size_t)ai * (size_t)max_ctx * kv_tok_u16();
                uint16_t* ir = static_cast<uint16_t*>(d_idx_k_raw)  + (size_t)ai * max_ctx * 128ULL;
                uint16_t* ip = static_cast<uint16_t*>(d_idx_k_pool) + (size_t)ai * (max_ctx / 4 + 1) * 128ULL;
                { void* wk = L.idx_k_proj.ptr; int M = 128, K = 2048; void* a[] = { &wk, &d_p_cur_f16, &d_p_idx_k, &M, &K, &B };
                  hip.hipModuleLaunchKernel(fp_wmma_bf16, 2, gB128, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &d_p_idx_k, &ir, &pos0, &B };
                  hip.hipModuleLaunchKernel(fp_idx_k_raw, B, 1, 1, 32, 1, 1, 0, stream, a, nullptr); }
                { int fp0 = pos0 >> 2, np_new = ((pos0 + B) >> 2) - fp0;
                  if (np_new > 0) {
                      void* ikn = L.idx_k_norm.ptr;
                      void* a[] = { &ir, &ikn, &ip, &fp0, &np_new, &rb, &eps };
                      hip.hipModuleLaunchKernel(fp_idx_k_build, np_new, 1, 1, 32, 1, 1, 0, stream, a, nullptr);
                  }
                }
                if (any_sparse) {
                    { void* wq = L.idx_q_proj.ptr; int M = 512, K = 2048; void* a[] = { &wq, &d_p_cur_f16, &d_p_idx_q, &M, &K, &B };
                      hip.hipModuleLaunchKernel(fp_wmma_bf16, 8, gB128, 1, 256, 1, 1, 0, stream, a, nullptr); }
                    { void* iqn = L.idx_q_norm.ptr; void* a[] = { &d_p_idx_q, &iqn, &pos0, &B, &rb, &eps };
                      hip.hipModuleLaunchKernel(fp_idx_q_nr, 4, B, 1, 32, 1, 1, 0, stream, a, nullptr); }
                    { int np_max = (pos0 + B) >> 2;
                      void* a[] = { &d_p_idx_q, &ip, &d_p_idx_scores, &pos0, &B, &score_stride };
                      hip.hipModuleLaunchKernel(fp_idx_score, (np_max + 31) / 32, (B + 15) / 16, 1, 128, 1, 1, 0, stream, a, nullptr); }
                    { void* a[] = { &d_p_idx_scores, &d_p_idx_top, &pos0, &B, &score_stride };
                      hip.hipModuleLaunchKernel(fp_idx_top512, B, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
                }
                launch_wmma_q8(L.attn_q, d_p_cur_f16, d_p_q_full, nullptr, nullptr, 8192, 2048, 8192, 0);
                launch_wmma_q8(L.attn_k, d_p_cur_f16, d_p_k,      nullptr, nullptr, 512,  2048, 512,  0);
                launch_wmma_q8(L.attn_v, d_p_cur_f16, d_p_v,      nullptr, nullptr, 512,  2048, 512,  0);
                { void* qn = L.attn_q_norm.ptr; void* a[] = { &d_p_q_full, &qn, &d_p_q, &d_p_q_gate, &pos0, &B, &rb, &eps };
                  hip.hipModuleLaunchKernel(fp_attn_q_nr, 16, B, 1, 32, 1, 1, 0, stream, a, nullptr); }
                { void* kn = L.attn_k_norm.ptr; int q8 = kv_q8 ? 1 : 0; void* a[] = { &d_p_k, &d_p_v, &kn, &kc, &vc, &pos0, &B, &rb, &eps, &q8 };
                  hip.hipModuleLaunchKernel(fp_attn_kv_store, 2, B, 1, 32, 1, 1, 0, stream, a, nullptr); }
                { int q8 = kv_q8 ? 1 : 0;
                  void* a[] = { &d_p_q, &d_p_q_gate, &kc, &vc, &d_p_idx_top, &d_p_attn_f16, &pos0, &B, &q8 };
                  hip.hipModuleLaunchKernel(kv_q8 ? fp_sparse_gqa_q8 : fp_sparse_gqa_f16, 2, (B + 3) / 4, 1, 256, 1, 1, 0, stream, a, nullptr); }
                launch_wmma_q8(L.attn_o, d_p_attn_f16, d_p_res_hc, nullptr, d_p_lo_inj, 2048, 4096, 2048, 2);
            }

            launch_hc_mix(L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up);
            { uint16_t* wr16 = d_router_f16 + (size_t)il * 257ULL * 2048ULL; int K = 2048;
              void* a[] = { &wr16, &d_p_cur_f16, &d_p_router, &d_p_sh_gate, &K, &B };
              hip.hipModuleLaunchKernel(fp_wmma_router, 5, gB128, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* a0[] = { &d_p_moe_grp }; hip.hipModuleLaunchKernel(fp_moe_sort_zero, 1, 1, 1, 256, 1, 1, 0, stream, a0, nullptr); }
            { void* a1[] = { &d_p_router, &d_p_moe_grp, &B }; hip.hipModuleLaunchKernel(fp_moe_topk8_hist, B, 1, 1, 32, 1, 1, 0, stream, a1, nullptr); }
            { void* a2[] = { &d_p_moe_grp }; hip.hipModuleLaunchKernel(fp_moe_prefix_sum, 1, 1, 1, 256, 1, 1, 0, stream, a2, nullptr); }
            { void* a3[] = { &d_p_moe_grp, &B }; hip.hipModuleLaunchKernel(fp_moe_scatter, (B * 8 + 255) / 256, 1, 1, 256, 1, 1, 0, stream, a3, nullptr); }
            launch_wmma_q8(L.ffn_gate_shexp, d_p_cur_f16, d_p_shexp_g, nullptr, nullptr, 512, 2048, 512, 0);
            launch_wmma_q8(L.ffn_up_shexp,   d_p_cur_f16, d_p_shexp_u, nullptr, nullptr, 512, 2048, 512, 0);
            { int n_sh = B * 512; void* a[] = { &d_p_shexp_g, &d_p_shexp_u, &d_p_shexp_f16, &n_sh };
              hip.hipModuleLaunchKernel(fp_silu_mul_f16, (n_sh + 255) / 256, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* wg = L.ffn_gate_exps.ptr; void* wu = L.ffn_up_exps.ptr; int dm = 2048, fd = 512;
              hipFunction_t fgu = (L.ffn_gate_exps.type == GgmlType::Q4_K) ? fp_moe_gu_q4k : fp_moe_gu_q5k;
              void* a[] = { &wg, &wu, &d_p_cur_f16, &d_p_moe_grp, &d_p_moe_mid_f16, &dm, &fd };
              hip.hipModuleLaunchKernel(fgu, 8, 256, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* wd = L.ffn_down_exps.ptr; int fd = 512, dm = 2048;
              hipFunction_t fdn = (L.ffn_down_exps.type == GgmlType::Q4_K) ? fp_moe_dn_q4k
                                : ((L.ffn_down_exps.type == GgmlType::Q5_K) ? fp_moe_dn_q5k : fp_moe_dn_q6k);
              void* a[] = { &wd, &d_p_moe_mid_f16, &d_p_moe_grp, &d_p_slot_out, &fd, &dm };
              hip.hipModuleLaunchKernel(fdn, 32, 256, 1, 256, 1, 1, 0, stream, a, nullptr); }
            launch_wmma_q8(L.ffn_down_shexp, d_p_shexp_f16, d_p_cur, nullptr, nullptr, 2048, 512, 2048, 0);
            { int dm = 2048; void* a[] = { &d_p_slot_out, &d_p_cur, &d_p_sh_gate, &d_p_lo_inj, &d_p_res_hc, &dm, &B };
              hip.hipModuleLaunchKernel(fp_moe_sum_hc, 8, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
        }

        // 4. Output HC mix + Exact Q6_K WMMA LM Head (reads 417 MB ONCE for all B<=64 tokens -> ~2 ms!)
        launch_hc_mix(output_hc_norm, output_hc_down, output_hc_up, 256);
        int K_lm = 2048, V = hp.vocab_size;
        { void* wo = output_w.ptr; void* a[] = { &wo, &d_p_cur_f16, &d_p_logits, &K_lm, &V, &B };
          hip.hipModuleLaunchKernel(fp_wmma_lmhead_q6k, (V + 63) / 64, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
        if (!need_topk64) {
            int nb = 128;
            { void* a[] = { &d_p_logits, &d_p_am_vals, &d_p_am_ids, &V, &B };
              hip.hipModuleLaunchKernel(fp_am1_p, nb, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* a[] = { &d_p_am_vals, &d_p_am_ids, &d_p_verify_toks, &nb, &B };
              hip.hipModuleLaunchKernel(fp_am2_p, B, 1, 1, 128, 1, 1, 0, stream, a, nullptr); }
        } else {
            { void* a[] = { &d_p_logits, &d_p_topk_cvals, &d_p_topk_cids, &V, &B };
              hip.hipModuleLaunchKernel(fp_tk1_p, 64, B, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* a[] = { &d_p_topk_cvals, &d_p_topk_cids, &d_p_topk_vals, &d_p_topk_ids, &B };
              hip.hipModuleLaunchKernel(fp_tk2_p, B, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
        }
        hip.check_hip(hip.hipStreamSynchronize(stream), "sp verify sync");
    }

    // Commits n_acc (1..B) accepted tokens after run_verify_wmma_spec:
    // - If n_acc == B: ZERO GDN/PLE work (already committed in-place!)
    // - If n_acc < B : restores 0.3 ms backup + advances ONLY n_acc steps from saved GDN/PLE buffers (~1.5 ms!)
    // - Syncs blk.40 KV for n_acc tokens (~0.4 ms) and places h[pos0+n_acc-1] in d_h_pool[0]!
    void commit_wmma_spec(const int32_t* toks, int B, int n_acc, int pos0, int prev_h_slot, bool sync_mtp) {
        if (prev_h_slot != MAX_VERIFY_B) {
            hip.check_hip(hip.hipMemcpyAsync(d_h_pool + (size_t)MAX_VERIFY_B * 8192ULL,
                                             d_h_pool + (size_t)prev_h_slot * 8192ULL,
                                             8192 * sizeof(float), hipMemcpyDeviceToDevice, stream), "sp save prev h");
        }
        if (n_acc < B) {
            size_t gdn_state_bytes = (size_t)n_recr_layers * 32ULL * 128ULL * 128ULL * sizeof(float);
            size_t gdn_conv_bytes  = (size_t)n_recr_layers * 3ULL * 8192ULL * sizeof(float);
            hip.check_hip(hip.hipMemcpyAsync(d_gdn_state, d_p_bak_gdn_state, gdn_state_bytes, hipMemcpyDeviceToDevice, stream), "rest bak gdn");
            hip.check_hip(hip.hipMemcpyAsync(d_gdn_conv,  d_p_bak_gdn_conv,  gdn_conv_bytes,  hipMemcpyDeviceToDevice, stream), "rest bak conv");
            hip.check_hip(hip.hipMemcpyAsync(d_ple_conv_hist, d_p_bak_ple_conv, 9ULL * 8192ULL * sizeof(float), hipMemcpyDeviceToDevice, stream), "rest bak ple");
            for (int ri = 0; ri < n_recr_layers; ++ri) {
                float* l_conv_st = static_cast<float*>(d_gdn_conv)  + (size_t)ri * 3ULL * 8192ULL;
                float* l_state   = static_cast<float*>(d_gdn_state) + (size_t)ri * 32ULL * 128ULL * 128ULL;
                uint16_t* s_co = d_p_spec_conv_out + (size_t)ri * SPEC_WMMA_MAX_B * 8192ULL;
                float* s_qkv  = d_p_spec_qkv      + (size_t)ri * SPEC_WMMA_MAX_B * 8192ULL;
                float* s_g    = d_p_spec_g        + (size_t)ri * SPEC_WMMA_MAX_B * 32ULL;
                float* s_beta = d_p_spec_beta     + (size_t)ri * SPEC_WMMA_MAX_B * 32ULL;
                int qs = 8192;
                { void* a[] = { &s_qkv, &l_conv_st, &n_acc, &qs };
                  hip.hipModuleLaunchKernel(fp_gdn_conv_commit, 32, 1, 1, 256, 1, 1, 0, stream, a, nullptr); }
                { void* a[] = { &s_co, &s_g, &s_beta, &l_state, &d_p_gdn_out, &n_acc };
                  hip.hipModuleLaunchKernel(fp_gdn_step, 32, 4, 1, 256, 1, 1, 0, stream, a, nullptr); }
            }
            if (engram.table_base) {
                int hd = 8192;
                void* a[] = { &d_ple_conv_hist, &d_p_ple_normed, &n_acc, &hd };
                hip.hipModuleLaunchKernel(fp_ple_conv_commit, 32, 1, 1, 256, 1, 1, 0, stream, a, nullptr);
            }
        }
        if (sync_mtp && mtp.present && n_acc > 0) {
            float eps = hp.rms_eps, rb = hp.rope_freq_base;
            void* null_ptr = nullptr;
            int skip_first = (pos0 == 0) ? 1 : 0;
            int B_mtp = n_acc - skip_first;
            if (B_mtp > 0) {
            int pos0_mtp = pos0 + skip_first - 1;
            int gBm = (B_mtp + 63) / 64, gBm128 = (B_mtp + 127) / 128;
            float* prev_h = d_h_pool + (size_t)MAX_VERIFY_B * 8192ULL;
            { void* te = tok_embd.ptr; void* en = mtp.enorm.ptr; void* hn = mtp.hnorm.ptr;
              void* a[] = { &te, &en, &hn, &prev_h, &d_p_res_hc, &d_p_toks, &d_p_mtp_eh_f16, &n_acc, &skip_first, &eps };
              hip.hipModuleLaunchKernel(fp_mtp_prep_eh, 2, n_acc, 1, 256, 1, 1, 0, stream, a, nullptr); }
            uint16_t* eh_ptr = d_p_mtp_eh_f16 + (skip_first ? 4ULL * 4096ULL : 0ULL);
            { void* weh = mtp.eh_proj.ptr; int M = 2048, K = 4096, Be = B_mtp * 4, mode = 0;
              void* a[] = { &weh, &eh_ptr, &d_p_mtp_res_hc, &null_ptr, &M, &K, &Be, &mode };
              hip.hipModuleLaunchKernel(fp_wmma_q5k, 32, (Be + 127) / 128, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* wn = mtp.hc_attn_norm.ptr; int dim = 2048, hc = 4;
              void* a[] = { &d_p_mtp_res_hc, &wn, &null_ptr, &d_p_xn_f16, &dim, &hc, &B_mtp, &eps };
              hip.hipModuleLaunchKernel(fp_rms_f16, 4, B_mtp, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* wd = mtp.hc_attn_down_inject.ptr; int M = 260, K = 8192, mode = 1;
              void* a[] = { &wd, &d_p_xn_f16, &d_p_lo_inj, &d_p_lo_f16, &M, &K, &B_mtp, &mode };
              hip.hipModuleLaunchKernel(fp_wmma_q5k, 5, gBm128, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* wu = mtp.hc_attn_up.ptr; int dim = 2048;
              void* a[] = { &wu, &d_p_lo_f16, &d_p_xn_f16, &d_p_cur_f16, &dim, &B_mtp };
              hip.hipModuleLaunchKernel(fp_wmma_hc_up_q5k, 32, gBm, 1, 256, 1, 1, 0, stream, a, nullptr); }
            uint16_t* kc = static_cast<uint16_t*>(d_mtp_k_cache);
            uint16_t* vc = static_cast<uint16_t*>(d_mtp_v_cache);
            uint16_t* ir = static_cast<uint16_t*>(d_mtp_idx_raw);
            uint16_t* ip = static_cast<uint16_t*>(d_mtp_idx_pool);
            { void* wk = mtp.idx_k_proj.ptr; int M = 128, K = 2048;
              void* a[] = { &wk, &d_p_cur_f16, &d_p_idx_k, &M, &K, &B_mtp };
              hip.hipModuleLaunchKernel(fp_wmma_bf16, 2, gBm128, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* a[] = { &d_p_idx_k, &ir, &pos0_mtp, &B_mtp };
              hip.hipModuleLaunchKernel(fp_idx_k_raw, B_mtp, 1, 1, 32, 1, 1, 0, stream, a, nullptr); }
            { int fp0 = pos0_mtp >> 2, np_new = ((pos0_mtp + B_mtp) >> 2) - fp0;
              if (np_new > 0) {
                  void* ikn = mtp.idx_k_norm.ptr;
                  void* a[] = { &ir, &ikn, &ip, &fp0, &np_new, &rb, &eps };
                  hip.hipModuleLaunchKernel(fp_idx_k_build, np_new, 1, 1, 32, 1, 1, 0, stream, a, nullptr);
              }
            }
            { void* wk = mtp.attn_k.ptr; int M = 512, K = 2048, mode = 0;
              void* a[] = { &wk, &d_p_cur_f16, &d_p_k, &null_ptr, &M, &K, &B_mtp, &mode };
              hip.hipModuleLaunchKernel(fp_wmma_q5k, 8, gBm128, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* wv = mtp.attn_v.ptr; int M = 512, K = 2048, mode = 0;
              void* a[] = { &wv, &d_p_cur_f16, &d_p_v, &null_ptr, &M, &K, &B_mtp, &mode };
              hip.hipModuleLaunchKernel(fp_wmma_q5k, 8, gBm128, 1, 256, 1, 1, 0, stream, a, nullptr); }
            { void* kn = mtp.attn_k_norm.ptr; int q8 = kv_q8 ? 1 : 0;
              void* a[] = { &d_p_k, &d_p_v, &kn, &kc, &vc, &pos0_mtp, &B_mtp, &rb, &eps, &q8 };
              hip.hipModuleLaunchKernel(fp_attn_kv_store, 2, B_mtp, 1, 32, 1, 1, 0, stream, a, nullptr); }
            }
        }
        // Leave h[pos0 + n_acc - 1] in d_h_pool[0] (cur_h_slot = 0)!
        hip.check_hip(hip.hipMemcpyAsync(d_h_pool, d_p_res_hc + (size_t)(n_acc - 1) * 8192ULL,
                                         8192 * sizeof(float), hipMemcpyDeviceToDevice, stream), "sp copy last h");
        invalidate_diverged_snapshots(pos0);
        for (int t = 0; t < n_acc; ++t) {
            token_history.push_back(toks[t]);
            kv_tokens.push_back(toks[t]);
        }
    }

    // Full prefill of prompt tokens: uses B<=256 RDNA 3.5 WMMA for bulk chunks, then exact B<=8 verify_exec for final chunk!
    // Returns (next_tok, h_slot_of_last_prompt_token) and sets `pos = prompt.size()`.
    struct PrefillResult { int32_t next_tok; int last_h_slot; };

    PrefillResult prefill(const std::vector<int32_t>& prompt, int& pos, bool sync_mtp,
                          bool have_prev_h = false, int start_off = 0,
                          const std::vector<int>* checkpoints = nullptr,
                          const std::function<bool()>& is_cancelled = nullptr) {
        int n = (int)prompt.size();
        int last_slot = MAX_VERIFY_B; // if start_off == n (100% cache hit), h[pos-1] is in MAX_VERIFY_B!
        int32_t next_tok = 0;
        int off = start_off;
        size_t cp_idx = 0;
        if (checkpoints) {
            while (cp_idx < checkpoints->size() && (*checkpoints)[cp_idx] <= start_off) ++cp_idx;
        }
        int last_auto_cp = start_off;

        // Bulk WMMA prefill chunks (leaves final 1..8 tokens for exact Q6_K verify_exec!)
        while (use_wmma_prefill && (n - off) >= 24) {
            if (is_cancelled && is_cancelled()) return { 0, last_slot };
            int B = std::min(PREFILL_MAX_B, n - off - 1);
            bool hit_cp = false;
            if (checkpoints && cp_idx < checkpoints->size()) {
                int cp = (*checkpoints)[cp_idx];
                // Land right on message/system-prompt <|im_end|> boundary even when final user query is short!
                if (cp > off && cp <= off + B && (cp - off) >= 24 && (n - cp) >= 1) {
                    B = cp - off;
                    hit_cp = true;
                }
            }
            run_prefill_wmma_chunk(prompt.data() + off, B, pos, sync_mtp, have_prev_h);
            pos += B;
            off += B;
            have_prev_h = true;
            last_slot = MAX_VERIFY_B;
            if (checkpoints) {
                while (cp_idx < checkpoints->size() && (*checkpoints)[cp_idx] <= off) ++cp_idx;
            }
            if (hit_cp || (snapshots.size() >= 8 && (off - last_auto_cp) >= 2048 && (n - off) >= 256)) {
                save_snapshot(MAX_VERIFY_B, 0, /*save_topk=*/false, 0);
                last_auto_cp = off;
            }
        }

        while (off < n) {
            if (is_cancelled && is_cancelled()) return { 0, last_slot };
            int B = std::min(MAX_VERIFY_B, n - off);
            bool hit_cp = false;
            if (checkpoints && cp_idx < checkpoints->size()) {
                int cp = (*checkpoints)[cp_idx];
                if (cp > off && cp <= off + B && cp < n) {
                    B = cp - off;
                    hit_cp = true;
                }
            }
            bool is_final = (off + B >= n);

            if (sync_mtp && mtp.present && off > start_off && last_slot != MAX_VERIFY_B) {
                hip.check_hip(hip.hipMemcpyAsync(d_h_pool + (size_t)MAX_VERIFY_B * 8192ULL, d_h_pool + (size_t)last_slot * 8192ULL,
                                                 8192 * sizeof(float), hipMemcpyDeviceToDevice, stream), "save prev h");
            }
            run_verify(prompt.data() + off, B, pos, /*with_lm_head=*/is_final);
            commit_accepted(prompt.data() + off, B);
            if (sync_mtp && mtp.present) {
                for (int t = 0; t < B; ++t) {
                    if (off + t == 0 && !have_prev_h) continue; // blk.40 pos i pairs (h[i], e[i+1]); no entry before pos 0!
                    int h_src = (t == 0) ? MAX_VERIFY_B : (t - 1);
                    run_mtp_step(prompt[off + t], pos + t - 1, h_src, false);
                }
            }
            pos += B;
            off += B;
            last_slot = B - 1;
            if (checkpoints) {
                while (cp_idx < checkpoints->size() && (*checkpoints)[cp_idx] <= off) ++cp_idx;
            }
            if (hit_cp && !is_final) {
                save_snapshot(last_slot, 0, /*save_topk=*/false, 0);
            }
            if (is_final) next_tok = h_verify_toks[B - 1];
        }
        hip.check_hip(hip.hipStreamSynchronize(stream), "prefill final sync");
        return { next_tok, last_slot };
    }
};

} // namespace halo
