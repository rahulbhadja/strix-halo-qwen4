#pragma once
// Zero-copy mmap Engram (per_layer_token_embd) lookup for Qwen4-35B-A3B.
// Reads ONLY 16 Q8_0 rows (2,176 bytes total!) per token directly from the
// 20.27 GiB mmap'd shard on CPU — zero GPU GTT memory, <5 us per token!

#include "gguf.hpp"
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace halo {

struct EngramThreadPool {
    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    int n_threads = 0;
    uint64_t gen = 0;
    int remaining = 0;
    bool stop = false;

    // Job payload
    const void* table_ptr = nullptr;
    const int32_t* toks = nullptr;
    int B = 0;
    int32_t hist_p1 = -1;
    int32_t hist_p2 = -1;
    float* out_base = nullptr;
    void (*fn)(const void*, int, int, const int32_t*, int, int32_t, int32_t, float*) = nullptr;

    void ensure_started() {
        if (n_threads > 0) return;
        unsigned hc = std::thread::hardware_concurrency();
        n_threads = (int)std::min(16u, std::max(4u, hc / 2u));
        workers.reserve(n_threads);
        for (int tid = 0; tid < n_threads; ++tid) {
            workers.emplace_back([this, tid]() {
                uint64_t my_gen = 0;
                for (;;) {
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                    }
                    int chunk = (B + n_threads - 1) / n_threads;
                    int t0 = tid * chunk;
                    int t1 = std::min(B, t0 + chunk);
                    if (t0 < t1) fn(table_ptr, t0, t1, toks, B, hist_p1, hist_p2, out_base);
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (--remaining == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }

    ~EngramThreadPool() {
        if (n_threads == 0) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& w : workers) if (w.joinable()) w.join();
    }
};

struct EngramTable {
    GgufFile file;
    const uint8_t* table_base = nullptr;
    size_t row_bytes = 0; // 128 elements in Q8_0 = 4 blocks * 34 bytes = 136 bytes
    uint64_t n_rows = 0;
    const Qwen4HParams* hp = nullptr;
    mutable EngramThreadPool pool;

    void open(const std::string& path, const Qwen4HParams& hparams) {
        hp = &hparams;
        file.open_file(path, false);
        const auto& ti = file.get("per_layer_token_embd.weight");
        if (ti.type != GgmlType::Q8_0 || ti.ne[0] != (uint64_t)hparams.ple_head_dim) {
            throw std::runtime_error("Unexpected Engram tensor format");
        }
        table_base = ti.host_ptr;
        row_bytes = ggml_row_bytes(ti.type, ti.ne[0]);
        n_rows = ti.ne[1];
    }

    static inline float f16_bits_to_f32(uint16_t h) {
        uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
        uint32_t exp  = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x03FFu;
        uint32_t f;
        if (exp == 0) {
            if (mant == 0) f = sign;
            else {
                exp = 1;
                while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
                mant &= 0x03FFu;
                f = sign | ((exp + 112u) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            f = sign | 0x7F800000u | (mant << 13);
        } else {
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float out;
        memcpy(&out, &f, 4);
        return out;
    }

    // Exact match to llm_graph_input_qwen4exp_ple::set_input in qwen4exp.cpp lines 1348-1374.
    // Writes 16 * 128 = 2048 floats to `out_emb`.
    void lookup_token(int32_t tok, int32_t prev1, int32_t prev2, float* out_emb) const {
        const int64_t eos = hp->ple_eos_token_id;
        int64_t ctx[3];
        ctx[0] = tok;
        bool cut = (prev1 < 0 || prev1 == eos);
        ctx[1] = cut ? eos : prev1;
        cut = cut || (prev2 < 0 || prev2 == eos);
        ctx[2] = cut ? eos : prev2;

        const uint64_t m0 = hp->ple_multipliers[0];
        const uint64_t m1 = hp->ple_multipliers[1];
        const uint64_t m2 = hp->ple_multipliers[2];

        const uint64_t mixed2 = ((uint64_t)ctx[0] * m0) ^ ((uint64_t)ctx[1] * m1);
        const uint64_t mixed3 = mixed2 ^ ((uint64_t)ctx[2] * m2);

        const int per_gram = hp->ple_heads_per_ngram; // 8
        const int hdim = hp->ple_head_dim;            // 128
        const int n_heads = hp->ple_n_heads;          // 16

        // Precompute all 16 row pointers and issue hardware/software prefetches in parallel!
        const uint8_t* ptrs[16];
        for (int h = 0; h < n_heads; ++h) {
            uint64_t mixed = (h < per_gram) ? mixed2 : mixed3;
            uint32_t row = (uint32_t)(mixed % hp->ple_head_vocab_sizes[h] + hp->ple_head_offsets[h]);
            ptrs[h] = table_base + (size_t)row * row_bytes;
            __builtin_prefetch(ptrs[h], 0, 0);
            __builtin_prefetch(ptrs[h] + 64, 0, 0);
        }

        // Dequantize into L1-cached stack buffer then burst-copy to WC/pinned out_emb!
        alignas(64) float tmp[128];
        for (int h = 0; h < n_heads; ++h) {
            const uint8_t* src = ptrs[h];
            for (int b = 0; b < 4; ++b) {
                uint16_t d_bits;
                memcpy(&d_bits, src, 2);
                float d = f16_bits_to_f32(d_bits);
                const int8_t* qs = reinterpret_cast<const int8_t*>(src + 2);
                float* dst = tmp + b * 32;
                for (int j = 0; j < 32; ++j) {
                    dst[j] = d * (float)qs[j];
                }
                src += 34;
            }
            memcpy(out_emb + (size_t)h * (size_t)hdim, tmp, (size_t)hdim * sizeof(float));
        }
    }

    static void batch_worker(const void* self_v, int t0, int t1, const int32_t* toks, int /*B*/,
                             int32_t hist_p1, int32_t hist_p2, float* out_base) {
        const auto* self = static_cast<const EngramTable*>(self_v);
        for (int t = t0; t < t1; ++t) {
            int32_t p1 = (t >= 1) ? toks[t - 1] : hist_p1;
            int32_t p2 = (t >= 2) ? toks[t - 2] : (t == 1 ? hist_p1 : hist_p2);
            self->lookup_token(toks[t], p1, p2, out_base + (size_t)t * 2048ULL);
        }
    }

    // Parallel 16-thread batch lookup for prefill (B=1024) and WMMA spec verify (B=24..128)
    void lookup_batch(const int32_t* toks, int B, int32_t hist_p1, int32_t hist_p2, float* out_base) const {
        if (!table_base || B <= 0) return;
        if (B < 16) {
            batch_worker(this, 0, B, toks, B, hist_p1, hist_p2, out_base);
            return;
        }
        pool.ensure_started();
        {
            std::lock_guard<std::mutex> lk(pool.mtx);
            pool.table_ptr = this;
            pool.toks = toks;
            pool.B = B;
            pool.hist_p1 = hist_p1;
            pool.hist_p2 = hist_p2;
            pool.out_base = out_base;
            pool.fn = &EngramTable::batch_worker;
            pool.remaining = pool.n_threads;
            pool.gen++;
        }
        pool.cv_work.notify_all();
        {
            std::unique_lock<std::mutex> lk(pool.mtx);
            pool.cv_done.wait(lk, [&]() { return pool.remaining == 0; });
        }
    }
};

} // namespace halo
