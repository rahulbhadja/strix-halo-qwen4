#include "engine_mtp.hpp"
#include "prompt_lookup.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string engram_path;
    if (const char* env_m = std::getenv("HALO_MODEL"); env_m && *env_m) model_path = env_m;
    if (const char* env_e = std::getenv("HALO_ENGRAM"); env_e && *env_e) engram_path = env_e;
    std::string tokens_str = "760,6511,314,9338,369";
    int max_tokens = 128;
    int ctx_len = 4096;
    int mtp_n = 6;
    bool zero_copy = true;
    bool kv_q8 = false;
    bool quiet = false;
    int fake_ctx = 0;
    float p_min = 0.70f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            fprintf(stderr,
                    "Usage: %s --model <path/to/model.gguf> [--engram <path>] [--ctx N] [--kv-q8] "
                    "[--mtp N] [--max-tokens N] [--tokens id1,id2,...] [--fake-ctx N] [--quiet]\n",
                    argv[0]);
            return 0;
        }
        else if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--engram" && i + 1 < argc) engram_path = argv[++i];
        else if (a == "--no-engram") engram_path.clear();
        else if (a == "--tokens" && i + 1 < argc) tokens_str = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) ctx_len = std::stoi(argv[++i]);
        else if (a == "--mtp" && i + 1 < argc) mtp_n = std::clamp(std::stoi(argv[++i]), 0, halo::MAX_MTP_DRAFTS);
        else if (a == "--p-min" && i + 1 < argc) p_min = std::stof(argv[++i]);
        else if (a == "--zero-copy") zero_copy = true;
        else if (a == "--vram") zero_copy = false;
        else if (a == "--kv-q8") kv_q8 = true;
        else if (a == "--kv-f16") kv_q8 = false;
        else if (a == "--quiet") quiet = true;
        else if (a == "--fake-ctx" && i + 1 < argc) fake_ctx = std::stoi(argv[++i]);
    }
    if (model_path.empty()) {
        fprintf(stderr, "Error: --model PATH (or HALO_MODEL) is required.\n");
        return 1;
    }
    if (fake_ctx > 0 && ctx_len < fake_ctx + max_tokens + 64) {
        ctx_len = fake_ctx + max_tokens + 64;
    }

    try {
        halo::HaloEngineMTP eng;
        eng.init(model_path, engram_path, ctx_len, zero_copy, /*load_merges=*/false, kv_q8);

        auto prompt_ids = parse_ids(tokens_str);
        int pos = fake_ctx; // 0 normally, or fake_ctx (e.g. 60000 / 135000) to benchmark long-ctx sparse MTP!
        if (fake_ctx > 0) eng.zero_kv_cache(fake_ctx);

        auto tp0 = std::chrono::steady_clock::now();
        auto pr = eng.prefill(prompt_ids, pos, mtp_n > 0);
        auto tp1 = std::chrono::steady_clock::now();
        double p_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        int32_t cur_tok = pr.next_tok;
        int cur_h_slot = pr.last_h_slot;

        if (!quiet) { printf("\nGenerated: "); fflush(stdout); }

        int total_emitted = 0;
        int total_drafted = 0;
        int total_accepted_drafts = 0;
        int verify_rounds = 0;
        double ms_draft = 0, ms_verify = 0, ms_commit = 0, ms_kv = 0;
        int n_draft_calls = 0, n_kv_calls = 0;

        auto td0 = std::chrono::steady_clock::now();
        while (total_emitted < max_tokens) {
            if (mtp_n == 0 || !eng.mtp.present) {
                if (!quiet) { printf("%s", eng.gguf.decode_token(cur_tok).c_str()); fflush(stdout); }
                total_emitted++;
                if (cur_tok == eng.hp.eos_token_id || cur_tok == eng.hp.ple_eos_token_id) break;
                if (total_emitted >= max_tokens) break;
                auto t0 = std::chrono::steady_clock::now();
                eng.run_verify(&cur_tok, 1, pos);
                auto t1 = std::chrono::steady_clock::now();
                eng.commit_accepted(&cur_tok, 1);
                eng.hip.hipStreamSynchronize(eng.stream);
                auto t2 = std::chrono::steady_clock::now();
                ms_verify += std::chrono::duration<double, std::milli>(t1 - t0).count();
                ms_commit += std::chrono::duration<double, std::milli>(t2 - t1).count();
                pos += 1;
                cur_tok = eng.h_verify_toks[0];
                cur_h_slot = 0;
                verify_rounds++;
            } else {
                // 1. Draft up to `n_d` speculative tokens in ONE zero-sync GPU chain!
                int n_d = std::min(mtp_n, max_tokens - total_emitted - 1);
                if (n_d < 0) n_d = 0;
                int32_t batch_toks[halo::MAX_VERIFY_B];
                batch_toks[0] = cur_tok;

                auto t0 = std::chrono::steady_clock::now();
                int actual_d = halo::PromptLookupDrafter::draft(
                    eng.token_history, cur_tok, std::min(n_d, halo::MAX_MTP_DRAFTS), batch_toks + 1);
                if (actual_d > 0) {
                    eng.run_mtp_step(cur_tok, pos - 1, cur_h_slot, false);
                    n_kv_calls++;
                } else {
                    int chain_exec = 0;
                    actual_d = eng.run_mtp_draft_chain(cur_tok, pos - 1, cur_h_slot, n_d, p_min, std::max(p_min, 0.80f),
                                                       batch_toks + 1, chain_exec);
                    n_draft_calls += chain_exec;
                }
                auto t1 = std::chrono::steady_clock::now();
                ms_draft += std::chrono::duration<double, std::milli>(t1 - t0).count();
                total_drafted += actual_d;

                // 2. Verify all B = 1 + actual_d tokens in ONE batched 40-layer pass!
                int B = 1 + actual_d;
                eng.run_verify(batch_toks, B, pos);
                auto t2 = std::chrono::steady_clock::now();
                ms_verify += std::chrono::duration<double, std::milli>(t2 - t1).count();
                verify_rounds++;

                // 3. Check exact greedy match against trunk predictions
                int n_acc = 1; // batch_toks[0] is always already verified
                for (int d = 0; d < actual_d; ++d) {
                    if (eng.h_verify_toks[d] == batch_toks[d + 1]) {
                        n_acc++;
                    } else {
                        break;
                    }
                }
                total_accepted_drafts += (n_acc - 1);

                // 4. Emit accepted tokens
                bool hit_eos = false;
                for (int t = 0; t < n_acc && total_emitted < max_tokens; ++t) {
                    if (!quiet) { printf("%s", eng.gguf.decode_token(batch_toks[t]).c_str()); fflush(stdout); }
                    total_emitted++;
                    if (batch_toks[t] == eng.hp.eos_token_id || batch_toks[t] == eng.hp.ple_eos_token_id) {
                        hit_eos = true; break;
                    }
                }
                if (hit_eos || total_emitted >= max_tokens) break;

                // 5. Commit ONLY n_acc steps to GDN states/convs + PLE conv (async, zero host stall!)
                auto t3 = std::chrono::steady_clock::now();
                eng.commit_accepted(batch_toks, n_acc);
                auto t4 = std::chrono::steady_clock::now();
                ms_commit += std::chrono::duration<double, std::milli>(t4 - t3).count();

                // 6. Keep blk.40 KV exact for accepted positions (pos-1)+1 .. (pos-1)+n_acc-1 (async into next draft!)
                //    (pos-1 was ALREADY computed with exact trunk h[pos-1] at d=0!)
                for (int t = 1; t < n_acc; ++t) {
                    eng.run_mtp_step(batch_toks[t], pos - 1 + t, t - 1, false);
                    n_kv_calls++;
                }
                auto t5 = std::chrono::steady_clock::now();
                ms_kv += std::chrono::duration<double, std::milli>(t5 - t4).count();

                pos += n_acc;
                cur_tok = eng.h_verify_toks[n_acc - 1];
                cur_h_slot = n_acc - 1;
            }
        }
        eng.hip.hipStreamSynchronize(eng.stream);
        auto td1 = std::chrono::steady_clock::now();
        double d_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

        double tps = total_emitted / (d_ms * 1e-3);
        double acc_rate = (total_drafted > 0) ? (100.0 * total_accepted_drafts / total_drafted) : 0.0;
        double mean_len = (verify_rounds > 0) ? ((double)total_emitted / verify_rounds) : 1.0;

        printf("\n\n=== halo-qwen4 MTP=%d Benchmark (%s, ctx=%d) ===\n",
               mtp_n, zero_copy ? "zero-copy UMA" : "hipMalloc VRAM", fake_ctx);
        printf("Prefill    : %zu toks in %.1f ms (%.2f tok/s)\n", prompt_ids.size(), p_ms, prompt_ids.size() / (p_ms * 1e-3));
        printf("Decode     : %d toks in %.1f ms => %.2f tok/s (%.2f ms/tok)\n", total_emitted, d_ms, tps, d_ms / total_emitted);
        printf("Breakdown  : verify=%.1f ms (%.2f ms/call), commit=%.1f ms (%.2f ms/call), draft=%.1f ms (%.2f ms/call, n=%d), kv=%.1f ms (%.2f ms/call, n=%d)\n",
               ms_verify, verify_rounds ? ms_verify / verify_rounds : 0.0,
               ms_commit, verify_rounds ? ms_commit / verify_rounds : 0.0,
               ms_draft, n_draft_calls ? ms_draft / n_draft_calls : 0.0, n_draft_calls,
               ms_kv, n_kv_calls ? ms_kv / n_kv_calls : 0.0, n_kv_calls);
        if (mtp_n > 0) {
            printf("MTP Stats  : %d/%d drafts accepted (%.1f%%), mean_len = %.2f tok/step (%d verify passes)\n",
                   total_accepted_drafts, total_drafted, acc_rate, mean_len, verify_rounds);
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
