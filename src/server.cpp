// halo_server: Phase 3 Drop-in OpenAI-Compatible HTTP/1.1 + SSE Server for Qwen4-35B-A3B on AMD Strix Halo (gfx1151)
// Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions, POST /tokenize, POST /detokenize
// Features: Exact Qwen4 BPE + chat template, <think> reasoning_content, <tool_call> OpenAI tool_calls,
//           GPU Top-64 exact sampling + lossless MTP speculative rejection sampling, 4-slot multi-turn GDN/KV prefix cache.

#include "chat_template.hpp"
#include "engine_mtp.hpp"
#include "json.hpp"
#include "prompt_lookup.hpp"
#include "tokenizer.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <random>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace halo {

static std::atomic<bool> g_running{true};
static int g_listen_fd = -1;

static void handle_sig(int) {
    g_running.store(false);
    if (g_listen_fd >= 0) ::shutdown(g_listen_fd, SHUT_RDWR);
}

struct SamplingParams {
    float temperature = 0.0f; // 0 = greedy argmax fast-path
    int   top_k = 20;
    float top_p = 0.95f;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    int   repeat_last_n = 64;
    uint64_t seed = 0; // 0 = random
};

struct DistEntry {
    int32_t id;
    float prob;
};

// Build exact filtered probability distribution over GPU Top-64 (val, id) candidates.
static std::vector<DistEntry> build_filtered_dist(
    const float* vals, const int32_t* ids,
    const SamplingParams& sp,
    const std::vector<int32_t>& recent_tokens)
{
    int K = 64;
    if (sp.top_k > 0 && sp.top_k < K) K = sp.top_k;

    // Optional repeat penalty over recent window
    std::unordered_set<int32_t> seen;
    if (sp.repeat_penalty != 1.0f && sp.repeat_last_n > 0 && !recent_tokens.empty()) {
        size_t start = (recent_tokens.size() > (size_t)sp.repeat_last_n)
                     ? (recent_tokens.size() - (size_t)sp.repeat_last_n) : 0;
        for (size_t i = start; i < recent_tokens.size(); ++i) seen.insert(recent_tokens[i]);
    }

    struct Cand { int32_t id; float logit; };
    std::vector<Cand> cands;
    cands.reserve(64);
    for (int i = 0; i < 64; ++i) {
        if (vals[i] <= -1e29f) break;
        float v = vals[i];
        if (!seen.empty() && seen.count(ids[i])) {
            v = (v > 0.0f) ? (v / sp.repeat_penalty) : (v * sp.repeat_penalty);
        }
        cands.push_back({ids[i], v});
    }
    if (cands.empty()) return {{0, 1.0f}};
    if (!seen.empty()) {
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.logit > b.logit; });
    }
    if ((int)cands.size() > K) cands.resize(K);

    float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
    float max_l = cands[0].logit;
    std::vector<DistEntry> dist;
    dist.reserve(cands.size());
    double sum_e = 0.0;
    for (const auto& c : cands) {
        float p = std::exp((c.logit - max_l) * inv_t);
        dist.push_back({c.id, p});
        sum_e += p;
    }
    float inv_s = (sum_e > 0.0) ? (float)(1.0 / sum_e) : 1.0f;
    for (auto& d : dist) d.prob *= inv_s;

    // min_p filter
    if (sp.min_p > 0.0f && dist.size() > 1) {
        float p_thresh = dist[0].prob * sp.min_p;
        size_t keep = 1;
        while (keep < dist.size() && dist[keep].prob >= p_thresh) ++keep;
        dist.resize(keep);
    }

    // top_p (nucleus) filter
    if (sp.top_p > 0.0f && sp.top_p < 1.0f && dist.size() > 1) {
        float cum = 0.0f;
        size_t keep = 0;
        for (size_t i = 0; i < dist.size(); ++i) {
            cum += dist[i].prob;
            keep = i + 1;
            if (cum >= sp.top_p) break;
        }
        dist.resize(keep);
    }

    // Renormalize
    double z = 0.0;
    for (const auto& d : dist) z += d.prob;
    float iz = (z > 0.0) ? (float)(1.0 / z) : 1.0f;
    for (auto& d : dist) d.prob *= iz;
    return dist;
}

static int32_t sample_from_dist_excl(const std::vector<DistEntry>& dist, std::mt19937_64& rng,
                                     const int32_t* excl_ids, int n_excl) {
    double z = 0.0;
    for (const auto& d : dist) {
        bool ex = false;
        for (int i = 0; i < n_excl; ++i) if (d.id == excl_ids[i]) { ex = true; break; }
        if (!ex) z += d.prob;
    }
    if (z <= 1e-12) return dist[0].id;
    std::uniform_real_distribution<double> u01(0.0, z);
    double r = u01(rng);
    double acc = 0.0;
    int32_t last = dist[0].id;
    for (const auto& d : dist) {
        bool ex = false;
        for (int i = 0; i < n_excl; ++i) if (d.id == excl_ids[i]) { ex = true; break; }
        if (ex) continue;
        last = d.id;
        acc += d.prob;
        if (r <= acc) return d.id;
    }
    return last;
}

static int32_t sample_from_dist(const std::vector<DistEntry>& dist, std::mt19937_64& rng, int32_t exclude_id = -1) {
    if (exclude_id >= 0) return sample_from_dist_excl(dist, rng, &exclude_id, 1);
    return sample_from_dist_excl(dist, rng, nullptr, 0);
}

// ─── Minimal Robust POSIX HTTP/1.1 Helpers ──────────────────────────────────

static bool is_client_disconnected(int fd) {
    if (fd < 0) return true;
    char b = 0;
    ssize_t n = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true; // peer closed connection (FIN)
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    return false;
}

static bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static bool send_str(int fd, std::string_view s) {
    return send_all(fd, s.data(), s.size());
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
};

static std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
    return out;
}

static bool read_http_request(int fd, HttpRequest& req) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, (size_t)n);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > 16 * 1024 * 1024) return false;
    }

    std::string hdr = buf.substr(0, hdr_end);
    std::string rest = buf.substr(hdr_end + 4);

    std::istringstream ss(hdr);
    std::string line;
    if (!std::getline(ss, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    {
        std::istringstream rl(line);
        rl >> req.method >> req.path;
        // Strip query string from path
        size_t q = req.path.find('?');
        if (q != std::string::npos) req.path.resize(q);
    }

    while (std::getline(ss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t col = line.find(':');
        if (col == std::string::npos) continue;
        std::string k = to_lower_ascii(trim_ws(std::string_view(line.data(), col)));
        std::string v = trim_ws(std::string_view(line.data() + col + 1, line.size() - col - 1));
        req.headers[k] = v;
    }

    auto te_it = req.headers.find("transfer-encoding");
    if (te_it != req.headers.end() && to_lower_ascii(te_it->second).find("chunked") != std::string::npos) {
        // Chunked transfer decoding
        std::string raw = std::move(rest);
        size_t pos = 0;
        while (true) {
            while (raw.find("\r\n", pos) == std::string::npos) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, (size_t)n);
            }
            size_t crlf = raw.find("\r\n", pos);
            size_t chunk_sz = std::stoull(raw.substr(pos, crlf - pos), nullptr, 16);
            pos = crlf + 2;
            if (chunk_sz == 0) break;
            while (raw.size() < pos + chunk_sz + 2) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, (size_t)n);
            }
            req.body.append(raw, pos, chunk_sz);
            pos += chunk_sz + 2;
        }
    } else {
        size_t content_len = 0;
        auto cl_it = req.headers.find("content-length");
        if (cl_it != req.headers.end()) content_len = std::stoull(cl_it->second);
        req.body = std::move(rest);
        while (req.body.size() < content_len) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n <= 0) return false;
            req.body.append(tmp, (size_t)n);
        }
        if (req.body.size() > content_len) req.body.resize(content_len);
    }
    return true;
}

static void send_json_response(int fd, int status, const char* status_text, const Json& body) {
    std::string payload = body.dump();
    std::string resp = "HTTP/1.1 " + std::to_string(status) + " " + status_text + "\r\n"
                       "Content-Type: application/json; charset=utf-8\r\n"
                       "Access-Control-Allow-Origin: *\r\n"
                       "Access-Control-Allow-Headers: *\r\n"
                       "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                       "Content-Length: " + std::to_string(payload.size()) + "\r\n"
                       "Connection: close\r\n\r\n" + payload;
    send_str(fd, resp);
}

static bool send_sse_headers(int fd) {
    std::string hdr = "HTTP/1.1 200 OK\r\n"
                      "Content-Type: text/event-stream; charset=utf-8\r\n"
                      "Cache-Control: no-cache\r\n"
                      "X-Accel-Buffering: no\r\n"
                      "Access-Control-Allow-Origin: *\r\n"
                      "Access-Control-Allow-Headers: *\r\n"
                      "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                      "Connection: close\r\n\r\n";
    return send_str(fd, hdr);
}

static bool send_sse_chunk(int fd, const Json& obj) {
    std::string s = "data: " + obj.dump() + "\n\n";
    return send_str(fd, s);
}

static bool send_sse_event(int fd, const std::string& event_name, const Json& obj) {
    std::string s = "event: " + event_name + "\ndata: " + obj.dump() + "\n\n";
    return send_str(fd, s);
}

// ─── Halo Server State & Inference Handler ──────────────────────────────────

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 9933;
    std::string model_path;
    std::string engram_path;
    std::string model_alias = "qwen4-35b-a3b";
    int ctx_len = 135320;
    int mtp_n = 6;
    float p_min = 0.48f;
    bool zero_copy = true;
    bool kv_q8 = false;
    int cache_slots = 16;
    std::string cache_dir;
    double cache_max_gb = 16.0;
    int cache_min_tokens = 256;
    std::string default_reasoning_effort = "high";
    float default_temp = 0.0f; // 0 = max speed greedy unless client specifies temperature
};

struct HaloServer {
    ServerConfig cfg;
    HaloEngineMTP eng;
    Qwen4Tokenizer tok;
    PromptLookupIndex pl_index;
    std::mutex eng_mtx;
    std::atomic<uint64_t> req_seq{0};
    std::atomic<uint64_t> item_seq{0};
    int tool_call_seq = 0;

    void init(const ServerConfig& c) {
        cfg = c;
        eng.init(cfg.model_path, cfg.engram_path, cfg.ctx_len, cfg.zero_copy, /*load_merges=*/true, cfg.kv_q8);
        eng.init_prefix_cache(cfg.cache_slots);
        if (!cfg.cache_dir.empty()) {
            size_t max_b = (size_t)std::max(1.0, cfg.cache_max_gb) * (1024ULL * 1024ULL * 1024ULL);
            eng.init_disk_cache(cfg.cache_dir, max_b, cfg.cache_min_tokens);
        }
        eng.ensure_prefill_buffers();
        auto t0 = std::chrono::steady_clock::now();
        tok.init(eng.gguf);
        auto t1 = std::chrono::steady_clock::now();
        printf("[halo-server] Tokenizer ready in %.1f ms (%zu merges, %zu specials) | Prefix cache: %d slots\n",
               std::chrono::duration<double, std::milli>(t1 - t0).count(),
               tok.merge_map.size(), tok.special_tokens.size(), cfg.cache_slots);
    }

    enum class ApiFormat { TextCompletion, ChatCompletions, Responses };

    struct GenRequest {
        std::vector<int32_t> prompt_ids;
        int max_tokens = 2048;
        SamplingParams sp;
        std::vector<std::string> stop_seqs;
        ApiFormat format = ApiFormat::ChatCompletions;
        bool started_in_think = false;
        bool stream = false;
        bool include_usage = false;
        ToolParamTypeMap tool_param_types;
        std::string req_id;
        int64_t created = 0;
        int client_fd = -1;
    };

    struct GenResult {
        std::string raw_text;
        std::string finish_reason = "stop";
        int prompt_tokens = 0;
        int cached_tokens = 0;
        int completion_tokens = 0;
        int reasoning_tokens = 0;
        double prompt_ms = 0.0;
        double decode_ms = 0.0;
        int drafts_accepted = 0;
        int drafts_total = 0;
        int verify_rounds = 0;
    };

    GenResult run_generation(const GenRequest& greq) {
        std::lock_guard<std::mutex> lk(eng_mtx);
        GenResult res;
        res.prompt_tokens = (int)greq.prompt_ids.size();

        if (greq.prompt_ids.empty()) {
            res.finish_reason = "stop";
            return res;
        }
        if ((int)greq.prompt_ids.size() >= eng.max_ctx - 16) {
            throw std::runtime_error("Prompt length " + std::to_string(greq.prompt_ids.size()) +
                                     " exceeds server ctx_len " + std::to_string(eng.max_ctx));
        }

        const bool use_sampling = (greq.sp.temperature > 1e-4f);
        const int eff_mtp = (cfg.mtp_n > 0 && eng.mtp.present) ? cfg.mtp_n : 0;
        std::mt19937_64 rng(greq.sp.seed ? greq.sp.seed : std::random_device{}());

        // 1. Prefix-cache lookup & incremental prefill!
        auto tp0 = std::chrono::steady_clock::now();
        int pos = 0;
        int32_t cur_tok = 0;
        int cur_h_slot = 0;
        bool has_snap_topk = false;
        float snap_topk_vals[64]{};
        int32_t snap_topk_ids[64]{};

        bool restored = eng.try_restore_prefix(
            greq.prompt_ids, pos, cur_tok,
            /*allow_full_match=*/true,
            &has_snap_topk, snap_topk_vals, snap_topk_ids);

        if (restored && pos == (int)greq.prompt_ids.size() && use_sampling && !has_snap_topk) {
            // Re-try strict prefix so we compute fresh Top-64 logits for the final prompt token
            restored = eng.try_restore_prefix(greq.prompt_ids, pos, cur_tok, /*allow_full_match=*/false);
        }

        if (!restored) {
            eng.reset_state();
            pos = 0;
        }
        res.cached_tokens = pos;

        auto check_cancelled = [&]() -> bool {
            return !g_running.load() || is_client_disconnected(greq.client_fd);
        };

        std::vector<int> prompt_msg_cps;
        if (pos < (int)greq.prompt_ids.size()) {
            // Collect <|im_end|> message boundaries (token 151645) for Multi-Branch Prefix Checkpoint Tree!
            // Includes short-query endings (down to 4 tokens before end) so shared system/repo prefixes ALWAYS cache!
            int last_cp = pos;
            for (int i = pos; i + 4 < (int)greq.prompt_ids.size(); ++i) {
                if (greq.prompt_ids[i] == tok.id_im_end && (i + 1 - last_cp) >= 64) {
                    prompt_msg_cps.push_back(i + 1);
                    last_cp = i + 1;
                }
            }
            auto pr = eng.prefill(greq.prompt_ids, pos, eff_mtp > 0, /*have_prev_h=*/restored, /*start_off=*/pos,
                                  prompt_msg_cps.empty() ? nullptr : &prompt_msg_cps, check_cancelled);
            if (pos < (int)greq.prompt_ids.size()) {
                // Client disconnected mid-prefill: abort immediately!
                res.finish_reason = "cancelled";
                auto tp1 = std::chrono::steady_clock::now();
                res.prompt_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                return res;
            }
            cur_tok = pr.next_tok;
            cur_h_slot = pr.last_h_slot;
            // Always save Top-64 on prompt snapshot (~0.05 ms) so temp=0 -> temp>0 switches still get 100% cache hit!
            eng.extract_topk64();
            if (use_sampling) {
                auto dist = build_filtered_dist(eng.h_topk_vals + cur_h_slot * 64, eng.h_topk_ids + cur_h_slot * 64,
                                                greq.sp, eng.token_history);
                cur_tok = sample_from_dist(dist, rng);
            }
            eng.save_snapshot(cur_h_slot, pr.next_tok, /*save_topk=*/true, cur_h_slot);
        } else {
            // 100% prompt cache hit! h[pos-1] is already in slot MAX_VERIFY_B!
            cur_h_slot = MAX_VERIFY_B;
            if (use_sampling && has_snap_topk) {
                auto dist = build_filtered_dist(snap_topk_vals, snap_topk_ids, greq.sp, eng.token_history);
                cur_tok = sample_from_dist(dist, rng);
            }
        }
        auto tp1 = std::chrono::steady_clock::now();
        res.prompt_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        // 2. Shared incremental streaming parser + protocol adapters (ChatCompletions, Responses, TextCompletion)
        bool client_alive = true;
        int streamed_tc_idx = 0;
        std::string text_utf8_buf;

        // OpenAI Responses API streaming state
        int resp_seq_num = 0;
        int resp_out_idx = 0;
        Json resp_outputs = Json::array();
        bool rs_open = false;
        int rs_idx = -1;
        std::string rs_id, rs_text;
        bool msg_open = false;
        int msg_idx = -1;
        std::string msg_id, msg_text;
        bool fc_open = false;
        int fc_idx = -1;
        std::string fc_id, fc_call_id, fc_name;

        auto make_response_obj = [&](const std::string& status, const Json& outputs,
                                     const Json* usage, const std::string& incomplete_reason) -> Json {
            Json r = Json::object();
            r["id"] = greq.req_id;
            r["object"] = "response";
            r["created_at"] = greq.created;
            r["status"] = status;
            r["model"] = cfg.model_alias;
            r["output"] = outputs;
            r["error"] = nullptr;
            if (!incomplete_reason.empty()) {
                Json idet = Json::object();
                idet["reason"] = incomplete_reason;
                r["incomplete_details"] = std::move(idet);
            } else {
                r["incomplete_details"] = nullptr;
            }
            if (usage) r["usage"] = *usage;
            else r["usage"] = nullptr;
            return r;
        };

        auto send_resp_event = [&](const std::string& ev_type, Json ev) {
            if (!greq.stream || !client_alive) return;
            ev["type"] = ev_type;
            ev["sequence_number"] = resp_seq_num++;
            if (!send_sse_event(greq.client_fd, ev_type, ev)) client_alive = false;
        };

        if (greq.stream) {
            if (!send_sse_headers(greq.client_fd)) client_alive = false;
            if (client_alive && greq.format == ApiFormat::ChatCompletions) {
                Json ch = Json::object();
                ch["id"] = greq.req_id;
                ch["object"] = "chat.completion.chunk";
                ch["created"] = greq.created;
                ch["model"] = cfg.model_alias;
                Json c0 = Json::object();
                c0["index"] = 0;
                Json d = Json::object();
                d["role"] = "assistant";
                c0["delta"] = std::move(d);
                c0["finish_reason"] = nullptr;
                Json choices = Json::array();
                choices.push_back(std::move(c0));
                ch["choices"] = std::move(choices);
                if (!send_sse_chunk(greq.client_fd, ch)) client_alive = false;
            } else if (client_alive && greq.format == ApiFormat::Responses) {
                Json ev0 = Json::object();
                ev0["response"] = make_response_obj("in_progress", Json::array(), nullptr, "");
                send_resp_event("response.created", std::move(ev0));
                Json ev1 = Json::object();
                ev1["response"] = make_response_obj("in_progress", Json::array(), nullptr, "");
                send_resp_event("response.in_progress", std::move(ev1));
            }
        }

        auto emit_chat_delta = [&](const std::string& field, const std::string& text) {
            if (!greq.stream || !client_alive || text.empty()) return;
            Json ch = Json::object();
            ch["id"] = greq.req_id;
            ch["created"] = greq.created;
            ch["model"] = cfg.model_alias;
            if (greq.format == ApiFormat::ChatCompletions) {
                ch["object"] = "chat.completion.chunk";
                Json c0 = Json::object();
                c0["index"] = 0;
                Json d = Json::object();
                d[field] = text;
                c0["delta"] = std::move(d);
                c0["finish_reason"] = nullptr;
                Json choices = Json::array();
                choices.push_back(std::move(c0));
                ch["choices"] = std::move(choices);
            } else {
                ch["object"] = "text_completion";
                Json c0 = Json::object();
                c0["index"] = 0;
                c0["text"] = text;
                c0["finish_reason"] = nullptr;
                Json choices = Json::array();
                choices.push_back(std::move(c0));
                ch["choices"] = std::move(choices);
            }
            if (!send_sse_chunk(greq.client_fd, ch)) client_alive = false;
        };

        auto emit_chat_tool_chunk = [&](int idx, const std::string& call_id, const std::string& name, const std::string& args_delta) {
            if (!greq.stream || !client_alive) return;
            Json ch = Json::object();
            ch["id"] = greq.req_id;
            ch["object"] = "chat.completion.chunk";
            ch["created"] = greq.created;
            ch["model"] = cfg.model_alias;
            Json c0 = Json::object();
            c0["index"] = 0;
            Json d = Json::object();
            Json tcs = Json::array();
            Json tco = Json::object();
            tco["index"] = idx;
            if (!call_id.empty()) {
                tco["id"] = call_id;
                tco["type"] = "function";
            }
            Json fn = Json::object();
            if (!name.empty()) fn["name"] = name;
            fn["arguments"] = args_delta;
            tco["function"] = std::move(fn);
            tcs.push_back(std::move(tco));
            d["tool_calls"] = std::move(tcs);
            c0["delta"] = std::move(d);
            c0["finish_reason"] = nullptr;
            Json choices = Json::array();
            choices.push_back(std::move(c0));
            ch["choices"] = std::move(choices);
            if (!send_sse_chunk(greq.client_fd, ch)) client_alive = false;
        };

        Qwen4StreamParser qparser;
        if (greq.format == ApiFormat::ChatCompletions || greq.format == ApiFormat::Responses) {
            Qwen4StreamCallbacks cbs;
            if (greq.stream && greq.format == ApiFormat::ChatCompletions) {
                cbs.on_reasoning_delta = [&](const std::string& s) { emit_chat_delta("reasoning_content", s); };
                cbs.on_text_delta = [&](const std::string& s) { emit_chat_delta("content", s); };
                cbs.on_tool_start = [&](const std::string&, const std::string& cid, const std::string& name) {
                    emit_chat_tool_chunk(streamed_tc_idx, cid, name, "");
                };
                cbs.on_tool_args_delta = [&](const std::string& delta) {
                    emit_chat_tool_chunk(streamed_tc_idx, "", "", delta);
                };
                cbs.on_tool_end = [&](const std::string&, const std::string&, const std::string&, const std::string&, bool) {
                    streamed_tc_idx++;
                };
            } else if (greq.stream && greq.format == ApiFormat::Responses) {
                cbs.on_reasoning_delta = [&](const std::string& s) {
                    if (!client_alive) return;
                    if (!rs_open) {
                        rs_open = true;
                        rs_idx = resp_out_idx++;
                        rs_id = "rs_halo_" + std::to_string(++item_seq);
                        rs_text.clear();
                        Json item = Json::object();
                        item["id"] = rs_id;
                        item["type"] = "reasoning";
                        item["status"] = "in_progress";
                        item["summary"] = Json::array();
                        item["content"] = Json::array();
                        Json ev = Json::object();
                        ev["output_index"] = rs_idx;
                        ev["item"] = std::move(item);
                        send_resp_event("response.output_item.added", std::move(ev));
                    }
                    rs_text.append(s);
                    Json ev = Json::object();
                    ev["item_id"] = rs_id;
                    ev["output_index"] = rs_idx;
                    ev["content_index"] = 0;
                    ev["delta"] = s;
                    send_resp_event("response.reasoning_text.delta", std::move(ev));
                };
                cbs.on_reasoning_done = [&]() {
                    if (!rs_open) return;
                    if (client_alive) {
                        Json evd = Json::object();
                        evd["item_id"] = rs_id;
                        evd["output_index"] = rs_idx;
                        evd["content_index"] = 0;
                        evd["text"] = rs_text;
                        send_resp_event("response.reasoning_text.done", std::move(evd));
                    }
                    Json part = Json::object();
                    part["type"] = "reasoning_text";
                    part["text"] = rs_text;
                    Json content = Json::array();
                    content.push_back(std::move(part));
                    Json item = Json::object();
                    item["id"] = rs_id;
                    item["type"] = "reasoning";
                    item["status"] = "completed";
                    item["summary"] = Json::array();
                    item["content"] = std::move(content);
                    resp_outputs.push_back(item);
                    if (client_alive) {
                        Json ev = Json::object();
                        ev["output_index"] = rs_idx;
                        ev["item"] = std::move(item);
                        send_resp_event("response.output_item.done", std::move(ev));
                    }
                    rs_open = false;
                };
                cbs.on_text_delta = [&](const std::string& s) {
                    if (!client_alive) return;
                    if (!msg_open) {
                        msg_open = true;
                        msg_idx = resp_out_idx++;
                        msg_id = "msg_halo_" + std::to_string(++item_seq);
                        msg_text.clear();
                        Json item = Json::object();
                        item["id"] = msg_id;
                        item["type"] = "message";
                        item["role"] = "assistant";
                        item["status"] = "in_progress";
                        item["content"] = Json::array();
                        Json ev = Json::object();
                        ev["output_index"] = msg_idx;
                        ev["item"] = std::move(item);
                        send_resp_event("response.output_item.added", std::move(ev));

                        Json part = Json::object();
                        part["type"] = "output_text";
                        part["text"] = "";
                        part["annotations"] = Json::array();
                        Json evp = Json::object();
                        evp["item_id"] = msg_id;
                        evp["output_index"] = msg_idx;
                        evp["content_index"] = 0;
                        evp["part"] = std::move(part);
                        send_resp_event("response.content_part.added", std::move(evp));
                    }
                    msg_text.append(s);
                    Json ev = Json::object();
                    ev["item_id"] = msg_id;
                    ev["output_index"] = msg_idx;
                    ev["content_index"] = 0;
                    ev["delta"] = s;
                    send_resp_event("response.output_text.delta", std::move(ev));
                };
                cbs.on_text_done = [&]() {
                    if (!msg_open) return;
                    if (client_alive) {
                        Json evd = Json::object();
                        evd["item_id"] = msg_id;
                        evd["output_index"] = msg_idx;
                        evd["content_index"] = 0;
                        evd["text"] = msg_text;
                        send_resp_event("response.output_text.done", std::move(evd));
                    }
                    Json part = Json::object();
                    part["type"] = "output_text";
                    part["text"] = msg_text;
                    part["annotations"] = Json::array();
                    if (client_alive) {
                        Json evp = Json::object();
                        evp["item_id"] = msg_id;
                        evp["output_index"] = msg_idx;
                        evp["content_index"] = 0;
                        evp["part"] = part;
                        send_resp_event("response.content_part.done", std::move(evp));
                    }
                    Json content = Json::array();
                    content.push_back(std::move(part));
                    Json item = Json::object();
                    item["id"] = msg_id;
                    item["type"] = "message";
                    item["role"] = "assistant";
                    item["status"] = "completed";
                    item["content"] = std::move(content);
                    resp_outputs.push_back(item);
                    if (client_alive) {
                        Json ev = Json::object();
                        ev["output_index"] = msg_idx;
                        ev["item"] = std::move(item);
                        send_resp_event("response.output_item.done", std::move(ev));
                    }
                    msg_open = false;
                };
                cbs.on_tool_start = [&](const std::string& fcid, const std::string& cid, const std::string& name) {
                    if (!client_alive) return;
                    fc_open = true;
                    fc_idx = resp_out_idx++;
                    fc_id = fcid;
                    fc_call_id = cid;
                    fc_name = name;
                    Json item = Json::object();
                    item["id"] = fc_id;
                    item["type"] = "function_call";
                    item["call_id"] = fc_call_id;
                    item["name"] = fc_name;
                    item["arguments"] = "";
                    item["status"] = "in_progress";
                    Json ev = Json::object();
                    ev["output_index"] = fc_idx;
                    ev["item"] = std::move(item);
                    send_resp_event("response.output_item.added", std::move(ev));
                };
                cbs.on_tool_args_delta = [&](const std::string& delta) {
                    if (!fc_open || !client_alive) return;
                    Json ev = Json::object();
                    ev["item_id"] = fc_id;
                    ev["output_index"] = fc_idx;
                    ev["delta"] = delta;
                    send_resp_event("response.function_call_arguments.delta", std::move(ev));
                };
                cbs.on_tool_end = [&](const std::string&, const std::string&, const std::string&,
                                      const std::string& final_args, bool completed) {
                    if (!fc_open) return;
                    if (client_alive) {
                        Json evd = Json::object();
                        evd["item_id"] = fc_id;
                        evd["output_index"] = fc_idx;
                        evd["name"] = fc_name;
                        evd["arguments"] = final_args;
                        send_resp_event("response.function_call_arguments.done", std::move(evd));
                    }
                    Json item = Json::object();
                    item["id"] = fc_id;
                    item["type"] = "function_call";
                    item["call_id"] = fc_call_id;
                    item["name"] = fc_name;
                    item["arguments"] = final_args;
                    item["status"] = completed ? "completed" : "incomplete";
                    resp_outputs.push_back(item);
                    if (client_alive) {
                        Json ev = Json::object();
                        ev["output_index"] = fc_idx;
                        ev["item"] = std::move(item);
                        send_resp_event("response.output_item.done", std::move(ev));
                    }
                    fc_open = false;
                };
            }
            qparser.init(greq.started_in_think, &tool_call_seq, &greq.tool_param_types, std::move(cbs));
        }

        auto check_stop_seq = [&](const std::string& text) -> bool {
            for (const auto& st : greq.stop_seqs) {
                if (!st.empty() && text.size() >= st.size() &&
                    text.compare(text.size() - st.size(), st.size(), st) == 0) {
                    return true;
                }
            }
            return false;
        };

        auto handle_emitted_token = [&](int32_t tid) -> bool {
            // Check EOS control tokens first
            if (tid == eng.hp.eos_token_id || tid == eng.hp.ple_eos_token_id || tid == tok.id_im_end) {
                res.finish_reason = qparser.emitted_any_tool ? "tool_calls" : "stop";
                return true; // stop!
            }
            res.completion_tokens++;

            std::string piece = tok.decode_token(tid);
            res.raw_text.append(piece);

            if (greq.format == ApiFormat::ChatCompletions || greq.format == ApiFormat::Responses) {
                qparser.feed_token(tid, std::move(piece), tok);
            } else if (greq.stream && client_alive) {
                text_utf8_buf.append(piece);
                std::string ready = Qwen4Tokenizer::pop_valid_utf8(text_utf8_buf);
                if (!ready.empty()) emit_chat_delta("text", ready);
            }

            if (check_stop_seq(res.raw_text)) {
                res.finish_reason = "stop";
                return true;
            }
            if (res.completion_tokens >= greq.max_tokens || pos >= eng.max_ctx - 16) {
                res.finish_reason = "length";
                return true;
            }
            return !client_alive;
        };

        // 3. High-Speed 3-Tier Speculative Decode Loop:
        //    Tier 1: 135K O(1) Hash Prompt-Lookup (>=6-gram, >=23 drafts) -> Adaptive B=24..128 WMMA Spec Verify!
        //    Tier 2: 135K O(1) Hash Prompt-Lookup (4..5-gram) -> Fast B<=8 verify_exec (0 draft cost!)
        //    Tier 3: Novel tokens -> Zero-Cost GPU-Chain Top-2 Leaf-Tree (LeafTree-1 greedy / LeafTree-2 sampled!)
        int max_gen = std::min(greq.max_tokens, eng.max_ctx - pos - 16);
        int spec_win_cap = 64; // adapts dynamically in [32 .. SPEC_WMMA_MAX_B=128]!
        auto td0 = std::chrono::steady_clock::now();

        while (res.completion_tokens < max_gen && client_alive) {
            if (check_cancelled()) {
                client_alive = false;
                res.finish_reason = "cancelled";
                break;
            }
            if (eff_mtp == 0) {
                if (handle_emitted_token(cur_tok)) break;
                eng.run_verify(&cur_tok, 1, pos);
                eng.commit_accepted(&cur_tok, 1);
                res.verify_rounds++;
                pos += 1;
                if (use_sampling) {
                    eng.extract_topk64();
                    auto dist = build_filtered_dist(eng.h_topk_vals, eng.h_topk_ids, greq.sp, eng.token_history);
                    cur_tok = sample_from_dist(dist, rng);
                } else {
                    cur_tok = eng.h_verify_toks[0];
                }
                cur_h_slot = 0;
            } else {
                int rem_gen = max_gen - res.completion_tokens;
                int n_d = std::min(eff_mtp, rem_gen - 1);
                if (n_d < 0) n_d = 0;
                int32_t batch_toks[SPEC_WMMA_MAX_B];
                int32_t batch_parent[MAX_VERIFY_B];
                batch_toks[0] = cur_tok;
                batch_parent[0] = -1;

                // Tier 1 & 2: O(1) Full-135K Hash Suffix Lookup (<2 us!)
                int lookup_max_d = std::min(spec_win_cap - 1, rem_gen - 1);
                int matched_n = 0;
                int actual_d = (lookup_max_d >= 2) ? pl_index.draft(
                    eng.token_history, cur_tok, lookup_max_d, batch_toks + 1, 12, 4, &matched_n) : 0;

                bool use_wmma_spec = (eng.use_wmma_prefill && matched_n >= 6 && actual_d >= 23);
                bool used_tree = false;
                int B = 1 + actual_d;

                if (!use_wmma_spec) {
                    if (matched_n >= 5 && actual_d > 0) {
                        // High-confidence >=5-gram exact match -> pure lookup linear verify (0 blk.40 draft calls!)
                        if (actual_d > MAX_MTP_DRAFTS) actual_d = std::min(MAX_MTP_DRAFTS, rem_gen - 1);
                        B = 1 + actual_d;
                        for (int i = 1; i < B; ++i) batch_parent[i] = i - 1;
                        eng.run_mtp_step(cur_tok, pos - 1, cur_h_slot, false);
                    } else {
                        // Hybrid Lookup + MTP Tree:
                        // Save any 4-gram (or fallback 3-gram) prompt-lookup candidate before running blk.40 chain!
                        int32_t lk_buf[4];
                        int lk_n = 0;
                        if (actual_d > 0) {
                            lk_n = std::min(actual_d, 3);
                            for (int k = 0; k < lk_n; ++k) lk_buf[k] = batch_toks[1 + k];
                        } else if (rem_gen >= 3) {
                            lk_n = pl_index.draft_3gram(eng.token_history, cur_tok, std::min(3, rem_gen - 1), lk_buf);
                        }

                        // Run Zero-Cost GPU-Chain Top-2 Leaf-Tree (0 extra blk.40 calls!)
                        int chain_exec = 0;
                        int max_nodes = std::min(MAX_VERIFY_B, rem_gen);
                        float p2_min = use_sampling ? 0.12f : 0.22f;
                        int max_leaves = use_sampling ? 2 : 1;
                        B = eng.run_mtp_draft_chain_leaf_tree(
                            cur_tok, pos - 1, cur_h_slot, n_d, max_nodes,
                            cfg.p_min, std::max(cfg.p_min, 0.80f), p2_min, max_leaves,
                            batch_toks, batch_parent, chain_exec);

                        // Graft short 3..4-gram lookup continuation into any free verify slots (<= MAX_VERIFY_B, <= 3 forks!)
                        if (lk_n > 0 && B < max_nodes) {
                            int cur_node = 0, lk_idx = 0;
                            // Walk existing tree nodes if lookup prefix already matches blk.40!
                            while (lk_idx < lk_n) {
                                int found = -1;
                                for (int s = cur_node + 1; s < B; ++s) {
                                    if (batch_parent[s] == cur_node && batch_toks[s] == lk_buf[lk_idx]) {
                                        found = s; break;
                                    }
                                }
                                if (found >= 0) { cur_node = found; ++lk_idx; }
                                else break;
                            }
                            if (lk_idx < lk_n) {
                                // Count existing distinct non-contiguous fork parents (must stay <= 4 for s_fork[4]!)
                                bool is_fork[MAX_VERIFY_B]{};
                                int n_forks = 0;
                                for (int s = 1; s < B; ++s) {
                                    int p = batch_parent[s];
                                    if (p >= 0 && p != s - 1 && !is_fork[p]) { is_fork[p] = true; ++n_forks; }
                                }
                                bool need_new_fork = (cur_node != B - 1) && !is_fork[cur_node];
                                if (!need_new_fork || n_forks < 4) {
                                    int p = cur_node;
                                    while (lk_idx < lk_n && B < max_nodes) {
                                        batch_toks[B] = lk_buf[lk_idx++];
                                        batch_parent[B] = p;
                                        p = B++;
                                    }
                                }
                            }
                        }

                        actual_d = B - 1;
                        for (int i = 1; i < B; ++i) if (batch_parent[i] != i - 1) { used_tree = true; break; }
                    }
                }
                res.drafts_total += actual_d;

                if (use_wmma_spec) {
                    eng.run_verify_wmma_spec(batch_toks, B, pos, /*need_topk64=*/use_sampling);
                } else if (used_tree) {
                    eng.run_verify_tree(batch_toks, batch_parent, B, pos, true);
                } else {
                    eng.run_verify(batch_toks, B, pos, true);
                }
                res.verify_rounds++;

                int n_acc = 0;
                int32_t win_toks[SPEC_WMMA_MAX_B];
                int32_t win_slots[MAX_VERIFY_B];
                int32_t next_tok_after_acc = 0;
                const int32_t* vtoks = use_wmma_spec ? eng.h_p_verify_toks : eng.h_verify_toks;

                if (use_wmma_spec) {
                    // Linear verification for B=24..128 WMMA spec verify
                    n_acc = 1;
                    win_toks[0] = batch_toks[0];
                    if (!use_sampling) {
                        for (int d = 0; d < actual_d; ++d) {
                            if (vtoks[d] == batch_toks[d + 1]) { win_toks[n_acc++] = batch_toks[d + 1]; }
                            else break;
                        }
                        next_tok_after_acc = vtoks[n_acc - 1];
                    } else {
                        std::uniform_real_distribution<double> u01(0.0, 1.0);
                        bool rejected = false;
                        std::vector<int32_t> tmp_hist = eng.token_history;
                        tmp_hist.push_back(batch_toks[0]);
                        for (int d = 0; d < actual_d; ++d) {
                            auto dist = build_filtered_dist(eng.h_p_topk_vals + d * 64, eng.h_p_topk_ids + d * 64, greq.sp, tmp_hist);
                            int32_t draft_id = batch_toks[d + 1];
                            float p_draft = 0.0f;
                            for (const auto& e : dist) { if (e.id == draft_id) { p_draft = e.prob; break; } }
                            if (u01(rng) < (double)p_draft) {
                                win_toks[n_acc++] = draft_id;
                                tmp_hist.push_back(draft_id);
                            } else {
                                next_tok_after_acc = sample_from_dist(dist, rng, (p_draft < 0.9999f) ? draft_id : -1);
                                rejected = true;
                                break;
                            }
                        }
                        if (!rejected) {
                            auto dist = build_filtered_dist(eng.h_p_topk_vals + actual_d * 64, eng.h_p_topk_ids + actual_d * 64, greq.sp, tmp_hist);
                            next_tok_after_acc = sample_from_dist(dist, rng);
                        }
                    }
                    // Adaptive B=32..128 window sizing!
                    if (n_acc >= (B * 9) / 10) spec_win_cap = std::min(SPEC_WMMA_MAX_B, spec_win_cap + 32);
                    else if (n_acc < B / 2)   spec_win_cap = std::max(32, spec_win_cap / 2);
                } else {
                    // Unified exact linear & Top-2 Leaf-Tree verification (B <= 8)!
                    if (use_sampling) eng.extract_topk64();
                    std::uniform_real_distribution<double> u01(0.0, 1.0);
                    std::vector<int32_t> tmp_hist;
                    if (use_sampling) tmp_hist = eng.token_history;
                    int cur = 0;
                    while (true) {
                        win_toks[n_acc] = batch_toks[cur];
                        win_slots[n_acc] = cur;
                        n_acc++;
                        if (use_sampling) tmp_hist.push_back(batch_toks[cur]);

                        int kids[MAX_VERIFY_B], nk = 0;
                        for (int s = cur + 1; s < B; ++s) {
                            if (batch_parent[s] == cur) kids[nk++] = s;
                        }
                        if (!use_sampling) {
                            int32_t vt = vtoks[cur];
                            int hit = -1;
                            for (int k = 0; k < nk; ++k) if (batch_toks[kids[k]] == vt) { hit = kids[k]; break; }
                            if (hit >= 0 && res.completion_tokens + n_acc < max_gen) { cur = hit; continue; }
                            next_tok_after_acc = vt;
                            break;
                        } else {
                            auto dist = build_filtered_dist(eng.h_topk_vals + cur * 64, eng.h_topk_ids + cur * 64, greq.sp, tmp_hist);
                            if (nk == 0 || res.completion_tokens + n_acc >= max_gen) {
                                next_tok_after_acc = sample_from_dist(dist, rng);
                                break;
                            }
                            // Exact lossless multi-child rejection sampling (accepts w.p. sum_k P(child_k)!)
                            double u = u01(rng), cum = 0.0;
                            int hit = -1;
                            int32_t tried[MAX_VERIFY_B];
                            int nt = 0;
                            for (int k = 0; k < nk; ++k) {
                                int32_t cid = batch_toks[kids[k]];
                                bool dup = false;
                                for (int j = 0; j < nt; ++j) if (tried[j] == cid) { dup = true; break; }
                                if (dup) continue;
                                tried[nt++] = cid;
                                float pc = 0.0f;
                                for (const auto& e : dist) { if (e.id == cid) { pc = e.prob; break; } }
                                cum += pc;
                                if (u < cum) { hit = kids[k]; break; }
                            }
                            if (hit >= 0) { cur = hit; continue; }
                            next_tok_after_acc = sample_from_dist_excl(dist, rng, tried, nt);
                            break;
                        }
                    }
                }

                res.drafts_accepted += (n_acc - 1);

                bool stopped = false;
                int emitted_this_round = 0;
                for (int t = 0; t < n_acc; ++t) {
                    emitted_this_round++;
                    if (handle_emitted_token(win_toks[t])) { stopped = true; break; }
                }

                // Commit accepted winning path to GDN/PLE/KV + sync blk.40 KV
                int n_commit = stopped ? emitted_this_round : n_acc;
                if (use_wmma_spec) {
                    eng.commit_wmma_spec(batch_toks, B, n_commit, pos, cur_h_slot, /*sync_mtp=*/true);
                    cur_h_slot = 0;
                } else {
                    eng.commit_accepted_tree(win_toks, win_slots, n_commit);
                    for (int t = 1; t < n_commit; ++t) {
                        eng.run_mtp_step(win_toks[t], pos - 1 + t, win_slots[t - 1], false);
                    }
                    cur_h_slot = win_slots[n_commit - 1];
                }
                pos += n_commit;
                cur_tok = next_tok_after_acc;

                if (stopped) break;
            }
        }
        eng.hip.hipStreamSynchronize(eng.stream);
        auto td1 = std::chrono::steady_clock::now();
        res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        res.reasoning_tokens = qparser.reasoning_tokens;

        // Save end-of-turn snapshot to RAM immediately (0.3 ms)
        if (!eng.token_history.empty() && cur_h_slot >= 0 && cur_h_slot < MAX_VERIFY_B) {
            eng.save_snapshot(cur_h_slot, cur_tok, /*save_topk=*/false, 0, /*persist_disk=*/false);
        }

        // Flush any remaining UTF-8 / open items & send final SSE terminal event FIRST (0 ms NVMe latency for client!)
        if (greq.format == ApiFormat::ChatCompletions || greq.format == ApiFormat::Responses) {
            qparser.finish(res.finish_reason == "length" || res.finish_reason == "cancelled");
        }
        if (greq.stream && client_alive) {
            if (greq.format == ApiFormat::Responses) {
                Json u = Json::object();
                u["input_tokens"] = res.prompt_tokens;
                Json idet = Json::object();
                idet["cached_tokens"] = res.cached_tokens;
                u["input_tokens_details"] = std::move(idet);
                u["output_tokens"] = res.completion_tokens;
                Json odet = Json::object();
                odet["reasoning_tokens"] = res.reasoning_tokens;
                u["output_tokens_details"] = std::move(odet);
                u["total_tokens"] = res.prompt_tokens + res.completion_tokens;

                if (res.finish_reason == "length") {
                    Json final_r = make_response_obj("incomplete", resp_outputs, &u, "max_output_tokens");
                    final_r["timings"] = make_timings_json(res);
                    Json ev = Json::object();
                    ev["response"] = std::move(final_r);
                    send_resp_event("response.incomplete", std::move(ev));
                } else {
                    Json final_r = make_response_obj("completed", resp_outputs, &u, "");
                    final_r["timings"] = make_timings_json(res);
                    Json ev = Json::object();
                    ev["response"] = std::move(final_r);
                    send_resp_event("response.completed", std::move(ev));
                }
            } else {
                if (!text_utf8_buf.empty()) {
                    emit_chat_delta("text", text_utf8_buf);
                    text_utf8_buf.clear();
                }
                Json fin = Json::object();
                fin["id"] = greq.req_id;
                fin["object"] = (greq.format == ApiFormat::ChatCompletions) ? "chat.completion.chunk" : "text_completion";
                fin["created"] = greq.created;
                fin["model"] = cfg.model_alias;
                Json c0 = Json::object();
                c0["index"] = 0;
                if (greq.format == ApiFormat::ChatCompletions) c0["delta"] = Json::object();
                else c0["text"] = "";
                c0["finish_reason"] = res.finish_reason;
                Json choices = Json::array();
                choices.push_back(std::move(c0));
                fin["choices"] = std::move(choices);
                if (greq.include_usage) {
                    Json u = Json::object();
                    u["prompt_tokens"] = res.prompt_tokens;
                    u["completion_tokens"] = res.completion_tokens;
                    u["total_tokens"] = res.prompt_tokens + res.completion_tokens;
                    Json pd = Json::object();
                    pd["cached_tokens"] = res.cached_tokens;
                    u["prompt_tokens_details"] = std::move(pd);
                    fin["usage"] = std::move(u);
                }
                fin["timings"] = make_timings_json(res);
                send_sse_chunk(greq.client_fd, fin);
                send_str(greq.client_fd, "data: [DONE]\n\n");
            }
        }

        // Persist shared <|im_end|> prefix + prompt + end-of-turn checkpoints to NVMe AFTER [DONE] has flushed!
        if (!eng.disk_cache_dir.empty()) {
            if (!prompt_msg_cps.empty()) {
                int cp_len = prompt_msg_cps.back();
                if (cp_len >= eng.disk_cache_min_tokens && cp_len < (int)greq.prompt_ids.size()) {
                    std::vector<int32_t> cp_toks(greq.prompt_ids.begin(), greq.prompt_ids.begin() + cp_len);
                    eng.persist_snapshot_for_tokens(cp_toks);
                }
            }
            eng.persist_snapshot_for_tokens(greq.prompt_ids);
            if (!eng.token_history.empty() && eng.token_history != greq.prompt_ids) {
                eng.persist_snapshot_for_tokens(eng.token_history);
            }
        }

        return res;
    }

    static Json make_timings_json(const GenResult& res) {
        Json t = Json::object();
        int eval_prompt = res.prompt_tokens - res.cached_tokens;
        t["prompt_n"] = eval_prompt;
        t["cache_n"] = res.cached_tokens;
        t["prompt_ms"] = res.prompt_ms;
        t["prompt_per_second"] = (res.prompt_ms > 0.0) ? (eval_prompt / (res.prompt_ms * 1e-3)) : 0.0;
        t["predicted_n"] = res.completion_tokens;
        t["predicted_ms"] = res.decode_ms;
        t["predicted_per_second"] = (res.decode_ms > 0.0) ? (res.completion_tokens / (res.decode_ms * 1e-3)) : 0.0;
        t["mtp_accept_rate"] = (res.drafts_total > 0) ? (100.0 * res.drafts_accepted / res.drafts_total) : 0.0;
        t["mtp_mean_len"] = (res.verify_rounds > 0) ? ((double)res.completion_tokens / res.verify_rounds) : 1.0;
        return t;
    }

    SamplingParams parse_sampling(const Json& body) const {
        SamplingParams sp;
        sp.temperature = (float)body.get_double("temperature", cfg.default_temp);
        sp.top_k = (int)body.get_int("top_k", 20);
        sp.top_p = (float)body.get_double("top_p", 0.95);
        sp.min_p = (float)body.get_double("min_p", 0.0);
        sp.repeat_penalty = (float)body.get_double("repeat_penalty", 1.0);
        sp.repeat_last_n = (int)body.get_int("repeat_last_n", 64);
        sp.seed = (uint64_t)body.get_int("seed", 0);
        return sp;
    }

    static std::vector<std::string> parse_stop(const Json& body) {
        std::vector<std::string> out;
        if (const Json* s = body.find("stop")) {
            if (s->is_string() && !s->sval.empty()) out.push_back(s->sval);
            else if (s->is_array()) {
                for (const auto& item : s->aval) if (item.is_string() && !item.sval.empty()) out.push_back(item.sval);
            }
        }
        return out;
    }

    void handle_client(int fd) {
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        HttpRequest req;
        if (!read_http_request(fd, req)) { ::close(fd); return; }

        if (req.method == "OPTIONS") {
            std::string resp = "HTTP/1.1 204 No Content\r\n"
                               "Access-Control-Allow-Origin: *\r\n"
                               "Access-Control-Allow-Headers: *\r\n"
                               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                               "Connection: close\r\n\r\n";
            send_str(fd, resp);
            ::close(fd);
            return;
        }

        try {
            if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
                Json j = Json::object();
                j["status"] = "ok";
                j["model"] = cfg.model_alias;
                j["mtp"] = cfg.mtp_n;
                j["ctx"] = eng.max_ctx;
                send_json_response(fd, 200, "OK", j);
            } else if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
                Json m = Json::object();
                m["id"] = cfg.model_alias;
                m["object"] = "model";
                m["created"] = (int64_t)std::time(nullptr);
                m["owned_by"] = "halo-qwen4";
                m["context_length"] = eng.max_ctx;
                Json data = Json::array();
                data.push_back(std::move(m));
                Json j = Json::object();
                j["object"] = "list";
                j["data"] = std::move(data);
                send_json_response(fd, 200, "OK", j);
            } else if (req.method == "GET" && req.path == "/props") {
                Json gs = Json::object();
                gs["n_ctx"] = eng.max_ctx;
                gs["temperature"] = cfg.default_temp;
                Json j = Json::object();
                j["default_generation_settings"] = std::move(gs);
                j["total_slots"] = 1;
                j["model_alias"] = cfg.model_alias;
                j["cache_slots"] = cfg.cache_slots;
                j["kv_cache_type"] = cfg.kv_q8 ? "q8_0" : "f16";
                j["disk_cache_dir"] = cfg.cache_dir;
                {
                    std::lock_guard<std::mutex> dlk(eng.disk_mtx);
                    j["disk_cache_checkpoints"] = (int)eng.disk_ckpts.size();
                }
                j["disk_cache_hits"] = (int64_t)eng.disk_cache_hits;
                send_json_response(fd, 200, "OK", j);
            } else if (req.method == "GET" && req.path == "/slots") {
                Json s0 = Json::object();
                s0["id"] = 0;
                s0["n_ctx"] = eng.max_ctx;
                s0["is_processing"] = false;
                Json arr = Json::array();
                arr.push_back(std::move(s0));
                send_json_response(fd, 200, "OK", arr);
            } else if (req.method == "POST" && req.path == "/tokenize") {
                Json body = Json::parse(req.body);
                std::string content = body.get_string("content");
                bool parse_sp = body.get_bool("parse_special", true);
                bool with_pieces = body.get_bool("with_pieces", false);
                auto ids = tok.encode(content, parse_sp);
                Json arr = Json::array();
                for (int32_t id : ids) {
                    if (with_pieces) {
                        Json item = Json::object();
                        item["id"] = id;
                        item["piece"] = tok.decode_token(id);
                        arr.push_back(std::move(item));
                    } else {
                        arr.push_back(id);
                    }
                }
                Json resp = Json::object();
                resp["tokens"] = std::move(arr);
                resp["count"] = (int)ids.size();
                send_json_response(fd, 200, "OK", resp);
            } else if (req.method == "POST" && req.path == "/detokenize") {
                Json body = Json::parse(req.body);
                std::vector<int32_t> ids;
                if (const Json* t = body.find("tokens"); t && t->is_array()) {
                    for (const auto& x : t->aval) if (x.is_number()) ids.push_back((int32_t)x.ival);
                }
                Json resp = Json::object();
                resp["content"] = tok.decode(ids);
                send_json_response(fd, 200, "OK", resp);
            } else if (req.method == "POST" && (req.path == "/v1/responses" || req.path == "/responses")) {
                Json body = Json::parse(req.body);

                ChatTemplateOptions opt;
                opt.reasoning_effort = cfg.default_reasoning_effort;
                opt.preserve_thinking = false;
                if (const Json* r = body.find("reasoning"); r && r->is_object()) {
                    if (r->has("effort")) opt.reasoning_effort = r->get_string("effort", opt.reasoning_effort);
                }
                if (body.has("reasoning_effort")) opt.reasoning_effort = body.get_string("reasoning_effort", opt.reasoning_effort);
                if (body.has("enable_thinking") && !body.get_bool("enable_thinking", true)) opt.reasoning_effort = "off";
                opt.reasoning_effort = normalize_reasoning_effort(opt.reasoning_effort);

                Json msgs = responses_input_to_chat_messages(body, opt);
                const Json* raw_tools = body.find("tools");
                Json norm_tools = normalize_tools_for_chat(raw_tools);

                GenRequest greq;
                greq.prompt_ids = apply_qwen4_chat_template(
                    tok, msgs, norm_tools.aval.empty() ? nullptr : &norm_tools, opt);
                greq.max_tokens = (int)body.get_int("max_output_tokens", body.get_int("max_tokens", 16384));
                greq.sp = parse_sampling(body);
                greq.stop_seqs = parse_stop(body);
                greq.format = ApiFormat::Responses;
                greq.started_in_think = (opt.reasoning_effort != "off");
                greq.stream = body.get_bool("stream", false);
                greq.include_usage = true;
                greq.tool_param_types = extract_tool_param_types(raw_tools);
                greq.req_id = "resp_halo_" + std::to_string(++req_seq);
                greq.created = (int64_t)std::time(nullptr);
                greq.client_fd = fd;

                GenResult res = run_generation(greq);
                printf("[halo-server] POST /v1/responses | prompt=%d (cached=%d, %.1f ms) | gen=%d (reason=%d) in %.1f ms (%.2f tok/s, mtp=%.1f%%, len=%.2f) | temp=%.2f stream=%d\n",
                       res.prompt_tokens, res.cached_tokens, res.prompt_ms,
                       res.completion_tokens, res.reasoning_tokens, res.decode_ms,
                       res.decode_ms > 0 ? res.completion_tokens / (res.decode_ms * 1e-3) : 0.0,
                       res.drafts_total > 0 ? 100.0 * res.drafts_accepted / res.drafts_total : 0.0,
                       res.verify_rounds > 0 ? (double)res.completion_tokens / res.verify_rounds : 1.0,
                       greq.sp.temperature, (int)greq.stream);
                fflush(stdout);

                if (!greq.stream) {
                    std::string raw = res.raw_text;
                    for (const auto& st : greq.stop_seqs) {
                        if (!st.empty() && raw.size() >= st.size() &&
                            raw.compare(raw.size() - st.size(), st.size(), st) == 0) {
                            raw.resize(raw.size() - st.size());
                            break;
                        }
                    }
                    auto parsed = parse_qwen4_output(raw, greq.started_in_think, tool_call_seq, &greq.tool_param_types);
                    Json output = Json::array();
                    if (!parsed.reasoning.empty()) {
                        Json rpart = Json::object();
                        rpart["type"] = "reasoning_text";
                        rpart["text"] = parsed.reasoning;
                        Json rcontent = Json::array();
                        rcontent.push_back(std::move(rpart));
                        Json ritem = Json::object();
                        ritem["id"] = "rs_halo_" + std::to_string(++item_seq);
                        ritem["type"] = "reasoning";
                        ritem["status"] = "completed";
                        ritem["summary"] = Json::array();
                        ritem["content"] = std::move(rcontent);
                        output.push_back(std::move(ritem));
                    }
                    if (!parsed.content.empty() || parsed.tool_calls.empty()) {
                        Json tpart = Json::object();
                        tpart["type"] = "output_text";
                        tpart["text"] = parsed.content;
                        tpart["annotations"] = Json::array();
                        Json mcontent = Json::array();
                        mcontent.push_back(std::move(tpart));
                        Json mitem = Json::object();
                        mitem["id"] = "msg_halo_" + std::to_string(++item_seq);
                        mitem["type"] = "message";
                        mitem["role"] = "assistant";
                        mitem["status"] = "completed";
                        mitem["content"] = std::move(mcontent);
                        output.push_back(std::move(mitem));
                    }
                    for (const auto& tc : parsed.tool_calls) {
                        Json fc = Json::object();
                        fc["id"] = "fc_" + tc.id;
                        fc["type"] = "function_call";
                        fc["call_id"] = tc.id;
                        fc["name"] = tc.name;
                        fc["arguments"] = tc.arguments_json;
                        fc["status"] = "completed";
                        output.push_back(std::move(fc));
                    }

                    Json usage = Json::object();
                    usage["input_tokens"] = res.prompt_tokens;
                    Json idet = Json::object();
                    idet["cached_tokens"] = res.cached_tokens;
                    usage["input_tokens_details"] = std::move(idet);
                    usage["output_tokens"] = res.completion_tokens;
                    Json odet = Json::object();
                    odet["reasoning_tokens"] = res.reasoning_tokens;
                    usage["output_tokens_details"] = std::move(odet);
                    usage["total_tokens"] = res.prompt_tokens + res.completion_tokens;

                    Json resp = Json::object();
                    resp["id"] = greq.req_id;
                    resp["object"] = "response";
                    resp["created_at"] = greq.created;
                    resp["status"] = (res.finish_reason == "length") ? "incomplete" : "completed";
                    resp["model"] = cfg.model_alias;
                    resp["output"] = std::move(output);
                    resp["error"] = nullptr;
                    if (res.finish_reason == "length") {
                        Json incd = Json::object();
                        incd["reason"] = "max_output_tokens";
                        resp["incomplete_details"] = std::move(incd);
                    } else {
                        resp["incomplete_details"] = nullptr;
                    }
                    resp["usage"] = std::move(usage);
                    resp["timings"] = make_timings_json(res);
                    send_json_response(fd, 200, "OK", resp);
                }
            } else if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
                Json body = Json::parse(req.body);
                const Json* msgs = body.find("messages");
                if (!msgs || !msgs->is_array()) throw std::runtime_error("Missing 'messages' array");

                ChatTemplateOptions opt;
                opt.reasoning_effort = cfg.default_reasoning_effort;
                opt.preserve_thinking = false;
                if (body.has("reasoning_effort")) opt.reasoning_effort = body.get_string("reasoning_effort", opt.reasoning_effort);
                if (body.has("enable_thinking") && !body.get_bool("enable_thinking", true)) opt.reasoning_effort = "off";
                if (const Json* ctk = body.find("chat_template_kwargs"); ctk && ctk->is_object()) {
                    if (ctk->has("reasoning_effort")) opt.reasoning_effort = ctk->get_string("reasoning_effort", opt.reasoning_effort);
                    if (ctk->has("enable_thinking") && !ctk->get_bool("enable_thinking", true)) opt.reasoning_effort = "off";
                    if (ctk->has("preserve_thinking")) opt.preserve_thinking = ctk->get_bool("preserve_thinking", false);
                }
                opt.reasoning_effort = normalize_reasoning_effort(opt.reasoning_effort);

                const Json* raw_tools = body.find("tools");
                GenRequest greq;
                greq.prompt_ids = apply_qwen4_chat_template(tok, *msgs, raw_tools, opt);
                greq.max_tokens = (int)body.get_int("max_completion_tokens", body.get_int("max_tokens", 2048));
                greq.sp = parse_sampling(body);
                greq.stop_seqs = parse_stop(body);
                greq.format = ApiFormat::ChatCompletions;
                greq.started_in_think = (opt.reasoning_effort != "off");
                greq.stream = body.get_bool("stream", false);
                if (const Json* so = body.find("stream_options"); so && so->is_object()) {
                    greq.include_usage = so->get_bool("include_usage", false);
                }
                greq.tool_param_types = extract_tool_param_types(raw_tools);
                greq.req_id = "chatcmpl-halo-" + std::to_string(++req_seq);
                greq.created = (int64_t)std::time(nullptr);
                greq.client_fd = fd;

                GenResult res = run_generation(greq);
                printf("[halo-server] POST /v1/chat/completions | prompt=%d (cached=%d, %.1f ms) | gen=%d in %.1f ms (%.2f tok/s, mtp=%.1f%%, len=%.2f) | temp=%.2f stream=%d\n",
                       res.prompt_tokens, res.cached_tokens, res.prompt_ms,
                       res.completion_tokens, res.decode_ms,
                       res.decode_ms > 0 ? res.completion_tokens / (res.decode_ms * 1e-3) : 0.0,
                       res.drafts_total > 0 ? 100.0 * res.drafts_accepted / res.drafts_total : 0.0,
                       res.verify_rounds > 0 ? (double)res.completion_tokens / res.verify_rounds : 1.0,
                       greq.sp.temperature, (int)greq.stream);
                fflush(stdout);

                if (!greq.stream) {
                    // Trim matched stop sequence if present
                    std::string raw = res.raw_text;
                    for (const auto& st : greq.stop_seqs) {
                        if (!st.empty() && raw.size() >= st.size() &&
                            raw.compare(raw.size() - st.size(), st.size(), st) == 0) {
                            raw.resize(raw.size() - st.size());
                            break;
                        }
                    }
                    auto parsed = parse_qwen4_output(raw, greq.started_in_think, tool_call_seq, &greq.tool_param_types);
                    if (!parsed.tool_calls.empty() && res.finish_reason == "stop") res.finish_reason = "tool_calls";

                    Json msg = Json::object();
                    msg["role"] = "assistant";
                    if (!parsed.reasoning.empty()) msg["reasoning_content"] = parsed.reasoning;
                    if (!parsed.content.empty() || parsed.tool_calls.empty()) msg["content"] = parsed.content;
                    else msg["content"] = nullptr;
                    if (!parsed.tool_calls.empty()) {
                        Json tcs = Json::array();
                        for (const auto& tc : parsed.tool_calls) {
                            Json tco = Json::object();
                            tco["id"] = tc.id;
                            tco["type"] = "function";
                            Json fn = Json::object();
                            fn["name"] = tc.name;
                            fn["arguments"] = tc.arguments_json;
                            tco["function"] = std::move(fn);
                            tcs.push_back(std::move(tco));
                        }
                        msg["tool_calls"] = std::move(tcs);
                    }

                    Json c0 = Json::object();
                    c0["index"] = 0;
                    c0["message"] = std::move(msg);
                    c0["finish_reason"] = res.finish_reason;
                    Json choices = Json::array();
                    choices.push_back(std::move(c0));

                    Json usage = Json::object();
                    usage["prompt_tokens"] = res.prompt_tokens;
                    usage["completion_tokens"] = res.completion_tokens;
                    usage["total_tokens"] = res.prompt_tokens + res.completion_tokens;
                    Json pd = Json::object();
                    pd["cached_tokens"] = res.cached_tokens;
                    usage["prompt_tokens_details"] = std::move(pd);

                    Json resp = Json::object();
                    resp["id"] = greq.req_id;
                    resp["object"] = "chat.completion";
                    resp["created"] = greq.created;
                    resp["model"] = cfg.model_alias;
                    resp["choices"] = std::move(choices);
                    resp["usage"] = std::move(usage);
                    resp["timings"] = make_timings_json(res);
                    send_json_response(fd, 200, "OK", resp);
                }
            } else if (req.method == "POST" && (req.path == "/v1/completions" || req.path == "/completions")) {
                Json body = Json::parse(req.body);
                std::string prompt = body.get_string("prompt");
                GenRequest greq;
                greq.prompt_ids = tok.encode(prompt, /*parse_special=*/true);
                greq.max_tokens = (int)body.get_int("max_tokens", 256);
                greq.sp = parse_sampling(body);
                greq.stop_seqs = parse_stop(body);
                greq.format = ApiFormat::TextCompletion;
                greq.started_in_think = false;
                greq.stream = body.get_bool("stream", false);
                if (const Json* so = body.find("stream_options"); so && so->is_object()) {
                    greq.include_usage = so->get_bool("include_usage", false);
                }
                greq.req_id = "cmpl-halo-" + std::to_string(++req_seq);
                greq.created = (int64_t)std::time(nullptr);
                greq.client_fd = fd;

                GenResult res = run_generation(greq);
                printf("[halo-server] POST /v1/completions | prompt=%d (cached=%d, %.1f ms) | gen=%d in %.1f ms (%.2f tok/s, mtp=%.1f%%, len=%.2f)\n",
                       res.prompt_tokens, res.cached_tokens, res.prompt_ms,
                       res.completion_tokens, res.decode_ms,
                       res.decode_ms > 0 ? res.completion_tokens / (res.decode_ms * 1e-3) : 0.0,
                       res.drafts_total > 0 ? 100.0 * res.drafts_accepted / res.drafts_total : 0.0,
                       res.verify_rounds > 0 ? (double)res.completion_tokens / res.verify_rounds : 1.0);
                fflush(stdout);

                if (!greq.stream) {
                    Json c0 = Json::object();
                    c0["index"] = 0;
                    c0["text"] = res.raw_text;
                    c0["finish_reason"] = res.finish_reason;
                    Json choices = Json::array();
                    choices.push_back(std::move(c0));

                    Json usage = Json::object();
                    usage["prompt_tokens"] = res.prompt_tokens;
                    usage["completion_tokens"] = res.completion_tokens;
                    usage["total_tokens"] = res.prompt_tokens + res.completion_tokens;
                    Json pd = Json::object();
                    pd["cached_tokens"] = res.cached_tokens;
                    usage["prompt_tokens_details"] = std::move(pd);

                    Json resp = Json::object();
                    resp["id"] = greq.req_id;
                    resp["object"] = "text_completion";
                    resp["created"] = greq.created;
                    resp["model"] = cfg.model_alias;
                    resp["choices"] = std::move(choices);
                    resp["usage"] = std::move(usage);
                    resp["timings"] = make_timings_json(res);
                    send_json_response(fd, 200, "OK", resp);
                }
            } else {
                Json err = Json::object();
                Json e = Json::object();
                e["message"] = "Not found: " + req.path;
                e["type"] = "not_found";
                err["error"] = std::move(e);
                send_json_response(fd, 404, "Not Found", err);
            }
        } catch (const std::exception& ex) {
            Json err = Json::object();
            Json e = Json::object();
            e["message"] = ex.what();
            e["type"] = "invalid_request_error";
            err["error"] = std::move(e);
            send_json_response(fd, 400, "Bad Request", err);
        }

        ::close(fd);
    }

    void serve() {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) throw std::runtime_error("socket() failed");
        g_listen_fd = fd;
        int opt = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)cfg.port);
        if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) <= 0) {
            ::close(fd);
            throw std::runtime_error("Invalid --host IP: " + cfg.host);
        }
        if (::bind(fd, (sockaddr*)&addr, sizeof(addr)) < 0) {
            ::close(fd);
            throw std::runtime_error("bind() failed on " + cfg.host + ":" + std::to_string(cfg.port));
        }
        if (::listen(fd, 32) < 0) {
            ::close(fd);
            throw std::runtime_error("listen() failed");
        }

        printf("[halo-server] Listening on http://%s:%d | model=%s | ctx=%d | mtp=%d | zero_copy=%d\n",
               cfg.host.c_str(), cfg.port, cfg.model_alias.c_str(), eng.max_ctx, cfg.mtp_n, (int)cfg.zero_copy);
        fflush(stdout);

        while (g_running.load()) {
            sockaddr_in caddr{};
            socklen_t clen = sizeof(caddr);
            int cfd = ::accept(fd, (sockaddr*)&caddr, &clen);
            if (cfd < 0) {
                if (!g_running.load()) break;
                continue;
            }
            // Spawn detached worker thread per HTTP connection (GPU work serialized cleanly via eng_mtx)
            std::thread([this, cfd]() { handle_client(cfd); }).detach();
        }
        ::close(fd);
        g_listen_fd = -1;
        printf("[halo-server] Shutdown complete.\n");
    }
};

} // namespace halo

int main(int argc, char** argv) {
    std::signal(SIGINT, halo::handle_sig);
    std::signal(SIGTERM, halo::handle_sig);
    std::signal(SIGPIPE, SIG_IGN);

    halo::ServerConfig cfg;
    if (const char* env_m = std::getenv("HALO_MODEL"); env_m && *env_m) cfg.model_path = env_m;
    if (const char* env_e = std::getenv("HALO_ENGRAM"); env_e && *env_e) cfg.engram_path = env_e;

    auto print_usage = [&](const char* argv0) {
        fprintf(stderr,
                "Usage: %s --model <path/to/model.gguf> [options]\n\n"
                "Required:\n"
                "  --model PATH              Path to Qwen4-35B-A3B GGUF (or set HALO_MODEL)\n\n"
                "Optional:\n"
                "  --engram PATH             Path to Qwen4 Engram Q8_0 GGUF (or set HALO_ENGRAM)\n"
                "  --no-engram               Disable Engram even if HALO_ENGRAM is set\n"
                "  --host IP                 Bind address (default: 127.0.0.1)\n"
                "  --port N                  Listen port (default: 9933)\n"
                "  --alias NAME              Model ID exposed by API (default: qwen4-35b-a3b)\n"
                "  --ctx N                   Max context window (default: 135320; up to 262144 with --kv-q8)\n"
                "  --kv-q8 / --kv-f16        Use Q8_0 quantized or FP16 KV cache (default: --kv-f16)\n"
                "  --mtp N                   MTP speculative draft length 0..6 (default: 6)\n"
                "  --p-min F                 MTP chain continuation confidence threshold (default: 0.48)\n"
                "  --zero-copy / --vram      UMA zero-copy mmap vs explicit VRAM copy (default: --zero-copy)\n"
                "  --cache-slots N           In-RAM prefix checkpoint slots (default: 16)\n"
                "  --cache-dir PATH          Enable async NVMe prefix checkpoint cache directory\n"
                "  --cache-max-gb F          NVMe cache size limit in GiB (default: 16.0)\n"
                "  --cache-min-tokens N      Min prefix length for NVMe checkpointing (default: 256)\n"
                "  --reasoning-effort LVL    Default reasoning effort: off|low|high|xhigh (default: high)\n"
                "  --temperature F           Default sampling temperature (default: 0.0)\n"
                "  -h, --help                Show this help\n\n"
                "Environment:\n"
                "  HALO_ROCM_DIR             Directory containing libamdhip64.so & libamd_comgr.so\n"
                "  HALO_HSACO_DIR            Directory for cached compiled gfx1151 HSACO binaries\n",
                argv0);
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "--host" && i + 1 < argc) cfg.host = argv[++i];
        else if (a == "--port" && i + 1 < argc) cfg.port = std::stoi(argv[++i]);
        else if (a == "--model" && i + 1 < argc) cfg.model_path = argv[++i];
        else if (a == "--engram" && i + 1 < argc) cfg.engram_path = argv[++i];
        else if (a == "--no-engram") cfg.engram_path.clear();
        else if (a == "--alias" && i + 1 < argc) cfg.model_alias = argv[++i];
        else if (a == "--ctx" && i + 1 < argc) cfg.ctx_len = std::stoi(argv[++i]);
        else if (a == "--mtp" && i + 1 < argc) cfg.mtp_n = std::clamp(std::stoi(argv[++i]), 0, halo::MAX_MTP_DRAFTS);
        else if (a == "--p-min" && i + 1 < argc) cfg.p_min = std::stof(argv[++i]);
        else if (a == "--zero-copy") cfg.zero_copy = true;
        else if (a == "--vram") cfg.zero_copy = false;
        else if (a == "--kv-q8") cfg.kv_q8 = true;
        else if (a == "--kv-f16") cfg.kv_q8 = false;
        else if (a == "--cache-slots" && i + 1 < argc) cfg.cache_slots = std::stoi(argv[++i]);
        else if (a == "--cache-dir" && i + 1 < argc) cfg.cache_dir = argv[++i];
        else if (a == "--cache-max-gb" && i + 1 < argc) cfg.cache_max_gb = std::stod(argv[++i]);
        else if (a == "--cache-min-tokens" && i + 1 < argc) cfg.cache_min_tokens = std::stoi(argv[++i]);
        else if (a == "--reasoning-effort" && i + 1 < argc) cfg.default_reasoning_effort = argv[++i];
        else if (a == "--temperature" && i + 1 < argc) cfg.default_temp = std::stof(argv[++i]);
    }
    if (cfg.model_path.empty()) {
        fprintf(stderr, "Error: --model PATH (or HALO_MODEL) is required.\n\n");
        print_usage(argv[0]);
        return 1;
    }

    try {
        halo::HaloServer srv;
        srv.init(cfg);
        srv.serve();
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[halo-server] FATAL: %s\n", e.what());
        return 1;
    }
}
