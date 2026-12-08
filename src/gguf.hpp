#pragma once
// Zero-copy mmap GGUF v3 parser + Qwen4 architecture metadata + detokenizer.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace halo {

enum class GgmlType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ4_NL = 20,
    IQ4_XS = 23,
    BF16 = 30,
};

inline const char* ggml_type_name(GgmlType t) {
    switch (t) {
        case GgmlType::F32: return "F32";
        case GgmlType::F16: return "F16";
        case GgmlType::Q4_0: return "Q4_0";
        case GgmlType::Q8_0: return "Q8_0";
        case GgmlType::Q4_K: return "Q4_K";
        case GgmlType::Q5_K: return "Q5_K";
        case GgmlType::Q6_K: return "Q6_K";
        case GgmlType::IQ4_NL: return "IQ4_NL";
        case GgmlType::BF16: return "BF16";
        default: return "OTHER";
    }
}

inline size_t ggml_block_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16: return 1;
        case GgmlType::Q4_0:
        case GgmlType::Q8_0:
        case GgmlType::IQ4_NL: return 32;
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K: return 256;
        default: throw std::runtime_error("Unsupported ggml_type block_size: " + std::to_string((int)t));
    }
}

inline size_t ggml_type_bytes(GgmlType t) {
    switch (t) {
        case GgmlType::F32: return 4;
        case GgmlType::F16: return 2;
        case GgmlType::BF16: return 2;
        case GgmlType::Q4_0: return 18;
        case GgmlType::Q8_0: return 34;     // 2 (f16 d) + 32 (int8 qs)
        case GgmlType::IQ4_NL: return 18;   // 2 (f16 d) + 16 (uint8 qs)
        case GgmlType::Q4_K: return 144;    // 2+2 (d,dmin) + 12 (scales) + 128 (qs)
        case GgmlType::Q5_K: return 176;    // 2+2 + 12 + 32 (qh) + 128 (qs)
        case GgmlType::Q6_K: return 210;    // 128 (ql) + 64 (qh) + 16 (scales) + 2 (d)
        default: throw std::runtime_error("Unsupported ggml_type bytes: " + std::to_string((int)t));
    }
}

inline size_t ggml_row_bytes(GgmlType t, uint64_t ne0) {
    size_t bs = ggml_block_size(t);
    return (ne0 / bs) * ggml_type_bytes(t);
}

struct TensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    GgmlType type = GgmlType::F32;
    uint64_t offset = 0; // relative to data_offset
    size_t nbytes = 0;
    const uint8_t* host_ptr = nullptr;
};

struct Qwen4HParams {
    int n_layer_all = 41;
    int n_layer = 40;
    int n_nextn = 1;
    int d_model = 2048;
    int vocab_size = 248320;
    int n_head = 16;
    int n_head_kv = 2;
    int head_dim = 256;
    int rope_dim = 64;
    float rope_freq_base = 10000000.0f;
    float rms_eps = 1e-6f;

    // Hyper-connections
    int hc_count = 4;
    int hc_low_rank = 256;

    // Gated DeltaNet
    int ssm_conv_kernel = 4;
    int ssm_state_size = 128;
    int ssm_group_count = 16;   // H_k
    int ssm_dt_rank = 32;       // H_v
    int ssm_inner_size = 4096;  // H_v * state_size

    // MoE
    int n_expert = 256;
    int n_expert_used = 8;
    int ffn_exp_dim = 512;
    int ffn_shexp_dim = 512;

    // Sparse Attention Indexer (QSA)
    int idx_n_head = 4;
    int idx_head_dim = 128;
    int idx_top_k = 2048;
    int idx_kpool = 4;

    // Engram (PLE)
    int ple_layer = 1;
    int ple_ngram_size = 3;
    int ple_heads_per_ngram = 8;
    int ple_n_heads = 16;
    int ple_head_dim = 128;
    int ple_conv_kernel = 4;
    int32_t ple_eos_token_id = 248044;
    int32_t eos_token_id = 248046;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab_sizes;

    std::vector<bool> is_recurrent;
    std::vector<int> compress_ratios;
};

struct GgufFile {
    int fd = -1;
    size_t file_size = 0;
    uint8_t* mmap_base = nullptr;
    size_t data_offset = 0;
    size_t alignment = 32;

    Qwen4HParams hp;
    std::vector<std::string> vocab;
    std::vector<int32_t> vocab_types;
    std::vector<std::string> merges;
    std::unordered_map<std::string, TensorInfo> tensors;

    ~GgufFile() { close_file(); }

    void close_file() {
        if (mmap_base && mmap_base != MAP_FAILED) {
            munmap(mmap_base, file_size);
            mmap_base = nullptr;
        }
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
    }

    void open_file(const std::string& path, bool load_vocab = false, bool load_merges = false) {
        close_file();
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open GGUF: " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        file_size = (size_t)st.st_size;
        mmap_base = static_cast<uint8_t*>(mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0));
        if (mmap_base == MAP_FAILED) {
            mmap_base = nullptr;
            throw std::runtime_error("mmap failed: " + path);
        }

        const uint8_t* p = mmap_base;
        const uint8_t* end = mmap_base + file_size;

        auto read_u8  = [&]() { uint8_t v = *p; p += 1; return v; };
        auto read_u16 = [&]() { uint16_t v; memcpy(&v, p, 2); p += 2; return v; };
        auto read_u32 = [&]() { uint32_t v; memcpy(&v, p, 4); p += 4; return v; };
        auto read_u64 = [&]() { uint64_t v; memcpy(&v, p, 8); p += 8; return v; };
        auto read_f32 = [&]() { float v; memcpy(&v, p, 4); p += 4; return v; };
        auto read_str = [&]() -> std::string {
            uint64_t len = read_u64();
            std::string s(reinterpret_cast<const char*>(p), len);
            p += len;
            return s;
        };

        if (memcmp(p, "GGUF", 4) != 0) throw std::runtime_error("Not a GGUF file: " + path);
        p += 4;
        uint32_t ver = read_u32();
        uint64_t n_tensors = read_u64();
        uint64_t n_kv = read_u64();
        (void)ver;

        std::function<void(uint32_t)> skip_val = [&](uint32_t vt) {
            switch (vt) {
                case 0: case 1: case 7: p += 1; break;
                case 2: case 3: p += 2; break;
                case 4: case 5: case 6: p += 4; break;
                case 10: case 11: case 12: p += 8; break;
                case 8: { uint64_t n = read_u64(); p += n; break; }
                case 9: {
                    uint32_t et = read_u32();
                    uint64_t cnt = read_u64();
                    size_t esz = 0;
                    if (et == 0 || et == 1 || et == 7) esz = 1;
                    else if (et == 2 || et == 3) esz = 2;
                    else if (et == 4 || et == 5 || et == 6) esz = 4;
                    else if (et == 10 || et == 11 || et == 12) esz = 8;
                    if (esz) p += esz * cnt;
                    else for (uint64_t i = 0; i < cnt; ++i) skip_val(et);
                    break;
                }
                default: throw std::runtime_error("Unknown GGUF val type " + std::to_string(vt));
            }
        };

        auto read_u64_arr = [&]() -> std::vector<uint64_t> {
            uint32_t et = read_u32();
            uint64_t cnt = read_u64();
            std::vector<uint64_t> out(cnt);
            for (uint64_t i = 0; i < cnt; ++i) {
                if (et == 4 || et == 5) out[i] = read_u32();
                else if (et == 10 || et == 11) out[i] = read_u64();
                else if (et == 0 || et == 7) out[i] = read_u8();
                else if (et == 2) out[i] = read_u16();
                else throw std::runtime_error("Unexpected array elem type " + std::to_string(et));
            }
            return out;
        };

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = read_str();
            uint32_t vt = read_u32();
            if (key == "general.alignment") {
                alignment = (vt == 4) ? read_u32() : read_u64();
            } else if (key == "qwen4exp.block_count") {
                hp.n_layer_all = (int)read_u32();
            } else if (key == "qwen4exp.nextn_predict_layers") {
                hp.n_nextn = (int)read_u32();
            } else if (key == "qwen4exp.embedding_length") {
                hp.d_model = (int)read_u32();
            } else if (key == "qwen4exp.attention.head_count") {
                hp.n_head = (int)read_u32();
            } else if (key == "qwen4exp.attention.head_count_kv") {
                hp.n_head_kv = (int)read_u32();
            } else if (key == "qwen4exp.attention.key_length") {
                hp.head_dim = (int)read_u32();
            } else if (key == "qwen4exp.rope.dimension_count") {
                hp.rope_dim = (int)read_u32();
            } else if (key == "qwen4exp.rope.freq_base") {
                hp.rope_freq_base = read_f32();
            } else if (key == "qwen4exp.attention.layer_norm_rms_epsilon") {
                hp.rms_eps = read_f32();
            } else if (key == "qwen4exp.expert_count") {
                hp.n_expert = (int)read_u32();
            } else if (key == "qwen4exp.expert_used_count") {
                hp.n_expert_used = (int)read_u32();
            } else if (key == "qwen4exp.expert_feed_forward_length") {
                hp.ffn_exp_dim = (int)read_u32();
            } else if (key == "qwen4exp.expert_shared_feed_forward_length") {
                hp.ffn_shexp_dim = (int)read_u32();
            } else if (key == "qwen4exp.hyper_connection.count") {
                hp.hc_count = (int)read_u32();
            } else if (key == "qwen4exp.hyper_connection.low_rank") {
                hp.hc_low_rank = (int)read_u32();
            } else if (key == "qwen4exp.ssm.conv_kernel") {
                hp.ssm_conv_kernel = (int)read_u32();
            } else if (key == "qwen4exp.ssm.state_size") {
                hp.ssm_state_size = (int)read_u32();
            } else if (key == "qwen4exp.ssm.group_count") {
                hp.ssm_group_count = (int)read_u32();
            } else if (key == "qwen4exp.ssm.time_step_rank") {
                hp.ssm_dt_rank = (int)read_u32();
            } else if (key == "qwen4exp.ssm.inner_size") {
                hp.ssm_inner_size = (int)read_u32();
            } else if (key == "qwen4exp.attention.indexer.head_count") {
                hp.idx_n_head = (int)read_u32();
            } else if (key == "qwen4exp.attention.indexer.key_length") {
                hp.idx_head_dim = (int)read_u32();
            } else if (key == "qwen4exp.attention.indexer.top_k") {
                hp.idx_top_k = (int)read_u32();
            } else if (key == "qwen4exp.attention.recurrent_layers" && vt == 9) {
                auto a = read_u64_arr();
                hp.is_recurrent.resize(a.size());
                for (size_t k = 0; k < a.size(); ++k) hp.is_recurrent[k] = (a[k] != 0);
            } else if (key == "qwen4exp.attention.compress_ratios" && vt == 9) {
                auto a = read_u64_arr();
                hp.compress_ratios.resize(a.size());
                for (size_t k = 0; k < a.size(); ++k) hp.compress_ratios[k] = (int)a[k];
            } else if (key == "qwen4exp.ple.layer_multipliers" && vt == 9) {
                hp.ple_multipliers = read_u64_arr();
            } else if (key == "qwen4exp.ple.head_offsets" && vt == 9) {
                auto a = read_u64_arr();
                hp.ple_head_offsets.resize(a.size());
                for (size_t k = 0; k < a.size(); ++k) hp.ple_head_offsets[k] = (uint32_t)a[k];
            } else if (key == "qwen4exp.ple.head_vocab_sizes" && vt == 9) {
                auto a = read_u64_arr();
                hp.ple_head_vocab_sizes.resize(a.size());
                for (size_t k = 0; k < a.size(); ++k) hp.ple_head_vocab_sizes[k] = (uint32_t)a[k];
            } else if (key == "qwen4exp.ple.eos_token_id") {
                hp.ple_eos_token_id = (int32_t)read_u32();
            } else if (key == "tokenizer.ggml.eos_token_id") {
                hp.eos_token_id = (int32_t)read_u32();
            } else if (load_vocab && key == "tokenizer.ggml.tokens" && vt == 9) {
                uint32_t et = read_u32();
                uint64_t cnt = read_u64();
                if (et != 8) throw std::runtime_error("Expected string array for tokens");
                vocab.resize(cnt);
                for (uint64_t k = 0; k < cnt; ++k) vocab[k] = read_str();
                hp.vocab_size = (int)cnt;
            } else if (load_merges && key == "tokenizer.ggml.token_type" && vt == 9) {
                uint32_t et = read_u32();
                uint64_t cnt = read_u64();
                vocab_types.resize(cnt);
                for (uint64_t k = 0; k < cnt; ++k) {
                    if (et == 4 || et == 5) vocab_types[k] = (int32_t)read_u32();
                    else if (et == 0 || et == 1 || et == 7) vocab_types[k] = (int32_t)read_u8();
                    else throw std::runtime_error("Unexpected token_type elem");
                }
            } else if (load_merges && key == "tokenizer.ggml.merges" && vt == 9) {
                uint32_t et = read_u32();
                uint64_t cnt = read_u64();
                if (et != 8) throw std::runtime_error("Expected string array for merges");
                merges.resize(cnt);
                for (uint64_t k = 0; k < cnt; ++k) merges[k] = read_str();
            } else {
                skip_val(vt);
            }
        }
        hp.n_layer = hp.n_layer_all - hp.n_nextn;

        std::vector<TensorInfo> list;
        list.reserve(n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = read_str();
            ti.n_dims = read_u32();
            for (uint32_t d = 0; d < ti.n_dims; ++d) ti.ne[d] = read_u64();
            ti.type = static_cast<GgmlType>(read_u32());
            ti.offset = read_u64();
            uint64_t rows = ti.ne[1] * ti.ne[2] * ti.ne[3];
            ti.nbytes = ggml_row_bytes(ti.type, ti.ne[0]) * rows;
            list.push_back(std::move(ti));
        }

        size_t cur_off = (size_t)(p - mmap_base);
        data_offset = (cur_off + alignment - 1) & ~(alignment - 1);
        for (auto& ti : list) {
            if (data_offset + ti.offset + ti.nbytes > file_size) {
                throw std::runtime_error("Tensor out of file bounds: " + ti.name);
            }
            ti.host_ptr = mmap_base + data_offset + ti.offset;
            tensors[ti.name] = ti;
        }
        (void)end;
    }

    const TensorInfo& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    bool has(const std::string& name) const { return tensors.find(name) != tensors.end(); }

    // Decode GPT-2 byte-level BPE token string to raw UTF-8 text.
    std::string decode_token(int32_t id) const {
        if (id < 0 || (size_t)id >= vocab.size()) return "";
        const std::string& tok = vocab[id];
        // Build byte-to-unicode inverse once
        static auto inv = []() {
            std::unordered_map<uint32_t, uint8_t> m;
            std::vector<int> bs;
            for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
            for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
            for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
            std::vector<int> cs = bs;
            int n = 0;
            for (int b = 0; b < 256; ++b) {
                if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                    bs.push_back(b);
                    cs.push_back(256 + n++);
                }
            }
            for (size_t i = 0; i < bs.size(); ++i) m[(uint32_t)cs[i]] = (uint8_t)bs[i];
            return m;
        }();
        std::string out;
        for (size_t i = 0; i < tok.size();) {
            uint32_t cp = 0;
            uint8_t c = (uint8_t)tok[i];
            if (c < 0x80) { cp = c; i += 1; }
            else if ((c & 0xE0) == 0xC0 && i + 1 < tok.size()) {
                cp = ((c & 0x1F) << 6) | ((uint8_t)tok[i + 1] & 0x3F); i += 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < tok.size()) {
                cp = ((c & 0x0F) << 12) | (((uint8_t)tok[i + 1] & 0x3F) << 6) | ((uint8_t)tok[i + 2] & 0x3F); i += 3;
            } else { cp = c; i += 1; }
            auto it = inv.find(cp);
            if (it != inv.end()) out.push_back((char)it->second);
            else out.push_back((char)c);
        }
        return out;
    }
};

} // namespace halo
