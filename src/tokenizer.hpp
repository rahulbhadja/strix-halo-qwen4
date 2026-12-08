#pragma once
// Exact Qwen4 GPT-2 Byte-Level BPE Tokenizer + Streaming UTF-8 Detokenizer.
// Zero external dependencies; integer-keyed BPE merge table built from GGUF metadata.

#include "gguf.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace halo {

class Qwen4Tokenizer {
public:
    const GgufFile* gguf = nullptr;

    std::unordered_map<std::string_view, int32_t> str_to_id;
    struct MergeEntry { uint32_t rank; int32_t merged_id; };
    std::unordered_map<uint64_t, MergeEntry> merge_map;

    int32_t byte_to_id[256]{};
    std::string byte_to_bpe[256];
    std::unordered_map<uint32_t, uint8_t> bpe_cp_to_byte;

    // Special tokens (token_type == 3 control / 4 user_defined) sorted longest-first
    struct SpecialTok { std::string text; int32_t id; };
    std::vector<SpecialTok> special_tokens;

    // Cached Qwen4 control token IDs
    int32_t id_endoftext = 248044;
    int32_t id_im_start  = 248045;
    int32_t id_im_end    = 248046;
    int32_t id_tool_call = 248058;
    int32_t id_tool_call_end = 248059;
    int32_t id_think     = 248068;
    int32_t id_think_end = 248069;

    static std::string utf8_encode(uint32_t cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back((char)cp);
        } else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xF0 | (cp >> 18)));
            s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    static uint32_t utf8_decode(const char* s, size_t len, size_t& pos) {
        uint8_t c = (uint8_t)s[pos];
        if (c < 0x80) { pos += 1; return c; }
        if ((c & 0xE0) == 0xC0 && pos + 1 < len) {
            uint32_t cp = ((uint32_t)(c & 0x1F) << 6) | ((uint8_t)s[pos + 1] & 0x3F);
            pos += 2; return cp;
        }
        if ((c & 0xF0) == 0xE0 && pos + 2 < len) {
            uint32_t cp = ((uint32_t)(c & 0x0F) << 12) | (((uint32_t)(uint8_t)s[pos + 1] & 0x3F) << 6) | ((uint8_t)s[pos + 2] & 0x3F);
            pos += 3; return cp;
        }
        if ((c & 0xF8) == 0xF0 && pos + 3 < len) {
            uint32_t cp = ((uint32_t)(c & 0x07) << 18) | (((uint32_t)(uint8_t)s[pos + 1] & 0x3F) << 12)
                        | (((uint32_t)(uint8_t)s[pos + 2] & 0x3F) << 6) | ((uint8_t)s[pos + 3] & 0x3F);
            pos += 4; return cp;
        }
        pos += 1;
        return c;
    }

    static bool is_unicode_letter(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp < 0x80) return false;
        // Latin-1 Supplement letters (excluding punctuation/symbols 0xD7, 0xF7)
        if (cp >= 0x00C0 && cp <= 0x024F && cp != 0x00D7 && cp != 0x00F7) return true;
        // Greek, Cyrillic, Armenian, Hebrew, Arabic, Devanagari, etc.
        if (cp >= 0x0370 && cp <= 0x1FFF) return true;
        // Hiragana, Katakana, Bopomofo, Hangul Jamo, CJK Unified Ideographs, Hangul Syllables
        if ((cp >= 0x3040 && cp <= 0x309F) || (cp >= 0x30A0 && cp <= 0x30FF)) return true;
        if (cp >= 0x3400 && cp <= 0x4DBF) return true;
        if (cp >= 0x4E00 && cp <= 0x9FFF) return true;
        if (cp >= 0xAC00 && cp <= 0xD7AF) return true;
        if (cp >= 0xF900 && cp <= 0xFAFF) return true;
        if (cp >= 0x20000 && cp <= 0x2FA1F) return true;
        return false;
    }

    static bool is_unicode_number(uint32_t cp) {
        if (cp >= '0' && cp <= '9') return true;
        if (cp >= 0xFF10 && cp <= 0xFF19) return true; // fullwidth digits
        if (cp >= 0x0660 && cp <= 0x0669) return true; // Arabic-Indic
        return false;
    }

    static bool is_unicode_space(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f'
            || cp == 0x00A0 || cp == 0x2000 || cp == 0x2001 || cp == 0x2002 || cp == 0x2003
            || cp == 0x2009 || cp == 0x200A || cp == 0x202F || cp == 0x3000;
    }

    void init(const GgufFile& g) {
        gguf = &g;
        // 1. GPT-2 byte <-> unicode bijection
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
        bpe_cp_to_byte.clear();
        for (size_t i = 0; i < bs.size(); ++i) {
            byte_to_bpe[bs[i]] = utf8_encode((uint32_t)cs[i]);
            bpe_cp_to_byte[(uint32_t)cs[i]] = (uint8_t)bs[i];
        }

        // 2. Vocab string_view -> id + special tokens
        str_to_id.clear();
        str_to_id.reserve(g.vocab.size() * 2);
        special_tokens.clear();
        for (size_t i = 0; i < g.vocab.size(); ++i) {
            str_to_id[g.vocab[i]] = (int32_t)i;
            bool is_ctrl = (!g.vocab_types.empty() && i < g.vocab_types.size() &&
                            (g.vocab_types[i] == 3 || g.vocab_types[i] == 4));
            if (is_ctrl && !g.vocab[i].empty() && g.vocab[i].rfind("[PAD", 0) != 0) {
                special_tokens.push_back({g.vocab[i], (int32_t)i});
            }
        }
        std::sort(special_tokens.begin(), special_tokens.end(),
                  [](const SpecialTok& a, const SpecialTok& b) { return a.text.size() > b.text.size(); });

        for (int b = 0; b < 256; ++b) {
            auto it = str_to_id.find(byte_to_bpe[b]);
            byte_to_id[b] = (it != str_to_id.end()) ? it->second : 0;
        }

        auto lookup = [&](const char* s, int32_t fallback) {
            auto it = str_to_id.find(s);
            return (it != str_to_id.end()) ? it->second : fallback;
        };
        id_endoftext     = lookup("<|endoftext|>", 248044);
        id_im_start      = lookup("<|im_start|>", 248045);
        id_im_end        = lookup("<|im_end|>", 248046);
        id_tool_call     = lookup("<tool_call>", 248058);
        id_tool_call_end = lookup("</tool_call>", 248059);
        id_think         = lookup("<think>", 248068);
        id_think_end     = lookup("</think>", 248069);

        // 3. Integer-keyed BPE merge table
        merge_map.clear();
        merge_map.reserve(g.merges.size() * 2);
        std::string tmp;
        for (uint32_t rank = 0; rank < g.merges.size(); ++rank) {
            const std::string& m = g.merges[rank];
            size_t sp = m.find(' ');
            if (sp == std::string::npos) continue;
            std::string_view a(m.data(), sp);
            std::string_view b(m.data() + sp + 1, m.size() - sp - 1);
            auto ita = str_to_id.find(a);
            auto itb = str_to_id.find(b);
            if (ita == str_to_id.end() || itb == str_to_id.end()) continue;
            tmp.assign(a);
            tmp.append(b);
            auto itab = str_to_id.find(tmp);
            if (itab == str_to_id.end()) continue;
            uint64_t key = ((uint64_t)(uint32_t)ita->second << 32) | (uint32_t)itb->second;
            merge_map.emplace(key, MergeEntry{rank, itab->second});
        }
    }

    // Exact Qwen4 pre-tokenizer splitter:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    static void pretokenize_qwen4(std::string_view text, std::vector<std::string_view>& pieces) {
        const char* s = text.data();
        const size_t n = text.size();

        // Decode codepoints + byte offsets once for clean lookahead
        std::vector<uint32_t> cps;
        std::vector<size_t> offs;
        cps.reserve(n);
        offs.reserve(n + 1);
        for (size_t p = 0; p < n; ) {
            offs.push_back(p);
            cps.push_back(utf8_decode(s, n, p));
        }
        offs.push_back(n);
        const size_t m = cps.size();

        auto lower_ascii = [](uint32_t c) -> uint32_t {
            return (c >= 'A' && c <= 'Z') ? (c + 32) : c;
        };

        size_t i = 0;
        while (i < m) {
            size_t start = i;
            uint32_t c0 = cps[i];

            // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (c0 == '\'' && i + 1 < m) {
                uint32_t c1 = lower_ascii(cps[i + 1]);
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    i += 2;
                    pieces.emplace_back(s + offs[start], offs[i] - offs[start]);
                    continue;
                }
                if (i + 2 < m) {
                    uint32_t c2 = lower_ascii(cps[i + 2]);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        i += 3;
                        pieces.emplace_back(s + offs[start], offs[i] - offs[start]);
                        continue;
                    }
                }
            }

            // 2. [^\r\n\p{L}\p{N}]?\p{L}+
            if (is_unicode_letter(c0)) {
                ++i;
                while (i < m && is_unicode_letter(cps[i])) ++i;
                pieces.emplace_back(s + offs[start], offs[i] - offs[start]);
                continue;
            }
            if (c0 != '\r' && c0 != '\n' && !is_unicode_number(c0) && i + 1 < m && is_unicode_letter(cps[i + 1])) {
                i += 2;
                while (i < m && is_unicode_letter(cps[i])) ++i;
                pieces.emplace_back(s + offs[start], offs[i] - offs[start]);
                continue;
            }

            // 3. \p{N} (single digit!)
            if (is_unicode_number(c0)) {
                ++i;
                pieces.emplace_back(s + offs[start], offs[i] - offs[start]);
                continue;
            }

            // 4. ' '?[^\s\p{L}\p{N}]+[\r\n]*
            auto is_punct = [&](uint32_t c) {
                return !is_unicode_space(c) && !is_unicode_letter(c) && !is_unicode_number(c);
            };
            if (is_punct(c0) || (c0 == ' ' && i + 1 < m && is_punct(cps[i + 1]))) {
                if (c0 == ' ') ++i;
                while (i < m && is_punct(cps[i])) ++i;
                while (i < m && (cps[i] == '\r' || cps[i] == '\n')) ++i;
                pieces.emplace_back(s + offs[start], offs[i] - offs[start]);
                continue;
            }

            // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
            if (is_unicode_space(c0)) {
                size_t j = i;
                size_t last_nl = std::string::npos;
                while (j < m && is_unicode_space(cps[j])) {
                    if (cps[j] == '\r' || cps[j] == '\n') last_nl = j;
                    ++j;
                }
                if (last_nl != std::string::npos) {
                    // \s*[\r\n]+ matches up through the last contiguous newline in this whitespace run
                    // More precisely: take \s* followed by all contiguous [\r\n]+ starting at first newline
                    size_t k = i;
                    while (k < j && cps[k] != '\r' && cps[k] != '\n') ++k;
                    while (k < j && (cps[k] == '\r' || cps[k] == '\n')) ++k;
                    i = k;
                } else if (j < m && j > i + 1) {
                    // \s+(?!\S): leave the final single space attached to the following word/punct!
                    i = j - 1;
                } else {
                    i = j;
                }
                pieces.emplace_back(s + offs[start], offs[i] - offs[start]);
                continue;
            }

            // Fallback single codepoint
            ++i;
            pieces.emplace_back(s + offs[start], offs[i] - offs[start]);
        }
    }

    // Fast O(L log L) priority-queue integer BPE encoding of a single pre-tokenized piece
    void bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const {
        if (piece.empty()) return;
        const size_t L = piece.size();
        if (L == 1) {
            out.push_back(byte_to_id[(uint8_t)piece[0]]);
            return;
        }
        // Fast path: check if entire piece is directly in vocab (after byte->bpe)
        if (L <= 48) {
            std::string bpe_str;
            bpe_str.reserve(L * 2);
            for (unsigned char c : piece) bpe_str.append(byte_to_bpe[c]);
            auto it = str_to_id.find(bpe_str);
            if (it != str_to_id.end()) {
                out.push_back(it->second);
                return;
            }
        }

        // Doubly linked list of symbol IDs + min-heap of mergeable adjacent pairs
        std::vector<int32_t> sym(L);
        std::vector<int32_t> prev(L), next(L);
        std::vector<uint8_t> alive(L, 1);
        for (size_t i = 0; i < L; ++i) {
            sym[i] = byte_to_id[(uint8_t)piece[i]];
            prev[i] = (int32_t)i - 1;
            next[i] = (i + 1 < L) ? (int32_t)(i + 1) : -1;
        }

        struct Cand {
            uint32_t rank;
            int32_t left;
            int32_t right;
            int32_t merged;
            bool operator>(const Cand& o) const {
                return (rank != o.rank) ? (rank > o.rank) : (left > o.left);
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
        auto try_push = [&](int32_t l, int32_t r) {
            if (l < 0 || r < 0) return;
            uint64_t key = ((uint64_t)(uint32_t)sym[l] << 32) | (uint32_t)sym[r];
            auto it = merge_map.find(key);
            if (it != merge_map.end()) pq.push({it->second.rank, l, r, it->second.merged_id});
        };

        for (size_t i = 0; i + 1 < L; ++i) try_push((int32_t)i, (int32_t)(i + 1));

        while (!pq.empty()) {
            Cand c = pq.top();
            pq.pop();
            if (!alive[c.left] || !alive[c.right] || next[c.left] != c.right) continue;
            // Verify sym didn't change since push
            uint64_t key = ((uint64_t)(uint32_t)sym[c.left] << 32) | (uint32_t)sym[c.right];
            auto it = merge_map.find(key);
            if (it == merge_map.end() || it->second.merged_id != c.merged) continue;

            sym[c.left] = c.merged;
            alive[c.right] = 0;
            int32_t nr = next[c.right];
            next[c.left] = nr;
            if (nr >= 0) prev[nr] = c.left;
            try_push(prev[c.left], c.left);
            try_push(c.left, nr);
        }

        for (int32_t i = 0; i >= 0; i = next[i]) {
            if (alive[i]) out.push_back(sym[i]);
        }
    }

    void encode_plain(std::string_view text, std::vector<int32_t>& out) const {
        if (text.empty()) return;
        std::vector<std::string_view> pieces;
        pieces.reserve(text.size() / 3 + 8);
        pretokenize_qwen4(text, pieces);
        for (auto p : pieces) bpe_encode_piece(p, out);
    }

    std::vector<int32_t> encode(std::string_view text, bool parse_special = true) const {
        std::vector<int32_t> out;
        out.reserve(text.size() / 3 + 16);
        if (!parse_special || special_tokens.empty()) {
            encode_plain(text, out);
            return out;
        }
        // Split around special tokens (exact longest match at earliest occurrence)
        size_t pos = 0;
        while (pos < text.size()) {
            size_t best_pos = std::string_view::npos;
            size_t best_len = 0;
            int32_t best_id = -1;
            // Fast scan: Qwen4 special tokens all start with '<'
            size_t search = pos;
            while (search < text.size()) {
                size_t lt = text.find('<', search);
                if (lt == std::string_view::npos) break;
                for (const auto& sp : special_tokens) {
                    if (lt + sp.text.size() <= text.size() &&
                        text.substr(lt, sp.text.size()) == sp.text) {
                        best_pos = lt;
                        best_len = sp.text.size();
                        best_id = sp.id;
                        break; // sorted longest-first
                    }
                }
                if (best_pos != std::string_view::npos) break;
                search = lt + 1;
            }
            if (best_pos == std::string_view::npos) {
                encode_plain(text.substr(pos), out);
                break;
            }
            if (best_pos > pos) encode_plain(text.substr(pos, best_pos - pos), out);
            out.push_back(best_id);
            pos = best_pos + best_len;
        }
        return out;
    }

    std::string decode_token(int32_t id) const {
        if (!gguf || id < 0 || (size_t)id >= gguf->vocab.size()) return "";
        if (!gguf->vocab_types.empty() && (size_t)id < gguf->vocab_types.size() &&
            (gguf->vocab_types[id] == 3 || gguf->vocab_types[id] == 4)) {
            return gguf->vocab[id];
        }
        const std::string& tok = gguf->vocab[id];
        std::string out;
        out.reserve(tok.size());
        for (size_t i = 0; i < tok.size(); ) {
            uint32_t cp = utf8_decode(tok.data(), tok.size(), i);
            auto it = bpe_cp_to_byte.find(cp);
            if (it != bpe_cp_to_byte.end()) out.push_back((char)it->second);
            else out.append(utf8_encode(cp));
        }
        return out;
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) out.append(decode_token(id));
        return out;
    }

    // Hold incomplete trailing UTF-8 bytes so SSE deltas are always valid UTF-8!
    static std::string pop_valid_utf8(std::string& buf) {
        size_t n = buf.size();
        if (n == 0) return "";
        // Inspect up to last 3 bytes to see if there's an incomplete trailing UTF-8 sequence
        size_t valid_end = n;
        for (size_t back = 1; back <= 3 && back <= n; ++back) {
            uint8_t c = (uint8_t)buf[n - back];
            if ((c & 0xC0) == 0x80) continue; // continuation byte
            size_t expected = 1;
            if ((c & 0xE0) == 0xC0) expected = 2;
            else if ((c & 0xF0) == 0xE0) expected = 3;
            else if ((c & 0xF8) == 0xF0) expected = 4;
            if (back < expected) valid_end = n - back;
            break;
        }
        if (valid_end == 0) return "";
        std::string ready = buf.substr(0, valid_end);
        buf.erase(0, valid_end);
        return ready;
    }
};

} // namespace halo
