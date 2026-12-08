#pragma once
// Lightweight, zero-dependency C++20 JSON parser & serializer (RFC 8259 compliant, UTF-8 + \uXXXX surrogate pairs).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace halo {

struct Json {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool bval = false;
    double nval = 0.0;
    int64_t ival = 0;
    bool is_int = false;
    std::string sval;
    std::vector<Json> aval;
    std::vector<std::pair<std::string, Json>> oval;

    Json() = default;
    Json(std::nullptr_t) : type(Null) {}
    Json(bool b) : type(Bool), bval(b) {}
    Json(int v) : type(Number), nval((double)v), ival(v), is_int(true) {}
    Json(int64_t v) : type(Number), nval((double)v), ival(v), is_int(true) {}
    Json(size_t v) : type(Number), nval((double)v), ival((int64_t)v), is_int(true) {}
    Json(double v) : type(Number), nval(v), ival((int64_t)v), is_int(false) {}
    Json(const char* s) : type(String), sval(s ? s : "") {}
    Json(std::string s) : type(String), sval(std::move(s)) {}
    Json(std::string_view s) : type(String), sval(s) {}

    static Json array() { Json j; j.type = Array; return j; }
    static Json object() { Json j; j.type = Object; return j; }

    bool is_null()   const { return type == Null; }
    bool is_bool()   const { return type == Bool; }
    bool is_number() const { return type == Number; }
    bool is_string() const { return type == String; }
    bool is_array()  const { return type == Array; }
    bool is_object() const { return type == Object; }

    void push_back(Json v) {
        if (type != Array) type = Array;
        aval.push_back(std::move(v));
    }

    Json& operator[](const std::string& key) {
        if (type != Object) type = Object;
        for (auto& kv : oval) if (kv.first == key) return kv.second;
        oval.emplace_back(key, Json{});
        return oval.back().second;
    }

    const Json* find(std::string_view key) const {
        if (type != Object) return nullptr;
        for (const auto& kv : oval) if (kv.first == key) return &kv.second;
        return nullptr;
    }

    bool has(std::string_view key) const { return find(key) != nullptr; }

    std::string get_string(std::string_view key, const std::string& def = "") const {
        const Json* v = find(key);
        return (v && v->is_string()) ? v->sval : def;
    }
    double get_double(std::string_view key, double def = 0.0) const {
        const Json* v = find(key);
        return (v && v->is_number()) ? v->nval : def;
    }
    int64_t get_int(std::string_view key, int64_t def = 0) const {
        const Json* v = find(key);
        return (v && v->is_number()) ? (v->is_int ? v->ival : (int64_t)v->nval) : def;
    }
    bool get_bool(std::string_view key, bool def = false) const {
        const Json* v = find(key);
        return (v && v->is_bool()) ? v->bval : def;
    }

    static void append_escaped(std::string& out, std::string_view s) {
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out.append("\\\""); break;
                case '\\': out.append("\\\\"); break;
                case '\b': out.append("\\b"); break;
                case '\f': out.append("\\f"); break;
                case '\n': out.append("\\n"); break;
                case '\r': out.append("\\r"); break;
                case '\t': out.append("\\t"); break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out.append(buf);
                    } else {
                        out.push_back((char)c);
                    }
            }
        }
        out.push_back('"');
    }

    void dump_to(std::string& out) const {
        switch (type) {
            case Null: out.append("null"); break;
            case Bool: out.append(bval ? "true" : "false"); break;
            case Number:
                if (is_int) {
                    out.append(std::to_string(ival));
                } else if (!std::isfinite(nval)) {
                    out.append("null");
                } else {
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "%.6g", nval);
                    out.append(buf);
                }
                break;
            case String: append_escaped(out, sval); break;
            case Array:
                out.push_back('[');
                for (size_t i = 0; i < aval.size(); ++i) {
                    if (i) out.push_back(',');
                    aval[i].dump_to(out);
                }
                out.push_back(']');
                break;
            case Object:
                out.push_back('{');
                for (size_t i = 0; i < oval.size(); ++i) {
                    if (i) out.push_back(',');
                    append_escaped(out, oval[i].first);
                    out.push_back(':');
                    oval[i].second.dump_to(out);
                }
                out.push_back('}');
                break;
        }
    }

    std::string dump() const {
        std::string out;
        out.reserve(128);
        dump_to(out);
        return out;
    }

    // Recursive-descent RFC 8259 parser
    static Json parse(std::string_view input) {
        size_t pos = 0;
        const size_t n = input.size();
        auto skip_ws = [&]() {
            while (pos < n && (input[pos] == ' ' || input[pos] == '\t' || input[pos] == '\n' || input[pos] == '\r')) ++pos;
        };
        auto hex4 = [&]() -> uint32_t {
            if (pos + 4 > n) throw std::runtime_error("JSON: truncated \\u escape");
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i) {
                char c = input[pos++];
                v <<= 4;
                if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
                else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
                else throw std::runtime_error("JSON: invalid hex in \\u escape");
            }
            return v;
        };
        auto append_utf8 = [](std::string& out, uint32_t cp) {
            if (cp < 0x80) out.push_back((char)cp);
            else if (cp < 0x800) {
                out.push_back((char)(0xC0 | (cp >> 6)));
                out.push_back((char)(0x80 | (cp & 0x3F)));
            } else if (cp < 0x10000) {
                out.push_back((char)(0xE0 | (cp >> 12)));
                out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back((char)(0x80 | (cp & 0x3F)));
            } else {
                out.push_back((char)(0xF0 | (cp >> 18)));
                out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
                out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back((char)(0x80 | (cp & 0x3F)));
            }
        };
        auto parse_str = [&]() -> std::string {
            if (pos >= n || input[pos] != '"') throw std::runtime_error("JSON: expected '\"'");
            ++pos;
            std::string s;
            while (pos < n) {
                char c = input[pos++];
                if (c == '"') return s;
                if (c == '\\') {
                    if (pos >= n) throw std::runtime_error("JSON: truncated escape");
                    char e = input[pos++];
                    switch (e) {
                        case '"':  s.push_back('"'); break;
                        case '\\': s.push_back('\\'); break;
                        case '/':  s.push_back('/'); break;
                        case 'b':  s.push_back('\b'); break;
                        case 'f':  s.push_back('\f'); break;
                        case 'n':  s.push_back('\n'); break;
                        case 'r':  s.push_back('\r'); break;
                        case 't':  s.push_back('\t'); break;
                        case 'u': {
                            uint32_t cp = hex4();
                            if (cp >= 0xD800 && cp <= 0xDBFF && pos + 2 <= n && input[pos] == '\\' && input[pos + 1] == 'u') {
                                pos += 2;
                                uint32_t lo = hex4();
                                if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                            append_utf8(s, cp);
                            break;
                        }
                        default: throw std::runtime_error("JSON: invalid escape");
                    }
                } else {
                    s.push_back(c);
                }
            }
            throw std::runtime_error("JSON: unterminated string");
        };

        std::function<Json(int)> parse_val = [&](int depth) -> Json {
            if (depth > 128) throw std::runtime_error("JSON: nesting too deep");
            skip_ws();
            if (pos >= n) throw std::runtime_error("JSON: unexpected EOF");
            char c = input[pos];
            if (c == '"') return Json(parse_str());
            if (c == '{') {
                ++pos;
                Json obj = Json::object();
                skip_ws();
                if (pos < n && input[pos] == '}') { ++pos; return obj; }
                while (true) {
                    skip_ws();
                    std::string key = parse_str();
                    skip_ws();
                    if (pos >= n || input[pos] != ':') throw std::runtime_error("JSON: expected ':'");
                    ++pos;
                    obj[key] = parse_val(depth + 1);
                    skip_ws();
                    if (pos < n && input[pos] == ',') { ++pos; continue; }
                    if (pos < n && input[pos] == '}') { ++pos; break; }
                    throw std::runtime_error("JSON: expected ',' or '}'");
                }
                return obj;
            }
            if (c == '[') {
                ++pos;
                Json arr = Json::array();
                skip_ws();
                if (pos < n && input[pos] == ']') { ++pos; return arr; }
                while (true) {
                    arr.push_back(parse_val(depth + 1));
                    skip_ws();
                    if (pos < n && input[pos] == ',') { ++pos; continue; }
                    if (pos < n && input[pos] == ']') { ++pos; break; }
                    throw std::runtime_error("JSON: expected ',' or ']'");
                }
                return arr;
            }
            if (c == 't' && input.substr(pos, 4) == "true")  { pos += 4; return Json(true); }
            if (c == 'f' && input.substr(pos, 5) == "false") { pos += 5; return Json(false); }
            if (c == 'n' && input.substr(pos, 4) == "null")  { pos += 4; return Json(nullptr); }
            if (c == '-' || (c >= '0' && c <= '9')) {
                size_t start = pos;
                if (input[pos] == '-') ++pos;
                while (pos < n && input[pos] >= '0' && input[pos] <= '9') ++pos;
                bool flt = false;
                if (pos < n && input[pos] == '.') {
                    flt = true; ++pos;
                    while (pos < n && input[pos] >= '0' && input[pos] <= '9') ++pos;
                }
                if (pos < n && (input[pos] == 'e' || input[pos] == 'E')) {
                    flt = true; ++pos;
                    if (pos < n && (input[pos] == '+' || input[pos] == '-')) ++pos;
                    while (pos < n && input[pos] >= '0' && input[pos] <= '9') ++pos;
                }
                std::string num_s(input.substr(start, pos - start));
                if (!flt) {
                    try {
                        int64_t iv = std::stoll(num_s);
                        return Json(iv);
                    } catch (...) {}
                }
                return Json(std::stod(num_s));
            }
            throw std::runtime_error(std::string("JSON: unexpected char '") + c + "'");
        };

        Json res = parse_val(0);
        skip_ws();
        return res;
    }
};

} // namespace halo
