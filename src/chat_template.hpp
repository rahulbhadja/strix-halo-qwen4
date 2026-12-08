#pragma once
// Exact Qwen4 Chat Template Renderer (anti-injection token-level encoding)
// + Qwen4 <think>...</think> & <tool_call><function=...><parameter=...> Output Parser.

#include "json.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace halo {

struct ChatTemplateOptions {
    std::string reasoning_effort = "high"; // "xhigh", "high", "low", "off"
    bool preserve_thinking = false;        // matches :9932 --no-reasoning-preserve
    bool add_generation_prompt = true;
};

inline std::string normalize_reasoning_effort(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    if (s == "none" || s == "disabled" || s == "false" || s == "0") return "off";
    if (s == "minimal") return "low";
    if (s == "medium") return "high";
    if (s.empty()) return "high";
    return s;
}

using ToolParamTypeMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ParsedAssistantOutput {
    std::string reasoning;
    std::string content;
    std::vector<ParsedToolCall> tool_calls;
};

inline std::string trim_ws(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return std::string(s.substr(a, b - a));
}

inline std::string render_json_content(const Json* content) {
    if (!content || content->is_null()) return "";
    if (content->is_string()) return content->sval;
    if (content->is_array()) {
        std::string out;
        for (const auto& item : content->aval) {
            if (item.is_string()) out.append(item.sval);
            else if (item.is_object()) {
                std::string t = item.get_string("type");
                if (t == "text" || t == "input_text" || t == "output_text" ||
                    t == "reasoning_text" || t == "summary_text" || t.empty()) {
                    out.append(item.get_string("text"));
                }
            }
        }
        return out;
    }
    return content->dump();
}

// Normalize both Chat Completions tools ({type:"function", function:{...}}) and
// OpenAI Responses tools ({type:"function", name, description, parameters}) into Chat format.
inline Json normalize_tools_for_chat(const Json* tools) {
    Json out = Json::array();
    if (!tools || !tools->is_array()) return out;
    for (const auto& tool : tools->aval) {
        if (!tool.is_object()) continue;
        std::string t = tool.get_string("type");
        if (tool.has("function") && tool.find("function")->is_object()) {
            Json wrap = Json::object();
            wrap["type"] = "function";
            wrap["function"] = *tool.find("function");
            out.push_back(std::move(wrap));
        } else if (t == "function" || tool.has("name")) {
            Json fn = Json::object();
            if (tool.has("name")) fn["name"] = *tool.find("name");
            if (tool.has("description")) fn["description"] = *tool.find("description");
            if (tool.has("parameters")) fn["parameters"] = *tool.find("parameters");
            Json wrap = Json::object();
            wrap["type"] = "function";
            wrap["function"] = std::move(fn);
            out.push_back(std::move(wrap));
        }
    }
    return out;
}

inline ToolParamTypeMap extract_tool_param_types(const Json* tools) {
    ToolParamTypeMap out;
    if (!tools || !tools->is_array()) return out;
    for (const auto& tool : tools->aval) {
        if (!tool.is_object()) continue;
        const Json* fn = (tool.has("function") && tool.find("function")->is_object()) ? tool.find("function") : &tool;
        std::string name = fn->get_string("name");
        if (name.empty()) continue;
        const Json* params = fn->find("parameters");
        if (!params || !params->is_object()) continue;
        const Json* props = params->find("properties");
        if (!props || !props->is_object()) continue;
        auto& pmap = out[name];
        for (const auto& kv : props->oval) {
            if (kv.second.is_object()) {
                std::string ptype = kv.second.get_string("type");
                if (!ptype.empty()) pmap[kv.first] = ptype;
            }
        }
    }
    return out;
}

// Convert OpenAI Responses API `instructions` + `input` into Chat Completions `messages`
// while merging consecutive assistant-side items (reasoning + message + function_call)
// into a single Qwen4 assistant turn for exact format & maximum KV prefix cache reuse.
inline Json responses_input_to_chat_messages(const Json& body, ChatTemplateOptions& opt) {
    Json msgs = Json::array();

    std::string instr = body.get_string("instructions");
    if (!instr.empty()) {
        Json sm = Json::object();
        sm["role"] = "system";
        sm["content"] = instr;
        msgs.push_back(std::move(sm));
    }

    const Json* inp = body.find("input");
    if (!inp || inp->is_null()) return msgs;
    if (inp->is_string()) {
        Json um = Json::object();
        um["role"] = "user";
        um["content"] = inp->sval;
        msgs.push_back(std::move(um));
        return msgs;
    }
    if (!inp->is_array()) return msgs;

    bool has_asst = false;
    std::string asst_reasoning;
    std::string asst_content;
    Json asst_tcs = Json::array();

    auto flush_asst = [&]() {
        if (!has_asst) return;
        Json am = Json::object();
        am["role"] = "assistant";
        if (!asst_reasoning.empty()) am["reasoning_content"] = asst_reasoning;
        am["content"] = asst_content;
        if (!asst_tcs.aval.empty()) am["tool_calls"] = std::move(asst_tcs);
        msgs.push_back(std::move(am));
        has_asst = false;
        asst_reasoning.clear();
        asst_content.clear();
        asst_tcs = Json::array();
    };

    for (const auto& item : inp->aval) {
        if (item.is_string()) {
            flush_asst();
            Json um = Json::object();
            um["role"] = "user";
            um["content"] = item.sval;
            msgs.push_back(std::move(um));
            continue;
        }
        if (!item.is_object()) continue;

        std::string type = item.get_string("type");
        std::string role = item.get_string("role");

        if (type == "reasoning") {
            has_asst = true;
            std::string r = render_json_content(item.find("content"));
            if (r.empty()) r = render_json_content(item.find("summary"));
            if (!r.empty()) {
                if (!asst_reasoning.empty()) asst_reasoning.append("\n\n");
                asst_reasoning.append(r);
            }
        } else if (type == "function_call") {
            has_asst = true;
            Json tc = Json::object();
            std::string cid = item.get_string("call_id");
            if (cid.empty()) cid = item.get_string("id");
            tc["id"] = cid;
            tc["type"] = "function";
            Json fn = Json::object();
            fn["name"] = item.get_string("name");
            const Json* args = item.find("arguments");
            fn["arguments"] = args ? (args->is_string() ? args->sval : args->dump()) : std::string("{}");
            tc["function"] = std::move(fn);
            asst_tcs.push_back(std::move(tc));
        } else if (type == "function_call_output") {
            flush_asst();
            Json tm = Json::object();
            tm["role"] = "tool";
            tm["tool_call_id"] = item.get_string("call_id");
            tm["content"] = render_json_content(item.find("output"));
            msgs.push_back(std::move(tm));
        } else if (type == "configuration_update") {
            if (const Json* r = item.find("reasoning"); r && r->is_object() && r->has("effort")) {
                opt.reasoning_effort = normalize_reasoning_effort(r->get_string("effort", opt.reasoning_effort));
            }
        } else if (role == "assistant") {
            has_asst = true;
            std::string c = render_json_content(item.find("content"));
            if (!c.empty()) {
                if (!asst_content.empty()) asst_content.append("\n");
                asst_content.append(c);
            }
            if (const Json* tcs = item.find("tool_calls"); tcs && tcs->is_array()) {
                for (const auto& tc : tcs->aval) asst_tcs.push_back(tc);
            }
        } else if (role == "system" || role == "developer" || role == "user") {
            flush_asst();
            Json m = Json::object();
            m["role"] = (role == "developer") ? "system" : role;
            m["content"] = render_json_content(item.find("content"));
            msgs.push_back(std::move(m));
        } else if (role == "tool") {
            flush_asst();
            Json tm = Json::object();
            tm["role"] = "tool";
            tm["tool_call_id"] = item.get_string("tool_call_id");
            tm["content"] = render_json_content(item.find("content"));
            msgs.push_back(std::move(tm));
        }
    }
    flush_asst();
    return msgs;
}

inline std::string render_tools_block(const Json& tools) {
    Json norm = normalize_tools_for_chat(&tools);
    std::string out = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                      "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const auto& tool : norm.aval) {
        out.append(tool.dump());
        out.push_back('\n');
    }
    out.append("</tools>\n\nIf you choose to call a function, use exactly this format:\n"
               "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    return out;
}

// Encodes OpenAI messages + optional tools into exact Qwen4 token IDs (with anti-injection: message text uses parse_special=false).
inline std::vector<int32_t> apply_qwen4_chat_template(
    const Qwen4Tokenizer& tok,
    const Json& messages,
    const Json* tools,
    const ChatTemplateOptions& opt)
{
    std::vector<int32_t> ids;
    ids.reserve(1024);

    auto push_text = [&](std::string_view s) {
        tok.encode_plain(s, ids);
    };
    auto push_ctrl = [&](int32_t id) {
        ids.push_back(id);
    };

    // 1. Mandatory Qwen4 header system block: Reasoning effort + optional tools
    push_ctrl(tok.id_im_start);
    push_text("system\nReasoning effort is set to " + opt.reasoning_effort + ".");
    if (tools && tools->is_array() && !tools->aval.empty()) {
        push_text("\n\n" + render_tools_block(*tools));
    }
    push_ctrl(tok.id_im_end);
    push_text("\n");

    // Find last user turn for preserve_thinking=false
    int last_user = -1;
    if (messages.is_array()) {
        for (int i = 0; i < (int)messages.aval.size(); ++i) {
            if (messages.aval[i].get_string("role") == "user") last_user = i;
        }
    }

    // 2. Render each message in exact Qwen4 format
    if (messages.is_array()) {
        for (int i = 0; i < (int)messages.aval.size(); ++i) {
            const Json& m = messages.aval[i];
            std::string role = m.get_string("role");
            if (role == "developer") role = "system";

            if (role == "system" || role == "user") {
                push_ctrl(tok.id_im_start);
                push_text(role + "\n");
                push_text(render_json_content(m.find("content")));
                push_ctrl(tok.id_im_end);
                push_text("\n");
            } else if (role == "assistant") {
                std::string reasoning;
                if (opt.preserve_thinking || i >= last_user) {
                    if (m.has("reasoning_content")) reasoning = trim_ws(render_json_content(m.find("reasoning_content")));
                    else if (m.has("reasoning")) reasoning = trim_ws(render_json_content(m.find("reasoning")));
                }
                std::string content = trim_ws(render_json_content(m.find("content")));
                push_ctrl(tok.id_im_start);
                push_text("assistant\n");
                push_ctrl(tok.id_think);
                if (!reasoning.empty()) push_text(reasoning);
                push_ctrl(tok.id_think_end);
                if (!content.empty()) push_text(content);
                if (const Json* tcs = m.find("tool_calls"); tcs && tcs->is_array()) {
                    for (const auto& tc : tcs->aval) {
                        const Json* fn = tc.find("function");
                        std::string fname = fn ? fn->get_string("name") : tc.get_string("name");
                        const Json* args = fn ? fn->find("arguments") : tc.find("arguments");
                        push_ctrl(tok.id_tool_call);
                        push_text("\n<function=" + fname + ">\n");
                        Json parsed_args;
                        const Json* args_obj = nullptr;
                        if (args && args->is_object()) {
                            args_obj = args;
                        } else if (args && args->is_string() && !trim_ws(args->sval).empty()) {
                            try { parsed_args = Json::parse(args->sval); if (parsed_args.is_object()) args_obj = &parsed_args; }
                            catch (...) {}
                        }
                        if (args_obj) {
                            for (const auto& kv : args_obj->oval) {
                                push_text("<parameter=" + kv.first + ">\n");
                                push_text(kv.second.is_string() ? kv.second.sval : kv.second.dump());
                                push_text("\n</parameter>\n");
                            }
                        }
                        push_text("</function>\n");
                        push_ctrl(tok.id_tool_call_end);
                    }
                }
                push_ctrl(tok.id_im_end);
                push_text("\n");
            } else if (role == "tool") {
                push_ctrl(tok.id_im_start);
                push_text("tool\n");
                push_text(render_json_content(m.find("content")));
                push_text("\n");
                push_ctrl(tok.id_im_end);
                push_text("\n");
            }
        }
    }

    // 3. Generation prompt
    if (opt.add_generation_prompt) {
        push_ctrl(tok.id_im_start);
        push_text("assistant\n");
        push_ctrl(tok.id_think);
        if (opt.reasoning_effort == "off") {
            push_ctrl(tok.id_think_end);
        }
    }
    return ids;
}

inline std::string json_escape_inner(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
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
    return out;
}

inline std::string lookup_param_schema_type(
    const ToolParamTypeMap* types,
    const std::string& tool_name,
    const std::string& param_name)
{
    if (!types) return "";
    auto tit = types->find(tool_name);
    if (tit == types->end()) return "";
    auto pit = tit->second.find(param_name);
    return (pit != tit->second.end()) ? pit->second : "";
}

inline Json parse_param_value_typed(const std::string& pval, const std::string& schema_type) {
    if (schema_type == "string") return Json(pval);
    std::string tp = trim_ws(pval);
    if (!tp.empty() && (tp[0] == '{' || tp[0] == '[' || tp == "true" || tp == "false" || tp == "null" ||
                        (tp[0] == '-' || (tp[0] >= '0' && tp[0] <= '9')))) {
        try {
            Json jv = Json::parse(tp);
            if (jv.dump() == tp || jv.is_object() || jv.is_array() || jv.is_bool() || jv.is_null()) {
                return jv;
            }
        } catch (...) {}
    }
    return Json(pval);
}

// Parse Qwen4 XML tool calls from raw assistant content:
// <tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>
inline ParsedAssistantOutput parse_qwen4_output(
    const std::string& raw,
    bool started_in_think,
    int& call_counter,
    const ToolParamTypeMap* param_types = nullptr)
{
    ParsedAssistantOutput out;
    std::string rest = raw;

    // 1. Split reasoning vs content on </think>
    if (started_in_think) {
        size_t end_th = rest.find("</think>");
        if (end_th != std::string::npos) {
            out.reasoning = trim_ws(rest.substr(0, end_th));
            rest = rest.substr(end_th + 8);
            while (!rest.empty() && (rest[0] == '\n' || rest[0] == '\r')) rest.erase(0, 1);
        } else {
            out.reasoning = trim_ws(rest);
            return out;
        }
    }

    // 2. Extract any <tool_call>...</tool_call> blocks
    std::string clean_content;
    size_t pos = 0;
    while (pos < rest.size()) {
        size_t tc_s = rest.find("<tool_call>", pos);
        if (tc_s == std::string::npos) {
            clean_content.append(rest.substr(pos));
            break;
        }
        clean_content.append(rest.substr(pos, tc_s - pos));
        size_t tc_e = rest.find("</tool_call>", tc_s + 11);
        if (tc_e == std::string::npos) {
            clean_content.append(rest.substr(tc_s));
            break;
        }
        std::string block = rest.substr(tc_s + 11, tc_e - (tc_s + 11));
        pos = tc_e + 12;

        // Parse <function=NAME>...</function>
        size_t fn_s = block.find("<function=");
        size_t fn_gt = (fn_s != std::string::npos) ? block.find('>', fn_s + 10) : std::string::npos;
        if (fn_s != std::string::npos && fn_gt != std::string::npos) {
            std::string fn_name = trim_ws(block.substr(fn_s + 10, fn_gt - (fn_s + 10)));
            size_t fn_e = block.find("</function>", fn_gt + 1);
            std::string body = (fn_e != std::string::npos) ? block.substr(fn_gt + 1, fn_e - (fn_gt + 1)) : block.substr(fn_gt + 1);

            Json args_obj = Json::object();
            size_t ppos = 0;
            while (ppos < body.size()) {
                size_t ps = body.find("<parameter=", ppos);
                if (ps == std::string::npos) break;
                size_t pgt = body.find('>', ps + 11);
                if (pgt == std::string::npos) break;
                std::string pname = trim_ws(body.substr(ps + 11, pgt - (ps + 11)));
                size_t pe = body.find("</parameter>", pgt + 1);
                if (pe == std::string::npos) break;
                std::string pval = body.substr(pgt + 1, pe - (pgt + 1));
                if (!pval.empty() && pval.front() == '\n') pval.erase(0, 1);
                if (!pval.empty() && pval.back() == '\n') pval.pop_back();
                std::string stype = lookup_param_schema_type(param_types, fn_name, pname);
                args_obj[pname] = parse_param_value_typed(pval, stype);
                ppos = pe + 12;
            }
            ParsedToolCall tc;
            tc.id = "call_halo_" + std::to_string(++call_counter);
            tc.name = fn_name;
            tc.arguments_json = args_obj.dump();
            out.tool_calls.push_back(std::move(tc));
        } else {
            try {
                Json j = Json::parse(trim_ws(block));
                if (j.is_object() && j.has("name")) {
                    ParsedToolCall tc;
                    tc.id = "call_halo_" + std::to_string(++call_counter);
                    tc.name = j.get_string("name");
                    const Json* a = j.find("arguments");
                    tc.arguments_json = a ? (a->is_string() ? a->sval : a->dump()) : "{}";
                    out.tool_calls.push_back(std::move(tc));
                }
            } catch (...) {}
        }
    }
    out.content = trim_ws(clean_content);
    return out;
}

// ─── Shared Incremental Qwen4 Streaming Parser ──────────────────────────────
// Streams <think> reasoning, assistant text, and <tool_call> JSON arguments
// token-by-token (zero 80-second silence on big html_render / write calls!).

struct Qwen4StreamCallbacks {
    std::function<void(const std::string&)> on_reasoning_delta;
    std::function<void()> on_reasoning_done;
    std::function<void(const std::string&)> on_text_delta;
    std::function<void()> on_text_done;
    std::function<void(const std::string& fc_id, const std::string& call_id, const std::string& name)> on_tool_start;
    std::function<void(const std::string& args_delta)> on_tool_args_delta;
    std::function<void(const std::string& fc_id, const std::string& call_id, const std::string& name,
                       const std::string& final_args_json, bool completed)> on_tool_end;
};

struct Qwen4StreamParser {
    bool in_think = false;
    bool strip_post_think_nl = false;
    bool reasoning_opened = false;
    bool text_opened = false;
    bool in_tool_call = false;
    bool emitted_any_tool = false;
    int reasoning_tokens = 0;

    std::string utf8_buf;
    int* call_counter = nullptr;
    const ToolParamTypeMap* param_types = nullptr;
    Qwen4StreamCallbacks cb;

    enum class TcState { WaitFunc, WaitParam, InParam, DoneFunc };
    enum class ParamMode { StreamString, BufferLiteral, AutoDetect };

    TcState tc_state = TcState::WaitFunc;
    ParamMode param_mode = ParamMode::AutoDetect;
    bool tc_started = false;
    bool tc_json_open = false;
    bool param_strip_leading_nl = false;
    int tc_param_count = 0;

    std::string tc_buf;
    std::string tc_raw_block;
    std::string cur_fc_id;
    std::string cur_call_id;
    std::string cur_tool_name;
    std::string cur_param_name;
    std::string cur_param_schema_type;
    std::string tc_emitted_args;

    void init(bool started_in_think, int* counter, const ToolParamTypeMap* ptypes, Qwen4StreamCallbacks callbacks) {
        in_think = started_in_think;
        strip_post_think_nl = false;
        reasoning_opened = false;
        text_opened = false;
        in_tool_call = false;
        emitted_any_tool = false;
        reasoning_tokens = 0;
        utf8_buf.clear();
        call_counter = counter;
        param_types = ptypes;
        cb = std::move(callbacks);
        tc_state = TcState::WaitFunc;
        tc_started = false;
        tc_json_open = false;
        tc_param_count = 0;
        tc_buf.clear();
        tc_raw_block.clear();
        tc_emitted_args.clear();
    }

    void emit_args_delta(const std::string& s) {
        if (s.empty()) return;
        tc_emitted_args.append(s);
        if (cb.on_tool_args_delta) cb.on_tool_args_delta(s);
    }

    void begin_stream_string_param() {
        std::string hdr = (tc_param_count++ > 0 ? ",\"" : "\"") + json_escape_inner(cur_param_name) + "\":\"";
        emit_args_delta(hdr);
        param_mode = ParamMode::StreamString;
    }

    void pump_tool_call() {
        while (true) {
            if (tc_state == TcState::WaitFunc) {
                size_t fn_s = tc_buf.find("<function=");
                if (fn_s == std::string::npos) break;
                size_t fn_gt = tc_buf.find('>', fn_s + 10);
                if (fn_gt == std::string::npos) break;
                cur_tool_name = trim_ws(tc_buf.substr(fn_s + 10, fn_gt - (fn_s + 10)));
                int seq = call_counter ? ++(*call_counter) : 1;
                cur_call_id = "call_halo_" + std::to_string(seq);
                cur_fc_id = "fc_halo_" + std::to_string(seq);
                tc_started = true;
                emitted_any_tool = true;
                tc_param_count = 0;
                tc_emitted_args.clear();
                if (cb.on_tool_start) cb.on_tool_start(cur_fc_id, cur_call_id, cur_tool_name);
                emit_args_delta("{");
                tc_json_open = true;
                tc_buf.erase(0, fn_gt + 1);
                tc_state = TcState::WaitParam;
            } else if (tc_state == TcState::WaitParam) {
                size_t ps = tc_buf.find("<parameter=");
                size_t fe = tc_buf.find("</function>");
                if (fe != std::string::npos && (ps == std::string::npos || fe < ps)) {
                    tc_buf.erase(0, fe + 11);
                    tc_state = TcState::DoneFunc;
                    break;
                }
                if (ps == std::string::npos) break;
                size_t pgt = tc_buf.find('>', ps + 11);
                if (pgt == std::string::npos) break;
                cur_param_name = trim_ws(tc_buf.substr(ps + 11, pgt - (ps + 11)));
                cur_param_schema_type = lookup_param_schema_type(param_types, cur_tool_name, cur_param_name);
                tc_buf.erase(0, pgt + 1);
                param_strip_leading_nl = true;
                if (cur_param_schema_type == "string") {
                    begin_stream_string_param();
                } else if (cur_param_schema_type == "number" || cur_param_schema_type == "integer" ||
                           cur_param_schema_type == "boolean" || cur_param_schema_type == "object" ||
                           cur_param_schema_type == "array") {
                    param_mode = ParamMode::BufferLiteral;
                } else {
                    param_mode = ParamMode::AutoDetect;
                }
                tc_state = TcState::InParam;
            } else if (tc_state == TcState::InParam) {
                if (param_strip_leading_nl) {
                    if (tc_buf.empty()) break;
                    if (tc_buf[0] == '\r') {
                        if (tc_buf.size() == 1) break;
                        tc_buf.erase(0, tc_buf[1] == '\n' ? 2 : 1);
                    } else if (tc_buf[0] == '\n') {
                        tc_buf.erase(0, 1);
                    }
                    param_strip_leading_nl = false;
                }

                if (param_mode == ParamMode::AutoDetect) {
                    if (tc_buf.empty()) break;
                    char c = tc_buf[0];
                    bool maybe_literal = (c == '{' || c == '[' || c == '-' || (c >= '0' && c <= '9') ||
                                          c == 't' || c == 'f' || c == 'n');
                    bool maybe_close_tag = (c == '<' && (tc_buf.size() < 2 || tc_buf[1] == '/'));
                    if (maybe_close_tag && tc_buf.size() < 2) break;
                    if (!maybe_literal && !maybe_close_tag) {
                        begin_stream_string_param();
                    }
                }

                size_t pe = tc_buf.find("</parameter>");
                if (param_mode == ParamMode::StreamString) {
                    if (pe != std::string::npos) {
                        size_t val_end = pe;
                        if (val_end > 0 && tc_buf[val_end - 1] == '\n') {
                            --val_end;
                            if (val_end > 0 && tc_buf[val_end - 1] == '\r') --val_end;
                        }
                        if (val_end > 0) emit_args_delta(json_escape_inner(std::string_view(tc_buf.data(), val_end)));
                        emit_args_delta("\"");
                        tc_buf.erase(0, pe + 12);
                        tc_state = TcState::WaitParam;
                    } else {
                        // Hold back 14 bytes (enough for "\r\n</parameter>") + UTF-8 boundary
                        constexpr size_t HOLDBACK = 14;
                        if (tc_buf.size() > HOLDBACK) {
                            size_t flush_len = tc_buf.size() - HOLDBACK;
                            while (flush_len > 0 && (static_cast<unsigned char>(tc_buf[flush_len]) & 0xC0) == 0x80) {
                                --flush_len;
                            }
                            if (flush_len > 0) {
                                emit_args_delta(json_escape_inner(std::string_view(tc_buf.data(), flush_len)));
                                tc_buf.erase(0, flush_len);
                            }
                        }
                        break;
                    }
                } else {
                    if (pe == std::string::npos) break;
                    std::string pval = tc_buf.substr(0, pe);
                    if (!pval.empty() && pval.back() == '\n') {
                        pval.pop_back();
                        if (!pval.empty() && pval.back() == '\r') pval.pop_back();
                    }
                    Json jv = parse_param_value_typed(pval, cur_param_schema_type);
                    std::string pair = (tc_param_count++ > 0 ? ",\"" : "\"") +
                                       json_escape_inner(cur_param_name) + "\":" + jv.dump();
                    emit_args_delta(pair);
                    tc_buf.erase(0, pe + 12);
                    tc_state = TcState::WaitParam;
                }
            } else {
                break;
            }
        }
    }

    void finish_current_tool_call(bool completed) {
        if (!in_tool_call) return;
        if (tc_started) {
            if (tc_state == TcState::InParam) {
                if (param_mode == ParamMode::StreamString) {
                    if (!tc_buf.empty()) {
                        size_t val_end = tc_buf.size();
                        if (val_end > 0 && tc_buf[val_end - 1] == '\n') --val_end;
                        if (val_end > 0) emit_args_delta(json_escape_inner(std::string_view(tc_buf.data(), val_end)));
                    }
                    emit_args_delta("\"");
                }
            }
            if (tc_json_open) {
                emit_args_delta("}");
                tc_json_open = false;
            }
            if (cb.on_tool_end) cb.on_tool_end(cur_fc_id, cur_call_id, cur_tool_name, tc_emitted_args, completed);
        } else if (completed) {
            int dummy = 0;
            int& ctr = call_counter ? *call_counter : dummy;
            auto parsed = parse_qwen4_output(tc_raw_block, /*started_in_think=*/false, ctr, param_types);
            for (const auto& tc : parsed.tool_calls) {
                emitted_any_tool = true;
                std::string fc_id = "fc_" + tc.id;
                if (cb.on_tool_start) cb.on_tool_start(fc_id, tc.id, tc.name);
                if (cb.on_tool_args_delta && !tc.arguments_json.empty()) cb.on_tool_args_delta(tc.arguments_json);
                if (cb.on_tool_end) cb.on_tool_end(fc_id, tc.id, tc.name, tc.arguments_json, true);
            }
        } else if (!tc_raw_block.empty()) {
            text_opened = true;
            if (cb.on_text_delta) cb.on_text_delta(tc_raw_block);
        }
        in_tool_call = false;
        tc_started = false;
        tc_json_open = false;
        tc_state = TcState::WaitFunc;
        tc_buf.clear();
        tc_raw_block.clear();
        tc_emitted_args.clear();
    }

    void feed_token(int32_t tid, std::string piece, const Qwen4Tokenizer& tok) {
        if (in_think) {
            if (tid == tok.id_think_end) {
                if (!utf8_buf.empty()) {
                    reasoning_opened = true;
                    if (cb.on_reasoning_delta) cb.on_reasoning_delta(utf8_buf);
                    utf8_buf.clear();
                }
                if (reasoning_opened) {
                    if (cb.on_reasoning_done) cb.on_reasoning_done();
                    reasoning_opened = false;
                }
                in_think = false;
                strip_post_think_nl = true;
                return;
            }
            reasoning_tokens++;
            utf8_buf.append(piece);
            std::string ready = Qwen4Tokenizer::pop_valid_utf8(utf8_buf);
            if (!ready.empty()) {
                reasoning_opened = true;
                if (cb.on_reasoning_delta) cb.on_reasoning_delta(ready);
            }
            return;
        }

        if (tid == tok.id_tool_call) {
            if (in_tool_call) finish_current_tool_call(/*completed=*/true);
            if (!utf8_buf.empty()) {
                text_opened = true;
                if (cb.on_text_delta) cb.on_text_delta(utf8_buf);
                utf8_buf.clear();
            }
            if (text_opened) {
                if (cb.on_text_done) cb.on_text_done();
                text_opened = false;
            }
            in_tool_call = true;
            tc_state = TcState::WaitFunc;
            tc_started = false;
            tc_json_open = false;
            tc_buf.clear();
            tc_raw_block = "<tool_call>";
            return;
        }

        if (tid == tok.id_tool_call_end && in_tool_call) {
            tc_raw_block.append("</tool_call>");
            finish_current_tool_call(/*completed=*/true);
            return;
        }

        if (in_tool_call) {
            tc_raw_block.append(piece);
            tc_buf.append(piece);
            pump_tool_call();
            return;
        }

        if (strip_post_think_nl) {
            while (!piece.empty() && (piece[0] == '\n' || piece[0] == '\r')) piece.erase(0, 1);
            if (!piece.empty()) strip_post_think_nl = false;
        }
        utf8_buf.append(piece);
        std::string ready = Qwen4Tokenizer::pop_valid_utf8(utf8_buf);
        if (!ready.empty()) {
            text_opened = true;
            if (cb.on_text_delta) cb.on_text_delta(ready);
        }
    }

    void finish(bool truncated) {
        if (in_think) {
            if (!utf8_buf.empty()) {
                reasoning_opened = true;
                if (cb.on_reasoning_delta) cb.on_reasoning_delta(utf8_buf);
                utf8_buf.clear();
            }
            if (reasoning_opened) {
                if (cb.on_reasoning_done) cb.on_reasoning_done();
                reasoning_opened = false;
            }
        } else if (in_tool_call) {
            finish_current_tool_call(/*completed=*/!truncated);
        } else {
            if (!utf8_buf.empty()) {
                text_opened = true;
                if (cb.on_text_delta) cb.on_text_delta(utf8_buf);
                utf8_buf.clear();
            }
            if (text_opened) {
                if (cb.on_text_done) cb.on_text_done();
                text_opened = false;
            }
        }
    }
};

} // namespace halo
