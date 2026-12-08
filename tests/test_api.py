#!/usr/bin/env python3
"""End-to-end verification suite for strix-halo-qwen4 HTTP/SSE APIs."""

import argparse
import json
import time
import urllib.request


def post_sse(base_url: str, path: str, payload: dict):
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    events = []
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=120) as resp:
        cur_ev = None
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("event: "):
                cur_ev = line[7:]
            elif line.startswith("data: "):
                data = line[6:]
                if data == "[DONE]":
                    events.append(("[DONE]", None, time.monotonic() - t0))
                else:
                    events.append((cur_ev, json.loads(data), time.monotonic() - t0))
                    cur_ev = None
    return events


def post_json(base_url: str, path: str, payload: dict):
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:9933")
    args = ap.parse_args()
    base = args.url.rstrip("/")

    # 1. Health check
    with urllib.request.urlopen(f"{base}/health", timeout=10) as resp:
        health = json.loads(resp.read().decode("utf-8"))
    assert health.get("status") == "ok", f"Unhealthy: {health}"
    print(f"[PASS] /health: {health}")

    # 2. Streaming /v1/responses with reasoning + live incremental tool-call args
    tools = [{
        "type": "function",
        "name": "html_render",
        "description": "Render an HTML snippet.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "html": {"type": "string"},
                "width": {"type": "integer"},
            },
            "required": ["title", "html", "width"],
        },
    }]
    evs = post_sse(base, "/v1/responses", {
        "model": health["model"],
        "stream": True,
        "store": False,
        "max_output_tokens": 512,
        "reasoning": {"effort": "low", "summary": "auto"},
        "tools": tools,
        "input": [
            {"role": "system", "content": "Always call html_render when asked."},
            {"role": "user", "content": [{"type": "input_text", "text": "Call html_render with title='Demo', width=728, and html='<!DOCTYPE html><html><body><h1>Strix Halo</h1></body></html>'."}]},
        ],
    })
    arg_deltas = [e for e in evs if e[0] == "response.function_call_arguments.delta"]
    completed = [e[1]["response"] for e in evs if e[0] == "response.completed"]
    assert len(completed) == 1, "Missing response.completed"
    assert len(arg_deltas) >= 5, f"Expected live incremental arg deltas, got {len(arg_deltas)}"
    fc = [o for o in completed[0]["output"] if o["type"] == "function_call"][0]
    assert fc["id"].startswith("fc_"), f"Expected fc_ prefix, got {fc['id']}"
    parsed = json.loads(fc["arguments"])
    assert parsed["title"] == "Demo" and parsed["width"] == 728 and "<h1>Strix Halo</h1>" in parsed["html"]
    print(f"[PASS] /v1/responses live tool streaming: {len(arg_deltas)} arg deltas | args={parsed}")

    # 3. Multi-turn replay + KV prefix cache hit
    turn2_in = [
        {"role": "system", "content": "Always call html_render when asked."},
        {"role": "user", "content": [{"type": "input_text", "text": "Call html_render with title='Demo', width=728, and html='<!DOCTYPE html><html><body><h1>Strix Halo</h1></body></html>'."}]},
        *completed[0]["output"],
        {"type": "function_call_output", "call_id": fc["call_id"], "output": "Rendered OK."},
    ]
    evs2 = post_sse(base, "/v1/responses", {
        "model": health["model"],
        "stream": True,
        "store": False,
        "max_output_tokens": 256,
        "reasoning": {"effort": "low", "summary": "auto"},
        "tools": tools,
        "input": turn2_in,
    })
    comp2 = [e[1]["response"] for e in evs2 if e[0] == "response.completed"][0]
    cached2 = comp2["usage"]["input_tokens_details"]["cached_tokens"]
    assert cached2 > 0, f"Expected KV cache hit on turn 2, got {cached2}"
    print(f"[PASS] /v1/responses multi-turn KV cache hit: {cached2}/{comp2['usage']['input_tokens']} tokens")

    # 4. Non-streaming + reasoning effort=none
    r3 = post_json(base, "/v1/responses", {
        "model": health["model"],
        "stream": False,
        "max_output_tokens": 64,
        "reasoning": {"effort": "none"},
        "instructions": "Answer with a single number.",
        "input": "What is 6 * 7?",
    })
    assert r3["status"] == "completed" and r3["usage"]["output_tokens_details"]["reasoning_tokens"] == 0
    assert "42" in r3["output"][0]["content"][0]["text"]
    print(f"[PASS] /v1/responses non-stream effort=none: {r3['output'][0]['content'][0]['text']!r}")

    # 5. Truncation -> response.incomplete (max_output_tokens)
    evs4 = post_sse(base, "/v1/responses", {
        "model": health["model"],
        "stream": True,
        "max_output_tokens": 16,
        "reasoning": {"effort": "none"},
        "input": "Count slowly from 1 to 200 in words.",
    })
    inc4 = [e[1]["response"] for e in evs4 if e[0] == "response.incomplete"]
    assert len(inc4) == 1 and inc4[0]["incomplete_details"]["reason"] == "max_output_tokens"
    print("[PASS] /v1/responses max_output_tokens -> response.incomplete")

    # 6. /v1/chat/completions live tool streaming + schema-aware string preservation
    evs5 = post_sse(base, "/v1/chat/completions", {
        "model": health["model"],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_completion_tokens": 256,
        "reasoning_effort": "none",
        "tools": [{
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write a text file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        }],
        "messages": [
            {"role": "user", "content": "Call write_file with path='pkg.json' and content='{\"ok\": true, \"n\": 1}'."}
        ],
    })
    tc_chunks = [
        e[1]["choices"][0]["delta"]["tool_calls"][0]
        for e in evs5
        if e[1] and e[1].get("choices") and "tool_calls" in e[1]["choices"][0].get("delta", {})
    ]
    parsed5 = json.loads("".join(c["function"]["arguments"] for c in tc_chunks))
    assert len(tc_chunks) >= 4 and isinstance(parsed5["content"], str)
    print(f"[PASS] /v1/chat/completions live tool streaming: {len(tc_chunks)} chunks | {parsed5}")
    print("\nAll 6 API checks passed!")


if __name__ == "__main__":
    main()
