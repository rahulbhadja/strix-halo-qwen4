# strix-halo-qwen4

Zero-dependency **C++20 + native AMD `gfx1151` HIP** inference engine and OpenAI-compatible HTTP/SSE server for **Qwen4-35B-A3B (`UD-Q4_K_XL` / GGUF) + 20B Engram (`Q8_0`) + grafted MTP (`blk.40`)**, hand-tuned for **AMD Ryzen AI Max / Strix Halo (Radeon 8060S, LPDDR5X UMA)**.

> **Scope:** Built specifically for **Linux + ROCm on AMD Strix Halo (`gfx1151` / RDNA 3.5 UMA)** and the **Qwen4-35B-A3B** hybrid Gated-DeltaNet + Sparse-GQA + MoE + Engram + MTP architecture. Text-only (no vision `mmproj` adapter).

---

## Highlights

- **Single zero-dependency binary (`~1.1 MB`):** Compiles in ~2 seconds with plain `g++ -std=c++20`. Loads `libamdhip64.so` and `libamd_comgr.so` dynamically at runtime (`dlopen`) and caches compiled `gfx1151` HSACO objects on disk (`~0.7 s` startup).
- **Zero-Copy UMA:** `mmap` + `hipHostRegister` maps the 35B MoE weights directly into GPU address space with zero duplication (~`31 GiB` RSS total including 20B Engram + 262K KV cache).
- **262,144 Context Window (`--kv-q8`):** 16-byte aligned `Q8_0` KV cache (`272 B/head`) across prefill, decode, MTP, and `.hckp` checkpoints.
- **Native `gfx1151` WMMA Prefill:** `Br=4` merged-union sparse FlashAttention + split `BM=128`/`BM=64` `Q8_0` WMMA GEMM + coalesced `BN=128` MoE WMMA (`~1,400–1,700 tok/s`).
- **3-Tier Speculative Decoding (`--mtp 6`):**
  1. `O(1)` 135K hash prompt-lookup (`>=6`-gram) → adaptive `B=24..128` WMMA spec verify
  2. `4–5`-gram lookup → single-pass `B<=8` verify
  3. Novel tokens → zero-cost GPU-chained `blk.40` MTP leaf-tree (`LeafTree-1` greedy / lossless multi-child rejection sampling) grafted with 3–4-gram prompt lookup
- **16-Thread Prefetched Engram Lookup:** Parallel CPU mmap lookup across the 20B `Q8_0` Engram table (`0.03–0.08 ms/batch`).
- **RAM + Async NVMe Prefix Checkpointing:** Automatic `<|im_end|>` boundary checkpointing in RAM (`16` slots) + background NVMe persistence after SSE `[DONE]`/`response.completed` (0 ms write stall on clients; `200–400 ms` prefill on 99.5%+ cache hits at `44K–63K` context).
- **Full OpenAI `/v1/responses` + `/v1/chat/completions` Parity:** Live token-by-token streaming of `<think>` reasoning, assistant text, and schema-aware `<tool_call>` JSON arguments (tested directly with Pi / T3 Code's native `openai-responses` client).

---

## Benchmarks (AMD Strix Halo / Radeon 8060S, 122 GiB LPDDR5X UMA)

Measured live with `--ctx 262144 --kv-q8 --mtp 6 --zero-copy` vs `llama-server b1397` (ROCm `gfx1151`):

| Context | `halo_server` Prefill | `llama-server` Prefill | Speedup | `halo_server` Decode | `llama-server` Decode | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **6K** (`6,330` toks) | **1,616.5 tok/s** | 1,191.8 tok/s | **1.36×** | **91.0 tok/s** | 80.8 tok/s | **1.13×** |
| **50K** (`50,232` toks) | **1,486.3 tok/s** | 919.2 tok/s | **1.62×** | **74.3 tok/s** | 64.2 tok/s | **1.16×** |
| **100K** (`100,185` toks) | **1,411.5 tok/s** | 708.7 tok/s | **1.99×** | **81.7 tok/s** | 44.9 tok/s | **1.82×** |
| **180K** (`179,550` toks) | **1,325.5 tok/s** | — | — | **66.0 tok/s** | — | — |

In real 18-turn agentic coding sessions (`4K → 63.5K` context, `62,300` generated tokens), `halo_server` sustained **67.8 tok/s** weighted average (**80.03 tok/s** peak / `7.15` tok/step on large HTML rewrites) with **99.5–99.9%** KV prefix cache hits (`200–400 ms` follow-up prefills).

---

## Prerequisites

1. **Hardware:** AMD Strix Halo (`gfx1151`, Radeon 8060S) with Linux kernel UMA/GTT configured large enough to hold the model (`>= 64 GiB` GTT recommended for `262K` context; e.g. `amdgpu.gttsize` / `ttm.pages_limit`).
2. **ROCm / HIP Runtime:** `libamdhip64.so` and `libamd_comgr.so` installed in `/opt/rocm/lib`, system ldconfig, or pointed to via `HALO_ROCM_DIR`.
3. **Compiler:** `g++` with C++20 support (GCC 11+ / Clang 15+).
4. **Model Files (GGUF):**
   - `Qwen4-35B-A3B` GGUF (multi-shard supported — pass shard `00001-of-00002.gguf`; tested with `UD-Q4_K_XL` + grafted `blk.40` MTP)
   - Optional: `Qwen4-35B-A3B-engram-Q8_0.gguf_file` (`--engram ...`, or omit / `--no-engram`)

---

## Quick Start

### 1. Build
```bash
git clone https://github.com/rahulbhadja/strix-halo-qwen4.git
cd strix-halo-qwen4
make
```
This builds:
- `build/halo_server` — OpenAI-compatible HTTP/SSE inference server
- `build/halo_cli` — Direct CLI generator / benchmark harness

### 2. Run the Server
```bash
# Optional: set if ROCm libs aren't in /opt/rocm/lib or ldconfig
# export HALO_ROCM_DIR=/path/to/rocm/lib

./build/halo_server \
  --model /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --engram /path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --host 127.0.0.1 \
  --port 9933 \
  --ctx 262144 \
  --kv-q8 \
  --mtp 6 \
  --zero-copy \
  --cache-slots 16 \
  --cache-dir ./cache
```
First launch compiles two `gfx1151` HSACO modules via AMD COMGR (~5–10 s) and caches them in `build/` (override via `HALO_HSACO_DIR`). Subsequent startups take **`~0.7 s`**.

### 3. Verify
```bash
make test
# or: python3 tests/test_api.py --url http://127.0.0.1:9933
```

---

## Connecting Coding Agents (Pi, T3 Code, OpenAI SDK)

### Pi / T3 Code (`~/.pi/agent/models.json`)
Copy the provider entry from [examples/pi-models.json.example](examples/pi-models.json.example) into `~/.pi/agent/models.json` and select **`halo-qwen4/qwen4-35b-a3b`**.

It uses native **`"api": "openai-responses"`** (`POST /v1/responses`), supporting:
- Reasoning effort mapping (`off`→`none`, `low`, `high`, `xhigh`)
- Live streamed `response.reasoning_text.delta`, `response.output_text.delta`, and `response.function_call_arguments.delta`
- Multi-turn `reasoning` + `message` + `function_call` + `function_call_output` replay with KV prefix cache reuse
- `usage.input_tokens_details.cached_tokens` & `usage.output_tokens_details.reasoning_tokens`

### Running as a Persistent `systemd --user` Service
```bash
mkdir -p ~/.config/systemd/user
cp examples/halo-qwen4.service.example ~/.config/systemd/user/halo-qwen4.service
# Edit paths inside ~/.config/systemd/user/halo-qwen4.service
systemctl --user daemon-reload
systemctl --user enable --now halo-qwen4.service
journalctl --user -u halo-qwen4.service -f
```

### Supported HTTP Endpoints
| Endpoint | Description |
|---|---|
| `POST /v1/responses` | OpenAI Responses API (streaming SSE + non-streaming JSON, live tool args) |
| `POST /v1/chat/completions` | OpenAI Chat Completions API (streaming SSE + non-streaming JSON, live tool args) |
| `POST /v1/completions` | Legacy text completions API |
| `GET /v1/models` | Lists configured model alias |
| `GET /health` | Server health (`status`, `model`, `mtp`, `ctx`) |
| `GET /slots` | Slot / context metadata |
| `POST /tokenize`, `POST /detokenize` | Exact Qwen4 BPE tokenizer endpoints |

---

## Monitoring Live Speed & GPU Metrics

```bash
# Per-turn prefill/decode tok/s, cache hits & MTP acceptance:
journalctl --user -u halo-qwen4.service -f

# Live GPU utilization, power, temp, GTT & RSS (1s refresh):
watch -n 1 'd=/sys/class/drm/card1/device; h=$(ls -d $d/hwmon/hwmon* | head -n1); printf "GPU: %s%% | Power: %d W | Temp: %d C | GTT: %d/%d MiB\n" "$(cat $d/gpu_busy_percent)" "$(( $(cat $h/power1_average)/1000000 ))" "$(( $(cat $h/temp1_input)/1000 ))" "$(( $(cat $d/mem_info_gtt_used)/1048576 ))" "$(( $(cat $d/mem_info_gtt_total)/1048576 ))"; ps -p $(pgrep -f halo_server) -o pid,pcpu,pmem,rss,etime --no-headers | awk "{printf \"halo_server PID=%s CPU=%s%% MEM=%s%% RSS=%.1f GiB UP=%s\n\", \$1,\$2,\$3,\$4/1048576,\$5}"'
```

---

## Repository Layout

```text
src/
  server.cpp           HTTP/SSE server (/v1/responses, /v1/chat/completions, /v1/completions)
  main_mtp.cpp         Standalone CLI generator & long-context MTP benchmark tool
  engine_mtp.hpp       Inference engine, GDN/KV state, MTP tree, RAM + async NVMe prefix cache
  kernels_mtp.hpp      Native gfx1151 HIP decode, MoE, GDN, sparse GQA & MTP verification kernels
  kernels_prefill.hpp  Native gfx1151 WMMA prefill GEMM, MoE & Br=4 sparse FlashAttention kernels
  engram.hpp           16-thread prefetched 20B Q8_0 Engram hash lookup engine
  prompt_lookup.hpp    O(1) 135K rolling hash suffix prompt-lookup drafter (3..12-gram)
  chat_template.hpp    Qwen4 anti-injection chat template, Responses adapter & incremental stream parser
  tokenizer.hpp        Zero-dependency Qwen4 BPE tokenizer + UTF-8 streaming boundary helper
  gguf.hpp             Zero-copy multi-shard GGUF mmap reader
  hip_loader.hpp       Dynamic HIP + AMD COMGR loader (runtime gfx1151 HSACO compiler)
  json.hpp             Lightweight RFC 8259 JSON parser & serializer
examples/
  halo-qwen4.service.example
  pi-models.json.example
tests/
  test_api.py          End-to-end Responses + Chat Completions + cache hit test suite
AGENTS.md              Guide for AI coding agents working on or deploying this repo
```

---

## License

[MIT](LICENSE)
