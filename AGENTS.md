# AGENTS.md — Guide for AI Coding Agents

This file gives coding agents (Pi, T3 Code, Claude Code, Codex, Antigravity, etc.) the exact commands, architecture invariants, and `gfx1151` GPU guardrails needed to build, deploy, test, or modify `strix-halo-qwen4` safely.

---

## 1. Quick Orientation

`strix-halo-qwen4` is a zero-dependency C++20 inference engine + OpenAI-compatible HTTP/SSE server targeting **AMD Strix Halo (`gfx1151`, RDNA 3.5 UMA)** and **Qwen4-35B-A3B (GGUF) + 20B Engram (`Q8_0`) + grafted MTP (`blk.40`)**.

- **No CMake / no HIP SDK compile step:** `g++` compiles only host C++20 code (`make`). All GPU kernels are embedded HIP source strings in `src/kernels_mtp.hpp` and `src/kernels_prefill.hpp`, compiled at runtime to `gfx1151` HSACO via `libamd_comgr.so` and cached on disk under `build/` (or `$HALO_HSACO_DIR`).
- **Two binaries:**
  - `build/halo_server` (`src/server.cpp`): persistent HTTP/SSE server (`/v1/responses`, `/v1/chat/completions`, `/v1/completions`, `/health`, `/slots`, `/tokenize`, `/detokenize`).
  - `build/halo_cli` (`src/main_mtp.cpp`): direct CLI runner for deterministic token parity checks and `--fake-ctx` long-context microbenchmarks.

---

## 2. Build, Run & Verification Commands

```bash
# Build both server and CLI (~2s)
make

# Run server (set HALO_ROCM_DIR if libamdhip64.so/libamd_comgr.so aren't in /opt/rocm/lib or ldconfig)
./build/halo_server \
  --model /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --engram /path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --host 127.0.0.1 --port 9933 --ctx 262144 --kv-q8 --mtp 6 --zero-copy \
  --cache-slots 16 --cache-dir ./cache

# Run full API + streaming tool-call + KV cache hit verification suite
python3 tests/test_api.py --url http://127.0.0.1:9933

# Deterministic CLI parity check (FP16 vs Q8_0 KV)
./build/halo_cli --model "$HALO_MODEL" --engram "$HALO_ENGRAM" --ctx 4096 --kv-f16 --mtp 6 --max-tokens 32
./build/halo_cli --model "$HALO_MODEL" --engram "$HALO_ENGRAM" --ctx 4096 --kv-q8  --mtp 6 --max-tokens 32
```

When setting up a user's machine for Pi / T3 Code:
1. Check ROCm library presence (`/opt/rocm/lib`, `ldconfig -p | grep libamdhip64`, or ask/locate custom ROCm dir for `HALO_ROCM_DIR`).
2. Build with `make`.
3. Configure `~/.config/systemd/user/halo-qwen4.service` from `examples/halo-qwen4.service.example`.
4. Add the `"halo-qwen4"` provider from `examples/pi-models.json.example` to `~/.pi/agent/models.json` without modifying other existing providers.
5. Verify with `python3 tests/test_api.py --url http://127.0.0.1:9933`.

---

## 3. Architecture & File Map

| File | Responsibility |
|---|---|
| `src/hip_loader.hpp` | `dlopen` loader for `libamdhip64.so` + `libamd_comgr.so`; compiles HIP C++ strings to `gfx1151` HSACO |
| `src/gguf.hpp` | Zero-copy multi-shard GGUF mmap reader (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `F32`) |
| `src/engram.hpp` | 16-thread persistent thread pool (`EngramThreadPool`) with software prefetching for 20B `Q8_0` Engram lookups |
| `src/kernels_mtp.hpp` | Decode & verification kernels (`B=1..8`), single-pass MoE, Gated DeltaNet recurrence, sparse GQA (FP16 & `Q8_0`), `blk.40` MTP |
| `src/kernels_prefill.hpp` | `PREFILL_MAX_B=2048` chunked WMMA prefill (`BM=128`/`BM=64` Q8 WMMA, `BN=128` MoE WMMA, `Br=4` merged-union sparse FlashAttention FP16 & `Q8_0`) |
| `src/engine_mtp.hpp` | Full forward pass, prefix checkpoint tree (RAM slots + async background NVMe `.hckp` v2 writer), HSACO disk caching |
| `src/prompt_lookup.hpp` | 135K `O(1)` hash suffix table (`3..12`-gram) for zero-cost prompt-lookup speculation |
| `src/tokenizer.hpp` | Qwen4 BPE tokenizer (`encode`, `encode_plain` anti-injection, `pop_valid_utf8`) |
| `src/chat_template.hpp` | Qwen4 prompt renderer, Responses API `input`/`tools` adapter, and shared incremental `Qwen4StreamParser` |
| `src/server.cpp` | Multi-connection HTTP/SSE server (GPU execution serialized via `eng_mtx`), cancel detection, `/v1/responses` + `/v1/chat/completions` |

---

## 4. Critical `gfx1151` HIP & Engine Guardrails

Read these before editing any kernel or engine code — each reflects a verified hardware constraint on Strix Halo (`gfx1151`):

1. **No `<cmath>` host-header builtins in runtime COMGR kernels:**
   - Embedded HIP kernels compiled by `libamd_comgr.so` do not include `<cmath>`. Functions like `fabsf` or `nearbyintf` will fail to compile. Use branchless primitives (`(v < 0.0f) ? -v : v`, `(int)(s + ((s >= 0.0f) ? 0.5f : -0.5f))`) or standard HIP intrinsics (`__fmaf_rn`, `__half2float`, `__float2half`, `expf`, `rsqrtf`).
2. **Never inline FP16 vs `Q8_0` branches inside high-VGPR FlashAttention kernels:**
   - Adding a runtime `if (!kv_q8)` branch inside `sparse_gqa_prefill_f16_p` increases VGPR pressure and drops wave occupancy sharply (`-140 ms` to `-469 ms` regression). Keep `sparse_gqa_prefill_f16_p` and `sparse_gqa_prefill_q8_p` as separate specialized kernels.
3. **Avoid FP16 subnormal underflow on `Q4_K` scales:**
   - Do not fuse `Q4_K` dequantization through `fp16` packed FMA on `d * sc` scales — small `Q4_K` sub-block scales underflow in FP16 and break greedy top-1 parity. Keep dequant scale math in `float` before converting to `half` for WMMA inputs.
4. **Do not replace `Q8_0` dense weights with FP16 shadows:**
   - On Strix Halo's L2 cache + 215 GB/s UMA, `wmma_q8_0_f16_p` already hits ~87% of FP16 WMMA peak at half the memory footprint. FP16 shadows double L2 pressure and regress latency.
5. **Keep NVMe checkpoint writes strictly asynchronous after SSE flush:**
   - Mid-prefill periodic snapshots must pass `persist_disk = false` (RAM-only). End-of-turn and `<|im_end|>` NVMe writes are queued to the background `disk_thread` only **after** SSE `[DONE]` or `response.completed` has been sent to the client.
6. **Prefix cache alignment for `/v1/responses`:**
   - OpenAI Responses `input[]` represents one assistant turn as multiple consecutive items (`reasoning`, `message`, `function_call`, ...). `responses_input_to_chat_messages` **must** merge consecutive assistant items into a single Qwen4 assistant turn so token prefixes remain byte-identical across turns (achieving `99.5–99.9%` KV cache hits).
   - Tool call `function_call.id` must begin with `fc_` (separate from `call_id`) to match Pi's multi-turn replay convention.
7. **Always verify token parity after kernel edits:**
   - After modifying `kernels_mtp.hpp`, `kernels_prefill.hpp`, or `engine_mtp.hpp`, delete stale cached `.hsaco` files only if needed (HSACO filenames already include an FNV-1a hash of the kernel source, so edits auto-recompile cleanly) and confirm greedy top-1 parity with `build/halo_cli` plus `python3 tests/test_api.py`.
