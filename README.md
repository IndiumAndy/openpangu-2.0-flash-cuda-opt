# openPangu-2.0-Flash CUDA Optimization & Colab Deployment (3× Speedup)

> 在单卡 **NVIDIA A100 80GB** 上部署 **openPangu-2.0-Flash（92B MoE / 6B 激活，Q4_K_M 4-bit，满血 512K 上下文）** 的 CUDA 性能压榨补丁与一键部署方案。  
> 通过 `nsys` 逐 Kernel 画像定位瓶颈并手写融合 CUDA Kernel，将端到端解码速度从 **`20.1 tok/s` 提升至 `61.4 tok/s`（3.05× 提速）**，同时修复复杂 MCP Tool Calling Schema 导致的 GBNF 500 崩溃。

---

## Benchmarks（NVIDIA A100-SXM4-80GB，512K Context）

| Optimization Stage | Decode Speed | ms / token | VRAM Used | Key Fix |
| :--- | :---: | :---: | :---: | :--- |
| Baseline (`mrexodia/llama.cpp` default) | `20.1 tok/s` | `48.6 ms` | `66.7 / 81.9 GiB` | GGUF default `top_k=151552` sorts all 151K logits on CPU every token (`26.5 ms/tok`!) |
| + `--top-k 40` | `47.0 tok/s` | `21.3 ms` | `66.7 / 81.9 GiB` | Eliminates full-vocab CPU sort gap |
| + Register-unrolled 4×4 `sinkhorn_matrix_4x4` | `58.3 tok/s` | `17.2 ms` | `66.7 / 81.9 GiB` | Eliminates 64-float local-memory spill in `hc_mix_f32` (`67.9 µs → 6.5 µs`, **10.4×**) |
| **+ Fused `float4` `hc_pre_4_f32` & `hc_post_4_f32`** | **`61.4 tok/s`** | **`16.3 ms`** | **`66.7 / 81.9 GiB`** | Eliminates **553 micro-kernels/token** (transposes, cuBLAS SGEMMs, outer-prod & adds); ~2× short prefill speedup (`139 → 269 tok/s`) |

### Reference Comparison (Single NVIDIA GPU)
- **ExLlamaV3 (`openpangu` branch, EXL3 4-bit on H100 80GB)**: `14 tok/s` plain / `32 tok/s` with 3-token MTP
- **`mrexodia/llama.cpp` default (Q4_K_M on DGX Spark GB10)**: `~25 tok/s` chat / `38 tok/s` raw bench
- **This patch (Q4_K_M on A100 80GB, 512K ctx)**: **`61.4 tok/s`** (with `<think>` reasoning extraction & full MCP tool calling)

---

## What's Inside `patches/openpangu-cuda-opt.patch`

Base commit: [`mrexodia/llama.cpp-openPangu-2.0-Flash@76c92350`](https://github.com/mrexodia/llama.cpp-openPangu-2.0-Flash/commit/76c92350b8674fc2583eb021018ad42ef133452b)

1. **`ggml/src/ggml-cuda/sinkhorn.cu` — Register-Resident 4×4 Sinkhorn + Fused `float4` mHC Pre/Post Kernels**
   - Specializes `ne0 == 4 && ne1 == 4` Sinkhorn iterations into 16 scalar registers with `#pragma unroll`, avoiding local-memory spills (`6.25 ms/tok → 0.60 ms/tok`).
   - Adds vectorized `float4` kernels `hc_pre_4_f32` (`mode=1`) and `hc_post_4_f32` (`mode=2`) dispatched via `GGML_OP_HC_MIX`, fusing 6 separate operations per mHC block into single-pass memory kernels.
2. **`src/models/openpangu-v2.cpp` — Zero-Transpose mHC Graph Wiring**
   - Bypasses `make_xt` (`93` `cpy_scalar_transpose` calls/token) and routes `build_hc_pre` / `build_hc_post` directly to the fused `float4` CUDA kernels (`553` fewer kernels per token).
3. **`common/chat.cpp` — Fix MCP / Complex Tool Schema 500 Crash**
   - Clients like Pi / T3 Code send dozens of MCP tool JSON schemas containing large `maxLength` / `maxItems` constraints that trigger `llama.cpp`'s GBNF grammar error (`number of repetitions exceeds sane defaults`).
   - Restricts GBNF grammar enforcement in `common_chat_params_init_openpangu` to explicit `response_format` JSON schemas while keeping the native OpenPangu PEG parser (`<|tool_call_start|>...<|tool_call_end|>` and `<think>...</think>`) intact.
4. **`ggml/src/ggml-cuda/ggml-cuda.cu` — Per-Shape CUDA Graph Cache Key**
   - Keys CUDA Graphs by `(nodes[0], n_nodes, first/last node shapes)` instead of only `nodes[0]`, preventing different batch sizes (`bs=1..4`) from evicting and re-instantiating each other's CUDA Graphs.

> **Why MTP (`--mtp`) is off by default in `llama-server`**:  
> OpenPangu uses MoME recurrent causal convolutions (`llama_memory_hybrid_iswa`), which do not support partial tail `seq_rm` rollback. On any partial draft rejection (~45% of steps), `llama-server` must restore a state checkpoint and run a second full 92B target pass, capping MTP around `~40 tok/s` vs `61.4 tok/s` single-step decode.

---

## Quickstart

### 1. Deploy on Google Colab (A100 80GB / H100 / G4) or Any 80GB+ CUDA Machine

```bash
git clone https://github.com/IndiumAndy/openpangu-2.0-flash-cuda-opt.git
cd openpangu-2.0-flash-cuda-opt

# Optional: customize served model ID via MODEL_ALIAS (OpenAI /v1/models & /v1/chat/completions)
MODEL_ALIAS="openPangu-2.0-Flash" \
CTX_SIZE=524288 \
TOP_K=40 \
bash scripts/deploy_colab_openpangu.sh
```

> **Tip (Custom Model Alias)**: Set `MODEL_ALIAS="Qwen/Qwen4-35B-A3B"` (or any ID) to expose the endpoint under a custom OpenAI model ID (`--no-ui` is enabled by default).

### 2. Apply the Patch Manually to an Existing Checkout

```bash
git clone --depth 1 https://github.com/mrexodia/llama.cpp-openPangu-2.0-Flash
cd llama.cpp-openPangu-2.0-Flash
git apply /path/to/patches/openpangu-cuda-opt.patch

# Set CMAKE_CUDA_ARCHITECTURES to your GPU (80=A100, 90=H100, 120=Blackwell)
cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DLLAMA_BUILD_SERVER=ON
cmake --build build -j"$(nproc)" --target llama-server
```

Recommended launch command (512K context, A100 80GB):

```bash
./build/bin/llama-server \
  -m /opt/models/openPangu-2.0-Flash-base-Q4_K_M.gguf \
  -ngl 999 \
  -fa on \
  -c 524288 \
  -np 1 \
  --kv-unified \
  --top-k 40 \
  --jinja \
  --alias "openPangu-2.0-Flash" \
  --no-ui \
  --host 0.0.0.0 \
  --port 8000
```

### 3. Client Setup (CC Switch / Pi / Any OpenAI-Compatible Client)

Example `~/.pi/agent/models.json` provider snippet:

```json
"openpangu-colab": {
  "name": "openPangu 2.0 Flash",
  "baseUrl": "https://<your-tunnel>.trycloudflare.com/v1",
  "api": "openai-completions",
  "apiKey": "EMPTY",
  "models": [
    {
      "id": "openPangu-2.0-Flash",
      "name": "openPangu 2.0 Flash",
      "reasoning": true,
      "input": ["text"],
      "contextWindow": 524288,
      "maxTokens": 32768,
      "compat": {
        "supportsStore": false,
        "supportsReasoningEffort": false
      }
    }
  ]
}
```

### 4. Colab Anti-Idle Keepalive (Optional)

```bash
caffeinate -i colab exec -s <session> --timeout 86400 -f scripts/colab_keepalive.py
```

---

## Credits & License

- **Code & patches in this repository**: Licensed under the [MIT License](LICENSE).
- **Upstream `llama.cpp` OpenPangu fork**: [`mrexodia/llama.cpp-openPangu-2.0-Flash`](https://github.com/mrexodia/llama.cpp-openPangu-2.0-Flash) (MIT License).
- **GGUF weights**: [`mrexodia/openPangu-2.0-Flash-GGUF`](https://huggingface.co/mrexodia/openPangu-2.0-Flash-GGUF) converted from [`openpangu/openPangu-2.0-Flash`](https://huggingface.co/openpangu/openPangu-2.0-Flash) (subject to the OpenPangu Model License Agreement v2.0).
