#!/usr/bin/env bash
# One-click build, CUDA patch, download & launch script for openPangu-2.0-Flash (Q4_K_M)
# Tested on NVIDIA A100-SXM4-80GB (SM80) & compatible with H100 (SM90) / Blackwell G4 (SM120).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_FILE="${PATCH_FILE:-${SCRIPT_DIR}/../patches/openpangu-cuda-opt.patch}"

WORK_DIR="${WORK_DIR:-/opt/llama.cpp-openpangu}"
MODEL_DIR="${MODEL_DIR:-/opt/models}"
MODEL_REPO="${MODEL_REPO:-mrexodia/openPangu-2.0-Flash-GGUF}"
MODEL_FILE="${MODEL_FILE:-openPangu-2.0-Flash-base-Q4_K_M.gguf}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
CTX_SIZE="${CTX_SIZE:-524288}"
TOP_K="${TOP_K:-40}"
MODEL_ALIAS="${MODEL_ALIAS:-openPangu-2.0-Flash}"
ENABLE_CLOUDFLARED="${ENABLE_CLOUDFLARED:-1}"

# Auto-detect CUDA SM arch (e.g. 80 for A100, 90 for H100, 120 for RTX PRO 6000 / G4)
if [ -z "${CUDA_ARCH:-}" ]; then
  CUDA_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.' | tr -d ' ')"
fi
echo "[INFO] Target CUDA SM architecture: ${CUDA_ARCH}"

# 1) Install minimal build deps & cloudflared
if ! command -v ninja >/dev/null 2>&1; then
  DEBIAN_FRONTEND=noninteractive apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends ninja-build libcurl4-openssl-dev >/dev/null
fi

if [ "${ENABLE_CLOUDFLARED}" = "1" ] && ! command -v cloudflared >/dev/null 2>&1; then
  curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
fi

mkdir -p "${MODEL_DIR}"

# 2) Download Q4_K_M GGUF weights in background while compiling llama-server
(
  set -euo pipefail
  export HF_HUB_ENABLE_HF_TRANSFER=1
  export HF_XET_HIGH_PERFORMANCE=1
  pip install -q --no-cache-dir -U huggingface_hub hf_transfer hf_xet
  python3 - "${MODEL_REPO}" "${MODEL_FILE}" "${MODEL_DIR}" <<'PY'
import sys, time
from huggingface_hub import hf_hub_download
repo, fname, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
t0 = time.time()
print(f"[DL] Downloading {repo}/{fname} -> {out_dir} ...", flush=True)
p = hf_hub_download(repo_id=repo, filename=fname, local_dir=out_dir)
print(f"[DL] Done: {p} ({time.time() - t0:.1f}s)", flush=True)
PY
) > /tmp/model_dl.log 2>&1 &
DL_PID=$!

# 3) Clone fork, apply CUDA + MCP tool-calling patch, and build llama-server
if [ ! -d "${WORK_DIR}/.git" ]; then
  rm -rf "${WORK_DIR}"
  git clone --depth 1 https://github.com/mrexodia/llama.cpp-openPangu-2.0-Flash "${WORK_DIR}"
fi

cd "${WORK_DIR}"
if [ -f "${PATCH_FILE}" ]; then
  if git apply --check "${PATCH_FILE}" 2>/dev/null; then
    git apply "${PATCH_FILE}"
    echo "[INFO] Applied patch: ${PATCH_FILE}"
  else
    echo "[INFO] Patch already applied or skipped: ${PATCH_FILE}"
  fi
fi

cmake -B build -G Ninja \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON
cmake --build build -j"$(nproc)" --target llama-server

echo "[INFO] Waiting for model download (PID ${DL_PID})..."
wait "${DL_PID}"
cat /tmp/model_dl.log

# 4) Launch detached llama-server
pkill -f "llama-server" >/dev/null 2>&1 || true
sleep 1

cat > /tmp/start_pangu.sh <<SCRIPT
#!/usr/bin/env bash
export LD_LIBRARY_PATH="${WORK_DIR}/build/bin:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}"
exec "${WORK_DIR}/build/bin/llama-server" \\
  -m "${MODEL_DIR}/${MODEL_FILE}" \\
  -ngl 999 \\
  -fa on \\
  -c ${CTX_SIZE} \\
  -np 1 \\
  --kv-unified \\
  --top-k ${TOP_K} \\
  --jinja \\
  --alias "${MODEL_ALIAS}" \\
  --no-ui \\
  --host "${HOST}" \\
  --port ${PORT}
SCRIPT
chmod +x /tmp/start_pangu.sh
rm -f /tmp/pangu_server.log
nohup setsid /tmp/start_pangu.sh > /tmp/pangu_server.log 2>&1 < /dev/null &

for i in $(seq 1 90); do
  if curl -sf "http://localhost:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "[INFO] llama-server ready on http://localhost:${PORT}/v1 (alias: ${MODEL_ALIAS})"
    break
  fi
  sleep 2
done

# 5) Optional Cloudflare Quick Tunnel
if [ "${ENABLE_CLOUDFLARED}" = "1" ]; then
  if ! pgrep -f "cloudflared tunnel --url http://localhost:${PORT}" >/dev/null 2>&1; then
    rm -f /tmp/cloudflared.log
    nohup setsid cloudflared tunnel --url "http://localhost:${PORT}" > /tmp/cloudflared.log 2>&1 < /dev/null &
  fi
  for i in $(seq 1 20); do
    URL="$(grep -oE 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com' /tmp/cloudflared.log | head -n 1 || true)"
    if [ -n "${URL}" ]; then
      echo "[INFO] Public OpenAI Base URL: ${URL}/v1"
      break
    fi
    sleep 1
  done
fi
