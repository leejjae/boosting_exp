#!/usr/bin/env bash
# s5090 (RTX 5090 x2): ONE Qwen3-32B-AWQ server, tensor-parallel 2 over both GPUs, on :8000 for all 12 streams.
# Same model arguments as tools/start_vllm.sh (the reference server); only --max-num-seqs is raised (12 streams on one
# server instead of 4) and nothing else.
#   VLLM_PYTHON=~/vllm_env092/bin/python bash tools/start_vllm_5090.sh            # vLLM 0.9.2, fp16 (= reference)
#   DTYPE=bfloat16 VLLM_PYTHON=/workspace/venvs/vllm/bin/python bash tools/start_vllm_5090.sh
#       fallback ONLY if 0.9.2 cannot run on the 5090s: newer vLLM + fp16 overflows on long WebArena pages
#       (inf/NaN logprobs, HTTP 400), so the fallback also switches to bfloat16. Record which one was used.
set -euo pipefail
VLLM_PYTHON=${VLLM_PYTHON:-$HOME/vllm_env092/bin/python}
REPO=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$REPO/logs"
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARGS=(--model Qwen/Qwen3-32B-AWQ --revision 0499c3ac83fdef8810b907a23894ba91e95eddd8
      --served-model-name qwen3-32b --max-model-len 16384 --max-logprobs 20 --enable-prefix-caching
      --tensor-parallel-size 2 --gpu-memory-utilization 0.88 --max-num-seqs 32 --enforce-eager)
[ -n "${DTYPE:-}" ] && ARGS+=(--dtype "$DTYPE")
if curl -sf localhost:8000/v1/models > /dev/null; then echo ":8000 already up"; exit 0; fi
CUDA_VISIBLE_DEVICES=0,1 nohup "$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server "${ARGS[@]}" --port 8000 \
  > "$REPO/logs/vllm_8000.log" 2>&1 &
echo "started :8000 on GPU 0,1 (pid $!), log logs/vllm_8000.log, dtype=${DTYPE:-auto(fp16 for AWQ)}"
for i in $(seq 1 90); do curl -sf localhost:8000/v1/models > /dev/null && break; sleep 20; done
curl -sf localhost:8000/v1/models > /dev/null && echo ":8000 ready" || { echo ":8000 NOT ready after 30 min; see logs/vllm_8000.log"; exit 1; }
