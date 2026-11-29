#!/usr/bin/env bash
# Two Qwen3-32B-AWQ servers, identical to the reference server (RTX 3090 x4):
#   GPU 0,1 -> :8000 (shopping, reddit streams)   GPU 2,3 -> :8002 (shopping_admin, gitlab streams)
#   VLLM_PYTHON=~/vllm_env/bin/python bash tools/start_vllm.sh
set -euo pipefail
VLLM_PYTHON=${VLLM_PYTHON:-$HOME/vllm_env/bin/python}
REPO=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$REPO/logs"
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARGS=(--model Qwen/Qwen3-32B-AWQ --revision 0499c3ac83fdef8810b907a23894ba91e95eddd8
      --served-model-name qwen3-32b --max-model-len 16384 --max-logprobs 20 --enable-prefix-caching
      --tensor-parallel-size 2 --gpu-memory-utilization 0.88 --max-num-seqs 16 --enforce-eager)
for spec in "0,1 8000" "2,3 8002"; do
  set -- $spec
  if curl -sf "localhost:$2/v1/models" > /dev/null; then echo ":$2 already up"; continue; fi
  CUDA_VISIBLE_DEVICES=$1 nohup "$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server "${ARGS[@]}" --port "$2" \
    > "$REPO/logs/vllm_$2.log" 2>&1 &
  echo "started :$2 on GPU $1 (pid $!), log logs/vllm_$2.log"
done
for p in 8000 8002; do
  for i in $(seq 1 90); do curl -sf "localhost:$p/v1/models" > /dev/null && break; sleep 20; done
  curl -sf "localhost:$p/v1/models" > /dev/null && echo ":$p ready" || { echo ":$p NOT ready after 30 min; see logs/vllm_$p.log"; exit 1; }
done
