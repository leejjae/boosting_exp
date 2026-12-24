#!/usr/bin/env bash
# Servers for tools/jitrl_sc0.sh on a TWO-GPU machine (r4090: RTX 4090 x2, 24 GB; also s5090), GUIDE_JSC0.md section 2.
# Both models are split over both GPUs (tensor-parallel 2), because one 24 GB GPU cannot hold half of Qwen3-32B-AWQ
# (9.0 GiB) plus the whole Qwen3-Embedding-8B (14.1 GiB) with any KV cache left:
#   :8002 Qwen3-Embedding-8B   bf16, --task embed, tensor-parallel 2, EMB_UTIL (default 0.35)   started FIRST
#   :8000 Qwen3-32B-AWQ        the arguments of tools/start_vllm_5090.sh, only LLM_UTIL (default 0.54) instead of 0.88
# The defaults are for 24 GB GPUs. Tested on s5090 with the same byte budgets (EMB_UTIL=0.2639 LLM_UTIL=0.4072 of 31.36 GiB):
# embedding worker 10,120 MiB + LLM worker 13,604 MiB = 23.8 GB used per GPU, LLM KV cache 26,336 tokens (1.61 x 16,384).
# A 4090 offers about 24,200 MiB, so nothing else may use the GPUs. If :8000 does not start for lack of memory, lower
# LLM_UTIL by 0.01 (about 2,000 tokens of KV cache each); do not change --max-model-len or the embedding dtype.
# Model, revision, dtype and --max-model-len 16384 of the LLM are unchanged, so the JitRL run is comparable with the others.
#
#   VLLM_PYTHON=~/vllm_env/bin/python bash tools/jitrl_sc0_serve.sh up      # stop :8000, start :8002 then :8000
#   VLLM_PYTHON=~/vllm_env/bin/python bash tools/jitrl_sc0_serve.sh down    # stop both, start the normal :8000 again
# Stop every experiment that uses :8000 BEFORE `up`: the server is restarted and running requests are lost.
set -uo pipefail
PHASE=${1:?phase: up | down}
VLLM_PYTHON=${VLLM_PYTHON:-$HOME/vllm_env/bin/python}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"; mkdir -p logs
EMB_UTIL=${EMB_UTIL:-0.35}; LLM_UTIL=${LLM_UTIL:-0.54}
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
stop_servers() {   # by pid, then wait until both GPUs are free
  local pids; pids=$(ps -eo pid,args | grep "[v]llm.entrypoints.openai.api_server" | grep -e "--port 800[02]" | awk '{print $1}')
  [ -n "$pids" ] && { say "stopping vLLM servers: $(echo $pids)"; kill $pids; }
  for i in $(seq 1 60); do
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 2000 ] && return 0; sleep 3
  done
  say "GPU memory is still in use after 3 min:"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; return 1
}
wait_ready() {     # $1 port, $2 log
  for i in $(seq 1 180); do
    curl -sf "localhost:$1/v1/models" > /dev/null && { say ":$1 ready"; return 0; }
    pgrep -f "[a]pi_server.*--port $1" > /dev/null || { say ":$1 process ended; last lines of $2:"; tail -n 15 "$2"; return 1; }
    sleep 10
  done
  say ":$1 NOT ready after 30 min; see $2"; return 1
}

case "$PHASE" in
up)
  [ "$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)" = 2 ] || { say "this script is for a two-GPU server"; exit 1; }
  stop_servers || exit 1
  CUDA_VISIBLE_DEVICES=0,1 nohup "$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-Embedding-8B \
    --revision 1d8ad4ca9b3dd8059ad90a75d4983776a23d44af --served-model-name qwen3-embedding-8b --task embed \
    --dtype bfloat16 --max-model-len 8192 --tensor-parallel-size 2 --gpu-memory-utilization "$EMB_UTIL" --port 8002 \
    > logs/vllm_8002_embed.log 2>&1 &
  say "started :8002 embedding (pid $!, util $EMB_UTIL, log logs/vllm_8002_embed.log)"
  wait_ready 8002 logs/vllm_8002_embed.log || exit 1
  CUDA_VISIBLE_DEVICES=0,1 nohup "$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-32B-AWQ \
    --revision 0499c3ac83fdef8810b907a23894ba91e95eddd8 --served-model-name qwen3-32b --max-model-len 16384 \
    --max-logprobs 20 --enable-prefix-caching --tensor-parallel-size 2 --gpu-memory-utilization "$LLM_UTIL" \
    --max-num-seqs 32 --enforce-eager --port 8000 > logs/vllm_8000_jitrl.log 2>&1 &
  say "started :8000 LLM (pid $!, util $LLM_UTIL, log logs/vllm_8000_jitrl.log)"
  wait_ready 8000 logs/vllm_8000_jitrl.log || exit 1
  say "LLM $(grep -ho 'GPU KV cache size: [0-9,]* tokens' logs/vllm_8000_jitrl.log | tail -n 1) (tested layout: 26,336; must be at least 16,384)"
  say "GPU memory used (MiB): $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | paste -sd'|')"
  say "SERVERS UP; next: bash tools/jitrl_sc0.sh <server> check" ;;
down)
  pgrep -f "main[.]py --game_name" > /dev/null && { say "a JitRL run is still going: not stopping the servers"; exit 1; }
  stop_servers || exit 1
  VLLM_PYTHON="$VLLM_PYTHON" bash tools/start_vllm_5090.sh ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
