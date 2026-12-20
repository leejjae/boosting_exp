#!/usr/bin/env bash
# Upstream JitRL Jericho experiment (liushiliushi/JitRL 143d221, experiments/jitrl_jericho) with Qwen3-32B-AWQ instead of
# the OpenRouter models, the paper's learning-curve setting: library, zork1, zork3; 50 episodes x 50 steps; the game
# reward at every step (upstream: the step reward, or the LLM step score where the reward is 0); gamma 0.95; 3 actions.
# Patches: experiments/jitrl_jericho/PATCHES.md. a3090 only:
#   GPU 0,1 :8000 Qwen3-32B-AWQ (actor, history summaries, step scorer; thinking off)
#   GPU 2   :8002 Qwen3-Embedding-8B (vLLM --task embed, 4096-d), replaces text-embedding-ada-002
#
#   bash tools/jitrl_jer.sh check | smoke | run | status | pack
set -uo pipefail
PHASE=${1:?phase: check | smoke | run | queue | status | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-/workspace/venvs/jitrl_jer/bin/python}
CODE=experiments/jitrl_jericho
OUT=$CODE/runs/main
SMOKE=$CODE/runs/smoke
LOGS=logs/jitrl_jer; mkdir -p "$LOGS"
GAMES=(library zork1 zork3)
export JITRL_LLM_BASE_URL=http://localhost:8000/v1 JITRL_EMBED_BASE_URL=http://localhost:8002/v1
export JITRL_EMBED_MODEL=qwen3-embedding-8b JITRL_EMBED_DIM=4096 PYTHONUNBUFFERED=1
COMMON=(--rom_path /workspace/jericho_roms/ --agent_type jitrl --llm_model qwen3-32b --eval_llm_model qwen3-32b
        --gamma 0.95 --top_actions 3 --seed 0)
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
episodes() {  # $1 = output dir, $2 = game: finished episodes (the upstream summary is rewritten after every episode)
  "$PY" - "$1" "$2" <<'EOF'
import glob, json, sys
fs = sorted(glob.glob(f'{sys.argv[1]}/{sys.argv[2]}/jitrl/qwen3-32b/*/evaluation_summary_*.json'))
print(len(json.load(open(fs[-1]))['individual_scores']) if fs else 0)
EOF
}

case "$PHASE" in
check)
  bad=0; ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  [ -x "$PY" ] && "$PY" -c "import jericho, openai, tiktoken, faiss, spacy" 2>/dev/null && ok "venv $PY" || no "venv $PY"
  for g in "${GAMES[@]}"; do [ -f /workspace/jericho_roms/$g.z5 ] && ok "rom $g" || no "rom $g missing"; done
  curl -sf localhost:8000/v1/models | grep -q '"qwen3-32b"' && ok ":8000 qwen3-32b" || no ":8000 qwen3-32b down"
  curl -sf localhost:8002/v1/models | grep -q '"qwen3-embedding-8b"' && ok ":8002 qwen3-embedding-8b" || no ":8002 embedding server down"
  for g in "${GAMES[@]}"; do [ -e "$OUT/$g" ] && say "note: $OUT/$g exists (upstream reloads its memory; a fresh run needs it moved away)"; done
  pgrep -f "jitrl_jericho/main[.]py|main[.]py --game_name" > /dev/null && say "note: a run is already going"
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"; exit $bad ;;
smoke)
  rm -rf "$SMOKE"
  say "smoke: library, 2 episodes x 8 steps (:8000 + :8002)"
  (cd $CODE && "$PY" main.py --game_name library --output_path runs/smoke --eval_runs 2 --env_step_limit 8 "${COMMON[@]}") \
    > "$LOGS/smoke.log" 2>&1; echo "exit $?"
  grep -c "Hit openai.error\|Traceback\|Failed to get\|\[patch\]" "$LOGS/smoke.log" | xargs echo "errors/patch lines:"
  "$PY" - "$SMOKE" <<'EOF'
import glob, json, pickle, sys
smoke = sys.argv[1]
s = json.load(open(sorted(glob.glob(f'{smoke}/library/jitrl/qwen3-32b/*/evaluation_summary_*.json'))[-1]))
mem = f'{smoke}/library/jitrl/qwen3-32b'
eps = [json.loads(l) for l in open(f'{mem}/episodes.jsonl')]
meta = pickle.load(open(f'{mem}/step_metadata.pkl', 'rb'))
import faiss
idx = faiss.read_index(f'{mem}/state_vectors.index')
a = s['all_args']
scored = [st.get('llm_step_score') for e in eps for st in e.get('steps', [])]
print('scores', s['individual_scores'], '| episodes in memory', len(eps), '| steps with llm_step_score',
      sum(x is not None for x in scored), '/', len(scored), '| vectors', idx.ntotal, 'dim', idx.d, '| metadata', len(meta))
print('gamma', a['gamma'], 'top_actions', a['top_actions'], 'steps', a['env_step_limit'], 'model', a['llm_model'], a['eval_llm_model'])
good = len(s['individual_scores']) == 2 and len(eps) == 2 and idx.d == 4096 and idx.ntotal > 0 and a['gamma'] == 0.95
print('SMOKE PASSED' if good else 'SMOKE FAILED')
EOF
  ;;
run)
  pgrep -f "tools/jitrl_jer[.]sh queue" > /dev/null && { say "already running"; exit 0; }
  nohup bash tools/jitrl_jer.sh queue >> "$LOGS/queue.log" 2>&1 &
  say "started (log $LOGS/queue.log)"; sleep 3; tail -n 4 "$LOGS/queue.log" ;;
queue)
  say "start on $(hostname) ($(git rev-parse --short HEAD)): ${GAMES[*]}, 50 episodes x 50 steps"
  for g in "${GAMES[@]}"; do
    if [ -e "$OUT/$g" ]; then say "$g: $OUT/$g exists, not started (move it away for a fresh run)"; continue; fi
    (cd $CODE && "$PY" main.py --game_name "$g" --output_path runs/main --eval_runs 50 --env_step_limit 50 "${COMMON[@]}") \
      > "$LOGS/$g.log" 2>&1 &
    say "$g started (pid $!, log $LOGS/$g.log)"
  done
  wait
  for g in "${GAMES[@]}"; do say "$g: $(episodes "$OUT" "$g")/50 episodes"; done
  say "QUEUE DONE" ;;
status)
  for g in "${GAMES[@]}"; do
    say "$g: $(episodes "$OUT" "$g")/50 episodes, last: $(grep -o 'Run [0-9]*/50 finished. Score: [-0-9.]*' "$LOGS/$g.log" 2>/dev/null | tail -n 1)"
  done
  pgrep -f "main[.]py --game_name" > /dev/null && say "running" || say "not running"
  grep -h -c "Traceback" "$LOGS"/{library,zork1,zork3}.log 2>/dev/null | paste -sd' ' | xargs echo "tracebacks per game:" ;;
pack)
  mkdir -p results
  tar -czf results/jitrl_jer__a3090.tar.gz -C $CODE/runs main
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: a3090"; echo "host: $(hostname)"; echo "git: $(git rev-parse HEAD)"
    for g in "${GAMES[@]}"; do echo "$g: $(episodes "$OUT" "$g")/50 episodes"; done
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
    "$PY" -c "from importlib.metadata import version as v; print('jericho', v('jericho'), 'faiss', v('faiss-cpu'), 'openai', v('openai'))"
  } > results/jitrl_jer__a3090.ENV.txt
  ls -la results/jitrl_jer__a3090.*
  git add results/jitrl_jer__a3090.tar.gz results/jitrl_jer__a3090.ENV.txt
  git commit -m "Upstream JitRL Jericho (library, zork1, zork3; 50 x 50; Qwen3-32B-AWQ) results: a3090" && say "committed; now: git push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
