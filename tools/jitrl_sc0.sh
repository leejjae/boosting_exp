#!/usr/bin/env bash
# Upstream JitRL on Jericho WITHOUT the game's score (GUIDE_JSC0.md): library, zork1, zork3; 25 episodes x 50 steps.
# The agent rewards itself (upstream's LLM step scorer); the game's step reward, running score, score sentence and
# final score are not shown to it. The repo code is not changed: tools/jitrl_sc0_patch.py builds a patched copy under
# experiments/jitrl_jericho/runs/noreward/. Same servers, arguments and seed as tools/jitrl_jer.sh:
#   :8000 Qwen3-32B-AWQ (actor, history summaries, step scorer; thinking off)   :8002 Qwen3-Embedding-8B (4096-d)
#
#   bash tools/jitrl_sc0.sh <server> check | smoke | run | status | pack        STRIP=1 adds the library "strip" run
set -uo pipefail
SERVER=${1:?server name (a3090 | r4090 | s5090)}
PHASE=${2:?phase: check | smoke | run | status | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-/workspace/venvs/jitrl_jer/bin/python}
SRC=experiments/jitrl_jericho
ROOT=$SRC/runs/noreward                 # code_sc0/ code_strip/ = patched copies, sc0/ strip/ smoke/ = outputs
LOGS=logs/jitrl_sc0; mkdir -p "$LOGS" "$ROOT"
GAMES=(library zork1 zork3)
EPISODES=25
export JITRL_LLM_BASE_URL=http://localhost:8000/v1 JITRL_EMBED_BASE_URL=http://localhost:8002/v1
export JITRL_EMBED_MODEL=qwen3-embedding-8b JITRL_EMBED_DIM=4096 PYTHONUNBUFFERED=1
COMMON=(--rom_path /workspace/jericho_roms/ --agent_type jitrl --llm_model qwen3-32b --eval_llm_model qwen3-32b
        --gamma 0.95 --top_actions 3 --seed 0)
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
runs() { echo "sc0:library sc0:zork1 sc0:zork3"; [ "${STRIP:-0}" = 1 ] && echo "strip:library"; }   # variant:game
scores() { grep -o "Run [0-9]*/$EPISODES finished. Score: [-0-9.]*" "$LOGS/$1.log" 2>/dev/null | sed 's/.*Score: //' | paste -sd' '; }
errors() { grep -c "Traceback\|Hit openai.error\|Failed to get" "$LOGS/$1.log" 2>/dev/null || true; }
fallbacks() { grep -c "Falling back to reward" "$LOGS/$1.log" 2>/dev/null || true; }   # episodes whose step scores could not be parsed: all 0
build() { "$PY" tools/jitrl_sc0_patch.py "$SRC" "$ROOT/code_$1" "$1"; }

case "$PHASE" in
check)
  bad=0; ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  [ -x "$PY" ] && "$PY" -c "import jericho, openai, tiktoken, faiss, spacy" 2>/dev/null && ok "venv $PY" || no "venv $PY"
  for g in "${GAMES[@]}"; do [ -f /workspace/jericho_roms/$g.z5 ] && ok "rom $g" || no "rom $g missing"; done
  curl -sf localhost:8000/v1/models | grep -q '"qwen3-32b"' && ok ":8000 qwen3-32b" || no ":8000 qwen3-32b down"
  curl -sf localhost:8002/v1/models | grep -q '"qwen3-embedding-8b"' && ok ":8002 qwen3-embedding-8b" || no ":8002 embedding server down"
  ctx=$(curl -sf localhost:8000/v1/models | "$PY" -c "import json,sys; print(json.load(sys.stdin)['data'][0].get('max_model_len'))" 2>/dev/null)
  [ "$ctx" = 16384 ] && ok ":8000 max_model_len 16384" || no ":8000 max_model_len is '$ctx', must be 16384 (as in every other JitRL run)"
  d=$(curl -sf localhost:8002/v1/embeddings -H 'Content-Type: application/json' -d '{"model":"qwen3-embedding-8b","input":"x"}' \
      | "$PY" -c "import json,sys; print(len(json.load(sys.stdin)['data'][0]['embedding']))" 2>/dev/null)
  [ "$d" = 4096 ] && ok "embedding dim 4096" || no "embedding dim is '$d', must be 4096"
  for v in sc0 strip; do build $v > /dev/null && ok "patched copy $v" || no "patch $v (run: $PY tools/jitrl_sc0_patch.py $SRC $ROOT/code_$v $v)"; done
  for r in $(runs); do v=${r%%:*}; g=${r##*:}; [ -e "$ROOT/$v/$g" ] && say "note: $ROOT/$v/$g exists; run will not start that game again"; done
  pgrep -f "main[.]py --game_name" > /dev/null && say "note: a JitRL run is already going"
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"; exit $bad ;;
smoke)
  rm -rf "$ROOT/smoke"; build sc0 || exit 1
  say "smoke: sc0, library, 2 episodes x 8 steps"
  (cd "$ROOT/code_sc0" && "$PY" main.py --game_name library --output_path ../smoke --eval_runs 2 --env_step_limit 8 "${COMMON[@]}") \
    > "$LOGS/smoke.log" 2>&1; echo "exit $?"
  "$PY" - "$ROOT/smoke/library/jitrl/qwen3-32b" "$LOGS/smoke.log" <<'EOF'
import glob, json, re, sys
mem, log = sys.argv[1], open(sys.argv[2]).read()
eps = [json.loads(l) for l in open(f'{mem}/episodes.jsonl')]
steps = [s for e in eps for s in e.get('steps', [])]
import faiss
idx = faiss.read_index(f'{mem}/state_vectors.index')
texts = [open(f, errors='replace').read() for f in glob.glob(f'{mem}/*/episode_*.txt')] + [log]   # what the run wrote step by step
sent = sum('your score has' in (s.get('state') or '').lower() for s in steps) + sum(len(re.findall(r'(?i)your score has', t)) for t in texts)
rewards = sorted({s.get('reward') for s in steps})
scored = sum(s.get('llm_step_score') is not None for s in steps)
errs = len(re.findall(r'Traceback|Hit openai\.error|Failed to get', log))
fall = len(re.findall(r'Falling back to reward', log))   # the scorer's JSON could not be parsed (sampling at T=0.8); upstream then scores 0
print(f'episodes {len(eps)} | steps {len(steps)} | score sentences read {sent} | stored step rewards {rewards} | '
      f'steps with the agent\'s own score {scored} | vectors {idx.ntotal} dim {idx.d} | errors {errs} | scorer fallbacks {fall} of 2')
good = (len(eps) == 2 and sent == 0 and set(rewards) <= {0, -10} and scored > 0 and idx.d == 4096 and idx.ntotal > 0 and errs == 0 and fall < 2)
print('SMOKE PASSED' if good else 'SMOKE FAILED')
EOF
  ;;
run)
  pgrep -f "tools/jitrl_sc0[.]sh $SERVER queue" > /dev/null && { say "already running"; exit 0; }
  STRIP=${STRIP:-0} nohup bash tools/jitrl_sc0.sh "$SERVER" queue >> "$LOGS/queue.log" 2>&1 &
  say "started (log $LOGS/queue.log)"; sleep 3; tail -n 6 "$LOGS/queue.log" ;;
queue)
  say "start on $SERVER / $(hostname) ($(git rev-parse --short HEAD)): $(runs | paste -sd' '), $EPISODES episodes x 50 steps"
  build sc0 || exit 1; [ "${STRIP:-0}" = 1 ] && { build strip || exit 1; }
  for r in $(runs); do v=${r%%:*}; g=${r##*:}
    if [ -e "$ROOT/$v/$g" ]; then say "$v $g: $ROOT/$v/$g exists, not started (upstream has no resume; move it away for a fresh run)"; continue; fi
    (cd "$ROOT/code_$v" && "$PY" main.py --game_name "$g" --output_path "../$v" --eval_runs $EPISODES --env_step_limit 50 "${COMMON[@]}") \
      > "$LOGS/${g}_$v.log" 2>&1 &
    say "$v $g started (pid $!, log $LOGS/${g}_$v.log)"
  done
  wait
  for r in $(runs); do v=${r%%:*}; g=${r##*:}; say "$v $g: $(scores ${g}_$v | wc -w)/$EPISODES episodes, errors $(errors ${g}_$v), scorer fallbacks $(fallbacks ${g}_$v)"; done
  say "QUEUE DONE" ;;
status)
  for r in sc0:library sc0:zork1 sc0:zork3 strip:library; do v=${r%%:*}; g=${r##*:}; [ -f "$LOGS/${g}_$v.log" ] || continue
    s=$(scores ${g}_$v); n=$(echo $s | wc -w)
    say "$v $g: $n/$EPISODES | errors $(errors ${g}_$v) | scorer fallbacks $(fallbacks ${g}_$v) | mean $(echo $s | awk '{t=0; for(i=1;i<=NF;i++) t+=$i; if (NF) printf "%.2f", t/NF; else printf "-"}') | $s"
  done
  pgrep -f "main[.]py --game_name" > /dev/null && say "running" || say "not running" ;;
pack)
  mkdir -p results; T=results/jitrl_sc0_jer__$SERVER
  cp "$LOGS"/*.log "$ROOT"/ 2>/dev/null
  ( cd "$ROOT" && tar -czf "$REPO/$T.tar.gz" --exclude='*.index' --exclude='__pycache__' --exclude='smoke' \
      $(ls -d sc0 strip code_sc0 code_strip 2>/dev/null) $(ls *.log 2>/dev/null) )
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "host: $(hostname)"; echo "git: $(git rev-parse HEAD)"
    echo "setting: upstream JitRL, no game score (GUIDE_JSC0.md), $EPISODES episodes x 50 steps, seed 0, gamma 0.95, top_actions 3"
    for r in sc0:library sc0:zork1 sc0:zork3 strip:library; do v=${r%%:*}; g=${r##*:}; [ -f "$LOGS/${g}_$v.log" ] || continue
      s=$(scores ${g}_$v); echo "$v $g: $(echo $s | wc -w)/$EPISODES episodes | errors $(errors ${g}_$v) | scorer fallbacks $(fallbacks ${g}_$v) | scores $s"; done
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
    curl -sf localhost:8000/v1/models | "$PY" -c "import json,sys; d=json.load(sys.stdin)['data'][0]; print('llm', d['id'], 'max_model_len', d.get('max_model_len'))" 2>/dev/null
    "$PY" -c "from importlib.metadata import version as v; print('jericho', v('jericho'), 'faiss', v('faiss-cpu'), 'openai', v('openai'))"
    echo "index files (*.index) are left out of the tarball"
  } > "$T.ENV.txt"
  ls -la "$T".*
  git add "$T.tar.gz" "$T.ENV.txt"
  git commit -m "Upstream JitRL Jericho without the game's score (sc0; library, zork1, zork3; $EPISODES x 50) results: $SERVER" && say "committed; now: git push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
