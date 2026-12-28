#!/usr/bin/env bash
# COPY of tools/jitrl_sc0.sh with ONE difference: the discount of JitRL's cross-episode memory is GAMMA (required), not the
# fixed 0.95 of every other JitRL run (upstream default 0.5; experiments/jitrl_jericho/PATCHES.md). Made 12/28 because the
# original must not change while its sets e50e / e50f are running. Use a set name of its own:
#   GAMMA=0.5 SET=e50g EPISODES=50 RUNS="sc0e:zork1:0 ..." bash tools/jitrl_sc0g.sh <server> check | smoke | run | status | pack
# Upstream JitRL on Jericho WITHOUT the game's score (GUIDE_JSC0.md): library, zork1, zork3; 25 episodes x 50 steps.
# The agent rewards itself (upstream's LLM step scorer); the game's step reward, running score, score sentence and
# final score are not shown to it. The repo code is not changed: tools/jitrl_sc0_patch.py builds a patched copy under
# experiments/jitrl_jericho/runs/noreward/. Same servers, arguments and seed as tools/jitrl_jer.sh:
#   :8000 Qwen3-32B-AWQ (actor, history summaries, step scorer; thinking off)   :8002 Qwen3-Embedding-8B (4096-d)
#
#   bash tools/jitrl_sc0.sh <server> check | smoke | run | status | pack        STRIP=1 adds the library "strip" run
#
# A named set of runs (coord/queue/<server>.md) has its own directories, logs and pack, so the outputs of GUIDE_JSC0.md
# are never touched:
#   SET=e50 EPISODES=50 RUNS="sc0n:library:0 sc0n:library:1 sc0:zork1:0" bash tools/jitrl_sc0.sh <server> run
#   RUNS = variant:game:seed ...   variant: sc0 | strip | sc0n | sc0e | sc0ne (sc0e, sc0ne = no signal of the end of an episode; tools/jitrl_sc0_patch.py; sc0n = sc0 without upstream's
#   hand-added Library command "ask technician about gate").  All runs of a set start at once.
#   outputs experiments/jitrl_jericho/runs/noreward/<SET>/<variant>_s<seed>/<game>, logs logs/jitrl_sc0/<SET>/,
#   pack results/jitrl_sc0_<SET>_jer__<server>.*
# Without SET and RUNS the script does exactly what GUIDE_JSC0.md describes (three sc0 games, seed 0, 25 episodes).
set -uo pipefail
SERVER=${1:?server name (a3090 | r4090 | s5090)}
PHASE=${2:?phase: check | smoke | run | status | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-/workspace/venvs/jitrl_jer/bin/python}
SRC=experiments/jitrl_jericho
SET=${SET:-}; RUNS=${RUNS:-}; EPISODES=${EPISODES:-25}; export SET RUNS EPISODES
GAMMA=${GAMMA:?GAMMA=<discount>, e.g. 0.5}; export GAMMA
[[ "$GAMMA" =~ ^0\.[0-9]+$ ]] || { echo "GAMMA must look like 0.5" >&2; exit 2; }
[ -n "$SET" ] || { echo "this copy needs SET=<name> (its own directory)" >&2; exit 2; }
[ -n "$RUNS" ] && [ -z "$SET" ] && { echo "RUNS needs SET=<name>: a set keeps its own directory" >&2; exit 2; }
[ -n "$SET" ] && [ -z "$RUNS" ] && { echo "SET needs RUNS=\"variant:game:seed ...\"" >&2; exit 2; }
[[ "$SET" =~ ^[a-z0-9]*$ ]] || { echo "SET: lower-case letters and digits only" >&2; exit 2; }
[[ "$EPISODES" =~ ^[1-9][0-9]*$ ]] || { echo "EPISODES must be a positive integer" >&2; exit 2; }
for r in $RUNS; do [[ "$r" =~ ^(sc0|strip|sc0n|sc0e|sc0ne):[a-z0-9]+:[0-9]+$ ]] || { echo "RUNS: '$r' is not variant:game:seed" >&2; exit 2; }; done
[ "$(echo $RUNS | tr ' ' '\n' | sort | uniq -d | wc -l)" = 0 ] || { echo "RUNS: a run is listed twice" >&2; exit 2; }
ROOT=$SRC/runs/noreward${SET:+/$SET}    # code_<variant>/ = patched copies, <output>/ smoke/ = outputs
LOGS=logs/jitrl_sc0${SET:+/$SET}; mkdir -p "$LOGS" "$ROOT"
PACK=results/jitrl_sc0${SET:+_$SET}_jer__$SERVER
export JITRL_LLM_BASE_URL=http://localhost:8000/v1 JITRL_EMBED_BASE_URL=http://localhost:8002/v1
export JITRL_EMBED_MODEL=qwen3-embedding-8b JITRL_EMBED_DIM=4096 PYTHONUNBUFFERED=1
COMMON=(--rom_path /workspace/jericho_roms/ --agent_type jitrl --llm_model qwen3-32b --eval_llm_model qwen3-32b
        --gamma "$GAMMA" --top_actions 3)
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
# variant:game:seed of the runs to start, and of every run status / pack may find a log of
runs() { if [ -n "$RUNS" ]; then echo $RUNS; else echo "sc0:library:0 sc0:zork1:0 sc0:zork3:0"; [ "${STRIP:-0}" = 1 ] && echo "strip:library:0"; fi; }
known() { if [ -n "$RUNS" ]; then echo $RUNS; else echo "sc0:library:0 sc0:zork1:0 sc0:zork3:0 strip:library:0"; fi; }
# split <variant:game:seed> -> v g s, out = output directory under $ROOT, log = log name under $LOGS
split() { v=${1%%:*}; s=${1##*:}; g=${1#*:}; g=${g%%:*}; if [ -n "$SET" ]; then out=${v}_s$s; else out=$v; fi; log=${g}_$out; }
variants() { for r in $(runs); do echo "${r%%:*}"; done | sort -u; }
scores() { grep -o "Run [0-9]*/$EPISODES finished. Score: [-0-9.]*" "$LOGS/$1.log" 2>/dev/null | sed 's/.*Score: //' | paste -sd' '; }
errors() { grep -c "Traceback\|Hit openai.error\|Failed to get" "$LOGS/$1.log" 2>/dev/null || true; }
fallbacks() { grep -c "Falling back to reward" "$LOGS/$1.log" 2>/dev/null || true; }   # episodes whose step scores could not be parsed: all 0
# steps at which upstream's hand-added command was in the valid-action list shown to the agent (0 with sc0n); args: out game
handadded() { cat "$ROOT/$1/$2"/jitrl/qwen3-32b/*/episode_*.txt 2>/dev/null | grep -c "^\[VALID_ACTIONS\].*ask technician about gate" || true; }
build() { "$PY" tools/jitrl_sc0_patch.py "$SRC" "$ROOT/code_$1" "$1"; }
line() {   # one status line of the run in v g s out log
  local sc n; sc=$(scores $log); n=$(echo $sc | wc -w)
  echo "$out $g: $n/$EPISODES | errors $(errors $log) | scorer fallbacks $(fallbacks $log) | hand-added command listed at $(handadded $out $g) steps | mean $(echo $sc | awk '{t=0; for(i=1;i<=NF;i++) t+=$i; if (NF) printf "%.2f", t/NF; else printf "-"}') | $sc"
}

case "$PHASE" in
check)
  bad=0; ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  [ -x "$PY" ] && "$PY" -c "import jericho, openai, tiktoken, faiss, spacy" 2>/dev/null && ok "venv $PY" || no "venv $PY"
  for g in $(for r in $(runs); do split $r; echo $g; done | sort -u); do [ -f /workspace/jericho_roms/$g.z5 ] && ok "rom $g" || no "rom $g missing"; done
  curl -sf localhost:8000/v1/models | grep -q '"qwen3-32b"' && ok ":8000 qwen3-32b" || no ":8000 qwen3-32b down"
  curl -sf localhost:8002/v1/models | grep -q '"qwen3-embedding-8b"' && ok ":8002 qwen3-embedding-8b" || no ":8002 embedding server down"
  ctx=$(curl -sf localhost:8000/v1/models | "$PY" -c "import json,sys; print(json.load(sys.stdin)['data'][0].get('max_model_len'))" 2>/dev/null)
  [ "$ctx" = 16384 ] && ok ":8000 max_model_len 16384" || no ":8000 max_model_len is '$ctx', must be 16384 (as in every other JitRL run)"
  d=$(curl -sf localhost:8002/v1/embeddings -H 'Content-Type: application/json' -d '{"model":"qwen3-embedding-8b","input":"x"}' \
      | "$PY" -c "import json,sys; print(len(json.load(sys.stdin)['data'][0]['embedding']))" 2>/dev/null)
  [ "$d" = 4096 ] && ok "embedding dim 4096" || no "embedding dim is '$d', must be 4096"
  for v in $(if [ -n "$SET" ]; then variants; else echo sc0 strip; fi); do
    build $v > /dev/null && ok "patched copy $v" || no "patch $v (run: $PY tools/jitrl_sc0_patch.py $SRC $ROOT/code_$v $v)"; done
  for r in $(runs); do split $r; [ -e "$ROOT/$out/$g" ] && say "note: $ROOT/$out/$g exists; run will not start that game again"; done
  pgrep -f "main[.]py --game_name" > /dev/null && say "note: a JitRL run is already going"
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"; exit $bad ;;
smoke)
  split "$(runs | tr ' ' '\n' | head -1)"   # the first run of the set (GUIDE_JSC0.md: sc0, library)
  rm -rf "$ROOT/smoke"; build $v || exit 1
  say "smoke: $v, $g, 2 episodes x 8 steps"
  (cd "$ROOT/code_$v" && "$PY" main.py --game_name $g --output_path ../smoke --eval_runs 2 --env_step_limit 8 "${COMMON[@]}" --seed $s) \
    > "$LOGS/smoke.log" 2>&1; echo "exit $?"
  "$PY" - "$ROOT/smoke/$g/jitrl/qwen3-32b" "$LOGS/smoke.log" <<'EOF'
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
  pgrep -f "tools/jitrl_sc0g[.]sh $SERVER queue" > /dev/null && { say "already running"; exit 0; }
  STRIP=${STRIP:-0} nohup bash tools/jitrl_sc0g.sh "$SERVER" queue >> "$LOGS/queue.log" 2>&1 &
  say "started (log $LOGS/queue.log)"; sleep 3; tail -n 8 "$LOGS/queue.log" ;;
queue)
  say "start on $SERVER / $(hostname) ($(git rev-parse --short HEAD)): $(runs | paste -sd' '), $EPISODES episodes x 50 steps${SET:+, set $SET}, gamma $GAMMA"
  for v in $(variants); do build $v || exit 1; done
  for r in $(runs); do split $r
    if [ -e "$ROOT/$out/$g" ]; then say "$out $g: $ROOT/$out/$g exists, not started (upstream has no resume; move it away for a fresh run)"; continue; fi
    (cd "$ROOT/code_$v" && "$PY" main.py --game_name "$g" --output_path "../$out" --eval_runs $EPISODES --env_step_limit 50 "${COMMON[@]}" --seed "$s") \
      > "$LOGS/$log.log" 2>&1 &
    say "$out $g started (pid $!, log $LOGS/$log.log)"
  done
  wait
  for r in $(runs); do split $r; say "$out $g: $(scores $log | wc -w)/$EPISODES episodes, errors $(errors $log), scorer fallbacks $(fallbacks $log)"; done
  say "QUEUE DONE" ;;
status)
  for r in $(known); do split $r; [ -f "$LOGS/$log.log" ] || continue; say "$(line)"; done
  pgrep -f "main[.]py --game_name" > /dev/null && say "running" || say "not running" ;;
pack)
  mkdir -p results; T=$PACK
  cp "$LOGS"/*.log "$ROOT"/ 2>/dev/null
  ( cd "$ROOT" && tar -czf "$REPO/$T.tar.gz" --exclude='*.index' --exclude='__pycache__' --exclude='smoke' \
      $(if [ -n "$SET" ]; then ls -d */ | grep -v '^smoke/$'; else ls -d sc0 strip code_sc0 code_strip 2>/dev/null; fi) $(ls *.log 2>/dev/null) )
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "host: $(hostname)"; echo "git: $(git rev-parse HEAD)"
    echo "setting: upstream JitRL, no game score (GUIDE_JSC0.md${SET:+; set $SET, runs = variant_s<seed>, coord/BOARD.md}), $EPISODES episodes x 50 steps, seed $(if [ -n "$SET" ]; then echo "per run"; else echo 0; fi), gamma $GAMMA, top_actions 3"
    for r in $(known); do split $r; [ -f "$LOGS/$log.log" ] || continue; line; done
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
    curl -sf localhost:8000/v1/models | "$PY" -c "import json,sys; d=json.load(sys.stdin)['data'][0]; print('llm', d['id'], 'max_model_len', d.get('max_model_len'))" 2>/dev/null
    "$PY" -c "from importlib.metadata import version as v; print('jericho', v('jericho'), 'faiss', v('faiss-cpu'), 'openai', v('openai'))"
    echo "index files (*.index) are left out of the tarball"
  } > "$T.ENV.txt"
  ls -la "$T".*
  git add "$T.tar.gz" "$T.ENV.txt"
  git commit -m "Upstream JitRL Jericho without the game's score (${SET:+set $SET: $(runs | paste -sd' '); }$(if [ -z "$SET" ]; then echo "sc0; library, zork1, zork3; "; fi)$EPISODES x 50) results: $SERVER" && say "committed; now: git push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
