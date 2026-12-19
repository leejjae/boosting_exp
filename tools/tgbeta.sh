#!/usr/bin/env bash
# beta = 1.5 follow-up of the text-game runs (GUIDE_TG.md): EMA nomask on ScienceWorld only (271 tasks x 5 trials),
# a3090 lambda = 0.5, r4090 lambda = 1.0 (assign/tgbeta.json, tools/make_tgbeta_assignment.py). Same environment,
# vLLM and launcher (experiments/textgame_skill_sd/launch_text.py) as tools/tg.sh; results in runs/tgbeta/<server>.
#
#   bash tools/tgbeta.sh <a3090|r4090> check     # changes nothing
#   bash tools/tgbeta.sh <server> smoke          # ScienceWorld task 0, 2 trials x 8 steps, this server's arm (:8000)
#   bash tools/tgbeta.sh <server> run            # in the background (resumable: run it again)
#   bash tools/tgbeta.sh <server> status
#   bash tools/tgbeta.sh <server> pack           # results/tgbeta_sci__<server>.tar.gz (+ .ENV.txt), commit
set -uo pipefail
SERVER=${1:?server: a3090 | r4090}
PHASE=${2:?phase: check | smoke | run | queue | status | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv_tg/bin/python}
ASSIGN=assign/tgbeta.json
OUT=experiments/textgame_skill_sd/runs/tgbeta
COMMON=(--mode proposed --no_state_retrieval --k 5 --seed_llm)
LOGS=logs/tgbeta; mkdir -p "$LOGS"
case "$SERVER" in
  r4090) PORTS=8000 ;;
  a3090) PORTS=8000,8002 ;;
  *) echo "unknown server $SERVER (beta follow-up: a3090, r4090)" >&2; exit 2 ;;
esac
export TG_SERVER=$SERVER
ARM=$(python3 -c "import json; print(json.load(open('$ASSIGN'))['servers']['$SERVER']['arm'])") || exit 1
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }

arm_args() {  # the launcher's arguments for $ARM
  "$PY" -c "import sys; sys.path.insert(0, 'experiments/textgame_skill_sd'); from launch_text import ARMS; print(' '.join(ARMS['$ARM']))"
}

count() {  # "<done> <total>" for this server's assignment
  "$PY" - "$SERVER" "$ASSIGN" "$OUT" <<'EOF'
import json, subprocess, sys
from pathlib import Path
srv, assign, out = sys.argv[1:4]
a = json.load(open(assign))['servers'][srv]
sys.path.insert(0, 'experiments/textgame_skill_sd')
from launch_text import ARMS, COMMON
tag = subprocess.run([sys.executable, 'experiments/textgame_skill_sd/run_text.py', '--bench', 'sciworld', '--task_ids',
                      '0', *COMMON, *ARMS[a['arm']], '--print_tag'], capture_output=True, text=True,
                     check=True).stdout.strip().splitlines()[-1]
plan = json.load(open('experiments/textgame_skill_sd/data/sciworld_test271.json'))
group = {t['index']: t['task_name'] for t in plan['tasks']}
trials = plan['eval_repeats']
d = Path(out) / srv / 'sciworld' / tag
tasks = [t for s in a['sciworld']['streams'] for t in s['tasks']]
n = sum((d / group[t] / 'results' / f'task_{t:04d}_run_{k:02d}.json').exists() for t in tasks for k in range(1, trials + 1))
print(n, len(tasks) * trials, tag)
EOF
}

case "$PHASE" in
check)
  bad=0
  ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  python3 tools/make_tgbeta_assignment.py --check && ok "assignment $ASSIGN" || no "$ASSIGN differs from tools/make_tgbeta_assignment.py"
  say "this server: arm $ARM ($(arm_args)), ScienceWorld $(python3 -c "import json; d=json.load(open('$ASSIGN'))['servers']['$SERVER']['sciworld']; print(d['n_tasks'], 'tasks in', len(d['streams']), 'streams')")"
  java -version > /dev/null 2>&1 && ok "java" || no "java missing (bash tools/tg.sh $SERVER setup)"
  [ -x "$PY" ] && "$PY" -c "import scienceworld, spacy; spacy.load('en_core_web_sm')" 2>/dev/null && ok "venv $PY" || no "venv $PY missing (tg.sh setup)"
  for p in ${PORTS//,/ }; do curl -sf "localhost:$p/v1/models" > /dev/null && ok "vLLM :$p up" || no "vLLM :$p down (bash tools/tg.sh $SERVER serve)"; done
  pgrep -af "tools/[t]m[.]sh|launch_skill[.]py|run_skill_web[.]py|launch_alf[.]py|alfworld_skill_sd/run_skill[.]py|launch_text[.]py|run_text[.]py|launch_tgb[.]py|run_baseline_text[.]py" \
    && no "other experiment processes (above)" || ok "no other experiment processes"
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"
  exit $bad ;;
smoke)
  rm -rf experiments/textgame_skill_sd/runs/smoke_tgbeta
  say "smoke: sciworld task 0 x 2 trials x 8 steps, $ARM (:8000)"
  # shellcheck disable=SC2046
  "$PY" experiments/textgame_skill_sd/run_text.py --bench sciworld --task_ids 0 --trials 2 --max_steps 8 --port 8000 \
    --out experiments/textgame_skill_sd/runs/smoke_tgbeta "${COMMON[@]}" $(arm_args) > "$LOGS/smoke.log" 2>&1
  grep -h COMMITTED "$LOGS/smoke.log"
  "$PY" - "$SERVER" "$ARM" <<'EOF'
import glob, json, sys
srv, arm = sys.argv[1:3]
beta, lam = 1.5, (0.5 if 'l0.5' in arm else 1.0)
files = sorted(glob.glob('experiments/textgame_skill_sd/runs/smoke_tgbeta/sciworld/*/*/results/*.json'))
ok = len(files) == 2
for f in files:
    j = json.load(open(f))
    ema = [abs(R - lam * r) < 1e-9 for s in j['steps'] if list(s['r']) == ['1'] for R, r in zip(s['R'], s['r']['1'])]
    print(f"trial {j['repeat']} steps={len(j['steps'])} accum={j['accum']} beta={j.get('beta')} lam={j.get('lam')} "
          f"use_mask={j['use_mask']} teacher_calls={j['counters']['n_teacher_calls']} R=lam*r1 on {sum(ema)}/{len(ema)} server={j['server']}")
    ok &= (j['server'] == srv and j['accum'] == 'ema' and j['use_mask'] is False and j.get('beta') == beta
           and j.get('lam') == lam and all(ema) and (j['repeat'] == 1 or len(ema) > 0))
print('SMOKE PASSED' if ok else 'SMOKE FAILED')
EOF
  ;;
run)
  if pgrep -f "tools/tgbeta[.]sh $SERVER queue" > /dev/null; then say "already running"; exit 0; fi
  nohup bash tools/tgbeta.sh "$SERVER" queue >> "$LOGS/queue.log" 2>&1 &
  say "started (log $LOGS/queue.log)"; sleep 5; tail -n 3 "$LOGS/queue.log" ;;
queue)
  say "start on $SERVER ($(git rev-parse --short HEAD)), arm $ARM, log $LOGS/sci_${ARM}.log"
  "$PY" experiments/textgame_skill_sd/launch_text.py --server "$SERVER" --bench sciworld --arm "$ARM" \
    --assign "$ASSIGN" --out "$OUT" >> "$LOGS/sci_${ARM}.log" 2>&1
  read -r n total _ < <(count)
  [ "$n" = "$total" ] && say "COMPLETE $SERVER ($n/$total)" || { say "INCOMPLETE $SERVER ($n/$total), see $LOGS/sci_${ARM}.log"; exit 1; } ;;
status)
  read -r n total tag < <(count)
  state=waiting; pgrep -f "tools/tgbeta[.]sh $SERVER queue" > /dev/null && state=running; [ "$n" = "$total" ] && state=done
  say "beta follow-up on $SERVER: sci_$ARM $n/$total $state ($tag)"
  grep -h "gave up\|INCOMPLETE\|restart" "$LOGS"/*.log 2>/dev/null | tail -3 ;;
pack)
  read -r n total tag < <(count)
  [ "$n" = "$total" ] || { say "not complete ($n/$total)"; exit 1; }
  mkdir -p results
  tar -czf "results/tgbeta_sci__${SERVER}.tar.gz" -C "$OUT" "$SERVER/sciworld"
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "host: $(hostname)"; echo "git: $(git rev-parse HEAD)"
    echo "arm: $ARM ($tag) $n/$total"
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
    grep -m1 -h "Initializing a V1 LLM engine" logs/vllm_8000.log 2>/dev/null | grep -o "(v[0-9.]*)\|dtype=[a-z0-9.]*" | tr '\n' ' '; echo
    "$PY" -c "from importlib.metadata import version as v; print('scienceworld', v('scienceworld'))"
  } > "results/tgbeta__${SERVER}.ENV.txt"
  ls -la "results/tgbeta_sci__${SERVER}.tar.gz" "results/tgbeta__${SERVER}.ENV.txt"
  git add "results/tgbeta_sci__${SERVER}.tar.gz" "results/tgbeta__${SERVER}.ENV.txt"
  git commit -m "Text-game ScienceWorld EMA nomask beta=1.5 ($ARM) results: $SERVER" && say "committed; now: git pull --rebase && git push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
