#!/usr/bin/env bash
# 50-episode Jericho learning curves (as JitRL's Figure 3): Library, Zork1, Zork3, 50 trials each, one game per stream,
# arm and trials from assign/tgep50.json (r4090: ema_b1.5_l0.5_nomask). Same environment, vLLM and launcher
# (experiments/textgame_skill_sd/launch_text.py --trials) as tools/tg.sh; results in runs/tgep50/<server>.
#
# An optional 3rd argument runs another arm of launch_text.ARMS on the same games and trials
# (e.g. ema_b1.5_l0.5_nomask_score); without it, the assignment's arm.
#   bash tools/tgep50.sh r4090 check     # changes nothing
#   bash tools/tgep50.sh r4090 smoke     # Zork3, 2 trials x 8 steps (:8000)
#   bash tools/tgep50.sh r4090 run       # in the background (resumable: run it again)
#   bash tools/tgep50.sh r4090 status
#   bash tools/tgep50.sh r4090 pack      # results/tgep50_jer__<server>.tar.gz (+ .ENV.txt), commit
set -uo pipefail
SERVER=${1:?server: r4090}
PHASE=${2:?phase: check | smoke | run | queue | status | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv_tg/bin/python}
ASSIGN=assign/tgep50.json
OUT=experiments/textgame_skill_sd/runs/tgep50
COMMON=(--mode proposed --no_state_retrieval --k 5 --seed_llm)
LOGS=logs/tgep50; mkdir -p "$LOGS"
export TG_SERVER=$SERVER
read -r ARM TRIALS < <(python3 -c "import json; d=json.load(open('$ASSIGN'))['servers']['$SERVER']; print(d['arm'], d['trials'])") || exit 1
ARG3=${3:-}; ARM=${ARG3:-$ARM}
QPAT="tools/tgep50[.]sh $SERVER queue${ARG3:+ $ARG3}\$"
SUF=${ARG3:+_$ARG3}   # result file names: the assignment's arm keeps the plain names
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }

arm_args() {
  "$PY" -c "import sys; sys.path.insert(0, 'experiments/textgame_skill_sd'); from launch_text import ARMS; print(' '.join(ARMS['$ARM']))"
}

count() {  # "<done> <total> <tag>" and one line per game
  "$PY" - "$SERVER" "$ASSIGN" "$OUT" "$ARM" <<'EOF'
import json, subprocess, sys
from pathlib import Path
srv, assign, out, arm = sys.argv[1:5]
a = json.load(open(assign))['servers'][srv]
a['arm'] = arm
sys.path.insert(0, 'experiments/textgame_skill_sd')
from launch_text import ARMS, COMMON
tag = subprocess.run([sys.executable, 'experiments/textgame_skill_sd/run_text.py', '--bench', 'jericho', '--task_ids',
                      '0', *COMMON, *ARMS[a['arm']], '--print_tag'], capture_output=True, text=True,
                     check=True).stdout.strip().splitlines()[-1]
plan = json.load(open('experiments/textgame_skill_sd/data/jericho_10.json'))
game = {t['index']: t['game'] for t in plan['tasks']}
d = Path(out) / srv / 'jericho' / tag
tasks = [t for s in a['jericho']['streams'] for t in s['tasks']]
per = {t: sum((d / game[t] / 'results' / f'task_{t:04d}_run_{k:02d}.json').exists() for k in range(1, a['trials'] + 1))
       for t in tasks}
print(sum(per.values()), len(tasks) * a['trials'], tag)
for t, n in per.items():
    print(f'  {game[t]}: {n}/{a["trials"]}')
EOF
}

case "$PHASE" in
check)
  bad=0
  ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  say "this server: arm $ARM ($(arm_args)), Jericho tasks $(python3 -c "import json; d=json.load(open('$ASSIGN'))['servers']['$SERVER']['jericho']; print([g for s in d['streams'] for g in s['games']])") x $TRIALS trials"
  [ -x "$PY" ] && "$PY" -c "import jericho, spacy; spacy.load('en_core_web_sm')" 2>/dev/null && ok "venv $PY" || no "venv $PY missing (tg.sh setup)"
  curl -sf "localhost:8000/v1/models" > /dev/null && ok "vLLM :8000 up" || no "vLLM :8000 down (bash tools/tg.sh $SERVER serve)"
  pgrep -af "tools/[t]m[.]sh|launch_skill[.]py|run_skill_web[.]py|launch_alf[.]py|alfworld_skill_sd/run_skill[.]py|launch_text[.]py|run_text[.]py|launch_tgb[.]py|run_baseline_text[.]py" \
    && no "other experiment processes (above)" || ok "no other experiment processes"
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"
  exit $bad ;;
smoke)
  rm -rf experiments/textgame_skill_sd/runs/smoke_tgep50
  say "smoke: jericho task ${SMOKE_TASK:-8} (8 = zork3) x 2 trials x 8 steps, $ARM (:8000)"
  # shellcheck disable=SC2046
  "$PY" experiments/textgame_skill_sd/run_text.py --bench jericho --task_ids ${SMOKE_TASK:-8} --trials 2 --max_steps 8 --port 8000 \
    --out experiments/textgame_skill_sd/runs/smoke_tgep50 "${COMMON[@]}" $(arm_args) > "$LOGS/smoke.log" 2>&1
  grep -h COMMITTED "$LOGS/smoke.log"
  "$PY" - "$SERVER" "$ARM" <<'EOF'
import glob, json, sys
srv, arm = sys.argv[1:3]
wm = arm.startswith('wmean')  # action_wmean: one teacher -> R = r1 (lam unused)
beta, lam = 1.5, (1.0 if wm or 'l0.5' not in arm else 0.5)
files = sorted(glob.glob('experiments/textgame_skill_sd/runs/smoke_tgep50/jericho/*/*/results/*.json'))
ok = len(files) == 2
for f in files:
    j = json.load(open(f))
    ema = [abs(R - lam * r) < 1e-9 for s in j['steps'] if list(s['r']) == ['1'] for R, r in zip(s['R'], s['r']['1'])]
    print(f"trial {j['repeat']} steps={len(j['steps'])} accum={j['accum']} beta={j.get('beta')} lam={j.get('lam')} "
          f"use_mask={j['use_mask']} score_in_skills={j.get('score_in_skills')} teacher_calls={j['counters']['n_teacher_calls']} R=lam*r1 on {sum(ema)}/{len(ema)} server={j['server']}")
    ok &= (j.get('score_in_skills', False) == arm.endswith('_score'))
    ok &= (j['server'] == srv and j['accum'] == ('action_wmean' if wm else 'ema') and j['use_mask'] is False
           and j.get('beta') == beta and (wm or j.get('lam') == lam) and all(ema) and (j['repeat'] == 1 or len(ema) > 0))
print('SMOKE PASSED' if ok else 'SMOKE FAILED')
EOF
  ;;
run)
  if pgrep -f "$QPAT" > /dev/null; then say "already running"; exit 0; fi
  nohup bash tools/tgep50.sh "$SERVER" queue $ARG3 >> "$LOGS/queue$SUF.log" 2>&1 &
  say "started (log $LOGS/queue$SUF.log)"; sleep 5; tail -n 3 "$LOGS/queue$SUF.log" ;;
queue)
  say "start on $SERVER ($(git rev-parse --short HEAD)), arm $ARM, $TRIALS trials, log $LOGS/jer_${ARM}.log"
  "$PY" experiments/textgame_skill_sd/launch_text.py --server "$SERVER" --bench jericho --arm "$ARM" \
    --assign "$ASSIGN" --out "$OUT" --trials "$TRIALS" >> "$LOGS/jer_${ARM}.log" 2>&1
  read -r n total _ < <(count | head -1)
  [ "$n" = "$total" ] && say "COMPLETE $SERVER ($n/$total)" || { say "INCOMPLETE $SERVER ($n/$total), see $LOGS/jer_${ARM}.log"; exit 1; } ;;
status)
  out=$(count); read -r n total tag <<< "$(head -1 <<< "$out")"
  state=waiting; pgrep -f "$QPAT" > /dev/null && state=running; [ "$n" = "$total" ] && state=done
  say "50-episode Jericho on $SERVER: jer_$ARM $n/$total $state ($tag)"
  tail -n +2 <<< "$out"
  grep -h "gave up\|INCOMPLETE\|restart" "$LOGS"/*.log 2>/dev/null | tail -3 ;;
pack)
  read -r n total tag < <(count | head -1)
  [ "$n" = "$total" ] || { say "not complete ($n/$total)"; exit 1; }
  mkdir -p results
  tar -czf "results/tgep50_jer${SUF}__${SERVER}.tar.gz" -C "$OUT" "$SERVER/jericho/$tag"
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "host: $(hostname)"; echo "git: $(git rev-parse HEAD)"
    echo "arm: $ARM ($tag) $n/$total, $TRIALS trials per game"
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
    grep -m1 -h "Initializing a V1 LLM engine" logs/vllm_8000.log 2>/dev/null | grep -o "(v[0-9.]*)\|dtype=[a-z0-9.]*" | tr '\n' ' '; echo
    "$PY" -c "from importlib.metadata import version as v; print('jericho', v('jericho'))"
  } > "results/tgep50${SUF}__${SERVER}.ENV.txt"
  ls -la "results/tgep50_jer${SUF}__${SERVER}.tar.gz" "results/tgep50${SUF}__${SERVER}.ENV.txt"
  git add "results/tgep50_jer${SUF}__${SERVER}.tar.gz" "results/tgep50${SUF}__${SERVER}.ENV.txt"
  git commit -m "Text-game Jericho 50 episodes (Library, Zork1, Zork3), EMA nomask beta=1.5 ($ARM) results: $SERVER" && say "committed; now: git pull --rebase && git push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
