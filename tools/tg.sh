#!/usr/bin/env bash
# Text-game runs (GUIDE_TG.md): EMA nomask vs wmean nomask on Jericho (10 games) and ScienceWorld (271 tasks),
# task memory as GUIDE_TM.md. Four stages, run in this order by one background queue per server (assign/tg.json):
#   jer_ema_nomask -> sci_ema_nomask -> jer_wmean_nomask -> sci_wmean_nomask
#
#   bash tools/tg.sh <s5090|a3090|r4090> setup    # Java 17, .venv_tg, Jericho ROMs (/workspace/jericho_roms), offline checks
#   bash tools/tg.sh <server> check               # changes nothing
#   bash tools/tg.sh <server> serve               # vLLM (same model arguments as the TM runs)
#   bash tools/tg.sh <server> smoke               # Jericho zork1 + ScienceWorld task 0, 2 trials x 12 steps, EMA nomask
#   bash tools/tg.sh <server> run                 # the queue, in the background (resumable: run it again)
#   bash tools/tg.sh <server> status
#   bash tools/tg.sh <server> pack                # results/tg_{jer,sci}__<server>.tar.gz (+ .ENV.txt), commit
set -uo pipefail
SERVER=${1:?server: s5090 | a3090 | r4090}
PHASE=${2:?phase: setup | check | serve | smoke | run | queue | status | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv_tg/bin/python}
VPY=${VPY:-$REPO/.venv/bin/python}   # tools/check_llm.py (serve phase)
export JERICHO_ROMS=${JERICHO_ROMS:-/workspace/jericho_roms}
ROM_SRC=${ROM_SRC:-/workspace/jitrl/Jericho/jericho-games}
ROM_URL=https://raw.githubusercontent.com/BYU-PCCL/z-machine-games/master/jericho-game-suite
ASSIGN=assign/tg.json
OUT=experiments/textgame_skill_sd/runs/tg
COMMON=(--mode proposed --no_state_retrieval --k 5 --seed_llm)
LOGS=logs/tg; mkdir -p "$LOGS"
case "$SERVER" in
  s5090|r4090|c3090) PORTS=8000 ;;
  a3090|b3090) PORTS=8000,8002 ;;
  *) echo "unknown server $SERVER (text-game runs: s5090, a3090, b3090, c3090, r4090)" >&2; exit 2 ;;
esac
export TG_SERVER=$SERVER
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }

roms_ok() {  # every ROM of the plan present with its sha256
  python3 - "$JERICHO_ROMS" <<'EOF'
import hashlib, json, sys
from pathlib import Path
bad = [t['rom'] for t in json.load(open('experiments/textgame_skill_sd/data/jericho_10.json'))['tasks']
       if not (Path(sys.argv[1]) / t['rom']).exists()
       or hashlib.sha256((Path(sys.argv[1]) / t['rom']).read_bytes()).hexdigest() != t['sha256']]
print('missing or different:', ' '.join(bad)) if bad else None
sys.exit(1 if bad else 0)
EOF
}

stage() {  # $1 = jer_<arm> | sci_<arm>
  local stage=$1 bench arm
  case ${stage%%_*} in jer) bench=jericho ;; sci) bench=sciworld ;; esac
  arm=${stage#*_}
  if "$PY" tools/tg_status.py --server "$SERVER" --done "$stage"; then say "$stage already complete"; return 0; fi
  say "$stage: $bench streams of $ASSIGN, arm $arm, log $LOGS/${stage}.log"
  "$PY" experiments/textgame_skill_sd/launch_text.py --server "$SERVER" --bench "$bench" --arm "$arm" \
    --assign "$ASSIGN" >> "$LOGS/${stage}.log" 2>&1
  "$PY" tools/tg_status.py --server "$SERVER" --done "$stage" && say "$stage complete" \
    || { say "$stage INCOMPLETE (see $LOGS/${stage}.log); queue stops"; return 1; }
}

case "$PHASE" in
setup)
  java -version > /dev/null 2>&1 || { apt-get update -q && DEBIAN_FRONTEND=noninteractive apt-get install -y -q openjdk-17-jre-headless; } || exit 1
  [ -x "$PY" ] || uv venv "$REPO/.venv_tg" --python 3.11.9 || exit 1
  uv pip install --python "$PY" -r env/requirements_textgames.txt || exit 1
  mkdir -p "$JERICHO_ROMS"
  if ! roms_ok > /dev/null 2>&1; then
    for g in $(python3 -c "import json; print(' '.join(t['rom'] for t in json.load(open('experiments/textgame_skill_sd/data/jericho_10.json'))['tasks']))"); do
      if [ -f "$ROM_SRC/$g" ]; then cp "$ROM_SRC/$g" "$JERICHO_ROMS/"; else curl -sfL --retry 3 -o "$JERICHO_ROMS/$g" "$ROM_URL/$g" || echo "download failed: $g"; fi
    done
  fi
  roms_ok && say "Jericho ROMs ok ($JERICHO_ROMS)" || exit 1
  "$PY" -c "from importlib.metadata import version as v; print('jericho', v('jericho'), 'scienceworld', v('scienceworld'), 'openai', v('openai'))"
  "$PY" experiments/textgame_skill_sd/test_text.py 2>&1 | grep -v -i warn ;;
check)
  bad=0
  ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  python3 tools/make_tg_assignment.py --check && ok "assignment $ASSIGN" || no "$ASSIGN differs from tools/make_tg_assignment.py"
  say "this server: $(python3 -c "import json; d=json.load(open('$ASSIGN'))['servers']['$SERVER']; print('Jericho games', [s['tasks'][0] for s in d['jericho']['streams']], '| ScienceWorld', d['sciworld']['n_tasks'], 'tasks in', len(d['sciworld']['streams']), 'streams')")"
  java -version > /dev/null 2>&1 && ok "java $(java -version 2>&1 | head -1 | cut -d'"' -f2)" || no "java missing (bash tools/tg.sh $SERVER setup)"
  [ -x "$PY" ] && "$PY" -c "import jericho, scienceworld, spacy; spacy.load('en_core_web_sm')" 2>/dev/null && ok "venv $PY" || no "venv $PY missing (setup)"
  roms_ok && ok "Jericho ROMs ($JERICHO_ROMS)" || no "Jericho ROMs (setup)"
  "$PY" experiments/textgame_skill_sd/test_text.py > "$LOGS/check_tests.log" 2>&1 && ok "offline checks (rules, adapters)" \
    || no "offline checks failed ($LOGS/check_tests.log)"
  for p in ${PORTS//,/ }; do curl -sf "localhost:$p/v1/models" > /dev/null && ok "vLLM :$p up" || say "warn vLLM :$p down (serve phase)"; done
  pgrep -af "tools/[t]m[.]sh|launch_skill[.]py|run_skill_web[.]py|launch_alf[.]py|alfworld_skill_sd/run_skill[.]py|launch_text[.]py|run_text[.]py" \
    && no "other experiment processes (above)" || ok "no other experiment processes"
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo
  free -g | awk '/Mem:/{print "RAM available " $7 " GB"}'
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"
  exit $bad ;;
serve)
  if [ "$PORTS" = 8000 ]; then bash tools/start_vllm_5090.sh; else bash tools/start_vllm.sh; fi || exit 1
  "$VPY" tools/check_llm.py --ports "$PORTS" --long ;;
smoke)
  rm -rf experiments/textgame_skill_sd/runs/smoke_tg
  for spec in "jericho 7" "sciworld 0"; do set -- $spec
    say "smoke: $1 task $2 x 2 trials x 12 steps, EMA nomask (:8000)"
    "$PY" experiments/textgame_skill_sd/run_text.py --bench "$1" --task_ids "$2" --trials 2 --max_steps 12 --port 8000 \
      --out experiments/textgame_skill_sd/runs/smoke_tg "${COMMON[@]}" --accum ema --no_mask > "$LOGS/smoke_$1.log" 2>&1
    grep -h COMMITTED "$LOGS/smoke_$1.log"
  done
  "$PY" - "$SERVER" <<'EOF'
import glob, json, sys
ok = True
for bench in ('jericho', 'sciworld'):
    files = sorted(glob.glob(f'experiments/textgame_skill_sd/runs/smoke_tg/{bench}/proposed_label_ema_b1_l0.5_W2_nomask_nostate_K5_seed/*/results/*.json'))
    good = len(files) == 2
    for f in files:
        j = json.load(open(f)); c = j['counters']
        ema = [abs(R - 0.5 * r) < 1e-9 for s in j['steps'] if list(s['r']) == ['1'] for R, r in zip(s['R'], s['r']['1'])]
        print(f"{bench} trial {j['repeat']} steps={len(j['steps'])} score={j['score']}/{j['max_score']} accum={j['accum']} "
              f"use_mask={j['use_mask']} k={j['k']} teacher_calls={c['n_teacher_calls']} f_k={len(j['skills'])} "
              f"R=0.5r1 on {sum(ema)}/{len(ema)} values masked={sum(len(s['masked_trials']) for s in j['steps'])} (switched_off logged={sum(len(s['switched_off']) for s in j['steps'])}) "
              f"server={j['server']}")
        good &= (j['server'] == sys.argv[1] and j['accum'] == 'ema' and j['use_mask'] is False
                 and all(not s['masked_trials'] for s in j['steps']) and all(ema)
                 and (j['repeat'] == 1 or (c['n_teacher_calls'] > 0 and len(ema) > 0)))
    ok &= good
print('SMOKE PASSED' if ok else 'SMOKE FAILED')
EOF
  ;;
run)
  if pgrep -f "tools/tg[.]sh $SERVER queue" > /dev/null; then say "queue already running"; exit 0; fi
  nohup bash tools/tg.sh "$SERVER" queue >> "$LOGS/queue.log" 2>&1 &
  say "queue started (log $LOGS/queue.log)"; sleep 5; tail -n 3 "$LOGS/queue.log" ;;
queue)
  say "queue start on $SERVER ($(git rev-parse --short HEAD))"
  for st in $("$PY" tools/tg_status.py --print_stages); do stage "$st" || exit 1; done
  say "QUEUE DONE $SERVER" ;;
status)
  "$PY" tools/tg_status.py --server "$SERVER"
  grep -h "gave up\|INCOMPLETE" "$LOGS"/*.log 2>/dev/null | tail -3 ;;
pack)
  "$PY" tools/tg_status.py --server "$SERVER" | tail -n 2
  mkdir -p results
  for b in jericho sciworld; do
    tar -czf "results/tg_${b:0:3}__${SERVER}.tar.gz" -C "$OUT" "$SERVER/$b"
  done
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "host: $(hostname)"; echo "git: $(git rev-parse HEAD)"
    "$PY" tools/tg_status.py --server "$SERVER" | tail -n 1
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
    grep -m1 -h "Initializing a V1 LLM engine" logs/vllm_8000.log 2>/dev/null | grep -o "(v[0-9.]*)\|dtype=[a-z0-9.]*" | tr '\n' ' '; echo
    "$PY" -c "from importlib.metadata import version as v; print('jericho', v('jericho'), 'scienceworld', v('scienceworld'))"
    java -version 2>&1 | head -1
  } > "results/tg__${SERVER}.ENV.txt"
  ls -la results/tg_*__"${SERVER}".* results/tg__"${SERVER}".ENV.txt
  git add "results/tg_jer__${SERVER}.tar.gz" "results/tg_sci__${SERVER}.tar.gz" "results/tg__${SERVER}.ENV.txt"
  git commit -m "Text-game (Jericho, ScienceWorld) EMA/wmean nomask results: $SERVER" && say "committed; now: git pull --rebase && git push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
