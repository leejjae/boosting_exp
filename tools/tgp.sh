#!/usr/bin/env bash
# Text-game pilot (GUIDE_TGP.md): wmean_nomask with (1) skeleton actions injected into the proposals, (2) a procedure
# sentence for each teacher, or both, on this server's ScienceWorld tasks of assign/tg.json. Trial 1 of every arm is
# the copied trial 1 of the TG wmean_nomask run, so the arms differ in trials 2-5 only. The arms run at the same time.
#
#   bash tools/tgp.sh <server> check                 # changes nothing
#   bash tools/tgp.sh <server> run [arm,arm,...]     # copy trial 1, start the arms in the background (resumable)
#   bash tools/tgp.sh <server> status
#   bash tools/tgp.sh <server> compare [arm,...]     # table vs wmean_nomask (two decimals)
# default arms: wmean_inj2,wmean_proc,wmean_proc_inj2 (the K' = 7 control: wmean_ka7; the same on ema_nomask: ema_*)
# third batch: (a) rule-written no_effect, alone and with (1): ema_rne,wmean_rne,ema_inj2_rne,wmean_inj2_rne
set -uo pipefail
SERVER=${1:?server}
PHASE=${2:?phase: check | run | status | compare}
ARMS_CSV=${3:-wmean_inj2,wmean_proc,wmean_proc_inj2}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv_tg/bin/python}
BENCH=sciworld
OUT=experiments/textgame_skill_sd/runs/tgp
LOGS=logs/tgp; mkdir -p "$LOGS"
export TG_SERVER=$SERVER
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }

count() {  # $1 = arm -> "<trials>/<5 x tasks>"
  "$PY" - "$SERVER" "$1" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, 'experiments/textgame_skill_sd')
from launch_text import tag_of
server, arm = sys.argv[1:]
plan = {t['index']: t['task_name'] for t in json.loads(Path('experiments/textgame_skill_sd/data/sciworld_test271.json').read_text())['tasks']}
tasks = [t for s in json.loads(Path('assign/tg.json').read_text())['servers'][server]['sciworld']['streams'] for t in s['tasks']]
d = Path('experiments/textgame_skill_sd/runs/tgp') / server / 'sciworld' / tag_of(sys.executable, 'sciworld', arm)
n = sum((d / plan[t] / 'results' / f'task_{t:04d}_run_{k:02d}.json').exists() for t in tasks for k in range(1, 6))
print(f'{n}/{5 * len(tasks)}')
EOF
}

case "$PHASE" in
check)
  bad=0
  ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  "$PY" experiments/textgame_skill_sd/test_text.py > "$LOGS/check_tests.log" 2>&1 && ok "offline tests (test_text.py)" \
    || no "offline tests: see $LOGS/check_tests.log"
  curl -sf localhost:8000/v1/models > /dev/null && ok "vLLM :8000 up" || no "vLLM :8000 down"
  pgrep -f "launch_(tgb|text)[.]py" > /dev/null && say "note: text-game launchers are running: $(pgrep -af 'launch_(tgb|text)[.]py' | wc -l)"
  [ $bad = 0 ] && say "CHECK PASSED" || { say "CHECK FAILED"; exit 1; } ;;
run)
  "$PY" tools/tgp_seed.py --server "$SERVER" --bench "$BENCH" --arms "$ARMS_CSV" || exit 1
  for arm in ${ARMS_CSV//,/ }; do
    if pgrep -f "launch_text[.]py --server $SERVER --bench $BENCH --arm $arm " > /dev/null; then
      say "$arm already running"; continue; fi
    nohup "$PY" experiments/textgame_skill_sd/launch_text.py --server "$SERVER" --bench "$BENCH" --arm "$arm" \
      --assign assign/tg.json --out "$OUT" >> "$LOGS/sci_${arm}.log" 2>&1 &
    say "$arm started (pid $!), log $LOGS/sci_${arm}.log"
  done ;;
status)
  for arm in ${ARMS_CSV//,/ }; do
    run=$(pgrep -f "launch_text[.]py --server $SERVER --bench $BENCH --arm $arm " > /dev/null && echo running || echo stopped)
    say "$arm $(count "$arm") trials ($run)"
  done
  grep -hE "gave up|INCOMPLETE" "$LOGS"/sci_*.log 2>/dev/null | tail -5 ;;
compare)
  "$PY" tools/tgp_compare.py --server "$SERVER" --bench "$BENCH" --arms "$ARMS_CSV" ;;
*) echo "phase: check | run | status | compare" >&2; exit 2 ;;
esac
