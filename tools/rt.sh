#!/usr/bin/env bash
# GUIDE_RT.md (specification_inject_logratio.md, stage 2): ScienceWorld, 120 tasks in two parts, trials 2-5.
# One queue per server: for each part, the four arms of the specification at once, then wmean_inj2 (the arm to beat).
#   bash tools/rt.sh <a3090|r4090> check | smoke | run [parts, default 1] | stop | status [parts] | pack [parts] | compare
set -uo pipefail
main() {
SERVER=${1:?server: a3090 | r4090}; PHASE=${2:?phase: check | smoke | run | stop | status | pack | compare}; PARTS=${3:-1}
case "$SERVER" in a3090) PORTS="8000 8002" ;; r4090) PORTS=8000 ;; *) echo "unknown server $SERVER" >&2; exit 2 ;; esac
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv_tg/bin/python}; export TG_SERVER=$SERVER JERICHO_ROMS=${JERICHO_ROMS:-/workspace/jericho_roms}
RUNS=experiments/textgame_skill_sd/runs/rt; SMOKE=experiments/textgame_skill_sd/runs/smoke_rt; LOGS=logs/rt; mkdir -p "$LOGS"
FOUR=rt_full,rt_noadd,rt_noreward,rt_st
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
arms() {  # $1 = part, $2 = arms: at the same time, until all have ended
  local a
  for a in ${2//,/ }; do
    "$PY" experiments/textgame_skill_sd/launch_text.py --server "$SERVER" --bench sciworld --arm "$a" --assign "assign/rt_$1.json" --out "$RUNS" \
      >> "$LOGS/p$1_$a.log" 2>&1 &
  done; wait; say "part $1 $2 ended"
}
case "$PHASE" in
check)
  bad=0; ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  for t in experiments/textgame_skill_sd/test_text.py experiments/textgame_skill_sd/test_rt.py experiments/textgame_skill_sd/test_baselines_text.py \
           experiments/test_env_reward.py; do
    { "$PY" $t > "$LOGS/check_$(basename $t .py).log" 2>&1; echo $? > "$LOGS/check_$(basename $t .py).rc"; } &
  done; wait
  for t in test_text test_rt test_baselines_text test_env_reward; do
    [ "$(cat "$LOGS/check_$t.rc")" = 0 ] && ok "$t" || no "$t: see $LOGS/check_$t.log"; done
  for p in $PORTS; do curl -sf -m 10 "localhost:$p/v1/models" | grep -q '"qwen3-32b"' && ok "vLLM :$p" || no "vLLM :$p down"; done
  pgrep -f "launch_[t]ext[.]py|launch_[t]gb[.]py" > /dev/null && no "other text-game launchers are running"
  [ $bad = 0 ] && say "CHECK PASSED" || { say "CHECK FAILED"; exit 1; } ;;
smoke)  # one task, trials 2 and 3, the four arms; not a result
  rm -rf "$SMOKE"; "$PY" tools/rt.py seed --server "$SERVER" --arms $FOUR --out "$SMOKE" > /dev/null || exit 1
  t=$(python3 -c "import json; print(json.load(open('assign/rt_1.json'))['servers']['$SERVER']['sciworld']['streams'][0]['tasks'][0])")  # its trial 1 is long: there are records
  for a in ${FOUR//,/ }; do
    # shellcheck disable=SC2046
    "$PY" experiments/textgame_skill_sd/run_text.py --bench sciworld --task_ids "$t" --trials 3 --max_steps 8 --port 8000 --out "$SMOKE" \
      $("$PY" -c "import sys; sys.path.insert(0, 'experiments/textgame_skill_sd'); from launch_text import *; print(*COMMON, *ARMS['$a'])") \
      > "$LOGS/smoke_$a.log" 2>&1 &
  done; wait
  find "$SMOKE" -name 'task_*' ! -name "task_$(printf %04d "$t")_*" -delete
  "$PY" tools/rt.py smoke --server "$SERVER" --out "$SMOKE" ;;
run)
  if pgrep -f "tools/rt[.]sh $SERVER queue" > /dev/null; then say "already running"; exit 0; fi
  nohup bash tools/rt.sh "$SERVER" queue "$PARTS" >> "$LOGS/queue.log" 2>&1 &
  sleep 5; tail -n 3 "$LOGS/queue.log" ;;
queue)
  say "start on $SERVER, parts $PARTS ($(git rev-parse --short HEAD))"
  "$PY" tools/rt.py seed --server "$SERVER" --parts "$PARTS" || { say "trial 1 copy FAILED"; exit 1; }
  for k in ${PARTS//,/ }; do arms "$k" $FOUR; arms "$k" wmean_inj2; done
  say "queue ended: $("$PY" tools/rt.py status --server "$SERVER" --parts "$PARTS" | tail -n 1)" ;;
stop)  # this experiment's own processes only; finished trials stay, the trial in play is played again
  pkill -f "tools/rt[.]sh $SERVER queue"; pkill -f "launch_[t]ext[.]py .*--assign assign/rt_[12][.]json"
  sleep 1; pkill -f "run_[t]ext[.]py .*--out $REPO/$RUNS/$SERVER( |\$)"; sleep 3; say "stopped by hand" | tee -a "$LOGS/queue.log" ;;
status)
  "$PY" tools/rt.py status --server "$SERVER" --parts "$PARTS"
  pgrep -f "tools/rt[.]sh $SERVER queue" > /dev/null && say "running" || say "not running"
  grep -hE "gave up|INCOMPLETE|restart |killing" "$LOGS"/p[12]_*.log 2> /dev/null | tail -5; tail -n 1 "$LOGS/queue.log" 2> /dev/null ;;
pack)
  "$PY" tools/rt.py seed --server "$SERVER" --parts "$PARTS" --check || { say "trial 1 changed or missing, not packed"; exit 1; }
  [ "$("$PY" tools/rt.py status --server "$SERVER" --parts "$PARTS" | tail -n 1)" = DONE ] || { say "INCOMPLETE, not packed"; exit 1; }
  name=rt_sci__$SERVER; tar -czf "results/$name.tar.gz" -C "$RUNS" "$SERVER/sciworld"
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER, parts $PARTS"; echo "git: $(git rev-parse HEAD)"
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c; } > "results/$name.ENV.txt"
  say "packed results/$name.tar.gz (not committed)" ;;
compare) "$PY" tools/rt.py compare ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
exit
}
main "$@"
