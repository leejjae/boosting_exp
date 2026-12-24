#!/usr/bin/env bash
# GUIDE_ERSW.md: ScienceWorld A / D / V2, 50 tasks x trials 2-5. Stage 1 (25 tasks) on :8000 at once; stage 2 on :8002 when
# tools/ersc_cap.sh is complete (stopped is not complete); STAGE2=now does not wait.
#   bash tools/ersw.sh a3090 smoke | run | stop | status | pack
set -uo pipefail
main() {
SERVER=${1:?server: a3090}; PHASE=${2:?phase: smoke | run | stop | status | pack}
[ "$SERVER" = a3090 ] || { echo "a3090 only" >&2; exit 2; }
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv_tg/bin/python}; export TG_SERVER=$SERVER
RUNS=experiments/textgame_skill_sd/runs/ersw; SMOKE=experiments/textgame_skill_sd/runs/smoke_ersw; LOGS=logs/ersw; mkdir -p "$LOGS"
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
stage() {  # $1 = stage: the three arms at once
  local a
  if pgrep -f "launch_[t]ext[.]py .*--assign assign/ersw_$1[.]json" > /dev/null; then
    say "stage $1: launchers already there, waiting for them"
    while pgrep -f "launch_[t]ext[.]py .*--assign assign/ersw_$1[.]json" > /dev/null; do sleep 20; done
  fi
  for a in er_st er_pen2 er_cap; do
    "$PY" experiments/textgame_skill_sd/launch_text.py --server "$SERVER" --bench sciworld --arm $a --assign assign/ersw_$1.json --out "$RUNS" --trials 5 \
      >> "$LOGS/s$1_$a.log" 2>&1 &
  done; wait; say "stage $1 ended"
}
case "$PHASE" in
smoke)
  sha256sum -c --quiet env/code.sha256 || exit 1
  rm -rf "$SMOKE"; python3 tools/ersw.py seed --server "$SERVER" --out "$SMOKE" || exit 1
  t=$(python3 -c "import json; print(json.load(open('assign/ersw_1.json'))['servers']['$SERVER']['sciworld']['streams'][0]['tasks'][0])")
  for r in "self_teacher" "penalty --penalty_c 2" "value_cap --beta 1 --penalty_c 2"; do
    # shellcheck disable=SC2086
    "$PY" experiments/textgame_skill_sd/run_text.py --bench sciworld --task_ids "$t" --trials 2 --max_steps 5 --port 8000 --out "$SMOKE" \
      --mode records --no_state_retrieval --k 5 --seed_llm --rule $r > "$LOGS/smoke_${r%% *}.log" 2>&1 &
  done; wait
  python3 tools/ersw.py smoke --server "$SERVER" --out "$SMOKE" ;;
run)
  if pgrep -f "tools/ersw[.]sh $SERVER queue" > /dev/null; then say "already running"; exit 0; fi
  nohup bash tools/ersw.sh "$SERVER" queue >> "$LOGS/queue.log" 2>&1 &
  say "started (log $LOGS/queue.log)"; sleep 5; tail -n 2 "$LOGS/queue.log" ;;
queue)
  say "start on $SERVER ($(git rev-parse --short HEAD))"
  python3 tools/ersw.py seed --server "$SERVER" || { say "trial 1 copy FAILED"; exit 1; }
  stage 1 &
  { if [ "${STAGE2:-}" != now ]; then
      say "stage 2 waits until tools/ersc_cap.sh is complete"
      until python3 tools/ersc.py status --cap --server "$SERVER" | tail -n 1 | grep -q '^DONE'; do sleep 60; done
      while pgrep -f "launch_[t]ext[.]py .*--assign assign/ersc_cap[.]json" > /dev/null; do sleep 20; done
    fi; say "stage 2 starts on :8002"; stage 2; } &
  wait
  bash tools/ersw.sh "$SERVER" pack ;;
stop)  # this experiment's own processes only; finished trials stay
  pkill -f "tools/ersw[.]sh $SERVER queue"; pkill -f "launch_[t]ext[.]py .*--assign assign/ersw_[12][.]json"
  sleep 1; pkill -f "run_[t]ext[.]py .*--out $REPO/$RUNS/$SERVER( |\$)"; sleep 4
  python3 tools/ersw.py status --server "$SERVER" | tail -n 1; say "stopped by hand" | tee -a "$LOGS/queue.log" ;;
status)
  python3 tools/ersw.py status --server "$SERVER"
  pgrep -f "tools/ersw[.]sh $SERVER queue" > /dev/null && say "running" || say "not running"
  grep -h "gave up\|INCOMPLETE\|restart " "$LOGS"/s[12]_*.log 2> /dev/null | tail -5; tail -n 1 "$LOGS/queue.log" 2> /dev/null ;;
pack)
  python3 tools/ersw.py seed --server "$SERVER" --check || { say "trial 1 changed or missing, not packed"; exit 1; }
  case "$(python3 tools/ersw.py status --server "$SERVER" | tail -n 1)" in DONE*) say "COMPLETE $SERVER" ;; *) say "INCOMPLETE $SERVER, not packed"; exit 1 ;; esac
  mkdir -p results; name=ersw__$SERVER
  tar -czf "results/$name.tar.gz" -C "$RUNS" "$SERVER/sciworld"
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "git: $(git rev-parse HEAD)"
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c; } > "results/$name.ENV.txt"
  git add "results/$name.tar.gz" "results/$name.ENV.txt"
  git commit -q -m "ScienceWorld A / D / V2 (GUIDE_ERSW.md), 50 tasks x 5 trials results: $SERVER" -- "results/$name.tar.gz" "results/$name.ENV.txt" \
    && say "committed; now: git pull --rebase && git push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
exit
}
main "$@"
