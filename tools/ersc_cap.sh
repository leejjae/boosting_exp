#!/usr/bin/env bash
# GUIDE_ERSC.md section 5: V2 = the value rule without the bonus, min(v - 2, 0), both cases, 25 trials. May run beside
# tools/ersc.sh.   bash tools/ersc_cap.sh <a3090|r4090> smoke | run | stop | status | pack
set -uo pipefail
main() {
SERVER=${1:?server: a3090 | r4090}; PHASE=${2:?phase: smoke | run | stop | status | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv_tg/bin/python}
export JERICHO_ROMS=${JERICHO_ROMS:-/workspace/jericho_roms} TG_SERVER=$SERVER
RUNS=experiments/textgame_skill_sd/runs/ersc_cap; SMOKE=experiments/textgame_skill_sd/runs/smoke_ersc_cap
LOGS=logs/ersc_cap; mkdir -p "$LOGS"
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
case "$PHASE" in
smoke)
  sha256sum -c --quiet env/code.sha256 || exit 1
  rm -rf "$SMOKE"; python3 tools/ersc.py seed --cap --server "$SERVER" --out "$SMOKE" || exit 1
  read -r p t < <(python3 -c "import json; s=json.load(open('assign/ersc_cap.json'))['servers']['$SERVER']['jericho']['streams'][-1]; print(s['port'], s['tasks'][0])")
  for s in hide show; do
    "$PY" experiments/textgame_skill_sd/run_text.py --bench jericho --task_ids "$t" --trials 2 --max_steps 8 --port "$p" --out "$SMOKE" \
      --mode records --no_state_retrieval --k 5 --seed_llm --score_text $s --record_limit 45000 --rule value_cap --beta 1 --penalty_c 2 > "$LOGS/smoke_$s.log" 2>&1 &
  done; wait
  python3 tools/ersc.py smoke --cap --server "$SERVER" --out "$SMOKE" ;;
run)
  if pgrep -f "tools/ersc_cap[.]sh $SERVER queue" > /dev/null; then say "already running"; exit 0; fi
  nohup bash tools/ersc_cap.sh "$SERVER" queue >> "$LOGS/queue.log" 2>&1 &
  say "started (log $LOGS/queue.log)"; sleep 5; tail -n 2 "$LOGS/queue.log" ;;
queue)
  say "start on $SERVER ($(git rev-parse --short HEAD))"
  python3 tools/ersc.py seed --cap --server "$SERVER" || { say "trial 1 copy FAILED"; exit 1; }
  for s in sc0 sc1; do
    "$PY" experiments/textgame_skill_sd/launch_text.py --server "$SERVER" --bench jericho --arm er_cap_$s --assign assign/ersc_cap.json --out "$RUNS" --trials 25 \
      >> "$LOGS/er_cap_$s.log" 2>&1 &
  done; wait
  bash tools/ersc_cap.sh "$SERVER" pack ;;
stop)  # this experiment's own processes only; finished trials stay
  pkill -f "tools/ersc_cap[.]sh $SERVER queue"; pkill -f "launch_[t]ext[.]py .*--assign assign/ersc_cap[.]json"
  sleep 1; pkill -f "run_[t]ext[.]py .*--out $REPO/$RUNS/$SERVER( |\$)"; sleep 4
  python3 tools/ersc.py status --cap --server "$SERVER" | tail -n 1; say "stopped by hand" | tee -a "$LOGS/queue.log" ;;
status)
  python3 tools/ersc.py status --cap --server "$SERVER"
  pgrep -f "tools/ersc_cap[.]sh $SERVER queue" > /dev/null && say "running" || say "not running"
  grep -h "gave up\|INCOMPLETE\|restart " "$LOGS"/er_*.log 2> /dev/null | tail -5; tail -n 1 "$LOGS/queue.log" 2> /dev/null ;;
pack)
  python3 tools/ersc.py seed --cap --server "$SERVER" --check || { say "trial 1 changed or missing, not packed"; exit 1; }
  case "$(python3 tools/ersc.py status --cap --server "$SERVER" | tail -n 1)" in DONE*) say "COMPLETE $SERVER" ;; *) say "INCOMPLETE $SERVER, not packed"; exit 1 ;; esac
  mkdir -p results; name=ersc_cap__$SERVER
  tar -czf "results/$name.tar.gz" -C "$RUNS" "$SERVER/jericho"
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "git: $(git rev-parse HEAD)"
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c; } > "results/$name.ENV.txt"
  git add "results/$name.tar.gz" "results/$name.ENV.txt"
  git commit -q -m "Value rule without the bonus (GUIDE_ERSC.md section 5), Jericho 3 games x 25 trials results: $SERVER" -- "results/$name.tar.gz" "results/$name.ENV.txt" \
    && say "committed; now: git pull --rebase && git push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
exit
}
main "$@"
