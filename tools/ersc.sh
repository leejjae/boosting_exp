#!/usr/bin/env bash
# The score in the text or not (GUIDE_ERSC.md): Jericho library, zork1 (a3090), zork3 (r4090), 25 trials, A V D x 2 cases,
# all at once.   bash tools/ersc.sh <a3090|r4090> check | smoke | run | stop | status | pack
#   run: background, resumable; packs and commits at the end
set -uo pipefail
main() {
SERVER=${1:?server: a3090 | r4090}; PHASE=${2:?phase: check | smoke | run | stop | status | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv_tg/bin/python}; ALF_PY=${ALF_PY:-$REPO/.venv_alf/bin/python}
export JERICHO_ROMS=${JERICHO_ROMS:-/workspace/jericho_roms} TG_SERVER=$SERVER
RUNS=experiments/textgame_skill_sd/runs/ersc; SMOKE=experiments/textgame_skill_sd/runs/smoke_ersc
LOGS=logs/ersc; mkdir -p "$LOGS"
case "$SERVER" in a3090) PORTS="8000 8002" ;; r4090) PORTS=8000 ;; *) echo "unknown server $SERVER" >&2; exit 2 ;; esac
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
case "$PHASE" in
check)
  bad=0; ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  "$PY" -c "import jericho" 2> /dev/null && ok "text-game venv" || no "text-game venv missing (bash tools/tg.sh $SERVER setup)"
  { "$ALF_PY" experiments/test_env_reward.py && "$PY" experiments/textgame_skill_sd/test_text.py; } > "$LOGS/check_tests.log" 2>&1 \
    && ok "offline checks" || no "offline checks failed ($LOGS/check_tests.log)"
  for p in $PORTS; do
    m=$(curl -sf "localhost:$p/v1/models" | python3 -c "import json,sys; d=json.load(sys.stdin)['data'][0]; print(d['id'], d.get('max_model_len'))" 2> /dev/null)
    [ "$m" = "qwen3-32b 16384" ] && ok "vLLM :$p ($m)" || no "vLLM :$p is '$m', not 'qwen3-32b 16384' (bash tools/tm.sh $SERVER serve)"
  done
  pgrep -af "launch_[a]lf[.]py|[r]un_skill[.]py|launch_[s]kill[.]py|run_[s]kill_web[.]py|launch_[t]ext[.]py|run_[t]ext[.]py|run_[r]oute[.]py|launch_[t]gb[.]py|run_[b]aseline_text[.]py" | cut -c1-160 \
    | grep . && no "other experiment processes (above); GUIDE_ERV.md running? bash tools/erv.sh $SERVER stop" || ok "no other experiment processes"
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"; exit $bad ;;
smoke)  # trial 2 x 5 steps of this server's first game, the 6 arms at once
  rm -rf "$SMOKE"; python3 tools/ersc.py seed --server "$SERVER" --out "$SMOKE" || exit 1
  t=$(python3 -c "import json; print(json.load(open('assign/ersc.json'))['servers']['$SERVER']['jericho']['streams'][0]['tasks'][0])")
  for r in "self_teacher" "value --beta 1 --penalty_c 2" "penalty --penalty_c 2"; do for s in hide show; do
    # shellcheck disable=SC2086
    "$PY" experiments/textgame_skill_sd/run_text.py --bench jericho --task_ids "$t" --trials 2 --max_steps 5 --port 8000 --out "$SMOKE" \
      --mode records --no_state_retrieval --k 5 --seed_llm --score_text $s --record_limit 45000 --rule $r > "$LOGS/smoke_${r%% *}_$s.log" 2>&1 &
  done; done; wait
  python3 tools/ersc.py smoke --server "$SERVER" --out "$SMOKE" ;;
run)
  if pgrep -f "tools/ersc[.]sh $SERVER queue" > /dev/null; then say "already running"; exit 0; fi
  nohup bash tools/ersc.sh "$SERVER" queue >> "$LOGS/queue.log" 2>&1 &
  say "started (log $LOGS/queue.log)"; sleep 5; tail -n 2 "$LOGS/queue.log" ;;
queue)
  say "start on $SERVER ($(git rev-parse --short HEAD))"
  python3 tools/ersc.py seed --server "$SERVER" || { say "trial 1 copy FAILED"; exit 1; }
  for a in er_st er_val er_pen2; do for s in sc0 sc1; do
    "$PY" experiments/textgame_skill_sd/launch_text.py --server "$SERVER" --bench jericho --arm ${a}_$s --assign assign/ersc.json --out "$RUNS" --trials 25 \
      >> "$LOGS/${a}_$s.log" 2>&1 &
  done; done; wait
  bash tools/ersc.sh "$SERVER" pack ;;
stop)  # this experiment's own processes only; finished trials stay, `run` continues after them
  pkill -f "tools/ersc[.]sh $SERVER queue"; pkill -f "launch_[t]ext[.]py .*--assign assign/ersc[.]json"
  sleep 1; pkill -f "run_[t]ext[.]py .*--out $REPO/$RUNS/$SERVER( |\$)"; sleep 4
  python3 tools/ersc.py status --server "$SERVER" | tail -n 1; say "stopped by hand" | tee -a "$LOGS/queue.log" ;;
status)
  python3 tools/ersc.py status --server "$SERVER"
  pgrep -f "tools/ersc[.]sh $SERVER queue" > /dev/null && say "running" || say "not running"
  grep -h "gave up\|INCOMPLETE\|restart " "$LOGS"/er_*.log 2> /dev/null | tail -5; tail -n 1 "$LOGS/queue.log" 2> /dev/null ;;
pack)
  python3 tools/ersc.py seed --server "$SERVER" --check || { say "trial 1 changed or missing, not packed"; exit 1; }
  case "$(python3 tools/ersc.py status --server "$SERVER" | tail -n 1)" in DONE*) say "COMPLETE $SERVER" ;; *) say "INCOMPLETE $SERVER, not packed"; exit 1 ;; esac
  mkdir -p results; name=ersc__$SERVER
  tar -czf "results/$name.tar.gz" -C "$RUNS" "$SERVER/jericho"
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "git: $(git rev-parse HEAD)"
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c; } > "results/$name.ENV.txt"
  git add "results/$name.tar.gz" "results/$name.ENV.txt"
  git commit -q -m "Score in the text or not (GUIDE_ERSC.md), Jericho 3 games x 25 trials results: $SERVER" -- "results/$name.tar.gz" "results/$name.ENV.txt" \
    && say "committed; now: git pull --rebase && git push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
exit
}
main "$@"
