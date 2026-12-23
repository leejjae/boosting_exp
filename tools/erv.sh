#!/usr/bin/env bash
# Environment-shown value (GUIDE_ERV.md): A self-teacher, V = f + v - 2 tried, D = f - 2 tried, on the raw records.
# Text games first (Jericho 10, ScienceWorld 100; A -> V -> D), then ALFWorld 134 (V -> D; A = results/er_alf_A__*).
#   bash tools/erv.sh <a3090|r4090> check | smoke | run | stop | status | pack <text|alf>
#   run: background, resumable (run it again); packs and commits each part when it is complete
set -uo pipefail
main() {
SERVER=${1:?server: a3090 | r4090}; PHASE=${2:?phase: check | smoke | run | stop | status | pack}; PART=${3:-}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv_tg/bin/python}; ALF_PY=${ALF_PY:-$REPO/.venv_alf/bin/python}
export JERICHO_ROMS=${JERICHO_ROMS:-/workspace/jericho_roms} ALFWORLD_DATA=${ALFWORLD_DATA:-/workspace/alfworld_data}
export TG_SERVER=$SERVER WA_SERVER=$SERVER
RUNS=experiments/textgame_skill_sd/runs/erv; SMOKE=experiments/textgame_skill_sd/runs/smoke_erv
LOGS=logs/erv; mkdir -p "$LOGS"
case "$SERVER" in a3090) PORTS="8000 8002" ;; r4090) PORTS=8000 ;; *) echo "unknown server $SERVER" >&2; exit 2 ;; esac
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
left() { python3 tools/erv.py status --server "$SERVER" --part "$1" | tail -n 1; }

case "$PHASE" in
check)
  bad=0; ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  python3 tools/make_erv_assignment.py --check && ok "assignment assign/erv.json" || no "assign/erv.json differs from tools/make_erv_assignment.py"
  java -version > /dev/null 2>&1 && "$PY" -c "import jericho, scienceworld" 2> /dev/null && ok "text-game venv, java" || no "text-game venv or java missing (bash tools/tg.sh $SERVER setup)"
  "$ALF_PY" -c "import alfworld, textworld" 2> /dev/null && ok "ALFWorld venv" || no "ALFWorld venv missing (bash tools/tm.sh $SERVER setup_alf)"
  { "$ALF_PY" experiments/test_env_reward.py && "$ALF_PY" experiments/alfworld_skill_sd/test_rules.py && "$PY" experiments/textgame_skill_sd/test_text.py; } \
    > "$LOGS/check_tests.log" 2>&1 && ok "offline checks" || no "offline checks failed ($LOGS/check_tests.log)"
  for p in $PORTS; do
    m=$(curl -sf "localhost:$p/v1/models" | python3 -c "import json,sys; d=json.load(sys.stdin)['data'][0]; print(d['id'], d.get('max_model_len'))" 2> /dev/null)
    [ "$m" = "qwen3-32b 16384" ] && ok "vLLM :$p ($m)" || no "vLLM :$p is '$m', not 'qwen3-32b 16384' (bash tools/tm.sh $SERVER serve)"
  done
  pgrep -af "launch_[a]lf[.]py|[r]un_skill[.]py|launch_[s]kill[.]py|run_[s]kill_web[.]py|launch_[t]ext[.]py|run_[t]ext[.]py|run_[r]oute[.]py|launch_[t]gb[.]py|run_[b]aseline_text[.]py" \
    && no "other experiment processes (above)" || ok "no other experiment processes"
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"; exit $bad ;;
smoke)  # trial 2 x 4 steps of one game per benchmark and rule, all at once
  rm -rf "$SMOKE"
  first() { python3 -c "import json; print(json.load(open('$1'))['servers']['$SERVER']$2['streams'][0]['tasks'][0])"; }
  J=$(first assign/erv.json "['jericho']"); S=$(first assign/erv.json "['sciworld']"); G=$(first assign/er.json "")
  python3 tools/erv.py seed --server "$SERVER" --part text --out "$SMOKE" > "$LOGS/smoke_seed.log" && \
    python3 tools/erv.py seed --server "$SERVER" --part alf --out "$SMOKE" >> "$LOGS/smoke_seed.log" || exit 1
  say "smoke: Jericho $J, ScienceWorld $S, ALFWorld $G; trial 2 x 4 steps"
  T="--trials 2 --max_steps 4 --port 8000 --out $SMOKE --mode records --no_state_retrieval --k 5 --seed_llm"
  for r in "self_teacher" "value --beta 1 --penalty_c 2" "penalty --penalty_c 2"; do
    # shellcheck disable=SC2086
    { "$PY" experiments/textgame_skill_sd/run_text.py --bench jericho --task_ids "$J" $T --rule $r > "$LOGS/smoke_jer_${r%% *}.log" 2>&1 &
      "$PY" experiments/textgame_skill_sd/run_text.py --bench sciworld --task_ids "$S" $T --rule $r > "$LOGS/smoke_sci_${r%% *}.log" 2>&1 &
      [ "$r" = self_teacher ] || "$ALF_PY" experiments/alfworld_skill_sd/run_skill.py --task_ids "$G" $T --rule $r > "$LOGS/smoke_alf_${r%% *}.log" 2>&1 & }
  done; wait
  python3 tools/erv.py smoke --server "$SERVER" --out "$SMOKE" ;;
run)
  if pgrep -f "tools/erv[.]sh $SERVER queue" > /dev/null; then say "queue already running"; exit 0; fi
  nohup bash tools/erv.sh "$SERVER" queue >> "$LOGS/queue.log" 2>&1 &
  say "queue started (log $LOGS/queue.log)"; sleep 8; tail -n 3 "$LOGS/queue.log" ;;
queue)
  say "queue start on $SERVER ($(git rev-parse --short HEAD))"
  python3 tools/erv.py seed --server "$SERVER" --part text || { say "trial 1 copy FAILED"; exit 1; }
  for arm in er_st er_val er_pen2; do
    say "text games: $arm"
    for b in jericho sciworld; do
      "$PY" experiments/textgame_skill_sd/launch_text.py --server "$SERVER" --bench $b --arm $arm --assign assign/erv.json --out "$RUNS" \
        >> "$LOGS/${b}_$arm.log" 2>&1 &
    done; wait
  done
  finish text || exit 1
  python3 tools/erv.py seed --server "$SERVER" --part alf || { say "trial 1 copy FAILED"; exit 1; }
  say "ALFWorld: alf_er_val, alf_er_pen2"
  "$ALF_PY" experiments/alfworld_skill_sd/launch_alf.py --server "$SERVER" --assign assign/er.json --out "$RUNS/$SERVER" \
    --arms alf_er_val,alf_er_pen2 >> "$LOGS/alf.log" 2>&1
  finish alf || exit 1
  say "QUEUE DONE $SERVER" ;;
status)
  python3 tools/erv.py status --server "$SERVER"
  pgrep -f "tools/erv[.]sh $SERVER queue" > /dev/null && say "queue running" || say "queue not running"
  tail -n 2 "$LOGS/queue.log" 2> /dev/null
  grep -h "gave up\|INCOMPLETE\|restart " "$LOGS"/*.log 2> /dev/null | tail -5 ;;
pack) finish "$PART" ;;
stop)  # this experiment's own processes only; finished trials stay, `run` continues after them
  pkill -f "tools/erv[.]sh $SERVER queue"; pkill -f "launch_[t]ext[.]py .*--assign assign/erv[.]json"; pkill -f "launch_[a]lf[.]py .*--out $RUNS/$SERVER"
  sleep 1; pkill -f "run_([t]ext|[s]kill)[.]py .*--out $REPO/$RUNS/$SERVER( |\$)"; sleep 5
  pgrep -af "run_([t]ext|[s]kill)[.]py .*--out $REPO/$RUNS/$SERVER( |\$)" | cut -c1-120 && say "still running (above)" || say "stopped"
  python3 tools/erv.py status --server "$SERVER" | tail -n 1; say "stopped by hand" >> "$LOGS/queue.log" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
exit
}
finish() {  # $1 = text | alf: check, pack, commit
  local part=$1 name=erv_$1__$SERVER dirs
  python3 tools/erv.py seed --server "$SERVER" --part "$part" --check || { say "$part: trial 1 changed or missing, not packed"; return 1; }
  case "$(left "$part")" in DONE*) say "$part COMPLETE $SERVER" ;; *) say "$part INCOMPLETE $SERVER ($(left "$part"))"; return 1 ;; esac
  [ "$part" = text ] && dirs="$SERVER/jericho $SERVER/sciworld" || dirs="$SERVER/valid_unseen"
  mkdir -p results
  # shellcheck disable=SC2086
  tar -czf "results/$name.tar.gz" -C "$RUNS" $dirs
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "git: $(git rev-parse HEAD)"
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c; } > "results/$name.ENV.txt"
  git add "results/$name.tar.gz" "results/$name.ENV.txt"
  git commit -q -m "Environment-shown value (GUIDE_ERV.md), $part results: $SERVER" -- "results/$name.tar.gz" "results/$name.ENV.txt" \
    && say "committed; now: git pull --rebase && git push"
}
main "$@"
