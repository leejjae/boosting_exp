#!/usr/bin/env bash
# Self-teacher baseline (GUIDE_ST.md): st_all (one teacher with f_1..f_{k-1}, a_t = argmax log q) on WebArena-Lite and
# ALFWorld, task memory and options as the TM runs (K=5, no state retrieval, --seed_llm), the TM split on three servers
# (assign/st.json). Two stages: wa_st_all -> alf_st_all. The text-game queue (GUIDE_TG.md) is paused first and resumed
# by this queue when it is done.
#
#   bash tools/st.sh <s5090|a3090|r4090> pause_tg   # stop the text-game queue (queue -> launchers -> streams)
#   bash tools/st.sh <server> check                 # changes nothing
#   bash tools/st.sh <server> smoke                 # WebArena 1 task x 2 + ALFWorld game 21 x 2, st_all (not results)
#   bash tools/st.sh <server> run                   # the queue, in the background (resumable: run it again)
#   bash tools/st.sh <server> status
#   bash tools/st.sh <server> pack                  # results/st_{wa,alf}__<server>.tar.gz (+ .ENV.txt), commit
set -uo pipefail
SERVER=${1:?server: s5090 | a3090 | r4090}
PHASE=${2:?phase: pause_tg | check | smoke | run | queue | status | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv/bin/python}
ALF_PY=${ALF_PY:-$REPO/.venv_alf/bin/python}
RESTORE_PY=${RESTORE_PY:-/workspace/venvs/webarena/bin/python}
RESTORE=${RESTORE:-/workspace/boosting/third_party/jitrl/experiments/webarena_sd/site_restore.py}
export ALFWORLD_DATA=${ALFWORLD_DATA:-/workspace/alfworld_data}
export TM_ASSIGN=assign/st.json   # tools/tm_status.py reads this split and runs/st
ASSIGN=$TM_ASSIGN
WA_COMMON=(--no_state_retrieval --k 5 --seed_llm --mode st_all)
WA_OUT=experiments/webarena_skill_sd/runs/st
ALF_OUT=experiments/alfworld_skill_sd/runs/st/$SERVER
LOGS=logs/st; mkdir -p "$LOGS"
PAUSED=logs/tg/PAUSED_FOR_ST
ONE_URL='{"shopping": "http://localhost:8000/v1", "shopping_admin": "http://localhost:8000/v1", "gitlab": "http://localhost:8000/v1", "reddit": "http://localhost:8000/v1"}'
case "$SERVER" in
  s5090|r4090) PORTS=8000; export WA_SITE_ACTOR_URLS=$ONE_URL ;;
  a3090) PORTS=8000,8002 ;;
  *) echo "unknown server $SERVER (st_all runs: s5090, a3090, r4090)" >&2; exit 2 ;;
esac
export WA_SERVER=$SERVER
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
slots() {  # "<slot> <set> <site,site,...>" for this server
  python3 - "$ASSIGN" "$SERVER" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
for name, sites in sorted(d['slots'].items()):
    if name.split('-')[0] == sys.argv[2]:
        print(name, name.split('-')[1], ','.join(s for s, ids in sites.items() if ids))
EOF
}
site_url() {
  local off; case $1 in a) off=0 ;; b) off=10000 ;; c) off=20000 ;; esac
  case $2 in shopping) echo "http://172.17.0.1:$((7770 + off))/" ;; shopping_admin) echo "http://172.17.0.1:$((7780 + off))/admin" ;;
             gitlab) echo "http://172.17.0.1:$((8023 + off))/users/sign_in" ;; reddit) echo "http://172.17.0.1:$((9999 + off))/" ;; esac
}
tg_procs() { pgrep -af "tools/[t]g[.]sh $SERVER queue|launch_[t]ext[.]py|run_[t]ext[.]py"; }

restore_all() {  # every (set, site) of this server from the baseline image, then check_login (as tools/tm.sh)
  slots | while read -r slot set sites; do for site in ${sites//,/ }; do echo "$set $site"; done; done \
    | xargs -P 4 -L 1 bash -c 'echo "restore $1 set $0 ..."; "'"$RESTORE_PY"'" "'"$RESTORE"'" "$1" --set "$0" --execute \
        > "'"$LOGS"'/restore_$0_$1.log" 2>&1 && echo "restored $1 set $0" || echo "RESTORE FAILED $1 set $0 (see '"$LOGS"'/restore_$0_$1.log)"'
  local bad=0
  while read -r slot set sites; do
    "$PY" experiments/webarena_baselines/check_login.py --set "$set" --sites "$sites" --host_checked_by jitrl_site_restore \
      > "$LOGS/check_login_$set.log" 2>&1 || bad=1
    tail -n 2 "$LOGS/check_login_$set.log"
  done < <(slots)
  return $bad
}

wa_stage() {
  local stage=wa_st_all
  if "$PY" tools/tm_status.py --server "$SERVER" --done "$stage"; then say "$stage already complete"; return 0; fi
  if "$PY" tools/tm_status.py --server "$SERVER" --started "$stage"; then
    say "$stage resumes (trials exist): no restore"
  else
    say "$stage: restoring this server's sets"
    restore_all || { say "$stage: RESTORE FAILED (see $LOGS); queue stops"; return 1; }
  fi
  local pids=()
  while read -r slot set sites; do
    "$PY" experiments/webarena_skill_sd/launch_skill.py --site_set "$set" --assign "$ASSIGN" --slot "$slot" \
      --out "$WA_OUT/$slot" -- "${WA_COMMON[@]}" >> "$LOGS/${stage}_$slot.log" 2>&1 &
    pids+=($!)
    say "$stage: launched $slot (set $set: $sites), log $LOGS/${stage}_$slot.log"
  done < <(slots)
  wait "${pids[@]}"
  "$PY" tools/tm_status.py --server "$SERVER" --done "$stage" && say "$stage complete" \
    || { say "$stage INCOMPLETE (a launcher gave up; see $LOGS/${stage}_*.log); queue stops"; return 1; }
}

alf_stage() {
  local stage=alf_st_all
  if "$PY" tools/tm_status.py --server "$SERVER" --done "$stage"; then say "$stage already complete"; return 0; fi
  say "$stage: ALFWorld streams of $ASSIGN, log $LOGS/alf_launch.log"
  "$ALF_PY" experiments/alfworld_skill_sd/launch_alf.py --server "$SERVER" --assign "$ASSIGN" --out "$ALF_OUT" \
    --arms alf_st_all >> "$LOGS/alf_launch.log" 2>&1
  "$PY" tools/tm_status.py --server "$SERVER" --done "$stage" && say "$stage complete" \
    || { say "$stage INCOMPLETE (see $LOGS/alf_launch.log); queue stops"; return 1; }
}

case "$PHASE" in
pause_tg)  # queue first (starts nothing new), then launchers (restart nothing), then streams; a trial in progress is
           # lost and redone on resume (results are written only when a trial ends)
  if ! tg_procs > /dev/null; then say "no text-game processes on $SERVER: nothing to pause"; exit 0; fi
  mkdir -p logs/tg
  for pat in "tools/[t]g[.]sh $SERVER queue" "launch_[t]ext[.]py" "run_[t]ext[.]py"; do
    pids=$(pgrep -f "$pat" | grep -vx "$$" | tr '\n' ' ')
    [ -n "$pids" ] && { say "pause: $pat -> $pids"; kill $pids 2>/dev/null; sleep 5; kill -9 $pids 2>/dev/null; }
  done
  sleep 3
  pkill -9 -f "run_[t]ext[.]py" 2>/dev/null   # Jericho valid-action worker pools of killed streams
  sleep 2
  if tg_procs; then say "still running (above)"; exit 1; fi
  echo "paused $(date -u -d '+9 hours' '+%F %T') KST by tools/st.sh (GUIDE_ST.md)" > "$PAUSED"
  echo "[$(date -u -d '+9 hours' '+%F %T') KST] paused for the st_all runs (GUIDE_ST.md); resumed by tools/st.sh queue" >> logs/tg/queue.log
  say "text-game runs paused on $SERVER (resume: bash tools/tg.sh $SERVER run; tools/st.sh queue does it at the end)"
  [ -x .venv_tg/bin/python ] && .venv_tg/bin/python tools/tg_status.py --server "$SERVER" | tail -n 6
  exit 0 ;;
check)
  bad=0
  ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  python3 tools/make_st_assignment.py --check && ok "assignment $ASSIGN" || no "$ASSIGN differs from tools/make_st_assignment.py"
  say "this server: WebArena $(slots | awk '{printf "%s(%s) ", $1, $3}')| ALFWorld $(python3 -c "import json; d=json.load(open('$ASSIGN'))['servers']['$SERVER']; print(d['n_games'], 'games,', len(d['streams']), 'streams')")"
  [ -x "$PY" ] && "$PY" -c "import browsergym.webarena, playwright" 2>/dev/null && ok "venv $PY" || no "venv $PY missing (bash tools/tm.sh $SERVER setup_wa)"
  [ -x "$ALF_PY" ] && "$ALF_PY" -c "import alfworld, textworld" 2>/dev/null && ok "ALFWorld venv $ALF_PY" || no "ALFWorld venv $ALF_PY missing (bash tools/tm.sh $SERVER setup_alf)"
  "$ALF_PY" experiments/alfworld_skill_sd/test_rules.py > "$LOGS/check_tests.log" 2>&1 && "$PY" experiments/webarena_skill_sd/test_offline.py >> "$LOGS/check_tests.log" 2>&1 \
    && ok "offline checks" || no "offline checks failed ($LOGS/check_tests.log)"
  n=$(python3 -c "import json,os; v=json.load(open('experiments/alfworld_skill_sd/data/alfworld_valid_unseen_134.json'))['splits']['valid_unseen']; print(sum(os.path.exists(os.path.join('$ALFWORLD_DATA', r['gamefile'])) for r in v))")
  [ "$n" = 134 ] && ok "ALFWORLD_DATA=$ALFWORLD_DATA (134 games)" || no "ALFWORLD_DATA=$ALFWORLD_DATA has $n/134 games"
  [ -f "$RESTORE" ] && [ -x "$RESTORE_PY" ] && ok "restore tool" || no "restore tool or RESTORE_PY missing ($RESTORE, $RESTORE_PY)"
  for p in ${PORTS//,/ }; do curl -sf "localhost:$p/v1/models" > /dev/null && ok "vLLM :$p up" || no "vLLM :$p down (bash tools/tm.sh $SERVER serve)"; done
  tg_procs && no "text-game runs still going (bash tools/st.sh $SERVER pause_tg)" || ok "text-game runs not running"
  pgrep -af "tools/[t]m[.]sh|launch_[s]kill[.]py|run_[s]kill_web[.]py|launch_[a]lf[.]py|alfworld_skill_sd/[r]un_skill[.]py" \
    && no "other experiment processes (above)" || ok "no other experiment processes"
  while read -r slot set sites; do
    for site in ${sites//,/ }; do c=$(curl -s -o /dev/null -m 10 -w '%{http_code}' "$(site_url "$set" "$site")")
      case $c in 200|302) ok "$slot $site up" ;; *) say "down $slot $site ($c): restored by the queue" ;; esac; done
  done < <(slots)
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"
  exit $bad ;;
smoke)
  read -r slot set sites < <(slots | head -1); site=${sites%%,*}
  task=$(python3 -c "import json; print(json.load(open('$ASSIGN'))['slots']['$slot']['$site'][0])")
  url=$(python3 -c "import json,os; d={'shopping':'8000','reddit':'8000','shopping_admin':'8002','gitlab':'8002'}; u=json.loads(os.environ.get('WA_SITE_ACTOR_URLS','{}')); print(u.get('$site', 'http://localhost:'+d['$site']+'/v1'))")
  rm -rf experiments/webarena_skill_sd/runs/smoke_st experiments/alfworld_skill_sd/runs/smoke_st
  say "smoke 1/2: ALFWorld game 21 x 2 trials, st_all"
  "$ALF_PY" experiments/alfworld_skill_sd/run_skill.py --task_ids 21 --trials 2 --port 8000 \
    --out experiments/alfworld_skill_sd/runs/smoke_st --mode st_all --no_state_retrieval --k 5 --seed_llm > "$LOGS/smoke_alf.log" 2>&1
  say "smoke 2/2: WebArena $site task $task x 2 trials on set $set, st_all ($url); the queue restores the set before the stage"
  ACTOR_URL=$url "$PY" experiments/webarena_skill_sd/run_skill_web.py --site "$site" --site_set "$set" --task_ids "$task" --trials 2 \
    --skip_restore_check --out experiments/webarena_skill_sd/runs/smoke_st "${WA_COMMON[@]}" > "$LOGS/smoke_wa.log" 2>&1
  "$PY" - "$SERVER" <<'EOF'
import glob, json, sys
ok = True
alf = sorted(glob.glob('experiments/alfworld_skill_sd/runs/smoke_st/valid_unseen/st_all_label_W2_nostate_K5_seed/*/results/*.json'))
wa = sorted(glob.glob('experiments/webarena_skill_sd/runs/smoke_st/skill_nostate_K5_st_all_seed/*/results/*.json'))
for label, files in (('ALF', alf), ('WA ', wa)):
    for f in files:
        j = json.load(open(f)); c = j['counters']
        k = j.get('trial', j.get('repeat'))
        print(f"{label} trial {k} steps={len(j['steps'])} mode={j['mode']} k={j.get('k')} seed_llm={j.get('seed_llm')} "
              f"teacher_calls={c.get('n_teacher_calls')} steps_with_log_q={sum(s.get('log_q') is not None for s in j['steps'])} "
              f"server={j.get('server')}")
        ok &= j['mode'] == 'st_all' and j.get('server') == sys.argv[1] and j.get('k') == 5 and j.get('seed_llm') is True
    ok &= len(files) == 2
print('SMOKE PASSED' if ok else 'SMOKE FAILED')
EOF
  ;;
run)
  if pgrep -f "tools/[s]t[.]sh $SERVER queue" > /dev/null; then say "queue already running"; exit 0; fi
  tg_procs > /dev/null && { say "text-game runs are going: bash tools/st.sh $SERVER pause_tg first"; exit 1; }
  nohup bash tools/st.sh "$SERVER" queue >> "$LOGS/queue.log" 2>&1 &
  say "queue started (log $LOGS/queue.log)"; sleep 5; tail -n 3 "$LOGS/queue.log" ;;
queue)
  say "queue start on $SERVER ($(git rev-parse --short HEAD)): WebArena $(slots | awk '{printf "%s ", $1}')| ALFWorld $(python3 -c "import json; print(json.load(open('$ASSIGN'))['servers']['$SERVER']['n_games'])") games"
  wa_stage || exit 1
  alf_stage || exit 1
  say "QUEUE DONE $SERVER (st_all)"
  if [ -f "$PAUSED" ]; then
    rm -f "$PAUSED"; say "resuming the text-game queue (GUIDE_TG.md)"; bash tools/tg.sh "$SERVER" run
  else
    say "no paused text-game queue on $SERVER: start it per GUIDE_TG.md when ready"
  fi ;;
status)
  "$PY" tools/tm_status.py --server "$SERVER"
  grep -h "gave up\|INCOMPLETE" "$LOGS"/*.log 2>/dev/null | tail -3 ;;
pack)
  "$PY" tools/tm_status.py --server "$SERVER" | tail -n 2
  mkdir -p results
  tar -czf "results/st_wa__${SERVER}.tar.gz" -C "$WA_OUT" $(slots | awk '{print $1}')
  tar -czf "results/st_alf__${SERVER}.tar.gz" --exclude=streams -C "$(dirname "$ALF_OUT")" "$SERVER"
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "host: $(hostname)"; echo "git: $(git rev-parse HEAD)"
    "$PY" tools/tm_status.py --server "$SERVER" | tail -n 1
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
    grep -m1 -h "Initializing a V1 LLM engine" logs/vllm_8000.log 2>/dev/null | grep -o "(v[0-9.]*)\|dtype=[a-z0-9.]*" | tr '\n' ' '; echo
  } > "results/st__${SERVER}.ENV.txt"
  ls -la results/st_*__"${SERVER}".* results/st__"${SERVER}".ENV.txt
  git add "results/st_wa__${SERVER}.tar.gz" "results/st_alf__${SERVER}.tar.gz" "results/st__${SERVER}.ENV.txt"
  git commit -m "Self-teacher (st_all) results: $SERVER" && say "committed; now: git pull --rebase && git push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
