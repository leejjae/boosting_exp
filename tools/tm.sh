#!/usr/bin/env bash
# Task-memory runs (GUIDE_TM.md): plain EMA vs wmean, each with switch-off threshold 0 / 0.1 / none, on WebArena-Lite and
# ALFWorld. Twelve stages, run in this order by one background queue per server (assign/tm.json):
#   wa_ema_me0 -> alf_ema_me0 -> wa_wmean_me0 -> alf_wmean_me0 -> wa_ema_me0.1 -> alf_ema_me0.1 ->
#   wa_wmean_me0.1 -> alf_wmean_me0.1 -> wa_ema_nomask -> alf_ema_nomask -> wa_wmean_nomask -> alf_wmean_nomask
# Memory is per task (no environment memory). Each server runs its share of tasks (same share for every arm).
#
#   bash tools/tm.sh <s5090|a3090|b3090|r4090> stop_em    # stop the environment-memory queue (GUIDE_EM.md) on this server
#   bash tools/tm.sh <server> check                      # changes nothing
#   bash tools/tm.sh <server> setup_wa | setup_alf       # .venv / .venv_alf (only where missing)
#   bash tools/tm.sh <server> serve                      # vLLM (same model arguments as K5 / R_k / EM)
#   bash tools/tm.sh <server> smoke                      # WebArena 1 task x 2 + ALFWorld game 21 x 2, EMA me0 (not results)
#   bash tools/tm.sh <server> run                        # the queue, in the background (resumable: run it again)
#   bash tools/tm.sh <server> status
#   bash tools/tm.sh <server> pack                       # results/tm_{wa,alf}__<server>.tar.gz (+ .ENV.txt), commit
set -uo pipefail
SERVER=${1:?server: s5090 | a3090 | b3090 | r4090}
PHASE=${2:?phase: stop_em | check | setup_wa | setup_alf | serve | restore | smoke | run | queue | status | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv/bin/python}
ALF_PY=${ALF_PY:-$REPO/.venv_alf/bin/python}
RESTORE_PY=${RESTORE_PY:-/workspace/venvs/webarena/bin/python}
RESTORE=${RESTORE:-/workspace/boosting/third_party/jitrl/experiments/webarena_sd/site_restore.py}
export ALFWORLD_DATA=${ALFWORLD_DATA:-/workspace/alfworld_data}
ASSIGN=assign/tm.json
WA_COMMON=(--no_state_retrieval --k 5 --seed_llm)
WA_OUT=experiments/webarena_skill_sd/runs/tm
ALF_OUT=experiments/alfworld_skill_sd/runs/tm/$SERVER
LOGS=logs/tm; mkdir -p "$LOGS"
ONE_URL='{"shopping": "http://localhost:8000/v1", "shopping_admin": "http://localhost:8000/v1", "gitlab": "http://localhost:8000/v1", "reddit": "http://localhost:8000/v1"}'
case "$SERVER" in
  s5090|r4090) PORTS=8000; export WA_SITE_ACTOR_URLS=$ONE_URL ;;   # one TP-2 server for every stream
  a3090|b3090) PORTS=8000,8002 ;;                                   # launch_skill.py default: shopping+reddit :8000, admin+gitlab :8002
  *) echo "unknown server $SERVER" >&2; exit 2 ;;
esac
export WA_SERVER=$SERVER
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
arm_args() {  # stage (wa_* / alf_*) -> run_skill arguments of its arm
  local rule=${1#*_}; local mask=${rule#*_}; rule=${rule%%_*}
  case $rule in ema) echo -n "--accum ema " ;; wmean) echo -n "--accum action_wmean " ;; esac
  case $mask in me0) echo "--mask_eps 0" ;; me0.1) echo "--mask_eps 0.1" ;; nomask) echo "--no_mask" ;; esac
}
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

restore_all() {  # every (set, site) of this server from the baseline image, then check_login (resets the claim)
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

wa_stage() {  # $1 = wa_<rule>_<mask>
  local stage=$1 extra; extra=$(arm_args "$1")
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
      --out "$WA_OUT/$slot" -- "${WA_COMMON[@]}" $extra >> "$LOGS/${stage}_$slot.log" 2>&1 &
    pids+=($!)
    say "$stage: launched $slot (set $set: $sites) [$extra], log $LOGS/${stage}_$slot.log"
  done < <(slots)
  wait "${pids[@]}"
  "$PY" tools/tm_status.py --server "$SERVER" --done "$stage" && say "$stage complete" \
    || { say "$stage INCOMPLETE (a launcher gave up; see $LOGS/${stage}_*.log); queue stops"; return 1; }
}

alf_stage() {  # $1 = alf_<rule>_<mask>
  local stage=$1
  if "$PY" tools/tm_status.py --server "$SERVER" --done "$stage"; then say "$stage already complete"; return 0; fi
  say "$stage: ALFWorld streams of $ASSIGN [$(arm_args "$stage")], log $LOGS/alf_launch.log"
  "$ALF_PY" experiments/alfworld_skill_sd/launch_alf.py --server "$SERVER" --assign "$ASSIGN" --out "$ALF_OUT" \
    --arms "$stage" >> "$LOGS/alf_launch.log" 2>&1
  "$PY" tools/tm_status.py --server "$SERVER" --done "$stage" && say "$stage complete" \
    || { say "$stage INCOMPLETE (see $LOGS/alf_launch.log); queue stops"; return 1; }
}

case "$PHASE" in
stop_em)  # queue first (so it starts nothing new), then launchers (so they restart nothing), then streams
  for pat in "tools/em[.]sh $SERVER queue" "launch_skill[.]py|launch_alf[.]py" "run_skill_web[.]py|alfworld_skill_sd/run_skill[.]py"; do
    pids=$(pgrep -f "$pat" | grep -vx "$$" | tr '\n' ' ')
    [ -n "$pids" ] && { say "stop: $pat -> $pids"; kill $pids 2>/dev/null; sleep 5; kill -9 $pids 2>/dev/null; }
  done
  sleep 2
  left=$(pgrep -af "tools/em[.]sh|launch_skill[.]py|launch_alf[.]py|run_skill_web[.]py|run_skill[.]py" | grep -v pgrep)
  [ -z "$left" ] && say "environment-memory runs stopped on $SERVER" || { say "still running:"; echo "$left"; exit 1; }
  [ -f logs/em/queue.log ] && echo "[$(date -u -d '+9 hours' '+%F %T') KST] stopped by user request (GUIDE_TM.md)" >> logs/em/queue.log
  exit 0 ;;
check)
  bad=0
  ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  python3 tools/make_tm_assignment.py --check && ok "assignment $ASSIGN" || no "$ASSIGN differs from tools/make_tm_assignment.py"
  say "this server: WebArena $(slots | awk '{printf "%s(%s) ", $1, $3}')| ALFWorld $(python3 -c "import json; d=json.load(open('$ASSIGN'))['servers']['$SERVER']; print(d['n_games'], 'games,', len(d['streams']), 'streams')")"
  [ -x "$PY" ] && "$PY" -c "import browsergym.webarena, playwright" 2>/dev/null && ok "venv $PY" || no "venv $PY missing (bash tools/tm.sh $SERVER setup_wa)"
  [ -x "$ALF_PY" ] && "$ALF_PY" -c "import alfworld, textworld" 2>/dev/null && ok "ALFWorld venv $ALF_PY" \
    || no "ALFWorld venv $ALF_PY missing (bash tools/tm.sh $SERVER setup_alf)"
  "$ALF_PY" experiments/alfworld_skill_sd/test_rules.py > "$LOGS/check_tests.log" 2>&1 && "$PY" experiments/webarena_skill_sd/test_offline.py >> "$LOGS/check_tests.log" 2>&1 \
    && ok "rule checks (ema, wmean)" || no "rule checks failed ($LOGS/check_tests.log)"
  n=$(python3 -c "import json,os; v=json.load(open('experiments/alfworld_skill_sd/data/alfworld_valid_unseen_134.json'))['splits']['valid_unseen']; print(sum(os.path.exists(os.path.join('$ALFWORLD_DATA', r['gamefile'])) for r in v))")
  [ "$n" = 134 ] && [ -f "$ALFWORLD_DATA/logic/alfred.pddl" ] && ok "ALFWORLD_DATA=$ALFWORLD_DATA (134 games)" || no "ALFWORLD_DATA=$ALFWORLD_DATA has $n/134 games"
  [ -f "$RESTORE" ] && [ -f "$(dirname "$RESTORE")/host/host_restore_connection.json" ] && [ -x "$RESTORE_PY" ] && ok "restore tool" \
    || no "restore tool, its connection file or RESTORE_PY missing ($RESTORE, $RESTORE_PY)"
  for p in ${PORTS//,/ }; do curl -sf "localhost:$p/v1/models" > /dev/null && ok "vLLM :$p up" || say "warn vLLM :$p down (serve phase)"; done
  grep -m1 -h "Initializing a V1 LLM engine" logs/vllm_8000.log 2>/dev/null | grep -o "(v[0-9.]*)\|dtype=[a-z0-9.]*" | tr '\n' ' '; echo
  pgrep -af "tools/em[.]sh|launch_skill[.]py|run_skill_web[.]py|launch_alf[.]py|run_skill[.]py|run_v1_K3|run_v2" | grep -v pgrep \
    && no "other experiment processes (above; bash tools/tm.sh $SERVER stop_em)" || ok "no other experiment processes"
  while read -r slot set sites; do
    for site in ${sites//,/ }; do c=$(curl -s -o /dev/null -m 10 -w '%{http_code}' "$(site_url "$set" "$site")")
      case $c in 200|302) ok "$slot $site up" ;; *) say "down $slot $site ($c): restored by the queue" ;; esac; done
  done < <(slots)
  first=$(slots | head -1); "$RESTORE_PY" "$RESTORE" "$(echo "$first" | awk '{print $3}' | cut -d, -f1)" --set "$(echo "$first" | awk '{print $2}')" \
    > "$LOGS/check_restore.log" 2>&1 && ok "restore connection (plan only)" || no "restore connection failed ($LOGS/check_restore.log)"
  df -h / | tail -1 | awk '{print "disk / free " $4}'; free -g | awk '/Mem:/{print "RAM available " $7 " GB"}'
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"
  exit $bad ;;
setup_wa)
  [ -x "$PY" ] || uv venv "$REPO/.venv" --python 3.11.9 || exit 1
  uv pip install --python "$PY" -r env/requirements_webarena.txt || exit 1
  "$PY" -m playwright install --with-deps chromium || "$PY" -m playwright install chromium || exit 1
  mkdir -p ~/nltk_data && cp -rn env/nltk_data/* ~/nltk_data/
  "$PY" experiments/webarena_skill_sd/test_offline.py ;;
setup_alf)
  [ -x "$ALF_PY" ] || uv venv "$REPO/.venv_alf" --python 3.11.9 || exit 1
  uv pip install --python "$ALF_PY" -r env/requirements_alfworld.txt || exit 1
  "$ALF_PY" -c "from importlib.metadata import version as v; print('alfworld', v('alfworld'), 'textworld', v('textworld'), 'openai', v('openai'))"
  "$ALF_PY" experiments/alfworld_skill_sd/test_rules.py ;;
serve)
  if [ "$PORTS" = 8000 ]; then bash tools/start_vllm_5090.sh; else bash tools/start_vllm.sh; fi || exit 1
  "$PY" tools/check_llm.py --ports "$PORTS" --long ;;
restore)
  pgrep -f "launch_skill[.]py" > /dev/null && { say "a WebArena launcher is running: not restoring"; exit 1; }
  restore_all ;;
smoke)
  read -r slot set sites < <(slots | head -1); site=${sites%%,*}
  task=$(python3 -c "import json; print(json.load(open('$ASSIGN'))['slots']['$slot']['$site'][0])")
  url=$(python3 -c "import json,os; d={'shopping':'8000','reddit':'8000','shopping_admin':'8002','gitlab':'8002'}; u=json.loads(os.environ.get('WA_SITE_ACTOR_URLS','{}')); print(u.get('$site', 'http://localhost:'+d['$site']+'/v1'))")
  rm -rf experiments/webarena_skill_sd/runs/smoke_tm experiments/alfworld_skill_sd/runs/smoke_tm
  say "smoke 1/2: WebArena $site task $task x 2 trials on set $set, EMA me0 ($url); the queue restores the set before stage 1"
  ACTOR_URL=$url "$PY" experiments/webarena_skill_sd/run_skill_web.py --site "$site" --site_set "$set" --task_ids "$task" --trials 2 \
    --skip_restore_check --out experiments/webarena_skill_sd/runs/smoke_tm "${WA_COMMON[@]}" --accum ema --mask_eps 0 > "$LOGS/smoke_wa.log" 2>&1
  say "smoke 2/2: ALFWorld game 21 x 2 trials, EMA me0"
  "$ALF_PY" experiments/alfworld_skill_sd/run_skill.py --task_ids 21 --trials 2 --port 8000 \
    --out experiments/alfworld_skill_sd/runs/smoke_tm --mode proposed --no_state_retrieval --k 5 --seed_llm --accum ema --mask_eps 0 \
    > "$LOGS/smoke_alf.log" 2>&1
  "$PY" - "$SERVER" <<'EOF'
import glob, json, sys
ok = True
wa = sorted(glob.glob('experiments/webarena_skill_sd/runs/smoke_tm/skill_nostate_K5_ema_b1_l0.5_me0_seed/*/results/*.json'))
alf = sorted(glob.glob('experiments/alfworld_skill_sd/runs/smoke_tm/valid_unseen/proposed_label_ema_b1_l0.5_me0_W2_nostate_K5_seed/*/results/*.json'))
for label, files in (('WA ', wa), ('ALF', alf)):
    for f in files:
        j = json.load(open(f)); c = j['counters']
        ncand = max((len(s['candidates']) for s in j['steps']), default=0)
        print(f"{label} trial {j.get('trial', j.get('repeat'))} status={j.get('status')} steps={len(j['steps'])} accum={j['accum']} "
              f"lam={j.get('lam')} mask_eps={j.get('mask_eps')} k={j.get('k')} max_candidates={ncand} seed_llm={j.get('seed_llm')} "
              f"env_memory={j.get('env_memory', False)} teacher_calls={c.get('n_teacher_calls')} server={j.get('server')}")
    ok &= (len(files) == 2 and all(json.load(open(f)).get('server') == sys.argv[1] and json.load(open(f))['accum'] == 'ema'
                                   and json.load(open(f)).get('mask_eps') == 0.0 and not json.load(open(f)).get('env_memory')
                                   for f in files))
print('SMOKE PASSED' if ok else 'SMOKE FAILED')
EOF
  ;;
run)
  if pgrep -f "tools/tm[.]sh $SERVER queue" > /dev/null; then say "queue already running"; exit 0; fi
  nohup bash tools/tm.sh "$SERVER" queue >> "$LOGS/queue.log" 2>&1 &
  say "queue started (log $LOGS/queue.log)"; sleep 5; tail -n 3 "$LOGS/queue.log" ;;
queue)
  say "queue start on $SERVER ($(git rev-parse --short HEAD)): WebArena $(slots | awk '{printf "%s ", $1}')| ALFWorld $(python3 -c "import json; print(json.load(open('$ASSIGN'))['servers']['$SERVER']['n_games'])") games"
  for stage in $("$PY" tools/tm_status.py --print_stages); do
    case $stage in wa_*) wa_stage "$stage" || exit 1 ;; alf_*) alf_stage "$stage" || exit 1 ;; esac
  done
  say "QUEUE DONE $SERVER" ;;
status)
  "$PY" tools/tm_status.py --server "$SERVER" ;;
pack)
  "$PY" tools/tm_status.py --server "$SERVER" | tail -n 2
  mkdir -p results
  tar -czf "results/tm_wa__${SERVER}.tar.gz" -C "$WA_OUT" $(slots | awk '{print $1}')
  tar -czf "results/tm_alf__${SERVER}.tar.gz" --exclude=streams -C "$(dirname "$ALF_OUT")" "$SERVER"
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "host: $(hostname)"; echo "git: $(git rev-parse HEAD)"
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
    grep -m1 -h "Initializing a V1 LLM engine" logs/vllm_8000.log 2>/dev/null | grep -o "(v[0-9.]*)\|dtype=[a-z0-9.]*" | tr '\n' ' '; echo
    "$PY" -c "from importlib.metadata import version as v; print('browsergym', v('browsergym-core'), 'playwright', v('playwright'))"
    "$ALF_PY" -c "from importlib.metadata import version as v; print('alfworld', v('alfworld'), 'textworld', v('textworld'))"
  } > "results/tm__${SERVER}.ENV.txt"
  ls -la results/tm_*__"${SERVER}".* results/tm__"${SERVER}".ENV.txt
  git add "results/tm_wa__${SERVER}.tar.gz" "results/tm_alf__${SERVER}.tar.gz" "results/tm__${SERVER}.ENV.txt"
  git commit -m "Task-memory EMA/wmean results: $SERVER" && say "committed; now: git pull --rebase && git push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
