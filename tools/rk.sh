#!/usr/bin/env bash
# R_k runs (GUIDE_Rk.md): this server's share of seven stages, run in order by one background queue.
#   1 wa_me0           WebArena-Lite  skill_nostate_K5_wmean_b1_me0_seed     (slots of assign/k5_proposed.json)
#   2 wa_me0.1         WebArena-Lite  skill_nostate_K5_wmean_b1_me0.1_seed
#   3-5 alf_*          ALFWorld valid_unseen action_ema / wmean me0 / wmean me0.1 (games of assign/alf_rk.json)
#   6 wa_nomask        WebArena-Lite  skill_nostate_K5_wmean_b1_nomask_seed  (no switch-off)
#   7 alf_wmean_nomask ALFWorld       proposed_label_wmean_b1_W2_nomask_nostate_K5_seed
#
#   bash tools/rk.sh <s5090|a3090|b3090> check       # changes nothing
#   bash tools/rk.sh <server> setup_alf              # .venv_alf from env/requirements_alfworld.txt
#   bash tools/rk.sh <server> serve                  # vLLM (same as K5)
#   bash tools/rk.sh <server> smoke                  # WebArena gitlab 39 x 2 + ALFWorld game 21 x 2 (not results)
#   bash tools/rk.sh <server> run                    # the queue, in the background (resumable: run it again)
#   bash tools/rk.sh <server> status
#   bash tools/rk.sh <server> pack                   # results/rk_{wa,alf}__<server>.tar.gz (+ .ENV.txt), commit
set -uo pipefail
SERVER=${1:?server: s5090 | a3090 | b3090}
PHASE=${2:?phase: check | setup_alf | serve | smoke | run | queue | status | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv/bin/python}
ALF_PY=${ALF_PY:-$REPO/.venv_alf/bin/python}
RESTORE_PY=${RESTORE_PY:-/workspace/venvs/webarena/bin/python}
RESTORE=${RESTORE:-/workspace/boosting/third_party/jitrl/experiments/webarena_sd/site_restore.py}
export ALFWORLD_DATA=${ALFWORLD_DATA:-/workspace/alfworld_data}
WA_ASSIGN=assign/k5_proposed.json
WA_COMMON=(--no_state_retrieval --k 5 --seed_llm --accum action_wmean)
WA_OUT=experiments/webarena_skill_sd/runs/rk
ALF_OUT=experiments/alfworld_skill_sd/runs/rk
LOGS=logs/rk; mkdir -p "$LOGS"
case "$SERVER" in
  s5090) PORTS=8000; export WA_SITE_ACTOR_URLS='{"shopping": "http://localhost:8000/v1", "shopping_admin": "http://localhost:8000/v1", "gitlab": "http://localhost:8000/v1", "reddit": "http://localhost:8000/v1"}' ;;
  a3090|b3090) PORTS=8000,8002 ;;
  *) echo "unknown server $SERVER" >&2; exit 2 ;;
esac
export WA_SERVER=$SERVER
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
wa_args() { case $1 in wa_me0) echo "--mask_eps 0" ;; wa_me0.1) echo "--mask_eps 0.1" ;; wa_nomask) echo "--no_mask" ;; esac; }

slots() {  # "<slot> <set> <site,site,...>" for this server
  python3 - "$WA_ASSIGN" "$SERVER" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
for name, sites in d['slots'].items():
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

wa_stage() {  # $1 = wa_me0 | wa_me0.1 | wa_nomask
  local stage=$1 extra; extra=$(wa_args "$1")
  if "$PY" tools/rk_status.py --server "$SERVER" --done "$stage"; then say "$stage already complete"; return 0; fi
  if "$PY" tools/rk_status.py --server "$SERVER" --started "$stage"; then
    say "$stage resumes (trials exist): no restore"
  else
    say "$stage: restoring this server's sets"
    restore_all || { say "$stage: RESTORE FAILED (see $LOGS); queue stops"; return 1; }
  fi
  local pids=()
  while read -r slot set sites; do
    "$PY" experiments/webarena_skill_sd/launch_skill.py --site_set "$set" --assign "$WA_ASSIGN" --slot "$slot" \
      --out "$WA_OUT/$slot" -- "${WA_COMMON[@]}" $extra >> "$LOGS/${stage}_$slot.log" 2>&1 &
    pids+=($!)
    say "$stage: launched $slot (set $set: $sites), log $LOGS/${stage}_$slot.log"
  done < <(slots)
  wait "${pids[@]}"
  "$PY" tools/rk_status.py --server "$SERVER" --done "$stage" && say "$stage complete" \
    || { say "$stage INCOMPLETE (a launcher gave up; see $LOGS/${stage}_*.log); queue stops"; return 1; }
}

case "$PHASE" in
check)
  bad=0
  ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  python3 tools/make_assignment.py --check > /dev/null 2>&1 && ok "assignment $WA_ASSIGN" || no "$WA_ASSIGN differs"
  python3 tools/make_alf_assignment.py --check > /dev/null 2>&1 && ok "assignment assign/alf_rk.json" || no "assign/alf_rk.json differs"
  [ -x "$PY" ] && "$PY" -c "import browsergym.webarena, playwright" 2>/dev/null && ok "venv $PY" || no "venv $PY missing"
  [ -x "$ALF_PY" ] && "$ALF_PY" -c "import alfworld, textworld" 2>/dev/null && ok "ALFWorld venv $ALF_PY" \
    || no "ALFWorld venv $ALF_PY missing (bash tools/rk.sh $SERVER setup_alf)"
  n=$(python3 -c "import json,os; v=json.load(open('experiments/alfworld_skill_sd/data/alfworld_valid_unseen_134.json'))['splits']['valid_unseen']; print(sum(os.path.exists(os.path.join('$ALFWORLD_DATA', r['gamefile'])) for r in v))")
  [ "$n" = 134 ] && [ -f "$ALFWORLD_DATA/logic/alfred.pddl" ] && ok "ALFWORLD_DATA=$ALFWORLD_DATA (134 games)" || no "ALFWORLD_DATA=$ALFWORLD_DATA has $n/134 games"
  [ -f "$RESTORE" ] && [ -f "$(dirname "$RESTORE")/host/host_restore_connection.json" ] && ok "restore tool" || no "restore tool or connection missing"
  for p in ${PORTS//,/ }; do curl -sf "localhost:$p/v1/models" > /dev/null && ok "vLLM :$p up" || say "warn vLLM :$p down (serve phase)"; done
  grep -m1 -h "Initializing a V1 LLM engine" logs/vllm_8000.log 2>/dev/null | grep -o "(v[0-9.]*)\|dtype=[a-z0-9.]*" | tr '\n' ' '; echo
  pgrep -af "launch_skill[.]py|run_skill_web[.]py|launch_alf[.]py|run_skill[.]py|run_v1_K3|run_v2" | grep -v pgrep && no "other experiment processes (above)" || ok "no other experiment processes"
  while read -r slot set sites; do
    for site in ${sites//,/ }; do c=$(curl -s -o /dev/null -m 10 -w '%{http_code}' "$(site_url "$set" "$site")")
      case $c in 200|302) ok "$slot $site up" ;; *) say "down $slot $site ($c): restored by the queue" ;; esac; done
  done < <(slots)
  df -h / | tail -1 | awk '{print "disk / free " $4}'; free -g | awk '/Mem:/{print "RAM available " $7 " GB"}'
  "$RESTORE_PY" "$RESTORE" gitlab --set a > "$LOGS/check_restore.log" 2>&1 && ok "restore connection (plan only)" || no "restore connection failed ($LOGS/check_restore.log)"
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"
  exit $bad ;;
setup_alf)
  [ -x "$ALF_PY" ] || uv venv "$REPO/.venv_alf" --python 3.11.9 || exit 1
  uv pip install --python "$ALF_PY" -r env/requirements_alfworld.txt || exit 1
  "$ALF_PY" -c "from importlib.metadata import version as v; print('alfworld', v('alfworld'), 'textworld', v('textworld'), 'openai', v('openai'))"
  "$ALF_PY" experiments/alfworld_skill_sd/test_rules.py ;;
serve)
  if [ "$SERVER" = s5090 ]; then bash tools/start_vllm_5090.sh; else bash tools/start_vllm.sh; fi || exit 1
  "$PY" tools/check_llm.py --ports "$PORTS" --long ;;
smoke)
  url=$(echo "${WA_SITE_ACTOR_URLS:-{\}}" | python3 -c "import json,sys; print(json.load(sys.stdin).get('gitlab', 'http://localhost:8002/v1'))")
  say "smoke 1/2: WebArena gitlab task 39 x 2 trials on set a, wmean me0 ($url)"
  rm -rf experiments/webarena_skill_sd/runs/smoke_rk experiments/alfworld_skill_sd/runs/smoke_rk
  ACTOR_URL=$url "$PY" experiments/webarena_skill_sd/run_skill_web.py --site gitlab --site_set a --task_ids 39 --trials 2 \
    --skip_restore_check --out experiments/webarena_skill_sd/runs/smoke_rk "${WA_COMMON[@]}" --mask_eps 0 > "$LOGS/smoke_wa.log" 2>&1
  say "smoke 2/2: ALFWorld game 21 x 2 trials, action_ema and wmean me0 (K5, seed)"
  for extra in "" "--accum action_wmean --mask_eps 0"; do
    "$ALF_PY" experiments/alfworld_skill_sd/run_skill.py --task_ids 21 --trials 2 --port 8000 \
      --out experiments/alfworld_skill_sd/runs/smoke_rk --mode proposed --no_state_retrieval --k 5 --seed_llm $extra \
      >> "$LOGS/smoke_alf.log" 2>&1
  done
  "$PY" - "$SERVER" <<'EOF'
import glob, json, sys
ok = True
wa = sorted(glob.glob('experiments/webarena_skill_sd/runs/smoke_rk/skill_nostate_K5_wmean_b1_me0_seed/gitlab/results/*.json'))
for f in wa:
    j = json.load(open(f)); c = j['counters']
    print(f"WA  trial {j['trial']} status={j['status']} steps={j['n_steps']} accum={j['accum']} mask_eps={j.get('mask_eps')} "
          f"teacher_calls={c.get('n_teacher_calls')} server={j.get('server')}")
ok &= len(wa) == 2 and all(json.load(open(f))['status'] == 'complete' for f in wa)
for tag in ('proposed_label_action_ema_b1_l0.5_e0.1_W2_nostate_K5_seed', 'proposed_label_wmean_b1_me0_W2_nostate_K5_seed'):
    alf = sorted(glob.glob(f'experiments/alfworld_skill_sd/runs/smoke_rk/valid_unseen/{tag}/*/results/*.json'))
    for f in alf:
        j = json.load(open(f)); c = j['counters']
        ncand = max(len(s['candidates']) for s in j['steps'])
        print(f"ALF {tag[:30]} trial {j['repeat']} steps={len(j['steps'])} max_candidates={ncand} k={j.get('k')} "
              f"seed_llm={j.get('seed_llm')} mask_eps={j.get('mask_eps')} teacher_calls={c.get('n_teacher_calls')} server={j.get('server')}")
    ok &= len(alf) == 2 and all(json.load(open(f)).get('server') == sys.argv[1] for f in alf)
print('SMOKE PASSED' if ok else 'SMOKE FAILED')
EOF
  ;;
run)
  if pgrep -f "tools/rk.sh $SERVER queue" > /dev/null; then say "queue already running"; exit 0; fi
  nohup bash tools/rk.sh "$SERVER" queue >> "$LOGS/queue.log" 2>&1 &
  say "queue started (log $LOGS/queue.log)"; sleep 5; tail -n 3 "$LOGS/queue.log" ;;
queue)
  say "queue start on $SERVER ($(git rev-parse --short HEAD))"
  wa_stage wa_me0 || exit 1
  wa_stage wa_me0.1 || exit 1
  say "ALFWorld stages 3-5 (alf_ema -> alf_wmean_me0 -> alf_wmean_me0.1 per stream)"
  "$ALF_PY" experiments/alfworld_skill_sd/launch_alf.py --server "$SERVER" --arms alf_ema,alf_wmean_me0,alf_wmean_me0.1 \
    >> "$LOGS/alf_launch.log" 2>&1 || { say "ALFWorld stages 3-5 INCOMPLETE (see $LOGS/alf_launch.log)"; exit 1; }
  wa_stage wa_nomask || exit 1
  say "ALFWorld stage 7 (alf_wmean_nomask)"
  "$ALF_PY" experiments/alfworld_skill_sd/launch_alf.py --server "$SERVER" --arms alf_wmean_nomask \
    >> "$LOGS/alf_launch.log" 2>&1 || { say "ALFWorld stage 7 INCOMPLETE (see $LOGS/alf_launch.log)"; exit 1; }
  say "QUEUE DONE $SERVER" ;;
status)
  "$PY" tools/rk_status.py --server "$SERVER" ;;
pack)
  "$PY" tools/rk_status.py --server "$SERVER" | tail -n 2
  mkdir -p results
  tar -czf "results/rk_wa__${SERVER}.tar.gz" -C "$WA_OUT" $(slots | awk '{print $1}')
  tar -czf "results/rk_alf__${SERVER}.tar.gz" --exclude=streams -C "$ALF_OUT" "$SERVER"
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "host: $(hostname)"; echo "git: $(git rev-parse HEAD)"
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
    grep -m1 -h "Initializing a V1 LLM engine" logs/vllm_8000.log 2>/dev/null | grep -o "(v[0-9.]*)\|dtype=[a-z0-9.]*" | tr '\n' ' '; echo
    "$PY" -c "from importlib.metadata import version as v; print('browsergym', v('browsergym-core'), 'playwright', v('playwright'))"
    "$ALF_PY" -c "from importlib.metadata import version as v; print('alfworld', v('alfworld'), 'textworld', v('textworld'))"
  } > "results/rk__${SERVER}.ENV.txt"
  ls -la results/rk_*__"${SERVER}".* results/rk__"${SERVER}".ENV.txt
  git add "results/rk_wa__${SERVER}.tar.gz" "results/rk_alf__${SERVER}.tar.gz" "results/rk__${SERVER}.ENV.txt"
  git commit -m "R_k results: $SERVER" && say "committed; now: git pull --rebase && git push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
