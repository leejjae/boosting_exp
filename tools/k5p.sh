#!/usr/bin/env bash
# K5 proposed (skill_nostate_K5_seed) on three servers: this server's share, phase by phase. GUIDE_K5_proposed.md.
#
#   bash tools/k5p.sh <s5090|a3090|b3090> check     # changes nothing: code, envs, GPUs, LLM, sites, disk/RAM, restore link
#   bash tools/k5p.sh <server> serve                # vLLM (3090: two TP-2 servers :8000/:8002, s5090: one TP-2 server :8000)
#   bash tools/k5p.sh <server> restore              # restore every (set, site) of this server's slots + check_login
#   bash tools/k5p.sh <server> smoke                # 1 read-only task x 2 trials on set a (not part of the results)
#   bash tools/k5p.sh <server> launch               # one launcher per slot (set), in the background
#   bash tools/k5p.sh <server> status               # progress, success so far, ETA (KST)
#   bash tools/k5p.sh <server> pack                 # results/skill_nostate_K5_seed__<server>.tar.gz + commit
set -uo pipefail
SERVER=${1:?server: s5090 | a3090 | b3090}
PHASE=${2:?phase: check | serve | restore | smoke | launch | status | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv/bin/python}
RESTORE_PY=${RESTORE_PY:-/workspace/venvs/webarena/bin/python}
RESTORE=${RESTORE:-/workspace/boosting/third_party/jitrl/experiments/webarena_sd/site_restore.py}
ASSIGN=assign/k5_proposed.json
ARM=skill_nostate_K5_seed
RUN_ARGS=(--no_state_retrieval --k 5 --seed_llm)
OUT=experiments/webarena_skill_sd/runs/k5p
LOGS=logs/k5p; mkdir -p "$LOGS"
case "$SERVER" in
  s5090) PORTS=8000; export WA_SITE_ACTOR_URLS='{"shopping": "http://localhost:8000/v1", "shopping_admin": "http://localhost:8000/v1", "gitlab": "http://localhost:8000/v1", "reddit": "http://localhost:8000/v1"}' ;;
  a3090|b3090) PORTS=8000,8002 ;;  # launch_skill.py default: shopping + reddit -> :8000, shopping_admin + gitlab -> :8002
  *) echo "unknown server $SERVER" >&2; exit 2 ;;
esac
export WA_SERVER=$SERVER
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }

# this server's slots: "<slot> <set> <site,site,...>" per line
slots() {
  python3 - "$ASSIGN" "$SERVER" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
for name, sites in d['slots'].items():
    if name.split('-')[0] == sys.argv[2]:
        print(name, name.split('-')[1], ','.join(s for s, ids in sites.items() if ids))
EOF
}

http() { curl -s -o /dev/null -m 10 -w '%{http_code}' "$1"; }
site_url() {  # set site -> URL that answers 200/302 when the site is up
  local off; case $1 in a) off=0 ;; b) off=10000 ;; c) off=20000 ;; esac
  case $2 in shopping) echo "http://172.17.0.1:$((7770 + off))/" ;; shopping_admin) echo "http://172.17.0.1:$((7780 + off))/admin" ;;
             gitlab) echo "http://172.17.0.1:$((8023 + off))/users/sign_in" ;; reddit) echo "http://172.17.0.1:$((9999 + off))/" ;; esac
}

case "$PHASE" in
check)
  bad=0
  ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  python3 tools/make_assignment.py --check > /dev/null 2>&1 && ok "assignment $ASSIGN" || no "assignment file differs from tools/make_assignment.py"
  [ -x "$PY" ] && "$PY" -c "import browsergym.webarena, playwright" 2>/dev/null && ok "venv $PY" || no "venv $PY missing (GUIDE §3)"
  [ -x "$RESTORE_PY" ] && ok "restore python $RESTORE_PY" || no "restore python $RESTORE_PY missing"
  [ -f "$RESTORE" ] && [ -f "$(dirname "$RESTORE")/host/host_restore_connection.json" ] && ok "restore tool $RESTORE" \
    || no "restore tool or its host/host_restore_connection.json missing"
  ip -4 addr show docker0 2>/dev/null | grep -q 172.17.0.1 && ok "docker0 172.17.0.1" || say "warn docker0 not visible here (fine inside a container if the sites answer below)"
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  if curl -sf localhost:8000/v1/models > /dev/null; then ok "vLLM :8000 up (GPU max used ${used} MiB)"
  elif [ "${used:-0}" -gt 2000 ]; then no "GPU memory in use (${used} MiB) but no vLLM on :8000: another job is on the GPUs"
  else ok "GPUs free"; fi
  pgrep -af "run_v1_K3|run_v2|ver1/|ver2/|launch_skill[.]py|run_skill_web[.]py" | grep -v pgrep && no "other experiment processes running (above)" || ok "no other experiment processes"
  while read -r slot set sites; do
    for site in ${sites//,/ }; do
      c=$(http "$(site_url "$set" "$site")")
      case $c in 200|302) ok "$slot $site up ($c)" ;; *) say "down $slot $site ($c): the restore phase creates/restores it" ;; esac
    done
  done < <(slots)
  df -h / | tail -1 | awk '{print "disk / free " $4}'; free -g | awk '/Mem:/{print "RAM available " $7 " GB"}'
  "$RESTORE_PY" "$RESTORE" reddit --set a > "$LOGS/check_restore.log" 2>&1 && ok "restore connection (plan only, see $LOGS/check_restore.log)" \
    || no "restore connection failed ($LOGS/check_restore.log)"
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"
  exit $bad ;;
serve)
  if [ "$SERVER" = s5090 ]; then bash tools/start_vllm_5090.sh; else bash tools/start_vllm.sh; fi || exit 1
  "$PY" tools/check_llm.py --ports "$PORTS" --long ;;
restore)
  # every (set, site) of this server, 4 at a time; jitrl site_restore.py restores from the baseline image (creating the
  # container if missing), verifies row counts, HTTP and login. Then check_login.py records the set for the launcher.
  slots | while read -r slot set sites; do for site in ${sites//,/ }; do echo "$set $site"; done; done \
    | xargs -P 4 -L 1 bash -c 'echo "restore $1 set $0 ..."; "'"$RESTORE_PY"'" "'"$RESTORE"'" "$1" --set "$0" --execute \
        > "'"$LOGS"'/restore_$0_$1.log" 2>&1 && echo "restored $1 set $0" || echo "RESTORE FAILED $1 set $0 (see '"$LOGS"'/restore_$0_$1.log)"'
  bad=0
  while read -r slot set sites; do
    "$PY" experiments/webarena_baselines/check_login.py --set "$set" --sites "$sites" --host_checked_by jitrl_site_restore \
      2>&1 | tee "$LOGS/check_login_$set.log" | tail -n 6
    [ "${PIPESTATUS[0]}" = 0 ] || bad=1
  done < <(slots)
  [ $bad = 0 ] && say "RESTORE PASSED" || say "RESTORE FAILED (see $LOGS)"
  exit $bad ;;
smoke)
  # gitlab task 39 is read-only navigation: the site state does not change, so no restore is needed afterwards
  url=$(echo "${WA_SITE_ACTOR_URLS:-{\}}" | python3 -c "import json,sys; print(json.load(sys.stdin).get('gitlab', 'http://localhost:8002/v1'))")
  say "smoke: gitlab task 39 x 2 trials on set a ($url)"
  ACTOR_URL=$url "$PY" experiments/webarena_skill_sd/run_skill_web.py --site gitlab --site_set a --task_ids 39 --trials 2 \
    --skip_restore_check --out experiments/webarena_skill_sd/runs/smoke_k5p "${RUN_ARGS[@]}" > "$LOGS/smoke.log" 2>&1
  "$PY" - <<'EOF'
import glob, json
fs = sorted(glob.glob('experiments/webarena_skill_sd/runs/smoke_k5p/skill_nostate_K5_seed/gitlab/results/*.json'))
for f in fs:
    j = json.load(open(f)); c = j['counters']
    print(f"trial {j['trial']} status={j['status']} end={j['end_reason']} steps={j['n_steps']} success={j['success']} "
          f"teacher_calls={c.get('n_teacher_calls')} mask_events={c.get('n_mask_events')} skills={len(j.get('skills') or [])} "
          f"server={j.get('server')}")
ok = len(fs) == 2 and all(json.load(open(f))['status'] == 'complete' for f in fs)
print('SMOKE PASSED' if ok else 'SMOKE FAILED')
EOF
  ;;
launch)
  while read -r slot set sites; do
    if pgrep -f "launch_skill[.]py --site_set $set .*--slot $slot" > /dev/null; then say "$slot already running"; continue; fi
    nohup "$PY" experiments/webarena_skill_sd/launch_skill.py --site_set "$set" --assign "$ASSIGN" --slot "$slot" \
      --out "$OUT/$slot" -- "${RUN_ARGS[@]}" >> "$LOGS/launch_$slot.log" 2>&1 &
    say "launched $slot (set $set: $sites), log $LOGS/launch_$slot.log"
  done < <(slots)
  sleep 90; tail -n 2 "$LOGS"/launch_"$SERVER"-*.log ;;
status)
  "$PY" tools/k5p_status.py --server "$SERVER" ;;
pack)
  "$PY" tools/k5p_status.py --server "$SERVER" | tail -n 3
  mkdir -p results
  dirs=$(slots | awk '{print $1}')
  tar -czf "results/${ARM}__${SERVER}.tar.gz" -C "$OUT" $dirs
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "host: $(hostname)"; echo "git: $(git rev-parse HEAD)"
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
    grep -m1 -h "Initializing a V1 LLM engine" logs/vllm_8000.log 2>/dev/null | grep -o "(v[0-9.]*)\|dtype=[a-z0-9.]*" | tr '\n' ' '; echo
    "$PY" -c "import browsergym.core, playwright; from importlib.metadata import version as v; print('browsergym', v('browsergym-core'), 'playwright', v('playwright'))"
  } > "results/${ARM}__${SERVER}.ENV.txt"
  ls -la "results/${ARM}__${SERVER}".*
  git add "results/${ARM}__${SERVER}.tar.gz" "results/${ARM}__${SERVER}.ENV.txt"
  git commit -m "K5 proposed results: $SERVER" && say "committed; now: git pull --rebase && git push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
