#!/usr/bin/env bash
# Environment-memory runs (GUIDE_EM.md, specification_memory.md): this server's environments, six stages in order.
#   wa_me0 -> alf_me0 -> wa_me0.1 -> alf_me0.1 -> wa_nomask -> alf_nomask   (stages with no environment here: skipped)
# Environments and servers: assign/em.json. One environment = one stream (all its tasks in order) per arm.
#
#   bash tools/em.sh <s5090|a3090|b3090|r4090> check      # changes nothing
#   bash tools/em.sh <server> setup_wa                    # .venv for WebArena (new server only; r4090)
#   bash tools/em.sh <server> setup_alf                   # .venv_alf (ALFWorld server only; s5090)
#   bash tools/em.sh <server> serve                       # vLLM (same model arguments as K5 / R_k)
#   bash tools/em.sh <server> restore                     # restore this server's WebArena sites on set a + check_login
#   bash tools/em.sh <server> smoke                       # 3 tasks x 1 trial per benchmark, wmean me0 + env memory
#   bash tools/em.sh <server> run                         # the queue, in the background (resumable: run it again)
#   bash tools/em.sh <server> status
#   bash tools/em.sh <server> pack                        # results/em_{wa,alf}__<server>.tar.gz (+ .ENV.txt), commit
set -uo pipefail
SERVER=${1:?server: s5090 | a3090 | b3090 | r4090}
PHASE=${2:?phase: check | setup_wa | setup_alf | serve | restore | smoke | run | queue | status | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv/bin/python}
ALF_PY=${ALF_PY:-$REPO/.venv_alf/bin/python}
RESTORE_PY=${RESTORE_PY:-/workspace/venvs/webarena/bin/python}
RESTORE=${RESTORE:-/workspace/boosting/third_party/jitrl/experiments/webarena_sd/site_restore.py}
export ALFWORLD_DATA=${ALFWORLD_DATA:-/workspace/alfworld_data}
WA_COMMON=(--no_state_retrieval --k 5 --seed_llm --accum action_wmean --env_memory)
WA_OUT=experiments/webarena_skill_sd/runs/em/$SERVER
ALF_OUT=experiments/alfworld_skill_sd/runs/em/$SERVER
LOGS=logs/em; mkdir -p "$LOGS"
ONE_URL='{"shopping": "http://localhost:8000/v1", "shopping_admin": "http://localhost:8000/v1", "gitlab": "http://localhost:8000/v1", "reddit": "http://localhost:8000/v1"}'
case "$SERVER" in
  s5090|r4090) PORTS=8000; export WA_SITE_ACTOR_URLS=$ONE_URL ;;   # one TP-2 server for every stream
  a3090|b3090) PORTS=8000,8002 ;;                                   # launch_skill.py default: shopping+reddit :8000, admin+gitlab :8002
  *) echo "unknown server $SERVER" >&2; exit 2 ;;
esac
export WA_SERVER=$SERVER
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
field() { python3 -c "import json,sys; v=json.load(open('assign/em.json'))['servers']['$SERVER']['$1']; print(','.join(v) if isinstance(v, list) else (v or ''))"; }
WA_SITES=$(field wa_sites); WA_SET=$(field wa_set); ALF_ROOMS=$(field alf_rooms)
arm_args() { case $1 in *_me0) echo "--mask_eps 0" ;; *_me0.1) echo "--mask_eps 0.1" ;; *_nomask) echo "--no_mask" ;; esac; }
alf_arm() { case $1 in alf_me0) echo alf_wmean_me0 ;; alf_me0.1) echo alf_wmean_me0.1 ;; alf_nomask) echo alf_wmean_nomask ;; esac; }
site_url() {
  local off; case $1 in a) off=0 ;; b) off=10000 ;; c) off=20000 ;; esac
  case $2 in shopping) echo "http://172.17.0.1:$((7770 + off))/" ;; shopping_admin) echo "http://172.17.0.1:$((7780 + off))/admin" ;;
             gitlab) echo "http://172.17.0.1:$((8023 + off))/users/sign_in" ;; reddit) echo "http://172.17.0.1:$((9999 + off))/" ;; esac
}

restore_all() {  # every site of this server on its set from the baseline image, then check_login (resets the claim)
  local bad=0
  for site in ${WA_SITES//,/ }; do echo "$site"; done \
    | xargs -P 4 -I{} bash -c 'echo "restore {} set '"$WA_SET"' ..."; "'"$RESTORE_PY"'" "'"$RESTORE"'" {} --set '"$WA_SET"' --execute \
        > "'"$LOGS"'/restore_'"$WA_SET"'_{}.log" 2>&1 && echo "restored {} set '"$WA_SET"'" || echo "RESTORE FAILED {} set '"$WA_SET"' (see '"$LOGS"'/restore_'"$WA_SET"'_{}.log)"'
  "$PY" experiments/webarena_baselines/check_login.py --set "$WA_SET" --sites "$WA_SITES" --host_checked_by jitrl_site_restore \
    > "$LOGS/check_login_$WA_SET.log" 2>&1 || bad=1
  tail -n 2 "$LOGS/check_login_$WA_SET.log"
  return $bad
}

wa_stage() {  # $1 = wa_me0 | wa_me0.1 | wa_nomask
  local stage=$1
  if "$PY" tools/em_status.py --server "$SERVER" --done "$stage"; then say "$stage already complete"; return 0; fi
  if "$PY" tools/em_status.py --server "$SERVER" --started "$stage"; then
    say "$stage resumes (trials exist): no restore"
  else
    say "$stage: restoring set $WA_SET ($WA_SITES)"
    restore_all || { say "$stage: RESTORE FAILED (see $LOGS); queue stops"; return 1; }
  fi
  say "$stage: launching set $WA_SET ($WA_SITES), log $LOGS/$stage.log"
  "$PY" experiments/webarena_skill_sd/launch_skill.py --site_set "$WA_SET" --sites "$WA_SITES" --out "$WA_OUT" \
    -- "${WA_COMMON[@]}" $(arm_args "$stage") >> "$LOGS/$stage.log" 2>&1
  "$PY" tools/em_status.py --server "$SERVER" --done "$stage" && say "$stage complete" \
    || { say "$stage INCOMPLETE (a stream gave up; see $LOGS/$stage.log); queue stops"; return 1; }
}

alf_stage() {  # $1 = alf_me0 | alf_me0.1 | alf_nomask
  local stage=$1
  if "$PY" tools/em_status.py --server "$SERVER" --done "$stage"; then say "$stage already complete"; return 0; fi
  say "$stage: rooms $ALF_ROOMS, log $LOGS/$stage.log"
  "$ALF_PY" experiments/alfworld_skill_sd/launch_alf.py --server "$SERVER" --env_memory --arms "$(alf_arm "$stage")" \
    --out "$ALF_OUT" >> "$LOGS/$stage.log" 2>&1
  "$PY" tools/em_status.py --server "$SERVER" --done "$stage" && say "$stage complete" \
    || { say "$stage INCOMPLETE (see $LOGS/$stage.log); queue stops"; return 1; }
}

case "$PHASE" in
check)
  bad=0
  ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  say "server $SERVER: WebArena set ${WA_SET:--} sites ${WA_SITES:--} | ALFWorld rooms ${ALF_ROOMS:--}"
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  [ -x "$PY" ] && "$PY" -c "import openai" 2>/dev/null && ok "venv $PY" || no "venv $PY missing (bash tools/em.sh $SERVER setup_wa)"
  "$PY" experiments/test_env_memory.py --rules_only > "$LOGS/check_tests.log" 2>&1 && ok "environment-memory rule checks" \
    || no "experiments/test_env_memory.py failed ($LOGS/check_tests.log)"
  if [ -n "$WA_SITES" ]; then
    "$PY" -c "import browsergym.webarena, playwright" 2>/dev/null && ok "WebArena packages" || no "browsergym/playwright missing in $PY"
    [ -f "$RESTORE" ] && [ -f "$(dirname "$RESTORE")/host/host_restore_connection.json" ] && [ -x "$RESTORE_PY" ] && ok "restore tool" \
      || no "restore tool, its connection file or RESTORE_PY missing ($RESTORE, $RESTORE_PY)"
    for site in ${WA_SITES//,/ }; do c=$(curl -s -o /dev/null -m 10 -w '%{http_code}' "$(site_url "$WA_SET" "$site")")
      case $c in 200|302) ok "set $WA_SET $site up" ;; *) say "down set $WA_SET $site ($c): bash tools/em.sh $SERVER restore" ;; esac; done
    "$RESTORE_PY" "$RESTORE" "${WA_SITES%%,*}" --set "$WA_SET" > "$LOGS/check_restore.log" 2>&1 && ok "restore connection (plan only)" \
      || no "restore connection failed ($LOGS/check_restore.log)"
  fi
  if [ -n "$ALF_ROOMS" ]; then
    [ -x "$ALF_PY" ] && "$ALF_PY" -c "import alfworld, textworld" 2>/dev/null && ok "ALFWorld venv $ALF_PY" \
      || no "ALFWorld venv $ALF_PY missing (bash tools/em.sh $SERVER setup_alf)"
    n=$(python3 -c "import json,os; v=json.load(open('experiments/alfworld_skill_sd/data/alfworld_valid_unseen_134.json'))['splits']['valid_unseen']; print(sum(os.path.exists(os.path.join('$ALFWORLD_DATA', r['gamefile'])) for r in v))")
    [ "$n" = 134 ] && ok "ALFWORLD_DATA=$ALFWORLD_DATA (134 games)" || no "ALFWORLD_DATA=$ALFWORLD_DATA has $n/134 games"
  fi
  for p in ${PORTS//,/ }; do curl -sf "localhost:$p/v1/models" > /dev/null && ok "vLLM :$p up" || say "warn vLLM :$p down (serve phase)"; done
  grep -m1 -h "Initializing a V1 LLM engine" logs/vllm_8000.log 2>/dev/null | grep -o "(v[0-9.]*)\|dtype=[a-z0-9.]*" | tr '\n' ' '; echo
  pgrep -af "launch_skill[.]py|run_skill_web[.]py|launch_alf[.]py|run_skill[.]py|run_v1_K3|run_v2" | grep -v pgrep && no "other experiment processes (above)" || ok "no other experiment processes"
  df -h / | tail -1 | awk '{print "disk / free " $4}'; free -g | awk '/Mem:/{print "RAM available " $7 " GB"}'
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"
  exit $bad ;;
setup_wa)
  [ -x "$PY" ] || uv venv "$REPO/.venv" --python 3.11.9 || exit 1
  uv pip install --python "$PY" -r env/requirements_webarena.txt || exit 1
  "$PY" -m playwright install --with-deps chromium || "$PY" -m playwright install chromium || exit 1
  mkdir -p ~/nltk_data && cp -rn env/nltk_data/* ~/nltk_data/
  "$PY" experiments/webarena_skill_sd/test_offline.py && "$PY" experiments/test_env_memory.py ;;
setup_alf)
  [ -x "$ALF_PY" ] || uv venv "$REPO/.venv_alf" --python 3.11.9 || exit 1
  uv pip install --python "$ALF_PY" -r env/requirements_alfworld.txt || exit 1
  "$ALF_PY" -c "from importlib.metadata import version as v; print('alfworld', v('alfworld'), 'textworld', v('textworld'), 'openai', v('openai'))"
  "$ALF_PY" experiments/alfworld_skill_sd/test_rules.py ;;
serve)
  if [ "$PORTS" = 8000 ]; then bash tools/start_vllm_5090.sh; else bash tools/start_vllm.sh; fi || exit 1
  "$PY" tools/check_llm.py --ports "$PORTS" --long ;;
restore)
  [ -n "$WA_SITES" ] || { say "no WebArena sites on $SERVER"; exit 0; }
  pgrep -f "launch_skill[.]py" > /dev/null && { say "a WebArena launcher is running: not restoring"; exit 1; }
  restore_all ;;
smoke)
  rm -rf experiments/webarena_skill_sd/runs/smoke_em experiments/alfworld_skill_sd/runs/smoke_em
  if [ -n "$WA_SITES" ]; then
    site=${WA_SITES%%,*}
    url=$(python3 -c "import json,os; d={'shopping':'8000','reddit':'8000','shopping_admin':'8002','gitlab':'8002'}; u=json.loads(os.environ.get('WA_SITE_ACTOR_URLS','{}')); print(u.get('$site', 'http://localhost:'+d['$site']+'/v1'))")
    say "smoke WebArena: $site first 3 tasks x 1 trial on set $WA_SET, wmean me0 + env memory ($url); the queue restores the set afterwards"
    ACTOR_URL=$url "$PY" experiments/webarena_skill_sd/run_skill_web.py --site "$site" --site_set "$WA_SET" --limit_tasks 3 --trials 1 \
      --skip_restore_check --out experiments/webarena_skill_sd/runs/smoke_em "${WA_COMMON[@]}" --mask_eps 0 > "$LOGS/smoke_wa.log" 2>&1
  fi
  if [ -n "$ALF_ROOMS" ]; then
    room=living_room; [[ ",$ALF_ROOMS," == *",$room,"* ]] || room=${ALF_ROOMS%%,*}
    say "smoke ALFWorld: $room first 3 games x 1 trial, wmean me0 + env memory"
    "$ALF_PY" experiments/alfworld_skill_sd/run_skill.py --room "$room" --limit_tasks 3 --trials 1 --port 8000 \
      --out experiments/alfworld_skill_sd/runs/smoke_em --mode proposed --no_state_retrieval --k 5 --seed_llm \
      --accum action_wmean --mask_eps 0 --env_memory > "$LOGS/smoke_alf.log" 2>&1
  fi
  "$PY" - "$SERVER" "$WA_SITES" "$ALF_ROOMS" <<'EOF'
import glob, json, sys
server, wa, alf = sys.argv[1], sys.argv[2], sys.argv[3]
ok = True
def show(files, mem_dir, label):
    global ok
    for f in files:
        j = json.load(open(f)); c = j['counters']
        steps = j['steps']
        ncand = max((len(s['candidates']) for s in steps), default=0)
        print(f"{label} task {j.get('task_id', j.get('task_index'))} status={j.get('status')} steps={len(steps)} "
              f"accum={j['accum']} mask_eps={j.get('mask_eps')} k={j.get('k')} max_candidates={ncand} "
              f"seed_llm={j.get('seed_llm')} env_memory={j.get('env_memory')} f0={len(j.get('env_f0') or [])} "
              f"env_calls={c.get('n_env_calls')} env_hit={c.get('n_env_hit')} server={j.get('server')}")
    mem = sorted(glob.glob(f'{mem_dir}/task_*.json'))
    for m in mem:
        lg = json.load(open(m))
        print(f"   envmem after task {lg['task']}: pairs={lg['n_pairs']} eligible={lg['n_eligible']} new={len(lg['new'])} "
              f"verdicts={[e['verdict'] for e in lg['new']]} f0={lg['n_f0']}")
    good = (len(files) == 3 and len(mem) == 3 and all(json.load(open(f)).get('env_memory') and
            json.load(open(f)).get('server') == server and json.load(open(f)).get('mask_eps') == 0.0 for f in files))
    ok &= good
if wa:
    site = wa.split(',')[0]
    d = f'experiments/webarena_skill_sd/runs/smoke_em/skill_nostate_K5_wmean_b1_me0_seed_envmem/{site}'
    show(sorted(glob.glob(f'{d}/results/*.json')), f'{d}/envmem', 'WA ')
if alf:
    d = glob.glob('experiments/alfworld_skill_sd/runs/smoke_em/valid_unseen/proposed_label_wmean_b1_me0_W2_nostate_K5_seed_envmem/*')
    d = d[0] if d else 'missing'
    show(sorted(glob.glob(f'{d}/results/*.json')), f'{d}/envmem', 'ALF')
print('SMOKE PASSED' if ok else 'SMOKE FAILED')
EOF
  ;;
run)
  if pgrep -f "tools/em.sh $SERVER queue" > /dev/null; then say "queue already running"; exit 0; fi
  nohup bash tools/em.sh "$SERVER" queue >> "$LOGS/queue.log" 2>&1 &
  say "queue started (log $LOGS/queue.log)"; sleep 5; tail -n 3 "$LOGS/queue.log" ;;
queue)
  say "queue start on $SERVER ($(git rev-parse --short HEAD)): WebArena ${WA_SITES:--} | ALFWorld ${ALF_ROOMS:--}"
  for stage in $(python3 -c "import json; print(' '.join(json.load(open('assign/em.json'))['stages']))"); do
    if ! "$PY" tools/em_status.py --server "$SERVER" --has "$stage"; then say "$stage: no environment on $SERVER, skipped"; continue; fi
    case $stage in wa_*) wa_stage "$stage" || exit 1 ;; alf_*) alf_stage "$stage" || exit 1 ;; esac
  done
  say "QUEUE DONE $SERVER" ;;
status)
  "$PY" tools/em_status.py --server "$SERVER" ;;
pack)
  "$PY" tools/em_status.py --server "$SERVER" | tail -n 2
  mkdir -p results; files=()
  if [ -n "$WA_SITES" ]; then tar -czf "results/em_wa__${SERVER}.tar.gz" -C "$(dirname "$WA_OUT")" "$SERVER"; files+=("results/em_wa__${SERVER}.tar.gz"); fi
  if [ -n "$ALF_ROOMS" ]; then tar -czf "results/em_alf__${SERVER}.tar.gz" --exclude=streams -C "$(dirname "$ALF_OUT")" "$SERVER"; files+=("results/em_alf__${SERVER}.tar.gz"); fi
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "host: $(hostname)"; echo "git: $(git rev-parse HEAD)"
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
    grep -m1 -h "Initializing a V1 LLM engine" logs/vllm_8000.log 2>/dev/null | grep -o "(v[0-9.]*)\|dtype=[a-z0-9.]*" | tr '\n' ' '; echo
    [ -n "$WA_SITES" ] && "$PY" -c "from importlib.metadata import version as v; print('browsergym', v('browsergym-core'), 'playwright', v('playwright'))"
    [ -n "$ALF_ROOMS" ] && "$ALF_PY" -c "from importlib.metadata import version as v; print('alfworld', v('alfworld'), 'textworld', v('textworld'))"
  } > "results/em__${SERVER}.ENV.txt"
  files+=("results/em__${SERVER}.ENV.txt")
  ls -la "${files[@]}"
  git add "${files[@]}"
  git commit -m "Environment-memory results: $SERVER" && say "committed; now: git pull --rebase && git push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
