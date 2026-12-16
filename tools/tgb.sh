#!/usr/bin/env bash
# Text-game baselines (GUIDE_TGB.md): st_all (self-teacher), ReAct, Reflexion, AWM, ACE, JitRL on Jericho (10 games)
# and ScienceWorld (271 tasks), the protocol of GUIDE_TG.md. One background queue per server (assign/tgb.json) waits
# until this server's text-game queue (tools/tg.sh) is complete, then runs the arms in this order, Jericho and
# ScienceWorld of an arm at the same time:  st_all -> react -> reflexion -> awm -> ace -> jitrl
#
#   bash tools/tgb.sh <s5090|a3090|r4090> check   # changes nothing
#   bash tools/tgb.sh <server> smoke              # every arm, 2 trials x 8 steps, Jericho + ScienceWorld (~10 min)
#   bash tools/tgb.sh <server> run                # the queue, in the background (resumable: run it again)
#   bash tools/tgb.sh <server> status
#   bash tools/tgb.sh <server> pack               # results/tgb_{jer,sci}__<server>.tar.gz (+ .ENV.txt), commit
# TGB_NO_WAIT=1 bash tools/tgb.sh <server> run    # start without waiting for tools/tg.sh (only if TG is not to be run)
set -uo pipefail
SERVER=${1:?server: s5090 | a3090 | r4090}
PHASE=${2:?phase: check | smoke | run | queue | status | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv_tg/bin/python}
export JERICHO_ROMS=${JERICHO_ROMS:-/workspace/jericho_roms}
ASSIGN=assign/tgb.json
OUT=experiments/textgame_skill_sd/runs/tgb
SMOKE=experiments/textgame_skill_sd/runs/smoke_tgb
LOGS=logs/tgb; mkdir -p "$LOGS"
case "$SERVER" in
  s5090|r4090) PORTS=8000 ;;
  a3090) PORTS=8000,8002 ;;
  *) echo "unknown server $SERVER (text-game runs: s5090, a3090, r4090)" >&2; exit 2 ;;
esac
export TG_SERVER=$SERVER
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }

part() {  # $1 = jer | sci, $2 = arm: one launcher, returns 0 when that part is complete
  local b=$1 arm=$2 bench
  case $b in jer) bench=jericho ;; sci) bench=sciworld ;; esac
  if "$PY" tools/tgb_status.py --server "$SERVER" --done "${b}_${arm}"; then say "${b}_${arm} already complete"; return 0; fi
  say "${b}_${arm}: $bench streams of $ASSIGN, log $LOGS/${b}_${arm}.log"
  "$PY" experiments/textgame_skill_sd/launch_tgb.py --server "$SERVER" --bench "$bench" --arm "$arm" \
    --assign "$ASSIGN" >> "$LOGS/${b}_${arm}.log" 2>&1
  "$PY" tools/tgb_status.py --server "$SERVER" --done "${b}_${arm}" && say "${b}_${arm} complete" \
    || { say "${b}_${arm} INCOMPLETE (see $LOGS/${b}_${arm}.log)"; return 1; }
}

case "$PHASE" in
check)
  bad=0
  ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  python3 tools/make_tgb_assignment.py --check && ok "assignment $ASSIGN" || no "$ASSIGN differs from tools/make_tgb_assignment.py"
  say "this server: $(python3 -c "import json; d=json.load(open('$ASSIGN'))['servers']['$SERVER']; print('per-task arms: ScienceWorld', d['task']['sciworld']['n_tasks'], 'tasks | per-group arms:', len(d['group']['sciworld']['streams']), 'types,', d['group']['sciworld']['n_tasks'], 'tasks | Jericho games', [s['tasks'][0] for s in d['task']['jericho']['streams']])")"
  java -version > /dev/null 2>&1 && ok "java" || no "java missing (bash tools/tg.sh $SERVER setup)"
  [ -x "$PY" ] && "$PY" -c "import jericho, scienceworld" 2>/dev/null && ok "venv $PY" || no "venv $PY missing (bash tools/tg.sh $SERVER setup)"
  "$PY" experiments/textgame_skill_sd/test_text.py > "$LOGS/check_tests.log" 2>&1 \
    && "$PY" experiments/textgame_skill_sd/test_baselines_text.py >> "$LOGS/check_tests.log" 2>&1 \
    && ok "offline checks (adapters, baselines)" || no "offline checks failed ($LOGS/check_tests.log)"
  for p in ${PORTS//,/ }; do curl -sf "localhost:$p/v1/models" > /dev/null && ok "vLLM :$p up" || no "vLLM :$p down (bash tools/tg.sh $SERVER serve)"; done
  say "text-game queue (tools/tg.sh) on this server: $("$PY" tools/tg_status.py --server "$SERVER" | tail -n 1)$(pgrep -f "tools/tg[.]sh $SERVER queue" > /dev/null && echo ', queue running')"
  pgrep -f "tools/tgb[.]sh $SERVER queue" > /dev/null && say "note: the baseline queue is already running"
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"
  exit $bad ;;
smoke)
  rm -rf "$SMOKE"
  JER=$(python3 -c "import json; print(json.load(open('$ASSIGN'))['servers']['$SERVER']['task']['jericho']['streams'][0]['tasks'][0])")
  SCI=$(python3 -c "import json; print(json.load(open('$ASSIGN'))['servers']['$SERVER']['task']['sciworld']['streams'][0]['tasks'][0])")
  say "smoke: Jericho task $JER, ScienceWorld task $SCI; 6 arms x 2 benchmarks, 2 trials x 8 steps each, in parallel (:8000)"
  for arm in st_all react reflexion awm ace jitrl; do
    for spec in "jericho $JER" "sciworld $SCI"; do set -- $spec
      if [ $arm = st_all ]; then
        cmd=("$PY" experiments/textgame_skill_sd/run_text.py --mode st_all --no_state_retrieval --k 5 --seed_llm)
      else
        cmd=("$PY" experiments/textgame_skill_sd/run_baseline_text.py --method $arm)
      fi
      "${cmd[@]}" --bench "$1" --task_ids "$2" --trials 2 --max_steps 8 --port 8000 --out "$SMOKE" \
        > "$LOGS/smoke_${arm}_$1.log" 2>&1 &
    done
  done
  wait
  grep -h "COMMITTED\|Traceback\|Error" "$LOGS"/smoke_*.log | cut -c1-220
  "$PY" - "$SERVER" "$SMOKE" <<'EOF'
import glob, json, sys
server, smoke = sys.argv[1], sys.argv[2]
ok = True
for bench in ('jericho', 'sciworld'):
    for arm, tag in (('st_all', 'st_all_label_W2_nostate_K5_seed'), ('react', 'react'), ('reflexion', 'reflexion'),
                     ('awm', 'awm'), ('ace', 'ace'), ('jitrl', 'jitrl')):
        fs = sorted(glob.glob(f'{smoke}/{bench}/{tag}/*/results/*.json'))
        rs = [json.load(open(f)) for f in fs]
        good = len(rs) == 2 and all(r['server'] == server for r in rs)
        note = ''
        if good:
            t1, t2 = rs
            c1, c2 = t1['counters'], t2['counters']
            if arm == 'st_all':
                good = t2['mode'] == 'st_all' and (not t1['skills'] or c2['n_teacher_calls'] > 0)
                note = f"f_1={len(t1['skills'])} teacher_calls(t2)={c2['n_teacher_calls']}"
            elif arm == 'react':
                n = len(t1['steps']) + len(t2['steps'])
                fails = c1['n_parse_failures'] + c2['n_parse_failures']
                good = fails <= 0.1 * n
                note = f'parse failures {fails}/{n}'
            elif arm == 'reflexion':
                j = t1['method_log']['judge']['judged_success']
                good = t1['guide_used'] == '' and (bool(t2['guide_used']) == (not j))
                note = f"judged(t1)={j} guide(t2)={len(t2['guide_used'])} chars"
            elif arm == 'awm':
                ind = t1['method_log']['induced']
                good = t1['guide_used'] == '' and (bool(t2['guide_used']) == bool(ind))
                note = f"judged(t1)={t1['method_log']['judge']['judged_success']} induced={bool(ind)} guide(t2)={len(t2['guide_used'])} chars"
            elif arm == 'ace':
                ops = t1['method_log']['operations']
                good = t1['guide_used'] == '' and (bool(t2['guide_used']) == bool(ops))
                note = f"ops(t1)={len(ops)} guide(t2)={len(t2['guide_used'])} chars"
            elif arm == 'jitrl':
                good = t1['method_log'].get('stored') is True and c2['n_steps_with_retrieval'] > 0
                note = (f"stored(t1)={t1['method_log'].get('stored')} retrieval steps(t2)={c2['n_steps_with_retrieval']} "
                        f"changed(t2)={c2['n_jitrl_changed']} memory={t2['method_log'].get('memory_steps')}")
            if arm != 'react' and arm != 'st_all':
                good &= t1['actor'] != 'react' and all('proposal_raw' in s for s in t1['steps'])
        print(f"{'ok  ' if good else 'FAIL'} {bench:8s} {arm:9s} files={len(rs)} {note}")
        ok &= good
print('SMOKE PASSED' if ok else 'SMOKE FAILED')
EOF
  ;;
run)
  if pgrep -f "tools/tgb[.]sh $SERVER queue" > /dev/null; then say "queue already running"; exit 0; fi
  nohup bash tools/tgb.sh "$SERVER" queue >> "$LOGS/queue.log" 2>&1 &
  say "queue started (log $LOGS/queue.log)"; sleep 5; tail -n 3 "$LOGS/queue.log" ;;
queue)
  say "queue start on $SERVER ($(git rev-parse --short HEAD))"
  if [ "${TGB_NO_WAIT:-0}" != 1 ]; then
    while ! "$PY" tools/tg_status.py --server "$SERVER" | grep -q "^COMPLETE"; do
      if ! pgrep -f "tools/tg[.]sh $SERVER queue" > /dev/null; then
        say "the text-game queue is not running and not complete; waiting anyway (start it: bash tools/tg.sh $SERVER run)"
      fi
      sleep 600
    done
    say "text-game queue complete; starting the baselines"
  fi
  for arm in $("$PY" tools/tgb_status.py --print_stages); do
    part jer "$arm" & pj=$!
    part sci "$arm" & ps=$!
    wait $pj; rj=$?; wait $ps; rs=$?
    [ $rj = 0 ] && [ $rs = 0 ] || { say "$arm INCOMPLETE; queue stops"; exit 1; }
  done
  say "QUEUE DONE $SERVER" ;;
status)
  "$PY" tools/tgb_status.py --server "$SERVER"
  grep -h "gave up\|INCOMPLETE" "$LOGS"/*.log 2>/dev/null | tail -3 ;;
pack)
  "$PY" tools/tgb_status.py --server "$SERVER" | tail -n 2
  mkdir -p results
  for b in jericho sciworld; do
    tar -czf "results/tgb_${b:0:3}__${SERVER}.tar.gz" -C "$OUT" "$SERVER/$b"
  done
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "host: $(hostname)"; echo "git: $(git rev-parse HEAD)"
    "$PY" tools/tgb_status.py --server "$SERVER" | tail -n 1
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
    "$PY" -c "from importlib.metadata import version as v; print('jericho', v('jericho'), 'scienceworld', v('scienceworld'))"
  } > "results/tgb__${SERVER}.ENV.txt"
  ls -la results/tgb_*__"${SERVER}".* results/tgb__"${SERVER}".ENV.txt
  git add "results/tgb_jer__${SERVER}.tar.gz" "results/tgb_sci__${SERVER}.tar.gz" "results/tgb__${SERVER}.ENV.txt"
  git commit -m "Text-game baselines (st_all, ReAct, Reflexion, AWM, ACE, JitRL) results: $SERVER" && say "committed; now: git pull --rebase && git push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
