#!/usr/bin/env bash
# Environment-shown reward on ALFWorld (GUIDE_ER.md, specification_env_reward.md): arms A (self-teacher), B (beta 1),
# C (beta 2), D (constant penalty) on the same records; trial 1 of every arm = trial 1 of the old self-teacher run.
#   bash tools/er.sh <a3090|r4090> check             # changes nothing
#   bash tools/er.sh <server> smoke                  # one game, trial 2 x 4 steps, rules A, B, D at once (not results)
#   bash tools/er.sh <server> run A                  # stage 1, in the background, then pack + commit (resumable)
#   bash tools/er.sh <server> gate                   # one server, after both A packs are pulled: assign/er_gate.json
#   bash tools/er.sh <server> run BCD                # stage 2 (needs assign/er_gate.json with passed = true)
#   bash tools/er.sh <server> status
#   bash tools/er.sh <server> pack <A|BCD>           # results/er_alf_<A|BCD>__<server>.tar.gz (+ .ENV.txt), commit
set -uo pipefail
main() {
SERVER=${1:?server: a3090 | r4090}
PHASE=${2:?phase: check | smoke | run | queue | gate | status | pack}
STAGE=${3:-}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
ALF_PY=${ALF_PY:-$REPO/.venv_alf/bin/python}
export ALFWORLD_DATA=${ALFWORLD_DATA:-/workspace/alfworld_data}
export WA_SERVER=$SERVER
ASSIGN=assign/er.json
GATE=assign/er_gate.json
OUT=experiments/alfworld_skill_sd/runs/er/$SERVER
SMOKE=experiments/alfworld_skill_sd/runs/smoke_er
LOGS=logs/er; mkdir -p "$LOGS"
case "$SERVER" in a3090) PORTS="8000 8002" ;; r4090) PORTS=8000 ;; *) echo "unknown server $SERVER" >&2; exit 2 ;; esac
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
gate_get() { python3 -c "import json; d=json.load(open('$GATE')); print($1)" 2>/dev/null; }
set_stage() {  # ARMS, C_ARGS for $STAGE
  C_ARGS=()
  case "$STAGE" in
    A) ARMS=alf_er_st ;;
    BCD) [ "$(gate_get "d['passed']")" = True ] || { say "no $GATE with passed = true (stage 1 not decided, or stop)"; exit 1; }
         ARMS=$(gate_get "','.join(d['arms'])"); C_ARGS=(--penalty_c "$(gate_get "d['penalty_c']")") ;;
    *) echo "stage: A | BCD" >&2; exit 2 ;;
  esac
}
tags() { python3 - "$ALF_PY" "$ARMS" "${C_ARGS[@]}" <<'EOF'
import subprocess, sys
sys.path.insert(0, 'experiments/alfworld_skill_sd')
from launch_alf import ARMS, tag_of
for a in sys.argv[2].split(','):
    print(tag_of(sys.argv[1], list(dict(ARMS)[a]) + (sys.argv[3:] if a == 'alf_er_pen' else [])))
EOF
}
n_done() { local t n=0; for t in $(tags); do n=$((n + $(find "$OUT/valid_unseen/$t" -name 'task_*_run_*.json' 2>/dev/null | wc -l))); done; echo "$n"; }
n_all() { echo $(( $(python3 -c "import json; print(json.load(open('$ASSIGN'))['servers']['$SERVER']['n_games'])") * 5 * $(tags | wc -l) )); }

case "$PHASE" in
check)
  bad=0
  ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  python3 tools/make_er_assignment.py --check && ok "assignment $ASSIGN" || no "$ASSIGN differs from tools/make_er_assignment.py"
  [ -x "$ALF_PY" ] && "$ALF_PY" -c "import alfworld, textworld" 2>/dev/null && ok "ALFWorld venv" || no "ALFWorld venv $ALF_PY missing (bash tools/tm.sh $SERVER setup_alf)"
  "$ALF_PY" experiments/alfworld_skill_sd/test_rules.py > "$LOGS/check_tests.log" 2>&1 && "$ALF_PY" experiments/test_env_reward.py >> "$LOGS/check_tests.log" 2>&1 \
    && ok "offline checks" || no "offline checks failed ($LOGS/check_tests.log)"
  n=$(python3 -c "import json,os; v=json.load(open('experiments/alfworld_skill_sd/data/alfworld_valid_unseen_134.json'))['splits']['valid_unseen']; print(sum(os.path.exists(os.path.join('$ALFWORLD_DATA', r['gamefile'])) for r in v))")
  [ "$n" = 134 ] && ok "ALFWORLD_DATA (134 games)" || no "ALFWORLD_DATA=$ALFWORLD_DATA has $n/134 games"
  for p in $PORTS; do
    m=$(curl -sf "localhost:$p/v1/models" | python3 -c "import json,sys; d=json.load(sys.stdin)['data'][0]; print(d['id'], d.get('max_model_len'))" 2>/dev/null)
    v=$(curl -sf "localhost:$p/version" | python3 -c "import json,sys; print(json.load(sys.stdin).get('version'))" 2>/dev/null)
    [ "$m" = "qwen3-32b 16384" ] && [ "$v" = 0.9.2 ] && ok "vLLM :$p ($m, $v)" || no "vLLM :$p is '$m' '$v', not 'qwen3-32b 16384' 0.9.2 (bash tools/tm.sh $SERVER serve)"
  done
  pgrep -af "launch_[a]lf[.]py|alfworld_skill_sd/[r]un_skill[.]py|launch_[s]kill[.]py|run_[s]kill_web[.]py|launch_[t]ext[.]py|run_[t]ext[.]py|run_[r]oute[.]py|launch_[t]gb[.]py|run_[b]aseline_text[.]py" \
    && no "other experiment processes (above)" || ok "no other experiment processes"
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"
  exit $bad ;;
smoke)
  rm -rf "$SMOKE"
  read -r game port < <(python3 -c "import json; s=json.load(open('$ASSIGN'))['servers']['$SERVER']['streams'][0]; print(s['tasks'][0], s['port'])")
  say "smoke: game $game, trial 2 x 4 steps after the copied trial 1, rules self_teacher, env_reward, penalty at once, scored twice (:$port)"
  "$ALF_PY" tools/er_seed_trial1.py --server "$SERVER" --out "$SMOKE" --arms alf_er_st,alf_er_b1,alf_er_pen --penalty_c 1 || exit 1
  for r in "self_teacher" "env_reward" "penalty --penalty_c 1.0"; do
    # shellcheck disable=SC2086
    "$ALF_PY" -u experiments/alfworld_skill_sd/run_skill.py --task_ids "$game" --trials 2 --port "$port" --out "$SMOKE" --mode records \
      --k 5 --seed_llm --rescore --max_steps 4 --rule $r > "$LOGS/smoke_${r%% *}.log" 2>&1 &
  done; wait
  python3 - "$SERVER" "$SMOKE" "$game" <<'EOF'
import glob, json, sys
srv, root, game = sys.argv[1:4]
ok, noise, env = True, [], []
am = lambda v: max(range(len(v)), key=lambda i: v[i])
files = sorted(glob.glob(f'{root}/valid_unseen/*/*/results/task_{int(game):04d}_run_02.json'))
for f in files:
    j = json.load(open(f)); S = j['steps']
    good = j['mode'] == 'records' and j['server'] == srv and j['k'] == 5 and j['skills'] == [] and all(
        len(x['log_p']) == len(x['log_f']) == len(x['log_f0']) == len(x['tried']) and x['n_records'] > 0
        and x['chosen'] == am(x['scores']) for x in S)
    if j['rule'] == 'self_teacher':
        good &= all(x['chosen'] == am(x['log_f']) for x in S)
    for x in S:
        for a, b in zip((x['log_p'], x['log_f'], x['log_f0']), x['again']):
            noise += [abs(p - q) for p, q in zip(a, b)]
        if any(x['tried']):
            env += [abs(p - q) for p, q in zip(x['log_f'], x['log_f0'])]
    print(f"{j['rule']}: steps={len(S)} records={S[0]['n_records']} score_calls={j['counters']['n_score_calls']} "
          f"steps_with_f0={sum(any(x['tried']) for x in S)} floor={j['counters']['n_label_floor']} {'ok' if good else 'BAD'}")
    ok &= good
noise.sort(); env.sort()
q = lambda v, p: v[int(p * (len(v) - 1))] if v else float('nan')
print(f'same prompt scored twice, |difference|: median {q(noise, .5):.4f}, 90% {q(noise, .9):.4f}, max {q(noise, 1):.4f}; '
      f'|r_env|: median {q(env, .5):.4f}, 90% {q(env, .9):.4f}')
print('SMOKE PASSED' if ok and len(files) == 3 else 'SMOKE FAILED')
EOF
  ;;
run)
  set_stage
  if pgrep -f "tools/er[.]sh $SERVER queue" > /dev/null; then say "queue already running"; exit 0; fi
  nohup bash tools/er.sh "$SERVER" queue "$STAGE" >> "$LOGS/queue.log" 2>&1 &
  say "stage $STAGE started (log $LOGS/queue.log)"; sleep 8; tail -n 3 "$LOGS/queue.log" ;;
queue)
  set_stage
  say "stage $STAGE on $SERVER ($(git rev-parse --short HEAD)): $ARMS ${C_ARGS[*]}"
  "$ALF_PY" tools/er_seed_trial1.py --server "$SERVER" --arms "$ARMS" "${C_ARGS[@]}" || { say "trial 1 copy FAILED"; exit 1; }
  "$ALF_PY" experiments/alfworld_skill_sd/launch_alf.py --server "$SERVER" --assign "$ASSIGN" --out "$OUT" --arms "$ARMS" "${C_ARGS[@]}" \
    >> "$LOGS/alf_launch_$STAGE.log" 2>&1
  "$ALF_PY" tools/er_seed_trial1.py --server "$SERVER" --arms "$ARMS" "${C_ARGS[@]}" --check || { say "trial 1 changed: not packed"; exit 1; }
  if [ "$(n_done)" = "$(n_all)" ]; then say "STAGE $STAGE COMPLETE $SERVER"; bash tools/er.sh "$SERVER" pack "$STAGE"
  else say "STAGE $STAGE INCOMPLETE $SERVER ($(n_done)/$(n_all)), see $LOGS/alf_launch_$STAGE.log"; exit 1; fi ;;
gate)
  [ -f "$GATE" ] && { say "$GATE exists already:"; cat "$GATE"; exit 1; }
  python3 tools/er_analyze.py gate | tee "$LOGS/gate.txt"
  [ -f "$GATE" ] || { say "no decision written"; exit 1; }
  say "commit and push $GATE; then on both servers: bash tools/er.sh <server> run BCD (if passed)" ;;
status)
  python3 tools/er_analyze.py status --server "$SERVER"
  pgrep -f "tools/er[.]sh $SERVER queue" > /dev/null && say "queue running" || say "queue not running"
  tail -n 2 "$LOGS/queue.log" 2>/dev/null
  grep -h "gave up\|INCOMPLETE\|restart" "$LOGS"/alf_launch_*.log 2>/dev/null | tail -5 ;;
pack)
  set_stage
  [ "$(n_done)" = "$(n_all)" ] || { say "not complete ($(n_done)/$(n_all))"; exit 1; }
  mkdir -p results; name=er_alf_${STAGE}__${SERVER}
  # shellcheck disable=SC2046
  tar -czf "results/$name.tar.gz" -C "$(dirname "$OUT")" $(tags | sed "s#^#$SERVER/valid_unseen/#")
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "host: $(hostname)"; echo "git: $(git rev-parse HEAD)"
    echo "arms: $ARMS ${C_ARGS[*]} ($(n_done) trials)"; nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
  } > "results/$name.ENV.txt"
  ls -la "results/$name".*
  git add "results/$name.tar.gz" "results/$name.ENV.txt"
  git commit -q -m "ALFWorld environment-shown reward, stage $STAGE results: $SERVER" -- "results/$name.tar.gz" "results/$name.ENV.txt" \
    && say "committed; now: git pull --rebase && git push" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
exit
}
main "$@"
