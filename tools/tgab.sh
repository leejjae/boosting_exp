#!/usr/bin/env bash
# Score A / B on 50-episode Jericho (as tools/tgep50.sh): arms and games from assign/tgab.json, both arms on this
# server's games at once, 50 trials each, one game per stream. r4090: Library; s5090: Zork1, Zork3.
#   A = ema_b1.5_l0.5_nomask_sblk_isc2  EMA beta 1.5 lambda 0.5 nomask + score block for every teacher + score-action candidates
#   B = scorew_b1.5_nomask_isc2         score-weighted teachers (accum score_w) beta 1.5 nomask + the same candidates
# Results in experiments/textgame_skill_sd/runs/tgab/<server>; vLLM :8000 as tools/tg.sh serve.
#   bash tools/tgab.sh <server> check    # changes nothing
#   bash tools/tgab.sh <server> smoke    # Library, both arms, 2 trials x 12 steps (:8000)
#   bash tools/tgab.sh <server> run      # in the background: both arms, then pack (resumable: run it again)
#   bash tools/tgab.sh <server> status
#   bash tools/tgab.sh <server> pack     # results/tgab_jer__<server>.tar.gz (+ .ENV.txt), commit (run does it at the end)
set -uo pipefail
SERVER=${1:?server: r4090 | s5090}
PHASE=${2:?phase: check | smoke | run | all | status | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv_tg/bin/python}
ASSIGN=assign/tgab.json
OUT=experiments/textgame_skill_sd/runs/tgab
LOGS=logs/tgab; mkdir -p "$LOGS"
export TG_SERVER=$SERVER
QPAT="tools/tgab[.]sh $SERVER all"
read -r -a ARMS < <(python3 -c "import json; print(' '.join(json.load(open('$ASSIGN'))['arms']))") || exit 1
TRIALS=$(python3 -c "import json; print(json.load(open('$ASSIGN'))['trials'])")
GAMES=$(python3 -c "import json; d=json.load(open('$ASSIGN'))['servers']['$SERVER']['jericho']; print(' '.join(g for s in d['streams'] for g in s['games']))") \
  || { echo "no assignment for $SERVER in $ASSIGN" >&2; exit 2; }
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }

count() {  # "<done> <total>" and one line per arm and game
  "$PY" - "$SERVER" "$ASSIGN" "$OUT" <<'EOF'
import json, subprocess, sys
from pathlib import Path
srv, assign, out = sys.argv[1:4]
A = json.load(open(assign)); a = A['servers'][srv]
sys.path.insert(0, 'experiments/textgame_skill_sd')
from launch_text import ARMS, COMMON
plan = json.load(open('experiments/textgame_skill_sd/data/jericho_10.json'))
game = {t['index']: t['game'] for t in plan['tasks']}
tasks = [t for s in a['jericho']['streams'] for t in s['tasks']]
n = total = 0; lines = []
for arm in A['arms']:
    tag = subprocess.run([sys.executable, 'experiments/textgame_skill_sd/run_text.py', '--bench', 'jericho', '--task_ids',
                          '0', *COMMON, *ARMS[arm], '--print_tag'], capture_output=True, text=True,
                         check=True).stdout.strip().splitlines()[-1]
    d = Path(out) / srv / 'jericho' / tag
    for t in tasks:
        k = sum((d / game[t] / 'results' / f'task_{t:04d}_run_{i:02d}.json').exists() for i in range(1, A['trials'] + 1))
        n += k; total += A['trials']
        lines.append(f'  {arm} {game[t]}: {k}/{A["trials"]}')
print(n, total)
print('\n'.join(lines))
EOF
}

case "$PHASE" in
check)
  bad=0
  ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  say "this server: arms ${ARMS[*]}, Jericho $GAMES x $TRIALS trials"
  [ -x "$PY" ] && "$PY" -c "import jericho, spacy; spacy.load('en_core_web_sm')" 2>/dev/null && ok "venv $PY" || no "venv $PY missing (tg.sh setup)"
  ROMS=${JERICHO_ROMS:-/workspace/jericho_roms}
  for g in $GAMES; do [ -f "$ROMS/$g.z5" ] && ok "ROM $ROMS/$g.z5" || no "ROM $ROMS/$g.z5 missing"; done
  if curl -sf "localhost:8000/v1/models" > /dev/null; then
    m=$(curl -s localhost:8000/v1/models | python3 -c "import json,sys; d=json.load(sys.stdin)['data'][0]; print(d['id'], d.get('max_model_len'))")
    v=$(curl -s localhost:8000/version | python3 -c "import json,sys; print(json.load(sys.stdin).get('version'))" 2>/dev/null)
    [ "$m" = "qwen3-32b 16384" ] && [ "$v" = "0.9.2" ] && ok "vLLM :8000 up ($m, vLLM $v)" \
      || no "vLLM :8000 is '$m' vLLM $v, not 'qwen3-32b 16384' vLLM 0.9.2 (tools/tg.sh serve)"
  else no "vLLM :8000 down (bash tools/tg.sh $SERVER serve)"; fi
  pgrep -af "tools/[t]m[.]sh|launch_skill[.]py|run_skill_web[.]py|launch_alf[.]py|alfworld_skill_sd/run_skill[.]py|launch_text[.]py|run_text[.]py|launch_tgb[.]py|run_baseline_text[.]py" \
    && no "other experiment processes (above)" || ok "no other experiment processes"
  nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader | tr '\n' ' '; echo
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"
  exit $bad ;;
smoke)
  rm -rf experiments/textgame_skill_sd/runs/smoke_tgab
  say "smoke: Library (task 3) x 2 trials x 12 steps, both arms at once (:8000)"
  for arm in "${ARMS[@]}"; do
    # shellcheck disable=SC2046
    "$PY" experiments/textgame_skill_sd/run_text.py --bench jericho --task_ids 3 --trials 2 --max_steps 12 --port 8000 \
      --out experiments/textgame_skill_sd/runs/smoke_tgab --mode proposed --no_state_retrieval --k 5 --seed_llm \
      $("$PY" -c "import sys; sys.path.insert(0, 'experiments/textgame_skill_sd'); from launch_text import ARMS; print(' '.join(ARMS['$arm']))") \
      > "$LOGS/smoke_$arm.log" 2>&1 &
  done
  wait
  grep -h COMMITTED "$LOGS"/smoke_*.log
  "$PY" - "$SERVER" <<'EOF'
import glob, json, sys
sys.path[:0] = ['experiments/alfworld_skill_sd', 'experiments/alfworld_skill_sd/ALFWorld', 'experiments/textgame_skill_sd', 'experiments']
from agent_text import score_union, score_block_text
srv = sys.argv[1]
ok = True
for tag, acc in (('proposed_label_ema_b1.5_l0.5_W2_nomask_nostate_K5_seed_sblk_isc2', 'ema'),
                 ('proposed_label_scorew_b1.5_W2_nomask_nostate_K5_seed_isc2', 'score_w')):
    files = sorted(glob.glob(f'experiments/textgame_skill_sd/runs/smoke_tgab/jericho/{tag}/*/results/*.json'))
    good = len(files) == 2
    for f in files:
        j = json.load(open(f)); c = j['counters']
        lam = 0.5 if acc == 'ema' else 1.0  # one teacher: EMA R = lam r1, score_w R = r1
        rr = [abs(R - lam * r) < 1e-9 for s in j['steps'] if list(s['r']) == ['1'] for R, r in zip(s['R'], s['r']['1'])]
        print(f"{acc} trial {j['repeat']} steps={len(j['steps'])} score={j['score']} beta={j['beta']} lam={j['lam']} "
              f"score_block={j['score_block']} inject_score={j['inject_score']} events={[(e['a'], e['r']) for e in j['score_events']]} "
              f"weights={j['teacher_weights']} R=lam*r1 on {sum(rr)}/{len(rr)} teacher_calls={c['n_teacher_calls']} "
              f"score_injected={c['n_score_injected']}/{c['n_score_injected_chosen']} server={j['server']}")
        good &= (j['server'] == srv and j['accum'] == acc and j['use_mask'] is False and j['beta'] == 1.5
                 and j['inject_score'] == 2 and j['score_block'] == (acc == 'ema') and j['score_in_skills'] is False
                 and all(rr) and (j['repeat'] == 1 or len(rr) > 0)
                 and (acc == 'ema' or j['repeat'] == 1 or j['teacher_weights'] == {'1': 1.0}))
        if j['repeat'] == 1 and acc == 'ema':
            ev = {1: j['score_events']}
            print('  score block trial 2 would read:\n' + (score_block_text(score_union(ev, {1: j['score']}), 1, 1, {1: j['score']}) or '  (trial 1 scored nothing)'))
    ok &= good
print('SMOKE PASSED' if ok else 'SMOKE FAILED')
EOF
  ;;
run)
  if pgrep -f "$QPAT" > /dev/null; then say "already running"; exit 0; fi
  nohup bash tools/tgab.sh "$SERVER" all >> "$LOGS/queue.log" 2>&1 &
  say "started (log $LOGS/queue.log)"; sleep 5; tail -n 4 "$LOGS/queue.log" ;;
all)
  say "start on $SERVER ($(git rev-parse --short HEAD)), arms ${ARMS[*]}, $GAMES x $TRIALS trials"
  for arm in "${ARMS[@]}"; do
    "$PY" experiments/textgame_skill_sd/launch_text.py --server "$SERVER" --bench jericho --arm "$arm" \
      --assign "$ASSIGN" --out "$OUT" --trials "$TRIALS" >> "$LOGS/jer_$arm.log" 2>&1 &
  done
  wait
  read -r n total < <(count | head -1)
  if [ "$n" = "$total" ]; then
    say "COMPLETE $SERVER ($n/$total)"
    bash tools/tgab.sh "$SERVER" pack && { git pull --rebase && git push && say "pushed" || say "push failed: push from VS Code"; }
  else say "INCOMPLETE $SERVER ($n/$total), see $LOGS/jer_*.log"; exit 1; fi ;;
status)
  out=$(count); read -r n total <<< "$(head -1 <<< "$out")"
  state=waiting; pgrep -f "$QPAT" > /dev/null && state=running; [ "$n" = "$total" ] && state=done
  say "score A/B Jericho on $SERVER: $n/$total $state"
  tail -n +2 <<< "$out"
  grep -h "gave up\|INCOMPLETE\|restart" "$LOGS"/*.log 2>/dev/null | tail -3 ;;
pack)
  read -r n total < <(count | head -1)
  [ "$n" = "$total" ] || { say "not complete ($n/$total)"; exit 1; }
  mkdir -p results
  tar -czf "results/tgab_jer__${SERVER}.tar.gz" -C "$OUT" "$SERVER/jericho"
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "host: $(hostname)"; echo "git: $(git rev-parse HEAD)"
    echo "arms: ${ARMS[*]}; games: $GAMES; $n/$total trials"
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
    grep -m1 -h "Initializing a V1 LLM engine" logs/vllm_8000.log 2>/dev/null | grep -o "(v[0-9.]*)\|dtype=[a-z0-9.]*" | tr '\n' ' '; echo
    "$PY" -c "from importlib.metadata import version as v; print('jericho', v('jericho'))"
  } > "results/tgab__${SERVER}.ENV.txt"
  ls -la "results/tgab_jer__${SERVER}.tar.gz" "results/tgab__${SERVER}.ENV.txt"
  git add "results/tgab_jer__${SERVER}.tar.gz" "results/tgab__${SERVER}.ENV.txt"
  git commit -m "Text-game Jericho 50 episodes, score A/B ($GAMES) results: $SERVER" && say "committed" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
