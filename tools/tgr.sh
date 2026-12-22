#!/usr/bin/env bash
# Route pilot on 50-episode Jericho (GUIDE_TGR.md): the streams of assign/tgr.json for this server, all at once, one
# (arm, game) per stream, 50 trials each. Episode 1 of every stream is the tgab arm A episode 1 of that game (taken from
# results/tgab_jer__*.tar.gz). Runner: experiments/textgame_skill_sd/run_route.py (run_text.py unchanged).
# Results in experiments/textgame_skill_sd/runs/tgr/<server>; vLLM :8000 as tools/tg.sh serve.
#   bash tools/tgr.sh <server> check    # changes nothing
#   bash tools/tgr.sh <server> smoke    # Zork3, each arm of this server, episode 2 x 12 steps (:8000)
#   bash tools/tgr.sh <server> run      # in the background: all streams, then pack (resumable: run it again)
#   bash tools/tgr.sh <server> status
#   bash tools/tgr.sh <server> pack     # results/tgr_jer__<server>.tar.gz (+ .ENV.txt), commit (run does it at the end)
set -uo pipefail
SERVER=${1:?server: r4090 | a3090}
PHASE=${2:?phase: check | smoke | run | all | status | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv_tg/bin/python}
ASSIGN=assign/tgr.json
OUT=experiments/textgame_skill_sd/runs/tgr
SMOKE=experiments/textgame_skill_sd/runs/smoke_tgr
LOGS=logs/tgr; mkdir -p "$LOGS"
export TG_SERVER=$SERVER
unset JR_DEBUG
QPAT="tools/tgr[.]sh $SERVER all"
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }

# one line per stream of this server: <arm> <task> <game> <variant> <tag> [flags ...]
STREAMS=$(python3 - "$SERVER" "$ASSIGN" 2> /dev/null <<'EOF'
import json, sys
srv, assign = sys.argv[1:3]
A = json.load(open(assign))
game = {t['index']: t['game'] for t in json.load(open('experiments/textgame_skill_sd/data/jericho_10.json'))['tasks']}
for arm, t in A['servers'][srv]['streams']:
    a = A['arms'][arm]
    print(arm, t, game[t], a['variant'], a['tag'], *a['flags'])
EOF
) || { echo "no assignment for $SERVER in $ASSIGN (s5090 was started by hand, see GUIDE_TGR.md)" >&2; exit 2; }
TRIALS=$(python3 -c "import json; print(json.load(open('$ASSIGN'))['trials'])")
GAMES=$(awk '{print $3}' <<< "$STREAMS" | sort -u | tr '\n' ' ')

seed() {  # seed <out root> <task> <game> <tag>: episode 1 = the tgab arm A episode 1 of that game
  local f d; f=$(printf 'task_%04d_run_01.json' "$2"); d=$1/jericho/$4/$3/results; mkdir -p "$d"
  [ -s "$d/$f" ] && return 0
  python3 - "$ASSIGN" "$2" "$3" "$d/$f" <<'EOF'
import json, sys, tarfile
assign, t, game, dest = sys.argv[1:5]
A = json.load(open(assign)); pack, srv = A['seed_packs'][t]
name = f"{srv}/jericho/{A['seed_tag']}/{game}/results/task_{int(t):04d}_run_01.json"
with tarfile.open(pack) as tf:
    data = tf.extractfile(name).read()
json.loads(data)
open(dest, 'wb').write(data)
EOF
}

count() {  # "<done> <total>" and one line per stream
  python3 - "$OUT/$SERVER" "$TRIALS" <<EOF
import glob, json, sys
root, trials = sys.argv[1], int(sys.argv[2])
n = total = 0; lines = []
for line in """$STREAMS""".splitlines():
    arm, t, game, variant, tag = line.split()[:5]
    files = sorted(glob.glob(f'{root}/jericho/{tag}/{game}/results/task_{int(t):04d}_run_*.json'))
    sc = [json.load(open(f))['score'] for f in files[1:]]
    n += len(files); total += trials
    lines.append(f'  {arm} {game}: {len(files)}/{trials}' + (f'  episodes 2-{len(files)}: mean {sum(sc) / len(sc):.2f}, max {max(sc):g}, last 5 {sc[-5:]}' if sc else ''))
print(n, total)
print('\n'.join(lines))
EOF
}

case "$PHASE" in
check)
  bad=0
  ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  say "this server: $(wc -l <<< "$STREAMS") streams x $TRIALS trials"; awk '{print "    " $1, $3}' <<< "$STREAMS"
  [ -x "$PY" ] && "$PY" -c "import jericho, spacy; spacy.load('en_core_web_sm')" 2>/dev/null && ok "venv $PY" || no "venv $PY missing (tg.sh setup)"
  ROMS=${JERICHO_ROMS:-/workspace/jericho_roms}
  for g in $(tr ' ' '\n' <<< "$GAMES zork3" | sort -u); do [ -f "$ROMS/$g.z5" ] && ok "ROM $ROMS/$g.z5" || no "ROM $ROMS/$g.z5 missing"; done
  for p in $(python3 -c "import json; print(' '.join(sorted({v[0] for v in json.load(open('$ASSIGN'))['seed_packs'].values()})))"); do
    [ -s "$p" ] && ok "episode 1 source $p" || no "episode 1 source $p missing (git pull)"; done
  if curl -sf "localhost:8000/v1/models" > /dev/null; then
    m=$(curl -s localhost:8000/v1/models | python3 -c "import json,sys; d=json.load(sys.stdin)['data'][0]; print(d['id'], d.get('max_model_len'))")
    v=$(curl -s localhost:8000/version | python3 -c "import json,sys; print(json.load(sys.stdin).get('version'))" 2>/dev/null)
    [ "$m" = "qwen3-32b 16384" ] && [ "$v" = "0.9.2" ] && ok "vLLM :8000 up ($m, vLLM $v)" \
      || no "vLLM :8000 is '$m' vLLM $v, not 'qwen3-32b 16384' vLLM 0.9.2 (tools/tg.sh serve)"
  else no "vLLM :8000 down (bash tools/tg.sh $SERVER serve)"; fi
  pgrep -af "tools/[t]m[.]sh|launch_skill[.]py|run_skill_web[.]py|launch_alf[.]py|alfworld_skill_sd/run_skill[.]py|launch_text[.]py|run_text[.]py|run_route[.]py|launch_tgb[.]py|run_baseline_text[.]py" \
    && no "other experiment processes (above)" || ok "no other experiment processes"
  nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader | tr '\n' ' '; echo
  [ $bad = 0 ] && say "CHECK PASSED" || say "CHECK FAILED"
  exit $bad ;;
smoke)
  rm -rf "$SMOKE"
  ARMS=$(awk '{$2=""; $3=""; print}' <<< "$STREAMS" | sort -u)
  say "smoke: Zork3 (task 8), episode 2 x 12 steps after the copied episode 1, each arm of this server at once (:8000)"
  while read -r arm variant tag flags; do
    seed "$SMOKE" 8 zork3 "$tag" || { say "SMOKE FAILED: no episode 1 for $arm"; exit 1; }
    # shellcheck disable=SC2086
    "$PY" -u experiments/textgame_skill_sd/run_route.py "$SMOKE" 8000 8 "$variant" $flags --trials 2 --max_steps 12 --tag "$tag" \
      > "$LOGS/smoke_$arm.log" 2>&1 &
  done <<< "$ARMS"
  wait
  grep -h COMMITTED "$LOGS"/smoke_*.log
  python3 - "$SERVER" "$SMOKE" <<EOF
import json, sys
srv, root = sys.argv[1:3]
ok = True
for line in """$ARMS""".splitlines():
    arm, variant, tag, *flags = line.split()
    try:
        j = json.load(open(f'{root}/jericho/{tag}/zork3/results/task_0008_run_02.json'))
    except OSError:
        print(f'{arm}: no episode 2 file (logs/tgr/smoke_{arm}.log)'); ok = False; continue
    c = j['counters']
    mode = 'st_all' if '--mode' in flags else 'proposed'
    accum = 'action_wmean' if 'action_wmean' in flags else 'ema'
    want_inject = 1 if variant in ('route', 'cand') else 0
    want_isc = 0 if '--inject_score' in flags else 2
    good = bool(j['server'] == srv and len(j['steps']) == 12 and j['mode'] == mode and (mode == 'st_all' or j['accum'] == accum)
            and j['inject'] == want_inject and j['inject_score'] == want_isc and j['score_block'] is True
            and c['route_from'] == 1 and c['route_len'] > 0 and c['n_route_offered'] > 0
            and (want_inject or c['n_route_added'] == 0) and (want_isc or c['n_score_injected'] == 0))
    print(f"{arm}: steps={len(j['steps'])} score={j['score']} mode={j['mode']} accum={j['accum']} inject={j['inject']} "
          f"inject_score={j['inject_score']} route: from episode {c['route_from']}, {c['route_len']} actions, peak {c['route_peak']}, "
          f"offered {c['n_route_offered']}, added {c['n_route_added']}, followed {c['n_route_followed']} "
          f"teacher_calls={c['n_teacher_calls']} server={j['server']} {'ok' if good else 'BAD'}")
    ok &= good
print('SMOKE PASSED' if ok else 'SMOKE FAILED')
EOF
  ;;
run)
  if pgrep -f "$QPAT" > /dev/null; then say "already running"; exit 0; fi
  nohup bash tools/tgr.sh "$SERVER" all >> "$LOGS/queue.log" 2>&1 &
  say "started (log $LOGS/queue.log)"; sleep 5; tail -n 4 "$LOGS/queue.log" ;;
all)
  say "start on $SERVER ($(git rev-parse --short HEAD)), $(wc -l <<< "$STREAMS") streams x $TRIALS trials"
  while read -r arm t game variant tag flags; do
    seed "$OUT/$SERVER" "$t" "$game" "$tag" || { say "no episode 1 for $arm $game"; exit 1; }
    ( for attempt in $(seq 1 15); do
        # shellcheck disable=SC2086
        "$PY" -u experiments/textgame_skill_sd/run_route.py "$OUT/$SERVER" 8000 "$t" "$variant" $flags --trials "$TRIALS" --tag "$tag" \
          >> "$LOGS/${arm}_$game.log" 2>&1 && exit 0
        echo "[restart $attempt $(date -u -d '+9 hours' '+%F %T') KST]" >> "$LOGS/${arm}_$game.log"; sleep 30
      done; echo "[gave up]" >> "$LOGS/${arm}_$game.log" ) &
  done <<< "$STREAMS"
  wait
  read -r n total < <(count | head -1)
  if [ "$n" = "$total" ]; then
    say "COMPLETE $SERVER ($n/$total)"
    bash tools/tgr.sh "$SERVER" pack && { git pull --rebase && git push && say "pushed" || say "push failed: push from VS Code"; }
  else say "INCOMPLETE $SERVER ($n/$total), see $LOGS/*.log"; exit 1; fi ;;
status)
  out=$(count); read -r n total <<< "$(head -1 <<< "$out")"
  state=waiting; pgrep -f "$QPAT" > /dev/null && state=running; [ "$n" = "$total" ] && state=done
  say "route pilot Jericho on $SERVER: $n/$total $state"
  tail -n +2 <<< "$out"
  grep -h "gave up\|INCOMPLETE\|restart" "$LOGS"/*.log 2>/dev/null | tail -3 ;;
pack)
  read -r n total < <(count | head -1)
  [ "$n" = "$total" ] || { say "not complete ($n/$total)"; exit 1; }
  mkdir -p results
  tar -czf "results/tgr_jer__${SERVER}.tar.gz" -C "$OUT" "$SERVER/jericho"
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "host: $(hostname)"; echo "git: $(git rev-parse HEAD)"
    echo "streams (arm game): $(awk '{printf "%s %s; ", $1, $3}' <<< "$STREAMS") $n/$total trials"
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
    grep -m1 -h "Initializing a V1 LLM engine" logs/vllm_8000.log 2>/dev/null | grep -o "(v[0-9.]*)\|dtype=[a-z0-9.]*" | tr '\n' ' '; echo
    "$PY" -c "from importlib.metadata import version as v; print('jericho', v('jericho'))"
  } > "results/tgr__${SERVER}.ENV.txt"
  ls -la "results/tgr_jer__${SERVER}.tar.gz" "results/tgr__${SERVER}.ENV.txt"
  git add "results/tgr_jer__${SERVER}.tar.gz" "results/tgr__${SERVER}.ENV.txt"
  git commit -m "Text-game Jericho 50 episodes, route pilot results: $SERVER" && say "committed" ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
