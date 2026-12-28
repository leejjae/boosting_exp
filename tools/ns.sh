#!/usr/bin/env bash
# GUIDE_NS.md: Jericho without the game's score, the formula + silence only (coord/BOARD.md). The streams of a server are
# listed in assign/ns.json (round 0) or in the file named by NS (NS=assign/ns_r1.json: round 1); each is one process of
# experiments/textgame_skill_sd/pilot/jr_rel.py (a wrapper around run_text.py: the repo code is imported, not changed).
#   [NS=assign/ns_r1.json] bash tools/ns.sh <a3090|r4090|s5090> check | smoke | run | status | stop | prune | formula | pack | carry
#   carry (only a file with "carry_n", e.g. assign/ns_f50.json): a stream goes on from the episodes the same stream finished in
#   an earlier set ("from" of the stream, else "carry_from"): they are copied, never moved; run leaves a stream alone until then
#   carry with "carry_dir" (assign/ns_ct.json): every stream of a game starts from the same saved episodes, the files of
#   <carry_dir>/<game>/ in the repository (run_text.py: "a pilot run can start from a copied trial 1")
#   run: background, resumable (run it again: complete streams are left alone, the others go on after their saved episodes)
set -uo pipefail
main() {
SERVER=${1:?server: a3090 | r4090 | s5090}; PHASE=${2:?phase: check | smoke | run | status | stop | formula | pack}
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=${PY:-$REPO/.venv_tg/bin/python}
export TG_SERVER=$SERVER JERICHO_ROMS=${JERICHO_ROMS:-/workspace/jericho_roms} PYTHONUNBUFFERED=1
PILOT=experiments/textgame_skill_sd/pilot
export NS=${NS:-assign/ns.json}
SET=$("$PY" -c "import json, os; print(json.load(open(os.environ['NS']))['set'])") || exit 1
RUNS=$REPO/experiments/textgame_skill_sd/runs/ns_$SET/$SERVER      # the --out of every stream: jericho/<tag>/<game>/results
SMOKE=$REPO/experiments/textgame_skill_sd/runs/smoke_ns/$SERVER
LOGS=logs/ns_$SET; mkdir -p "$LOGS/pids"
CARRY_N=$("$PY" -c "import json, os; print(json.load(open(os.environ['NS'])).get('carry_n', 0))")
# the one-line name of the setting in a pack; a file may give its own ("setting"), e.g. the sets whose f says where the score changed
SETTING=$("$PY" -c "import json, os; print(json.load(open(os.environ['NS'])).get('setting', 'Jericho without the game\'s score, formula + silence only'))")
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
# one line per stream: name|tag|game|task id|variant|port|episodes|max steps|env ...|extra ...   (env and extra hold spaces)
streams() {
  "$PY" - "$SERVER" <<'EOF'
import json, os, sys
d = json.load(open(os.environ['NS']))
for x in d['servers'][sys.argv[1]]['streams']:
    arm = d['arms'][x['arm']]
    env = ' '.join(d['flags'].get(w, w) for w in arm['env'].split())
    add = d['seed_add'][str(x['stream'])]
    if add:
        env += f" JR_SEED_ADD={add}"
    tag = f"{x['arm']}_s{x['stream']}"
    print('|'.join([f"{tag}_{x['game']}", tag, x['game'], str(d['task_id'][x['game']]), arm['variant'], str(x['port']),
                    str(d['episodes']), str(d['max_steps']), env, arm['extra']]))
EOF
}
done_n() { ls "$RUNS/jericho/$1/$2/results"/task_*_run_*.json 2> /dev/null | wc -l; }   # tag game
alive() { [ -f "$LOGS/pids/$1.pid" ] && kill -0 "$(cat "$LOGS/pids/$1.pid")" 2> /dev/null; }   # name
ports() { streams | cut -d'|' -f6 | sort -u; }

case "$PHASE" in
check)
  bad=0; ok() { say "ok   $*"; }; no() { say "FAIL $*"; bad=1; }
  sha256sum -c --quiet env/code.sha256 > /dev/null 2>&1 && ok "code = env/code.sha256" || no "code differs from env/code.sha256"
  [ -x "$PY" ] && "$PY" -c "import jericho" 2> /dev/null && ok "venv $PY" || no "venv $PY (jericho)"
  for g in $(streams | cut -d'|' -f3 | sort -u); do [ -f "$JERICHO_ROMS/$g.z5" ] && ok "rom $g" || no "rom $JERICHO_ROMS/$g.z5 missing"; done
  for p in $(ports); do
    m=$(curl -sf -m 10 "localhost:$p/v1/models" | "$PY" -c "import json,sys; d=json.load(sys.stdin)['data'][0]; print(d['id'], d.get('max_model_len'))" 2> /dev/null)
    [ "$m" = "qwen3-32b 16384" ] && ok "vLLM :$p qwen3-32b 16384" || no "vLLM :$p is '$m', must be 'qwen3-32b 16384'"
  done
  n=$(streams | wc -l); [ "$n" -gt 0 ] && ok "$n streams for $SERVER in $NS" || no "no streams for $SERVER in $NS"
  o=$(ps -eo args | grep -cE "launch_[t]ext[.]py|launch_[t]gb[.]py|main[.]py --game_name"); [ "$o" = 0 ] || say "note: $o other experiment processes are running on this server"
  [ $bad = 0 ] && say "CHECK PASSED" || { say "CHECK FAILED"; exit 1; } ;;
smoke)  # the first stream of the server, 2 episodes x 6 steps, in its own directory; not a result
  IFS='|' read -r name tag game id variant port n steps env extra <<< "$(streams | head -n 1)"
  [ -n "${name:-}" ] || { say "no streams for $SERVER"; exit 1; }
  rm -rf "$SMOKE"; say "smoke: $name on :$port, 2 episodes x 6 steps"
  # shellcheck disable=SC2086
  env $env "$PY" -u $PILOT/jr_rel.py "$SMOKE" "$port" "$id" "$variant" --trials 2 --max_steps 6 --tag "$tag" $extra > "$LOGS/smoke.log" 2>&1
  rc=$?; c=$(grep -c "^COMMITTED" "$LOGS/smoke.log"); t=$(grep -c Traceback "$LOGS/smoke.log")
  "$PY" $PILOT/check_formula.py "$SMOKE" "$tag" "$game" | tee -a "$LOGS/smoke.log" | tail -n 2
  f=${PIPESTATUS[0]}
  [ "$rc" = 0 ] && [ "$c" = 2 ] && [ "$t" = 0 ] && [ "$f" = 0 ] && say "SMOKE PASSED" || { say "SMOKE FAILED (exit $rc, episodes $c of 2, tracebacks $t, formula check $f): $LOGS/smoke.log"; exit 1; } ;;
run)
  streams | while IFS='|' read -r name tag game id variant port n steps env extra; do
    if [ "$(done_n "$tag" "$game")" -ge "$n" ]; then say "$name: complete"; continue; fi
    if alive "$name"; then say "$name: already running"; continue; fi
    if [ "$(done_n "$tag" "$game")" -lt "$CARRY_N" ]; then say "$name: waiting for its first $CARRY_N episodes (carry)"; continue; fi
    # shellcheck disable=SC2086
    setsid nohup bash tools/ns.sh "$SERVER" one "$name" > /dev/null 2>&1 &
    echo $! > "$LOGS/pids/$name.pid"; say "$name started on :$port (pid $!, log $LOGS/$name.log)"; sleep 2
  done ;;
carry)  # copy the first carry_n episodes of each stream from the set it continues, once that stream has them and has stopped
  [ "$CARRY_N" -gt 0 ] || { say "$NS has no carry_n"; exit 1; }
  "$PY" - "$SERVER" <<'EOF' | while IFS='|' read -r name tag game from dir; do
import json, os, sys
d = json.load(open(os.environ['NS']))
for x in d['servers'][sys.argv[1]]['streams']:
    tag = f"{x['arm']}_s{x['stream']}"
    print('|'.join([f"{tag}_{x['game']}", tag, x['game'], x.get('from', d.get('carry_from', '-')), d.get('carry_dir', '')]))
EOF
    [ "$(done_n "$tag" "$game")" -ge "$CARRY_N" ] && continue
    src=$REPO/experiments/textgame_skill_sd/runs/ns_$from/$SERVER/jericho/$tag/$game/results
    [ -n "$dir" ] && { src=$REPO/$dir/$game; from=$dir; }
    have=$(ls "$src"/task_*_run_*.json 2> /dev/null | wc -l)
    if [ "$have" -lt "$CARRY_N" ]; then say "$name: set $from has $have of $CARRY_N episodes, not carried yet"; continue; fi
    if [ -f "logs/ns_$from/pids/$name.pid" ] && kill -0 "$(cat "logs/ns_$from/pids/$name.pid")" 2> /dev/null; then say "$name: still running in set $from, not carried yet"; continue; fi
    mkdir -p "$RUNS/jericho/$tag/$game/results"
    for k in $(seq 1 "$CARRY_N"); do cp -n "$src"/task_*_run_"$(printf '%02d' "$k")".json "$RUNS/jericho/$tag/$game/results/" || exit 1; done
    say "$name: carried $(done_n "$tag" "$game") episodes from set $from"
  done ;;
one)  # one stream, restarted up to 10 times; started by run in its own process group
  name=${3:?stream name}
  line=$(streams | grep "^$name|") || { echo "no stream $name" >&2; exit 1; }
  IFS='|' read -r name tag game id variant port n steps env extra <<< "$line"
  for attempt in $(seq 1 10); do
    # shellcheck disable=SC2086
    env $env "$PY" -u $PILOT/jr_rel.py "$RUNS" "$port" "$id" "$variant" --trials "$n" --max_steps "$steps" --tag "$tag" $extra >> "$LOGS/$name.log" 2>&1 && break
    echo "[restart $attempt] $(date -u -d '+9 hours' '+%F %T') KST" >> "$LOGS/$name.log"; sleep 30
  done
  echo "STREAM $name EXITED $(date -u -d '+9 hours' '+%F %T') KST" >> "$LOGS/$name.log" ;;
status)
  streams | while IFS='|' read -r name tag game id variant port n steps env extra; do
    sc=$("$PY" -c "
import glob, json, sys
s = [json.load(open(f)).get('raw_score', 0) for f in sorted(glob.glob(sys.argv[1] + '/task_*_run_*.json'))]
print(len(s), ('%.2f' % (sum(s) / len(s))) if s else '-', ' '.join(str(int(x)) for x in s))" "$RUNS/jericho/$tag/$game/results")
    f=$LOGS/$name.log
    say "$name: $(echo "$sc" | cut -d' ' -f1)/$n | mean $(echo "$sc" | cut -d' ' -f2) | tracebacks $(grep -c Traceback "$f" 2> /dev/null || true) | restarts $(grep -c '^\[restart' "$f" 2> /dev/null || true) | $(alive "$name" && echo running || echo "not running") | $(echo "$sc" | cut -d' ' -f3-)"
  done ;;
stop)  # the streams this script started, by the process group of each; saved episodes stay, the one in play is played again
  streams | while IFS='|' read -r name rest; do
    alive "$name" || continue
    p=$(cat "$LOGS/pids/$name.pid"); kill -TERM -- "-$p" 2> /dev/null; say "$name: stopped (process group $p)"
  done; sleep 3 ;;
prune)  # an assignment was shortened: stop the running streams of this set that the file no longer lists for this server
  # (started by this script: the pid file must still point at "tools/ns.sh <server> one <name>"). Saved episodes stay.
  # DRY=1 prints what would be stopped.
  keep=$(streams | cut -d'|' -f1)
  for f in "$LOGS"/pids/*.pid; do
    [ -f "$f" ] || continue
    name=$(basename "$f" .pid); p=$(cat "$f")
    echo "$keep" | grep -qxF "$name" && continue
    ps -o args= -p "$p" 2> /dev/null | grep -qF "tools/ns.sh $SERVER one $name" || continue
    if [ -n "${DRY:-}" ]; then say "$name: no longer in $NS for $SERVER, would be stopped (process group $p)"; continue; fi
    kill -TERM -- "-$p" 2> /dev/null; say "$name: no longer in $NS for $SERVER, stopped (process group $p)"
  done; sleep 3 ;;
formula)
  args=$(streams | while IFS='|' read -r name tag game rest; do [ "$(done_n "$tag" "$game")" -gt 0 ] && printf '%s %s ' "$tag" "$game"; done)
  [ -n "$args" ] || { say "no saved episodes yet"; exit 0; }
  # shellcheck disable=SC2086
  "$PY" $PILOT/check_formula.py "$RUNS" $args ;;
pack)
  left=$(streams | while IFS='|' read -r name tag game id variant port n rest; do [ "$(done_n "$tag" "$game")" -ge "$n" ] || echo "$name"; done)
  [ -z "$left" ] || { say "INCOMPLETE, not packed: $(echo $left)"; exit 1; }
  bash tools/ns.sh "$SERVER" formula > "$LOGS/formula.txt" 2>&1 || { say "formula check failed, not packed: $LOGS/formula.txt"; exit 1; }
  T=results/ns_${SET}_jer__$SERVER
  tar -czf "$T.tar.gz" --exclude=pids -C "$RUNS/.." "$SERVER" -C "$REPO" "$LOGS" || { say "tar failed, not packed"; exit 1; }
  { echo "packed_kst: $(date -u -d '+9 hours' '+%F %T')"; echo "server: $SERVER"; echo "host: $(hostname)"; echo "git: $(git rev-parse HEAD)"
    echo "setting: $SETTING (GUIDE_NS.md, $NS set $SET)"
    bash tools/ns.sh "$SERVER" status | sed 's/^\[[^]]*\] //'; tail -n 1 "$LOGS/formula.txt"
    nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
    for p in $(ports); do curl -sf "localhost:$p/v1/models" | "$PY" -c "import json,sys; d=json.load(sys.stdin)['data'][0]; print('llm :$p', d['id'], 'max_model_len', d.get('max_model_len'))" 2> /dev/null; done
  } > "$T.ENV.txt"
  ls -la "$T".*
  git add "$T.tar.gz" "$T.ENV.txt" &&
    git commit -q -m "$SETTING (set $SET; GUIDE_NS.md) results: $SERVER" -- "$T.tar.gz" "$T.ENV.txt" &&
    say "committed; now: bash tools/sync.sh push" || { say "commit failed: the two files of $T are on disk, not committed"; exit 1; } ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
exit
}
main "$@"
