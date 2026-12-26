#!/usr/bin/env bash
# Restart each running stream of a server once, right after it saves its next episode, the way tools/ns.sh run starts it.
#   bash tools/ns_recycle.sh <a3090|r4090|s5090> <assignment file> [<assignment file> ...]      (background it: it waits for episodes)
# Why (coord/BOARD.md, 12/26 21:40): jericho starts a pool of cpu_count worker processes at the first get_valid_actions() of a
# game and never ends it, so a stream's process kept one pool for every episode it had played (128 processes and about 1.2 GB
# each on s5090).  pilot/jr_rel.py ends the pool with the game since 12/26, but only in a process started after that: this
# script moves the running streams over.  A result file is written atomically when its episode is complete; the stream is
# stopped by its process group right after one appears and started again, so at most the first seconds of the next episode
# are played twice.  A stream that is not running, or that has just saved its last episode, is left alone.  Nothing is deleted.
set -uo pipefail
SERVER=${1:?server: a3090 | r4090 | s5090}; shift
[ $# -gt 0 ] || { echo "assignment file(s) missing" >&2; exit 1; }
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
export PY=${PY:-$REPO/.venv_tg/bin/python}
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
count() { ls "$REPO/experiments/textgame_skill_sd/runs/ns_$1/$SERVER/jericho/$2/$3/results"/task_*_run_*.json 2> /dev/null | wc -l; }   # set tag game
declare -A NSF SETN TAG GAME TOT N0
names=()
for ns in "$@"; do
  while IFS='|' read -r name setn tag game tot; do
    [ -n "$name" ] || continue
    p=$(cat "logs/ns_$setn/pids/$name.pid" 2> /dev/null)
    if [ -z "$p" ] || ! kill -0 "$p" 2> /dev/null; then say "$name ($setn): not running, left alone"; continue; fi
    NSF[$name]=$ns; SETN[$name]=$setn; TAG[$name]=$tag; GAME[$name]=$game; TOT[$name]=$tot; N0[$name]=$(count "$setn" "$tag" "$game")
    names+=("$name")
  done < <("$PY" - "$ns" "$SERVER" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
for x in d['servers'].get(sys.argv[2], {}).get('streams', []):
    tag = f"{x['arm']}_s{x['stream']}"
    print('|'.join([f"{tag}_{x['game']}", d['set'], tag, x['game'], str(d['episodes'])]))
PYEOF
)
done
say "watching ${#names[@]} running streams of $SERVER: ${names[*]:-none}"
t0=$(date +%s)
while [ ${#names[@]} -gt 0 ] && [ $(( $(date +%s) - t0 )) -lt 21600 ]; do
  left=()
  for name in "${names[@]}"; do
    setn=${SETN[$name]}; pf=logs/ns_$setn/pids/$name.pid; p=$(cat "$pf" 2> /dev/null)
    if [ -z "$p" ] || ! kill -0 "$p" 2> /dev/null; then say "$name: no longer running, left alone"; continue; fi
    n=$(count "$setn" "${TAG[$name]}" "${GAME[$name]}")
    if [ "$n" -le "${N0[$name]}" ]; then left+=("$name"); continue; fi
    if [ "$n" -ge "${TOT[$name]}" ]; then say "$name: complete ($n episodes), left alone"; continue; fi
    w=$(pgrep -g "$p" | wc -l)
    kill -TERM -- "-$p" 2> /dev/null
    for _ in $(seq 1 30); do [ "$(pgrep -g "$p" | wc -l)" = 0 ] && break; sleep 1; done
    [ "$(pgrep -g "$p" | wc -l)" = 0 ] || { kill -KILL -- "-$p" 2> /dev/null; sleep 2; }
    NS=${NSF[$name]} setsid nohup bash tools/ns.sh "$SERVER" one "$name" > /dev/null 2>&1 &
    echo $! > "$pf"
    say "$name: restarted after episode $n (process group $p with $w processes ended; new pid $!)"
    sleep 1
  done
  names=("${left[@]+"${left[@]}"}")
  sleep 5
done
say "done; not restarted within 6 hours: ${names[*]:-none}"
