#!/usr/bin/env bash
# Stop and resume the two running experiments of a3090 together or one at a time:
#   jericho  = V2 on library, zork1 (tools/ersc_cap.sh, GPUs 2 3)      sciworld = A / D / V2 (tools/ersw.sh, GPUs 0 1, then 2 3)
#   bash tools/exp.sh stop|resume|status [jericho|sciworld]            without a name: both
# stop: at once. Finished trials stay; the trial each stream is playing is lost and played again on resume (same seed).
# resume: checks vLLM, then goes on after the saved trials. Safe to repeat: what runs or is complete is left alone.
set -uo pipefail
main() {
PHASE=${1:?stop | resume | status}; WHAT=${2:-both}
cd "$(dirname "$0")/.."; S=a3090
case "$WHAT" in both) L="ersw ersc_cap" ;; jericho) L=ersc_cap ;; sciworld) L=ersw ;; *) echo "unknown $WHAT" >&2; exit 2 ;; esac
say() { echo "[$(date -u -d '+9 hours' '+%F %T') KST] $*"; }
left() { if [ "$1" = ersw ]; then python3 tools/ersw.py status --server $S; else python3 tools/ersc.py status --cap --server $S; fi | tail -n 1; }
procs() { pgrep -fc "tools/$1[.]sh $S queue|launch_[t]ext[.]py .*--assign assign/$1(_[12])?[.]json|run_[t]ext[.]py .*--out $PWD/experiments/textgame_skill_sd/runs/$1/$S( |\$)"; }
case "$PHASE" in
status) for x in $L; do say "$x: $(left "$x"), processes $(procs "$x")"; done ;;
stop)
  for x in $L; do
    bash tools/$x.sh $S stop
    for _ in 1 2 3 4 5 6; do [ "$(procs "$x")" = 0 ] && break; sleep 3; done
    [ "$(procs "$x")" = 0 ] && say "$x stopped, resume: bash tools/exp.sh resume" || { say "$x: $(procs "$x") processes still there"; bad=1; }
  done; exit "${bad:-0}" ;;
resume)
  for p in 8000 8002; do
    m=$(curl -sf -m 10 "localhost:$p/v1/models" | python3 -c "import json,sys; d=json.load(sys.stdin)['data'][0]; print(d['id'], d.get('max_model_len'))" 2> /dev/null)
    [ "$m" = "qwen3-32b 16384" ] || { say "vLLM :$p is '$m', not 'qwen3-32b 16384'; start it first: VLLM_PYTHON=/workspace/vllm_env/bin/python bash tools/tm.sh $S serve"; exit 1; }
  done
  for x in ersc_cap ersw; do
    case " $L " in *" $x "*) ;; *) continue ;; esac
    case "$(left "$x")" in DONE*) [ -f "results/${x}__$S.tar.gz" ] && { say "$x is complete"; continue; } ;; esac
    bash tools/$x.sh $S run
  done ;;
*) echo "unknown phase $PHASE" >&2; exit 2 ;;
esac
exit
}
main "$@"
