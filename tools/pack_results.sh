#!/usr/bin/env bash
# Pack the finished arms (and the environment record) into results/ and commit them.
#   bash tools/pack_results.sh            # then: git push
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
mkdir -p results
for arm in skill_nostate_K5_boost_seed skill_nostate_K5_maskoff_seed_gatemention; do
  d=experiments/webarena_skill_sd/runs/main/$arm
  [ -d "$d" ] || { echo "missing $d"; continue; }
  echo "$arm: $(find "$d" -name 'task_*_trial_*.json' | wc -l) trials"
  tar -czf "results/$arm.tar.gz" -C experiments/webarena_skill_sd/runs/main "$arm"
done
{
  echo "packed_utc: $(date -u +%FT%TZ)"
  echo "host: $(hostname)"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  echo "webarena python: $(.venv/bin/python --version 2>&1)"
  echo "vllm: $(${VLLM_PYTHON:-$HOME/vllm_env/bin/python} -c 'import vllm,torch;print(vllm.__version__,torch.__version__)' 2>&1)"
  echo "code commit: $(git rev-parse HEAD)"
  echo "uncommitted code changes:"; git status --porcelain -- experiments WebArena data tools | sed 's/^/  /'
} > results/ENV.txt
cp experiments/webarena_baselines/host/restore_report_set_*.json results/ 2>/dev/null || true
cp experiments/webarena_baselines/restore_checks/set_*.json results/ 2>/dev/null || true
ls -la results
git add -f results
git commit -m "Results: boost-only and mention-only arms" -m "$(cat results/ENV.txt | head -3)"
echo "now run: git push"
