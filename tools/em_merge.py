"""Collect the environment-memory results of all servers (GUIDE_EM.md 9) and compare them with the R_k arms of the
same rule without environment memory (task memory only, results/rk_*), task by task.

  .venv/bin/python tools/em_merge.py                    # every arm complete, else exit 1
  .venv/bin/python tools/em_merge.py --allow_missing    # partial results

Per arm and environment: success rate per trial (1..5), Avg, Final (trial 5); trial 1 is where the environment memory
acts alone (spec 8.3). 'lost' = tasks solved in trial 5 with task memory only but not with environment memory,
'gained' = the reverse. Also the share of steps where f0 was given and where the executed pair was an f0 entry.
"""
import argparse
import collections
import glob
import json
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools'))
from em_status import STAGES, env_tasks  # noqa: E402

RK = {  # environment-memory stage -> R_k variant (same rule, task memory only)
    'wa_me0': 'skill_nostate_K5_wmean_b1_me0_seed', 'wa_me0.1': 'skill_nostate_K5_wmean_b1_me0.1_seed',
    'wa_nomask': 'skill_nostate_K5_wmean_b1_nomask_seed',
    'alf_me0': 'proposed_label_wmean_b1_me0_W2_nostate_K5_seed',
    'alf_me0.1': 'proposed_label_wmean_b1_me0.1_W2_nostate_K5_seed',
    'alf_nomask': 'proposed_label_wmean_b1_W2_nomask_nostate_K5_seed',
}


def unpack(pattern, dest):
    for f in sorted(glob.glob(str(REPO / 'results' / pattern))):
        with tarfile.open(f) as t:
            t.extractall(dest / Path(f).name.split('.tar')[0], filter='data')


def collect(root, bench, variant):
    """-> {env: {task: {trial: json}}} for every result file of `variant` under root."""
    out = collections.defaultdict(lambda: collections.defaultdict(dict))
    pat = 'task_*_trial_*.json' if bench == 'wa' else 'task_*_run_*.json'
    for f in glob.glob(f'{root}/**/{variant}/*/results/{pat}', recursive=True):
        j = json.load(open(f))
        if bench == 'wa':
            out[j['site']][j['task_id']][j['trial']] = j
        else:
            out[j['target']][j['task_index']][j['repeat']] = j
    return out


def rate(xs):
    return f'{100 * sum(xs) / len(xs):5.1f}' if xs else '   - '


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--allow_missing', action='store_true')
    a = p.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix='em_merge_'))
    unpack('em_*__*.tar.gz', tmp / 'em')
    unpack('rk_*__*.tar.gz', tmp / 'rk')
    missing = 0
    for stage, (bench, variant) in STAGES.items():
        tasks = env_tasks(bench)
        em = collect(tmp / 'em', bench, variant)
        rk = collect(tmp / 'rk', bench, RK[stage])
        print(f'\n== {stage}  {variant}  (vs task memory only: {RK[stage]})')
        print(f"   {'env':15s} {'n':>4s} | {'t1':>5s} {'t2':>5s} {'t3':>5s} {'t4':>5s} {'t5':>5s} {'Avg':>5s} | "
              f"{'rk t1':>5s} {'rk t5':>5s} {'rkAvg':>5s} | lost gained | f0 steps / hit")
        for env in sorted(tasks):
            exp = len(tasks[env]) * 5
            got = sum(len(v) for v in em[env].values())
            missing += exp - got
            if not got:
                print(f'   {env:15s} no results ({exp} expected)')
                continue
            done = [t for t in tasks[env] if len(em[env][t]) == 5]
            row = [[bool(em[env][t][k].get('success')) for t in done] for k in range(1, 6)]
            rkd = [t for t in done if len(rk[env].get(t, {})) == 5]
            rrow = [[bool(rk[env][t][k].get('success')) for t in rkd] for k in range(1, 6)]
            lost = sum(1 for t in rkd if rk[env][t][5].get('success') and not em[env][t][5].get('success'))
            gained = sum(1 for t in rkd if em[env][t][5].get('success') and not rk[env][t][5].get('success'))
            steps = [s for t in done for k in range(1, 6) for s in em[env][t][k].get('steps', [])]
            f0 = sum(1 for s in steps if s.get('env_n'))
            hit = sum(1 for s in steps if s.get('env_hit'))
            print(f'   {env:15s} {len(done):4d} | ' + ' '.join(rate(r) for r in row) + f' {rate(sum(row, []))} | '
                  f'{rate(rrow[0])} {rate(rrow[4])} {rate(sum(rrow, []))} | {lost:4d} {gained:6d} | '
                  f'{f0 / max(1, len(steps)):.0%} / {hit / max(1, len(steps)):.1%}'
                  + ('' if got == exp else f'   ({got}/{exp} trials)'))
    print(f'\nmissing trials: {missing}  (results unpacked in {tmp})')
    if missing and not a.allow_missing:
        sys.exit(1)


if __name__ == '__main__':
    main()
