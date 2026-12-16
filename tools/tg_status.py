"""Progress of the text-game runs (GUIDE_TG.md) on one server: the four stages in order, trials done / expected.

  .venv_tg/bin/python tools/tg_status.py --server s5090                         # report
  .venv_tg/bin/python tools/tg_status.py --server s5090 --done sci_ema_nomask   # exit 0 if the stage is complete
  .venv_tg/bin/python tools/tg_status.py --print_stages
"""
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KST = timezone(timedelta(hours=9))
OUT = REPO / 'experiments/textgame_skill_sd/runs/tg'
DATA = REPO / 'experiments/textgame_skill_sd/data'
ASSIGN = REPO / 'assign/tg.json'
BENCH = {'jer': 'jericho', 'sci': 'sciworld'}
PLAN = {'jericho': 'jericho_10.json', 'sciworld': 'sciworld_test271.json'}
TAG = {'ema_nomask': 'proposed_label_ema_b1_l0.5_W2_nomask_nostate_K5_seed',
       'wmean_nomask': 'proposed_label_wmean_b1_W2_nomask_nostate_K5_seed'}


def split(stage):
    b, arm = stage.split('_', 1)
    return BENCH[b], arm


def files(server, stage):
    bench, arm = split(stage)
    plan = json.loads((DATA / PLAN[bench]).read_text())
    group = {t['index']: (t['game'] if bench == 'jericho' else t['task_name']) for t in plan['tasks']}
    for s in json.loads(ASSIGN.read_text())['servers'][server][bench]['streams']:
        for t in s['tasks']:
            for k in range(1, plan['eval_repeats'] + 1):
                yield OUT / server / bench / TAG[arm] / group[t] / 'results' / f'task_{t:04d}_run_{k:02d}.json'


def counts(server, stage):
    fs = list(files(server, stage))
    return sum(f.exists() for f in fs), len(fs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', default=None)
    p.add_argument('--done', default=None)
    p.add_argument('--print_stages', action='store_true')
    a = p.parse_args()
    stages = json.loads(ASSIGN.read_text())['stages']
    if a.print_stages:
        print(' '.join(stages))
        return
    if a.done:
        d, e = counts(a.server, a.done)
        raise SystemExit(0 if d == e else 1)
    print(f'== {datetime.now(KST):%Y-%m-%d %H:%M} KST  text-game runs on {a.server}')
    tot = [0, 0]
    for stage in stages:
        d, e = counts(a.server, stage)
        tot[0] += d
        tot[1] += e
        state = 'done' if d == e else ('running' if d else 'waiting')
        print(f'  {stage:17s} {d:4d}/{e:<4d} {state:8s} {TAG[split(stage)[1]]}')
    print(f'total {tot[0]}/{tot[1]} trials' + (f'\nCOMPLETE {a.server}' if tot[0] == tot[1] else ''))


if __name__ == '__main__':
    main()
