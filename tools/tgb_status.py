"""Progress of the text-game baselines (GUIDE_TGB.md) on one server: per arm and benchmark, trials done / expected.

  .venv_tg/bin/python tools/tgb_status.py --server s5090                      # report
  .venv_tg/bin/python tools/tgb_status.py --server s5090 --done sci_ace       # exit 0 if that part is complete
  .venv_tg/bin/python tools/tgb_status.py --print_stages
"""
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KST = timezone(timedelta(hours=9))
OUT = REPO / 'experiments/textgame_skill_sd/runs/tgb'
DATA = REPO / 'experiments/textgame_skill_sd/data'
ASSIGN = REPO / 'assign/tgb.json'
BENCH = {'jer': 'jericho', 'sci': 'sciworld'}
PLAN = {'jericho': 'jericho_10.json', 'sciworld': 'sciworld_test271.json'}
TAG = {'st_all': 'st_all_label_W2_nostate_K5_seed', 'react': 'react', 'reflexion': 'reflexion', 'awm': 'awm',
       'ace': 'ace', 'jitrl': 'jitrl'}


def files(server, part):
    b, arm = part.split('_', 1)
    bench = BENCH[b]
    plan = json.loads((DATA / PLAN[bench]).read_text())
    group = {t['index']: (t['game'] if bench == 'jericho' else t['task_name']) for t in plan['tasks']}
    assign = json.loads(ASSIGN.read_text())
    for s in assign['servers'][server][assign['scope'][arm]][bench]['streams']:
        for t in s['tasks']:
            for k in range(1, plan['eval_repeats'] + 1):
                yield OUT / server / bench / TAG[arm] / group[t] / 'results' / f'task_{t:04d}_run_{k:02d}.json'


def counts(server, part):
    fs = list(files(server, part))
    return sum(f.exists() for f in fs), len(fs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', default=None)
    p.add_argument('--done', default=None, help='jer_<arm> | sci_<arm>')
    p.add_argument('--print_stages', action='store_true')
    a = p.parse_args()
    stages = json.loads(ASSIGN.read_text())['stages']
    if a.print_stages:
        print(' '.join(stages))
        return
    if a.done:
        d, e = counts(a.server, a.done)
        raise SystemExit(0 if d == e else 1)
    print(f'== {datetime.now(KST):%Y-%m-%d %H:%M} KST  text-game baselines on {a.server}')
    tot = [0, 0]
    for arm in stages:
        for b in ('jer', 'sci'):
            d, e = counts(a.server, f'{b}_{arm}')
            tot[0] += d
            tot[1] += e
            state = 'done' if d == e else ('running' if d else 'waiting')
            print(f'  {b}_{arm:10s} {d:4d}/{e:<4d} {state:8s} {TAG[arm]}')
    print(f'total {tot[0]}/{tot[1]} trials' + (f'\nCOMPLETE {a.server}' if tot[0] == tot[1] else ''))


if __name__ == '__main__':
    main()
