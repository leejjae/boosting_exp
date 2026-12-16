"""Progress of the task-memory runs (GUIDE_TM.md) on one server: the twelve stages in order, trials done / expected.

  .venv/bin/python tools/tm_status.py --server b3090                       # report
  .venv/bin/python tools/tm_status.py --server b3090 --done wa_ema_me0     # exit 0 if the stage is complete
  .venv/bin/python tools/tm_status.py --server b3090 --started wa_ema_me0
  .venv/bin/python tools/tm_status.py --print_stages                       # stage names in queue order
"""
import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KST = timezone(timedelta(hours=9))
_RUNS = 'st' if os.environ.get('TM_ASSIGN', '').endswith('st.json') else 'tm'
WA_OUT = REPO / 'experiments/webarena_skill_sd/runs' / _RUNS
ALF_OUT = REPO / 'experiments/alfworld_skill_sd/runs' / _RUNS
ASSIGN = REPO / os.environ.get('TM_ASSIGN', 'assign/tm.json')  # assign/st.json for the self-teacher runs (GUIDE_ST.md)
WA_TAG = {'ema_me0': 'skill_nostate_K5_ema_b1_l0.5_me0_seed', 'ema_me0.1': 'skill_nostate_K5_ema_b1_l0.5_me0.1_seed',
          'ema_nomask': 'skill_nostate_K5_ema_b1_l0.5_nomask_seed', 'wmean_me0': 'skill_nostate_K5_wmean_b1_me0_seed',
          'wmean_me0.1': 'skill_nostate_K5_wmean_b1_me0.1_seed', 'wmean_nomask': 'skill_nostate_K5_wmean_b1_nomask_seed',
          'st_all': 'skill_nostate_K5_st_all_seed'}
ALF_TAG = {'ema_me0': 'proposed_label_ema_b1_l0.5_me0_W2_nostate_K5_seed',
           'ema_me0.1': 'proposed_label_ema_b1_l0.5_me0.1_W2_nostate_K5_seed',
           'ema_nomask': 'proposed_label_ema_b1_l0.5_W2_nomask_nostate_K5_seed',
           'wmean_me0': 'proposed_label_wmean_b1_me0_W2_nostate_K5_seed',
           'wmean_me0.1': 'proposed_label_wmean_b1_me0.1_W2_nostate_K5_seed',
           'wmean_nomask': 'proposed_label_wmean_b1_W2_nomask_nostate_K5_seed',
           'st_all': 'st_all_label_W2_nostate_K5_seed'}


def tag_of(stage):
    bench, arm = stage.split('_', 1)
    return (WA_TAG if bench == 'wa' else ALF_TAG)[arm]


def counts(server, stage):
    """-> (done, expected, successes)"""
    assign = json.loads(ASSIGN.read_text())
    tag = tag_of(stage)
    done = exp = succ = 0

    def add(f):
        nonlocal done, exp, succ
        exp += 1
        if f.exists():
            done += 1
            succ += bool(json.loads(f.read_text()).get('success'))
    if stage.startswith('wa_'):
        for slot, sites in assign['slots'].items():
            if slot.split('-')[0] == server:
                for site, ids in sites.items():
                    for t in ids:
                        for k in range(1, 6):
                            add(WA_OUT / slot / tag / site / 'results' / f'task_{t:03d}_trial_{k}.json')
    else:
        plan = json.loads((REPO / 'experiments/alfworld_skill_sd/data/alfworld_valid_unseen_134.json').read_text())
        room = {r['index']: r['room_type'] for r in plan['splits']['valid_unseen']}
        for s in assign['servers'][server]['streams']:
            for t in s['tasks']:
                for k in range(1, 6):
                    add(ALF_OUT / server / 'valid_unseen' / tag / room[t] / 'results' / f'task_{t:04d}_run_{k:02d}.json')
    return done, exp, succ


def report(server):
    print(f'== {datetime.now(KST):%Y-%m-%d %H:%M} KST  task-memory runs on {server}')
    tot = [0, 0]
    for stage in json.loads(ASSIGN.read_text())['stages']:
        d, e, _ = counts(server, stage)
        tot[0] += d
        tot[1] += e
        state = 'done' if d == e else ('running' if d else 'waiting')
        print(f'  {stage:17s} {d:4d}/{e:<4d} {state:8s} {tag_of(stage)}')
    print(f'total {tot[0]}/{tot[1]} trials' + (f'\nCOMPLETE {server}' if tot[0] == tot[1] else ''))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', default=None)
    p.add_argument('--done', default=None)
    p.add_argument('--started', default=None)
    p.add_argument('--print_stages', action='store_true')
    a = p.parse_args()
    if a.print_stages:
        print(' '.join(json.loads(ASSIGN.read_text())['stages']))
        return
    if a.done:
        d, e, _ = counts(a.server, a.done)
        raise SystemExit(0 if d == e else 1)
    if a.started:
        raise SystemExit(0 if counts(a.server, a.started)[0] else 1)
    report(a.server)


if __name__ == '__main__':
    main()
