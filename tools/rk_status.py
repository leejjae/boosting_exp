"""Progress of the R_k runs (GUIDE_Rk.md) on one server: the seven stages in order, trials done / expected, success.

  .venv/bin/python tools/rk_status.py --server b3090                 # report
  .venv/bin/python tools/rk_status.py --server b3090 --watch 1800
  .venv/bin/python tools/rk_status.py --server b3090 --done wa_me0   # exit 0 if the stage is complete
  .venv/bin/python tools/rk_status.py --server b3090 --started wa_me0
"""
import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KST = timezone(timedelta(hours=9))
WA_OUT = REPO / 'experiments/webarena_skill_sd/runs/rk'
ALF_OUT = REPO / 'experiments/alfworld_skill_sd/runs/rk'
STAGES = [  # (stage, benchmark, variant directory)
    ('wa_me0', 'wa', 'skill_nostate_K5_wmean_b1_me0_seed'),
    ('wa_me0.1', 'wa', 'skill_nostate_K5_wmean_b1_me0.1_seed'),
    ('alf_ema', 'alf', 'proposed_label_action_ema_b1_l0.5_e0.1_W2_nostate_K5_seed'),
    ('alf_wmean_me0', 'alf', 'proposed_label_wmean_b1_me0_W2_nostate_K5_seed'),
    ('alf_wmean_me0.1', 'alf', 'proposed_label_wmean_b1_me0.1_W2_nostate_K5_seed'),
    ('wa_nomask', 'wa', 'skill_nostate_K5_wmean_b1_nomask_seed'),
    ('alf_wmean_nomask', 'alf', 'proposed_label_wmean_b1_W2_nomask_nostate_K5_seed'),
]


def counts(server, stage):
    """-> (done, expected, successes)"""
    _, bench, tag = next(s for s in STAGES if s[0] == stage)
    done = exp = succ = 0
    if bench == 'wa':
        slots = json.loads((REPO / 'assign/k5_proposed.json').read_text())['slots']
        for slot, sites in slots.items():
            if slot.split('-')[0] != server:
                continue
            for site, ids in sites.items():
                d = WA_OUT / slot / tag / site / 'results'
                for t in ids:
                    for k in range(1, 6):
                        f = d / f'task_{t:03d}_trial_{k}.json'
                        exp += 1
                        if f.exists():
                            done += 1
                            succ += bool(json.loads(f.read_text()).get('success'))
    else:
        plan = json.loads((REPO / 'experiments/alfworld_skill_sd/data/alfworld_valid_unseen_134.json').read_text())
        room = {r['index']: r['room_type'] for r in plan['splits']['valid_unseen']}
        streams = json.loads((REPO / 'assign/alf_rk.json').read_text())['servers'][server]['streams']
        d = ALF_OUT / server / 'valid_unseen' / tag
        for s in streams:
            for t in s['tasks']:
                for k in range(1, 6):
                    f = d / room[t] / 'results' / f'task_{t:04d}_run_{k:02d}.json'
                    exp += 1
                    if f.exists():
                        done += 1
                        succ += bool(json.loads(f.read_text()).get('success'))
    return done, exp, succ


def report(server):
    print(f'== {datetime.now(KST):%Y-%m-%d %H:%M} KST  R_k runs on {server}')
    tot = [0, 0]
    for stage, bench, tag in STAGES:
        d, e, s = counts(server, stage)
        tot[0] += d
        tot[1] += e
        state = 'done' if d == e else ('running' if d else 'waiting')
        print(f'  {stage:16s} {d:4d}/{e:<4d} {state:8s} {tag}')
    print(f'total {tot[0]}/{tot[1]} trials' + (f'\nCOMPLETE {server}' if tot[0] == tot[1] else ''))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', required=True)
    p.add_argument('--watch', type=int, default=0)
    p.add_argument('--done', default=None)
    p.add_argument('--started', default=None)
    a = p.parse_args()
    if a.done:
        d, e, _ = counts(a.server, a.done)
        raise SystemExit(0 if d == e else 1)
    if a.started:
        raise SystemExit(0 if counts(a.server, a.started)[0] else 1)
    while True:
        report(a.server)
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == '__main__':
    main()
