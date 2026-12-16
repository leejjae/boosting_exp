"""Server split of the text-game runs (GUIDE_TG.md) -> assign/tg.json.

  python3 tools/make_tg_assignment.py           # write
  python3 tools/make_tg_assignment.py --check   # exit 1 if assign/tg.json differs

Basis: the measured ALFWorld throughput of the task-memory runs (GUIDE_TM.md, 2026-12-07, same model, same method,
one trial = one call chain): trials per hour per server, from the alf_* stage times of each server:
  s5090 265 trials / 1.75 h = 151,  a3090 145 / 1.67 h = 87,  r4090 115 / 1.08 h = 106  (b3090 is not used).
Every text-game trial is counted as the same work (50 steps, no earlier step counts exist). The split is fixed, so the
two arms run the same tasks on the same server (paired).

Jericho: 10 games, one stream each (a game's 5 trials are sequential), 4 / 3 / 3 by throughput.
ScienceWorld: 271 tasks in streams of the server's stream count; each task goes to the stream that would finish it
first (speed = server throughput / its streams), tasks taken in round-robin order over the 30 types so that every
server gets every kind of task.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'assign/tg.json'
PLANS = REPO / 'experiments/textgame_skill_sd/data'
ALF_STEPS = 13.93  # mean steps per ALFWorld trial (TM nomask arms, s5090): a 50-step trial is ~3.6 of them
STAGES = ['jer_ema_nomask', 'sci_ema_nomask', 'jer_wmean_nomask', 'sci_wmean_nomask']
LAYOUT = {  # trials/h measured (GUIDE_TM.md alf stages), vLLM ports, ScienceWorld streams
    's5090': dict(tph=151, ports=[8000], sci_streams=12, jer_games=4),
    'a3090': dict(tph=87, ports=[8000, 8002], sci_streams=12, jer_games=3),
    'r4090': dict(tph=106, ports=[8000], sci_streams=10, jer_games=3),
}


def build():
    jer = json.loads((PLANS / 'jericho_10.json').read_text())['tasks']
    sci = json.loads((PLANS / 'sciworld_test271.json').read_text())['tasks']
    out = dict(stages=STAGES, basis=__doc__.split('\n\n')[1].replace('\n', ' '), servers={})
    games = [t['index'] for t in jer]
    at = 0
    for srv, lay in LAYOUT.items():
        ports = lay['ports']
        mine = games[at:at + lay['jer_games']]
        at += lay['jer_games']
        out['servers'][srv] = dict(ports=ports, jericho=dict(streams=[
            dict(port=ports[i % len(ports)], tasks=[g]) for i, g in enumerate(mine)]))
    assert at == len(games)
    # ScienceWorld: round-robin over types (rank within type, then type number)
    rank, order = {}, []
    for t in sci:
        rank[t['index']] = sum(1 for u in sci if u['task_num'] == t['task_num'] and u['index'] < t['index'])
    order = sorted(sci, key=lambda t: (rank[t['index']], t['task_num']))
    streams = [dict(srv=srv, port=lay['ports'][i % len(lay['ports'])], speed=lay['tph'] / lay['sci_streams'],
                    tasks=[]) for srv, lay in LAYOUT.items() for i in range(lay['sci_streams'])]
    for t in order:
        best = min(range(len(streams)), key=lambda i: ((len(streams[i]['tasks']) + 1) / streams[i]['speed'], i))
        streams[best]['tasks'].append(t['index'])
    for srv in LAYOUT:
        mine = [dict(port=s['port'], tasks=s['tasks']) for s in streams if s['srv'] == srv]
        out['servers'][srv]['sciworld'] = dict(streams=mine, n_tasks=sum(len(s['tasks']) for s in mine))
        out['servers'][srv]['jericho']['n_tasks'] = len(out['servers'][srv]['jericho']['streams'])
        hours = out['servers'][srv]['sciworld']['n_tasks'] * 5 / LAYOUT[srv]['tph'] * 50 / ALF_STEPS
        out['servers'][srv]['sciworld']['est_hours_per_arm_if_50_steps'] = round(hours, 2)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    text = json.dumps(build(), indent=1) + '\n'
    if a.check:
        sys.exit(0 if OUT.exists() and OUT.read_text() == text else 1)
    OUT.write_text(text)
    d = json.loads(text)
    for srv, x in d['servers'].items():
        print(f"{srv}: Jericho {[s['tasks'][0] for s in x['jericho']['streams']]} | ScienceWorld "
              f"{x['sciworld']['n_tasks']} tasks in {len(x['sciworld']['streams'])} streams, "
              f"<= {x['sciworld']['est_hours_per_arm_if_50_steps']} h/arm (every trial 50 steps, ALFWorld step speed)")


if __name__ == '__main__':
    main()
