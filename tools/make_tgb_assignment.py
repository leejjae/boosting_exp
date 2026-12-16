"""Server split of the text-game baselines (GUIDE_TGB.md) -> assign/tgb.json.

  python3 tools/make_tgb_assignment.py           # write
  python3 tools/make_tgb_assignment.py --check   # exit 1 if assign/tgb.json differs

Arms whose memory is per task (st_all, react, reflexion) use the streams of assign/tg.json unchanged, so every task
runs on the same server as in the EMA / wmean runs (paired). Arms whose memory is per group (awm, ace, jitrl) need one
stream per group with its tasks in plan order: Jericho = one game per stream, the games of assign/tg.json (same
server); ScienceWorld = one stream per task type (30), types placed largest first on the server whose load
(tasks / measured throughput, tools/make_tg_assignment.py LAYOUT) stays lowest, at most its stream count.
Stages run in this order; each stage runs its Jericho and ScienceWorld launchers at the same time.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_tg_assignment import LAYOUT  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'assign/tgb.json'
TG = REPO / 'assign/tg.json'
PLANS = REPO / 'experiments/textgame_skill_sd/data'
STAGES = ['st_all', 'react', 'reflexion', 'awm', 'ace', 'jitrl']
SCOPE = {'st_all': 'task', 'react': 'task', 'reflexion': 'task', 'awm': 'group', 'ace': 'group', 'jitrl': 'group'}


def build():
    tg = json.loads(TG.read_text())
    sci = json.loads((PLANS / 'sciworld_test271.json').read_text())['tasks']
    out = dict(stages=STAGES, scope=SCOPE, basis=__doc__.split('\n\n')[1].replace('\n', ' '), servers={})
    types = {}
    for t in sci:
        types.setdefault(t['task_name'], []).append(t['index'])
    load = {s: 0.0 for s in LAYOUT}
    mine = {s: [] for s in LAYOUT}
    for name in sorted(types, key=lambda n: (-len(types[n]), n)):
        ok = [s for s in LAYOUT if len(mine[s]) < LAYOUT[s]['sci_streams']]
        best = min(ok, key=lambda s: ((load[s] + len(types[name])) / LAYOUT[s]['tph'], list(LAYOUT).index(s)))
        mine[best].append(name)
        load[best] += len(types[name])
    for srv, lay in LAYOUT.items():
        ports = lay['ports']
        t = tg['servers'][srv]
        group_sci = [dict(port=ports[i % len(ports)], group=n, tasks=sorted(types[n])) for i, n in enumerate(mine[srv])]
        out['servers'][srv] = dict(
            ports=ports,
            task=dict(jericho=t['jericho'], sciworld=dict(streams=t['sciworld']['streams'],
                                                          n_tasks=t['sciworld']['n_tasks'])),
            group=dict(jericho=t['jericho'], sciworld=dict(streams=group_sci,
                                                           n_tasks=sum(len(s['tasks']) for s in group_sci))))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    text = json.dumps(build(), indent=1) + '\n'
    if a.check:
        sys.exit(0 if OUT.exists() and OUT.read_text() == text else 1)
    OUT.write_text(text)
    for srv, x in json.loads(text)['servers'].items():
        g = x['group']['sciworld']
        print(f"{srv}: per-task arms: ScienceWorld {x['task']['sciworld']['n_tasks']} tasks | per-group arms: "
              f"{len(g['streams'])} types, {g['n_tasks']} tasks, largest {max(len(s['tasks']) for s in g['streams'])}")


if __name__ == '__main__':
    main()
