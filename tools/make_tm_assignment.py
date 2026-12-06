"""Task-memory runs (GUIDE_TM.md): split WebArena-Lite (129 tasks) and ALFWorld valid_unseen (134 games) over four servers.

Memory is per task (no environment memory), so a task (its 5 consecutive trials) is the unit of work and may go to any
stream that hosts its site. The same split is used for all six arms (EMA / wmean x me0 / me0.1 / nomask), so a task
always runs on the same server, set and vLLM.

Cost of a task = its mean number of steps over the 5 trials, summed, averaged over the R_k arms (results/rk_*.tar.gz;
cached in assign/tm_steps.json). Wall time of a stream = cost * SEC_PER_STEP of the server, measured in R_k at the
same number of streams (r4090: no data, assumed). Per arm:
  WebArena  : one stream per (set, site); a task goes to the stream of its site that would finish it first.
              Server WA hours = its longest stream.
  ALFWorld  : a game goes to the server whose arm total (restore + WA + ALF) would be smallest, then longest-first
              over that server's streams.
The queue runs the arms one after another (WA then ALF per arm), so the plan equalizes the per-arm hours of the servers.

  python3 tools/make_tm_assignment.py            # writes assign/tm.json and prints the plan
  python3 tools/make_tm_assignment.py --check    # exit 1 if the file differs from what this script makes
"""
import glob
import io
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'assign/tm.json'
STEPS = REPO / 'assign/tm_steps.json'
SITES = ('shopping', 'shopping_admin', 'gitlab', 'reddit')
STAGES = ['wa_ema_me0', 'alf_ema_me0', 'wa_wmean_me0', 'alf_wmean_me0',
          'wa_ema_me0.1', 'alf_ema_me0.1', 'wa_wmean_me0.1', 'alf_wmean_me0.1',
          'wa_ema_nomask', 'alf_ema_nomask', 'wa_wmean_nomask', 'alf_wmean_nomask']
# Layout of 2026-12-06 (user): sets and sites up on each Docker host, vLLM ports, R_k seconds per step per stream.
#   s5090: R_k WA 16.7-18.7 s/step (12 streams), ALF 16.7 (12 streams).
#   a3090: R_k WA 23.4-25.6 (8 streams), ALF 29.0 (12).   b3090: WA 20.8-21.8 (2 gitlab streams), ALF 33.0 (12).
#   r4090: RTX 4090 x2, one TP-2 vLLM, set a with shopping / shopping_admin / reddit: no measurement, assumed.
LAYOUT = {
    's5090': dict(sets='abc', sites=SITES, ports=[8000], wa_sps=17.5, alf_streams=12, alf_sps=16.7, restore_h=0.1),
    'a3090': dict(sets='ab', sites=SITES, ports=[8000, 8002], wa_sps=24.5, alf_streams=12, alf_sps=29.0, restore_h=0.3),
    'b3090': dict(sets='ab', sites=('gitlab',), ports=[8000, 8002], wa_sps=21.5, alf_streams=12, alf_sps=33.0,
                  restore_h=0.3),
    'r4090': dict(sets='a', sites=('shopping', 'shopping_admin', 'reddit'), ports=[8000], wa_sps=24.0, alf_streams=10,
                  alf_sps=30.0, restore_h=0.3, assumed=True),
}


def steps():
    """{'wa': {'site:task_id': steps}, 'alf': {index: steps}}: mean over R_k arms of the 5-trial step total."""
    if not STEPS.exists():
        wa, alf = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(int))
        for f in sorted(glob.glob(str(REPO / 'results/rk_*__*.tar.gz'))):
            with tarfile.open(f) as t:
                for m in t:
                    if not (m.isfile() and '/results/' in m.name and m.name.endswith('.json')):
                        continue
                    j = json.load(io.TextIOWrapper(t.extractfile(m)))
                    if 'site' in j:
                        wa[f"{j['site']}:{j['task_id']}"][j['arm']] += j['n_steps']
                    else:
                        alf[j['task_index']][j['variant']] += len(j['steps'])
        mean = lambda d: round(sum(d.values()) / len(d), 1)
        STEPS.write_text(json.dumps({'source': 'R_k results (results/rk_*.tar.gz): 5-trial step totals, mean over arms',
                                     'wa': {k: mean(v) for k, v in sorted(wa.items())},
                                     'alf': {str(k): mean(v) for k, v in sorted(alf.items())}}, indent=1) + '\n')
    d = json.loads(STEPS.read_text())
    assert len(d['wa']) == 129 and len(d['alf']) == 134, (len(d['wa']), len(d['alf']))
    return d


def make():
    st = steps()
    hours = lambda n, sps: n * sps / 3600
    # WebArena: one stream per (server, set, site)
    streams = {(srv, s, site): 0.0 for srv, c in LAYOUT.items() for s in c['sets'] for site in c['sites']}
    tasks = defaultdict(list)
    for key, n in sorted(st['wa'].items(), key=lambda x: (-x[1], x[0])):
        site, tid = key.split(':')
        cand = [k for k in streams if k[2] == site]
        k = min(cand, key=lambda k: (streams[k] + hours(n, LAYOUT[k[0]]['wa_sps']), k))
        streams[k] += hours(n, LAYOUT[k[0]]['wa_sps'])
        tasks[k].append(int(tid))
    wa_h = {srv: max([h for k, h in streams.items() if k[0] == srv], default=0.0) for srv in LAYOUT}
    slots = {}
    for (srv, s, site), ids in sorted(tasks.items()):
        slots.setdefault(f'{srv}-{s}', {})[site] = sorted(ids)
    # ALFWorld: game -> server with the smallest arm total, then longest-first over its streams
    alf_load = {srv: 0.0 for srv in LAYOUT}
    games = defaultdict(list)
    arm_h = lambda srv, extra=0.0: (LAYOUT[srv]['restore_h'] + wa_h[srv] +
                                    (alf_load[srv] + extra) * LAYOUT[srv]['alf_sps'] / 3600 / LAYOUT[srv]['alf_streams'])
    for i, n in sorted(((int(i), n) for i, n in st['alf'].items()), key=lambda x: (-x[1], x[0])):
        srv = min(LAYOUT, key=lambda s: (arm_h(s, n), s))
        alf_load[srv] += n
        games[srv].append(i)
    plan = {'description': __doc__.split('\n')[0], 'stages': STAGES,
            'layout': {k: dict(v, sites=list(v['sites'])) for k, v in LAYOUT.items()}, 'slots': slots, 'servers': {}}
    for srv, lay in LAYOUT.items():
        sl = [[] for _ in range(lay['alf_streams'])]
        load = [0.0] * lay['alf_streams']
        for i in sorted(games[srv], key=lambda i: (-st['alf'][str(i)], i)):
            b = min(range(len(sl)), key=lambda b: (load[b], b))
            sl[b].append(i)
            load[b] += st['alf'][str(i)]
        alf_h = max(hours(x, lay['alf_sps']) for x in load)
        plan['servers'][srv] = dict(
            wa_slots=sorted(n for n in slots if n.startswith(srv + '-')),
            n_wa_tasks=sum(len(v) for n, d in slots.items() if n.startswith(srv + '-') for v in d.values()),
            n_games=len(games[srv]),
            est_hours_per_arm=dict(restore=lay['restore_h'], wa=round(wa_h[srv], 2), alf=round(alf_h, 2),
                                   total=round(lay['restore_h'] + wa_h[srv] + alf_h, 2)),
            streams=[dict(port=lay['ports'][b % len(lay['ports'])], tasks=t) for b, t in enumerate(sl) if t])
    return plan


def main():
    plan = make()
    text = json.dumps(plan, indent=1) + '\n'
    if '--check' in sys.argv:
        sys.exit(0 if OUT.exists() and OUT.read_text() == text else 1)
    OUT.write_text(text)
    for srv, d in plan['servers'].items():
        e = d['est_hours_per_arm']
        sites = {s: sum(len(plan['slots'][n].get(s, [])) for n in d['wa_slots']) for s in SITES}
        print(f"{srv}: WA {d['n_wa_tasks']:3d} tasks {sites} ~{e['wa']:.1f} h | ALF {d['n_games']:3d} games "
              f"({len(d['streams'])} streams) ~{e['alf']:.1f} h | per arm ~{e['total']:.1f} h, 6 arms ~{6 * e['total']:.0f} h")
    assert sorted(i for d in plan['servers'].values() for s in d['streams'] for i in s['tasks']) == list(range(134))
    assert sum(d['n_wa_tasks'] for d in plan['servers'].values()) == 129


if __name__ == '__main__':
    main()
