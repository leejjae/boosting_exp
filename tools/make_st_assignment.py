"""Self-teacher baseline (st_all, GUIDE_ST.md): the task-memory split (assign/tm.json) on three servers -> assign/st.json.

Every task keeps its TM server, set and stream, so st_all is paired with the TM arms on the same server and vLLM, except
the share of b3090 (not used, 2026-12-16 user): its 8 WebArena gitlab tasks and 29 ALFWorld games are moved.
  WebArena  : each moved gitlab task (longest first) goes to the gitlab stream (s5090 or a3090; r4090 has no gitlab)
              whose server would then finish its WebArena stage first.
  ALFWorld  : each moved game (longest first) goes to the server whose stage total (WA + ALF) would then be smallest,
              then to that server's least loaded stream.
Speeds: the TM plan's seconds per step (make_tm_assignment.LAYOUT) times the ratio measured / planned of the TM me0
stages (2026-12-06/07): s5090 WA 2.18 h / 2.03, ALF 1.62 / 1.50; a3090 2.35 / 2.04, 1.70 / 1.28; r4090 1.10 / 2.03,
1.08 / 1.28. Task cost = TM step data (assign/tm_steps.json).

  python3 tools/make_st_assignment.py           # write
  python3 tools/make_st_assignment.py --check   # exit 1 if assign/st.json differs
"""
import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools'))
from make_tm_assignment import LAYOUT  # noqa: E402

TM = REPO / 'assign/tm.json'
OUT = REPO / 'assign/st.json'
STAGES = ['wa_st_all', 'alf_st_all']
SERVERS = ('s5090', 'a3090', 'r4090')
DROP = 'b3090'
FACTOR = {'s5090': (2.18 / 2.03, 1.62 / 1.50), 'a3090': (2.35 / 2.04, 1.70 / 1.28), 'r4090': (1.10 / 2.03, 1.08 / 1.28)}


def make():
    tm = json.loads(TM.read_text())
    steps = json.loads((REPO / 'assign/tm_steps.json').read_text())
    wa_sps = {s: LAYOUT[s]['wa_sps'] * FACTOR[s][0] for s in SERVERS}
    alf_sps = {s: LAYOUT[s]['alf_sps'] * FACTOR[s][1] for s in SERVERS}
    slots = {n: copy.deepcopy(d) for n, d in tm['slots'].items() if not n.startswith(DROP + '-')}
    cost = lambda site, t: steps['wa'][f'{site}:{t}']
    load = {(n, site): sum(cost(site, t) for t in ids) * wa_sps[n.split('-')[0]] / 3600
            for n, d in slots.items() for site, ids in d.items()}
    wa_h = lambda srv: max([h for (n, _), h in load.items() if n.startswith(srv + '-')], default=0.0)
    moved_wa = sorted(((site, t) for n, d in tm['slots'].items() if n.startswith(DROP + '-')
                       for site, ids in d.items() for t in ids), key=lambda x: (-cost(*x), x))
    for site, t in moved_wa:
        cand = [k for k in load if k[1] == site]
        assert cand, site

        def after(k):
            srv = k[0].split('-')[0]
            add = cost(site, t) * wa_sps[srv] / 3600
            return (max(wa_h(srv), load[k] + add), load[k] + add, k)
        k = min(cand, key=after)
        load[k] += cost(site, t) * wa_sps[k[0].split('-')[0]] / 3600
        slots[k[0]][site] = sorted(slots[k[0]][site] + [t])
    servers = {s: copy.deepcopy(tm['servers'][s]) for s in SERVERS}
    sload = {s: [sum(steps['alf'][str(i)] for i in st['tasks']) for st in servers[s]['streams']] for s in SERVERS}
    alf_h = lambda s: max(sload[s]) * alf_sps[s] / 3600
    moved_alf = sorted((i for st in tm['servers'][DROP]['streams'] for i in st['tasks']),
                       key=lambda i: (-steps['alf'][str(i)], i))
    for i in moved_alf:
        n = steps['alf'][str(i)]

        def total(s):
            b = min(range(len(sload[s])), key=lambda b: sload[s][b])
            return wa_h(s) + (sload[s][b] + n) * alf_sps[s] / 3600
        s = min(SERVERS, key=lambda s: (total(s), s))
        b = min(range(len(sload[s])), key=lambda b: (sload[s][b], b))
        sload[s][b] += n
        servers[s]['streams'][b]['tasks'].append(i)
    for s in SERVERS:
        d = servers[s]
        d['wa_slots'] = sorted(n for n in slots if n.startswith(s + '-'))
        d['n_wa_tasks'] = sum(len(v) for n in d['wa_slots'] for v in slots[n].values())
        d['n_games'] = sum(len(st['tasks']) for st in d['streams'])
        d['est_hours_per_arm'] = dict(wa=round(wa_h(s), 2), alf=round(alf_h(s), 2), total=round(wa_h(s) + alf_h(s), 2),
                                      note='at TM proposed-arm speed; st_all has one teacher call per step')
    moved = dict(wa=[dict(site=site, task=t, to=next(n for n, d in slots.items() if t in d.get(site, [])))
                     for site, t in moved_wa],
                 alf=[dict(game=i, to=next(s for s in SERVERS for st in servers[s]['streams'] if i in st['tasks']))
                      for i in moved_alf])
    return dict(description=__doc__.split('\n')[0], stages=STAGES, from_plan='assign/tm.json', dropped=DROP,
                moved=moved, slots=slots, servers=servers)


def main():
    plan = make()
    text = json.dumps(plan, indent=1) + '\n'
    if '--check' in sys.argv:
        sys.exit(0 if OUT.exists() and OUT.read_text() == text else 1)
    OUT.write_text(text)
    assert sorted(i for d in plan['servers'].values() for s in d['streams'] for i in s['tasks']) == list(range(134))
    assert sum(d['n_wa_tasks'] for d in plan['servers'].values()) == 129
    for s, d in plan['servers'].items():
        e = d['est_hours_per_arm']
        print(f"{s}: WA {d['n_wa_tasks']} tasks ~{e['wa']} h | ALF {d['n_games']} games ~{e['alf']} h | ~{e['total']} h")
    print('moved WA:', [(m['site'], m['task'], m['to']) for m in plan['moved']['wa']])
    print('moved ALF:', {s: sum(m['to'] == s for m in plan['moved']['alf']) for s in SERVERS})


if __name__ == '__main__':
    main()
