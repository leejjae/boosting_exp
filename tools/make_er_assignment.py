"""assign/er.json (GUIDE_ER.md): the ALFWorld games of assign/st.json on a3090 and r4090 only. The games of these two
servers stay in their streams; the 53 games of s5090 (not used, 2026-12-23) are moved, longest first, each to the stream
that then finishes earliest. Load of a game = its steps in trials 2-5 of the old self-teacher run (results/st_alf__*),
seconds per step = that run's, per stream. One game runs on the same server and stream in every arm.

  python3 tools/make_er_assignment.py [--check]
"""
import json
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'assign/er.json'
SERVERS, DROP = ('a3090', 'r4090'), 's5090'


def main():
    st = json.loads((REPO / 'assign/st.json').read_text())['servers']
    steps, seconds, n = {}, dict.fromkeys(st, 0.0), dict.fromkeys(st, 0)
    for s in st:
        with tarfile.open(REPO / f'results/st_alf__{s}.tar.gz') as tf:
            for m in tf:
                if '/results/' in m.name and m.name.endswith('.json'):
                    j = json.load(tf.extractfile(m))
                    if j['repeat'] > 1:
                        steps[j['task_index']] = steps.get(j['task_index'], 0) + len(j['steps'])
                        seconds[s] += j['elapsed_seconds']
                        n[s] += len(j['steps'])
    sps = {s: seconds[s] / n[s] for s in SERVERS}
    servers = {s: dict(streams=[dict(port=x['port'], tasks=list(x['tasks'])) for x in st[s]['streams']]) for s in SERVERS}
    load = {(s, b): sum(steps[t] for t in x['tasks']) * sps[s] for s in SERVERS for b, x in enumerate(servers[s]['streams'])}
    moved = {}
    for t in sorted((t for x in st[DROP]['streams'] for t in x['tasks']), key=lambda t: (-steps[t], t)):
        s, b = min(load, key=lambda k: (load[k] + steps[t] * sps[k[0]], k))
        servers[s]['streams'][b]['tasks'].append(t)
        load[(s, b)] += steps[t] * sps[s]
        moved[str(t)] = s
    for s in SERVERS:
        servers[s]['n_games'] = sum(len(x['tasks']) for x in servers[s]['streams'])
        servers[s]['est_hours_per_arm'] = round(max(v for (q, _), v in load.items() if q == s) / 3600, 2)
    games = sorted(t for s in SERVERS for x in servers[s]['streams'] for t in x['tasks'])
    assert games == sorted(steps) and len(games) == 134
    text = json.dumps(dict(description='GUIDE_ER.md, tools/make_er_assignment.py', from_plan='assign/st.json',
                           dropped=DROP, moved=moved, servers=servers), indent=1) + '\n'
    if '--check' in sys.argv:
        sys.exit(0 if OUT.exists() and OUT.read_text() == text else 1)
    OUT.write_text(text)
    for s in SERVERS:
        print(s, servers[s]['n_games'], 'games', len(servers[s]['streams']), 'streams, ~',
              servers[s]['est_hours_per_arm'], 'h per arm (trials 2-5)', f'{sps[s]:.1f} s/step')


if __name__ == '__main__':
    main()
