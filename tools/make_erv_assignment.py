"""assign/erv.json (GUIDE_ERV.md): Jericho's 10 games and 100 of the 271 ScienceWorld tasks on a3090 and r4090.
The 100 tasks: every task type in proportion to its size (largest remainders, at least 1), drawn with seed 0, no result
looked at. Tasks go to the stream that finishes earliest, longest first (steps of the old self-teacher, trials 2-5,
times the server's seconds per step). ALFWorld uses assign/er.json.   --check: exit 1 if the file differs."""
import json
import random
import re
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / 'experiments/textgame_skill_sd/data'
SEC = {'a3090': 24.0, 'r4090': 17.5}  # measured seconds per step (st_all)
STREAMS = {'a3090': dict(sciworld=11, jericho=4), 'r4090': dict(sciworld=9, jericho=4)}
PORTS = {'a3090': [8000, 8002], 'r4090': [8000]}
N = 100


def sample():
    by = {}
    for t in json.loads((DATA / 'sciworld_test271.json').read_text())['tasks']:
        by.setdefault(t['task_name'], []).append(t['index'])
    total = sum(map(len, by.values()))
    n = {k: max(1, int(N * len(v) / total)) for k, v in by.items()}
    for k in sorted(by, key=lambda k: (-(N * len(by[k]) / total - n[k]), k)):
        if sum(n.values()) < N and n[k] < len(by[k]):
            n[k] += 1
    rng = random.Random(0)
    return sorted(i for k in sorted(by) for i in rng.sample(sorted(by[k]), n[k]))


def steps():
    out = {}
    for p in sorted((REPO / 'results').glob('tgb_*.tar.gz')):
        with tarfile.open(p) as tf:
            for m in tf:
                q = re.search(r'/(sciworld|jericho)/st_all[^/]*/.*task_(\d+)_run_0([2-5])\.json$', m.name)
                if q:
                    key = q[1], int(q[2])
                    out[key] = out.get(key, 0) + len(json.loads(tf.extractfile(m).read())['steps'])
    return out


def main():
    cost, servers = steps(), {s: {} for s in SEC}
    for bench, ids in (('jericho', range(10)), ('sciworld', sample())):
        st = [dict(server=s, port=PORTS[s][i % len(PORTS[s])], tasks=[], load=0.0) for s in SEC for i in range(STREAMS[s][bench])]
        for t in sorted(ids, key=lambda t: (-cost[(bench, t)], t)):
            x = min(st, key=lambda x: (x['load'] + cost[(bench, t)] * SEC[x['server']], x['server'], x['port']))
            x['tasks'].append(t)
            x['load'] += cost[(bench, t)] * SEC[x['server']]
        for s in SEC:
            mine = [x for x in st if x['server'] == s and x['tasks']]
            servers[s][bench] = dict(n_tasks=sum(len(x['tasks']) for x in mine), hours=round(max(x['load'] for x in mine) / 3600, 2),
                                     streams=[dict(port=x['port'], tasks=x['tasks']) for x in mine])
    text = json.dumps(dict(description=__doc__.split('\n')[0], servers=servers), indent=1) + '\n'
    out = REPO / 'assign/erv.json'
    if '--check' in sys.argv:
        sys.exit(0 if out.exists() and out.read_text() == text else 1)
    out.write_text(text)
    print({s: {b: (v['n_tasks'], f"{v['hours']} h/arm") for b, v in x.items()} for s, x in servers.items()})


if __name__ == '__main__':
    main()
