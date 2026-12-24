"""GUIDE_ERSW.md: ScienceWorld, A / D / V2 (value rule without the bonus) on the 50 a3090 tasks of assign/erv.json, trials 1-5.
  python tools/ersw.py assign                                  # writes assign/ersw_1.json, ersw_2.json
  python tools/ersw.py seed|status|smoke --server a3090 [--out DIR] [--check]
  python tools/ersw.py table [--partial]                       # results/ersw__*.tar.gz, or the local runs so far
table: tasks finished in all three arms; per task the mean score of trials 2-5; paired differences, 95% interval over tasks.
"""
import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools'))
from erv import ci, games, packed  # noqa: E402

RUNS = REPO / 'experiments/textgame_skill_sd/runs/ersw'
TAGS = {'A': 'records_label_st_K5_seed', 'D': 'records_label_pen_c2_K5_seed', 'V2': 'records_label_valcap_b1_c2_K5_seed'}
RX = r'sciworld/(records_[^/]+)/[^/]+/results/task_(\d+)_run_(\d+)\.json$'
STAGES = {1: 8000, 2: 8002}  # stage -> vLLM port
N = 5


def assign(a):
    """Stage 1 = the first task of each of the 25 task types, stage 2 = the others; 5 streams, balanced by trial-1 steps."""
    want, seen, part = sorted(games('a3090', 'sciworld')), set(), {1: [], 2: []}
    src = {t: (room, len(json.loads(d)['steps'])) for t, (room, d) in trial1().items()}
    for t in want:
        part[2 if src[t][0] in seen else 1].append(t)
        seen.add(src[t][0])
    for k, port in STAGES.items():
        s = [dict(port=port, tasks=[]) for _ in range(5)]
        for t in sorted(part[k], key=lambda t: (-src[t][1], t)):
            min(s, key=lambda x: (sum(src[u][1] for u in x['tasks']), len(x['tasks'])))['tasks'].append(t)
        d = dict(description=f'GUIDE_ERSW.md stage {k}: {len(part[k])} ScienceWorld tasks', servers=dict(a3090=dict(sciworld=dict(streams=s))))
        (REPO / f'assign/ersw_{k}.json').write_text(json.dumps(d, indent=1) + '\n')
        print(k, [len(x['tasks']) for x in s])


def trial1():
    return {int(q[2]): (q[1], d) for _, q, d in packed('tgb_sci__*.tar.gz', r'/st_all[^/]*/([^/]+)/results/task_(\d+)_run_01\.json$')}


def tasks(server, k):
    return [t for s in json.loads((REPO / f'assign/ersw_{k}.json').read_text())['servers'][server]['sciworld']['streams'] for t in s['tasks']]


def seed(a):
    src, n, same = trial1(), 0, 0
    for tag in TAGS.values():
        for t in tasks(a.server, 1) + tasks(a.server, 2):
            f = (a.out or RUNS / a.server) / 'sciworld' / tag / src[t][0] / 'results' / f'task_{t:04d}_run_01.json'
            if f.exists():
                assert f.read_bytes() == src[t][1], f'{f} differs from the shared trial 1'
                same += 1
                continue
            assert not a.check, f'{f} missing'
            f.parent.mkdir(parents=True, exist_ok=True)
            f.with_suffix('.tmp').write_bytes(src[t][1])
            f.with_suffix('.tmp').replace(f)
            n += 1
    print(f'{n} trial-1 files copied, {same} there and identical')


def status(a):
    n = 0
    for k in STAGES:
        g = set(tasks(a.server, k))
        for arm, tag in TAGS.items():
            x = sum(int(f.name[5:9]) in g for f in (RUNS / a.server / 'sciworld' / tag).glob('*/results/task_*_run_*.json'))
            n += x
            print(f'stage {k} {arm:3s} {x}/{N * len(g)}')
    print('DONE' if n == 150 * N else 'LEFT', f'{n}/{150 * N}')


def smoke(a):
    ok = True
    for arm, tag in TAGS.items():
        fs = sorted((a.out / 'sciworld' / tag).glob('*/results/*_run_02.json'))
        good = len(fs) == 1
        for f in fs:
            j = json.loads(f.read_text())
            good &= j['mode'] == 'records' and j['server'] == a.server and j['score_text'] == 'as_is' and j['record_limit'] is None \
                and j['inject'] == j['inject_score'] == 0 and not j['score_block'] and len(j['steps']) > 0
            for s in j['steps']:
                add = [((min(s['v'][i], 2) if arm == 'V2' else 0) - 2 if t and arm != 'A' else 0) for i, t in enumerate(s['tried'])]
                w = [q + x for q, x in zip(s['log_f'], add)]
                good &= s['n_records'] > 0 and s['chosen'] == max(range(len(w)), key=lambda i: w[i])
        print('ok  ' if good else 'FAIL', arm, 'steps', [len(json.loads(f.read_text())['steps']) for f in fs])
        ok &= good
    print('SMOKE PASSED' if ok else 'SMOKE FAILED')
    sys.exit(0 if ok else 1)


def table(a):
    inv, S = {v: k for k, v in TAGS.items()}, {k: {} for k in TAGS}
    if a.partial:
        items = ((q, f.read_bytes()) for f in RUNS.glob('*/sciworld/*/*/results/*.json') if (q := re.search(RX, str(f))))
    else:
        items = ((q, d) for _, q, d in packed('ersw__*.tar.gz', RX))
    for q, d in items:
        j = json.loads(d)
        S[inv[q[1]]].setdefault(int(q[2]), {})[int(q[3])] = 100 * j['score'] / j['max_score']
    ids = sorted(t for t in S['A'] if all(len(S[k].get(t, {})) == N for k in TAGS))
    print(f'{len(ids)} of 50 tasks finished in all arms')
    if len(ids) < 2:
        return
    m = {k: [sum(S[k][t][r] for r in range(2, N + 1)) / (N - 1) for t in ids] for k in TAGS}
    print('| arm | t1 | t2 | t3 | t4 | t5 | mean t2-5 |\n|' + '---|' * 7)
    for k in TAGS:
        print(f'| {k} | ' + ' | '.join(f'{sum(S[k][t][r] for t in ids) / len(ids):.1f}' for r in range(1, N + 1)) + f' | {sum(m[k]) / len(ids):.1f} |')
    for x, y in (('V2', 'A'), ('V2', 'D'), ('D', 'A')):
        d = [p - q for p, q in zip(m[x], m[y])]
        print('{} - {}: {:+.1f} [{:+.1f}, {:+.1f}], better / same / worse tasks {}/{}/{}'.format(
            x, y, *ci(d), sum(v > 0 for v in d), sum(v == 0 for v in d), sum(v < 0 for v in d)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('assign', 'seed', 'status', 'smoke', 'table'))
    p.add_argument('--server')
    p.add_argument('--out', type=Path)
    p.add_argument('--check', action='store_true')
    p.add_argument('--partial', action='store_true')
    a = p.parse_args()
    dict(assign=assign, seed=seed, status=status, smoke=smoke, table=table)[a.what](a)
