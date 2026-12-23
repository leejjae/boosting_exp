"""GUIDE_ERV.md: trial-1 copies, status, smoke check and tables for the text games and ALFWorld.

  python tools/erv.py seed   --server a3090 --part text|alf [--out DIR] [--check]
  python tools/erv.py status --server a3090 [--part text|alf]     last line: DONE n/m or LEFT n/m
  python tools/erv.py smoke  --server a3090 --out DIR
  python tools/erv.py final                                        # results/erv_*.tar.gz (+ er_alf_A) of both servers

final, fixed before the runs. Per benchmark and task: the mean over trials 2-5 of the score (Jericho score / max,
ScienceWorld score / 100, ALFWorld success). Differences are paired by task, 95% interval over tasks (10,000 resamples).
  useful in a benchmark   V - A has its 95% interval above 0
  method accepted         useful in all three benchmarks
  v itself matters        V - D above 0 in all three (same penalty, no v), with intervals reported
"""
import argparse
import glob
import json
import random
import re
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / 'experiments/textgame_skill_sd/runs/erv'
TAGS = {'A': 'records_label_st_K5_seed', 'V': 'records_label_val_b1_c2_K5_seed', 'D': 'records_label_pen_c2_K5_seed'}
NAMES = {'A': 'A self-teacher', 'V': 'V f + v - 2 tried', 'D': 'D f - 2 tried'}
PARTS = {'text': ('jericho', 'sciworld'), 'alf': ('valid_unseen',)}


def games(server, bench):
    f, b = ('assign/er.json', None) if bench == 'valid_unseen' else ('assign/erv.json', bench)
    x = json.loads((REPO / f).read_text())['servers'][server]
    return [t for s in (x[b] if b else x)['streams'] for t in s['tasks']]


def arms(part):
    return ('A', 'V', 'D') if part == 'text' else ('V', 'D')  # ALFWorld A: results/er_alf_A__*.tar.gz


def packed(pattern, member):
    for p in sorted(glob.glob(str(REPO / 'results' / pattern))):
        with tarfile.open(p) as tf:
            for m in tf:
                q = re.search(member, m.name)
                if q:
                    yield m.name, q, tf.extractfile(m).read()


def seed(a):
    """Trial 1 = byte copies of trial 1 of the old self-teacher (no records yet: the same policy for every arm)."""
    out = a.out or RUNS / a.server
    for bench in PARTS[a.part]:
        pack = 'st_alf__*.tar.gz' if bench == 'valid_unseen' else f"tgb_{bench[:3]}__*.tar.gz"
        src = {}
        for name, q, data in packed(pack, r'st_all[^/]*/([^/]+)/results/task_(\d+)_run_01\.json$'):
            assert int(q[2]) not in src, name
            src[int(q[2])] = (q[1], data)
        for arm in arms(a.part):
            n = same = 0
            for t in games(a.server, bench):
                room, data = src[t]
                d = out / bench / TAGS[arm] / room / 'results' / f'task_{t:04d}_run_01.json'
                if d.exists():
                    assert d.read_bytes() == data, f'{d} differs from the shared trial 1'
                    same += 1
                    continue
                assert not a.check, f'{d} missing'
                d.parent.mkdir(parents=True, exist_ok=True)
                d.with_suffix('.tmp').write_bytes(data)
                d.with_suffix('.tmp').replace(d)
                n += 1
            print(f'{bench} {arm}: {n} trial-1 files copied, {same} there and identical')


def status(a):
    n = m = 0
    for part in ([a.part] if a.part else PARTS):
        for bench in PARTS[part]:
            g = set(games(a.server, bench))
            for arm in arms(part):
                k = sum(int(f.name[5:9]) in g for f in (RUNS / a.server / bench / TAGS[arm]).glob('*/results/task_*_run_*.json'))
                n, m = n + k, m + 5 * len(g)
                print(f'{bench:13s} {NAMES[arm]:20s} {k}/{5 * len(g)}')
    print(('DONE' if n == m else 'LEFT'), f'{n}/{m}')


def smoke(a):
    ok, am = True, lambda v: max(range(len(v)), key=lambda i: v[i])
    for bench in ('jericho', 'sciworld', 'valid_unseen'):
        for arm in ('A', 'V', 'D'):
            fs = sorted((a.out / bench / TAGS[arm]).glob('*/results/task_*_run_02.json'))
            if bench == 'valid_unseen' and arm == 'A':
                continue
            good, n_v = len(fs) == 1, 0
            for f in fs:
                j = json.loads(f.read_text())
                good &= j['mode'] == 'records' and j['server'] == a.server and j['skills'] == [] and len(j['steps']) > 0
                for x in j['steps']:
                    want = list(x['log_f'])
                    if arm != 'A':
                        want = [q + ((x['v'][i] if arm == 'V' else 0) - 2 if x['tried'][i] else 0) for i, q in enumerate(want)]
                    good &= x['n_records'] > 0 and x['chosen'] == am(want) and x['candidates'][x['chosen']] == x['action']
                    if arm == 'V':
                        good &= [v is not None for v in x['v']] == x['tried']
                        n_v += sum(x['tried'])
                good &= arm != 'V' or j['counters'].get('n_value_calls', 0) == n_v
            print(f"{'ok  ' if good else 'FAIL'} {bench:13s} {NAMES[arm]:20s} steps {[len(json.loads(f.read_text())['steps']) for f in fs]}"
                  + (f' value calls {n_v}' if arm == 'V' else ''))
            ok &= good
    print('SMOKE PASSED' if ok else 'SMOKE FAILED')
    sys.exit(0 if ok else 1)


def ci(d):
    rng, n = random.Random(0), len(d)
    v = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
    return sum(d) / n, v[250], v[9749]


def final(a):
    S = {}  # bench -> arm -> {(task, trial): score}
    rx = r'/(jericho|sciworld|valid_unseen)/(records_[^/]+)/[^/]+/results/task_(\d+)_run_(\d+)\.json$'
    inv = {v: k for k, v in TAGS.items()}
    for pattern in ('erv_text__*.tar.gz', 'erv_alf__*.tar.gz', 'er_alf_A__*.tar.gz'):
        for name, q, data in packed(pattern, rx):
            j = json.loads(data)
            s = float(j['success']) if q[1] == 'valid_unseen' else j['score'] / j['max_score']
            d = S.setdefault(q[1], {}).setdefault(inv[q[2]], {})
            assert (int(q[3]), int(q[4])) not in d, name
            d[(int(q[3]), int(q[4]))] = 100 * s
    size, useful, beats = {'jericho': 10, 'sciworld': 100, 'valid_unseen': 134}, [], []
    for bench, n in size.items():
        X = S.get(bench, {})
        full = [k for k in 'AVD' if len(X.get(k, {})) == 5 * n]
        print(f'\n## {bench}: {n} tasks' + ('' if len(full) == 3 else f"; NOT COMPLETE {({k: len(v) for k, v in X.items()})}"))
        if 'A' not in full:
            continue
        ids = sorted({t for t, _ in X['A']})
        m = {k: [sum(X[k][(t, r)] for r in range(2, 6)) / 4 for t in ids] for k in full}
        print('| arm | t1 | t2 | t3 | t4 | t5 | mean t2-5 | - A |\n|' + '---|' * 8)
        for k in full:
            print(f'| {NAMES[k]} | ' + ' | '.join(f'{sum(X[k][(t, r)] for t in ids) / n:.1f}' for r in range(1, 6))
                  + f' | {sum(m[k]) / n:.1f} | ' + ('-' if k == 'A' else '{:+.1f} [{:+.1f}, {:+.1f}]'.format(*ci([x - y for x, y in zip(m[k], m['A'])]))) + ' |')
        if 'V' in full:
            useful.append(ci([x - y for x, y in zip(m['V'], m['A'])])[1] > 0)
        if 'V' in full and 'D' in full:
            r = ci([x - y for x, y in zip(m['V'], m['D'])])
            beats.append(r[0] > 0)
            print('V - D: {:+.1f} [{:+.1f}, {:+.1f}]'.format(*r))
    if len(useful) == len(beats) == 3:
        print(f"\nuseful in {sum(useful)} of 3 -> method {'ACCEPTED' if all(useful) else 'NOT accepted'}; V above D in {sum(beats)} of 3")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('seed', 'status', 'smoke', 'final'))
    p.add_argument('--server')
    p.add_argument('--part', choices=tuple(PARTS))
    p.add_argument('--out', type=Path)
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    dict(seed=seed, status=status, smoke=smoke, final=final)[a.what](a)
