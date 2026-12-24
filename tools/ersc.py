"""GUIDE_ERSC.md: trial-1 copies, status, smoke check and tables (Jericho library, zork1, zork3; 25 trials).
  python tools/ersc.py seed|status|smoke --server a3090 [--out DIR] [--check]
  python tools/ersc.py table [--partial]    # results/ersc__*.tar.gz, or with --partial the local runs so far
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools'))
from erv import packed  # noqa: E402

RUNS = REPO / 'experiments/textgame_skill_sd/runs/ersc'
N = 25
RULE = {'A': 'st', 'V': 'val_b1_c2', 'D': 'pen_c2'}
CASE = {'sc0': 'case 1, no score', 'sc1': 'case 2, [score +N]'}
TAGS = {(c, a): f'records_label_{r}_K5_seed_{c}_rl45000' for c in CASE for a, r in RULE.items()}
# GUIDE_ERSC.md section 5: the value rule without the bonus, own folder and pack (--cap)
CAP = {(c, 'V2'): f'records_label_valcap_b1_c2_K5_seed_{c}_rl45000' for c in CASE}
RX = r'jericho/(records_[^/]+)/([^/]+)/results/task_(\d+)_run_(\d+)\.json$'


def tasks(server):
    return [t for s in json.loads((REPO / 'assign/ersc.json').read_text())['servers'][server]['jericho']['streams'] for t in s['tasks']]


def seed(a):
    """Trial 1 of every arm and both cases = the old self-teacher's; its responses are rewritten when it is read."""
    src = {int(q[2]): (q[1], d) for _, q, d in packed('tgb_jer__*.tar.gz', r'/st_all[^/]*/([^/]+)/results/task_(\d+)_run_01\.json$')}
    n = same = 0
    for tag in TAGS.values():
        for t in tasks(a.server):
            f = (a.out or RUNS / a.server) / 'jericho' / tag / src[t][0] / 'results' / f'task_{t:04d}_run_01.json'
            if f.exists():
                assert f.read_bytes() == src[t][1], f'{f} differs from the shared trial 1'
                same += 1
                continue
            assert not a.check, f'{f} missing'
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(src[t][1])
            n += 1
    print(f'{n} trial-1 files copied, {same} there and identical')


def status(a):
    n, m = 0, len(TAGS) * len(tasks(a.server)) * N
    for (c, arm), tag in TAGS.items():
        k = [len(list((RUNS / a.server / 'jericho' / tag).glob(f'*/results/task_{t:04d}_run_*.json'))) for t in tasks(a.server)]
        n += sum(k)
        print(f'{CASE[c]:20s} {arm}  ' + '  '.join(f'game {t}: {x}/{N}' for t, x in zip(tasks(a.server), k)))
    print('DONE' if n == m else 'LEFT', f'{n}/{m}')


def smoke(a):
    ok = True
    for (c, arm), tag in TAGS.items():
        for f in sorted((a.out / 'jericho' / tag).glob('*/results/*_run_02.json')) or [None]:
            j = json.loads(f.read_text()) if f else None
            good = bool(j) and j['mode'] == 'records' and j['server'] == a.server and j['score_text'] == dict(sc0='hide', sc1='show')[c] \
                and j['record_limit'] == 45000 and j['inject'] == j['inject_score'] == 0 and not j['score_block']
            for s in j['steps'] if j else []:
                good &= 'score has' not in s['next_observation'].lower() and s['n_records_shown'] <= s['n_records']
                good &= s['next_observation'].startswith('[score ') == (c == 'sc1' and bool(s['reward']))
                add = [((min(s['v'][i], 2) if arm == 'V2' else s['v'][i] if arm == 'V' else 0) - 2 if t and arm != 'A' else 0) for i, t in enumerate(s['tried'])]
                w = [q + x for q, x in zip(s['log_f'], add)]
                good &= s['chosen'] == max(range(len(w)), key=lambda i: w[i])
            print(f"{'ok  ' if good else 'FAIL'} {CASE[c]:20s} {arm} {f.parts[-3] if f else '-'} steps {len(j['steps']) if j else 0}"
                  f" score steps {sum(bool(s['reward']) for s in j['steps']) if j else 0}")
            ok &= good
    print('SMOKE PASSED' if ok else 'SMOKE FAILED')
    sys.exit(0 if ok else 1)


def table(a):
    import re
    arms = {**TAGS, **CAP}
    inv, S = {v: k for k, v in arms.items()}, {}
    if a.partial:
        items = ((q, f.read_bytes()) for f in RUNS.parent.glob('ersc*/*/jericho/*/*/results/*.json') if (q := re.search(RX, str(f))))
    else:
        items = ((q, d) for _, q, d in (x for g in ('ersc__*.tar.gz', 'ersc_cap__*.tar.gz') for x in packed(g, RX)))
    for q, d in items:
        j = json.loads(d)
        S.setdefault(q[2], {}).setdefault(inv[q[1]], {})[int(q[4])] = j['score']
    mean = lambda v: sum(v) / len(v) if v else float('nan')  # noqa: E731
    for g in sorted(S):
        print(f'\n## {g} (trial 1: {next(iter(S[g].values()))[1]})\n| case | arm | trials | 2-5 | 6-10 | 11-15 | 16-20 | 21-25 | mean 2-25 | best |\n|' + '---|' * 10)
        for (c, arm) in sorted(arms):
            x = S[g].get((c, arm), {})
            cut = [mean([x[r] for r in range(i, k + 1) if r in x]) for i, k in ((2, 5), (6, 10), (11, 15), (16, 20), (21, 25), (2, 25))]
            print(f'| {CASE[c]} | {arm} | {len(x)} | ' + ' | '.join('-' if v != v else f'{v:.1f}' for v in cut) + f' | {max(x.values(), default=0)} |')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('seed', 'status', 'smoke', 'table'))
    p.add_argument('--server')
    p.add_argument('--out', type=Path)
    p.add_argument('--check', action='store_true')
    p.add_argument('--partial', action='store_true')
    p.add_argument('--cap', action='store_true')
    a = p.parse_args()
    if a.cap:
        TAGS, RUNS = CAP, RUNS.with_name('ersc_cap')
    dict(seed=seed, status=status, smoke=smoke, table=table)[a.what](a)
