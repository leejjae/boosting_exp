"""Pilot comparison (GUIDE_TGP.md): the text-game wmean_nomask run (runs/tg) and the pilot arms (runs/tgp) on the
tasks every arm has finished. Trial 1 is the same copied file in all of them (checked), so trials 2-5 differ only by
the arm. Two decimals; differences vs wmean_nomask are paired over tasks with a bootstrap 95% CI.

  .venv_tg/bin/python tools/tgp_compare.py --server s5090 [--bench sciworld] [--arms wmean_inj2,...]
"""
import argparse
import glob
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TG = REPO / 'experiments/textgame_skill_sd'
sys.path.insert(0, str(TG))
from launch_text import ARMS, tag_of  # noqa: E402

BASE = 'wmean_nomask'
PILOT = ('wmean_inj2', 'wmean_proc', 'wmean_proc_inj2', 'wmean_ka7')


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float('nan')


def load(server, bench, arm):
    root = TG / ('runs/tg' if arm == BASE else 'runs/tgp') / server / bench / tag_of(sys.executable, bench, arm)
    out = {}
    for f in glob.glob(str(root / '*/results/task_*_run_*.json')):
        r = json.loads(Path(f).read_text())
        out[(r['task_index'], r['repeat'])] = r
    return out


def boot(d, n=10000, seed=0):
    rng = random.Random(seed)
    xs = sorted(mean(rng.choices(d, k=len(d))) for _ in range(n))
    return xs[int(0.025 * n)], xs[int(0.975 * n) - 1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', default='s5090')
    p.add_argument('--bench', default='sciworld', choices=('jericho', 'sciworld'))
    p.add_argument('--arms', default=','.join(PILOT))
    a = p.parse_args()
    D = {BASE: load(a.server, a.bench, BASE)}
    for arm in a.arms.split(','):
        assert arm in ARMS, arm
        d = load(a.server, a.bench, arm)
        if d:
            D[arm] = d
    arms = list(D)
    full = {arm: {t for (t, k) in D[arm] if all((t, j) in D[arm] for j in range(1, 6))} for arm in arms}
    C = sorted(set.intersection(*full.values()))
    print(f'{a.bench} {a.server}: tasks with 5 trials ' + ', '.join(f'{x} {len(full[x])}' for x in arms)
          + f' -> common {len(C)}')
    if not C:
        return
    bad = [t for t in C for x in arms[1:] if D[x][(t, 1)]['steps'] != D[BASE][(t, 1)]['steps']]
    print(f'trial 1 identical to {BASE} in every arm: {"yes" if not bad else f"NO ({len(bad)} tasks)"}')
    score = lambda x, t, k: D[x][(t, k)]['score']  # noqa: E731
    succ = lambda x, t, k: 100.0 * bool(D[x][(t, k)]['success'])  # noqa: E731
    print('\nscore per trial | T2-5 | diff vs base T2-5 [95% CI] || success T2-5 | diff [95% CI]')
    for x in arms:
        per = [mean(score(x, t, k) for t in C) for k in range(1, 6)]
        s25 = mean(per[1:])
        u25 = mean(succ(x, t, k) for t in C for k in range(2, 6))
        line = f'  {x:16s} ' + ' / '.join(f'{v:6.2f}' for v in per) + f' | {s25:6.2f}'
        if x != BASE:
            ds = [mean(score(x, t, k) for k in range(2, 6)) - mean(score(BASE, t, k) for k in range(2, 6)) for t in C]
            du = [mean(succ(x, t, k) for k in range(2, 6)) - mean(succ(BASE, t, k) for k in range(2, 6)) for t in C]
            lo, hi = boot(ds)
            ulo, uhi = boot(du)
            line += f' | {mean(ds):+6.2f} [{lo:+6.2f}, {hi:+6.2f}] || {u25:6.2f} | {mean(du):+6.2f} [{ulo:+6.2f}, {uhi:+6.2f}]'
        else:
            line += f' |{"":26s}|| {u25:6.2f} |'
        print(line)
    print('\nkeeping and losing: success at T5 | any success T1-5 | best-of-5 score | success lost in the next trial')
    for x in arms:
        lost = [not D[x][(t, k + 1)]['success'] for t in C for k in range(1, 5) if D[x][(t, k)]['success']]
        print(f'  {x:16s} {mean(succ(x, t, 5) for t in C):6.2f} | '
              f'{100 * mean(any(D[x][(t, k)]["success"] for k in range(1, 6)) for t in C):6.2f} | '
              f'{mean(max(score(x, t, k) for k in range(1, 6)) for t in C):6.2f} | {100 * mean(lost):6.2f}')
    print('\ntrials 2-5 steps: teacher changed the choice | steps with injected actions | injected action chosen')
    for x in arms:
        st = [s for t in C for k in range(2, 6) for s in D[x][(t, k)]['steps']]
        inj = [s for s in st if s.get('injected')]
        print(f'  {x:16s} {100 * mean(s["chosen"] != s["base_choice"] for s in st):6.2f} | '
              f'{100 * len(inj) / len(st):6.2f} | {100 * mean(bool(s.get("injected_chosen")) for s in inj):6.2f}')


if __name__ == '__main__':
    main()
