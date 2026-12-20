"""Pilot comparison (GUIDE_TGP.md): the text-game base runs (runs/tg: wmean_nomask, and ema_nomask for the ema_* arms)
and the pilot arms (runs/tgp) on the tasks every arm has finished. Trial 1 of a pilot arm is the copied file of its base
(checked), so trials 2-5 differ only by the arm. Two decimals; differences vs the base are paired over tasks with a
bootstrap 95% CI.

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
from launch_text import ARMS, base_of, tag_of  # noqa: E402

BASES = ('wmean_nomask', 'ema_nomask')
PILOT = ('wmean_inj2', 'wmean_proc', 'wmean_proc_inj2', 'wmean_ka7', 'ema_inj2', 'ema_proc', 'ema_proc_inj2', 'ema_ka7',
         'wmean_rne', 'wmean_inj2_rne', 'ema_rne', 'ema_inj2_rne')


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float('nan')


def load(server, bench, arm):
    root = TG / ('runs/tg' if arm in BASES else 'runs/tgp') / server / bench / tag_of(sys.executable, bench, arm)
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
    D = {}
    for arm in a.arms.split(','):
        assert arm in ARMS and arm not in BASES, arm
        d = load(a.server, a.bench, arm)
        if d:
            D[arm] = d
    used = [b for b in BASES if any(base_of(x) == b for x in D)]
    D = {**{b: load(a.server, a.bench, b) for b in used}, **D}
    arms = [x for b in used for x in (b, *[y for y in D if y not in BASES and base_of(y) == b])]
    full = {arm: {t for (t, k) in D[arm] if all((t, j) in D[arm] for j in range(1, 6))} for arm in arms}
    C = sorted(set.intersection(*full.values()))
    print(f'{a.bench} {a.server}: tasks with 5 trials ' + ', '.join(f'{x} {len(full[x])}' for x in arms)
          + f' -> common {len(C)}')
    if not C:
        return
    bad = [t for t in C for x in arms if x not in BASES and D[x][(t, 1)]['steps'] != D[base_of(x)][(t, 1)]['steps']]
    print(f'trial 1 identical to the base in every arm: {"yes" if not bad else f"NO ({len(bad)} tasks)"}')
    score = lambda x, t, k: D[x][(t, k)]['score']  # noqa: E731
    succ = lambda x, t, k: 100.0 * bool(D[x][(t, k)]['success'])  # noqa: E731
    print('\nscore per trial | T2-5 | diff vs its base T2-5 [95% CI] || success T2-5 | diff [95% CI]')
    for x in arms:
        per = [mean(score(x, t, k) for t in C) for k in range(1, 6)]
        s25 = mean(per[1:])
        u25 = mean(succ(x, t, k) for t in C for k in range(2, 6))
        line = f'  {x:16s} ' + ' / '.join(f'{v:6.2f}' for v in per) + f' | {s25:6.2f}'
        if x not in BASES:
            b = base_of(x)
            ds = [mean(score(x, t, k) for k in range(2, 6)) - mean(score(b, t, k) for k in range(2, 6)) for t in C]
            du = [mean(succ(x, t, k) for k in range(2, 6)) - mean(succ(b, t, k) for k in range(2, 6)) for t in C]
            lo, hi = boot(ds)
            ulo, uhi = boot(du)
            line += f' | {mean(ds):+6.2f} [{lo:+6.2f}, {hi:+6.2f}] || {u25:6.2f} | {mean(du):+6.2f} [{ulo:+6.2f}, {uhi:+6.2f}]'
        else:
            line += f' |{"":26s}|| {u25:6.2f} |'
        print(line)
    print('\nT5 score diff vs its base [95% CI] | tasks better / worse / same')
    for x in arms:
        if x not in BASES:
            d = [score(x, t, 5) - score(base_of(x), t, 5) for t in C]
            lo, hi = boot(d)
            print(f'  {x:16s} {mean(d):+6.2f} [{lo:+6.2f}, {hi:+6.2f}] | {sum(v > 0 for v in d)} / '
                  f'{sum(v < 0 for v in d)} / {sum(v == 0 for v in d)}')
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
