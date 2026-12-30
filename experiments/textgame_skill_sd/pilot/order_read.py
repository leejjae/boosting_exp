#!/usr/bin/env python3
"""Stage 1 of specification_order_average.md: what the order of the attempts does to the one reader of every attempt.

    order_read.py <gate dir> --again <gate dir of the second scoring> [--boot 2000]

<gate dir> holds the rows of `gate.py run ... --kinds recp+m,recp+p8` (one jsonl per replayed attempt of a self-teacher
baseline stream): per scored step log p, the log ratios of the reader in the order by time ([recp+m]['one']) and of up to 8
readers in drawn orders ([recp+p8]['r'], ['orders']).  --again holds a second scoring of log p and recp+m of the same steps.
log q^(m) = log p + r, normalised over the candidates.  The value "M readers" is the mean of the log q of M of the drawn
orders, averaged over every choice of M among them (all of them when fewer were drawn).

Printed per game and per number of earlier attempts (2-8: only the order differs; 20-30: the budget also cuts attempts):
  1  the share of scored steps where an order can change (two or more earlier attempts have a block there)
  2  how often two orders choose different actions (mean over the pairs of orders)            } over the steps of 1
  3  how often the order by time, scored twice, chooses different actions                      }
  4  the last term of theorem 1, (1/M) sum_m KL(pi || q^(m)) = -log sum_a exp(mean_m log q^(m)(a)): pairs of orders, the same
     order scored twice, M = 4
  5  how often a candidate that gains points is chosen: pi_1, the order by time, M = 1, 2, 4, 8
  6  -log of the probability given to the candidates that gain points, the same six
  7  how often a harmful candidate (ends the attempt or loses points) is chosen, the same six
  8  condition 1 of theorem 2, per pair (a candidate that gains points, another candidate): the mean log q over all drawn
     orders is higher for the one that gains points.  For the pairs where it holds and where it fails: how often M = 1
     and M = 4 put the one that gains points higher
  9  the order by time minus M = 1 (on 5 and 6)
The labels (points, end of the attempt) come from the engine (gate.py) and reach no prompt.  `xyzzy` is not counted as
a candidate that gains points.  95% intervals: bootstrap over the replayed attempts.
"""
import glob
import itertools
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path


def opt(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def lse(v):
    m = max(v)
    return m + math.log(sum(math.exp(x - m) for x in v))


def normed(v):
    z = lse(v)
    return [x - z for x in v]


def argmax(v):
    return max(range(len(v)), key=lambda i: v[i])


def pool(lqs):
    """the mean of the log q of several readers, as a log distribution; also the last term of theorem 1 for them"""
    n = len(lqs[0])
    m = [sum(q[a] for q in lqs) / len(lqs) for a in range(n)]
    z = lse(m)
    return [x - z for x in m], -z


def subsets(k, m, cap=70):
    c = list(itertools.combinations(range(k), min(m, k)))
    return c if len(c) <= cap else random.Random(k * 100 + m).sample(c, cap)


MS = (1, 2, 4, 8)
WAYS = ['pi_1', 'by time'] + [f'M={m}' for m in MS]


def step_values(row, again):
    """-> {metric: (numerator, denominator)} of one scored step"""
    out = {}
    lp = normed(row['log_p'])
    n = len(lp)
    pk = row.get('recp+p8') or {}
    orders = [normed([p + x for p, x in zip(row['log_p'], pk['r'][m])]) for m in sorted(pk.get('r') or {}, key=int)]
    one = (row.get('recp+m') or {}).get('one')
    chrono = normed([p + x for p, x in zip(row['log_p'], one)]) if one else lp
    K = len(orders)
    out['1 steps where an order can change'] = (K >= 2, 1)
    by_m = {m: [pool([orders[i] for i in c]) for c in subsets(K, m)] if K else [(lp, 0.0)] for m in MS}
    if K >= 2:
        pairs = list(itertools.combinations(range(K), 2))
        out['2 two orders choose different actions'] = (sum(argmax(orders[i]) != argmax(orders[j]) for i, j in pairs) / len(pairs), 1)
        out['4 last term of theorem 1, pairs of orders'] = (sum(pool([orders[i], orders[j]])[1] for i, j in pairs) / len(pairs), 1)
        out['4 last term of theorem 1, M=4'] = (sum(z for _, z in by_m[4]) / len(by_m[4]), 1)
        if again is not None and (again.get('recp+m') or {}).get('one') and one:
            c2 = normed([p + x for p, x in zip(again['log_p'], again['recp+m']['one'])])
            out['3 the order by time scored twice chooses different actions'] = (argmax(chrono) != argmax(c2), 1)
            out['4 last term of theorem 1, the same order twice'] = (pool([chrono, c2])[1], 1)
            out['3b pi_1 scored twice chooses different actions'] = (argmax(lp) != argmax(normed(again['log_p'])), 1)
    lab = row['label']
    good = [a for a in range(n) if lab[a]['reward'] > 0 and row['candidates'][a].strip().lower() != 'xyzzy']
    bad = [a for a in range(n) if lab[a]['done'] or lab[a]['reward'] < 0]
    dist = {'pi_1': [(lp, 0.0)], 'by time': [(chrono, 0.0)], **{f'M={m}': by_m[m] for m in MS}}
    for tag, idx, name in (('5', good, 'a candidate that gains points is chosen'), ('7', bad, 'a harmful candidate is chosen')):
        if idx and len(idx) < n:
            for sub in ('', ' (steps of 1 only)'):
                if sub and K < 2:
                    continue
                for w in WAYS:
                    out[f'{tag} {name}{sub}: {w}'] = (sum(argmax(q) in idx for q, _ in dist[w]) / len(dist[w]), 1)
    if good and len(good) < n:
        for sub in ('', ' (steps of 1 only)'):
            if sub and K < 2:
                continue
            for w in WAYS:
                out[f'6 -log probability of the candidates that gain points{sub}: {w}'] = (sum(-lse([q[a] for a in good]) for q, _ in dist[w]) / len(dist[w]), 1)
            out[f'9 by time minus M=1, chosen{sub}'] = (out[f'5 a candidate that gains points is chosen{sub}: by time'][0] - out[f'5 a candidate that gains points is chosen{sub}: M=1'][0], 1)
            out[f'9 by time minus M=1, -log probability{sub}'] = (out[f'6 -log probability of the candidates that gain points{sub}: by time'][0]
                                                                 - out[f'6 -log probability of the candidates that gain points{sub}: M=1'][0], 1)
        if K >= 2:
            mu = [sum(q[a] for q in orders) / K for a in range(n)]
            for g in good:
                for b in range(n):
                    if b in good:
                        continue
                    holds = mu[g] > mu[b]
                    out['8 condition 1 holds (pairs)'] = tuple(x + y for x, y in zip(out.get('8 condition 1 holds (pairs)', (0, 0)), (holds, 1)))
                    for m in (1, 4):
                        k = f"8 pairs where it {'holds' if holds else 'fails'}: M={m} puts the one that gains points higher"
                        v = sum(q[g] > q[b] for q, _ in by_m[m]) / len(by_m[m])
                        out[k] = tuple(x + y for x, y in zip(out.get(k, (0, 0)), (v, 1)))
    return out


def main(argv):
    src, again_dir, boot = Path(argv[0]), opt(argv, '--again'), int(opt(argv, '--boot', '2000'))
    per = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0.0, 0.0])))     # group -> file -> metric -> [num, den]
    counts = defaultdict(lambda: [0, 0, 0])
    for f in sorted(glob.glob(str(src / '*.jsonl'))):
        name = Path(f).name
        game, ep = name.rsplit('_ep', 1)[0].rsplit('_', 1)[1], int(name.rsplit('_ep', 1)[1][:2])
        group = (game, '2-8 earlier attempts' if ep <= 9 else '20-30 earlier attempts')
        rows = [json.loads(x) for x in open(f)]
        ag = {}
        if again_dir and (Path(again_dir) / name).exists():
            ag = {r['step']: r for r in map(json.loads, open(Path(again_dir) / name)) if 'log_p' in r}
        counts[group][0] += 1
        for row in rows:
            if 'log_p' not in row:
                continue
            counts[group][1] += 1
            counts[group][2] += any(len(v) < (row['recp+m'].get('attempts_had') or 0) for v in ((row.get('recp+p8') or {}).get('orders') or {}).values())
            for k, (a, b) in step_values(row, ag.get(row['step'])).items():
                per[group][name][k][0] += a
                per[group][name][k][1] += b
    rng = random.Random(0)
    for group in sorted(per):
        files = sorted(per[group])
        keys = sorted({k for f in files for k in per[group][f]}, key=lambda k: (k.split()[0], k))
        print(f'\n== {group[0]}, {group[1]}: {counts[group][0]} replayed attempts, {counts[group][1]} scored steps '
              f'({counts[group][2]} of them with an attempt left out by the budget in some order)')

        def ratio(fs, k):
            num, den = sum(per[group][f][k][0] for f in fs if k in per[group][f]), sum(per[group][f][k][1] for f in fs if k in per[group][f])
            return num / den if den else float('nan')
        draws = [[rng.choice(files) for _ in files] for _ in range(boot)]
        for k in keys:
            v = ratio(files, k)
            bs = sorted(x for x in (ratio(d, k) for d in draws) if x == x)
            lo, hi = (bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]) if bs else (float('nan'),) * 2
            den = sum(per[group][f][k][1] for f in files if k in per[group][f])
            pct = not k.startswith(('4', '6', '9 by time minus M=1, -log'))
            fmt = (lambda x: f'{100 * x:5.1f}%') if pct else (lambda x: f'{x:6.3f}')
            print(f'  {k:95s} {fmt(v)}  [{fmt(lo)}, {fmt(hi)}]  n={den:g}')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
