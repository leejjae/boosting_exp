"""Tables for the WebArena-Lite baseline runs (reads the trial JSONs only).

Average = success rate over all trials (tasks x 5); Final = success rate at trial 5.
Columns: the four sites, All (129 tasks pooled) and the per-site mean. Also reported per task
type, the share of state-change trials that were already satisfied at trial start
(pre_satisfied), end reasons, and the self-judge accuracy of Reflexion / EvoTest / AWM.

  python experiments/webarena_baselines/aggregate.py              # complete streams only
  python experiments/webarena_baselines/aggregate.py --progress   # trial counts per stream
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from common import RUNS, SITES, load_plan

ARMS = ('react0', 'reflexion', 'evotest', 'awm', 'jitrl', 'jitrl_qwen')
TYPES = ('info_lookup', 'state_change', 'navigation')


def load(out, arm, site):
    d = out / arm / site / 'results'
    return [json.loads(p.read_text()) for p in sorted(d.glob('task_*_trial_*.json'))] if d.exists() else []


def rate(rows):
    return 100.0 * sum(r['success'] for r in rows) / len(rows) if rows else float('nan')


def fmt(rows, trials):
    final = [r for r in rows if r['trial'] == trials]
    return f'{rate(rows):6.2f} / {rate(final):6.2f}' if rows else '      -      '


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=RUNS / 'main')
    p.add_argument('--progress', action='store_true')
    p.add_argument('--allow_incomplete', action='store_true')
    args = p.parse_args()
    plan = load_plan()
    trials = plan['trials']
    need = Counter(t['site'] for t in plan['tasks'])

    if args.progress:
        for arm in ARMS:
            counts = {s: len(load(args.out, arm, s)) for s in SITES}
            if any(counts.values()):
                total = sum(counts.values())
                print(f'{arm:10s} ' + '  '.join(f'{s} {counts[s]}/{need[s] * trials}' for s in SITES)
                      + f'  total {total}/{len(plan["tasks"]) * trials}')
        return

    print(f'Success rate, Average / Final (trial {trials})\n')
    header = f"{'arm':10s} " + ' '.join(f'{s} ({need[s]})'.center(15) for s in SITES) + '   All (129)    site-mean'
    print(header)
    detail = {}
    for arm in ARMS:
        by_site = {s: load(args.out, arm, s) for s in SITES}
        if not any(by_site.values()):
            continue
        complete = all(len(by_site[s]) == need[s] * trials for s in SITES)
        if not complete and not args.allow_incomplete:
            print(f'{arm:10s} incomplete ({sum(map(len, by_site.values()))} trials); --allow_incomplete to show')
            continue
        rows = [r for s in SITES for r in by_site[s]]
        avg_mean = sum(rate(by_site[s]) for s in SITES) / 4
        fin_mean = sum(rate([r for r in by_site[s] if r['trial'] == trials]) for s in SITES) / 4
        print(f'{arm:10s} ' + ' '.join(fmt(by_site[s], trials).center(15) for s in SITES)
              + f'  {fmt(rows, trials)}  {avg_mean:6.2f} / {fin_mean:6.2f}')
        detail[arm] = rows

    print('\nBy task type (all sites), Average / Final')
    print(f"{'arm':10s} " + ' '.join(f'{t}'.center(15) for t in TYPES))
    for arm, rows in detail.items():
        print(f'{arm:10s} ' + ' '.join(fmt([r for r in rows if r['task_type'] == t], trials).center(15)
                                       for t in TYPES))

    print('\nState-change trials: pre_satisfied at start / success among not-pre-satisfied (Average)')
    for arm, rows in detail.items():
        st = [r for r in rows if r['task_type'] == 'state_change']
        pre = [r for r in st if r['pre_satisfied']]
        fresh = [r for r in st if not r['pre_satisfied']]
        print(f'{arm:10s} pre_satisfied {len(pre)}/{len(st)}   success(not pre) {rate(fresh):6.2f}')

    print('\nEnd reasons')
    for arm, rows in detail.items():
        print(f'{arm:10s} ' + ', '.join(f'{k} {v}' for k, v in Counter(r['end_reason'] for r in rows).most_common()))

    print('\nSelf-judge vs evaluation (methods that judge)')
    for arm, rows in detail.items():
        pairs = [(r['method_log']['judge']['judged_success'], r['success']) for r in rows
                 if r.get('method_log') and r['method_log'].get('judge')]
        if pairs:
            acc = sum(a == b for a, b in pairs) / len(pairs)
            fp = sum(a and not b for a, b in pairs)
            fn = sum(b and not a for a, b in pairs)
            print(f'{arm:10s} accuracy {100 * acc:6.2f}  false-positive {fp}  false-negative {fn}  (n={len(pairs)})')


if __name__ == '__main__':
    main()
