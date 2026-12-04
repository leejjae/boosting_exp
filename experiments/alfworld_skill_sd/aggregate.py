"""Aggregate skill-SD runs and the existing valid_unseen-134 5-trial baselines (spec 8.3).

Success per trial (OVERALL = unweighted mean of the 4 rooms, micro = over tasks), Average
(all trials) / Final (trial 5); for skill-SD variants also mean steps, repeated-step ratio in
failed episodes, share of candidates with a non-zero R, and share of steps with a switched-off term.

  python experiments/alfworld_skill_sd/aggregate.py [--runs runs_skill_sd/valid_unseen] [--baselines]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent  # imported layout (IMPORT_NOTES.md)
ROOMS = ('kitchen', 'living_room', 'bathroom', 'bedroom')
BASELINES = {  # name -> glob under runs_valid_unseen (same 134 cohort, 5 trials)
    'Method1 EMA (Reflector f_k)': 'ema/beta_1/*/results/*.json',
    'Method1 mean (Reflector f_k)': 'mean/beta_1/*/results/*.json',
    'ReAct 2-shot': 'react/results/*/*.json', 'ReAct 0-shot': 'react0/results/*/*.json',
    'Reflexion': 'reflexion/**/results/*.json', 'EvoTest': 'evotest/**/results/*.json',
    'AWM': 'awm/**/results/*.json', 'JitRL': 'jitrl/*/results/*.json',
}


def table(records):
    """records: [(room, task, trial, success)] -> dict of per-trial OVERALL/micro and Avg/Final."""
    by = defaultdict(list)
    for room, _task, k, s in records:
        by[(room, k)].append(s)
    trials = sorted({k for _, _, k, _ in records})
    rooms = [r for r in ROOMS if any((r, k) in by for k in trials)]
    overall = {k: 100 * sum(sum(by[(r, k)]) / len(by[(r, k)]) for r in rooms if by[(r, k)]) / len(rooms)
               for k in trials}
    micro = {k: 100 * sum(sum(by[(r, k)]) for r in rooms) / max(1, sum(len(by[(r, k)]) for r in rooms))
             for k in trials}
    n_tasks = len({(r, t) for r, t, _, _ in records})
    return dict(n_tasks=n_tasks, n_eps=len(records), overall=overall, micro=micro,
                avg=sum(overall.values()) / len(overall), final=overall.get(5))


def load(paths):
    recs, extra = [], defaultdict(list)
    for p in paths:
        d = json.loads(p.read_text())
        if d.get('status', 'complete') != 'complete':
            continue
        room = d.get('target') or d.get('room_type') or d.get('room')
        task = d.get('task_index', d.get('index'))
        k = d.get('repeat', d.get('trial'))
        recs.append((room, task, k, bool(d['success'])))
        steps = d.get('steps') or []
        if steps and 'cases' in steps[0]:
            extra['steps'].append(len(steps))
            if not d['success']:
                extra['repeat'].append(sum(bool(s.get('repeat')) for s in steps) / len(steps))
            nz = [x != 0 for s in steps for x in (s.get('R') or [])]
            extra[f'R_nonzero_t{k}'] += nz
            extra[f'off_t{k}'] += [bool(s.get('switched_off')) for s in steps]
            extra[f'skill_t{k}'] += [any((s.get('n_skills') or {}).values()) for s in steps]
    return recs, extra


def fmt(name, t, extra=None):
    trials = ' '.join(f"{t['overall'][k]:5.1f}" for k in sorted(t['overall']))
    line = f"{name:34s} n={t['n_tasks']:3d}/{t['n_eps']:3d}  t1..t5 [{trials}]  Avg {t['avg']:5.1f}"
    line += f"  Final {t['final']:5.1f}" if t['final'] is not None else ''
    if extra:
        m = lambda v: f'{100 * sum(v) / len(v):.0f}' if v else '-'
        line += (f"\n{'':34s} steps {sum(extra['steps']) / len(extra['steps']):.1f}  repeat(fail) {m(extra['repeat'])}%"
                 f"  R!=0 by trial {[m(extra[f'R_nonzero_t{k}']) for k in range(1, 6)]}"
                 f"  skill-steps {[m(extra[f'skill_t{k}']) for k in range(1, 6)]}"
                 f"  off-steps {[m(extra[f'off_t{k}']) for k in range(1, 6)]}")
    return line


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', type=Path, default=ROOT / 'runs/valid_unseen')
    p.add_argument('--baselines', action='store_true')
    args = p.parse_args()
    print('OVERALL = unweighted mean of 4 rooms (%), Avg = mean over trials, Final = trial 5')
    if args.runs.exists():
        for var in sorted(d for d in args.runs.iterdir() if d.is_dir()):
            recs, extra = load(var.glob('*/results/*.json'))
            if recs:
                print(fmt(var.name, table(recs), extra))
    if args.baselines:
        for name, g in BASELINES.items():
            recs, _ = load((ROOT / 'runs_valid_unseen').glob(g))
            if recs:
                print(fmt(name, table(recs)))


if __name__ == '__main__':
    main()
