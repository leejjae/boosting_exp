"""Progress of the two arms: trials per site, success so far, ETA (KST).

  .venv/bin/python tools/progress.py            # once
  .venv/bin/python tools/progress.py --watch 1800  # every 30 min
"""
import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN = REPO / 'experiments/webarena_skill_sd/runs/main'
ARMS = ('skill_nostate_K5_boost_seed', 'skill_nostate_K5_maskoff_seed_gatemention')
TOTAL = dict(shopping=225, shopping_admin=175, gitlab=150, reddit=95)
KST = timezone(timedelta(hours=9))


def report():
    now = datetime.now(timezone.utc)
    print(f'== {now.astimezone(KST):%Y-%m-%d %H:%M} KST')
    for arm in ARMS:
        line, done_all, eta_all = [], 0, None
        for site, total in TOTAL.items():
            rs = [json.loads(p.read_text()) for p in (MAIN / arm / site / 'results').glob('task_*_trial_*.json')]
            n, succ = len(rs), sum(bool(r.get('success')) for r in rs)
            done_all += n
            stamps = sorted(datetime.fromisoformat(r['completed_utc']) for r in rs if r.get('completed_utc'))
            eta = None
            if n < total and len(stamps) >= 2:
                eta = now + timedelta(seconds=(stamps[-1] - stamps[0]).total_seconds() / (len(stamps) - 1) * (total - n))
                eta_all = max(eta_all or eta, eta)
            line.append(f'{site} {n}/{total} succ {succ}' + (f' eta {eta.astimezone(KST):%m/%d %H:%M}' if eta else ''))
        print(f'{arm}: {done_all}/645' + (f'  (arm eta {eta_all.astimezone(KST):%m/%d %H:%M} KST)' if eta_all else ''))
        print('   ' + ' | '.join(line))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--watch', type=int, default=0, help='seconds between reports')
    a = p.parse_args()
    while True:
        report()
        if not a.watch:
            return
        time.sleep(a.watch)


if __name__ == '__main__':
    main()
