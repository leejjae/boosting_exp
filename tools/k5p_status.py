"""Progress of the K5 proposed run on one server (or all, after merging): trials per slot and site, success so far,
ETA in KST. The ETA scales the remaining tasks' estimates (assign/task_minutes.json) by the speed observed so far.

  .venv/bin/python tools/k5p_status.py --server a3090
  .venv/bin/python tools/k5p_status.py --server a3090 --watch 1800
"""
import argparse
import json
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'experiments/webarena_skill_sd/runs/k5p'
KST = timezone(timedelta(hours=9))


def report(server):
    assign = json.loads((REPO / 'assign/k5_proposed.json').read_text())
    minutes = json.loads((REPO / 'assign/task_minutes.json').read_text())['minutes']
    arm, now = assign['arm'], datetime.now(timezone.utc)
    print(f"== {now.astimezone(KST):%Y-%m-%d %H:%M} KST  {arm} on {server}")
    tot_done = tot_exp = tot_succ = 0
    eta_all = now
    for slot, sites in assign['slots'].items():
        if slot.split('-')[0] != server:
            continue
        alive = subprocess.run(['pgrep', '-f', f'launch_skill[.]py .*--slot {slot}'], capture_output=True).returncode == 0
        parts = []
        for site, ids in sites.items():
            res = {}
            for p in (OUT / slot / arm / site / 'results').glob('task_*_trial_*.json'):
                r = json.loads(p.read_text())
                res[(r['task_id'], r['trial'])] = r
            exp = len(ids) * 5
            succ = sum(bool(r.get('success')) for r in res.values())
            bad = sum(r.get('status') != 'complete' for r in res.values())
            est = {t: minutes[site][str(t)] / 5 for t in ids}  # minutes per trial
            done_est = sum(est[t] for t, _ in res)
            actual = sum(r.get('elapsed_seconds', 0) for r in res.values()) / 60
            speed = actual / done_est if done_est else 1.0
            remaining = sum(est[t] for t in ids for k in range(1, 6) if (t, k) not in res) * speed
            eta = now + timedelta(minutes=remaining)
            if len(res) < exp:
                eta_all = max(eta_all, eta)
            tot_done += len(res); tot_exp += exp; tot_succ += succ
            parts.append(f"{site} {len(res)}/{exp} succ {succ}" + (f" infra {bad}" if bad else '')
                         + (f" eta {eta.astimezone(KST):%H:%M}" if len(res) < exp else ' done'))
        print(f"{slot:8s} [{'running' if alive else 'stopped'}] " + ' | '.join(parts))
    print(f"total {tot_done}/{tot_exp} trials, success {tot_succ}" +
          (f", server eta {eta_all.astimezone(KST):%m-%d %H:%M} KST" if tot_done < tot_exp else ''))
    if tot_exp and tot_done == tot_exp:
        print(f'COMPLETE {server}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', required=True, choices=('s5090', 'a3090', 'b3090'))
    p.add_argument('--watch', type=int, default=0, help='seconds between reports')
    a = p.parse_args()
    while True:
        report(a.server)
        if not a.watch:
            return
        time.sleep(a.watch)


if __name__ == '__main__':
    main()
