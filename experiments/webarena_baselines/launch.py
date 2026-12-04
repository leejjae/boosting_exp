"""Run one arm: its four site streams in parallel on one container set, restarting crashed streams.

The arm first claims the set in restore_checks/set_<set>.json (written by check_login.py after
the host restore). A set can be claimed by one arm only; restoring and re-checking it clears the
claim. Each stream resumes from its last committed trial, so a restart loses at most one trial.

  WebArena/.venv/bin/python experiments/webarena_baselines/launch.py --arm react0 --site_set a
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from common import HERE, RESTORE_DIR, RUNS, SITES, atomic, load_plan, now

MAX_RESTARTS = 20  # consecutive restarts without a new committed trial
# Optional per-site qwen3-32b server, e.g. WA_SITE_ACTOR_URLS='{"shopping": "http://localhost:8002/v1"}'
# (2026-11-15: a second identical Qwen3-32B-AWQ server on GPUs 2,3 serves the slowest stream).
SITE_ACTOR_URLS = json.loads(os.environ.get('WA_SITE_ACTOR_URLS', '{}'))


def claim(site_set, arm):
    path = RESTORE_DIR / f'set_{site_set}.json'
    if not path.exists():
        sys.exit(f'{path} missing: restore the set on the host, then run check_login.py.')
    rec = json.loads(path.read_text())
    if not rec.get('ok'):
        sys.exit(f'{path} is not ok; fix the sites and re-run check_login.py.')
    if rec.get('claimed_by') not in (None, arm):
        sys.exit(f'set {site_set} is already claimed by {rec["claimed_by"]}; restore it before reusing it.')
    rec['claimed_by'], rec['claimed_utc'] = arm, rec.get('claimed_utc') or now()
    atomic(path, rec)


def expected_trials(site):
    plan = load_plan()
    return sum(1 for t in plan['tasks'] if t['site'] == site) * plan['trials']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', required=True)
    p.add_argument('--site_set', required=True, choices=('a', 'b', 'c'))
    p.add_argument('--sites', default=','.join(SITES))
    p.add_argument('--out', type=Path, default=RUNS / 'main')
    args = p.parse_args()
    claim(args.site_set, args.arm)

    def start(site):
        d = args.out / args.arm / site
        d.mkdir(parents=True, exist_ok=True)
        f = (d / 'stream.log').open('a')
        cmd = [sys.executable, '-u', str(HERE / 'run.py'), '--arm', args.arm, '--site', site,
               '--site_set', args.site_set, '--out', str(args.out)]
        env = os.environ.copy()
        if site in SITE_ACTOR_URLS:  # same model on another server (load spreading only)
            env['ACTOR_URL'] = SITE_ACTOR_URLS[site]
        return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(HERE), env=env)

    sites = [s for s in args.sites.split(',') if s]
    procs = {s: start(s) for s in sites}
    restarts = {s: 0 for s in sites}
    done_at_restart = {s: -1 for s in sites}
    print(f'[{now()}] {args.arm} on set {args.site_set}: started {sites}', flush=True)
    while procs:
        time.sleep(30)
        for site, proc in list(procs.items()):
            rc = proc.poll()
            if rc is None:
                continue
            done = len(list((args.out / args.arm / site / 'results').glob('task_*_trial_*.json')))
            if done > done_at_restart[site]:  # progress since the last restart: reset the budget
                restarts[site], done_at_restart[site] = 0, done
            if rc == 0 and done >= expected_trials(site):
                print(f'[{now()}] {args.arm}/{site} finished ({done} trials)', flush=True)
                del procs[site]
            elif restarts[site] < MAX_RESTARTS:
                restarts[site] += 1
                print(f'[{now()}] {args.arm}/{site} exited rc={rc} after {done} trials; '
                      f'restart {restarts[site]}/{MAX_RESTARTS} in 60 s', flush=True)
                time.sleep(60)
                procs[site] = start(site)
            else:
                print(f'[{now()}] {args.arm}/{site} gave up after {MAX_RESTARTS} restarts', flush=True)
                del procs[site]
    print(f'[{now()}] {args.arm} done', flush=True)


if __name__ == '__main__':
    main()
