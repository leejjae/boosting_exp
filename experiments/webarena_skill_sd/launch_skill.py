"""Run the skill-SD arm on one container set: four site streams in parallel, crashed streams restarted.

Same claim / restart rules as experiments/webarena_baselines/launch.py. Sites are spread over
the two Qwen3-32B-AWQ servers (shopping + reddit -> :8000, shopping_admin + gitlab -> :8002;
override with WA_SITE_ACTOR_URLS). Extra arguments after `--` go to run_skill_web.py.

  WebArena/.venv/bin/python experiments/webarena_skill_sd/launch_skill.py --site_set b -- --no_state_retrieval
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'webarena_baselines'
sys.path.insert(0, str(BASE))
from common import SITES, load_plan, now  # noqa: E402

_spec = importlib.util.spec_from_file_location('wa_baseline_launch', BASE / 'launch.py')
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

DEFAULT_URLS = dict(shopping='http://localhost:8000/v1', reddit='http://localhost:8000/v1',
                    shopping_admin='http://localhost:8002/v1', gitlab='http://localhost:8002/v1')
MAX_RESTARTS = 20


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index('--') + 1:] if '--' in argv else []
    argv = argv[:argv.index('--')] if '--' in argv else argv
    p = argparse.ArgumentParser()
    p.add_argument('--site_set', required=True, choices=('a', 'b'))
    p.add_argument('--sites', default=','.join(SITES))
    p.add_argument('--out', type=Path, default=HERE / 'runs/main')
    args = p.parse_args(argv)

    # the tag the stream will use (same rule as run_skill_web.variant_tag)
    tag = subprocess.run([sys.executable, str(HERE / 'run_skill_web.py'), '--site', 'reddit', '--site_set',
                          args.site_set, '--print_tag', *extra], capture_output=True, text=True,
                         check=True).stdout.strip().splitlines()[-1]
    base.claim(args.site_set, tag)
    urls = {**DEFAULT_URLS, **json.loads(os.environ.get('WA_SITE_ACTOR_URLS', '{}'))}
    plan = load_plan()

    def expected(site):
        return sum(1 for t in plan['tasks'] if t['site'] == site) * plan['trials']

    def start(site):
        d = args.out / tag / site
        d.mkdir(parents=True, exist_ok=True)
        f = (d / 'stream.log').open('a')
        cmd = [sys.executable, '-u', str(HERE / 'run_skill_web.py'), '--site', site, '--site_set', args.site_set,
               '--out', str(args.out), *extra]
        return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(HERE),
                                env={**os.environ, 'ACTOR_URL': urls[site]})

    sites = [s for s in args.sites.split(',') if s]
    procs = {s: start(s) for s in sites}
    restarts = {s: 0 for s in sites}
    done_at_restart = {s: -1 for s in sites}
    print(f'[{now()}] {tag} on set {args.site_set}: started {sites}', flush=True)
    while procs:
        time.sleep(30)
        for site, proc in list(procs.items()):
            rc = proc.poll()
            if rc is None:
                continue
            done = len(list((args.out / tag / site / 'results').glob('task_*_trial_*.json')))
            if done > done_at_restart[site]:
                restarts[site], done_at_restart[site] = 0, done
            if rc == 0 and done >= expected(site):
                print(f'[{now()}] {tag}/{site} finished ({done} trials)', flush=True)
                del procs[site]
            elif restarts[site] < MAX_RESTARTS:
                restarts[site] += 1
                print(f'[{now()}] {tag}/{site} exited rc={rc} after {done} trials; '
                      f'restart {restarts[site]}/{MAX_RESTARTS} in 60 s', flush=True)
                time.sleep(60)
                procs[site] = start(site)
            else:
                print(f'[{now()}] {tag}/{site} gave up after {MAX_RESTARTS} restarts', flush=True)
                del procs[site]
    print(f'[{now()}] {tag} done', flush=True)


if __name__ == '__main__':
    main()
