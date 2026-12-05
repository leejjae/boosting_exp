"""Progress of the environment-memory runs (GUIDE_EM.md) on one server: six stages in queue order, trials done /
expected per environment, and the size of the environment notes f0.

  .venv/bin/python tools/em_status.py --server a3090                  # report
  .venv/bin/python tools/em_status.py --server a3090 --done wa_me0    # exit 0 if the stage is complete (or empty here)
  .venv/bin/python tools/em_status.py --server a3090 --started wa_me0 # exit 0 if the stage has a trial
  .venv/bin/python tools/em_status.py --server a3090 --has wa_me0     # exit 0 if this server has environments for it
"""
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KST = timezone(timedelta(hours=9))
WA_OUT = REPO / 'experiments/webarena_skill_sd/runs/em'
ALF_OUT = REPO / 'experiments/alfworld_skill_sd/runs/em'
TRIALS = 5
STAGES = {  # stage -> (benchmark, variant directory)
    'wa_me0': ('wa', 'skill_nostate_K5_wmean_b1_me0_seed_envmem'),
    'alf_me0': ('alf', 'proposed_label_wmean_b1_me0_W2_nostate_K5_seed_envmem'),
    'wa_me0.1': ('wa', 'skill_nostate_K5_wmean_b1_me0.1_seed_envmem'),
    'alf_me0.1': ('alf', 'proposed_label_wmean_b1_me0.1_W2_nostate_K5_seed_envmem'),
    'wa_nomask': ('wa', 'skill_nostate_K5_wmean_b1_nomask_seed_envmem'),
    'alf_nomask': ('alf', 'proposed_label_wmean_b1_W2_nomask_nostate_K5_seed_envmem'),
}


def assignment():
    return json.loads((REPO / 'assign/em.json').read_text())


def env_tasks(bench):
    """environment -> task ids in stream order"""
    if bench == 'wa':
        plan = json.loads((REPO / 'data/webarena_lite_129.json').read_text())
        out = {}
        for t in plan['tasks']:
            out.setdefault(t['site'], []).append(t['task_id'])
    else:
        plan = json.loads((REPO / 'experiments/alfworld_skill_sd/data/alfworld_valid_unseen_134.json').read_text())
        out = {}
        for r in plan['splits']['valid_unseen']:
            out.setdefault(r['room_type'], []).append(r['index'])
    return {k: sorted(v) for k, v in out.items()}


def env_dir(server, stage, env):
    bench, tag = STAGES[stage]
    return (WA_OUT / server / tag / env) if bench == 'wa' else (ALF_OUT / server / 'valid_unseen' / tag / env)


def result_file(server, stage, env, task, k):
    d = env_dir(server, stage, env) / 'results'
    return d / (f'task_{task:03d}_trial_{k}.json' if STAGES[stage][0] == 'wa' else f'task_{task:04d}_run_{k:02d}.json')


def envs_of(server, stage):
    srv = assignment()['servers'][server]
    return srv['wa_sites'] if STAGES[stage][0] == 'wa' else srv['alf_rooms']


def counts(server, stage):
    """-> {env: (done, expected, successes, f0 size or None, tasks in memory)}"""
    tasks = env_tasks(STAGES[stage][0])
    out = {}
    for env in envs_of(server, stage):
        done = succ = 0
        for t in tasks[env]:
            for k in range(1, TRIALS + 1):
                f = result_file(server, stage, env, t, k)
                if f.exists():
                    done += 1
                    succ += bool(json.loads(f.read_text()).get('success'))
        st = env_dir(server, stage, env) / 'envmem' / 'state.json'
        mem = json.loads(st.read_text()) if st.exists() else None
        out[env] = (done, len(tasks[env]) * TRIALS, succ, mem and len(mem['f0']), mem and len(mem['tasks']))
    return out


def report(server):
    a = assignment()
    print(f'== {datetime.now(KST):%Y-%m-%d %H:%M} KST  environment-memory runs on {server}')
    tot = [0, 0]
    for stage in a['stages']:
        c = counts(server, stage)
        if not c:
            print(f'  {stage:11s} (no environment on this server)')
            continue
        d, e = sum(x[0] for x in c.values()), sum(x[1] for x in c.values())
        tot[0] += d
        tot[1] += e
        state = 'done' if d == e else ('running' if d else 'waiting')
        print(f'  {stage:11s} {d:4d}/{e:<4d} {state:8s} {STAGES[stage][1]}')
        if d:
            for env, (de, ee, _, f0, nt) in c.items():
                print(f'      {env:15s} {de:4d}/{ee:<4d} f0={f0 if f0 is not None else "-"} (after {nt or 0} tasks)')
    print(f'total {tot[0]}/{tot[1]} trials' + (f'\nCOMPLETE {server}' if tot[0] == tot[1] else ''))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', required=True)
    p.add_argument('--done', default=None)
    p.add_argument('--started', default=None)
    p.add_argument('--has', default=None)
    a = p.parse_args()
    assert a.server in assignment()['servers'], f'unknown server {a.server}'
    if a.has:
        raise SystemExit(0 if envs_of(a.server, a.has) else 1)
    if a.done:
        c = counts(a.server, a.done)
        raise SystemExit(0 if all(x[0] == x[1] for x in c.values()) else 1)
    if a.started:
        raise SystemExit(0 if any(x[0] for x in counts(a.server, a.started).values()) else 1)
    report(a.server)


if __name__ == '__main__':
    main()
