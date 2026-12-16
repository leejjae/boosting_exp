"""Text-game baseline streams of one server for one arm and benchmark (GUIDE_TGB.md), from assign/tgb.json: st_all
runs run_text.py --mode st_all (our self-teacher with all earlier skill sets), the others run_baseline_text.py.
Crashed or stalled streams are restarted and resume from the last saved trial, as launch_text.py.

  .venv_tg/bin/python experiments/textgame_skill_sd/launch_tgb.py --server s5090 --bench sciworld --arm ace
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ST_ALL = ['--mode', 'st_all', '--no_state_retrieval', '--k', '5', '--seed_llm']
ARMS = ('st_all', 'react', 'reflexion', 'awm', 'ace', 'jitrl')
MAX_RESTARTS = 20
STALL_SECONDS = 3600


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def log(msg):
    print(f'[{now()}] {msg}', flush=True)


def tag_of(py, bench, arm):
    if arm != 'st_all':
        return arm
    out = subprocess.run([py, str(HERE / 'run_text.py'), '--bench', bench, '--task_ids', '0', *ST_ALL, '--print_tag'],
                         capture_output=True, text=True, check=True).stdout
    return out.strip().splitlines()[-1]


def command(py, bench, arm, stream, out):
    ids = ','.join(map(str, stream['tasks']))
    if arm == 'st_all':
        return [py, '-u', str(HERE / 'run_text.py'), '--bench', bench, '--task_ids', ids, '--port', str(stream['port']),
                '--out', str(out), *ST_ALL]
    return [py, '-u', str(HERE / 'run_baseline_text.py'), '--bench', bench, '--method', arm, '--task_ids', ids,
            '--port', str(stream['port']), '--out', str(out)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', required=True)
    p.add_argument('--bench', required=True, choices=('jericho', 'sciworld'))
    p.add_argument('--arm', required=True, choices=ARMS)
    p.add_argument('--assign', type=Path, default=REPO / 'assign/tgb.json')
    p.add_argument('--out', type=Path, default=HERE / 'runs/tgb')
    a = p.parse_args()
    py = sys.executable
    out = (a.out / a.server).resolve()
    plan = json.loads((HERE / ('data/jericho_10.json' if a.bench == 'jericho' else 'data/sciworld_test271.json'))
                      .read_text())
    group = {t['index']: (t['game'] if a.bench == 'jericho' else t['task_name']) for t in plan['tasks']}
    trials = plan['eval_repeats']
    assign = json.loads(a.assign.read_text())
    streams = assign['servers'][a.server][assign['scope'][a.arm]][a.bench]['streams']
    tag = tag_of(py, a.bench, a.arm)
    log(f'{a.server} {a.bench} {a.arm}: {len(streams)} streams ({assign["scope"][a.arm]} scope), tag {tag}, out {out}')

    def done(tasks):
        d = out / a.bench / tag
        return sum((d / group[t] / 'results' / f'task_{t:04d}_run_{k:02d}.json').exists()
                   for t in tasks for k in range(1, trials + 1))

    logs = out / 'streams'
    logs.mkdir(parents=True, exist_ok=True)
    state = []

    def start(b):
        f = (logs / f'{a.bench}_{a.arm}_{b:02d}.log').open('a')
        state[b]['proc'] = subprocess.Popen(command(py, a.bench, a.arm, streams[b], out), stdout=f,
                                            stderr=subprocess.STDOUT, cwd=str(REPO), start_new_session=True)
        state[b]['last_progress'] = time.time()

    for b, s in enumerate(streams):
        state.append(dict(proc=None, restarts=0, last_done=-1, last_progress=time.time(), finished=False))
        if done(s['tasks']) >= len(s['tasks']) * trials:
            state[b]['finished'] = True
            log(f'stream {b:02d} already complete')
        else:
            start(b)
            log(f'stream {b:02d} ({len(s["tasks"])} tasks, :{s["port"]}) started')

    while any(not st['finished'] and st['proc'] is not None for st in state):
        time.sleep(30)
        for b, st in enumerate(state):
            if st['finished'] or st['proc'] is None:
                continue
            tasks = streams[b]['tasks']
            n = done(tasks)
            if n > st['last_done']:
                st['restarts'], st['last_done'], st['last_progress'] = 0, n, time.time()
            rc = st['proc'].poll()
            if rc is None and time.time() - st['last_progress'] > STALL_SECONDS:
                log(f'stream {b:02d}: no new trial for {STALL_SECONDS} s; killing')
                os.killpg(st['proc'].pid, signal.SIGTERM)
                time.sleep(20)
                if st['proc'].poll() is None:
                    os.killpg(st['proc'].pid, signal.SIGKILL)
                rc = st['proc'].wait()
            if rc is None:
                continue
            if n >= len(tasks) * trials:
                log(f'stream {b:02d} finished ({n} trials)')
                st['finished'], st['proc'] = True, None
            elif st['restarts'] < MAX_RESTARTS:
                st['restarts'] += 1
                log(f'stream {b:02d} exited rc={rc} after {n} trials; restart {st["restarts"]}/{MAX_RESTARTS} in 60 s')
                time.sleep(60)
                start(b)
            else:
                log(f'stream {b:02d} gave up after {MAX_RESTARTS} restarts')
                st['proc'] = None
    ok = all(st['finished'] for st in state)
    log(f'{a.server} {a.bench} {a.arm} ' + ('done' if ok else 'INCOMPLETE (gave up streams above)'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
