"""ALFWorld part of the R_k runs on one server (GUIDE_Rk.md): its streams from assign/alf_rk.json, each stream running
its games for the selected arms in order (default all four: action_ema, wmean me0, wmean me0.1, wmean without
switch-off; the queue runs the first three, then WebArena nomask, then --arms alf_wmean_nomask). Crashed or stalled streams are restarted
and resume from the last saved trial (run_skill.py rebuilds D and F from the saved trials).

  .venv_alf/bin/python experiments/alfworld_skill_sd/launch_alf.py --server b3090

--env_memory (GUIDE_EM.md, specification_memory.md): the streams are the rooms that assign/em.json gives this server,
one stream per room (`run_skill.py --room R --env_memory`, its games in index order), for the wmean arms selected with
--arms (alf_wmean_me0, alf_wmean_me0.1, alf_wmean_nomask). Output defaults to runs/em/<server>.

Task-memory runs (GUIDE_TM.md): --assign assign/tm.json --out runs/tm/<server> --arms <one arm>, with the plain EMA arms
alf_ema_me0, alf_ema_me0.1, alf_ema_nomask (--accum ema) and the wmean arms.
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
COMMON = ['--mode', 'proposed', '--no_state_retrieval', '--k', '5', '--seed_llm']
ARMS = [  # (name, extra arguments) in the order they run
    ('alf_ema', []),
    ('alf_wmean_me0', ['--accum', 'action_wmean', '--mask_eps', '0']),
    ('alf_wmean_me0.1', ['--accum', 'action_wmean', '--mask_eps', '0.1']),
    ('alf_wmean_nomask', ['--accum', 'action_wmean', '--no_mask']),
    ('alf_ema_me0', ['--accum', 'ema', '--mask_eps', '0']),          # plain EMA arms (GUIDE_TM.md)
    ('alf_ema_me0.1', ['--accum', 'ema', '--mask_eps', '0.1']),
    ('alf_ema_nomask', ['--accum', 'ema', '--no_mask']),
    ('alf_st_all', ['--mode', 'st_all']),                            # self-teacher baseline (GUIDE_ST.md)
    ('alf_er_st', ['--mode', 'records', '--rule', 'self_teacher']),  # environment-shown reward (GUIDE_ER.md): A
    ('alf_er_b1', ['--mode', 'records', '--rule', 'env_reward', '--beta', '1']),                             # B
    ('alf_er_b2', ['--mode', 'records', '--rule', 'env_reward', '--beta', '2']),                             # C
    ('alf_er_pen', ['--mode', 'records', '--rule', 'penalty']),      # D, with --penalty_c from the launcher
    ('alf_er_val', ['--mode', 'records', '--rule', 'value', '--beta', '1', '--penalty_c', '2']),     # GUIDE_ERV.md: V
    ('alf_er_pen2', ['--mode', 'records', '--rule', 'penalty', '--penalty_c', '2']),                 # its control, no v
]
MAX_RESTARTS = 20       # per (stream, arm) without progress
STALL_SECONDS = 3600    # no new trial for this long -> restart (longest trial seen ~25 min)


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def log(msg):
    print(f'[{now()}] {msg}', flush=True)


def tag_of(py, extra):
    out = subprocess.run([py, str(HERE / 'run_skill.py'), '--task_ids', '0', *COMMON, *extra, '--print_tag'],
                         capture_output=True, text=True, check=True).stdout
    return out.strip().splitlines()[-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', required=True)
    p.add_argument('--assign', type=Path, default=REPO / 'assign/alf_rk.json')
    p.add_argument('--plan', type=Path, default=HERE / 'data/alfworld_valid_unseen_134.json')
    p.add_argument('--out', type=Path, default=None, help='default experiments/alfworld_skill_sd/runs/rk/<server>')
    p.add_argument('--trials', type=int, default=None)
    p.add_argument('--arms', default=None, help='comma-separated arm names, in ARMS order (default all)')
    p.add_argument('--env_memory', action='store_true', help='one stream per room of assign/em.json, with --env_memory')
    p.add_argument('--penalty_c', type=float, default=None, help='c of the arm alf_er_pen')
    a = p.parse_args()
    if a.env_memory:
        COMMON.append('--env_memory')
        if a.assign == REPO / 'assign/alf_rk.json':
            a.assign = REPO / 'assign/em.json'
    global ARMS
    if a.arms:
        names = a.arms.split(',')
        assert set(names) <= {n for n, _ in ARMS}, names
        ARMS = [x for x in ARMS if x[0] in names]
        if 'alf_er_pen' in names:
            assert a.penalty_c is not None and a.penalty_c > 0, 'alf_er_pen needs --penalty_c > 0'
            dict(ARMS)['alf_er_pen'].extend(['--penalty_c', repr(a.penalty_c)])
    out = (a.out or HERE / ('runs/em' if a.env_memory else 'runs/rk') / a.server).resolve()
    py = sys.executable
    plan = json.loads(a.plan.read_text())
    room = {r['index']: r['room_type'] for r in plan['splits']['valid_unseen']}
    trials = a.trials or plan['eval_repeats']
    if a.env_memory:  # one stream per room: all games of the room, in index order
        srv = json.loads(a.assign.read_text())['servers'][a.server]
        streams = [dict(room=r, port=srv['alf_ports'][r], tasks=sorted(i for i, x in room.items() if x == r))
                   for r in srv['alf_rooms']]
    else:
        streams = json.loads(a.assign.read_text())['servers'][a.server]['streams']
    tags = [tag_of(py, extra) for _, extra in ARMS]
    log(f'{a.server}: {len(streams)} streams, arms {tags}, out {out}')

    def done(arm, tasks):
        d = out / 'valid_unseen' / tags[arm]
        return sum((d / room[t] / 'results' / f'task_{t:04d}_run_{k:02d}.json').exists()
                   for t in tasks for k in range(1, trials + 1))

    logs = out / 'streams'
    logs.mkdir(parents=True, exist_ok=True)
    state = []  # per stream: dict(arm, proc, restarts, last_done, last_progress)

    def start(b):
        st, s = state[b], streams[b]
        which = ['--room', s['room']] if 'room' in s else ['--task_ids', ','.join(map(str, s['tasks']))]
        cmd = [py, '-u', str(HERE / 'run_skill.py'), *which,
               '--port', str(s['port']), '--out', str(out), *COMMON, *ARMS[st['arm']][1]]
        if a.trials:
            cmd += ['--trials', str(a.trials)]
        f = (logs / f'stream_{b:02d}.log').open('a')
        st['proc'] = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO), start_new_session=True)
        st['last_progress'] = time.time()

    for b, s in enumerate(streams):
        state.append(dict(arm=0, proc=None, restarts=0, last_done=-1, last_progress=time.time()))
        while state[b]['arm'] < len(ARMS) and done(state[b]['arm'], s['tasks']) >= len(s['tasks']) * trials:
            state[b]['arm'] += 1
        if state[b]['arm'] < len(ARMS):
            start(b)
            log(f'stream {b:02d} ({len(s["tasks"])} games, :{s["port"]}) started at {ARMS[state[b]["arm"]][0]}')
        else:
            log(f'stream {b:02d} already complete')

    while any(st['arm'] < len(ARMS) and st['proc'] is not None for st in state):
        time.sleep(30)
        for b, st in enumerate(state):
            if st['arm'] >= len(ARMS) or st['proc'] is None:
                continue
            tasks = streams[b]['tasks']
            n = done(st['arm'], tasks)
            if n > st['last_done']:
                st['restarts'], st['last_done'], st['last_progress'] = 0, n, time.time()
            rc = st['proc'].poll()
            if rc is None and time.time() - st['last_progress'] > STALL_SECONDS:
                log(f'stream {b:02d} {ARMS[st["arm"]][0]}: no new trial for {STALL_SECONDS} s; killing')
                os.killpg(st['proc'].pid, signal.SIGTERM)
                time.sleep(20)
                if st['proc'].poll() is None:
                    os.killpg(st['proc'].pid, signal.SIGKILL)
                rc = st['proc'].wait()
            if rc is None:
                continue
            if n >= len(tasks) * trials:
                log(f'stream {b:02d} finished {ARMS[st["arm"]][0]} ({n} trials)')
                st['arm'] += 1
                st['restarts'], st['last_done'] = 0, -1
                if st['arm'] < len(ARMS):
                    start(b)
                    log(f'stream {b:02d} started {ARMS[st["arm"]][0]}')
                else:
                    st['proc'] = None
            elif st['restarts'] < MAX_RESTARTS:
                st['restarts'] += 1
                log(f'stream {b:02d} {ARMS[st["arm"]][0]} exited rc={rc} after {n} trials; '
                    f'restart {st["restarts"]}/{MAX_RESTARTS} in 60 s')
                time.sleep(60)
                start(b)
            else:
                log(f'stream {b:02d} {ARMS[st["arm"]][0]} gave up after {MAX_RESTARTS} restarts')
                st['proc'] = None
    ok = all(st['arm'] >= len(ARMS) for st in state)
    log(f'{a.server} ALFWorld ' + ('done' if ok else 'INCOMPLETE (gave up streams above)'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
