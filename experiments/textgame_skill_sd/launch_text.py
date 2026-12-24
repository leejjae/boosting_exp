"""Text-game streams of one server for one arm (GUIDE_TG.md): its Jericho or ScienceWorld streams from assign/tg.json,
each stream running its tasks in order with run_text.py. Crashed or stalled streams are restarted and resume from the
last saved trial (run_text.py rebuilds D and F from the saved trials). As experiments/alfworld_skill_sd/launch_alf.py.

  .venv_tg/bin/python experiments/textgame_skill_sd/launch_text.py --server s5090 --bench sciworld --arm ema_nomask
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
ARMS = {'ema_nomask': ['--accum', 'ema', '--no_mask'], 'wmean_nomask': ['--accum', 'action_wmean', '--no_mask']}
# pilot arms (GUIDE_TGP.md): wmean_nomask + (1) injection, (2) procedure, both, and the K' = 7 control of (1);
# base_of(arm) is the TG arm whose trial 1 a pilot arm copies and is compared with
WMEAN = ARMS['wmean_nomask']
ARMS.update({'wmean_inj2': [*WMEAN, '--inject', '2'], 'wmean_proc': [*WMEAN, '--procedure'],
             'wmean_proc_inj2': [*WMEAN, '--procedure', '--inject', '2'], 'wmean_ka7': [*WMEAN, '--k_after', '7']})
# the same on ema_nomask (trial 1 copied from the TG ema_nomask run)
EMA = ARMS['ema_nomask']
ARMS.update({'ema_inj2': [*EMA, '--inject', '2'], 'ema_proc': [*EMA, '--procedure'],
             'ema_proc_inj2': [*EMA, '--procedure', '--inject', '2'], 'ema_ka7': [*EMA, '--k_after', '7']})
# (a) no_effect facts by rule, alone and with (1) (GUIDE_TGP.md, third batch)
ARMS.update({'wmean_rne': [*WMEAN, '--rule_noeffect'], 'wmean_inj2_rne': [*WMEAN, '--inject', '2', '--rule_noeffect'],
             'ema_rne': [*EMA, '--rule_noeffect'], 'ema_inj2_rne': [*EMA, '--inject', '2', '--rule_noeffect']})
# beta = 1.5 follow-up on ema_nomask (tools/tgbeta.sh, ScienceWorld only)
ARMS.update({'ema_b1.5_l0.5_nomask': [*EMA, '--beta', '1.5', '--lam', '0.5'],
             'ema_b1.5_l1_nomask': [*EMA, '--beta', '1.5', '--lam', '1.0']})
# 50-episode Jericho (tools/tgep50.sh): the same with the score change in the skill writer's records
ARMS.update({'ema_b1.5_l0.5_nomask_score': [*ARMS['ema_b1.5_l0.5_nomask'], '--score_in_skills'],
             'wmean_b1.5_nomask_score': [*WMEAN, '--beta', '1.5', '--score_in_skills']})
# score A / B (tools/tgab.sh): A = the EMA arm with the score block and score-action candidates, B = score-weighted
# teachers (accum score_w) with the same candidates and no score text
ARMS.update({'ema_b1.5_l0.5_nomask_sblk_isc2': [*ARMS['ema_b1.5_l0.5_nomask'], '--score_block', '--inject_score', '2'],
             'scorew_b1.5_nomask_isc2': ['--accum', 'score_w', '--no_mask', '--beta', '1.5', '--inject_score', '2']})
# environment-shown value (tools/erv.sh): the raw records, rules self_teacher / penalty / value
REC = ['--mode', 'records']
ARMS.update({'er_st': [*REC, '--rule', 'self_teacher'], 'er_pen2': [*REC, '--rule', 'penalty', '--penalty_c', '2'],
             'er_val': [*REC, '--rule', 'value', '--beta', '1', '--penalty_c', '2'],
             'er_cap': [*REC, '--rule', 'value_cap', '--beta', '1', '--penalty_c', '2']})
# the score in the text (tools/ersc.sh): sc0 = hidden, sc1 = [score +N] in the response
for _a in ('er_st', 'er_val', 'er_pen2', 'er_cap'):
    for _s, _m in (('sc0', 'hide'), ('sc1', 'show')):
        ARMS[f'{_a}_{_s}'] = [*ARMS[_a], '--score_text', _m, '--record_limit', '45000']
# records as candidates and as teachers (GUIDE_RT.md): the proposal, without added candidates, without reward, self-teacher
RT = ['--facts', 'records', '--accum', 'sum', '--eps', '0', '--no_mask']
ARMS.update({'rt_full': [*RT, '--inject_records', '4', '--beta', '1'], 'rt_noadd': [*RT, '--inject_records', '0', '--beta', '1'],
             'rt_noreward': [*RT, '--inject_records', '4', '--beta', '0'],
             'rt_st': [*RT, '--inject_records', '4', '--mode', 'st_all']})
MAX_RESTARTS = 20       # per stream without progress
STALL_SECONDS = 3600    # no new trial for this long -> restart


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def log(msg):
    print(f'[{now()}] {msg}', flush=True)


def base_of(arm):
    return 'ema_nomask' if arm.startswith('ema') else 'wmean_nomask'


def tag_of(py, bench, arm):
    out = subprocess.run([py, str(HERE / 'run_text.py'), '--bench', bench, '--task_ids', '0', *COMMON, *ARMS[arm],
                          '--print_tag'], capture_output=True, text=True, check=True).stdout
    return out.strip().splitlines()[-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', required=True)
    p.add_argument('--bench', required=True, choices=('jericho', 'sciworld'))
    p.add_argument('--arm', required=True, choices=tuple(ARMS))
    p.add_argument('--assign', type=Path, default=REPO / 'assign/tg.json')
    p.add_argument('--out', type=Path, default=HERE / 'runs/tg')
    p.add_argument('--trials', type=int, default=None, help="episodes per task (default: the plan's eval_repeats)")
    a = p.parse_args()
    py = sys.executable
    out = (a.out / a.server).resolve()
    plan = json.loads((HERE / ('data/jericho_10.json' if a.bench == 'jericho' else 'data/sciworld_test271.json'))
                      .read_text())
    group = {t['index']: (t['game'] if a.bench == 'jericho' else t['task_name']) for t in plan['tasks']}
    trials = a.trials or plan['eval_repeats']
    streams = json.loads(a.assign.read_text())['servers'][a.server][a.bench]['streams']
    tag = tag_of(py, a.bench, a.arm)
    log(f'{a.server} {a.bench} {a.arm}: {len(streams)} streams, tag {tag}, out {out}')

    def done(tasks):
        d = out / a.bench / tag
        return sum((d / group[t] / 'results' / f'task_{t:04d}_run_{k:02d}.json').exists()
                   for t in tasks for k in range(1, trials + 1))

    logs = out / 'streams'
    logs.mkdir(parents=True, exist_ok=True)
    state = []

    def start(b):
        s = streams[b]
        cmd = [py, '-u', str(HERE / 'run_text.py'), '--bench', a.bench, '--task_ids', ','.join(map(str, s['tasks'])),
               '--port', str(s['port']), '--out', str(out), *COMMON, *ARMS[a.arm],
               *(['--trials', str(a.trials)] if a.trials else [])]
        f = (logs / f'{a.bench}_{a.arm}_{b:02d}.log').open('a')
        state[b]['proc'] = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO),
                                            start_new_session=True)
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
