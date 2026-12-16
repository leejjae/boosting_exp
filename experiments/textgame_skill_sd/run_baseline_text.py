"""One text-game baseline stream (GUIDE_TGB.md): ReAct, Reflexion, AWM, ACE or JitRL on Jericho or ScienceWorld, with
the trial protocol of run_text.py (our method):

  5 consecutive trials per task, seed = 42 + index * 101 + trial, Qwen3-32B-AWQ, actor T = 0.7, 50 steps, no
  environment score or success reaches any role (judges read the transcript only). One JSON per trial; reruns resume.

Actors (baseline_agents.py): reflexion / awm / ace = the JSON actor of our method with the method's guide in the system
prompt; react = 0-shot Think/Action; jitrl = the JSON proposals re-ranked by log p + w * A_tilde.
Memory scope (baseline_methods.py): reflexion per task (reset at each task); awm, ace, jitrl per group (Jericho game,
ScienceWorld task type), carried across the trials and tasks of the stream in order, so a group stream must hold one
group and its tasks in plan order (assign/tgb.json).

  .venv_tg/bin/python experiments/textgame_skill_sd/run_baseline_text.py --bench sciworld --method ace \\
      --task_ids 0,1,2 --port 8000 --out experiments/textgame_skill_sd/runs/tgb/s5090

Results: <out>/<bench>/<method>/<game or task type>/results/task_<index:04d>_run_<trial:02d>.json with the fields of
run_text.py (score, raw_score, max_score, norm_score, success; reporting only) plus guide_used, guide_log, method_log
and method_state_after (resume). JitRL's step memory: <out>/<bench>/jitrl/<group>/memory/jitrl_memory.jsonl, one
line per committed trial (written before its result file; lines of uncommitted trials are ignored on resume).
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ALF = REPO / 'experiments/alfworld_skill_sd'
for p in (ALF, ALF / 'ALFWorld'):
    sys.path.insert(0, str(p))
sys.path.insert(0, str(HERE))
sys.path.append(str(REPO / 'experiments'))

import numpy as np  # noqa: E402
from main import build_parser  # noqa: E402
from src.evaluation import StateNode  # noqa: E402
from run_skill import atomic, now  # noqa: E402
from envs_text import group_of, make_env  # noqa: E402
from baseline_agents import GuideJSONAgent, JitRLTextAgent, ReActTextAgent, load_memory_lines  # noqa: E402
from baseline_methods import METHODS, P, Roles, transcript  # noqa: E402

PLANS = {'jericho': HERE / 'data/jericho_10.json', 'sciworld': HERE / 'data/sciworld_test271.json'}
DEFAULT_ROMS = os.environ.get('JERICHO_ROMS', '/workspace/jericho_roms')
BASELINES = ('react', 'reflexion', 'awm', 'ace', 'jitrl')
SCOPE = {'react': 'task', 'jitrl': 'group', **{m: c.scope for m, c in METHODS.items()}}
ACTOR = {'react': 'react', 'jitrl': 'json+jitrl', 'reflexion': 'json+guide', 'awm': 'json+guide', 'ace': 'json+guide'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bench', required=True, choices=tuple(PLANS))
    p.add_argument('--method', required=True, choices=BASELINES)
    p.add_argument('--task_ids', required=True, help='comma-separated plan indices, run in this order')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--out', type=Path, default=HERE / 'runs')
    p.add_argument('--plan', type=Path, default=None)
    p.add_argument('--roms', default=DEFAULT_ROMS)
    p.add_argument('--trials', type=int, default=None, help='smoke only: fewer than 5 trials')
    p.add_argument('--max_steps', type=int, default=None, help='smoke only: fewer steps')
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--no_seed_llm', action='store_true')
    a = p.parse_args()
    a.out = a.out.resolve()
    tag = a.method

    plan = json.loads((a.plan or PLANS[a.bench]).read_text())
    assert plan['bench'] == a.bench
    trials = a.trials or plan['eval_repeats']
    max_steps = a.max_steps or plan['max_steps']
    cfg = build_parser().parse_args(['--room_type', 'kitchen'])
    cfg.top_actions = a.k
    cfg.llm_temperature = plan['eval_temperature']
    cfg.llm_base_url = f'http://localhost:{a.port}/v1'
    by_index = {t['index']: t for t in plan['tasks']}
    rows = [by_index[int(x)] for x in a.task_ids.split(',')]
    scope = SCOPE[a.method]
    groups = {group_of(plan, t) for t in rows}
    assert scope == 'task' or len(groups) == 1, f'{a.method} keeps one memory per group: one group per stream ({groups})'

    roles = Roles(cfg.llm_base_url, cfg.llm_model)
    seed_llm = not a.no_seed_llm
    if a.method == 'react':
        agent = ReActTextAgent(cfg, a.bench, seed_llm=seed_llm)
    elif a.method == 'jitrl':
        agent = JitRLTextAgent(cfg, a.bench, seed_llm=seed_llm)
    else:
        agent = GuideJSONAgent(cfg, a.bench, seed_llm=seed_llm)
    method = METHODS[a.method](roles, a.bench) if a.method in METHODS else None

    def result_path(task, k):
        return a.out / a.bench / tag / group_of(plan, task) / 'results' / f"task_{task['index']:04d}_run_{k:02d}.json"

    order = [(t, k) for t in rows for k in range(1, trials + 1)]
    done = [result_path(t, k).exists() for t, k in order]
    if scope == 'group':  # the memory follows the stream order: saved trials must be a prefix of it
        assert done == sorted(done, reverse=True), 'non-contiguous trials in a group stream'
    mem_file = None
    if a.method == 'jitrl':
        mem_file = a.out / a.bench / tag / next(iter(groups)) / 'memory' / 'jitrl_memory.jsonl'
        mem_file.parent.mkdir(parents=True, exist_ok=True)
        for line in load_memory_lines(mem_file, lambda t, k: result_path(by_index[t], k).exists()):
            agent.jitrl.add_episode_line(line)
    print(f"[{now()}] stream {a.bench} {tag} scope={scope} tasks={len(rows)} trials={trials} steps={max_steps} "
          f"port={a.port}" + (f' memory_episodes={agent.jitrl.episodes}' if mem_file else ''), flush=True)

    last_state = None
    for task in rows:
        paths = [result_path(task, k) for k in range(1, trials + 1)]
        flags = [q.exists() for q in paths]
        assert flags == sorted(flags, reverse=True), f"Non-contiguous trials for task {task['index']}"
        if scope == 'task':
            last_state = None
        for trial, dest in enumerate(paths, 1):
            if dest.exists():
                last_state = json.loads(dest.read_text()).get('method_state_after')
                continue
            if method is not None:
                method.reset()
                if last_state:
                    method.load(last_state)
            seed = plan['seed'] + task['index'] * 101 + trial
            random.seed(seed)
            np.random.seed(seed)
            started = time.monotonic()
            env = make_env(plan, task, seed, roms=a.roms)
            try:
                observation, info = env.reset()
                init_obs, goal = observation, info['goal_text']
                guide, glog = method.guide(goal) if method is not None else ('', {})
                if a.method == 'jitrl':
                    agent.start_guided_trial(trial, '', seed=seed, goal=goal)
                else:
                    agent.start_guided_trial(trial, guide, seed=seed)
                steps, done_env = [], False
                for i in range(max_steps):
                    node = StateNode(state=observation, goal=None, goal_text=goal, phase=None)
                    action, _ = agent.generate_action(node, info=info)
                    prev, prev_info = observation, info
                    observation, reward, done_env, info = env.step(action)
                    agent.observe(prev, observation)
                    steps.append(dict(index=i, observation=prev, action=action, next_observation=observation,
                                      inventory=prev_info['inv'], location=prev_info['look'], reward=reward,
                                      score=info['score'], **agent.trace[-1]))
                    if done_env:
                        break
            finally:
                env.close()
            score, raw_score, max_score, won = info['score'], info['raw_score'], info['max_score'], info['won']
            success = bool(won)  # reporting only; never shown to any role
            traj = transcript(init_obs, steps)
            if method is not None:
                mlog = method.after_trial(goal, traj)
                last_state = method.state()
            elif a.method == 'jitrl':
                line, mlog = agent.jitrl.end_episode(roles, P[f'step_score_system_{a.bench}'], seed)
                if line is not None:
                    line.update(task=task['index'], trial=trial)
                    with mem_file.open('a') as f:
                        f.write(json.dumps(line) + '\n')
                        f.flush()
                        os.fsync(f.fileno())
                    agent.jitrl.add_episode_line(line)
                mlog['memory_episodes'], mlog['memory_steps'] = agent.jitrl.episodes, len(agent.jitrl.memory)
            else:
                mlog = {}
            atomic(dest, dict(status='complete', method=a.method, bench=a.bench, variant=tag, actor=ACTOR[a.method],
                              scope=scope, k=a.k, seed_llm=seed_llm, task_index=task['index'], task=task,
                              group=group_of(plan, task), repeat=trial, seed=seed, max_steps=max_steps, goal=goal,
                              guide_used=guide, guide_log=glog, steps=steps, ended=bool(done_env),
                              score=score, raw_score=raw_score, max_score=max_score,
                              norm_score=round(score / max_score, 6) if max_score else None,
                              success=success, outcome=float(success), counters=agent.counters,
                              method_log=mlog, method_state_after=last_state if method is not None else None,
                              actor_endpoint=cfg.llm_base_url, server=os.environ.get('TG_SERVER'),
                              elapsed_seconds=round(time.monotonic() - started, 3), completed_utc=now()))
            c = agent.counters
            extra = (f" judged={mlog['judge']['judged_success']}" if 'judge' in mlog else '') + \
                    (f" guide_chars={len(guide)}" if method is not None else '') + \
                    (f" parse_fail={c.get('n_parse_failures')}" if a.method == 'react' else '') + \
                    (f" retrieval_steps={c.get('n_steps_with_retrieval')} changed={c.get('n_jitrl_changed')} "
                     f"stored={mlog.get('stored')} mem={mlog.get('memory_steps')}" if a.method == 'jitrl' else '')
            print(f"COMMITTED {a.bench} {tag} {group_of(plan, task)} task={task['index']} trial={trial} "
                  f"score={score}/{max_score} success={success} steps={len(steps)}{extra} "
                  f"offlist={c.get('n_offlist_candidates')} t={time.monotonic() - started:.0f}s", flush=True)


if __name__ == '__main__':
    main()
