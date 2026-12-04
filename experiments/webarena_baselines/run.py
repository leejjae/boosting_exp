"""One WebArena-Lite stream: one (arm, site) pair on one container set.

Tasks of the site run in task_id order; each task gets 5 consecutive trials (t1..t5 of task A,
then t1..t5 of task B). Nothing is reset inside an arm: DB changes from earlier trials and tasks
carry over, so state-change tasks log the live check at trial start (pre_score / pre_satisfied).
seed = 42 + task_id*101 + trial fixes random, numpy and env.reset. T=0.7, at most 30 steps.

A trial ends when the agent calls send_msg_to_user / report_infeasible, the environment returns
terminated, a state-change task's live check reaches 1 after a write action, 30 steps are
reached, or the prompt overflows the context even at 8k characters (context_limit).
Evaluation results are logged only; no role sees them.

  python experiments/webarena_baselines/run.py --arm react0 --site reddit --site_set a
"""
import argparse
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

from common import (RESTORE_DIR, RUNS, ContextLimit, atomic, configure_sites, load_plan, now, port,
                    trial_seed)

ARMS = ('react0', 'reflexion', 'evotest', 'awm', 'jitrl', 'jitrl_qwen')
JITRL = ('jitrl', 'jitrl_qwen')
TRANSCRIPT_OBS_CHARS = 400
FINAL_PAGE_CHARS = 3000
# Browser faults: Chromium's renderer occasionally crashes ("Target crashed") and a Playwright call
# can block forever. Either one ends the process (a crash raises; a stall of STALL_SECONDS without
# progress makes the watchdog exit with STALL_EXIT), launch.py restarts it, and the trial starts
# over. Each start is logged in attempts.json; a trial that fails to finish MAX_ATTEMPTS times is
# committed as an infra_failure (success False) so the stream can move on.
STALL_SECONDS = 1800
STALL_EXIT = 75
MAX_ATTEMPTS = 3


def log(msg):
    print(f'[{now()}] {msg}', flush=True)


class Watchdog:
    def __init__(self, limit):
        self.limit, self.last, self.where = limit, time.monotonic(), 'start'
        threading.Thread(target=self._run, daemon=True).start()

    def beat(self, where):
        self.last, self.where = time.monotonic(), where

    def _run(self):
        while True:
            time.sleep(30)
            if time.monotonic() - self.last > self.limit:
                log(f'WATCHDOG no progress for {self.limit} s at {self.where}; exiting rc={STALL_EXIT}')
                os._exit(STALL_EXIT)


class Attempts:
    def __init__(self, path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {}

    def start(self, key):
        self.data.setdefault(key, []).append(now())
        atomic(self.path, self.data)
        return len(self.data[key])

    def previous(self, key):
        return list(self.data.get(key, []))


def check_restore(site_set, arm, site):
    """The arm may start only on a set restored for it (host/restore_site.py + check_login.py)."""
    marker = RESTORE_DIR / f'set_{site_set}.json'
    if not marker.exists():
        sys.exit(f'No restore record {marker}. Restore set {site_set} on the host and run check_login.py first.')
    rec = json.loads(marker.read_text())
    if rec.get('claimed_by') != arm:
        sys.exit(f'Set {site_set} is claimed by {rec.get("claimed_by")!r}, not {arm!r} (launch.py --claim).')
    if not rec.get('sites', {}).get(site, {}).get('ok'):
        sys.exit(f'Restore record of set {site_set} has no passing check for {site}.')
    return rec


def render_transcript(goal, steps, final_url, final_page, message):
    """Compact text log for the self-judge, Reflexion, EvoTest and AWM (no evaluation result)."""
    lines = [f'Task: {goal}']
    for s in steps:
        line = f"Step {s['index']} | URL: {s['url']} | Action: {s['action']}"
        if s.get('think'):
            line += f"\n  Think: {s['think'][:300]}"
        if s.get('error'):
            line += f"\n  Error: {s['error'][:200]}"
        line += f"\n  Page after: {s['page_after'][:TRANSCRIPT_OBS_CHARS]}"
        lines.append(line)
    lines.append(f'Final URL: {final_url}')
    lines.append(f'Final page:\n{final_page[:FINAL_PAGE_CHARS]}')
    lines.append(f'Final message to user: {message if message is not None else "(none)"}')
    return '\n'.join(lines)


def stop_reason(action, env, terminated):
    msgs = env.unwrapped.chat.messages
    last = msgs[-1]['role'] if msgs else ''
    name = action.split('(', 1)[0].strip()
    if name in ('send_msg_to_user', 'report_infeasible') and last in ('assistant', 'infeasible'):
        return 'agent_stop'
    if terminated:
        return 'env_terminated'
    return None


# ── per-arm actors ───────────────────────────────────────────────────────────

class ReActActor:
    def __init__(self, temperature):
        from agent import ReActAgent
        self.agent = ReActAgent(temperature=temperature)

    def start(self, goal, guide):
        self.agent.start(goal, guide)

    def act(self, obs):
        action, raw, meta = self.agent.act(obs)
        return action, raw, meta

    def observe(self, action, meta, error):
        self.agent.record(action, meta.get('think', ''), error)

    def end(self, obs):
        return {}


class JitRLActor:
    """Upstream WebArena JitRL agent (Eq. 25 + logit, judge-only); memory per site."""

    def __init__(self, temperature, site, stream_dir, seed, arm='jitrl'):
        from jitrl import JITRL_ARMS, JUDGE_LOG, OBS_BUDGETS, make_agent, text_only_obs
        self.judge_log = JUDGE_LOG
        self.text_only_obs = text_only_obs
        self.budgets = OBS_BUDGETS
        self.memory_dir = stream_dir / 'memory'
        self.committed_dir = stream_dir / 'memory_committed'
        self.agent = make_agent(site, self.memory_dir, temperature=temperature, seed=seed, **JITRL_ARMS[arm])
        self.agent.cross_mem.current_episode_number = self.n_episodes()

    def n_episodes(self):
        p = Path(self.agent.cross_mem.episodes_path)
        return sum(1 for _ in p.open()) if p.exists() else 0

    def start(self, goal, guide):
        self.agent.start_episode()

    def act(self, obs):
        from memory_agents.utils.openai_helpers import TokenLimitExceededError
        pre = self.text_only_obs(self.agent, obs)
        for budget in self.budgets:
            self.agent.args.max_obs_chars = budget
            try:
                action, ans = self.agent.get_action(pre)
                think = ans.get('think', '') if isinstance(ans, dict) else ''
                entry = self.agent.game_history[-1] if self.agent.game_history else {}
                return action, entry.get('full_response', ''), dict(obs_budget=budget, think=think,
                                                                     obs_chars=len(pre['axtree_txt']))
            except TokenLimitExceededError:
                continue
            finally:
                self.agent.args.max_obs_chars = self.budgets[0]
        raise ContextLimit(f'axtree of {len(pre["axtree_txt"])} chars overflows even at {self.budgets[-1]}')

    def observe(self, action, meta, error):
        pass

    def end(self, obs):
        """The judge scores the steps and the episode enters the site memory. No outcome."""
        pre = self.text_only_obs(self.agent, obs)
        state = pre['axtree_txt'][:self.budgets[0]]
        self.agent.end_episode(state=state, score=None, success=None, llm_analysis=None,
                               task_goal=getattr(self.agent, 'current_task_goal', None))
        judge = self.judge_log.pop() if self.judge_log else None
        self.judge_log.clear()
        return dict(memory_episodes=self.n_episodes(), memory_steps=len(self.agent.cross_mem.step_metadata),
                    judge=judge)

    # Transaction: memory_committed mirrors the memory as of the last committed trial.
    def commit(self):
        tmp = self.committed_dir.with_name('memory_committed.tmp')
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(self.memory_dir, tmp)
        shutil.rmtree(self.committed_dir, ignore_errors=True)
        tmp.rename(self.committed_dir)

    @staticmethod
    def rollback(stream_dir, n_committed):
        mem, committed = stream_dir / 'memory', stream_dir / 'memory_committed'
        if committed.exists():
            shutil.rmtree(mem, ignore_errors=True)
            shutil.copytree(committed, mem)
        elif n_committed == 0:
            shutil.rmtree(mem, ignore_errors=True)


# ── main loop ────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', required=True, choices=ARMS)
    p.add_argument('--site', required=True, choices=('shopping', 'shopping_admin', 'gitlab', 'reddit'))
    p.add_argument('--site_set', required=True, choices=('a', 'b', 'c'))
    p.add_argument('--out', type=Path, default=RUNS / 'main')
    p.add_argument('--limit_tasks', type=int, default=None, help='smoke test: first N tasks of the site')
    p.add_argument('--task_ids', type=str, default=None, help='smoke test: comma-separated task ids')
    p.add_argument('--trials', type=int, default=None, help='smoke test: override 5 trials')
    p.add_argument('--skip_restore_check', action='store_true', help='smoke tests only')
    p.add_argument('--headful', action='store_true')
    args = p.parse_args()

    configure_sites(args.site_set)  # before any browsergym / autoeval import
    from env import axtree_text, final_message, reset_with_retry
    from evaluate import final_evaluation, is_write, live_check, task_config
    from methods import METHODS

    plan = load_plan()
    restore = None if args.skip_restore_check else check_restore(args.site_set, args.arm, args.site)
    trials = args.trials or plan['trials']
    tasks = [t for t in plan['tasks'] if t['site'] == args.site]
    if args.task_ids:
        keep = {int(x) for x in args.task_ids.split(',')}
        tasks = [t for t in tasks if t['task_id'] in keep]
    tasks = tasks[:args.limit_tasks]
    stream_dir = args.out / args.arm / args.site
    results = stream_dir / 'results'
    pairs = [(t, k) for t in tasks for k in range(1, trials + 1)]
    paths = [results / f"task_{t['task_id']:03d}_trial_{k}.json" for t, k in pairs]
    done = [q.exists() for q in paths]
    assert done == sorted(done, reverse=True), 'Non-contiguous completed trials'
    n_done = sum(done)

    method_name = 'react0' if args.arm in JITRL else args.arm
    method_cls = METHODS[method_name]
    method = method_cls()
    if n_done:
        last = json.loads(paths[n_done - 1].read_text())
        if method.scope == 'site' or last['trial'] < trials:
            method.load(last['method_state_after'])
    if args.arm in JITRL:
        JitRLActor.rollback(stream_dir, n_done)
        actor = JitRLActor(plan['temperature'], args.site, stream_dir, plan['seed'], arm=args.arm)
        n_complete = sum(json.loads(q.read_text()).get('status') == 'complete' for q in paths[:n_done])
        assert actor.n_episodes() == n_complete, \
            f'memory has {actor.n_episodes()} episodes, {n_complete} complete trials committed'
    else:
        actor = ReActActor(plan['temperature'])
    attempts = Attempts(stream_dir / 'attempts.json')
    watchdog = Watchdog(STALL_SECONDS)
    log(f'stream {args.arm}/{args.site} set={args.site_set} tasks={len(tasks)} trials={len(pairs)} done={n_done}')

    for (task, trial), dest in zip(pairs, paths):
        if dest.exists():
            continue
        if method.scope == 'task' and trial == 1:
            method = method_cls()
        tid = task['task_id']
        seed = trial_seed(plan, tid, trial)
        key = f'task_{tid:03d}_trial_{trial}'
        watchdog.beat(f'{key} start')
        if len(attempts.previous(key)) >= MAX_ATTEMPTS:
            record = dict(
                status='infra_failure', arm=args.arm, site=args.site, site_set=args.site_set,
                port=port(args.site, args.site_set), task_id=tid, task_type=task['task_type'],
                eval_types=task['eval_types'], trial=trial, seed=seed, goal=task.get('intent'),
                end_reason='infra_failure', n_steps=0, steps=[], final_url=None, final_message=None,
                success=False, outcome=0.0, evaluation=None, pre_score=None, pre_satisfied=None,
                attempts_started_utc=attempts.previous(key), method_log=None,
                method_state_after=method.state(), completed_utc=now())
            atomic(dest, record)
            if args.arm in JITRL:
                actor.commit()
            log(f'COMMITTED {args.arm} {args.site} task={tid} trial={trial} success=False end=infra_failure '
                f'after {MAX_ATTEMPTS} unfinished attempts')
            continue
        attempt = attempts.start(key)
        started = time.monotonic()
        conf, cfg_path = task_config(tid)
        is_state = 'program_html' in conf['eval']['eval_types']
        env, obs, _info, reset_attempts = reset_with_retry(tid, seed, headless=not args.headful, log=log)
        watchdog.beat(f'{key} reset')
        steps, end_reason, live_best, live_checks = [], 'max_steps', 0.0, []
        try:
            goal = conf['intent']
            pre = live_check(env, cfg_path) if is_state else None
            guide, guide_log = method.guide(goal)
            actor.start(goal, guide)
            for i in range(plan['max_steps']):
                url_before = obs.get('url', '')
                try:
                    action, raw, meta = actor.act(obs)
                except ContextLimit as exc:
                    end_reason = 'context_limit'
                    log(f'context_limit task={tid} trial={trial} step={i}: {exc}')
                    break
                obs, _reward, terminated, truncated, _info = env.step(action)
                error = obs.get('last_action_error') or ''
                actor.observe(action, meta, error)
                step = dict(index=i, url=url_before, action=action, think=meta.get('think', ''), raw=raw,
                            error=error, url_after=obs.get('url', ''), obs_chars=meta.get('obs_chars'),
                            obs_budget=meta.get('obs_budget'), page_after=axtree_text(obs)[:TRANSCRIPT_OBS_CHARS])
                if is_state and is_write(action):
                    lc = live_check(env, cfg_path)
                    lc['step'] = i
                    live_checks.append(lc)
                    step['live_score'] = lc['score']
                    live_best = max(live_best, lc['score'])
                steps.append(step)
                watchdog.beat(f'{key} step {i}')
                if is_state and live_best >= 1.0:
                    end_reason = 'live_success'
                    break
                reason = stop_reason(action, env, terminated)
                if reason:
                    end_reason = reason
                    break
            message = final_message(env)
            final_url = env.unwrapped.page.url
            final_page = axtree_text(obs)
            watchdog.beat(f'{key} evaluation')
            evaluation = final_evaluation(env, conf, cfg_path, message, live_best)
            watchdog.beat(f'{key} actor end')
            actor_end = actor.end(obs)
        finally:
            watchdog.beat(f'{key} close')
            env.close()
        transcript = render_transcript(goal, steps, final_url, final_page, message)
        watchdog.beat(f'{key} method')
        method_log = method.after_trial(goal, transcript)
        record = dict(
            status='complete', arm=args.arm, site=args.site, site_set=args.site_set, port=port(args.site, args.site_set),
            task_id=tid, task_type=task['task_type'], eval_types=task['eval_types'], trial=trial, seed=seed,
            goal=goal, end_reason=end_reason, n_steps=len(steps), steps=steps, final_url=final_url,
            final_message=message, success=evaluation['success'], outcome=float(evaluation['success']),
            evaluation=evaluation, pre_score=pre['score'] if pre else None,
            pre_satisfied=(pre['score'] >= 1.0) if pre else None, pre_check=pre, live_checks=live_checks,
            transcript=transcript, guide_used=guide, guide_log=guide_log, method_log=method_log,
            method_state_after=method.state(), actor_end=actor_end, reset_attempts=reset_attempts,
            attempt=attempt, attempts_started_utc=attempts.previous(key),
            restore_record=restore and dict(restored_utc=restore.get('restored_utc'), claimed_by=restore.get('claimed_by')),
            elapsed_seconds=round(time.monotonic() - started, 1), completed_utc=now())
        atomic(dest, record)
        if args.arm in JITRL:
            actor.commit()
        judged = method_log.get('judge', {}).get('judged_success') if method_log else None
        log(f"COMMITTED {args.arm} {args.site} task={tid} trial={trial} success={evaluation['success']} "
            f"judged={judged} end={end_reason} steps={len(steps)} pre={record['pre_score']} "
            f"guide_chars={len(guide)}")


if __name__ == '__main__':
    main()
