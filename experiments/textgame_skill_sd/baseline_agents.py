"""Actors of the text-game baselines (GUIDE_TGB.md).

  GuideJSONAgent   the actor of our method (agent_text.TextSkillAgent: one JSON proposal call with K = 5 options,
                   one-token label scoring by pi_1, argmax), with a method's guide appended to the system prompt as
                   "# Guide". The guide is in the prompt of both the proposal and the scoring, so the action is
                   argmax_a log pi(a | s, g) over the K proposals. With an empty guide this is exactly the first
                   trial of our method. Used by Reflexion, AWM and ACE (baseline_methods.py).
  ReActTextAgent   0-shot ReAct: the same observation context (goal, last 10 steps with their replies, inventory,
                   location, current observation, what may be typed), then "Think: ... / Action: ..." in one call
                   (T = 0.7). The command is used as written (no repair, as our proposals).
  JitRLTextAgent   memory-on JitRL with judge-only step rewards, Eq. 25 normalization and the logit update (ported
                   from /workspace/boosting/baselines/jitrl.py and jitrl-release/experiments/alfworld_jitrl):
                   score(a) = log p(a) + w * A_tilde(s, a) over C = the K JSON proposals (log p = their label
                   scores, as our method) plus remembered actions with a positive mean return that are valid here.
                   Retrieval: same location key (the room), task-goal 1-gram Jaccard > 0.27, similarity =
                   0.7 * history Jaccard + 0.3 * task Jaccard >= 0.1 - 0.1 * min(step / 20, 1), top k = 3.
                   A(s, a) = mean discounted return (gamma 0.95) of a among the retrieved steps - overall mean, with
                   the adaptive exploration bonus; A_tilde = A / (max_C |A| + eps); w = min(1 + episodes/50 * 0.5, 1.5).
                   After each trial the actor model scores every step on a seven-level rubric (x 0.1, no outcome),
                   and the steps enter the group's memory (Jericho: the game; ScienceWorld: the task type).
"""
import json
import math
import random
import re
from collections import Counter

import numpy as np

from agent_text import FALLBACK, TextSkillAgent, clean
from evidence import norm
from src.openai_helpers import chat_completion_with_retries, response_text


class GuideJSONAgent(TextSkillAgent):
    def __init__(self, args, bench, seed_llm=True):
        super().__init__(args, bench, mode='st_all', scoring='label', use_mask=False, state_retrieval=False,
                         seed_llm=seed_llm)
        self.guide = ''

    def start_guided_trial(self, trial, guide='', seed=None):
        self.guide = guide or ''
        super().start_trial(trial, {}, seed=seed)  # no skills: log q = log p(. | s, g), action = argmax

    def get_prompts(self, state_node, info=None):
        sys_prompt, user, extra = super().get_prompts(state_node, info=info)
        if self.guide:
            sys_prompt += f'\n\n# Guide\n{self.guide}'
        return sys_prompt, user, extra


# ---- ReAct ---------------------------------------------------------------------------------------------------------
REACT_FORMAT = ('\n\nEach turn, think about the situation, then give exactly one command.\n\n# Output format\n'
                'Think: <your reasoning>\nAction: <one command>')
ACTION_RE = re.compile(r'Action\s*:\s*', re.I)


def parse_react(raw):
    """(think, command) from 'Think: ... Action: ...'; command = first line after the last 'Action:', unquoted."""
    m = None
    for m in ACTION_RE.finditer(raw or ''):
        pass
    if m is None:
        return (raw or '').strip(), ''
    think = raw[:m.start()].replace('Think:', '', 1).strip()
    lines = raw[m.end():].strip().splitlines()
    cmd = lines[0] if lines else ''
    cmd = cmd.strip().strip('`').strip().rstrip('.').strip().strip('"\'').strip()
    return think, clean(cmd)


class ReActTextAgent(TextSkillAgent):
    def __init__(self, args, bench, seed_llm=True, max_tokens=1024):
        super().__init__(args, bench, mode='st_all', scoring='label', use_mask=False, state_retrieval=False,
                         seed_llm=seed_llm)
        self.max_tokens = max_tokens

    def start_guided_trial(self, trial, guide='', seed=None):
        assert not guide, 'ReAct has no memory'
        super().start_trial(trial, {}, seed=seed)
        self.counters.update(n_parse_failures=0)

    def prompts(self, state_node, info):
        sys_prompt, user, _ = self.get_prompts(state_node, info=info)
        return sys_prompt + REACT_FORMAT, self._context(user) + 'Think, then give the next action.'

    def generate_action(self, state_node, info=None):
        info = info or {}
        s = self.state_of(info)
        sys_prompt, user = self.prompts(state_node, info)
        step = len(self.trace)
        kw = dict(seed=(self.seed * 1000 + step) * 10) if self.seed_llm and self.seed is not None else {}
        res = chat_completion_with_retries(model=self.args.llm_model, sys_prompt=sys_prompt, prompt=user,
                                           max_tokens=self.max_tokens, temperature=self.args.llm_temperature,
                                           base_url=self.args.llm_base_url, enable_thinking=False, **kw)
        raw = response_text(res)
        think, action = parse_react(raw)
        parsed = bool(action)
        if not parsed:
            self.counters['n_parse_failures'] += 1
            action = FALLBACK[self.bench]
        valid_n = {norm(v) for v in info.get('valid') or []}
        if valid_n and norm(action) not in valid_n:
            self.counters['n_offlist_candidates'] += 1
        self._add_to_game_history(state_node, action, raw, info)
        self.trace.append(dict(state_key=s, candidates=[action], chosen=0, r={}, masked_trials=[], think=think,
                               parsed=parsed, raw=raw))
        return action, raw


# ---- JitRL ---------------------------------------------------------------------------------------------------------
EPS = 1e-8
GAMMA = 0.95
TOP_K, R_THRESHOLD, TASK_SIM_THRESHOLD = 3, 0.1, 0.27
HISTORY_WEIGHT, TASK_WEIGHT = 0.7, 0.3
EXPLORATION_RATE, EXPLORATION_ALPHA = 0.65, 1.0
REWARD_SCALE = 0.1
ALLOWED = (-10.0, -6.0, -3.0, 0.0, 3.0, 6.0, 10.0)
P_FLOOR = 1e-6
STATE_CHARS = 400


def tokens(text):
    return [t for t in (text or '').lower().replace('\n', ' ').split() if t.isalpha() or t.isalnum()]


def jaccard1(a, b):
    ca, cb = Counter(a), Counter(b)
    if not ca or not cb:
        return 0.0
    return sum((ca & cb).values()) / sum((ca | cb).values())


def discounted(rewards, gamma=GAMMA):
    return sum((gamma ** u) * r for u, r in enumerate(rewards or ()))


def exploration_probability(action_rewards):
    """ALFWorld/src/jitrl_agent.py calculate_exploration_probability (as boosting/baselines/jitrl.py)."""
    scores = []
    for _a, rewards in action_rewards.items():
        if len(rewards) < 2:
            continue
        mean, std = float(np.mean(rewards)), float(np.std(rewards))
        cv = std / mean if mean > 0 else float('inf')
        conf = (max(0.0, mean) * (1.0 / (1.0 + cv))) ** EXPLORATION_RATE * max(len(rewards) / 4.0, 1)
        scores.append(conf)
    if not scores:
        return 0.8
    return max(0.05, min(0.8, 1 / (1 + max(scores))))


def normalize_adv(avg, overall, opts_norm):
    """Eq. 25: A = avg - overall, divided by max |A| over the candidate set C (plus eps)."""
    adv = {a: v - overall for a, v in avg.items()}
    denom = max([abs(adv[n]) for n in opts_norm if n in adv] or [0.0]) + EPS
    return {a: v / denom for a, v in adv.items()}


class JitRLMemory:
    """The group's step memory. Entries: dict(loc, goal_tokens, hist_tokens, action (normalized), ret)."""

    def __init__(self):
        self.memory, self.episodes = [], 0
        self.rng = random.Random(0)
        self.history, self.records, self.goal = [], [], ''

    def add_episode_line(self, line):
        g = tokens(line['goal'])
        for e in line['entries']:
            self.memory.append(dict(loc=e['loc'], goal_tokens=g, hist_tokens=tokens(e['hist']), action=e['action'],
                                    ret=e['ret']))
        self.episodes += 1

    def start_episode(self, seed, goal):
        self.rng = random.Random(seed)
        self.history, self.records, self.goal = [], [], goal

    def retrieve(self, loc):
        goal_t, hist_t = tokens(self.goal), tokens(' '.join(self.history))
        thr = R_THRESHOLD - 0.1 * min(len(self.history) / 20.0, 1.0)
        scored = []
        for m in self.memory:
            if m['loc'] != loc:
                continue
            task_sim = jaccard1(goal_t, m['goal_tokens'])
            if task_sim <= TASK_SIM_THRESHOLD:
                continue
            sim = HISTORY_WEIGHT * jaccard1(hist_t, m['hist_tokens']) + TASK_WEIGHT * task_sim
            if sim < thr:
                continue
            scored.append((sim, m['ret'], m['action']))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return scored[:TOP_K]

    def decide(self, loc, cands, logp, valid):
        """(options, index of the chosen one, log). cands / logp: the K proposals and their log p (label scores)."""
        opts = [dict(action=a, norm=norm(a), p=math.exp(lp)) for a, lp in zip(cands, logp)]
        nearest = self.retrieve(loc)
        log = dict(n_retrieved=len(nearest), injected=[])
        if nearest:
            action_rewards = {}
            for _sim, ret, a in nearest:
                action_rewards.setdefault(a, []).append(ret)
            have = {o['norm'] for o in opts}
            ground = {norm(v): v for v in valid or []}
            for norm_a, rewards in action_rewards.items():
                if norm_a in have or not rewards or sum(rewards) / len(rewards) <= 0:
                    continue
                g = ground.get(norm_a) if ground else norm_a
                if g is None:
                    continue
                opts.append(dict(action=g, norm=norm_a, p=0.0))
                have.add(norm_a)
                log['injected'].append(g)
            avg = {a: sum(v) / len(v) for a, v in action_rewards.items()}
            allr = [x for v in action_rewards.values() for x in v]
            count = len(allr)
            overall = sum(allr) / count if count else 0.0
            explore = exploration_probability(action_rewards)
            added = False
            for o in opts:
                if o['norm'] not in avg:
                    avg[o['norm']] = (overall + (EXPLORATION_ALPHA / count if count else EXPLORATION_ALPHA)
                                      if self.rng.random() < explore else 0.0)
                    added = True
            if added and avg:
                overall = sum(avg.values()) / len(avg)
            adv = normalize_adv(avg, overall, [o['norm'] for o in opts])
            w = min(1.0 + (self.episodes / 50.0) * 0.5, 1.5)
            for o in opts:
                o['adv'] = adv.get(o['norm'], 0.0)
                o['score'] = math.log(max(o['p'], P_FLOOR)) + w * o['adv']
            log.update(exploration_prob=explore, episode_weight=w)
        else:
            for o in opts:
                o['adv'], o['score'] = 0.0, math.log(max(o['p'], P_FLOOR))
        best = max(range(len(opts)), key=lambda i: (opts[i]['score'], -i))
        base = int(np.argmax(logp))
        log.update(changed=best != base, options=[dict(action=o['action'], p=round(o['p'], 4), adv=round(o['adv'], 4),
                                                       score=round(o['score'], 4)) for o in opts])
        return opts, best, log

    def record(self, loc, action, state_text, next_text):
        self.records.append(dict(loc=loc, action=action, norm=norm(action), hist=' '.join(self.history),
                                 state_text=state_text, next_text=next_text))
        self.history.append(norm(action))

    def judge_prompt(self, goal):
        lines = []
        for i, r in enumerate(self.records):
            lines.append(f"Step {i}:")
            lines.append(f"  State: {clean(r['state_text'])[:STATE_CHARS]}")
            lines.append(f"  Action: {r['action']}")
        lines.append(f"Step {len(self.records)}: State: {clean(self.records[-1]['next_text'])[:STATE_CHARS] if self.records else ''}")
        return (f'Score each action in this episode.\n\nTASK GOAL: {goal}\n\n\nTrajectory:\n' + '\n'.join(lines) +
                f'\n\nReturn one entry per step (steps 0..{len(self.records) - 1}), with\n'
                '`detailed_reasoning` as ONE sentence of at most 25 words.')

    def end_episode(self, roles, sys_prompt, seed):
        """Judge every step with the actor model; returns (memory line or None, judge log). The caller stores the
        line (memory file) and then calls add_episode_line, so a crash never leaves half an episode in memory."""
        if not self.records:
            return None, dict(stored=False, reason='no steps')
        scores, reasons, attempts = roles.step_scores(sys_prompt, self.judge_prompt(self.goal),
                                                      [r['action'] for r in self.records], allowed=ALLOWED, seed=seed)
        if scores is None:
            return None, dict(stored=False, reason='judge failed', attempts=attempts)
        rewards = [s * REWARD_SCALE for s in scores]
        entries = [dict(loc=r['loc'], hist=r['hist'], action=r['norm'], ret=round(discounted(rewards[i:]), 6))
                   for i, r in enumerate(self.records)]
        return dict(goal=self.goal, entries=entries), dict(stored=True, raw_scores=scores, reasons=reasons,
                                                           attempts=attempts)


class JitRLTextAgent(GuideJSONAgent):
    def __init__(self, args, bench, seed_llm=True):
        super().__init__(args, bench, seed_llm=seed_llm)
        self.jitrl = JitRLMemory()

    def start_guided_trial(self, trial, guide='', seed=None, goal=''):
        assert not guide, 'JitRL steers the choice through its memory, not a guide'
        super().start_guided_trial(trial, '', seed=seed)
        self.jitrl.start_episode(seed, goal)
        self.counters.update(n_steps_with_retrieval=0, n_jitrl_changed=0, n_memory_actions_injected=0)

    def generate_action(self, state_node, info=None):
        info = info or {}
        s = self.state_of(info)
        sys_prompt, user_prompt, _ = self.get_prompts(state_node, info=info)
        candidates, proposal_raw = self.propose(sys_prompt, user_prompt, info.get('valid', []), info.get('goal'))
        log_p = self.score(sys_prompt, self._context(user_prompt), candidates)
        opts, best, jlog = self.jitrl.decide(s, candidates, log_p, info.get('valid', []))
        self.counters['n_steps_with_retrieval'] += jlog['n_retrieved'] > 0
        self.counters['n_jitrl_changed'] += jlog['changed']
        self.counters['n_memory_actions_injected'] += len(jlog['injected'])
        action = opts[best]['action']
        self._add_to_game_history(state_node, action, proposal_raw, info)
        self.trace.append(dict(state_key=s, candidates=[o['action'] for o in opts], chosen=best, r={}, masked_trials=[],
                               log_p=log_p, scores=[o['score'] for o in opts], base_choice=int(np.argmax(log_p)),
                               jitrl=jlog, proposal_raw=proposal_raw))
        return action, proposal_raw

    def observe(self, prev_observation, observation):
        d = super().observe(prev_observation, observation)
        tr = self.trace[-1]
        self.jitrl.record(tr['state_key'], tr['candidates'][tr['chosen']], prev_observation, observation)
        return d


def load_memory_lines(path, done):
    """Memory lines of committed trials only (done(task, trial) -> bool), last write per (task, trial), file order."""
    if not path.exists():
        return []
    keep = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            x = json.loads(line)
        except json.JSONDecodeError:  # a torn last line after a crash
            continue
        keep[(x['task'], x['trial'])] = x
    return [x for k, x in keep.items() if done(*k)]
