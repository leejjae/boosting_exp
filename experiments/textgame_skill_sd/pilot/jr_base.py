"""Baselines on the Jericho pilot harness (jr_rel.py, JR_BASE=<method>): Reflexion, AWM, ReasoningBank, EvoTest.

Each method steers pi_1 - the memory-less JSON actor of every arm of the harness (5 proposals, label log-probabilities,
argmax) - through ONE text, the guide, appended to the actor's system prompt as "# Guide" (as
baseline_agents.GuideJSONAgent; the proposal call and the scoring call both read it).  Nothing else of a run changes: the
flags, the prompts, the game handling (JR_NOSCORE: no score reaches any role), the seeds and the first attempt are those of
the proposed arms, and no self-teacher is called.  Every attempt starts as attempt 1 does (no records of earlier attempts):
the guide is the only memory.

  reflexion      baseline_methods.Reflexion with the official rule read for a game that one attempt cannot finish: the
                 official code reflects after every trial that did not complete the task (`if not is_success`).  A
                 50-step attempt never completes a Jericho game, so every attempt is followed by a new plan (the
                 official ALFWorld reflection query and its two examples) and no judge is asked; the last 3 plans are
                 the guide.  (reflexion_judged: the text-game port of 12/16, which writes a plan only after an attempt
                 the milestone judge calls failed.  In Zork1 the first attempt already reaches a milestone - p(YES)
                 0.999 on the shared first episode - so that rule never writes a plan there.)
  awm            baseline_methods.AWM (online): after an attempt judged successful, the workflow set is induced again
                 from that trajectory; the set is the guide.
  reasoningbank  class ReasoningBank below (google-research/reasoning-bank WebArena pipeline; the port of
                 /workspace/boosting/baselines/methods.py for the text games).
  evotest        class EvoTest below (yf-he/EvoTest src/our_agent.py, the official Jericho agent; the port of
                 /workspace/boosting/baselines/methods.py and jitrl-release alfworld_baselines/methods.py).

Where a method needs success or a score, the same LLM judges the transcript with one YES/NO token
(baseline_methods.judge, prompts/baselines/judge_jericho.txt: "did the episode reach a real milestone?").  The game's
score and the environment's outcome never reach any role.

Order inside a run.  Before attempt k (k >= 2) the method first learns from attempt k-1 (its saved steps), then writes the
guide of attempt k.  The state the guide of attempt k was written from is saved in the result file of attempt k
(`method_state`, with `guide_used`, `guide_log`, `method_log`), so a stopped run resumes from its last saved attempt, and
a run may start from a copied first attempt (no `method_state`: attempt 1 has the empty guide in every method).
"""
import glob
import json
import math
import os
from pathlib import Path

from baseline_methods import AWM, ENV, Method, P, Reflexion, Roles, fill, fit_budget, judge, transcript
from envs_text import JERICHO_GOAL


class SafeRoles(Roles):
    """Roles whose free-text call takes a system message and survives a context overflow: when the completion budget does
    not fit after the prompt, the call is repeated once with the budget that does (vLLM's message; fit_budget)."""

    def call(self, prompt, temperature=0.0, max_tokens=4096, seed=None, system=None):
        messages = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': prompt}]
        kw = dict(seed=seed) if seed is not None else {}
        try:
            res = self._chat(messages, temperature=temperature, max_tokens=max_tokens, **kw)
        except Exception as e:  # noqa: BLE001  only an overflow is retried
            left = fit_budget(str(e))
            if left is None:
                raise
            print(f'[jr_base] completion budget cut to {left} tokens (the prompt left no room for {max_tokens})', flush=True)
            res = self._chat(messages, temperature=temperature, max_tokens=left, **kw)
        return (res.choices[0].message.content or '').strip()


class EvoTest(Method):
    """EvoTest (He et al.; yf-he/EvoTest src/our_agent.py) for a game played over consecutive attempts, without the score.

    Kept: one tree of guiding prompts per game.  Before each attempt the parent is the node with the highest
    UCB = score + C * D**depth * sqrt(log N / (1 + children)) (C = 1.0, D = 0.8, N = max(2, #nodes); main.py defaults),
    and the Evolver rewrites the parent's prompt from the transcript of the attempt that used it (T = 0.7, 3000 tokens,
    the official Evolver request; an output of 10 characters or fewer keeps the parent's prompt).
    Changed, because no score exists in this setting: a node's score is the judge's p(YES) for its attempt, not the
    game score; the Evolver request loses its clauses about score increases and rewards.
    Omitted, because they are built on the score: the state-extractor code and the cross-episode memory of
    (state, action) pairs with a score gain / of loops without gain (as in the earlier ports).  The official freeze is
    tied to a won game (`_detect_victory_from_observation`) and the forced re-use of the best node to a drop of 50 game
    points; a 50-step attempt does not win and p(YES) lies in [0, 1], so neither applies: every attempt evolves.
    The root prompt is empty (the actor's own system prompt alone), so attempt 1 is the first attempt of every arm.
    `episode(trial)` -> (goal, transcript) is set by the runner: a node keeps the index of its attempt, not the text."""
    name, scope = 'evotest', 'group'
    C, D = 1.0, 0.8
    EVOL_TEMPERATURE, EVOL_MAX_TOKENS = 0.7, 3000
    ROOT = ''

    def reset(self):
        self.nodes, self.current = [], None

    def state(self):
        return dict(nodes=[dict(n) for n in self.nodes], current=self.current)

    def load(self, state):
        self.nodes, self.current = [dict(n) for n in state['nodes']], state['current']

    def _root(self):
        self.nodes.append(dict(prompt=self.ROOT, parent=None, depth=0, children=0))
        self.current = 0

    def _ucb(self, n):
        big_n = max(2, len(self.nodes))
        return n['score'] + self.C * self.D ** n['depth'] * math.sqrt(math.log(big_n) / (1 + n['children']))

    def guide(self, goal):
        if not self.nodes:
            self._root()
            return self.ROOT, dict(evo_action='root', node=0)
        scored = [i for i, n in enumerate(self.nodes) if 'score' in n]
        assert len(scored) == len(self.nodes), 'a node without a score: its attempt was not learned from'
        ucb = {i: self._ucb(self.nodes[i]) for i in scored}
        parent = max(ucb, key=ucb.get)
        p = self.nodes[parent]
        task, traj = self.episode(p['trial'])
        new = self.roles.call(fill(P['evotest_evolver'], prompt=p['prompt'] or '(none)', task=task, trajectory=traj,
                                   **ENV[self.bench]),
                              temperature=self.EVOL_TEMPERATURE, max_tokens=self.EVOL_MAX_TOKENS,
                              seed=getattr(self, 'seed', None))
        kept = len(new) <= 10
        if kept:
            new = p['prompt']
        p['children'] += 1
        self.nodes.append(dict(prompt=new, parent=parent, depth=p['depth'] + 1, children=0))
        self.current = len(self.nodes) - 1
        return new, dict(evo_action='evolve', node=self.current, parent=parent, kept_parent_prompt=kept,
                         ucb={str(i): round(v, 6) for i, v in ucb.items()})

    def after_trial(self, goal, trajectory):
        if not self.nodes:  # a copied first attempt: it was played with the root prompt
            self._root()
        verdict = judge(self.roles, self.bench, goal, trajectory)
        n = self.nodes[self.current]
        assert 'score' not in n, 'the node of this attempt already has a score'
        n['score'], n['trial'] = verdict['p_success'], self.last_trial
        return dict(judge=verdict, node=self.current)


class ReasoningBank(Method):
    """ReasoningBank (google-research/reasoning-bank, WebArena pipeline_memory.py / induce_memory.py /
    memory_management.py; no MaTTS) for a game played over consecutive attempts.

    After an attempt: the YES/NO judge decides success, and the official success or failure instruction (T = 1.0)
    extracts at most 3 memory items from the query and the trajectory; the output is split on blank lines, as the original
    does.  Before an attempt: the memory items of the TOP_N most similar earlier entries are put in the actor's system
    prompt after the original preface.  The original ranks the entries by the cosine similarity of the query embeddings
    (top 1).  Every attempt at one game has the same query, so every entry has the same similarity: the latest TOP_N
    entries are taken (JR_RB_TOP, default 1 = the original's n), and no embedding is computed.
    Differences from the original, as in the earlier port: the judge is one YES/NO token, so no rationale ("The task
    succeeded because ...") is appended; our actor writes no free reasoning, so the trajectory is the transcript the
    other baselines read (the game's opening text, each command and the game's reply), not think / action pairs."""
    name, scope = 'reasoningbank', 'group'
    TOP_N = int(os.environ.get('JR_RB_TOP') or 1)
    EXTRACT_TEMPERATURE, EXTRACT_MAX_TOKENS = 1.0, 2048
    PREFACE = ("Below are some memory items that I accumulated from past interaction from the environment that may be "
               "helpful to solve the task. You can use it when you feel it's relevant. In each step, please first "
               "explicitly discuss if you want to use each memory item or not, and then take action.")

    def reset(self):
        self.bank = []  # dict(query, status, memory_items, trial), in the order of the attempts

    def state(self):
        return dict(bank=[dict(b) for b in self.bank])

    def load(self, state):
        self.bank = [dict(b) for b in state['bank']]

    def guide(self, goal):
        if not self.bank:
            return '', dict(retrieved=[])
        assert all(b['query'] == goal for b in self.bank), 'entries with another query need the embedding ranking'
        order = list(range(len(self.bank)))[::-1][:self.TOP_N]
        items = [it for i in order for it in self.bank[i]['memory_items']]
        log = dict(retrieved=[dict(trial=self.bank[i]['trial'], status=self.bank[i]['status']) for i in order],
                   bank=len(self.bank))
        return (self.PREFACE + '\n\n' + '\n\n'.join(items)).strip(), log

    def after_trial(self, goal, trajectory):
        verdict = judge(self.roles, self.bench, goal, trajectory)
        ok = verdict['judged_success']
        out = self.roles.call(f'**Query:** {goal}\n\n**Trajectory:**\n{trajectory}',
                              system=fill(P['rb_success' if ok else 'rb_failure'], **ENV[self.bench]),
                              temperature=self.EXTRACT_TEMPERATURE, max_tokens=self.EXTRACT_MAX_TOKENS,
                              seed=getattr(self, 'seed', None))
        self.bank.append(dict(query=goal, status='success' if ok else 'fail', memory_items=out.split('\n\n'),
                              trial=self.last_trial))
        return dict(judge=verdict, memory=out)


class NoJudge:
    """The roles of a method that asks no judge: every attempt counts as one that did not complete the task."""

    def __init__(self, roles):
        self._roles = roles

    def __getattr__(self, name):
        return getattr(self._roles, name)

    def yes_no(self, prompt):
        return dict(p_success=0.0, judged_success=False, label_missing=[], not_asked=True)


REGISTRY = dict(reflexion=lambda roles, bench: Reflexion(NoJudge(roles), bench), reflexion_judged=Reflexion, awm=AWM,
                reasoningbank=ReasoningBank, evotest=EvoTest)


def transcript_of(saved):
    """The transcript of a saved attempt: the game's opening text, then each command and the game's reply."""
    steps = saved['steps']
    return transcript(steps[0]['observation'] if steps else '', steps)


class Runner:
    """One baseline method over the attempts of one run.  `read(trial)` returns the saved result of an attempt."""

    def __init__(self, name, roles, read, bench='jericho', goal=JERICHO_GOAL):
        assert name in REGISTRY, f'JR_BASE={name}: one of {sorted(REGISTRY)}'
        self.name, self.read, self.goal = name, read, goal
        self.method = REGISTRY[name](roles, bench)
        self.method.episode = lambda trial: (lambda d: (d['goal'], transcript_of(d)))(read(trial))
        self.saved = {}

    def before_trial(self, trial, seed=None):
        """Learn from attempt trial-1, then write the guide of this attempt.  Returns the guide."""
        m = self.method
        m.reset()
        m.seed = seed
        log = None
        if trial > 1:
            prev = self.read(trial - 1)
            state = prev.get('method_state')
            assert state is not None or trial == 2, f'attempt {trial - 1} holds no method_state (only a copied attempt 1 may)'
            assert state is None or prev.get('baseline') == self.name, (prev.get('baseline'), self.name)
            if state is not None:
                m.load(state)
            m.last_trial = trial - 1
            log = m.after_trial(prev['goal'], transcript_of(prev))
        guide, glog = m.guide(self.goal)
        self.saved = dict(baseline=self.name, guide_used=guide, guide_log=glog, method_log=log, method_state=m.state())
        judged = (log or {}).get('judge') or {}
        print(f"JR_BASE {self.name} attempt {trial}: guide {len(guide)} characters"
              + (f", attempt {trial - 1} judged {'YES' if judged.get('judged_success') else 'NO'} "
                 f"(p {judged.get('p_success', float('nan')):.3f})" if judged and not judged.get('not_asked') else ''), flush=True)
        return guide


def file_reader(out, tag, task_id):
    """read(trial) for a run of jr_rel.py: <out>/jericho/<tag>/<game>/results/task_<id>_run_<trial>.json (one game per run)."""
    out = Path(out).resolve()   # as run_text resolves --out: the place does not move with the working directory

    def read(trial):
        fs = glob.glob(f'{out}/jericho/{tag}/*/results/task_{int(task_id):04d}_run_{trial:02d}.json')
        assert len(fs) == 1, (trial, fs)
        return json.loads(Path(fs[0]).read_text())
    return read
