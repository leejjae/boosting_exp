"""Route pilot on 50-episode Jericho (GUIDE_TGR.md, tools/tgr.sh): arm A of tgab (EMA beta 1.5 lam 0.5, score block,
inject_score 2) + ROUTE. run_text.py and agent_text.py are used unchanged; this file replaces four of their functions
at run time. The pilot uses the environment score on purpose (as tgab does).

Route = the actions of the earlier episode that reached the highest score at some point (ties: in fewer steps, then the
later episode), in the order they were typed, up to the step where it reached that score.
  (i)  candidates: the route's next action is added to the K proposals (through the --inject hook, 1 action)
  (ii) teachers: every teacher's score block also lists the route and says which of its actions comes next
The route's next action: the agent keeps a pointer into the route. At a step the offered action is route[ptr] when the
agent stands at that step's location; otherwise the first later route step taken at the current location (none if there
is none). The pointer moves past a route step when the agent executes it. Everything else (log p, per-episode
teachers, EMA, argmax) is the method's.

  run_route.py <out_dir> <port> <task id> <variant> [run_text flags ...]
  variant: route (i + ii) | cand (i) | text (ii) | none (neither; the route is still found and counted)
Later flags override the base ones: --accum action_wmean, --mode st_all (one teacher: score block with the route + the
facts of every episode, newest first up to FACT_CHARS), --inject_score 0, --tag, --trials, --max_steps.
JR_DEBUG=1 prints the teacher blocks."""
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
out, port, ids, variant, extra = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
assert variant in ('route', 'cand', 'text', 'none'), variant
FACT_CHARS = 40000  # one teacher with all facts (--mode st_all): newest episodes first up to this many characters
BASE = ['--mode', 'proposed', '--no_state_retrieval', '--k', '5', '--seed_llm', '--accum', 'ema', '--no_mask',
        '--beta', '1.5', '--lam', '0.5', '--score_block', '--inject_score', '2']
sys.argv = ['run_text.py', '--bench', 'jericho', '--task_ids', ids, '--port', port, '--out', out, *BASE,
            *(['--inject', '1'] if variant in ('route', 'cand') else []), *extra]
import run_text  # noqa: E402  (sets the import paths of the repo modules)
import agent_text  # noqa: E402
from agent_skill import SKILL_BLOCK  # noqa: E402
from agent_text import TextSkillAgent  # noqa: E402
from evidence import norm  # noqa: E402

CUR = None  # the agent (one per process)


class Skel(list):
    """The skeleton run_text keeps for a trial, plus that trial's whole (location, action, score after it) sequence."""


_skeleton_of = agent_text.skeleton_of


def skeleton_of(steps):
    sk = Skel(_skeleton_of(steps))
    sk.seq = [dict(s=x['state_key'], a=x['action'], score=x.get('score') or 0) for x in steps]
    return sk


def best_route(skeletons):
    best = None
    for j, sk in skeletons.items():
        seq = getattr(sk, 'seq', None)
        if not seq:
            continue
        peak = max(x['score'] for x in seq)
        if peak <= 0:
            continue
        n = next(i for i, x in enumerate(seq) if x['score'] == peak) + 1
        if best is None or (peak, -n, j) > best[0]:
            best = ((peak, -n, j), j, seq[:n])
    return best


class RouteAgent(TextSkillAgent):
    def start_trial(self, trial, skills_by_trial, **kw):
        global CUR
        super().start_trial(trial, skills_by_trial, **kw)
        b = best_route(self.skeletons)
        self.route_j, self.route, self.route_peak = (b[1], b[2], b[0][0]) if b else (0, [], 0)
        self.ptr, self._route_idx = 0, None
        self.counters.update(n_route_offered=0, n_route_added=0, n_route_followed=0, n_steps_facts_cut=0, route_from=self.route_j,
                             route_len=len(self.route), route_peak=self.route_peak)
        CUR = self

    def score(self, sys_prompt, context, candidates, skill_texts=None, block=None):
        """--mode st_all: the one teacher reads the score block (with the route) and the facts of every episode."""
        if self.mode == 'st_all' and skill_texts and block is None:
            keep, seen, n, cut = [], set(), 0, False
            for j in sorted(self.skills, reverse=True):
                for x in sorted({y['text'] for y in self.skills[j]}):
                    if x in seen:
                        continue
                    if n + len(x) > FACT_CHARS:
                        cut = True
                        continue
                    seen.add(x)
                    keep.append(x)
                    n += len(x)
            self.counters['n_steps_facts_cut'] += cut
            head = ''
            if self.score_block and self.trial_scores:
                jb = max(self.trial_scores, key=lambda x: (self.trial_scores[x], x))
                head = agent_text.score_block_text(self.union, len(self.trial_scores), jb, self.trial_scores)
                head = re.sub(r'Attempt \d+, whose facts follow, ended with score [^;]+; the best',
                              'The facts of all earlier attempts follow; the best', head)
            block = head + SKILL_BLOCK.format(skills='\n'.join(f'- {x}' for x in sorted(keep))) + '\n'
            if os.environ.get('JR_DEBUG') and len(self.trace) == 0:
                print(f'--- one-teacher block, step 0 ---\n{block[:2600]}\n...({len(block)} chars)---', flush=True)
        return super().score(sys_prompt, context, candidates, skill_texts, block)

    def route_next(self, s):
        r = self.route
        if self.ptr >= len(r):
            return None
        if r[self.ptr]['s'] == s:
            return self.ptr
        return next((i for i in range(self.ptr + 1, len(r)) if r[i]['s'] == s), None)

    def propose(self, sys_prompt, user_prompt, valid, goal):
        self._route_idx = self.route_next(self._info.get('state_key'))
        if self._route_idx is not None:
            self.counters['n_route_offered'] += 1
        return super().propose(sys_prompt, user_prompt, valid, goal)

    def after_step(self, prev_info, info, done):
        super().after_step(prev_info, info, done)
        tr, i = self.trace[-1], self._route_idx
        followed = i is not None and norm(tr['candidates'][tr['chosen']]) == norm(self.route[i]['a'])
        if followed:
            self.ptr = i + 1
            self.counters['n_route_followed'] += 1
        tr.update(route_idx=i, route_action=self.route[i]['a'] if i is not None else None, route_followed=followed,
                  route_ptr=self.ptr)


def route_candidates(skeletons, done, tried, s, valid, proposals, m):
    """Replaces agent_text.memory_candidates (called when --inject is on): the route's next action, if not proposed."""
    ag = CUR
    i = ag._route_idx
    if i is None or norm(ag.route[i]['a']) in {norm(c) for c in proposals}:
        return []
    ag.counters['n_route_added'] += 1
    return [ag.route[i]['a']]


_score_block_text = agent_text.score_block_text


def score_block_text(union, n_trials, j, scores):
    base = _score_block_text(union, n_trials, j, scores)
    ag = CUR
    if variant in ('cand', 'none') or ag is None or not ag.route:
        return base
    i = ag._route_idx
    if i is None:
        nxt = ('All of these have been typed again in this attempt.' if ag.ptr >= len(ag.route) else
               f'This attempt has typed the first {ag.ptr} of them again; none of the later ones was typed at the '
               f'current location.')
    elif i == ag.ptr:
        nxt = f'This attempt has typed the first {i} of them again; the next one is number {i + 1}: {ag.route[i]["a"]}'
    else:
        nxt = (f'This attempt has typed the first {ag.ptr} of them again and then left that order; at the current '
               f'location that attempt typed number {i + 1}: {ag.route[i]["a"]}')
    text = (f'ACTIONS OF THE ATTEMPT THAT REACHED THE HIGHEST SCORE SO FAR (attempt {ag.route_j}: score '
            f'{ag.route_peak:g} after {len(ag.route)} actions), in the order they were typed:\n'
            + '\n'.join(f'{n + 1}. {x["a"]}' for n, x in enumerate(ag.route)) + f'\n{nxt}\n')
    cut = base.rfind('\nAttempt ')
    full = base[:cut + 1] + text + base[cut + 1:] if cut >= 0 else base + text + '\n'
    if os.environ.get('JR_DEBUG') and ag.counters.get('n_teacher_calls', 0) < 1 and len(ag.trace) in (0, 3):
        print(f'--- teacher block, step {len(ag.trace)}, teacher {j} ---\n{full}---', flush=True)
    return full


run_text.skeleton_of = skeleton_of
run_text.TextSkillAgent = RouteAgent
agent_text.memory_candidates = route_candidates
agent_text.score_block_text = score_block_text
run_text.main()
