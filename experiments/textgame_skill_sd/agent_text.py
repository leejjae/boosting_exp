"""Skill self-teacher agent for text games (Jericho, ScienceWorld), GUIDE_TG.md.

Same method as experiments/alfworld_skill_sd/agent_skill.py: SkillAgent.generate_action is used as is (K proposals,
one-token label scoring by pi_1 and by each per-trial teacher j < k, centered log-ratios r_j, R = accumulate(...)
with --accum ema / action_wmean, a_t = argmax log p + beta R). Only the environment-specific parts are replaced:

  get_prompts  a plain text-game prompt (no LLM summary call, no ALFWorld phases): goal, last 10 steps with their
               reactions, inventory, location description, current observation, and what the agent may type
               (Jericho: the engine's valid actions; ScienceWorld: action templates + visible objects); the part
               before 'TASK:\\n1. Analyze progress' is the shared scoring context, as in ALFWorld.
  propose      the K options as written (whitespace normalized, duplicates merged). No repair to a valid list:
               both parsers accept commands outside the detected lists ("teleport to kitchen", "pick up the
               thermometer"); an unknown command gets the parser's message, which becomes a (no change) record.
               n_offlist_candidates counts options that are not in info['valid'] (logs only).
  state_of     info['state_key'] = the location (envs_text.py).
  delta_of     envs_text.delta_text (also maps "No known action matches that input." to (no change)).

Pilot options (GUIDE_TGP.md; all off by default, the runs above are unchanged). They read the skeleton of each
earlier trial j: the ordered actions after which the environment changed (the look or inventory probe differs;
output-only actions such as look, examine or focus are not in it), first occurrence only, written by rule from
the trial's own steps (no LLM, no outcome). The progress point in trial j = the last skeleton step the current
trial has already repeated.
  inject M     (1) after the K proposals, add up to M skeleton actions: per earlier trial (latest first) its
               first step after the progress point that is executable here (done at this state in that trial,
               or in the valid list), then other skeleton steps done at this state, by the number of trials;
               never an action already tried at this state in this trial, already proposed, or one that led
               into this state from another (a move to where the agent is). They are scored like the proposals
               (log p, teacher terms, argmax).
  procedure    (2) teacher j also reads one sentence: the skeleton of trial j, the steps already repeated in
               this trial, and the next step of trial j.
  k_after K'   the control of (1): K' proposals from trial 2 on (trial 1 keeps K).
"""
from collections import Counter

from evidence import norm
from agent_skill import SkillAgent
from envs_text import delta_text
from src.openai_helpers import chat_completion_with_retries, extract_json_from_response, response_text

SYS = {
    'jericho': ("You are playing a text adventure game (interactive fiction). You act by typing one short command "
                "per turn, such as 'north', 'take lamp', 'open mailbox' or 'put coin in slot'. Explore, collect "
                "useful objects and solve puzzles to earn points."),
    'sciworld': ("You are an agent in ScienceWorld, a text-based simulation of science experiments in a house with "
                 "several rooms. You act by typing one command per turn, built from the ACTION TEMPLATES with OBJ "
                 "replaced by the name of an object you can see, such as 'teleport to kitchen', 'pick up "
                 "thermometer', 'move metal pot to stove' or 'focus on water'. Use 'focus on' only on the object "
                 "the task asks about: focusing on a wrong object ends the task."),
}
FALLBACK = {'jericho': 'look', 'sciworld': 'look around'}
RECENT = 10
OBS_CHARS = 300


def clean(text):
    return ' '.join(str(text or '').split()).strip().rstrip('.')


# ── pilot: skeletons of earlier trials (GUIDE_TGP.md) ─────────────────────────
SKELETON_DELTA_CHARS = 80
PROCEDURE_MAX_STEPS = 25


def world_changed(before, after):
    """The environment changed: the look or the inventory probe differs (text games)."""
    return (before.get('look'), before.get('inv')) != (after.get('look'), after.get('inv'))


def skeleton_of(steps):
    """[{'s', 'a', 'd', 'to'}] of one trial: the actions after which the environment changed, in order, first
    occurrence of each (state, action); 'to' = the state after it (None after the last step). A step's
    'world_change' is used when saved; older trials compare the probes of consecutive steps (the last step then
    counts as unchanged)."""
    out, seen = [], set()
    for i, s in enumerate(steps):
        if 'world_change' in s:
            changed = bool(s['world_change'])
        elif i + 1 < len(steps):
            n = steps[i + 1]
            changed = (s['location'], s['inventory']) != (n['location'], n['inventory'])
        else:
            changed = False
        key = (s['state_key'], norm(s['action']))
        if changed and key not in seen:
            seen.add(key)
            out.append(dict(s=s['state_key'], a=s['action'], d=clean(s.get('delta'))[:SKELETON_DELTA_CHARS],
                            to=steps[i + 1]['state_key'] if i + 1 < len(steps) else None))
    return out


def progress(sk, done):
    """Index of the last step of skeleton sk already repeated in this trial (done = {(state, norm action)}), or -1."""
    p = -1
    for i, x in enumerate(sk):
        if (x['s'], norm(x['a'])) in done:
            p = i
    return p


def memory_candidates(skeletons, done, tried, s, valid, proposals, m):
    """Up to m skeleton actions for state s (see the module docstring, inject). A next step may come from another
    state when it is in the valid list; the fill by frequency takes steps done at s only. A step that led into s
    from another state (a move to where the agent already is) is never taken."""
    valid_n = {norm(v) for v in valid or []}
    taken = {norm(c) for c in proposals}
    out = []

    def usable(x, anywhere):
        a = norm(x['a'])
        here = x['s'] == s or (anywhere and a in valid_n)
        into_s = x.get('to') == s and x['s'] != s
        return (here and not into_s and (s, a) not in tried and a not in taken
                and a not in {norm(o) for o in out})

    for j in sorted(skeletons, reverse=True):  # the next step of each earlier trial, latest trial first
        sk = skeletons[j]
        nxt = next((x for x in sk[progress(sk, done) + 1:] if usable(x, True)), None)
        if nxt is not None and len(out) < m:
            out.append(nxt['a'])
    count, first, text = Counter(), {}, {}
    for j in sorted(skeletons):
        for i, x in enumerate(skeletons[j]):
            if usable(x, False):
                a = norm(x['a'])
                count[a] += 1
                first.setdefault(a, (j, i))
                text.setdefault(a, x['a'])
    for a in sorted(count, key=lambda a: (-count[a], first[a])):
        if len(out) >= m:
            break
        if a not in {norm(o) for o in out}:
            out.append(text[a])
    return out[:m]


def procedure_text(j, sk, done):
    """Teacher j's procedure sentence (see the module docstring, procedure), or None for an empty skeleton."""
    if not sk:
        return None
    shown = sk[:PROCEDURE_MAX_STEPS]
    steps = '; '.join(f"{i}. {x['a']} ({x['s']})" + (f" -> {x['d']}" if x['d'] else '')
                      for i, x in enumerate(shown, 1))
    did = [i for i, x in enumerate(shown, 1) if (x['s'], norm(x['a'])) in done]
    p = progress(shown, done)
    nxt = next(((i, x) for i, x in enumerate(shown, 1) if i - 1 > p and (x['s'], norm(x['a'])) not in done), None)
    text = f'in attempt {j}, the environment changed after these actions, in this order: {steps}.'
    text += (f" In this attempt you have already done step{'s' if len(did) > 1 else ''} {', '.join(map(str, did))}."
             if did else ' In this attempt you have done none of these steps yet.')
    text += (f" The next step in attempt {j} was step {nxt[0]}: {nxt[1]['a']} ({nxt[1]['s']})." if nxt
             else f' This attempt has already done every later step of attempt {j}.')
    return text


class TextSkillAgent(SkillAgent):
    def __init__(self, args, bench, inject=0, procedure=False, k_after=None, **kw):
        super().__init__(args, **kw)
        assert bench in SYS, bench
        self.bench = bench
        self.inject, self.procedure, self.k_after = inject, procedure, k_after
        self.k_first = args.top_actions
        self.skeletons, self.done_changed, self._info = {}, set(), {}
        self._n_base, self._injected = None, []

    def start_trial(self, trial, skills_by_trial, seed=None, env_notes=None, skeletons=None):
        super().start_trial(trial, skills_by_trial, seed=seed, env_notes=env_notes)
        self.recent = []  # (action, reaction) of this trial
        self.counters.update(n_offlist_candidates=0)
        self.skeletons = {j: v for j, v in (skeletons or {}).items() if j < trial}
        self.done_changed = set()  # (state, norm action) after which the environment changed, this trial
        if self.k_after:
            self.args.top_actions = self.k_after if trial > 1 else self.k_first
        # after_step runs for every arm, so its counters are set for every arm (not only the pilot ones)
        self.counters.update(n_injected=0, n_injected_chosen=0, n_world_change=0)

    def skills_for(self, j, s):
        texts = super().skills_for(j, s)
        if self.procedure and j in self.skeletons:
            t = procedure_text(j, self.skeletons[j], self.done_changed)
            if t:
                texts = texts + [t]
        return texts

    def after_step(self, prev_info, info, done):
        """Pilot bookkeeping after env.step and observe: the world change of the executed action, the injection."""
        tr = self.trace[-1]
        changed = (not done) and world_changed(prev_info, info)
        if changed:
            self.done_changed.add((tr['state_key'], norm(tr['candidates'][tr['chosen']])))
            self.counters['n_world_change'] += 1
        chose_injected = self._n_base is not None and tr['chosen'] >= self._n_base
        self.counters['n_injected_chosen'] += chose_injected
        tr.update(world_change=changed, n_proposed=self._n_base, injected=list(self._injected),
                  injected_chosen=chose_injected)

    # ── environment hooks ───────────────────────────────────────────────────
    def state_of(self, info):
        return info['state_key']

    def delta_of(self, prev_observation, observation):
        return delta_text(prev_observation, observation)

    def observe(self, prev_observation, observation):
        d = super().observe(prev_observation, observation)
        tr = self.trace[-1]
        self.recent.append((tr['candidates'][tr['chosen']], observation))
        return d

    def _add_to_game_history(self, state_node, action, full_response, info):
        self.game_history.append(dict(state=state_node.state, action=action))

    # ── prompt ──────────────────────────────────────────────────────────────
    def get_prompts(self, state_node, info=None):
        info = info or {}
        self._info = info
        k = self.args.top_actions
        start = max(0, len(self.recent) - RECENT)
        recent = '\n'.join(f'Step {start + i}: {a} -> {clean(o)[:OBS_CHARS]}'
                           for i, (a, o) in enumerate(self.recent[start:])) or 'none'
        opt = []
        for i in range(1, k + 1):
            opt.append(f'    "reasoning{i}": "Why this action helps now",')
            opt.append(f'    "option{i}": "one command",')
            if self.args.confidence_mode == 'verbalized':
                opt.append(f'    "confidence{i}": 80,')
        conf = (f'\n- confidence1 + ... + confidence{k} MUST equal 100, with meaningful differences'
                if self.args.confidence_mode == 'verbalized' else '')
        user = f"""TASK GOAL: {state_node.goal_text}

RECENT STEPS (action -> what the environment returned):
{recent}

INVENTORY: {info.get('inv') or 'unknown'}

LOCATION: {info.get('look') or 'unknown'}

CURRENT OBSERVATION: {state_node.state}

{info.get('reference', '')}

TASK:
1. Analyze progress: what has been achieved, and what is the next objective?
2. Propose {k} different next actions, each one command the game accepts.

RESPONSE FORMAT (JSON):
{{
    "progress_analysis": "What you've achieved and current challenges",
    "next_objective": "Your next goal",
{chr(10).join(opt)}
    "best_action": 1
}}

IMPORTANT:
- Each option is a single command, not a sentence or a list
- Don't repeat actions that had no effect or create loops{conf}
"""
        return SYS[self.bench], user, ''

    # ── proposal ────────────────────────────────────────────────────────────
    def propose(self, sys_prompt, user_prompt, valid, goal):
        step = len(self.trace)
        kw = dict(seed=(self.seed * 1000 + step) * 10) if self.seed_llm and self.seed is not None else {}
        res = chat_completion_with_retries(
            model=self.args.llm_model, sys_prompt=sys_prompt, prompt=user_prompt, max_tokens=1500,
            temperature=self.args.llm_temperature, response_format=self._response_format(),
            base_url=self.args.llm_base_url, enable_thinking=False, **kw)
        proposal_raw = response_text(res)
        parsed = extract_json_from_response(proposal_raw) or {}
        valid_n = {norm(v) for v in valid or []}
        candidates, seen = [], set()
        for i in range(1, self.args.top_actions + 1):
            opt = clean(parsed.get(f'option{i}'))
            if not opt or norm(opt) in seen or (self.bench == 'sciworld' and norm(opt) == 'reset task'):
                continue
            seen.add(norm(opt))
            candidates.append(opt)
            if valid_n and norm(opt) not in valid_n:
                self.counters['n_offlist_candidates'] += 1
        if not parsed:
            self.counters['n_json_parse_failures'] += 1
        if not candidates:
            candidates = [FALLBACK[self.bench]]
        self._n_base, self._injected = len(candidates), []
        if self.inject and self.skeletons:
            self._injected = memory_candidates(self.skeletons, self.done_changed, self.executed,
                                               self._info.get('state_key'), valid, candidates, self.inject)
            candidates = candidates + self._injected
            self.counters['n_injected'] += len(self._injected)
        return candidates, proposal_raw
