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
"""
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


class TextSkillAgent(SkillAgent):
    def __init__(self, args, bench, **kw):
        super().__init__(args, **kw)
        assert bench in SYS, bench
        self.bench = bench

    def start_trial(self, trial, skills_by_trial, seed=None, env_notes=None):
        super().start_trial(trial, skills_by_trial, seed=seed, env_notes=env_notes)
        self.recent = []  # (action, reaction) of this trial
        self.counters.update(n_offlist_candidates=0)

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
        return candidates, proposal_raw
