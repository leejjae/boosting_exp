"""Jericho and ScienceWorld for the skill self-teacher agent (GUIDE_TG.md).

Both give the run loop the contract of the ALFWorld wrapper (experiments/alfworld_skill_sd/ALFWorld/src/env.py):
  reset() -> (observation, info);  step(action) -> (observation, reward, done, info);  close()
with info = goal_text, valid, inv, look, state_key, score, raw_score, max_score, won, moves, and for the prompt
reference = the text block that lists what the agent may type. Every step counts against the 50-step budget, which the
run loop enforces (the environments' own limits are set out of the way).

state key s_t = the current location (Jericho: the player's room object; ScienceWorld: "This room is called the X").
Δs_t (evidence) = NO_CHANGE when the reaction is the previous observation again or a parser/no-effect message.
No outcome reaches the agent: info['score'] / ['won'] are read by the run loop for the result file only.
"""
import re
from pathlib import Path

from evidence import NO_CHANGE, norm

# Messages that mean the command did nothing (beside an unchanged observation).
NO_EFFECT = {'nothing happens.', 'no known action matches that input.'}

JERICHO_GOAL = 'Explore the game world, solve its puzzles and earn as many points as possible.'


def delta_text(prev_observation, observation):
    obs = (observation or '').strip()
    if not obs or norm(obs) in NO_EFFECT or norm(obs) == norm(prev_observation):
        return NO_CHANGE
    return obs


GAME_SCORE = re.compile(r'\s*\[?\s*your score has (?:just )?(?:gone|went) (?:up|down)[^.\]]*\.?\s*\]?', re.IGNORECASE)
SCORE_TEXT = ('as_is', 'hide', 'show')


def score_text(observation, reward, mode):
    """What the agent reads about the score (GUIDE_ERSC.md). as_is: the game's own text. hide: the game's score message
    removed. show: the same, and a step that changed the score starts with [score +5]. The number is the game's."""
    if mode == 'as_is':
        return observation
    text = GAME_SCORE.sub('', observation or '').strip()
    return f'[score {reward:+g}] {text}'.strip() if mode == 'show' and reward else text


def buffer_with_score_text(steps, mode):
    """[(place, action, response)] of a trial saved as_is, with the responses as `mode` would have shown them."""
    out, prev = [], score_text(steps[0]['observation'], 0, mode) if steps else ''
    for s in steps:
        nxt = score_text(s['next_observation'], s['reward'], mode)
        out.append((s['state_key'], s['action'], delta_text(prev, nxt)))
        prev = nxt
    return out


class JerichoGame:
    """One Jericho game (FrotzEnv). look / inventory are read by saving and restoring the emulator state, so they
    cost no game move (as the JitRL Jericho driver, /workspace/jitrl/Jericho/src/env.py)."""
    bench = 'jericho'

    def __init__(self, rom, seed):
        from jericho import FrotzEnv
        self.env = FrotzEnv(str(rom), seed=seed)
        self.max_score = self.env.get_max_score()

    def _probe(self, cmd):
        saved = self.env.get_state()
        obs = self.env.step(cmd)[0]
        self.env.set_state(saved)
        return (obs or '').strip()

    def _info(self, raw, done):
        loc = self.env.get_player_location()
        valid = [] if done else sorted(self.env.get_valid_actions())
        score = raw.get('score', 0)
        return dict(goal_text=JERICHO_GOAL, goal=None, valid=valid,
                    look='' if done else self._probe('look'), inv='' if done else self._probe('inventory'),
                    state_key=(loc.name.strip() if loc is not None and loc.name else 'unknown'),
                    score=score, raw_score=score, max_score=self.max_score, moves=raw.get('moves'),
                    won=bool(self.env.victory()),
                    reference=('VALID ACTIONS (detected by the game engine; other commands may also work):\n'
                               + (', '.join(valid) or '(none detected)')))

    def reset(self):
        obs, raw = self.env.reset()
        return obs.strip(), self._info(raw, done=False)

    def step(self, action):
        obs, reward, done, raw = self.env.step(action)
        return obs.strip(), reward, done, self._info(raw, done)

    def close(self):
        self.env.close()


_SCIWORLD = None  # one JVM per process, reused across tasks and trials


def sciworld_env():
    global _SCIWORLD
    if _SCIWORLD is None:
        from scienceworld import ScienceWorldEnv
        _SCIWORLD = ScienceWorldEnv('', envStepLimit=100000)  # the run loop enforces max_steps
    return _SCIWORLD


_ROOM = re.compile(r'this room is called the ([^.]+)\.', re.IGNORECASE)


def sciworld_room(look):
    m = _ROOM.search(look or '')
    return m.group(1).strip().lower() if m else 'unknown'


class SciWorldTask:
    """One ScienceWorld task variation (simplification 'easy'). Score in [-100, 100]: a task that ends in a wrong
    final state gives -100; the result keeps it as raw_score and reports score = max(0, raw_score)."""
    bench = 'sciworld'
    DROP = {'reset task'}

    def __init__(self, task_name, variation, simplification='easy'):
        self.env = sciworld_env()
        self.task_name, self.variation, self.simplification = task_name, variation, simplification
        self.max_score = 100

    def _info(self, raw, done):
        look = raw.get('look', '')
        templates = [t for t in self.env.get_possible_actions() if t not in self.DROP]
        objects = sorted(set(self.env.get_possible_objects()))
        raw_score = raw.get('score', 0)
        return dict(goal_text=self.goal, goal=None, valid=list(raw.get('valid', [])), look=look.strip(),
                    inv=raw.get('inv', '').strip(), state_key=sciworld_room(look),
                    score=max(0, raw_score), raw_score=raw_score, max_score=100, moves=raw.get('moves'),
                    won=raw_score >= 100,
                    reference=('ACTION TEMPLATES (replace OBJ with an object name):\n' + ', '.join(templates)
                               + '\n\nOBJECTS YOU CAN SEE:\n' + ', '.join(objects)))

    def reset(self):
        self.env.load(self.task_name, self.variation, self.simplification, generateGoldPath=False)
        obs, raw = self.env.reset()
        self.goal = self.env.get_task_description().strip()
        return obs.strip(), self._info(raw, done=False)

    def step(self, action):
        if norm(action) in self.DROP:  # never restart the task inside a trial
            action = 'look around'
        obs, reward, done, raw = self.env.step(action)
        return obs.strip(), reward, done, self._info(raw, done)

    def close(self):
        pass  # the JVM is kept for the next task (sciworld_env)


def make_env(plan, task, seed, roms=None):
    if plan['bench'] == 'jericho':
        return JerichoGame(Path(roms) / task['rom'], seed)
    return SciWorldTask(task['task_name'], task['variation'], plan.get('simplification', 'easy'))


def group_of(plan, task):
    """Result folder of a task: the game (Jericho) or the task type (ScienceWorld)."""
    return task['game'] if plan['bench'] == 'jericho' else task['task_name']
