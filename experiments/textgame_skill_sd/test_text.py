"""Offline checks of the text-game port (no LLM): accumulation rules = ALFWorld's, environment adapters, prompt split.

  .venv_tg/bin/python experiments/textgame_skill_sd/test_text.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALF = HERE.parents[1] / 'experiments/alfworld_skill_sd'
for p in (ALF, ALF / 'ALFWorld'):
    sys.path.insert(0, str(p))
sys.path.insert(0, str(HERE))
import os  # noqa: E402

from agent_skill import accumulate  # noqa: E402
from evidence import NO_CHANGE  # noqa: E402
from envs_text import JerichoGame, SciWorldTask, delta_text, sciworld_room  # noqa: E402


def close(a, b):
    return all(abs(x - y) < 1e-9 for x, y in zip(a, b))


def em(rs):
    return accumulate([(j, r) for j, r in enumerate(rs, 1)], 'ema', 0.5, 0.1, len(next(r for r in rs if r)))[0]


def wm(rs):
    return accumulate([(j, r) for j, r in enumerate(rs, 1)], 'action_wmean', 0.5, 0.1, len(next(r for r in rs if r)))[0]


# rules: the same numbers as experiments/alfworld_skill_sd/test_rules.py (GUIDE_TM.md)
assert close(em([[0.8]]), [0.4])
assert close(em([[0.8], [0.09]]), [0.245])
assert close(em([[0.8], None, [-0.4]]), [0.0])
assert close(em([None, [0.6]]), [0.3])
assert close(em([[0.8, 0], [0, 0.4]]), [0.2, 0.2])
assert close(wm([[0.8], [-0.4]]), [(0.8 * 0.8 - 0.4 * 0.4) / 1.2])
print('rule checks passed (ema, wmean)')

# delta / state key
assert delta_text('You are in a room.', 'You are in a room.') == NO_CHANGE
assert delta_text('x', 'No known action matches that input.') == NO_CHANGE
assert delta_text('x', 'Nothing happens.') == NO_CHANGE
assert delta_text('x', 'You move to the kitchen.') == 'You move to the kitchen.'
assert sciworld_room('This room is called the kitchen. In it, you see:') == 'kitchen'
assert sciworld_room('') == 'unknown'
print('delta / state key checks passed')

# Jericho adapter (needs the ROMs)
roms = Path(os.environ.get('JERICHO_ROMS', '/workspace/jericho_roms'))
g = JerichoGame(roms / 'zork1.z5', seed=42)
obs, info = g.reset()
assert info['state_key'] == 'West House' and info['valid'] and 'mailbox' in info['look'].lower(), info
moves0 = info['moves']
obs, r, done, info = g.step('open mailbox')
assert 'leaflet' in obs.lower() and info['moves'] == moves0 + 1, (obs, info)  # look / inventory probes cost no move
obs, r, done, info = g.step('north')
assert info['state_key'] == 'North House', info['state_key']  # Jericho object name of the room
assert info['max_score'] == 350 and info['score'] == 0 and not info['won']
g.close()
print('jericho adapter checks passed')

# ScienceWorld adapter (needs Java)
t = SciWorldTask('boil', 21)
obs, info = t.reset()
assert info['state_key'] == 'bathroom' and info['goal_text'].startswith('Your task is to boil'), info['state_key']
assert 'teleport OBJ' in info['reference'] and 'reset task' not in info['reference']
obs, r, done, info = t.step('teleport to kitchen')
assert info['state_key'] == 'kitchen' and info['score'] == 0 and not done, (obs, info['state_key'])
obs, r, done, info = t.step('foo bar')
assert delta_text('You teleport to the kitchen.', obs) == NO_CHANGE
obs, r, done, info = t.step('reset task')  # replaced by look around: the task is never restarted
assert info['state_key'] == 'kitchen'
print('sciworld adapter checks passed')

print('all text-game checks passed')
