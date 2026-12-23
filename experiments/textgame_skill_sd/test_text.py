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

# pilot (GUIDE_TGP.md): skeleton, progress, injected actions, procedure sentence
from agent_text import memory_candidates, procedure_text, progress, rule_no_effect, skeleton_of, world_changed  # noqa: E402


def st(s, a, look, inv='nothing', **kw):
    return dict(state_key=s, action=a, location=look, inventory=inv, delta=f'{a} done', **kw)


# old trials (no world_change field): probes of consecutive steps; look / focus leave them as they were
old = [st('hallway', 'look around', 'L0'), st('hallway', 'teleport to kitchen', 'L0'),
       st('kitchen', 'open fridge', 'K0'), st('kitchen', 'focus on lead', 'K1'),
       st('kitchen', 'move lead to metal pot', 'K1'), st('kitchen', 'open fridge', 'K2'),
       st('kitchen', 'activate stove', 'K2')]
sk = skeleton_of(old)
assert [x['a'] for x in sk] == ['teleport to kitchen', 'open fridge', 'move lead to metal pot'], sk
assert sk[0] == dict(s='hallway', a='teleport to kitchen', d='teleport to kitchen done', to='kitchen')
assert skeleton_of([st('k', 'open a', 'L0', world_change=True)])[0]['to'] is None
# saved world_change wins (pilot runs), including the last step
new = [st('kitchen', 'activate stove', 'K', world_change=True), st('kitchen', 'look', 'K', world_change=False)]
assert [x['a'] for x in skeleton_of(new)] == ['activate stove']
assert world_changed(dict(look='a', inv='x'), dict(look='a', inv='y'))
assert not world_changed(dict(look='a', inv='x'), dict(look='a', inv='x'))
assert progress(sk, set()) == -1
assert progress(sk, {('kitchen', 'open fridge')}) == 1
assert progress(sk, {('kitchen', 'move lead to metal pot')}) == 2  # the last repeated step, order not required
S = {1: sk, 2: [dict(s='kitchen', a='open fridge', d=''), dict(s='kitchen', a='move metal pot to stove', d=''),
                dict(s='kitchen', a='activate stove', d='')]}
done = {('kitchen', 'open fridge')}
# per trial, latest first: trial 2's next step after 'open fridge', then trial 1's
got = memory_candidates(S, done, {('kitchen', 'open fridge')}, 'kitchen', [], ['look around'], 2)
assert got == ['move metal pot to stove', 'move lead to metal pot'], got
# already proposed or already tried here: skipped; m caps the list; another state: only valid-list actions
assert memory_candidates(S, done, {('kitchen', 'open fridge'), ('kitchen', 'move metal pot to stove')}, 'kitchen',
                         [], ['move lead to metal pot'], 2) == ['activate stove']
assert memory_candidates(S, done, set(), 'kitchen', [], [], 1) == ['move metal pot to stove']
assert memory_candidates(S, set(), set(), 'workshop', [], [], 2) == []
assert memory_candidates(S, set(), set(), 'workshop', ['teleport to kitchen'], [], 2) == ['teleport to kitchen']
# next steps first (trial 1's 'b'; trials 2 and 3 have none after their progress point), then by frequency ('c')
S3 = {1: [dict(s='k', a='b', d=''), dict(s='k', a='c', d='')], 2: [dict(s='k', a='c', d=''), dict(s='k', a='x', d='')],
      3: [dict(s='k', a='z', d='')]}
assert memory_candidates(S3, {('k', 'z'), ('k', 'x')}, {('k', 'z'), ('k', 'x')}, 'k', [], [], 3) == ['b', 'c']
# frequency fill alone (both progress points at the end): two skeletons before one, then the earlier trial
e = lambda a: dict(s='k', a=a, d='')  # noqa: E731
S4 = {1: [e('a1'), e('c'), e('e')], 2: [e('c'), e('a2'), e('e')]}
assert memory_candidates(S4, {('k', 'e')}, {('k', 'e')}, 'k', [], [], 3) == ['c', 'a1', 'a2']
# never a move into the current state; the valid list admits next steps only, not the frequency fill
S5 = {1: [dict(s='bathroom', a='teleport to kitchen', d='', to='kitchen'), dict(s='kitchen', a='open oven', d='', to='kitchen'),
          dict(s='kitchen', a='teleport to hallway', d='', to='hallway'), dict(s='hallway', a='wait', d='', to='hallway')]}
assert memory_candidates(S5, set(), set(), 'kitchen', ['teleport to kitchen', 'open oven'], [], 2) == \
    ['open oven', 'teleport to hallway']
assert memory_candidates(S5, {('kitchen', 'teleport to hallway')}, set(), 'kitchen', ['wait'], [], 2) == ['wait', 'open oven']
assert memory_candidates(S5, {('hallway', 'wait')}, set(), 'kitchen', ['wait'], [], 2) == ['open oven', 'teleport to hallway']
t = procedure_text(2, S[2], done)
assert t.startswith('in attempt 2, the environment changed after these actions, in this order: 1. open fridge (kitchen)')
assert 'already done step 1.' in t and 'The next step in attempt 2 was step 2: move metal pot to stove (kitchen).' in t
t = procedure_text(2, S[2], set())
assert 'done none of these steps yet' in t and 'was step 1: open fridge' in t
assert 'every later step' in procedure_text(2, S[2], {('kitchen', 'activate stove')})
assert procedure_text(1, [], done) is None
assert not any(w in procedure_text(2, S[2], done).lower() for w in ('success', 'fail', 'score', 'reward', 'won'))
print('pilot checks passed (skeleton, progress, injection, procedure)')

# (a) rule_noeffect: writer no_effect dropped, one rule sentence per (no change) record of E_k, idempotent
st = [dict(state_key='kitchen', action='focus on lead', no_change=True, next_observation='No known action matches that input.'),
      dict(state_key='kitchen', action='open cupboard', no_change=False, next_observation='The cupboard is now open.')]
recs = [dict(id=1, key='kitchen', action='focus on lead', delta=NO_CHANGE), dict(id=2, key='kitchen', action='open cupboard',
        delta='The cupboard is now open.')]
writer = [dict(key='kitchen', type='no_effect', text='focus on lead here gives no change', evidence=[1]),
          dict(key='kitchen', type='sequence', text='open cupboard opens the cupboard', evidence=[2])]
f = rule_no_effect(writer, recs, st, 2)
assert [x['text'] for x in f] == ['open cupboard opens the cupboard',
                                  'in the kitchen, typing "focus on lead" returned: "No known action matches that input."'], f
assert f[1]['type'] == 'no_effect' and f[1]['evidence'] == [1] and f[1]['trial'] == 2
assert rule_no_effect(f, recs, st, 2) == f
assert not any(w in f[1]['text'] for w in ('succe', 'fail', 'score', 'reward', 'won'))
print('rule_noeffect checks passed')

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

# score text (GUIDE_ERSC.md)
from envs_text import buffer_with_score_text, score_text  # noqa: E402
_o = 'Taken.\n\n[Your score has just gone up by five points.]'
assert score_text(_o, 5, 'as_is') == _o and score_text(_o, 5, 'hide') == 'Taken.' and score_text(_o, 5, 'show') == '[score +5] Taken.'
assert score_text('Taken.', 0, 'show') == 'Taken.' and score_text('You die.', -10, 'show') == '[score -10] You die.'
_s = [dict(state_key='hall', action='take key', observation='Hall', next_observation=_o, reward=5),
      dict(state_key='hall', action='wait', observation=_o, next_observation='Taken.', reward=0)]
assert [d for _, _, d in buffer_with_score_text(_s, 'hide')] == ['Taken.', NO_CHANGE]
assert [d for _, _, d in buffer_with_score_text(_s, 'show')] == ['[score +5] Taken.', 'Taken.']
print('all text-game checks passed')
