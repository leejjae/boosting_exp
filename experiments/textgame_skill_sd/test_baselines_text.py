"""Offline checks of the text-game baselines (no LLM, no environment): GUIDE_TGB.md.

  .venv_tg/bin/python experiments/textgame_skill_sd/test_baselines_text.py
"""
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALF = HERE.parents[1] / 'experiments/alfworld_skill_sd'
for p in (ALF, ALF / 'ALFWorld'):
    sys.path.insert(0, str(p))
sys.path.insert(0, str(HERE))

from main import build_parser  # noqa: E402
from src.evaluation import StateNode  # noqa: E402
import ace_playbook as ace  # noqa: E402
from agent_text import TextSkillAgent  # noqa: E402
from baseline_agents import (GuideJSONAgent, JitRLMemory, ReActTextAgent, load_memory_lines, normalize_adv,  # noqa: E402
                             parse_react)
from baseline_methods import ACE, AWM, ENV, P, Reflexion, fill, transcript  # noqa: E402

cfg = build_parser().parse_args(['--room_type', 'kitchen'])
cfg.top_actions = 5
info = dict(inv='You are carrying nothing.', look='West of House. You are standing in an open field.',
            reference='VALID ACTIONS (detected by the game engine; other commands may also work):\nnorth, open mailbox',
            valid=['north', 'open mailbox'], state_key='West of House')
node = StateNode(state='You are standing in an open field west of a white house.', goal=None,
                 goal_text='Explore the game world.', phase=None)

# 1. the JSON actor with an empty guide = our method's actor (trial 1); a guide only extends the system prompt
for bench in ('jericho', 'sciworld'):
    ours = TextSkillAgent(cfg, bench, mode='proposed', accum='ema', use_mask=False, state_retrieval=False, seed_llm=True)
    ours.start_trial(1, {}, seed=7)
    g = GuideJSONAgent(cfg, bench)
    g.start_guided_trial(1, '', seed=7)
    assert g.get_prompts(node, info) == ours.get_prompts(node, info)
    assert g.mode == 'st_all' and not g.skills
    g.start_guided_trial(2, 'Plan: open the mailbox first.', seed=8)
    s2, u2, _ = g.get_prompts(node, info)
    s1, u1, _ = ours.get_prompts(node, info)
    assert u2 == u1 and s2 == s1 + '\n\n# Guide\nPlan: open the mailbox first.'
print('guide actor = our actor when the guide is empty; the guide only extends the system prompt')

# 2. ReAct: same observation context as the JSON actor, Think/Action parsing
r = ReActTextAgent(cfg, 'jericho')
r.start_guided_trial(1, '', seed=7)
sp, up = r.prompts(node, info)
assert up.startswith(ours._context(ours.get_prompts(node, info)[1])) and 'Analyze progress' not in up
assert sp.endswith('Action: <one command>')
assert parse_react('Think: the mailbox may hold a leaflet.\nAction: open mailbox') == ('the mailbox may hold a leaflet.', 'open mailbox')
assert parse_react('Think: go.\nAction: `north`\nextra line')[1] == 'north'
assert parse_react('Action: "take lamp".')[1] == 'take lamp'
assert parse_react('Think: x. Action: a\nAction: look around')[1] == 'look around'
assert parse_react('I would go north.')[1] == ''
print('ReAct prompt and parsing ok')

# 3. JitRL: Eq. 25 normalization, retrieval keys, decision
adv = normalize_adv({'a': 1.0, 'b': -0.5}, 0.25, ['a', 'b'])
assert abs(adv['a'] - 1.0) < 1e-6 and abs(adv['b'] + 1.0) < 1e-6
m = JitRLMemory()
m.add_episode_line(dict(goal='Explore the game world.', entries=[
    dict(loc='West of House', hist='', action='open mailbox', ret=0.9),
    dict(loc='West of House', hist='', action='north', ret=-0.6),
    dict(loc='Kitchen', hist='', action='take bottle', ret=0.5)]))
m.start_episode(1, 'Explore the game world.')
assert [x[2] for x in m.retrieve('West of House')] == ['open mailbox', 'north'] and m.retrieve('Attic') == []
import math  # noqa: E402
opts, best, log = m.decide('West of House', ['north', 'open mailbox'], [math.log(0.7), math.log(0.3)], info['valid'])
assert log['n_retrieved'] == 2 and opts[best]['action'] == 'open mailbox' and log['changed']
opts, best, log = m.decide('Attic', ['north', 'open mailbox'], [math.log(0.7), math.log(0.3)], info['valid'])
assert log['n_retrieved'] == 0 and best == 0 and not log['changed']
m2 = JitRLMemory()  # a remembered good action that is not proposed is injected when it is valid here
m2.add_episode_line(dict(goal='Explore the game world.', entries=[dict(loc='West of House', hist='', action='open mailbox', ret=0.9)]))
m2.start_episode(1, 'Explore the game world.')
opts, best, log = m2.decide('West of House', ['north'], [0.0], info['valid'])
assert log['injected'] == ['open mailbox'] and opts[best]['action'] == 'north'  # p = 0 keeps it behind (as upstream)
m.record('West of House', 'open mailbox', 'obs a', 'obs b')
m.record('West of House', 'take leaflet', 'obs b', 'obs c')
jp = m.judge_prompt('Explore the game world.')
assert 'Step 0:' in jp and 'Action: take leaflet' in jp and 'steps 0..1' in jp and m.records[1]['hist'] == 'open mailbox'
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / 'mem.jsonl'
    f.write_text(json.dumps(dict(task=3, trial=1, goal='g', entries=[])) + '\n'
                 + json.dumps(dict(task=3, trial=2, goal='g', entries=[])) + '\n{"task": 3, "tri')
    got = load_memory_lines(f, lambda t, k: k == 1)
    assert [(x['task'], x['trial']) for x in got] == [(3, 1)]
print('JitRL normalization, retrieval, decision, memory file ok')

# 4. methods: state round trip, guides, ACE curator operations, prompts fully filled
rf = Reflexion(None, 'jericho')
assert rf.guide('g') == ('', {'n_plans': 0})
rf.memory = ['p1', 'p2', 'p3', 'p4']
text, glog = rf.guide('g')
assert 'Trial 0:\np2' in text and 'p1' not in text and glog['n_plans'] == 3
rf2 = Reflexion(None, 'jericho')
rf2.load(json.loads(json.dumps(rf.state())))
assert rf2.guide('g') == rf.guide('g')
aw = AWM(None, 'sciworld')
assert aw.guide('g')[0] == ''
aw.workflows = 'Workflow: heat\nSteps:\n1. move {object} to stove'
assert aw.guide('g')[0].startswith('Use these workflows')
ac = ACE(None, 'jericho')
assert ac.guide('g')[0] == ''
ac.playbook, _ = ace.apply_curator_operations(ac.playbook, [dict(type='ADD', section='strategies_and_hard_rules',
                                                                  content='When a door is locked, look for a key.')],
                                               ace.get_next_global_id(ac.playbook))
assert re.search(r'\[shr-00001\].*look for a key', ac.playbook) and ac.guide('g')[0].startswith('PLAYBOOK')
for bench in ('jericho', 'sciworld'):
    for name in ('ace_reflector', 'ace_curator', 'awm_induce', f'judge_{bench}'):
        txt = fill(P[name], task='T', trajectory='X', playbook='B', question_context='T', current_playbook='B',
                   final_generated_code='X', guidebook='R', workflows='W', **ENV[bench])
        assert '{{' not in txt, (name, re.findall(r'\{\{\w+\}\}', txt))
    assert f'step_score_system_{bench}' in P
tr = transcript('Opening.', [dict(action='north', next_observation='North of House. ' + 'x' * 900)])
assert tr.startswith('Opening.\n> north\nNorth of House.') and len(tr.splitlines()[-1]) == 500
print('methods: state, guides, ACE operations, prompts ok')

# ---- JitRL step judge: whitespace-free grammar and context fit --------------------------------------------------
import baseline_methods as bmod  # noqa: E402
g = bmod.step_score_grammar()
assert g.startswith('root ::= "{\\"step_analysis\\":[" row ("," row)* "],\\"overall_assessment\\":" string "}"')
assert '"\\n"' not in g and ' ws ' not in g and 'ws ::=' not in g  # no whitespace rule between tokens
assert 'score ::= "-"?' in g
from baseline_agents import ALLOWED  # noqa: E402
ga = bmod.step_score_grammar(None, ALLOWED)
assert 'score ::= "-10" | "-6" | "-3" | "10" | "0" | "3" | "6"' in ga, ga
g3 = bmod.step_score_grammar(3)
assert g3.splitlines()[0].count('row') == 3 and '*' not in g3.splitlines()[0]
err = ("Error code: 400 - {'object': 'error', 'message': \"This model's maximum context length is 16384 tokens. "
       "However, you requested 20260 tokens (2260 in the messages, 18000 in the completion).")
assert bmod.fit_budget(err) == 16384 - 2260
assert bmod.fit_budget('JSONDecodeError: Expecting value') is None
assert bmod.fit_budget(err.replace('2260 in', '16384 in')) is None
row = '{"step":0,"action":"open door","detailed_reasoning":"It opens.","score":3}'
assert bmod.decode_scores('{"step_analysis":[' + row + '],"overall_assessment":"ok"}', 1)[0]['score'] == 3
print('jitrl step judge: grammar, context fit ok')
print('ALL BASELINE CHECKS PASSED')
