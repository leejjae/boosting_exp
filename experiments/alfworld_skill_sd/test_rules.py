"""Offline checks of the rule-only parts (no server): python experiments/alfworld_skill_sd/test_rules.py"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / 'ALFWorld'):  # imported layout (IMPORT_NOTES.md)
    sys.path.insert(0, str(p))

from agent_skill import accumulate, centered
from evidence import NO_CHANGE, EvidenceTable, delta, held_object, next_location, state_key
from skills import build_prompts, parse, validate

close = lambda a, b: all(abs(x - y) < 1e-9 for x, y in zip(a, b))

# Appendix D: n trials saying the same r about an action -> action-wise EMA keeps R = r; sum gives n*r.
r = [0.8, -0.5, 0.0]
for n in (1, 2, 4):
    R, cases, same = accumulate([(j, r) for j in range(n)], 'action_ema', 0.5, 0.1, 3)
    assert close(R, r), R
    assert close(accumulate([(j, r) for j in range(n)], 'sum', 0.5, 0.1, 3)[0], [n * 0.8, n * -0.5, 0.0])
assert cases[0] == [0, 1, 3] and cases[2] == [4, 0, 0] and same[0] == [3, 0]

# Different actions do not touch each other; a silent trial changes nothing (global EMA would shrink).
R, *_ = accumulate([(1, [0.6, 0.0]), (2, [0.0, -0.4]), (3, None)], 'action_ema', 0.5, 0.1, 2)
assert close(R, [0.6, -0.4]), R
G, *_ = accumulate([(1, [0.6, 0.0]), (2, [0.0, -0.4]), (3, None)], 'global_ema', 0.5, 0.1, 2)
assert close(G, [0.15, -0.1]), G
# Later trial pulls an overlapping action: (1-λ)R + λr.
R, *_ = accumulate([(1, [1.0]), (2, [-1.0])], 'action_ema', 0.3, 0.1, 1)
assert close(R, [0.7 * 1.0 + 0.3 * -1.0])
M, *_ = accumulate([(1, [1.0]), (2, [0.2]), (3, [0.6])], 'action_mean', 0.5, 0.1, 1)
assert close(M, [0.6])
# Nobody speaks -> zeros of the right length.
assert accumulate([(1, None)], 'action_ema', 0.5, 0.1, 3)[0] == [0.0] * 3
assert accumulate([], 'global_ema', 0.5, 0.1, 2)[0] == [0.0] * 2

# Median centering is a constant shift per teacher -> the argmax of log p + beta*r is unchanged.
lp, lq = [-0.2, -1.9, -3.0, -2.2], [-1.5, -0.4, -2.0, -3.1]
raw = [q - p for q, p in zip(lq, lp)]
c = centered(lq, lp)
argmax = lambda xs: max(range(len(xs)), key=lambda i: xs[i])
assert argmax([a + b for a, b in zip(lp, raw)]) == argmax([a + b for a, b in zip(lp, c)])
assert sorted(c)[1] <= 0 <= sorted(c)[2]

# Keys and reactions.
assert held_object('You are carrying: a mug 1.') == 'mug 1' and held_object('You are not carrying anything.') == 'nothing'
assert state_key('countertop 1', 'You are carrying: a mug 1.') == 'at countertop 1, holding mug 1'
assert delta('On the desk 1, you see a pen 1.', 'On the desk 1, you see a pen 1. ') == NO_CHANGE
assert delta('x', 'Nothing happens.') == NO_CHANGE
assert next_location('start', 'go to cabinet 1', 'You arrive at cabinet 1.') == 'cabinet 1'
assert next_location('desk 1', 'go to cabinet 1', NO_CHANGE) == 'desk 1'

# Evidence table: duplicates (across and within trials) never re-enter; E_j ∩ E_k = ∅; follow window marks known.
t = EvidenceTable(window=2)
b1 = [('s0', 'go to cabinet 1', 'arrive c1'), ('s1', 'open cabinet 1', 'empty'), ('s1', 'open cabinet 1', 'empty')]
e1 = t.add_trial(1, b1)
assert [x['id'] for x in e1] == [1, 2] and e1[0]['follow'][0]['known'] is False
b2 = [('s0', 'go to cabinet 1', 'arrive c1'), ('s0', 'go to desk 1', 'arrive d1'), ('s1', 'open cabinet 1', 'empty')]
e2 = t.add_trial(2, b2)
assert [x['id'] for x in e2] == [3] and e2[0]['follow'][0]['known'] is True
assert t.add_trial(3, b1) == []
assert len(t.add_trial(4, b1, full_records=True)) == 2 and len(t.records) == 3

# Writer prompt has no outcome unless asked; validation drops bad evidence / types.
prompts = build_prompts('put a mug in cabinet', e2, [dict(key='s0', text='desk 1 has a pen 1.')])
assert 'OUTCOME' not in prompts[0] and '#3' in prompts[0] and '(already known)' in prompts[0]
assert 'success' not in prompts[0].lower().replace('"succeeded"', '')
assert 'OUTCOME OF THIS ATTEMPT: failure' in build_prompts('g', e2, [], outcome=False)[0]
items = parse('```json\n{"skills": [{"key": "s0", "type": "present", "text": "desk 1 reached.", "evidence": [3]},'
              '{"key": "s0", "type": "present", "text": "bad", "evidence": [1]},'
              '{"key": "s0", "type": "verdict", "text": "x", "evidence": [3]}]}\n```')
kept, dropped = validate(items, e2, 2)
assert [k['text'] for k in kept] == ['desk 1 reached.'] and len(dropped) == 2
print('all rule checks passed')

# |r|-weighted mean per action (specification_Rk_revision.md): its tables and appendix A, same as WebArena.
def wm(rs):
    return accumulate(list(enumerate(rs, 1)), 'action_wmean', 0.5, 0.1, len(next(r for r in rs if r)))[0]
near = lambda x, y: all(abs(a - b) < 5e-3 for a, b in zip(x, y))
assert near(wm([[0.8], [0.09]]), [0.729]) and near(wm([[0.8], [0.11]]), [0.716])
assert near(wm([[-1.0, 0.0], [-1.0, 0.0], [0.0, 0.8]]), [-1.0, 0.8])
assert near(wm([[0.8], [-1.2]]), [-0.4]) and near(wm([[0.8], [-0.3]]), [0.5])
assert near(wm([[0.5], [0.0], None]), [0.5]) and near(wm([[0.4]] * 4), [0.4]) and wm([None, [0.0]]) == [0.0]
print('wmean checks passed')

# plain EMA (GUIDE_TM.md): R_0 = 0, R_k = (1 - lam) R_{k-1} + lam r_k, no eps, silent teachers (None) skipped
def em(rs):
    return accumulate(list(enumerate(rs, 1)), 'ema', 0.5, 0.1, len(next(r for r in rs if r)))[0]
assert near(em([[0.8]]), [0.4]) and near(em([[0.8], [0.09]]), [0.245])                 # first term lam r_1; no eps
assert near(em([[0.8], None, [-0.4]]), [0.0]) and near(em([None, [0.6]]), [0.3])       # None skipped
assert near(em([[0.8, 0.0], [0.0, 0.4]]), [0.2, 0.2])                                   # r = 0 shrinks R
print('ema checks passed')
