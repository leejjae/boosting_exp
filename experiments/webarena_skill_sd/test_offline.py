"""Offline checks (no sites, no LLM): WebArena/.venv/bin/python experiments/webarena_skill_sd/test_offline.py"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'webarena_baselines'), str(HERE)]

import webdelta as wd
from agent_web import accumulate, centered, split_candidates
from skills_web import EvidenceTable, build_prompts, parse, validate

A = """RootWebArea 'Orders', focused
\t[10] navigation ''
\t\t[11] link '\\ue604 SALES', clickable
\t\t\tStaticText 'SALES'
\t[20] main ''
\t\t[21] button 'Search', clickable
\t\t[22] textbox '', clickable
\t\tStaticText 'Order #000000170'
\t\tStaticText 'Status: Canceled'
"""
B = A.replace("StaticText 'Status: Canceled'", "StaticText 'Status: Complete'\n\t\tStaticText 'Total: $12.00'")
la, lab, ta = wd.parse_tree(A)
assert ta == 'Orders' and "link 'SALES'" in la and 'SALES' not in la and lab['21'] == "button 'Search'", (la, lab)
assert lab['22'] == 'textbox' and wd.action_text("fill('22', 'x')", lab) == "fill [textbox #22] 'x'"
assert wd.action_text("click('21')", lab) == "click [button 'Search']"
assert wd.bids_in("scroll(0, 200)") == [] and wd.bids_in("click('21')") == ['21']
tb = wd.parse_tree(B)
r = wd.reaction('http://h/a?x=1', wd.parse_tree(A), 'http://h/a?x=1', tb, '')
assert r['kind'] == 'changed' and r['added'] == ['Status: Complete', 'Total: $12.00'] and r['removed'] == ['Status: Canceled']
assert wd.reaction('http://h/a', wd.parse_tree(A), 'http://h/a', wd.parse_tree(A), '')['kind'] == wd.NO_CHANGE
nav = wd.reaction('http://h/a', wd.parse_tree(A), 'http://h/b', tb, '')
assert nav['kind'] == 'navigated' and wd.did_not_work(wd.reaction('u', wd.parse_tree(A), 'u', tb, 'Timeout 500ms'))
bp = wd.Boilerplate(); boiler = bp.lines([("/x", la), ("/y", tb[0]), ("/z", la)])
assert "link 'SALES'" in boiler and 'Total: $12.00' not in boiler
d = wd.detail(nav, boiler)
assert 'Total: $12.00' in d and "link 'SALES'" not in d, d
# same reaction -> same key regardless of boilerplate; different content -> different key
assert nav['key'] == wd.reaction('http://h/c', wd.parse_tree(A), 'http://h/b', tb, '')['key']
assert nav['key'] != wd.reaction('http://h/a', tb, 'http://h/b', wd.parse_tree(A), '')['key']

# candidates
raw = "Think: look.\nAction 1: click('21')\nAction 2: fill('22', 'order 170')\nAction 3: scroll(0, 300)"
assert split_candidates(raw) == ["click('21')", "fill('22', 'order 170')", 'scroll(0, 300)']
assert split_candidates("Think: x\nAction: click('3')") == ["click('3')"]

# accumulation (appendix D) and centering
R, *_ = accumulate([(1, [0.8, -0.5, 0.0]), (2, [0.8, -0.5, 0.0])], 'action_ema', 0.5, 0.1, 3)
assert all(abs(x - y) < 1e-9 for x, y in zip(R, [0.8, -0.5, 0.0]))

# |r|-weighted mean per action (specification_Rk_revision.md): the numbers of its tables and appendix A
def wm(rs):
    return accumulate(list(enumerate(rs, 1)), 'action_wmean', 0.5, 0.1, len(next(r for r in rs if r)))[0]
close = lambda x, y: all(abs(a - b) < 5e-3 for a, b in zip(x, y))
assert close(wm([[0.8], [0.09]]), [0.729]) and close(wm([[0.8], [0.11]]), [0.716])      # 2.1: no step at eps
assert close(wm([[-1.0, 0.0], [-1.0, 0.0], [0.0, 0.8]]), [-1.0, 0.8])                   # 2.4: actions apart
assert close(wm([[0.8], [-1.2]]), [-0.4]) and close(wm([[0.8], [-0.3]]), [0.5])         # 2.5: loud side wins
assert close(wm([[0.5], [0.0], None]), [0.5]) and close(wm([None, [0.0], [-0.3]]), [-0.3])  # silence / first
assert close(wm([[0.4]] * 4), [0.4]) and wm([None, [0.0]]) == [0.0]                     # repeat / nobody spoke
R = wm([[0.9, -0.2], [-0.1, 0.6], [0.3, 0.0]])
assert min(0.9, -0.1, 0.3) <= R[0] <= max(0.9, -0.1, 0.3) and -0.2 <= R[1] <= 0.6        # range
_, cases, same = accumulate([(1, [0.8, 0.0]), (2, [-0.3, 0.2])], 'action_wmean', 0.5, 0.1, 2)
assert cases == [[0, 1, 1], [1, 1, 0]] and same == [[0, 1], [0, 0]]

def em(rs):  # plain EMA (GUIDE_TM.md): R_0 = 0, R_k = (1 - lam) R_{k-1} + lam r_k, no eps, None skipped
    return accumulate(list(enumerate(rs, 1)), 'ema', 0.5, 0.1, len(next(r for r in rs if r)))[0]
assert close(em([[0.8]]), [0.4]) and close(em([[0.8], [0.09]]), [0.245])
assert close(em([[0.8], None, [-0.4]]), [0.0]) and close(em([None, [0.6]]), [0.3])
assert close(em([[0.8, 0.0], [0.0, 0.4]]), [0.2, 0.2])

c = centered([-1.0, -0.2, -3.0], [-0.5, -0.5, -2.0])
assert sorted(c)[1] == 0.0

# evidence table: dedup on (s, a, Δs key); detail changes do not create new records
b1 = [dict(s='p', a='click [button A]', dkey='k1', detail='d1', short='s1'),
      dict(s='p', a='click [button B]', dkey='k2', detail='d2', short='s2')]
t = EvidenceTable(window=2)
e1 = t.add_trial(1, b1)
assert [x['id'] for x in e1] == [1, 2] and e1[0]['follow'][0]['known'] is False
b2 = [dict(b1[0], detail='d1 longer'), dict(s='p', a='click [button C]', dkey='k3', detail='d3', short='s3')]
e2 = t.add_trial(2, b2)
assert [x['id'] for x in e2] == [3]

# writer prompt: no outcome; validation drops evidence outside E_k
pr = build_prompts('find order 170', e2, [dict(key='p', text='button A opens x')])
assert 'OUTCOME' not in pr[0] and '#3' in pr[0] and 'success' not in pr[0].lower()
items = parse('{"skills": [{"key": "p", "type": "present", "text": "C shows d3.", "evidence": [3]},'
              ' {"key": "p", "type": "present", "text": "old", "evidence": [1]}]}')
kept, dropped = validate(items, e2, 2)
assert [k['text'] for k in kept] == ['C shows d3.'] and len(dropped) == 1
print('all offline checks passed')
# boilerplate: revisits / scrolls of one path never count twice
bp = wd.Boilerplate()
assert bp.lines([('/p', ['menu', 'review Rachel']), ('/p', ['menu', 'review Rachel']), ('/q', ['menu'])]) == set()
assert bp.lines([('/p', ['menu', 'Rachel']), ('/q', ['menu', 'x']), ('/r', ['menu', 'Rachel2'])]) == {'menu'}
for i in range(6):
    bp.update([(f'/s{i}', ['menu', f'item {i}'])])
assert bp.lines([]) == {'menu'}
print('boilerplate checks passed')
