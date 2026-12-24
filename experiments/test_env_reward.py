"""Checks of env_reward.py (specification appendix D) and of mode records in the ALFWorld agent (fake scorer, no
server): .venv_alf/bin/python experiments/test_env_reward.py"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALF = HERE / 'alfworld_skill_sd'
for q in (ALF, ALF / 'ALFWorld'):
    sys.path.insert(0, str(q))
sys.path.append(str(HERE))
from env_reward import HIDDEN, f0_block, f_block, log_normalize, new_policy, norm  # noqa: E402
import math  # noqa: E402

close = lambda a, b: all(abs(x - y) < 1e-9 for x, y in zip(a, b))  # noqa: E731
lines = lambda b: [x[2:].split(' | ') for x in b.splitlines() if x.startswith('- ')]  # noqa: E731
rng = random.Random(0)

assert f_block([]) == '' and f0_block([], ['a']) == ('', [False])                                  # D1
ACTS = [f'go to cabinet {i}' for i in range(1, 9)]
for _ in range(2000):
    recs = [(f'at place {rng.randint(1, 3)}, holding nothing', rng.choice(ACTS), f'reply {rng.randint(1, 4)}\n x')
            for _ in range(rng.randint(0, 12))]
    cands = rng.sample(ACTS, 5)
    b, tried = f0_block(recs, cands)
    L = lines(b)
    assert len(L) == sum(tried) and all(x[2] == HIDDEN for x in L)                                 # D2
    assert {(x[0], x[1]) for x in L} <= {(x[0], x[1]) for x in lines(f_block(recs))}               # D3
    assert tried == [any(norm(c) == norm(r[1]) for r in recs) for c in cands]
    for x in L:  # the oldest record of that action
        assert x[0] == next(r[0] for r in recs if r[1] == x[1])
for _ in range(20000):
    lp, lf, l0 = (log_normalize([rng.uniform(-12, 0) for _ in range(5)]) for _ in range(3))
    t = [rng.random() < .5 for _ in range(5)]
    assert close(new_policy('env_reward', lp, lf, lf, t, 2.0), lp)                                  # D4
    assert close(new_policy('env_reward', lp, lf, lp, t, 1.0), lf)                                  # D5
    r, prev = [a - b for a, b in zip(lf, l0)], -1e9
    for beta in (0, .5, 1, 2, 4):                                                                   # D6
        m = sum(math.exp(x) * y for x, y in zip(new_policy('env_reward', lp, lf, l0, t, beta), r))
        assert m >= prev - 1e-9
        prev = m
    assert new_policy('self_teacher', lp, lf, l0, t) == lf
    pen = new_policy('penalty', lp, lf, l0, t, c=.7)
    assert close([pen[i] - pen[0] for i in range(5)], [lf[i] - .7 * t[i] - lf[0] + .7 * t[0] for i in range(5)])

# Mode records in SkillAgent: three prompts that differ only in the record block; empty blocks are not scored again.
from agent_skill import SkillAgent  # noqa: E402


class Fake(SkillAgent):
    def __init__(self, rule, beta=1.0, c=0.0):
        self.mode, self.rule, self.beta, self.penalty_c, self.rescore, self.scoring = 'records', rule, beta, c, False, 'label'
        self.counters, self.prompts = dict(n_label_floor=0, n_score_calls=0), []

    def _label_logprobs(self, sys_prompt, prompt, n):
        self.prompts.append(prompt)
        r = random.Random(prompt)
        return log_normalize([r.uniform(-5, 0) for _ in range(n)])


C = ACTS[:5]
R = [('at start, holding nothing', C[1], 'You arrive at cabinet 2.'), ('at cabinet 2, holding nothing', 'look', 'x')]
for rule in ('self_teacher', 'env_reward', 'penalty'):
    g = Fake(rule, 2.0, 1.0)
    g.records = R
    scores, lp, log = g.records_terms('sys', 'CTX\n', C)
    base, pf, p0 = g.prompts
    cut = lambda p, b: p.replace(b, '')  # noqa: E731
    assert cut(pf, f_block(R)) == base == cut(p0, f0_block(R, C)[0]) and g.counters['n_score_calls'] == 3
    assert scores == new_policy(rule, lp, log['log_f'], log['log_f0'], log['tried'], 2.0, 1.0)
    g = Fake(rule); g.records = R[1:]                     # nothing tried among the candidates: f° empty
    _, lp, log = g.records_terms('sys', 'CTX\n', C)
    assert len(g.prompts) == 2 and log['log_f0'] == lp and not any(log['tried'])
    g = Fake(rule); g.records = []                        # no records: pi(a|s) for every rule
    scores, lp, log = g.records_terms('sys', 'CTX\n', C)
    assert len(g.prompts) == 1 and close(scores, lp)
# rule value (GUIDE_ERV.md): only tried candidates get beta * v - c; v is asked with the records, once per tried candidate
from env_reward import VALUE_TAIL, yes_no  # noqa: E402
assert close([yes_no([('Yes', -0.1), ('No', -2.1), ('x', -5)])], [2.0]) and close([yes_no([('No', -0.1), ('x', -4)])], [-4.9])
class FakeV(Fake):  # noqa: E301
    asked = ()
    def value_of(self, sys_prompt, prefix, action):  # noqa: E301
        self.asked += ((prefix, action),)
        return 1.5
g = FakeV('value', 1.0, 2.0); g.records = R
scores, lp, log = g.records_terms('sys', 'CTX\n', C)
assert g.asked == (('CTX\n' + f_block(R), C[1]),) and log['v'] == [None, 1.5, None, None, None]
assert close(scores, log_normalize([q + (1.5 - 2 if i == 1 else 0) for i, q in enumerate(log['log_f'])]))
for x, r in ((1.5, -0.5), (7.0, 0.0), (-3.0, -5.0)):  # value_cap: a good value only cancels the penalty
    g = FakeV('value_cap', 1.0, 2.0); g.records = R; g.value_of = lambda *_, x=x: x
    scores, lp, log = g.records_terms('sys', 'CTX\n', C)
    assert log['v'][1] == x and close(scores, log_normalize([q + (r if i == 1 else 0) for i, q in enumerate(log['log_f'])]))
g = FakeV('value', 1.0, 2.0); g.records = R[1:]
scores, lp, log = g.records_terms('sys', 'CTX\n', C)
assert not g.asked and close(scores, log_normalize(log['log_f']))
assert '{action}' in VALUE_TAIL
# record limit (GUIDE_ERSC.md): everything when it fits; else candidates, then this place, then the most recent, in order
from env_reward import select_records  # noqa: E402
many = [(f'place {i % 7}', f'act {i}', 'word ' * 20) for i in range(300)]
assert select_records(many, ['act 3'], 'place 2', None) == many == select_records(many, ['act 3'], 'place 2', 10 ** 6)
some = select_records(many, ['act 3', 'ACT 10'], 'place 2', 9000)
assert len(f_block(some)) <= 9000 and some == [r for r in many if r in some] and many[3] in some and many[10] in some
assert all(r in some for r in many if r[0] == 'place 2') and many[299] in some and many[0] not in some
print('env_reward checks passed')
