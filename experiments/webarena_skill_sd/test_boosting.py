"""Checks of boosting.py (no sites, no LLM): WebArena/.venv/bin/python experiments/webarena_skill_sd/test_boosting.py"""
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'webarena_baselines'), str(HERE)]

from agent_web import accumulate  # noqa: E402
from boosting import accumulate_w, event_loss, event_prob, gamma, loss, update_weights  # noqa: E402

rng = random.Random(0)


def rand_logp(n):
    x = [rng.gauss(0, 2) for _ in range(n)]
    m = max(x)
    z = m + math.log(sum(math.exp(v - m) for v in x))
    return [v - z for v in x]


def rand_r(n, k):
    return {str(j): [rng.choice([0.0, rng.gauss(0, 1.5)]) for _ in range(n)] for j in range(1, k + 1)}


# appendix H: the same r from n teachers counts once
R, _ = accumulate_w({str(j): [0.8, -0.5, 0.0] for j in (1, 2, 3, 4)}, {}, 3)
assert all(abs(a - b) < 1e-12 for a, b in zip(R, [0.8, -0.5, 0.0])), R

# w = 1 reproduces the action-wise EMA of agent_web.accumulate
for _ in range(500):
    n, k = rng.randint(2, 6), rng.randint(1, 4)
    r = rand_r(n, k)
    R1, c1 = accumulate_w(r, {}, n)
    R2, c2, _ = accumulate([(int(j), v) for j, v in sorted(r.items(), key=lambda kv: int(kv[0]))], 'action_ema', 0.5, 0.1, n)
    assert all(abs(a - b) < 1e-12 for a, b in zip(R1, R2)) and c1 == c2

# w = 0 for the most recent teacher == that teacher absent
for _ in range(500):
    n, k = rng.randint(2, 6), rng.randint(2, 4)
    r = rand_r(n, k)
    R0, _ = accumulate_w(r, {str(k): 0.0}, n)
    Rabs, _ = accumulate_w({j: v for j, v in r.items() if j != str(k)}, {}, n)
    assert all(abs(a - b) < 1e-12 for a, b in zip(R0, Rabs))

# property 1 (pi_k(a_hat) <= l) and theorem 1 (the update never increases the loss)
worse = 0
for _ in range(1000):
    n, k = rng.randint(2, 6), rng.randint(1, 4)
    events = []
    for _e in range(rng.randint(1, 4)):
        events.append(dict(log_p=rand_logp(n), r=rand_r(n, k), chosen=rng.randrange(n)))
    w = {str(j): rng.choice([1.0, 0.5, 0.0]) for j in range(1, k + 1)}
    for e in events:
        assert event_prob(e, w) <= event_loss(e, w) + 1e-12
    before = loss(events, w)
    w2 = update_weights(events, w, [str(j) for j in range(k, 0, -1)])
    assert all(0.0 <= v <= 1.0 for v in w2.values())
    worse += loss(events, w2) > before + 1e-12
    # theorem 1 against the previous policy: w_k = 0 then minimizing over w_k first
    wk0 = {**w, str(k): 0.0}
    w3 = update_weights(events, wk0, [str(k)] + [str(j) for j in range(k - 1, 0, -1)])
    assert loss(events, w3) <= loss(events, wk0) + 1e-12
    g = gamma(events, w, str(k))
    assert -1 - 1e-9 <= g <= 1 + 1e-9
assert worse == 0, worse

# a teacher that pushed the refuted action gets its weight lowered; one that pushed it down keeps 1
ev = dict(log_p=[math.log(0.6), math.log(0.3), math.log(0.1)], chosen=0, r={'1': [1.5, -0.75, -0.75]})
assert update_weights([ev], {}, ['1'])['1'] == 0.0
ev2 = dict(ev, r={'1': [-1.5, 0.75, 0.75]})
assert update_weights([ev2], {}, ['1']).get('1', 1.0) == 1.0
print('boosting checks passed')
