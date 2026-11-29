"""Arithmetic of specification_boosting.md (no LLM, no forward pass).

A refutation event is a step whose executed action got "(no change)" or an error. It stores the
candidates' base log-probs (renormalized over C(s)), the chosen index, and the centered log-ratio
r_j of every teacher that has been evaluated at that step: dict str(j) -> list over candidates.

  accumulate_w   spec 3.4: R += step * w_j * (r_j - R), step = 1 for the first teacher that speaks
                 about an action (|r_j| > eps), lam afterwards. w_j = 1 -> action-wise EMA,
                 w_j = 0 -> teacher j is absent (exactly, for the most recent teacher).
  event_loss     spec 3.5: l = p(a_hat) * exp(beta * (R[a_hat] - E_p R)), an upper bound on pi_k(a_hat).
  update_weights spec 3.6 / 5.4: coordinate-wise grid search over [0, 1] (step 0.05), at most `rounds`
                 passes; ties keep the current value. The loss is convex in each w_j (appendix D),
                 so the grid reaches the minimum of each coordinate up to the grid step.
  gamma          appendix E, for logging: how much the new teacher pushes the refuted actions below
                 what has been accumulated, normalized by the largest |g|.
Weights are kept per retrieval key: w[key][str(j)], default 1.
"""
import math

GRID = tuple(i / 20 for i in range(21))


def accumulate_w(r, w, n, lam=0.5, eps=0.1):
    """r: {str(j): [r_j(a)]}, w: {str(j): weight}. Teachers in trial order. Returns (R, cases)."""
    R = [0.0] * n
    spoken = [False] * n
    cases = [[0, 0, 0] for _ in range(n)]
    for j in sorted(r, key=int):
        rj, wj = r[j], w.get(j, 1.0)
        for a in range(n):
            if abs(rj[a]) <= eps:
                cases[a][0] += 1
                continue
            step = lam if spoken[a] else 1.0
            cases[a][2 if spoken[a] else 1] += 1
            R[a] += step * wj * (rj[a] - R[a])
            spoken[a] = True
    return R, cases


def _bracket(ev, R):
    p = [math.exp(x) for x in ev['log_p']]
    return R[ev['chosen']] - sum(pa * ra for pa, ra in zip(p, R))


def event_loss(ev, w, beta=1.0, lam=0.5, eps=0.1):
    R, _ = accumulate_w(ev['r'], w, len(ev['log_p']), lam, eps)
    return math.exp(ev['log_p'][ev['chosen']] + beta * _bracket(ev, R))


def event_prob(ev, w, beta=1.0, lam=0.5, eps=0.1):
    """The actual pi_k(a_hat | s) under the weights (for logging; <= event_loss by property 1)."""
    R, _ = accumulate_w(ev['r'], w, len(ev['log_p']), lam, eps)
    v = [lp + beta * x for lp, x in zip(ev['log_p'], R)]
    m = max(v)
    z = sum(math.exp(x - m) for x in v)
    return math.exp(v[ev['chosen']] - m) / z


def loss(events, w, beta=1.0, lam=0.5, eps=0.1):
    return sum(event_loss(e, w, beta, lam, eps) for e in events)


def update_weights(events, w, order, beta=1.0, lam=0.5, eps=0.1, rounds=5):
    """Coordinate-wise grid minimization of the loss of `events` over the weights in `order`.
    Returns a new dict; teachers not in `order` keep their weight."""
    w = dict(w)
    if not events:
        return w
    for _ in range(rounds):
        changed = False
        for j in order:
            cur = w.get(j, 1.0)
            best, best_l = cur, loss(events, w, beta, lam, eps)
            for g in GRID:
                if g == cur:
                    continue
                l_ = loss(events, {**w, j: g}, beta, lam, eps)
                if l_ < best_l - 1e-12:
                    best, best_l = g, l_
            if best != cur:
                w[j] = best
                changed = True
        if not changed:
            break
    return w


def gamma(events, w, j, beta=1.0, lam=0.5, eps=0.1):
    """Appendix E for teacher j (the most recent one): with w_j = 0 as the reference point."""
    w0 = {**w, j: 0.0}
    w1 = {**w, j: 1.0}
    ls, gs = [], []
    for e in events:
        n = len(e['log_p'])
        R0, _ = accumulate_w(e['r'], w0, n, lam, eps)
        R1, _ = accumulate_w(e['r'], w1, n, lam, eps)
        g = _bracket(e, R1) - _bracket(e, R0)  # dR/dw_j bracket (R is linear in w_j)
        ls.append(event_loss(e, w0, beta, lam, eps))
        gs.append(g)
    M = max((abs(g) for g in gs), default=0.0)
    if not ls or M == 0:
        return 0.0
    L0 = sum(ls)
    return -sum(l_ / L0 * g for l_, g in zip(ls, gs)) / M


def bracket_signs(ev, w, lam=0.5, eps=0.1):
    """Per teacher: did it push the refuted action above the base mean (its own r_j bracket)?"""
    p = [math.exp(x) for x in ev['log_p']]
    out = {}
    for j, rj in ev['r'].items():
        b = rj[ev['chosen']] - sum(pa * ra for pa, ra in zip(p, rj))
        out[j] = 1 if b > 1e-9 else -1 if b < -1e-9 else 0
    return out
