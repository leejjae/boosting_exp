#!/usr/bin/env python3
"""Does a stream follow the formula and nothing else?  (coord/BOARD.md section 2: the formula + silence only)

    check_formula.py <runs root> <tag> <game> [<tag> <game> ...]

<runs root> is the --out of the stream (it holds jericho/<tag>/<game>/results/).  For every saved step it checks
  A  no trace of a rule outside the formula: no frontier override ('front'), no cap ('r_raw'), no JR_LOCAL ('own')
  B  silence only: each r_j[a] is either the raw log ratio r_full_j[a] or exactly 0.  A stream of jr_rel.py JR_CENT=1 (silence
     as odds, f_build.silence_odds): each r_j[a] is 0 or r_full_j[a] - c_j, and the saved c_j (r_shift) is the log ratio of the
     total mass of the candidates with r_j = 0, recomputed here from log p and r_full
  C  the saved R is the episode's aggregation rule applied to the saved r_j (action_mean: mean over |r| > eps;
     sum: sum over |r| > eps; ema: R <- (1 - lam) R + lam r_j over the self-teachers called, oldest first;
     action_wmean: |r|-weighted mean; score_w: the mean over the self-teachers called, silent = 0, every weight 1),
     scores = log p + beta R, and the executed action is argmax scores
  D  nothing of the game's score: the word "score" in no reply, no fact
and prints how often the memory spoke and changed the choice.  Exit code 1 if any of A-D fails.

The line of a stream also says how many of the log ratios the silence rule set to 0 (jr_rel.py JR_NOSIL=1: none).
A stream run with jr_rel.py JR_FPTS=1 is another setting: its f writes "(score +N)" on the record lines (f_build.POINTS).
Its episodes carry counters['n_fpts_marks'], and the line of the stream then says so.  A stream of jr_rel.py JR_FRESET=1 (one more
sentence in the legend of every block) carries counters['f_reset'] in every episode, and its line says so too.  A-D are checked as for any stream
(D: the replies pi_1 reads and the weights hold nothing of the score).  A stream of jr_rel.py JR_CENT=1 carries counters['f_cent'] and its line
says so; check B is then the one for that rule.
A stream of jr_rel.py JR_BUNDLE=w (one self-teacher per w consecutive attempts) carries counters['f_bundle'] = w; its r_j are saved
under the number of the bundle's first attempt and A-D are checked on them as on any r_j; the line says so.
A stream of jr_rel.py JR_KAPPA=k (the count-aware mean) carries counters['f_kappa'] = k in every episode that called a self-teacher;
check C then recomputes R as the sum of r_j divided by (the number of self-teachers called + k), and the line says so.
A stream of jr_rel.py JR_MIX=1 (the self-teachers' probabilities averaged before the log ratio) carries counters['f_mix'] in every
episode that called a self-teacher; check C then recomputes R as log mean_j exp(r_j) over the self-teachers called, and the line says so.
A stream of jr_rel.py JR_FNULL=1 (r_j = log q_j - log q_0, q_0 reads f with no record line) carries counters['f_null'] in every episode that
called a self-teacher; check B then also asks that r_j = r_p - r_ref with one r_ref per step, and the line says so.
A stream of jr_rel.py JR_ORDER=M (specification_order_average.md: M self-teachers, each reads every earlier attempt in its own
order) carries counters['f_order'] = M; its r_m are saved under the self-teacher's number 1..M and A-D are checked on them as on
any r_j.  Also checked (counted under C): a step with r_m has `orders` for exactly those m, at most M of them, and where no
attempt was left out by the budget (every order holds order_had attempts) the orders are all different.
"""
import glob
import json
import math
import sys

TID = {'library': 3, 'zork1': 7, 'detective': 2, 'zork3': 8}


def argmax(v):
    return max(range(len(v)), key=lambda i: v[i])


def lse(v):
    m = max(v)
    return m + math.log(sum(math.exp(x - m) for x in v))


def aggregate(rule, rs, eps, n, lam=0.5):
    """rs: the r_j lists of the self-teachers that were called, oldest first"""
    if rule == 'ema':
        out = [0.0] * n
        for r in rs:
            out = [(1 - lam) * x + lam * y for x, y in zip(out, r)]
        return out
    if rule == 'action_wmean':      # |r|-weighted mean over the self-teachers that speak about the candidate (no eps)
        den = [sum(abs(r[a]) for r in rs) for a in range(n)]
        return [sum(abs(r[a]) * r[a] for r in rs) / den[a] if den[a] else 0.0 for a in range(n)]
    out = []
    for a in range(n):
        v = [r[a] for r in rs if abs(r[a]) > eps]
        if rule == 'action_mean':
            out.append(sum(v) / len(v) if v else 0.0)
        elif rule == 'sum':
            out.append(sum(v))
        else:
            raise SystemExit(f'aggregation rule {rule} is not handled here')
    return out


def check(root, tag, game):
    files = sorted(glob.glob(f'{root}/jericho/{tag}/{game}/results/task_{TID[game]:04d}_run_*.json'))
    c = dict(episodes=len(files), steps=0, spoke=0, changed=0, proposal=0, A=0, B=0, C=0, D=0, calls=0, ratios=0, silenced=0, null_steps=0)
    pts = None      # JR_FPTS: the marks "(score +N)" in the blocks that were scored
    reset = 0       # JR_FRESET: episodes whose blocks said that an attempt starts again from the beginning
    cent = 0        # JR_CENT: episodes scored with the silence rule as odds
    order = 0       # JR_ORDER: the number of self-teachers, each reading every earlier attempt in its own order (0: not such a stream)
    bundle = 0      # JR_BUNDLE: the number of consecutive attempts one self-teacher reads (0: one attempt, the attempt's own block)
    kappa = 0.0     # JR_KAPPA: the count-aware mean, R = sum_j r_j / (number of self-teachers called + kappa) (0: the plain mean)
    null = 0        # JR_FNULL: episodes whose r_j is log q_j - log q_0 (q_0 reads f with no record line)
    mix = 0         # JR_MIX: episodes whose R is the log of the mean of exp(r_j) (the self-teachers' probabilities averaged)
    bad = []
    rule = beta = eps = None
    for f in files:
        d = json.load(open(f))
        rule, beta, eps = d['accum'], d['beta'], d['eps']
        if 'n_fpts_marks' in (d.get('counters') or {}):
            pts = (pts or 0) + d['counters']['n_fpts_marks']
        reset += bool((d.get('counters') or {}).get('f_reset'))
        is_cent = bool((d.get('counters') or {}).get('f_cent'))
        bundle = max(bundle, int((d.get('counters') or {}).get('f_bundle') or 0))
        k_file = float((d.get('counters') or {}).get('f_kappa') or 0)
        kappa = max(kappa, k_file)
        is_mix = bool((d.get('counters') or {}).get('f_mix'))
        mix += is_mix
        is_null = bool((d.get('counters') or {}).get('f_null'))
        null += is_null
        cent += is_cent
        is_order = int((d.get('counters') or {}).get('f_order') or 0)
        order = max(order, is_order)
        for x in d.get('skills') or []:
            if 'score' in (x.get('text') or '').lower():
                c['D'] += 1
                bad.append(('D fact', f[-11:], x.get('text', '')[:80]))
        for i, s in enumerate(d['steps']):
            c['steps'] += 1
            for k in ('observation', 'next_observation'):
                if 'your score has' in (s.get(k) or '').lower():
                    c['D'] += 1
                    bad.append(('D reply', f[-11:], i))
            if s.get('front') or s.get('r_raw') or s.get('own'):
                c['A'] += 1
                bad.append(('A', f[-11:], i, [k for k in ('front', 'r_raw', 'own') if s.get(k)]))
            lp, n = s['log_p'], len(s['log_p'])
            r = {j: v for j, v in (s.get('r') or {}).items() if v is not None}
            full = s.get('r_full') or {}
            c['calls'] += len(r)
            if is_order or s.get('orders'):
                o = s.get('orders') or {}
                full_len = s.get('order_had')
                whole = [tuple(v) for v in o.values() if len(v) == full_len]
                if (not is_order or set(o) != set(r) or len(o) > is_order or any(len(v) > (full_len or 0) or not v for v in o.values())
                        or (len(whole) == len(o) and len(set(whole)) != len(whole))):
                    c['C'] += 1
                    bad.append(('C orders', f[-11:], i, o, sorted(r), full_len))
            if is_null or (s.get('r_ref') and null):    # JR_FNULL: r_j = (log q_j - log p) - (log q_0 - log p), one q_0 per step
                rp, rr = s.get('r_p') or {}, s.get('r_ref') or {}
                if (not is_null or set(rp) != set(r) or set(rr) != set(r) or len({tuple(v) for v in rr.values()}) > 1
                        or any(j not in full or any(abs(x - (y - z)) > 1e-9 for x, y, z in zip(full[j], rp[j], rr[j])) for j in r)):
                    c['B'] += 1
                    bad.append(('B null', f[-11:], i, sorted(rp), sorted(rr), sorted(r)))
                c['null_steps'] += bool(r)
            shift = s.get('r_shift') or {}
            if bool(shift) != (is_cent and bool(r)) or (shift and set(shift) != set(r)):
                c['B'] += 1
                bad.append(('B r_shift', f[-11:], i, sorted(shift), sorted(r)))
            for j, v in r.items():
                if j in full and j in shift:    # JR_CENT: 0, or the log ratio against the candidates the block does not name
                    U = [a for a, x in enumerate(v) if x == 0.0]
                    c0 = (lse([lp[a] + full[j][a] for a in U]) - lse([lp[a] for a in U])) if U else 0.0
                    if abs(c0 - shift[j]) > 1e-6 or any(x != 0.0 and abs(x - (y - shift[j])) > 1e-9 and not (x == 1e-12 and abs(y - shift[j]) < 1e-9)
                                                        for x, y in zip(v, full[j])):
                        c['B'] += 1
                        bad.append(('B odds', f[-11:], i, j, round(c0, 4), round(shift[j], 4)))
                elif j in full and any(x != 0.0 and abs(x - y) > 1e-9 for x, y in zip(v, full[j])):
                    c['B'] += 1
                    bad.append(('B', f[-11:], i, j))
                if j in full:       # how much the silence rule set to 0 (a stream of jr_rel.py JR_NOSIL=1: nothing)
                    c['ratios'] += len(v)
                    c['silenced'] += sum(x == 0.0 and y != 0.0 for x, y in zip(v, full[j]))
            if rule == 'score_w':       # weighted mean over the self-teachers that were called; here every weight must be 1
                w = d.get('teacher_weights') or {}
                if any(w.get(j) != 1.0 for j in r):
                    c['D'] += 1
                    bad.append(('D weight', f[-11:], i, {j: w.get(j) for j in r}))
                den = sum(w.get(j, 0.0) for j in r)
                R = [sum(w.get(j, 0.0) * r[j][a] for j in r) / (den + k_file) if den else 0.0 for a in range(n)]
                if is_mix and r:    # log mean_j exp(r_j[a]) over the self-teachers called
                    R = [lse([r[j][a] for j in r]) - math.log(len(r)) for a in range(n)]
            else:
                R = aggregate(rule, [r[j] for j in sorted(r, key=int)], eps, n, d.get('lam', 0.5))
            sc = [p + beta * x for p, x in zip(lp, R)]
            saved_R = s.get('R') or [0.0] * n
            ok = (all(abs(x - y) < 1e-6 for x, y in zip(R, saved_R)) and all(abs(x - y) < 1e-6 for x, y in zip(sc, s['scores']))
                  and s['chosen'] == argmax(sc))
            if not ok:
                c['C'] += 1
                bad.append(('C', f[-11:], i, s['chosen'], argmax(sc), [round(x, 2) for x in R], [round(x, 2) for x in saved_R]))
            c['spoke'] += any(x != 0.0 for x in R)
            c['changed'] += s['chosen'] != argmax(lp)
            c['proposal'] += s['candidates'][s['chosen']] in (s.get('injected') or [])
    st = max(c['steps'], 1)
    print(f"{tag} {game}: {c['episodes']} episodes, {c['steps']} steps, rule {rule} beta {beta} eps {eps} | "
          f"self-teacher calls {c['calls']} (log ratios set to 0 by the silence rule: {100 * c['silenced'] / max(c['ratios'], 1):.0f}%) | memory spoke at {100 * c['spoke'] / st:.0f}% of steps, changed the choice at "
          f"{100 * c['changed'] / st:.0f}%, a self-teacher proposal executed at {100 * c['proposal'] / st:.0f}% | "
          f"violations A {c['A']} B {c['B']} C {c['C']} D {c['D']}"
          + ('' if pts is None else f" | SETTING: f writes where the game's score changed (JR_FPTS; {pts} marks in the blocks scored)")
          + (f" | SETTING: the legend of f says that an attempt starts again (JR_FRESET; {reset} of {c['episodes']} episodes)" if reset else '')
          + (f" | SETTING: silence as odds, r_j = log q_j - log p - c_j on what block j names (JR_CENT; {cent} of {c['episodes']} episodes)" if cent else '')
          + (f" | SETTING: one self-teacher per {bundle} consecutive attempts, their blocks one after another (JR_BUNDLE)" if bundle else '')
          + (f" | SETTING: JR_KAPPA={kappa:g}: R = the sum of r_j divided by (the number of self-teachers called + {kappa:g})" if kappa else '')
          + (f" | SETTING: JR_MIX: R = log of the mean of exp(r_j) over the self-teachers called ({mix} of {c['episodes']} episodes)" if mix else '')
          + (f" | SETTING: JR_ORDER={order}: every self-teacher reads every earlier attempt, each in its own order of the attempts" if order else '')
          + (f" | SETTING: JR_FNULL: r_j = log q_j - log q_0, q_0 reads f with no record line ({null} of {c['episodes']} episodes, {c['null_steps']} steps)" if null else ''))
    for b in bad[:6]:
        print('   ', b)
    return not (c['A'] or c['B'] or c['C'] or c['D'])


if __name__ == '__main__':
    a = sys.argv[2:]
    if not a or len(a) % 2:
        sys.exit(__doc__)
    good = all([check(sys.argv[1], a[i], a[i + 1]) for i in range(0, len(a), 2)])
    print('FORMULA OK' if good else 'FORMULA VIOLATED')
    sys.exit(0 if good else 1)
