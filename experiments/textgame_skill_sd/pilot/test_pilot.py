"""Offline check of the blocks written by rule (pilot/f_build.py): made-up attempts on a small map, no game, no LLM.

  .venv_tg/bin/python experiments/textgame_skill_sd/pilot/test_pilot.py

What is checked, for every block kind and at every place of every made-up attempt:
  1  check(): specification_inject_logratio.md appendix D, 4-6 (one list per (place, action), done / not done, places).
  2  `named` (what a self-teacher may speak about) = the actions written for the current place + the first move of the way
     to every other place on the block.  Nothing else: a candidate the block does not write gets r = 0.
  3  rec / recfront: the step after which the environment ended any attempt is on no block.
  4  recs8 / recs4: no record of the last 8 / 4 steps of an attempt the environment ended is written, nothing is said about
     an end, an attempt that was not ended writes what rec writes, and the attempts that name an action at a place are
     exactly those that did it there and went on.
  4b recallg / recs4f: the three lists (and the ends) of recall / recs4; the list of what was not done holds only what the
     environment listed during the block's attempt(s) and no earlier attempt did there, written or not; the one block
     of all attempts has the list of recall / recfront.
  5  the kinds with the end write the distance only on the records f_build.end_dist() gives one.
  6  text_many(): each attempt's part is the body its own self-teacher reads, oldest first, the latest attempts within the
     budget, the latest one always.
  7  every line of a block is one of: a list heading, "where | action | the environment's reply" of a record on that list
     (with the distance to an end where the kind writes it), a line of listed actions, the environment's last reply.
     The fixed frame holds no word that rates an action.
  9  POINTS (jr_rel.py JR_FPTS=1): the block is the block without it, plus one sentence of the legend and "(score +N)" on
     exactly the lines whose (place, action) changed the made-up score in that attempt, with that attempt's sum; a block
     without such a line differs by the legend only; text_many() keeps its frame.
  10 aligned() (gate probe g10): the candidates come back in order, each with its own text first; under a candidate stand
     exactly the block's lines about that action at the current place - one per record (reply, end mark and score mark as
     in text()), "NOT ACCEPTED" on the refused ones, one line for an action on the list of what was not done - and nothing
     under a candidate the block does not write for this place.
  11 RESET (jr_rel.py JR_FRESET=1, gate probe g11): the block is the block without it plus the one sentence of the legend,
     once; text_many() too.
  12 silence_odds() (jr_rel.py JR_CENT=1): 0.0 exactly on the candidates the block does not name and nowhere else; on a named
     one the log ratio minus the log ratio of the total mass of the unnamed ones (brute force); the same for scores that are
     not normalised; a self-teacher that only moves mass among the named candidates keeps its plain log ratios; a
     self-teacher that only lowers one named candidate says nothing about any other candidate; a block that names every
     candidate keeps its plain log ratios.
 13  a bundle of jr_rel.py JR_BUNDLE (w consecutive attempts through text_many()): the attempts it writes are its latest ones with
     a block, in order; all of them when the budget allows.
 14  recpg: every record of the attempt at the current place is on the block (also the step after which the game ended it),
     the lists are those of rec when no step is taken as an ending step, and nothing is said about an end.
 15  recp: the block of recpg without the list of what the environment listed as possible (same three lists, no such list,
     no such line), and every action it names is one that was recorded or the first move of a known way.
"""
import math
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parents[1], HERE.parents[1] / 'alfworld_skill_sd'):
    sys.path.insert(0, str(p))
import f_build as fb                    # noqa: E402
from evidence import norm               # noqa: E402

PLACES = ['Hall', 'Cellar', 'Attic', 'Yard', 'Shed']
MOVES = {('Hall', 'down'): 'Cellar', ('Cellar', 'up'): 'Hall', ('Hall', 'up'): 'Attic', ('Attic', 'down'): 'Hall',
         ('Hall', 'east'): 'Yard', ('Yard', 'west'): 'Hall', ('Yard', 'north'): 'Shed', ('Shed', 'south'): 'Yard'}
IN_PLACE = ['open box', 'take lamp', 'turn on lamp', 'push rug', 'read note', 'drop lamp', 'wave lamp']
REFUSED = "You can't do that."      # record_teacher.refuses() reads this as a refusal
PTS = re.compile(r' \(score [+-]\d+\)')
BANNED = re.compile(r'\b(good|bad|better|worse|best|worst|should|must not|avoid|mistake|correct|wrong|danger\w*|safe\w*|'
                    r'recommend\w*|useful|useless|helpful|harmful)\b', re.I)


def attempt(rng, n):
    """A made-up attempt of n steps: saved steps in the form of a result file."""
    steps, place = [], 'Hall'
    for i in range(n):
        exits = [a for (p, a) in MOVES if p == place]
        valid = exits + rng.sample(IN_PLACE, 4)
        a = rng.choice(valid + ['dance'])
        if (place, a) in MOVES:
            nxt, reply, change = MOVES[(place, a)], f'You are in the {MOVES[(place, a)]}.', False
        elif a == 'dance' or rng.random() < 0.25:
            nxt, reply, change = place, REFUSED, False
        else:
            nxt, reply, change = place, f'Done: {a} ({i}).', rng.random() < 0.6
        steps.append(dict(state_key=place, action=a, next_observation=reply, world_change=change, valid=valid,
                          reward=5 if reply != REFUSED and (i * 7 + len(a)) % 6 == 0 else 0))     # made-up points (no draw from rng)
        place = nxt
    return steps


def routes_from(here):
    """{place: [moves]} from `here` over the made-up map (breadth first), and the first-move wordings of a way."""
    ways, todo = {here: []}, [here]
    while todo:
        p = todo.pop(0)
        for (q, a), to in MOVES.items():
            if q == p and to not in ways:
                ways[to] = ways[p] + [a]
                todo.append(to)
    ways.pop(here)
    return ways


def lines_of(v):
    return [(w, r) for rs in v['lists'] for w, r in rs] + list(v.get('endl', ()))


def odds_cases(rng, cases=400):                                                                                        # 12
    logs = lambda w: [math.log(x / sum(w)) for x in w]  # noqa: E731
    for _ in range(cases):
        n = rng.randint(2, 9)
        p, q = [rng.random() + 1e-3 for _ in range(n)], [rng.random() + 1e-3 for _ in range(n)]
        speak = [rng.random() < 0.5 for _ in range(n)]
        lp, lq = logs(p), logs(q)
        r, c = fb.silence_odds(lq, lp, speak)
        U = [a for a in range(n) if not speak[a]]
        c0 = math.log(sum(q[a] for a in U) / sum(q)) - math.log(sum(p[a] for a in U) / sum(p)) if U else 0.0
        assert abs(c - c0) < 1e-9 and all((x == 0.0) == (not sp) for x, sp in zip(r, speak))
        assert all(abs(r[a] - (lq[a] - lp[a] - c0)) < 1e-9 for a in range(n) if speak[a])
        k1, k2 = rng.uniform(-5, 5), rng.uniform(-5, 5)                 # scores that are not normalised: the same odds
        r2, _ = fb.silence_odds([x + k1 for x in lq], [x + k2 for x in lp], speak)
        assert all(abs(x - y) < 1e-9 for x, y in zip(r, r2)) or not U   # (with no unnamed candidate there is no level: plain log ratios)
        N = [a for a in range(n) if speak[a]]
        if len(N) >= 2 and U:                                           # mass moved among the named candidates only
            w = [rng.random() + 1e-3 for _ in N]
            tot = sum(p[a] for a in N)
            q3 = list(p)
            for a, x in zip(N, w):
                q3[a] = tot * x / sum(w)
            r3, c3 = fb.silence_odds(logs(q3), lp, speak)
            assert abs(c3) < 1e-9 and all(abs(r3[a] - (math.log(q3[a]) - math.log(p[a]))) < 1e-9 for a in N)
        if N and U:                                                     # only one named candidate is lowered: silent about every other
            a0 = rng.choice(N)
            q4 = list(p)
            q4[a0] *= rng.uniform(0.01, 0.9)
            r4, c4 = fb.silence_odds(logs(q4), lp, speak)
            assert c4 > 0 and r4[a0] < 0 and all(abs(r4[a]) < 1e-9 for a in range(n) if a != a0)
            assert all(r4[a] != 0.0 for a in N)
        r5, c5 = fb.silence_odds(lq, lp, [True] * n)                    # every candidate named
        assert c5 == 0.0 and all(abs(x - (a - b)) < 1e-12 for x, a, b in zip(r5, lq, lp))
    return cases


def main(seed=0, cases=120):
    rng = random.Random(seed)
    n_views = n_marks = n_left_out = n_many = n_front = n_ref = n_pts = n_al = n_reset = n_bundle = n_plain = n_recp = 0
    for case in range(cases):
        k = rng.randint(1, 7)
        eps = {j: (attempt(rng, rng.randint(3, 30)), rng.random() < 0.6) for j in range(1, k + 1)}
        for st, en in eps.values():              # an attempt the environment ended loses points at its last step
            if en:
                st[-1]['reward'] = -10
        recs = {j: fb.records_of(st, en, trial=j) for j, (st, en) in eps.items()}
        for j, (st, en) in eps.items():          # records_of
            r = recs[j]
            assert all(x['pts'] == sum(s_['reward'] for s_, y in zip(st, r) if (y['place'], y['key']) == (x['place'], x['key'])) for x in r)
            assert [x['i'] for x in r] == list(range(len(st)))
            assert all(('to_end' in x) == en for x in r), 'to_end is set exactly on an attempt the environment ended'
            assert all(x['to_end'] == len(st) - 1 - x['i'] for x in r if en)
            assert [x['end'] for x in r] == [en and i == len(st) - 1 for i in range(len(st))]
            assert all('ends_in' not in x for x in r) or en
        ended = fb.ended_pairs(recs)
        assert ended == {(r[-1]['place'], r[-1]['key']) for j, r in recs.items() if eps[j][1]}
        cur = attempt(rng, rng.randint(0, 12))                               # the current attempt so far
        here = cur[-1]['state_key'] if cur and rng.random() < 0.7 else rng.choice(PLACES)
        done = {(s['state_key'], norm(s['action'])) for s in cur}
        visited = {s['state_key'] for s in cur} | {here}
        routes = routes_from(here)
        first = lambda place: {norm(routes[place][0])} if routes.get(place) else set()  # noqa: E731
        valid_now = rng.sample(IN_PLACE, 4) + [a for (p, a) in MOVES if p == here]
        merged = [r for j in sorted(recs) for r in recs[j]]
        by_any = {(r['place'], r['key']) for r in merged}
        for kind in fb.KINDS:
            went_on = fb.SURVIVED.get(kind)
            views = [(j, fb.view(recs[j], kind, here, done, visited, routes, 8, first, ended=ended, valid_now=valid_now, done_any=by_any))
                     for j in sorted(recs)]
            views.append((None, fb.view(merged, kind, here, done, visited, routes, 8, first, ended=ended, valid_now=valid_now, done_any=by_any)))
            for j, v in views:
                n_views += 1
                fb.check(v, done, here)                                                                              # 1
                want = {r['key'] for _, r in lines_of(v) if r['place'] == here}
                want |= {a for w, acts in v['untried'] if w == 'here' for a in acts}
                far = {r['place'] for _, r in lines_of(v) if r['place'] != here}
                far |= {p for p in PLACES if any(w.startswith(f'[{p}: ') for w, _ in v['untried'])}
                for p in far:
                    want |= first(p)
                assert v['named'] == want, (kind, j, v['named'] ^ want)                                               # 2
                assert all(p not in visited and len(routes[p]) <= 8 for p in far), 'a place of this attempt on the block'
                if kind in ('rec', 'recfront'):
                    assert not any((r['place'], r['key']) in ended for _, r in lines_of(v)), 'an ending step is written'  # 3
                t = fb.text(v, here, j)
                assert bool(t) == bool(lines_of(v) or v['untried'])
                fb.POINTS = True                                                                                      # 9
                tp = fb.text(v, here, j)
                fb.POINTS = False
                assert bool(tp) == bool(t)
                if t:
                    assert tp.count(fb.LEGEND_PTS) == 1 and PTS.sub('', tp.replace(fb.LEGEND_PTS, '', 1)) == t, 'POINTS changed more than the marks'
                    want_pts = sorted(f" (score {r['pts']:+g})" for _, r in lines_of(v) if r['pts'])
                    assert sorted(PTS.findall(tp)) == want_pts, (kind, j)
                    n_pts += len(want_pts)
                fb.RESET = True                                                                                       # 11
                tr = fb.text(v, here, j)
                fb.RESET = False
                assert bool(tr) == bool(t) and (not t or (tr.count(fb.LEGEND_RESET) == 1 and tr.replace(fb.LEGEND_RESET, '', 1) == t)), 'RESET changed more than its sentence'
                n_reset += bool(t)
                cands = sorted({r['action'] for _, r in lines_of(v)} | {a for _, acts in v['untried'] for a in acts})[:6] + ['wave flag', 'north by northwest']   # 10
                for pts_on in (False, True):
                    fb.POINTS = pts_on
                    al, full_t = fb.aligned(v, here, cands, j), fb.text(v, here, j)
                    fb.POINTS = False
                    assert len(al) == len(cands) and all(x.split('\n')[0] == c for x, c in zip(al, cands))
                    for x, c in zip(al, cands):
                        under = x.split('\n')[1:]
                        rows = [(w, r) for w, r in lines_of(v) if w == 'here' and r['key'] == norm(c)]
                        listed = any(w == 'here' and norm(c) in acts for w, acts in v['untried'])
                        assert len(under) == len(rows) + listed, (kind, j, c, under)
                        for (w, r), u in zip(rows, under):
                            assert u.startswith(f"   in attempt {r['trial']} here") and (', NOT ACCEPTED: ' in u) == (not r['accepted'])
                            line = next(ln for ln in full_t.split('\n') if ln.startswith(f"- here | {r['action']} | "))
                            assert u.split(': ', 1)[1] == line.split(' | ', 2)[2], 'the words under a candidate differ from its line in the block'
                        assert not BANNED.search(' '.join(under)), under
                        n_al += len(under)
                    assert not (rows_far := [x for x in al if '[' in x.split('\n', 1)[-1] and ' from here]' in x]), rows_far
                assert fb.aligned_head(v, here, j).endswith(fb.TAIL) and not BANNED.search(fb.aligned_head(v, here, j))
                marks = len(re.findall(r'the environment ended attempt \d+', t))
                if kind in fb.WITH_END:
                    assert marks == sum(fb.end_dist(r, kind) is not None for _, r in lines_of(v)), (kind, marks)      # 5
                    n_marks += marks
                else:
                    assert marks == 0 and 'ended' not in t and 'before it ended' not in t, kind
                    assert not v['ends']
                if went_on:                                                                                           # 4
                    assert all(r.get('to_end', went_on) >= went_on for _, r in lines_of(v)), 'a record of the last steps'
                    front = kind in fb.WITH_FRONT
                    if not front:
                        assert not v['untried'] and 'LISTED BY THE ENVIRONMENT' not in t
                    if j is not None and not eps[j][1]:
                        ref = fb.view(recs[j], 'rec', here, done, visited, routes, 8, first, ended=())
                        assert v['lists'] == ref['lists'], 'an attempt that was not ended must write what rec writes'
                        assert front or fb.text(ref, here, j) == t, 'an attempt that was not ended must read as rec'
                    if j is not None:
                        did_here = {r['key'] for r in recs[j] if r['place'] == here and r.get('to_end', went_on) >= went_on}
                        assert {r['key'] for _, r in lines_of(v) if r['place'] == here} == did_here
                        n_left_out += sum(r['place'] == here and r.get('to_end', went_on) < went_on for r in recs[j])
                if kind == 'recp':                                                                                    # 15
                    src = merged if j is None else recs[j]
                    g = fb.view(src, 'recpg', here, done, visited, routes, 8, first, ended=ended, valid_now=valid_now, done_any=by_any)
                    assert v['lists'] == g['lists'] and not v['untried'] and not v['ends'] and not v['endl']
                    assert 'LISTED BY THE ENVIRONMENT' not in t and 'the environment ended' not in t and 'before it ended' not in t
                    assert v['named'] <= g['named']
                    cut_ = fb.text(g, here, j)
                    if g['untried']:
                        cut_ = cut_[:cut_.index('LISTED BY THE ENVIRONMENT')].rstrip('\n') + ('\n' + fb.TAIL if any(g['lists']) else '')
                        cut_ = cut_ if any(g['lists']) else ''
                    assert t == cut_, 'recp must read as recpg without its last list'
                    n_recp += 1
                if kind in fb.FRONT_ANY:                                                                              # 4b
                    src = merged if j is None else recs[j]
                    twin = {'recallg': 'recall', 'recs4f': 'recs4', 'recpg': 'rec'}[kind]
                    a = fb.view(src, twin, here, done, visited, routes, 8, first, ended=() if kind in fb.PLAIN else ended, valid_now=valid_now)
                    if kind in fb.PLAIN:                                                                              # 14
                        if j is not None:
                            assert {r['key'] for _, r in lines_of(v) if r['place'] == here} == {r['key'] for r in recs[j] if r['place'] == here}, 'a record of the attempt is left out'
                        assert not v['ends'] and not v['endl'] and 'the environment ended' not in t and 'before it ended' not in t
                        n_plain += 1
                    assert v['lists'] == a['lists'] and v['ends'] == a['ends'] and v['endl'] == a['endl'], kind
                    for w, acts in v['untried']:
                        place = here if w == 'here' else next(p for p in PLACES if w.startswith(f'[{p}: '))
                        listed = {x for r in src if r['place'] == place and r['valid'] is not None for x in r['valid']}
                        assert set(acts) <= listed and not any((place, x) in by_any or (place, x) in done for x in acts), 'done, and offered as not done'
                    if j is None:
                        b = fb.view(merged, 'recall' if kind == 'recallg' else 'recfront', here, done, visited, routes, 8, first, ended=ended, valid_now=valid_now)
                        assert v['untried'] == b['untried'], 'the one block: the list of recall / recfront'
                        if kind == 'recallg':
                            assert t == fb.text(b, here, None), 'the one block of recallg must read as recall'
                    else:
                        assert 'AND NOT DONE THERE in attempt' not in t
                        n_front += bool(v['untried'])
                body = t[t.index(fb.LEGEND) + len(fb.LEGEND):len(t) - len(fb.TAIL)].split('\n') if t else []        # 7
                allowed = set(fb.HEADS) | {h.format(j=j) for h in fb.HEAD_END} | {''}
                allowed.add(f"LISTED BY THE ENVIRONMENT AS POSSIBLE THERE, AND NOT DONE THERE {(fb.HEAD_ONE if j is not None and kind not in fb.FRONT_ANY else fb.HEAD_ALL)[1].format(j=j)}:")
                allowed |= {f"- {w} | {'; '.join(acts)}" for w, acts in v['untried']}
                for w, r in lines_of(v):        # a line = where | action | the environment's reply, and the distance to an end
                    base = f"- {w} | {r['action']} | {fb.cut(r['reply'], fb.REPLY_CHARS) or '(no reply)'}"
                    n = fb.end_dist(r, kind) if kind in fb.WITH_END else None
                    allowed.add(base if n is None else base + (f" (after this the environment ended attempt {r['trial']})" if n == 0
                                else f" (the environment ended attempt {r['trial']} {n} step{'s' if n > 1 else ''} after this)"))
                allowed |= {f'The last thing the environment returned in attempt {r["trial"]}, before it ended that attempt: '
                            f'"{fb.cut(r["end_reply"], fb.LAST_CHARS)}"' for r in v['ends']}
                assert all(ln in allowed for ln in body), [ln for ln in body if ln not in allowed][:2]
            assert not BANNED.search(' '.join(fb.HEADS + fb.HEAD_END + (fb.HEAD_ONE[0], fb.HEAD_ALL[0], fb.LEGEND, fb.LEGEND_PTS, fb.TAIL, fb.HEAD_MANY)))
            twin = next((k_ for k_, b_ in fb.REF.items() if b_ == kind), None)                                         # 8
            if twin:    # the reference block f°: the same records, nothing of what the environment returned
                for j, v in views:
                    src = merged if j is None else recs[j]
                    v0 = fb.view(src, twin, here, done, visited, routes, 8, first, ended=ended, valid_now=valid_now, done_any=by_any)
                    assert v0['ref'] and not v['ref'] and all(v0[x] == v[x] for x in ('lists', 'untried', 'named', 'ends', 'endl', 'kind'))
                    t0, rows = fb.text(v0, here, j), lines_of(v)
                    assert bool(t0) == bool(rows), 'a reference block exactly when the block has a record'
                    n_ref += bool(t0)
                    if not t0:
                        continue
                    pre = fb.HEAD_REF[j is None].format(j=j, here=here) + fb.LEGEND_REF
                    assert t0.startswith(pre) and t0.endswith(fb.TAIL)
                    body0 = t0[len(pre):len(t0) - len(fb.TAIL)].split('\n')
                    names = [f"- {w} | {r['action']}" for w, r in rows]
                    assert sorted(ln for ln in body0 if ln.startswith('- ')) == sorted(names), 'the same actions at the same places, once each'
                    assert all(ln in set(names) | set(fb.HEADS_REF) | {''} for ln in body0), [ln for ln in body0 if ln not in names][:2]
                    old = body0[body0.index(fb.HEADS_REF[1]) + 1:] if fb.HEADS_REF[1] in body0 else []
                    assert sorted(ln for ln in old if ln) == sorted(f"- {w} | {r['action']}" for w, r in rows if (r['place'], r['key']) in done and r['place'] == here)
                    assert not any(x in t0 for x in ('ACCEPTED', 'LISTED BY THE ENVIRONMENT', 'ended', '(no reply)')), 'something the environment returned'
                    assert not any(r['reply'] and fb.cut(r['reply'], fb.REPLY_CHARS) in t0 for _, r in rows if len(r['reply']) > 12), 'a reply on the reference block'
            assert not BANNED.search(' '.join(fb.HEADS_REF + fb.HEAD_REF + (fb.LEGEND_REF,)))
            if went_on == 8:          # monotone: what recs8 writes at a place, recs4 writes too
                for j in sorted(recs):
                    a = fb.view(recs[j], 'recs8', here, set(), set(), {}, 8, first)
                    b = fb.view(recs[j], 'recs4', here, set(), set(), {}, 8, first)
                    assert a['named'] <= b['named']
            own = [(j, v) for j, v in views if j is not None]                                                         # 6
            bodies = {j: fb.text(v, here, j) for j, v in own}
            had = [j for j, _ in own if bodies[j]]
            fb.POINTS = True                                                                                          # 9
            many_p = fb.text_many(own, here, 10 ** 9)
            fb.POINTS = False
            many = fb.text_many(own, here, 10 ** 9)
            assert many_p[1:] == many[1:] and PTS.sub('', many_p[0].replace(fb.LEGEND_PTS, '', 1)) == many[0], 'text_many with POINTS'
            for w in (1, 3, 10):                                                                                      # 13
                for g0 in range(0, len(own), w):    # a bundle of jr_rel.py JR_BUNDLE: w consecutive attempts, read as text_many writes them
                    grp = own[g0:g0 + w]
                    for budget in (10 ** 9, 1500):
                        block, n, m = fb.text_many(grp, here, budget)
                        told = [j for j, _ in grp if bodies[j]]
                        assert m == len(told) and n <= m and (n >= 1 or not told)
                        assert [int(x) for x in re.findall(r'^ATTEMPT (\d+):$', block, re.M)] == told[len(told) - n:], 'the attempts a bundle writes are its latest with a block'
                        assert budget < 10 ** 9 or n == m
                        if w == 1 and told:
                            assert block.endswith(bodies[told[0]][-len(fb.TAIL) - 40:]), 'a bundle of one attempt ends as the attempt\'s own block'
                        n_bundle += bool(block)
            fb.RESET = True                                                                                           # 11
            many_r = fb.text_many(own, here, 10 ** 9)
            fb.RESET = False
            assert many_r[1:] == many[1:] and many_r[0].replace(fb.LEGEND_RESET, '', 1) == many[0] and (not many[0] or many_r[0].count(fb.LEGEND_RESET) == 1), 'text_many with RESET'
            for budget in (10 ** 9, 600, 0):
                block, n, m = fb.text_many(own, here, budget)
                n_many += 1
                assert m == len(had) and (n == 0) == (not had) and bool(block) == bool(had)
                if not had:
                    continue
                assert n >= 1 and (budget < 10 ** 9 or n == m)
                written = [int(x) for x in re.findall(r'^ATTEMPT (\d+):$', block, re.M)]
                assert written == had[-n:], (written, had, n)
                for j in written:
                    pre = fb.HEAD_ONE[0].format(j=j, here=here) + fb.LEGEND
                    assert bodies[j][len(pre):len(bodies[j]) - len(fb.TAIL)] in block
                assert block.startswith(fb.HEAD_MANY.format(here=here) + fb.LEGEND) and block.endswith(fb.TAIL)
                size = lambda j: len(f'ATTEMPT {j}:\n') + len(bodies[j]) - len(fb.HEAD_ONE[0].format(j=j, here=here) + fb.LEGEND) - len(fb.TAIL)  # noqa: E731
                assert n == 1 or sum(size(j) for j in had[-n:]) <= budget, 'more than the budget was written'
                assert n == m or sum(size(j) for j in had[-n - 1:]) > budget, 'one more attempt would have fit'
    assert n_marks and n_left_out and n_front and n_ref and n_pts and n_al and n_reset, 'the made-up attempts never exercised the end of an attempt or the points'
    print(f'ok: {cases} cases, {n_views} blocks of {len(fb.KINDS)} kinds, {n_marks} end marks, '
          f'{n_left_out} records left out by recs8 / recs4 / recs4f at the current place, {n_front} blocks of one attempt with a list of '
          f'what no attempt did, {n_many} concatenated blocks, {n_ref} reference blocks (nothing the environment returned), '
          f'{n_pts} score marks with POINTS, {n_al} lines under candidates (aligned), {n_reset} blocks with RESET, '
          f'{odds_cases(random.Random(seed))} cases of silence_odds, {n_bundle} bundles, {n_plain} blocks that say nothing about an end, {n_recp} blocks without the environment\'s list')


if __name__ == '__main__':
    main()
