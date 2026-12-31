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
 22  draw_orders() (jr_rel.py JR_ORDER): min(M, n!) different orders, the same for the same seed, the global generator
     untouched; text_many() in a drawn order writes the attempts in that order with the same lines as in the order by time
     (which gives the block of the self-teacher baseline to the character); over the budget the attempts written are the
     last ones of the drawn order.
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
 16  recpp: the three lists of recp; its list of what was not done holds only candidates of the saved steps at that place
     that no earlier attempt and not the current one carried out there; the list is the same when no record holds the
     environment's list and when the environment's current list is not given (nothing is read from the admissible set).
 17  recpc: the records of recp, each on one list; the list of its own holds exactly the accepted records of the current
     place after which nothing changed and that the current attempt has not done; the first list holds none of them;
     with no such record the block reads as recp.
 18  recpk: its lists are recp's; aligned() writes under a candidate one line per record of that action at the current
     place, marked "different" / "the same" exactly as the record's change flag says (accepted records only); a
     candidate that no earlier attempt and not the current one did there gets the one line "not done ..."; a candidate
     that only another attempt did there gets nothing.  recpj: the same lines for attempt j's records; every other
     candidate the current attempt has not done there gets "not done ... in attempt j" (also one another attempt did).
     recpt: as recpj, and a record line says "(not done yet in the current attempt)" exactly when the action was
     accepted and the current attempt has not done it there; the header holds the sentence of LEGEND_RESET once.
 20  recpe: as recpt; under a candidate attempt j did not do at the place, after the "not done" line, the lines of
     evidence(): "the same action ... at [place]" only for a record of that action at ANOTHER place; every "about"
     line names a word of the candidate (not its first word, not a stop word) and either a record of attempt j
     whose action holds that word, or - when no action of attempt j holds it - says that the environment named it at
     the place (a text of that place in attempt j holds it; the quoted words hold it) and that no action was about it;
     the count line counts attempt j's records with the same first word.  At most
     1 + EVID_LINES + 1 lines; none under a one-word candidate or under a candidate attempt j did there.
 22  recpd / recpf: a move's record line carries "you were at [place], where the current attempt has (not) been ..."
     in place of the mark; a candidate has one "beyond it" line exactly when it is the first move of the way to a far
     record of the kind's first list (a place the current attempt has not been at, the game changed, not a move, not
     done in the current attempt), the line names the nearest BEYOND_N of them and counts the rest; no other kind
     writes either.  The one reader keeps each attempt's "beyond it" line with its record lines.
 23  recpr / recps: a move's record line carries "you were at [place]" and then: "where the current attempt has not
     been yet" (a place it has not been at), nothing more (been at, and the move is the first move of the way to
     something left), or "... it is not the way to anything you did ... that the current attempt has not done yet";
     a candidate has one "beyond it" line exactly when it is the first move of the shortest way to a record that is
     left (any place with a way of at most 8 moves, been at or not: accepted, the game changed, not a move, not done
     in the current attempt), the nearest BEYOND_N named and the rest counted; named = recp's named + those moves.
 21  evidence() on records written by hand: a thing that a text of the current place names and no action names gets the
     one line "the environment named it here (the words around the mention); no action ... was about it"; a thing an
     action names gets that record; the text of another place does not count; the same action at another place and
     the count of the same first word are as item 20; "in your earlier attempts" when the records are of several.
 24  more_candidates() (jr_rel.py JR_PROP=rec2): no added action is one pi_1 proposed or added twice; the actions added
     at the current place are, the latest attempt first, each attempt's first action in its own order that changed
     something and is not done here yet (a move to a place already been at counts as done; a move that is a candidate
     under another recorded wording is not added; at most n_here); the moves are the first moves of the shortest way to the
     n_way nearest places not been at where an attempt changed something without moving (a way of at most route_max
     moves), unless that move is already a candidate; here first, then the ways.
 19  aligned_many (the one self-teacher that reads every attempt, a kind of WITH_CAND): under a candidate exactly the
     record lines the attempts' own self-teachers read, oldest first; the "not done" line once, and only when no
     attempt has a record of the candidate there and the current attempt has not done it; with a small budget the
     oldest attempts are left out and the latest one stays; with lists, the block holds the attempts' own blocks.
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
        cands = [a] + [x for k_, x in enumerate(IN_PLACE + ['dance', 'sing', 'down', 'east']) if (i + k_ + len(a)) % 3 == 0 and x != a][:4]   # no draw from rng
        steps.append(dict(state_key=place, action=a, next_observation=reply, world_change=change, valid=valid, candidates=cands,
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
    return [(w, r) for rs in v['lists'] for w, r in rs] + list(v.get('endl', ())) + list(v.get('same', ()))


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


def rule_cases(rng, cases=300):                                                                                        # 24
    """more_candidates() (jr_rel.py JR_PROP=rec2, and with stayed=... JR_PROP=rec3): the candidates added by rule from the records."""
    n_here = n_way = n3_here = n3_way = n3_diff = 0
    for _ in range(cases):
        k = rng.randint(1, 6)
        recs = {j: fb.records_of(attempt(rng, rng.randint(3, 30)), rng.random() < 0.5, trial=j) for j in range(1, k + 1)}
        cur = attempt(rng, rng.randint(0, 12))
        here = cur[-1]['state_key'] if cur and rng.random() < 0.7 else rng.choice(PLACES)
        done = {(s['state_key'], norm(s['action'])) for s in cur}
        visited = {s['state_key'] for s in cur} | {here}
        routes = routes_from(here)
        first = lambda place: {norm(routes[place][0])} if routes.get(place) else set()  # noqa: E731
        taken = [norm(a) for a in rng.sample(IN_PLACE + ['down', 'up', 'east', 'north', 'dance'], 5)]
        nh, nw, rmax = rng.randint(0, 3), rng.randint(0, 3), rng.randint(1, 3)
        alias = {'down': {'down', 'go down'}, 'east': {'east', 'go east'}} if rng.random() < 0.5 else {}
        if alias and rng.random() < 0.5:
            taken[0] = 'go down'
        same = lambda key: alias.get(key, {key})  # noqa: E731
        got = fb.more_candidates(recs, here, done, visited, routes, first, taken, nh, nw, rmax, same=same)
        keys = [norm(a) for a, _ in got]
        assert len(set(keys)) == len(keys) and not set(keys) & set(taken), 'an added candidate twice, or one pi_1 proposed'
        assert [src for _, src in got] == sorted((src for _, src in got), key=('here', 'way').index), 'here first, then the ways'
        nxt = {}        # attempt -> its first action here, in its own order, that changed something and is not done here yet
        for j, rs in recs.items():
            for r in rs:
                if r['place'] == here and r['changed'] and (here, r['key']) not in done and not (r['moved'] and r['to'] in visited):
                    nxt[j] = (r['key'], r['moved'])
                    break
        want = []
        for j in sorted(nxt, reverse=True):
            if nxt[j] not in want:
                want.append(nxt[j])
        want = [a for a, mv in want if a not in taken and not (mv and same(a) & set(taken))][:nh]
        assert [norm(a) for a, src in got if src == 'here'] == want, (got, want)
        far = {}
        for rs in recs.values():
            for r in rs:
                p = r['place']
                if p != here and p not in visited and r['changed'] and not r['moved'] and routes.get(p) and len(routes[p]) <= rmax:
                    far[p] = len(routes[p])
        moves, had = [], set(taken) | set(want)
        for p in sorted(far, key=lambda p: (far[p], p))[:nw]:
            if norm(routes[p][0]) not in had:
                had.add(norm(routes[p][0]))
                moves.append(norm(routes[p][0]))
        assert [norm(a) for a, src in got if src == 'way'] == moves, (got, moves)
        assert all(norm(a) in {norm(x) for (q, x) in MOVES if q == here} for a, src in got if src == 'way'), 'a way starts with a move from here'
        n_here, n_way = n_here + len(want), n_way + len(moves)
        # JR_PROP=rec3: the same call with the (place, action) pairs after which the current attempt stayed at the place
        stayed = {(s['state_key'], norm(s['action'])) for i, s in enumerate(cur) if i + 1 == len(cur) or cur[i + 1]['state_key'] == s['state_key']}
        got3 = fb.more_candidates(recs, here, done, visited, routes, first, taken, nh, nw, rmax, same=same, stayed=stayed)
        keys3 = [norm(a) for a, _ in got3]
        assert len(set(keys3)) == len(keys3) and not set(keys3) & set(taken), 'rec3: an added candidate twice, or one pi_1 proposed'
        assert [src for _, src in got3] == sorted((src for _, src in got3), key=('here', 'way').index), 'rec3: here first, then the ways'
        assert sum(src == 'here' for _, src in got3) <= nh and sum(src == 'way' for _, src in got3) <= nw, 'rec3: more than asked for'
        last = {}       # action -> did its latest execution at this place, over the earlier attempts, change something
        for j in sorted(recs):
            for r in recs[j]:
                if r['place'] == here:
                    last[r['key']] = r['changed']

        def in_order(ks):       # written a second way: the records of one attempt at this place, cut at the move
            found = False
            for rs in recs.values():
                at = [r for r in rs if r['place'] == here]
                for i, r in enumerate(at):
                    if r['moved'] and r['key'] in ks:
                        found = True
                        if all((here, q['key']) in done for q in at[:i] if q['changed'] and not q['moved']):
                            return True
            return not found
        for a, src in got3:
            ka = norm(a)
            if src == 'here':
                assert last[ka] and (here, ka) not in done, 'rec3: a here action whose latest execution here changed nothing, or one done here'
            else:
                ks = same(ka) | {ka}
                assert not any((here, x) in stayed for x in ks), 'rec3: a first move already made here without leaving the place'
                assert fb.move_in_order(recs, here, ks, done) and in_order(ks), 'rec3: a first move before what an earlier attempt did here first'
                assert ka in {norm(x) for (q, x) in MOVES if q == here}, 'rec3: a way starts with a move from here'
        for q, x in MOVES:
            if q == here:
                ks = same(norm(x)) | {norm(x)}
                assert fb.move_in_order(recs, here, ks, done) == in_order(ks), 'move_in_order against its second form'
        if not any(not c for c in last.values()) and not stayed:      # nothing failed here before, nothing stayed: the here part is rec2's
            assert [norm(a) for a, src in got3 if src == 'here'] == want, (got3, want)
        n3_here, n3_way = n3_here + sum(src == 'here' for _, src in got3), n3_way + sum(src == 'way' for _, src in got3)
        n3_diff += keys3 != keys
    assert n_here > 100 and n_way > 30, (n_here, n_way)
    assert n3_here > 50 and n3_way > 10 and n3_diff > 20, (n3_here, n3_way, n3_diff)
    return n_here, n_way, n3_here, n3_way, n3_diff


def main(seed=0, cases=120):
    rng = random.Random(seed)
    print('ok: %d actions added here and %d first moves of a way by more_candidates (JR_PROP=rec2); with the conditions of JR_PROP=rec3 '
          '%d and %d (%d cases differ)' % rule_cases(random.Random(seed + 1)))
    n_orders = 0
    n_views = n_marks = n_left_out = n_many = n_front = n_ref = n_pts = n_al = n_reset = n_bundle = n_plain = n_recp = n_prop = n_same = n_never = n_cmany = n_evid = n_shown = n_beyond = n_to = n_left = n_at = n_none = 0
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
                assert v['named'] == want | set(v['left']), (kind, j, v['named'] ^ want)                               # 2 (23: + the first moves toward what is left)
                assert bool(v['left']) <= (kind in fb.CAND_LEFT)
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
                if kind in fb.WITH_CAND and j is not None and j == max(recs):                                         # 19
                    items = [(i_, fb.view(recs[i_], kind, here, done, visited, routes, 8, first, ended=ended, valid_now=valid_now, done_any=by_any)) for i_ in sorted(recs)]
                    own = {i_: [x.split('\n')[1:] for x in fb.aligned(v_, here, cands, i_)] for i_, v_ in items}
                    for with_lists in (False, True):
                        for budget in (10 ** 9, 1):
                            blk, wr, n_in, n_had = fb.aligned_many(items, here, cands, budget, with_lists)
                            mine = lambda ln, i_: ln.startswith(f'   in attempt {i_} here') or ln.startswith('   beyond it')  # noqa: E731
                            says = [i_ for i_, v_ in items if (with_lists and fb.text(v_, here, i_)) or any(mine(ln, i_) for ls in own[i_] for ln in ls)]
                            assert n_had == len(says) and n_in == (min(1, n_had) if budget == 1 else n_had), (n_in, n_had, says)
                            if not n_had:
                                assert blk == '' and list(wr) == cands
                                continue
                            kept = says[-n_in:]
                            assert len(wr) == len(cands) and all(x.split('\n')[0] == c for x, c in zip(wr, cands))
                            for ci, (x, c) in enumerate(zip(wr, cands)):
                                under = x.split('\n')[1:]
                                want = [ln for i_ in kept for ln in own[i_][ci] if mine(ln, i_)]
                                far_w = [ln for ln in want if ln.startswith('   beyond it')]
                                never = (here, norm(c)) not in by_any and (here, norm(c)) not in done
                                assert (under[:1] == [fb.ALIGN_NEVER] and [ln for ln in under if ln.startswith('   beyond it')] == far_w
                                        and (kind in fb.CAND_EVID or len(under) == 1 + len(far_w))) if never else under == want, (kind, c, under, want)
                                assert not (never and any(own[i_][ci] and own[i_][ci][0].startswith('   in attempt') for i_ in own)), 'a record of an action no attempt did'
                            assert blk.endswith(fb.TAIL) and blk.count(fb.ALIGN_HEAD_CAND.format(whose=fb.HEAD_ALL[1])) == 1 and not BANNED.search(blk) and blk.count(fb.LEGEND_RESET) == (kind in fb.CAND_TODO)
                            assert ('Under an action you did not do there' in blk) == (kind in fb.CAND_EVID) and ('Under a move: ' in blk) == (kind in fb.CAND_BEYOND + fb.CAND_LEFT)
                            if with_lists and any(fb.text(v_, here, i_) for i_, v_ in items if i_ in kept):
                                assert all((f'ATTEMPT {i_}:' in blk) == bool(i_ in kept and fb.text(v_, here, i_)) for i_, v_ in items)
                            else:
                                assert blk.startswith(fb.HEAD_MANY.format(here=here)) and 'ATTEMPT ' not in blk
                            n_cmany += 1
                if kind in fb.WITH_CAND:                                                                              # 18
                    p0 = fb.view(merged if j is None else recs[j], 'recp', here, done, visited, routes, 8, first, ended=ended, valid_now=valid_now, done_any=by_any)
                    assert v['lists'] == p0['lists'] and v['named'] == p0['named'] | set(v['left']) and t == fb.text(p0, here, j)
                    for x, c in zip(fb.aligned(v, here, cands, j), cands):
                        under = x.split('\n')[1:]
                        by_ = [ln for ln in under if ln.startswith('   beyond it')]                                    # 22
                        under = [ln for ln in under if not ln.startswith('   beyond it')]
                        far_ = [r for w, r in v['lists'][0] if w != 'here' and norm(c) in first(r['place'])] if kind in fb.CAND_BEYOND else []
                        if kind in fb.CAND_LEFT:                                                                         # 23
                            latest = {}
                            for r in (merged if j is None else recs[j]):
                                if r['accepted']:
                                    latest[(r['place'], r['key'])] = r
                            want_l = [r for pk, r in latest.items() if pk not in done and r['place'] != here and routes.get(r['place'])
                                      and len(routes[r['place']]) <= 8 and r['changed'] and not r['moved'] and norm(c) in first(r['place'])]
                            got_l = v['left'].get(norm(c), [])
                            assert sorted(map(id, got_l)) == sorted(map(id, want_l)), (kind, c, len(got_l), len(want_l))
                            assert [len(routes[r['place']]) for r in got_l] == sorted(len(routes[r['place']]) for r in got_l), 'the nearest first'
                            assert len(by_) == bool(want_l), (kind, c, by_)
                            if by_:
                                whose_b = (fb.HEAD_ONE if j is not None else fb.HEAD_ALL)[1].format(j=j)
                                assert by_[0].startswith(fb.LEFT.format(whose=whose_b)) and not BANNED.search(by_[0])
                                assert all(f"[{r['place']}] {r['action']} | " in by_[0] for r in got_l[:fb.BEYOND_N])
                                assert (f'(and {len(got_l) - fb.BEYOND_N} more)' in by_[0]) == (len(got_l) > fb.BEYOND_N)
                                n_left += 1
                            by_ = []
                        assert len(by_) == bool(far_), (kind, c, by_)
                        if by_:
                            whose_b = (fb.HEAD_ONE if j is not None else fb.HEAD_ALL)[1].format(j=j)
                            assert by_[0].startswith(fb.BEYOND.format(whose=whose_b)) and not BANNED.search(by_[0])
                            assert all(f"[{r['place']}] {r['action']} | " in by_[0] for r in far_[:fb.BEYOND_N])
                            assert all(r['place'] != here and r['place'] not in visited and r['changed'] and not r['moved'] and (r['place'], r['key']) not in done for r in far_)
                            assert (f'(and {len(far_) - fb.BEYOND_N} more)' in by_[0]) == (len(far_) > fb.BEYOND_N)
                            assert by_[0].count(' | ') >= min(len(far_), fb.BEYOND_N)
                            n_beyond += 1
                        rows = [(w, r) for w, r in lines_of(v) if w == 'here' and r['key'] == norm(c)]
                        if rows:
                            assert len(under) == len(rows)
                            for (w, r), u in zip(rows, under):
                                assert u.startswith(f"   in attempt {r['trial']} here")
                                to_ = kind in fb.CAND_BEYOND and r['accepted'] and r['moved']
                                at_ = kind in fb.CAND_LEFT and r['accepted'] and r['moved']                              # 23
                                # (the words for a place not been at yet are the same in both families)
                                assert (fb.MARK_TO.format(to=r['to'], been=fb.BEEN[r['to'] in visited]) in u) == bool(to_ or (at_ and r['to'] not in visited)), (kind, u)
                                n_to += bool(to_)
                                assert (' [after it, you were at [' in u) == bool(to_ or at_), (kind, u)
                                if at_:
                                    whose_b = (fb.HEAD_ONE if j is not None else fb.HEAD_ALL)[1].format(j=j)
                                    rest_ = fb.AT_NEW if r['to'] not in visited else '' if v['left'].get(r['key']) else fb.AT_NONE.format(whose=whose_b)
                                    assert u.endswith(fb.MARK_AT.format(to=r['to'], rest=rest_)), (kind, u)
                                    assert ('been already' not in u) and (fb.AT_NEW in u) == (r['to'] not in visited)
                                    n_at += 1
                                    n_none += rest_ not in ('', fb.AT_NEW)
                                    to_ = True
                                assert (fb.MARK_CHG in u) == bool(r['accepted'] and r['changed'] and not to_) and (fb.MARK_SAME in u) == (r['accepted'] and not r['changed'])
                                assert (fb.ALIGN_TODO in u) == (kind in fb.CAND_TODO and r['accepted'] and (here, r['key']) not in done), (kind, u)
                                assert (fb.ALIGN_TAGS[1] in u) == (r['accepted'] and (here, r['key']) in done), (kind, u)
                        elif (here, norm(c)) in done:
                            assert not under, 'done in the current attempt, and said to be not done'
                        elif kind in fb.CAND_OWN:
                            whose_ = (fb.HEAD_ONE if j is not None else fb.HEAD_ALL)[1].format(j=j)
                            assert under[:1] == [fb.ALIGN_NOT.format(whose=whose_)] and (j is None or f'in attempt {j}' in under[0])
                            n_never += 1
                            src_ = merged if j is None else recs[j]
                            if kind not in fb.CAND_EVID or len(norm(c).split()) < 2:
                                assert len(under) == 1, (kind, c, under)
                            else:                                                                                     # 20
                                ev = under[1:]
                                assert ev == fb.evidence(src_, here, norm(c)) and len(ev) <= 2 + fb.EVID_LINES
                                for ln in ev:
                                    if ln.startswith('   the same action'):
                                        assert any(r['key'] == norm(c) and r['place'] != here and f"at [{r['place']}]" in ln for r in src_), ln
                                    elif ln.startswith('   about "'):
                                        w_ = ln.split('"')[1]
                                        assert w_ in norm(c).split()[1:] and w_ not in fb.EVID_STOP
                                        names_ = lambda r, w_=w_: bool(re.search(rf'\b{re.escape(w_)}\b', r['key']))  # noqa: E731
                                        if 'the environment named it here' in ln:      # shown at the place, never acted on
                                            assert not any(names_(r) for r in src_), ln
                                            assert any((r['to'] == here if r['moved'] else r['place'] == here)
                                                       and re.search(rf'\b{re.escape(w_)}\b', r['reply'].lower()) for r in src_), ln
                                            assert ln.endswith(' was about it') and w_ in ln.split('("', 1)[1].lower()
                                            n_shown += 1
                                        else:
                                            assert any(r['key'] != norm(c) and f": {r['action']} |" in ln and names_(r) for r in src_), ln
                                    else:
                                        n_, m_ = (int(x) for x in re.findall(r'\d+', ln.split('done', 1)[1])[:2])
                                        same_ = [r for r in src_ if r['key'].split()[:1] == norm(c).split()[:1]]
                                        assert ln.startswith(f'   "{norm(c).split()[0]} ..."') and n_ == len(same_) and m_ == sum(bool(r['changed']) for r in same_), ln
                                    assert not BANNED.search(ln), ln
                                n_evid += len(ev)
                        elif (here, norm(c)) in by_any:
                            assert not under, 'done by another attempt, and said to be not done'
                        else:
                            assert under == [fb.ALIGN_NEVER]
                            n_never += 1
                        assert not BANNED.search(' '.join(under)), under
                    assert not BANNED.search(fb.ALIGN_HEAD_CAND + fb.ALIGN_HEAD_OWN + fb.MARK_CHG + fb.MARK_SAME + fb.ALIGN_NEVER + fb.ALIGN_NOT + fb.ALIGN_TODO)
                    assert fb.aligned_head(v, here, j).count(fb.LEGEND_RESET) == (kind in fb.CAND_TODO)
                    assert ('Under an action you did not do there' in fb.aligned_head(v, here, j)) == (kind in fb.CAND_EVID) and not BANNED.search(fb.EVID_HEAD)
                    assert ('Under a move: ' in fb.aligned_head(v, here, j)) == (kind in fb.CAND_BEYOND + fb.CAND_LEFT) and not BANNED.search(fb.BEYOND_HEAD + fb.BEYOND + fb.MARK_TO + fb.LEFT_HEAD + fb.LEFT + fb.MARK_AT + fb.AT_NEW + fb.AT_NONE)
                for pts_on in (False, True):
                    if kind in fb.WITH_CAND:
                        break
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
                if kind in fb.WITH_SAME:                                                                              # 17
                    src = merged if j is None else recs[j]
                    p0 = fb.view(src, 'recp', here, done, visited, routes, 8, first, ended=ended, valid_now=valid_now, done_any=by_any)
                    ids = lambda rs: [(r['place'], r['key'], r['trial'], r['i']) for _, r in rs]      # noqa: E731
                    assert sorted(ids(v['lists'][0]) + ids(v['same'])) == sorted(ids(p0['lists'][0])), 'a record lost or added'
                    assert v['lists'][1:] == p0['lists'][1:] and not v['untried'] and not v['ends'] and not v['endl']
                    assert all(r['place'] == here and r['accepted'] and not r['changed'] for _, r in v['same'])
                    assert not any(r['place'] == here and not r['changed'] for _, r in v['lists'][0])
                    assert (fb.HEAD_SAME in t) == bool(v['same']) and v['named'] == p0['named']
                    assert v['same'] or t == fb.text(p0, here, j), 'recpc without such a record must read as recp'
                    n_same += bool(v['same'])
                if kind in fb.WITH_PROP:                                                                              # 16
                    src = merged if j is None else recs[j]
                    p0 = fb.view(src, 'recp', here, done, visited, routes, 8, first, ended=ended, valid_now=valid_now, done_any=by_any)
                    assert v['lists'] == p0['lists'] and not v['ends'] and not v['endl'] and 'LISTED BY THE ENVIRONMENT' not in t
                    for w, acts in v['untried']:
                        place = here if w == 'here' else next(p_ for p_ in PLACES if w.startswith(f'[{p_}: '))
                        offered = {a for r in src if r['place'] == place for a in r['cands']}
                        assert set(acts) <= offered, 'not a candidate of the records at that place'
                        assert not any((place, a) in by_any or (place, a) in done for a in acts), 'done, and offered as not done'
                    blind = [dict(r, valid=None) for r in src]
                    assert fb.view(blind, kind, here, done, visited, routes, 8, first, ended=ended, valid_now=None, done_any=by_any)['untried'] == v['untried'], \
                        "the environment's list changed the block"
                    assert not t or v['untried'] or t == fb.text(p0, here, j), 'recpp with an empty list must read as recp'
                    n_prop += bool(v['untried'])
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
                allowed.add(fb.HEAD_SAME)
                allowed.add(fb.HEAD_PROP.format(src=(fb.HEAD_ALL if j is None else fb.HEAD_ONE)[1].format(j=j), whose=fb.HEAD_ALL[1]))
                allowed |= {f"- {w} | {'; '.join(acts)}" for w, acts in v['untried']}
                for w, r in lines_of(v):        # a line = where | action | the environment's reply, and the distance to an end
                    base = f"- {w} | {r['action']} | {fb.cut(r['reply'], fb.REPLY_CHARS) or '(no reply)'}"
                    n = fb.end_dist(r, kind) if kind in fb.WITH_END else None
                    allowed.add(base if n is None else base + (f" (after this the environment ended attempt {r['trial']})" if n == 0
                                else f" (the environment ended attempt {r['trial']} {n} step{'s' if n > 1 else ''} after this)"))
                allowed |= {f'The last thing the environment returned in attempt {r["trial"]}, before it ended that attempt: '
                            f'"{fb.cut(r["end_reply"], fb.LAST_CHARS)}"' for r in v['ends']}
                assert all(ln in allowed for ln in body), [ln for ln in body if ln not in allowed][:2]
            assert not BANNED.search(' '.join(fb.HEADS + fb.HEAD_END + (fb.HEAD_ONE[0], fb.HEAD_ALL[0], fb.LEGEND, fb.LEGEND_PTS, fb.TAIL, fb.HEAD_MANY, fb.HEAD_PROP, fb.HEAD_SAME)))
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
            if had:                                                                                                   # 22
                at = dict(own)
                state = random.getstate()
                for M in (1, 4, 8):
                    orders = fb.draw_orders(had, M, random.Random(seed * 1000 + n_many))
                    assert orders == fb.draw_orders(had, M, random.Random(seed * 1000 + n_many)), 'the same seed, the same orders'
                    assert len(orders) == min(M, math.factorial(len(had))) and len(set(orders)) == len(orders), 'min(M, n!) different orders'
                    assert all(sorted(o) == had for o in orders)
                    for o in orders:
                        block, n, m = fb.text_many([(j, at[j]) for j in o], here, 10 ** 9)
                        assert n == m == len(had) and [int(x) for x in re.findall(r'^ATTEMPT (\d+):$', block, re.M)] == list(o), 'the attempts stand in the drawn order'
                        assert sorted(block.split('\n')) == sorted(many[0].split('\n')), 'another order: the same lines, other positions'
                        assert list(o) != had or block == many[0], 'the order by time is the block of the self-teacher baseline'
                        for budget in (600, 0):
                            cut_, n, m = fb.text_many([(j, at[j]) for j in o], here, budget)
                            assert [int(x) for x in re.findall(r'^ATTEMPT (\d+):$', cut_, re.M)] == list(o[len(o) - n:]), 'over the budget: the attempts at the end of the order'
                        n_orders += 1
                assert fb.text_many([(j, at[j]) for j in had], here, 10 ** 9)[0] == many[0]
                assert random.getstate() == state, 'draw_orders used the global generator'
    assert n_marks and n_left_out and n_front and n_ref and n_pts and n_al and n_reset, 'the made-up attempts never exercised the end of an attempt or the points'
    # 21 evidence() on records written by hand: a thing the environment named at the place and no action was about
    rec_ = lambda i, place, action, reply, changed=True, accepted=True, to=None: dict(  # noqa: E731
        trial=3, i=i, place=place, action=action, key=norm(action), reply=reply, accepted=accepted, changed=changed, moved=to is not None, to=to)
    long_ = 'x ' * 100 + 'A brass lamp sits on the shelf. ' + 'y ' * 100
    hand = [rec_(0, 'A', 'look', 'A brass lamp sits on the shelf. A rug lies here.', changed=False), rec_(1, 'A', 'take rug', 'Taken.'),
            rec_(2, 'B', 'open box', 'It is locked.', changed=False, accepted=False), rec_(3, 'B', 'west', 'Room A. ' + long_, to='A')]
    ev = fb.evidence(hand, 'A', 'take lamp')
    assert len(ev) == 2 and ev[0].startswith('   about "lamp": in attempt 3 the environment named it here ("... ') and 'brass lamp sits' in ev[0], ev
    assert ev[0].endswith(' ..."); no action in attempt 3 was about it') and len(ev[0]) < 2 * fb.EVID_CHARS + 60, ev
    assert ev[1] == '   "take ..." in attempt 3: done 1 time, 1 of them changed what you saw or carried', ev
    assert fb.evidence(hand, 'A', 'push rug') == ['   about "rug", in attempt 3 here: take rug | Taken.' + fb.MARK_CHG]
    assert fb.evidence(hand, 'B', 'take lamp') == [ev[1]], 'the text of another place is not the text of this place'
    assert fb.evidence(hand, 'A', 'unlock box') == ['   about "box", in attempt 3 at [B]: open box | NOT ACCEPTED: It is locked.']
    assert fb.evidence(hand, 'A', 'open box') == ['   the same action in attempt 3 at [B]: NOT ACCEPTED: It is locked.',
                                                    '   "open ..." in attempt 3: done 1 time, 0 of them changed what you saw or carried']
    assert fb.evidence(hand, 'A', 'north') == [] and fb.around('a lamp', 'lamp', 120) == 'a lamp'
    two = hand + [dict(rec_(0, 'A', 'look', 'A lamp.', changed=False), trial=4)]
    assert fb.evidence(two, 'A', 'take lamp')[0].endswith('("A lamp."); no action in your earlier attempts was about it')
    print(f'ok: {cases} cases, {n_views} blocks of {len(fb.KINDS)} kinds, {n_marks} end marks, '
          f'{n_left_out} records left out by recs8 / recs4 / recs4f at the current place, {n_front} blocks of one attempt with a list of '
          f'what no attempt did, {n_many} concatenated blocks, {n_ref} reference blocks (nothing the environment returned), '
          f'{n_pts} score marks with POINTS, {n_al} lines under candidates (aligned), {n_reset} blocks with RESET, '
          f'{odds_cases(random.Random(seed))} cases of silence_odds, {n_bundle} bundles, {n_plain} blocks that say nothing about an end, {n_recp} blocks without the environment\'s list, {n_prop} blocks with a list of what was proposed and not done, {n_same} blocks with a list of what changed nothing, {n_never} candidates marked as not done, {n_cmany} requests of the one reader of the candidate-based kinds, {n_evid} lines of evidence under candidates not done ({n_shown} about a thing shown and never acted on), {n_beyond} lines beyond a move, {n_to} moves with their destination, {n_left} lines of what is left beyond a move, {n_at} moves with their destination by what is left ({n_none} not the way to anything left)')

    assert n_orders, 'no order was drawn'
    print(f'ok: {n_orders} blocks in a drawn order of the attempts (draw_orders)')


if __name__ == '__main__':
    main()
