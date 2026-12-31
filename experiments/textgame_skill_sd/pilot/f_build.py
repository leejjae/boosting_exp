"""f_j written by rule from the records of attempt j (coord/BOARD.md section 5: F2, F4, F6).

No LLM writes anything here and no score is read.  One finished attempt -> one record per executed step:
    place | action | what the environment returned | accepted or not | did the screen change | where it led
At a step of a later attempt, self-teacher j reads a block made from attempt j's records only.  The one-block
self-teacher (and the proposer of the self-teacher's own options) reads the same form made from the records of all
earlier attempts, oldest first: the latest record of each (place, action) is the one written.
A line states what was done and what came back.  Nothing says that an action is good or bad.

  rec       F2   three lists (specification_inject_logratio.md 2.3): accepted and not done yet in the current attempt /
                 accepted and already done in the current attempt / not accepted.  Written: the records of the current
                 place, and the accepted in-place actions that changed something at other places the current attempt
                 has not been to, each with the known way from here.  The step after which the game ended an attempt
                 is not written (spec 2.2; here per (place, action), not per action: "north" ends an attempt at one
                 place and is the way on at fifty others).
  recend    F4   as rec, but the end of an attempt is written: the records of its last stay (the steps at the place
                 where the environment ended it) and the step that led there say how many steps later it ended, and
                 the block quotes the environment's last reply.  Only where such a record is on the block.
  recfront  F6   as rec, and what the game listed as possible at a place during attempt j but attempt j did not do
                 there (at the current place: only what the game lists now).
  recall    F46  recend + recfront.
  recall8   F48  as recall, but the distance to the end is written on every record of the last 8 steps of an attempt the
                 environment ended, wherever they were done (recall: only the last stay and the step that led there).
  recallA   F4A  as recall, on every record of an attempt the environment ended.
  recallE   F4E  as recall, but the records that carry the end of an attempt (at the current place) are not on the three
                 lists: they are a fourth list of their own, grouped by what the environment did after them, as the
                 third list is grouped by what it did with them.
  recallE8  F4E8 as recallE with the records of recall8 (the last 8 steps of an attempt the environment ended).

  recs8     F2S  as rec, but a record is written only if its attempt went on for at least 8 more steps after it: the last 8
                 steps of an attempt that the environment ended are not written at all (accepted or not), and nothing else is
                 said about the end.  rec leaves out one (place, action) for every attempt (the step that ended any attempt);
                 here each attempt leaves out its own last steps, so the number of self-teachers that name an action at a
                 place is the number of attempts that did it there and went on.  Why (coord/BOARD.md, 12/26): the scoring
                 call raises what a block names, whatever is written next to it; "(the environment ended attempt j n steps
                 after this)" does not lower it.
  recs4     F2S4 as recs8 with 4 steps.
  recallg   F46G as recall, but the list of the block of attempt j holds only what NO earlier attempt did there (of what
                 the environment listed during attempt j).  recall's list is "not done in attempt j": an action that
                 another attempt did is offered again by every attempt that did not do it, for ever.  Why (coord/BOARD.md,
                 12/26 21:40): at the steps where the lantern was given up, 65-91% of the self-teachers that raised the
                 action were ones whose own attempt had not done it.  The one block of all attempts reads as with recall.
  recs4f    F2S4G  recs4 + the list of recallg.  "Done" is counted on every record of every attempt, also on those recs4
                 does not write: an action done only in the last 4 steps of an attempt the environment ended is on no
                 list at all (not written, and not offered as not done), so every self-teacher is silent about it.
                 Why (coord/BOARD.md, 12/26 21:25): without the list of what was not done, 5 of 16 streams stayed at the
                 places of their first attempts (0 of 16 with recall).

  recpg     F2PG  NOTHING ABOUT THE END OF AN ATTEMPT: the three lists of rec with EVERY record of the attempt (the step after
                 which the game ended an attempt is written like any other, with what the environment returned), no mark of
                 an end, no quote of the last reply, no record left out; and the list of recallg.  Why (coord/BOARD.md,
                 12/27): the user asked for a comparison in which neither side uses a signal of the end of an episode
                 (upstream JitRL gives -10 to the last step of every episode that is not a victory).  rec / recfront leave
                 out the ending step, recall* mark it, recs* leave out the last steps: all of them read `ended`.

  recp      F2P   recpg WITHOUT the list of what the environment listed as possible: the three lists of the records and nothing
                 else.  Nothing in it comes from the environment's list of possible actions (the admissible action set), and
                 nothing about the end of an attempt.  Why (coord/BOARD.md, 12/28): the user asked for a method that does not
                 lean on the admissible action set (not as candidates, not in the privileged information f); pi_1's prompt
                 still shows that list, as the benchmark gives it.

  recpp     F2PP  recp + the list of what was PROPOSED at a place and never done there: the candidates of the saved steps
                 of the attempt (pi_1's proposals and what was added to them) that no earlier attempt and not the current
                 one carried out at that place, the most often proposed first.  It stands where recpg has the list of what
                 the environment listed as possible, and is read from the method's own records only: no record's `valid`
                 and not the environment's current list (test_pilot.py 16).  Why (coord/BOARD.md, 12/28): without the
                 admissible action set the block names only what was done; in the saved runs 70-81% of the candidates
                 that were not done before and gained points had been proposed at that place before.

  recpc     F2PC  recp with the accepted records of the current place DECOMPOSED by what the record itself says happened:
                 the first list keeps the actions after which what the agent saw or carried was different (the step's
                 `world_change`, or a move), and a list of its own holds the actions the environment accepted but after
                 which the look and the inventory were the same (it only returned text) and that the current attempt
                 has not done yet.  Nothing is judged and nothing comes from the score or from the environment's list of
                 possible actions.  Why (coord/BOARD.md, 12/28, gate g16): the recorded fact predicts what the action does
                 now (changes the game again: 92-97% against 1-3%), and with recp the self-teachers do not lower the
                 second group (Library: 271 candidates, mean R 0.00).

  recpk     F2PK  recp said PER CANDIDATE (aligned(); the gate forms recpk+o / recpk+a, no stream yet).  Under a candidate:
                 what attempt j's record of that action at the current place says - the reply and, for an accepted
                 action, whether what the agent saw or carried was different afterwards or the same - or, when no
                 earlier attempt and not the current one did that action there, "not done at your current location in
                 any earlier attempt".  A candidate that another attempt did there gets no line from attempt j.  The
                 lists are those of recp.  Nothing comes from the environment's list of possible actions: "not done" is
                 said of the candidates only.  Why (coord/BOARD.md, 12/28): lists moved or added (recpp, recpc) hardly
                 move the scoring; what is written at the candidate does (gate g10).

  recpj     F2PJ  recpk from attempt j ALONE (the gate forms recpj+o / recpj+a).  Under a candidate that attempt j did not
                 do at the current place (and the current attempt has not done there): "not done at your current
                 location in attempt j", also when another attempt did it.  Nothing of another attempt is read; the
                 one-block reader (j = None) says it of what no attempt did, as recpk.

  recpt     F2PT  recpj with the status of a record line in words (gate g20).  A line of an accepted action that the current
                 attempt has not done at the place reads "in attempt j here (not done yet in the current attempt): ..."
                 (what the header of the first list says in text()), and the header says that every attempt starts
                 again from the beginning (LEGEND_RESET).  Why: gate g18 - under "in attempt 3 here: Taken." the
                 self-teacher read the action as done already and lowered it (Zork1: take lantern -7.7).

  recpe     F2PE  recpt, and under a candidate that attempt j did not do at the current place, what its records say that
                 bears on it (evidence(), gate g21): the same action at another place; up to 2 records whose action
                 names a thing the action names (the current place first, actions that were not accepted first); for a
                 thing no action names: that the environment named it at the current place (the words around the
                 mention) and that no action was about it; and how often the same kind of action (same first word)
                 changed what the agent saw or carried.  Written by
                 rule from attempt j's records, no judgment, nothing from the environment's list of possible actions.

  recpd     F2PD  recpt, and for a move: where it took attempt j and whether the current attempt has been there
                 (in place of the mark, which is true of every move), and under the candidate that is the first move of
                 the shortest known way to them: what attempt j did, at places the current attempt has not been at,
                 that changed the game and that the current attempt has not done (the far records of recp's first
                 list, written under the move instead of on a list).  Gate g22.
  recpf     F2PF  recpe and recpd together.
  recpr     F2PR  recpd counted by what is left (12/28, after gate g22: the words "been already" lowered every move to a
                 place of the current attempt, also the moves that lead back to what is not done yet): a move's record
                 line says where it took attempt j; "beyond it" = what attempt j did at that place or further that way
                 (any place with a known way, been at in the current attempt or not) that changed the game and that
                 the current attempt has not done; a move to a place the current attempt has been at is marked only
                 when it is not the way to anything left.  named also holds those first moves.  Gate g24.
  recps     F2PS  recpe and recpr together.

  recallg0, recs4f0, recall0   the REFERENCE block f° of recallg / recs4f / recall (REF): the same records, that is the same
                 actions at the same places in the same order, WITHOUT anything the environment returned: no reply, no
                 accepted / not accepted, no word about the end of an attempt, and not the list of what the environment
                 listed as possible.  For a reward of the form log q(a|s,f) - log q(a|s,f°): what the environment showed,
                 without what the bare mention of an action does (specification_env_reward.md, GUIDE_ER.md of 12/23 had
                 this for one block of raw records; coord/BOARD.md, 12/26 "reward of the form log q' - log q").  A
                 reference block is not an f of its own: view() of a reference kind is the view of its kind.

RESET (jr_rel.py JR_FRESET=1, 12/27; gate probe g11, then the arms of assign/ns_n2.json): one more sentence in the legend of a block, "Every
attempt starts again from the beginning: nothing that an earlier attempt did has happened in the current attempt."  A fact
about the setting (every benchmark here restarts the task for each attempt), no word about any action.  Why: a self-teacher
whose block holds the record of an action raises that same action less than a rewording of it (Library, the +5 action of
the Second Floor Stacks: log ratio +1.16 for the wording it recorded, +2.31 for the other one; coord/BOARD.md 12/27), as if
the record were something already done.  With RESET off every block is the block as before.

POINTS (jr_rel.py JR_FPTS=1, 12/27; off for every stream of the setting without the game's score): a record line also says
by how much the game's score changed when that action was done at that place in that attempt: "(score +5)", "(score -10)".
The number is the environment's own reward of the saved steps, written as text and nothing else: no weight, no order and
no selection is made from it, and a line without a change of the score reads exactly as before.  pi_1 reads nothing of the
score either way; this is hindsight in f only ("where the points were gained", coord/BOARD.md 12/27).

view() returns the lines and the set of actions the block speaks about at the current place (`named`): a self-teacher
is silent (r = 0) about every other candidate.

silence_odds() (jr_rel.py JR_CENT=1, 12/27) is that silence rule written for the self-teacher's distribution instead of for
single entries: among the candidates its block does not name the self-teacher keeps the odds of pi_1, and what it says
about a named candidate is the change of that candidate's odds against them.  No block changes.
"""
import itertools
import math
import re

from evidence import norm
from record_teacher import refuses

KINDS = ('rec', 'recend', 'recfront', 'recall', 'recall8', 'recallA', 'recallE', 'recallE8', 'recs8', 'recs4', 'recallg', 'recs4f', 'recpg', 'recp', 'recpp', 'recpc', 'recpk', 'recpj', 'recpt', 'recpe', 'recpd', 'recpf', 'recpr', 'recps')
SURVIVED = {'recs8': 8, 'recs4': 4, 'recs4f': 4}    # a record is written only if its attempt went on for at least this many steps after it
WITH_END = ('recend', 'recall', 'recall8', 'recallA', 'recallE', 'recallE8', 'recallg')
WITH_FRONT = ('recfront', 'recall', 'recall8', 'recallA', 'recallE', 'recallE8', 'recallg', 'recs4f', 'recpg')
FRONT_ANY = ('recallg', 'recs4f', 'recpg')      # the list of what was not done: not done by any earlier attempt (the others: by the block's attempt)
PLAIN = ('recpg', 'recp', 'recpp', 'recpc', 'recpk', 'recpj', 'recpt', 'recpe', 'recpd', 'recpf', 'recpr', 'recps')      # nothing about the end of an attempt: every record is written, none is marked
WITH_PROP = ('recpp',)      # the list of what was not done is read from the saved candidates, not from the environment's list
WITH_CAND = ('recpk', 'recpj', 'recpt', 'recpe', 'recpd', 'recpf', 'recpr', 'recps')     # aligned(): a line under every candidate, also 'not done ...'
CAND_OWN = ('recpj', 'recpt', 'recpe', 'recpd', 'recpf', 'recpr', 'recps')       # ... said from attempt j's own records: 'not done ... in attempt j'
CAND_TODO = ('recpt', 'recpe', 'recpd', 'recpf', 'recpr', 'recps')      # ... and a record line says in words that the current attempt has not done the action yet
CAND_EVID = ('recpe', 'recpf', 'recps')      # ... and under an action attempt j did not do here: what its records say that bears on it (evidence())
CAND_BEYOND = ('recpd', 'recpf')    # ... and for a move: where it took attempt j, and what attempt j did beyond it that is not done now
CAND_LEFT = ('recpr', 'recps')      # ... the same for a move, counted by what is left: 'beyond it' also holds the places the current attempt
#                                     has been at (what attempt j did there and the current attempt has not), and a move to a place it has been
#                                     at is marked only when it is not the way to anything left
BY_ANY = FRONT_ANY + WITH_PROP + ('recpk',)      # what any earlier attempt did is not on the list of what was not done
WITH_SAME = ('recpc',)      # a list of its own for the accepted actions after which the look and the inventory were the same
REF = {'recallg0': 'recallg', 'recs4f0': 'recs4f', 'recall0': 'recall'}    # reference block f° -> the kind whose records it names
END_LIST = ('recallE', 'recallE8')
END_STEPS = {'recall8': 8, 'recallA': 10 ** 9, 'recallE8': 8}   # how far before the end the distance is written (other kinds: the last stay)
REPLY_CHARS, LAST_CHARS = 200, 400    # a reply in a line; the last reply of an attempt the environment ended
UNTRIED_HERE, UNTRIED_ELSE, UNTRIED_PLACES = 12, 6, 5
HEADS = ('ACCEPTED, and not done yet in the current attempt:',
         'ACCEPTED, and already done in the current attempt:',
         'NOT ACCEPTED:')
HEAD_SAME = ('ACCEPTED, BUT WHAT YOU SEE AND WHAT YOU CARRY WERE THE SAME AFTERWARDS (the environment only returned text), '
             'and not done yet in the current attempt:')
HEAD_PROP = 'PROPOSED THERE AS AN OPTION {src}, AND NOT DONE THERE {whose} (no record of what the environment returns for it):'
HEAD_ONE = ('WHAT THE ENVIRONMENT DID IN ATTEMPT {j} AT THIS TASK. You are now at [{here}].\n', 'in attempt {j}')
HEAD_ALL = ('WHAT THE ENVIRONMENT DID IN YOUR EARLIER ATTEMPTS AT THIS TASK (for each action at each place: the latest time '
            'it was done). You are now at [{here}].\n', 'in any earlier attempt')
LEGEND = ('Each line: where you were | what you did | what the environment returned. "here" is your current location; '
          '"[<place>: <moves> from here]" is another place with the known way to it from your current location.\n')
POINTS = False      # jr_rel.py JR_FPTS=1 sets it: a record line says by how much the game's score changed (module docstring)
LEGEND_PTS = ('A line ends with "(score +N)" or "(score -N)" when doing that there changed the score of the game by N points '
              'in that attempt.\n')


RESET = False       # jr_rel.py JR_FRESET=1 sets it (12/27; gate probe g11, then assign/ns_n2.json): the legend says that an attempt starts again
LEGEND_RESET = ('Every attempt starts again from the beginning: nothing that an earlier attempt did has happened in the current '
                'attempt.\n')


def _lse(v):
    m = max(v)
    return m + math.log(sum(math.exp(x - m) for x in v))


def silence_odds(log_q, log_p, speak):
    """The silence rule as odds.  log_q, log_p: the self-teacher's and pi_1's log probabilities of the candidates;
    speak[a]: does the block name candidate a at the current place.

    U = the candidates the block does not name.  A self-teacher that "is pi_1" about them keeps their odds among
    themselves, so all of them share one log ratio, that of their total mass: c = log q(U) - log p(U).  The plain
    rule writes 0 there and leaves log q - log p on the named ones, although c of it is only the mass that moved between
    the named candidates and U as a whole (a block that lowers pi_1's first choice raises everything else by the same c,
    named or not).  Here the log ratio of a named candidate is taken against that level:

        r[a] = log q(a) - log p(a) - c    for a the block names   (the change of the odds of a against U)
        r[a] = 0                          for a in U

    c = 0 when the block names every candidate (no level to compare with).  Returns (r, c).  A named candidate never
    gets exactly 0.0 (1e-12 instead): 0.0 is how the aggregation rules read "this self-teacher is silent about a"."""
    U = [a for a, sp in enumerate(speak) if not sp]
    c = (_lse([log_q[a] for a in U]) - _lse([log_p[a] for a in U])) if U else 0.0
    return [((q - p - c) or 1e-12) if sp else 0.0 for q, p, sp in zip(log_q, log_p, speak)], c


def legend():
    return LEGEND + (LEGEND_RESET if RESET else '') + (LEGEND_PTS if POINTS else '')


HEAD_END = ('DONE IN THE LAST STEPS OF ATTEMPT {j}, WHICH THE ENVIRONMENT ENDED BEFORE THE STEP LIMIT:',
            'DONE IN THE LAST STEPS OF AN EARLIER ATTEMPT THAT THE ENVIRONMENT ENDED BEFORE THE STEP LIMIT:')
TAIL = '\nUse these records when choosing the action.\n\n'
HEAD_REF = ('WHAT YOU DID IN ATTEMPT {j} AT THIS TASK. What the environment returned is not shown. You are now at [{here}].\n',
            'WHAT YOU DID IN YOUR EARLIER ATTEMPTS AT THIS TASK. What the environment returned is not shown. You are now at [{here}].\n')
LEGEND_REF = ('Each line: where you were | what you did. "here" is your current location; '
              '"[<place>: <moves> from here]" is another place with the known way to it from your current location.\n')
HEADS_REF = ('NOT DONE YET IN THE CURRENT ATTEMPT:', 'ALREADY DONE IN THE CURRENT ATTEMPT:')


def one_line(text):
    return ' '.join((text or '').split())


def cut(text, n):
    """The first n characters, with a mark when something was left out."""
    return text if len(text) <= n else text[:n].rstrip() + ' ...'


def records_of(steps, ended, trial=None, valid=None, loc=lambda place: place):
    """One saved attempt -> its records in step order.  steps = the saved steps of the result file; ended = the game
    ended the attempt (not the step limit); valid = per step the game's list of possible actions, when the steps do not
    hold it themselves (older runs); loc = the location of a place key (a key can carry more than the location, e.g.
    a tag of what the place looked like: the last stay is the stay at one location)."""
    out, n = [], len(steps)
    for i, s in enumerate(steps):
        to = steps[i + 1]['state_key'] if i + 1 < n else None
        moved = to is not None and to != s['state_key']
        changed = bool(s.get('world_change')) or moved
        v = s['valid'] if s.get('valid') is not None else (valid[i] if valid is not None else None)
        out.append(dict(trial=trial, i=i, place=s['state_key'], action=s['action'], key=norm(s['action']),
                        cands=sorted({norm(x) for x in s.get('candidates') or ()} - {norm(s['action'])}),
                        reply=one_line(s.get('next_observation')),
                        accepted=changed or not refuses(s.get('next_observation'), s['action']),
                        changed=changed, moved=moved, to=to, end=bool(ended) and i == n - 1,
                        valid=None if v is None else sorted({norm(x) for x in v})))
    pts = {}           # POINTS: what a (place, action) did to the game's score in this attempt, all the times it was done
    for s, r in zip(steps, out):
        pts[(r['place'], r['key'])] = pts.get((r['place'], r['key']), 0) + (s.get('reward') or 0)
    for r in out:
        r['pts'] = pts[(r['place'], r['key'])]
    k = n - 1          # the last stay of an attempt the game ended: back to the step that led to the place of the end
    if n and ended:
        while k > 0 and loc(out[k - 1]['place']) == loc(out[-1]['place']):
            k -= 1
        for r in out[max(k - 1, 0):]:
            r['ends_in'], r['last_reply'] = n - 1 - r['i'], out[-1]['reply']
        for r in out:
            r['to_end'], r['end_reply'] = n - 1 - r['i'], out[-1]['reply']
    return out


def end_dist(r, kind):
    """How many steps after this record the environment ended its attempt, when the block kind writes that on it."""
    if 'ends_in' in r:
        return r['ends_in']
    return r['to_end'] if 'to_end' in r and r['to_end'] <= END_STEPS.get(kind, -1) else None


def ended_pairs(recs_by_trial):
    """(place, action) of the step after which the game ended an earlier attempt."""
    return {(r['place'], r['key']) for recs in recs_by_trial.values() for r in recs if r['end']}


def view(recs, kind, here, done, visited, routes, route_max, first_moves, ended=(), valid_now=None, max_lines=0, done_any=None):
    """What a block says at the place `here`.
    recs        one attempt's records (self-teacher j), or the records of all earlier attempts, oldest first (one block)
    done        {(place, action)} of the current attempt;  visited = the places the current attempt has been at
    routes      {place: [moves]} from `here`;  first_moves(place) = the wordings of the first move of that way
    ended       ended_pairs() of all earlier attempts (kind rec / recfront: those steps are not written)
    valid_now   the game's list at the current step (kind recfront / recall)
    max_lines   one block: at most this many lines, the nearest places first (0 = all)
    done_any    {(place, action)} of every earlier attempt (kinds of FRONT_ANY: what any attempt did is not on the list
                of what was not done)
    -> dict(lists=[todo, did, no] of (where, record), untried=[(where, [actions])], named={actions}, ends=[records])"""
    assert kind in KINDS or kind in REF, kind
    ref, kind = kind in REF, REF.get(kind, kind)    # a reference block: the view of its kind, written by text_ref()
    assert kind not in BY_ANY or done_any is not None, 'this kind needs what every earlier attempt did'
    with_end, with_front = kind in WITH_END, kind in WITH_FRONT
    by_any = done_any if kind in BY_ANY else ()
    ok, todo, did, no = set(), {}, {}, {}
    went_on, every = SURVIVED.get(kind), recs   # every: also the records a kind does not write (what was done is done)
    if went_on:         # to_end is set only on the records of an attempt the environment ended (records_of)
        recs = [r for r in recs if r.get('to_end', went_on) >= went_on]
    for r in recs:      # the latest record of each (place, action); an accepted one is never replaced by a refused one
        pair = (r['place'], r['key'])
        if not with_end and not went_on and kind not in PLAIN and pair in ended:
            continue
        if r['accepted']:
            ok.add(pair)
            no.pop(pair, None)
            (did if pair in done else todo)[pair] = r
        elif pair not in ok:
            no[pair] = r

    def far(place):     # the place is on the block from elsewhere: a known way, short enough, not been there in this attempt
        w = routes.get(place)
        return place != here and bool(w) and len(w) <= route_max and place not in visited

    where = lambda place: 'here' if place == here else f"[{place}: {', then '.join(routes[place])} from here]"  # noqa: E731
    dist = lambda r: len(routes.get(r['place']) or ())  # noqa: E731
    lists = [[r for r in todo.values() if r['place'] == here or (far(r['place']) and r['changed'] and not r['moved'])],
             [r for r in did.values() if r['place'] == here],
             [r for r in no.values() if r['place'] == here]]
    endl = []
    if kind in END_LIST:    # the records at the current place that carry the end of their attempt: a list of their own
        endl = [r for rs in lists for r in rs if r['place'] == here and end_dist(r, kind) is not None]
        lists = [[r for r in rs if not (r['place'] == here and end_dist(r, kind) is not None)] for rs in lists]
    same = []
    if kind in WITH_SAME:   # accepted here, the look and the inventory the same afterwards: off the first list, on a list of their own
        same = [r for r in lists[0] if r['place'] == here and not r['changed']]
        lists[0] = [r for r in lists[0] if not (r['place'] == here and not r['changed'])]
    lists[0].sort(key=dist)      # here first, then the nearest place; the order of the attempt inside a place
    untried = []
    if with_front:
        listed, tried = {}, {}
        for r in every:
            tried.setdefault(r['place'], set()).add(r['key'])
            if r['valid'] is not None:
                listed.setdefault(r['place'], set()).update(r['valid'])
        now = None if valid_now is None else {norm(x) for x in valid_now}
        for place in sorted(listed, key=lambda p: (len(routes.get(p) or ()), p)):
            if place != here and (not far(place) or len(untried) > UNTRIED_PLACES):
                continue
            left = sorted(a for a in listed[place] - tried[place] if (place, a) not in done and (place, a) not in by_any
                          and (place != here or now is None or a in now))
            if left:
                untried.append((place, left[:UNTRIED_HERE if place == here else UNTRIED_ELSE]))
    if kind in WITH_PROP:   # what was an option at a place and was never done there: the saved candidates, not the environment's list
        offered, tried = {}, {}
        for r in every:
            tried.setdefault(r['place'], set()).add(r['key'])
            at = offered.setdefault(r['place'], {})
            for a in r.get('cands') or ():
                at[a] = at.get(a, 0) + 1
        for place in sorted(offered, key=lambda p: (len(routes.get(p) or ()), p)):
            if place != here and (not far(place) or len(untried) > UNTRIED_PLACES):
                continue
            left = sorted((a for a in offered[place] if a not in tried[place] and (place, a) not in done and (place, a) not in by_any),
                          key=lambda a: (-offered[place][a], a))
            if left:
                untried.append((place, left[:UNTRIED_HERE if place == here else UNTRIED_ELSE]))
    if max_lines:       # one block: the farthest lines go first (lists[1], lists[2] hold the current place only)
        keep = max(max_lines - len(lists[1]) - len(lists[2]) - len(same), 0)
        lists[0] = lists[0][:keep]
    named, places = {r['key'] for r in endl} | {r['key'] for r in same}, set()
    for rs in lists:
        for r in rs:
            if r['place'] == here:
                named.add(r['key'])
            else:
                places.add(r['place'])
    for place, acts in untried:
        if place == here:
            named.update(acts)
        else:
            places.add(place)
    for place in places:
        named.update(first_moves(place))
    ends = [r for rs in lists + [endl] for r in rs if end_dist(r, kind) is not None] if with_end else []
    beyond = {}
    if kind in CAND_BEYOND:     # first move of the shortest known way -> the far records that way, the nearest first
        for r in lists[0]:
            if r['place'] != here:
                for m in first_moves(r['place']):
                    beyond.setdefault(m, []).append(r)
    left = {}
    if kind in CAND_LEFT:       # first move of the shortest known way -> what was done there (a place with a known way, been at now or not) and is not done now
        rest = [r for r in todo.values() if r['place'] != here and routes.get(r['place']) and len(routes[r['place']]) <= route_max
                and r['changed'] and not r['moved']]
        for r in sorted(rest, key=dist):
            for m in first_moves(r['place']):
                left.setdefault(m, []).append(r)
        named = named | set(left)       # the self-teacher has something to say about those moves
    return dict(lists=[[(where(r['place']), r) for r in rs] for rs in lists],
                untried=[(where(p), acts) for p, acts in untried], named=named, ends=ends, kind=kind, left=left,
                endl=[(where(r['place']), r) for r in endl], ref=ref, done_here={a for p, a in done if p == here},
                same=[(where(r['place']), r) for r in same],
                any_here={a for p, a in by_any if p == here} if kind == 'recpk' else set(),
                all=list(every) if kind in CAND_EVID else [],
                beyond=beyond, been=set(visited) if kind in CAND_BEYOND + CAND_LEFT else set())


def text(v, here, j=None):
    """The block ('' = nothing to say).  j = the attempt of a self-teacher, None = the one block of all attempts."""
    if v.get('ref'):
        return text_ref(v, here, j)
    head, whose = HEAD_ONE if j is not None else HEAD_ALL
    src = whose
    if v['kind'] in BY_ANY:
        whose = HEAD_ALL[1]
    with_end = v['kind'] in WITH_END

    def line(w, r):
        t = f"- {w} | {r['action']} | {cut(r['reply'], REPLY_CHARS) or '(no reply)'}"
        if POINTS and r.get('pts'):
            t += f" (score {r['pts']:+g})"
        n = end_dist(r, v['kind']) if with_end else None
        if n is not None:
            t += (f" (after this the environment ended attempt {r['trial']})" if n == 0 else
                  f" (the environment ended attempt {r['trial']} {n} step{'s' if n > 1 else ''} after this)")
        return t

    body = [x for h, rs in zip(HEADS, v['lists']) if rs for x in [h] + [line(w, r) for w, r in rs]]
    if v.get('endl'):
        body += [HEAD_END[j is None].format(j=j)] + [line(w, r) for w, r in v['endl']]
    if v.get('same'):
        body += [HEAD_SAME] + [line(w, r) for w, r in v['same']]
    if v['untried']:
        body.append(HEAD_PROP.format(src=src.format(j=j), whose=whose.format(j=j)) if v['kind'] in WITH_PROP else
                    f'LISTED BY THE ENVIRONMENT AS POSSIBLE THERE, AND NOT DONE THERE {whose.format(j=j)}:')
        body += [f"- {w} | {'; '.join(acts)}" for w, acts in v['untried']]
    if not body:
        return ''
    last = sorted({(r['trial'], r['end_reply']) for r in v['ends']})
    last = ''.join(f'The last thing the environment returned in attempt {t}, before it ended that attempt: "{cut(x, LAST_CHARS)}"\n'
                   for t, x in last[-3:])
    return head.format(j=j, here=here) + legend() + '\n'.join(body) + '\n' + last + TAIL


def text_ref(v, here, j=None):
    """The reference block f° of a block (REF): its records without anything the environment returned.  The same actions at
    the same places in the same order; the only grouping is whether the current attempt has done the action here already,
    which the environment of attempt j did not show.  '' when the block has no record (a block that holds only the list
    of what was listed as possible has no reference: the self-teacher that reads f° is then the policy without memory)."""
    rows = [(w, r) for rs in v['lists'] + [v.get('endl') or []] for w, r in rs]
    old = [r['place'] == here and r['key'] in v['done_here'] for _, r in rows]
    groups = ([f"- {w} | {r['action']}" for (w, r), o in zip(rows, old) if not o], [f"- {w} | {r['action']}" for (w, r), o in zip(rows, old) if o])
    body = [x for h, ls in zip(HEADS_REF, groups) if ls for x in [h] + ls]
    if not body:
        return ''
    return HEAD_REF[j is None].format(j=j, here=here) + LEGEND_REF + '\n'.join(body) + '\n' + TAIL


# ---- the records under the candidates (gate probe g10, 12/27; no stream uses it) ---------------------------------------
# The scoring call lists the candidates; aligned() writes, under each candidate, what the view's records say about that
# action AT THE CURRENT PLACE: the same reply, score mark and end mark as its line in text().  A candidate the view has no
# record for at this place is left as it is (the self-teacher is silent about it by `named`, as before).  aligned_head()
# is the block of the form in which the records are written under the candidates only.
ALIGN_TAGS = ('', ' (already done in the current attempt)', ', NOT ACCEPTED')
ALIGN_TODO = ' (not done yet in the current attempt)'
ALIGN_FRONT = '   listed by the environment as possible here, and not done here {whose}'
MARK_CHG, MARK_SAME = ' [after it, what you saw or carried was different]', ' [after it, what you saw and carried was the same]'
ALIGN_NEVER = '   not done at your current location in any earlier attempt'
ALIGN_NOT = '   not done at your current location {whose}'
ALIGN_HEAD_OWN = ('Under a candidate action below: what the environment returned when you did that action at your current location '
                  '{whose}, and whether what you saw or carried was different after it. "NOT ACCEPTED": the environment did not '
                  'accept the action. "not done at your current location {whose}": you did not do that action there {whose}.\n')
ALIGN_HEAD_CAND = ('Under a candidate action below: what the environment returned when you did that action at your current location '
                   '{whose}, and whether what you saw or carried was different after it. "NOT ACCEPTED": the environment did not '
                   'accept the action. "not done at your current location in any earlier attempt": no attempt has done that action there.\n')
ALIGN_HEAD = ('Under a candidate action below: what the environment returned when you did that action at your current location '
              '{whose}. "NOT ACCEPTED": the environment did not accept the action.\n')


EVID_STOP = frozenset('the a an to with at in on from about for of into onto and up down out off through under over all it them my your this that'.split())
EVID_CHARS, EVID_LINES = 120, 2
EVID_HEAD = ('Under an action you did not do there {whose}: what the environment returned for the same action at another place and for actions '
             'about the same things ("about ..."), whether the environment named a thing that no action was about, and how often the same kind '
             'of action changed what you saw or carried.\n')


def around(text, w, n):
    """The words around the first mention of the word `w` in `text`, about `n` characters."""
    m = re.search(rf'\b{re.escape(w)}\b', text, re.I)
    if not m or len(text) <= n:
        return cut(text, n)
    a = max(0, m.start() - n // 2)
    b = min(len(text), a + n)
    a = max(0, b - n)
    return ('... ' if a else '') + text[a:b].strip() + (' ...' if b < len(text) else '')


def evidence(recs, here, key):
    """Kind recpe: the lines under a candidate (normalised action `key`) that the records `recs` do not hold at the place
    `here` - what those records say that bears on it.  By rule from the records; no judgment.  -> [lines]"""
    words = key.split()
    if len(words) < 2:          # a move or a bare verb: the same word at another place says nothing about this place
        return []

    def said(r):
        if not r['accepted']:
            return f"NOT ACCEPTED: {cut(r['reply'], EVID_CHARS) or '(no reply)'}"
        return (cut(r['reply'], EVID_CHARS) or '(no reply)') + (MARK_CHG if r['changed'] else MARK_SAME)

    one = len({r['trial'] for r in recs}) == 1
    out = []
    same = [r for r in recs if r['key'] == key and r['place'] != here]
    if same:
        r = same[-1]
        out.append(f"   the same action in attempt {r['trial']} at [{r['place']}]: {said(r)}")
    things = [w for w in dict.fromkeys(words[1:]) if w not in EVID_STOP and len(w) > 1]
    acted, shown = {}, {}
    for r in recs:
        for w in things:
            pat = rf'\b{re.escape(w)}\b'
            if re.search(pat, r['key']):
                if r['key'] != key:
                    rank = (r['place'] == here, not r['accepted'], r['trial'], r['i'])
                    k = (w, r['place'], r['key'])
                    if k not in acted or rank > acted[k][0]:
                        acted[k] = (rank, w, r)                 # the latest record of that (place, action)
            elif (r['to'] == here if r['moved'] else r['place'] == here) and re.search(pat, r['reply'].lower()):
                shown[w] = r                                    # the latest text of the current place that names it
    did = {w for w in things if any(re.search(rf'\b{re.escape(w)}\b', r['key']) for r in recs)}
    ranked, picked = sorted(acted.values(), key=lambda x: x[0], reverse=True), []
    for x in ranked:            # one record for each thing first, then the next ones in rank order
        if len(picked) < EVID_LINES and x[1] not in {y[1] for y in picked}:
            picked.append(x)
    for x in ranked:
        if len(picked) < EVID_LINES and not any(x is y for y in picked):
            picked.append(x)
    for _, w, r in picked:
        at = 'here' if r['place'] == here else f"at [{r['place']}]"
        out.append(f"   about \"{w}\", in attempt {r['trial']} {at}: {r['action']} | {said(r)}")
    for w in things:
        if w in shown and w not in did and len(out) < 1 + EVID_LINES:
            r = shown[w]
            none = f"in attempt {r['trial']}" if one else 'in your earlier attempts'
            out.append(f"   about \"{w}\": in attempt {r['trial']} the environment named it here (\"{around(r['reply'], w, EVID_CHARS)}\"); "
                       f"no action {none} was about it")
    kind = [r for r in recs if r['key'].split()[:1] == words[:1]]
    if kind:
        n, m = len(kind), sum(bool(r['changed']) for r in kind)
        who = f"in attempt {kind[0]['trial']}" if one else 'in your earlier attempts'
        out.append(f"   \"{words[0]} ...\" {who}: done {n} time{'s' if n > 1 else ''}, {m} of them changed what you saw or carried")
    return out


MARK_TO = ' [after it, you were at [{to}], where the current attempt has {been}]'
BEEN = {True: 'been already', False: 'not been yet'}
BEYOND = '   beyond it, at places the current attempt has not been at yet, you did {whose}: '
BEYOND_N, BEYOND_CHARS = 3, 70
BEYOND_HEAD = ('Under a move: the place it took you to {whose}, and ("beyond it") what you did {whose} at places further that way that the current '
               'attempt has not been at yet and that changed what you saw or carried.\n')
MARK_AT = ' [after it, you were at [{to}]{rest}]'
AT_NEW = ', where the current attempt has not been yet'
AT_NONE = '; the current attempt has been there, and it is not the way to anything you did {whose} that the current attempt has not done yet'
LEFT = '   beyond it, you did {whose} what the current attempt has not done yet: '
LEFT_HEAD = ('Under a move: the place it took you to {whose}; "beyond it" = what you did {whose} at that place or further that way that changed what '
             'you saw or carried and that the current attempt has not done yet.\n')


def aligned(v, here, candidates, j=None):
    whose = (HEAD_ALL if j is None or v['kind'] in FRONT_ANY else HEAD_ONE)[1].format(j=j)
    with_end, notes = v['kind'] in WITH_END, {}
    for w, r in [x for rs in v['lists'] for x in rs] + list(v.get('endl') or []) + list(v.get('same') or []):
        if w != 'here':
            continue
        tag = ALIGN_TAGS[2 if not r['accepted'] else 1 if r['key'] in v['done_here'] else 0]   # the list its line is on in text()
        if not tag and v['kind'] in CAND_TODO:
            tag = ALIGN_TODO
        t = f"   in attempt {r['trial']} here{tag}: {cut(r['reply'], REPLY_CHARS) or '(no reply)'}"
        if v['kind'] in CAND_BEYOND and r['accepted'] and r['moved']:
            t += MARK_TO.format(to=r['to'], been=BEEN[r['to'] in v['been']])
        elif v['kind'] in CAND_LEFT and r['accepted'] and r['moved']:
            t += MARK_AT.format(to=r['to'], rest=AT_NEW if r['to'] not in v['been'] else '' if r['key'] in v['left'] else AT_NONE.format(whose=whose))
        elif v['kind'] in WITH_CAND and r['accepted']:
            t += MARK_CHG if r['changed'] else MARK_SAME
        if POINTS and r.get('pts'):
            t += f" (score {r['pts']:+g})"
        n = end_dist(r, v['kind']) if with_end else None
        if n is not None:
            t += (f" (after this the environment ended attempt {r['trial']})" if n == 0 else
                  f" (the environment ended attempt {r['trial']} {n} step{'s' if n > 1 else ''} after this)")
        notes.setdefault(r['key'], []).append(t)
    for w, acts in v['untried']:
        if w == 'here':
            for a in acts:
                notes.setdefault(a, []).append(ALIGN_FRONT.format(whose=whose))
    if v['kind'] in WITH_CAND:      # a candidate without a record here: said so (of the candidates only; no list of possible actions is read)
        own = v['kind'] in CAND_OWN
        for c in candidates:
            k = norm(c)
            if k not in notes and k not in v['done_here'] and (own or k not in v['any_here']):
                notes[k] = [ALIGN_NOT.format(whose=whose) if own else ALIGN_NEVER]
                if v['kind'] in CAND_EVID:
                    notes[k] += evidence(v['all'], here, k)
    for k, rs in (v.get('beyond') or {}).items():       # a candidate that is the first move toward far records
        items = '; '.join(f"[{r['place']}] {r['action']} | {cut(r['reply'], BEYOND_CHARS) or '(no reply)'}" for r in rs[:BEYOND_N])
        more = f' (and {len(rs) - BEYOND_N} more)' if len(rs) > BEYOND_N else ''
        notes.setdefault(k, []).append(BEYOND.format(whose=whose) + items + more)
    for k, rs in (v.get('left') or {}).items():         # a candidate that is the first move toward what is left
        items = '; '.join(f"[{r['place']}] {r['action']} | {cut(r['reply'], BEYOND_CHARS) or '(no reply)'}" for r in rs[:BEYOND_N])
        more = f' (and {len(rs) - BEYOND_N} more)' if len(rs) > BEYOND_N else ''
        notes.setdefault(k, []).append(LEFT.format(whose=whose) + items + more)
    return [c + ''.join('\n' + t for t in notes.get(norm(c), ())) for c in candidates]


def aligned_head(v, here, j=None):
    head, whose = HEAD_ONE if j is not None else HEAD_ALL
    return (head.format(j=j, here=here) + (ALIGN_HEAD_OWN if v['kind'] in CAND_OWN else ALIGN_HEAD_CAND if v['kind'] in WITH_CAND else ALIGN_HEAD).format(whose=whose.format(j=j))
            + (EVID_HEAD.format(whose=whose.format(j=j)) if v['kind'] in CAND_EVID else '')
            + (BEYOND_HEAD.format(whose=whose.format(j=j)) if v['kind'] in CAND_BEYOND else '')
            + (LEFT_HEAD.format(whose=whose.format(j=j)) if v['kind'] in CAND_LEFT else '')
            + (LEGEND_RESET if v['kind'] in CAND_TODO else '') + (LEGEND_PTS if POINTS else '') + TAIL)


HEAD_MANY = 'WHAT THE ENVIRONMENT DID IN YOUR EARLIER ATTEMPTS AT THIS TASK, attempt by attempt. You are now at [{here}].\n'


def aligned_many(items, here, candidates, budget, lists):
    """jr_rel.py JR_FCAND with JR_STALL + JR_STCAT: the request of the one self-teacher that reads every attempt, for a kind
    of WITH_CAND.  Under a candidate: the record lines of every attempt, oldest first, each line as attempt j's own
    self-teacher reads it (aligned()); a candidate that no attempt has a record of at the current place, and that the
    current attempt has not done there, gets the one line ALIGN_NEVER.  lists: the attempts' own blocks before the
    candidates as well (text_many), else the header alone.  FIFO as text_many: the attempts are taken from the latest
    back until `budget` characters are used (the latest one always); what an attempt costs is what it writes.
    items = [(j, view of attempt j)], oldest first.
    -> (block, the candidates as written, attempts written, attempts that had something to say)"""
    assert items and all(v['kind'] in WITH_CAND for _, v in items)
    keys = [norm(c) for c in candidates]
    reset = LEGEND_RESET if items[0][1]['kind'] in CAND_TODO else ''
    evid = items[0][1]['kind'] in CAND_EVID
    if evid:
        reset = EVID_HEAD.format(whose=HEAD_ALL[1]) + reset
        pooled = [r for _, v in items for r in v['all']]
    if items[0][1]['kind'] in CAND_BEYOND:
        reset = BEYOND_HEAD.format(whose=HEAD_ALL[1]) + reset
    if items[0][1]['kind'] in CAND_LEFT:
        reset = LEFT_HEAD.format(whose=HEAD_ALL[1]) + reset
    parts, did_here = [], set()
    for j, v in items:
        did_here |= {r['key'] for rs in v['lists'] for w, r in rs if w == 'here'}
        rows = [[ln for ln in x.split('\n')[1:] if ln.startswith(f'   in attempt {j} here') or ln.startswith('   beyond it')] for x in aligned(v, here, candidates, j)]
        body = text(v, here, j) if lists else ''
        if body or any(rows):
            parts.append((j, v, rows, len(body) + sum(len(ln) + 1 for r_ in rows for ln in r_)))
    if not parts:
        return '', tuple(candidates), 0, 0
    n = used = 0
    for part in reversed(parts):
        if n and used + part[3] > budget:
            break
        n, used = n + 1, used + part[3]
    kept = parts[-n:]
    done_here = items[-1][1]['done_here']
    out = []
    for i, c in enumerate(candidates):
        under = [ln for _, _, rows, _ in kept for ln in rows[i]]
        if keys[i] not in did_here and keys[i] not in done_here:
            under = [ALIGN_NEVER] + (evidence(pooled, here, keys[i]) if evid else []) + [ln for ln in under if ln.startswith('   beyond it')]
        out.append(c + ''.join('\n' + ln for ln in under))
    if lists:
        block = text_many([(j, v) for j, v, _, _ in kept], here, 10 ** 9)[0]
        if not block:       # no attempt has a list to write here: the header of the other form
            lists = False
        else:
            block = block[:len(block) - len(TAIL)] + '\n' + ALIGN_HEAD_CAND.format(whose=HEAD_ALL[1]) + reset + TAIL
    if not lists:
        block = HEAD_MANY.format(here=here) + ALIGN_HEAD_CAND.format(whose=HEAD_ALL[1]) + reset + TAIL
    return block, tuple(out), n, len(parts)


def text_many(items, here, budget):
    """The one block of a self-teacher that reads every attempt's own block, not merged: "all f_j in one context" read
    literally (text(v, here, None) is the other one-block reader: one table, the latest record of each (place, action)).
    items = [(j, view of attempt j)], oldest first.  Each attempt's part is the body of the block its own self-teacher
    reads.  The context is finite: the attempts are taken from the latest back until `budget` characters are used (the
    latest one always), and written oldest first.  -> (block, attempts written, attempts that had something to say)"""
    bodies = []
    for j, v in items:
        t = text(v, here, j)
        if t:
            pre = HEAD_ONE[0].format(j=j, here=here) + legend()
            assert t.startswith(pre) and t.endswith(TAIL), 'text() changed its frame'
            bodies.append(f'ATTEMPT {j}:\n' + t[len(pre):len(t) - len(TAIL)])
    if not bodies:
        return '', 0, 0
    n = used = 0
    for b in reversed(bodies):
        if n and used + len(b) > budget:
            break
        n, used = n + 1, used + len(b)
    return HEAD_MANY.format(here=here) + legend() + '\n'.join(bodies[-n:]) + TAIL, n, len(bodies)


def draw_orders(js, m, rng):
    """min(m, n!) different orders of the attempts js, drawn without replacement (jr_rel.py JR_ORDER; the gate form
    '<kind>+p<M>').  rng: a random.Random of its own - the global generator is not touched."""
    js = list(js)
    n = len(js)
    if n <= 4:
        return rng.sample(list(itertools.permutations(js)), min(m, math.factorial(n)))
    out = []
    while len(out) < m:
        o = tuple(rng.sample(js, n))
        if o not in out:
            out.append(o)
    return out


def more_candidates(recs_by_trial, here, done, visited, routes, first_moves, taken, n_here, n_way, route_max, same=lambda key: {key},
                    stayed=None):
    """Candidates by rule from the records, added after pi_1's proposals (jr_rel.py JR_PROP=rec2, 12/31).  No call, no
    score, nothing from the game's list of possible actions; f and the scoring are untouched.
    here   for each earlier attempt, the latest first: the FIRST action in that attempt's own order at the current place
           that changed something (what you see, what you carry, or the place) and that the current attempt has not done
           here yet.  That one action only: what the attempt did later at the place may have needed it first (the rule
           of 12/28, JR_PROP=rule, took the latest attempt's accepted records in a row: on the saved 50-episode runs 26%
           (zork1) / 11% (library) of what it added was possible at that moment).  A move to a place the current
           attempt has already been at counts as done (the same move under another wording is the usual case).  An
           attempt whose next action is already a candidate - for a move: under any recorded wording, same(action) -
           adds nothing.  At most n_here.
    way    for the n_way nearest places the current attempt has not been at (a known way of at most route_max moves),
           where an earlier attempt did something that changed what you see or carry: the first move of the shortest
           known way, unless a wording of that move is already a candidate.  These are the places the first list of a
           block shows from elsewhere (view(): far()).
    recs_by_trial {j: records_of()};  done = {(place, action)} of the current attempt;  routes = {place: [moves]} from
    `here`;  first_moves(place) = the wordings of the first move of that way;  taken = the candidates so far (norm);
    same(action) = the recorded wordings of that move from `here` (jr_rel.py JR_ALIAS; default: the action itself).
    stayed  None: the rule of JR_PROP=rec2, as it ran on 12/31.  A set (JR_PROP=rec3): the (place, action) pairs of the
            current attempt after which the agent was still at that place; three more conditions then hold.  They come
            from the executed additions of the first rec2 runs (zork1, 9 episodes: 24 added first moves executed, 5 of
            them led anywhere - "climb through window" before the window was open once an episode, "up" 14 times in a
            row in one episode; library: "give attendant key" added and refused once an episode):
            here  an action is added only if its LATEST execution at this place, over the earlier attempts, changed
                  something (the attempt's next action in its own order is looked for among those).
            way   a first move the current attempt has already made here without leaving the place is not added again;
                  and it is added only if some earlier attempt made that move here when every action it had done here
                  before the move that changed what you see or carry is already done here in the current attempt (or
                  if no record holds the move at this place).  The n_way first moves that pass are added (rec2 looks at
                  the n_way nearest places only).
    -> [(action, 'here' | 'way')], in that order, none of them in `taken`."""
    taken, out, seen = set(taken), [], set()
    fix = stayed is not None
    last = {}
    if fix:
        for j in sorted(recs_by_trial):
            for r in recs_by_trial[j]:
                if r['place'] == here:
                    last[r['key']] = r['changed']
    for j in sorted(recs_by_trial, reverse=True):
        nxt = next((r for r in recs_by_trial[j] if r['place'] == here and r['changed'] and (here, r['key']) not in done
                    and not (r['moved'] and r['to'] in visited) and last.get(r['key'], True)), None)
        if nxt is None or nxt['key'] in seen:
            continue
        seen.add(nxt['key'])
        if not ((same(nxt['key']) if nxt['moved'] else set()) | {nxt['key']}) & taken and sum(1 for _, src in out if src == 'here') < n_here:
            taken.add(nxt['key'])
            out.append((nxt['action'], 'here'))
    far = {}
    for recs in recs_by_trial.values():
        for r in recs:
            p = r['place']
            if p != here and p not in visited and r['changed'] and not r['moved'] and (p, r['key']) not in done:
                w = routes.get(p)
                if w and len(w) <= route_max:
                    far[p] = len(w)
    order = sorted(far, key=lambda p: (far[p], p))
    for p in (order if fix else order[:n_way]):
        if first_moves(p) & taken:
            continue
        if fix:
            keys = set(same(norm(routes[p][0]))) | {norm(routes[p][0])}
            if sum(1 for _, src in out if src == 'way') >= n_way or any((here, k) in stayed for k in keys) \
                    or not move_in_order(recs_by_trial, here, keys, done):
                continue
        taken.add(norm(routes[p][0]))
        out.append((routes[p][0], 'way'))
    return out


def move_in_order(recs_by_trial, here, keys, done):
    """more_candidates(stayed=...): True if some earlier attempt made the move (any of its wordings, `keys`) at `here` when
    every action it had done at `here` before that move that changed what you see or carry is in `done` (the current
    attempt has done it here); True too if no record holds the move at `here`."""
    found = False
    for recs in recs_by_trial.values():
        pending = False
        for r in recs:
            if r['place'] != here:
                continue
            if r['moved'] and r['key'] in keys:
                found = True
                if not pending:
                    return True
            elif r['changed'] and not r['moved'] and (here, r['key']) not in done:
                pending = True
    return not found


def check(v, done, here):
    """The invariants of specification_inject_logratio.md appendix D that apply to a block (4-6)."""
    todo, did, no = ([(r['place'], r['key']) for _, r in rs] for rs in v['lists'])
    end = [(r['place'], r['key']) for _, r in v.get('endl', ())]
    same = [(r['place'], r['key']) for _, r in v.get('same', ())]
    assert all(p[0] == here and p not in done for p in same) and not set(same) & set(todo + did + no + end), 'the list of what changed nothing'
    assert len(set(todo + did + no + end)) == len(todo + did + no + end), 'one (place, action) on two lists'
    assert all(p[0] == here for p in end), 'another place on the fourth list'
    assert not any(p in done for p in todo), 'an action already done on the first list'
    assert all(p in done for p in did), 'an action not done yet on the second list'
    assert all(p[0] == here for p in did + no), 'another place on the second or third list'
    assert all(re.fullmatch(r'here|\[.+: .+ from here\]', w) for rs in v['lists'] for w, _ in rs)
