"""Records of the earlier trials -> actions to add to the candidates, and the text that each teacher q_j reads.
Pure functions, no LLM (specification_inject_logratio.md, appendix C)."""
import re

MAX_ADDED = 4               # 5 proposals + 4 = 9 candidates: the candidate number must stay one token
MAX_RESPONSE_CHARS = 300
LOOKS = ('look', 'examine', 'read', 'inventory')
REFUSAL = frozenset("""no not cannot must already unknown ambiguous unable invalid can't don't doesn't didn't isn't aren't
wasn't won't couldn't haven't hasn't""".split())


def norm(text):
    return ' '.join((text or '').lower().split())


def words(*texts):
    return frozenset(re.findall(r'[a-z0-9]+', ' '.join(norm(t) for t in texts)))


def tokens(text):
    return set(re.findall(r"[a-z0-9']+", norm(text).replace('\u2019', "'")))


def refuses(response, action):
    """The response says no. A word that is already in the command does not count ('focus on unknown substance')."""
    return norm(response).startswith('nothing happens') or bool((tokens(response) & REFUSAL) - tokens(action))


def make_records(steps, max_steps=50):
    """One finished trial -> its records, in order. steps = the saved steps of the result file."""
    out = []
    for i, s in enumerate(steps):
        after = steps[i + 1] if i + 1 < len(steps) else None
        same = after is None or (s['location'], s['inventory']) == (after['location'], after['inventory'])
        out.append(dict(place=s['state_key'], action=s['action'], key=norm(s['action']),
                        response=' '.join((s['next_observation'] or '').split()),
                        accepted=not (same and refuses(s['next_observation'], s['action'])),
                        seen=words(s['location'], s['inventory'], s['observation']),
                        ended=after is None and len(steps) < max_steps))
    return out


def ended_actions(trials):
    """Actions after which an earlier trial ended before the step limit."""
    return {r['key'] for rec in trials for r in rec if r['ended']}


def added_candidates(trials, first, place, seen, done, proposals, m=MAX_ADDED):
    """At most m actions to add after the proposals.
    trials     records of trials 1..k, oldest first
    first      what the present rule picks (memory_candidates with a large m), in its order
    place      the current place;  seen = words(look, inventory, observation) of the current screen
    done       normalized actions already done at this place in this trial"""
    ended, latest = ended_actions(trials), {}
    for j, rec in enumerate(trials):
        for i, r in enumerate(rec):
            if r['place'] == place and r['accepted']:
                latest[r['key']] = (-j, i, r)
    fill = [r['action'] for _, _, r in sorted(latest.values(), key=lambda x: x[:2])
            if words(r['action']) & r['seen'] <= seen]
    out, taken = [], {norm(a) for a in proposals} | set(done) | ended
    for a in list(first) + fill:
        if norm(a) not in taken and norm(a).split(' ')[0] not in LOOKS and len(out) < m:
            out.append(a)
            taken.add(norm(a))
    return out


HEADS = ('ACCEPTED, and not done yet in the current attempt:',
         'ACCEPTED, and already done in the current attempt:',
         'NOT ACCEPTED:')
BLOCK = """WHAT THE ENVIRONMENT DID IN ATTEMPT {k} AT THIS TASK.
Each line: where you were | what you did | what the environment returned
{body}

Use these records when choosing the action.

"""


def teacher_lists(rec, ended, done_pairs):
    """Trial j's records in three lists. done_pairs = {(place, normalized action)} of the current trial."""
    todo, did, no, ok = {}, {}, {}, set()
    for r in rec:
        pair = (r['place'], r['key'])
        if r['key'] in ended:
            continue
        if r['accepted']:
            ok.add(pair)
            no.pop(pair, None)
            (did if pair in done_pairs else todo)[pair] = r
        elif pair not in ok:
            no[pair] = r
    return [list(x.values()) for x in (todo, did, no)]


def teacher_block(j, lists):
    """f_j as q_j reads it ('' = nothing to say: r_j = 0 and the model is not called)."""
    body = [line for head, rs in zip(HEADS, lists) if rs
            for line in [head] + [f"- {r['place']} | {r['action']} | {r['response'][:MAX_RESPONSE_CHARS]}" for r in rs]]
    return BLOCK.format(k=j, body='\n'.join(body)) if body else ''


def new_scores(log_p, log_q, beta=1.0):
    """log pi_{k+1} up to a constant. log_q = one list per earlier trial, None where f_j had nothing to say."""
    R = [sum(q[a] - log_p[a] for q in log_q if q is not None) for a in range(len(log_p))]
    return [p + beta * x for p, x in zip(log_p, R)], R
