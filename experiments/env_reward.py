"""Reward from what the environment showed (specification_env_reward.md, appendix C). Pure functions, no LLM.

  f   = every record (place, action, response) of the earlier trials            f_block
  f°  = the current candidates that an earlier trial already tried, response hidden   f0_block
  r_env(a) = log pi(a|s,f) - log pi(a|s,f°),  pi_new ∝ pi(a|s) exp(beta r_env)      new_policy
"""
import math

RECORDS_BLOCK = """RECORDS FROM YOUR PREVIOUS ATTEMPTS AT THIS TASK.
Each line: where you were | what you did | what the environment returned
{lines}

Use these records when choosing the action.

"""
HIDDEN = '(response not shown)'
MAX_RESPONSE_CHARS = 300
RULES = ('self_teacher', 'env_reward', 'penalty', 'value', 'value_cap')  # value_cap: value, never a bonus
# rule value (GUIDE_ERV.md): v(a) = log P(Yes) - log P(No) of this question after the same context and the records f,
# asked for each candidate that an earlier trial tried; an untried candidate gets no reward (nothing was shown).
VALUE_TAIL = '''CANDIDATE ACTION: {action}

Will doing this action now bring you closer to the goal? Answer Yes or No only.'''


def norm(text):
    return ' '.join((text or '').lower().split())


def _line(place, action, response):
    return f"- {place} | {action} | {' '.join(response.split())[:MAX_RESPONSE_CHARS]}"


def f_block(records):
    """f: every record of the earlier trials, oldest first. records = [(place, action, response)]."""
    return RECORDS_BLOCK.format(lines='\n'.join(_line(*r) for r in records)) if records else ''


def select_records(records, candidates, place, limit):
    """The records that fit in `limit` characters of the block, in their order: first those of the current candidates
    (any place), then those of the current place, then the others; the most recent first within each. All of them when
    they fit. Which candidates count as tried is decided on all records, not on this selection."""
    if limit is None or len(f_block(records)) <= limit:
        return list(records)
    wanted = {norm(a) for a in candidates}
    rank = lambda i: (0 if norm(records[i][1]) in wanted else 1 if records[i][0] == place else 2, -i)  # noqa: E731
    left, keep = limit - len(RECORDS_BLOCK), []
    for i in sorted(range(len(records)), key=rank):
        n = len(_line(*records[i])) + 1
        if n > left:
            break
        left -= n
        keep.append(i)
    return [records[i] for i in sorted(keep)]


def f0_block(records, candidates):
    """f°: one line per current candidate that an earlier trial tried (its first record), response hidden.
    Returns (block, tried); tried[i] = candidate i is in the list. Empty list -> ''."""
    wanted, first = {norm(a) for a in candidates}, {}
    for place, action, _ in records:
        if norm(action) in wanted:
            first.setdefault(norm(action), (place, action))
    block = RECORDS_BLOCK.format(lines='\n'.join(_line(p, a, HIDDEN) for p, a in first.values())) if first else ''
    return block, [norm(a) in first for a in candidates]


def log_normalize(x):
    m = max(x)
    z = m + math.log(sum(math.exp(v - m) for v in x))
    return [v - z for v in x]


def yes_no(top):
    """log P(Yes) - log P(No) from the first token's [(token, logprob)]; a missing side gets the lowest logprob - 1."""
    floor = min(l for _, l in top) - 1
    side = []
    for word in ('yes', 'no'):
        x = [l for t, l in top if t.strip().lower() == word]
        side.append(math.log(sum(math.exp(l) for l in x)) if x else floor)
    return side[0] - side[1]


def new_policy(rule, log_p, log_f, log_f0, tried, beta=1.0, c=0.0, v=None):
    """log pi_new over the candidates. log_p / log_f / log_f0 = log pi(a|s), log pi(a|s,f), log pi(a|s,f°);
    v (rule value) = yes_no per candidate, None for the untried ones."""
    if rule == 'self_teacher':
        return list(log_f)
    if rule == 'env_reward':
        return log_normalize([p + beta * (q - q0) for p, q, q0 in zip(log_p, log_f, log_f0)])
    if rule == 'penalty':
        return log_normalize([q - c * t for q, t in zip(log_f, tried)])
    if rule == 'value':
        return log_normalize([q + (beta * x - c if t else 0.0) for q, t, x in zip(log_f, tried, v)])
    if rule == 'value_cap':
        return log_normalize([q + (min(beta * x - c, 0.0) if t else 0.0) for q, t, x in zip(log_f, tried, v)])
    raise ValueError(rule)
