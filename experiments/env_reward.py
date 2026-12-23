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
RULES = ('self_teacher', 'env_reward', 'penalty')


def norm(text):
    return ' '.join((text or '').lower().split())


def _line(place, action, response):
    return f"- {place} | {action} | {' '.join(response.split())[:MAX_RESPONSE_CHARS]}"


def f_block(records):
    """f: every record of the earlier trials, oldest first. records = [(place, action, response)]."""
    return RECORDS_BLOCK.format(lines='\n'.join(_line(*r) for r in records)) if records else ''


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


def new_policy(rule, log_p, log_f, log_f0, tried, beta=1.0, c=0.0):
    """log pi_new over the candidates. log_p / log_f / log_f0 = log pi(a|s), log pi(a|s,f), log pi(a|s,f°)."""
    if rule == 'self_teacher':
        return list(log_f)
    if rule == 'env_reward':
        return log_normalize([p + beta * (q - q0) for p, q, q0 in zip(log_p, log_f, log_f0)])
    if rule == 'penalty':
        return log_normalize([q - c * t for q, t in zip(log_f, tried)])
    raise ValueError(rule)
