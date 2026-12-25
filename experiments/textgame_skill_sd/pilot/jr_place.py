"""Where does a fact hold?  Shared by jr_rel.py (JR_EXACT=1), jr_exact_prep.py and k40_tagcheck.py.  No LLM, no reward.

A fact cites an evidence record: one step (place, action, reply) and up to W follow-up steps, which can be at other
places.  The repo files the fact under the place of the record's FIRST step.  Here the fact is attributed to ONE step
of its own record:
  1. the step whose action string the sentence names (whole words; looked for before the claim first, i.e. before
     the last " leads to " / " gives " / " results in " / " here ", so that a direction inside a room name such as
     "East of Chasm" is not taken for an action; the action named last; the longer string when two end at the same
     position; when the same string was taken at several steps, the n-th of them if it is named n times);
  2. if the sentence names none of them: the step whose reply shares the most words with the sentence (the earlier
     step on a tie).
and it is filed under
  - the place where that step's action was taken      (no_effect, sequence)
  - the place reached by that step                    (present: after a move the reply describes the room entered)."""
import re

norm = lambda a: re.sub(r'\s+', ' ', str(a).lower().strip())
_WORD = re.compile(r'[a-z]+')
_SEP = re.compile(r' leads to | gives | results in | here ')


def desc_key(name, look, last=None):
    """JR_DESC: "<name> #<tag>", tag = 3 hex characters of the first eight words of the room description (the second
    non-empty line of the look text).  No description (dark, game over): the key the same room had just before, else the name."""
    import hashlib
    lines = [x.strip() for x in (look or '').split('\n') if x.strip()]
    if len(lines) >= 2:
        return f"{name} #{hashlib.md5(' '.join(norm(lines[1]).split()[:8]).encode()).hexdigest()[:3]}"
    return last if last and last.rsplit(' #', 1)[0] == name else name


def _words(text):
    return {w for w in _WORD.findall(norm(text)) if len(w) > 2}


def step_of(text, steps):
    """steps: [(place, action, place after, reply)] of the record and its follow-up steps.  Index of the step the
    sentence is about."""
    t = norm(text)
    cuts = [m.start() for m in _SEP.finditer(t)]
    heads = [t[:cuts[-1]]] if cuts else ([t[:t.rfind('->')]] if '->' in t else [])
    for part in heads + [t]:    # the part before the claim first ("after A, B" of "after A, B leads to C"), then the whole sentence
        named = {}
        for _, a, _, _ in steps:
            a = norm(a)
            if a and a not in named:
                ends = [m.end() for m in re.finditer(r'(?<![a-z0-9])' + re.escape(a) + r'(?![a-z0-9])', part)]
                if ends:
                    named[a] = (ends[-1], len(a), len(ends))
        if named:
            a = max(named, key=lambda k: named[k][:2])
            same = [i for i, (_, b, _, _) in enumerate(steps) if norm(b) == a]
            return same[min(named[a][2], len(same)) - 1]   # named twice and taken twice: the second of those steps
    w = _words(t)
    over = [len(w & _words(r)) for (_, _, _, r) in steps]
    return max(range(len(steps)), key=lambda i: (over[i], -i))


def place_of(fact_type, text, steps):
    i = step_of(text, steps)
    return steps[i][2] if fact_type == 'present' else steps[i][0]


def about(fact_type, text, steps):
    """(place, action): where the fact holds, and the action it is about (None for a `present` fact)."""
    i = step_of(text, steps)
    return (steps[i][2], None) if fact_type == 'present' else (steps[i][0], norm(steps[i][1]))


def steps_of(record):
    """The (place, action, place after, reply) list of a record that carries `after` and, on each follow-up step,
    `key` and `after` (added by jr_rel.py / jr_exact_prep.py)."""
    return [(record['key'], record['action'], record['after'], record['delta'])] + \
           [(f['key'], f['action'], f['after'], f['delta']) for f in record.get('follow') or []]
