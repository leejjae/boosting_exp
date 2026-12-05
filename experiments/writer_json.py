"""Reading the skill writer's JSON (both benchmarks). Only how the answer is read changes, never what it says.

In the R_k runs 4% of WebArena and 0.3% of ALFWorld trials lost every skill of a writer call: the model wrote
Python escapes such as \\xa0 copied from the page (invalid in JSON), an unescaped quote, or the answer hit the
4096-token cap and was cut. parse_skills tries, in order:
  ok       json.loads (control characters inside strings allowed)
  escape   the same after doubling every backslash that does not start a JSON escape
  salvage  the complete objects of the skills list one by one, skipping an object that cannot be read
           (a cut answer keeps the objects written before the cut)
Every object still goes through the writer's validate() (evidence must be records of E_k).
"""
import json
import re

WRITER_MAX_TOKENS = 8192  # was 4096; prompt (<= ~14.5k chars) + 8192 stays inside max-model-len 16384
_BAD_ESCAPE = re.compile(r'\\(?!["\\/bfnrtu])')
_OBJ_START = re.compile(r'\{')
_DEC = json.JSONDecoder(strict=False)


def _clean(raw):
    text = re.sub(r'<think>.*?</think>', '', raw or '', flags=re.S).strip()
    return re.sub(r'^```(?:json)?\s*|\s*```\s*$', '', text)


def _items(obj):
    if isinstance(obj, dict) and isinstance(obj.get('skills'), list):
        return obj['skills']
    if isinstance(obj, list):
        return obj
    return None


def _whole(text):
    for cand in (text, (re.search(r'\{.*\}', text, re.S) or [None])[0], (re.search(r'\[.*\]', text, re.S) or [None])[0]):
        if not cand:
            continue
        try:
            got = _items(_DEC.decode(cand))
        except (json.JSONDecodeError, TypeError):
            continue
        if got is not None:
            return got
    return None


def _salvage(text):
    m = re.search(r'"skills"\s*:\s*\[', text) or re.search(r'\[', text)
    if not m:
        return None
    pos, out = m.end(), []
    while True:
        s = _OBJ_START.search(text, pos)
        if not s:
            break
        try:
            obj, end = _DEC.raw_decode(text, s.start())
        except json.JSONDecodeError:
            pos = s.start() + 1  # unreadable or cut object: try the next '{'
            continue
        if isinstance(obj, dict):
            out.append(obj)
        pos = end
    return out or None


def parse_skills(raw):
    """-> (list of skill objects or None, mode: 'ok' | 'escape' | 'salvage' | 'fail')"""
    text = _clean(raw)
    got = _whole(text)
    if got is not None:
        return got, 'ok'
    fixed = _BAD_ESCAPE.sub(r'\\\\', text)
    got = _whole(fixed)
    if got is not None:
        return got, 'escape'
    got = _salvage(fixed)
    if got is not None:
        return got, 'salvage'
    return None, 'fail'
