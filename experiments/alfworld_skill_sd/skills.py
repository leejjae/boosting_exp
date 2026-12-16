"""Skill writing (spec 3.2, 5.1): the only LLM step besides the policy itself.

Input: E_k grouped by search key, each record with its follow window ("known" marks),
plus existing skills that name the same objects / action strings (rule 5).
No success, failure, self-judgement or completion signal is given (unless the
--with_outcome analysis ablation passes `outcome`).
Output: list of dict(key, type, text, evidence); sentences whose evidence is not
in E_k, whose type is unknown, or whose text is empty are dropped.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(_Path(__file__).resolve().parents[1]))  # experiments/writer_json.py
from writer_json import WRITER_MAX_TOKENS, parse_skills  # noqa: E402
import json
import re
from collections import OrderedDict
from pathlib import Path

from src.openai_helpers import chat_completion_with_retries, response_text, strip_think

HERE = Path(__file__).resolve().parent
TEMPLATE = (HERE / 'prompts/skill_writer.txt').read_text()
TYPES = ('present', 'no_effect', 'sequence')
MAX_CHARS = 12000  # split the call by state groups above this input size
RULE4 = '4. Evidence must be record numbers listed above. Lines marked (already known) are not evidence.\n'
RULE5 = ('5. If an existing skill already covers the same object or action, write about it only when '
         'something is different.\n')
_OBJ = re.compile(r'\b[a-z]+ \d+\b')


def targets(rec):
    """Object names and the action string a record talks about (for rule-5 lookup)."""
    names = set(_OBJ.findall(rec['action'].lower())) | set(_OBJ.findall(rec['delta'].lower()))
    names.add(rec['action'].lower())
    return names


def related_skills(records, existing):
    """Existing skills (any earlier trial, same key) whose text names a target of these records."""
    tg = set().union(*(targets(r) for r in records)) if records else set()
    keys = {r['key'] for r in records}
    out = []
    for sk in existing:
        if sk['key'] in keys and any(t in sk['text'].lower() for t in tg) and sk['text'] not in out:
            out.append(sk['text'])
    return sorted(out)


def render_group(key, records, existing, mark_known=True, show_existing=True):
    lines = [f'[state: {key}]', 'new records:']
    for r in records:
        lines.append(f" #{r['id']}  {r['action']} -> {r['delta']}")
        if r['follow']:
            parts = [f"{f['action']} -> {f['delta']}" + (' (already known)' if (f['known'] and mark_known) else '')
                     for f in r['follow']]
            lines.append('      after: ' + ' ; '.join(parts))
    rel = related_skills(records, existing) if show_existing else []
    if rel:
        lines.append('existing skills on the same targets (write only what is different):')
        lines += [f' - {t}' for t in rel]
    return '\n'.join(lines)


def build_prompts(goal, new_records, existing, rules45=True, outcome=None, template=None):
    groups = OrderedDict()
    for r in new_records:
        groups.setdefault(r['key'], []).append(r)
    blocks = [render_group(k, rs, existing, mark_known=rules45, show_existing=rules45) for k, rs in groups.items()]
    chunks, cur = [], []
    for b in blocks:
        if cur and sum(len(x) for x in cur) + len(b) > MAX_CHARS:
            chunks.append(cur)
            cur = []
        cur.append(b)
    if cur:
        chunks.append(cur)
    out_line = '' if outcome is None else f"OUTCOME OF THIS ATTEMPT: {'success' if outcome else 'failure'}\n"
    return [(template or TEMPLATE).replace('{{rule4}}', RULE4 if rules45 else '').replace('{{rule5}}', RULE5 if rules45 else '')
            .replace('{{task}}', goal).replace('{{outcome}}', out_line).replace('{{groups}}', '\n\n'.join(c))
            for c in chunks]


def parse(raw):
    text = strip_think(raw or '').strip()
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text)
    for cand in (text, (re.search(r'\{.*\}', text, re.DOTALL) or [None])[0]):
        if not cand:
            continue
        try:
            obj = json.loads(cand)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get('skills'), list):
            return obj['skills']
        if isinstance(obj, list):
            return obj
    m = re.search(r'\[.*\]', text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, list) else None
        except json.JSONDecodeError:
            pass
    return None


def validate(items, new_records, trial):
    by_id = {r['id']: r for r in new_records}
    keys = {r['key'] for r in new_records}
    kept, dropped = [], []
    for it in items or []:
        if not isinstance(it, dict):
            dropped.append(dict(item=it, why='not_object'))
            continue
        text = str(it.get('text', '')).strip()
        typ = str(it.get('type', '')).strip().lower()
        ev = it.get('evidence') or []
        ev = [int(e) for e in (ev if isinstance(ev, list) else [ev]) if str(e).lstrip('#').isdigit()
              for e in [str(e).lstrip('#')]]
        if not text or typ not in TYPES:
            dropped.append(dict(item=it, why='text_or_type'))
            continue
        if not ev or any(e not in by_id for e in ev):
            dropped.append(dict(item=it, why='evidence_not_in_E_k'))
            continue
        key = str(it.get('key', '')).strip()
        ev_keys = {by_id[e]['key'] for e in ev}
        if key not in ev_keys:
            key = by_id[ev[0]]['key'] if len(ev_keys) == 1 or key not in keys else key
        kept.append(dict(key=key, type=typ, text=text, evidence=ev, trial=trial))
    return kept, dropped


def write_skills(cfg, goal, new_records, existing, trial, rules45=True, outcome=None, template=None):
    """Returns (skills f_k, info dict with raw outputs and dropped sentences).

    The answer is read with experiments/writer_json.py (invalid escapes fixed, a cut answer keeps its complete
    objects; parse_modes logs how each answer was read) and may use WRITER_MAX_TOKENS (8192, was 4096). If the
    server gives no answer at that cap (context overflow), the call is repeated at 4096.
    template: another writer prompt with the same {{...}} slots (experiments/textgame_skill_sd); default ALFWorld's.
    """
    if not new_records:
        return [], dict(prompts=[], raw=[], dropped=[], parse_failures=0, parse_modes=[], max_tokens=[])
    prompts = build_prompts(goal, new_records, existing, rules45=rules45, outcome=outcome, template=template)
    skills, raws, dropped, fails, modes, caps = [], [], [], 0, [], []
    for p in prompts:
        for cap in (WRITER_MAX_TOKENS, 4096):
            res = chat_completion_with_retries(model=cfg.llm_model, sys_prompt='', prompt=p, max_tokens=cap,
                                               temperature=0.0, base_url=cfg.llm_base_url, enable_thinking=False)
            raw = response_text(res) if res else ''
            if raw:
                break
        caps.append(cap)
        raws.append(raw)
        items, mode = parse_skills(raw)
        modes.append(mode)
        if items is None:
            fails += 1
            continue
        kept, drop = validate(items, new_records, trial)
        skills += kept
        dropped += drop
    seen, uniq = set(), []
    for s in skills:
        if (s['key'], s['text']) not in seen:
            seen.add((s['key'], s['text']))
            uniq.append(s)
    return uniq, dict(prompts=prompts, raw=raws, dropped=dropped, parse_failures=fails, parse_modes=modes,
                      max_tokens=caps)
