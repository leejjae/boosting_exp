"""Evidence table and skill writer for WebArena (specification_skill.md 3.1-3.2, web version).

Same rules as experiments/alfworld_skill_sd/{evidence,skills}.py; only the record format differs:
a record is (s, a, Δs) with s = "page path | title", a = action text with the element it hit,
and Δs split into a duplicate key and the detail the writer reads (webdelta.py). Duplicates
are judged on (s, a, Δs key), so D and E_k do not depend on how the detail is clipped.
The writer never sees success, failure, a self-judgement or the task's evaluation.
"""
import json
import re
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
import sys as _sys  # noqa: E402
_sys.path.insert(1, str(HERE.parent))  # experiments/writer_json.py
from writer_json import parse_skills  # noqa: E402
TEMPLATE = (HERE / 'prompts/skill_writer.txt').read_text()
TYPES = ('present', 'no_effect', 'sequence')
MAX_CHARS = 12000
RULE4 = '6. Evidence must be record numbers listed above. Lines marked (already known) are not evidence.\n'
RULE5 = ('7. If an existing skill already covers the same element, content or action, write about it only when '
         'something is different.\n')
_QUOTED = re.compile(r"'([^']{2,})'")


def norm(text):
    return ' '.join((text or '').lower().split())


def record_id(s, a, dkey):
    return f'{norm(s)} || {norm(a)} || {dkey}'


class EvidenceTable:
    """D for one task. buffer items: dict(s, a, dkey, detail, short) in step order."""

    def __init__(self, window=2):
        self.window = window
        self.seen = {}
        self.records = []

    def add_trial(self, trial, buffer, full_records=False):
        known_before = set(self.seen)
        out, in_trial = [], set()
        for t, b in enumerate(buffer):
            rid = record_id(b['s'], b['a'], b['dkey'])
            if rid in in_trial:
                continue
            in_trial.add(rid)
            is_new = rid not in self.seen
            if not (is_new or full_records):
                continue
            follow = [dict(action=f['a'], delta=f['short'], known=record_id(f['s'], f['a'], f['dkey']) in known_before)
                      for f in buffer[t + 1:t + 1 + self.window]]
            if is_new:
                rec = dict(id=len(self.records) + 1, trial=trial, key=b['s'], action=b['a'], delta=b['detail'],
                           follow=follow, step=b.get('step', t))
                self.seen[rid] = rec['id']
                self.records.append(rec)
            else:
                rec = dict(id=self.seen[rid], trial=trial, key=b['s'], action=b['a'], delta=b['detail'],
                           follow=follow, step=b.get('step', t))
            out.append(rec)
        return out


    def add_record(self, trial, b):
        """One extra record outside the writer's batch (the terminal action). Returns it if new, else None."""
        rid = record_id(b['s'], b['a'], b['dkey'])
        if rid in self.seen:
            return None
        rec = dict(id=len(self.records) + 1, trial=trial, key=b['s'], action=b['a'], delta=b['detail'], follow=[],
                   step=b.get('step'))
        self.seen[rid] = rec['id']
        self.records.append(rec)
        return rec


def terminal_skill(rec, message, trial):
    """Rule-written sentence for a terminal action: what was sent and where. No judgement, no LLM."""
    name = rec['action'].split('(', 1)[0]
    msg = ' '.join((message or '').split())[:300]
    if name == 'report_infeasible' and msg.upper().startswith('N/A:'):
        msg = msg[4:].strip()
    path = rec['key'].split(' | ')[0]
    return dict(key=rec['key'], type='sequence', text=f"{name}('{msg}') on {path} ended the attempt.",
                evidence=[rec['id']], trial=trial, rule='terminal')


def targets(rec):
    names = {x.lower() for x in _QUOTED.findall(rec['action'])}
    names.add(rec['action'].lower())
    return names


def related_skills(records, existing):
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


def build_prompts(goal, new_records, existing, rules45=True, outcome=None):
    groups = OrderedDict()
    for r in new_records:
        groups.setdefault(r['key'], []).append(r)
    blocks = []
    for k, rs in groups.items():
        # a page with many records is split so that no single block exceeds MAX_CHARS
        cur = []
        for r in rs:
            if cur and len(render_group(k, cur + [r], existing, rules45, rules45)) > MAX_CHARS:
                blocks.append(render_group(k, cur, existing, rules45, rules45))
                cur = []
            cur.append(r)
        if cur:
            blocks.append(render_group(k, cur, existing, rules45, rules45))
    chunks, cur = [], []
    for b in blocks:
        if cur and sum(len(x) for x in cur) + len(b) > MAX_CHARS:
            chunks.append(cur)
            cur = []
        cur.append(b)
    if cur:
        chunks.append(cur)
    out_line = '' if outcome is None else f"OUTCOME OF THIS ATTEMPT: {'success' if outcome else 'failure'}\n"
    return [TEMPLATE.replace('{{rule4}}', RULE4 if rules45 else '').replace('{{rule5}}', RULE5 if rules45 else '')
            .replace('{{task}}', goal).replace('{{outcome}}', out_line).replace('{{groups}}', '\n\n'.join(c))
            for c in chunks]


def strip_think(text):
    return re.sub(r'<think>.*?</think>', '', text or '', flags=re.S)


def parse(raw):
    text = strip_think(raw).strip()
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


def write_skills(chat, goal, new_records, existing, trial, rules45=True, outcome=None):
    """chat(prompt) -> raw text (T=0, thinking off). Returns (f_k, info).
    The answer is read with experiments/writer_json.py (parse_modes logs how; see that module)."""
    if not new_records:
        return [], dict(prompts=[], raw=[], dropped=[], parse_failures=0, parse_modes=[])
    prompts = build_prompts(goal, new_records, existing, rules45=rules45, outcome=outcome)
    skills, raws, dropped, fails, modes = [], [], [], 0, []
    for p in prompts:
        raw = chat(p)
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
    return uniq, dict(prompts=prompts, raw=raws, dropped=dropped, parse_failures=fails, parse_modes=modes)
