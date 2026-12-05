"""Environment memory (specification_memory.md): environment ledger, environment notes f_0, deletion filter.

Benchmark-agnostic. A benchmark gives, at the end of each task, the records (s, a, reaction key, reaction sentence)
of all its trials; the reaction key decides "same reaction" (spec 2.2) and the sentence is what the entry's reaction
field says (spec 3.3, 5.1). Everything here is a rule except the deletion filter, which is one LLM call per task with
new entries (spec 3.4, 5.2) and may only delete.

  ledger    pair_id -> dict(s, a, reactions={reaction key: dict(tasks=[task ids], text=first sentence seen)})
            pair_id = normalized "s || a". Only grows (appendix A.1).
  verdicts  pair_id -> 'keep' | 'drop', the filter's decision, stored once and never asked again.
  f0        entries dict(pair, s, a, key, reaction), kept in string order (spec 5.3).

A pair is eligible when its ledger row has exactly one reaction key and that reaction was seen in >= 2 tasks
(spec 3.2). After each task: f0 loses entries whose pair is no longer eligible; eligible pairs without a verdict are
new entries, shown to the filter. If the filter output cannot be read, the new entries stay out of f0 without a
verdict and are asked again after the next task (spec 5.2).

The state is saved after every task (state.json) with a per-task log (task_<id>.json), so a resumed stream reads the
same f0 the uninterrupted stream would have used; the filter is not re-asked for a task already processed.
"""
import json
import os
import re
from pathlib import Path

NOTES_HEAD = """Notes about this environment. Each line is: state / action / reaction.
Every line was observed with the same reaction in at least two earlier tasks.
When choosing an action, use these notes to anticipate how the environment will react,
and avoid actions whose reaction would not help.
{lines}

"""

FILTER_PROMPT = """You maintain notes about how an environment reacts to actions.
Each entry has three fields: state (where the action was taken), action, and reaction (what the environment did).
Every entry below was observed with the same reaction in at least two different tasks.

ENTRIES ALREADY KEPT:
{kept}

NEW ENTRIES:
{new}

Decide which NEW entries to keep. Do not rewrite any entry.
Drop a new entry if
- someone who has never used this environment would expect that reaction anyway, or
- it says the same thing as an entry already kept or as an earlier new entry
  (for example, the same action and reaction from a different state).
Keep a new entry if
- the reaction differs from what one would expect, including an action that did nothing
  or returned an error although an effect was expected, or
- the reaction makes new actions or new information available.
Answer with a JSON list of the ids to keep."""

FILTER_CHARS = 40000  # new entries per filter call: split so that one prompt stays well inside the 16k-token window


def norm(text):
    return ' '.join((text or '').lower().split())


def pair_id(s, a):
    return f'{norm(s)} || {norm(a)}'


def line(e):
    return f"- state: {e['s']} / action: {e['a']} / reaction: {e['reaction']}"


def notes_block(f0):
    """The guidance sentence + f0 as given to q_0 (spec 5.3). '' if f0 is empty."""
    return NOTES_HEAD.format(lines='\n'.join(line(e) for e in f0)) if f0 else ''


def _strip_think(text):
    return re.sub(r'<think>.*?</think>', '', text or '', flags=re.S)


def parse_ids(raw):
    """Filter output -> list of ints, or None if no JSON list can be read."""
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', _strip_think(raw).strip())
    for cand in (text, *(m.group(0) for m in re.finditer(r'\[[^\[\]]*\]', text))):
        try:
            obj = json.loads(cand)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict):
            obj = next((v for v in obj.values() if isinstance(v, list)), None)
        if isinstance(obj, list) and all(isinstance(x, (int, str)) for x in obj):
            return [int(x) for x in obj if str(x).strip().lstrip('#').isdigit() for x in [str(x).strip().lstrip('#')]]
    return None


def _atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n')
    tmp.replace(path)


class EnvMemory:
    def __init__(self, directory=None, filtering=True):
        self.dir = Path(directory) if directory else None
        self.filtering = filtering
        self.ledger, self.verdicts, self.f0, self.tasks = {}, {}, [], []
        if self.dir and (self.dir / 'state.json').exists():
            st = json.loads((self.dir / 'state.json').read_text())
            self.ledger, self.verdicts, self.f0, self.tasks = st['ledger'], st['verdicts'], st['f0'], st['tasks']

    # ── reading (during a task) ──────────────────────────────────────────────
    def block(self):
        return notes_block(self.f0)

    def index(self):
        """pair_id -> reaction key of the f0 entry (step logging: was the executed pair in f0, did it react so?)."""
        return {e['pair']: e['key'] for e in self.f0}

    # ── update (after a task) ────────────────────────────────────────────────
    def eligible(self):
        return {p for p, row in self.ledger.items()
                if len(row['reactions']) == 1 and len(next(iter(row['reactions'].values()))['tasks']) >= 2}

    def update(self, task, records, chat=None):
        """records: [dict(s, a, key, text)] of every trial of `task`, in step order. chat(prompt) -> raw text.
        Returns the per-task log (spec 6) and saves the state."""
        assert task not in self.tasks, f'task {task} already in the environment memory'
        for r in records:  # 3.1 ledger: each (pair, reaction) counts the task once
            p = pair_id(r['s'], r['a'])
            row = self.ledger.setdefault(p, dict(s=r['s'], a=r['a'], reactions={}))
            rx = row['reactions'].setdefault(r['key'], dict(tasks=[], text=r['text']))
            if task not in rx['tasks']:
                rx['tasks'].append(task)
        elig = self.eligible()
        removed = []  # 3.2 verification: an entry whose pair got a second reaction is deleted
        for e in self.f0:
            if e['pair'] not in elig:
                removed.append(dict(pair=e['pair'], s=e['s'], a=e['a'], old=e['reaction'],
                                    new=[dict(key=k, text=v['text'], tasks=v['tasks'])
                                         for k, v in self.ledger[e['pair']]['reactions'].items() if k != e['key']]))
        self.f0 = [e for e in self.f0 if e['pair'] in elig]
        new = []  # 3.3 entries copied from the ledger, string order
        for p in sorted(elig - set(self.verdicts)):
            row = self.ledger[p]
            (k, rx), = row['reactions'].items()
            new.append(dict(pair=p, s=row['s'], a=row['a'], key=k, reaction=rx['text']))
        new.sort(key=line)
        calls, keep_ids = [], set()
        if new and self.filtering and chat is not None:  # 3.4 deletion filter
            kept_txt = '\n'.join(line(e) for e in sorted(self.f0, key=line)) or '(none)'
            for lo, hi in self._chunks(new):
                ids = {i: e for i, e in enumerate(new[lo:hi], lo + 1)}
                prompt = FILTER_PROMPT.format(kept=kept_txt, new='\n'.join(
                    f"{i}. state: {e['s']} / action: {e['a']} / reaction: {e['reaction']}" for i, e in ids.items()))
                raw = chat(prompt)
                got = parse_ids(raw)
                calls.append(dict(ids=[lo + 1, hi], raw=raw, parsed=got))
                if got is None:
                    continue  # no verdict: asked again after the next task
                keep = {i for i in got if i in ids}
                keep_ids |= keep
                for i, e in ids.items():
                    self.verdicts[e['pair']] = 'keep' if i in keep else 'drop'
        elif new:  # no filter (ablation): every eligible entry is kept
            for i, e in enumerate(new, 1):
                self.verdicts[e['pair']] = 'keep'
                keep_ids.add(i)
        added = [e for i, e in enumerate(new, 1) if i in keep_ids]
        self.f0 = sorted(self.f0 + added, key=line)
        self.tasks.append(task)
        log = dict(task=task, n_records=len(records), n_pairs=len(self.ledger),
                   n_pairs_multi_task=sum(1 for row in self.ledger.values()
                                          if len({t for rx in row['reactions'].values() for t in rx['tasks']}) >= 2),
                   n_eligible=len(elig), removed=removed,
                   new=[dict(e, verdict=self.verdicts.get(e['pair'], 'pending')) for e in new],
                   filter_calls=calls, n_f0=len(self.f0), f0=self.f0, f0_chars=len(self.block()))
        if self.dir:
            _atomic(self.dir / f'task_{task}.json', log)
            _atomic(self.dir / 'state.json', dict(tasks=self.tasks, ledger=self.ledger, verdicts=self.verdicts,
                                                  f0=self.f0))
        return log

    @staticmethod
    def _chunks(new):
        out, lo, used = [], 0, 0
        for i, e in enumerate(new):
            n = len(line(e)) + 8
            if i > lo and used + n > FILTER_CHARS:
                out.append((lo, i))
                lo, used = i, 0
            used += n
        out.append((lo, len(new)))
        return out


# ── WebArena reaction key and sentence (spec 2.2, 5.1) ─────────────────────────
_CALL_LOG = re.compile(r'\s*Call log:.*$', re.S)


def wa_key(dkey):
    """webdelta key -> environment-ledger key: error / navigated lose their hash (spec 5.1)."""
    kind = dkey.split(' | ', 1)[0]
    return dkey.rsplit(' | ', 1)[0] if kind in ('error', 'navigated') else dkey


def wa_text(kind, detail):
    if kind == 'error':
        return _CALL_LOG.sub('', detail).strip()
    if kind == 'navigated':
        return detail.split('; page shows:', 1)[0]
    return detail  # 'changed' (appeared / disappeared lines, DETAIL_CHARS) or '(no change)'


def wa_records(buffers, start_action='(start page)', terminal=('send_msg_to_user', 'report_infeasible')):
    """evidence_buffer lists of a task's trials -> ledger records. The start page (no action) and terminal actions
    are not environment reactions to an action and are left out."""
    out = []
    for buf in buffers:
        for b in buf or []:
            if b['a'] == start_action or b['a'].split('(', 1)[0] in terminal or b.get('kind') == 'ended':
                continue
            out.append(dict(s=b['s'], a=b['a'], key=wa_key(b['dkey']), text=wa_text(b['kind'], b['detail'])))
    return out


# ── ALFWorld: the observation is both key and sentence (spec 2.2, 5.1) ────────
def alf_records(step_lists):
    out = []
    for steps in step_lists:
        for s in steps or []:
            d = s['delta']
            out.append(dict(s=s['state_key'], a=s['action'], key=norm(d), text=' '.join(d.split())))
    return out
