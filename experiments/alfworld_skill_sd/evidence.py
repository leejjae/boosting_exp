"""Rule-only parts of specification_skill.md (no LLM): search key, environment reaction, evidence table.

  s_t   = (current location with instance id, held object)              spec 2.3
  Δs_t  = observation after the action; NO_CHANGE when nothing changed   spec 2.2
  D, E_k: records (s, a, Δs) deduplicated by normalized string;          spec 3.1
          E_k = records first seen in trial k, each with a follow window of W
          (action, reaction) lines marked `known` when already in D_{k-1}.

ALFWorld only offers admissible commands here, so `Nothing happens.` is rare; the
common no-effect case is an observation identical to the previous one (re-examine,
re-use). Both count as NO_CHANGE and as "did not work" (spec 3.5).
"""
import re

NO_CHANGE = '(no change)'
START = 'start'


def norm(text):
    return ' '.join((text or '').lower().split())


def held_object(inventory):
    """'You are carrying: a mug 1.' -> 'mug 1'; anything else -> 'nothing'."""
    m = re.search(r'carrying:\s*(?:an?\s+)?([a-z]+ \d+)', (inventory or '').lower())
    return m.group(1) if m else 'nothing'


def state_key(location, inventory):
    return f'at {location}, holding {held_object(inventory)}'


def delta(prev_observation, observation):
    obs = (observation or '').strip()
    if not obs or norm(obs) == 'nothing happens.' or norm(obs) == norm(prev_observation):
        return NO_CHANGE
    return obs


def did_not_work(d):
    return d == NO_CHANGE


def next_location(location, action, d):
    m = re.match(r'go to (.+)', norm(action))
    return m.group(1).strip() if (m and not did_not_work(d)) else location


def record_id(s, a, d):
    return f'{norm(s)} || {norm(a)} || {norm(d)}'


class EvidenceTable:
    """D for one task. Never shared across tasks."""

    def __init__(self, window=2):
        self.window = window
        self.seen = {}      # record_id -> evidence number
        self.records = []   # all of D, in insertion order

    def add_trial(self, trial, buffer, full_records=False):
        """buffer: [(s, a, Δs)] of trial `trial`, in step order. Returns E_k (list of records).

        full_records=True (ablation): return every distinct record of the trial, new or not;
        D is still updated with the new ones only.
        """
        known_before = set(self.seen)
        out, in_trial = [], set()
        for t, (s, a, d) in enumerate(buffer):
            rid = record_id(s, a, d)
            if rid in in_trial:
                continue
            in_trial.add(rid)
            is_new = rid not in self.seen
            if not (is_new or full_records):
                continue
            follow = [dict(action=a2, delta=d2, known=record_id(s2, a2, d2) in known_before)
                      for (s2, a2, d2) in buffer[t + 1:t + 1 + self.window]]
            if is_new:
                rec = dict(id=len(self.records) + 1, trial=trial, key=s, action=a, delta=d, follow=follow, step=t)
                self.seen[rid] = rec['id']
                self.records.append(rec)
            else:
                rec = dict(id=self.seen[rid], trial=trial, key=s, action=a, delta=d, follow=follow, step=t)
            out.append(rec)
        return out
