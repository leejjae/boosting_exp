"""Per-trial self-teachers on non-overlapping skills, WebArena version (specification_skill.md).

Step t of trial k (teachers j = 1..k-1, oldest first):
  C_t     = K candidate actions from one proposal call of the 0-shot ReAct actor's prompt
            (T = 0.7); calls whose bid is not on the page are dropped, duplicates merged.
  log p   = pi_1 over C_t: one-token candidate-number logprobs, renormalized over C_t.
  q_j     = the same scoring call with f_j in the prompt (all of f_j with --no_state_retrieval,
            else only the sentences whose key is the current page s_t).
  r_j     = log q_j - log p, minus its median over C_t;  R = action-wise EMA of r_1..r_{k-1}
            (--accum action_wmean: |r|-weighted mean per action, specification_Rk_revision.md).
  a_t     = argmax log p + beta * R.
After env.step: if the page did not change or the action raised an error, every j with
r_j(a_t) > eps is switched off at s_t for the rest of the trial (spec 3.5; mask_eps overrides eps here).

Self-teacher modes (spec 8.1, same as experiments/alfworld_skill_sd): st_all = one teacher with
f_1..f_{k-1} in the prompt, a_t = argmax log q; st_recent = one teacher with f_{k-1} only.
No log-ratio, no accumulation, no switch-off. Trial 1 = pi_1 for every mode.

The context (system prompt, goal, URL, accessibility tree, history) is identical for the
proposal and every scoring call, and the skill block comes after it, so vLLM's prefix cache
serves the long page once per step.

Options added after the first WebArena runs (defaults reproduce those runs exactly):
  proposals  number of independent proposal calls whose candidates are pooled (first call first);
             the student and the teachers score the pooled list (at most max_cands, <= 9 labels).
  mask       'state' (spec 3.5 as first ported: teacher j is silent on the whole page s_t),
             'action' (only teacher j's vote for the action that did not work is dropped on that
             page: a web page offers dozens of actions, unlike an ALFWorld state) or 'off'.
  seed_llm   seeds every sampled call with (trial seed, step, call index), so two arms that reach
             the same prompt draw the same candidates (common random numbers).
  canon      [(from, to)] replacements applied to every prompt, used to show both container sets
             the same host:port so that prompts are identical across sets.
  boost      (mode, specification_boosting.md) the proposed path with per-key teacher weights
             w[key][j] in [0, 1]: R = boosting.accumulate_w(r, w[s]); no switch-off. A refuted step
             ((no change) / error, >= 2 candidates) becomes an event in B[s] (its context and candidates
             are kept so later teachers can be evaluated on it) and the weights of that key are re-fit
             right away (boosting.update_weights). B and w live for one task (start_trial(boost=...)).
  gate       'mention' (proposed / boost): teacher j speaks at a step only if its skill text names the
             element of at least one candidate (the quoted name in 'click [link 'Mark as done']',
             lower-cased, >= 3 characters); otherwise it is absent at that step, as if f_j were empty.
             A text rule on the skills and the candidates only: no outcome, no skill in the student input.
  site skills (start_trial(site_skills=...)): the skills written in EARLIER TASKS of the same site.
             They form one more teacher, j = 0 ("site teacher", the oldest in the accumulation),
             which only reads the sentences keyed to the current page s_t (most recent first, at most
             SITE_CHARS characters). It exists from trial 1 on; the per-trial teachers are unchanged.
             In the self-teacher modes the same sentences are added to the single teacher's prompt.
  env notes  (start_trial(env_notes=...), specification_memory.md 3.5): the environment teacher q_0 = pi_1 with the
             guidance sentence + ALL of f_0 after the shared context (no lookup by page). j = 0 in the accumulation and
             in the switch-off, exactly like a trial teacher; it exists from trial 1 on when f_0 is not empty. Logged per
             step: env_n (|f_0|), env_hit (the executed pair is an entry) and env_match (it reacted as the entry says).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[1]))  # experiments/env_memory.py
from env_memory import pair_id  # noqa: E402
import math
import re
from concurrent.futures import ThreadPoolExecutor
from statistics import median

from agent import SYSTEM as REACT_SYSTEM, USER as REACT_USER, parse_action
from common import ContextLimit, chat, text_of
from env import OBS_BUDGETS, action_set, axtree_text, clip
import boosting as bst
import webdelta as wd

MODES = ('proposed', 'st_all', 'st_recent', 'boost')
GATES = ('none', 'mention')
_NAME = re.compile(r"->\s*\w+ \[(?:[\w ]+? )?'(.+?)'\]?")


def element_names(shown):
    """Names of the candidates' target elements: "click('3')   -> click [link 'Mark as done']" -> 'mark as done'."""
    out = []
    for x in shown:
        m = _NAME.search(x or '')
        n = ' '.join(m.group(1).lower().split()) if m else ''
        if len(n) >= 3:
            out.append(n)
    return out


def mentions(texts, shown):
    """gate='mention': does any sentence of the teacher name the element of any candidate?"""
    names = element_names(shown)
    if not names:
        return False
    blob = ' '.join(' '.join(t.lower().split()) for t in texts)
    return any(n in blob for n in names)
MASKS = ('state', 'action', 'off')
MAX_LABELS = 9  # one-token candidate labels 1..9
SITE_CHARS = 3000  # page-keyed site skills shown to the site teacher
ACCUM = ('action_ema', 'sum', 'global_ema', 'action_mean', 'action_wmean', 'ema')
TOP_LOGPROBS = 20
LABEL_FLOOR_MARGIN = 1.0

SYSTEM = REACT_SYSTEM.split('# Output format')[0] + """# Output format
Think: <your reasoning about the current page and the next step>
Action 1: <the best next action, exactly one action call, e.g. click('42')>
Action 2: <a different reasonable next action>
Action 3: <another different reasonable next action>"""
CONTEXT = REACT_USER.rsplit('Think, then give the next action.', 1)[0]


def system_text(k):
    """System prompt whose output format lists k action lines (k = 3 is SYSTEM itself)."""
    head = SYSTEM.split('Action 2:')[0].rstrip('\n')
    return head + ''.join(f"\nAction {i}: <{'a' if i == 2 else 'another'} different reasonable next action>"
                          for i in range(2, k + 1))
PROPOSE_TAIL = 'Think, then give {k} different candidate next actions, the best first.'
SCORE_TAIL = """# Candidate actions
{candidates}

Which candidate is the best next action? Answer with the candidate number only ({labels})."""
SKILL_BLOCK = """# Facts observed in your previous attempts at this task
{skills}

Use these facts when choosing the action.

"""
_ACTION_N = re.compile(r'Action\s*(\d)\s*:', re.I)


def accumulate(ratios, rule, lam, eps, n):
    """Same as experiments/alfworld_skill_sd/agent_skill.py: ratios [(j, r_j or None)] oldest first."""
    R = [0.0] * n
    spoken = [0] * n
    cases = [[0, 0, 0] for _ in range(n)]
    same = [[0, 0] for _ in range(n)]
    if rule == 'global_ema':
        first = True
        for _, r in ratios:
            r = r if r is not None else [0.0] * n
            if first:
                R, first = list(r), False
            else:
                R = [(1 - lam) * x + lam * y for x, y in zip(R, r)]
        return R, cases, same
    if rule == 'ema':
        # Plain EMA (GUIDE_TM.md): R_0 = 0, R_k = (1 - lam) R_{k-1} + lam r_k over the teachers k that speak at this
        # state, every action (no silence threshold eps); a teacher with no skill here or switched off (None) is
        # skipped. cases / same are filled as for action_wmean (silent = r_k[a] == 0) for the logs.
        for _, r in ratios:
            for a in range(n):
                if r is None or r[a] == 0.0:
                    cases[a][0] += 1
                elif not spoken[a]:
                    cases[a][1] += 1
                else:
                    cases[a][2] += 1
                    same[a][0 if (R[a] > 0) == (r[a] > 0) else 1] += 1
                if r is None:
                    continue
                spoken[a] += r[a] != 0.0
                R[a] = (1 - lam) * R[a] + lam * r[a]
        return R, cases, same
    if rule == 'action_wmean':
        # specification_Rk_revision.md: R[a] = sum_j |r_j[a]| r_j[a] / sum_j |r_j[a]| (0 if nobody spoke).
        # No lam, no eps. cases / same are filled as for the other rules (silent = r_j[a] == 0) for the logs.
        num, den = [0.0] * n, [0.0] * n
        for _, r in ratios:
            for a in range(n):
                if r is None or r[a] == 0.0:
                    cases[a][0] += 1
                    continue
                if den[a] == 0.0:
                    cases[a][1] += 1
                else:
                    cases[a][2] += 1
                    same[a][0 if (num[a] > 0) == (r[a] > 0) else 1] += 1
                num[a] += abs(r[a]) * r[a]
                den[a] += abs(r[a])
        return [x / d if d > 0 else 0.0 for x, d in zip(num, den)], cases, same
    sums = [0.0] * n
    for _, r in ratios:
        for a in range(n):
            if r is None or abs(r[a]) <= eps:
                cases[a][0] += 1
                continue
            if not spoken[a]:
                cases[a][1] += 1
                R[a] = r[a]
            else:
                cases[a][2] += 1
                same[a][0 if (R[a] > 0) == (r[a] > 0) else 1] += 1
                if rule == 'action_ema':
                    R[a] = (1 - lam) * R[a] + lam * r[a]
                elif rule == 'sum':
                    R[a] = R[a] + r[a]
            spoken[a] += 1
            sums[a] += r[a]
    if rule == 'action_mean':
        R = [s / c if c else 0.0 for s, c in zip(sums, spoken)]
    return R, cases, same


def centered(log_q, log_p):
    r = [q - p for q, p in zip(log_q, log_p)]
    m = median(r)
    return [x - m for x in r]


def split_candidates(raw):
    """'Think: ... Action 1: click('3') Action 2: ...' -> ['click('3')', ...] in order."""
    marks = list(_ACTION_N.finditer(raw or ''))
    out = []
    for i, m in enumerate(marks):
        seg = raw[m.end():marks[i + 1].start() if i + 1 < len(marks) else len(raw)]
        a = parse_action('Action: ' + seg.strip())
        if a:
            out.append(a)
    if not out:  # fell back to the single-action format
        a = parse_action(raw or '')
        out = [a] if a else []
    return out


class SkillWebAgent:
    def __init__(self, k=3, beta=1.0, accum='action_ema', lam=0.5, eps=0.1, use_mask=True,
                 state_retrieval=False, temperature=0.7, max_tokens=1024, mode='proposed',
                 proposals=1, max_cands=None, mask=None, seed_llm=False, canon=(), gate='none',
                 mask_eps=None):
        mask = 'off' if mode == 'boost' else (mask or ('state' if use_mask else 'off'))
        assert accum in ACCUM and mode in MODES and mask in MASKS and proposals >= 1 and gate in GATES
        assert gate == 'none' or mode in ('proposed', 'boost')
        self.gate = gate
        self.mode = mode
        self.k, self.beta, self.accum, self.lam, self.eps = k, beta, accum, lam, eps
        self.mask_eps = eps if mask_eps is None else mask_eps  # spec 3.5 threshold (revision sec. 4)
        self.mask, self.use_mask, self.state_retrieval = mask, mask != 'off', state_retrieval
        self.temperature, self.max_tokens = temperature, max_tokens
        self.proposals = proposals
        self.max_cands = min(MAX_LABELS, max_cands or k * proposals)
        self.seed_llm, self.canon, self.seed = seed_llm, tuple(canon), None
        self.system = system_text(k).format(actions=action_set().describe(with_long_description=False, with_examples=True))
        self.skills, self.trace = {}, []

    # ── trial bookkeeping ────────────────────────────────────────────────────
    def start_trial(self, goal, trial, skills_by_trial, seed=None, site_skills=None, boost=None, env_notes=None):
        self.goal, self.trial, self.seed = goal, trial, seed
        # env_notes: dict(block=<guidance + f_0 text>, index={pair_id: reaction key}) or None (no environment memory)
        assert env_notes is None or (site_skills is None and self.mode == 'proposed'), 'env notes: proposed mode only'
        self.env_notes = env_notes if env_notes and env_notes.get('block') else None
        self.env_n = len(env_notes['index']) if env_notes else None
        # boost: dict(B={key: [event]}, w={key: {str(j): w}}) shared by the trials of one task (mutated in place)
        self.boost = boost if boost is not None else dict(B={}, w={})
        self.skills = {j: list(v) for j, v in skills_by_trial.items() if j < trial}
        self.site_skills = None if site_skills is None else list(site_skills)
        self.history, self.trace = [], []
        self.mask_off, self.executed = set(), set()
        self.counters = dict(n_steps=0, n_steps_with_skill=0, n_teacher_calls=0, n_teacher_changed=0,
                             n_mask_events=0, n_no_change=0, n_errors=0, n_repeat_steps=0,
                             n_invalid_candidates=0, n_single_candidate=0, n_label_floor=0,
                             n_teacher_gated=0, n_env_calls=0, n_env_hit=0, n_env_match=0)

    def _canon(self, text):
        for a, b in self.canon:
            text = text.replace(a, b)
        return text

    def site_for(self, s):
        """Sentences of earlier tasks keyed to page s: most recent first up to SITE_CHARS, then sorted."""
        out, used = [], 0
        for x in reversed(self.site_skills or []):
            if x['key'] != s or x['text'] in out:
                continue
            if used + len(x['text']) > SITE_CHARS:
                break
            out.append(x['text'])
            used += len(x['text'])
        return sorted(out)

    def skills_for(self, j, s):
        return sorted({x['text'] for x in self.skills.get(j, []) if not self.state_retrieval or x['key'] == s})

    def _history_text(self):
        if not self.history:
            return '(none)'
        lines = []
        for i, h in enumerate(self.history):
            think = (h['think'] or '').replace('\n', ' ')[:300]
            lines.append(f'Step {i}: Think: {think}\n  Action: {h["action"]}'
                         + (f'\n  Error: {h["error"][:300]}' if h.get('error') else ''))
        return '\n'.join(lines)

    # ── scoring ──────────────────────────────────────────────────────────────
    def score(self, context, shown, skill_texts=None, block=None):
        if block is None:
            block = SKILL_BLOCK.format(skills='\n'.join(f'- {t}' for t in skill_texts)) if skill_texts else ''
        n = len(shown)
        tail = SCORE_TAIL.format(candidates='\n'.join(f'{i}. {a}' for i, a in enumerate(shown, 1)),
                                 labels=', '.join(str(i) for i in range(1, n + 1)))
        res = chat(context + self._canon(block + tail), system=self.system, temperature=0.0, max_tokens=1,
                   logprobs=TOP_LOGPROBS)
        top = res.choices[0].logprobs.content[0].top_logprobs
        found = {}
        for c in top:
            tok = c.token.strip()
            if tok.isdigit() and 1 <= int(tok) <= n:
                found.setdefault(int(tok), c.logprob)
        if not found:
            raise RuntimeError(f'No candidate label in top-{TOP_LOGPROBS} logprobs')
        floor = min(c.logprob for c in top) - LABEL_FLOOR_MARGIN
        raw = []
        for i in range(1, n + 1):
            if i not in found:
                self.counters['n_label_floor'] += 1
            raw.append(found.get(i, floor))
        z = math.log(sum(math.exp(x) for x in raw))
        return [x - z for x in raw]

    # ── one step ─────────────────────────────────────────────────────────────
    def act(self, obs):
        """Returns (action, raw proposal, meta). Raises ContextLimit if even 8k chars overflow."""
        tree_text = axtree_text(obs)
        tree = wd.parse_tree(tree_text)
        labels = tree[1]
        s = wd.state_key(obs.get('url', ''), tree[2])
        tabs = ', '.join(f'"{t}"' for t in obs.get('open_pages_titles', ())) or '-'
        error = obs.get('last_action_error') or ''
        error = f'\nThe last action failed: {error[:500]}\n' if error else ''
        for budget in OBS_BUDGETS:
            context = self._canon(CONTEXT.format(goal=self.goal, url=obs.get('url', ''), tabs=tabs,
                                                 axtree=clip(tree_text, budget), history=self._history_text(),
                                                 error=error))
            try:
                return self._step(context, labels, s, tree, obs, budget, len(tree_text))
            except ContextLimit:
                continue
        raise ContextLimit(f'observation of {len(tree_text)} chars overflows even at {OBS_BUDGETS[-1]}')

    def _step(self, context, labels, s, tree, obs, budget, obs_chars):
        step = len(self.history)

        def propose(i):
            kw = dict(seed=(self.seed * 1000 + step) * 10 + i) if self.seed_llm and self.seed is not None else {}
            return text_of(chat(context + PROPOSE_TAIL.format(k=self.k), system=self.system,
                                temperature=self.temperature, max_tokens=self.max_tokens, **kw))
        if self.proposals == 1:
            raws = [propose(0)]
        else:  # independent calls of the same skill-free prompt; ContextLimit of any call propagates
            with ThreadPoolExecutor(self.proposals) as ex:
                raws = list(ex.map(propose, range(self.proposals)))
        raw = raws[0]
        think = raw.split('Action', 1)[0].replace('Think:', '', 1).strip()
        proposed = list(dict.fromkeys(a for rw in raws for a in split_candidates(rw)))
        invalid = [a for a in proposed if any(b not in labels for b in wd.bids_in(a))]
        self.counters['n_invalid_candidates'] += len(invalid)
        # bids not on the page are dropped only while a valid candidate remains; if all are invalid
        # they are kept, so the executed one returns BrowserGym's error as the ReAct actor would get
        cands = [a for a in proposed if a not in invalid] or proposed or ['noop()']
        cands = cands[:self.max_cands if self.proposals > 1 else self.k]
        shown = [f'{a}   -> {wd.action_text(a, labels)}' if wd.bids_in(a) else a for a in cands]
        n_skill = {j: len(self.skills_for(j, s)) for j in sorted(self.skills)}
        site_f = self.site_for(s) if self.site_skills is not None else []
        if self.site_skills is not None:
            n_skill = {0: len(site_f), **n_skill}
        if self.env_notes:
            n_skill = {0: self.env_n, **n_skill}
        self.counters['n_steps'] += 1
        if any(n_skill.values()):
            self.counters['n_steps_with_skill'] += 1

        r_all, masked, R, cases, same, log_q = {}, [], [0.0] * len(cands), None, None, None
        masked_votes, gated = [], []
        if len(cands) == 1:
            self.counters['n_single_candidate'] += 1
            log_p = [0.0]
        elif self.mode not in ('proposed', 'boost'):
            log_p = self.score(context, shown)
            js = sorted(self.skills) if self.mode == 'st_all' else ([max(self.skills)] if self.skills else [])
            f = sorted({t for j in js for t in self.skills_for(j, s)} | set(site_f))
            log_q = self.score(context, shown, f) if f else list(log_p)
            if f:
                self.counters['n_teacher_calls'] += 1
        else:
            log_p = self.score(context, shown)
            ratios = []
            for j in ([0] if self.site_skills is not None or self.env_notes else []) + sorted(self.skills):
                f = (['(f_0)'] if self.env_notes else site_f) if j == 0 else self.skills_for(j, s)
                if not f:
                    ratios.append((j, None))
                    continue
                if self.mask == 'state' and (j, s) in self.mask_off:
                    masked.append(j)
                    ratios.append((j, None))
                    continue
                if self.gate == 'mention' and not mentions(f, shown):
                    gated.append(j)
                    self.counters['n_teacher_gated'] += 1
                    ratios.append((j, None))
                    continue
                if j == 0 and self.env_notes:
                    r = centered(self.score(context, shown, block=self.env_notes['block']), log_p)
                    self.counters['n_env_calls'] += 1
                else:
                    r = centered(self.score(context, shown, f), log_p)
                self.counters['n_teacher_calls'] += 1
                if self.mask == 'action':  # drop only the votes for actions that did not work on this page
                    for i, a in enumerate(cands):
                        if (j, s, wd.action_text(a, labels)) in self.mask_off:
                            r[i] = 0.0
                            masked_votes.append([j, i])
                r_all[j] = r
                ratios.append((j, r))
            if self.mode == 'boost':
                R, cases = bst.accumulate_w({str(j): r for j, r in r_all.items()}, self.boost['w'].get(s, {}),
                                            len(cands), self.lam, self.eps)
            else:
                R, cases, same = accumulate(ratios, self.accum, self.lam, self.eps, len(cands))
        scores = list(log_q) if log_q is not None else [lp + self.beta * x for lp, x in zip(log_p, R)]
        chosen = max(range(len(cands)), key=lambda i: scores[i])
        base = max(range(len(cands)), key=lambda i: log_p[i])
        if chosen != base:
            self.counters['n_teacher_changed'] += 1
        action = cands[chosen]
        self.trace.append(dict(state_key=s, candidates=cands, candidates_text=shown, invalid_candidates=invalid,
                               log_p=log_p, r={str(j): r for j, r in r_all.items()}, masked_trials=masked,
                               n_skills=n_skill, R=R, cases=cases, ema_same_dir=same, log_q=log_q, scores=scores,
                               chosen=chosen, base_choice=base, action_text=wd.action_text(action, labels),
                               masked_votes=masked_votes, gated=gated, n_proposal_calls=len(raws), env_n=self.env_n,
                               proposal_raws_extra=raws[1:],
                               w=dict(self.boost['w'].get(s, {})) if self.mode == 'boost' else None))
        self._prev = dict(url=obs.get('url', ''), tree=tree, context=context, shown=shown)
        return action, raw, dict(obs_chars=obs_chars, obs_budget=budget, parsed=cands != ['noop()'],
                                 think=think)

    def _refuted(self, tr):
        """spec 3.6, during the trial: store the event and re-fit the weights of its key at once."""
        s = tr['state_key']
        ev = dict(key=s, trial=self.trial, step=len(self.history), context=self._prev['context'],
                  shown=self._prev['shown'], log_p=tr['log_p'], chosen=tr['chosen'], r=dict(tr['r']))
        B = self.boost['B'].setdefault(s, [])
        B.append(ev)
        w0 = dict(self.boost['w'].get(s, {}))
        order = sorted({j for e in B for j in e['r']}, key=int)
        L0 = bst.loss(B, w0, self.beta, self.lam, self.eps)
        w1 = bst.update_weights(B, w0, order, self.beta, self.lam, self.eps)
        self.boost['w'][s] = w1
        return dict(n_events_key=len(B), w_before=w0, w_after=w1, L_before=L0,
                    L_after=bst.loss(B, w1, self.beta, self.lam, self.eps),
                    pushed=bst.bracket_signs(ev, w1, self.lam, self.eps))

    def observe(self, action, think, error, obs):
        """After env.step: reaction, switch-off (spec 3.5), repeat flag. Returns the reaction dict."""
        tr = self.trace[-1]
        tree = wd.parse_tree(axtree_text(obs))
        r = wd.reaction(self._prev['url'], self._prev['tree'], obs.get('url', ''), tree, error)
        off = []
        if wd.did_not_work(r):
            self.counters['n_errors' if r['kind'] == 'error' else 'n_no_change'] += 1
            for j, rj in tr['r'].items():
                key = ((int(j), tr['state_key']) if self.mask == 'state'
                       else (int(j), tr['state_key'], tr['action_text']))
                if self.use_mask and rj[tr['chosen']] > self.mask_eps and key not in self.mask_off:
                    self.mask_off.add(key)
                    off.append(int(j))
            self.counters['n_mask_events'] += len(off)
            if self.mode == 'boost' and len(tr['candidates']) > 1:
                tr['boost_event'] = self._refuted(tr)
        key = (tr['state_key'], tr['action_text'])
        repeat = key in self.executed
        self.executed.add(key)
        self.counters['n_repeat_steps'] += repeat
        tr.update(reaction_kind=r['kind'], reaction_key=r['key'], switched_off=off, repeat=repeat)
        if self.env_n is not None:  # spec 6: was the executed pair an f_0 entry, and did it react as the entry says
            from env_memory import wa_key
            want = (self.env_notes or {}).get('index', {}).get(pair_id(tr['state_key'], tr['action_text']))
            tr.update(env_hit=want is not None, env_match=None if want is None else want == wa_key(r['key']))
            self.counters['n_env_hit'] += want is not None
            self.counters['n_env_match'] += bool(want is not None and want == wa_key(r['key']))
        self.history.append(dict(action=action, think=think, error=error))
        return r, tree
