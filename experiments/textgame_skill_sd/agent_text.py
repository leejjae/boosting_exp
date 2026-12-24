"""Skill self-teacher agent for text games (Jericho, ScienceWorld), GUIDE_TG.md.

Same method as experiments/alfworld_skill_sd/agent_skill.py: SkillAgent.generate_action is used as is (K proposals,
one-token label scoring by pi_1 and by each per-trial teacher j < k, centered log-ratios r_j, R = accumulate(...)
with --accum ema / action_wmean, a_t = argmax log p + beta R). Only the environment-specific parts are replaced:

  get_prompts  a plain text-game prompt (no LLM summary call, no ALFWorld phases): goal, last 10 steps with their
               reactions, inventory, location description, current observation, and what the agent may type
               (Jericho: the engine's valid actions; ScienceWorld: action templates + visible objects); the part
               before 'TASK:\\n1. Analyze progress' is the shared scoring context, as in ALFWorld.
  propose      the K options as written (whitespace normalized, duplicates merged). No repair to a valid list:
               both parsers accept commands outside the detected lists ("teleport to kitchen", "pick up the
               thermometer"); an unknown command gets the parser's message, which becomes a (no change) record.
               n_offlist_candidates counts options that are not in info['valid'] (logs only).
  state_of     info['state_key'] = the location (envs_text.py).
  delta_of     envs_text.delta_text (also maps "No known action matches that input." to (no change)).

Pilot options (GUIDE_TGP.md; all off by default, the runs above are unchanged). They read the skeleton of each
earlier trial j: the ordered actions after which the environment changed (the look or inventory probe differs;
output-only actions such as look, examine or focus are not in it), first occurrence only, written by rule from
the trial's own steps (no LLM, no outcome). The progress point in trial j = the last skeleton step the current
trial has already repeated.
  inject M     (1) after the K proposals, add up to M skeleton actions: per earlier trial (latest first) its
               first step after the progress point that is executable here (done at this state in that trial,
               or in the valid list), then other skeleton steps done at this state, by the number of trials;
               never an action already tried at this state in this trial, already proposed, or one that led
               into this state from another (a move to where the agent is). They are scored like the proposals
               (log p, teacher terms, argmax).
  procedure    (2) teacher j also reads one sentence: the skeleton of trial j, the steps already repeated in
               this trial, and the next step of trial j.
  k_after K'   the control of (1): K' proposals from trial 2 on (trial 1 keeps K).
  rule_noeffect  (a) the no_effect facts of trial k are written by rule, not by the writer: one sentence per record
               of E_k (first seen in trial k) whose reaction is (no change), `in the <state>, typing "<action>"
               returned: "<the environment's reply>"`; the writer's own no_effect sentences are dropped (its
               present / sequence sentences are kept). run_text.py applies it (rule_no_effect).

Score options (tools/tgab.sh; all off by default). They read the score events of each earlier trial j: its steps that
changed the game score (score_events: step, location, action, change, total, the actions that changed the world just
before it at the same location, whether the game ended there), written by rule from the trial's own steps (no LLM).
  score_block      every teacher j also reads one block before its facts: the union of the score events of trials
                   1..k-1 (score_union: one line per location and change, with its preceding actions, the other
                   actions that did it and in how many attempts; ordered by their mean step), then the final score of
                   attempt j and of the best attempt so far. pi_1 does not read it.
  inject_score M   after the K proposals (and the skeleton actions of inject), add up to M actions from the union of
                   earlier score events with a positive change at this location: per event (largest change first, then
                   the most attempts) its action while not yet tried here in this trial, then the first of (preceding
                   actions, action, other actions that did it) not yet done here (done = changed the world here, or
                   tried twice here); none for a (location, change) this trial already got. Scored like the proposals.
  facts records    (specification_inject_logratio.md, experiments/record_teacher.py) teacher j reads trial j's records in
                   three lists (accepted and not done yet / accepted and done / not accepted), written by rule from the
                   trial's own steps, instead of the writer's f_j. Mode proposed: r_j per trial; st_all: the blocks of
                   trials 1..k-1 one after another in one scoring call; beta 0: the teachers are not called.
  inject_records M after the K proposals (at most 9 candidates in all), add up to M actions of those records.
  accum score_w    (agent_skill.accumulate) R = sum_j w_j r_j / sum_j w_j with w_j = exp(z_j), z_j = the final score of
                   trial j standardized over trials 1..k-1 (all w_j = 1 when they are equal).
"""
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))  # experiments/record_teacher.py
import record_teacher as rt  # noqa: E402
from evidence import NO_CHANGE, norm
from agent_skill import SKILL_BLOCK, SkillAgent, centered
from envs_text import delta_text
from src.openai_helpers import chat_completion_with_retries, extract_json_from_response, response_text

SYS = {
    'jericho': ("You are playing a text adventure game (interactive fiction). You act by typing one short command "
                "per turn, such as 'north', 'take lamp', 'open mailbox' or 'put coin in slot'. Explore, collect "
                "useful objects and solve puzzles to earn points."),
    'sciworld': ("You are an agent in ScienceWorld, a text-based simulation of science experiments in a house with "
                 "several rooms. You act by typing one command per turn, built from the ACTION TEMPLATES with OBJ "
                 "replaced by the name of an object you can see, such as 'teleport to kitchen', 'pick up "
                 "thermometer', 'move metal pot to stove' or 'focus on water'. Use 'focus on' only on the object "
                 "the task asks about: focusing on a wrong object ends the task."),
}
FALLBACK = {'jericho': 'look', 'sciworld': 'look around'}
RECENT = 10
OBS_CHARS = 300


def clean(text):
    return ' '.join(str(text or '').split()).strip().rstrip('.')


# ── pilot: skeletons of earlier trials (GUIDE_TGP.md) ─────────────────────────
SKELETON_DELTA_CHARS = 80
PROCEDURE_MAX_STEPS = 25
RULE_REPLY_CHARS = 120


def rule_no_effect(skills, records, steps, trial):
    """(a) Trial k's skills with the no_effect type written by rule (module docstring, rule_noeffect).

    skills: the writer's f_k (or a saved f_k: applying this again gives the same list); records: E_k; steps: the
    trial's saved steps (the reply text). No LLM and no outcome: the reaction (no change) is the evidence rule's own.
    """
    reply = {}
    for s in steps:
        if s.get('no_change'):
            reply.setdefault((s['state_key'], norm(s['action'])),
                             ' '.join(str(s.get('next_observation') or '').split())[:RULE_REPLY_CHARS])
    out = [x for x in skills if x['type'] != 'no_effect']
    seen = {x['text'] for x in out}
    for r in records:
        if r['delta'] != NO_CHANGE:
            continue
        text = f'in the {r["key"]}, typing "{r["action"]}" returned: "{reply.get((r["key"], norm(r["action"])), NO_CHANGE)}"'
        if text not in seen:
            seen.add(text)
            out.append(dict(key=r['key'], type='no_effect', text=text, evidence=[r['id']], trial=trial, source='rule'))
    return out


def world_changed(before, after):
    """The environment changed: the look or the inventory probe differs (text games)."""
    return (before.get('look'), before.get('inv')) != (after.get('look'), after.get('inv'))


def skeleton_of(steps):
    """[{'s', 'a', 'd', 'to'}] of one trial: the actions after which the environment changed, in order, first
    occurrence of each (state, action); 'to' = the state after it (None after the last step). A step's
    'world_change' is used when saved; older trials compare the probes of consecutive steps (the last step then
    counts as unchanged)."""
    out, seen = [], set()
    for i, s in enumerate(steps):
        if 'world_change' in s:
            changed = bool(s['world_change'])
        elif i + 1 < len(steps):
            n = steps[i + 1]
            changed = (s['location'], s['inventory']) != (n['location'], n['inventory'])
        else:
            changed = False
        key = (s['state_key'], norm(s['action']))
        if changed and key not in seen:
            seen.add(key)
            out.append(dict(s=s['state_key'], a=s['action'], d=clean(s.get('delta'))[:SKELETON_DELTA_CHARS],
                            to=steps[i + 1]['state_key'] if i + 1 < len(steps) else None))
    return out


def progress(sk, done):
    """Index of the last step of skeleton sk already repeated in this trial (done = {(state, norm action)}), or -1."""
    p = -1
    for i, x in enumerate(sk):
        if (x['s'], norm(x['a'])) in done:
            p = i
    return p


def memory_candidates(skeletons, done, tried, s, valid, proposals, m):
    """Up to m skeleton actions for state s (see the module docstring, inject). A next step may come from another
    state when it is in the valid list; the fill by frequency takes steps done at s only. A step that led into s
    from another state (a move to where the agent already is) is never taken."""
    valid_n = {norm(v) for v in valid or []}
    taken = {norm(c) for c in proposals}
    out = []

    def usable(x, anywhere):
        a = norm(x['a'])
        here = x['s'] == s or (anywhere and a in valid_n)
        into_s = x.get('to') == s and x['s'] != s
        return (here and not into_s and (s, a) not in tried and a not in taken
                and a not in {norm(o) for o in out})

    for j in sorted(skeletons, reverse=True):  # the next step of each earlier trial, latest trial first
        sk = skeletons[j]
        nxt = next((x for x in sk[progress(sk, done) + 1:] if usable(x, True)), None)
        if nxt is not None and len(out) < m:
            out.append(nxt['a'])
    count, first, text = Counter(), {}, {}
    for j in sorted(skeletons):
        for i, x in enumerate(skeletons[j]):
            if usable(x, False):
                a = norm(x['a'])
                count[a] += 1
                first.setdefault(a, (j, i))
                text.setdefault(a, x['a'])
    for a in sorted(count, key=lambda a: (-count[a], first[a])):
        if len(out) >= m:
            break
        if a not in {norm(o) for o in out}:
            out.append(text[a])
    return out[:m]


def procedure_text(j, sk, done):
    """Teacher j's procedure sentence (see the module docstring, procedure), or None for an empty skeleton."""
    if not sk:
        return None
    shown = sk[:PROCEDURE_MAX_STEPS]
    steps = '; '.join(f"{i}. {x['a']} ({x['s']})" + (f" -> {x['d']}" if x['d'] else '')
                      for i, x in enumerate(shown, 1))
    did = [i for i, x in enumerate(shown, 1) if (x['s'], norm(x['a'])) in done]
    p = progress(shown, done)
    nxt = next(((i, x) for i, x in enumerate(shown, 1) if i - 1 > p and (x['s'], norm(x['a'])) not in done), None)
    text = f'in attempt {j}, the environment changed after these actions, in this order: {steps}.'
    text += (f" In this attempt you have already done step{'s' if len(did) > 1 else ''} {', '.join(map(str, did))}."
             if did else ' In this attempt you have done none of these steps yet.')
    text += (f" The next step in attempt {j} was step {nxt[0]}: {nxt[1]['a']} ({nxt[1]['s']})." if nxt
             else f' This attempt has already done every later step of attempt {j}.')
    return text


ROOM_CHARS = 40
SCORE_BLOCK_MAX = 25


def room_of(step):
    """The location's full name: the first line of the look probe ('Living Room'), or the state key when that line is
    not a name (dark rooms: 'It is pitch black. ...')."""
    first = (step.get('location') or '').strip().split('\n')[0].strip()
    return first if first and len(first) <= ROOM_CHARS and not first.endswith(('.', '!', '?')) else step['state_key']


def score_events(steps, ended):
    """The steps of one trial that changed the score, in order (see the module docstring, score options). pre = the
    world-changing actions done since the agent came to that location (first occurrence each, in order)."""
    out, seg = [], []  # seg: world-changing actions since the agent came to the current state
    for i, s in enumerate(steps):
        if i and steps[i - 1]['state_key'] != s['state_key']:
            seg = []
        if s.get('reward'):
            out.append(dict(step=s['index'], s=s['state_key'], room=room_of(s), a=s['action'], r=s['reward'],
                            total=s.get('score'), pre=[a for a in seg if norm(a) != norm(s['action'])],
                            end=bool(ended and i == len(steps) - 1)))
        if s.get('world_change') and norm(s['action']) not in {norm(a) for a in seg}:
            seg.append(s['action'])
    return out


PRE_MAX = 2
ALSO_MAX = 2


def score_union(events_by_trial, scores):
    """Union of the score events of the earlier trials, one entry per (location, score change): the same location and
    change is taken as the same puzzle solved with other words ('ask technician about gates' / '... about security').
    a = its most frequent action (ties: from the best trial), also = the other actions that did it, pre = the actions
    done before it at that location in at least 2 and at least half of its occurrences (at most the last PRE_MAX, in
    the order of the best occurrence), trials = the attempts it occurred in, end = it ended the game."""
    by = {}
    for j in sorted(events_by_trial):
        for e in events_by_trial[j]:
            u = by.setdefault((e['s'], e['r']), dict(s=e['s'], r=e['r'], occ=[]))
            u['occ'].append((j, e))
    out = []
    for u in by.values():
        occ = u.pop('occ')
        best = max(occ, key=lambda x: (scores.get(x[0], 0), x[0]))[1]
        n_a, text = Counter(), {}
        for j, e in occ:
            n_a[norm(e['a'])] += 1
            text.setdefault(norm(e['a']), e['a'])
        text[norm(best['a'])] = best['a']
        acts = sorted(n_a, key=lambda a: (-n_a[a], a != norm(best['a'])))
        n_pre = Counter(norm(a) for _, e in occ for a in {norm(x): x for x in e['pre']}.values())
        keep = {a for a, c in n_pre.items() if c >= 2 and 2 * c >= len(occ) and a not in n_a}
        pre = [a for a in best['pre'] if norm(a) in keep]
        if len(pre) < len(keep):  # kept actions missing from the best occurrence: from the others, in their order
            for _, e in occ:
                pre += [a for a in e['pre'] if norm(a) in keep and norm(a) not in {norm(x) for x in pre}]
        out.append(dict(u, room=best['room'], a=text[acts[0]], also=[text[a] for a in acts[1:]],
                        pre=pre[-PRE_MAX:], trials=sorted({j for j, _ in occ}), end=any(e['end'] for _, e in occ),
                        mean_step=sum(e['step'] for _, e in occ) / len(occ)))
    return out


def score_block_text(union, n_trials, j, scores):
    """The score block of teacher j (see the module docstring, score_block)."""
    if not union:
        return ''
    keep = sorted(union, key=lambda u: (-len(u['trials']), -u['r']))[:SCORE_BLOCK_MAX]
    lines = []
    for u in sorted(keep, key=lambda u: u['mean_step']):
        acts = (', '.join(u['pre']) + ', then ' if u['pre'] else '') + u['a']
        also = f" (also worked: {', '.join(u['also'][:ALSO_MAX])})" if u['also'] else ''
        end = ', the game ended' if u['end'] else ''
        lines.append(f"- {u['room']}: {acts}{also} -> {u['r']:+g}{end} (in {len(u['trials'])} of {n_trials} attempts)")
    best = max(scores, key=lambda x: (scores[x], x))
    return ('POINTS SCORED IN YOUR PREVIOUS ATTEMPTS AT THIS TASK (location: actions -> score change; in the order '
            'they usually happen):\n' + '\n'.join(lines) +
            f"\nAttempt {j}, whose facts follow, ended with score {scores[j]:g}; the best attempt so far (attempt "
            f"{best}) scored {scores[best]:g}.\n\n")


def score_weights(scores):
    """accum score_w: w_j = exp(z_j), z_j = (score_j - mean) / std over the earlier trials (all 1 if std = 0)."""
    if not scores:
        return {}
    v = list(scores.values())
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / len(v))
    return {j: math.exp((x - m) / sd) if sd > 0 else 1.0 for j, x in scores.items()}


class TextSkillAgent(SkillAgent):
    def __init__(self, args, bench, inject=0, procedure=False, k_after=None, score_block=False, inject_score=0,
                 facts='writer', inject_records=0, **kw):
        super().__init__(args, **kw)
        assert bench in SYS, bench
        self.bench = bench
        self.inject, self.procedure, self.k_after = inject, procedure, k_after
        self.score_block, self.inject_score = score_block, inject_score
        assert facts in ('writer', 'records') and (facts == 'records' or not inject_records)
        assert facts == 'writer' or not (inject or inject_score or score_block or procedure or k_after), 'one method at a time'
        self.facts, self.inject_records = facts, inject_records
        self.rec_trials, self._rt_log = {}, {}
        self.k_first = args.top_actions
        self.skeletons, self.done_changed, self._info = {}, set(), {}
        self._n_base, self._injected, self._score_injected = None, [], []
        self.trial_weights, self.trial_scores, self.union = None, {}, []

    def start_trial(self, trial, skills_by_trial, seed=None, env_notes=None, skeletons=None, events=None,
                    scores=None, records=None, rec_trials=None):
        super().start_trial(trial, skills_by_trial, seed=seed, env_notes=env_notes, records=records)
        self.recent = []  # (action, reaction) of this trial
        self.rec_trials = {j: v for j, v in sorted((rec_trials or {}).items()) if j < trial}  # rt.make_records
        self.rec_ended = rt.ended_actions(self.rec_trials.values())
        if self.facts == 'records':
            assert sorted(self.rec_trials) == list(range(1, trial)), (trial, sorted(self.rec_trials))
            self.counters.update(n_first_dropped=0)
        self.counters.update(n_offlist_candidates=0)
        self.skeletons = {j: v for j, v in (skeletons or {}).items() if j < trial}
        self.done_changed = set()  # (state, norm action) after which the environment changed, this trial
        self.done_scored, self.tries = set(), Counter()  # (state, score change) / (state, norm action) tries, this trial
        self.trial_scores = {j: x for j, x in (scores or {}).items() if j < trial}
        self.union = score_union({j: v for j, v in (events or {}).items() if j < trial}, self.trial_scores)
        self.trial_weights = score_weights(self.trial_scores) if self.accum == 'score_w' else None
        if self.k_after:
            self.args.top_actions = self.k_after if trial > 1 else self.k_first
        # after_step runs for every arm, so its counters are set for every arm (not only the pilot ones)
        self.counters.update(n_injected=0, n_injected_chosen=0, n_world_change=0,
                             n_score_injected=0, n_score_injected_chosen=0)

    def record_lists(self):
        """{j: the three lists of trial j now} (rt.teacher_lists)."""
        return {j: rt.teacher_lists(rec, self.rec_ended, self.executed) for j, rec in self.rec_trials.items()}

    def record_candidates(self, s, valid, proposals):
        """inject_records: the actions to add, and for each the trials j whose first list has it."""
        todo = {j: {r['key'] for r in lists[0]} for j, lists in self.record_lists().items()}
        first = memory_candidates(self.skeletons, self.done_changed, self.executed, s, valid, proposals,
                                  self.inject_records + len(self.rec_ended))
        # a next step from another place can have been tried there in this trial without effect: then no first list has it
        keep = [a for a in first if any(norm(a) in x for x in todo.values())]
        self.counters['n_first_dropped'] += len(first) - len(keep)
        added = rt.added_candidates(list(self.rec_trials.values()), keep, s,
                                    rt.words(self._info.get('look'), self._info.get('inv'), self._obs),
                                    {a for p, a in self.executed if p == s}, proposals, m=self.inject_records)
        source = [[j for j, x in todo.items() if norm(a) in x] for a in added]
        assert all(source), f'an added action without a record: {added} {source}'
        assert len(proposals) + len(added) <= 9, 'the candidate number must stay one token'
        return added, source

    def record_blocks(self):
        lists = self.record_lists()
        blocks = {j: rt.teacher_block(j, x) for j, x in lists.items()}
        self._rt_log.update(f_lines={str(j): [len(y) for y in x] for j, x in lists.items()},
                            f_chars={str(j): len(b) for j, b in blocks.items()})
        return blocks

    def facts_block(self):
        return ''.join(self.record_blocks().values()) if self.facts == 'records' else None

    def record_terms(self, sys_prompt, context, candidates, log_p):
        ratios, r_all = [], {}
        for j, block in self.record_blocks().items():
            if not block or self.beta == 0:
                ratios.append((j, None))
                continue
            r_all[j] = centered(self.score(sys_prompt, context, candidates, block=block), log_p)
            self.counters['n_teacher_calls'] += 1
            ratios.append((j, r_all[j]))
        return ratios, r_all, []

    def teacher_terms(self, sys_prompt, context, candidates, s, log_p):
        if self.facts == 'records':
            return self.record_terms(sys_prompt, context, candidates, log_p)
        if not self.score_block:
            return super().teacher_terms(sys_prompt, context, candidates, s, log_p)
        assert not self.env_notes
        ratios, r_all, masked = [], {}, []
        for j in sorted(self.skills):
            f = self.skills_for(j, s)
            if not f:
                ratios.append((j, None))
                continue
            if self.use_mask and (j, s) in self.mask_off:
                masked.append(j)
                ratios.append((j, None))
                continue
            block = (score_block_text(self.union, len(self.trial_scores), j, self.trial_scores)
                     + SKILL_BLOCK.format(skills='\n'.join(f'- {t}' for t in f)) + '\n')
            r = centered(self.score(sys_prompt, context, candidates, block=block), log_p)
            self.counters['n_teacher_calls'] += 1
            r_all[j] = r
            ratios.append((j, r))
        return ratios, r_all, masked

    def score_candidates(self, s, proposals):
        """inject_score: up to M actions from the earlier score events at s (see the module docstring)."""
        taken, out = {norm(c) for c in proposals}, []
        done = lambda a: (s, norm(a)) in self.done_changed or self.tries[(s, norm(a))] >= 2  # noqa: E731
        for u in sorted((u for u in self.union if u['s'] == s and u['r'] > 0), key=lambda u: (-u['r'], -len(u['trials']))):
            if len(out) >= self.inject_score:
                break
            if (s, u['r']) in self.done_scored:  # this trial already got this change here
                continue
            first = not self.tries[(s, norm(u['a']))] and not done(u['a'])
            x = u['a'] if first else next((a for a in u['pre'] + [u['a']] + u['also'] if not done(a)), None)
            if x is not None and norm(x) not in taken and norm(x) not in {norm(o) for o in out}:
                out.append(x)
        return out

    def after_step(self, prev_info, info, done):
        """Pilot bookkeeping after env.step and observe: the world change of the executed action, the injection."""
        tr = self.trace[-1]
        changed = (not done) and world_changed(prev_info, info)
        key = (tr['state_key'], norm(tr['candidates'][tr['chosen']]))
        if changed:
            self.done_changed.add(key)
            self.counters['n_world_change'] += 1
        if info.get('score') != prev_info.get('score') and None not in (info.get('score'), prev_info.get('score')):
            self.done_scored.add((tr['state_key'], info['score'] - prev_info['score']))
        self.tries[key] += 1
        n_sk = (self._n_base or 0) + len(self._injected) - len(self._score_injected)  # score injections come last
        chose_injected = self._n_base is not None and self._n_base <= tr['chosen'] < n_sk  # skeleton actions (inject)
        self.counters['n_injected_chosen'] += chose_injected
        chose_score = bool(self._score_injected) and tr['chosen'] >= n_sk
        self.counters['n_score_injected_chosen'] += chose_score
        tr.update(world_change=changed, n_proposed=self._n_base, injected=list(self._injected),
                  injected_chosen=chose_injected, score_injected=list(self._score_injected),
                  score_injected_chosen=chose_score, **self._rt_log)

    # ── environment hooks ───────────────────────────────────────────────────
    def state_of(self, info):
        return info['state_key']

    def delta_of(self, prev_observation, observation):
        return delta_text(prev_observation, observation)

    def observe(self, prev_observation, observation):
        d = super().observe(prev_observation, observation)
        tr = self.trace[-1]
        self.recent.append((tr['candidates'][tr['chosen']], observation))
        return d

    def _add_to_game_history(self, state_node, action, full_response, info):
        self.game_history.append(dict(state=state_node.state, action=action))

    # ── prompt ──────────────────────────────────────────────────────────────
    def get_prompts(self, state_node, info=None):
        info = info or {}
        self._info, self._obs = info, state_node.state
        k = self.args.top_actions
        start = max(0, len(self.recent) - RECENT)
        recent = '\n'.join(f'Step {start + i}: {a} -> {clean(o)[:OBS_CHARS]}'
                           for i, (a, o) in enumerate(self.recent[start:])) or 'none'
        opt = []
        for i in range(1, k + 1):
            opt.append(f'    "reasoning{i}": "Why this action helps now",')
            opt.append(f'    "option{i}": "one command",')
            if self.args.confidence_mode == 'verbalized':
                opt.append(f'    "confidence{i}": 80,')
        conf = (f'\n- confidence1 + ... + confidence{k} MUST equal 100, with meaningful differences'
                if self.args.confidence_mode == 'verbalized' else '')
        user = f"""TASK GOAL: {state_node.goal_text}

RECENT STEPS (action -> what the environment returned):
{recent}

INVENTORY: {info.get('inv') or 'unknown'}

LOCATION: {info.get('look') or 'unknown'}

CURRENT OBSERVATION: {state_node.state}

{info.get('reference', '')}

TASK:
1. Analyze progress: what has been achieved, and what is the next objective?
2. Propose {k} different next actions, each one command the game accepts.

RESPONSE FORMAT (JSON):
{{
    "progress_analysis": "What you've achieved and current challenges",
    "next_objective": "Your next goal",
{chr(10).join(opt)}
    "best_action": 1
}}

IMPORTANT:
- Each option is a single command, not a sentence or a list
- Don't repeat actions that had no effect or create loops{conf}
"""
        return SYS[self.bench], user, ''

    # ── proposal ────────────────────────────────────────────────────────────
    def propose(self, sys_prompt, user_prompt, valid, goal):
        step = len(self.trace)
        kw = dict(seed=(self.seed * 1000 + step) * 10) if self.seed_llm and self.seed is not None else {}
        res = chat_completion_with_retries(
            model=self.args.llm_model, sys_prompt=sys_prompt, prompt=user_prompt, max_tokens=1500,
            temperature=self.args.llm_temperature, response_format=self._response_format(),
            base_url=self.args.llm_base_url, enable_thinking=False, **kw)
        proposal_raw = response_text(res)
        parsed = extract_json_from_response(proposal_raw) or {}
        valid_n = {norm(v) for v in valid or []}
        candidates, seen = [], set()
        for i in range(1, self.args.top_actions + 1):
            opt = clean(parsed.get(f'option{i}'))
            if not opt or norm(opt) in seen or (self.bench == 'sciworld' and norm(opt) == 'reset task'):
                continue
            seen.add(norm(opt))
            candidates.append(opt)
            if valid_n and norm(opt) not in valid_n:
                self.counters['n_offlist_candidates'] += 1
        if not parsed:
            self.counters['n_json_parse_failures'] += 1
        if not candidates:
            candidates = [FALLBACK[self.bench]]
        self._n_base, self._injected, self._score_injected = len(candidates), [], []
        if self.inject and self.skeletons:
            self._injected = memory_candidates(self.skeletons, self.done_changed, self.executed,
                                               self._info.get('state_key'), valid, candidates, self.inject)
            candidates = candidates + self._injected
            self.counters['n_injected'] += len(self._injected)
        self._rt_log = {}
        if self.facts == 'records':
            source = []
            if self.inject_records and self.rec_trials:
                self._injected, source = self.record_candidates(self._info.get('state_key'), valid, candidates)
                candidates = candidates + self._injected
                self.counters['n_injected'] += len(self._injected)
            self._rt_log = dict(injected_from=source)
        if self.inject_score and self.union:
            self._score_injected = self.score_candidates(self._info.get('state_key'), candidates)
            candidates = candidates + self._score_injected
            self._injected = self._injected + self._score_injected
            self.counters['n_score_injected'] += len(self._score_injected)
        return candidates, proposal_raw
