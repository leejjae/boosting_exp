"""Per-trial self-teachers on state-retrieved, non-overlapping skills (specification_skill.md).

Step t of trial k (teachers j = 1..k-1, oldest first):
  s_t   = (location with id, held object)                                  evidence.state_key
  f_j(s_t) = skills of trial j whose key is s_t (sorted by text)
  q_j   = pi_1(. | h_t, f_j(s_t)),  r_j = log q_j - log pi_1, minus its median over C_t   (spec 3.3)
  R     = accumulate(r_1..r_{k-1})  (action-wise EMA by default, spec 3.4)
  a_t   = argmax_a  log pi_1(a) + beta * R(a)
After env.step: if the reaction is NO_CHANGE, every j with r_j(a_t) > eps is switched
off at s_t for the rest of this trial (spec 3.5; mask_eps overrides eps here).

boosting_exp additions (defaults reproduce the imported runs): accum 'action_wmean' = |r|-weighted mean per
action (specification_Rk_revision.md, same code as experiments/webarena_skill_sd/agent_web.py), mask_eps, and
seed_llm = the sampled proposal call carries seed (trial seed * 1000 + step) * 10, as WebArena's --seed_llm.

Modes (spec 8.1): proposed (above) | st_all (one teacher with f_1..f_{k-1}(s_t), select
argmax log q) | st_recent (one teacher with f_{k-1}(s_t)). Trial 1 = pi_1 for all modes.

Scoring (spec 5.3): label = one-token candidate-number logprob (the Method-1 pipeline,
shares the prompt prefix in the KV cache) | token = summed logprob of the action string
tokens via /v1/completions echo (vLLM 0.9.2 bypasses the prefix cache for these).
Both are renormalized over C_t.

Environment memory (start_trial(env_notes=...), specification_memory.md 3.5): teacher j = 0 is pi_1 with the guidance
sentence + all of f_0 (no lookup by state), accumulated and switched off exactly like a trial teacher, from trial 1 on
when f_0 is not empty. Logged per step: env_n, env_hit (executed pair is an entry), env_match (same reaction).

Mode records (specification_env_reward.md; experiments/env_reward.py): no skills. The same candidates are scored
three times, with nothing (log_p), with every record of the earlier trials (log_f) and with the already tried
candidates, response hidden (log_f0); rule self_teacher | env_reward (beta) | penalty (penalty_c) picks the argmax.
"""
import math
from statistics import median

from src.action_utils import repair_action
from src.openai_helpers import chat_completion_with_retries, extract_json_from_response, get_client, response_text
from experiments.alfworld_ace_sd.agent import SCORING_TAIL, AceSelfDistillAgent
from evidence import NO_CHANGE, START, did_not_work, delta, next_location, norm, state_key

ACCUM = ('action_ema', 'sum', 'global_ema', 'action_mean', 'action_wmean', 'ema', 'score_w')
MODES = ('proposed', 'st_all', 'st_recent', 'records')

SKILL_BLOCK = """FACTS OBSERVED IN YOUR PREVIOUS ATTEMPTS AT THIS TASK (at this location):
{skills}

Use these facts when choosing the action.
"""

TOKEN_TAIL = """CANDIDATE ACTIONS:
{candidates}

Which candidate is the best next action? Answer with the action text exactly as written."""


def accumulate(ratios, rule, lam, eps, n, weights=None):
    """ratios: [(j, r_j or None)] oldest first; None = trial j says nothing here (no skill / switched off).
    weights: {j: w_j > 0}, rule 'score_w' only (the text games' score-weighted teachers, tools/tgab.sh).

    Returns (R, cases, ema_same_dir) where cases[a] = [n_silent, n_first, n_ema] and
    ema_same_dir[a] = [n_same, n_opposite] for EMA updates (spec 6).
    """
    R = [0.0] * n
    spoken = [0] * n
    cases = [[0, 0, 0] for _ in range(n)]
    same = [[0, 0] for _ in range(n)]
    if rule == 'score_w':
        # R[a] = sum_j w_j r_j[a] / sum_j w_j over the teachers that speak (r_j not None), every action (no eps).
        # cases / same are filled as for action_wmean (silent = r_j[a] == 0) for the logs.
        num, den = [0.0] * n, 0.0
        for j, r in ratios:
            for a in range(n):
                if r is None or r[a] == 0.0:
                    cases[a][0] += 1
                elif not spoken[a]:
                    cases[a][1] += 1
                else:
                    cases[a][2] += 1
                    same[a][0 if (num[a] > 0) == (r[a] > 0) else 1] += 1
            if r is None:
                continue
            for a in range(n):
                spoken[a] += r[a] != 0.0
                num[a] += weights[j] * r[a]
            den += weights[j]
        return [x / den if den > 0 else 0.0 for x in num], cases, same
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


def chat_text(sys_prompt, prompt):
    """Qwen3 chat template with thinking disabled, ending where the assistant answer starts."""
    return (f'<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n\n</think>\n\n')


class SkillAgent(AceSelfDistillAgent):
    def __init__(self, args, beta=1.0, mode='proposed', accum='action_ema', lam=0.5, eps=0.1,
                 scoring='label', use_mask=True, state_retrieval=True, mask_eps=None, seed_llm=False,
                 rule='self_teacher', penalty_c=0.0, rescore=False):
        super().__init__(args, beta)
        assert mode in MODES and accum in ACCUM and scoring in ('label', 'token')
        self.mode, self.accum, self.lam, self.eps = mode, accum, lam, eps
        self.mask_eps = eps if mask_eps is None else mask_eps  # spec 3.5 threshold (revision sec. 4)
        self.seed_llm, self.seed = seed_llm, None
        self.scoring, self.use_mask, self.state_retrieval = scoring, use_mask, state_retrieval
        self.rule, self.penalty_c, self.rescore = rule, penalty_c, rescore  # mode records only
        self.skills, self.records = {}, []
        self.record_limit = None  # mode records: most characters of the record block (env_reward.select_records)

    # ── trial bookkeeping ────────────────────────────────────────────────────
    def start_trial(self, trial, skills_by_trial, seed=None, env_notes=None, records=None):
        super().start_trial('')
        assert env_notes is None or self.mode == 'proposed', 'env notes: proposed mode only'
        self.env_notes = env_notes if env_notes and env_notes.get('block') else None
        self.env_n = len(env_notes['index']) if env_notes else None
        self.trial, self.seed = trial, seed
        self.skills = {j: list(v) for j, v in skills_by_trial.items() if j < trial}  # f_1..f_{k-1}
        self.records = list(records or [])  # mode records: [(place, action, response)] of trials 1..k-1
        self.mask_off = set()           # (j, s): m_j(s) = 0 for this trial only
        self.location = START
        self.executed = set()           # (s, a) executed in this trial
        self.counters.update(n_steps_with_skill=0, n_mask_events=0, n_repeat_steps=0, n_no_change=0,
                             n_teacher_calls=0, n_score_calls=0, n_env_calls=0, n_env_hit=0, n_env_match=0)

    # Environment hooks (experiments/textgame_skill_sd overrides them; these are the ALFWorld rules).
    def state_of(self, info):
        return state_key(self.location, info.get('inv'))

    def delta_of(self, prev_observation, observation):
        return delta(prev_observation, observation)

    def facts_block(self):
        return None

    def skills_for(self, j, s):
        texts = {x['text'] for x in self.skills.get(j, []) if (not self.state_retrieval or x['key'] == s)}
        return sorted(texts)

    # ── scoring ──────────────────────────────────────────────────────────────
    def _context(self, user_prompt):
        return user_prompt.split('TASK:\n1. Analyze progress')[0]

    def score(self, sys_prompt, context, candidates, skill_texts=None, block=None):
        """log pi_1(a | h, f) over candidates, renormalized. f = skill_texts (None/[] = base); block overrides."""
        if block is None:
            block = (SKILL_BLOCK.format(skills='\n'.join(f'- {t}' for t in skill_texts)) + '\n') if skill_texts else ''
        if self.scoring == 'label':
            tail = SCORING_TAIL.format(candidates='\n'.join(f'{i}. {a}' for i, a in enumerate(candidates, 1)),
                                       labels=', '.join(str(i) for i in range(1, len(candidates) + 1)))
            return self._label_logprobs(sys_prompt, context + block + tail, len(candidates))
        tail = TOKEN_TAIL.format(candidates='\n'.join(f'- {a}' for a in candidates))
        prefix = chat_text(sys_prompt, context + block + tail)
        return self._token_logprobs(prefix, candidates)

    def _token_logprobs(self, prefix, candidates):
        client = get_client(self.args.llm_base_url)
        last = None
        for _ in range(5):
            try:
                res = client.completions.create(model=self.args.llm_model, prompt=[prefix + a for a in candidates],
                                                max_tokens=1, echo=True, logprobs=0, temperature=0.0)
                break
            except Exception as e:  # noqa: BLE001 - transient server errors, retried like chat calls
                last = e
                print(f'[token-score] {type(e).__name__}: {e}', flush=True)
        else:
            raise RuntimeError(f'token scoring failed: {last}')
        L = len(prefix)
        raw = [None] * len(candidates)
        for ch in res.choices:
            a = candidates[ch.index]
            lp = ch.logprobs
            raw[ch.index] = sum(l for o, l in zip(lp.text_offset, lp.token_logprobs)
                                if L <= o < L + len(a) and l is not None)
        m = max(raw)
        norm_c = m + math.log(sum(math.exp(x - m) for x in raw))
        return [x - norm_c for x in raw]

    # ── one step ─────────────────────────────────────────────────────────────
    def propose(self, sys_prompt, user_prompt, valid, goal):
        step = len(self.trace)
        kw = dict(seed=(self.seed * 1000 + step) * 10) if self.seed_llm and self.seed is not None else {}
        res = chat_completion_with_retries(
            model=self.args.llm_model, sys_prompt=sys_prompt, prompt=user_prompt, max_tokens=1500,
            temperature=self.args.llm_temperature, response_format=self._response_format(),
            base_url=self.args.llm_base_url, enable_thinking=False, **kw)
        proposal_raw = response_text(res)
        parsed = extract_json_from_response(proposal_raw) or {}
        candidates = []
        for i in range(1, self.args.top_actions + 1):
            opt = parsed.get(f'option{i}')
            if not opt:
                continue
            opt, repaired = repair_action(opt, valid, goal, self.action_mode)
            if repaired:
                self.counters['n_action_repairs'] += 1
            if opt not in candidates:
                candidates.append(opt)
        if not parsed:
            self.counters['n_json_parse_failures'] += 1
        if not candidates:
            candidates = [valid[0] if valid else 'look']
        return candidates, proposal_raw

    def teacher_terms(self, sys_prompt, context, candidates, s, log_p):
        """Per-trial centered log-ratios at s. Returns ([(j, r_j or None)], {j: r_j}, masked list)."""
        ratios, r_all, masked = [], {}, []
        for j in ([0] if self.env_notes else []) + sorted(self.skills):
            f = ['(f_0)'] if j == 0 else self.skills_for(j, s)
            if not f:
                ratios.append((j, None))
                continue
            if self.use_mask and (j, s) in self.mask_off:
                masked.append(j)
                ratios.append((j, None))
                continue
            if j == 0:
                r = centered(self.score(sys_prompt, context, candidates, block=self.env_notes['block']), log_p)
                self.counters['n_env_calls'] += 1
            else:
                r = centered(self.score(sys_prompt, context, candidates, f), log_p)
            self.counters['n_teacher_calls'] += 1
            r_all[j] = r
            ratios.append((j, r))
        return ratios, r_all, masked

    def records_terms(self, sys_prompt, context, candidates):
        """Mode records: log pi(a|s), log pi(a|s,f), log pi(a|s,f°), same candidates, order and context; an empty
        block is not scored again (= log_p). Returns (scores, log_p, fields for the step log)."""
        import env_reward as er  # experiments/env_reward.py (run_skill.py appends that folder to sys.path)
        f0, tried = er.f0_block(self.records, candidates)
        limit = getattr(self, 'record_limit', None)
        shown = er.select_records(self.records, candidates, self.trace_place, limit) if limit else self.records
        blocks = ('', er.f_block(shown), f0)

        def score_all():
            out, floors = [], []
            for block in blocks:
                before = self.counters['n_label_floor']
                if block or not out:
                    out.append(self.score(sys_prompt, context, candidates, block=block))
                    self.counters['n_score_calls'] += 1
                else:
                    out.append(list(out[0]))
                floors.append(self.counters['n_label_floor'] - before)
            return out, floors

        (log_p, log_f, log_f0), floors = score_all()
        log = dict(log_f=log_f, log_f0=log_f0, tried=tried, n_records=len(self.records), n_floor=floors)
        if limit:
            log['n_records_shown'] = len(shown)
        if self.rescore:  # noise check: the same three prompts once more
            log['again'] = score_all()[0]
        v = None
        if self.rule in ('value', 'value_cap'):
            v = [self.value_of(sys_prompt, context + blocks[1], a) if t else None for a, t in zip(candidates, tried)]
            log['v'] = v
        return er.new_policy(self.rule, log_p, log_f, log_f0, tried, self.beta, self.penalty_c, v), log_p, log

    def value_of(self, sys_prompt, prefix, action):
        """Rule value: log P(Yes) - log P(No) that `action` brings the agent closer to the goal, given the records."""
        import env_reward as er
        from src.openai_helpers import chat_completion_with_retries
        res = chat_completion_with_retries(
            model=self.args.llm_model, sys_prompt=sys_prompt, prompt=prefix + er.VALUE_TAIL.format(action=action),
            max_tokens=1, temperature=0.0, top_logprobs=20, base_url=self.args.llm_base_url, enable_thinking=False)
        self.counters['n_value_calls'] = self.counters.get('n_value_calls', 0) + 1
        return er.yes_no([(c.token, c.logprob) for c in res.choices[0].logprobs.content[0].top_logprobs])

    def generate_action(self, state_node, info=None):
        info = info or {}
        goal, valid = info.get('goal'), info.get('valid', [])
        s = self.state_of(info)
        sys_prompt, user_prompt, _ = self.get_prompts(state_node, info=info)
        candidates, proposal_raw = self.propose(sys_prompt, user_prompt, valid, goal)
        context = self._context(user_prompt)
        n_skill = {j: len(self.skills_for(j, s)) for j in sorted(self.skills)}
        if self.env_notes:
            n_skill = {0: self.env_n, **n_skill}
        if any(n_skill.values()):
            self.counters['n_steps_with_skill'] += 1

        extra = {}
        if self.mode == 'records':
            self.trace_place = s
            scores, log_p, extra = self.records_terms(sys_prompt, context, candidates)
        else:
            log_p = self.score(sys_prompt, context, candidates)
        r_all, masked, R, cases, same, log_q = {}, [], [0.0] * len(candidates), None, None, None
        if self.mode == 'proposed':
            ratios, r_all, masked = self.teacher_terms(sys_prompt, context, candidates, s, log_p)
            R, cases, same = accumulate(ratios, self.accum, self.lam, self.eps, len(candidates),
                                        weights=getattr(self, 'trial_weights', None))
            scores = [lp + self.beta * x for lp, x in zip(log_p, R)]
        elif self.mode != 'records':
            js = sorted(self.skills) if self.mode == 'st_all' else ([max(self.skills)] if self.skills else [])
            f = sorted({t for j in js for t in self.skills_for(j, s)})
            block = self.facts_block()  # text games, --facts records: f_1..f_k as record lists; None = the skills
            if block is not None:
                f = block
                log_q = self.score(sys_prompt, context, candidates, block=block) if block else list(log_p)
            else:
                log_q = self.score(sys_prompt, context, candidates, f) if f else list(log_p)
            if f:
                self.counters['n_teacher_calls'] += 1
            scores = list(log_q)

        j_best = max(range(len(candidates)), key=lambda i: scores[i])
        base_j = max(range(len(candidates)), key=lambda i: log_p[i])
        if j_best != base_j:
            self.counters['n_teacher_changed'] += 1
        action = candidates[j_best]
        self._tried_this_episode.add(action)
        self._add_to_game_history(state_node, action, proposal_raw, info)
        self.trace.append(dict(state_key=s, candidates=candidates, log_p=log_p,
                               r={str(j): r for j, r in r_all.items()}, masked_trials=masked, n_skills=n_skill,
                               R=R, cases=cases, ema_same_dir=same, log_q=log_q, scores=scores,
                               chosen=j_best, base_choice=base_j, proposal_raw=proposal_raw, env_n=self.env_n, **extra))
        return action, proposal_raw

    def observe(self, prev_observation, observation):
        """Call after env.step. Computes Δs, switches terms off (spec 3.5), moves the location key."""
        tr = self.trace[-1]
        s, action = tr['state_key'], tr['candidates'][tr['chosen']]
        d = self.delta_of(prev_observation, observation)
        off = []
        if did_not_work(d):
            self.counters['n_no_change'] += 1
            for j, r in tr['r'].items():
                if r[tr['chosen']] > self.mask_eps and (int(j), s) not in self.mask_off:
                    self.mask_off.add((int(j), s))
                    off.append(int(j))
            self.counters['n_mask_events'] += len(off)
        repeat = (s, norm(action)) in self.executed
        self.executed.add((s, norm(action)))
        if repeat:
            self.counters['n_repeat_steps'] += 1
        tr.update(delta=d, no_change=d == NO_CHANGE, switched_off=off, repeat=repeat)
        if self.env_n is not None:  # spec 6: executed pair in f_0, and the same reaction as the entry
            from env_memory import pair_id
            want = (self.env_notes or {}).get('index', {}).get(pair_id(s, action))
            tr.update(env_hit=want is not None, env_match=None if want is None else want == norm(d))
            self.counters['n_env_hit'] += want is not None
            self.counters['n_env_match'] += bool(want is not None and want == norm(d))
        self.location = next_location(self.location, action, d)
        return d
