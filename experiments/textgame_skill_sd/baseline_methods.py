"""Reflexion, AWM and ACE for the text games (GUIDE_TGB.md), and the LLM roles they and JitRL share.

Each method steers the JSON actor of baseline_agents.GuideJSONAgent (the actor of our method, same proposal and
label scoring) through one text, `guide`, placed in the actor's system prompt. Ported from
  Reflexion, AWM  /workspace/jitrl-release/experiments/alfworld_baselines/methods.py (5 consecutive trials per task,
                  no environment reward, the same LLM judges success from one YES/NO token)
  ACE             /workspace/boosting/baselines/methods.py class ACE (online, label-free: Reflector + Curator, ADD
                  operations of ace-appworld playbook.py, vendored in ace_playbook.py)
with only the environment wording changed (prompts/baselines/*.txt).

  Reflexion  scope task:  after a trial judged failed, a new plan (official ALFWorld reflection query and its two
             few-shot examples); the last 3 plans of this task are the guide of the next trial.
  AWM        scope group (Jericho: the game; ScienceWorld: the task type), online: after a trial judged successful,
             the workflow set is re-induced from that trajectory; the set carries over to the next trial and task.
  ACE        scope group, online: after every trial the Reflector diagnoses the trajectory against the playbook and
             the Curator adds bullets; the playbook carries over to the next trial and task.

No role ever sees the environment score or success: they read the transcript (commands and the environment's text).
Every method keeps its state as a JSON-able dict so a stream resumes from the last saved trial.
"""
import json
import math
import re
from pathlib import Path

import ace_playbook as ace
from src.openai_helpers import get_client

HERE = Path(__file__).resolve().parent
P = {p.stem: p.read_text() for p in (HERE / 'prompts/baselines').glob('*.txt')}
ROLE_MAX_TOKENS = 4096
TRANSCRIPT_OBS_CHARS = 500

ENV = {  # wording of the role prompts
    'jericho': dict(env='a text adventure game (interactive fiction)', agent='text adventure game player',
                    agent_article='an agent playing a text adventure game',
                    examples='for example: getting into a building, finding and taking an object, unlocking and '
                             'opening a door, lighting a light source, solving a recurring kind of puzzle'),
    'sciworld': dict(env='ScienceWorld, a text-based simulation of science experiments',
                     agent='ScienceWorld science-experiment agent',
                     agent_article='an agent doing science experiments in ScienceWorld',
                     examples='for example: going to a room, finding and taking an object or tool, focusing on the '
                              'task object, heating or cooling a substance, measuring with a thermometer, mixing, '
                              'planting a seed, connecting a circuit'),
}
AWM_HEAD = {
    'jericho': 'Use these workflows induced from earlier episodes of this game when they apply.',
    'sciworld': 'Use these workflows induced from previously solved tasks of this kind when they apply.',
}


def fill(template, **kw):
    for k, v in kw.items():
        template = template.replace('{{' + k + '}}', str(v))
    return template


def transcript(init_obs, steps):
    """ReAct/Reflexion-style log: the first observation, then `> command` / reply lines (replies clipped)."""
    lines = [init_obs.strip()]
    for s in steps:
        lines += [f"> {s['action']}", (s['next_observation'] or '').strip()[:TRANSCRIPT_OBS_CHARS]]
    return '\n'.join(lines)


# ---- LLM roles (the actor model, thinking off) ---------------------------------------------------------------------
class Roles:
    def __init__(self, base_url, model):
        self.client, self.model = get_client(base_url), model

    def _chat(self, messages, retries=5, extra_body=None, **kw):
        last = None
        body = dict(chat_template_kwargs=dict(enable_thinking=False), **(extra_body or {}))
        for _ in range(retries):
            try:
                return self.client.chat.completions.create(model=self.model, messages=messages, extra_body=body, **kw)
            except Exception as e:  # noqa: BLE001  transient server errors; context overflow is re-raised below
                last = e
                if 'maximum context length' in str(e):
                    raise
                print(f'[roles] {type(e).__name__}: {str(e)[:200]}', flush=True)
        raise RuntimeError(f'LLM call failed: {last}')

    def call(self, prompt, temperature=0.0, max_tokens=ROLE_MAX_TOKENS, seed=None):
        """Free-form text of one completion (reflection, workflow induction, ACE roles)."""
        kw = dict(seed=seed) if seed is not None else {}
        res = self._chat([{'role': 'user', 'content': prompt}], temperature=temperature, max_tokens=max_tokens, **kw)
        return (res.choices[0].message.content or '').strip()

    def yes_no(self, prompt):
        """p(YES) from the top-20 log-probs of one T=0 token (jitrl-release alfworld_baselines judge)."""
        res = self._chat([{'role': 'user', 'content': prompt}], temperature=0.0, max_tokens=1, logprobs=True,
                         top_logprobs=20)
        top = res.choices[0].logprobs.content[0].top_logprobs
        found = {}
        for cand in top:
            found.setdefault(cand.token.strip().upper(), cand.logprob)
        floor = min(c.logprob for c in top) - 1.0
        yes, no = found.get('YES', floor), found.get('NO', floor)
        p = 1.0 / (1.0 + math.exp(no - yes))
        return dict(p_success=p, judged_success=p > 0.5, label_missing=[k for k in ('YES', 'NO') if k not in found])

    def step_scores(self, sys_prompt, user_prompt, actions, allowed=None, budgets=(6000, 12000, 18000),
                    temperature=0.3, seed=None):
        """JitRL hindsight step scores (boosting/baselines/common.py step_scores). Returns (scores, reasons, log);
        scores is None when every budget failed (the episode then does not enter the memory).

        The output follows STEP_SCORE_SCHEMA as a grammar with no whitespace between JSON tokens
        (step_score_grammar): under the schema, xgrammar allows unbounded whitespace between tokens and the model
        filled the budget with newlines (s5090, 12/18: 317 of 323 parse failures). A budget larger than the context
        left after the prompt is cut to fit (fit_budget), as the server would otherwise reject the request."""
        log = []
        for attempt, budget in enumerate(budgets, 1):
            prompt = user_prompt
            if attempt > 1:
                prompt += ('\nFormatting correction: Return exactly one row for EVERY indexed action below. Repeated '
                           'identical actions are distinct executions; do not merge them. Keep each action at its '
                           'original step index.\n' + '\n'.join(f'{i}: {a}' for i, a in enumerate(actions)))
            grammar = step_score_grammar(len(actions) if attempt > 1 else None, allowed)
            messages = [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': prompt}]
            kw = dict(seed=seed) if seed is not None else {}
            max_tokens = budget
            try:
                try:
                    res = self._chat(messages, retries=2, temperature=temperature, max_tokens=max_tokens,
                                     extra_body=dict(guided_grammar=grammar), **kw)
                except Exception as e:  # noqa: BLE001  only a context overflow is retried, with the budget that fits
                    max_tokens = fit_budget(str(e))
                    if max_tokens is None:
                        raise
                    res = self._chat(messages, retries=2, temperature=temperature, max_tokens=max_tokens,
                                     extra_body=dict(guided_grammar=grammar), **kw)
                ch = res.choices[0]
                items = decode_scores(ch.message.content or '', len(actions))
                scores = [max(-10.0, min(10.0, float(it['score']))) for it in items]
                if allowed is not None and any(s not in allowed for s in scores):
                    raise ValueError('score outside the rubric')
                log.append(dict(attempt=attempt, max_tokens=max_tokens, ok=True, finish_reason=ch.finish_reason))
                return scores, [it['detailed_reasoning'] for it in items], log
            except Exception as e:  # noqa: BLE001  context overflow, parse errors: next budget
                log.append(dict(attempt=attempt, max_tokens=max_tokens, ok=False,
                                error=f'{type(e).__name__}: {str(e)[:300]}'))
        return None, None, log


STEP_SCORE_SCHEMA = {
    'type': 'json_schema',
    'json_schema': {
        'name': 'step_analysis_scores',
        'strict': True,
        'schema': {
            'type': 'object',
            'properties': {
                'step_analysis': {
                    'type': 'array',
                    'items': {
                        'type': 'object',
                        'properties': {'step': {'type': 'integer'}, 'action': {'type': 'string'},
                                       'detailed_reasoning': {'type': 'string'}, 'score': {'type': 'number'}},
                        'required': ['step', 'action', 'detailed_reasoning', 'score'],
                        'additionalProperties': False,
                    },
                },
                'overall_assessment': {'type': 'string'},
            },
            'required': ['step_analysis', 'overall_assessment'],
            'additionalProperties': False,
        },
    },
}


def step_score_grammar(n_rows=None, allowed=None):
    """STEP_SCORE_SCHEMA as a GBNF grammar with no whitespace between JSON tokens. Strings are [^"\\\n]*: spaces
    are kept, a quote, backslash or raw newline is not (the escape-aware string rule ran at 5 tok/s against 52 for
    this one on an idle server, 12/18). n_rows fixes the number of rows, as minItems = maxItems on the retries.
    allowed (the rubric levels) makes the score one of those values; without it, any number."""
    rows = 'row ("," row)*' if n_rows is None else ' "," '.join(['row'] * n_rows)
    if allowed is None:
        score = 'score ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)?'
    else:
        levels = {int(v) if float(v).is_integer() else float(v) for v in allowed}
        score = 'score ::= ' + ' | '.join(f'"{v}"' for v in sorted(levels, key=lambda v: (-len(str(v)), v)))
    return '\n'.join([
        r'root ::= "{\"step_analysis\":[" ' + rows + r' "],\"overall_assessment\":" string "}"',
        r'row ::= "{\"step\":" integer ",\"action\":" string ",\"detailed_reasoning\":" string ",\"score\":" score "}"',
        r'string ::= "\"" [^"\\\n]* "\""',
        r'integer ::= "-"? ("0" | [1-9] [0-9]*)',
        score, ''])


_CONTEXT_ERROR = re.compile(r'maximum context length is (\d+) tokens.*?\((\d+) in the messages', re.S)


def fit_budget(error_text):
    """The completion budget that fits the server's context after the prompt, from vLLM's overflow message;
    None when the error is not an overflow or nothing fits."""
    m = _CONTEXT_ERROR.search(error_text)
    if not m:
        return None
    left = int(m.group(1)) - int(m.group(2))
    return left if left > 0 else None


def decode_scores(content, expected):
    """Complete step-score rows sorted by step, or ValueError (no score is ever invented)."""
    items = json.loads(content)['step_analysis']
    if not isinstance(items, list) or len(items) != expected:
        raise ValueError(f'{len(items) if isinstance(items, list) else "no"} rows for {expected} steps')
    if sorted(it.get('step') for it in items if isinstance(it, dict)) != list(range(expected)):
        raise ValueError('missing or duplicate step indices')
    for it in items:
        if type(it.get('score')) not in (int, float) or not math.isfinite(it['score']):
            raise ValueError('invalid score')
    return sorted(items, key=lambda it: it['step'])


def judge(roles, bench, goal, trajectory):
    return roles.yes_no(fill(P[f'judge_{bench}'], task=goal, trajectory=trajectory))


# ---- methods -------------------------------------------------------------------------------------------------------
class Method:
    name, scope = 'none', 'task'

    def __init__(self, roles, bench):
        self.roles, self.bench = roles, bench
        self.reset()

    def reset(self):
        pass

    def state(self):
        return {}

    def load(self, state):
        pass

    def guide(self, goal):
        return '', {}

    def after_trial(self, goal, trajectory):
        return {}


class Reflexion(Method):
    name, scope = 'reflexion', 'task'

    def reset(self):
        self.memory = []

    def state(self):
        return dict(memory=self.memory)

    def load(self, state):
        self.memory = list(state['memory'])

    def guide(self, goal):
        if not self.memory:
            return '', dict(n_plans=0)
        body = '\n'.join(f'Trial {i}:\n{m}' for i, m in enumerate(self.memory[-3:]))
        return f'Your memory for the task below (plans from your past attempts):\n{body}', dict(n_plans=len(self.memory[-3:]))

    def after_trial(self, goal, trajectory):
        verdict = judge(self.roles, self.bench, goal, trajectory)
        log = dict(judge=verdict, reflection=None)
        if not verdict['judged_success']:
            query = ('You will be given the history of a past experience in which you were placed in an environment and '
                     'given a task to complete. You were unsuccessful in completing the task. Do not summarize your '
                     'environment, but rather think about the strategy and path you took to attempt to complete the task. '
                     'Devise a concise, new plan of action that accounts for your mistake with reference to specific '
                     'actions that you should have taken. For example, if you tried A and B but forgot C, then devise a '
                     'plan to achieve C with environment-specific actions. You will need this later when you are solving '
                     'the same task. Give your plan after "Plan". Here are two examples:\n\n'
                     f"{P['reflexion_few_shot_examples']}\n\nTask: {goal}\n{trajectory}\nSTATUS: FAIL")
            memory = self.memory[-3:]
            if memory:
                query += '\n\nPlans from past attempts:\n' + ''.join(f'Trial #{i}: {m}\n' for i, m in enumerate(memory))
            query += '\n\nNew plan:'
            log['reflection'] = self.roles.call(query)
            self.memory.append(log['reflection'])
        return log


class AWM(Method):
    name, scope = 'awm', 'group'

    def reset(self):
        self.workflows = ''

    def state(self):
        return dict(workflows=self.workflows)

    def load(self, state):
        self.workflows = state['workflows']

    def guide(self, goal):
        if not self.workflows:
            return '', dict(workflow_chars=0)
        return f'{AWM_HEAD[self.bench]}\n{self.workflows}', dict(workflow_chars=len(self.workflows))

    def after_trial(self, goal, trajectory):
        verdict = judge(self.roles, self.bench, goal, trajectory)
        log = dict(judge=verdict, induced=None)
        if verdict['judged_success']:
            prompt = fill(P['awm_induce'], workflows=self.workflows or '(none)', task=goal, trajectory=trajectory,
                          **ENV[self.bench])
            out = self.roles.call(prompt).replace('<<<WORKFLOWS_START>>>', '').replace('<<<WORKFLOWS_END>>>', '').strip()
            if 'Workflow' in out:
                self.workflows = out
                log['induced'] = out
        return log


class ACE(Method):
    name, scope = 'ace', 'group'
    INITIAL = '## STRATEGIES AND HARD RULES\n## VERIFICATION CHECKLIST\n## OTHERS'
    GUIDE = ('PLAYBOOK (strategies accumulated from earlier attempts; use the bullets that apply to the current '
             'situation):\n{playbook}')

    def reset(self):
        self.playbook = self.INITIAL

    def state(self):
        return dict(playbook=self.playbook)

    def load(self, state):
        self.playbook = state['playbook']

    def has_bullets(self):
        return any(line.lstrip().startswith('[') for line in self.playbook.splitlines())

    def guide(self, goal):
        text = self.GUIDE.format(playbook=self.playbook) if self.has_bullets() else ''
        return text, dict(playbook_chars=len(self.playbook))

    def after_trial(self, goal, trajectory):
        reflection = self.roles.call(fill(P['ace_reflector'], task=goal, trajectory=trajectory, playbook=self.playbook,
                                          **ENV[self.bench]))
        curator_raw = self.roles.call(fill(P['ace_curator'], question_context=goal, current_playbook=self.playbook,
                                           final_generated_code=trajectory, guidebook=reflection, **ENV[self.bench]))
        parsed = ace.extract_json_from_text(curator_raw, 'operations')
        ops, error = [], None
        if isinstance(parsed, dict) and isinstance(parsed.get('operations'), list):
            ops = [op for op in parsed['operations'] if isinstance(op, dict) and op.get('type') == 'ADD']
        else:
            error = 'Curator JSON invalid; skipped (ACE behaviour)'
        self.playbook, _ = ace.apply_curator_operations(self.playbook, ops, ace.get_next_global_id(self.playbook))
        return dict(reflection=reflection, curator_raw=curator_raw, operations=ops, curator_error=error)


METHODS = {m.name: m for m in (Reflexion, AWM, ACE)}
