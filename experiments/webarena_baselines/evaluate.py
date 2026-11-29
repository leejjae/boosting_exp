"""Success evaluation for WebArena-Lite trials. Results go to the trial log only; no role sees them.

  program_html   after every write action, a separate browser context that shares the agent's
                 cookies opens the agent's current URL and runs the official HTML checks
                 (WebArena/autoeval/enhanced_evaluator.py). Score >= 1 is success and ends the trial.
                 The same check at trial start gives pre_score / pre_satisfied.
  url_match      the final URL is scored by the official URLEvaluator; > 0.5 is success.
  string_match   Qwen3-32B (T=0) judges whether the last message to the user semantically contains
                 the reference answer; no message is a failure. The official exact_match /
                 must_include score is logged as code_score.
Two evaluation types must both pass, except url_match+program_html, which uses the live check only.
"""
import contextlib
import io
import json
import tempfile
from pathlib import Path

from common import WEBARENA, chat, configure_sites, text_of  # noqa: F401  (configure_sites: see module doc)

RAW_CONFIGS = WEBARENA / 'config_files_generation/test_webarena_lite.raw.json'
PLACEHOLDERS = {'__GITLAB__': 'WA_GITLAB', '__REDDIT__': 'WA_REDDIT', '__SHOPPING_ADMIN__': 'WA_SHOPPING_ADMIN',
                '__SHOPPING__': 'WA_SHOPPING', '__WIKIPEDIA__': 'WA_WIKIPEDIA', '__MAP__': 'WA_MAP'}
WRITE_ACTIONS = ('click', 'dblclick', 'fill', 'select_option', 'press', 'clear', 'drag_and_drop', 'upload_file')
CHECK_TIMEOUT_MS = 30000

STRING_JUDGE_PROMPT = """You are grading the final answer of a web agent against a reference answer.

Task given to the agent: {intent}

Reference answer: {reference}
{note}
Agent's final message: {message}

Does the agent's final message semantically contain the reference answer? Differences in wording, formatting, \
units or extra correct detail are fine; missing, wrong or contradictory information is not. If the reference is \
"N/A", the task cannot be completed, and the message must say so (for the reason given in the note, if any). \
If the reference is not "N/A", a message that says the answer cannot be found, determined or completed does NOT \
contain the reference, even when the reference is zero, none or empty: the message must commit to the answer.
Answer with YES or NO only."""


def task_config(task_id):
    """The lite config of one task with URL placeholders filled from the current WA_* variables."""
    import os
    text = RAW_CONFIGS.read_text()
    for ph, var in PLACEHOLDERS.items():
        text = text.replace(ph, os.environ[var].rstrip('/'))
    conf = next(c for c in json.loads(text) if c['task_id'] == task_id)
    path = Path(tempfile.gettempdir()) / f'walite_eval_{os.getpid()}_{task_id}.json'
    path.write_text(json.dumps(conf))
    return conf, path


def is_write(action):
    return action.strip().split('(', 1)[0].strip() in WRITE_ACTIONS


def _quiet(fn, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*a, **kw)
    return out, buf.getvalue()[-4000:]


# ── program_html: live check in a separate context ───────────────────────────

def live_check(env, config_path):
    """Run the program_html checks on a fresh context that carries the agent's cookies."""
    from autoeval.enhanced_evaluator import Action, HTMLContentEvaluator, StateInfo
    benv = env.unwrapped
    agent_url = benv.page.url
    ctx = benv.browser.new_context(storage_state=benv.context.storage_state(), viewport=dict(width=1500, height=1280))
    ctx.set_default_timeout(CHECK_TIMEOUT_MS)
    try:
        page = ctx.new_page()
        try:
            page.goto(agent_url, wait_until='load', timeout=CHECK_TIMEOUT_MS)
        except Exception as exc:  # noqa: BLE001 - the checks navigate on their own; keep going
            print(f'[live_check] could not open agent url {agent_url}: {exc}', flush=True)
        traj = [StateInfo(state=''), Action(action_type='none', answer='')]
        score, log = _quiet(HTMLContentEvaluator(), traj, str(config_path), page)
        return dict(score=float(score), url=agent_url, error=None, log_tail=log[-1500:])
    except Exception as exc:  # noqa: BLE001 - a crashed check counts as score 0, logged
        return dict(score=0.0, url=agent_url, error=f'{type(exc).__name__}: {exc}', log_tail='')
    finally:
        ctx.close()


# ── url_match ────────────────────────────────────────────────────────────────

def url_score(env, config_path):
    from autoeval.enhanced_evaluator import Action, StateInfo, URLEvaluator
    traj = [StateInfo(state=''), Action(action_type='none', answer='')]
    try:
        score, _ = _quiet(URLEvaluator(), traj, str(config_path), env.unwrapped.page)
        return dict(score=float(score), url=env.unwrapped.page.url, error=None)
    except Exception as exc:  # noqa: BLE001
        return dict(score=0.0, url=env.unwrapped.page.url, error=f'{type(exc).__name__}: {exc}')


# ── string_match ─────────────────────────────────────────────────────────────

def reference_text(conf):
    refs = conf['eval']['reference_answers']
    parts = []
    if 'exact_match' in refs:
        parts.append(str(refs['exact_match']))
    if 'must_include' in refs:
        parts.append('; '.join(map(str, refs['must_include'])))
    if 'fuzzy_match' in refs:
        fm = refs['fuzzy_match']
        parts.append(fm if isinstance(fm, str) else '; '.join(map(str, fm)))
    return ' | '.join(parts)


def code_score(conf, message):
    """Official exact_match / must_include score (None when the task only has fuzzy_match)."""
    from autoeval.enhanced_evaluator import StringEvaluator as S
    refs = conf['eval']['reference_answers']
    if not ({'exact_match', 'must_include'} & set(refs)):
        return None
    pred = S.clean_answer(message or '')
    score = 1.0
    if 'exact_match' in refs:
        score *= S.exact_match(ref=refs['exact_match'], pred=pred)
    for v in refs.get('must_include', []):
        score *= S.must_include(ref=v, pred=pred, tokenize=len(refs['must_include']) == 1)
    return score


def string_judge(conf, message):
    if not message:
        return dict(success=False, verdict=None, reason='no message to user')
    # report_infeasible is a claim that the task cannot be done (message "N/A: ..."). It can only be
    # right when the reference itself is N/A; the LLM judge otherwise tends to accept it for "0"/"none".
    if message.strip().upper().startswith('N/A') and reference_text(conf).strip().upper() != 'N/A':
        return dict(success=False, verdict=None, reason='infeasible claimed, reference is not N/A')
    note = conf['eval'].get('string_note') or ''
    prompt = STRING_JUDGE_PROMPT.format(intent=conf['intent'], reference=reference_text(conf),
                                        note=f'Note: {note}\n' if note else '', message=message)
    res = chat(prompt, temperature=0.0, max_tokens=4)
    verdict = text_of(res).upper()
    return dict(success=verdict.startswith('YES'), verdict=verdict, reason=None)


# ── final verdict ────────────────────────────────────────────────────────────

def final_evaluation(env, conf, config_path, message, live_best):
    """Combine the evaluation types of one finished trial. live_best = best live check score so far."""
    types = set(conf['eval']['eval_types'])
    out = dict(eval_types=sorted(types), parts={})
    passed = []
    if 'program_html' in types:
        out['parts']['program_html'] = dict(best_live_score=live_best, success=live_best >= 1.0)
        passed.append(live_best >= 1.0)
    if 'url_match' in types and 'program_html' not in types:
        u = url_score(env, config_path)
        u['success'] = u['score'] > 0.5
        out['parts']['url_match'] = u
        passed.append(u['success'])
    if 'string_match' in types:
        s = string_judge(conf, message)
        s['code_score'] = code_score(conf, message)
        out['parts']['string_match'] = s
        passed.append(s['success'])
    out['success'] = bool(passed) and all(passed)
    return out
