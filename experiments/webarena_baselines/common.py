"""Shared settings for the WebArena-Lite baseline runs: site sets, seeds, LLM calls, file helpers.

Two container sets serve the same four sites. Set a uses the default ports and set b the
same ports + 10000; one arm owns one set for its whole run. Call `configure_sites(site_set)`
before importing anything from browsergym.webarena or WebArena/autoeval, because both read
the WA_* variables at import time.
"""
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WEBARENA = ROOT / 'WebArena'
PLAN_PATH = ROOT / 'data/webarena_lite_129.json'
RUNS = HERE / 'runs'
RESTORE_DIR = HERE / 'restore_checks'
for p in (str(WEBARENA), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

SITES = ('shopping', 'shopping_admin', 'gitlab', 'reddit')
BASE_PORTS = dict(shopping=7770, shopping_admin=7780, gitlab=8023, reddit=9999)
SET_OFFSET = dict(a=0, b=10000, c=20000)
SITE_HOST = os.environ.get('WA_SITE_HOST', '172.17.0.1')

ACTOR_MODEL = os.environ.get('ACTOR_MODEL', 'qwen3-32b')
ACTOR_URL = os.environ.get('ACTOR_URL', 'http://localhost:8000/v1')
JUDGE_MODEL = os.environ.get('JITRL_JUDGE_MODEL', 'gpt-oss-20b')
JUDGE_URL = os.environ.get('JITRL_JUDGE_URL', 'http://localhost:8001/v1')


def port(site, site_set):
    return BASE_PORTS[site] + SET_OFFSET[site_set]


def site_url(site, site_set):
    url = f'http://{SITE_HOST}:{port(site, site_set)}'
    return url + '/admin' if site == 'shopping_admin' else url


def configure_sites(site_set):
    """Point BrowserGym / WebArena at one container set (sets WA_* for this process)."""
    env = dict(WA_SHOPPING=site_url('shopping', site_set), WA_SHOPPING_ADMIN=site_url('shopping_admin', site_set),
               WA_GITLAB=site_url('gitlab', site_set), WA_REDDIT=site_url('reddit', site_set),
               # Not served (tasks using them are excluded); BrowserGym only requires the variables to exist.
               WA_WIKIPEDIA=f'http://{SITE_HOST}:8888', WA_MAP=f'http://{SITE_HOST}:3000',
               WA_HOMEPAGE=f'http://{SITE_HOST}:4399')
    os.environ.update(env)
    os.environ['WEBARENA_LITE_EXCLUDE_SITES'] = 'map,wikipedia'
    return env


# GitLab's merge_requests count settles asynchronously after boot (134336 right after a restore,
# 134338 later; seen on several fresh restores, 2026-11-13/15). The container is new from the image
# either way, so a gap this small on this one table is accepted when the site was fully restored.
ROW_TOLERANCE = {('gitlab', 'merge_requests'): 2}


def host_site_ok(site, h):
    """Restore-report verdict for one site, allowing ROW_TOLERANCE on a fully restored container."""
    if not h:
        return False
    if h.get('ok'):
        return True
    if 'restored_utc' not in h or h.get('http') != 200 or h.get('row_errors'):
        return False
    mismatch = h.get('row_mismatch') or {}
    return bool(mismatch) and all(abs(got - want) <= ROW_TOLERANCE.get((site, table), 0)
                                  for table, (got, want) in mismatch.items())


def trial_seed(plan, task_id, trial):
    return plan['seed'] + task_id * 101 + trial


def load_plan(path=PLAN_PATH):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str) + '\n')
    os.replace(tmp, path)


# ── LLM calls (vLLM, OpenAI-compatible) ──────────────────────────────────────

class ContextLimit(Exception):
    """The prompt does not fit in the model's context window."""


_CLIENTS = {}


def _client(base_url):
    from openai import OpenAI
    if base_url not in _CLIENTS:
        _CLIENTS[base_url] = OpenAI(base_url=base_url, api_key=os.environ.get('VLLM_API_KEY', 'EMPTY'),
                                    timeout=300, max_retries=0)
    return _CLIENTS[base_url]


def _is_context_error(exc):
    text = str(exc).lower()
    return any(k in text for k in ('maximum context length', 'context length', 'too many tokens',
                                    'max_tokens must be', 'is too long', 'reduce the length'))


def chat(prompt, *, system=None, temperature=0.0, max_tokens=1024, model=ACTOR_MODEL, base_url=ACTOR_URL,
         logprobs=None, thinking=False, retries=6, **extra):
    """One chat completion. Raises ContextLimit on context overflow; retries transient errors."""
    messages = ([dict(role='system', content=system)] if system else []) + [dict(role='user', content=prompt)]
    kwargs = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens, **extra)
    if logprobs:
        kwargs.update(logprobs=True, top_logprobs=logprobs)
    if model.startswith('qwen'):
        kwargs['extra_body'] = dict(chat_template_kwargs=dict(enable_thinking=thinking))
    delay = 5
    for attempt in range(retries):
        try:
            return _client(base_url).chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - classify below
            if _is_context_error(exc):
                raise ContextLimit(str(exc)) from exc
            if attempt == retries - 1:
                raise
            print(f'[llm] {type(exc).__name__}: {str(exc)[:200]} -> retry in {delay}s', flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 120)


def text_of(res):
    return (res.choices[0].message.content or '').strip()


def yes_no(prompt, *, model=ACTOR_MODEL, base_url=ACTOR_URL):
    """p(YES) from one T=0 token's YES/NO label logprobs."""
    import math
    res = chat(prompt, temperature=0.0, max_tokens=1, logprobs=20, model=model, base_url=base_url)
    top = res.choices[0].logprobs.content[0].top_logprobs
    found = {}
    for cand in top:
        found.setdefault(cand.token.strip().upper(), cand.logprob)
    floor = min(c.logprob for c in top) - 1.0
    yes, no = found.get('YES', floor), found.get('NO', floor)
    p = 1.0 / (1.0 + math.exp(no - yes))
    return dict(p_yes=p, yes=p > 0.5, label_missing=[k for k in ('YES', 'NO') if k not in found])
