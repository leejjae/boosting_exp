"""BrowserGym environment for one WebArena-Lite trial.

- gym id browsergym/walite.<task_id> (WebArena/webarena_lite_tasks.py, GenericWebArenaTask subclass)
- headless Chromium, viewport 1500x1280, slow_mo 30 ms
- action space: chat + infeas + bid, one action per step. `infeas` only adds report_infeasible,
  which the protocol treats as a terminating action.
- environment reward off: validate() never evaluates. It only returns done when the agent
  messaged the user / reported infeasible, or a page left the WebArena hosts (BrowserGym's rule).
- login happens inside env.reset (BrowserGym ui_login); a failed reset is retried every 120 s,
  at most 6 times.
"""
import random
import time
import urllib.parse

import numpy as np

LOGIN_RETRIES, LOGIN_WAIT = 6, 120
VIEWPORT = dict(width=1500, height=1280)
SLOW_MO = 30
OBS_BUDGETS = (24000, 12000, 8000)
ACTION_SUBSETS = ['chat', 'infeas', 'bid']


def _noop_validate(self, page, chat_messages):
    """Replaces GenericWebArenaTask.validate: no evaluation, reward always 0."""
    allowed = ['newtab', ''] + [urllib.parse.urlparse(u).netloc
                                for u in [*self.webarena_instance.urls.values(), self.webarena_instance.home_url]]
    for p in page.context.pages:
        if urllib.parse.urlparse(p.url).netloc not in allowed:
            return 0.0, True, '', {'error': 'Unauthorized url, terminating task'}
    stopped = bool(chat_messages) and chat_messages[-1]['role'] in ('assistant', 'infeasible')
    return 0.0, stopped, '', {}


def _install():
    import webarena_lite_tasks  # registers browsergym/walite.<id>
    webarena_lite_tasks.WebArenaLiteTask.validate = _noop_validate
    return webarena_lite_tasks


def action_set():
    from browsergym.core.action.highlevel import HighLevelActionSet
    return HighLevelActionSet(subsets=ACTION_SUBSETS, strict=False, multiaction=False)


def make_env(task_id, headless=True):
    import gymnasium as gym
    _install()
    return gym.make(f'browsergym/walite.{task_id}', headless=headless, viewport=VIEWPORT, slow_mo=SLOW_MO,
                    action_mapping=action_set().to_python_code)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)


def reset_with_retry(task_id, seed, headless=True, log=print):
    """Create the env and reset it (login included). Returns (env, obs, info, attempts)."""
    last = None
    for attempt in range(1, LOGIN_RETRIES + 2):
        env = make_env(task_id, headless=headless)
        try:
            seed_everything(seed)
            obs, info = env.reset(seed=seed)
            return env, obs, info, attempt
        except Exception as exc:  # noqa: BLE001 - login / navigation failures
            last = exc
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass
            if attempt > LOGIN_RETRIES:
                break
            log(f'[env] reset failed (attempt {attempt}/{LOGIN_RETRIES + 1}): {type(exc).__name__}: '
                f'{str(exc)[:300]} -> retry in {LOGIN_WAIT}s')
            time.sleep(LOGIN_WAIT)
    raise RuntimeError(f'reset failed after {LOGIN_RETRIES} retries: {last}')


def axtree_text(obs):
    from browsergym.utils.obs import flatten_axtree_to_str
    return flatten_axtree_to_str(obs['axtree_object'], extra_properties=obs.get('extra_element_properties'),
                                 with_clickable=True, filter_visible_only=False)


def clip(text, budget):
    if len(text) <= budget:
        return text
    return text[:budget] + f'\n...[truncated {len(text) - budget} chars]'


def chat_messages(env):
    return list(env.unwrapped.chat.messages)


def final_message(env):
    """The last message the agent sent to the user (send_msg_to_user), or the report_infeasible
    reason marked as N/A (BrowserGym's own convention). None if the agent never sent one."""
    for m in reversed(chat_messages(env)):
        if m['role'] == 'infeasible':
            return f"N/A: {m['message']}"
        if m['role'] == 'assistant' and not m['message'].startswith('Hi! I am your UI assistant'):
            return m['message']
        if m['role'] == 'user':
            return None
    return None
