"""0-shot ReAct web actor, shared by ReAct-0, Reflexion, EvoTest and AWM.

Each step: think, then emit exactly one BrowserGym action (chat / infeas / bid subsets).
The input is the accessibility tree only (no screenshot), clipped to 24k characters; when
the prompt overflows the context, it is retried with 12k and then 8k characters, and the
trial ends with `context_limit` if even that fails. Methods steer the actor only through
`guide`, which is placed in the system prompt.
"""
import re

from common import ContextLimit, chat, text_of
from env import OBS_BUDGETS, action_set, axtree_text, clip

SYSTEM = """You are an agent that completes tasks in a web browser. Each turn you get the task goal, \
the current page as an accessibility tree (every interactive element has a bid in square brackets, e.g. [42]), \
and the actions you already took. Think about what to do next, then give exactly one action.

# Action space
{actions}
To finish an information task, send the answer with send_msg_to_user. Sending a message ends the task, so only \
do it once you have the final answer (or once you have completed the requested change). If the task cannot be \
done, call report_infeasible with the reason.

# Output format
Think: <your reasoning about the current page and the next step>
Action: <exactly one action call, e.g. click('42')>"""

USER = """# Goal
{goal}

# Current page
URL: {url}
Open tabs: {tabs}

# Accessibility tree
{axtree}

# Previous actions
{history}
{error}
Think, then give the next action."""

ACTION_RE = re.compile(r'Action\s*:\s*', re.I)
CALL_RE = re.compile(r'^\s*([a-z_]+)\(.*\)\s*$', re.S)


def parse_action(raw):
    m = None
    for m in ACTION_RE.finditer(raw):
        pass
    cand = raw[m.end():] if m else raw
    cand = cand.strip().strip('`').strip()
    if cand.startswith('python'):
        cand = cand[len('python'):].strip()
    # keep the first complete call (balanced parentheses)
    depth, quote, end, escaped = 0, None, None, False
    for i, ch in enumerate(cand):
        if quote:
            if escaped:
                escaped = False
            elif ch == '\\':
                escaped = True
            elif ch == quote:
                quote = None
        elif ch in '\'"':
            quote = ch
        elif ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    call = cand[:end] if end else cand.splitlines()[0] if cand else ''
    return call.strip() if CALL_RE.match(call.strip() or 'x') else ''


class ReActAgent:
    def __init__(self, temperature=0.7, max_tokens=1024):
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.actions_doc = action_set().describe(with_long_description=False, with_examples=True)
        self.guide = ''
        self.goal = ''
        self.history = []

    def start(self, goal, guide=''):
        self.goal, self.guide, self.history = goal, guide or '', []

    def system_prompt(self):
        sys = SYSTEM.format(actions=self.actions_doc)
        if self.guide:
            sys += f'\n\n# Guide\n{self.guide}'
        return sys

    def _history_text(self):
        if not self.history:
            return '(none)'
        lines = []
        for i, h in enumerate(self.history):
            think = (h['think'] or '').replace('\n', ' ')[:300]
            lines.append(f'Step {i}: Think: {think}\n  Action: {h["action"]}'
                         + (f'\n  Error: {h["error"][:300]}' if h.get('error') else ''))
        return '\n'.join(lines)

    def act(self, obs):
        """Returns (action, raw_output, meta). Raises ContextLimit if even 8k chars overflow."""
        tree = axtree_text(obs)
        tabs = ', '.join(f'"{t}"' for t in obs.get('open_pages_titles', ())) or '-'
        error = obs.get('last_action_error') or ''
        error = f'\nThe last action failed: {error[:500]}\n' if error else ''
        for budget in OBS_BUDGETS:
            prompt = USER.format(goal=self.goal, url=obs.get('url', ''), tabs=tabs, axtree=clip(tree, budget),
                                 history=self._history_text(), error=error)
            try:
                res = chat(prompt, system=self.system_prompt(), temperature=self.temperature,
                           max_tokens=self.max_tokens)
            except ContextLimit:
                continue
            raw = text_of(res)
            action = parse_action(raw)
            think = raw.split('Action', 1)[0].replace('Think:', '', 1).strip()
            return action or 'noop()', raw, dict(obs_chars=len(tree), obs_budget=budget, parsed=bool(action),
                                                 think=think)
        raise ContextLimit(f'observation of {len(tree)} chars overflows even at {OBS_BUDGETS[-1]}')

    def record(self, action, think, error=''):
        self.history.append(dict(action=action, think=think, error=error))
