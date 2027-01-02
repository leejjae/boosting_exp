"""JR_JST=1 (2027-01-02, user: "A, E, 그리고 baselines을 jitrl s_t로 맞춰서 돌리고 싶어"): the state text s_t that pi_1 reads is
upstream JitRL's on Jericho.  pi_1, every self-teacher, the Self-teacher and the baselines (JR_BASE) read the same s_t at a step,
because the scoring context is cut from the proposal prompt (agent_skill._context): only f differs between the calls.

Upstream (experiments/jitrl_jericho/src/jitrl_agent.py, get_prompts; the no-score runs of tools/jitrl_sc0_patch.py remove the
"Reward:" line of the recent steps and the game's score sentence from every observation):

    GAME HISTORY:
    {summary}
    {memory_text}

    RECENT STEPS:
    {the last 20 steps, each "Step i:\\nState: <observation before action i>\\nAction: <action i>\\n\\n"}

    CURRENT STATE: {observation}

summary, memory_text = generate_history_summary(game_history, current state, model, 0, 3000, current_inventory=inventory)
(upstream utils.py): one LLM call per step that reads every earlier step of the attempt (state and action) and writes [SUMMARY],
[PROGRESS], [LOCATION]; "[INVENTORY]" and the inventory are appended.  Before the first action: summary "" and memory_text
"No game history." (+ the inventory).  Upstream's environment lower-cases the observation and the inventory after every step,
not at the reset (env.py), so the first state keeps its case.

The function is taken from upstream's file as it is (ast): the summary prompt and its parsing are upstream's.  Only the call goes to
this repository's client (Qwen3 without thinking, as upstream's patched helper; temperature 0 and 3000 tokens as upstream passes them).
What replaces our own s_t: RECENT STEPS (10, "action -> reply[:300]"), INVENTORY, LOCATION (the look text) and CURRENT OBSERVATION.
Kept: the system prompt, TASK GOAL, the engine's list of actions (info['reference']), the task and the answer format.
"""
import ast
import json
import urllib.request
from pathlib import Path

UPSTREAM = Path(__file__).resolve().parents[2] / 'jitrl_jericho' / 'src' / 'utils.py'
RECENT = 20                  # upstream: self.game_history[-20:] (its comment says 10)
SUM_TEMPERATURE, SUM_MAX_TOKENS = 0, 3000
OURS_HEAD = 'RECENT STEPS (action -> what the environment returned):\n'    # agent_text.TextSkillAgent.get_prompts
OURS_END = '\n\nTASK:\n1. Analyze progress'


def load_summary(chat):
    """upstream's generate_history_summary, with chat_completion_with_retries bound to `chat`."""
    src = UPSTREAM.read_text()
    node = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'generate_history_summary']
    assert len(node) == 1, 'generate_history_summary not found once in ' + str(UPSTREAM)
    ns = {'chat_completion_with_retries': chat}
    exec(compile(ast.Module(body=node, type_ignores=[]), str(UPSTREAM), 'exec'), ns)
    return ns['generate_history_summary']


def state_text(observation, index):
    """upstream's state_node.state at step `index`: the observation, lower-cased after the reset."""
    return observation if index == 0 else (observation or '').strip().lower()


def inventory_text(inv, index):
    return inv if (index == 0 or not inv) else inv.lower()


def recent_text(hist):
    """upstream's recent_history without the "Reward:" line (no-score runs)."""
    out = ''
    start = max(0, len(hist) - RECENT)
    for idx, entry in enumerate(hist[-RECENT:]):
        out += f"Step {start + idx}:\n"
        out += f"State: {entry.get('state', '')}\n"
        out += f"Action: {entry.get('action', '')}\n"
        out += "\n"
    return out


def first_memory(inv):
    """upstream before the first action: no summary call."""
    return '', 'No game history.' + (f'\n\n[INVENTORY]\n{inv}' if inv else '')


def block(summary, memory_text, recent, current):
    return f"GAME HISTORY:\n{summary}\n{memory_text}\n\nRECENT STEPS:\n{recent}\n\nCURRENT STATE: {current}"


def replace(user, jst, reference):
    """our proposal prompt with its s_t part (OURS_HEAD .. the observation) replaced by upstream's; the reference list stays."""
    assert user.count(OURS_HEAD) == 1 and user.count(OURS_END) == 1, 'JR_JST: the frame of agent_text get_prompts changed'
    a, e = user.index(OURS_HEAD), user.index(OURS_END)
    assert user[a:e].endswith('\n\n' + reference), 'JR_JST: the reference list is not where agent_text puts it'
    return user[:a] + jst + '\n\n' + reference + user[e:]


def count_tokens(base_url, model, sys_prompt, user, timeout=60):
    """(prompt tokens with the chat template, the server's max_model_len) from vLLM's /tokenize."""
    root = base_url.rstrip('/')
    root = root[:-3] if root.endswith('/v1') else root
    body = dict(model=model, messages=[dict(role='system', content=sys_prompt), dict(role='user', content=user)],
                add_generation_prompt=True, chat_template_kwargs=dict(enable_thinking=False))
    req = urllib.request.Request(root + '/tokenize', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    d = json.load(urllib.request.urlopen(req, timeout=timeout))
    return int(d['count']), int(d.get('max_model_len') or 0)
