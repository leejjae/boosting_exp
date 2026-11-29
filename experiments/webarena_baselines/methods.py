"""Reflexion, EvoTest and AWM for WebArena-Lite, without environment reward.

Same logic as experiments/alfworld_baselines/methods.py (see its docstring for the original
papers and the omitted parts); only the prompts are rewritten for the web, the LLM client is
the vLLM one in common.py, and AWM's workflow memory is per site instead of per room.

All three steer the shared 0-shot ReAct actor (agent.py) through its guide. Where the method
needs success or a score, the same LLM (Qwen3-32B) judges the trajectory; the evaluation
result never reaches any role.
"""
import math

from common import HERE, chat, text_of, yes_no

PROMPTS = {p.stem: p.read_text() for p in (HERE / 'prompts').glob('*.txt')}


def call(prompt, temperature=0.0):
    return text_of(chat(prompt, temperature=temperature, max_tokens=2048))


def judge(goal, trajectory):
    v = yes_no(PROMPTS['judge'].replace('{{task}}', goal).replace('{{trajectory}}', trajectory))
    return dict(p_success=v['p_yes'], judged_success=v['yes'], label_missing=v['label_missing'])


class Reflexion:
    scope = 'task'

    def __init__(self):
        self.memory = []

    def state(self):
        return dict(memory=self.memory)

    def load(self, state):
        self.memory = list(state['memory'])

    def guide(self, goal):
        if not self.memory:
            return '', {}
        body = '\n'.join(f'Trial {i}:\n{m}' for i, m in enumerate(self.memory[-3:]))
        return f'Your memory for the task below (plans from your past attempts):\n{body}', {}

    def after_trial(self, goal, trajectory):
        verdict = judge(goal, trajectory)
        log = dict(judge=verdict, reflection=None)
        if not verdict['judged_success']:
            query = ('You will be given the history of a past experience in which you were placed in an environment and '
                     'given a task to complete. You were unsuccessful in completing the task. Do not summarize your '
                     'environment, but rather think about the strategy and path you took to attempt to complete the task. '
                     'Devise a concise, new plan of action that accounts for your mistake with reference to specific '
                     'actions that you should have taken. For example, if you tried A and B but forgot C, then devise a '
                     'plan to achieve C with environment-specific actions. You will need this later when you are solving '
                     'the same task. Give your plan after "Plan". Here are two examples:\n\n'
                     f"{PROMPTS['reflexion_few_shot_examples']}\n\nTask: {goal}\n{trajectory}\nSTATUS: FAIL")
            memory = self.memory[-3:]
            if memory:
                query += '\n\nPlans from past attempts:\n' + ''.join(f'Trial #{i}: {m}\n' for i, m in enumerate(memory))
            query += '\n\nNew plan:'
            log['reflection'] = call(query)
            self.memory.append(log['reflection'])
        return log


class EvoTest:
    scope = 'task'
    ROOT_PROMPT = 'Explore the website systematically and verify the result before finishing.'
    C, D = 1.0, 0.8
    EVOL_TEMPERATURE = 0.7

    def __init__(self):
        self.nodes = []  # dict(prompt, parent, depth, children, score, success, trajectory)
        self.current = None

    def state(self):
        return dict(nodes=self.nodes, current=self.current)

    def load(self, state):
        self.nodes, self.current = [dict(n) for n in state['nodes']], state['current']

    def _ucb(self, n):
        big_n = max(2, len(self.nodes))
        return n['score'] + self.C * self.D ** n['depth'] * math.sqrt(math.log(big_n) / (1 + n['children']))

    def guide(self, goal):
        if not self.nodes:
            self.nodes.append(dict(prompt=self.ROOT_PROMPT, parent=None, depth=0, children=0))
            self.current = 0
            return self.ROOT_PROMPT, dict(evo_action='root', node=0)
        scored = [i for i, n in enumerate(self.nodes) if 'score' in n]
        if any(self.nodes[i]['success'] for i in scored):  # freeze_on_win
            self.current = max(scored, key=lambda i: self.nodes[i]['score'])
            return self.nodes[self.current]['prompt'], dict(evo_action='freeze', node=self.current)
        ucb = {i: self._ucb(self.nodes[i]) for i in scored}
        parent = max(ucb, key=ucb.get)
        p = self.nodes[parent]
        prompt = (PROMPTS['evotest_evolver'].replace('{{prompt}}', p['prompt']).replace('{{task}}', goal)
                  .replace('{{trajectory}}', p['trajectory']))
        new = call(prompt, temperature=self.EVOL_TEMPERATURE)
        if len(new) <= 10:  # EvoTest keeps the parent prompt when the evolver output is unusable
            new = p['prompt']
        p['children'] += 1
        self.nodes.append(dict(prompt=new, parent=parent, depth=p['depth'] + 1, children=0))
        self.current = len(self.nodes) - 1
        return new, dict(evo_action='evolve', node=self.current, parent=parent, ucb=ucb)

    def after_trial(self, goal, trajectory):
        verdict = judge(goal, trajectory)
        n = self.nodes[self.current]
        if 'score' in n:  # rerun of a frozen node: running mean
            n['runs'] = n.get('runs', 1) + 1
            n['score'] += (verdict['p_success'] - n['score']) / n['runs']
        else:
            n['score'] = verdict['p_success']
        n['success'] = n['score'] > 0.5
        n['trajectory'] = trajectory
        return dict(judge=verdict, node=self.current)


class AWM:
    scope = 'site'

    def __init__(self):
        self.workflows = ''

    def state(self):
        return dict(workflows=self.workflows)

    def load(self, state):
        self.workflows = state['workflows']

    def guide(self, goal):
        if not self.workflows:
            return '', {}
        return ('Use these workflows induced from previously solved tasks on this website when they apply.\n'
                f'{self.workflows}'), {}

    def after_trial(self, goal, trajectory):
        verdict = judge(goal, trajectory)
        log = dict(judge=verdict, induced=None)
        if verdict['judged_success']:
            prompt = (PROMPTS['awm_induce'].replace('{{workflows}}', self.workflows or '(none)')
                      .replace('{{task}}', goal).replace('{{trajectory}}', trajectory))
            out = call(prompt).replace('<<<WORKFLOWS_START>>>', '').replace('<<<WORKFLOWS_END>>>', '').strip()
            if 'Workflow' in out:
                self.workflows = out
                log['induced'] = out
        return log


class NoMethod:
    """ReAct 0-shot: no memory, no guide."""
    scope = 'task'

    def state(self):
        return {}

    def load(self, state):
        pass

    def guide(self, goal):
        return '', {}

    def after_trial(self, goal, trajectory):
        return {}


METHODS = {'react0': NoMethod, 'reflexion': Reflexion, 'evotest': EvoTest, 'awm': AWM}
