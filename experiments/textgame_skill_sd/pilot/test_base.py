"""Offline check of the baselines of jr_base.py (JR_BASE): no game, no LLM (a scripted stand-in for the roles).

  .venv_tg/bin/python experiments/textgame_skill_sd/pilot/test_base.py

  1  the three new templates leave no placeholder unfilled (both benchmarks).
  2  EvoTest: the root prompt is empty and is node 0; a node's score is the judge's p(YES) of its attempt; the parent is
     the argmax of score + C * D**depth * sqrt(log N / (1 + children)) with N = max(2, #nodes) (computed here by hand);
     the Evolver request holds the parent's prompt and the transcript of the parent's own attempt; an output of 10
     characters or fewer keeps the parent's prompt; every attempt adds exactly one node.
  3  ReasoningBank: no entry -> empty guide; the success / failure instruction follows the judge; the guide is the preface
     plus the items of the latest TOP_N entries, latest first; an entry keeps its attempt index.
  4  Runner: before attempt k the method learns from attempt k-1 only, and the saved state is the one the guide was
     written from.  A run stopped after any attempt and started again writes the same guides and states as the run that
     was never stopped; a copied attempt 1 (no method_state) gives the same as an attempt 1 the run played itself; a saved
     attempt of another method is refused.
  5  Reflexion and AWM (baseline_methods.py, unchanged) through the Runner: reflexion writes a plan after every attempt
     and asks no judge; reflexion_judged writes one only after an attempt judged failed; the guide holds the last 3 plans;
     workflows are induced only after an attempt judged successful.
"""
import copy
import hashlib
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
ALF = REPO / 'experiments/alfworld_skill_sd'
for p_ in (ALF, ALF / 'ALFWorld'):
    sys.path.insert(0, str(p_))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'pilot'))
sys.path.append(str(REPO / 'experiments'))

import jr_base as jb  # noqa: E402
from baseline_methods import ENV, P, fill  # noqa: E402

GOAL = jb.JERICHO_GOAL


class FakeRoles:
    """Scripted roles: yes_no follows `verdicts` (p per call); call returns a text that names its own inputs."""

    def __init__(self, verdicts, short_at=()):
        self.verdicts, self.short_at = list(verdicts), set(short_at)
        self.calls, self.judged = [], []

    def yes_no(self, prompt):
        p = self.verdicts[len(self.judged) % len(self.verdicts)]
        self.judged.append(prompt)
        return dict(p_success=p, judged_success=p > 0.5, label_missing=[])

    def call(self, prompt, temperature=0.0, max_tokens=4096, seed=None, system=None):
        self.calls.append(dict(prompt=prompt, temperature=temperature, max_tokens=max_tokens, seed=seed, system=system))
        if len(self.calls) in self.short_at:
            return 'too short'
        h = hashlib.sha256(((system or '') + '|' + prompt + f'|{seed}').encode()).hexdigest()[:12]
        return f'Workflow: w{h}\n\nsecond part {h}'


def episode(trial):
    steps = [dict(observation=f'opening text of attempt {trial}' if i == 0 else f'reply {trial}.{i - 1}',
                  action=f'act {trial}.{i}', next_observation=f'reply {trial}.{i}') for i in range(3)]
    return dict(goal=GOAL, steps=steps, status='complete')


def play(name, verdicts, n, stop_after=None, copied_first=False, short_at=()):
    """Run the Runner over n attempts with made-up episodes; returns (files, roles).  stop_after: a fresh Runner from there."""
    files, roles = {}, FakeRoles(verdicts, short_at)
    runner = jb.Runner(name, roles, lambda t: files[t])
    for k in range(1, n + 1):
        if k == 1 and copied_first:
            files[1] = episode(1)
            continue
        if stop_after is not None and k == stop_after + 1:
            runner = jb.Runner(name, roles, lambda t: files[t])
        guide = runner.before_trial(k, seed=1000 + k)
        assert guide == runner.saved['guide_used']
        files[k] = dict(episode(k), **copy.deepcopy(runner.saved))
    return files, roles


def test_templates():
    for bench in ENV:
        for name, kw in (('evotest_evolver', dict(prompt='x', task='t', trajectory='y')), ('rb_success', {}), ('rb_failure', {})):
            text = fill(P[name], **kw, **ENV[bench])
            assert '{{' not in text and '}}' not in text, (bench, name)
    assert 'score' not in P['evotest_evolver'].replace('No score is shown', '').lower(), 'the Evolver request names a score'


def ucb(score, depth, children, n_nodes, c=1.0, d=0.8):
    return score + c * d ** depth * math.sqrt(math.log(max(2, n_nodes)) / (1 + children))


def test_evotest():
    verdicts = [0.9, 0.2, 0.6, 0.95, 0.1, 0.5]
    files, roles = play('evotest', verdicts, 7)
    assert files[1]['guide_used'] == '' and files[1]['guide_log'] == dict(evo_action='root', node=0)
    assert files[1]['method_log'] is None
    nodes = []  # rebuilt here by hand
    for k in range(2, 8):
        st, glog, mlog = files[k]['method_state'], files[k]['guide_log'], files[k]['method_log']
        assert len(st['nodes']) == k and st['current'] == k - 1, (k, len(st['nodes']))
        if k == 2:
            nodes.append(dict(prompt='', depth=0, children=0))
        nodes[k - 2].update(score=verdicts[k - 2], trial=k - 1)         # attempt k-1 scored its own node
        assert mlog['node'] == k - 2 and mlog['judge']['p_success'] == verdicts[k - 2]
        want = {i: ucb(n['score'], n['depth'], n['children'], len(nodes)) for i, n in enumerate(nodes)}
        parent = max(want, key=want.get)
        assert glog['parent'] == parent and glog['evo_action'] == 'evolve', (k, glog['parent'], parent, want)
        assert all(abs(glog['ucb'][str(i)] - v) < 1e-6 for i, v in want.items())
        call = roles.calls[k - 2]
        assert call['temperature'] == 0.7 and call['max_tokens'] == 3000 and call['seed'] == 1000 + k
        assert f'opening text of attempt {nodes[parent]["trial"]}' in call['prompt']          # the parent's own attempt
        assert all(f'opening text of attempt {t}' not in call['prompt'] for t in range(1, 8) if t != nodes[parent]['trial'])
        assert f'"{nodes[parent]["prompt"] or "(none)"}"' in call['prompt']
        nodes[parent]['children'] += 1
        nodes.append(dict(prompt=files[k]['guide_used'], depth=nodes[parent]['depth'] + 1, children=0))
        for i, n in enumerate(nodes):
            got = st['nodes'][i]
            assert (got['prompt'], got['depth'], got['children'], got.get('score'), got.get('trial')) == \
                (n['prompt'], n['depth'], n['children'], n.get('score'), n.get('trial')), (k, i)
    assert len({files[k]['guide_used'] for k in range(2, 8)}) == 6
    short, _ = play('evotest', verdicts, 3, short_at={2})      # the second Evolver output is unusable
    par = short[3]['guide_log']['parent']
    assert short[3]['guide_log']['kept_parent_prompt'] and short[3]['guide_used'] == short[3]['method_state']['nodes'][par]['prompt']


def test_reasoningbank():
    files, roles = play('reasoningbank', [0.9, 0.1, 0.8], 4)
    assert files[1]['guide_used'] == '' and files[1]['method_state'] == dict(bank=[])
    for k in range(2, 5):
        bank, call = files[k]['method_state']['bank'], roles.calls[k - 2]
        assert [b['trial'] for b in bank] == list(range(1, k))
        ok = [0.9, 0.1, 0.8][k - 2] > 0.5
        assert bank[-1]['status'] == ('success' if ok else 'fail')
        assert call['system'] == fill(P['rb_success' if ok else 'rb_failure'], **ENV['jericho'])
        assert call['temperature'] == 1.0 and call['max_tokens'] == 2048 and call['seed'] == 1000 + k
        assert call['prompt'].startswith(f'**Query:** {GOAL}\n\n**Trajectory:**\nopening text of attempt {k - 1}\n> act {k - 1}.0')
        assert len(bank[-1]['memory_items']) == 2
        latest = bank[::-1][:jb.ReasoningBank.TOP_N]
        assert files[k]['guide_used'] == jb.ReasoningBank.PREFACE + '\n\n' + '\n\n'.join(it for b in latest for it in b['memory_items'])
        assert [r['trial'] for r in files[k]['guide_log']['retrieved']] == [b['trial'] for b in latest]


def test_resume():
    for name in jb.REGISTRY:
        verdicts = [0.2, 0.9, 0.3, 0.7, 0.1]
        whole, _ = play(name, verdicts, 6)
        for stop in range(1, 6):
            again, _ = play(name, verdicts, 6, stop_after=stop)
            assert again == whole, (name, stop)
        copied, _ = play(name, verdicts, 6, copied_first=True)
        for k in range(2, 7):
            assert copied[k] == whole[k], (name, k)
        assert 'method_state' not in copied[1]
        assert all(whole[k]['baseline'] == name for k in whole)
    other, roles = play('reflexion', [0.2], 2)
    runner = jb.Runner('awm', roles, lambda t: other[t])
    try:
        runner.before_trial(3, seed=1)
    except AssertionError:
        pass
    else:
        raise AssertionError('a saved attempt of another method was accepted')


def test_reflexion_awm():
    verdicts = [0.2, 0.9, 0.3, 0.1, 0.2]
    for name in ('reflexion', 'reflexion_judged'):
        files, roles = play(name, verdicts, 6)
        n_plans = 0
        for k in range(2, 7):
            failed = verdicts[k - 2] <= 0.5 or name == 'reflexion'
            n_plans += failed
            mem = files[k]['method_state']['memory']
            assert len(mem) == n_plans and (files[k]['method_log']['reflection'] is not None) == failed, (name, k)
            shown = mem[-3:]
            assert files[k]['guide_used'].count('Trial ') == len(shown) and all(m in files[k]['guide_used'] for m in shown)
            assert 'STATUS: FAIL' in roles.calls[n_plans - 1]['prompt'] if failed else True
        assert len(roles.judged) == (0 if name == 'reflexion' else 5), (name, len(roles.judged))
    files, roles = play('awm', verdicts, 6)
    last = ''
    for k in range(2, 7):
        ok = verdicts[k - 2] > 0.5
        if ok:
            assert files[k]['method_log']['induced'] and files[k]['method_state']['workflows'] != last
            last = files[k]['method_state']['workflows']
        else:
            assert files[k]['method_log']['induced'] is None and files[k]['method_state']['workflows'] == last
        assert (files[k]['guide_used'] != '') == bool(last) and last in files[k]['guide_used']


if __name__ == '__main__':
    for name_, fn in sorted(globals().items()):
        if name_.startswith('test_'):
            fn()
            print('ok', name_)
    print('ALL OK')
