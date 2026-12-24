"""Offline check of the record arms (specification_inject_logratio.md, appendix D and 6.3): run_text.py plays the real
ScienceWorld with a made-up LLM (random proposals and scores, fixed by the prompt), then every saved step is checked.

  .venv_tg/bin/python experiments/textgame_skill_sd/test_rt.py                    # the four arms
  .venv_tg/bin/python experiments/textgame_skill_sd/test_rt.py play OUT ARM ...   # only play (to compare two versions)
"""
import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ACTIONS = ('teleport to kitchen', 'teleport to hallway', 'teleport to workshop', 'open cupboard', 'open fridge', 'open freezer',
           'activate stove', 'activate sink', 'pick up thermometer', 'pick up metal pot', 'move metal pot to stove',
           'look around', 'examine stove', 'use stove on air', 'pick up elephant', 'open door to kitchen', 'inventory',
           'deactivate sink', 'move metal pot to sink', 'focus on thermometer', 'wait')
prompts = []


def fake(prompt='', max_tokens=0, top_logprobs=None, **kw):
    r = random.Random(prompt)
    if top_logprobs:
        prompts.append(prompt)
        top = [NS(token=t, logprob=r.uniform(-9, 0)) for t in [str(i) for i in range(1, 10)] + ['Yes', 'No']]
        return NS(choices=[NS(message=NS(content='1'), logprobs=NS(content=[NS(top_logprobs=top)]))])
    text = json.dumps({f'option{i}': a for i, a in enumerate(r.sample(ACTIONS, 5), 1)}) if 'option1' in prompt else '{}'
    return NS(choices=[NS(message=NS(content=text), logprobs=None, finish_reason='stop')], usage=None)


def play(out, arms, trials=4, steps=14, tasks='0'):
    import run_text
    import agent_text
    import skills
    import src.openai_helpers as helpers
    import experiments.alfworld_ace_sd.agent as base
    from launch_text import ARMS, COMMON
    for m in (helpers, agent_text, skills, base):
        assert hasattr(m, 'chat_completion_with_retries'), m
        m.chat_completion_with_retries = fake
    for arm in arms:
        sys.argv = ['run_text.py', '--bench', 'sciworld', '--task_ids', tasks, '--trials', str(trials), '--max_steps', str(steps),
                    '--out', str(out), *COMMON, *ARMS[arm]]
        run_text.main()


def check(out):
    import record_teacher as rt
    from launch_text import tag_of
    am = lambda v: max(range(len(v)), key=v.__getitem__)  # noqa: E731
    n = dict(steps=0, added=0, chosen=0, dropped=0)
    first = {}
    for arm in ('rt_full', 'rt_noadd', 'rt_noreward', 'rt_st'):
        T = {}
        for f in sorted((out / 'sciworld' / tag_of(sys.executable, 'sciworld', arm)).glob('*/results/*.json')):
            d = json.loads(f.read_text())
            T[d['repeat']] = d
        assert sorted(T) == [1, 2, 3, 4], (arm, sorted(T))
        first[arm] = [s['action'] for s in T[1]['steps']]
        for k, d in T.items():
            assert d['skills'] == [] and d['facts'] == 'records' and d['writer'] == dict(dropped=[])
            recs = {j: rt.make_records(T[j]['steps'], 14) for j in range(1, k)}
            ended, done = rt.ended_actions(recs.values()), set()
            n['dropped'] += d['counters']['n_first_dropped']
            for s in d['steps']:
                n['steps'] += 1
                c, place, add = s['candidates'], s['state_key'], s['injected']
                lists = {j: rt.teacher_lists(r, ended, done) for j, r in recs.items()}
                assert len(c) <= 9 and c == c[:s['n_proposed']] + add and len(s['injected_from']) == len(add) <= 4
                assert arm != 'rt_noadd' or not add
                prop = {rt.norm(a) for a in c[:s['n_proposed']]}
                for a, src in zip(add, s['injected_from']):
                    assert src and src == [j for j, x in lists.items() if any(r['key'] == rt.norm(a) for r in x[0])]
                    assert rt.norm(a) not in prop | ended | {q for p, q in done if p == place}
                    assert rt.norm(a).split()[0] not in rt.LOOKS
                assert s['f_lines'] == {str(j): [len(y) for y in x] for j, x in lists.items()}
                blocks = {j: rt.teacher_block(j, x) for j, x in lists.items()}
                assert s['f_chars'] == {str(j): len(b) for j, b in blocks.items()}
                if arm == 'rt_st':
                    assert s['r'] == {} and s['chosen'] == am(s['log_q'] if any(blocks.values()) else s['log_p'])
                    text = ''.join(blocks.values())
                    assert not text or any(text in p for p in prompts)
                else:
                    want = [] if arm == 'rt_noreward' else [str(j) for j, b in blocks.items() if b]
                    assert list(s['r']) == want, (arm, s['r'].keys(), want)
                    v = [p + sum(r[i] for r in s['r'].values()) for i, p in enumerate(s['log_p'])]
                    assert s['chosen'] == am(v) and (s['r'] or s['chosen'] == am(s['log_p']))
                n['added'] += len(add)
                n['chosen'] += s['injected_chosen']
                done.add((place, rt.norm(s['action'])))
    assert len({tuple(x) for x in first.values()}) == 1, 'trial 1 must not depend on the arm'
    for p in prompts:  # the proposals never see the records: only scoring prompts (all of them) are kept here
        assert 'option1' not in p
    assert n['added'] > 20 and n['chosen'] > 5, n
    print('record arm checks passed', n)


if __name__ == '__main__':
    if sys.argv[1:2] == ['play']:
        play(Path(sys.argv[2]).resolve(), sys.argv[3:])
    else:
        with tempfile.TemporaryDirectory() as d:
            play(Path(d), ('rt_full', 'rt_noadd', 'rt_noreward', 'rt_st'))
            check(Path(d))
