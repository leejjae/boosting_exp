"""Offline checks of the environment memory (specification_memory.md), no LLM, no browser, no ALFWorld game.

  .venv/bin/python experiments/test_env_memory.py         # rules + WebArena agent wiring
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import env_memory as em  # noqa: E402


def rec(s, a, key, text=None):
    return dict(s=s, a=a, key=key, text=text or key)


def rules():
    m = em.EnvMemory(filtering=False)
    m.update(1, [rec('p', 'click x', 'R1'), rec('p', 'click x', 'R1'), rec('q', 'click y', 'R2')])
    assert m.f0 == [] and m.eligible() == set(), 'one task is never enough (3.2 cond. 1)'
    lg = m.update(2, [rec('P', 'Click  X', 'R1'), rec('q', 'click y', 'R3')])
    assert [e['pair'] for e in m.f0] == [em.pair_id('p', 'click x')], m.f0  # normalized pair, one reaction, 2 tasks
    assert lg['n_pairs_multi_task'] == 2 and lg['n_eligible'] == 1
    assert m.f0[0]['s'] == 'p' and m.f0[0]['reaction'] == 'R1', 'entry = the ledger record as first written (A.2)'
    lg = m.update(3, [rec('p', 'click x', 'R9')])
    assert m.f0 == [] and len(lg['removed']) == 1 and lg['removed'][0]['new'][0]['key'] == 'R9', '3.2 verification'
    m.update(4, [rec('p', 'click x', 'R1')])
    m.update(5, [rec('p', 'click x', 'R1')])
    assert m.f0 == [], 'a pair that lost eligibility never regains it (A.1)'
    print('ledger / eligibility / verification checks passed')


def filtering():
    asked = []

    def chat(prompt):
        asked.append(prompt)
        return '<think>x</think>```json\n[2, 7, "1"]\n```' if len(asked) == 1 else 'no list here'

    m = em.EnvMemory(filtering=True)
    for t in (1, 2):
        m.update(t, [rec('s', 'a1', 'K1'), rec('s', 'a2', 'K2'), rec('s', 'a3', 'K3')], chat=chat)
    assert len(asked) == 1 and 'NEW ENTRIES:\n1. state: s / action: a1' in asked[0] and '(none)' in asked[0]
    assert [e['a'] for e in m.f0] == ['a1', 'a2'], m.f0  # ids 1, 2 kept; 7 is not a new entry -> ignored
    assert m.verdicts[em.pair_id('s', 'a3')] == 'drop'
    m.update(3, [rec('s', 'a4', 'K4')], chat=chat)
    lg = m.update(4, [rec('s', 'a4', 'K4')], chat=chat)  # unreadable answer -> pending, not in f0
    assert lg['new'][0]['verdict'] == 'pending' and len(m.f0) == 2 and em.pair_id('s', 'a4') not in m.verdicts
    assert 'ENTRIES ALREADY KEPT:\n- state: s / action: a1' in asked[-1]
    asked.clear()
    m.update(5, [], chat=chat)
    assert len(asked) == 1 and 'action: a4' in asked[0], 'pending entries are asked again after the next task'
    assert em.parse_ids('[]') == [] and em.parse_ids('{"keep": [3]}') == [3] and em.parse_ids('nothing') is None
    m2 = em.EnvMemory(filtering=True)
    m2.update(1, [rec('s', 'b', 'K')])
    m2.update(2, [rec('s', 'b', 'K')], chat=lambda p: '[]')
    assert m2.f0 == [] and m.block().startswith('Notes about this environment.')
    assert em.EnvMemory().block() == '', 'empty f0 -> no q_0 (A.3)'
    big = [dict(pair=str(i), s='s', a=str(i), key='k', reaction='x' * 9000) for i in range(10)]
    ch = em.EnvMemory._chunks(big)
    assert ch[0] == (0, 4) and ch[-1][1] == 10 and all(lo < hi for lo, hi in ch), ch
    print('filter checks passed')


def persistence():
    with tempfile.TemporaryDirectory() as d:
        m = em.EnvMemory(d, filtering=True)
        m.update(10, [rec('s', 'a', 'K')])
        m.update(11, [rec('s', 'a', 'K'), rec('s', 'b', 'L')], chat=lambda p: '[1]')
        r = em.EnvMemory(d, filtering=True)
        assert (r.tasks, r.f0, r.verdicts, r.ledger) == (m.tasks, m.f0, m.verdicts, m.ledger) and r.block() == m.block()
        assert json.loads((Path(d) / 'task_11.json').read_text())['n_f0'] == 1
        try:
            r.update(11, [])
            raise SystemExit('a task must not enter the memory twice')
        except AssertionError:
            pass
    print('persistence checks passed')


def webarena_reaction():
    assert em.wa_key('error | /a/b | 0123456789ab') == 'error | /a/b'
    assert em.wa_key('navigated | /x?y=1 | 0123456789ab') == 'navigated | /x?y=1'
    assert em.wa_key('changed | /x | 0123456789ab') == 'changed | /x | 0123456789ab'
    assert em.wa_key('no change | /x') == 'no change | /x'
    assert em.wa_text('error', 'error: TimeoutError: Locator.click: Timeout 500ms exceeded. Call log: waiting for '
                               'get_by_test_id("527") - locator') == 'error: TimeoutError: Locator.click: Timeout 500ms exceeded.'
    assert em.wa_text('navigated', "navigated to /p (title 'T'); page shows: a | b") == "navigated to /p (title 'T')"
    buf = [dict(s='start', a='(start page)', dkey='navigated | / | h', kind='navigated', detail='x'),
           dict(s='/ | Home', a="click [link 'A']", dkey='navigated | /a | h1', kind='navigated',
                detail="navigated to /a (title 'A'); page shows: q"),
           dict(s='/a | A', a="send_msg_to_user('x')", dkey='ended', kind='ended', detail='')]
    rs = em.wa_records([buf])
    assert rs == [dict(s='/ | Home', a="click [link 'A']", key='navigated | /a', text="navigated to /a (title 'A')")], rs
    steps = [dict(state_key='at start, holding nothing', action='go to desk 1', delta='On the desk 1, you see a pen 1.')]
    assert em.alf_records([steps])[0]['key'] == 'on the desk 1, you see a pen 1.'
    print('reaction key checks passed')


def writer_parsing():
    import writer_json as wj
    ok = '```json\n{"skills": [{"key": "k", "text": "a", "evidence": [1]}]}\n```'
    assert wj.parse_skills(ok) == ([dict(key='k', text='a', evidence=[1])], 'ok')
    esc = '{"skills": [{"key": "k", "text": "12\\xa0 Reviews", "evidence": [2]}]}'
    items, mode = wj.parse_skills(esc)
    assert mode == 'escape' and items[0]['text'] == '12\\xa0 Reviews', (mode, items)
    cut = '{"skills": [{"key": "k", "text": "a", "evidence": [1]}, {"key": "k", "text": "b", "evid'
    assert wj.parse_skills(cut) == ([dict(key='k', text='a', evidence=[1])], 'salvage')
    quote = '{"skills": [{"text": "link \'"x" in y\'", "evidence": [1]}, {"text": "c", "evidence": [3]}]}'
    assert wj.parse_skills(quote) == ([dict(text='c', evidence=[3])], 'salvage')
    assert wj.parse_skills('no json')[1] == 'fail' and wj.parse_skills('[]') == ([], 'ok')
    print('writer parsing checks passed')


def webarena_agent():
    """q_0 is j = 0: it enters the |r|-weighted mean from trial 1 on and is switched off like a trial teacher."""
    sys.path[:0] = [str(HERE / 'webarena_baselines'), str(HERE / 'webarena_skill_sd')]
    import agent_web as aw
    page = "RootWebArea 'Home'\n\t[11] link 'Orders'\n\t[12] link 'Help'"
    obs = dict(url='http://x/home', axtree_object=None, open_pages_titles=('Home',), last_action_error='')
    aw.axtree_text = lambda o: page
    aw.chat = lambda *a, **k: None
    aw.text_of = lambda r: "Think: t\nAction 1: click('11')\nAction 2: click('12')"
    calls = []

    def score(self, context, shown, skill_texts=None, block=None):
        calls.append(block)
        return [-0.1, -2.4] if block is None or block == '' else [-3.0, -0.05]  # q_0 prefers 'Help'
    aw.SkillWebAgent.score = score
    ag = aw.SkillWebAgent(k=2, accum='action_wmean', mask_eps=0.0)
    m = em.EnvMemory(filtering=False)
    for t in (1, 2):
        m.update(t, [rec('/home | Home', "click [link 'Help']", 'navigated | /help', "navigated to /help (title 'Help')")])
    notes = dict(block=m.block(), index=m.index(), n_tasks=2)
    ag.start_trial('goal', 1, {}, seed=1, env_notes=notes)
    action, _, _ = ag.act(obs)
    tr = ag.trace[-1]
    assert action == "click('12')" and '0' in tr['r'] and tr['n_skills'] == {0: 1} and ag.counters['n_env_calls'] == 1
    assert any(b and b.startswith('Notes about this environment.') for b in calls)
    ag.observe(action, 't', '', obs)  # same page, same content -> no change: q_0 had raised it -> switched off
    assert tr['switched_off'] == [0] and tr['env_hit'] and tr['env_match'] is False
    action, _, _ = ag.act(obs)
    assert ag.trace[-1]['masked_trials'] == [0] and action == "click('11')", 'm_0(s) = 0 for the rest of the trial'
    ag2 = aw.SkillWebAgent(k=2, accum='action_wmean', mask_eps=0.0)
    ag2.start_trial('goal', 1, {}, seed=1, env_notes=dict(block='', index={}, n_tasks=1))
    calls.clear()
    action, _, _ = ag2.act(obs)
    assert action == "click('11')" and calls == [None] and ag2.trace[-1]['r'] == {}, 'empty f0 = original method (A.3)'
    print('WebArena agent checks passed')


if __name__ == '__main__':
    rules()
    filtering()
    persistence()
    webarena_reaction()
    writer_parsing()
    if '--rules_only' not in sys.argv:
        webarena_agent()
    print('all environment-memory checks passed')
