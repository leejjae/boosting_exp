"""Select the WebArena-Lite tasks for the baseline runs -> data/webarena_lite_129.json.

From the 165 WebArena-Lite tasks we keep the 129 that use exactly one of shopping,
shopping_admin, gitlab, reddit. Dropped: map alone (26), map + wikipedia (4), and
multi-site tasks (gitlab+reddit 4, shopping+reddit 1, map+shopping_admin 1).

Task type is defined by the evaluation, not by the outcome:
  state_change  the evaluation contains program_html
  info_lookup   not state_change and contains string_match
  navigation    the rest (url_match only)

  python experiments/webarena_baselines/make_plan.py
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'WebArena/config_files_generation/test_webarena_lite.raw.json'
OUT = ROOT / 'data/webarena_lite_129.json'
SITES = ('shopping', 'shopping_admin', 'gitlab', 'reddit')
TRIALS, MAX_STEPS, SEED, TEMPERATURE = 5, 30, 42, 0.7


def task_type(eval_types):
    if 'program_html' in eval_types:
        return 'state_change'
    if 'string_match' in eval_types:
        return 'info_lookup'
    return 'navigation'


def build():
    raw = json.loads(RAW.read_text())
    assert len(raw) == 165
    tasks = []
    for c in sorted(raw, key=lambda c: c['task_id']):
        if len(c['sites']) != 1 or c['sites'][0] not in SITES:
            continue
        ev = c['eval']['eval_types']
        tasks.append(dict(task_id=c['task_id'], site=c['sites'][0], task_type=task_type(ev), eval_types=ev,
                          intent=c['intent'], intent_template_id=c['intent_template_id'],
                          old_task_id=c['old_task_id']))
    return dict(source=str(RAW.relative_to(ROOT)), seed=SEED, seed_rule='seed + task_id*101 + trial',
                trials=TRIALS, max_steps=MAX_STEPS, temperature=TEMPERATURE, sites=list(SITES), tasks=tasks)


def check(plan):
    t = plan['tasks']
    assert len(t) == 129, len(t)
    assert Counter(x['site'] for x in t) == dict(shopping=45, shopping_admin=35, gitlab=30, reddit=19)
    assert Counter(x['task_type'] for x in t) == dict(info_lookup=54, state_change=58, navigation=17)
    assert Counter('+'.join(x['eval_types']) for x in t) == {
        'string_match': 52, 'program_html': 42, 'url_match': 17, 'url_match+program_html': 16,
        'string_match+url_match': 2}
    assert len({x['intent_template_id'] for x in t}) == 129, 'intent templates must be unique'
    by_site = Counter((x['site'], x['task_type']) for x in t)
    assert [by_site[(s, k)] for s in SITES for k in ('info_lookup', 'state_change', 'navigation')] == [
        23, 12, 10, 19, 14, 2, 10, 15, 5, 2, 17, 0]


if __name__ == '__main__':
    plan = build()
    check(plan)
    OUT.write_text(json.dumps(plan, indent=1, ensure_ascii=False) + '\n')
    print(f'wrote {OUT} ({len(plan["tasks"])} tasks)')
