"""Merge the three servers' text-game results: our arms (EMA / wmean nomask, GUIDE_TG.md, results/tg_*) and the
baselines (st_all, ReAct, Reflexion, AWM, ACE, JitRL, GUIDE_TGB.md, results/tgb_*), check every trial against its
assignment and arm arguments, and print one table per benchmark (two decimals).

  git pull
  .venv_tg/bin/python tools/tgb_merge.py [--allow_missing] [--local s5090] [--arms ema_nomask,st_all,...]

Jericho: per game raw points Average (trials 1-5) / Final (trial 5); OVERALL = mean over games of % of the maximum.
ScienceWorld: per type score Average / Final; OVERALL score and success (score 100), macro (mean of the 30 types) and
micro (over tasks). --local SERVER reads that server's runs folders instead of its tarballs.
"""
import argparse
import json
import shutil
import tarfile
from pathlib import Path

from tg_merge import ACCUM, TAG as TG_TAG, arm_ok as tg_arm_ok, mean

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / 'experiments/textgame_skill_sd/data'
RUNS = REPO / 'experiments/textgame_skill_sd/runs'
PLAN = {'jericho': 'jericho_10.json', 'sciworld': 'sciworld_test271.json'}
TGB_TAG = {'st_all': 'st_all_label_W2_nostate_K5_seed', 'react': 'react', 'reflexion': 'reflexion', 'awm': 'awm',
           'ace': 'ace', 'jitrl': 'jitrl'}
ARMS = list(TG_TAG) + list(TGB_TAG)


def source(arm):
    return 'tg' if arm in TG_TAG else 'tgb'


def tag_of(arm):
    return TG_TAG.get(arm) or TGB_TAG[arm]


def arm_ok(r, arm):
    if arm in ACCUM:
        return tg_arm_ok(r, arm)
    if arm == 'st_all':
        return (r.get('mode') == 'st_all' and r.get('k') == 5 and r.get('seed_llm') is True
                and r.get('state_retrieval') is False and r.get('max_steps') == 50)
    return r.get('method') == arm and r.get('k') == 5 and r.get('seed_llm') is True and r.get('max_steps') == 50


def where_of(arm, bench):
    if source(arm) == 'tg':
        servers = json.loads((REPO / 'assign/tg.json').read_text())['servers']
        return {t: s for s, d in servers.items() for st in d[bench]['streams'] for t in st['tasks']}
    a = json.loads((REPO / 'assign/tgb.json').read_text())
    return {t: s for s, d in a['servers'].items() for st in d[a['scope'][arm]][bench]['streams'] for t in st['tasks']}


def unpack(src, bench, local):
    stage = RUNS / f'_{src}_unpack_{bench}'
    shutil.rmtree(stage, ignore_errors=True)
    for tgz in sorted((REPO / 'results').glob(f'{src}_{bench[:3]}__*.tar.gz')):
        if tgz.name.split('__')[1].split('.')[0] in local:
            continue
        with tarfile.open(tgz) as tf:
            tf.extractall(stage, filter='data')
        print(f'unpacked {tgz.name}')
    for srv in local:
        if (RUNS / src / srv / bench).exists():
            shutil.copytree(RUNS / src / srv / bench, stage / srv / bench, dirs_exist_ok=True)
            print(f'added {srv} local runs ({src}, {bench})')
    return stage


def table(bench, arms, local):
    plan = json.loads((DATA / PLAN[bench]).read_text())
    tasks = {t['index']: t for t in plan['tasks']}
    stages = {src: unpack(src, bench, local) for src in {source(a) for a in arms}}
    bad, rows = False, {}
    for arm in arms:
        where, trials, problems = where_of(arm, bench), {}, []
        for f in sorted(stages[source(arm)].glob(f'*/{bench}/{tag_of(arm)}/*/results/task_*_run_*.json')):
            server = f.parts[-6]
            r = json.loads(f.read_text())
            key = (r['task_index'], r['repeat'])
            if key in trials:
                problems.append(f'duplicate {key}')
                continue
            if where.get(r['task_index']) != server or r.get('server') != server:
                problems.append(f'{key} in {server}, server={r.get("server")}, assigned {where.get(r["task_index"])}')
            if not arm_ok(r, arm):
                problems.append(f'{key} has different arm arguments')
            trials[key] = r
        missing = [(t, k) for t in tasks for k in range(1, 6) if (t, k) not in trials]
        bad |= bool(missing or problems)
        rows[arm] = trials
        print(f'  {arm:13s} n={len(trials)}/{len(tasks) * 5} missing {len(missing)} problems {len(problems)}')
        for pr in problems[:5]:
            print('    PROBLEM', pr)
    return tasks, rows, bad


def jericho(arms, local):
    print('\nJericho (10 games, 5 trials, 50 steps)')
    tasks, rows, bad = table('jericho', arms, local)
    print('  raw points, Average / Final')
    print(f'  {"game":10s} {"max":>4s} | ' + ' | '.join(f'{a:>15s}' for a in arms))
    for t in sorted(tasks):
        g, cells = tasks[t], []
        for arm in arms:
            sc = {k: rows[arm][(t, k)]['score'] for k in range(1, 6) if (t, k) in rows[arm]}
            cells.append(f'{mean(sc.values()):6.2f} / {sc.get(5, float("nan")):6.2f}')
        print(f'  {g["game"]:10s} {g["max_score"]:4d} | ' + ' | '.join(cells))
    print('  OVERALL: mean over games of % of the maximum, trials 1-5 | Average / Final')
    for arm in arms:
        per_k = {k: mean(100 * rows[arm][(t, k)]['norm_score'] for t in tasks if (t, k) in rows[arm]) for k in range(1, 6)}
        print(f'  {arm:13s} ' + ' / '.join(f'{per_k[k]:5.2f}' for k in range(1, 6))
              + f' | {mean(per_k.values()):.2f} / {per_k[5]:.2f}')
    return bad


def sciworld(arms, local):
    print('\nScienceWorld (271 tasks = 30 types, easy, 5 trials, 50 steps)')
    tasks, rows, bad = table('sciworld', arms, local)
    types = sorted({t['task_name'] for t in tasks.values()},
                   key=lambda n: min(t['task_num'] for t in tasks.values() if t['task_name'] == n))
    print('  per type: score Average / Final')
    print(f'  {"type":32s} {"n":>2s} | ' + ' | '.join(f'{a:>15s}' for a in arms))
    for name in types:
        ids = [i for i, t in tasks.items() if t['task_name'] == name]
        cells = []
        for arm in arms:
            r = rows[arm]
            sc = [r[(i, k)]['score'] for i in ids for k in range(1, 6) if (i, k) in r]
            sf = [r[(i, 5)]['score'] for i in ids if (i, 5) in r]
            cells.append(f'{mean(sc):6.2f} / {mean(sf):6.2f}')
        print(f'  {name[:32]:32s} {len(ids):2d} | ' + ' | '.join(cells))
    print('  OVERALL (macro over types | micro over tasks): Average / Final')
    for arm in arms:
        r, parts = rows[arm], []
        for metric, f in (('score', lambda x: x['score']), ('success', lambda x: 100 * x['success'])):
            micro = {k: mean(f(r[(i, k)]) for i in tasks if (i, k) in r) for k in range(1, 6)}
            macro = {k: mean(mean(f(r[(i, k)]) for i in tasks if tasks[i]['task_name'] == n and (i, k) in r)
                             for n in types) for k in range(1, 6)}
            parts.append(f'{metric} {mean(macro.values()):.2f} / {macro[5]:.2f} | micro {mean(micro.values()):.2f} / '
                         f'{micro[5]:.2f}')
        print(f'  {arm:13s} ' + '   ||   '.join(parts))
    return bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--allow_missing', action='store_true')
    p.add_argument('--local', default='', help='comma-separated servers read from runs/{tg,tgb}/<server>')
    p.add_argument('--arms', default=','.join(ARMS))
    a = p.parse_args()
    local = [s for s in a.local.split(',') if s]
    arms = [x for x in a.arms.split(',') if x]
    assert all(x in ARMS for x in arms), arms
    bad = jericho(arms, local)
    bad |= sciworld(arms, local)
    if bad and not a.allow_missing:
        raise SystemExit('\nmerge incomplete or inconsistent (see above); --allow_missing for partial tables')


if __name__ == '__main__':
    main()
