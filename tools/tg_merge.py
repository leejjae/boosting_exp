"""Merge the three servers' text-game results (GUIDE_TG.md), check them against assign/tg.json, print the tables.

  git pull                                     # results/tg_{jer,sci}__{s5090,a3090,r4090}.tar.gz
  .venv_tg/bin/python tools/tg_merge.py [--allow_missing] [--local s5090]

--local SERVER reads that server's results from its runs folder instead of its tarball (before it is packed).
Jericho (10 games): per game score Average (trials 1-5) / Final (trial 5), raw points and % of the game's maximum;
overall = mean over games of the % score. ScienceWorld (271 tasks, 30 types): score (0-100, negative clipped to 0)
and success (score 100), Average / Final, per type and overall (macro = mean of the 30 types, micro = over tasks).
All numbers in %, two decimals.
"""
import argparse
import json
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / 'experiments/textgame_skill_sd/data'
RUNS = REPO / 'experiments/textgame_skill_sd/runs'
TAG = {'ema_nomask': 'proposed_label_ema_b1_l0.5_W2_nomask_nostate_K5_seed',
       'wmean_nomask': 'proposed_label_wmean_b1_W2_nomask_nostate_K5_seed'}
ACCUM = {'ema_nomask': 'ema', 'wmean_nomask': 'action_wmean'}
PLAN = {'jericho': 'jericho_10.json', 'sciworld': 'sciworld_test271.json'}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float('nan')


def arm_ok(r, arm):
    return (r.get('accum') == ACCUM[arm] and r.get('use_mask') is False and r.get('state_retrieval') is False
            and r.get('k') == 5 and r.get('seed_llm') is True and r.get('beta') == 1.0 and r.get('mode') == 'proposed'
            and (r.get('lam') == 0.5 if arm == 'ema_nomask' else True) and r.get('max_steps') == 50)


def collect(stage, bench, local):
    assign = json.loads((REPO / 'assign/tg.json').read_text())
    where = {t: s for s, d in assign['servers'].items() for st in d[bench]['streams'] for t in st['tasks']}
    shutil.rmtree(stage, ignore_errors=True)
    for tgz in sorted((REPO / 'results').glob(f'tg_{bench[:3]}__*.tar.gz')):
        if tgz.name.split('__')[1].split('.')[0] in local:
            continue
        with tarfile.open(tgz) as tf:
            tf.extractall(stage, filter='data')
        print(f'unpacked {tgz.name}')
    for srv in local:
        if not (RUNS / 'tg' / srv / bench).exists():
            continue
        shutil.copytree(RUNS / 'tg' / srv / bench, stage / srv / bench, dirs_exist_ok=True)
        print(f'added {srv} local runs ({bench})')
    return where


def table(bench, local):
    plan = json.loads((DATA / PLAN[bench]).read_text())
    tasks = {t['index']: t for t in plan['tasks']}
    stage = RUNS / f'_tg_unpack_{bench}'
    where = collect(stage, bench, local)
    out = RUNS / 'tg_main' / bench
    bad = False
    rows = {}
    for arm, tag in TAG.items():
        trials, problems = {}, []
        for f in sorted(stage.glob(f'*/{bench}/{tag}/*/results/task_*_run_*.json')):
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
            (out / tag / r['group'] / 'results').mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out / tag / r['group'] / 'results' / f.name)
        missing = [(t, k) for t in tasks for k in range(1, 6) if (t, k) not in trials]
        bad |= bool(missing or problems)
        rows[arm] = trials
        print(f'  {arm}: n={len(trials)}/{len(tasks) * 5} missing {len(missing)} problems {len(problems)}')
        for pr in problems[:10]:
            print('    PROBLEM', pr)
    return tasks, rows, bad


def jericho(local):
    print('\nJericho (10 games, 5 trials, 50 steps)')
    tasks, rows, bad = table('jericho', local)
    print('  score Average / Final: raw points (% of max)')
    for t in sorted(tasks):
        g = tasks[t]
        line = []
        for arm in TAG:
            sc = {k: rows[arm][(t, k)]['score'] for k in range(1, 6) if (t, k) in rows[arm]}
            avg, fin = mean(sc.values()), sc.get(5, float('nan'))
            line.append(f'{arm} {avg:.2f} / {fin:.2f} ({100 * avg / g["max_score"]:.2f}% / {100 * fin / g["max_score"]:.2f}%)')
        print(f'  {g["game"]:10s} max {g["max_score"]:3d} | ' + ' | '.join(line))
    for arm in TAG:
        per_k = {k: mean(100 * rows[arm][(t, k)]['norm_score'] for t in tasks if (t, k) in rows[arm]) for k in range(1, 6)}
        print(f'  OVERALL {arm:13s} % of max, trials 1-5: ' + ' / '.join(f'{per_k[k]:.2f}' for k in range(1, 6))
              + f' | Avg {mean(per_k.values()):.2f} Final {per_k[5]:.2f}')
    return bad


def sciworld(local):
    print('\nScienceWorld (271 tasks = 30 types x up to 10 test variations, easy, 5 trials, 50 steps)')
    tasks, rows, bad = table('sciworld', local)
    types = sorted({t['task_name'] for t in tasks.values()}, key=lambda n: min(t['task_num'] for t in tasks.values()
                                                                             if t['task_name'] == n))
    print('  per type: score Average / Final | success Average / Final (%)')
    for name in types:
        ids = [i for i, t in tasks.items() if t['task_name'] == name]
        line = []
        for arm in TAG:
            r = rows[arm]
            sc = [r[(i, k)]['score'] for i in ids for k in range(1, 6) if (i, k) in r]
            sf = [r[(i, 5)]['score'] for i in ids if (i, 5) in r]
            su = [100 * r[(i, k)]['success'] for i in ids for k in range(1, 6) if (i, k) in r]
            uf = [100 * r[(i, 5)]['success'] for i in ids if (i, 5) in r]
            line.append(f'{arm} {mean(sc):.2f} / {mean(sf):.2f} | {mean(su):.2f} / {mean(uf):.2f}')
        print(f'  {name[:44]:44s} ({len(ids):2d}) ' + ' || '.join(line))
    for arm in TAG:
        r = rows[arm]
        for metric, f in (('score', lambda x: x['score']), ('success', lambda x: 100 * x['success'])):
            micro = {k: mean(f(r[(i, k)]) for i in tasks if (i, k) in r) for k in range(1, 6)}
            macro = {k: mean(mean(f(r[(i, k)]) for i in tasks if tasks[i]['task_name'] == n and (i, k) in r)
                             for n in types) for k in range(1, 6)}
            print(f'  OVERALL {arm:13s} {metric:7s} macro trials 1-5: ' + ' / '.join(f'{macro[k]:.2f}' for k in range(1, 6))
                  + f' | Avg {mean(macro.values()):.2f} Final {macro[5]:.2f} | micro Avg {mean(micro.values()):.2f} '
                  f'Final {micro[5]:.2f}')
    return bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--allow_missing', action='store_true')
    p.add_argument('--local', default='', help='comma-separated servers read from runs/tg/<server> (not packed yet)')
    a = p.parse_args()
    local = [s for s in a.local.split(',') if s]
    bad = jericho(local)
    bad |= sciworld(local)
    if bad and not a.allow_missing:
        raise SystemExit('\nmerge incomplete or inconsistent (see above); --allow_missing for partial tables')


if __name__ == '__main__':
    main()
