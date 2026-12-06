"""Merge the four servers' task-memory results (GUIDE_TM.md), check them against assign/tm.json, print the tables.

  git pull                                  # results/tm_{wa,alf}__{s5090,a3090,b3090,r4090}.tar.gz
  .venv/bin/python tools/tm_merge.py [--allow_missing]

WebArena-Lite -> experiments/webarena_skill_sd/runs/tm_main/<arm>/<site>/results
ALFWorld      -> experiments/alfworld_skill_sd/runs/tm_main/valid_unseen/<arm>/<room>/results; success is reported as
OVERALL (unweighted mean of the four rooms, as experiments/alfworld_skill_sd/aggregate.py) and micro (over games).
Arms are printed as (rule, switch-off): EMA and wmean side by side for me0 / me0.1 / nomask.
"""
import argparse
import json
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path

from tm_status import ALF_TAG, WA_TAG

REPO = Path(__file__).resolve().parents[1]
ARMS = ['ema_me0', 'wmean_me0', 'ema_me0.1', 'wmean_me0.1', 'ema_nomask', 'wmean_nomask']
ACCUM = {'ema': 'ema', 'wmean': 'action_wmean'}
ROOMS = ('kitchen', 'living_room', 'bathroom', 'bedroom')
SITES = ('shopping', 'shopping_admin', 'gitlab', 'reddit')


def pct(xs):
    return 100 * sum(xs) / len(xs) if xs else float('nan')


def unpack(pattern, stage):
    shutil.rmtree(stage, ignore_errors=True)
    for tgz in sorted((REPO / 'results').glob(pattern)):
        with tarfile.open(tgz) as tf:
            tf.extractall(stage, filter='data')
        print(f'unpacked {tgz.name}')


def arm_ok(r, arm):
    rule, mask = arm.split('_')
    want_mask = None if mask == 'nomask' else float(mask[2:])
    no_mask = (not r['use_mask']) if 'use_mask' in r else r['ablations']['no_mask']
    return (r.get('accum') == ACCUM[rule] and r.get('k') == 5 and r.get('seed_llm') is True and
            (no_mask if want_mask is None else (not no_mask and r.get('mask_eps') == want_mask)) and
            (r.get('lam') == 0.5 if rule == 'ema' else True))


def webarena():
    assign = json.loads((REPO / 'assign/tm.json').read_text())
    where = {(site, t): slot for slot, sites in assign['slots'].items() for site, ids in sites.items() for t in ids}
    stage = REPO / 'experiments/webarena_skill_sd/runs/_tm_unpack'
    unpack('tm_wa__*.tar.gz', stage)
    out = REPO / 'experiments/webarena_skill_sd/runs/tm_main'
    bad = False
    print('\nWebArena-Lite: success rate Average / Final (trial 5), %')
    for arm in ARMS:
        tag, trials, problems = WA_TAG[arm], {}, []
        for f in sorted(stage.glob(f'*/{tag}/*/results/task_*_trial_*.json')):
            slot, site = f.parts[-5], f.parts[-3]
            r = json.loads(f.read_text())
            key = (site, r['task_id'], r['trial'])
            if key in trials:
                problems.append(f'duplicate {key}')
                continue
            if where.get((site, r['task_id'])) != slot or r.get('server') != slot.split('-')[0]:
                problems.append(f'{key} in {slot}, server={r.get("server")}, assigned {where.get((site, r["task_id"]))}')
            if not (arm_ok(r, arm) and r.get('state_retrieval') is False and not r.get('env_memory')):
                problems.append(f'{key} has different arm arguments')
            trials[key] = r
            (out / tag / site / 'results').mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out / tag / site / 'results' / f.name)
        missing = [(s, t, k) for (s, t) in where for k in range(1, 6) if (s, t, k) not in trials]
        bad |= bool(missing or problems)
        r = list(trials.values())
        line = [f"{s} {pct([x['success'] for x in r if x['site'] == s]):.1f} / "
                f"{pct([x['success'] for x in r if x['site'] == s and x['trial'] == 5]):.1f}" for s in SITES]
        print(f"  {arm:13s} n={len(r)}/{len(where) * 5} missing {len(missing)} problems {len(problems)}: " +
              ' | '.join(line) + f" | all {pct([x['success'] for x in r]):.1f} / "
              f"{pct([x['success'] for x in r if x['trial'] == 5]):.1f}")
        for pr in problems[:10]:
            print('    PROBLEM', pr)
    return bad


def alfworld():
    assign = json.loads((REPO / 'assign/tm.json').read_text())
    where = {t: s for s, d in assign['servers'].items() for st in d['streams'] for t in st['tasks']}
    stage = REPO / 'experiments/alfworld_skill_sd/runs/_tm_unpack'
    unpack('tm_alf__*.tar.gz', stage)
    out = REPO / 'experiments/alfworld_skill_sd/runs/tm_main/valid_unseen'
    bad = False
    print('\nALFWorld valid_unseen: success by trial (OVERALL = mean of rooms), Average / Final, micro Avg / Final, %')
    for arm in ARMS:
        tag, trials, problems = ALF_TAG[arm], {}, []
        for f in sorted(stage.glob(f'*/valid_unseen/{tag}/*/results/task_*_run_*.json')):
            server, room = f.parts[-6], f.parts[-3]
            r = json.loads(f.read_text())
            key = (r['task_index'], r['repeat'])
            if key in trials:
                problems.append(f'duplicate {key}')
                continue
            if where.get(r['task_index']) != server or r.get('server') != server:
                problems.append(f'{key} in {server}, server={r.get("server")}, assigned {where.get(r["task_index"])}')
            if not (arm_ok(r, arm) and r['ablations'].get('no_state_retrieval') and r.get('mode') == 'proposed'):
                problems.append(f'{key} has different arm arguments')
            trials[key] = r
            (out / tag / room / 'results').mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out / tag / room / 'results' / f.name)
        missing = [(t, k) for t in where for k in range(1, 6) if (t, k) not in trials]
        bad |= bool(missing or problems)
        by = defaultdict(list)
        for r in trials.values():
            by[(r['target'], r['repeat'])].append(bool(r['success']))
        rooms = [x for x in ROOMS if any(by[(x, k)] for k in range(1, 6))]
        overall = {k: sum(pct(by[(x, k)]) for x in rooms) / len(rooms) for k in range(1, 6)
                   if rooms and all(by[(x, k)] for x in rooms)}
        micro = {k: pct([s for x in rooms for s in by[(x, k)]]) for k in range(1, 6) if any(by[(x, k)] for x in rooms)}
        per = ' / '.join(f'{overall.get(k, float("nan")):.1f}' for k in range(1, 6))
        avg = sum(overall.values()) / len(overall) if overall else float('nan')
        mavg = sum(micro.values()) / len(micro) if micro else float('nan')
        print(f'  {arm:13s} n={len(trials)}/670 missing {len(missing)} problems {len(problems)}: trials 1-5 {per} | '
              f'Avg {avg:.1f} Final {overall.get(5, float("nan")):.1f} | micro Avg {mavg:.1f} '
              f'Final {micro.get(5, float("nan")):.1f}')
        for pr in problems[:10]:
            print('    PROBLEM', pr)
    return bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--allow_missing', action='store_true', help='tables from what is there (partial merge)')
    a = p.parse_args()
    bad = webarena()
    bad |= alfworld()
    if bad and not a.allow_missing:
        raise SystemExit('\nmerge incomplete or inconsistent (see above); --allow_missing for partial tables')


if __name__ == '__main__':
    main()
