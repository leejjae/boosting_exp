"""Merge the three servers' R_k results (GUIDE_Rk.md), check them against the assignments, print the tables.

  git pull                                  # results/rk_{wa,alf}__{s5090,a3090,b3090}.tar.gz
  .venv/bin/python tools/rk_merge.py [--allow_missing]

WebArena-Lite -> experiments/webarena_skill_sd/runs/main/<arm>/<site>/results (as the earlier arms; the K5 proposed
arm = action_ema, merged by tools/k5p_merge.py, is printed alongside when present).
ALFWorld      -> experiments/alfworld_skill_sd/runs/main/valid_unseen/<arm>/<room>/results; success is reported as
OVERALL (unweighted mean of the four rooms, as experiments/alfworld_skill_sd/aggregate.py) and micro (over games).
"""
import argparse
import json
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WA_ARMS = ['skill_nostate_K5_seed', 'skill_nostate_K5_wmean_b1_me0_seed', 'skill_nostate_K5_wmean_b1_me0.1_seed',
           'skill_nostate_K5_wmean_b1_nomask_seed']
ALF_ARMS = ['proposed_label_action_ema_b1_l0.5_e0.1_W2_nostate_K5_seed',
            'proposed_label_wmean_b1_me0_W2_nostate_K5_seed', 'proposed_label_wmean_b1_me0.1_W2_nostate_K5_seed',
            'proposed_label_wmean_b1_W2_nomask_nostate_K5_seed']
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


def webarena(a):
    assign = json.loads((REPO / 'assign/k5_proposed.json').read_text())
    where = {(site, t): slot for slot, sites in assign['slots'].items() for site, ids in sites.items() for t in ids}
    stage = REPO / 'experiments/webarena_skill_sd/runs/_rk_unpack'
    unpack('rk_wa__*.tar.gz', stage)
    out = REPO / 'experiments/webarena_skill_sd/runs/main'
    rows, bad = {}, False
    for arm in WA_ARMS[1:]:
        trials, problems = {}, []
        for f in sorted(stage.glob(f'*/{arm}/*/results/task_*_trial_*.json')):
            slot, site = f.parts[-5], f.parts[-3]
            r = json.loads(f.read_text())
            key = (site, r['task_id'], r['trial'])
            if key in trials:
                problems.append(f'duplicate {key}')
                continue
            if where.get((site, r['task_id'])) != slot or r.get('server') != slot.split('-')[0]:
                problems.append(f'{key} in {slot}, server={r.get("server")}, assigned {where.get((site, r["task_id"]))}')
            if (r.get('mode'), r.get('k'), r.get('state_retrieval'), r.get('seed_llm'), r.get('accum')) != \
                    ('proposed', 5, False, True, 'action_wmean'):
                problems.append(f'{key} has different arm arguments')
            trials[key] = r
            (out / arm / site / 'results').mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out / arm / site / 'results' / f.name)
        missing = [(s, t, k) for (s, t) in where for k in range(1, 6) if (s, t, k) not in trials]
        print(f'{arm}: {len(trials)} trials (expected {len(where) * 5}), missing {len(missing)}, problems {len(problems)}')
        for pr in problems[:10]:
            print('  PROBLEM', pr)
        bad |= bool(missing or problems)
        rows[arm] = list(trials.values())
    k5 = out / WA_ARMS[0]
    rows[WA_ARMS[0]] = [json.loads(f.read_text()) for f in k5.glob('*/results/task_*_trial_*.json')]
    print('\nWebArena-Lite: success rate Average / Final (trial 5), %')
    for arm in WA_ARMS:
        r = rows[arm]
        if not r:
            print(f'  {arm}: (no trials)')
            continue
        line = [f"{s} {pct([x['success'] for x in r if x['site'] == s]):.1f} / "
                f"{pct([x['success'] for x in r if x['site'] == s and x['trial'] == 5]):.1f}" for s in SITES]
        print(f"  {arm} (n={len(r)}): " + ' | '.join(line) +
              f" | all {pct([x['success'] for x in r]):.1f} / {pct([x['success'] for x in r if x['trial'] == 5]):.1f}")
    return bad


def alfworld(a):
    assign = json.loads((REPO / 'assign/alf_rk.json').read_text())
    where = {t: s for s, d in assign['servers'].items() for st in d['streams'] for t in st['tasks']}
    stage = REPO / 'experiments/alfworld_skill_sd/runs/_rk_unpack'
    unpack('rk_alf__*.tar.gz', stage)
    out = REPO / 'experiments/alfworld_skill_sd/runs/main/valid_unseen'
    bad = False
    print('\nALFWorld valid_unseen: success by trial (OVERALL = mean of rooms), Average / Final, micro Avg / Final, %')
    for arm in ALF_ARMS:
        trials, problems = {}, []
        for f in sorted(stage.glob(f'*/valid_unseen/{arm}/*/results/task_*_run_*.json')):
            server, room = f.parts[-6], f.parts[-3]
            r = json.loads(f.read_text())
            key = (r['task_index'], r['repeat'])
            if key in trials:
                problems.append(f'duplicate {key}')
                continue
            if where.get(r['task_index']) != server or r.get('server') != server:
                problems.append(f'{key} in {server}, server={r.get("server")}, assigned {where.get(r["task_index"])}')
            if (r.get('mode'), r.get('k'), r.get('seed_llm'), r['ablations'].get('no_state_retrieval')) != \
                    ('proposed', 5, True, True):
                problems.append(f'{key} has different arm arguments')
            trials[key] = r
            (out / arm / room / 'results').mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out / arm / room / 'results' / f.name)
        missing = [(t, k) for t in where for k in range(1, 6) if (t, k) not in trials]
        bad |= bool(missing or problems)
        by = defaultdict(list)
        for r in trials.values():
            by[(r['target'], r['repeat'])].append(bool(r['success']))
        rooms = [x for x in ROOMS if any(by[(x, k)] for k in range(1, 6))]
        overall = {k: sum(pct(by[(x, k)]) for x in rooms) / len(rooms) for k in range(1, 6) if rooms and all(by[(x, k)] for x in rooms)}
        micro = {k: pct([s for x in rooms for s in by[(x, k)]]) for k in range(1, 6) if any(by[(x, k)] for x in rooms)}
        per = ' / '.join(f'{overall.get(k, float("nan")):.1f}' for k in range(1, 6))
        avg = sum(overall.values()) / len(overall) if overall else float('nan')
        mavg = sum(micro.values()) / len(micro) if micro else float('nan')
        print(f'  {arm}: n={len(trials)}/670, missing {len(missing)}, problems {len(problems)}')
        print(f'    trials 1-5 {per} | Avg {avg:.1f} Final {overall.get(5, float("nan")):.1f} '
              f'| micro Avg {mavg:.1f} Final {micro.get(5, float("nan")):.1f}')
        for pr in problems[:10]:
            print('    PROBLEM', pr)
    return bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--allow_missing', action='store_true', help='tables from what is there (partial merge)')
    a = p.parse_args()
    bad = webarena(a)
    bad |= alfworld(a)
    if bad and not a.allow_missing:
        raise SystemExit('\nmerge incomplete or inconsistent (see above); --allow_missing for partial tables')


if __name__ == '__main__':
    main()
