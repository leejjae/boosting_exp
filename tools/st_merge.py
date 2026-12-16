"""Merge the three servers' self-teacher (st_all) results (GUIDE_ST.md), check them against assign/st.json, print the
tables in the format of tools/tm_merge.py (two decimals), with the TM nomask arms beside them when their merged runs
exist (runs/tm_main, made by tools/tm_merge.py).

  git pull                                         # results/st_{wa,alf}__{s5090,a3090,r4090}.tar.gz
  .venv/bin/python tools/st_merge.py [--allow_missing] [--local s5090]

--local SERVER reads that server's results from its runs/st folder instead of its tarball (before it is packed).
"""
import argparse
import json
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path

from tm_status import ALF_TAG, WA_TAG

REPO = Path(__file__).resolve().parents[1]
WA = REPO / 'experiments/webarena_skill_sd/runs'
ALF = REPO / 'experiments/alfworld_skill_sd/runs'
ROOMS = ('kitchen', 'living_room', 'bathroom', 'bedroom')
SITES = ('shopping', 'shopping_admin', 'gitlab', 'reddit')
COMPARE = ('ema_nomask', 'wmean_nomask')


def pct(xs):
    xs = list(xs)
    return 100 * sum(xs) / len(xs) if xs else float('nan')


def unpack(pattern, stage, local, local_src):
    shutil.rmtree(stage, ignore_errors=True)
    for tgz in sorted((REPO / 'results').glob(pattern)):
        if tgz.name.split('__')[1].split('.')[0] in local:
            continue
        with tarfile.open(tgz) as tf:
            tf.extractall(stage, filter='data')
        print(f'unpacked {tgz.name}')
    for srv in local:
        for src, dst in local_src(srv):
            if src.exists():
                shutil.copytree(src, stage / dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns('streams'))
                print(f'added local {src.relative_to(REPO)}')


def st_ok(r):
    return r.get('mode') == 'st_all' and r.get('k') == 5 and r.get('seed_llm') is True


def wa_rows(trials):
    r = list(trials.values())
    line = [f"{s} {pct(x['success'] for x in r if x['site'] == s):.2f} / "
            f"{pct(x['success'] for x in r if x['site'] == s and x['trial'] == 5):.2f}" for s in SITES]
    return ' | '.join(line) + f" | all {pct(x['success'] for x in r):.2f} / {pct(x['success'] for x in r if x['trial'] == 5):.2f}"


def webarena(local):
    assign = json.loads((REPO / 'assign/st.json').read_text())
    where = {(site, t): slot for slot, sites in assign['slots'].items() for site, ids in sites.items() for t in ids}
    stage = WA / '_st_unpack'
    unpack('st_wa__*.tar.gz', stage, local,
           lambda srv: [(WA / 'st' / slot, slot) for slot in assign['slots'] if slot.startswith(srv + '-')])
    tag = WA_TAG['st_all']
    trials, problems = {}, []
    for f in sorted(stage.glob(f'*/{tag}/*/results/task_*_trial_*.json')):
        slot, site = f.parts[-5], f.parts[-3]
        r = json.loads(f.read_text())
        key = (site, r['task_id'], r['trial'])
        if key in trials:
            problems.append(f'duplicate {key}')
            continue
        if where.get((site, r['task_id'])) != slot or r.get('server') != slot.split('-')[0]:
            problems.append(f'{key} in {slot}, server={r.get("server")}, assigned {where.get((site, r["task_id"]))}')
        if not (st_ok(r) and r.get('state_retrieval') is False):
            problems.append(f'{key} has different arm arguments')
        trials[key] = r
        (WA / 'st_main' / tag / site / 'results').mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, WA / 'st_main' / tag / site / 'results' / f.name)
    missing = [(s, t, k) for (s, t) in where for k in range(1, 6) if (s, t, k) not in trials]
    print('\nWebArena-Lite: success rate Average / Final (trial 5), %')
    print(f'  {"st_all":13s} n={len(trials)}/{len(where) * 5} missing {len(missing)} problems {len(problems)}: '
          + wa_rows(trials))
    for pr in problems[:10]:
        print('    PROBLEM', pr)
    for arm in COMPARE:  # TM runs, same tasks
        d = WA / 'tm_main' / WA_TAG[arm]
        tm = {(f.parts[-3], int(f.name.split('_')[1]), int(f.stem.split('_')[-1])): json.loads(f.read_text())
              for f in d.glob('*/results/task_*_trial_*.json')}
        if tm:
            print(f'  {arm:13s} n={len(tm)} (TM): ' + wa_rows(tm))
    return bool(missing or problems)


def alf_line(trials):
    by = defaultdict(list)
    for r in trials.values():
        by[(r['target'], r['repeat'])].append(bool(r['success']))
    rooms = [x for x in ROOMS if any(by[(x, k)] for k in range(1, 6))]
    overall = {k: sum(pct(by[(x, k)]) for x in rooms) / len(rooms) for k in range(1, 6)
               if rooms and all(by[(x, k)] for x in rooms)}
    micro = {k: pct([s for x in rooms for s in by[(x, k)]]) for k in range(1, 6) if any(by[(x, k)] for x in rooms)}
    per = ' / '.join(f'{overall.get(k, float("nan")):.2f}' for k in range(1, 6))
    avg = sum(overall.values()) / len(overall) if overall else float('nan')
    mavg = sum(micro.values()) / len(micro) if micro else float('nan')
    room = ' | '.join(f'{x} {sum(pct(by[(x, k)]) for k in range(1, 6)) / 5:.2f} / {pct(by[(x, 5)]):.2f}' for x in rooms)
    return (f'trials 1-5 {per} | Avg {avg:.2f} Final {overall.get(5, float("nan")):.2f} | micro Avg {mavg:.2f} '
            f'Final {micro.get(5, float("nan")):.2f}\n      rooms {room}')


def alfworld(local):
    assign = json.loads((REPO / 'assign/st.json').read_text())
    where = {t: s for s, d in assign['servers'].items() for st in d['streams'] for t in st['tasks']}
    stage = ALF / '_st_unpack'
    unpack('st_alf__*.tar.gz', stage, local, lambda srv: [(ALF / 'st' / srv, srv)])
    tag = ALF_TAG['st_all']
    trials, problems = {}, []
    for f in sorted(stage.glob(f'*/valid_unseen/{tag}/*/results/task_*_run_*.json')):
        server, room = f.parts[-6], f.parts[-3]
        r = json.loads(f.read_text())
        key = (r['task_index'], r['repeat'])
        if key in trials:
            problems.append(f'duplicate {key}')
            continue
        if where.get(r['task_index']) != server or r.get('server') != server:
            problems.append(f'{key} in {server}, server={r.get("server")}, assigned {where.get(r["task_index"])}')
        if not (st_ok(r) and r['ablations'].get('no_state_retrieval')):
            problems.append(f'{key} has different arm arguments')
        trials[key] = r
        (ALF / 'st_main/valid_unseen' / tag / room / 'results').mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, ALF / 'st_main/valid_unseen' / tag / room / 'results' / f.name)
    missing = [(t, k) for t in where for k in range(1, 6) if (t, k) not in trials]
    print('\nALFWorld valid_unseen: success by trial (OVERALL = mean of rooms), Average / Final, micro Avg / Final, %')
    print(f'  {"st_all":13s} n={len(trials)}/670 missing {len(missing)} problems {len(problems)}: ' + alf_line(trials))
    for pr in problems[:10]:
        print('    PROBLEM', pr)
    for arm in COMPARE:
        d = ALF / 'tm_main/valid_unseen' / ALF_TAG[arm]
        tm = {}
        for f in d.glob('*/results/task_*_run_*.json'):
            r = json.loads(f.read_text())
            tm[(r['task_index'], r['repeat'])] = r
        if tm:
            print(f'  {arm:13s} n={len(tm)} (TM): ' + alf_line(tm))
    return bool(missing or problems)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--allow_missing', action='store_true')
    p.add_argument('--local', default='', help='comma-separated servers read from runs/st (not packed yet)')
    a = p.parse_args()
    local = [s for s in a.local.split(',') if s]
    bad = webarena(local)
    bad |= alfworld(local)
    if bad and not a.allow_missing:
        raise SystemExit('\nmerge incomplete or inconsistent (see above); --allow_missing for partial tables')


if __name__ == '__main__':
    main()
