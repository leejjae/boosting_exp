"""Merge the three servers' K5 proposed results, check them against the assignment, and print the tables.

  git pull                                    # results/skill_nostate_K5_seed__{s5090,a3090,b3090}.tar.gz
  .venv/bin/python tools/k5p_merge.py         # -> experiments/webarena_skill_sd/runs/main/skill_nostate_K5_seed/<site>/results

Checks: every task of the plan has trials 1..5 exactly once, from the slot (server, set) the assignment gave it,
with the arm's arguments; trials that ended as infra_failure are counted and listed.
"""
import argparse
import collections
import json
import shutil
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SITES = ('shopping', 'shopping_admin', 'gitlab', 'reddit')
TYPES = ('info_lookup', 'state_change', 'navigation')


def pct(xs):
    return 100 * sum(xs) / len(xs) if xs else float('nan')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', type=Path, default=REPO / 'results')
    p.add_argument('--out', type=Path, default=REPO / 'experiments/webarena_skill_sd/runs/main')
    p.add_argument('--allow_missing', action='store_true', help='tables from what is there (partial merge)')
    a = p.parse_args()
    assign = json.loads((REPO / 'assign/k5_proposed.json').read_text())
    arm = assign['arm']
    where = {(site, t): slot for slot, sites in assign['slots'].items() for site, ids in sites.items() for t in ids}

    stage = a.out.parent / '_k5p_unpack'
    shutil.rmtree(stage, ignore_errors=True)
    for tgz in sorted(a.results.glob(f'{arm}__*.tar.gz')):
        with tarfile.open(tgz) as tf:
            tf.extractall(stage, filter='data')
        print(f'unpacked {tgz.name}')

    dest = a.out / arm
    trials, problems = {}, []
    for f in sorted(stage.glob(f'*/{arm}/*/results/task_*_trial_*.json')):
        slot, site = f.parts[-5], f.parts[-3]
        r = json.loads(f.read_text())
        key = (site, r['task_id'], r['trial'])
        if key in trials:
            problems.append(f'duplicate {key} in {slot}')
            continue
        if where.get((site, r['task_id'])) != slot:
            problems.append(f'{key} ran in {slot}, assigned to {where.get((site, r["task_id"]))}')
        if r.get('server') != slot.split('-')[0] or r.get('site_set') != slot.split('-')[1]:
            problems.append(f'{key} records server={r.get("server")} set={r.get("site_set")} but lies in {slot}')
        if (r.get('mode'), r.get('k'), r.get('state_retrieval'), r.get('seed_llm'), r.get('mask')) != ('proposed', 5, False, True, 'state'):
            problems.append(f'{key} has different arm arguments')
        trials[key] = r
        (dest / site / 'results').mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest / site / 'results' / f.name)
    missing = [(s, t, k) for (s, t) in where for k in range(1, 6) if (s, t, k) not in trials]
    infra = sorted(k for k, r in trials.items() if r.get('status') != 'complete')
    print(f'{len(trials)} trials merged into {dest} (expected {len(where) * 5}); missing {len(missing)}; '
          f'infra_failure {len(infra)} {infra[:10]}')
    for pr in problems[:20]:
        print('PROBLEM', pr)
    if (missing or problems) and not a.allow_missing:
        raise SystemExit('merge incomplete or inconsistent (see above); --allow_missing for partial tables')

    rows = list(trials.values())
    print(f'\n{arm}: success rate Average / Final (trial 5), %')
    line = []
    for s in SITES + ('all',):
        rs = [r for r in rows if s == 'all' or r['site'] == s]
        line.append(f"{s} {pct([r['success'] for r in rs]):.2f} / {pct([r['success'] for r in rs if r['trial'] == 5]):.2f} (n={len(rs)})")
    print('  ' + ' | '.join(line))
    print('  by trial: ' + '  '.join(f"{k}: {pct([r['success'] for r in rows if r['trial'] == k]):.1f}" for k in range(1, 6)))
    print('  by type:  ' + '  '.join(f"{t}: {pct([r['success'] for r in rows if r['task_type'] == t]):.1f} / "
                                     f"{pct([r['success'] for r in rows if r['task_type'] == t and r['trial'] == 5]):.1f}" for t in TYPES))
    by = collections.defaultdict(list)
    for r in rows:
        by[r.get('server')].append(r['success'])
    print('  by server (different tasks, not comparable as a quality measure): ' +
          '  '.join(f'{k}: {pct(v):.1f} (n={len(v)})' for k, v in sorted(by.items())))
    ends = collections.Counter(r.get('end_reason') for r in rows)
    print('  end reasons: ' + ', '.join(f'{k} {v}' for k, v in ends.most_common()))


if __name__ == '__main__':
    main()
