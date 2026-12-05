"""specification_memory.md 7 (pre-check): apply the rule part of the environment memory (3.1-3.3, no filter) to saved
trials, environment by environment in task order, and print the size of f0 and how often it would have been read.

  python3 tools/em_offline.py wa  <dir with .../<site>/results/task_*_trial_*.json> [...]
  python3 tools/em_offline.py alf <dir with .../<room>/results/task_*_run_*.json> [...]
"""
import collections
import glob
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import env_memory as em  # noqa: E402


def load(kind, roots):
    pat = 'task_*_trial_*.json' if kind == 'wa' else 'task_*_run_*.json'
    by_env = collections.defaultdict(lambda: collections.defaultdict(dict))
    for root in roots:
        for f in glob.glob(f'{root}/**/results/{pat}', recursive=True):
            j = json.load(open(f))
            if kind == 'wa':
                by_env[j['site']][j['task_id']][j['trial']] = j.get('evidence_buffer') or []
            else:
                by_env[j['target']][j['task_index']][j['repeat']] = j['steps']
    return by_env


def main():
    kind, roots = sys.argv[1], sys.argv[2:]
    by_env = load(kind, roots)
    rec_of = em.wa_records if kind == 'wa' else em.alf_records
    tot = collections.Counter()
    for env in sorted(by_env):
        mem = em.EnvMemory(filtering=False)
        start_sizes, made, deleted = [], 0, 0
        steps = nonempty = hit = 0
        reseen = reseen_same = 0
        for task in sorted(by_env[env]):
            trials = by_env[env][task]
            start_sizes.append(len(mem.f0))
            idx, first = mem.index(), set()
            for k in sorted(trials):
                for r in rec_of([trials[k]]):
                    steps += 1
                    nonempty += bool(mem.f0)
                    p = em.pair_id(r['s'], r['a'])
                    if p in idx:
                        hit += 1
                        if p not in first:
                            first.add(p)
                            reseen += 1
                            reseen_same += r['key'] == idx[p]
            log = mem.update(task, rec_of([trials[k] for k in sorted(trials)]))
            made += len(log['new'])
            deleted += len(log['removed'])
        n_multi = log['n_pairs_multi_task']
        print(f"{env:15s} tasks={len(by_env[env]):3d} pairs={log['n_pairs']:5d} multi_task={n_multi:4d} "
              f"eligible={log['n_eligible']:4d} f0={len(mem.f0):3d} (~{len(mem.block()) // 4} tok) "
              f"start_median={statistics.median(start_sizes[1:] or [0]):.1f} made={made} deleted={deleted} "
              f"steps_f0={nonempty / max(1, steps):.1%} steps_hit={hit / max(1, steps):.1%} "
              f"reseen_same={reseen_same}/{reseen}")
        kinds = collections.Counter(e['key'].split(' | ')[0] for e in mem.f0) if kind == 'wa' else {}
        if kinds:
            print('   kinds', dict(kinds))
        tot.update(pairs=log['n_pairs'], multi=n_multi, eligible=log['n_eligible'], steps=steps, nonempty=nonempty,
                   hit=hit, reseen=reseen, same=reseen_same, made=made, deleted=deleted)
    print(f"TOTAL pairs={tot['pairs']} multi_task={tot['multi']} eligible={tot['eligible']} made={tot['made']} "
          f"deleted={tot['deleted']} steps_f0={tot['nonempty'] / max(1, tot['steps']):.1%} "
          f"steps_hit={tot['hit'] / max(1, tot['steps']):.1%} reseen_same={tot['same']}/{tot['reseen']}")


if __name__ == '__main__':
    main()
