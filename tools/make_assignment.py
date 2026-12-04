"""Split the 129 tasks of one arm over container sets on several servers (longest task first, per site).

A slot is one container set on one server ("<server>-<set>") and runs one stream per site it hosts.
Memory is per task, so each task (its 5 consecutive trials) goes to exactly one slot; within a slot the
tasks run in task_id order as usual. Each task goes to the slot of its site that would finish it first,
with that server's speed factor applied to the estimate (assign/task_minutes.json).

  python3 tools/make_assignment.py                    # writes assign/k5_proposed.json, prints the plan
  python3 tools/make_assignment.py --check            # only verifies an existing file against the plan
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ALL = ('shopping', 'shopping_admin', 'gitlab', 'reddit')
# Layout of 2026-12-04 (docker ps / images on each host):
#   s5090: sets a b c, all four sites up.           One TP-2 vLLM server for 12 streams -> assumed 1.2x slower.
#   a3090: sets a b, shopping_admin up, the other three images present (created by the restore step).
#   b3090: sets a b, gitlab up; disk 95% full, so no new containers there.
LAYOUT = {
    's5090': dict(sets='abc', sites=ALL, speed=1.2),
    'a3090': dict(sets='ab', sites=ALL, speed=1.0),
    'b3090': dict(sets='ab', sites=('gitlab',), speed=1.0),
}


def plan(minutes):
    slots = {f'{srv}-{s}': dict(server=srv, speed=c['speed'], sites=c['sites']) for srv, c in LAYOUT.items() for s in c['sets']}
    out = {name: {} for name in slots}
    load = {name: {} for name in slots}
    for site in ALL:
        cand = [n for n, c in slots.items() if site in c['sites']]
        fin = {n: 0.0 for n in cand}
        for tid, m in sorted(minutes[site].items(), key=lambda x: (-x[1], int(x[0]))):
            n = min(cand, key=lambda n: (fin[n] + m * slots[n]['speed'], n))
            fin[n] += m * slots[n]['speed']
            out[n].setdefault(site, []).append(int(tid))
        for n in cand:
            if site in out[n]:
                out[n][site].sort()
                load[n][site] = round(fin[n])
    return out, load


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=REPO / 'assign/k5_proposed.json')
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    minutes = json.loads((REPO / 'assign/task_minutes.json').read_text())['minutes']
    slots, load = plan(minutes)
    n = {s: sum(len(v.get(s, [])) for v in slots.values()) for s in ALL}
    assert n == dict(shopping=45, shopping_admin=35, gitlab=30, reddit=19), n
    doc = dict(arm='skill_nostate_K5_seed',
               run_args='--no_state_retrieval --k 5 --seed_llm',
               layout={k: dict(v, sites=list(v['sites'])) for k, v in LAYOUT.items()},
               estimated_minutes=load, slots=slots)
    if a.check:
        assert json.loads(a.out.read_text())['slots'] == slots, 'assignment file differs from the plan'
        print('assignment OK')
        return
    a.out.write_text(json.dumps(doc, indent=1) + '\n')
    for name, sites in slots.items():
        print(f"{name:9s} " + '  '.join(f"{s}:{len(ids)} tasks ~{load[name][s] / 60:.1f}h" for s, ids in sites.items()))
    print(f"estimated finish (slowest stream): {max(m for v in load.values() for m in v.values()) / 60:.1f} h -> {a.out}")


if __name__ == '__main__':
    main()
