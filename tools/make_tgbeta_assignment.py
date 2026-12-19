"""Server split of the beta = 1.5 follow-up (tools/tgbeta.sh) -> assign/tgbeta.json.

  python3 tools/make_tgbeta_assignment.py           # write
  python3 tools/make_tgbeta_assignment.py --check   # exit 1 if assign/tgbeta.json differs

EMA nomask with beta = 1.5 on ScienceWorld only (271 tasks x 5 trials), two settings, one per server, so each
setting runs all its tasks on one machine:
  a3090  ema_b1.5_l0.5_nomask  (lambda = 0.5)   12 streams, :8000 / :8002 (as assign/tg.json)
  r4090  ema_b1.5_l1_nomask    (lambda = 1.0)   10 streams, :8000         (as assign/tg.json)
Everything else as GUIDE_TG.md (K=5 label scoring, no state retrieval, --seed_llm, 50 steps). Tasks are dealt to the
streams round-robin over the 30 types (rank within type, then type number), so every stream gets a mix of types.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'assign/tgbeta.json'
PLAN = REPO / 'experiments/textgame_skill_sd/data/sciworld_test271.json'
LAYOUT = {
    'a3090': dict(arm='ema_b1.5_l0.5_nomask', ports=[8000, 8002], streams=12),
    'r4090': dict(arm='ema_b1.5_l1_nomask', ports=[8000], streams=10),
}


def build():
    sci = json.loads(PLAN.read_text())['tasks']
    rank = {t['index']: sum(1 for u in sci if u['task_num'] == t['task_num'] and u['index'] < t['index']) for t in sci}
    order = [t['index'] for t in sorted(sci, key=lambda t: (rank[t['index']], t['task_num']))]
    out = dict(basis=__doc__.split('\n\n')[1].replace('\n', ' '), servers={})
    for srv, lay in LAYOUT.items():
        streams = [dict(port=lay['ports'][i % len(lay['ports'])], tasks=[]) for i in range(lay['streams'])]
        for j, t in enumerate(order):
            streams[j % lay['streams']]['tasks'].append(t)
        out['servers'][srv] = dict(arm=lay['arm'], sciworld=dict(streams=streams, n_tasks=len(order)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    text = json.dumps(build(), indent=1) + '\n'
    if a.check:
        sys.exit(0 if OUT.exists() and OUT.read_text() == text else 1)
    OUT.write_text(text)
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
