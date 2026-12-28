"""Read a set of streams by where their candidates and their points came from (set ct: how the candidates are built).

    python ct_read.py <runs/ns_<set>/<server>> [more such directories ...] [--from 2] [--to 10]

One row per stream (<arm>_s<seed> <game>), over the saved episodes --from .. --to (the first episode has no memory):
  eps           saved episodes in the range;  mean = mean score of those episodes;  scores = score of every saved episode
  cand          candidates per step;  added = candidates per step that are not pi_1's proposals (step field n_proposed)
  exec added    share of steps whose executed action was an added candidate
  moved choice  share of steps whose executed action is not pi_1's own first choice (base_choice)
  changed       share of executed actions after which the game state changed: pi_1's candidates / added candidates
  untried exec  share of steps whose (place, action) was never executed in an earlier episode of the stream
  pts added     points earned by executed added candidates / all points
  new events    scoring (place, action) pairs earned that no earlier episode of the stream had earned / points of them
  R>0           share of candidates with R > 0 and their mean R, for three groups of candidates:
                untried+reaching  never executed at that place in an earlier episode, and a scoring pair of the game
                                  (any stream given on the command line) not yet earned in this episode
                untried+other     never executed there, not such a pair
                tried             executed there in an earlier episode
Nothing here is shown to a model: it is a reading of saved result files.
"""
import collections
import glob
import json
import os
import re
import sys


def norm(a):
    return re.sub(r'\s+', ' ', str(a).strip().lower())


def main():
    args, lo, hi = [], 2, 10 ** 9
    it = iter(sys.argv[1:])
    for a in it:
        if a == '--from':
            lo = int(next(it))
        elif a == '--to':
            hi = int(next(it))
        else:
            args.append(a)
    streams = {}
    for root in args:
        for d in sorted(glob.glob(os.path.join(root, 'jericho', '*', '*', 'results'))):
            tag, game = d.split(os.sep)[-3], d.split(os.sep)[-2]
            eps = {}
            for f in sorted(glob.glob(os.path.join(d, 'task_*_run_*.json'))):
                try:
                    e = json.load(open(f))
                except Exception:       # a file being written
                    continue
                eps[int(f.rsplit('_', 1)[1].split('.')[0])] = e
            if eps:
                streams[(os.path.basename(os.path.dirname(root.rstrip('/'))) + '/' + os.path.basename(root.rstrip('/')), tag, game)] = eps
    scoring = collections.defaultdict(set)      # game -> every (place, action) that gave points in any episode given
    for (_, _, game), eps in streams.items():
        for e in eps.values():
            for s in e['steps']:
                if (s.get('reward') or 0) > 0:
                    scoring[game].add((s.get('state_key'), norm(s['action'])))
    pct = lambda a, b: f'{100 * a / b:.0f}%' if b else '-'      # noqa: E731
    head = ['set/server', 'stream', 'game', 'eps', 'mean', 'cand', 'added', 'exec added', 'moved choice', 'changed pi_1 / added',
            'untried exec', 'pts added / all', 'new events (pts)', 'R>0 untried+reaching', 'R>0 untried+other', 'R>0 tried', 'scores']
    print('| ' + ' | '.join(head) + ' |')
    print('|' + '---|' * len(head))
    for (where, tag, game), eps in sorted(streams.items(), key=lambda kv: (kv[0][2], kv[0][1])):
        c = collections.Counter()
        done, earned_before = set(), set()
        groups = collections.defaultdict(list)
        scores = []
        for k in sorted(eps):
            e, got = eps[k], set()
            if lo <= k <= hi:
                scores.append(e.get('raw_score', 0))
            for s in e['steps']:
                cands = [norm(x) for x in s.get('candidates') or []]
                pair = (s.get('state_key'), norm(s['action']))
                rew = s.get('reward') or 0
                if lo <= k <= hi:
                    n_p = s.get('n_proposed') if s.get('n_proposed') is not None else len(cands)
                    ch = s.get('chosen')
                    added = ch is not None and ch >= n_p
                    c['steps'] += 1
                    c['cand'] += len(cands)
                    c['added'] += max(len(cands) - n_p, 0)
                    c['exec_added'] += added
                    c['moved'] += ch is not None and s.get('base_choice') is not None and ch != s.get('base_choice')
                    c['n_added_exec' if added else 'n_pi_exec'] += 1
                    c['chg_added' if added else 'chg_pi'] += bool(s.get('world_change'))
                    c['untried_exec'] += pair not in done
                    c['pts'] += max(rew, 0)
                    c['pts_added'] += max(rew, 0) if added else 0
                    if rew > 0 and pair not in earned_before and pair not in got:
                        c['new_events'] += 1
                        c['new_pts'] += rew
                    R = s.get('R') or []
                    if s.get('r') and len(R) == len(cands):
                        for a, x in zip(cands, R):
                            p = (s.get('state_key'), a)
                            g = 'tried' if p in done else ('reach' if p in scoring[game] and p not in got else 'other')
                            groups[g].append(x)
                if rew > 0:
                    got.add(pair)
            for s in e['steps']:
                done.add((s.get('state_key'), norm(s['action'])))
            earned_before |= got
        n = c['steps']
        grp = lambda g: (f"{100 * sum(x > 1e-9 for x in groups[g]) / len(groups[g]):.0f}%, {sum(groups[g]) / len(groups[g]):+.2f} (n={len(groups[g])})"  # noqa: E731
                         if groups[g] else '-')
        row = [where, tag, game, str(len(scores)), f'{sum(scores) / len(scores):.1f}' if scores else '-',
               f"{c['cand'] / n:.2f}" if n else '-', f"{c['added'] / n:.2f}" if n else '-', pct(c['exec_added'], n), pct(c['moved'], n),
               f"{pct(c['chg_pi'], c['n_pi_exec'])} / {pct(c['chg_added'], c['n_added_exec'])}", pct(c['untried_exec'], n),
               f"{c['pts_added']} / {c['pts']}", f"{c['new_events']} ({c['new_pts']})", grp('reach'), grp('other'), grp('tried'),
               ' '.join(str(int(eps[k].get('raw_score', 0))) for k in sorted(eps))]
        print('| ' + ' | '.join(row) + ' |')


if __name__ == '__main__':
    main()
