"""Where the score of an episode goes, by scoring EVENT, read from saved streams (Jericho, a set of tools/ns.sh).

  python ev_read.py <runs/ns_<set>/<server>> [...] [--from 2] [--to 10] [--known <more runs dirs>]

An event is (place, points): the first time in an episode that the game's score rises by that much at that place.
`xyzzy` (Library: +1 once an episode, at any place) is left out everywhere.  For every stream and every episode in
[--from, --to], each event the stream obtained in an EARLIER episode (a known event) is one of

  again        obtained in this episode too
  offered      missed; an action known to obtain it was among the candidates at its place, and was not executed
  not offered  missed; the place was visited, no such action was among the candidates
  not visited  missed; the place was not visited

and an event obtained for the first time is `new`.  Points are per episode (mean over the episodes read).
"Known to obtain it" = that (place, action) raised the score in some saved episode under the directories given (and
under --known): an action that would have scored and never did in any log is not seen, so `offered` is a lower bound.
`lost` = points the game took away (Zork1: -10 at a death): final score = again + new + xyzzy - lost.
"""
import argparse
import collections
import glob
import json
import os
import re


def norm(a):
    return re.sub(r'\s+', ' ', str(a).strip().lower())


def load(root):
    out = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(root, 'jericho', '*', '*', 'results', 'task_*_run_*.json')):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if 'steps' in d:
            tag, game = f.split(os.sep + 'jericho' + os.sep)[1].split(os.sep)[:2]
            out[(root, tag, game)][d['repeat']] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('roots', nargs='+')
    ap.add_argument('--from', dest='lo', type=int, default=2)
    ap.add_argument('--to', dest='hi', type=int, default=10)
    ap.add_argument('--known', nargs='*', default=[])
    a = ap.parse_args()
    runs = {}
    for r in a.roots:
        runs.update(load(r.rstrip('/')))
    extra = {}
    for r in a.known:
        extra.update(load(r.rstrip('/')))
    G = collections.defaultdict(dict)       # game -> (place, action) -> points
    for (_, _, game), eps in list(runs.items()) + list(extra.items()):
        for d in eps.values():
            for s in d['steps']:
                if (s.get('reward') or 0) > 0 and norm(s['action']) != 'xyzzy':
                    G[game][(s['state_key'], norm(s['action']))] = s['reward']
    print(f'episodes {a.lo}-{a.hi}; points per episode; scoring (place, action) pairs known: ' + ', '.join(f'{g} {len(v)}' for g, v in sorted(G.items())))
    print('| stream | game | eps | score | known events | again | offered, not executed | visited, not offered | not visited | new | xyzzy | lost |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for (root, tag, game), eps in sorted(runs.items()):
        known, c, pts, n_ep, score, lost, egg = {}, collections.Counter(), collections.Counter(), 0, 0.0, 0.0, 0.0
        for e in sorted(eps):
            steps, got = eps[e]['steps'], {}
            for s in steps:
                if (s.get('reward') or 0) > 0 and norm(s['action']) != 'xyzzy':
                    got.setdefault((s['state_key'], s['reward']), s['reward'])
            if a.lo <= e <= a.hi:
                n_ep += 1
                score += eps[e].get('score') or 0
                lost -= sum(s['reward'] for s in steps if (s.get('reward') or 0) < 0)
                egg += sum(s['reward'] for s in steps if (s.get('reward') or 0) > 0 and norm(s['action']) == 'xyzzy')
                places = {s['state_key'] for s in steps}
                offered = {(s['state_key'], G[game][(s['state_key'], norm(x))]) for s in steps for x in s.get('candidates') or ()
                           if (s['state_key'], norm(x)) in G[game]}
                for evt, p in known.items():
                    k = 'again' if evt in got else 'offered' if evt in offered else 'place' if evt[0] in places else 'noplace'
                    c[k] += 1
                    pts[k] += p
                for evt, p in got.items():
                    if evt not in known:
                        c['new'] += 1
                        pts['new'] += p
            known.update(got)
        if not n_ep:
            continue
        kn = c['again'] + c['offered'] + c['place'] + c['noplace']
        cell = lambda k: f"{pts[k] / n_ep:.1f} ({100 * c[k] / max(kn, 1):.0f}%)"  # noqa: E731
        print(f"| {tag} | {game} | {n_ep} | {score / n_ep:.1f} | {kn / n_ep:.1f} | {cell('again')} | {cell('offered')} | {cell('place')} | {cell('noplace')} | "
              f"{pts['new'] / n_ep:.1f} ({c['new'] / n_ep:.2f}) | {egg / n_ep:.1f} | {lost / n_ep:.1f} |")


if __name__ == '__main__':
    main()
