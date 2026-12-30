"""Offline gate (coord/BOARD.md section 5): before new episodes are played, do the rule-made blocks of f_build.py move the
choice the right way on steps that were already played?

  gate.py run  <stream results dir> <task id> <episode> [<episode> ...] --out DIR [--kinds rec,recend,recfront,recall]
               [--every N] [--port 8000] [--jobs 4] [--from N] [--sysx KEY]
        replays each named episode of the stream with the memory of its earlier episodes (pilot/jr_rel.py, JR_GATE): the
        saved candidates are scored again without memory and with every block kind, per self-teacher and as one block,
        and every candidate is tried on a copy of the game state.  One jsonl per episode in DIR.
  gate.py show DIR [DIR ...] --runs ROOT [--boot N] [--game G] [--partial] [--endmark H]
        the tables: what each way of choosing would have taken at the scored steps.  ROOT holds <tag>/<game>/results of
        the streams (the replayed ones and any other stream of the same games): their saved steps give the map of the
        game (place, action -> place) and the places where points were gained, for the label "toward".

        --kinds takes a form after a kind: <kind>+a (the block, and the records also under the candidates), <kind>+o (under
        the candidates only), <kind>+m (12/27: the attempts' own blocks one after another, the one block of JR_STCAT; its
        log ratios are the row's [<kind>+m]['one'], with attempts_in / attempts_had = how many attempts fit the budget).
        <kind>+p<M> (12/30, specification_order_average.md): the same blocks one after another in M drawn orders of the
        attempts (f_build.draw_orders), one call per order: [<kind>+p<M>]['r'][m] and ['orders'][m] = the attempts read, in
        the order written.  pilot/order_read.py prints the tables of these rows.

<stream results dir> = .../jericho/<tag>/<game>/results of a no-score stream (the flags of NC19 are used for the replay).
The label of a candidate (what the environment did with it) is read from the engine and from the saved score; it is used
by `show` only and reaches no prompt.
--endmark H: one more table, for the block kinds that write the end of an attempt.  A candidate is "before an end" when
an earlier attempt of the stream that the environment ended did it at this place within its last H steps (H = 8).
"""
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
NC19 = ('JR_RAW=1 JR_DESC=1 JR_PLACE=1 JR_DELTA=1 JR_PVERB=1 JR_NOMOVE=1 JR_INF=1 JR_DROP=1 JR_POOL_MAX=250 JR_ENV_SEED=default '
        'JR_VISIT=1 JR_ROUTE_MAX=8 JR_NOEFFC=1 JR_ALIAS=1 JR_SYSX=A JR_NOSCORE=1')
KINDS = 'rec,recend,recfront,recall'
SHOWN = KINDS + ',recall8,recallA,recallE,recallE8'


def opt(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def run(argv):
    src, tid, out = Path(argv[0]).resolve(), int(argv[1]), Path(opt(argv, '--out')).resolve()
    eps = [int(x) for x in argv[2:next((i for i, a in enumerate(argv) if a.startswith('--')), len(argv))]]
    kinds, every, port, jobs = opt(argv, '--kinds', KINDS), opt(argv, '--every', '1'), opt(argv, '--port', '8000'), int(opt(argv, '--jobs', '4'))
    game, tag = src.parent.name, src.parent.parent.name
    out.mkdir(parents=True, exist_ok=True)
    py = os.environ.get('PY', sys.executable)
    procs = []
    for ep in eps:
        dest = out / f'{tag}_{game}_ep{ep:02d}.jsonl'
        if (out / f'{dest.name}.done').exists():
            print(f'{dest.name}: done already', flush=True)
            continue
        dest.unlink(missing_ok=True)
        work = out / 'work' / f'{tag}_{game}_ep{ep:02d}'       # the stream as it stood before episode ep
        res = work / 'jericho' / tag / game / 'results'
        if work.exists():
            subprocess.run(['rm', '-rf', str(work)], check=True)
        res.mkdir(parents=True)
        for k in range(1, ep):
            f = src / f'task_{tid:04d}_run_{k:02d}.json'
            assert f.exists(), f
            (res / f.name).symlink_to(f)
        saved = src / f'task_{tid:04d}_run_{ep:02d}.json'
        assert saved.exists(), saved
        env = dict(os.environ, **dict(x.split('=', 1) for x in NC19.split()), JR_F='rec', JR_GATE=str(saved), JR_GATE_OUT=str(dest),
                   JR_GATE_F=kinds, JR_GATE_EVERY=every, JR_GATE_FROM=opt(argv, '--from', '0'), JR_VALID_CACHE=str(out / 'valid'), PYTHONUNBUFFERED='1')
        if opt(argv, '--sysx'):     # another system-prompt sentence than NC19's (jr_rel.py JR_SYSX)
            env['JR_SYSX'] = opt(argv, '--sysx')
        cmd = [py, '-u', str(HERE / 'jr_rel.py'), str(work), port, str(tid), 'relp2', '--trials', str(ep), '--tag', tag]
        log = open(out / f'{dest.stem}.log', 'w')
        procs.append((dest, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE.parents[2]))))
        print(f'{dest.name}: started (pid {procs[-1][1].pid})', flush=True)
        while sum(p.poll() is None for _, p in procs) >= jobs:
            time.sleep(5)
    bad = 0
    for dest, p in procs:
        rc = p.wait()
        n = sum(1 for _ in open(dest)) if dest.exists() else 0
        ok = rc == 0 and n > 0
        if ok:
            (out / f'{dest.name}.done').write_text('')
        bad += not ok
        print(f"{dest.name}: exit {rc}, {n} steps {'' if ok else '  <-- FAILED, see ' + dest.stem + '.log'}", flush=True)
    return 1 if bad else 0


# ----------------------------------------------------------------------------------------------------------------------
def aggregate(rule, rs, n, lam=0.5, eps=0.0):
    """rs = the r_j lists (already 0 where silent) of the self-teachers that speak, oldest first."""
    if rule == 'sum':
        return [sum(r[a] for r in rs) for a in range(n)]
    if rule == 'ema':
        R = [0.0] * n
        for r in rs:
            R = [(1 - lam) * x + lam * y for x, y in zip(R, r)]
        return R
    out = []
    for a in range(n):      # mean over the self-teachers that speak about the candidate
        v = [r[a] for r in rs if abs(r[a]) > eps]
        out.append(sum(v) / len(v) if v else 0.0)
    return out


WAYS = (('mean b1.5', 'mean', 1.5), ('mean b3', 'mean', 3.0), ('sum b0.25', 'sum', 0.25), ('sum b0.5', 'sum', 0.5), ('sum b1', 'sum', 1.0), ('ema b1.5', 'ema', 1.5))


norm = lambda t: ' '.join((t or '').lower().split())  # noqa: E731


def game_map(root, game):
    """From every saved stream of the game under root: edges {(place, action): place} and gains {(place, action)} (a step
    that raised the score).  Only streams whose place keys carry the description tag (JR_DESC) are read."""
    import re
    nxt, gains, n = defaultdict(lambda: defaultdict(int)), set(), 0
    for f in sorted(Path(root).glob(f'*/{game}/results/task_*_run_*.json')):
        d = json.loads(f.read_text())
        st = d['steps']
        if not st or not re.search(r' #[0-9a-f]{3}$', st[0]['state_key']):
            continue
        n += 1
        for a, b in zip(st, st[1:]):
            if b['state_key'] != a['state_key']:
                nxt[(a['state_key'], norm(a['action']))][b['state_key']] += 1
        gains |= {(x['state_key'], norm(x['action'])) for x in st if (x.get('reward') or 0) > 0}
    return {k: max(v, key=v.get) for k, v in nxt.items()}, gains, n


def distances(edges, targets):
    """{place: number of known moves to the nearest target place} (breadth first, backwards)."""
    back = defaultdict(set)
    for (p, _), q in edges.items():
        back[q].add(p)
    dist, todo = {t: 0 for t in targets}, list(targets)
    while todo:
        new = []
        for q in todo:
            for p in back[q]:
                if p not in dist:
                    dist[p] = dist[q] + 1
                    new.append(p)
        todo = new
    return dist


def kind_of(lab, row, i):
    """One word for what the environment did with candidate i (the engine's answer; the score is the saved game's)."""
    if lab['done']:
        return 'end'
    if lab['reward'] > 0:
        return 'gain'
    if lab['reward'] < 0:
        return 'loss'
    if lab['refused'] or not (lab['changed'] or lab['moved']):
        return 'nothing'        # refused, or accepted without any change of the screen
    return 'move' if lab['moved'] else 'change'


def show(argv):
    dirs = argv[:next((i for i, a in enumerate(argv) if a.startswith('--')), len(argv))]
    boot = int(opt(argv, '--boot', '2000'))
    rows = []
    for d in dirs:
        for f in sorted(Path(d).glob('*.jsonl')):
            if not Path(f'{f}.done').exists() and '--partial' not in argv:
                continue
            for line in open(f):
                r = json.loads(line)
                if 'log_p' in r:
                    r['file'] = f.stem
                    rows.append(r)
    if not rows:
        print('no scored steps')
        return 1
    kinds = [k for k in SHOWN.split(',') if k in rows[0]]
    only = opt(argv, '--game')
    if only:
        rows = [r for r in rows if f'_{only}_ep' in r['file']]
    # "toward": the candidate is a known move (or a change of the place's own state) that brings the agent nearer to a
    # place where some stream gained points that this attempt has not gained yet
    runs, maps, saved_ep = opt(argv, '--runs'), {}, {}
    for r in rows if runs else []:
        tag, game, ep = r['file'].rsplit('_', 2)[0], r['file'].rsplit('_', 2)[1], int(r['file'][-2:])
        if game not in maps:
            maps[game] = game_map(runs, game)
            print(f'{game}: map from {maps[game][2]} saved episodes: {len(maps[game][0])} known moves, {len(maps[game][1])} (place, action) that gained points')
        if r['file'] not in saved_ep:
            saved_ep[r['file']] = json.loads(next(Path(runs).glob(f'{tag}/{game}/results/task_*_run_{ep:02d}.json')).read_text())['steps']
        edges, gains, _ = maps[game]
        got = {(x['state_key'], norm(x['action'])) for x in saved_ep[r['file']][:r['step']] if (x.get('reward') or 0) > 0}
        dist = distances(edges, {p for p, a in gains - got})
        here = dist.get(r['place'])
        r['toward'] = []
        for c, lab in zip(r['candidates'], r['label']):
            to = edges.get((r['place'], norm(c)))
            r['toward'].append(bool(lab['reward'] > 0 or (not lab['done'] and here is not None and to is not None and to in dist and dist[to] < here)))
        r['dist'] = here
    drift = [abs(a - b) for r in rows for a, b in zip(r['log_p'], r['saved_log_p'])]
    print(f"{len(rows)} scored steps of {len({r['file'] for r in rows})} episodes | log p now vs saved: median |diff| {sorted(drift)[len(drift) // 2]:.3f}, "
          f"max {max(drift):.2f} | scoring calls {sum(r['n_calls'] for r in rows)}")
    choosers = {'saved choice': lambda r: r['chosen'], 'pi_1': lambda r: max(range(len(r['log_p'])), key=lambda i: r['log_p'][i])}
    for k in kinds:
        for name, rule, beta in WAYS:
            def pick(r, k=k, rule=rule, beta=beta):
                o, n = r[k], len(r['log_p'])
                rs = [[x if sp else 0.0 for x, sp in zip(o['r'][j], o['speak'][j])] for j in sorted(o['r'], key=int)]
                R = aggregate(rule, rs, n)
                return max(range(n), key=lambda i: r['log_p'][i] + beta * R[i])
            choosers[f'{k} {name}'] = pick

        def one(r, k=k):
            o, n = r[k], len(r['log_p'])
            return max(range(n), key=lambda i: r['log_p'][i] + (o['one'][i] if 'one' in o else 0.0))
        choosers[f'{k} one block'] = one
    cls = ('gain', 'change', 'move', 'nothing', 'end', 'loss')
    has = lambda r, c: any(kind_of(l, r, i) == c for i, l in enumerate(r['label']))  # noqa: E731
    print(f"steps where a candidate gains points: {sum(has(r, 'gain') for r in rows)} | where one ends the game: {sum(has(r, 'end') for r in rows)}")
    tw = [r for r in rows if any(r.get('toward') or ())]
    print(f"steps where a candidate leads toward points not gained yet: {len(tw)} of {len(rows)}")
    print(f"\n{'way of choosing':26s} " + ' '.join(f'{c:>8s}' for c in cls) + '   gain|offered   toward|offered   repeat-here   = pi_1')
    base = [choosers['pi_1'](r) for r in rows]
    rng = random.Random(0)
    by_ep = defaultdict(list)
    for i, r in enumerate(rows):
        by_ep[r['file']].append(i)
    for name, f in choosers.items():
        ch = [f(r) for r in rows]
        k_ = [kind_of(r['label'][c], r, c) for r, c in zip(rows, ch)]
        share = {c: sum(x == c for x in k_) / len(rows) for c in cls}
        g = [(x == 'gain') for r, x in zip(rows, k_) if has(r, 'gain')]
        rep = sum(' '.join(r['candidates'][c].lower().split()) in r['done'] for r, c in zip(rows, ch)) / len(rows)
        same = sum(a == b for a, b in zip(ch, base)) / len(rows)
        # bootstrap over episodes: the share of 'nothing' and of 'gain | offered' against pi_1
        tow = lambda i, c: bool(rows[i].get('toward') and rows[i]['toward'][c])  # noqa: E731
        t_ = [tow(i, c) for i, c in enumerate(ch) if any(rows[i].get('toward') or ())]
        d_n, d_t = [], []
        eps_ = list(by_ep)
        for _ in range(boot if name != 'pi_1' else 0):
            idx = [i for e in (rng.choice(eps_) for _ in eps_) for i in by_ep[e]]
            d_n.append(sum((k_[i] == 'nothing') - (kind_of(rows[i]['label'][base[i]], rows[i], base[i]) == 'nothing') for i in idx) / len(idx))
            ti = [i for i in idx if any(rows[i].get('toward') or ())]
            if ti:
                d_t.append(sum(tow(i, ch[i]) - tow(i, base[i]) for i in ti) / len(ti))
        ci = lambda v: f"[{sorted(v)[int(.025 * len(v))]:+.2f},{sorted(v)[int(.975 * len(v))]:+.2f}]" if v else ''  # noqa: E731
        print(f"{name:26s} " + ' '.join(f'{share[c]:8.1%}' for c in cls) + f"   {sum(g) / max(len(g), 1):6.1%} ({len(g):3d})   {sum(t_) / max(len(t_), 1):6.1%} ({len(t_):3d})   {rep:8.1%}   {same:6.1%}"
              + (f"   vs pi_1: nothing {ci(d_n)} toward {ci(d_t)}" if d_n else ''))
    # the proposed use of f (one self-teacher per attempt, aggregated) against the self-teacher baseline (one block of all
    # attempts) on the same steps: difference of the shares, bootstrap over episodes
    picks = {name: [f(r) for r in rows] for name, f in choosers.items()}
    kd = {name: [kind_of(r['label'][c], r, c) for r, c in zip(rows, ch)] for name, ch in picks.items()}
    gi = [i for i, r in enumerate(rows) if has(r, 'gain')]
    ti = [i for i, r in enumerate(rows) if any(r.get('toward') or ())]
    print('\nper-attempt self-teachers minus one block (same f, same steps): difference of shares [95% interval, bootstrap over episodes]')
    print(f"{'':34s} {'gain | offered':>24s} {'toward | offered':>24s} {'nothing':>24s}")
    for k in kinds:
        for way in ('sum b1', 'sum b0.5', 'mean b1.5', 'mean b3', 'ema b1.5'):
            a, b = f'{k} {way}', f'{k} one block'
            dg = {i: (kd[a][i] == 'gain') - (kd[b][i] == 'gain') for i in gi}
            dt = {i: bool(rows[i]['toward'][picks[a][i]]) - bool(rows[i]['toward'][picks[b][i]]) for i in ti}
            dn = {i: (kd[a][i] == 'nothing') - (kd[b][i] == 'nothing') for i in range(len(rows))}
            cells = []
            for d in (dg, dt, dn):
                bs = []
                for _ in range(boot):
                    idx = [i for e in (rng.choice(eps_) for _ in eps_) for i in by_ep[e] if i in d]
                    if idx:
                        bs.append(sum(d[i] for i in idx) / len(idx))
                bs.sort()
                cells.append(f"{sum(d.values()) / max(len(d), 1):+7.1%} [{bs[int(.025 * len(bs))]:+.2f},{bs[int(.975 * len(bs))]:+.2f}]")
            print(f'{a + " - one block":34s} ' + ' '.join(f'{c:>24s}' for c in cells))
    # how far apart a way of aggregating puts the candidates the environment answers well and badly, inside one step:
    # P(R of a good candidate > R of a bad one), ties 1/2, over the pairs of a step, averaged over steps (0.5 = no separation)
    good_of = {'gain / toward vs nothing / end': (lambda r, i, k: k == 'gain' or bool(r.get('toward') and r['toward'][i]), lambda r, i, k: k in ('nothing', 'end')),
               'not end vs end': (lambda r, i, k: k != 'end', lambda r, i, k: k == 'end'),
               'change / move / gain vs nothing': (lambda r, i, k: k in ('gain', 'change', 'move'), lambda r, i, k: k == 'nothing'),
               'not done here yet vs done here': (lambda r, i, k: norm(r['candidates'][i]) not in r['done'], lambda r, i, k: norm(r['candidates'][i]) in r['done'])}
    signals = {'log p': lambda r: r['log_p']}
    for k in kinds:
        for name, rule in (('mean', 'mean'), ('sum', 'sum'), ('ema', 'ema')):
            def R_of(r, k=k, rule=rule):
                o = r[k]
                return aggregate(rule, [[x if sp else 0.0 for x, sp in zip(o['r'][j], o['speak'][j])] for j in sorted(o['r'], key=int)], len(r['log_p']))
            signals[f'{k} {name} R'] = R_of
        signals[f'{k} one block r'] = lambda r, k=k: r[k].get('one') or [0.0] * len(r['log_p'])
    print('\nseparation inside a step, P(signal of the first kind > signal of the second), 0.5 = none; (steps that have both kinds)')
    print(f"{'signal':22s} " + '   '.join(f'{g:>32s}' for g in good_of))
    for name, f in signals.items():
        cells = []
        for g, (is_good, is_bad) in good_of.items():
            per = []
            for r in rows:
                v = f(r)
                ks = [kind_of(l, r, i) for i, l in enumerate(r['label'])]
                a = [v[i] for i, k in enumerate(ks) if is_good(r, i, k)]
                b = [v[i] for i, k in enumerate(ks) if is_bad(r, i, k)]
                if a and b:
                    per.append(sum((x > y) + .5 * (x == y) for x in a for y in b) / (len(a) * len(b)))
            cells.append(f"{sum(per) / max(len(per), 1):24.3f} ({len(per):4d})")
        print(f'{name:22s} ' + '   '.join(cells))
    # how much each block kind says: self-teachers that speak per step, block size
    print('\nper scored step: self-teachers that speak / earlier attempts, characters per block, candidates named by a block')
    for k in kinds:
        sp = [len(r[k]['r']) for r in rows]; at = [r['n_attempts'] for r in rows]
        ch = [c for r in rows for c in r[k]['chars'].values()]
        nm = [sum(x) / len(x) for r in rows for x in r[k]['speak'].values()]
        one = [r[k].get('one_chars', 0) for r in rows]
        print(f"{k:10s} speak {sum(sp) / len(sp):5.1f} / {sum(at) / len(at):5.1f}   chars {sum(ch) / max(len(ch), 1):6.0f}   named share {sum(nm) / max(len(nm), 1):5.1%}   one block chars {sum(one) / len(one):6.0f}")
    H = int(opt(argv, '--endmark', '0'))
    if H and runs:
        before = {}      # file -> {(place, action)} done within the last H steps of an earlier attempt the environment ended
        for r in rows:
            if r['file'] not in before:
                tag, game, ep = r['file'].rsplit('_', 2)[0], r['file'].rsplit('_', 2)[1], int(r['file'][-2:])
                b = set()
                for f in Path(runs).glob(f'{tag}/{game}/results/task_*_run_*.json'):
                    if int(f.stem[-2:]) < ep:
                        d = json.loads(f.read_text())
                        if d.get('ended') and len(d['steps']) < d.get('max_steps', 50):
                            b |= {(x['state_key'], norm(x['action'])) for x in d['steps'][-H - 1:]}
                before[r['file']] = b
            r['before_end'] = [(r['place'], norm(c)) in before[r['file']] for c in r['candidates']]
        sub = [r for r in rows if any(r['before_end']) and not all(r['before_end'])]
        print(f"\ncandidates done within the last {H} steps of an earlier attempt the environment ended: {sum(sum(r['before_end']) for r in sub)} "
              f"at {len(sub)} steps (of {len({r['file'] for r in sub})} episodes) that also have another candidate")
        print(f"{'way of choosing':26s}  picks one   mean (signal of those - signal of the others)   P(signal of one < signal of another)")
        sig = dict(signals)
        for name, f in choosers.items():
            if name == 'saved choice':
                continue
            key = 'log p' if name == 'pi_1' else next((k for k in sig if name.startswith(k.rsplit(' ', 1)[0]) and (' one block' in name) == (' one block' in k)
                                                       and (' one block' in name or name.split()[1] == k.split()[1])), None)
            pk = sum(r['before_end'][f(r)] for r in sub) / max(len(sub), 1)
            cell = ''
            if key:
                d_, pr = [], []
                for r in sub:
                    v = sig[key](r)
                    a = [v[i] for i, m in enumerate(r['before_end']) if m]
                    b = [v[i] for i, m in enumerate(r['before_end']) if not m]
                    d_.append(sum(a) / len(a) - sum(b) / len(b))
                    pr.append(sum((x < y) + .5 * (x == y) for x in a for y in b) / (len(a) * len(b)))
                cell = f"{sum(d_) / len(d_):+8.2f}   {sum(pr) / len(pr):6.3f}   ({key})"
            print(f'{name:26s}  {pk:8.1%}   {cell}')
    return 0


if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[1] not in ('run', 'show'):
        sys.exit(__doc__)
    sys.exit(run(sys.argv[2:]) if sys.argv[1] == 'run' else show(sys.argv[2:]))
