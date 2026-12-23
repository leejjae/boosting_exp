"""Analysis of the environment-shown-reward runs on ALFWorld (GUIDE_ER.md, specification_env_reward.md 4.3, 5.1, 5.2).

  python3 tools/er_analyze.py status --server a3090      # trials done / expected per arm
  python3 tools/er_analyze.py stage1                      # one-step table from arm A (both servers), c, pass / stop
  python3 tools/er_analyze.py gate                        # stage1 + write assign/er_gate.json (needs all of arm A)
  python3 tools/er_analyze.py final                       # success and dynamics tables over the arms present

Trials are read from results/er_alf_*.tar.gz and from the local runs/er (same file in both: must be identical).
Success is read here only; nothing here goes back to the agent except c and the pass / stop decision (assign/er_gate.json).

Place rules, fixed before the runs (checked on the old self-teacher logs: 134 games, 65 failures in trials 2-5):
  target      object type in game_id. target place = a place whose contents were shown with a target object in it, or
              from which one was picked up; objects the agent itself moved earlier in that trial do not count.
  known       some target place is in the records of trials 1..k-1.
  confirmed   contents shown (now or in an earlier trial) and never with the target.
  unvisited   no successful `go to` it, now or in an earlier trial, and contents never shown.
Only `go to X` candidates have a place. A step counts until the target is first seen in the current trial. The 17 games
unknown after the shared trial 1 are the fixed subset (the specification says 23; its rule is not written down and could
not be reproduced, the per-step rates agree).
"""
import argparse
import json
import math
import random
import re
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ALF = REPO / 'experiments/alfworld_skill_sd'
sys.path[:0] = [str(ALF), str(REPO / 'experiments')]
from env_reward import new_policy  # noqa: E402
from evidence import NO_CHANGE, EvidenceTable, norm  # noqa: E402

GATE = REPO / 'assign/er_gate.json'
ASSIGN = REPO / 'assign/er.json'
A_TAG = 'records_label_st_K5_seed'
NAMES = {A_TAG: 'A self-teacher', 'records_label_env_b1_K5_seed': 'B beta=1', 'records_label_env_b2_K5_seed': 'C beta=2'}
BOOT = 10000

SEE = re.compile(r'(?:on|in) (?:the )?([a-z]+ \d+|it), you see (.*?)\.(?:\s|$)')
ITEM = re.compile(r'\b([a-z]+ \d+)\b')


def tag_name(tag):
    m = re.match(r'records_label_pen_c([\d.e-]+)_', tag)
    return f'D penalty c={m.group(1)}' if m else NAMES.get(tag, tag)


# ── loading ─────────────────────────────────────────────────────────────────
def load(tags=None):
    """{tag: {(game, trial): trial json}}"""
    raw = {}

    def add(parts, data, where):
        tag, name = parts[-4], parts[-1]
        if tags and tag not in tags:
            return
        m = re.match(r'task_(\d+)_run_(\d+)\.json$', name)
        key = (tag, int(m.group(1)), int(m.group(2)))
        assert raw.setdefault(key, data) == data, f'{key}: two different files ({where})'

    for pack in sorted((REPO / 'results').glob('er_alf_*.tar.gz')):
        with tarfile.open(pack) as tf:
            for m in tf:
                if '/results/' in m.name and m.name.endswith('.json'):
                    add(Path(m.name).parts, tf.extractfile(m).read(), pack.name)
    for f in (ALF / 'runs/er').glob('*/valid_unseen/*/*/results/task_*_run_*.json'):
        add(f.parts, f.read_bytes(), str(f))
    out = {}
    for (tag, t, k), data in sorted(raw.items()):
        out.setdefault(tag, {})[(t, k)] = json.loads(data)
    return out


def complete(T):
    return len(T) == 134 * 5


# ── places ──────────────────────────────────────────────────────────────────
def scan(steps, target):
    """(target places, places shown without the target, visited or shown places) of these steps of one trial."""
    loc, without, visited, moved = set(), set(), set(), set()
    for x in steps:
        place = re.match(r'at (.*), holding', x['state_key']).group(1)
        a, d = norm(x['action']), norm(x['delta'])
        if d == NO_CHANGE:
            continue
        m = re.match(r'go to (.+)', a)
        if m:
            visited.add(m.group(1))
        m = re.match(r'(?:move|put) (\w+ \d+) (?:to|in/on|in|on) (\w+ \d+)', a)
        if m:
            moved.add(m.group(1))
        m = SEE.search(d)
        if m:
            p = m.group(1)
            if p == 'it':
                q = re.search(r'the ([a-z]+ \d+) is open', d)
                p = q.group(1) if q else place
            items = [i for i in ITEM.findall(m.group(2)) if i.split()[0] == target]
            visited.add(p)
            if any(i not in moved for i in items):
                loc.add(p)
            elif not items:
                without.add(p)
        m = re.match(r'you pick up the (\w+ \d+) from the (\w+ \d+)', d)
        if m and m.group(1).split()[0] == target and m.group(1) not in moved:
            loc.add(m.group(2))
    return loc, without, visited


def knowledge(T):
    """{(game, k): (target places, shown without target, visited)} from trials 1..k-1, k = 1..6"""
    K = {}
    for t in sorted({t for t, _ in T}):
        target = T[(t, 1)]['game_id'].split('-')[1].lower()
        L, W, V = set(), set(), set()
        for k in range(1, 7):
            K[(t, k)] = (set(L), W - L, set(V))
            if (t, k) not in T:
                break
            a, b, c = scan(T[(t, k)]['steps'], target)
            L, W, V = L | a, W | b, V | c
    return K


# ── statistics ──────────────────────────────────────────────────────────────
def boot(per_game, stat, seed=0):
    """95% interval of stat(list of per-game values), resampling games."""
    rng, n = random.Random(seed), len(per_game)
    if not n:
        return float('nan'), float('nan')
    v = []
    for _ in range(BOOT):
        s = stat([per_game[rng.randrange(n)] for _ in range(n)])
        if s is not None:
            v.append(s)
    v.sort()
    return v[int(.025 * len(v))], v[min(len(v) - 1, int(.975 * len(v)))]


def ratio(rows):
    d = sum(r[-1] for r in rows)
    return None if not d else sum(r[0] for r in rows) / d


def rate(rows):
    r = ratio(rows)
    return float('nan') if r is None else 100 * r


am = lambda v: max(range(len(v)), key=lambda i: v[i])  # noqa: E731  (first maximum, as the agent)


# ── stage 1 ─────────────────────────────────────────────────────────────────
def penalty_c(steps):
    """c = mean over tried candidates of log pi(a|s,f°) - log pi(a|s), minus the mean over the untried ones, in steps
    that have both (specification 4.1). Also the mean of the per-step differences, for the report."""
    tried, new, per = [], [], []
    for x in steps:
        d = [q - p for q, p in zip(x['log_f0'], x['log_p'])]
        a = [v for v, t in zip(d, x['tried']) if t]
        b = [v for v, t in zip(d, x['tried']) if not t]
        if a and b:
            tried += a
            new += b
            per.append(sum(a) / len(a) - sum(b) / len(b))
    if not per:
        return float('nan'), float('nan'), 0
    return sum(tried) / len(tried) - sum(new) / len(new), sum(per) / len(per), len(per)


def stage1(T, verbose=True):
    K = knowledge(T)
    games = sorted({t for t, _ in T})
    steps = [x for (t, k), j in T.items() if k > 1 for x in j['steps']]
    c, c_per, nc = penalty_c(steps)
    pol = {'pi(a|s)': lambda x: x['log_p'], 'A self-teacher': lambda x: x['log_f'],
           'B beta=1': lambda x: new_policy('env_reward', x['log_p'], x['log_f'], x['log_f0'], x['tried'], 1.0),
           'C beta=2': lambda x: new_policy('env_reward', x['log_p'], x['log_f'], x['log_f0'], x['tried'], 2.0),
           'CAD beta=2': lambda x: [p + 2 * (q - p) for p, q in zip(x['log_p'], x['log_f'])]}
    for v in [round(c, 4)] + [i / 2 for i in range(13)]:
        pol[f'D c={v:g}'] = lambda x, v=v: new_policy('penalty', x['log_p'], x['log_f'], x['log_f0'], x['tried'], c=v)
    # per policy and metric: {game: [hits, steps]}
    M = {p: dict(new={}, dead={}, loc={}) for p in pol}
    low = {p: 0 for p in pol}
    n_rec_steps = 0
    for t in games:
        target = T[(t, 1)]['game_id'].split('-')[1].lower()
        for k in range(2, 6):
            if (t, k) not in T:
                continue
            L, W, V = K[(t, k)]
            st = T[(t, k)]['steps']
            for i, x in enumerate(st):
                pick = {p: am(f(x)) for p, f in pol.items()}
                n_rec_steps += 1
                for p, j in pick.items():
                    low[p] += x['log_p'][j] < math.log(.01) and x['log_f'][j] < math.log(.01)
                l, w, v = scan(st[:i], target)
                if l:
                    continue  # the target was already seen in this trial
                pl = [(re.match(r'go to (.+)', norm(a)) or [None, None])[1] for a in x['candidates']]
                new = [q is not None and q not in V | v for q in pl]
                dead = [q is not None and q in (W | w) for q in pl]
                loc = [q is not None and q in L for q in pl]
                for p, j in pick.items():
                    if not L and any(new) and any(dead):
                        for name, flag in (('new', new), ('dead', dead)):
                            r = M[p][name].setdefault(t, [0, 0]); r[0] += flag[j]; r[1] += 1
                    if L and any(loc):
                        r = M[p]['loc'].setdefault(t, [0, 0]); r[0] += loc[j]; r[1] += 1
    A = 'A self-teacher'

    def diff(p, name):
        rows = [(M[p][name][t][0] - M[A][name][t][0], M[A][name][t][1]) for t in sorted(M[A][name])]
        lo, hi = boot(rows, ratio)
        return rate(rows), 100 * lo, 100 * hi
    res = {}
    for p in pol:
        res[p] = {name: dict(rate=rate(list(M[p][name].values())), diff=diff(p, name)) for name in ('new', 'dead', 'loc')}
        res[p]['low'] = 100 * low[p] / max(1, n_rec_steps)
    passed = [p for p in ('B beta=1', 'C beta=2') if res[p]['new']['diff'][1] > 0 and res[p]['loc']['diff'][0] >= -5]
    info = dict(c=c, c_per_step=c_per, c_steps=nc, passed=passed, n_steps=n_rec_steps,
                n_new=[sum(r[1] for r in M[A]['new'].values()), len(M[A]['new'])],
                n_loc=[sum(r[1] for r in M[A]['loc'].values()), len(M[A]['loc'])],
                unknown=[t for t in games if (t, 2) in K and not K[(t, 2)][0]], table=res)
    if verbose:
        print(f"arm A: {len(T)}/670 trials, {n_rec_steps} steps in trials 2-5")
        print(f"unknown-place steps {info['n_new'][0]} ({info['n_new'][1]} games), known-place steps "
              f"{info['n_loc'][0]} ({info['n_loc'][1]} games)")
        print(f"c = {c:.4f} (pooled, {nc} steps; mean of per-step differences {c_per:.4f})\n")
        print('| policy | unvisited % (diff vs A) | confirmed-absent % (diff) | target place % (diff) | both probs < 0.01, % |')
        print('|---|---|---|---|---|')
        for p, r in res.items():
            cell = lambda n: f"{r[n]['rate']:.1f} ({r[n]['diff'][0]:+.1f} [{r[n]['diff'][1]:+.1f}, {r[n]['diff'][2]:+.1f}])"  # noqa: E731
            print(f"| {p} | {cell('new')} | {cell('dead')} | {cell('loc')} | {r['low']:.2f} |")
        print('\npass (unvisited: interval above 0; target place: not more than 5 points below A): '
              + (', '.join(passed) or 'NONE -> stop here'))
    return info


# ── final tables ────────────────────────────────────────────────────────────
def final(D):
    ref = D[A_TAG]
    games = sorted({t for t, _ in ref})
    KA = knowledge(ref)
    unk = [t for t in games if not KA[(t, 2)][0]]
    order = sorted((tag for tag in D if complete(D[tag])), key=tag_name)
    print('complete arms:', ', '.join(tag_name(x) for x in order), '| not complete:',
          ', '.join(f'{tag_name(x)} {len(D[x])}/670' for x in D if not complete(D[x])) or 'none')
    for label, sub in (('all 134 games', games), (f'{len(unk)} games, target place unknown after trial 1', unk),
                       (f'{len(games) - len(unk)} other games', [t for t in games if t not in unk])):
        print(f'\n## success, {label}\n| arm | t1 | t2 | t3 | t4 | t5 | mean t2-5 % | diff vs A, points | t5 diff |\n|' + '---|' * 9)
        for tag in order:
            S = {(t, k): int(D[tag][(t, k)]['success']) for t in sub for k in range(1, 6)}
            d = [(sum(S[(t, k)] - int(ref[(t, k)]['success']) for k in range(2, 6)), 4) for t in sub]
            e = [(S[(t, 5)] - int(ref[(t, 5)]['success']), 1) for t in sub]
            ci = lambda rows: '{:+.1f} [{:+.1f}, {:+.1f}]'.format(rate(rows), *(100 * v for v in boot(rows, ratio)))  # noqa: E731
            print(f'| {tag_name(tag)} | ' + ' | '.join(str(sum(S[(t, k)] for t in sub)) for k in range(1, 6))
                  + f' | {25 * sum(S[(t, k)] for t in sub for k in range(2, 6)) / len(sub):.1f} | '
                  + (' - | - |' if tag == A_TAG else f'{ci(d)} | {ci(e)} |'))
    print(f'\n## dynamics\n| arm | known at start of t2..t5 (of {len(unk)}) | repeats of a recorded no-effect action, % of steps '
          '| new records per step t2..t5 | steps per trial t2-5 |\n|---|---|---|---|---|')
    for tag in order:
        T = D[tag]
        K = knowledge(T)
        rep = n = 0
        new, stp = [0] * 6, [0] * 6
        for t in games:
            table, dead = EvidenceTable(), set()
            for k in range(1, 6):
                buf = [(x['state_key'], x['action'], x['delta']) for x in T[(t, k)]['steps']]
                if k > 1:
                    rep += sum((norm(s), norm(a)) in dead for s, a, _ in buf)
                    n += len(buf)
                new[k] += len(table.add_trial(k, buf))
                stp[k] += len(buf)
                dead |= {(norm(s), norm(a)) for s, a, d in buf if d == NO_CHANGE}
        print(f"| {tag_name(tag)} | {', '.join(str(sum(bool(K[(t, k)][0]) for t in unk)) for k in range(2, 6))} | "
              f"{100 * rep / n:.2f} | {', '.join(f'{new[k] / stp[k]:.3f}' for k in range(2, 6))} | {n / (4 * len(games)):.1f} |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('status', 'stage1', 'gate', 'final'))
    p.add_argument('--server')
    a = p.parse_args()
    if a.what == 'status':
        S = json.loads(ASSIGN.read_text())['servers'][a.server]
        games = {t for s in S['streams'] for t in s['tasks']}
        for d in sorted((ALF / 'runs/er' / a.server / 'valid_unseen').glob('*')):
            files = [f for f in d.glob('*/results/task_*_run_*.json') if int(f.name[5:9]) in games]
            print(f'{tag_name(d.name)}: {len(files)}/{len(games) * 5} (trial 1 copied: {sum("_run_01" in f.name for f in files)})')
        return
    if a.what == 'final':
        return final(load())
    T = load({A_TAG}).get(A_TAG, {})
    assert T, 'no arm A trials found'
    if a.what == 'gate' and not complete(T):
        sys.exit(f'arm A has {len(T)}/670 trials: the decision needs both servers (git pull)')
    info = stage1(T)
    if a.what == 'gate':
        g = dict(passed=bool(info['passed']), passed_rules=info['passed'], penalty_c=round(info['c'], 4),
                 run_penalty=info['c'] > 0, unknown_games=info['unknown'],
                 arms=(['alf_er_b1', 'alf_er_b2'] + (['alf_er_pen'] if info['c'] > 0 else [])) if info['passed'] else [])
        GATE.write_text(json.dumps(g, indent=1) + '\n')
        print(f'\nwritten {GATE.relative_to(REPO)}: {json.dumps(g)}')


if __name__ == '__main__':
    main()
