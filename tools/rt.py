"""Stage 2 of specification_inject_logratio.md (GUIDE_RT.md): ScienceWorld, the 120 s5090 tasks of assign/tg.json, trials 2-5.
  python3 tools/rt.py assign                                   # writes assign/rt_1.json, rt_2.json (60 tasks each)
  .venv_tg/bin/python tools/rt.py seed|status --server S --parts 1 [--arms a,b] [--check]
  .venv_tg/bin/python tools/rt.py smoke --server S --out DIR
  .venv_tg/bin/python tools/rt.py compare                      # results/rt_sci__*.tar.gz and the local runs

Fixed before the runs (specification 4.3): per task the mean score of trials 2-5; differences paired over tasks, 95% interval from
10,000 resamples of tasks. ADOPT when rt_full - wmean_inj2 has its interval above 0. A task counts only with all five trials
in every arm compared, and all its arms ran on one server. With fewer than 120 tasks the table is marked as not the decision.
"""
import argparse
import json
import re
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TG = REPO / 'experiments/textgame_skill_sd'
sys.path[:0] = [str(TG), str(REPO / 'experiments')]
RUNS = TG / 'runs/rt'
FULL, BASE = 'rt_full', 'wmean_inj2'
SPEC = (FULL, 'rt_noadd', 'rt_noreward', 'rt_st')
TAGS = {FULL: 'proposed_label_sum_b1_l0.5_e0_W2_nomask_nostate_K5_seed_rt_ir4',
        'rt_noadd': 'proposed_label_sum_b1_l0.5_e0_W2_nomask_nostate_K5_seed_rt_ir0',
        'rt_noreward': 'proposed_label_sum_b0_l0.5_e0_W2_nomask_nostate_K5_seed_rt_ir4',
        'rt_st': 'st_all_label_W2_nostate_K5_seed_rt_ir4',
        BASE: 'proposed_label_wmean_b1_W2_nomask_nostate_K5_seed_inj2'}
NAMES = {FULL: 'proposal', 'rt_noadd': 'no added candidates', 'rt_noreward': 'no reward', 'rt_st': 'self-teacher', BASE: 'wmean_inj2 (present)'}
SOURCE = 'proposed_label_wmean_b1_W2_nomask_nostate_K5_seed'  # TG wmean_nomask: the shared trial 1
RX = re.compile(r'([^/]+)/sciworld/([^/]+)/([^/]+)/results/task_(\d+)_run_(\d+)\.json$')
STREAMS = {'a3090': 8, 'r4090': 5}  # per arm; r4090 has one vLLM for all of them


def trial1():
    out = {}
    with tarfile.open(REPO / 'results/tg_sci__s5090.tar.gz') as t:
        for m in t:
            q = RX.search(m.name)
            if q and q[2] == SOURCE and q[5] == '01':
                out[int(q[4])] = q[3], t.extractfile(m).read()
    assert len(out) == 120, len(out)
    return out


def assign(a):
    """Every other task of each task type to part 1 / 2; streams balanced by trial-1 steps."""
    src = {t: (g, len(json.loads(d)['steps'])) for t, (g, d) in trial1().items()}
    part, turn = {1: [], 2: []}, 0
    for t in sorted(src, key=lambda t: (src[t][0], t)):
        part[1 + turn % 2].append(t)
        turn += 1
    for k, ts in part.items():
        servers = {}
        for name, ports in (('a3090', (8000, 8002)), ('r4090', (8000,))):
            s = [[] for _ in range(STREAMS[name])]
            for t in sorted(ts, key=lambda t: (-src[t][1], t)):
                min(s, key=lambda x: (sum(src[u][1] for u in x), len(x))).append(t)
            servers[name] = dict(sciworld=dict(streams=[dict(port=ports[i % len(ports)], tasks=x) for i, x in enumerate(s)]))
        d = dict(description=f'GUIDE_RT.md part {k}: {len(ts)} ScienceWorld tasks, run on ONE of the servers below', servers=servers)
        (REPO / f'assign/rt_{k}.json').write_text(json.dumps(d, indent=1) + '\n')
        print(k, len(ts), [len(x) for x in s], 'task types', len({src[t][0] for t in ts}))


def tasks(k):
    s = json.loads((REPO / f'assign/rt_{k}.json').read_text())['servers']['a3090']['sciworld']['streams']
    return [t for x in s for t in x['tasks']]


def seed(a):
    src, n, same = trial1(), 0, 0
    for arm in a.arms:
        for t in [t for k in a.parts for t in tasks(k)]:
            f = (a.out or RUNS / a.server) / 'sciworld' / TAGS[arm] / src[t][0] / 'results' / f'task_{t:04d}_run_01.json'
            if f.exists():
                assert f.read_bytes() == src[t][1], f'{f} differs from the shared trial 1'
                same += 1
                continue
            assert not a.check, f'{f} missing'
            f.parent.mkdir(parents=True, exist_ok=True)
            f.with_suffix('.tmp').write_bytes(src[t][1])
            f.with_suffix('.tmp').replace(f)
            n += 1
    print(f'trial 1: {n} files copied, {same} there and identical')


def status(a):
    left = 0
    for k in a.parts:
        g = set(tasks(k))
        for arm in a.arms:
            fs = [f for f in (RUNS / a.server / 'sciworld' / TAGS[arm]).glob('*/results/task_*_run_*.json') if int(f.name[5:9]) in g]
            new = sum(not f.name.endswith('_run_01.json') for f in fs)
            left += 4 * len(g) - new
            print(f'part {k} {arm:12s} {new}/{4 * len(g)} new trials')
    print(f'LEFT {left}' if left else 'DONE')


def smoke(a):
    """Specification 6.4: the choice recomputed from the saved log_p and r, and one block to read."""
    import record_teacher as rt
    am, ok = lambda v: max(range(len(v)), key=v.__getitem__), True  # noqa: E731
    for arm in SPEC:
        T = {}
        for f in (a.out / 'sciworld' / TAGS[arm]).glob('*/results/*.json'):
            d = json.loads(f.read_text())
            T[d['repeat']] = d
        good, added = sorted(T) == [1, 2, 3], 0
        for k in (2, 3) if good else ():
            d = T[k]
            good &= d['facts'] == 'records' and d['skills'] == [] and d['server'] == a.server and len(d['steps']) > 0
            for s in d['steps']:
                v = s['log_q'] if arm == 'rt_st' else [p + d['beta'] * sum(r[i] for r in s['r'].values()) for i, p in enumerate(s['log_p'])]
                good &= s['chosen'] == am(v) and len(s['candidates']) <= 9 and all(s['injected_from'])
                good &= len(s['r']) == (sum(c > 0 for c in s['f_chars'].values()) if arm in (FULL, 'rt_noadd') else 0)
                added += len(s['injected'])
        good &= (added > 0) == (arm != 'rt_noadd')
        print('ok  ' if good else 'FAIL', arm, 'steps', {k: len(d['steps']) for k, d in T.items()}, 'added', added)
        ok &= good
        if arm == FULL and good:
            rec = rt.make_records(T[2]['steps'], T[2]['max_steps'])
            ended = rt.ended_actions([rt.make_records(T[1]['steps'], T[1]['max_steps']), rec])
            block = rt.teacher_block(2, rt.teacher_lists(rec, ended, {(r['place'], r['key']) for r in rec[:3]}))
    print('\n' + block if ok else '')
    print('SMOKE PASSED' if ok else 'SMOKE FAILED')
    sys.exit(0 if ok else 1)


def compare(a):
    import numpy as np
    inv, S, X, where = {v: k for k, v in TAGS.items()}, {}, {}, {}

    def put(name, read):
        q = RX.search(name)
        if not q or q[2] not in inv:
            return
        key = inv[q[2]], int(q[4]), int(q[5])
        d = json.loads(read())
        if key[2] > 1:
            w = where.setdefault(key[1], q[1])
            assert w == q[1], f'task {key[1]} ran on {w} and {q[1]}'
        S.setdefault(key[0], {}).setdefault(key[1], {})[key[2]] = d['score'], bool(d['success'])
        if key[2] > 1:
            st = d['steps']
            X[key] = dict(n=len(st), early=len(st) < d['max_steps'] and not d['success'], steps=[
                (s['state_key'], ' '.join(s['action'].lower().split()), s.get('reward') or 0, bool(s.get('injected')), bool(s.get('injected_chosen')))
                for s in st])
        else:
            X[key] = dict(steps=[(s['state_key'], ' '.join(s['action'].lower().split()), 0, 0, 0) for s in d['steps']])
    packs = sorted((REPO / 'results').glob('rt_sci__*.tar.gz'))
    for p in packs:
        with tarfile.open(p) as t:
            for m in t:
                put(m.name, lambda: t.extractfile(m).read())
    have = {p.name.split('__')[1].split('.')[0] for p in packs}
    for f in RUNS.glob('*/sciworld/*/*/results/task_*_run_*.json'):
        if RX.search(str(f))[1] not in have:
            put(str(f), f.read_text)
    full = {arm: {t for t, r in S.get(arm, {}).items() if len(r) == 5} for arm in TAGS}
    print('tasks with all trials:', {k: len(v) for k, v in full.items()})
    arms = [x for x in TAGS if full[x]]
    ids = sorted(set.intersection(*(full[x] for x in arms))) if arms else []
    if FULL not in arms or len(ids) < 2:
        return
    decision = len(ids) == 120 and len(arms) == 5
    print(f'{"DECISION" if decision else "PARTIAL, not the decision"}: {len(ids)} tasks in {len(arms)} arms, servers {sorted(set(where.values()))}\n')
    M = {x: np.array([[S[x][t][k][0] for k in range(1, 6)] for t in ids], float) for x in arms}
    U = {x: np.array([[100 * S[x][t][k][1] for k in range(1, 6)] for t in ids], float) for x in arms}
    idx = np.random.default_rng(0).integers(0, len(ids), (10000, len(ids)))

    def ci(d):
        lo, hi = np.percentile(d[idx].mean(1), (2.5, 97.5))
        return d.mean(), lo, hi
    print('| score | t1 | t2 | t3 | t4 | t5 | t2-5 | success t2-5 |\n|' + '---|' * 8)
    for x in arms:
        print(f'| {NAMES[x]} | ' + ' | '.join(f'{v:.1f}' for v in M[x].mean(0)) + f' | {M[x][:, 1:].mean():.1f} | {U[x][:, 1:].mean():.1f}% |')
    print('\n| proposal minus | score t2-5 | score t5 | success t2-5 | better / same / worse |\n|---|---|---|---|---|')
    verdict = None
    for x in arms:
        if x != FULL:
            d = M[FULL][:, 1:].mean(1) - M[x][:, 1:].mean(1)
            c = [ci(d), ci(M[FULL][:, 4] - M[x][:, 4]), ci(U[FULL][:, 1:].mean(1) - U[x][:, 1:].mean(1))]
            print(f'| {NAMES[x]} | ' + ' | '.join('{:+.1f} [{:+.1f}, {:+.1f}]'.format(*v) for v in c)
                  + f' | {(d > 0).sum()} / {(d == 0).sum()} / {(d < 0).sum()} |')
            verdict = c[0] if x == BASE else verdict
    print('\n| trials 2-5, % | added chosen when there | that scored | done before in this trial | new in every trial | ended early, failed |\n' + '|---' * 6 + '|')
    for x in arms:
        n = dict.fromkeys(('steps', 'there', 'chosen', 'scored', 'again', 'new', 'early', 'trials'), 0)
        for t in ids:
            old = {s[:2] for s in X[x, t, 1]['steps']}
            for k in range(2, 6):
                now = set()
                n['trials'] += 1
                n['early'] += X[x, t, k]['early']
                for p, act, r, there, chosen in X[x, t, k]['steps']:
                    n['steps'] += 1
                    n['there'] += there
                    n['chosen'] += chosen
                    n['scored'] += chosen and r > 0
                    n['again'] += (p, act) in now
                    n['new'] += (p, act) not in now and (p, act) not in old
                    now.add((p, act))
                old |= now
        pc = lambda u, v: f'{100 * n[u] / n[v]:.1f}' if n[v] else '-'  # noqa: E731
        print(f'| {NAMES[x]} | {pc("chosen", "there")} | {pc("scored", "chosen")} | {pc("again", "steps")} | {pc("new", "steps")} | {pc("early", "trials")} |')
    if verdict and decision:
        print(f'\n=> {"ADOPT" if verdict[1] > 0 else "NOT ADOPTED"}: proposal - wmean_inj2 {verdict[0]:+.2f} [{verdict[1]:+.2f}, {verdict[2]:+.2f}]')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('assign', 'seed', 'status', 'smoke', 'compare'))
    p.add_argument('--server')
    p.add_argument('--parts', default='1', type=lambda s: [int(x) for x in s.split(',')])
    p.add_argument('--arms', default=','.join(TAGS), type=lambda s: s.split(','))
    p.add_argument('--out', type=Path)
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    dict(assign=assign, seed=seed, status=status, smoke=smoke, compare=compare)[a.what](a)
