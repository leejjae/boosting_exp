"""Stage 1 of specification_inject_logratio.md (4.2), ScienceWorld: do the teachers q_j raise the actions that worked?
No new trials. Two saved steps per task (st_all logs of results/tgb_sci__*.tar.gz) are scored again.

  .venv_tg/bin/python tools/rt_gate.py check                     # appendix D (1-9) on every saved step, no LLM
  .venv_tg/bin/python tools/rt_gate.py run --workers 16          # scoring (resumable)
  .venv_tg/bin/python tools/rt_gate.py table

Fixed 2026-12-24 before any score was seen (the specification leaves these open; the user agreed):
  useful     an action that raised the game score at this place in an earlier trial, not yet done at this place in this
             trial, the objects it names visible now. Read by this analysis only.
  steps      (a) one step where a useful action is only among the added candidates; (b) one of the other steps.
             trials 2-5, random.Random(task). The added candidates are drawn as in appendix B: the valid list is not in
             the logs, so only 'teleport to ...' counts as possible anywhere. The real valid list of the replay is used
             to count how often the agent would have added other actions (added_differs).
  class      of a candidate for trial j = the list of f_j that holds it (this place; 'teleport to ...': any place, this
             place first): todo / did / no. new = no earlier trial has a record of it here. Actions that ended an earlier
             trial, and actions that only another trial has, are in no class.
  up, down, repeat   mean over (step, j) of the difference of the class means of r_j inside the step (todo - new,
             no - new, did - todo): r_j has an arbitrary constant per step, which cancels only there.
  choice     share of (a) steps where argmax log_p + beta R is a useful action.
  beta       of 1, 2, 3 the best choice (format lists); 1 when the 95% interval of its difference from beta 1 has 0.
  PASS       1. up (lists) > 0 with its interval above 0;  2. choice at that beta - choice at beta 0: interval above 0.
  intervals  10,000 resamples of tasks. Labels outside the top 20 get a made-up low value (n_label_floor): they are
             counted and the tables are repeated without those steps; the decision uses all steps.
"""
import argparse
import json
import multiprocessing as mp
import random
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / 'tools'), str(REPO / 'experiments/textgame_skill_sd'), str(REPO / 'experiments')]
import run_text as rtx  # noqa: E402  (sets the paths of the agent)
import env_reward as er  # noqa: E402
import record_teacher as rt  # noqa: E402
from agent_text import memory_candidates, skeleton_of  # noqa: E402

OUT = REPO / 'experiments/textgame_skill_sd/runs/rt_gate/sciworld.jsonl'
FORMATS = ('lists', 'raw')
BETAS = (0, 1, 2, 3)
tele = lambda key: key.startswith('teleport to')  # noqa: E731


def load():
    import er_text_gate
    T = {}
    for (g, k), v in er_text_gate.load('sciworld').items():
        T.setdefault(g, {})[k] = v
    return T


def clean_list(text):
    return ''.join(ch if ch.isalnum() else ' ' for ch in text)


def raw_block(steps, j):
    table = rtx.EvidenceTable(window=2)
    table.add_trial(j, rtx.buffer_of(steps))
    return er.f_block([(r['key'], r['action'], r['delta']) for r in table.records])


def class_of(key, place, lists):
    for here in (True, False):
        for name, rs in zip(('todo', 'did', 'no'), lists):
            if any(r['key'] == key and (r['place'] == place if here else tele(key)) for r in rs):
                return name
    return None


def add(trials, sk, ended, st, valid):
    s, place = st['s'], st['place']
    first = memory_candidates(sk, st['changed'], st['executed'], place, valid, s['candidates'], 4 + len(ended))
    return rt.added_candidates(trials, first, place, rt.words(s['location'], s['inventory'], s['observation']),
                               {a for p, a in st['executed'] if p == place}, s['candidates'])


def walk(T, k):
    """Every step of trial k with what the agent knows there."""
    trials = [rt.make_records(T[j]['steps']) for j in range(1, k)]
    ended, sk = rt.ended_actions(trials), {j: skeleton_of(T[j]['steps']) for j in range(1, k)}
    good = {}
    for j in range(1, k):
        for s, r in zip(T[j]['steps'], trials[j - 1]):
            if (s.get('reward') or 0) > 0:
                good.setdefault((r['place'], r['key']), []).append(rt.words(r['action']) & r['seen'])
    valid = sorted({x['a'] for v in sk.values() for x in v if tele(rt.norm(x['a']))})
    executed, changed, steps = set(), set(), T[k]['steps']
    for i, s in enumerate(steps):
        place = s['state_key']
        st = dict(i=i, s=s, place=place, executed=set(executed), changed=set(changed))
        st['added'] = add(trials, sk, ended, st, valid)
        seen = rt.words(s['location'], s['inventory'], s['observation'])
        st['useful'] = {a for (p, a), need in good.items()
                        if p == place and (p, a) not in executed and any(x <= seen for x in need)}
        st['lists'] = [rt.teacher_lists(rec, ended, executed) for rec in trials]
        yield trials, sk, ended, st
        key = (place, rt.norm(s['action']))
        executed.add(key)
        if i + 1 < len(steps) and (s['location'], s['inventory']) != (steps[i + 1]['location'], steps[i + 1]['inventory']):
            changed.add(key)


def pick(job):
    """The two steps of one task, with everything but the prompt."""
    g, T = job
    kinds = {'a': [], 'b': []}
    for k in range(2, 6):
        for trials, _, ended, st in walk(T, k) if k in T else ():
            inside = lambda x: any(rt.norm(a) in st['useful'] for a in x)  # noqa: E731
            kinds['a' if inside(st['added']) and not inside(st['s']['candidates']) else 'b'].append((k, trials, ended, st))
    rng, out = random.Random(g), []
    for kind in 'ab':
        if not kinds[kind]:
            continue
        k, trials, ended, st = rng.choice(kinds[kind])
        cand, place = list(st['s']['candidates']) + st['added'], st['place']
        keys = [rt.norm(a) for a in cand]
        known = {(r['place'], r['key']) for rec in trials for r in rec} | {r['key'] for rec in trials for r in rec if tele(r['key'])}
        cls = [[None if a in ended else class_of(a, place, ls) for a in keys] for ls in st['lists']]
        out.append(dict(game=g, kind=kind, trial=k, step=st['i'], candidates=cand, n_llm=len(st['s']['candidates']),
                        useful=[a in st['useful'] for a in keys], cls=cls,
                        new=[a not in ended and (place, a) not in known and a not in known for a in keys],
                        blocks=dict(lists=[rt.teacher_block(j, ls) for j, ls in enumerate(st['lists'], 1)],
                                    raw=[raw_block(T[j]['steps'], j) for j in range(1, k)])))
    return out


# ── scoring ─────────────────────────────────────────────────────────────────
W = {}


def init(ports, counter):
    with counter.get_lock():
        n = counter.value
        counter.value += 1
    cfg = rtx.build_parser().parse_args(['--room_type', 'kitchen'])
    cfg.top_actions = 5
    cfg.llm_base_url = f'http://localhost:{ports[n % len(ports)]}/v1'
    plan = json.loads(rtx.PLANS['sciworld'].read_text())
    W.update(plan=plan, tasks={t['index']: t for t in plan['tasks']}, port=ports[n % len(ports)],
             agent=rtx.TextSkillAgent(cfg, 'sciworld', beta=1.0, mode='st_all', accum='action_ema', scoring='label',
                                      state_retrieval=False))


def score_job(job):
    g, T, picks = job
    agent, t0, rows = W['agent'], time.time(), []
    stats = dict(game=g, replayed=0, text_differs=0, words_differ=0, added_differs=0)

    def score(sp, ctx, c, block):
        n = agent.counters['n_label_floor']
        v = agent.score(sp, ctx, c, block=block)
        return v, agent.counters['n_label_floor'] - n

    # animals move at random, so a replay can end before the sampled step: then it is played again, at most 5 times
    for k in sorted({p['trial'] for p in picks}) * 5:
        have = {(r['trial'], r['step']) for r in rows}
        want = {p['step']: p for p in picks if p['trial'] == k and (k, p['step']) not in have}
        if not want:
            continue
        know = {x[3]['i']: x for x in walk(T, k) if x[3]['i'] in want}
        env = rtx.make_env(W['plan'], W['tasks'][g], T[k]['seed'], roms=rtx.DEFAULT_ROMS)
        try:
            obs, info = env.reset()
            agent.start_trial(k, {}, seed=T[k]['seed'])
            for i, s in enumerate(T[k]['steps'][:max(want) + 1]):
                same = (obs, info['inv'], info['look']) == (s['observation'], s['inventory'], s['location'])
                # the order in which objects are listed depends on the history of the JVM process: compare the words too
                words_same = same or all(sorted(x.split()) == sorted(y.split()) for x, y in (
                    (clean_list(obs), clean_list(s['observation'])), (clean_list(info['inv']), clean_list(s['inventory'])),
                    (clean_list(info['look']), clean_list(s['location']))))
                stats['replayed'] += 1
                stats['words_differ'] += not words_same
                stats['text_differs'] += not same
                if i in want:
                    p = want[i]
                    trials, sk, ended, st = know[i]
                    differs = add(trials, sk, ended, st, info['valid']) != p['candidates'][p['n_llm']:]
                    stats['added_differs'] += differs
                    node = rtx.StateNode(state=s['observation'], goal=None, goal_text=T[k]['goal'], phase=None)
                    sp, up, _ = agent.get_prompts(node, info=dict(info, inv=s['inventory'], look=s['location']))
                    ctx, c = agent._context(up), p['candidates']
                    log_p, fl = score(sp, ctx, c, '')
                    row = {x: p[x] for x in p if x != 'blocks'}
                    row.update(log_p=log_p, floor=fl, text_same=same, words_same=words_same, added_differs=differs, port=W['port'],
                               saved_log_p=s['log_p'], chars={f: [len(b) for b in p['blocks'][f]] for f in FORMATS})
                    for f in FORMATS:
                        z = [score(sp, ctx, c, b) if b else (None, 0) for b in p['blocks'][f]]
                        row[f] = dict(log_q=[x[0] for x in z], floor=[x[1] for x in z])
                    rows.append(row)
                obs, _, done, info = env.step(s['action'])
                agent.recent.append((s['action'], s['next_observation']))
                if done:
                    break
        finally:
            env.close()
    stats.update(lost=len(picks) - len(rows), rows=len(rows), seconds=round(time.time() - t0, 1))
    return dict(stats=stats, rows=rows)


def run(a):
    T = load()
    games = sorted(T) if not a.games else [int(x) for x in a.games.split(',')]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    have = {json.loads(x)['stats']['game'] for x in a.out.read_text().splitlines()} if a.out.exists() else set()
    with ProcessPoolExecutor(12) as pool:
        picks = list(pool.map(pick, [(g, T[g]) for g in games], chunksize=4))
    jobs = [(g, T[g], p) for g, p in zip(games, picks) if g not in have and p]
    print(f'{len(games)} tasks, steps {dict(Counter(x["kind"] for p in picks for x in p))}, '
          f'calls {sum(1 + sum(map(bool, b)) + 0 for p in picks for x in p for b in x["blocks"].values()) - sum(map(len, picks))}'
          f'; {len(jobs)} tasks left', flush=True)
    counter, t0 = mp.Value('i', 0), time.time()
    with ProcessPoolExecutor(a.workers, mp.get_context('fork'), init, (a.ports.split(','), counter)) as pool, \
            a.out.open('a') as fh:
        for i, fut in enumerate(as_completed([pool.submit(score_job, j) for j in jobs]), 1):
            r = fut.result()
            fh.write(json.dumps(r) + '\n')
            fh.flush()
            print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(jobs)} {r['stats']} "
                  f"left ~{(time.time() - t0) / i * (len(jobs) - i) / 60:.1f} min", flush=True)
    print(f'DONE {time.time() - t0:.0f} s', flush=True)


# ── appendix D ──────────────────────────────────────────────────────────────
def check_task(job):
    n = Counter()
    for k in range(2, 6):
        for trials, _, ended, st in walk(job[1], k) if k in job[1] else ():
            n['steps'] += 1
            here = {a for p, a in st['executed'] if p == st['place']}
            prop = {rt.norm(a) for a in st['s']['candidates']}
            for a in map(rt.norm, st['added']):
                n['added'] += 1
                n['BAD 1 not in a first list'] += not any(r['key'] == a for ls in st['lists'] for r in ls[0])
                n['BAD 2 proposed, done or ended'] += a in prop or a in here or a in ended
            n['BAD 3 more than 9'] += len(prop) + len(st['added']) > 9
            for ls in st['lists']:
                pairs = [[(r['place'], r['key']) for r in x] for x in ls]
                flat = sum(pairs, [])
                n['BAD 4 ended action in f_j'] += any(key in ended for _, key in flat)
                n['BAD 5 pair twice'] += len(flat) != len(set(flat))
                n['BAD 6 done pair in the first list'] += any(x in st['executed'] for x in pairs[0])
    return n


def check(a):
    T = load()
    with ProcessPoolExecutor(12) as pool:
        n = sum(pool.map(check_task, T.items(), chunksize=4), Counter())
    p, q = [-1.0, -.5, -3.0], [[-2.0, -.4, -.9], None, [-.1, -5.0, -2.0]]
    best = lambda v: max(range(len(v)), key=v.__getitem__)  # noqa: E731
    seen = rt.words('kitchen')
    n['BAD 7'] += rt.added_candidates([], [], 'kitchen', seen, set(), ['look']) != [] or rt.new_scores(p, [])[0] != p
    n['BAD 8'] += best(rt.new_scores(p, [list(p), None])[0]) != best(p)
    n['BAD 9'] += best(rt.new_scores(p, q)[0]) != best(rt.new_scores(p, [[x - 2 for x in q[0]], None, [x + 1 for x in q[2]]])[0])
    print(f"{len(T)} tasks, {n['steps']} steps, {n['added']} added actions")
    bad = {x: v for x, v in n.items() if x.startswith('BAD') and v}
    print('OK: appendix D 1-9' if not bad else f'FAILED {bad}')
    sys.exit(bool(bad))


# ── table ───────────────────────────────────────────────────────────────────
def boot(per_task, B=10000):
    """(mean, lo, hi) of sum/count over tasks; per_task = {task: [values]}."""
    import numpy as np
    x = np.array([(sum(v), len(v)) for _, v in sorted(per_task.items()) if v], float)
    if not len(x):
        return (float('nan'),) * 3
    idx = np.random.default_rng(0).integers(0, len(x), (B, len(x)))
    s = x[idx].sum(1)
    return (x[:, 0].sum() / x[:, 1].sum(), *np.percentile(s[:, 0] / s[:, 1], (2.5, 97.5)))


def analyse(rows, title):
    mean = statistics.fmean
    fmt = lambda t, u=1: '{:+.2f} [{:+.2f}, {:+.2f}]'.format(*(u * v for v in t))  # noqa: E731
    print(f'\n## {title}: {len(rows)} steps, (a) {sum(r["kind"] == "a" for r in rows)}, (b) {sum(r["kind"] == "b" for r in rows)}')
    R, res = {}, {}
    for f in FORMATS:
        for r in rows:
            R[f, r['game'], r['kind']] = rt.new_scores(r['log_p'], r[f]['log_q'])[1]
    print('| r_j | ' + ' | '.join(FORMATS) + ' | (step, j) pairs / tasks |\n|---|---|---|---|')
    for name, x, y in (('up: todo - new', 'todo', 'new'), ('down: no - new', 'no', 'new'), ('repeat: did - todo', 'did', 'todo')):
        cells = []
        for f in FORMATS:
            per = {}
            for r in rows:
                for cls, q in zip(r['cls'], r[f]['log_q']):
                    if q is None:
                        continue
                    d = [b - p for b, p in zip(q, r['log_p'])]
                    c = ['new' if n else z for n, z in zip(r['new'], cls)]
                    vx, vy = ([v for v, z in zip(d, c) if z == w] for w in (x, y))
                    if vx and vy:
                        per.setdefault(r['game'], []).append(mean(vx) - mean(vy))
            res[f, x] = boot(per)
            cells.append(fmt(res[f, x]))
        print(f'| {name} | ' + ' | '.join(cells) + f' | {sum(map(len, per.values()))} / {len(per)} |')
    A = [r for r in rows if r['kind'] == 'a']

    def hits(f, b):
        out = {}
        for r in A:
            v = [p + b * x for p, x in zip(r['log_p'], R[f, r['game'], 'a'])]
            out[r['game']] = [100 * r['useful'][max(range(len(v)), key=v.__getitem__)]]
        return out
    print('\n| choice, (a) steps, % | ' + ' | '.join(f'{f} | diff from beta 0' for f in FORMATS) + ' |\n|---|---|---|---|---|')
    H = {(f, b): hits(f, b) for f in FORMATS for b in BETAS}
    diff = lambda f, b, c: boot({g: [H[f, b][g][0] - H[f, c][g][0]] for g in H[f, b]})  # noqa: E731
    rate = lambda f, b: mean(v[0] for v in H[f, b].values())  # noqa: E731
    for b in BETAS:
        print(f'| beta {b} | ' + ' | '.join(f'{rate(f, b):.1f} | {fmt(diff(f, b, 0))}' for f in FORMATS) + ' |')
    print('\nlists - raw: ' + '; '.join(
        f'beta {b} {fmt(boot({g: [H["lists", b][g][0] - H["raw", b][g][0]] for g in H["lists", b]}))}' for b in BETAS[1:]))
    print('\n| to overcome (median) | all added | useful, (a) steps |\n|---|---|---|')
    top = lambda r: max(range(r['n_llm']), key=r['log_p'].__getitem__)  # noqa: E731
    gap, gain, over = {}, {}, {}
    for which in ('all', 'useful'):
        S = [(r, i) for r in rows for i in range(r['n_llm'], len(r['candidates']))
             if which == 'all' or (r['kind'] == 'a' and r['useful'][i])]
        gap[which] = [r['log_p'][top(r)] - r['log_p'][i] for r, i in S]
        for f in FORMATS:
            gain[f, which] = [R[f, r['game'], r['kind']][i] - R[f, r['game'], r['kind']][top(r)] for r, i in S]
            over[f, which] = 100 * mean(g > d for g, d in zip(gain[f, which], gap[which]))
    med = statistics.median
    print(f"| log pi: first proposal - added | {med(gap['all']):.2f} (n {len(gap['all'])}) | {med(gap['useful']):.2f} (n {len(gap['useful'])}) |")
    for f in FORMATS:
        print(f"| R_k(added) - R_k(first proposal), {f} | {med(gain[f, 'all']):+.2f} | {med(gain[f, 'useful']):+.2f} |")
        print(f"| share above that proposal at beta 1, {f} | {over[f, 'all']:.1f}% | {over[f, 'useful']:.1f}% |")
    best = max((1, 2, 3), key=lambda b: (rate('lists', b), -b))
    beta = best if best != 1 and diff('lists', best, 1)[1] > 0 else 1
    one, two = res['lists', 'todo'], diff('lists', beta, 0)
    print(f'\nbeta: best {best}, used {beta}'
          f'\n1. up (lists) {fmt(one)}: {"pass" if one[1] > 0 else "FAIL"}'
          f'\n2. choice at beta {beta} - beta 0 {fmt(two)}: {"pass" if two[1] > 0 else "FAIL"}'
          f'\n=> {"PASS" if one[1] > 0 and two[1] > 0 else "FAIL"}')


def table(a):
    data = [json.loads(x) for x in a.out.read_text().splitlines()]
    rows = [r for d in data for r in d['rows']]
    st = {k: sum(d['stats'][k] for d in data) for k in ('replayed', 'text_differs', 'words_differ', 'added_differs')}
    floor = lambda r: r['floor'] + sum(sum(r[f]['floor']) for f in FORMATS)  # noqa: E731
    print(f'{len(data)} tasks; {st}; steps lost {sum(d["stats"].get("lost", 0) for d in data)}; steps with a label outside the top 20: {sum(floor(r) > 0 for r in rows)} '
          f'({sum(map(floor, rows))} labels); sampled steps whose replayed text differs {sum(not r["text_same"] for r in rows)}, '
          f'also in its words {sum(not r["words_same"] for r in rows)}')
    analyse(rows, 'DECISION, all steps')
    if any(not r['words_same'] for r in rows):
        analyse([r for r in rows if r['words_same']], 'only steps where the replay is in the logged state (not the decision)')
    analyse([r for r in rows if not floor(r)], 'only steps with every label in the top 20 (not the decision)')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('check', 'run', 'table'))
    p.add_argument('--ports', default='8000,8002')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--games', help='comma-separated tasks (smoke)')
    p.add_argument('--out', type=Path, default=OUT)
    a = p.parse_args()
    {'check': check, 'run': run, 'table': table}[a.what](a)
