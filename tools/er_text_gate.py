"""Stage-1 decision of GUIDE_ER.md on ScienceWorld and Jericho WITHOUT new runs: the saved self-teacher trials
(results/tgb_{sci,jer}__*.tar.gz, st_all, injection off) are rescored with the raw records.

  .venv_tg/bin/python tools/er_text_gate.py run --bench sciworld --ports 8000,8002 --workers 8
  .venv_tg/bin/python tools/er_text_gate.py table --bench sciworld

run    The saved actions are typed into the game again; this gives back the one part of the prompt that was not saved
       (what the agent may type). Observation, inventory and location text come from the log. At the sampled steps the
       saved candidates are scored three times on this machine: log_p, log_f, log_f0 (experiments/env_reward.py). The
       saved log_p is not used: it differs between servers (up to ~3 on r4090 logs, < 0.1 on s5090 logs).
table  What A, B, C, D would have chosen at those steps, 95% interval over games (10,000 resamples).

Difference from the ALFWorld stage 1: the states are those visited by the old self-teacher, which read sentences
written by the LLM, not by arm A, which reads the records. Everything else (formula, records, candidates) is the same.

Definitions and pass rule, fixed 2026-12-23 before any rescored value was seen. Records = the trials before this one.
  dead   a candidate recorded at this place in an earlier trial, always with (no change). A step counts when some but
         not all candidates are dead. (specification 4.5: "actions recorded as no effect")
  good   a candidate that raised the game score at this place in an earlier trial and is not yet done at this place in
         this trial. A step counts when some but not all candidates are good. Read by this analysis only. It stands
         for "target place" of ALFWorld: does the rule push the agent away from what is known to be right?
  pass   for B (beta 1) or C (beta 2): dead rate below A with the 95% interval below 0, AND good rate not more than
         5 points below A.
Steps: at most --per_trial of each kind per game and trial, drawn with a fixed seed.
"""
import argparse
import glob
import json
import multiprocessing as mp
import random
import re
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / 'tools'), str(REPO / 'experiments/textgame_skill_sd'), str(REPO / 'experiments')]
OUT = REPO / 'experiments/textgame_skill_sd/runs/er_gate'
PACK = {'sciworld': 'results/tgb_sci__*.tar.gz', 'jericho': 'results/tgb_jer__*.tar.gz'}
MAX_F_CHARS = 45000  # ~ 16384 tokens minus the rest of the prompt; longer record lists are skipped and counted


def load(bench):
    T = {}
    for p in sorted(glob.glob(str(REPO / PACK[bench]))):
        with tarfile.open(p) as t:
            for m in t:
                q = re.search(r'/st_all[^/]*/.*task_(\d+)_run_(\d+)\.json$', m.name)
                if q:
                    key = int(q[1]), int(q[2])
                    assert key not in T, (p, key)
                    T[key] = json.load(t.extractfile(m))
    return T


def pick_steps(trials, per_trial, game):
    """{trial: {step index: (dead flags, good flags)}} for trials 2.. of one game."""
    from env_reward import norm
    out = {}
    for k in sorted(trials):
        if k == 1:
            continue
        seen, good = {}, set()  # (place, action) -> always (no change)?
        for j in range(1, k):
            for s in trials[j]['steps']:
                key = s['state_key'], norm(s['action'])
                seen[key] = seen.get(key, True) and bool(s['no_change'])
                if (s.get('reward') or 0) > 0:
                    good.add(key)
        done, kinds = set(), {'dead': {}, 'good': {}}
        for i, s in enumerate(trials[k]['steps']):
            keys = [(s['state_key'], norm(a)) for a in s['candidates']]
            d = [seen.get(q, False) for q in keys]
            g = [q in good and q not in done for q in keys]
            for name, f in (('dead', d), ('good', g)):
                if any(f) and not all(f):
                    kinds[name][i] = (d, g)
            done.add((s['state_key'], norm(s['action'])))
        rng, chosen = random.Random(1000 * game + k), {}
        for name in ('dead', 'good'):
            ids = sorted(kinds[name])
            for i in ids if len(ids) <= per_trial else rng.sample(ids, per_trial):
                chosen.setdefault(i, dict(flags=kinds[name][i], kinds=[]))['kinds'].append(name)
        out[k] = chosen
    return out


# ── rescoring ───────────────────────────────────────────────────────────────
W = {}


def init(bench, ports, counter):
    import run_text as rt
    with counter.get_lock():
        n = counter.value
        counter.value += 1
    cfg = rt.build_parser().parse_args(['--room_type', 'kitchen'])
    cfg.top_actions = 5
    cfg.llm_base_url = f'http://localhost:{ports[n % len(ports)]}/v1'
    plan = json.loads(rt.PLANS[bench].read_text())
    W.update(rt=rt, bench=bench, plan=plan, tasks={t['index']: t for t in plan['tasks']},
             agent=rt.TextSkillAgent(cfg, bench, beta=1.0, mode='st_all', accum='action_ema', scoring='label',
                                     state_retrieval=False))


def game_job(job):
    import env_reward as er
    game, trials, picks = job
    rt, agent = W['rt'], W['agent']
    rows, stats, t0 = [], dict(game=game, replayed=0, text_differs=0, too_long=0), time.time()
    table = rt.EvidenceTable(window=2)
    for k in sorted(trials):
        if picks.get(k):
            records = [(r['key'], r['action'], r['delta']) for r in table.records]
            f = er.f_block(records)
            if len(f) > MAX_F_CHARS:
                stats['too_long'] += len(picks[k])
            else:
                steps = trials[k]['steps']
                env = rt.make_env(W['plan'], W['tasks'][game], trials[k]['seed'], roms=rt.DEFAULT_ROMS)
                try:
                    obs, info = env.reset()
                    agent.start_trial(k, {}, seed=trials[k]['seed'])
                    for i, s in enumerate(steps[:max(picks[k]) + 1]):
                        stats['replayed'] += 1
                        stats['text_differs'] += (obs, info['inv'], info['look']) != (s['observation'], s['inventory'],
                                                                                    s['location'])
                        if i in picks[k]:
                            node = rt.StateNode(state=s['observation'], goal=None, goal_text=trials[k]['goal'], phase=None)
                            sp, up, _ = agent.get_prompts(node, info=dict(info, inv=s['inventory'], look=s['location']))
                            ctx, c = agent._context(up), s['candidates']
                            f0, tried = er.f0_block(records, c)
                            log_p = agent.score(sp, ctx, c)
                            log_f = agent.score(sp, ctx, c, block=f)
                            log_f0 = agent.score(sp, ctx, c, block=f0) if f0 else list(log_p)
                            d, g = picks[k][i]['flags']
                            rows.append(dict(game=game, trial=k, step=i, kinds=picks[k][i]['kinds'], dead=d, good=g,
                                             log_p=log_p, log_f=log_f, log_f0=log_f0, tried=tried,
                                             n_records=len(records), server=trials[k]['server'],
                                             saved_log_p=s['log_p']))
                        obs, _, done, info = env.step(s['action'])
                        agent.recent.append((s['action'], s['next_observation']))
                        if done:
                            break
                finally:
                    env.close()
        table.add_trial(k, rt.buffer_of(trials[k]['steps']))
    stats.update(rows=len(rows), seconds=round(time.time() - t0, 1))
    return dict(stats=stats, rows=rows)


def run(a):
    T = load(a.bench)
    games = sorted({g for g, _ in T})
    if a.games:
        games = [g for g in games if g in {int(x) for x in a.games.split(',')}]
    out = a.out / f'{a.bench}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    have = {json.loads(x)['stats']['game'] for x in out.read_text().splitlines()} if out.exists() else set()
    jobs = []
    for g in games:
        tr = {k: v for (h, k), v in T.items() if h == g}
        jobs.append((g, tr, pick_steps(tr, a.per_trial, g)))
    n = sum(len(p) for j in jobs for p in j[2].values())
    todo = [j for j in jobs if j[0] not in have]
    print(f'{a.bench}: {len(games)} games, {n} steps to score; {len(todo)} games left', flush=True)
    if a.dry:
        return
    counter, t0 = mp.Value('i', 0), time.time()
    # not mp.Pool: its workers may not have children, and Jericho's get_valid_actions starts some
    with ProcessPoolExecutor(a.workers, mp.get_context('fork'), init, (a.bench, a.ports.split(','), counter)) as pool, \
            out.open('a') as fh:
        for i, fut in enumerate(as_completed([pool.submit(game_job, j) for j in todo]), 1):
            r = fut.result()
            fh.write(json.dumps(r) + '\n')
            fh.flush()
            print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(todo)} {r['stats']} "
                  f"left ~{(time.time() - t0) / i * (len(todo) - i) / 60:.0f} min", flush=True)
    print('DONE', a.bench, flush=True)


# ── table ───────────────────────────────────────────────────────────────────
def table(a):
    from env_reward import new_policy
    from er_analyze import am, boot, penalty_c, rate, ratio
    data = [json.loads(x) for x in (a.out / f'{a.bench}.jsonl').read_text().splitlines()]
    rows = [r for d in data for r in d['rows']]
    st = {k: sum(d['stats'][k] for d in data) for k in ('replayed', 'text_differs', 'too_long')}
    c, _, _ = penalty_c(rows)
    pol = {'pi(a|s)': lambda x: x['log_p'], 'A self-teacher': lambda x: x['log_f'],
           'B beta=1': lambda x: new_policy('env_reward', x['log_p'], x['log_f'], x['log_f0'], x['tried'], 1.0),
           'C beta=2': lambda x: new_policy('env_reward', x['log_p'], x['log_f'], x['log_f0'], x['tried'], 2.0),
           'CAD beta=2': lambda x: [p + 2 * (q - p) for p, q in zip(x['log_p'], x['log_f'])]}
    for v in [round(c, 4), 0.4368, .5, 1, 1.5, 2, 3, 4]:
        pol[f'D c={v:g}'] = lambda x, v=v: new_policy('penalty', x['log_p'], x['log_f'], x['log_f0'], x['tried'], c=v)
    M = {p: dict(dead={}, good={}) for p in pol}
    for x in rows:
        for p, f in pol.items():
            j = am(f(x))
            for kind in x['kinds']:
                q = M[p][kind].setdefault(x['game'], [0, 0])
                q[0] += x[kind][j]
                q[1] += 1
    A, res = 'A self-teacher', {}
    n = {k: (sum(q[1] for q in M[A][k].values()), len(M[A][k])) for k in ('dead', 'good')}
    print(f"{a.bench}: {len(data)} games, {len(rows)} steps scored; replay {st}\n"
          f"dead steps {n['dead'][0]} ({n['dead'][1]} games), good steps {n['good'][0]} ({n['good'][1]} games); c = {c:.4f}\n")
    print('| policy | no-effect action % (diff vs A) | scored-before action % (diff) |\n|---|---|---|')
    for p in pol:
        res[p] = {}
        for k in ('dead', 'good'):
            d = [(M[p][k][g][0] - M[A][k][g][0], M[A][k][g][1]) for g in sorted(M[A][k])]
            lo, hi = boot(d, ratio)
            res[p][k] = (rate(list(M[p][k].values())), rate(d), 100 * lo, 100 * hi)
        print(f'| {p} | ' + ' | '.join('{:.1f} ({:+.1f} [{:+.1f}, {:+.1f}])'.format(*res[p][k]) for k in ('dead', 'good')) + ' |')
    ok = [p for p in ('B beta=1', 'C beta=2') if res[p]['dead'][3] < 0 and res[p]['good'][1] >= -5]
    print('\npass (no-effect: interval below 0; scored-before: not more than 5 points below A):', ', '.join(ok) or 'NONE')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('run', 'table'))
    p.add_argument('--bench', required=True, choices=tuple(PACK))
    p.add_argument('--ports', default='8000,8002')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--per_trial', type=int, default=4)
    p.add_argument('--games', help='comma-separated game indices (smoke)')
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--dry', action='store_true', help='only count the steps')
    a = p.parse_args()
    (run if a.what == 'run' else table)(a)
