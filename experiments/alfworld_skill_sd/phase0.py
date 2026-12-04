"""Phase 0 diagnostics (spec 7) on existing 5-trial logs: only spec 3.1-3.3 are applied.

For each sampled task, trials 1..5 of the source run (default: Proposed Method 1, full EMA,
runs_valid_unseen/ema/beta_1) are replayed action-by-action in the environment to rebuild
h_t. After trial k, E_k -> skill writer -> f_k. In trial k >= 2, at every step whose state
has skills from an earlier trial j, the logged candidates are scored by pi_1 and by each
q_j (label and/or token scoring), giving r_j. Nothing is executed differently from the log.

  python experiments/alfworld_skill_sd/phase0.py run --port 8000 --shard 0 --shards 2
  python experiments/alfworld_skill_sd/phase0.py report
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE  # imported layout (IMPORT_NOTES.md); SRC needs the experiment_1 runs, not imported
for p in (ROOT, ROOT / 'ALFWorld'):
    sys.path.insert(0, str(p))

ROOMS = ('kitchen', 'living_room', 'bathroom', 'bedroom')
SRC = ROOT / 'runs_valid_unseen/ema/beta_1'
OUT = ROOT / 'runs_skill_sd/phase0'


def sample_tasks(plan, split, per_room):
    rows = []
    for room in ROOMS:
        rr = [r for r in plan['splits'][split] if r['room_type'] == room]
        step = max(1, len(rr) // per_room)
        rows += rr[::step][:per_room]  # evenly spaced over the plan order
    return rows


def replay_task(args, cfg, factory, record, agent):
    from evidence import EvidenceTable, delta, did_not_work, next_location, state_key
    from skills import write_skills
    from agent_skill import centered
    from src.evaluation import StateNode
    from experiments.alfworld_no_feedback.agent import without_outcome

    table, F, trials = EvidenceTable(window=args.W), {}, []
    for k in range(1, 6):
        src = json.loads((args.src / record['room_type'] / 'results' /
                          f"task_{record['index']:04d}_run_{k:02d}.json").read_text())
        env = factory.make(record, step_limit=30)
        env.reveal_outcome_to_tracker = False
        agent.start_trial(k, F)
        steps, buffer, mismatch = [], [], 0
        try:
            observation, info = env.reset()
            goal = info['goal_text']
            for st in src['steps']:
                s = state_key(agent.location, info.get('inv'))
                node = StateNode(state=observation, goal=info['goal'], goal_text=goal, phase=info['phase'])
                inf = without_outcome(info)
                row = dict(step=st['index'], state_key=s, action=st['action'], candidates=st['candidates'])
                js = [j for j in sorted(F) if agent.skills_for(j, s)]
                if js:
                    sys_prompt, user_prompt, _ = agent.get_prompts(node, info=inf)
                    ctx = agent._context(user_prompt)
                    for sc in args.scoring:
                        agent.scoring = sc
                        lp = agent.score(sys_prompt, ctx, st['candidates'])
                        rr = {}
                        for j in js:
                            lq = agent.score(sys_prompt, ctx, st['candidates'], agent.skills_for(j, s))
                            rr[str(j)] = dict(raw=[q - p for q, p in zip(lq, lp)], centered=centered(lq, lp))
                        row[sc] = dict(log_p=lp, r=rr)
                    row['skills'] = {str(j): [x for x in F[j] if x['key'] == s] for j in js}
                agent._add_to_game_history(node, st['action'], '', inf)
                prev = observation
                observation, _r, _done, info = env.step(st['action'])
                if observation.strip() != st['next_observation'].strip():
                    mismatch += 1
                d = delta(prev, observation)
                agent.location = next_location(agent.location, st['action'], d)
                buffer.append((s, st['action'], d))
                row.update(delta=d, no_change=did_not_work(d))
                steps.append(row)
        finally:
            env.close()
        new = table.add_trial(k, buffer)
        existing = [x for j in sorted(F) for x in F[j]]
        f_k, winfo = write_skills(cfg, goal, new, existing, k)
        F[k] = f_k
        trials.append(dict(trial=k, success=bool(src['success']), n_steps=len(steps), n_new_records=len(new),
                           n_skills=len(f_k), n_dropped=len(winfo['dropped']), parse_failures=winfo['parse_failures'],
                           replay_mismatch=mismatch, skills=f_k, new_records=new, steps=steps,
                           writer_raw=winfo['raw']))
    return trials


def run(args):
    import yaml
    from main import build_parser
    from src.env import AlfWorldEnvFactory
    from agent_skill import SkillAgent

    plan = json.loads(args.plan.read_text())
    rows = sample_tasks(plan, args.split, args.per_room)[args.shard::args.shards]
    cfg = build_parser().parse_args(['--room_type', 'kitchen'])
    cfg.llm_temperature = plan['eval_temperature']
    cfg.llm_base_url = f'http://localhost:{args.port}/v1'
    os.environ.setdefault('ALFWORLD_DATA', str(Path.home() / '.cache/alfworld'))
    factory = AlfWorldEnvFactory(yaml.safe_load((ROOT / 'ALFWorld/configs/base_config.yaml').read_text()),
                                 split=args.eval_split)
    agent = SkillAgent(cfg, scoring=args.scoring[0])
    for record in rows:
        dest = args.out / f"task_{record['index']:04d}.json"
        if dest.exists():
            continue
        t0 = time.monotonic()
        trials = replay_task(args, cfg, factory, record, agent)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(f'.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(dict(task_index=record['index'], room=record['room_type'],
                                       task_type=record['task_type'], source=str(args.src), W=args.W,
                                       scoring=args.scoring, trials=trials), ensure_ascii=False))
        tmp.replace(dest)
        print(f"PHASE0 task={record['index']} room={record['room_type']} "
              f"E_k={[t['n_new_records'] for t in trials]} f_k={[t['n_skills'] for t in trials]} "
              f"mismatch={sum(t['replay_mismatch'] for t in trials)} t={time.monotonic() - t0:.0f}s", flush=True)


def pct(x, n):
    return round(100 * x / n, 1) if n else None


def report(args):
    tasks = [json.loads(p.read_text()) for p in sorted(args.out.glob('task_*.json'))]
    eps = args.eps
    out = dict(n_tasks=len(tasks), rooms=dict(sorted(defaultdict(int, {}).items())))
    rooms = defaultdict(int)
    for t in tasks:
        rooms[t['room']] += 1
    out['rooms'] = dict(rooms)
    # 2, 3: retrieval coverage and new evidence per trial (scoring independent)
    with_skill = n2 = 0
    ek = defaultdict(list)
    mismatch = sum(tr['replay_mismatch'] for t in tasks for tr in t['trials'])
    for t in tasks:
        for tr in t['trials']:
            ek[tr['trial']].append(tr['n_new_records'] / max(1, tr['n_steps']))
            if tr['trial'] >= 2:
                n2 += tr['n_steps']
                with_skill += sum('skills' in s for s in tr['steps'])
    out['2_frac_steps_with_skill_k>=2'] = dict(value=pct(with_skill, n2), criterion='>= 30', n_steps=n2)
    out['3_new_records_per_step_by_trial'] = {k: round(sum(v) / len(v), 3) for k, v in sorted(ek.items())}
    out['replay_mismatch_steps'] = mismatch
    out['skills_by_type'] = defaultdict(int)
    for t in tasks:
        for tr in t['trials']:
            for s in tr['skills']:
                out['skills_by_type'][s['type']] += 1
    out['dropped_sentences'] = sum(tr['n_dropped'] for t in tasks for tr in t['trials'])
    for sc in ('label', 'token'):
        absr = {'raw': [], 'centered': []}
        ne = [0, 0]                      # no_effect skill naming a candidate: [r<0, total]
        seq = {True: [0, 0], False: [0, 0]}  # by source success: [r>0, total]
        spoke = [0, 0, 0]                # (step,cand) with >=1 speaker, with >=2, same direction among >=2
        found = False
        for t in tasks:
            succ = {tr['trial']: tr['success'] for tr in t['trials']}
            for tr in t['trials']:
                for s in tr['steps']:
                    if sc not in s:
                        continue
                    found = True
                    rr = s[sc]['r']
                    for j, v in rr.items():
                        absr['raw'] += [abs(x) for x in v['raw']]
                        absr['centered'] += [abs(x) for x in v['centered']]
                        for sk in s['skills'][j]:
                            for ci, a in enumerate(s['candidates']):
                                if a.lower() not in sk['text'].lower():
                                    continue
                                r = v['centered'][ci]
                                if sk['type'] == 'no_effect':
                                    ne[0] += r < 0
                                    ne[1] += 1
                                elif sk['type'] == 'sequence':
                                    seq[succ[int(j)]][0] += r > 0
                                    seq[succ[int(j)]][1] += 1
                    for ci in range(len(s['candidates'])):
                        vals = [v['centered'][ci] for v in rr.values() if abs(v['centered'][ci]) > eps]
                        if vals:
                            spoke[0] += 1
                        if len(vals) >= 2:
                            spoke[1] += 1
                            spoke[2] += all(x > 0 for x in vals) or all(x < 0 for x in vals)
        if not found:
            continue
        out[sc] = {
            '1_median_abs_r': dict(centered=round(median(absr['centered']), 4) if absr['centered'] else None,
                                   raw=round(median(absr['raw']), 4) if absr['raw'] else None,
                                   criterion='>= 0.1', n=len(absr['raw'])),
            '4_no_effect_r<0': dict(value=pct(*ne), criterion='>= 70', n=ne[1]),
            '5_sequence_r>0_by_source': dict(source_success=pct(*seq[True]), n_success=seq[True][1],
                                             source_failure=pct(*seq[False]), n_failure=seq[False][1]),
            '6_overlap': dict(frac_two_or_more_speakers=pct(spoke[1], spoke[0]),
                              same_direction=pct(spoke[2], spoke[1]), n_spoken=spoke[0]),
        }
    print(json.dumps(out, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=('run', 'report'))
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--per_room', type=int, default=5)
    p.add_argument('--scoring', nargs='+', default=['label', 'token'], choices=('label', 'token'))
    p.add_argument('--W', type=int, default=2)
    p.add_argument('--eps', type=float, default=0.1)
    p.add_argument('--src', type=Path, default=SRC)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--plan', type=Path, default=ROOT / 'data/alfworld_valid_unseen_134.json')
    p.add_argument('--split', default='valid_unseen')
    p.add_argument('--eval_split', default='eval_out_of_distribution')
    args = p.parse_args()
    run(args) if args.cmd == 'run' else report(args)


if __name__ == '__main__':
    main()
