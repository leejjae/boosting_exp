"""One skill-SD stream (specification_skill.md): a (room, shard) pair, every flag fixed.

Protocol as experiments/alfworld_ace_sd/run_iter.py (Method 1): plan order, 5 consecutive
trials per task, seed = 42 + index*101 + trial, Qwen3-32B-AWQ, proposal T=0.7, 30 steps,
no outcome to any role. Tasks are independent (evidence table D and skill table F are
reset per task), so rooms can be sharded. After trial k: E_k = new records of trial k
-> skill writer (no outcome) -> f_k. One JSON per trial; reruns resume (D and F are
rebuilt from the saved trials).

  python experiments/alfworld_skill_sd/run_skill.py --room kitchen --port 8000 --shard 0 --shards 4 \
      --plan data/alfworld_valid_unseen_134.json --split valid_unseen --eval_split eval_out_of_distribution

boosting_exp port (imported from experiment_1, IMPORT_NOTES.md): ALFWorld/, data/ and experiments/ live in this
folder, so the path root is this folder. Added (defaults reproduce the imported runs): --task_ids (run exactly these
plan indices, any room; replaces --room/--shard), --k (candidates, cfg.top_actions), --seed_llm (seed the proposal
call with (trial seed, step)), --accum action_wmean and --mask_eps (specification_Rk_revision.md).
"""
import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE  # imported layout: ALFWorld/, data/, experiments/ are in this folder (IMPORT_NOTES.md)
for p in (ROOT, ROOT / 'ALFWorld'):
    sys.path.insert(0, str(p))

import numpy as np
import yaml
from main import build_parser
from src.env import AlfWorldEnvFactory
from src.evaluation import StateNode
from experiments.alfworld_no_feedback.agent import without_outcome
from agent_skill import ACCUM, MODES, SkillAgent
from evidence import EvidenceTable
from skills import TYPES, write_skills


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def variant_tag(a):
    tag = [a.mode, a.scoring]
    if a.mode == 'proposed' and a.accum == 'action_wmean':  # no lam / eps in the rule; threshold gates switch-off
        tag += ['wmean', f'b{a.beta:g}']
        if not a.no_mask:  # without switch-off the threshold means nothing ('nomask' below)
            tag.append(f'me{a.eps if a.mask_eps is None else a.mask_eps:g}')
    elif a.mode == 'proposed':
        tag += [a.accum, f'b{a.beta:g}', f'l{a.lam:g}', f'e{a.eps:g}']
        if a.mask_eps is not None:
            tag.append(f'me{a.mask_eps:g}')
    tag.append(f'W{a.W}')
    tag += [x for x, on in (('nomask', a.no_mask and a.mode == 'proposed'), ('nostate', a.no_state_retrieval),
                            ('fullrec', a.full_records), ('norules45', a.no_rules45),
                            ('outcome', a.with_outcome)) if on]
    tag += [f'K{a.k}'] if a.k != 3 else []
    tag += ['seed'] if a.seed_llm else []
    return '_'.join(tag)


def buffer_of(steps):
    return [(s['state_key'], s['action'], s['delta']) for s in steps]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--room', default=None, choices=('kitchen', 'living_room', 'bathroom', 'bedroom'))
    p.add_argument('--task_ids', default=None, help='comma-separated plan indices (any room), in this order')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--out', type=Path, default=ROOT / 'runs')
    p.add_argument('--plan', type=Path, default=ROOT / 'data/alfworld_valid_unseen_134.json')
    p.add_argument('--split', default='valid_unseen')
    p.add_argument('--eval_split', default='eval_out_of_distribution',
                   choices=('eval_in_distribution', 'eval_out_of_distribution'))
    p.add_argument('--limit_tasks', type=int, default=None, help='pilot: first N tasks of the room')
    p.add_argument('--trials', type=int, default=None, help='pilot: override 5 trials')
    # method (spec 5.4 defaults)
    p.add_argument('--mode', default='proposed', choices=MODES)
    p.add_argument('--scoring', default='label', choices=('label', 'token'))
    p.add_argument('--accum', default='action_ema', choices=ACCUM)
    p.add_argument('--beta', type=float, default=1.0)
    p.add_argument('--lam', type=float, default=0.5)
    p.add_argument('--eps', type=float, default=0.1)
    p.add_argument('--mask_eps', type=float, default=None,
                   help='switch-off threshold on r_j(chosen) (default: --eps); 0 = any teacher that raised it')
    p.add_argument('--k', type=int, default=3, help='candidate actions per step (cfg.top_actions)')
    p.add_argument('--seed_llm', action='store_true', help='seed the sampled proposal call with (trial seed, step)')
    p.add_argument('--W', type=int, default=2, help='follow window')
    # ablations (spec 8.2)
    p.add_argument('--no_mask', action='store_true')
    p.add_argument('--no_state_retrieval', action='store_true')
    p.add_argument('--full_records', action='store_true', help='f_k from all records of trial k, not E_k')
    p.add_argument('--no_rules45', action='store_true')
    p.add_argument('--with_outcome', action='store_true', help='analysis upper bound: outcome to the writer')
    p.add_argument('--tag', default=None, help='override the auto variant directory name')
    p.add_argument('--print_tag', action='store_true', help='print the variant directory name and exit')
    args = p.parse_args()
    if args.print_tag:
        print(args.tag or variant_tag(args))
        return
    assert (args.room is None) != (args.task_ids is None), 'give exactly one of --room, --task_ids'
    args.out = args.out.resolve()

    plan = json.loads(args.plan.read_text())
    trials = args.trials or plan['eval_repeats']
    cfg = build_parser().parse_args(['--room_type', args.room or 'kitchen'])  # room_type: cross-memory path only
    cfg.top_actions = args.k
    cfg.llm_temperature = plan['eval_temperature']
    cfg.llm_base_url = f'http://localhost:{args.port}/v1'
    tag = args.tag or variant_tag(args)
    results_of = lambda room: args.out / args.split / tag / room / 'results'
    os.environ.setdefault('ALFWORLD_DATA', str(Path.home() / '.cache/alfworld'))
    factory = AlfWorldEnvFactory(yaml.safe_load((ROOT / 'ALFWorld/configs/base_config.yaml').read_text()),
                                 split=args.eval_split)

    if args.task_ids:
        by_index = {r['index']: r for r in plan['splits'][args.split]}
        rows = [by_index[int(x)] for x in args.task_ids.split(',')][:args.limit_tasks]
    else:
        rows = [r for r in plan['splits'][args.split] if r['room_type'] == args.room][:args.limit_tasks]
        rows = rows[args.shard::args.shards]
    agent = SkillAgent(cfg, beta=args.beta, mode=args.mode, accum=args.accum, lam=args.lam, eps=args.eps,
                       scoring=args.scoring, use_mask=not args.no_mask, state_retrieval=not args.no_state_retrieval,
                       mask_eps=args.mask_eps, seed_llm=args.seed_llm)
    print(f"[{now()}] stream {tag} tasks={len(rows)} trials={trials} port={args.port}", flush=True)
    for record in rows:
        results = results_of(record['room_type'])
        paths = [results / f"task_{record['index']:04d}_run_{k:02d}.json" for k in range(1, trials + 1)]
        done = [q.exists() for q in paths]
        assert done == sorted(done, reverse=True), f"Non-contiguous trials for task {record['index']}"
        table, F = EvidenceTable(window=args.W), {}
        for k, q in enumerate(paths, 1):  # resume: rebuild D and F from saved trials
            if q.exists():
                saved = json.loads(q.read_text())
                table.add_trial(k, buffer_of(saved['steps']), full_records=args.full_records)
                F[k] = saved['skills']
        for trial, dest in enumerate(paths, 1):
            if dest.exists():
                continue
            seed = plan['seed'] + record['index'] * 101 + trial
            random.seed(seed)
            np.random.seed(seed)
            started = time.monotonic()
            env = factory.make(record, step_limit=plan['max_steps'])
            env.reveal_outcome_to_tracker = False
            try:
                observation, info = env.reset()
                goal = info['goal_text']
                agent.start_trial(trial, F, seed=seed)
                steps = []
                for i in range(plan['max_steps']):
                    node = StateNode(state=observation, goal=info['goal'], goal_text=goal, phase=info['phase'])
                    action, _ = agent.generate_action(node, info=without_outcome(info))
                    prev = observation
                    observation, _reward, done_env, info = env.step(action)
                    agent.observe(prev, observation)
                    steps.append(dict(index=i, observation=prev, action=action, next_observation=observation,
                                      inventory=info['inv'], phase=info['phase'], **agent.trace[-1]))
                    if done_env:
                        break
                success = bool(info['won'])  # reporting only; never shown to any role
            finally:
                env.close()
            new = table.add_trial(trial, buffer_of(steps), full_records=args.full_records)
            existing = [s for j in sorted(F) for s in F[j]]
            f_k, winfo = write_skills(cfg, goal, new, existing, trial, rules45=not args.no_rules45,
                                      outcome=success if args.with_outcome else None)
            F[trial] = f_k
            n_type = {t: sum(s['type'] == t for s in f_k) for t in TYPES}
            atomic(dest, dict(status='complete', method='skill_self_distillation', variant=tag, mode=args.mode,
                              scoring=args.scoring, accum=args.accum, beta=args.beta, lam=args.lam, eps=args.eps,
                              mask_eps=agent.mask_eps, k=args.k, seed_llm=args.seed_llm, W=args.W, ablations=dict(no_mask=args.no_mask, no_state_retrieval=args.no_state_retrieval,
                                                       full_records=args.full_records, no_rules45=args.no_rules45,
                                                       with_outcome=args.with_outcome),
                              target=record['room_type'], split=args.split, task_index=record['index'],
                              game_id=record['game_id'], task_type=record['task_type'], repeat=trial, seed=seed,
                              goal=goal, steps=steps, success=success, outcome=float(success),
                              counters=agent.counters, n_new_records=len(new), new_records=new,
                              skills=f_k, n_skills_by_type=n_type, n_dropped=len(winfo['dropped']),
                              writer=winfo, frac_steps_with_skill=round(
                                  agent.counters['n_steps_with_skill'] / max(1, len(steps)), 4),
                              actor_endpoint=cfg.llm_base_url, server=os.environ.get('WA_SERVER'),
                              elapsed_seconds=round(time.monotonic() - started, 3),
                              completed_utc=now()))
            print(f"COMMITTED {tag} {record['room_type']} task={record['index']} trial={trial} "
                  f"success={success} steps={len(steps)} E_k={len(new)} f_k={len(f_k)} "
                  f"dropped={len(winfo['dropped'])} skill_steps={agent.counters['n_steps_with_skill']} "
                  f"off={agent.counters['n_mask_events']} changed={agent.counters['n_teacher_changed']} "
                  f"t={time.monotonic() - started:.0f}s", flush=True)


if __name__ == '__main__':
    main()
