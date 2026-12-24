"""One text-game stream (GUIDE_TG.md): Jericho or ScienceWorld tasks, the skill self-teacher method of
experiments/alfworld_skill_sd/run_skill.py with the same flags and the same trial protocol:

  5 consecutive trials per task, seed = 42 + index * 101 + trial, Qwen3-32B-AWQ proposal T = 0.7, 50 steps.
  After trial k: E_k = new records of trial k (evidence.EvidenceTable) -> skill writer (no outcome; the
  benchmark's prompts/skill_writer_<bench>.txt) -> f_k. D and F are per task. One JSON per trial; reruns resume.

  .venv_tg/bin/python experiments/textgame_skill_sd/run_text.py --bench sciworld --task_ids 0,1 --port 8000 \
      --mode proposed --no_state_retrieval --k 5 --seed_llm --accum ema --no_mask

Results: <out>/<bench>/<tag>/<game or task type>/results/task_<index:04d>_run_<trial:02d>.json, where <tag> is
run_skill.variant_tag (the ALFWorld names, e.g. proposed_label_ema_b1_l0.5_W2_nomask_nostate_K5_seed).
Reported per trial: score (Jericho: game score; ScienceWorld: max(0, score)), raw_score, max_score,
norm_score = score / max_score, success (Jericho: victory; ScienceWorld: score 100).

Pilot flags (GUIDE_TGP.md, agent_text.py): --inject M, --procedure, --k_after K', --rule_noeffect (tag suffixes
_injM, _proc, _KaK', _rne).
Each trial's skeleton is saved with it and rebuilt on resume, so a pilot run can start from a copied trial 1.

--score_in_skills (tag suffix _score; tools/tgep50.sh): after the skill writer, f_k also gets one sentence per
(location, action, score change) of trial k whose step changed the game score: "at <location>, <action> gives score +N."
(type sequence, source score). The writer itself is unchanged and does not see these sentences or any score.

--facts records, --inject_records M (tag suffix _rt_irM; specification_inject_logratio.md, tools/rt.sh): no skill writer;
the teachers and the added candidates use the records of the saved steps (rebuilt on resume). A copied trial 1 keeps the
writer's f_1 in its file; it is not read.

Score options (tools/tgab.sh, agent_text.py): --score_block (tag suffix _sblk), --inject_score M (_iscM) and
--accum score_w (tag ..._scorew_b<beta>_...). Each trial saves its score events (score_events) and they are rebuilt
from the saved steps on resume, as the skeletons.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ALF = REPO / 'experiments/alfworld_skill_sd'
for p in (ALF, ALF / 'ALFWorld'):
    sys.path.insert(0, str(p))
sys.path.insert(0, str(HERE))
sys.path.append(str(REPO / 'experiments'))

import numpy as np  # noqa: E402
import record_teacher  # noqa: E402
from main import build_parser  # noqa: E402  ALFWorld/main.py: the cfg fields of the JitRL agent
from src.evaluation import StateNode  # noqa: E402
from agent_skill import ACCUM, MODES  # noqa: E402
from evidence import EvidenceTable  # noqa: E402
from skills import TYPES, write_skills  # noqa: E402
from run_skill import atomic, buffer_of, now, variant_tag  # noqa: E402
from agent_text import TextSkillAgent, rule_no_effect, score_events, score_weights, skeleton_of  # noqa: E402
from envs_text import SCORE_TEXT, buffer_with_score_text, group_of, make_env, score_text  # noqa: E402
from env_reward import RULES  # noqa: E402

PLANS = {'jericho': HERE / 'data/jericho_10.json', 'sciworld': HERE / 'data/sciworld_test271.json'}
DEFAULT_ROMS = os.environ.get('JERICHO_ROMS', '/workspace/jericho_roms')  # tools/tg.sh setup; not in git


def score_skills(steps):
    """--score_in_skills: one skill per (location, action, score change) of the trial's steps that changed the score."""
    out, seen = [], set()
    for s in steps:
        if not s.get('reward'):
            continue
        k = (s['state_key'], s['action'], s['reward'])
        if k not in seen:
            seen.add(k)
            out.append(dict(key=s['state_key'], type='sequence', source='score', evidence=[s['index']],
                            text=f"at {s['state_key']}, {s['action']} gives score {s['reward']:+g}."))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bench', required=True, choices=tuple(PLANS))
    p.add_argument('--task_ids', required=True, help='comma-separated plan indices, run in this order')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--out', type=Path, default=HERE / 'runs')
    p.add_argument('--plan', type=Path, default=None)
    p.add_argument('--roms', default=DEFAULT_ROMS, help='Jericho ROM folder (JERICHO_ROMS)')
    p.add_argument('--trials', type=int, default=None, help="smoke / pilot / episode runs: trials per task instead of the plan's eval_repeats")
    p.add_argument('--max_steps', type=int, default=None, help='pilot only: fewer steps')
    # method: the run_skill.py flags (defaults as there)
    p.add_argument('--mode', default='proposed', choices=MODES)
    p.add_argument('--scoring', default='label', choices=('label',))
    p.add_argument('--accum', default='action_ema', choices=ACCUM)
    p.add_argument('--beta', type=float, default=1.0)
    p.add_argument('--lam', type=float, default=0.5)
    p.add_argument('--eps', type=float, default=0.1)
    p.add_argument('--mask_eps', type=float, default=None)
    p.add_argument('--k', type=int, default=3)
    p.add_argument('--seed_llm', action='store_true')
    p.add_argument('--W', type=int, default=2)
    p.add_argument('--no_mask', action='store_true')
    p.add_argument('--no_state_retrieval', action='store_true')
    p.add_argument('--inject', type=int, default=0, help='pilot (1): up to M skeleton actions added to the proposals')
    p.add_argument('--procedure', action='store_true', help="pilot (2): teacher j reads trial j's skeleton")
    p.add_argument('--k_after', type=int, default=None, help="pilot control: K' proposals from trial 2 on")
    p.add_argument('--score_in_skills', action='store_true',
                   help="f_k also gets the trial's score-changing (location, action, change) as sentences (tag _score)")
    p.add_argument('--score_block', action='store_true',
                   help="every teacher also reads the earlier trials' score events and final scores (tag _sblk)")
    p.add_argument('--inject_score', type=int, default=0,
                   help='up to M actions from the earlier score events at this location added to the proposals (_iscM)')
    p.add_argument('--rule_noeffect', action='store_true', help='pilot (a): no_effect facts written by rule')
    p.add_argument('--rule', default='self_teacher', choices=RULES, help='mode records (GUIDE_ERV.md)')
    p.add_argument('--penalty_c', type=float, default=0.0)
    p.add_argument('--score_text', default='as_is', choices=SCORE_TEXT, help='GUIDE_ERSC.md (tag _sc0 / _sc1)')
    p.add_argument('--record_limit', type=int, default=None, help='characters of the record block (tag _rlN)')
    p.add_argument('--facts', default='writer', choices=('writer', 'records'), help='what the teachers read')
    p.add_argument('--inject_records', type=int, default=0, help='up to M recorded actions added to the proposals')
    p.add_argument('--tag', default=None)
    p.add_argument('--print_tag', action='store_true')
    args = p.parse_args()
    # run_skill.variant_tag reads these ALFWorld-only switches; they are off here
    args.full_records = args.no_rules45 = args.with_outcome = args.env_memory = args.env_no_filter = False
    base_tag = variant_tag(args)
    if args.accum == 'score_w':  # no lam / eps in the rule: the action_wmean name with scorew
        args.accum = 'action_wmean'
        base_tag = variant_tag(args).replace('_wmean_', '_scorew_', 1)
        args.accum = 'score_w'
    tag = args.tag or (base_tag + (f'_Ka{args.k_after}' if args.k_after else '')
                       + (f'_inj{args.inject}' if args.inject else '') + ('_proc' if args.procedure else '')
                       + ('_rne' if args.rule_noeffect else '')
                       + ('_score' if args.score_in_skills else '') + ('_sblk' if args.score_block else '')
                       + (f'_isc{args.inject_score}' if args.inject_score else '')
                       + dict(as_is='', hide='_sc0', show='_sc1')[args.score_text]
                       + (f'_rl{args.record_limit}' if args.record_limit else '')
                       + (f'_rt_ir{args.inject_records}' if args.facts == 'records' else ''))
    if args.print_tag:
        print(tag)
        return
    args.out = args.out.resolve()

    plan = json.loads((args.plan or PLANS[args.bench]).read_text())
    assert plan['bench'] == args.bench
    trials = args.trials or plan['eval_repeats']
    max_steps = args.max_steps or plan['max_steps']
    template = (HERE / f'prompts/skill_writer_{args.bench}.txt').read_text()
    cfg = build_parser().parse_args(['--room_type', 'kitchen'])  # room_type: unused (no cross memory)
    cfg.top_actions = args.k
    cfg.llm_temperature = plan['eval_temperature']
    cfg.llm_base_url = f'http://localhost:{args.port}/v1'
    by_index = {t['index']: t for t in plan['tasks']}
    rows = [by_index[int(x)] for x in args.task_ids.split(',')]
    agent = TextSkillAgent(cfg, args.bench, beta=args.beta, mode=args.mode, accum=args.accum, lam=args.lam,
                           eps=args.eps, scoring=args.scoring, use_mask=not args.no_mask,
                           state_retrieval=not args.no_state_retrieval, mask_eps=args.mask_eps,
                           seed_llm=args.seed_llm, inject=args.inject, procedure=args.procedure,
                           k_after=args.k_after, score_block=args.score_block, inject_score=args.inject_score,
                           rule=args.rule, penalty_c=args.penalty_c, facts=args.facts,
                           inject_records=args.inject_records)
    agent.record_limit = args.record_limit
    print(f"[{now()}] stream {args.bench} {tag} tasks={len(rows)} trials={trials} steps={max_steps} "
          f"port={args.port}", flush=True)
    for task in rows:
        results = args.out / args.bench / tag / group_of(plan, task) / 'results'
        paths = [results / f"task_{task['index']:04d}_run_{k:02d}.json" for k in range(1, trials + 1)]
        done = [q.exists() for q in paths]
        assert done == sorted(done, reverse=True), f"Non-contiguous trials for task {task['index']}"
        table, F, S, EV, SC, RT = EvidenceTable(window=args.W), {}, {}, {}, {}, {}
        for k, q in enumerate(paths, 1):  # resume: rebuild D, F and the skeletons from the saved trials
            if q.exists():
                saved = json.loads(q.read_text())
                same = saved.get('score_text', 'as_is') == args.score_text  # the shared trial 1 is saved as_is
                assert same or (k == 1 and args.mode == 'records'), q
                new_k = table.add_trial(k, buffer_of(saved['steps']) if same else
                                        buffer_with_score_text(saved['steps'], args.score_text))
                F[k] = [] if args.facts == 'records' else saved['skills']
                RT[k] = record_teacher.make_records(saved['steps'], saved['max_steps'])
                if args.rule_noeffect:  # also turns a copied trial 1 (writer f_1) into the rule form
                    F[k] = rule_no_effect(saved['skills'], new_k, saved['steps'], k)
                S[k] = skeleton_of(saved['steps'])
                EV[k] = score_events(saved['steps'], saved['ended'])
                SC[k] = saved['score']
        for trial, dest in enumerate(paths, 1):
            if dest.exists():
                continue
            seed = plan['seed'] + task['index'] * 101 + trial
            random.seed(seed)
            np.random.seed(seed)
            started = time.monotonic()
            env = make_env(plan, task, seed, roms=args.roms)
            try:
                observation, info = env.reset()
                observation = score_text(observation, 0, args.score_text)
                goal = info['goal_text']
                if args.mode == 'records':
                    agent.start_trial(trial, {}, seed=seed,
                                      records=[(r['key'], r['action'], r['delta']) for r in table.records])
                else:
                    agent.start_trial(trial, F, seed=seed, skeletons=S, events=EV, scores=SC,
                                      rec_trials=RT)
                steps, done_env = [], False
                for i in range(max_steps):
                    node = StateNode(state=observation, goal=None, goal_text=goal, phase=None)
                    action, _ = agent.generate_action(node, info=info)
                    prev, prev_info = observation, info
                    observation, reward, done_env, info = env.step(action)
                    observation = score_text(observation, reward, args.score_text)
                    agent.observe(prev, observation)
                    agent.after_step(prev_info, info, done_env)
                    steps.append(dict(index=i, observation=prev, action=action, next_observation=observation,
                                      inventory=prev_info['inv'], location=prev_info['look'], reward=reward,
                                      score=info['score'], **agent.trace[-1]))
                    if done_env:
                        break
            finally:
                env.close()
            score, raw_score, max_score, won = info['score'], info['raw_score'], info['max_score'], info['won']
            success = bool(won)  # reporting only; never shown to any role
            new = table.add_trial(trial, buffer_of(steps))
            existing = [s for j in sorted(F) for s in F[j] if s.get('source') != 'score']
            if args.mode == 'records' or args.facts == 'records':  # the records themselves are read, no writer
                f_k, winfo = [], dict(dropped=[])
            else:
                f_k, winfo = write_skills(cfg, goal, new, existing, trial, template=template)
            if args.score_in_skills:
                f_k = f_k + score_skills(steps)
            if args.rule_noeffect:
                winfo['writer_no_effect'] = [s['text'] for s in f_k if s['type'] == 'no_effect']
                f_k = rule_no_effect(f_k, new, steps, trial)
            F[trial] = f_k
            S[trial] = skeleton_of(steps)
            RT[trial] = record_teacher.make_records(steps, max_steps)
            EV[trial], SC[trial] = score_events(steps, done_env), score
            n_type = {t: sum(s['type'] == t for s in f_k) for t in TYPES}
            atomic(dest, dict(status='complete', method='skill_self_distillation', bench=args.bench, variant=tag,
                              mode=args.mode, scoring=args.scoring, accum=args.accum, beta=args.beta, lam=args.lam,
                              eps=args.eps, mask_eps=agent.mask_eps, k=args.k, seed_llm=args.seed_llm, W=args.W,
                              use_mask=not args.no_mask, state_retrieval=not args.no_state_retrieval,
                              ablations=dict(no_mask=args.no_mask, no_state_retrieval=args.no_state_retrieval),
                              task_index=task['index'], task=task, group=group_of(plan, task), repeat=trial,
                              seed=seed, max_steps=max_steps, goal=goal, steps=steps, ended=bool(done_env),
                              score=score, raw_score=raw_score, max_score=max_score,
                              norm_score=round(score / max_score, 6) if max_score else None,
                              success=success, outcome=float(success), counters=agent.counters,
                              n_new_records=len(new), new_records=new, skills=f_k, n_skills_by_type=n_type,
                              n_dropped=len(winfo['dropped']), writer=winfo,
                              inject=args.inject, procedure=args.procedure, k_after=args.k_after,
                              score_in_skills=args.score_in_skills, score_block=args.score_block,
                              inject_score=args.inject_score, score_events=EV[trial],
                              teacher_weights=None if agent.trial_weights is None else
                              {str(j): round(w, 6) for j, w in agent.trial_weights.items()},
                              rule_noeffect=args.rule_noeffect, rule=args.rule, penalty_c=args.penalty_c,
                              score_text=args.score_text, record_limit=args.record_limit,
                              facts=args.facts, inject_records=args.inject_records,
                              skeleton=S[trial],
                              actor_endpoint=cfg.llm_base_url, server=os.environ.get('TG_SERVER'),
                              elapsed_seconds=round(time.monotonic() - started, 3), completed_utc=now()))
            print(f"COMMITTED {args.bench} {tag} {group_of(plan, task)} task={task['index']} trial={trial} "
                  f"score={score}/{max_score} success={success} steps={len(steps)} E_k={len(new)} f_k={len(f_k)} "
                  f"teacher_calls={agent.counters['n_teacher_calls']} changed={agent.counters['n_teacher_changed']} "
                  f"offlist={agent.counters['n_offlist_candidates']} "
                  f"injected={agent.counters.get('n_injected', 0)}/{agent.counters.get('n_injected_chosen', 0)} "
                  f"score_injected={agent.counters.get('n_score_injected', 0)}/{agent.counters.get('n_score_injected_chosen', 0)} "
                  f"t={time.monotonic() - started:.0f}s", flush=True)


if __name__ == '__main__':
    main()
