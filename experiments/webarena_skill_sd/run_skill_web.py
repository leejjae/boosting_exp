"""One WebArena-Lite skill-SD stream: one site on one container set (specification_skill.md).

Protocol as experiments/webarena_baselines/run.py: tasks of the site in task_id order, 5
consecutive trials each, seed = 42 + task_id*101 + trial, Qwen3-32B-AWQ, T = 0.7, at most 30
steps, same stop rules and logged-only evaluation; DB changes carry over inside the arm.
Memory is per task (as Reflexion / EvoTest): the evidence table D and the skills F are reset
at trial 1 of every task. After trial k: reactions -> details (task boilerplate removed) ->
E_k (records first seen in trial k) -> skill writer (no outcome) -> f_k.
Terminal actions (send_msg_to_user / report_infeasible) are not environment evidence and are
left out of the records. One JSON per trial; a restart resumes and rebuilds D and F.

--scope site (2026-11-28): D is shared by all tasks of the site, so E_k holds only what no earlier
task or trial recorded, and the skills of earlier tasks are given to the agent as the site
teacher (agent_web.py). D and the site skills are rebuilt from the saved trials at every task
switch, which makes a resumed stream identical to an uninterrupted one. Trial teachers stay per task.

--env_memory (specification_memory.md): D and F stay per task; the site keeps an environment ledger and the notes f_0
(experiments/env_memory.py, saved under <stream>/envmem/). After the last trial of a task, its records go into the
ledger, f_0 is re-verified and the new entries go through the deletion filter (one LLM call, same model, T = 0).
During a task f_0 is read only: all of it is given to the environment teacher q_0 (agent_web.py, j = 0). The ledger
update for a finished task runs before the next task starts, also on resume, so f_0 at each task start is the same
as in an uninterrupted stream. The stream must hold all tasks of the site in task_id order (no --task_ids split).
--env_no_filter: ablation without the deletion filter (every eligible entry is kept).

  ACTOR_URL=http://localhost:8000/v1 python experiments/webarena_skill_sd/run_skill_web.py \
      --site reddit --site_set b --no_state_retrieval --limit_tasks 1 --trials 2 --skip_restore_check
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'webarena_baselines'
sys.path.insert(0, str(BASE))
sys.path.insert(1, str(HERE))
sys.path.insert(2, str(HERE.parent))  # experiments/env_memory.py

from common import (SITE_HOST, ContextLimit, atomic, chat, configure_sites, load_plan, now, port, text_of,  # noqa: E402
                    trial_seed)
import importlib.util  # noqa: E402

# experiments/webarena_baselines/run.py by path: `import run` would find WebArena/run.py first.
_spec = importlib.util.spec_from_file_location('wa_baseline_run', BASE / 'run.py')
base = importlib.util.module_from_spec(_spec)  # Watchdog, Attempts, check_restore, render_transcript, stop_reason, log
_spec.loader.exec_module(base)

TYPES = ('present', 'no_effect', 'sequence')


def variant_tag(a):
    tag = ['skill', 'state' if not a.no_state_retrieval else 'nostate', f'K{a.k}']
    if a.mode != 'proposed':  # self-teacher / boost: no accumulation-rule / mask options
        return '_'.join(tag + [a.mode] + [t for t in option_tags(a) if not t.startswith('mask')])
    if a.accum == 'action_wmean':  # no lam / eps in the rule; the threshold only gates the switch-off
        tag += ['wmean', f'b{a.beta:g}']
        if not a.no_mask and a.mask != 'off':  # without switch-off the threshold means nothing ('nomask' below)
            tag.append(f'me{a.eps if a.mask_eps is None else a.mask_eps:g}')
    elif a.accum == 'ema':  # plain EMA (GUIDE_TM.md): no eps in the rule; the threshold only gates the switch-off
        tag += ['ema', f'b{a.beta:g}', f'l{a.lam:g}']
        if not a.no_mask and a.mask != 'off':
            tag.append(f'me{a.eps if a.mask_eps is None else a.mask_eps:g}')
    elif (a.accum, a.beta, a.lam, a.eps) != ('action_ema', 1.0, 0.5, 0.1):
        tag += [a.accum, f'b{a.beta:g}', f'l{a.lam:g}', f'e{a.eps:g}']
    if a.accum not in ('action_wmean', 'ema') and a.mask_eps is not None:
        tag.append(f'me{a.mask_eps:g}')
    if a.W != 2:
        tag.append(f'W{a.W}')
    if a.no_mask:
        tag.append('nomask')
    return '_'.join(tag + option_tags(a))


def option_tags(a):
    """Tags of the options added after the first runs (none of them set -> the original directory names)."""
    tag = []
    if a.proposals != 1:
        tag.append(f'P{a.proposals}')
    if a.max_cands:
        tag.append(f'C{a.max_cands}')
    if a.mask:
        tag.append(f'mask{a.mask}')
    if a.seed_llm:
        tag.append('seed')
    if a.terminal_evidence:
        tag.append('term')
    if a.scope != 'task':
        tag.append(a.scope)
    if a.gate != 'none':
        tag.append(f'gate{a.gate}')
    if a.env_memory:
        tag.append('envmem' + ('nf' if a.env_no_filter else ''))
    return tag


WRITER_TIMEOUT = 1200  # s per writer call (< the 1800 s stall watchdog); a long answer exceeds the 300 s default
_beat = None  # set to the stream's watchdog.beat, so each writer call counts as progress


def writer_chat(prompt):
    if _beat:
        _beat('writer call')
    from writer_json import WRITER_MAX_TOKENS  # 8192 (was 4096); 4096 again if prompt + 8192 overflow the context
    try:
        out = text_of(chat(prompt, temperature=0.0, max_tokens=WRITER_MAX_TOKENS, timeout=WRITER_TIMEOUT))
    except ContextLimit:
        out = text_of(chat(prompt, temperature=0.0, max_tokens=4096, timeout=WRITER_TIMEOUT))
    if _beat:
        _beat('writer call done')
    return out


def boost_after_trial(agent, boost, f_k, k):
    """specification_boosting.md 3.6, after trial k: evaluate the new teacher q_k on every stored event
    (no state retrieval -> all of f_k), then re-fit each key's weights, the new teacher first."""
    from concurrent.futures import ThreadPoolExecutor
    import boosting as bst
    from agent_web import centered, mentions
    events = [e for B in boost['B'].values() for e in B]
    texts = sorted({x['text'] for x in f_k})
    info = dict(k=k, n_events=len(events), n_keys=len(boost['B']), new_teacher=bool(texts), n_scored=0,
                n_overflow=0, n_gated=0)
    # loss of the previous policy pi_k (the new teacher not yet in): theorem 1's reference point
    L0 = sum(bst.loss(B, boost['w'].get(s, {}), agent.beta, agent.lam, agent.eps) for s, B in boost['B'].items())
    if texts and events:
        def one(e):
            if _beat:
                _beat('boost scoring')
            if agent.gate == 'mention' and not mentions(texts, e['shown']):
                return 'gated'  # the new teacher would not have spoken at this step
            try:
                return centered(agent.score(e['context'], e['shown'], texts), e['log_p'])
            except ContextLimit:
                return None
        with ThreadPoolExecutor(8) as ex:
            rs = list(ex.map(one, events))
        for e, r in zip(events, rs):
            if r == 'gated':
                info['n_gated'] += 1
            elif r is None:
                info['n_overflow'] += 1
            else:
                e['r'][str(k)] = r
                info['n_scored'] += 1
    gammas, wk = [], []
    for s, B in boost['B'].items():
        w = {**boost['w'].get(s, {}), str(k): 1.0} if texts else dict(boost['w'].get(s, {}))
        if texts and any(str(k) in e['r'] for e in B):
            gammas.append(bst.gamma(B, w, str(k), agent.beta, agent.lam, agent.eps))
        order = ([str(k)] if texts else []) + sorted({j for e in B for j in e['r'] if j != str(k)}, key=int, reverse=True)
        boost['w'][s] = bst.update_weights(B, w, order, agent.beta, agent.lam, agent.eps)
        if texts:
            wk.append(boost['w'][s].get(str(k), 1.0))
    info.update(L_before=L0, L_after=sum(bst.loss(B, boost['w'].get(s, {}), agent.beta, agent.lam, agent.eps)
                                         for s, B in boost['B'].items()),
                prob_sum=sum(bst.event_prob(e, boost['w'].get(s, {}), agent.beta, agent.lam, agent.eps)
                             for s, B in boost['B'].items() for e in B),
                gamma=gammas, w_new=wk,
                n_w_below_1=sum(1 for ws in boost['w'].values() for v in ws.values() if v < 1),
                n_w=sum(len(ws) for ws in boost['w'].values()))
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--site', required=True, choices=('shopping', 'shopping_admin', 'gitlab', 'reddit'))
    p.add_argument('--site_set', required=True, choices=('a', 'b', 'c'))
    p.add_argument('--out', type=Path, default=HERE / 'runs/main')
    p.add_argument('--limit_tasks', type=int, default=None)
    p.add_argument('--task_ids', type=str, default=None)
    p.add_argument('--trials', type=int, default=None)
    p.add_argument('--skip_restore_check', action='store_true')
    p.add_argument('--headful', action='store_true')
    p.add_argument('--dump_obs', action='store_true', help='smoke analysis: save normalized page lines per step')
    p.add_argument('--k', type=int, default=3)
    p.add_argument('--no_state_retrieval', action='store_true')
    p.add_argument('--mode', default='proposed', choices=('proposed', 'st_all', 'st_recent', 'boost'))
    p.add_argument('--accum', default='action_ema')
    p.add_argument('--beta', type=float, default=1.0)
    p.add_argument('--lam', type=float, default=0.5)
    p.add_argument('--eps', type=float, default=0.1)
    p.add_argument('--mask_eps', type=float, default=None,
                   help='switch-off threshold on r_j(chosen) (default: --eps); 0 = any teacher that raised it')
    p.add_argument('--W', type=int, default=2)
    p.add_argument('--no_mask', action='store_true')
    p.add_argument('--proposals', type=int, default=1, help='independent proposal calls pooled into one candidate list')
    p.add_argument('--max_cands', type=int, default=None, help='cap of the pooled list (default k * proposals, at most 9)')
    p.add_argument('--mask', default=None, choices=('state', 'action', 'off'),
                   help="switch-off unit: 'state' = whole page (original), 'action' = only the action that did not work")
    p.add_argument('--scope', default='task', choices=('task', 'site'),
                   help="'site': the evidence table is shared by all tasks of the site and the skills of earlier "
                        "tasks form one more teacher that reads the sentences keyed to the current page")
    p.add_argument('--terminal_evidence', action='store_true',
                   help='record the terminal action (the message sent and the page) as evidence; one rule-written sentence')
    p.add_argument('--seed_llm', action='store_true',
                   help='seed sampled calls with (trial seed, step, call) and show every set the set-a ports in prompts')
    p.add_argument('--gate', default='none', choices=('none', 'mention'),
                   help="'mention': a teacher speaks only if its skills name a candidate's element")
    p.add_argument('--env_memory', action='store_true',
                   help='environment memory (specification_memory.md): ledger + notes f_0 + environment teacher q_0')
    p.add_argument('--env_no_filter', action='store_true', help='with --env_memory: no deletion filter (ablation)')
    p.add_argument('--tag', default=None)
    p.add_argument('--print_tag', action='store_true', help='print the variant directory name and exit')
    args = p.parse_args()
    if args.print_tag:
        print(args.tag or variant_tag(args))
        return

    configure_sites(args.site_set)
    from env import axtree_text, final_message, reset_with_retry
    from evaluate import final_evaluation, is_write, live_check, task_config
    import webdelta as wd
    from agent_web import SkillWebAgent
    from skills_web import EvidenceTable, terminal_skill, write_skills

    tag = args.tag or variant_tag(args)
    plan = load_plan()
    restore = None if args.skip_restore_check else base.check_restore(args.site_set, tag, args.site)
    trials = args.trials or plan['trials']
    tasks = [t for t in plan['tasks'] if t['site'] == args.site]
    if args.task_ids:
        keep = {int(x) for x in args.task_ids.split(',')}
        tasks = [t for t in tasks if t['task_id'] in keep]
    tasks = tasks[:args.limit_tasks]
    if args.env_memory:
        assert args.scope == 'task' and args.mode == 'proposed', '--env_memory: --scope task, --mode proposed'
        tasks = sorted(tasks, key=lambda t: t['task_id'])  # spec 5.4: one stream per site, task number order
    stream_dir = args.out / tag / args.site
    results = stream_dir / 'results'
    pairs = [(t, k) for t in tasks for k in range(1, trials + 1)]
    paths = [results / f"task_{t['task_id']:03d}_trial_{k}.json" for t, k in pairs]
    done = [q.exists() for q in paths]
    assert done == sorted(done, reverse=True), 'Non-contiguous completed trials'

    # common random numbers across arms need identical prompts: show set b the ports of set a
    canon = ([(f'{SITE_HOST}:{port(s, args.site_set)}', f'{SITE_HOST}:{port(s, "a")}')
              for s in ('shopping', 'shopping_admin', 'gitlab', 'reddit')]
             if args.seed_llm and args.site_set != 'a' else [])
    agent = SkillWebAgent(k=args.k, beta=args.beta, accum=args.accum, lam=args.lam, eps=args.eps,
                          use_mask=not args.no_mask, state_retrieval=not args.no_state_retrieval,
                          temperature=plan['temperature'], mode=args.mode, proposals=args.proposals,
                          max_tokens=1024 if args.k <= 3 else 1536,  # room for the longer candidate list
                          max_cands=args.max_cands, mask=args.mask, seed_llm=args.seed_llm, canon=canon,
                          gate=args.gate, mask_eps=args.mask_eps)
    attempts = base.Attempts(stream_dir / 'attempts.json')
    watchdog = base.Watchdog(base.STALL_SECONDS)
    global _beat
    _beat = watchdog.beat
    base.log(f'stream {tag}/{args.site} set={args.site_set} tasks={len(tasks)} trials={len(pairs)} done={sum(done)}')

    site_boiler = wd.Boilerplate(stream_dir / 'boilerplate.json')
    site = args.scope == 'site'
    table, F, cur_task, site_skills, boost = None, {}, None, None, None
    mem, env_notes = None, None
    if args.env_memory:
        import env_memory as em
        mem = em.EnvMemory(stream_dir / 'envmem', filtering=not args.env_no_filter)

    def sync_memory(before=None):
        """Put every finished task that precedes `before` (all tasks if None) into the environment memory, in order."""
        for t0 in tasks:
            if t0['task_id'] == before:
                return
            if t0['task_id'] in mem.tasks:
                continue
            files = [results / f"task_{t0['task_id']:03d}_trial_{k}.json" for k in range(1, trials + 1)]
            if not all(q.exists() for q in files):
                return
            bufs = [json.loads(q.read_text()).get('evidence_buffer') or [] for q in files]
            watchdog.beat(f"envmem task {t0['task_id']}")
            lg = mem.update(t0['task_id'], em.wa_records(bufs), chat=writer_chat)
            base.log(f"ENVMEM {tag} {args.site} after task={t0['task_id']} pairs={lg['n_pairs']} "
                     f"eligible={lg['n_eligible']} removed={len(lg['removed'])} new={len(lg['new'])} "
                     f"kept={sum(e['verdict'] == 'keep' for e in lg['new'])} "
                     f"pending={sum(e['verdict'] == 'pending' for e in lg['new'])} f0={lg['n_f0']}")

    for (task, trial), dest in zip(pairs, paths):
        tid = task['task_id']
        if mem is not None and tid != cur_task:  # spec 3.6: the memory changes only between tasks
            sync_memory(before=tid)
            env_notes = dict(block=mem.block(), index=mem.index(), n_tasks=len(mem.tasks))
        if tid != cur_task:  # new task: fresh D and F, rebuilt from committed trials on resume
            cur_task, table, F = tid, EvidenceTable(window=args.W), {}
            boost = dict(B={}, w={})  # boosting: refutation events and weights of this task
            if site:  # one D for the site: replay the earlier tasks in order (same record ids on every rebuild)
                site_skills = []
                for t0 in tasks:
                    if t0['task_id'] == tid:
                        break
                    for k in range(1, trials + 1):
                        saved = json.loads((results / f"task_{t0['task_id']:03d}_trial_{k}.json").read_text())
                        table.add_trial(k, saved.get('evidence_buffer') or [])
                        site_skills += [dict(sk, task_id=t0['task_id']) for sk in saved.get('skills') or []]
            for k in range(1, trials + 1):
                q = results / f'task_{tid:03d}_trial_{k}.json'
                if not q.exists():
                    break
                saved = json.loads(q.read_text())
                table.add_trial(k, saved.get('evidence_buffer') or [])
                F[k] = saved.get('skills') or []
                boost = saved.get('boost_state') or boost
        if dest.exists():
            continue
        seed = trial_seed(plan, tid, trial)
        key = f'task_{tid:03d}_trial_{trial}'
        watchdog.beat(f'{key} start')
        common_fields = dict(arm=tag, variant=tag, site=args.site, site_set=args.site_set,
                             port=port(args.site, args.site_set), task_id=tid, task_type=task['task_type'],
                             eval_types=task['eval_types'], trial=trial, seed=seed, k=args.k, mode=args.mode,
                             state_retrieval=not args.no_state_retrieval, accum=args.accum, beta=args.beta,
                             lam=args.lam, eps=args.eps, mask_eps=agent.mask_eps, W=args.W, use_mask=not args.no_mask,
                             proposals=args.proposals, max_cands=agent.max_cands, mask=agent.mask,
                             seed_llm=args.seed_llm, terminal_evidence=args.terminal_evidence, scope=args.scope,
                             n_site_skills=len(site_skills or []), env_memory=args.env_memory,
                             env_filter=args.env_memory and not args.env_no_filter,
                             env_tasks_in_memory=env_notes and env_notes['n_tasks'],
                             env_f0=env_notes and sorted(em.line(e) for e in mem.f0),
                             # where the trial ran (multi-server runs; recorded only, never read by the agent)
                             server=os.environ.get('WA_SERVER'), actor_url=os.environ.get('ACTOR_URL'))
        if len(attempts.previous(key)) >= base.MAX_ATTEMPTS:
            F[trial] = []
            atomic(dest, dict(status='infra_failure', **common_fields, goal=task.get('intent'),
                              end_reason='infra_failure', n_steps=0, steps=[], success=False, outcome=0.0,
                              evaluation=None, skills=[], evidence_buffer=[], new_records=[],
                              attempts_started_utc=attempts.previous(key), completed_utc=now()))
            base.log(f'COMMITTED {tag} {args.site} task={tid} trial={trial} success=False end=infra_failure')
            continue
        attempt = attempts.start(key)
        started = time.monotonic()
        conf, cfg_path = task_config(tid)
        is_state = 'program_html' in conf['eval']['eval_types']
        env, obs, _info, reset_attempts = reset_with_retry(tid, seed, headless=not args.headful, log=base.log)
        watchdog.beat(f'{key} reset')
        steps, end_reason, live_best, live_checks = [], 'max_steps', 0.0, []
        terminal = None
        tree0 = wd.parse_tree(axtree_text(obs))
        pages = [(wd.url_path(obs.get('url', '')), tree0[0])]
        # the start page is evidence too: a record "(start page) -> page shows ..." (no action before it)
        r0 = wd.reaction('', ([], {}, ''), obs.get('url', ''), tree0, '')
        # site scope: the start page is filed under its own page key, so later tasks can retrieve it
        buffer = [dict(s=wd.state_key(obs.get('url', ''), tree0[2]) if site else 'start', a=wd.START_ACTION,
                       dkey=r0['key'], step=-1, _r=r0)]
        try:
            goal = conf['intent']
            pre = live_check(env, cfg_path) if is_state else None
            agent.start_trial(goal, trial, F, seed=seed, site_skills=site_skills, boost=boost, env_notes=env_notes)
            for i in range(plan['max_steps']):
                url_before = obs.get('url', '')
                try:
                    action, raw, meta = agent.act(obs)
                except ContextLimit as exc:
                    end_reason = 'context_limit'
                    base.log(f'context_limit task={tid} trial={trial} step={i}: {exc}')
                    break
                obs, _reward, terminated, _truncated, _info = env.step(action)
                error = obs.get('last_action_error') or ''
                react, tree = agent.observe(action, meta.get('think', ''), error, obs)
                pages.append((wd.url_path(obs.get('url', '')), tree[0]))
                tr = agent.trace[-1]
                if action.split('(', 1)[0].strip() not in wd.TERMINAL:
                    buffer.append(dict(s=tr['state_key'], a=tr['action_text'], dkey=react['key'], step=i,
                                       _r=react))
                elif args.terminal_evidence:  # kept out of the writer's batch; added by rule after it
                    terminal = dict(s=tr['state_key'], a=tr['action_text'], dkey='ended', step=i, kind='ended',
                                    detail='the attempt ended (this was the final message)', short='(attempt ended)')
                step = dict(index=i, url=url_before, action=action, think=meta.get('think', ''), raw=raw,
                            error=error, url_after=obs.get('url', ''), obs_chars=meta.get('obs_chars'),
                            obs_budget=meta.get('obs_budget'),
                            page_after=axtree_text(obs)[:base.TRANSCRIPT_OBS_CHARS], **tr)
                if is_state and is_write(action):
                    lc = live_check(env, cfg_path)
                    lc['step'] = i
                    live_checks.append(lc)
                    step['live_score'] = lc['score']
                    live_best = max(live_best, lc['score'])
                steps.append(step)
                watchdog.beat(f'{key} step {i}')
                if is_state and live_best >= 1.0:
                    end_reason = 'live_success'
                    break
                reason = base.stop_reason(action, env, terminated)
                if reason:
                    end_reason = reason
                    break
            message = final_message(env)
            final_url = env.unwrapped.page.url
            final_page = axtree_text(obs)
            watchdog.beat(f'{key} evaluation')
            evaluation = final_evaluation(env, conf, cfg_path, message, live_best)
        finally:
            watchdog.beat(f'{key} close')
            env.close()

        # reactions -> details, with the boilerplate of this trial's pages (menus, headers) removed
        boiler = site_boiler.lines(pages)
        for b in buffer:
            r = b.pop('_r')
            b['kind'], b['detail'], b['short'] = r['kind'], wd.detail(r, boiler), wd.short(r)
        watchdog.beat(f'{key} writer')
        new = table.add_trial(trial, buffer)
        existing = (site_skills or []) + [s for j in sorted(F) for s in F[j]]
        f_k, winfo = write_skills(writer_chat, goal, new, existing, trial)
        if terminal:
            rec = table.add_record(trial, terminal)
            buffer.append(terminal)  # saved with the trial, so a resume rebuilds the same record ids
            if rec:  # first time this message is sent from this page
                new = new + [rec]
                f_k = f_k + [terminal_skill(rec, message, trial)]
        F[trial] = f_k
        boost_info = boost_after_trial(agent, boost, f_k, trial) if args.mode == 'boost' else None
        if args.dump_obs:
            atomic(stream_dir / 'obs_dump' / f'{key}.json', dict(pages=[x[1] for x in pages], paths=[x[0] for x in pages],
                                                                 boilerplate=sorted(boiler)))
        transcript = base.render_transcript(goal, steps, final_url, final_page, message)
        site_boiler.update(pages)
        record = dict(
            status='complete', **common_fields, goal=goal, end_reason=end_reason, n_steps=len(steps), steps=steps,
            final_url=final_url, final_message=message, success=evaluation['success'],
            outcome=float(evaluation['success']), evaluation=evaluation,
            pre_score=pre['score'] if pre else None, pre_satisfied=(pre['score'] >= 1.0) if pre else None,
            pre_check=pre, live_checks=live_checks, transcript=transcript, counters=agent.counters,
            evidence_buffer=buffer, n_new_records=len(new), new_records=new, skills=f_k,
            n_skills_by_type={t: sum(s['type'] == t for s in f_k) for t in TYPES}, n_dropped=len(winfo['dropped']),
            writer=winfo, frac_steps_with_skill=round(agent.counters['n_steps_with_skill'] / max(1, len(steps)), 4),
            boost_info=boost_info, boost_state=boost if args.mode == 'boost' else None,
            n_boilerplate_lines=len(boiler), reset_attempts=reset_attempts, attempt=attempt, attempts_started_utc=attempts.previous(key),
            restore_record=restore and dict(restored_utc=restore.get('restored_utc'), claimed_by=restore.get('claimed_by')),
            elapsed_seconds=round(time.monotonic() - started, 1), completed_utc=now())
        atomic(dest, record)
        c = agent.counters
        base.log(f"COMMITTED {tag} {args.site} task={tid} trial={trial} success={evaluation['success']} "
                 f"end={end_reason} steps={len(steps)} pre={record['pre_score']} E_k={len(new)} f_k={len(f_k)} "
                 f"dropped={len(winfo['dropped'])} skill_steps={c['n_steps_with_skill']} teacher_calls={c['n_teacher_calls']} "
                 f"changed={c['n_teacher_changed']} off={c['n_mask_events']} invalid={c['n_invalid_candidates']} "
                 + (f"f0={len(mem.f0)} env_calls={c['n_env_calls']} env_hit={c['n_env_hit']} " if mem else '')
                 + f"t={time.monotonic() - started:.0f}s")
    if mem is not None:
        sync_memory()  # the last task too, so the saved f0 / logs cover the whole stream


if __name__ == '__main__':
    main()
