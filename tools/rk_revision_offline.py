"""Offline checks of specification_Rk_revision.md sec. 6 on logged trials (no LLM calls).

For every logged step with >= 2 candidates and at least one teacher ratio r_j, recompute R with the old rule
(action-wise EMA, lam 0.5, eps 0.1) and the revision (|r|-weighted mean), and report:
  1. how often the two rules pick a different action (argmax log p + beta R);
  2. how often teachers disagree in sign on the same candidate (what losing the teacher order could cost);
  3. at steps that did not work, how many teachers the switch-off would hit with threshold 0 vs eps.
The steps themselves come from the logged run, so 1. counts first divergences only, not what follows.

  .venv/bin/python tools/rk_revision_offline.py RUN_DIR [RUN_DIR ...]     # .../<arm> with <site>/results/*.json
"""
import glob
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / 'experiments/webarena_baselines'), str(REPO / 'experiments/webarena_skill_sd')]
from agent_web import accumulate  # noqa: E402

LAM, EPS, BETA = 0.5, 0.1, 1.0
NOT_WORKED = ('no_change', 'error')


def argmax(xs):
    return max(range(len(xs)), key=lambda i: xs[i])


def analyse(arm_dir):
    c = dict(trials=0, steps=0, multi=0, spoke=0, diff=0, ema_check=0, ema_bad=0,
             t_spoke=0, t_diff=0, cand2=0, cand2_mixed=0, cand2_eps=0, cand2_eps_mixed=0, nw_steps=0, off_eps=0, off_zero=0)
    for f in glob.glob(f'{arm_dir}/*/results/task_*_trial_*.json'):
        rec = json.load(open(f))
        c['trials'] += 1
        t_spoke = t_diff = False
        for s in rec.get('steps') or []:
            c['steps'] += 1
            lp, rs = s.get('log_p') or [], s.get('r') or {}
            if len(lp) < 2:
                continue
            c['multi'] += 1
            if not rs:
                continue
            c['spoke'] += 1
            t_spoke = True
            ratios = [(int(j), r) for j, r in sorted(rs.items(), key=lambda x: int(x[0]))]
            n = len(lp)
            R_ema = accumulate(ratios, 'action_ema', LAM, EPS, n)[0]
            R_wm = accumulate(ratios, 'action_wmean', LAM, EPS, n)[0]
            if rec.get('mode') == 'proposed' and rec.get('accum') == 'action_ema':
                c['ema_check'] += 1
                c['ema_bad'] += any(abs(x - y) > 1e-6 for x, y in zip(R_ema, s['R']))
            a_ema = argmax([p + BETA * x for p, x in zip(lp, R_ema)])
            a_wm = argmax([p + BETA * x for p, x in zip(lp, R_wm)])
            c['diff'] += a_ema != a_wm
            t_diff |= a_ema != a_wm
            for a in range(n):
                v = [r[a] for _, r in ratios if r[a] != 0.0]
                if len(v) >= 2:
                    c['cand2'] += 1
                    c['cand2_mixed'] += min(v) < 0 < max(v)
                v = [x for x in v if abs(x) > EPS]
                if len(v) >= 2:
                    c['cand2_eps'] += 1
                    c['cand2_eps_mixed'] += min(v) < 0 < max(v)
            if s.get('reaction_kind') in NOT_WORKED:
                c['nw_steps'] += 1
                ch = s['chosen']
                c['off_eps'] += sum(r[ch] > EPS for _, r in ratios)
                c['off_zero'] += sum(r[ch] > 0 for _, r in ratios)
        c['t_spoke'] += t_spoke
        c['t_diff'] += t_diff
    return c


def pct(a, b):
    return f'{100 * a / b:.1f}% ({a}/{b})' if b else 'n/a'


def main():
    for d in sys.argv[1:]:
        c = analyse(d)
        print(f'== {d}')
        print(f"  trials {c['trials']}, steps {c['steps']}, >=2 candidates {c['multi']}, with teacher ratios {c['spoke']}")
        if c['ema_check']:
            print(f"  sanity: logged R equals recomputed EMA on {c['ema_check'] - c['ema_bad']}/{c['ema_check']} steps")
        print(f"  1. choice differs (EMA vs weighted mean): {pct(c['diff'], c['spoke'])} of steps with teachers, "
              f"{pct(c['diff'], c['multi'])} of steps with >= 2 candidates; trials with >= 1 different choice "
              f"{pct(c['t_diff'], c['t_spoke'])} of trials with teachers")
        print(f"  2. sign conflict on a candidate with >= 2 teachers: {pct(c['cand2_mixed'], c['cand2'])} (r != 0), "
              f"{pct(c['cand2_eps_mixed'], c['cand2_eps'])} (|r| > eps)")
        print(f"  3. steps that did not work: {c['nw_steps']}; teachers hit by switch-off "
              f"eps={EPS}: {c['off_eps']}, eps=0: {c['off_zero']}")


if __name__ == '__main__':
    main()
