"""Task plans of the text-game runs (GUIDE_TG.md): experiments/textgame_skill_sd/data/{jericho_10,sciworld_test271}.json.

  .venv_tg/bin/python tools/make_textgame_plans.py [--roms /workspace/jitrl/Jericho/jericho-games]  # write both
  .venv_tg/bin/python tools/make_textgame_plans.py --check                                         # compare, no write

Jericho: the 10 games of the JitRL repository (Jericho/jericho-games), one task each (seed 42 + index * 101 + trial),
50 steps, 5 trials. ScienceWorld 1.2.3, simplification 'easy': each of the 30 task types, its first 10 test variations
(all of them where it has fewer): 271 tasks, 50 steps, 5 trials. Both: Qwen3-32B-AWQ proposal T = 0.7.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / 'experiments/textgame_skill_sd/data'
GAMES = ('balances', 'deephome', 'detective', 'library', 'ludicorp', 'pentari', 'temple', 'zork1', 'zork3', 'ztuu')
COMMON = dict(actor='Qwen/Qwen3-32B-AWQ', seed=42, max_steps=50, eval_temperature=0.7, eval_repeats=5)


def jericho(roms):
    import jericho as J
    tasks = []
    for i, g in enumerate(GAMES):
        f = Path(roms) / f'{g}.z5'
        env = J.FrotzEnv(str(f))
        tasks.append(dict(index=i, game=g, rom=f.name, sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                          max_score=env.get_max_score()))
        env.close()
    return dict(bench='jericho', description='Jericho: the 10 games of the JitRL repository, 1 task each, 5 trials',
                jericho=J.__version__ if hasattr(J, '__version__') else '3.3.1',
                rom_source='https://github.com/BYU-PCCL/z-machine-games/tree/master/jericho-game-suite',
                **COMMON, tasks=tasks)


def sciworld():
    from scienceworld import ScienceWorldEnv
    env = ScienceWorldEnv('', envStepLimit=100)
    tasks = []
    for num, name in enumerate(env.get_task_names()):
        env.load(name, 0, 'easy')
        for v in env.get_variations_test()[:10]:
            tasks.append(dict(index=len(tasks), task_name=name, task_num=num, variation=v))
    env.close()
    return dict(bench='sciworld', description='ScienceWorld 1.2.3 (easy): 30 task types x first 10 test variations, '
                'all where fewer, 5 trials', simplification='easy', **COMMON, tasks=tasks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--roms', default='/workspace/jitrl/Jericho/jericho-games')
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    sci = sciworld()
    plans = {'jericho_10.json': jericho(a.roms), f'sciworld_test{len(sci["tasks"])}.json': sci}
    bad = False
    for name, plan in plans.items():
        text = json.dumps(plan, indent=1) + '\n'
        if a.check:
            same = (DATA / name).exists() and (DATA / name).read_text() == text
            print(name, 'same' if same else 'DIFFERS')
            bad |= not same
        else:
            DATA.mkdir(parents=True, exist_ok=True)
            (DATA / name).write_text(text)
            print('wrote', name, len(plan['tasks']), 'tasks')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
