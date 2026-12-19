"""Pilot (GUIDE_TGP.md): copy each task's trial 1 of the text-game base run (runs/tg/<server>/<bench>; wmean_nomask,
or ema_nomask for the ema_* arms: launch_text.base_of) into
the pilot arms' folders (runs/tgp/<server>/<bench>/<arm tag>), byte for byte. Every pilot arm then starts trial 2
from the same trial 1 (run_text.py resumes: D, F and the skeleton of trial 1 are rebuilt from the copy).

  .venv_tg/bin/python tools/tgp_seed.py --server s5090 --bench sciworld --arms wmean_inj2,wmean_proc,wmean_proc_inj2
"""
import argparse
import filecmp
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TG = REPO / 'experiments/textgame_skill_sd'
sys.path.insert(0, str(TG))
from launch_text import ARMS, base_of, tag_of  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', required=True)
    p.add_argument('--bench', default='sciworld', choices=('jericho', 'sciworld'))
    p.add_argument('--arms', required=True)
    p.add_argument('--assign', type=Path, default=REPO / 'assign/tg.json')
    a = p.parse_args()
    arms = a.arms.split(',')
    assert all(x in ARMS and x != base_of(x) for x in arms), arms
    py = sys.executable
    plan = json.loads((TG / ('data/jericho_10.json' if a.bench == 'jericho' else 'data/sciworld_test271.json'))
                      .read_text())
    group = {t['index']: (t['game'] if a.bench == 'jericho' else t['task_name']) for t in plan['tasks']}
    tasks = [t for s in json.loads(a.assign.read_text())['servers'][a.server][a.bench]['streams'] for t in s['tasks']]
    name = lambda t: Path(group[t]) / 'results' / f'task_{t:04d}_run_01.json'  # noqa: E731
    for arm in arms:
        src_dir = TG / 'runs/tg' / a.server / a.bench / tag_of(py, a.bench, base_of(arm))
        missing = [t for t in tasks if not (src_dir / name(t)).exists()]
        assert not missing, f'{len(missing)} tasks without trial 1 in {src_dir}: {missing[:10]}'
        dst_dir = TG / 'runs/tgp' / a.server / a.bench / tag_of(py, a.bench, arm)
        copied = same = 0
        for t in tasks:
            src, dst = src_dir / name(t), dst_dir / name(t)
            if dst.exists():
                assert filecmp.cmp(src, dst, shallow=False), f'{dst} differs from {src}'
                same += 1
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
        print(f'{arm}: {copied} trial-1 files copied from {base_of(arm)}, {same} already there -> {dst_dir}')


if __name__ == '__main__':
    main()
