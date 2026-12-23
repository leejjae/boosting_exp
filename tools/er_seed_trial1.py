"""Trial 1 of the environment-shown-reward arms (GUIDE_ER.md): byte copies of trial 1 of the old self-teacher run
(results/st_alf__*.tar.gz; in trial 1 there is no record, so every arm has the same policy pi(a|s)). run_skill.py
resumes at trial 2 and uses only the copied `steps` (its records), not the copied `skills`.

  .venv_alf/bin/python tools/er_seed_trial1.py --server a3090 --arms alf_er_st [--penalty_c C] [--check]
"""
import argparse
import json
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ALF = REPO / 'experiments/alfworld_skill_sd'
sys.path.insert(0, str(ALF))
from launch_alf import ARMS, COMMON, tag_of  # noqa: E402,F401


def trial1_files():
    """{game: (room, bytes)} of the 134 trial-1 files."""
    out = {}
    for pack in sorted((REPO / 'results').glob('st_alf__*.tar.gz')):
        with tarfile.open(pack) as tf:
            for m in tf:
                if m.name.endswith('_run_01.json'):
                    data = tf.extractfile(m).read()
                    t = json.loads(data)['task_index']
                    assert t not in out, t
                    out[t] = (Path(m.name).parts[-3], data)
    assert len(out) == 134, len(out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', required=True)
    p.add_argument('--arms', required=True)
    p.add_argument('--penalty_c', type=float, default=None)
    p.add_argument('--out', type=Path, default=None)
    p.add_argument('--check', action='store_true', help='only compare')
    a = p.parse_args()
    out = a.out or ALF / 'runs/er' / a.server
    games = [t for s in json.loads((REPO / 'assign/er.json').read_text())['servers'][a.server]['streams'] for t in s['tasks']]
    src = trial1_files()
    for arm in a.arms.split(','):
        extra = list(dict(ARMS)[arm]) + (['--penalty_c', repr(a.penalty_c)] if arm == 'alf_er_pen' else [])
        tag = tag_of(sys.executable, extra)
        copied = same = 0
        for t in games:
            room, data = src[t]
            dst = out / 'valid_unseen' / tag / room / 'results' / f'task_{t:04d}_run_01.json'
            if dst.exists():
                assert dst.read_bytes() == data, f'{dst} differs from the shared trial 1'
                same += 1
                continue
            assert not a.check, f'{dst} missing'
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix('.tmp')
            tmp.write_bytes(data)
            tmp.replace(dst)
            copied += 1
        print(f'{arm} ({tag}): {copied} trial-1 files copied, {same} already there and identical')


if __name__ == '__main__':
    main()
