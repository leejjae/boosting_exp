#!/usr/bin/env python3
"""Build a patched copy of the upstream JitRL Jericho code (experiments/jitrl_jericho) that does not read the game's score.

    python3 tools/jitrl_sc0_patch.py <experiments/jitrl_jericho> <destination dir> <sc0 | strip | sc0n | sc0e | sc0ne>

The repo code is not changed: main.py and src/ are copied to the destination and the copy is edited. Every edit must
match exactly once, so a different upstream text stops the script instead of giving a half-patched copy.

Edits (both variants):
  1. evaluation.py   the game's step reward and running score are not passed to the agent        (0, None)
  2. jitrl_agent.py  the "Reward:" line of the actor's recent history is removed
  3. utils.py        the step scorer does not see the per-step "Reward:" line; its magnitude rule no longer refers to
                     rewards shown in the trajectory (fixed scale -10..10)
  4. env.py          the game's own score sentence ("[Your score has just gone up by five points.]") is removed from
                     every observation, with the same pattern as experiments/textgame_skill_sd/envs_text.py GAME_SCORE
sc0 and sc0n:
  5. utils.py        the step scorer does not see the episode's final score ("Final Result: FAILURE" stays)
Only sc0n (coord/BOARD.md, the comparison of 12/25):
  6. evaluation.py   upstream's hand-added command is not added: lines 116-119 append "ask technician about gate" to
                     the game's valid-action list whenever the reply mentions the technician (Library only). With
                     sc0n JitRL reads the list the game itself gives, like every other agent of the comparison.

Only sc0e (= sc0 + 7, 8) and sc0ne (= sc0n + 7, 8): no signal of the end of an episode (coord/BOARD.md, 12/27; the user: neither
side of the comparison uses one):
  7. cross_episode_memory.py  upstream sets the reward of the last step of every episode that is not a victory to -10
                     (a death and the step limit alike; lines 626-627). Not in the paper (arXiv 2601.18510 v1-v4). Removed.
  8. utils.py        the step scorer is not told "Final Result: SUCCESS / FAILURE".

Kept as upstream: the LLM step scorer itself (the agent's own reward), -10 on the last step of an episode that is not
won (sc0, strip, sc0n), retrieval, exploration, prompts.
"""
import re
import shutil
import sys
from pathlib import Path

GAME_SCORE_LINE = ("GAME_SCORE = re.compile(r'\\s*\\[?\\s*your score has (?:just )?(?:gone|went) (?:up|down)[^.\\]]*\\.?\\s*\\]?', "
                   "re.IGNORECASE)   # = experiments/textgame_skill_sd/envs_text.py\n")

EDITS = {
    'src/evaluation.py': [
        ("agent.update_game_history_reward(reward, score)",
         "agent.update_game_history_reward(0, None)   # NO_ENV_REWARD: the step reward and the score stay out of the agent"),
    ],
    'src/jitrl_agent.py': [
        ("                if entry.get('reward') is not None:\n"
         "                    recent_history += f\"Reward: {entry.get('reward', 0)}\\n\"\n", ""),
    ],
    'src/utils.py': [
        ("        score = entry.get('score', 0)\n"
         "        reward = entry.get('reward', 0)\n"
         "        trajectory_text += f\"Reward: {reward}\\n\"\n", ""),
        ("- Magnitude: Match the game's typical reward scale (calibrate based on rewards shown in trajectory)",
         "- Magnitude: from -10 (clearly harmful) to 10 (clearly valuable); no game rewards are shown, judge from the states"),
    ],
    'src/env.py': [
        ("from jericho import *\n", "import re\n" + GAME_SCORE_LINE + "from jericho import *\n"),
        ("        return ob.lower(), reward, done, info\n",
         "        return GAME_SCORE.sub('', ob or '').strip().lower(), reward, done, info"
         "   # NO_ENV_REWARD: the game's score sentence is not read\n"),
    ],
}
SC0_ONLY = {
    'src/utils.py': [
        ('Final Result: {"SUCCESS" if success else "FAILURE"}, Final Score: {final_score}\n',
         'Final Result: {"SUCCESS" if success else "FAILURE"}\n'),
    ],
}
END_OFF = {
    'src/cross_episode_memory.py': [
        ("        if not success and episode['steps']:\n"
         "            episode['steps'][-1]['reward'] = -10\n", ""),
    ],
    'src/utils.py': [
        ('Final Result: {"SUCCESS" if success else "FAILURE"}\n', ''),
    ],
}
END_PENALTY = "['reward'] = -10"
HAND_ADDED = 'ask technician about gate'
SC0N_ONLY = {
    'src/evaluation.py': [
        ("                # Add missing action for technician interaction\n"
         "                if 'technician' in ob.lower() and 'copier technician' not in ob.lower():\n"
         "                    if 'ask technician about gate' not in info['valid']:\n"
         "                        info['valid'].append('ask technician about gate')\n", ""),
    ],
}


def main():
    if len(sys.argv) != 4 or sys.argv[3] not in ('sc0', 'strip', 'sc0n', 'sc0e', 'sc0ne'):
        sys.exit(__doc__)
    src, dst, variant = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    shutil.copy(src / 'main.py', dst / 'main.py')
    shutil.copytree(src / 'src', dst / 'src', ignore=shutil.ignore_patterns('__pycache__'))
    edits = {f: list(e) for f, e in EDITS.items()}
    if variant in ('sc0', 'sc0n', 'sc0e', 'sc0ne'):
        for f, e in SC0_ONLY.items():
            edits[f] += e
    if variant in ('sc0n', 'sc0ne'):
        for f, e in SC0N_ONLY.items():
            edits[f] += e
    if variant in ('sc0e', 'sc0ne'):      # after SC0_ONLY: its edit of the "Final Result" line comes first
        for f, e in END_OFF.items():
            edits.setdefault(f, []).extend(e)
    for f, pairs in edits.items():
        text = (dst / f).read_text()
        for old, new in pairs:
            if text.count(old) != 1:
                sys.exit(f'PATCH FAILED: {f}: expected exactly one match, found {text.count(old)}: {old[:70]!r}')
            text = text.replace(old, new)
        (dst / f).write_text(text)
        compile(text, str(dst / f), 'exec')
    # the pattern must be the repo's own
    repo = (src.parent / 'textgame_skill_sd' / 'envs_text.py')
    if repo.exists():
        m = re.search(r"^GAME_SCORE = re\.compile\((.+?), re\.IGNORECASE\)", repo.read_text(), re.M)
        mine = re.search(r"^GAME_SCORE = re\.compile\((.+?), re\.IGNORECASE\)", GAME_SCORE_LINE, re.M)
        if not m or m.group(1) != mine.group(1):
            sys.exit('PATCH FAILED: GAME_SCORE differs from experiments/textgame_skill_sd/envs_text.py')
    ns = {}
    exec('import re\n' + GAME_SCORE_LINE, ns)
    probe = 'You found a red herring!\n\n[Your score has just gone up by five points.]'
    if ns['GAME_SCORE'].sub('', probe).strip().lower() != 'you found a red herring!':
        sys.exit('PATCH FAILED: the score sentence is not removed from the probe text')
    # the hand-added command: nowhere in the sc0n copy, still in the others (so the three variants differ only as documented)
    holders = sorted(str(f.relative_to(dst)) for f in dst.rglob('*.py') if HAND_ADDED in f.read_text())
    if holders != ([] if variant in ('sc0n', 'sc0ne') else ['src/evaluation.py']):
        sys.exit(f'PATCH FAILED: "{HAND_ADDED}" is in {holders} of the {variant} copy')
    # the end of an episode: no -10 and no "Final Result" in the sc0e / sc0ne copies, both still in the others
    ends = sorted(str(f.relative_to(dst)) for f in dst.rglob('*.py') if END_PENALTY in f.read_text() or 'Final Result:' in f.read_text())
    if ends != ([] if variant in ('sc0e', 'sc0ne') else ['src/cross_episode_memory.py', 'src/utils.py']):
        sys.exit(f'PATCH FAILED: the end-of-episode penalty / result line is in {ends} of the {variant} copy')
    print(f'PATCHED {variant}: {dst}')


if __name__ == '__main__':
    main()
