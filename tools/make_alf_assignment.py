"""ALFWorld valid_unseen (134 games) over the three servers, for the R_k runs (GUIDE_Rk.md).

Unit of work: one game = 5 consecutive trials in one stream (D and F are reset per game). Every server runs the
SAME games for all four ALFWorld arms (action_ema, wmean me0, wmean me0.1, wmean nomask), so arms are compared on
the same hardware and vLLM; each stream runs its games for the arms in that order.

Cost of a game: the 5-trial minutes of the imported nostate K=3 run (experiments/alfworld_skill_sd/IMPORT_NOTES.md,
assign/alf_minutes.json), times K5_FACTOR. A server's ALFWorld share is set so that
  WA hours (the three WebArena arms, from assign/k5_proposed.json, + restores) + ALF hours
is about equal on all servers. ALF hours = sum of game costs * ARMS / (60 * CAPACITY), CAPACITY = trial-minutes
done per wall-minute, from the imported run (68.0 h of trial time in 7.3 h on a3090 with 11 streams ~ 9.3).

  python3 tools/make_alf_assignment.py            # writes assign/alf_rk.json and prints the plan
  python3 tools/make_alf_assignment.py --check    # exit 1 if the file differs from what this script makes
"""
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'assign/alf_rk.json'
MINUTES = REPO / 'assign/alf_minutes.json'
NOTES = REPO / 'experiments/alfworld_skill_sd/IMPORT_NOTES.md'
K5_FACTOR = 1.3          # K=5 proposals are longer than K=3 (assumed)
ARMS = 4                 # ALFWorld arms
LAYOUT = {  # server: streams, ports (round robin), CAPACITY, WebArena hours before ALFWorld starts
    's5090': dict(streams=12, ports=[8000], capacity=11.6, wa_hours=3 * 3.6 + 1.5),
    'a3090': dict(streams=12, ports=[8000, 8002], capacity=9.3, wa_hours=3 * 3.6 + 1.5),
    'b3090': dict(streams=12, ports=[8000, 8002], capacity=9.3, wa_hours=3 * 2.9 + 1.5),
}


def minutes():
    """index -> 5-trial minutes (nostate K=3), parsed once from IMPORT_NOTES.md into assign/alf_minutes.json."""
    if not MINUTES.exists():
        rows = re.findall(r'^\| (\d+) \| \w+ \| \w+ \| [01]{5} \| (\d+) \| [01]{5} \| \d+ \|$', NOTES.read_text(), re.M)
        assert len(rows) == 134, len(rows)
        MINUTES.write_text(json.dumps({'source': 'IMPORT_NOTES.md sec. 5, nostate K=3, 5-trial minutes',
                                       'minutes': {i: int(m) for i, m in rows}}, indent=1) + '\n')
    return {int(i): m for i, m in json.loads(MINUTES.read_text())['minutes'].items()}


def make():
    cost = {i: m * K5_FACTOR for i, m in minutes().items()}
    load = {s: 0.0 for s in LAYOUT}
    games = {s: [] for s in LAYOUT}
    hours = lambda s, extra=0.0: LAYOUT[s]['wa_hours'] + ARMS * (load[s] + extra) / 60 / LAYOUT[s]['capacity']
    for i in sorted(cost, key=lambda i: (-cost[i], i)):  # longest first, to the server that would finish first
        s = min(LAYOUT, key=lambda s: (hours(s, cost[i]), s))
        games[s].append(i)
        load[s] += cost[i]
    plan = {'description': __doc__.split('\n')[0], 'k5_factor': K5_FACTOR, 'servers': {}}
    for s, lay in LAYOUT.items():
        streams = [[] for _ in range(lay['streams'])]
        sload = [0.0] * lay['streams']
        for i in sorted(games[s], key=lambda i: (-cost[i], i)):
            b = min(range(lay['streams']), key=lambda b: (sload[b], b))
            streams[b].append(i)
            sload[b] += cost[i]
        plan['servers'][s] = dict(
            n_games=len(games[s]), wa_hours=lay['wa_hours'], capacity=lay['capacity'],
            est_alf_hours=round(ARMS * load[s] / 60 / lay['capacity'], 1),
            est_total_hours=round(hours(s), 1),
            streams=[dict(port=lay['ports'][b % len(lay['ports'])], tasks=t) for b, t in enumerate(streams)])
    return plan


def main():
    plan = make()
    text = json.dumps(plan, indent=1) + '\n'
    if '--check' in sys.argv:
        sys.exit(0 if OUT.exists() and OUT.read_text() == text else 1)
    OUT.write_text(text)
    for s, d in plan['servers'].items():
        print(f"{s}: {d['n_games']} games, {len(d['streams'])} streams, WA {d['wa_hours']} h + ALF ~{d['est_alf_hours']} h"
              f" = ~{d['est_total_hours']} h")
    assert sorted(i for d in plan['servers'].values() for st in d['streams'] for i in st['tasks']) == list(range(134))


if __name__ == '__main__':
    main()
