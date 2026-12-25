"""Score facts in the writer's own "sequence" form (diagnostic; repo code unchanged).
The repo's --score_in_skills writes one sentence per scoring step:   at <place>, <action> gives score +N.
Here the same sentence also names what was done just before at that place in that episode:
                                                                    at <place>, after <a1>, then <a2>, <action> gives score +N.
<a1>, <a2> = the last PRE world-changing actions since the agent came to that place (agent_text.score_events, the
rule the repo's --score_block already uses for one episode). One episode's own steps only: no count over episodes,
no selection of episodes, nothing computed from the size of the reward."""
from agent_text import score_events

PRE = 2


def score_skills_seq(steps):
    out, seen = [], set()
    for e in score_events(steps, False):
        k = (e['s'], e['a'], e['r'])
        if k in seen:
            continue
        seen.add(k)
        pre = e['pre'][-PRE:]
        after = ('after ' + ', then '.join(pre) + ', ') if pre else ''
        out.append(dict(key=e['s'], type='sequence', source='score', evidence=[e['step']],
                        text=f"at {e['s']}, {after}{e['a']} gives score {e['r']:+g}."))
    return out
