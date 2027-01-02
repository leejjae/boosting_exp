"""Diagnostic, not an arm of any guide. Repo code is used unchanged; one method of the agent is replaced at run time.
Nothing here computes anything from rewards: the score change of a step is written as a plain fact of that episode
(the repo's --score_in_skills), and every fact is shown with its place and the known way to that place from the
current one. The way comes from the moves of the earlier episodes' skeletons (state, action) -> state, which the
agent already holds; it is the same for every fact, score or not.

  self-teacher j   reads the facts of episode j only (as the method), each line as
                   - [<place>: <a1>, then <a2> from here] <fact>        (up to ROUTE_MAX moves; else - [<place>] <fact>)
  aggregation      --accum action_mean (uniform mean over the self-teachers, the repo's rule), beta 1.5
  candidates       pi_1's K=5 proposals only (no injection)

  jr_rel.py <out_dir> <port> <task id> <variant> [run_text flags ...]
  variant: score     the two existing flags only (--accum action_mean --score_in_skills); nothing is replaced
           rel       as score, with the place and the way shown on every fact
           rel_ema   as rel with the method's EMA (lam 0.5)
           relseq    as rel, and a score fact also names the last two world-changing actions done before it at that
                     place in that episode (jr_seq.py): "after <a1>, then <a2>, <action> here gives score +N."
           relp2 / relseqp2   as rel / relseq, and the self-teacher also proposes: after pi_1's K proposals the same
                     model is asked once more, with pi_1's own proposal prompt plus one block, for 2 options; the new ones
                     join the candidates and are scored like the others (log p, self-teachers, argmax). The block =
                     the facts of all earlier episodes observed at the current place or one known move away (JR_PD,
                     default 1), written exactly as above. No rule picks an action: the model reads and proposes.
           reld / reldp2     as rel / relp2, and a fact whose own action has already been taken at its place in the
                     CURRENT attempt is marked "(already done in this attempt)". The action of a fact = the scoring
                     action of a score fact; for a writer fact, the action of its evidence record or of that record's
                     follow-up steps that the sentence names last (none named: never marked). "already taken" = the
                     agent's own list of this episode's (place, action) pairs. No reward is involved.
           relx / relxp2     as reld / reldp2, but such a fact is left out of the block instead of being marked (a
                     self-teacher whose facts are all used is skipped at that step, as one with no fact).
           relc / relcp2     as rel / relp2 (blocks unchanged), and no self-teacher can promote an action that was
                     already taken at this place in the current attempt: its reward for such a candidate is capped
                     at 0 (r <- min(r, 0)) before the aggregation. It can still speak against it; pi_1's log p is
                     untouched. The uncapped rewards are saved per step as `r_raw`.
           relk / relkp2     as relc / relcp2, but the cap applies only to an action that left the agent at the same
                     place when it was taken (the place key did not change). A move that was already made once can
                     still be promoted, so a known way can be walked again.
           rels / relsp2     as relk / relkp2, but "already taken" is judged per situation, not per place: the cap
                     holds only while the place, its description (look) and the inventory are the ones the action was
                     taken in. When something there changes, the action can be promoted again (a retry after its
                     precondition is met).
           relm / relmp2     as rel / relp2 with the method's own mask switched back on (spec 3.5, the repo's code:
                     run without --no_mask). When the executed action changes nothing, every self-teacher that spoke
                     for it is silent at that place for the rest of the attempt. Nothing new is added here.
JR_EXACT=1: exact place keys. The repo's place key in Jericho is the engine's room NAME, and several rooms can share a
name (zork1: Forest x4, Clearing x2; zork3: LShadow x8). With JR_EXACT the key of a step is "<name> #<room number>"
(the engine's own room object), and a fact is filed under the place where its content holds (jr_place.py): the fact
is attributed to the step of its own record that it is about (the step whose action it names, else the step whose
reply it restates), and filed under the place where that action was taken (no_effect, sequence) or the place that
step reached (present: after a move the reply describes the room that was entered). The memory of a prepared
directory is converted the same way by jr_exact_prep.py.
JR_DROP=1: with any variant, the facts whose own action has already been taken at their place in the CURRENT attempt
are left out of every block (the rule of relx); with JR_EXACT the action of a fact is the one jr_place.py found.
JR_DROP=2: the same, but a score fact ("<action> here gives score +N") is used up only when the current attempt has already got
that score change at that place - the test the repo already keeps for --inject_score (agent_text.done_scored: "none for a
(location, change) this trial already got").  An action tried before its precondition was met (library: "examine printers" while
the technician is still there) no longer removes the fact for the rest of the attempt; the same event under another wording
("give card id" / "give attendant card") is used up together.
JR_DESC=1 (with JR_PLACE): the place key is the room name plus a 3-character tag of the first eight words of the room's
description (the second line of the look text), "<name> #<tag>".  Rooms that share a name but not a description (zork1: the two
Clearings, three of the four Forests) get keys of their own, so the ways are computed on the right graph; rooms that read the
same stay one place.  Everything in the key is in the game's text (the room number of JR_EXACT is not).  In the dark or after
the game is over the look text has no description: the key of the same room is kept.
JR_VISIT=1 (with JR_DROP=2): a fact filed at another place is written in a block (with its way) only if the agent has not been
at that place yet in the current attempt, or it states a score the attempt has not got yet.  The facts of the current place are
untouched.  Why: about a fifth of all zork1 steps are moves, backed by the memory, back into a place already visited in the
attempt, and none of them was followed by a score there (57 of 294 steps in a stream stuck at 5 points, 428 of 2285 in the base
run; k65_returns.py); in library 14 of 60 such returns did score (the printout brought back), all for a score not got yet.
JR_VISIT=2 ("a way leads to a score"): a fact filed at another place is written (with its way) only if it states a score the
attempt has not got yet; the other facts of a place speak only once the agent is there.  Why: every attempt that strays into a
new place adds facts about it, and from then on their holders show the way there in every later attempt (fs_v6_fix zork1
episode 7 = 15: "east" at the Clearing behind the house, R +3.8 from two self-teachers that hold facts of Canyon View, against
"west" to the window score; 25 steps in the canyon).  Executed moves backed only by ways to facts without a score: 4-7% of the
steps, followed by a score within 6 steps 30% of the time in zork1 (ways to a score 45-67%, steps nobody spoke about 27-32%;
k79_scoreways.py).  Meant to be used with a longer JR_ROUTE_MAX: the near facts no longer serve as stepping stones.
JR_INF=1: with any variant, a self-teacher speaks only about the candidates its own block says something about at the
current place: a candidate that a fact filed under the current place names (whole phrase), or the first move of a way
shown on a fact filed elsewhere. For every other candidate its reward is 0, which the repo's action_mean already
treats as silence (|r| <= eps), so the mean of an action is taken over the self-teachers that hold evidence about it.
A self-teacher that names no candidate is not called at that step. Nothing is computed from rewards; pi_1's log p
is untouched. The unmasked rewards are saved per step as `r_full`. JR_INF=2: facts filed here only (no ways).
JR_INF=3: the place-free form of the same rule (the one that needs no place key, so it carries over to benchmarks whose
facts are not filed by place): a self-teacher speaks about a candidate if one fact of its block, filed under any place,
holds every content word of the candidate (words of 3+ letters outside a short stop list), or the candidate is the
first move of a shown way.
JR_NOMOVE=1: with any variant, a writer fact that only says where a move leads ("after x, north leads to <place>") is
not written as a line of its own, in the self-teachers' blocks and in the proposer's block. The move is still
written as the way on the facts of the place it leads to, so a move is named together with what was observed there.
A move fact = a `sequence` fact of the writer whose own (place, action) is a move of that episode's skeleton.
JR_PVERB=1 (p2 variants): a self-teacher proposal is kept only if the proposer's own block says something about it at
the current place (a fact filed here names it, or it is the first move of a shown way) - the test of JR_INF - and
the proposer is told to write an action taken from a fact exactly as the fact writes it. A proposal the memory holds
no evidence for (a rewording, an invention) does not join the candidates.
JR_FRONT=2: the same, but the trigger is a repeat inside the CURRENT attempt only (an action that an earlier attempt took here
and that this attempt takes for the first time is left alone); the frontier itself is still what no attempt has tried here.
JR_DELTA=1: the repo records a step as "(no change)" when the game's reply equals the previous reply ("Taken." after "Taken."),
although the look / inventory probe shows that it worked; rule-written no_effect facts about such steps are false ("take sword
here gives no change").  Here such a step keeps its reply as the change.
JR_PLACE=1: the fact-placement rule of jr_place.py with the repo's place keys (room names): a writer fact is filed under the
place where the step it is about was taken (the repo files it under the place of its record's first step).  JR_EXACT=1 is
this rule plus room numbers in the keys.
JR_XPRI=1: the upstream JitRL exploration-priority sentence is appended to the actor system prompt (prompt only).
JR_FRONT=1: exploration without rewards.  A "frontier" candidate is a command that has moved the agent somewhere before
(in an earlier attempt or earlier in this one) and that has not yet been taken at the current place, in any attempt.
When the action the method is about to take (argmax log p + beta R) has already been taken at this place before and no
self-teacher backs it (R <= eps), and a frontier candidate that no self-teacher speaks against (R >= -eps) is among the
candidates, the best frontier candidate is taken instead.  Where the memory backs the choice, or the choice is itself
new at this place, nothing changes.  Each (place, command) pair is a frontier once in the whole run.  Saved per step
as `front` (the action it replaced, the one taken, the score gap).
JR_RAW=1 (with JR_INF): r_j = log q_j - log p, not centered.  Under the gate a self-teacher's 0 means "no evidence,
the prior stays", so the reference of the named candidates is the prior too, not the median candidate.  With the
median reference a self-teacher that is only less sure than pi_1 (p 0.99 -> q 0.66 on pi_1's first choice) lifts the
median by several nats: the first choice gets r -4 and is dropped for a candidate nobody backs, and a named candidate
the self-teacher gives 0.6 can still lose to an unnamed first choice (k67_ceiling.py).
JR_SAME=1 (with JR_DROP and a cap variant): "used up" is decided by the reply, not by the try.  The world is not
deterministic (a fight), and an action can fail for a state the agent has since changed.
  - a fact (not a score fact) is used up when its action, taken at its place in this attempt, returned the reply the
    fact was written from (first sentence); a try that returned something else leaves the fact in the blocks;
  - an action that left the agent in place may not be promoted again in that situation once its reply was the one the
    memory first recorded for it at this place, or one it already gave in this situation in this attempt.  A reply
    that is new both ways allows one more try.
zork1: 31 of 32 troll kills in the streams came at the first blow and only 8 of 159 attempts struck twice; attacking
until someone is dead kills the troll in 43 of 52 engine runs (k69_troll.py).
JR_ROUTE_MAX=n: ways of up to n moves are written on the facts (default 3).  With 3, a place four moves from every
open fact leaves all self-teachers silent (zork1 fs_v5_fix ep 5: 26 steps of pi_1's own canary / nest loop up a tree,
the house five moves away).  Whole ways of 4+ moves seldom work as typed (k66_ways.py --len: 30% at 4, 5% at 5:
a closed window, a trap door), but only the first move is used and the way is recomputed at every step.
JR_SFIRST=1: a score fact is kept by the self-teacher of the attempt that FIRST recorded it (place, action, score
change), as every other fact is (facts are written from the records first seen in an attempt).  The repo's
--score_in_skills writes the score facts of an attempt from all of its scoring steps, so every attempt that earns a
known score again adds one more self-teacher that holds "<action> here gives score +N" and nothing else about that
place: the facts about what had to be done first (take the lantern, take the sword) stay with the first one.  The
mean over the speaking self-teachers is then led by the ones without the context, more of them after each attempt
(zork1 fs_v4_fix: episodes 2-6 prepare in the living room and go down, episodes 7-9 go down at once, without lantern
or sword, and die: 30 30 30).  With the flag the repeated score facts are left out of the blocks; nothing else changes.
JR_SFIRST=2: the copies are left out only AT the place of the score fact; from elsewhere they still show the way to it.
Why: with all copies out (=1) each self-teacher pulls toward the scores it recorded first and votes against the way of the
others (library fs_v8_fix ep 4 = 13 against 22: at Ground Floor Stacks "north" gets +2.5 from self-teacher 1 and -1.3 from
self-teacher 2; with the copies all three say +5.6 .. +5.9).  A copy knows THAT a score waits at a place; only the attempt
that first recorded it knows what had to be done there.
JR_LOCAL=1 (with JR_INF=1): a candidate that is the own action of a fact some self-teacher holds AT the current place is
spoken of by the holders of such facts only; the others (for whom it is the first move of a way, or the action of a copy)
are silent about it.  "down" in the zork1 living room is the scoring action there AND the first move of the way to every
later score, so with the copies gone at that place the way still pushed it before the lantern was taken; the self-teacher
that recorded the living room says "not yet" (r -0.8 .. -4.1) and is outvoted.  Open loop on fs_v4_fix zork1
(k76_sfirst.py --mode 2 --local): the three drift steps of episodes 7-9 become take lantern / turn on lantern / take lantern.
JR_SREC=1 (with JR_INF=1 and JR_DROP=2; "only what leads to a score recommends"): at a place where no score is open (no score
fact filed there that the attempt has not got yet, in anybody's memory) a self-teacher's reward on a candidate is capped at 0
unless the candidate is the first move of a way to an open score; it can still LOWER any candidate its block names.  At a place
where a score is open every fact filed there speaks as before (what was done there before the score: the preparation).
Why: executed actions backed only by a fact that states no score, at a place with no open score, are 13-18% of the zork1 steps
and 24% of the zork3 steps and are followed by a score within 6 steps 0-11% / 25% of the time (steps nobody spoke about: 17-29% /
32%); where a score is open the same kind of fact is followed by a score 78-80% (k79_scoreways.py).  Silencing those facts
altogether would also remove what they dissuade from (library "talk to reference librarian" R -10, zork3 "play figure";
k82_scoregate.py), hence a cap and not a silence.  THIS RULE READS WHERE THE SCORES ARE: the user's call.
JR_ENDCAP=1 (with JR_INF=1): when the GAME ended an attempt before the step limit, the facts written from its last 3 steps (the
step that ended it and the two before: the writer's window) stay in the block but do not open the gate upward: a candidate
that only such facts name gets min(r, 0).  Score facts are not touched.  Why: the writer reads the text after a death as the
result of the action ("after take axe, throw water at troll leads to Forest."), and the holder then replays what was done
right before dying: fs_v6_fix / fs_v10_fix / fs_v11_fix zork1 died at the troll in 3 of 4 visits by "throw water at troll"
(lp -6.2 .. -6.4, R +6.2 from that one holder; pi_1's first choice "hit troll with sword" lp -0.0); zork3: 61 such facts, raised
at 213 steps, executed 50 times in 254 steps (take lantern, put down sword, north ... during the fight).  Uses the environment's
end signal, no score.  In a benchmark where the environment ends an attempt on SUCCESS this must read "ended without success".
The score fact of the step that ENDED the attempt ("at Troll, give troll sack gives score -10.") is an end fact too: it stays
in the block of its holder and can lower, it cannot raise, no way is shown to it from elsewhere (JR_VISIT) and it does not make
its place a place with an open score (JR_SREC).  Why: its holder raised that very action in 9 of 14 later meetings (mean r +0.32:
give troll sack lp -4.2 r +4.0 executed -> -10 again in fs_v10_fix ep 7; Cellar north r +3.9 / +4.0 / +2.6), i.e. a line that
names an action reads as a recommendation whatever score it states; and under JR_VISIT=2 the -10 would be a "score not got yet"
that every way leads to.  Which fact it is comes from the end signal (step index = last step of an ended attempt), not from
the sign of the score; zork1: all 21 negative score events of 70 episodes are such steps and no positive one is.
JR_ALIAS=1: fix of the way matching.  The way to a place was written with the alphabetically first wording of each move, and
only that wording counted as "the first move of a way" (speaks_of, JR_SREC).  fs_v15s1_fix library: "go west" was recorded once
(attempt 9) beside "west" (11 times); from attempt 10 on nobody could raise pi_1's "west" at the Lobby (R +0.0 at 18 of 18
offers, r before the gate up to +2.5) and the agent stayed in the Lobby: 18 and 6 points.  With JR_ALIAS every wording
recorded for the same place -> place move counts, and the way is written with the most used one.
JR_NOEFFC=1: a rule-written "x here gives no change" fact is not shown (to anybody) when a saved step of any earlier attempt
has the same action at the same place changing the world, the score or the place.  Why: one missed blow writes "hit troll
with sword here gives no change" (worked 5 of 6 times in fs_v15_fix, 11 of 16 in fs_v15x_fix) and its holder then lowers
pi_1's right first choice at every later arrival: R < -0.5 (typically -5 .. -10) on "hit troll with sword" at 22 of 44
arrivals of the SREC / ENDCAP streams, the blow not taken in 18 of them, nearly all deaths - the 25 / 30 plateau of zork1.
Same pattern: zork3 "hit figure with sword gives no change" (worked 16 of 36; holders lowered such actions 79 times, 25 on
pi_1's first choice), library "give reference printout gives no change" (worked 12 of 16; the +2 action).  No reward is read:
it is a consistency test of the memory against itself.
JR_ENDCAP=2: the window is the attempt's whole LAST STAY at the place where the game ended it (at least 3 steps), and a fact
belongs to it by the step it is ABOUT ((place, action) taken in that stay).  JR_ENDCAP=1 tests the step of the fact's
evidence record, but a writer fact's evidence is the record whose follow-ups hold the step, up to 2 steps earlier, so
"after give troll garlic, the troll ... eats it" (step 17 of 20, evidence record step 15) was missed: its holder pushed give
troll garlic (lp -3.9, r +3.8) and open sack (lp -5.2, r +4.6; step 16) at the troll in fs_v15_fix ep 13 / 20, both deaths.
JR_NTH=1 (with JR_DROP=2): two different score events can have the same (place, score change) (zork3: the +1 that
comes when the figure appears and the +1 of the first wound, both in one Land of Shadow room), and JR_DROP=2 then takes
both score facts out of the blocks as soon as the first of them has come.  With the flag a score fact carries its rank
among the score events of that (place, score change) in the attempt that recorded it, and it is used up when the
current attempt has got at least that many of them.  One event under two wordings is still used up together.
JR_END=1: the step that ended an earlier attempt (the environment's end signal, not the step limit) is written as one
more fact of that attempt, by rule, in the form of the score facts: "<action> here gives game over."  No score is used.
JR_DEBUG=1 prints one block. JR_POOL_MAX=n limits the proposer's block to n facts (nearest first, then latest episode). JR_STRICT=1 shows the valid-action list with the upstream JitRL wording (jr_pi1.py)."""
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]    # experiments/textgame_skill_sd
sys.path.insert(0, str(HERE))
out, port, ids, variant, extra = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
assert variant in ('score', 'rel', 'rel_ema', 'relseq', 'relp2', 'relseqp2', 'reld', 'reldp2', 'relx', 'relxp2', 'relc', 'relcp2', 'relk', 'relkp2', 'rels', 'relsp2', 'relm', 'relmp2'), variant
SCAP = variant.startswith('rels')
KCAP = variant.startswith('relk') or SCAP
CAP = variant.startswith('relc') or KCAP
DONE = variant.startswith('reld')
DROP = variant.startswith('relx') or bool(os.environ.get('JR_DROP'))   # JR_DROP=1: the rule of relx with any other variant
DROP2 = os.environ.get('JR_DROP') == '2'   # a score fact is used up when its score came in this attempt, not when its action was merely tried
VISIT = int(os.environ.get('JR_VISIT') or 0)   # 1: facts of a place already visited in this attempt are not shown from elsewhere (except an open score fact); 2: from elsewhere only open score facts are shown
RAW = bool(os.environ.get('JR_RAW'))        # r = log q - log p without centering: 0 = the prior (what a silent self-teacher leaves)
SAME = bool(os.environ.get('JR_SAME'))      # a fact / an in-place action is used up by the REPLY (remembered, or given twice), not by the try
SFIRST = int(os.environ.get('JR_SFIRST', '0'))  # 1: a score fact stays with the self-teacher of the attempt that first recorded it; 2: its copies still guide the WAY to its place
NTH = bool(os.environ.get('JR_NTH'))        # the n-th (place, score change) of an attempt uses up the facts of the n-th such event only
LOCAL = bool(os.environ.get('JR_LOCAL'))    # a candidate that a fact filed HERE is about is spoken of by the holders of such facts only
ALIAS = bool(os.environ.get('JR_ALIAS'))    # several wordings of one move (place -> place) are one move in the ways
NOEFFC = bool(os.environ.get('JR_NOEFFC'))  # a no_effect fact is not shown when the same (place, action) had an effect in a saved step
WORKED = set()   # JR_NOEFFC: (place, action) pairs that changed the world, the score or the place in a step of an earlier attempt
SREC = bool(os.environ.get('JR_SREC'))      # a fact that states no score can raise a candidate only at a place where a score is still open
ENDCAP = int(os.environ.get('JR_ENDCAP') or 0)  # 1: the last 3 steps of an attempt the game ended; 2: its whole last stay at the place where it ended (facts can lower, not raise)
NOSCORE = bool(os.environ.get('JR_NOSCORE'))   # nothing of the game's score reaches the agent (see below)
NOMEM = bool(os.environ.get('JR_NOMEM'))       # every attempt is run without any memory (control)
SEED_ADD = int(os.environ.get('JR_SEED_ADD') or 0)   # replicate streams: every LLM seed of the stream is shifted by this
BASEM = os.environ.get('JR_BASE') or ''        # a baseline method steers pi_1 through one text in its system prompt (jr_base.py)
JST = bool(os.environ.get('JR_JST'))           # pi_1's state text s_t is upstream JitRL's (pilot/jr_jst.py; see above the agent class)
assert not VISIT or DROP2 or (NOSCORE and VISIT == 1 and DROP), 'JR_VISIT needs JR_DROP=2 (without score facts: JR_VISIT=1 with JR_DROP=1)'
assert not NTH or DROP2, 'JR_NTH refines JR_DROP=2'
assert not LOCAL or os.environ.get('JR_INF') == '1', 'JR_LOCAL is a rule of the evidence gate (JR_INF=1)'
assert not SREC or (os.environ.get('JR_INF') == '1' and DROP2), 'JR_SREC is a rule of the evidence gate (JR_INF=1) and reads the open scores (JR_DROP=2)'
assert not ENDCAP or os.environ.get('JR_INF') == '1', 'JR_ENDCAP is a rule of the evidence gate (JR_INF=1)'
PM = 2 if variant.endswith('p2') else 0
# JR_STALL=1 (12/25): the matched self-teacher baseline ("one self-teacher reads the memory at once and chooses").  Everything
# that decides WHAT is written stays as in the design it is run with (places, ways, what is used up, the self-teacher's two
# proposals, the prompt), so the candidates and the facts are those of that design.  The choice changes: ONE scoring call reads
# one block = the facts every self-teacher would be shown at this step, each line once, at most JR_POOL_MAX of them (nearest
# place first, then latest episode: the proposer block's own order), and the action taken is argmax log q (run with beta 1,
# eps 0: log p + (log q - log p)).  Nothing that works on a self-teacher's reward applies: no evidence gate, no cap, no
# JR_LOCAL / JR_SREC / JR_ENDCAP / JR_FRONT.
STALL = bool(os.environ.get('JR_STALL'))
# JR_NOSCORE=1 (12/25): nothing of the game's score reaches the agent (the protocol of GUIDE_JSC0.md / GUIDE_ERSC.md case sc0).
#   - no score facts (--score_in_skills is not passed), so the switches that read them cannot be on (JR_DROP=2, JR_SFIRST,
#     JR_NTH, JR_SREC, JR_VISIT=2);
#   - the game's own score message ("[Your score has just gone up by five points.]", library) is removed from every reply
#     before anything reads it (pi_1, the self-teachers, the fact writer): the pattern of envs_text.GAME_SCORE on origin;
#   - the consistency test of JR_NOEFFC no longer counts "the score changed" as "the action did something".
# The score is still saved per step and per episode for the report.  The environment's end of the attempt is still seen
# (JR_ENDCAP), as upstream JitRL sc0 keeps its -10 on the last step of an episode that was not won.
assert not NOSCORE or not (DROP2 or SFIRST or NTH or SREC or VISIT == 2), 'JR_NOSCORE: a switch that reads the score facts is on'
# JR_NOMEM=1 (12/25): the control of a run.  Every attempt starts with no memory at all (no facts, no moves, no records of earlier
# attempts), so each one is pi_1 alone under the same flags and prompt, with the LLM seed of its own episode index.
PD = int(os.environ.get('JR_PD', '1'))
POOL_MAX = int(os.environ.get('JR_POOL_MAX', '0'))   # proposer block: at most this many facts (nearest place first, then latest episode); 0 = all
MASK = variant.startswith('relm')
NOMOVE = bool(os.environ.get('JR_NOMOVE'))
PVERB = bool(os.environ.get('JR_PVERB'))
END = bool(os.environ.get('JR_END'))
DELTA = bool(os.environ.get('JR_DELTA'))
FRONT = int(os.environ.get('JR_FRONT', '0'))   # 1: the action about to be taken was taken at this place before (any attempt); 2: in this attempt
CUR = {}     # JR_FRONT: the step being decided (agent, candidates, place, log p), for the accumulate wrapper
TERMS = []   # one entry per trial in the order run_text rebuilds / runs them: (place, action) of the step that ended it, or None
ENDS = []    # JR_ENDCAP: one entry per trial in the same order: (did the game end it, number of steps)
END_WINDOW = 3   # the step that ended the attempt and the two before it (the writer's follow-up window W = 2)
VERB_NOTE = ' An action taken from a fact must be written exactly as the fact writes it.'
INF = int(os.environ.get('JR_INF', '0'))   # 1: evidence-based silence (facts here + first move of a shown way); 2: facts here only; 3: place-free word cover + ways
assert not RAW or INF, 'JR_RAW needs JR_INF (the gate gives the 0 its meaning)'
# JR_F=<kind> (12/25, coord/BOARD.md section 5): what a self-teacher reads is written by rule from the records of its own attempt
# (f_build.py: rec = F2, recend = F4, recfront = F6, recall = F4 + F6) instead of by the fact writer.  No LLM writes anything
# (run_text --facts records: the writer is not called) and no score is read.  Only the formula chooses: r_j = log q_j - log p,
# exactly 0 for a candidate that block j does not name, action = argmax [log p + beta * aggregate(r)].  The self-teacher's own
# two options (a ...p2 variant) are proposed from the one block of all attempts within JR_PD moves and kept only if that block
# names them here; JR_STALL reads the one block of all attempts and takes argmax log q.
FKIND = os.environ.get('JR_F', '')
F_LOG = []       # JR_F: one entry per trial in the order run_text rebuilds / runs them: (did the game end it, its saved steps)
F_VERB_NOTE = ' An action taken from a record must be written exactly as the record writes it.'
# JR_GATE=<saved episode file> (offline gate, pilot/gate.py): this attempt is not played, it is REPLAYED: at every step the
# saved candidates are scored again (log p, and log q_j for every block kind of JR_GATE_F), every candidate is tried on a copy of
# the game state to see what the environment does with it (never shown to anybody: the label of the analysis), one line per
# step goes to JR_GATE_OUT, and the saved action is taken.  JR_GATE_EVERY=n scores every n-th step only.
GATE = os.environ.get('JR_GATE')
# JR_WUNI=1 (12/26, with --accum score_w): every self-teacher has weight 1, so R[a] = the mean of r_j[a] over the self-teachers
# that have a block at this step, a self-teacher that is silent about a counted as r_j[a] = 0 (the formula read literally:
# "silent = pi_theta").  The repo's action_mean leaves the silent ones out of the mean.  No score is read for the weights.
WUNI = bool(os.environ.get('JR_WUNI'))
# JR_KAPPA=k (12/31, with JR_WUNI=1 and --accum score_w; one self-teacher per attempt): the count-aware mean.  With n self-teachers
# that have a block at this step, R[a] = sum_j r_j[a] / (n + k) in place of sum_j r_j[a] / n: k silent self-teachers (r = 0, i.e.
# pi_1 itself) are counted in the mean, so a place that few attempts have a record of moves the choice less than a place that
# many have.  r_j = log q_j - log p and the choice argmax log p + beta R are unchanged; k = 0 (unset) is the plain mean.
# counters['f_kappa'] = k in every episode (check_formula.py recomputes R with it).
KAPPA = float(os.environ.get('JR_KAPPA') or 0)
# JR_MIX=1 (1/1, with JR_WUNI=1 and --accum score_w; one self-teacher per attempt): the self-teachers' probabilities are averaged
# before the log ratio is taken.  With the n self-teachers that have a block at this step, R[a] = log((1/n) sum_j q_j(a)) - log p(a)
# = log mean_j exp(r_j[a]) in place of mean_j r_j[a].  Equal to the plain mean when the self-teachers agree, never below it; a
# candidate that few self-teachers rate high keeps that vote.  r_j = log q_j - log p and the choice argmax log p + beta R are
# unchanged.  counters['f_mix'] = 1 in every episode (check_formula.py recomputes R with it).
MIX = bool(os.environ.get('JR_MIX'))
# JR_STCAT=1 (12/26, with JR_STALL=1): the one block is not the merged table (the latest record of each (place, action)) but the
# blocks of the attempts one after another, each as its own self-teacher reads it ("all f_j in one context", read literally).
# The latest attempts first until JR_STCAT_CHARS characters are used, written oldest first.  The self-teacher's own two
# options are still proposed from the merged block, so the candidates are those of every other JR_F arm.
STCAT = bool(os.environ.get('JR_STCAT'))
# JR_STALLP=1 (12/26, with JR_STALL=1 and JR_F, not with JR_STCAT): a control for "is it the scale or the split by attempt?".
# The merged block of all attempts is the only self-teacher of the proposed rule: r = log q - log p for what the block names at
# the current place and 0 for every other candidate (as every self-teacher), and the action is argmax log p + beta r with the
# arm's beta (--beta in the arm's extra).  JR_STALL alone stays argmax log q: no silence, beta 1.
STALLP = bool(os.environ.get('JR_STALLP'))
# JR_RENV=1 (12/26, with JR_F; per attempt, or the one block with JR_STALL=1 JR_STALLP=1; not with JR_STCAT): the reward of a
# self-teacher is not log q_j - log p but log q_j - log q_j°.  q_j° reads the reference block of block j (f_build.text_ref): the same
# actions at the same places, nothing of what the environment returned.  What the bare mention of an action does is in both
# and cancels; what stays is what the environment showed in attempt j (specification_env_reward.md had this for one block of
# raw records).  A block without a record (only the list of what was listed as possible) has no reference: q_j° = p.
# Silence, the aggregation and beta are the arm's.  Saved per step: r_full = log q_j - log q_j° (before silence),
# r_p = log q_j - log p (the reward without JR_RENV), r_ref = log q_j° - log p (what the mention alone does).
RENV = bool(os.environ.get('JR_RENV'))
# JR_FNULL=1 (1/2, with JR_F, one self-teacher per attempt, JR_NOSIL=1): the reward of a self-teacher is not log q_j - log p but
# log q_j - log q_0.  q_0 reads an f with no record line: the header of one self-teacher (with the number of the latest attempt),
# the legend and the closing sentence, i.e. what every block of f_build.text starts and ends with.  What the fixed text of f does to
# the probabilities is in both and cancels; what stays is what the record lines do.  One more scoring call per step at which a
# self-teacher is called.  The action stays argmax log p + beta R; the aggregation and beta are the arm's.  Saved per step as
# with JR_RENV: r_full = log q_j - log q_0, r_p = log q_j - log p, r_ref = log q_0 - log p (the same for every j).
FNULL = bool(os.environ.get('JR_FNULL'))
# JR_FPTS=1 (12/27): the records of f say where the game's score changed.  A record line of f_build.py ends with "(score +5)"
# when doing that action at that place changed the score in that attempt (the environment's own reward of the saved steps,
# as text; f_build.POINTS).  Nothing else changes: pi_1 still reads nothing of the score (JR_NOSCORE stays on: the game's own
# score messages are removed from every reply, no score facts, the final score is not shown), every self-teacher has weight 1,
# and no rule reads the number.  This is the setting "the environment's reward is in the privileged information f only".
FPTS = bool(os.environ.get('JR_FPTS'))
# JR_FRESET=1 (12/27; gate probe g11, then the arms of assign/ns_n2.json): the legend of every block of f says that an attempt
# starts again from the beginning (f_build.RESET).  Nothing else changes.  A saved episode carries counters['f_reset'].
FRESET = bool(os.environ.get('JR_FRESET'))
# JR_NOSIL=1 (12/27): the formula without its one addition (the silence rule).  A self-teacher that is called (its f names at
# least one of the candidates at the current place) gives its log ratio for EVERY candidate, also for one its f does not
# name.  Whether f says something about a candidate is then left to the self-teacher that reads it: a record of "look in
# books" speaks about the candidate "look in stacks", and the string test of the silence rule set that log ratio to 0
# (library, ns_fin nfga_s4: r_full +3.6 .. +6.9 for the wording that was not recorded).  Who is called, the aggregation
# and beta are the arm's; saved r = r_full.
NOSIL = bool(os.environ.get('JR_NOSIL'))
# JR_PROP (12/28): where the candidates after pi_1's K proposals come from.  Scoring, blocks and aggregation are untouched.
#   unset   the self-teacher's own PM options (f_propose), kept only when its block names them for the current place
#   0       none: the candidates are pi_1's proposals alone.  JR_KAFTER=K' is its count control: pi_1 proposes K' options
#           from the second attempt on (the first attempt keeps --k), so the count matches K + PM with pi_1 as the only source
#   rule    no proposer call: up to PM actions by rule from the records - accepted at the current place in an earlier attempt,
#           not done there yet in the current attempt, not among pi_1's proposals; the latest attempt first, in its order
#   free    the self-teacher's own PM options as it proposes them (also an action its block does not name)
#   rec2    (12/31) no proposer call: by rule from the records (f_build.more_candidates) - at the current place, for each earlier
#           attempt (the latest first) the FIRST action in its own order that changed something and is not done here yet (a move
#           to a place already been at counts as done), at most JR_REC_HERE; and the first move of the shortest known way to the JR_REC_WAY nearest places the current attempt has not
#           been at where an earlier attempt changed something.  Why: on the saved 50-episode runs the rule of 12/28 added
#           actions of which 26% (zork1) / 11% (library) were possible at that moment, a known scoring action that was possible
#           was already among pi_1's 5 at 95% / 83% of the steps, and most of the known points that were lost were lost because
#           their place was not reached, while the first move of the way was among pi_1's 5 at 72% / 68% of the steps.
#   adm     (12/31, the user asked for it; for this arm it lifts the 12/28 assumption that nothing of the game's list is used
#           inside the method): every action of the game's list of possible actions at this step that pi_1 did not propose, in
#           the game's order, at most JR_ADM_MAX.  With more than 9 candidates the label can no longer be a number (one token):
#           JR_LABEL=A is required.
# rec2 / adm add nothing in an attempt without records (the first), as every other JR_PROP.
# JR_PROP=self (12/31; a baseline, with JR_STALL=1 JR_STCAT=1 only): the self-teacher proposes the candidates ITSELF.  From the second
# attempt on, the proposal request is pi_1's own request (same call, same parsing, same number of options) with the block of all attempts
# (concatenation, oldest dropped first: the text the same self-teacher reads when it scores, here at most JR_SELF_CHARS characters, since a
# proposal needs room for its 1500 output tokens) put before the task lines; pi_1's own proposals are not requested.  The action is still
# argmax log q over those candidates.  A step carries `proposed_by: 'self'`; counter counters['f_prop_self'].
# JR_PROP=rec3 (12/31, after the first rec2 runs): rec2 with three more conditions (f_build.more_candidates, stayed=...): a 'here'
# action must have changed something the LAST time it was executed at this place; a first move of a way is not added again once
# the current attempt made it here and stayed at the place, and is added only in the order an earlier attempt made it here (what
# that attempt did here before the move is done).  rec2 itself is unchanged.  Counter: counters['f_prop_rec3'].
# A saved episode carries counters['f_noprop'] / ['f_kafter'] / ['f_prop_rule'] / ['f_prop_free'] / ['f_prop_rec2'] / ['f_prop_adm'];
# a step's `injected_from` names the source of each added candidate ('here' / 'way' / 'adm').
PROP = os.environ.get('JR_PROP', '')
assert PROP in ('', '0', 'rule', 'free', 'rec2', 'rec3', 'adm', 'self'), PROP
REC_HERE = int(os.environ.get('JR_REC_HERE', '2'))
REC_WAY = int(os.environ.get('JR_REC_WAY', '2'))
ADM_MAX = int(os.environ.get('JR_ADM_MAX', '15'))
# JR_LABEL=A (12/31): the scoring request labels the candidates with the letters A, B, C, ... in place of 1, 2, 3, ... and asks
# for "the candidate letter only", for pi_1 and every self-teacher alike (so r = log q - log p stays the effect of f).  A
# number above 9 is two tokens for this tokenizer and the label is read from ONE token; the server returns the 20 most likely
# tokens, so at most 20 candidates.  Everything else of the label scoring is unchanged (floor for a label outside the 20,
# renormalized over the candidates).
LABEL = os.environ.get('JR_LABEL', '')
assert LABEL in ('', 'A'), LABEL
LETTERS = 'ABCDEFGHIJKLMNOPQRST'
assert PROP != 'adm' or LABEL == 'A', 'JR_PROP=adm needs JR_LABEL=A (more than 9 candidates)'
assert PROP not in ('rec2', 'rec3') or LABEL or REC_HERE + REC_WAY <= 4, 'more than 9 candidates need JR_LABEL=A'
NOPROP = PROP == '0'
SELF_CHARS = int(os.environ.get('JR_SELF_CHARS', '32000'))
KAFTER = int(os.environ.get('JR_KAFTER') or 0)
# JR_CENT=1 (12/27): the silence rule as odds (f_build.silence_odds).  Among the candidates block j does not name (U_j) the
# self-teacher keeps the odds of pi_1; their common log ratio is c_j = log q_j(U_j) - log p(U_j).  What block j says about a
# candidate it names is its log ratio against that level, r_j[a] = log q_j(a) - log p(a) - c_j (the change of the odds of a
# against the candidates the block is silent about), and r_j[a] = 0 on U_j as before.  Why: with the plain rule a block that
# lowers pi_1's first choice raises every candidate it names by what in truth moved to all the others (r_full +2 .. +5 on
# the unnamed ones at the same steps), so "named" and "unnamed" entries of one self-teacher are on two scales, and a mean
# over self-teachers mixes them.  Who is called, the aggregation and beta are the arm's (--accum action_mean --eps 0: the
# mean over the self-teachers whose block names the candidate).  Saved per step: r (as above), r_full = log q_j - log p,
# r_shift = {j: c_j}; a saved episode carries counters['f_cent'].
CENT = bool(os.environ.get('JR_CENT'))
# JR_BUNDLE=w (12/27, with JR_F; not with JR_STALL): one self-teacher reads the blocks of w consecutive attempts one after
# another (f_build.text_many, the block form of JR_STCAT), not the block of one attempt.  Bundle g holds the attempts
# (g-1)w+1 .. gw in the order they were made; the last bundle is the one still filling.  F_g = f_(g-1)w+1 + .. + f_gw,
# q_g = pi_theta(a | s, F_g), r_g = log q_g - log p; a bundle speaks about a candidate if one of its attempts' blocks names
# it.  w = 1 reads what one attempt per self-teacher reads (in the frame of text_many); with one bundle that names every
# candidate and beta 1 the choice is argmax log q of the concatenation self-teacher.  Silence, aggregation and beta are the
# arm's.  A bundle is saved under the number of its first attempt (r, r_full, r_shift); a saved episode carries
# counters['f_bundle'] = w, and n_bundle_left_out counts attempts that did not fit into JR_STCAT_CHARS inside their bundle.
BUNDLE = int(os.environ.get('JR_BUNDLE') or 0)
# JR_ORDER=M (12/30, specification_order_average.md; with JR_F, JR_NOSIL=1, JR_WUNI=1, --accum score_w --beta 1): every
# self-teacher reads EVERY earlier attempt that has a block at the current place (f_build.text_many, the block form of
# JR_STCAT, up to JR_STCAT_CHARS), each in its own order of the attempts.  At a step min(M, n!) different orders are drawn
# (f_build.draw_orders, a random.Random of its own seeded by the step); the attempts' numbers and the lines inside an attempt
# are not changed, only where an attempt stands; over the budget the attempts at the front of that order are left out.
# r_m = log q^(m) - log p for every candidate (no silence), R = the mean over the M self-teachers, beta 1: the choice is
# argmax of the mean log q^(m).  A self-teacher is called whenever any earlier attempt has a block here (as JR_STALL), not
# only when a block names a candidate.  With one such attempt there is one order: the step is that of JR_STALL + JR_STCAT.
# Saved per step: r / r_full under the self-teacher's number 1..M (not an attempt's), orders = the attempts each one read,
# in the order written, order_had = how many attempts had a block here.  counters: f_order = M, n_order_left_out.
ORDER = int(os.environ.get('JR_ORDER') or 0)
F_PTS = re.compile(r' \(score [+-]\d+\)')    # a mark of f_build.text(); counted per episode as counters['n_fpts_marks'], so a saved episode shows its setting
STCAT_CHARS = int(os.environ.get('JR_STCAT_CHARS', '40000'))   # about 10k tokens (4.0 characters a token); the rest of the scoring prompt is 2-3k of 16k
THREADS = int(os.environ.get('JR_THREADS') or (8 if GATE else 1))   # JR_F: the scoring calls of one step that are in flight together
VCACHE = os.environ.get('JR_VALID_CACHE')   # older runs did not save the game's list of possible actions per step: re-read from the engine, kept here
if FKIND:
    assert RAW and INF == 1 and PM and PVERB and VISIT == 1 and ALIAS and NOSCORE, 'JR_F is written for JR_RAW=1 JR_INF=1 JR_PVERB=1 JR_VISIT=1 JR_ALIAS=1 JR_NOSCORE=1 and a ...p2 variant'
    assert not (CAP or DONE or FRONT or LOCAL or ENDCAP or SREC or SAME or SFIRST or NTH or END or MASK or os.environ.get('JR_ENDC') or os.environ.get('JR_CAND')), \
        'JR_F: a rule outside the formula is on'
    print(f'JR_F={FKIND}: every self-teacher reads the records of its own attempt, written by rule (f_build.py); the fact writer is not called', flush=True)
assert not GATE or FKIND, 'JR_GATE needs JR_F (any kind: the kinds that are scored are those of JR_GATE_F)'
assert not SAME or (DROP and CAP), 'JR_SAME refines JR_DROP and the cap'
if SAME:
    print('JR_SAME: a fact is used up by its own reply, an in-place action by a remembered or repeated reply', flush=True)
if RAW:
    print('JR_RAW: r = log q - log p, not centered (0 = the prior)', flush=True)
if SFIRST:
    print('JR_SFIRST: a score fact is kept by the self-teacher of the attempt that first recorded it'
          + ('; at other places its copies still show the way' if SFIRST == 2 else ''), flush=True)
if NTH:
    print('JR_NTH: a score fact is used up by the n-th event of its (place, score change), n = its rank in its own attempt', flush=True)
if LOCAL:
    print('JR_LOCAL: a candidate that a fact filed here is about is spoken of by the holders of such facts only', flush=True)
if SREC:
    print('JR_SREC: a fact that states no score can lower a candidate anywhere, and raise one only at a place where a score is still open', flush=True)
if ALIAS:
    print('JR_ALIAS: every recorded wording of a move counts as the first move of a way; the way is written with the most used wording', flush=True)
if NOEFFC:
    print('JR_NOEFFC: a "gives no change" fact is not shown when the memory holds a step where the same action at the same place had an effect', flush=True)
if ENDCAP:
    print('JR_ENDCAP: the facts written from the last 3 steps of an attempt that the game ended can lower a candidate, not raise it', flush=True)
STOP = {'the', 'and', 'with', 'from', 'into', 'onto', 'all', 'here', 'after', 'leads', 'gives', 'score', 'change', 'there', 'that', 'this', 'you', 'your', 'are', 'for', 'not', 'then'}
cwords = lambda t: {w for w in re.findall(r'[a-z0-9]+', t) if len(w) >= 3 and w not in STOP}   # the rule of k46_informed.py (wordall-any)
BASE = ['--mode', 'proposed', '--no_state_retrieval', '--k', '5', '--seed_llm', *([] if MASK else ['--no_mask']), '--beta', '1.5', '--lam', '0.5',
        '--accum', 'ema' if variant == 'rel_ema' else 'action_mean', '--score_in_skills']
if NOSCORE:
    BASE.remove('--score_in_skills')
if FKIND:
    BASE += ['--facts', 'records']
if NOMEM:
    print('JR_NOMEM: every attempt starts without memory (pi_1 alone; control)', flush=True)
if SEED_ADD:   # two streams of one arm otherwise send the same seed at the same (episode, step) and differ only by the server's noise
    print(f'JR_SEED_ADD={SEED_ADD}: the seed of every episode is shifted (LLM calls, random, numpy); the game seed is not touched', flush=True)
if STALL:
    BASE += ['--beta', '1', '--eps', '0']
    print('JR_STALL: one self-teacher reads all shown facts in one block; the action is argmax log q (beta 1, eps 0)', flush=True)
assert not STCAT or (STALL and FKIND), 'JR_STCAT is for JR_F with JR_STALL'
assert PROP != 'self' or (STALL and STCAT and FKIND), 'JR_PROP=self is the self-teacher baseline: JR_F with JR_STALL=1 JR_STCAT=1'
assert not STALLP or (STALL and FKIND and not STCAT), 'JR_STALLP is for JR_F with JR_STALL, without JR_STCAT'
if STALLP:
    print('JR_STALLP: the one block is the only self-teacher of the proposed rule (silent about what it does not name; beta from --beta, not 1)', flush=True)
assert not RENV or (FKIND and not STCAT and not NOMEM and (STALLP or not STALL)), 'JR_RENV is for JR_F: per attempt, or JR_STALL with JR_STALLP'
assert not NOSIL or (FKIND and not STALL and not NOMEM and not RENV), 'JR_NOSIL is for JR_F, one self-teacher per attempt'
if NOSIL:
    print('JR_NOSIL: no silence rule - a self-teacher that is called gives its log ratio for every candidate', flush=True)
assert not PROP or (FKIND and not NOMEM), 'JR_PROP is for JR_F'
assert not KAFTER or (NOPROP and KAFTER > 5), "JR_KAFTER is the count control of JR_PROP=0 (K' > --k 5)"
if NOPROP:
    print("JR_PROP=0: the candidates are pi_1's proposals alone (no self-teacher proposals)"
          + (f"; pi_1 proposes {KAFTER} from the second attempt on" if KAFTER else ''), flush=True)
elif PROP:
    print({'rule': "JR_PROP=rule: after pi_1's proposals, up to 2 actions by rule from the records (accepted here before, not done here yet); no proposer call",
           'free': "JR_PROP=free: the self-teacher's own 2 options are added as proposed, also when its block does not name them",
           'rec2': f"JR_PROP=rec2: after pi_1's proposals, by rule from the records: up to {REC_HERE} here (each earlier attempt's first action in its own order "
                   f"that changed something and is not done here yet) and the first move of the way to the {REC_WAY} nearest places not been at where an "
                   "earlier attempt changed something; no proposer call",
           'rec3': f"JR_PROP=rec3: the rule of rec2 (up to {REC_HERE} here, the first move of up to {REC_WAY} ways) with three more conditions: a 'here' "
                   "action changed something the last time it was executed at this place; a first move already made here without leaving the place is "
                   "not added again; a first move is added only once what an earlier attempt did here before that move is done; no proposer call",
           'self': f"JR_PROP=self: from the second attempt on the self-teacher proposes the candidates itself (pi_1's proposal request with the block of "
                   f"all attempts in it, at most {SELF_CHARS} characters, oldest attempt dropped first); pi_1's own proposals are not requested",
           'adm': f"JR_PROP=adm: after pi_1's proposals, every action of the game's list of possible actions that pi_1 did not propose (at most {ADM_MAX}); "
                  "no proposer call"}[PROP], flush=True)
if LABEL:
    print(f'JR_LABEL=A: the scoring request labels the candidates with letters ({LETTERS[0]}..{LETTERS[-1]}, at most {len(LETTERS)} candidates)', flush=True)
assert not CENT or (FKIND and not STALL and not NOMEM and not RENV and not NOSIL and not WUNI), 'JR_CENT is for JR_F, one self-teacher per attempt, with the silence rule'
if CENT:
    print('JR_CENT: silence as odds - r_j[a] = log q_j(a) - log p(a) - c_j for a candidate block j names, c_j = the log ratio of the mass of the candidates it does not name; 0 for those', flush=True)
assert not BUNDLE or (BUNDLE > 0 and FKIND and not STALL and not NOMEM and not RENV), 'JR_BUNDLE is for JR_F, the proposed rule (not JR_STALL, not JR_RENV)'
assert not ORDER or (ORDER > 0 and FKIND and NOSIL and WUNI and not (STALL or BUNDLE or CENT or RENV or NOMEM)), \
    'JR_ORDER is for JR_F with JR_NOSIL=1 JR_WUNI=1 (not JR_STALL, JR_BUNDLE, JR_CENT, JR_RENV, JR_NOMEM)'
if ORDER:
    print(f'JR_ORDER: {ORDER} self-teacher(s), each reads every earlier attempt that has a block here, in its own random order of the attempts (up to {STCAT_CHARS} characters); R = their mean, beta 1', flush=True)
if BUNDLE:
    print(f'JR_BUNDLE: one self-teacher per {BUNDLE} consecutive attempts; it reads their blocks one after another (up to {STCAT_CHARS} characters)', flush=True)
if RENV:
    print('JR_RENV: r_j = log q_j - log q_j°; q_j° reads the same actions without anything the environment returned (f_build.text_ref)', flush=True)
if STCAT:
    print(f'JR_STCAT: the one block is the attempts\' own blocks one after another, not merged (the latest first, up to {STCAT_CHARS} characters)', flush=True)
# JR_BASE=<method> (1/1; jr_base.py: reflexion, awm, reasoningbank, evotest): a baseline on the flags of a proposed arm.  pi_1 is the
# actor (its 5 proposals, argmax log p); the method's text, the guide, is appended to the actor's system prompt as "# Guide", so
# the proposal call and the scoring call read it.  Every attempt starts as attempt 1 does - no records and no ways of earlier
# attempts, so no self-teacher is called - and the guide is the only memory.  Before attempt k the method learns from the saved
# steps of attempt k-1 and writes the guide; what it was written from is saved with the attempt (method_state, guide_used,
# guide_log, method_log), so a run resumes from its last saved attempt and may start from a copied attempt 1.
BASE_RUN = None
if BASEM:
    assert FKIND and NOSCORE and '--tag' in extra and not (NOMEM or STALL or BUNDLE or RENV or PROP not in ('', '0')), \
        'JR_BASE runs on the flags of a proposed arm with pi_1\'s 5 alone (JR_F, JR_NOSCORE, JR_PROP=0, --tag), not with JR_NOMEM / JR_STALL / JR_BUNDLE / JR_RENV'
    print(f'JR_BASE={BASEM}: pi_1 with the guide of this method in its system prompt; every attempt starts without records (no self-teacher)', flush=True)
sys.argv = ['run_text.py', '--bench', 'jericho', '--task_ids', ids, '--port', port, '--out', out, *BASE, *extra]
import run_text  # noqa: E402
from agent_skill import centered  # noqa: E402
from experiments.alfworld_ace_sd.agent import LABEL_FLOOR_MARGIN, SCORING_TAIL, TOP_LOGPROBS  # noqa: E402
LETTER_TAIL = SCORING_TAIL.replace('candidate number', 'candidate letter')
assert LETTER_TAIL != SCORING_TAIL
if WUNI:
    assert NOSCORE and FKIND and '--accum' in extra and extra[extra.index('--accum') + 1] == 'score_w', 'JR_WUNI is for JR_F with --accum score_w'
    import agent_text as _agt  # noqa: E402
    _agt.score_weights = lambda scores: {j: 1.0 for j in (range(1, max(ORDER, len(scores)) + 1) if ORDER else scores)}   # JR_ORDER: keyed by the self-teacher's number
    print('JR_WUNI: every self-teacher has weight 1; R = the mean of r_j over the self-teachers that have a block here, silent = 0', flush=True)
if KAPPA:
    assert KAPPA > 0 and WUNI and not ORDER and not BUNDLE and not STALL and not FRONT and not CENT, \
        'JR_KAPPA is for JR_WUNI=1 (--accum score_w), one self-teacher per attempt (not JR_ORDER, JR_BUNDLE, JR_STALL, JR_FRONT, JR_CENT)'
    import agent_skill as _ask  # noqa: E402
    _acc_plain = _ask.accumulate

    def accumulate_kappa(ratios, rule, lam, eps, n, weights=None):
        R, cases, same = _acc_plain(ratios, rule, lam, eps, n, weights=weights)
        m = sum(1 for _, r in ratios if r is not None)      # the self-teachers that have a block here (every weight is 1: the mean's denominator)
        return [x * m / (m + KAPPA) for x in R], cases, same
    _ask.accumulate = accumulate_kappa
    print(f'JR_KAPPA={KAPPA:g}: R = the sum of r_j over the self-teachers that have a block here, divided by (their number + {KAPPA:g})', flush=True)
if MIX:
    assert WUNI and not KAPPA and not ORDER and not BUNDLE and not STALL and not FRONT and not CENT, \
        'JR_MIX is for JR_WUNI=1 (--accum score_w), one self-teacher per attempt (not JR_KAPPA, JR_ORDER, JR_BUNDLE, JR_STALL, JR_FRONT, JR_CENT)'
    import agent_skill as _askm  # noqa: E402
    _acc_mean = _askm.accumulate

    def accumulate_mix(ratios, rule, lam, eps, n, weights=None):
        _, cases, same = _acc_mean(ratios, rule, lam, eps, n, weights=weights)
        rs = [r for _, r in ratios if r is not None]        # the self-teachers that have a block here
        if not rs:
            return [0.0] * n, cases, same
        R = []
        for a in range(n):
            m = max(r[a] for r in rs)
            R.append(m + math.log(sum(math.exp(r[a] - m) for r in rs) / len(rs)))
        return R, cases, same
    _askm.accumulate = accumulate_mix
    print('JR_MIX: R = log of the mean of exp(r_j) over the self-teachers that have a block here (their probabilities averaged, then the log ratio)', flush=True)
from agent_text import TextSkillAgent, clean  # noqa: E402
from evidence import norm  # noqa: E402
from src.openai_helpers import chat_completion_with_retries, extract_json_from_response, response_text  # noqa: E402
# 12/26: jericho's FrotzEnv starts a pool of cpu_count worker processes at its first get_valid_actions() and its close() leaves
# the pool running, so one pool (128 processes on s5090) stayed behind for every episode until the stream's process ended.
# close() now ends the pool as well.  Nothing the agent reads changes.
import jericho as _jericho  # noqa: E402
_frotz_close = _jericho.FrotzEnv.close


def _frotz_close_pool(self):
    pool = self.__dict__.pop('pool', None)
    if pool is not None:
        pool.terminate()
        pool.join()
    _frotz_close(self)


_jericho.FrotzEnv.close = _frotz_close_pool
if FKIND:
    import json  # noqa: E402
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import f_build as fb  # noqa: E402
    from record_teacher import refuses  # noqa: E402
    assert FKIND in fb.KINDS, FKIND
    fb.POINTS = FPTS
    fb.RESET = FRESET
    if FRESET:
        print('JR_FRESET: the legend of a block of f says that every attempt starts again from the beginning', flush=True)
    if FPTS:
        print('JR_FPTS: a record line of f says by how much the game\'s score changed there in that attempt ("(score +N)"); '
              'pi_1 reads nothing of the score', flush=True)
# JR_FCAND=o|a: a candidate-based kind of f (f_build WITH_CAND) is read under the candidates of the scoring call, as gate
# g18 / g19 scored it.  o: those lines only (header aligned_head()).  a: the kind's lists and those lines.  The proposed
# rule asks one self-teacher per attempt (the attempts called are the same as without it); JR_STALL + JR_STCAT asks the
# one reader of every attempt (f_build.aligned_many, FIFO by JR_STCAT_CHARS).  No silence rule exists for these lines.
FCAND = os.environ.get('JR_FCAND', '')
assert FCAND in ('', 'o', 'a'), FCAND
assert not FCAND or (FKIND and FKIND in fb.WITH_CAND and not NOMEM and not RENV and not BUNDLE and not CENT and not STALLP and not FPTS and not FRESET
                     and ((NOSIL and not STALL) or (STALL and STCAT))), 'JR_FCAND is for a candidate-based kind of JR_F: JR_NOSIL (proposed rule) or JR_STALL + JR_STCAT'
assert not (FKIND and FKIND in fb.WITH_CAND) or FCAND or GATE, 'a candidate-based kind of JR_F needs JR_FCAND=o|a (without it the kind reads as recp)'
if FCAND:
    print(f"JR_FCAND={FCAND}: f is written under the candidates of the scoring call ({'those lines only' if FCAND == 'o' else 'the lists and those lines'})", flush=True)
assert not FPTS or (FKIND and not RENV and not NOMEM), 'JR_FPTS is for JR_F (not with JR_RENV, whose reference block has no such mark; not with JR_NOMEM)'
assert not FRESET or (FKIND and not RENV and not NOMEM), 'JR_FRESET is for JR_F (not with JR_RENV, whose reference block has no such sentence; not with JR_NOMEM)'
assert not FNULL or (FKIND and NOSIL and not (STALL or NOMEM or RENV or BUNDLE or ORDER or CENT or MIX or FCAND or FPTS or FRESET)), \
    'JR_FNULL is for JR_F with JR_NOSIL=1, one self-teacher per attempt (not with JR_STALL, JR_NOMEM, JR_RENV, JR_BUNDLE, JR_ORDER, JR_CENT, JR_MIX, JR_FCAND, JR_FPTS, JR_FRESET)'
if FNULL:
    print('JR_FNULL: r_j = log q_j - log q_0; q_0 reads the header, the legend and the closing sentence of f with no record line', flush=True)

SPLIT = 'TASK:\n1. Analyze progress'

ROUTE_MAX = 3
if os.environ.get('JR_ROUTE_MAX'):     # ways of up to n moves (default 3); kept as a separate statement: the k4x-k7x scripts read the line above
    ROUTE_MAX = int(os.environ['JR_ROUTE_MAX'])
    print(f'JR_ROUTE_MAX: ways of up to {ROUTE_MAX} moves', flush=True)
HEAD = ('FACTS OBSERVED IN YOUR PREVIOUS ATTEMPTS AT THIS TASK. Each fact starts with the location where it was observed; '
        '"here" in a fact means that location; "from here" gives the known way from your current location to it. '
        'You are now at [{here}].\n{skills}\n\nUse these facts when choosing the action.\n')


class Ways(dict):
    """{place: [actions]} plus .same: {first action: every recorded wording of that move from the start place} (JR_ALIAS)."""
    same = {}


def routes_from(skeletons, here):
    """{place: [actions]}: shortest known way from `here` over the moves of the earlier episodes' skeletons.
    JR_ALIAS: one move (place -> place) recorded under several wordings ("west", "go west") is ONE move: the way is written
    with its most used wording, and every wording counts as that first move (first_moves)."""
    nxt = defaultdict(Counter)
    for sk in skeletons.values():
        for x in sk:
            if x.get('to') and x['to'] != x['s']:
                nxt[(x['s'], norm(x['a']))][x['to']] += 1
    edges = defaultdict(list)
    seen = Ways({here: []})
    if ALIAS:
        word = defaultdict(Counter)      # (place, next place) -> wordings
        for (p, a), c in nxt.items():
            q, n = c.most_common(1)[0]
            word[(p, q)][a] += n
        for (p, q), c in word.items():
            edges[p].append((min(c, key=lambda a: (-c[a], a)), q))
            if p == here:
                seen.same = dict(seen.same, **{a: set(c) for a in c})
    else:
        for (p, a), c in nxt.items():
            edges[p].append((a, c.most_common(1)[0][0]))
    todo = [here]
    while todo:
        new = []
        for p in todo:
            for a, q in sorted(edges[p]):
                if q not in seen:
                    seen[q] = seen[p] + [a]
                    new.append(q)
        todo = new
    return seen


def first_moves(routes, key):
    """The wordings of the first move of the way to `key` (one, or with JR_ALIAS every recorded wording of that move)."""
    a = norm(routes[key][0])
    return set(getattr(routes, 'same', {}).get(a, ())) | {a}


DONE_NOTE = ' "(already done in this attempt)" marks a fact whose action you have already taken at that location in the current attempt.'
MARK = '(already done in this attempt) '
REC = {}   # record id -> record (key, action, ...), filled as the run's evidence table grows
first1 = lambda s: re.split(r'(?<=[.!?])\s+|\n', norm(s), 1)[0][:90]     # JR_SAME: first sentence of a reply


def replies_of(x):
    """JR_SAME: {(action, first sentence of the reply)} of the step(s) of its evidence record that a fact is about."""
    acts, out = acts_of(x), set()
    for e in x.get('evidence') or []:
        r = REC.get(e)
        for st in ([r] + list(r.get('follow') or [])) if r else ():
            if norm(st.get('action')) in acts and st.get('delta') is not None:
                out.add((norm(st['action']), first1(st['delta'])))
    return out


def acts_of(x):
    """The action(s) a fact is about: the scoring action of a score fact, else the action of its evidence record(s)."""
    if x.get('source') == 'score':
        pre, t = f"at {x['key']}, ", x['text']
        if not t.startswith(pre):
            return set()
        body = t[len(pre):].rsplit(' gives score ', 1)[0]
        return {norm(body.rsplit(', ', 1)[-1] if body.startswith('after ') else body)}
    if 'act' in x:      # filed by jr_place.py (JR_EXACT): the action of the step the fact is about; none for a present fact
        return {x['act']} if x['act'] else set()
    t, out = norm(x['text']), set()
    for e in x.get('evidence') or []:      # the action of the record, or of its follow-up steps, that the sentence names last
        r = REC.get(e)
        if r:
            pos = [(t.rfind(norm(a)), norm(a)) for a in [r['action']] + [f['action'] for f in r.get('follow') or []] if norm(a) and norm(a) in t]
            if pos:
                out.add(max(pos)[1])
    return out


def score_id(x):
    """JR_SFIRST: what a score fact records: (place, action, score change)."""
    m = re.search(r'gives score ([+-]?\d+(?:\.\d+)?)\.?$', x['text'])
    return (x['key'], tuple(sorted(acts_of(x))), float(m.group(1)) if m else None)


def block_of(facts, here, routes, done=None, drop=False, scored=None, gonefn=None):
    if drop:    # the facts already used in this attempt are left out; no mark, no note
        def gone(x):    # scored (JR_DROP=2): the (place, score change) events this attempt already got (the repo's done_scored)
            if scored is not None and x.get('source') == 'score':
                m = re.search(r'gives score ([+-]?\d+(?:\.\d+)?)\.?$', x['text'])
                return bool(m) and (x['key'], float(m.group(1))) in scored
            return bool(done) and any((x['key'], a) in done for a in acts_of(x))
        facts = [x for x in facts if not (gonefn or gone)(x)]      # gonefn: the agent's own test (JR_SAME)
        if not facts:
            return None
        done = None
    def text(x):  # the score facts of --score_in_skills say "at <place>, <action> gives score +N."; the place moves to the tag
        t = x['text']
        pre = f"at {x['key']}, "
        return t[len(pre):].replace(' gives score ', ' here gives score ') if x.get('source') == 'score' and t.startswith(pre) else t

    def place(x):
        r = routes.get(x['key'])
        return f"[{x['key']}: {', then '.join(r)} from here]" if r and len(r) <= ROUTE_MAX else f"[{x['key']}]"

    def mark(x):
        return MARK if done and any((x['key'], a) in done for a in acts_of(x)) else ''

    lines = [t for _, t in sorted({(len(routes.get(x['key'], [0] * 99)), f'- {place(x)} {mark(x)}{text(x)}') for x in facts})]
    head = HEAD.replace(' You are now at', DONE_NOTE + ' You are now at') if done is not None else HEAD
    return head.format(here=here, skills='\n'.join(lines)) + '\n'


def speaks_of(facts, here, routes, candidates):
    """JR_INF: for each candidate, does this block say something about it at the current place?"""
    lines = [norm(x['text']) for x in facts if x['key'] == here]
    first = set() if INF == 2 else {m for x in facts if x['key'] != here and routes.get(x['key']) and len(routes[x['key']]) <= ROUTE_MAX
                                    for m in first_moves(routes, x['key'])}
    if INF == 3:    # place-free: one fact, filed anywhere, holds every content word of the candidate
        fw = [cwords(norm(x['text'])) for x in facts]
        return [bool(norm(c)) and (norm(c) in first or (bool(cwords(norm(c))) and any(cwords(norm(c)) <= ws for ws in fw))) for c in candidates]
    out = []
    for c in candidates:
        a = norm(c)
        out.append(bool(a) and (a in first or any(re.search(r'(?<![a-z0-9])' + re.escape(a) + r'(?![a-z0-9])', t) for t in lines)))
    return out


# JR_CAND (12/24): the block of a scoring call holds only the facts that say something about one of the OFFERED candidates (a fact
# filed here that names a candidate; a fact filed elsewhere whose way starts with a candidate).  Found on library (v18s1 episode
# 19 step 23, k95_blockedit.py): at the Lobby one local score fact whose action is not offered ("give attendant debt here gives
# score +2", no debt in hand) turned r(west) of three self-teachers from +2.2 to -0.5 .. -1.5 although four score facts lie "west
# from here"; the scoring call moved the mass to look-alike candidates ("talk to circulation desk attendant").  JR_INF already
# zeroes r of a candidate nobody names; JR_CAND applies the same test to the facts.  The self-teacher's proposer still reads the
# whole block.
CAND = bool(os.environ.get('JR_CAND'))
if CAND:
    print('JR_CAND: a scoring block holds only the facts that name one of the offered candidates', flush=True)


def naming(facts, here, routes, candidates):
    """JR_CAND: the facts that say something about one of the candidates (the test of speaks_of with JR_INF=1, per fact)."""
    cs = [norm(c) for c in candidates if norm(c)]
    pats = [re.compile(r'(?<![a-z0-9])' + re.escape(a) + r'(?![a-z0-9])') for a in cs]
    out = []
    for x in facts:
        if x['key'] == here:
            t = norm(x['text'])
            if any(p_.search(t) for p_ in pats):
                out.append(x)
        elif routes.get(x['key']) and len(routes[x['key']]) <= ROUTE_MAX and first_moves(routes, x['key']) & set(cs):
            out.append(x)
    return out


# JR_ENDC=<n> (12/24, needs JR_ENDCAP): the step that ENDED an attempt is a regularity only as far as the memory's own records agree.
# Found with k98_endfacts.py / k98b_endcount.py on the v18 streams (GPU-free):
#   zork1 s2: "hit troll with sword" was taken ONCE (attempt 1, the troll won, -10); the score fact of that step made its holder
#     lower pi_1's first choice by -8 .. -10 at every later arrival, the blow was never struck again in 34 attempts, and the agent
#     did something else there 49 times (give troll sword, throw lantern at axe, put down sword), 19 of those 28 attempts died.
#     zork1 s1: "[Cellar #169] north -10" (a grue death after the lantern was lost) turned the agent away from pi_1's "north" at the
#     lit Cellar at 89 of 91 offers (look, examine sword, throw lantern at ramp ...).  A death is one sample of an event whose
#     cause can lie earlier; once it is written as "x here gives score -10" x is never tried again and nothing can correct it.
#   zork3: "play figure" / "play shadow" ended the attempt 30 of 30 times they were taken (two streams, 73 attempts), pi_1's first
#     choice 24 times, and the memory never lowered them (mean R 0.0): no score is attached to that death, and the writer's
#     fact is filed under one of the seven situations of the Land of Shadow.
# Rule: per (location, action), location = the place without its situation hash, over all saved steps of the earlier attempts:
#   n = times taken, k = times it was the step after which the game ended the attempt.
#   k = n >= <n> ("every time, at least <n> times"): each holder (an attempt that ended so) shows, at every situation of that
#     location, the rule-written fact "<action> here ended the attempt (the game was over) every time it was tried: k of k
#     times."; it can lower, never raise (as JR_ENDCAP).
#   otherwise: the facts of the holder about that step (its score fact, the writer's facts about that action at that place) are
#     not shown to anybody: not a regularity yet (k < <n>) or contradicted by the memory itself (k < n).
# Reads the environment's end signal and the memory's own steps (the test of JR_NOEFFC applied to the end); no score is read.
# JR_ENDX=<m> (12/24 17:00, with JR_ENDC): the same test at the EXACT situation (place with its hash), threshold <m>.  Found on
# detective (fs_v18s1_fix, attempts 1-3): "north" at "Outside #4ad" ends the attempt at step 5 every time (two men kill you); no
# score comes with it, the writer's fact stops before the death ("after north, you are about to enter the restraunt when two guys
# jump you."), its holder's r on "north" is -0.1, attempts 2 and 3 repeat the same five steps and write nothing new (E_k = 0).
# The location name cannot be pooled there: detective has several different rooms called "Outside" (a safe "north" at one of
# them would contradict the fatal one).  So two levels:
#   exact:   k_x = n_x >= <m> at the situation of the end step -> the holder says it AT THAT SITUATION;
#   pooled:  k = n >= JR_ENDC over the location name        -> the holder says it at every situation of the location
#            (zork3: the hooded figure meets the agent in seven situations of the Land of Shadow);
#   neither: the holder's facts about that step are hidden (contradicted, or not yet a regularity).
ENDC = int(os.environ.get('JR_ENDC') or 0)
ENDX = int(os.environ.get('JR_ENDX') or 0)
assert not ENDX or ENDC, 'JR_ENDX is the exact-situation level of JR_ENDC'
ENDC_LOG = []    # one entry per trial, in the order run_text rebuilds / runs them: (did the game end it, [(place, action) of every step])
loc_of = lambda key: key.split(' #')[0]      # the place without its situation hash
if ENDC:
    assert os.environ.get('JR_ENDCAP') and os.environ.get('JR_INF') == '1', 'JR_ENDC refines JR_ENDCAP (JR_INF=1)'
    print(f'JR_ENDC={ENDC}: the step that ended an attempt is shown only if that action at that location ended the attempt every time it '
          f'was taken, at least {ENDC} times (then to every situation of the location); otherwise its facts are not shown', flush=True)
    if ENDX:
        print(f'JR_ENDX={ENDX}: ... or if it did so at that exact situation at least {ENDX} time(s) (then said at that situation only)', flush=True)
# JR_ENDP=<m> (12/24 19:40 KST, with JR_ENDC / JR_ENDX): the ENTRY of the place where attempts end.  Found on detective
# (k102_entry.py, GPU-free): "west" at "Back of Music Store #db0" leads into "Music Store #2f6", where a dazed man attacks after
# a few turns WHATEVER is done there and blocks the exits.  The step that ends the attempt is a different one every time (take
# paper, examine paper, shoot man, north, show paper ...), so the end-step level blames a new action at each death and the
# attempts keep walking in: 8 of 11 (e1), 7 of 9 (e2), 10 of 16 (v18 s1) attempts ended there at 100 points; "north" at the Back
# of the Music Store (+10, the way on) was never tried.
#   last stay  = the steps at the place where the game ended the attempt, back to the arrival there;
#   entry step = the step before it (the action that led into that place);
#   n = times the entry step (place, action) was taken in the earlier attempts with a known outcome (the place it led to was
#       left again, or the game ended the attempt there; a stay cut by the step limit is not counted), k = times the game ended
#       the attempt there.
#   Back-off by contradiction, per holder (an attempt the game ended):
#     1. its end step is said if the memory does not contradict it (JR_ENDC / JR_ENDX: k = n);
#     2. else (that action was also taken there WITHOUT ending the attempt: the end does not depend on it) its entry step is
#        said if k = n >= <m>: at the place of the entry step, "<action> here led to <place>, where the attempt ended without
#        leaving (the game was over) every time it was tried: k of k times."; it can lower, never raise;
#     3. else nothing.
#   (A first draft asked for "at least 2 different end actions at the place" instead of step 2's condition: it would blame the
#   entry of a place with two different instantly fatal moves - detective "Hallway #729": west = sauna, east = pool - and that
#   entry is the way on, +10.  k102_entry.py.)
# Reads the end signal and the memory's own steps, as JR_ENDC.
ENDP = int(os.environ.get('JR_ENDP') or 0)
assert not ENDP or ENDC, 'JR_ENDP is the entry level of JR_ENDC'
if ENDP:
    print(f'JR_ENDP={ENDP}: a holder whose end step is contradicted by the memory says the action that led into the place where its attempt '
          f'ended, at the place of that action, if every such entry ended the attempt there, at least {ENDP} times', flush=True)


# JR_VLIST (12/24): the engine's valid-action list counts when pi_1 chooses.  Found with k92_offlist.py / k93_valid.py: in library
# 56-66% of the executed actions are not on the list and 70-80% of those are refused by the parser or do nothing.
#   M  every candidate line of the scoring prompt ends with "[listed]" or "[not listed]"
#   H  the header of the list in the scoring prompt says what the list is (instead of "other commands may also work")
#   P  the proposal prompts (pi_1 and the self-teacher's proposer) read that header too
# JR_VLIST=HM is the variant of the open-loop probe; HMP adds the proposal side.  Nothing is forbidden: a command that is not listed
# can still be proposed and chosen.
VLIST = os.environ.get('JR_VLIST', '')
assert set(VLIST) <= set('HMP'), VLIST
VHEAD_OLD = 'VALID ACTIONS (detected by the game engine; other commands may also work):'
VHEAD_NEW = ('VALID ACTIONS (the commands the game engine detected as doing something right now; a command that is not listed is '
             'often not understood or changes nothing):')
if VLIST:
    print(f'JR_VLIST={VLIST}: ' + '; '.join(t for f, t in (('M', 'candidates are marked listed / not listed in the scoring prompt'),
          ('H', 'the scoring prompt reads the new header of the valid-action list'), ('P', 'the proposal prompts read it too')) if f in VLIST), flush=True)
# JR_JST=1 (01/02, user: A, E, their Self-teachers and the baselines with the s_t of JitRL): pilot/jr_jst.py.  The proposal prompt's
# s_t part is upstream JitRL's (its LLM summary of the attempt so far, the last 20 steps with the whole observation, the current
# state); the scoring context is cut from that prompt, so every self-teacher and the Self-teacher read the same s_t.  One summary
# call per step (cached for the step).  JR_STCAT with it: if the Self-teacher's scoring prompt is longer than the server's context
# (vLLM /tokenize, JR_JST_CTX to set a smaller limit for a test) the oldest attempt of its one block goes first (FIFO), one at a time.
JST_CTX = int(os.environ.get('JR_JST_CTX') or 0)
JST_MARGIN = 32          # the scoring call asks for 1 token; the chat template's generation prompt is inside the count
if JST:
    assert not (GATE or LABEL or VLIST or (STCAT and FCAND)), 'JR_JST is written for the runs of sets jst / jstb (not with JR_GATE, JR_LABEL, JR_VLIST, JR_STCAT + JR_FCAND)'
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import jr_jst as jj  # noqa: E402
    assert jj.UPSTREAM.is_file(), jj.UPSTREAM
    _lim = JST_CTX or "the server's context"
    print(f"JR_JST: s_t = upstream JitRL's (summary of the attempt by {jj.UPSTREAM.parent.parent.name}/src/utils.py generate_history_summary, "
          f"the last {jj.RECENT} steps, the current state); the Self-teacher's block is cut oldest attempt first to fit {_lim} tokens", flush=True)


class RelAgent(TextSkillAgent):
    def start_trial(self, *a, **k):
        if SEED_ADD and k.get('seed') is not None:
            import random as _random
            import numpy as _np
            k = dict(k, seed=k['seed'] + SEED_ADD)
            _random.seed(k['seed'])
            _np.random.seed(k['seed'])
        if NOMEM:    # run_text calls start_trial(trial, F, seed=, skeletons=, events=, scores=)
            assert len(a) == 2 and set(k) <= {'seed', 'skeletons', 'events', 'scores', 'rec_trials'}, (len(a), sorted(k))
            a, k = (a[0], {}), dict(k, skeletons={}, events={}, scores={}, **({'rec_trials': {}} if 'rec_trials' in k else {}))
            REC.clear()
        if BASEM:    # as JR_NOMEM, but the records stay in the call: run_text's --facts records checks that they are complete
            assert len(a) == 2 and set(k) <= {'seed', 'skeletons', 'events', 'scores', 'rec_trials'}, (len(a), sorted(k))
            a, k = (a[0], {}), dict(k, skeletons={}, events={}, scores={})
            REC.clear()
        super().start_trial(*a, **k)
        if JST:
            self._jst_hist, self._jst_cache = [], None      # [{state, action}] of this attempt, as upstream's game_history
        if BASEM:
            global BASE_RUN
            self.rec_trials, self.rec_ended = {}, run_text.record_teacher.ended_actions([])
            if BASE_RUN is None:
                import jr_base as _jb  # noqa: E402
                BASE_RUN = _jb.Runner(BASEM, _jb.SafeRoles(self.args.llm_base_url, self.args.llm_model),
                                      _jb.file_reader(out, extra[extra.index('--tag') + 1], ids))
            self._guide = BASE_RUN.before_trial(a[0], k.get('seed'))
        if KAFTER:
            self.args.top_actions = KAFTER if (a[0] if a else k['trial']) > 1 else self.k_first
        assert not NOMEM or (not self.skills and not self.skeletons)
        self.inplace = set()    # (place, action) pairs of this attempt after which the agent was still at that place
        self.moves = {j: {(m['s'], norm(m['a'])) for m in sk if m.get('to') and m['to'] != m['s']} for j, sk in self.skeletons.items()}
        self.term = {}
        self.visited = set()   # JR_VISIT: the places the agent has been at in this attempt
        self.got = set()       # JR_SAME: (place, action, first sentence of the reply) of this attempt
        self.score_count = Counter()   # JR_NTH: (place, score change) -> how many times this attempt has got it
        self._nth_key = None           # JR_NTH: the ranks are rebuilt for every attempt (the facts may be new objects)
        self.sitrep = defaultdict(set)   # JR_SAME: (situation, action) -> first sentences it gave there in this attempt
        self._front = None
        self.movecmd = {a_ for mv in self.moves.values() for (_, a_) in mv}      # commands that changed the place in an earlier attempt
        self.tried_before = {(r['key'], norm(r['action'])) for r in REC.values()}   # (place, action) executed in an earlier attempt
        self.first_reply = {}  # JR_SAME: (place, action) -> first sentence of the reply the memory first recorded
        for r in sorted(REC.values(), key=lambda r: (int(r.get('trial') or 0), int(r.get('step') or 0))):
            self.first_reply.setdefault((r['key'], norm(r['action'])), first1(r.get('delta')))
        if FRONT:
            print(f'JR_FRONT: {len(self.movecmd)} move commands, {len(self.tried_before)} (place, action) pairs tried before', flush=True)
        self.endfacts = {}     # JR_ENDCAP: self-teacher -> ids of its facts written from the last steps of an attempt the game ended
        self.endscore = set()  # JR_ENDCAP: ids of the score facts of the step that ended an attempt (no way is shown to it, it opens no place)
        if ENDCAP:
            trial = a[0] if a else k['trial']
            assert len(ENDS) >= trial - 1, (len(ENDS), trial)
            for j, (ended, n, tail) in enumerate(ENDS[len(ENDS) - (trial - 1):], 1):
                if ended and j in self.skills:
                    late = {id(x) for x in self.skills[j] if x.get('source') != 'score' and any(
                        ev in REC and int(REC[ev].get('trial') or 0) == j and int(REC[ev].get('step') or 0) >= n - END_WINDOW
                        for ev in x.get('evidence') or [])}
                    if ENDCAP == 2:     # by the step the fact is ABOUT (its evidence is the record whose follow-ups hold that step)
                        late |= {id(x) for x in self.skills[j] if x.get('source') != 'score' and any((x['key'], a_) in tail for a_ in acts_of(x))}
                    last = {id(x) for x in self.skills[j] if x.get('source') == 'score' and (x.get('evidence') or [None])[0] == n - 1}
                    self.endscore |= last      # the score of the step that ended the attempt: not a goal
                    if late or last:
                        self.endfacts[j] = late | last
            print('JR_ENDCAP: facts of the last steps of an ended attempt: ' + ', '.join(f'{j}: {len(v)}' for j, v in self.endfacts.items())
                  + f' | score facts of the ending step: {len(self.endscore)}', flush=True)
        self.endc_hide, self.endc_fact = {}, {}     # JR_ENDC: holder -> ids of its facts about the step that ended it | holder -> (location, action, text)
        if ENDC:
            trial = a[0] if a else k['trial']
            assert len(ENDC_LOG) >= trial - 1, (len(ENDC_LOG), trial)
            mine = ENDC_LOG[len(ENDC_LOG) - (trial - 1):]
            taken, ends, taken_x, ends_x = Counter(), Counter(), Counter(), Counter()
            for ended_, acts_ in mine:
                for k_, a_ in acts_:
                    taken[(loc_of(k_), a_)] += 1
                    taken_x[(k_, a_)] += 1
                if ended_ and acts_:
                    ends[(loc_of(acts_[-1][0]), acts_[-1][1])] += 1
                    ends_x[acts_[-1]] += 1
            n_exact = 0
            for j, (ended_, acts_) in enumerate(mine, 1):
                if not (ended_ and acts_ and j in self.skills):
                    continue
                key_, a_ = acts_[-1]
                lk = (loc_of(key_), a_)
                if ends[lk] >= ENDC and taken[lk] == ends[lk]:
                    self.endc_fact[j] = (lk[0], a_, f'{a_} here ended the attempt (the game was over) every time it was tried: {ends[lk]} of {ends[lk]} times.')
                elif ENDX and ends_x[(key_, a_)] >= ENDX and taken_x[(key_, a_)] == ends_x[(key_, a_)]:    # at that exact situation only
                    c_ = ends_x[(key_, a_)]
                    self.endc_fact[j] = (None, a_, f'{a_} here ended the attempt (the game was over) every time it was tried: {c_} of {c_} times.', key_)
                    n_exact += 1
                else:
                    self.endc_hide[j] = {id(x) for x in self.skills[j] if x['key'] == key_ and a_ in acts_of(x)}
            if ENDX:
                print(f'JR_ENDX: holders that say their end step at its exact situation: {n_exact} ('
                      + '; '.join(sorted({f"[{v[3]}] {v[1]}" for v in self.endc_fact.values() if v[0] is None})) + ')', flush=True)
            print('JR_ENDC: end steps that are a regularity (k = n >= %d): ' % ENDC
                  + ('; '.join(f'[{l}] {a_} {c}/{taken[(l, a_)]}' for (l, a_), c in sorted(ends.items()) if c >= ENDC and taken[(l, a_)] == c) or 'none')
                  + ' | not shown: ' + ('; '.join(f'[{l}] {a_} {c}/{taken[(l, a_)]}' for (l, a_), c in sorted(ends.items()) if not (c >= ENDC and taken[(l, a_)] == c)) or 'none')
                  + f' | facts hidden: {sum(len(v) for v in self.endc_hide.values())}', flush=True)
        self.endp_fact = {}      # JR_ENDP: holder -> (place of the entry step, action, text)
        if ENDP:
            n_in, k_in, entry_of = Counter(), Counter(), {}
            for j, (ended_, acts_) in enumerate(mine, 1):
                starts = [i for i in range(1, len(acts_)) if acts_[i][0] != acts_[i - 1][0]]     # where a new stay starts
                for b_, i in enumerate(starts):
                    if b_ < len(starts) - 1:        # the place it led to was left again
                        n_in[acts_[i - 1]] += 1
                    elif ended_:                    # the game ended the attempt in the place it led to
                        n_in[acts_[i - 1]] += 1
                        k_in[acts_[i - 1]] += 1
                        entry_of[j] = acts_[i - 1]
            for j, (ended_, acts_) in enumerate(mine, 1):
                e_ = entry_of.get(j)
                if e_ is None or j not in self.skills or j in self.endc_fact:      # no entry step | its end step is said
                    continue
                P_ = acts_[-1][0]
                if k_in[e_] == n_in[e_] >= ENDP:
                    self.endp_fact[j] = (e_[0], e_[1], f'{e_[1]} here led to {loc_of(P_)}, where the attempt ended without leaving (the game was over) '
                                                       f'every time it was tried: {k_in[e_]} of {k_in[e_]} times.')
            print('JR_ENDP: entries said: ' + ('; '.join(sorted({f"[{v[0]}] {v[1]} ({k_in[(v[0], v[1])]}/{n_in[(v[0], v[1])]})" for v in self.endp_fact.values()})) or 'none')
                  + ' | entries of a last stay, not said: '
                  + ('; '.join(f'[{e_[0]}] {e_[1]} {c}/{n_in[e_]}' for e_, c in sorted(k_in.items()) if e_ not in {(v[0], v[1]) for v in self.endp_fact.values()}) or 'none'), flush=True)
        if END:     # the trials of this task are the last (trial - 1) entries
            trial = a[0] if a else k['trial']
            assert len(TERMS) >= trial - 1, (len(TERMS), trial)
            for j, t in enumerate(TERMS[len(TERMS) - (trial - 1):], 1):
                if t:
                    self.term[j] = dict(key=t[0], type='end', source='end', act=norm(t[1]), text=f'{t[1]} here gives game over.', trial=j)
            print('JR_END facts: ' + '; '.join(f"{j}: [{x['key']}] {x['text']}" for j, x in self.term.items()), flush=True)
        self.frecs, self.fended, self.fall, self.fdone = {}, set(), [], set()
        if FKIND and not NOMEM and not BASEM:     # the records of the earlier attempts of this task: the last (trial - 1) entries
            trial = a[0] if a else k['trial']
            assert len(F_LOG) >= trial - 1, (len(F_LOG), trial)
            self.frecs = {j: fb.records_of(st_, en_, trial=j, valid=valid_lists(st_), loc=loc_of)
                          for j, (en_, st_) in enumerate(F_LOG[len(F_LOG) - (trial - 1):], 1)}
            self.fended = fb.ended_pairs(self.frecs)
            self.fall = [r for j in sorted(self.frecs) for r in self.frecs[j]]
            self.fdone = {(r['place'], r['key']) for r in self.fall}    # f_build.FRONT_ANY: what any earlier attempt did
            print(f'JR_F: records of {len(self.frecs)} attempts ({len(self.fall)} steps); the game ended '
                  f"{sum(any(r['end'] for r in rs) for rs in self.frecs.values())} of them", flush=True)

    def f_view(self, recs, s, routes, route_max, kind=None, max_lines=0):
        return fb.view(recs, kind or FKIND, s, self.executed, self.visited, routes, route_max, lambda place: first_moves(routes, place),
                       ended=self.fended, valid_now=self._info.get('valid'), max_lines=max_lines, done_any=self.fdone)

    def score_many(self, sys_prompt, context, candidates, blocks):
        """log q for several blocks at one step, asked together (JR_THREADS in flight).  Each call is the same request as when
        asked one by one; only the waiting is shared."""
        if THREADS <= 1 or len(blocks) <= 1:
            return [self.score(sys_prompt, context, candidates, block=b) for b in blocks]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=THREADS) as ex:
            return list(ex.map(lambda b: self.score(sys_prompt, context, candidates, block=b), blocks))

    def score_jobs(self, sys_prompt, context, candidates, jobs):
        """JR_GATE: one scoring call per (block, the candidates as written); None = the candidates as they are."""
        one = lambda bc: self.score(sys_prompt, context, list(bc[1]) if bc[1] else candidates, block=bc[0])  # noqa: E731
        if THREADS <= 1 or len(jobs) <= 1:
            return [one(x) for x in jobs]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=THREADS) as ex:
            return list(ex.map(one, jobs))

    def f_propose(self, candidates, raw, sys_prompt):
        """JR_F: the self-teacher's own PM options, proposed from the one block of all attempts within JR_PD moves."""
        if NOPROP:
            self.counters['f_noprop'] = 1       # the setting of the stream, readable from its saved episodes
            if KAFTER:
                self.counters['f_kafter'] = KAFTER
            return candidates, raw
        if not self.fall or PROP == 'self':      # JR_PROP=self: handled in propose(); here only when there is nothing to read yet
            return candidates, raw
        here = self._info.get('state_key')
        if PROP in ('rec2', 'rec3', 'adm'):     # no proposer call (12/31)
            self.counters[f'f_prop_{PROP}'] = 1
            if PROP in ('rec2', 'rec3'):
                routes = routes_from(self.skeletons, here)
                got = fb.more_candidates(self.frecs, here, self.executed, self.visited, routes, lambda place: first_moves(routes, place),
                                         [norm(c) for c in candidates], REC_HERE, REC_WAY, ROUTE_MAX,
                                         same=lambda key: set(getattr(routes, 'same', {}).get(key, ())) | {key},
                                         stayed=self.inplace if PROP == 'rec3' else None)
            else:
                taken, got = {norm(c) for c in candidates}, []
                for a in self._info.get('valid') or []:
                    if len(got) < ADM_MAX and norm(a) not in taken:
                        taken.add(norm(a))
                        got.append((a, 'adm'))
            added = [a for a, _ in got]
            assert len(candidates) + len(added) <= (len(LETTERS) if LABEL else 9), 'more candidates than one-token labels'
            self._injected = self._injected + added
            self._rt_log = dict(self._rt_log, injected_from=[src for _, src in got])
            self.counters['n_injected'] += len(added)
            self.counters['n_injected_way'] = self.counters.get('n_injected_way', 0) + sum(src == 'way' for _, src in got)
            return candidates + added, raw
        v = self.f_view(self.fall, here, routes_from(self.skeletons, here), PD, max_lines=POOL_MAX)
        if PROP == 'rule':      # no proposer call: the latest accepted records of the current place that this attempt has not done here
            self.counters['f_prop_rule'] = 1
            taken, added = {norm(c) for c in candidates}, []
            for r in sorted((r for _, r in v['lists'][0] if r['place'] == here), key=lambda r: (-r['trial'], r['i'])):
                if len(added) < PM and r['key'] not in taken:
                    taken.add(r['key'])
                    added.append(r['action'])
            self._injected = self._injected + added
            self.counters['n_injected'] += len(added)
            return candidates + added, raw
        block = fb.text(v, here, None)
        if not block:
            return candidates, raw
        block = block.rstrip('\n') + F_VERB_NOTE + '\n\n'
        if PROP == 'free':
            self.counters['f_prop_free'] = 1
        k0 = self.args.top_actions
        self.args.top_actions = PM
        try:
            _, user_m, _ = super().get_prompts(self._node, info=self._info)
            rf = self._response_format()
        finally:
            self.args.top_actions = k0
        head, tail = user_m.split(SPLIT)
        if os.environ.get('JR_DEBUG') and len(self.trace) in (0, 6):
            print(f'--- JR_F proposer block, step {len(self.trace)} ---\n{block}---', flush=True)
        res = chat_completion_with_retries(
            model=self.args.llm_model, sys_prompt=sys_prompt, prompt=head + block + SPLIT + tail, max_tokens=1500,
            temperature=self.args.llm_temperature, response_format=rf, base_url=self.args.llm_base_url,
            enable_thinking=False, seed=(self.seed * 1000 + len(self.trace)) * 10 + 1)
        parsed = extract_json_from_response(response_text(res)) or {}
        self.counters['n_tp_calls'] = self.counters.get('n_tp_calls', 0) + 1
        taken, added = {norm(c) for c in candidates}, []
        for i in range(1, PM + 1):
            o = clean(parsed.get(f'option{i}'))
            if o and norm(o) not in taken:
                if norm(o) not in v['named']:       # the block does not name it for the current place
                    self.counters['n_tp_unbacked'] = self.counters.get('n_tp_unbacked', 0) + 1
                    if PROP != 'free':
                        continue
                taken.add(norm(o))
                added.append(o)
        self._injected = self._injected + added
        self.counters['n_injected'] += len(added)
        return candidates + added, raw

    def f_terms(self, sys_prompt, context, candidates, s, log_p):
        """JR_F: r_j = log q_j - log p, q_j reads the block of attempt j's records; 0 for a candidate the block does not name."""
        assert not self.env_notes and not self.score_block and not self.use_mask
        routes = routes_from(self.skeletons, s)
        self.visited.add(s)
        self._r_raw, self._r_full, self._own, self._open_here = {}, {}, {}, None
        self._r_p, self._r_ref, self._r_shift = {}, {}, {}
        keys, js = [norm(c) for c in candidates], sorted(self.frecs)
        if CENT:
            self.counters['f_cent'] = 1         # the setting of the stream, readable from its saved episodes (check_formula.py)
        if KAPPA:
            self.counters['f_kappa'] = KAPPA    # the setting of the stream, as f_cent
        if MIX:
            self.counters['f_mix'] = 1          # the setting of the stream, as f_cent
        if FNULL:
            self.counters['f_null'] = 1         # the setting of the stream, as f_cent
        if BUNDLE:
            self.counters['f_bundle'] = BUNDLE  # the setting of the stream, as f_cent
            self.counters.setdefault('n_bundle_left_out', 0)
        if FPTS:
            self.counters.setdefault('n_fpts_marks', 0)
        if FRESET:
            self.counters['f_reset'] = 1        # the setting of the stream, readable from its saved episodes (check_formula.py)
        if STALL:       # one self-teacher, one block of all attempts, argmax log q (beta 1, eps 0); it speaks about every candidate
            assert RAW and self.eps == 0.0 and (STALLP or self.beta == 1.0)
            v = None
            written = None      # JR_FCAND: the candidates as the one reader reads them
            if STCAT and FCAND:
                self.counters['f_cand_' + FCAND] = 1        # the setting of the stream, readable from its saved episodes
                block, written, n_in, n_had = fb.aligned_many([(j, self.f_view(self.frecs[j], s, routes, ROUTE_MAX)) for j in js], s, candidates,
                                                              STCAT_CHARS, FCAND == 'a') if js else ('', None, 0, 0)
                self.counters['n_stcat_steps'] = self.counters.get('n_stcat_steps', 0) + bool(block)
                self.counters['n_stcat_attempts'] = self.counters.get('n_stcat_attempts', 0) + n_in
                self.counters['n_stcat_left_out'] = self.counters.get('n_stcat_left_out', 0) + n_had - n_in
            elif STCAT:
                items = [(j, self.f_view(self.frecs[j], s, routes, ROUTE_MAX)) for j in js]
                block, n_in, n_had = fb.text_many(items, s, STCAT_CHARS)
                if JST and block:
                    block, n_in = self._jst_fit(sys_prompt, context, candidates, items, s, block, n_in)
                self.counters['n_stcat_steps'] = self.counters.get('n_stcat_steps', 0) + bool(block)
                self.counters['n_stcat_attempts'] = self.counters.get('n_stcat_attempts', 0) + n_in
                self.counters['n_stcat_left_out'] = self.counters.get('n_stcat_left_out', 0) + n_had - n_in
            else:
                v = self.f_view(self.fall, s, routes, ROUTE_MAX, max_lines=POOL_MAX) if js else None
                block = fb.text(v, s, None) if js else ''
            if not block:
                return [(j, None) for j in js], {}, []
            self.counters['n_stall_chars_max'] = max(self.counters.get('n_stall_chars_max', 0), len(block))
            if os.environ.get('JR_DEBUG') and len(self.trace) in (0, 6):
                print(f'--- JR_F JR_STALL block, step {len(self.trace)} ---\n{block}---', flush=True)
            if FPTS:
                self.counters['n_fpts_marks'] += len(F_PTS.findall(block))
            if written and os.environ.get('JR_DEBUG') and len(self.trace) in (0, 6):
                print('--- JR_FCAND the candidates as written ---\n' + '\n'.join(written) + '\n---', flush=True)
            lq = self.score(sys_prompt, context, list(written) if written else candidates, block=block)
            self.counters['n_teacher_calls'] += 1
            r = [q - p_ for q, p_ in zip(lq, log_p)]
            if RENV:        # against the reference block: the same actions, nothing of what the environment returned
                ref = fb.text_ref(v, s, None)
                lq0 = self.score(sys_prompt, context, candidates, block=ref) if ref else list(log_p)
                self.counters['n_ref_calls'] = self.counters.get('n_ref_calls', 0) + bool(ref)
                self._r_p[str(js[-1])], self._r_ref[str(js[-1])] = r, [q - p_ for q, p_ in zip(lq0, log_p)]
                r = [q - q0 for q, q0 in zip(lq, lq0)]
            if STALLP:      # as every self-teacher of the proposed rule: silent about a candidate its block does not name here
                self._r_full[str(js[-1])] = r
                r = [x if k_ in v['named'] else 0.0 for x, k_ in zip(r, keys)]
            return [(j, r if j == js[-1] else None) for j in js], {js[-1]: r}, []
        if ORDER:       # every self-teacher reads every attempt, each in its own order
            assert self.beta == 1.0, 'JR_ORDER is written for beta 1'
            assert not FCAND and not FPTS, 'JR_ORDER reads the blocks of text_many'
            self.counters['f_order'] = ORDER
            self.counters.setdefault('n_order_left_out', 0)
            self._orders, self._order_had = None, 0
            at = {j: self.f_view(self.frecs[j], s, routes, ROUTE_MAX) for j in js}
            has = [j for j in js if fb.text(at[j], s, j)]
            if not has:
                return [(1, None)], {}, []
            orders = fb.draw_orders(has, ORDER, random.Random(self.seed * 1000 + len(self.trace)))
            made = [fb.text_many([(j, at[j]) for j in o], s, STCAT_CHARS) for o in orders]
            if os.environ.get('JR_DEBUG') and len(self.trace) in (0, 6):
                print(f'--- JR_ORDER self-teacher 1 of {len(made)} (order {list(orders[0])}), step {len(self.trace)} ---\n{made[0][0]}---', flush=True)
            lqs = self.score_many(sys_prompt, context, candidates, [b for b, _, _ in made])
            self.counters['n_teacher_calls'] += len(made)
            self.counters['n_order_left_out'] += sum(had - n for _, n, had in made)
            self.counters['n_order_chars_max'] = max(self.counters.get('n_order_chars_max', 0), max(len(b) for b, _, _ in made))
            self._orders = {str(m): list(o[len(o) - n:]) for m, (o, (_, n, _)) in enumerate(zip(orders, made), 1)}
            self._order_had = len(has)
            r_all = {m: [q - p_ for q, p_ in zip(lq, log_p)] for m, lq in enumerate(lqs, 1)}
            self._r_full = {str(m): list(r) for m, r in r_all.items()}
            return list(r_all.items()), r_all, []
        ratios, r_all, ask, written = [], {}, [], {}
        for g0 in (range(0, len(js), BUNDLE) if BUNDLE else ()):    # JR_BUNDLE: one self-teacher per BUNDLE consecutive attempts
            views = [(j, self.f_view(self.frecs[j], s, routes, ROUTE_MAX)) for j in js[g0:g0 + BUNDLE]]
            block, n_in, n_had = fb.text_many(views, s, STCAT_CHARS)
            if not block:
                continue
            told = [v for j, v in views if fb.text(v, s, j)][-n_in:]       # the attempts text_many wrote: the latest n_in with a block
            assert len(told) == n_in
            named = set().union(*(set(v['named']) for v in told))
            speak = [k_ in named for k_ in keys]
            self.counters['n_bundle_left_out'] += n_had - n_in
            self.counters['n_bundle_chars_max'] = max(self.counters.get('n_bundle_chars_max', 0), len(block))
            if any(speak):          # else the bundle names none of the candidates: silent, not called
                ask.append((js[g0], speak, block, ''))
        for j in (() if BUNDLE else js):
            v = self.f_view(self.frecs[j], s, routes, ROUTE_MAX)
            speak = [k_ in v['named'] for k_ in keys]
            if any(speak) and FCAND:    # the request of the gate form '<kind>+o' / '<kind>+a'
                self.counters['f_cand_' + FCAND] = 1        # the setting of the stream, readable from its saved episodes
                written[j] = tuple(fb.aligned(v, s, candidates, j))
                ask.append((j, speak, fb.aligned_head(v, s, j) if FCAND == 'o' else fb.text(v, s, j), ''))
            elif any(speak):        # else block j names none of the candidates: silent, not called
                ask.append((j, speak, fb.text(v, s, j), fb.text_ref(v, s, j) if RENV else ''))
        if ask and os.environ.get('JR_DEBUG') and len(self.trace) in (0, 6):
            print(f'--- JR_F self-teacher {ask[-1][0]} block, step {len(self.trace)} ---\n{ask[-1][2]}---', flush=True)
            if RENV:
                print(f'--- JR_RENV its reference block ---\n{ask[-1][3]}---', flush=True)
        if FPTS:
            self.counters['n_fpts_marks'] += sum(len(F_PTS.findall(b)) for _, _, b, _ in ask)
        refs = [(j, b0) for j, _, _, b0 in ask if b0]       # JR_RENV: one more call per block that holds a record
        null = [fb.HEAD_ONE[0].format(j=js[-1], here=s) + fb.legend() + fb.TAIL] if FNULL and ask else []   # JR_FNULL: one more call per step
        if null:
            assert all(b.startswith(fb.HEAD_ONE[0].format(j=j, here=s) + fb.legend()) and b.endswith(fb.TAIL) for j, _, b, _ in ask), \
                'JR_FNULL: a block of f does not start and end with the fixed text'
            if os.environ.get('JR_DEBUG') and len(self.trace) in (0, 6):
                print(f'--- JR_FNULL the f with no record line ---\n{null[0]}---', flush=True)
        if FCAND:
            if ask and os.environ.get('JR_DEBUG') and len(self.trace) in (0, 6):
                print('--- JR_FCAND the candidates as written ---\n' + '\n'.join(written[ask[-1][0]]) + '\n---', flush=True)
            out_ = self.score_jobs(sys_prompt, context, candidates, [(b, written[j]) for j, _, b, _ in ask])
        else:
            out_ = self.score_many(sys_prompt, context, candidates, [b for _, _, b, _ in ask] + [b0 for _, b0 in refs] + null)
        lqs = dict(zip((j for j, _, _, _ in ask), out_))
        lq0s = dict(zip((j for j, _ in refs), out_[len(ask):]))
        if null:
            lq0s = {j: out_[-1] for j in lqs}
            self.counters['n_null_calls'] = self.counters.get('n_null_calls', 0) + 1
        self.counters['n_teacher_calls'] += len(ask)
        if RENV:
            self.counters['n_ref_calls'] = self.counters.get('n_ref_calls', 0) + len(refs)
        said = {j: sp for j, sp, _, _ in ask}
        for j in js:
            if j not in lqs:
                ratios.append((j, None))
                continue
            r = [q - p_ for q, p_ in zip(lqs[j], log_p)]
            if RENV or FNULL:
                lq0 = lq0s.get(j, log_p)
                self._r_p[str(j)], self._r_ref[str(j)] = r, [q - p_ for q, p_ in zip(lq0, log_p)]
                r = [q - q0 for q, q0 in zip(lqs[j], lq0)]
            self._r_full[str(j)] = r
            if CENT:        # silence as odds: against the common log ratio of the candidates block j does not name
                r, self._r_shift[str(j)] = fb.silence_odds(lqs[j], log_p, said[j])
            elif not NOSIL:
                r = [x if sp else 0.0 for x, sp in zip(r, said[j])]
            r_all[j] = r
            ratios.append((j, r))
        return ratios, r_all, []

    def generate_action(self, state_node, info=None):
        if not GATE:
            return super().generate_action(state_node, info=info)
        return self.gate_step(state_node, info or {})

    def gate_step(self, state_node, info):
        """JR_GATE: one step of the replay (see the comment at JR_GATE)."""
        t, s = len(self.trace), self.state_of(info)
        assert t < len(GATE_EP['steps']), 'JR_GATE: the replay runs past the saved episode'
        sv = GATE_EP['steps'][t]
        assert fb.one_line(state_node.state) == fb.one_line(sv['observation']) and s == sv['state_key'], \
            f"JR_GATE: the replay differs from the saved episode at step {t}: [{s}] {state_node.state[:80]!r} vs [{sv['state_key']}] {sv['observation'][:80]!r}"
        sys_prompt, user_prompt, _ = self.get_prompts(state_node, info=info)
        context, candidates = self._context(user_prompt), list(sv['candidates'])
        self.visited.add(s)
        row = dict(step=t, place=s, candidates=candidates, chosen=sv['chosen'], saved_log_p=sv['log_p'], saved_R=sv.get('R'),
                   n_proposed=sv.get('n_proposed'), done=sorted(a_ for p_, a_ in self.executed if p_ == s),
                   new_place=s not in {x['state_key'] for x in GATE_EP['steps'][:t]}, n_attempts=len(self.frecs))
        if t % GATE_EVERY == GATE_PHASE and t >= GATE_FROM and self.frecs:
            keys, routes, want = [norm(c) for c in candidates], routes_from(self.skeletons, s), []
            many_n, drawn = {}, {}
            for kind_ in GATE_KINDS:    # '<kind>+a': the block, and the records also under the candidates; '<kind>+o': under the candidates only
                kind, _, mode = kind_.partition('+')
                if mode == 'm':         # '<kind>+m': the attempts' own blocks one after another, as the one block of JR_STCAT (one call)
                    views = [(j, self.f_view(self.frecs[j], s, routes, ROUTE_MAX, kind=kind)) for j in sorted(self.frecs)]
                    b, n_in, n_had = fb.text_many(views, s, STCAT_CHARS)
                    if b:
                        want.append((kind_, None, [any(k_ in v['named'] for _, v in views) for k_ in keys], (b, None)))
                        many_n[kind_] = (n_in, n_had)
                    continue
                if mode[:1] == 'p':     # '<kind>+p<M>': the attempts' blocks one after another in M random orders (one call per order)
                    at = {j: self.f_view(self.frecs[j], s, routes, ROUTE_MAX, kind=kind) for j in sorted(self.frecs)}
                    has = [j for j in at if fb.text(at[j], s, j)]
                    named = [any(k_ in at[j]['named'] for j in has) for k_ in keys]
                    drawn[kind_] = {}
                    for m, o in enumerate(fb.draw_orders(has, int(mode[1:]), random.Random(self.seed * 1000 + t)) if has else (), 1):
                        b, n_in, _ = fb.text_many([(j, at[j]) for j in o], s, STCAT_CHARS)
                        want.append((kind_, m, named, (b, None)))
                        drawn[kind_][m] = list(o[len(o) - n_in:])
                    continue
                for j in sorted(self.frecs):
                    v = self.f_view(self.frecs[j], s, routes, ROUTE_MAX, kind=kind)
                    speak = [k_ in v['named'] for k_ in keys]
                    if any(speak):
                        fb.check(v, self.executed, s)
                        want.append((kind_, j, speak, (fb.aligned_head(v, s, j) if mode == 'o' else fb.text(v, s, j),
                                                      tuple(fb.aligned(v, s, candidates, j)) if mode else None)))
                v = self.f_view(self.fall, s, routes, ROUTE_MAX, kind=kind, max_lines=POOL_MAX)
                b = fb.text(v, s, None)
                if b:
                    want.append((kind_, None, [k_ in v['named'] for k_ in keys], (fb.aligned_head(v, s) if mode == 'o' else b,
                                                                                   tuple(fb.aligned(v, s, candidates)) if mode else None)))
            blocks = [('', None)] + sorted({b for _, _, _, b in want}, key=str)   # one scoring call per different text; '' = no memory
            lq = dict(zip(blocks, self.score_jobs(sys_prompt, context, candidates, blocks)))
            self.counters['n_teacher_calls'] += len(blocks) - 1
            log_p = lq[('', None)]
            row.update(log_p=log_p, label=gate_labels(candidates, info), n_calls=len(blocks))
            for kind in GATE_KINDS:
                row[kind] = dict(r={}, speak={}, chars={})
            for kind, (n_in, n_had) in many_n.items():
                row[kind].update(attempts_in=n_in, attempts_had=n_had)
            for kind, o in drawn.items():
                row[kind]['orders'] = o
            for kind, j, speak, b in want:
                r = [q - p_ for q, p_ in zip(lq[b], log_p)]
                if j is None:
                    row[kind].update(one=r, one_speak=speak, one_chars=len(b[0]) + sum(len(c) for c in b[1] or ()))
                else:
                    row[kind]['r'][j], row[kind]['speak'][j], row[kind]['chars'][j] = r, speak, len(b[0]) + sum(len(c) for c in b[1] or ())
        with open(GATE_OUT, 'a') as f_:
            f_.write(json.dumps(row) + '\n')
        n = len(candidates)      # the trace entry of a played step, with the saved choice
        self._n_base, self._injected, self._score_injected, self._rt_log = sv.get('n_proposed'), list(sv.get('injected') or []), [], {}
        self._tried_this_episode.add(sv['action'])
        self._add_to_game_history(state_node, sv['action'], '', info)
        self.trace.append(dict(state_key=s, candidates=candidates, log_p=sv['log_p'], r={}, masked_trials=[], n_skills={}, R=[0.0] * n,
                               cases=None, ema_same_dir=None, log_q=None, scores=sv['log_p'], chosen=sv['chosen'],
                               base_choice=sv.get('base_choice', 0), proposal_raw='', env_n=self.env_n))
        return sv['action'], ''

    def endc_at(self, j, here):
        """JR_ENDC / JR_ENDX: the end fact of holder j if it is said at the situation `here` (pooled: any situation of its location)."""
        ef = self.endc_fact.get(j)
        if ef is None or here is None:
            return None
        return ef if (loc_of(here) == ef[0] if ef[0] is not None else here == ef[3]) else None

    def gone(self, x):
        """JR_DROP: is the step this fact describes already behind the agent in this attempt?  (the test of block_of)"""
        if DROP2 and x.get('source') == 'score':     # its (place, score change) event: has this attempt already got it?
            m = re.search(r'gives score ([+-]?\d+(?:\.\d+)?)\.?$', x['text'])
            if NTH and m:
                return self.score_count[(x['key'], float(m.group(1)))] >= self.score_rank().get(id(x), 1)
            return bool(m) and (x['key'], float(m.group(1))) in self.done_scored
        if SAME and x.get('source') != 'score':      # used up only by its own reply; no record to compare with: by the try
            rep = replies_of(x)
            if rep:
                return any((x['key'], a, r) in self.got for a, r in rep)
        return any((x['key'], a) in self.executed for a in acts_of(x))

    def away(self, facts, here):
        """JR_VISIT: a fact filed at ANOTHER place is shown (with its way) only if the agent has not been at that place yet in this
        attempt, or it states a score the attempt has not got yet (JR_VISIT=2: only the latter, "a way leads to a score").
        Facts filed at the current place are untouched."""
        if not VISIT:
            return facts
        return [x for x in facts if x['key'] == here or (VISIT == 1 and x['key'] not in self.visited)
                or (x.get('source') == 'score' and id(x) not in self.endscore and not self.gone(x))]

    def shown(self, j, here=None, scoring=False):
        """The facts of episode j that can be written in a block (JR_NOMOVE: without the bare move facts)."""
        facts = self.skills[j]
        if NOMOVE:
            mv = self.moves.get(j, ())
            facts = [x for x in facts if not (x.get('source') != 'score' and x.get('type') == 'sequence' and any((x['key'], a) in mv for a in acts_of(x)))]
        if SFIRST:      # a score fact recorded by an earlier attempt is not repeated in the block of a later one
            first = self.score_first()   # (JR_SFIRST=2: only at the place of the fact; elsewhere the copy still shows the way)
            facts = [x for x in facts if not (x.get('source') == 'score' and first.get(score_id(x), j) != j
                                              and (SFIRST == 1 or x['key'] == here))]
        if NOEFFC:      # "x here gives no change" against a step in which x did something here: not asserted
            keep = [x for x in facts if not (x.get('type') == 'no_effect' and any((x['key'], a_) in WORKED for a_ in acts_of(x)))]
            if len(keep) != len(facts):
                self.counters['n_noeffc_dropped'] = self.counters.get('n_noeffc_dropped', 0) + len(facts) - len(keep)
            facts = keep
        if j in self.term:
            facts = facts + [self.term[j]]
        if ENDC:
            hide = self.endc_hide.get(j)
            if hide:        # the step that ended attempt j: one sample, or contradicted by the memory's other steps
                keep = [x for x in facts if id(x) not in hide]
                if len(keep) != len(facts):
                    self.counters['n_endc_hidden'] = self.counters.get('n_endc_hidden', 0) + len(facts) - len(keep)
                facts = keep
            ef = self.endc_at(j, here)
            if scoring and ef:     # a regularity: said at every situation of the location (JR_ENDX: or at the exact situation of the end step)
                facts = facts + [dict(key=here, type='end', source='end', act=ef[1], text=ef[2], trial=j)]
            pf = self.endp_fact.get(j)
            if scoring and pf and here == pf[0]:      # JR_ENDP: the entry of the place where the attempts ended
                facts = facts + [dict(key=here, type='end', source='end', act=pf[1], text=pf[2], trial=j)]
        return facts

    def score_rank(self):
        """JR_NTH: id(score fact) -> its rank among the score facts of the same (place, score change) of its own attempt
        (the score facts of an attempt are written in step order)."""
        key = tuple(sorted(self.skills))
        if getattr(self, '_nth_key', None) != key:
            self._nth_key, self._nth = key, {}
            for j in key:
                seen = Counter()
                for x in sorted((x for x in self.skills[j] if x.get('source') == 'score'), key=lambda x: min(x.get('evidence') or [0])):
                    e_ = (x['key'], score_id(x)[2])
                    seen[e_] += 1
                    self._nth[id(x)] = seen[e_]
            print(f'JR_NTH: {sum(1 for v in self._nth.values() if v > 1)} score facts of rank 2+', flush=True)
        return self._nth

    def score_first(self):
        """JR_SFIRST: score fact (place, action, score change) -> the earliest attempt that holds it."""
        key = tuple(sorted(self.skills))
        if getattr(self, '_sf_key', None) != key:
            self._sf_key, self._sf = key, {}
            for j in key:
                for x in self.skills[j]:
                    if x.get('source') == 'score':
                        self._sf.setdefault(score_id(x), j)
            n = sum(1 for j in key for x in self.skills[j] if x.get('source') == 'score' and self._sf[score_id(x)] != j)
            print(f'JR_SFIRST: {len(self._sf)} score facts, {n} repeats left out', flush=True)
        return self._sf

    def after_step(self, prev_info, info, done):
        super().after_step(prev_info, info, done)
        tr = self.trace[-1]
        if FKIND:       # what the game listed as possible before this step (f_build recfront)
            tr['valid'] = list(prev_info.get('valid') or [])
        if DELTA and tr.get('no_change') and tr.get('world_change'):
            # the reply repeats the previous reply ("Taken." after "Taken.") but the look / inventory probe changed:
            # the step did work; the record carries the reply, not "(no change)"
            tr['delta'] = (self.recent[-1][1] or '').strip()
            tr['no_change'] = False
            self.counters['n_no_change'] -= 1
            self.counters['n_delta_fixed'] = self.counters.get('n_delta_fixed', 0) + 1
        if info.get('score') != prev_info.get('score') and None not in (info.get('score'), prev_info.get('score')):
            self.score_count[(tr['state_key'], float(info['score'] - prev_info['score']))] += 1
        act, rep = norm(tr['candidates'][tr['chosen']]), first1(tr.get('delta'))
        self.got.add((tr['state_key'], act, rep))
        if info.get('state_key') == tr['state_key']:
            sit = (tr['state_key'], prev_info.get('look'), prev_info.get('inv')) if SCAP else tr['state_key']
            if not SAME or rep == self.first_reply.get((tr['state_key'], act)) or rep in self.sitrep[(sit, act)]:
                self.inplace.add((sit, act))
            elif (sit, act) not in self.inplace:
                self.counters['n_retry_open'] = self.counters.get('n_retry_open', 0) + 1     # a new reply: one more try allowed
            self.sitrep[(sit, act)].add(rep)

    def _add_to_game_history(self, state_node, action, full_response, info):
        super()._add_to_game_history(state_node, action, full_response, info)
        if JST:
            self._jst_hist.append(dict(state=jj.state_text(state_node.state, len(self._jst_hist)), action=action))

    def _jst_chat(self, model, sys_prompt, prompt, max_tokens, temperature):
        return chat_completion_with_retries(model=model, sys_prompt=sys_prompt, prompt=prompt, max_tokens=max_tokens,
                                            temperature=temperature, base_url=self.args.llm_base_url, enable_thinking=False)

    def _jst_state(self, state_node, info):
        """JR_JST: upstream JitRL's s_t at this step (one summary call per step, cached)."""
        h = self._jst_hist
        key = (self.trial, len(h))
        if self._jst_cache is not None and self._jst_cache[0] == key:
            return self._jst_cache[1]
        cur, inv = jj.state_text(state_node.state, len(h)), jj.inventory_text(info.get('inv'), len(h))
        if h:
            if getattr(self, '_jst_sum', None) is None:
                self._jst_sum = jj.load_summary(self._jst_chat)
            summary, memory_text = self._jst_sum(h, cur, self.args.llm_model, jj.SUM_TEMPERATURE, jj.SUM_MAX_TOKENS, current_inventory=inv)
            self.counters['n_jst_summary_calls'] = self.counters.get('n_jst_summary_calls', 0) + 1
            self.counters['n_jst_summary_empty'] = self.counters.get('n_jst_summary_empty', 0) + (not summary)
        else:
            summary, memory_text = jj.first_memory(inv)
        text = jj.block(summary, memory_text, jj.recent_text(h), cur)
        self._jst_cache = (key, text)
        return text

    def _jst_fit(self, sys_prompt, context, candidates, items, s, block, n_in):
        """JR_JST + JR_STCAT: the Self-teacher's one block, cut first in, first out (the oldest attempt written goes first) until its
        scoring prompt fits the context.  -> (block, attempts written)"""
        head = fb.HEAD_MANY.format(here=s) + fb.legend()
        tail = SCORING_TAIL.format(candidates='\n'.join(f'{i}. {a}' for i, a in enumerate(candidates, 1)),
                                   labels=', '.join(str(i) for i in range(1, len(candidates) + 1)))
        while True:
            n_tok, lim = jj.count_tokens(self.args.llm_base_url, self.args.llm_model, sys_prompt, context + block + tail)
            lim = JST_CTX or lim
            self.counters['jst_st_tokens_max'] = max(self.counters.get('jst_st_tokens_max', 0), n_tok)
            if n_tok + JST_MARGIN <= lim or n_in <= 1:
                self.counters['n_jst_over'] = self.counters.get('n_jst_over', 0) + (n_tok + JST_MARGIN > lim)
                return block, n_in
            used = len(block) - len(head) - len(fb.TAIL) - (n_in - 1)      # characters of the bodies written (text_many)
            block, n_new, _ = fb.text_many(items, s, used - 1)
            assert n_new == n_in - 1, (n_new, n_in)
            n_in = n_new
            self.counters['n_jst_fifo_cut'] = self.counters.get('n_jst_fifo_cut', 0) + 1

    def get_prompts(self, state_node, info=None):
        self._node = state_node
        sys_p, user, extra = super().get_prompts(state_node, info=info)
        if JST:
            user = jj.replace(user, self._jst_state(state_node, info or {}), (info or {}).get('reference', ''))
        if BASEM and getattr(self, '_guide', ''):     # JR_BASE: the method's text (baseline_agents.GuideJSONAgent)
            sys_p += f'\n\n# Guide\n{self._guide}'
        if 'P' in VLIST:        # JR_VLIST=..P: the proposal prompt reads the same header of the engine's list as the scoring prompt
            assert VHEAD_OLD in user, 'JR_VLIST: the header of the valid-action list was not found in the prompt'
            user = user.replace(VHEAD_OLD, VHEAD_NEW)
        return sys_p, user, extra

    def score(self, sys_prompt, context, candidates, skill_texts=None, block=None):
        """JR_VLIST: what the scoring call (pi_1 and every self-teacher alike, so r = log q - log p stays the effect of the memory)
        reads about the engine's valid-action list.  H: the header says what the list is; M: every candidate is marked."""
        if VLIST:
            assert self.scoring == 'label', 'JR_VLIST marks the candidate lines; it needs label scoring'
            if 'H' in VLIST:
                context = context.replace(VHEAD_OLD, VHEAD_NEW)
                assert VHEAD_NEW in context, 'JR_VLIST: the header of the valid-action list was not found in the scoring context'
            if 'M' in VLIST:
                vn = {norm(v) for v in (self._info.get('valid') or [])}
                on = [norm(c) in vn for c in candidates]
                candidates = [c + ('  [listed]' if o else '  [not listed]') for c, o in zip(candidates, on)]
                self._vlist_on = on
        if LABEL:       # JR_LABEL=A: the same request with letters as the labels
            assert self.scoring == 'label' and not skill_texts and len(candidates) <= len(LETTERS), len(candidates)
            tail = LETTER_TAIL.format(candidates='\n'.join(f'{x}. {a}' for x, a in zip(LETTERS, candidates)), labels=', '.join(LETTERS[:len(candidates)]))
            return self._letter_logprobs(sys_prompt, context + (block or '') + tail, len(candidates))
        return super().score(sys_prompt, context, candidates, skill_texts=skill_texts, block=block)

    def _letter_logprobs(self, sys_prompt, prompt, n):
        """JR_LABEL=A: _label_logprobs with the letters as the one-token labels; the rest is the same."""
        res = chat_completion_with_retries(
            model=self.args.llm_model, sys_prompt=sys_prompt, prompt=prompt, max_tokens=1,
            temperature=0.0, top_logprobs=TOP_LOGPROBS, base_url=self.args.llm_base_url, enable_thinking=False)
        try:
            top = res.choices[0].logprobs.content[0].top_logprobs
        except (AttributeError, IndexError, TypeError):
            raise RuntimeError('Label scoring returned no logprobs')
        found = {}
        for cand in top:
            tok = cand.token.strip()
            if len(tok) == 1 and tok in LETTERS[:n]:
                found.setdefault(tok, cand.logprob)
        if not found:
            self.counters['n_scoring_failures'] += 1
            raise RuntimeError(f'No candidate label in top-{TOP_LOGPROBS} logprobs')
        floor = min(c.logprob for c in top) - LABEL_FLOOR_MARGIN
        raw = []
        for x in LETTERS[:n]:
            if x not in found:
                self.counters['n_label_floor'] += 1
            raw.append(found.get(x, floor))
        z = math.log(sum(math.exp(v) for v in raw))
        return [v - z for v in raw]

    def propose(self, sys_prompt, user_prompt, valid, goal):
        if PROP == 'self' and self.frecs and SPLIT in user_prompt:      # the self-teacher proposes the candidates itself (12/31)
            here = self._info.get('state_key')
            self.visited.add(here)
            routes = routes_from(self.skeletons, here)
            block, n_in, n_had = fb.text_many([(j, self.f_view(self.frecs[j], here, routes, ROUTE_MAX)) for j in sorted(self.frecs)], here, SELF_CHARS)
            if block:
                head, tail = user_prompt.split(SPLIT)
                block = block.rstrip('\n') + F_VERB_NOTE + '\n\n'
                if os.environ.get('JR_DEBUG') and len(self.trace) in (0, 6):
                    print(f'--- JR_PROP=self proposal request, step {len(self.trace)} ---\n{head[-600:]}{block}{SPLIT}{tail[:300]}\n---', flush=True)
                candidates, raw = super().propose(sys_prompt, head + block + SPLIT + tail, valid, goal)
                self._rt_log = dict(self._rt_log, proposed_by='self')
                self.counters['f_prop_self'] = 1
                self.counters['n_self_prop_steps'] = self.counters.get('n_self_prop_steps', 0) + 1
                self.counters['n_self_prop_left_out'] = self.counters.get('n_self_prop_left_out', 0) + n_had - n_in
                return candidates, raw
        candidates, raw = super().propose(sys_prompt, user_prompt, valid, goal)
        self.visited.add(self._info.get('state_key'))
        if FKIND:
            return self.f_propose(candidates, raw, sys_prompt)
        if not PM or not any(self.skills.values()):
            return candidates, raw
        here = self._info.get('state_key')
        routes = routes_from(self.skeletons, here)
        pool = [(len(routes.get(x['key'], [0] * 99)), -j, i, x) for j in sorted(self.skills) for i, x in enumerate(self.away(self.shown(j, here), here))]
        pool = sorted((t for t in pool if t[0] <= PD), key=lambda t: t[:3])
        facts = [t[3] for t in (pool[:POOL_MAX] if POOL_MAX else pool)]
        if not facts:
            return candidates, raw
        block = block_of(facts, here, routes, self.executed if DONE or DROP else None, drop=DROP, scored=self.done_scored if DROP2 else None,
                         gonefn=self.gone if SAME or NTH else None)
        if block is None:
            return candidates, raw
        if PVERB:
            block = block.rstrip('\n') + VERB_NOTE + '\n'
            pfacts = [x for x in facts if not self.gone(x)] if DROP else facts
        k0 = self.args.top_actions
        self.args.top_actions = PM
        try:
            _, user_m, _ = super().get_prompts(self._node, info=self._info)
            rf = self._response_format()
        finally:
            self.args.top_actions = k0
        if 'P' in VLIST:
            user_m = user_m.replace(VHEAD_OLD, VHEAD_NEW)
        head, tail = user_m.split(SPLIT)
        if os.environ.get('JR_DEBUG') and len(self.trace) == 0:
            print(f'--- proposer block, step 0 ---\n{block}---', flush=True)
        res = chat_completion_with_retries(
            model=self.args.llm_model, sys_prompt=sys_prompt, prompt=head + block + SPLIT + tail, max_tokens=1500,
            temperature=self.args.llm_temperature, response_format=rf, base_url=self.args.llm_base_url,
            enable_thinking=False, seed=(self.seed * 1000 + len(self.trace)) * 10 + 1)
        parsed = extract_json_from_response(response_text(res)) or {}
        self.counters['n_tp_calls'] = self.counters.get('n_tp_calls', 0) + 1
        taken, added = {norm(c) for c in candidates}, []
        for i in range(1, PM + 1):
            o = clean(parsed.get(f'option{i}'))
            if o and norm(o) not in taken:
                if PVERB and not speaks_of(pfacts, here, routes, [o])[0]:
                    self.counters['n_tp_unbacked'] = self.counters.get('n_tp_unbacked', 0) + 1
                    continue
                taken.add(norm(o))
                added.append(o)
        self._injected = self._injected + added   # logged as the step's `injected` / `injected_chosen`
        self.counters['n_injected'] += len(added)
        return candidates + added, raw

    def teacher_terms(self, sys_prompt, context, candidates, s, log_p):
        if FKIND:
            return self.f_terms(sys_prompt, context, candidates, s, log_p)
        assert not self.env_notes and not self.score_block and self.use_mask == MASK
        routes = routes_from(self.skeletons, s)
        if FRONT:
            if self.trace and self.trace[-1]['state_key'] != s:      # the last action moved the agent: a move command
                self.movecmd.add(norm(self.trace[-1]['candidates'][self.trace[-1]['chosen']]))
            CUR.update(agent=self, cands=list(candidates), s=s, log_p=list(log_p))
        ratios, r_all, masked = [], {}, []
        own = {}     # JR_LOCAL: self-teacher -> per candidate, does it hold a fact filed here about that action
        self._own = {}
        if STALL:
            assert RAW and DROP and self.beta == 1.0 and self.eps == 0.0
            self._r_raw, self._r_full, self._open_here = {}, {}, None
            self.visited.add(s)
            pool, seen_ = [], set()
            for j in sorted(self.skills):
                for i, x in enumerate(self.away(self.shown(j, s, scoring=True), s)):
                    if not self.gone(x) and (x['key'], x['text']) not in seen_:
                        seen_.add((x['key'], x['text']))
                        pool.append((len(routes.get(x['key'], [0] * 99)), -j, i, x))
            pool.sort(key=lambda t: t[:3])
            facts = [t[3] for t in (pool[:POOL_MAX] if POOL_MAX else pool)]
            js = sorted(self.skills)
            if not facts:
                return [(j, None) for j in js], {}, []
            block = block_of(facts, s, routes, None)
            self.counters['n_stall_facts'] = self.counters.get('n_stall_facts', 0) + len(facts)
            self.counters['n_stall_cut'] = self.counters.get('n_stall_cut', 0) + len(pool) - len(facts)
            self.counters['n_stall_chars_max'] = max(self.counters.get('n_stall_chars_max', 0), len(block))
            if os.environ.get('JR_DEBUG') and len(self.trace) in (0, 6):
                print(f'--- JR_STALL block, step {len(self.trace)} ---\n{block}---', flush=True)
            lq = self.score(sys_prompt, context, candidates, block=block)
            self.counters['n_teacher_calls'] += 1
            r = [q - p_ for q, p_ in zip(lq, log_p)]
            return [(j, r if j == js[-1] else None) for j in js], {js[-1]: r}, []
        # JR_SREC: is a score that this attempt has not got yet filed at this place, in anybody's memory?
        open_here = SREC and any(x['key'] == s and x.get('source') == 'score' and id(x) not in self.endscore and not self.gone(x)
                                 for fs in self.skills.values() for x in fs)
        self._open_here = bool(open_here) if SREC else None
        sit = (s, self._info.get('look'), self._info.get('inv')) if SCAP else s
        used = [(sit, norm(c)) in (self.inplace if KCAP else self.executed) for c in candidates] if CAP else None
        self._r_raw, self._r_full = {}, {}
        self.visited.add(s)
        for j in sorted(self.skills):
            facts = self.away(self.shown(j, s, scoring=True), s)
            if not facts:
                ratios.append((j, None))
                continue
            if self.use_mask and (j, s) in self.mask_off:   # the method's mask, as in the repo's teacher_terms
                masked.append(j)
                ratios.append((j, None))
                continue
            block = block_of(facts, s, routes, self.executed if DONE or DROP else None, drop=DROP, scored=self.done_scored if DROP2 else None,
                             gonefn=self.gone if SAME or NTH else None)
            if block is None:
                ratios.append((j, None))
                continue
            if INF:   # the facts the block shows (used ones already left out); no named candidate: silent, not called
                kept = [x for x in facts if not self.gone(x)] if DROP else facts
                speak = speaks_of(kept, s, routes, candidates)
                if not any(speak):
                    ratios.append((j, None))
                    continue
                if CAND:    # the block of this call: only the facts that name an offered candidate
                    assert INF == 1 and DROP, 'JR_CAND is written for JR_INF=1 with JR_DROP'
                    named = naming(kept, s, routes, candidates)
                    self.counters['n_cand_dropped'] = self.counters.get('n_cand_dropped', 0) + len(kept) - len(named)
                    self.counters['n_cand_kept'] = self.counters.get('n_cand_kept', 0) + len(named)
                    assert named, 'JR_CAND: a candidate is named but no fact names one'
                    kept = named
                    block = block_of(kept, s, routes, None)
            if os.environ.get('JR_DEBUG') and len(self.trace) in (0, 6) and j == max(self.skills):
                print(f'--- self-teacher {j} block, step 0 ---\n{block}---', flush=True)
            lq = self.score(sys_prompt, context, candidates, block=block)
            r = [q - p for q, p in zip(lq, log_p)] if RAW else centered(lq, log_p)
            self.counters['n_teacher_calls'] += 1
            if CAP and any(used):
                self._r_raw[str(j)] = r
                r = [min(x, 0.0) if u else x for x, u in zip(r, used)]
            if INF:
                self._r_full[str(j)] = r
                r = [x if sp else 0.0 for x, sp in zip(r, speak)]
            if ENDCAP and j in self.endfacts and any(id(x) in self.endfacts[j] for x in kept):
                rest = speaks_of([x for x in kept if id(x) not in self.endfacts[j]], s, routes, candidates)   # what its other facts name
                for i in range(len(candidates)):
                    if r[i] > 0 and not rest[i]:
                        r[i] = 0.0
                        self.counters['n_endcap'] = self.counters.get('n_endcap', 0) + 1
            if ENDC and self.endc_at(j, s):
                for i, c in enumerate(candidates):
                    if norm(c) == self.endc_fact[j][1]:
                        if r[i] > 0:
                            r[i] = 0.0
                        self.counters['n_endc_said'] = self.counters.get('n_endc_said', 0) + 1
                        self.counters['n_endc_lowered'] = self.counters.get('n_endc_lowered', 0) + (r[i] < -1)
            if ENDP and j in self.endp_fact and self.endp_fact[j][0] == s:
                for i, c in enumerate(candidates):
                    if norm(c) == self.endp_fact[j][1]:
                        if r[i] > 0:
                            r[i] = 0.0
                        self.counters['n_endp_said'] = self.counters.get('n_endp_said', 0) + 1
                        self.counters['n_endp_lowered'] = self.counters.get('n_endp_lowered', 0) + (r[i] < -1)
            if SREC and not open_here:   # no score is open here: only the first move of a way to an open score can be raised
                up = {m for x in kept if x['key'] != s and x.get('source') == 'score' and id(x) not in self.endscore
                      and routes.get(x['key']) and len(routes[x['key']]) <= ROUTE_MAX for m in first_moves(routes, x['key'])}
                for i, c in enumerate(candidates):
                    if r[i] > 0 and norm(c) not in up:
                        r[i] = 0.0
                        self.counters['n_srec_capped'] = self.counters.get('n_srec_capped', 0) + 1
            if LOCAL:   # the candidates this self-teacher knows first-hand: the own action of a fact it holds at this place
                acts = {a for x in kept if x['key'] == s and (not SREC or open_here or x.get('source') in ('score', 'end')) for a in acts_of(x)}
                own[j] = [norm(c) in acts for c in candidates]
            r_all[j] = r
            ratios.append((j, r))
        if LOCAL and own:   # where somebody knows a candidate first-hand, the others (copies elsewhere, ways) do not speak about it
            owned = [any(o[i] for o in own.values()) for i in range(len(candidates))]
            for j, r in r_all.items():
                for i, ow in enumerate(owned):
                    if ow and not own[j][i] and r[i]:
                        r[i] = 0.0
                        self.counters['n_local_muted'] = self.counters.get('n_local_muted', 0) + 1
            self._own = {str(j): [i for i, o in enumerate(v) if o] for j, v in own.items() if any(v)}
        return ratios, r_all, masked

    def observe(self, prev_observation, observation):
        d = super().observe(prev_observation, observation)
        if CAP and getattr(self, '_r_raw', None):
            self.trace[-1]['r_raw'] = self._r_raw
        if INF and getattr(self, '_r_full', None):
            self.trace[-1]['r_full'] = self._r_full
        if ORDER and getattr(self, '_orders', None):
            self.trace[-1]['orders'], self.trace[-1]['order_had'] = self._orders, self._order_had
        self._orders = None
        if (RENV or FNULL) and getattr(self, '_r_p', None):
            self.trace[-1]['r_p'], self.trace[-1]['r_ref'] = self._r_p, self._r_ref
        self._r_p, self._r_ref = {}, {}
        if CENT and getattr(self, '_r_shift', None):
            self.trace[-1]['r_shift'] = self._r_shift
        self._r_shift = {}
        if LOCAL and getattr(self, '_own', None):
            self.trace[-1]['own'] = self._own
        if SREC and getattr(self, '_open_here', None) is not None:
            self.trace[-1]['open_here'] = self._open_here
        if FRONT and getattr(self, '_front', None):
            self.trace[-1]['front'] = self._front
            self._front = None
        if 'M' in VLIST and getattr(self, '_vlist_on', None) is not None:
            self.trace[-1]['listed'] = self._vlist_on      # per candidate: is it on the engine's list (as the scoring prompt said)
            self._vlist_on = None
        self._r_raw, self._r_full = {}, {}
        return d


if variant != 'score':
    run_text.TextSkillAgent = RelAgent
if NOEFFC:
    _score_events_w = run_text.score_events

    def score_events_worked(steps, ended):
        for i_, t in enumerate(steps):
            moved = i_ + 1 < len(steps) and steps[i_ + 1]['state_key'] != t['state_key']
            if t.get('world_change') or (t.get('reward') and not NOSCORE) or moved:
                WORKED.add((t['state_key'], norm(t['action'])))
        return _score_events_w(steps, ended)
    run_text.score_events = score_events_worked
if ENDCAP:
    _score_events0 = run_text.score_events

    def score_events_len(steps, ended):
        k = 0      # the last stay: the steps at the place where the attempt ended, back to the arrival there
        while k < len(steps) and steps[-1 - k]['state_key'] == steps[-1]['state_key']:
            k += 1
        ENDS.append((bool(ended), len(steps), {(t['state_key'], norm(t['action'])) for t in steps[-max(k, END_WINDOW):]} if steps else set()))
        return _score_events0(steps, ended)
    run_text.score_events = score_events_len
if ENDC:
    _score_events_c = run_text.score_events

    def score_events_endc(steps, ended):
        ENDC_LOG.append((bool(ended), [(t['state_key'], norm(t['action'])) for t in steps]))
        return _score_events_c(steps, ended)
    run_text.score_events = score_events_endc
if END:
    _score_events = run_text.score_events

    def score_events(steps, ended):
        TERMS.append((steps[-1]['state_key'], steps[-1]['action']) if ended and steps else None)
        return _score_events(steps, ended)
    run_text.score_events = score_events
    print('JR_END: the step that ended an earlier attempt is written as a fact of that attempt ("<action> here gives game over.")', flush=True)
if VISIT:
    print('JR_VISIT: facts of a place already visited in this attempt are not shown from elsewhere, except a score not got yet', flush=True)
    if VISIT == 2:
        print('JR_VISIT=2: from elsewhere only a score not got yet is shown (a way leads to a score)', flush=True)
if DROP2:
    print('JR_DROP=2: a score fact is used up when this attempt already got its (place, score change), not when its action was merely tried', flush=True)
if PVERB:
    print('JR_PVERB: a self-teacher proposal is kept only if its own block names it for the current place', flush=True)
if NOMOVE:
    print('JR_NOMOVE: a fact that only says where a move leads is not a line of its own; moves are written as ways', flush=True)
if INF:
    print(f"JR_INF={INF}: a self-teacher speaks only about the candidates its block names "
          f"({ {2: 'facts filed here', 3: 'a fact filed anywhere holds every content word of the candidate, or the first move of a shown way'}.get(INF, 'facts filed here, or the first move of a shown way') }); others: silent", flush=True)
if FRONT:
    import agent_skill as _as  # noqa: E402
    _acc = _as.accumulate

    def accumulate_front(ratios, rule, lam, eps, n, weights=None):
        R, cases, same = _acc(ratios, rule, lam, eps, n, weights=weights)
        ag = CUR.get('agent')
        if STALL or ag is None or len(CUR['cands']) != n:
            return R, cases, same
        cands, s_, log_p = CUR['cands'], CUR['s'], CUR['log_p']
        sc = [lp + ag.beta * x for lp, x in zip(log_p, R)]
        a = max(range(n), key=lambda i: sc[i])
        tried = lambda c: (s_, norm(c)) in ag.tried_before or (s_, norm(c)) in ag.executed  # noqa: E731
        ag._front = None
        again = (s_, norm(cands[a])) in ag.executed if FRONT == 2 else tried(cands[a])
        if again and R[a] <= eps:      # a repeat that no self-teacher backs
            F = [i for i in range(n) if norm(cands[i]) in ag.movecmd and not tried(cands[i]) and R[i] >= -eps]
            if F:
                f_ = max(F, key=lambda i: sc[i])
                R = list(R)
                R[f_] += (sc[a] - sc[f_]) / ag.beta + 0.01
                ag._front = dict(instead_of=cands[a], took=cands[f_], gap=round(sc[a] - sc[f_], 2))
                ag.counters['n_front'] = ag.counters.get('n_front', 0) + 1
        return R, cases, same
    _as.accumulate = accumulate_front
    print(f"JR_FRONT={FRONT}: a repeat ({'of this attempt' if FRONT == 2 else 'of any attempt'}) that no self-teacher backs gives way to an untried move command at this place", flush=True)
if DONE or DROP or NOMOVE or FRONT:
    from evidence import EvidenceTable  # noqa: E402
    _add_trial = EvidenceTable.add_trial

    def add_trial(self, *a, **k):
        new = _add_trial(self, *a, **k)
        for r in self.records[len(REC):]:
            REC[r['id']] = r
        return new
    EvidenceTable.add_trial = add_trial
if variant.startswith('relseq'):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from jr_seq import score_skills_seq  # noqa: E402
    run_text.score_skills = score_skills_seq
if os.environ.get('JR_STRICT'):
    # the valid-action list worded as the upstream JitRL actor words it (jr_pi1.py strict); everything else unchanged
    STRICT = ('REFERENCE ACTIONS (ONLY VALID ACTIONS):\n{valid}\n\n**STRICT REQUIREMENT**: These are the ONLY valid actions for the '
              'current state. You MUST select your actions EXCLUSIVELY from this list. Any action not in this list is INVALID and '
              'will be rejected by the game. Do NOT create, modify, or suggest any custom actions.**')
    _make_env0 = run_text.make_env

    def make_env_strict(plan, task, seed, roms=None):
        env = _make_env0(plan, task, seed, roms=roms)
        _info = env._info

        def info(raw, done):
            d = _info(raw, done)
            d['reference'] = STRICT.format(valid=str(d['valid']) if d['valid'] else '(none detected)')
            return d
        env._info = info
        return env
    run_text.make_env = make_env_strict
    print('JR_STRICT: the valid-action list is shown with the upstream JitRL wording (only these actions)', flush=True)
EXACT, PLACE = bool(os.environ.get('JR_EXACT')), bool(os.environ.get('JR_PLACE'))
DESC = bool(os.environ.get('JR_DESC'))    # place key = room name + a short tag of the first words of its description (observable)
assert not (DESC and EXACT) and (PLACE or not DESC), 'JR_DESC goes with JR_PLACE, not with JR_EXACT'
if DELTA:
    print('JR_DELTA: a step whose reply repeats the previous reply is recorded as changed when the look / inventory probe changed', flush=True)
if EXACT or PLACE:
    import skills as _skills  # noqa: E402
    from evidence import EvidenceTable as _ET  # noqa: E402
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from jr_place import about, desc_key, steps_of  # noqa: E402
    LAST = {}
    _make_env1 = run_text.make_env

    def make_env_exact(plan, task, seed, roms=None):
        env = _make_env1(plan, task, seed, roms=roms)
        _info1 = env._info

        def info(raw, done):
            d = _info1(raw, done)
            loc = env.env.get_player_location()
            if EXACT and loc is not None:
                d['state_key'] = f"{d['state_key']} #{loc.num}"
            if DESC:
                d['state_key'] = desc_key(d['state_key'], d.get('look'), LAST.get('key'))
            LAST['key'] = d['state_key']
            return d
        env._info = info
        return env
    run_text.make_env = make_env_exact
    _add_trial1 = _ET.add_trial

    def add_trial_exact(self, trial, buffer, *a, **k):
        out = _add_trial1(self, trial, buffer, *a, **k)
        n = len(buffer)
        key_at = lambda t: buffer[t][0] if t < n else (LAST.get('key') or buffer[-1][0])   # after the last step: the final place
        for r in out:   # the place of every follow-up step, and the place after each step
            t = r['step']
            r['after'] = key_at(t + 1)
            for i, fo in enumerate(r['follow']):
                fo['key'], fo['after'] = key_at(t + 1 + i), key_at(t + 2 + i)
        return out
    _ET.add_trial = add_trial_exact
    _validate1 = _skills.validate

    def validate_exact(items, new_records, trial):
        kept, dropped = _validate1(items, new_records, trial)
        by_id = {r['id']: r for r in new_records}
        for x in kept:   # the step of its own record the sentence is about: that step's place and action (jr_place.py)
            x['key'], x['act'] = about(x['type'], x['text'], steps_of(by_id[x['evidence'][0]]))
        return kept, dropped
    _skills.validate = validate_exact
    print(('JR_EXACT: place key = "<name> #<room number>"; ' if EXACT else 'JR_PLACE: ') + 'each fact filed under the place where its content holds', flush=True)
    if DESC:
        print('JR_DESC: place key = "<name> #<tag of the first words of the room description>"', flush=True)
if os.environ.get('JR_ENV_SEED') == 'default':
    # the upstream JitRL protocol: its env never passes the seed on, so every episode runs in jericho's default-seed
    # world (zork1 12, zork3 0, library 0). Here the seed is dropped for the game only; the LLM seeds stay per episode.
    _make_env = run_text.make_env
    run_text.make_env = lambda plan, task, seed, roms=None: _make_env(plan, task, None, roms=roms)
    print('JR_ENV_SEED=default: the game runs with jericho\'s default seed in every episode', flush=True)
if NOSCORE:
    _GAME_SCORE = re.compile(r'\s*\[?\s*your score has (?:just )?(?:gone|went) (?:up|down)[^.\]]*\.?\s*\]?', re.IGNORECASE)
    _make_env_ns = run_text.make_env
    NS_CUT = Counter()

    def make_env_noscore(plan, task, seed, roms=None):
        env = _make_env_ns(plan, task, seed, roms=roms)
        _reset, _step = env.reset, env.step

        def strip(t):
            out, n = _GAME_SCORE.subn('', t or '')
            NS_CUT['n'] += n
            return out.strip()

        def reset():
            obs, info = _reset()
            return strip(obs), info

        def step(action):
            obs, reward, done, info = _step(action)
            if done:
                print(f"JR_NOSCORE: score messages removed so far: {NS_CUT['n']}", flush=True)
            return strip(obs), reward, done, info
        env.reset, env.step = reset, step
        return env
    run_text.make_env = make_env_noscore
    print('JR_NOSCORE: no score facts; the game\'s score messages are removed from every reply', flush=True)
if os.environ.get('JR_JVALID'):
    # the upstream JitRL driver's hand-added valid action of library (jr_jvalid.py): the list our agent reads = the list JitRL reads
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import jr_jvalid as _jv  # noqa: E402
    _make_env_jv = run_text.make_env
    JV_N = Counter()

    def make_env_jvalid(plan, task, seed, roms=None):
        if JV_N['n']:
            print(f"JR_JVALID: '{_jv.ADDED}' added to the valid-action list at {JV_N['n']} steps so far", flush=True)
        return _jv.wrap(_make_env_jv(plan, task, seed, roms=roms), JV_N)
    run_text.make_env = make_env_jvalid
    print(f"JR_JVALID: the valid-action list is the upstream JitRL driver's ('{_jv.ADDED}' added when the reply mentions the technician)", flush=True)
if os.environ.get('JR_XPRI'):
    # the exploration sentence of the upstream JitRL actor system prompt (jitrl_agent.py), appended to the repo's system
    # prompt; pi_1 and every self-teacher read the same system prompt, so it moves pi_1's prior only
    import agent_text as _at  # noqa: E402
    _at.SYS['jericho'] += ("\n\n**EXPLORATION PRIORITY**: When you arrive at a NEW location you haven't fully explored before, "
                           "you MUST thoroughly explore it FIRST before leaving.")
    print('JR_XPRI: the actor system prompt ends with the upstream JitRL exploration-priority sentence', flush=True)
if os.environ.get('JR_SYSX'):
    # one more sentence at the end of the actor's SYSTEM prompt.  The system prompt is read by pi_1's proposal call, by the
    # scoring call of pi_1 and of every self-teacher, and by the self-teacher's proposal call (JR_PM), so log q - log p keeps
    # its meaning.  Why: the repo's line "Don't repeat actions that had no effect or create loops" stands in the proposal
    # prompt only; the scoring prompt (system prompt + context + candidates), which picks the action, never reads it.
    #   B  that repo line itself          A  a general anti-idle sentence (no game word; probe k89_sys.py)
    import agent_text as _at  # noqa: E402
    _SX = dict(
        B="Don't repeat actions that had no effect or create loops.",
        A=("RECENT STEPS show what you have already tried. Do not choose an action again, or a rewording of it, when it changed "
           "nothing before. When your last few actions produced nothing new, do something you have not tried yet or move on to "
           "a part of the environment you have not explored."))
    # AE (12/26): A, and what the end of an attempt is.  A rule of the environment, not a statement about any action: the
    # records of f_build.py mark the steps before an end, and nothing in the prompt said what an end costs.
    # Tested with the gate only (g5: 24 steps, gate.py --sysx AE): the log ratios of the marked records did not move
    # (coord/BOARD.md, 12/26 17:58).  No arm uses it.
    _SX['AE'] = _SX['A'] + (" The environment can end an attempt before the step limit. After that nothing more can be done "
                            "in that attempt.")
    _at.SYS['jericho'] += '\n\n' + _SX[os.environ['JR_SYSX']]
    print(f"JR_SYSX={os.environ['JR_SYSX']}: the actor system prompt ends with: {_SX[os.environ['JR_SYSX']]}", flush=True)
if FKIND:
    _score_events_f = run_text.score_events

    def score_events_f(steps, ended):
        F_LOG.append((bool(ended), steps))
        return _score_events_f(steps, ended)
    run_text.score_events = score_events_f
    _GS = re.compile(r'\s*\[?\s*your score has (?:just )?(?:gone|went) (?:up|down)[^.\]]*\.?\s*\]?', re.IGNORECASE)

    def plain_game():
        """A fresh game of this stream's task in jericho's default-seed world (what JR_ENV_SEED=default plays)."""
        assert os.environ.get('JR_ENV_SEED') == 'default' and ids.isdigit(), 'the engine is replayed in the default-seed world, one task per process'
        from envs_text import JerichoGame  # noqa: E402
        plan = json.loads(run_text.PLANS['jericho'].read_text())
        return JerichoGame(Path(run_text.DEFAULT_ROMS) / {t_['index']: t_ for t_ in plan['tasks']}[int(ids)]['rom'], None)

    def valid_lists(steps):
        """JR_VALID_CACHE: per step of a saved attempt, the game's list of possible actions before that step (None: the steps
        hold it themselves, or no cache directory is given).  Read from the engine by replaying the saved actions."""
        if not steps or steps[0].get('valid') is not None or not VCACHE:
            return None
        import hashlib  # noqa: E402
        f = Path(VCACHE) / f"{ids}_{hashlib.sha1(chr(10).join(s_['action'] for s_ in steps).encode()).hexdigest()[:20]}.json"
        if f.exists():
            return json.loads(f.read_text())
        g, out_ = plain_game(), []
        try:
            obs = g.env.reset()[0]
            for s_ in steps:
                assert fb.one_line(_GS.sub('', obs)) == fb.one_line(s_['observation']), 'JR_VALID_CACHE: the replay differs from the saved attempt'
                out_.append(sorted(g.env.get_valid_actions()))
                obs = g.env.step(s_['action'])[0]
        finally:
            g.close()
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f'{f.name}.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(out_))
        os.replace(tmp, f)
        return out_
if GATE:
    GATE_EP = json.loads(Path(GATE).read_text())
    GATE_OUT = os.environ['JR_GATE_OUT']
    GATE_KINDS = os.environ.get('JR_GATE_F', 'rec').split(',')
    GATE_EVERY, GATE_PHASE = int(os.environ.get('JR_GATE_EVERY', '1')), int(os.environ.get('JR_GATE_PHASE', '0'))
    GATE_FROM = int(os.environ.get('JR_GATE_FROM', '0'))       # score only from this step on; negative: the last -n steps of the episode
    GATE_FROM = GATE_FROM if GATE_FROM >= 0 else max(0, len(GATE_EP['steps']) + GATE_FROM)
    GATE_ENV = {}
    assert all(k_.partition('+')[0] in fb.KINDS or k_ in fb.REF for k_ in GATE_KINDS) and all(k_.partition('+')[2] in ('', 'a', 'o', 'm') or re.fullmatch(r'p[1-9]\d*', k_.partition('+')[2]) for k_ in GATE_KINDS), GATE_KINDS     # fb.REF: reference blocks (responses not shown); '+a' / '+o': fb.aligned()
    _make_env_gate = run_text.make_env

    def make_env_gate(plan, task, seed, roms=None):
        GATE_ENV['env'] = _make_env_gate(plan, task, seed, roms=roms)
        return GATE_ENV['env']
    run_text.make_env = make_env_gate

    def gate_labels(candidates, info):
        """What the environment does with each candidate from the current state (tried on a copy of the game state, which is
        put back): the label of the offline analysis.  Nothing of it is shown to the model."""
        fz = GATE_ENV['env'].env
        saved, at = fz.get_state(), fz.get_player_location()
        out_ = []
        for c in candidates:
            obs, reward, done, _ = fz.step(c)
            loc = fz.get_player_location()
            moved = (loc.num if loc is not None else None) != (at.num if at is not None else None)
            changed = False
            if not done:
                mid = fz.get_state()
                look = (fz.step('look')[0] or '').strip()
                fz.set_state(mid)
                inv = (fz.step('inventory')[0] or '').strip()
                changed = (look, inv) != (info.get('look'), info.get('inv'))
            fz.set_state(saved)
            reply = _GS.sub('', obs or '').strip()
            out_.append(dict(reward=reward, done=bool(done), moved=moved, changed=changed,
                             refused=not (changed or moved or done) and refuses(reply, c), reply=fb.one_line(reply)[:160]))
        return out_
    print(f"JR_GATE: replaying {GATE} ({len(GATE_EP['steps'])} steps); block kinds {GATE_KINDS}; every {GATE_EVERY} step(s) -> {GATE_OUT}", flush=True)
if BASEM:
    _atomic_b = run_text.atomic

    def atomic_base(path, value):
        if isinstance(value, dict) and value.get('status') == 'complete' and 'steps' in value:
            assert BASE_RUN is not None and BASE_RUN.saved.get('baseline') == BASEM
            value = dict(value, **BASE_RUN.saved)
        return _atomic_b(path, value)
    run_text.atomic = atomic_base
run_text.main()
