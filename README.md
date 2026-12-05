# boosting_exp

WebArena-Lite skill-SD experiments run outside the reference server (129 tasks × 5 trials each).
Code is an extract of the reference server's `experiment_1` (working tree of 2026-11-29, base commit 6766ee0).

- **Environment memory (specification_memory.md) on four servers (s5090, a3090, b3090, r4090):** [GUIDE_EM.md](GUIDE_EM.md)
  - One environment (WebArena site / ALFWorld room) = one stream, pinned to one server (`assign/em.json`); queue `tools/em.sh <server> <phase>`.
  - Code: `experiments/env_memory.py` (ledger, f0, deletion filter), `--env_memory` in both runners, tests `experiments/test_env_memory.py`.
- **K5 proposed on three servers (s5090, a3090, b3090):** [GUIDE_K5_proposed.md](GUIDE_K5_proposed.md)
  - Tasks are split over 7 container sets (`assign/k5_proposed.json`). Each server runs `tools/k5p.sh <server> <phase>`.
  - Changes from the 2026-11-29 extract are infrastructure only. The skill-SD method code (`agent_web.py`, `skills_web.py`, `boosting.py`, `webdelta.py`, prompts) is unchanged.
    - container set c (ports +20000)
    - `launch_skill.py --assign/--slot` (per-slot task ids)
    - `check_login.py --host_checked_by`
    - `run_skill_web.py` records `server` and `actor_url`
- boosting only / mention rule only (2-arm kit): [guideline.md](guideline.md)
