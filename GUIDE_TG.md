# GUIDE: text-game 실험 — EMA nomask vs wmean nomask (Jericho + ScienceWorld, 세 서버)

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 지침이다. 사용자에게는 **한국어로**, 시각은 **KST(UTC+9)**로 보고한다. 문서와 다른 상황이 생기면 추측해서 고치지 말고 사용자에게 보고한다.

**2026-12-16 14:30 KST: 일시 중단.** 사용자 결정으로 self-teacher 실험(`GUIDE_ST.md`)을 먼저 한다. `bash tools/st.sh <server> pause_tg`로 멈추고, st 큐가 끝나면 이 큐가 자동으로 다시 시작된다. TG를 아직 시작하지 않은 서버는 `GUIDE_ST.md`를 먼저 끝낸 뒤 이 문서를 진행한다.

---

## 0. 무엇을, 왜

TM 실험(`GUIDE_TM.md`)에서 비교한 방법 중 nomask 두 arm을 새 벤치마크에서 돌린다. 메모리 구조는 TM과 같은 task 메모리다(증거 표, trial마다 skill writer, trial별 teacher).

| arm | 인자 | 식 |
|---|---|---|
| **EMA nomask** | `--accum ema --no_mask` | $R_0=0,\; R_k=(1-\lambda)R_{k-1}+\lambda r_k$, $\lambda=0.5$. skill이 없는 teacher는 건너뛴다. |
| **wmean nomask** | `--accum action_wmean --no_mask` | $R=\sum_j\lvert r_j\rvert r_j/\sum_j\lvert r_j\rvert$ |

공통 조건은 K=5 label scoring, state retrieval 없음, `--seed_llm`, β=1, task마다 연속 5 trial, trial당 최대 50 step이다. 모델은 TM과 같은 Qwen3-32B-AWQ다.

| 벤치마크 | task | 점수 |
|---|---|---|
| **Jericho** (jericho 3.3.1) | JitRL 저장소의 게임 10개(balances, deephome, detective, library, ludicorp, pentari, temple, zork1, zork3, ztuu). 게임마다 task 1개(seed 1개). | 게임 점수. 원점수와 최대 점수 대비 %. |
| **ScienceWorld** (1.2.3, simplification `easy`) | task type 30개 × test variation 앞 10개(10개보다 적은 type은 전부) = **271 task** | score 0–100(실패 시 −100은 0으로 자름)과 success(score 100). |

**순서.** 서버마다 큐 하나가 아래 4 stage를 차례로 돈다. 방법론 하나로 두 벤치마크를 끝낸 뒤 다음 방법론으로 넘어간다.

| # | stage | 결과 폴더(arm) |
|---|---|---|
| 1 | `jer_ema_nomask` | `jericho/proposed_label_ema_b1_l0.5_W2_nomask_nostate_K5_seed` |
| 2 | `sci_ema_nomask` | `sciworld/proposed_label_ema_b1_l0.5_W2_nomask_nostate_K5_seed` |
| 3 | `jer_wmean_nomask` | `jericho/proposed_label_wmean_b1_W2_nomask_nostate_K5_seed` |
| 4 | `sci_wmean_nomask` | `sciworld/proposed_label_wmean_b1_W2_nomask_nostate_K5_seed` |

결과는 `experiments/textgame_skill_sd/runs/tg/<server>/<bench>/<arm>/<게임 또는 task type>/results/task_<index>_run_<trial>.json`에 쌓인다.

### 0.1 ALFWorld 구현과 다른 점 (환경에 맞춘 부분만)

- 방법(점수 계산, 누적, teacher, skill writer 규칙)은 ALFWorld 코드를 그대로 import한다(`agent_skill.SkillAgent`, `evidence.EvidenceTable`, `skills.write_skills`). 고친 것은 환경 hook(`state_of`, `delta_of`)과 writer 템플릿 인자뿐이고, ALFWorld 동작은 그대로다(`test_rules.py` 통과).
- **prompt**: 목표, 최근 10 step(행동 → 반응), 인벤토리, 위치 묘사, 현재 관찰, 입력 가능한 명령을 보여 준다. 명령은 Jericho에서는 엔진이 찾은 valid action이고, ScienceWorld에서는 action template과 보이는 물체다. ScienceWorld의 전체 valid 조합은 방마다 100–1000개라 prompt에 넣지 않는다. ALFWorld처럼 매 step LLM 요약을 부르지는 않는다.
- **후보**: K개 제안을 쓰인 그대로 쓴다. valid 목록으로 고치지 않는데, 두 parser 모두 목록 밖 명령도 받기 때문이다(`teleport to kitchen`, `pick up the thermometer` 등). 받지 않는 명령은 parser 메시지가 반응으로 돌아오고 (no change) 기록이 된다. 목록 밖 후보 수는 `n_offlist_candidates`로 기록만 한다. ScienceWorld의 `reset task`는 후보에서 뺀다.
- **state key** = 현재 위치다. Jericho는 엔진의 방 객체 이름, ScienceWorld는 `This room is called the X`의 X다. **Δs** = 이전 관찰과 같거나 `Nothing happens.` / `No known action matches that input.`이면 (no change)다.
- skill writer에는 결과(점수, 성공)를 주지 않는다. writer prompt는 ALFWorld와 같은 규칙에 환경 문구와 예시만 바꿨다(`prompts/skill_writer_{jericho,sciworld}.txt`).

### 0.2 배정 (`assign/tg.json`, `tools/make_tg_assignment.py`)

두 arm 모두 같은 배정을 쓴다. 한 task는 두 arm에서 같은 서버, 같은 vLLM으로 돈다(짝지은 비교).

| 서버 | vLLM | Jericho | ScienceWorld | ScienceWorld arm당 상한 |
|---|---|---|---|---|
| `s5090` | RTX 5090 × 2, :8000 | 게임 0–3 (balances, deephome, detective, library) | 120 task, 12 stream | 약 14 h |
| `a3090` | RTX 3090 × 4, :8000 + :8002 | 게임 4–6 (ludicorp, pentari, temple) | 71 task, 12 stream | 약 15 h |
| `r4090` | RTX 4090 × 2, :8000 | 게임 7–9 (zork1, zork3, ztuu) | 80 task, 10 stream | 약 14 h |

- 근거: TM 실험 ALFWorld stage에서 잰 서버별 처리량(trial/h)은 s5090 151, a3090 87, r4090 106이다. text-game trial은 모두 50 step으로 같다고 보고 처리량에 비례해 나눴다. ALFWorld trial은 평균 13.9 step이었으므로, 상한은 모든 trial이 50 step을 다 쓴다고 본 값이다. 성공으로 일찍 끝나는 trial이 있으면 더 짧아진다.
- Jericho는 게임 하나가 stream 하나다(5 trial이 순서대로 돈다). stage당 약 1 h로 본다.
- **도는 중에 배정을 바꾸지 않는다.** 바꿔야 하면 사용자 승인을 받는다. 그다음 `tools/make_tg_assignment.py`의 `LAYOUT`만 고쳐 다시 만들고, `env/code.sha256`을 갱신해 commit한다.

### 0.3 반드시 지킬 것

1. **코드를 고치지 않는다.** `check`의 `code = env/code.sha256`이 ok여야 한다.
2. **LLM 설정은 TM과 같다**: vLLM 0.9.2, fp16, Qwen3-32B-AWQ, max-model-len 16384, TP 2, `--enforce-eager`.
3. 다른 실험이 GPU를 쓰고 있으면 시작하지 않고 사용자에게 보고한다(멈추는 것은 사용자가 정한다).
4. `runs/`의 결과는 사용자 확인 없이 지우지 않는다. `git add -A`는 쓰지 않는다.

---

## 1. 준비 (서버마다 한 번)

```bash
cd /workspace/boosting_exp && git pull
bash tools/tg.sh <server> setup
```

`setup`이 하는 일은 다음과 같다.
- Java 17이 없으면 apt로 설치한다(`openjdk-17-jre-headless`, ScienceWorld용).
- `.venv_tg`를 만든다(`env/requirements_textgames.txt`). ALFWorld 패키지에 click, scienceworld 1.2.3, en_core_web_sm을 더한 것이다.
- Jericho ROM 10개를 `/workspace/jericho_roms`에 둔다. `/workspace/jitrl/Jericho/jericho-games`에 있으면 복사하고, 없으면 공개 저장소(BYU-PCCL/z-machine-games)에서 받는다. sha256은 `data/jericho_10.json`과 맞춰 본다. ROM은 git에 넣지 않는다.
- 마지막에 오프라인 검사(`test_text.py`)가 `all text-game checks passed`로 끝나야 한다.

## 2. vLLM

TM 때 띄운 :8000(a3090은 :8000, :8002)이 떠 있으면 그대로 쓴다. 없으면 `bash tools/tg.sh <server> serve`로 띄운다. GPU를 다른 실험이 쓰고 있으면 띄우지 말고 보고한다.

## 3. check

```bash
bash tools/tg.sh <server> check
```

`CHECK PASSED`가 나와야 한다. vLLM down은 warn이므로 §2에서 해결한다.

## 4. smoke

```bash
bash tools/tg.sh <server> smoke
```

- 두 smoke를 돌린다. 둘 다 2 trial × 12 step이고 EMA nomask이며, 결과는 `runs/smoke_tg`에 저장된다(본 결과 아님).
  - Jericho zork1
  - ScienceWorld task 0 (boil, var 21)
- `SMOKE PASSED`가 나와야 한다. 확인하는 것은 다음과 같다.
  - server 이름, `accum=ema`, `use_mask=False`
  - teacher가 꺼진 step 0회(`masked=0`). `switched_off`는 ALFWorld nomask처럼 기록만 되고 쓰이지 않는다.
  - trial 2에서 `teacher_calls > 0`
  - teacher가 하나일 때 R = 0.5·r₁
- 보고할 것: 두 벤치마크의 trial별 걸린 시간(`COMMITTED ... t=`)과 score.

## 5. 실행

```bash
bash tools/tg.sh <server> run      # 큐를 background로 시작 (다시 실행해도 이어서 돈다)
bash tools/tg.sh <server> status
```

- 큐 로그는 `logs/tg/queue.log`, stage 로그는 `logs/tg/<stage>.log`, stream 로그는 `experiments/textgame_skill_sd/runs/tg/<server>/streams/`에 남는다.
- stream이 죽거나 1 h 동안 새 trial이 없으면 launcher가 다시 시작한다. 재시작은 stream당 20회까지다. `gave up`이나 `INCOMPLETE`가 보이면 보고한다.
- 중간 보고에는 stage별 trial 수(`status`), 재시작 횟수, `gave up` 여부를 넣는다.

## 6. 끝나면

```bash
bash tools/tg.sh <server> status   # COMPLETE <server>
bash tools/tg.sh <server> pack     # results/tg_{jer,sci}__<server>.tar.gz + tg__<server>.ENV.txt, commit
git pull --rebase && git push      # s5090은 사용자가 VS Code 터미널에서 push
```

부분 결과를 push해야 하면 pack을 그대로 쓰고, commit 메시지에 partial이라고 적는다(`git commit --amend`).

## 7. 취합 (한 곳에서)

```bash
git pull
.venv_tg/bin/python tools/tg_merge.py                 # 세 서버의 tarball
.venv_tg/bin/python tools/tg_merge.py --local s5090   # s5090은 pack 전 runs에서 읽기
```

- 표 구성
  - Jericho: 게임별 점수(Average = trial 1–5 평균, Final = trial 5)를 원점수와 최대 대비 %로 낸다. 전체 값은 게임별 %의 평균이다.
  - ScienceWorld: type별 score와 success를 Average / Final로 낸다. 전체 값은 macro(30 type 평균)와 micro(task 전체) 두 가지다.
- 숫자는 소수점 둘째 자리까지 쓴다.
- 배정, 서버, arm 인자, 중복을 검사한다. `problems`가 0이어야 한다.

## 부록: 구현 위치

| 파일 | 내용 |
|---|---|
| `experiments/textgame_skill_sd/envs_text.py` | Jericho / ScienceWorld adapter, Δs, state key |
| `experiments/textgame_skill_sd/agent_text.py` | `TextSkillAgent`(prompt, 후보). 나머지는 `agent_skill.SkillAgent` |
| `experiments/textgame_skill_sd/run_text.py` | trial loop(`run_skill.py`와 같은 protocol), 결과 JSON |
| `experiments/textgame_skill_sd/launch_text.py` | 서버의 stream 실행과 재시작 |
| `experiments/textgame_skill_sd/test_text.py` | 오프라인 검사 |
| `experiments/textgame_skill_sd/data/` | `jericho_10.json`, `sciworld_test271.json` (`tools/make_textgame_plans.py`) |
| `tools/tg.sh`, `tg_status.py`, `tg_merge.py`, `make_tg_assignment.py` | 큐, 진행, 취합, 배정 |
| `experiments/alfworld_skill_sd/agent_skill.py`, `skills.py` | 환경 hook(`state_of`, `delta_of`)과 writer `template=` 인자 추가. 기본값은 ALFWorld 그대로 |
