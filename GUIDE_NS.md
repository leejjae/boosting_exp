# GUIDE: Jericho, 게임 점수 없이, 식 + 침묵만 (세트 `r0`)

- 사용자에게는 **한국어로**, 시각은 **KST(UTC+9)**로 보고한다. "self-teacher"라고 쓴다.
- 문서와 다른 상황이 생기면 추측해서 고치지 말고 `coord/status/<server>.md`의 "문제"에 적는다.
- `runs/`의 결과와 백업은 지우지 않는다. `git add -A`는 쓰지 않는다.
- 코드는 `env/code.sha256`과 같아야 한다. 코드를 고쳐야 할 것 같으면 고치지 말고 status에 적는다.
- 이 실행은 `coord/queue/<server>.md`에 적혀 있을 때만 시작한다. 전체 그림은 `coord/BOARD.md`.

---

## 0. 무엇을

게임이 주는 점수를 전혀 읽지 않는 설정에서(점수 fact 없음, 응답의 점수 문장 제거, 최종 점수 비노출) 방법의 식만으로
어디까지 가는지 잰다. 선택은 한 가지뿐이다.

```
q_j(a|s) = π_θ(a|s, f_j)        self-teacher j = π_θ + 시도 j의 fact
r_j(a)   = log q_j(a|s) − log π_θ(a|s)
행동     = argmax_a [ log π_θ(a|s) + β · R(a) ],   R = r_j의 집계
```

더하는 정의는 하나다(**침묵**): f_j에 그 후보에 대한 근거가 없으면 self-teacher j는 π_θ와 같다(r_j = 0).
이전 판(v19)이 식 밖에서 쓰던 규칙(r의 상한, 탐색 규칙, 같은 장소의 fact를 가진 self-teacher만 말하게 하는 규칙)은 없다.

- 게임: Library(과제 3), Zork1(과제 7). 에피소드당 최대 50 스텝, 25 에피소드, 게임 seed는 jericho 기본값(JitRL과 같다).
- 실행 파일은 `experiments/textgame_skill_sd/pilot/jr_rel.py`다. `run_text.py`, `agent_text.py`, `agent_skill.py`는
  그대로 두고 불러와서 쓴다(파일을 고치지 않는다).
- 스트림 k는 `JR_SEED_ADD`(`assign/ns.json`의 `seed_add[k]`: 0, 100000, 200000, 50000, …)를 받는다. 같은 arm의
  스트림끼리 LLM seed가 겹치지 않게 하기 위해서다(겹치면 두 스트림이 같은 요청을 다시 보낸다).

### arm (`assign/ns.json`)

| arm | 무엇 | 집계 |
|---|---|---|
| `nmc19` | π_1만 (메모리 없음). 대조군 | 없음 |
| `nst19` | self-teacher 하나가 보이는 fact 전부를 한 블록으로 읽고 argmax log q. baseline | 없음 |
| `nc19m` | 시도별 r_j | 말하는 self-teacher의 평균, β 1.5 |
| `nc19s` | 시도별 r_j | 합, β 1 |
| `nc19e` | 시도별 r_j | EMA λ 0.5 (부른 self-teacher 순서대로), β 1.5 |

### 서버 분배

| 서버 | 스트림 |
|---|---|
| s5090 | `nmc19`, `nst19`, `nc19m`, `nc19s` × 2 게임 × 스트림 1, 2 (16개). 자기 launcher로 돈다. 이 가이드의 대상이 아니다 |
| **a3090** | `nc19e` × 2 게임 × 스트림 1, 2 / `nc19m`, `nst19` × 2 게임 × 스트림 3 / `nmc19` × 2 게임 × 스트림 3, 4 (12개, vLLM `:8000`과 `:8002`에 6개씩) |
| r4090 | 없음 (JitRL 50 에피소드를 돈다. `GUIDE_JSC0.md` 5절) |

## 1. 실행

아래에서 `<server>`는 `a3090`이다(나중에 r4090에 스트림이 배정되면 같다).

```bash
bash tools/sync.sh pull
bash tools/ns.sh <server> check        # 아무것도 바꾸지 않는다. CHECK PASSED를 확인한다
bash tools/ns.sh <server> smoke        # 첫 스트림을 2 에피소드 x 6 스텝. SMOKE PASSED를 확인한다 (3~6분)
bash tools/ns.sh <server> run          # 백그라운드로 모든 스트림을 시작한다. 다시 실행하면 이어서 돈다
bash tools/ns.sh <server> status       # 스트림별 n/25, 평균 점수, traceback 수, 재시작 수
bash tools/ns.sh <server> formula      # 저장된 에피소드가 식을 그대로 따랐는지 (아래 3절)
```

- **check가 보는 것**: 코드 hash, `.venv_tg`(jericho), ROM(`library.z5`, `zork1.z5`), 배정에 적힌 포트의 vLLM이
  `qwen3-32b` / max-model-len 16384인지, 이 서버의 스트림 수. 다른 실험 프로세스가 돌고 있으면 `note`로 알려 준다
  (실패는 아니다. 같이 돌려도 되는지는 queue에 적혀 있다).
- **smoke가 통과하는 조건**: 2 에피소드 저장, traceback 0, 식 검사 통과. 결과는 `runs/smoke_ns/`에 따로 쌓이고
  본 실행에 쓰이지 않는다.
- check나 smoke가 실패하면 run을 하지 않는다. 출력(`logs/ns_r0/smoke.log`의 끝 30줄)을 status에 적는다.
- 결과는 `experiments/textgame_skill_sd/runs/ns_r0/<server>/jericho/<arm>_s<k>/<game>/results/`에 에피소드마다 한 파일로
  쌓인다. 로그는 `logs/ns_r0/<arm>_s<k>_<game>.log`.
- 스트림 하나는 프로세스 하나다. 죽으면 30초 뒤 저장된 에피소드 다음부터 다시 시작한다(최대 10번). 재시작이
  있으면 status의 재시작 수로 보인다. 같은 스트림이 세 번 넘게 재시작하면 로그의 traceback을 status에 적는다.

### 걸리는 시간 (추정)

s5090에서 스트림 21개가 같이 돌 때 50 스텝 에피소드 하나에 약 17분이 걸렸다. a3090은 GPU가 느리고 스트림이 12개다.
25 에피소드에 8~12시간으로 본다(추정). `nc19m`, `nc19e`는 에피소드가 쌓일수록 부르는 self-teacher가 늘어 뒤로 갈수록
느려진다. status에 실제 속도(최근 에피소드의 `t=…s`)를 적어 주면 s5090이 일정을 고친다.

## 2. 멈춤과 재개

```bash
bash tools/ns.sh <server> stop         # 이 스크립트가 시작한 스트림만, 프로세스 그룹으로 내린다
bash tools/ns.sh <server> run          # 저장된 에피소드 다음부터 이어서 돈다
```

저장된 에피소드는 그대로 남는다. 도는 중이던 에피소드만 다시 돈다.

## 3. 식 검사 (`formula`)

저장된 모든 스텝에 대해 다음을 다시 계산해 본다. 하나라도 어긋나면 `VIOLATIONS`를 내고 exit 1이다.

- A: 식 밖 규칙이 개입한 흔적이 없다(탐색 규칙, r의 상한).
- B: self-teacher j의 r_j는 log q_j − log p 그대로이거나, 그 후보에 대해 침묵했으면 정확히 0이다.
- C: 저장된 R이 그 arm의 집계 규칙을 r_j에 적용한 값과 같고, 실행한 행동이 argmax [log p + β·R]이다.
- D: self-teacher가 읽는 fact와 게임 응답에 점수 문장이 없다.

`FORMULA OK`가 아니면 그 출력을 status의 "문제"에 적는다. 실행은 멈추지 않는다(s5090이 보고 정한다).

## 4. 끝나면

```bash
bash tools/ns.sh <server> status       # 모든 스트림이 25/25인지
bash tools/ns.sh <server> pack         # 식 검사 → results/ns_r0_jer__<server>.tar.gz, .ENV.txt → commit
bash tools/sync.sh push
```

- `pack`은 스트림이 하나라도 25에 못 미치면 `INCOMPLETE`로 거부한다. 그때는 그대로 두고 status에 진행 수를 적는다.
- `pack`은 식 검사가 실패해도 거부한다.
- 올라가는 것은 `results/ns_r0_jer__<server>.tar.gz`와 `.ENV.txt` 두 파일뿐이다.

## 5. 라운드 1: 규칙으로 만든 f (`assign/ns_r1.json`)

같은 스크립트에 배정 파일만 바꾼다. 결과는 `runs/ns_r1/<server>/`, 로그는 `logs/ns_r1/`에 따로 쌓인다.

```bash
export NS=assign/ns_r1.json
bash tools/ns.sh <server> check | smoke | run | status | stop | formula | pack
```

- self-teacher j가 읽는 블록을 attempt j의 저장된 스텝에서 규칙으로 만든다(`pilot/f_build.py`, `JR_F=rec | recend | recfront | recall`).
  fact writer는 부르지 않는다(`run_text.py --facts records`). 점수는 읽지 않는다.
- 선택은 식 그대로다: r_j = log q_j − log p, 블록 j가 이름을 대지 않는 후보는 정확히 0, 행동 = argmax [log p + β·집계(r)].
  `formula`가 같은 검사를 한다.
- arm: `nf46s`(recall, 합), `nf46st`(recall, 한 블록 self-teacher), `nf2s`(rec, 합), `nf46m`(recall, 평균), 그 밖은 배정 파일 참고.
- `JR_THREADS=4`: 한 스텝의 채점 호출을 4개까지 동시에 보낸다(요청 내용은 같다).
- 배경과 offline gate 결과는 `coord/BOARD.md` 6절.

## 6. 최종 후보 50 에피소드 (`assign/ns_f50.json`)

라운드 1의 스트림을 그대로 이어 50 에피소드까지 돈다. 결과는 `runs/ns_f50/<server>/`, 로그는 `logs/ns_f50/`.

```bash
export NS=assign/ns_f50.json
bash tools/ns.sh <server> check | carry | run | status | stop | formula | pack
```

- `carry`: 배정 파일의 스트림마다, 이어 갈 set(`carry_from`, 스트림에 `from`이 있으면 그것)에서 같은 스트림이 25 에피소드를 마치고
  멈춰 있으면 그 결과 파일 25개를 복사한다(원본은 그대로). 아직 25가 아니거나 돌고 있으면 건너뛴다.
- `run`: 25개가 복사된 스트림만 시작한다. 26번째 에피소드부터 같은 seed 규칙으로 이어 간다(메모리는 결과 파일에서 다시 만든다).
- arm: `nf46m`(제안: recall, 평균), `nf46st`(같은 f의 한 블록 self-teacher), `nmc19`(π_1만).
- `pilot/f_build.py`의 `recall8`, `recallA`, `recallE`, `recallE8`은 offline gate용으로 더한 종류다. 실행 arm에는 쓰지 않는다
  (기존 네 종류의 블록은 글자 단위로 그대로다).

## 7. baseline: Reflexion, AWM, ReasoningBank, EvoTest (`assign/ns_bl50.json`, 01/01)

같은 실행기(`pilot/jr_rel.py`)에 스위치 하나(`JR_BASE=<방법>`, 코드는 `pilot/jr_base.py`)를 더해 돈다. 결과는 `runs/ns_bl50/<server>/`.

```bash
export NS=assign/ns_bl50.json
bash tools/ns.sh <server> check | carry | run | status | stop | formula | pack
```

- **행동을 고르는 쪽은 π_1 그대로다.** 제안 arm `cp1`의 플래그에 `JR_BASE`만 더했다. 매 시도는 첫 시도처럼 이전 시도의 기록 없이
  시작하고(self-teacher 호출 0), 방법이 쓴 글(guide)이 actor의 system prompt 끝에 `# Guide`로 붙는다. 후보 5개를 내는 호출과
  확률을 매기는 호출이 둘 다 그 글을 읽고, 실행하는 행동은 argmax log p다.
- **시도 k 직전에** 방법이 시도 k-1의 저장된 스텝을 읽어 배우고 guide를 쓴다. 그때의 상태가 시도 k의 결과 파일에
  `method_state`, `guide_used`, `guide_log`, `method_log`로 남는다. 그래서 멈춘 실행은 마지막 저장 시도부터 이어 가고,
  복사해 온 첫 시도(`assign/ct_first`, guide 없음 = 모든 arm이 공유하는 첫 에피소드)에서 시작할 수 있다.
- **게임 점수, 종료 신호, 환경의 성공 여부는 어느 역할에도 가지 않는다.** 방법이 성공 여부나 점수를 필요로 하면 같은 LLM이
  transcript를 읽고 YES/NO 한 토큰으로 답한다(`prompts/baselines/judge_jericho.txt`: "이 시도가 의미 있는 진전에 닿았는가").
- arm (`JR_BASE`의 값):
  - `breflexion` (`reflexion`): 매 시도 뒤에 공식 ALFWorld 반성 질의(예시 2개)로 새 plan을 쓴다. guide = 최근 plan 3개. 공식 코드는
    "과제를 끝내지 못한 시도" 뒤에 반성하는데, 50스텝 시도는 게임을 끝내지 못하므로 매번 반성하고 판정은 묻지 않는다.
    (`reflexion_judged`: 12/16판. milestone 판정이 NO일 때만 반성한다. Zork1은 첫 시도부터 YES라 한 번도 반성하지 않는다.)
  - `bawm` (`awm`): 판정이 YES인 시도 뒤에 그 trajectory로 workflow 묶음을 다시 만든다(online AWM). guide = workflow 묶음.
  - `brbank` (`reasoningbank`): 매 시도 뒤 판정에 따라 공식 성공 / 실패 지시문(T 1.0)으로 memory item을 최대 3개 뽑는다.
    guide = 공식 머리말 + 가장 가까운 항목 1개의 item. 공식 코드는 query 임베딩의 유사도로 고르는데, 한 게임의 시도는 query가
    모두 같아 유사도가 같으므로 가장 최근 항목을 쓴다(`JR_RB_TOP`, 기본 1 = 공식의 n).
  - `bevotest` (`evotest`): guiding prompt의 tree. 매 시도 전에 UCB(C 1.0, D 0.8)로 부모를 고르고 Evolver(T 0.7)가 부모의 prompt를
    그 부모가 쓰인 시도의 transcript로 다시 쓴다. node의 점수는 게임 점수가 아니라 판정의 p(YES)다. 점수에 기대는 부분(state
    extractor 코드, 점수가 오른 (상태, 행동) 메모리, 점수 50점 하락 시 최고 node 재사용)은 뺐다. root prompt는 비어 있다.
- `formula`는 그대로 통과해야 한다(아무도 말하지 않으므로 실행한 행동 = argmax log p).
- 오프라인 검사: `.venv_tg/bin/python experiments/textgame_skill_sd/pilot/test_base.py` (게임·LLM 없음).
