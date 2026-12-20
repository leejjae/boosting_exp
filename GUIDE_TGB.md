# GUIDE: text-game 베이스라인 — st_all, ReAct, Reflexion, AWM, ACE, JitRL (Jericho + ScienceWorld, 세 서버)

각 서버의 Claude Code가 읽고 그대로 따라 하는 지침이다.
- 사용자에게는 **한국어로**, 시각은 **KST(UTC+9)**로 보고한다.
- 문서와 다른 상황이 생기면 추측해서 고치지 말고 사용자에게 보고한다.
- 이 문서는 `GUIDE_TG.md`(EMA, wmean nomask)와 **같은 프로토콜**로 비교군을 돌린다. 환경 설치(Java, `.venv_tg`, ROM)와 vLLM은 `GUIDE_TG.md`의 것을 그대로 쓴다.

---

## 0. 무엇을, 왜

### 0.1 공통 프로토콜 (GUIDE_TG.md와 같음)

| 항목 | 값 |
|---|---|
| Jericho | 게임 10개 |
| ScienceWorld | 271 task (easy) |
| 반복 | task마다 연속 5 trial |
| 길이 | trial당 최대 50 step |
| 모델 | Qwen3-32B-AWQ, actor T=0.7 |
| seed | 42 + index·101 + trial |

**환경 점수나 성공 여부는 어떤 역할에도 주지 않는다.** 성공 판정이 필요한 방법은 같은 Qwen3-32B가 transcript만 보고 YES/NO 토큰 하나로 판정한다(p > 0.5).

### 0.2 arm

| arm | actor | 메모리 범위 | 학습 신호 |
|---|---|---|---|
| `st_all` | 우리 JSON actor | task(trial 간) | 우리 skill writer. teacher 하나에 f_1..f_{k-1}을 모두 넣고 argmax log q (`run_text.py --mode st_all`) |
| `react` | **Think→Action** 0-shot | 없음 | 없음 |
| `reflexion` | 우리 JSON actor + guide | task(최근 plan 3개) | judge가 실패로 판정한 trial 뒤에 reflection |
| `awm` | 우리 JSON actor + guide | group(Jericho는 게임, ScienceWorld는 task type), online | judge가 성공으로 판정한 trial에서 workflow를 다시 유도 |
| `ace` | 우리 JSON actor + guide(playbook) | group, online | 매 trial 뒤 Reflector와 Curator가 bullet을 추가(label-free) |
| `jitrl` | 우리 JSON 후보 + log p + w·Ã | group | 매 trial 뒤 같은 모델이 step을 채점(7단계 ×0.1, 결과 미제공) |

- **actor를 이렇게 정한 이유(사용자 결정, 2026-12-16):**
  - 우리 방법과 JitRL은 후보 집합 위의 분포가 필요해서 JSON actor(K=5 후보 + label scoring)로만 돈다.
  - 그래서 Reflexion, AWM, ACE도 같은 actor를 쓰고, 방법의 출력은 system prompt의 `# Guide`에만 넣는다. 그러면 차이가 메모리 방식에서만 나온다.
  - guide가 비어 있으면 우리 방법의 trial 1과 똑같다(`test_baselines_text.py`가 확인한다).
  - ReAct만 원래 형태(Think→Action)로 둔다.
  - jitrl-release ALFWorld 베이스라인과 같은 설계다.
- **원본 코드:**
  - Reflexion, AWM: `jitrl-release/experiments/alfworld_baselines/methods.py`
  - ACE: `boosting/baselines/methods.py`, `ace_playbook.py`
  - JitRL: `boosting/baselines/jitrl.py`(Eq. 25 정규화, logit update, judge-only)
  - 바꾼 것은 환경 문구뿐이다(`experiments/textgame_skill_sd/prompts/baselines/`).
- **judge 문구:**
  - ScienceWorld: "task를 끝까지 완료했는가"
  - Jericho: 50 step 안에 게임을 끝낼 수 없으므로 "의미 있는 마일스톤(득점, 장애물 통과, 퍼즐 해결)에 도달했는가"
  - 일상 행동(읽기, 둘러보기, 보통 상자 열기, 물건 줍기, 열린 방 이동)은 마일스톤으로 치지 않는다.
  - TG EMA 결과로 확인한 판별력: ScienceWorld는 성공 12개 중 11개가 YES, 실패 12개 모두 NO. Jericho는 점수가 높은 trial일수록 YES.

### 0.3 순서와 배정 (`assign/tgb.json`, `tools/make_tgb_assignment.py`)

- 서버마다 큐 하나가 돈다. **이 서버의 TG 큐(`tools/tg.sh`)가 COMPLETE가 될 때까지 기다린 뒤** 아래 순서로 진행한다.
  - 순서: `st_all → react → reflexion → awm → ace → jitrl`
  - arm마다 Jericho와 ScienceWorld launcher를 동시에 띄운다.
- **task 범위 arm**(st_all, react, reflexion)은 `assign/tg.json`의 stream을 그대로 쓴다. EMA, wmean과 같은 task가 같은 서버에서 돈다.
- **group 범위 arm**(awm, ace, jitrl)은 group 하나가 stream 하나다. 메모리가 group 안에서 task 순서대로 이어지기 때문이다.
  - Jericho: 게임은 TG 배정과 같다.
  - ScienceWorld: task type 30개를 처리량 비례로 나눴다.

| 서버 | Jericho | ScienceWorld task 범위 | ScienceWorld group 범위 |
|---|---|---|---|
| s5090 | 게임 0–3 | 120 task | 12 type, 115 task |
| a3090 (:8000 + :8002) | 게임 4–6 | 71 task | 8 type, 69 task |
| r4090 | 게임 7–9 | 80 task | 10 type, 87 task |

- 결과 위치: `experiments/textgame_skill_sd/runs/tgb/<server>/<bench>/<arm>/<게임 또는 type>/results/task_<index>_run_<trial>.json`
  - st_all 폴더 이름은 `st_all_label_W2_nostate_K5_seed`다.
  - JitRL의 step 메모리는 `.../jitrl/<group>/memory/jitrl_memory.jsonl`에 있다.
- **예상 시간:** arm당 5~7 h(ReAct는 더 짧음). 6개 arm이라 TG가 끝난 뒤 약 1.5일 걸린다.

### 0.4 반드시 지킬 것

1. **코드를 고치지 않는다.** `check`의 `code = env/code.sha256`이 ok여야 한다.
2. **도는 중인 TG 큐(`tools/tg.sh`)는 건드리지 않는다.** 이 큐는 TG가 끝나기를 기다렸다가 시작한다.
3. `runs/`와 백업은 사용자 확인 없이 지우지 않는다. `git add -A`는 쓰지 않는다.
4. 성능 숫자는 사용자가 물을 때만 보고한다. 진행률, 재시작, ETA는 보고해도 된다.

---

## 1. pull과 점검

```bash
cd /workspace/boosting_exp && git pull
bash tools/tgb.sh <server> check
```

- `CHECK PASSED`여야 한다. 확인 항목: code hash, 배정, java, venv, 오프라인 테스트, vLLM.
- TG 큐 상태도 한 줄로 보여 준다. TG가 돌고 있는 것은 정상이다.
- TG 실행 환경(`.venv_tg`, ROM)이 없는 서버는 `GUIDE_TG.md` §1 setup을 먼저 한다.

## 2. smoke (서버마다 한 번, 약 10–15분)

```bash
bash tools/tgb.sh <server> smoke
```

- 6개 arm × 두 벤치마크를 각각 2 trial × 8 step으로 동시에 돌린다. TG 큐와 vLLM을 같이 쓰지만 부하는 작다.
- 마지막 줄이 `SMOKE PASSED`여야 한다. arm별로 확인하는 것:

| arm | 확인 내용 |
|---|---|
| st_all | trial 2에서 teacher 호출이 있음 |
| react | parse 실패율 ≤ 10% |
| reflexion | judge가 실패로 판정했을 때만 trial 2에 guide가 있음 |
| awm | workflow가 유도됐을 때만 trial 2에 guide가 있음 |
| ace | curator가 bullet을 추가했을 때만 trial 2에 guide가 있음 |
| jitrl | trial 1 메모리가 저장되고 trial 2에서 retrieval이 일어남 |

- FAILED이면 출력과 `logs/tgb/smoke_*.log`를 사용자에게 보고하고 멈춘다.

## 3. 실행

```bash
bash tools/tgb.sh <server> run       # 백그라운드 큐. TG가 끝나면 자동 시작. 다시 실행해도 이어서 돈다
bash tools/tgb.sh <server> status
```

- TG가 끝날 때까지 큐 로그(`logs/tgb/queue.log`)에는 대기 상태만 남는다(10분마다 확인).
- 이 서버에서 TG를 돌리지 않기로 했다면 사용자 승인을 받은 뒤에만 `TGB_NO_WAIT=1 bash tools/tgb.sh <server> run`으로 기다리지 않고 시작한다.
- 모니터링: `status`로 진행 상황을 보고, `logs/tgb/*.log`에서 `gave up` / `INCOMPLETE`를 확인한다. stream이 죽으면 launcher가 마지막 trial부터 다시 띄운다(최대 20회).

## 4. 끝나면

```bash
bash tools/tgb.sh <server> pack      # results/tgb_{jer,sci}__<server>.tar.gz + .ENV.txt, commit
git pull --rebase && git push        # push 권한이 없으면 사용자에게 요청
```

## 5. 취합 (s5090에서)

```bash
git pull
.venv_tg/bin/python tools/tgb_merge.py
```

- EMA, wmean(`results/tg_*`)과 6개 arm(`results/tgb_*`)을 한 표로 낸다. 소수점 둘째 자리까지 나온다.
  - Jericho: 게임별 원점수, 그리고 최대 점수 대비 % (Avg/Final)
  - ScienceWorld: type별 score, overall score와 success (macro/micro, Avg/Final)
- 배정과 arm 인자도 함께 검사한다.

## 6. JitRL 재실행 기록 (12/18–19)

- **이유:** 처음 돈 JitRL은 step judge 출력이 context 한도에 걸려 잘리는 경우가 있었다. 커밋 542b586에서 judge를 다음처럼 바꿨다.
  - 공백 없는 JSON 문법(GBNF)으로 출력하게 했다.
  - 점수는 rubric 값(0.0~0.6, 0.1 단위)만 나오게 했다.
  - 생성 길이를 남은 context에 맞췄다.
  - 재시도 예산은 (6000, 12000, 18000)이다.
- **처음 결과:** s5090의 이전 JitRL 결과는 `experiments/textgame_skill_sd/runs/tgb_discarded/`로 옮겼다(지우지 않음).
- **r4090 몫:** s5090에서 대신 돌렸다(Jericho 게임 7–9, ScienceWorld 10 type 87 task, 12/18 17:16 → 12/19 02:21 KST).
  - pack 파일: `results/tgb_{jer,sci}__r4090-jitrl.tar.gz`, `results/tgb__r4090-jitrl.ENV.txt`(host는 s5090).
  - r4090은 JitRL을 돌리지 않고, 자기 pack(`tgb_*__r4090.tar.gz`)에는 jitrl 폴더가 없다. `tgb_merge.py`는 두 tarball을 같은 stage에 풀어서 합친다.
- **a3090:** 542b586을 pull한 뒤 JitRL을 돌린다.
  - **처음 결과(쓰지 않음):** 542b586 이전 코드(97e7cb3)로 돌았다(12/18 21:32 → 12/19 12:46 KST, judge 실패로 memory 미저장 74/358 trial). pack 5694a7a에 들어 있던 이 결과는 `runs/tgb_discarded/a3090/`로 옮겼다(지우지 않음).
  - **다시 돌림 (완료):** 2af1267(542b586 포함)로 JitRL만 다시 돌렸다(12/20 19:38 → 12/21 06:28 KST, Jericho 15/15, ScienceWorld 345/345 trial, judge memory 저장 360/360). 다시 만든 a3090 pack(`tgb_*__a3090.tar.gz`)에는 이 결과가 들어 있으니 그대로 취합한다.
- **나머지 arm:** st_all, react, reflexion, awm, ace는 966ce4c 이후 동작이 같다. 542b586은 JitRL step judge와 `Roles._chat`만 바꿨고, `_chat` 변경은 `extra_body` 인자를 추가한 것뿐이라 다른 역할의 요청은 그대로다. 그래서 s5090 ENV의 `git: 542b586`은 이 arm들에도 맞다.
