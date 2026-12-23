# GUIDE_ERV: 환경이 보여 준 가치 (V), 세 벤치마크 실제 플레이

Jericho, ScienceWorld, ALFWorld에서 새 방법 V가 self-teacher보다 점수를 올리는지 확인한다. 서버는 a3090과 r4090이다.
`GUIDE_ER.md`의 stage BCD(B, C, D)는 **돌리지 않는다.** 이 문서가 대신한다.

## 1. 비교하는 세 방법

세 방법 모두 앞선 trial의 환경 응답 원문(기록 f)을 읽는다. 후보 5개, 모델(Qwen3-32B-AWQ), 설정은 `GUIDE_ER.md`와 같다.

| 이름 | 행동을 고르는 점수 | 역할 |
|---|---|---|
| A | log π(a\|s,f) | 기준 (self-teacher) |
| V | log π(a\|s,f) + v(a) − 2, 단 해 본 후보에만 | 제안 방법 |
| D | log π(a\|s,f) − 2, 단 해 본 후보에만 | V에서 v만 뺀 비교군 |

- `v(a)`: 같은 문맥과 기록을 읽은 LLM에게 후보마다 "Will doing this action now bring you closer to the goal?"을 묻고 얻은 log P(Yes) − log P(No).
- 앞선 trial에서 해 보지 않은 후보에는 아무것도 더하거나 빼지 않는다. 환경이 보여 준 것이 없기 때문이다.
- 계수(1과 2)와 질문은 모든 벤치마크에서 같다. 성공 여부와 점수는 agent에게 주지 않는다.

## 2. 규모와 순서

| 순서 | 벤치마크 | 양 | arm |
|---|---|---|---|
| 1 | Jericho + ScienceWorld (동시에) | 10게임 + 100과제, trial 5번 | A → V → D |
| 2 | ALFWorld | 134게임, trial 5번 | V → D (A는 `results/er_alf_A__*.tar.gz`) |

- trial 1은 모든 arm이 공유한다(기존 self-teacher trial 1의 복사). 새로 도는 것은 trial 2~5다.
- ScienceWorld 100개는 과제 종류별 비율에 맞춰 seed 0으로 뽑았다. 배정은 `assign/erv.json`, ALFWorld 배정은 `assign/er.json`이다.

## 3. 실행 (두 서버에서 각각, `<server>` = a3090 또는 r4090)

```bash
git pull --rebase
bash tools/erv.sh <server> check     # 아무것도 바꾸지 않는다. 마지막 줄이 CHECK PASSED여야 한다
bash tools/erv.sh <server> smoke     # 몇 분. 마지막 줄이 SMOKE PASSED여야 한다
bash tools/erv.sh <server> run       # background 큐
bash tools/erv.sh <server> status    # 진행 상황
```

- 큐는 두 부분(text, alf)이 끝날 때마다 `results/erv_<부분>__<server>.tar.gz`를 만들어 commit한다. **push는 직접 한다**: `git pull --rebase && git push`.
- 중간에 멈추면 `run`을 다시 실행한다. 저장된 trial 다음부터 이어진다.
- `CHECK FAILED`나 `SMOKE FAILED`가 나오면 `run`을 하지 말고 출력을 그대로 보고한다. 코드, 배정, 계수를 고치지 않는다.
- 다른 실험 프로세스가 돌고 있으면 check가 실패한다. 멋대로 끄지 말고 사용자에게 묻는다.

## 4. 판정 (돌리기 전에 고정, `python3 tools/erv.py final`)

두 서버의 결과가 모두 push된 뒤 a3090에서 한 번 계산한다. 과제마다 trial 2~5의 평균 점수를 구하고, 같은 과제끼리 짝지어 차이와 95% 구간(10,000번)을 낸다.

- **한 벤치마크에서 유효:** V − A의 95% 구간이 0보다 위에 있다.
- **방법으로 채택:** 세 벤치마크 모두에서 유효하다.
- **v 자체의 효과:** V − D가 세 곳 모두 0보다 큰지 본다.

구간이 0을 포함하면 "차이를 확인하지 못했다"고 적는다. 도중 결과를 보고 계수나 과제를 바꾸지 않는다.

## 5. 알아 둘 것

- V의 식은 기존 로그에서 한 step의 선택만 보고 골랐다. 점수가 오르는지는 이 실험이 처음 확인한다.
- Jericho는 10게임뿐이고 ALFWorld의 A는 이미 약 90% 성공이라, 이 두 곳에서는 작은 차이가 구간 안에 묻힐 수 있다.
