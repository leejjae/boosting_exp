# GUIDE: 이전 기록으로 후보를 넓히고 log ratio로 고르는 정책, ScienceWorld 120개 과제 (a3090, r4090)

- 사용자에게는 **한국어로**, 시각은 **KST(UTC+9)**로 보고한다.
- 근거 문서는 `specification_inject_logratio.md`(2026-12-24)이고, 이 문서는 그 4.3절(2단계)의 실행 안내다.
- 코드, 배정, 판정 규칙을 도는 중에 바꾸지 않는다. 문서와 다른 상황이 생기면 고치지 말고 보고한다.

## 1. 1단계 결과 (2026-12-24, a3090)

통과. `tools/rt_gate.py`, 271개 과제의 502 step.

- 올림 +1.68 [+1.38, +1.98]
- 선택 17.7% → 38.8% ($\beta=1$), 차이 +21.1 [+14.2, +28.0]
- $\beta$는 규칙대로 **1**로 정했고 이후로 바꾸지 않는다.
- $f_k$는 세 목록 형식을 쓴다. 원문 줄과의 차이는 확인되지 않았다 (+1.7 [−3.0, +6.5]).

## 2. 조건

| 이름 | 후보 | 고르는 점수 |
|---|---|---|
| `rt_full` (제안) | 제안 5 + 기록 최대 4 | $\log\pi_\theta+\sum_j r_j$ |
| `rt_noadd` | 제안 5 | 제안과 같음 |
| `rt_noreward` | 제안 5 + 기록 최대 4 | $\log\pi_\theta$ |
| `rt_st` | 제안 5 + 기록 최대 4 | $\log\pi_\theta(a\mid s,f_1,\dots,f_k)$ |
| `wmean_inj2` | 지금 `--inject 2` | 지금 방법. 채택 판정의 비교 대상 |

- `wmean_inj2`는 s5090에서 돌았지만 결과가 pack에 없어 같은 서버에서 다시 돌린다.
- trial 1은 TG `wmean_nomask`(s5090)의 파일을 byte 단위로 복사한다. trial 2~5만 새로 돈다.
- 과제 120개를 60개씩 두 묶음으로 나눴다 (`assign/rt_1.json`, `assign/rt_2.json`). **한 묶음은 한 서버에서만 돈다.**

## 3. 실행 (`<server>` = a3090 또는 r4090)

```bash
bash tools/rt.sh <server> check           # 코드 해시, 검사, vLLM
bash tools/rt.sh <server> smoke           # 과제 하나, trial 3까지. 몇 분 걸린다
bash tools/rt.sh a3090 run 1              # 1묶음
bash tools/rt.sh r4090 run 2              # 2묶음 (r4090을 쓰지 않으면 1묶음이 끝난 뒤 a3090 run 2)
bash tools/rt.sh <server> status 1        # 묶음 번호
bash tools/rt.sh <server> stop            # 이 실험만 멈춘다. 끝난 trial은 남고, run을 다시 하면 이어서 돈다
bash tools/rt.sh <server> pack 1          # results/rt_sci__<server>.tar.gz (commit은 하지 않는다)
bash tools/rt.sh <server> compare         # 표와 판정
```

묶음마다 네 조건을 동시에 돌리고, 끝나면 `wmean_inj2`를 돌린다.

## 4. 판정 (돌리기 전에 고정)

- 과제마다 trial 2~5의 평균 점수를 구해 같은 과제끼리 짝짓는다. 95% 구간은 과제 단위 bootstrap 10,000번이다.
- **채택:** `rt_full` − `wmean_inj2`의 95% 구간이 0보다 위에 있다.
- 나머지 세 조건과의 차이도 낸다. 구간이 0을 포함하면 "차이를 확인하지 못했다"고 적는다.
- 120개 과제가 다섯 조건에서 모두 끝나야 판정한다. 그 전의 표에는 `PARTIAL`이 붙는다.

## 5. 구현에서 spec에 더한 것

- 다른 방의 다음 단계가 이번 trial에서 이미 효과 없이 실행됐으면 어느 $f_j$의 첫째 목록에도 없을 수 있다. 이런 행동은 더하지 않고 `n_first_dropped`로 센다. 그래서 더한 행동에는 언제나 기록이 있다 (spec 6.3의 1).
