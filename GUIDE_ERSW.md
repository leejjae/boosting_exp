# GUIDE_ERSW: ScienceWorld에서 A, D, V2 비교

V2(`GUIDE_ERSC.md` 5절)는 Jericho의 library, zork1 결과를 보고 만든 규칙이다. 다른 벤치마크에서도 쓸모가 있는지 ScienceWorld에서 확인한다.

| arm | 정책 (해 본 행동에만 적용) |
|---|---|
| A | `log π(a|s,f)` |
| D | `log π(a|s,f) − 2` |
| V2 | `log π(a|s,f) + min(v(a) − 2, 0)` |

- **과제:** `assign/erv.json`의 a3090 몫 50개(25종류). trial 1은 기존 self-teacher의 복사이고 trial 2~5를 새로 돈다. 새 trial은 600개다.
- **1단계:** 종류마다 하나씩 25개, `:8000`. **2단계:** 나머지 25개, `:8002`. V2의 Jericho 실험이 끝나면 자동으로 시작한다.
- 한 과제의 세 arm은 같은 포트에서 돈다. 점수를 agent에게 보여 주지 않고 injection도 쓰지 않는다.

## 판정 (실행 전에 고정)

과제마다 trial 2~5의 평균 점수(0~100)를 내고 과제끼리 짝지어 차이를 본다. 95% 구간은 과제 재표집 10,000번으로 구한다.

- **50개가 모두 끝난 뒤** V2 − A의 95% 구간이 0보다 크면 ScienceWorld에서 유용하다고 본다. V2 − D는 `v`가 고정 벌점보다 나은지를 보여 준다.
- 1단계만 끝났을 때의 표는 중간 보고다. 이것으로 판정하지 않는다.

```bash
bash tools/ersw.sh a3090 smoke | run | status | stop
python3 tools/ersw.py table --partial     # 지금까지 세 arm이 모두 끝난 과제만
```
