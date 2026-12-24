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

## 중단과 재개 (a3090)

```bash
bash tools/exp.sh stop      # Jericho V2와 ScienceWorld를 바로 멈춘다
bash tools/exp.sh resume    # 저장된 trial 다음부터 이어 돌린다
bash tools/exp.sh status
```

- 뒤에 `jericho` 또는 `sciworld`를 붙이면 하나만 멈추거나 이어 돌린다.
- 끝난 trial은 남는다. 멈출 때 진행 중이던 trial은 버리고, 재개하면 같은 시드로 처음부터 다시 돈다.
- vLLM은 켜 둔다. GPU 메모리까지 비우려고 vLLM을 끈 경우나 서버를 재부팅한 경우에는 `bash tools/tm.sh a3090 serve`로 먼저 띄운다.
- ScienceWorld 2단계는 Jericho V2가 **완료된 뒤에만** 시작한다. Jericho를 멈춘 채 2단계를 돌리려면 `bash tools/ersw.sh a3090 stop` 뒤 `STAGE2=now bash tools/ersw.sh a3090 run`.
