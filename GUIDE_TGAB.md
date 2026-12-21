# GUIDE: Jericho 50 episode, 점수 A/B (s5090 몫: Zork1, Zork3)

- 사용자에게는 **한국어로**, 시각은 **KST(UTC+9)**로 보고한다.
- 문서와 다른 상황이 생기면 추측해서 고치지 말고 사용자에게 보고한다.
- `runs/`의 결과와 백업은 사용자 확인 없이 지우지 않는다. `git add -A`는 쓰지 않는다.
- 코드는 `env/code.sha256`과 같아야 한다. 코드를 고쳐야 할 것 같으면 고치지 말고 보고한다.

---

## 0. 무엇을

JitRL Figure 3처럼 Jericho 게임 하나를 50 episode 연속으로 돈다. 이전 episode의 skill과 기억은 다음 episode로 이어진다.
- episode당 최대 50 step, K=5, β=1.5, mask 없음, state 검색 없음, W=2

이전 실험(점수 정보 없음, 그리고 skill에 점수 문장만 넣은 실험)에서 점수가 오르지 않았다. 이번에는 **이전 trial의 점수 정보를 쓰는 두 방법**을 비교한다. 이전 TG 가이드들과 달리, 이번 실험은 점수를 일부러 teacher와 후보에 넣는다.

| arm | 내용 |
|---|---|
| A `ema_b1.5_l0.5_nomask_sblk_isc2` | EMA(λ=0.5)<br>+ 모든 teacher가 이전 trial들의 득점 목록과 최종 점수를 읽는다(`--score_block`)<br>+ 현재 장소에서 이전에 점수를 얻은 행동을 후보에 최대 2개 추가한다(`--inject_score 2`) |
| B `scorew_b1.5_nomask_isc2` | teacher를 trial 점수로 가중 평균한다(`--accum score_w`, w_j = exp(표준화한 trial j 점수))<br>+ 같은 후보 추가. 점수 텍스트는 없다 |

서버 분배(`assign/tgab.json`): 같은 게임의 A와 B는 같은 서버에서 돈다.

| 서버 | 게임 | stream |
|---|---|---|
| r4090 | Library | A, B (2개). 12/21 15:27 KST 시작 |
| **s5090** | **Zork1, Zork3** | A×2, B×2 (4개) |

## 1. 실행 (s5090)

```bash
git pull                              # f295a89 이후 커밋이 있어야 한다 (tools/tgab.sh, assign/tgab.json)
bash tools/tgab.sh s5090 check        # 아무것도 바꾸지 않는다. CHECK PASSED를 확인한다
bash tools/tgab.sh s5090 smoke        # Library 2 trial x 12 step, 두 arm 동시. SMOKE PASSED를 확인한다 (약 2분)
bash tools/tgab.sh s5090 run          # 백그라운드로 두 arm을 시작한다. 다시 실행하면 이어서 돈다
bash tools/tgab.sh s5090 status       # 진행: arm x 게임별 n/50
```

- **check가 보는 것**
  - 코드 hash, `.venv_tg`, ROM(`zork1.z5`, `zork3.z5`)
  - vLLM :8000이 `qwen3-32b`, max-model-len 16384, vLLM 0.9.2인지
  - 다른 실험 프로세스가 없는지
- **vLLM이 내려가 있으면** `bash tools/tg.sh s5090 serve`로 띄운다(TG와 같은 설정).
- **설정이 다른 vLLM이 떠 있으면** 끄지 말고 보고한다.
- **다른 실험이 GPU를 쓰고 있으면** 시작하지 말고 보고한다.
- **check는 단독으로 실행한다.** 같은 셸 줄에 `launch_text.py` 같은 문자열이 있으면, 프로세스 검사가 그 줄 자체를 잡아 FAIL이 난다(오탐).
- **smoke는 Library ROM을 쓴다.** 없으면 보고한다.

## 2. 진행과 종료

- **예상 시간**: 9~10시간. Zork3 두 개는 먼저 끝나고(약 4~5시간), 그 뒤 Zork1 두 개만 남는다.
  - 참고: r4090 Library는 12/22 01:30~02:30 KST 종료 예상이다.
- **로그**
  - 진행: `logs/tgab/queue.log`, `logs/tgab/jer_<arm>.log`
  - stream별: `experiments/textgame_skill_sd/runs/tgab/s5090/streams/`
- **멈춤·재시작 처리**
  - 멈춘 stream은 launcher가 자동으로 재시작하고, 저장된 trial부터 이어서 돈다.
  - 재시작이 반복되거나 `gave up`이 보이면 보고한다.
- **끝나면 `run`이 자동으로 처리한다**
  - pack: `results/tgab_jer__s5090.tar.gz`, `results/tgab__s5090.ENV.txt`
  - commit, 그다음 `git pull --rebase && git push`
  - push가 실패하면 사용자가 VS Code에서 push한다.
- **보고할 것**
  - 게임별·arm별 episode 점수 추이: 앞 10개 평균, 뒤 10개 평균, 최고점
  - 점수 행동 후보가 선택된 횟수: 결과 JSON의 `counters.n_score_injected_chosen`

## 3. 결과 위치

`experiments/textgame_skill_sd/runs/tgab/s5090/jericho/<tag>/<game>/results/task_<index>_run_<trial>.json`
- tag
  - A: `proposed_label_ema_b1.5_l0.5_W2_nomask_nostate_K5_seed_sblk_isc2`
  - B: `proposed_label_scorew_b1.5_W2_nomask_nostate_K5_seed_isc2`
- 비교 기준(r4090 `runs/tgep50`, 각각 3 게임 × 50 episode)
  - 점수 정보 없음: `results/tgep50_jer__r4090.tar.gz`
  - skill에 점수 문장만 넣은 실험: pack하지 않았다(중간에 멈춤)
- trial JSON에 새로 생긴 필드
  - `score_events`: 그 trial에서 점수가 바뀐 step
  - `teacher_weights`: B의 teacher 가중치
  - step별 `score_injected`, `score_injected_chosen`
