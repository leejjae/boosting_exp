# GUIDE: text-game 파일럿 — ① skeleton 행동 주입, ② 절차 skill (ScienceWorld, s5090)

- 사용자에게는 **한국어로**, 시각은 **KST(UTC+9)**로 보고한다.
- 문서와 다른 상황이 생기면 추측해서 고치지 말고 사용자에게 보고한다.
- 프로토콜은 `GUIDE_TG.md`와 같다: task마다 연속 5 trial, trial당 50 step, Qwen3-32B-AWQ, seed = 42 + index·101 + trial.
  **환경 점수나 성공 여부는 어떤 역할에도 주지 않는다.**

---

## 0. 무엇을, 왜

ScienceWorld에서는 어느 arm도 trial을 거듭해도 나아지지 않았다. s5090 몫 120 task 기준으로 T2~5 평균 − T1이 −0.85~+2.02점이다. 원인을 분석한 결과는 다음과 같다.

- 5 trial 중 최고 trial만 재현해도 score가 13~17점 오른다.
- 성공했던 trial 다음 trial에서 실패한 경우, 처음 빠뜨린 단계를 나누면 다음과 같다.
  - 57%: 그 단계가 **후보로 한 번도 제안되지 않았다.**
  - 29%: 후보에는 있었지만 **고르지 않았다.**
- 다시 한 단계끼리는 순서가 85% 유지됐다. 즉 순서를 틀린 것이 아니라 단계를 빠뜨린 것이다.

두 방법 모두 같은 재료를 쓴다. trial j의 **skeleton**이다.
- skeleton = trial j에서 환경 상태(look 또는 inventory probe)를 실제로 바꾼 행동을 순서대로 모은 것이다. 같은 (state, 행동)은 처음 한 번만 넣는다.
- 규칙으로만 만든다. LLM, 결과 정보, 판단을 쓰지 않는다.
- 이번 trial이 skeleton j의 어느 단계까지 재현했는지(진행 위치)도 규칙으로 구한다.

| | ① 주입 (`--inject 2`) | ② 절차 skill (`--procedure`) |
|---|---|---|
| 바꾸는 곳 | 후보 집합. π_1의 제안 K=5개 뒤에 최대 2개를 붙인다 | teacher j의 skill 목록. trial j의 skeleton 문장 한 줄을 더한다 |
| 내용 | 이전 trial마다(최근 trial부터) 진행 위치 다음 단계 중 지금 실행할 수 있는 것을 넣는다. 지금 실행할 수 있다는 것은 그 trial에서 같은 state였거나 valid 목록에 있다는 뜻이다. 그다음 같은 state에서 했던 단계를 trial 수 순서로 채운다 | "attempt j에서 상태가 바뀐 순서: 1…n. 이번 시도는 a, b단계를 이미 했다. attempt j의 다음 단계는 m: X였다" |
| 선택 | 다른 후보와 똑같이 log p, teacher r_j, argmax를 거친다 | 같다 |

①에서 빼는 행동은 세 가지다.
- 이번 trial에 그 state에서 이미 해 본 행동
- 이미 제안된 행동
- 지금 state로 들어오는 이동

### 0.1 arm

모든 arm은 `wmean_nomask`(`--accum action_wmean --no_mask`)를 바탕으로 한다.

| arm | 설정 | tag 접미사 |
|---|---|---|
| `wmean_inj2` | ①만 | `_inj2` |
| `wmean_proc` | ②만 | `_proc` |
| `wmean_proc_inj2` | ① + ② | `_inj2_proc` |
| `wmean_ka7` (2차) | 대조군: trial 2부터 제안 K=7, 주입 없음 | `_Ka7` |

**EMA arm**(2차): 같은 설정을 `ema_nomask`(`--accum ema --no_mask`) 위에 얹은 것이다. 이름은 `ema_inj2`, `ema_proc`, `ema_proc_inj2`, `ema_ka7`이다. trial 1은 TG `ema_nomask` 실행에서 복사하고, `ema_nomask`와 비교한다(`launch_text.base_of`).

- **1차(12/19 02:42~):** `wmean_inj2`, `wmean_proc`, `wmean_proc_inj2`
- **2차(1차 직후):** `wmean_ka7`, `ema_inj2`, `ema_ka7`
  - 1차 부분 결과(92 task)에서 ①은 T5가 +7.11 [+0.67, +13.93]이었고, ②는 효과가 없었다.
  - 그래서 2차는 ①의 대조군과, ①을 EMA에서 다시 확인하는 것으로 정했다.
- **3차(12/20~):** `ema_rne`, `wmean_rne`, `ema_inj2_rne`, `wmean_inj2_rne` (태그 접미사 `_rne`, `_inj2_rne`)
  - 무엇: **(a) no_effect를 규칙으로 쓴다**(`--rule_noeffect`).
    - trial k의 writer는 지금처럼 호출하지만, writer가 쓴 no_effect 문장은 버린다.
    - 대신 E_k(trial k에서 처음 나온 기록) 중 반응이 `(no change)`인 기록마다 다음 문장 하나를 넣는다.
      `in the <state>, typing "<action>" returned: "<환경 응답 120자>"`
    - present와 sequence는 writer 것을 그대로 둔다. LLM도 결과 정보도 쓰지 않는다.
    - 중복 기록은 다시 넣지 않는다는 원래 규칙(E_k만)도 그대로다.
  - 왜:
    - 1·2차 trajectory에서, trial 2~5 step의 13%(trial당 4.26개)가 이전 trial에서 같은 방에서 거부된 action을 다시 고른 경우였다.
    - writer는 거부된 기록의 25~29%를 no_effect로 쓰지 않았다.
    - writer가 쓴 경우에도 teacher가 그 후보를 낮춘 비율은 58%(평균 r −0.88)에 그쳤다.
  - 측정(EMA run의 219 step을 ScienceWorld에서 재실행해 teacher만 다시 채점, 12/20):
    - 거부된 action을 다시 고른 113 step에서 다른 action으로 바뀐 비율
      - 지금 형식: EMA 1.77%, wmean 26.55%
      - 규칙 문장: EMA 25.66%, wmean 46.02%
    - 받아들여진 action을 고른 106 step에서 그 선택을 떠난 비율
      - 지금 형식: EMA 2.83%, wmean 17.92%
      - 규칙 문장: EMA 11.32%, wmean 21.70%
  - trial 1은 1·2차처럼 base run에서 복사한다. 복사한 trial 1의 skill도 이어서 돌 때(`run_text.py` resume) 같은 규칙으로 바꾼다(`rule_no_effect`, 여러 번 적용해도 결과가 같다). 그래서 기존 arm과 trial 2~5만 다르다.

**trial 1은 공유한다.** wmean arm의 trial 1은 TG `wmean_nomask` 실행(`runs/tg/<server>/sciworld`)의 trial 1 파일을 바이트 그대로 복사한 것이다(`tools/tgp_seed.py`). 그래서 arm끼리, 그리고 기존 `wmean_nomask`와도 trial 2~5만 다르다. trial 1이 같으면 trial 1 운에서 오는 노이즈가 사라진다. 기존 분석에서 T1과 T2~5 평균의 상관은 0.73~0.78이었다.

---

## 1. 실행 (s5090, 이 서버의 TG ScienceWorld 120 task, `assign/tg.json`)

```bash
bash tools/tgp.sh s5090 check            # 코드 해시, 오프라인 테스트, vLLM. 아무것도 바꾸지 않는다
bash tools/tgp.sh s5090 run              # trial 1 복사 후 세 arm을 백그라운드로 동시에 시작한다(다시 실행하면 이어서 돈다)
bash tools/tgp.sh s5090 status
bash tools/tgp.sh s5090 compare          # 각 arm의 base(wmean_nomask 또는 ema_nomask)와 비교한다(두 자리, 쌍대 bootstrap 95% CI)
bash tools/tgp.sh s5090 run wmean_ka7,ema_inj2,ema_ka7       # 2차
bash tools/tgp.sh s5090 compare wmean_inj2,wmean_proc,wmean_proc_inj2,wmean_ka7,ema_inj2,ema_ka7
bash tools/tgp.sh s5090 run ema_rne,wmean_rne,ema_inj2_rne,wmean_inj2_rne     # 3차 (네 arm 동시, 약 12시간)
bash tools/tgp.sh s5090 compare wmean_inj2,ema_inj2,wmean_rne,wmean_inj2_rne,ema_rne,ema_inj2_rne
```

- 결과: `experiments/textgame_skill_sd/runs/tgp/s5090/sciworld/<tag>/<type>/results/task_<index>_run_<trial>.json`
  - 각 trial에 `skeleton`, `inject`, `procedure`, `k_after`를 저장한다.
  - 각 step에 `world_change`, `n_proposed`, `injected`, `injected_chosen`을 저장한다.
- 로그: `logs/tgp/sci_<arm>.log`, `runs/tgp/s5090/streams/`
- 소요 시간: arm 하나가 120 task × trial 4개 = 480 trial이다. 세 arm을 동시에 돌리면 실제로 약 11시간 걸렸다(1차, vLLM 하나를 같이 씀).
