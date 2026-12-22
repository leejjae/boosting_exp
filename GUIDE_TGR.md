# GUIDE: Jericho 50 episode, 경로(route) 파일럿 (r4090, a3090 몫)

- 사용자에게는 **한국어로**, 시각은 **KST(UTC+9)**로 보고한다.
- 문서와 다른 상황이 생기면 추측해서 고치지 말고 사용자에게 보고한다.
- `runs/`의 결과와 백업은 사용자 확인 없이 지우지 않는다. `git add -A`는 쓰지 않는다.
- 코드는 `env/code.sha256`과 같아야 한다. 코드를 고쳐야 할 것 같으면 고치지 말고 보고한다.

---

## 0. 무엇을

Jericho 50 episode(Library, Zork1, Zork3)에서 JitRL보다 점수가 낮다(Zork1 약 10 대 28.7). 저장된 실행을 분석해 보니, 좋은 episode를 한 번 찾고도 다음 episode에서 그 행동들을 다시 하지 못하는 것이 가장 큰 손실이었다. 가장 좋았던 이전 episode의 행동을 그대로 다시 입력하면 Zork1은 평균 37~39점이 나온다(실제 9~10점).

그래서 **경로**를 추가한 방법을 시험한다. 이전 실험들과 달리 환경 점수를 일부러 쓴다(tgab과 같다).

- **경로**: 지금까지 가장 높은 점수에 도달한 이전 episode가 입력한 행동을, 그 점수에 도달한 step까지 순서대로 나열한 것.
- **교사 블록에 추가**: 모든 teacher의 점수 블록에 경로 목록과 "다음은 n번: X" 한 줄을 넣는다.
- **후보에 추가**: 경로의 다음 행동이 π_1의 제안 5개에 없으면 후보에 넣는다.
- 나머지는 tgab arm A와 같다: episode당 최대 50 step, K=5, β=1.5, EMA λ=0.5, mask 없음, state 검색 없음, W=2, 점수 블록(`--score_block`), 점수 주입(`--inject_score 2`).
- 모든 stream의 episode 1은 tgab arm A의 episode 1을 복사해 쓴다(`results/tgab_jer__*.tar.gz`에서 꺼낸다). 새로 도는 것은 episode 2~50이다.

실행 파일은 `experiments/textgame_skill_sd/run_route.py`다. `run_text.py`와 `agent_text.py`는 그대로 두고, 실행 중에 함수 네 개만 바꿔 끼운다.

### arm

| arm | 집계 | 후보에 경로 | 교사 블록에 경로 | 점수 주입 |
|---|---|---|---|---|
| `ema_route` | EMA λ=0.5 | O | O | O |
| `ema_cand` | EMA λ=0.5 | O | X | O |
| `ema_text` | EMA λ=0.5 | X | O | O |
| `ema_textonly` | EMA λ=0.5 | X | O | X (후보 주입이 전혀 없다) |
| `wmean_route` | wmean | O | O | O |
| `stall_route` | teacher 하나가 모든 episode의 사실을 읽는다(st_all) | O | O | O |
| `stall_none` | st_all | X | X | O |

### 서버 분배 (`assign/tgr.json`)

| 서버 | stream |
|---|---|
| s5090 | `ema_route` × 3 게임, `ema_cand` Zork1, `ema_text` Zork1, `ema_textonly` Library (6개). 12/22 15:43 KST부터 손으로 시작해 돌고 있다. 이 가이드의 대상이 아니다 |
| **r4090** | `wmean_route` × 3 게임, `ema_textonly` Zork3 (4개) |
| **a3090** | `stall_route` × 3 게임, `stall_none` × 3 게임 (6개) |

## 1. 실행 (r4090, a3090)

아래에서 `<server>`는 `r4090` 또는 `a3090`이다.

```bash
git pull                               # tools/tgr.sh, assign/tgr.json, run_route.py, results/tgab_jer__s5090.tar.gz가 있어야 한다
bash tools/tgr.sh <server> check       # 아무것도 바꾸지 않는다. CHECK PASSED를 확인한다
bash tools/tgr.sh <server> smoke       # Zork3, 이 서버의 arm마다 episode 2 x 12 step. SMOKE PASSED를 확인한다 (약 3분)
bash tools/tgr.sh <server> run         # 백그라운드로 모든 stream을 시작한다. 다시 실행하면 이어서 돈다
bash tools/tgr.sh <server> status      # 진행: stream별 n/50, 평균 점수
```

- **check가 보는 것**
  - 코드 hash, `.venv_tg`, ROM(`library.z5`, `zork1.z5`, `zork3.z5`)
  - episode 1을 꺼낼 `results/tgab_jer__r4090.tar.gz`, `results/tgab_jer__s5090.tar.gz`
  - vLLM :8000이 `qwen3-32b`, max-model-len 16384, vLLM 0.9.2인지
  - 다른 실험 프로세스가 없는지
- **vLLM이 내려가 있으면** `bash tools/tg.sh <server> serve`로 띄운다(TG와 같은 설정).
- **설정이 다른 vLLM이 떠 있으면** 끄지 말고 보고한다.
- **다른 실험이 GPU를 쓰고 있으면** 시작하지 말고 보고한다.
- **check와 status는 단독으로 실행한다.** 같은 셸 줄에 `run_route.py`나 `tools/tgr.sh <server> all` 같은 문자열이 있으면 프로세스 검사가 그 줄 자체를 잡는다(오탐).
- **smoke가 확인하는 것**: arm마다 설정(mode, 집계, 주입 여부)이 맞는지, episode 1에서 경로를 찾았는지(`route: from episode 1, 19 actions, peak 3`), 경로 행동이 제시됐는지(`offered` > 0).

## 2. 진행과 종료

- **예상 시간**: 재 본 적이 없다. 참고로 s5090에서 stream 13개를 함께 돌릴 때 episode 하나에 약 8분이었다.
  - r4090(per-episode teacher 4개 stream): 12~18시간으로 추정한다. episode가 쌓일수록 step당 teacher 호출이 늘어 뒤로 갈수록 느려진다.
  - a3090(st_all 6개 stream): step당 teacher 호출이 한 번이라 더 가볍다. 대신 프롬프트가 길다(사실 최대 40,000자, 약 9,600 token).
  - **시작하고 episode가 3개쯤 쌓이면 episode당 시간을 사용자에게 보고한다.**
- **로그**
  - 진행: `logs/tgr/queue.log`
  - stream별: `logs/tgr/<arm>_<game>.log`
- **멈춤·재시작 처리**
  - 멈춘 stream은 자동으로 재시작하고(최대 15번), 저장된 episode부터 이어서 돈다.
  - 재시작이 반복되거나 `gave up`이 보이면 보고한다. 특히 a3090에서 입력 길이 초과(16,384 token) 오류가 나는지 본다.
- **끝나면 `run`이 자동으로 처리한다**
  - pack: `results/tgr_jer__<server>.tar.gz`, `results/tgr__<server>.ENV.txt`
  - commit, 그다음 `git pull --rebase && git push`
  - push가 실패하면 사용자가 VS Code에서 push한다.
- **보고할 것**
  - stream별 episode 점수 추이: 앞 10개 평균, 뒤 10개 평균, 전체 평균, 최고점
  - 경로 사용: 결과 JSON `counters`의 `n_route_offered`(경로 행동을 제시한 step), `n_route_added`(후보에 추가한 step), `n_route_followed`(실행한 step)
  - a3090: `counters.n_steps_facts_cut`(사실이 40,000자 제한에 걸린 step 수)

## 3. r4090에서 추가로 확인할 것

50 episode Jericho를 **wmean**으로 돈 결과가 r4090에 남아 있는지 사용자가 물었다. 저장소에는 EMA 결과(`results/tgep50_jer__r4090.tar.gz`)만 있다. 아래를 실행해 나오는 디렉터리와 episode 수를 사용자에게 보고한다. 지우거나 옮기지 않는다.

```bash
find experiments/textgame_skill_sd/runs -maxdepth 4 -type d -name '*wmean*' | while read d; do echo "$d $(find "$d" -name 'task_*_run_*.json' | wc -l)"; done
```

## 4. 결과 위치와 비교 기준

`experiments/textgame_skill_sd/runs/tgr/<server>/jericho/<tag>/<game>/results/task_<index>_run_<trial>.json`

- tag는 `assign/tgr.json`의 `arms`에 있다.
- trial JSON에 새로 생긴 필드
  - `counters`: `route_from`(경로를 가져온 episode), `route_len`, `route_peak`, `n_route_offered`, `n_route_added`, `n_route_followed`, `n_steps_facts_cut`
  - step별: `route_idx`, `route_action`, `route_followed`, `route_ptr`
- 비교 기준(50 episode 평균 점수)

| 게임 | 점수 정보 없음 (EMA) | tgab arm A | JitRL |
|---|---|---|---|
| Library | 9.38 | 14.14 | 16.02 |
| Zork1 | 8.76 | 10.06 | 28.68 |
| Zork3 | 1.50 | 2.48 | 2.26 |
