# GUIDE: 환경이 보여 준 것만 reward로 쓰는 정책 — ALFWorld, a3090과 r4090

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 지침이다. 사용자에게는 **한국어로**, 시각은 **KST(UTC+9)**로 보고한다. 문서와 다른 상황이 생기면 추측해서 고치지 말고 사용자에게 보고한다.

## 0. 무엇을

같은 후보 5개를 세 가지 입력으로 채점한다: 기록 없음 `log_p`, 이전 trial의 기록 전체 `log_f`, 해 본 후보 목록(환경 반응은 가림) `log_f0`.

| arm | 고르는 점수 | 결과 폴더 |
|---|---|---|
| A self-teacher (`alf_er_st`) | `log_f` | `records_label_st_K5_seed` |
| B β=1 (`alf_er_b1`) | `log_p + (log_f − log_f0)` | `records_label_env_b1_K5_seed` |
| C β=2 (`alf_er_b2`) | `log_p + 2(log_f − log_f0)` | `records_label_env_b2_K5_seed` |
| D 일정한 벌점 (`alf_er_pen`) | `log_f − c·[해 본 후보]` | `records_label_pen_c<c>_K5_seed` |

- 모든 arm의 trial 1은 기존 self-teacher(`results/st_alf__*`)의 trial 1을 그대로 복사한 것이다. trial 2~5만 돈다.
- 기록은 환경 반응 원문이다. LLM이 문장을 쓰는 단계는 없다.
- **stage A**에서 A만 돌린다. 두 서버의 A 로그로 통과 여부와 c를 정한 뒤 **stage BCD**를 돌린다. 통과하지 못하면 거기서 멈춘다.

배정(`assign/er.json`): `assign/st.json`에서 a3090과 r4090의 game은 그대로 두고, 쓰지 않는 s5090의 53 game만 두 서버로 옮겼다. 한 game은 모든 arm에서 같은 서버로 돈다.

| 서버 | game | stream | arm 하나의 예상 시간 |
|---|---|---|---|
| a3090 | 61 | 12 (:8000, :8002) | 약 2.0 h |
| r4090 | 73 | 10 (:8000) | 약 2.0 h |

예상 시간은 기존 self-teacher의 step당 시간으로 계산했다.

### 지킬 것

1. 코드를 고치지 않는다. `check`의 `code = env/code.sha256`이 ok여야 한다.
2. vLLM 설정은 기존과 같다 (vLLM 0.9.2, Qwen3-32B-AWQ, max-model-len 16384).
3. `runs/`의 결과를 지우지 않는다. `git add -A`는 쓰지 않는다.
4. `assign/er_gate.json`을 손으로 만들거나 고치지 않는다.

## 1. stage A (두 서버에서 각각)

```bash
cd /workspace/boosting_exp && git pull
bash tools/er.sh <server> check      # CHECK PASSED. vLLM이 없으면 bash tools/tm.sh <server> serve
bash tools/er.sh <server> smoke      # SMOKE PASSED
bash tools/er.sh <server> run A      # background. 다시 실행하면 이어서 돈다
bash tools/er.sh <server> status
```

끝나면 `results/er_alf_A__<server>.tar.gz`를 자동으로 commit한다. 그다음 `git pull --rebase && git push` 한다. push가 인증 때문에 실패하면 사용자가 VS Code 터미널에서 한다.

smoke가 출력하는 `same prompt scored twice`는 같은 prompt를 두 번 채점한 차이다. `|r_env|`가 이보다 커야 의미가 있으므로 두 값을 함께 보고한다.

## 2. 통과 판정 (a3090에서 한 번)

```bash
git pull
bash tools/er.sh a3090 gate          # 표 출력 + assign/er_gate.json (logs/er/gate.txt)
git add assign/er_gate.json && git commit -m "ALFWorld environment-shown reward: stage 1 decision"
git pull --rebase && git push
```

통과 기준 (β=1이나 β=2 중 하나라도 둘 다 만족):

1. "안 가 본 곳"을 고른 비율이 A보다 높고, 차이의 95% 구간(game 단위 bootstrap 10,000번)이 0보다 위에 있다.
2. "목표 위치"를 고른 비율이 A보다 5%p 넘게 낮지 않다.

c가 0 이하이면 D는 돌리지 않는다. 판정 규칙은 `tools/er_analyze.py` 첫머리에 있고, 실험 전에 고정했다.

## 3. stage BCD (통과했을 때만, 두 서버에서 각각)

> **돌리지 않는다 (2026-12-23 변경).** ScienceWorld에서 B와 C가 기준을 통과하지 못해 `GUIDE_ERV.md`의 실험으로 대신한다.

```bash
git pull
bash tools/er.sh <server> run BCD    # B -> C -> D
bash tools/er.sh <server> status
```

끝나면 `results/er_alf_BCD__<server>.tar.gz`를 commit하고 push한다.

## 4. 취합 (a3090)

```bash
git pull && python3 tools/er_analyze.py final
```

성공률(134개 전체, trial 1 뒤에도 목표 위치를 모르는 game, 나머지)과 dynamics 지표를 낸다. 구간이 0을 포함하면 "차이를 확인하지 못했다"고 적는다.

spec은 위치를 모르는 game을 23개로 적었지만, 그 규칙이 문서에 없어 재현하지 못했다. 이 저장소의 규칙으로는 17개다.
