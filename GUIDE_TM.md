# GUIDE: task 메모리 실험 — EMA vs wmean × switch-off 문턱 (WebArena-Lite + ALFWorld, 네 서버)

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 지침이다. 사용자에게는 **한국어로**, 시각은 **KST(UTC+9)**로 보고한다. 알고 있는 것과 다르거나 문서에 없는 상황이면 추측해서 고치지 말고 사용자에게 보고한다.

**이 실험이 환경 메모리 실험(`GUIDE_EM.md`)을 대신한다.** EM 큐가 돌고 있으면 §1에서 먼저 멈춘다(2026-12-06 사용자 결정).

---

## 0. 무엇을, 왜

메모리를 **task 단위로 축소**한다. 환경 메모리(장부, $f_0$, $q_0$)는 쓰지 않고, R_k 때와 같은 task 메모리(증거 표, skill, trial별 teacher)만 쓴다. 그 위에서 누적 규칙 두 개와 switch-off 문턱 세 개를 비교한다.

| 규칙 | 식 | 인자 |
|---|---|---|
| **EMA** (새로 추가, `--accum ema`) | $R_0 = 0,\; R_k = (1-\lambda) R_{k-1} + \lambda\, r_k$, $\lambda = 0.5$ | action마다 따로 계산한다. silence 문턱 $\varepsilon$은 없다(기존 `action_ema`의 "$\lvert r\rvert \le 0.1$이면 건너뜀"이 없다). $r_k = 0$인 action도 식대로 갱신된다. 이 상태에서 skill이 없거나 switch-off된 teacher는 **건너뛴다**($R_k = R_{k-1}$). |
| **wmean** (`--accum action_wmean`) | $R = \sum_j \lvert r_j\rvert r_j / \sum_j \lvert r_j\rvert$ | R_k 실험과 같다. |

switch-off(spec 3.5): `me0` = `--mask_eps 0`, `me0.1` = `--mask_eps 0.1`, `nomask` = `--no_mask`(teacher를 끄는 단계 자체가 없음).

**순서.** 방법론 하나로 두 벤치마크를 모두 끝낸 뒤 다음 방법론으로 넘어간다. 서버마다 큐 하나가 아래 12 stage를 차례로 돈다.

| # | stage | 벤치마크 | 결과 폴더(arm) |
|---|---|---|---|
| 1 | `wa_ema_me0` | WebArena-Lite | `skill_nostate_K5_ema_b1_l0.5_me0_seed` |
| 2 | `alf_ema_me0` | ALFWorld valid_unseen | `proposed_label_ema_b1_l0.5_me0_W2_nostate_K5_seed` |
| 3 | `wa_wmean_me0` | WebArena-Lite | `skill_nostate_K5_wmean_b1_me0_seed` |
| 4 | `alf_wmean_me0` | ALFWorld | `proposed_label_wmean_b1_me0_W2_nostate_K5_seed` |
| 5 | `wa_ema_me0.1` | WebArena-Lite | `skill_nostate_K5_ema_b1_l0.5_me0.1_seed` |
| 6 | `alf_ema_me0.1` | ALFWorld | `proposed_label_ema_b1_l0.5_me0.1_W2_nostate_K5_seed` |
| 7 | `wa_wmean_me0.1` | WebArena-Lite | `skill_nostate_K5_wmean_b1_me0.1_seed` |
| 8 | `alf_wmean_me0.1` | ALFWorld | `proposed_label_wmean_b1_me0.1_W2_nostate_K5_seed` |
| 9 | `wa_ema_nomask` | WebArena-Lite | `skill_nostate_K5_ema_b1_l0.5_nomask_seed` |
| 10 | `alf_ema_nomask` | ALFWorld | `proposed_label_ema_b1_l0.5_W2_nomask_nostate_K5_seed` |
| 11 | `wa_wmean_nomask` | WebArena-Lite | `skill_nostate_K5_wmean_b1_nomask_seed` |
| 12 | `alf_wmean_nomask` | ALFWorld | `proposed_label_wmean_b1_W2_nomask_nostate_K5_seed` |

- 공통 조건: K=5, state retrieval 없음, seed 고정(`--seed_llm`), skill writer 읽기 수정(`experiments/writer_json.py`, 072d009) 포함.
- 결과는 R_k·EM과 다른 폴더(`runs/tm`)에 저장된다. wmean 세 arm은 폴더 이름이 R_k와 같지만 다시 돈다. 이번 실행은 writer 수정이 들어가 있고, 배정도 R_k와 다르다.

### 0.1 배정 (`assign/tm.json`, `tools/make_tm_assignment.py`)

메모리가 task 단위이므로 task(연속 5 trial)를 어느 stream에 둬도 된다. 그래서 EM 때와 달리 환경 하나를 한 stream에 묶지 않고, 서버 속도에 맞춰 task를 나눈다. **여섯 arm 모두 같은 배정**을 쓴다. 한 task는 모든 arm에서 같은 서버, 같은 세트, 같은 vLLM으로 돈다(짝지은 비교).

| 서버 | GPU / vLLM | WebArena (세트: stream = 세트 × 사이트) | ALFWorld | arm당 예상 | 12 stage 예상 |
|---|---|---|---|---|---|
| `s5090` | RTX 5090 × 2, :8000 | 세트 a·b·c, 4개 사이트: 67 task (shopping 24, admin 18, gitlab 14, reddit 11) | 53 game, 12 stream | 약 3.6 h (WA 2.0 + ALF 1.5 + 복원) | 약 22 h |
| `a3090` | RTX 3090 × 4, :8000 + :8002 | 세트 a·b, 4개 사이트: 39 task (14 / 11 / 8 / 6) | 29 game, 12 stream | 약 3.6 h (2.0 + 1.3 + 복원) | 약 22 h |
| `b3090` | RTX 3090 × 4, :8000 + :8002 | 세트 a·b, gitlab만: 8 task | 29 game, 12 stream | 약 3.6 h (1.6 + 1.8 + 복원) | 약 22 h |
| `r4090` | RTX 4090 × 2, :8000 | 세트 a, shopping·admin·reddit: 15 task (7 / 6 / –/ 2) | 23 game, 10 stream | 약 3.6 h (2.0 + 1.3 + 복원), **추정** | 약 22 h |

- **예상 시간의 근거.** task(game)의 비용은 R_k 결과의 5 trial step 수(arm 평균, `assign/tm_steps.json`)다. 서버 속도는 R_k에서 같은 stream 수로 잰 step당 초다(s5090 WA 17.5 / ALF 16.7, a3090 24.5 / 29.0, b3090 21.5 / 33.0). r4090은 측정값이 없어 WA 24 / ALF 30으로 가정했다. WebArena 시간은 가장 긴 stream으로 정한다. ALFWorld는 서버별 arm 합계(복원 + WA + ALF)가 같아지도록 game을 나눴다. 그래서 b3090(WebArena stream 2개)과 r4090은 WebArena를 적게 맡는다.
- r4090이 가정보다 많이 느리면(예: 첫 arm이 5 h를 넘으면) 보고한다. **도는 중에 배정을 바꾸지 않는다.** arm 사이 짝이 깨진다.
- 배정을 바꾸려면 사용자 승인을 받은 뒤 `tools/make_tm_assignment.py`의 `LAYOUT`만 고친다. 그리고 `python3 tools/make_tm_assignment.py`로 다시 만들고 `env/code.sha256`을 갱신해 commit하면, 네 서버가 pull한다.

### 0.2 반드시 지킬 것

1. **코드를 고치지 않는다.** `check`의 첫 줄(`code = env/code.sha256`)이 ok여야 한다.
2. **LLM 설정은 K5·R_k·EM과 같다**: vLLM 0.9.2, fp16, Qwen3-32B-AWQ, max-model-len 16384, TP 2, `--enforce-eager`. 서버의 모든 arm이 같은 vLLM으로 돈다.
3. 다른 실험(EM 큐 포함)이 같은 세트나 GPU를 쓰고 있으면 시작하지 않는다(§1에서 멈춘다).
4. 결과 폴더(`runs/`), EM의 부분 결과(`runs/em/`), `*_before_restore_*` 백업은 사용자 확인 없이 지우지 않는다.
5. 큐가 도는 동안 세트를 손으로 복원하지 않는다.

---

## 1. 환경 메모리(EM) 실험 멈추기

```bash
cd /workspace/boosting_exp
bash tools/em.sh <server> status | tail -n 20     # 멈추기 전 진행 상황을 사용자에게 보고한다
git pull --ff-only                                 # tools/tm.sh 를 받기 위해 (아래 §2)
bash tools/tm.sh <server> stop_em                  # 큐 → launcher → stream 순서로 멈춘다. 마지막 줄 "... stopped on <server>"
```

- `pkill -f "tools/em.sh ..."`처럼 명령줄 전체에 맞추는 kill을 직접 쓰지 않는다. kill하는 shell 자신의 명령줄에도 같은 글자가 들어 있어 shell이 함께 죽는다. `stop_em`은 이 문제를 피한다.
- vLLM은 멈추지 않는다(그대로 쓴다).
- EM 부분 결과는 그대로 둔다. pack이나 push는 사용자가 요청할 때만 한다.
- **s5090은 2026-12-06 22:35 KST에 이미 멈췄다.** alf_me0 670/670 완료, alf_me0.1 395/670 상태였다.

## 2. 저장소

```bash
cd /workspace/boosting_exp
git status --short | grep -v '^??'  # 수정된 tracked 파일이 없어야 한다 (있으면 보고)
git pull --ff-only
git log -1 --format='%h %s'         # 네 서버가 같은 commit이어야 한다: 사용자에게 hash를 알린다
sha256sum -c --quiet env/code.sha256 && echo "code OK"
```

## 3. 서버별 준비

네 서버 모두 R_k나 EM 때 만든 환경을 그대로 쓴다. 없는 것만 만든다.

| 서버 | `.venv` (WebArena) | `.venv_alf` (ALFWorld) | 비고 |
|---|---|---|---|
| s5090 | 있음 | 있음 | 세트 a·b·c 4개 사이트 |
| a3090 | 있음 | 있음(R_k) | 세트 a·b 4개 사이트 |
| b3090 | 있음 | 있음(R_k) | 세트 a·b gitlab. host `/data` 여유가 60 GB 미만이면 보고(복원마다 백업 컨테이너가 남는다: 12 stage → 세트당 6번) |
| r4090 | 있음(EM) | **없을 수 있음** → `bash tools/tm.sh r4090 setup_alf` | 세트 a: shopping, shopping_admin, reddit(gitlab 없음) |

- `setup_alf`는 `.venv_alf`(Python 3.11.9, `env/requirements_alfworld.txt`)를 만든다. 마지막에 `alfworld 0.4.2 textworld 1.7.0`, `all rule checks passed`, `wmean checks passed`, `ema checks passed`가 나와야 한다.
- ALFWorld 데이터는 `ALFWORLD_DATA=/workspace/alfworld_data`(기본값)다. r4090에 없으면 사용자에게 받을 방법을 묻는다(다른 서버의 `/workspace/alfworld_data`를 복사, 약 2 GB). 다른 곳에 있으면 모든 단계에 `ALFWORLD_DATA=...`를 붙인다.
- **r4090 WebArena:** 세 사이트가 **세트 a** 포트(7770, 7780, 9999)에 있어야 한다. 다른 세트에 있으면 시작하지 말고 보고한다. 복원 도구의 python이 `/workspace/venvs/webarena/bin/python`에 없으면 모든 단계에 `RESTORE_PY=/workspace/boosting_exp/.venv/bin/python`을 붙인다(EM 때와 같다).

## 4. vLLM

떠 있으면 건너뛴다(`curl -sf localhost:8000/v1/models`, 3090은 :8002도). 없으면 다음과 같이 띄운다.

```bash
# s5090 (일반 serve는 5090에서 죽는다: NCCL preload 필요)
N=$HOME/nccl_cu12/nvidia/nccl/lib/libnccl.so.2
LD_PRELOAD=$N VLLM_NCCL_SO_PATH=$N NCCL_P2P_DISABLE=1 VLLM_PYTHON=$HOME/vllm_env092/bin/python bash tools/start_vllm_5090.sh
# a3090, b3090
VLLM_PYTHON=/workspace/vllm_env/bin/python bash tools/tm.sh <server> serve      # 마지막 줄 LLM servers OK
# r4090 (EM 때 띄운 방식 그대로. NCCL_P2P_DISABLE=1을 썼다면 다시 쓴다)
VLLM_PYTHON=~/vllm_env/bin/python bash tools/tm.sh r4090 serve
```

## 5. 사전 점검

```bash
bash tools/tm.sh <server> check         # 아무것도 바꾸지 않는다. 마지막 줄 CHECK PASSED
```

- 셋째 줄에 이 서버의 WebArena slot과 ALFWorld game 수가 나온다. §0.1 표와 같은지 본다.
- `down <slot> <site>`는 실패가 아니다. 큐가 복원한다.
- `other experiment processes`가 FAIL이면 §1을 먼저 한다.

## 6. smoke test

```bash
bash tools/tm.sh <server> smoke         # 20~40분. 마지막 줄 SMOKE PASSED
```

- **WebArena:** 이 서버 첫 slot의 첫 사이트, 첫 task를 EMA me0로 2 trial 돌린다. 사이트가 바뀔 수 있지만, 큐가 stage 1 전에 복원하므로 괜찮다.
- **ALFWorld:** game 21을 EMA me0로 2 trial 돌린다.
- **확인할 것:** `accum=ema`, `lam=0.5`, `mask_eps=0.0`, `k=5`, `max_candidates`가 4~5, `seed_llm=True`, `env_memory=False`, `server=`가 이 서버 이름. trial 2의 `teacher_calls`는 보통 0보다 크다. trial 1에서 skill이 하나도 만들어지지 않았으면 0일 수 있으므로 통과 조건이 아니다. `success`도 통과 조건이 아니다.
- 결과는 `runs/smoke_tm`에 따로 저장되고 본 결과에 섞이지 않는다.

## 7. 본 실행 (큐)

```bash
bash tools/tm.sh <server> run           # 백그라운드. 로그 logs/tm/queue.log
```

- **WebArena stage:** 이 서버의 모든 세트를 기준 이미지로 복원하고 `check_login`을 돌린다. 그다음 slot(세트)마다 launcher를 띄운다. launcher는 사이트마다 stream을 하나씩 띄우고, 각 stream은 맡은 task를 번호 순서대로 5 trial씩 돈다. 모든 slot이 끝날 때까지 기다린다.
- **ALFWorld stage:** `launch_alf.py --assign assign/tm.json`이 stream(s5090·a3090·b3090은 12개, r4090은 10개)을 띄운다. 각 stream은 맡은 game을 5 trial씩 돈다.
- **서버끼리 기다리지 않는다.** 배정이 균형을 맞추므로 stage가 끝나는 시각은 서버마다 비슷하다.
- **이어서 돌리기:** 큐가 멈췄으면 `run`을 다시 실행한다. 끝난 stage와 끝난 trial은 건너뛴다. trial이 있는 WebArena stage는 복원하지 않고 이어 간다.
- **실패 시:** 복원이 실패하거나 launcher가 `gave up`하면 큐가 멈춘다(`queue stops`). 원인을 보고한다.

## 8. 모니터링

```bash
bash tools/tm.sh <server> status        # stage별 완료 trial / 맡은 trial
tail -n 5 logs/tm/queue.log
```

| 확인 | 명령 | 정상 |
|---|---|---|
| 큐 | `pgrep -af "tools/tm[.]sh <server> queue"` | 1개 |
| WebArena | `pgrep -af "launch_skill[.]py"`, `pgrep -fc "run_skill_web[.]py"` | WA stage 중 launcher = slot 수, stream = (세트, 사이트) 수 |
| ALFWorld | `pgrep -af "launch_alf[.]py"`, `pgrep -fc "alfworld_skill_sd/run_skill[.]py"` | ALF stage 중 launcher 1개, stream 10~12개(끝나면 줄어든다) |
| 재시작/포기 | `grep -h "restart\|gave up\|killing" logs/tm/*.log experiments/alfworld_skill_sd/runs/tm/<server>/streams/*.log \| tail` | 가끔의 restart는 정상. `gave up`은 비정상 |
| vLLM | `curl -sf localhost:8000/v1/models` (3090은 :8002도) | 응답 |

- **문제가 생기면:** vLLM이 죽었으면 §4대로 다시 띄운다. 사이트 컨테이너가 멈췄으면 복원하지 말고 보고한다. traceback, 디스크 부족, HTTP 400 증가는 실행을 그대로 두고 즉시 보고한다. 코드는 고치지 않는다.
- **알려진 현상:** reddit은 글쓰기 횟수 제한("You cannot post more. Wait a while before trying again.")이 있어 posting task(133, 135~140)의 뒤쪽 trial이 막힐 수 있다. 실패로 보고하지 않고 결과 분석에서 따로 센다. 이번에는 reddit task가 여섯 세트에 흩어져 있어 R_k보다 덜할 것이다.
- 기존에 반복된 현상(K5·R_k): reddit task 5의 watchdog hang, shopping task 10과 shopping_admin task 108의 Chromium crash. launcher가 다시 시작하므로 `gave up`이 아니면 보고만 한다.
- **보고 형식:** 한국어, KST. stage별 진행, 예상 종료, 이상 여부. 성능 수치는 사용자가 물을 때만 보고한다.

## 9. 완료와 결과 전송

- **완료 조건:** `status` 마지막 줄이 `COMPLETE <server>`이고, `queue.log` 끝에 `QUEUE DONE <server>`가 있다.
- 중간 결과를 보내 달라고 하면 같은 `pack`을 쓴다(커밋 메시지에 partial이라고 적는다).

```bash
bash tools/tm.sh <server> pack          # results/tm_wa__<server>.tar.gz, tm_alf__<server>.tar.gz, tm__<server>.ENV.txt 를 commit
git pull --rebase && git push
```

- push 권한이 없거나 100 MB 넘는 파일이 있으면 push하지 말고 보고한다. s5090은 Claude의 shell에 GitHub 인증이 없다. 사용자가 VS Code 터미널에서 `git push`한다.
- 사용자에게 알릴 것: 완료 시각(KST), trial 수, commit hash, ENV의 vLLM 버전과 dtype, 이상(재시작, vLLM 재기동, NCCL 설정).

## 10. 결과 모으기 (한 서버에서, 네 서버가 모두 push한 뒤)

```bash
git pull
.venv/bin/python tools/tm_merge.py      # arm별 WebArena 사이트별 / ALFWorld 방별 Average / Final, 배정·서버·arm 인자 검사
```

일부만 도착했을 때는 `--allow_missing`을 붙인다. 합친 결과는 `runs/tm_main/`에 저장된다(R_k의 `runs/main`과 섞이지 않는다).

## 11. 하지 말 것

- 코드, requirements, vLLM 인자, 배정 파일을 서버에서 따로 바꾸기
- 도는 중에 배정 바꾸기, 도는 중인 세트를 손으로 복원하기
- EM 큐와 이 큐를 동시에 돌리기
- smoke 결과(`runs/smoke_tm`)를 본 결과와 섞기
- 결과 해석이나 추가 실험을 사용자 요청 없이 시작하기

---

## 부록: 구현 위치

| 내용 | 파일 |
|---|---|
| EMA 규칙 `ema` (WebArena / ALFWorld, 같은 코드) | `experiments/webarena_skill_sd/agent_web.py`, `experiments/alfworld_skill_sd/agent_skill.py`의 `accumulate` |
| 결과 폴더 이름(`ema_b1_l0.5_me…`) | `run_skill_web.py`, `run_skill.py`의 `variant_tag` |
| EMA 검사(첫 항 $\lambda r_1$, $\varepsilon$ 없음, None 건너뜀, $r=0$이면 줄어듦) | `experiments/alfworld_skill_sd/test_rules.py`, `experiments/webarena_skill_sd/test_offline.py` |
| ALFWorld arm `alf_ema_me0`, `alf_ema_me0.1`, `alf_ema_nomask` | `experiments/alfworld_skill_sd/launch_alf.py` |
| 배정 생성, task 비용 | `tools/make_tm_assignment.py`, `assign/tm.json`, `assign/tm_steps.json` |
| 큐, 진행, 취합 | `tools/tm.sh`, `tools/tm_status.py`, `tools/tm_merge.py` |
