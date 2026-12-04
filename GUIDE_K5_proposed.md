# GUIDE: K5 proposed를 세 서버에 나눠 돌리기

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 지침이다. 사용자에게는 **한국어로**, 시각은 **KST(UTC+9)**로 보고한다. 아는 것과 다르거나 문서에 없는 상황이면 추측해서 고치지 말고 사용자에게 보고한다.

---

## 0. 무엇을, 왜

- **arm:** `skill_nostate_K5_seed` = skill self-distillation, `proposed` 모드(가중치 없는 action-wise EMA + 페이지 단위 마스킹), 후보 K=5, state retrieval 없음, seed 고정(`--seed_llm`).
  ```
  run_skill_web.py --no_state_retrieval --k 5 --seed_llm
  ```
- **목적:** 이미 돌린 K5 boost arm들(`skill_nostate_K5_boost_seed_*`)과 같은 조건의 기준선. WebArena-Lite 129 task × 5 trial = 645 trial.
- **나누는 방법:** 메모리(증거 테이블 D, skill F)는 **task마다 초기화**된다. 그래서 task 하나의 5 trial만 한 세트에서 연속으로 돌리면, 서로 다른 task는 다른 서버·세트에서 동시에 돌려도 방법이 같다. 129개 task를 7개 slot(서버의 컨테이너 세트)에 미리 배정했다(`assign/k5_proposed.json`).
  - 이전 arm들에서 trial 1 시작 시 이미 충족된 state_change task는 0/58이었다. 앞 task의 DB 변경이 다음 task에 영향을 준 사례가 없었다는 뜻이다.
- **예상 시간:** 서버마다 준비 약 1시간 + 실행 약 3~4시간. 서버끼리 기다리지 않는다. 끝나면 결과를 git으로 모은다.

### 0.1 배정 (`assign/k5_proposed.json`)

| slot | shopping | shopping_admin | gitlab | reddit | 예상(가장 긴 stream) |
|---|---|---|---|---|---|
| s5090-a | 9 | 7 | 4 | 4 | 3.6h |
| s5090-b | 8 | 7 | 4 | 4 | 3.5h |
| s5090-c | 9 | 7 | 4 | 3 | 3.5h |
| a3090-a | 10 | 7 | 5 | 4 | 3.6h |
| a3090-b | 9 | 7 | 5 | 4 | 3.5h |
| b3090-a | – | – | 4 | – | 2.9h |
| b3090-b | – | – | 4 | – | 2.9h |

- 숫자는 task 수이고, task id는 JSON에 있다. 예상 시간은 기준 서버(RTX 3090 × 4, stream 8개)의 task별 소요 시간(`assign/task_minutes.json`)으로 계산했다. s5090은 서버 하나에 stream 12개가 붙으므로 1.2배 느리다고 가정했다.
- **b3090은 gitlab만 맡는다.** 디스크가 95% 차 있어서 새 컨테이너(특히 64 GB짜리 shopping 이미지)를 만들지 않는다.
- **a3090은 shopping, gitlab, reddit 컨테이너를 새로 만든다.** 이미지는 이미 있고, restore 단계가 만든다.
- 배정을 바꾸려면 사용자 승인을 받은 뒤 `tools/make_assignment.py`의 `LAYOUT`을 고치고, 한 곳에서 다시 만들어 commit한 다음 세 서버가 모두 pull한다. **서버마다 따로 배정을 바꾸지 않는다.**

### 0.2 반드시 지킬 것

1. **코드를 고치지 않는다.** `bash tools/k5p.sh <server> check`의 첫 줄(`code = env/code.sha256`)이 ok여야 한다. 오류가 나면 코드를 고치지 말고 오류와 함께 보고한다.
2. **LLM 설정을 바꾸지 않는다.** 기준 run은 vLLM **0.9.2, fp16**(AWQ 기본값), Qwen3-32B-AWQ, `max-model-len 16384`, TP 2, `--enforce-eager`이었다(§3). 유일한 예외는 §3.2의 s5090 fallback이고, 쓰면 반드시 보고한다.
3. **사이트 주소는 `172.17.0.1`로 둔다.** seed를 공유하려면 prompt가 기준 run과 같아야 한다. 세트 b/c의 포트는 코드가 prompt 안에서 세트 a 포트로 바꿔 쓴다.
4. **slot이 도는 동안 그 세트를 복원하지 않는다.** 한 세트 = 한 slot이다. 다른 실험(ver1/ver2 등)이 같은 세트나 GPU를 쓰고 있으면 시작하지 말고 보고한다.
5. **세트 이름과 포트:** 세트 a는 기본 포트(shopping 7770, shopping_admin 7780, gitlab 8023, reddit 9999), 세트 b는 +10000, 세트 c는 +20000이다. 컨테이너 이름은 `shopping`, `shopping_b`, `forum_c`처럼 짓는다(reddit은 `forum`). 이 규칙은 `/workspace/boosting/third_party/jitrl/.../host/restore_site.py`를 따른다.

---

## 1. 이 서버는 어느 것인가

사용자에게 확인한다. 아래 표는 참고용이다.

| 이름 | GPU | 세트 | vLLM |
|---|---|---|---|
| `s5090` | RTX 5090 × 2 | a b c | TP-2 서버 1개 (:8000), stream 12개가 공유 |
| `a3090` | RTX 3090 × 4 | a b | TP-2 서버 2개 (:8000 shopping·reddit, :8002 shopping_admin·gitlab) |
| `b3090` | RTX 3090 × 4 | a b | 위와 같음 (gitlab만 쓰므로 :8002만 실제로 쓰임) |

아래 명령의 `<server>`는 이 이름이다.

---

## 2. 저장소와 Python 환경

```bash
cd /workspace
[ -d boosting_exp ] && (cd boosting_exp && git pull --ff-only) || git clone https://github.com/leejjae/boosting_exp.git
cd /workspace/boosting_exp
git log -1 --format='%h %s'          # 세 서버가 같은 commit이어야 함: 사용자에게 hash를 알린다
sha256sum -c --quiet env/code.sha256 && echo "code OK"

# 실행 환경 (.venv): 기준 run의 venv와 같은 버전 (BrowserGym 0.14.3, Playwright 1.44.0)
uv venv .venv --python 3.11.9
uv pip install --python .venv/bin/python -r env/requirements_webarena.txt
.venv/bin/python -m playwright install --with-deps chromium     # 실패하면: playwright install chromium (+ root로 install-deps)
mkdir -p ~/nltk_data && cp -r env/nltk_data/* ~/nltk_data/
.venv/bin/python experiments/webarena_skill_sd/test_offline.py   # all offline checks passed / boilerplate checks passed
```

- 사이트 복원에는 이 서버에 이미 있는 도구를 쓴다. `/workspace/boosting/third_party/jitrl/experiments/webarena_sd/site_restore.py`(SSH로 Docker host에서 복원)와, 그 파이썬인 `/workspace/venvs/webarena/bin/python`이다.
- 연결 설정 `host/host_restore_connection.json`은 ver1/ver2 때 서버마다 만들어 둔 것이다. 없으면 보고한다.
- 경로가 다르면 실행할 때 `RESTORE=... RESTORE_PY=...`로 넘긴다.

---

## 3. vLLM

### 3.1 3090 서버 (a3090, b3090): 기준 run과 동일

```bash
ls /workspace/vllm_env/bin/python ~/vllm_env/bin/python 2>/dev/null     # vLLM 0.9.2 환경이 이미 있는지
/workspace/vllm_env/bin/python -c "import vllm, torch; print(vllm.__version__, torch.__version__)"   # 0.9.2 2.7.0+cu126
# 없으면 만든다:
#   uv venv ~/vllm_env --python 3.11.9 && uv pip install --python ~/vllm_env/bin/python -r env/requirements_vllm.txt
VLLM_PYTHON=/workspace/vllm_env/bin/python bash tools/k5p.sh <server> serve
```

`serve` 단계는 `tools/start_vllm.sh`(GPU 0,1 → :8000, GPU 2,3 → :8002)를 띄운 뒤 `tools/check_llm.py --long`을 돌린다. 마지막 줄이 `LLM servers OK`여야 한다. `--long`은 약 8천 토큰짜리 prompt의 logprob이 유한한지 보는 fp16 overflow 검사다.

### 3.2 s5090: 0.9.2 + fp16을 먼저 시도한다

기준 run과 같은 vLLM 0.9.2를 쓴다. 다만 RTX 5090(Blackwell)에는 CUDA 12.8용 torch가 필요하므로 따로 설치한다.

```bash
uv venv ~/vllm_env092 --python 3.11.9
# env/requirements_vllm.txt는 CUDA 12.6 런타임(nvidia-*-cu12==12.6.x)을 고정하므로 여기서는 쓰지 않는다.
# vllm과 torch 버전만 기준 run과 맞추고, 나머지는 CUDA 12.8 빌드로 풀리게 둔다.
uv pip install --python ~/vllm_env092/bin/python vllm==0.9.2 torch==2.7.0 \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
~/vllm_env092/bin/python -c "import vllm, torch; print(vllm.__version__, torch.__version__, torch.cuda.get_device_capability(0))"
#   기대: 0.9.2 2.7.0+cu128 (12, 0)   (torch가 +cu126이면 5090에서 돌지 않는다)
VLLM_PYTHON=~/vllm_env092/bin/python bash tools/k5p.sh s5090 serve
```

**fallback:** 위 설치가 안 되거나, 서버가 뜨지 않거나(`no kernel image`, `sm_120` 관련 오류), `check_llm.py --long`이 실패하는 경우에만 쓴다.

```bash
pkill -f "vllm.entrypoints.openai.api_server.*--port 8000"; sleep 20
DTYPE=bfloat16 VLLM_PYTHON=/workspace/venvs/vllm/bin/python bash tools/start_vllm_5090.sh
.venv/bin/python tools/check_llm.py --ports 8000 --long
```

- fallback은 이 서버에 있는 vLLM 0.25.1(ver1/ver2용)에 bfloat16을 쓴다. 0.25.1을 fp16으로 돌리면 긴 WebArena 페이지에서 logprob이 inf/NaN이 되고 HTTP 400이 나므로 bf16으로 간다. 2026-12-03에 확인한 문제다.
- **fallback을 썼으면 즉시 사용자에게 보고한다**(어떤 오류 때문인지 포함). 결과 분석에서 s5090 trial을 따로 볼 수 있도록 `results/*ENV.txt`에도 버전이 남는다.

공통: GPU 메모리 부족으로 뜨지 않으면 다른 프로세스가 GPU를 쓰는지 본다(`nvidia-smi`). 인자를 바꿔서 해결하지 않는다.

---

## 4. 사전 점검

```bash
bash tools/k5p.sh <server> check
```

아무것도 바꾸지 않는다. 마지막 줄이 `CHECK PASSED`여야 한다. 확인하는 것은 다음과 같다.
- code와 배정 파일, venv, 복원 도구와 SSH 연결(plan only)
- GPU가 비었는지(또는 vLLM이 떠 있는지)
- 다른 실험 프로세스가 없는지
- 맡은 (세트, 사이트)가 응답하는지
- 디스크와 RAM

- `down ...`은 실패가 아니다. 컨테이너가 없거나 멈춘 사이트로, restore 단계가 만든다.
- **b3090:** 디스크 여유가 60 GB 미만이면 진행하지 말고 보고한다. 복원은 기존 컨테이너를 `*_before_restore_*`로 남기므로 쓰기 계층만큼 디스크가 늘어난다. 지울지는 사용자가 정한다.
- **a3090:** 사이트 4개 × 세트 2개를 띄우면 RAM을 많이 쓴다. restore 뒤에 `free -g`의 available이 20 GB 미만이면 실행 전에 보고한다.

---

## 5. 사이트 복원

```bash
bash tools/k5p.sh <server> restore        # 15~40분 (gitlab 부팅이 가장 김)
```

- 이 서버 slot의 모든 (세트, 사이트)를 jitrl `site_restore.py --execute`로 기준 이미지에서 다시 만든다(4개씩 병렬). 행 수, HTTP, 로그인을 확인하고, 기존 컨테이너는 `*_before_restore_*`로 남긴다.
- 이어서 `check_login.py --set <x> --sites <맡은 사이트> --host_checked_by jitrl_site_restore`가 `restore_checks/set_<x>.json`을 기록한다. launcher는 이 기록이 있어야 세트를 점유한다.
- 마지막 줄이 `RESTORE PASSED`여야 한다. 실패하면 `logs/k5p/restore_<set>_<site>.log`의 끝을 보고 그 사이트만 다시 한다.
  ```bash
  /workspace/venvs/webarena/bin/python /workspace/boosting/third_party/jitrl/experiments/webarena_sd/site_restore.py <site> --set <x> --execute
  .venv/bin/python experiments/webarena_baselines/check_login.py --set <x> --sites <그 세트의 맡은 사이트 전부> --host_checked_by jitrl_site_restore
  ```
  두 번 해도 안 되면 보고한다.

---

## 6. smoke test

```bash
bash tools/k5p.sh <server> smoke          # 10~20분
```

- gitlab task 39(읽기 전용 navigation)를 세트 a에서 2 trial 돌린다. 사이트 상태를 바꾸지 않으므로 다시 복원할 필요가 없다. 결과는 `runs/smoke_k5p`에 따로 저장되고 본 결과에 섞이지 않는다.
- `SMOKE PASSED`여야 한다. trial 2에서 `teacher_calls` > 0이면 trial 1의 skill이 teacher로 쓰인 것이다.
- `server=`가 이 서버 이름으로 찍혀야 한다.
- `success`는 통과 조건이 아니다.

---

## 7. 본 실행

```bash
bash tools/k5p.sh <server> launch
```

- slot(세트)마다 launcher 하나를 백그라운드로 띄운다. launcher는 세트를 점유하고, 맡은 사이트마다 stream을 하나씩 띄운다(`--task_ids`로 배정된 task만). stream이 죽으면 60초 뒤 마지막 저장 trial 다음부터 이어 간다(최대 20회).
- 결과: `experiments/webarena_skill_sd/runs/k5p/<slot>/skill_nostate_K5_seed/<site>/results/task_<id>_trial_<k>.json`
- 로그: `logs/k5p/launch_<slot>.log`, 각 stream은 같은 결과 폴더의 `stream.log`
- launcher가 사라졌으면 같은 명령을 다시 실행한다. 돌고 있는 slot은 건너뛰고 끝난 trial은 이어 간다.

---

## 8. 모니터링

```bash
bash tools/k5p.sh <server> status                                     # slot·사이트별 진행, 성공 수, ETA(KST)
nohup .venv/bin/python tools/k5p_status.py --server <server> --watch 1800 > logs/k5p/status.log 2>&1 &
```

| 확인 | 명령 | 정상 |
|---|---|---|
| launcher | `pgrep -af "launch_skill[.]py"` | 이 서버 slot 수만큼 (s5090 3, a3090 2, b3090 2) |
| vLLM | `curl -sf localhost:8000/v1/models` (3090은 :8002도) | 응답 |
| 재시작/포기 | `grep -h "restart\|gave up" logs/k5p/launch_*.log \| tail` | 가끔의 restart는 정상, `gave up`은 비정상 |
| fp16 overflow | `grep -c "Out of range\|400 Bad" logs/vllm_800*.log` | 0 또는 아주 적음 (기준 run: 61,600건 중 2건) |

문제가 생기면 다음과 같이 한다.

| 상황 | 할 일 |
|---|---|
| vLLM이 죽음 | `serve` 단계를 다시 실행한다. stream은 LLM 호출을 재시도하고, 실패하면 launcher가 재시작한다 |
| `gave up` | 해당 `stream.log` 끝에서 원인을 확인하고 `launch`를 다시 실행한다. 같은 원인으로 반복되면 보고 |
| 사이트 컨테이너가 멈춤 | 복원하지 말고 사용자에게 보고한다(host에서 `docker start <이름>`만) |
| 디스크 부족, traceback, HTTP 400이 늘어남 | 실행은 그대로 두고 즉시 보고. 코드는 고치지 않는다 |

보고 형식(한국어, KST): 서버의 `완료 trial / 맡은 trial`, slot별 진행, 예상 종료 시각, 이상 여부. 성능 수치는 사용자가 물을 때만 보고한다.

---

## 9. 완료와 결과 전송

완료 조건: `status`의 마지막 줄이 `COMPLETE <server>`이고, 각 launcher 로그 끝에 `... done`이 있다.

```bash
bash tools/k5p.sh <server> pack           # results/skill_nostate_K5_seed__<server>.tar.gz (+ .ENV.txt) 를 commit
git pull --rebase && git push
```

- 서버마다 파일 이름이 달라서 rebase 충돌이 나지 않는다. push 권한 문제나 100 MB 넘는 파일이 있으면(예상 10~30 MB) push하지 말고 보고한다.
- 사용자에게 알릴 것: 완료 시각(KST), trial 수, commit hash, `ENV.txt`의 vLLM 버전과 dtype, 실행 중 이상(재시작 횟수, vLLM 재기동, fallback 여부).

---

## 10. 결과 모으기 (한 서버에서, 세 서버가 모두 push한 뒤)

```bash
git pull
.venv/bin/python tools/k5p_merge.py      # 645 trial 검사 + 표
```

- 확인하는 것: 모든 task가 trial 1~5를 한 번씩 갖는지, 배정된 slot(서버, 세트)에서 돌았는지, arm 인자가 맞는지.
- 합친 결과는 `experiments/webarena_skill_sd/runs/main/skill_nostate_K5_seed/<site>/results/`에 놓인다. 기준 run의 집계 형식과 같은 위치다.
- 일부만 도착했을 때 미리 보려면 `--allow_missing`을 붙인다.

---

## 11. 하지 말 것

- 코드, requirements, vLLM 인자, 모델, 사이트 주소, 배정 파일을 서버에서 따로 바꾸기
- 도는 중인 세트를 복원하기, 한 세트에 두 slot이나 다른 실험을 같이 돌리기
- smoke 결과(`runs/smoke_k5p`)를 본 결과와 섞기
- b3090에 새 사이트 컨테이너 만들기, `*_before_restore_*` 백업을 사용자 확인 없이 지우기
- 결과 해석이나 추가 실험을 사용자 요청 없이 시작하기
