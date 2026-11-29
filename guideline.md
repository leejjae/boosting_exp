# guideline: WebArena-Lite boosting-only / 언급 규칙-only 실험

이 문서만 보고 새 서버에서 두 실험(arm)을 처음부터 끝까지 진행하기 위한 지침이다. 읽는 사람은 이 서버의 Claude Code이고, 사용자에게는 **한국어로**, 시각은 **KST(UTC+9)**로 보고한다.

---

## 0. 목적과 원칙

### 0.1 돌릴 것

WebArena-Lite 129 task × 5 trial(= 645 trial)을 두 arm으로 돌린다. 두 arm은 서로 다른 사이트 세트에서 **동시에** 돈다.

| arm (결과 디렉터리 이름) | 무엇 | 세트 | run_skill_web.py 인자 |
|---|---|---|---|
| `skill_nostate_K5_boost_seed` | **boosting만** (언급 규칙 없음) | b | `--no_state_retrieval --k 5 --mode boost --seed_llm` |
| `skill_nostate_K5_maskoff_seed_gatemention` | **언급 규칙만** (가중치 1 고정, 항 끄기 없음) | a | `--no_state_retrieval --k 5 --mode proposed --mask off --seed_llm --gate mention` |

이 둘은 원래 서버에서 돌고 있는 `boost + 언급 규칙`, `self-teacher 전체` arm과 2×2 비교를 이룬다. 결과는 원래 서버로 다시 가져가 함께 집계한다. 여기서는 **돌리고, 지키고, 결과를 보내는 것**까지만 한다. 결과 해석은 하지 않아도 된다.

### 0.2 반드시 지킬 것 (비교의 공정성)

1. **코드를 고치지 않는다.** `experiments/`, `WebArena/`, `data/`의 파일은 원래 서버에서 쓰는 코드와 byte 단위로 같다(`env/code.sha256`). 오류가 나도 코드를 고치지 말고 사용자에게 보고한다. 알려진 결함(최종 답 step이 반박 사건으로 기록됨)도 일부러 그대로 둔 것이다.
2. **LLM 설정을 바꾸지 않는다.** 모델(`Qwen/Qwen3-32B-AWQ`, revision `0499c3a…`), vLLM 0.9.2, 서버 인자(§4)는 원래 서버와 같아야 한다. 양자화·max-model-len·포트 배정을 바꾸지 않는다.
3. **사이트 주소는 `172.17.0.1`로 둔다.** seed 공유를 위해 prompt에 사이트 URL이 그대로 들어가므로, 원래 서버와 같은 문자열이어야 한다(§5.1).
4. **arm이 도는 동안 그 세트를 복원(restore)하지 않는다.** 한 arm 안에서는 사이트 상태가 trial 사이에 이어지는 것이 프로토콜이다. 세트 하나 = arm 하나.
5. 하나의 세트에 두 arm을 동시에 돌리지 않는다.

---

## 1. 저장소 구성

```
guideline.md                 이 문서
experiments/webarena_skill_sd/   skill-SD 코드 (agent_web.py, boosting.py, run_skill_web.py, launch_skill.py, ...)
experiments/webarena_baselines/  공용 코드 (common.py, env.py, evaluate.py, launch.py, check_login.py, host/restore_site.py)
WebArena/                    BrowserGym task 등록(webarena_lite_tasks.py), 공식 evaluator(autoeval/), task config
data/webarena_lite_129.json  task 목록, seed, trial 수
env/requirements_webarena.txt  실행 환경(Python 3.11.9) 고정 버전
env/requirements_vllm.txt      vLLM 환경(Python 3.11.9, vllm 0.9.2, torch 2.7.0) 고정 버전
env/nltk_data/               평가에 쓰는 nltk punkt_tab
env/code.sha256              코드 무결성 확인용
tools/start_vllm.sh          vLLM 서버 2대 기동
tools/check_llm.py           vLLM 확인
tools/progress.py            진행 상황 / ETA(KST)
tools/pack_results.sh        결과 묶기 + commit
```

아래 명령은 모두 저장소 루트(`/workspace/boosting_exp`)에서 실행한다고 가정한다.

---

## 2. 사전 확인

| 항목 | 필요 | 확인 명령 |
|---|---|---|
| GPU | RTX 3090 24GB × 4 | `nvidia-smi` |
| 드라이버 | CUDA 12.6 런타임을 돌릴 수 있는 드라이버 (CUDA 13.0 드라이버면 됨) | `nvidia-smi` 첫 줄 |
| 디스크 | **여유 300 GB 이상 권장** (아래 표) | `df -h /` 와 `docker info \| grep "Docker Root Dir"`의 파티션 |
| RAM | 두 세트 동시 기동에 60~80 GB | `free -g` |
| Docker | 이 셸에서 `docker ps`가 되어야 함 (§5.2) | `docker ps` |
| 네트워크 | Docker Hub, Hugging Face, PyPI 접근 | |
| 도구 | `uv`, `git`, `curl`, `python3` | `uv --version` (없으면 `curl -LsSf https://astral.sh/uv/install.sh \| sh`) |

디스크 내역:

| 무엇 | 크기 |
|---|---|
| WebArena Docker 이미지 4개 | 압축 약 142 GB, 풀린 뒤 200 GB 이상 |
| 컨테이너 8개(2세트)의 쓰기 계층 | 수십 GB까지 늘 수 있음 |
| Qwen3-32B-AWQ (HF cache) | 19 GB |
| vLLM 환경 | 8 GB |
| 실행 환경 + Chromium | 1.3 GB |
| 설치 중 pip/uv cache | 수 GB~10 GB |
| 결과 | 0.2 GB 미만 |

하나라도 모자라면 진행하지 말고 사용자에게 보고한다.

---

## 3. Python 환경

```bash
cd /workspace/boosting_exp
sha256sum -c --quiet env/code.sha256 && echo "code OK"          # 출력이 code OK 뿐이어야 함

# 실행 환경 (.venv)
uv venv .venv --python 3.11.9
uv pip install --python .venv/bin/python -r env/requirements_webarena.txt
.venv/bin/python -m playwright install --with-deps chromium     # playwright 1.44.0 → chromium-1117
#   (--with-deps는 apt 권한이 필요. 실패하면 `.venv/bin/python -m playwright install chromium` 후
#    `.venv/bin/python -m playwright install-deps chromium`을 root로 실행하거나 사용자에게 요청)
mkdir -p ~/nltk_data && cp -r env/nltk_data/* ~/nltk_data/

# vLLM 환경 (~/vllm_env)
uv venv ~/vllm_env --python 3.11.9
uv pip install --python ~/vllm_env/bin/python -r env/requirements_vllm.txt

# 오프라인 테스트 (사이트, LLM 불필요)
.venv/bin/python experiments/webarena_skill_sd/test_boosting.py   # boosting checks passed
.venv/bin/python experiments/webarena_skill_sd/test_offline.py    # all offline checks passed / boilerplate checks passed
```

설치가 특정 버전 때문에 실패하면 버전을 임의로 바꾸지 말고, 실패한 패키지와 오류를 사용자에게 보고한다.

---

## 4. vLLM 서버

원래 서버와 같은 구성이다. GPU 0,1에 :8000, GPU 2,3에 :8002 (각각 tensor-parallel 2). 사이트별로 나눠 쓴다: shopping·reddit → :8000, shopping_admin·gitlab → :8002 (`launch_skill.py`가 자동으로 배정).

```bash
VLLM_PYTHON=~/vllm_env/bin/python bash tools/start_vllm.sh   # 처음에는 모델 다운로드(19 GB)로 오래 걸림
.venv/bin/python tools/check_llm.py                          # 마지막 줄: LLM servers OK
```

`tools/start_vllm.sh`의 인자(바꾸지 말 것):

```
--model Qwen/Qwen3-32B-AWQ --revision 0499c3ac83fdef8810b907a23894ba91e95eddd8 --served-model-name qwen3-32b
--max-model-len 16384 --max-logprobs 20 --enable-prefix-caching --tensor-parallel-size 2
--gpu-memory-utilization 0.88 --max-num-seqs 16 --enforce-eager
환경변수: VLLM_USE_FLASHINFER_SAMPLER=0, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

GPU 메모리 부족으로 뜨지 않으면 다른 프로세스가 GPU를 쓰고 있는지 확인한다(`nvidia-smi`). 인자를 바꿔서 해결하지 않는다.

---

## 5. WebArena 사이트

### 5.1 주소

사이트는 Docker 컨테이너로 띄우고 브라우저는 `http://172.17.0.1:<port>`로 접속한다. `172.17.0.1`은 Docker 기본 bridge(`docker0`)의 host 쪽 주소라, host에서도 컨테이너 안에서도 같은 주소로 닿는다.

```bash
ip -4 addr show docker0 | grep 172.17.0.1    # 이 주소가 있어야 함
```

다르면(예: docker0이 다른 대역) 진행하지 말고 사용자에게 보고한다. `WA_SITE_HOST`를 다른 값으로 바꾸면 prompt가 원래 서버와 달라진다.

| 세트 | shopping | shopping_admin | gitlab | reddit |
|---|---|---|---|---|
| a | 7770 | 7780 | 8023 | 9999 |
| b | 17770 | 17780 | 18023 | 19999 |

컨테이너 이름은 `wa_<세트>_<사이트>`다.

### 5.2 Claude Code가 어디서 도는가

- **`docker ps`가 되는 경우(권장):** 아래 명령을 그대로 실행한다.
- **안 되는 경우(개발 컨테이너 안 등):** §5.3의 `restore_site.py` 명령은 사용자가 host 셸에서 실행해야 한다. 명령과 함께 "저장소의 `experiments/webarena_baselines/host/`를 host로 복사해 실행하고, 생긴 `restore_report_set_<a|b>.json`을 이 저장소의 같은 디렉터리로 복사해 달라"고 사용자에게 요청한다. 이 경우에도 컨테이너 안에서 `curl -sI http://172.17.0.1:7770`이 되는지 먼저 확인한다.

### 5.3 이미지와 복원

```bash
docker pull webarenaimages/shopping_final_0712
docker pull webarenaimages/shopping_admin_final_0719
docker pull webarenaimages/gitlab-populated-final
docker pull webarenaimages/postmill-populated-exposed-withimg

cd experiments/webarena_baselines/host
python3 restore_site.py --set a --site_host 172.17.0.1      # 약 15~30분 (gitlab 부팅이 가장 김)
python3 restore_site.py --set b --site_host 172.17.0.1
cd -
```

- `restore_site.py`는 컨테이너를 새로 만들고, base URL을 바꾸고, HTTP 200과 주요 테이블의 행 수를 확인한다. 기준 행 수는 원래 서버의 값(`host/row_baseline.json`)이다. **`--record_baseline`은 쓰지 않는다.**
- 마지막 줄이 `report: ... ok=True`여야 한다. `ok=False`면:
  - gitlab의 `merge_requests`가 134336 / 134338처럼 2 이내로 다르면 허용 범위다(다음 단계의 check_login이 받아들인다).
  - 사이트 하나만 실패했으면 그 사이트만 다시 한다: `python3 restore_site.py --set a --site_host 172.17.0.1 --sites reddit --merge`
  - 두 번 해도 안 되면 사용자에게 보고한다.
- 기존 컨테이너가 있으면 `<이름>_before_restore_<시각>`으로 남는다. 디스크가 빠듯하면 확인 후 지운다: `docker ps -a --filter name=_before_restore_`.

### 5.4 로그인 확인

```bash
PY=.venv/bin/python
$PY experiments/webarena_baselines/check_login.py --set a --host_report experiments/webarena_baselines/host/restore_report_set_a.json
$PY experiments/webarena_baselines/check_login.py --set b --host_report experiments/webarena_baselines/host/restore_report_set_b.json
```

네 사이트 모두 `http=200 login=True host_ok=True -> OK`이고 `restore_checks/set_<a|b>.json ok=True`가 기록되어야 한다.

---

## 6. smoke test

본 실행 전에 두 arm을 각각 1 task(gitlab 39, 읽기 전용 navigation task) × 2 trial로 돌려 본다. 사이트 상태를 바꾸지 않는 task라 smoke 뒤에 다시 복원할 필요는 없다.

```bash
mkdir -p logs
PY=.venv/bin/python
SMOKE=experiments/webarena_skill_sd/runs/smoke
$PY experiments/webarena_skill_sd/run_skill_web.py --site gitlab --site_set a --task_ids 39 --trials 2 \
    --skip_restore_check --out $SMOKE --no_state_retrieval --k 5 --mode boost --seed_llm \
    > logs/smoke_boost.log 2>&1
$PY experiments/webarena_skill_sd/run_skill_web.py --site gitlab --site_set a --task_ids 39 --trials 2 \
    --skip_restore_check --out $SMOKE --no_state_retrieval --k 5 --mode proposed --mask off --seed_llm --gate mention \
    > logs/smoke_gate.log 2>&1
```

(`ACTOR_URL`을 따로 주지 않으면 :8000을 쓴다. 각 10~20분.)

확인:

```bash
$PY - <<'EOF'
import json, glob
for arm in ('skill_nostate_K5_boost_seed', 'skill_nostate_K5_maskoff_seed_gatemention'):
    for f in sorted(glob.glob(f'experiments/webarena_skill_sd/runs/smoke/{arm}/gitlab/results/*.json')):
        j = json.load(open(f)); c = j['counters']
        print(arm, j['trial'], j['status'], j['end_reason'], 'steps', j['n_steps'], 'success', j['success'],
              'teacher_calls', c.get('n_teacher_calls'), 'gated', c.get('n_teacher_gated'),
              'boost_info', bool(j.get('boost_info')), 'skills', len(j.get('skills') or []))
EOF
```

기대:
- arm마다 trial 1, 2의 파일이 있고 `status`가 오류가 아니다.
- trial 1이 끝나면 skill이 만들어지고(`skills` > 0일 가능성이 높음), trial 2에서는 teacher가 쓰인다: boost arm은 `teacher_calls` > 0, 언급 규칙 arm은 `teacher_calls + gated` > 0.
- boost arm의 trial 기록에는 `boost_info`가 있다.

이상하면 로그(`logs/smoke_*.log`)의 마지막 오류와 함께 사용자에게 보고한다. 성공 여부(`success`)는 smoke의 통과 조건이 아니다.

---

## 7. 본 실행

```bash
mkdir -p logs
PY=.venv/bin/python
nohup $PY experiments/webarena_skill_sd/launch_skill.py --site_set b -- \
    --no_state_retrieval --k 5 --mode boost --seed_llm \
    > logs/launch_boost.log 2>&1 &
nohup $PY experiments/webarena_skill_sd/launch_skill.py --site_set a -- \
    --no_state_retrieval --k 5 --mode proposed --mask off --seed_llm --gate mention \
    > logs/launch_gate.log 2>&1 &
sleep 60; tail -3 logs/launch_boost.log logs/launch_gate.log
```

- `launch_skill.py`는 세트를 점유하고(`restore_checks/set_<x>.json`의 `claimed_by`), 사이트 4개 stream을 병렬로 띄운다. stream이 죽으면 60초 뒤 자동 재시작한다(최대 20회). 재시작하면 마지막으로 저장된 trial 다음부터 이어 간다.
- 결과: `experiments/webarena_skill_sd/runs/main/<arm>/<site>/results/task_<id>_trial_<k>.json`, stream 로그: 같은 디렉터리의 `stream.log`.
- 예상 시간: arm마다 약 17~20시간(가장 느린 사이트 shopping/gitlab 기준). 두 arm이 같은 vLLM 서버 2대를 나눠 쓴다(원래 서버와 같은 조건).

---

## 8. 모니터링

```bash
.venv/bin/python tools/progress.py                # 사이트별 진행, 성공 수, ETA(KST)
nohup .venv/bin/python tools/progress.py --watch 1800 > logs/progress.log 2>&1 &
```

점검할 것(2~3시간마다 또는 사용자가 물을 때):

| 확인 | 명령 | 정상 |
|---|---|---|
| launcher 살아 있음 | `pgrep -af "launch_skill[.]py"` | 2개 |
| vLLM | `curl -sf localhost:8000/v1/models; curl -sf localhost:8002/v1/models` | 둘 다 응답 |
| stream 재시작/포기 | `grep -h "restart\|gave up" logs/launch_*.log \| tail` | 가끔의 restart는 정상. `gave up`은 비정상 |
| 진행 | `tools/progress.py` | 사이트마다 trial 수가 늘어남 |

알려진 정상 현상:
- shopping_admin의 일부 task(2, 13, 26 등)는 2~3 step 만에 `env_terminated`로 끝난다. task 자체의 특성이다.
- 일부 state_change task는 trial 시작 전에 이미 충족되어 있다(`pre_satisfied`). 프로토콜상 정상이다.

문제가 생겼을 때:

| 상황 | 할 일 |
|---|---|
| vLLM 서버가 죽음 | `VLLM_PYTHON=~/vllm_env/bin/python bash tools/start_vllm.sh`로 다시 띄운다. stream은 LLM 호출을 재시도하고, 실패하면 launcher가 재시작한다 |
| launcher 로그에 `gave up` | 원인(해당 `stream.log` 끝)을 확인하고 같은 §7 명령으로 그 arm의 launcher를 다시 띄운다(이어 간다). 같은 원인으로 반복되면 사용자에게 보고 |
| launcher 프로세스가 사라짐 | 같은 §7 명령으로 다시 띄운다 |
| 사이트 컨테이너가 멈춤 | `docker start wa_<세트>_<사이트>`만 한다. **복원하지 않는다.** 사용자에게 보고 |
| 디스크 부족 | 실행은 그대로 두고 즉시 사용자에게 보고 |
| 코드 오류(traceback) | 코드를 고치지 말고 사용자에게 보고 |

보고 형식(한국어, KST): arm별 `완료 trial / 645`, 사이트별 진행, 예상 종료 시각, 이상 여부. 성능 수치는 사용자가 물을 때만.

---

## 9. 완료와 결과 전송

완료 조건: 두 arm 모두 `645/645`, launcher 로그 끝에 `... done`.

```bash
.venv/bin/python tools/progress.py
bash tools/pack_results.sh     # results/<arm>.tar.gz, results/ENV.txt, 복원 기록을 commit
git push
```

push 권한 문제가 있으면 사용자에게 보고한다. results 파일 하나가 100 MB를 넘으면(예상치는 10~20 MB) push하지 말고 사용자에게 보고한다.

push한 뒤 사용자에게 알린다: 두 arm의 완료 시각(KST), trial 수, 결과 commit hash, 실행 중 있었던 이상(재시작 횟수, vLLM 재기동 등).

---

## 10. 하지 말 것

- 코드, requirements, vLLM 인자, 모델, 사이트 주소를 바꾸기
- 도는 중인 세트를 복원하기, 한 세트에 두 arm 돌리기
- `restore_site.py --record_baseline` 쓰기
- smoke 결과(`runs/smoke`)를 본 결과와 섞기
- 결과 해석이나 추가 실험을 사용자 요청 없이 시작하기
