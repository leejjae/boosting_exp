# GUIDE: 환경 메모리 실험 (WebArena-Lite + ALFWorld, wmean 3 arm, 네 서버)

> **2026-12-06: 중단.** 사용자 결정으로 이 실험을 멈추고 `GUIDE_TM.md`(task 메모리, EMA vs wmean)를 돌린다. 이 문서의 큐를 새로 시작하지 않는다. 멈추는 방법은 `GUIDE_TM.md` §1을 본다.

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 지침이다. 사용자에게는 **한국어로**, 시각은 **KST(UTC+9)**로 보고한다. 아는 것과 다르거나 문서에 없는 상황이면 추측해서 고치지 말고 사용자에게 보고한다.

---

## 0. 무엇을, 왜

`specification_memory.md`의 환경 단위 메모리(환경 장부 → 환경 설명 $f_0$ → 환경 teacher $q_0$)를 R_k 수정안(`--accum action_wmean`)에 더해 돌린다. task 메모리(증거 표, skill, trial별 teacher)는 R_k 때와 같다. 비교 대상은 R_k 결과에 있는 같은 규칙의 arm(task 메모리만)이다.

| 순서 | stage | 벤치마크 | arm (결과 폴더 이름) |
|---|---|---|---|
| 1 | `wa_me0` | WebArena-Lite | `skill_nostate_K5_wmean_b1_me0_seed_envmem` |
| 2 | `alf_me0` | ALFWorld valid_unseen | `proposed_label_wmean_b1_me0_W2_nostate_K5_seed_envmem` |
| 3 | `wa_me0.1` | WebArena-Lite | `skill_nostate_K5_wmean_b1_me0.1_seed_envmem` |
| 4 | `alf_me0.1` | ALFWorld | `proposed_label_wmean_b1_me0.1_W2_nostate_K5_seed_envmem` |
| 5 | `wa_nomask` | WebArena-Lite | `skill_nostate_K5_wmean_b1_nomask_seed_envmem` |
| 6 | `alf_nomask` | ALFWorld | `proposed_label_wmean_b1_W2_nomask_nostate_K5_seed_envmem` |

- 공통 조건: K=5, state retrieval 없음, seed 고정, `action_wmean`, `--env_memory`(지우기 필터 포함).
- **R_k와 다른 점 하나 더 (skill writer 읽기, `experiments/writer_json.py`).** R_k에서는 writer 답이 JSON으로 읽히지 않아 그 trial의 skill이 모두 사라진 경우가 WebArena 4.2%, ALFWorld 0.3% trial에 있었다. 원인은 페이지의 `\xa0`를 Python 식으로 쓴 escape(85건), 4,096 token 한도에서 잘린 답(약 30건), escape하지 않은 따옴표였다. 이번에는 escape를 고쳐 읽고, 잘린 답은 끝까지 쓰인 항목을 살리고, 한도를 8,192 token으로 올렸다(context를 넘으면 4,096으로 다시 부른다). R_k·K5의 writer 출력 5,785개로 확인했다. 원래 읽히던 5,663개는 결과가 같고, 읽히지 않던 122개는 모두 읽힌다. 비교 대상인 R_k arm에는 이 수정이 없으므로 결과를 비교할 때 함께 적는다. trial JSON의 `writer.parse_modes`(`ok`/`escape`/`salvage`/`fail`)로 센다.
- **환경 하나 = stream 하나.** spec 5.4절에 따라 한 환경(WebArena의 site, ALFWorld의 방 = scene)의 task는 번호 순서대로 한 stream에서 돈다. 환경 메모리가 task 순서대로 쌓이므로 **한 환경을 나눠 돌리면 안 된다.** 그래서 R_k 때처럼 task를 slot에 흩어 놓을 수 없다.
- **환경별 서버 고정.** 한 환경의 세 arm은 같은 서버, 같은 vLLM에서 돈다. arm끼리 짝지어 비교하기 위해서다.
- **큐 순서.** 서버마다 큐 하나가 1 → 6을 차례로 돈다. 이 서버에 환경이 없는 stage는 건너뛴다. 서버끼리 기다리지 않는다.

### 0.1 배정 (`assign/em.json`)

| 서버 | GPU / vLLM | 맡는 환경 | arm당 예상 | 전체 예상 |
|---|---|---|---|---|
| `s5090` | RTX 5090 × 2, :8000 | ALFWorld 4개 방: kitchen 77, bedroom 27, bathroom 19, living_room 11 game | ≤ 약 26 h (kitchen이 결정) | ≤ 약 3.2일 |
| `a3090` | RTX 3090 × 4, :8000 + :8002 | WebArena **세트 a**: shopping_admin 35, reddit 19 task | 약 17 h | 약 2.2일 |
| `b3090` | RTX 3090 × 4, :8002 | WebArena **세트 a**: gitlab 30 task | 약 14 h | 약 1.8일 |
| `r4090` | RTX 4090 × 2, :8000 | WebArena **세트 a**: shopping 45 task | 약 14~19 h (R_k 실측 없음) | 약 2~2.5일 |

- 예상 시간은 R_k 때 같은 서버의 task(또는 game)당 소요 시간으로 계산했다. R_k는 서버당 stream 8~12개가 vLLM을 나눠 썼으므로 이번(stream 1~4개)보다 느렸다. 그래서 상한으로 본다. 환경 메모리는 step마다 scoring 호출을 하나 더 한다($q_0$).
- **ALFWorld를 모두 s5090에 둔 이유:** kitchen 한 stream(77 game을 차례로)이 전체에서 가장 길다. kitchen은 가장 빠른 서버에서 돌아야 한다. 나머지 방은 kitchen보다 먼저 끝나므로 같은 서버에 둬도 전체 시간이 늘지 않는다.
- **WebArena는 세트 a 하나만 쓴다.** arm이 차례로 돌기 때문이다. arm마다 세트 a를 기준 이미지로 복원한 뒤 돈다. a3090과 b3090의 세트 b는 쓰지 않는다.
- 배정을 바꾸려면 사용자 승인을 받은 뒤 `assign/em.json`을 한 곳에서 고쳐 commit하고, 네 서버가 pull한다.

### 0.2 반드시 지킬 것

1. **코드를 고치지 않는다.** `check`의 첫 줄(`code = env/code.sha256`)이 ok여야 한다.
2. **LLM 설정은 K5·R_k 때와 같다**: vLLM 0.9.2, fp16, Qwen3-32B-AWQ, max-model-len 16384, TP 2, `--enforce-eager`. 서버의 모든 arm이 같은 vLLM으로 돈다. r4090도 같은 인자를 쓴다(§3).
3. 다른 실험이 같은 세트나 GPU를 쓰고 있으면 시작하지 말고 보고한다.
4. 결과 폴더(`runs/`)와 `*_before_restore_*` 백업은 사용자 확인 없이 지우지 않는다.
5. 큐가 도는 동안 세트 a를 손으로 복원하지 않는다.

---

## 1. 저장소

```bash
cd /workspace/boosting_exp          # r4090에 없으면: git clone https://github.com/leejjae/boosting_exp.git /workspace/boosting_exp
git status --short | grep -v '^??'  # 수정된 tracked 파일이 없어야 한다 (있으면 보고)
git pull --ff-only
git log -1 --format='%h %s'         # 네 서버가 같은 commit이어야 한다: 사용자에게 hash를 알린다
sha256sum -c --quiet env/code.sha256 && echo "code OK"
```

---

## 2. 서버별 준비

### 2.1 s5090 (ALFWorld만)

- `.venv`, `.venv_alf`, `/workspace/alfworld_data`는 R_k 때 그대로 쓴다.
- vLLM이 떠 있으면 건너뛴다. 다시 띄워야 하면 R_k 때와 같은 NCCL 설정이 필요하다(일반 `serve`는 5090에서 죽는다).
  ```bash
  N=$HOME/nccl_cu12/nvidia/nccl/lib/libnccl.so.2
  LD_PRELOAD=$N VLLM_NCCL_SO_PATH=$N NCCL_P2P_DISABLE=1 VLLM_PYTHON=$HOME/vllm_env092/bin/python bash tools/start_vllm_5090.sh
  ```

### 2.2 a3090, b3090 (WebArena만)

- `.venv`, vLLM(`/workspace/vllm_env`), 복원 도구는 R_k 때 그대로 쓴다.
- 이번에는 **세트 a만** 쓴다. a3090은 shopping_admin과 reddit, b3090은 gitlab이다.
- b3090은 host `/data` 여유가 60 GB 미만이면 보고한다(복원할 때마다 이전 컨테이너가 백업으로 남는다).

### 2.3 r4090 (새 서버: WebArena shopping)

이 서버에는 WebArena 배경이 아직 없다. 아래를 차례로 준비한다. 막히면 그 단계에서 멈추고 보고한다.

1. **Docker host에 shopping 이미지.** `webarenaimages/shopping_final_0712`가 host에 있어야 한다(`docker images | grep shopping_final_0712`). 없으면 사용자에게 받을 방법을 묻는다. 예: 다른 서버의 host에서 `docker save webarenaimages/shopping_final_0712 | ssh <r4090 host> docker load`, 또는 WebArena 공식 tar를 `docker load`. 이미지는 약 64 GB이고, 컨테이너 쓰기 계층과 복원 백업까지 고려하면 host 디스크 여유가 **150 GB 이상** 필요하다.
2. **복원 도구.** `leejjae/boosting` 저장소의 `third_party/jitrl/experiments/webarena_sd`를 쓴다.
   ```bash
   [ -d /workspace/boosting ] || git clone https://github.com/leejjae/boosting.git /workspace/boosting
   cd /workspace/boosting/third_party/jitrl/experiments/webarena_sd/host
   cp host_restore_connection.example.json host_restore_connection.json   # ssh_target, ssh_port, identity_file, audit_dir을 이 host에 맞게
   ```
   - 이 실험 컨테이너에서 Docker host로 키 기반 SSH가 되어야 한다(`ssh -p <port> -o BatchMode=yes <target> docker ps`). 접속 정보는 사용자에게 받는다.
   - `host_addr`는 `172.17.0.1`로 둔다(prompt가 다른 서버와 같아야 seed를 공유한다).
3. **실행 환경(.venv).**
   ```bash
   cd /workspace/boosting_exp
   bash tools/em.sh r4090 setup_wa      # 끝에 all offline checks passed / all environment-memory checks passed
   ```
   복원 도구의 python은 기본값이 `/workspace/venvs/webarena/bin/python`이다. 이 서버에 없으면 모든 단계에 `RESTORE_PY=/workspace/boosting_exp/.venv/bin/python`을 붙인다(복원 도구가 쓰는 browsergym, playwright가 들어 있다).
4. **vLLM 0.9.2 (RTX 4090 = sm_89, 기준 run과 같은 CUDA 12.6 빌드).**
   ```bash
   uv venv ~/vllm_env --python 3.11.9 && uv pip install --python ~/vllm_env/bin/python -r env/requirements_vllm.txt
   ~/vllm_env/bin/python -c "import vllm, torch; print(vllm.__version__, torch.__version__)"    # 0.9.2 2.7.0+cu126
   VLLM_PYTHON=~/vllm_env/bin/python bash tools/em.sh r4090 serve                                 # 마지막 줄 LLM servers OK
   ```
   - `start_vllm_5090.sh`를 쓴다(GPU 0,1에 TP-2 서버 하나, :8000). 이름과 달리 5090 전용 설정은 없다.
   - GeForce 카드는 GPU 간 P2P가 막혀 있어 NCCL이 멈출 수 있다. 30분 안에 뜨지 않고 로그가 NCCL 초기화에서 멈춰 있으면 `NCCL_P2P_DISABLE=1`을 붙여 다시 띄운다(계산은 바뀌지 않는다). 썼으면 보고한다.
   - GPU 메모리 부족으로 뜨지 않으면 인자를 바꾸지 말고 보고한다.

---

## 3. vLLM (공통)

떠 있으면 건너뛴다(`curl -sf localhost:8000/v1/models`, 3090은 :8002도). 없으면 §2의 서버별 명령으로 띄운다. a3090과 b3090은 다음과 같다.

```bash
VLLM_PYTHON=/workspace/vllm_env/bin/python bash tools/em.sh <server> serve     # 마지막 줄 LLM servers OK
```

---

## 4. 사전 점검

```bash
bash tools/em.sh <server> check         # 아무것도 바꾸지 않는다. 마지막 줄 CHECK PASSED
```

- 첫 줄에 이 서버가 맡은 환경이 나온다. §0.1 표와 같은지 본다.
- `down set a <site>`는 실패가 아니다. 다음 단계에서 복원한다.

## 5. (WebArena 서버만) 복원과 smoke

```bash
bash tools/em.sh <server> restore       # 세트 a의 맡은 사이트를 기준 이미지로 복원 + check_login. 15~40분
bash tools/em.sh <server> smoke         # 마지막 줄 SMOKE PASSED
```

s5090은 복원 없이 `smoke`만 한다.

- **smoke가 하는 일.** WebArena는 맡은 첫 사이트의 앞 3 task를 1 trial씩, ALFWorld는 living_room의 앞 3 game을 1 trial씩 wmean me0 + 환경 메모리로 돌린다. 결과는 `runs/smoke_em`에 따로 저장되고 본 결과에 섞이지 않는다.
- **smoke는 사이트를 바꿀 수 있다.** 큐가 `wa_me0`을 시작하기 전에 세트를 다시 복원하므로 괜찮다.
- **확인할 것:**
  - `accum=action_wmean`, `mask_eps=0.0`, `k=5`, `seed_llm=True`, `env_memory=True`, `server=`가 이 서버 이름이다.
  - `envmem after task ...` 줄이 3개 있다.
  - task 3에서 `f0` > 0이면 `env_calls` > 0이어야 한다($q_0$가 불렸다는 뜻이다). 앞 두 task에서 겹친 쌍이 없으면 `f0=0`일 수 있고, 그 경우는 실패가 아니다.
  - `success`는 통과 조건이 아니다.

## 6. 본 실행 (큐)

```bash
bash tools/em.sh <server> run           # 백그라운드. 로그 logs/em/queue.log
```

- **WebArena stage:** 세트 a를 복원하고 `check_login`을 돌린 뒤 launcher를 띄운다. launcher는 맡은 사이트마다 stream을 하나씩 띄운다. 각 stream은 그 사이트의 **모든 task를 번호 순서대로** 돈다.
- **ALFWorld stage:** `launch_alf.py --env_memory`가 방마다 stream을 하나씩 띄운다(s5090은 4개).
- **환경 메모리 갱신:** stream은 task의 5 trial이 끝나면 장부를 갱신하고 지우기 필터를 한 번 호출한 뒤 다음 task로 넘어간다. 상태는 `<결과 폴더>/<환경>/envmem/`에 저장된다(`state.json`, task별 `task_<id>.json`).
- **이어서 돌리기:** 큐가 멈췄으면 `run`을 다시 실행한다. 끝난 stage는 건너뛴다. trial이 있는 WebArena stage는 복원하지 않고 이어 간다. 이어 갈 때도 각 task 시작 시점의 $f_0$는 끊기지 않았을 때와 같다.
- **실패 시:** 복원이 실패하거나 stream이 `gave up`하면 큐가 멈춘다(`queue stops`). 원인을 보고한다.

## 7. 모니터링

```bash
bash tools/em.sh <server> status        # stage별 완료 trial / 맡은 trial, 환경별 f0 크기
tail -n 5 logs/em/queue.log
grep -rh "ENVMEM" --include=stream.log experiments/webarena_skill_sd/runs/em/<server> | tail      # WebArena: task별 장부 갱신
grep -h "ENVMEM" experiments/alfworld_skill_sd/runs/em/<server>/streams/*.log | tail             # ALFWorld
```

| 확인 | 명령 | 정상 |
|---|---|---|
| 큐 | `pgrep -af "em.sh <server> queue"` | 1개 |
| WebArena | `pgrep -af "launch_skill[.]py"`, `pgrep -fc "run_skill_web[.]py"` | WA stage 중 launcher 1개, stream = 맡은 사이트 수 |
| ALFWorld | `pgrep -af "launch_alf[.]py"`, `pgrep -fc "run_skill[.]py"` | ALF stage 중 launcher 1개, stream 4개(방이 끝나면 줄어든다) |
| 재시작/포기 | `grep -h "restart\|gave up\|killing" logs/em/*.log \| tail` | 가끔의 restart는 정상. `gave up`은 비정상 |
| 필터 | `ENVMEM ... pending=` | 대부분 0. 계속 0이 아니면 필터 출력이 읽히지 않는 것이므로 보고한다 |
| vLLM | `curl -sf localhost:8000/v1/models` (3090은 :8002도) | 응답 |

- **문제가 생기면:** vLLM이 죽었으면 §2·§3대로 다시 띄운다. 사이트 컨테이너가 멈췄으면 복원하지 말고 보고한다. traceback, 디스크 부족, HTTP 400 증가는 실행을 그대로 두고 즉시 보고한다. 코드는 고치지 않는다.
- **알려진 현상:** reddit은 글쓰기 횟수 제한("You cannot post more. Wait a while before trying again.")이 있다. 이번에는 reddit의 19 task가 한 세트에서 연속으로 돌므로 R_k 때와 마찬가지로 뒤쪽 trial이 막힐 수 있다. 실패로 보고하지 말고 결과 분석에서 따로 센다.
- **보고 형식:** 한국어, KST. stage별 진행, 예상 종료, 이상 여부, 환경별 `f0` 크기. 성능 수치는 사용자가 물을 때만 보고한다.

## 8. 완료와 결과 전송

- **완료 조건:** `status` 마지막 줄이 `COMPLETE <server>`이고, `queue.log` 끝에 `QUEUE DONE <server>`가 있다.

```bash
bash tools/em.sh <server> pack          # results/em_wa__<server>.tar.gz 또는 em_alf__<server>.tar.gz, em__<server>.ENV.txt를 commit
git pull --rebase && git push
```

- push 권한이 없거나 100 MB 넘는 파일이 있으면 push하지 말고 보고한다.
- 사용자에게 알릴 것: 완료 시각(KST), trial 수, commit hash, ENV의 vLLM 버전과 dtype, 이상(재시작, vLLM 재기동, NCCL 설정).

## 9. 결과 모으기 (한 서버에서, 네 서버가 모두 push한 뒤)

```bash
git pull
.venv/bin/python tools/em_merge.py      # arm별 · 환경별 trial 성공률, 같은 규칙의 R_k arm(task 메모리만)과 비교
```

일부만 도착했을 때는 `--allow_missing`을 붙인다.

- R_k의 WebArena arm은 한 사이트의 task를 여러 세트에 나눠 돌렸다. 이번에는 한 세트에서 사이트의 모든 task가 이어서 돈다. 앞선 task의 DB 변경이 뒤 task에 남는 범위가 다르다(spec 10절 한계 4). 비교할 때 함께 적는다.

## 10. 하지 말 것

- 코드, requirements, vLLM 인자, 배정 파일을 서버에서 따로 바꾸기
- 한 환경의 task를 여러 stream이나 서버에 나눠 돌리기
- 도는 중인 세트를 손으로 복원하기
- smoke 결과(`runs/smoke_em`)를 본 결과와 섞기
- 결과 해석이나 추가 실험을 사용자 요청 없이 시작하기

---

## 부록: 구현 위치

| 내용 | 파일 |
|---|---|
| 환경 장부, 자격·검증, 항목 쓰기, 지우기 필터(prompt는 spec 5.2절 그대로), 상태 저장 | `experiments/env_memory.py` |
| WebArena $q_0$ (j = 0, 누적과 항 끄기에 포함, step 로그 `env_n`/`env_hit`/`env_match`) | `experiments/webarena_skill_sd/agent_web.py` |
| WebArena task 경계의 장부 갱신, `--env_memory`, `--env_no_filter` | `experiments/webarena_skill_sd/run_skill_web.py` |
| ALFWorld $q_0$, 방 단위 stream | `experiments/alfworld_skill_sd/agent_skill.py`, `run_skill.py`, `launch_alf.py --env_memory` |
| skill writer 답 읽기 (escape 수정, 잘린 답 복구, 8,192 token) | `experiments/writer_json.py` |
| 검사 (부록 A의 세 성질, 필터 파싱, 재시작, agent 연결, writer 읽기) | `experiments/test_env_memory.py` |
| spec 7절 사전 확인 재현 (필터 없이 규칙만) | `tools/em_offline.py` |
| 큐, 진행, 취합 | `tools/em.sh`, `tools/em_status.py`, `tools/em_merge.py` |

구현에서 정한 세부 사항은 다음과 같다. spec에 명시되지 않은 부분이다.

- **장부에 넣지 않는 기록.** WebArena의 시작 페이지 기록(`(start page)`)과 종료 action(`send_msg_to_user`, `report_infeasible`)은 넣지 않는다. 앞의 것은 action이 없고, 뒤의 것은 환경의 반응이 아니다.
- **필터 출력을 읽지 못했을 때.** 새 항목은 $f_0$에 넣지 않고 판정 없이 둔다. 다음 task가 끝날 때 다시 묻는다.
- **필터 입력이 길 때.** 새 항목이 약 40,000자를 넘으면 여러 번에 나눠 묻는다. 각 호출에 이미 남긴 항목 전체를 함께 보여 준다.
- **spec 7절 재현.** `tools/em_offline.py`로 K5 proposed WebArena 결과(129 task)를 다시 계산하면 spec 7절의 WebArena 수치와 같다. 둘 이상의 task가 실행한 쌍 227, 자격 97, 만들어진 항목 104, 지워진 항목 7, 다시 만났을 때 같은 반응 91/95다. ALFWorld는 R_k의 134 game 전체로 계산했다(spec은 84 game). kitchen의 $f_0$는 stream 끝에서 필터 전 127항목, 약 4,300 token이다.
