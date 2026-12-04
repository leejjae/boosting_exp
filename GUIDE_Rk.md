# GUIDE: R_k 수정안 실험 (WebArena-Lite 3 arm + ALFWorld 4 arm, 세 서버)

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 지침이다. 사용자에게는 **한국어로**, 시각은 **KST(UTC+9)**로 보고한다. 아는 것과 다르거나 문서에 없는 상황이면 추측해서 고치지 말고 사용자에게 보고한다.

---

## 0. 무엇을, 왜

`specification_Rk_revision.md`의 누적 규칙(action별 크기 가중 평균, `--accum action_wmean`)을 기존 규칙(action별 EMA, `action_ema`)과 비교한다. 모든 arm의 공통 조건은 K=5, state retrieval 없음, seed 고정이다.

| 순서 | stage | 벤치마크 | arm (결과 폴더 이름) |
|---|---|---|---|
| (완료) | – | WebArena-Lite | `skill_nostate_K5_seed`: 기존 R_k, K5 proposed (`GUIDE_K5_proposed.md`) |
| 1 | `wa_me0` | WebArena-Lite | `skill_nostate_K5_wmean_b1_me0_seed` |
| 2 | `wa_me0.1` | WebArena-Lite | `skill_nostate_K5_wmean_b1_me0.1_seed` |
| 3 | `alf_ema` | ALFWorld valid_unseen | `proposed_label_action_ema_b1_l0.5_e0.1_W2_nostate_K5_seed` |
| 4 | `alf_wmean_me0` | ALFWorld valid_unseen | `proposed_label_wmean_b1_me0_W2_nostate_K5_seed` |
| 5 | `alf_wmean_me0.1` | ALFWorld valid_unseen | `proposed_label_wmean_b1_me0.1_W2_nostate_K5_seed` |
| 6 | `wa_nomask` | WebArena-Lite | `skill_nostate_K5_wmean_b1_nomask_seed` |
| 7 | `alf_wmean_nomask` | ALFWorld valid_unseen | `proposed_label_wmean_b1_W2_nomask_nostate_K5_seed` |

- `me0`, `me0.1`은 3.5절 switch-off 문턱(`--mask_eps`)이다. 0이면 hyperparameter가 하나도 없다. `nomask`는 수정 R_k에서 teacher를 끄는 단계(3.5절) 자체를 없앤 것이다(`--no_mask`). 사용자 요청에 따라 맨 마지막 두 stage로 돈다.
- **WebArena:** K5 proposed와 같은 배정(`assign/k5_proposed.json`, 7 slot)을 그대로 쓴다. 그래서 arm 1과 짝지어 비교할 수 있다. arm마다 이 서버의 세트를 복원한 뒤 돌린다.
- **ALFWorld:** 134 game을 서버에 나눴다(`assign/alf_rk.json`). 한 서버는 맡은 game을 **네 arm 모두** 돌린다(같은 하드웨어, 같은 vLLM에서 짝지어 비교하기 위해). game 하나의 5 trial은 한 stream에서 연속으로 돈다. stage 3~5는 stream마다 arm 3 → 4 → 5 순서로 돈다.
- **큐 하나가 1 → 2 → (3, 4, 5) → 6 → 7을 차례로 돌린다.** 서버끼리 기다리지 않는다.

### 0.1 배정과 예상 시간

| 서버 | WebArena (slot) | ALFWorld | 예상 (WA 3 arm + ALF 4 arm) |
|---|---|---|---|
| s5090 | s5090-a/b/c | 50 game, 12 stream | 12.3 h + 11.1 h ≈ 23.4 h |
| a3090 | a3090-a/b | 41 game, 12 stream | 12.3 h + 11.1 h ≈ 23.4 h |
| b3090 | b3090-a/b (gitlab) | 43 game, 12 stream | 10.2 h + 13.1 h ≈ 23.3 h |

ALFWorld 시간은 이전 K=3 nostate 실행의 game별 시간(`experiments/alfworld_skill_sd/IMPORT_NOTES.md`)에 K=5 보정 1.3배를 곱해 추정했다(`tools/make_alf_assignment.py`). 배정을 바꾸려면 사용자 승인을 받은 뒤 한 곳에서 다시 만들어 commit하고, 세 서버가 pull한다.

### 0.2 반드시 지킬 것

1. **코드를 고치지 않는다.** `check`의 첫 줄(`code = env/code.sha256`)이 ok여야 한다.
2. **LLM 설정은 K5 때와 같다**(vLLM 0.9.2, fp16, Qwen3-32B-AWQ, 16384, TP 2). s5090이 K5에서 fallback(0.25.1 bf16)을 썼다면 같은 것을 쓰고 보고한다. 이 서버의 다섯 arm은 같은 vLLM으로 돈다.
3. **K5 proposed가 아직 돌고 있으면 시작하지 않는다.** K5를 먼저 끝내고 `GUIDE_K5_proposed.md` §9(결과 링크를 실제 폴더로 바꾼 뒤 `pack` → `git pull --rebase && git push`)를 마친다.
4. 다른 실험이 같은 세트나 GPU를 쓰고 있으면 시작하지 말고 보고한다.
5. 결과 폴더(`runs/`)와 `*_before_restore_*` 백업은 사용자 확인 없이 지우지 않는다.

---

## 1. 저장소

```bash
cd /workspace/boosting_exp
git status --short | grep -v '^??'      # 수정된 tracked 파일이 없어야 한다 (있으면 보고)
git pull --ff-only
git log -1 --format='%h %s'             # 세 서버가 같은 commit이어야 한다: 사용자에게 hash를 알린다
sha256sum -c --quiet env/code.sha256 && echo "code OK"
```

- 이번 commit에서 `launch_skill.py`가 `--out`을 절대 경로로 바꾼다. 그래서 K5 때의 결과 경로 문제(중첩 폴더와 심볼릭 링크 우회)가 더는 생기지 않는다.
- K5 결과의 중첩 폴더(`experiments/webarena_skill_sd/experiments/`)가 남아 있어도 이번 실험과는 상관없다.

## 2. ALFWorld 환경

```bash
bash tools/rk.sh <server> setup_alf     # .venv_alf (uv, Python 3.11.9, env/requirements_alfworld.txt)
```

- 마지막에 `alfworld 0.4.2 textworld 1.7.0 openai 2.48.0`, `all rule checks passed`, `wmean checks passed`가 나와야 한다.
- 설치가 실패하면(빌드 오류 등) 보고한다. 같은 버전(alfworld 0.4.2, textworld 1.7.0)이 있는 기존 환경을 쓰려면 사용자 승인 후 `ALF_PY=<그 python>`을 모든 단계에 붙인다.
- 데이터는 `ALFWORLD_DATA=/workspace/alfworld_data`(기본값)이다. 다른 곳에 있으면 모든 단계에 `ALFWORLD_DATA=...`를 붙인다.

## 3. vLLM

K5 때 띄운 vLLM이 그대로 떠 있으면 건너뛴다(`curl -sf localhost:8000/v1/models`, 3090은 :8002도). 없으면 다음을 실행한다.

```bash
VLLM_PYTHON=<K5 때와 같은 python> bash tools/rk.sh <server> serve     # 마지막 줄 LLM servers OK
```

## 4. 사전 점검

```bash
bash tools/rk.sh <server> check         # 아무것도 바꾸지 않는다. 마지막 줄 CHECK PASSED
```

- `down ...` 사이트는 실패가 아니다. 큐가 복원한다.
- 디스크: b3090은 host `/data` 여유가 60 GB 미만이면 보고한다. 컨테이너 디스크 `/`도 30 GB 미만이면 보고한다.

## 5. smoke test

```bash
bash tools/rk.sh <server> smoke         # 20~40분. 마지막 줄 SMOKE PASSED
```

- **WebArena:** gitlab task 39(읽기 전용)를 세트 a에서 wmean me0로 2 trial 돌린다. 사이트를 바꾸지 않는다.
- **ALFWorld:** game 21을 action_ema와 wmean me0로 각각 2 trial 돌린다.
- 확인할 것: `accum=action_wmean mask_eps=0.0`, ALFWorld `k=5`, `max_candidates`가 4~5, `seed_llm=True`, trial 2의 `teacher_calls` > 0, `server=`가 이 서버 이름.
- 결과는 `runs/smoke_rk`에 따로 저장되고 본 결과에 섞이지 않는다. `success`는 통과 조건이 아니다.

## 6. 본 실행 (큐)

```bash
bash tools/rk.sh <server> run           # 백그라운드. 로그 logs/rk/queue.log
```

큐가 하는 일은 다음과 같다.
1. **`wa_me0`:** 이 서버 세트를 모두 복원하고 `check_login`을 돌린 뒤, slot마다 launcher를 띄운다(K5와 같은 task, 같은 세트). 모두 끝날 때까지 기다린다.
2. **`wa_me0.1`:** 다시 복원하고 같은 방식으로 돌린다.
3. **ALFWorld stage 3~5:** `launch_alf.py`가 stream 12개를 띄운다. stream마다 맡은 game을 `alf_ema` → `alf_wmean_me0` → `alf_wmean_me0.1` 순서로 돈다.
4. **`wa_nomask`:** 다시 복원하고 WebArena를 teacher 끄기 없이 돌린다.
5. **`alf_wmean_nomask`:** ALFWorld를 teacher 끄기 없이 돌린다(stream 12개).

- **이어서 돌리기:** 큐가 멈췄으면 `run`을 다시 실행한다. 끝난 stage는 건너뛴다. trial이 있는 WebArena stage는 복원하지 않고 이어 간다. 끝난 trial도 건너뛴다.
- **실패 시:** 복원이 실패하거나 launcher가 `gave up`하면 큐가 멈춘다(`queue stops`). 원인을 보고한다.

## 7. 모니터링

```bash
bash tools/rk.sh <server> status        # stage별 완료 trial / 맡은 trial
tail -n 5 logs/rk/queue.log
```

| 확인 | 명령 | 정상 |
|---|---|---|
| 큐 | `pgrep -af "rk.sh <server> queue"` | 1개 |
| WebArena launcher | `pgrep -af "launch_skill[.]py"` | WA stage 중 slot 수만큼 |
| ALFWorld | `pgrep -af "launch_alf[.]py"`, `pgrep -fc "run_skill[.]py"` | ALF stage 중 1개, stream 12개 |
| 재시작/포기 | `grep -h "restart\|gave up\|killing" logs/rk/*.log \| tail` | 가끔의 restart는 정상. `gave up`은 비정상 |
| vLLM | `curl -sf localhost:8000/v1/models` (3090은 :8002도) | 응답 |

- **문제가 생기면:** vLLM이 죽었으면 `serve`를 다시 실행한다. 사이트 컨테이너가 멈췄으면 복원하지 말고 보고한다. traceback, 디스크 부족, HTTP 400 증가는 실행을 그대로 두고 즉시 보고한다. 코드는 고치지 않는다.
- **보고 형식:** 한국어, KST. stage별 진행, 예상 종료, 이상 여부. 성능 수치는 사용자가 물을 때만 보고한다.

## 8. 완료와 결과 전송

- **완료 조건:** `status` 마지막 줄이 `COMPLETE <server>`이고, `queue.log` 끝에 `QUEUE DONE <server>`가 있다.

```bash
bash tools/rk.sh <server> pack          # results/rk_wa__<server>.tar.gz, rk_alf__<server>.tar.gz, rk__<server>.ENV.txt 를 commit
git pull --rebase && git push
```

- push 권한이 없거나 100 MB 넘는 파일이 있으면 push하지 말고 보고한다.
- 사용자에게 알릴 것: 완료 시각(KST), trial 수, commit hash, ENV의 vLLM 버전과 dtype, 이상(재시작, vLLM 재기동).

## 9. 결과 모으기 (한 서버에서, 세 서버가 모두 push한 뒤)

```bash
git pull
.venv/bin/python tools/k5p_merge.py      # arm 1 (WebArena K5 proposed), 아직 안 했으면
.venv/bin/python tools/rk_merge.py       # 수정안 arm 전부: 배정, 서버, arm 인자 검사 + 표
```

일부만 도착했을 때는 `--allow_missing`을 붙인다.

## 10. 하지 말 것

- 코드, requirements, vLLM 인자, 배정 파일을 서버에서 따로 바꾸기
- K5가 도는 중에 이 큐를 시작하기, 도는 중인 세트를 손으로 복원하기
- smoke 결과(`runs/smoke_rk`)를 본 결과와 섞기
- 결과 해석이나 추가 실험을 사용자 요청 없이 시작하기
