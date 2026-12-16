# GUIDE: self-teacher baseline (st_all) — WebArena-Lite + ALFWorld, 세 서버

이 문서는 각 서버의 Claude Code가 읽고 그대로 따라 하는 지침이다. 사용자에게는 **한국어로**, 시각은 **KST(UTC+9)**로 보고한다. 문서와 다른 상황이 생기면 추측해서 고치지 말고 사용자에게 보고한다.

**2026-12-16 사용자 결정**: text-game 실험(`GUIDE_TG.md`)을 잠시 멈추고, 이 실험을 먼저 한다. 이 실험의 큐가 끝나면 text-game 큐를 자동으로 다시 시작한다.

---

## 0. 무엇을, 왜

`st_all`은 self-teacher baseline이다. trial k에서 이전 trial의 skill f₁…f_{k−1}을 **한 prompt에 모두 넣은 teacher 하나**로 후보를 고른다(a_t = argmax log q). 누적 규칙(EMA, wmean)도, switch-off도 없다.

TM의 nomask arm과 같은 정보(f₁…f_{k−1})를 쓰므로, 두 방식이 같은 정보를 어떻게 합치는지만 다르다.
- **TM nomask arm**: trial마다 teacher를 따로 두고 log-ratio를 EMA나 wmean으로 합친다.
- **st_all**: 한 prompt로 LLM에게 합치게 한다.

| stage | 벤치마크 | 결과 폴더(arm) | 인자 |
|---|---|---|---|
| 1 `wa_st_all` | WebArena-Lite 129 task × 5 trial | `skill_nostate_K5_st_all_seed` | `--mode st_all --no_state_retrieval --k 5 --seed_llm` |
| 2 `alf_st_all` | ALFWorld valid_unseen 134 game × 5 trial | `st_all_label_W2_nostate_K5_seed` | `--mode st_all --no_state_retrieval --k 5 --seed_llm` |

나머지 조건은 TM과 같다(모델, vLLM, 50/30 step 제한, writer, seed).

결과 폴더:
- WebArena: `experiments/webarena_skill_sd/runs/st/<slot>/…`
- ALFWorld: `experiments/alfworld_skill_sd/runs/st/<server>/…`

### 0.1 배정 (`assign/st.json`, `tools/make_st_assignment.py`)

TM 배정(`assign/tm.json`)을 그대로 쓴다. 그래서 task마다 TM과 **같은 서버, 같은 세트, 같은 stream**에서 돈다(짝지은 비교). b3090은 쓰지 않으므로(사용자 결정) b3090의 몫만 옮겼다.

- WebArena gitlab 8 task는 s5090의 a·b·c 세트로 6개, a3090의 a·b 세트로 2개 옮겼다.
- ALFWorld 29 game은 모두 r4090으로 옮겼다. TM에서 r4090이 가장 빨랐다.

| 서버 | WebArena | ALFWorld | 예상 (TM proposed 속도 기준) |
|---|---|---|---|
| `s5090` | 세트 a·b·c, 73 task | 53 game, 12 stream | 약 4.0 h (WA 2.4 + ALF 1.6) |
| `a3090` | 세트 a·b, 41 task | 29 game, 12 stream | 약 4.1 h (WA 2.4 + ALF 1.7) |
| `r4090` | 세트 a, 15 task | 52 game, 10 stream | 약 3.7 h (WA 1.1 + ALF 2.6) |

`st_all`은 step마다 teacher 호출이 최대 1번이다. proposed는 최대 4번이므로, 실제로는 이보다 짧을 수 있다.

### 0.2 반드시 지킬 것

1. **코드를 고치지 않는다.** `check`의 `code = env/code.sha256`이 ok여야 한다.
2. LLM 설정은 TM과 같다(vLLM 0.9.2, fp16, Qwen3-32B-AWQ, max-model-len 16384, TP 2). TM 때 띄운 vLLM을 그대로 쓴다.
3. `runs/`의 결과(TM, TG 포함)는 사용자 확인 없이 지우지 않는다. `git add -A`는 쓰지 않는다.
4. 큐가 도는 동안 세트를 손으로 복원하지 않는다(WebArena stage 시작 전에 큐가 복원한다).

---

## 1. text-game 실험 멈추기

```bash
cd /workspace/boosting_exp && git pull
bash tools/st.sh <server> pause_tg
```

- 멈추는 순서는 TG 큐 → launcher → stream이다. 진행 중이던 trial 하나만 버려지고, 끝난 trial은 그대로 남는다. 재개하면 그 trial부터 다시 돈다.
- `logs/tg/PAUSED_FOR_ST` 표시 파일을 남긴다. 이 파일이 있으면 §4 큐가 끝날 때 TG를 다시 시작한다.
- TG를 아직 시작하지 않은 서버는 `nothing to pause`가 나온다. 그대로 진행한다.
- 보고: 멈춘 시각, `tg_status`의 stage별 trial 수.

## 2. check

```bash
bash tools/st.sh <server> check
```

`CHECK PASSED`가 나와야 한다. vLLM이 내려가 있으면 `bash tools/tm.sh <server> serve`로 띄운다(TM 가이드 §4와 같은 방법).

## 3. smoke (선택: s5090에서 이미 통과)

```bash
bash tools/st.sh <server> smoke
```

- ALFWorld game 21 × 2 trial과 WebArena 1 task × 2 trial을 st_all로 돌린다. 본 결과는 아니다.
- `SMOKE PASSED`면 된다. trial 2의 `teacher_calls`는 trial 1에서 skill이 생겼을 때만 0보다 크다.
- 코드는 s5090에서 smoke를 통과했으므로, 시간을 아끼려면 건너뛰어도 된다.

## 4. 실행

```bash
bash tools/st.sh <server> run       # background 큐: wa_st_all -> alf_st_all -> (TG 재개)
bash tools/st.sh <server> status
```

- 로그 위치
  - 큐: `logs/st/queue.log`
  - WebArena: `logs/st/wa_st_all_<slot>.log`
  - ALFWorld: `logs/st/alf_launch.log`
- 큐가 하는 일
  - WebArena stage 전에 이 서버의 세트를 복원하고 로그인을 확인한다. TM과 같다.
  - 끝나면 `QUEUE DONE <server> (st_all)`을 찍고 TG 큐를 다시 시작한다(`resuming the text-game queue`).
- 재시작
  - Chromium crash(rc=1)와 reddit watchdog(rc=75)는 TM 때처럼 자동으로 다시 시작된다.
  - `gave up`이나 `INCOMPLETE`가 보이면 보고한다.

## 5. 끝나면

```bash
bash tools/st.sh <server> pack      # results/st_{wa,alf}__<server>.tar.gz + st__<server>.ENV.txt, commit
git pull --rebase && git push       # s5090은 사용자가 VS Code 터미널에서 push
```

pack은 TG 큐가 다시 돌고 있어도 해도 된다. st 결과만 묶는다.

## 6. 취합 (s5090)

```bash
git pull
.venv/bin/python tools/st_merge.py                  # 세 서버 tarball
.venv/bin/python tools/st_merge.py --local s5090    # s5090은 pack 전 runs/st에서 읽기
```

- st_all 표를 TM 표와 같은 형식으로 소수점 둘째 자리까지 낸다.
  - WebArena: 사이트별 Average / Final과 전체.
  - ALFWorld: trial별 OVERALL, Average / Final, micro, 방별 값.
- `runs/tm_main`이 있으면(`tools/tm_merge.py`로 만듦) EMA nomask와 wmean nomask를 같은 task 기준으로 함께 보여 준다.
- 배정, 서버, arm 인자, 중복을 검사한다. `problems`가 0이어야 한다.

## 부록

| 파일 | 내용 |
|---|---|
| `tools/st.sh` | pause_tg, check, smoke, run/queue, status, pack |
| `tools/make_st_assignment.py`, `assign/st.json` | TM 배정 + b3090 몫 재배정 |
| `tools/tm_status.py` | `TM_ASSIGN=assign/st.json`이면 st 배정과 `runs/st`를 센다. `st_all` 태그 추가 |
| `tools/st_merge.py` | 취합 |
| `experiments/alfworld_skill_sd/launch_alf.py` | arm `alf_st_all` 추가 |
