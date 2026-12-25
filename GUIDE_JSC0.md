# GUIDE_JSC0: upstream JitRL을 게임 점수 없이 돌린다 (Jericho 3게임 × 25 episode)

`GUIDE_ERSC.md`의 case 1(`sc0`)과 같은 조건의 JitRL 기준선이다. JitRL은 게임이 주는 점수를 전혀 받지 않고, 원래 갖고 있는
"episode가 끝난 뒤 같은 LLM이 step마다 점수를 매기는 과정"만으로 학습한다.

- 게임: library, zork1, zork3. 게임마다 25 episode × 50 step, seed 0. 세 게임을 동시에 돌린다.
- 코드: upstream JitRL(`experiments/jitrl_jericho`, `tools/jitrl_jer.sh`와 같은 인자)의 **사본**을 고쳐서 쓴다. repo 코드는 바뀌지 않는다.
- 돌리는 서버: **r4090**. 서버 띄우기(`tools/jitrl_sc0_serve.sh`)와 실행(`tools/jitrl_sc0.sh`)은 2, 3절에 있다.
- 걸리는 시간: s5090(5090 ×2)에서 세 게임 동시 실행이 약 5시간이었다.

## 1. 무엇을 가리는가

| JitRL이 원래 점수를 보는 곳 | `sc0` | `strip` |
|---|---|---|
| step reward와 누적 점수를 agent에 전달 (`evaluation.py`) | 0, None으로 전달 | 같음 |
| actor의 최근 기록에 있는 `Reward:` 줄 (`jitrl_agent.py`) | 지움 | 같음 |
| step 채점 LLM이 읽는 step별 `Reward:` 줄, "게임의 reward 크기에 맞춰라" 규칙 (`utils.py`) | 지우고, 규칙은 "−10~10"으로 바꿈 | 같음 |
| 게임 본문의 점수 문장 `[Your score has just gone up by five points.]` (`env.py`) | 지움 (`envs_text.py`의 `GAME_SCORE`와 같은 패턴) | 지움 |
| step 채점 LLM이 읽는 `Final Score: N` (`utils.py`) | **지움** | 남김 |

- 그대로 둔 것: step 채점 LLM 자체(agent가 스스로 주는 reward), 이기지 못한 episode의 마지막 step −10, 채점 prompt의 `Final Result: FAILURE`(50 step 안에 이기는 episode가 없어서 항상 같은 값), retrieval, exploration, 나머지 prompt.
- 꼭 돌릴 것은 **`sc0` 세 게임**이다.
- `strip`은 library 하나만 추가로 돌리는 선택 사항이다(`STRIP=1`). 점수 문장과 최종 점수 중 어느 쪽이 차이를 만드는지 가르기 위한 것이다. zork1, zork3는 게임이 점수 문장을 출력하지 않아서 `strip`이 s5090의 첫 실행과 같다.

### 왜 다시 돌리는가

s5090의 첫 실행(`results/jitrl_noenv_jer__s5090.tar.gz`, 12/23–24)은 위 표의 처음 세 줄만 적용했다. 그래서

- library에서는 점수가 난 97 step 전부에서 게임 본문의 점수 문장이 JitRL에 그대로 들어갔다(zork1 0/53, zork3 0/51).
- 세 게임 모두 step 채점 LLM이 episode의 최종 점수를 읽었다.

그 결과(library 11.96, zork1 16.60, zork3 2.04; 25 episode 평균)는 `sc0` 조건이 아니다. 이 가이드의 실행이 그것을 대신한다.

## 2. 서버 (r4090: RTX 4090 ×2)

JitRL은 서버 두 개가 필요하다: `:8000` Qwen3-32B-AWQ(actor, 요약, step 채점)와 `:8002` Qwen3-Embedding-8B(4096차원 벡터).

- 24GB GPU 한 장에는 LLM의 절반(9.0GiB)과 embedding 모델 전체(14.1GiB)가 같이 들어가지 않는다. 그래서 **두 모델을 모두 두 GPU에 나눠**(tensor-parallel 2) 올린다. `tools/jitrl_sc0_serve.sh`가 이 일을 한다.

| 포트 | 모델 | 설정 |
|---|---|---|
| `:8002` | Qwen3-Embedding-8B (revision 1d8ad4c, bf16, `--task embed`, `--max-model-len 8192`) | tensor-parallel 2, `--gpu-memory-utilization 0.35`, **먼저** 띄운다 |
| `:8000` | Qwen3-32B-AWQ | `tools/start_vllm_5090.sh`와 같은 인자. `--gpu-memory-utilization`만 0.88 대신 0.54 |

- LLM의 모델, revision, dtype, `--max-model-len 16384`는 그대로다. 바뀌는 것은 KV cache 크기(동시에 처리하는 요청 수)뿐이다.
- s5090에서 같은 바이트 예산으로 시험한 값(vLLM 0.9.2, 12/24):
  - GPU당 사용량 23.8GB(embedding 10,120MiB + LLM 13,604MiB). 4090이 내주는 메모리는 약 24,200MiB라서 **여유가 약 400MiB뿐이다.** 다른 프로세스가 GPU를 쓰고 있으면 안 된다(`nvidia-smi`로 확인).
  - LLM KV cache 26,336 token(16,384 token 요청 1.61개분). 이 배치에서 `check`가 통과했고, `smoke`는 scorer fallback 1건(3절)이 있는 채로 나머지 항목을 모두 통과했다.
  - 이 배치의 벡터는 GPU 한 장에서 만든 벡터와 cosine 0.9999로 같다(저장된 state 24개 비교. JitRL의 retrieval 기준은 0.95).
- `:8000`이 메모리 부족으로 뜨지 않으면 `LLM_UTIL`을 0.01씩 낮춘다(0.01에 KV cache 약 2,000 token). `--max-model-len`, embedding dtype, 양자화는 **바꾸지 않는다.** KV cache가 16,384 token 아래로 내려가야 하면 멈추고 보고한다.
- 이 서버를 쓰는 다른 실험(`tools/ersc.sh`, `tools/erv.sh` 등)은 **먼저 멈춘다.** `:8000`을 다시 띄우므로 돌던 요청은 끊긴다.

a3090(3090 ×4)에서 돌릴 때는 이 스크립트를 쓰지 않는다. 12/21–22의 JitRL 실행처럼 GPU 0,1에 `:8000`을 그대로 두고 GPU 2에 embedding 서버를 띄운다(`experiments/jitrl_jericho/PATCHES.md`의 Settings).

## 3. 실행 (r4090)

```bash
git pull --rebase
bash tools/ersc.sh r4090 status                                         # 돌고 있는 실험이 있으면 그 가이드대로 먼저 멈춘다
VLLM_PYTHON=~/vllm_env/bin/python bash tools/jitrl_sc0_serve.sh up      # 약 4분. 마지막 줄 SERVERS UP
bash tools/jitrl_sc0.sh r4090 check     # CHECK PASSED
bash tools/jitrl_sc0.sh r4090 smoke     # SMOKE PASSED, 약 3분 (library 2 episode × 8 step)
bash tools/jitrl_sc0.sh r4090 run       # background. library strip도 돌리려면 앞에 STRIP=1
bash tools/jitrl_sc0.sh r4090 status
# 끝난 뒤 (QUEUE DONE)
bash tools/jitrl_sc0.sh r4090 pack      # results/jitrl_sc0_jer__r4090.* 를 commit한다. push는 직접 한다
VLLM_PYTHON=~/vllm_env/bin/python bash tools/jitrl_sc0_serve.sh down    # 두 서버를 내리고 원래 :8000(0.88)을 다시 띄운다
```

- `check`는 venv(`/workspace/venvs/jitrl_jer`, 없으면 `PY=<python>`으로 지정), ROM, 두 서버, `max_model_len` 16384, embedding 4096차원, 패치 적용을 본다.
  - venv에 필요한 것: `jericho`, `faiss-cpu`, `openai`, `tiktoken`, `python-dotenv`, `spacy`와 `en_core_web_sm`.
- `smoke`는 다음을 본다: episode 2개, 읽힌 점수 문장 0개, 저장된 step reward가 0과 −10뿐, agent 자신의 step 점수가 채워짐, 오류 0건.
  - `scorer fallbacks`는 step 채점 LLM의 JSON이 깨진 episode 수다(T=0.8 sampling에서 가끔 나온다). 그 episode는 upstream 규칙대로 step 점수가 모두 0이 된다. smoke에서 1이면 통과이고, 2이면 실패다. 본 실행에서는 `status`와 pack의 ENV 파일에 개수가 적힌다(s5090 첫 실행은 75 episode에서 0건).
- 걸리는 시간: s5090에서 KV cache 37,000 token으로 약 5시간이었다. r4090은 KV cache가 작아서 더 걸릴 수 있다.
- upstream에는 이어서 돌리는 기능이 없다. 중간에 멈췄으면 `experiments/jitrl_jericho/runs/noreward/<variant>/<game>`을 다른 이름으로 옮긴 뒤 `run`을 다시 한다(그 게임은 처음부터 다시 돈다). 지우지 않는다.
- 출력: `experiments/jitrl_jericho/runs/noreward/{sc0,strip}/<game>/jitrl/qwen3-32b/`, 로그 `logs/jitrl_sc0/<game>_<variant>.log`.
- check나 smoke가 실패하면 `run`을 하지 말고 출력을 보고한다. 코드와 인자를 고치지 않는다.
- 서버는 pid로 내린다(`jitrl_sc0_serve.sh`가 그렇게 한다).

## 4. 결과 읽기

`status`가 게임마다 episode별 점수와 평균을 낸다. 비교할 값(25 episode 평균):

| 게임 | 점수를 읽는 JitRL (a3090, 12/21–22) | s5090 첫 실행 (조건 불일치, 1절) | `sc0` |
|---|---|---|---|
| library | 15.84 | 11.96 | 이 실행 |
| zork1 | 25.56 | 16.60 | 이 실행 |
| zork3 | 2.12 | 2.04 | 이 실행 |

## 5. 50 에피소드 묶음 `e50` (2026-12-25 추가)

같은 스크립트로 이름 붙은 실행 묶음을 돌릴 수 있다. 묶음은 자기 디렉터리(`runs/noreward/<SET>/`), 자기 로그
(`logs/jitrl_sc0/<SET>/`), 자기 pack(`results/jitrl_sc0_<SET>_jer__<server>.*`)을 쓰므로 위 1~4절의 출력과 섞이지 않는다.

```bash
SET=e50 EPISODES=50 RUNS="sc0n:library:0 sc0n:library:1 sc0:zork1:0 sc0:zork1:1 sc0:library:0" bash tools/jitrl_sc0.sh r4090 check
```

- `RUNS`의 항목은 `변형:게임:seed`이고, 한 묶음의 실행은 모두 동시에 시작한다. `check`부터 `pack`까지 세 변수를 똑같이 준다.
- 변형 `sc0n`은 `sc0`에서 upstream이 Library에 손으로 넣는 행동("ask technician about gate", `evaluation.py` 116~119행)을
  뺀 것이다. `status`의 `hand-added command listed at N steps`가 `sc0n`에서는 0이어야 한다.
- 실행 순서와 보고는 `coord/queue/r4090.md`의 R2에 있다.
