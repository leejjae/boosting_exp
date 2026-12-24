# GUIDE_JSC0: upstream JitRL을 게임 점수 없이 돌린다 (Jericho 3게임 × 25 episode)

`GUIDE_ERSC.md`의 case 1(`sc0`)과 같은 조건의 JitRL 기준선이다. JitRL은 게임이 주는 점수를 전혀 받지 않고, 원래 갖고 있는
"episode가 끝난 뒤 같은 LLM이 step마다 점수를 매기는 과정"만으로 학습한다.

- 게임: library, zork1, zork3. 게임마다 25 episode × 50 step, seed 0. 세 게임을 동시에 돌린다.
- 코드: upstream JitRL(`experiments/jitrl_jericho`, `tools/jitrl_jer.sh`와 같은 인자)의 **사본**을 고쳐서 쓴다. repo 코드는 바뀌지 않는다.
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

## 2. 필요한 서버

`tools/jitrl_jer.sh`와 같다. 두 서버가 모두 떠 있어야 한다.

| 포트 | 모델 | 조건 |
|---|---|---|
| `:8000` | Qwen3-32B-AWQ (`qwen3-32b`) | `--max-model-len 16384`, 다른 JitRL 실행과 같은 revision |
| `:8002` | Qwen3-Embedding-8B (`qwen3-embedding-8b`, revision 1d8ad4c, bf16, `--task embed`) | 4096차원 |

- **a3090 (3090 ×4)**: 12/21–22의 JitRL 실행과 같은 배치다. GPU 0,1에 `:8000`, GPU 2에 embedding 서버(두 번째 Qwen3-32B 서버 자리). 시작과 복구 방법은 `experiments/jitrl_jericho/PATCHES.md`의 Settings에 있다. 이 동안 GPU 2,3의 두 번째 LLM 서버를 쓰는 실험은 멈춰야 한다.
- **r4090 (4090 ×2, 24GB)**: 두 모델을 같은 정밀도로 함께 올릴 수 없다고 본다(계산값이고, r4090에서 확인한 것은 아니다).
  - 가중치만 Qwen3-32B-AWQ 약 19GB, Qwen3-Embedding-8B(bf16) 약 15GB다(s5090에서 잰 값).
  - LLM을 두 GPU에 나누면 GPU 하나에 9.5 + 15 = 24.5GB가 필요해서 KV cache 없이도 24GB를 넘는다.
  - LLM을 GPU 0 하나에 올리면 KV cache에 남는 것이 약 4GB(약 17,000 token)라서 `--max-model-len 16384`로 뜰지 불확실하고, 뜨더라도 동시에 처리할 수 있는 요청이 한두 개다.
  - embedding 모델을 양자화하거나 `--max-model-len`을 줄이면 다른 JitRL 실행과 조건이 달라지므로 **하지 않는다.** r4090에서 `check`가 통과하지 않으면 a3090에서 돌린다.
- embedding 서버 시작 예(s5090에서 쓴 것. GPU 번호와 `--gpu-memory-utilization`은 서버에 맞춘다):

```bash
CUDA_VISIBLE_DEVICES=<gpu> VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  nohup $VLLM_PYTHON -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-Embedding-8B \
  --revision 1d8ad4ca9b3dd8059ad90a75d4983776a23d44af --served-model-name qwen3-embedding-8b --task embed \
  --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization <fraction> --port 8002 > logs/vllm_8002_embed.log 2>&1 &
```

- a3090의 12/21–22 실행은 embedding 서버를 `--max-model-len 16384`로 띄웠다. 넣는 글이 짧아서 이 값은 벡터를 바꾸지 않는다.
- 한 GPU에 embedding 서버와 LLM을 같이 올릴 때는 **embedding 서버를 먼저** 띄운다(s5090: embedding 0.50, 그다음 LLM 0.45).
- 서버를 내릴 때는 pid로 내린다. 끝나면 원래 서버 구성으로 되돌린다.

## 3. 실행 (`<server>` = a3090 또는 r4090)

```bash
git pull --rebase
bash tools/jitrl_sc0.sh <server> check     # CHECK PASSED
bash tools/jitrl_sc0.sh <server> smoke     # SMOKE PASSED, 약 3분 (library 2 episode × 8 step)
bash tools/jitrl_sc0.sh <server> run       # background. library strip도 돌리려면 앞에 STRIP=1
bash tools/jitrl_sc0.sh <server> status
bash tools/jitrl_sc0.sh <server> pack      # 끝난 뒤. results/jitrl_sc0_jer__<server>.* 를 commit한다. push는 직접 한다
```

- `check`는 venv, ROM, 두 서버, `max_model_len` 16384, embedding 4096차원, 패치 적용을 본다.
- `smoke`는 다음을 본다: episode 2개, 읽힌 점수 문장 0개, 저장된 step reward가 0과 −10뿐, agent 자신의 step 점수가 채워짐, 오류 0건.
- upstream에는 이어서 돌리는 기능이 없다. 중간에 멈췄으면 `experiments/jitrl_jericho/runs/noreward/<variant>/<game>`을 다른 이름으로 옮긴 뒤 `run`을 다시 한다(그 게임은 처음부터 다시 돈다). 지우지 않는다.
- 출력: `experiments/jitrl_jericho/runs/noreward/{sc0,strip}/<game>/jitrl/qwen3-32b/`, 로그 `logs/jitrl_sc0/<game>_<variant>.log`. a3090의 `runs/main`(점수를 읽은 실행)은 건드리지 않는다.
- check나 smoke가 실패하면 `run`을 하지 말고 출력을 보고한다. 코드와 인자를 고치지 않는다.

## 4. 결과 읽기

`status`가 게임마다 episode별 점수와 평균을 낸다. 비교할 값(25 episode 평균):

| 게임 | 점수를 읽는 JitRL (a3090, 12/21–22) | s5090 첫 실행 (조건 불일치, 1절) | `sc0` |
|---|---|---|---|
| library | 15.84 | 11.96 | 이 실행 |
| zork1 | 25.56 | 16.60 | 이 실행 |
| zork3 | 2.12 | 2.04 | 이 실행 |
