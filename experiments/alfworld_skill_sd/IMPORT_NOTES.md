# IMPORT_NOTES: ALFWorld skill_sd (원본 그대로 가져옴)

2026-12-04 KST, a3090에서 작성. 코드는 한 줄도 고치지 않았다. 통합(경로 정리, 누적 규칙 추가, 테스트)은 b3090에서 한다.

## 1. 원본

- 원본 경로: `a3090:/workspace/experiment_1/experiments/alfworld_skill_sd`
- 원본 git: 저장소 `github.com/leejjae/experiment_1`, HEAD `6766ee0` (2026-11-15). 이 폴더는 **커밋되지 않은 상태(untracked)**여서 폴더 자체의 commit hash는 없다. 가져온 시점의 working tree를 그대로 복사했다.
- `__pycache__`, `*.pyc`, `runs/`, `logs/`, `*.log`, `.env`, `.git/`은 빼고 복사했다.

### 복사한 파일

원본 폴더(8개):
`agent_skill.py`, `aggregate.py`, `evidence.py`, `phase0.py`, `run_skill.py`, `skills.py`, `test_rules.py`, `prompts/skill_writer.txt`

폴더 밖에서 import하는 파일. experiment_1 루트 기준 상대 경로 그대로 이 폴더 안에 두었다(22개):

| 이 폴더 안 경로 | 원본 (`/workspace/experiment_1/` 기준) | 쓰는 곳 |
|---|---|---|
| `ALFWorld/` (main.py, build_game_index.py, games_unseen.json, configs/base_config.yaml, src/*.py 13개) | `ALFWorld/` | `main.build_parser`, `src.env`, `src.evaluation`, `src.action_utils`, `src.openai_helpers`, `src.jitrl_agent`, `src.cross_episode_memory`, config |
| `experiments/__init__.py` | `experiments/__init__.py` (빈 파일) | `experiments.*` 패키지 import |
| `experiments/alfworld_ace_sd/agent.py` | 같은 경로 (폴더의 나머지와 `runs/` 175M은 안 가져옴) | `SCORING_TAIL`, `AceSelfDistillAgent` (agent_skill.py:25) |
| `experiments/alfworld_no_feedback/__init__.py`, `agent.py` | 같은 경로 | `without_outcome` (run_skill.py:32, phase0.py:45) |
| `data/alfworld_valid_unseen_134.json` | `data/alfworld_valid_unseen_134.json` | `--plan` 기본값 |

가져오지 않은 실행 스크립트 (내용은 아래 2절에 옮겨 적음): `/workspace/skill_sd/serve.sh`, `run_all.sh`, `progress.sh`

## 2. 실행 방법 (이전 실행 기준)

### vLLM (`/workspace/skill_sd/serve.sh`)

- vLLM 0.9.2 (`/workspace/vllm_env`), 모델 `Qwen/Qwen3-32B-AWQ`, served name `qwen3-32b`, dtype float16, quantization awq_marlin
- 서버 2개: A `:8000` (GPU 0,1), B `:8002` (GPU 2,3). 각각 tp=2.
- 옵션: `--max-model-len 16384 --max-logprobs 20 --enable-prefix-caching --gpu-memory-utilization 0.88 --max-num-seqs 16 --enforce-eager`
- 환경 변수: `VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

### runner (`/workspace/skill_sd/run_all.sh`)

- Python: `/opt/conda/envs/wormi/bin/python` (Python 3.12.13, alfworld 0.4.2, textworld 1.7.0, openai 2.48.0)
- `ALFWORLD_DATA=/root/.cache/alfworld` (a3090에는 같은 내용이 `/workspace/alfworld_data`에도 있음)
- cwd는 `/workspace/experiment_1` (저장소 루트)
- stream = (method, room, shard). room별 shard 수: kitchen 6, living_room 1, bathroom 2, bedroom 2. 총 11 stream/method. shard마다 :8000, :8002를 번갈아 쓴다.

```bash
python experiments/alfworld_skill_sd/run_skill.py --mode proposed --room kitchen --shard 0 --shards 6 --port 8000 [EXTRA]
# nostate arm: EXTRA="--no_state_retrieval", 로그 접두어 LOGP=nostate_
```

- 결과: `<--out>/<--split>/<variant tag>/<room>/results/task_<index>_run_<trial>.json` (trial 하나에 JSON 하나). 이미 있는 trial은 건너뛰고 이어서 돈다.

## 3. 기본 설정

| 항목 | 값 | 위치 |
|---|---|---|
| K (후보 수) | 3. `cfg.top_actions` (ALFWorld/main.py:39 기본값). run_skill.py에는 `--k` 인자가 없다 | prompt·JSON schema: `ALFWorld/src/jitrl_agent.py:349, :407`, 파싱: `agent_skill.py:169` |
| trial 수 | 5 (`plan['eval_repeats']`, `--trials`로 덮어쓰기 가능) | data json |
| max steps | 30 (`plan['max_steps']`). main.py의 `--env_step_limit 40`은 쓰이지 않음 | run_skill.py:126, :133 |
| 제안 temperature | 0.7 (`plan['eval_temperature']` → `cfg.llm_temperature`) | run_skill.py:97 |
| 채점 | `--scoring label` (후보 번호 한 토큰 logprob, temperature 0, top_logprobs 20) | `experiments/alfworld_ace_sd/agent.py:19, :105` |
| skill writer | 같은 actor, temperature 0, max_tokens 4096, outcome 안 줌 | skills.py:137 |
| state retrieval | 기본 켜짐. `--no_state_retrieval`로 끔 | run_skill.py:87 |
| mask | 기본 켜짐 (NO_CHANGE면 r_j(a_t) > ε인 teacher j를 그 state에서 끔). `--no_mask`로 끔 | agent_skill.py docstring, run_skill.py:86 |
| mode | `proposed` (기본), `st_all`, `st_recent` | agent_skill.py:29 |
| 누적 규칙 | `accumulate()` agent_skill.py:43. 선택지 `action_ema`(기본), `sum`, `global_ema`, `action_mean`. λ=0.5 (`--lam`), ε=0.1 (`--eps`), β=1.0 (`--beta`) | agent_skill.py:28, run_skill.py:80-83 |
| follow window | W=2 (`--W`) | run_skill.py:84 |
| seed | trial마다 `seed = plan.seed(42) + index*101 + trial`로 Python `random`, `numpy`만 고정. **vLLM 요청에는 seed를 넘기지 않는다** (WebArena의 `--seed_llm`에 해당하는 것 없음) | run_skill.py:122-124 |
| 메모리 범위 | 증거 테이블 D와 skill F는 task마다 초기화 → task 단위로 shard 가능 | run_skill.py docstring |

## 4. game 목록과 데이터

- `data/alfworld_valid_unseen_134.json`의 `splits.valid_unseen`: **134 game** (kitchen 77, living_room 11, bathroom 19, bedroom 27). 각 항목에 `gamefile`, `game_id`, `room_type`, `task_type`, `index`가 있다. 순서(index)대로 돈다.
- 환경은 `--eval_split eval_out_of_distribution`, gamefile은 `$ALFWORLD_DATA/json_2.1.1/valid_unseen/...`.
- 다른 split 파일 `alfworld_valid_seen_74.json`, `alfworld_valid_unseen_59.json`은 원본에 있지만 가져오지 않았다.

## 5. 이전 실행 결과 (a3090, 결과 파일은 안 올림)

위치: `a3090:/workspace/experiment_1/runs_skill_sd/valid_unseen/<arm>/` (arm마다 670 = 134 × 5 trial, 모두 완료). 로그: `a3090:/workspace/skill_sd/logs/`. 모두 K=3, label 채점.

**시간 해석 주의:** 11-26 실행은 proposed, st_all, st_recent 3개 arm을 동시에 돌렸다(33 stream이 vLLM 2대 공유). nostate arm(11-27)은 혼자 돌렸다(11 stream). 그래서 nostate의 시간이 짧은 것은 부하 차이가 크다.

## arm 요약

| arm | trial 1~5 성공률 (134 game) | 5 trial 중 1회 이상 성공한 game | 시작~끝 (KST) | game당 5 trial 합계 시간 (중앙값 / 최대, 분) | 전체 trial 시간 합 (h) |
|---|---|---|---|---|---|
| proposed_label_action_ema_b1_l0.5_e0.1_W2 | 72.4 / 72.4 / 76.1 / 79.9 / 76.9 | 128/134 | 11-26 12:38 ~ 11-27 01:00 | 49 / 103 | 114.3 |
| proposed_label_action_ema_b1_l0.5_e0.1_W2_nostate | 70.9 / 82.8 / 86.6 / 85.1 / 91.8 | 125/134 | 11-27 07:20 ~ 11-27 14:39 | 26 / 70 | 68.0 |
| st_all_label_W2 | 73.9 / 71.6 / 75.4 / 76.9 / 82.8 | 123/134 | 11-26 12:38 ~ 11-27 00:48 | 47 / 108 | 111.6 |
| st_recent_label_W2 | 67.9 / 72.4 / 77.6 / 70.1 / 79.1 | 124/134 | 11-26 12:38 ~ 11-27 01:06 | 49 / 103 | 117.1 |

## room별 (game 수, 성공 trial 수/전체, game당 평균 시간 분)

| arm | kitchen | living_room | bathroom | bedroom |
|---|---|---|---|---|
| proposed_label_action_ema_b1_l0.5_e0.1_W2 | 77개, 292/385, 52분 | 11개, 26/55, 67분 | 19개, 68/95, 58분 | 27개, 120/135, 36분 |
| proposed_label_action_ema_b1_l0.5_e0.1_W2_nostate | 77개, 325/385, 31분 | 11개, 42/55, 38분 | 19개, 72/95, 36분 | 27개, 120/135, 22분 |
| st_all_label_W2 | 77개, 279/385, 53분 | 11개, 42/55, 55분 | 19개, 69/95, 59분 | 27개, 120/135, 34분 |
| st_recent_label_W2 | 77개, 268/385, 55분 | 11개, 40/55, 59분 | 19개, 68/95, 59분 | 27개, 116/135, 37분 |

### game별 (proposed arm 두 개, 서버 배정 기준용)

성공 열은 trial 1~5 순서 (1 = 성공). 시간은 그 game의 5 trial `elapsed_seconds` 합. nostate = `proposed_label_action_ema_b1_l0.5_e0.1_W2_nostate`, state = `proposed_label_action_ema_b1_l0.5_e0.1_W2`.

| index | room | task_type | nostate 성공 (trial 1~5) | nostate 5 trial 시간 (분) | state 성공 (trial 1~5) | state 5 trial 시간 (분) |
|---|---|---|---|---|---|---|
| 0 | bedroom | look_at_obj_in_light | 11101 | 27 | 11111 | 27 |
| 1 | bedroom | look_at_obj_in_light | 11111 | 13 | 11111 | 24 |
| 2 | bedroom | look_at_obj_in_light | 11111 | 9 | 11111 | 14 |
| 3 | bedroom | look_at_obj_in_light | 00001 | 64 | 10000 | 95 |
| 4 | bedroom | look_at_obj_in_light | 00001 | 58 | 10000 | 89 |
| 5 | bedroom | look_at_obj_in_light | 00000 | 68 | 01000 | 97 |
| 6 | bedroom | look_at_obj_in_light | 11111 | 18 | 11111 | 22 |
| 7 | bedroom | look_at_obj_in_light | 11111 | 37 | 11111 | 36 |
| 8 | bedroom | look_at_obj_in_light | 11111 | 17 | 11111 | 38 |
| 9 | bedroom | look_at_obj_in_light | 11111 | 21 | 11111 | 27 |
| 10 | bedroom | look_at_obj_in_light | 11111 | 10 | 11111 | 18 |
| 11 | bedroom | look_at_obj_in_light | 11111 | 13 | 11111 | 32 |
| 12 | bedroom | look_at_obj_in_light | 11111 | 13 | 11111 | 33 |
| 13 | bedroom | look_at_obj_in_light | 11111 | 8 | 11111 | 14 |
| 14 | bedroom | look_at_obj_in_light | 11111 | 10 | 11111 | 14 |
| 15 | bedroom | look_at_obj_in_light | 11111 | 10 | 11111 | 16 |
| 16 | bedroom | look_at_obj_in_light | 11111 | 7 | 11111 | 12 |
| 17 | bedroom | look_at_obj_in_light | 11111 | 10 | 11111 | 34 |
| 18 | bedroom | pick_and_place_simple | 11111 | 15 | 11111 | 19 |
| 19 | bedroom | pick_and_place_simple | 11111 | 11 | 11111 | 45 |
| 20 | bedroom | pick_and_place_simple | 11111 | 12 | 11111 | 13 |
| 21 | bedroom | pick_and_place_simple | 11111 | 7 | 11111 | 11 |
| 22 | bedroom | pick_and_place_simple | 11111 | 7 | 11111 | 10 |
| 23 | bedroom | pick_and_place_simple | 11111 | 15 | 11111 | 41 |
| 24 | kitchen | pick_and_place_simple | 01111 | 26 | 00111 | 90 |
| 25 | kitchen | pick_and_place_simple | 11111 | 19 | 11111 | 22 |
| 26 | kitchen | pick_and_place_simple | 11111 | 16 | 11111 | 17 |
| 27 | kitchen | pick_and_place_simple | 11111 | 27 | 11111 | 47 |
| 28 | kitchen | pick_and_place_simple | 11111 | 20 | 10111 | 48 |
| 29 | kitchen | pick_and_place_simple | 11111 | 22 | 11111 | 37 |
| 30 | kitchen | pick_and_place_simple | 11111 | 23 | 11111 | 53 |
| 31 | kitchen | pick_and_place_simple | 11111 | 10 | 11111 | 22 |
| 32 | kitchen | pick_and_place_simple | 11111 | 23 | 00011 | 91 |
| 33 | bathroom | pick_and_place_simple | 11111 | 10 | 11111 | 26 |
| 34 | bathroom | pick_and_place_simple | 11111 | 20 | 11111 | 26 |
| 35 | bathroom | pick_and_place_simple | 11111 | 13 | 11111 | 34 |
| 36 | living_room | pick_and_place_simple | 11111 | 37 | 11110 | 74 |
| 37 | living_room | pick_and_place_simple | 11111 | 22 | 00010 | 94 |
| 38 | living_room | pick_and_place_simple | 01111 | 26 | 01111 | 53 |
| 39 | living_room | pick_and_place_simple | 11111 | 17 | 10011 | 50 |
| 40 | living_room | pick_and_place_simple | 11111 | 13 | 11111 | 25 |
| 41 | living_room | pick_and_place_simple | 00001 | 68 | 00111 | 80 |
| 42 | kitchen | pick_clean_then_place_in_recep | 01111 | 25 | 11111 | 31 |
| 43 | kitchen | pick_clean_then_place_in_recep | 11111 | 27 | 11111 | 37 |
| 44 | kitchen | pick_clean_then_place_in_recep | 11111 | 23 | 11111 | 58 |
| 45 | bathroom | pick_clean_then_place_in_recep | 11111 | 32 | 00111 | 69 |
| 46 | bathroom | pick_clean_then_place_in_recep | 00000 | 62 | 00101 | 77 |
| 47 | bathroom | pick_clean_then_place_in_recep | 11111 | 22 | 00001 | 85 |
| 48 | bathroom | pick_clean_then_place_in_recep | 00000 | 67 | 00000 | 90 |
| 49 | kitchen | pick_clean_then_place_in_recep | 10111 | 25 | 11111 | 26 |
| 50 | kitchen | pick_clean_then_place_in_recep | 11111 | 26 | 00110 | 79 |
| 51 | kitchen | pick_clean_then_place_in_recep | 11111 | 15 | 11111 | 21 |
| 52 | kitchen | pick_clean_then_place_in_recep | 00000 | 64 | 10100 | 87 |
| 53 | kitchen | pick_clean_then_place_in_recep | 01111 | 33 | 00011 | 77 |
| 54 | kitchen | pick_clean_then_place_in_recep | 01101 | 51 | 00000 | 91 |
| 55 | kitchen | pick_clean_then_place_in_recep | 11111 | 23 | 11111 | 36 |
| 56 | kitchen | pick_clean_then_place_in_recep | 11111 | 23 | 11111 | 41 |
| 57 | kitchen | pick_clean_then_place_in_recep | 10111 | 46 | 11111 | 46 |
| 58 | kitchen | pick_clean_then_place_in_recep | 01111 | 37 | 10111 | 60 |
| 59 | kitchen | pick_clean_then_place_in_recep | 11111 | 28 | 11111 | 41 |
| 60 | kitchen | pick_clean_then_place_in_recep | 11111 | 30 | 11011 | 64 |
| 61 | kitchen | pick_clean_then_place_in_recep | 11111 | 19 | 11111 | 30 |
| 62 | kitchen | pick_clean_then_place_in_recep | 11111 | 17 | 11111 | 22 |
| 63 | kitchen | pick_clean_then_place_in_recep | 11111 | 23 | 11111 | 37 |
| 64 | bathroom | pick_clean_then_place_in_recep | 11111 | 14 | 11111 | 22 |
| 65 | bathroom | pick_clean_then_place_in_recep | 11111 | 14 | 11111 | 21 |
| 66 | bathroom | pick_clean_then_place_in_recep | 00000 | 70 | 01101 | 78 |
| 67 | bathroom | pick_clean_then_place_in_recep | 11111 | 36 | 11111 | 45 |
| 68 | bathroom | pick_clean_then_place_in_recep | 11111 | 28 | 11111 | 38 |
| 69 | bathroom | pick_clean_then_place_in_recep | 11111 | 21 | 10111 | 64 |
| 70 | kitchen | pick_clean_then_place_in_recep | 11111 | 35 | 11011 | 61 |
| 71 | kitchen | pick_clean_then_place_in_recep | 11111 | 25 | 11101 | 70 |
| 72 | kitchen | pick_clean_then_place_in_recep | 11111 | 22 | 11111 | 23 |
| 73 | kitchen | pick_cool_then_place_in_recep | 00000 | 65 | 00010 | 103 |
| 74 | kitchen | pick_cool_then_place_in_recep | 01111 | 51 | 00010 | 85 |
| 75 | kitchen | pick_cool_then_place_in_recep | 00111 | 47 | 00001 | 85 |
| 76 | kitchen | pick_cool_then_place_in_recep | 00011 | 51 | 01000 | 82 |
| 77 | kitchen | pick_cool_then_place_in_recep | 00011 | 59 | 10100 | 79 |
| 78 | kitchen | pick_cool_then_place_in_recep | 00000 | 63 | 01101 | 70 |
| 79 | kitchen | pick_cool_then_place_in_recep | 11111 | 17 | 11111 | 21 |
| 80 | kitchen | pick_cool_then_place_in_recep | 11111 | 14 | 11111 | 31 |
| 81 | kitchen | pick_cool_then_place_in_recep | 11111 | 24 | 11111 | 30 |
| 82 | kitchen | pick_cool_then_place_in_recep | 01111 | 28 | 11111 | 29 |
| 83 | kitchen | pick_cool_then_place_in_recep | 11111 | 22 | 11110 | 68 |
| 84 | kitchen | pick_cool_then_place_in_recep | 11111 | 19 | 11111 | 27 |
| 85 | kitchen | pick_cool_then_place_in_recep | 01111 | 31 | 10100 | 73 |
| 86 | kitchen | pick_cool_then_place_in_recep | 11111 | 32 | 11111 | 40 |
| 87 | kitchen | pick_cool_then_place_in_recep | 01111 | 46 | 00111 | 75 |
| 88 | kitchen | pick_cool_then_place_in_recep | 11111 | 16 | 11101 | 62 |
| 89 | kitchen | pick_cool_then_place_in_recep | 11111 | 33 | 11111 | 50 |
| 90 | kitchen | pick_cool_then_place_in_recep | 11111 | 23 | 11011 | 52 |
| 91 | kitchen | pick_cool_then_place_in_recep | 00000 | 68 | 00000 | 92 |
| 92 | kitchen | pick_cool_then_place_in_recep | 01111 | 33 | 00011 | 82 |
| 93 | kitchen | pick_cool_then_place_in_recep | 10011 | 43 | 01101 | 60 |
| 94 | kitchen | pick_heat_then_place_in_recep | 11111 | 32 | 00011 | 73 |
| 95 | kitchen | pick_heat_then_place_in_recep | 01111 | 28 | 11111 | 59 |
| 96 | kitchen | pick_heat_then_place_in_recep | 11111 | 31 | 01111 | 72 |
| 97 | kitchen | pick_heat_then_place_in_recep | 01111 | 26 | 11111 | 30 |
| 98 | kitchen | pick_heat_then_place_in_recep | 11111 | 15 | 11111 | 33 |
| 99 | kitchen | pick_heat_then_place_in_recep | 01111 | 43 | 00110 | 95 |
| 100 | kitchen | pick_heat_then_place_in_recep | 11111 | 22 | 11011 | 49 |
| 101 | kitchen | pick_heat_then_place_in_recep | 11101 | 42 | 01111 | 42 |
| 102 | kitchen | pick_heat_then_place_in_recep | 11001 | 54 | 01000 | 83 |
| 103 | kitchen | pick_heat_then_place_in_recep | 01111 | 36 | 01111 | 46 |
| 104 | kitchen | pick_heat_then_place_in_recep | 00100 | 63 | 00010 | 84 |
| 105 | kitchen | pick_heat_then_place_in_recep | 01101 | 44 | 11110 | 54 |
| 106 | kitchen | pick_heat_then_place_in_recep | 11111 | 17 | 11111 | 24 |
| 107 | kitchen | pick_heat_then_place_in_recep | 01111 | 46 | 11011 | 53 |
| 108 | kitchen | pick_heat_then_place_in_recep | 11111 | 14 | 11110 | 29 |
| 109 | kitchen | pick_heat_then_place_in_recep | 11111 | 23 | 11111 | 22 |
| 110 | kitchen | pick_heat_then_place_in_recep | 11111 | 22 | 11111 | 24 |
| 111 | kitchen | pick_heat_then_place_in_recep | 01111 | 33 | 01111 | 61 |
| 112 | kitchen | pick_heat_then_place_in_recep | 11111 | 17 | 11111 | 31 |
| 113 | kitchen | pick_heat_then_place_in_recep | 11111 | 34 | 10010 | 63 |
| 114 | kitchen | pick_heat_then_place_in_recep | 11111 | 18 | 11111 | 21 |
| 115 | kitchen | pick_heat_then_place_in_recep | 11111 | 28 | 11100 | 55 |
| 116 | kitchen | pick_heat_then_place_in_recep | 11111 | 15 | 11011 | 38 |
| 117 | bedroom | pick_two_obj_and_place | 11111 | 32 | 11101 | 69 |
| 118 | bedroom | pick_two_obj_and_place | 11101 | 50 | 11110 | 64 |
| 119 | bedroom | pick_two_obj_and_place | 11111 | 39 | 11011 | 67 |
| 120 | living_room | pick_two_obj_and_place | 00000 | 68 | 00000 | 100 |
| 121 | living_room | pick_two_obj_and_place | 01111 | 53 | 00000 | 92 |
| 122 | kitchen | pick_two_obj_and_place | 01111 | 37 | 11111 | 42 |
| 123 | kitchen | pick_two_obj_and_place | 11111 | 23 | 10011 | 56 |
| 124 | kitchen | pick_two_obj_and_place | 01111 | 34 | 11111 | 43 |
| 125 | living_room | pick_two_obj_and_place | 10101 | 52 | 00000 | 79 |
| 126 | living_room | pick_two_obj_and_place | 11111 | 32 | 11101 | 49 |
| 127 | living_room | pick_two_obj_and_place | 11111 | 31 | 00110 | 48 |
| 128 | bathroom | pick_two_obj_and_place | 00010 | 64 | 01100 | 89 |
| 129 | bathroom | pick_two_obj_and_place | 10111 | 35 | 00010 | 86 |
| 130 | bathroom | pick_two_obj_and_place | 11111 | 29 | 11111 | 57 |
| 131 | bathroom | pick_two_obj_and_place | 11111 | 33 | 11110 | 60 |
| 132 | bathroom | pick_two_obj_and_place | 11111 | 54 | 11111 | 71 |
| 133 | bathroom | pick_two_obj_and_place | 00011 | 52 | 10101 | 64 |

## 6. 발견한 문제 (고치지 않음)

1. **경로 기준이 저장소 루트다.** `run_skill.py:23-25`, `phase0.py:22-23`, `test_rules.py:6`은 `ROOT = HERE.parents[1]`(= 저장소 루트)를 잡고 `ROOT`, `ROOT/'ALFWorld'`를 `sys.path`에 넣는다. 지금 위치에서는 `ROOT`가 boosting_exp 루트가 되는데, 거기에는 `ALFWorld/`, `data/alfworld_valid_unseen_134.json`, `experiments/alfworld_no_feedback/`, `experiments/alfworld_ace_sd/`가 없다(모두 이 폴더 안에 있음). 그대로는 import가 실패한다.
2. `aggregate.py:14`는 `parents[2]`를 루트로 잡는다(`run_skill.py`와 기준이 다름). 지금 위치에서는 `/workspace`가 된다.
3. 기본 출력·입력 경로가 저장소 루트 기준이다: `--out ROOT/runs_skill_sd`, `--plan ROOT/data/...`, `ROOT/ALFWorld/configs/base_config.yaml` (run_skill.py:70, 71, 102).
4. `phase0.py:27`, `aggregate.py:89`는 이전 실험 결과 `ROOT/runs_valid_unseen/...`를 읽는다. 이 결과는 가져오지 않았다.
5. boosting_exp의 `experiments/`에는 `__init__.py`가 없다. 이 폴더 안에 `experiments/__init__.py`가 따로 있어서, 둘 다 `sys.path`에 올라가면 `experiments` 패키지 이름이 겹친다.
6. ALFWorld 코드는 `src`라는 최상위 패키지 이름으로 import된다(`from src.env import ...`). 다른 `src`가 `sys.path`에 있으면 충돌한다.
7. `--k`가 없다. K는 `cfg.top_actions`(기본 3)로만 바뀐다.
8. `--seed_llm`이 없다. 제안 샘플링(T=0.7)은 seed가 없어서, 같은 state에 와도 arm마다 후보가 달라질 수 있다. `chat_completion_with_retries`(`ALFWorld/src/openai_helpers.py:143`)는 `**kwargs`를 그대로 넘기므로 `seed=`를 넘길 수 있다.
9. 실행 스크립트에 a3090 경로가 박혀 있다(가져오지 않음): `/workspace/experiment_1`, `/opt/conda/envs/wormi/bin/python`, `/root/.cache/alfworld`, `/workspace/vllm_env`. `ALFWorld/main.py:3`, `build_game_index.py:5` docstring에도 `ALFWORLD_DATA=~/.cache/alfworld` 예시가 있다.
10. `ALFWorld/src/openai_helpers.py:30`은 import할 때 `load_dotenv(override=True)`를 부른다. cwd에 `.env`가 있으면 그 값이 환경 변수를 덮어쓴다. `.env`는 올리지 않았으므로 필요한 환경 변수는 서버에서 따로 설정해야 한다.
