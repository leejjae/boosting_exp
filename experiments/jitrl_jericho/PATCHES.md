# Upstream JitRL Jericho, run with local Qwen models

Source: https://github.com/liushiliushi/JitRL, commit 143d22185d95fbf633a0befe6861d5e8b732543b (`UPSTREAM_COMMIT`).
`Jericho/main.py`, `Jericho/src/*.py` and `LICENSE` are copied unmodified in commit 5c3764b. The ROMs are not copied:
`/workspace/jericho_roms/{library,zork1,zork3}.z5` have the same md5 as upstream `Jericho/jericho-games/`.

## Patches (`git diff 5c3764b -- experiments/jitrl_jericho`)

All of them are active only when the `JITRL_*` environment variables are set. Without them the code behaves as upstream.

| File | Change | Why |
|---|---|---|
| `src/openai_helpers.py` | `JITRL_LLM_BASE_URL` set: chat goes to that server (vLLM), not OpenRouter. | There is no API key. Qwen3-32B-AWQ is served locally. |
| | The same: `chat_template_kwargs.enable_thinking = False`. | Every other run in this repo uses Qwen3 without thinking. |
| | The same: a `max_tokens` above `JITRL_MAX_TOKENS_CAP` (4096) is left out, so vLLM gives the rest of the context. The step scorer asks for 20000, more than the 16384-token context. | Otherwise vLLM rejects every step-scoring call with HTTP 400. |
| | The same: on an HTTP 400 context-length error the call is retried at once without `max_tokens`. | Keeps a long prompt from losing an LLM call. |
| | `JITRL_EMBED_BASE_URL` set: embeddings come from that server, model `JITRL_EMBED_MODEL`, not the OpenAI API (`text-embedding-ada-002`). | There is no API key. Qwen3-Embedding-8B is served by vLLM (`--task embed`, last-token pooling, normalized). |
| `src/cross_episode_memory.py` | The defaults of `vector_dim` / `embedding_model` are read from `JITRL_EMBED_DIM` / `JITRL_EMBED_MODEL`. | Qwen3-Embedding-8B vectors are 4096-d, not 1536-d. |

Nothing else changes: the prompts, the retrieval (faiss recall, then Jaccard re-ranking), the rewards, the exploration
and the score update are all upstream's.

The reward at each step is upstream's: the game's step reward, or the LLM step score where that reward is 0. That is the
intermediate reward the agent sees, unlike `tools/tgb.sh` jitrl, which sees no game reward.

## Settings (`tools/jitrl_jer.sh`)

- Games: library, zork1, zork3. Each game is its own process and memory, and the three run at once.
- 50 episodes × 50 steps (upstream defaults `--eval_runs 50 --env_step_limit 50`), `--seed 0` (episode i uses seed i).
- `--gamma 0.95` (upstream default 0.5; the user chose 0.95). `--top_actions 3`.
- `--llm_model qwen3-32b --eval_llm_model qwen3-32b`: actor, history summaries and step scorer.
- Upstream defaults for the rest:
  - `--llm_temperature 0.8`, `--confidence_mode verbalized`, `--use_valid_actions`
  - `--retrieval_top_k 10`, `--retrieval_threshold 0.95`, `--exploration_rate 0.65`, `--max_memory 30`
  - `--max_trajectory_window 5`, `--use_history_prompt`, `--no-update_guiding_prompt`
- Servers on a3090:
  - GPU 0,1 run `:8000` Qwen3-32B-AWQ (as `tools/start_vllm.sh`).
  - GPU 2 runs `:8002` Qwen3-Embedding-8B (revision 1d8ad4c, bf16, max-model-len 16384), in place of the second Qwen3-32B server.
  - Restore that server afterwards: stop the embedding server, then run `VLLM_PYTHON=/workspace/vllm_env/bin/python bash tools/start_vllm.sh`.
- Upstream keeps its memory in `runs/main/<game>/jitrl/qwen3-32b/` and reloads it when started again. A fresh run
  needs that folder moved away. There is no resume of a broken run.
