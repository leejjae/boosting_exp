import time
from typing import Mapping
import openai
from openai import OpenAI
import tiktoken
import os
import json
from dotenv import load_dotenv

# Force reload from .env file, overriding system environment variables
load_dotenv(override=True)
encoding = tiktoken.get_encoding("cl100k_base")

# [boosting_exp patch] local vLLM instead of OpenRouter / the OpenAI embedding API (experiments/jitrl_jericho/PATCHES.md).
# Unset -> upstream behaviour.
LOCAL_LLM_BASE_URL = os.getenv("JITRL_LLM_BASE_URL")        # e.g. http://localhost:8000/v1 (Qwen3-32B-AWQ)
LOCAL_EMBED_BASE_URL = os.getenv("JITRL_EMBED_BASE_URL")    # e.g. http://localhost:8002/v1 (Qwen3-Embedding-8B)
LOCAL_MAX_TOKENS_CAP = int(os.getenv("JITRL_MAX_TOKENS_CAP", "4096"))


def _local_chat_kwargs(kwargs):
    """Qwen3 without thinking (as every other run of this repository); a max_tokens above the cap (the step scorer asks
    for 20000, more than the 16384-token context of the server) is left out, so vLLM gives the rest of the context."""
    body = dict(kwargs.pop("extra_body", None) or {})
    body.setdefault("chat_template_kwargs", {"enable_thinking": False})
    kwargs["extra_body"] = body
    if kwargs.get("max_tokens") and kwargs["max_tokens"] > LOCAL_MAX_TOKENS_CAP:
        kwargs.pop("max_tokens")
    return kwargs


def chat_completion_with_retries(model: str, sys_prompt: str, prompt: str, max_retries: int = 5, retry_interval_sec: int = 20, top_logprobs=0, response_format=None, **kwargs) -> Mapping:

    if LOCAL_LLM_BASE_URL:
        client = OpenAI(api_key="EMPTY", base_url=LOCAL_LLM_BASE_URL, timeout=1800)
        kwargs = _local_chat_kwargs(kwargs)
    else:
        api_key = os.getenv("OPENAI_API_KEY")
        client = OpenAI(api_key=api_key,
                        base_url="https://openrouter.ai/api/v1")

    for n_attempts_remaining in range(max_retries, 0, -1):
        try:
            create_params = {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                ],
                **kwargs
            }

            if top_logprobs > 0:
                create_params["logprobs"] = True
                create_params["top_logprobs"] = top_logprobs

            if response_format:
                create_params["response_format"] = response_format
            
            res = client.chat.completions.create(**create_params)

            return res

        except openai.BadRequestError as e:
            # [boosting_exp patch] prompt + max_tokens over the context: retry at once without max_tokens
            if LOCAL_LLM_BASE_URL and "max_tokens" in kwargs and "context" in str(e).lower():
                print(f"[patch] {str(e)[:200]} -> retry without max_tokens", flush=True)
                kwargs.pop("max_tokens")
                continue
            print(e)
            print(f"Hit openai.error exception. Waiting {retry_interval_sec} seconds for retry... ({n_attempts_remaining - 1} attempts remaining)", flush=True)
            time.sleep(retry_interval_sec)
        except (
            openai.RateLimitError,
            openai.APIError,
            openai.OpenAIError,
            json.JSONDecodeError,
            ) as e:
            print(e)
            print(f"Hit openai.error exception. Waiting {retry_interval_sec} seconds for retry... ({n_attempts_remaining - 1} attempts remaining)", flush=True)
            time.sleep(retry_interval_sec)
    return {}
def truncate_text(text, max_tokens):
    tokens = encoding.encode(text)
    if len(tokens) > max_tokens:
        print(f"WARNING: Maximum token length exceeded ({len(tokens)} > {max_tokens})")
        tokens = tokens[:max_tokens]
        text = encoding.decode(tokens)
    return text

def claude_completion_with_retries(model: str, sys_prompt: str, prompt: str, max_retries: int = 5, retry_interval_sec: int = 20, **kwargs) -> str:
    """
    Call Claude model through OpenRouter with retries.
    Returns the text content directly (for non-JSON responses).

    Args:
        model: Claude model name (e.g., "anthropic/claude-3.5-sonnet")
        sys_prompt: System prompt
        prompt: User prompt
        max_retries: Maximum retry attempts
        retry_interval_sec: Seconds between retries
        **kwargs: Additional parameters (temperature, max_tokens, etc.)

    Returns:
        str: Response text content, or empty string if failed
    """
    api_key = os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")

    for n_attempts_remaining in range(max_retries, 0, -1):
        try:
            create_params = {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                ],
                **kwargs
            }

            res = client.chat.completions.create(**create_params)

            if res and hasattr(res, 'choices') and res.choices:
                return res.choices[0].message.content.strip()
            else:
                print("[Warning] No valid response from Claude")
                return ""

        except (
            openai.RateLimitError,
            openai.APIError,
            openai.OpenAIError,
            json.JSONDecodeError,
        ) as e:
            print(f"Claude API error: {e}")
            print(f"Waiting {retry_interval_sec} seconds for retry... ({n_attempts_remaining - 1} attempts remaining)", flush=True)
            time.sleep(retry_interval_sec)

    print("Failed to get Claude response after all retries")
    return ""

def get_embedding_with_retries(text: str, model: str = "text-embedding-ada-002", max_retries: int = 5, retry_interval_sec: int = 20, max_tokens: int = 8000):
    """
    Get text embedding using OpenAI API with retries.

    Args:
        text: Text to embed
        model: OpenAI embedding model to use (default: text-embedding-ada-002)
        max_retries: Maximum number of retry attempts
        retry_interval_sec: Seconds to wait between retries
        max_tokens: Maximum number of tokens (text will be truncated if exceeded)

    Returns:
        numpy array of embedding vector, or None if failed
    """
    import numpy as np

    # Truncate text if too long
    text = truncate_text(text, max_tokens)

    if LOCAL_EMBED_BASE_URL:
        # [boosting_exp patch] local vLLM embedding server; the model name comes from JITRL_EMBED_MODEL
        client = OpenAI(api_key="EMPTY", base_url=LOCAL_EMBED_BASE_URL, timeout=600)
    else:
        # Use OPENAI_API_KEY2 for direct OpenAI embedding API (not OpenRouter)
        api_key = os.getenv("OPENAI_API_KEY2")
        if not api_key:
            print("Warning: OPENAI_API_KEY2 not found in environment variables (required for embeddings)")
            return None

        # Use direct OpenAI API (not through openrouter)
        client = OpenAI(api_key=api_key)

    for n_attempts_remaining in range(max_retries, 0, -1):
        try:
            response = client.embeddings.create(
                model=model,
                input=text
            )

            # Extract embedding vector
            embedding = np.array(response.data[0].embedding, dtype=np.float32)

            # Normalize for cosine similarity
            embedding = embedding / np.linalg.norm(embedding)

            return embedding

        except (
            openai.RateLimitError,
            openai.APIError,
            openai.OpenAIError,
        ) as e:
            print(f"OpenAI embedding error: {e}")
            print(f"Waiting {retry_interval_sec} seconds for retry... ({n_attempts_remaining - 1} attempts remaining)", flush=True)
            time.sleep(retry_interval_sec)

    print("Failed to get embedding after all retries")
    return None

