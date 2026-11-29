"""Sanity check of both vLLM servers: model name, a short completion, and top-20 logprobs (label scoring needs them).

  .venv/bin/python tools/check_llm.py
"""
from openai import OpenAI

for port in (8000, 8002):
    c = OpenAI(base_url=f'http://localhost:{port}/v1', api_key='EMPTY', timeout=120)
    models = [m.id for m in c.models.list().data]
    r = c.chat.completions.create(model='qwen3-32b', messages=[dict(role='user', content='Answer with one digit: 2+2=')],
                                  temperature=0, max_tokens=5, logprobs=True, top_logprobs=20,
                                  extra_body=dict(chat_template_kwargs=dict(enable_thinking=False)))
    top = r.choices[0].logprobs.content[0].top_logprobs
    print(f':{port} models={models} answer={r.choices[0].message.content!r} top_logprobs={len(top)}')
    assert models == ['qwen3-32b'] and len(top) == 20, 'unexpected server setup'
print('LLM servers OK')
