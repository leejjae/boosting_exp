"""Sanity check of the vLLM servers: model name, a short completion, top-20 logprobs (label scoring needs them),
and with --long a ~8k-token page-like prompt whose label logprobs must be finite (fp16 overflow check: newer vLLM
versions in fp16 return inf/NaN or HTTP 400 "Out of range float values" on long WebArena pages).

  .venv/bin/python tools/check_llm.py                      # :8000 and :8002 (3090 servers)
  .venv/bin/python tools/check_llm.py --ports 8000 --long  # s5090 (one server)
"""
import argparse
import math

from openai import OpenAI

p = argparse.ArgumentParser()
p.add_argument('--ports', default='8000,8002')
p.add_argument('--long', action='store_true')
a = p.parse_args()
X = dict(chat_template_kwargs=dict(enable_thinking=False))
for port in [int(x) for x in a.ports.split(',')]:
    c = OpenAI(base_url=f'http://localhost:{port}/v1', api_key='EMPTY', timeout=300)
    models = [m.id for m in c.models.list().data]
    r = c.chat.completions.create(model='qwen3-32b', messages=[dict(role='user', content='Answer with one digit: 2+2=')],
                                  temperature=0, max_tokens=5, logprobs=True, top_logprobs=20, extra_body=X)
    top = r.choices[0].logprobs.content[0].top_logprobs
    print(f':{port} models={models} answer={r.choices[0].message.content!r} top_logprobs={len(top)}')
    assert models == ['qwen3-32b'] and len(top) == 20, 'unexpected server setup'
    if a.long:
        rows = '\n'.join(f"[{100 + i}] row 'Order #{1000 + i}' Status: Complete, Total ${i * 3.7:.2f}, "
                         f"Customer 'Customer {i}', Date Nov {1 + i % 28}, 2022" for i in range(320))
        prompt = (f"# Page\nRootWebArea 'Orders'\n{rows}\n\n# Candidate actions\n1. click('101')\n2. click('205')\n"
                  "3. scroll(0, 300)\n\nWhich candidate is the best next action? Answer with the candidate number only (1, 2, 3).")
        r = c.chat.completions.create(model='qwen3-32b', messages=[dict(role='user', content=prompt)], temperature=0,
                                      max_tokens=1, logprobs=True, top_logprobs=20, extra_body=X)
        lp = [t.logprob for t in r.choices[0].logprobs.content[0].top_logprobs]
        print(f':{port} long prompt: {r.usage.prompt_tokens} tokens, top logprob {max(lp):.3f}')
        assert r.usage.prompt_tokens > 6000 and all(math.isfinite(x) for x in lp), 'non-finite logprobs on a long prompt'
print('LLM servers OK')
