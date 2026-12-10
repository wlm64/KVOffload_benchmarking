#!/usr/bin/env python3
"""Send the exact shared prefix once before starting measurements."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--base-url', required=True)
p.add_argument('--model', required=True)
p.add_argument('--prefix', type=Path, required=True)
p.add_argument('--expected-tokens', type=int, required=True)
p.add_argument('--add-special-tokens', type=int, choices=(0,1), default=1)
p.add_argument('--timeout', type=float, default=600)
a = p.parse_args()
payload = dict(model=a.model, prompt=a.prefix.read_text(encoding='utf-8'),
               max_tokens=1, temperature=0, add_special_tokens=bool(a.add_special_tokens))
req = Request(a.base_url.rstrip('/') + '/v1/completions',
              data=json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
with urlopen(req, timeout=a.timeout) as response:
    result = json.load(response)
actual = result.get('usage', {}).get('prompt_tokens')
if actual != a.expected_tokens:
    raise SystemExit(f'Prefix token mismatch: expected {a.expected_tokens}, server reported {actual}')
print(f'Primed {actual} prefix tokens (server-confirmed length).')
