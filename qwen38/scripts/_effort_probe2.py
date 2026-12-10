"""Compare thinking behaviour for the effort values that do not error out.

  python _effort_probe2.py

'none' is the only candidate for an 'off' level, so it has to be checked with
enough output budget to tell "thinking disabled" from "thinking ate the tokens".
"""
import json
import urllib.error
import urllib.request

KEY = open(r"C:\src\qwen38\logs\api-key.txt").read().strip()
URL = "http://127.0.0.1:8080/v1/chat/completions"
CASES = [("none", 400), ("low", 400), ("high", 400), ("no-param", 400)]

for v, mt in CASES:
    payload = {
        "model": "qwen38-flash-next",
        "messages": [{"role": "user", "content": "What is 17*23? Answer with the number only."}],
        "max_tokens": mt,
        "temperature": 0.0,
    }
    if v != "no-param":
        payload["reasoning_effort"] = v
    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.loads(r.read().decode("utf-8"))
        msg = (d.get("choices") or [{}])[0].get("message") or {}
        t = d.get("timings") or {}
        print("%-9s HTTP 200  reasoning_len=%d content=%r"
              % (v, len(msg.get("reasoning_content") or ""), (msg.get("content") or "")[:60]))
        print("          predicted_n=%s  prompt_ms=%s" % (t.get("predicted_n"), t.get("prompt_ms")))
    except urllib.error.HTTPError as e:
        print("%-9s HTTP %d %s" % (v, e.code, e.read().decode("utf-8", "replace")[:160]))
