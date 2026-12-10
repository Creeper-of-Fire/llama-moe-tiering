"""Probe which reasoning_effort values the running server's chat template accepts.

  python _effort_probe.py

A wrong value makes the jinja template raise, which turns every request into
HTTP 500, so the accepted set has to be measured, not guessed.
"""
import json
import urllib.error
import urllib.request

KEY = open(r"C:\src\qwen38\logs\api-key.txt").read().strip()
URL = "http://127.0.0.1:8080/v1/chat/completions"
VALUES = ["default", "low", "medium", "high", "xhigh", "minimal", "max", "none", "off"]

for v in VALUES:
    body = json.dumps({
        "model": "qwen38-flash-next",
        "messages": [{"role": "user", "content": "say ok"}],
        "max_tokens": 24,
        "temperature": 0.0,
        "reasoning_effort": v,
    }).encode("utf-8")
    req = urllib.request.Request(
        URL, data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.loads(r.read().decode("utf-8"))
        msg = (d.get("choices") or [{}])[0].get("message") or {}
        print("%-8s HTTP 200  content=%r reasoning=%r"
              % (v, (msg.get("content") or "")[:40], (msg.get("reasoning_content") or "")[:40]))
    except urllib.error.HTTPError as e:
        body_txt = e.read().decode("utf-8", "replace")[:220]
        print("%-8s HTTP %d  %s" % (v, e.code, body_txt.replace("\n", " ")))
    except Exception as e:
        print("%-8s ERROR %s" % (v, e))
