"""One clean UTF-8 end-to-end request against the local server.

  python _live_check.py
"""
import json
import urllib.request

KEY = open(r"C:\src\qwen38\logs\api-key.txt").read().strip()
URL = "http://127.0.0.1:8080/v1/chat/completions"

Q = "用一句话说明你是谁。"
payload = {
    "model": "qwen38-flash-next",
    "messages": [{"role": "user", "content": Q}],
    "max_tokens": 400,
    "temperature": 0,
}
req = urllib.request.Request(
    URL, data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
with urllib.request.urlopen(req, timeout=300) as r:
    d = json.loads(r.read().decode("utf-8"))

msg = d["choices"][0]["message"]
t = d.get("timings") or {}
print("Q       :", Q)
print("content :", (msg.get("content") or "").strip())
print("reason  :", " ".join((msg.get("reasoning_content") or "").split())[:180])
print("timings : prompt_n=%s predicted_n=%s pps=%s" %
      (t.get("prompt_n"), t.get("predicted_n"),
       round(t.get("predicted_per_second") or 0, 2)))
