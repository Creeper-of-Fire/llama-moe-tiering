"""End-to-end image modality check against the local llama-server.

Generates a synthetic image with unambiguous colours/shapes, sends it as an
OpenAI-style image_url data URL and prints the model's answer plus the server
side timings.

  python vision_probe.py [model-id]
"""
import base64
import io
import json
import sys
import urllib.error
import urllib.request

from PIL import Image, ImageDraw

key = open(r"C:\src\qwen38\logs\api-key.txt").read().strip()
url = "http://127.0.0.1:8080/v1/chat/completions"
model = sys.argv[1] if len(sys.argv) > 1 else "qwen38-flash-next"
max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 160

# a deliberately unambiguous picture: yellow background, big red circle, blue bar
img = Image.new("RGB", (640, 640), (250, 210, 40))
d = ImageDraw.Draw(img)
d.ellipse((120, 120, 520, 520), fill=(220, 30, 30))
d.rectangle((0, 560, 640, 640), fill=(30, 60, 220))
buf = io.BytesIO()
img.save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode()
print("image: %d bytes png, %d b64 chars" % (len(buf.getvalue()), len(b64)))

payload = {
    "model": model,
    "max_tokens": max_tokens,
    "temperature": 0,
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this image in one sentence: what shapes and colours do you see?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
        ],
    }],
}
req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                             headers={"Content-Type": "application/json",
                                      "Authorization": "Bearer " + key})
try:
    with urllib.request.urlopen(req, timeout=600) as r:
        o = json.load(r)
except urllib.error.HTTPError as e:
    print("HTTP %s" % e.code)
    print(e.read().decode("utf-8", "replace")[:2000])
    sys.exit(1)

msg = o["choices"][0]["message"]
print("--- content ---")
print((msg.get("content") or "").strip())
if msg.get("reasoning_content"):
    print("--- reasoning (truncated) ---")
    print(" ".join(msg["reasoning_content"].split())[:400])
t = o.get("timings") or {}
print("--- timings ---")
print("prompt %s tok / %.1f ms, predicted %.1f ms, cache_n %s"
      % (t.get("prompt_n"), t.get("prompt_ms", 0), t.get("predicted_ms", 0), t.get("cache_n")))
