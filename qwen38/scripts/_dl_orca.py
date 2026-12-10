import subprocess, sys, os, time, json

BASE = "https://hf-mirror.com/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF/resolve/main/"
OUT = r"F:\models\qwen38-fn-uncensored-orca\IQ4_XS"
FILES = json.loads("[[\"Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00001-of-00003.gguf\",44766155936,\"28a99b125cb905fc3bdc06baf6266a56b0cbd1b27e833b9142acc2017b673704\"],[\"Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00002-of-00003.gguf\",44735995008,\"2a309e0b112fde96ba3bcba5a6b58cc05e5df7bb7fad5a990eaa51df335b0e43\"],[\"Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00003-of-00003.gguf\",7971004256,\"ebc43c58e2eaeba1d5bdf62c8cb1f0eac198c4dc01941f771921edeebf574bc3\"]]")
OUT_SHA = OUT + ".sha256.json"
open(OUT_SHA, "w").write(json.dumps(FILES, indent=1))

os.makedirs(OUT, exist_ok=True)
for name, size, sha in FILES:
    dst = os.path.join(OUT, name)
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        print("skip (complete)", name, flush=True)
        continue
    if not os.path.exists(dst):
        open(dst, "wb").close()
    cmd = [sys.executable, r"C:\src\qwen38\fetch_tail_chunks.py",
           BASE + name.replace("/", "%2F"), dst, str(size), "32", "16"]
    print("=== fetching", name, size, flush=True)
    t0 = time.time()
    r = subprocess.run(cmd)
    print("=== done", name, "rc=", r.returncode, "%.0fs" % (time.time() - t0), flush=True)
    if r.returncode != 0:
        sys.exit(1)
print("ALL DONE", flush=True)
