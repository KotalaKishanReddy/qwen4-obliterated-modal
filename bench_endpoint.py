import json
import threading
import time
import urllib.request
import urllib.error

tok = open("/home/kotalakishanreddy/.config/opencode/modal-proxy-token.txt").read().strip()
BASE = "https://kishan04586--ep-qwen4-obl-server.us-west.modal.direct/v1"
H = {"Content-Type": "application/json", "Authorization": f"Bearer {tok}"}
TOPICS = ["a lighthouse", "the sea at night", "a city in winter", "an old library", "a train journey",
          "a mountain village", "a summer storm", "a market at dawn", "a forgotten garden", "a ship's captain"]


def post_chat(body, timeout=600):
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(), headers=H)
    return urllib.request.urlopen(req, timeout=timeout)


def wake():
    for i in range(40):
        try:
            with post_chat({"model": "qwen4-obl", "max_tokens": 8, "temperature": 0,
                            "messages": [{"role": "user", "content": "Say OK"}]}, timeout=60) as r:
                if r.status == 200:
                    print(f"[wake] warm after {i} tries", flush=True)
                    return True
        except Exception as e:
            print(f"[wake] try {i}: {type(e).__name__} {str(e)[:80]}", flush=True)
        time.sleep(15)
    return False


def models_info():
    try:
        req = urllib.request.Request(BASE + "/models", headers=H)
        with urllib.request.urlopen(req, timeout=60) as r:
            print("[models]", r.read().decode()[:1200], flush=True)
    except Exception as e:
        print("[models] ERR", type(e).__name__, str(e)[:200], flush=True)


def bench(n, dur=40, warmup=10, out=512):
    stamps = []
    ttfts = []
    lock = threading.Lock()
    t0 = time.time()
    t_end = t0 + dur

    def worker(wid):
        k = 0
        while time.time() < t_end:
            k += 1
            body = {"model": "qwen4-obl", "max_tokens": out, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                    "stream": True, "ignore_eos": True,
                    "stream_options": {"include_usage": True, "continuous_usage_stats": True},
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": f"Write a long vivid story about {TOPICS[wid % len(TOPICS)]} (variant {wid}-{k})."}]}
            prev = 0
            sent = time.time()
            try:
                with post_chat(body, timeout=900) as r:
                    for raw in r:
                        line = raw.decode(errors="ignore")
                        if line.startswith("data: {"):
                            try:
                                d = json.loads(line[6:])
                            except Exception:
                                continue
                            u = d.get("usage") or {}
                            c = u.get("completion_tokens")
                            if c:
                                now = time.time()
                                if prev == 0 and c > 0:
                                    with lock:
                                        ttfts.append(now - sent)
                                with lock:
                                    stamps.extend([now] * (c - prev))
                                prev = c
            except Exception as e:
                print(f"[bench n={n} w={wid}] err {type(e).__name__} {str(e)[:120]}", flush=True)
                time.sleep(2)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=dur + 60)
    w0, w1 = t0 + warmup, t_end
    cnt = sum(1 for t in stamps if w0 <= t <= w1)
    tt = sorted(x for x in ttfts)
    tps = cnt / (w1 - w0)
    print(f"RESULT n={n} tok_s={tps:.1f} per_stream={tps / n:.1f} tokens={cnt} window={w1-w0:.0f}s "
          f"ttft_p50={tt[len(tt)//2]*1000:.0f}ms requests={len(tt)}", flush=True)
    return tps


if __name__ == "__main__":
    print("[start]", time.strftime("%H:%M:%S"), flush=True)
    if not wake():
        print("FAILED TO WAKE")
        raise SystemExit(1)
    models_info()
    results = {}
    for n in (1, 48, 96, 128):
        results[n] = bench(n)
    print("SUMMARY", json.dumps(results), flush=True)
