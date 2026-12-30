import json
import time
import urllib.request
import urllib.error

tok = open("/home/kotalakishanreddy/.config/opencode/modal-proxy-token.txt").read().strip()
url = "https://kishan04586--ep-qwen4-obl-server.us-west.modal.direct/v1/chat/completions"
body = json.dumps({"model": "qwen4-obl", "max_tokens": 1, "temperature": 0,
                   "messages": [{"role": "user", "content": "ping"}]}).encode()


def ping():
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {tok}"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception as e:
        return type(e).__name__


print(f"[{time.strftime('%H:%M:%S')}] keepalive starting, waking endpoint...", flush=True)
for i in range(40):
    s = ping()
    print(f"[{time.strftime('%H:%M:%S')}] wake try {i}: {s}", flush=True)
    if s == 200:
        break
    time.sleep(15)
while True:
    s = ping()
    print(f"[{time.strftime('%H:%M:%S')}] ping: {s}", flush=True)
    time.sleep(60)
