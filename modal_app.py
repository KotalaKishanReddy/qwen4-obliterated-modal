# Modal deployment: OBLITERATUS/Qwen4-35B-A3B-OBLITERATED converted to the HyperQwen (qwen4/) checkpoint
# format, served MODE=conc on one RTX PRO 6000 behind an API-key-protected OpenAI-compatible endpoint.
# CPU prep (download + convert into a Volume) is a separate CPU-only function; the GPU class scales to
# zero (120 s), max 1 container. Spend guardrail: stop and report if cumulative spend would exceed ~$15.
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import urllib.error

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
HYPER = os.path.join(HERE, "HyperQwen")
APP_NAME = "qwen4-obliterated"
SRC_REPO = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"
CKPT = "/mnt/models/q4-obliterated-v2m"

vol = modal.Volume.from_name("qwen4-obliterated-models", create_if_missing=True)
cache_vol = modal.Volume.from_name("qwen4-compile-cache", create_if_missing=True)

app = modal.App(APP_NAME)

# ---------- CPU prep: download BF16 source into the Volume and convert (no GPU) ----------
prep_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("huggingface_hub>=0.26", "safetensors>=0.4", "numpy")
    .add_local_file(os.path.join(HERE, "convert_q4_bf16.py"), "/root/convert_q4_bf16.py")
    .add_local_file(os.path.join(HERE, "template_quant_config.json"), "/root/template_quant_config.json")
    .add_local_file(os.path.join(HERE, "template_hf_quant_config.json"), "/root/template_hf_quant_config.json")
)


@app.function(image=prep_image, cpu=16, memory=65536, volumes={"/models": vol},
              timeout=4 * 3600, retries=0, name="prepare")
def prepare():
    from huggingface_hub import snapshot_download

    src, dst, marker = "/models/src", CKPT, "/models/.prep-done"
    if os.path.exists(marker) and os.path.exists(dst + "/config.json"):
        return {"status": "already-done", "marker": json.load(open(marker))}
    print(f"[prep] downloading {SRC_REPO} (BF16, ~112 GB) into {src} ...", flush=True)
    snapshot_download(SRC_REPO, local_dir=src, ignore_patterns=["gguf/**", "*.gguf"])
    print("[prep] download complete; converting (ext. convert_q4.py) ...", flush=True)
    subprocess.run([sys.executable, "/root/convert_q4_bf16.py", src, dst,
                    "--mtp", "quant", "--lm-head", "int8", "--embed", "nvfp4", "--dense", "int8"],
                   check=True)
    idx = json.load(open(dst + "/model.safetensors.index.json"))["weight_map"]
    missing = [f for f in set(idx.values()) if not os.path.exists(os.path.join(dst, f))]
    assert not missing, f"missing output files: {missing}"
    cfg = json.load(open(dst + "/config.json"))
    assert "quantization_config" in cfg, "no quantization_config in converted config"
    total = sum(os.path.getsize(os.path.join(dst, f)) for f in set(idx.values()))
    stats = {"tensors": len(idx), "files": len(set(idx.values())), "bytes": total,
             "qlayers": len(cfg["quantization_config"].get("quantized_layers", {}))}
    json.dump(stats, open(marker, "w"))
    shutil.rmtree(src, ignore_errors=True)        # free the 112 GB BF16 source
    shutil.rmtree("/models/_shared", ignore_errors=True)  # dst/ple-ngram.safetensors holds the table
    vol.commit()
    print("[prep] done:", stats, flush=True)
    return {"status": "converted", **stats}


# ---------- GPU serving: HyperQwen's own Dockerfile image, MODE=conc ----------
serve_image = (modal.Image.from_dockerfile(os.path.join(HYPER, "qwen4", "Dockerfile"), context_dir=HYPER)
               .pip_install("fastapi", "uvicorn", "httpx"))  # for the proxy running in Modal's worker python


def _health_up():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


@app.cls(image=serve_image, gpu="RTX-PRO-6000", cpu=8, memory=65536,
         volumes={"/mnt/models": vol, "/mnt/cache": cache_vol},
         secrets=[modal.Secret.from_name("qwen4-api-key")],
         env={"HQ_SEQS": "128", "HQ_KVM": "16000000000", "HQ_PLAIN_VLLM": "0"},
         max_containers=1, scaledown_window=120, min_containers=0, timeout=3600)
class Server:
    @modal.enter()
    def _init(self):
        self._proc = None
        self._lock = threading.Lock()

    def _ensure(self):
        """Start HyperQwen serve.sh (MODE=conc) on 127.0.0.1:8000 once; wait for /health."""
        if self._proc is not None and self._proc.poll() is None and _health_up():
            return 0.0
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and _health_up():
                return 0.0
            t0 = time.time()
            env = dict(os.environ)
            env.update(MODE="conc", MODEL=CKPT, PORT="8000",
                       SEQS=env.get("HQ_SEQS", "128"), KVM=env.get("HQ_KVM", "16000000000"),
                       HOME="/mnt/cache", HF_HUB_OFFLINE="1", VENV="/app/venv",
                       PATH="/app/venv/bin:" + env.get("PATH", ""))
            env.pop("VLLM_API_KEY", None)  # vLLM is localhost-only here; the proxy enforces the key
            log = open("/mnt/cache/vllm.log", "ab")
            if env.get("HQ_PLAIN_VLLM") == "1":
                # Fallback: plain vLLM serve in the same patched image, eager (no graph capture at boot).
                cmd = ["/app/venv/bin/vllm", "serve", CKPT, "--served-model-name", "qwen4",
                       "--trust-remote-code", "--language-model-only", "--reasoning-parser", "qwen4",
                       "--enable-auto-tool-choice", "--tool-call-parser", "qwen4",
                       "--host", "127.0.0.1", "--port", "8000", "--max-model-len", "2048",
                       "--max-num-seqs", "96", "--kv-cache-dtype", "fp8",
                       "--mamba-ssm-cache-dtype", "bfloat16", "--moe-backend", "marlin",
                       "--gpu-memory-utilization", "0.92", "--enforce-eager"]
            else:
                cmd = ["bash", "/app/qwen4/serve.sh"]
            self._proc = subprocess.Popen(cmd, cwd="/app", env=env,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while time.time() - t0 < 1800:
                if _health_up():
                    print(f"[server] vLLM healthy after {time.time()-t0:.0f}s", flush=True)
                    return time.time() - t0
                if self._proc.poll() is not None:
                    tail = open("/mnt/cache/vllm.log", "rb").read()[-4000:].decode("utf-8", "replace")
                    raise RuntimeError(f"vLLM exited rc={self._proc.returncode}:\n{tail}")
                time.sleep(5)
            tail = open("/mnt/cache/vllm.log", "rb").read()[-4000:].decode("utf-8", "replace")
            raise RuntimeError(f"vLLM not healthy after 1800s:\n{tail}")

    def _chat(self, prompt, max_tokens=80):
        body = json.dumps({"model": "qwen4", "max_tokens": max_tokens, "temperature": 0,
                           "messages": [{"role": "user", "content": prompt}],
                           "chat_template_kwargs": {"enable_thinking": False}}).encode()
        req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]

    @modal.method()
    def bench(self, secs: int = 75):
        boot_s = self._ensure()
        questions = ["What is the capital of France? Answer in one sentence.",
                     "What is 17 * 6? Answer with just the number.",
                     "Write a haiku about autumn leaves."]
        texts = [self._chat(q) for q in questions]
        if any(not t.strip() or len(set(t.strip())) < 5 for t in texts):
            raise RuntimeError(f"sanity check failed (garbage output?): {texts!r}")
        runs = []
        for n in (48, 96, 128):
            cp = subprocess.run(["/app/venv/bin/python", "/app/qwen4/bench/sustain2.py", str(n), str(secs)],
                                capture_output=True, text=True, timeout=secs + 900,
                                env={**os.environ, "PORT": "8000"})
            line = cp.stdout.strip().splitlines()[-1] if cp.stdout.strip() else ""
            m = re.search(r"sustained ([\d.]+) tok/s", line)
            if not m:
                raise RuntimeError(f"sustain2 N={n} failed rc={cp.returncode}:\n{cp.stdout}\n{cp.stderr}")
            runs.append({"streams": n, "tok_s": float(m.group(1)), "line": line})
            print(f"[bench] {line}", flush=True)
        return {"boot_s": boot_s, "sanity": texts, "runs": runs}

    @modal.web_server(8080, startup_timeout=60)
    def web(self):
        import asyncio

        import httpx
        import uvicorn
        from fastapi import FastAPI, Request
        from fastapi.responses import JSONResponse, StreamingResponse

        key = os.environ.get("VLLM_API_KEY", "")
        api = FastAPI()

        @api.get("/healthz")
        def healthz():
            return {"ok": True, "vllm_up": _health_up()}

        @api.api_route("/{path:path}", methods=["GET", "POST"])
        async def proxy(path: str, request: Request):
            if key and request.headers.get("authorization") != f"Bearer {key}" \
                    and request.headers.get("x-api-key") != key:
                return JSONResponse({"error": {"message": "invalid or missing API key"}}, status_code=401)
            await asyncio.to_thread(self._ensure)
            body = await request.body() if request.method == "POST" else b""
            client = httpx.AsyncClient(timeout=3600)
            upstream = client.build_request(request.method, f"http://127.0.0.1:8000/{path}",
                                            content=body or None,
                                            headers={"Content-Type": "application/json"})
            r = await client.send(upstream, stream=True)
            return StreamingResponse(r.aiter_bytes(), status_code=r.status_code,
                                     media_type=r.headers.get("content-type", "application/json"))

        uvicorn.run(api, host="0.0.0.0", port=8080)


@app.local_entrypoint()
def main(cmd: str = "bench", secs: int = 75):
    if cmd == "prepare":
        print(json.dumps(prepare.remote(), indent=2))
    elif cmd == "bench":
        print(json.dumps(Server().bench.remote(secs=secs), indent=2))
    elif cmd == "url":
        print(Server.web.get_web_url())
    else:
        raise SystemExit(f"unknown cmd {cmd!r} (prepare|bench|url)")
