import json
import os
import shutil
import subprocess
import sys

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
vol = modal.Volume.from_name("qwen4-obliterated-models", create_if_missing=True)
app = modal.App("qwen4-fp8-prep")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("huggingface_hub>=0.26", "safetensors>=0.4", "numpy")
    .add_local_file(os.path.join(HERE, "convert_fp8.py"), "/root/convert_fp8.py", copy=True)
    .run_commands("echo patch-v2-broadcast-fix")
)


@app.function(image=image, cpu=16, memory=65536, volumes={"/mnt/models": vol},
              timeout=4 * 3600, retries=0, name="prepare_fp8")
def prepare_fp8():
    from huggingface_hub import snapshot_download

    src, dst, marker = "/mnt/models/src-fp8", "/mnt/models/fp8-ckpt", "/mnt/models/.fp8-done"
    if os.path.exists(marker) and os.path.exists(dst + "/config.json"):
        return {"status": "already-done", "marker": json.load(open(marker))}
    print("[fp8] downloading BF16 source ...", flush=True)
    snapshot_download("OBLITERATUS/Qwen4-35B-A3B-OBLITERATED", local_dir=src,
                      ignore_patterns=["gguf/**", "*.gguf"])
    print("[fp8] converting to FP8 ...", flush=True)
    subprocess.run([sys.executable, "/root/convert_fp8.py", src, dst], check=True)
    idx = json.load(open(dst + "/model.safetensors.index.json"))["weight_map"]
    missing = [f for f in set(idx.values()) if not os.path.exists(os.path.join(dst, f))]
    assert not missing, f"missing: {missing}"
    cfg = json.load(open(dst + "/config.json"))
    assert cfg.get("quantization_config", {}).get("quant_method") == "fp8"
    total = sum(os.path.getsize(os.path.join(dst, f)) for f in set(idx.values()))
    stats = {"tensors": len(idx), "files": len(set(idx.values())), "bytes": total}
    json.dump(stats, open(marker, "w"))
    shutil.rmtree(src, ignore_errors=True)
    vol.commit()
    print("[fp8] done:", stats, flush=True)
    return {"status": "converted", **stats}


@app.function(image=image, cpu=16, memory=65536, volumes={"/mnt/models": vol}, timeout=3600, retries=0, name="patch_fp8")
def patch_fp8():
    """Dequantize in_proj_a/in_proj_b (output dim 32) back to BF16 via the image-baked converter."""
    print("[fp8-patch] starting (image-baked patch)", flush=True)
    subprocess.run([sys.executable, "/root/convert_fp8.py", "--patch", "/mnt/models/fp8-ckpt"], check=True)
    return {"status": "patched"}


@app.local_entrypoint()
def main():
    print(patch_fp8.remote())


@app.function(image=image, cpu=4, memory=8192, volumes={"/mnt/models": vol}, timeout=600, name="scan_fp8")
def scan_fp8():
    from safetensors import safe_open

    ckpt = "/mnt/models/fp8-ckpt"
    idx = json.load(open(ckpt + "/model.safetensors.index.json"))["weight_map"]
    bad = []
    for f in sorted(set(idx.values())):
        with safe_open(os.path.join(ckpt, f), "pt") as sf:
            keys = list(sf.keys())
            qset = {k[:-len(".weight_scale_inv")] for k in keys if k.endswith(".weight_scale_inv")}
            for k in keys:
                if k.endswith(".weight") and k[:-7] in qset:
                    s = sf.get_slice(k).get_shape()
                    if len(s) == 2 and (s[0] % 128 or s[1] % 128):
                        bad.append((k, s, f))
    return {"bad_count": len(bad), "bad": bad[:40]}
