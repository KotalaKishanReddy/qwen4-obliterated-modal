"""Convert BF16 OBLITERATUS/Qwen4-35B-A3B-OBLITERATED to a standard FP8 checkpoint (vLLM HF format):
block-wise FP8 (128x128, weight_scale_inv) for Linear weights, per-expert FP8 for routed experts,
n-gram table FP8 with one global scale, embed/lm_head/vision/MTP kept BF16. This matches the scheme
Modal Endpoints' Qwen4 recipe validates custom checkpoints against (fp8)."""
import argparse, glob, json, os, re, shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

if "--patch" in sys.argv:  # dequantize in_proj_a/b back to BF16 in an existing FP8 checkpoint dir
    ckpt = sys.argv[sys.argv.index("--patch") + 1]
    idx_path = os.path.join(ckpt, "model.safetensors.index.json")
    idx = json.load(open(idx_path)); wm = idx["weight_map"]
    layers = sorted({int(k.split(".")[3]) for k in wm if ".linear_attn.in_proj_a.weight" in k})
    wm = {k: v for k, v in wm.items()
          if not (((".in_proj_a." in k) or (".in_proj_b." in k)) and k.endswith(".weight_scale_inv"))}
    patched = 0
    for f in sorted(set(wm.values())):
        with safe_open(os.path.join(ckpt, f), "pt") as sf:
            keys = list(sf.keys())
            ab = [k for k in keys if (".in_proj_a." in k or ".in_proj_b." in k) and k.endswith(".weight")]
            if not ab or all(sf.get_tensor(k).dtype != torch.float8_e4m3fn for k in ab):
                continue
            out = {}
            for k in keys:
                is_ab = ".in_proj_a." in k or ".in_proj_b." in k
                if is_ab and k.endswith(".weight_scale_inv"):
                    wm.pop(k, None); continue
                t = sf.get_tensor(k)
                if is_ab and k.endswith(".weight") and t.dtype == torch.float8_e4m3fn:
                    s = sf.get_tensor(k[:-7] + ".weight_scale_inv").float()
                    full = s.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[: t.shape[0], : t.shape[1]]
                    out[k] = (t.float() * full).to(torch.bfloat16); patched += 1
                else:
                    out[k] = t
        save_file(out, os.path.join(ckpt, f + ".tmp"), metadata={"format": "pt"})
        os.replace(os.path.join(ckpt, f + ".tmp"), os.path.join(ckpt, f))
        print("patched shard", f, flush=True)
        del out
    json.dump({"metadata": {}, "weight_map": wm}, open(idx_path, "w"))
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    ncs = cfg["quantization_config"].setdefault("modules_to_not_convert", [])
    for i in layers:
        for m in ("in_proj_a", "in_proj_b"):
            name = f"model.language_model.layers.{i}.linear_attn.{m}"
            if name not in ncs: ncs.append(name)
    json.dump(cfg, open(os.path.join(ckpt, "config.json"), "w"), indent=2)
    print("PATCHED", patched, flush=True)
    sys.exit(0)

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
a = ap.parse_args()
BS = 128

def q_block(w):
    o, i = w.shape
    bo, bi = (o + BS - 1) // BS, (i + BS - 1) // BS
    wp = torch.zeros(bo * BS, bi * BS, dtype=torch.float32)
    wp[:o, :i] = w.float()
    b = wp.view(bo, BS, bi, BS)
    scale = (b.abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-12)
    q = (b / scale[:, None, :, None]).to(torch.float8_e4m3fn).view(bo * BS, bi * BS)[:o, :i].contiguous()
    return q, scale.to(torch.bfloat16)

EXPERT = re.compile(r"^(model\.language_model\.layers\.\d+\.mlp\.experts)\.(gate_up_proj|down_proj)$")

def excluded(k, t):
    if t.dim() < 2: return True
    if k.startswith("model.visual") or k.startswith("mtp."): return True
    if k in ("lm_head.weight", "model.language_model.embed_tokens.weight"): return True
    if "ngram_embedding" in k or "conv1d" in k or "hyper_connection" in k: return True
    if k.endswith(".mlp.gate.weight") or "shared_expert_gate" in k: return True
    return False

os.makedirs(a.dst, exist_ok=True)
idx = json.load(open(f"{a.src}/model.safetensors.index.json"))
wm = idx["weight_map"]; files = sorted(set(wm.values()))
# n-gram global FP8 scale (single weight_scale, RadixArk format)
amax = 0.0
for f in files:
    with safe_open(f"{a.src}/{f}", "pt") as sf:
        for k in sf.keys():
            if ".ple.ple_embedding.ngram_embedding.shard_" in k:
                amax = max(amax, sf.get_tensor(k).float().abs().max().item())
ngram_scale = torch.tensor([amax / 448.0], dtype=torch.float32) if amax > 0 else None
ngram_scale_done = False
print("ngram FP8 global scale:", None if ngram_scale is None else ngram_scale.item(), flush=True)

newmap = {}
for f in files:
    out = {}
    with safe_open(f"{a.src}/{f}", "pt") as sf:
        for k in sf.keys():
            t = sf.get_tensor(k)
            m = EXPERT.match(k)
            if ".ple.ple_embedding.ngram_embedding.shard_" in k and t.dtype == torch.bfloat16 and ngram_scale is not None:
                out[k] = (t.float() / ngram_scale).to(torch.float8_e4m3fn); newmap[k] = f
                if not ngram_scale_done:
                    sk = k.split(".shard_")[0] + ".weight_scale"
                    out[sk] = ngram_scale; newmap[sk] = f; ngram_scale_done = True
            elif m and t.dim() == 3:
                base, proj = m.group(1), m.group(2)
                for e in range(t.shape[0]):
                    if proj == "gate_up_proj":
                        half = t.shape[1] // 2
                        parts = {"gate_proj": t[e, :half], "up_proj": t[e, half:]}
                    else:
                        parts = {"down_proj": t[e]}
                    for pn, w in parts.items():
                        q, s = q_block(w)
                        b = f"{base}.{e}.{pn}"
                        out[b + ".weight"] = q; out[b + ".weight_scale_inv"] = s; newmap[b + ".weight"] = f; newmap[b + ".weight_scale_inv"] = f
                print("experts", base, flush=True)
            elif k.endswith(".weight") and not excluded(k, t):
                q, s = q_block(t)
                out[k] = q; out[k[:-7] + ".weight_scale_inv"] = s; newmap[k] = f; newmap[k[:-7] + ".weight_scale_inv"] = f
            else:
                out[k] = t; newmap[k] = f
    save_file(out, f"{a.dst}/{f}", metadata={"format": "pt"})
    print("wrote", f, len(out), flush=True)
    del out
json.dump({"metadata": {}, "weight_map": newmap}, open(f"{a.dst}/model.safetensors.index.json", "w"))
for p in glob.glob(f"{a.src}/*"):
    n = os.path.basename(p)
    if n.endswith(".safetensors") or n == "model.safetensors.index.json": continue
    if os.path.isdir(p): shutil.copytree(p, f"{a.dst}/{n}", dirs_exist_ok=True)
    else: shutil.copy(p, f"{a.dst}/{n}")
cfg = json.load(open(f"{a.dst}/config.json"))
layers = sorted({int(m.group(1)) for k in wm for m in [re.search(r"layers\.(\d+)\.", k)] if m})
not_convert = ["lm_head", "model.language_model.embed_tokens", "model.visual", "mtp",
               "model.language_model.hyper_connection_mixer"]
for i in layers:
    p = f"model.language_model.layers.{i}"
    not_convert += [f"{p}.linear_attn.conv1d", f"{p}.mlp.gate", f"{p}.mlp.shared_expert_gate",
                    f"{p}.attn_hyper_connection", f"{p}.mlp_hyper_connection"]
cfg["quantization_config"] = {
    "quant_method": "fp8", "activation_scheme": "dynamic",
    "weight_per_tensor": False, "act_per_tensor": False,
    "weight_block_size": [BS, BS], "modules_to_not_convert": not_convert,
}
json.dump(cfg, open(f"{a.dst}/config.json", "w"), indent=2)
print("fp8 conversion done; layers:", len(layers))
