import json, os, shutil, subprocess, sys
import torch
from safetensors.torch import save_file, load_file

ROOT = "/tmp/opencode/convtest"
shutil.rmtree(ROOT, ignore_errors=True)
src, dst = os.path.join(ROOT, "src"), os.path.join(ROOT, "out", "ckpt")
os.makedirs(src)
g = torch.Generator().manual_seed(0)
def rnd(*s): return (torch.randn(*s, generator=g) * 0.05).to(torch.bfloat16)
def norms(*s): return torch.ones(*s, dtype=torch.bfloat16)

main = {
    "model.language_model.embed_tokens.weight": rnd(256, 512),
    "lm_head.weight": rnd(256, 512),
    "model.language_model.layers.0.mlp.experts.gate_up_proj": rnd(4, 64, 128),
    "model.language_model.layers.0.mlp.experts.down_proj": rnd(4, 128, 32),
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": rnd(128, 256),
    "model.language_model.layers.0.self_attn.q_proj.weight": rnd(128, 256),
    "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": rnd(64, 128),
    "model.language_model.layers.0.input_layernorm.weight": norms(512),
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": rnd(1000, 128) * 8,
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": rnd(1000, 128) * 8,
    "model.visual.patch_embed.proj.weight": rnd(16, 16),
}
mtp = {
    "mtp.layers.0.mlp.experts.gate_up_proj": rnd(4, 64, 128),
    "mtp.layers.0.mlp.experts.down_proj": rnd(4, 128, 32),
    "mtp.fc_embedding.weight": rnd(128, 256),
}
save_file(main, f"{src}/model-00001-of-00002.safetensors", metadata={"format": "pt"})
save_file(mtp, f"{src}/model-mtp.safetensors", metadata={"format": "pt"})
wm = {k: "model-00001-of-00002.safetensors" for k in main}
wm.update({k: "model-mtp.safetensors" for k in mtp})
json.dump({"metadata": {}, "weight_map": wm}, open(f"{src}/model.safetensors.index.json", "w"))
json.dump({"architectures": ["Qwen4MoeForConditionalGeneration"]}, open(f"{src}/config.json", "w"))

here = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, os.path.join(here, "convert_q4_bf16.py"), src, dst,
                    "--mtp", "quant", "--lm-head", "int8", "--embed", "nvfp4", "--dense", "int8"],
                   capture_output=True, text=True)
print(r.stdout[-2000:]); print(r.stderr[-2000:], file=sys.stderr)
assert r.returncode == 0

cfg = json.load(open(f"{dst}/config.json")); qc = cfg["quantization_config"]
ql = qc["quantized_layers"]
E = "model.language_model.layers.0.mlp.experts"
assert ql[E] == {"quant_algo": "NVFP4", "group_size": 16}, ql.get(E)
NG = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
assert ql[NG]["quant_algo"] == "FP8", ql.get(NG)
assert os.path.exists(f"{dst}/hf_quant_config.json")
idx = json.load(open(f"{dst}/model.safetensors.index.json"))["weight_map"]

loaded = {}
for f in set(idx.values()):
    loaded.update(load_file(os.path.join(dst, f)))
gate = loaded[f"{E}.0.gate_proj.weight"]; up = loaded[f"{E}.0.up_proj.weight"]; down = loaded[f"{E}.0.down_proj.weight"]
assert gate.dtype == torch.uint8 and tuple(gate.shape) == (32, 64), (gate.dtype, gate.shape)
assert tuple(down.shape) == (128, 16)
assert loaded[f"{E}.0.gate_proj.weight_scale"].dtype == torch.float8_e4m3fn
assert torch.equal(loaded[f"{E}.0.gate_proj.weight_scale_2"], loaded[f"{E}.0.up_proj.weight_scale_2"]), "shared scale_2"
assert "model.visual.patch_embed.proj.weight" not in idx, "vision should be dropped"
assert loaded[f"{E}.0.gate_proj.input_scale"].item() == 1.0

# n-gram: FP8 + one global scale; dequantized values close to source
assert f"{NG}.weight_scale" in idx and f"{NG}.shard_0.weight" in idx
scale = loaded[f"{NG}.weight_scale"].item()
orig = main[f"{NG}.shard_0.weight"].float()
recon = loaded[f"{NG}.shard_0.weight"].float() * scale
err = (orig - recon).abs().max().item()
tol = scale * 448 * 0.07  # e4m3 relative step ~6.25% at worst; global amax = scale*448
print(f"ngram scale={scale:.6f} max_err={err:.4f} tol={tol:.4f}")
assert err < tol, (err, tol)
assert loaded["lm_head.weight"].dtype == torch.int8
assert "mtp.layers.0.mlp.experts.0.gate_proj.weight" in idx
print("ALL OK; output files:", sorted(os.listdir(dst)))
