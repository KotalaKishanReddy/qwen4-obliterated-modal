import json, os, shutil, subprocess, sys
import torch
from safetensors.torch import save_file, load_file

ROOT = "/tmp/opencode/convtest8"
shutil.rmtree(ROOT, ignore_errors=True)
src, dst = os.path.join(ROOT, "src"), os.path.join(ROOT, "out")
os.makedirs(src)
g = torch.Generator().manual_seed(0)
def rnd(*s): return (torch.randn(*s, generator=g) * 0.05).to(torch.bfloat16)

main = {
    "model.language_model.embed_tokens.weight": rnd(256, 512),
    "lm_head.weight": rnd(256, 512),
    "model.language_model.layers.0.mlp.experts.gate_up_proj": rnd(4, 256, 512),
    "model.language_model.layers.0.mlp.experts.down_proj": rnd(4, 512, 128),
    "model.language_model.layers.0.self_attn.q_proj.weight": rnd(256, 512),
    "model.language_model.layers.0.mlp.gate.weight": rnd(256, 512),
    "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": rnd(128, 512),
    "model.language_model.layers.0.input_layernorm.weight": torch.ones(512, dtype=torch.bfloat16),
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": rnd(1000, 128) * 8,
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.offsets": torch.arange(4),
    "model.visual.patch_embed.proj.weight": rnd(16, 16),
}
mtp = {"mtp.layers.0.self_attn.q_proj.weight": rnd(128, 256)}
save_file(main, f"{src}/model-00001-of-00002.safetensors", metadata={"format": "pt"})
save_file(mtp, f"{src}/model-mtp.safetensors", metadata={"format": "pt"})
wm = {k: "model-00001-of-00002.safetensors" for k in main}; wm.update({k: "model-mtp.safetensors" for k in mtp})
json.dump({"metadata": {}, "weight_map": wm}, open(f"{src}/model.safetensors.index.json", "w"))
json.dump({"architectures": ["Qwen4MoeForConditionalGeneration"]}, open(f"{src}/config.json", "w"))

here = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, os.path.join(here, "convert_fp8.py"), src, dst], capture_output=True, text=True)
print(r.stdout[-1500:]); print(r.stderr[-1500:], file=sys.stderr)
assert r.returncode == 0

cfg = json.load(open(f"{dst}/config.json")); qc = cfg["quantization_config"]
assert qc["quant_method"] == "fp8" and qc["weight_block_size"] == [128, 128]
idx = json.load(open(f"{dst}/model.safetensors.index.json"))["weight_map"]
loaded = {}
for f in set(idx.values()): loaded.update(load_file(os.path.join(dst, f)))
E = "model.language_model.layers.0.mlp.experts"
assert loaded[f"{E}.0.gate_proj.weight"].dtype == torch.float8_e4m3fn
assert tuple(loaded[f"{E}.0.gate_proj.weight_scale_inv"].shape) == (1, 4)  # [128/128, 512/128]
assert tuple(loaded[f"{E}.0.down_proj.weight_scale_inv"].shape) == (4, 1)
Q = "model.language_model.layers.0.self_attn.q_proj"
assert loaded[Q + ".weight"].dtype == torch.float8_e4m3fn
assert tuple(loaded[Q + ".weight_scale_inv"].shape) == (2, 4)
# dequant approx check on q_proj
orig = main[Q + ".weight"].float()
recon = loaded[Q + ".weight"].float() * loaded[Q + ".weight_scale_inv"].float().repeat_interleave(128, 0).repeat_interleave(128, 1)[:256, :512]
assert (orig - recon).abs().max().item() < orig.abs().max().item() * 0.07
# excluded stay BF16
assert loaded["model.language_model.embed_tokens.weight"].dtype == torch.bfloat16
assert loaded["model.language_model.layers.0.mlp.gate.weight"].dtype == torch.bfloat16
assert loaded["model.visual.patch_embed.proj.weight"].dtype == torch.bfloat16
assert loaded["mtp.layers.0.self_attn.q_proj.weight"].dtype == torch.bfloat16
# ngram FP8 + global scale
NG = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
assert loaded[f"{NG}.shard_0.weight"].dtype == torch.float8_e4m3fn
assert tuple(loaded[f"{NG}.weight_scale"].shape) == (1,)
print("ALL FP8 OK")
