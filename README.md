# Qwen4-35B-A3B OBLITERATED on Modal — relaunch guide

Serves `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` via a Modal **Dedicated Endpoint**
(SGLang recipe, custom FP8 weights). Endpoint created 2026-12-30, verified live.

## Bring it back (fastest path, ~10 min)

The FP8 checkpoint lives on Hugging Face (see repo link in the endpoint
create command below). No reconversion, no Modal Volume needed.

```bash
# 1. Proxy token (skip if you still have one allowed for env "main")
modal workspace proxy-tokens create --json   # save Modal-Key / Modal-Secret (shown once)
modal workspace proxy-tokens allow <wk-id> main

# 2. Create endpoint from the HF checkpoint (scale-to-zero, max 1 container)
modal endpoint create --name qwen4-obl \
  --model Qwen/Qwen4-35B-A3B \
  --custom-hf-repo KotalaKishanReddy/Qwen4-35B-A3B-OBLITERATED-FP8 \
  --min-containers 0 --max-containers 1 --scaledown-window 120

# 3. Wait for provisioning, then get URL + test
modal endpoint info qwen4-obl --json        # service_url when ready (~10 min first boot)
curl -H "Modal-Key: $TOKEN_ID" -H "Modal-Secret: $TOKEN_SECRET" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-obl","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}' \
  <service_url>/v1/chat/completions
```

Notes:
- Model name in requests: `qwen4-obl`. Context: 1M tokens.
- While scaled to zero the proxy returns immediate **503** (it does not queue) —
  retry for ~3–5 min after idle; startup p50 measured ~5 min.
- Cost: billed per second for GPU+CPU+RAM **only while running** (Modal picked a
  **B200**, $7.49/hr GPU). $0 while scaled to zero. Stop permanently with
  `modal endpoint stop qwen4-obl` (recreate anytime with the command above;
  checkpoint on HF persists either way).
- Bench (2026-12-30, B200, tiny prompts, 512tok streams): 1 stream 140 tok/s;
  48 → 4,197; 96 → 6,833; 128 → 7,969 tok/s aggregate.

## OpenCode setup

Add to `~/.config/opencode/opencode.json` (V2 `providers`):

```jsonc
"providers": {
  "modal-qwen4": {
    "name": "Modal (Qwen4 OBLITERATED)",
    "env": ["MODAL_PROXY_TOKEN"],
    "package": "@opencode/ai/providers/openai-compatible",
    "settings": {
      "baseURL": "https://<workspace>--ep-qwen4-obl-server.us-west.modal.direct/v1",
      "apiKey": "wk-<id>.ws-<secret>"   // combined proxy token as Bearer
    },
    "models": { "qwen4-obl": { "name": "Qwen4-35B-A3B OBLITERATED (Modal)" } }
  }
}
```

Then select `modal-qwen4/qwen4-obl` in OpenCode. (Bearer form verified working.)

## How the FP8 checkpoint was made

Modal's Qwen4 recipe requires custom checkpoints in **FP8** scheme (BF16 and
ModelOpt checkpoints are rejected at create time). `convert_fp8.py` converts the
BF16 source: block-wise FP8 (128×128, `weight_scale_inv`) for linears, per-expert
FP8 for routed experts, n-gram table FP8 with one global scale, embed/lm_head/
vision/MTP kept BF16. Critical detail: `linear_attn.in_proj_a/in_proj_b`
(output dim 32) must stay BF16 (listed in `modules_to_not_convert`) — SGLang
validates output dim divisible by the 128 block size.

`fp8_prep.py` ran the conversion on a Modal CPU function into a Volume
(112 GB download → 59.5 GB FP8). Re-running it is only needed if the HF
checkpoint is ever deleted.

## HyperQwen path (alternative, not the live endpoint)

`modal_app.py` + `convert_q4_bf16.py` convert the BF16 source to the HyperQwen
(NVFP4/int8) checkpoint format and serve it with HyperQwen's patched vLLM
(`MODE=conc`) on an RTX PRO 6000. Status 2026-12-30: checkpoint conversion
works (127,279 tensors, 42 GB in Modal Volume `qwen4-obliterated-models`), but
the SM120 first boot did not reach healthy within 30 min (compile/graph capture
with cold caches), so the live deployment uses Modal Endpoints instead.
Gotchas recorded in commit history / code comments: mount volumes at fresh
paths (`/mnt/...`, not dirs pre-created in the image), use `.spawn()` for
long calls (`.remote()` is cancelled ~2 min after client disconnect), and when
deployed function-body updates don't take effect, launch via `modal run`
(ephemeral app from current files) or bake logic into the image.
