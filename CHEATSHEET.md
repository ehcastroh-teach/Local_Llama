# llama.cpp on NixOS — cheatsheet

Condensed reference. Full explanations in [README.md](README.md).

## Setup

```bash
# 1. Preflight
nvidia-smi                    # driver working?
df -h /                       # 20 GB+ free?
sudo nix-collect-garbage -d   # reclaim space if not

# 2. Drop modules into your config repo
#    nix/llama-cpp.nix
#    nix/huggingface-cli.nix

# 3. Add to imports in configuration.nix
#      ./nix/llama-cpp.nix
#      ./nix/huggingface-cli.nix

# 4. Stage (flakes ignore untracked files)
git add nix/ configuration.nix

# 5. Build
sudo nixos-rebuild switch --flake .#$(hostname)

# 6. Verify
which llama-server
which huggingface-cli
```

## Model download

```bash
mkdir -p ~/models
huggingface-cli download Qwen/Qwen2.5-Coder-7B-Instruct-GGUF \
  qwen2.5-coder-7b-instruct-q4_k_m.gguf --local-dir ~/models
ls -lh ~/models/
```

Verify the exact filename on the repo's Files tab first — quant naming varies.

## Run

```bash
llama-server \
  -m ~/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf \
  -ngl 99 \
  -c 8192 \
  --port 8000
```

## Verify GPU acceleration

```bash
# A. process holds VRAM
nvidia-smi

# B. API responds
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hello"}]}'

# C. throughput (the decisive check)
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hello"}]}' \
  | grep -o '"predicted_per_second":[0-9.]*'
```

| tok/s (7B, consumer GPU) | Verdict |
|---|---|
| 50–150+ | GPU working |
| 3–10 | CPU fallback — CUDA not engaged |

## Flags

| Flag | Meaning |
|---|---|
| `-m` | GGUF file path |
| `-ngl 99` | Offload all layers to GPU — **required for speed** |
| `-c 8192` | Context window (tokens) |
| `--port 8000` | Listen port |
| `-np N` | Parallel request slots |
| `-fa` | Flash attention (benchmark it) |

## Common errors

| Error | Cause | Fix |
|---|---|---|
| `path '...nix/foo.nix' does not exist` | Untracked file | `git add nix/` |
| `attribute 'X' missing` | Wrong package name | `nix search nixpkgs <kw>` |
| `No space left on device` | Global `cudaSupport`, or full disk | Use `.override`; `nix-collect-garbage -d` |
| `virtual memory exhausted` | Build OOM | `--cores 2 --max-jobs 1`; close browser |
| Slow (single-digit tok/s) | No `-ngl` or non-CUDA build | Add `-ngl 99`; check override |
| GPU OOM at startup | Model + KV cache > VRAM | Lower `-c`, smaller quant, lower `-ngl` |

## The cardinal rule

```nix
# NO — rebuilds Firefox, onnxruntime, etc. from source
nixpkgs.config.cudaSupport = true;

# YES — scoped to one package
(pkgs.llama-cpp.override { cudaSupport = true; })
```
