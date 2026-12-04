# Running llama.cpp with CUDA on NixOS

A declarative, reproducible setup for local LLM inference on NixOS using
[llama.cpp](https://github.com/ggml-org/llama.cpp), GPU-accelerated via CUDA and
managed entirely through Nix modules. By the end of this guide you will have an
OpenAI-compatible inference API running on `localhost:8000`, serving a quantized
model off your GPU, with every dependency declared in version-controlled Nix config
- no `pip install`, no containers, no imperative state. A reference benchmark:
Qwen2.5-Coder-7B at Q4_K_M quantization on an RTX 4070 (12 GB VRAM) reaches
roughly 95 tokens/second. CPU-only fallback for the same model sits around 3-8
tok/s, making throughput your primary signal that CUDA is actually engaged.

Start at Step 1 (verify your GPU driver) in the walkthrough below; `CHEATSHEET.md` has the commands in short form. Requires NixOS with flakes and an NVIDIA GPU.

---

## Learning Objectives

By the end of this guide you will be able to:

- Explain why scoping CUDA to a single package via `.override` avoids binary-cache
  invalidation across your entire NixOS system
- Add reproducible NixOS modules for llama.cpp and the Hugging Face CLI to an
  existing flake-based config
- Download a quantized GGUF model from Hugging Face and serve it with an
  OpenAI-compatible API
- Verify GPU acceleration using three independent checks: VRAM occupancy,
  API correctness, and generation throughput
- Promote the server to a managed systemd service with the provided module

---

## Data / File Dictionary

| File | Description |
|---|---|
| `llama-cpp.nix` | NixOS module that installs llama.cpp with CUDA via `.override`. Drop into `nix/` in your config repo and add to `imports`. |
| `huggingface-cli.nix` | NixOS module that provides the `huggingface-cli` command via `python312Packages.huggingface-hub`. |
| `llama-server-service.nix` | Optional NixOS module that runs `llama-server` as a hardened, unprivileged systemd service with restart-on-failure behavior. |
| `CHEATSHEET.md` | Condensed command reference for setup, model download, server launch, and GPU verification. |

---

## Workflow Diagram

The setup follows a linear chain from driver verification through declarative
configuration to a running inference server:

```
[1] Verify GPU driver          nvidia-smi shows GPU + CUDA version
        |
        v
[2] Check disk headroom        >= 20 GB free (CUDA builds are large)
        |
        v
[3] Add llama-cpp.nix          .override { cudaSupport = true; }
        |
        v
[4] Add huggingface-cli.nix    python312Packages.huggingface-hub
        |
        v
[5] Wire into configuration.nix   add both to `imports`
        |
        v
[6] Stage with git             flakes only see tracked files
        |
        v
[7] nixos-rebuild switch       compiles CUDA build; downloads cached deps
        |
        v
[8] Download GGUF model        huggingface-cli download ... --local-dir ~/models
        |
        v
[9] Start llama-server         -ngl 99 offloads all layers to GPU
        |
        v
[10] Confirm GPU acceleration  VRAM check + API check + tok/s check
        |
        v
[Optional] llama-server-service.nix   systemd managed, restarts on failure
```

---

## Step-by-Step Walkthrough

### Before you start

This guide assumes:

- A working NixOS install with a **flake-based** configuration
- An **NVIDIA GPU** with proprietary drivers already working
- `nixpkgs.config.allowUnfree = true` already set (required for NVIDIA drivers,
  so you almost certainly have it)
- Comfort with editing `configuration.nix` and running `nixos-rebuild`

If your system is not flake-based, the modules here still work - import them
the same way and rebuild with your usual command. Only the git-staging step
is flake-specific.

To confirm you're on flakes:

```bash
nix flake show ~/path/to/your/config
```

Expected output - a `nixosConfigurations` entry naming your host:

```
git+file:///home/you/Projects/dotfiles
└───nixosConfigurations
    └───nixos: NixOS configuration
```

That hostname (`nixos` above) is what goes after the `#` in every rebuild command
below. Substitute yours throughout.

---

### The one mistake that will cost you hours

Most guides tell you to enable CUDA like this:

```nix
# DO NOT DO THIS
nixpkgs.config.cudaSupport = true;
```

This is a **global** flag. It changes how the entire nixpkgs package set is
evaluated, which changes the derivation hash of every package with any
CUDA-aware branch in its build recipe - including packages that have nothing to
do with your GPU workload.

The practical consequence: those packages no longer match anything in the
official binary cache, so Nix compiles them **from source, locally**. Firefox is
the classic casualty. Building Firefox from source takes hours and tens of
gigabytes of scratch space, and will happily exhaust your disk mid-build:

```
rustc-LLVM ERROR: IO failure on output stream: No space left on device
error: could not compile `gkrust` (lib)
note: build failure may have been caused by lack of free disk space
```

`onnxruntime` is another frequent victim, for the same reason.

**Instead, scope CUDA to the single package that needs it** using `.override`:

```nix
(pkgs.llama-cpp.override { cudaSupport = true; })
```

Everything else in your system keeps using cached binaries. This is the approach
used throughout this guide, and it's the difference between a 5-minute rebuild
and a 3-hour one that fails.

---

### Step 1 - Verify your GPU and driver

```bash
nvidia-smi
```

**Expected:** a table showing your GPU model, driver version, and CUDA version.

```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 570.xx       Driver Version: 570.xx       CUDA Version: 12.8      |
|   0  NVIDIA GeForce RTX 4070      ...                                        |
+-----------------------------------------------------------------------------+
```

**If this fails** with `command not found` or `NVIDIA-SMI has failed`, stop here.
Your driver isn't set up, and no amount of llama.cpp configuration will fix that.
Get `hardware.nvidia` configured and working first - that's a prerequisite, not
part of this guide.

Note your **VRAM** figure from that output. It determines which model sizes and
quantization levels are realistic for you.

---

### Step 2 - Check disk headroom

CUDA-linked builds are large, and Nix keeps every old system generation until you
explicitly collect garbage. This step prevents a mid-build failure when scratch
space runs out.

```bash
df -h /
```

**Expected:** at least **20 GB free**. More is better.

If you're tight, reclaim space by deleting old generations:

```bash
sudo nix-collect-garbage -d
df -h /
```

On a system with a few weeks of accumulated generations this routinely frees
20-30 GB.

> **Note:** `-d` deletes all generations except the current one, which removes
> your ability to roll back to them. If you're not confident your current
> generation is healthy, use `sudo nix-collect-garbage --delete-older-than 7d`
> instead to keep a recent safety net.

---

### Step 3 - Add the llama.cpp module

Create `nix/llama-cpp.nix` in your config repo, or copy it directly from this
repo. The critical design choice is the `.override` call, which enables CUDA
only for this package without polluting the hash space of anything else on
your system.

```nix
# nix/llama-cpp.nix
{ pkgs, ... }:
{
  environment.systemPackages = [
    (pkgs.llama-cpp.override {
      cudaSupport = true;

      # Alternatives if you are not on NVIDIA. Enable at most one:
      # rocmSupport   = true;   # AMD
      # vulkanSupport = true;   # vendor-neutral, generally slower than CUDA
      # metalSupport  = true;   # Apple Silicon (nix-darwin)
    })
  ];
}
```

This provides two binaries:

| Binary | Purpose |
|---|---|
| `llama-server` | HTTP server exposing an OpenAI-compatible API |
| `llama-cli` | One-shot / interactive terminal inference |

---

### Step 4 - Add the Hugging Face CLI module

You need a way to download model weights. The obvious `pkgs.huggingface-cli`
**does not exist** - the CLI ships inside the Python `huggingface-hub` package.
This is one of the most common stumbling blocks when setting up model downloads
on NixOS; the error message (`attribute 'huggingface-cli' missing`) gives no
hint about where to look.

Confirm what your nixpkgs revision actually provides:

```bash
nix search nixpkgs huggingface
```

**Expected:** entries under a Python package set, e.g.

```
* legacyPackages.x86_64-linux.python312Packages.huggingface-hub (0.35.3)
  Download and publish models and other files on the huggingface.co hub
```

Create `nix/huggingface-cli.nix`:

```nix
# nix/huggingface-cli.nix
{ pkgs, ... }:
{
  environment.systemPackages = [
    pkgs.python312Packages.huggingface-hub
  ];
}
```

If `python312Packages` is absent on your nixpkgs revision, `python313Packages`
ships the same CLI and works identically.

---

### Step 5 - Wire the modules into your config

A `.nix` file that isn't imported does nothing. The NixOS module system only
evaluates files reachable through the `imports` chain starting from your
`configuration.nix`. Add both to the `imports` list:

```nix
  imports = [
    ./hardware-configuration.nix
    ./nix/llama-cpp.nix          # llama.cpp + CUDA
    ./nix/huggingface-cli.nix    # model downloads
  ];
```

Verify:

```bash
grep -n -A5 "imports" configuration.nix
```

**Expected:** both paths present in the list.

---

### Step 6 - Stage files with git (mandatory for flakes)

**Flakes only see files tracked by git.** A new file that exists on disk but is
untracked is invisible to the evaluator. This produces a confusing error because
the file plainly does exist on disk - Nix isn't lying, it's building from a
filtered copy of the git tree:

```
error: path '/nix/store/...-source/nix/llama-cpp.nix' does not exist
```

```bash
git add nix/llama-cpp.nix nix/huggingface-cli.nix configuration.nix
git status
```

**Expected:** both new files listed under "Changes to be committed."

Staging is sufficient - you don't have to commit before rebuilding. But commit
once it works, so the change can't silently revert later:

```bash
git commit -m "Add llama.cpp with CUDA and huggingface-cli"
```

---

### Step 7 - Rebuild

```bash
sudo nixos-rebuild switch --flake ~/Projects/dotfiles#nixos
```

Substitute your own flake path and hostname.

**Expected:** the build completes and prints a new system path:

```
Done. The new configuration is /nix/store/...-nixos-system-nixos-25.11...
```

Verify the binaries landed and that you're on a fresh generation:

```bash
which llama-server
which huggingface-cli
nixos-rebuild list-generations | tail -3
```

**Expected:**

```
/run/current-system/sw/bin/llama-server
/run/current-system/sw/bin/huggingface-cli
```

and a generation whose build date is just now, marked `Current: True`.

> If `which` returns nothing but the build reported success, you're likely
> looking at a stale shell. Run `hash -r` or `exec $SHELL` and check again.

---

### Step 8 - Download a model

llama.cpp uses **GGUF** format. This is a different quantization ecosystem from
the safetensors/AWQ/GPTQ files used by vLLM and Transformers - you cannot feed
those to llama.cpp directly. Selecting the right quantization level is the
primary VRAM-vs-quality trade-off in local inference.

```bash
mkdir -p ~/models

huggingface-cli download Qwen/Qwen2.5-Coder-7B-Instruct-GGUF \
  qwen2.5-coder-7b-instruct-q4_k_m.gguf \
  --local-dir ~/models
```

> **Check the filename first.** GGUF quant naming varies between uploaders -
> some use `Q4_K_M`, some lowercase, some split large models across multiple
> files. Open the repo's "Files" tab on Hugging Face and copy the exact name. A
> wrong name fails fast and harmlessly with a 404.

**Expected:** a progress bar, then a file of roughly 4-5 GB for a 7B Q4_K_M.

```bash
ls -lh ~/models/
```

#### Choosing a quantization

| Quant | Relative size | Notes |
|---|---|---|
| `Q4_K_M` | smallest practical | The usual default. Good quality/size balance. |
| `Q5_K_M` | ~20% larger | Noticeably better fidelity if VRAM allows. |
| `Q6_K` | ~45% larger | Diminishing returns for most uses. |
| `Q8_0` | ~2x Q4 | Near-lossless, rarely worth it on consumer VRAM. |

On 12 GB VRAM, a 7B model at Q4_K_M leaves comfortable room for a large context
window. A 7B at Q8_0 does not.

---

### Step 9 - Start the server

The `-ngl` flag is the most important one. Without it, llama.cpp defaults to
CPU inference regardless of how the build was configured. Setting it to `99` is
shorthand for "offload as many layers as fit in VRAM," which on a 7B model with
12 GB available means all of them.

```bash
llama-server \
  -m ~/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf \
  -ngl 99 \
  -c 8192 \
  --port 8000
```

| Flag | Meaning |
|---|---|
| `-m` | Path to the GGUF file |
| `-ngl 99` | Offload this many layers to GPU. `99` means "all that fit." This flag is what makes it fast. |
| `-c 8192` | Context window in tokens |
| `--port 8000` | Listen port |

**Expected:** startup logs mentioning CUDA device detection, followed by a line
indicating the server is listening on `http://127.0.0.1:8000`.

Watch for a line resembling:

```
llm_load_tensors: offloaded 29/29 layers to GPU
```

If it says `offloaded 0/29`, CUDA is not working - see the Troubleshooting
section below.

---

### Step 10 - Confirm GPU acceleration

Three independent checks. Do all three; each catches something the others miss.

#### Check A - the process holds VRAM

In a second terminal, while the server is running:

```bash
nvidia-smi
```

**Expected:** `llama-server` appears in the process list with several GB of
memory allocated.

```
| Processes:                                                                  |
|  GPU   PID   Type   Process name                              GPU Memory    |
|    0   1234    C     ...llama-cpp-.../bin/llama-server            5100MiB   |
```

**Failure signal:** no `llama-server` process listed, or near-zero memory used.

#### Check B - the API responds

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Write a Python function to reverse a linked list"}]}'
```

**Expected:** a JSON body containing a coherent code answer under
`choices[0].message.content`.

#### Check C - the throughput number (the decisive one)

The same response carries a `timings` object:

```json
"timings": {
  "prompt_n": 17,
  "prompt_per_second": 358.86,
  "predicted_n": 356,
  "predicted_per_second": 95.23
}
```

`predicted_per_second` is generation speed. This is the check that catches the
nastiest failure mode: llama.cpp silently falling back to CPU. It produces
perfectly correct output, just very slowly, and nothing errors out to tell you.

| Observed | Verdict |
|---|---|
| **50-150+ tok/s** (7B, consumer GPU) | GPU acceleration is working |
| **3-10 tok/s** | Running on CPU - CUDA is not engaged |

To extract just that number:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hello"}]}' \
  | grep -o '"predicted_per_second":[0-9.]*'
```

---

### Optional - Run as a systemd service

Running `llama-server` by hand in a terminal is fine while tuning. Once settled,
promote it to a managed service so it survives reboots and restarts on failure.
The provided `llama-server-service.nix` creates a dedicated unprivileged system
user (`llama-cpp`), applies systemd hardening options, and sets a 300-second
startup timeout to accommodate the several-GB model load from disk.

See [`llama-server-service.nix`](llama-server-service.nix) in this repo.
Import it the same way as the other modules, edit the `modelPath` variable to
point at your downloaded `.gguf`, place the file in
`/var/lib/llama-cpp/models/` and set ownership, then rebuild:

```bash
sudo mkdir -p /var/lib/llama-cpp/models
sudo cp ~/models/your-model.gguf /var/lib/llama-cpp/models/
sudo chown -R llama-cpp:llama-cpp /var/lib/llama-cpp
sudo nixos-rebuild switch --flake .#$(hostname)
```

Verify:

```bash
systemctl status llama-server
journalctl -u llama-server -f
```

**Expected:** `active (running)`, and logs showing CUDA layer offload.

The service binds to `127.0.0.1` only. Do not change the host to `0.0.0.0`
unless you have deliberately decided to expose an unauthenticated inference
endpoint to your network.

---

### Tuning

**Context length (`-c`).** Larger context consumes more VRAM for the KV cache.
If you hit out-of-memory at startup, reduce this before reducing model size -
going from `-c 16384` to `-c 8192` frees meaningful VRAM at little cost for most
interactive use.

**Layer offload (`-ngl`).** If a model doesn't quite fit, lower this from `99` to
a specific count. Layers beyond it run on CPU. Partial offload is much faster
than pure CPU, so this is a useful escape hatch for a model slightly too large
for your card.

**Parallel slots (`-np`).** Serves multiple concurrent requests, splitting the
context between them. Only useful if something is actually issuing concurrent
requests.

**Flash attention (`-fa`).** Often reduces memory use and increases speed on
supported hardware. Worth benchmarking on your setup - measure
`predicted_per_second` with and without.

---

### Troubleshooting

#### `error: path '/nix/store/...-source/nix/llama-cpp.nix' does not exist`

The file is untracked by git. Flakes build from the git tree, not the working
directory.

```bash
git add nix/
```

#### `error: attribute 'X' missing`

The package name you used doesn't exist in your nixpkgs revision. Find the real
one:

```bash
nix search nixpkgs <keyword>
```

This is exactly why `huggingface-cli` needs the `python312Packages.` prefix.

#### `No space left on device` during a build

Two possibilities:

1. **You set `cudaSupport` globally.** Check for it and remove it:
   ```bash
   grep -rn "cudaSupport" .
   ```
   Only the `.override` inside `llama-cpp.nix` should appear.

2. **Genuinely out of disk.** `df -h /`, then `sudo nix-collect-garbage -d`.

#### `virtual memory exhausted` during a build

Peak build memory exceeded RAM + swap. Reduce build parallelism:

```bash
sudo nixos-rebuild switch --flake .#hostname --cores 2 --max-jobs 1
```

Also close memory-heavy applications first - a browser with many tabs can hold
several GB, which competes directly with the build.

```bash
free -h
ps aux --sort=-%mem | head -15
```

#### A package you removed keeps rebuilding

Your running system may predate the change. Compare the config against the
active generation:

```bash
grep -n "programs.firefox" configuration.nix
nixos-rebuild list-generations | tail -3
git log --oneline -3
```

If the config is correct but the current generation predates the commit, just
rebuild again.

#### `llama-server` starts but is slow (single-digit tok/s)

CUDA isn't engaged. In order:

1. Confirm `-ngl 99` is present. Without it, llama.cpp defaults to CPU.
2. Confirm the package was built with CUDA:
   ```bash
   grep -rn "cudaSupport" nix/llama-cpp.nix
   ```
3. Confirm `nvidia-smi` works and shows the driver.
4. Check the startup logs for `offloaded N/N layers to GPU`.

#### Server won't start: out of memory on the GPU

The model plus KV cache exceeds VRAM. In order of preference: lower `-c`, use a
smaller quant, lower `-ngl`, or use a smaller model.

---

## How to Run

Complete reproduction from a clean clone of this repo.

**Prerequisites:** NixOS with flakes enabled, NVIDIA GPU with proprietary drivers,
`nixpkgs.config.allowUnfree = true`.

```bash
# Clone this repo to get the .nix files
git clone https://github.com/ehcastroh-teach/Local_Llama.git
cd Local_Llama

# Copy the modules into your NixOS config repo
# (adjust the target path to match your setup)
mkdir -p ~/Projects/dotfiles/nix
cp llama-cpp.nix huggingface-cli.nix ~/Projects/dotfiles/nix/
```

Add both to `imports` in your `configuration.nix`:

```nix
imports = [
  ./hardware-configuration.nix
  ./nix/llama-cpp.nix
  ./nix/huggingface-cli.nix
];
```

```bash
# Stage (mandatory for flakes)
cd ~/Projects/dotfiles
git add nix/llama-cpp.nix nix/huggingface-cli.nix configuration.nix

# Rebuild (substitute your flake path and hostname)
sudo nixos-rebuild switch --flake .#$(hostname)

# Download a model
mkdir -p ~/models
huggingface-cli download Qwen/Qwen2.5-Coder-7B-Instruct-GGUF \
  qwen2.5-coder-7b-instruct-q4_k_m.gguf --local-dir ~/models

# Start the server
llama-server \
  -m ~/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf \
  -ngl 99 \
  -c 8192 \
  --port 8000

# Verify GPU acceleration (in a second terminal)
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"hello"}]}' \
  | grep -o '"predicted_per_second":[0-9.]*'
```

Expected throughput: 50-150+ tok/s on a consumer NVIDIA GPU with a 7B model.

---

## Key Concepts Glossary

**GGUF** - A binary file format for quantized language models, used natively by
llama.cpp. Not compatible with safetensors, AWQ, or GPTQ files used by vLLM and
Transformers.

**Quantization** - A technique for reducing model size and memory footprint by
representing weights at lower numerical precision (e.g., 4-bit integers instead
of 32-bit floats), with a controlled trade-off in output quality.

**Q4_K_M** - A specific quantization scheme within GGUF: 4-bit weights using the
K-quant method, medium variant. A practical default balancing size and quality
for consumer GPUs.

**Nix flake** - A reproducible Nix project format where all inputs (nixpkgs
revision, other flakes) are pinned in a `flake.lock` file. Flake evaluation only
sees git-tracked files.

**`.override`** - A Nix mechanism for changing build-time parameters of a single
package without affecting how the rest of the nixpkgs package set evaluates. Used
here to enable `cudaSupport` only for llama.cpp.

**Derivation hash** - A unique identifier Nix computes for a package based on all
its inputs. Changing any input (including a global flag like `cudaSupport`) changes
the hash, which breaks binary cache lookups and forces a local build.

**Binary cache** - A server (cache.nixos.org by default) that stores pre-built Nix
packages. A cache hit means the package is downloaded rather than compiled from
source. Global `cudaSupport` breaks cache hits for any package with a CUDA-aware
build recipe.

**KV cache** - The key-value attention cache that llama.cpp allocates in VRAM at
startup, sized proportionally to the context window (`-c`). Reducing context length
is the fastest way to recover VRAM if a model doesn't fit.

**Layer offload (`-ngl`)** - Tells llama.cpp how many transformer layers to place
on the GPU. `99` means "as many as fit." Each layer held on the GPU avoids a
CPU-GPU transfer per forward pass, which is why partial offload is still much
faster than pure CPU.

**OpenAI-compatible API** - The HTTP interface `llama-server` exposes. Any client
that speaks the OpenAI chat completions format (`/v1/chat/completions`) works
without modification against a local llama-server instance.

**systemd hardening** - A set of `serviceConfig` options (NoNewPrivileges,
ProtectSystem, PrivateTmp, etc.) that restrict what a service can do on the host.
The provided service module applies these while relaxing device isolation, which
the NVIDIA driver requires.

---

## Further Reading

- llama.cpp project documentation and flag reference
- NixOS manual: Modules and the imports list
- NixOS manual: Flakes
- Nix pills: derivations and the store
- Hugging Face documentation: GGUF format and quantization levels

---

## Credits and Acknowledgements

- [llama.cpp](https://github.com/ggml-org/llama.cpp) by Georgi Gerganov and contributors - the inference engine this guide configures
- [Qwen2.5-Coder](https://huggingface.co/Qwen) by the Qwen team at Alibaba - the model used in all examples
- [nixpkgs](https://github.com/NixOS/nixpkgs) contributors - for maintaining the llama.cpp and Python package sets
- Licenses: llama.cpp is MIT licensed. Qwen2.5-Coder-7B-Instruct is Apache 2.0 per its Hugging Face model card; Qwen licenses depend on model size, so check the model card for any other size you use

---

## License

Code is licensed under MIT (see `LICENSE`). Lesson text, diagrams and images are licensed under CC BY 4.0 (see `LICENSE-CONTENT`). Third-party data and materials stay under their original terms, noted in Credits.

---

## Contact and feedback

These materials are actively maintained. Bug reports and suggestions belong on the relevant repository's issue tracker. For anything about the organization itself - new topics, collaboration, general feedback - reach out via web site or LinkedIn.

<div align="center">
  <img src="images/thumbnails/ehcastroh_teach_banner_flower.png" alt="ehcastroh" width="90" style="border-radius: 50%;" />

  <a href="https://www.ehcastroh.me">Web</a> · <a href="https://www.linkedin.com/in/ehcastroh/">LinkedIn</a>
</div>

<br>
