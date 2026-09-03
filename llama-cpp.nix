# nix/llama-cpp.nix
#
# llama.cpp with CUDA acceleration, for NixOS.
#
# USAGE
#   1. Place this file at nix/llama-cpp.nix in your NixOS config repo.
#   2. Add ./nix/llama-cpp.nix to the `imports` list in configuration.nix.
#   3. If you use flakes: `git add nix/llama-cpp.nix` (flakes ignore untracked
#      files  -  an unstaged file produces a confusing "path does not exist" error).
#   4. sudo nixos-rebuild switch --flake .#<hostname>
#
# PROVIDES
#   llama-server   -  HTTP server with an OpenAI-compatible API
#   llama-cli      -  one-shot / interactive terminal inference
#
# WHY .override INSTEAD OF nixpkgs.config.cudaSupport
#   Setting `nixpkgs.config.cudaSupport = true` globally changes how the whole
#   package set evaluates. Every package with a CUDA-aware branch in its build
#   recipe gets a new derivation hash, stops matching the binary cache, and is
#   compiled locally from source. Firefox and onnxruntime are the usual
#   casualties  -  multi-hour builds that can exhaust disk space and fail.
#
#   The .override below enables CUDA for this package alone. Everything else on
#   the system keeps using cached binaries.
#
# REQUIREMENTS
#   - Working NVIDIA proprietary driver (verify with `nvidia-smi`)
#   - nixpkgs.config.allowUnfree = true  (already required by the driver itself)
{ pkgs, ... }:
{
  environment.systemPackages = [
    (pkgs.llama-cpp.override {
      cudaSupport = true;

      # Alternatives, if you are not on NVIDIA. Enable at most one:
      # rocmSupport   = true;   # AMD
      # vulkanSupport = true;   # vendor-neutral, generally slower than CUDA
      # metalSupport  = true;   # Apple Silicon (nix-darwin)
    })
  ];
}
