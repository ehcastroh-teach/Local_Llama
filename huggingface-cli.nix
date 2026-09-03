# nix/huggingface-cli.nix
#
# The `huggingface-cli` command, for downloading GGUF model weights.
#
# USAGE
#   1. Place this file at nix/huggingface-cli.nix in your NixOS config repo.
#   2. Add ./nix/huggingface-cli.nix to the `imports` list in configuration.nix.
#   3. If you use flakes: `git add nix/huggingface-cli.nix`.
#   4. sudo nixos-rebuild switch --flake .#<hostname>
#
# ATTRIBUTE PATH  -  READ THIS BEFORE FILING A BUG
#   There is no top-level `pkgs.huggingface-cli`. Using it produces:
#       error: attribute 'huggingface-cli' missing
#
#   The CLI is bundled inside the Python `huggingface-hub` library, so it has to
#   be pulled from a Python package set. Confirm what your nixpkgs revision
#   actually carries before editing:
#
#       nix search nixpkgs huggingface
#
#   If python312Packages is absent on your revision, python313Packages works
#   identically  -  they ship the same CLI.
#
# EXAMPLE  -  download a quantized model after rebuilding
#   mkdir -p ~/models
#   huggingface-cli download Qwen/Qwen2.5-Coder-7B-Instruct-GGUF \
#     qwen2.5-coder-7b-instruct-q4_k_m.gguf \
#     --local-dir ~/models
#
#   GGUF filenames vary between uploaders. Check the repo's Files tab on
#   Hugging Face and copy the exact name; a wrong name fails harmlessly with 404.
{ pkgs, ... }:
{
  environment.systemPackages = [
    pkgs.python312Packages.huggingface-hub
  ];
}
