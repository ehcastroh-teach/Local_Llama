# nix/llama-server-service.nix
#
# Runs llama-server as a managed systemd service: starts on boot, restarts on
# failure, logs to the journal.
#
# OPTIONAL. Skip this while you are still tuning flags  -  running llama-server by
# hand in a terminal is easier to iterate on. Adopt this once your configuration
# has settled.
#
# USAGE
#   1. Place at nix/llama-server-service.nix in your NixOS config repo.
#   2. Edit `modelPath` below to point at your downloaded .gguf file.
#   3. Add ./nix/llama-server-service.nix to `imports` in configuration.nix.
#      Keep ./nix/llama-cpp.nix imported too  -  this module needs that package.
#   4. git add nix/llama-server-service.nix   (flakes ignore untracked files)
#   5. sudo nixos-rebuild switch --flake .#<hostname>
#
# VERIFY
#   systemctl status llama-server
#   journalctl -u llama-server -f
#   curl http://localhost:8000/v1/models
#
# SECURITY
#   This binds to 127.0.0.1  -  reachable only from this machine. Changing the
#   host to 0.0.0.0 exposes an unauthenticated inference endpoint to your
#   network. Do that only deliberately, and put authentication in front of it.
{ pkgs, lib, ... }:

let
  # The llama.cpp build. Must match the override used in nix/llama-cpp.nix so
  # Nix reuses the same store path instead of building a second copy.
  llamaCppPackage = pkgs.llama-cpp.override { cudaSupport = true; };

  # ---- EDIT THESE ----------------------------------------------------------
  modelPath = "/var/lib/llama-cpp/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf";
  port = 8000;
  contextSize = 8192;   # KV cache scales with this; lower it first if VRAM is tight
  gpuLayers = 99;       # 99 = offload everything that fits. Lower for partial offload.
  # --------------------------------------------------------------------------
in
{
  # Dedicated unprivileged user. The service does not need your login account.
  users.users.llama-cpp = {
    isSystemUser = true;
    group = "llama-cpp";
    home = "/var/lib/llama-cpp";
    createHome = true;
  };
  users.groups.llama-cpp = { };

  # Model directory, owned by the service user.
  # Place your .gguf in /var/lib/llama-cpp/models/ and chown it to llama-cpp:
  #   sudo mkdir -p /var/lib/llama-cpp/models
  #   sudo cp ~/models/your-model.gguf /var/lib/llama-cpp/models/
  #   sudo chown -R llama-cpp:llama-cpp /var/lib/llama-cpp
  systemd.tmpfiles.rules = [
    "d /var/lib/llama-cpp/models 0755 llama-cpp llama-cpp -"
  ];

  systemd.services.llama-server = {
    description = "llama.cpp inference server (CUDA)";
    wantedBy = [ "multi-user.target" ];
    after = [ "network.target" ];

    serviceConfig = {
      Type = "simple";
      User = "llama-cpp";
      Group = "llama-cpp";

      ExecStart = lib.concatStringsSep " " [
        "${llamaCppPackage}/bin/llama-server"
        "--model ${modelPath}"
        "--n-gpu-layers ${toString gpuLayers}"
        "--ctx-size ${toString contextSize}"
        "--host 127.0.0.1"
        "--port ${toString port}"
      ];

      Restart = "on-failure";
      RestartSec = "10s";

      # Model loading reads several GB from disk; don't let systemd give up early.
      TimeoutStartSec = "300s";

      # Hardening. Relaxed where the NVIDIA stack requires it  -  the driver needs
      # device nodes under /dev, so full device isolation is not available here.
      NoNewPrivileges = true;
      PrivateTmp = true;
      ProtectSystem = "strict";
      ProtectHome = true;
      ReadWritePaths = [ "/var/lib/llama-cpp" ];
      ProtectKernelTunables = true;
      ProtectControlGroups = true;
      RestrictNamespaces = true;
      RestrictRealtime = true;
      LockPersonality = true;
    };
  };
}
