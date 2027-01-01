{
  lib,
  modulesPath,
  pkgs,
  stateVersion,
  ...
}:
{
  imports = [
    (modulesPath + "/installer/scan/not-detected.nix")
    ./_mixins/features
    ./_mixins/services
    ./_mixins/users
  ];

  # Don't install documentation to reduce the size of the final image.
  documentation.enable = false;

  environment = {
    # Eject nano and perl from the system
    defaultPackages =
      with pkgs;
      lib.mkForce [
        coreutils-full
        micro
      ];
    systemPackages = with pkgs; [
      raspberrypi-eeprom
      tmux
      # Provides v4l2-ctl, which toggles HDR for the Raspberry Pi Camera Module 3.
      v4l-utils
    ];
    variables = {
      EDITOR = "micro";
      SYSTEMD_EDITOR = "micro";
      VISUAL = "micro";
    };
  };

  programs = {
    command-not-found.enable = false;
    fish.enable = true;
    nano.enable = false;
  };

  security = {
    sudo.enable = false;
    sudo-rs = {
      enable = true;
      execWheelOnly = true;
    };
  };

  system = { inherit stateVersion; };
}
