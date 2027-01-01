{
  config,
  cross,
  hailo,
  inputs,
  lib,
  pkgs,
  ...
}:
let
  # pkgs.rpi uses the version of Nixpkgs from nixos-raspberrypi.
  # The kernel and firmware from it are available in the binary cache for nixos-raspberrypi.
  # The package with the headers for building kernel modules isn't, so using the Hailo driver requires building the kernel.
  rpiPkgsCross = import inputs.nixos-raspberrypi.inputs.nixpkgs {
    localSystem = "x86_64-linux";
    crossSystem = "aarch64-linux";
    # Keep these in sync with the overlays for pkgs.rpi in the nixpkgs-rpi module from nixos-raspberrypi.
    overlays = lib.attrVals [
      "bootloader"
      "pkgs"
      "vendor-pkgs"
      "vendor-firmware"
      "vendor-kernel"
      "kernel-and-firmware"
    ] inputs.nixos-raspberrypi.overlays;
  };
  kernelPkgs = if hailo && cross then rpiPkgsCross else pkgs.rpi;
in
{
  imports = [
    inputs.nixos-raspberrypi.nixosModules.raspberry-pi-5.base
    inputs.nixos-raspberrypi.nixosModules.sd-image
  ];

  # The Adafruit Ultimate GPS HAT uses the serial port, so remove the serial console from the kernel's parameters.
  options.boot.kernelParams = lib.mkOption {
    apply = lib.filter (parameter: !lib.hasPrefix "console=serial0" parameter);
  };

  config = {
    boot = {
      extraModulePackages = lib.optional hailo (
        config.boot.kernelPackages.callPackage ../../../../pkgs/hailo-driver/package.nix { }
      );
      kernelModules = [ "pps-gpio" ] ++ lib.optional hailo "hailo_pci";
      # NixOS 26.11 expects these attributes, which the kernel from the older version of Nixpkgs doesn't provide.
      # These don't affect the build, so the kernel is still available in the binary cache.
      kernelPackages = kernelPkgs.linuxPackages_rpi5.extend (
        _final: prev: {
          kernel = prev.kernel.overrideAttrs (prevAttrs: {
            passthru = prevAttrs.passthru or { } // {
              buildDTBs = true;
              target = "Image";
            };
          });
        }
      );
      loader.raspberry-pi.firmwarePackage = pkgs.rpi.raspberrypifw;
      # The installer base profile pulled in by the sd-image module enables ZFS by default.
      supportedFilesystems.zfs = false;
    };

    hardware = {
      firmware = lib.optional hailo pkgs.hailo-firmware;
      raspberry-pi.config.all = {
        base-dt-params = {
          # Use PCIe Gen 3 for the NVMe drive and the AI Kit.
          pciex1_gen = {
            enable = true;
            value = 3;
          };
          # Recharge the RTC battery.
          rtc_bbat_vchg = {
            enable = true;
            value = 3000000;
          };
          uart0 = {
            enable = true;
            value = "on";
          };
        };
        # The pulse-per-second signal from the GPS HAT.
        dt-overlays.pps-gpio = {
          enable = true;
          params.gpiopin = {
            enable = true;
            value = 4;
          };
        };
        options = {
          disable_camera_led = {
            enable = true;
            value = 1;
          };
          # Allow USB devices to pull the maximum current possible.
          usb_max_current_enable = {
            enable = true;
            value = 1;
          };
        };
      };
    };

    # NixOS 26.11 expects certificates for the kernel modules, which the kernel from the older version of Nixpkgs doesn't provide.
    # The kernel doesn't check module signatures, so combine the modules with the matching version of Nixpkgs instead.
    nixpkgs.overlays = [ (final: _prev: { inherit (final.rpi) aggregateModules; }) ];

    # Don't copy extended attributes, like SELinux labels, from the build host into the root filesystem.
    sdImage.rootFilesystemCreator = ./make-ext4-fs.nix;

    services.udev.extraRules = lib.optionalString hailo ''
      SUBSYSTEM=="hailo_chardev", GROUP="video", MODE="0660"
    '';
  };
}
