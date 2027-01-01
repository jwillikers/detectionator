pkgs: {
  detectionator = pkgs.callPackage ./detectionator/package.nix { };
  hailo-firmware = pkgs.callPackage ./hailo-firmware/package.nix { };
  hailo-yolov8s = pkgs.callPackage ./hailo-yolov8s/package.nix { };
  hailort = pkgs.callPackage ./hailort/package.nix { };
  libcamera-rpi = pkgs.callPackage ./libcamera-rpi/package.nix { };
}
