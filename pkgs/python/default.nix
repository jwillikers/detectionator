# Python packages which aren't available in Nixpkgs.
pkgs: python-final: {
  # The Python module from gpsd.
  gps = python-final.toPythonModule (
    pkgs.gpsd.override {
      guiSupport = false;
      python3Packages = python-final;
    }
  );
  hailort = python-final.callPackage ./hailort/package.nix { inherit (pkgs) hailort; };
  libcamera = python-final.toPythonModule (
    pkgs.libcamera-rpi.override { python3Packages = python-final; }
  );
  picamera2 = python-final.callPackage ./picamera2/package.nix { };
  pidng = python-final.callPackage ./pidng/package.nix { };
  simplejpeg = python-final.callPackage ./simplejpeg/package.nix { };
  videodev2 = python-final.callPackage ./videodev2/package.nix { };
}
