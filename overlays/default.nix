{ inputs, ... }:
rec {
  # Add custom packages from the pkgs directory.
  additions =
    final: prev:
    import ../pkgs final
    // {
      pythonPackagesExtensions = prev.pythonPackagesExtensions ++ [
        (python-final: _python-prev: import ../pkgs/python final python-final)
      ];
    };

  # Cross-compile HailoRT from an x86_64 machine, since building it with emulation takes hours.
  cross-hailort = _final: _prev: {
    inherit
      (import inputs.nixpkgs {
        localSystem = "x86_64-linux";
        crossSystem = "aarch64-linux";
        overlays = [ additions ];
      })
      hailort
      ;
  };
}
